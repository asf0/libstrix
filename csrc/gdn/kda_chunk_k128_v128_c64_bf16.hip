// SPDX-License-Identifier: GPL-3.0-only
// Kimi Delta Attention (KDA), chunked prefill (Raon-1-mini RDA layers):
// head_k = head_v = 128, chunk 64, one decay per key channel, bf16 q/k/v,
// fp32 gates and state [N, H, 128 (V), 128 (K)]. Varlen over cu_seqlens.
// The contract is the strix-vllm fork's `chunk_kda_with_fused_gate`
// (vllm/models/kimi_k3/amd/ops/third_party/kda) with
// use_qk_l2norm_in_kernel, a lower bound and output_final_state: the gate
// from the raw projections, l2-normalized q / k, the initial state, the final
// state and the prefix-cache checkpoint (the state after checkpoint_offsets[n]
// tokens of sequence n, when that is a chunk boundary strictly inside it).
//
// Per head h and chunk of rows t, with the in-chunk cumulative log2 decay
// G[t][c] = log2(e) sum_{s<=t} lb sigmoid(exp(A_log[h]) (g[s][c] + dt_bias[c]))
// and beta = sigmoid(b):
//   P   = scale tril(sum_c q_ic k_jc 2^(G_ic - G_jc))           (i >= j)
//   A   = (I + strict_lower(beta_i sum_c k_ic k_jc 2^(G_ic - G_jc)))^-1
//   w   = A (beta k 2^G),  u = A (beta v)
//   Vn  = u - w S                         S: state [K, V] at the chunk start
//   O   = (scale q 2^G) S + P Vn
//   S  <- 2^G_last S + (k 2^(G_last - G))^T Vn
// The bf16 roundings are the fork's: q / k after the l2 norm, P, A, w, u,
// scale q then scale q 2^G, k 2^(G_last - G), Vn, S as the WMMA operand; the
// products of q / k with the decays in P and A are fp32 FMAs (the fork's
// fp32 tl.dot), every factor <= 1 off the diagonal (2^(G_i - G_r) and
// 2^(G_r - G_j) around a row r between them), so nothing overflows.
//
// Kernel 1 (prep) runs every (chunk, head) in parallel and writes w, u,
// scale q 2^G, (k 2^(G_last - G))^T, P and 2^G_last to a workspace; kernel 2
// (scan) walks the chunks of one sequence for one head with the state in
// registers, so its sequential part is four GEMMs per chunk. Each wave of the
// scan owns 16 columns of V and every row of the state (8 accumulator tiles):
// a WMMA accumulator becomes the B operand of the next product by one swap of
// lane halves (`acc_to_bfrag`), and w, scale q 2^G, P and (k 2^(G_last - G))^T
// are A operands read straight from the workspace, so the scan needs no LDS
// and no barrier, and the 8 waves of a head (one workgroup) share those reads
// in cache. All 40 heads x 8 waves of a sequence run at once (the previous
// scan, 64-wide V slices staged through 52 KB of LDS, fitted two workgroups
// per WGP and ran a 2k-token sequence in two rounds; STRIX_KDA_SCAN=1 keeps
// it).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdlib>
#include <optional>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kC = 64;       // chunk
constexpr int kD = 128;      // head_k = head_v
constexpr int kThreads = 256;
constexpr int kPD = kD + 8;  // LDS pitch for [*, 128] bf16 tiles
constexpr int kPC = kC + 8;  // LDS pitch for [*, 64] bf16 tiles
constexpr int kPG = kC + 4;  // LDS pitch for the fp32 [c][t] decay tile
constexpr int kPM = kC + 1;  // LDS pitch for the fp32 [64][64] solve
constexpr float kRcpLn2 = 1.4426950408889634f;

// Workspace per (chunk, head), bf16 elements: w [64 t][128 c], scale q 2^G
// [64][128], (k 2^(G_last - G))^T [128 c][64 t], u in WMMA accumulator order
// ([4 t tiles][8 v tiles][32 lanes][8]), P [64][64]. 2^G_last goes to a
// separate fp32 [chunk, head, 128] workspace, each 16 channels stored as the
// 8 even ones then the 8 odd ones (`egl_slot`): the rows 2e + half that a
// lane half holds of an accumulator tile, two 16-byte loads.
constexpr int64_t kWsW = 0, kWsQ = kC * kD, kWsKl = 2 * kC * kD, kWsU = 3 * kC * kD,
                  kWsP = 4 * kC * kD, kWsElems = 4 * kC * kD + kC * kC;

__device__ __forceinline__ int egl_slot(int d) {
  return (d & ~15) | ((d & 1) << 3) | ((d & 15) >> 1);
}

__device__ __forceinline__ uint16_t to_bf16(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}
__device__ __forceinline__ float from_bf16(uint16_t x) {
  return __uint_as_float(uint32_t(x) << 16);
}
__device__ __forceinline__ float bf16r(float x) { return from_bf16(to_bf16(x)); }
__device__ __forceinline__ float exp2_raw(float x) { return __builtin_amdgcn_exp2f(x); }

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf16_at(u32x4 v, int e) {
  const uint32_t w = v[e / 2];
  return e % 2 ? bf16_hi(w) : bf16_lo(w);
}

struct ChunkPos {
  int seq, t0, rows;
};

__device__ __forceinline__ ChunkPos locate_chunk(const int32_t* cu, const int32_t* chunk_off,
                                                 int nseq, int chunk) {
  // Offsets are monotonic: the owning sequence is the count of later offsets
  // <= chunk (no early-exit loop: see gdn_chunk_k128_v128_c64_bf16.hip).
  int n = 0;
  for (int i = 1; i < nseq; ++i) n += chunk_off[i] <= chunk;
  const int t0 = cu[n] + (chunk - chunk_off[n]) * kC;
  return {n, t0, min(kC, cu[n + 1] - t0)};
}

// Lower-triangle 4x4 tile u (0..135) of the 64x64 chunk matrix -> (ti, tj),
// tj <= ti.
__device__ __forceinline__ void lower_tile(int u, int& ti, int& tj) {
  int i = static_cast<int>((sqrtf(8.f * u + 1.f) - 1.f) * 0.5f);
  while ((i + 1) * (i + 2) / 2 <= u) ++i;
  while (i * (i + 1) / 2 > u) --i;
  ti = i;
  tj = u - i * (i + 1) / 2;
}

// ---------------------------------------------------------------- kernel 1

template <bool HAS_VS>
__global__ __launch_bounds__(kThreads) void kda_chunk_prep_kernel(
    uint16_t* __restrict__ ws, float* __restrict__ egl_out,
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const uint16_t* __restrict__ graw,
    const uint16_t* __restrict__ braw, const float* __restrict__ vsc,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const int32_t* __restrict__ cu, const int32_t* __restrict__ chunk_off, int nseq, int hv,
    int64_t sq_t, int64_t sq_h, int64_t sk_t, int64_t sk_h, int64_t sv_t, int64_t sv_h,
    int64_t sg_t, int64_t sg_h, int64_t sb_t, int64_t sb_h, int64_t svs_t, int64_t svs_h,
    float scale, float lower_bound, float eps) {
  // R1: one 64-channel half of the decays (fp32 [c][t]) and of the normalized
  // q / k (bf16 [c][t]) for the P / A sums; then the fp32 solve (M, X); then
  // A (bf16) and (beta v)^T (bf16 [c][t]) for the u GEMM.
  constexpr int kGtBytes = (kD / 2) * kPG * 4, kQtBytes = (kD / 2) * kPC * 2;
  constexpr int kR1 = kGtBytes + 2 * kQtBytes;
  static_assert(kR1 >= 2 * kC * kPM * 4, "solve fits R1");
  static_assert(kR1 >= kC * kPC * 2 + kD * kPC * 2, "A and (beta v)^T fit R1");
  static_assert(kC * kPC * 2 <= kC * kPM * 4, "A lies inside M");
  __shared__ __attribute__((aligned(16))) uint8_t s_r1[kR1];
  // (beta k 2^G)^T [c][t] for the w GEMM; then the w tile for the copy-out.
  __shared__ __attribute__((aligned(16))) uint16_t s_kbt[kD * kPC];
  static_assert(kC * kPD <= kD * kPC, "w staging fits");
  __shared__ float s_beta[kC], s_vs[kC], s_rq[kC], s_rk[kC], s_gl[kD], s_tot[kD];

  float* s_gt = reinterpret_cast<float*>(s_r1);
  uint16_t* s_qt = reinterpret_cast<uint16_t*>(s_r1 + kGtBytes);
  uint16_t* s_kt = s_qt + (kD / 2) * kPC;
  float(*s_m)[kPM] = reinterpret_cast<float(*)[kPM]>(s_r1);
  float(*s_x)[kPM] = reinterpret_cast<float(*)[kPM]>(s_r1 + kC * kPM * 4);
  uint16_t* s_a = reinterpret_cast<uint16_t*>(s_r1);
  uint16_t* s_vbt = s_a + kC * kPC;

  // Heads fastest: concurrently running blocks read the same rows at
  // different head offsets (see the GDN chunk kernel). The grid is an upper
  // bound on the chunk count.
  const int chunk = blockIdx.y;
  if (chunk >= chunk_off[nseq]) return;
  const int h = blockIdx.x, tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const ChunkPos cp = locate_chunk(cu, chunk_off, nseq, chunk);
  const int64_t t0 = cp.t0;
  const int rows = cp.rows;
  uint16_t* wsb = ws + (int64_t(chunk) * hv + h) * kWsElems;
  const uint16_t* qh = q + t0 * sq_t + int64_t(h) * sq_h;
  const uint16_t* kh = k + t0 * sk_t + int64_t(h) * sk_h;
  const uint16_t* vh = v + t0 * sv_t + int64_t(h) * sv_h;

  // Per-row scalars: beta, the v scale, 1 / ||q||, 1 / ||k|| (0 past the
  // last row, which zeroes every padded row's contribution).
  if (tid < kC) {
    float b = 0.f, s = 1.f;
    if (tid < rows) {
      b = 1.f / (1.f + __expf(-from_bf16(braw[(t0 + tid) * sb_t + h * sb_h])));
      if constexpr (HAS_VS) s = vsc[(t0 + tid) * svs_t + h * svs_h];
    }
    s_beta[tid] = b;
    s_vs[tid] = s;
  }
#pragma unroll
  for (int r = 0; r < kC / 8; ++r) {
    const int t = wave * (kC / 8) + r;
    float sq = 0.f, sk = 0.f;
    if (t < rows) {
      const uint2 a = *reinterpret_cast<const uint2*>(qh + t * sq_t + lane * 4);
      const uint2 b = *reinterpret_cast<const uint2*>(kh + t * sk_t + lane * 4);
      const float qa[4] = {bf16_lo(a.x), bf16_hi(a.x), bf16_lo(a.y), bf16_hi(a.y)};
      const float kb[4] = {bf16_lo(b.x), bf16_hi(b.x), bf16_lo(b.y), bf16_hi(b.y)};
#pragma unroll
      for (int e = 0; e < 4; ++e) sq = fmaf(qa[e], qa[e], sq), sk = fmaf(kb[e], kb[e], sk);
    }
    sq = group_sum(sq);
    sk = group_sum(sk);
    if (lane == 0) {
      s_rq[t] = t < rows ? 1.f / sqrtf(sq + eps) : 0.f;
      s_rk[t] = t < rows ? 1.f / sqrtf(sk + eps) : 0.f;
    }
  }

  // Decays: thread (c, half) holds rows half * 32 .. + 31 of channel c. Rows
  // past the last add nothing, so G[63] = G[last row].
  const int gc = tid % kD, ghalf = tid / kD;
  float g[kC / 2];
  {
    const float a = __expf(a_log[h]), bias = dt_bias[h * kD + gc];
    const uint16_t* gp = graw + t0 * sg_t + int64_t(h) * sg_h + gc;
    float run = 0.f;
#pragma unroll
    for (int r = 0; r < kC / 2; ++r) {
      const int t = ghalf * (kC / 2) + r;
      float x = 0.f;
      if (t < rows) x = lower_bound / (1.f + __expf(-a * (from_bf16(gp[t * sg_t]) + bias)));
      run += x;
      g[r] = run;
    }
    if (ghalf == 0) s_tot[gc] = run;
  }
  barrier();
  {
    const float base = ghalf ? s_tot[gc] : 0.f;
#pragma unroll
    for (int r = 0; r < kC / 2; ++r) g[r] = (g[r] + base) * kRcpLn2;
    if (ghalf == 1) s_gl[gc] = g[kC / 2 - 1];
  }

  // 136 threads own a lower 4x4 tile of P / M, the other 120 an upper one.
  int ti, tj;
  const bool lower = tid < 136;
  if (lower) {
    lower_tile(tid, ti, tj);
  } else {
    // Strictly lower tiles in order (1,0), (2,0), (2,1), ...: index u ->
    // (a, b) with a > b; the upper tile is its mirror (b, a).
    const int u = tid - 136;
    int ai = static_cast<int>((1.f + sqrtf(1.f + 8.f * u)) * 0.5f);
    while (ai * (ai - 1) / 2 > u) --ai;
    while ((ai + 1) * ai / 2 <= u) ++ai;
    ti = u - ai * (ai - 1) / 2;
    tj = ai;
  }
  const int i0 = ti * 4, j0 = tj * 4;
  float accq[4][4] = {}, acck[4][4] = {};

  for (int p = 0; p < 2; ++p) {
    if (p) barrier();  // the previous half is done with R1
    // This half's decays, normalized q / k, all [c][t].
    if (gc / (kD / 2) == p) {
      float* dst = s_gt + (gc % (kD / 2)) * kPG + ghalf * (kC / 2);
#pragma unroll
      for (int r = 0; r < kC / 2; r += 4)
        *reinterpret_cast<float4*>(dst + r) = make_float4(g[r], g[r + 1], g[r + 2], g[r + 3]);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int ch = tid + i * kThreads, t = ch % kC, c8 = (ch / kC) * 8;
      u32x4 qa = {0, 0, 0, 0}, ka = {0, 0, 0, 0};
      if (t < rows) {
        qa = *reinterpret_cast<const u32x4*>(qh + t * sq_t + p * (kD / 2) + c8);
        ka = *reinterpret_cast<const u32x4*>(kh + t * sk_t + p * (kD / 2) + c8);
      }
      const float rq = s_rq[t], rk = s_rk[t];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        s_qt[(c8 + e) * kPC + t] = to_bf16(bf16_at(qa, e) * rq);
        s_kt[(c8 + e) * kPC + t] = to_bf16(bf16_at(ka, e) * rk);
      }
    }
    barrier();

    // (k 2^(G_last - G))^T to the workspace, (beta k 2^G)^T to LDS: 8 rows of
    // one channel per item.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int it = tid + i * kThreads, cl = it / 8, tg = (it % 8) * 8;
      const int cglob = p * (kD / 2) + cl;
      const float gl = s_gl[cglob];
      const float4 ga = *reinterpret_cast<const float4*>(s_gt + cl * kPG + tg);
      const float4 gb = *reinterpret_cast<const float4*>(s_gt + cl * kPG + tg + 4);
      const float gv[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
      const u32x4 kv = *reinterpret_cast<const u32x4*>(s_kt + cl * kPC + tg);
      u32x4 kl, kb;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const float k0 = bf16_at(kv, e), k1 = bf16_at(kv, e + 1);
        kl[e / 2] = pack_bf16x2(k0 * exp2_raw(gl - gv[e]), k1 * exp2_raw(gl - gv[e + 1]));
        kb[e / 2] = pack_bf16x2(k0 * s_beta[tg + e] * exp2_raw(gv[e]),
                                k1 * s_beta[tg + e + 1] * exp2_raw(gv[e + 1]));
      }
      *reinterpret_cast<u32x4*>(wsb + kWsKl + cglob * kC + tg) = kl;
      *reinterpret_cast<u32x4*>(s_kbt + cglob * kPC + tg) = kb;
    }
    // scale q 2^G, [t][c]: 8 channels of one row per item.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int it = tid + i * kThreads, t = it % kC, cg = (it / kC) * 8;
      u32x4 qg;
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const float a0 = bf16r(from_bf16(s_qt[(cg + e) * kPC + t]) * scale);
        const float a1 = bf16r(from_bf16(s_qt[(cg + e + 1) * kPC + t]) * scale);
        qg[e / 2] = pack_bf16x2(a0 * exp2_raw(s_gt[(cg + e) * kPG + t]),
                                a1 * exp2_raw(s_gt[(cg + e + 1) * kPG + t]));
      }
      *reinterpret_cast<u32x4*>(wsb + kWsQ + t * kD + p * (kD / 2) + cg) = qg;
    }
    // This half's share of the P and M sums: around the tile's first row r,
    // q_i k_j 2^(G_i - G_j) = (q_i 2^(G_i - G_r)) (k_j 2^(G_r - G_j)).
    if (lower) {
#pragma unroll 2
      for (int cl = 0; cl < kD / 2; ++cl) {
        const float4 gi = *reinterpret_cast<const float4*>(s_gt + cl * kPG + i0);
        const float4 gj = *reinterpret_cast<const float4*>(s_gt + cl * kPG + j0);
        const uint2 qi = *reinterpret_cast<const uint2*>(s_qt + cl * kPC + i0);
        const uint2 ki = *reinterpret_cast<const uint2*>(s_kt + cl * kPC + i0);
        const uint2 kj = *reinterpret_cast<const uint2*>(s_kt + cl * kPC + j0);
        const float r = gi.x;
        const float fi[4] = {1.f, exp2_raw(gi.y - r), exp2_raw(gi.z - r), exp2_raw(gi.w - r)};
        const float fj[4] = {exp2_raw(r - gj.x), exp2_raw(r - gj.y), exp2_raw(r - gj.z),
                             exp2_raw(r - gj.w)};
        const float qv[4] = {bf16_lo(qi.x), bf16_hi(qi.x), bf16_lo(qi.y), bf16_hi(qi.y)};
        const float kv[4] = {bf16_lo(ki.x), bf16_hi(ki.x), bf16_lo(ki.y), bf16_hi(ki.y)};
        const float kw[4] = {bf16_lo(kj.x), bf16_hi(kj.x), bf16_lo(kj.y), bf16_hi(kj.y)};
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float kc = kw[b] * fj[b];
#pragma unroll
          for (int a = 0; a < 4; ++a) {
            accq[a][b] = fmaf(qv[a] * fi[a], kc, accq[a][b]);
            acck[a][b] = fmaf(kv[a] * fi[a], kc, acck[a][b]);
          }
        }
      }
    }
  }

  // v rows for the u GEMM, in flight during the solve.
  u32x4 rv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int ch = tid + i * kThreads, t = ch % kC, c8 = (ch / kC) * 8;
    rv[i] = t < rows ? *reinterpret_cast<const u32x4*>(vh + t * sv_t + c8) : u32x4{0, 0, 0, 0};
  }
  if (tid < kD) egl_out[(int64_t(chunk) * hv + h) * kD + egl_slot(tid)] = exp2_raw(s_gl[tid]);
  barrier();  // R1 is free: P to the workspace, M to LDS

#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const int i = i0 + a;
    float pv[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int j = j0 + b;
      pv[b] = lower && i >= j ? scale * accq[a][b] : 0.f;
      s_m[i][j] = lower && i > j ? s_beta[i] * acck[a][b] : 0.f;
    }
    *reinterpret_cast<uint2*>(wsb + kWsP + i * kC + j0) =
        make_uint2(pack_bf16x2(pv[0], pv[1]), pack_bf16x2(pv[2], pv[3]));
  }
  for (int idx = tid; idx < kC * kC; idx += kThreads) s_x[idx / kC][idx % kC] = 0.f;
  barrier();

  // X = (I + M)^-1 by 16x16 blocks in fp32: diagonal blocks by forward
  // substitution, then for each block distance d
  // X_ij = -X_ii sum_{k=j..i-1} M_ik X_kj (the sum lands in X_ij first; the
  // product goes through registers).
  if (tid < kC) {
    const int blk = tid / 16, c = tid % 16, o = blk * 16;
    float x[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      float acc = r == c ? 1.f : 0.f;
#pragma unroll
      for (int j = 0; j < r; ++j) acc -= s_m[o + r][o + j] * x[j];
      x[r] = r < c ? 0.f : acc;
      s_x[o + r][o + c] = x[r];
    }
  }
  barrier();
  for (int d = 1; d < kC / 16; ++d) {
    const int nblk = kC / 16 - d;
    for (int idx = tid; idx < nblk * 256; idx += kThreads) {
      const int j = idx / 256, i = j + d, r = (idx % 256) / 16, c = idx % 16;
      float acc = 0.f;
      for (int kk = j * 16; kk < i * 16; ++kk) acc += s_m[i * 16 + r][kk] * s_x[kk][j * 16 + c];
      s_x[i * 16 + r][j * 16 + c] = acc;
    }
    barrier();
    float out[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      const int idx = tid + s * kThreads;
      out[s] = 0.f;
      if (idx < nblk * 256) {
        const int j = idx / 256, i = j + d, r = (idx % 256) / 16, c = idx % 16;
        float acc = 0.f;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk)
          acc -= s_x[i * 16 + r][i * 16 + kk] * s_x[i * 16 + kk][j * 16 + c];
        out[s] = acc;
      }
    }
    barrier();
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      const int idx = tid + s * kThreads;
      if (idx < nblk * 256) {
        const int j = idx / 256, i = j + d, r = (idx % 256) / 16, c = idx % 16;
        s_x[i * 16 + r][j * 16 + c] = out[s];
      }
    }
    barrier();
  }
  // A (bf16) over M, which is dead; then (beta v)^T over X.
  for (int idx = tid; idx < kC * kC / 2; idx += kThreads) {
    const int i = idx / (kC / 2), j = (idx % (kC / 2)) * 2;
    *reinterpret_cast<uint32_t*>(s_a + i * kPC + j) = pack_bf16x2(s_x[i][j], s_x[i][j + 1]);
  }
  barrier();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int ch = tid + i * kThreads, t = ch % kC, c8 = (ch / kC) * 8;
    const float b = s_beta[t], s = s_vs[t];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float x = bf16_at(rv[i], e);
      if constexpr (HAS_VS) x = bf16r(x * s);
      s_vbt[(c8 + e) * kPC + t] = to_bf16(x * b);
    }
  }
  barrier();

  // w = A (beta k 2^G), u = A (beta v): wave -> row tile wave / 2, column
  // tiles (wave % 2) * 4 + 0..3.
  const int rt = wave / 2, ct0 = (wave % 2) * 4;
  f32x8 wacc[4] = {}, uacc[4] = {};
#pragma unroll
  for (int kk = 0; kk < kC / 16; ++kk) {
    const bf16x16 af = load_frag_bf16(s_a + rt * 16 * kPC + kk * 16, kPC, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int ct = ct0 + j;
      wacc[j] = wmma_bf16(af, load_frag_bf16(s_kbt + ct * 16 * kPC + kk * 16, kPC, lane), wacc[j]);
      uacc[j] = wmma_bf16(af, load_frag_bf16(s_vbt + ct * 16 * kPC + kk * 16, kPC, lane), uacc[j]);
    }
  }
  // u in accumulator order: one 16-byte store per lane and tile.
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    u32x4 pk;
#pragma unroll
    for (int e = 0; e < 8; e += 2) pk[e / 2] = pack_bf16x2(uacc[j][e], uacc[j][e + 1]);
    *reinterpret_cast<u32x4*>(wsb + kWsU + ((rt * 8 + ct0 + j) * kWave + lane) * 8) = pk;
  }
  barrier();  // every wave is done reading s_kbt: stage w there, row-major
  uint16_t* s_w = s_kbt;
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      s_w[(rt * 16 + acc_row(e, lane)) * kPD + (ct0 + j) * 16 + acc_col(lane)] = to_bf16(wacc[j][e]);
  barrier();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int ch = tid + i * kThreads, r = ch / 16, c8 = (ch % 16) * 8;
    *reinterpret_cast<u32x4*>(wsb + kWsW + r * kD + c8) =
        *reinterpret_cast<const u32x4*>(s_w + r * kPD + c8);
  }
}

// ---------------------------------------------------------------- kernel 2

template <typename StateT>
__device__ __forceinline__ float load_state1(const StateT* p, int64_t i);
template <>
__device__ __forceinline__ float load_state1<float>(const float* p, int64_t i) {
  return p[i];
}
template <>
__device__ __forceinline__ float load_state1<uint16_t>(const uint16_t* p, int64_t i) {
  return from_bf16(p[i]);
}
template <typename StateT>
__device__ __forceinline__ void store_state1(StateT* p, int64_t i, float v);
template <>
__device__ __forceinline__ void store_state1<float>(float* p, int64_t i, float v) {
  p[i] = v;
}
template <>
__device__ __forceinline__ void store_state1<uint16_t>(uint16_t* p, int64_t i, float v) {
  p[i] = to_bf16(v);
}

// LDS: pool phase 1 holds S^T, w and scale q 2^G for X = w S and QS; phase 2
// (after a barrier) P, (k 2^(G_last - G))^T and Vn^T.
template <int BV, typename StateT>
__global__ __launch_bounds__(kThreads) void kda_chunk_scan_kernel(
    uint16_t* __restrict__ o, float* __restrict__ final_state, StateT* __restrict__ ckpt,
    const int32_t* __restrict__ ckpt_off, const StateT* __restrict__ init_state,
    const uint16_t* __restrict__ ws, const float* __restrict__ egl,
    const int32_t* __restrict__ cu, const int32_t* __restrict__ chunk_off, int hv,
    int64_t so_t, int64_t so_h) {
  constexpr int kNT = BV / 32;  // [16 t][16 v] output tiles per wave
  constexpr int kNS = BV / 16;  // [16 d][16 v] state tiles per wave
  constexpr int kPool1 = (BV + 2 * kC) * kPD, kPool2 = (kC + kD + BV) * kPC;
  static_assert(kPool2 <= kPool1, "phase 2 fits phase 1");
  __shared__ __attribute__((aligned(16))) uint16_t s_pool[kPool1];
  __shared__ float s_egl[kD];
  uint16_t* s_st = s_pool;                  // [BV v][kPD], S^T (bf16)
  uint16_t* s_w = s_pool + BV * kPD;        // [64 t][kPD]
  uint16_t* s_q = s_w + kC * kPD;           // [64 t][kPD]
  uint16_t* s_p = s_pool;                   // [64 t][kPC]
  uint16_t* s_kl = s_pool + kC * kPC;       // [128 d][kPC]
  uint16_t* s_vnt = s_kl + kD * kPC;        // [BV v][kPC]

  // V slice fastest, then head: the slices of a head share its workspace
  // reads through L2.
  const int vbase = blockIdx.x * BV, h = blockIdx.y, n = blockIdx.z;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int tt = wave / 2, tv0 = (wave % 2) * kNT;  // output tiles [tt][tv0 + j]
  const int dt = wave;                              // state tiles [dt][j]

  const int64_t state_off = (int64_t(n) * hv + h) * kD * kD;
  f32x8 s_acc[kNS];
#pragma unroll
  for (int j = 0; j < kNS; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int d = dt * 16 + acc_row(e, lane), vv = vbase + j * 16 + acc_col(lane);
      s_acc[j][e] = load_state1(init_state, state_off + int64_t(vv) * kD + d);
    }

  const int seq_t0 = cu[n], seq_len = cu[n + 1] - seq_t0;
  const int nchunks = (seq_len + kC - 1) / kC;
  int ckpt_chunk = -1;
  if (ckpt != nullptr) {
    const int oc = ckpt_off[n];
    if (oc > 0 && oc % kC == 0 && oc < seq_len) ckpt_chunk = oc / kC;
  }

  u32x4 rw[4], rq[4], rp[2], rkl[4], ru[kNT];
  float re = 0.f;
  auto ws_of = [&](int c) { return ws + (int64_t(chunk_off[n] + c) * hv + h) * kWsElems; };
  auto prefetch_wq = [&](int c) {
    const uint16_t* b = ws_of(c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int ch = tid + i * kThreads;
      rw[i] = *reinterpret_cast<const u32x4*>(b + kWsW + ch * 8);
      rq[i] = *reinterpret_cast<const u32x4*>(b + kWsQ + ch * 8);
    }
  };
  auto prefetch_pku = [&](int c) {
    const uint16_t* b = ws_of(c);
#pragma unroll
    for (int i = 0; i < 2; ++i)
      rp[i] = *reinterpret_cast<const u32x4*>(b + kWsP + (tid + i * kThreads) * 8);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      rkl[i] = *reinterpret_cast<const u32x4*>(b + kWsKl + (tid + i * kThreads) * 8);
#pragma unroll
    for (int j = 0; j < kNT; ++j) {
      const int tile = tt * 8 + vbase / 16 + tv0 + j;
      ru[j] = *reinterpret_cast<const u32x4*>(b + kWsU + (tile * kWave + lane) * 8);
    }
    if (tid < kD) re = egl[(int64_t(chunk_off[n] + c) * hv + h) * kD + egl_slot(tid)];
  };
  if (nchunks > 0) {
    prefetch_wq(0);
    prefetch_pku(0);
  }

  for (int c = 0; c < nchunks; ++c) {
    const int64_t t0 = seq_t0 + int64_t(c) * kC;
    const int rows = min(kC, seq_len - c * kC);
    const bool more = c + 1 < nchunks;
    if (c == ckpt_chunk) {
      // The state entering this chunk, from the fp32 accumulator.
#pragma unroll
      for (int j = 0; j < kNS; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int d = dt * 16 + acc_row(e, lane), vv = vbase + j * 16 + acc_col(lane);
          store_state1(ckpt, state_off + int64_t(vv) * kD + d, s_acc[j][e]);
        }
    }
    barrier();  // the previous chunk is done with every LDS tile
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int ch = tid + i * kThreads, r = ch / 16, c8 = (ch % 16) * 8;
      *reinterpret_cast<u32x4*>(s_w + r * kPD + c8) = rw[i];
      *reinterpret_cast<u32x4*>(s_q + r * kPD + c8) = rq[i];
    }
#pragma unroll
    for (int j = 0; j < kNS; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        s_st[(j * 16 + acc_col(lane)) * kPD + dt * 16 + acc_row(e, lane)] = to_bf16(s_acc[j][e]);
    barrier();
    if (more) prefetch_wq(c + 1);

    // X = w S and QS = (scale q 2^G) S for this wave's [16 t][16 v] tiles.
    f32x8 x_acc[kNT] = {}, qs_acc[kNT] = {};
#pragma unroll
    for (int d = 0; d < kD; d += 16) {
      const bf16x16 wa = load_frag_bf16(s_w + tt * 16 * kPD + d, kPD, lane);
      const bf16x16 qa = load_frag_bf16(s_q + tt * 16 * kPD + d, kPD, lane);
#pragma unroll
      for (int j = 0; j < kNT; ++j) {
        const bf16x16 sb = load_frag_bf16(s_st + (tv0 + j) * 16 * kPD + d, kPD, lane);
        x_acc[j] = wmma_bf16(wa, sb, x_acc[j]);
        qs_acc[j] = wmma_bf16(qa, sb, qs_acc[j]);
      }
    }
    // Vn = u - X (bf16).
    uint16_t vn[kNT][8];
#pragma unroll
    for (int j = 0; j < kNT; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) vn[j][e] = to_bf16(bf16_at(ru[j], e) - x_acc[j][e]);
    barrier();  // phase 1 tiles are free

#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int ch = tid + i * kThreads, r = ch / 8, c8 = (ch % 8) * 8;
      *reinterpret_cast<u32x4*>(s_p + r * kPC + c8) = rp[i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int ch = tid + i * kThreads, r = ch / 8, c8 = (ch % 8) * 8;
      *reinterpret_cast<u32x4*>(s_kl + r * kPC + c8) = rkl[i];
    }
#pragma unroll
    for (int j = 0; j < kNT; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        s_vnt[((tv0 + j) * 16 + acc_col(lane)) * kPC + tt * 16 + acc_row(e, lane)] = vn[j][e];
    if (tid < kD) s_egl[tid] = re;
    barrier();  // P, (k 2^(G_last - G))^T, Vn^T complete
    if (more) prefetch_pku(c + 1);

    // O = QS + P Vn
#pragma unroll
    for (int jj = 0; jj < kC; jj += 16) {
      const bf16x16 pa = load_frag_bf16(s_p + tt * 16 * kPC + jj, kPC, lane);
#pragma unroll
      for (int j = 0; j < kNT; ++j)
        qs_acc[j] = wmma_bf16(pa, load_frag_bf16(s_vnt + (tv0 + j) * 16 * kPC + jj, kPC, lane),
                              qs_acc[j]);
    }
#pragma unroll
    for (int j = 0; j < kNT; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = tt * 16 + acc_row(e, lane);
        if (t < rows)
          o[(t0 + t) * so_t + h * so_h + vbase + (tv0 + j) * 16 + acc_col(lane)] =
              to_bf16(qs_acc[j][e]);
      }

    // S = 2^G_last S + (k 2^(G_last - G))^T Vn
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float f = s_egl[dt * 16 + acc_row(e, lane)];
#pragma unroll
      for (int j = 0; j < kNS; ++j) s_acc[j][e] *= f;
    }
#pragma unroll
    for (int t = 0; t < kC; t += 16) {
      const bf16x16 ka = load_frag_bf16(s_kl + dt * 16 * kPC + t, kPC, lane);
#pragma unroll
      for (int j = 0; j < kNS; ++j)
        s_acc[j] = wmma_bf16(ka, load_frag_bf16(s_vnt + j * 16 * kPC + t, kPC, lane), s_acc[j]);
    }
  }

#pragma unroll
  for (int j = 0; j < kNS; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int d = dt * 16 + acc_row(e, lane), vv = vbase + j * 16 + acc_col(lane);
      final_state[state_off + int64_t(vv) * kD + d] = s_acc[j][e];
    }
}

// The accumulator tile D (element e of lane l = D[2e + l / 16][l % 16]) as
// the bf16 B fragment of the product A D (lane l holds D[0..15][l % 16]): each
// lane keeps its own rows and takes the other parity from the same lane of the
// other half.
__device__ __forceinline__ bf16x16 acc_to_bfrag(const f32x8& d, bool upper) {
  uint32_t own[4], oth[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    own[i] = pack_bf16x2(d[2 * i], d[2 * i + 1]);
    oth[i] = uint32_t(__builtin_amdgcn_permlanex16(int(own[i]), int(own[i]), permlane_identity_lo,
                                                   permlane_identity_hi, false, false));
  }
  uint32_t w[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // Row 2j sits in the lower half's element j, row 2j + 1 in the upper's.
    const uint32_t lo_src = upper ? oth[i] : own[i];
    const uint32_t hi_src = upper ? own[i] : oth[i];
    w[2 * i] = __builtin_amdgcn_perm(hi_src, lo_src, 0x05040100u);
    w[2 * i + 1] = __builtin_amdgcn_perm(hi_src, lo_src, 0x07060302u);
  }
  bf16x16 f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    f[2 * i] = static_cast<short>(w[i] & 0xffffu);
    f[2 * i + 1] = static_cast<short>(w[i] >> 16);
  }
  return f;
}

// grid (heads, sequences), 8 waves: wave vt owns V columns [16 vt, 16 vt + 16)
// of the state for every key row d (accumulator tile dt holds S[16 dt + m][v]).
// Per chunk, with S the state at its start (bf16 as the operand):
//   X = w S, QS = (scale q 2^G) S, Vn = bf16(u - X),
//   O = QS + P Vn (P lower triangular: only tiles j <= t),
//   S = 2^G_last S + (k 2^(G_last - G))^T Vn.
template <typename StateT>
__global__ __launch_bounds__(kThreads) void kda_chunk_scan_wave_kernel(
    uint16_t* __restrict__ o, float* __restrict__ final_state, StateT* __restrict__ ckpt,
    const int32_t* __restrict__ ckpt_off, const StateT* __restrict__ init_state,
    const uint16_t* __restrict__ ws, const float* __restrict__ egl,
    const int32_t* __restrict__ cu, const int32_t* __restrict__ chunk_off, int hv,
    int64_t so_t, int64_t so_h) {
  constexpr int kTT = kC / 16;  // 4 row tiles of a chunk
  constexpr int kDT = kD / 16;  // 8 key tiles
  const int h = blockIdx.x, n = blockIdx.y;
  const int lane = threadIdx.x % kWave, vt = threadIdx.x / kWave;
  const int lo = lane % 16, hi = lane / 16;
  const bool upper = hi != 0;
  const int vcol = vt * 16 + lo;

  // This lane's state row v = vcol at key d = 16 dt + 2 e + hi: base + 16 dt + 2 e.
  const int64_t lane_off = (int64_t(n) * hv + h) * kD * kD + int64_t(vcol) * kD + hi;
  f32x8 sacc[kDT];
  {
    const StateT* p = init_state + lane_off;
#pragma unroll
    for (int dt = 0; dt < kDT; ++dt)
#pragma unroll
      for (int e = 0; e < 8; ++e) sacc[dt][e] = load_state1(p, dt * 16 + 2 * e);
  }

  const int seq_t0 = cu[n], seq_len = cu[n + 1] - seq_t0;
  const int nchunks = (seq_len + kC - 1) / kC;
  int ckpt_chunk = -1;
  if (ckpt != nullptr) {
    const int oc = ckpt_off[n];
    if (oc > 0 && oc % kC == 0 && oc < seq_len) ckpt_chunk = oc / kC;
  }
  typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

  for (int c = 0; c < nchunks; ++c) {
    const int64_t t0 = seq_t0 + int64_t(c) * kC;
    const int rows = min(kC, seq_len - c * kC);
    const int64_t wsi = int64_t(chunk_off[n] + c) * hv + h;
    const uint16_t* b = ws + wsi * kWsElems;
    if (c == ckpt_chunk) {
      // The state entering this chunk, from the fp32 accumulator.
      // (Opaque copies: the compiler would otherwise share the bf16 rounding
      // with the B fragments below and keep 64 rounded values live.)
      StateT* p = ckpt + lane_off;
#pragma unroll
      for (int dt = 0; dt < kDT; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float xv = sacc[dt][e];
          asm volatile("" : "+v"(xv));
          store_state1(p, dt * 16 + 2 * e, xv);
        }
    }

    // X = w S and QS = (scale q 2^G) S, one key tile of S at a time. The
    // scheduling barriers keep the compiler from hoisting every fragment load
    // of the chunk at once (it spilled).
    f32x8 x[kTT], qs[kTT];
#pragma unroll
    for (int tt = 0; tt < kTT; ++tt) x[tt] = qs[tt] = f32x8{};
#pragma unroll
    for (int dt = 0; dt < kDT; ++dt) {
      __builtin_amdgcn_sched_barrier(0);
      const bf16x16 sb = acc_to_bfrag(sacc[dt], upper);
#pragma unroll
      for (int tt = 0; tt < kTT; ++tt) {
        x[tt] = wmma_bf16(load_frag_bf16(b + kWsW + tt * 16 * kD + dt * 16, kD, lane), sb, x[tt]);
        qs[tt] = wmma_bf16(load_frag_bf16(b + kWsQ + tt * 16 * kD + dt * 16, kD, lane), sb, qs[tt]);
      }
    }

    // Vn = bf16(u - X) as B fragments; O = QS + P Vn, row tile by row tile.
    bf16x16 vb[kTT];
#pragma unroll
    for (int tt = 0; tt < kTT; ++tt) {
      __builtin_amdgcn_sched_barrier(0);
      const u32x4 ru =
          *reinterpret_cast<const u32x4*>(b + kWsU + ((tt * 8 + vt) * kWave + lane) * 8);
      f32x8 vn;
#pragma unroll
      for (int e = 0; e < 8; ++e) vn[e] = bf16r(bf16_at(ru, e) - x[tt][e]);
      vb[tt] = acc_to_bfrag(vn, upper);
      f32x8 oacc = qs[tt];
#pragma unroll
      for (int j = 0; j <= tt; ++j)
        oacc = wmma_bf16(load_frag_bf16(b + kWsP + tt * 16 * kC + j * 16, kC, lane), vb[j], oacc);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = tt * 16 + 2 * e + hi;
        if (t < rows) o[(t0 + t) * so_t + h * so_h + vcol] = to_bf16(oacc[e]);
      }
    }

    // S = 2^G_last S + (k 2^(G_last - G))^T Vn.
    const float* eg = egl + wsi * kD + hi * 8;
#pragma unroll
    for (int dt = 0; dt < kDT; ++dt) {
      __builtin_amdgcn_sched_barrier(0);
      const float4 f0 = *reinterpret_cast<const float4*>(eg + dt * 16);
      const float4 f1 = *reinterpret_cast<const float4*>(eg + dt * 16 + 4);
      const float f[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
#pragma unroll
      for (int e = 0; e < 8; ++e) sacc[dt][e] *= f[e];
#pragma unroll
      for (int tt = 0; tt < kTT; ++tt)
        sacc[dt] = wmma_bf16(load_frag_bf16(b + kWsKl + dt * 16 * kC + tt * 16, kC, lane), vb[tt],
                             sacc[dt]);
    }
  }

  float* fp = final_state + lane_off;
#pragma unroll
  for (int dt = 0; dt < kDT; ++dt)
#pragma unroll
    for (int e = 0; e < 8; ++e) fp[dt * 16 + 2 * e] = sacc[dt][e];
}

void check_heads(const torch::Tensor& t, const char* name, int64_t heads) {
  TORCH_CHECK(t.dim() == 3 && t.size(1) == heads && t.size(2) == kD && t.stride(2) == 1, name,
              " must be [T, H, 128] with a contiguous last dim");
  TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must be bf16");
  TORCH_CHECK(t.stride(0) % 8 == 0 && t.stride(1) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              name, " needs 16-byte aligned rows");
}

}  // namespace

// o, q, k, v: [T, H, 128] bf16 (any token / head strides, 16-byte aligned
// rows); raw_g: [T, H, 128] bf16 (the f_b projection, before the bias);
// raw_beta: [T, H] bf16; v_scale: optional [T, H] fp32 that scales v (rounded
// to bf16) before beta; A_log: [H] fp32; dt_bias: [H * 128] fp32;
// initial_state: [N, H, 128 (V), 128 (K)] fp32 or bf16 (contiguous);
// final_state: [N, H, 128, 128] fp32; checkpoint_state (optional, the state
// dtype, [N, H, 128, 128]) receives the state after checkpoint_offsets[n]
// (int32 [N]) tokens of sequence n when that is a multiple of 64 inside it;
// cu_seqlens: int32 [N + 1]; chunk_offsets: int32 [N + 1], cumulative
// ceil(len / 64); max_chunks: any upper bound on chunk_offsets[N]; ws: bf16
// workspace >= [max_chunks, H, 4 * 64 * 128 + 64 * 64]; egl: fp32 workspace
// >= [max_chunks, H, 128].
void kda_chunk_fwd_k128_v128_c64_bf16(
    torch::Tensor& o, torch::Tensor& final_state,
    const std::optional<torch::Tensor>& checkpoint_state,
    const std::optional<torch::Tensor>& checkpoint_offsets, torch::Tensor& ws,
    torch::Tensor& egl, const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& raw_g, const torch::Tensor& raw_beta,
    const std::optional<torch::Tensor>& v_scale, const torch::Tensor& A_log,
    const torch::Tensor& dt_bias, const torch::Tensor& initial_state,
    const torch::Tensor& cu_seqlens, const torch::Tensor& chunk_offsets, int64_t max_chunks,
    double scale, double lower_bound) {
  const int64_t heads = q.size(1), tokens = q.size(0), nseq = cu_seqlens.numel() - 1;
  check_heads(q, "q", heads);
  check_heads(k, "k", heads);
  check_heads(v, "v", heads);
  check_heads(o, "o", heads);
  TORCH_CHECK(k.size(0) == tokens && v.size(0) == tokens && o.size(0) == tokens,
              "q/k/v/o token counts differ");
  TORCH_CHECK(raw_g.dim() == 3 && raw_g.size(0) == tokens && raw_g.size(1) == heads &&
                  raw_g.size(2) == kD && raw_g.stride(2) == 1 &&
                  raw_g.scalar_type() == at::kBFloat16,
              "raw_g must be bf16 [T, H, 128] with a contiguous last dim");
  TORCH_CHECK(raw_beta.dim() == 2 && raw_beta.size(0) == tokens && raw_beta.size(1) == heads &&
                  raw_beta.scalar_type() == at::kBFloat16,
              "raw_beta must be bf16 [T, H]");
  if (v_scale.has_value())
    TORCH_CHECK(v_scale->dim() == 2 && v_scale->size(0) == tokens && v_scale->size(1) == heads &&
                    v_scale->scalar_type() == at::kFloat,
                "v_scale must be fp32 [T, H]");
  TORCH_CHECK(A_log.scalar_type() == at::kFloat && A_log.is_contiguous() && A_log.numel() == heads,
              "A_log must be contiguous fp32 [H]");
  TORCH_CHECK(dt_bias.scalar_type() == at::kFloat && dt_bias.is_contiguous() &&
                  dt_bias.numel() == heads * kD,
              "dt_bias must be contiguous fp32 [H * 128]");
  const auto state_dtype = initial_state.scalar_type();
  TORCH_CHECK(state_dtype == at::kFloat || state_dtype == at::kBFloat16,
              "state must be fp32 or bf16");
  auto check_state = [&](const torch::Tensor& t, at::ScalarType dt, const char* name) {
    TORCH_CHECK(t.scalar_type() == dt && t.is_contiguous() && t.dim() == 4 &&
                    t.size(0) == nseq && t.size(1) == heads && t.size(2) == kD &&
                    t.size(3) == kD,
                name, " must be contiguous [N, H, 128, 128]");
  };
  check_state(initial_state, state_dtype, "initial_state");
  check_state(final_state, at::kFloat, "final_state (fp32)");
  TORCH_CHECK(checkpoint_state.has_value() == checkpoint_offsets.has_value(),
              "checkpoint_state and checkpoint_offsets come together");
  if (checkpoint_state.has_value()) {
    check_state(*checkpoint_state, state_dtype, "checkpoint_state (state dtype)");
    TORCH_CHECK(checkpoint_offsets->scalar_type() == at::kInt &&
                    checkpoint_offsets->is_contiguous() && checkpoint_offsets->numel() == nseq,
                "checkpoint_offsets must be contiguous int32 [N]");
  }
  TORCH_CHECK(cu_seqlens.scalar_type() == at::kInt && chunk_offsets.scalar_type() == at::kInt &&
                  cu_seqlens.is_contiguous() && chunk_offsets.is_contiguous() &&
                  chunk_offsets.numel() == nseq + 1,
              "cu_seqlens / chunk_offsets must be contiguous int32 [N + 1]");
  if (nseq == 0) return;
  if (max_chunks == 0) {
    final_state.copy_(initial_state);
    return;
  }
  TORCH_CHECK(ws.scalar_type() == at::kBFloat16 && ws.is_contiguous() &&
                  ws.numel() >= max_chunks * heads * kWsElems,
              "ws must be contiguous bf16 >= [max_chunks, H, ", kWsElems, "]");
  TORCH_CHECK(egl.scalar_type() == at::kFloat && egl.is_contiguous() &&
                  egl.numel() >= max_chunks * heads * kD,
              "egl must be contiguous fp32 >= [max_chunks, H, 128]");

  auto stream = at::hip::getCurrentHIPStream();
  const auto* bp = reinterpret_cast<const uint16_t*>(raw_beta.data_ptr());
  const float* vsp = v_scale.has_value() ? v_scale->data_ptr<float>() : nullptr;
  const int64_t svs_t = v_scale.has_value() ? v_scale->stride(0) : 0;
  const int64_t svs_h = v_scale.has_value() ? v_scale->stride(1) : 0;
#define STRIX_KDA_PREP(VS)                                                                  \
  kda_chunk_prep_kernel<VS><<<dim3(heads, max_chunks), kThreads, 0, stream>>>(              \
      reinterpret_cast<uint16_t*>(ws.data_ptr()), egl.data_ptr<float>(),                    \
      reinterpret_cast<const uint16_t*>(q.data_ptr()),                                      \
      reinterpret_cast<const uint16_t*>(k.data_ptr()),                                      \
      reinterpret_cast<const uint16_t*>(v.data_ptr()),                                      \
      reinterpret_cast<const uint16_t*>(raw_g.data_ptr()), bp, vsp, A_log.data_ptr<float>(), \
      dt_bias.data_ptr<float>(), cu_seqlens.data_ptr<int32_t>(),                             \
      chunk_offsets.data_ptr<int32_t>(), static_cast<int>(nseq), static_cast<int>(heads),   \
      q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),         \
      raw_g.stride(0), raw_g.stride(1), raw_beta.stride(0), raw_beta.stride(1), svs_t,      \
      svs_h, static_cast<float>(scale), static_cast<float>(lower_bound), 1e-6f)
  if (vsp != nullptr)
    STRIX_KDA_PREP(true);
  else
    STRIX_KDA_PREP(false);
#undef STRIX_KDA_PREP

  constexpr int kBV = 64;
  const int32_t* ckpt_off =
      checkpoint_offsets.has_value() ? checkpoint_offsets->data_ptr<int32_t>() : nullptr;
  // STRIX_KDA_SCAN=1: the LDS scan over 64-wide V slices (A/B runs).
  const char* scan_env = std::getenv("STRIX_KDA_SCAN");
  const bool lds_scan = scan_env != nullptr && scan_env[0] == '1';
#define STRIX_KDA_SCAN_ARGS(StateT)                                                          \
  reinterpret_cast<uint16_t*>(o.data_ptr()), final_state.data_ptr<float>(),                  \
      checkpoint_state.has_value() ? reinterpret_cast<StateT*>(checkpoint_state->data_ptr())  \
                                   : nullptr,                                                \
      ckpt_off, reinterpret_cast<const StateT*>(initial_state.data_ptr()),                    \
      reinterpret_cast<const uint16_t*>(ws.data_ptr()), egl.data_ptr<float>(),               \
      cu_seqlens.data_ptr<int32_t>(), chunk_offsets.data_ptr<int32_t>(),                     \
      static_cast<int>(heads), o.stride(0), o.stride(1)
#define STRIX_KDA_SCAN(StateT)                                                               \
  if (lds_scan)                                                                              \
    kda_chunk_scan_kernel<kBV, StateT><<<dim3(kD / kBV, heads, nseq), kThreads, 0, stream>>>( \
        STRIX_KDA_SCAN_ARGS(StateT));                                                        \
  else                                                                                       \
    kda_chunk_scan_wave_kernel<StateT><<<dim3(heads, nseq), kThreads, 0, stream>>>(          \
        STRIX_KDA_SCAN_ARGS(StateT))
  if (state_dtype == at::kFloat) {
    STRIX_KDA_SCAN(float);
  } else {
    STRIX_KDA_SCAN(uint16_t);
  }
#undef STRIX_KDA_SCAN
#undef STRIX_KDA_SCAN_ARGS
}

}  // namespace strix
