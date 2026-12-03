// SPDX-License-Identifier: GPL-3.0-only
// Raon-1-mini Raon_mHC residual sites (4 streams of C channels per token),
// the checkpoint's `RaonMHC.route` / `aggregate` / `mix` and the site's
// RMSNorm (modeling_raon1_mini.py, the fork's amd/mhc.py):
//
//   route:  z_r   = bf16(phi_r . flat) * rsqrt(mean(flat^2) + sel_eps)
//           t_r   = row_scale_r * z_r + bias_r              (17 rows)
//           h_pre = sigmoid(t[0:4]), h_post = post_factor * sigmoid(t[4:8])
//           E = Q Z Q^T (Z = t[8:17] as 3x3, Q Helmert 4x3),
//           rho = max(0, max(-E / B)), Phi = B + E / (1 + rho),
//           h_res = (1 - gamma) I + gamma Phi
//   aggregate + norm:
//           a = bf16(sum_i h_pre_i s_i); branch_in = bf16(a * rsqrt(mean(a^2)
//           + norm_eps) * w)
//   mix:    s'_i = bf16(sum_j h_res_ij s_j + h_post_i * branch_out)
//
// with every sum in fp32 and the checkpoint's bf16 rounding points (selector
// GEMM output, aggregate, norm output, mixed streams). The ops:
//
//  - mhc_pre_bf16: route + aggregate + norm of a site from its streams (the
//    first site of the model);
//  - mhc_post_pre_bf16: mix of site i, then route + aggregate + norm of site
//    i + 1 on the mixed streams, which are written once and read back only
//    by the aggregate;
//  - mhc_post_bf16: mix only (the last site).
//
// A workgroup owns 256 channels of every stream (C / 256 splits per token)
// and holds its 17 x 4 x 4 selector weights in registers for all the tokens
// it takes, so phi is read once per workgroup. Four row groups of 64 threads
// each take rows g, g + 4, ... of the selector; every group loads the same
// four stream values per channel (from L0) and group g stores stream g of the
// mix. Per token, the 17 dot partials and the sum of squares go to a
// workspace [T, S, 18]; then, per token, the partials are added in split
// order, the chart is computed by one thread and the aggregate + RMSNorm
// read the (mixed) streams back.
//  - Decode / verify (T <= kFusedMaxTokens): one workgroup per (token,
//    split); the workgroup that arrives last at the token's counter
//    finalizes it (one launch; the counter is reset for the next launch).
//  - Prefill: mhc_token_kernel, one pass. A workgroup of C / 4 threads owns
//    whole tokens, RAON_MHC_TB at a time: thread (split s, lane gl) holds
//    channels s * 256 + 4 gl .. + 3 of all four streams in registers, mixes
//    them, stores them once, takes all 17 selector rows of them (phi rows
//    read per token batch, from L2), and the aggregate + RMSNorm use the
//    same registers: the streams are read once and written once (the split
//    path read the mixed streams back). Every sum keeps the split path's
//    order (the same per-thread chains, 32-lane sums over the same lanes,
//    the two waves of a split, then the splits in order; the RMS sum of
//    squares as finalize's 256 threads chain it, from the bf16 aggregate in
//    LDS), so both paths give the same bits. STRIX_MHC_SPLIT=1 (or
//    RAON_MHC_TOKEN=0 at build time) keeps the split path: workgroups of up
//    to kMaxTok tokens write the partials, a second launch (a workgroup per
//    token) finalizes them.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdlib>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kN = 4;                               // streams
constexpr int kR = 2 * kN + (kN - 1) * (kN - 1);    // 17 selector rows
constexpr int kSlots = kR + 1;                      // + sum of squares
constexpr int kGroups = 4;                          // row groups
constexpr int kGroupThreads = 64;
constexpr int kThreads = kGroups * kGroupThreads;   // 256
constexpr int kWaves = kThreads / kWave;            // 8
constexpr int kVec = 4;                             // channels per thread
constexpr int kChunk = kGroupThreads * kVec;        // channels per workgroup
constexpr int kRowsPerGroup = (kR + kGroups - 1) / kGroups;  // 5
constexpr int kMaxC = 4096;
constexpr int kAggIters = kMaxC / (kThreads * kVec);  // 4
constexpr int kMaxTok = 64;                         // tokens per prefill workgroup
constexpr int kFusedMaxTokens = 64;

// Token kernel: tokens per batch, and whether prefill uses it. TB 2: 605 us
// at 2048 rows and 2344 us at 8192 (memory floor), against 623 / 2417 for TB 4
// and 731 / 2892 for TB 8 (bench/kernels/mhc.py).
#ifndef RAON_MHC_TB
#define RAON_MHC_TB 2
#endif
#ifndef RAON_MHC_TOKEN
#define RAON_MHC_TOKEN 1
#endif
constexpr int kTb = RAON_MHC_TB;
constexpr int kMaxTokThreads = kMaxC / kVec;        // 1024
constexpr int kMaxTokWaves = kMaxTokThreads / kWave;  // 32

// params (fp32): row_scale [17], bias [17], gamma, 1 - gamma, Q [4][3], B [4][4].
constexpr int kPRowScale = 0;
constexpr int kPBias = kR;
constexpr int kPGamma = 2 * kR;
constexpr int kPOneMinusGamma = 2 * kR + 1;
constexpr int kPQ = 2 * kR + 2;
constexpr int kPB = kPQ + kN * (kN - 1);
constexpr int kParams = kPB + kN * kN;  // 64
// coef (fp32, per token): h_pre [4], h_post [4], h_res [4][4].
constexpr int kCoef = 2 * kN + kN * kN;  // 24

__device__ __forceinline__ void load4(const uint16_t* p, float (&v)[kVec]) {
  const uint2 w = *reinterpret_cast<const uint2*>(p);
  v[0] = bf16_lo(w.x);
  v[1] = bf16_hi(w.x);
  v[2] = bf16_lo(w.y);
  v[3] = bf16_hi(w.y);
}

__device__ __forceinline__ void store4(uint16_t* p, const float (&v)[kVec]) {
  *reinterpret_cast<uint2*>(p) =
      make_uint2(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]));
}

__device__ __forceinline__ float round_bf16(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}

__device__ __forceinline__ float sigmoid_ref(float x) {
  return 1.f / (1.f + expf(-x));
}

// s'_i = bf16(sum_j h_res_ij s_j + h_post_i * b) for 4 channels, all streams.
__device__ __forceinline__ void mix4(float (&x)[kN][kVec], const float* cf,
                                     const float (&b)[kVec]) {
  float y[kN][kVec];
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const float hp = cf[kN + i];
#pragma unroll
    for (int e = 0; e < kVec; ++e) {
      float acc = cf[2 * kN + i * kN] * x[0][e];
#pragma unroll
      for (int j = 1; j < kN; ++j) acc = fmaf(cf[2 * kN + i * kN + j], x[j][e], acc);
      // The write-back is its own product, added once (torch: mixed + h_post * b).
      y[i][e] = round_bf16(__fadd_rn(acc, __fmul_rn(hp, b[e])));
    }
  }
#pragma unroll
  for (int i = 0; i < kN; ++i)
#pragma unroll
    for (int e = 0; e < kVec; ++e) x[i][e] = y[i][e];
}

// The chart of one token from its 18 reduced slots; writes 24 coefficients.
__device__ void chart(const float* z_slots, const float* __restrict__ params,
                      float post_factor, float sel_eps, int C, float* out) {
  const float inv = rsqrtf(z_slots[kR] / float(kN * C) + sel_eps);
  float t[kR];
#pragma unroll
  for (int r = 0; r < kR; ++r) {
    const float z = __fmul_rn(round_bf16(z_slots[r]), inv);
    t[r] = __fadd_rn(__fmul_rn(params[kPRowScale + r], z), params[kPBias + r]);
  }
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    out[i] = sigmoid_ref(t[i]);
    out[kN + i] = __fmul_rn(post_factor, sigmoid_ref(t[kN + i]));
  }
  constexpr int M = kN - 1;
  const float* q = params + kPQ;  // [kN][M]
  const float* bm = params + kPB; // [kN][kN]
  float qz[kN][M];
#pragma unroll
  for (int i = 0; i < kN; ++i)
#pragma unroll
    for (int k = 0; k < M; ++k) {
      float acc = 0.f;
#pragma unroll
      for (int m = 0; m < M; ++m) acc = fmaf(q[i * M + m], t[2 * kN + m * M + k], acc);
      qz[i][k] = acc;
    }
  float e[kN][kN];
  float rho = 0.f;
#pragma unroll
  for (int i = 0; i < kN; ++i)
#pragma unroll
    for (int j = 0; j < kN; ++j) {
      float acc = 0.f;
#pragma unroll
      for (int k = 0; k < M; ++k) acc = fmaf(qz[i][k], q[j * M + k], acc);
      e[i][j] = acc;
      rho = fmaxf(rho, -acc / bm[i * kN + j]);
    }
  const float denom = 1.f + rho;
  const float gamma = params[kPGamma], omg = params[kPOneMinusGamma];
#pragma unroll
  for (int i = 0; i < kN; ++i)
#pragma unroll
    for (int j = 0; j < kN; ++j) {
      const float phi = __fadd_rn(bm[i * kN + j], e[i][j] / denom);
      const float g = __fmul_rn(gamma, phi);
      out[2 * kN + i * kN + j] = i == j ? __fadd_rn(omg, g) : g;
    }
}

__device__ __forceinline__ float block_sum(float v, float* s_red) {
  v = group_sum<kWave>(v);
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  if (lane == 0) s_red[wave] = v;
  barrier();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) total += s_red[w];
  barrier();
  return total;
}

// Partials of token t's slots (S splits) -> coef[t], then branch_in[t] from
// the token's streams `src` (all 256 threads of the workgroup).
__device__ void finalize(int64_t t, int S, const float* __restrict__ ws,
                         const uint16_t* src, const float* __restrict__ params,
                         const float* __restrict__ norm_w, float* __restrict__ coef,
                         uint16_t* __restrict__ branch_in, int C, float sel_eps,
                         float norm_eps, float post_factor, float* s_z, float* s_coef,
                         float* s_red) {
  const int tid = threadIdx.x;
  if (tid < kSlots) {
    const float* p = ws + t * S * kSlots + tid;
    float v = p[0];
    for (int j = 1; j < S; ++j) v += p[j * kSlots];
    s_z[tid] = v;
  }
  barrier();
  if (tid == 0) {
    chart(s_z, params, post_factor, sel_eps, C, s_coef);
#pragma unroll
    for (int i = 0; i < kCoef; ++i) coef[t * kCoef + i] = s_coef[i];
  }
  barrier();
  float hp[kN];
#pragma unroll
  for (int i = 0; i < kN; ++i) hp[i] = s_coef[i];
  const uint16_t* row = src + t * int64_t(kN) * C;
  float a[kAggIters][kVec];
  float ss = 0.f;
#pragma unroll
  for (int it = 0; it < kAggIters; ++it) {
    const int c = (it * kThreads + tid) * kVec;
    if (c < C) {
      float x[kN][kVec];
#pragma unroll
      for (int i = 0; i < kN; ++i) load4(row + int64_t(i) * C + c, x[i]);
#pragma unroll
      for (int e = 0; e < kVec; ++e) {
        float acc = hp[0] * x[0][e];
#pragma unroll
        for (int i = 1; i < kN; ++i) acc = fmaf(hp[i], x[i][e], acc);
        a[it][e] = round_bf16(acc);
        ss = fmaf(a[it][e], a[it][e], ss);
      }
    }
  }
  ss = block_sum(ss, s_red);
  const float r = rsqrtf(ss / float(C) + norm_eps);
#pragma unroll
  for (int it = 0; it < kAggIters; ++it) {
    const int c = (it * kThreads + tid) * kVec;
    if (c < C) {
      float o[kVec];
#pragma unroll
      for (int e = 0; e < kVec; ++e) o[e] = __fmul_rn(__fmul_rn(a[it][e], r), norm_w[c + e]);
      store4(branch_in + t * C + c, o);
    }
  }
}

// grid (ceil(T / tok), S). Mix (POST) and selector partials for tokens
// [blockIdx.x * tok, + tok) on channels [blockIdx.y * 256, + 256). FUSED
// (tok == 1): the last split of each token finalizes it.
template <bool POST, bool FUSED>
__global__ __launch_bounds__(kThreads) void mhc_site_kernel(
    uint16_t* __restrict__ new_stream, uint16_t* __restrict__ branch_in,
    float* __restrict__ coef, const uint16_t* __restrict__ stream,
    const uint16_t* __restrict__ branch_out, const float* __restrict__ coef_in,
    const uint16_t* __restrict__ phi, const float* __restrict__ params,
    const float* __restrict__ norm_w, float* __restrict__ ws, int* __restrict__ counters,
    int64_t T, int C, int tok, float sel_eps, float norm_eps, float post_factor) {
  const int S = gridDim.y, split = blockIdx.y;
  const int tid = threadIdx.x, g = tid / kGroupThreads, gl = tid % kGroupThreads;
  const int lane = tid % kWave, wave = tid / kWave;
  const int c0 = split * kChunk + gl * kVec;
  const int64_t ld = int64_t(kN) * C;
  const int64_t t0 = int64_t(blockIdx.x) * tok;
  const int ntok = int(min(int64_t(tok), T - t0));

  // This thread's selector weights: rows g + 4q, all streams, 4 channels.
  float w[kRowsPerGroup][kN][kVec];
#pragma unroll
  for (int q = 0; q < kRowsPerGroup; ++q) {
    const int r = g + q * kGroups;
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      if (r < kR)
        load4(phi + int64_t(r) * ld + int64_t(i) * C + c0, w[q][i]);
      else
#pragma unroll
        for (int e = 0; e < kVec; ++e) w[q][i][e] = 0.f;
    }
  }

  // Per token and wave: the wave's sums of its rows' partials and (group 3)
  // the sum of squares. The next token's stream / branch rows are loaded
  // while this one is reduced (prefill workgroups walk up to 64 tokens).
  __shared__ float s_part[kMaxTok][kWaves][kRowsPerGroup + 1];
  uint2 nx[kN], nb = make_uint2(0, 0);
  float ncf[kCoef] = {};  // the mix's h_post / h_res (entries kN..), POST only
  auto fetch = [&](int64_t t) {
#pragma unroll
    for (int i = 0; i < kN; ++i)
      nx[i] = *reinterpret_cast<const uint2*>(stream + t * ld + int64_t(i) * C + c0);
    if constexpr (POST) {
      nb = *reinterpret_cast<const uint2*>(branch_out + t * C + c0);
#pragma unroll
      for (int i = kN; i < kCoef; ++i) ncf[i] = coef_in[t * kCoef + i];
    }
  };
  if (ntok > 0) fetch(t0);
  for (int k = 0; k < ntok; ++k) {
    const int64_t t = t0 + k;
    float x[kN][kVec];
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      x[i][0] = bf16_lo(nx[i].x);
      x[i][1] = bf16_hi(nx[i].x);
      x[i][2] = bf16_lo(nx[i].y);
      x[i][3] = bf16_hi(nx[i].y);
    }
    float b[kVec] = {bf16_lo(nb.x), bf16_hi(nb.x), bf16_lo(nb.y), bf16_hi(nb.y)};
    float cf[kCoef];
#pragma unroll
    for (int i = 0; i < kCoef; ++i) cf[i] = ncf[i];
    if (k + 1 < ntok) fetch(t + 1);
    if constexpr (POST) {
      mix4(x, cf, b);
      store4(new_stream + t * ld + int64_t(g) * C + c0, x[g]);
    }
    float acc[kRowsPerGroup + 1];
#pragma unroll
    for (int q = 0; q < kRowsPerGroup; ++q) {
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < kN; ++i)
#pragma unroll
        for (int e = 0; e < kVec; ++e) v = fmaf(w[q][i][e], x[i][e], v);
      acc[q] = v;
    }
    float ss = 0.f;
    if (g == kGroups - 1) {
#pragma unroll
      for (int i = 0; i < kN; ++i)
#pragma unroll
        for (int e = 0; e < kVec; ++e) ss = fmaf(x[i][e], x[i][e], ss);
    }
    acc[kRowsPerGroup] = ss;
#pragma unroll
    for (int q = 0; q <= kRowsPerGroup; ++q) {
      const float v = group_sum<kWave>(acc[q]);
      if (lane == 0) s_part[k][wave][q] = v;
    }
  }
  barrier();
  // Slot r: group r % 4 at q = r / 4; the sum of squares: group 3 at q = 5.
  for (int idx = tid; idx < ntok * kSlots; idx += kThreads) {
    const int k = idx / kSlots, r = idx % kSlots;
    const int gg = r < kR ? r % kGroups : kGroups - 1;
    const int q = r < kR ? r / kGroups : kRowsPerGroup;
    constexpr int kWavesPerGroup = kGroupThreads / kWave;
    float v = s_part[k][gg * kWavesPerGroup][q];
#pragma unroll
    for (int j = 1; j < kWavesPerGroup; ++j) v += s_part[k][gg * kWavesPerGroup + j][q];
    ws[((t0 + k) * S + split) * kSlots + r] = v;
  }
  if constexpr (FUSED) {
    // Partials (and the mixed streams) out, then count this split; the last
    // split's acquire fence comes before it reads the others.
    __shared__ int s_last;
    __threadfence();
    barrier();
    if (tid == 0)
      s_last = __hip_atomic_fetch_add(counters + blockIdx.x, 1, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_AGENT) == S - 1;
    barrier();
    if (!s_last) return;
    __threadfence();
    if (tid == 0) counters[blockIdx.x] = 0;
    __shared__ float s_z[kSlots], s_coef[kCoef], s_red[kWaves];
    finalize(t0, S, ws, POST ? new_stream : stream, params, norm_w, coef, branch_in, C,
             sel_eps, norm_eps, post_factor, s_z, s_coef, s_red);
  }
}

// grid (ceil(T / kTb)), C / 4 threads: the whole site for kTb tokens per
// workgroup (POST: mix first). Thread tid: split s = tid / 64, gl = tid % 64,
// channels c0 = 256 s + 4 gl of every stream; wave tid / 32 holds the same
// 32 lanes as the split path's waves. Dynamic LDS: the bf16 aggregate,
// kTb x C.
template <bool POST>
__global__ __launch_bounds__(kMaxTokThreads) void mhc_token_kernel(
    uint16_t* __restrict__ new_stream, uint16_t* __restrict__ branch_in,
    float* __restrict__ coef, const uint16_t* __restrict__ stream,
    const uint16_t* __restrict__ branch_out, const float* __restrict__ coef_in,
    const uint16_t* __restrict__ phi, const float* __restrict__ params,
    const float* __restrict__ norm_w, int64_t T, int C, float sel_eps, float norm_eps,
    float post_factor) {
  extern __shared__ uint2 s_agg_raw[];  // [kTb][C] bf16 (8-byte aligned)
  uint16_t* s_agg = reinterpret_cast<uint16_t*>(s_agg_raw);
  __shared__ float s_part[kTb][kMaxTokWaves][kSlots];
  __shared__ float s_z[kTb][kSlots], s_coef[kTb][kCoef], s_red[kTb][kWaves];
  const int nthreads = C / kVec;
  const int S = C / kChunk;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int c0 = tid * kVec;  // = 256 s + 4 gl
  const int64_t ld = int64_t(kN) * C;
  const int64_t t0 = int64_t(blockIdx.x) * kTb;

  // The streams (mixed for POST) of the batch's tokens, as fp32.
  float x[kTb][kN][kVec];
#pragma unroll
  for (int k = 0; k < kTb; ++k) {
    const int64_t t = min(t0 + k, T - 1);  // a missing token re-reads the last
#pragma unroll
    for (int i = 0; i < kN; ++i) load4(stream + t * ld + int64_t(i) * C + c0, x[k][i]);
  }
  if constexpr (POST) {
#pragma unroll
    for (int k = 0; k < kTb; ++k) {
      const int64_t t = min(t0 + k, T - 1);
      float b[kVec];
      load4(branch_out + t * C + c0, b);
      mix4(x[k], coef_in + t * kCoef, b);
      if (t0 + k < T)
#pragma unroll
        for (int i = 0; i < kN; ++i) store4(new_stream + t * ld + int64_t(i) * C + c0, x[k][i]);
    }
  }

  // Selector rows and the sum of squares: the split path's per-thread chains
  // and 32-lane sums; lane 0 keeps each wave's sum.
  // Row r + 1 of phi is loaded while row r is used.
  uint2 pw[kN];
#pragma unroll
  for (int i = 0; i < kN; ++i)
    pw[i] = *reinterpret_cast<const uint2*>(phi + int64_t(i) * C + c0);
#pragma unroll 1
  for (int r = 0; r < kR; ++r) {
    float w[kN][kVec];
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      w[i][0] = bf16_lo(pw[i].x);
      w[i][1] = bf16_hi(pw[i].x);
      w[i][2] = bf16_lo(pw[i].y);
      w[i][3] = bf16_hi(pw[i].y);
    }
    const int rn = min(r + 1, kR - 1);
#pragma unroll
    for (int i = 0; i < kN; ++i)
      pw[i] = *reinterpret_cast<const uint2*>(phi + int64_t(rn) * ld + int64_t(i) * C + c0);
#pragma unroll
    for (int k = 0; k < kTb; ++k) {
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < kN; ++i)
#pragma unroll
        for (int e = 0; e < kVec; ++e) v = fmaf(w[i][e], x[k][i][e], v);
      v = group_sum<kWave>(v);
      if (lane == 0) s_part[k][wave][r] = v;
    }
  }
#pragma unroll
  for (int k = 0; k < kTb; ++k) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kN; ++i)
#pragma unroll
      for (int e = 0; e < kVec; ++e) ss = fmaf(x[k][i][e], x[k][i][e], ss);
    ss = group_sum<kWave>(ss);
    if (lane == 0) s_part[k][wave][kR] = ss;
  }
  barrier();
  // Slot sums: the two waves of each split, then the splits in order.
  if (tid < kTb * kSlots) {
    const int k = tid / kSlots, r = tid % kSlots;
    float v = s_part[k][0][r] + s_part[k][1][r];
    for (int j = 1; j < S; ++j) v += s_part[k][2 * j][r] + s_part[k][2 * j + 1][r];
    s_z[k][r] = v;
  }
  barrier();
  if (tid < kTb) {
    const int64_t t = t0 + tid;
    chart(s_z[tid], params, post_factor, sel_eps, C, s_coef[tid]);
    if (t < T)
#pragma unroll
      for (int i = 0; i < kCoef; ++i) coef[t * kCoef + i] = s_coef[tid][i];
  }
  barrier();

  // Aggregate (bf16) into registers and LDS.
  float a[kTb][kVec];
#pragma unroll
  for (int k = 0; k < kTb; ++k) {
    float hp[kN];
#pragma unroll
    for (int i = 0; i < kN; ++i) hp[i] = s_coef[k][i];
#pragma unroll
    for (int e = 0; e < kVec; ++e) {
      float acc = hp[0] * x[k][0][e];
#pragma unroll
      for (int i = 1; i < kN; ++i) acc = fmaf(hp[i], x[k][i][e], acc);
      a[k][e] = round_bf16(acc);
    }
    *reinterpret_cast<uint2*>(s_agg + k * C + c0) =
        make_uint2(pack_bf16x2(a[k][0], a[k][1]), pack_bf16x2(a[k][2], a[k][3]));
  }
  barrier();
  // Sum of squares as finalize's 256 threads chain it: thread vt takes
  // channels (it * 256 + vt) * 4 .. + 3, then a 32-lane sum, then its 8
  // waves in order. Virtual thread (k, vt) is real thread k * 256 + vt
  // (mod nthreads), whole waves at a time.
  for (int base = 0; base < kTb * kThreads; base += nthreads) {
    const int idx = base + tid;
    if (idx < kTb * kThreads) {  // wave-uniform
      const int k = idx / kThreads, vt = idx % kThreads;
      float ss = 0.f;
#pragma unroll
      for (int it = 0; it < kAggIters; ++it) {
        const int c = (it * kThreads + vt) * kVec;
        if (c < C) {
          const uint2 p = *reinterpret_cast<const uint2*>(s_agg + k * C + c);
          const float v[kVec] = {bf16_lo(p.x), bf16_hi(p.x), bf16_lo(p.y), bf16_hi(p.y)};
#pragma unroll
          for (int e = 0; e < kVec; ++e) ss = fmaf(v[e], v[e], ss);
        }
      }
      ss = group_sum<kWave>(ss);
      if (lane == 0) s_red[k][vt / kWave] = ss;
    }
  }
  barrier();
  float wn[kVec];
#pragma unroll
  for (int e = 0; e < kVec; ++e) wn[e] = norm_w[c0 + e];
#pragma unroll
  for (int k = 0; k < kTb; ++k) {
    const int64_t t = t0 + k;
    if (t >= T) break;
    float total = 0.f;
#pragma unroll
    for (int j = 0; j < kWaves; ++j) total += s_red[k][j];
    const float rs = rsqrtf(total / float(C) + norm_eps);
    float o[kVec];
#pragma unroll
    for (int e = 0; e < kVec; ++e) o[e] = __fmul_rn(__fmul_rn(a[k][e], rs), wn[e]);
    store4(branch_in + t * C + c0, o);
  }
}

// grid (T): finalize each token from the prefill partials.
__global__ __launch_bounds__(kThreads) void mhc_finalize_kernel(
    uint16_t* __restrict__ branch_in, float* __restrict__ coef,
    const uint16_t* __restrict__ src, const float* __restrict__ params,
    const float* __restrict__ norm_w, const float* __restrict__ ws, int S, int C,
    float sel_eps, float norm_eps, float post_factor) {
  __shared__ float s_z[kSlots], s_coef[kCoef], s_red[kWaves];
  finalize(int64_t(blockIdx.x), S, ws, src, params, norm_w, coef, branch_in, C, sel_eps,
           norm_eps, post_factor, s_z, s_coef, s_red);
}

// grid (T, C / 256), 64 threads: the mix alone.
__global__ __launch_bounds__(kGroupThreads) void mhc_post_kernel(
    uint16_t* __restrict__ new_stream, const uint16_t* __restrict__ stream,
    const uint16_t* __restrict__ branch_out, const float* __restrict__ coef_in, int C) {
  const int64_t t = blockIdx.x;
  const int c0 = blockIdx.y * kChunk + threadIdx.x * kVec;
  const int64_t ld = int64_t(kN) * C;
  float x[kN][kVec], b[kVec];
#pragma unroll
  for (int i = 0; i < kN; ++i) load4(stream + t * ld + int64_t(i) * C + c0, x[i]);
  load4(branch_out + t * C + c0, b);
  mix4(x, coef_in + t * kCoef, b);
#pragma unroll
  for (int i = 0; i < kN; ++i) store4(new_stream + t * ld + int64_t(i) * C + c0, x[i]);
}

bool aligned8(const torch::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 8 == 0;
}

void check_bf16(const torch::Tensor& t, const char* name, std::initializer_list<int64_t> shape) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.is_contiguous() &&
                  aligned8(t),
              name, " must be a contiguous bf16 GPU tensor");
  TORCH_CHECK(t.sizes() == c10::IntArrayRef(shape), name, " must be ", c10::IntArrayRef(shape),
              ", got ", t.sizes());
}

void check_f32(const torch::Tensor& t, const char* name, std::initializer_list<int64_t> shape) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(), name,
              " must be a contiguous fp32 GPU tensor");
  TORCH_CHECK(t.sizes() == c10::IntArrayRef(shape), name, " must be ", c10::IntArrayRef(shape),
              ", got ", t.sizes());
}

// Stream geometry: [T, 4, C], C % 256 == 0, C <= 4096.
std::pair<int64_t, int> stream_geometry(const torch::Tensor& stream) {
  TORCH_CHECK(stream.dim() == 3 && stream.size(1) == kN, "stream must be [T, 4, C]");
  const int64_t T = stream.size(0);
  const int64_t C = stream.size(2);
  TORCH_CHECK(C % kChunk == 0 && C <= kMaxC, "C must be a multiple of ", kChunk,
              " up to ", kMaxC, ", got ", C);
  check_bf16(stream, "stream", {T, kN, C});
  return {T, int(C)};
}

void site(torch::Tensor* new_stream, torch::Tensor& branch_in, torch::Tensor& coef,
          const torch::Tensor& stream, const torch::Tensor* branch_out,
          const torch::Tensor* coef_in, const torch::Tensor& phi,
          const torch::Tensor& params, const torch::Tensor& norm_weight,
          torch::Tensor& counters, double sel_eps, double norm_eps, double post_factor) {
  const auto [T, C] = stream_geometry(stream);
  const bool post = new_stream != nullptr;
  if (post) {
    check_bf16(*new_stream, "new_stream", {T, kN, C});
    TORCH_CHECK(new_stream->data_ptr() != stream.data_ptr(),
                "new_stream must not alias stream");
    check_bf16(*branch_out, "branch_out", {T, C});
    check_f32(*coef_in, "coef_in", {T, kCoef});
    TORCH_CHECK(coef_in->data_ptr() != coef.data_ptr(), "coef must not alias coef_in");
  }
  check_bf16(branch_in, "branch_in", {T, C});
  check_f32(coef, "coef", {T, kCoef});
  check_bf16(phi, "phi", {kR, kN * C});
  check_f32(params, "params", {kParams});
  check_f32(norm_weight, "norm_weight", {C});
  TORCH_CHECK(counters.is_cuda() && counters.scalar_type() == at::kInt &&
                  counters.is_contiguous(),
              "counters must be a contiguous int32 GPU tensor");
  if (T == 0) return;
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(stream));
  const hipStream_t st = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  const int S = C / kChunk;
  const bool fused = T <= kFusedMaxTokens;
  const char* split_env = std::getenv("STRIX_MHC_SPLIT");
  // The token kernel's LDS (the bf16 aggregate plus the static partials)
  // fits a workgroup's 64 KiB.
  const size_t token_lds =
      size_t(kTb) * (size_t(C) * 2 + (kMaxTokWaves * kSlots + kSlots + kCoef + kWaves) * 4);
  if (RAON_MHC_TOKEN && !fused && token_lds <= 65536 && !(split_env && split_env[0] == '1')) {
    auto* ns = post ? reinterpret_cast<uint16_t*>(new_stream->data_ptr()) : nullptr;
    const auto* bo = post ? reinterpret_cast<const uint16_t*>(branch_out->data_ptr()) : nullptr;
    const float* ci = post ? coef_in->data_ptr<float>() : nullptr;
    const dim3 grid{unsigned((T + kTb - 1) / kTb), 1u, 1u};
    const unsigned threads = unsigned(C / kVec);
    const size_t lds = size_t(kTb) * C * sizeof(uint16_t);
#define STRIX_MHC_TOKEN(P)                                                                 \
  mhc_token_kernel<P><<<grid, threads, lds, st>>>(                                          \
      ns, reinterpret_cast<uint16_t*>(branch_in.data_ptr()), coef.data_ptr<float>(),        \
      reinterpret_cast<const uint16_t*>(stream.data_ptr()), bo, ci,                         \
      reinterpret_cast<const uint16_t*>(phi.data_ptr()), params.data_ptr<float>(),          \
      norm_weight.data_ptr<float>(), T, C, float(sel_eps), float(norm_eps), float(post_factor))
    if (post) STRIX_MHC_TOKEN(true);
    else STRIX_MHC_TOKEN(false);
#undef STRIX_MHC_TOKEN
    return;
  }
  const int tok = fused ? 1 : int(std::min<int64_t>(kMaxTok, std::max<int64_t>(1, T / 32)));
  const int64_t blocks = (T + tok - 1) / tok;
  if (fused)
    TORCH_CHECK(counters.numel() >= blocks, "counters must hold ", blocks, " entries");
  auto ws = torch::empty({T, S, kSlots}, stream.options().dtype(at::kFloat));
  const dim3 grid{unsigned(blocks), unsigned(S), 1u};
  auto* ns = post ? reinterpret_cast<uint16_t*>(new_stream->data_ptr()) : nullptr;
  auto* bi = reinterpret_cast<uint16_t*>(branch_in.data_ptr());
  auto* cf = coef.data_ptr<float>();
  const auto* sp = reinterpret_cast<const uint16_t*>(stream.data_ptr());
  const auto* bo = post ? reinterpret_cast<const uint16_t*>(branch_out->data_ptr()) : nullptr;
  const float* ci = post ? coef_in->data_ptr<float>() : nullptr;
  const auto* pp = reinterpret_cast<const uint16_t*>(phi.data_ptr());
  const float* pr = params.data_ptr<float>();
  const float* nw = norm_weight.data_ptr<float>();
  float* wsp = ws.data_ptr<float>();
  int* cnt = counters.data_ptr<int>();
  const float se = float(sel_eps), ne = float(norm_eps), pf = float(post_factor);
#define STRIX_MHC_SITE(P, F)                                                         \
  mhc_site_kernel<P, F><<<grid, kThreads, 0, st>>>(ns, bi, cf, sp, bo, ci, pp, pr, nw, \
                                                   wsp, cnt, T, C, tok, se, ne, pf)
  if (post && fused) STRIX_MHC_SITE(true, true);
  else if (post) STRIX_MHC_SITE(true, false);
  else if (fused) STRIX_MHC_SITE(false, true);
  else STRIX_MHC_SITE(false, false);
#undef STRIX_MHC_SITE
  if (!fused)
    mhc_finalize_kernel<<<unsigned(T), kThreads, 0, st>>>(bi, cf, post ? ns : sp, pr, nw,
                                                          wsp, S, C, se, ne, pf);
}

}  // namespace

// stream [T, 4, C] bf16 -> branch_in [T, C] bf16 and coef [T, 24] fp32
// (h_pre, h_post, h_res) of one site. phi [17, 4C] bf16, params [64] fp32
// (row_scale, bias, gamma, 1 - gamma, Helmert Q [4, 3], B [4, 4]), norm_weight
// [C] fp32, counters int32 [>= T] zeroed once (left zeroed) for T <= 64.
void mhc_pre_bf16(torch::Tensor& branch_in, torch::Tensor& coef, const torch::Tensor& stream,
                  const torch::Tensor& phi, const torch::Tensor& params,
                  const torch::Tensor& norm_weight, torch::Tensor& counters, double sel_eps,
                  double norm_eps, double post_factor) {
  site(nullptr, branch_in, coef, stream, nullptr, nullptr, phi, params, norm_weight, counters,
       sel_eps, norm_eps, post_factor);
}

// The mix of a site (coef_in, branch_out) into new_stream, then mhc_pre_bf16
// of the next site on new_stream.
void mhc_post_pre_bf16(torch::Tensor& new_stream, torch::Tensor& branch_in, torch::Tensor& coef,
                       const torch::Tensor& stream, const torch::Tensor& branch_out,
                       const torch::Tensor& coef_in, const torch::Tensor& phi,
                       const torch::Tensor& params, const torch::Tensor& norm_weight,
                       torch::Tensor& counters, double sel_eps, double norm_eps,
                       double post_factor) {
  site(&new_stream, branch_in, coef, stream, &branch_out, &coef_in, phi, params, norm_weight,
       counters, sel_eps, norm_eps, post_factor);
}

// The mix alone: new_stream = bf16(h_res @ stream + h_post * branch_out).
void mhc_post_bf16(torch::Tensor& new_stream, const torch::Tensor& stream,
                   const torch::Tensor& branch_out, const torch::Tensor& coef_in) {
  const auto [T, C] = stream_geometry(stream);
  check_bf16(new_stream, "new_stream", {T, kN, C});
  TORCH_CHECK(new_stream.data_ptr() != stream.data_ptr(), "new_stream must not alias stream");
  check_bf16(branch_out, "branch_out", {T, C});
  check_f32(coef_in, "coef_in", {T, kCoef});
  if (T == 0) return;
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(stream));
  const hipStream_t st = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  mhc_post_kernel<<<dim3(unsigned(T), unsigned(C / kChunk)), kGroupThreads, 0, st>>>(
      reinterpret_cast<uint16_t*>(new_stream.data_ptr()),
      reinterpret_cast<const uint16_t*>(stream.data_ptr()),
      reinterpret_cast<const uint16_t*>(branch_out.data_ptr()), coef_in.data_ptr<float>(), C);
}

}  // namespace strix
