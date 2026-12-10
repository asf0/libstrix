// SPDX-License-Identifier: GPL-3.0-only
// Absorbed MLA attention for decode and speculative verify (the strix-vllm
// fork's Triton MLA backend contract, `TritonMLAImpl.forward_mqa`; Raon-1-mini's
// 7 NoPE MLA layers). Every query row (request token x head) attends one
// latent KV head: q = [ql_nope (512) | q_pe (64)], the paged bf16 cache rows
// [blocks, block_size, 576] are both K (all 576) and V (the first 512), the
// output is the 512-wide latent per row (the caller's W_UV up-projection
// follows). A request's qlen rows per head are its verify tokens; causal row
// t sees seq_len - (qlen - 1 - t) keys, non-causal rows all seq_len.
//
// Split-KV: a workgroup owns 16 * MT query rows (MT 16-row tiles; rows are
// token-major, t * heads + h, so a tile spans at most two tokens) of one
// request and one key segment: MT 3 (48 rows) for plain decode (40 heads)
// and verify batches of fewer than kVerifyMinSeqs requests,
// RAON_MLA_VERIFY_TILES (default 2: 32 rows, so a verify step's 40 x qlen
// rows fill whole workgroups for even qlen and three workgroups fit a WGP's
// LDS) for verify batches of more. The segment length is derived on the device
// from the request's seq_len (max(min_chunk, seq_len / num_splits) rounded to
// 16 keys), so the grid is fixed per launch shape and segments past the end
// exit at once: a captured graph serves every context length. A second kernel
// combines the segments' (max, sum, unnormalized output) per row.
//
// Inside a workgroup the 8 waves split the latent dims, 64 each (four 16-dim
// fragments), plus one of the four 16-dim q_pe / k_pe fragments for waves 0-3.
// Per 16-key step a wave loads its slice of the 16 cache rows straight into
// WMMA fragments (the KV is read once per workgroup, shared by all 48 rows),
// writes their latent part transposed to its own LDS slice (V^T), and forms
// partial scores S^T = K Q^T over its dims for the MT row tiles (bf16
// WMMA, fp32). One owner wave per tile (one without a pe fragment) sums the
// tile's partials through LDS in a fixed wave order, runs the online softmax
// (fp32, log2 units), rounds P to bf16 as the Triton kernel does and hands
// P^T and the rows' rescale factors back through LDS (two barriers per
// step); every wave accumulates O^T += V^T P^T for its 64 dims of the rows,
// rescaled only in a step where some row's running max of the tile moved (a
// factor of exactly 1 otherwise). A row's arithmetic does not depend on MT
// or on which wave finishes it. The next step's cache rows are in flight
// across the exchange.
//
// Query rows are reloaded from global memory (L1 / L2 resident) every step:
// held in registers they would take 120 VGPRs next to the 96 of the
// accumulators.
//
// int8_per_token_head cache (the fork's TRITON_MLA layout): rows of 584 bytes,
// [kv_c int8 512 | k_pe int8 64 | kv_c scale fp32 | k_pe scale fp32], half the
// bytes per key. A wave loads its raw slice of the step's 16 rows (and each
// row's scale pair) across the exchange, then widens the latent to bf16
// without the scale (|v| <= 127 is exact) and the pe slice with k_pe scale /
// kv_c scale (one bf16 rounding, as a bf16 cache stores k_pe), so every
// partial score is in kv_c-scale units. The owner applies each key's kv_c
// scale to its summed score and to its P (rounded to bf16 after the scale;
// the softmax sum stays unweighted), so O^T += V^T P^T reads the integer
// latent as V. Queries and the arithmetic stay bf16 / fp32.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kLat = 512;              // latent (V) dims
constexpr int kRope = 64;              // q_pe / k_pe dims
constexpr int kRowDims = kLat + kRope; // cache row: K
constexpr int kRowBytes8 = kRowDims + 8;  // int8 row: K, then its fp32 scale pair
constexpr int kWaves = 8;
constexpr int kThreads = kWaves * kWave;
constexpr int kDecodeMT = 3;           // 16-row tiles per workgroup, decode
#ifndef RAON_MLA_VERIFY_TILES
#define RAON_MLA_VERIFY_TILES 2
#endif
constexpr int kVerifyMT = RAON_MLA_VERIFY_TILES;  // and verify (qlen >= 2)
static_assert(kVerifyMT == 2 || kVerifyMT == 3, "RAON_MLA_VERIFY_TILES: 2 or 3");
// Verify batches of fewer requests keep the decode tile: the 32-row tile wins
// at 4 requests x 4 tokens (-7.3 % per DFlash 2 step at 32k) and loses at 1-2
// (+2 % at 1 x 4, +7 % at 2 x 4 at 2k; hot_ab, raon-1-mini-dflash2).
// python/strix_vllm/raon1_decode.py VERIFY_MIN_SEQS mirrors it.
constexpr int kVerifyMinSeqs = 4;
// Verify batches of fewer requests: RAON_MLA_SMALL_VERIFY_TILES tiles per
// workgroup (default 3, the decode kernel itself). 4 (64 rows) packs one
// request's 4 x 40 rows into 3 workgroups instead of 4 (the fourth 1/3 full)
// and 2 x 4 into 5 full ones instead of 7, with fewer, longer key segments;
// two workgroups still fit a WGP's LDS (61 KiB each).
// python/strix_vllm/raon1_decode.py SMALL_VERIFY_BLOCK_ROWS mirrors it.
#ifndef RAON_MLA_SMALL_VERIFY_TILES
#define RAON_MLA_SMALL_VERIFY_TILES 3
#endif
constexpr int kSmallVerifyMT = RAON_MLA_SMALL_VERIFY_TILES;
static_assert(kSmallVerifyMT == 3 || kSmallVerifyMT == 4,
              "RAON_MLA_SMALL_VERIFY_TILES: 3 or 4");
constexpr int kNF = kLat / kWaves / 16;  // latent fragments per wave (4)
constexpr int kPeWaves = kRope / 16;     // waves holding one pe fragment (4)
constexpr int kVP = 16 + 8;              // V^T row pitch in keys (48 bytes)
static_assert(kPeWaves <= kWaves && kNF * 16 * kWaves == kLat);

// 16 contiguous bf16 at p (16-byte aligned) as a WMMA fragment row.
__device__ __forceinline__ bf16x16 load16(const uint16_t* p) {
  return load_frag_bf16(p, 0, 0);
}

// Raw int8 cache words (rows are 8-byte aligned only: 584-byte stride). In
// registers, not private memory, as in attn_decode_bf16.
typedef uint32_t u32x4 __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2), aligned(4)));

// 16 int8 (one u32x4) as a bf16 fragment row of the integers (exact).
__device__ __forceinline__ bf16x16 q8x16_frag(u32x4 r) {
  uint32_t w[2][4];
  q8x8_to_bf16(r.x, r.y, w[0]);
  q8x8_to_bf16(r.z, r.w, w[1]);
  bf16x16 f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    f[2 * i] = static_cast<short>(w[i / 4][i % 4] & 0xffffu);
    f[2 * i + 1] = static_cast<short>(w[i / 4][i % 4] >> 16);
  }
  return f;
}

// 16 int8 times `scale`, rounded to bf16 (nearest even), as a fragment row.
__device__ __forceinline__ bf16x16 q8x16_scaled_frag(u32x4 r, float scale) {
  const uint32_t w[4] = {r.x, r.y, r.z, r.w};
  bf16x16 f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t u = w[i] ^ 0x80808080u;
    const float f0 = (static_cast<float>(u & 0xffu) - 128.f) * scale;
    const float f1 = (static_cast<float>((u >> 8) & 0xffu) - 128.f) * scale;
    const float f2 = (static_cast<float>((u >> 16) & 0xffu) - 128.f) * scale;
    const float f3 = (static_cast<float>(u >> 24) - 128.f) * scale;
    const uint32_t lo = pack_bf16x2(f0, f1), hi = pack_bf16x2(f2, f3);
    f[4 * i] = static_cast<short>(lo & 0xffffu);
    f[4 * i + 1] = static_cast<short>(lo >> 16);
    f[4 * i + 2] = static_cast<short>(hi & 0xffffu);
    f[4 * i + 3] = static_cast<short>(hi >> 16);
  }
  return f;
}

// Keeps the compiler from hoisting the per-step query loads out of the key
// loop (they would pin 120 VGPRs).
template <typename T>
__device__ __forceinline__ const T* opaque(const T* p) {
  asm volatile("" : "+v"(p));
  return p;
}

// RAON_MLA_Q_OFF32=1 keeps each tile's query row as a 32-bit element offset
// from the (uniform) q_nope / q_pe base instead of a 64-bit pointer: one VGPR
// per tile and tensor instead of two (the 64-row tile spills without it). The
// host checks that both query tensors span fewer than 2^31 elements.
// Partial-score loads of a tile's owner wave in flight at once (8: all, the
// default; 4 halves the 64 VGPRs they hold next to the accumulators).
#ifndef RAON_MLA_PART_BATCH
#define RAON_MLA_PART_BATCH 8
#endif
constexpr int kPartBatch = RAON_MLA_PART_BATCH;
static_assert(kPartBatch == 2 || kPartBatch == 4 || kPartBatch == 8,
              "RAON_MLA_PART_BATCH: 2, 4 or 8");

#ifndef RAON_MLA_Q_OFF32
#define RAON_MLA_Q_OFF32 0
#endif
#if RAON_MLA_Q_OFF32
typedef int32_t QRow;
__device__ __forceinline__ const uint16_t* qrow_ptr(const uint16_t* base, QRow off) {
  asm volatile("" : "+v"(off));
  return base + off;
}
#else
typedef const uint16_t* QRow;
__device__ __forceinline__ const uint16_t* qrow_ptr(const uint16_t*, QRow p) {
  return opaque(p);
}
#endif

// kQ8: the int8_per_token_head cache (kv in bytes, its strides in bytes);
// else bf16 (kv in bf16 elements).
template <int kMT, bool kQ8>
__global__ __launch_bounds__(kThreads) void mla_decode_kernel(
    float* __restrict__ o_part, float* __restrict__ ml_part,
    const uint16_t* __restrict__ q_nope, const uint16_t* __restrict__ q_pe,
    int64_t sqn_t, int64_t sqn_h, int64_t sqp_t, int64_t sqp_h,
    const void* __restrict__ kv_raw, int64_t skv_b, int64_t skv_s,
    const int32_t* __restrict__ seq_lens, const int32_t* __restrict__ block_table,
    int64_t bt_stride, int block_size, int heads, int qlen, int causal,
    float scale_log2, int nsplit, int min_chunk) {
  constexpr int kBlockRows = 16 * kMT;
  constexpr int kAcc = kMT * 8;      // score elements per lane per step
  constexpr int kGroups = kAcc / 4;  // ... as 16-byte groups
  // Tile i's scores are finished (summed over the waves, online softmax, P)
  // by wave kOwner0 + i alone, which keeps its running max and sum; the
  // owners are waves without a pe fragment.
  constexpr int kOwner0 = kWaves - kMT;
  static_assert(kOwner0 >= kPeWaves, "owner waves hold no pe fragment");
  // Partial scores of each wave as 16-byte groups (lane-contiguous: no bank
  // conflicts); each tile's P^T fragments (bf16 pairs) and its rows' rescale
  // factors, from the owner.
  __shared__ float4 s_part[kWaves][kGroups][kWave];
  __shared__ uint4 s_p[kMT][2][kWave];
  __shared__ float s_alpha[kMT][kWave];
  __shared__ __attribute__((aligned(16))) uint16_t s_vt[kWaves][kNF * 16 * kVP];
  // kQ8: the step's 16 kv_c scales, for the owners (one per key, every tile).
  __shared__ float s_ksc[kQ8 ? 16 : 1];
  const uint16_t* kv = static_cast<const uint16_t*>(kv_raw);
  const int8_t* kv8 = static_cast<const int8_t*>(kv_raw);

  const int grp = blockIdx.x, split = blockIdx.y, n = blockIdx.z;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int lo = lane % 16, hi = lane / 16;
  const int kv_len = seq_lens[n];
  const int rows = qlen * heads;
  const int row0 = grp * kBlockRows;
  int chunk = (kv_len + nsplit - 1) / nsplit;
  chunk = max(min_chunk, (chunk + 15) / 16 * 16);
  const int k_begin = split * chunk;
  const int k_end = min(kv_len, k_begin + chunk);

  // This lane's row of each tile (column lo of S^T and O^T).
  int lim[kMT];
  bool valid[kMT];
  QRow qn[kMT];
  QRow qp[kMT];
#pragma unroll
  for (int i = 0; i < kMT; ++i) {
    const int r = row0 + 16 * i + lo;
    valid[i] = r < rows;
    const int rr = valid[i] ? r : rows - 1;  // a real row: finite, never written
    const int t = rr / heads, h = rr - t * heads;
    const int64_t b = int64_t(n) * qlen + t;
    const int ext = causal ? kv_len - (qlen - 1 - t) : kv_len;
    lim[i] = valid[i] ? min(ext, k_end) : 0;
#if RAON_MLA_Q_OFF32
    qn[i] = static_cast<int32_t>(b * sqn_t + h * sqn_h + 64 * wave);
    qp[i] = static_cast<int32_t>(b * sqp_t + h * sqp_h + 16 * (wave % kPeWaves));
#else
    qn[i] = q_nope + b * sqn_t + h * sqn_h + 64 * wave;
    qp[i] = q_pe + b * sqp_t + h * sqp_h + 16 * (wave % kPeWaves);
#endif
  }

  if (k_begin >= k_end) {
    // Segment past the request's keys (or an empty request): no contribution.
    if (wave == 0 && hi == 0) {
#pragma unroll
      for (int i = 0; i < kMT; ++i) {
        if (!valid[i]) continue;
        const int64_t pr = (int64_t(n) * rows + row0 + 16 * i + lo) * nsplit + split;
        ml_part[2 * pr] = -INFINITY;
        ml_part[2 * pr + 1] = 0.f;
      }
    }
    return;
  }

  uint16_t* vt = s_vt[wave];
  const bool has_pe = wave < kPeWaves;
  const int32_t* bt = block_table + int64_t(n) * bt_stride;

  // K fragments of one step: lane lo holds key k0 + lo, dims [16 f, 16 f + 16)
  // of the wave's slice (both halves of the wave load the same, as WMMA wants).
  bf16x16 kf[kNF + 1];
  // kQ8: the raw rows of the next step (latent fragments, pe) and its scale
  // pair; a key past k_end keeps zeros and scales of 1 (finite products).
  u32x4 rk[kNF + 1];
  float rsc_lat = 1.f, rsc_pe = 1.f;
  auto fetch = [&](int k0) {
    // block_size % 16 == 0 and k0 % 16 == 0: a step stays in one cache block.
    const int bi = k0 / block_size;
    const int64_t blk = bt[bi];
    const int64_t off = blk * skv_b + int64_t(k0 - bi * block_size + lo) * skv_s;
    const bool ok = k0 + lo < k_end;
    if constexpr (kQ8) {
      const int8_t* row = kv8 + off;
#pragma unroll
      for (int f = 0; f <= kNF; ++f) rk[f] = u32x4{};
      rsc_lat = 1.f;
      rsc_pe = 1.f;
      if (ok) {
#pragma unroll
        for (int f = 0; f < kNF; ++f)
          rk[f] = *reinterpret_cast<const u32x4*>(row + 64 * wave + 16 * f);
        if (has_pe) rk[kNF] = *reinterpret_cast<const u32x4*>(row + kLat + 16 * wave);
        const u32x2 sc = *reinterpret_cast<const u32x2*>(row + kRowDims);
        rsc_lat = __uint_as_float(sc.x);
        rsc_pe = __uint_as_float(sc.y);
      }
    } else {
      const uint16_t* row = kv + off;
#pragma unroll
      for (int f = 0; f < kNF; ++f) kf[f] = bf16x16{};
      kf[kNF] = bf16x16{};
      if (ok) {
#pragma unroll
        for (int f = 0; f < kNF; ++f) kf[f] = load16(row + 64 * wave + 16 * f);
        if (has_pe) kf[kNF] = load16(row + kLat + 16 * wave);
      }
    }
  };

  f32x8 o_acc[kNF][kMT];
#pragma unroll
  for (int f = 0; f < kNF; ++f)
#pragma unroll
    for (int i = 0; i < kMT; ++i) o_acc[f][i] = f32x8{};
  const int own = __builtin_amdgcn_readfirstlane(wave) - kOwner0;  // tile it finishes, if >= 0
  int lim_own = 0;
  bool valid_own = false;
#pragma unroll
  for (int i = 0; i < kMT; ++i) {
    lim_own = own == i ? lim[i] : lim_own;
    valid_own = own == i ? valid[i] : valid_own;
  }
  float m_run = -INFINITY, l_run = 0.f;  // the owner's tile, row lo
  const uint32_t p_sel = hi ? 0x01000504u : 0x05040100u;

  fetch(k_begin);
  for (int k0 = k_begin; k0 < k_end; k0 += 16) {
    // kQ8: this step's K as bf16 fragments in kv_c-scale units (key lo's
    // latent as integers, its pe times k_pe scale / kv_c scale).
    float ksc = 1.f;
    if constexpr (kQ8) {
#pragma unroll
      for (int f = 0; f < kNF; ++f) kf[f] = q8x16_frag(rk[f]);
      const float pe_ratio = rsc_lat > 0.f ? (rsc_pe / rsc_lat) : 0.f;
      kf[kNF] = has_pe ? q8x16_scaled_frag(rk[kNF], pe_ratio) : bf16x16{};
      ksc = rsc_lat;
    }
    // V^T: dims (16 f + 8 hi + e) x key lo of this step, the wave's own slice.
#pragma unroll
    for (int f = 0; f < kNF; ++f)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        vt[(16 * f + 8 * hi + e) * kVP + lo] =
            static_cast<uint16_t>(hi ? kf[f][8 + e] : kf[f][e]);

    // Partial S^T over the wave's dims: element e of tile i is key
    // k0 + 2 e + hi, row lo.
    f32x8 s[kMT];
#pragma unroll
    for (int i = 0; i < kMT; ++i) {
      s[i] = f32x8{};
      const uint16_t* qrow = qrow_ptr(q_nope, qn[i]);
#pragma unroll
      for (int f = 0; f < kNF; ++f) s[i] = wmma_bf16(kf[f], load16(qrow + 16 * f), s[i]);
      if (has_pe) s[i] = wmma_bf16(kf[kNF], load16(qrow_ptr(q_pe, qp[i])), s[i]);
    }
    // The next step's rows load across the exchange, softmax and PV below.
    if (k0 + 16 < k_end) fetch(k0 + 16);

#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const int i = g / 2, e = 4 * (g % 2);
      s_part[wave][g][lane] = make_float4(s[i][e], s[i][e + 1], s[i][e + 2], s[i][e + 3]);
    }
    if constexpr (kQ8) {
      if (wave == 0 && hi == 0) s_ksc[lo] = ksc;
    }
    barrier();
    if (own >= 0) {
      // Tile own: the partials summed over the waves in order; element e is
      // key k0 + 2 e + hi of row lo.
      // Loaded kPartBatch waves at a time (RAON_MLA_PART_BATCH, default all
      // 8); the sums run in the same wave order either way.
      float sv[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) sv[e] = 0.f;
#pragma unroll
      for (int w0 = 0; w0 < kWaves; w0 += kPartBatch) {
        float4 part[kPartBatch][2];
#pragma unroll
        for (int j = 0; j < kPartBatch; ++j) {
          part[j][0] = s_part[w0 + j][2 * own][lane];
          part[j][1] = s_part[w0 + j][2 * own + 1][lane];
        }
#pragma unroll
        for (int j = 0; j < kPartBatch; ++j) {
          sv[0] += part[j][0].x;
          sv[1] += part[j][0].y;
          sv[2] += part[j][0].z;
          sv[3] += part[j][0].w;
          sv[4] += part[j][1].x;
          sv[5] += part[j][1].y;
          sv[6] += part[j][1].z;
          sv[7] += part[j][1].w;
        }
      }
      // Online softmax per row (the other half of the wave holds the row's
      // other 8 keys), P^T as bf16 B fragments.
      // kQ8: key k0 + 2 e + hi's kv_c scale, on its score and its P.
      float kscale[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) kscale[e] = kQ8 ? s_ksc[2 * e + hi] : 1.f;
      float m_loc = -INFINITY;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float v = sv[e] * (kQ8 ? scale_log2 * kscale[e] : scale_log2);
        sv[e] = k0 + 2 * e + hi < lim_own ? v : -INFINITY;
        m_loc = fmaxf(m_loc, sv[e]);
      }
      m_loc = fmaxf(m_loc, xor_shuffle_f32(m_loc, 16));
      const float m_new = fmaxf(m_run, m_loc);
      const float m_ref = m_new == -INFINITY ? 0.f : m_new;
      const float alpha = __builtin_amdgcn_exp2f(m_run - m_ref);
      float l_loc = 0.f;
      uint32_t pk[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float p = __builtin_amdgcn_exp2f(sv[e] - m_ref);
        l_loc += p;
        const uint32_t mine = round_bf16_hi(kQ8 ? p * kscale[e] : p) >> 16;
        const uint32_t other = static_cast<uint32_t>(xor_shuffle_b32(static_cast<int>(mine), 16));
        pk[e] = __builtin_amdgcn_perm(other, mine, p_sel);
      }
      l_loc += xor_shuffle_f32(l_loc, 16);
      l_run = l_run * alpha + l_loc;
      m_run = m_new;
      s_p[own][0][lane] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
      s_p[own][1][lane] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
      s_alpha[own][lane] = alpha;
    }
    barrier();

    bf16x16 pf[kMT];
#pragma unroll
    for (int i = 0; i < kMT; ++i) {
      const float alpha = s_alpha[i][lane];
      // alpha is exactly 1 for a row whose max did not move: skip the
      // multiplies when that holds for every row of the tile.
      if (__builtin_amdgcn_ballot_w32(alpha != 1.f) != 0u) {
#pragma unroll
        for (int f = 0; f < kNF; ++f)
#pragma unroll
          for (int e = 0; e < 8; ++e) o_acc[f][i][e] *= alpha;
      }
      const uint4 a = s_p[i][0][lane], b = s_p[i][1][lane];
      const uint32_t pk[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        pf[i][2 * e] = static_cast<short>(pk[e] & 0xffffu);
        pf[i][2 * e + 1] = static_cast<short>(pk[e] >> 16);
      }
    }

    // O^T[d][row] += V^T[d][key] P^T: element e of fragment f is dim
    // 64 wave + 16 f + 2 e + hi, row lo.
#pragma unroll
    for (int f = 0; f < kNF; ++f) {
      const bf16x16 vf = load_frag_bf16(vt + f * 16 * kVP, kVP, lane);
#pragma unroll
      for (int i = 0; i < kMT; ++i) o_acc[f][i] = wmma_bf16(vf, pf[i], o_acc[f][i]);
    }
    __builtin_amdgcn_wave_barrier();  // this step's V^T reads before the next writes
  }

#pragma unroll
  for (int i = 0; i < kMT; ++i) {
    if (!valid[i]) continue;
    const int64_t pr = (int64_t(n) * rows + row0 + 16 * i + lo) * nsplit + split;
    float* prow = o_part + pr * kLat + 64 * wave;
#pragma unroll
    for (int f = 0; f < kNF; ++f)
#pragma unroll
      for (int e = 0; e < 8; ++e) prow[16 * f + 2 * e + hi] = o_acc[f][i][e];
  }
  if (own >= 0 && valid_own && hi == 0) {
    const int64_t pr = (int64_t(n) * rows + row0 + 16 * own + lo) * nsplit + split;
    ml_part[2 * pr] = m_run;
    ml_part[2 * pr + 1] = l_run;
  }
}

// Combines the segments of one (row, head): 128 threads x 4 dims. A segment
// whose max is -inf saw no key and is skipped; a row with no key at all gets
// zeros (and LSE -inf), as the Triton kernel's zero-initialized output.
__global__ __launch_bounds__(128) void mla_decode_reduce_kernel(
    uint16_t* __restrict__ out, float* __restrict__ lse,
    const float* __restrict__ o_part, const float* __restrict__ ml_part, int nsplit,
    int heads, int64_t so_t, int64_t so_h) {
  const int64_t qh = blockIdx.x;
  const int b = static_cast<int>(qh / heads), h = static_cast<int>(qh % heads);
  const float* ml = ml_part + qh * nsplit * 2;
  constexpr int kBatch = 8;
  float m = -INFINITY;
  for (int s0 = 0; s0 < nsplit; s0 += kBatch) {
    float mx[kBatch];
#pragma unroll
    for (int j = 0; j < kBatch; ++j) mx[j] = ml[2 * min(s0 + j, nsplit - 1)];
#pragma unroll
    for (int j = 0; j < kBatch; ++j) m = fmaxf(m, mx[j]);
  }
  float l = 0.f;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (m != -INFINITY) {
    for (int s0 = 0; s0 < nsplit; s0 += kBatch) {
      float mx[kBatch], sum[kBatch];
      float4 o[kBatch];
#pragma unroll
      for (int j = 0; j < kBatch; ++j) {
        const int s = min(s0 + j, nsplit - 1);
        mx[j] = ml[2 * s];
        sum[j] = ml[2 * s + 1];
      }
#pragma unroll
      for (int j = 0; j < kBatch; ++j)
        o[j] = s0 + j < nsplit && mx[j] != -INFINITY
                   ? reinterpret_cast<const float4*>(
                         o_part + (qh * nsplit + s0 + j) * kLat)[threadIdx.x]
                   : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int j = 0; j < kBatch; ++j) {
        if (s0 + j < nsplit && mx[j] != -INFINITY) {
          const float w = exp2f(mx[j] - m);
          l += w * sum[j];
          acc.x += w * o[j].x;
          acc.y += w * o[j].y;
          acc.z += w * o[j].z;
          acc.w += w * o[j].w;
        }
      }
    }
  }
  const float inv = l > 0.f ? 1.f / l : 0.f;
  uint32_t* orow = reinterpret_cast<uint32_t*>(out + b * so_t + h * so_h + 4 * threadIdx.x);
  orow[0] = pack_bf16x2(acc.x * inv, acc.y * inv);
  orow[1] = pack_bf16x2(acc.z * inv, acc.w * inv);
  if (lse != nullptr && threadIdx.x == 0)
    lse[qh] = l > 0.f ? (m + log2f(l)) * 0.6931471805599453f : -INFINITY;
}

}  // namespace

// out: [B, H, 512] bf16; lse (optional): [B, H] fp32, natural log; q_nope
// [B, H, 512] and q_pe [B, H, 64] bf16 (any row / head strides, 16-byte aligned
// rows); kv_cache: [num_blocks, block_size, 576] bf16 (block and token strides
// free, block_size % 16 == 0), or the int8_per_token_head cache [num_blocks,
// block_size, 584] int8 (rows [kv_c 512 | k_pe 64 | two fp32 scales], 8-byte
// aligned); seq_lens [N] int32 (each request's length with
// all its query tokens); block_table [>= N, max_blocks] int32. B = N * qlen:
// the qlen query tokens of request n are rows n * qlen .. n * qlen + qlen - 1.
// num_splits key segments per request at most, each at least min_chunk keys
// (a multiple of 16).
void mla_decode_bf16(torch::Tensor& out, const std::optional<torch::Tensor>& lse,
                     const torch::Tensor& q_nope, const torch::Tensor& q_pe,
                     const torch::Tensor& kv_cache, const torch::Tensor& seq_lens,
                     const torch::Tensor& block_table, int64_t num_splits,
                     int64_t min_chunk, double scale, bool causal) {
  TORCH_CHECK(q_nope.scalar_type() == at::kBFloat16 && q_nope.dim() == 3 &&
                  q_nope.size(2) == kLat && q_nope.stride(2) == 1 &&
                  q_nope.stride(0) % 8 == 0 && q_nope.stride(1) % 8 == 0 &&
                  q_nope.data_ptr() != nullptr &&
                  reinterpret_cast<uintptr_t>(q_nope.data_ptr()) % 16 == 0,
              "q_nope must be bf16 [B, H, 512] with 16-byte aligned rows");
  const int64_t nrows = q_nope.size(0), heads = q_nope.size(1);
  TORCH_CHECK(q_pe.scalar_type() == at::kBFloat16 && q_pe.dim() == 3 &&
                  q_pe.size(0) == nrows && q_pe.size(1) == heads &&
                  q_pe.size(2) == kRope && q_pe.stride(2) == 1 &&
                  q_pe.stride(0) % 8 == 0 && q_pe.stride(1) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(q_pe.data_ptr()) % 16 == 0,
              "q_pe must be bf16 [B, H, 64] with 16-byte aligned rows");
  const bool q8 = kv_cache.scalar_type() == at::kChar;
  if (q8) {
    TORCH_CHECK(kv_cache.dim() == 3 && kv_cache.size(2) == kRowBytes8 &&
                    kv_cache.stride(2) == 1 && kv_cache.stride(0) % 8 == 0 &&
                    kv_cache.stride(1) % 8 == 0 && kv_cache.size(1) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) % 8 == 0,
                "int8 kv_cache must be [blocks, block_size % 16 == 0, 584] with "
                "8-byte aligned rows");
  } else {
    TORCH_CHECK(kv_cache.scalar_type() == at::kBFloat16 && kv_cache.dim() == 3 &&
                    kv_cache.size(2) == kRowDims && kv_cache.stride(2) == 1 &&
                    kv_cache.stride(0) % 8 == 0 && kv_cache.stride(1) % 8 == 0 &&
                    kv_cache.size(1) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) % 16 == 0,
                "kv_cache must be bf16 [blocks, block_size % 16 == 0, 576] with "
                "16-byte aligned rows (or int8 [blocks, block_size, 584])");
  }
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 3 &&
                  out.size(0) == nrows && out.size(1) == heads && out.size(2) == kLat &&
                  out.stride(2) == 1 && out.stride(0) % 4 == 0 && out.stride(1) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0,
              "out must be bf16 [B, H, 512] with 8-byte aligned rows");
  const int64_t nseq = seq_lens.numel();
  TORCH_CHECK(seq_lens.scalar_type() == at::kInt && seq_lens.dim() == 1 &&
                  seq_lens.is_contiguous() && block_table.scalar_type() == at::kInt &&
                  block_table.dim() == 2 && block_table.stride(1) == 1 &&
                  block_table.size(0) >= nseq,
              "seq_lens [N] and block_table [>= N, max_blocks] must be int32");
  TORCH_CHECK(nseq > 0 ? nrows % nseq == 0 : nrows == 0,
              "B must be a whole number of query tokens per request");
  TORCH_CHECK(num_splits >= 1 && num_splits <= 1024, "num_splits in [1, 1024]");
  TORCH_CHECK(min_chunk >= 16 && min_chunk % 16 == 0, "min_chunk: a multiple of 16");
  float* lse_ptr = nullptr;
  if (lse.has_value()) {
    TORCH_CHECK(lse->scalar_type() == at::kFloat && lse->is_contiguous() &&
                    lse->numel() == nrows * heads,
                "lse must be contiguous fp32 [B, H]");
    lse_ptr = lse->data_ptr<float>();
  }
  if (nrows == 0) return;
#if RAON_MLA_Q_OFF32
  {
    const int64_t span_n = (nrows - 1) * q_nope.stride(0) + (heads - 1) * q_nope.stride(1) + kLat;
    const int64_t span_p = (nrows - 1) * q_pe.stride(0) + (heads - 1) * q_pe.stride(1) + kRope;
    TORCH_CHECK(span_n < (int64_t(1) << 31) && span_p < (int64_t(1) << 31),
                "RAON_MLA_Q_OFF32: the query tensors must span < 2^31 elements");
  }
#endif
  const int64_t qlen = nrows / nseq;
  const int64_t rows = qlen * heads;
  const bool verify_tile = qlen > 1 && nseq >= kVerifyMinSeqs;
  const bool small_verify = qlen > 1 && !verify_tile;
  const int64_t block_rows =
      16 * (verify_tile ? kVerifyMT : small_verify ? kSmallVerifyMT : kDecodeMT);
  auto f32 = q_nope.options().dtype(at::kFloat);
  torch::Tensor o_part = torch::empty({nrows * heads * num_splits * kLat}, f32);
  torch::Tensor ml_part = torch::empty({nrows * heads * num_splits * 2}, f32);
  auto stream = at::hip::getCurrentHIPStream();
  const float scale_log2 = static_cast<float>(scale) * 1.4426950408889634f;
  const dim3 grid((rows + block_rows - 1) / block_rows, num_splits, nseq);
  auto kernel = q8 ? (verify_tile    ? mla_decode_kernel<kVerifyMT, true>
                     : small_verify ? mla_decode_kernel<kSmallVerifyMT, true>
                                    : mla_decode_kernel<kDecodeMT, true>)
                  : (verify_tile    ? mla_decode_kernel<kVerifyMT, false>
                     : small_verify ? mla_decode_kernel<kSmallVerifyMT, false>
                                    : mla_decode_kernel<kDecodeMT, false>);
  kernel<<<grid, kThreads, 0, stream>>>(
      o_part.data_ptr<float>(), ml_part.data_ptr<float>(),
      reinterpret_cast<const uint16_t*>(q_nope.data_ptr()),
      reinterpret_cast<const uint16_t*>(q_pe.data_ptr()), q_nope.stride(0),
      q_nope.stride(1), q_pe.stride(0), q_pe.stride(1),
      static_cast<const void*>(kv_cache.data_ptr()), kv_cache.stride(0),
      kv_cache.stride(1), seq_lens.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(),
      block_table.stride(0), static_cast<int>(kv_cache.size(1)), static_cast<int>(heads),
      static_cast<int>(qlen), causal ? 1 : 0, scale_log2, static_cast<int>(num_splits),
      static_cast<int>(min_chunk));
  mla_decode_reduce_kernel<<<dim3(nrows * heads), 128, 0, stream>>>(
      reinterpret_cast<uint16_t*>(out.data_ptr()), lse_ptr, o_part.data_ptr<float>(),
      ml_part.data_ptr<float>(), static_cast<int>(num_splits), static_cast<int>(heads),
      out.stride(0), out.stride(1));
}

}  // namespace strix
