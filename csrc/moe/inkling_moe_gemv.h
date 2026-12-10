// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 Mini expert GEMV over routing tiles of at most 16 rows (decode,
// verify and small batches), NVFP4 (pre-tiled) or MXFP8 (row-major) weights.
// Device code shared by inkling_moe_gemv.hip and inkling_moe_decode.hip.
//
// One work item = (expert tile, 128 output columns): 256 threads, two halves
// x 128 weight rows; a thread streams one weight row, the halves take
// alternating 64-wide K steps (even / odd), the tile's activation rows sit in
// LDS (576 columns at a time) and every weight is decoded once for all rows.
//
// NVFP4: the arithmetic of nvfp4_moe_gemv.hip, step for step: e2m1 pairs to
// bf16 by v_perm, v_dot2_f32_bf16 per 16-column group, the e4m3 scale in an
// fp32 FMA, the halves added (even + odd), amax / denominator, so outputs
// match that kernel bitwise (its 1152-column staging differs, not the order).
//
// MXFP8: e4m3 bytes become fp16 bits 2^-8 times their value (exact,
// subnormals included), the activations fp16 (round toward zero at staging,
// exact in fp16's normal range, as the WMMA kernels stage them),
// v_dot2_f32_f16 over each 32-column block, then one FMA by 2^(s - 119) (the
// e8m0 scale and the 2^8): products exact, fp32 sums. The Triton GEMV it
// replaces sums the same products in another order.
//
// Epilogues: plain bf16 rows; the port's softcapped SwiGLU on interleaved
// (gate, up) rows with the routing weight (bf16 [rows, N / 2]; the same
// expression as nvfp4_moe_gemv's); and COMBINE (w2 of the decode path): the
// down rows are stored, then the last of the column block's `max_ctas` items
// to finish (a count, nobody waits) sums each token's slots for those 128
// columns in slot order from zero and rounds once to bf16, as the port's
// `_combine_kernel` does, and resets its counter.
#pragma once

#include "inkling_moe_common.h"

namespace strix {
namespace inkling {

constexpr int kGemvRows = 16;     // rows of a routing tile
constexpr int kGemvChunk = 576;   // activation columns staged per pass (9 K steps)
constexpr int kGemvThreads = 256;

struct GemvLds {
  uint4 a[kGemvRows * kGemvChunk / 8];  // 16-bit rows, 8 per uint4
  float red[kGemvRows][128];
};

struct GemvArgs {
  const uint16_t* act;       // bf16 [rows or T, K]
  const int32_t* row_token;  // optional: A row r is act[row_token[r]]
  const void* weight;        // NVFP4 pre-tiled u8 / MXFP8 e4m3 [E, N, K]
  const void* scales;        // NVFP4 e4m3 pre-tiled / MXFP8 e8m0 [E, N, K/32]
  const float* amax;         // NVFP4 only
  const float* denominator;  // NVFP4 only
  const int32_t* tiles;
  uint16_t* out;             // bf16 [rows, N] or [rows, N / 2]
  const float* gammas;       // SwiGLU only
  float gate_cap, up_cap;
  int max_ctas, tile_rows, n, k;
  // COMBINE only
  const int32_t* src2dst;
  uint16_t* comb_out;  // bf16 [T, N]
  int* comb_count;     // [N / 128] counters (zero, left zero)
  int t, topk;
};

__device__ __forceinline__ float gemv_dot2_bf16(uint32_t a, uint32_t b, float c) {
  bf16x2_t x, y;
  __builtin_memcpy(&x, &a, 4);
  __builtin_memcpy(&y, &b, 4);
  return __builtin_amdgcn_fdot2_f32_bf16(x, y, c, false);
}

__device__ __forceinline__ float gemv_dot2_f16(uint32_t a, uint32_t b, float c) {
  f16x2_t x, y;
  __builtin_memcpy(&x, &a, 4);
  __builtin_memcpy(&y, &b, 4);
  return __builtin_amdgcn_fdot2(x, y, c, false);
}

// nvfp4_moe_gemv.hip's e2m1x2_bf16 and e4m3_to_f32.
__device__ __forceinline__ uint32_t gemv_e2m1x2_bf16(uint32_t p) {
  const uint32_t m0 = p & 7u, m1 = (p >> 4) & 7u;
  uint32_t lo, hi;
  asm("v_perm_b32 %0, %1, %2, %3"
      : "=v"(lo)
      : "v"(0xC0804000u), "v"(0xC0800000u), "v"(m0 | (m1 << 16) | 0x0C000C00u));
  asm("v_perm_b32 %0, %1, %2, %3"
      : "=v"(hi)
      : "v"(0x40404040u), "v"(0x3F3F3F00u), "v"((m0 << 8) | (m1 << 24) | 0x000C000Cu));
  return lo | hi | ((p & 8u) << 12) | ((p & 0x80u) << 24);
}

__device__ __forceinline__ float gemv_e4m3_to_f32(uint32_t b) {
  const uint32_t e = (b >> 3) & 15u, m = b & 7u;
  const float normal = __uint_as_float(((e + 120u) << 23) | (m << 20));
  const float v = e ? normal : float(m) * 0.001953125f;
  return (b & 0x80u) ? -v : v;
}

// nvfp4_moe_gemv.hip's softcap (libm tanhf).
__device__ __forceinline__ float gemv_softcap(float x, float cap, float inv_cap) {
  float q = x * inv_cap;
  q = fmaf(-fmaxf(fmaf(q, cap, -x), -3.4028234663852886e38f), inv_cap, q);
  return cap > 0.f ? cap * tanhf(q) : x;
}

// The COMBINE tail: after this item stored its down rows, count it; the last
// item of column block `n_blk` sums every token's slots for its 128 columns.
template <int THREADS>
__device__ __forceinline__ void gemv_combine_tail(const GemvArgs& a, int n_blk, int& last_flag) {
  release_block();
  if (threadIdx.x == 0)
    last_flag = atomic_add_agent(a.comb_count + n_blk, 1) == a.max_ctas - 1;
  acquire_block();
  if (!last_flag) return;
  if (threadIdx.x == 0) store_relaxed_agent(a.comb_count + n_blk, 0);
  // 128 columns x T tokens; a thread takes 2 columns of one token.
  for (int i = threadIdx.x; i < a.t * 64; i += THREADS) {
    const int tok = i / 64;
    const int col = n_blk * 128 + (i % 64) * 2;
    float acc0 = 0.f, acc1 = 0.f;
    for (int s = 0; s < a.topk; ++s) {
      const int row = a.src2dst[tok * a.topk + s];
      uint32_t v = 0;
      if (row >= 0) v = *reinterpret_cast<const uint32_t*>(a.out + (int64_t)row * a.n + col);
      acc0 += bf16_lo(v);
      acc1 += bf16_hi(v);
    }
    *reinterpret_cast<uint32_t*>(a.comb_out + (int64_t)tok * a.n + col) =
        (uint32_t)f32_to_bf16_rtne(acc0) | ((uint32_t)f32_to_bf16_rtne(acc1) << 16);
  }
}

// One item. Returns without touching `out` when the tile is past the routed
// tiles (COMBINE still counts it).
template <bool MXFP8, bool SWIGLU, bool COMBINE>
__device__ __forceinline__ void gemv_item(const GemvArgs& a, int tile, int n_blk, GemvLds& s,
                                          int& last_flag) {
  static_assert(!(SWIGLU && COMBINE), "COMBINE is the w2 epilogue");
  const int num_tiles = min(a.tiles[2 * a.max_ctas], a.max_ctas);
  const int row0 = tile * a.tile_rows;
  const int num_rows =
      tile < num_tiles ? min(a.tiles[a.max_ctas + tile] - row0, kGemvRows) : 0;
  if (num_rows <= 0) {
    if constexpr (COMBINE) gemv_combine_tail<kGemvThreads>(a, n_blk, last_flag);
    return;
  }
  const int expert = a.tiles[tile];
  const int tid = threadIdx.x;
  const int wrow = tid & 127;
  const int half = tid >> 7;
  const int n_tiles = a.n / 128;
  const int k_tiles = a.k / 64;

  float acc[kGemvRows];
#pragma unroll
  for (int r = 0; r < kGemvRows; ++r) acc[r] = 0.f;

  for (int c0 = 0; c0 < a.k; c0 += kGemvChunk) {
    const int cols = min(kGemvChunk, a.k - c0);
    const int vec_per_row = cols / 8;
    strix::barrier();
    for (int i = tid; i < num_rows * vec_per_row; i += kGemvThreads) {
      const int r = i / vec_per_row, v = i % vec_per_row;
      const int64_t src = a.row_token ? a.row_token[row0 + r] : row0 + r;
      uint4 val = *reinterpret_cast<const uint4*>(a.act + src * a.k + c0 + v * 8);
      if constexpr (MXFP8) val = bf16x8_to_f16x8(val);
      s.a[r * (kGemvChunk / 8) + v] = val;
    }
    strix::barrier();
    const int kt0 = c0 / 64;
    const int kt_end = kt0 + cols / 64;
    // Half h takes the K steps with kt % 2 == h, in order, as in the
    // 1152-column staging of nvfp4_moe_gemv.
    for (int kt = kt0 + ((kt0 ^ half) & 1); kt < kt_end; kt += 2) {
      const int lds_col = (kt - kt0) * 8;
      if constexpr (!MXFP8) {
        const int64_t tile0 = ((int64_t)expert * n_tiles + n_blk) * k_tiles;
        const int64_t base = (tile0 + kt) * 128 + wrow;
        const uint4* packed = static_cast<const uint4*>(a.weight);
        const uint32_t* scales = static_cast<const uint32_t*>(a.scales);
        const uint4 w0 = packed[base * 2];
        const uint4 w1 = packed[base * 2 + 1];
        const uint32_t sc = scales[base];
        const uint32_t words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          uint32_t wb[8];
#pragma unroll
          for (int j = 0; j < 8; ++j)
            wb[j] = gemv_e2m1x2_bf16((words[2 * g + j / 4] >> ((j % 4) * 8)) & 0xFFu);
          const float sg = gemv_e4m3_to_f32((sc >> (8 * g)) & 0xFFu);
#pragma unroll
          for (int r = 0; r < kGemvRows; ++r) {
            if (r < num_rows) {
              const uint4 a0 = s.a[r * (kGemvChunk / 8) + lds_col + 2 * g];
              const uint4 a1 = s.a[r * (kGemvChunk / 8) + lds_col + 2 * g + 1];
              float p = gemv_dot2_bf16(wb[0], a0.x, 0.f);
              p = gemv_dot2_bf16(wb[1], a0.y, p);
              p = gemv_dot2_bf16(wb[2], a0.z, p);
              p = gemv_dot2_bf16(wb[3], a0.w, p);
              p = gemv_dot2_bf16(wb[4], a1.x, p);
              p = gemv_dot2_bf16(wb[5], a1.y, p);
              p = gemv_dot2_bf16(wb[6], a1.z, p);
              p = gemv_dot2_bf16(wb[7], a1.w, p);
              acc[r] = fmaf(p, sg, acc[r]);
            }
          }
        }
      } else {
        const int64_t wr = (int64_t)expert * a.n + n_blk * 128 + wrow;
        const uint4* wp =
            reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(a.weight) + wr * a.k) +
            kt * 4;
        const uint4 q[4] = {wp[0], wp[1], wp[2], wp[3]};
        const uint32_t sc2 = *reinterpret_cast<const uint16_t*>(
            static_cast<const uint8_t*>(a.scales) + wr * (a.k / 32) + kt * 2);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          // fp32 2^(s - 127 + 8): undoes the 2^-8 of the fp16 weight bits.
          const float mult = __uint_as_float((((sc2 >> (8 * g)) & 0xFFu) + 8u) << 23);
          uint32_t wf[16];  // 32 weights as fp16 pairs
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint4 v = q[2 * g + h];
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const uint32_t lo = (words[i] & 0xFFu) | ((words[i] & 0xFF00u) << 8);
              const uint32_t hi = ((words[i] >> 16) & 0xFFu) | ((words[i] >> 8) & 0xFF0000u);
              wf[h * 8 + 2 * i] = e4m3x2_f16_unscaled(lo);
              wf[h * 8 + 2 * i + 1] = e4m3x2_f16_unscaled(hi);
            }
          }
#pragma unroll
          for (int r = 0; r < kGemvRows; ++r) {
            if (r < num_rows) {
              const uint4* ar = &s.a[r * (kGemvChunk / 8) + lds_col + 4 * g];
              float p = 0.f;
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const uint4 av = ar[j];
                p = gemv_dot2_f16(wf[4 * j + 0], av.x, p);
                p = gemv_dot2_f16(wf[4 * j + 1], av.y, p);
                p = gemv_dot2_f16(wf[4 * j + 2], av.z, p);
                p = gemv_dot2_f16(wf[4 * j + 3], av.w, p);
              }
              acc[r] = fmaf(p, mult, acc[r]);
            }
          }
        }
      }
    }
  }

  // The two K halves: even + odd.
  strix::barrier();
  if (half == 1) {
#pragma unroll
    for (int r = 0; r < kGemvRows; ++r)
      if (r < num_rows) s.red[r][wrow] = acc[r];
  }
  strix::barrier();
  if (half == 0) {
    const float outer = MXFP8 ? 1.f : a.amax[expert] / a.denominator[0];
    const int col = n_blk * 128 + wrow;
    const bool gate_lane = (wrow & 1) == 0;
    const float my_cap = gate_lane ? a.gate_cap : a.up_cap;
    const float my_inv_cap = my_cap > 0.f ? 1.f / my_cap : 0.f;
#pragma unroll
    for (int r = 0; r < kGemvRows; ++r) {
      if (r < num_rows) {
        const float v = MXFP8 ? (acc[r] + s.red[r][wrow]) : (acc[r] + s.red[r][wrow]) * outer;
        uint32_t u = __float_as_uint(v);
        u += 0x7FFFu + ((u >> 16) & 1u);
        if constexpr (SWIGLU) {
          const float gv = __uint_as_float((u >> 16) << 16);
          const float sig = gate_lane ? 1.f / (1.f + exp2f(gv * -1.4426950408889634f)) : 1.f;
          const float part = gemv_softcap(gv, my_cap, my_inv_cap) * sig;
          const float y = (part * __shfl_xor(part, 1, 32)) * a.gammas[row0 + r];
          uint32_t hh = __float_as_uint(y);
          hh += 0x7FFFu + ((hh >> 16) & 1u);
          if (gate_lane) a.out[(int64_t)(row0 + r) * (a.n / 2) + (col >> 1)] = (uint16_t)(hh >> 16);
        } else {
          a.out[(int64_t)(row0 + r) * a.n + col] = (uint16_t)(u >> 16);
        }
      }
    }
  }
  if constexpr (COMBINE) gemv_combine_tail<kGemvThreads>(a, n_blk, last_flag);
}

}  // namespace inkling
}  // namespace strix
