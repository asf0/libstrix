// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 CIRU AI. Adapted for libstrix.
//
// NVFP4 grouped expert GEMM (Inkling 2 Mini prefill) on gfx1151 fp16 WMMA,
// derived from the paired-M128 / M64-tail K64 kernel of
// https://github.com/ciru-ai/Inkling-2-Mini-CIRU-Halo-Agent-gfx1151
// (overlay/vllm/models/inkling2/amd/ops/hip_moe_prefill.hip, Apache-2.0).
//
// Weights stay NVFP4 in CIRU's pre-tiled layout (`pretile_nvfp4`):
//   packed [E, N/128, K/64, 128 rows, 32 B]   e2m1 pairs, byte j = k 2j low,
//                                             2j+1 high
//   scales [E, N/128, K/64, 128 rows, 4 B]    e4m3, one per 16 columns
// and are decoded to fp16 as they are staged into LDS: one v_perm_b32 maps
// four nibble codes to the fp16 high bytes of 2 x e2m1, the e4m3 scale becomes
// fp16 with a shift (halved, offsetting the 2x), and one v_pk_mul_f16 scales a
// pair. The global scale amax[e] / denominator is applied to the fp32 sums.
//
// FMT_MXFP8 runs the same kernel on MXFP8 experts (Inkling 2 Mini layers
// 20-23) in their native layout: e4m3 [E, N, K], e8m0 scales [E, N, K/32].
// fp16 bits (b & 0x7F) << 7 | (b & 0x80) << 8 are exactly 2^-8 times the e4m3
// value (subnormals included), and one v_pk_mul_f16 by 2^(s - 119) restores
// the scaled weight exactly while the scale byte s is in [105, 134] (the
// caller checks).
//
// SWIGLU fuses the port's softcapped SwiGLU into the w13 epilogue: the w13
// rows are interleaved (gate, up) pairs, so a pair sits in neighbouring lanes;
// out is [rows, N / 2] of bf16(((softcap(g) * sigmoid(g)) * softcap(u)) * gamma)
// with g, u the bf16-rounded GEMM outputs, as `_situ_bf16_kernel` computes.
//
// With `row_token`, A row r is act[row_token[r]] (act = the token rows, no
// routed copy); otherwise act[r].
//
// Rows come from libstrix's routing layout: expert tile t owns rows
// [t * TILE, row_end[t]) of `act` / `out` (tiles = [expert..., row_end...,
// count]); an expert's tiles are consecutive and all full but its last, so
// its rows are contiguous. TILE == 64: every tile runs as one M64 block.
// TILE >= 128: each tile is cut into 128-row blocks, and each block runs in
// exactly one of three launches (the others' copies exit at once):
//   M128     a block with more than 64 rows, unless M128+64 runs it;
//   M128+64  an expert of 129-192 rows: its one full block also computes the
//            1-64 rows after it (in its tile, or in the expert's next tile)
//            with the weight tiles it decoded, and the block holding those
//            rows does not run;
//   M64      a block with 1-64 rows that M128+64 did not take.
// A lone small block costs a whole panel decode (an M64 block holding 11 rows
// costs as much as a full one), which is what M128+64 saves for the routing's
// 128 +- 11 rows per expert at a 2k-token chunk. An expert with two or more
// full blocks keeps its remainder in an M64 block: its full blocks run side by
// side in the M128 launch (CIRU's order below), and taking the last one out
// into the M128+64 launch measured slower (8k-token chunks, TILE 256).
#include <ATen/hip/HIPContext.h>
#include <hip/hip_fp16.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

constexpr int kNTile = 128;
constexpr int kKTile = 64;
constexpr int kKStride = 72;  // 64 + 8 fp16 pad: conflict-free b128 LDS reads

__device__ __forceinline__ uint16_t f32_to_bf16_rtne(float x) {
  uint32_t u = __float_as_uint(x);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

// 8 bf16 -> 8 fp16 (exact in fp16 range; activations here are bounded).
__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 v) {
  auto cvt2 = [](uint32_t u) -> uint32_t {
    float f0 = __uint_as_float(u << 16);
    float f1 = __uint_as_float(u & 0xFFFF0000u);
    uint32_t pk;
    asm("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(pk) : "v"(f0), "v"(f1));
    return pk;
  };
  return make_uint4(cvt2(v.x), cvt2(v.y), cvt2(v.z), cvt2(v.w));
}

// 8 packed bytes (16 e2m1 codes) and their e4m3 scale -> 16 fp16.
__device__ __forceinline__ void unpack_nvfp4_16(uint32_t p0, uint32_t p1,
                                                uint32_t scale_byte, uint4& o0,
                                                uint4& o1) {
  // Normal e4m3 (scale_byte >= 8) -> fp16 bits, exponent rebiased by 7 (not
  // 8): half the scale. Subnormals and zero (0..7) have no fp16 exponent to
  // build that way, so they take the value scale_byte * 2^-10 (half of
  // scale_byte * 2^-9, offsetting the 2x in the e2m1 table).
  const uint32_t scale_f16 =
      scale_byte < 8u
          ? static_cast<uint32_t>(
                __builtin_bit_cast(uint16_t, static_cast<_Float16>(float(scale_byte) * 0.0009765625f)))
          : ((scale_byte << 7) + 0x1C00u);
  const uint32_t scale_pk = scale_f16 | (scale_f16 << 16);
  uint32_t dst[8];
  const uint32_t words[2] = {p0, p1};
#pragma unroll
  for (int w = 0; w < 2; ++w) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t packed = (words[w] >> (b * 8)) & 0xFFu;
      // fp16 high bytes of 2 x {0, .5, 1, 1.5, 2, 3, 4, 6}, low byte zero.
      const uint32_t sel =
          0x000C000Cu | ((packed & 7u) << 8) | ((packed & 0x70u) << 20);
      uint32_t mags;
      asm("v_perm_b32 %0, %1, %2, %3"
          : "=v"(mags)
          : "v"(0x4A484644u), "v"(0x42403C00u), "v"(sel));
      const uint32_t sgn = mags | ((packed & 8u) << 12) | ((packed & 128u) << 24);
      uint32_t scaled;
      asm("v_pk_mul_f16 %0, %1, %2" : "=v"(scaled) : "v"(sgn), "v"(scale_pk));
      dst[w * 4 + b] = scaled;
    }
  }
  o0 = make_uint4(dst[0], dst[1], dst[2], dst[3]);
  o1 = make_uint4(dst[4], dst[5], dst[6], dst[7]);
}

// 16 e4m3 bytes and their e8m0 scale byte -> 16 fp16.
__device__ __forceinline__ void unpack_mxfp8_16(uint4 w, uint32_t scale_byte, uint4& o0,
                                                uint4& o1) {
  // Fast fp16 path only where 2^(scale_byte - 119) is a normal fp16 (105..134);
  // other scale bytes (e8m0 subnormals, large exponents, NaN) take the fp32
  // path, whose unsigned math cannot wrap into a wrong exponent.
  const bool fast = scale_byte >= 105u && scale_byte <= 134u;
  const uint32_t mult = fast ? ((scale_byte - 104u) << 10) : 0u;  // fp16 2^(s - 127 + 8)
  const uint32_t mult_pk = mult | (mult << 16);
  const float fallback_scale =
      fast ? 0.f
           : (256.f * __uint_as_float(scale_byte == 255u ? 0x7FC00000u : (scale_byte << 23)));
  const uint32_t words[4] = {w.x, w.y, w.z, w.w};
  uint32_t dst[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t lo = (words[i] & 0xFFu) | ((words[i] & 0xFF00u) << 8);
    const uint32_t hi = ((words[i] >> 16) & 0xFFu) | ((words[i] >> 8) & 0xFF0000u);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t x = h ? hi : lo;
      const uint32_t bits = ((x & 0x007F007Fu) << 7) | ((x & 0x00800080u) << 8);
      if (fast) {
        uint32_t scaled;
        asm("v_pk_mul_f16 %0, %1, %2" : "=v"(scaled) : "v"(bits), "v"(mult_pk));
        dst[i * 2 + h] = scaled;
      } else {
        const float f0 = static_cast<float>(
                             __builtin_bit_cast(_Float16, static_cast<uint16_t>(bits & 0xFFFFu))) *
                         fallback_scale;
        const float f1 = static_cast<float>(
                             __builtin_bit_cast(_Float16, static_cast<uint16_t>(bits >> 16))) *
                         fallback_scale;
        const uint16_t h0 = __builtin_bit_cast(uint16_t, static_cast<_Float16>(f0));
        const uint16_t h1 = __builtin_bit_cast(uint16_t, static_cast<_Float16>(f1));
        dst[i * 2 + h] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
      }
    }
  }
  o0 = make_uint4(dst[0], dst[1], dst[2], dst[3]);
  o1 = make_uint4(dst[4], dst[5], dst[6], dst[7]);
}


// The w13 epilogue's softcap and sigmoid on the hardware exp2 / rcp. q = x / cap
// with the port's division (`_div_rn`: the product with the rounded reciprocal
// and one FMA correction, exact for its caps 4, 25), then
// cap * tanh(q) = cap * sign(q) * (1 - 2 / (1 + e^(2|q|))), absolute error
// ~1e-7 * cap, under the bf16 rounding that follows. (libm tanhf, an exp2f
// with range checks and an IEEE division were ~20% of the w13 GEMM time.)
__device__ __forceinline__ float softcap_fast(float x, float cap, float inv_cap) {
  float q = x * inv_cap;
  q = fmaf(-fmaxf(fmaf(q, cap, -x), -3.4028234663852886e38f), inv_cap, q);
  const float e = __builtin_amdgcn_exp2f(fabsf(q) * 2.8853900817779268f);
  const float t = 1.f - 2.f * __builtin_amdgcn_rcpf(1.f + e);
  return cap > 0.f ? cap * copysignf(t, q) : x;
}

__device__ __forceinline__ float sigmoid_fast(float x) {
  return __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(x * -1.4426950408889634f));
}

// Rows the 128-row block `b` of expert tile `tile` takes over from the block
// after it (TILE >= 128): when the block is its expert's first and full, and
// the expert's next 128-row block (the rest of this tile, or the next tile
// when it holds the same expert) has 1-64 rows, those rows, which directly
// follow the block's own; else 0. The M128+64, M128 and M64 launches all
// decide from this.
__device__ __forceinline__ int spill_rows(const int32_t* __restrict__ tiles, int max_ctas,
                                          int num_tiles, int tile_rows, int tile, int b) {
  if (b != 0) return 0;  // a full block of the same expert comes before it
  if (tile > 0 && tiles[tile - 1] == tiles[tile]) return 0;  // ... in the tile before
  const int row0 = tile * tile_rows;
  const int end = tiles[max_ctas + tile];
  if (end - row0 < 128) return 0;
  int next_end = end;
  if (tile_rows == 128) {
    if (tile + 1 >= num_tiles || tiles[tile + 1] != tiles[tile]) return 0;
    next_end = tiles[max_ctas + tile + 1];
  }
  const int rest = next_end - (row0 + 128);
  return rest > 0 && rest <= 64 ? rest : 0;
}

// One program: M_TILE rows of one expert tile x 128 output columns, plus (with
// M_EXTRA = 64) up to 64 rows taken over from the next block; that instance's
// blocks are the tiles' first 128-row blocks only. The extra rows'
// 16-row WMMA tiles go to the warps round-robin along M (tile j to warp row
// j % W_M), each multiplied by the B fragments the warp already holds, and
// only the tiles that hold rows run.
template <int M_TILE, int M_EXTRA, int W_M, int W_N, bool SWIGLU, bool FMT_MXFP8>
__global__ __launch_bounds__(32 * W_M * W_N, 2) void nvfp4_moe_wmma_kernel(
    const uint16_t* __restrict__ act,  // bf16 [rows, K]
    // NVFP4: [E, N/128, K/64, 128, 8] u32 / MXFP8: e4m3 [E, N, K]
    const void* __restrict__ weight_ptr,
    // NVFP4: [E, N/128, K/64, 128] u32 / MXFP8: e8m0 [E, N, K/32]
    const void* __restrict__ scale_ptr,
    const float* __restrict__ amax, const float* __restrict__ denominator,
    const int32_t* __restrict__ tiles, uint16_t* __restrict__ out,  // bf16
    const float* __restrict__ gammas, float gate_cap, float up_cap,
    const int32_t* __restrict__ row_token, int max_ctas, int tile_rows, int n, int k) {
  constexpr int kThreads = 32 * W_M * W_N;
  constexpr int kWmRows = M_TILE / W_M;
  constexpr int kWnCols = kNTile / W_N;
  constexpr int kBm = kWmRows / 16;
  constexpr int kBn = kWnCols / 16;
  constexpr int kRows = M_TILE + M_EXTRA;  // A rows staged per K tile
  constexpr int kBx = M_EXTRA / (16 * W_M);  // extra 16-row tiles per warp
  static_assert(M_EXTRA == 0 || (M_TILE == 128 && M_EXTRA % (16 * W_M) == 0),
                "M_EXTRA: 0, or whole 16-row tiles per warp row on M128");
  static_assert((kRows * 8) % kThreads == 0, "A staging: whole chunks per thread");

  // Blocks of M_TILE rows, grouped by 4 along M per column sweep (CIRU's
  // order: neighbouring blocks share the expert's weight tile in cache).
  const int n_tiles = n / kNTile;
  const int pid = blockIdx.x;
  const int block = (pid / (n_tiles * 4)) * 4 + (pid & 3);
  const int n_blk = (pid % (n_tiles * 4)) / 4;

  // Block -> expert tile and rows. TILE >= 128: M128 and M64 index the
  // tile's 128-row blocks (M64 runs the first 64 rows of one holding at most
  // 64 rows), M128+64 only the first of each tile; TILE == 64: M64 blocks are
  // whole tiles. See the header for which launch runs a block.
  const int block_rows = (M_TILE == 64 && tile_rows >= 128) ? 128 : M_TILE;
  const int per_tile = M_EXTRA > 0 ? 1 : tile_rows / block_rows;
  const int tile = block / per_tile;
  const int b = block % per_tile;
  const int num_tiles = min(tiles[2 * max_ctas], max_ctas);
  if (tile >= num_tiles) return;
  const int row0 = tile * tile_rows + b * block_rows;
  int valid = min(tiles[max_ctas + tile] - row0, block_rows);
  if (valid <= 0) return;
  if (tile_rows >= 128) {
    if constexpr (M_EXTRA > 0) {
      const int rest = spill_rows(tiles, max_ctas, num_tiles, tile_rows, tile, b);
      if (rest == 0) return;
      valid = M_TILE + rest;  // rows [row0, row0 + valid), contiguous
    } else if constexpr (M_TILE == 128) {
      if (valid <= 64 || spill_rows(tiles, max_ctas, num_tiles, tile_rows, tile, b) > 0)
        return;
    } else {
      if (valid > 64) return;
      // Taken over by the block before it (the expert's last full one)?
      const bool taken =
          b > 0 ? spill_rows(tiles, max_ctas, num_tiles, tile_rows, tile, b - 1) > 0
                : tile > 0 &&
                      spill_rows(tiles, max_ctas, num_tiles, tile_rows, tile - 1, per_tile - 1) > 0;
      if (taken) return;
    }
  }
  const int expert = tiles[tile];

  __shared__ uint16_t smem_a[kRows * kKStride];
  __shared__ uint16_t smem_b[kNTile * kKStride];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp / W_N;
  const int wn = warp % W_N;
  const int lane16 = lane & 15;
  const int half_lane = lane >> 4;
  // Extra 16-row tile s of this warp starts at row M_TILE + (s * W_M + wm) * 16
  // and runs only while it holds rows (wave-uniform: scalar branches).
  const int wm_u = M_EXTRA > 0 ? __builtin_amdgcn_readfirstlane(wm) : wm;
  auto x_base = [&](int s) { return M_TILE + (s * W_M + wm_u) * 16; };

  // A: 8 x 16-byte chunks per row per K tile.
  constexpr int kAIters = (kRows * 8) / kThreads;
  const uint16_t* a_ptr[kAIters];
  int a_smem[kAIters];
  bool a_valid[kAIters];
#pragma unroll
  for (int it = 0; it < kAIters; ++it) {
    const int idx = it * kThreads + tid;
    const int r = idx / 8;
    const int c = (idx % 8) * 8;
    a_valid[it] = r < valid;
    const int row = row0 + (a_valid[it] ? r : 0);
    a_ptr[it] = act + (int64_t)(row_token ? row_token[row] : row) * k + c;
    a_smem[it] = r * kKStride + c;
  }
  // B: 4 x 16-column groups per weight row per K tile.
  constexpr int kBIters = (kNTile * 4) / kThreads;
  const int k_tiles = k / kKTile;
  const int64_t tile0 = ((int64_t)expert * n_tiles + n_blk) * k_tiles;
  const uint32_t* packed = static_cast<const uint32_t*>(weight_ptr);
  const uint32_t* scales = static_cast<const uint32_t*>(scale_ptr);
  const uint8_t* w8 = static_cast<const uint8_t*>(weight_ptr);
  const uint8_t* s8 = static_cast<const uint8_t*>(scale_ptr);
  const uint32_t* b_pack[kBIters];
  const uint32_t* b_scale[kBIters];
  const uint8_t* b_w8[kBIters];
  const uint8_t* b_s8[kBIters];
  int b_kk[kBIters];
  int b_smem[kBIters];
#pragma unroll
  for (int it = 0; it < kBIters; ++it) {
    const int idx = it * kThreads + tid;
    const int r = idx / 4;
    const int kk = idx % 4;
    if constexpr (FMT_MXFP8) {
      const int64_t wrow = (int64_t)expert * n + n_blk * kNTile + r;
      b_w8[it] = w8 + wrow * k + kk * 16;
      b_s8[it] = s8 + wrow * (k / 32) + kk / 2;
    } else {
      b_scale[it] = scales + tile0 * kNTile + r;
      b_pack[it] = packed + (tile0 * kNTile + r) * 8 + kk * 2;
    }
    b_kk[it] = kk;
    b_smem[it] = r * kKStride + kk * 16;
  }

  // Rows: [0, kBm) this warp's M_TILE rows, [kBm, kBm + kBx) its extra tiles.
  float8 acc[kBm + kBx][kBn];
#pragma unroll
  for (int im = 0; im < kBm + kBx; ++im)
#pragma unroll
    for (int in = 0; in < kBn; ++in) acc[im][in] = float8{0, 0, 0, 0, 0, 0, 0, 0};

  uint4 reg_a[kAIters];
  uint2 reg_p[kBIters];
  uint4 reg_w[kBIters];
  uint32_t reg_s[kBIters];
  auto prefetch = [&](int kt) {
#pragma unroll
    for (int it = 0; it < kAIters; ++it)
      reg_a[it] = a_valid[it]
                      ? *reinterpret_cast<const uint4*>(a_ptr[it] + kt * kKTile)
                      : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      if constexpr (FMT_MXFP8) {
        reg_w[it] = *reinterpret_cast<const uint4*>(b_w8[it] + kt * kKTile);
        reg_s[it] = b_s8[it][kt * 2];
      } else {
        reg_s[it] = b_scale[it][(int64_t)kt * kNTile];
        reg_p[it] = *reinterpret_cast<const uint2*>(b_pack[it] + (int64_t)kt * (kNTile * 8));
      }
    }
  };

  prefetch(0);
  for (int kt = 0; kt < k_tiles; ++kt) {
#pragma unroll
    for (int it = 0; it < kAIters; ++it)
      *reinterpret_cast<uint4*>(smem_a + a_smem[it]) = bf16x8_to_f16x8(reg_a[it]);
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      uint4 o0, o1;
      if constexpr (FMT_MXFP8) {
        unpack_mxfp8_16(reg_w[it], reg_s[it], o0, o1);
      } else {
        unpack_nvfp4_16(reg_p[it].x, reg_p[it].y, (reg_s[it] >> (b_kk[it] * 8)) & 0xFFu,
                        o0, o1);
      }
      uint4* sp = reinterpret_cast<uint4*>(smem_b + b_smem[it]);
      sp[0] = o0;
      sp[1] = o1;
    }
    strix::barrier();
    if (kt + 1 < k_tiles) prefetch(kt + 1);
#pragma unroll
    for (int kk = 0; kk < kKTile; kk += 16) {
      half16 a_frag[kBm];
#pragma unroll
      for (int im = 0; im < kBm; ++im) {
        const int row = wm * kWmRows + im * 16 + lane16;
        const uint4* ap = reinterpret_cast<const uint4*>(smem_a + row * kKStride + kk);
        uint4 pair[2] = {ap[0], ap[1]};
        __builtin_memcpy(&a_frag[im], pair, sizeof(half16));
      }
      if constexpr (kBx == 0) {
#pragma unroll
        for (int in = 0; in < kBn; ++in) {
          const int col = wn * kWnCols + in * 16 + lane16;
          const uint4* bp = reinterpret_cast<const uint4*>(smem_b + col * kKStride + kk);
          uint4 pair[2] = {bp[0], bp[1]};
          half16 b_frag;
          __builtin_memcpy(&b_frag, pair, sizeof(half16));
#pragma unroll
          for (int im = 0; im < kBm; ++im)
            acc[im][in] =
                __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag[im], b_frag, acc[im][in]);
        }
      } else {
        half16 b_frag[kBn];
#pragma unroll
        for (int in = 0; in < kBn; ++in) {
          const int col = wn * kWnCols + in * 16 + lane16;
          const uint4* bp = reinterpret_cast<const uint4*>(smem_b + col * kKStride + kk);
          uint4 pair[2] = {bp[0], bp[1]};
          __builtin_memcpy(&b_frag[in], pair, sizeof(half16));
#pragma unroll
          for (int im = 0; im < kBm; ++im)
            acc[im][in] =
                __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag[im], b_frag[in], acc[im][in]);
        }
        // Rows taken over: the same decoded B fragments, no second decode.
#pragma unroll
        for (int s = 0; s < kBx; ++s) {
          if (x_base(s) < valid) {
            const uint4* ap =
                reinterpret_cast<const uint4*>(smem_a + (x_base(s) + lane16) * kKStride + kk);
            uint4 pair[2] = {ap[0], ap[1]};
            half16 a_x;
            __builtin_memcpy(&a_x, pair, sizeof(half16));
#pragma unroll
            for (int in = 0; in < kBn; ++in)
              acc[kBm + s][in] =
                  __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_x, b_frag[in], acc[kBm + s][in]);
          }
        }
      }
    }
    strix::barrier();
  }

  // WMMA C layout: element i of a lane is row half_lane + 2 i, column lane16.
  const float outer = FMT_MXFP8 ? 1.f : amax[expert] / denominator[0];
  const bool gate_lane = (lane16 & 1) == 0;
  const float my_cap = gate_lane ? gate_cap : up_cap;
  const float my_inv_cap = my_cap > 0.f ? 1.f / my_cap : 0.f;
  const int col_base = n_blk * kNTile + wn * kWnCols;
#pragma unroll
  for (int im = 0; im < kBm + kBx; ++im) {
    const int m_base = im < kBm ? wm * kWmRows + im * 16 : x_base(im - kBm);
    if (im >= kBm && m_base >= valid) continue;  // extra tile without rows
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = m_base + half_lane + 2 * i;
      if constexpr (SWIGLU) {
        const float gamma = r < valid ? gammas[row0 + r] : 0.f;
#pragma unroll
        for (int in = 0; in < kBn; ++in) {
          // Even lane: gate column -> softcap(g) * sigmoid(g); odd lane: its
          // up column -> softcap(u). One softcap per lane, branch-free.
          const uint16_t v_bits = f32_to_bf16_rtne(acc[im][in][i] * outer);
          const float v = __uint_as_float((uint32_t)v_bits << 16);
          const float sig = gate_lane ? sigmoid_fast(v) : 1.f;
          const float part = softcap_fast(v, my_cap, my_inv_cap) * sig;
          // (gate, up) in lanes (2j, 2j + 1); output pairs in lanes (4j, 4j + 2).
          const float y = (part * xor_shuffle_f32(part, 1)) * gamma;
          const uint32_t h = f32_to_bf16_rtne(y);
          const uint32_t h_next = uint32_t(xor_shuffle_b32(int(h), 2));
          if ((lane16 & 3) == 0 && r < valid) {
            const int col = (col_base + in * 16 + lane16) >> 1;
            *reinterpret_cast<uint32_t*>(out + (int64_t)(row0 + r) * (n / 2) + col) =
                h | (h_next << 16);
          }
        }
      } else {
#pragma unroll
        for (int in = 0; in < kBn; ++in) {
          const uint16_t h0 = f32_to_bf16_rtne(acc[im][in][i] * outer);
          const uint32_t h1 = uint32_t(xor_shuffle_b32(int(h0), 1));
          if ((lane16 & 1) == 0 && r < valid) {
            const int col = col_base + in * 16 + lane16;
            *reinterpret_cast<uint32_t*>(out + (int64_t)(row0 + r) * n + col) =
                (uint32_t)h0 | (h1 << 16);
          }
        }
      }
    }
  }
}

}  // namespace

namespace {

template <bool FMT_MXFP8>
void launch_moe_wmma(torch::Tensor& out, const torch::Tensor& act, const void* weight,
                     const void* scales, const float* amax, const float* denominator,
                     const torch::Tensor& tiles, int64_t max_ctas, int64_t tile_rows,
                     int64_t n, int64_t k, const std::optional<torch::Tensor>& gammas,
                     double gate_cap, double up_cap,
                     const std::optional<torch::Tensor>& row_token) {
  TORCH_CHECK(act.scalar_type() == at::kBFloat16 && act.is_contiguous(), "act: contiguous bf16");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous(), "out: contiguous bf16");
  TORCH_CHECK(tiles.scalar_type() == at::kInt, "tiles: int32");
  TORCH_CHECK(n % kNTile == 0 && k % kKTile == 0, "N % 128 and K % 64 must be 0");
  const bool swiglu = gammas.has_value();
  TORCH_CHECK(act.size(1) == k && out.size(1) == (swiglu ? n / 2 : n), "shape mismatch");
  TORCH_CHECK(tile_rows == 64 || (tile_rows >= 128 && tile_rows % 128 == 0),
              "tile_rows: 64 or a multiple of 128");
  TORCH_CHECK(out.size(0) >= max_ctas * tile_rows, "out rows < max_ctas * tile_rows");
  if (row_token) {
    TORCH_CHECK(row_token->scalar_type() == at::kInt && row_token->is_contiguous() &&
                    row_token->numel() >= max_ctas * tile_rows,
                "row_token: contiguous int32 [rows]");
  } else {
    TORCH_CHECK(act.size(0) >= max_ctas * tile_rows, "act rows < max_ctas * tile_rows");
  }
  const int32_t* row_token_ptr = row_token ? row_token->data_ptr<int32_t>() : nullptr;
  if (swiglu) {
    TORCH_CHECK(gammas->scalar_type() == at::kFloat && gammas->is_contiguous() &&
                    gammas->numel() >= max_ctas * tile_rows,
                "gammas: contiguous fp32 [rows]");
  }
  const float* gamma_ptr = swiglu ? gammas->data_ptr<float>() : nullptr;
  auto stream = at::hip::getCurrentHIPStream();
  const int n_tiles = int(n / kNTile);
  auto args = [&](auto kernel, int blocks, int threads) {
    const int grid = ((blocks + 3) / 4) * 4 * n_tiles;
    hipLaunchKernelGGL(kernel, dim3(grid), dim3(threads), 0, stream,
                       reinterpret_cast<const uint16_t*>(act.data_ptr()), weight, scales,
                       amax, denominator, tiles.data_ptr<int32_t>(),
                       reinterpret_cast<uint16_t*>(out.data_ptr()), gamma_ptr,
                       float(gate_cap), float(up_cap), row_token_ptr, int(max_ctas),
                       int(tile_rows), int(n), int(k));
  };
  auto launch = [&](auto swiglu_tag) {
    constexpr bool kSwiglu = decltype(swiglu_tag)::value;
    if (tile_rows >= 128) {
      // M128 and M64 run the 128-row block grid in CIRU's order, as with no
      // M128+64 at all; M128+64 one block per tile (only a tile's first block
      // can take rows over). Each block runs in one of the three. M128+64 is
      // its own instance so the other full blocks keep M128's 36 KiB of LDS
      // and its registers (M128+64: 45 KiB, 4 more fp32 accumulator tiles per
      // warp).
      const int blocks = int(max_ctas * (tile_rows / 128));
      args(nvfp4_moe_wmma_kernel<128, 0, 2, 4, kSwiglu, FMT_MXFP8>, blocks, 256);
      args(nvfp4_moe_wmma_kernel<128, 64, 2, 4, kSwiglu, FMT_MXFP8>, int(max_ctas), 256);
      args(nvfp4_moe_wmma_kernel<64, 0, 1, 4, kSwiglu, FMT_MXFP8>, blocks, 128);
    } else {
      args(nvfp4_moe_wmma_kernel<64, 0, 1, 4, kSwiglu, FMT_MXFP8>, int(max_ctas), 128);
    }
  };
  if (swiglu) {
    launch(std::true_type{});
  } else {
    launch(std::false_type{});
  }
}

}  // namespace

void nvfp4_moe_wmma(torch::Tensor& out, const torch::Tensor& act,
                    const torch::Tensor& packed, const torch::Tensor& scales,
                    const torch::Tensor& amax, const torch::Tensor& denominator,
                    const torch::Tensor& tiles, int64_t max_ctas, int64_t tile_rows,
                    const std::optional<torch::Tensor>& gammas, double gate_cap,
                    double up_cap, const std::optional<torch::Tensor>& row_token) {
  TORCH_CHECK(packed.scalar_type() == at::kByte && packed.dim() == 3 && packed.is_contiguous(),
              "packed: contiguous uint8 [E, N, K/2] (pre-tiled)");
  TORCH_CHECK(scales.element_size() == 1 && scales.is_contiguous(), "scales: e4m3 [E, N, K/16]");
  TORCH_CHECK(amax.scalar_type() == at::kFloat && denominator.scalar_type() == at::kFloat,
              "amax / denominator: fp32");
  launch_moe_wmma<false>(out, act, packed.data_ptr(), scales.data_ptr(),
                         amax.data_ptr<float>(), denominator.data_ptr<float>(), tiles,
                         max_ctas, tile_rows, packed.size(1), packed.size(2) * 2, gammas,
                         gate_cap, up_cap, row_token);
}

void mxfp8_moe_wmma(torch::Tensor& out, const torch::Tensor& act,
                    const torch::Tensor& weight, const torch::Tensor& scales,
                    const torch::Tensor& tiles, int64_t max_ctas, int64_t tile_rows,
                    const std::optional<torch::Tensor>& gammas, double gate_cap,
                    double up_cap, const std::optional<torch::Tensor>& row_token) {
  TORCH_CHECK(weight.element_size() == 1 && weight.dim() == 3 && weight.is_contiguous(),
              "weight: contiguous e4m3 [E, N, K]");
  TORCH_CHECK(scales.element_size() == 1 && scales.is_contiguous() &&
                  scales.size(-1) * 32 == weight.size(2),
              "scales: e8m0 [E, N, K/32]");
  launch_moe_wmma<true>(out, act, weight.data_ptr(), scales.data_ptr(), nullptr, nullptr,
                        tiles, max_ctas, tile_rows, weight.size(1), weight.size(2), gammas,
                        gate_cap, up_cap, row_token);
}

}  // namespace strix
