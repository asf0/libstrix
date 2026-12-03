// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 CIRU AI. Adapted for libstrix.
//
// Raon-1-mini routed experts at prefill sizes: the MXFP8 grouped GEMM of
// nvfp4_moe_wmma.hip (FMT_MXFP8; CIRU's paired-M128 / M64-tail K64 kernel)
// as a Raon-only copy, so Inkling 2's compiled kernels stay as they are.
// Weights e4m3 [E, N, K] with e8m0 scales [E, N, K/32] (group 32), decoded to
// fp16 as they are staged into LDS: fp16 bits (b & 0x7F) << 7 | (b & 0x80) << 8
// are 2^-8 times the e4m3 value, and one v_pk_mul_f16 by 2^(s - 119) restores
// the scaled weight exactly while the scale byte s is in [105, 134] (the
// caller checks). Raon's shapes: w13 N 2176 (interleaved gate / up rows),
// K 2560; w2 N 2560, K 1088 (17 K tiles of 64).
//
// What differs from the Inkling kernel:
//  - 16-row tiles past an expert block's last row are skipped (the WMMAs, the
//    A fragment loads and the epilogue; wave-uniform branches). A 2k-token
//    chunk routes ~96 rows to an expert: an M128 block ran 128 rows of WMMA
//    for them, now 96;
//  - A rows past the last are not loaded or staged (their LDS rows keep stale
//    values: a GEMM row only reaches its own output row, which is not stored);
//  - A_F16: the activations are fp16 already (w2 reads the w13 epilogue's
//    output), staged without conversion;
//  - OUT_F16: the SiTU epilogue writes its bf16-rounded result as fp16
//    (round toward zero: exact in fp16's normal range, |y| <= 4 * 25 * gamma),
//    which is what the Inkling kernel's w2 staging makes of the bf16 output,
//    so w2 takes it as is and the result is bitwise the Inkling path's.
//  - the K loop is compiled once per count of live 16-row tiles of a wave
//    (RAON_MOE_SPECIALIZE; dispatched per wave before the loop), so it has
//    no per-tile branch: the round-6 loop checked each tile before its A
//    fragment loads and WMMAs, ~16 scalar instructions per WMMA, and the
//    compiler could not move LDS loads across those branches;
//  - the K loop keeps RAON_MOE_PF K tiles of A and RAON_MOE_PFB of weights in
//    flight in registers (one register set per tile, the loop unrolled by the
//    larger count), loaded through buffer descriptors (a fixed 32-bit VGPR
//    offset plus the tile's offset in an SGPR: no 64-bit addresses in
//    VGPRs), issued before the tile's WMMAs (RAON_MOE_EARLY_LOAD) and, with
//    RAON_MOE_BGROUP, the weight sets refilled together so each weight row's
//    RAON_MOE_PFB consecutive 64-byte pieces are requested at once; its
//    barriers wait for LDS only (strix::barrier), not for those loads;
//  - RAON_MOE_FRAG_PIPE (default 0, the compiler's fragment order): 1 / 2
//    load the next 16-wide K step's fragments while this step's WMMAs run,
//    held in order by scheduling barriers; measured slower (2: +0.8 % TTFT);
//  - the 16-row tiles of an M128 block alternate between the two warp rows,
//    so a partly filled block (96 rows: six tiles) gives both three;
//  - e4m3 -> fp16 in three ops per pair (byte permute to the high byte, a
//    packed arithmetic shift by 1, clear bit 14), the same bits as above.
// Each output element is the same WMMA chain over the same staged values, so
// the result stays bitwise the Inkling kernel's. Measured on Raon-1-mini
// (w13 + w2, fork routing excluded): 8403 / 23943 us at 2048 / 8192 tokens
// against 8555 / 24599 for the round-6 loop; TTFT -0.67 / -0.77 / -0.60 % at
// 2k / 8k / 32k.
//
// Rows come from the routing layout (tiles = [expert..., row_end..., count]),
// TILE 64 (M64 blocks) or a multiple of 128 cut into 128-row blocks that run
// in exactly one of the M128, M128+64 and M64 launches, as nvfp4_moe_wmma.hip
// describes. With `row_token`, A row r is act[row_token[r]].
#include <ATen/hip/HIPContext.h>
#include <hip/hip_fp16.h>
#include <torch/all.h>

#include <utility>

#include "../strix_common.h"

namespace strix {
namespace {

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

constexpr int kNTile = 128;
constexpr int kKTile = 64;
constexpr int kKStride = 72;  // 64 + 8 fp16 pad: conflict-free b128 LDS reads

// K tiles of A and weights loaded ahead (register sets); 1 = the Inkling
// kernel's single prefetch.
#ifndef RAON_MOE_PF
#define RAON_MOE_PF 2
#endif
// The same for the M128+64 launch (six 16-row tiles per warp: a second set
// does not fit in 256 VGPRs).
#ifndef RAON_MOE_PF_X
#define RAON_MOE_PF_X 1
#endif
// 1: an M128 block's 16-row tiles alternate between the warp rows.
#ifndef RAON_MOE_INTERLEAVE
#define RAON_MOE_INTERLEAVE 1
#endif
// 1: barriers wait for LDS only (0: __syncthreads, which also waits for the
// loads in flight).
#ifndef RAON_MOE_LDS_BARRIER
#define RAON_MOE_LDS_BARRIER 1
#endif
// 1: the three-op e4m3 decode; 0: the Inkling kernel's.
#ifndef RAON_MOE_FAST_DECODE
#define RAON_MOE_FAST_DECODE 1
#endif
// 1: A, weights and scales load through buffer descriptors (a 32-bit VGPR
// offset fixed for the block plus the K tile's offset in an SGPR); 0: global
// loads, whose 64-bit per-thread addresses the compiler keeps in VGPRs.
#ifndef RAON_MOE_BUFFER
#define RAON_MOE_BUFFER 1
#endif
// Fragments of the next 16-wide K step load while the WMMAs of this one run,
// held in order by scheduling barriers. 2: two B fragment sets and one A set
// (the WMMAs of a step in two halves by row tile: the next step's B and
// first-half A load during the second half, its second-half A after it);
// 1: two full fragment sets; 0 (default: 1 and 2 measured slower): the
// compiler's order (it reuses one A fragment register set and waits on each
// load).
#ifndef RAON_MOE_FRAG_PIPE
#define RAON_MOE_FRAG_PIPE 0
#endif
// 1: the next K tiles' loads are issued before this tile's WMMAs (a
// scheduling barrier keeps the compiler from sinking them past the WMMAs to
// reuse their registers); 0: the compiler's order.
#ifndef RAON_MOE_EARLY_LOAD
#define RAON_MOE_EARLY_LOAD 1
#endif
// The M64 launch (4 waves: twice the staging registers per thread): its
// fragment pipelining and register sets.
#ifndef RAON_MOE_FRAG_PIPE_S
#define RAON_MOE_FRAG_PIPE_S 0
#endif
#ifndef RAON_MOE_PF_S
#define RAON_MOE_PF_S RAON_MOE_PF
#endif
// Weight register sets (default: as many as A's).
#ifndef RAON_MOE_PFB
#define RAON_MOE_PFB RAON_MOE_PF
#endif
// 1: the RAON_MOE_PFB weight sets are refilled together, after the last of
// them is staged (rows read in RAON_MOE_PFB * 64-byte pieces); 0: each set
// right after it is staged.
#ifndef RAON_MOE_BGROUP
#define RAON_MOE_BGROUP 0
#endif
// 1: the K loop is compiled per count of live 16-row tiles of the wave (no
// per-tile branch inside it); 0: the round-6 loop with a check per tile.
#ifndef RAON_MOE_SPECIALIZE
#define RAON_MOE_SPECIALIZE 1
#endif
// 1: the K loop runs whole passes of RAON_MOE_PF tiles unguarded and the
// remaining tiles after it (see the loop); 0: one loop with the last pass
// guarded per tile. 0 measured faster in the served model (hot_ab, ktile
// experts: 2,048-token prefill -1.5 % vs -0.3 %, 8,192 -0.3 % vs +1.0 %).
#ifndef RAON_MOE_FULL_PASSES
#define RAON_MOE_FULL_PASSES 0
#endif
// 1: each scale byte comes in the aligned dword that holds it (a b32 load,
// the byte picked at staging); 0: a byte load.
#ifndef RAON_MOE_SCALE_WORD
#define RAON_MOE_SCALE_WORD 0
#endif
static_assert(RAON_MOE_PF >= 1 && RAON_MOE_PF <= 4 && RAON_MOE_PF_X >= 1 && RAON_MOE_PF_X <= 4 &&
                  RAON_MOE_PFB >= 1 && RAON_MOE_PFB <= 4,
              "RAON_MOE_PF, RAON_MOE_PF_X, RAON_MOE_PFB: 1..4");

// f(std::integral_constant<int, 0>) ... f(<N - 1>): a loop whose index is a
// constant expression in the body.
template <int N, typename F, int... I>
__device__ __forceinline__ void static_for_impl(F&& f, std::integer_sequence<int, I...>) {
  (f(std::integral_constant<int, I>{}), ...);
}
template <int N, typename F>
__device__ __forceinline__ void static_for(F&& f) {
  static_for_impl<N>(f, std::make_integer_sequence<int, N>{});
}

// f(std::integral_constant<int, v>) for the smallest v in [Lo, Hi] with
// v >= n (Hi when n > Hi).
template <int Lo, int Hi, typename F>
__device__ __forceinline__ void dispatch_count(int n, F&& f) {
  if constexpr (Lo >= Hi) {
    f(std::integral_constant<int, Hi>{});
  } else {
    if (n <= Lo)
      f(std::integral_constant<int, Lo>{});
    else
      dispatch_count<Lo + 1, Hi>(n, f);
  }
}

#if RAON_MOE_BUFFER
// A raw buffer over p (uniform): stride 0, every 32-bit offset in range, the
// gfx11 descriptor word 3 (32-bit untyped data).
__device__ __forceinline__ __amdgpu_buffer_rsrc_t raw_rsrc(const void* p) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), (short)0, -1, 0x31004000);
}
#endif

__device__ __forceinline__ void block_sync() {
#if RAON_MOE_LDS_BARRIER
  barrier();
#else
  __syncthreads();
#endif
}

__device__ __forceinline__ uint16_t f32_to_bf16_rtne(float x) {
  uint32_t u = __float_as_uint(x);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

// 8 bf16 -> 8 fp16 (round toward zero; exact in fp16 range).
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

// 16 e4m3 bytes and their e8m0 scale byte -> 16 fp16.
__device__ __forceinline__ void unpack_mxfp8_16(uint4 w, uint32_t scale_byte, uint4& o0,
                                                uint4& o1) {
  const uint32_t mult = (scale_byte - 104u) << 10;  // fp16 2^(s - 127 + 8)
  const uint32_t mult_pk = mult | (mult << 16);
  const uint32_t words[4] = {w.x, w.y, w.z, w.w};
  uint32_t dst[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#if RAON_MOE_FAST_DECODE
      // Bytes 2h, 2h + 1 to the high byte of each half (b << 8); an
      // arithmetic shift by 1 puts the magnitude at bits 7-13 and copies the
      // sign to bits 14 and 15; clearing bit 14 leaves
      // (b & 0x7F) << 7 | (b & 0x80) << 8.
      const uint32_t x = __builtin_amdgcn_perm(0u, words[i], h ? 0x030C020Cu : 0x010C000Cu);
      typedef short short2_t __attribute__((ext_vector_type(2)));
      const short2_t sh = __builtin_bit_cast(short2_t, x) >> short2_t{1, 1};
      const uint32_t bits = __builtin_bit_cast(uint32_t, sh) & 0xBF80BF80u;
#else
      const uint32_t lo = (words[i] & 0xFFu) | ((words[i] & 0xFF00u) << 8);
      const uint32_t hi = ((words[i] >> 16) & 0xFFu) | ((words[i] >> 8) & 0xFF0000u);
      const uint32_t x = h ? hi : lo;
      const uint32_t bits = ((x & 0x007F007Fu) << 7) | ((x & 0x00800080u) << 8);
#endif
      uint32_t scaled;
      asm("v_pk_mul_f16 %0, %1, %2" : "=v"(scaled) : "v"(bits), "v"(mult_pk));
      dst[i * 2 + h] = scaled;
    }
  }
  o0 = make_uint4(dst[0], dst[1], dst[2], dst[3]);
  o1 = make_uint4(dst[4], dst[5], dst[6], dst[7]);
}

// The SiTU softcap and sigmoid on the hardware exp2 / rcp, as
// nvfp4_moe_wmma.hip (the port's `_div_rn` division, absolute error ~1e-7 *
// cap under the bf16 rounding that follows).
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

// Rows block `b` of expert tile `tile` takes over from the block after it
// (TILE >= 128), as nvfp4_moe_wmma.hip's spill_rows.
__device__ __forceinline__ int spill_rows(const int32_t* __restrict__ tiles, int max_ctas,
                                          int num_tiles, int tile_rows, int tile, int b) {
  if (b != 0) return 0;
  if (tile > 0 && tiles[tile - 1] == tiles[tile]) return 0;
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

template <int M_TILE, int M_EXTRA, int W_M, int W_N, bool SWIGLU, bool A_F16, bool OUT_F16>
__global__ __launch_bounds__(32 * W_M * W_N, 2) void raon_moe_mxfp8_wmma_kernel(
    const uint16_t* __restrict__ act,      // bf16 or fp16 (A_F16) [rows, K]
    const uint8_t* __restrict__ w8,        // e4m3 [E, N, K]
    const uint8_t* __restrict__ s8,        // e8m0 [E, N, K/32]
    const int32_t* __restrict__ tiles, uint16_t* __restrict__ out,  // bf16 / fp16
    const float* __restrict__ gammas, float gate_cap, float up_cap,
    const int32_t* __restrict__ row_token, int max_ctas, int tile_rows, int n, int k,
    int ktile) {
  constexpr int kThreads = 32 * W_M * W_N;
  constexpr int kWmRows = M_TILE / W_M;
  constexpr int kWnCols = kNTile / W_N;
  constexpr int kBm = kWmRows / 16;
  constexpr int kBn = kWnCols / 16;
  constexpr int kRows = M_TILE + M_EXTRA;
  constexpr int kBx = M_EXTRA / (16 * W_M);
  static_assert(M_EXTRA == 0 || (M_TILE == 128 && M_EXTRA % (16 * W_M) == 0),
                "M_EXTRA: 0, or whole 16-row tiles per warp row on M128");
  static_assert((kRows * 8) % kThreads == 0, "A staging: whole chunks per thread");

  // Blocks grouped by 4 along M per column sweep (CIRU's order).
  const int n_tiles = n / kNTile;
  const int pid = blockIdx.x;
  const int block = (pid / (n_tiles * 4)) * 4 + (pid & 3);
  const int n_blk = (pid % (n_tiles * 4)) / 4;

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
      valid = M_TILE + rest;
    } else if constexpr (M_TILE == 128) {
      if (valid <= 64 || spill_rows(tiles, max_ctas, num_tiles, tile_rows, tile, b) > 0)
        return;
    } else {
      if (valid > 64) return;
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
  const int wm = __builtin_amdgcn_readfirstlane(warp / W_N);
  const int wn = warp % W_N;
  const int lane16 = lane & 15;
  const int half_lane = lane >> 4;
  auto x_base = [&](int s) { return M_TILE + (s * W_M + wm) * 16; };
  // First row of this warp's 16-row tile im of the M_TILE rows (wave-uniform).
  auto tile_row = [&](int im) {
    return RAON_MOE_INTERLEAVE ? (im * W_M + wm) * 16 : wm * kWmRows + im * 16;
  };
  auto live = [&](int im) { return tile_row(im) < valid; };

  // A: 8 x 16-byte chunks per row per K tile; rows past `valid` are skipped.
  constexpr int kAIters = (kRows * 8) / kThreads;
  // Per-thread offsets are 32-bit (the op checks act and one expert's weights
  // fit): a uniform base plus a VGPR offset per load.
  uint32_t a_off[kAIters];
  int a_smem[kAIters];
  bool a_valid[kAIters];
#pragma unroll
  for (int it = 0; it < kAIters; ++it) {
    const int idx = it * kThreads + tid;
    const int r = idx / 8;
    const int c = (idx % 8) * 8;
    a_valid[it] = r < valid;
    const int row = row0 + (a_valid[it] ? r : 0);
    // Bytes (< 2^32: the op checks act's size).
    a_off[it] = (uint32_t(row_token ? row_token[row] : row) * uint32_t(k) + c) * 2u;
    a_smem[it] = r * kKStride + c;
  }
  // B: 4 x 16-column groups per weight row per K tile.
  constexpr int kBIters = (kNTile * 4) / kThreads;
  const int k_tiles = k / kKTile;
  const uint8_t* w8_e = w8 + (int64_t)expert * n * k;
  const uint8_t* s8_e = s8 + (int64_t)expert * n * (k / 32);
#if RAON_MOE_BUFFER
  const __amdgpu_buffer_rsrc_t act_rs = raw_rsrc(act), w_rs = raw_rsrc(w8_e), s_rs = raw_rsrc(s8_e);
#endif
  // Weight bytes from one K tile to the next: 64 (rows) or a whole 128 x 64
  // tile (ktile, where the block's tile kt is 8 KiB at (n_blk * k_tiles + kt)
  // * 8 KiB and thread idx's 16 bytes are bytes 16 idx of it).
  const uint32_t kt_bytes = ktile ? uint32_t(kNTile * kKTile) : uint32_t(kKTile);
  uint32_t b_off[kBIters];
  uint32_t s_off[kBIters];
  int b_smem[kBIters];
#pragma unroll
  for (int it = 0; it < kBIters; ++it) {
    const int idx = it * kThreads + tid;
    const int r = idx / 4;
    const int kk = idx % 4;
    const uint32_t wrow = n_blk * kNTile + r;
    b_off[it] = ktile ? uint32_t(n_blk * k_tiles) * uint32_t(kNTile * kKTile) + idx * 16
                      : wrow * uint32_t(k) + kk * 16;
    s_off[it] = wrow * uint32_t(k / 32) + kk / 2;
    b_smem[it] = r * kKStride + kk * 16;
  }

  constexpr int kPa = M_EXTRA > 0 ? RAON_MOE_PF_X : M_TILE == 64 ? RAON_MOE_PF_S : RAON_MOE_PF;
  constexpr int kPb = M_EXTRA > 0 ? RAON_MOE_PF_X : M_TILE == 64 ? RAON_MOE_PF_S : RAON_MOE_PFB;
  constexpr int kFragPipe = M_TILE == 64 ? RAON_MOE_FRAG_PIPE_S : RAON_MOE_FRAG_PIPE;
  constexpr int kU = kPa > kPb ? kPa : kPb;  // K tiles per unrolled loop pass
  static_assert(kU % kPa == 0 && kU % kPb == 0, "RAON_MOE_PF and RAON_MOE_PFB: one divides the other");

  // The K loop and epilogue for a wave with NL live 16-row tiles of the
  // M_TILE rows and NX of the extra rows (both compile-time: no per-tile
  // branch inside the loop). Live tiles are a prefix in im (tile_row and
  // x_base increase with it); a specialization above the live count only
  // adds tiles of rows past `valid`, which read stale LDS rows and are not
  // stored.
  auto run = [&](auto nl_c, auto nx_c) __attribute__((always_inline)) {
    constexpr int NL = decltype(nl_c)::value;
    constexpr int NX = decltype(nx_c)::value;
    constexpr bool kDyn = !RAON_MOE_SPECIALIZE;  // the round-6 per-tile checks
    float8 acc[NL + NX][kBn];
#pragma unroll
    for (int im = 0; im < NL + NX; ++im)
#pragma unroll
      for (int in = 0; in < kBn; ++in) acc[im][in] = float8{0, 0, 0, 0, 0, 0, 0, 0};

    // One register set per K tile in flight: A in kPa sets, refilled right
    // after each is staged; weights in kPb sets, the same, or with
    // RAON_MOE_BGROUP all kPb at once after the last of them is staged (the
    // kPb consecutive 64-byte pieces of each weight row requested together).
    // Plain arrays indexed by compile-time sets, so they stay in registers.
    uint4 ra[kPa][kAIters];
    uint4 rw[kPb][kBIters];
    uint32_t rs[kPb][kBIters];
    auto load_a = [&](auto P, int kt) __attribute__((always_inline)) {
      // Rows past `valid` read the block's first row and are not staged.
#if RAON_MOE_BUFFER
#pragma unroll
      for (int it = 0; it < kAIters; ++it)
        ra[P][it] = __builtin_bit_cast(
            uint4, __builtin_amdgcn_raw_buffer_load_b128(act_rs, a_off[it], kt * kKTile * 2, 0));
#else
      const uint8_t* a_k = reinterpret_cast<const uint8_t*>(act) + kt * kKTile * 2;
#pragma unroll
      for (int it = 0; it < kAIters; ++it)
        ra[P][it] = *reinterpret_cast<const uint4*>(a_k + a_off[it]);
#endif
    };
    auto load_b = [&](auto Q, int kt) __attribute__((always_inline)) {
#if RAON_MOE_BUFFER
#pragma unroll
      for (int it = 0; it < kBIters; ++it) {
        rw[Q][it] = __builtin_bit_cast(
            uint4, __builtin_amdgcn_raw_buffer_load_b128(w_rs, b_off[it], kt * kt_bytes, 0));
#if RAON_MOE_SCALE_WORD
        // The aligned dword holding the scale byte (byte picked at staging).
        rs[Q][it] = __builtin_amdgcn_raw_buffer_load_b32(s_rs, (s_off[it] + kt * 2) & ~3u, 0, 0);
#else
        rs[Q][it] = __builtin_amdgcn_raw_buffer_load_b8(s_rs, s_off[it], kt * 2, 0);
#endif
      }
#else
      const uint8_t* w_k = w8_e + kt * kt_bytes;
#pragma unroll
      for (int it = 0; it < kBIters; ++it) {
        rw[Q][it] = *reinterpret_cast<const uint4*>(w_k + b_off[it]);
#if RAON_MOE_SCALE_WORD
        rs[Q][it] = *reinterpret_cast<const uint32_t*>(s8_e + ((s_off[it] + kt * 2) & ~3u));
#else
        rs[Q][it] = s8_e[s_off[it] + kt * 2];
#endif
      }
#endif
    };
    auto stage_lds = [&](auto P, auto Q, int kt) __attribute__((always_inline)) {
#pragma unroll
      for (int it = 0; it < kAIters; ++it)
        if (a_valid[it]) {
          uint4 av;
          if constexpr (A_F16) {
            // An empty asm keeps the value in registers: a plain copy becomes
            // a private-memory to LDS memcpy, which puts the set in scratch.
            av = ra[P][it];
            asm("" : "+v"(av.x), "+v"(av.y), "+v"(av.z), "+v"(av.w));
          } else {
            av = bf16x8_to_f16x8(ra[P][it]);
          }
          *reinterpret_cast<uint4*>(smem_a + a_smem[it]) = av;
        }
#pragma unroll
      for (int it = 0; it < kBIters; ++it) {
        uint4 o0, o1;
#if RAON_MOE_SCALE_WORD
        const uint32_t sb = (rs[Q][it] >> (((s_off[it] + kt * 2) & 3u) * 8)) & 0xFFu;
#else
        const uint32_t sb = rs[Q][it];
#endif
        unpack_mxfp8_16(rw[Q][it], sb, o0, o1);
        uint4* sp = reinterpret_cast<uint4*>(smem_b + b_smem[it]);
        sp[0] = o0;
        sp[1] = o1;
      }
    };
    // Fragments of one 16-wide K step: the NL + NX A tiles and kBn B tiles.
    auto load_frags = [&](int kk, half16 (&fa)[NL + NX], half16 (&fb)[kBn])
                          __attribute__((always_inline)) {
#pragma unroll
      for (int im = 0; im < NL + NX; ++im) {
        const int row = (im < NL ? tile_row(im) : x_base(im - NL)) + lane16;
        const uint4* ap = reinterpret_cast<const uint4*>(smem_a + row * kKStride + kk);
        uint4 pair[2] = {ap[0], ap[1]};
        __builtin_memcpy(&fa[im], pair, sizeof(half16));
      }
#pragma unroll
      for (int in = 0; in < kBn; ++in) {
        const int col = wn * kWnCols + in * 16 + lane16;
        const uint4* bp = reinterpret_cast<const uint4*>(smem_b + col * kKStride + kk);
        uint4 pair[2] = {bp[0], bp[1]};
        __builtin_memcpy(&fb[in], pair, sizeof(half16));
      }
    };
    auto mma_pipe = [&]() __attribute__((always_inline)) {
      half16 fa[2][NL + NX], fb[2][kBn];
      load_frags(0, fa[0], fb[0]);
      static_for<kKTile / 16>([&](auto KK) __attribute__((always_inline)) {
        constexpr int c = int(KK) & 1;
        if constexpr (int(KK) + 1 < kKTile / 16) load_frags((int(KK) + 1) * 16, fa[c ^ 1], fb[c ^ 1]);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int im = 0; im < NL + NX; ++im)
#pragma unroll
          for (int in = 0; in < kBn; ++in)
            acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[c][im], fb[c][in], acc[im][in]);
        __builtin_amdgcn_sched_barrier(0);
      });
    };
    auto load_a_frag = [&](int kk, int im, half16& fa) __attribute__((always_inline)) {
      const int row = (im < NL ? tile_row(im) : x_base(im - NL)) + lane16;
      const uint4* ap = reinterpret_cast<const uint4*>(smem_a + row * kKStride + kk);
      uint4 pair[2] = {ap[0], ap[1]};
      __builtin_memcpy(&fa, pair, sizeof(half16));
    };
    auto load_b_frags = [&](int kk, half16 (&fb)[kBn]) __attribute__((always_inline)) {
#pragma unroll
      for (int in = 0; in < kBn; ++in) {
        const int col = wn * kWnCols + in * 16 + lane16;
        const uint4* bp = reinterpret_cast<const uint4*>(smem_b + col * kKStride + kk);
        uint4 pair[2] = {bp[0], bp[1]};
        __builtin_memcpy(&fb[in], pair, sizeof(half16));
      }
    };
    auto mma_halves = [&]() __attribute__((always_inline)) {
      constexpr int kNt = NL + NX, kH1 = (kNt + 1) / 2;
      constexpr int kSteps = kKTile / 16;
      half16 fa[kNt], fb[2][kBn];
#pragma unroll
      for (int im = 0; im < kNt; ++im) load_a_frag(0, im, fa[im]);
      load_b_frags(0, fb[0]);
      static_for<kSteps>([&](auto KK) __attribute__((always_inline)) {
        constexpr int c = int(KK) & 1;
        constexpr bool more = int(KK) + 1 < kSteps;
        const int kn = (int(KK) + 1) * 16;
#pragma unroll
        for (int im = 0; im < kH1; ++im)
#pragma unroll
          for (int in = 0; in < kBn; ++in)
            acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[im], fb[c][in], acc[im][in]);
        if constexpr (more) {
          load_b_frags(kn, fb[c ^ 1]);
#pragma unroll
          for (int im = 0; im < kH1; ++im) load_a_frag(kn, im, fa[im]);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int im = kH1; im < kNt; ++im)
#pragma unroll
          for (int in = 0; in < kBn; ++in)
            acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[im], fb[c][in], acc[im][in]);
        if constexpr (more) {
#pragma unroll
          for (int im = kH1; im < kNt; ++im) load_a_frag(kn, im, fa[im]);
        }
        __builtin_amdgcn_sched_barrier(0);
      });
    };
    auto mma_tile = [&]() __attribute__((always_inline)) {
      if constexpr (kFragPipe == 2 && !kDyn) {
        mma_halves();
        return;
      }
      if constexpr (kFragPipe == 1 && !kDyn) {
        mma_pipe();
        return;
      }
#pragma unroll
      for (int kk = 0; kk < kKTile; kk += 16) {
        half16 a_frag[NL];
#pragma unroll
        for (int im = 0; im < NL; ++im) {
          if (!kDyn || live(im)) {
            const int row = tile_row(im) + lane16;
            const uint4* ap = reinterpret_cast<const uint4*>(smem_a + row * kKStride + kk);
            uint4 pair[2] = {ap[0], ap[1]};
            __builtin_memcpy(&a_frag[im], pair, sizeof(half16));
          }
        }
        half16 b_frag[kBn];
#pragma unroll
        for (int in = 0; in < kBn; ++in) {
          const int col = wn * kWnCols + in * 16 + lane16;
          const uint4* bp = reinterpret_cast<const uint4*>(smem_b + col * kKStride + kk);
          uint4 pair[2] = {bp[0], bp[1]};
          __builtin_memcpy(&b_frag[in], pair, sizeof(half16));
        }
#pragma unroll
        for (int im = 0; im < NL; ++im) {
          if (!kDyn || live(im)) {
#pragma unroll
            for (int in = 0; in < kBn; ++in)
              acc[im][in] =
                  __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag[im], b_frag[in], acc[im][in]);
          }
        }
#pragma unroll
        for (int s = 0; s < NX; ++s) {
          if (!kDyn || x_base(s) < valid) {
            const uint4* ap =
                reinterpret_cast<const uint4*>(smem_a + (x_base(s) + lane16) * kKStride + kk);
            uint4 pair[2] = {ap[0], ap[1]};
            half16 a_x;
            __builtin_memcpy(&a_x, pair, sizeof(half16));
#pragma unroll
            for (int in = 0; in < kBn; ++in)
              acc[NL + s][in] =
                  __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_x, b_frag[in], acc[NL + s][in]);
          }
        }
      }
    };

    // Loads are never skipped (a tile past the last reloads the last one), so
    // every wait finds the same loads in flight after the set it needs.
    auto step = [&](auto U, int kt) __attribute__((always_inline)) {
      constexpr int P = int(U) % kPa, Q = int(U) % kPb;
      stage_lds(std::integral_constant<int, P>{}, std::integral_constant<int, Q>{}, kt);
      block_sync();
      // The staged sets are free: refill them (weights first, so a wait for
      // the next A set does not also wait for them).
      if constexpr (RAON_MOE_BGROUP && kPb > 1) {
        if constexpr (Q == kPb - 1)
          static_for<kPb>([&](auto R) __attribute__((always_inline)) {
            load_b(R, min(kt + 1 + int(R), k_tiles - 1));
          });
      } else {
        load_b(std::integral_constant<int, Q>{}, min(kt + kPb, k_tiles - 1));
      }
      load_a(std::integral_constant<int, P>{}, min(kt + kPa, k_tiles - 1));
      if constexpr (RAON_MOE_EARLY_LOAD) __builtin_amdgcn_sched_barrier(0);
      mma_tile();
      block_sync();
    };
    static_for<kPb>([&](auto Q) __attribute__((always_inline)) { load_b(Q, min(int(Q), k_tiles - 1)); });
    static_for<kPa>([&](auto P) __attribute__((always_inline)) { load_a(P, min(int(P), k_tiles - 1)); });
#if RAON_MOE_FULL_PASSES
    // Whole passes of kU tiles with no guard, then the k_tiles % kU tiles
    // left (w2: 17 tiles) after the loop. With a guarded step inside the
    // loop, the compiler's wait counting merged the path that skips it into
    // the loop head: every staging then waited for all loads in flight
    // (vmcnt(0)), the next K tile's set included, so only one tile of loads
    // was ever ahead.
    const int k_full = k_tiles - k_tiles % kU;
    for (int kt0 = 0; kt0 < k_full; kt0 += kU)
      static_for<kU>([&](auto U) __attribute__((always_inline)) { step(U, kt0 + int(U)); });
    if (k_full < k_tiles)  // wave-uniform
      static_for<kU>([&](auto U) __attribute__((always_inline)) {
        if (int(U) == 0 || k_full + int(U) < k_tiles) step(U, k_full + int(U));
      });
#else
    // One loop over every K tile (the last pass guarded per tile: a separate
    // tail copy, scheduled on its own, set the register high-water mark).
    for (int kt0 = 0; kt0 < k_tiles; kt0 += kU)
      static_for<kU>([&](auto U) __attribute__((always_inline)) {
        if (int(U) == 0 || kt0 + int(U) < k_tiles) step(U, kt0 + int(U));  // wave-uniform
      });
#endif

    // WMMA C layout: element i of a lane is row half_lane + 2 i, column lane16.
    const bool gate_lane = (lane16 & 1) == 0;
    const float my_cap = gate_lane ? gate_cap : up_cap;
    const float my_inv_cap = my_cap > 0.f ? 1.f / my_cap : 0.f;
    const int col_base = n_blk * kNTile + wn * kWnCols;
#pragma unroll
    for (int im = 0; im < NL + NX; ++im) {
      const int m_base = im < NL ? tile_row(im) : x_base(im - NL);
      if (m_base >= valid) continue;  // a tile without rows
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = m_base + half_lane + 2 * i;
        if constexpr (SWIGLU) {
          const float gamma = r < valid ? gammas[row0 + r] : 0.f;
#pragma unroll
          for (int in = 0; in < kBn; ++in) {
            // Even lane: gate -> softcap(g) * sigmoid(g); odd lane: softcap(u).
            const uint16_t v_bits = f32_to_bf16_rtne(acc[im][in][i]);
            const float v = __uint_as_float((uint32_t)v_bits << 16);
            const float sig = gate_lane ? sigmoid_fast(v) : 1.f;
            const float part = softcap_fast(v, my_cap, my_inv_cap) * sig;
            const float y = (part * xor_shuffle_f32(part, 1)) * gamma;
            uint32_t h = f32_to_bf16_rtne(y);
            if constexpr (OUT_F16) {
              // Round toward zero, as the w2 staging of a bf16 input does.
              uint32_t pk;
              asm("v_cvt_pkrtz_f16_f32 %0, %1, %2"
                  : "=v"(pk)
                  : "v"(__uint_as_float(h << 16)), "v"(0.f));
              h = pk & 0xFFFFu;
            }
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
            const uint16_t h0 = f32_to_bf16_rtne(acc[im][in][i]);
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
  };

  // Live tiles of this wave (wave-uniform: wm is), then the specialization
  // with at least that many.
  int nl = 0, nx = 0;
#pragma unroll
  for (int im = 0; im < kBm; ++im) nl += tile_row(im) < valid;
#pragma unroll
  for (int s = 0; s < kBx; ++s) nx += x_base(s) < valid;
  if constexpr (!RAON_MOE_SPECIALIZE) {
    run(std::integral_constant<int, kBm>{}, std::integral_constant<int, kBx>{});
  } else if constexpr (M_EXTRA > 0) {
    // Every M_TILE row is live (valid > M_TILE).
    dispatch_count<0, kBx>(nx, [&](auto nx_c) __attribute__((always_inline)) {
      run(std::integral_constant<int, kBm>{}, nx_c);
    });
  } else {
    // M128 blocks run with more than 64 rows: at least 2 tiles per warp row.
    constexpr int kMinNl = M_TILE == 128 && W_M == 2 ? 2 : 1;
    dispatch_count<kMinNl, kBm>(nl, [&](auto nl_c) __attribute__((always_inline)) {
      run(nl_c, std::integral_constant<int, 0>{});
    });
  }
}

template <bool SWIGLU, bool A_F16, bool OUT_F16>
void launch(torch::Tensor& out, const torch::Tensor& act, const torch::Tensor& weight,
            const torch::Tensor& scales, const torch::Tensor& tiles, int64_t max_ctas,
            int64_t tile_rows, const float* gamma_ptr, double gate_cap, double up_cap,
            const int32_t* row_token_ptr, int n, int k, bool ktile) {
  const int n_tiles = n / kNTile;
  auto stream = at::hip::getCurrentHIPStream();
  auto run = [&](auto kernel, int blocks, int threads) {
    const int grid = ((blocks + 3) / 4) * 4 * n_tiles;
    hipLaunchKernelGGL(kernel, dim3(grid), dim3(threads), 0, stream,
                       reinterpret_cast<const uint16_t*>(act.data_ptr()),
                       reinterpret_cast<const uint8_t*>(weight.data_ptr()),
                       reinterpret_cast<const uint8_t*>(scales.data_ptr()),
                       tiles.data_ptr<int32_t>(), reinterpret_cast<uint16_t*>(out.data_ptr()),
                       gamma_ptr, float(gate_cap), float(up_cap), row_token_ptr,
                       int(max_ctas), int(tile_rows), n, k, int(ktile));
  };
  if (tile_rows >= 128) {
    const int blocks = int(max_ctas * (tile_rows / 128));
    run(raon_moe_mxfp8_wmma_kernel<128, 0, 2, 4, SWIGLU, A_F16, OUT_F16>, blocks, 256);
    run(raon_moe_mxfp8_wmma_kernel<128, 64, 2, 4, SWIGLU, A_F16, OUT_F16>, int(max_ctas), 256);
    run(raon_moe_mxfp8_wmma_kernel<64, 0, 1, 4, SWIGLU, A_F16, OUT_F16>, blocks, 128);
  } else {
    run(raon_moe_mxfp8_wmma_kernel<64, 0, 1, 4, SWIGLU, A_F16, OUT_F16>, int(max_ctas), 128);
  }
}

}  // namespace

// out: bf16 [rows, N] (w2) or [rows, N / 2] (gammas given: w13 with the SiTU
// epilogue; fp16 when out is fp16); act: bf16 (w13: always) or fp16 (w2)
// [rows or tokens, K]
// (contiguous; with row_token, layout row r reads act[row_token[r]]); weight:
// e4m3 [E, N, K] (as uint8 or float8_e4m3fn), or K-tile-major as the 5-D view
// [E, N / 128, K / 64, 128, 64] (strix_vllm/raon1_moe_layout.py: each 128-row
// x 64-byte tile contiguous; the same staged values, the same result bits);
// scales: e8m0 uint8 [E, N, K/32]
// with every byte in [105, 134]; tiles: the routing layout, int32
// [3 * max_ctas + ...]; tile_rows 64 or a multiple of 128. N % 128 == 0,
// K % 64 == 0.
void raon_moe_mxfp8_wmma(torch::Tensor& out, const torch::Tensor& act,
                         const torch::Tensor& weight, const torch::Tensor& scales,
                         const torch::Tensor& tiles, int64_t max_ctas, int64_t tile_rows,
                         const std::optional<torch::Tensor>& gammas, double gate_cap,
                         double up_cap, const std::optional<torch::Tensor>& row_token) {
  const bool ktile = weight.dim() == 5;
  TORCH_CHECK(weight.element_size() == 1 && (weight.dim() == 3 || ktile) &&
                  weight.is_contiguous() &&
                  (!ktile || (weight.size(3) == kNTile && weight.size(4) == kKTile)),
              "weight: contiguous e4m3 [E, N, K] or [E, N / 128, K / 64, 128, 64]");
  const int64_t n = ktile ? weight.size(1) * kNTile : weight.size(1);
  const int64_t k = ktile ? weight.size(2) * kKTile : weight.size(2);
  TORCH_CHECK(scales.element_size() == 1 && scales.is_contiguous() && scales.dim() == 3 &&
                  scales.size(0) == weight.size(0) && scales.size(1) == n &&
                  scales.size(2) * 32 == k,
              "scales: e8m0 [E, N, K/32]");
  const bool a_f16 = act.scalar_type() == at::kHalf;
  TORCH_CHECK((a_f16 || act.scalar_type() == at::kBFloat16) && act.is_contiguous() &&
                  act.dim() == 2 && act.size(1) == k,
              "act: contiguous bf16 or fp16 [rows, K]");
  const bool out_f16 = out.scalar_type() == at::kHalf;
  TORCH_CHECK((out_f16 || out.scalar_type() == at::kBFloat16) && out.is_contiguous(),
              "out: contiguous bf16 or fp16");
  TORCH_CHECK(tiles.scalar_type() == at::kInt && tiles.is_contiguous(), "tiles: int32");
  TORCH_CHECK(n % kNTile == 0 && k % kKTile == 0, "N % 128 and K % 64 must be 0");
  // 32-bit per-thread offsets: into act (elements; bytes < 2^32 for the
  // global loads' unsigned offset) and into one expert's weights.
  TORCH_CHECK(act.numel() * 2 < (int64_t(1) << 32) && n * k < (int64_t(1) << 31),
              "act or one expert's weights too large for 32-bit offsets");
  const bool swiglu = gammas.has_value();
  TORCH_CHECK(!out_f16 || swiglu, "fp16 out only with the SiTU epilogue");
  TORCH_CHECK(out.dim() == 2 && out.size(1) == (swiglu ? n / 2 : n), "out shape mismatch");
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
  if (swiglu)
    TORCH_CHECK(gammas->scalar_type() == at::kFloat && gammas->is_contiguous() &&
                    gammas->numel() >= max_ctas * tile_rows,
                "gammas: contiguous fp32 [rows]");
  if (max_ctas <= 0) return;
  const float* gp = swiglu ? gammas->data_ptr<float>() : nullptr;
  const int32_t* rt = row_token ? row_token->data_ptr<int32_t>() : nullptr;
#define STRIX_RAON_MOE(S, A, O) \
  launch<S, A, O>(out, act, weight, scales, tiles, max_ctas, tile_rows, gp, gate_cap, up_cap, rt, \
                  int(n), int(k), ktile)
  if (swiglu) {
    // w13 reads the bf16 token rows (or a bf16 routed copy).
    TORCH_CHECK(!a_f16, "the SiTU epilogue takes bf16 activations");
    if (out_f16) STRIX_RAON_MOE(true, false, true);
    else STRIX_RAON_MOE(true, false, false);
  } else {
    if (a_f16) STRIX_RAON_MOE(false, true, false);
    else STRIX_RAON_MOE(false, false, false);
  }
#undef STRIX_RAON_MOE
}

}  // namespace strix
