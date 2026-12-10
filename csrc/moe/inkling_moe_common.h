// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 CIRU AI (unpack_nvfp4_16 / unpack_mxfp8_16, derived from
// nvfp4_moe_wmma.hip). Adapted for libstrix.
// Device helpers shared by the Inkling 2 Mini MoE kernels of P4 (track T1):
// inkling_moe_route.hip, inkling_moe_gemv.hip, inkling_moe_decode.hip and
// inkling_moe_gemm.hip. See .py2cpp/p4-t1-design.md for the design.
//
// Routing layout (the port's, `vllm.models.inkling2.amd.ops.moe.route`):
//   tiles     int32 [2 * max_ctas + 3]: the expert of each TILE-row tile, the
//             end row of each tile, then num_tiles, num_tiles * TILE and the
//             routed row count. An expert's tiles are consecutive and full
//             but the last, so its rows are contiguous.
//   src2dst   int32 [T * topk]: the layout row of each (token, slot), -1 when
//             the expert is not local or the token is padding.
//   gammas    fp32 [rows]: each layout row's routing weight.
//   rows      int32 [T * topk]: the routed layout rows, in expert order.
//   row_token int32 [rows]: each routed layout row's token (the kernels read
//             act[row_token[r]] instead of a copied row).
// The HIP routing places an expert's rows in token order (the port's unfused
// kernels: atomic order); every consumer finds a row through src2dst / rows
// and each row's arithmetic is independent of its place, so the MoE output
// does not depend on it.
#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "../strix_common.h"

namespace strix {
namespace inkling {

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x2_t __attribute__((ext_vector_type(2)));
typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));

// Inkling 2 Mini: E 128 routed experts, top 8, hidden 2304, intermediate
// 1152 (w13 N 2304 interleaved gate / up rows, K 2304; w2 N 2304, K 1152).
// The kernels check shapes at run time; these bound their static buffers.
constexpr int kMaxTopk = 8;
constexpr int kMaxLocal = 256;      // local experts (num_local <= 256)
constexpr int kSmallMaxTokens = 64;  // the one-launch routing / decode megakernel
constexpr int kRouterGroup = 1024;   // the port's ordered K groups of the router
constexpr int kRouterTile = 128;     // 8 K tiles of 128 per group

// Counter slots of the zeroed int32 workspace `ws` (kWsInts entries) the
// kernels take. Each slot is reset by the kernel that last uses it in a
// launch, so the workspace is zero again between launches (CUDA graphs
// replay the same buffer). Slots sit 32 ints (128 bytes) apart where several
// blocks hit them.
constexpr int kWsRouteSmall = 0;     // route_small: router partial items done
constexpr int kWsRouteLarge = 32;    // route_large: select blocks done
constexpr int kWsDecodeTicket = 64;  // decode megakernel: work tickets
constexpr int kWsDecodeExit = 96;    // decode megakernel: blocks out of work
constexpr int kWsDecodeFinished = 128;  // decode megakernel: items finished
constexpr int kWsDecodeRouted = 160;    // decode megakernel: routing done flag
constexpr int kWsDecodeRouters = 192;   // decode megakernel: router items done
constexpr int kWsCombine = 256;      // [kMaxNBlocks] w2 blocks done per column block
constexpr int kMaxNBlocks = 64;      // 128-column blocks of the output (N <= 8192)
constexpr int kWsDone13 = 384;       // [kMaxTiles] w13 column blocks done per tile
constexpr int kMaxTiles = 512;
constexpr int kWsInts = 1024;

// ---- numerics shared with the kernels these replace -------------------------

__device__ __forceinline__ uint16_t f32_to_bf16_rtne(float x) {
  uint32_t u = __float_as_uint(x);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint32_t h) {
  return __uint_as_float(h << 16);
}

// bf16 bits -> fp16 bits, round toward zero (v_cvt_pkrtz_f16_f32): exact in
// fp16's normal range, what nvfp4_moe_wmma's staging makes of a bf16 value.
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t u) {
  const float f0 = __uint_as_float(u << 16);
  const float f1 = __uint_as_float(u & 0xFFFF0000u);
  uint32_t pk;
  asm("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(pk) : "v"(f0), "v"(f1));
  return pk;
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 v) {
  return make_uint4(bf16x2_to_f16x2(v.x), bf16x2_to_f16x2(v.y), bf16x2_to_f16x2(v.z),
                    bf16x2_to_f16x2(v.w));
}

// 8 packed bytes (16 e2m1 codes) and their e4m3 scale -> 16 fp16, bit for bit
// nvfp4_moe_wmma.hip's unpack_nvfp4_16.
__device__ __forceinline__ void unpack_nvfp4_16(uint32_t p0, uint32_t p1, uint32_t scale_byte,
                                                uint4& o0, uint4& o1) {
  // Normal e4m3 (scale_byte >= 8): 2^-1 * e4m3 exact via shift; subnormals and
  // zero (0..7) equal scale_byte * 2^-10 (half of scale_byte * 2^-9, offsetting
  // the 2x in the e2m1 LUT).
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
      const uint32_t sel = 0x000C000Cu | ((packed & 7u) << 8) | ((packed & 0x70u) << 20);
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

// 16 e4m3 bytes and their e8m0 scale byte (105..134) -> 16 fp16, bit for bit
// nvfp4_moe_wmma.hip's unpack_mxfp8_16.
__device__ __forceinline__ void unpack_mxfp8_16(uint4 w, uint32_t scale_byte, uint4& o0,
                                                uint4& o1) {
  // Fast fp16 path for scale_byte in 105..134 (2^(scale_byte - 119) fits normal
  // fp16); out-of-range scales fall back to fp32 scaling to avoid unsigned
  // underflow / exponent overflow.
  const bool fast = scale_byte >= 105u && scale_byte <= 134u;
  const uint32_t mult = fast ? ((scale_byte - 104u) << 10) : 0u;
  const uint32_t mult_pk = mult | (mult << 16);
  const float fallback_scale =
      fast ? 0.f : (256.f * __uint_as_float(scale_byte == 255u ? 0x7FC00000u : (scale_byte << 23)));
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
        const float f0 =
            static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(bits & 0xFFFFu))) *
            fallback_scale;
        const float f1 =
            static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(bits >> 16))) *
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

// Two e4m3 bytes (byte 0 and 1 of `x`'s 16-bit halves after the spread) ->
// fp16 bits 2^-8 times their values, exact (subnormals included).
__device__ __forceinline__ uint32_t e4m3x2_f16_unscaled(uint32_t x) {
  return ((x & 0x007F007Fu) << 7) | ((x & 0x00800080u) << 8);
}

// The WMMA w13 epilogue's softcap and sigmoid (nvfp4_moe_wmma.hip).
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

// ---- cross-block hand-offs ----------------------------------------------------
//
// A block that hands results to another block: every thread fences its own
// stores at agent scope (L2), the block meets at a barrier, one thread
// counts. The receiving block: one thread sees the count (acquire), the block
// meets, every thread invalidates its vector caches (acquire fence) before
// reading. No block ever waits on a block that might not be running (see
// inkling_moe_decode.hip for the ticket order that guarantees it).

__device__ __forceinline__ void release_block() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  strix::barrier();
}

__device__ __forceinline__ void acquire_block() {
  strix::barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

__device__ __forceinline__ int atomic_add_agent(int* p, int v) {
  return __hip_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ int load_acquire_agent(const int* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void store_relaxed_agent(int* p, int v) {
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// One thread spins until *p >= v; the caller follows with acquire_block().
__device__ __forceinline__ void spin_until_at_least(const int* p, int v) {
  while (load_acquire_agent(p) < v) __builtin_amdgcn_s_sleep(2);
}

// ---- the expert plan, as the port computes it ---------------------------------

// vllm.models.inkling2.amd.ops.triton_bmm.expert_plan: max_ctas for `tokens`
// routed to `topk` of the experts, `num_local` of them local, on `tile`-row
// tiles.
__host__ __device__ constexpr int64_t plan_max_ctas(int64_t tokens, int64_t topk,
                                                    int64_t num_local, int64_t tile) {
  const int64_t rows = tokens * topk;
  const int64_t first = rows < num_local ? rows : num_local;
  return first + (rows - first) / tile;
}

}  // namespace inkling
}  // namespace strix
