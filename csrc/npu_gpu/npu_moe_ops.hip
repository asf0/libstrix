// SPDX-License-Identifier: GPL-3.0-only
// GPU producer & consumer ops for grouped-MoE XDNA2 NPU execution:
//   - npu_moe_bucket: pure-GPU bucketing of topk_ids [T, top_k] into per-expert
//     counts, exclusive prefix-sum offsets, and packed slot_ids for experts in
//     [0, e_npu) (entries >= e_npu or < 0 are skipped). Zero CPU syncs,
//     CUDA-graph safe.
//   - npu_moe_pack_a_ptr: gathers bf16 token rows via slot_ids / top_k,
//     quantizes per-row INT8 with the exact scale/rounding/NaN/zero rules of
//     chain_pack_a.hip, and packs directly into the NPU A arena at each active
//     expert's a_off_bytes in exact gemm::pack_a layout.
//   - npu_moe_epilogue_act_ptr: reads int16 C16 from c_ptr + c_off_bytes,
//     dequants gate & up with exact chain_epilogue.hip fp32 math, applies gated
//     SiLU (act_kind=0) or GeLU-tanh (act_kind=1) in fp32, rounds to bf16 via
//     f32_to_bf16_bits, and scatters into cache2[slot_ids[slot_start + r], j].
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>

#include "../npu/program.h"
#include "../strix_common.h"

namespace strix {
namespace {

// ---- npu_moe_bucket ---------------------------------------------------------

constexpr int kMaxENpu = 512;
constexpr int kBucketThreads = 256;
constexpr int kScanThreads = 512;

template <typename IdT>
__global__ __launch_bounds__(kBucketThreads) void moe_bucket_count_kernel(
    const IdT* __restrict__ topk_ids, int64_t total_slots, int e_npu,
    int32_t* __restrict__ counts) {
  __shared__ int32_t s_hist[kMaxENpu];
  const int tid = threadIdx.x;
  for (int i = tid; i < e_npu; i += kBucketThreads) s_hist[i] = 0;
  barrier();

  const int64_t stride = int64_t(gridDim.x) * kBucketThreads;
  for (int64_t idx = int64_t(blockIdx.x) * kBucketThreads + tid; idx < total_slots;
       idx += stride) {
    const IdT e = topk_ids[idx];
    if (e >= 0 && e < static_cast<IdT>(e_npu)) {
      atomicAdd(&s_hist[static_cast<int>(e)], 1);
    }
  }
  barrier();

  for (int i = tid; i < e_npu; i += kBucketThreads) {
    const int32_t c = s_hist[i];
    if (c != 0) atomicAdd(&counts[i], c);
  }
}

__global__ __launch_bounds__(kScanThreads) void moe_bucket_scan_kernel(
    const int32_t* __restrict__ counts, int e_npu, int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors) {
  __shared__ int32_t s[2][kScanThreads];
  const int t = threadIdx.x;
  int cur = 0;
  s[0][t] = (t < e_npu) ? counts[t] : 0;
  barrier();
#pragma unroll
  for (int step = 1; step < kScanThreads; step <<= 1) {
    int32_t v = s[cur][t];
    if (t >= step) v += s[cur][t - step];
    s[1 - cur][t] = v;
    cur = 1 - cur;
    barrier();
  }
  if (t < e_npu) {
    const int32_t off = (t == 0) ? 0 : s[cur][t - 1];
    offsets[t] = off;
    cursors[t] = off;
  }
}

template <typename IdT>
__global__ __launch_bounds__(kBucketThreads) void moe_bucket_scatter_kernel(
    const IdT* __restrict__ topk_ids, int64_t total_slots, int e_npu,
    int32_t* __restrict__ cursors, int32_t* __restrict__ slot_ids) {
  const int64_t idx = int64_t(blockIdx.x) * kBucketThreads + threadIdx.x;
  if (idx >= total_slots) return;
  const IdT e = topk_ids[idx];
  if (e >= 0 && e < static_cast<IdT>(e_npu)) {
    const int32_t pos = atomicAdd(&cursors[static_cast<int>(e)], 1);
    slot_ids[pos] = static_cast<int32_t>(idx);
  }
}

// ---- npu_moe_pack_a_ptr -----------------------------------------------------

constexpr int kGroupRows = 16;          // rows of one row group (two bands of 8)
constexpr int kSlots = 12;              // row-group slots per step
constexpr int kStreamStepBytes = 3072;  // bytes of one step in one of the 4 streams
constexpr int kPackThreads = 512;
constexpr int kMaxKc = 64;              // K <= 4096 (8 waves x up to 8 chunks per wave)
static_assert(kGroupRows == static_cast<int>(npu::kChainRows));
static_assert(4 * kStreamStepBytes == static_cast<int>(npu::kChainAStepBytes));

// Exact helpers from chain_pack_a.hip.
__device__ __forceinline__ uint32_t absmax_bf16x8(uint4 v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t m = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t a = w[i] & 0x7fff7fffu;
    m = max(m, max(a & 0xffffu, a >> 16));
  }
  return m;
}

__device__ __forceinline__ float row_scale(uint32_t amax_bits) {
  if (amax_bits >= 0x7f80u) return __uint_as_float(0x7fc00000u);  // NaN / Inf in the row
  if (amax_bits == 0) return 0.f;
  return __fdiv_rn(__uint_as_float(amax_bits << 16), 127.f);
}

__device__ __forceinline__ uint2 codes8(uint4 v, float scale, float inv,
                                        bool quant, bool fast) {
  if (!quant) return make_uint2(0u, 0u);
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t out[2] = {0u, 0u};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t bits = (i & 1) ? (w[i / 2] & 0xffff0000u) : (w[i / 2] << 16);
    const float x = __uint_as_float(bits);
    float q;
    if (fast) {
      const float q0 = x * inv;
      const float rem = __builtin_fmaf(-q0, scale, x);
      q = rintf(__builtin_fmaf(rem, inv, q0));
    } else {
      q = rintf(__fdiv_rn(x, scale));
    }
    q = fminf(fmaxf(q, -127.f), 127.f);
    const uint32_t byte = static_cast<uint32_t>(static_cast<int>(q)) & 0xffu;
    out[i / 4] |= byte << (8 * (i % 4));
  }
  return make_uint2(out[0], out[1]);
}

template <bool kVecIn>
__device__ __forceinline__ uint4 load8(const uint16_t* p) {
  if constexpr (kVecIn) {
    return *reinterpret_cast<const uint4*>(p);
  } else {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = uint32_t(p[2 * i]) | (uint32_t(p[2 * i + 1]) << 16);
    return make_uint4(w[0], w[1], w[2], w[3]);
  }
}

template <bool kVecIn, int kKc>
__global__ __launch_bounds__(kPackThreads) void moe_pack_a_kernel(
    const uint16_t* __restrict__ x, int64_t ldx,
    const int32_t* __restrict__ slot_ids, int top_k,
    const int64_t* __restrict__ expert_meta,
    const int32_t* __restrict__ group_map,
    uint8_t* __restrict__ arena, float* __restrict__ a_scales) {
  static_assert(kKc > 0 && kKc <= kMaxKc);
  constexpr int kMaxPerThread = (kKc + 7) / 8;
  __shared__ uint32_t s_amax[kGroupRows];
  __shared__ int32_t s_tok[kGroupRows];

  const int t = threadIdx.x;
  const int g = blockIdx.x;
  const int active_idx = group_map[g * 2];
  const int e = group_map[g * 2 + 1];

  const int64_t* meta = expert_meta + int64_t(active_idx) * 4;
  const int64_t slot_start = meta[0];
  const int64_t count = meta[1];
  const int64_t a_off_bytes = meta[2];
  const uint32_t steps = static_cast<uint32_t>(meta[3]);

  if (t < kGroupRows) {
    s_amax[t] = 0u;
    const int64_t r = int64_t(e) * kGroupRows + t;
    s_tok[t] = (r < count) ? (slot_ids[slot_start + r] / top_k) : 0;
  }
  barrier();

  // Thread -> (h, kb, ch, band, chunk base); chunks are cb + 8*q (wave-uniform).
  const int h = t & 1, kb = (t >> 1) & 7, ch = (t >> 4) & 1, band = (t >> 5) & 1, cb = t >> 6;
  const int lr = band * 8 + h * 4 + ch * 2;
  const int64_t r0 = int64_t(e) * kGroupRows + lr;
  const bool live0 = r0 < count;
  const bool live1 = (r0 + 1) < count;

  uint4 v0[kMaxPerThread], v1[kMaxPerThread];
  const uint16_t* x0 = x + int64_t(s_tok[lr]) * ldx + kb * 8;
  const uint16_t* x1 = x + int64_t(s_tok[lr + 1]) * ldx + kb * 8;
  uint32_t m0 = 0, m1 = 0;
#pragma unroll
  for (int q = 0; q < kMaxPerThread; ++q) {
    const int c = cb + 8 * q;
    if constexpr (kKc % 8 != 0) {
      if (c >= kKc) break;
    }
    const int k0 = c * 64;
    v0[q] = live0 ? load8<kVecIn>(x0 + k0) : make_uint4(0u, 0u, 0u, 0u);
    v1[q] = live1 ? load8<kVecIn>(x1 + k0) : make_uint4(0u, 0u, 0u, 0u);
    m0 = max(m0, absmax_bf16x8(v0[q]));
    m1 = max(m1, absmax_bf16x8(v1[q]));
  }

#pragma unroll
  for (int s = 2; s <= 8; s <<= 1) {
    m0 = max(m0, uint32_t(xor_shuffle_b32(int(m0), s)));
    m1 = max(m1, uint32_t(xor_shuffle_b32(int(m1), s)));
  }
  if (kb == 0) {
    atomicMax(&s_amax[lr], m0);
    atomicMax(&s_amax[lr + 1], m1);
  }
  barrier();

  const float s0 = row_scale(s_amax[lr]), s1 = row_scale(s_amax[lr + 1]);
  if (t < kGroupRows) {
    const int64_t r = int64_t(e) * kGroupRows + t;
    if (r < count) a_scales[slot_start + r] = row_scale(s_amax[t]);
  }
  const bool q0 = s0 > 0.f, q1 = s1 > 0.f;
  const float inv0 = q0 ? __fdiv_rn(1.0f, s0) : 0.f;
  const float inv1 = q1 ? __fdiv_rn(1.0f, s1) : 0.f;
  const bool fast0 = q0 && isfinite(inv0);
  const bool fast1 = q1 && isfinite(inv1);

  const int j = e % kSlots, gen = e / kSlots;
  const int o = 2 * ((j * kKc) / 24);
  uint8_t* const base = arena + a_off_bytes +
                        size_t(2 * band + ch) * steps * kStreamStepBytes +
                        size_t(j * 16 + kb * 2 + h) * 16;
#pragma unroll
  for (int q = 0; q < kMaxPerThread; ++q) {
    const int c = cb + 8 * q;
    if constexpr (kKc % 8 != 0) {
      if (c >= kKc) break;
    }
    const uint32_t n = uint32_t(gen) * uint32_t(kKc) + o + (c - o + kKc) % kKc;
    const uint2 a = codes8(v0[q], s0, inv0, q0, fast0),
                b = codes8(v1[q], s1, inv1, q1, fast1);
    *reinterpret_cast<uint4*>(base + size_t(n) * kStreamStepBytes) =
        make_uint4(a.x, a.y, b.x, b.y);
  }
}

template <bool kVecIn>
__global__ __launch_bounds__(kPackThreads) void moe_pack_a_generic_kernel(
    const uint16_t* __restrict__ x, int64_t ldx,
    const int32_t* __restrict__ slot_ids, int top_k,
    const int64_t* __restrict__ expert_meta,
    const int32_t* __restrict__ group_map, int kc,
    uint8_t* __restrict__ arena, float* __restrict__ a_scales) {
  constexpr int kMaxPerThread = kMaxKc / 8;
  __shared__ uint32_t s_amax[kGroupRows];
  __shared__ int32_t s_tok[kGroupRows];

  const int t = threadIdx.x;
  const int g = blockIdx.x;
  const int active_idx = group_map[g * 2];
  const int e = group_map[g * 2 + 1];

  const int64_t* meta = expert_meta + int64_t(active_idx) * 4;
  const int64_t slot_start = meta[0];
  const int64_t count = meta[1];
  const int64_t a_off_bytes = meta[2];
  const uint32_t steps = static_cast<uint32_t>(meta[3]);

  if (t < kGroupRows) {
    s_amax[t] = 0u;
    const int64_t r = int64_t(e) * kGroupRows + t;
    s_tok[t] = (r < count) ? (slot_ids[slot_start + r] / top_k) : 0;
  }
  barrier();

  const int h = t & 1, kb = (t >> 1) & 7, ch = (t >> 4) & 1, band = (t >> 5) & 1, cb = t >> 6;
  const int lr = band * 8 + h * 4 + ch * 2;
  const int64_t r0 = int64_t(e) * kGroupRows + lr;
  const bool live0 = r0 < count;
  const bool live1 = (r0 + 1) < count;

  uint4 v0[kMaxPerThread], v1[kMaxPerThread];
  const uint16_t* x0 = x + int64_t(s_tok[lr]) * ldx + kb * 8;
  const uint16_t* x1 = x + int64_t(s_tok[lr + 1]) * ldx + kb * 8;
  uint32_t m0 = 0, m1 = 0;
  for (int q = 0; q < kMaxPerThread; ++q) {
    const int c = cb + 8 * q;
    if (c >= kc) break;
    const int k0 = c * 64;
    v0[q] = live0 ? load8<kVecIn>(x0 + k0) : make_uint4(0u, 0u, 0u, 0u);
    v1[q] = live1 ? load8<kVecIn>(x1 + k0) : make_uint4(0u, 0u, 0u, 0u);
    m0 = max(m0, absmax_bf16x8(v0[q]));
    m1 = max(m1, absmax_bf16x8(v1[q]));
  }

#pragma unroll
  for (int s = 2; s <= 8; s <<= 1) {
    m0 = max(m0, uint32_t(xor_shuffle_b32(int(m0), s)));
    m1 = max(m1, uint32_t(xor_shuffle_b32(int(m1), s)));
  }
  if (kb == 0) {
    atomicMax(&s_amax[lr], m0);
    atomicMax(&s_amax[lr + 1], m1);
  }
  barrier();

  const float s0 = row_scale(s_amax[lr]), s1 = row_scale(s_amax[lr + 1]);
  if (t < kGroupRows) {
    const int64_t r = int64_t(e) * kGroupRows + t;
    if (r < count) a_scales[slot_start + r] = row_scale(s_amax[t]);
  }
  const bool q0 = s0 > 0.f, q1 = s1 > 0.f;
  const float inv0 = q0 ? __fdiv_rn(1.0f, s0) : 0.f;
  const float inv1 = q1 ? __fdiv_rn(1.0f, s1) : 0.f;
  const bool fast0 = q0 && isfinite(inv0);
  const bool fast1 = q1 && isfinite(inv1);

  const int j = e % kSlots, gen = e / kSlots;
  const int o = 2 * ((j * kc) / 24);
  uint8_t* const base = arena + a_off_bytes +
                        size_t(2 * band + ch) * steps * kStreamStepBytes +
                        size_t(j * 16 + kb * 2 + h) * 16;
  for (int q = 0; q < kMaxPerThread; ++q) {
    const int c = cb + 8 * q;
    if (c >= kc) break;
    const uint32_t n = uint32_t(gen) * uint32_t(kc) + o + (c - o + kc) % kc;
    const uint2 a = codes8(v0[q], s0, inv0, q0, fast0),
                b = codes8(v1[q], s1, inv1, q1, fast1);
    *reinterpret_cast<uint4*>(base + size_t(n) * kStreamStepBytes) =
        make_uint4(a.x, a.y, b.x, b.y);
  }
}

template <bool kVecIn>
void dispatch_moe_pack_a(dim3 grid, hipStream_t stream, const uint16_t* xp, int64_t ldx,
                         const int32_t* slot_ids, int top_k, const int64_t* expert_meta,
                         const int32_t* group_map, int kc, uint8_t* arena, float* a_scales) {
  if (kc == 32)
    moe_pack_a_kernel<kVecIn, 32><<<grid, kPackThreads, 0, stream>>>(
        xp, ldx, slot_ids, top_k, expert_meta, group_map, arena, a_scales);
  else if (kc == 40)
    moe_pack_a_kernel<kVecIn, 40><<<grid, kPackThreads, 0, stream>>>(
        xp, ldx, slot_ids, top_k, expert_meta, group_map, arena, a_scales);
  else if (kc == 44)
    moe_pack_a_kernel<kVecIn, 44><<<grid, kPackThreads, 0, stream>>>(
        xp, ldx, slot_ids, top_k, expert_meta, group_map, arena, a_scales);
  else if (kc == 48)
    moe_pack_a_kernel<kVecIn, 48><<<grid, kPackThreads, 0, stream>>>(
        xp, ldx, slot_ids, top_k, expert_meta, group_map, arena, a_scales);
  else
    moe_pack_a_generic_kernel<kVecIn><<<grid, kPackThreads, 0, stream>>>(
        xp, ldx, slot_ids, top_k, expert_meta, group_map, kc, arena, a_scales);
}

// ---- npu_moe_epilogue_act_ptr -----------------------------------------------

constexpr int kEpiThreads = 256;

// Exact helpers from chain_epilogue_fused.hip / chain_epilogue.hip.
__device__ __forceinline__ uint32_t f32_to_bf16_bits(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ((u >> 16) | 0x40u) & 0xffffu;
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float epilogue_f32(int c16, float up, float a, float b) {
  float v = static_cast<float>(c16) * up;  // exact
  v = v * a;
  v = v * b;
  asm volatile("" : "+v"(v));
  return v;
}

template <int kActKind>
__device__ __forceinline__ float apply_gated_act(float gate, float up) {
  if constexpr (kActKind == 0) {
    return (gate / (1.0f + expf(-gate))) * up;
  } else {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (gate + kCoeff * gate * gate * gate);
    return (0.5f * gate * (1.0f + tanhf(inner))) * up;
  }
}

template <int kActKind, bool kFastVec>
__global__ __launch_bounds__(kEpiThreads) void moe_epilogue_act_kernel(
    const uint8_t* __restrict__ c_base, int64_t pitch, float up_scale,
    const float* __restrict__ a_scales, const float* __restrict__ b_scales,
    const int32_t* __restrict__ slot_ids, const int64_t* __restrict__ expert_meta,
    int num_active, uint16_t* __restrict__ cache2, int64_t ldo, uint32_t inter,
    uint32_t groups_per_row, uint32_t total_groups) {
  const uint32_t idx = blockIdx.x * kEpiThreads + threadIdx.x;
  if (idx >= total_groups) return;

  const uint32_t row_global = idx / groups_per_row;
  const uint32_t col0 = (idx - row_global * groups_per_row) * 4u;

  // Binary search on expert_meta[:, 4] (row_prefix): largest a with row_prefix[a] <= row_global.
  int lo = 0;
  int hi = num_active;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (expert_meta[int64_t(mid) * 5 + 4] <= int64_t(row_global)) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const int64_t* meta = expert_meta + int64_t(lo) * 5;
  const int64_t expert_id = meta[0];
  const int64_t slot_start = meta[1];
  const int64_t c_off_bytes = meta[3];
  const int64_t row_prefix = meta[4];
  const int64_t local_row = int64_t(row_global) - row_prefix;

  const float a = a_scales[slot_start + local_row];
  const int32_t dst_slot = slot_ids[slot_start + local_row];

  const int16_t* c_row =
      reinterpret_cast<const int16_t*>(c_base + c_off_bytes) + local_row * pitch;
  const float* b_row = b_scales + expert_id * pitch;
  uint16_t* out_row = cache2 + int64_t(dst_slot) * ldo;

  if constexpr (kFastVec) {
    const int16_t* cg_p = c_row + col0;
    const int16_t* cu_p = c_row + inter + col0;
    int cg[4], cu[4];
    if ((c_off_bytes & 7) == 0) {
      const uint2 wg = *reinterpret_cast<const uint2*>(cg_p);
      const uint2 wu = *reinterpret_cast<const uint2*>(cu_p);
      cg[0] = int(int16_t(wg.x & 0xffffu));
      cg[1] = int(int16_t(wg.x >> 16));
      cg[2] = int(int16_t(wg.y & 0xffffu));
      cg[3] = int(int16_t(wg.y >> 16));
      cu[0] = int(int16_t(wu.x & 0xffffu));
      cu[1] = int(int16_t(wu.x >> 16));
      cu[2] = int(int16_t(wu.y & 0xffffu));
      cu[3] = int(int16_t(wu.y >> 16));
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        cg[i] = cg_p[i];
        cu[i] = cu_p[i];
      }
    }
    const float4 bg = *reinterpret_cast<const float4*>(b_row + col0);
    const float4 bu = *reinterpret_cast<const float4*>(b_row + inter + col0);
    const float bg_a[4] = {bg.x, bg.y, bg.z, bg.w};
    const float bu_a[4] = {bu.x, bu.y, bu.z, bu.w};
    uint32_t out_bits[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float g_val = epilogue_f32(cg[i], up_scale, a, bg_a[i]);
      const float u_val = epilogue_f32(cu[i], up_scale, a, bu_a[i]);
      out_bits[i] = f32_to_bf16_bits(apply_gated_act<kActKind>(g_val, u_val));
    }
    const uint32_t p0 = out_bits[0] | (out_bits[1] << 16);
    const uint32_t p1 = out_bits[2] | (out_bits[3] << 16);
    *reinterpret_cast<uint2*>(out_row + col0) = make_uint2(p0, p1);
  } else {
    const uint32_t cnt = min(4u, inter - col0);
    for (uint32_t i = 0; i < cnt; ++i) {
      const uint32_t j = col0 + i;
      const float g_val = epilogue_f32(c_row[j], up_scale, a, b_row[j]);
      const float u_val = epilogue_f32(c_row[inter + j], up_scale, a, b_row[inter + j]);
      out_row[j] = uint16_t(f32_to_bf16_bits(apply_gated_act<kActKind>(g_val, u_val)));
    }
  }
}

template <int kActKind>
void dispatch_moe_epilogue_act(bool fast_vec, dim3 grid, hipStream_t stream,
                               const uint8_t* c_base, int64_t pitch, float up_scale,
                               const float* a_scales, const float* b_scales,
                               const int32_t* slot_ids, const int64_t* expert_meta,
                               int num_active, uint16_t* cache2, int64_t ldo, uint32_t inter,
                               uint32_t groups_per_row, uint32_t total_groups) {
  if (fast_vec) {
    moe_epilogue_act_kernel<kActKind, true><<<grid, kEpiThreads, 0, stream>>>(
        c_base, pitch, up_scale, a_scales, b_scales, slot_ids, expert_meta, num_active, cache2,
        ldo, inter, groups_per_row, total_groups);
  } else {
    moe_epilogue_act_kernel<kActKind, false><<<grid, kEpiThreads, 0, stream>>>(
        c_base, pitch, up_scale, a_scales, b_scales, slot_ids, expert_meta, num_active, cache2,
        ldo, inter, groups_per_row, total_groups);
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> npu_moe_bucket(
    const torch::Tensor& topk_ids, int64_t e_npu) {
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dim() == 2 && topk_ids.is_contiguous() &&
                  (topk_ids.scalar_type() == at::kInt || topk_ids.scalar_type() == at::kLong),
              "npu_moe_bucket: topk_ids must be a contiguous CUDA int32 or int64 2-D tensor");
  TORCH_CHECK(e_npu >= 1 && e_npu <= kMaxENpu,
              "npu_moe_bucket: e_npu must be in 1..", kMaxENpu, ", got ", e_npu);
  const int64_t total_slots = topk_ids.numel();
  TORCH_CHECK(total_slots <= std::numeric_limits<int32_t>::max(),
              "npu_moe_bucket: total slots ", total_slots, " exceeds int32");

  const c10::DeviceGuard device_guard(topk_ids.device());
  const auto opts = topk_ids.options().dtype(at::kInt);
  if (total_slots == 0) {
    return {torch::zeros({e_npu}, opts), torch::zeros({e_npu}, opts), torch::empty({0}, opts)};
  }

  torch::Tensor counts = torch::zeros({e_npu}, opts);
  torch::Tensor offsets = torch::empty({e_npu}, opts);
  torch::Tensor cursors = torch::empty({e_npu}, opts);
  torch::Tensor slot_ids = torch::empty({total_slots}, opts);

  const hipStream_t stream = at::hip::getCurrentHIPStream();
  const int en = static_cast<int>(e_npu);
  const unsigned count_blocks = static_cast<unsigned>(
      std::min<int64_t>((total_slots + kBucketThreads - 1) / kBucketThreads, 128));
  const unsigned scatter_blocks =
      static_cast<unsigned>((total_slots + kBucketThreads - 1) / kBucketThreads);

  if (topk_ids.scalar_type() == at::kInt) {
    const auto* ids = topk_ids.data_ptr<int32_t>();
    moe_bucket_count_kernel<int32_t><<<dim3(count_blocks), kBucketThreads, 0, stream>>>(
        ids, total_slots, en, counts.data_ptr<int32_t>());
    moe_bucket_scan_kernel<<<dim3(1), kScanThreads, 0, stream>>>(
        counts.data_ptr<int32_t>(), en, offsets.data_ptr<int32_t>(),
        cursors.data_ptr<int32_t>());
    moe_bucket_scatter_kernel<int32_t><<<dim3(scatter_blocks), kBucketThreads, 0, stream>>>(
        ids, total_slots, en, cursors.data_ptr<int32_t>(), slot_ids.data_ptr<int32_t>());
  } else {
    const auto* ids = topk_ids.data_ptr<int64_t>();
    moe_bucket_count_kernel<int64_t><<<dim3(count_blocks), kBucketThreads, 0, stream>>>(
        ids, total_slots, en, counts.data_ptr<int32_t>());
    moe_bucket_scan_kernel<<<dim3(1), kScanThreads, 0, stream>>>(
        counts.data_ptr<int32_t>(), en, offsets.data_ptr<int32_t>(),
        cursors.data_ptr<int32_t>());
    moe_bucket_scatter_kernel<int64_t><<<dim3(scatter_blocks), kBucketThreads, 0, stream>>>(
        ids, total_slots, en, cursors.data_ptr<int32_t>(), slot_ids.data_ptr<int32_t>());
  }
  return {counts, offsets, slot_ids};
}

torch::Tensor npu_moe_pack_a_ptr(const torch::Tensor& x, const torch::Tensor& slot_ids,
                                 int64_t top_k, const torch::Tensor& expert_meta,
                                 const torch::Tensor& group_map, int64_t arena_ptr,
                                 int64_t arena_len, torch::Tensor& a_scales) {
  const int64_t k = x.dim() == 2 ? x.size(1) : 0;
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  k >= 64 && k <= kMaxKc * 64 && k % 64 == 0 && x.stride(1) == 1,
              "npu_moe_pack_a_ptr: x must be a CUDA bf16 [T, K] tensor (K a multiple of 64 in "
              "64..4096) with unit column stride");
  TORCH_CHECK(slot_ids.is_cuda() && slot_ids.scalar_type() == at::kInt && slot_ids.dim() == 1 &&
                  slot_ids.is_contiguous(),
              "npu_moe_pack_a_ptr: slot_ids must be a contiguous CUDA int32 1-D tensor");
  TORCH_CHECK(top_k >= 1 && top_k <= std::numeric_limits<int>::max(),
              "npu_moe_pack_a_ptr: top_k must be positive, got ", top_k);
  TORCH_CHECK(expert_meta.is_cuda() && expert_meta.scalar_type() == at::kLong &&
                  expert_meta.dim() == 2 && expert_meta.size(1) == 4 &&
                  expert_meta.is_contiguous(),
              "npu_moe_pack_a_ptr: expert_meta must be a contiguous CUDA int64 [num_active, 4]");
  TORCH_CHECK(group_map.is_cuda() && group_map.scalar_type() == at::kInt &&
                  group_map.dim() == 2 && group_map.size(1) == 2 && group_map.is_contiguous(),
              "npu_moe_pack_a_ptr: group_map must be a contiguous CUDA int32 [total_groups, 2]");
  TORCH_CHECK(a_scales.is_cuda() && a_scales.scalar_type() == at::kFloat &&
                  a_scales.is_contiguous(),
              "npu_moe_pack_a_ptr: a_scales must be a contiguous CUDA float32 tensor");
  TORCH_CHECK(arena_len >= 0, "npu_moe_pack_a_ptr: arena_len must be >= 0");

  const int64_t total_groups = group_map.size(0);
  if (total_groups == 0) return a_scales;

  TORCH_CHECK(expert_meta.size(0) > 0,
              "npu_moe_pack_a_ptr: expert_meta cannot be empty when total_groups > 0");
  auto* arena = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(arena_ptr));
  TORCH_CHECK(arena != nullptr && reinterpret_cast<uintptr_t>(arena) % 16 == 0,
              "npu_moe_pack_a_ptr: arena_ptr must be non-null and 16-byte aligned");

  const c10::DeviceGuard device_guard(x.device());
  const int kc = static_cast<int>(k / 64);
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const bool vec =
      reinterpret_cast<uintptr_t>(xp) % 16 == 0 && (x.size(0) <= 1 || x.stride(0) % 8 == 0);
  const dim3 grid(static_cast<unsigned>(total_groups));
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  if (vec) {
    dispatch_moe_pack_a<true>(grid, stream, xp, x.stride(0), slot_ids.data_ptr<int32_t>(),
                              static_cast<int>(top_k), expert_meta.data_ptr<int64_t>(),
                              group_map.data_ptr<int32_t>(), kc, arena,
                              a_scales.data_ptr<float>());
  } else {
    dispatch_moe_pack_a<false>(grid, stream, xp, x.stride(0), slot_ids.data_ptr<int32_t>(),
                               static_cast<int>(top_k), expert_meta.data_ptr<int64_t>(),
                               group_map.data_ptr<int32_t>(), kc, arena,
                               a_scales.data_ptr<float>());
  }
  return a_scales;
}

torch::Tensor npu_moe_epilogue_act_ptr(int64_t c_ptr, int64_t c_len, int64_t pitch,
                                       int64_t shift, const torch::Tensor& a_scales,
                                       const torch::Tensor& b_scales,
                                       const torch::Tensor& slot_ids,
                                       const torch::Tensor& expert_meta, int64_t total_rows,
                                       torch::Tensor& cache2, int64_t act_kind) {
  TORCH_CHECK(shift >= 0 && shift <= 31,
              "npu_moe_epilogue_act_ptr: shift ", shift, " outside 0..31");
  TORCH_CHECK(act_kind == 0 || act_kind == 1,
              "npu_moe_epilogue_act_ptr: act_kind must be 0 (silu) or 1 (gelu_tanh), got ",
              act_kind);
  TORCH_CHECK(pitch > 0 && total_rows >= 0 && c_len >= 0,
              "npu_moe_epilogue_act_ptr: invalid pitch/total_rows/c_len");
  TORCH_CHECK(a_scales.is_cuda() && a_scales.scalar_type() == at::kFloat &&
                  a_scales.is_contiguous(),
              "npu_moe_epilogue_act_ptr: a_scales must be a contiguous CUDA float32 tensor");
  TORCH_CHECK(b_scales.is_cuda() && b_scales.scalar_type() == at::kFloat &&
                  b_scales.dim() == 2 && b_scales.is_contiguous() && b_scales.size(1) == pitch,
              "npu_moe_epilogue_act_ptr: b_scales must be a contiguous CUDA float32 [E_npu, pitch]");
  TORCH_CHECK(slot_ids.is_cuda() && slot_ids.scalar_type() == at::kInt && slot_ids.dim() == 1 &&
                  slot_ids.is_contiguous(),
              "npu_moe_epilogue_act_ptr: slot_ids must be a contiguous CUDA int32 1-D tensor");
  TORCH_CHECK(expert_meta.is_cuda() && expert_meta.scalar_type() == at::kLong &&
                  expert_meta.dim() == 2 && expert_meta.size(1) == 5 &&
                  expert_meta.is_contiguous(),
              "npu_moe_epilogue_act_ptr: expert_meta must be a contiguous CUDA int64 "
              "[num_active, 5]");
  TORCH_CHECK(cache2.is_cuda() && cache2.scalar_type() == at::kBFloat16 && cache2.dim() == 2 &&
                  cache2.stride(1) == 1,
              "npu_moe_epilogue_act_ptr: cache2 must be a CUDA bf16 [slots, inter] tensor with "
              "unit column stride");
  const int64_t inter = cache2.size(1);
  TORCH_CHECK(2 * inter <= pitch,
              "npu_moe_epilogue_act_ptr: 2 * inter (", 2 * inter, ") exceeds pitch (", pitch, ")");

  if (total_rows == 0 || inter == 0) return cache2;

  TORCH_CHECK(expert_meta.size(0) > 0 && expert_meta.size(0) <= std::numeric_limits<int>::max(),
              "npu_moe_epilogue_act_ptr: expert_meta must be non-empty when total_rows > 0");
  const auto* c_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(c_ptr));
  TORCH_CHECK(c_base != nullptr && reinterpret_cast<uintptr_t>(c_base) % 2 == 0,
              "npu_moe_epilogue_act_ptr: c_ptr must be non-null and 2-byte aligned");

  const int64_t gpr = (inter + 3) / 4;
  const int64_t total_groups = total_rows * gpr;
  TORCH_CHECK(total_groups < (int64_t{1} << 31),
              "npu_moe_epilogue_act_ptr: total_rows x inter too large");

  const c10::DeviceGuard device_guard(cache2.device());
  const int64_t ldo = cache2.stride(0);
  auto* out_p = reinterpret_cast<uint16_t*>(cache2.data_ptr());
  const bool fast_vec = (inter % 4 == 0) && (pitch % 4 == 0) &&
                        (reinterpret_cast<uintptr_t>(c_base) % 8 == 0) &&
                        (reinterpret_cast<uintptr_t>(b_scales.data_ptr()) % 16 == 0) &&
                        (reinterpret_cast<uintptr_t>(out_p) % 8 == 0) &&
                        (cache2.size(0) <= 1 || ldo % 4 == 0);

  const dim3 grid(static_cast<unsigned>((total_groups + kEpiThreads - 1) / kEpiThreads));
  const float up_scale = std::ldexp(1.0f, static_cast<int>(shift));  // 2^shift, exact
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  const int num_active = static_cast<int>(expert_meta.size(0));

  if (act_kind == 0) {
    dispatch_moe_epilogue_act<0>(
        fast_vec, grid, stream, c_base, pitch, up_scale, a_scales.data_ptr<float>(),
        b_scales.data_ptr<float>(), slot_ids.data_ptr<int32_t>(), expert_meta.data_ptr<int64_t>(),
        num_active, out_p, ldo, static_cast<uint32_t>(inter), static_cast<uint32_t>(gpr),
        static_cast<uint32_t>(total_groups));
  } else {
    dispatch_moe_epilogue_act<1>(
        fast_vec, grid, stream, c_base, pitch, up_scale, a_scales.data_ptr<float>(),
        b_scales.data_ptr<float>(), slot_ids.data_ptr<int32_t>(), expert_meta.data_ptr<int64_t>(),
        num_active, out_p, ldo, static_cast<uint32_t>(inter), static_cast<uint32_t>(gpr),
        static_cast<uint32_t>(total_groups));
  }
  return cache2;
}

}  // namespace strix
