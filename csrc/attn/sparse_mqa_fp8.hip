// SPDX-License-Identifier: GPL-3.0-only
// Mistral 5 / NemoChonk sparse MQA attention on the flat fp8_ds_mla KV cache:
// each query row attends over its own top-k selected cache rows (up to ~2k),
// all query heads over the single MQA KV head, head_dim 256.
//
// Native fp16 WMMA (wmma_f16) path: OCP e4m3 is an exact subset of IEEE fp16
// up to a 2^-8 exponent shift (fp8_pair_half_bits, subnormals included), so K
// and V widen directly from e4m3 to fp16 with zero fp32/bf16 conversion.
// Q converts bf16 -> fp16 once at block entry; V's per-128 scale folds 2^8
// into P * (s_vs * 256) so P stays in normal fp16 range and cancels the 2^-8
// of V's decode directly.
//
// When heads > 16 (NemoChonk's 32 heads), a 4-wave (128-thread) block shares
// indices, K/V global loads, e4m3 -> fp16 decode, and LDS staging across two
// 16-head groups (32 heads per block, halving KV memory & decode work). When
// heads <= 16, the 2-wave (64-thread) block runs the same fp16 WMMA path.
#include <ATen/hip/HIPContext.h>
#include <hip/hip_fp16.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kHead = 256;      // head_dim (K and V)
constexpr int kHalf = 128;      // d per wave (also the fp32 scale groups)
constexpr int kRowBytes = 528;  // [K 256 | V 256 | 4 fp32 scales]
constexpr int kBN = 16;         // keys per WMMA step
constexpr int kThreads = 64;    // 2 waves: heads <= 16
constexpr int kThreads32 = 128; // 4 waves: 32-head shared-KV block
constexpr int kPV = 24;         // s_vt row pitch (keys; +8 cuts bank conflicts)
constexpr int kPK = kHead + 8;  // s_k row pitch (264 fp16, 16-B aligned)
constexpr float kLogE2 = 0.6931471805599453f;

typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

// Two e4m3 bytes in the low 16 bits of q -> two exact fp16 values equal to
// value * 2^-8 (subnormals included).
__device__ __forceinline__ uint32_t fp8_pair_half_bits(uint32_t q) {
  return ((q & 0x7Fu) << 7) | ((q & 0x80u) << 8) | ((q & 0x7F00u) << 15) |
         ((q & 0x8000u) << 16);
}

// Sixteen e4m3 bytes (a uint4) -> 16 exact fp16 values (as u32x8).
__device__ __forceinline__ u32x8 e4m3x16_f16_words(const uint4& raw) {
  return u32x8{
      fp8_pair_half_bits(raw.x),       fp8_pair_half_bits(raw.x >> 16),
      fp8_pair_half_bits(raw.y),       fp8_pair_half_bits(raw.y >> 16),
      fp8_pair_half_bits(raw.z),       fp8_pair_half_bits(raw.z >> 16),
      fp8_pair_half_bits(raw.w),       fp8_pair_half_bits(raw.w >> 16),
  };
}

__device__ __forceinline__ bf16x16 e4m3x16_f16(const uint4& raw) {
  return __builtin_bit_cast(bf16x16, e4m3x16_f16_words(raw));
}

// Load 16 contiguous bf16 Q elements and convert once to fp16 fragment.
__device__ __forceinline__ bf16x16 load_q_bf16_as_f16(const uint16_t* row) {
  const uint4* p = reinterpret_cast<const uint4*>(row);
  const uint4 lo = p[0], hi = p[1];
  const uint32_t b[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  u32x8 f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const __half2 h = __floats2half2_rn(bf16_lo(b[i]), bf16_hi(b[i]));
    f[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  return __builtin_bit_cast(bf16x16, f);
}

__device__ __forceinline__ bf16x16 load_frag_v2(const uint16_t* base, int64_t ld,
                                                int lane) {
  const uint4* p = reinterpret_cast<const uint4*>(base + (lane % 16) * ld);
  const uint4 lo = p[0], hi = p[1];
  const u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  return __builtin_bit_cast(bf16x16, v);
}

struct kv_key {
  int r;
  uint32_t mask;
};

__device__ __forceinline__ kv_key gather_key(const int32_t* irow, int k0,
                                            int keys, int num_rows, int lo) {
  kv_key s;
  const int r = lo < keys ? irow[k0 + lo] : -1;
  const bool valid = r >= 0 && r < num_rows;
  s.mask = __ballot(valid);
  s.r = valid ? r : -1;
  return s;
}

// 4-wave (128-thread) shared-KV block for 32 heads (NemoChonk heads=32).
// Wave (hg, half) owns head group hg in {0, 1} (16 heads each) and d-half
// half in {0, 1} (128 d each). All 128 threads cooperatively load & decode
// K and V (2 uint4s each) once per 16-key step.
template <int PV>
__global__ __launch_bounds__(kThreads32) void sparse_mqa_fp8_h32_kernel(
    uint16_t* __restrict__ out, float* __restrict__ max_logits,
    float* __restrict__ lse, const uint16_t* __restrict__ q,
    const uint8_t* __restrict__ kv, const int32_t* __restrict__ indices,
    const int32_t* __restrict__ topk_length, int num_rows, int heads, int topk,
    int64_t sq_t, int64_t sq_h, int64_t kv_stride, int64_t si_t, int64_t so_t,
    int64_t so_h, int num_splits, float scale_log2, float* __restrict__ ws_o,
    float* __restrict__ ws_ml) {
  __shared__ __attribute__((aligned(16))) uint16_t s_vt[kHead * PV];
  __shared__ __attribute__((aligned(16))) uint16_t s_k[kBN * kPK];
  __shared__ __attribute__((aligned(16))) float s_ks[2][kBN], s_vs[2][kBN];
  __shared__ __attribute__((aligned(16))) float s_x[2][2][kWave][8];

  const int split = blockIdx.x, group = blockIdx.y;
  const int64_t token = blockIdx.z;
  const int tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;
  const int hg = wave >> 1, half = wave & 1;
  const int lo = lane % 16, hi = lane / 16;
  const int h = group * 32 + hg * 16 + lo;
  const bool head_mask = h < heads;
  const int h_safe = head_mask ? h : heads - 1;

  const int32_t* irow = indices + token * si_t;
  const int32_t* counts = topk_length ? topk_length + token : nullptr;
  const int chunk = ((topk + num_splits * kBN - 1) / (num_splits * kBN)) * kBN;
  const int k_lo = split * chunk;
  const int eff = counts ? min(topk, counts[0]) : topk;
  const int k_hi = min(k_lo + chunk, eff);

  bf16x16 qf[kHalf / 16];
  {
    const uint16_t* qrow = q + token * sq_t + h_safe * sq_h + half * kHalf;
#pragma unroll
    for (int kk = 0; kk < kHalf / 16; ++kk)
      qf[kk] = load_q_bf16_as_f16(qrow + kk * 16);
  }
  f32x8 o_acc[kHalf / 16];
#pragma unroll
  for (int i = 0; i < kHalf / 16; ++i) o_acc[i] = f32x8{};
  float m_run = -INFINITY, l_run = 0.f;

  // Cooperative KV partition: tid = sub * 16 + lo (sub in 0..7 -> 32 d/thread).
  const int d_base = (tid / kBN) * 32;

  kv_key cur = gather_key(irow, k_lo, k_hi - k_lo, num_rows, lo);
  for (int k0 = k_lo; k0 < k_hi; k0 += kBN) {
    if (!cur.mask) {
      cur = gather_key(irow, k0 + kBN, k_hi - k0 - kBN, num_rows, lo);
      continue;
    }
    const uint32_t mask = cur.mask;
    const uint8_t* row = kv + int64_t(max(cur.r, 0)) * kv_stride;
    float4 scl = float4{};
    uint4 kraw0 = uint4{}, kraw1 = uint4{};
    uint4 vraw0 = uint4{}, vraw1 = uint4{};
    if (cur.r >= 0) {
      if (tid < kBN) scl = *reinterpret_cast<const float4*>(row + 2 * kHead);
      kraw0 = *reinterpret_cast<const uint4*>(row + d_base);
      kraw1 = *reinterpret_cast<const uint4*>(row + d_base + 16);
      vraw0 = *reinterpret_cast<const uint4*>(row + kHead + d_base);
      vraw1 = *reinterpret_cast<const uint4*>(row + kHead + d_base + 16);
    }
    kv_key next = gather_key(irow, k0 + kBN, k_hi - k0 - kBN, num_rows, lo);

    // s_k is dead after the previous step's B2, so write s_k immediately with
    // no preceding barrier while vraw0/1 stay in flight.
    {
      const u32x8 kf0 = e4m3x16_f16_words(kraw0);
      const u32x8 kf1 = e4m3x16_f16_words(kraw1);
      uint4* kd = reinterpret_cast<uint4*>(s_k + lo * kPK + d_base);
      kd[0] = make_uint4(kf0[0], kf0[1], kf0[2], kf0[3]);
      kd[1] = make_uint4(kf0[4], kf0[5], kf0[6], kf0[7]);
      kd[2] = make_uint4(kf1[0], kf1[1], kf1[2], kf1[3]);
      kd[3] = make_uint4(kf1[4], kf1[5], kf1[6], kf1[7]);
    }
    // B1: publishes s_k and closes previous step's reads of s_vt/s_ks/s_vs/s_x.
    barrier();

    f32x8 sc = f32x8{};
#pragma unroll
    for (int kk = 0; kk < kHalf / 16; ++kk) {
      const bf16x16 kf = load_frag_v2(s_k + half * kHalf + kk * 16, kPK, lane);
      sc = wmma_f16(kf, qf[kk], sc);
    }
    if (tid < kBN) {
      s_ks[0][lo] = scl.x;
      s_ks[1][lo] = scl.y;
      s_vs[0][lo] = scl.z * 256.f;
      s_vs[1][lo] = scl.w * 256.f;
    }
    {
      const u32x8 vf0 = e4m3x16_f16_words(vraw0);
      const u32x8 vf1 = e4m3x16_f16_words(vraw1);
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        s_vt[(d_base + 2 * w) * PV + lo] = static_cast<uint16_t>(vf0[w] & 0xffffu);
        s_vt[(d_base + 2 * w + 1) * PV + lo] = static_cast<uint16_t>(vf0[w] >> 16);
        s_vt[(d_base + 16 + 2 * w) * PV + lo] = static_cast<uint16_t>(vf1[w] & 0xffffu);
        s_vt[(d_base + 16 + 2 * w + 1) * PV + lo] = static_cast<uint16_t>(vf1[w] >> 16);
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) s_x[hg][half][lane][e] = sc[e];
    // B2: publishes s_x/s_ks/s_vs/s_vt and closes this step's reads of s_k.
    barrier();

    float m_loc = -INFINITY;
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int key = 2 * e + hi;
      const float part = sc[e] * s_ks[half][key] +
                         s_x[hg][1 - half][lane][e] * s_ks[1 - half][key];
      v[e] = (mask >> key) & 1u ? part * scale_log2 : -INFINITY;
      m_loc = fmaxf(m_loc, v[e]);
    }
    m_loc = fmaxf(m_loc, xor_shuffle_f32(m_loc, 16));
    const float m_new = fmaxf(m_run, m_loc);
    const float m_ref = m_new == -INFINITY ? 0.f : m_new;
    const float alpha = __builtin_amdgcn_exp2f(m_run - m_ref);
    if (__any(alpha != 1.f)) {
#pragma unroll
      for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) o_acc[dt][e] *= alpha;
    }
    float l_loc = 0.f;
    u32x8 pf_w;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int key = 2 * e + hi;
      const float p = __builtin_amdgcn_exp2f(v[e] - m_ref);
      l_loc += p;
      const float my_p = p * s_vs[half][key];
      const float ot_p = xor_shuffle_f32(my_p, 16);
      const __half2 h2 = __floats2half2_rn(hi ? ot_p : my_p, hi ? my_p : ot_p);
      pf_w[e] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    const bf16x16 pf = __builtin_bit_cast(bf16x16, pf_w);
#pragma unroll
    for (int dt = 0; dt < kHalf / 16; ++dt) {
      const bf16x16 vfrag =
          load_frag_v2(&s_vt[(half * kHalf + dt * 16) * PV], PV, lane);
      o_acc[dt] = wmma_f16(vfrag, pf, o_acc[dt]);
    }
    l_loc += xor_shuffle_f32(l_loc, 16);
    l_run = l_run * alpha + l_loc;
    m_run = m_new;
    cur = next;
  }

  if (num_splits == 1) {
    if (head_mask) {
      const float scale_o = l_run > 0.f ? 1.f / l_run : 0.f;
      uint16_t* orow = out + token * so_t + h * so_h + half * kHalf;
#pragma unroll
      for (int dt = 0; dt < kHalf / 16; ++dt) {
        uint32_t pw[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float o0 = o_acc[dt][e] * scale_o;
          pw[e] = pack_bf16x2(o0, xor_shuffle_f32(o0, 16));
        }
        if (hi == 0) {
          uint4* dst = reinterpret_cast<uint4*>(orow + dt * 16);
          dst[0] = make_uint4(pw[0], pw[1], pw[2], pw[3]);
          dst[1] = make_uint4(pw[4], pw[5], pw[6], pw[7]);
        }
      }
      if (half == 0 && hi == 0) {
        const int64_t slot = token * heads + h;
        max_logits[slot] = m_run * kLogE2;
        lse[slot] = l_run > 0.f ? (m_run + log2f(l_run)) * kLogE2 : INFINITY;
      }
    }
    return;
  }
  if (head_mask) {
    float* op = ws_o + ((token * heads + h) * num_splits + split) * kHead +
                half * kHalf;
#pragma unroll
    for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        op[dt * 16 + 2 * e + hi] = o_acc[dt][e];
    if (half == 0 && hi == 0) {
      float* mp = ws_ml + ((token * heads + h) * num_splits + split) * 2;
      mp[0] = m_run;
      mp[1] = l_run;
    }
  }
}

// 2-wave (64-thread) block for heads <= 16, using native fp16 WMMA.
template <int PV, bool SPLIT_K>
__global__ __launch_bounds__(kThreads) void sparse_mqa_fp8_kernel(
    uint16_t* __restrict__ out, float* __restrict__ max_logits,
    float* __restrict__ lse, const uint16_t* __restrict__ q,
    const uint8_t* __restrict__ kv, const int32_t* __restrict__ indices,
    const int32_t* __restrict__ topk_length, int num_rows, int heads, int topk,
    int64_t sq_t, int64_t sq_h, int64_t kv_stride, int64_t si_t, int64_t so_t,
    int64_t so_h, int num_splits, float scale_log2, float* __restrict__ ws_o,
    float* __restrict__ ws_ml) {
  __shared__ __attribute__((aligned(16))) uint16_t s_vt[kHead * PV];
  __shared__ __attribute__((aligned(16))) float s_ks[2][kBN], s_vs[2][kBN];
  __shared__ __attribute__((aligned(16))) float s_x[2][kWave][8];

  const int split = blockIdx.x, group = blockIdx.y;
  const int64_t token = blockIdx.z;
  const int tid = threadIdx.x, half = tid / kWave, lane = tid % kWave;
  const int lo = lane % 16, hi = lane / 16;
  const int h = group * 16 + lo;
  const bool head_mask = h < heads;
  const int h_safe = head_mask ? h : heads - 1;

  const int32_t* irow = indices + token * si_t;
  const int32_t* counts = topk_length ? topk_length + token : nullptr;
  const int chunk = ((topk + num_splits * kBN - 1) / (num_splits * kBN)) * kBN;
  const int k_lo = split * chunk;
  const int eff = counts ? min(topk, counts[0]) : topk;
  const int k_hi = min(k_lo + chunk, eff);

  bf16x16 qf[kHalf / 16];
  {
    const uint16_t* qrow = q + token * sq_t + h_safe * sq_h + half * kHalf;
#pragma unroll
    for (int kk = 0; kk < kHalf / 16; ++kk)
      qf[kk] = load_q_bf16_as_f16(qrow + kk * 16);
  }
  f32x8 o_acc[kHalf / 16];
#pragma unroll
  for (int i = 0; i < kHalf / 16; ++i) o_acc[i] = f32x8{};
  float m_run = -INFINITY, l_run = 0.f;

  kv_key cur = gather_key(irow, k_lo, k_hi - k_lo, num_rows, lo);
  for (int k0 = k_lo; k0 < k_hi; k0 += kBN) {
    if (!cur.mask) {
      cur = gather_key(irow, k0 + kBN, k_hi - k0 - kBN, num_rows, lo);
      continue;
    }
    const uint32_t mask = cur.mask;
    const uint8_t* row = kv + int64_t(max(cur.r, 0)) * kv_stride;
    const int vd0 = (tid / kBN) * 16;
    constexpr int kKLoads = SPLIT_K ? (kHalf / 32) : (kHalf / 16);
    float4 scl = float4{};
    uint4 kraw[kKLoads], vraw[4];
    if (cur.r >= 0) {
      if (tid < kBN) scl = *reinterpret_cast<const float4*>(row + 2 * kHead);
#pragma unroll
      for (int i = 0; i < kKLoads; ++i) {
        const int off = SPLIT_K ? (hi * kKLoads + i) * 16 : i * 16;
        kraw[i] = *reinterpret_cast<const uint4*>(row + half * kHalf + off);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
        vraw[i] =
            *reinterpret_cast<const uint4*>(row + kHead + vd0 + i * kThreads);
    } else {
#pragma unroll
      for (int i = 0; i < kKLoads; ++i) kraw[i] = uint4{};
#pragma unroll
      for (int i = 0; i < 4; ++i) vraw[i] = uint4{};
    }
    kv_key next = gather_key(irow, k0 + kBN, k_hi - k0 - kBN, num_rows, lo);

    barrier();
    if (tid < kBN) {
      s_ks[0][lo] = scl.x;
      s_ks[1][lo] = scl.y;
      s_vs[0][lo] = scl.z * 256.f;
      s_vs[1][lo] = scl.w * 256.f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const u32x8 vf = e4m3x16_f16_words(vraw[i]);
      const int vd = vd0 + i * kThreads;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        s_vt[(vd + 2 * w) * PV + lo] = static_cast<uint16_t>(vf[w] & 0xffffu);
        s_vt[(vd + 2 * w + 1) * PV + lo] = static_cast<uint16_t>(vf[w] >> 16);
      }
    }

    f32x8 sc = f32x8{};
    if constexpr (SPLIT_K) {
#pragma unroll
      for (int i = 0; i < kKLoads; ++i) {
        const u32x8 mw = e4m3x16_f16_words(kraw[i]);
        u32x8 a0, a1;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const uint32_t ow = static_cast<uint32_t>(
              xor_shuffle_b32(static_cast<int>(mw[w]), 16));
          a0[w] = hi ? ow : mw[w];
          a1[w] = hi ? mw[w] : ow;
        }
        sc = wmma_f16(__builtin_bit_cast(bf16x16, a0), qf[i], sc);
        sc = wmma_f16(__builtin_bit_cast(bf16x16, a1), qf[kKLoads + i], sc);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < kHalf / 16; ++kk)
        sc = wmma_f16(e4m3x16_f16(kraw[kk]), qf[kk], sc);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) s_x[half][lane][e] = sc[e];
    barrier();

    float m_loc = -INFINITY;
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int key = 2 * e + hi;
      const float part =
          sc[e] * s_ks[half][key] + s_x[1 - half][lane][e] * s_ks[1 - half][key];
      v[e] = (mask >> key) & 1u ? part * scale_log2 : -INFINITY;
      m_loc = fmaxf(m_loc, v[e]);
    }
    m_loc = fmaxf(m_loc, xor_shuffle_f32(m_loc, 16));
    const float m_new = fmaxf(m_run, m_loc);
    const float m_ref = m_new == -INFINITY ? 0.f : m_new;
    const float alpha = __builtin_amdgcn_exp2f(m_run - m_ref);
    if (__any(alpha != 1.f)) {
#pragma unroll
      for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) o_acc[dt][e] *= alpha;
    }
    float l_loc = 0.f;
    u32x8 pf_w;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int key = 2 * e + hi;
      const float p = __builtin_amdgcn_exp2f(v[e] - m_ref);
      l_loc += p;
      const float my_p = p * s_vs[half][key];
      const float ot_p = xor_shuffle_f32(my_p, 16);
      const __half2 h2 = __floats2half2_rn(hi ? ot_p : my_p, hi ? my_p : ot_p);
      pf_w[e] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    const bf16x16 pf = __builtin_bit_cast(bf16x16, pf_w);
#pragma unroll
    for (int dt = 0; dt < kHalf / 16; ++dt) {
      const bf16x16 vfrag =
          load_frag_v2(&s_vt[(half * kHalf + dt * 16) * PV], PV, lane);
      o_acc[dt] = wmma_f16(vfrag, pf, o_acc[dt]);
    }
    l_loc += xor_shuffle_f32(l_loc, 16);
    l_run = l_run * alpha + l_loc;
    m_run = m_new;
    cur = next;
  }

  if (num_splits == 1) {
    if (head_mask) {
      const float scale_o = l_run > 0.f ? 1.f / l_run : 0.f;
      uint16_t* orow = out + token * so_t + h * so_h + half * kHalf;
#pragma unroll
      for (int dt = 0; dt < kHalf / 16; ++dt) {
        uint32_t pw[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float o0 = o_acc[dt][e] * scale_o;
          pw[e] = pack_bf16x2(o0, xor_shuffle_f32(o0, 16));
        }
        if (hi == 0) {
          uint4* dst = reinterpret_cast<uint4*>(orow + dt * 16);
          dst[0] = make_uint4(pw[0], pw[1], pw[2], pw[3]);
          dst[1] = make_uint4(pw[4], pw[5], pw[6], pw[7]);
        }
      }
      if (half == 0 && hi == 0) {
        const int64_t slot = token * heads + h;
        max_logits[slot] = m_run * kLogE2;
        lse[slot] = l_run > 0.f ? (m_run + log2f(l_run)) * kLogE2 : INFINITY;
      }
    }
    return;
  }
  if (head_mask) {
    float* op = ws_o + ((token * heads + h) * num_splits + split) * kHead +
                half * kHalf;
#pragma unroll
    for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        op[dt * 16 + 2 * e + hi] = o_acc[dt][e];
    if (half == 0 && hi == 0) {
      float* mp = ws_ml + ((token * heads + h) * num_splits + split) * 2;
      mp[0] = m_run;
      mp[1] = l_run;
    }
  }
}

__global__ __launch_bounds__(kHead) void sparse_mqa_fp8_merge_kernel(
    uint16_t* __restrict__ out, float* __restrict__ max_logits,
    float* __restrict__ lse, const float* __restrict__ ws_o,
    const float* __restrict__ ws_ml, int splits, int heads, int64_t so_t,
    int64_t so_h) {
  const int64_t token = blockIdx.x;
  const int head = blockIdx.y, d = threadIdx.x;
  const int64_t slot0 = (token * heads + head) * splits;
  float m = -INFINITY;
  for (int p = 0; p < splits; ++p) m = fmaxf(m, ws_ml[(slot0 + p) * 2]);
  float l = 0.f, acc = 0.f;
  if (m != -INFINITY) {
    for (int p = 0; p < splits; ++p) {
      const float w = __builtin_amdgcn_exp2f(ws_ml[(slot0 + p) * 2] - m);
      l += w * ws_ml[(slot0 + p) * 2 + 1];
      acc += w * ws_o[(slot0 + p) * kHead + d];
    }
  }
  const float v = l > 0.f ? acc / l : 0.f;
  out[token * so_t + head * so_h + d] =
      static_cast<uint16_t>(pack_bf16x2(v, 0.f) & 0xffffu);
  if (d == 0) {
    const int64_t slot = token * heads + head;
    max_logits[slot] = m * kLogE2;
    lse[slot] = l > 0.f ? (m + log2f(l)) * kLogE2 : INFINITY;
  }
}

inline bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

}  // namespace

void sparse_mqa_fp8(torch::Tensor& out, torch::Tensor& max_logits,
                    torch::Tensor& lse, const torch::Tensor& q,
                    const torch::Tensor& kv, const torch::Tensor& indices,
                    const std::optional<torch::Tensor>& topk_length,
                    double sm_scale, int64_t num_splits,
                    const std::optional<torch::Tensor>& ws_o,
                    const std::optional<torch::Tensor>& ws_ml) {
  constexpr auto row = "sparse_mqa_fp8: ";
  const int64_t tokens = q.size(0), heads = q.size(1);
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kHead &&
                  q.scalar_type() == at::kBFloat16 && q.stride(2) == 1 &&
                  q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0 && q.is_cuda() &&
                  aligned16(q.data_ptr()),
              row, "q must be bf16 [tokens, heads, 256], CUDA, contiguous ",
                  "head_dim, 16-byte aligned heads");
  TORCH_CHECK(heads > 0, row, "at least one head");
  TORCH_CHECK(kv.dim() == 3 && kv.size(1) == 1 && kv.size(2) == kRowBytes &&
                  kv.scalar_type() == at::kByte && kv.stride(2) == 1 &&
                  kv.stride(0) >= kRowBytes && kv.stride(0) % 16 == 0 &&
                  kv.is_cuda() && aligned16(kv.data_ptr()),
              row, "kv must be uint8 [num_rows, 1, 528], CUDA, 16-byte ",
                  "aligned rows");
  TORCH_CHECK(indices.dim() == 3 && indices.size(0) == tokens &&
                  indices.size(1) == 1 && indices.scalar_type() == at::kInt &&
                  indices.stride(2) == 1 && indices.is_cuda(),
              row, "indices must be int32 [tokens, 1, topk], CUDA");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.sizes() == q.sizes() &&
                  out.stride(2) == 1 && out.stride(1) % 8 == 0 &&
                  out.stride(0) % 8 == 0 && aligned16(out.data_ptr()),
              row, "out must be bf16 [tokens, heads, 256] like q, 16-byte ",
                  "aligned heads");
  TORCH_CHECK(max_logits.scalar_type() == at::kFloat && max_logits.dim() == 2 &&
                  max_logits.size(0) == tokens &&
                  max_logits.size(1) == heads && max_logits.is_contiguous(),
              row, "max_logits must be fp32 [tokens, heads], contiguous");
  TORCH_CHECK(lse.scalar_type() == at::kFloat &&
                  lse.sizes() == max_logits.sizes() && lse.is_contiguous(),
              row, "lse must be fp32 [tokens, heads], contiguous");
  const auto dev = q.device();
  TORCH_CHECK(out.device() == dev && kv.device() == dev &&
                  indices.device() == dev && max_logits.device() == dev &&
                  lse.device() == dev,
              row, "all tensors on one device");
  const int32_t* counts = nullptr;
  if (topk_length.has_value()) {
    TORCH_CHECK(topk_length->scalar_type() == at::kInt &&
                    topk_length->dim() == 1 &&
                    topk_length->size(0) == tokens &&
                    topk_length->is_contiguous() && topk_length->device() == dev,
                row, "topk_length must be int32 [tokens], contiguous");
    counts = topk_length->data_ptr<int32_t>();
  }
  TORCH_CHECK(num_splits == 1 || num_splits == 2 || num_splits == 4 ||
                  num_splits == 8 || num_splits == 16,
              row, "num_splits must be one of 1, 2, 4, 8, 16");
  float* wo = nullptr;
  float* wml = nullptr;
  if (num_splits > 1) {
    TORCH_CHECK(ws_o.has_value() && ws_ml.has_value(),
                row, "num_splits > 1 needs the ws_o / ws_ml workspaces");
    TORCH_CHECK(ws_o->scalar_type() == at::kFloat && ws_o->dim() == 4 &&
                    ws_o->size(0) == tokens && ws_o->size(1) == heads &&
                    ws_o->size(2) == num_splits && ws_o->size(3) == kHead &&
                    ws_o->is_contiguous() && ws_o->device() == dev,
                row, "ws_o must be fp32 [tokens, heads, num_splits, 256], ",
                    "contiguous");
    TORCH_CHECK(ws_ml->scalar_type() == at::kFloat && ws_ml->dim() == 4 &&
                    ws_ml->size(0) == tokens && ws_ml->size(1) == heads &&
                    ws_ml->size(2) == num_splits && ws_ml->size(3) == 2 &&
                    ws_ml->is_contiguous() && ws_ml->device() == dev,
                row, "ws_ml must be fp32 [tokens, heads, num_splits, 2], ",
                    "contiguous");
    wo = ws_o->data_ptr<float>();
    wml = ws_ml->data_ptr<float>();
  }
  if (tokens == 0) return;
  auto st = at::hip::getCurrentHIPStream();
  const float scale_log2 = float(sm_scale) * 1.4426950408889634f * 256.f;
  if (heads > 16) {
    const dim3 grid(unsigned(num_splits), unsigned((heads + 31) / 32),
                    unsigned(tokens));
    sparse_mqa_fp8_h32_kernel<kPV><<<grid, kThreads32, 0, st>>>(
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        max_logits.data_ptr<float>(), lse.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(kv.data_ptr()),
        indices.data_ptr<int32_t>(), counts, int(kv.size(0)), int(heads),
        int(indices.size(2)), q.stride(0), q.stride(1), kv.stride(0),
        indices.stride(0), out.stride(0), out.stride(1), int(num_splits),
        scale_log2, wo, wml);
  } else {
    const dim3 grid(unsigned(num_splits), unsigned((heads + 15) / 16),
                    unsigned(tokens));
    sparse_mqa_fp8_kernel<kPV, true><<<grid, kThreads, 0, st>>>(
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        max_logits.data_ptr<float>(), lse.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(kv.data_ptr()),
        indices.data_ptr<int32_t>(), counts, int(kv.size(0)), int(heads),
        int(indices.size(2)), q.stride(0), q.stride(1), kv.stride(0),
        indices.stride(0), out.stride(0), out.stride(1), int(num_splits),
        scale_log2, wo, wml);
  }
  if (num_splits > 1)
    sparse_mqa_fp8_merge_kernel<<<dim3(unsigned(tokens), unsigned(heads)),
                                  kHead, 0, st>>>(
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        max_logits.data_ptr<float>(), lse.data_ptr<float>(), wo, wml,
        int(num_splits), int(heads), out.stride(0), out.stride(1));
}

}  // namespace strix
