// SPDX-License-Identifier: GPL-3.0-only
// Vectorized fp32->bf16 pair RMSNorm and blend+RMSNorm kernels for Inkling 2 loop
// controllers (`pair_rms_norm` and `blend_rms_norm` across arbitrary D).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <algorithm>
#include <cmath>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kNormThreads = 256;
constexpr int kNormWaves = kNormThreads / kWave;  // 8
constexpr int kLdsBlendMaxD = 2560;               // 10 KiB LDS for cached blended x

#pragma clang fp contract(off)

__device__ __forceinline__ float block_sum(float v, float* lds_red) {
  v = group_sum(v);
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  if (lane == 0) lds_red[wave] = v;
  strix::barrier();
  if (wave == 0) {
    float s = lane < kNormWaves ? lds_red[lane] : 0.f;
    s = group_sum<kNormWaves>(s);
    if (lane == 0) lds_red[0] = s;
  }
  strix::barrier();
  return lds_red[0];
}

template <bool kVec>
__global__ __launch_bounds__(kNormThreads) void inkling_pair_rms_norm_kernel(
    uint16_t* __restrict__ out, const float* __restrict__ dest,
    const float* __restrict__ message, int64_t dest_stride_s, int64_t t, int d,
    float eps) {
  const int64_t row = blockIdx.x;
  const int64_t s = blockIdx.y;
  const int tid = threadIdx.x;
  const float* src_d = dest + s * dest_stride_s + row * d;
  const float* src_m = message + (s * t + row) * d;
  uint16_t* dst = out + (s * t + row) * (2 * d);

  __shared__ float lds_d[kNormWaves];
  __shared__ float lds_m[kNormWaves];

  float acc_d = 0.f, acc_m = 0.f;
  if constexpr (kVec) {
    const int n4 = d >> 2;
    const float4* __restrict__ vd = reinterpret_cast<const float4*>(src_d);
    const float4* __restrict__ vm = reinterpret_cast<const float4*>(src_m);
    for (int i = tid; i < n4; i += kNormThreads) {
      const float4 a = vd[i];
      const float4 b = vm[i];
      acc_d = acc_d + a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
      acc_m = acc_m + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    }
  } else {
    for (int c = tid; c < d; c += kNormThreads) {
      const float a = src_d[c], b = src_m[c];
      acc_d = acc_d + a * a;
      acc_m = acc_m + b * b;
    }
  }

  acc_d = group_sum(acc_d);
  acc_m = group_sum(acc_m);
  const int lane = tid & 31, wave = tid >> 5;
  if (lane == 0) {
    lds_d[wave] = acc_d;
    lds_m[wave] = acc_m;
  }
  strix::barrier();
  if (wave == 0) {
    float sd = lane < kNormWaves ? lds_d[lane] : 0.f;
    float sm = lane < kNormWaves ? lds_m[lane] : 0.f;
    sd = group_sum<kNormWaves>(sd);
    sm = group_sum<kNormWaves>(sm);
    if (lane == 0) {
      lds_d[0] = rsqrtf(__fdiv_rn(sd, float(d)) + eps);
      lds_m[0] = rsqrtf(__fdiv_rn(sm, float(d)) + eps);
    }
  }
  strix::barrier();

  const float rstd_d = lds_d[0];
  const float rstd_m = lds_m[0];
  if constexpr (kVec) {
    const int n4 = d >> 2;
    const float4* __restrict__ vd = reinterpret_cast<const float4*>(src_d);
    const float4* __restrict__ vm = reinterpret_cast<const float4*>(src_m);
    uint2* __restrict__ od = reinterpret_cast<uint2*>(dst);
    uint2* __restrict__ om = reinterpret_cast<uint2*>(dst + d);
    for (int i = tid; i < n4; i += kNormThreads) {
      const float4 a = vd[i];
      const float4 b = vm[i];
      od[i] = make_uint2(pack_bf16x2(a.x * rstd_d, a.y * rstd_d),
                         pack_bf16x2(a.z * rstd_d, a.w * rstd_d));
      om[i] = make_uint2(pack_bf16x2(b.x * rstd_m, b.y * rstd_m),
                         pack_bf16x2(b.z * rstd_m, b.w * rstd_m));
    }
  } else {
    for (int c = tid; c < d; c += kNormThreads) {
      dst[c] = uint16_t(round_bf16_hi(src_d[c] * rstd_d) >> 16);
      dst[d + c] = uint16_t(round_bf16_hi(src_m[c] * rstd_m) >> 16);
    }
  }
}

template <bool kVec, bool kCacheLds, bool kWeightF32>
__global__ __launch_bounds__(kNormThreads) void inkling_blend_rms_norm_kernel(
    uint16_t* __restrict__ out, const float* __restrict__ dest,
    const float* __restrict__ message, const float* __restrict__ gain_forget,
    const void* __restrict__ norm_w, int64_t dest_stride_s, int64_t w_stride_s,
    int64_t t, int d, float norm_eps) {
  const int64_t row = blockIdx.x;
  const int64_t s = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t m_off = (s * t + row) * d;
  const float* __restrict__ src_d = dest + s * dest_stride_s + row * d;
  const float* __restrict__ src_m = message + m_off;
  const float* __restrict__ gf_g = gain_forget + (s * t + row) * (2 * d);
  const float* __restrict__ gf_f = gf_g + d;
  uint16_t* __restrict__ dst = out + m_off;

  __shared__ float lds_red[kNormWaves];
  __shared__ float lds_x[kCacheLds ? kLdsBlendMaxD : 1];

  float acc = 0.f;
  if constexpr (kVec) {
    const int n4 = d >> 2;
    const float4* __restrict__ vd = reinterpret_cast<const float4*>(src_d);
    const float4* __restrict__ vm = reinterpret_cast<const float4*>(src_m);
    const float4* __restrict__ vg = reinterpret_cast<const float4*>(gf_g);
    const float4* __restrict__ vf = reinterpret_cast<const float4*>(gf_f);
    float4* __restrict__ lds4 = reinterpret_cast<float4*>(lds_x);
    for (int i = tid; i < n4; i += kNormThreads) {
      const float4 dv = vd[i];
      const float4 mv = vm[i];
      const float4 gv = vg[i];
      const float4 fv = vf[i];
      const float4 xv = make_float4(
          (1.f - tanhf(fv.x)) * dv.x + tanhf(gv.x) * mv.x,
          (1.f - tanhf(fv.y)) * dv.y + tanhf(gv.y) * mv.y,
          (1.f - tanhf(fv.z)) * dv.z + tanhf(gv.z) * mv.z,
          (1.f - tanhf(fv.w)) * dv.w + tanhf(gv.w) * mv.w);
      if constexpr (kCacheLds) lds4[i] = xv;
      acc = acc + xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
  } else {
    for (int c = tid; c < d; c += kNormThreads) {
      const float x = (1.f - tanhf(gf_f[c])) * src_d[c] + tanhf(gf_g[c]) * src_m[c];
      if constexpr (kCacheLds) lds_x[c] = x;
      acc = acc + x * x;
    }
  }

  const float sumsq = block_sum(acc, lds_red);
  const float rstd = rsqrtf(__fdiv_rn(sumsq, float(d)) + norm_eps);

  if constexpr (kVec) {
    const int n4 = d >> 2;
    const float4* __restrict__ vd = reinterpret_cast<const float4*>(src_d);
    const float4* __restrict__ vm = reinterpret_cast<const float4*>(src_m);
    const float4* __restrict__ vg = reinterpret_cast<const float4*>(gf_g);
    const float4* __restrict__ vf = reinterpret_cast<const float4*>(gf_f);
    const float4* __restrict__ lds4 = reinterpret_cast<const float4*>(lds_x);
    uint2* __restrict__ vo = reinterpret_cast<uint2*>(dst);
    for (int i = tid; i < n4; i += kNormThreads) {
      float4 xv;
      if constexpr (kCacheLds) {
        xv = lds4[i];
      } else {
        const float4 dv = vd[i];
        const float4 mv = vm[i];
        const float4 gv = vg[i];
        const float4 fv = vf[i];
        xv = make_float4((1.f - tanhf(fv.x)) * dv.x + tanhf(gv.x) * mv.x,
                         (1.f - tanhf(fv.y)) * dv.y + tanhf(gv.y) * mv.y,
                         (1.f - tanhf(fv.z)) * dv.z + tanhf(gv.z) * mv.z,
                         (1.f - tanhf(fv.w)) * dv.w + tanhf(gv.w) * mv.w);
      }
      float4 wv;
      if constexpr (kWeightF32) {
        wv = reinterpret_cast<const float4*>(static_cast<const float*>(norm_w) +
                                             s * w_stride_s)[i];
      } else {
        const uint2 ww = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(norm_w) +
                                                        s * w_stride_s)[i];
        wv = make_float4(bf16_lo(ww.x), bf16_hi(ww.x), bf16_lo(ww.y), bf16_hi(ww.y));
      }
      vo[i] = make_uint2(pack_bf16x2((xv.x * rstd) * wv.x, (xv.y * rstd) * wv.y),
                         pack_bf16x2((xv.z * rstd) * wv.z, (xv.w * rstd) * wv.w));
    }
  } else {
    const uint16_t* wb = static_cast<const uint16_t*>(norm_w) + s * w_stride_s;
    const float* wf = static_cast<const float*>(norm_w) + s * w_stride_s;
    for (int c = tid; c < d; c += kNormThreads) {
      float x;
      if constexpr (kCacheLds)
        x = lds_x[c];
      else
        x = (1.f - tanhf(gf_f[c])) * src_d[c] + tanhf(gf_g[c]) * src_m[c];
      const float w = kWeightF32 ? wf[c] : bf16_lo(uint32_t(wb[c]));
      dst[c] = uint16_t(round_bf16_hi((x * rstd) * w) >> 16);
    }
  }
}

#pragma clang fp contract(fast)

bool aligned16(const void* p) {
  return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

bool aligned8(const void* p) {
  return reinterpret_cast<uintptr_t>(p) % 8 == 0;
}

}  // namespace

void inkling_pair_rms_norm(torch::Tensor& out, const torch::Tensor& dest,
                           const torch::Tensor& message, double eps) {
  TORCH_CHECK(message.is_cuda() && message.dim() == 3 && message.scalar_type() == at::kFloat &&
                  message.is_contiguous(),
              "inkling_pair_rms_norm: message must be contiguous CUDA fp32 (S, T, D)");
  const int64_t s = message.size(0), t = message.size(1), d = message.size(2);
  TORCH_CHECK(s >= 1 && s <= 65535 && d >= 1 && t >= 0,
              "inkling_pair_rms_norm: S in 1..65535, D >= 1");
  TORCH_CHECK(dest.is_cuda() && dest.scalar_type() == at::kFloat && dest.dim() == 3 &&
                  dest.sizes() == message.sizes() && dest.stride(1) == d && dest.stride(2) == 1,
              "inkling_pair_rms_norm: dest must be fp32 (S, T, D) with contiguous rows");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                  out.dim() == 3 && out.size(0) == s && out.size(1) == t && out.size(2) == 2 * d,
              "inkling_pair_rms_norm: out must be contiguous bf16 (S, T, 2D)");
  if (t == 0) return;
  const bool vec = (d % 4 == 0) && aligned16(dest.data_ptr()) && (dest.stride(0) % 4 == 0) &&
                   aligned16(message.data_ptr()) && aligned8(out.data_ptr());
  const dim3 grid(static_cast<unsigned>(t), static_cast<unsigned>(s));
  auto stream = at::hip::getCurrentHIPStream();
  if (vec) {
    hipLaunchKernelGGL((inkling_pair_rms_norm_kernel<true>), grid, dim3(kNormThreads), 0, stream,
                       reinterpret_cast<uint16_t*>(out.data_ptr()), dest.data_ptr<float>(),
                       message.data_ptr<float>(), dest.stride(0), t, int(d), float(eps));
  } else {
    hipLaunchKernelGGL((inkling_pair_rms_norm_kernel<false>), grid, dim3(kNormThreads), 0, stream,
                       reinterpret_cast<uint16_t*>(out.data_ptr()), dest.data_ptr<float>(),
                       message.data_ptr<float>(), dest.stride(0), t, int(d), float(eps));
  }
}

void inkling_blend_rms_norm(torch::Tensor& out, const torch::Tensor& dest,
                            const torch::Tensor& message, const torch::Tensor& gain_forget,
                            const torch::Tensor& norm_w, double norm_eps) {
  TORCH_CHECK(message.is_cuda() && message.dim() == 3 && message.scalar_type() == at::kFloat &&
                  message.is_contiguous(),
              "inkling_blend_rms_norm: message must be contiguous CUDA fp32 (S, T, D)");
  const int64_t s = message.size(0), t = message.size(1), d = message.size(2);
  TORCH_CHECK(s >= 1 && s <= 65535 && d >= 1 && t >= 0,
              "inkling_blend_rms_norm: S in 1..65535, D >= 1");
  TORCH_CHECK(dest.is_cuda() && dest.scalar_type() == at::kFloat && dest.dim() == 3 &&
                  dest.sizes() == message.sizes() && dest.stride(1) == d && dest.stride(2) == 1,
              "inkling_blend_rms_norm: dest must be fp32 (S, T, D) with contiguous rows");
  TORCH_CHECK(gain_forget.is_cuda() && gain_forget.scalar_type() == at::kFloat &&
                  gain_forget.is_contiguous() && gain_forget.dim() == 3 &&
                  gain_forget.size(0) == s && gain_forget.size(1) == t &&
                  gain_forget.size(2) == 2 * d,
              "inkling_blend_rms_norm: gain_forget must be contiguous fp32 (S, T, 2D)");
  const bool w_f32 = norm_w.scalar_type() == at::kFloat;
  TORCH_CHECK(norm_w.is_cuda() && (w_f32 || norm_w.scalar_type() == at::kBFloat16) &&
                  norm_w.dim() == 2 && norm_w.size(0) == s && norm_w.size(1) == d &&
                  norm_w.stride(1) == 1,
              "inkling_blend_rms_norm: norm_w must be bf16 or fp32 (S, D)");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                  out.sizes() == message.sizes(),
              "inkling_blend_rms_norm: out must be contiguous bf16 (S, T, D)");
  if (t == 0) return;
  const bool vec = (d % 4 == 0) && aligned16(dest.data_ptr()) && (dest.stride(0) % 4 == 0) &&
                   aligned16(message.data_ptr()) && aligned16(gain_forget.data_ptr()) &&
                   aligned8(out.data_ptr()) &&
                   (w_f32 ? (aligned16(norm_w.data_ptr()) && norm_w.stride(0) % 4 == 0)
                          : (aligned8(norm_w.data_ptr()) && norm_w.stride(0) % 4 == 0));
  const bool cache = d <= kLdsBlendMaxD;
  const dim3 grid(static_cast<unsigned>(t), static_cast<unsigned>(s));
  auto stream = at::hip::getCurrentHIPStream();

  auto launch = [&](auto v_c, auto c_c, auto w_c) {
    hipLaunchKernelGGL((inkling_blend_rms_norm_kernel<v_c.value, c_c.value, w_c.value>), grid,
                       dim3(kNormThreads), 0, stream,
                       reinterpret_cast<uint16_t*>(out.data_ptr()), dest.data_ptr<float>(),
                       message.data_ptr<float>(), gain_forget.data_ptr<float>(), norm_w.data_ptr(),
                       dest.stride(0), norm_w.stride(0), t, int(d), float(norm_eps));
  };
  if (vec) {
    if (cache) {
      if (w_f32) launch(std::true_type{}, std::true_type{}, std::true_type{});
      else launch(std::true_type{}, std::true_type{}, std::false_type{});
    } else {
      if (w_f32) launch(std::true_type{}, std::false_type{}, std::true_type{});
      else launch(std::true_type{}, std::false_type{}, std::false_type{});
    }
  } else {
    if (cache) {
      if (w_f32) launch(std::false_type{}, std::true_type{}, std::true_type{});
      else launch(std::false_type{}, std::true_type{}, std::false_type{});
    } else {
      if (w_f32) launch(std::false_type{}, std::false_type{}, std::true_type{});
      else launch(std::false_type{}, std::false_type{}, std::false_type{});
    }
  }
}

}  // namespace strix
