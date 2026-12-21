// SPDX-License-Identifier: GPL-3.0-only
// Fused fp32-accumulated top-k slot reduction for routed MoE outputs:
//
//   out[t, h] = bf16(sum_{k=0}^{top_k-1} fp32(down[t, k, h]))
//
// Replaces `down.view(tokens, topk, hidden).sum(dim=1, dtype=fp32).to(bf16)`
// (two ATen launches per MoE layer) with one vectorized wave32 HIP kernel using
// 16-byte uint4 (8 bf16) loads/stores. CUDA-graph safe.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kThreads = 128;
constexpr int kVec = 8;

__global__ __launch_bounds__(kThreads) void moe_topk_sum_bf16_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ down,
    int hidden_vecs, int top_k) {
  const int v = blockIdx.x * kThreads + threadIdx.x;
  if (v >= hidden_vecs) return;
  const int t = blockIdx.y;
  const uint4* src =
      reinterpret_cast<const uint4*>(down) + int64_t(t) * top_k * hidden_vecs + v;

  float acc[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < top_k; ++k) {
    const uint4 d = src[int64_t(k) * hidden_vecs];
    acc[0] += bf16_lo(d.x);
    acc[1] += bf16_hi(d.x);
    acc[2] += bf16_lo(d.y);
    acc[3] += bf16_hi(d.y);
    acc[4] += bf16_lo(d.z);
    acc[5] += bf16_hi(d.z);
    acc[6] += bf16_lo(d.w);
    acc[7] += bf16_hi(d.w);
  }
  uint4* dst = reinterpret_cast<uint4*>(out) + int64_t(t) * hidden_vecs + v;
  *dst = make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                    pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
}

__device__ __forceinline__ float bf16_round_f32(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xFFFF0000u);
}

__device__ __forceinline__ void load_norm_w8(const void* w, int w_kind,
                                             int64_t col, float* wf) {
  if (w_kind == 0) {
    const float4 w0 =
        *reinterpret_cast<const float4*>(static_cast<const float*>(w) + col);
    const float4 w1 = *reinterpret_cast<const float4*>(
        static_cast<const float*>(w) + col + 4);
    wf[0] = w0.x, wf[1] = w0.y, wf[2] = w0.z, wf[3] = w0.w;
    wf[4] = w1.x, wf[5] = w1.y, wf[6] = w1.z, wf[7] = w1.w;
  } else {
    const uint4 wv = *reinterpret_cast<const uint4*>(
        static_cast<const uint16_t*>(w) + col);
    const uint32_t wp[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wf[2 * i] = bf16_lo(wp[i]);
      wf[2 * i + 1] = bf16_hi(wp[i]);
    }
  }
}

__global__ __launch_bounds__(kThreads) void moe_topk_sum_rmsnorm_bf16_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ down,
    const void* __restrict__ norm_w, int w_kind, int hidden_vecs, int top_k,
    float eps) {
  __shared__ float s_sum[kThreads / kWave];  // 4 wave32
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid >> 5;
  const int t = blockIdx.x;
  const int64_t base = int64_t(t) * top_k * hidden_vecs;
  const uint4* src = reinterpret_cast<const uint4*>(down) + base;
  uint4* dst = reinterpret_cast<uint4*>(out) + int64_t(t) * hidden_vecs;
  const float inv_h = 1.0f / float(hidden_vecs * kVec);

  if (hidden_vecs <= kThreads) {
    float mv[kVec];
    float ss = 0.0f;
    if (tid < hidden_vecs) {
      float acc[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int k = 0; k < top_k; ++k) {
        const uint4 d = src[int64_t(k) * hidden_vecs + tid];
        acc[0] += bf16_lo(d.x);
        acc[1] += bf16_hi(d.x);
        acc[2] += bf16_lo(d.y);
        acc[3] += bf16_hi(d.y);
        acc[4] += bf16_lo(d.z);
        acc[5] += bf16_hi(d.z);
        acc[6] += bf16_lo(d.w);
        acc[7] += bf16_hi(d.w);
      }
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float r = bf16_round_f32(acc[i]);
        mv[i] = r;
        ss += r * r;
      }
    }
    ss = group_sum<kWave>(ss);
    if (lane == 0) s_sum[wave] = ss;
    barrier();
    const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    const float inv_rms = rsqrtf(tot * inv_h + eps);
    if (tid < hidden_vecs) {
      float wf[kVec];
      load_norm_w8(norm_w, w_kind, int64_t(tid) * kVec, wf);
      float res[kVec];
#pragma unroll
      for (int i = 0; i < kVec; ++i) res[i] = mv[i] * inv_rms * wf[i];
      dst[tid] = make_uint4(
          pack_bf16x2(res[0], res[1]), pack_bf16x2(res[2], res[3]),
          pack_bf16x2(res[4], res[5]), pack_bf16x2(res[6], res[7]));
    }
    return;
  }

  // General fallback for hidden_vecs > 128 (hidden > 1024).
  float ss = 0.0f;
  for (int v = tid; v < hidden_vecs; v += kThreads) {
    float acc[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < top_k; ++k) {
      const uint4 d = src[int64_t(k) * hidden_vecs + v];
      acc[0] += bf16_lo(d.x);
      acc[1] += bf16_hi(d.x);
      acc[2] += bf16_lo(d.y);
      acc[3] += bf16_hi(d.y);
      acc[4] += bf16_lo(d.z);
      acc[5] += bf16_hi(d.z);
      acc[6] += bf16_lo(d.w);
      acc[7] += bf16_hi(d.w);
    }
    float mv[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float r = bf16_round_f32(acc[i]);
      mv[i] = r;
      ss += r * r;
    }
    dst[v] = make_uint4(pack_bf16x2(mv[0], mv[1]), pack_bf16x2(mv[2], mv[3]),
                        pack_bf16x2(mv[4], mv[5]), pack_bf16x2(mv[6], mv[7]));
  }
  ss = group_sum<kWave>(ss);
  if (lane == 0) s_sum[wave] = ss;
  barrier();
  const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  const float inv_rms = rsqrtf(tot * inv_h + eps);
  for (int v = tid; v < hidden_vecs; v += kThreads) {
    const uint4 d = dst[v];
    float wf[kVec];
    load_norm_w8(norm_w, w_kind, int64_t(v) * kVec, wf);
    const uint32_t p[4] = {d.x, d.y, d.z, d.w};
    float res[kVec];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      res[2 * i] = bf16_lo(p[i]) * inv_rms * wf[2 * i];
      res[2 * i + 1] = bf16_hi(p[i]) * inv_rms * wf[2 * i + 1];
    }
    dst[v] = make_uint4(
        pack_bf16x2(res[0], res[1]), pack_bf16x2(res[2], res[3]),
        pack_bf16x2(res[4], res[5]), pack_bf16x2(res[6], res[7]));
  }
}

}  // namespace

torch::Tensor moe_topk_sum_bf16(const torch::Tensor& down, int64_t tokens,
                                int64_t top_k) {
  TORCH_CHECK(down.is_cuda() && down.scalar_type() == at::kBFloat16 &&
                  down.is_contiguous() && (down.dim() == 2 || down.dim() == 3),
              "moe_topk_sum_bf16: down must be contiguous CUDA bf16 2D/3D");
  TORCH_CHECK(tokens >= 0 && top_k >= 1,
              "moe_topk_sum_bf16: tokens >= 0 and top_k >= 1 required");
  const int64_t hidden = down.size(-1);
  TORCH_CHECK(hidden % kVec == 0,
              "moe_topk_sum_bf16: hidden must be a multiple of 8, got ", hidden);
  TORCH_CHECK(down.numel() == tokens * top_k * hidden,
              "moe_topk_sum_bf16: down.numel() != tokens * top_k * hidden");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(down.data_ptr()) & 15u) == 0u,
              "moe_topk_sum_bf16: down must be 16-byte aligned");

  auto out = at::empty({tokens, hidden}, down.options());
  if (tokens == 0 || hidden == 0) return out;

  const int64_t hidden_vecs = hidden / kVec;
  TORCH_CHECK(tokens <= 65535, "moe_topk_sum_bf16: tokens exceeds grid.y limit");
  const c10::cuda::OptionalCUDAGuard guard(device_of(down));
  const dim3 grid(static_cast<unsigned>((hidden_vecs + kThreads - 1) / kThreads),
                  static_cast<unsigned>(tokens), 1u);
  moe_topk_sum_bf16_kernel<<<grid, kThreads, 0,
                             at::hip::getCurrentHIPStream()>>>(
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      reinterpret_cast<const uint16_t*>(down.data_ptr()),
      static_cast<int>(hidden_vecs), static_cast<int>(top_k));
  return out;
}

torch::Tensor moe_topk_sum_rmsnorm_bf16(const torch::Tensor& down,
                                        int64_t tokens, int64_t top_k,
                                        const torch::Tensor& norm_w,
                                        double eps) {
  TORCH_CHECK(down.is_cuda() && down.scalar_type() == at::kBFloat16 &&
                  down.is_contiguous() && (down.dim() == 2 || down.dim() == 3),
              "moe_topk_sum_rmsnorm_bf16: down must be contiguous CUDA bf16 2D/3D");
  TORCH_CHECK(tokens >= 0 && top_k >= 1,
              "moe_topk_sum_rmsnorm_bf16: tokens >= 0 and top_k >= 1 required");
  const int64_t hidden = down.size(-1);
  TORCH_CHECK(hidden > 0 && hidden % kVec == 0,
              "moe_topk_sum_rmsnorm_bf16: hidden must be positive multiple of 8, got ",
              hidden);
  TORCH_CHECK(down.numel() == tokens * top_k * hidden,
              "moe_topk_sum_rmsnorm_bf16: down.numel() != tokens * top_k * hidden");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(down.data_ptr()) & 15u) == 0u,
              "moe_topk_sum_rmsnorm_bf16: down must be 16-byte aligned");
  TORCH_CHECK(norm_w.is_cuda() && norm_w.is_contiguous() && norm_w.dim() == 1 &&
                  norm_w.size(0) == hidden &&
                  (norm_w.scalar_type() == at::kFloat ||
                   norm_w.scalar_type() == at::kBFloat16) &&
                  (reinterpret_cast<uintptr_t>(norm_w.data_ptr()) & 15u) == 0u,
              "moe_topk_sum_rmsnorm_bf16: norm_w must be 16B-aligned contiguous CUDA 1D fp32/bf16 of size hidden");
  TORCH_CHECK(tokens <= 2147483647LL,
              "moe_topk_sum_rmsnorm_bf16: tokens too large");

  auto out = at::empty({tokens, hidden}, down.options());
  if (tokens == 0) return out;

  const int w_kind = norm_w.scalar_type() == at::kFloat ? 0 : 1;
  const int hidden_vecs = static_cast<int>(hidden / kVec);
  const c10::cuda::OptionalCUDAGuard guard(device_of(down));
  moe_topk_sum_rmsnorm_bf16_kernel<<<dim3(static_cast<unsigned>(tokens)),
                                     kThreads, 0,
                                     at::hip::getCurrentHIPStream()>>>(
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      reinterpret_cast<const uint16_t*>(down.data_ptr()), norm_w.data_ptr(),
      w_kind, hidden_vecs, static_cast<int>(top_k), static_cast<float>(eps));
  return out;
}

}  // namespace strix
