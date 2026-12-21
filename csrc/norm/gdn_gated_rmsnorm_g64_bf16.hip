// SPDX-License-Identifier: GPL-3.0-only
// Wave32 grouped gated RMSNorm (group_size = 64) for Mistral 5 / NemoChonk
// MistralGDPAttention.o_norm (RMSNormGated(1536, group_size=64,
// norm_before_gate=False, activation="silu")), accepting strided `z` directly
// from the packed wqkv_gate projection (zero copy).
//
//   norm_before_gate == false: y = x * act(z); out = rms_norm_g64(y) * w
//   norm_before_gate == true:  out = rms_norm_g64(x) * w * act(z)
//
// 8 lanes per 64-element group (1 uint4 = 8 bf16 per lane), group_sum<8>,
// 32 groups per 256-thread (8 wave32) CTA. Supports bf16 and fp32 weights,
// silu (0) and sigmoid (1) activations. CUDA-graph safe.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kGroup = 64;
constexpr int kLanesPerGroup = 8;
constexpr int kVec = 8;
constexpr int kGroupsPerBlock = 32;
constexpr int kThreads = kGroupsPerBlock * kLanesPerGroup;  // 256

template <typename WT, int Act, bool NormBeforeGate>
__global__ __launch_bounds__(kThreads) void gdn_gated_rmsnorm_g64_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ z, const WT* __restrict__ w, int64_t total_g,
    int num_groups, int64_t x_s0, int64_t z_s0, int64_t D, float eps) {
  const int64_t g = int64_t(blockIdx.x) * kGroupsPerBlock +
                    (threadIdx.x / kLanesPerGroup);
  if (g >= total_g) return;
  const int lane = threadIdx.x & (kLanesPerGroup - 1);
  const int64_t t = g / num_groups;
  const int grp = int(g - t * num_groups);
  const int64_t col = int64_t(grp) * kGroup + lane * kVec;

  const uint4 xv = *reinterpret_cast<const uint4*>(x + t * x_s0 + col);
  const uint4 zv = *reinterpret_cast<const uint4*>(z + t * z_s0 + col);

  const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
  const uint32_t zp[4] = {zv.x, zv.y, zv.z, zv.w};
  float xf[kVec], zf[kVec], wf[kVec];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    xf[2 * i] = bf16_lo(xp[i]);
    xf[2 * i + 1] = bf16_hi(xp[i]);
    zf[2 * i] = bf16_lo(zp[i]);
    zf[2 * i + 1] = bf16_hi(zp[i]);
  }

  if constexpr (sizeof(WT) == 4) {
    const float4 w0 = *reinterpret_cast<const float4*>(w + col);
    const float4 w1 = *reinterpret_cast<const float4*>(w + col + 4);
    wf[0] = w0.x, wf[1] = w0.y, wf[2] = w0.z, wf[3] = w0.w;
    wf[4] = w1.x, wf[5] = w1.y, wf[6] = w1.z, wf[7] = w1.w;
  } else {
    const uint4 wv = *reinterpret_cast<const uint4*>(w + col);
    const uint32_t wp[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wf[2 * i] = bf16_lo(wp[i]);
      wf[2 * i + 1] = bf16_hi(wp[i]);
    }
  }

  float act_z[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    const float sig = triton_sigmoid(zf[i]);
    act_z[i] = (Act == 0) ? (zf[i] * sig) : sig;
  }

  float res[kVec];
  if constexpr (!NormBeforeGate) {
    float yf[kVec];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      yf[i] = xf[i] * act_z[i];
      ss += yf[i] * yf[i];
    }
    const float inv = rsqrtf(group_sum<kLanesPerGroup>(ss) * (1.f / kGroup) + eps);
#pragma unroll
    for (int i = 0; i < kVec; ++i) res[i] = yf[i] * inv * wf[i];
  } else {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kVec; ++i) ss += xf[i] * xf[i];
    const float inv = rsqrtf(group_sum<kLanesPerGroup>(ss) * (1.f / kGroup) + eps);
#pragma unroll
    for (int i = 0; i < kVec; ++i) res[i] = xf[i] * inv * wf[i] * act_z[i];
  }

  uint4 ov = make_uint4(pack_bf16x2(res[0], res[1]),
                        pack_bf16x2(res[2], res[3]),
                        pack_bf16x2(res[4], res[5]),
                        pack_bf16x2(res[6], res[7]));
  *reinterpret_cast<uint4*>(out + t * D + col) = ov;
}

void check_2d_bf16(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 2,
              name, " must be CUDA 2D bf16");
  TORCH_CHECK(t.stride(1) == 1 && t.stride(0) % kVec == 0, name,
              " must have stride(1)==1 and stride(0) % 8 == 0");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u, name,
              " must be 16-byte aligned");
}

}  // namespace

torch::Tensor gdn_gated_rmsnorm_g64_bf16(const torch::Tensor& x,
                                         const torch::Tensor& z,
                                         const torch::Tensor& weight,
                                         double eps, int64_t activation,
                                         bool norm_before_gate) {
  check_2d_bf16(x, "x");
  check_2d_bf16(z, "z");
  TORCH_CHECK(x.sizes() == z.sizes(), "gdn_gated_rmsnorm_g64_bf16: x/z shape mismatch");
  const int64_t T = x.size(0);
  const int64_t D = x.size(1);
  TORCH_CHECK(D > 0 && D % kGroup == 0,
              "gdn_gated_rmsnorm_g64_bf16: D must be positive multiple of 64, got ", D);
  const auto wt = weight.scalar_type();
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.dim() == 1 &&
                  weight.size(0) == D && (wt == at::kBFloat16 || wt == at::kFloat) &&
                  (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15u) == 0u,
              "gdn_gated_rmsnorm_g64_bf16: weight must be contiguous 16B-aligned bf16/fp32 [D]");
  TORCH_CHECK(activation == 0 || activation == 1,
              "gdn_gated_rmsnorm_g64_bf16: activation must be 0 (silu) or 1 (sigmoid)");

  auto out = at::empty({T, D}, x.options());
  if (T == 0) return out;

  const int num_groups = static_cast<int>(D / kGroup);
  const int64_t total_g = T * num_groups;
  const c10::cuda::OptionalCUDAGuard guard(device_of(x));
  auto stream = at::hip::getCurrentHIPStream();
  const dim3 grid(static_cast<unsigned>((total_g + kGroupsPerBlock - 1) / kGroupsPerBlock));
  auto o = reinterpret_cast<uint16_t*>(out.data_ptr());
  auto xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  auto zp = reinterpret_cast<const uint16_t*>(z.data_ptr());
  const float eps_f = static_cast<float>(eps);

#define LAUNCH_G64(WT, ACT, NBG)                                             \
  gdn_gated_rmsnorm_g64_kernel<WT, ACT, NBG><<<grid, kThreads, 0, stream>>>( \
      o, xp, zp, reinterpret_cast<const WT*>(weight.data_ptr()), total_g,    \
      num_groups, x.stride(0), z.stride(0), D, eps_f)

  if (wt == at::kBFloat16) {
    if (activation == 0) {
      if (norm_before_gate) LAUNCH_G64(uint16_t, 0, true);
      else LAUNCH_G64(uint16_t, 0, false);
    } else {
      if (norm_before_gate) LAUNCH_G64(uint16_t, 1, true);
      else LAUNCH_G64(uint16_t, 1, false);
    }
  } else {
    if (activation == 0) {
      if (norm_before_gate) LAUNCH_G64(float, 0, true);
      else LAUNCH_G64(float, 0, false);
    } else {
      if (norm_before_gate) LAUNCH_G64(float, 1, true);
      else LAUNCH_G64(float, 1, false);
    }
  }
#undef LAUNCH_G64
  return out;
}

}  // namespace strix
