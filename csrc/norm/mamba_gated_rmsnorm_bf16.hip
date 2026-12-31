// SPDX-License-Identifier: GPL-3.0-only
// Wave32 grouped gated RMSNorm (group_size in {256, 512, 1024}) for Mamba2
// Mixer2RMSNormGated (norm_before_gate=False, activation="silu"):
//
//   y = x * silu(gate)
//   out = rms_norm_grouped(y, group_size) * weight
//
// One wave32 (32 lanes) per group, kReps = group_size / 256 (1, 2, or 4)
// uint4 (8 bf16) vectors per lane: zero LDS, single DRAM pass over x/gate/out.
// Accepts strided x and gate directly (e.g. gate = proj[..., :4096] with
// stride(0) == 10304, zero copy). Supports bf16 and fp32 weights.
// CUDA-graph capture safe.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kVec = 8;
constexpr int kWavesPerBlock = 4;
constexpr int kThreads = kWavesPerBlock * kWave;  // 128

template <typename WT, int kReps>
__global__ __launch_bounds__(kThreads) void mamba_gated_rmsnorm_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ gate, const WT* __restrict__ w,
    int64_t total_g, int num_groups, int64_t x_s0, int64_t g_s0, int64_t D,
    float eps) {
  constexpr int kGroup = kReps * kWave * kVec;  // 256 * kReps
  const int warp = threadIdx.x / kWave;
  const int lane = threadIdx.x & (kWave - 1);
  const int64_t g = int64_t(blockIdx.x) * kWavesPerBlock + warp;
  if (g >= total_g) return;

  const int64_t t = g / num_groups;
  const int grp = int(g - t * num_groups);
  const int64_t g_col = int64_t(grp) * kGroup;
  const uint16_t* x_row = x + t * x_s0 + g_col;
  const uint16_t* g_row = gate + t * g_s0 + g_col;

  float yf[kReps * kVec];
  float ss = 0.0f;

#pragma unroll
  for (int r = 0; r < kReps; ++r) {
    const int off = (r * kWave + lane) * kVec;
    const uint4 xv = *reinterpret_cast<const uint4*>(x_row + off);
    const uint4 gv = *reinterpret_cast<const uint4*>(g_row + off);
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t gp[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float x0 = bf16_lo(xp[i]);
      const float x1 = bf16_hi(xp[i]);
      const float z0 = bf16_lo(gp[i]);
      const float z1 = bf16_hi(gp[i]);
      const float y0 = x0 * (z0 * triton_sigmoid(z0));
      const float y1 = x1 * (z1 * triton_sigmoid(z1));
      yf[r * kVec + 2 * i] = y0;
      yf[r * kVec + 2 * i + 1] = y1;
      ss = __builtin_fmaf(y0, y0, ss);
      ss = __builtin_fmaf(y1, y1, ss);
    }
  }

  const float inv =
      rsqrtf(group_sum<kWave>(ss) * (1.0f / static_cast<float>(kGroup)) + eps);

  uint16_t* o_row = out + t * D + g_col;
  const WT* w_grp = w + g_col;

#pragma unroll
  for (int r = 0; r < kReps; ++r) {
    const int off = (r * kWave + lane) * kVec;
    float wf[kVec];
    if constexpr (sizeof(WT) == 4) {
      const float4 w0 = *reinterpret_cast<const float4*>(w_grp + off);
      const float4 w1 = *reinterpret_cast<const float4*>(w_grp + off + 4);
      wf[0] = w0.x, wf[1] = w0.y, wf[2] = w0.z, wf[3] = w0.w;
      wf[4] = w1.x, wf[5] = w1.y, wf[6] = w1.z, wf[7] = w1.w;
    } else {
      const uint4 wv = *reinterpret_cast<const uint4*>(w_grp + off);
      const uint32_t wp[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wf[2 * i] = bf16_lo(wp[i]);
        wf[2 * i + 1] = bf16_hi(wp[i]);
      }
    }
    float res[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      res[i] = yf[r * kVec + i] * inv * wf[i];
    }
    const uint4 ov = make_uint4(
        pack_bf16x2(res[0], res[1]), pack_bf16x2(res[2], res[3]),
        pack_bf16x2(res[4], res[5]), pack_bf16x2(res[6], res[7]));
    *reinterpret_cast<uint4*>(o_row + off) = ov;
  }
}

void check_2d_bf16(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 2,
              "mamba_gated_rmsnorm_bf16: ", name, " must be CUDA 2D bf16");
  TORCH_CHECK(t.stride(1) == 1 && t.stride(0) % kVec == 0,
              "mamba_gated_rmsnorm_bf16: ", name,
              " must have stride(1)==1 and stride(0) % 8 == 0");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u,
              "mamba_gated_rmsnorm_bf16: ", name, " must be 16-byte aligned");
}

}  // namespace

torch::Tensor mamba_gated_rmsnorm_bf16(const torch::Tensor& x,
                                       const torch::Tensor& gate,
                                       const torch::Tensor& weight,
                                       int64_t group_size, double eps) {
  check_2d_bf16(x, "x");
  check_2d_bf16(gate, "gate");
  TORCH_CHECK(x.sizes() == gate.sizes(),
              "mamba_gated_rmsnorm_bf16: x/gate shape mismatch");
  TORCH_CHECK(group_size == 256 || group_size == 512 || group_size == 1024,
              "mamba_gated_rmsnorm_bf16: group_size must be 256, 512, or 1024, got ",
              group_size);
  const int64_t T = x.size(0);
  const int64_t D = x.size(1);
  TORCH_CHECK(D > 0 && D % group_size == 0,
              "mamba_gated_rmsnorm_bf16: D (", D,
              ") must be positive multiple of group_size (", group_size, ")");
  const auto wt = weight.scalar_type();
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.dim() == 1 &&
                  weight.size(0) == D &&
                  (wt == at::kBFloat16 || wt == at::kFloat) &&
                  (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15u) == 0u,
              "mamba_gated_rmsnorm_bf16: weight must be contiguous 16B-aligned bf16/fp32 [D]");

  auto out = at::empty({T, D}, x.options());
  if (T == 0) return out;

  const int num_groups = static_cast<int>(D / group_size);
  const int64_t total_g = T * num_groups;
  const c10::cuda::OptionalCUDAGuard guard(device_of(x));
  auto stream = at::hip::getCurrentHIPStream();
  const dim3 grid(static_cast<unsigned>((total_g + kWavesPerBlock - 1) / kWavesPerBlock));
  auto o = reinterpret_cast<uint16_t*>(out.data_ptr());
  auto xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  auto gp = reinterpret_cast<const uint16_t*>(gate.data_ptr());
  const float eps_f = static_cast<float>(eps);

#define LAUNCH_MGRN(WT, REPS)                                               \
  mamba_gated_rmsnorm_kernel<WT, REPS><<<grid, kThreads, 0, stream>>>(      \
      o, xp, gp, reinterpret_cast<const WT*>(weight.data_ptr()), total_g,   \
      num_groups, x.stride(0), gate.stride(0), D, eps_f)

  if (wt == at::kBFloat16) {
    if (group_size == 256) LAUNCH_MGRN(uint16_t, 1);
    else if (group_size == 512) LAUNCH_MGRN(uint16_t, 2);
    else LAUNCH_MGRN(uint16_t, 4);
  } else {
    if (group_size == 256) LAUNCH_MGRN(float, 1);
    else if (group_size == 512) LAUNCH_MGRN(float, 2);
    else LAUNCH_MGRN(float, 4);
  }
#undef LAUNCH_MGRN
  return out;
}

}  // namespace strix
