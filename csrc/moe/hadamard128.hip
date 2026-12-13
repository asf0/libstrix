// SPDX-License-Identifier: GPL-3.0-only
// 128-point orthogonal Walsh-Hadamard transform along the last dimension of a
// contiguous 2-D [R, D] bfloat16 tensor (D % 128 == 0). Each wave32 owns one
// 128-element chunk (4 values per lane, 2 intra-lane butterflies + 5 wave-level
// DPP/swizzle/permlanex16 butterflies, normalized by 1 / sqrt(128)).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kH128WavesPerBlock = 8;
constexpr float kInvSqrt128 = 0.08838834764831845f;

__global__ __launch_bounds__(kH128WavesPerBlock* kWave) void hadamard128_bf16_kernel(
    const uint32_t* __restrict__ x, uint32_t* __restrict__ out, int64_t chunks) {
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  const int64_t cid = int64_t(blockIdx.x) * kH128WavesPerBlock + wave;
  if (cid >= chunks) return;

  // Each chunk is 128 bf16 values = 64 uint32_t = 32 uint2 (4 bf16 per lane).
  const int64_t off = cid * kWave + lane;
  const uint2 w = reinterpret_cast<const uint2*>(x)[off];
  float v0 = bf16_lo(w.x);
  float v1 = bf16_hi(w.x);
  float v2 = bf16_lo(w.y);
  float v3 = bf16_hi(w.y);

  // Stage 0: stride 1 inside the lane's 4-element vector.
  {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0;
    v1 = a1;
    v2 = a2;
    v3 = a3;
  }
  // Stage 1: stride 2 inside the lane's 4-element vector.
  {
    const float b0 = v0 + v2, b2 = v0 - v2;
    const float b1 = v1 + v3, b3 = v1 - v3;
    v0 = b0;
    v1 = b1;
    v2 = b2;
    v3 = b3;
  }
  // Stages 2..6: strides 4, 8, 16, 32, 64 across the 32 lanes (masks 1, 2, 4, 8, 16).
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = xor_shuffle_f32(v0, mask);
    const float p1 = xor_shuffle_f32(v1, mask);
    const float p2 = xor_shuffle_f32(v2, mask);
    const float p3 = xor_shuffle_f32(v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }

  v0 *= kInvSqrt128;
  v1 *= kInvSqrt128;
  v2 *= kInvSqrt128;
  v3 *= kInvSqrt128;
  reinterpret_cast<uint2*>(out)[off] =
      make_uint2(pack_bf16x2(v0, v1), pack_bf16x2(v2, v3));
}

}  // namespace

void hadamard128(const torch::Tensor& x, torch::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && out.is_cuda(), "hadamard128: tensors must be on CUDA/HIP");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
              "hadamard128: x and out must be bfloat16");
  TORCH_CHECK(x.dim() == 2 && out.sizes() == x.sizes(),
              "hadamard128: x and out must be 2-D with identical shape");
  const int64_t r = x.size(0), d = x.size(1);
  TORCH_CHECK(d % 128 == 0, "hadamard128: D must be a multiple of 128, got ", d);
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous(),
              "hadamard128: x and out must be contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0,
              "hadamard128: x and out must be 8-byte aligned");
  if (r == 0 || d == 0) return;

  const int64_t chunks = r * (d / 128);
  const dim3 grid(static_cast<unsigned int>((chunks + kH128WavesPerBlock - 1) / kH128WavesPerBlock));
  auto stream = at::hip::getCurrentHIPStream();
  hipLaunchKernelGGL(hadamard128_bf16_kernel, grid, dim3(kH128WavesPerBlock * kWave), 0, stream,
                     reinterpret_cast<const uint32_t*>(x.data_ptr()),
                     reinterpret_cast<uint32_t*>(out.data_ptr()), chunks);
}

}  // namespace strix
