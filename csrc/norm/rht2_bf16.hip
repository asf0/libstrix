// SPDX-License-Identifier: GPL-3.0-only
// Fused 2-pass randomized block-128 Walsh-Hadamard transform (RHT2) along the
// last dimension of a contiguous 2-D [R, D] bfloat16 tensor (128 <= D <= 8192,
// D % 128 == 0):
//
//   Q = diag(s1) @ H128 @ P(D/128, 128) @ diag(s2) @ H128
//
// where H128 is the orthogonal 128-point Walsh-Hadamard matrix, P transposes
// the (D/128, 128) block layout to mix across every 128-element block, and
// s1, s2 are deterministic +/-1 sign vectors. Q^T Q = I exactly, so
// (x @ Q) @ (W @ Q)^T = x @ W^T while spreading massive single-channel outliers
// (e.g. Cascade-3's ~48x residual outliers) and non-negative ReLU^2 DC spikes
// uniformly across all D channels before per-row INT8 NPU quantization.
//
// Single CTA per row (4 wave32 = 128 threads), FP32 LDS transpose buffer
// (zero intermediate BF16 rounding between passes), single DRAM read + write,
// CUDA-graph capture safe.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kRht2Waves = 4;
constexpr int kRht2Threads = kRht2Waves * kWave;
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr uint32_t kSeed1 = 0x9e3779b9u;
constexpr uint32_t kSeed2 = 0x7f4a7c15u;

__device__ __forceinline__ float rht_sign(uint32_t idx, uint32_t seed) {
  uint32_t h = idx ^ seed;
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  return (h & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void h128_wave(float& v0, float& v1, float& v2,
                                          float& v3, int lane) {
  {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0;
    v1 = a1;
    v2 = a2;
    v3 = a3;
  }
  {
    const float b0 = v0 + v2, b2 = v0 - v2;
    const float b1 = v1 + v3, b3 = v1 - v3;
    v0 = b0;
    v1 = b1;
    v2 = b2;
    v3 = b3;
  }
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
}

__global__ __launch_bounds__(kRht2Threads) void rht2_bf16_kernel(
    const uint32_t* __restrict__ x, uint32_t* __restrict__ out, int D) {
  extern __shared__ float s_buf[];
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  const int B = D >> 7;  // D / 128
  const int64_t row_u2 = row * (int64_t(D) >> 2);
  const uint2* x_row = reinterpret_cast<const uint2*>(x) + row_u2;
  uint2* o_row = reinterpret_cast<uint2*>(out) + row_u2;

  // Pass 1: s1 * x -> H128 -> transpose (b, j) -> j * B + b into FP32 LDS.
  for (int b = wave; b < B; b += kRht2Waves) {
    const uint2 raw = x_row[b * kWave + lane];
    const uint32_t c0 = uint32_t(b * 128 + lane * 4);
    float v0 = bf16_lo(raw.x) * rht_sign(c0 + 0u, kSeed1);
    float v1 = bf16_hi(raw.x) * rht_sign(c0 + 1u, kSeed1);
    float v2 = bf16_lo(raw.y) * rht_sign(c0 + 2u, kSeed1);
    float v3 = bf16_hi(raw.y) * rht_sign(c0 + 3u, kSeed1);
    h128_wave(v0, v1, v2, v3, lane);
    const int j0 = lane * 4;
    s_buf[(j0 + 0) * B + b] = v0;
    s_buf[(j0 + 1) * B + b] = v1;
    s_buf[(j0 + 2) * B + b] = v2;
    s_buf[(j0 + 3) * B + b] = v3;
  }
  barrier();

  // Pass 2: contiguous 128-element chunks from LDS -> s2 -> H128 -> bf16 out.
  for (int c = wave; c < B; c += kRht2Waves) {
    const int off = c * 128 + lane * 4;
    float v0 = s_buf[off + 0] * rht_sign(uint32_t(off + 0), kSeed2);
    float v1 = s_buf[off + 1] * rht_sign(uint32_t(off + 1), kSeed2);
    float v2 = s_buf[off + 2] * rht_sign(uint32_t(off + 2), kSeed2);
    float v3 = s_buf[off + 3] * rht_sign(uint32_t(off + 3), kSeed2);
    h128_wave(v0, v1, v2, v3, lane);
    o_row[c * kWave + lane] =
        make_uint2(pack_bf16x2(v0, v1), pack_bf16x2(v2, v3));
  }
}

}  // namespace

void rht2_bf16(const torch::Tensor& x, torch::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && out.is_cuda(),
              "rht2_bf16: tensors must be on CUDA/HIP");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16,
              "rht2_bf16: x and out must be bfloat16");
  TORCH_CHECK(x.dim() == 2 && out.sizes() == x.sizes(),
              "rht2_bf16: x and out must be 2-D with identical shape");
  const int64_t r = x.size(0), d = x.size(1);
  TORCH_CHECK(d >= 128 && d <= 8192 && d % 128 == 0,
              "rht2_bf16: D must be a multiple of 128 in [128, 8192], got ", d);
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous(),
              "rht2_bf16: x and out must be contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0,
              "rht2_bf16: x and out must be 8-byte aligned");
  if (r == 0) return;

  const c10::cuda::OptionalCUDAGuard guard(device_of(x));
  auto stream = at::hip::getCurrentHIPStream();
  const size_t smem = static_cast<size_t>(d) * sizeof(float);
  hipLaunchKernelGGL(
      rht2_bf16_kernel, dim3(static_cast<unsigned int>(r)), dim3(kRht2Threads),
      smem, stream, reinterpret_cast<const uint32_t*>(x.data_ptr()),
      reinterpret_cast<uint32_t*>(out.data_ptr()), static_cast<int>(d));
}

}  // namespace strix
