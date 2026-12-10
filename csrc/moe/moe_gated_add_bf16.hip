// SPDX-License-Identifier: GPL-3.0-only
// MoE shared-expert gated residual combine for gfx1151 (RDNA3.5, wave32):
//   out[t, h] = bf16(routed[t, h] + bf16(bf16(sigmoid(gate_logit[t])) * shared[t, h]))
// Matches PyTorch's `routed + F.sigmoid(gate_logit) * shared` in bf16 bit-for-bit
// while fusing sigmoid, broadcast multiply, and residual add into a single pass.
// `out` may alias `routed` for zero-copy in-place accumulation.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float round_bf16_f32(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}

__device__ __forceinline__ uint16_t pack_bf16_scalar(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}

__device__ __forceinline__ void unpack8(uint4 w, float (&v)[8]) {
  v[0] = bf16_lo(w.x);
  v[1] = bf16_hi(w.x);
  v[2] = bf16_lo(w.y);
  v[3] = bf16_hi(w.y);
  v[4] = bf16_lo(w.z);
  v[5] = bf16_hi(w.z);
  v[6] = bf16_lo(w.w);
  v[7] = bf16_hi(w.w);
}

__device__ __forceinline__ uint4 pack8(const float (&v)[8]) {
  return make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]),
                    pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
}

__device__ __forceinline__ float sigmoid_bf16(float g) {
  const float s = __fdiv_rn(1.0f, __fadd_rn(1.0f, ::expf(-g)));
  return round_bf16_f32(s);
}

// Note: `out` may alias `routed` (or `shared`) for in-place accumulation, so
// none of `out`, `routed`, `shared` are marked __restrict__. Each thread loads
// its elements into registers before storing to `out`.
template <bool kGateIsF32>
__global__ __launch_bounds__(256) void moe_gated_add_vec8_kernel(
    uint16_t* out, int64_t out_stride, const uint16_t* routed,
    int64_t routed_stride, const uint16_t* shared, int64_t shared_stride,
    const void* __restrict__ gate_logit, int64_t gate_stride, int64_t hidden) {
  const int64_t row = blockIdx.x;
  const float g =
      kGateIsF32
          ? reinterpret_cast<const float*>(gate_logit)[row * gate_stride]
          : bf16_to_f32(
                reinterpret_cast<const uint16_t*>(gate_logit)[row * gate_stride]);
  const float sig = kGateIsF32 ? __fdiv_rn(1.0f, __fadd_rn(1.0f, ::expf(-g)))
                               : sigmoid_bf16(g);

  uint16_t* o_row = out + row * out_stride;
  const uint16_t* r_row = routed + row * routed_stride;
  const uint16_t* s_row = shared + row * shared_stride;

  const int64_t step = static_cast<int64_t>(blockDim.x) * 8;
  for (int64_t col = static_cast<int64_t>(threadIdx.x) * 8; col < hidden;
       col += step) {
    float rv[8], sv[8], ov[8];
    unpack8(*reinterpret_cast<const uint4*>(r_row + col), rv);
    unpack8(*reinterpret_cast<const uint4*>(s_row + col), sv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float prod = round_bf16_f32(__fmul_rn(sig, sv[i]));
      ov[i] = __fadd_rn(rv[i], prod);
    }
    *reinterpret_cast<uint4*>(o_row + col) = pack8(ov);
  }
}

template <bool kGateIsF32>
__global__ __launch_bounds__(256) void moe_gated_add_scalar_kernel(
    uint16_t* out, int64_t out_stride, const uint16_t* routed,
    int64_t routed_stride, const uint16_t* shared, int64_t shared_stride,
    const void* __restrict__ gate_logit, int64_t gate_stride, int64_t hidden) {
  const int64_t row = blockIdx.x;
  const float g =
      kGateIsF32
          ? reinterpret_cast<const float*>(gate_logit)[row * gate_stride]
          : bf16_to_f32(
                reinterpret_cast<const uint16_t*>(gate_logit)[row * gate_stride]);
  const float sig = kGateIsF32 ? __fdiv_rn(1.0f, __fadd_rn(1.0f, ::expf(-g)))
                               : sigmoid_bf16(g);

  uint16_t* o_row = out + row * out_stride;
  const uint16_t* r_row = routed + row * routed_stride;
  const uint16_t* s_row = shared + row * shared_stride;

  for (int64_t col = threadIdx.x; col < hidden; col += blockDim.x) {
    const float r = bf16_to_f32(r_row[col]);
    const float s = bf16_to_f32(s_row[col]);
    const float prod = round_bf16_f32(__fmul_rn(sig, s));
    o_row[col] = pack_bf16_scalar(__fadd_rn(r, prod));
  }
}

void check_bf16_2d_unit(const torch::Tensor& t, int64_t rows, int64_t cols,
                        const char* what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 2 &&
                  t.size(0) == rows && t.size(1) == cols && t.stride(1) == 1,
              "moe_gated_add_bf16: ", what, " must be CUDA bf16 [", rows, ", ",
              cols, "] with unit column stride");
}

}  // namespace

void moe_gated_add_bf16(torch::Tensor& out, const torch::Tensor& routed,
                        const torch::Tensor& shared,
                        const torch::Tensor& gate_logit) {
  TORCH_CHECK(routed.dim() == 2,
              "moe_gated_add_bf16: routed must be 2D [tokens, hidden]");
  const int64_t rows = routed.size(0);
  const int64_t hidden = routed.size(1);
  check_bf16_2d_unit(routed, rows, hidden, "routed");
  check_bf16_2d_unit(out, rows, hidden, "out");
  check_bf16_2d_unit(shared, rows, hidden, "shared");
  TORCH_CHECK(out.device() == routed.device() &&
                  shared.device() == routed.device() &&
                  gate_logit.device() == routed.device(),
              "moe_gated_add_bf16: all tensors must be on the same device");
  TORCH_CHECK(gate_logit.is_cuda() &&
                  (gate_logit.scalar_type() == at::kBFloat16 ||
                   gate_logit.scalar_type() == at::kFloat),
              "moe_gated_add_bf16: gate_logit must be CUDA bf16 or fp32");
  TORCH_CHECK((gate_logit.dim() == 1 && gate_logit.size(0) == rows) ||
                  (gate_logit.dim() == 2 && gate_logit.size(0) == rows &&
                   gate_logit.size(1) == 1),
              "moe_gated_add_bf16: gate_logit must have shape [", rows,
              "] or [", rows, ", 1]");

  if (rows == 0 || hidden == 0) return;
  TORCH_CHECK(rows < (int64_t(1) << 31),
              "moe_gated_add_bf16: at most 2^31 - 1 rows");

  const c10::DeviceGuard device_guard(routed.device());
  const hipStream_t stream = at::hip::getCurrentHIPStream();

  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  const auto* rp = reinterpret_cast<const uint16_t*>(routed.data_ptr());
  const auto* sp = reinterpret_cast<const uint16_t*>(shared.data_ptr());
  const void* gp = gate_logit.data_ptr();
  const int64_t o_stride = out.stride(0);
  const int64_t r_stride = routed.stride(0);
  const int64_t s_stride = shared.stride(0);
  const int64_t g_stride = gate_logit.stride(0);
  const bool gate_f32 = gate_logit.scalar_type() == at::kFloat;

  const bool vec8_ok =
      (hidden % 8 == 0) &&
      (rows <= 1 || (o_stride % 8 == 0 && r_stride % 8 == 0 &&
                     s_stride % 8 == 0)) &&
      (reinterpret_cast<uintptr_t>(op) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(rp) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(sp) % 16 == 0);

  const dim3 grid(static_cast<uint32_t>(rows));
  if (vec8_ok) {
    const int64_t vecs = hidden / 8;
    const int threads = static_cast<int>(
        std::min<int64_t>(256, ((vecs + kWave - 1) / kWave) * kWave));
    if (gate_f32) {
      moe_gated_add_vec8_kernel<true><<<grid, threads, 0, stream>>>(
          op, o_stride, rp, r_stride, sp, s_stride, gp, g_stride, hidden);
    } else {
      moe_gated_add_vec8_kernel<false><<<grid, threads, 0, stream>>>(
          op, o_stride, rp, r_stride, sp, s_stride, gp, g_stride, hidden);
    }
  } else {
    const int threads = static_cast<int>(
        std::min<int64_t>(256, ((hidden + kWave - 1) / kWave) * kWave));
    if (gate_f32) {
      moe_gated_add_scalar_kernel<true><<<grid, threads, 0, stream>>>(
          op, o_stride, rp, r_stride, sp, s_stride, gp, g_stride, hidden);
    } else {
      moe_gated_add_scalar_kernel<false><<<grid, threads, 0, stream>>>(
          op, o_stride, rp, r_stride, sp, s_stride, gp, g_stride, hidden);
    }
  }
}

}  // namespace strix
