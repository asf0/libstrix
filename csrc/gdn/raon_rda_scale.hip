// SPDX-License-Identifier: GPL-3.0-only
// The Raon-1-mini RDA write gate as a value scale, bit for bit the Triton
// kernels of strix_vllm/raon1_mini_kernels.py (`_rda_value_scale_kernel`,
// `_rda_scale_v_kernel`, the fallback):
//   raon_rda_value_scale: out [T, H] fp32 = exp(ls(b + w) - ls(b)) of the bf16
//     column slices beta_raw, w_raw [T, H] (rows strided), ls(x) = min(x, 0) -
//     log1p(exp(-|x|)) in fp32 (torch's logsigmoid; sigmoid(b + w) /
//     sigmoid(b));
//   raon_rda_scale_v: out [T, heads * D] bf16 = bf16(f32(v) * scale[t, head])
//     of v [T, heads * D] bf16 (rows strided), rounded once.
// exp is triton_expf (Triton's lowering of llvm.exp.f32); log1p is the
// device library Triton links (its ocml, a double-float log with an f64
// frexp), transcribed op for op from the kernel's LLVM IR, products left to
// fuse into the adds after them as Triton's fp fusion fuses them.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"
#include "raon_rda_common.h"

namespace strix {
namespace {

__global__ __launch_bounds__(64) void raon_rda_value_scale_kernel(
    float* __restrict__ out, const uint16_t* __restrict__ b, int64_t ldb,
    const uint16_t* __restrict__ w, int64_t ldw, int H) {
  const int64_t t = blockIdx.x;
  for (int c = threadIdx.x; c < H; c += blockDim.x) {
    const float bv = __uint_as_float(uint32_t(b[t * ldb + c]) << 16);
    const float wv = __uint_as_float(uint32_t(w[t * ldw + c]) << 16);
    out[t * H + c] = rda_value_scale_f32(bv, wv);
  }
}

// One thread per 8 bf16 of a row (D % 8 == 0, rows 16-byte aligned).
__global__ __launch_bounds__(256) void raon_rda_scale_v_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ v, int64_t ldv,
    const float* __restrict__ scale, int64_t lds, int width, int D, int64_t n8) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  const int per_row = width / 8;
  const int64_t t = i / per_row;
  const int c = int(i - t * per_row) * 8;
  const float s = scale[t * lds + c / D];
  const uint4 x = *reinterpret_cast<const uint4*>(v + t * ldv + c);
  const uint32_t in[4] = {x.x, x.y, x.z, x.w};
  uint32_t o[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float lo = __uint_as_float(in[j] << 16) * s;
    const float hi = __uint_as_float(in[j] & 0xffff0000u) * s;
    const uint32_t l = lo != lo ? 0x7fc0u : round_bf16_hi(lo) >> 16;
    const uint32_t h = hi != hi ? 0x7fc0u : round_bf16_hi(hi) >> 16;
    o[j] = l | (h << 16);
  }
  *reinterpret_cast<uint4*>(out + t * int64_t(width) + c) = make_uint4(o[0], o[1], o[2], o[3]);
}

bool rda_bf16_rows(const torch::Tensor& t) {
  return t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.stride(1) == 1;
}

}  // namespace

void raon_rda_value_scale(torch::Tensor& out, const torch::Tensor& beta_raw,
                          const torch::Tensor& w_raw) {
  TORCH_CHECK(rda_bf16_rows(beta_raw) && rda_bf16_rows(w_raw) &&
                  w_raw.sizes() == beta_raw.sizes(),
              "beta_raw, w_raw: bf16 [T, H] with unit column stride");
  const int64_t T = beta_raw.size(0), H = beta_raw.size(1);
  TORCH_CHECK(out.scalar_type() == at::kFloat && out.is_contiguous() && out.dim() == 2 &&
                  out.size(0) == T && out.size(1) == H,
              "out: contiguous fp32 [T, H]");
  if (T == 0 || H == 0) return;
  const c10::cuda::OptionalCUDAGuard guard(device_of(beta_raw));
  hipLaunchKernelGGL(raon_rda_value_scale_kernel, dim3(unsigned(T)), dim3(64), 0,
                     at::hip::getCurrentHIPStream(), out.data_ptr<float>(),
                     reinterpret_cast<const uint16_t*>(beta_raw.data_ptr()), beta_raw.stride(0),
                     reinterpret_cast<const uint16_t*>(w_raw.data_ptr()), w_raw.stride(0),
                     int(H));
}

void raon_rda_scale_v(torch::Tensor& out, const torch::Tensor& v, const torch::Tensor& scale,
                      int64_t head_dim) {
  TORCH_CHECK(rda_bf16_rows(v) && v.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0,
              "v: bf16 [T, heads * D] with 16-byte aligned rows");
  const int64_t T = v.size(0), width = v.size(1);
  TORCH_CHECK(head_dim > 0 && head_dim % 8 == 0 && width % head_dim == 0,
              "head_dim: a multiple of 8 dividing the row");
  TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.dim() == 2 && scale.stride(1) == 1 &&
                  scale.size(0) == T && scale.size(1) == width / head_dim,
              "scale: fp32 [T, heads]");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                  out.sizes() == v.sizes() &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
              "out: contiguous bf16 like v, 16-byte aligned");
  const int64_t n8 = T * width / 8;
  if (n8 == 0) return;
  const c10::cuda::OptionalCUDAGuard guard(device_of(v));
  hipLaunchKernelGGL(raon_rda_scale_v_kernel, dim3(unsigned((n8 + 255) / 256)), dim3(256), 0,
                     at::hip::getCurrentHIPStream(),
                     reinterpret_cast<uint16_t*>(out.data_ptr()),
                     reinterpret_cast<const uint16_t*>(v.data_ptr()), v.stride(0),
                     scale.data_ptr<float>(), scale.stride(0), int(width), int(head_dim), n8);
}

}  // namespace strix
