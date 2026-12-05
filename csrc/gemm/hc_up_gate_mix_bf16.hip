// SPDX-License-Identifier: GPL-3.0-only
// Qwen3.8-Flash-Next / Qwen4-35B-A3B hyper-connection mix: the
// input_mix_weight_up GEMM fused with hc_gate_mix (kernel in hc_up_gate_mix.h).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "hc_up_gate_mix.h"

namespace strix {

using hc_ugm::kBK;
using hc_ugm::kHC;

// x: [M, 4C] bf16 (the normed multi-stream state), a: [M, K] bf16 (the
// silu'd low-rank projection), w: [4C, K] bf16 (input_mix_weight_up);
// y: [M, C]. Rows of a, w, x and y need 16-byte alignment, K % 64 == 0.
void hc_up_gate_mix_bf16(torch::Tensor& y, const torch::Tensor& x,
                         const torch::Tensor& a, const torch::Tensor& w) {
  TORCH_CHECK(y.scalar_type() == at::kBFloat16 && x.scalar_type() == at::kBFloat16 &&
                  a.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16,
              "hc_up_gate_mix_bf16: bf16 tensors");
  TORCH_CHECK(y.dim() == 2 && x.dim() == 2 && a.dim() == 2 && w.dim() == 2, "2-D tensors");
  TORCH_CHECK(y.stride(1) == 1 && x.stride(1) == 1 && a.stride(1) == 1 && w.stride(1) == 1,
              "contiguous last dims");
  const int64_t rows = x.size(0), k = a.size(1), cols = y.size(1);
  TORCH_CHECK(x.size(1) == kHC * cols && w.size(0) == kHC * cols && w.size(1) == k &&
                  a.size(0) == rows && y.size(0) == rows,
              "shapes: x [M, 4C], a [M, K], w [4C, K], y [M, C]");
  TORCH_CHECK(k % kBK == 0, "K must be a multiple of ", kBK);
  TORCH_CHECK(a.stride(0) % 8 == 0 && w.stride(0) % 8 == 0, "16-byte aligned a / w rows");
  if (rows == 0) return;
  hc_ugm::launch<false>(at::hip::getCurrentHIPStream(),
                        reinterpret_cast<uint16_t*>(y.data_ptr()),
                        reinterpret_cast<const uint16_t*>(a.data_ptr()),
                        reinterpret_cast<const uint16_t*>(w.data_ptr()),
                        reinterpret_cast<const uint16_t*>(x.data_ptr()), nullptr, nullptr,
                        rows, int(k), int(cols), a.stride(0), w.stride(0), x.stride(0),
                        y.stride(0));
}

}  // namespace strix
