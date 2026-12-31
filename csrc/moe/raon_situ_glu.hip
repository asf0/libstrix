// SPDX-License-Identifier: GPL-3.0-only
// Raon-1-mini SiTU-GLU of interleaved (gate, up) column pairs, [R, 2I] bf16 ->
// [R, I] bf16, on the compressed-tensors prefill path (M > 64 tokens) between
// the fork's Triton W4A16 grouped GEMMs. Bit for bit the fork's eager fp32
// situ_glu_interleaved (vllm/models/raon1_mini/amd/ops/moe.py):
//   pairs = gate_up.view(R, -1, 2).float(); g, u = pairs[..., 0], pairs[..., 1]
//   act = (gate_beta * tanh(g / gate_beta) * sigmoid(g)) * (value_beta * tanh(u / value_beta))
//   return act.to(bf16)
// Every fp32 operation rounds on its own — no FMA contraction (__fmul_rn /
// __fadd_rn) — tanh and exp are the ROCm device library's tanhf / expf, the
// same functions eager PyTorch's fp32 tanh / sigmoid kernels call, sigmoid is
// 1 / (1 + expf(-g)) with the add and the divide each rounded, and the single
// output rounding is round-to-nearest-even bf16 (round_bf16_hi).
//
// The two cap divisions follow eager PyTorch's tensor / python-scalar
// semantics exactly: torch computes them as a multiplication by the
// reciprocal rounded from double precision (verified bitwise: t / s is
// bit-identical to t * float(1.0 / s), and differs from true division on ~27%
// of scalars), so the host passes float(1.0 / cap) and the kernel multiplies.
// The sigmoid's own 1 / (1 + expf(-g)) is a true (correctly rounded) division,
// as in eager torch.
// One 4-byte load per output element (the interleaved gate / up pair: output
// element idx reads input elements 2*idx, 2*idx+1) and one bf16 store; the
// grid is (ceil(elements / 256),) from the element count only, so the launch
// is CUDA-graph capture safe. Replaces the fork's eager fp32 pointwise chain
// (aten div / tanh / sigmoid / mul / cast kernels over [R, 2I] fp32
// intermediates) on the CT prefill path; STRIX_DISABLE=raon1_ct_prefill_hip
// keeps the eager chain.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kSituThreads = 256;

__global__ __launch_bounds__(kSituThreads) void situ_glu_interleaved_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ gate_up,
    float gate_beta, float value_beta, float recip_gate, float recip_value,
    uint32_t total) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  // Output element idx reads input elements 2*idx (gate) and 2*idx+1 (up):
  // one aligned 4-byte load holds the interleaved pair.
  const uint32_t pr =
      *reinterpret_cast<const uint32_t*>(gate_up + 2 * static_cast<int64_t>(idx));
  const float g = bf16_lo(pr);
  const float u = bf16_hi(pr);
  // Eager torch computes g / gate_beta as g * float(1.0 / gate_beta) (scalar
  // division is a reciprocal multiply); the sigmoid's own division is true.
  const float t1 = tanhf(__fmul_rn(g, recip_gate));
  const float s1 = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)));
  const float left = __fmul_rn(__fmul_rn(gate_beta, t1), s1);
  const float t2 = tanhf(__fmul_rn(u, recip_value));
  const float right = __fmul_rn(value_beta, t2);
  out[idx] = static_cast<uint16_t>(round_bf16_hi(__fmul_rn(left, right)) >> 16);
}

}  // namespace

void raon_situ_glu_interleaved(torch::Tensor& out, const torch::Tensor& gate_up,
                               double gate_beta, double value_beta) {
  TORCH_CHECK(gate_up.is_cuda() && out.is_cuda(), "gate_up / out must be CUDA tensors");
  TORCH_CHECK(gate_up.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
              "gate_up / out must be bf16");
  TORCH_CHECK(gate_up.dim() == 2 && out.dim() == 2, "gate_up / out must be 2-D");
  TORCH_CHECK(gate_up.is_contiguous() && out.is_contiguous(),
              "gate_up / out must be contiguous");
  const int64_t rows = gate_up.size(0);
  const int64_t cols2 = gate_up.size(1);
  TORCH_CHECK(cols2 > 0 && cols2 % 2 == 0, "gate_up must have a positive even column count");
  const int64_t cols = cols2 / 2;
  TORCH_CHECK(out.size(0) == rows && out.size(1) == cols,
              "out must be [gate_up.rows, gate_up.cols / 2]");
  TORCH_CHECK(!out.is_alias_of(gate_up), "out must not alias gate_up");
  TORCH_CHECK(gate_beta > 0.0 && value_beta > 0.0, "the SiTU caps must be positive");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(gate_up.data_ptr()) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 2 == 0,
              "gate_up / out: bad alignment");
  const int64_t total = rows * cols;
  TORCH_CHECK(total >= 0 && total < (int64_t)1 << 31, "too many elements");
  if (total == 0) return;
  const c10::cuda::OptionalCUDAGuard guard(device_of(gate_up));
  auto stream = at::hip::getCurrentHIPStream();
  const uint32_t n = static_cast<uint32_t>(total);
  const uint32_t blocks = (n + kSituThreads - 1) / kSituThreads;
  // Eager torch's scalar division is a multiply by float(1.0 / cap) — the
  // reciprocal taken in double precision and rounded to fp32 (see header).
  const float recip_gate = static_cast<float>(1.0 / gate_beta);
  const float recip_value = static_cast<float>(1.0 / value_beta);
  situ_glu_interleaved_kernel<<<blocks, kSituThreads, 0, stream>>>(
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      reinterpret_cast<const uint16_t*>(gate_up.data_ptr()),
      static_cast<float>(gate_beta), static_cast<float>(value_beta),
      recip_gate, recip_value, n);
}

}  // namespace strix
