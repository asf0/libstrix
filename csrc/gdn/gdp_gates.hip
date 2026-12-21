// SPDX-License-Identifier: GPL-3.0-only
// Wave32 HIP kernel for the gate pair of Mistral 5's MistralGDPAttention
// (NemoChonk-Nano-95B-A7B-Preview): the log decay `g` and the Householder
// sigmoid strengths `beta` every GDP layer derives from its packed gate
// logits, `MistralGDPAttention._gates` in
// vllm/models/mistral/mistral_large5/amd/gdp.py.
//
// The fork splits gate_logits [T, HV + HV * H] into decay [T, HV] and
// beta_logits [T, HV, H] and then runs the elementwise chain of
// `compute_log_decay` plus a sigmoid over five separate ATen kernels, each
// reading and writing fp32 rows and materializing a [T, HV, H] temporary.
// One thread per (token, v head) does a whole row here, in the fp32 the
// reference arithmetic is done in:
//   x = decay[t, h] + dt_bias[h]
//   sp = x > 20 ? x : log1p(exp(x))          F.softplus(decay, beta=1, threshold=20)
//   g[t, h] = -exp(a_log[h]) * sp            clamped up to decay_lower_bound
//   beta[t, h, u] = sigmoid(beta_logits[t, h, u])   (u < H, fp32 sigmoid)
//
// The kernel reads gate_logits through its strides: the model hands over a
// slice of one fused gate_up projection, so only stride(1) == 1 is required
// and the row stride may be any value. `a_log` and `dt_bias` are the layer's
// parameters ([HV], fp32 in the checkpoint, bf16/fp16 accepted) and are
// widened to fp32 here.
//
// No LDS, no barriers and no host synchronization: the grid and the block
// size depend only on the tensor shapes, so the launch is CUDA-graph capture
// safe.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>
#include <tuple>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kThreads = 256;  // 8 wave32

// The dtypes a_log / dt_bias may hold (the layer's parameters, read once per
// thread: 0 = fp32, 1 = bf16, 2 = fp16).
constexpr int kF32 = 0, kBF16 = 1, kFP16 = 2;

struct F32Tag {};
struct BF16Tag {};
struct FP16Tag {};

template <typename Tag>
__device__ __forceinline__ const void* gate_row(const void* base, int64_t off);

template <>
__device__ __forceinline__ const void* gate_row<F32Tag>(const void* base, int64_t off) {
  return static_cast<const float*>(base) + off;
}
template <>
__device__ __forceinline__ const void* gate_row<BF16Tag>(const void* base, int64_t off) {
  return static_cast<const uint16_t*>(base) + off;
}
template <>
__device__ __forceinline__ const void* gate_row<FP16Tag>(const void* base, int64_t off) {
  return static_cast<const _Float16*>(base) + off;
}

template <typename Tag>
__device__ __forceinline__ float gate_at(const void* row, int i);

template <>
__device__ __forceinline__ float gate_at<F32Tag>(const void* row, int i) {
  return static_cast<const float*>(row)[i];
}
template <>
__device__ __forceinline__ float gate_at<BF16Tag>(const void* row, int i) {
  return bf16_lo(static_cast<const uint16_t*>(row)[i]);
}
template <>
__device__ __forceinline__ float gate_at<FP16Tag>(const void* row, int i) {
  return static_cast<float>(static_cast<const _Float16*>(row)[i]);
}

// a_log[h] / dt_bias[h] in fp32; `kind` is wave-uniform (one layer's dtype).
__device__ __forceinline__ float param_at(const void* p, int kind, int64_t i) {
  if (kind == kF32) return static_cast<const float*>(p)[i];
  if (kind == kBF16) return bf16_lo(static_cast<const uint16_t*>(p)[i]);
  return static_cast<float>(static_cast<const _Float16*>(p)[i]);
}

struct GdpGatesArgs {
  const void* gate;    // [tokens, HV + HV * H] bf16 / fp16 / fp32, stride(gate_s0, 1)
  int64_t gate_s0;     // gate_logits.stride(0)
  const void* a_log;   // [HV]
  const void* dt_bias;  // [HV]
  float* g;            // [tokens, HV] fp32, contiguous
  float* beta;         // [tokens, HV, H] fp32, contiguous
  int64_t rows;        // tokens * HV: the threads that do work
  int hv;              // HV, v heads per token
  int hh;              // H, Householder updates per v head
  int a_kind;          // a_log's dtype (kF32 / kBF16 / kFP16)
  int dt_kind;         // dt_bias's dtype
  int has_lb;          // decay_lower_bound given
  float lb;
};

template <typename Tag>
__global__ __launch_bounds__(kThreads) void gdp_gates_kernel(const GdpGatesArgs p) {
  const int64_t idx = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (idx >= p.rows) return;
  const int h = static_cast<int>(idx % p.hv);
  const int64_t t = idx / p.hv;

  // Row t's decay columns first, then its H beta logits per v head.
  const void* const row = gate_row<Tag>(p.gate, t * p.gate_s0);
  const float x = gate_at<Tag>(row, h) + param_at(p.dt_bias, p.dt_kind, h);
  const float sp = x > 20.0f ? x : log1pf(expf(x));
  float val = -expf(param_at(p.a_log, p.a_kind, h)) * sp;
  if (p.has_lb) val = fmaxf(val, p.lb);
  p.g[idx] = val;

  float* const b = p.beta + idx * p.hh;
  for (int u = 0; u < p.hh; ++u)
    b[u] = 1.0f / (1.0f + expf(-gate_at<Tag>(row, p.hv + h * p.hh + u)));
}

int param_kind(at::ScalarType t) {
  if (t == at::kFloat) return kF32;
  if (t == at::kBFloat16) return kBF16;
  if (t == at::kHalf) return kFP16;
  TORCH_CHECK(false, "gdp_gates: a_log / dt_bias must be fp32, bf16 or fp16");
  return kF32;
}

}  // namespace

// The GDP gates of one forward: gate_logits [tokens, HV + HV * H] (bf16 / fp16
// / fp32, stride(1) == 1, any row stride) plus a_log / dt_bias [HV] (fp32 /
// bf16 / fp16) give g [tokens, HV] fp32 and beta [tokens, HV, H] fp32, both
// contiguous: g = -exp(a_log) * softplus(decay + dt_bias) (clamped up to
// decay_lower_bound when given) and beta = sigmoid(beta_logits), as
// compute_log_decay + _gates compute them in fp32.
std::tuple<torch::Tensor, torch::Tensor> gdp_gates(
    const torch::Tensor& gate_logits, const torch::Tensor& a_log,
    const torch::Tensor& dt_bias, int64_t num_v_heads,
    int64_t num_householder, std::optional<double> decay_lower_bound) {
  using at::ScalarType;
  TORCH_CHECK(gate_logits.is_cuda() && a_log.is_cuda() && dt_bias.is_cuda(),
              "gdp_gates requires CUDA/HIP tensors");
  const auto gdt = gate_logits.scalar_type();
  TORCH_CHECK(gdt == ScalarType::Float || gdt == ScalarType::BFloat16 ||
                  gdt == ScalarType::Half,
              "gate_logits must be fp32, bf16 or fp16");
  TORCH_CHECK(gate_logits.dim() == 2 && gate_logits.stride(1) == 1,
              "gate_logits must be [tokens, HV + HV * H] with stride(1)==1");
  const int64_t tokens = gate_logits.size(0), HV = num_v_heads,
                H = num_householder;
  TORCH_CHECK(HV >= 1 && H >= 0, "gdp_gates: num_v_heads >= 1, num_householder >= 0");
  TORCH_CHECK(gate_logits.size(1) == HV + HV * H,
              "gate_logits must be [tokens, ", HV + HV * H, "] for HV=", HV,
              ", H=", H);
  const auto adt = a_log.scalar_type(), ddt = dt_bias.scalar_type();
  TORCH_CHECK((adt == ScalarType::Float || adt == ScalarType::BFloat16 ||
               adt == ScalarType::Half) &&
                  (ddt == ScalarType::Float || ddt == ScalarType::BFloat16 ||
                   ddt == ScalarType::Half),
              "a_log / dt_bias must be fp32, bf16 or fp16");
  TORCH_CHECK(a_log.dim() == 1 && a_log.size(0) == HV && a_log.is_contiguous(),
              "a_log must be contiguous [HV]");
  TORCH_CHECK(dt_bias.dim() == 1 && dt_bias.size(0) == HV &&
                  dt_bias.is_contiguous(),
              "dt_bias must be contiguous [HV]");

  const auto opts_f32 = gate_logits.options().dtype(at::kFloat);
  auto g = torch::empty({tokens, HV}, opts_f32);
  auto beta = torch::empty({tokens, HV, H}, opts_f32);
  if (tokens == 0) return {g, beta};

  GdpGatesArgs p{};
  p.gate = gate_logits.data_ptr();
  p.gate_s0 = gate_logits.stride(0);
  p.a_log = a_log.data_ptr();
  p.dt_bias = dt_bias.data_ptr();
  p.g = g.data_ptr<float>();
  p.beta = beta.data_ptr<float>();
  p.rows = tokens * HV;
  p.hv = static_cast<int>(HV);
  p.hh = static_cast<int>(H);
  p.a_kind = param_kind(adt);
  p.dt_kind = param_kind(ddt);
  p.has_lb = decay_lower_bound.has_value() ? 1 : 0;
  p.lb = static_cast<float>(decay_lower_bound.value_or(0.0));

  const c10::cuda::OptionalCUDAGuard guard(device_of(gate_logits));
  auto stream = at::hip::getCurrentHIPStream();
  const auto grid = static_cast<unsigned>((p.rows + kThreads - 1) / kThreads);
  switch (gdt) {
    case ScalarType::Float:
      gdp_gates_kernel<F32Tag><<<grid, kThreads, 0, stream>>>(p);
      break;
    case ScalarType::BFloat16:
      gdp_gates_kernel<BF16Tag><<<grid, kThreads, 0, stream>>>(p);
      break;
    case ScalarType::Half:
      gdp_gates_kernel<FP16Tag><<<grid, kThreads, 0, stream>>>(p);
      break;
    default:
      TORCH_CHECK(false, "gdp_gates: gate_logits must be fp32, bf16 or fp16");
  }
  return {g, beta};
}

}  // namespace strix
