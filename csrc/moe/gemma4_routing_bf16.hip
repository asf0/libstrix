// SPDX-License-Identifier: GPL-3.0-only
// Gemma-4 MoE routing on gfx1151 (RDNA3.5, wave32):
//
// HIP twin of vLLM's Triton `_gemma4_routing_kernel`
// (vllm/model_executor/models/gemma4.py):
//   - Softmax over all E experts -> top-K selection (ties broken toward lower
//     expert index, +0.0 > -0.0, matching the Triton float32->int64 sort key
//     bijection bit-for-bit) -> renormalization over the selected top-K
//     (the full-E partition function cancels algebraically) -> optional
//     per-expert scale multiplication.
//   - Optional CUDA-graph padding mask (`is_padding`): padded tokens receive
//     `topk_ids = -1` and `topk_weights = 0.0f` and short-circuit immediately.
//
// Design:
//   - One wave32 per token, holding E / 32 experts per lane in VGPRs
//     (EPL = 1, 2, 4, 8, 16 for E <= 32, 64, 128, 256, 512): ZERO LDS and
//     ZERO workgroup barriers.
//   - Coalesced reads across the 32 lanes (e = lane + i * 32).
//   - Exact float32 -> order-preserving uint32 bijection (`f32_to_ordered`)
//     so each lane stores only EPL uint32 keys + 1 active-slot bitmask VGPR.
//   - Wave-wide max via `group_max<32>` and top-K iterative argmax via 5 pure
//     DPP / ds_swizzle / v_permlanex16 steps (`xor_shuffle_b32`).
//   - Renormalization sum via `group_sum<16>` (top_k <= 16), matching Triton's
//     butterfly reduction order, followed by coalesced top-K stores.
//   - 1 wave/block for T <= 160 (spreads decode across all 40 CUs) and
//     4 waves/block (128 threads) for T > 160 (prefill throughput).
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <torch/all.h>

#include <climits>
#include <cmath>
#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kMaxExperts = 512;
constexpr int kMaxTopK = 16;
constexpr int kDecodeMaxTokens = 160;
constexpr float kLog2E = 1.4426950408889634f;

struct F32Tag {};
struct BF16Tag {};
struct FP16Tag {};

template <typename Tag>
__device__ __forceinline__ const void* row_ptr(const void* base, int64_t row_off);

template <>
__device__ __forceinline__ const void* row_ptr<F32Tag>(const void* base, int64_t row_off) {
  return static_cast<const float*>(base) + row_off;
}

template <>
__device__ __forceinline__ const void* row_ptr<BF16Tag>(const void* base, int64_t row_off) {
  return static_cast<const uint16_t*>(base) + row_off;
}

template <>
__device__ __forceinline__ const void* row_ptr<FP16Tag>(const void* base, int64_t row_off) {
  return static_cast<const _Float16*>(base) + row_off;
}

template <typename Tag>
__device__ __forceinline__ float load_logit(const void* row, int idx);

template <>
__device__ __forceinline__ float load_logit<F32Tag>(const void* row, int idx) {
  return static_cast<const float*>(row)[idx];
}

template <>
__device__ __forceinline__ float load_logit<BF16Tag>(const void* row, int idx) {
  const uint32_t bits = static_cast<const uint16_t*>(row)[idx];
  return __uint_as_float(bits << 16);
}

template <>
__device__ __forceinline__ float load_logit<FP16Tag>(const void* row, int idx) {
  return static_cast<float>(static_cast<const _Float16*>(row)[idx]);
}

// scale_kind: 0 = none (1.0f), 1 = fp32, 2 = bf16, 3 = fp16 (wave-uniform).
__device__ __forceinline__ float load_scale(const void* scale_ptr, int scale_kind, int id) {
  if (scale_kind == 0) return 1.0f;
  if (scale_kind == 1) return static_cast<const float*>(scale_ptr)[id];
  if (scale_kind == 2) {
    const uint32_t bits = static_cast<const uint16_t*>(scale_ptr)[id];
    return __uint_as_float(bits << 16);
  }
  return static_cast<float>(static_cast<const _Float16*>(scale_ptr)[id]);
}

// pad_bytes: 0 = none, 1 = bool/int8/uint8, 2 = int16, 4 = int32, 8 = int64
// (wave-uniform).
__device__ __forceinline__ bool is_pad_token(const void* pad_ptr, int pad_bytes, int64_t t) {
  if (pad_bytes == 0) return false;
  if (pad_bytes == 1) return static_cast<const uint8_t*>(pad_ptr)[t] != 0;
  if (pad_bytes == 2) return static_cast<const uint16_t*>(pad_ptr)[t] != 0;
  if (pad_bytes == 4) return static_cast<const int32_t*>(pad_ptr)[t] != 0;
  return static_cast<const int64_t*>(pad_ptr)[t] != 0;
}

// Order-preserving float32 <-> uint32_t bijection matching Triton's
// `_gemma4_routing_kernel` signed key: larger float32 -> larger uint32_t,
// with +0.0f (0x80000000) > -0.0f (0x7fffffff).
__device__ __forceinline__ uint32_t f32_to_ordered(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_to_f32(uint32_t o) {
  const uint32_t u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
  return __uint_as_float(u);
}

// EPL: experts per lane (ceil(E / 32) rounded up to power of 2 in 1..16).
// Launched with 32 threads (1 wave/block, T <= 160) or 128 threads (4
// waves/block, T > 160). Zero LDS and zero barriers: every wave is independent.
template <int EPL, typename LogitTag>
__global__ __launch_bounds__(128) void gemma4_routing_kernel(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const void* __restrict__ gating_output,
    int64_t ldg,
    const void* __restrict__ per_expert_scale,
    int scale_kind,
    const void* __restrict__ is_padding,
    int pad_bytes,
    int64_t T,
    int E,
    int top_k) {
  const int lane = threadIdx.x & (kWave - 1);
  const int wave = threadIdx.x >> 5;
  const int waves_per_block = blockDim.x >> 5;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * waves_per_block + wave;
  if (t >= T) return;

  // CUDA-graph padding rows hold stale activations: route to -1 sentinel with
  // zero weight and skip all logit loads and top-k work.
  if (is_pad_token(is_padding, pad_bytes, t)) {
    if (lane < top_k) {
      const int64_t out_off = t * top_k + lane;
      topk_ids[out_off] = -1;
      topk_weights[out_off] = 0.0f;
    }
    return;
  }

  const void* row = row_ptr<LogitTag>(gating_output, t * ldg);
  uint32_t ord[EPL];
  uint32_t active_mask = 0u;
  float lane_max = -INFINITY;

#pragma unroll
  for (int i = 0; i < EPL; ++i) {
    const int e = lane + i * kWave;
    if (e < E) {
      const float v = load_logit<LogitTag>(row, e);
      ord[i] = f32_to_ordered(v);
      active_mask |= (1u << i);
      lane_max = fmaxf(lane_max, v);
    }
  }

  const float max_l = group_max<kWave>(lane_max);

  int my_id = 0;
  float my_logit = 0.0f;

  // Iterative wave-level argmax for k = 0..top_k-1.
  // Within each lane, e = lane + i * 32 increases with i, so an earlier slot
  // always beats a tied later slot; across lanes, ties break toward larger
  // best_tie = 0xFFFFu - e (lower expert index). best_tie == 0 marks an empty
  // (exhausted) lane.
  for (int k = 0; k < top_k; ++k) {
    uint32_t best_ord = 0u;
    uint32_t best_tie = 0u;

#pragma unroll
    for (int i = 0; i < EPL; ++i) {
      if (active_mask & (1u << i)) {
        const uint32_t o = ord[i];
        if (best_tie == 0u || o > best_ord) {
          best_ord = o;
          best_tie = 0xFFFFu - static_cast<uint32_t>(lane + i * kWave);
        }
      }
    }

#pragma unroll
    for (int s = kWave / 2; s >= 1; s >>= 1) {
      const uint32_t o_ord =
          static_cast<uint32_t>(xor_shuffle_b32(static_cast<int>(best_ord), s));
      const uint32_t o_tie =
          static_cast<uint32_t>(xor_shuffle_b32(static_cast<int>(best_tie), s));
      if (o_ord > best_ord || (o_ord == best_ord && o_tie > best_tie)) {
        best_ord = o_ord;
        best_tie = o_tie;
      }
    }

    const int win_e = static_cast<int>(0xFFFFu - best_tie);
    if ((win_e & (kWave - 1)) == lane) {
      active_mask &= ~(1u << (win_e >> 5));
    }
    if (lane == k) {
      my_id = win_e;
      my_logit = ordered_to_f32(best_ord);
    }
  }

  // Renormalized top-K softmax: the full-E softmax denominator cancels out.
  // top_k <= 16, so only lanes 0..15 carry non-zero terms.
  const float raw_exp =
      (lane < top_k) ? exp2f((my_logit - max_l) * kLog2E) : 0.0f;
  float renorm_raw = group_sum<16>(raw_exp);
  renorm_raw = (renorm_raw > 0.0f) ? renorm_raw : 1.0f;
  const float inv_renorm = 1.0f / renorm_raw;

  if (lane < top_k) {
    const float scale = load_scale(per_expert_scale, scale_kind, my_id);
    const float weight = raw_exp * inv_renorm * scale;
    const int64_t out_off = t * top_k + lane;
    topk_ids[out_off] = my_id;
    topk_weights[out_off] = weight;
  }
}

template <int EPL>
void launch_by_dtype(
    at::ScalarType logit_dtype,
    dim3 grid,
    dim3 block,
    hipStream_t stream,
    float* topk_weights,
    int32_t* topk_ids,
    const void* gating_output,
    int64_t ldg,
    const void* per_expert_scale,
    int scale_kind,
    const void* is_padding,
    int pad_bytes,
    int64_t T,
    int E,
    int top_k) {
  switch (logit_dtype) {
    case at::kFloat:
      gemma4_routing_kernel<EPL, F32Tag><<<grid, block, 0, stream>>>(
          topk_weights, topk_ids, gating_output, ldg, per_expert_scale,
          scale_kind, is_padding, pad_bytes, T, E, top_k);
      break;
    case at::kBFloat16:
      gemma4_routing_kernel<EPL, BF16Tag><<<grid, block, 0, stream>>>(
          topk_weights, topk_ids, gating_output, ldg, per_expert_scale,
          scale_kind, is_padding, pad_bytes, T, E, top_k);
      break;
    case at::kHalf:
      gemma4_routing_kernel<EPL, FP16Tag><<<grid, block, 0, stream>>>(
          topk_weights, topk_ids, gating_output, ldg, per_expert_scale,
          scale_kind, is_padding, pad_bytes, T, E, top_k);
      break;
    default:
      TORCH_CHECK(false, "gemma4_routing_bf16: gating_output must be fp32, bf16, or fp16");
  }
}

}  // namespace

void gemma4_routing_bf16(
    torch::Tensor& topk_weights,
    torch::Tensor& topk_ids,
    const torch::Tensor& gating_output,
    int64_t top_k,
    const std::optional<torch::Tensor>& per_expert_scale,
    const std::optional<torch::Tensor>& is_padding) {
  TORCH_CHECK(gating_output.is_cuda() && gating_output.dim() == 2,
              "gemma4_routing_bf16: gating_output must be a 2D CUDA/HIP tensor [T, E]");
  const auto logit_dtype = gating_output.scalar_type();
  TORCH_CHECK(logit_dtype == at::kFloat || logit_dtype == at::kBFloat16 ||
                  logit_dtype == at::kHalf,
              "gemma4_routing_bf16: gating_output must be fp32, bf16, or fp16");
  const int64_t T = gating_output.size(0);
  const int64_t E = gating_output.size(1);
  TORCH_CHECK(E >= 1 && E <= kMaxExperts,
              "gemma4_routing_bf16: E must be in 1..", kMaxExperts, ", got ", E);
  TORCH_CHECK(E == 1 || gating_output.stride(1) == 1,
              "gemma4_routing_bf16: gating_output must have unit last-dim stride");
  TORCH_CHECK(top_k >= 1 && top_k <= kMaxTopK && top_k <= E,
              "gemma4_routing_bf16: top_k must be in 1..min(", kMaxTopK, ", E), got ", top_k);

  const auto dev = gating_output.device();
  TORCH_CHECK(topk_weights.device() == dev && topk_weights.scalar_type() == at::kFloat &&
                  topk_weights.dim() == 2 && topk_weights.size(0) == T &&
                  topk_weights.size(1) == top_k && topk_weights.is_contiguous(),
              "gemma4_routing_bf16: topk_weights must be contiguous fp32 [T, top_k] on same device");
  TORCH_CHECK(topk_ids.device() == dev && topk_ids.scalar_type() == at::kInt &&
                  topk_ids.dim() == 2 && topk_ids.size(0) == T &&
                  topk_ids.size(1) == top_k && topk_ids.is_contiguous(),
              "gemma4_routing_bf16: topk_ids must be contiguous int32 [T, top_k] on same device");

  const void* scale_ptr = nullptr;
  int scale_kind = 0;
  if (per_expert_scale.has_value()) {
    const auto& s = *per_expert_scale;
    TORCH_CHECK(s.device() == dev && s.dim() == 1 && s.size(0) == E && s.is_contiguous(),
                "gemma4_routing_bf16: per_expert_scale must be contiguous 1D [E] on same device");
    switch (s.scalar_type()) {
      case at::kFloat:
        scale_kind = 1;
        break;
      case at::kBFloat16:
        scale_kind = 2;
        break;
      case at::kHalf:
        scale_kind = 3;
        break;
      default:
        TORCH_CHECK(false, "gemma4_routing_bf16: per_expert_scale must be fp32, bf16, or fp16");
    }
    scale_ptr = s.data_ptr();
  }

  const void* pad_ptr = nullptr;
  int pad_bytes = 0;
  if (is_padding.has_value()) {
    const auto& p = *is_padding;
    TORCH_CHECK(p.device() == dev && p.dim() == 1 && p.is_contiguous() && p.size(0) >= T &&
                    !p.is_floating_point(),
                "gemma4_routing_bf16: is_padding must be contiguous 1D bool/int [>= T] on same device");
    pad_bytes = static_cast<int>(p.element_size());
    TORCH_CHECK(pad_bytes == 1 || pad_bytes == 2 || pad_bytes == 4 || pad_bytes == 8,
                "gemma4_routing_bf16: is_padding element size must be 1, 2, 4, or 8 bytes");
    pad_ptr = p.data_ptr();
  }

  if (T == 0) return;

  const int wpb = (T <= kDecodeMaxTokens) ? 1 : 4;
  const int64_t blocks = (T + wpb - 1) / wpb;
  TORCH_CHECK(blocks <= INT_MAX, "gemma4_routing_bf16: T exceeds grid limit");

  const c10::DeviceGuard device_guard(dev);
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  const dim3 grid(static_cast<unsigned>(blocks));
  const dim3 block(static_cast<unsigned>(wpb * kWave));

  auto* w_ptr = topk_weights.data_ptr<float>();
  auto* id_ptr = topk_ids.data_ptr<int32_t>();
  const void* g_ptr = gating_output.data_ptr();
  const int64_t ldg = gating_output.stride(0);

  if (E <= 32) {
    launch_by_dtype<1>(logit_dtype, grid, block, stream, w_ptr, id_ptr, g_ptr, ldg,
                       scale_ptr, scale_kind, pad_ptr, pad_bytes, T, static_cast<int>(E),
                       static_cast<int>(top_k));
  } else if (E <= 64) {
    launch_by_dtype<2>(logit_dtype, grid, block, stream, w_ptr, id_ptr, g_ptr, ldg,
                       scale_ptr, scale_kind, pad_ptr, pad_bytes, T, static_cast<int>(E),
                       static_cast<int>(top_k));
  } else if (E <= 128) {
    launch_by_dtype<4>(logit_dtype, grid, block, stream, w_ptr, id_ptr, g_ptr, ldg,
                       scale_ptr, scale_kind, pad_ptr, pad_bytes, T, static_cast<int>(E),
                       static_cast<int>(top_k));
  } else if (E <= 256) {
    launch_by_dtype<8>(logit_dtype, grid, block, stream, w_ptr, id_ptr, g_ptr, ldg,
                       scale_ptr, scale_kind, pad_ptr, pad_bytes, T, static_cast<int>(E),
                       static_cast<int>(top_k));
  } else {
    launch_by_dtype<16>(logit_dtype, grid, block, stream, w_ptr, id_ptr, g_ptr, ldg,
                        scale_ptr, scale_kind, pad_ptr, pad_bytes, T, static_cast<int>(E),
                        static_cast<int>(top_k));
  }
}

}  // namespace strix
