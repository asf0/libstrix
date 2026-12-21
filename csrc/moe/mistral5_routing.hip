// SPDX-License-Identifier: GPL-3.0-only
// Mistral 5 / NemoChonk sigmoid-bias MoE routing on gfx1151 (wave32).
//
// Replaces `sigmoid_bias_routing` in
// vllm/models/mistral/mistral_large5/amd/moe.py (which ran ~8 ATen kernels
// including torch.argsort(..., stable=True) / radixSortKVInPlace):
//   - key[e] = sigmoid(logit[e])                  if router_biases is None
//            = logit[e] + bias[e]                 if bias_space == 0 ("logit")
//            = sigmoid(logit[e]) + bias[e]        if bias_space == 1 ("score")
//   - Top-K selection with exact lower-expert-ID tie breaking (-0.0f -> +0.0f,
//     NaN -> -inf before f32_to_ordered).
//   - Renormalized unbiased sigmoid scores of the selected K experts scaled by
//     routed_scale: weights[k] = score[id[k]] / sum(score[id]) * routed_scale.
//   - Optional padding mask (`is_padding`): padded tokens get ids=-1, w=0.0f.
//
// Design (mirrors gemma4_routing_bf16.hip):
//   - One wave32 per token, EPL = ceil(E / 32) rounded to power of 2 in 1..16.
//   - Zero LDS, zero barriers; 1 wave/block for T <= 160, 4 waves/block above.
//   - Recomputes sigmoid only for the top_k winning experts (saves 16 VGPRs).
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kMaxExperts = 512;
constexpr int kMaxTopK = 16;
constexpr int kDecodeMaxTokens = 160;

struct F32Tag {};
struct BF16Tag {};
struct FP16Tag {};

template <typename Tag>
__device__ __forceinline__ const void* row_ptr(const void* base, int64_t off);

template <>
__device__ __forceinline__ const void* row_ptr<F32Tag>(const void* base, int64_t off) {
  return static_cast<const float*>(base) + off;
}
template <>
__device__ __forceinline__ const void* row_ptr<BF16Tag>(const void* base, int64_t off) {
  return static_cast<const uint16_t*>(base) + off;
}
template <>
__device__ __forceinline__ const void* row_ptr<FP16Tag>(const void* base, int64_t off) {
  return static_cast<const _Float16*>(base) + off;
}

template <typename Tag>
__device__ __forceinline__ float load_val(const void* row, int idx);

template <>
__device__ __forceinline__ float load_val<F32Tag>(const void* row, int idx) {
  return static_cast<const float*>(row)[idx];
}
template <>
__device__ __forceinline__ float load_val<BF16Tag>(const void* row, int idx) {
  return bf16_lo(static_cast<const uint16_t*>(row)[idx]);
}
template <>
__device__ __forceinline__ float load_val<FP16Tag>(const void* row, int idx) {
  return static_cast<float>(static_cast<const _Float16*>(row)[idx]);
}

// bias_kind: 0 = none, 1 = fp32, 2 = bf16, 3 = fp16 (wave-uniform).
__device__ __forceinline__ float load_bias(const void* p, int kind, int idx) {
  if (kind == 1) return static_cast<const float*>(p)[idx];
  if (kind == 2) return bf16_lo(static_cast<const uint16_t*>(p)[idx]);
  return static_cast<float>(static_cast<const _Float16*>(p)[idx]);
}

// pad_bytes: 0 = none, 1 = bool/int8/uint8, 2 = int16, 4 = int32, 8 = int64.
__device__ __forceinline__ bool is_pad_token(const void* p, int pad_bytes, int64_t t) {
  if (pad_bytes == 0) return false;
  if (pad_bytes == 1) return static_cast<const uint8_t*>(p)[t] != 0;
  if (pad_bytes == 2) return static_cast<const uint16_t*>(p)[t] != 0;
  if (pad_bytes == 4) return static_cast<const int32_t*>(p)[t] != 0;
  return static_cast<const int64_t*>(p)[t] != 0;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return triton_sigmoid(x);
}

__device__ __forceinline__ uint64_t xor_shuffle_u64(uint64_t x, int stride) {
  const uint32_t lo = static_cast<uint32_t>(xor_shuffle_b32(static_cast<int>(x), stride));
  const uint32_t hi =
      static_cast<uint32_t>(xor_shuffle_b32(static_cast<int>(x >> 32), stride));
  return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

// Canonicalize NaN -> -inf and -0.0f -> +0.0f so tie-breaking matches
// torch.argsort(..., descending=True, stable=True).
__device__ __forceinline__ uint32_t f32_to_ordered(float x) {
  if (isnan(x)) x = -INFINITY;
  if (x == 0.0f) x = 0.0f;
  const uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Pack (ordered_f32, 0xFFFF - expert_id) into a single uint64_t.
// For E <= 512, tie = 0xFFFF - e >= 0xFE00 > 0, so 0ULL is guaranteed smaller
// than every valid expert key (including -inf and NaN mapped to -inf).
__device__ __forceinline__ uint64_t pack_key(float key, int e) {
  return (static_cast<uint64_t>(f32_to_ordered(key)) << 16) |
         static_cast<uint64_t>(0xFFFFu - static_cast<uint32_t>(e));
}

template <int EPL, typename LogitTag>
__global__ __launch_bounds__(128) void mistral5_sigmoid_routing_kernel(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const void* __restrict__ gating_output,
    int64_t ldg,
    const void* __restrict__ router_biases,
    int bias_kind,
    int bias_space,
    const void* __restrict__ is_padding,
    int pad_bytes,
    int64_t T,
    int E,
    int top_k,
    float routed_scale) {
  const int lane = threadIdx.x & (kWave - 1);
  const int wave = threadIdx.x >> 5;
  const int waves_per_block = blockDim.x >> 5;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * waves_per_block + wave;
  if (t >= T) return;

  if (is_pad_token(is_padding, pad_bytes, t)) {
    if (lane < top_k) {
      const int64_t off = t * top_k + lane;
      topk_ids[off] = -1;
      topk_weights[off] = 0.0f;
    }
    return;
  }

  const void* row = row_ptr<LogitTag>(gating_output, t * ldg);
  uint64_t keys[EPL];

#pragma unroll
  for (int i = 0; i < EPL; ++i) {
    const int e = lane + i * kWave;
    if (e < E) {
      const float v = load_val<LogitTag>(row, e);
      float key;
      if (bias_kind == 0) {
        key = sigmoid_f32(v);
      } else if (bias_space == 0) {
        key = v + load_bias(router_biases, bias_kind, e);
      } else {
        key = sigmoid_f32(v) + load_bias(router_biases, bias_kind, e);
      }
      keys[i] = pack_key(key, e);
    } else {
      keys[i] = 0ULL;
    }
  }

  int my_id = 0;
  for (int k = 0; k < top_k; ++k) {
    uint64_t best = 0ULL;
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
      if (keys[i] > best) best = keys[i];
    }

#pragma unroll
    for (int s = kWave / 2; s >= 1; s >>= 1) {
      const uint64_t other = xor_shuffle_u64(best, s);
      if (other > best) best = other;
    }

#pragma unroll
    for (int i = 0; i < EPL; ++i) {
      if (keys[i] == best) keys[i] = 0ULL;
    }
    if (lane == k) {
      my_id = static_cast<int>(0xFFFFu - static_cast<uint32_t>(best & 0xFFFFULL));
    }
  }

  // Recompute unbiased sigmoid only on the top_k winning experts.
  const float my_score =
      (lane < top_k) ? sigmoid_f32(load_val<LogitTag>(row, my_id)) : 0.0f;
  const float denom = group_sum<16>(my_score);
  if (lane < top_k) {
    const int64_t off = t * top_k + lane;
    topk_ids[off] = my_id;
    topk_weights[off] = (my_score / denom) * routed_scale;
  }
}

// 4-warp (128-thread) per-token kernel for small-batch decode with E > 128
// (e.g. NemoChonk E=512, T=1..16): cuts per-lane experts from 16 to 4 and
// uses double-buffered LDS (1 barrier per top-K step).
template <int EPL, typename LogitTag>
__global__ __launch_bounds__(128) void mistral5_sigmoid_routing_4w_kernel(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const void* __restrict__ gating_output,
    int64_t ldg,
    const void* __restrict__ router_biases,
    int bias_kind,
    int bias_space,
    const void* __restrict__ is_padding,
    int pad_bytes,
    int64_t T,
    int E,
    int top_k,
    float routed_scale) {
  __shared__ uint64_t s_best[2][4];
  const int lane = threadIdx.x & (kWave - 1);
  const int wave = threadIdx.x >> 5;
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  if (t >= T) return;

  if (is_pad_token(is_padding, pad_bytes, t)) {
    if (wave == 0 && lane < top_k) {
      const int64_t off = t * top_k + lane;
      topk_ids[off] = -1;
      topk_weights[off] = 0.0f;
    }
    return;
  }

  const void* row = row_ptr<LogitTag>(gating_output, t * ldg);
  const int e_base = wave * (EPL * kWave) + lane;
  uint64_t keys[EPL];

#pragma unroll
  for (int i = 0; i < EPL; ++i) {
    const int e = e_base + i * kWave;
    if (e < E) {
      const float v = load_val<LogitTag>(row, e);
      float key;
      if (bias_kind == 0) {
        key = sigmoid_f32(v);
      } else if (bias_space == 0) {
        key = v + load_bias(router_biases, bias_kind, e);
      } else {
        key = sigmoid_f32(v) + load_bias(router_biases, bias_kind, e);
      }
      keys[i] = pack_key(key, e);
    } else {
      keys[i] = 0ULL;
    }
  }

  int my_id = 0;
  for (int k = 0; k < top_k; ++k) {
    uint64_t best = 0ULL;
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
      if (keys[i] > best) best = keys[i];
    }

#pragma unroll
    for (int s = kWave / 2; s >= 1; s >>= 1) {
      const uint64_t other = xor_shuffle_u64(best, s);
      if (other > best) best = other;
    }

    if (lane == 0) s_best[k & 1][wave] = best;
    barrier();

    uint64_t win_key = s_best[k & 1][0];
    if (s_best[k & 1][1] > win_key) win_key = s_best[k & 1][1];
    if (s_best[k & 1][2] > win_key) win_key = s_best[k & 1][2];
    if (s_best[k & 1][3] > win_key) win_key = s_best[k & 1][3];

#pragma unroll
    for (int i = 0; i < EPL; ++i) {
      if (keys[i] == win_key) keys[i] = 0ULL;
    }
    if (wave == 0 && lane == k) {
      my_id = static_cast<int>(0xFFFFu - static_cast<uint32_t>(win_key & 0xFFFFULL));
    }
  }

  if (wave == 0) {
    const float my_score =
        (lane < top_k) ? sigmoid_f32(load_val<LogitTag>(row, my_id)) : 0.0f;
    const float denom = group_sum<16>(my_score);
    if (lane < top_k) {
      const int64_t off = t * top_k + lane;
      topk_ids[off] = my_id;
      topk_weights[off] = (my_score / denom) * routed_scale;
    }
  }
}

template <int EPL>
void launch_4w_by_dtype(
    at::ScalarType dtype, dim3 grid, dim3 block, hipStream_t stream,
    float* tw, int32_t* ids, const void* gate, int64_t ldg,
    const void* bias, int bias_kind, int bias_space,
    const void* pad, int pad_bytes, int64_t T, int E, int top_k, float scale) {
  switch (dtype) {
    case at::kFloat:
      mistral5_sigmoid_routing_4w_kernel<EPL, F32Tag><<<grid, block, 0, stream>>>(
          tw, ids, gate, ldg, bias, bias_kind, bias_space, pad, pad_bytes, T, E, top_k, scale);
      break;
    case at::kBFloat16:
      mistral5_sigmoid_routing_4w_kernel<EPL, BF16Tag><<<grid, block, 0, stream>>>(
          tw, ids, gate, ldg, bias, bias_kind, bias_space, pad, pad_bytes, T, E, top_k, scale);
      break;
    case at::kHalf:
      mistral5_sigmoid_routing_4w_kernel<EPL, FP16Tag><<<grid, block, 0, stream>>>(
          tw, ids, gate, ldg, bias, bias_kind, bias_space, pad, pad_bytes, T, E, top_k, scale);
      break;
    default:
      TORCH_CHECK(false, "mistral5_sigmoid_routing: unsupported gating_output dtype");
  }
}

template <int EPL>
void launch_by_dtype(
    at::ScalarType dtype, dim3 grid, dim3 block, hipStream_t stream,
    float* tw, int32_t* ids, const void* gate, int64_t ldg,
    const void* bias, int bias_kind, int bias_space,
    const void* pad, int pad_bytes, int64_t T, int E, int top_k, float scale) {
  switch (dtype) {
    case at::kFloat:
      mistral5_sigmoid_routing_kernel<EPL, F32Tag><<<grid, block, 0, stream>>>(
          tw, ids, gate, ldg, bias, bias_kind, bias_space, pad, pad_bytes, T, E, top_k, scale);
      break;
    case at::kBFloat16:
      mistral5_sigmoid_routing_kernel<EPL, BF16Tag><<<grid, block, 0, stream>>>(
          tw, ids, gate, ldg, bias, bias_kind, bias_space, pad, pad_bytes, T, E, top_k, scale);
      break;
    case at::kHalf:
      mistral5_sigmoid_routing_kernel<EPL, FP16Tag><<<grid, block, 0, stream>>>(
          tw, ids, gate, ldg, bias, bias_kind, bias_space, pad, pad_bytes, T, E, top_k, scale);
      break;
    default:
      TORCH_CHECK(false, "mistral5_sigmoid_routing: unsupported gating_output dtype");
  }
}

int dtype_kind(at::ScalarType dt) {
  if (dt == at::kFloat) return 1;
  if (dt == at::kBFloat16) return 2;
  if (dt == at::kHalf) return 3;
  TORCH_CHECK(false, "mistral5_sigmoid_routing: router_biases must be fp32, bf16, or fp16");
}

int pad_elem_bytes(at::ScalarType dt) {
  switch (dt) {
    case at::kBool:
    case at::kChar:
    case at::kByte: return 1;
    case at::kShort: return 2;
    case at::kInt: return 4;
    case at::kLong: return 8;
    default:
      TORCH_CHECK(false, "mistral5_sigmoid_routing: unsupported is_padding dtype");
  }
}

}  // namespace

void mistral5_sigmoid_routing(
    torch::Tensor& topk_weights,
    torch::Tensor& topk_ids,
    const torch::Tensor& gating_output,
    const std::optional<torch::Tensor>& router_biases,
    const std::optional<torch::Tensor>& is_padding,
    double routed_scale,
    int64_t bias_space) {
  TORCH_CHECK(gating_output.is_cuda() && gating_output.dim() == 2 &&
                  gating_output.stride(1) == 1,
              "mistral5_sigmoid_routing: gating_output must be CUDA [T, E] stride(1)==1");
  const auto gdt = gating_output.scalar_type();
  TORCH_CHECK(gdt == at::kFloat || gdt == at::kBFloat16 || gdt == at::kHalf,
              "mistral5_sigmoid_routing: gating_output must be fp32, bf16, or fp16");
  const int64_t T = gating_output.size(0);
  const int64_t E = gating_output.size(1);
  TORCH_CHECK(E >= 1 && E <= kMaxExperts,
              "mistral5_sigmoid_routing: E must be in [1, ", kMaxExperts, "]");
  TORCH_CHECK(bias_space == 0 || bias_space == 1,
              "mistral5_sigmoid_routing: bias_space must be 0 (logit) or 1 (score)");
  TORCH_CHECK(topk_weights.is_cuda() && topk_weights.is_contiguous() &&
                  topk_weights.scalar_type() == at::kFloat && topk_weights.dim() == 2 &&
                  topk_weights.size(0) == T,
              "mistral5_sigmoid_routing: topk_weights must be contiguous CUDA fp32 [T, top_k]");
  const int64_t top_k = topk_weights.size(1);
  TORCH_CHECK(top_k >= 1 && top_k <= kMaxTopK && top_k <= E,
              "mistral5_sigmoid_routing: top_k must be in [1, min(16, E)]");
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() &&
                  topk_ids.scalar_type() == at::kInt && topk_ids.dim() == 2 &&
                  topk_ids.size(0) == T && topk_ids.size(1) == top_k,
              "mistral5_sigmoid_routing: topk_ids must be contiguous CUDA int32 [T, top_k]");

  const void* bias_ptr = nullptr;
  int bias_kind = 0;
  if (router_biases.has_value()) {
    const auto& b = *router_biases;
    TORCH_CHECK(b.is_cuda() && b.is_contiguous() && b.dim() == 1 && b.size(0) == E,
                "mistral5_sigmoid_routing: router_biases must be contiguous CUDA [E]");
    bias_kind = dtype_kind(b.scalar_type());
    bias_ptr = b.data_ptr();
  }

  const void* pad_ptr = nullptr;
  int pad_bytes = 0;
  if (is_padding.has_value()) {
    const auto& p = *is_padding;
    TORCH_CHECK(p.is_cuda() && p.is_contiguous() && p.dim() == 1 && p.size(0) == T,
                "mistral5_sigmoid_routing: is_padding must be contiguous CUDA [T]");
    pad_bytes = pad_elem_bytes(p.scalar_type());
    pad_ptr = p.data_ptr();
  }

  if (T == 0) return;

  const c10::cuda::OptionalCUDAGuard guard(device_of(gating_output));
  hipStream_t stream = at::hip::getCurrentHIPStream(gating_output.device().index());
  const int waves_per_block = (T <= kDecodeMaxTokens) ? 1 : 4;
  const dim3 block(static_cast<unsigned>(waves_per_block * kWave));
  const dim3 grid(static_cast<unsigned>((T + waves_per_block - 1) / waves_per_block));
  const float scale = static_cast<float>(routed_scale);
  float* tw = topk_weights.data_ptr<float>();
  int32_t* ids = topk_ids.data_ptr<int32_t>();
  const void* gate = gating_output.data_ptr();
  const int64_t ldg = gating_output.stride(0);

  if (T <= 32 && E > 128) {
    const dim3 block4(128u);
    const dim3 grid4(static_cast<unsigned>(T));
    if (E <= 256) {
      launch_4w_by_dtype<2>(gdt, grid4, block4, stream, tw, ids, gate, ldg, bias_ptr, bias_kind,
                            int(bias_space), pad_ptr, pad_bytes, T, int(E), int(top_k), scale);
    } else {
      launch_4w_by_dtype<4>(gdt, grid4, block4, stream, tw, ids, gate, ldg, bias_ptr, bias_kind,
                            int(bias_space), pad_ptr, pad_bytes, T, int(E), int(top_k), scale);
    }
    return;
  }

  if (E <= 32) {
    launch_by_dtype<1>(gdt, grid, block, stream, tw, ids, gate, ldg, bias_ptr, bias_kind,
                       int(bias_space), pad_ptr, pad_bytes, T, int(E), int(top_k), scale);
  } else if (E <= 64) {
    launch_by_dtype<2>(gdt, grid, block, stream, tw, ids, gate, ldg, bias_ptr, bias_kind,
                       int(bias_space), pad_ptr, pad_bytes, T, int(E), int(top_k), scale);
  } else if (E <= 128) {
    launch_by_dtype<4>(gdt, grid, block, stream, tw, ids, gate, ldg, bias_ptr, bias_kind,
                       int(bias_space), pad_ptr, pad_bytes, T, int(E), int(top_k), scale);
  } else if (E <= 256) {
    launch_by_dtype<8>(gdt, grid, block, stream, tw, ids, gate, ldg, bias_ptr, bias_kind,
                       int(bias_space), pad_ptr, pad_bytes, T, int(E), int(top_k), scale);
  } else {
    launch_by_dtype<16>(gdt, grid, block, stream, tw, ids, gate, ldg, bias_ptr, bias_kind,
                        int(bias_space), pad_ptr, pad_bytes, T, int(E), int(top_k), scale);
  }
}

}  // namespace strix
