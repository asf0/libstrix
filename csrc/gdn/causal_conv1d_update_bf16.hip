// SPDX-License-Identifier: GPL-3.0-only
// Wave32 causal depthwise conv1d decode / speculative-verify update for
// gfx1151 (RDNA3.5), matching vLLM's Triton causal_conv1d_update contract for
// kernel width W in {2, 3, 4}:
//
//   out[t] = act(bias + sum_{j=0}^{W-2} w[j] * h[j] + w[W-1] * x[t])   (fp32 FMA)
//
// Single pass over conv_states: loads the W - 1 history window once into
// registers, computes 1..qlen tokens per sequence, and stores out and the
// updated conv_states once (16-byte uint4 accesses on x, out, weight, and
// SD-layout conv_states; scalar fallback on non-unit-feature conv_states).
// Supports plain 2D/3D decode and varlen speculative verify (query_start_loc
// + num_accepted_tokens), optional bias, optional SiLU, in-place out == x
// aliasing, strided conv_state_indices, null/negative padding slots, and
// CUDA graphs.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>
#include <optional>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kThreads = 32;
constexpr int kVec = 8;
constexpr int kFeatPerBlock = kThreads * kVec;

__device__ __forceinline__ void unpack8(uint4 v, float* f) {
  const uint32_t p[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) f[2 * i] = bf16_lo(p[i]), f[2 * i + 1] = bf16_hi(p[i]);
}

__device__ __forceinline__ uint4 pack8(const float* f) {
  return make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                    pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
}

__device__ __forceinline__ void load8_maybe_aligned(const uint16_t* q, float* f,
                                                     bool aligned) {
  if (aligned) {
    unpack8(*reinterpret_cast<const uint4*>(q), f);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = __uint_as_float(uint32_t(q[i]) << 16);
  }
}

__device__ __forceinline__ void store8_maybe_aligned(uint16_t* q, const float* f,
                                                      bool aligned) {
  if (aligned) {
    *reinterpret_cast<uint4*>(q) = pack8(f);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      q[i] = static_cast<uint16_t>(pack_bf16x2(f[i], 0.f) & 0xffffu);
  }
}

struct ConvUpdateParams {
  // `out` and `x` are not marked __restrict__ so in-place (out == x) works.
  uint16_t* out;
  const uint16_t* x;
  const uint16_t* __restrict__ w;
  const uint16_t* __restrict__ bias;
  uint16_t* __restrict__ st;
  const int32_t* __restrict__ indices;
  const int32_t* __restrict__ nacc;
  const int32_t* __restrict__ qsl;
  int64_t o_seq, o_tok, x_seq, x_tok;
  int64_t s_line, s_dim, s_tok;
  int64_t idx_stride, nacc_stride;
  int dim, npos, ntok, batch, seqlen, null_block_id;
  bool st_vec, has_null_block, x_aligned, out_aligned;
};

__device__ __forceinline__ void load_state(const ConvUpdateParams& p, int line, int pos,
                                           int f0, float* f) {
  const uint16_t* q = p.st + int64_t(line) * p.s_line + int64_t(pos) * p.s_tok;
  if (p.st_vec) {
    unpack8(*reinterpret_cast<const uint4*>(q + f0), f);
  } else {
#pragma unroll
    for (int i = 0; i < kVec; ++i)
      f[i] = __uint_as_float(uint32_t(q[(f0 + i) * p.s_dim]) << 16);
  }
}

__device__ __forceinline__ void store_state(const ConvUpdateParams& p, int line, int pos,
                                            int f0, const float* f) {
  if (pos >= p.npos) return;
  uint16_t* q = p.st + int64_t(line) * p.s_line + int64_t(pos) * p.s_tok;
  if (p.st_vec) {
    *reinterpret_cast<uint4*>(q + f0) = pack8(f);
  } else {
#pragma unroll
    for (int i = 0; i < kVec; ++i)
      q[(f0 + i) * p.s_dim] = static_cast<uint16_t>(__float_as_uint(f[i]) >> 16);
  }
}

template <int W, bool kSilu>
__global__ __launch_bounds__(kThreads) void causal_conv1d_update_kernel(
    const ConvUpdateParams p) {
  constexpr int kS = W - 1;
  const int s = blockIdx.x;
  const int f0 = (blockIdx.y * kThreads + threadIdx.x) * kVec;
  if (f0 >= p.dim) return;

  // Zero trailing CUDA-graph padding rows [qsl[batch], ntok) before any early
  // return (the last sequence slot itself may be a padded NULL_BLOCK_ID slot).
  if (p.qsl != nullptr && s == p.batch - 1) {
    const int covered = min(max(p.qsl[p.batch], 0), p.ntok);
    const float zero[kVec] = {};
    for (int t = covered; t < p.ntok; ++t)
      store8_maybe_aligned(p.out + int64_t(t) * p.o_tok + f0, zero, p.out_aligned);
  }

  const int ci = p.indices != nullptr ? p.indices[int64_t(s) * p.idx_stride] : s;
  if (ci < 0 || (p.has_null_block && ci == p.null_block_id)) return;

  int q0 = 0;
  int qlen = p.seqlen;
  if (p.qsl != nullptr) {
    q0 = p.qsl[s];
    const int q1 = min(p.qsl[s + 1], p.ntok);
    qlen = q1 - q0;
    if (q0 < 0 || q0 >= p.ntok || qlen <= 0) return;
  }

  float wf[W][kVec], bf[kVec];
  {
    uint4 raw[W];
#pragma unroll
    for (int k = 0; k < W; ++k)
      raw[k] = *reinterpret_cast<const uint4*>(p.w + int64_t(f0) * W + 8 * k);
    float f[kVec * W];
#pragma unroll
    for (int k = 0; k < W; ++k) unpack8(raw[k], f + kVec * k);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
#pragma unroll
      for (int j = 0; j < W; ++j) wf[j][i] = f[i * W + j];
      bf[i] = p.bias != nullptr ? __uint_as_float(uint32_t(p.bias[f0 + i]) << 16) : 0.f;
    }
  }

  const bool is_spec = p.nacc != nullptr;
  int off = 0;
  if (is_spec) {
    const int acc = p.nacc[int64_t(s) * p.nacc_stride];
    off = max(0, min(acc - 1, p.npos - kS));
  }

  float h[kS][kVec];
#pragma unroll
  for (int j = 0; j < kS; ++j) load_state(p, ci, off + j, f0, h[j]);

  if (is_spec) {
#pragma unroll
    for (int j = 0; j < kS - 1; ++j) store_state(p, ci, j, f0, h[j + 1]);
  }

  const uint16_t* x_base = p.x + int64_t(s) * p.x_seq + int64_t(q0) * p.x_tok + f0;
  uint16_t* o_base = p.out + int64_t(s) * p.o_seq + int64_t(q0) * p.o_tok + f0;

  for (int t = 0; t < qlen; ++t) {
    float xv[kVec], y[kVec];
    load8_maybe_aligned(x_base + int64_t(t) * p.x_tok, xv, p.x_aligned);
    if (is_spec) store_state(p, ci, kS - 1 + t, f0, xv);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      float acc = bf[i];
#pragma unroll
      for (int j = 0; j < kS; ++j) acc = fmaf(wf[j][i], h[j][i], acc);
      acc = fmaf(wf[kS][i], xv[i], acc);
      if constexpr (kSilu) acc = acc / (1.f + __expf(-acc));
      y[i] = acc;
#pragma unroll
      for (int j = 0; j < kS - 1; ++j) h[j][i] = h[j + 1][i];
      h[kS - 1][i] = xv[i];
    }
    store8_maybe_aligned(o_base + int64_t(t) * p.o_tok, y, p.out_aligned);
  }

  if (!is_spec) {
#pragma unroll
    for (int j = 0; j < kS; ++j) store_state(p, ci, j, f0, h[j]);
  }
}

template <int W>
void dispatch_silu(const ConvUpdateParams& p, dim3 grid, hipStream_t stream, bool silu) {
  if (silu)
    causal_conv1d_update_kernel<W, true><<<grid, kThreads, 0, stream>>>(p);
  else
    causal_conv1d_update_kernel<W, false><<<grid, kThreads, 0, stream>>>(p);
}

}  // namespace

// out, x: bf16 [batch, dim] or [batch, dim, seqlen] (or varlen [T, dim] with
// query_start_loc), unit feature stride, 16-byte aligned rows; out may alias x.
// weight: contiguous 16-byte aligned bf16 [dim, W], W in {2, 3, 4}, dim % 8 == 0.
// bias: optional contiguous bf16 [dim].
// conv_states: bf16 [lines, dim, S] (S >= W - 1), updated in place.
// conv_state_indices: optional int32 [>= batch] (required with query_start_loc).
// num_accepted_tokens: optional int32 [>= batch].
// query_start_loc: optional contiguous int32 [>= batch + 1].
void causal_conv1d_update_bf16(
    torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& weight,
    const std::optional<torch::Tensor>& bias, torch::Tensor& conv_states,
    const std::optional<torch::Tensor>& conv_state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const std::optional<torch::Tensor>& query_start_loc, int64_t null_block_id,
    bool has_null_block, bool silu) {
  using at::ScalarType;
  TORCH_CHECK(weight.scalar_type() == ScalarType::BFloat16 && weight.is_contiguous() &&
                  weight.dim() == 2 && weight.size(1) >= 2 && weight.size(1) <= 4 &&
                  reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
              "weight must be contiguous 16-byte aligned bf16 [dim, W], W in 2..4");
  const int64_t dim = weight.size(0), width = weight.size(1);
  TORCH_CHECK(dim % 8 == 0, "dim must be a multiple of 8");

  const bool is_varlen = query_start_loc.has_value();
  TORCH_CHECK(x.dim() == 2 || (!is_varlen && x.dim() == 3),
              "x must be 2D (or 3D without query_start_loc)");
  TORCH_CHECK(out.sizes() == x.sizes(), "out/x shape mismatch");
  for (const torch::Tensor* t : {&x, static_cast<const torch::Tensor*>(&out)}) {
    TORCH_CHECK(t->scalar_type() == ScalarType::BFloat16 && t->size(1) == dim &&
                    t->stride(1) == 1 && t->stride(0) % 8 == 0,
                "x/out must be bf16 with unit feature stride");
    if (t->dim() == 3)
      TORCH_CHECK(t->size(2) == 1 || t->stride(2) % 8 == 0,
                  "3D x/out token stride must be 8-element aligned");
  }
  if (bias)
    TORCH_CHECK(bias->scalar_type() == ScalarType::BFloat16 && bias->is_contiguous() &&
                    bias->numel() == dim,
                "bias must be contiguous bf16 [dim]");
  TORCH_CHECK(conv_states.scalar_type() == ScalarType::BFloat16 && conv_states.dim() == 3 &&
                  conv_states.size(1) == dim && conv_states.size(2) >= width - 1,
              "conv_states must be bf16 [lines, dim, >= W - 1]");
  if (conv_state_indices)
    TORCH_CHECK(conv_state_indices->scalar_type() == ScalarType::Int &&
                    (conv_state_indices->dim() == 1 ||
                     (conv_state_indices->dim() == 2 && conv_state_indices->size(1) >= 1)),
                "conv_state_indices must be 1D or non-empty 2D int32");

  int64_t batch = x.size(0);
  if (is_varlen) {
    TORCH_CHECK(conv_state_indices.has_value(),
                "query_start_loc requires conv_state_indices");
    TORCH_CHECK(query_start_loc->scalar_type() == ScalarType::Int &&
                    query_start_loc->dim() == 1 && query_start_loc->is_contiguous(),
                "query_start_loc must be contiguous 1D int32");
    batch = conv_state_indices->size(0);
    TORCH_CHECK(query_start_loc->numel() >= batch + 1,
                "query_start_loc must have at least batch + 1 entries");
  } else if (conv_state_indices) {
    TORCH_CHECK(conv_state_indices->size(0) >= batch,
                "conv_state_indices shorter than batch");
  } else {
    TORCH_CHECK(conv_states.size(0) >= batch,
                "conv_states has fewer lines than batch");
  }

  if (num_accepted_tokens)
    TORCH_CHECK(num_accepted_tokens->scalar_type() == ScalarType::Int &&
                    num_accepted_tokens->dim() == 1 &&
                    num_accepted_tokens->numel() >= batch,
                "num_accepted_tokens must be 1D int32 [>= batch]");

  const int64_t ntok = x.size(0);
  const int64_t seqlen = (!is_varlen && x.dim() == 3) ? x.size(2) : 1;
  if (batch == 0 || dim == 0 || ntok == 0 || seqlen == 0) return;

  const int64_t nfb = (dim + kFeatPerBlock - 1) / kFeatPerBlock;
  TORCH_CHECK(batch < (int64_t(1) << 31) && nfb <= 65535, "grid too large");

  ConvUpdateParams p{};
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.x = reinterpret_cast<const uint16_t*>(x.data_ptr());
  p.w = reinterpret_cast<const uint16_t*>(weight.data_ptr());
  p.bias = bias ? reinterpret_cast<const uint16_t*>(bias->data_ptr()) : nullptr;
  p.st = reinterpret_cast<uint16_t*>(conv_states.data_ptr());
  p.indices = conv_state_indices ? conv_state_indices->data_ptr<int32_t>() : nullptr;
  p.nacc = num_accepted_tokens ? num_accepted_tokens->data_ptr<int32_t>() : nullptr;
  p.qsl = is_varlen ? query_start_loc->data_ptr<int32_t>() : nullptr;
  p.o_seq = is_varlen ? 0 : out.stride(0);
  p.o_tok = is_varlen ? out.stride(0) : (out.dim() == 3 ? out.stride(2) : 0);
  p.x_seq = is_varlen ? 0 : x.stride(0);
  p.x_tok = is_varlen ? x.stride(0) : (x.dim() == 3 ? x.stride(2) : 0);
  p.s_line = conv_states.stride(0);
  p.s_dim = conv_states.stride(1);
  p.s_tok = conv_states.stride(2);
  p.idx_stride = conv_state_indices ? conv_state_indices->stride(0) : 0;
  p.nacc_stride = num_accepted_tokens ? num_accepted_tokens->stride(0) : 0;
  p.dim = static_cast<int>(dim);
  p.npos = static_cast<int>(conv_states.size(2));
  p.ntok = static_cast<int>(ntok);
  p.batch = static_cast<int>(batch);
  p.seqlen = static_cast<int>(seqlen);
  p.null_block_id = static_cast<int>(null_block_id);
  p.x_aligned = reinterpret_cast<uintptr_t>(p.x) % 16 == 0;
  p.out_aligned = reinterpret_cast<uintptr_t>(p.out) % 16 == 0;
  p.st_vec = p.s_dim == 1 && p.s_tok % 8 == 0 && p.s_line % 8 == 0 &&
             reinterpret_cast<uintptr_t>(p.st) % 16 == 0;
  p.has_null_block = has_null_block;

  const c10::cuda::OptionalCUDAGuard guard(device_of(x));
  auto stream = at::hip::getCurrentHIPStream();
  const dim3 grid{static_cast<unsigned>(batch), static_cast<unsigned>(nfb), 1u};
  if (width == 2)
    dispatch_silu<2>(p, grid, stream, silu);
  else if (width == 3)
    dispatch_silu<3>(p, grid, stream, silu);
  else
    dispatch_silu<4>(p, grid, stream, silu);
}

}  // namespace strix
