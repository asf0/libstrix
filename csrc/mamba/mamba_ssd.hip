// SPDX-License-Identifier: GPL-3.0-only
// Native gfx1151 SSD chunk cumulative-sum and inter-chunk state passing.
// Cascade uses FP32 SSD state and BF16/FP32 dt; unsupported layouts stay on
// vLLM's Triton implementations in the Python wrapper.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <type_traits>

#include "../strix_common.h"

namespace strix {
namespace {

__device__ __forceinline__ float load_float(const float* p) { return *p; }
__device__ __forceinline__ float load_float(const uint16_t* p) {
  return __uint_as_float(uint32_t(*p) << 16);
}

__device__ __forceinline__ float softplus(float x) {
  return x <= 20.f ? log1pf(__expf(x)) : x;
}

template <typename T, typename U, typename V>
__global__ __launch_bounds__(32) void mamba_chunk_cumsum_kernel(
    const T* __restrict__ dt, int64_t ldt,
    const U* __restrict__ A, const V* __restrict__ dt_bias,
    const int32_t* __restrict__ cu, float* __restrict__ dt_out,
    float* __restrict__ dA_cumsum, int nheads, int nchunks, int chunk_size,
    bool dt_softplus, float dt_min, float dt_max) {
  const int c = blockIdx.x;
  const int h = blockIdx.y * 32 + threadIdx.x;
  if (h >= nheads) return;
  const int begin = cu[c], end = cu[c + 1];
  const int length = end - begin;
  const int64_t out_base = (int64_t(h) * nchunks + c) * chunk_size;
  const float a_val = load_float(A + h);
  const float bias_val = dt_bias != nullptr ? load_float(dt_bias + h) : 0.f;
  float sum = 0.f;
  for (int i = 0; i < chunk_size; ++i) {
    float d = 0.f;
    if (i < length) d = load_float(dt + int64_t(begin + i) * ldt + h);
    if (dt_bias != nullptr) d += bias_val;
    if (dt_softplus) d = softplus(d);
    d = fminf(fmaxf(d, dt_min), dt_max);
    if (i >= length) d = 0.f;
    dt_out[out_base + i] = d;
    sum += d * a_val;
    dA_cumsum[out_base + i] = sum;
  }
}

__global__ __launch_bounds__(256) void mamba_state_passing_kernel(
    const float* __restrict__ states, int64_t states_chunk, int64_t states_head,
    int64_t states_dim, const float* __restrict__ dA_cumsum, int64_t dA_head,
    int64_t dA_chunk, int64_t dA_c, const int32_t* __restrict__ last_chunk_indices,
    const float* __restrict__ initial_states, int64_t init_batch, int64_t init_head,
    int64_t init_dim, float* __restrict__ out, float* __restrict__ final_states,
    int64_t final_slot, int64_t final_head, int64_t final_dim,
    const int32_t* __restrict__ final_state_indices, int64_t final_indices_stride,
    int nchunks, int nheads, int dim, int chunk_size) {
  const int b = blockIdx.y, h = blockIdx.z;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= dim) return;
  const int chunk_end = last_chunk_indices[b] + 1;
  const int chunk_start = (b > 0 ? last_chunk_indices[b - 1] : -1) + 1;
  float state = initial_states != nullptr
                    ? initial_states[int64_t(b) * init_batch + int64_t(h) * init_head +
                                     int64_t(i) * init_dim]
                    : 0.f;
  for (int c = chunk_start; c < chunk_end; ++c) {
    const float incoming = states[int64_t(c) * states_chunk + int64_t(h) * states_head +
                                  int64_t(i) * states_dim];
    const float dA = dA_cumsum[int64_t(h) * dA_head + int64_t(c) * dA_chunk +
                               int64_t(chunk_size - 1) * dA_c];
    state = __builtin_amdgcn_exp2f(dA * 1.4426950408889634f) * state + incoming;
    out[(int64_t(c) * nheads + h) * dim + i] = state;
  }
  if (final_states != nullptr) {
    const int slot = final_state_indices[int64_t(b) * final_indices_stride];
    final_states[int64_t(slot) * final_slot + int64_t(h) * final_head +
                 int64_t(i) * final_dim] = state;
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> mamba_chunk_cumsum(
    const torch::Tensor& dt, const torch::Tensor& A,
    const std::optional<torch::Tensor>& dt_bias,
    const torch::Tensor& cu_chunk_seqlens, int64_t chunk_size, bool dt_softplus,
    double dt_min, double dt_max) {
  TORCH_CHECK(dt.dim() == 2 && A.dim() == 1 && cu_chunk_seqlens.dim() == 1,
              "mamba_chunk_cumsum: expected dt [S,H], A [H], cu [K+1]");
  TORCH_CHECK(dt.stride(1) == 1 && A.is_contiguous() &&
                  cu_chunk_seqlens.scalar_type() == at::kInt &&
                  cu_chunk_seqlens.is_contiguous(),
              "mamba_chunk_cumsum: dt head stride must be 1; A/cu must be contiguous int32");
  const auto a_type = A.scalar_type();
  const auto bias_type = dt_bias ? dt_bias->scalar_type() : at::kFloat;
  TORCH_CHECK((a_type == at::kFloat || a_type == at::kBFloat16) &&
                  (bias_type == at::kFloat || bias_type == at::kBFloat16) &&
                  (!dt_bias.has_value() || dt_bias->is_contiguous()),
              "mamba_chunk_cumsum: A and dt_bias must be contiguous bf16 or fp32");
  TORCH_CHECK(dt.scalar_type() == at::kBFloat16 || dt.scalar_type() == at::kFloat,
              "mamba_chunk_cumsum: dt must be bf16 or fp32");
  TORCH_CHECK(chunk_size > 0 && chunk_size <= INT32_MAX,
              "mamba_chunk_cumsum: invalid chunk_size");
  const int64_t nheads = dt.size(1), nchunks = cu_chunk_seqlens.numel() - 1;
  TORCH_CHECK(A.size(0) == nheads && nchunks >= 0,
              "mamba_chunk_cumsum: A/head or chunk count mismatch");
  if (dt_bias) TORCH_CHECK(dt_bias->numel() == nheads, "dt_bias shape mismatch");
  auto options = dt.options().dtype(at::kFloat);
  torch::Tensor dt_out = at::empty({nheads, nchunks, chunk_size}, options);
  torch::Tensor dA_cumsum = at::empty({nheads, nchunks, chunk_size}, options);
  if (nheads == 0 || nchunks == 0) return {dA_cumsum, dt_out};
  const int64_t threads = 32, blocks = (nheads + threads - 1) / threads;
  TORCH_CHECK(nchunks < (int64_t(1) << 31) && blocks <= 65535,
              "mamba_chunk_cumsum: grid limit exceeded");
  const dim3 grid(static_cast<unsigned>(nchunks), static_cast<unsigned>(blocks));
  auto stream = at::hip::getCurrentHIPStream();
  const void* bias = dt_bias ? dt_bias->data_ptr() : nullptr;
  auto launch = [&](auto dt_tag, auto a_tag, auto bias_tag) {
    using T = decltype(dt_tag);
    using U = decltype(a_tag);
    using V = decltype(bias_tag);
    mamba_chunk_cumsum_kernel<T, U, V><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const T*>(dt.data_ptr()), dt.stride(0),
        reinterpret_cast<const U*>(A.data_ptr()),
        bias ? reinterpret_cast<const V*>(bias) : nullptr,
        cu_chunk_seqlens.data_ptr<int32_t>(), dt_out.data_ptr<float>(),
        dA_cumsum.data_ptr<float>(), nheads, nchunks, chunk_size, dt_softplus,
        dt_min, dt_max);
  };
  if (dt.scalar_type() == at::kBFloat16) {
    if (a_type == at::kBFloat16) {
      if (bias_type == at::kBFloat16) launch(uint16_t{}, uint16_t{}, uint16_t{});
      else launch(uint16_t{}, uint16_t{}, float{});
    } else {
      if (bias_type == at::kBFloat16) launch(uint16_t{}, float{}, uint16_t{});
      else launch(uint16_t{}, float{}, float{});
    }
  } else {
    if (a_type == at::kBFloat16) {
      if (bias_type == at::kBFloat16) launch(float{}, uint16_t{}, uint16_t{});
      else launch(float{}, uint16_t{}, float{});
    } else {
      if (bias_type == at::kBFloat16) launch(float{}, float{}, uint16_t{});
      else launch(float{}, float{}, float{});
    }
  }
  return {dA_cumsum, dt_out};
}

torch::Tensor mamba_state_passing(
    const torch::Tensor& states, const torch::Tensor& dA_cumsum,
    const torch::Tensor& last_chunk_indices,
    const std::optional<torch::Tensor>& initial_states,
    const std::optional<torch::Tensor>& final_states,
    const std::optional<torch::Tensor>& final_state_indices) {
  TORCH_CHECK(states.dim() == 3 && dA_cumsum.dim() == 3 &&
                  last_chunk_indices.dim() == 1,
              "mamba_state_passing: expected states/dA [K,H,D] and last [B]");
  TORCH_CHECK(states.scalar_type() == at::kFloat &&
                  dA_cumsum.scalar_type() == at::kFloat &&
                  last_chunk_indices.scalar_type() == at::kInt &&
                  last_chunk_indices.is_contiguous(),
              "mamba_state_passing: states/dA must be fp32; last must be contiguous int32");
  const int64_t nchunks = states.size(0), nheads = states.size(1), dim = states.size(2);
  TORCH_CHECK(dA_cumsum.size(0) == nheads && dA_cumsum.size(1) == nchunks &&
                  dA_cumsum.size(2) > 0,
              "mamba_state_passing: dA_cumsum shape mismatch");
  const int64_t batch = last_chunk_indices.numel(), chunk_size = dA_cumsum.size(2);
  if (initial_states) {
    TORCH_CHECK(initial_states->dim() == 3 && initial_states->scalar_type() == at::kFloat &&
                    initial_states->size(0) == batch &&
                    initial_states->size(1) == nheads && initial_states->size(2) == dim,
                "mamba_state_passing: initial_states shape mismatch");
  }
  TORCH_CHECK(final_states.has_value() == final_state_indices.has_value(),
              "mamba_state_passing: final_states and final_state_indices must be paired");
  if (final_states) {
    TORCH_CHECK(final_states->dim() == 3 && final_states->scalar_type() == at::kFloat &&
                    final_states->size(1) == nheads &&
                    final_states->size(2) == dim &&
                    final_state_indices->dim() == 1 &&
                    final_state_indices->scalar_type() == at::kInt &&
                    final_state_indices->numel() == batch,
                "mamba_state_passing: final state shape/index mismatch");
  }
  torch::Tensor out = at::empty(states.sizes(), states.options().dtype(at::kFloat));
  if (states.numel() == 0 || batch == 0 || nheads == 0) return out;
  TORCH_CHECK(batch <= 65535 && nheads <= 65535,
              "mamba_state_passing: grid y/z limit exceeded");
  const dim3 grid((dim + 255) / 256, batch, nheads);
  mamba_state_passing_kernel<<<grid, 256, 0, at::hip::getCurrentHIPStream()>>>(
      states.data_ptr<float>(), states.stride(0), states.stride(1), states.stride(2),
      dA_cumsum.data_ptr<float>(), dA_cumsum.stride(0), dA_cumsum.stride(1),
      dA_cumsum.stride(2), last_chunk_indices.data_ptr<int32_t>(),
      initial_states ? initial_states->data_ptr<float>() : nullptr,
      initial_states ? initial_states->stride(0) : 0,
      initial_states ? initial_states->stride(1) : 0,
      initial_states ? initial_states->stride(2) : 0, out.data_ptr<float>(),
      final_states ? final_states->data_ptr<float>() : nullptr,
      final_states ? final_states->stride(0) : 0,
      final_states ? final_states->stride(1) : 0,
      final_states ? final_states->stride(2) : 0,
      final_state_indices ? final_state_indices->data_ptr<int32_t>() : nullptr,
      final_state_indices ? final_state_indices->stride(0) : 0,
      nchunks, nheads, dim, chunk_size);
  return out;
}

struct SelectiveParams {
  float* state;
  void* out;
  const void* x;
  const void* dt;
  const void* A;
  const void* B;
  const void* C;
  const void* D;
  const void* dt_bias;
  const int32_t* state_indices;
  const int32_t* dst_indices;
  int64_t state_slot, state_head, state_dim, state_dstate;
  int64_t x_batch, x_head, x_dim;
  int64_t out_batch, out_head, out_dim;
  int64_t dt_batch, dt_head;
  int64_t A_head, D_head, dt_bias_head;
  int64_t B_batch, B_group, B_dstate;
  int64_t C_batch, C_group, C_dstate;
  int64_t state_indices_batch;
  int64_t dst_indices_batch;
  int nheads, ngroups, dim, dstate, null_block_id;
  bool dt_softplus, x_bf16, a_bf16, v_bf16;
};

template <bool BF16>
__device__ __forceinline__ float load_typed(const void* p) {
  if constexpr (BF16) {
    return __uint_as_float(uint32_t(*reinterpret_cast<const uint16_t*>(p)) << 16);
  } else {
    return *reinterpret_cast<const float*>(p);
  }
}

template <bool BF16>
__device__ __forceinline__ void store_typed(void* p, float value) {
  if constexpr (BF16) {
    *reinterpret_cast<uint16_t*>(p) = static_cast<uint16_t>(pack_bf16x2(value, 0.f) & 0xffffu);
  } else {
    *reinterpret_cast<float*>(p) = value;
  }
}

template <bool BF16>
__device__ __forceinline__ const char* ptr_offset(const void* p, int64_t elements) {
  return static_cast<const char*>(p) + elements * (BF16 ? 2 : 4);
}

template <bool BF16>
__device__ __forceinline__ char* ptr_offset(void* p, int64_t elements) {
  return static_cast<char*>(p) + elements * (BF16 ? 2 : 4);
}

template <bool X_BF16, bool A_BF16, bool V_BF16>
__global__ __launch_bounds__(256) void mamba_selective_scan_update_kernel(
    const SelectiveParams p) {
  const int tid = threadIdx.x;
  const int wave = tid / 32, lane = tid % 32;
  const int i = blockIdx.x * 8 + wave;
  const int b = blockIdx.y, h = blockIdx.z;
  const int state_idx = p.state_indices[b * p.state_indices_batch];
  const int dst_idx = p.dst_indices[b * p.dst_indices_batch];
  const bool valid_slot = state_idx >= 0 && dst_idx >= 0 &&
                          state_idx != p.null_block_id && dst_idx != p.null_block_id;
  const int group = h / (p.nheads / p.ngroups);
  extern __shared__ float s_bc[];
  __shared__ float s_dt, s_dA, s_D;
  float* s_B = s_bc;
  float* s_C = s_bc + p.dstate;

  // All eight waves in a block share the same head's dt/A/D and B/C vectors.
  // Initialize them once, then barrier before any early return so tail and
  // invalid-slot blocks cannot deadlock other waves.
  if (tid == 0) {
    s_dt = 0.f;
    s_dA = 0.f;
    s_D = 0.f;
    if (valid_slot) {
      float dt = load_typed<X_BF16>(
          ptr_offset<X_BF16>(p.dt, b * p.dt_batch + h * p.dt_head));
      if (p.dt_bias != nullptr)
        dt += load_typed<V_BF16>(ptr_offset<V_BF16>(p.dt_bias, h * p.dt_bias_head));
      if (p.dt_softplus) dt = softplus(dt);
      s_dt = dt;
      s_dA = __builtin_amdgcn_exp2f(
          load_typed<A_BF16>(ptr_offset<A_BF16>(p.A, h * p.A_head)) * dt *
          1.4426950408889634f);
      s_D = load_typed<V_BF16>(ptr_offset<V_BF16>(p.D, h * p.D_head));
    }
  }
  if (tid < p.dstate) {
    if (valid_slot) {
      s_B[tid] = load_typed<X_BF16>(
          ptr_offset<X_BF16>(p.B, b * p.B_batch + group * p.B_group + tid * p.B_dstate));
      s_C[tid] = load_typed<X_BF16>(
          ptr_offset<X_BF16>(p.C, b * p.C_batch + group * p.C_group + tid * p.C_dstate));
    } else {
      s_B[tid] = 0.f;
      s_C[tid] = 0.f;
    }
  }
  barrier();
  if (i >= p.dim || !valid_slot) return;

  const float x = load_typed<X_BF16>(
      ptr_offset<X_BF16>(p.x, b * p.x_batch + h * p.x_head + i * p.x_dim));
  const float dt = s_dt, dA = s_dA, D = s_D;
  float dot = 0.f;
  const int n0 = lane * 4;
  const float* old_base = reinterpret_cast<const float*>(
      ptr_offset<false>(p.state, state_idx * p.state_slot + h * p.state_head +
                                    i * p.state_dim + n0 * p.state_dstate));
  float* dst_base = reinterpret_cast<float*>(
      ptr_offset<false>(p.state, dst_idx * p.state_slot + h * p.state_head +
                                    i * p.state_dim + n0 * p.state_dstate));
  const bool vector_state = p.state_dstate == 1 && (p.dstate & 3) == 0 &&
                            n0 < p.dstate &&
                            (reinterpret_cast<uintptr_t>(old_base) & 15) == 0 &&
                            (reinterpret_cast<uintptr_t>(dst_base) & 15) == 0;
  if (vector_state) {
    const float4 old = *reinterpret_cast<const float4*>(old_base);
    float4 updated;
    updated.x = old.x * dA + (s_B[n0] * dt) * x;
    updated.y = old.y * dA + (s_B[n0 + 1] * dt) * x;
    updated.z = old.z * dA + (s_B[n0 + 2] * dt) * x;
    updated.w = old.w * dA + (s_B[n0 + 3] * dt) * x;
    dot += updated.x * s_C[n0];
    dot += updated.y * s_C[n0 + 1];
    dot += updated.z * s_C[n0 + 2];
    dot += updated.w * s_C[n0 + 3];
    *reinterpret_cast<float4*>(dst_base) = updated;
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int n = n0 + j;
      if (n >= p.dstate) continue;
      const float old = *reinterpret_cast<const float*>(old_base + j * p.state_dstate);
      const float bv = s_B[n];
      const float cv = s_C[n];
      const float updated = old * dA + (bv * dt) * x;
      dot += updated * cv;
      *reinterpret_cast<float*>(dst_base + j * p.state_dstate) = updated;
    }
  }
  dot = group_sum<32>(dot);
  if (lane == 0) {
    store_typed<X_BF16>(
        ptr_offset<X_BF16>(p.out, b * p.out_batch + h * p.out_head + i * p.out_dim),
        dot + x * D);
  }
}

void mamba_selective_scan_update(
    torch::Tensor& out, torch::Tensor& state, const torch::Tensor& x,
    const torch::Tensor& dt, const torch::Tensor& A, const torch::Tensor& B,
    const torch::Tensor& C, const torch::Tensor& D,
    const std::optional<torch::Tensor>& dt_bias,
    const torch::Tensor& state_batch_indices,
    const torch::Tensor& dst_state_batch_indices, int64_t null_block_id,
    bool dt_softplus) {
  TORCH_CHECK(state.dim() == 4 && x.dim() == 3 && dt.sizes() == x.sizes() &&
                  out.sizes() == x.sizes() && A.dim() == 3 && B.dim() == 3 &&
                  C.dim() == 3 && D.dim() == 2,
              "mamba_selective_scan_update: bad ranks");
  TORCH_CHECK(state.scalar_type() == at::kFloat &&
                  x.scalar_type() == dt.scalar_type() &&
                  x.scalar_type() == out.scalar_type() &&
                  x.scalar_type() == B.scalar_type() &&
                  x.scalar_type() == C.scalar_type() &&
                  (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat) &&
                  (A.scalar_type() == at::kBFloat16 || A.scalar_type() == at::kFloat) &&
                  (D.scalar_type() == at::kBFloat16 || D.scalar_type() == at::kFloat) &&
                  (!dt_bias.has_value() || dt_bias->scalar_type() == D.scalar_type()),
              "mamba_selective_scan_update: inconsistent dtypes");
  const int64_t tokens = x.size(0), nheads = state.size(1), dim = state.size(2);
  const int64_t dstate = state.size(3), ngroups = B.size(1);
  TORCH_CHECK(x.size(1) == nheads && x.size(2) == dim &&
                  A.size(0) == nheads && A.size(1) == dim && A.size(2) == dstate &&
                  B.size(0) == tokens && B.size(2) == dstate &&
                  C.sizes() == B.sizes() && D.size(0) == nheads && D.size(1) == dim &&
                  ngroups > 0 && nheads % ngroups == 0,
              "mamba_selective_scan_update: shape mismatch");
  TORCH_CHECK(!dt_bias.has_value() ||
                  (dt_bias->dim() == 2 && dt_bias->size(0) == nheads &&
                   dt_bias->size(1) == dim),
              "mamba_selective_scan_update: dt_bias shape mismatch");
  TORCH_CHECK(dstate > 0 && dstate <= 128,
              "mamba_selective_scan_update: specialized kernel requires 0 < dstate <= 128");
  TORCH_CHECK(A.stride(2) == 0 && A.stride(1) == 0 && dt.stride(2) == 0 &&
                  D.stride(1) == 0 &&
                  (!dt_bias.has_value() || dt_bias->stride(1) == 0),
              "mamba_selective_scan_update: specialized kernel requires tied head dimensions");
  TORCH_CHECK(state_batch_indices.scalar_type() == at::kInt &&
                  dst_state_batch_indices.scalar_type() == at::kInt &&
                  (state_batch_indices.dim() == 1 ||
                   (state_batch_indices.dim() == 2 && state_batch_indices.size(1) == 1)) &&
                  (dst_state_batch_indices.dim() == 1 ||
                   (dst_state_batch_indices.dim() == 2 && dst_state_batch_indices.size(1) == 1)) &&
                  state_batch_indices.size(0) >= tokens &&
                  dst_state_batch_indices.size(0) >= tokens,
              "mamba_selective_scan_update: bad state indices");

  SelectiveParams p{};
  p.state = state.data_ptr<float>();
  p.out = out.data_ptr();
  p.x = x.data_ptr();
  p.dt = dt.data_ptr();
  p.A = A.data_ptr();
  p.B = B.data_ptr();
  p.C = C.data_ptr();
  p.D = D.data_ptr();
  p.dt_bias = dt_bias ? dt_bias->data_ptr() : nullptr;
  p.state_indices = state_batch_indices.data_ptr<int32_t>();
  p.dst_indices = dst_state_batch_indices.data_ptr<int32_t>();
  p.state_slot = state.stride(0);
  p.state_head = state.stride(1);
  p.state_dim = state.stride(2);
  p.state_dstate = state.stride(3);
  p.x_batch = x.stride(0);
  p.x_head = x.stride(1);
  p.x_dim = x.stride(2);
  p.out_batch = out.stride(0);
  p.out_head = out.stride(1);
  p.out_dim = out.stride(2);
  p.dt_batch = dt.stride(0);
  p.dt_head = dt.stride(1);
  p.A_head = A.stride(0);
  p.D_head = D.stride(0);
  p.dt_bias_head = dt_bias ? dt_bias->stride(0) : 0;
  p.B_batch = B.stride(0);
  p.B_group = B.stride(1);
  p.B_dstate = B.stride(2);
  p.C_batch = C.stride(0);
  p.C_group = C.stride(1);
  p.C_dstate = C.stride(2);
  p.state_indices_batch = state_batch_indices.stride(0);
  p.dst_indices_batch = dst_state_batch_indices.stride(0);
  p.nheads = nheads;
  p.ngroups = ngroups;
  p.dim = dim;
  p.dstate = dstate;
  p.null_block_id = null_block_id;
  p.dt_softplus = dt_softplus;
  p.x_bf16 = x.scalar_type() == at::kBFloat16;
  p.a_bf16 = A.scalar_type() == at::kBFloat16;
  p.v_bf16 = D.scalar_type() == at::kBFloat16;
  if (tokens == 0 || nheads == 0 || dim == 0) return;
  TORCH_CHECK(tokens <= 65535 && nheads <= 65535,
              "mamba_selective_scan_update: grid y/z limit exceeded");
  const dim3 grid((dim + 7) / 8, tokens, nheads);
  auto stream = at::hip::getCurrentHIPStream();
  const size_t shared_bytes = 2 * (dstate > 0 ? dstate : 1) * sizeof(float);
  if (p.x_bf16) {
    if (p.a_bf16) {
      if (p.v_bf16)
        mamba_selective_scan_update_kernel<true, true, true><<<grid, 256, shared_bytes, stream>>>(p);
      else
        mamba_selective_scan_update_kernel<true, true, false><<<grid, 256, shared_bytes, stream>>>(p);
    } else {
      if (p.v_bf16)
        mamba_selective_scan_update_kernel<true, false, true><<<grid, 256, shared_bytes, stream>>>(p);
      else
        mamba_selective_scan_update_kernel<true, false, false><<<grid, 256, shared_bytes, stream>>>(p);
    }
  } else {
    if (p.a_bf16) {
      if (p.v_bf16)
        mamba_selective_scan_update_kernel<false, true, true><<<grid, 256, shared_bytes, stream>>>(p);
      else
        mamba_selective_scan_update_kernel<false, true, false><<<grid, 256, shared_bytes, stream>>>(p);
    } else {
      if (p.v_bf16)
        mamba_selective_scan_update_kernel<false, false, true><<<grid, 256, shared_bytes, stream>>>(p);
      else
        mamba_selective_scan_update_kernel<false, false, false><<<grid, 256, shared_bytes, stream>>>(p);
    }
  }
}

}  // namespace strix
