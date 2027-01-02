// SPDX-License-Identifier: Apache-2.0
// Derived from vLLM (Copyright contributors to the vLLM project):
// ReplaySSM commit for the Qwen GDN layers of one KV cache group, in one
// launch: the three Triton kernels of strix_vllm/gdn_recoverssm.py's
// GDNRecoverSSMCommitContext.commit (the fork's _prepare_commit_plan_kernel
// and _compact_conv_state_kernel, and _commit_gdn_state_kernel).
//
// Per speculative request b (grid y) and layer (grid z), with the plan computed
// in every block from the same inputs (the plan buffers are written once, by
// block x = 0 of layer 0, for callers that read them):
//   commit_len = clamp(num_accepted[request], 0, query_len, spec_query_len),
//   nothing when the source block is the null block or commit_len is 0;
//   final block = the source block, or in align mode (prefix caching) the
//   block of the new position, plus the block of a crossed boundary.
// Blocks x < HV * (V / rows) replay the recorded window on a `rows` x 128
// slice of one value head's state: h = fma(correction, key, h * decay) per
// accepted token, the decayed state rounded first as the verify kernel rounds
// it (a separate multiply, then an explicit fma, never contracted), storing
// at the boundary token and at the end. The rest copy the conv history (one
// channel per thread, every position loaded before any store: the source and
// destination blocks may be the same). One block owns a state slice from its
// load to its last store, so source == final == boundary is safe.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

// The layers come as integer addresses; global pointers keep their accesses
// global_load / global_store (a generic pointer would make them flat).
#define STRIX_GLOBAL __attribute__((address_space(1)))
template <typename T>
using gptr = STRIX_GLOBAL T*;
template <typename T>
__device__ __forceinline__ gptr<T> global_at(int64_t addr) {
  return reinterpret_cast<gptr<T>>(static_cast<uintptr_t>(addr));
}

// Native vectors: HIP's float4 / uint2 classes have no address-space-1
// constructors or assignment.
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));

template <typename StateT>
__device__ __forceinline__ float4 load4(const STRIX_GLOBAL StateT* s);
template <>
__device__ __forceinline__ float4 load4<float>(const STRIX_GLOBAL float* s) {
  const f32x4 v = *reinterpret_cast<const STRIX_GLOBAL f32x4*>(s);
  return make_float4(v.x, v.y, v.z, v.w);
}
template <>
__device__ __forceinline__ float4 load4<uint16_t>(const STRIX_GLOBAL uint16_t* s) {
  const u32x2 w = *reinterpret_cast<const STRIX_GLOBAL u32x2*>(s);
  return make_float4(bf16_lo(w.x), bf16_hi(w.x), bf16_lo(w.y), bf16_hi(w.y));
}
template <typename StateT>
__device__ __forceinline__ void store4(STRIX_GLOBAL StateT* s, float4 v);
template <>
__device__ __forceinline__ void store4<float>(STRIX_GLOBAL float* s, float4 v) {
  *reinterpret_cast<STRIX_GLOBAL f32x4*>(s) = f32x4{v.x, v.y, v.z, v.w};
}
template <>
__device__ __forceinline__ void store4<uint16_t>(STRIX_GLOBAL uint16_t* s, float4 v) {
  *reinterpret_cast<STRIX_GLOBAL u32x2*>(s) =
      u32x2{pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w)};
}

constexpr int kDim = 128;  // head_k = head_v
constexpr int kThreads = 256, kWarps = kThreads / kWave;
constexpr int kMaxTokens = 8, kMaxHistory = 8;

struct CommitParams {
  // Plan inputs (int32) and their strides.
  const int* num_accepted;
  const int* request_indices;  // nullptr: the speculative requests lead the batch
  const int* state_indices;
  const int* query_start_loc;
  const int* block_table;  // nullptr: no align mode
  const int* num_computed;
  int64_t s_acc, s_req, s_si, s_qsl, s_bt_row, s_bt_col, s_nc;
  int bt_width, mamba_block_size, spec_query_len;
  // Plan outputs.
  int *commit_lens, *final_indices, *boundary_indices, *boundary_lens;
  // Per-layer base addresses and block strides (elements).
  const int64_t *state_addrs, *state_bs, *corr_addrs, *corr_bs, *key_addrs, *key_bs;
  const int64_t *decay_addrs, *decay_bs, *conv_addrs, *conv_bs, *conv_ds, *conv_ts;
  // Strides shared by every layer (elements).
  int64_t st_head, st_v, corr_head, corr_pos, key_head, key_pos, decay_head;
  int heads_per_key, conv_dim, conv_history, state_items;
  int64_t null_block;
};

struct Plan {
  int64_t source, final_idx, boundary_idx;
  int commit_len, boundary_len;
};

// _prepare_commit_plan_kernel, for one request.
__device__ __forceinline__ Plan make_plan(const CommitParams& p, int b) {
  Plan pl;
  pl.source = p.state_indices[b * p.s_si];
  const int bos = p.query_start_loc[b * p.s_qsl];
  const int eos = p.query_start_loc[(b + 1) * p.s_qsl];
  const int query_len = max(eos - bos, 0);
  int commit_len = 0;
  int64_t final_idx = pl.source, boundary_idx = p.null_block;
  int boundary_len = 0;
  if (pl.source > p.null_block && query_len > 0) {
    const int64_t req = p.request_indices ? int64_t(p.request_indices[b * p.s_req]) : int64_t(b);
    const int num_accepted = p.num_accepted[req * p.s_acc];
    commit_len = min(min(max(num_accepted, 0), query_len), p.spec_query_len);
    if (p.block_table && commit_len > 0) {
      const int mbs = p.mamba_block_size;
      const int computed = p.num_computed[req * p.s_nc];
      const int final_computed = computed + commit_len;
      const int final_col = min(max(final_computed - 1, 0) / mbs, p.bt_width - 1);
      const int* row = p.block_table + req * p.s_bt_row;
      final_idx = row[final_col * p.s_bt_col];
      const int next_boundary = (computed / mbs + 1) * mbs;
      boundary_len = next_boundary - computed;
      if (final_computed >= next_boundary)
        boundary_idx = row[int64_t(next_boundary / mbs - 1) * p.s_bt_col];
    }
  }
  const bool valid = pl.source > p.null_block && commit_len > 0;
  pl.commit_len = valid ? commit_len : 0;
  // The plan buffers are int32, as the Triton kernel stores them.
  pl.final_idx = valid ? int64_t(int(final_idx)) : p.null_block;
  pl.boundary_idx = valid ? int64_t(int(boundary_idx)) : p.null_block;
  pl.boundary_len = valid ? boundary_len : 0;
  return pl;
}

template <typename StateT, int kRows>
__device__ __forceinline__ void commit_state(const CommitParams& p, const Plan& pl, int layer,
                                             int item) {
  constexpr int kR = kRows / kWarps;  // rows per thread, kWarps apart
  constexpr int kChunks = kDim / kRows;
  const int hv = item / kChunks, chunk = item % kChunks;
  const int lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
  const int kh = hv / p.heads_per_key;
  const int n = pl.commit_len;
  const int row0 = chunk * kRows + warp;

  // No __restrict__: source, boundary and final may be one block.
  gptr<StateT> state = global_at<StateT>(p.state_addrs[layer]);
  const int64_t bs = p.state_bs[layer];
  const int64_t tile = hv * p.st_head + row0 * p.st_v + lane * 4;
  const int64_t row_step = kWarps * p.st_v;

  float4 h[kR];
  {
    const gptr<StateT> src = state + pl.source * bs + tile;
#pragma unroll
    for (int r = 0; r < kR; ++r) h[r] = load4<StateT>(src + r * row_step);
  }
  const gptr<float> key = global_at<float>(p.key_addrs[layer]) + pl.source * p.key_bs[layer] +
                         kh * p.key_head + lane * 4;
  const gptr<float> corr = global_at<float>(p.corr_addrs[layer]) +
                          pl.source * p.corr_bs[layer] + hv * p.corr_head + row0;
  const gptr<float> decay = global_at<float>(p.decay_addrs[layer]) +
                           pl.source * p.decay_bs[layer] + hv * p.decay_head;
  // Every record of the window up front, next to the state loads.
  float4 kv[kMaxTokens];
  float cv[kMaxTokens][kR], dv[kMaxTokens];
#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t) {
    if (t < n) {
      kv[t] = load4<float>(key + t * p.key_pos);
      dv[t] = decay[t];
#pragma unroll
      for (int r = 0; r < kR; ++r) cv[t][r] = corr[t * p.corr_pos + r * kWarps];
    }
  }
  const bool boundary = p.block_table && pl.boundary_idx > p.null_block;
#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t) {
    if (t < n) {
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        // fma(correction, key, h * decay), the Triton kernel's order: the
        // product rounded, then one fma.
        h[r].x = __builtin_fmaf(cv[t][r], kv[t].x, __fmul_rn(h[r].x, dv[t]));
        h[r].y = __builtin_fmaf(cv[t][r], kv[t].y, __fmul_rn(h[r].y, dv[t]));
        h[r].z = __builtin_fmaf(cv[t][r], kv[t].z, __fmul_rn(h[r].z, dv[t]));
        h[r].w = __builtin_fmaf(cv[t][r], kv[t].w, __fmul_rn(h[r].w, dv[t]));
      }
      if (boundary && t + 1 == pl.boundary_len) {
        const gptr<StateT> dst = state + pl.boundary_idx * bs + tile;
#pragma unroll
        for (int r = 0; r < kR; ++r) store4<StateT>(dst + r * row_step, h[r]);
      }
    }
  }
  const gptr<StateT> dst = state + pl.final_idx * bs + tile;
#pragma unroll
  for (int r = 0; r < kR; ++r) store4<StateT>(dst + r * row_step, h[r]);
}

// _compact_conv_state_kernel: the last conv_history positions of the window
// (ending at the last accepted token) become the history, at the final block
// and, in align mode, at a crossed boundary's block.
template <typename ConvT>
__device__ __forceinline__ void compact_conv(const CommitParams& p, const Plan& pl, int layer,
                                             int item) {
  const int d = item * kThreads + threadIdx.x;
  if (d >= p.conv_dim) return;
  const gptr<ConvT> conv = global_at<ConvT>(p.conv_addrs[layer]);
  const int64_t bs = p.conv_bs[layer], ds = p.conv_ds[layer], ts = p.conv_ts[layer];
  const int hist = p.conv_history;
  const gptr<ConvT> src = conv + pl.source * bs + d * ds;
  ConvT fin[kMaxHistory], bnd[kMaxHistory];
  const bool boundary = p.block_table && pl.boundary_idx > p.null_block;
#pragma unroll
  for (int i = 0; i < kMaxHistory; ++i)
    if (i < hist) fin[i] = src[(pl.commit_len - 1 + i) * ts];
  if (boundary) {
#pragma unroll
    for (int i = 0; i < kMaxHistory; ++i)
      if (i < hist) bnd[i] = src[(pl.boundary_len - 1 + i) * ts];
    const gptr<ConvT> dst = conv + pl.boundary_idx * bs + d * ds;
#pragma unroll
    for (int i = 0; i < kMaxHistory; ++i)
      if (i < hist) dst[i * ts] = bnd[i];
  }
  const gptr<ConvT> dst = conv + pl.final_idx * bs + d * ds;
#pragma unroll
  for (int i = 0; i < kMaxHistory; ++i)
    if (i < hist) dst[i * ts] = fin[i];
}

template <typename StateT, typename ConvT, int kRows>
__global__ __launch_bounds__(kThreads) void gdn_recoverssm_commit_kernel(CommitParams p) {
  const int item = blockIdx.x, b = blockIdx.y, layer = blockIdx.z;
  const Plan pl = make_plan(p, b);
  if (item == 0 && layer == 0 && threadIdx.x == 0) {
    p.commit_lens[b] = pl.commit_len;
    p.final_indices[b] = int(pl.final_idx);
    p.boundary_indices[b] = int(pl.boundary_idx);
    p.boundary_lens[b] = pl.boundary_len;
  }
  if (pl.commit_len == 0 || pl.final_idx <= p.null_block) return;
  if (item < p.state_items)
    commit_state<StateT, kRows>(p, pl, layer, item);
  else
    compact_conv<ConvT>(p, pl, layer, item - p.state_items);
}

const int* idx_ptr(const torch::Tensor& t, const char* what) {
  TORCH_CHECK(t.scalar_type() == at::kInt && t.dim() == 1, "gdn_recoverssm_commit: ", what,
              " must be a 1-D int32 tensor");
  return t.data_ptr<int>();
}

const int64_t* layer_ptr(const torch::Tensor& t, int64_t layers, const char* what) {
  TORCH_CHECK(t.scalar_type() == at::kLong && t.is_contiguous() && t.numel() == layers,
              "gdn_recoverssm_commit: ", what, " must be a contiguous int64 [layers] tensor");
  return t.data_ptr<int64_t>();
}

template <typename StateT, typename ConvT>
void launch(const CommitParams& p, dim3 grid, int rows, hipStream_t stream) {
  if (rows == 64)
    gdn_recoverssm_commit_kernel<StateT, ConvT, 64><<<grid, kThreads, 0, stream>>>(p);
  else
    gdn_recoverssm_commit_kernel<StateT, ConvT, 32><<<grid, kThreads, 0, stream>>>(p);
}

}  // namespace

void gdn_recoverssm_commit(
    const torch::Tensor& num_accepted, const std::optional<torch::Tensor>& request_indices,
    const torch::Tensor& state_indices, const torch::Tensor& query_start_loc,
    const std::optional<torch::Tensor>& block_table,
    const std::optional<torch::Tensor>& num_computed, torch::Tensor& commit_lens,
    torch::Tensor& final_indices, torch::Tensor& boundary_indices,
    torch::Tensor& boundary_lens, torch::Tensor& state, const torch::Tensor& state_addrs,
    const torch::Tensor& state_block_strides, const torch::Tensor& correction,
    const torch::Tensor& correction_addrs, const torch::Tensor& correction_block_strides,
    const torch::Tensor& keys, const torch::Tensor& key_addrs,
    const torch::Tensor& key_block_strides, const torch::Tensor& decays,
    const torch::Tensor& decay_addrs, const torch::Tensor& decay_block_strides,
    torch::Tensor& conv, const torch::Tensor& conv_addrs,
    const torch::Tensor& conv_block_strides, const torch::Tensor& conv_dim_strides,
    const torch::Tensor& conv_token_strides, int64_t conv_history, int64_t spec_query_len,
    int64_t mamba_block_size, int64_t null_block, int64_t rows) {
  const int64_t batch = state_indices.size(0);
  if (batch == 0) return;
  const int64_t layers = state_addrs.numel();
  TORCH_CHECK(layers > 0, "gdn_recoverssm_commit: no layers");
  TORCH_CHECK(state.dim() == 4 && state.size(2) == kDim && state.size(3) == kDim &&
                  state.stride(3) == 1,
              "gdn_recoverssm_commit: state must be [blocks, HV, 128, 128], key dim contiguous");
  TORCH_CHECK(state.scalar_type() == at::kFloat || state.scalar_type() == at::kBFloat16,
              "gdn_recoverssm_commit: state must be float32 or bfloat16");
  const int64_t state_es = state.element_size();
  const int64_t state_vec = 4 * state_es;
  TORCH_CHECK(reinterpret_cast<uintptr_t>(state.data_ptr()) % state_vec == 0 &&
                  (state.stride(0) * state_es) % state_vec == 0 &&
                  (state.stride(1) * state_es) % state_vec == 0 &&
                  (state.stride(2) * state_es) % state_vec == 0,
              "gdn_recoverssm_commit: state rows and strides must be 4-element aligned");
  const int64_t hv = state.size(1);
  TORCH_CHECK(keys.dim() == 4 && keys.size(3) == kDim && hv % keys.size(1) == 0,
              "gdn_recoverssm_commit: keys must be [blocks, H, spec, 128] with HV % H == 0");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(keys.data_ptr()) % 16 == 0 &&
                  keys.stride(0) % 4 == 0 && keys.stride(1) % 4 == 0 && keys.stride(2) % 4 == 0,
              "gdn_recoverssm_commit: keys rows and strides must be 16-byte aligned");
  TORCH_CHECK(correction.dim() == 4 && correction.size(1) == hv && correction.size(3) == kDim &&
                  decays.dim() == 3 && decays.size(1) == hv,
              "gdn_recoverssm_commit: correction / decays shapes do not match the state");
  for (const auto* r : {&correction, &keys, &decays})
    TORCH_CHECK(r->scalar_type() == at::kFloat && r->stride(-1) == 1,
                "gdn_recoverssm_commit: records must be float32, contiguous per row");
  TORCH_CHECK(spec_query_len >= 1 && spec_query_len <= kMaxTokens &&
                  correction.size(2) == spec_query_len && keys.size(2) == spec_query_len &&
                  decays.size(2) == spec_query_len,
              "gdn_recoverssm_commit: windows of 1..8 tokens");
  TORCH_CHECK(conv.dim() == 3 && conv_history >= 1 && conv_history <= kMaxHistory &&
                  (conv.element_size() == 2 || conv.element_size() == 4),
              "gdn_recoverssm_commit: conv state [blocks, dim, len], 2- or 4-byte, history <= 8");
  TORCH_CHECK(rows == 32 || rows == 64, "gdn_recoverssm_commit: rows must be 32 or 64");
  TORCH_CHECK(query_start_loc.size(0) >= batch + 1 && commit_lens.size(0) >= batch &&
                  final_indices.size(0) >= batch && boundary_indices.size(0) >= batch &&
                  boundary_lens.size(0) >= batch,
              "gdn_recoverssm_commit: plan buffers or query_start_loc too short");
  TORCH_CHECK(block_table.has_value() == num_computed.has_value(),
              "gdn_recoverssm_commit: align mode needs block_table and num_computed");

  CommitParams p{};
  p.num_accepted = idx_ptr(num_accepted, "num_accepted");
  p.s_acc = num_accepted.stride(0);
  if (request_indices) {
    p.request_indices = idx_ptr(*request_indices, "request_indices");
    p.s_req = request_indices->stride(0);
  }
  p.state_indices = idx_ptr(state_indices, "state_indices");
  p.s_si = state_indices.stride(0);
  p.query_start_loc = idx_ptr(query_start_loc, "query_start_loc");
  p.s_qsl = query_start_loc.stride(0);
  p.mamba_block_size = 1;
  p.bt_width = 1;
  if (block_table) {
    TORCH_CHECK(block_table->scalar_type() == at::kInt && block_table->dim() == 2,
                "gdn_recoverssm_commit: block_table must be 2-D int32");
    TORCH_CHECK(mamba_block_size >= spec_query_len,
                "gdn_recoverssm_commit: align block size must cover one window");
    p.block_table = block_table->data_ptr<int>();
    p.s_bt_row = block_table->stride(0);
    p.s_bt_col = block_table->stride(1);
    p.bt_width = block_table->size(1);
    p.num_computed = idx_ptr(*num_computed, "num_computed");
    p.s_nc = num_computed->stride(0);
    p.mamba_block_size = mamba_block_size;
  }
  p.spec_query_len = spec_query_len;
  for (auto* t : {&commit_lens, &final_indices, &boundary_indices, &boundary_lens})
    TORCH_CHECK(t->scalar_type() == at::kInt && t->is_contiguous(),
                "gdn_recoverssm_commit: plan buffers must be contiguous int32");
  p.commit_lens = commit_lens.data_ptr<int>();
  p.final_indices = final_indices.data_ptr<int>();
  p.boundary_indices = boundary_indices.data_ptr<int>();
  p.boundary_lens = boundary_lens.data_ptr<int>();
  p.state_addrs = layer_ptr(state_addrs, layers, "state_addrs");
  p.state_bs = layer_ptr(state_block_strides, layers, "state_block_strides");
  p.corr_addrs = layer_ptr(correction_addrs, layers, "correction_addrs");
  p.corr_bs = layer_ptr(correction_block_strides, layers, "correction_block_strides");
  p.key_addrs = layer_ptr(key_addrs, layers, "key_addrs");
  p.key_bs = layer_ptr(key_block_strides, layers, "key_block_strides");
  p.decay_addrs = layer_ptr(decay_addrs, layers, "decay_addrs");
  p.decay_bs = layer_ptr(decay_block_strides, layers, "decay_block_strides");
  p.conv_addrs = layer_ptr(conv_addrs, layers, "conv_addrs");
  p.conv_bs = layer_ptr(conv_block_strides, layers, "conv_block_strides");
  p.conv_ds = layer_ptr(conv_dim_strides, layers, "conv_dim_strides");
  p.conv_ts = layer_ptr(conv_token_strides, layers, "conv_token_strides");
  p.st_head = state.stride(1);
  p.st_v = state.stride(2);
  p.corr_head = correction.stride(1);
  p.corr_pos = correction.stride(2);
  p.key_head = keys.stride(1);
  p.key_pos = keys.stride(2);
  p.decay_head = decays.stride(1);
  p.heads_per_key = hv / keys.size(1);
  p.conv_dim = conv.size(1);
  p.conv_history = conv_history;
  p.state_items = hv * (kDim / rows);
  p.null_block = null_block;

  const int conv_items = (p.conv_dim + kThreads - 1) / kThreads;
  const dim3 grid(p.state_items + conv_items, batch, layers);
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  const bool f32 = state.scalar_type() == at::kFloat, c4 = conv.element_size() == 4;
  if (f32 && c4)
    launch<float, uint32_t>(p, grid, rows, stream);
  else if (f32)
    launch<float, uint16_t>(p, grid, rows, stream);
  else if (c4)
    launch<uint16_t, uint32_t>(p, grid, rows, stream);
  else
    launch<uint16_t, uint16_t>(p, grid, rows, stream);
}

}  // namespace strix
