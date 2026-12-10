// SPDX-License-Identifier: GPL-3.0-only
// Qwen4Exp QSA block-index expansion: HIP replacement for vLLM's Triton
// _expand_qsa_indices_kernel (vllm/models/qwen4_exp/amd/ops/qsa.py).
//
// For each query row, expands up to complete_blocks selected compressed blocks
// into compress_ratio consecutive logical token positions each, appends the
// causal tail of the open compression group (at most compress_ratio - 1
// tokens), and pads the remaining columns up to output_width = token_topk +
// compress_ratio - 1 with -1.
//
// One 128-thread workgroup per row with 16-byte (4 x int32) vectorized stores.
// When compress_ratio is a multiple of 4 (all Qwen4Exp models: 4, 16, 64),
// every aligned 4-column output group belongs to one compressed block, so
// block_indices is loaded once per 4 outputs and padding past the tail writes
// {-1, -1, -1, -1} without touching block_indices.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

using i32x4_a4 = int32_t __attribute__((ext_vector_type(4), aligned(4)));

struct IntPtr {
  const int64_t* p64;
  const int32_t* p32;

  __device__ __forceinline__ int64_t load(int64_t i) const {
    return p64 ? p64[i] : static_cast<int64_t>(p32[i]);
  }
};

__device__ __forceinline__ int64_t floor_div_pos(int64_t a, int64_t b) {
  int64_t q = a / b;
  int64_t r = a % b;
  return (r < 0) ? (q - 1) : q;
}

__device__ __forceinline__ int32_t eval_single_col(
    const int32_t* __restrict__ brow, int64_t sb_c, int64_t col,
    int64_t block_topk, int64_t compress_ratio, int64_t expanded_count,
    int64_t tail_start, int64_t max_tail, int64_t seq_len) {
  const bool is_expanded = col < expanded_count;
  int64_t tok;
  bool in_range;
  if (is_expanded) {
    const int64_t rank = col / compress_ratio;
    const int64_t off = col - rank * compress_ratio;
    const int64_t safe_rank = rank < block_topk ? rank : (block_topk - 1);
    const int64_t blk = static_cast<int64_t>(brow[safe_rank * sb_c]);
    tok = blk * compress_ratio + off;
    in_range = true;
  } else {
    const int64_t toff = col - expanded_count;
    tok = tail_start + toff;
    in_range = (toff >= 0) && (toff < max_tail);
  }
  return (in_range && tok >= 0 && tok < seq_len) ? static_cast<int32_t>(tok) : -1;
}

template <int kThreads, bool kDiv4>
__global__ __launch_bounds__(kThreads) void qsa_expand_indices_kernel(
    int32_t* __restrict__ out, int64_t so_r,
    const int32_t* __restrict__ block_indices, int64_t sb_r, int64_t sb_c,
    IntPtr query_positions, IntPtr sequence_lengths, IntPtr token_to_req,
    int64_t num_requests, int64_t block_topk, int64_t compress_ratio,
    int64_t output_width) {
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;

  const int64_t qpos = query_positions.load(row);
  const int64_t req = token_to_req.load(row);
  const bool req_valid = (req >= 0) && (req < num_requests);
  const int64_t seq_len = req_valid ? sequence_lengths.load(req) : 0;

  const int64_t q_blocks = floor_div_pos(qpos + 1, compress_ratio);
  const int64_t s_blocks = floor_div_pos(seq_len, compress_ratio);
  int64_t complete_blocks = q_blocks < s_blocks ? q_blocks : s_blocks;
  if (block_topk < complete_blocks) complete_blocks = block_topk;
  const int64_t expanded_count = complete_blocks * compress_ratio;
  const int64_t tail_start = q_blocks * compress_ratio;
  const int64_t tail_count = (qpos + 1) - tail_start;
  const int64_t max_tail =
      tail_count < (compress_ratio - 1) ? tail_count : (compress_ratio - 1);
  const int64_t active_end = expanded_count + max_tail;

  const int32_t* brow = block_indices + row * sb_r;
  int32_t* orow = out + row * so_r;

  const int64_t n_vec4 = output_width >> 2;
  const i32x4_a4 neg1 = {-1, -1, -1, -1};

  for (int64_t g = tid; g < n_vec4; g += kThreads) {
    const int64_t c0 = g << 2;
    i32x4_a4 v;
    if constexpr (kDiv4) {
      if (c0 < expanded_count) {
        const int64_t rank = c0 / compress_ratio;
        const int64_t off = c0 - rank * compress_ratio;
        const int64_t safe_rank = rank < block_topk ? rank : (block_topk - 1);
        const int64_t blk = static_cast<int64_t>(brow[safe_rank * sb_c]);
        const int64_t base = blk * compress_ratio + off;
        if (base >= 0 && base + 3 < seq_len) {
          const int32_t b32 = static_cast<int32_t>(base);
          v = {b32, b32 + 1, b32 + 2, b32 + 3};
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int64_t t = base + i;
            v[i] = (t >= 0 && t < seq_len) ? static_cast<int32_t>(t) : -1;
          }
        }
      } else if (c0 >= active_end) {
        v = neg1;
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int64_t toff = (c0 + i) - expanded_count;
          const int64_t t = tail_start + toff;
          v[i] = (toff >= 0 && toff < max_tail && t >= 0 && t < seq_len)
                     ? static_cast<int32_t>(t)
                     : -1;
        }
      }
    } else {
      if (c0 >= expanded_count && c0 >= active_end) {
        v = neg1;
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          v[i] = eval_single_col(brow, sb_c, c0 + i, block_topk, compress_ratio,
                                 expanded_count, tail_start, max_tail, seq_len);
        }
      }
    }
    *reinterpret_cast<i32x4_a4*>(orow + c0) = v;
  }

  const int64_t tail_base = n_vec4 << 2;
  const int64_t rem = output_width - tail_base;
  if (tid < rem) {
    const int64_t c = tail_base + tid;
    orow[c] = eval_single_col(brow, sb_c, c, block_topk, compress_ratio,
                              expanded_count, tail_start, max_tail, seq_len);
  }
}

IntPtr make_int_ptr(const torch::Tensor& t, const char* name) {
  if (t.scalar_type() == at::kLong) return {t.data_ptr<int64_t>(), nullptr};
  TORCH_CHECK(t.scalar_type() == at::kInt,
              "qsa_expand_indices: ", name, " must be int32 or int64");
  return {nullptr, t.data_ptr<int32_t>()};
}

}  // namespace

void qsa_expand_indices(torch::Tensor& out,
                        const torch::Tensor& block_indices,
                        const torch::Tensor& query_positions,
                        const torch::Tensor& sequence_lengths,
                        const torch::Tensor& token_to_req,
                        int64_t compress_ratio, int64_t token_topk) {
  TORCH_CHECK(out.is_cuda() && block_indices.is_cuda() &&
                  query_positions.is_cuda() && sequence_lengths.is_cuda() &&
                  token_to_req.is_cuda(),
              "qsa_expand_indices: all tensors must be on GPU");
  const auto dev = out.device();
  TORCH_CHECK(block_indices.device() == dev && query_positions.device() == dev &&
                  sequence_lengths.device() == dev && token_to_req.device() == dev,
              "qsa_expand_indices: all tensors must be on the same device");
  TORCH_CHECK(compress_ratio >= 1 && token_topk >= 0 &&
                  (token_topk % compress_ratio) == 0,
              "qsa_expand_indices: token_topk must be divisible by compress_ratio >= 1");
  const int64_t block_topk = token_topk / compress_ratio;
  const int64_t output_width = token_topk + compress_ratio - 1;
  const int64_t rows = block_indices.size(0);
  TORCH_CHECK(block_indices.dim() == 2 && block_indices.size(1) == block_topk &&
                  block_indices.scalar_type() == at::kInt,
              "qsa_expand_indices: block_indices must be int32 [rows, block_topk]");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == rows && out.size(1) == output_width &&
                  out.scalar_type() == at::kInt && out.stride(1) == 1,
              "qsa_expand_indices: out must be int32 [rows, output_width] with unit col stride");
  TORCH_CHECK(query_positions.dim() == 1 && query_positions.size(0) == rows &&
                  query_positions.stride(0) == 1,
              "qsa_expand_indices: query_positions must be contiguous 1D [rows]");
  TORCH_CHECK(token_to_req.dim() == 1 && token_to_req.size(0) == rows &&
                  token_to_req.stride(0) == 1,
              "qsa_expand_indices: token_to_req must be contiguous 1D [rows]");
  TORCH_CHECK(sequence_lengths.dim() == 1 && sequence_lengths.size(0) > 0 &&
                  sequence_lengths.stride(0) == 1,
              "qsa_expand_indices: sequence_lengths must be contiguous nonempty 1D");
  TORCH_CHECK(rows < (int64_t(1) << 31),
              "qsa_expand_indices: rows must fit in 32-bit grid");
  if (rows == 0 || output_width == 0) return;

  const IntPtr qp = make_int_ptr(query_positions, "query_positions");
  const IntPtr sl = make_int_ptr(sequence_lengths, "sequence_lengths");
  const IntPtr t2r = make_int_ptr(token_to_req, "token_to_req");

  const c10::DeviceGuard guard(dev);
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  constexpr int kThreads = 128;
  const dim3 grid(static_cast<uint32_t>(rows));

  if ((compress_ratio & 3) == 0) {
    qsa_expand_indices_kernel<kThreads, true><<<grid, kThreads, 0, stream>>>(
        out.data_ptr<int32_t>(), out.stride(0), block_indices.data_ptr<int32_t>(),
        block_indices.stride(0), block_indices.stride(1), qp, sl, t2r,
        sequence_lengths.size(0), block_topk, compress_ratio, output_width);
  } else {
    qsa_expand_indices_kernel<kThreads, false><<<grid, kThreads, 0, stream>>>(
        out.data_ptr<int32_t>(), out.stride(0), block_indices.data_ptr<int32_t>(),
        block_indices.stride(0), block_indices.stride(1), qp, sl, t2r,
        sequence_lengths.size(0), block_topk, compress_ratio, output_width);
  }
}

}  // namespace strix
