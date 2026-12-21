// SPDX-License-Identifier: GPL-3.0-only
// Wave32 HIP deterministic top-K index selector for lm_head_rescore_select.
//
// Replaces the ATen fallback in csrc/dispatch/dense_w8.cpp (isnan + where +
// topk + gt/eq + two 64-bit cumsum scans over the full vocabulary). Produces
// the exact same int64 [M, k] indices bitwise:
//   - NaNs are mapped to -inf so they never poison selection.
//   - -0.0f is canonicalized to +0.0f so tie-breaking matches ATen gt/eq.
//   - Ties at the k-th value break to the lower column index.
//   - Selected column indices are written in strictly ascending index order.
//
// Key encoding (uint64_t, larger wins):
//   key = (uint64_t(val_to_ord(v)) << 32) | uint64_t(~uint32_t(idx))
// The smallest real ord is 0x007FFFFF (-inf / NaN), so every real key is
// strictly > 0ULL (reserved as the empty-slot sentinel).
//
// Two-stage streaming top-K (256 threads = 8 wave32, 4 KiB LDS):
//   - Stage 1 partitions each row across G blocks (depends only on M, N so
//     CUDA-graph capture safe). Each block keeps a 512-entry LDS buffer and
//     flushes via descending bitonic sort whenever s_cnt > 256. At the start
//     of every 256-element stride s_cnt <= 256, so at most 256 atomicAdds
//     can never overflow s_buf[512].
//   - Stage 2 merges the G * k candidates per row with the same streaming
//     loop, extracts ~uint32_t(key), sorts ascending in LDS, and writes [M, k].
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kThreads = 256;  // 8 wave32
constexpr int kBufSize = 512;
constexpr int kFlushLimit = 256;
constexpr int kMaxK = 128;
constexpr int kMaxG = 64;
constexpr int64_t kTargetBlocks = 160;
constexpr int64_t kMinElemsPerBlock = 2048;

struct F32Tag {};
struct BF16Tag {};
struct FP16Tag {};

template <typename Tag>
__device__ __forceinline__ float load_as_f32(const void* row, int64_t col);

template <>
__device__ __forceinline__ float load_as_f32<F32Tag>(const void* row, int64_t col) {
  return static_cast<const float*>(row)[col];
}
template <>
__device__ __forceinline__ float load_as_f32<BF16Tag>(const void* row, int64_t col) {
  return bf16_lo(static_cast<const uint16_t*>(row)[col]);
}
template <>
__device__ __forceinline__ float load_as_f32<FP16Tag>(const void* row, int64_t col) {
  return static_cast<float>(static_cast<const _Float16*>(row)[col]);
}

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

__device__ __forceinline__ uint32_t val_to_ord(float v) {
  if (isnan(v)) v = -INFINITY;
  if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f -> +0.0f so ties match ATen gt/eq
  const uint32_t u = __float_as_uint(v);
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

__device__ __forceinline__ uint64_t make_key(float v, int64_t idx) {
  return (uint64_t(val_to_ord(v)) << 32) | uint64_t(~static_cast<uint32_t>(idx));
}

// Descending bitonic sort over 512 uint64_t keys using all 256 threads.
__device__ __forceinline__ void bitonic_sort_512_desc(uint64_t* s_buf, int tid) {
  for (int size = 2; size <= kBufSize; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int mask = stride - 1;
      const int lo = ((tid & ~mask) << 1) | (tid & mask);
      const int hi = lo + stride;
      const bool desc = ((lo & size) == 0);
      const uint64_t a = s_buf[lo];
      const uint64_t b = s_buf[hi];
      if ((a < b) == desc) {
        s_buf[lo] = b;
        s_buf[hi] = a;
      }
      __syncthreads();
    }
  }
}

// Ascending bitonic sort over K_PAD (64 or 128) uint64_t indices.
// All 256 threads participate in __syncthreads() barriers.
template <int K_PAD>
__device__ __forceinline__ void bitonic_sort_kpad_asc(uint64_t* s_buf, int tid) {
  constexpr int kActive = K_PAD >> 1;
  for (int size = 2; size <= K_PAD; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      if (tid < kActive) {
        const int mask = stride - 1;
        const int lo = ((tid & ~mask) << 1) | (tid & mask);
        const int hi = lo + stride;
        const bool asc = ((lo & size) == 0);
        const uint64_t a = s_buf[lo];
        const uint64_t b = s_buf[hi];
        if ((a > b) == asc) {
          s_buf[lo] = b;
          s_buf[hi] = a;
        }
      }
      __syncthreads();
    }
  }
}

template <int K_PAD>
__device__ __forceinline__ void write_sorted_indices(uint64_t* s_buf, int64_t* out_row,
                                                     int kk, int tid) {
  if (tid < K_PAD) {
    if (tid < kk) {
      s_buf[tid] = uint64_t(~static_cast<uint32_t>(s_buf[tid]));
    } else {
      s_buf[tid] = 0xFFFFFFFFFFFFFFFFULL;
    }
  }
  __syncthreads();
  bitonic_sort_kpad_asc<K_PAD>(s_buf, tid);
  if (tid < kk) {
    out_row[tid] = static_cast<int64_t>(s_buf[tid]);
  }
}

template <typename Tag, int K_PAD>
__device__ __forceinline__ void stream_topk_logits(
    const void* row, int64_t start, int64_t end, int kk, int tid,
    uint64_t* s_buf, uint32_t* s_cnt, uint64_t* s_thresh) {
  s_buf[tid] = 0ULL;
  s_buf[tid + kThreads] = 0ULL;
  if (tid == 0) {
    *s_cnt = K_PAD;
    *s_thresh = 0ULL;
  }
  __syncthreads();

  for (int64_t base = start; base < end; base += kThreads) {
    const int64_t idx = base + tid;
    uint64_t key = 0ULL;
    bool hit = false;
    if (idx < end) {
      key = make_key(load_as_f32<Tag>(row, idx), idx);
      hit = (key > *s_thresh);
    }
    if (!__syncthreads_or(hit)) continue;
    if (hit) {
      const uint32_t pos = atomicAdd(s_cnt, 1u);
      s_buf[pos] = key;
    }
    __syncthreads();
    if (*s_cnt > static_cast<uint32_t>(kFlushLimit)) {
      bitonic_sort_512_desc(s_buf, tid);
      if (tid >= K_PAD) s_buf[tid] = 0ULL;
      s_buf[tid + kThreads] = 0ULL;
      if (tid == 0) {
        *s_cnt = K_PAD;
        *s_thresh = s_buf[kk - 1];
      }
      __syncthreads();
    }
  }
  if (*s_cnt > static_cast<uint32_t>(K_PAD)) {
    bitonic_sort_512_desc(s_buf, tid);
  }
}

template <typename Tag, int K_PAD>
__global__ __launch_bounds__(kThreads) void lm_head_select_single_kernel(
    const void* __restrict__ logits, int64_t stride0, int64_t n,
    int64_t* __restrict__ out, int kk) {
  __shared__ uint64_t s_buf[kBufSize];
  __shared__ uint32_t s_cnt;
  __shared__ uint64_t s_thresh;

  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const void* rptr = row_ptr<Tag>(logits, row * stride0);
  stream_topk_logits<Tag, K_PAD>(rptr, 0, n, kk, tid, s_buf, &s_cnt, &s_thresh);
  write_sorted_indices<K_PAD>(s_buf, out + row * kk, kk, tid);
}

template <typename Tag, int K_PAD>
__global__ __launch_bounds__(kThreads) void lm_head_select_stage1_kernel(
    const void* __restrict__ logits, int64_t stride0, int64_t n, int64_t chunk,
    uint64_t* __restrict__ scratch, int kk, int g) {
  __shared__ uint64_t s_buf[kBufSize];
  __shared__ uint32_t s_cnt;
  __shared__ uint64_t s_thresh;

  const int bg = blockIdx.x;
  const int64_t row = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t start = int64_t(bg) * chunk;
  const int64_t end = start < n ? (start + chunk < n ? start + chunk : n) : start;

  const void* rptr = row_ptr<Tag>(logits, row * stride0);
  stream_topk_logits<Tag, K_PAD>(rptr, start, end, kk, tid, s_buf, &s_cnt, &s_thresh);

  if (tid < kk) {
    scratch[(row * g + bg) * kk + tid] = s_buf[tid];
  }
}

template <int K_PAD>
__global__ __launch_bounds__(kThreads) void lm_head_select_stage2_kernel(
    const uint64_t* __restrict__ scratch, int64_t total,
    int64_t* __restrict__ out, int kk) {
  __shared__ uint64_t s_buf[kBufSize];
  __shared__ uint32_t s_cnt;
  __shared__ uint64_t s_thresh;

  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const uint64_t* srow = scratch + row * total;

  s_buf[tid] = 0ULL;
  s_buf[tid + kThreads] = 0ULL;
  if (tid == 0) {
    s_cnt = K_PAD;
    s_thresh = 0ULL;
  }
  __syncthreads();

  for (int64_t base = 0; base < total; base += kThreads) {
    const int64_t idx = base + tid;
    uint64_t key = 0ULL;
    bool hit = false;
    if (idx < total) {
      key = srow[idx];
      hit = (key > s_thresh);
    }
    if (!__syncthreads_or(hit)) continue;
    if (hit) {
      const uint32_t pos = atomicAdd(&s_cnt, 1u);
      s_buf[pos] = key;
    }
    __syncthreads();
    if (s_cnt > static_cast<uint32_t>(kFlushLimit)) {
      bitonic_sort_512_desc(s_buf, tid);
      if (tid >= K_PAD) s_buf[tid] = 0ULL;
      s_buf[tid + kThreads] = 0ULL;
      if (tid == 0) {
        s_cnt = K_PAD;
        s_thresh = s_buf[kk - 1];
      }
      __syncthreads();
    }
  }
  if (s_cnt > static_cast<uint32_t>(K_PAD)) {
    bitonic_sort_512_desc(s_buf, tid);
  }
  write_sorted_indices<K_PAD>(s_buf, out + row * kk, kk, tid);
}

template <typename Tag, int K_PAD>
void launch_select(const torch::Tensor& logits, torch::Tensor& out, int64_t m,
                   int64_t n, int kk, int g, hipStream_t stream) {
  const int64_t stride0 = logits.stride(0);
  const void* ptr = logits.data_ptr();
  int64_t* out_ptr = out.data_ptr<int64_t>();
  if (g == 1) {
    lm_head_select_single_kernel<Tag, K_PAD>
        <<<static_cast<uint32_t>(m), kThreads, 0, stream>>>(ptr, stride0, n, out_ptr, kk);
  } else {
    const int64_t total = int64_t(g) * kk;
    torch::Tensor scratch = at::empty({m, total}, logits.options().dtype(at::kLong));
    uint64_t* scratch_ptr = reinterpret_cast<uint64_t*>(scratch.data_ptr<int64_t>());
    const int64_t chunk = (n + g - 1) / g;
    dim3 grid1(static_cast<uint32_t>(g), static_cast<uint32_t>(m));
    lm_head_select_stage1_kernel<Tag, K_PAD>
        <<<grid1, kThreads, 0, stream>>>(ptr, stride0, n, chunk, scratch_ptr, kk, g);
    lm_head_select_stage2_kernel<K_PAD>
        <<<static_cast<uint32_t>(m), kThreads, 0, stream>>>(scratch_ptr, total, out_ptr, kk);
  }
}

template <typename Tag>
void dispatch_kpad(const torch::Tensor& logits, torch::Tensor& out, int64_t m,
                   int64_t n, int kk, int g, hipStream_t stream) {
  if (kk <= 64) {
    launch_select<Tag, 64>(logits, out, m, n, kk, g, stream);
  } else {
    launch_select<Tag, 128>(logits, out, m, n, kk, g, stream);
  }
}

}  // namespace

torch::Tensor lm_head_rescore_select_hip(const torch::Tensor& logits, int64_t k) {
  TORCH_CHECK(logits.is_cuda(), "lm_head_rescore_select_hip: logits must be CUDA/HIP");
  TORCH_CHECK(logits.dim() == 2, "lm_head_rescore_select_hip: logits must be [M, N]");
  TORCH_CHECK(logits.stride(1) == 1,
              "lm_head_rescore_select_hip: logits.stride(1) must be 1");
  const auto dtype = logits.scalar_type();
  TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kHalf || dtype == at::kFloat,
              "lm_head_rescore_select_hip: dtype must be bf16, fp16, or fp32");
  TORCH_CHECK(k >= 1 && k <= kMaxK,
              "lm_head_rescore_select_hip: k must be in [1, ", kMaxK, "]");
  const int64_t m = logits.size(0);
  const int64_t n = logits.size(1);
  TORCH_CHECK(n <= (int64_t(1) << 31) - 1,
              "lm_head_rescore_select_hip: N exceeds int32 max");

  const int64_t kk = std::min(k, n);
  const auto i64 = logits.options().dtype(at::kLong);
  if (m == 0 || kk <= 0) {
    return at::empty({m, std::max<int64_t>(kk, 0)}, i64);
  }
  if (kk == n) {
    return at::arange(n, i64).expand({m, n}).contiguous();
  }

  torch::Tensor out = at::empty({m, kk}, i64);
  const int64_t max_g_by_n = std::max<int64_t>(1, (n + kMinElemsPerBlock - 1) / kMinElemsPerBlock);
  const int64_t target_g = (kTargetBlocks + m - 1) / m;
  const int g = static_cast<int>(std::min<int64_t>({int64_t(kMaxG), max_g_by_n, target_g}));

  const c10::cuda::OptionalCUDAGuard guard(device_of(logits));
  hipStream_t stream = at::hip::getCurrentHIPStream(logits.device().index());
  if (dtype == at::kBFloat16) {
    dispatch_kpad<BF16Tag>(logits, out, m, n, static_cast<int>(kk), g, stream);
  } else if (dtype == at::kHalf) {
    dispatch_kpad<FP16Tag>(logits, out, m, n, static_cast<int>(kk), g, stream);
  } else {
    dispatch_kpad<F32Tag>(logits, out, m, n, static_cast<int>(kk), g, stream);
  }
  return out;
}

}  // namespace strix
