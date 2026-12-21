// SPDX-License-Identifier: GPL-3.0-only
// Wave32 HIP BF16 x BF16 -> FP32 GEMV for small-batch MoE routers
// (e.g. NemoChonk-Nano 28x mlp.gate [512, 3072], where checkpoint weights are
// native BF16 but vLLM widened them to FP32 via force_fp32_compute=True).
//
// Design (M <= 16, K % 8 == 0, w.stride(0) % 8 == 0):
//   - kRows = 4 output rows per block (128 threads = 4 wave32); for N = 512
//     that launches 128 blocks across 40 CUs (3.2 blocks/CU).
//   - A rows are staged in LDS (<= 16 KiB/block) per K chunk: 1024 K for
//     M <= 8, 512 K for M = 9..16.
//   - Weights are read once with __builtin_nontemporal_load, staggered per
//     warp/block so power-of-two K never bank-camps, and accumulated directly
//     in fp32 via v_dot2_f32_bf16.
//   - Past M = 16, dispatches bf16_wmma_f32_kernel (exact BF16 x BF16 -> FP32
//     WMMA with M-panel CTA swizzle and K-stagger, ~30+ TFLOPS vs ~5.5 TFLOPS
//     from at::mm(out_dtype=fp32)) when K >= 64, K % 64 == 0, w.stride(0) % 8 == 0,
//     and 16-byte aligned w. Other shapes fall back cleanly to
//     at::mm(x, w.t(), at::kFloat) inside the same op so torch.compile stays
//     single-graph with zero shape-driven recompiles.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kRows = 8;
constexpr int kThreads = kRows * kWave;  // 128
constexpr int kMaxM = 16;

typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, b), c,
                                         false);
}

__device__ __forceinline__ u32x4 load_nt16(const uint16_t* p) {
  return __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
}

template <int M>
constexpr int bf16_gemv_chunk() {
  return M <= 4 ? 1536 : (M <= 8 ? 1024 : 512);
}

template <int M>
constexpr int bf16_gemv_waves() {
  constexpr int kChunkVec = bf16_gemv_chunk<M>() / 8;
  constexpr int kLds = ((M * kChunkVec * 16 + 511) / 512) * 512;
  constexpr int kBlocks = 131072 / kLds;
  return kBlocks < 1 ? 1 : kBlocks > 12 ? 12 : kBlocks;
}

template <int M>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(bf16_gemv_waves<M>()))) void
bf16_gemv_f32_kernel(float* __restrict__ c, const uint16_t* __restrict__ a,
                     const uint16_t* __restrict__ w, int N, int K,
                     int64_t lda, int64_t ldw, int64_t ldc) {
  constexpr int kChunk = bf16_gemv_chunk<M>();
  constexpr int kChunkVec = kChunk / 8;
  constexpr int kStageIters = (M * kChunkVec + kThreads - 1) / kThreads;
  constexpr int kSteps = kChunkVec / kWave;
  static_assert(kChunkVec % kWave == 0);
  static_assert(M * kChunkVec * 16 <= 16384, "s_a must fit in 16 KiB");
  __shared__ __attribute__((aligned(16))) uint4 s_a[M][kChunkVec];

  const int lane = threadIdx.x % kWave;
  const int warp = threadIdx.x / kWave;
  const int n = blockIdx.x * kRows + warp;
  const bool live = n < N;
  const int total_vecs = K >> 3;

  const int k_off = (warp * 8) & (kWave - 1);
  const int kb_lane = (lane + k_off) & (kWave - 1);
  const int nchunks = max((K + kChunk - 1) / kChunk, 1);
  int ci = (int(blockIdx.x) * 7) % nchunks;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  const uint16_t* wrow = w + int64_t(live ? n : 0) * ldw;

  for (int done = 0; done < nchunks; ++done) {
    const int k0 = ci * kChunk;
    const int kc = min(kChunk, K - k0);
    const int nvec = kc >> 3;
    const int v0 = k0 >> 3;

    // Prefetch first vector before staging A so barrier() covers both.
    u32x4 w_cur = u32x4{};
    if (live && kb_lane < nvec && (v0 + kb_lane) < total_vecs) {
      w_cur = load_nt16(wrow + int64_t(v0 + kb_lane) * 8);
    }

#pragma unroll
    for (int iter = 0; iter < kStageIters; ++iter) {
      const int i = threadIdx.x + iter * kThreads;
      if (i < M * kChunkVec) {
        const int m = i / kChunkVec;
        const int u = i % kChunkVec;
        if (u < nvec) {
          s_a[m][u] = *reinterpret_cast<const uint4*>(
              a + int64_t(m) * lda + k0 + (u << 3));
        }
      }
    }
    barrier();

#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const int kv = kb_lane + step * kWave;
      if (live && kv < nvec) {
        __builtin_amdgcn_sched_barrier(0);
        u32x4 w_next = u32x4{};
        if (step + 1 < kSteps && (v0 + kv + kWave) < total_vecs) {
          w_next = load_nt16(wrow + int64_t(v0 + kv + kWave) * 8);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint4 av = s_a[m][kv];
          acc[m] = dot2_bf16(w_cur[0], av.x, acc[m]);
          acc[m] = dot2_bf16(w_cur[1], av.y, acc[m]);
          acc[m] = dot2_bf16(w_cur[2], av.z, acc[m]);
          acc[m] = dot2_bf16(w_cur[3], av.w, acc[m]);
        }
        __builtin_amdgcn_sched_barrier(0);
        w_cur = w_next;
      }
    }
    if (done + 1 < nchunks) barrier();
    if (++ci == nchunks) ci = 0;
  }

#pragma unroll
  for (int m = 0; m < M; ++m) {
    acc[m] = group_sum<kWave>(acc[m]);
    if (live && lane == 0) c[int64_t(m) * ldc + n] = acc[m];
  }
}

// ---- Prefill BF16 x BF16 -> FP32 WMMA (M > 16, K % 64 == 0) -----------------

constexpr int kWmmaPad = 8;  // LDS row pitch BK + kWmmaPad keeps 16-byte align

__device__ __forceinline__ bf16x16 load_frag_v2(const uint16_t* base,
                                                int64_t ld, int lane) {
  typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
  const uint4* p = reinterpret_cast<const uint4*>(base + (lane % 16) * ld);
  const uint4 lo = p[0], hi = p[1];
  const u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  return __builtin_bit_cast(bf16x16, v);
}

template <int BM, int BN, int WAVES_M, int WAVES_N, int BK>
constexpr int bf16_wmma_waves() {
  constexpr int kLds = ((((BM + BN) * (BK + kWmmaPad) * 2) + 511) / 512) * 512;
  constexpr int kBlocks = 131072 / kLds;
  constexpr int kWaves = kBlocks * (WAVES_M * WAVES_N * kWave / 32) / 4;
  return kWaves < 1 ? 1 : kWaves > 12 ? 12 : kWaves;
}

template <int BM, int BN, int WAVES_M, int WAVES_N, int BK>
__global__ __launch_bounds__(WAVES_M * WAVES_N * kWave)
    __attribute__((amdgpu_waves_per_eu(
        bf16_wmma_waves<BM, BN, WAVES_M, WAVES_N, BK>())))
void bf16_wmma_f32_kernel(float* __restrict__ c,
                          const uint16_t* __restrict__ a,
                          const uint16_t* __restrict__ w, int M, int N, int K,
                          int64_t lda, int64_t ldw, int64_t ldc) {
  constexpr int kPitch = BK + kWmmaPad;
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kChunksA = BM * BK / 8;  // 16-byte bf16 chunks
  constexpr int kChunksB = BN * BK / 8;
  constexpr int kLoadsA = kChunksA / kThreads;
  constexpr int kLoadsB = kChunksB / kThreads;
  static_assert(kChunksA % kThreads == 0 && kChunksB % kThreads == 0);

  __shared__ __attribute__((aligned(16))) uint16_t s_a[BM * kPitch];
  __shared__ __attribute__((aligned(16))) uint16_t s_b[BN * kPitch];

  // M-panel CTA swizzle (G=8) when launching multiple M blocks.
  int bx = blockIdx.x, by = blockIdx.y;
  if (gridDim.y > 1) {
    constexpr int G = 8;
    const int py0 = (int(blockIdx.y) / G) * G;
    const int ph = min(G, int(gridDim.y) - py0);
    const int lin = (int(blockIdx.y) - py0) * int(gridDim.x) + int(blockIdx.x);
    by = py0 + lin % ph;
    bx = lin / ph;
  }
  const int n0 = bx * BN, m0 = by * BM;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;

  uint4 ra[kLoadsA];
  uint4 rb[kLoadsB];

  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      const int r = ch / (BK / 8), c8 = (ch % (BK / 8)) * 8;
      uint4 v = {};
      if (m0 + r < M)
        v = *reinterpret_cast<const uint4*>(a + int64_t(m0 + r) * lda + k0 + c8);
      ra[i] = v;
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      const int r = ch / (BK / 8), c8 = (ch % (BK / 8)) * 8;
      uint4 v = {};
      if (n0 + r < N)
        v = *reinterpret_cast<const uint4*>(w + int64_t(n0 + r) * ldw + k0 + c8);
      rb[i] = v;
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      const int r = ch / (BK / 8), c8 = (ch % (BK / 8)) * 8;
      *reinterpret_cast<uint4*>(s_a + r * kPitch + c8) = ra[i];
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      const int r = ch / (BK / 8), c8 = (ch % (BK / 8)) * 8;
      *reinterpret_cast<uint4*>(s_b + r * kPitch + c8) = rb[i];
    }
  };

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};

  const int nch = K / BK;
  const int stagger = (bx * 7 + by * 3) % nch;
  int k0 = stagger * BK;
  int knext = k0 + BK < K ? k0 + BK : 0;
  load(k0);
  store();
  barrier();
  for (int done = 0; done < nch; ++done) {
    const bool more = done + 1 < nch;
    if (more) load(knext);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      bf16x16 fb[FN];
#pragma unroll
      for (int j = 0; j < FN; ++j)
        fb[j] = load_frag_v2(s_b + (wn * TN + j * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
      for (int i = 0; i < FM; ++i) {
        const bf16x16 fa =
            load_frag_v2(s_a + (wm * TM + i * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
        for (int j = 0; j < FN; ++j) acc[i][j] = wmma_bf16(fa, fb[j], acc[i][j]);
      }
    }
    if (more) {
      barrier();
      store();
      barrier();
    }
    k0 = knext;
    knext = k0 + BK < K ? k0 + BK : 0;
  }

#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = m0 + wm * TM + i * 16 + acc_row(e, lane);
      if (m >= M) continue;
#pragma unroll
      for (int j = 0; j < FN; ++j) {
        const int n = n0 + wn * TN + j * 16 + acc_col(lane);
        if (n >= N) continue;
        c[int64_t(m) * ldc + n] = acc[i][j][e];
      }
    }
}

template <int BM, int BN, int WAVES_M, int WAVES_N, int BK>
static void bf16_wmma_f32_launch(const torch::Tensor& x, const torch::Tensor& w,
                                 torch::Tensor& c, hipStream_t stream) {
  const int m = int(x.size(0)), n = int(w.size(0)), k = int(x.size(1));
  const dim3 grid(unsigned((n + BN - 1) / BN), unsigned((m + BM - 1) / BM));
  bf16_wmma_f32_kernel<BM, BN, WAVES_M, WAVES_N, BK>
      <<<grid, WAVES_M * WAVES_N * kWave, 0, stream>>>(
          c.data_ptr<float>(),
          reinterpret_cast<const uint16_t*>(x.data_ptr()),
          reinterpret_cast<const uint16_t*>(w.data_ptr()), m, n, k,
          x.stride(0), w.stride(0), c.stride(0));
}

}  // namespace

torch::Tensor bf16_gemv_f32(const torch::Tensor& x_in, const torch::Tensor& w) {
  TORCH_CHECK(x_in.is_cuda() && w.is_cuda(), "bf16_gemv_f32: requires CUDA/HIP tensors");
  TORCH_CHECK(x_in.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16,
              "bf16_gemv_f32: x and w must be bf16");
  TORCH_CHECK(x_in.dim() == 2 && w.dim() == 2 && w.stride(1) == 1,
              "bf16_gemv_f32: x [M, K], w [N, K] with w.stride(1) == 1");
  const int64_t m = x_in.size(0);
  const int64_t k = x_in.size(1);
  const int64_t n = w.size(0);
  TORCH_CHECK(w.size(1) == k, "bf16_gemv_f32: K mismatch");
  if (m == 0 || n == 0) {
    return at::empty({m, n}, x_in.options().dtype(at::kFloat));
  }
  const bool w_ok = (w.stride(0) % 8 == 0) &&
                    ((reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0);
  if (m > kMaxM) {
    if (!w_ok || k < 64 || (k % 64 != 0)) {
      return at::mm(x_in, w.t(), at::kFloat);
    }
    const bool x_ok = x_in.stride(1) == 1 && (x_in.stride(0) % 8 == 0) &&
                      (reinterpret_cast<uintptr_t>(x_in.data_ptr()) & 15) == 0;
    const torch::Tensor x = x_ok ? x_in : x_in.contiguous();
    auto c = at::empty({m, n}, x.options().dtype(at::kFloat));
    const c10::cuda::OptionalCUDAGuard guard(device_of(x));
    hipStream_t stream = at::hip::getCurrentHIPStream(x.device().index());
    if (m <= 64) {
      bf16_wmma_f32_launch<32, 64, 1, 2, 64>(x, w, c, stream);
    } else if (m <= 512) {
      bf16_wmma_f32_launch<64, 64, 2, 2, 64>(x, w, c, stream);
    } else if (m <= 1024) {
      if (n <= 512) bf16_wmma_f32_launch<64, 64, 2, 2, 64>(x, w, c, stream);
      else bf16_wmma_f32_launch<64, 128, 2, 4, 64>(x, w, c, stream);
    } else {
      if (n >= 512) bf16_wmma_f32_launch<128, 128, 4, 2, 64>(x, w, c, stream);
      else bf16_wmma_f32_launch<128, 64, 4, 1, 64>(x, w, c, stream);
    }
    return c;
  }
  if ((k % 8 != 0) || !w_ok) {
    return at::mm(x_in, w.t(), at::kFloat);
  }
  const bool x_ok = x_in.stride(1) == 1 && (x_in.stride(0) % 8 == 0) &&
                    (reinterpret_cast<uintptr_t>(x_in.data_ptr()) & 15) == 0;
  const torch::Tensor x = x_ok ? x_in : x_in.contiguous();
  auto c = at::empty({m, n}, x.options().dtype(at::kFloat));

  const c10::cuda::OptionalCUDAGuard guard(device_of(x));
  hipStream_t stream = at::hip::getCurrentHIPStream(x.device().index());
  const dim3 grid(static_cast<unsigned>((n + kRows - 1) / kRows));
#define STRIX_BF16_GEMV(M)                                                     \
  bf16_gemv_f32_kernel<M><<<grid, kThreads, 0, stream>>>(                      \
      c.data_ptr<float>(),                                                     \
      reinterpret_cast<const uint16_t*>(x.data_ptr()),                         \
      reinterpret_cast<const uint16_t*>(w.data_ptr()),                         \
      int(n), int(k), x.stride(0), w.stride(0), c.stride(0))
  switch (m) {
    case 1: STRIX_BF16_GEMV(1); break;
    case 2: STRIX_BF16_GEMV(2); break;
    case 3: STRIX_BF16_GEMV(3); break;
    case 4: STRIX_BF16_GEMV(4); break;
    case 5: STRIX_BF16_GEMV(5); break;
    case 6: STRIX_BF16_GEMV(6); break;
    case 7: STRIX_BF16_GEMV(7); break;
    case 8: STRIX_BF16_GEMV(8); break;
    case 9: STRIX_BF16_GEMV(9); break;
    case 10: STRIX_BF16_GEMV(10); break;
    case 11: STRIX_BF16_GEMV(11); break;
    case 12: STRIX_BF16_GEMV(12); break;
    case 13: STRIX_BF16_GEMV(13); break;
    case 14: STRIX_BF16_GEMV(14); break;
    case 15: STRIX_BF16_GEMV(15); break;
    default: STRIX_BF16_GEMV(16); break;
  }
#undef STRIX_BF16_GEMV
  return c;
}

}  // namespace strix
