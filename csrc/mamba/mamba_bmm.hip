// SPDX-License-Identifier: GPL-3.0-only
// Batched BF16 WMMA for Cascade's SSD C_c @ B_c^T matrices. FP32 accumulators
// and FP32 output; short chunks are zero-padded exactly like the Triton path.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kBM = 64, kBN = 64, kBK = 32, kPitch = kBK + 8;
constexpr int kThreads = 128;

__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) {
  return uint32_t(lo) | (uint32_t(hi) << 16);
}

__device__ __forceinline__ uint4 load8(const uint16_t* p, int valid) {
  if (valid >= 8 && (reinterpret_cast<uintptr_t>(p) & 15) == 0)
    return *reinterpret_cast<const uint4*>(p);
  uint32_t w[4] = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint16_t lo = valid > 2 * j ? p[2 * j] : 0;
    const uint16_t hi = valid > 2 * j + 1 ? p[2 * j + 1] : 0;
    w[j] = pack2(lo, hi);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

template <int BM, int BN, int BK, int WAVES_M, int WAVES_N>
__global__ __launch_bounds__(WAVES_M * WAVES_N * kWave) void mamba_bmm_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
    const int32_t* __restrict__ cu, float* __restrict__ out, int chunk_size,
    int dstate, int ngroups, int64_t a_seq, int64_t a_group, int64_t a_k,
    int64_t b_seq, int64_t b_group, int64_t b_k, int64_t out_chunk,
    int64_t out_group, int64_t out_m, int64_t out_n) {
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int kTM = BM / WAVES_M, kTN = BN / WAVES_N;
  constexpr int kFM = kTM / 16, kFN = kTN / 16;
  constexpr int kChunksA = BM * BK / 8, kChunksB = BN * BK / 8;
  constexpr int kLoadsA = kChunksA / kThreads, kLoadsB = kChunksB / kThreads;
  static_assert(kChunksA % kThreads == 0 && kChunksB % kThreads == 0);
  __shared__ __attribute__((aligned(16))) uint16_t s_a[BM * kPitch];
  __shared__ __attribute__((aligned(16))) uint16_t s_b[BN * kPitch];

  const int num_pid_n = (chunk_size + BN - 1) / BN;
  const int pid_m = blockIdx.x / num_pid_n, pid_n = blockIdx.x - pid_m * num_pid_n;
  const int group = blockIdx.y, chunk = blockIdx.z;
  const int start = cu[chunk], length = cu[chunk + 1] - start;
  const int m0 = pid_m * BM, n0 = pid_n * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;
  uint4 ra[kLoadsA], rb[kLoadsB];

  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads, r = ch / (BK / 8), c8 = (ch % (BK / 8)) * 8;
      const int m = m0 + r, k = k0 + c8;
      ra[i] = m < length && k < dstate
                  ? load8(a + int64_t(start + m) * a_seq + int64_t(group) * a_group +
                              int64_t(k) * a_k,
                          min(8, dstate - k))
                  : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads, r = ch / (BK / 8), c8 = (ch % (BK / 8)) * 8;
      const int n = n0 + r, k = k0 + c8;
      rb[i] = n < length && k < dstate
                  ? load8(b + int64_t(start + n) * b_seq + int64_t(group) * b_group +
                              int64_t(k) * b_k,
                          min(8, dstate - k))
                  : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads, r = ch / (BK / 8), c8 = (ch % (BK / 8)) * 8;
      *reinterpret_cast<uint4*>(s_a + r * kPitch + c8) = ra[i];
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads, r = ch / (BK / 8), c8 = (ch % (BK / 8)) * 8;
      *reinterpret_cast<uint4*>(s_b + r * kPitch + c8) = rb[i];
    }
  };

  f32x8 acc[kFM][kFN];
#pragma unroll
  for (int i = 0; i < kFM; ++i)
#pragma unroll
    for (int j = 0; j < kFN; ++j) acc[i][j] = f32x8{};

  load(0);
  store();
  barrier();
  for (int k0 = 0; k0 < dstate; k0 += BK) {
    const bool more = k0 + BK < dstate;
    if (more) load(k0 + BK);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      bf16x16 fb[kFN];
#pragma unroll
      for (int j = 0; j < kFN; ++j)
        fb[j] = load_frag_bf16(s_b + (wn * kTN + j * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
      for (int i = 0; i < kFM; ++i) {
        const bf16x16 fa = load_frag_bf16(s_a + (wm * kTM + i * 16) * kPitch + kk,
                                          kPitch, lane);
#pragma unroll
        for (int j = 0; j < kFN; ++j) acc[i][j] = wmma_bf16(fa, fb[j], acc[i][j]);
      }
    }
    if (more) {
      barrier();
      store();
      barrier();
    }
  }

#pragma unroll
  for (int i = 0; i < kFM; ++i) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = m0 + wm * kTM + i * 16 + acc_row(e, lane);
      if (m >= chunk_size) continue;
#pragma unroll
      for (int j = 0; j < kFN; ++j) {
        const int n = n0 + wn * kTN + j * 16 + acc_col(lane);
        if (n >= chunk_size) continue;
        out[int64_t(chunk) * out_chunk + int64_t(group) * out_group +
            int64_t(m) * out_m + int64_t(n) * out_n] = acc[i][j][e];
      }
    }
  }
}

}  // namespace

torch::Tensor mamba_bmm(const torch::Tensor& c_input, const torch::Tensor& b_input,
                        const torch::Tensor& cu_chunk_seqlens, int64_t chunk_size) {
  TORCH_CHECK(c_input.dim() == 3 && b_input.dim() == 3 && c_input.sizes() == b_input.sizes(),
              "mamba_bmm: expected matching [S,G,K] inputs");
  TORCH_CHECK(c_input.scalar_type() == at::kBFloat16 && b_input.scalar_type() == at::kBFloat16 &&
                  c_input.stride(2) == 1 && b_input.stride(2) == 1 &&
                  cu_chunk_seqlens.scalar_type() == at::kInt &&
                  cu_chunk_seqlens.is_contiguous(),
              "mamba_bmm: inputs must be bf16 with unit K stride");
  TORCH_CHECK(chunk_size > 0 && cu_chunk_seqlens.numel() >= 2,
              "mamba_bmm: invalid chunk size or chunk table");
  const int64_t tokens = c_input.size(0), ngroups = c_input.size(1), dstate = c_input.size(2);
  const int64_t nchunks = cu_chunk_seqlens.numel() - 1;
  TORCH_CHECK(nchunks >= 0 && tokens > 0 && ngroups > 0 && dstate > 0,
              "mamba_bmm: empty input");
  auto out = at::empty({nchunks, ngroups, chunk_size, chunk_size},
                       c_input.options().dtype(at::kFloat));
  if (nchunks == 0) return out;
  TORCH_CHECK(nchunks <= 65535 && ngroups <= 65535,
              "mamba_bmm: grid y/z limit exceeded");
  const int64_t num_pid_m = (chunk_size + kBM - 1) / kBM;
  const int64_t num_pid_n = (chunk_size + kBN - 1) / kBN;
  const dim3 grid(static_cast<unsigned>(num_pid_m * num_pid_n),
                  static_cast<unsigned>(ngroups), static_cast<unsigned>(nchunks));
  mamba_bmm_kernel<kBM, kBN, kBK, 2, 2><<<grid, kThreads, 0, at::hip::getCurrentHIPStream()>>>(
      reinterpret_cast<const uint16_t*>(c_input.data_ptr()),
      reinterpret_cast<const uint16_t*>(b_input.data_ptr()),
      cu_chunk_seqlens.data_ptr<int32_t>(), out.data_ptr<float>(), chunk_size, dstate,
      ngroups, c_input.stride(0), c_input.stride(1), c_input.stride(2),
      b_input.stride(0), b_input.stride(1), b_input.stride(2), out.stride(0),
      out.stride(1), out.stride(2), out.stride(3));
  return out;
}

}  // namespace strix
