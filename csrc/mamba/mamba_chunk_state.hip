// SPDX-License-Identifier: GPL-3.0-only
// Cascade Mamba2 intra-chunk state GEMM.  The Triton pointer path computes
// X^T @ (B * scale)^T with FP32 accumulation, rounding the scaled B tile to
// BF16 before each WMMA.  Loads are coalesced along hdim/dstate and all
// sequence/head strides are explicit, so split views need no host copy.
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

__device__ __forceinline__ float bf16_float(uint16_t x) {
  return __uint_as_float(uint32_t(x) << 16);
}

__device__ __forceinline__ uint4 load8_raw(const uint16_t* p, int valid) {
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

// Load eight BF16 values along the contiguous state dimension, multiply each
// in FP32, then round once to BF16 exactly as the pointer-path Triton store does.
__device__ __forceinline__ uint4 load8_scaled(const uint16_t* p, int valid,
                                               float scale) {
  const uint4 raw = load8_raw(p, valid);
  uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float lo = valid > 2 * j ? bf16_float(w[j] & 0xffffu) : 0.f;
    const float hi = valid > 2 * j + 1 ? bf16_float(w[j] >> 16) : 0.f;
    w[j] = pack_bf16x2(__fmul_rn(lo, scale), __fmul_rn(hi, scale));
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__global__ __launch_bounds__(kThreads) void mamba_chunk_state_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ b,
    const float* __restrict__ dt, const float* __restrict__ dA_cumsum,
    const int32_t* __restrict__ cu, float* __restrict__ states,
    int hdim, int dstate, int nheads, int ngroups, int chunk_size,
    int64_t x_seq, int64_t x_head, int64_t x_hdim,
    int64_t b_seq, int64_t b_group, int64_t b_dstate,
    int64_t dt_head, int64_t dt_chunk, int64_t dt_c,
    int64_t dA_head, int64_t dA_chunk, int64_t dA_c,
    int64_t out_chunk, int64_t out_head, int64_t out_m, int64_t out_n) {
  constexpr int kWavesM = 2, kWavesN = 2;
  constexpr int kTM = kBM / kWavesM, kTN = kBN / kWavesN;
  constexpr int kFM = kTM / 16, kFN = kTN / 16;
  constexpr int kChunksA = kBM * kBK / 8, kChunksB = kBN * kBK / 8;
  constexpr int kLoadsA = kChunksA / kThreads, kLoadsB = kChunksB / kThreads;
  static_assert(kChunksA % kThreads == 0 && kChunksB % kThreads == 0);
  __shared__ __attribute__((aligned(16))) uint16_t s_a[kBM * kPitch];
  __shared__ __attribute__((aligned(16))) uint16_t s_b[kBN * kPitch];

  const int num_pid_n = (dstate + kBN - 1) / kBN;
  const int pid_m = blockIdx.x / num_pid_n, pid_n = blockIdx.x - pid_m * num_pid_n;
  const int head = blockIdx.y, chunk = blockIdx.z;
  const int group = head / (nheads / ngroups);
  const int start = cu[chunk], length = cu[chunk + 1] - start;
  const int m0 = pid_m * kBM, n0 = pid_n * kBN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % kWavesM, wn = wave / kWavesM;
  const float dA_last = dA_cumsum[int64_t(head) * dA_head +
                                  int64_t(chunk) * dA_chunk +
                                  int64_t(chunk_size - 1) * dA_c];
  uint4 ra[kLoadsA], rb[kLoadsB];

  auto scale_at = [&](int token) -> float {
    if (token >= length) return 0.f;
    const float dA = dA_cumsum[int64_t(head) * dA_head +
                               int64_t(chunk) * dA_chunk + int64_t(token) * dA_c];
    const float dt_v = dt[int64_t(head) * dt_head + int64_t(chunk) * dt_chunk +
                          int64_t(token) * dt_c];
    return __builtin_amdgcn_exp2f(fminf(dA_last - dA, 0.f) *
                                  1.4426950408889634f) * dt_v;
  };

  // Load [token, hdim] and [token, dstate] tiles with vector loads along the
  // contiguous last dimension.  The registers are transposed into WMMA's
  // [hdim, token] and [dstate, token] shared layouts by store().
  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      const int kr = ch / (kBM / 8), m8 = (ch % (kBM / 8)) * 8;
      const int token = k0 + kr, m = m0 + m8;
      const int valid = token < length ? max(0, min(8, hdim - m)) : 0;
      ra[i] = load8_raw(x + int64_t(start + token) * x_seq +
                            int64_t(head) * x_head + int64_t(m) * x_hdim,
                        valid);
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      const int kr = ch / (kBN / 8), n8 = (ch % (kBN / 8)) * 8;
      const int token = k0 + kr, n = n0 + n8;
      const int valid = token < length ? max(0, min(8, dstate - n)) : 0;
      rb[i] = load8_scaled(b + int64_t(start + token) * b_seq +
                               int64_t(group) * b_group + int64_t(n) * b_dstate,
                           valid, scale_at(token));
    }
  };

  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      const int kr = ch / (kBM / 8), m8 = (ch % (kBM / 8)) * 8;
      const uint32_t w[4] = {ra[i].x, ra[i].y, ra[i].z, ra[i].w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t word = w[j / 2];
        s_a[(m8 + j) * kPitch + kr] =
            static_cast<uint16_t>(j & 1 ? word >> 16 : word & 0xffffu);
      }
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      const int kr = ch / (kBN / 8), n8 = (ch % (kBN / 8)) * 8;
      const uint32_t w[4] = {rb[i].x, rb[i].y, rb[i].z, rb[i].w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t word = w[j / 2];
        s_b[(n8 + j) * kPitch + kr] =
            static_cast<uint16_t>(j & 1 ? word >> 16 : word & 0xffffu);
      }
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
  for (int k0 = 0; k0 < length; k0 += kBK) {
    const bool more = k0 + kBK < length;
    if (more) load(k0 + kBK);
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      bf16x16 fb[kFN];
#pragma unroll
      for (int j = 0; j < kFN; ++j)
        fb[j] = load_frag_bf16(s_b + (wn * kTN + j * 16) * kPitch + kk,
                               kPitch, lane);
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
      if (m >= hdim) continue;
#pragma unroll
      for (int j = 0; j < kFN; ++j) {
        const int n = n0 + wn * kTN + j * 16 + acc_col(lane);
        if (n >= dstate) continue;
        states[int64_t(chunk) * out_chunk + int64_t(head) * out_head +
               int64_t(m) * out_m + int64_t(n) * out_n] = acc[i][j][e];
      }
    }
  }
}

}  // namespace

void mamba_chunk_state(const torch::Tensor& x, const torch::Tensor& b,
                       const torch::Tensor& dt, const torch::Tensor& dA_cumsum,
                       const torch::Tensor& cu_chunk_seqlens,
                       torch::Tensor& states) {
  TORCH_CHECK(x.dim() == 3 && b.dim() == 3 && dt.dim() == 3 &&
                  dA_cumsum.dim() == 3 && cu_chunk_seqlens.dim() == 1 &&
                  states.dim() == 4,
              "mamba_chunk_state: expected x/B [S,H,D], dt/dA [H,K,C], states [K,H,D,N]");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16 &&
                  dt.scalar_type() == at::kFloat && dA_cumsum.scalar_type() == at::kFloat &&
                  states.scalar_type() == at::kFloat &&
                  cu_chunk_seqlens.scalar_type() == at::kInt &&
                  cu_chunk_seqlens.is_contiguous(),
              "mamba_chunk_state: x/B must be bf16; dt/dA/states fp32; cu int32");
  TORCH_CHECK(x.stride(2) == 1 && b.stride(2) == 1,
              "mamba_chunk_state: hdim and dstate strides must be 1");
  const int64_t seqlen = x.size(0), nheads = x.size(1), hdim = x.size(2);
  const int64_t ngroups = b.size(1), dstate = b.size(2);
  TORCH_CHECK(cu_chunk_seqlens.numel() >= 2 && b.size(0) == seqlen &&
                  ngroups > 0 && nheads % ngroups == 0,
              "mamba_chunk_state: invalid B shape or head/group ratio");
  const int64_t nchunks = cu_chunk_seqlens.numel() - 1;
  const int64_t chunk_size = dt.size(2);
  TORCH_CHECK(dt.size(0) == nheads && dt.size(1) == nchunks &&
                  dA_cumsum.sizes() == dt.sizes() && chunk_size > 0 &&
                  chunk_size <= INT32_MAX,
              "mamba_chunk_state: dt/dA/chunk table shape mismatch");
  TORCH_CHECK(states.size(0) == nchunks && states.size(1) == nheads &&
                  states.size(2) == hdim && states.size(3) == dstate,
              "mamba_chunk_state: output shape mismatch");
  if (nchunks == 0 || nheads == 0 || hdim == 0 || dstate == 0) return;
  TORCH_CHECK(nchunks <= 65535 && nheads <= 65535,
              "mamba_chunk_state: grid y/z limit exceeded");
  const int64_t num_pid_m = (hdim + kBM - 1) / kBM;
  const int64_t num_pid_n = (dstate + kBN - 1) / kBN;
  const dim3 grid(static_cast<unsigned>(num_pid_m * num_pid_n),
                  static_cast<unsigned>(nheads), static_cast<unsigned>(nchunks));
  mamba_chunk_state_kernel<<<grid, kThreads, 0, at::hip::getCurrentHIPStream()>>>(
      reinterpret_cast<const uint16_t*>(x.data_ptr()),
      reinterpret_cast<const uint16_t*>(b.data_ptr()), dt.data_ptr<float>(),
      dA_cumsum.data_ptr<float>(), cu_chunk_seqlens.data_ptr<int32_t>(),
      states.data_ptr<float>(), hdim, dstate, nheads, ngroups, chunk_size,
      x.stride(0), x.stride(1), x.stride(2), b.stride(0), b.stride(1), b.stride(2),
      dt.stride(0), dt.stride(1), dt.stride(2), dA_cumsum.stride(0),
      dA_cumsum.stride(1), dA_cumsum.stride(2), states.stride(0), states.stride(1),
      states.stride(2), states.stride(3));
}

}  // namespace strix
