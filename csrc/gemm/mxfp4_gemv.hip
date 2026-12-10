// SPDX-License-Identifier: GPL-3.0-only
// MXFP4 W4A16 GEMV for M <= 8: one warp per output row, eight rows per block,
// A staged in swizzled LDS per K chunk and shared by the eight warps. Weights
// are decoded in registers straight from the packed stream via v_perm_b32 into
// bf16x2 pairs and dotted with v_dot2_f32_bf16; each lane owns 32-K blocks
// (16 weight bytes + one e8m0 scale byte), prefetches the next block across
// intra- and inter-chunk steps (overlapping with strix::barrier()'s lgkmcnt-only
// wait), accumulates all M dot products, and reduces over the warp.
//
// Layout (Quark): w uint8 [N, K/2] (low nibble = even k), scales uint8
// [N, K/32] e8m0 (s == 0 is a zero block; s in 1..254 is 2^(s - 127)).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kBlock = 32;  // elements per e8m0 scale byte
constexpr int kRows = 8;    // output rows per block (one warp each)
constexpr int kThreads = kRows * kWave;

typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, b), c,
                                         false);
}

// Decode 8 OCP MXFP4 e2m1 nibbles (4 bytes, low nibble = even k) into 4 packed
// bf16x2 words (unscaled; the block's power-of-two e8m0 scale is applied in
// fp32 after the 32-element dot product). LUT: {0, 0.5, 1, 1.5, 2, 3, 4, 6} ->
// {0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0}.
__device__ __forceinline__ void decode_fp4x8(uint32_t word, uint32_t& w0,
                                             uint32_t& w1, uint32_t& w2,
                                             uint32_t& w3) {
  constexpr uint32_t kHiLo = 0x3F3F3F00u, kHiHi = 0x40404040u;
  constexpr uint32_t kLoLo = 0xC0800000u, kLoHi = 0xC0804000u;
  const uint32_t sel_e = word & 0x07070707u;
  const uint32_t sel_o = (word >> 4) & 0x07070707u;
  const uint32_t hi_e = __builtin_amdgcn_perm(kHiHi, kHiLo, sel_e) |
                        ((word << 4) & 0x80808080u);
  const uint32_t lo_e = __builtin_amdgcn_perm(kLoHi, kLoLo, sel_e);
  const uint32_t hi_o = __builtin_amdgcn_perm(kHiHi, kHiLo, sel_o) |
                        (word & 0x80808080u);
  const uint32_t lo_o = __builtin_amdgcn_perm(kLoHi, kLoLo, sel_o);
  const uint32_t e02 = __builtin_amdgcn_perm(hi_e, lo_e, 0x05010400u);
  const uint32_t e46 = __builtin_amdgcn_perm(hi_e, lo_e, 0x07030602u);
  const uint32_t o13 = __builtin_amdgcn_perm(hi_o, lo_o, 0x05010400u);
  const uint32_t o57 = __builtin_amdgcn_perm(hi_o, lo_o, 0x07030602u);
  w0 = __builtin_amdgcn_perm(o13, e02, 0x05040100u);
  w1 = __builtin_amdgcn_perm(o13, e02, 0x07060302u);
  w2 = __builtin_amdgcn_perm(o57, e46, 0x05040100u);
  w3 = __builtin_amdgcn_perm(o57, e46, 0x07060302u);
}

template <int M>
__global__ __launch_bounds__(kThreads) void mxfp4_gemv_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
    int N, int K, int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc) {
  // Keep s_a <= 16 KiB/WG so 4 WGs/CU (32 waves/CU) stay resident for all M:
  // M <= 4 stages 2048 K (2 blocks/lane/chunk); M > 4 stages 1024 K.
  constexpr int kChunk = (M <= 4) ? 2048 : 1024;
  constexpr int kChunkVec = kChunk / 8;  // 16-byte uint4 vectors per A row
  constexpr int kStageIters = (M * kChunkVec + kThreads - 1) / kThreads;
  constexpr int kSteps = kChunk / (kWave * kBlock);
  static_assert(kChunk % (kWave * kBlock) == 0);
  __shared__ __attribute__((aligned(16))) uint4 s_a[M][kChunkVec];

  const int lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
  const int n = blockIdx.x * kRows + warp;
  const bool live = n < N;
  const int total_blocks = K / kBlock;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  const uint8_t* wrow = w + int64_t(live ? n : 0) * ldw;
  const uint8_t* srow = scales + int64_t(live ? n : 0) * lds_n;

  // Prefetch the first weight block so it overlaps with the initial A staging.
  uint4 q_cur = {};
  uint32_t s_cur = 0;
  if (live && lane < total_blocks) {
    q_cur = *reinterpret_cast<const uint4*>(wrow + int64_t(lane) * 16);
    s_cur = srow[lane];
  }

  for (int k0 = 0; k0 < K; k0 += kChunk) {
    const int kc = min(kChunk, K - k0);
    const int nvec = kc >> 3;
    // Stage A rows [M][k0, k0+kc) cooperatively with XOR bank swizzle:
    // linear uint4 index u = (kb << 2) | c maps to u ^ ((kb >> 1) & 3) so
    // ds_load_b128 across 32 lanes (64-byte block stride) hits all 32 banks.
#pragma unroll
    for (int iter = 0; iter < kStageIters; ++iter) {
      const int i = threadIdx.x + iter * kThreads;
      if (i < M * kChunkVec) {
        const int m = i / kChunkVec;
        const int u = i % kChunkVec;
        if (u < nvec) {
          s_a[m][u ^ ((u >> 3) & 3)] = *reinterpret_cast<const uint4*>(
              a + int64_t(m) * lda + k0 + (u << 3));
        }
      }
    }
    barrier();

    const int b0 = k0 / kBlock;
    const int nb_c = kc / kBlock;
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const int kb = lane + step * kWave;
      if (live && kb < nb_c) {
        const int next_gb = b0 + kb + kWave;
        uint4 q_next = {};
        uint32_t s_next = 0;
        if (next_gb < total_blocks) {
          q_next =
              *reinterpret_cast<const uint4*>(wrow + int64_t(next_gb) * 16);
          s_next = srow[next_gb];
        }
        const int s0 = (kb << 2) | ((kb >> 1) & 3);
        const uint32_t words[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
        float p[M];
#pragma unroll
        for (int m = 0; m < M; ++m) p[m] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t w0, w1, w2, w3;
          decode_fp4x8(words[c], w0, w1, w2, w3);
          const int sidx = s0 ^ c;
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const uint4 av = s_a[m][sidx];
            p[m] = dot2_bf16(w0, av.x, p[m]);
            p[m] = dot2_bf16(w1, av.y, p[m]);
            p[m] = dot2_bf16(w2, av.z, p[m]);
            p[m] = dot2_bf16(w3, av.w, p[m]);
          }
        }
        const float scale = __uint_as_float(s_cur << 23);
#pragma unroll
        for (int m = 0; m < M; ++m)
          acc[m] = __builtin_fmaf(p[m], scale, acc[m]);
        q_cur = q_next;
        s_cur = s_next;
      }
    }
    if (k0 + kChunk < K) barrier();
  }

#pragma unroll
  for (int m = 0; m < M; ++m) {
    acc[m] = group_sum<kWave>(acc[m]);
    if (live && lane == 0)
      c[int64_t(m) * ldc + n] =
          static_cast<uint16_t>(pack_bf16x2(acc[m], 0.f) & 0xffffu);
  }
}

}  // namespace

// x: [M, K] bf16, M <= 8, K % 32 == 0; w: uint8 [N, K/2] (rows 16-byte
// aligned); scales: uint8 [N, K/32]. Returns [M, N] bf16.
torch::Tensor mxfp4_gemv(const torch::Tensor& x, const torch::Tensor& w,
                         const torch::Tensor& scales) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  x.stride(1) == 1 && x.stride(0) % 8 == 0,
              "x must be bf16 [M, K] with 16-byte aligned rows");
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 2 &&
                  w.stride(1) == 1 && w.stride(0) % 16 == 0,
              "w must be uint8 [N, K/2] with 16-byte aligned rows");
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(m >= 1 && m <= kRows, "mxfp4_gemv is for M <= ", kRows);
  TORCH_CHECK(w.size(1) * 2 == k && k % kBlock == 0, "K mismatch or K % 32");
  TORCH_CHECK(scales.scalar_type() == at::kByte && scales.dim() == 2 &&
                  scales.size(0) == n && scales.size(1) == k / kBlock &&
                  scales.stride(1) == 1,
              "scales must be uint8 [N, K/32]");
  auto c = torch::empty({m, n}, x.options());
  if (m == 0 || n == 0) return c;
  auto stream = at::hip::getCurrentHIPStream();
#define STRIX_MX_GEMV(M)                                                     \
  mxfp4_gemv_kernel<M><<<dim3((n + kRows - 1) / kRows), kThreads, 0,         \
                         stream>>>(                                          \
      reinterpret_cast<uint16_t*>(c.data_ptr()),                             \
      reinterpret_cast<const uint16_t*>(x.data_ptr()),                       \
      reinterpret_cast<const uint8_t*>(w.data_ptr()),                        \
      reinterpret_cast<const uint8_t*>(scales.data_ptr()), int(n), int(k),    \
      x.stride(0), w.stride(0), scales.stride(0), c.stride(0))
  if (m == 1) STRIX_MX_GEMV(1);
  else if (m == 2) STRIX_MX_GEMV(2);
  else if (m == 3) STRIX_MX_GEMV(3);
  else if (m == 4) STRIX_MX_GEMV(4);
  else if (m == 5) STRIX_MX_GEMV(5);
  else if (m == 6) STRIX_MX_GEMV(6);
  else if (m == 7) STRIX_MX_GEMV(7);
  else STRIX_MX_GEMV(8);
#undef STRIX_MX_GEMV
  return c;
}

}  // namespace strix
