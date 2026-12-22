// SPDX-License-Identifier: GPL-3.0-only
// LUT16-G32 W4A16 GEMV for M <= 8: one warp per output row, kRows rows per
// block, A staged in swizzled LDS per K chunk and shared by the block's warps.
// Modeled directly on mxfp4_gemv.hip: weights are decoded in registers straight
// from the packed 4-bit nibble stream via v_perm_b32 into bf16x2 pairs using
// the 16-level symmetric Lloyd-Max Gaussian codebook (kLut16Bf16, sign-
// magnitude nibble encoding: bit 3 = sign, bits 0..2 = magnitude 0..7) and
// dotted with v_dot2_f32_bf16; each lane owns 32-K blocks (16 weight bytes +
// one bf16 group scale), prefetches the next block inside its chunk,
// accumulates all M dot products, and reduces over the warp.
//
// Layout: w uint8 [N, K/2] (low nibble = even k, high nibble = odd k),
// scales bfloat16 [N, K/32] (one bf16 scale per 32 consecutive K elements).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

#ifndef STRIX_LUT16_GEMV_NT
#define STRIX_LUT16_GEMV_NT 1
#endif
#ifndef STRIX_LUT16_GEMV_ROWS
#define STRIX_LUT16_GEMV_ROWS 16
#endif
#ifndef STRIX_LUT16_GEMV_STAGGER
#define STRIX_LUT16_GEMV_STAGGER 1
#endif

namespace strix {
namespace {

constexpr int kBlock = 32;                    // elements per bf16 scale
constexpr int kMaxM = 8;                      // rows the op decodes (M <= 8)
constexpr int kRows = STRIX_LUT16_GEMV_ROWS;  // output rows per block
constexpr int kThreads = kRows * kWave;
static_assert(kRows == 8 || kRows == 16, "STRIX_LUT16_GEMV_ROWS must be 8 or 16");
static_assert(kThreads <= 1024, "a block of kRows warps fits one CU");

typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, b), c,
                                         false);
}

// Decode 8 sign-magnitude LUT16 nibbles (4 bytes, low nibble = even k) into 4
// packed bf16x2 words (unscaled; the block's bf16 scale is applied in fp32
// after the 32-element dot product). Positive BF16 magnitudes from w4_lut16.h:
//   0: 0x3D32, 1: 0x3E08, 2: 0x3E6D, 3: 0x3EAC,
//   4: 0x3EE8, 5: 0x3F17, 6: 0x3F42, 7: 0x3F80.
__device__ __forceinline__ void decode_lut16x8(uint32_t word, uint32_t& w0,
                                               uint32_t& w1, uint32_t& w2,
                                               uint32_t& w3) {
  constexpr uint32_t kHiLo = 0x3E3E3E3Du, kHiHi = 0x3F3F3F3Eu;
  constexpr uint32_t kLoLo = 0xAC6D0832u, kLoHi = 0x804217E8u;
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

__device__ __forceinline__ u32x4 load_nt16(const uint8_t* p) {
#if STRIX_LUT16_GEMV_NT
  return __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
#else
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  return u32x4{v.x, v.y, v.z, v.w};
#endif
}

__device__ __forceinline__ uint32_t load_nt_bf16(const uint16_t* p) {
#if STRIX_LUT16_GEMV_NT
  return static_cast<uint32_t>(__builtin_nontemporal_load(p));
#else
  return static_cast<uint32_t>(*p);
#endif
}

template <int M>
constexpr int lut16_chunk() {
  return M <= 4 ? 2048 : 1024;
}

template <int M, int THREADS>
constexpr int lut16_gemv_waves(int chunk) {
  const int lds = ((M * (chunk / 8) * 16 + 511) / 512) * 512;
  const int blocks = 131072 / lds;
  const int waves = blocks * (THREADS / kWave) / 4;
  const int cap = THREADS > 256 ? 8 : 12;
  return waves < 1 ? 1 : waves > cap ? cap : waves;
}

template <int M>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(lut16_gemv_waves<M, kThreads>(lut16_chunk<M>())))) void
lut16_gemv_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ scales,
    int N, int K, int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc) {
  constexpr int kChunk = lut16_chunk<M>();
  constexpr int kChunkVec = kChunk / 8;  // 16-byte uint4 vectors per A row
  constexpr int kStageIters = (M * kChunkVec + kThreads - 1) / kThreads;
  constexpr int kSteps = kChunk / (kWave * kBlock);
  static_assert(kChunk % (kWave * kBlock) == 0);
  static_assert(M * kChunkVec * 16 <= 131072, "s_a fits one WGP's LDS");
  static_assert(lut16_gemv_waves<M, kThreads>(kChunk) >= 1,
                "the LDS keeps at least one block per SIMD resident");
  __shared__ __attribute__((aligned(16))) uint4 s_a[M][kChunkVec];

  const int lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
  const int n = blockIdx.x * kRows + warp;
  const bool live = n < N;
  const int total_blocks = K / kBlock;

  const int k_off = STRIX_LUT16_GEMV_STAGGER ? ((warp * 8) & (kWave - 1)) : 0;
  const int kb_lane = (lane + k_off) & (kWave - 1);
  const int nchunks = max((K + kChunk - 1) / kChunk, 1);
  int ci = STRIX_LUT16_GEMV_STAGGER ? (int(blockIdx.x) * 7) % nchunks : 0;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  const uint8_t* wrow = w + int64_t(live ? n : 0) * ldw;
  const uint16_t* srow = scales + int64_t(live ? n : 0) * lds_n;

  auto load = [&](int gb, u32x4& q, uint32_t& s) {
    if (gb < total_blocks) {
      q = load_nt16(wrow + int64_t(gb) * 16);
      s = load_nt_bf16(srow + gb);
    }
  };

  for (int done = 0; done < nchunks; ++done) {
    const int k0 = ci * kChunk;
    const int kc = min(kChunk, K - k0);
    const int nvec = kc >> 3;
    const int b0 = k0 / kBlock;
    const int nb_c = kc / kBlock;
    u32x4 q_cur = u32x4{};
    uint32_t s_cur = 0;
    if (live) load(b0 + kb_lane, q_cur, s_cur);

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

#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const int kb = kb_lane + step * kWave;
      if (live && kb < nb_c) {
        __builtin_amdgcn_sched_barrier(0);
        u32x4 q_next = u32x4{};
        uint32_t s_next = 0;
        if (step + 1 < kSteps) load(b0 + kb + kWave, q_next, s_next);
        __builtin_amdgcn_sched_barrier(0);
        const int s0 = (kb << 2) | ((kb >> 1) & 3);
        const uint32_t words[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
        float p[M];
#pragma unroll
        for (int m = 0; m < M; ++m) p[m] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t w0, w1, w2, w3;
          decode_lut16x8(words[c], w0, w1, w2, w3);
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
        const float scale = __uint_as_float(s_cur << 16);
#pragma unroll
        for (int m = 0; m < M; ++m)
          acc[m] = __builtin_fmaf(p[m], scale, acc[m]);
        __builtin_amdgcn_sched_barrier(0);
        q_cur = q_next;
        s_cur = s_next;
      }
    }
    if (done + 1 < nchunks) barrier();
    if (++ci == nchunks) ci = 0;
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
// aligned); scales: bfloat16 [N, K/32]. Returns [M, N] bf16.
torch::Tensor lut16_gemv(const torch::Tensor& x, const torch::Tensor& w,
                         const torch::Tensor& scales) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  x.stride(1) == 1 && x.stride(0) % 8 == 0,
              "x must be bf16 [M, K] with 16-byte aligned rows");
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 2 &&
                  w.stride(1) == 1 && w.stride(0) % 16 == 0,
              "w must be uint8 [N, K/2] with 16-byte aligned rows");
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(m >= 1 && m <= kMaxM, "lut16_gemv is for M <= ", kMaxM);
  TORCH_CHECK(w.size(1) * 2 == k && k % kBlock == 0, "K mismatch or K % 32");
  TORCH_CHECK(scales.scalar_type() == at::kBFloat16 && scales.dim() == 2 &&
                  scales.size(0) == n && scales.size(1) == k / kBlock &&
                  scales.stride(1) == 1,
              "scales must be bfloat16 [N, K/32]");
  auto c = torch::empty({m, n}, x.options());
  if (m == 0 || n == 0) return c;
  auto stream = at::hip::getCurrentHIPStream();
#define STRIX_LUT16_GEMV(M)                                                     \
  lut16_gemv_kernel<M><<<dim3((n + kRows - 1) / kRows), kThreads, 0,            \
                         stream>>>(                                             \
      reinterpret_cast<uint16_t*>(c.data_ptr()),                                \
      reinterpret_cast<const uint16_t*>(x.data_ptr()),                          \
      reinterpret_cast<const uint8_t*>(w.data_ptr()),                           \
      reinterpret_cast<const uint16_t*>(scales.data_ptr()), int(n), int(k),     \
      x.stride(0), w.stride(0), scales.stride(0), c.stride(0))
  if (m == 1) STRIX_LUT16_GEMV(1);
  else if (m == 2) STRIX_LUT16_GEMV(2);
  else if (m == 3) STRIX_LUT16_GEMV(3);
  else if (m == 4) STRIX_LUT16_GEMV(4);
  else if (m == 5) STRIX_LUT16_GEMV(5);
  else if (m == 6) STRIX_LUT16_GEMV(6);
  else if (m == 7) STRIX_LUT16_GEMV(7);
  else STRIX_LUT16_GEMV(8);
#undef STRIX_LUT16_GEMV
  return c;
}

}  // namespace strix
