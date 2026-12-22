// SPDX-License-Identifier: GPL-3.0-only
// W5A16-G32 GEMV for M <= 8: one warp per output row, kRows rows per block,
// A staged in swizzled LDS per K chunk and shared by the block's warps.
//
// Packed 5-bit split 4+1 layout (matching `pack_w5g32` in colab_*_common.py):
//   Every 8 consecutive K elements occupy 5 bytes:
//     bytes 0..3: low 4 bits of all 8 values (lo nibble even, hi nibble odd)
//     byte  4:    high 1 bit of all 8 values (bit j = bit 4 of elem j)
//   Unsigned u = q + 16 in [0..31], signed integer value q = u - 16 in [-16..15].
//   Each 32-element group occupies 20 bytes (5 uint32_t words, 4-byte aligned)
//   paired with one bf16 group scale in `scales [N, K/32]`.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

#ifndef STRIX_W5_GEMV_NT
#define STRIX_W5_GEMV_NT 1
#endif
#ifndef STRIX_W5_GEMV_ROWS
#define STRIX_W5_GEMV_ROWS 16
#endif
#ifndef STRIX_W5_GEMV_STAGGER
#define STRIX_W5_GEMV_STAGGER 1
#endif

namespace strix {
namespace {

constexpr int kBlock = 32;                  // elements per bf16 scale
constexpr int kBlockBytes = 20;             // 32 * 5 / 8 = 20 bytes per block
constexpr int kMaxM = 8;                    // rows the op decodes (M <= 8)
constexpr int kRows = STRIX_W5_GEMV_ROWS;   // output rows per block
constexpr int kThreads = kRows * kWave;
static_assert(kRows == 8 || kRows == 16, "STRIX_W5_GEMV_ROWS must be 8 or 16");
static_assert(kThreads <= 1024, "a block of kRows warps fits one CU");

typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));

struct W5Blk {
  uint32_t w0, w1, w2, w3, w4;
};

__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, b), c,
                                         false);
}

// Decode 8 5-bit unsigned values (4 lo-nibble bytes + 1 hi-bit byte) into
// 4 packed bf16x2 words representing exact integers (u - 16) in [-16, 15].
__device__ __forceinline__ void decode_w5x8(uint32_t lo, uint32_t hi,
                                            uint32_t& o0, uint32_t& o1,
                                            uint32_t& o2, uint32_t& o3) {
  auto cvt = [](uint32_t u) -> float {
    return static_cast<float>(static_cast<int>(u) - 16);
  };
  const uint32_t u0 = (lo & 0xfu) | ((hi & 0x01u) << 4);
  const uint32_t u1 = ((lo >> 4) & 0xfu) | ((hi & 0x02u) << 3);
  const uint32_t u2 = ((lo >> 8) & 0xfu) | ((hi & 0x04u) << 2);
  const uint32_t u3 = ((lo >> 12) & 0xfu) | ((hi & 0x08u) << 1);
  const uint32_t u4 = ((lo >> 16) & 0xfu) | (hi & 0x10u);
  const uint32_t u5 = ((lo >> 20) & 0xfu) | ((hi & 0x20u) >> 1);
  const uint32_t u6 = ((lo >> 24) & 0xfu) | ((hi & 0x40u) >> 2);
  const uint32_t u7 = ((lo >> 28) & 0xfu) | ((hi & 0x80u) >> 3);
  o0 = pack_bf16x2(cvt(u0), cvt(u1));
  o1 = pack_bf16x2(cvt(u2), cvt(u3));
  o2 = pack_bf16x2(cvt(u4), cvt(u5));
  o3 = pack_bf16x2(cvt(u6), cvt(u7));
}

__device__ __forceinline__ W5Blk load_nt20(const uint8_t* p) {
  const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
#if STRIX_W5_GEMV_NT
  return W5Blk{__builtin_nontemporal_load(q + 0),
               __builtin_nontemporal_load(q + 1),
               __builtin_nontemporal_load(q + 2),
               __builtin_nontemporal_load(q + 3),
               __builtin_nontemporal_load(q + 4)};
#else
  return W5Blk{q[0], q[1], q[2], q[3], q[4]};
#endif
}

__device__ __forceinline__ uint32_t load_nt_bf16(const uint16_t* p) {
#if STRIX_W5_GEMV_NT
  return static_cast<uint32_t>(__builtin_nontemporal_load(p));
#else
  return static_cast<uint32_t>(*p);
#endif
}

template <int M>
constexpr int w5_chunk() {
  return M <= 4 ? 2048 : 1024;
}

template <int M, int THREADS>
constexpr int w5_gemv_waves(int chunk) {
  const int lds = ((M * (chunk / 8) * 16 + 511) / 512) * 512;
  const int blocks = 131072 / lds;
  const int waves = blocks * (THREADS / kWave) / 4;
  const int cap = THREADS > 256 ? 8 : 12;
  return waves < 1 ? 1 : waves > cap ? cap : waves;
}

template <int M>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(w5_gemv_waves<M, kThreads>(w5_chunk<M>())))) void
w5_gemv_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ scales,
    int N, int K, int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc) {
  constexpr int kChunk = w5_chunk<M>();
  constexpr int kChunkVec = kChunk / 8;  // 16-byte uint4 vectors per A row
  constexpr int kStageIters = (M * kChunkVec + kThreads - 1) / kThreads;
  constexpr int kSteps = kChunk / (kWave * kBlock);
  static_assert(kChunk % (kWave * kBlock) == 0);
  static_assert(M * kChunkVec * 16 <= 131072, "s_a fits one WGP's LDS");
  static_assert(w5_gemv_waves<M, kThreads>(kChunk) >= 1,
                "the LDS keeps at least one block per SIMD resident");
  __shared__ __attribute__((aligned(16))) uint4 s_a[M][kChunkVec];

  const int lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
  const int n = blockIdx.x * kRows + warp;
  const bool live = n < N;
  const int total_blocks = K / kBlock;

  const int k_off = STRIX_W5_GEMV_STAGGER ? ((warp * 8) & (kWave - 1)) : 0;
  const int kb_lane = (lane + k_off) & (kWave - 1);
  const int nchunks = max((K + kChunk - 1) / kChunk, 1);
  int ci = STRIX_W5_GEMV_STAGGER ? (int(blockIdx.x) * 7) % nchunks : 0;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  const uint8_t* wrow = w + int64_t(live ? n : 0) * ldw;
  const uint16_t* srow = scales + int64_t(live ? n : 0) * lds_n;

  auto load = [&](int gb, W5Blk& q, uint32_t& s) {
    if (gb < total_blocks) {
      q = load_nt20(wrow + int64_t(gb) * kBlockBytes);
      s = load_nt_bf16(srow + gb);
    }
  };

  for (int done = 0; done < nchunks; ++done) {
    const int k0 = ci * kChunk;
    const int kc = min(kChunk, K - k0);
    const int nvec = kc >> 3;
    const int b0 = k0 / kBlock;
    const int nb_c = kc / kBlock;
    W5Blk q_cur = W5Blk{};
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
        W5Blk q_next = W5Blk{};
        uint32_t s_next = 0;
        if (step + 1 < kSteps) load(b0 + kb + kWave, q_next, s_next);
        __builtin_amdgcn_sched_barrier(0);
        const int s0 = (kb << 2) | ((kb >> 1) & 3);
        const uint32_t los[4] = {
            q_cur.w0,
            (q_cur.w1 >> 8) | (q_cur.w2 << 24),
            (q_cur.w2 >> 16) | (q_cur.w3 << 16),
            (q_cur.w3 >> 24) | (q_cur.w4 << 8),
        };
        const uint32_t his[4] = {
            q_cur.w1 & 0xffu,
            (q_cur.w2 >> 8) & 0xffu,
            (q_cur.w3 >> 16) & 0xffu,
            q_cur.w4 >> 24,
        };
        float p[M];
#pragma unroll
        for (int m = 0; m < M; ++m) p[m] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t w0, w1, w2, w3;
          decode_w5x8(los[c], his[c], w0, w1, w2, w3);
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

// x: [M, K] bf16, M <= 8, K % 32 == 0; w: uint8 [N, K*5/8] (rows 4-byte
// aligned); scales: bfloat16 [N, K/32]. Returns [M, N] bf16.
torch::Tensor w5_gemv(const torch::Tensor& x, const torch::Tensor& w,
                      const torch::Tensor& scales) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  x.stride(1) == 1 && x.stride(0) % 8 == 0,
              "x must be bf16 [M, K] with 16-byte aligned rows");
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 2 &&
                  w.stride(1) == 1 && w.stride(0) % 4 == 0,
              "w must be uint8 [N, K*5/8] with 4-byte aligned rows");
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(m >= 1 && m <= kMaxM, "w5_gemv is for M <= ", kMaxM);
  TORCH_CHECK(k % kBlock == 0 && w.size(1) == (k / 8) * 5,
              "K mismatch or K % 32");
  TORCH_CHECK(scales.scalar_type() == at::kBFloat16 && scales.dim() == 2 &&
                  scales.size(0) == n && scales.size(1) == k / kBlock &&
                  scales.stride(1) == 1,
              "scales must be bfloat16 [N, K/32]");
  auto c = torch::empty({m, n}, x.options());
  if (m == 0 || n == 0) return c;
  auto stream = at::hip::getCurrentHIPStream();
#define STRIX_W5_GEMV(M)                                                     \
  w5_gemv_kernel<M><<<dim3((n + kRows - 1) / kRows), kThreads, 0,            \
                      stream>>>(                                             \
      reinterpret_cast<uint16_t*>(c.data_ptr()),                             \
      reinterpret_cast<const uint16_t*>(x.data_ptr()),                       \
      reinterpret_cast<const uint8_t*>(w.data_ptr()),                        \
      reinterpret_cast<const uint16_t*>(scales.data_ptr()), int(n), int(k),  \
      x.stride(0), w.stride(0), scales.stride(0), c.stride(0))
  switch (m) {
    case 1: STRIX_W5_GEMV(1); break;
    case 2: STRIX_W5_GEMV(2); break;
    case 3: STRIX_W5_GEMV(3); break;
    case 4: STRIX_W5_GEMV(4); break;
    case 5: STRIX_W5_GEMV(5); break;
    case 6: STRIX_W5_GEMV(6); break;
    case 7: STRIX_W5_GEMV(7); break;
    case 8: STRIX_W5_GEMV(8); break;
  }
#undef STRIX_W5_GEMV
  return c;
}

}  // namespace strix
