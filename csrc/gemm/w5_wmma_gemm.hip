// SPDX-License-Identifier: GPL-3.0-only
// W5A16-G32 GEMM and dequant: C[M, N] = A[M, K] (bf16) x W[N, K]^T,
// with W in packed 5-bit split 4+1 layout (5 bytes per 8 weights, 20 bytes
// per 32-element group) and one bf16 scale per 32 consecutive K elements:
//   weight u8 [N, K*5/8], scales bf16 [N, K/32].
//
// Modeled directly on lut16_wmma_gemm.hip: weights are decoded to bf16 as they
// are staged into LDS and the main loop is a plain bf16 WMMA GEMM (W5A16).
// w5_dequant produces the exact same bf16 [N, K] matrix for large-M hipBLASLt
// prefill and XDNA2 NPU slice extraction.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

#ifndef STRIX_W5_FRAG_V2
#define STRIX_W5_FRAG_V2 1
#endif
#ifndef STRIX_W5_WAVES_ATTR
#define STRIX_W5_WAVES_ATTR 1
#endif
#ifndef STRIX_W5_SWIZZLE
#define STRIX_W5_SWIZZLE 1
#endif
#ifndef STRIX_W5_SWIZZLE_G
#define STRIX_W5_SWIZZLE_G 8
#endif
static_assert(!STRIX_W5_SWIZZLE || STRIX_W5_SWIZZLE_G > 0,
              "the swizzle panel needs at least one M block");

namespace strix {
namespace {

constexpr int kBlock = 32;      // elements per bf16 scale
constexpr int kBlockBytes = 20; // 32 * 5 / 8 bytes per block
constexpr int kPad = 8;         // LDS row pitch BK + kPad
constexpr int kBK = 128;

struct W5Blk {
  uint32_t w0, w1, w2, w3, w4;
};

__device__ __forceinline__ void decode_w5x8_scaled(
    uint32_t lo, uint32_t hi, float sf, float neg48_sf, uint32_t& o0,
    uint32_t& o1, uint32_t& o2, uint32_t& o3) {
  auto cvt = [sf, neg48_sf](uint32_t u) -> float {
    // 0x4200 | (u << 2) is exact bf16(32 + u) for u in [0..31]; FMA gives (u - 16) * sf
    // without any int32 -> float conversion.
    const float f32 = __uint_as_float((0x4200u | (u << 2)) << 16);
    return __builtin_fmaf(f32, sf, neg48_sf);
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

#if STRIX_W5_FRAG_V2
__device__ __forceinline__ bf16x16 load_frag_v2(const uint16_t* base, int64_t ld,
                                                int lane) {
  typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
  const uint4* p = reinterpret_cast<const uint4*>(base + (lane % 16) * ld);
  const uint4 lo = p[0], hi = p[1];
  const u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  return __builtin_bit_cast(bf16x16, v);
}
#endif

__device__ __forceinline__ bf16x16 w5_load_frag(const uint16_t* base,
                                                int64_t ld, int lane) {
#if STRIX_W5_FRAG_V2
  return load_frag_v2(base, ld, lane);
#else
  return load_frag_bf16(base, ld, lane);
#endif
}

template <int BM, int BN, int WAVES_M, int WAVES_N, int BK>
constexpr int w5_wmma_waves() {
  constexpr int kLds = ((((BM + BN) * (BK + kPad) * 2) + 511) / 512) * 512;
  constexpr int kBlocks = 131072 / kLds;
  constexpr int kTotalWaves = WAVES_M * WAVES_N;
  constexpr int kWaves = kBlocks * kTotalWaves / 4;
  constexpr int kCap = kTotalWaves > 8 ? 8 : 12;
  return kWaves < 1 ? 1 : kWaves > kCap ? kCap : kWaves;
}

#if STRIX_W5_WAVES_ATTR
#define W5_WAVES_ATTR(...) __attribute__((amdgpu_waves_per_eu(__VA_ARGS__)))
#else
#define W5_WAVES_ATTR(...)
#endif

template <int BM, int BN, int WAVES_M, int WAVES_N, int BK, bool STAGGER>
__global__ __launch_bounds__(WAVES_M* WAVES_N* kWave)
    W5_WAVES_ATTR(w5_wmma_waves<BM, BN, WAVES_M, WAVES_N, BK>())
void w5_gemm_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ bias, int M, int N, int K, int64_t lda,
    int64_t ldw, int64_t lds_n, int64_t ldb, int64_t ldc) {
  constexpr int kPitch = BK + kPad;
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kChunksA = BM * BK / 8;       // 16-byte bf16 chunks of A
  constexpr int kChunksB = BN * BK / kBlock;  // 20-byte W5 chunks (32 k)
  constexpr int kLoadsA = kChunksA / kThreads, kLoadsB = kChunksB / kThreads;
  static_assert(kChunksA % kThreads == 0 && kChunksB % kThreads == 0);

  __shared__ __attribute__((aligned(16))) uint16_t s_a[BM * kPitch];
  __shared__ __attribute__((aligned(16))) uint16_t s_b[BN * kPitch];

  int bx = blockIdx.x, by = blockIdx.y;
  if (STRIX_W5_SWIZZLE && gridDim.y > 1) {
    const int G = STRIX_W5_SWIZZLE_G;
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
  W5Blk rb[kLoadsB];
  uint32_t rs[kLoadsB];

  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads, r = ch / (BK / 8), c8 = (ch % (BK / 8)) * 8;
      uint4 v = {};
      if (m0 + r < M) v = *reinterpret_cast<const uint4*>(a + int64_t(m0 + r) * lda + k0 + c8);
      ra[i] = v;
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads, r = ch / (BK / kBlock);
      const int k32 = (ch % (BK / kBlock)) * kBlock;
      W5Blk v = {};
      uint32_t s = 0;
      if (n0 + r < N) {
        const int gb = (k0 + k32) / kBlock;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(
            w + int64_t(n0 + r) * ldw + int64_t(gb) * kBlockBytes);
        v = W5Blk{p[0], p[1], p[2], p[3], p[4]};
        s = scales[int64_t(n0 + r) * lds_n + gb];
      }
      rb[i] = v;
      rs[i] = s;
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
      const int ch = tid + i * kThreads, r = ch / (BK / kBlock);
      const int k32 = (ch % (BK / kBlock)) * kBlock;
      const float sf = __uint_as_float(rs[i] << 16);
      const float neg48_sf = -48.f * sf;
      const W5Blk& b = rb[i];
      const uint32_t los[4] = {
          b.w0,
          (b.w1 >> 8) | (b.w2 << 24),
          (b.w2 >> 16) | (b.w3 << 16),
          (b.w3 >> 24) | (b.w4 << 8),
      };
      const uint32_t his[4] = {
          b.w1 & 0xffu,
          (b.w2 >> 8) & 0xffu,
          (b.w3 >> 16) & 0xffu,
          b.w4 >> 24,
      };
      uint32_t o[16];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        decode_w5x8_scaled(los[h], his[h], sf, neg48_sf,
                           o[4 * h], o[4 * h + 1], o[4 * h + 2], o[4 * h + 3]);
      }
      uint32_t* dst = reinterpret_cast<uint32_t*>(s_b + r * kPitch + k32);
      *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<uint4*>(dst + 4) = make_uint4(o[4], o[5], o[6], o[7]);
      *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o[8], o[9], o[10], o[11]);
      *reinterpret_cast<uint4*>(dst + 12) = make_uint4(o[12], o[13], o[14], o[15]);
    }
  };

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};

  const int nch = K / BK;
  const int stagger = STAGGER ? (bx * 7 + by * 3) % nch : 0;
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
        fb[j] = w5_load_frag(s_b + (wn * TN + j * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
      for (int i = 0; i < FM; ++i) {
        const bf16x16 fa = w5_load_frag(s_a + (wm * TM + i * 16) * kPitch + kk, kPitch, lane);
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
        float v = acc[i][j][e];
        if (bias)
          v += __uint_as_float(uint32_t(bias[int64_t(m) * ldb + n]) << 16);
        c[int64_t(m) * ldc + n] = static_cast<uint16_t>(pack_bf16x2(v, 0.f) & 0xffffu);
      }
    }
}

__global__ __launch_bounds__(256) void w5_dequant_kernel(
    uint16_t* __restrict__ out, const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ scales, int N, int K, int64_t ldw, int64_t lds_n) {
  const int64_t ch = int64_t(blockIdx.x) * 256 + threadIdx.x;
  const int per_row = K / kBlock;
  if (ch >= int64_t(N) * per_row) return;
  const int r = int(ch / per_row), b = int(ch % per_row);
  const uint32_t* p = reinterpret_cast<const uint32_t*>(
      w + int64_t(r) * ldw + int64_t(b) * kBlockBytes);
  const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
  const float sf = __uint_as_float(uint32_t(scales[int64_t(r) * lds_n + b]) << 16);
  const float neg48_sf = -48.f * sf;
  const uint32_t los[4] = {
      w0,
      (w1 >> 8) | (w2 << 24),
      (w2 >> 16) | (w3 << 16),
      (w3 >> 24) | (w4 << 8),
  };
  const uint32_t his[4] = {
      w1 & 0xffu,
      (w2 >> 8) & 0xffu,
      (w3 >> 16) & 0xffu,
      w4 >> 24,
  };
  uint32_t o[16];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    decode_w5x8_scaled(los[h], his[h], sf, neg48_sf,
                       o[4 * h], o[4 * h + 1], o[4 * h + 2], o[4 * h + 3]);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + int64_t(r) * K + int64_t(b) * kBlock);
  dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
  dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
  dst[2] = make_uint4(o[8], o[9], o[10], o[11]);
  dst[3] = make_uint4(o[12], o[13], o[14], o[15]);
}

}  // namespace

template <int BM, int BN, int WAVES_M, int WAVES_N, int BK, bool STAGGER>
static void w5_launch(const at::Tensor& x, const at::Tensor& w,
                      const at::Tensor& scales,
                      const std::optional<at::Tensor>& bias,
                      at::Tensor& c, int64_t ldb) {
  const int m = (int)x.size(0), n = (int)w.size(0), k = (int)x.size(1);
  w5_gemm_kernel<BM, BN, WAVES_M, WAVES_N, BK, STAGGER>
      <<<dim3((unsigned)((n + BN - 1) / BN), (unsigned)((m + BM - 1) / BM)),
         WAVES_M * WAVES_N * kWave, 0, at::hip::getCurrentHIPStream()>>>(
          reinterpret_cast<uint16_t*>(c.data_ptr()),
          reinterpret_cast<const uint16_t*>(x.data_ptr()),
          reinterpret_cast<const uint8_t*>(w.data_ptr()),
          reinterpret_cast<const uint16_t*>(scales.data_ptr()),
          bias ? reinterpret_cast<const uint16_t*>(bias->data_ptr()) : nullptr,
          m, n, k, x.stride(0), w.stride(0), scales.stride(0), ldb, c.stride(0));
}

static int64_t w5_ldb(const std::optional<at::Tensor>& bias, int64_t m, int64_t n) {
  if (!bias) return 0;
  TORCH_CHECK(bias->scalar_type() == at::kBFloat16, "bias must be bf16");
  if (bias->dim() == 1) {
    TORCH_CHECK(bias->numel() == n && bias->stride(0) == 1,
                "bias must be [N=", n, "] contiguous");
    return 0;
  }
  TORCH_CHECK(bias->dim() == 2 && bias->size(0) == m && bias->size(1) == n &&
                  bias->stride(1) == 1,
              "bias must be bf16 [N] or [M, N]");
  return bias->stride(0);
}

torch::Tensor w5_wmma_gemm(const torch::Tensor& w, const torch::Tensor& x,
                           const torch::Tensor& scales,
                           const std::optional<torch::Tensor>& bias) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 &&
                  x.stride(0) % 8 == 0,
              "x must be bf16 [M, K] with 16-byte aligned rows");
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 2 && w.stride(1) == 1 &&
                  w.stride(0) % 4 == 0,
              "w must be uint8 [N, K*5/8] with 4-byte aligned rows");
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(k % kBK == 0 && w.size(1) == (k / 8) * 5,
              "K must be a multiple of ", kBK, " and match w bytes");
  TORCH_CHECK(scales.scalar_type() == at::kBFloat16 && scales.dim() == 2 &&
                  scales.size(0) == n && scales.size(1) == k / kBlock &&
                  scales.stride(1) == 1,
              "scale must be bfloat16 [N, K/32]");
  const int64_t ldb = w5_ldb(bias, m, n);
  auto c = torch::empty({m, n}, x.options());
  if (m == 0 || n == 0) return c;

#define STRIX_W5(BM, BN, WM, WN) \
  w5_launch<BM, BN, WM, WN, 64, true>(x, w, scales, bias, c, ldb)
#define STRIX_W5K(BM, BN, WM, WN, BK) \
  w5_launch<BM, BN, WM, WN, BK, true>(x, w, scales, bias, c, ldb)
  if (m <= 16) {
    if (n >= 8192) STRIX_W5K(16, 64, 1, 4, 128);
    else STRIX_W5K(16, 32, 1, 2, 128);
  }
  else if (m <= 32) STRIX_W5K(32, 64, 1, 4, 128);
  else if (m <= 64) STRIX_W5K(64, 64, 2, 4, 128);
  else STRIX_W5(128, 128, 2, 4);
#undef STRIX_W5
#undef STRIX_W5K
  return c;
}

torch::Tensor w5_dequant(const torch::Tensor& w, const torch::Tensor& scales) {
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 2 && w.stride(1) == 1 &&
                  w.stride(0) % 4 == 0,
              "w must be uint8 [N, K*5/8] with 4-byte aligned rows");
  TORCH_CHECK(w.size(1) % 5 == 0, "w byte width must be a multiple of 5");
  const int64_t n = w.size(0), k = (w.size(1) / 5) * 8;
  TORCH_CHECK(k % kBlock == 0, "K must be a multiple of ", kBlock);
  TORCH_CHECK(scales.scalar_type() == at::kBFloat16 && scales.dim() == 2 &&
                  scales.size(0) == n && scales.size(1) == k / kBlock &&
                  scales.stride(1) == 1,
              "scale must be bfloat16 [N, K/32]");
  auto out = torch::empty({n, k}, w.options().dtype(at::kBFloat16));
  const int64_t chunks = n * (k / kBlock);
  if (chunks == 0) return out;
  w5_dequant_kernel<<<dim3(unsigned((chunks + 255) / 256)), 256, 0,
                      at::hip::getCurrentHIPStream()>>>(
      reinterpret_cast<uint16_t*>(out.data_ptr()), w.data_ptr<uint8_t>(),
      reinterpret_cast<const uint16_t*>(scales.data_ptr()), int(n), int(k),
      w.stride(0), scales.stride(0));
  return out;
}

}  // namespace strix
