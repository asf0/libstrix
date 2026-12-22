// SPDX-License-Identifier: GPL-3.0-only
// LUT16-G32 W4A16 GEMM and dequant: C[M, N] = A[M, K] (bf16) x W[N, K]^T,
// with W packed sign-magnitude 4-bit nibbles mapping to the 16-level symmetric
// Lloyd-Max Gaussian codebook (kLut16Bf16, bit 3 = sign, bits 0..2 = mag 0..7)
// and one bf16 scale per 32 consecutive K elements:
//   weight u8 [N, K/2] (low nibble = even k, high nibble = odd k),
//   scales bf16 [N, K/32].
//
// Modeled directly on mxfp4_wmma_gemm.hip: weights are decoded to bf16 as they
// are staged into LDS and the main loop is a plain bf16 WMMA GEMM (W4A16).
// lut16_dequant produces the exact same bf16 [N, K] matrix for large-M
// hipBLASLt prefill and XDNA2 NPU slice extraction.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

#ifndef STRIX_LUT16_FRAG_V2
#define STRIX_LUT16_FRAG_V2 1
#endif
#ifndef STRIX_LUT16_WAVES_ATTR
#define STRIX_LUT16_WAVES_ATTR 1
#endif
#ifndef STRIX_LUT16_SWIZZLE
#define STRIX_LUT16_SWIZZLE 1
#endif
#ifndef STRIX_LUT16_SWIZZLE_G
#define STRIX_LUT16_SWIZZLE_G 8
#endif
static_assert(!STRIX_LUT16_SWIZZLE || STRIX_LUT16_SWIZZLE_G > 0,
              "the swizzle panel needs at least one M block");

namespace strix {
namespace {

constexpr int kBlock = 32;  // elements per bf16 scale
constexpr int kPad = 8;     // LDS row pitch BK + kPad
constexpr int kBK = 128;

// Decode 8 sign-magnitude LUT16 nibbles into 4 unscaled bf16x2 words, then
// multiply by float scale sf and pack back to bf16x2.
__device__ __forceinline__ uint32_t scale_bf16x2(uint32_t u, float sf) {
  const float f0 = __uint_as_float((u & 0xffffu) << 16) * sf;
  const float f1 = __uint_as_float(u & 0xffff0000u) * sf;
  return pack_bf16x2(f0, f1);
}

__device__ __forceinline__ void decode_lut16x8_scaled(
    uint32_t word, float sf, uint32_t& w0, uint32_t& w1, uint32_t& w2,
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
  w0 = scale_bf16x2(__builtin_amdgcn_perm(o13, e02, 0x05040100u), sf);
  w1 = scale_bf16x2(__builtin_amdgcn_perm(o13, e02, 0x07060302u), sf);
  w2 = scale_bf16x2(__builtin_amdgcn_perm(o57, e46, 0x05040100u), sf);
  w3 = scale_bf16x2(__builtin_amdgcn_perm(o57, e46, 0x07060302u), sf);
}

#if STRIX_LUT16_FRAG_V2
__device__ __forceinline__ bf16x16 load_frag_v2(const uint16_t* base, int64_t ld,
                                                int lane) {
  typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
  const uint4* p = reinterpret_cast<const uint4*>(base + (lane % 16) * ld);
  const uint4 lo = p[0], hi = p[1];
  const u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  return __builtin_bit_cast(bf16x16, v);
}
#endif

__device__ __forceinline__ bf16x16 lut16_load_frag(const uint16_t* base,
                                                   int64_t ld, int lane) {
#if STRIX_LUT16_FRAG_V2
  return load_frag_v2(base, ld, lane);
#else
  return load_frag_bf16(base, ld, lane);
#endif
}

template <int BM, int BN, int WAVES_M, int WAVES_N, int BK>
constexpr int lut16_wmma_waves() {
  constexpr int kLds = ((((BM + BN) * (BK + kPad) * 2) + 511) / 512) * 512;
  constexpr int kBlocks = 131072 / kLds;
  constexpr int kTotalWaves = WAVES_M * WAVES_N;
  constexpr int kWaves = kBlocks * kTotalWaves / 4;
  constexpr int kCap = kTotalWaves > 8 ? 8 : 12;
  return kWaves < 1 ? 1 : kWaves > kCap ? kCap : kWaves;
}

#if STRIX_LUT16_WAVES_ATTR
#define LUT16_WAVES_ATTR(...) __attribute__((amdgpu_waves_per_eu(__VA_ARGS__)))
#else
#define LUT16_WAVES_ATTR(...)
#endif

template <int BM, int BN, int WAVES_M, int WAVES_N, int BK, bool STAGGER>
__global__ __launch_bounds__(WAVES_M* WAVES_N* kWave)
    LUT16_WAVES_ATTR(lut16_wmma_waves<BM, BN, WAVES_M, WAVES_N, BK>())
void lut16_gemm_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ bias, int M, int N, int K, int64_t lda,
    int64_t ldw, int64_t lds_n, int64_t ldb, int64_t ldc) {
  constexpr int kPitch = BK + kPad;
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kChunksA = BM * BK / 8;       // 16-byte bf16 chunks of A
  constexpr int kChunksB = BN * BK / kBlock;  // 16-byte LUT16 chunks (32 k)
  constexpr int kLoadsA = kChunksA / kThreads, kLoadsB = kChunksB / kThreads;
  static_assert(kChunksA % kThreads == 0 && kChunksB % kThreads == 0);

  __shared__ __attribute__((aligned(16))) uint16_t s_a[BM * kPitch];
  __shared__ __attribute__((aligned(16))) uint16_t s_b[BN * kPitch];

  int bx = blockIdx.x, by = blockIdx.y;
  if (STRIX_LUT16_SWIZZLE && gridDim.y > 1) {
    const int G = STRIX_LUT16_SWIZZLE_G;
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
  uint32_t rs[kLoadsB];  // raw bf16 scale bits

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
      uint4 v = {};
      uint32_t s = 0;
      if (n0 + r < N) {
        v = *reinterpret_cast<const uint4*>(
            w + int64_t(n0 + r) * ldw + (k0 + k32) / 2);
        s = scales[int64_t(n0 + r) * lds_n + (k0 + k32) / kBlock];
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
      const uint32_t word[4] = {rb[i].x, rb[i].y, rb[i].z, rb[i].w};
      uint32_t o[16];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        decode_lut16x8_scaled(word[h], sf,
                              o[4 * h], o[4 * h + 1], o[4 * h + 2], o[4 * h + 3]);
      }
      uint32_t* dst = reinterpret_cast<uint32_t*>(s_b + r * kPitch + k32);
      *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<uint4*>(dst + 4) = make_uint4(o[4], o[5], o[6], o[7]);
      *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o[8], o[9], o[10], o[11]);
      *reinterpret_cast<uint4*>(dst + 12) =
          make_uint4(o[12], o[13], o[14], o[15]);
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
        fb[j] = lut16_load_frag(s_b + (wn * TN + j * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
      for (int i = 0; i < FM; ++i) {
        const bf16x16 fa = lut16_load_frag(s_a + (wm * TM + i * 16) * kPitch + kk, kPitch, lane);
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

__global__ __launch_bounds__(256) void lut16_dequant_kernel(
    uint16_t* __restrict__ out, const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ scales, int N, int K, int64_t ldw, int64_t lds_n) {
  const int64_t ch = int64_t(blockIdx.x) * 256 + threadIdx.x;
  const int per_row = K / kBlock;
  if (ch >= int64_t(N) * per_row) return;
  const int r = int(ch / per_row), b = int(ch % per_row);
  const uint4 v = *reinterpret_cast<const uint4*>(w + int64_t(r) * ldw + int64_t(b) * 16);
  const float sf = __uint_as_float(uint32_t(scales[int64_t(r) * lds_n + b]) << 16);
  const uint32_t word[4] = {v.x, v.y, v.z, v.w};
  uint32_t o[16];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    decode_lut16x8_scaled(word[h], sf,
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
static void lut16_launch(const at::Tensor& x, const at::Tensor& w,
                         const at::Tensor& scales,
                         const std::optional<at::Tensor>& bias,
                         at::Tensor& c, int64_t ldb) {
  const int m = (int)x.size(0), n = (int)w.size(0), k = (int)x.size(1);
  lut16_gemm_kernel<BM, BN, WAVES_M, WAVES_N, BK, STAGGER>
      <<<dim3((unsigned)((n + BN - 1) / BN), (unsigned)((m + BM - 1) / BM)),
         WAVES_M * WAVES_N * kWave, 0, at::hip::getCurrentHIPStream()>>>(
          reinterpret_cast<uint16_t*>(c.data_ptr()),
          reinterpret_cast<const uint16_t*>(x.data_ptr()),
          reinterpret_cast<const uint8_t*>(w.data_ptr()),
          reinterpret_cast<const uint16_t*>(scales.data_ptr()),
          bias ? reinterpret_cast<const uint16_t*>(bias->data_ptr()) : nullptr,
          m, n, k, x.stride(0), w.stride(0), scales.stride(0), ldb, c.stride(0));
}

static int64_t lut16_ldb(const std::optional<at::Tensor>& bias, int64_t m,
                         int64_t n) {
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

torch::Tensor lut16_wmma_gemm(const torch::Tensor& w, const torch::Tensor& x,
                              const torch::Tensor& scales,
                              const std::optional<torch::Tensor>& bias) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 &&
                  x.stride(0) % 8 == 0,
              "x must be bf16 [M, K] with 16-byte aligned rows");
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 2 && w.stride(1) == 1 &&
                  w.stride(0) % 16 == 0,
              "w must be uint8 [N, K/2] with 16-byte aligned rows");
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(w.size(1) * 2 == k, "K mismatch: w is [N, ", w.size(1),
              "] bytes, x is [M, ", k, "]");
  TORCH_CHECK(k % kBK == 0, "K must be a multiple of ", kBK, " (got ", k, ")");
  TORCH_CHECK(scales.scalar_type() == at::kBFloat16 && scales.dim() == 2 &&
                  scales.size(0) == n && scales.size(1) == k / kBlock &&
                  scales.stride(1) == 1,
              "scale must be bfloat16 [N, K/32] = [", n, ", ", k / kBlock, "]");
  const int64_t ldb = lut16_ldb(bias, m, n);
  auto c = torch::empty({m, n}, x.options());
  if (m == 0 || n == 0) return c;

#define STRIX_L16(BM, BN, WM, WN) \
  lut16_launch<BM, BN, WM, WN, 64, true>(x, w, scales, bias, c, ldb)
#define STRIX_L16K(BM, BN, WM, WN, BK) \
  lut16_launch<BM, BN, WM, WN, BK, true>(x, w, scales, bias, c, ldb)
  if (m <= 16) {
    if (n >= 8192) STRIX_L16K(16, 64, 1, 4, 128);
    else STRIX_L16K(16, 32, 1, 2, 128);
  }
  else if (m <= 32) STRIX_L16(32, 64, 1, 4);
  else if (m <= 64) STRIX_L16(64, 64, 1, 4);
  else STRIX_L16(128, 128, 2, 4);
#undef STRIX_L16
#undef STRIX_L16K
  return c;
}

torch::Tensor lut16_dequant(const torch::Tensor& w, const torch::Tensor& scales) {
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 2 && w.stride(1) == 1 &&
                  w.stride(0) % 16 == 0,
              "w must be uint8 [N, K/2] with 16-byte aligned rows");
  const int64_t n = w.size(0), k = w.size(1) * 2;
  TORCH_CHECK(k % kBlock == 0, "K must be a multiple of ", kBlock);
  TORCH_CHECK(scales.scalar_type() == at::kBFloat16 && scales.dim() == 2 &&
                  scales.size(0) == n && scales.size(1) == k / kBlock &&
                  scales.stride(1) == 1,
              "scale must be bfloat16 [N, K/32]");
  auto out = torch::empty({n, k}, w.options().dtype(at::kBFloat16));
  const int64_t chunks = n * (k / kBlock);
  if (chunks == 0) return out;
  lut16_dequant_kernel<<<dim3(unsigned((chunks + 255) / 256)), 256, 0,
                         at::hip::getCurrentHIPStream()>>>(
      reinterpret_cast<uint16_t*>(out.data_ptr()), w.data_ptr<uint8_t>(),
      reinterpret_cast<const uint16_t*>(scales.data_ptr()), int(n), int(k),
      w.stride(0), scales.stride(0));
  return out;
}

}  // namespace strix
