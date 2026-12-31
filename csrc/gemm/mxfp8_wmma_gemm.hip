// SPDX-License-Identifier: GPL-3.0-only
// MXFP8 W8A16 GEMM: C[M, N] = A[M, K] (bf16) x W[N, K]^T, W OCP MXFP8
// (float8_e4m3fn bytes, one e8m0 scale byte per 32 elements) as
// block-quantized checkpoints store it: weight e4m3 [N, K], weight_scale
// uint8 [N, K/32] where byte s scales its 32 values by 2^(s - 127).
//
// Clone of mxfp4_wmma_gemm.hip (the fp8 twin): the weights are decoded to
// bf16 as they are staged into LDS and the main loop is a plain bf16 WMMA
// GEMM, so this is W8A16 - bf16 activations, no per-forward dequantized
// weight copy (the e4m3 bytes are read in place), and no CPU syncs, so the
// op is CUDA-graph capture safe. gfx1151 has no fp8 WMMA.
//
// Decode per byte: the e4m3 byte as an fp16 holds value / 2^8 (shifts and
// masks, as fp8_wmma_gemm.hip), widened to fp32 and scaled by the block's
// e8m0 scale before the bf16 round. e4m3 -> bf16 is exact and the e8m0 scale
// is a power of two, so the staged weights are the checkpoint's values bit
// for bit; the only rounding in the whole GEMM is the bf16 activations.
// e4m3 NaN bytes (0x7f / 0xff) decode to finite values, the same convention
// as fp8_wmma_gemm; an e8m0 byte of 255 is the format's NaN and scales its
// whole block to NaN, and bytes above 246 (a weight beyond 2^127) saturate
// instead of wrapping into the fp32 sign bit.
//
// Prefill (M > 8, the NemoChonk-Nano dense shapes) works the same way with
// less around the WMMAs: the decode is fp8x4_half_bits' one v_perm and three
// ALU ops per byte pair, each 16x16 K-loop fragment is one bit cast of its two
// 16-byte LDS loads (STRIX_MX8_FRAG_V2, default 1), the kernel asks for the
// waves per SIMD its LDS allows (amdgpu_waves_per_eu, STRIX_MX8_WAVES_ATTR,
// default 1), and the CTA grid is swizzled in panels of eight M blocks
// (STRIX_MX8_SWIZZLE, default 1) so the blocks running together take one
// column of W tiles into L2/MALL for all eight to reuse. STRIX_MX8_NT (default
// 0: cached, the M blocks do reuse the tiles) reads the weight with the
// streaming hint instead.
#include <ATen/hip/HIPContext.h>
#include <hip/hip_fp16.h>
#include <torch/all.h>

#include "../strix_common.h"

// The K loop's fragment load: 1 the bit cast of the two 16-byte LDS loads
// (load_frag_v2), 0 the element-wise load_frag_bf16. Same 16 values.
#ifndef STRIX_MX8_FRAG_V2
#define STRIX_MX8_FRAG_V2 1
#endif
// The waves-per-SIMD request on the kernel (mx8_wmma_waves): 0 leaves the
// attribute out, for an A/B of what the hint itself is worth.
#ifndef STRIX_MX8_WAVES_ATTR
#define STRIX_MX8_WAVES_ATTR 1
#endif
// The M-panel CTA swizzle and its panel height in M blocks: 0 dispatches the
// grid as launched (N fastest), G = 0 is not a valid panel.
#ifndef STRIX_MX8_SWIZZLE
#define STRIX_MX8_SWIZZLE 1
#endif
#ifndef STRIX_MX8_SWIZZLE_G
#define STRIX_MX8_SWIZZLE_G 8
#endif
// Weight reads with the streaming hint: 1 __builtin_nontemporal_load, 0 plain
// (cached) loads. The same bytes either way.
#ifndef STRIX_MX8_NT
#define STRIX_MX8_NT 0
#endif

static_assert(!STRIX_MX8_SWIZZLE || STRIX_MX8_SWIZZLE_G > 0,
              "the swizzle panel needs at least one M block");

namespace strix {
namespace {

constexpr int kBlock = 32;  // elements per e8m0 scale byte
constexpr int kPad = 8;     // LDS row pitch BK + kPad
// K granularity the op requires: the tiles stage 64 or 128 K per step and
// every MXFP8 dense shape (NemoChonk-Nano: 3072, 12288) is a multiple of it.
constexpr int kBK = 128;

// The fp32 power of two that turns the e4m3 -> fp16 decode (value / 2^8) back
// into the checkpoint's scaled value: 2^(s - 119) = 2^(s - 127) * 2^8. s == 255
// is the e8m0 NaN; s >= 247 has no fp32 exponent field (the scaled weights
// overflow bf16 anyway), clamped so the multiplier saturates to inf instead
// of wrapping into the sign bit.
__device__ __forceinline__ float e8m0_mul(int s) {
  if (s == 255) return __uint_as_float(0x7fc00000u);
  return __uint_as_float((uint32_t(s > 246 ? 246 : s) + 8u) << 23);
}

// Four e4m3 bytes (bits 0-7, 8-15, 16-23, 24-31 of q) -> the fp16 pairs
// (k0, k1) and (k2, k3) holding value / 2^8: one v_perm puts each byte in its
// own 16-bit lane, then (b + (b & 0x80)) << 7 moves the sign from bit 7 to bit
// 15 and the exponent / mantissa to bits 7-14. The same bits as the two
// ((q & 0x7F) << 7 | (q & 0x80) << 8 | ...) masks of fp8_wmma_gemm, in 3 ALU
// ops per pair instead of ~6.
__device__ __forceinline__ void fp8x4_half_bits(uint32_t q, uint32_t& lo,
                                                uint32_t& hi) {
  const uint32_t x0 = __builtin_amdgcn_perm(0u, q, 0x0c010c00u);  // b0, b1
  const uint32_t x1 = __builtin_amdgcn_perm(0u, q, 0x0c030c02u);  // b2, b3
  lo = (x0 + (x0 & 0x00800080u)) << 7;
  hi = (x1 + (x1 & 0x00800080u)) << 7;
}

// Four e4m3 bytes -> two bf16 pairs (k even in the low half), times the
// block's e8m0 scale. The decode is exact (a 3-bit mantissa times a power of
// two) and so is the scale, so nothing is rounded here: s == 0 keeps the
// spec's 2^-127 and s == 255 its NaN through the same fp32 multiply.
__device__ __forceinline__ void e4m3x4_scaled(uint32_t q, float s, uint32_t& o0,
                                              uint32_t& o1) {
  uint32_t lo, hi;
  fp8x4_half_bits(q, lo, hi);
  const half2 a = *reinterpret_cast<const half2*>(&lo);
  const half2 b = *reinterpret_cast<const half2*>(&hi);
  o0 = pack_bf16x2(__half2float(a.x) * s, __half2float(a.y) * s);
  o1 = pack_bf16x2(__half2float(b.x) * s, __half2float(b.y) * s);
}

#if STRIX_MX8_FRAG_V2
// load_frag_bf16 as one bit cast of the two 16-byte LDS loads
// (moe_gemm_w8a16.hip's V2 load): the element-wise build re-packs the 16
// values before every WMMA.
__device__ __forceinline__ bf16x16 load_frag_v2(const uint16_t* base, int64_t ld,
                                                int lane) {
  typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
  const uint4* p = reinterpret_cast<const uint4*>(base + (lane % 16) * ld);
  const uint4 lo = p[0], hi = p[1];
  const u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  return __builtin_bit_cast(bf16x16, v);
}
#endif

// The fragment load the K loop runs: the bit-cast one by default, the
// element-wise one under STRIX_MX8_FRAG_V2=0.
__device__ __forceinline__ bf16x16 mx8_load_frag(const uint16_t* base,
                                                 int64_t ld, int lane) {
#if STRIX_MX8_FRAG_V2
  return load_frag_v2(base, ld, lane);
#else
  return load_frag_bf16(base, ld, lane);
#endif
}

// One 16-byte weight chunk, read with the streaming hint when asked for
// (the hint takes a plain integer vector, not HIP's uint4).
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

template <bool NT>
__device__ __forceinline__ uint4 load_w16(const uint8_t* p) {
  if constexpr (NT) {
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
  } else {
    return *reinterpret_cast<const uint4*>(p);
  }
}

// Waves per SIMD the tile asks the compiler for (amdgpu_waves_per_eu), the
// formula of moe_v2.h's moe_v2_waves: what its LDS allows on one WGP (128 KiB,
// 4 SIMDs), at most 12. LDS is allocated in 512-byte granules, so the tile is
// measured rounded up to one - asking for more than it allows would only make
// the kernel spill, and without the request the scheduler trades occupancy for
// ILP.
template <int BM, int BN, int WAVES_M, int WAVES_N, int BK>
constexpr int mx8_wmma_waves() {
  constexpr int kLds = ((((BM + BN) * (BK + kPad) * 2) + 511) / 512) * 512;
  constexpr int kBlocks = 131072 / kLds;
  constexpr int kWaves = kBlocks * (WAVES_M * WAVES_N * kWave / 32) / 4;
  return kWaves < 1 ? 1 : kWaves > 12 ? 12 : kWaves;
}

// The occupancy request above, as a macro so a build can drop it
// (variadic: the tile's template arguments hold commas).
#if STRIX_MX8_WAVES_ATTR
#define MX8_WAVES_ATTR(...) __attribute__((amdgpu_waves_per_eu(__VA_ARGS__)))
#else
#define MX8_WAVES_ATTR(...)
#endif

// BK is the K staged per main-loop step. 64 follows fp8_wmma_gemm.hip (one
// fp8 byte per element is twice the LDS of the fp4 twin, whose BK is 128).
template <int BM, int BN, int WAVES_M, int WAVES_N, int BK, bool STAGGER, bool NT>
__global__ __launch_bounds__(WAVES_M* WAVES_N* kWave)
    MX8_WAVES_ATTR(mx8_wmma_waves<BM, BN, WAVES_M, WAVES_N, BK>())
void mxfp8_gemm_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
    const uint16_t* __restrict__ bias, int M, int N, int K, int64_t lda,
    int64_t ldw, int64_t lds_n, int64_t ldb, int64_t ldc) {
  constexpr int kPitch = BK + kPad;
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kChunksA = BM * BK / 8;   // 16-byte bf16 chunks of A
  constexpr int kChunksB = BN * BK / 16;   // 16-byte e4m3 chunks (16 k)
  constexpr int kLoadsA = kChunksA / kThreads, kLoadsB = kChunksB / kThreads;
  static_assert(kChunksA % kThreads == 0 && kChunksB % kThreads == 0);

  __shared__ __attribute__((aligned(16))) uint16_t s_a[BM * kPitch];
  __shared__ __attribute__((aligned(16))) uint16_t s_b[BN * kPitch];

  // The CTA grid, remapped in M panels of G blocks when the launch has more
  // than one M block (a prefill): panel py0 holds M blocks py0 ..+ph, and its
  // ph * gridDim.x blocks run N columns in the order (by, bx) = (lin % ph,
  // lin / ph), so the ~ph blocks in flight take the same W tiles at once and
  // read them into L2/MALL once, where plain N-fastest order would have them
  // span the whole of N and none of the reads hit. (lin % ph, lin / ph) is a
  // bijection of [0, ph * gridDim.x) onto [0, ph) x [0, gridDim.x), so every
  // (M block, N block) pair is still run exactly once.
  int bx = blockIdx.x, by = blockIdx.y;
  if (STRIX_MX8_SWIZZLE && gridDim.y > 1) {
    const int G = STRIX_MX8_SWIZZLE_G;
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
  int rs[kLoadsB];  // raw e8m0 bytes of the staged weight chunks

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
      const int ch = tid + i * kThreads, r = ch / (BK / 16);
      const int k16 = (ch % (BK / 16)) * 16;
      uint4 v = {};
      int s = 0;
      if (n0 + r < N) {
        v = load_w16<NT>(w + int64_t(n0 + r) * ldw + k0 + k16);
        // Two 16-k chunks share one e8m0 byte; k16 is a multiple of 16, so
        // (k0 + k16) / 32 is the block both halves of the chunk land in.
        s = scales[int64_t(n0 + r) * lds_n + (k0 + k16) / kBlock];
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
      const int ch = tid + i * kThreads, r = ch / (BK / 16);
      const int k16 = (ch % (BK / 16)) * 16;
      const float s = e8m0_mul(rs[i]);
      uint32_t o[8];
      e4m3x4_scaled(rb[i].x, s, o[0], o[1]);
      e4m3x4_scaled(rb[i].y, s, o[2], o[3]);
      e4m3x4_scaled(rb[i].z, s, o[4], o[5]);
      e4m3x4_scaled(rb[i].w, s, o[6], o[7]);
      // 16 values = 2 uint4 stores; the row pitch keeps them 16-byte aligned.
      uint32_t* dst = reinterpret_cast<uint32_t*>(s_b + r * kPitch + k16);
      *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<uint4*>(dst + 4) = make_uint4(o[4], o[5], o[6], o[7]);
    }
  };

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};

  // STAGGER starts every CTA at a different K chunk and wraps around: the sum
  // over K does not care about the order, and rows ldw bytes apart that is a
  // power of two (K = 3072 -> 3072 B, K = 12288 -> 12 KiB) otherwise camp on
  // the same DRAM channel for the whole loop (mxfp4_wmma_gemm.hip). It keys
  // off the swizzled block ids, so the CTAs sharing a panel do not share a
  // chunk either.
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
        fb[j] = mx8_load_frag(s_b + (wn * TN + j * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
      for (int i = 0; i < FM; ++i) {
        const bf16x16 fa = mx8_load_frag(s_a + (wm * TM + i * 16) * kPitch + kk, kPitch, lane);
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

  // acc[i][j][e] = C[m wm*TM + i*16 + acc_row(e)][n wn*TN + j*16 + col]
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

// Whole-matrix decode to bf16 [N, K]: one thread per 16-byte chunk (16
// values, half an e8m0 block), the same exact decode as the GEMM staging. For
// shapes the fused tile does not take (K % 128 != 0, pitched rows) the
// dispatcher decodes the weight once and hands it to at::linear.
__global__ __launch_bounds__(256) void mxfp8_dequant_kernel(
    uint16_t* __restrict__ out, const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales, int N, int K, int64_t ldw, int64_t lds_n) {
  const int64_t ch = int64_t(blockIdx.x) * 256 + threadIdx.x;
  const int per_row = K / 16;
  if (ch >= int64_t(N) * per_row) return;
  const int r = int(ch / per_row), c = int(ch % per_row);
  const uint4 v = *reinterpret_cast<const uint4*>(w + int64_t(r) * ldw + int64_t(c) * 16);
  const float s = e8m0_mul(scales[int64_t(r) * lds_n + c / 2]);
  uint32_t o[8];
  e4m3x4_scaled(v.x, s, o[0], o[1]);
  e4m3x4_scaled(v.y, s, o[2], o[3]);
  e4m3x4_scaled(v.z, s, o[4], o[5]);
  e4m3x4_scaled(v.w, s, o[6], o[7]);
  uint32_t* dst = reinterpret_cast<uint32_t*>(out + int64_t(r) * K + int64_t(c) * 16);
  *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
  *reinterpret_cast<uint4*>(dst + 4) = make_uint4(o[4], o[5], o[6], o[7]);
}

}  // namespace

// Launch one tile config; the host entry point picks it from M (tile-by-batch
// rule) unless the bench entry point pins one.
template <int BM, int BN, int WAVES_M, int WAVES_N, int BK,
          bool NT = (STRIX_MX8_NT != 0)>
static void mxfp8_launch(const at::Tensor& x, const at::Tensor& w,
                         const at::Tensor& scales,
                         const std::optional<at::Tensor>& bias,
                         at::Tensor& c, int64_t ldb) {
  const int m = (int)x.size(0), n = (int)w.size(0), k = (int)x.size(1);
  mxfp8_gemm_kernel<BM, BN, WAVES_M, WAVES_N, BK, true, NT>
      <<<dim3((unsigned)((n + BN - 1) / BN), (unsigned)((m + BM - 1) / BM)),
         WAVES_M * WAVES_N * kWave, 0, at::hip::getCurrentHIPStream()>>>(
          reinterpret_cast<uint16_t*>(c.data_ptr()),
          reinterpret_cast<const uint16_t*>(x.data_ptr()),
          reinterpret_cast<const uint8_t*>(w.data_ptr()),
          reinterpret_cast<const uint8_t*>(scales.data_ptr()),
          bias ? reinterpret_cast<const uint16_t*>(bias->data_ptr()) : nullptr,
          m, n, k, x.stride(0), w.stride(0), scales.stride(0), ldb, c.stride(0));
}

// Bias row stride: 0 for a [N] bias, the row stride for [M, N].
static int64_t mxfp8_ldb(const std::optional<at::Tensor>& bias, int64_t m,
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

// x: [M, K] bf16 (contiguous rows); w: float8_e4m3fn [N, K] (rows may be
// padded, 16-byte aligned); scales: uint8 [N, K/32] e8m0. bias: bf16 [N] or
// [M, N] or none. Returns [M, N] bf16.
static torch::Tensor mxfp8_gemm_impl(const torch::Tensor& x,
                                     const torch::Tensor& w,
                                     const torch::Tensor& scales,
                                     const std::optional<torch::Tensor>& bias,
                                     int64_t cfg) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 &&
                  x.stride(0) % 8 == 0,
              "x must be bf16 [M, K] with 16-byte aligned rows");
  TORCH_CHECK(w.scalar_type() == at::kFloat8_e4m3fn && w.dim() == 2 && w.stride(1) == 1 &&
                  w.stride(0) % 16 == 0,
              "w must be float8_e4m3fn [N, K] with 16-byte aligned rows");
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(w.size(1) == k, "K mismatch: w is [N, ", w.size(1), "], x is [M, ", k, "]");
  TORCH_CHECK(k % kBK == 0, "K must be a multiple of ", kBK, " (got ", k, ")");
  TORCH_CHECK(scales.scalar_type() == at::kByte && scales.dim() == 2 &&
                  scales.size(0) == n && scales.size(1) == k / kBlock &&
                  scales.stride(1) == 1,
              "scale must be uint8 [N, K/32] = [", n, ", ", k / kBlock, "]");
  const int64_t ldb = mxfp8_ldb(bias, m, n);
  if (k == 0) return torch::zeros({m, n}, x.options());  // sum over no K
  auto c = torch::empty({m, n}, x.options());
  if (m == 0 || n == 0) return c;

#define STRIX_MX8(BM, BN, WM, WN, BK) \
  mxfp8_launch<BM, BN, WM, WN, BK, (STRIX_MX8_NT != 0)>(x, w, scales, bias, c, ldb)
#define STRIX_MX8_STREAM(BM, BN, WM, WN, BK) \
  mxfp8_launch<BM, BN, WM, WN, BK, true>(x, w, scales, bias, c, ldb)
  switch (cfg) {
    case 0: STRIX_MX8(16, 32, 1, 2, 128); return c;
    case 1: STRIX_MX8(16, 64, 1, 4, 128); return c;
    case 2: STRIX_MX8(32, 64, 1, 4, 128); return c;
    case 3: STRIX_MX8(32, 128, 2, 4, 128); return c;
    case 4: STRIX_MX8(64, 64, 1, 4, 128); return c;
    case 5: STRIX_MX8(64, 128, 2, 4, 128); return c;
    case 6: STRIX_MX8(128, 128, 2, 4, 64); return c;
    case 7: STRIX_MX8(128, 128, 4, 2, 64); return c;
    case 8: STRIX_MX8(128, 256, 4, 4, 64); return c;
    case 9: STRIX_MX8(16, 128, 1, 4, 128); return c;
    case 10: STRIX_MX8(64, 256, 2, 4, 64); return c;
    case 11: STRIX_MX8(128, 256, 2, 4, 64); return c;
    default: break;
  }
  // Tile by batch, as in fp8_wmma_gemm: the smallest tile that still covers M
  // in ONE m-block, because a second m-block re-reads the whole weight matrix.
  // For M <= 16 on W8 NemoChonk shapes, 16x64 (4 warps/CTA) beats 16x32 on
  // N >= 4096 (+4-7%), while 16x32 keeps 2x more blocks to fill 40 CUs on N < 4096.
  // Single-M-block decode/verify uses non-temporal loads (NT=true) so dense
  // weights do not evict MALL/L2 (hot MoE experts, GDN states, KV cache),
  // while M > 16 keeps cached loads for multi-M-block reuse.
  if (m <= 16) {
    if (n >= 4096) STRIX_MX8_STREAM(16, 64, 1, 4, 128);
    else STRIX_MX8_STREAM(16, 32, 1, 2, 128);
  }
  else if (m <= 32) STRIX_MX8(32, 128, 2, 4, 128);
  else if (m <= 64) STRIX_MX8(64, 128, 2, 4, 128);
  else if (m <= 128) STRIX_MX8(128, 128, 2, 4, 64);
  // Prefill: several m-blocks, so the weight re-read dominates and the tile is
  // picked per shape. N >= 4096 takes 128x128 with four wave rows (the M-panel
  // swizzle then has enough N blocks per panel to keep every wave busy); a
  // narrower N takes 128x256 with two wave rows, which covers the same M in
  // half as many blocks.
  else if (n >= 4096) STRIX_MX8(128, 128, 4, 2, 64);
  else STRIX_MX8(128, 256, 4, 4, 64);
#undef STRIX_MX8
#undef STRIX_MX8_STREAM
  return c;
}

torch::Tensor mxfp8_wmma_gemm(const torch::Tensor& x, const torch::Tensor& w,
                              const torch::Tensor& scales,
                              const std::optional<torch::Tensor>& bias) {
  return mxfp8_gemm_impl(x, w, scales, bias, -1);
}

// Test/bench-only: the same GEMM on an explicit tile config (cfg) instead of
// the default tile-by-batch choice (tested in tests/test_mxfp8_gemm.py).
torch::Tensor mxfp8_wmma_gemm_cfg(const torch::Tensor& x, const torch::Tensor& w,
                                  const torch::Tensor& scales,
                                  const std::optional<torch::Tensor>& bias,
                                  int64_t cfg) {
  return mxfp8_gemm_impl(x, w, scales, bias, cfg);
}

// w: float8_e4m3fn [N, K] (rows may be padded); scales: uint8 [N, K/32] e8m0.
// Returns the bf16 [N, K] matrix the GEMM computes against, the exact decode
// of every block (s == 255 keeps its NaN, s == 0 scales by 2^-127).
torch::Tensor mxfp8_dequant(const torch::Tensor& w, const torch::Tensor& scales) {
  TORCH_CHECK(w.scalar_type() == at::kFloat8_e4m3fn && w.dim() == 2 && w.stride(1) == 1 &&
                  w.stride(0) % 16 == 0,
              "w must be float8_e4m3fn [N, K] with 16-byte aligned rows");
  const int64_t n = w.size(0), k = w.size(1);
  TORCH_CHECK(k % kBlock == 0, "K must be a multiple of ", kBlock);
  TORCH_CHECK(scales.scalar_type() == at::kByte && scales.dim() == 2 &&
                  scales.size(0) == n && scales.size(1) == k / kBlock &&
                  scales.stride(1) == 1,
              "scale must be uint8 [N, K/32]");
  auto out = torch::empty({n, k}, w.options().dtype(at::kBFloat16));
  const int64_t chunks = n * (k / 16);
  if (chunks == 0) return out;
  mxfp8_dequant_kernel<<<dim3(unsigned((chunks + 255) / 256)), 256, 0,
                         at::hip::getCurrentHIPStream()>>>(
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      reinterpret_cast<const uint8_t*>(w.data_ptr()),
      scales.data_ptr<uint8_t>(), int(n), int(k), w.stride(0), scales.stride(0));
  return out;
}

}  // namespace strix
