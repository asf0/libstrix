// SPDX-License-Identifier: GPL-3.0-only
// fractional_q4 W4A16 skinny GEMM for 1-16 activation rows on gfx1151:
// C[M, N] = A[M, K] x W[N, K]^T with Meta Muse-Glimmer-1.5 packed int4 weights
// (uint8 [N, K/2], low nibble = even k, high nibble = odd k, group_size = 256)
// and packed (fp16 scale, fp16 offset) int32 [N, K/256] (low 16 bits = scale,
// high 16 bits = fractional offset). Exact dequant: w = (q + offset) * scale.
//
// Modelled on w4a16_skinny_gemm.hip (8 waves, 32 k per lane per pass,
// 1024 k per pass, piece-major LDS activation staging, double-buffered
// nontemporal weight stream, reduce-scatter epilogue). BF16 weights decode in
// 3 VALU ops to exact BF16 (128 + q), and each lane computes its 32-element
// activation sum once per row m to apply the exact (offset - 128) shift.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <algorithm>
#include <climits>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kLaneK = 32;              // k per lane per pass (16 weight bytes)
constexpr int kPassK = kWave * kLaneK;  // 1024 k per wave pass
constexpr int kPieces = kPassK / 8;     // 16-byte activation pieces per pass
constexpr int kWaves = 8;
constexpr int kThreads = kWaves * kWave;
constexpr int kMaxRows = 16;
constexpr int kGroupK = 256;

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t w, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf2, a),
                                         __builtin_bit_cast(bf2, w), c, false);
}

__device__ __forceinline__ float fp16_to_f32(uint16_t v) {
  return static_cast<float>(__builtin_bit_cast(_Float16, v));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float(uint32_t(v) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}

// 16 packed bytes (32 elements, low nibble = even k, high nibble = odd k) ->
// 16 BF16 pairs holding exact (128 + q_even, 128 + q_odd).
__device__ __forceinline__ void unpack32_bf16(const u32x4 q,
                                              uint32_t (&o)[16]) {
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t t = w[j] >> (8 * b);
      o[4 * j + b] = ((t & 0x0Fu) | ((t & 0xF0u) << 12)) | 0x43004300u;
    }
  }
}

template <int C, int S>
__device__ __forceinline__ void rs_stage(float* v, int lane, int& base,
                                         bool& writer) {
  if constexpr (C >= 2) {
    constexpr int H = C / 2;
    const bool up = lane & S;
#pragma unroll
    for (int i = 0; i < H; ++i) {
      const float keep = up ? v[i + H] : v[i];
      const float send = up ? v[i] : v[i + H];
      v[i] = keep + xor_shuffle_f32(send, S);
    }
    if (up) base += H;
  } else {
    v[0] += xor_shuffle_f32(v[0], S);
    if (lane & S) writer = false;
  }
}

constexpr int rs_after(int c) { return c >= 2 ? c / 2 : 1; }
constexpr int pow2_ceil(int v) {
  return v <= 1 ? 1 : 2 * pow2_ceil((v + 1) / 2);
}

template <int V>
__device__ __forceinline__ void reduce_scatter(float (&v)[V], int lane,
                                               int& base, bool& writer) {
  static_assert((V & (V - 1)) == 0, "reduce_scatter takes a power of two");
  constexpr int C0 = V, C1 = rs_after(C0), C2 = rs_after(C1), C3 = rs_after(C2),
                C4 = rs_after(C3);
  rs_stage<C0, 16>(v, lane, base, writer);
  rs_stage<C1, 8>(v, lane, base, writer);
  rs_stage<C2, 4>(v, lane, base, writer);
  rs_stage<C3, 2>(v, lane, base, writer);
  rs_stage<C4, 1>(v, lane, base, writer);
}

template <int M, int YT>
__global__ __launch_bounds__(kThreads) void fq4_skinny_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint32_t* __restrict__ so_row,
    const uint16_t* __restrict__ bias, int N, int K, int span, int64_t lda,
    int64_t ldw, int64_t ldso, int64_t ldc) {
  extern __shared__ u32x4 s_act[];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int n0 = (blockIdx.x * kWaves + wave) * YT;
  const int ppr = span / 8;

  const uint8_t* wrow[YT];
  const uint32_t* sorow[YT];
#pragma unroll
  for (int y = 0; y < YT; ++y) {
    const int n = min(n0 + y, N - 1);
    wrow[y] = w + int64_t(n) * ldw;
    sorow[y] = so_row + int64_t(n) * ldso;
  }

  constexpr int V = pow2_ceil(M * YT);
  float acc[V];
#pragma unroll
  for (int i = 0; i < V; ++i) acc[i] = 0.f;

  auto load = [&](u32x4 (&dst)[YT], uint32_t (&dso)[YT], int kp) {
    const int k = min(kp + lane * kLaneK, K - kLaneK);
    const int gidx = k >> 8;
#pragma unroll
    for (int y = 0; y < YT; ++y) {
      dst[y] = __builtin_nontemporal_load(
          reinterpret_cast<const u32x4*>(wrow[y] + (k >> 1)));
      dso[y] = sorow[y][gidx];
    }
  };

  auto fill = [&](int kb) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      for (int r = threadIdx.x; r < ppr; r += kThreads) {
        const int pass = r / kPieces, s = r % kPieces;
        const int k =
            kb + pass * kPassK + (s % kWave) * kLaneK + (s / kWave) * 8;
        u32x4 v = {0u, 0u, 0u, 0u};
        if (k < K)
          v = *reinterpret_cast<const u32x4*>(a + int64_t(m) * lda + k);
        s_act[m * ppr + r] = v;
      }
    }
  };

  auto compute = [&](const u32x4 (&src)[YT], const uint32_t (&sso)[YT], int kp,
                     int kb) {
    float sc[YT], off_shift[YT];
#pragma unroll
    for (int y = 0; y < YT; ++y) {
      sc[y] = fp16_to_f32(static_cast<uint16_t>(sso[y] & 0xFFFFu));
      off_shift[y] =
          fp16_to_f32(static_cast<uint16_t>(sso[y] >> 16)) - 128.f;
    }
    uint32_t wv[YT][16];
#pragma unroll
    for (int y = 0; y < YT; ++y) unpack32_bf16(src[y], wv[y]);
    const u32x4* ap = s_act + ((kp - kb) / kPassK) * kPieces + lane;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      uint32_t av[16];
      float sum_a = 0.f;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const u32x4 t = ap[m * ppr + p * kWave];
        av[4 * p] = t.x;
        av[4 * p + 1] = t.y;
        av[4 * p + 2] = t.z;
        av[4 * p + 3] = t.w;
      }
#pragma unroll
      for (int d = 0; d < 16; ++d)
        sum_a += bf16_lo(av[d]) + bf16_hi(av[d]);
#pragma unroll
      for (int y = 0; y < YT; ++y) {
        float s = fmaf(off_shift[y], sum_a, 0.f);
#pragma unroll
        for (int d = 0; d < 16; ++d) s = dot2_bf16(av[d], wv[y][d], s);
        acc[m * YT + y] = fmaf(sc[y], s, acc[m * YT + y]);
      }
    }
  };

  const int npass = (K + kPassK - 1) / kPassK;
  int kb = 0, next_fill = 0;
  auto refill = [&](int kp) {
    if (kp == next_fill) {
      barrier();
      kb = kp;
      next_fill = kp + span;
      fill(kb);
      barrier();
    }
  };

  u32x4 cur[YT], nxt[YT];
  uint32_t cso[YT], nso[YT];
  load(cur, cso, 0);
  for (int p = 0; p < npass; ++p) {
    const int kp = p * kPassK;
    refill(kp);
    __builtin_amdgcn_sched_barrier(0);
    load(nxt, nso, kp + kPassK);
    __builtin_amdgcn_sched_barrier(0);
    compute(cur, cso, kp, kb);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int y = 0; y < YT; ++y) cur[y] = nxt[y], cso[y] = nso[y];
  }

  int base = 0;
  bool writer = true;
  reduce_scatter<V>(acc, lane, base, writer);
  if (!writer) return;
  constexpr int R = V / kWave > 0 ? V / kWave : 1;
#pragma unroll
  for (int j = 0; j < R; ++j) {
    const int idx = base + j, m = idx / YT, n = n0 + idx % YT;
    if (idx < M * YT && n < N) {
      float v = acc[j];
      if (bias) v += bf16_to_f32(bias[n]);
      c[int64_t(m) * ldc + n] = f32_to_bf16(v);
    }
  }
}

template <int YT>
void launch_rows(int m, dim3 grid, size_t lds, hipStream_t st, uint16_t* c,
                 const uint16_t* a, const uint8_t* w, const uint32_t* so,
                 const uint16_t* b, int N, int K, int span, int64_t lda,
                 int64_t ldw, int64_t ldso, int64_t ldc) {
#define STRIX_FQ4S(MM)                                                       \
  case MM:                                                                   \
    fq4_skinny_kernel<MM, YT><<<grid, kThreads, lds, st>>>(                  \
        c, a, w, so, b, N, K, span, lda, ldw, ldso, ldc);                    \
    return;
  switch (m) {
    STRIX_FQ4S(1) STRIX_FQ4S(2) STRIX_FQ4S(3) STRIX_FQ4S(4)
    STRIX_FQ4S(5) STRIX_FQ4S(6) STRIX_FQ4S(7) STRIX_FQ4S(8)
    STRIX_FQ4S(9) STRIX_FQ4S(10) STRIX_FQ4S(11) STRIX_FQ4S(12)
    STRIX_FQ4S(13) STRIX_FQ4S(14) STRIX_FQ4S(15) STRIX_FQ4S(16)
    default:
      TORCH_CHECK(false, "fq4_w4a16_skinny_gemm: M must be 1..16");
  }
#undef STRIX_FQ4S
}

}  // namespace

torch::Tensor fq4_w4a16_skinny_gemm(const torch::Tensor& x,
                                    const torch::Tensor& w_packed,
                                    const torch::Tensor& so_row,
                                    const std::optional<torch::Tensor>& bias,
                                    int64_t cfg) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16,
              "fq4_w4a16_skinny_gemm: x must be bf16");
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "fq4_w4a16_skinny_gemm: x must be [M, K] 16-byte aligned");
  TORCH_CHECK(w_packed.scalar_type() == at::kByte && w_packed.dim() == 2 &&
                  w_packed.stride(1) == 1 && w_packed.stride(0) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w_packed.data_ptr()) % 16 == 0,
              "fq4_w4a16_skinny_gemm: w_packed must be uint8 [N, K/2] 16B aligned");
  const int64_t m = x.size(0), k = x.size(1), n = w_packed.size(0);
  TORCH_CHECK(m >= 1 && m <= kMaxRows,
              "fq4_w4a16_skinny_gemm takes 1..", kMaxRows, " rows, got ", m);
  TORCH_CHECK(w_packed.size(1) * 2 == k && k % kGroupK == 0,
              "fq4_w4a16_skinny_gemm: K mismatch or K % 256 != 0");
  TORCH_CHECK(so_row.scalar_type() == at::kInt && so_row.dim() == 2 &&
                  so_row.size(0) == n && so_row.size(1) == k / kGroupK &&
                  so_row.stride(1) == 1,
              "fq4_w4a16_skinny_gemm: so_row must be int32 [N, K/256]");
  if (bias)
    TORCH_CHECK(bias->scalar_type() == at::kBFloat16 && bias->numel() == n &&
                    bias->is_contiguous(),
                "fq4_w4a16_skinny_gemm: bias must be bf16 [N]");
  TORCH_CHECK(n <= INT_MAX && k <= INT_MAX, "N, K overflow int");

  auto c = torch::empty({m, n}, x.options());
  if (n == 0) return c;
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();

  const int wgps = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  bool one_row = (n + kWaves * 4 - 1) / (kWaves * 4) < 2 * wgps;
  int64_t cap = 32 * 1024;
  if (cfg >= 0) {
    one_row = (cfg & 1) != 0;
    cap = (cfg & 2) ? 64 * 1024 : 32 * 1024;
  }
  const int yt = one_row ? 1 : 4;
  const int64_t max_passes = std::max<int64_t>(1, cap / (m * kPassK * 2));
  const int64_t passes = (k + kPassK - 1) / kPassK;
  const int64_t chunks = (passes + max_passes - 1) / max_passes;
  const int span = int((passes + chunks - 1) / chunks) * kPassK;
  const size_t lds = size_t(m) * span * 2;
  const dim3 grid(unsigned((n + kWaves * yt - 1) / (kWaves * yt)));

  auto* cp = reinterpret_cast<uint16_t*>(c.data_ptr());
  const auto* ap = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint8_t*>(w_packed.data_ptr());
  const auto* sop = reinterpret_cast<const uint32_t*>(so_row.data_ptr());
  const auto* bp =
      bias ? reinterpret_cast<const uint16_t*>(bias->data_ptr()) : nullptr;
  if (yt == 1)
    launch_rows<1>(int(m), grid, lds, stream, cp, ap, wp, sop, bp, int(n),
                   int(k), span, x.stride(0), w_packed.stride(0),
                   so_row.stride(0), c.stride(0));
  else
    launch_rows<4>(int(m), grid, lds, stream, cp, ap, wp, sop, bp, int(n),
                   int(k), span, x.stride(0), w_packed.stride(0),
                   so_row.stride(0), c.stride(0));
  return c;
}

namespace {

// Coalesced dequant of fractional_q4 (uint8 [N, K/2] + int32 so_row [N, K/256])
// to BF16 [N, K] for large prefill GEMMs via hipBLASLt (~45.5 TF on gfx1151).
// 1 thread handles 16 packed bytes (32 elements -> 4 x u32x4 BF16 stores).
__global__ __launch_bounds__(256) void fq4_dequant_kernel(
    const uint8_t* __restrict__ w_packed, const uint32_t* __restrict__ so_row,
    uint16_t* __restrict__ out, int N, int K, int64_t ldw, int64_t ldso) {
  const int64_t tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int chunks_per_row = K >> 5;  // K / 32
  const int64_t total = int64_t(N) * chunks_per_row;
  if (tid >= total) return;
  const int n = int(tid / chunks_per_row);
  const int c = int(tid - int64_t(n) * chunks_per_row);
  const int k = c << 5;
  const uint32_t so = so_row[int64_t(n) * ldso + (k >> 8)];
  const float sc = fp16_to_f32(static_cast<uint16_t>(so & 0xFFFFu));
  const float off = fp16_to_f32(static_cast<uint16_t>(so >> 16));
  const float bias = off * sc;

  const u32x4 pk = __builtin_nontemporal_load(
      reinterpret_cast<const u32x4*>(w_packed + int64_t(n) * ldw + (k >> 1)));
  const uint32_t wd[4] = {pk.x, pk.y, pk.z, pk.w};
  uint16_t* dst = out + int64_t(n) * K + k;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    u32x4 ov;
    uint32_t pair[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t t = wd[j] >> (8 * b);
      const float v0 = fmaf(sc, float(t & 0x0Fu), bias);
      const float v1 = fmaf(sc, float((t >> 4) & 0x0Fu), bias);
      pair[b] = (round_bf16_hi(v0) >> 16) | (round_bf16_hi(v1) & 0xFFFF0000u);
    }
    ov.x = pair[0];
    ov.y = pair[1];
    ov.z = pair[2];
    ov.w = pair[3];
    *reinterpret_cast<u32x4*>(dst + j * 8) = ov;
  }
}

}  // namespace

torch::Tensor fq4_dequant(const torch::Tensor& w_packed,
                          const torch::Tensor& so_row) {
  TORCH_CHECK(w_packed.scalar_type() == at::kByte && w_packed.dim() == 2 &&
                  w_packed.stride(1) == 1 && w_packed.stride(0) % 16 == 0,
              "fq4_dequant: w_packed must be uint8 [N, K/2] 16B aligned");
  const int64_t n = w_packed.size(0);
  const int64_t k = w_packed.size(1) * 2;
  TORCH_CHECK(k % kGroupK == 0, "fq4_dequant: K % 256 != 0");
  TORCH_CHECK(so_row.scalar_type() == at::kInt && so_row.dim() == 2 &&
                  so_row.size(0) == n && so_row.size(1) == k / kGroupK &&
                  so_row.stride(1) == 1,
              "fq4_dequant: so_row must be int32 [N, K/256]");
  auto out = torch::empty({n, k}, w_packed.options().dtype(at::kBFloat16));
  if (n == 0 || k == 0) return out;
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(w_packed));
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  const int64_t total = n * (k >> 5);
  const int blocks = int((total + 255) / 256);
  fq4_dequant_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w_packed.data_ptr()),
      reinterpret_cast<const uint32_t*>(so_row.data_ptr()),
      reinterpret_cast<uint16_t*>(out.data_ptr()), int(n), int(k),
      w_packed.stride(0), so_row.stride(0));
  return out;
}

}  // namespace strix
