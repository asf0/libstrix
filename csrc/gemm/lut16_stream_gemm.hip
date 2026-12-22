// SPDX-License-Identifier: GPL-3.0-only
// LUT16-G32 W4A16 WMMA stream GEMM for 1-64 activation rows on gfx1151:
// C[M, N] = A[M, K] (bf16) x W[N, K]^T with packed sign-magnitude 4-bit
// Lloyd-Max Gaussian nibbles (uint8 [N, K/2], low nibble = even k, high nibble
// = odd k) and bf16 group scales [N, K/32] (group_size = 32, K % 256 == 0).
//
// Modelled on w4a16_stream_gemm.hip without any offset/row-sum reduction
// (LUT16 codebook is symmetric around zero): each wave owns 16 output columns
// for all of K, streams 256-k weight stages (128 B = 8 x 16B uint4) straight
// to registers via nontemporal loads, decodes 16 nibbles via v_perm_b32 into
// bf16 WMMA fragments, and applies one fp32 group scale per 32-element group.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <algorithm>
#include <climits>
#include <type_traits>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kWaves = 8;
constexpr int kThreads = kWaves * kWave;
constexpr int kStageK = 256;  // 8 groups of 32 = 128 weight bytes / row
constexpr int kGroup = 32;
constexpr int kMaxRows = 64;
constexpr int kStaggerStages = 7;
constexpr int kMaxSplit = 4;

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

template <int FM>
struct StreamTile {
  static constexpr int FMS = FM == 3 ? 4 : FM;
  static constexpr int CPS = FMS == 4 ? 2 : 1;
  static constexpr int KC = kStageK / CPS;
  static constexpr int KTC = KC / 16;
  static constexpr int ROWS = 16 * FMS;
  static constexpr int TPR = kThreads / ROWS;
  static constexpr int PPT = KC / (8 * TPR);
  static constexpr int LSEG = PPT * 8;
  static constexpr int A_BYTES = KTC * FMS * 512;
  static_assert(TPR * ROWS == kThreads && PPT >= 1 && LSEG <= 32);
};

template <int FMS>
__device__ __forceinline__ int a_slot(int lo, int kt) {
  const int s = FMS == 4 ? (kt << 1) : kt;
  return ((lo ^ s) & 15) << 4;
}

__device__ __forceinline__ float bf16_to_f32(uint32_t v) {
  return __uint_as_float(v << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}

// Decode 8 sign-magnitude LUT16 nibbles (4 bytes, low nibble = even k) into 4
// unscaled bf16x2 words matching w4_lut16.h / lut16_gemv.hip.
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

__device__ __forceinline__ bf16x16 decode_lut16_tile16(uint32_t w0,
                                                       uint32_t w1) {
  uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
  decode_lut16x8(w0, a0, a1, a2, a3);
  decode_lut16x8(w1, b0, b1, b2, b3);
  const u32x8 o = {a0, a1, a2, a3, b0, b1, b2, b3};
  return __builtin_bit_cast(bf16x16, o);
}

template <int FM, bool DUP>
__global__ __launch_bounds__(kThreads) void lut16_stream_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ bias, int M, int N, int K, int stagger,
    int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc, float* __restrict__ ws,
    int* __restrict__ counters) {
  using T = StreamTile<FM>;
  constexpr int FMS = T::FMS, CPS = T::CPS, KC = T::KC, KTC = T::KTC;
  constexpr int TPR = T::TPR, PPT = T::PPT, LSEG = T::LSEG;
  constexpr int GPC = KC / kGroup;       // 8 (FM<=2) or 4 (FM>=3)
  constexpr int GPS = kStageK / kGroup;  // 8
  constexpr int TPG = kGroup / 16;       // 2
  constexpr int SW = GPS / 2;            // 4 (one uint4 scale load)
  constexpr int NW = DUP ? 8 : 4;
  static_assert(KC % kGroup == 0 && SW == 4);

  __shared__ __attribute__((aligned(16))) uint8_t s_a[2][T::A_BYTES];

  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int lo = lane & 15, hi = lane >> 4;
  const int n0 = (blockIdx.x * kWaves + wave) * 16;
  const int nrow = min(n0 + lo, N - 1);
  const uint8_t* wrow = w + int64_t(nrow) * ldw + (DUP ? 0 : hi * 16);
  const uint16_t* srow = scales + int64_t(nrow) * lds_n;

  const int frow = threadIdx.x / TPR, fseg = threadIdx.x % TPR;
  const bool frow_ok = frow < M;
  const uint16_t* arow = a + int64_t(frow_ok ? frow : 0) * lda + fseg * LSEG;
  const int ff = frow / 16, flo = frow % 16;

  const int nsplit = gridDim.y, split = blockIdx.y;
  const int nst_all = K / kStageK;
  const int sb = int(int64_t(split) * nst_all / nsplit);
  const int se = int(int64_t(split + 1) * nst_all / nsplit);
  const int nst = se - sb;
  int si = sb + (stagger ? int((int64_t(blockIdx.x) * kStaggerStages) % nst) : 0);

  u32x4 ra[PPT];
  auto load_a = [&](int kc) {
#pragma unroll
    for (int p = 0; p < PPT; ++p)
      ra[p] = *reinterpret_cast<const u32x4*>(arow + kc + 8 * p);
  };
  auto store_a = [&](int buf) {
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
      const int kk = fseg * LSEG + 8 * p, kt = kk >> 4, half = (kk >> 3) & 1;
      const int off = ((kt * FMS + ff) * 2 + half) * 256 + a_slot<FMS>(flo, kt);
      *reinterpret_cast<u32x4*>(&s_a[buf][off]) = ra[p];
    }
  };

  auto load_w = [&](u32x4 (&dw)[NW], uint32_t (&ds)[SW], int k0) {
    const uint8_t* p = wrow + (k0 >> 1);
#pragma unroll
    for (int j = 0; j < NW; ++j)
      dw[j] = __builtin_nontemporal_load(
          reinterpret_cast<const u32x4*>(p + (DUP ? 16 : 32) * j));
    const u32x4 sv = *reinterpret_cast<const u32x4*>(srow + k0 / kGroup);
    ds[0] = sv.x, ds[1] = sv.y, ds[2] = sv.z, ds[3] = sv.w;
  };

  f32x8 accf[FM];
#pragma unroll
  for (int f = 0; f < FM; ++f) accf[f] = f32x8{};

  auto compute = [&](auto cc_t, const u32x4 (&wc)[NW], const uint32_t (&sc)[SW],
                     int buf) {
    constexpr int cc = decltype(cc_t)::value;
    const uint8_t* sa = s_a[buf];
    u32x4 pq[4][2];
#pragma unroll
    for (int jc = 0; jc < GPC; ++jc) {
      f32x8 accg[FM];
#pragma unroll
      for (int f = 0; f < FM; ++f) accg[f] = f32x8{};
#pragma unroll
      for (int tt = 0; tt < TPG; ++tt) {
        const int ktc = jc * TPG + tt, kts = cc * KTC + ktc;
        const int j = kts >> 2, r = kts & 3;
        if (!DUP && r == 0) {
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            const uint32_t x = wc[j][d];
            const uint32_t y =
                static_cast<uint32_t>(xor_shuffle_b32(static_cast<int>(x), 16));
            pq[j][0][d] = hi ? y : x;
            pq[j][1][d] = hi ? x : y;
          }
        }
        const u32x4& src = DUP ? wc[kts >> 1] : pq[j][r >> 1];
        const bf16x16 fb =
            decode_lut16_tile16(src[2 * (r & 1)], src[2 * (r & 1) + 1]);
        const int slot = a_slot<FMS>(lo, ktc);
#pragma unroll
        for (int f = 0; f < FM; ++f) {
          const int off = (ktc * FMS + f) * 512 + slot;
          const u32x4 a0 = *reinterpret_cast<const u32x4*>(sa + off);
          const u32x4 a1 = *reinterpret_cast<const u32x4*>(sa + off + 256);
          const u32x8 av = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
          accg[f] = wmma_bf16(__builtin_bit_cast(bf16x16, av), fb, accg[f]);
        }
      }
      const int gs = cc * GPC + jc;
      const uint32_t sw = sc[gs >> 1];
      const float gscale = bf16_to_f32((gs & 1) ? (sw >> 16) : (sw & 0xffffu));
#pragma unroll
      for (int f = 0; f < FM; ++f)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          accf[f][e] = fmaf(gscale, accg[f][e], accf[f][e]);
    }
  };

  u32x4 w0[NW], w1[NW];
  uint32_t s0[SW], s1[SW];
  load_a(si * kStageK);
  load_w(w0, s0, si * kStageK);
  store_a(0);
  barrier();
  int buf = 0;
  auto stage = [&](const u32x4 (&wc)[NW], const uint32_t (&sc)[SW],
                   u32x4 (&wn)[NW], uint32_t (&sn_)[SW], bool last) {
    const int sn = si + 1 == se ? sb : si + 1;
    auto chunk = [&](auto cc_t) {
      constexpr int cc = decltype(cc_t)::value;
      load_a(cc + 1 < CPS ? si * kStageK + (cc + 1) * KC : sn * kStageK);
      __builtin_amdgcn_sched_barrier(0);
      if constexpr (cc == 0) load_w(wn, sn_, (last ? si : sn) * kStageK);
      __builtin_amdgcn_sched_barrier(0);
      compute(cc_t, wc, sc, buf);
      __builtin_amdgcn_sched_barrier(0);
      store_a(buf ^ 1);
      barrier();
      buf ^= 1;
    };
    chunk(std::integral_constant<int, 0>{});
    if constexpr (CPS == 2) chunk(std::integral_constant<int, 1>{});
    si = sn;
  };
  int st = 0;
  for (; st + 2 <= nst; st += 2) {
    stage(w0, s0, w1, s1, false);
    stage(w1, s1, w0, s0, st + 2 == nst);
  }
  if (st < nst) stage(w0, s0, w1, s1, true);

  const int n = n0 + lo;
  const bool ncol = n < N;
  if (nsplit > 1) {
    float* part = ws + int64_t(split) * M * N;
#pragma unroll
    for (int f = 0; f < FM; ++f)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = 16 * f + 2 * e + hi;
        if (m < M && ncol) part[int64_t(m) * N + n] = accf[f][e];
      }
    __shared__ int s_last;
    __threadfence();
    strix::barrier();
    if (threadIdx.x == 0)
      s_last = __hip_atomic_fetch_add(counters + blockIdx.x, 1,
                                      __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_AGENT) == nsplit - 1;
    strix::barrier();
    if (!s_last) return;
    __threadfence();
#pragma unroll
    for (int f = 0; f < FM; ++f)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = 16 * f + 2 * e + hi;
        if (m < M && ncol) {
          float v = 0.f;
          for (int j = 0; j < nsplit; ++j) {
            const float pj =
                j == split ? accf[f][e] : ws[(int64_t(j) * M + m) * N + n];
            v = j == 0 ? pj : v + pj;
          }
          accf[f][e] = v;
        }
      }
  }
  if (!ncol) return;
  const float b = bias ? bf16_to_f32(bias[n]) : 0.f;
#pragma unroll
  for (int f = 0; f < FM; ++f)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = 16 * f + 2 * e + hi;
      if (m < M) c[int64_t(m) * ldc + n] = f32_to_bf16(accf[f][e] + b);
    }
}

void launch_lut16_fm(int fm, bool dup, dim3 grid, hipStream_t st, uint16_t* c,
                     const uint16_t* a, const uint8_t* w, const uint16_t* s,
                     const uint16_t* b, int M, int N, int K, int stagger,
                     int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc,
                     float* ws, int* cnt) {
#define STRIX_L16ST(F, D)                                                      \
  lut16_stream_kernel<F, D><<<grid, kThreads, 0, st>>>(                        \
      c, a, w, s, b, M, N, K, stagger, lda, ldw, lds_n, ldc, ws, cnt)
  switch (fm) {
    case 1: STRIX_L16ST(1, false); return;
    case 2: STRIX_L16ST(2, false); return;
    case 3:
      if (dup) STRIX_L16ST(3, true);
      else STRIX_L16ST(3, false);
      return;
    default: STRIX_L16ST(4, false); return;
  }
#undef STRIX_L16ST
}

int pick_split(int64_t blocks, int nst, int wgps) {
  int best = 1;
  int64_t best_num = 0, best_den = 1;
  for (int sp = 1; sp <= kMaxSplit; ++sp) {
    if (sp > 1 && nst < 4 * sp) break;
    const int64_t work = blocks * sp;
    const int64_t den = (work + wgps - 1) / wgps * wgps;
    if (10 * work >= 9 * den) return sp;
    if (work * best_den >= best_num * den)
      best = sp, best_num = work, best_den = den;
  }
  return best;
}

}  // namespace

torch::Tensor lut16_stream_gemm(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& scales,
                                const std::optional<torch::Tensor>& bias,
                                int64_t cfg) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16,
              "lut16_stream_gemm: x must be bf16");
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "lut16_stream_gemm: x must be [M, K] 16B aligned");
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 2 && w.stride(1) == 1 &&
                  w.stride(0) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "lut16_stream_gemm: w must be uint8 [N, K/2] 16B aligned");
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(m >= 1 && m <= kMaxRows,
              "lut16_stream_gemm takes 1..", kMaxRows, " rows, got ", m);
  TORCH_CHECK(w.size(1) * 2 == k && k % kStageK == 0,
              "lut16_stream_gemm: K mismatch or K % 256 != 0");
  TORCH_CHECK(scales.scalar_type() == at::kBFloat16 && scales.dim() == 2 &&
                  scales.size(0) == n && scales.size(1) == k / kGroup &&
                  scales.stride(1) == 1 && scales.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(scales.data_ptr()) % 16 == 0,
              "lut16_stream_gemm: scales must be bf16 [N, K/32] 16B aligned");
  if (bias)
    TORCH_CHECK(bias->scalar_type() == at::kBFloat16 && bias->numel() == n &&
                    bias->is_contiguous(),
                "lut16_stream_gemm: bias must be bf16 [N]");
  TORCH_CHECK(n <= INT_MAX && k <= INT_MAX, "N, K overflow int");

  auto c = torch::empty({m, n}, x.options());
  if (n == 0) return c;
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  const int fm = int((m + 15) / 16);
  const int stagger = (cfg >= 0 && (cfg & 1)) ? 0 : 1;
  const bool dup = !(cfg >= 0 && (cfg & 16));
  const int64_t blocks = (n + kWaves * 16 - 1) / (kWaves * 16);
  const int nst = int(k / kStageK);
  const int forced = cfg >= 0 ? int((cfg >> 1) & 7) : 0;
  const int wgps = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int nsplit = forced ? std::min({forced, kMaxSplit, nst})
                            : pick_split(blocks, nst, wgps);
  const dim3 grid{unsigned(blocks), unsigned(nsplit), 1u};
  torch::Tensor ws, cnt;
  if (nsplit > 1) {
    ws = torch::empty({nsplit, m, n}, x.options().dtype(at::kFloat));
    cnt = torch::zeros({blocks}, x.options().dtype(at::kInt));
  }
  float* wsp = nsplit > 1 ? ws.data_ptr<float>() : nullptr;
  int* cntp = nsplit > 1 ? cnt.data_ptr<int>() : nullptr;

  auto* cp = reinterpret_cast<uint16_t*>(c.data_ptr());
  const auto* ap = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const auto* sp = reinterpret_cast<const uint16_t*>(scales.data_ptr());
  const auto* bp =
      bias ? reinterpret_cast<const uint16_t*>(bias->data_ptr()) : nullptr;
  launch_lut16_fm(fm, dup, grid, stream, cp, ap, wp, sp, bp, int(m), int(n),
                  int(k), stagger, x.stride(0), w.stride(0), scales.stride(0),
                  c.stride(0), wsp, cntp);
  return c;
}

}  // namespace strix
