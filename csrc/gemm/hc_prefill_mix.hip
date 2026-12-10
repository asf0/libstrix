// SPDX-License-Identifier: GPL-3.0-only
// Qwen4-35B-A3B / Qwen3.8-Flash-Next hyper-connection combine_and_mix for
// prefill (4 streams of C columns, low rank L = 256 or 320), three kernels in
// place of five:
//
// 1. hc_cn_down: combine + per-stream RMSNorm + the down GEMM, split by
//    stream. Block (s, BM rows) walks the stream's C columns in 256-column
//    steps: each wave instruction covers 512 contiguous bytes of one row (a
//    GEMM-style 32-128 byte slice of every row per step measured 5-10x slower
//    than the bytes alone: 2.0 ms at 2k rows for the loads and stores only).
//    It computes
//      out[m, s*C + k] = bf16(res[m, s*C + k] + bo[m, k] * 2 sigmoid(inj[m, s] / 4))
//    writes it, keeps sum(out^2) per row, and puts
//      a[m, k] = bf16(out + out * nw[s*C + k])      (the Gemma affine, no 1/rms)
//    in LDS. The L low-rank columns of the down GEMM run on WMMA (wave w owns
//    16-column tiles w, w+kWaves, .. over all BM rows; B fragments straight from
//    L2); the 4 injection columns are dot products on the VALU in the same
//    pass. 1/rms is a per-row, per-stream factor, so it scales the stream's
//    partial product afterwards:
//      part[s, m, n] = rrms[m, s] * sum_k a[m, k] w_down[n, s*C + k].
//    A final mixer (use_combine=False: w_down has the L low-rank rows only)
//    has no injection columns (INJ false: part rows of L, down not written).
//    The normed [M, 4C] is never written (vLLM writes it and reads it back
//    twice).
// 2. hc_down_reduce_silu: down = bf16(sum_s part[s]) (stream order 0..3), the
//    injection columns down[:, L:L+4] stored, lowrank = bf16(silu(down / 4)).
// 3. hc_up_gate_mix (hc_up_gate_mix.h) with NORM_X: the normed stream value
//    is rebuilt from out and rrms where the gate mix reads it.
//
// Rounding: out and lowrank as vLLM's chain; the normed value is bf16(out *
// (1 + nw)) in the GEMM (1/rms applied in fp32 after it) where vLLM rounds
// bf16(out * rrms * (1 + nw)), and bf16(out * rrms * (1 + nw)) in the gate mix
// as vLLM.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdlib>

#include "hc_up_gate_mix.h"

namespace strix {
namespace {

constexpr int kHC = 4;
constexpr int kColAlign = 256;            // required column alignment (multiple of BKA)
constexpr int kRowGroup = 4;              // rows whose loads are in flight together

template <int Pairs>
struct VecTraits;
template <>
struct VecTraits<4> {
  using Type = uint4;
  __device__ __forceinline__ static void unpack(uint4 v, uint32_t (&out)[4]) {
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }
  __device__ __forceinline__ static uint4 pack(const uint32_t (&in)[4]) {
    return make_uint4(in[0], in[1], in[2], in[3]);
  }
};
template <>
struct VecTraits<2> {
  using Type = uint2;
  __device__ __forceinline__ static void unpack(uint2 v, uint32_t (&out)[2]) {
    out[0] = v.x;
    out[1] = v.y;
  }
  __device__ __forceinline__ static uint2 pack(const uint32_t (&in)[2]) {
    return make_uint2(in[0], in[1]);
  }
};
template <>
struct VecTraits<1> {
  using Type = uint32_t;
  __device__ __forceinline__ static void unpack(uint32_t v, uint32_t (&out)[1]) {
    out[0] = v;
  }
  __device__ __forceinline__ static uint32_t pack(const uint32_t (&in)[1]) { return in[0]; }
};

template <int EPL>
struct EplType;
template <>
struct EplType<1> {
  using Type = uint16_t;
};
template <>
struct EplType<2> {
  using Type = uint32_t;
};
template <>
struct EplType<4> {
  using Type = uint2;
};

__device__ __forceinline__ float bf16_bits_f(uint32_t h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ float round_bf16_f(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}
__device__ __forceinline__ float readfirst_f32(float x) {
  return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(x)));
}

// BM rows of stream blockIdx.x; BKA columns per step (256 -> uint4 / 8 bf16
// per lane, 128 -> uint2 / 4 bf16 per lane); LT = L / 16 WMMA tiles across
// kWaves waves (LT=16 -> kWaves=8, LT=20 -> kWaves=10: two tiles per wave in
// both cases). PF: prefetch the first row group of the next step before this
// step's WMMA phase. INJ: w_down rows L..L+3 are the injection columns (part
// rows of L + 4), else none (rows of L).
template <int BM, int BKA, int LT, int kWaves, bool PF, bool INJ>
__global__ __launch_bounds__(kWaves * kWave) void hc_cn_down_kernel(
    float* __restrict__ part, float* __restrict__ rrms_out, uint16_t* __restrict__ out,
    const uint16_t* __restrict__ res, const uint16_t* __restrict__ bo,
    const uint16_t* __restrict__ inj, const uint16_t* __restrict__ nw,
    const uint16_t* __restrict__ wd, int64_t rows, int cols, int64_t ldo, int64_t ldr,
    int64_t ldb, int64_t ldi, int64_t ldw, float eps, int stagger, unsigned y_off) {
  constexpr int kPitchA = BKA + 8;                   // LDS row pitch, bf16 (zero bank conflicts)
  constexpr int kEPL = BKA / kWave;                  // bf16 elements per lane (8 or 4)
  constexpr int kPairs = kEPL / 2;                   // bf16x2 words per lane (4 or 2)
  using VecT = typename VecTraits<kPairs>::Type;
  constexpr int kRB = BM / 16;                       // row blocks
  constexpr int kRW = (BM + kWaves - 1) / kWaves;    // max rows per wave in elementwise pass
  constexpr int kTW = (LT + kWaves - 1) / kWaves;    // tiles per wave, at most
  constexpr int kRG = kRW < kRowGroup ? kRW : kRowGroup;
  constexpr int L = LT * 16;
  constexpr int kInj = INJ ? kHC : 0;
  constexpr int P = L + kInj;                        // part row width
  static_assert(BM % 16 == 0 && LT >= kWaves && (BKA == 128 || BKA == 256), "tiling");
  __shared__ __attribute__((aligned(16))) uint16_t s_a[BM * kPitchA];
  __shared__ float s_rr[BM];

  const int s = blockIdx.x;
  const int64_t m0 = int64_t(blockIdx.y) * BM;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int64_t kbase = int64_t(s) * cols;

  // Per-row state in LDS, each row owned by one wave (row % kWaves): the
  // gate 2 sigmoid(inj / 4), sum(out^2) and the 4 injection dot products.
  __shared__ float s_g[BM], s_st[BM][kHC + 1];
  for (int r = wave; r < BM; r += kWaves) {
    if (lane == 0) {
      const int64_t m = m0 + r;
      float gi = 0.f;
      if (m < rows) {
        const float v = bf16_bits_f(inj[m * ldi + s]);
        gi = 2.f / (1.f + expf(-v * (1.f / kHC)));
      }
      s_g[r] = gi;
#pragma unroll
      for (int q = 0; q <= kHC; ++q) s_st[r][q] = 0.f;
    }
  }
  __builtin_amdgcn_wave_barrier();

  f32x8 acc[kRB][kTW];
#pragma unroll
  for (int r = 0; r < kRB; ++r)
#pragma unroll
    for (int t = 0; t < kTW; ++t) acc[r][t] = f32x8{};

  // B fragment rows of this lane: tile wave + t*kWaves, row lane % 16. A
  // wave's last tile may not exist (LT % kWaves != 0): it points at tile 0 and
  // is neither loaded nor multiplied (wave-uniform branches).
  constexpr bool kEven = LT % kWaves == 0;
  [[maybe_unused]] const int ntw = kEven ? kTW : (LT - wave + kWaves - 1) / kWaves;
  const uint16_t* wrow[kTW];
#pragma unroll
  for (int t = 0; t < kTW; ++t) {
    const int tile = (kEven || t < ntw) ? wave + t * kWaves : 0;
    wrow[t] = wd + int64_t(tile * 16 + lane % 16) * ldw + kbase;
  }

  // Row-block clusters of `stagger` blocks share the same starting BKA-column
  // step so concurrent blocks reuse w_down in L2, while distinct clusters
  // spread across memory channel offsets (stagger == 0: no stagger). A step
  // covers aligned columns k0..k0+BKA-1 within [0, cols), wrapping k0 once per
  // outer iteration instead of dividing by cols inside the inner WMMA loop.
  const int nsteps = cols / BKA;
  const int start = stagger > 0
                        ? int(((blockIdx.y + y_off) / unsigned(stagger)) % unsigned(nsteps)) * BKA
                        : 0;
  [[maybe_unused]] VecT pr[kRG], pb[kRG];
  auto load_group = [&](VecT* ra, VecT* rbb, int kcol, int i0) {
#pragma unroll
    for (int ii = 0; ii < kRG; ++ii) {
      if (i0 + ii >= kRW) break;
      const int r = wave + (i0 + ii) * kWaves;
      const int64_t m = m0 + r;
      VecT a = {}, b = {};
      if (r < BM && m < rows) {
        a = *reinterpret_cast<const VecT*>(res + m * ldr + kbase + kcol);
        b = *reinterpret_cast<const VecT*>(bo + m * ldb + kcol);
      }
      ra[ii] = a;
      rbb[ii] = b;
    }
  };
  if constexpr (PF) load_group(pr, pb, start + lane * kEPL, 0);
  for (int it = 0; it < nsteps; ++it) {
    int k0 = start + it * BKA;
    if (k0 >= cols) k0 -= cols;
    const int kc = k0 + lane * kEPL;
    const VecT rw = *reinterpret_cast<const VecT*>(nw + kbase + kc);
    [[maybe_unused]] uint32_t wiv[kHC][kPairs];
    if constexpr (INJ) {
#pragma unroll
      for (int q = 0; q < kHC; ++q) {
        const VecT wq = *reinterpret_cast<const VecT*>(wd + int64_t(L + q) * ldw + kbase + kc);
        VecTraits<kPairs>::unpack(wq, wiv[q]);
      }
    }
    uint32_t wv[kPairs];
    VecTraits<kPairs>::unpack(rw, wv);
    // Rows in groups of kRG: their loads in flight together, fewer registers
    // than all kRW at once.
#pragma unroll
    for (int i0 = 0; i0 < kRW; i0 += kRG) {
      VecT rr[kRG], rb[kRG];
      if constexpr (PF) {
        if (i0 == 0) {
#pragma unroll
          for (int ii = 0; ii < kRG; ++ii) {
            rr[ii] = pr[ii];
            rb[ii] = pb[ii];
          }
        } else {
          load_group(rr, rb, kc, i0);
        }
      } else {
        load_group(rr, rb, kc, i0);
      }
#pragma unroll
      for (int ii = 0; ii < kRG; ++ii) {
        if (i0 + ii >= kRW) break;
        const int r = wave + (i0 + ii) * kWaves;
        if (r >= BM) continue;
        const int64_t m = m0 + r;
        uint32_t rv[kPairs], bv[kPairs];
        VecTraits<kPairs>::unpack(rr[ii], rv);
        VecTraits<kPairs>::unpack(rb[ii], bv);
        const float gi = s_g[r];
        float ssi = 0.f;
        [[maybe_unused]] float iji[kHC] = {};
        uint32_t ov[kPairs], av[kPairs];
#pragma unroll
        for (int q = 0; q < kPairs; ++q) {
          const float o0 = round_bf16_f(fmaf(bf16_lo(bv[q]), gi, bf16_lo(rv[q])));
          const float o1 = round_bf16_f(fmaf(bf16_hi(bv[q]), gi, bf16_hi(rv[q])));
          ssi = fmaf(o0, o0, ssi);
          ssi = fmaf(o1, o1, ssi);
          ov[q] = __builtin_amdgcn_perm(__float_as_uint(o1), __float_as_uint(o0), 0x07060302u);
          av[q] = pack_bf16x2(fmaf(o0, bf16_lo(wv[q]), o0), fmaf(o1, bf16_hi(wv[q]), o1));
          if constexpr (INJ) {
            const float a0 = bf16_lo(av[q]), a1 = bf16_hi(av[q]);
#pragma unroll
            for (int j = 0; j < kHC; ++j) {
              const uint32_t w2 = wiv[j][q];
              iji[j] = fmaf(a0, bf16_lo(w2), iji[j]);
              iji[j] = fmaf(a1, bf16_hi(w2), iji[j]);
            }
          }
        }
        ssi = group_sum<kWave>(ssi);
        if constexpr (INJ) {
#pragma unroll
          for (int j = 0; j < kHC; ++j) iji[j] = group_sum<kWave>(iji[j]);
        }
        if (lane == 0) {
          s_st[r][0] += ssi;
          if constexpr (INJ) {
#pragma unroll
            for (int j = 0; j < kHC; ++j) s_st[r][1 + j] += iji[j];
          }
        }
        if (m < rows)
          *reinterpret_cast<VecT*>(out + m * ldo + kbase + kc) = VecTraits<kPairs>::pack(ov);
        *reinterpret_cast<VecT*>(s_a + r * kPitchA + lane * kEPL) = VecTraits<kPairs>::pack(av);
      }
    }
    barrier();
    if constexpr (PF) {
      if (it + 1 < nsteps) {
        int k0_next = k0 + BKA;
        if (k0_next >= cols) k0_next -= cols;
        load_group(pr, pb, k0_next + lane * kEPL, 0);
      }
    }

    // WMMA over the step's BKA columns; B fragments of the next 16 columns
    // are loaded before the current ones are used.
    bf16x16 fb[2][kTW];
    auto load_b = [&](int buf, int kk) {
      const int col = k0 + kk;
#pragma unroll
      for (int t = 0; t < kTW; ++t) {
        if constexpr (!kEven) {
          if (t >= ntw) continue;
        }
        fb[buf][t] = hc_ugm::load_frag_row_v2(wrow[t] + col);
      }
    };
    auto mma = [&](int buf, int kk) {
#pragma unroll
      for (int r = 0; r < kRB; ++r) {
        const bf16x16 fa =
            hc_ugm::load_frag_v2(s_a + (r * 16) * kPitchA + kk, kPitchA, lane);
#pragma unroll
        for (int t = 0; t < kTW; ++t) {
          if constexpr (!kEven) {
            if (t >= ntw) continue;
          }
          acc[r][t] = wmma_bf16(fa, fb[buf][t], acc[r][t]);
        }
      }
    };
    load_b(0, 0);
#pragma unroll 1
    for (int kk = 0; kk < BKA; kk += 32) {
      load_b(1, kk + 16);
      mma(0, kk);
      if (kk + 32 < BKA) load_b(0, kk + 32);
      mma(1, kk + 16);
    }
    if (it + 1 < nsteps) barrier();
  }

  // 1/rms and the injection columns per row.
  for (int r = wave; r < BM; r += kWaves) {
    const int64_t m = m0 + r;
    if (lane == 0) {
      const float v = rsqrtf(s_st[r][0] / float(cols) + eps);
      s_rr[r] = v;
      if (m < rows) {
        rrms_out[m * kHC + s] = v;
        if constexpr (INJ)
          *reinterpret_cast<float4*>(part + (int64_t(s) * rows + m) * P + L) = make_float4(
              s_st[r][1] * v, s_st[r][2] * v, s_st[r][3] * v, s_st[r][4] * v);
      }
    }
  }
  barrier();
#pragma unroll
  for (int r = 0; r < kRB; ++r)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int row = r * 16 + acc_row(e, lane);
      const int64_t m = m0 + row;
      if (m < rows) {
        const float f = s_rr[row];
        float* p = part + (int64_t(s) * rows + m) * P + acc_col(lane);
#pragma unroll
        for (int t = 0; t < kTW; ++t) {
          if constexpr (!kEven) {
            if (t >= ntw) continue;
          }
          p[(wave + t * kWaves) * 16] = acc[r][t][e] * f;
        }
      }
    }
}

// v2 combine + norm + down GEMM kernel with 2D wave tiling (WAVES_M x WAVES_N),
// register-resident per-row state (no s_g / s_st LDS arrays, s_rr overlaid on s_a),
// and optional LDS staging of w_down (STAGE_B) at BKA = 32 / 64 / 128.
template <int BM, int BKA, int LT, int WAVES_M, int WAVES_N, bool STAGE_B, bool INJ>
__global__ __launch_bounds__(WAVES_M * WAVES_N * kWave) void hc_cn_down_v2_kernel(
    float* __restrict__ part, float* __restrict__ rrms_out, uint16_t* __restrict__ out,
    const uint16_t* __restrict__ res, const uint16_t* __restrict__ bo,
    const uint16_t* __restrict__ inj, const uint16_t* __restrict__ nw,
    const uint16_t* __restrict__ wd, int64_t rows, int cols, int64_t ldo, int64_t ldr,
    int64_t ldb, int64_t ldi, int64_t ldw, float eps, int stagger, unsigned y_off) {
  constexpr int kWaves = WAVES_M * WAVES_N;
  constexpr int kThreads = kWaves * kWave;
  constexpr int L = LT * 16;
  constexpr int kInj = INJ ? kHC : 0;
  constexpr int P = L + kInj;
  constexpr int TM = BM / WAVES_M;
  constexpr int TN = L / WAVES_N;
  constexpr int FM = TM / 16;
  constexpr int FN = TN / 16;
  constexpr int kPitchA = BKA + 8;
  constexpr int kPitchB = BKA + 8;
  constexpr int kEPL = BKA / kWave;
  constexpr int kPairs = (kEPL >= 2) ? (kEPL / 2) : 1;
  using VecT = typename EplType<kEPL>::Type;
  constexpr int kRW = BM / kWaves;
  constexpr int kRG = kRW < kRowGroup ? kRW : kRowGroup;
  constexpr int kSAElems = BM * kPitchA;
  constexpr int kSBElems = STAGE_B ? (L * kPitchB) : 0;

  static_assert(BM % kWaves == 0 && BM % (WAVES_M * 16) == 0, "M tiling");
  static_assert(L % (WAVES_N * 16) == 0, "N tiling");
  static_assert(BKA == 32 || BKA == 64 || BKA == 128, "BKA");
  static_assert(kPitchA % 8 == 0 && (!STAGE_B || kPitchB % 8 == 0), "LDS pitch");
  static_assert(!STAGE_B || (L * (BKA / 8)) % kThreads == 0, "STAGE_B load tiling");
  static_assert(kSAElems * 2 >= BM * int(sizeof(float)), "s_rr fits in s_a");

  __shared__ __attribute__((aligned(16))) uint16_t s_buf[kSAElems + kSBElems];
  uint16_t* const s_a = s_buf;
  [[maybe_unused]] uint16_t* const s_b = s_buf + kSAElems;

  const int s = blockIdx.x;
  const int64_t m0 = int64_t(blockIdx.y) * BM;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;
  const int64_t kbase = int64_t(s) * cols;

  // Per-row elementwise state held in wave-uniform registers (SGPRs via readfirstlane).
  float gi[kRW];
  float ssi[kRW];
  [[maybe_unused]] float iji[kRW][kHC];
#pragma unroll
  for (int i = 0; i < kRW; ++i) {
    const int r = wave + i * kWaves;
    const int64_t m = m0 + r;
    float g = 0.f;
    if (m < rows) {
      const float v = bf16_bits_f(inj[m * ldi + s]);
      g = 2.f / (1.f + expf(-v * (1.f / kHC)));
    }
    gi[i] = readfirst_f32(g);
    ssi[i] = 0.f;
#pragma unroll
    for (int j = 0; j < kHC; ++j) iji[i][j] = 0.f;
  }

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};

  [[maybe_unused]] const uint16_t* wrow[FN];
  if constexpr (!STAGE_B) {
#pragma unroll
    for (int j = 0; j < FN; ++j) {
      const int col_tile = wn * FN + j;
      wrow[j] = wd + int64_t(col_tile * 16 + (lane & 15)) * ldw + kbase;
    }
  }

  const int nsteps = cols / BKA;
  const int start = stagger > 0
                        ? int(((blockIdx.y + y_off) / unsigned(stagger)) % unsigned(nsteps)) * BKA
                        : 0;

  auto load_group = [&](VecT* ra, VecT* rbb, int kcol, int i0) {
#pragma unroll
    for (int ii = 0; ii < kRG; ++ii) {
      if (i0 + ii >= kRW) break;
      const int r = wave + (i0 + ii) * kWaves;
      const int64_t m = m0 + r;
      VecT a = {}, b = {};
      if (m < rows) {
        a = *reinterpret_cast<const VecT*>(res + m * ldr + kbase + kcol);
        b = *reinterpret_cast<const VecT*>(bo + m * ldb + kcol);
      }
      ra[ii] = a;
      rbb[ii] = b;
    }
  };

  for (int it = 0; it < nsteps; ++it) {
    int k0 = start + it * BKA;
    if (k0 >= cols) k0 -= cols;
    const int kc = k0 + lane * kEPL;
    const VecT rw = *reinterpret_cast<const VecT*>(nw + kbase + kc);
    [[maybe_unused]] VecT wiv_v[kHC] = {};
    if constexpr (INJ) {
#pragma unroll
      for (int q = 0; q < kHC; ++q)
        wiv_v[q] = *reinterpret_cast<const VecT*>(wd + int64_t(L + q) * ldw + kbase + kc);
    }
    if constexpr (STAGE_B) {
      constexpr int kBRowChunks = BKA / 8;
      constexpr int kBLoads = (L * kBRowChunks) / kThreads;
      uint4 rbs[kBLoads];
#pragma unroll
      for (int b = 0; b < kBLoads; ++b) {
        const int ch = tid + b * kThreads;
        const int row_b = ch / kBRowChunks;
        const int col_b = (ch % kBRowChunks) * 8;
        rbs[b] = *reinterpret_cast<const uint4*>(wd + int64_t(row_b) * ldw + kbase + k0 + col_b);
      }
#pragma unroll
      for (int b = 0; b < kBLoads; ++b) {
        const int ch = tid + b * kThreads;
        const int row_b = ch / kBRowChunks;
        const int col_b = (ch % kBRowChunks) * 8;
        *reinterpret_cast<uint4*>(s_b + row_b * kPitchB + col_b) = rbs[b];
      }
    }
    [[maybe_unused]] uint32_t wv[kPairs];
    [[maybe_unused]] uint32_t wiv[kHC][kPairs];
    if constexpr (kEPL >= 2) {
      VecTraits<kPairs>::unpack(rw, wv);
      if constexpr (INJ) {
#pragma unroll
        for (int q = 0; q < kHC; ++q) VecTraits<kPairs>::unpack(wiv_v[q], wiv[q]);
      }
    }

#pragma unroll
    for (int i0 = 0; i0 < kRW; i0 += kRG) {
      VecT rr[kRG], rb[kRG];
      load_group(rr, rb, kc, i0);
#pragma unroll
      for (int ii = 0; ii < kRG; ++ii) {
        if (i0 + ii >= kRW) break;
        const int i = i0 + ii;
        const int r = wave + i * kWaves;
        const int64_t m = m0 + r;
        if constexpr (kEPL == 1) {
          const uint16_t rv = rr[ii];
          const uint16_t bv = rb[ii];
          const float o0 = round_bf16_f(fmaf(bf16_bits_f(bv), gi[i], bf16_bits_f(rv)));
          const float row_ss = o0 * o0;
          const uint16_t ov = static_cast<uint16_t>(__float_as_uint(o0) >> 16);
          const uint16_t av =
              static_cast<uint16_t>(round_bf16_hi(fmaf(o0, bf16_bits_f(rw), o0)) >> 16);
          ssi[i] = readfirst_f32(ssi[i] + group_sum<kWave>(row_ss));
          if constexpr (INJ) {
            const float a0 = bf16_bits_f(av);
#pragma unroll
            for (int j = 0; j < kHC; ++j) {
              const float row_ij = a0 * bf16_bits_f(wiv_v[j]);
              iji[i][j] = readfirst_f32(iji[i][j] + group_sum<kWave>(row_ij));
            }
          }
          if (m < rows) out[m * ldo + kbase + kc] = ov;
          s_a[r * kPitchA + lane] = av;
        } else {
          using PackT = typename VecTraits<kPairs>::Type;
          uint32_t rv[kPairs], bv[kPairs];
          VecTraits<kPairs>::unpack(rr[ii], rv);
          VecTraits<kPairs>::unpack(rb[ii], bv);
          float row_ss = 0.f;
          [[maybe_unused]] float row_ij[kHC] = {};
          uint32_t ov[kPairs], av[kPairs];
#pragma unroll
          for (int q = 0; q < kPairs; ++q) {
            const float o0 = round_bf16_f(fmaf(bf16_lo(bv[q]), gi[i], bf16_lo(rv[q])));
            const float o1 = round_bf16_f(fmaf(bf16_hi(bv[q]), gi[i], bf16_hi(rv[q])));
            row_ss = fmaf(o0, o0, row_ss);
            row_ss = fmaf(o1, o1, row_ss);
            ov[q] = __builtin_amdgcn_perm(__float_as_uint(o1), __float_as_uint(o0), 0x07060302u);
            av[q] = pack_bf16x2(fmaf(o0, bf16_lo(wv[q]), o0), fmaf(o1, bf16_hi(wv[q]), o1));
            if constexpr (INJ) {
              const float a0 = bf16_lo(av[q]), a1 = bf16_hi(av[q]);
#pragma unroll
              for (int j = 0; j < kHC; ++j) {
                const uint32_t w2 = wiv[j][q];
                row_ij[j] = fmaf(a0, bf16_lo(w2), row_ij[j]);
                row_ij[j] = fmaf(a1, bf16_hi(w2), row_ij[j]);
              }
            }
          }
          ssi[i] = readfirst_f32(ssi[i] + group_sum<kWave>(row_ss));
          if constexpr (INJ) {
#pragma unroll
            for (int j = 0; j < kHC; ++j)
              iji[i][j] = readfirst_f32(iji[i][j] + group_sum<kWave>(row_ij[j]));
          }
          if (m < rows)
            *reinterpret_cast<PackT*>(out + m * ldo + kbase + kc) = VecTraits<kPairs>::pack(ov);
          *reinterpret_cast<PackT*>(s_a + r * kPitchA + lane * kEPL) = VecTraits<kPairs>::pack(av);
        }
      }
    }
    barrier();

    if constexpr (STAGE_B) {
#pragma unroll
      for (int kk = 0; kk < BKA; kk += 16) {
        if constexpr (FM < FN) {
          bf16x16 fa[FM];
#pragma unroll
          for (int i = 0; i < FM; ++i)
            fa[i] = hc_ugm::load_frag_v2(s_a + (wm * TM + i * 16) * kPitchA + kk, kPitchA, lane);
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const bf16x16 fb =
                hc_ugm::load_frag_v2(s_b + (wn * TN + j * 16) * kPitchB + kk, kPitchB, lane);
#pragma unroll
            for (int i = 0; i < FM; ++i) acc[i][j] = wmma_bf16(fa[i], fb, acc[i][j]);
          }
        } else {
#pragma unroll
          for (int j0 = 0; j0 < FN; j0 += 2) {
            bf16x16 fb[2];
#pragma unroll
            for (int jj = 0; jj < 2; ++jj)
              fb[jj] = hc_ugm::load_frag_v2(s_b + (wn * TN + (j0 + jj) * 16) * kPitchB + kk,
                                            kPitchB, lane);
#pragma unroll
            for (int i = 0; i < FM; ++i) {
              const bf16x16 fa =
                  hc_ugm::load_frag_v2(s_a + (wm * TM + i * 16) * kPitchA + kk, kPitchA, lane);
#pragma unroll
              for (int jj = 0; jj < 2; ++jj)
                acc[i][j0 + jj] = wmma_bf16(fa, fb[jj], acc[i][j0 + jj]);
            }
          }
        }
      }
    } else {
      bf16x16 fb_cur = hc_ugm::load_frag_row_v2(wrow[0] + k0);
#pragma unroll
      for (int kk = 0; kk < BKA; kk += 16) {
        bf16x16 fa[FM];
#pragma unroll
        for (int i = 0; i < FM; ++i)
          fa[i] = hc_ugm::load_frag_v2(s_a + (wm * TM + i * 16) * kPitchA + kk, kPitchA, lane);
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          bf16x16 fb_next;
          const bool has_next_j = (j + 1 < FN);
          const bool has_next_k = (!has_next_j && kk + 16 < BKA);
          if (has_next_j) {
            fb_next = hc_ugm::load_frag_row_v2(wrow[j + 1] + k0 + kk);
          } else if (has_next_k) {
            fb_next = hc_ugm::load_frag_row_v2(wrow[0] + k0 + kk + 16);
          }
#pragma unroll
          for (int i = 0; i < FM; ++i) acc[i][j] = wmma_bf16(fa[i], fb_cur, acc[i][j]);
          if (has_next_j || has_next_k) fb_cur = fb_next;
        }
      }
    }
    barrier();
  }

  // Reuse s_a for s_rr after the final WMMA barrier above.
  float* const s_rr = reinterpret_cast<float*>(s_a);
#pragma unroll
  for (int i = 0; i < kRW; ++i) {
    const int r = wave + i * kWaves;
    const int64_t m = m0 + r;
    const float v = rsqrtf(ssi[i] / float(cols) + eps);
    if (lane == 0) {
      s_rr[r] = v;
      if (m < rows) {
        rrms_out[m * kHC + s] = v;
        if constexpr (INJ)
          *reinterpret_cast<float4*>(part + (int64_t(s) * rows + m) * P + L) = make_float4(
              iji[i][0] * v, iji[i][1] * v, iji[i][2] * v, iji[i][3] * v);
      }
    }
  }
  barrier();
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int row = wm * TM + i * 16 + acc_row(e, lane);
      const int64_t m = m0 + row;
      if (m < rows) {
        const float f = s_rr[row];
        float* p = part + (int64_t(s) * rows + m) * P + wn * TN + acc_col(lane);
#pragma unroll
        for (int j = 0; j < FN; ++j) p[j * 16] = acc[i][j][e] * f;
      }
    }
}

// One thread per row and 4 columns of the down output (p = L + 4 columns, or
// L with no injection columns).
__global__ void hc_down_reduce_silu_kernel(uint16_t* __restrict__ down,
                                           uint16_t* __restrict__ lowrank,
                                           const float* __restrict__ part, int64_t rows,
                                           int p, int low, int64_t ldd, int64_t ldl) {
  const int quads = p / 4;
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t m = idx / quads;
  if (m >= rows) return;
  const int c = int(idx % quads) * 4;
  float4 v = *reinterpret_cast<const float4*>(part + m * p + c);
#pragma unroll
  for (int s = 1; s < kHC; ++s) {
    const float4 q = *reinterpret_cast<const float4*>(part + (int64_t(s) * rows + m) * p + c);
    v.x += q.x;
    v.y += q.y;
    v.z += q.z;
    v.w += q.w;
  }
  float d[4] = {round_bf16_f(v.x), round_bf16_f(v.y), round_bf16_f(v.z), round_bf16_f(v.w)};
  if (c >= low) {
    *reinterpret_cast<uint2*>(down + m * ldd + c) =
        make_uint2(pack_bf16x2(d[0], d[1]), pack_bf16x2(d[2], d[3]));
    return;
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float x = d[q] * (1.f / kHC);
    d[q] = x / (1.f + __expf(-x));
  }
  *reinterpret_cast<uint2*>(lowrank + m * ldl + c) =
      make_uint2(pack_bf16x2(d[0], d[1]), pack_bf16x2(d[2], d[3]));
}

// Default row-strip height so out_strip + part_strip + lowrank_strip stay
// inside gfx1151's 32 MiB Infinity Cache between kernels 1, 2 and 3
// (Qwen4-35B-A3B: 16 + 4.1 + 0.5 MiB; Flash-Next: 20 + 5.1 + 0.6 MiB).
// STRIX_HC_PF_STRIP_ROWS=0 disables chunking (single pass over all M rows).
constexpr int64_t kDefaultStripRows = 1024;

int64_t strip_rows_cfg() {
  const char* env = std::getenv("STRIX_HC_PF_STRIP_ROWS");
  if (!env || !*env) return kDefaultStripRows;
  char* end = nullptr;
  const long long v = std::strtoll(env, &end, 10);
  if (end == env) return kDefaultStripRows;
  return v <= 0 ? 0 : static_cast<int64_t>(v);
}

// STRIX_HC_CN_CFG selects the hc_cn_down configuration:
//   0 (default): v1 BM=64,  BKA=256, PF=false (35.6 KiB LDS, 1 WG/CU)
//   1:           v1 BM=32,  BKA=256, PF=false (17.8 KiB LDS, 3 WGs/CU)
//   2:           v1 BM=48,  BKA=256, PF=false (26.7 KiB LDS, 2 WGs/CU)
//   3:           v1 BM=64,  BKA=128, PF=false (19.2 KiB LDS, 3 WGs/CU)
//   4:           v1 BM=32,  BKA=256, PF=true  (17.8 KiB LDS, 3 WGs/CU + prefetch)
//   5:           v1 BM=64,  BKA=128, PF=true  (19.2 KiB LDS, 3 WGs/CU + prefetch)
//   6 (LT=16):   v2 BM=64,  BKA=128, 2x4w, STAGE_B=false (17.0 KiB LDS, 3 WGs/CU)
//   7 (LT=16):   v2 BM=128, BKA=64,  4x4w, STAGE_B=false (18.0 KiB LDS, 2 WGs/CU)
//   8 (LT=16):   v2 BM=128, BKA=32,  4x4w, STAGE_B=true  (30.0 KiB LDS, 2 WGs/CU)
int cn_cfg() {
  const char* env = std::getenv("STRIX_HC_CN_CFG");
  if (!env || !*env) return 0;
  char* end = nullptr;
  const long v = std::strtol(env, &end, 10);
  if (end == env || v < 0 || v > 8) return 0;
  return static_cast<int>(v);
}

template <int BM, int BKA, int LT, int kWaves, bool PF, bool INJ>
void launch_cn_down(hipStream_t stream, float* part, float* rrms, uint16_t* out,
                    const uint16_t* residual, const uint16_t* block_output,
                    const uint16_t* injection, const uint16_t* norm_w,
                    const uint16_t* w_down, int64_t rows, int64_t cols, int64_t ldo,
                    int64_t ldr, int64_t ldb, int64_t ldi, int64_t ldw, double eps,
                    unsigned y_off) {
  hc_cn_down_kernel<BM, BKA, LT, kWaves, PF, INJ>
      <<<dim3(kHC, (rows + BM - 1) / BM), kWaves * kWave, 0, stream>>>(
          part, rrms, out, residual, block_output, injection, norm_w, w_down, rows,
          int(cols), ldo, ldr, ldb, ldi, ldw, float(eps), /*stagger=*/1, y_off);
}

template <int BM, int BKA, int LT, int WAVES_M, int WAVES_N, bool STAGE_B, bool INJ>
void launch_cn_down_v2(hipStream_t stream, float* part, float* rrms, uint16_t* out,
                       const uint16_t* residual, const uint16_t* block_output,
                       const uint16_t* injection, const uint16_t* norm_w,
                       const uint16_t* w_down, int64_t rows, int64_t cols, int64_t ldo,
                       int64_t ldr, int64_t ldb, int64_t ldi, int64_t ldw, double eps,
                       unsigned y_off) {
  hc_cn_down_v2_kernel<BM, BKA, LT, WAVES_M, WAVES_N, STAGE_B, INJ>
      <<<dim3(kHC, (rows + BM - 1) / BM), WAVES_M * WAVES_N * kWave, 0, stream>>>(
          part, rrms, out, residual, block_output, injection, norm_w, w_down, rows,
          int(cols), ldo, ldr, ldb, ldi, ldw, float(eps), /*stagger=*/1, y_off);
}

template <int LT, int kWaves, bool INJ>
void dispatch_cn_down(int cfg, hipStream_t stream, float* part, float* rrms, uint16_t* out,
                      const uint16_t* residual, const uint16_t* block_output,
                      const uint16_t* injection, const uint16_t* norm_w,
                      const uint16_t* w_down, int64_t rows, int64_t cols, int64_t ldo,
                      int64_t ldr, int64_t ldb, int64_t ldi, int64_t ldw, double eps,
                      int64_t r0) {
  if constexpr (LT == 16) {
#define LAUNCH_V2(BM, BKA, WAVES_M, WAVES_N, STAGE_B)                                        \
  launch_cn_down_v2<BM, BKA, LT, WAVES_M, WAVES_N, STAGE_B, INJ>(                            \
      stream, part, rrms, out, residual, block_output, injection, norm_w, w_down, rows,      \
      cols, ldo, ldr, ldb, ldi, ldw, eps, static_cast<unsigned>(r0 / BM))
    switch (cfg) {
      case 6: LAUNCH_V2(64, 128, 2, 4, false); return;
      case 7: LAUNCH_V2(128, 64, 4, 4, false); return;
      case 8: LAUNCH_V2(128, 32, 4, 4, true); return;
      default: break;
    }
#undef LAUNCH_V2
  }
#define LAUNCH_CFG(BM, BKA, PF)                                                            \
  launch_cn_down<BM, BKA, LT, kWaves, PF, INJ>(                                            \
      stream, part, rrms, out, residual, block_output, injection, norm_w, w_down, rows,    \
      cols, ldo, ldr, ldb, ldi, ldw, eps, static_cast<unsigned>(r0 / BM))
  switch (cfg) {
    case 1: LAUNCH_CFG(32, 256, false); break;
    case 2: LAUNCH_CFG(48, 256, false); break;
    case 3: LAUNCH_CFG(64, 128, false); break;
    case 4: LAUNCH_CFG(32, 256, true); break;
    case 5: LAUNCH_CFG(64, 128, true); break;
    default: LAUNCH_CFG(64, 256, false); break;
  }
#undef LAUNCH_CFG
}

}  // namespace

// residual [M, 4C], block_output [M, C], injection [M, >= 4] (the previous
// site's down columns L..), norm_w [4C] (GemmaRMSNorm per stream), w_down
// [N, 4C] (N >= L + 4: L low-rank rows, 4 injection rows, padding; or N = L,
// a final mixer's down without injection rows), w_up [4C, L]. Outputs: out
// [M, 4C] (the combined streams), y [M, C] (the next block's input), down
// [M, N] (columns L..L+3 written: the injection; not touched when N = L),
// lowrank [M, L]; scratch part [4, M, L + 4] fp32 (N = L: [4, M, L]) and rrms
// [M, 4] fp32. C % 256 == 0, L = 256 or 320, 16-byte aligned rows.
void hc_prefill_mix_bf16(torch::Tensor& out, torch::Tensor& y, torch::Tensor& down,
                         torch::Tensor& lowrank, torch::Tensor& part, torch::Tensor& rrms,
                         const torch::Tensor& residual, const torch::Tensor& block_output,
                         const torch::Tensor& injection, const torch::Tensor& norm_w,
                         const torch::Tensor& w_down, const torch::Tensor& w_up, double eps) {
  const std::initializer_list<const torch::Tensor*> bf16s = {
      &out, &y, &down, &lowrank, &residual, &block_output, &injection, &norm_w, &w_down, &w_up};
  for (const torch::Tensor* t : bf16s)
    TORCH_CHECK(t->scalar_type() == at::kBFloat16 && t->dim() >= 1 && t->stride(-1) == 1,
                "hc_prefill_mix_bf16: bf16 tensors with contiguous last dims");
  TORCH_CHECK(part.scalar_type() == at::kFloat && rrms.scalar_type() == at::kFloat &&
                  part.is_contiguous() && rrms.is_contiguous(),
              "hc_prefill_mix_bf16: contiguous fp32 part / rrms");
  const int64_t rows = residual.size(0), dim = residual.size(1);
  const int64_t cols = dim / kHC, low = w_up.size(1);
  const bool inj = w_down.size(0) != low;
  const int64_t pw = low + (inj ? kHC : 0);
  TORCH_CHECK(dim == kHC * cols && cols % kColAlign == 0, "residual [M, 4C], C % 256 == 0");
  TORCH_CHECK(block_output.size(0) == rows && block_output.size(1) == cols, "block_output [M, C]");
  TORCH_CHECK(injection.size(0) == rows && injection.size(1) >= kHC, "injection [M, >= 4]");
  TORCH_CHECK(norm_w.numel() == dim && norm_w.is_contiguous(), "norm_w [4C]");
  TORCH_CHECK((low == 256 || low == 320) && w_down.size(1) == dim &&
                  (!inj || w_down.size(0) >= low + kHC) && w_up.size(0) == dim,
              "w_down [N = L or N >= L + 4, 4C], w_up [4C, L], L = 256 or 320");
  TORCH_CHECK(out.size(0) == rows && out.size(1) == dim && y.size(0) == rows &&
                  y.size(1) == cols && lowrank.size(0) == rows && lowrank.size(1) == low,
              "out [M, 4C], y [M, C], lowrank [M, L]");
  TORCH_CHECK(!inj || (down.dim() == 2 && down.size(0) == rows && down.size(1) >= low + kHC),
              "down [M, >= L + 4]");
  TORCH_CHECK(part.numel() == kHC * rows * pw && rrms.numel() == rows * kHC,
              "part [4, M, L + 4] ([4, M, L] without injection rows), rrms [M, 4]");
  const std::initializer_list<const torch::Tensor*> aligned = {
      &out, &residual, &block_output, &w_down, &w_up, &y, &lowrank, &norm_w};
  for (const torch::Tensor* t : aligned)
    TORCH_CHECK((t->dim() == 1 || t->stride(0) % 8 == 0) &&
                    reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                "hc_prefill_mix_bf16: 16-byte aligned rows");
  TORCH_CHECK(!inj || (down.stride(0) % 4 == 0 &&
                       reinterpret_cast<uintptr_t>(down.data_ptr()) % 8 == 0),
              "hc_prefill_mix_bf16: 8-byte aligned down rows");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(rrms.data_ptr()) % 16 == 0,
              "hc_prefill_mix_bf16: 16-byte aligned rrms");
  if (rows == 0) return;

  const hipStream_t stream = at::hip::getCurrentHIPStream();
  float* const part_ptr = part.data_ptr<float>();
  float* const rrms_ptr = rrms.data_ptr<float>();
  uint16_t* const out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
  uint16_t* const y_ptr = reinterpret_cast<uint16_t*>(y.data_ptr());
  uint16_t* const down_ptr = reinterpret_cast<uint16_t*>(down.data_ptr());
  uint16_t* const lowrank_ptr = reinterpret_cast<uint16_t*>(lowrank.data_ptr());
  const uint16_t* const res_ptr = reinterpret_cast<const uint16_t*>(residual.data_ptr());
  const uint16_t* const bo_ptr = reinterpret_cast<const uint16_t*>(block_output.data_ptr());
  const uint16_t* const inj_ptr = reinterpret_cast<const uint16_t*>(injection.data_ptr());
  const uint16_t* const nw_ptr = reinterpret_cast<const uint16_t*>(norm_w.data_ptr());
  const uint16_t* const wd_ptr = reinterpret_cast<const uint16_t*>(w_down.data_ptr());
  const uint16_t* const wu_ptr = reinterpret_cast<const uint16_t*>(w_up.data_ptr());

  const int64_t ldo = out.stride(0), ldy = y.stride(0);
  const int64_t ldd = inj ? down.stride(0) : 0, ldl = lowrank.stride(0);
  const int64_t ldr = residual.stride(0), ldb = block_output.stride(0);
  const int64_t ldi = injection.stride(0), ldw = w_down.stride(0), ldu = w_up.stride(0);
  const int p = int(pw);

  // Process M in L2-resident row strips, reusing scratch `part` from offset 0
  // on each strip while writing `out`, `y`, `down`, `lowrank`, `rrms` directly
  // at row offset r0. Zero allocations, deterministic loop (HIP-graph safe).
  const int64_t strip = strip_rows_cfg();
  const int64_t step = (strip > 0 && strip < rows) ? strip : rows;
  const int cfg = cn_cfg();
  for (int64_t r0 = 0; r0 < rows; r0 += step) {
    const int64_t cur_rows = (r0 + step <= rows) ? step : (rows - r0);
    float* const rrms_s = rrms_ptr + r0 * kHC;
    uint16_t* const out_s = out_ptr + r0 * ldo;
    uint16_t* const y_s = y_ptr + r0 * ldy;
    uint16_t* const down_s = inj ? (down_ptr + r0 * ldd) : down_ptr;
    uint16_t* const lowrank_s = lowrank_ptr + r0 * ldl;
    const uint16_t* const res_s = res_ptr + r0 * ldr;
    const uint16_t* const bo_s = bo_ptr + r0 * ldb;
    const uint16_t* const inj_s = inj_ptr + r0 * ldi;

#define HC_CN_DOWN(LT, WAVES, INJ)                                                         \
  dispatch_cn_down<LT, WAVES, INJ>(cfg, stream, part_ptr, rrms_s, out_s, res_s, bo_s,      \
                                   inj_s, nw_ptr, wd_ptr, cur_rows, cols, ldo, ldr, ldb,   \
                                   ldi, ldw, eps, r0)
    if (low == 256) {
      if (inj) HC_CN_DOWN(16, 8, true);
      else HC_CN_DOWN(16, 8, false);
    } else {
      if (inj) HC_CN_DOWN(20, 10, true);
      else HC_CN_DOWN(20, 10, false);
    }
#undef HC_CN_DOWN
    const int64_t threads = cur_rows * (p / 4);
    hc_down_reduce_silu_kernel<<<dim3((threads + 255) / 256), 256, 0, stream>>>(
        down_s, lowrank_s, part_ptr, cur_rows, p, int(low), ldd, ldl);
    hc_ugm::launch<true>(stream, y_s, lowrank_s, wu_ptr, out_s, rrms_s, nw_ptr,
                         cur_rows, int(low), int(cols), ldl, ldu, ldo, ldy);
  }
}

}  // namespace strix
