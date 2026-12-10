// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 Mini loop message controllers (`Inkling2LoopDecoderLayer.blend`)
// in one launch per call, for up to 64 tokens (P4 track T1b).
//
// Per stream s (S <= 64), on fp32 dest / message rows (S, T, D), rank R = 64:
//   pair   = [bf16(dest * rstd(dest)), bf16(message * rstd(message))]
//   hidden = bf16(pair @ down[s].T)              down (S, R, 2D) bf16
//   gain, forget = hidden @ up[s].T (fp32)        up (S, 2D, R) bf16
//   x      = (1 - tanh(forget)) * dest + tanh(gain) * message   (no FMA)
//   out    = bf16(x * rstd(x) * norm_w[s])
// with rstd(v) = rsqrt(sum(v^2) / D + eps) per row.
//
// Persistent blocks take items by ticket (as inkling_moe_decode.hip):
//   pair-norm items (s, half, 8 rows), only above 8 rows: the row norms of
//                the dest or the message half, once;
//   down items   (s, split): one 128-column chunk of the pair (a split lies in
//                the dest or the message half; up to 8 rows it takes that
//                half's row norms itself, over the whole row), bf16 WMMA
//                (16 x 16 x 16) across 8 waves (2 N-halves x 4 K-quarters)
//                directly from global down (no LDS weight staging), reduced
//                into partial hidden [T, R] in fp32;
//   reduce items (s, 4 rows), only above 4 rows: wait for the stream's down
//                items, hidden = bf16 of the split partials summed in split
//                order; up to 4 rows each blend item sums them itself;
//   blend items  (s, 64 columns): prefetch up weights, wait for the stream's
//                hidden, gain / forget on bf16 WMMA (4 column tiles x 2
//                K-halves across 8 waves, no LDS weight staging), the blend
//                into fp32 scratch and the rows' partial sums of squares;
//   norm items   (s, 256 columns): wait for the stream's blend items, the row
//                norms from the partial sums in block order, the output.
//
// Three specialized instantiations (1..4, 5..8, 9..64 tokens) keep LDS <= 20.3 KiB
// and VGPRs <= 192 (0 VGPR spills, 0 scratch memory -> 2 blocks/CU = 80 blocks
// on gfx1151 instead of 40) while using identical per-row WMMA summation
// orders so outputs remain bitwise batch-invariant across 1..64 tokens.
//
// Arithmetic: every sum has one fixed order (deterministic, independent of the
// grid), products of bf16 are exact in fp32, tanh is ocml's (Triton's
// tldevice.tanh), division correctly rounded, the blend and the norm with
// contraction off as Triton's enable_fp_fusion=False. Within p4_parity's
// BF16_REORDER against Triton paths and the fp64 reference.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <algorithm>

#include "../moe/inkling_moe_common.h"
#include "../strix_common.h"

namespace strix {
namespace {

using namespace strix::inkling;

constexpr int kThreads = 256;
constexpr int kWaves = kThreads / 32;  // 8
constexpr int kRank = 64;
constexpr int kMaxRows = 64;
constexpr int kMaxStreams = 64;
constexpr int kChunk = 128;     // pair columns per down item
constexpr int kBlendCols = 64;  // output columns per blend item
constexpr int kNormCols = 256;  // output columns per norm item
// Workspace slots (int32).
constexpr int kWsTicket = 0, kWsExit = 1;
constexpr int kWsDownDone = 64;    // [kMaxStreams]
constexpr int kWsBlendDone = 128;  // [kMaxStreams]
constexpr int kWsRedDone = 192;    // [kMaxStreams]
constexpr int kWsPairDone = 256;   // [kMaxStreams]
constexpr int kRedRows = 4;        // rows per reduce item
constexpr int kPairRows = 8;       // rows per pair-norm item
constexpr int kSelfNormRows = 8;
constexpr int kNoReduceRows = 4;
constexpr int kWsLoopInts = 512;
static_assert(kPairRows <= kWaves, "a wave per pair-norm row");
constexpr int kMaxD = 2304;           // Inkling 2 Mini's hidden size
constexpr int kRowVecs = kMaxD / 128; // float4 per lane over a row

// Bank-conflict-free LDS strides for 128-bit loads / stores.
constexpr int kPairStride = kChunk / 2 + 4;  // 68 u32s (272 B)
constexpr int kHStride = kRank / 2 + 4;      // 36 u32s (144 B)
constexpr int kPartStride = kRank + 16;      // 80 floats (disjoint half-banks)

struct Args {
  const float* dest;
  const float* message;
  const uint16_t* down;  // (S, R, 2D)
  const uint16_t* up;    // (S, 2D, R)
  const uint16_t* norm_w;
  uint16_t* out;   // (S, T, D)
  char* scratch;   // single buffer: partial, x, hidden, sumsq, pair_rstd
  int* ws;
  uint32_t off_x, off_hidden, off_sumsq, off_pair_rstd;
  float pair_eps, norm_eps;
  int64_t dest_stride_s, w_stride_s;
  int s, t, d, splits, nred, nblend, nnorm, npair;
  int pair_items, down_items, red_items, blend_items, total_items;
};

template <int kRowsCap>
struct DownLds {
  union {
    uint32_t pair[kRowsCap * kPairStride];
    float part[4][16][kPartStride];  // 20480 B
  };
  float rstd[kRowsCap];
};

template <int kRowsCap>
struct BlendLds {
  uint32_t h[kRowsCap * kHStride];
  float gf[2][4][8][32];  // 8192 B (gain/forget, wave 0..3, j 0..7, lane 0..31)
  float sq[4][16];        // 256 B
};

template <int kRowsCap>
union Lds {
  DownLds<kRowsCap> down;
  BlendLds<kRowsCap> blend;
  float rstd[kRowsCap];
};

#pragma clang fp contract(off)

__device__ __forceinline__ float* buf_partial(const Args& a) {
  return reinterpret_cast<float*>(a.scratch);
}
__device__ __forceinline__ float* buf_x(const Args& a) {
  return reinterpret_cast<float*>(a.scratch + a.off_x);
}
__device__ __forceinline__ uint16_t* buf_hidden(const Args& a) {
  return reinterpret_cast<uint16_t*>(a.scratch + a.off_hidden);
}
__device__ __forceinline__ float* buf_sumsq(const Args& a) {
  return reinterpret_cast<float*>(a.scratch + a.off_sumsq);
}
__device__ __forceinline__ float* buf_pair_rstd(const Args& a) {
  return reinterpret_cast<float*>(a.scratch + a.off_pair_rstd);
}

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor(v, m, 32);
  return v;
}

__device__ __forceinline__ float row_rstd(float sumsq, int d, float eps) {
  return rsqrtf(__fdiv_rn(sumsq, float(d)) + eps);
}

// A row's pair norm: lanes over columns in order, then the wave sum (the same
// bits in a pair-norm item and in a down item). The whole row's loads go out
// at once: a decode blend is bound by memory latency.
__device__ __forceinline__ void load_row(const Args& a, const float* row, int lane,
                                         float4 (&v)[kRowVecs]) {
#pragma unroll
  for (int m = 0; m < kRowVecs; ++m) {
    const int c = lane * 4 + m * 128;
    v[m] = c < a.d ? *reinterpret_cast<const float4*>(row + c) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
}

__device__ __forceinline__ float row_rstd_of(const Args& a, const float4 (&v)[kRowVecs], int lane) {
  float acc = 0.f;
#pragma unroll
  for (int m = 0; m < kRowVecs; ++m) {
    if (lane * 4 + m * 128 < a.d) {
      acc = acc + v[m].x * v[m].x;
      acc = acc + v[m].y * v[m].y;
      acc = acc + v[m].z * v[m].z;
      acc = acc + v[m].w * v[m].w;
    }
  }
  return row_rstd(wave_sum(acc), a.d, a.pair_eps);
}

__device__ __forceinline__ void pair_item(const Args& a, int s, int half, int rg) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int r = rg * kPairRows + wave;
  if (wave < kPairRows && r < a.t) {
    const float* src =
        half == 0 ? a.dest + s * a.dest_stride_s : a.message + (int64_t)s * a.t * a.d;
    float4 v[kRowVecs];
    load_row(a, src + (int64_t)r * a.d, lane, v);
    const float rs = row_rstd_of(a, v, lane);
    if (lane == 0) buf_pair_rstd(a)[((int64_t)s * 2 + half) * a.t + r] = rs;
  }
}

template <int kRowsCap, bool kSelfNorm>
__device__ __forceinline__ void down_item(const Args& a, int s, int split, DownLds<kRowsCap>& l,
                                          int* ws) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int per_half = a.d / kChunk;
  const int half = split / per_half;
  const int k0 = (split % per_half) * kChunk;
  const float* src =
      half == 0 ? a.dest + s * a.dest_stride_s : a.message + (int64_t)s * a.t * a.d;

  constexpr int kVLoads = kSelfNormRows * (kChunk / 4) / kThreads;  // 1
  const int vr = tid / (kChunk / 4), vc = (tid % (kChunk / 4)) * 4;
  float4 cv[kVLoads];
  if constexpr (kSelfNorm) {
#pragma unroll
    for (int q = 0; q < kVLoads; ++q) {
      const int r = vr + q * (kThreads / (kChunk / 4));
      if (r < a.t) cv[q] = *reinterpret_cast<const float4*>(src + (int64_t)r * a.d + k0 + vc);
    }
    for (int r = wave; r < a.t; r += kWaves) {
      float4 v[kRowVecs];
      load_row(a, src + (int64_t)r * a.d, lane, v);
      const float rs = row_rstd_of(a, v, lane);
      if (lane == 0) l.rstd[r] = rs;
    }
  } else {
    if (tid == 0) spin_until_at_least(ws + kWsPairDone + s, 2 * a.npair);
    acquire_block();
    const float* pr = buf_pair_rstd(a) + ((int64_t)s * 2 + half) * a.t;
    for (int r = tid; r < a.t; r += kThreads) l.rstd[r] = pr[r];
  }
  strix::barrier();

  // pair = bf16(v * rstd) for the chunk, zero-padded to a multiple of 16 rows.
  const int mtiles = (a.t + 15) / 16;
  const int padded_rows = mtiles * 16;
  if constexpr (kSelfNorm) {
    for (int i = tid; i < (16 - a.t) * (kChunk / 4); i += kThreads) {
      const int r = a.t + i / (kChunk / 4), c = (i % (kChunk / 4)) * 2;
      uint32_t* dst = l.pair + r * kPairStride + c;
      dst[0] = 0u;
      dst[1] = 0u;
    }
#pragma unroll
    for (int q = 0; q < kVLoads; ++q) {
      const int r = vr + q * (kThreads / (kChunk / 4));
      if (r < a.t) {
        const float rs = l.rstd[r];
        uint32_t* dst = l.pair + r * kPairStride + vc / 2;
        dst[0] = (uint32_t)f32_to_bf16_rtne(cv[q].x * rs) |
                 ((uint32_t)f32_to_bf16_rtne(cv[q].y * rs) << 16);
        dst[1] = (uint32_t)f32_to_bf16_rtne(cv[q].z * rs) |
                 ((uint32_t)f32_to_bf16_rtne(cv[q].w * rs) << 16);
      }
    }
  } else {
    for (int i = tid; i < padded_rows * (kChunk / 4); i += kThreads) {
      const int r = i / (kChunk / 4), c = (i % (kChunk / 4)) * 4;
      uint32_t p0 = 0u, p1 = 0u;
      if (r < a.t) {
        const float4 v = *reinterpret_cast<const float4*>(src + (int64_t)r * a.d + k0 + c);
        const float rs = l.rstd[r];
        p0 = (uint32_t)f32_to_bf16_rtne(v.x * rs) | ((uint32_t)f32_to_bf16_rtne(v.y * rs) << 16);
        p1 = (uint32_t)f32_to_bf16_rtne(v.z * rs) | ((uint32_t)f32_to_bf16_rtne(v.w * rs) << 16);
      }
      uint32_t* dst = l.pair + r * kPairStride + c / 2;
      dst[0] = p0;
      dst[1] = p1;
    }
  }
  strix::barrier();

  // bf16 WMMA (16x16x16): nw = wave & 1 (N = 0..31 or 32..63), kw = wave >> 1 (K = kw*32..+32).
  constexpr int kMTilesCap = (kRowsCap + 15) / 16;
  const int nw = wave & 1, kw = wave >> 1;
  const uint16_t* wsrc =
      a.down + ((int64_t)s * kRank + nw * 32) * 2 * a.d + half * a.d + k0 + kw * 32;
  f32x8 acc[kMTilesCap][2];
#pragma unroll
  for (int m = 0; m < kMTilesCap; ++m)
    acc[m][0] = acc[m][1] = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
    const bf16x16 bw0 = load_frag_bf16(wsrc + kt * 16, 2 * a.d, lane);
    const bf16x16 bw1 = load_frag_bf16(wsrc + 16 * 2 * a.d + kt * 16, 2 * a.d, lane);
#pragma unroll
    for (int m = 0; m < kMTilesCap; ++m) {
      if (m < mtiles) {
        const bf16x16 af = load_frag_bf16(
            reinterpret_cast<const uint16_t*>(l.pair + m * 16 * kPairStride) + kw * 32 + kt * 16,
            kPairStride * 2, lane);
        acc[m][0] = wmma_bf16(af, bw0, acc[m][0]);
        acc[m][1] = wmma_bf16(af, bw1, acc[m][1]);
      }
    }
  }
  strix::barrier();

  // Reduce the 4 K-quarter partials in fixed order (kw = 0..3) per M-tile.
  float* dst = buf_partial(a) + ((int64_t)s * a.splits + split) * a.t * kRank;
#pragma unroll
  for (int m = 0; m < kMTilesCap; ++m) {
    if (m < mtiles) {
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i)
          l.part[kw][2 * i + (lane >> 4)][nw * 32 + n * 16 + (lane & 15)] = acc[m][n][i];
      strix::barrier();
      const int r_rem = min(16, a.t - m * 16);
      for (int o = tid; o < r_rem * kRank; o += kThreads) {
        const int rr = o / kRank, r = o % kRank;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) sum = sum + l.part[k][rr][r];
        dst[(m * 16 + rr) * kRank + r] = sum;
      }
      strix::barrier();
    }
  }
}

// hidden = bf16 of the split partials summed in split order.
__device__ __forceinline__ uint16_t hidden_value(const Args& a, int s, int row, int r) {
  const float* part = buf_partial(a) + (int64_t)s * a.splits * a.t * kRank + (int64_t)row * kRank + r;
  const int64_t step = (int64_t)a.t * kRank;
  float h = 0.f;
  for (int sp = 0; sp < a.splits; ++sp) h = h + part[sp * step];
  return f32_to_bf16_rtne(h);
}

__device__ __forceinline__ void reduce_item(const Args& a, int s, int rg) {
  const int tid = threadIdx.x;
  const int row = rg * kRedRows + tid / kRank, r = tid % kRank;
  if (tid < kRedRows * kRank && row < a.t)
    buf_hidden(a)[((int64_t)s * a.t + row) * kRank + r] = hidden_value(a, s, row, r);
}

// Issued before spinning on down/reduce so up weight reads overlap the wait.
__device__ __forceinline__ void blend_prefetch_up(const Args& a, int s, int cb,
                                                  bf16x16 (&gw)[2], bf16x16 (&fw)[2]) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int c0 = cb * kBlendCols;
  const int nw = wave & 3, kh = wave >> 2;
  const uint16_t* usrc = a.up + (int64_t)s * 2 * a.d * kRank + (c0 + nw * 16) * kRank + kh * 32;
#pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
    gw[kt] = load_frag_bf16(usrc + kt * 16, kRank, lane);
    fw[kt] = load_frag_bf16(usrc + (int64_t)a.d * kRank + kt * 16, kRank, lane);
  }
}

template <int kRowsCap, bool kHasRed>
__device__ __forceinline__ void blend_item(const Args& a, int s, int cb, BlendLds<kRowsCap>& l,
                                           const bf16x16 (&gw)[2], const bf16x16 (&fw)[2]) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int c0 = cb * kBlendCols;
  const int mtiles = (a.t + 15) / 16;
  const int nw = wave & 3, kh = wave >> 2;
  if constexpr (!kHasRed) {
    for (int i = tid; i < a.t * kRank; i += kThreads) {
      const int row = i / kRank, r = i % kRank;
      reinterpret_cast<uint16_t*>(l.h + row * kHStride)[r] = hidden_value(a, s, row, r);
    }
  } else {
    const uint32_t* hid =
        reinterpret_cast<const uint32_t*>(buf_hidden(a) + (int64_t)s * a.t * kRank);
    for (int i = tid; i < a.t * (kRank / 2); i += kThreads) {
      const int row = i / (kRank / 2), r = i % (kRank / 2);
      l.h[row * kHStride + r] = hid[i];
    }
  }
  const int padded_rows = mtiles * 16;
  for (int i = tid; i < (padded_rows - a.t) * (kRank / 2); i += kThreads) {
    const int row = a.t + i / (kRank / 2), r = i % (kRank / 2);
    l.h[row * kHStride + r] = 0u;
  }
  strix::barrier();

  const float* dest = a.dest + s * a.dest_stride_s;
  const float* msg = a.message + (int64_t)s * a.t * a.d;
  float* xs = buf_x(a) + (int64_t)s * a.t * a.d;
  float* sumsq_out = buf_sumsq(a) + ((int64_t)s * a.nblend + cb) * a.t;
  const int col = c0 + nw * 16 + (lane & 15);
  const int row_lo = lane >> 4;

  for (int m = 0; m < mtiles; ++m) {
    f32x8 g = f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8 f = g;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const bf16x16 ha = load_frag_bf16(
          reinterpret_cast<const uint16_t*>(l.h + m * 16 * kHStride) + kh * 32 + kt * 16,
          kHStride * 2, lane);
      g = wmma_bf16(ha, gw[kt], g);
      f = wmma_bf16(ha, fw[kt], f);
    }
    if (kh == 1) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        l.gf[0][nw][j][lane] = g[j];
        l.gf[1][nw][j][lane] = f[j];
      }
    }
    strix::barrier();
    if (kh == 0) {
      float sq[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = m * 16 + 2 * j + row_lo;
        float xv = 0.f;
        if (r < a.t) {
          const float gf_g = g[j] + l.gf[0][nw][j][lane];
          const float gf_f = f[j] + l.gf[1][nw][j][lane];
          const int64_t off = (int64_t)r * a.d + col;
          xv = (1.0f - tanhf(gf_f)) * dest[off] + tanhf(gf_g) * msg[off];
          xs[off] = xv;
        }
        sq[j] = xv * xv;
#pragma unroll
        for (int sft = 8; sft >= 1; sft >>= 1) sq[j] += __shfl_xor(sq[j], sft, 32);
      }
      if ((lane & 15) == 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) l.sq[nw][2 * j + row_lo] = sq[j];
      }
    }
    strix::barrier();
    const int r_rem = min(16, a.t - m * 16);
    for (int rr = tid; rr < r_rem; rr += kThreads) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) sum = sum + l.sq[w][rr];
      sumsq_out[m * 16 + rr] = sum;
    }
    strix::barrier();
  }
}

__device__ __forceinline__ void norm_item(const Args& a, int s, int nb, float* rstd) {
  const int tid = threadIdx.x;
  const float* ss = buf_sumsq(a);
  for (int row = tid; row < a.t; row += kThreads) {
    float acc = 0.f;
#pragma unroll 12
    for (int b = 0; b < a.nblend; ++b) acc = acc + ss[((int64_t)s * a.nblend + b) * a.t + row];
    rstd[row] = row_rstd(acc, a.d, a.norm_eps);
  }
  strix::barrier();
  const int c0 = nb * kNormCols;
  const int cols = min(kNormCols, a.d - c0);
  const float* xs = buf_x(a) + (int64_t)s * a.t * a.d;
  const uint16_t* w = a.norm_w + s * a.w_stride_s;
  uint16_t* out = a.out + (int64_t)s * a.t * a.d;
  for (int i = tid; i < a.t * cols; i += kThreads) {
    const int row = i / cols, col = c0 + i % cols;
    const float y = (xs[(int64_t)row * a.d + col] * rstd[row]) * bf16_bits_to_f32(w[col]);
    out[(int64_t)row * a.d + col] = f32_to_bf16_rtne(y);
  }
}

#pragma clang fp contract(fast)

template <int kRowsCap, bool kHasPair, bool kHasRed>
__global__ __launch_bounds__(kThreads) void inkling_loop_blend_kernel(Args a) {
  __shared__ __attribute__((aligned(16))) Lds<kRowsCap> lds;
  __shared__ int ticket_s;
  int* ws = a.ws;
  if (threadIdx.x == 0) ticket_s = atomic_add_agent(ws + kWsTicket, 1);
  strix::barrier();
  int item = ticket_s;
  strix::barrier();
  for (;;) {
    if (item >= a.total_items) {
      // The last block out: every item is done (a block takes a ticket only
      // after finishing its item), so it resets the counters for the next call.
      if (threadIdx.x == 0 && atomic_add_agent(ws + kWsExit, 1) == (int)gridDim.x - 1) {
        for (int s = 0; s < a.s; ++s) {
          store_relaxed_agent(ws + kWsDownDone + s, 0);
          if constexpr (kHasPair) store_relaxed_agent(ws + kWsPairDone + s, 0);
          if constexpr (kHasRed) store_relaxed_agent(ws + kWsRedDone + s, 0);
          store_relaxed_agent(ws + kWsBlendDone + s, 0);
        }
        store_relaxed_agent(ws + kWsTicket, 0);
        store_relaxed_agent(ws + kWsExit, 0);
      }
      return;
    }
    int next = 0;
    if (threadIdx.x == 0) next = atomic_add_agent(ws + kWsTicket, 1);
    if (kHasPair && item < a.pair_items) {
      const int s = item / (2 * a.npair), j = item % (2 * a.npair);
      pair_item(a, s, j / a.npair, j % a.npair);
      release_block();
      if (threadIdx.x == 0) atomic_add_agent(ws + kWsPairDone + s, 1);
    } else if (item < a.pair_items + a.down_items) {
      const int j = item - a.pair_items;
      const int s = j / a.splits;
      down_item<kRowsCap, !kHasPair>(a, s, j % a.splits, lds.down, ws);
      release_block();
      if (threadIdx.x == 0) atomic_add_agent(ws + kWsDownDone + s, 1);
    } else if (kHasRed && item < a.pair_items + a.down_items + a.red_items) {
      const int j = item - a.pair_items - a.down_items;
      const int s = j / a.nred, rg = j % a.nred;
      if (threadIdx.x == 0) spin_until_at_least(ws + kWsDownDone + s, a.splits);
      acquire_block();
      reduce_item(a, s, rg);
      release_block();
      if (threadIdx.x == 0) atomic_add_agent(ws + kWsRedDone + s, 1);
    } else if (item < a.pair_items + a.down_items + a.red_items + a.blend_items) {
      const int j = item - a.pair_items - a.down_items - a.red_items;
      const int s = j / a.nblend, cb = j % a.nblend;
      bf16x16 gw[2], fw[2];
      blend_prefetch_up(a, s, cb, gw, fw);
      if (threadIdx.x == 0) {
        if constexpr (kHasRed)
          spin_until_at_least(ws + kWsRedDone + s, a.nred);
        else
          spin_until_at_least(ws + kWsDownDone + s, a.splits);
      }
      acquire_block();
      blend_item<kRowsCap, kHasRed>(a, s, cb, lds.blend, gw, fw);
      release_block();
      if (threadIdx.x == 0) atomic_add_agent(ws + kWsBlendDone + s, 1);
    } else {
      const int j = item - a.pair_items - a.down_items - a.red_items - a.blend_items;
      const int s = j / a.nnorm, nb = j % a.nnorm;
      if (threadIdx.x == 0) spin_until_at_least(ws + kWsBlendDone + s, a.nblend);
      acquire_block();
      norm_item(a, s, nb, lds.rstd);
    }
    strix::barrier();
    if (threadIdx.x == 0) ticket_s = next;
    strix::barrier();
    item = ticket_s;
  }
}

template <auto Kernel>
int blend_grid(int items) {
  static int per_cu = -1, cus = 0;
  if (per_cu < 0) {
    int dev = 0;
    (void)hipGetDevice(&dev);
    hipDeviceProp_t prop;
    (void)hipGetDeviceProperties(&prop, dev);
    cus = prop.multiProcessorCount;
    int blocks = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, reinterpret_cast<const void*>(Kernel), kThreads, 0) != hipSuccess ||
        blocks < 1)
      blocks = 1;
    per_cu = blocks;
  }
  return std::max(1, std::min(items, per_cu * cus));
}

template <int kRowsCap, bool kHasPair, bool kHasRed>
void launch_blend(const Args& a, int64_t grid) {
  constexpr auto kKern = &inkling_loop_blend_kernel<kRowsCap, kHasPair, kHasRed>;
  const int blocks =
      grid > 0 ? int(std::min<int64_t>(grid, a.total_items)) : blend_grid<kKern>(a.total_items);
  hipLaunchKernelGGL(kKern, dim3(blocks), dim3(kThreads), 0, at::hip::getCurrentHIPStream(), a);
}

constexpr uint32_t align256(int64_t n) {
  return uint32_t((n + 255) & ~int64_t(255));
}

}  // namespace

void inkling_loop_blend(torch::Tensor& out, torch::Tensor& ws, const torch::Tensor& dest,
                        const torch::Tensor& message, const torch::Tensor& down,
                        const torch::Tensor& up, const torch::Tensor& norm_w, double pair_eps,
                        double norm_eps, int64_t grid) {
  TORCH_CHECK(message.dim() == 3 && message.scalar_type() == at::kFloat && message.is_contiguous(),
              "message: contiguous fp32 (S, T, D)");
  const int64_t s = message.size(0), t = message.size(1), d = message.size(2);
  TORCH_CHECK(s >= 1 && s <= kMaxStreams && t >= 1 && t <= kMaxRows,
              "inkling_loop_blend: 1..64 streams, 1..64 tokens");
  TORCH_CHECK(d % kNormCols == 0 && d % kChunk == 0 && d <= kMaxD,
              "inkling_loop_blend: D % 256 == 0, D <= 2304");
  TORCH_CHECK(dest.scalar_type() == at::kFloat && dest.dim() == 3 && dest.size(0) == s &&
                  dest.size(1) == t && dest.size(2) == d && dest.stride(1) == d &&
                  dest.stride(2) == 1,
              "dest: fp32 (S, T, D), rows contiguous (stream stride free, 0 to broadcast)");
  TORCH_CHECK(down.scalar_type() == at::kBFloat16 && down.is_contiguous() && down.dim() == 3 &&
                  down.size(0) == s && down.size(1) == kRank && down.size(2) == 2 * d,
              "down: contiguous bf16 (S, 64, 2D)");
  TORCH_CHECK(up.scalar_type() == at::kBFloat16 && up.is_contiguous() && up.dim() == 3 &&
                  up.size(0) == s && up.size(1) == 2 * d && up.size(2) == kRank,
              "up: contiguous bf16 (S, 2D, 64)");
  TORCH_CHECK(norm_w.scalar_type() == at::kBFloat16 && norm_w.dim() == 2 && norm_w.size(0) == s &&
                  norm_w.size(1) == d && norm_w.stride(1) == 1,
              "norm_w: bf16 (S, D), columns contiguous");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                  out.sizes() == message.sizes(),
              "out: contiguous bf16 (S, T, D)");
  TORCH_CHECK(ws.scalar_type() == at::kInt && ws.is_contiguous() && ws.numel() >= kWsLoopInts,
              "ws: zeroed int32 [>= 512]");
  // 16-byte row loads.
  TORCH_CHECK(dest.stride(0) % 4 == 0 && reinterpret_cast<uintptr_t>(dest.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(message.data_ptr()) % 16 == 0,
              "dest / message: 16-byte aligned rows");
  const int splits = int(2 * d / kChunk);
  const int nblend = int(d / kBlendCols), nnorm = int(d / kNormCols);
  const int npair = t > kSelfNormRows ? int((t + kPairRows - 1) / kPairRows) : 0;
  const uint32_t sz_partial = align256(s * splits * t * kRank * 4);
  const uint32_t sz_x = align256(s * t * d * 4);
  const uint32_t sz_hidden = t > kNoReduceRows ? align256(s * t * kRank * 2) : 0;
  const uint32_t sz_sumsq = align256(s * nblend * t * 4);
  const uint32_t sz_pair_rstd = npair ? align256(s * 2 * t * 4) : 0;
  const int64_t total_bytes =
      int64_t(sz_partial) + sz_x + sz_hidden + sz_sumsq + sz_pair_rstd;
  auto scratch = torch::empty({total_bytes}, message.options().dtype(at::kByte));

  Args a{};
  a.dest = dest.data_ptr<float>();
  a.message = message.data_ptr<float>();
  a.down = reinterpret_cast<const uint16_t*>(down.data_ptr());
  a.up = reinterpret_cast<const uint16_t*>(up.data_ptr());
  a.norm_w = reinterpret_cast<const uint16_t*>(norm_w.data_ptr());
  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.scratch = reinterpret_cast<char*>(scratch.data_ptr());
  a.ws = ws.data_ptr<int>();
  a.off_x = sz_partial;
  a.off_hidden = sz_partial + sz_x;
  a.off_sumsq = sz_partial + sz_x + sz_hidden;
  a.off_pair_rstd = sz_partial + sz_x + sz_hidden + sz_sumsq;
  a.pair_eps = float(pair_eps);
  a.norm_eps = float(norm_eps);
  a.dest_stride_s = dest.stride(0);
  a.w_stride_s = norm_w.stride(0);
  a.s = int(s);
  a.t = int(t);
  a.d = int(d);
  a.splits = splits;
  a.nred = t <= kNoReduceRows ? 0 : int((t + kRedRows - 1) / kRedRows);
  a.nblend = nblend;
  a.nnorm = nnorm;
  a.npair = npair;
  a.pair_items = int(s) * 2 * npair;
  a.down_items = int(s) * splits;
  a.red_items = int(s) * a.nred;
  a.blend_items = int(s) * nblend;
  a.total_items = a.pair_items + a.down_items + a.red_items + a.blend_items + int(s) * nnorm;

  if (t <= kNoReduceRows)
    launch_blend<16, false, false>(a, grid);
  else if (t <= kSelfNormRows)
    launch_blend<16, false, true>(a, grid);
  else
    launch_blend<kMaxRows, true, true>(a, grid);
}

}  // namespace strix
