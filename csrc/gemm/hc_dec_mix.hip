// SPDX-License-Identifier: GPL-3.0-only
// Qwen4-35B-A3B / Qwen3.8-Flash-Next hyper-connection combine_and_mix for
// decode (1-8 rows), on
// dense_w8's int8 copies of the HC weights, in two kernels (three at 7-8 rows) instead of five
// (hc_combine_norm, the down GEMV, hc_silu, the up GEMV, hc_gate_mix):
//
//   out   = bf16(res + block * 2 sigmoid(inj / 4))          [M, 4C]
//   xn    = bf16(rms_norm_per_stream(out) * (1 + w))        [M, 4C]
//   down  = bf16(xn . Wd^T)                                 [M, ND]
//   low   = bf16(silu(down[:, :L] / 4))                     [M, L]
//   gate  = bf16(low . Wu^T)                                [M, 4C]
//   y     = bf16((1/4) sum_s sigmoid(gate_s) * xn_s)        [M, C]
//
// with the rounding points of the unfused ops. Stage A (grid ND/16 x 4
// streams): every block takes 16 rows of Wd over one stream's xn, staged in
// LDS as fp16 (as the skinny GEMV does); the four streams' partial dots go to
// a [4, M, ND] fp32 workspace. At 1-6 rows each stage-A block combines and
// normalizes its stream itself; at 7-8 rows a stage N kernel (grid 4 streams
// x M rows) does that once and stage A reads its xn. Stage B (grid C / 32): every block sums the partials in
// stream order (bf16 down, then silu), and takes 32 output columns of y: the
// 4 x 32 rows of Wu that feed them, then the gate mix in stream order 0..3.
// Block 0 writes down (the next combine's injection is a column slice of it).
//
// Weights are uint8b128 (int8 + 128) with bf16 scales per 128 columns, rows
// padded to any stride (dense_w8's layout); Wu may have one scale per row
// instead (dense_w8's per-channel copy when L % 128 != 0: Flash-Next's 320).
// C a multiple of 512, L of 16. A final mixer (use_combine=False) is the same
// call with ND = L: its down has no injection rows.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <hip/hip_fp16.h>

#include "../strix_common.h"

namespace strix {
namespace {

#ifndef HC_SKIP_A
#define HC_SKIP_A 0  // timing builds only: launch stage B alone
#endif
#ifndef HC_SKIP_B
#define HC_SKIP_B 0  // timing builds only: launch stage A alone
#endif

constexpr int kHcStreams = 4;
constexpr int kHcThreads = 256;  // 8 waves
constexpr int kHcRowsA = 16;     // Wd rows per stage-A block (2 per wave)
constexpr int kHcColsB = 32;     // y columns per stage-B block (4 per wave)
constexpr int kHcGroup = 128;
// Rows up to which stage A combines in every block (one launch fewer); from 7
// rows that repeated combine costs more than stage N's launch (80 Qwen4 sites
// under a CUDA graph, us per site: 6 rows 48.4 against 50.3, 8 rows 68.6
// against 57.8).
constexpr int kHcCombMaxRows = 6;

typedef unsigned int hc_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 hc_load_nt(const void* p) {
  const hc_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const hc_u32x4*>(p));
  return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ float hc_bf16f(uint16_t v) {
  return __uint_as_float(uint32_t(v) << 16);
}
__device__ __forceinline__ uint16_t hc_bf16r(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}
__device__ __forceinline__ float hc_round(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}
// fp16(1152): 0x6400 | byte is fp16(1024 + byte); minus 1152 = byte - 128.
static constexpr uint32_t MAGIC = 0x64806480u;

// 8 uint8b128 bytes (two words) against 8 fp16 activations (four words).
__device__ __forceinline__ float hc_dot8(uint32_t q0, uint32_t q1, const uint32_t (&a)[4]) {
  const half2 bias = *reinterpret_cast<const half2*>(&MAGIC);
  uint32_t lo0 = 0x64006400u | (q0 & 0xFFu) | ((q0 << 8) & 0x00FF0000u);
  uint32_t hi0 = 0x64006400u | ((q0 >> 16) & 0xFFu) | ((q0 & 0xFF000000u) >> 8);
  uint32_t lo1 = 0x64006400u | (q1 & 0xFFu) | ((q1 << 8) & 0x00FF0000u);
  uint32_t hi1 = 0x64006400u | ((q1 >> 16) & 0xFFu) | ((q1 & 0xFF000000u) >> 8);
  half2 w0 = __hsub2(*reinterpret_cast<half2*>(&lo0), bias);
  half2 w1 = __hsub2(*reinterpret_cast<half2*>(&hi0), bias);
  half2 w2 = __hsub2(*reinterpret_cast<half2*>(&lo1), bias);
  half2 w3 = __hsub2(*reinterpret_cast<half2*>(&hi1), bias);
  float s = __builtin_amdgcn_fdot2(*reinterpret_cast<const half2*>(&a[0]), w0, 0.f, false);
  s = __builtin_amdgcn_fdot2(*reinterpret_cast<const half2*>(&a[1]), w1, s, false);
  s = __builtin_amdgcn_fdot2(*reinterpret_cast<const half2*>(&a[2]), w2, s, false);
  s = __builtin_amdgcn_fdot2(*reinterpret_cast<const half2*>(&a[3]), w3, s, false);
  return s;
}

__device__ __forceinline__ uint32_t hc_f16x2_of_bf16x2(uint32_t p) {
  const half lo = __float2half(bf16_lo(p)), hi = __float2half(bf16_hi(p));
  return uint32_t(__half_as_ushort(lo)) | (uint32_t(__half_as_ushort(hi)) << 16);
}

// The down dots of 2 Wd rows per wave over the stream's fp16 xn in LDS; the
// partials of stream s go to part[s, m, row].
template <int M>
__device__ __forceinline__ void hc_down_dots(float* __restrict__ part, const uint4 (&wq)[2][8],
                                             const uint16_t (&ws)[2][8], const uint32_t* s_x,
                                             int C, int ND, int npass, int row0, int s, int lane) {
  constexpr int kMaxPass = 8;
  float acc[M][2];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m][0] = acc[m][1] = 0.f;
#pragma unroll
  for (int p = 0; p < kMaxPass; ++p) {
    if (p < npass) {
      const int k = p * 512 + lane * 16;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 a0 = *reinterpret_cast<const uint4*>(&s_x[m * (C / 2) + k / 2]);
        const uint4 a1 = *reinterpret_cast<const uint4*>(&s_x[m * (C / 2) + k / 2 + 4]);
        const uint32_t x0[4] = {a0.x, a0.y, a0.z, a0.w}, x1[4] = {a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int y = 0; y < 2; ++y) {
          const float d = hc_dot8(wq[y][p].x, wq[y][p].y, x0) + hc_dot8(wq[y][p].z, wq[y][p].w, x1);
          acc[m][y] += d * hc_bf16f(ws[y][p]);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int y = 0; y < 2; ++y) {
      const float t = group_sum(acc[m][y]);
      const int r = row0 + y;
      if (lane == 0 && r < ND) part[(int64_t(s) * M + m) * ND + r] = t;
    }
}

// ---- stage A, combining (1-6 rows) -----------------------------------------
// Every block combines and normalizes its stream itself (the stream's RMS is
// in the block) instead of reading stage N's xn: one launch fewer, which
// pays at 1-6 rows; blocks of row group 0 write out and xn.
template <int M>
__global__ __launch_bounds__(kHcThreads) void hc_dec_down_comb_kernel(
    uint16_t* __restrict__ res_out, uint16_t* __restrict__ xn_out,
    float* __restrict__ part, const uint16_t* __restrict__ res,
    const uint16_t* __restrict__ blk, const uint16_t* __restrict__ inj,
    const uint16_t* __restrict__ norm_w, const uint8_t* __restrict__ wd,
    const uint16_t* __restrict__ wd_s, int C, int ND, int64_t ld_res, int64_t ld_blk,
    int64_t ld_inj, int64_t ld_ro, int64_t ld_xn, int64_t ld_wd, int64_t ld_wds, float eps) {
  extern __shared__ __attribute__((aligned(16))) uint32_t s_x[];  // [M][C/2] fp16x2
  __shared__ float s_red[M][kHcThreads / kWave];
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int s = blockIdx.y, col0 = s * C;
  const int npass = C / 512;
  const int row0 = blockIdx.x * kHcRowsA + wave * 2;

  constexpr int kMaxPass = 8;  // C <= 4096
  uint4 wq[2][kMaxPass];
  uint16_t ws[2][kMaxPass];
#pragma unroll
  for (int y = 0; y < 2; ++y) {
    const int r = min(row0 + y, ND - 1);
    const uint8_t* rp = wd + int64_t(r) * ld_wd + col0;
#pragma unroll
    for (int p = 0; p < kMaxPass; ++p) {
      if (p < npass) {
        const int k = p * 512 + lane * 16;
        wq[y][p] = hc_load_nt(rp + k);
        ws[y][p] = wd_s[int64_t(r) * ld_wds + (col0 + k) / kHcGroup];
      }
    }
  }

  const int c8 = C / 8;
  float ss[M], g[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    ss[m] = 0.f;
    const float v = hc_bf16f(inj[m * ld_inj + s]) * 0.25f;
    g[m] = 2.f / (1.f + __expf(-v));
  }
  const bool writer = blockIdx.x == 0;
  for (int i = tid; i < c8; i += kHcThreads) {
    uint4 rv[M], bv[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      rv[m] = *reinterpret_cast<const uint4*>(res + m * ld_res + col0 + i * 8);
      bv[m] = *reinterpret_cast<const uint4*>(blk + m * ld_blk + i * 8);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint32_t r4[4] = {rv[m].x, rv[m].y, rv[m].z, rv[m].w};
      const uint32_t b4[4] = {bv[m].x, bv[m].y, bv[m].z, bv[m].w};
      uint32_t o4[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float lo = hc_round(bf16_lo(r4[j]) + bf16_lo(b4[j]) * g[m]);
        const float hi = hc_round(bf16_hi(r4[j]) + bf16_hi(b4[j]) * g[m]);
        ss[m] += lo * lo + hi * hi;
        o4[j] = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
      }
      // out stays in LDS as bf16 until the RMS is known.
      *reinterpret_cast<uint4*>(&s_x[m * (C / 2) + i * 4]) = make_uint4(o4[0], o4[1], o4[2], o4[3]);
      if (writer)
        *reinterpret_cast<uint4*>(res_out + m * ld_ro + col0 + i * 8) =
            make_uint4(o4[0], o4[1], o4[2], o4[3]);
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const float t = group_sum(ss[m]);
    if (lane == 0) s_red[m][wave] = t;
  }
  strix::barrier();
  float rr[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < kHcThreads / kWave; ++w) t += s_red[m][w];
    rr[m] = rsqrtf(t / float(C) + eps);
  }
  // xn = bf16(out * rrms * (1 + w)) in place, as fp16 for the dot.
  for (int i = tid; i < c8; i += kHcThreads) {
    const uint4 wv = *reinterpret_cast<const uint4*>(norm_w + col0 + i * 8);
    const uint32_t w4[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int m = 0; m < M; ++m) {
      uint4* p = reinterpret_cast<uint4*>(&s_x[m * (C / 2) + i * 4]);
      const uint4 ov = *p;
      const uint32_t o4[4] = {ov.x, ov.y, ov.z, ov.w};
      uint32_t x4[4], h4[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float lo = bf16_lo(o4[j]) * rr[m];
        lo += lo * bf16_lo(w4[j]);
        float hi = bf16_hi(o4[j]) * rr[m];
        hi += hi * bf16_hi(w4[j]);
        x4[j] = pack_bf16x2(lo, hi);
        h4[j] = hc_f16x2_of_bf16x2(x4[j]);
      }
      if (writer)
        *reinterpret_cast<uint4*>(xn_out + m * ld_xn + col0 + i * 8) =
            make_uint4(x4[0], x4[1], x4[2], x4[3]);
      *p = make_uint4(h4[0], h4[1], h4[2], h4[3]);
    }
  }
  strix::barrier();
  hc_down_dots<M>(part, wq, ws, s_x, C, ND, npass, row0, s, lane);
}

// ---- stage N: combine + norm, once per (stream, row) ---------------------
// Thread t owns 8 columns at a time (C <= 4096: at most 2 per thread).
__global__ __launch_bounds__(kHcThreads) void hc_dec_norm_kernel(
    uint16_t* __restrict__ res_out, uint16_t* __restrict__ xn_out,
    const uint16_t* __restrict__ res, const uint16_t* __restrict__ blk,
    const uint16_t* __restrict__ inj, const uint16_t* __restrict__ norm_w, int C,
    int64_t ld_res, int64_t ld_blk, int64_t ld_inj, int64_t ld_ro, int64_t ld_xn, float eps) {
  __shared__ float s_red[kHcThreads / kWave];
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int s = blockIdx.x, m = blockIdx.y, col0 = s * C, c8 = C / 8;
  uint4 rv[2], bv[2], wv[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int i = tid + k * kHcThreads;
    if (i < c8) {
      rv[k] = *reinterpret_cast<const uint4*>(res + m * ld_res + col0 + i * 8);
      bv[k] = *reinterpret_cast<const uint4*>(blk + m * ld_blk + i * 8);
      wv[k] = *reinterpret_cast<const uint4*>(norm_w + col0 + i * 8);
    }
  }
  const float v = hc_bf16f(inj[m * ld_inj + s]) * 0.25f;
  const float g = 2.f / (1.f + __expf(-v));
  uint32_t o[2][4];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int i = tid + k * kHcThreads;
    if (i < c8) {
      const uint32_t r4[4] = {rv[k].x, rv[k].y, rv[k].z, rv[k].w};
      const uint32_t b4[4] = {bv[k].x, bv[k].y, bv[k].z, bv[k].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float lo = hc_round(bf16_lo(r4[j]) + bf16_lo(b4[j]) * g);
        const float hi = hc_round(bf16_hi(r4[j]) + bf16_hi(b4[j]) * g);
        ss += lo * lo + hi * hi;
        o[k][j] = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
      }
      *reinterpret_cast<uint4*>(res_out + m * ld_ro + col0 + i * 8) =
          make_uint4(o[k][0], o[k][1], o[k][2], o[k][3]);
    }
  }
  const float t = group_sum(ss);
  if (lane == 0) s_red[wave] = t;
  strix::barrier();
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < kHcThreads / kWave; ++w) tot += s_red[w];
  const float rr = rsqrtf(tot / float(C) + eps);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int i = tid + k * kHcThreads;
    if (i < c8) {
      const uint32_t w4[4] = {wv[k].x, wv[k].y, wv[k].z, wv[k].w};
      uint32_t x4[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float lo = bf16_lo(o[k][j]) * rr;
        lo += lo * bf16_lo(w4[j]);
        float hi = bf16_hi(o[k][j]) * rr;
        hi += hi * bf16_hi(w4[j]);
        x4[j] = pack_bf16x2(lo, hi);
      }
      *reinterpret_cast<uint4*>(xn_out + m * ld_xn + col0 + i * 8) =
          make_uint4(x4[0], x4[1], x4[2], x4[3]);
    }
  }
}

// ---- stage A: the down GEMV over one stream's xn --------------------------
template <int M>
__global__ __launch_bounds__(kHcThreads) void hc_dec_down_kernel(
    float* __restrict__ part, const uint16_t* __restrict__ xn, const uint8_t* __restrict__ wd,
    const uint16_t* __restrict__ wd_s, int C, int ND, int64_t ld_xn, int64_t ld_wd,
    int64_t ld_wds) {
  extern __shared__ __attribute__((aligned(16))) uint32_t s_x[];  // [M][C/2] fp16x2
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int s = blockIdx.y, col0 = s * C;
  const int npass = C / 512;
  const int row0 = blockIdx.x * kHcRowsA + wave * 2;

  // Weights first: 2 rows x npass passes of 16 bytes per lane.
  constexpr int kMaxPass = 8;  // C <= 4096
  uint4 wq[2][kMaxPass];
  uint16_t ws[2][kMaxPass];
#pragma unroll
  for (int y = 0; y < 2; ++y) {
    const int r = min(row0 + y, ND - 1);
    const uint8_t* rp = wd + int64_t(r) * ld_wd + col0;
#pragma unroll
    for (int p = 0; p < kMaxPass; ++p) {
      if (p < npass) {
        const int k = p * 512 + lane * 16;
        wq[y][p] = hc_load_nt(rp + k);
        ws[y][p] = wd_s[int64_t(r) * ld_wds + (col0 + k) / kHcGroup];
      }
    }
  }
  // xn of this stream (bf16, from stage N) -> fp16 in LDS, as the skinny GEMV stages it.
  const int c8 = C / 8;
  for (int i = tid; i < M * c8; i += kHcThreads) {
    const int m = i / c8, j = i - m * c8;
    const uint4 v = *reinterpret_cast<const uint4*>(xn + m * ld_xn + col0 + j * 8);
    *reinterpret_cast<uint4*>(&s_x[m * (C / 2) + j * 4]) =
        make_uint4(hc_f16x2_of_bf16x2(v.x), hc_f16x2_of_bf16x2(v.y), hc_f16x2_of_bf16x2(v.z),
                   hc_f16x2_of_bf16x2(v.w));
  }
  strix::barrier();

  hc_down_dots<M>(part, wq, ws, s_x, C, ND, npass, row0, s, lane);
}

// ---- stage B ---------------------------------------------------------------
template <int M>
__global__ __launch_bounds__(kHcThreads) void hc_dec_up_kernel(
    uint16_t* __restrict__ y, uint16_t* __restrict__ down_out,
    const float* __restrict__ part, const uint16_t* __restrict__ xn,
    const uint8_t* __restrict__ wu, const uint16_t* __restrict__ wu_s, int C, int L, int ND,
    int64_t ld_y, int64_t ld_down, int64_t ld_xn, int64_t ld_wu, int64_t ld_wus, int wus_shift) {
  extern __shared__ __attribute__((aligned(16))) uint32_t s_low[];  // [M][L/2] fp16x2
  __shared__ float s_gate[kHcThreads / kWave][M][16];
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int h0 = blockIdx.x * kHcColsB + wave * 4;
  const int half = lane / 16, seg = lane % 16;
  const int nseg = L / 16;  // 16-byte segments per Wu row (<= 16 handled per pass)

  // Wu rows first: row i (0..15) of this wave is stream i / 4, column h0 + i % 4;
  // load (i / 2) holds rows 2 (i / 2) and 2 (i / 2) + 1 in the two half-waves.
  constexpr int kMaxSegPasses = 2;  // L <= 512
  uint4 wq[8][kMaxSegPasses];
  uint16_t ws[8][kMaxSegPasses];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int ri = 2 * i + half;
    const int r = (ri / 4) * C + h0 + (ri % 4);
#pragma unroll
    for (int q = 0; q < kMaxSegPasses; ++q) {
      const int sg = q * 16 + seg;
      if (sg < nseg) {
        wq[i][q] = hc_load_nt(wu + int64_t(r) * ld_wu + sg * 16);
        ws[i][q] = wu_s[int64_t(r) * ld_wus + ((sg * 16) >> wus_shift)];
      }
    }
  }

  // The mix's xn values (written by stage A) early: lane (m, j) of a wave
  // mixes column h0 + j of row m.
  float xv[kHcStreams];
  if (lane < 4 * M) {
    const int m = lane / 4, h = h0 + lane % 4;
#pragma unroll
    for (int st = 0; st < kHcStreams; ++st) xv[st] = hc_bf16f(xn[m * ld_xn + int64_t(st) * C + h]);
  }

  // down = bf16(sum of the stream partials in order 0..3); low = bf16(silu).
  // All loads first (ND <= 544: at most kIt entries per thread).
  constexpr int kIt = (M * 544 + kHcThreads - 1) / kHcThreads;
  float pv[kIt][kHcStreams];
#pragma unroll
  for (int k = 0; k < kIt; ++k) {
    const int i = tid + k * kHcThreads;
    if (i < M * ND) {
      const int m = i / ND, r = i - m * ND;
#pragma unroll
      for (int st = 0; st < kHcStreams; ++st) pv[k][st] = part[(int64_t(st) * M + m) * ND + r];
    }
  }
#pragma unroll
  for (int k = 0; k < kIt; ++k) {
    const int i = tid + k * kHcThreads;
    if (i < M * ND) {
      const int m = i / ND, r = i - m * ND;
      float d = 0.f;
#pragma unroll
      for (int st = 0; st < kHcStreams; ++st) d += pv[k][st];
      const float db = hc_round(d);
      if (blockIdx.x == 0) down_out[m * ld_down + r] = hc_bf16r(db);
      if (r < L) {
        const float v = db * 0.25f;
        const float lo = hc_round(v / (1.f + __expf(-v)));
        reinterpret_cast<__half*>(s_low)[m * L + r] = __float2half(lo);
      }
    }
  }
  strix::barrier();

  float acc[8][M];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int m = 0; m < M; ++m) acc[i][m] = 0.f;
#pragma unroll
  for (int q = 0; q < kMaxSegPasses; ++q) {
    const int sg = q * 16 + seg;
    if (sg < nseg) {
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 a0 = *reinterpret_cast<const uint4*>(&s_low[m * (L / 2) + sg * 8]);
        const uint4 a1 = *reinterpret_cast<const uint4*>(&s_low[m * (L / 2) + sg * 8 + 4]);
        const uint32_t x0[4] = {a0.x, a0.y, a0.z, a0.w}, x1[4] = {a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float d = hc_dot8(wq[i][q].x, wq[i][q].y, x0) + hc_dot8(wq[i][q].z, wq[i][q].w, x1);
          acc[i][m] += d * hc_bf16f(ws[i][q]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float t = group_sum<16>(acc[i][m]);
      if (seg == 0) s_gate[wave][m][2 * i + half] = hc_round(t);
    }
  strix::barrier();
  // Lane (m, j) mixes column h0 + j of row m over the four streams in order.
  if (lane < 4 * M) {
    const int m = lane / 4, j = lane % 4, h = h0 + j;
    float a = 0.f;
#pragma unroll
    for (int st = 0; st < kHcStreams; ++st) {
      const float gv = s_gate[wave][m][st * 4 + j];
      a += xv[st] / (1.f + __expf(-gv));
    }
    y[m * ld_y + h] = hc_bf16r(a * (1.f / kHcStreams));
  }
}

}  // namespace

// res_out, xn_out: [M, 4C] bf16; down_out: [M, ND] bf16; y: [M, C] bf16;
// part: [4, M, ND] fp32 workspace. residual [M, 4C], block_output [M, C],
// injection [M, >= 4] (a column slice), norm_w [4C] bf16; wd [ND, >= 4C]
// uint8b128 with wd_s [ND, 4C / 128] bf16; wu [4C, >= L] with wu_s [4C, L / 128]
// (L = 128 x its columns), or wu [4C, L] with wu_s [4C] (one scale per row).
void hc_dec_mix(torch::Tensor& res_out, torch::Tensor& xn_out, torch::Tensor& down_out,
                torch::Tensor& y, torch::Tensor& part, const torch::Tensor& residual,
                const torch::Tensor& block_output, const torch::Tensor& injection,
                const torch::Tensor& norm_w, const torch::Tensor& wd,
                const torch::Tensor& wd_s, const torch::Tensor& wu,
                const torch::Tensor& wu_s, double eps) {
  const int64_t M = residual.size(0), D = residual.size(1);
  const bool wu_rows = wu_s.dim() == 1;  // one scale per Wu row
  const int64_t C = D / kHcStreams, ND = wd.size(0);
  const int64_t L = wu_rows ? wu.size(1) : wu_s.size(1) * kHcGroup;
  TORCH_CHECK(M >= 1 && M <= 8, "hc_dec_mix: 1-8 rows, got ", M);
  TORCH_CHECK(D % kHcStreams == 0 && C % 512 == 0 && C <= 4096, "hc_dec_mix: 4C with C % 512 == 0, C <= 4096");
  TORCH_CHECK(L % 16 == 0 && L > 0 && L <= 512 && L <= ND,
              "hc_dec_mix: low rank L % 16 == 0, <= 512, <= down rows");
  TORCH_CHECK(wu_rows ? wu_s.size(0) == D : (wu_s.dim() == 2 && wu_s.size(0) == D),
              "hc_dec_mix: wu_s [4C, L / 128] or [4C]");
  TORCH_CHECK(ND % kHcRowsA == 0 && ND <= 544, "hc_dec_mix: down rows % 16 == 0, <= 544");
  TORCH_CHECK(C % kHcColsB == 0, "hc_dec_mix: C % 32 == 0");
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{
           &res_out, &xn_out, &down_out, &y, &residual, &block_output, &injection, &norm_w,
           &wd_s, &wu_s})
    TORCH_CHECK(t->scalar_type() == at::kBFloat16 && t->stride(-1) == 1,
                "hc_dec_mix: bf16 tensors with unit inner stride");
  TORCH_CHECK(wd.scalar_type() == at::kByte && wu.scalar_type() == at::kByte &&
                  wd.stride(1) == 1 && wu.stride(1) == 1,
              "hc_dec_mix: uint8 weights");
  TORCH_CHECK(part.scalar_type() == at::kFloat && part.is_contiguous() &&
                  part.numel() >= kHcStreams * M * ND,
              "hc_dec_mix: fp32 workspace of 4 * M * ND");
  TORCH_CHECK(block_output.size(1) == C && wd.size(1) >= D && wd_s.size(1) == D / kHcGroup &&
                  wu.size(0) == D && wu.size(1) >= L && norm_w.numel() == D &&
                  injection.size(1) >= kHcStreams && y.size(1) == C && down_out.size(1) == ND,
              "hc_dec_mix: shapes");
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{
           &res_out, &xn_out, &residual, &block_output, &norm_w})
    TORCH_CHECK(t->data_ptr() != nullptr && (reinterpret_cast<uintptr_t>(t->data_ptr()) % 16) == 0 &&
                    (t->dim() == 1 || t->stride(0) % 8 == 0),
                "hc_dec_mix: 16-byte aligned rows");
  TORCH_CHECK(wd.stride(0) % 16 == 0 && wu.stride(0) % 16 == 0, "hc_dec_mix: 16-byte weight rows");
  auto stream = at::hip::getCurrentHIPStream();
  const size_t lds_a = size_t(M) * C * 2, lds_b = size_t(M) * L * 2;
  auto u16 = [](const torch::Tensor& t) { return reinterpret_cast<const uint16_t*>(t.data_ptr()); };
  auto o16 = [](torch::Tensor& t) { return reinterpret_cast<uint16_t*>(t.data_ptr()); };
#define HC_DEC_LAUNCH(_M)                                                                      \
  case _M:                                                                                     \
    if (HC_SKIP_A) {                                                                           \
    } else if (_M <= kHcCombMaxRows) {                                                         \
      hc_dec_down_comb_kernel<_M><<<dim3(ND / kHcRowsA, kHcStreams), kHcThreads, lds_a, stream>>>( \
          o16(res_out), o16(xn_out), part.data_ptr<float>(), u16(residual), u16(block_output), \
          u16(injection), u16(norm_w), wd.data_ptr<uint8_t>(), u16(wd_s), int(C), int(ND),     \
          residual.stride(0), block_output.stride(0), injection.stride(0), res_out.stride(0),  \
          xn_out.stride(0), wd.stride(0), wd_s.stride(0), float(eps));                         \
    } else {                                                                                   \
      hc_dec_norm_kernel<<<dim3(kHcStreams, _M), kHcThreads, 0, stream>>>(                     \
          o16(res_out), o16(xn_out), u16(residual), u16(block_output), u16(injection),         \
          u16(norm_w), int(C), residual.stride(0), block_output.stride(0), injection.stride(0), \
          res_out.stride(0), xn_out.stride(0), float(eps));                                    \
      hc_dec_down_kernel<_M><<<dim3(ND / kHcRowsA, kHcStreams), kHcThreads, lds_a, stream>>>(  \
          part.data_ptr<float>(), u16(xn_out), wd.data_ptr<uint8_t>(), u16(wd_s), int(C),      \
          int(ND), xn_out.stride(0), wd.stride(0), wd_s.stride(0));                            \
    }                                                                                          \
    if (!HC_SKIP_B) hc_dec_up_kernel<_M><<<dim3(C / kHcColsB), kHcThreads, lds_b, stream>>>(                   \
        o16(y), o16(down_out), part.data_ptr<float>(), u16(xn_out), wu.data_ptr<uint8_t>(),    \
        u16(wu_s), int(C), int(L), int(ND), y.stride(0), down_out.stride(0), xn_out.stride(0), \
        wu.stride(0), wu_rows ? 1 : wu_s.stride(0), wu_rows ? 30 : 7);                         \
    break;
  switch (M) {
    HC_DEC_LAUNCH(1)
    HC_DEC_LAUNCH(2)
    HC_DEC_LAUNCH(3)
    HC_DEC_LAUNCH(4)
    HC_DEC_LAUNCH(5)
    HC_DEC_LAUNCH(6)
    HC_DEC_LAUNCH(7)
    HC_DEC_LAUNCH(8)
  }
#undef HC_DEC_LAUNCH
}

}  // namespace strix
