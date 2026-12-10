// SPDX-License-Identifier: GPL-3.0-only
// Hyper-connection mix: the input_mix_weight_up GEMM fused with hc_gate_mix,
//   y[m, c] = (1/4) sum_s sigmoid(bf16(a[m] . w[s * C + c])) * x[m, s * C + c]
// for hc_count = 4 streams of C columns. Unfused, the up GEMM writes the
// [M, 4C] gate (335 MB at 16k rows) and hc_gate_mix reads it straight back.
// Used by hc_up_gate_mix_bf16.hip (x given) and hc_prefill_mix.hip (NORM_X:
// x rebuilt from the combined streams and their per-row 1/rms).
//
// A block owns BM rows x BN columns of y and computes the matching BN columns
// of all four streams: wave (wm, s) holds rows wm*TM.. of stream s, so A
// fragments are shared by the four stream waves through LDS. K (the low rank)
// runs in 32-wide steps, which keeps the tile small enough for three blocks
// per CU. In the epilogue, s_buf is reused to stage rounded bf16 gates across
// passes of kEpiRows rows so all threads cooperatively issue coalesced uint4
// loads of x / nw / rrms and coalesced uint4 stores of y while summing streams
// in exact 0..3 order.
#pragma once

#include <cstdlib>

#include "../strix_common.h"

namespace strix {
namespace hc_ugm {

constexpr int kHC = 4;
constexpr int kBK = 32;
constexpr int kPitch = kBK + 8;

__device__ __forceinline__ bf16x16 load_frag_row_v2(const uint16_t* p) {
  const uint4 v0 = *reinterpret_cast<const uint4*>(p);
  const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
  const uint4 pair[2] = {v0, v1};
  return __builtin_bit_cast(bf16x16, pair);
}

__device__ __forceinline__ bf16x16 load_frag_v2(const uint16_t* base, int stride, int lane) {
  return load_frag_row_v2(base + (lane & 15) * stride);
}

// Fast sigmoid on hardware v_exp_f32 + v_rcp_f32 (~2 ULP fp32, invisible after
// bf16 rounding). Eliminates 16-32 IEEE fp32 divisions per thread per pass.
__device__ __forceinline__ float sigmoid_fast(float x) {
  return __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(x * -1.4426950408889634f));
}

// NORM_X: x holds the combined streams `out` (bf16), and the mixed value is
// the per-stream GemmaRMSNorm of it, bf16(t + t * nw) with t = out * rrms[m, s]
// (vLLM's _hc_combine_norm rounding), so the normed [M, 4C] never goes
// through memory. rrms: [M, 4] fp32; nw: [4C] bf16.
template <int BM, int BN, int WAVES_M, bool NORM_X>
__global__ __launch_bounds__(WAVES_M* kHC* kWave) void kernel(
    uint16_t* __restrict__ y, const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x,
    const float* __restrict__ rrms, const uint16_t* __restrict__ nw, int64_t rows,
    int k_dim, int cols, int64_t lda, int64_t ldw, int64_t ldx, int64_t ldy) {
  constexpr int kThreads = WAVES_M * kHC * kWave;
  constexpr int TM = BM / WAVES_M, FM = TM / 16, FN = BN / 16;
  constexpr int kChunksA = BM * kBK / 8, kChunksB = kHC * BN * kBK / 8;
  constexpr int kLoadsA = (kChunksA + kThreads - 1) / kThreads;
  constexpr int kLoadsB = (kChunksB + kThreads - 1) / kThreads;
  constexpr int kTileBytes = (BM + kHC * BN) * kPitch * 2;
  constexpr int kChunksN = BN / 8;
  // Stage rounded bf16 gates in s_g[kHC][kEpiRows][kGStride] inside s_buf.
  // For BN=32 (stride 16 dwords) and BN=64 (stride 40 dwords, padded +16 bf16),
  // both ds_load_b128 reads across 8-lane groups and half-wave ds_store_b16
  // writes are bank-conflict-free.
  constexpr int kGStride = (BN == 64) ? (BN + 16) : BN;
  constexpr int kEpiRows = (BM == 128 && BN == 32) ? 64 : 32;
  constexpr int kEpiBytes = kHC * kEpiRows * kGStride * 2;
  static_assert(BM % kEpiRows == 0 && kEpiRows % 16 == 0, "epilogue row tile");
  static_assert(BN % 16 == 0 && FN % 2 == 0 && kGStride % 8 == 0, "epilogue col tiling");
  static_assert(kEpiBytes <= kTileBytes, "epilogue gate tile reuses the A/B tiles");
  __shared__ __attribute__((aligned(16))) uint8_t s_buf[kTileBytes];
  uint16_t* s_a = reinterpret_cast<uint16_t*>(s_buf);
  uint16_t* s_b = s_a + BM * kPitch;  // [stream][BN] rows of w

  const int64_t m0 = int64_t(blockIdx.y) * BM;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, s = wave / WAVES_M;

  uint4 ra[kLoadsA], rb[kLoadsB];
  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      uint4 v = {};
      if (ch < kChunksA) {
        const int64_t m = m0 + ch / (kBK / 8);
        if (m < rows)
          v = *reinterpret_cast<const uint4*>(a + m * lda + k0 + (ch % (kBK / 8)) * 8);
      }
      ra[i] = v;
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      uint4 v = {};
      if (ch < kChunksB) {
        const int r = ch / (kBK / 8), st = r / BN, c = n0 + r % BN;
        if (c < cols)
          v = *reinterpret_cast<const uint4*>(w + int64_t(st * cols + c) * ldw + k0 +
                                              (ch % (kBK / 8)) * 8);
      }
      rb[i] = v;
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      if (ch < kChunksA)
        *reinterpret_cast<uint4*>(s_a + (ch / (kBK / 8)) * kPitch + (ch % (kBK / 8)) * 8) =
            ra[i];
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      if (ch < kChunksB)
        *reinterpret_cast<uint4*>(s_b + (ch / (kBK / 8)) * kPitch + (ch % (kBK / 8)) * 8) =
            rb[i];
    }
  };

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};
  load(0);
  store();
  barrier();
  for (int k0 = 0; k0 < k_dim; k0 += kBK) {
    const bool more = k0 + kBK < k_dim;
    if (more) load(k0 + kBK);
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      if constexpr (FM < FN) {
        bf16x16 fa[FM];
#pragma unroll
        for (int i = 0; i < FM; ++i)
          fa[i] = load_frag_v2(s_a + (wm * TM + i * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          const bf16x16 fb = load_frag_v2(s_b + (s * BN + j * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
          for (int i = 0; i < FM; ++i) acc[i][j] = wmma_bf16(fa[i], fb, acc[i][j]);
        }
      } else {
#pragma unroll
        for (int j0 = 0; j0 < FN; j0 += 2) {
          bf16x16 fb[2];
#pragma unroll
          for (int jj = 0; jj < 2; ++jj)
            fb[jj] = load_frag_v2(s_b + (s * BN + (j0 + jj) * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
          for (int i = 0; i < FM; ++i) {
            const bf16x16 fa = load_frag_v2(s_a + (wm * TM + i * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
            for (int jj = 0; jj < 2; ++jj)
              acc[i][j0 + jj] = wmma_bf16(fa, fb[jj], acc[i][j0 + jj]);
          }
        }
      }
    }
    barrier();
    if (more) {
      store();
      barrier();
    }
  }

  // Vectorized epilogue: reuse s_buf as s_g[kHC][kEpiRows][kGStride] in passes
  // of kEpiRows rows. Wave (wm, s) stages its rounded bf16 gates, then all
  // threads cooperatively load x (4 streams in flight together via uint4),
  // apply NORM_X + sigmoid in exact stream order 0..3, and store y via uint4.
  uint16_t* s_g = reinterpret_cast<uint16_t*>(s_buf);
  constexpr int kGStreamStride = kEpiRows * kGStride;
  constexpr int kEpiChunks = kEpiRows * kChunksN;
  const bool vec_ok = (cols % 8 == 0) && (ldx % 8 == 0) && (ldy % 8 == 0) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                      ((reinterpret_cast<uintptr_t>(y) & 15u) == 0) &&
                      (!NORM_X || (((reinterpret_cast<uintptr_t>(nw) & 15u) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(rrms) & 15u) == 0)));

#pragma unroll
  for (int r_base = 0; r_base < BM; r_base += kEpiRows) {
#pragma unroll
    for (int i = 0; i < FM; ++i) {
      const int row_block = wm * TM + i * 16;
      if (row_block >= r_base && row_block < r_base + kEpiRows) {
        const int r_off = row_block - r_base;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r_loc = r_off + acc_row(e, lane);
          uint16_t* dst = s_g + (s * kEpiRows + r_loc) * kGStride + acc_col(lane);
#pragma unroll
          for (int j = 0; j < FN; ++j)
            dst[j * 16] = static_cast<uint16_t>(round_bf16_hi(acc[i][j][e]) >> 16);
        }
      }
    }
    barrier();

#pragma unroll
    for (int ch = tid; ch < kEpiChunks; ch += kThreads) {
      const int r_loc = ch / kChunksN;
      const int c_loc = (ch % kChunksN) * 8;
      const int64_t m = m0 + r_base + r_loc;
      const int c = n0 + c_loc;
      if (m >= rows || c >= cols) continue;

      if (vec_ok) {
        // Load one stream at a time when NORM_X is on (keeps epilogue live
        // VGPRs below the 192-VGPR 2-WG/CU cliff while acc[FM][FN] is live
        // across r_base passes); prefetch all 4 streams when NORM_X is off.
        const uint16_t* x_row = x + m * ldx + c;
        const uint16_t* g_base = s_g + r_loc * kGStride + c_loc;
        [[maybe_unused]] uint4 xv4[kHC];
        if constexpr (!NORM_X) {
#pragma unroll
          for (int st = 0; st < kHC; ++st)
            xv4[st] = *reinterpret_cast<const uint4*>(x_row + int64_t(st) * cols);
        }
        float sum[8] = {};
#pragma unroll
        for (int st = 0; st < kHC; ++st) {
          const uint4 xv = NORM_X
                               ? *reinterpret_cast<const uint4*>(x_row + int64_t(st) * cols)
                               : xv4[st];
          const uint4 gv = *reinterpret_cast<const uint4*>(g_base + st * kGStreamStride);
          const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
          const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
          [[maybe_unused]] float rr = 0.f;
          [[maybe_unused]] uint32_t nww[4];
          if constexpr (NORM_X) {
            rr = rrms[m * kHC + st];
            const uint4 nwv = *reinterpret_cast<const uint4*>(nw + int64_t(st) * cols + c);
            nww[0] = nwv.x;
            nww[1] = nwv.y;
            nww[2] = nwv.z;
            nww[3] = nwv.w;
          }
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float x0 = bf16_lo(xw[q]);
            float x1 = bf16_hi(xw[q]);
            if constexpr (NORM_X) {
              const float t0 = x0 * rr;
              const float t1 = x1 * rr;
              x0 = __uint_as_float(round_bf16_hi(t0 + t0 * bf16_lo(nww[q])) & 0xffff0000u);
              x1 = __uint_as_float(round_bf16_hi(t1 + t1 * bf16_hi(nww[q])) & 0xffff0000u);
            }
            const float g0 = bf16_lo(gw[q]);
            const float g1 = bf16_hi(gw[q]);
            const float v0 = x0 / (1.f + __expf(-g0));
            const float v1 = x1 / (1.f + __expf(-g1));
            sum[2 * q] = (st == 0) ? v0 : (sum[2 * q] + v0);
            sum[2 * q + 1] = (st == 0) ? v1 : (sum[2 * q + 1] + v1);
          }
        }
        *reinterpret_cast<uint4*>(y + m * ldy + c) = make_uint4(
            pack_bf16x2(sum[0] * (1.f / kHC), sum[1] * (1.f / kHC)),
            pack_bf16x2(sum[2] * (1.f / kHC), sum[3] * (1.f / kHC)),
            pack_bf16x2(sum[4] * (1.f / kHC), sum[5] * (1.f / kHC)),
            pack_bf16x2(sum[6] * (1.f / kHC), sum[7] * (1.f / kHC)));
      } else {
        for (int q = 0; q < 8 && c + q < cols; ++q) {
          float acc_y = 0.f;
#pragma unroll
          for (int st = 0; st < kHC; ++st) {
            const float g = __uint_as_float(
                uint32_t(s_g[(st * kEpiRows + r_loc) * kGStride + c_loc + q]) << 16);
            float xv = __uint_as_float(
                uint32_t(x[m * ldx + int64_t(st) * cols + c + q]) << 16);
            if constexpr (NORM_X) {
              const float t = xv * rrms[m * kHC + st];
              const float wv =
                  __uint_as_float(uint32_t(nw[int64_t(st) * cols + c + q]) << 16);
              xv = __uint_as_float(round_bf16_hi(t + t * wv) & 0xffff0000u);
            }
            const float v = xv / (1.f + __expf(-g));
            acc_y = (st == 0) ? v : (acc_y + v);
          }
          y[m * ldy + c + q] =
              static_cast<uint16_t>(round_bf16_hi(acc_y * (1.f / kHC)) >> 16);
        }
      }
    }
    if (r_base + kEpiRows < BM) barrier();
  }
}

// High-throughput candidates (STRIX_HC_UGM_CFG=4..7), both NORM_X=false and NORM_X=true:
//   - Precomputed 32-bit byte offsets + wave-uniform SGPR base pointers.
//   - Clamped branch-free global loads on boundary blocks (zero divergence).
//   - Optional double-buffered LDS (DOUBLE_BUF=true: 1 barrier per K step).
//   - Fast sigmoid (v_exp_f32 + v_rcp_f32) fused with FMA across streams.
//   - 100%-utilized 1-chunk-per-thread epilogue (uint2 at 512 thr, uint4 at 256).
//   - Explicit amdgpu_waves_per_eu hint to keep VGPRs under occupancy cliffs.
template <int BM, int BN, int WAVES_M, int BK, bool DOUBLE_BUF, int WAVES_PER_EU,
          bool NORM_X = false>
__global__ __launch_bounds__(WAVES_M * kHC * kWave)
    __attribute__((amdgpu_waves_per_eu(WAVES_PER_EU))) void kernel_opt(
        uint16_t* __restrict__ y, const uint16_t* __restrict__ a,
        const uint16_t* __restrict__ w, const uint16_t* __restrict__ x,
        const float* __restrict__ rrms, const uint16_t* __restrict__ nw, int64_t rows,
        int k_dim, int cols, int64_t lda, int64_t ldw, int64_t ldx, int64_t ldy) {
  constexpr int kThreads = WAVES_M * kHC * kWave;
  constexpr int TM = BM / WAVES_M, FM = TM / 16, FN = BN / 16;
  constexpr int kPitch = BK + 8;
  constexpr int kBufElems = (BM + kHC * BN) * kPitch;
  constexpr int kBuffers = DOUBLE_BUF ? 2 : 1;
  constexpr int kTileBytes = kBuffers * kBufElems * 2;
  constexpr int kRowChunks = BK / 8;
  constexpr int kRowsPerWave = kWave / kRowChunks;
  constexpr int kRowsPerStep = kThreads / kRowChunks;
  constexpr int kChunksA = BM * kRowChunks;
  constexpr int kChunksB = kHC * BN * kRowChunks;
  constexpr int kLoadsA = (kChunksA + kThreads - 1) / kThreads;
  constexpr int kLoadsB = kChunksB / kThreads;
  constexpr bool kPartialA = (kChunksA < kThreads);
  constexpr int kStreamsPerStep = kRowsPerStep / BN;
  constexpr int kGStride = (BN == 64) ? (BN + 16) : BN;
  constexpr int kEpiRows = 32;
  constexpr int kEpiBytes = kHC * kEpiRows * kGStride * 2;
  constexpr int kEpiElems = (kEpiRows * BN) / kThreads;  // 4 (uint2) or 8 (uint4)
  constexpr int kEpiPairs = kEpiElems / 2;
  constexpr int kChunksN = BN / kEpiElems;
  constexpr int kNumPasses = BM / kEpiRows;
  constexpr int kPassesPerWM = TM / kEpiRows;
  constexpr int kFMPerPass = kEpiRows / 16;

  static_assert(BM % (WAVES_M * 16) == 0 && BN % 16 == 0 && FN % 2 == 0, "WMMA tiling");
  static_assert(BK % 16 == 0 && kPitch % 8 == 0, "K tiling");
  static_assert(kPartialA ? (kChunksA % kWave == 0) : (kChunksA % kThreads == 0),
                "A load tiling");
  static_assert(kChunksB % kThreads == 0 && kRowsPerStep % BN == 0 && BN % kRowsPerWave == 0,
                "B load tiling");
  static_assert(BM % kEpiRows == 0 && TM % kEpiRows == 0 && kEpiRows % 16 == 0,
                "epilogue row tiling");
  static_assert(kEpiElems == 4 || kEpiElems == 8, "epilogue vector width");
  static_assert(kEpiRows * kChunksN == kThreads, "one epilogue chunk per thread");
  static_assert(kEpiBytes <= kTileBytes, "epilogue gate tile reuses A/B tiles");

  __shared__ __attribute__((aligned(16))) uint8_t s_buf[kTileBytes];
  uint16_t* const s_base = reinterpret_cast<uint16_t*>(s_buf);

  const int64_t m0 = int64_t(blockIdx.y) * BM;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, s = wave / WAVES_M;

  const int col_k = (tid % kRowChunks) * 8;
  const int s_store_off = (tid / kRowChunks) * kPitch + col_k;
  const int lane_row_off = (lane & 15) * kPitch;
  const int sa_wave_off = wm * TM * kPitch + lane_row_off;
  const int sb_wave_off = s * BN * kPitch + lane_row_off;

  const uint16_t* const a_tile = a + m0 * lda;
  const bool full_m = (m0 + BM <= rows);
  const bool full_n = (int64_t(n0) + BN <= cols);
  [[maybe_unused]] const bool active_a = !kPartialA || (wave < kChunksA / kWave);

  uint32_t a_boff[kLoadsA] = {};
  bool valid_a[kLoadsA] = {};
  auto init_a = [&]() {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int r_a = (tid / kRowChunks) + i * kRowsPerStep;
      const int64_t m = m0 + r_a;
      valid_a[i] = (m < rows);
      const int r_safe = valid_a[i] ? r_a : static_cast<int>(rows - 1 - m0);
      a_boff[i] = static_cast<uint32_t>((int64_t(r_safe) * lda + col_k) * 2);
    }
  };
  if constexpr (kPartialA) {
    if (active_a) init_a();
  } else {
    init_a();
  }

  const int c_loc_b = (tid / kRowChunks) % BN;
  const bool valid_b = (n0 + c_loc_b < cols);
  const int c_safe_loc = valid_b ? c_loc_b : (cols - 1 - n0);
  const uint32_t w_boff = static_cast<uint32_t>((int64_t(c_safe_loc) * ldw + col_k) * 2);
  const int st_0 = wave / (BN / kRowsPerWave);
  const uint16_t* w_base[kLoadsB];
#pragma unroll
  for (int i = 0; i < kLoadsB; ++i) {
    const int st_i = st_0 + i * kStreamsPerStep;
    w_base[i] = w + (int64_t(st_i) * cols + n0) * ldw;
  }

  uint4 ra[kLoadsA] = {};
  uint4 rb[kLoadsB] = {};
  auto load_a_all = [&](int k0) {
    const uint8_t* const a_step = reinterpret_cast<const uint8_t*>(a_tile + k0);
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      uint4 v = *reinterpret_cast<const uint4*>(a_step + a_boff[i]);
      if (!full_m) {
        v.x = valid_a[i] ? v.x : 0u;
        v.y = valid_a[i] ? v.y : 0u;
        v.z = valid_a[i] ? v.z : 0u;
        v.w = valid_a[i] ? v.w : 0u;
      }
      ra[i] = v;
    }
  };
  auto load = [&](int k0) {
    if constexpr (kPartialA) {
      if (active_a) load_a_all(k0);
    } else {
      load_a_all(k0);
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const uint8_t* const w_step = reinterpret_cast<const uint8_t*>(w_base[i] + k0);
      uint4 v = *reinterpret_cast<const uint4*>(w_step + w_boff);
      if (!full_n) {
        v.x = valid_b ? v.x : 0u;
        v.y = valid_b ? v.y : 0u;
        v.z = valid_b ? v.z : 0u;
        v.w = valid_b ? v.w : 0u;
      }
      rb[i] = v;
    }
  };
  auto store = [&](int buf) {
    uint16_t* const sa_buf = s_base + buf * kBufElems;
    uint16_t* const sb_buf = sa_buf + BM * kPitch;
    if constexpr (kPartialA) {
      if (active_a) {
#pragma unroll
        for (int i = 0; i < kLoadsA; ++i)
          *reinterpret_cast<uint4*>(sa_buf + i * kRowsPerStep * kPitch + s_store_off) = ra[i];
      }
    } else {
#pragma unroll
      for (int i = 0; i < kLoadsA; ++i)
        *reinterpret_cast<uint4*>(sa_buf + i * kRowsPerStep * kPitch + s_store_off) = ra[i];
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i)
      *reinterpret_cast<uint4*>(sb_buf + i * kRowsPerStep * kPitch + s_store_off) = rb[i];
  };

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};

  auto compute = [&](int buf) {
    const uint16_t* const sa_buf = s_base + buf * kBufElems;
    const uint16_t* const sb_buf = sa_buf + BM * kPitch;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      if constexpr (FM < FN) {
        bf16x16 fa[FM];
#pragma unroll
        for (int i = 0; i < FM; ++i)
          fa[i] = load_frag_row_v2(sa_buf + sa_wave_off + i * 16 * kPitch + kk);
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          const bf16x16 fb = load_frag_row_v2(sb_buf + sb_wave_off + j * 16 * kPitch + kk);
#pragma unroll
          for (int i = 0; i < FM; ++i) acc[i][j] = wmma_bf16(fa[i], fb, acc[i][j]);
        }
      } else {
#pragma unroll
        for (int j0 = 0; j0 < FN; j0 += 2) {
          bf16x16 fb[2];
#pragma unroll
          for (int jj = 0; jj < 2; ++jj)
            fb[jj] = load_frag_row_v2(sb_buf + sb_wave_off + (j0 + jj) * 16 * kPitch + kk);
#pragma unroll
          for (int i = 0; i < FM; ++i) {
            const bf16x16 fa = load_frag_row_v2(sa_buf + sa_wave_off + i * 16 * kPitch + kk);
#pragma unroll
            for (int jj = 0; jj < 2; ++jj)
              acc[i][j0 + jj] = wmma_bf16(fa, fb[jj], acc[i][j0 + jj]);
          }
        }
      }
    }
  };

  if (k_dim > 0) {
    load(0);
    store(0);
    barrier();
    if constexpr (DOUBLE_BUF) {
      for (int k0 = 0; k0 < k_dim; k0 += 2 * BK) {
        const bool has_odd = (k0 + BK < k_dim);
        if (has_odd) load(k0 + BK);
        compute(0);
        if (has_odd) {
          store(1);
          barrier();
          const bool has_next = (k0 + 2 * BK < k_dim);
          if (has_next) load(k0 + 2 * BK);
          compute(1);
          if (has_next) {
            store(0);
            barrier();
          }
        }
      }
      barrier();
    } else {
      for (int k0 = 0; k0 < k_dim; k0 += BK) {
        const bool more = (k0 + BK < k_dim);
        if (more) load(k0 + BK);
        compute(0);
        barrier();
        if (more) {
          store(0);
          barrier();
        }
      }
    }
  }

  uint16_t* const s_g = reinterpret_cast<uint16_t*>(s_buf);
  constexpr int kGStreamStride = kEpiRows * kGStride;
  constexpr uintptr_t kVecAlignMask = static_cast<uintptr_t>(kEpiElems * 2 - 1);
  const bool vec_ok = (cols % kEpiElems == 0) && (ldx % kEpiElems == 0) &&
                      (ldy % kEpiElems == 0) &&
                      ((reinterpret_cast<uintptr_t>(x) & kVecAlignMask) == 0) &&
                      ((reinterpret_cast<uintptr_t>(y) & kVecAlignMask) == 0) &&
                      (!NORM_X || (((reinterpret_cast<uintptr_t>(nw) & kVecAlignMask) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(rrms) & 15u) == 0)));
  const int r_loc = tid / kChunksN;
  const int c_loc = (tid % kChunksN) * kEpiElems;
  const int c = n0 + c_loc;
  const uint16_t* const g_base = s_g + r_loc * kGStride + c_loc;

  [[maybe_unused]] uint2 nw2[kHC] = {};
  [[maybe_unused]] uint4 nw4[kHC] = {};
  if constexpr (NORM_X) {
    if (vec_ok && c < cols) {
#pragma unroll
      for (int st = 0; st < kHC; ++st) {
        const uint16_t* const nw_p = nw + int64_t(st) * cols + c;
        if constexpr (kEpiPairs == 2) {
          nw2[st] = *reinterpret_cast<const uint2*>(nw_p);
        } else {
          nw4[st] = *reinterpret_cast<const uint4*>(nw_p);
        }
      }
    }
  }

#pragma unroll
  for (int pass = 0; pass < kNumPasses; ++pass) {
    if (wm == pass / kPassesPerWM) {
      const int i_base = (pass % kPassesPerWM) * kFMPerPass;
#pragma unroll
      for (int ii = 0; ii < kFMPerPass; ++ii) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r_loc_w = ii * 16 + acc_row(e, lane);
          uint16_t* dst = s_g + (s * kEpiRows + r_loc_w) * kGStride + acc_col(lane);
#pragma unroll
          for (int j = 0; j < FN; ++j)
            dst[j * 16] = static_cast<uint16_t>(round_bf16_hi(acc[i_base + ii][j][e]) >> 16);
        }
      }
    }
    barrier();

    const int64_t m = m0 + pass * kEpiRows + r_loc;
    if (m < rows && c < cols) {
      if (vec_ok) {
        [[maybe_unused]] float rr[kHC] = {};
        if constexpr (NORM_X) {
          const float4 rr4 = *reinterpret_cast<const float4*>(rrms + m * kHC);
          rr[0] = rr4.x;
          rr[1] = rr4.y;
          rr[2] = rr4.z;
          rr[3] = rr4.w;
        }
        const uint16_t* const x_row = x + m * ldx + c;
        if constexpr (kEpiPairs == 2) {
          uint2 xv2[kHC];
#pragma unroll
          for (int st = 0; st < kHC; ++st)
            xv2[st] = *reinterpret_cast<const uint2*>(x_row + int64_t(st) * cols);
          float sum[4] = {};
#pragma unroll
          for (int st = 0; st < kHC; ++st) {
            const uint2 xv = xv2[st];
            const uint2 gv = *reinterpret_cast<const uint2*>(g_base + st * kGStreamStride);
            const uint32_t xw[2] = {xv.x, xv.y};
            const uint32_t gw[2] = {gv.x, gv.y};
            [[maybe_unused]] uint32_t nww[2] = {};
            if constexpr (NORM_X) {
              nww[0] = nw2[st].x;
              nww[1] = nw2[st].y;
            }
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              const float s0 = sigmoid_fast(bf16_lo(gw[q]));
              const float s1 = sigmoid_fast(bf16_hi(gw[q]));
              float x0 = bf16_lo(xw[q]);
              float x1 = bf16_hi(xw[q]);
              if constexpr (NORM_X) {
                const float t0 = x0 * rr[st];
                const float t1 = x1 * rr[st];
                x0 = __uint_as_float(round_bf16_hi(fmaf(t0, bf16_lo(nww[q]), t0)) & 0xffff0000u);
                x1 = __uint_as_float(round_bf16_hi(fmaf(t1, bf16_hi(nww[q]), t1)) & 0xffff0000u);
              }
              sum[2 * q] = (st == 0) ? (x0 * s0) : fmaf(x0, s0, sum[2 * q]);
              sum[2 * q + 1] = (st == 0) ? (x1 * s1) : fmaf(x1, s1, sum[2 * q + 1]);
            }
          }
          *reinterpret_cast<uint2*>(y + m * ldy + c) = make_uint2(
              pack_bf16x2(sum[0] * (1.f / kHC), sum[1] * (1.f / kHC)),
              pack_bf16x2(sum[2] * (1.f / kHC), sum[3] * (1.f / kHC)));
        } else {
          uint4 xv4[kHC];
#pragma unroll
          for (int st = 0; st < kHC; ++st)
            xv4[st] = *reinterpret_cast<const uint4*>(x_row + int64_t(st) * cols);
          float sum[8] = {};
#pragma unroll
          for (int st = 0; st < kHC; ++st) {
            const uint4 xv = xv4[st];
            const uint4 gv = *reinterpret_cast<const uint4*>(g_base + st * kGStreamStride);
            const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
            [[maybe_unused]] uint32_t nww[4] = {};
            if constexpr (NORM_X) {
              nww[0] = nw4[st].x;
              nww[1] = nw4[st].y;
              nww[2] = nw4[st].z;
              nww[3] = nw4[st].w;
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float s0 = sigmoid_fast(bf16_lo(gw[q]));
              const float s1 = sigmoid_fast(bf16_hi(gw[q]));
              float x0 = bf16_lo(xw[q]);
              float x1 = bf16_hi(xw[q]);
              if constexpr (NORM_X) {
                const float t0 = x0 * rr[st];
                const float t1 = x1 * rr[st];
                x0 = __uint_as_float(round_bf16_hi(fmaf(t0, bf16_lo(nww[q]), t0)) & 0xffff0000u);
                x1 = __uint_as_float(round_bf16_hi(fmaf(t1, bf16_hi(nww[q]), t1)) & 0xffff0000u);
              }
              sum[2 * q] = (st == 0) ? (x0 * s0) : fmaf(x0, s0, sum[2 * q]);
              sum[2 * q + 1] = (st == 0) ? (x1 * s1) : fmaf(x1, s1, sum[2 * q + 1]);
            }
          }
          *reinterpret_cast<uint4*>(y + m * ldy + c) = make_uint4(
              pack_bf16x2(sum[0] * (1.f / kHC), sum[1] * (1.f / kHC)),
              pack_bf16x2(sum[2] * (1.f / kHC), sum[3] * (1.f / kHC)),
              pack_bf16x2(sum[4] * (1.f / kHC), sum[5] * (1.f / kHC)),
              pack_bf16x2(sum[6] * (1.f / kHC), sum[7] * (1.f / kHC)));
        }
      } else {
        [[maybe_unused]] float rr[kHC] = {};
        if constexpr (NORM_X) {
#pragma unroll
          for (int st = 0; st < kHC; ++st) rr[st] = rrms[m * kHC + st];
        }
        for (int q = 0; q < kEpiElems && c + q < cols; ++q) {
          float acc_y = 0.f;
#pragma unroll
          for (int st = 0; st < kHC; ++st) {
            const float g = __uint_as_float(
                uint32_t(s_g[(st * kEpiRows + r_loc) * kGStride + c_loc + q]) << 16);
            float xv = __uint_as_float(
                uint32_t(x[m * ldx + int64_t(st) * cols + c + q]) << 16);
            if constexpr (NORM_X) {
              const float t = xv * rr[st];
              const float wv =
                  __uint_as_float(uint32_t(nw[int64_t(st) * cols + c + q]) << 16);
              xv = __uint_as_float(round_bf16_hi(fmaf(t, wv, t)) & 0xffff0000u);
            }
            const float sg = sigmoid_fast(g);
            acc_y = (st == 0) ? (xv * sg) : fmaf(xv, sg, acc_y);
          }
          y[m * ldy + c + q] =
              static_cast<uint16_t>(round_bf16_hi(acc_y * (1.f / kHC)) >> 16);
        }
      }
    }
    if (pass + 1 < kNumPasses) barrier();
  }
}

inline int ugm_cfg(int def) {
  const char* env = std::getenv("STRIX_HC_UGM_CFG");
  if (!env || !*env) return def;
  char* end = nullptr;
  const long v = std::strtol(env, &end, 10);
  if (end == env || v < 0 || v > 7) return def;
  return static_cast<int>(v);
}

template <int BM, int BN, bool NORM_X>
inline void launch_cfg(hipStream_t stream, uint16_t* y, const uint16_t* a, const uint16_t* w,
                       const uint16_t* x, const float* rrms, const uint16_t* nw, int64_t rows,
                       int k, int cols, int64_t lda, int64_t ldw, int64_t ldx, int64_t ldy) {
  constexpr int WM = 2;
  kernel<BM, BN, WM, NORM_X>
      <<<dim3((cols + BN - 1) / BN, (rows + BM - 1) / BM), WM * kHC * kWave, 0, stream>>>(
          y, a, w, x, rrms, nw, rows, k, cols, lda, ldw, ldx, ldy);
}

template <int BM, int BN, int WAVES_M, int BK, bool DOUBLE_BUF, int WAVES_PER_EU,
          bool NORM_X = false>
inline void launch_opt(hipStream_t stream, uint16_t* y, const uint16_t* a, const uint16_t* w,
                       const uint16_t* x, const float* rrms, const uint16_t* nw, int64_t rows,
                       int k, int cols, int64_t lda, int64_t ldw, int64_t ldx, int64_t ldy) {
  kernel_opt<BM, BN, WAVES_M, BK, DOUBLE_BUF, WAVES_PER_EU, NORM_X>
      <<<dim3((cols + BN - 1) / BN, (rows + BM - 1) / BM), WAVES_M * kHC * kWave, 0, stream>>>(
          y, a, w, x, rrms, nw, rows, k, cols, lda, ldw, ldx, ldy);
}

// STRIX_HC_UGM_CFG selects the tile and schedule:
//   Baselines (8 waves, WAVES_M=2, BK=32 single-buf; used by both NORM_X=false and true):
//   0: 128 x 32 (20.0 KiB LDS, 3 WGs/CU)
//   1: 128 x 64 (30.0 KiB LDS, 128 acc VGPRs, 2x A reuse)
//   2:  64 x 64 (25.0 KiB LDS, 64 acc VGPRs)
//   3:  64 x 32 (15.0 KiB LDS, 32 acc VGPRs)
//   Optimized candidates (fast sigmoid + precomputed 32-bit offsets + clamped loads):
//   4 (default): 128 x 64, WAVES_M=4 (16w, BK=32 single-buf, 30.0 KiB LDS, 64 acc VGPRs, uint2 epi, waves_per_eu=12)
//   5:            64 x 64, WAVES_M=2 ( 8w, BK=16 double-buf, 30.0 KiB LDS, 64 acc VGPRs, uint4 epi, waves_per_eu=8)
//   6:           128 x 64, WAVES_M=2 ( 8w, BK=32 single-buf, 30.0 KiB LDS, 128 acc VGPRs, uint4 epi, waves_per_eu=8)
//   7:           128 x 64, WAVES_M=4 (16w, BK=16 double-buf, 36.0 KiB LDS, 64 acc VGPRs, uint2 epi, waves_per_eu=12)
template <bool NORM_X>
inline void launch(hipStream_t stream, uint16_t* y, const uint16_t* a, const uint16_t* w,
                   const uint16_t* x, const float* rrms, const uint16_t* nw, int64_t rows,
                   int k, int cols, int64_t lda, int64_t ldw, int64_t ldx, int64_t ldy) {
  const int cfg = ugm_cfg(4);
  switch (cfg) {
    case 4:
      launch_opt<128, 64, 4, 32, false, 12, NORM_X>(stream, y, a, w, x, rrms, nw, rows, k, cols,
                                                    lda, ldw, ldx, ldy);
      return;
    case 5:
      launch_opt<64, 64, 2, 16, true, 8, NORM_X>(stream, y, a, w, x, rrms, nw, rows, k, cols,
                                                 lda, ldw, ldx, ldy);
      return;
    case 6:
      launch_opt<128, 64, 2, 32, false, 8, NORM_X>(stream, y, a, w, x, rrms, nw, rows, k, cols,
                                                   lda, ldw, ldx, ldy);
      return;
    case 7:
      launch_opt<128, 64, 4, 16, true, 12, NORM_X>(stream, y, a, w, x, rrms, nw, rows, k, cols,
                                                   lda, ldw, ldx, ldy);
      return;
    case 1:
      launch_cfg<128, 64, NORM_X>(stream, y, a, w, x, rrms, nw, rows, k, cols, lda, ldw, ldx, ldy);
      return;
    case 2:
      launch_cfg<64, 64, NORM_X>(stream, y, a, w, x, rrms, nw, rows, k, cols, lda, ldw, ldx, ldy);
      return;
    case 3:
      launch_cfg<64, 32, NORM_X>(stream, y, a, w, x, rrms, nw, rows, k, cols, lda, ldw, ldx, ldy);
      return;
    default:
      launch_cfg<128, 32, NORM_X>(stream, y, a, w, x, rrms, nw, rows, k, cols, lda, ldw, ldx, ldy);
      return;
  }
}

}  // namespace hc_ugm
}  // namespace strix
