// SPDX-License-Identifier: GPL-3.0-only
// Mistral Large 5 / NemoChonk sparse-indexer FP8 MQA logits (DeepGEMM's
// fp8_mqa_logits contract, the fork's fp8_mqa_logits_torch reference) on the
// block-flat e4m3 indexer K cache:
//   out[m, n] = -inf                                          n < ks[m] or n >= ke[m]
//             = sum_h w[m, h] * relu(q[m, h] . k[n] * s[n])   otherwise
// H query heads share the single MQA K cache, each with its own [M] weight
// row; the head's relu'd, scaled score is folded in before the sum, so a
// negative scale flips the score's sign before the relu, as the reference
// computes it (score * scale, then relu).
//
// One 256-thread block owns a 16 x 64 out tile: warp w holds rows 2w / 2w+1,
// lane l columns l / l+32, so each thread carries four logits. The K tile is
// staged transposed in LDS once for D <= 128 (per 128-d chunk otherwise) and
// every head reuses it; Q is staged per head only when its [BM] weight slice
// has a nonzero in it (NemoChonk-Nano pads H to 32 with 28 zero heads).
// Both fp8 operands are widened with mxfp8_gemv.hip's exact decode (value
// / 2^8 as bf16 pairs), so v_dot2_f32_bf16 returns dot / 2^16: k_scale is
// premultiplied by 2^16 when staged and the product is relu'd before the
// head weight folds it in, which reproduces relu(dot * scale) exactly (the
// 2^16 factors cancel in the one rounded multiply). A tile whose 64 keys
// miss every row's [ks, ke) window is filled with -inf and returns.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <math.h>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kBM = 16;   // rows per block
constexpr int kBN = 64;   // keys per block
constexpr int kThreads = 8 * kWave;
constexpr int kChunk = 128;  // D staged per step (kBN rows of K fill LDS once)
constexpr int kQP = 66;      // s_q pitch: +2 keeps the staged rows off banks

typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, b), c,
                                         false);
}

__device__ __forceinline__ uint32_t fp8_pair_half_bits(uint32_t q) {
  return ((q & 0x7Fu) << 7) | ((q & 0x80u) << 8) | ((q & 0x7F00u) << 15) |
         ((q & 0x8000u) << 16);
}

// Four e4m3 bytes -> two bf16 pairs (bytes 0, 1 in lo; 2, 3 in hi) holding
// value / 2^8, exact (subnormals included). Both q and k go through it, so a
// dot over the pairs is the true dot / 2^16; k_scale's 2^16 factor (staged)
// brings the product back in one multiply.
__device__ __forceinline__ void e4m3x4_bf16(uint32_t q, uint32_t& lo, uint32_t& hi) {
  const uint32_t l = fp8_pair_half_bits(q), h = fp8_pair_half_bits(q >> 16);
  const __half2 a = *reinterpret_cast<const __half2*>(&l);
  const __half2 b = *reinterpret_cast<const __half2*>(&h);
  lo = __builtin_amdgcn_perm(__float_as_uint(__half2float(a.y)),
                             __float_as_uint(__half2float(a.x)), 0x07060302u);
  hi = __builtin_amdgcn_perm(__float_as_uint(__half2float(b.y)),
                             __float_as_uint(__half2float(b.x)), 0x07060302u);
}

// Eight e4m3 bytes (one uint2, D % 8 == 0 keeps every row 8-byte aligned) ->
// four transposed K / straight Q bf16 pairs at pair base p.
__device__ __forceinline__ void e4m3x8_bf16(uint2 v, uint32_t* o) {
  e4m3x4_bf16(v.x, o[0], o[1]);
  e4m3x4_bf16(v.y, o[2], o[3]);
}

__device__ __forceinline__ bf16x16 load_frag_v2_mqa(const uint16_t* base,
                                                    int64_t ld, int lane) {
  typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
  const uint4* p = reinterpret_cast<const uint4*>(base + (lane % 16) * ld);
  const uint4 lo = p[0], hi = p[1];
  const u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  return __builtin_bit_cast(bf16x16, v);
}

// WMMA prefill/general kernel for D % 16 == 0. One block owns BM rows x BN
// keys; K [BN, dc] is decoded once into LDS when D <= kChunk and reused across
// all active heads (uniformly skipping zero-weight heads). Early causal skip
// fills masked tiles with -INFINITY using coalesced float4 stores.
template <int BM, int BN, int WAVES_M, int WAVES_N>
__global__ __launch_bounds__(WAVES_M * WAVES_N * kWave) void fp8_mqa_logits_wmma_kernel(
    float* __restrict__ out, const uint8_t* __restrict__ qp,
    const uint8_t* __restrict__ kp, const float* __restrict__ kscale,
    const float* __restrict__ wp, const int32_t* __restrict__ ks,
    const int32_t* __restrict__ ke, int M, int N, int H, int D) {
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kPitch = kChunk + 8;  // 136 uint16 = 272 B (16B aligned, bank-skewed)
  constexpr int kHChunk = 256;
  static_assert(FM >= 1 && FN >= 1 && TM % 16 == 0 && TN % 16 == 0);

  __shared__ __attribute__((aligned(16))) int s_ks[BM], s_ke[BM];
  __shared__ __attribute__((aligned(16))) float s_kscale[BN];
  __shared__ __attribute__((aligned(16))) uint16_t s_k[BN][kPitch];
  __shared__ __attribute__((aligned(16))) uint16_t s_q[BM][kPitch];
  __shared__ __attribute__((aligned(16))) float s_w[BM];
  __shared__ uint8_t s_h_active[kHChunk];
  __shared__ int s_active_h[kHChunk];
  __shared__ int s_n_active;

  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;
  const int rows = min(BM, M - m0), cols = min(BN, N - n0);

  for (int i = tid; i < BM; i += kThreads)
    if (i < rows) {
      s_ks[i] = ks[m0 + i];
      s_ke[i] = ke[m0 + i];
    }
  for (int i = tid; i < BN; i += kThreads)
    s_kscale[i] = n0 + i < N ? kscale[n0 + i] * 65536.0f : 0.0f;
  barrier();

  bool any_active = false;
  for (int i = 0; i < rows; ++i) {
    const int lo = max(s_ks[i], n0), hi = min(s_ke[i], n0 + cols);
    any_active = any_active || lo < hi;
  }
  if (!any_active) {
    if (cols == BN && (BN % 4) == 0 && (N % 4) == 0 &&
        (reinterpret_cast<uintptr_t>(out) & 15) == 0) {
      const float4 neg_inf = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
      constexpr int kVecCols = BN / 4;
      for (int g = tid; g < rows * kVecCols; g += kThreads) {
        const int r = g / kVecCols, c4 = g % kVecCols;
        *reinterpret_cast<float4*>(out + int64_t(m0 + r) * N + n0 + c4 * 4) = neg_inf;
      }
    } else {
      for (int g = tid; g < rows * cols; g += kThreads) {
        const int r = g / cols, c = g % cols;
        out[int64_t(m0 + r) * N + n0 + c] = -INFINITY;
      }
    }
    return;
  }

  auto stage_k = [&](int d0, int dc) {
    const int chunks = dc >> 3;
    for (int g = tid; g < BN * chunks; g += kThreads) {
      const int n = g / chunks, j = g % chunks;
      uint2 v = {};
      if (n0 + n < N)
        v = *reinterpret_cast<const uint2*>(kp + int64_t(n0 + n) * D + d0 + j * 8);
      uint32_t p[4];
      e4m3x8_bf16(v, p);
      *reinterpret_cast<uint4*>(&s_k[n][j * 8]) = make_uint4(p[0], p[1], p[2], p[3]);
    }
  };
  auto stage_q = [&](int h, int d0, int dc) {
    const int chunks = dc >> 3;
    for (int g = tid; g < BM * chunks; g += kThreads) {
      const int m = g / chunks, j = g % chunks;
      uint2 v = {};
      if (m0 + m < M)
        v = *reinterpret_cast<const uint2*>(
            qp + (int64_t(m0 + m) * H + h) * D + d0 + j * 8);
      uint32_t p[4];
      e4m3x8_bf16(v, p);
      *reinterpret_cast<uint4*>(&s_q[m][j * 8]) = make_uint4(p[0], p[1], p[2], p[3]);
    }
  };

  // Coalesced active-head scan: avoids strided reads + barrier per zero head
  // (NemoChonk pads H=32 with 28 zero heads).
  auto scan_active_heads = [&](int h0, int hc) {
    for (int i = tid; i < hc; i += kThreads) s_h_active[i] = 0;
    barrier();
    for (int g = tid; g < rows * hc; g += kThreads) {
      const int r = g / hc, lh = g % hc;
      if (wp[int64_t(m0 + r) * H + h0 + lh] != 0.0f) s_h_active[lh] = 1;
    }
    barrier();
    if (tid == 0) {
      int n = 0;
      for (int i = 0; i < hc; ++i)
        if (s_h_active[i]) s_active_h[n++] = i;
      s_n_active = n;
    }
    barrier();
  };

  bool k_staged = false;
  if (H <= kHChunk) {
    scan_active_heads(0, H);
    if (s_n_active > 0 && D <= kChunk) {
      stage_k(0, D);
      k_staged = true;
    }
  } else if (D <= kChunk) {
    stage_k(0, D);
    k_staged = true;
  }

  f32x8 logit[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) logit[i][j] = f32x8{};

  for (int h0 = 0; h0 < H; h0 += kHChunk) {
    const int hc = min(kHChunk, H - h0);
    if (H > kHChunk) scan_active_heads(h0, hc);
    const int n_act = s_n_active;
    for (int ah = 0; ah < n_act; ++ah) {
      const int h = h0 + s_active_h[ah];
      for (int i = tid; i < BM; i += kThreads)
        s_w[i] = i < rows ? wp[int64_t(m0 + i) * H + h] : 0.0f;
      // Publishes s_w (and the once-per-block K tile for ah == 0) and ends
      // the previous active head's s_q reads before stage_q overwrites them.
      barrier();

      f32x8 sc[FM][FN];
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) sc[i][j] = f32x8{};

      for (int d0 = 0; d0 < D; d0 += kChunk) {
        const int dc = min(kChunk, D - d0);
        if (!k_staged) stage_k(d0, dc);
        stage_q(h, d0, dc);
        barrier();
        for (int kk = 0; kk < dc; kk += 16) {
          bf16x16 fb[FN];
#pragma unroll
          for (int j = 0; j < FN; ++j)
            fb[j] = load_frag_v2_mqa(&s_k[wn * TN + j * 16][kk], kPitch, lane);
#pragma unroll
          for (int i = 0; i < FM; ++i) {
            const bf16x16 fa =
                load_frag_v2_mqa(&s_q[wm * TM + i * 16][kk], kPitch, lane);
#pragma unroll
            for (int j = 0; j < FN; ++j)
              sc[i][j] = wmma_bf16(fa, fb[j], sc[i][j]);
          }
        }
        if (!k_staged) barrier();
      }

#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = wm * TM + i * 16 + acc_row(e, lane);
          const float w_val = r < rows ? s_w[r] : 0.0f;
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const int c = wn * TN + j * 16 + acc_col(lane);
            logit[i][j][e] += fmaxf(sc[i][j][e] * s_kscale[c], 0.0f) * w_val;
          }
        }
    }
  }

#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = wm * TM + i * 16 + acc_row(e, lane);
      if (r >= rows) continue;
      const int r_ks = s_ks[r], r_ke = s_ke[r];
      float* orow = out + int64_t(m0 + r) * N + n0;
#pragma unroll
      for (int j = 0; j < FN; ++j) {
        const int c = wn * TN + j * 16 + acc_col(lane);
        if (c < cols)
          orow[c] = (n0 + c >= r_ks && n0 + c < r_ke) ? logit[i][j][e] : -INFINITY;
      }
    }
}

// High-density WMMA kernel for D == 128 prefill:
// BM=128, BN=128, WAVES=4x2, BK=32 (FM=2, FN=4 = 8 WMMAs/step), ~29.9 KiB LDS
// (<= 32 KiB), float4 coalesced stores via aliased 32x128 s_out buffer.
__global__ __launch_bounds__(256) void fp8_mqa_logits_wmma_d128_128x128_kernel(
    float* __restrict__ out, const uint8_t* __restrict__ qp,
    const uint8_t* __restrict__ kp, const float* __restrict__ kscale,
    const float* __restrict__ wp, const int32_t* __restrict__ ks,
    const int32_t* __restrict__ ke, int M, int N, int H) {
  constexpr int BM = 128, BN = 128, WAVES_M = 4, WAVES_N = 2;
  constexpr int BK = 32, kPitch = BK + 8;  // 40 uint16 = 80 B (16B aligned)
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int kHChunk = 256;
  constexpr int D = 128;

  union SharedPool {
    uint16_t s_k[BN][kPitch];
    float s_out[32][BN];
  };
  __shared__ __attribute__((aligned(16))) SharedPool pool;
  __shared__ __attribute__((aligned(16))) uint16_t s_q[BM][kPitch];
  __shared__ __attribute__((aligned(16))) int s_ks[BM], s_ke[BM];
  __shared__ __attribute__((aligned(16))) float s_kscale[BN];
  __shared__ __attribute__((aligned(16))) float s_w[BM];
  __shared__ uint8_t s_h_active[kHChunk];
  __shared__ int s_active_h[kHChunk];
  __shared__ int s_n_active;

  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;
  const int rows = min(BM, M - m0), cols = min(BN, N - n0);
  const bool vec_out = (cols == BN) && ((N & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(out) & 15) == 0);

  for (int i = tid; i < BM; i += kThreads)
    if (i < rows) {
      s_ks[i] = ks[m0 + i];
      s_ke[i] = ke[m0 + i];
    }
  for (int i = tid; i < BN; i += kThreads)
    s_kscale[i] = n0 + i < N ? kscale[n0 + i] * 65536.0f : 0.0f;
  barrier();

  bool any_active = false;
  for (int i = 0; i < rows; ++i) {
    const int lo = max(s_ks[i], n0), hi = min(s_ke[i], n0 + cols);
    any_active = any_active || lo < hi;
  }
  if (!any_active) {
    if (vec_out) {
      const float4 neg_inf = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
      constexpr int kVecCols = BN / 4;
      for (int g = tid; g < rows * kVecCols; g += kThreads) {
        const int r = g / kVecCols, c4 = g % kVecCols;
        *reinterpret_cast<float4*>(out + int64_t(m0 + r) * N + n0 + c4 * 4) = neg_inf;
      }
    } else {
      for (int g = tid; g < rows * cols; g += kThreads) {
        const int r = g / cols, c = g % cols;
        out[int64_t(m0 + r) * N + n0 + c] = -INFINITY;
      }
    }
    return;
  }

  auto stage_k = [&](int d0) {
    constexpr int kChunks = BK >> 3;  // 4 uint2 per row
    for (int g = tid; g < BN * kChunks; g += kThreads) {
      const int n = g / kChunks, j = g % kChunks;
      uint2 v = {};
      if (n0 + n < N)
        v = *reinterpret_cast<const uint2*>(kp + int64_t(n0 + n) * D + d0 + j * 8);
      uint32_t p[4];
      e4m3x8_bf16(v, p);
      *reinterpret_cast<uint4*>(&pool.s_k[n][j * 8]) = make_uint4(p[0], p[1], p[2], p[3]);
    }
  };
  auto stage_q = [&](int h, int d0) {
    constexpr int kChunks = BK >> 3;
    for (int g = tid; g < BM * kChunks; g += kThreads) {
      const int m = g / kChunks, j = g % kChunks;
      uint2 v = {};
      if (m0 + m < M)
        v = *reinterpret_cast<const uint2*>(
            qp + (int64_t(m0 + m) * H + h) * D + d0 + j * 8);
      uint32_t p[4];
      e4m3x8_bf16(v, p);
      *reinterpret_cast<uint4*>(&s_q[m][j * 8]) = make_uint4(p[0], p[1], p[2], p[3]);
    }
  };
  auto scan_active_heads = [&](int h0, int hc) {
    for (int i = tid; i < hc; i += kThreads) s_h_active[i] = 0;
    barrier();
    for (int g = tid; g < rows * hc; g += kThreads) {
      const int r = g / hc, lh = g % hc;
      if (wp[int64_t(m0 + r) * H + h0 + lh] != 0.0f) s_h_active[lh] = 1;
    }
    barrier();
    if (tid == 0) {
      int n = 0;
      for (int i = 0; i < hc; ++i)
        if (s_h_active[i]) s_active_h[n++] = i;
      s_n_active = n;
    }
    barrier();
  };

  f32x8 logit[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) logit[i][j] = f32x8{};

  for (int h0 = 0; h0 < H; h0 += kHChunk) {
    const int hc = min(kHChunk, H - h0);
    scan_active_heads(h0, hc);
    const int n_act = s_n_active;
    for (int ah = 0; ah < n_act; ++ah) {
      const int h = h0 + s_active_h[ah];
      for (int i = tid; i < BM; i += kThreads)
        s_w[i] = i < rows ? wp[int64_t(m0 + i) * H + h] : 0.0f;
      barrier();
      f32x8 sc[FM][FN];
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) sc[i][j] = f32x8{};
#pragma unroll
      for (int d0 = 0; d0 < D; d0 += BK) {
        stage_k(d0);
        stage_q(h, d0);
        barrier();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
          bf16x16 fb[FN];
#pragma unroll
          for (int j = 0; j < FN; ++j)
            fb[j] = load_frag_v2_mqa(&pool.s_k[wn * TN + j * 16][kk], kPitch, lane);
#pragma unroll
          for (int i = 0; i < FM; ++i) {
            const bf16x16 fa =
                load_frag_v2_mqa(&s_q[wm * TM + i * 16][kk], kPitch, lane);
#pragma unroll
            for (int j = 0; j < FN; ++j)
              sc[i][j] = wmma_bf16(fa, fb[j], sc[i][j]);
          }
        }
        barrier();
      }
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = wm * TM + i * 16 + acc_row(e, lane);
          const float w_val = r < rows ? s_w[r] : 0.0f;
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const int c = wn * TN + j * 16 + acc_col(lane);
            logit[i][j][e] += fmaxf(sc[i][j][e] * s_kscale[c], 0.0f) * w_val;
          }
        }
    }
  }

  if (vec_out) {
#pragma unroll
    for (int slice = 0; slice < WAVES_M; ++slice) {
      const int row_base = slice * 32;
      if (row_base >= rows) break;
      const int slice_rows = min(32, rows - row_base);
      if (wm == slice) {
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int r = i * 16 + acc_row(e, lane);
            if (r >= slice_rows) continue;
            const int r_ks = s_ks[row_base + r], r_ke = s_ke[row_base + r];
#pragma unroll
            for (int j = 0; j < FN; ++j) {
              const int c = wn * TN + j * 16 + acc_col(lane);
              pool.s_out[r][c] = (n0 + c >= r_ks && n0 + c < r_ke)
                                     ? logit[i][j][e]
                                     : -INFINITY;
            }
          }
      }
      barrier();
      constexpr int kVecCols = BN / 4;
      for (int g = tid; g < slice_rows * kVecCols; g += kThreads) {
        const int r = g / kVecCols, c4 = g % kVecCols;
        *reinterpret_cast<float4*>(out + int64_t(m0 + row_base + r) * N + n0 + c4 * 4) =
            *reinterpret_cast<const float4*>(&pool.s_out[r][c4 * 4]);
      }
      barrier();
    }
  } else {
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = wm * TM + i * 16 + acc_row(e, lane);
        if (r >= rows) continue;
        const int r_ks = s_ks[r], r_ke = s_ke[r];
        float* orow = out + int64_t(m0 + r) * N + n0;
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          const int c = wn * TN + j * 16 + acc_col(lane);
          if (c < cols)
            orow[c] = (n0 + c >= r_ks && n0 + c < r_ke) ? logit[i][j][e] : -INFINITY;
        }
      }
  }
}

__global__ __launch_bounds__(kThreads) void fp8_mqa_logits_kernel(
    float* __restrict__ out, const uint8_t* __restrict__ qp,
    const uint8_t* __restrict__ kp, const float* __restrict__ kscale,
    const float* __restrict__ wp, const int32_t* __restrict__ ks,
    const int32_t* __restrict__ ke, int M, int N, int H, int D) {
  __shared__ __attribute__((aligned(16))) int s_ks[kBM], s_ke[kBM];
  __shared__ __attribute__((aligned(16))) float s_kscale[kBN];
  __shared__ __attribute__((aligned(16))) uint32_t s_k[kChunk / 2][kBN];
  __shared__ __attribute__((aligned(16))) uint32_t s_q[kBM][kQP];
  __shared__ __attribute__((aligned(16))) float s_w[kBM];

  const int m0 = blockIdx.y * kBM, n0 = blockIdx.x * kBN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int m_a = wave * 2, m_b = m_a + 1;    // this warp's rows
  const int n_a = lane, n_b = lane + kWave;   // this lane's columns
  const int rows = min(kBM, M - m0), cols = min(kBN, N - n0);

  for (int i = tid; i < kBM; i += kThreads)
    if (i < rows) {
      s_ks[i] = ks[m0 + i];
      s_ke[i] = ke[m0 + i];
    }
  for (int i = tid; i < kBN; i += kThreads)
    s_kscale[i] = n0 + i < N ? kscale[n0 + i] * 65536.0f : 0.0f;
  barrier();

  // No row's [ks, ke) window reaches this tile: every cell is -inf. The scan
  // is over LDS words every thread reads the same way, so the early return
  // is uniform.
  bool any_active = false;
  for (int i = 0; i < rows; ++i) {
    const int lo = max(s_ks[i], n0), hi = min(s_ke[i], min(n0 + kBN, N));
    any_active = any_active || lo < hi;
  }
  if (!any_active) {
    if (m_a < rows && n_a < cols) out[int64_t(m0 + m_a) * N + n0 + n_a] = -INFINITY;
    if (m_a < rows && n_b < cols) out[int64_t(m0 + m_a) * N + n0 + n_b] = -INFINITY;
    if (m_b < rows && n_a < cols) out[int64_t(m0 + m_b) * N + n0 + n_a] = -INFINITY;
    if (m_b < rows && n_b < cols) out[int64_t(m0 + m_b) * N + n0 + n_b] = -INFINITY;
    return;
  }

  // K rows [n0, n0 + 64), D range [d0, d0 + dc): eight e4m3 bytes per thread
  // step, decoded and written transposed at s_k[pair][n]; rows past N stage
  // zeros (their scores are never stored).
  auto stage_k = [&](int d0, int dc) {
    const int chunks = dc >> 3;
    for (int g = tid; g < kBN * chunks; g += kThreads) {
      const int n = g / chunks, j = g % chunks;
      uint2 v = {};
      if (n0 + n < N)
        v = *reinterpret_cast<const uint2*>(kp + int64_t(n0 + n) * D + d0 + j * 8);
      uint32_t p[4];
      e4m3x8_bf16(v, p);
      s_k[j * 4][n] = p[0];
      s_k[j * 4 + 1][n] = p[1];
      s_k[j * 4 + 2][n] = p[2];
      s_k[j * 4 + 3][n] = p[3];
    }
  };
  // Head h's Q rows [m0, m0 + 16), same decode into the padded s_q.
  auto stage_q = [&](int h, int d0, int dc) {
    const int chunks = dc >> 3;
    for (int g = tid; g < kBM * chunks; g += kThreads) {
      const int m = g / chunks, j = g % chunks;
      uint2 v = {};
      if (m0 + m < M)
        v = *reinterpret_cast<const uint2*>(qp + (int64_t(m0 + m) * H + h) * D + d0 + j * 8);
      uint32_t p[4];
      e4m3x8_bf16(v, p);
      s_q[m][j * 4] = p[0];
      s_q[m][j * 4 + 1] = p[1];
      s_q[m][j * 4 + 2] = p[2];
      s_q[m][j * 4 + 3] = p[3];
    }
  };

  if (D <= kChunk) stage_k(0, D);
  float logit_aa = 0.f, logit_ab = 0.f, logit_ba = 0.f, logit_bb = 0.f;
  for (int h = 0; h < H; ++h) {
    if (tid < kBM)
      s_w[tid] = m0 + tid < M ? wp[int64_t(m0 + tid) * H + h] : 0.0f;
    // Publishes s_w (and the once-per-block K tile for h == 0) and ends the
    // previous head's s_q reads before the next stage_q overwrites them.
    barrier();
    // A head whose whole [BM] weight slice is zero adds nothing (every
    // thread reads the same LDS words, so the skip is uniform and no barrier
    // sits inside it).
    bool any_w = false;
    for (int i = 0; i < kBM; ++i) any_w = any_w || s_w[i] != 0.0f;
    if (!any_w) continue;

    float aa = 0.f, ab = 0.f, ba = 0.f, bb = 0.f;
    for (int d0 = 0; d0 < D; d0 += kChunk) {
      const int dc = min(kChunk, D - d0);
      if (D > kChunk) stage_k(d0, dc);
      stage_q(h, d0, dc);
      barrier();
      for (int p = 0, np = dc >> 1; p < np; ++p) {
        const uint32_t qa = s_q[m_a][p], qb = s_q[m_b][p];
        const uint32_t ka = s_k[p][n_a], kb = s_k[p][n_b];
        aa = dot2_bf16(qa, ka, aa);
        ab = dot2_bf16(qa, kb, ab);
        ba = dot2_bf16(qb, ka, ba);
        bb = dot2_bf16(qb, kb, bb);
      }
      barrier();
    }
    // relu(dot * k_scale) exactly (the 2^16 decode factors cancel in the one
    // rounded multiply), then the head weight, then the sum over heads.
    logit_aa += fmaxf(aa * s_kscale[n_a], 0.f) * s_w[m_a];
    logit_ab += fmaxf(ab * s_kscale[n_b], 0.f) * s_w[m_a];
    logit_ba += fmaxf(ba * s_kscale[n_a], 0.f) * s_w[m_b];
    logit_bb += fmaxf(bb * s_kscale[n_b], 0.f) * s_w[m_b];
  }

  auto store = [&](int m, int n, float logit) {
    if (m < rows && n < cols)
      out[int64_t(m0 + m) * N + n0 + n] =
          n0 + n >= s_ks[m] && n0 + n < s_ke[m] ? logit : -INFINITY;
  };
  store(m_a, n_a, logit_aa);
  store(m_a, n_b, logit_ab);
  store(m_b, n_a, logit_ba);
  store(m_b, n_b, logit_bb);
}

}  // namespace

// out: fp32 [M, N]; q: float8_e4m3fn [M, H, D]; k: float8_e4m3fn [N, D];
// k_scale: fp32 [N] or [N, 1] (per-KV-token); weights: fp32 [M, H];
// cu_seqlen_ks / cu_seqlen_ke: int32 [M]. out[m, n] is -INFINITY outside
// [cu_seqlen_ks[m], cu_seqlen_ke[m]) and the weighted head sum of
// relu(q[m, h] . k[n] * k_scale[n]) inside it. CUDA-graph safe: one launch,
// no allocation, no sync.
void fp8_mqa_logits(torch::Tensor& out, const torch::Tensor& q,
                    const torch::Tensor& k, const torch::Tensor& k_scale,
                    const torch::Tensor& weights, const torch::Tensor& cu_seqlen_ks,
                    const torch::Tensor& cu_seqlen_ke) {
  TORCH_CHECK(out.scalar_type() == at::kFloat && out.dim() == 2 &&
                  out.is_contiguous() && out.is_cuda(),
              "fp8_mqa_logits: out must be fp32 [M, N], contiguous, CUDA");
  TORCH_CHECK(q.scalar_type() == at::kFloat8_e4m3fn && q.dim() == 3 &&
                  q.is_contiguous() && q.is_cuda(),
              "fp8_mqa_logits: q must be float8_e4m3fn [M, H, D], contiguous, CUDA");
  TORCH_CHECK(k.scalar_type() == at::kFloat8_e4m3fn && k.dim() == 2 &&
                  k.is_contiguous() && k.is_cuda(),
              "fp8_mqa_logits: k must be float8_e4m3fn [N, D], contiguous, CUDA");
  TORCH_CHECK(k_scale.scalar_type() == at::kFloat && k_scale.is_contiguous() &&
                  k_scale.is_cuda() && k_scale.numel() == k.size(0) &&
                  (k_scale.dim() == 1 ||
                   (k_scale.dim() == 2 && k_scale.size(1) == 1)),
              "fp8_mqa_logits: k_scale must be fp32 [N] or [N, 1], contiguous, CUDA, ",
              "with numel == N");
  TORCH_CHECK(weights.scalar_type() == at::kFloat && weights.dim() == 2 &&
                  weights.is_contiguous() && weights.is_cuda(),
              "fp8_mqa_logits: weights must be fp32 [M, H], contiguous, CUDA");
  TORCH_CHECK(cu_seqlen_ks.scalar_type() == at::kInt && cu_seqlen_ks.dim() == 1 &&
                  cu_seqlen_ks.is_contiguous() && cu_seqlen_ks.is_cuda(),
              "fp8_mqa_logits: cu_seqlen_ks must be int32 [M], contiguous, CUDA");
  TORCH_CHECK(cu_seqlen_ke.scalar_type() == at::kInt && cu_seqlen_ke.dim() == 1 &&
                  cu_seqlen_ke.is_contiguous() && cu_seqlen_ke.is_cuda(),
              "fp8_mqa_logits: cu_seqlen_ke must be int32 [M], contiguous, CUDA");
  const int64_t M = q.size(0), H = q.size(1), D = q.size(2), N = k.size(0);
  TORCH_CHECK(out.size(0) == M && out.size(1) == N,
              "fp8_mqa_logits: out must be [", M, ", ", N, "]");
  TORCH_CHECK(k.size(1) == D, "fp8_mqa_logits: k head_dim must be q's (", D, ")");
  TORCH_CHECK(weights.size(0) == M && weights.size(1) == H,
              "fp8_mqa_logits: weights must be [", M, ", ", H, "]");
  TORCH_CHECK(cu_seqlen_ks.size(0) == M && cu_seqlen_ke.size(0) == M,
              "fp8_mqa_logits: cu_seqlen_ks / cu_seqlen_ke must be [", M, "]");
  TORCH_CHECK(D > 0 && D % 8 == 0,
              "fp8_mqa_logits: head_dim must be positive and a multiple of 8, got ",
              D);
  TORCH_CHECK(H > 0, "fp8_mqa_logits: at least one head");
  TORCH_CHECK(out.device() == q.device() && out.device() == k.device() &&
                  out.device() == k_scale.device() &&
                  out.device() == weights.device() &&
                  out.device() == cu_seqlen_ks.device() &&
                  out.device() == cu_seqlen_ke.device(),
              "fp8_mqa_logits: all tensors on one device");
  if (M == 0 || N == 0) return;
  auto stream = at::hip::getCurrentHIPStream();
  if (D == 128 && M >= 16 && N >= 64) {
    fp8_mqa_logits_wmma_d128_128x128_kernel
        <<<dim3((N + 127) / 128, (M + 127) / 128), 256, 0, stream>>>(
            out.data_ptr<float>(),
            reinterpret_cast<const uint8_t*>(q.data_ptr()),
            reinterpret_cast<const uint8_t*>(k.data_ptr()),
            k_scale.data_ptr<float>(), weights.data_ptr<float>(),
            cu_seqlen_ks.data_ptr<int32_t>(),
            cu_seqlen_ke.data_ptr<int32_t>(), int(M), int(N), int(H));
    return;
  }
  if (D % 16 == 0 && M >= 16 && N >= 16) {
    fp8_mqa_logits_wmma_kernel<64, 64, 4, 2>
        <<<dim3((N + 63) / 64, (M + 63) / 64), 256, 0, stream>>>(
            out.data_ptr<float>(),
            reinterpret_cast<const uint8_t*>(q.data_ptr()),
            reinterpret_cast<const uint8_t*>(k.data_ptr()),
            k_scale.data_ptr<float>(), weights.data_ptr<float>(),
            cu_seqlen_ks.data_ptr<int32_t>(),
            cu_seqlen_ke.data_ptr<int32_t>(), int(M), int(N), int(H), int(D));
    return;
  }
  fp8_mqa_logits_kernel<<<dim3((N + kBN - 1) / kBN, (M + kBM - 1) / kBM), kThreads, 0,
                         stream>>>(
      out.data_ptr<float>(), reinterpret_cast<const uint8_t*>(q.data_ptr()),
      reinterpret_cast<const uint8_t*>(k.data_ptr()), k_scale.data_ptr<float>(),
      weights.data_ptr<float>(), cu_seqlen_ks.data_ptr<int32_t>(),
      cu_seqlen_ke.data_ptr<int32_t>(), int(M), int(N), int(H), int(D));
}

}  // namespace strix
