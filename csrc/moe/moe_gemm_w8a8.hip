// SPDX-License-Identifier: GPL-3.0-only
// Grouped W8A8 int8 expert GEMM at prefill sizes over vLLM's
// moe_align_block_size layout, on the iu8 WMMA, in the checkpoint's own
// arithmetic (compressed-tensors int8 MoE: signed int8 [E, N, K] weights, one
// fp32 scale per output channel, int8 activations with one scale per token):
//
//   v[sid, n] = float(sum_k qa[sid / top_k, k] * w[e, n, k]) * sa[sid / top_k] * sw[e, n]
//
// with an exact int32 sum, then what vLLM's Triton fused_moe + silu_and_mul do
// with it (the same epilogue as moe_w8a8_decode.hip):
//   silu_mul: g = bf16(v_gate), u = bf16(v_up) (Triton stores
//             intermediate_cache1 as bf16), out = bf16(bf16(silu(g)) * u);
//   else:     out = bf16(v * topk_w[sid]).
// Activations come quantized per token by moe_act_quant_tok_i8 below (vLLM's
// per_token_quant_int8 rule, bit-exact: the decode kernel's q8), or straight
// from vLLM's prepare step. The iu8 WMMA runs at the bf16 WMMA's rate, and the
// weights go from global memory to LDS to the WMMA as they are stored: the
// K loop holds no per-weight ALU at all (the bf16-staging kernels spend ~2.5-6
// VALU per weight there), and half the LDS bytes per WMMA of a bf16 tile.
//
// Layout and loop follow the V2 staging kernels (moe_v2.h): 16-row
// fragments interleaved over the wave rows, fragments past a wave row's last
// valid row not run (moe_live_*), per-thread 32-bit byte offsets computed once
// (a padding row reads token 0's row: its results are never written), and the
// occupancy the LDS allows. LDS holds each K step as [k-tile][row] 16-byte
// pieces (a lane's 16 k values of one row are one 16-byte read; planes padded
// by 16 bytes so the staging stores of one row's 4 pieces fall on different
// banks), double-buffered, one barrier per K step.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"
#include "moe_v2.h"

namespace strix {
namespace {

constexpr int kBK = 64;          // K bytes per main-loop step
constexpr int kKT = kBK / 16;    // 16-wide WMMA k-tiles per step

typedef int32_t v4i32 __attribute__((ext_vector_type(4)));
typedef int32_t v8i32 __attribute__((ext_vector_type(8)));

// fp32 -> bf16 bits, round to nearest even (moe_w8a8_decode.hip).
__device__ __forceinline__ uint32_t w8a8_bf16_bits(float v) {
  uint32_t u = __float_as_uint(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return u >> 16;
}
__device__ __forceinline__ float w8a8_bf16_round(float v) {
  return __uint_as_float(w8a8_bf16_bits(v) << 16);
}

// vLLM's per-token round(x * inv) as Triton compiles it for gfx1151: the decode
// kernel's q8 (moe_w8a8_decode.hip), copied so that this file does not depend
// on its internals.
__device__ __forceinline__ uint32_t w8a8_q8(float x, float inv) {
  const float p = __fmul_rn(x, inv);
  const float t = truncf(p);
  const float frac = __builtin_fmaf(x, inv, -t);
  const float r = t + copysignf(fabsf(frac) >= 0.5f ? 1.f : 0.f, p);
  const float q = fminf(fmaxf(r, -127.f), 127.f);
  return (uint32_t)((int)q) & 0xFFu;
}
__device__ __forceinline__ float w8a8_lo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float w8a8_hi(uint32_t p) { return __uint_as_float(p & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t w8a8_q8x2(uint32_t p, float inv) {
  return w8a8_q8(w8a8_lo(p), inv) | (w8a8_q8(w8a8_hi(p), inv) << 8);
}

// One wave per row: s = max(max|x|, 1e-10) / 127, q = round(x * (127 / amax)),
// both divisions correctly rounded (as moe_w8a8_decode stages bf16 rows).
template <int T>
__global__ __launch_bounds__(T) void moe_act_quant_tok_i8_kernel(
    const uint16_t* __restrict__ x, int64_t ldx, int8_t* __restrict__ q,
    int64_t ldq, float* __restrict__ s, int64_t rows, int k_dim) {
  const int64_t row = int64_t(blockIdx.x) * (T / kWave) + threadIdx.x / kWave;
  if (row >= rows) return;  // whole waves leave together
  const int lane = threadIdx.x % kWave;
  const int chunks = k_dim / 8;
  const uint4* src = reinterpret_cast<const uint4*>(x + row * ldx);
  float amax = 0.f;
  for (int c = lane; c < chunks; c += kWave) {
    const uint4 v = src[c];
    const uint32_t wd[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      amax = fmaxf(amax, fmaxf(fabsf(w8a8_lo(wd[i])), fabsf(w8a8_hi(wd[i]))));
  }
  amax = fmaxf(amax, __shfl_xor(amax, 16, kWave));
  amax = fmaxf(amax, __shfl_xor(amax, 8, kWave));
  amax = fmaxf(amax, __shfl_xor(amax, 4, kWave));
  amax = fmaxf(amax, __shfl_xor(amax, 2, kWave));
  amax = fmaxf(amax, __shfl_xor(amax, 1, kWave));
  amax = fmaxf(amax, 1e-10f);
  const float inv = __fdiv_rn(127.f, amax);
  uint2* dst = reinterpret_cast<uint2*>(q + row * ldq);
  for (int c = lane; c < chunks; c += kWave) {
    const uint4 v = src[c];
    dst[c] = make_uint2(w8a8_q8x2(v.x, inv) | (w8a8_q8x2(v.y, inv) << 16),
                        w8a8_q8x2(v.z, inv) | (w8a8_q8x2(v.w, inv) << 16));
  }
  if (lane == 0) s[row] = __fdiv_rn(amax, 127.f);
}

enum W8a8Epi : int { kW8Out = 0, kW8Silu = 1, kW8SiluQ64 = 2 };

template <int BM, int BN, int EPI>
constexpr int w8a8_lds() {
  constexpr int kStage = kKT * ((BM * 16 + 16) + (BN * 16 + 16));
  constexpr int kOutBytes = EPI == kW8Out ? BM * (BN + 8) * 2 : 0;
  constexpr int kBuf = (2 * kStage > kOutBytes) ? (2 * kStage) : kOutBytes;
  // Two stages of [k-tile][row] pieces (planes padded by 16 B) or output tile,
  // s_sid, s_sa, s_live.
  return kBuf + BM * 8 + 4 * ((BM + 31) / 32) + 16;
}

template <int BM, int BN>
constexpr int w8a8_g64_lds() {
  constexpr int kStage = kKT * ((BM * 16 + 16) + (BN * 16 + 16));
  constexpr int kOutBytes = BM * (BN + 8) * 2;
  constexpr int kBuf = (2 * kStage > kOutBytes) ? (2 * kStage) : kOutBytes;
  // s_buf (2*kStage or bf16 output tile) + s_sid[BM] + s_sa[2][BM] + s_live.
  return kBuf + BM * 12 + 4 * ((BM + 31) / 32) + 16;
}

template <int BM, int BN, int WAVES_M, int WAVES_N, int EPI>
__global__ __launch_bounds__(WAVES_M* WAVES_N* kWave)
__attribute__((amdgpu_waves_per_eu(moe_v2_waves<WAVES_M * WAVES_N * kWave>(w8a8_lds<BM, BN, EPI>()))))
void moe_gemm_w8a8_kernel(
    uint16_t* __restrict__ c, int8_t* __restrict__ q2, float* __restrict__ sq2,
    const int8_t* __restrict__ qa, const float* __restrict__ sa, const int8_t* __restrict__ w,
    const float* __restrict__ w_scale, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ num_post_padded,
    const float* __restrict__ topk_w, int64_t num_valid, int top_k, int k_dim, int64_t lda,
    int64_t ldw, int64_t w_expert_stride, int64_t ldc, int n, int n_half) {
  constexpr bool kSilu = EPI != kW8Out;
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kPlaneA = BM * 16 + 16, kPlaneB = BN * 16 + 16;  // bytes
  constexpr int kStage = kKT * (kPlaneA + kPlaneB);
  constexpr int kOutPitch = BN + 8;  // uint16_t: 16 B aligned rows, low bank conflict
  constexpr int kOutBytes = EPI == kW8Out ? BM * kOutPitch * 2 : 0;
  constexpr int kBuf = (2 * kStage > kOutBytes) ? (2 * kStage) : kOutBytes;
  constexpr int kChunksA = BM * kKT, kChunksB = BN * kKT;  // 16-byte pieces
  constexpr int kLoadsA = (kChunksA + kThreads - 1) / kThreads;
  constexpr int kLoadsB = (kChunksB + kThreads - 1) / kThreads;
  static_assert(FM >= 1 && FN >= 1 && TM % 16 == 0 && TN % 16 == 0);
  static_assert(kThreads >= BM, "liveness: one thread per row");
  static_assert(EPI != kW8Out || BM * kOutPitch * 2 <= kBuf);
  static_assert(EPI != kW8Silu || (WAVES_N % 2 == 0 && BM * (BN / 2) * 4 <= 2 * kStage),
                "the fused and-mul epilogue needs an even wave split and LDS "
                "for the up half");
  static_assert(EPI != kW8SiluQ64 ||
                    (BN == 2 * kBK && WAVES_N % 2 == 0 && kThreads % 8 == 0 &&
                     BM * (BN / 2 + 8) * 2 <= 2 * kStage),
                "the fused silu+q64 epilogue needs BN=128 (64 outputs/CTA = one group) "
                "and LDS for bf16 h");
  __shared__ __attribute__((aligned(16))) int8_t s_buf[kBuf];
  __shared__ int32_t s_sid[BM];
  __shared__ float s_sa[BM];
  __shared__ uint32_t s_live[(BM + 31) / 32];

  const int mb = blockIdx.y;
  if (mb * BM >= *num_post_padded) return;
  const int expert = expert_ids[mb];
  if (expert < 0) return;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;
  const int32_t* blk = sorted_ids + int64_t(mb) * BM;
  auto has_a = [&](int i) { return kChunksA % kThreads == 0 || tid + i * kThreads < kChunksA; };
  auto has_b = [&](int i) { return kChunksB % kThreads == 0 || tid + i * kThreads < kChunksB; };

  for (int i = tid; i < BM; i += kThreads) {
    const int32_t sid = blk[i];
    const bool ok = sid < num_valid;
    s_sid[i] = ok ? sid : -1;
    s_sa[i] = ok ? sa[sid / top_k] : 0.f;
  }
  moe_live_ballot<BM>(s_live, tid < BM && blk[tid] < num_valid, tid);

  // Tile row brow -> W row (silu: gate rows n0/2.., then the matching up rows).
  auto w_row = [&](int brow) -> int64_t {
    const int64_t base = kSilu ? n0 / 2 : n0;
    const bool up = kSilu && brow >= BN / 2;
    return base + (up ? int64_t(n_half - BN / 2) : 0) + brow;
  };
  // Piece ch of a step: k-tile ch % kKT of tile row ch / kKT (a row's pieces
  // are read by consecutive threads).
  uint32_t aoff[kLoadsA], woff[kLoadsB];
#pragma unroll
  for (int i = 0; i < kLoadsA; ++i) {
    const int ch = tid + i * kThreads;
    aoff[i] = 0;
    if (has_a(i)) {
      const int32_t sid = blk[ch / kKT];
      const int64_t row = sid < num_valid ? sid / top_k : 0;
      aoff[i] = uint32_t(row * lda + (ch % kKT) * 16);
    }
  }
#pragma unroll
  for (int i = 0; i < kLoadsB; ++i) {
    const int ch = tid + i * kThreads;
    woff[i] = uint32_t(w_row(ch / kKT) * ldw + (ch % kKT) * 16);
  }
  // This wave's weight-row scales (the output columns' sw).
  float sw[FN];
#pragma unroll
  for (int j = 0; j < FN; ++j)
    sw[j] = w_scale[int64_t(expert) * n + w_row(wn * TN + j * 16 + acc_col(lane))];
  barrier();
  const int nl = moe_live_frags_read<BM, WAVES_M, FM>(s_live, wm);
  auto frow = [&](int i) { return (i * WAVES_M + wm) * 16; };

  const int8_t* wexp = w + int64_t(expert) * w_expert_stride;
  v4i32 ra[kLoadsA], rb[kLoadsB];
  auto load = [&](int k0) {
    const int8_t* ak = qa + k0;
    const int8_t* wk = wexp + k0;
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i)
      if (has_a(i)) ra[i] = *reinterpret_cast<const v4i32*>(ak + aoff[i]);
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i)
      if (has_b(i)) rb[i] = *reinterpret_cast<const v4i32*>(wk + woff[i]);
  };
  auto store = [&](int st) {
    int8_t* sa_ = s_buf + st * kStage;
    int8_t* sb_ = sa_ + kKT * kPlaneA;
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      if (has_a(i))
        *reinterpret_cast<v4i32*>(sa_ + (ch % kKT) * kPlaneA + (ch / kKT) * 16) = ra[i];
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      if (has_b(i))
        *reinterpret_cast<v4i32*>(sb_ + (ch % kKT) * kPlaneB + (ch / kKT) * 16) = rb[i];
    }
  };

  v8i32 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = v8i32{0, 0, 0, 0, 0, 0, 0, 0};

  load(0);
  store(0);
  barrier();
  auto kloop = [&]<int NL>() {
    int stage = 0;
    for (int k0 = 0; k0 < k_dim; k0 += kBK) {
      const bool more = k0 + kBK < k_dim;
      if (more) load(k0 + kBK);
      if constexpr (NL > 0) {
        const int8_t* sa_ = s_buf + stage * kStage;
        const int8_t* sb_ = sa_ + kKT * kPlaneA;
#pragma unroll
        for (int t = 0; t < kKT; ++t) {
          v4i32 fb[FN];
#pragma unroll
          for (int j = 0; j < FN; ++j)
            fb[j] = *reinterpret_cast<const v4i32*>(
                sb_ + t * kPlaneB + (wn * TN + j * 16 + lane % 16) * 16);
#pragma unroll
          for (int i = 0; i < NL; ++i) {
            const v4i32 fa = *reinterpret_cast<const v4i32*>(
                sa_ + t * kPlaneA + (frow(i) + lane % 16) * 16);
#pragma unroll
            for (int j = 0; j < FN; ++j)
              acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, true, fb[j],
                                                                     acc[i][j], false);
          }
        }
      }
      if (more) store(stage ^ 1);
      barrier();
      stage ^= 1;
    }
  };
  moe_with_nl<FM>(nl, kloop);

  // acc[i][j][e] = sum for block row frow(i) + acc_row(e), column wn*TN + j*16 + col.
  auto value = [&](int i, int j, int e) {
    return float(acc[i][j][e]) * s_sa[frow(i) + acc_row(e, lane)] * sw[j];
  };
  if constexpr (EPI == kW8SiluQ64) {
    // Fused silu_and_mul -> per-64-group int8 quantization in place: up waves
    // stage bf16(up) into s_h, gate waves overwrite their unique (r, c) cell
    // with bf16(bf16(silu(bf16(gate))) * bf16(up)), then 8-lane teams quantize
    // each valid row's 64-element group directly into q2 / sq2 (no cache2
    // bf16 write or second quantize launch).
    constexpr int kHalf = BN / 2;       // 64 outputs per row = one kBK group
    constexpr int kHPitch = kHalf + 8;  // 72 uint16_t = 144 B (16 B aligned, bank-conflict free)
    uint16_t* s_h = reinterpret_cast<uint16_t*>(s_buf);  // [BM][kHPitch]
    const bool up = wn >= WAVES_N / 2;
    const int col0 = (up ? wn - WAVES_N / 2 : wn) * TN;
    if (up) {
#pragma unroll
      for (int i = 0; i < FM; ++i) {
        if (i >= nl) break;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = frow(i) + acc_row(e, lane);
          if (s_sid[r] < 0) continue;
#pragma unroll
          for (int j = 0; j < FN; ++j)
            s_h[r * kHPitch + col0 + j * 16 + acc_col(lane)] =
                static_cast<uint16_t>(w8a8_bf16_bits(value(i, j, e)));
        }
      }
    }
    barrier();
    if (!up) {
#pragma unroll
      for (int i = 0; i < FM; ++i) {
        if (i >= nl) break;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = frow(i) + acc_row(e, lane);
          if (s_sid[r] < 0) continue;
          uint16_t* hrow = s_h + r * kHPitch + col0 + acc_col(lane);
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const float g = w8a8_bf16_round(value(i, j, e));
            const float u = __uint_as_float(uint32_t(hrow[j * 16]) << 16);
            const float a = w8a8_bf16_round(g / (1.f + expf(-g)));
            hrow[j * 16] = static_cast<uint16_t>(w8a8_bf16_bits(a * u));
          }
        }
      }
    }
    barrier();
    constexpr int kTeams = kThreads / 8;
    const int team = tid / 8, l = tid % 8;
    const int out_groups = n_half / kHalf;
    for (int r = team; r < BM; r += kTeams) {
      const int32_t sid = s_sid[r];
      if (sid < 0) continue;  // whole 8-lane teams skip together
      const uint4 v = *reinterpret_cast<const uint4*>(s_h + r * kHPitch + l * 8);
      const uint32_t wd[4] = {v.x, v.y, v.z, v.w};
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        amax = fmaxf(amax, fmaxf(fabsf(w8a8_lo(wd[i])), fabsf(w8a8_hi(wd[i]))));
      amax = strix::group_max<8>(amax);
      amax = fmaxf(amax, 1e-10f);
      const float inv = __fdiv_rn(127.f, amax);
      *reinterpret_cast<uint2*>(q2 + int64_t(sid) * n_half + blockIdx.x * kHalf + l * 8) =
          make_uint2(w8a8_q8x2(v.x, inv) | (w8a8_q8x2(v.y, inv) << 16),
                     w8a8_q8x2(v.z, inv) | (w8a8_q8x2(v.w, inv) << 16));
      if (l == 0) sq2[int64_t(sid) * out_groups + blockIdx.x] = __fdiv_rn(amax, 127.f);
    }
  } else if constexpr (EPI == kW8Silu) {
    constexpr int kHalf = BN / 2;
    float* s_up = reinterpret_cast<float*>(s_buf);  // [BM][BN/2], bf16-rounded
    const bool up = wn >= WAVES_N / 2;
    const int col0 = (up ? wn - WAVES_N / 2 : wn) * TN;
    if (up) {
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e)
#pragma unroll
          for (int j = 0; j < FN; ++j)
            s_up[(frow(i) + acc_row(e, lane)) * kHalf + col0 + j * 16 + acc_col(lane)] =
                w8a8_bf16_round(value(i, j, e));
    }
    barrier();
    if (!up) {
#pragma unroll
      for (int i = 0; i < FM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = frow(i) + acc_row(e, lane);
          const int32_t sid = s_sid[r];
          if (sid < 0) continue;
          uint16_t* crow = c + int64_t(sid) * ldc + n0 / 2 + col0 + acc_col(lane);
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const float g = w8a8_bf16_round(value(i, j, e));
            const float u = s_up[r * kHalf + col0 + j * 16 + acc_col(lane)];
            const float a = w8a8_bf16_round(g / (1.f + expf(-g)));
            crow[j * 16] = static_cast<uint16_t>(w8a8_bf16_bits(a * u));
          }
        }
      }
    }
  } else {
    // Coalesced 16-byte bf16 row stores through LDS.
    uint16_t* s_c = reinterpret_cast<uint16_t*>(s_buf);  // [BM][kOutPitch]
#pragma unroll
    for (int i = 0; i < FM; ++i) {
      if (i >= nl) break;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = frow(i) + acc_row(e, lane);
        const int32_t sid = s_sid[r];
        if (sid < 0) continue;
        const float tw = topk_w ? topk_w[sid] : 1.f;
#pragma unroll
        for (int j = 0; j < FN; ++j)
          s_c[r * kOutPitch + wn * TN + j * 16 + acc_col(lane)] =
              static_cast<uint16_t>(w8a8_bf16_bits(value(i, j, e) * tw));
      }
    }
    barrier();
    constexpr int kPieces = BN / 8;  // 16-byte pieces per row
    for (int p = tid; p < BM * kPieces; p += kThreads) {
      const int r = p / kPieces, q = p % kPieces;
      const int32_t sid = s_sid[r];
      if (sid < 0) continue;
      *reinterpret_cast<uint4*>(c + int64_t(sid) * ldc + n0 + q * 8) =
          *reinterpret_cast<const uint4*>(s_c + r * kOutPitch + q * 8);
    }
  }
}

// Second expert GEMM (w2) of moe_w8a8_pair: int8 activations quantized per
// 64-element K group by w13's kW8SiluQ64 epilogue (qa [slots, I], sa
// [slots, I/64]), per-channel fp32 weight scales [E, H], optional topk_w
// [slots], coalesced 16-byte bf16 row stores through LDS. Each kBK=64 step is
// one activation group; |sum_k qa*w| <= 64*127*128 < 2^20 < 2^22, so kBias
// makes __int_as_float(acci) - kBiasF exact without int-to-float conversion.
template <int BM, int BN, int WAVES_M, int WAVES_N>
__global__ __launch_bounds__(WAVES_M* WAVES_N* kWave)
__attribute__((amdgpu_waves_per_eu(moe_v2_waves<WAVES_M * WAVES_N * kWave>(w8a8_g64_lds<BM, BN>()))))
void moe_gemm_w8a8_g64_kernel(
    uint16_t* __restrict__ c, const int8_t* __restrict__ qa, const float* __restrict__ sa,
    const int8_t* __restrict__ w, const float* __restrict__ w_scale,
    const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded, const float* __restrict__ topk_w,
    int64_t num_valid, int k_dim, int64_t ldw, int64_t w_expert_stride, int64_t ldc, int n) {
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kPlaneA = BM * 16 + 16, kPlaneB = BN * 16 + 16;  // bytes
  constexpr int kStage = kKT * (kPlaneA + kPlaneB);
  constexpr int kOutPitch = BN + 8;  // uint16_t: 16 B aligned rows, low bank conflict
  constexpr int kOutBytes = BM * kOutPitch * 2;
  constexpr int kBuf = (2 * kStage > kOutBytes) ? (2 * kStage) : kOutBytes;
  constexpr int kChunksA = BM * kKT, kChunksB = BN * kKT;
  constexpr int kLoadsA = (kChunksA + kThreads - 1) / kThreads;
  constexpr int kLoadsB = (kChunksB + kThreads - 1) / kThreads;
  constexpr int32_t kBias = 0x4B400000;  // 12582912.f
  constexpr float kBiasF = 12582912.f;
  static_assert(FM >= 1 && FN >= 1 && TM % 16 == 0 && TN % 16 == 0);
  static_assert(kThreads >= BM, "liveness: one thread per row");
  __shared__ __attribute__((aligned(16))) int8_t s_buf[kBuf];
  __shared__ int32_t s_sid[BM];
  __shared__ float s_sa[2][BM];
  __shared__ uint32_t s_live[(BM + 31) / 32];

  const int mb = blockIdx.y;
  if (mb * BM >= *num_post_padded) return;
  const int expert = expert_ids[mb];
  if (expert < 0) return;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;
  const int groups = k_dim / kBK;
  const int32_t* blk = sorted_ids + int64_t(mb) * BM;
  auto has_a = [&](int i) { return kChunksA % kThreads == 0 || tid + i * kThreads < kChunksA; };
  auto has_b = [&](int i) { return kChunksB % kThreads == 0 || tid + i * kThreads < kChunksB; };

  int64_t sa_row = -1;
  if (tid < BM) {
    const int32_t sid = blk[tid];
    const bool ok = sid < num_valid;
    s_sid[tid] = ok ? sid : -1;
    sa_row = ok ? int64_t(sid) * groups : -1;
  }
  moe_live_ballot<BM>(s_live, tid < BM && blk[tid] < num_valid, tid);

  uint32_t aoff[kLoadsA], woff[kLoadsB];
#pragma unroll
  for (int i = 0; i < kLoadsA; ++i) {
    const int ch = tid + i * kThreads;
    aoff[i] = 0;
    if (has_a(i)) {
      const int32_t sid = blk[ch / kKT];
      const int64_t row = sid < num_valid ? sid : 0;
      aoff[i] = uint32_t(row * k_dim + (ch % kKT) * 16);
    }
  }
#pragma unroll
  for (int i = 0; i < kLoadsB; ++i) {
    const int ch = tid + i * kThreads;
    woff[i] = uint32_t((int64_t(n0) + ch / kKT) * ldw + (ch % kKT) * 16);
  }
  float sw[FN];
#pragma unroll
  for (int j = 0; j < FN; ++j)
    sw[j] = w_scale[int64_t(expert) * n + n0 + wn * TN + j * 16 + acc_col(lane)];
  barrier();
  const int nl = moe_live_frags_read<BM, WAVES_M, FM>(s_live, wm);
  auto frow = [&](int i) { return (i * WAVES_M + wm) * 16; };

  const int8_t* wexp = w + int64_t(expert) * w_expert_stride;
  v4i32 ra[kLoadsA], rb[kLoadsB];
  float rsa = 0.f;
  auto load = [&](int g) {
    const int k0 = g * kBK;
    const int8_t* ak = qa + k0;
    const int8_t* wk = wexp + k0;
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i)
      if (has_a(i)) ra[i] = *reinterpret_cast<const v4i32*>(ak + aoff[i]);
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i)
      if (has_b(i)) rb[i] = *reinterpret_cast<const v4i32*>(wk + woff[i]);
    if (tid < BM) rsa = sa_row >= 0 ? sa[sa_row + g] : 0.f;
  };
  auto store = [&](int st) {
    int8_t* sa_ = s_buf + st * kStage;
    int8_t* sb_ = sa_ + kKT * kPlaneA;
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      if (has_a(i))
        *reinterpret_cast<v4i32*>(sa_ + (ch % kKT) * kPlaneA + (ch / kKT) * 16) = ra[i];
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      if (has_b(i))
        *reinterpret_cast<v4i32*>(sb_ + (ch % kKT) * kPlaneB + (ch / kKT) * 16) = rb[i];
    }
    if (tid < BM) s_sa[st][tid] = rsa;
  };

  f32x8 accf[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) accf[i][j] = f32x8{};
  const v8i32 kInit = {kBias, kBias, kBias, kBias, kBias, kBias, kBias, kBias};

  load(0);
  store(0);
  barrier();
  auto kloop = [&]<int NL>() {
    int stage = 0;
    for (int g = 0; g < groups; ++g) {
      const bool more = g + 1 < groups;
      if (more) load(g + 1);
      if constexpr (NL > 0) {
        const int8_t* sa_ = s_buf + stage * kStage;
        const int8_t* sb_ = sa_ + kKT * kPlaneA;
        v8i32 acci[NL][FN];
#pragma unroll
        for (int t = 0; t < kKT; ++t) {
          v4i32 fb[FN];
#pragma unroll
          for (int j = 0; j < FN; ++j)
            fb[j] = *reinterpret_cast<const v4i32*>(
                sb_ + t * kPlaneB + (wn * TN + j * 16 + lane % 16) * 16);
#pragma unroll
          for (int i = 0; i < NL; ++i) {
            const v4i32 fa = *reinterpret_cast<const v4i32*>(
                sa_ + t * kPlaneA + (frow(i) + lane % 16) * 16);
#pragma unroll
            for (int j = 0; j < FN; ++j)
              acci[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                  true, fa, true, fb[j], t == 0 ? kInit : acci[i][j], false);
          }
        }
#pragma unroll
        for (int i = 0; i < NL; ++i) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float s_row = s_sa[stage][frow(i) + acc_row(e, lane)];
#pragma unroll
            for (int j = 0; j < FN; ++j)
              accf[i][j][e] += (__int_as_float(acci[i][j][e]) - kBiasF) * s_row;
          }
        }
      }
      if (more) store(stage ^ 1);
      barrier();
      stage ^= 1;
    }
  };
  moe_with_nl<FM>(nl, kloop);

  // Coalesced 16-byte bf16 row stores through LDS.
  uint16_t* s_c = reinterpret_cast<uint16_t*>(s_buf);  // [BM][kOutPitch]
#pragma unroll
  for (int i = 0; i < FM; ++i) {
    if (i >= nl) break;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = frow(i) + acc_row(e, lane);
      const int32_t sid = s_sid[r];
      if (sid < 0) continue;
      const float tw = topk_w ? topk_w[sid] : 1.f;
#pragma unroll
      for (int j = 0; j < FN; ++j)
        s_c[r * kOutPitch + wn * TN + j * 16 + acc_col(lane)] =
            static_cast<uint16_t>(w8a8_bf16_bits((accf[i][j][e] * sw[j]) * tw));
    }
  }
  barrier();
  constexpr int kPieces = BN / 8;  // 16-byte pieces per row
  for (int p = tid; p < BM * kPieces; p += kThreads) {
    const int r = p / kPieces, q = p % kPieces;
    const int32_t sid = s_sid[r];
    if (sid < 0) continue;
    *reinterpret_cast<uint4*>(c + int64_t(sid) * ldc + n0 + q * 8) =
        *reinterpret_cast<const uint4*>(s_c + r * kOutPitch + q * 8);
  }
}

}  // namespace

// x: [rows, K] bf16 (unit last stride, 16-byte aligned rows); q: [rows, K]
// int8 (unit last stride, 8-byte aligned rows); s: [rows] fp32. vLLM's
// per_token_quant_int8, bit-exact (see moe_w8a8_decode.hip q8).
void moe_act_quant_tok_i8(const torch::Tensor& x, torch::Tensor& q, torch::Tensor& s) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && q.scalar_type() == at::kChar &&
                  s.scalar_type() == at::kFloat,
              "moe_act_quant_tok_i8: x bf16, q int8, s fp32");
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 8 == 0,
              "x must be 2-D with 16-byte aligned rows");
  const int64_t rows = x.size(0), k = x.size(1);
  TORCH_CHECK(k % 8 == 0, "K must be a multiple of 8");
  TORCH_CHECK(q.dim() == 2 && q.size(0) == rows && q.size(1) == k && q.stride(1) == 1 &&
                  q.stride(0) % 8 == 0,
              "q must be [rows, K] with 8-byte aligned rows");
  TORCH_CHECK(s.is_contiguous() && s.numel() == rows, "s must be contiguous [rows]");
  if (rows == 0) return;
  constexpr int T = 256;
  moe_act_quant_tok_i8_kernel<T>
      <<<dim3((rows + T / kWave - 1) / (T / kWave)), T, 0,
         at::hip::getCurrentHIPStream()>>>(
          reinterpret_cast<const uint16_t*>(x.data_ptr()), x.stride(0),
          q.data_ptr<int8_t>(), q.stride(0), s.data_ptr<float>(), rows, int(k));
}

// qa: [rows, K] int8 (row = sid / top_k) and sa: [rows] fp32, per token;
// w: int8 [E, N, K]; w_scale: fp32 [E, N] or [E, N, 1], contiguous; c:
// [num_valid, N] bf16 (topk weights on the output), or [num_valid, N / 2] =
// bf16(bf16(silu(bf16(gate))) * bf16(up)) with silu_mul (W rows [gate; up]).
// block_m / block_n: 64/64, 64/128 or 128/128. K % 64 == 0, N % block_n == 0.
void moe_gemm_w8a8(torch::Tensor& c, const torch::Tensor& qa, const torch::Tensor& sa,
                   const torch::Tensor& w, const torch::Tensor& w_scale,
                   const torch::Tensor& sorted_ids, const torch::Tensor& expert_ids,
                   const torch::Tensor& num_post_padded,
                   const std::optional<torch::Tensor>& topk_weights, int64_t top_k,
                   int64_t block_m, int64_t block_n, bool silu_mul) {
  TORCH_CHECK(qa.scalar_type() == at::kChar && sa.scalar_type() == at::kFloat &&
                  w.scalar_type() == at::kChar && w_scale.scalar_type() == at::kFloat &&
                  c.scalar_type() == at::kBFloat16,
              "moe_gemm_w8a8: qa int8, sa fp32, w int8, w_scale fp32, c bf16");
  TORCH_CHECK(qa.dim() == 2 && w.dim() == 3 && c.dim() == 2, "bad ranks");
  const int64_t e = w.size(0), n = w.size(1), k = w.size(2);
  TORCH_CHECK(qa.size(1) == k && qa.stride(1) == 1 && qa.stride(0) % 16 == 0,
              "qa must be [rows, K] with 16-byte aligned rows");
  TORCH_CHECK(sa.is_contiguous() && sa.numel() >= qa.size(0), "sa: fp32, one per row");
  TORCH_CHECK(w.stride(2) == 1 && w.stride(1) % 16 == 0 && w.stride(0) % 16 == 0,
              "w: unit last stride, 16-byte aligned rows");
  TORCH_CHECK(w_scale.is_contiguous() && w_scale.numel() == e * n,
              "w_scale: contiguous fp32 [E, N] or [E, N, 1]");
  TORCH_CHECK(c.stride(1) == 1 && c.size(1) == (silu_mul ? n / 2 : n), "c shape mismatch");
  TORCH_CHECK(silu_mul || (c.stride(0) % 8 == 0 &&
                           reinterpret_cast<uintptr_t>(c.data_ptr()) % 16 == 0),
              "moe_gemm_w8a8: c must have 16-byte aligned rows");
  TORCH_CHECK(!silu_mul || (n % 2 == 0 && !topk_weights),
              "silu_mul needs even N and no topk weights");
  TORCH_CHECK(k % kBK == 0 && n % block_n == 0, "K % ", kBK, " and N % block_n");
  TORCH_CHECK(qa.size(0) * qa.stride(0) + kBK < (int64_t(1) << 32) &&
                  n * w.stride(1) + kBK < (int64_t(1) << 32),
              "moe_gemm_w8a8: operands past 4 GiB");
  TORCH_CHECK(sorted_ids.scalar_type() == at::kInt && expert_ids.scalar_type() == at::kInt &&
                  num_post_padded.scalar_type() == at::kInt,
              "routing tensors must be int32");
  TORCH_CHECK(expert_ids.numel() * block_m >= sorted_ids.numel(),
              "expert_ids too short for block_m ", block_m);
  const float* tw = nullptr;
  if (topk_weights) {
    TORCH_CHECK(topk_weights->scalar_type() == at::kFloat && topk_weights->is_contiguous() &&
                    topk_weights->numel() == c.size(0),
                "topk_weights must be contiguous fp32 [num_valid]");
    tw = topk_weights->data_ptr<float>();
  }
  const dim3 grid(n / block_n, expert_ids.numel());
  auto stream = at::hip::getCurrentHIPStream();
#define STRIX_W8A8(BM, BN, WM, WN)                                                        \
  do {                                                                                    \
    auto kern = silu_mul ? moe_gemm_w8a8_kernel<BM, BN, WM, WN, kW8Silu>                  \
                         : moe_gemm_w8a8_kernel<BM, BN, WM, WN, kW8Out>;                  \
    kern<<<grid, WM * WN * kWave, 0, stream>>>(                                           \
        reinterpret_cast<uint16_t*>(c.data_ptr()), nullptr, nullptr,                      \
        qa.data_ptr<int8_t>(), sa.data_ptr<float>(), w.data_ptr<int8_t>(),                \
        w_scale.data_ptr<float>(), sorted_ids.data_ptr<int32_t>(),                        \
        expert_ids.data_ptr<int32_t>(), num_post_padded.data_ptr<int32_t>(), tw,          \
        c.size(0), int(top_k), int(k), qa.stride(0), w.stride(1), w.stride(0),            \
        c.stride(0), int(n), int(n / 2));                                                 \
  } while (0)
  if (block_m == 64 && block_n == 64) STRIX_W8A8(64, 64, 2, 2);
  else if (block_m == 64 && block_n == 128) STRIX_W8A8(64, 128, 2, 4);
  else if (block_m == 128 && block_n == 128) STRIX_W8A8(128, 128, 4, 2);
  else TORCH_CHECK(false, "moe_gemm_w8a8: unsupported block_m/block_n ", block_m, "/", block_n);
#undef STRIX_W8A8
}

// Both W8A8 expert GEMMs in two launches (no bf16 cache2 write/re-read and no
// intermediate moe_act_quant_tok_i8 launch): w13 fuses silu_and_mul and
// per-64-element-group int8 quantization into its epilogue, storing q2
// [slots, I] int8 and sq2 [slots, I/64] fp32 inside cache2's storage
// ((17/16) * slots * I <= 2 * slots * I bytes); w2 folds each kBK=64 group
// with sq2 and writes coalesced 16-byte bf16 rows to cache3.
// block_m / block_n: 64/128 or 128/128. H % 128 == 0, I % 64 == 0.
void moe_w8a8_pair(torch::Tensor& cache2, torch::Tensor& cache3, const torch::Tensor& qa,
                   const torch::Tensor& sa, const torch::Tensor& w1, const torch::Tensor& w2,
                   const torch::Tensor& s1, const torch::Tensor& s2,
                   const torch::Tensor& sorted_ids, const torch::Tensor& expert_ids,
                   const torch::Tensor& num_post_padded,
                   const std::optional<torch::Tensor>& topk_weights, int64_t top_k,
                   int64_t block_m, int64_t block_n) {
  TORCH_CHECK(qa.scalar_type() == at::kChar && sa.scalar_type() == at::kFloat &&
                  w1.scalar_type() == at::kChar && w2.scalar_type() == at::kChar &&
                  s1.scalar_type() == at::kFloat && s2.scalar_type() == at::kFloat &&
                  cache2.scalar_type() == at::kBFloat16 &&
                  cache3.scalar_type() == at::kBFloat16,
              "moe_w8a8_pair: qa/w1/w2 int8, sa/s1/s2 fp32, cache2/cache3 bf16");
  TORCH_CHECK(qa.dim() == 2 && w1.dim() == 3 && w2.dim() == 3 && cache3.dim() == 2,
              "moe_w8a8_pair: bad ranks");
  const int64_t e = w1.size(0), n13 = w1.size(1), hidden = w1.size(2);
  const int64_t inter = n13 / 2;
  const int64_t tokens = qa.size(0), slots = tokens * top_k;
  TORCH_CHECK(w2.size(0) == e && w2.size(1) == hidden && w2.size(2) == inter && n13 % 2 == 0,
              "moe_w8a8_pair: shape mismatch");
  TORCH_CHECK(qa.size(1) == hidden && qa.stride(1) == 1 && qa.stride(0) % 16 == 0,
              "moe_w8a8_pair: qa must be [T, H] with 16-byte aligned rows");
  TORCH_CHECK(sa.is_contiguous() && sa.numel() >= tokens,
              "moe_w8a8_pair: sa must be contiguous fp32 [T]");
  TORCH_CHECK(w1.stride(2) == 1 && w1.stride(1) % 16 == 0 && w1.stride(0) % 16 == 0 &&
                  w2.stride(2) == 1 && w2.stride(1) % 16 == 0 && w2.stride(0) % 16 == 0,
              "moe_w8a8_pair: w1/w2 must have unit last stride and 16-byte aligned rows");
  TORCH_CHECK(s1.is_contiguous() && s1.numel() == e * n13 && s2.is_contiguous() &&
                  s2.numel() == e * hidden,
              "moe_w8a8_pair: s1/s2 must be contiguous fp32 [E, N]");
  TORCH_CHECK(hidden % 128 == 0 && inter % kBK == 0 && n13 % 128 == 0,
              "moe_w8a8_pair: H % 128, I % 64, 2I % 128");
  TORCH_CHECK(cache2.is_contiguous() && cache2.numel() >= slots * inter &&
                  reinterpret_cast<uintptr_t>(cache2.data_ptr()) % 16 == 0,
              "moe_w8a8_pair: cache2 must be contiguous 16-byte aligned bf16 [slots, I]");
  TORCH_CHECK(cache3.size(0) == slots && cache3.size(1) == hidden && cache3.stride(1) == 1 &&
                  cache3.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(cache3.data_ptr()) % 16 == 0,
              "moe_w8a8_pair: cache3 must be 16-byte aligned bf16 [slots, H]");
  TORCH_CHECK(qa.size(0) * qa.stride(0) + kBK < (int64_t(1) << 32) &&
                  slots * inter + kBK < (int64_t(1) << 32) &&
                  n13 * w1.stride(1) + kBK < (int64_t(1) << 32) &&
                  hidden * w2.stride(1) + kBK < (int64_t(1) << 32),
              "moe_w8a8_pair: operands past 4 GiB");
  TORCH_CHECK(sorted_ids.scalar_type() == at::kInt && expert_ids.scalar_type() == at::kInt &&
                  num_post_padded.scalar_type() == at::kInt,
              "moe_w8a8_pair: routing tensors must be int32");
  TORCH_CHECK(expert_ids.numel() * block_m >= sorted_ids.numel(),
              "moe_w8a8_pair: expert_ids too short for block_m ", block_m);
  TORCH_CHECK((block_m == 64 || block_m == 128) && block_n == 128,
              "moe_w8a8_pair: unsupported block_m/block_n ", block_m, "/", block_n);
  const float* tw = nullptr;
  if (topk_weights) {
    TORCH_CHECK(topk_weights->scalar_type() == at::kFloat && topk_weights->is_contiguous() &&
                    topk_weights->numel() == slots,
                "moe_w8a8_pair: topk_weights must be contiguous fp32 [slots]");
    tw = topk_weights->data_ptr<float>();
  }
  if (slots == 0) return;

  auto* base = reinterpret_cast<uint8_t*>(cache2.data_ptr());
  int8_t* q2 = reinterpret_cast<int8_t*>(base);
  float* sq2 = reinterpret_cast<float*>(base + slots * inter);
  const int64_t mblocks = expert_ids.numel();
  const dim3 grid13(n13 / 128, mblocks);
  const dim3 grid2(hidden / 128, mblocks);
  auto stream = at::hip::getCurrentHIPStream();

#define STRIX_W8A8_PAIR(BM, BN, WM, WN)                                                        \
  do {                                                                                         \
    moe_gemm_w8a8_kernel<BM, BN, WM, WN, kW8SiluQ64><<<grid13, WM * WN * kWave, 0, stream>>>(  \
        nullptr, q2, sq2, qa.data_ptr<int8_t>(), sa.data_ptr<float>(), w1.data_ptr<int8_t>(),  \
        s1.data_ptr<float>(), sorted_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),  \
        num_post_padded.data_ptr<int32_t>(), nullptr, slots, int(top_k), int(hidden),          \
        qa.stride(0), w1.stride(1), w1.stride(0), 0, int(n13), int(inter));                    \
    moe_gemm_w8a8_g64_kernel<BM, BN, WM, WN><<<grid2, WM * WN * kWave, 0, stream>>>(           \
        reinterpret_cast<uint16_t*>(cache3.data_ptr()), q2, sq2, w2.data_ptr<int8_t>(),        \
        s2.data_ptr<float>(), sorted_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),  \
        num_post_padded.data_ptr<int32_t>(), tw, slots, int(inter), w2.stride(1),              \
        w2.stride(0), cache3.stride(0), int(hidden));                                          \
  } while (0)
  if (block_m == 64) STRIX_W8A8_PAIR(64, 128, 2, 4);
  else STRIX_W8A8_PAIR(128, 128, 4, 2);
#undef STRIX_W8A8_PAIR
}

}  // namespace strix
