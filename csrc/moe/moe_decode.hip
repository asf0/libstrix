// SPDX-License-Identifier: GPL-3.0-only
// Decode-sized expert GEMMs (<= 16 tokens, mode "w4" <= 128: decode at 1-16
// sequences, MTP / DFlash verify steps) over float8_e4m3fn or int4 experts, routed from
// topk_ids without moe_align_block_size. The same scheme as moe_w8a8_decode
// (int8): every touched expert's weight rows are read once, for all of the
// tokens routed to it, with fp32 sums (v_dot2_f32_f16 / v_dot2_f32_bf16 on
// pairs of 16-bit values).
//
// Modes (each the arithmetic of the path it replaces at these sizes):
//   fp8_raw  float8_e4m3fn experts [E, N, K], as moe_gemm_fp8_raw: e4m3 bytes
//            widened to the fp16 holding value / 2^8 with integer ops
//            (exact), fp16 activations (bf16 input is rounded to fp16 as it
//            is staged, as torch's .to(float16)), fp32 products and sums, the
//            scale (x 2^8) applied to fp32 partial sums: per 128-wide K block
//            for 128x128 block scales, once at the end for per-channel
//            scales. Fused activation out as fp16 (the next GEMM reads it
//            raw) or bf16. K is any multiple of 16 bytes (a row's last
//            512-byte load may be partial). moe_decode_kernel.
//   w4       int4 experts in vLLM's Triton WNA16 layout (uint8 [E, N, K/2],
//            byte j: k = 2j low nibble, 2j + 1 high, stored q + 8) with group
//            128 scales [E, N, K/128] (bf16 / fp16), bf16 activations, at the
//            Qwen3.8-Flash-Next shapes (w13 K = 2560 with silu, w2 K = 640)
//            and the Qwen4-35B-A3B ones (w13 K = 2048, w2 K = 512).
//            A lane's 16-byte load is one 32-k slice of a row, inside one
//            group; it decodes to exact (q - 8) bf16 pairs (sign-extended
//            nibble -> fp32 -> high half, as w4a16_skinny_gemm),
//            v_dot2_f32_bf16 sums the slice per token from 0, and the slice
//            sum is scaled by its group scale into the fp32 accumulator: the
//            dequantized-weight GEMM with fp32 sums. It replaces
//            moe_gemm_w4a16 at these sizes, whose group-128 path sums
//            a * (128 + q) and a on the WMMA and folds s * (sum - 136 * rowsum)
//            per group: the same products, in another order and with that
//            cancellation, so the outputs agree to fp32 rounding, not bit for
//            bit. moe_w4_stream_kernel.
// The fused activation (silu / gelu_tanh) is the strix kernels' epilogue:
// act(g) * u from the fp32 sums, rounded once.
//
// Routing. Block (x, y) belongs to routed slot y (of T * top_k); only a slot
// whose rank among the slots naming its expert is a multiple of TB runs, for
// itself and the next TB - 1 slots naming that expert (one block per touched
// expert for real routings, which name an expert at most once per token). A
// slot whose id is outside [0, E) - vLLM's -1 for CUDA-graph and DP padding
// tokens - gets a zero row, as Triton's fused_moe writes. The grid is
// (N / rows per block, T * top_k), from shapes only, so the launch can be
// captured in a CUDA graph.
//
// fp8_raw: activations are staged in LDS as 16-bit rows (TB rows of K); the
// host caps TB so they fit, so a batch of more tokens than TB runs an expert
// once per TB of its slots. Lane l of a wave reads activation bytes 32 l.. of
// each 512-byte weight chunk (32 lanes x 16 B): no bank conflicts. A wave
// owns 32 weight rows (silu: 16 gate rows and their up rows) in TB batches of
// R = 32 / TB rows. It walks (batch, chunk) steps of up to 16 row loads
// (TB = 1: a batch's 32 rows are two steps), 16 loads per group, the next
// group in flight across this group's math (double-buffered), and one
// butterfly reduce-scatter leaves lane l with the full sum of
// (row l / TB, token l % TB).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdint>
#include <cstdlib>
#include <utility>

#include "../strix_common.h"
#include "w4_lut16.h"

namespace strix {
namespace {

constexpr int kDecMaxTokens = 16;
// mode "w4": the streaming kernel routes any slot count (its grid is one
// block row per slot and each block finds its expert's slots by ballot). At
// the Qwen4-35B-A3B shapes it beats moe_align_block_size + moe_gemm_w4a16
// (40 layers, random distinct top-8 routings, token width 4) at 24 tokens
// 978.6 vs 2492.2 us per layer, 32: 1170.3 vs 2923.1, 64: 1694.2 vs 3885.2,
// 128: 2645.7 vs 4377.2, 192: 3830.1 vs 4533.2
// (bench/model/hot_candidates/moe_w4_dec_kbench.py gemm=1).
constexpr int kW4DecMaxTokens = 128;
constexpr int kChunkU4 = 32;     // uint4 per wave load (512 B)
constexpr int kScaleBlock = 128;
constexpr int kMaxKBlocks = 64;  // block scales: K <= 8192
constexpr int kActLdsBudget = 60 * 1024;

enum Act : int { kActNone = 0, kActSilu = 1, kActGeluTanh = 2, kActRelu2NoMul = 3 };
enum ScaleType : int { kScaleF32 = 0, kScaleBf16 = 1, kScaleF16 = 2 };

typedef __bf16 bf16x2_t __attribute__((ext_vector_type(2)));
typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2_t, a),
                                         __builtin_bit_cast(bf16x2_t, b), c, false);
}

__device__ __forceinline__ float dot2_f16(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2_t, a),
                                __builtin_bit_cast(f16x2_t, b), c, false);
}

// w4: one 16-byte slice (32 k, plain nibble order: nibble j of word h is
// k = 8h + j) -> 16 bf16 pairs of exact (q - 8): q ^ 8 is (q - 8) as a signed
// nibble, |q - 8| <= 8 is exact in bf16, so a pair takes the high halves of
// the two fp32 values (w4a16_skinny_gemm's bf16 decode).
__device__ __forceinline__ void w4_pairs(const uint4& wv, uint32_t (&o)[16]) {
  const uint32_t w[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const uint32_t x = w[h] ^ 0x88888888u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lo = static_cast<int>(x << (28 - 8 * i)) >> 28;  // k = 8h + 2i
      const int hi = static_cast<int>(x << (24 - 8 * i)) >> 28;  // k = 8h + 2i + 1
      o[4 * h + i] = __builtin_amdgcn_perm(__float_as_uint(static_cast<float>(hi)),
                                           __float_as_uint(static_cast<float>(lo)),
                                           0x07060302u);
    }
  }
}

__device__ __forceinline__ void w4_pairs_lut16(const uint4& wv, uint32_t (&o)[16]) {
  decode_lut16_offset_x8(wv.x, o[0], o[1], o[2], o[3]);
  decode_lut16_offset_x8(wv.y, o[4], o[5], o[6], o[7]);
  decode_lut16_offset_x8(wv.z, o[8], o[9], o[10], o[11]);
  decode_lut16_offset_x8(wv.w, o[12], o[13], o[14], o[15]);
}

// Two signed int8 bytes (bits 0-7, 8-15) -> exact bf16 pair (every int8
// integer in [-128, 127] fits cleanly in bf16's 8-bit significand).
__device__ __forceinline__ uint32_t i8x2_bf16_bits(uint32_t q) {
  const int lo = static_cast<int8_t>(q & 0xFFu);
  const int hi = static_cast<int8_t>((q >> 8) & 0xFFu);
  return __builtin_amdgcn_perm(__float_as_uint(static_cast<float>(hi)),
                               __float_as_uint(static_cast<float>(lo)),
                               0x07060302u);
}

// Two e4m3 bytes (bits 0-7, 8-15) -> the fp16 pair holding value / 2^8, as
// moe_gemm_fp8_raw decodes them.
__device__ __forceinline__ uint32_t fp8x2_half_bits(uint32_t q) {
  return ((q & 0x7Fu) << 7) | ((q & 0x80u) << 8) | ((q & 0x7F00u) << 15) |
         ((q & 0x8000u) << 16);
}

// fp32 -> fp16 bits; the empty asm keeps the product before it from being
// fused into the conversion (one rounding instead of two), as moe_gemm_fp8_raw.
__device__ __forceinline__ uint16_t f16_out(float y) {
  asm("" : "+v"(y));
  return __builtin_bit_cast(uint16_t, static_cast<_Float16>(y));
}

// The strix FP8 kernels' fused activation (moe_gemm_w8a16.hip moe_gate).
template <int ACT>
__device__ __forceinline__ float strix_gate(float g) {
  if constexpr (ACT == kActSilu) {
    return g / (1.f + __expf(-g));
  } else {
    const float z = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    return 0.5f * g * (2.f - 2.f / (__expf(2.f * z) + 1.f));
  }
}

template <int W>
__device__ __forceinline__ void reduce_stage(float (&a)[32], int lane) {
  const bool hi = lane & W;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const float keep = hi ? a[i + W] : a[i];
    const float send = hi ? a[i] : a[i + W];
    a[i] = keep + __shfl_xor(send, W, kWave);
  }
}

// 32 partial sums per lane -> lane l holds the wave's sum of value l.
__device__ __forceinline__ float reduce_scatter32(float (&a)[32], int lane) {
  reduce_stage<16>(a, lane);
  reduce_stage<8>(a, lane);
  reduce_stage<4>(a, lane);
  reduce_stage<2>(a, lane);
  reduce_stage<1>(a, lane);
  return a[0];
}

template <int TB>
constexpr int dec_waves() {
  return TB >= 8 ? 4 : 2;
}

__device__ __forceinline__ float load_scale(const void* s, int type, int64_t i) {
  if (type == kScaleF32) return static_cast<const float*>(s)[i];
  const uint16_t raw = static_cast<const uint16_t*>(s)[i];
  if (type == kScaleBf16) return __uint_as_float(uint32_t(raw) << 16);
  return float(__builtin_bit_cast(_Float16, raw));
}

// mode fp8_raw (I8=false), i8_w8a16 (I8=true, U8_GRP=false), or
// u8_w8a16 (I8=true, U8_GRP=true: uint8 excess-128 weights with per-group
// scales [E, N, K / group] staged in dynamic LDS after s_act).
template <bool BLOCK, int TB, int ACT, bool OUT_F16, bool I8 = false, bool U8_GRP = false>
__global__ __launch_bounds__(dec_waves<TB>() * kWave) void moe_decode_kernel(
    uint16_t* __restrict__ out, int64_t ldo,
    const uint16_t* __restrict__ act, int64_t lda, int act_cvt,  // bf16 in, fp16 staged
    const uint8_t* __restrict__ w, int64_t w_es, int64_t w_ld,   // bytes
    const void* __restrict__ w_scale, int s_type, int64_t s_es, int64_t s_rs,
    const int32_t* __restrict__ topk_ids, int slots, int a_top_k,
    const float* __restrict__ topk_w, int n, int k, int num_experts, int gshift = 0) {
  static_assert(!U8_GRP || (I8 && !BLOCK && !OUT_F16));
  constexpr int kWaves = dec_waves<TB>();
  constexpr int kThreads = kWaves * kWave;
  constexpr int kBlockRows = kWaves * 32;
  constexpr int kHalfRows = ACT != kActNone ? kBlockRows / 2 : kBlockRows;
  constexpr int kEPC = 16;                // weights per lane per 16-byte load
  constexpr int kD = kEPC / 2;            // dwords of 16-bit pairs per lane per chunk
  constexpr int R = 32 / TB;              // rows per batch (R * TB = 32 sums)
  constexpr int NB = TB;                  // batches per wave
  // A step loads RL rows of one chunk of one batch (P steps cover a batch's
  // R rows), and a group is U steps: kGL row loads, double-buffered.
  constexpr int kGL = 16;
  constexpr int RL = R > kGL ? kGL : R;
  constexpr int P = R / RL;
  constexpr int U = kGL / RL;
  constexpr int H = ACT != kActNone ? R / 2 : R;  // rows per half of a batch
  constexpr int kWaveRows = ACT != kActNone ? 16 : 32;
  constexpr bool kActRegs = TB <= R;  // activation slices in registers, else weights

  extern __shared__ __attribute__((aligned(16))) uint16_t s_act[];  // [TB][k] (+ s_gs if U8_GRP)
  __shared__ float s_tw[TB];
  __shared__ int s_slot[TB];
  __shared__ float s_ws[(!BLOCK && !U8_GRP) ? kBlockRows : 1];  // channel scale * 2^8
  __shared__ float s_bs[BLOCK ? 2 : 1][BLOCK ? kMaxKBlocks : 1];  // block scale * 2^8
  __shared__ int s_info[2];

  const int tid = threadIdx.x, lane = tid % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int slot0 = blockIdx.y;
  const int e = topk_ids[slot0];
  const int half_n = n / 2;
  const int r0 = blockIdx.x * kHalfRows;

  if (e < 0 || e >= num_experts) {
    for (int c = tid; c < kHalfRows; c += kThreads) out[(int64_t)slot0 * ldo + r0 + c] = 0;
    return;
  }
  const uint8_t* we = w + (int64_t)e * w_es;

  // Rank of slot0 among the slots naming e; the leaders gather TB slots.
  if (wave == 0) {
    int rank = 0;
    for (int base = 0; base < slot0; base += kWave) {
      const int j = base + lane;
      rank += __builtin_popcount(__builtin_amdgcn_ballot_w32(j < slot0 && topk_ids[j] == e));
    }
    int cnt = 0;
    for (int base = slot0; base < slots && cnt < TB; base += kWave) {
      const int j = base + lane;
      const bool m = j < slots && topk_ids[j] == e;
      const uint32_t mask = __builtin_amdgcn_ballot_w32(m);
      const int pos = cnt + (int)__builtin_amdgcn_mbcnt_lo(mask, 0u);
      if (m && pos < TB) s_slot[pos] = j;
      cnt += __builtin_popcount(mask);
    }
    if (lane == 0) {
      s_info[0] = min(cnt, TB);
      s_info[1] = rank % TB == 0;
    }
  }
  strix::barrier();
  if (!s_info[1]) return;
  const int nrows = s_info[0];

  const int ku = k / 16;  // uint4 per weight row
  const int nch = (ku + kChunkU4 - 1) / kChunkU4;
  const int steps = NB * nch * P;
  const int groups = (steps + U - 1) / U;

  const uint32_t rot = blockIdx.x * 5u + blockIdx.y * 7u + wave * 3u;
  auto batch = [&](int bi) { return int((bi + rot) & (NB - 1)); };
  auto half_idx = [&](int b, int rb) -> int {
    const int idx = ACT != kActNone && rb >= H ? rb - H : rb;
    return wave * kWaveRows + b * H + idx;
  };
  auto row_ptr = [&](int b, int rb) {
    const int row =
        r0 + half_idx(b, rb) + (ACT != kActNone && rb >= H ? half_n : 0);
    return reinterpret_cast<const uint4*>(we + (int64_t)row * w_ld);
  };

  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;

  // Step s -> (batch, chunk, part).
  auto step_of = [&](int s, int& b, int& c, int& p) {
    p = P == 1 ? 0 : s % P;
    const int rest = P == 1 ? s : s / P;
    c = rest % nch;
    b = batch(rest / nch);
  };
  auto load = [&](uint4 (&dst)[U][RL], int g) {
    constexpr uint32_t kZeroW = U8_GRP ? 0x80808080u : 0u;
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int s = g * U + u;
      if (s < steps) {  // uniform
        int b, c, p;
        step_of(s, b, c, p);
        const int idx = c * kChunkU4 + lane;
        const bool ok = idx < ku;
#pragma unroll
        for (int rl = 0; rl < RL; ++rl) {
          dst[u][rl] = ok ? row_ptr(b, p * RL + rl)[idx]
                          : make_uint4(kZeroW, kZeroW, kZeroW, kZeroW);
        }
      }
    }
  };

  uint4 wc[U][RL], wn[U][RL];
  const int ks = U8_GRP ? (k >> gshift) : 0;
  float* s_gs = U8_GRP ? reinterpret_cast<float*>(s_act + (int64_t)TB * k) : nullptr;

  // Scales, routing weights and activation rows into LDS.
  if constexpr (U8_GRP) {
    const int total = kBlockRows * ks;
    for (int i = tid; i < total; i += kThreads) {
      const int li = i / ks, gi = i - li * ks;
      const int row = li < kHalfRows ? r0 + li : half_n + r0 + li - kHalfRows;
      s_gs[i] = load_scale(w_scale, s_type, (int64_t)e * s_es + (int64_t)row * s_rs + gi);
    }
  } else if constexpr (!BLOCK) {
    for (int li = tid; li < kBlockRows; li += kThreads) {
      const int row = li < kHalfRows ? r0 + li : half_n + r0 + li - kHalfRows;
      s_ws[li] = load_scale(w_scale, s_type, (int64_t)e * s_es + row) * (I8 ? 1.0f : 256.0f);
    }
  }
  if constexpr (BLOCK) {
    // Gate rows (or all rows without an activation) lie in one 128-row scale
    // block, and so do the up rows: N / 2 % 128 == 0, kHalfRows divides 128.
    const int kbs = k / kScaleBlock;
    constexpr int kHalves = ACT != kActNone ? 2 : 1;
    for (int i = tid; i < kHalves * kbs; i += kThreads) {
      const int h = i / kbs, kb = i % kbs;
      const int row = h == 0 ? r0 : half_n + r0;
      s_bs[h][kb] = static_cast<const float*>(w_scale)[(int64_t)e * s_es +
                                                     (row / kScaleBlock) * s_rs + kb] *
                    256.0f;
    }
  }
  if (tid < nrows) s_tw[tid] = topk_w ? topk_w[s_slot[tid]] : 1.f;
  const int ku8 = k / 8;  // uint4 of 16-bit activations per row
  for (int i = tid; i < nrows * ku8; i += kThreads) {
    const int r = i / ku8, v = i % ku8;
    const int64_t arow = s_slot[r] / a_top_k;
    uint4 x = reinterpret_cast<const uint4*>(act + arow * lda)[v];
    if constexpr (!I8) {
      if (act_cvt) {  // bf16 -> fp16, round to nearest even (torch's .to(float16))
        uint32_t* p = reinterpret_cast<uint32_t*>(&x);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const _Float16 lo = static_cast<_Float16>(bf16_lo(p[q]));
          const _Float16 hi = static_cast<_Float16>(bf16_hi(p[q]));
          p[q] = uint32_t(__builtin_bit_cast(uint16_t, lo)) |
                 (uint32_t(__builtin_bit_cast(uint16_t, hi)) << 16);
        }
      }
    }
    reinterpret_cast<uint4*>(s_act + (int64_t)r * k)[v] = x;
  }
  strix::barrier();

  auto epilogue = [&](int b) {
    const float v0 = reduce_scatter32(acc, lane);
    const int rb = lane / TB, t = lane % TB;
    const bool up = ACT != kActNone && rb >= H;
    const int hi = half_idx(b, rb);
    float v = v0;
    if constexpr (!BLOCK && !U8_GRP) v *= s_ws[hi + (up ? kHalfRows : 0)];
    if constexpr (ACT != kActNone) {
      const float u = __shfl_xor(v, 16, kWave);
      if (lane < 16 && t < nrows) {
        const float y = strix_gate<ACT>(v) * u;
        out[(int64_t)s_slot[t] * ldo + r0 + hi] =
            OUT_F16 ? f16_out(y) : (uint16_t)(pack_bf16x2(y, 0.f) & 0xFFFFu);
      }
    } else if (t < nrows) {
      out[(int64_t)s_slot[t] * ldo + r0 + hi] =
          (uint16_t)(pack_bf16x2(v * s_tw[t], 0.f) & 0xFFFFu);
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  };

  // Lane weight chunk -> kD dwords of 16-bit pairs.
  auto prep = [&](const uint4& wv, uint32_t (&o)[kD]) {
    const uint32_t q[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t x = U8_GRP ? (q[i] ^ 0x80808080u) : q[i];
      if constexpr (I8) {
        o[2 * i] = i8x2_bf16_bits(x);
        o[2 * i + 1] = i8x2_bf16_bits(x >> 16);
      } else {
        o[2 * i] = fp8x2_half_bits(x);
        o[2 * i + 1] = fp8x2_half_bits(x >> 16);
      }
    }
  };
  auto dot = [&](const uint32_t (&wd)[kD], const uint32_t (&ad)[kD], float c) {
#pragma unroll
    for (int i = 0; i < kD; ++i)
      c = I8 ? dot2_bf16(wd[i], ad[i], c) : dot2_f16(wd[i], ad[i], c);
    return c;
  };
  auto load_act = [&](int t, int aidx, uint32_t (&ad)[kD]) {
    const uint4* p = reinterpret_cast<const uint4*>(s_act + (int64_t)t * k + aidx * kEPC);
#pragma unroll
    for (int i = 0; i < kD / 4; ++i) {
      const uint4 x = p[i];
      ad[4 * i] = x.x, ad[4 * i + 1] = x.y, ad[4 * i + 2] = x.z, ad[4 * i + 3] = x.w;
    }
  };
  // Block and group scales multiply a chunk's partial sum; channel scales chain.
  constexpr bool kPartial = BLOCK || U8_GRP;

  // One step: rows PART * RL .. + RL of batch b, chunk c (compile-time rows,
  // so the accumulators stay in registers).
  auto step = [&]<int PART>(const uint4 (&wv)[RL], int b, int c) {
    const int idx = c * kChunkU4 + lane;
    const int aidx = idx < ku ? idx : 0;  // its weights are zero
    float sg = 1.f, su = 1.f;
    if constexpr (BLOCK) {
      const int kb = (aidx * kEPC) / kScaleBlock;
      sg = s_bs[0][kb];
      su = ACT != kActNone ? s_bs[1][kb] : sg;
    }
    const int gi = U8_GRP ? (aidx >> (gshift - 4)) : 0;
    if constexpr (kActRegs) {
      uint32_t ad[TB][kD];
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        if (t < nrows) {
          load_act(t, aidx, ad[t]);
        } else {
#pragma unroll
          for (int i = 0; i < kD; ++i) ad[t][i] = 0u;
        }
      }
#pragma unroll
      for (int rl = 0; rl < RL; ++rl) {
        constexpr int kBase = PART * RL;
        const int rb = kBase + rl;
        float sb = ACT != kActNone && rb >= H ? su : sg;
        if constexpr (U8_GRP) {
          const int li = half_idx(b, rb) + (ACT != kActNone && rb >= H ? kHalfRows : 0);
          sb = s_gs[li * ks + gi];
        }
        uint32_t wd[kD];
        prep(wv[rl], wd);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
          if constexpr (kPartial)
            acc[rb * TB + t] = __builtin_fmaf(dot(wd, ad[t], 0.f), sb, acc[rb * TB + t]);
          else
            acc[rb * TB + t] = dot(wd, ad[t], acc[rb * TB + t]);
        }
      }
    } else {
      uint32_t wd[RL][kD];
      float srow[U8_GRP ? RL : 1];
#pragma unroll
      for (int rl = 0; rl < RL; ++rl) {
        prep(wv[rl], wd[rl]);
        if constexpr (U8_GRP) {
          const int rb = PART * RL + rl;
          const int li = half_idx(b, rb) + (ACT != kActNone && rb >= H ? kHalfRows : 0);
          srow[rl] = s_gs[li * ks + gi];
        }
      }
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        if (t < nrows) {  // uniform
          uint32_t ad[kD];
          load_act(t, aidx, ad);
#pragma unroll
          for (int rl = 0; rl < RL; ++rl) {
            const int rb = PART * RL + rl;
            const float sb = U8_GRP ? srow[rl] : (ACT != kActNone && rb >= H ? su : sg);
            if constexpr (kPartial)
              acc[rb * TB + t] = __builtin_fmaf(dot(wd[rl], ad, 0.f), sb, acc[rb * TB + t]);
            else
              acc[rb * TB + t] = dot(wd[rl], ad, acc[rb * TB + t]);
          }
        }
      }
    }
  };

  auto compute = [&](const uint4 (&wc)[U][RL], int g) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int s = g * U + u;
      if (s >= steps) break;  // uniform
      int b, c, p;
      step_of(s, b, c, p);
      if constexpr (P == 1) {
        step.template operator()<0>(wc[u], b, c);
      } else {
        static_assert(P == 2);
        if (p == 0)  // uniform
          step.template operator()<0>(wc[u], b, c);
        else
          step.template operator()<1>(wc[u], b, c);
      }
      if (c == nch - 1 && p == P - 1) epilogue(b);  // uniform
    }
  };

  load(wc, 0);
  for (int g = 0; g < groups; ++g) {
    if (g + 1 < groups) load(wn, g + 1);  // in flight across this group's math
    compute(wc, g);
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int rl = 0; rl < RL; ++rl) wc[u][rl] = wn[u][rl];
  }
}

// ------------------------------------------------------- w4 streaming kernel
// mode "w4" for the Qwen3.8-Flash-Next shapes (group 128, 16-bit scales, w13
// K = 2560 with silu, w2 K = 640) and the Qwen4-35B-A3B ones (w13 K = 2048,
// w2 K = 512; KU = 64 / 16 slices per row): the arithmetic of the kernel above (exact
// (q - 8) bf16 pairs, v_dot2_f32_bf16 per 32-k slice from 0, the group scale
// fma'd into an fp32 accumulator, the strix epilogue), with another lane
// mapping and memory schedule. What the kernel above spends at one token
// (ISA of its TB = 1 silu instance, 225 VGPRs; w13 152 us against a 68 us
// floor):
//  - the next weight group is copied into the current one at the end of every
//    group (64 v_mov), so each group ends in s_waitcnt vmcnt(0): a wave has
//    one 16-load group in flight and drains it before issuing the next;
//  - the "first group before the staging" overlap is undone by the scale
//    staging loop, which starts with s_waitcnt vmcnt(0), and the block barrier
//    is preceded by another, so the prologue is weights, then scales (two
//    iterations, each waiting), then activations, each a full memory latency;
//  - K = 2560 is 2.5 chunks of 512 B, so every third row load has 16 of its
//    32 lanes off (w2's K = 640: 20 of 32 lanes on in every load).
// Here a wave owns 16 rows of one expert (silu: 8 gate rows and their 8 up
// rows) and reads them as one contiguous byte range: load j of a half is bytes
// 512 j + 16 lane, so every load is 512 contiguous bytes and a lane's 16 bytes
// are one 32-k slice (row (32 j + lane) / KU, slice (32 j + lane) % KU). The
// pattern repeats every PJ loads (RPP whole rows), a "period"; the loop runs
// two periods per iteration from two register buffers (A, B), and each load
// is refilled with the same step of the period after next as soon as it is
// consumed: every step waits on s_waitcnt vmcnt(9), so 9-10 loads (~5 KB)
// stay in flight per wave until the last two periods, with no copies and no
// drain (TB = 1 w13 instance: 105 VGPRs, no scratch; 10 KB of LDS per block,
// 12 waves per SIMD). Activations ([t][16-byte piece][slice], conflict-free) and
// fp32 group scales are staged in LDS by the block; their global loads are
// issued before the first two periods' weight loads, so the one barrier waits
// on them (s_waitcnt vmcnt(10)), not on the weights. Rows a load straddles take its products with
// the scale zeroed on the other lanes' rows (fma(d, 0, acc) leaves acc).
// The period's rows accumulate at the top of acc and the array shifts down
// by RPP per period, so after the last one acc[r] is row r for any period
// count. One butterfly over 16 rows per token (bits 3..0, then 16) leaves the
// row sums; the order is fixed by the lane mapping alone, so a token's outputs
// do not depend on the batch or on TB (1, 2, 4).
constexpr int kW4sWaves = 4;  // waves per block
constexpr int kW4sRows = 16;  // weight rows per wave

constexpr int w4s_gcd(int a, int b) { return b == 0 ? a : w4s_gcd(b, a % b); }

// Slices per lane-row group of a period: the largest common divisor of KU and
// 32 that still gives at least 4 loads per period, so two periods keep 8 or
// more loads in flight per wave. Flash-Next's KU = 80 / 20 take gcd(KU, 32)
// (5 loads); Qwen4-35B-A3B's KU = 64 / 16 would get 2 / 1 loads per period
// from the gcd (w2 at one token: 54 us, 80 GB/s) and take 16 / 4 instead
// (4 loads). A row's slices land on the same lanes in the same order either
// way, so the outputs do not change.
constexpr int w4s_kg(int ku) {
  int g = w4s_gcd(ku, 32);
  while (ku / g < 4 && g % 2 == 0) g /= 2;
  return g;
}

template <int W, int N>
__device__ __forceinline__ void reduce_stage_n(float (&a)[N], int lane) {
  const bool hi = lane & W;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const float keep = hi ? a[i + W] : a[i];
    const float send = hi ? a[i] : a[i + W];
    a[i] = keep + xor_shuffle_f32(send, W);
  }
}

// Waves per SIMD to compile for: matched to each shape's 128 KiB WGP LDS
// capacity (4 SIMDs/WGP, 4 waves/block => 1 wave/SIMD per resident block).
// GRP == 16 and GRP == 32 stage raw 16-bit scales in s_sc16 (half the LDS of
// fp32 s_sc), matching GRP == 64 LDS at KU=64/80 (12.3/15.4 KiB at TB=1).
template <int TB, int ACT, int GRP, int KU = 0>
constexpr int w4s_waves_per_eu() {
  if constexpr (GRP == 16 && ACT != kActNone) return TB == 1 ? 6 : TB == 2 ? 5 : 4;
  if constexpr (GRP == 32 && ACT != kActNone && KU == 88) return TB == 1 ? 7 : TB == 2 ? 5 : 3;
  if constexpr ((GRP == 32 || GRP == 64) && ACT != kActNone && KU == 80)
    return TB == 1 ? 8 : TB == 2 ? 6 : 4;
  return TB == 1 ? 10 : TB == 2 ? 8 : 5;
}

template <int KU, int ACT, int TB, int GRP = 128, bool LUT16 = false, bool H128 = false>
__global__ __launch_bounds__(kW4sWaves* kWave)
__attribute__((amdgpu_waves_per_eu(w4s_waves_per_eu<TB, ACT, GRP, KU>()))) void moe_w4_stream_kernel(
    uint16_t* __restrict__ out, int64_t ldo, const uint16_t* act, int64_t lda,
    const uint8_t* __restrict__ w, int64_t w_es, const uint16_t* __restrict__ w_scale,
    int s_f16, int64_t s_es, const int32_t* __restrict__ topk_ids, int slots, int a_top_k,
    const float* __restrict__ topk_w, int half_n, int num_experts) {
  constexpr bool kG16 = (GRP == 16);
  constexpr bool kSc16 = (GRP == 16 || GRP == 32);
  constexpr int kSPG = kG16 ? 1 : GRP / 32;        // 32-k slices per scale group
  constexpr int kLG = 32 / kSPG;                   // groups per 32-lane load
  constexpr int G = kG16 ? 2 * KU : KU / kSPG;     // scale groups per row
  constexpr int kG = w4s_kg(KU);
  constexpr int PJ = KU / kG;   // loads per period
  constexpr int RPP = 32 / kG;  // rows per period
  constexpr bool SILU = ACT != kActNone;
  constexpr int HR = SILU ? kW4sRows / 2 : kW4sRows;  // rows per half
  constexpr int NPH = HR / RPP;                       // periods per half
  constexpr int NP = SILU ? 2 * NPH : NPH;
  static_assert(HR % RPP == 0 && (NP == 1 || NP % 2 == 0) &&
                (kG16 ? (GRP == 16) : (KU % kSPG == 0 && GRP % 32 == 0)));
  static_assert(!H128 || (KU % 4 == 0), "H128 requires K % 128 == 0 (KU % 4 == 0)");
  constexpr int kHalves = SILU ? 2 : 1;
  constexpr int kBlkRows = kW4sWaves * HR;  // rows per half per block (= output columns)
  constexpr int kThreads = kW4sWaves * kWave;
  constexpr int kPeriodBytes = RPP * KU * 16;
  constexpr int kActU4 = TB * 4 * KU;                     // 16-byte activation pieces
  constexpr int kAL = (kActU4 + kThreads - 1) / kThreads;  // per thread
  constexpr int kH128PerTok = H128 ? (KU / 4) : 1;
  constexpr int kH128Chunks = H128 ? (TB * kH128PerTok) : 1;
  constexpr int kHL = H128 ? ((kH128Chunks + kW4sWaves - 1) / kW4sWaves) : 1;
  constexpr int kAvLen = H128 ? (2 * kHL) : (4 * kAL);
  constexpr int kScDw = kHalves * kBlkRows * G / 2;       // scale dwords (two 16-bit)
  constexpr int kSL = (kScDw + kThreads - 1) / kThreads;
  static_assert((kBlkRows * G) % 2 == 0);

  __shared__ __attribute__((aligned(16))) uint4 s_act[kActU4];  // [t][piece i][slice]
  // Share LDS between raw 16-bit scales (GRP 16/32) and fp32 scales (GRP >= 64)
  // so no 4-byte dummy array pushes exact 16/32 KiB shapes over a 512 B boundary.
  __shared__ __attribute__((aligned(4))) union {
    float f32[kSc16 ? 1 : kHalves * kBlkRows * G];
    uint32_t u32[kSc16 ? kScDw : 1];
  } s_sc_u;

  const int tid = threadIdx.x, lane = tid % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int slot0 = blockIdx.y;
  const int e = topk_ids[slot0];
  const int c0 = blockIdx.x * kBlkRows;  // the block's first output column

  if (e < 0 || e >= num_experts) {
    for (int c = tid; c < kBlkRows; c += kThreads) out[(int64_t)slot0 * ldo + c0 + c] = 0;
    return;
  }

  // Routing (every wave the same, so no barrier): lane t < nrows holds the
  // t-th slot naming e from slot0 on; a block whose slot0 is not at a rank
  // that is a multiple of TB among e's slots leaves the work to its leader.
  int my_slot = slot0, nrows = 1;
  if constexpr (TB > 1) {
    int rank = 0;
    for (int base = 0; base < slot0; base += kWave) {
      const int j = base + lane;
      rank += __builtin_popcount(__builtin_amdgcn_ballot_w32(j < slot0 && topk_ids[j] == e));
    }
    if (rank % TB) return;
    int cnt = 0;
    for (int base = slot0; base < slots && cnt < TB; base += kWave) {
      const int j = base + lane;
      const uint32_t mask = __builtin_amdgcn_ballot_w32(j < slots && topk_ids[j] == e);
      const int kk = lane - cnt;
      if (kk >= 0 && kk < TB && kk < __builtin_popcount(mask)) {
        uint32_t mm = mask;
        for (int i = 0; i < kk; ++i) mm &= mm - 1u;
        my_slot = base + __builtin_ctz(mm);
      }
      cnt += __builtin_popcount(mask);
    }
    nrows = __builtin_amdgcn_readfirstlane(cnt < TB ? cnt : TB);
  }
  int slot_t[TB], arow_t[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    slot_t[t] = __builtin_amdgcn_readlane(my_slot, t < nrows ? t : 0);
    arow_t[t] = slot_t[t] / a_top_k;
  }

  // Global loads in the order they are needed: activations, scales, then the
  // first two periods of weights (all in flight together).
  // (A uint4 array went to scratch, as in the kernel above: one vector.)
  typedef uint32_t astage_t __attribute__((ext_vector_type(kAvLen)));
  astage_t av;
  if constexpr (H128) {
#pragma unroll
    for (int u = 0; u < kHL; ++u) {
      const int cid = wave + u * kW4sWaves;
      const int cid_c = cid < kH128Chunks ? cid : (kH128Chunks - 1);
      const int t = cid_c / kH128PerTok;
      const int c = cid_c - t * kH128PerTok;
      int row = arow_t[0];
#pragma unroll
      for (int tt = 1; tt < TB; ++tt) row = t == tt ? arow_t[tt] : row;
      const uint2 x =
          reinterpret_cast<const uint2*>(act + (int64_t)row * lda)[c * kWave + lane];
      av[2 * u] = x.x;
      av[2 * u + 1] = x.y;
    }
  } else {
#pragma unroll
    for (int u = 0; u < kAL; ++u) {
      const int q = min(tid + u * kThreads, kActU4 - 1);
      const int t = q / (4 * KU), g = q - t * (4 * KU);
      int row = arow_t[0];
#pragma unroll
      for (int tt = 1; tt < TB; ++tt) row = t == tt ? arow_t[tt] : row;
      const uint4 x = reinterpret_cast<const uint4*>(act + (int64_t)row * lda)[g];
      av[4 * u] = x.x, av[4 * u + 1] = x.y, av[4 * u + 2] = x.z, av[4 * u + 3] = x.w;
    }
  }
  const uint16_t* se = w_scale + (int64_t)e * s_es;
  typedef uint32_t sstage_t __attribute__((ext_vector_type(kSL)));
  sstage_t sv;
#pragma unroll
  for (int u = 0; u < kSL; ++u) {
    const int d = min(tid + u * kThreads, kScDw - 1);
    const int h = d / (kBlkRows * G / 2), r = d - h * (kBlkRows * G / 2);
    const int row0 = (h ? half_n : 0) + c0;
    sv[u] = reinterpret_cast<const uint32_t*>(se + (int64_t)row0 * G)[r];
  }
  const uint8_t* we = w + (int64_t)e * w_es;
  auto wptr = [&](int p) {  // the wave's period p, as uint4 (uniform)
    const int h = SILU && p >= NPH;
    const int pp = h ? p - NPH : p;
    const int row0 = (h ? half_n : 0) + c0 + wave * HR;
    return reinterpret_cast<const uint4*>(we + (int64_t)row0 * (KU * 16) + pp * kPeriodBytes);
  };
  auto issue = [&](uint4 (&buf)[PJ], int p) {
    const uint4* q = wptr(p) + lane;
#pragma unroll
    for (int j = 0; j < PJ; ++j) buf[j] = q[j * kWave];
  };
  // (The compiler moved the activation loads, through a __restrict__ pointer,
  // behind the weight loads, so their LDS stores and the barrier waited on the
  // weights.)
  __builtin_amdgcn_sched_barrier(0);
  uint4 A[PJ], B[PJ];
  issue(A, 0);
  if constexpr (NP > 1) issue(B, 1);

  // Stage: activation piece g = 4 s + i of token t -> s_act[t][i][s].
  // When H128 is true, apply exact 128-point Walsh-Hadamard transform in
  // registers (bit-exact with hadamard128.hip) hidden in the DRAM shadow of A/B.
  if constexpr (H128) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    uint2* s_act2 = reinterpret_cast<uint2*>(s_act);
#pragma unroll
    for (int u = 0; u < kHL; ++u) {
      const int cid = wave + u * kW4sWaves;
      if (cid < kH128Chunks) {  // wave-uniform
        float v0 = bf16_lo(av[2 * u]);
        float v1 = bf16_hi(av[2 * u]);
        float v2 = bf16_lo(av[2 * u + 1]);
        float v3 = bf16_hi(av[2 * u + 1]);
        {
          const float a0 = v0 + v1, a1 = v0 - v1;
          const float a2 = v2 + v3, a3 = v2 - v3;
          v0 = a0;
          v1 = a1;
          v2 = a2;
          v3 = a3;
        }
        {
          const float b0 = v0 + v2, b2 = v0 - v2;
          const float b1 = v1 + v3, b3 = v1 - v3;
          v0 = b0;
          v1 = b1;
          v2 = b2;
          v3 = b3;
        }
#pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
          const bool hi = (lane & mask) != 0;
          const float p0 = xor_shuffle_f32(v0, mask);
          const float p1 = xor_shuffle_f32(v1, mask);
          const float p2 = xor_shuffle_f32(v2, mask);
          const float p3 = xor_shuffle_f32(v3, mask);
          v0 = hi ? (p0 - v0) : (v0 + p0);
          v1 = hi ? (p1 - v1) : (v1 + p1);
          v2 = hi ? (p2 - v2) : (v2 + p2);
          v3 = hi ? (p3 - v3) : (v3 + p3);
        }
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        const int t = cid / kH128PerTok;
        const int c = cid - t * kH128PerTok;
        const int g = 16 * c + (lane >> 1);
        s_act2[2 * (t * 4 * KU + (g & 3) * KU + (g >> 2)) + (lane & 1)] =
            make_uint2(pack_bf16x2(v0, v1), pack_bf16x2(v2, v3));
      }
    }
  } else {
#pragma unroll
    for (int u = 0; u < kAL; ++u) {
      const int q = min(tid + u * kThreads, kActU4 - 1);
      const int t = q / (4 * KU), g = q - t * (4 * KU);
      s_act[t * 4 * KU + (g & 3) * KU + (g >> 2)] =
          make_uint4(av[4 * u], av[4 * u + 1], av[4 * u + 2], av[4 * u + 3]);
    }
  }
#pragma unroll
  for (int u = 0; u < kSL; ++u) {
    const int d = min(tid + u * kThreads, kScDw - 1);
    const uint32_t raw = sv[u];
    if constexpr (kSc16) {
      s_sc_u.u32[d] = raw;
    } else {
      const float lo = s_f16 ? float(__builtin_bit_cast(_Float16, uint16_t(raw)))
                             : __uint_as_float(raw << 16);
      const float hi = s_f16 ? float(__builtin_bit_cast(_Float16, uint16_t(raw >> 16)))
                             : __uint_as_float(raw & 0xFFFF0000u);
      s_sc_u.f32[2 * d] = lo;
      s_sc_u.f32[2 * d + 1] = hi;
    }
  }
  float tw[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) tw[t] = !SILU && topk_w ? topk_w[slot_t[t]] : 1.f;
  barrier();

  // Per-lane slice offset of each step of a period (the same every period).
  int aoff[PJ];
#pragma unroll
  for (int j = 0; j < PJ; ++j) {
    const int q = 32 * j + lane;
    aoff[j] = q - (q / KU) * KU;
  }

  float acc[kW4sRows][TB];
#pragma unroll
  for (int r = 0; r < kW4sRows; ++r)
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[r][t] = 0.f;

  auto shift = [&]() {
#pragma unroll
    for (int r = 0; r < kW4sRows; ++r)
#pragma unroll
      for (int t = 0; t < TB; ++t) acc[r][t] = r + RPP < kW4sRows ? acc[r + RPP][t] : 0.f;
  };

  // One load: step J of period p (its half h, period pp within the half).
  auto step = [&]<int J>(const uint4& wv, const auto* sc, const uint4* act_lds) {
    uint32_t wd[16];
    if constexpr (LUT16)
      w4_pairs_lut16(wv, wd);
    else
      w4_pairs(wv, wd);
    constexpr int r_lo = (32 * J) / KU, r_hi = (32 * J + 31) / KU;
    float sm0[r_hi - r_lo + 1];
    float sm1[kG16 ? r_hi - r_lo + 1 : 1];
    if constexpr (kG16) {
      const uint32_t raw = sc[J * 32 + lane];
      const float s0 = s_f16 ? float(__builtin_bit_cast(_Float16, uint16_t(raw)))
                             : __uint_as_float(raw << 16);
      const float s1 = s_f16 ? float(__builtin_bit_cast(_Float16, uint16_t(raw >> 16)))
                             : __uint_as_float(raw & 0xFFFF0000u);
#pragma unroll
      for (int r = r_lo; r <= r_hi; ++r) {
        const int b0 = r * KU - 32 * J, b1 = (r + 1) * KU - 32 * J;  // lanes [b0, b1)
        const bool in_r = (b0 <= 0 && b1 >= 32) || (lane >= b0 && lane < b1);
        sm0[r - r_lo] = in_r ? s0 : 0.f;
        sm1[r - r_lo] = in_r ? s1 : 0.f;
      }
    } else if constexpr (kSc16) {
      const uint16_t raw = sc[J * kLG + lane];
      const float s = s_f16 ? float(__builtin_bit_cast(_Float16, raw))
                            : __uint_as_float(uint32_t(raw) << 16);
#pragma unroll
      for (int r = r_lo; r <= r_hi; ++r) {
        const int b0 = r * KU - 32 * J, b1 = (r + 1) * KU - 32 * J;  // lanes [b0, b1)
        sm0[r - r_lo] = (b0 <= 0 && b1 >= 32) || (lane >= b0 && lane < b1) ? s : 0.f;
      }
    } else {
      const float s = sc[J * kLG + lane / kSPG];
#pragma unroll
      for (int r = r_lo; r <= r_hi; ++r) {
        const int b0 = r * KU - 32 * J, b1 = (r + 1) * KU - 32 * J;  // lanes [b0, b1)
        sm0[r - r_lo] = (b0 <= 0 && b1 >= 32) || (lane >= b0 && lane < b1) ? s : 0.f;
      }
    }
    const uint4* ap = act_lds + aoff[J];
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      if (t < nrows) {  // uniform
        uint32_t ad[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint4 x = ap[(t * 4 + i) * KU];
          ad[4 * i] = x.x, ad[4 * i + 1] = x.y, ad[4 * i + 2] = x.z, ad[4 * i + 3] = x.w;
        }
        if constexpr (kG16) {
          float d0 = 0.f, d1 = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) d0 = dot2_bf16(wd[i], ad[i], d0);
#pragma unroll
          for (int i = 8; i < 16; ++i) d1 = dot2_bf16(wd[i], ad[i], d1);
#pragma unroll
          for (int r = r_lo; r <= r_hi; ++r) {
            float& a = acc[kW4sRows - RPP + r][t];
            a = __builtin_fmaf(d0, sm0[r - r_lo], a);
            a = __builtin_fmaf(d1, sm1[r - r_lo], a);
            asm volatile("" : "+v"(a));
          }
        } else {
          float d = 0.f;
#pragma unroll
          for (int i = 0; i < 16; ++i) d = dot2_bf16(wd[i], ad[i], d);
#pragma unroll
          for (int r = r_lo; r <= r_hi; ++r) {
            float& a = acc[kW4sRows - RPP + r][t];
            a = __builtin_fmaf(d, sm0[r - r_lo], a);
            asm volatile("" : "+v"(a));
          }
        }
      }
    }
  };
  // The wave's scales of period p: [half][wave's rows][G], kLG groups per load
  // (raw 16-bit pairs for GRP == 16, raw 16-bit scales for GRP == 32, fp32 else).
  auto scales = [&](int p) {
    const int h = SILU && p >= NPH;
    const int pp = h ? p - NPH : p;
    if constexpr (kG16)
      return s_sc_u.u32 + (h * kBlkRows + wave * HR) * KU + pp * PJ * 32;
    else if constexpr (kSc16)
      return reinterpret_cast<const uint16_t*>(s_sc_u.u32) + (h * kBlkRows + wave * HR) * G +
             pp * PJ * kLG;
    else
      return s_sc_u.f32 + (h * kBlkRows + wave * HR) * G + pp * PJ * kLG;
  };
  auto period = [&]<bool REFILL>(uint4 (&buf)[PJ], int p) {
    shift();
    const auto* sc = scales(p);
    // The activation reads are the same every period; an opaque offset keeps
    // the compiler from hoisting them out of the loop (80 VGPRs at TB = 1,
    // which spilled).
    int z = 0;
    asm volatile("" : "+s"(z));
    const uint4* ap = s_act + z;
    const uint4* nq = wptr(REFILL ? p + 2 : p) + lane;
    [&]<int... J>(std::integer_sequence<int, J...>) {
      // Steps in program order: left free, the scheduler hoisted the first
      // decode op of every buffered load to the top of the loop, so each
      // iteration began with s_waitcnt vmcnt(0) on both periods (the asm in
      // step pins its arithmetic, the scheduling barrier its loads).
      ((__builtin_amdgcn_sched_barrier(0), step.template operator()<J>(buf[J], sc, ap),
        REFILL ? (void)(buf[J] = nq[J * kWave]) : (void)0),
       ...);
    }(std::make_integer_sequence<int, PJ>{});
  };

  if constexpr (NP == 1) {
    period.template operator()<false>(A, 0);
  } else {
#pragma unroll 1
    for (int p = 0; p < NP - 2; p += 2) {
      period.template operator()<true>(A, p);
      period.template operator()<true>(B, p + 1);
    }
    period.template operator()<false>(A, NP - 2);
    period.template operator()<false>(B, NP - 1);
  }

  // acc[r][t]: lane partials of the wave's row r (silu: 0-7 gate, 8-15 up).
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    if (t < nrows) {  // uniform
      float v[kW4sRows];
#pragma unroll
      for (int r = 0; r < kW4sRows; ++r) v[r] = acc[r][t];
      reduce_stage_n<8>(v, lane);
      reduce_stage_n<4>(v, lane);
      reduce_stage_n<2>(v, lane);
      reduce_stage_n<1>(v, lane);
      const float sum = v[0] + xor_shuffle_f32(v[0], 16);  // row lane % 16
      uint16_t* o = out + (int64_t)slot_t[t] * ldo + c0 + wave * HR;
      if constexpr (SILU) {
        const float u = xor_shuffle_f32(sum, 8);
        if (lane < 8) o[lane] = (uint16_t)(pack_bf16x2(strix_gate<ACT>(sum) * u, 0.f) & 0xFFFFu);
      } else {
        if (lane < 16) o[lane] = (uint16_t)(pack_bf16x2(sum * tw[t], 0.f) & 0xFFFFu);
      }
    }
  }
}


// ------------------------------------------------------ fp8 streaming kernel
// mode "fp8_raw" with 128x128 block scales at up to 4 tokens, for weight rows
// of K = 16 KU bytes with KU % 32 == 0 (Qwen4-35B-A3B / Qwen3.6-35B-A3B FP8:
// w13 K = 2048 with silu, w2 K = 512): the arithmetic of moe_decode_kernel
// (e4m3 bytes widened to the fp16 holding value / 2^8, fp16 activations, a
// lane's 16-k v_dot2_f32_f16 chain from 0 fma'd with its block scale x 2^8
// into an fp32 accumulator, the strix epilogue) on the memory schedule of
// moe_w4_stream_kernel. A wave owns 16 rows of one expert (silu: 8 gate rows
// and their 8 up rows); a period is RPP whole rows (PJ = KU / 32 loads of 512
// contiguous bytes each, so the padded row pitch costs nothing), two periods
// are in flight from two register buffers and each load is refilled with the
// same step of the period after next as soon as it is consumed. Activations
// (converted to fp16 as they are staged, as torch's .to(float16)) and the
// block scales go to LDS with their global loads issued ahead of the first
// two periods' weights. The lane partials reduce in a fixed butterfly over
// the 16 rows, so a token's outputs do not depend on the batch or on TB; they
// agree with moe_decode_kernel's to fp32 summation order.
constexpr int kF8sWaves = 4;
constexpr int kF8sRows = 16;

template <int TB>
constexpr int f8s_waves_per_eu() {
  return TB == 1 ? 10 : TB == 2 ? 8 : 5;
}

template <bool BLOCK, int KU, int ACT, int TB, bool OUT_F16>
__global__ __launch_bounds__(kF8sWaves* kWave)
__attribute__((amdgpu_waves_per_eu(f8s_waves_per_eu<TB>()))) void moe_fp8_stream_kernel(
    uint16_t* __restrict__ out, int64_t ldo, const uint16_t* act, int64_t lda, int act_cvt,
    const uint8_t* __restrict__ w, int64_t w_es, int64_t w_ld,
    const void* __restrict__ w_scale, int s_type, int64_t s_es, int64_t s_rs,
    const int32_t* __restrict__ topk_ids, int slots, int a_top_k,
    const float* __restrict__ topk_w, int half_n, int num_experts) {
  constexpr bool SILU = ACT != kActNone;
  constexpr int PJ = KU / 32;                       // loads per row
  constexpr int KB = KU / 8;                        // 128-k scale blocks per row
  constexpr int HR = SILU ? kF8sRows / 2 : kF8sRows;  // rows per half
  // Rows per period: at least 8 loads in a period.
  constexpr int RPP0 = PJ >= 8 ? 1 : 8 / PJ;
  constexpr int RPP = RPP0 > HR ? HR : RPP0;
  constexpr int PL = RPP * PJ;                      // loads per period
  constexpr int NPH = HR / RPP;
  constexpr int NP = SILU ? 2 * NPH : NPH;
  static_assert(KU % 32 == 0 && HR % RPP == 0 && NP % 2 == 0);
  constexpr int kHalves = SILU ? 2 : 1;
  constexpr int kBlkRows = kF8sWaves * HR;
  constexpr int kThreads = kF8sWaves * kWave;
  constexpr int kActU4 = TB * 2 * KU;  // 16-byte pieces of 8 fp16
  constexpr int kAL = (kActU4 + kThreads - 1) / kThreads;
  constexpr int kSc = BLOCK ? kHalves * KB : kHalves * kBlkRows;
  static_assert(kSc <= kThreads);

  __shared__ __attribute__((aligned(16))) uint4 s_act[kActU4];  // [t][piece i][slice]
  __shared__ float s_sc[kSc];                                    // [half][k block] x 2^8

  const int tid = threadIdx.x, lane = tid % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int slot0 = blockIdx.y;
  const int e = topk_ids[slot0];
  const int c0 = blockIdx.x * kBlkRows;

  if (e < 0 || e >= num_experts) {
    for (int c = tid; c < kBlkRows; c += kThreads) out[(int64_t)slot0 * ldo + c0 + c] = 0;
    return;
  }

  int my_slot = slot0, nrows = 1;
  if constexpr (TB > 1) {
    int rank = 0;
    for (int base = 0; base < slot0; base += kWave) {
      const int j = base + lane;
      rank += __builtin_popcount(__builtin_amdgcn_ballot_w32(j < slot0 && topk_ids[j] == e));
    }
    if (rank % TB) return;
    int cnt = 0;
    for (int base = slot0; base < slots && cnt < TB; base += kWave) {
      const int j = base + lane;
      const uint32_t mask = __builtin_amdgcn_ballot_w32(j < slots && topk_ids[j] == e);
      const int kk = lane - cnt;
      if (kk >= 0 && kk < TB && kk < __builtin_popcount(mask)) {
        uint32_t mm = mask;
        for (int i = 0; i < kk; ++i) mm &= mm - 1u;
        my_slot = base + __builtin_ctz(mm);
      }
      cnt += __builtin_popcount(mask);
    }
    nrows = __builtin_amdgcn_readfirstlane(cnt < TB ? cnt : TB);
  }
  int slot_t[TB], arow_t[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    slot_t[t] = __builtin_amdgcn_readlane(my_slot, t < nrows ? t : 0);
    arow_t[t] = slot_t[t] / a_top_k;
  }

  typedef uint32_t astage_t __attribute__((ext_vector_type(4 * kAL)));
  astage_t av;
#pragma unroll
  for (int u = 0; u < kAL; ++u) {
    const int q = min(tid + u * kThreads, kActU4 - 1);
    const int t = q / (2 * KU), g = q - t * (2 * KU);
    int row = arow_t[0];
#pragma unroll
    for (int tt = 1; tt < TB; ++tt) row = t == tt ? arow_t[tt] : row;
    const uint4 x = reinterpret_cast<const uint4*>(act + (int64_t)row * lda)[g];
    av[4 * u] = x.x, av[4 * u + 1] = x.y, av[4 * u + 2] = x.z, av[4 * u + 3] = x.w;
  }
  float scv = 0.f;
  if (tid < kSc) {
    if constexpr (BLOCK) {
      const int h = tid / KB, kb = tid - h * KB;
      const int row0 = (h ? half_n : 0) + c0;
      scv = static_cast<const float*>(w_scale)[(int64_t)e * s_es + (row0 / kScaleBlock) * s_rs + kb];
    } else {
      const int h = tid / kBlkRows, r = tid - h * kBlkRows;
      const int row = (h ? half_n : 0) + c0 + r;
      scv = load_scale(w_scale, s_type, (int64_t)e * s_es + row);
    }
  }
  const uint8_t* we = w + (int64_t)e * w_es;
  auto wrow = [&](int p) {  // first row of the wave's period p (uniform)
    const int h = SILU && p >= NPH;
    const int pp = h ? p - NPH : p;
    return (h ? half_n : 0) + c0 + wave * HR + pp * RPP;
  };
  auto issue = [&](uint4 (&buf)[PL], int p) {
    const uint8_t* rp = we + (int64_t)wrow(p) * w_ld;
#pragma unroll
    for (int j = 0; j < PL; ++j)
      buf[j] = reinterpret_cast<const uint4*>(rp + (int64_t)(j / PJ) * w_ld)[(j % PJ) * kWave + lane];
  };
  __builtin_amdgcn_sched_barrier(0);
  uint4 A[PL], B[PL];
  issue(A, 0);
  issue(B, 1);

#pragma unroll
  for (int u = 0; u < kAL; ++u) {
    const int q = min(tid + u * kThreads, kActU4 - 1);
    const int t = q / (2 * KU), g = q - t * (2 * KU);
    uint32_t pv[4] = {av[4 * u], av[4 * u + 1], av[4 * u + 2], av[4 * u + 3]};
    if (act_cvt) {  // bf16 -> fp16, round to nearest even (torch's .to(float16))
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const _Float16 lo = static_cast<_Float16>(bf16_lo(pv[i]));
        const _Float16 hi = static_cast<_Float16>(bf16_hi(pv[i]));
        pv[i] = uint32_t(__builtin_bit_cast(uint16_t, lo)) |
                (uint32_t(__builtin_bit_cast(uint16_t, hi)) << 16);
      }
    }
    s_act[t * 2 * KU + (g & 1) * KU + (g >> 1)] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
  }
  if (tid < kSc) s_sc[tid] = scv * 256.0f;
  float tw[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) tw[t] = !SILU && topk_w ? topk_w[slot_t[t]] : 1.f;
  barrier();

  float acc[kF8sRows][TB];
#pragma unroll
  for (int r = 0; r < kF8sRows; ++r)
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[r][t] = 0.f;

  auto shift = [&]() {
#pragma unroll
    for (int r = 0; r < kF8sRows; ++r)
#pragma unroll
      for (int t = 0; t < TB; ++t) acc[r][t] = r + RPP < kF8sRows ? acc[r + RPP][t] : 0.f;
  };

  auto step = [&]<int J>(const uint4& wv, const float* sc, const uint4* act_lds) {
    constexpr int R = J / PJ, JJ = J % PJ;
    const uint32_t q[4] = {wv.x, wv.y, wv.z, wv.w};
    uint32_t wd[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wd[2 * i] = fp8x2_half_bits(q[i]);
      wd[2 * i + 1] = fp8x2_half_bits(q[i] >> 16);
    }
    const int slice = JJ * kWave + lane;
    const uint4* ap = act_lds + slice;
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      if (t < nrows) {  // uniform
        const uint4 x0 = ap[(t * 2) * KU], x1 = ap[(t * 2 + 1) * KU];
        const uint32_t ad[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float& a = acc[kF8sRows - RPP + R][t];
        if constexpr (BLOCK) {
          const float s = sc[slice >> 3];
          float d = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) d = dot2_f16(wd[i], ad[i], d);
          a = __builtin_fmaf(d, s, a);
          asm volatile("" : "+v"(a));
        } else {
          float d = a;
#pragma unroll
          for (int i = 0; i < 8; ++i) d = dot2_f16(wd[i], ad[i], d);
          a = d;
          asm volatile("" : "+v"(a));
        }
      }
    }
  };
  auto period = [&]<bool REFILL>(uint4 (&buf)[PL], int p) {
    shift();
    const float* sc = s_sc + (SILU && p >= NPH ? KB : 0);
    int z = 0;
    asm volatile("" : "+s"(z));
    const uint4* ap = s_act + z;
    const uint8_t* nrp = we + (int64_t)wrow(REFILL ? p + 2 : p) * w_ld;
    [&]<int... J>(std::integer_sequence<int, J...>) {
      ((__builtin_amdgcn_sched_barrier(0), step.template operator()<J>(buf[J], sc, ap),
        REFILL ? (void)(buf[J] = reinterpret_cast<const uint4*>(
                            nrp + (int64_t)(J / PJ) * w_ld)[(J % PJ) * kWave + lane])
               : (void)0),
       ...);
    }(std::make_integer_sequence<int, PL>{});
  };

  if constexpr (NP == 1) {
    period.template operator()<false>(A, 0);
  } else {
#pragma unroll 1
    for (int p = 0; p < NP - 2; p += 2) {
      period.template operator()<true>(A, p);
      period.template operator()<true>(B, p + 1);
    }
    period.template operator()<false>(A, NP - 2);
    period.template operator()<false>(B, NP - 1);
  }

#pragma unroll
  for (int t = 0; t < TB; ++t) {
    if (t < nrows) {  // uniform
      float v[kF8sRows];
#pragma unroll
      for (int r = 0; r < kF8sRows; ++r) v[r] = acc[r][t];
      reduce_stage_n<8>(v, lane);
      reduce_stage_n<4>(v, lane);
      reduce_stage_n<2>(v, lane);
      reduce_stage_n<1>(v, lane);
      float sum = v[0] + xor_shuffle_f32(v[0], 16);  // row lane % 16
      if constexpr (!BLOCK) {
        const int h = SILU ? ((lane >> 3) & 1) : 0;
        const int r = lane & (HR - 1);
        sum *= s_sc[h * kBlkRows + wave * HR + r];
      }
      uint16_t* o = out + (int64_t)slot_t[t] * ldo + c0 + wave * HR;
      if constexpr (SILU) {
        const float u = xor_shuffle_f32(sum, 8);
        if (lane < 8) {
          const float y = strix_gate<ACT>(sum) * u;
          o[lane] = OUT_F16 ? f16_out(y) : (uint16_t)(pack_bf16x2(y, 0.f) & 0xFFFFu);
        }
      } else {
        if (lane < 16) o[lane] = (uint16_t)(pack_bf16x2(sum * tw[t], 0.f) & 0xFFFFu);
      }
    }
  }
}

// ------------------------------------------------------ bf16 streaming kernel
// Non-gated BF16 experts at decode sizes. A block owns one expert (plus one
// invalid-id block) and a tile of output columns. It gathers that expert's
// slots from topk_ids, stages their activation rows in LDS, and streams each
// weight row once per token group. Every lane accumulates a pair of BF16
// products with v_dot2_f32_bf16; the warp reduction leaves one FP32 sum per
// token. The grid and all route decisions are device-side, so capture is safe.
constexpr int kBf16DecMaxSlots = 256;
constexpr int kBf16DecWaves = 4;
constexpr int kBf16DecRowsPerWave = 4;
constexpr int kBf16DecBlockRows = kBf16DecWaves * kBf16DecRowsPerWave;

template <int TB, int ACT>
__global__ __launch_bounds__(kBf16DecWaves * kWave) void moe_bf16_decode_kernel(
    uint16_t* __restrict__ out, int64_t ldo, const uint16_t* __restrict__ act, int64_t lda,
    const uint16_t* __restrict__ w, int64_t w_es, int64_t w_ld,
    const int32_t* __restrict__ topk_ids, int slots, int a_top_k,
    const float* __restrict__ topk_w, int n, int k, int num_experts) {
  constexpr int kThreads = kBf16DecWaves * kWave;
  constexpr bool kRelu2 = ACT == kActRelu2NoMul;
  extern __shared__ __attribute__((aligned(16))) uint16_t s_act[];  // [TB][K]
  __shared__ int s_slots[kBf16DecMaxSlots];
  __shared__ int s_count;

  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const bool invalid_block = blockIdx.y == num_experts;
  const int expert = invalid_block ? -1 : blockIdx.y;
  if (tid == 0) {
    int count = 0;
    for (int s = 0; s < slots; ++s) {
      const int id = topk_ids[s];
      const bool take = invalid_block ? (id < 0 || id >= num_experts) : id == expert;
      if (take) s_slots[count++] = s;
    }
    s_count = count;
  }
  strix::barrier();
  const int count = s_count;
  if (count == 0) return;

  const int row0 = blockIdx.x * kBf16DecBlockRows;
  const int ku = k / 8;  // uint4 (eight BF16) pieces per activation row
  for (int base = 0; base < count; base += TB) {
    const int group_count = min(TB, count - base);
    if (!invalid_block) {
      for (int i = tid; i < group_count * ku; i += kThreads) {
        const int r = i / ku, v = i - r * ku;
        const int slot = s_slots[base + r];
        const int token = slot / a_top_k;
        const uint4 x = *reinterpret_cast<const uint4*>(act + int64_t(token) * lda + v * 8);
        *reinterpret_cast<uint4*>(s_act + int64_t(r) * k + v * 8) = x;
      }
    }
    strix::barrier();

    for (int rr = wave; rr < kBf16DecBlockRows; rr += kBf16DecWaves) {
      const int col = row0 + rr;
      if (col >= n) continue;
      float acc[TB];
#pragma unroll
      for (int t = 0; t < TB; ++t) acc[t] = 0.f;
      if (!invalid_block) {
        const uint16_t* wr = w + int64_t(expert) * w_es + int64_t(col) * w_ld;
        for (int k0 = 0; k0 < k; k0 += 64) {
          const uint32_t wp = *reinterpret_cast<const uint32_t*>(wr + k0 + lane * 2);
#pragma unroll
          for (int t = 0; t < TB; ++t) {
            if (t < group_count) {
              const uint32_t ap = *reinterpret_cast<const uint32_t*>(
                  s_act + int64_t(t) * k + k0 + lane * 2);
              acc[t] = dot2_bf16(wp, ap, acc[t]);
            }
          }
        }
      }
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        if (t < group_count) {
          const float sum = group_sum(acc[t]);
          if (lane == 0) {
            const int slot = s_slots[base + t];
            float y = invalid_block ? 0.f : sum;
            if constexpr (kRelu2) {
              y = y <= 0.f ? 0.f : y * y;
            } else if (!invalid_block && topk_w) {
              y *= topk_w[slot];
            }
            out[int64_t(slot) * ldo + col] =
                static_cast<uint16_t>(pack_bf16x2(y, 0.f) & 0xffffu);
          }
        }
      }
    }
    // The next group reuses the activation staging buffer.
    strix::barrier();
  }
}

struct Bf16DecodeArgs {
  uint16_t* out;
  int64_t ldo;
  const uint16_t* act;
  int64_t lda;
  const uint16_t* w;
  int64_t w_es, w_ld;
  const int32_t* topk_ids;
  int slots, a_top_k;
  const float* topk_w;
  int n, k, num_experts;
};

template <int TB, int ACT>
void launch_bf16_decode(const Bf16DecodeArgs& a, hipStream_t stream) {
  const dim3 grid((a.n + kBf16DecBlockRows - 1) / kBf16DecBlockRows, a.num_experts + 1);
  const size_t lds = size_t(TB) * a.k * 2;
  hipLaunchKernelGGL((moe_bf16_decode_kernel<TB, ACT>), grid,
                     dim3(kBf16DecWaves * kWave), lds, stream, a.out, a.ldo, a.act, a.lda,
                     a.w, a.w_es, a.w_ld, a.topk_ids, a.slots, a.a_top_k, a.topk_w, a.n,
                     a.k, a.num_experts);
}

template <int ACT>
void launch_bf16_decode_tb(const Bf16DecodeArgs& a, int tb, hipStream_t stream) {
  switch (tb) {
    case 1: return launch_bf16_decode<1, ACT>(a, stream);
    case 2: return launch_bf16_decode<2, ACT>(a, stream);
    case 4: return launch_bf16_decode<4, ACT>(a, stream);
    default: return launch_bf16_decode<8, ACT>(a, stream);
  }
}

struct DecodeArgs {
  uint16_t* out;
  int64_t ldo;
  const uint16_t* act;
  int64_t lda;
  int act_cvt;
  const uint8_t* w;
  int64_t w_es, w_ld;
  const void* w_scale;
  int s_type;
  int64_t s_es, s_rs;
  const int32_t* topk_ids;
  int slots, a_top_k;
  const float* topk_w;
  int n, k, num_experts;
  int gshift = 0;
};

template <bool BLOCK, int TB, int ACT, bool OUT_F16, bool I8 = false, bool U8_GRP = false>
void launch_one(const DecodeArgs& a, hipStream_t stream) {
  constexpr int kWaves = dec_waves<TB>();
  constexpr int kBlockRows = kWaves * 32;
  constexpr int kHalfRows = ACT != kActNone ? kWaves * 16 : kWaves * 32;
  const int cols = ACT != kActNone ? a.n / 2 : a.n;
  const dim3 grid(cols / kHalfRows, a.slots);
  const size_t lds =
      size_t(TB) * a.k * 2 +
      (U8_GRP ? size_t(kBlockRows) * (size_t(a.k) >> a.gshift) * sizeof(float) : 0);
  hipLaunchKernelGGL((moe_decode_kernel<BLOCK, TB, ACT, OUT_F16, I8, U8_GRP>), grid,
                     dim3(kWaves * kWave), lds, stream, a.out, a.ldo, a.act, a.lda,
                     a.act_cvt, a.w, a.w_es, a.w_ld, a.w_scale, a.s_type, a.s_es, a.s_rs,
                     a.topk_ids, a.slots, a.a_top_k, a.topk_w, a.n, a.k, a.num_experts,
                     a.gshift);
}

template <bool BLOCK, int TB, bool I8 = false, bool U8_GRP = false>
void launch_act(const DecodeArgs& a, int act, bool out_f16, hipStream_t stream) {
  if (act == kActNone) return launch_one<BLOCK, TB, kActNone, false, I8, U8_GRP>(a, stream);
  if constexpr (!I8) {
    if (out_f16) {
      if (act == kActSilu) return launch_one<BLOCK, TB, kActSilu, true, false, false>(a, stream);
      return launch_one<BLOCK, TB, kActGeluTanh, true, false, false>(a, stream);
    }
  }
  if (act == kActSilu) return launch_one<BLOCK, TB, kActSilu, false, I8, U8_GRP>(a, stream);
  return launch_one<BLOCK, TB, kActGeluTanh, false, I8, U8_GRP>(a, stream);
}

template <bool BLOCK, bool I8 = false, bool U8_GRP = false>
void launch_tb(const DecodeArgs& a, int tb, int act, bool out_f16, hipStream_t stream) {
  switch (tb) {
    case 1: return launch_act<BLOCK, 1, I8, U8_GRP>(a, act, out_f16, stream);
    case 2: return launch_act<BLOCK, 2, I8, U8_GRP>(a, act, out_f16, stream);
    case 4: return launch_act<BLOCK, 4, I8, U8_GRP>(a, act, out_f16, stream);
    case 8: return launch_act<BLOCK, 8, I8, U8_GRP>(a, act, out_f16, stream);
    default: return launch_act<BLOCK, 16, I8, U8_GRP>(a, act, out_f16, stream);
  }
}


template <bool BLOCK, int KU, int ACT, int TB, bool OUT_F16>
void launch_fp8_stream(const DecodeArgs& a, hipStream_t stream) {
  constexpr int kBlkRows = kF8sWaves * (ACT != kActNone ? kF8sRows / 2 : kF8sRows);
  const int cols = ACT != kActNone ? a.n / 2 : a.n;
  const dim3 grid(cols / kBlkRows, a.slots);
  hipLaunchKernelGGL((moe_fp8_stream_kernel<BLOCK, KU, ACT, TB, OUT_F16>), grid,
                     dim3(kF8sWaves * kWave), 0, stream, a.out, a.ldo, a.act, a.lda,
                     a.act_cvt, a.w, a.w_es, a.w_ld, a.w_scale, a.s_type,
                     a.s_es, a.s_rs, a.topk_ids, a.slots, a.a_top_k, a.topk_w, a.n / 2,
                     a.num_experts);
}

template <bool BLOCK, int KU, int ACT, bool OUT_F16>
void launch_fp8_stream_tb(const DecodeArgs& a, int tb, hipStream_t stream) {
  if (tb == 1) return launch_fp8_stream<BLOCK, KU, ACT, 1, OUT_F16>(a, stream);
  if (tb == 2) return launch_fp8_stream<BLOCK, KU, ACT, 2, OUT_F16>(a, stream);
  return launch_fp8_stream<BLOCK, KU, ACT, 4, OUT_F16>(a, stream);
}

// The streaming kernel takes this call: block or per-channel scales, the
// shapes it is instantiated for, w13 at <= 2 tokens and w2 at <= 4
// (Qwen4-35B-A3B FP8 experts under a CUDA graph, us per layer,
// moe_decode_kernel / this: w13 90.3 / 86.1 at 1 token, 165.7 / 159.2 at 2,
// 298.9 / 301.8 at 4; w2 49.9 / 46.0, 93.1 / 90.0, 166.0 / 159.4).
// STRIX_MOE_FP8_STREAM=0 keeps the kernel above (read once).
bool fp8_stream_ok(int64_t tokens, int ac, int64_t k, int64_t n) {
  static const bool on = [] {
    const char* v = std::getenv("STRIX_MOE_FP8_STREAM");
    return !(v && *v == '0');
  }();
  if (!on || tokens > 4) return false;
  if (ac == kActSilu)
    return tokens <= 2 && k == 2048 && (n / 2) % (kF8sWaves * kF8sRows / 2) == 0;
  if (ac == kActNone) return k == 512 && n % (kF8sWaves * kF8sRows) == 0;
  return false;
}

bool aligned16(const torch::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

template <int KU, int ACT, int TB, int GRP = 128, bool LUT16 = false, bool H128 = false>
void launch_w4_stream(const DecodeArgs& a, hipStream_t stream) {
  constexpr int kBlkRows = kW4sWaves * (ACT != kActNone ? kW4sRows / 2 : kW4sRows);
  const int cols = ACT != kActNone ? a.n / 2 : a.n;
  const dim3 grid(cols / kBlkRows, a.slots);
  hipLaunchKernelGGL((moe_w4_stream_kernel<KU, ACT, TB, GRP, LUT16, H128>), grid,
                     dim3(kW4sWaves * kWave), 0, stream, a.out, a.ldo, a.act, a.lda, a.w, a.w_es,
                     static_cast<const uint16_t*>(a.w_scale), int(a.s_type == kScaleF16),
                     a.s_es, a.topk_ids, a.slots, a.a_top_k, a.topk_w, a.n / 2,
                     a.num_experts);
}

template <int KU, int ACT, int GRP = 128, bool LUT16 = false, bool H128 = false>
void launch_w4_stream_tb(const DecodeArgs& a, int tb, hipStream_t stream) {
  if (tb == 1) return launch_w4_stream<KU, ACT, 1, GRP, LUT16, H128>(a, stream);
  if (tb == 2) return launch_w4_stream<KU, ACT, 2, GRP, LUT16, H128>(a, stream);
  return launch_w4_stream<KU, ACT, 4, GRP, LUT16, H128>(a, stream);
}

}  // namespace

// out[slot] = epilogue(act[slot / a_top_k] @ w[topk_ids[slot]]^T) for every
// routed slot of <= 16 tokens (mode "w4" / "w4_lut16": <= 128). mode:
// "bf16", "fp8_raw", "w4" or "w4_lut16"; activation: "silu" / "gelu_tanh"
// (gated w13: out is [slots, N/2]), "relu2_no_mul" (full-width square(relu(C))),
// or "none" (w2: out is [slots, N], times topk_weights when given).
void moe_decode(torch::Tensor& out, const torch::Tensor& act, const torch::Tensor& w,
                const std::optional<torch::Tensor>& w_scale, const torch::Tensor& topk_ids,
                const std::optional<torch::Tensor>& topk_weights, int64_t a_top_k,
                c10::string_view mode, c10::string_view activation) {
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.dim() == 2 &&
                  topk_ids.is_contiguous(),
              "topk_ids: contiguous int32 [T, top_k]");
  const int64_t tokens = topk_ids.size(0), slots = tokens * topk_ids.size(1);
  const bool bf16 = mode == "bf16";
  TORCH_CHECK(bf16 || mode == "fp8_raw" || mode == "w4" || mode == "w4_lut16" ||
                  mode == "w4_lut16_h128" || mode == "i8_w8a16" || mode == "u8_w8a16",
              "mode must be bf16, fp8_raw, w4, w4_lut16, w4_lut16_h128, i8_w8a16 or u8_w8a16, "
              "got ",
              mode);
  const bool w4_lut16_h128 = mode == "w4_lut16_h128";
  const bool w4_lut16 = mode == "w4_lut16" || w4_lut16_h128;
  const bool w4 = mode == "w4" || w4_lut16;
  const bool i8 = mode == "i8_w8a16";
  const bool u8_grp = mode == "u8_w8a16";
  TORCH_CHECK(tokens <= (w4 ? kW4DecMaxTokens : kDecMaxTokens), "moe_decode takes at most ",
              w4 ? kW4DecMaxTokens : kDecMaxTokens, " tokens in mode ", mode);
  if (slots == 0) return;
  const int ac = activation == "none"          ? kActNone
                 : activation == "silu"        ? kActSilu
                 : activation == "gelu_tanh"   ? kActGeluTanh
                 : activation == "relu2_no_mul" ? kActRelu2NoMul
                                                : -1;
  const bool gated = ac == kActSilu || ac == kActGeluTanh;
  TORCH_CHECK(ac >= 0, "activation must be none, silu, gelu_tanh or relu2_no_mul, got ",
              activation);
  if (bf16)
    TORCH_CHECK(ac == kActNone || ac == kActRelu2NoMul,
                "bf16 mode takes activation none or relu2_no_mul");
  const at::ScalarType w_type =
      bf16 ? at::kBFloat16 : (w4 || u8_grp) ? at::kByte : i8 ? at::kChar : at::kFloat8_e4m3fn;
  TORCH_CHECK(w.scalar_type() == w_type && w.dim() == 3 && w.stride(2) == 1 &&
                  (bf16 ? (w.stride(1) % 8 == 0 && w.stride(0) % 8 == 0)
                        : (w.stride(1) % 16 == 0 && w.stride(0) % 16 == 0)) &&
                  aligned16(w),
              "w: ",
              bf16 ? "bf16 [E, N, K]"
              : w4 ? "uint8 [E, N, K/2]"
              : u8_grp ? "uint8 [E, N, K]"
              : i8 ? "int8 [E, N, K]"
                   : "float8_e4m3fn [E, N, K]",
              ", unit last stride, 16-byte aligned rows");
  const int64_t e = w.size(0), n = w.size(1), k = w4 ? 2 * w.size(2) : w.size(2);
  TORCH_CHECK(k % 16 == 0 && (!bf16 || k % 64 == 0),
              "K must be a multiple of 16 (64 in bf16 mode)");
  TORCH_CHECK(bf16 ? n % 64 == 0 : n % 128 == 0,
              bf16 ? "N must be a multiple of 64 in bf16 mode" : "N must be a multiple of 128");
  TORCH_CHECK(out.dim() == 2 && out.stride(1) == 1 && out.size(0) >= slots &&
                  out.size(1) == (gated ? n / 2 : n),
              "out: [>= T * top_k, gated activation ? N / 2 : N] with unit column stride");
  const bool out_f16 = out.scalar_type() == at::kHalf;
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 ||
                  (out_f16 && !w4 && !i8 && !u8_grp && !bf16 && gated),
              "out: bf16 (fp16 only for an fp8_raw w13 GEMM)");
  TORCH_CHECK(act.dim() == 2 && act.stride(1) == 1 && act.size(1) == k && aligned16(act) &&
                  act.stride(0) % 8 == 0,
              "act: [rows, K], unit column stride, 16-byte aligned rows");
  const bool act_f16 = act.scalar_type() == at::kHalf;
  TORCH_CHECK(act.scalar_type() == at::kBFloat16 || (act_f16 && !w4 && !i8 && !u8_grp && !bf16),
              "act: bf16 (fp16 only in fp8_raw mode)");
  TORCH_CHECK(a_top_k >= 1 && (slots - 1) / a_top_k < act.size(0),
              "act has fewer rows than T * top_k / a_top_k");
  if (bf16) {
    TORCH_CHECK(!w_scale.has_value(), "bf16 mode does not take w_scale");
  } else {
    TORCH_CHECK(w_scale.has_value(), "moe_decode needs w_scale");
  }
  if (topk_weights) {
    TORCH_CHECK(!gated && (!bf16 || ac == kActNone),
                "topk_weights apply to the w2 GEMM (activation none)");
    TORCH_CHECK(topk_weights->scalar_type() == at::kFloat && topk_weights->is_contiguous() &&
                    topk_weights->numel() >= slots,
                "topk_weights: contiguous fp32 [T * top_k]");
  }
  auto stream = at::hip::getCurrentHIPStream();

  if (bf16) {
    TORCH_CHECK(slots <= kBf16DecMaxSlots, "bf16 moe_decode takes at most ",
                kBf16DecMaxSlots, " routed slots");
    int tb = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8;
    while (tb > 1 && int64_t(tb) * k * 2 > kActLdsBudget) tb /= 2;
    TORCH_CHECK(k * 2 <= kActLdsBudget, "K too large for bf16 moe_decode");
    const Bf16DecodeArgs a{reinterpret_cast<uint16_t*>(out.data_ptr()), out.stride(0),
                           reinterpret_cast<const uint16_t*>(act.data_ptr()), act.stride(0),
                           reinterpret_cast<const uint16_t*>(w.data_ptr()), w.stride(0),
                           w.stride(1), topk_ids.data_ptr<int32_t>(), int(slots), int(a_top_k),
                           topk_weights ? topk_weights->data_ptr<float>() : nullptr, int(n),
                           int(k), int(e)};
    if (ac == kActRelu2NoMul)
      launch_bf16_decode_tb<kActRelu2NoMul>(a, tb, stream);
    else
      launch_bf16_decode_tb<kActNone>(a, tb, stream);
    return;
  }
  const auto& s = *w_scale;

  if (w4) {
    // The streaming kernel's shapes: group 128 (w13 K = 2560 / 2048 silu, w2
    // K = 640 / 512), group 64 (w13 K = 2048 silu, w2 K = 512), group 32
    // (w13 K = 2560 / 2048 silu or 2816 gelu_tanh, w2 K = 1536 / 704 / 640 / 512)
    // or group 16 (w13 K = 2048 silu, w2 K = 512), 16-bit scales, contiguous
    // weight and scale rows.
    const int64_t grp =
        (s.dim() == 3 && s.size(2) > 0 && k % s.size(2) == 0) ? (k / s.size(2)) : 0;
    const bool g128_silu =
        grp == 128 && ac == kActSilu && (k == 2560 || k == 2048) && (n / 2) % (kW4sWaves * 8) == 0;
    const bool g128_none =
        grp == 128 && ac == kActNone && (k == 640 || k == 512) && n % (kW4sWaves * 16) == 0;
    const bool g64_silu =
        grp == 64 && ac == kActSilu && (k == 2560 || k == 2048) && (n / 2) % (kW4sWaves * 8) == 0;
    const bool g64_none =
        grp == 64 && ac == kActNone && (k == 640 || k == 512) && n % (kW4sWaves * 16) == 0;
    const bool g32_silu =
        grp == 32 && ac == kActSilu && (k == 2560 || k == 2048) && (n / 2) % (kW4sWaves * 8) == 0;
    const bool g32_gelu =
        grp == 32 && ac == kActGeluTanh && k == 2816 && (n / 2) % (kW4sWaves * 8) == 0;
    const bool g32_none =
        grp == 32 && ac == kActNone && (k == 1536 || k == 704 || k == 640 || k == 512) &&
        n % (kW4sWaves * 16) == 0;
    const bool g16_silu =
        grp == 16 && ac == kActSilu && k == 2048 && (n / 2) % (kW4sWaves * 8) == 0;
    const bool g16_none =
        grp == 16 && ac == kActNone && k == 512 && n % (kW4sWaves * 16) == 0;
    const bool shape_ok =
        w4_lut16 ? (g32_silu || (g32_none && (k == 512 || k == 640)) || g16_silu || g16_none)
                 : (g128_silu || g128_none || g64_silu || g64_none || g32_silu || g32_gelu ||
                    g32_none || g16_silu || g16_none);
    TORCH_CHECK(shape_ok &&
                    (s.scalar_type() == at::kBFloat16 || s.scalar_type() == at::kHalf) &&
                    s.dim() == 3 && s.size(0) == e && s.size(1) == n && s.size(2) == k / grp &&
                    s.stride(2) == 1 && s.stride(1) == k / grp && s.stride(0) % 2 == 0 &&
                    reinterpret_cast<uintptr_t>(s.data_ptr()) % 4 == 0 &&
                    w.stride(1) == k / 2,
                "w4: w13 K = 2560 / 2048 with silu (group 16 / 32 / 64 / 128) or 2816 with "
                "gelu_tanh (group 32), w2 K = 640 / 512 (group 16 / 32 / 64 / 128) or 704 / 1536 "
                "(group 32), bf16 / fp16 scales [E, N, K / group] with contiguous rows, "
                "contiguous weight rows");
    const DecodeArgs a{reinterpret_cast<uint16_t*>(out.data_ptr()),
                       out.stride(0),
                       reinterpret_cast<const uint16_t*>(act.data_ptr()),
                       act.stride(0),
                       0,
                       reinterpret_cast<const uint8_t*>(w.data_ptr()),
                       w.stride(0),
                       w.stride(1),
                       s.data_ptr(),
                       s.scalar_type() == at::kHalf ? kScaleF16 : kScaleBf16,
                       s.stride(0),
                       s.stride(1),
                       topk_ids.data_ptr<int32_t>(),
                       int(slots),
                       int(a_top_k),
                       topk_weights ? topk_weights->data_ptr<float>() : nullptr,
                       int(n),
                       int(k),
                       int(e)};
    // Token width 1 at one token, 2 up to 16 tokens (an expert named by more
    // tokens than that streams once per two), 4 above (verify steps: a
    // sequence's 3-4 tokens share experts; Qwen4-35B-A3B at 24 / 32 / 64
    // tokens, half of each token's experts shared with the one before:
    // 744.5 / 944.7 / 1560.4 us per layer against 782.4 / 1018.0 / 1851.7 at
    // width 2), or min(tokens rounded up, STRIX_MOE_W4_DECODE_TB, 4) when that
    // cap is set (read per call; compose passes it empty when unset). The
    // width does not change a token's outputs.
    int tbs = tokens <= 1 ? 1 : tokens <= 16 ? 2 : 4;
    // Fine-grained g=16 / g=32 w13 (K=2048/2560, E=256/512): TB=4 needs 24-32 KiB
    // LDS and higher VGPRs (<= 3-4 waves/SIMD), losing 13-34% to TB=2 across
    // T=20..64 even with 50% consecutive-token expert sharing; w2 (6-8 KiB LDS)
    // still wins with TB=4. g=32 K=2048 crosses over to TB=4 above T=32.
    if ((g32_silu && k == 2560) || g16_silu) {
      if (tbs > 2) tbs = 2;
    } else if (g32_silu && k == 2048 && tokens <= 32 && tbs > 2) {
      tbs = 2;
    }
    const char* cap = std::getenv("STRIX_MOE_W4_DECODE_TB");
    if (cap && *cap) {
      const int c = std::atoi(cap);
      tbs = tokens <= 1 ? 1 : tokens <= 2 ? 2 : 4;
      while (tbs > 1 && c > 0 && tbs > c) tbs /= 2;
    }
    if (w4_lut16_h128) {
      if (g32_silu && k == 2560)
        launch_w4_stream_tb<80, kActSilu, 32, true, true>(a, tbs, stream);
      else if (g32_silu)
        launch_w4_stream_tb<64, kActSilu, 32, true, true>(a, tbs, stream);
      else if (g16_silu)
        launch_w4_stream_tb<64, kActSilu, 16, true, true>(a, tbs, stream);
      else if (g16_none)
        launch_w4_stream_tb<16, kActNone, 16, true, true>(a, tbs, stream);
      else if (k == 640)
        launch_w4_stream_tb<20, kActNone, 32, true, true>(a, tbs, stream);
      else
        launch_w4_stream_tb<16, kActNone, 32, true, true>(a, tbs, stream);
      return;
    }
    if (w4_lut16) {
      if (g32_silu && k == 2560)
        launch_w4_stream_tb<80, kActSilu, 32, true>(a, tbs, stream);
      else if (g32_silu)
        launch_w4_stream_tb<64, kActSilu, 32, true>(a, tbs, stream);
      else if (g16_silu)
        launch_w4_stream_tb<64, kActSilu, 16, true>(a, tbs, stream);
      else if (g16_none)
        launch_w4_stream_tb<16, kActNone, 16, true>(a, tbs, stream);
      else if (k == 640)
        launch_w4_stream_tb<20, kActNone, 32, true>(a, tbs, stream);
      else
        launch_w4_stream_tb<16, kActNone, 32, true>(a, tbs, stream);
      return;
    }
    if (g128_silu && k == 2560)
      launch_w4_stream_tb<80, kActSilu>(a, tbs, stream);
    else if (g128_silu)
      launch_w4_stream_tb<64, kActSilu>(a, tbs, stream);
    else if (g64_silu && k == 2560)
      launch_w4_stream_tb<80, kActSilu, 64>(a, tbs, stream);
    else if (g64_silu)
      launch_w4_stream_tb<64, kActSilu, 64>(a, tbs, stream);
    else if (g32_silu && k == 2560)
      launch_w4_stream_tb<80, kActSilu, 32>(a, tbs, stream);
    else if (g32_silu)
      launch_w4_stream_tb<64, kActSilu, 32>(a, tbs, stream);
    else if (g16_silu)
      launch_w4_stream_tb<64, kActSilu, 16>(a, tbs, stream);
    else if (g32_gelu)
      launch_w4_stream_tb<88, kActGeluTanh, 32>(a, tbs, stream);
    else if (g32_none && k == 1536)
      launch_w4_stream_tb<48, kActNone, 32>(a, tbs, stream);
    else if (g32_none && k == 704)
      launch_w4_stream_tb<22, kActNone, 32>(a, tbs, stream);
    else if (g32_none && k == 640)
      launch_w4_stream_tb<20, kActNone, 32>(a, tbs, stream);
    else if (g32_none)
      launch_w4_stream_tb<16, kActNone, 32>(a, tbs, stream);
    else if (g16_none)
      launch_w4_stream_tb<16, kActNone, 16>(a, tbs, stream);
    else if (g64_none && k == 640)
      launch_w4_stream_tb<20, kActNone, 64>(a, tbs, stream);
    else if (g64_none)
      launch_w4_stream_tb<16, kActNone, 64>(a, tbs, stream);
    else if (k == 640)
      launch_w4_stream_tb<20, kActNone>(a, tbs, stream);
    else
      launch_w4_stream_tb<16, kActNone>(a, tbs, stream);
    return;
  }

  if (u8_grp) {
    TORCH_CHECK(ac != kActRelu2NoMul, "u8_w8a16 takes activation none, silu or gelu_tanh");
    const int64_t grp =
        (s.dim() == 3 && s.size(2) > 0 && k % s.size(2) == 0) ? (k / s.size(2)) : 0;
    TORCH_CHECK((grp == 16 || grp == 32 || grp == 64 || grp == 128) &&
                    (s.scalar_type() == at::kFloat || s.scalar_type() == at::kBFloat16 ||
                     s.scalar_type() == at::kHalf) &&
                    s.size(0) == e && s.size(1) == n && s.stride(2) == 1,
                "u8_w8a16 scales: fp32 / bf16 / fp16 [E, N, K / group] with group in "
                "{16, 32, 64, 128} and contiguous last dim");
    const int s_type = s.scalar_type() == at::kFloat      ? kScaleF32
                       : s.scalar_type() == at::kBFloat16 ? kScaleBf16
                                                          : kScaleF16;
    const int ks = int(k / grp);
    auto lds_bytes = [&](int t) {
      const int waves = t >= 8 ? 4 : 2;
      return int64_t(t) * k * 2 + int64_t(waves * 32) * ks * 4;
    };
    int tb = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : tokens <= 8 ? 8 : 16;
    while (tb > 1 && lds_bytes(tb) > kActLdsBudget) tb /= 2;
    TORCH_CHECK(lds_bytes(1) <= kActLdsBudget, "K / group too large for u8_w8a16 moe_decode");
    const DecodeArgs a{reinterpret_cast<uint16_t*>(out.data_ptr()),
                       out.stride(0),
                       reinterpret_cast<const uint16_t*>(act.data_ptr()),
                       act.stride(0),
                       0,
                       reinterpret_cast<const uint8_t*>(w.data_ptr()),
                       w.stride(0),
                       w.stride(1),
                       s.data_ptr(),
                       s_type,
                       s.stride(0),
                       s.stride(1),
                       topk_ids.data_ptr<int32_t>(),
                       int(slots),
                       int(a_top_k),
                       topk_weights ? topk_weights->data_ptr<float>() : nullptr,
                       int(n),
                       int(k),
                       int(e),
                       __builtin_ctz(unsigned(grp))};
    launch_tb<false, true, true>(a, tb, ac, false, stream);
    return;
  }

  int s_type = kScaleF32;
  int64_t s_es = 0, s_rs = 0;
  const bool block = s.dim() == 3 && s.size(1) != n;
  TORCH_CHECK(!(i8 && block), "i8_w8a16 takes per-channel scales, not block scales");
  if (block) {
    TORCH_CHECK(s.scalar_type() == at::kFloat && s.is_contiguous() && s.size(0) == e &&
                    s.size(1) == n / kScaleBlock && s.size(2) == k / kScaleBlock &&
                    k % kScaleBlock == 0 && k / kScaleBlock <= kMaxKBlocks,
                "block scales: contiguous fp32 [E, N/128, K/128], K % 128 == 0, K <= 8192");
    TORCH_CHECK(ac == kActNone || (n / 2) % kScaleBlock == 0,
                "block scales with a fused activation need N/2 % 128 == 0");
    s_es = s.stride(0);
    s_rs = s.stride(1);
  } else {
    TORCH_CHECK((s.scalar_type() == at::kFloat || s.scalar_type() == at::kBFloat16 ||
                 s.scalar_type() == at::kHalf) &&
                    s.is_contiguous() && s.numel() == e * n,
                "channel scales: contiguous fp32 / bf16 / fp16, one per output channel");
    s_type = s.scalar_type() == at::kFloat      ? kScaleF32
             : s.scalar_type() == at::kBFloat16 ? kScaleBf16
                                                : kScaleF16;
    s_es = n;
  }

  // Token width of a block: the batch rounded up to a power of two, halved
  // until its activation rows fit the LDS budget (an expert named by more
  // tokens than the width streams once per width).
  int tb = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : tokens <= 8 ? 8 : 16;
  while (tb > 1 && int64_t(tb) * k * 2 > kActLdsBudget) tb /= 2;
  TORCH_CHECK(k * 2 <= kActLdsBudget, "K too large for moe_decode");

  const DecodeArgs a{reinterpret_cast<uint16_t*>(out.data_ptr()),
                     out.stride(0),
                     reinterpret_cast<const uint16_t*>(act.data_ptr()),
                     act.stride(0),
                     act_f16 ? 0 : 1,
                     reinterpret_cast<const uint8_t*>(w.data_ptr()),
                     w.stride(0),
                     w.stride(1),
                     s.data_ptr(),
                     s_type,
                     s_es,
                     s_rs,
                     topk_ids.data_ptr<int32_t>(),
                     int(slots),
                     int(a_top_k),
                     topk_weights ? topk_weights->data_ptr<float>() : nullptr,
                     int(n),
                     int(k),
                     int(e)};
  if (i8) {
    launch_tb<false, true>(a, tb, ac, false, stream);
    return;
  }
  if (fp8_stream_ok(tokens, ac, k, n)) {
    const int stb = tokens <= 1 ? 1 : tokens <= 2 ? 2 : 4;
    if (ac == kActSilu) {
      if (block) {
        if (out_f16)
          launch_fp8_stream_tb<true, 128, kActSilu, true>(a, stb, stream);
        else
          launch_fp8_stream_tb<true, 128, kActSilu, false>(a, stb, stream);
      } else {
        if (out_f16)
          launch_fp8_stream_tb<false, 128, kActSilu, true>(a, stb, stream);
        else
          launch_fp8_stream_tb<false, 128, kActSilu, false>(a, stb, stream);
      }
    } else {
      if (block)
        launch_fp8_stream_tb<true, 32, kActNone, false>(a, stb, stream);
      else
        launch_fp8_stream_tb<false, 32, kActNone, false>(a, stb, stream);
    }
    return;
  }
  if (block)
    launch_tb<true>(a, tb, ac, out_f16, stream);
  else
    launch_tb<false>(a, tb, ac, out_f16, stream);
}

}  // namespace strix
