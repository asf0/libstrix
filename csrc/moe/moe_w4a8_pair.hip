// SPDX-License-Identifier: GPL-3.0-only
// Both expert GEMMs of the moe_w4a8 route (int4 weights, int8 activations per
// (row, 128-element group), iu8 WMMA) in three launches, bit-identical to
// moe_act_quant_i8 + moe_gemm_w4a8 (w13, gate-and-mul) + moe_act_quant_i8 +
// moe_gemm_w4a8 (w2, routing weights):
//
//   1. act_quant_p(x)     -> qa [T, K] int8, sa [T, K/128], ns [T, K/128]
//   2. w13 GEMM            -> q2 [slots, N/2] int8, sa2, ns2 (no bf16 h)
//   3. w2 GEMM             -> cache3 [slots, H] bf16
//
// What differs from moe_gemm_w4a8, none of it changing a bit of the result:
//   - The int4 weights go to the WMMA as unsigned nibbles (0..15) instead of
//     q - 8: two ANDs and a shift per 8 values. The -8 is exact integer
//     arithmetic, sum_k a_k (w_k - 8) = sum_k a_k w_k - 8 sum_k a_k, so each
//     group's i32 accumulator starts at ns = kBias - 8 * sum_k a_k (from the
//     quantizer) instead of 0. The nibbles of one packed word come out as
//     (k0 k2 k4 k6) (k1 k3 k5 k7); the quantizers write the activations in
//     that order within every 8 values, so the products pair up again.
//   - kBias = 0x4B400000 in the accumulator makes as_float(acc) - 12582912.f
//     equal float(sum) exactly (|sum| < 2^22), so the fold is a subtract and
//     an FMA (VOPD-pairable) instead of a convert.
//   - w13's epilogue quantizes its own output (each 64x256 tile holds 128
//     outputs per row, exactly one group) with moe_act_quant_i8's arithmetic
//     on the bf16-rounded values: no bf16 intermediate and no second
//     quantize launch.
//   - 16-row fragments after a block's last valid row (the expert's padding)
//     take no WMMA, fold or store (the live count is dispatched outside the
//     K loop; computed from one wave ballot with a single barrier).
//   - Group weight scales are loaded raw (uint16_t) ahead of the next step's
//     A/B loads and converted to fp32 only right before the fold, so global
//     loads stay in flight across all 8 k-tiles of WMMAs without vmcnt stalls.
//   - s_ns and s_sa are stored parity-grouped in LDS (even rows 0..7, odd rows
//     8..15 per 16-row fragment) so each wave reads 8 values with two
//     16-byte ds_read_b128 broadcasts instead of eight ds_read_b32s.
//   - STRIX_MOE_W4A8_CFG (0..9, default 1) selects between w13 and w2 tile /
//     wave / register-streaming variants at bm=64 (all bit-identical).
#include <ATen/hip/HIPContext.h>
#include <hip/hip_fp16.h>
#include <torch/all.h>

#include <cstdlib>
#include <type_traits>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kGK = 128;               // K per main-loop step: one quantization group
constexpr int kKT = kGK / 16;          // 16-wide WMMA k-tiles per step
constexpr int kPitch = kGK + 16;       // LDS bytes per tile row
constexpr int32_t kBias = 0x4B400000;  // 12582912.f
constexpr float kBiasF = 12582912.f;

typedef int32_t v4i32 __attribute__((ext_vector_type(4)));
typedef int32_t v8i32 __attribute__((ext_vector_type(8)));

enum PairMode : int { kPW13Silu = 0, kPW13Gelu = 1, kPW2 = 2 };

int env_int(const char* name, int def) {
  const char* s = std::getenv(name);
  if (!s || !*s) return def;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  return (end && end != s) ? int(v) : def;
}

template <int MODE>
__device__ __forceinline__ float pair_gate(float g) {
  if constexpr (MODE == kPW13Silu) {
    return g / (1.f + __expf(-g));
  } else {
    const float z = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    return 0.5f * g * (2.f - 2.f / (__expf(2.f * z) + 1.f));
  }
}

__device__ __forceinline__ float cvt_sw(uint16_t sraw, int s_f16) {
  return s_f16 ? __half2float(*reinterpret_cast<const __half*>(&sraw))
               : __uint_as_float(uint32_t(sraw) << 16);
}

__device__ __forceinline__ uint32_t permx(uint32_t x) {
  return __builtin_amdgcn_permlanex16(x, x, permlane_identity_lo, permlane_identity_hi, false,
                                      false);
}

template <int MAX, int N = 0, class F>
__device__ __forceinline__ void dispatch_count(int n, F&& f) {
  if constexpr (N == MAX) {
    f(std::integral_constant<int, N>{});
  } else {
    if (n == N)
      f(std::integral_constant<int, N>{});
    else
      dispatch_count<MAX, N + 1>(n, f);
  }
}

// One 16-lane team quantizes one (row, group) of 8 values a lane, as
// moe_act_quant_i8_kernel does; writes the 8 bytes in nibble order
// (q0 q2 q4 q6 q1 q3 q5 q7), and lane 0 the scale and kBias - 8 * sum(q).
// Strides 8, 4, 2, 1 stay inside each 16-lane half, so xor_shuffle_* is bit
// for bit identical to __shfl_xor(..., off, 16) without ds_bpermute LDS hops.
__device__ __forceinline__ void quant_team(const float (&v)[8], int l, int8_t* q8, float* s_out,
                                           int32_t* ns_out) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
  for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, xor_shuffle_f32(amax, off));
  const float s = amax > 1e-30f ? amax / 127.f : 1.f;
  const float inv = 1.f / s;
  int qi[8];
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    qi[i] = max(-127, min(127, __float2int_rn(v[i] * inv)));
    sum += qi[i];
  }
#pragma unroll
  for (int off = 8; off >= 1; off >>= 1) sum += xor_shuffle_b32(sum, off);
  const uint32_t w0 = uint32_t(qi[0] & 0xff) | uint32_t(qi[2] & 0xff) << 8 |
                      uint32_t(qi[4] & 0xff) << 16 | uint32_t(qi[6] & 0xff) << 24;
  const uint32_t w1 = uint32_t(qi[1] & 0xff) | uint32_t(qi[3] & 0xff) << 8 |
                      uint32_t(qi[5] & 0xff) << 16 | uint32_t(qi[7] & 0xff) << 24;
  *reinterpret_cast<uint2*>(q8) = make_uint2(w0, w1);
  if (l == 0) {
    *s_out = s;
    *ns_out = kBias - 8 * sum;
  }
}

template <int T>
__global__ __launch_bounds__(T) void act_quant_p_kernel(const uint16_t* __restrict__ x,
                                                        int64_t ldx, int8_t* __restrict__ q,
                                                        float* __restrict__ sa,
                                                        int32_t* __restrict__ ns, int64_t rows,
                                                        int k_dim) {
  const int groups = k_dim / kGK;
  const int64_t gi = int64_t(blockIdx.x) * (T / 16) + threadIdx.x / 16;
  if (gi >= rows * groups) return;  // whole 16-lane teams leave together
  const int64_t row = gi / groups;
  const int g = int(gi % groups), l = threadIdx.x % 16;
  const uint4 raw = *reinterpret_cast<const uint4*>(x + row * ldx + g * kGK + l * 8);
  const uint32_t wd[4] = {raw.x, raw.y, raw.z, raw.w};
  float v[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[2 * i] = __uint_as_float(wd[i] << 16);
    v[2 * i + 1] = __uint_as_float(wd[i] & 0xffff0000u);
  }
  quant_team(v, l, q + row * k_dim + g * kGK + l * 8, sa + row * groups + g,
             ns + row * groups + g);
}

template <int T>
__global__ __launch_bounds__(T) void fp32_to_bf16_kernel(const float* __restrict__ src,
                                                         uint16_t* __restrict__ dst, int64_t ldc,
                                                         int64_t tokens, int hidden) {
  const int64_t vecs_per_row = hidden / 8;
  const int64_t idx = int64_t(blockIdx.x) * T + threadIdx.x;
  if (idx >= tokens * vecs_per_row) return;
  const float* p = src + idx * 8;
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  const uint4 packed = make_uint4(pack_bf16x2(a.x, a.y), pack_bf16x2(a.z, a.w),
                                  pack_bf16x2(b.x, b.y), pack_bf16x2(b.z, b.w));
  const int64_t dst_off =
      (ldc == hidden) ? idx * 8 : (idx / vecs_per_row) * ldc + (idx % vecs_per_row) * 8;
  *reinterpret_cast<uint4*>(dst + dst_off) = packed;
}

// B-in-LDS kernel: coalesced A (8 lanes/128B row) and B (4 lanes/64B row)
// staged through LDS with pitch 144 B. Group scales are prefetched raw before
// each load(g + 1) and converted only at the fold so A/B loads stay in flight
// across all 8 k-tiles of WMMAs.
template <int BM, int BN, int WAVES_M, int WAVES_N, int MODE, int WAVES_PER_EU,
          bool ATOMIC_OUT = false>
__global__ __launch_bounds__(WAVES_M * WAVES_N * kWave)
    __attribute__((amdgpu_waves_per_eu(WAVES_PER_EU))) void w4a8_pair_gemm_kernel(
        const int8_t* __restrict__ qa, const float* __restrict__ sa,
        const int32_t* __restrict__ ns, const uint8_t* __restrict__ w,
        const uint16_t* __restrict__ scales, const int32_t* __restrict__ sorted_ids,
        const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ num_post_padded,
        const float* __restrict__ topk_w, uint16_t* __restrict__ c, float* __restrict__ out_f32,
        int64_t ldc, int8_t* __restrict__ q2, float* __restrict__ sa2, int32_t* __restrict__ ns2,
        int64_t num_valid, int top_k, int reduce_top_k, int k_dim, int s_f16, int64_t ldw,
        int64_t lds_n, int64_t w_expert_stride, int64_t s_expert_stride, int n_half) {
  constexpr bool kW13 = MODE != kPW2;
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kChunksA = BM * 8;  // 16-byte int8 pieces of the A step (8 a row)
  constexpr int kChunksB = BN * 4;  // 16-byte int4 pieces of the W step (4 a row)
  static_assert(kChunksA % kThreads == 0 && kChunksB % kThreads == 0);
  static_assert(kThreads >= BM, "liveness ballot needs at least BM threads");
  constexpr int kLoadsA = kChunksA / kThreads;
  constexpr int kLoadsB = kChunksB / kThreads;
  static_assert(FM >= 1 && FN >= 1 && TM % 16 == 0 && TN % 16 == 0);
  static_assert(!kW13 || (BN == 256 && WAVES_N % 2 == 0),
                "w13: 128 outputs per row per block (one group), even wave split");
  constexpr int kBufA = BM * kPitch, kBufB = BN * kPitch;
  constexpr int kHalf = BN / 2;
  constexpr int kHPitch = kHalf + 8;  // bf16 (uint16_t) pitch, 16-byte aligned
  constexpr int kUpBytes = BM * kHalf * 4;
  constexpr int kOutPitch = BN + 8;  // w2: bf16 out tile pitch
  constexpr int kOutBytes = ATOMIC_OUT ? 0 : BM * kOutPitch * 2;
  constexpr int kBuf = (kBufA + kBufB) > (kW13 ? kUpBytes : kOutBytes)
                           ? (kBufA + kBufB)
                           : (kW13 ? kUpBytes : kOutBytes);
  constexpr int kLiveWords = (BM + 31) / 32;
  __shared__ __attribute__((aligned(16))) int8_t s_buf[kBuf];
  int8_t* s_a = s_buf;
  int8_t* s_b = s_buf + kBufA;
  __shared__ int32_t s_sid[BM];
  __shared__ __attribute__((aligned(16))) float s_sa[BM];
  __shared__ __attribute__((aligned(16))) int32_t s_ns[BM];
  __shared__ uint32_t s_live[kLiveWords];

  const int mb = blockIdx.y;
  if (mb * BM >= *num_post_padded) return;
  const int expert = expert_ids[mb];
  if (expert < 0) return;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int half = lane / 16;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;
  const int groups = k_dim / kGK;

  bool row_ok = false;
  if (tid < BM) {
    const int32_t sid = sorted_ids[mb * BM + tid];
    row_ok = sid < num_valid;
    s_sid[tid] = row_ok ? sid : -1;
  }
  {
    const uint32_t bal = __builtin_amdgcn_ballot_w32(row_ok);
    if ((tid & 31) == 0 && tid < BM) s_live[tid >> 5] = bal;
  }
  strix::barrier();
  int nfrag = 0;
#pragma unroll
  for (int wi = 0; wi < kLiveWords; ++wi) {
    const uint32_t b = s_live[wi];
    if (b & 0xFFFFu) nfrag = 2 * wi + 1;
    if (b >> 16) nfrag = 2 * wi + 2;
  }
  nfrag = __builtin_amdgcn_readfirstlane(nfrag);
  if (nfrag == 0) return;
  const int na = min(FM, max(0, (nfrag - wm + WAVES_M - 1) / WAVES_M));
  auto frow = [&](int i) { return (i * WAVES_M + wm) * 16; };

  const uint8_t* const w_exp = w + int64_t(expert) * w_expert_stride;
  const uint16_t* const s_exp = scales + int64_t(expert) * s_expert_stride;
  auto w_row = [&](int brow) -> int64_t {
    const int64_t base = kW13 ? n0 / 2 : n0;
    const bool up = kW13 && brow >= BN / 2;
    return base + (up ? int64_t(n_half - BN / 2) : 0) + brow;
  };

  // Per-thread 32-bit offsets, fixed across steps. Padding rows point to token
  // 0 so loads run branch-free; a WMMA output row depends only on its own A
  // row, and padding rows are never written in the epilogue.
  uint32_t a_off[kLoadsA];
#pragma unroll
  for (int i = 0; i < kLoadsA; ++i) {
    const int ch = tid + i * kThreads;
    const int32_t sid = s_sid[ch / 8];
    a_off[i] = uint32_t(sid >= 0 ? int64_t(sid / top_k) * k_dim + (ch % 8) * 16 : (ch % 8) * 16);
  }
  uint32_t w_off[kLoadsB];
#pragma unroll
  for (int i = 0; i < kLoadsB; ++i) {
    const int ch = tid + i * kThreads;
    w_off[i] = uint32_t(w_row(ch / 4) * ldw + (ch % 4) * 16);
  }
  const uint32_t sa_row =
      uint32_t(tid < BM && s_sid[tid] >= 0 ? int64_t(s_sid[tid] / top_k) * groups : 0);
  uint32_t s_off[FN];
#pragma unroll
  for (int j = 0; j < FN; ++j)
    s_off[j] = uint32_t(w_row(wn * TN + j * 16 + acc_col(lane)) * lds_n);

  v4i32 ra[kLoadsA];
  uint4 rb[kLoadsB];
  float rsa = 0.f;
  int32_t rns = 0;
  auto load = [&](int g) {
    const uint32_t gk = uint32_t(g * kGK);
    const uint32_t gkh = uint32_t(g * (kGK / 2));
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i)
      ra[i] = *reinterpret_cast<const v4i32*>(qa + (a_off[i] + gk));
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i)
      rb[i] = *reinterpret_cast<const uint4*>(w_exp + (w_off[i] + gkh));
    if (tid < BM) {
      const uint32_t sg = sa_row + uint32_t(g);
      rsa = sa[sg];
      rns = ns[sg];
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      *reinterpret_cast<v4i32*>(s_a + (ch / 8) * kPitch + (ch % 8) * 16) = ra[i];
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      // 32 nibbles = k-tiles 2p and 2p+1 of this row; per 8 values the low
      // nibbles (k0 k2 k4 k6) then the high ones (k1 k3 k5 k7).
      const uint32_t m = 0x0F0F0F0Fu;
      const uint4 v = rb[i];
      int8_t* dst = s_b + (ch / 4) * kPitch + (ch % 4) * 32;
      *reinterpret_cast<uint4*>(dst) =
          make_uint4(v.x & m, (v.x >> 4) & m, v.y & m, (v.y >> 4) & m);
      *reinterpret_cast<uint4*>(dst + 16) =
          make_uint4(v.z & m, (v.z >> 4) & m, v.w & m, (v.w >> 4) & m);
    }
    if (tid < BM) {
      const int p_idx = (tid & ~15) + ((tid & 1) << 3) + ((tid & 15) >> 1);
      s_sa[p_idx] = rsa;
      s_ns[p_idx] = rns;
    }
  };

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};

  uint16_t sw_raw[FN] = {};
  uint16_t swn_raw[FN] = {};

  auto step_mma = [&](auto na_c) {
    constexpr int NA = decltype(na_c)::value;
    if constexpr (NA > 0) {
      v8i32 init[NA];
#pragma unroll
      for (int i = 0; i < NA; ++i) {
        const v4i32 n0 = *reinterpret_cast<const v4i32*>(&s_ns[frow(i) + half * 8]);
        const v4i32 n1 = *reinterpret_cast<const v4i32*>(&s_ns[frow(i) + half * 8 + 4]);
        init[i] = v8i32{n0[0], n0[1], n0[2], n0[3], n1[0], n1[1], n1[2], n1[3]};
      }
      v8i32 acci[NA][FN];
#pragma unroll
      for (int t = 0; t < kKT; ++t) {
        v4i32 fa[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i)
          fa[i] = *reinterpret_cast<const v4i32*>(s_a + (frow(i) + lane % 16) * kPitch + t * 16);
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          const v4i32 fb = *reinterpret_cast<const v4i32*>(
              s_b + (wn * TN + j * 16 + lane % 16) * kPitch + t * 16);
#pragma unroll
          for (int i = 0; i < NA; ++i)
            acci[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                true, fa[i], false, fb, t == 0 ? init[i] : acci[i][j], false);
        }
      }
      float sw[FN];
#pragma unroll
      for (int j = 0; j < FN; ++j) sw[j] = cvt_sw(sw_raw[j], s_f16);
#pragma unroll
      for (int i = 0; i < NA; ++i) {
        const float4 s0 = *reinterpret_cast<const float4*>(&s_sa[frow(i) + half * 8]);
        const float4 s1 = *reinterpret_cast<const float4*>(&s_sa[frow(i) + half * 8 + 4]);
        const float sr[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float s_row = sr[e];
#pragma unroll
          for (int j = 0; j < FN; ++j)
            acc[i][j][e] += (__int_as_float(acci[i][j][e]) - kBiasF) * (s_row * sw[j]);
        }
      }
    }
  };

  if (na > 0) {
#pragma unroll
    for (int j = 0; j < FN; ++j) sw_raw[j] = s_exp[s_off[j]];
  }
  load(0);
  store();
  strix::barrier();
  for (int g = 0; g < groups; ++g) {
    const bool more = g + 1 < groups;
    if (more) {
      if (na > 0) {
#pragma unroll
        for (int j = 0; j < FN; ++j) swn_raw[j] = s_exp[s_off[j] + uint32_t(g + 1)];
      }
      load(g + 1);
    }
    dispatch_count<FM>(na, [&](auto na_c) { step_mma(na_c); });
    if (more) {
      strix::barrier();
      store();
      if (na > 0) {
#pragma unroll
        for (int j = 0; j < FN; ++j) sw_raw[j] = swn_raw[j];
      }
      strix::barrier();
    } else if constexpr (kW13 || !ATOMIC_OUT) {
      strix::barrier();
    }
  }

  // acc[i][j][e] = C[row frow(i) + acc_row(e)][n wn*TN + j*16 + col]
  if constexpr (kW13) {
    float* s_up = reinterpret_cast<float*>(s_buf);  // [BM][kHalf]
    const bool up = wn >= WAVES_N / 2;
    const int col0 = (up ? wn - WAVES_N / 2 : wn) * TN;
    if (up) {
#pragma unroll
      for (int i = 0; i < FM; ++i) {
        if (i >= na) continue;
#pragma unroll
        for (int e = 0; e < 8; ++e)
#pragma unroll
          for (int j = 0; j < FN; ++j)
            s_up[(frow(i) + acc_row(e, lane)) * kHalf + col0 + j * 16 + acc_col(lane)] =
                acc[i][j][e];
      }
    }
    strix::barrier();
    if (!up) {
#pragma unroll
      for (int i = 0; i < FM; ++i) {
        if (i >= na) continue;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = frow(i) + acc_row(e, lane);
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const float u = s_up[r * kHalf + col0 + j * 16 + acc_col(lane)];
            const uint32_t hb = pack_bf16x2(pair_gate<MODE>(acc[i][j][e]) * u, 0.f) << 16;
            acc[i][j][e] = __uint_as_float(hb);
          }
        }
      }
    }
    strix::barrier();
    uint16_t* s_h = reinterpret_cast<uint16_t*>(s_buf);  // [BM][kHPitch]
    static_assert(BM * kHPitch * 2 <= kBuf);
    if (!up) {
#pragma unroll
      for (int i = 0; i < FM; ++i) {
        if (i >= na) continue;
#pragma unroll
        for (int e = 0; e < 8; ++e)
#pragma unroll
          for (int j = 0; j < FN; ++j)
            s_h[(frow(i) + acc_row(e, lane)) * kHPitch + col0 + j * 16 + acc_col(lane)] =
                static_cast<uint16_t>(__float_as_uint(acc[i][j][e]) >> 16);
      }
    }
    strix::barrier();
    const int team = tid / 16, l = tid % 16;
    const int out_groups = n_half / kHalf;
    for (int r = team; r < nfrag * 16; r += kThreads / 16) {
      const int32_t sid = s_sid[r];
      if (sid < 0) continue;
      const uint4 raw = *reinterpret_cast<const uint4*>(s_h + r * kHPitch + l * 8);
      const uint32_t wd[4] = {raw.x, raw.y, raw.z, raw.w};
      float v[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[2 * i] = __uint_as_float(wd[i] << 16);
        v[2 * i + 1] = __uint_as_float(wd[i] & 0xffff0000u);
      }
      quant_team(v, l, q2 + int64_t(sid) * n_half + blockIdx.x * kHalf + l * 8,
                 sa2 + int64_t(sid) * out_groups + blockIdx.x,
                 ns2 + int64_t(sid) * out_groups + blockIdx.x);
    }
  } else if constexpr (ATOMIC_OUT) {
    const int col_base = n0 + wn * TN + acc_col(lane);
#pragma unroll
    for (int i = 0; i < FM; ++i) {
      if (i >= na) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = frow(i) + acc_row(e, lane);
        const int32_t sid = s_sid[r];
        if (sid < 0) continue;
        const float scale = topk_w ? topk_w[sid] : 1.f;
        float* dst = out_f32 + int64_t(uint32_t(sid) / uint32_t(reduce_top_k)) * ldc + col_base;
#pragma unroll
        for (int j = 0; j < FN; ++j) atomicAdd(dst + j * 16, acc[i][j][e] * scale);
      }
    }
  } else {
    uint16_t* s_c = reinterpret_cast<uint16_t*>(s_buf);  // [BM][kOutPitch]
#pragma unroll
    for (int i = 0; i < FM; ++i) {
      if (i >= na) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = frow(i) + acc_row(e, lane);
        const int32_t sid = s_sid[r];
        const float scale = sid >= 0 && topk_w ? topk_w[sid] : 1.f;
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          const uint32_t packed = pack_bf16x2(acc[i][j][e] * scale, 0.f);
          s_c[r * kOutPitch + wn * TN + j * 16 + acc_col(lane)] =
              static_cast<uint16_t>(packed & 0xffffu);
        }
      }
    }
    strix::barrier();
    constexpr int kPieces = BN / 8;  // 16-byte pieces per row
    for (int p = tid; p < nfrag * 16 * kPieces; p += kThreads) {
      const int r = p / kPieces, q = p % kPieces;
      const int32_t sid = s_sid[r];
      if (sid < 0) continue;
      *reinterpret_cast<uint4*>(c + int64_t(sid) * ldc + n0 + q * 8) =
          *reinterpret_cast<const uint4*>(s_c + r * kOutPitch + q * 8);
    }
  }
}

// Design C: WAVES_M x WAVES_N waves, each owning TM = BM/WAVES_M rows x
// TN = BN/WAVES_N columns. A (int8) is double-buffered in LDS (one barrier per
// step); each wave reads its own weight columns straight from global into
// registers (16-byte pieces, two k-tiles each), so B takes no LDS, no staging
// and no barrier.
//   - SPLIT: whole 128-byte weight lines across lane halves swapped with
//     v_permlanex16 (2 K-steps per load, requires 4-chunk rb).
//   - STREAM_RB: 2-chunk rb[FN][2] ring (halves B register footprint; loads
//     A(g+1) and swn(g+1) after p=1 so every VMEM consumer drains the oldest
//     entry in the FIFO with zero head-of-line blocking).
//   - TWO_PASS_EPI (w13): runs the epilogue in two BM/2-row passes to keep
//     LDS <= 2 * BM * kPitch (e.g., 19.3 KiB for BM=64 WAVES_M=1 -> 8 w/EU,
//     and 38.5 KiB for BM=128 WAVES_M=2).
template <int BM, int BN, int WAVES_M, int WAVES_N, int MODE, bool SPLIT, bool STREAM_RB,
          bool TWO_PASS_EPI, int WAVES_PER_EU, bool ATOMIC_OUT = false>
__global__ __launch_bounds__(WAVES_M * WAVES_N * kWave)
    __attribute__((amdgpu_waves_per_eu(WAVES_PER_EU))) void w4a8_pair_gemm_c_kernel(
        const int8_t* __restrict__ qa, const float* __restrict__ sa,
        const int32_t* __restrict__ ns, const uint8_t* __restrict__ w,
        const uint16_t* __restrict__ scales, const int32_t* __restrict__ sorted_ids,
        const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ num_post_padded,
        const float* __restrict__ topk_w, uint16_t* __restrict__ c, float* __restrict__ out_f32,
        int64_t ldc, int8_t* __restrict__ q2, float* __restrict__ sa2, int32_t* __restrict__ ns2,
        int64_t num_valid, int top_k, int reduce_top_k, int k_dim, int s_f16, int64_t ldw,
        int64_t lds_n, int64_t w_expert_stride, int64_t s_expert_stride, int n_half) {
  constexpr bool kW13 = MODE != kPW2;
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kChunksA = BM * 8;
  static_assert(kChunksA % kThreads == 0 && FM >= 1 && FN >= 1 && TM % 16 == 0 && TN % 16 == 0);
  static_assert(kThreads >= BM, "liveness ballot needs at least BM threads");
  static_assert(!(SPLIT && STREAM_RB), "SPLIT requires 4-chunk rb");
  constexpr int kLoadsA = kChunksA / kThreads;
  static_assert(!kW13 || (BN == 256 && WAVES_N % 2 == 0),
                "w13: 128 outputs per row per block (one group), even wave split");
  static_assert(!TWO_PASS_EPI || (kW13 && (WAVES_M == 2 || (BM == 64 && WAVES_M == 1 && FM == 4))));
  constexpr int kBufA = BM * kPitch;
  constexpr int kHalf = BN / 2;
  constexpr int kHPitch = kHalf + 8;  // bf16 (uint16_t) pitch, 16-byte aligned
  constexpr int kEpiRows = (kW13 && TWO_PASS_EPI) ? (BM / 2) : BM;
  constexpr int kUpBytes = kEpiRows * kHalf * 4;
  constexpr int kHBytes = kEpiRows * kHPitch * 2;
  constexpr int kOutPitch = BN + 8;
  constexpr int kOutBytes = ATOMIC_OUT ? 0 : BM * kOutPitch * 2;
  constexpr int kEpi = kW13 ? (kUpBytes > kHBytes ? kUpBytes : kHBytes) : kOutBytes;
  constexpr int kBuf = 2 * kBufA > kEpi ? 2 * kBufA : kEpi;
  constexpr int kLiveWords = (BM + 31) / 32;
  __shared__ __attribute__((aligned(16))) int8_t s_buf[kBuf];
  __shared__ int32_t s_sid[BM];
  __shared__ __attribute__((aligned(16))) float s_sa[2][BM];
  __shared__ __attribute__((aligned(16))) int32_t s_ns[2][BM];
  __shared__ uint32_t s_live[kLiveWords];

  const int mb = blockIdx.y;
  if (mb * BM >= *num_post_padded) return;
  const int expert = expert_ids[mb];
  if (expert < 0) return;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int half = lane / 16;
  const int wm = wave / WAVES_N, wn = wave % WAVES_N;
  const int groups = k_dim / kGK;

  bool row_ok = false;
  if (tid < BM) {
    const int32_t sid = sorted_ids[mb * BM + tid];
    row_ok = sid < num_valid;
    s_sid[tid] = row_ok ? sid : -1;
  }
  {
    const uint32_t bal = __builtin_amdgcn_ballot_w32(row_ok);
    if ((tid & 31) == 0 && tid < BM) s_live[tid >> 5] = bal;
  }
  strix::barrier();
  int nfrag = 0;
#pragma unroll
  for (int wi = 0; wi < kLiveWords; ++wi) {
    const uint32_t b = s_live[wi];
    if (b & 0xFFFFu) nfrag = 2 * wi + 1;
    if (b >> 16) nfrag = 2 * wi + 2;
  }
  nfrag = __builtin_amdgcn_readfirstlane(nfrag);
  if (nfrag == 0) return;
  const int na = min(FM, max(0, (nfrag - wm + WAVES_M - 1) / WAVES_M));
  auto frow = [&](int i) { return (i * WAVES_M + wm) * 16; };

  const uint8_t* const w_exp = w + int64_t(expert) * w_expert_stride;
  const uint16_t* const s_exp = scales + int64_t(expert) * s_expert_stride;
  auto w_row = [&](int brow) -> int64_t {
    const int64_t base = kW13 ? n0 / 2 : n0;
    const bool up = kW13 && brow >= BN / 2;
    return base + (up ? int64_t(n_half - BN / 2) : 0) + brow;
  };
  uint32_t a_off[kLoadsA];
#pragma unroll
  for (int i = 0; i < kLoadsA; ++i) {
    const int ch = tid + i * kThreads;
    const int32_t sid = s_sid[ch / 8];
    a_off[i] = uint32_t(sid >= 0 ? int64_t(sid / top_k) * k_dim + (ch % 8) * 16 : (ch % 8) * 16);
  }
  const uint32_t sa_row =
      uint32_t(tid < BM && s_sid[tid] >= 0 ? int64_t(s_sid[tid] / top_k) * groups : 0);
  // This lane's weight columns (lanes 16-31 repeat 0-15, as the WMMA wants).
  uint32_t w_off[FN];
  uint32_t s_off[FN];
#pragma unroll
  for (int j = 0; j < FN; ++j) {
    const int64_t r = w_row(wn * TN + j * 16 + lane % 16);
    w_off[j] = uint32_t(r * ldw);
    s_off[j] = uint32_t(r * lds_n);
  }

  v4i32 ra[kLoadsA];
  float rsa = 0.f;
  int32_t rns = 0;
  auto load_a = [&](int g) {
    const uint32_t gk = uint32_t(g * kGK);
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i)
      ra[i] = *reinterpret_cast<const v4i32*>(qa + (a_off[i] + gk));
    if (tid < BM) {
      const uint32_t sg = sa_row + uint32_t(g);
      rsa = sa[sg];
      rns = ns[sg];
    }
  };
  auto store_a = [&](int buf) {
    int8_t* s_a = s_buf + buf * kBufA;
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      *reinterpret_cast<v4i32*>(s_a + (ch / 8) * kPitch + (ch % 8) * 16) = ra[i];
    }
    if (tid < BM) {
      const int p_idx = (tid & ~15) + ((tid & 1) << 3) + ((tid & 15) >> 1);
      s_sa[buf][p_idx] = rsa;
      s_ns[buf][p_idx] = rns;
    }
  };

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};

  auto ld_b = [&](int j, int p, int g) -> uint4 {
    if constexpr (SPLIT) {
      const uint32_t off = w_off[j] + uint32_t((g / 2) * kGK + half * (kGK / 2) + p * 16);
      return *reinterpret_cast<const uint4*>(w_exp + off);
    } else {
      const uint32_t off = w_off[j] + uint32_t(g * (kGK / 2) + p * 16);
      return *reinterpret_cast<const uint4*>(w_exp + off);
    }
  };

  constexpr int kRbSlots = STREAM_RB ? 2 : 4;
  uint4 rb[FN][kRbSlots];
  uint16_t sw_raw[FN] = {};
  uint16_t swn_raw[FN] = {};
  if (na > 0) {
#pragma unroll
    for (int j = 0; j < FN; ++j) sw_raw[j] = s_exp[s_off[j]];
  }
  load_a(0);
  if (na > 0) {
#pragma unroll
    for (int j = 0; j < FN; ++j) {
#pragma unroll
      for (int p = 0; p < kRbSlots; ++p) rb[j][p] = ld_b(j, p, 0);
    }
  }
  store_a(0);
  strix::barrier();

  for (int g = 0; g < groups; ++g) {
    const int buf = g & 1;
    const bool more = g + 1 < groups;
    if constexpr (!STREAM_RB) {
      if (more) {
        if (na > 0) {
#pragma unroll
          for (int j = 0; j < FN; ++j) swn_raw[j] = s_exp[s_off[j] + uint32_t(g + 1)];
        }
        load_a(g + 1);
      }
    }
    const int8_t* s_a = s_buf + buf * kBufA;
    dispatch_count<FM>(na, [&](auto na_c) {
      constexpr int NA = decltype(na_c)::value;
      if constexpr (NA == 0) {
        if constexpr (STREAM_RB) {
          if (more) load_a(g + 1);
        }
      } else {
        v8i32 acci[NA][FN];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          if constexpr (STREAM_RB) {
            if (p == 2 && more) {
#pragma unroll
              for (int j = 0; j < FN; ++j) swn_raw[j] = s_exp[s_off[j] + uint32_t(g + 1)];
              load_a(g + 1);
            }
          }
          const int slot = STREAM_RB ? (p & 1) : p;
          uint4 vb[FN];
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            uint4 v = rb[j][slot];
            if constexpr (SPLIT) {
              const uint4 o = make_uint4(permx(v.x), permx(v.y), permx(v.z), permx(v.w));
              const bool own = half == buf;
              v = make_uint4(own ? v.x : o.x, own ? v.y : o.y, own ? v.z : o.z, own ? v.w : o.w);
              if (buf && more) rb[j][slot] = ld_b(j, p, g + 1);
            } else if constexpr (STREAM_RB) {
              if (p < 2)
                rb[j][slot] = ld_b(j, p + 2, g);
              else if (more)
                rb[j][slot] = ld_b(j, p - 2, g + 1);
            } else {
              if (more) rb[j][slot] = ld_b(j, p, g + 1);
            }
            vb[j] = v;
          }
#pragma unroll
          for (int tt = 0; tt < 2; ++tt) {
            const int t = 2 * p + tt;
            const uint32_t m = 0x0F0F0F0Fu;
            v4i32 fb[FN];
#pragma unroll
            for (int j = 0; j < FN; ++j) {
              const uint32_t a0 = tt == 0 ? vb[j].x : vb[j].z;
              const uint32_t a1 = tt == 0 ? vb[j].y : vb[j].w;
              fb[j] = v4i32{int(a0 & m), int((a0 >> 4) & m), int(a1 & m), int((a1 >> 4) & m)};
            }
#pragma unroll
            for (int i = 0; i < NA; ++i) {
              const v4i32 fa = *reinterpret_cast<const v4i32*>(
                  s_a + (frow(i) + lane % 16) * kPitch + t * 16);
              if (t == 0) {
                const v4i32 n0 = *reinterpret_cast<const v4i32*>(&s_ns[buf][frow(i) + half * 8]);
                const v4i32 n1 =
                    *reinterpret_cast<const v4i32*>(&s_ns[buf][frow(i) + half * 8 + 4]);
                const v8i32 init = {n0[0], n0[1], n0[2], n0[3], n1[0], n1[1], n1[2], n1[3]};
#pragma unroll
                for (int j = 0; j < FN; ++j)
                  acci[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, false, fb[j],
                                                                          init, false);
              } else {
#pragma unroll
                for (int j = 0; j < FN; ++j)
                  acci[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, false, fb[j],
                                                                          acci[i][j], false);
              }
            }
          }
        }
        float sw[FN];
#pragma unroll
        for (int j = 0; j < FN; ++j) sw[j] = cvt_sw(sw_raw[j], s_f16);
#pragma unroll
        for (int i = 0; i < NA; ++i) {
          const float4 s0 = *reinterpret_cast<const float4*>(&s_sa[buf][frow(i) + half * 8]);
          const float4 s1 = *reinterpret_cast<const float4*>(&s_sa[buf][frow(i) + half * 8 + 4]);
          const float sr[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float s_row = sr[e];
#pragma unroll
            for (int j = 0; j < FN; ++j)
              acc[i][j][e] += (__int_as_float(acci[i][j][e]) - kBiasF) * (s_row * sw[j]);
          }
        }
      }
    });
    if (more) {
      store_a(buf ^ 1);
      if (na > 0) {
#pragma unroll
        for (int j = 0; j < FN; ++j) sw_raw[j] = swn_raw[j];
      }
      strix::barrier();
    } else if constexpr (kW13 || !ATOMIC_OUT) {
      strix::barrier();
    }
  }

  // acc[i][j][e] = C[row frow(i) + acc_row(e)][n wn*TN + j*16 + col]
  if constexpr (kW13) {
    const bool up = wn >= WAVES_N / 2;
    const int col0 = (up ? wn - WAVES_N / 2 : wn) * TN;
    const int team = tid / 16, l = tid % 16;
    const int out_groups = n_half / kHalf;
    if constexpr (!TWO_PASS_EPI) {
      // Single-pass epilogue for all BM rows (BM=64, WAVES_M=1 or 2).
      float* s_up = reinterpret_cast<float*>(s_buf);  // [BM][kHalf]
      if (up) {
#pragma unroll
        for (int i = 0; i < FM; ++i) {
          if (i >= na) continue;
#pragma unroll
          for (int e = 0; e < 8; ++e)
#pragma unroll
            for (int j = 0; j < FN; ++j)
              s_up[(frow(i) + acc_row(e, lane)) * kHalf + col0 + j * 16 + acc_col(lane)] =
                  acc[i][j][e];
        }
      }
      strix::barrier();
      if (!up) {
#pragma unroll
        for (int i = 0; i < FM; ++i) {
          if (i >= na) continue;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int r = frow(i) + acc_row(e, lane);
#pragma unroll
            for (int j = 0; j < FN; ++j) {
              const float u = s_up[r * kHalf + col0 + j * 16 + acc_col(lane)];
              const uint32_t hb = pack_bf16x2(pair_gate<MODE>(acc[i][j][e]) * u, 0.f) << 16;
              acc[i][j][e] = __uint_as_float(hb);
            }
          }
        }
      }
      strix::barrier();
      uint16_t* s_h = reinterpret_cast<uint16_t*>(s_buf);  // [BM][kHPitch]
      if (!up) {
#pragma unroll
        for (int i = 0; i < FM; ++i) {
          if (i >= na) continue;
#pragma unroll
          for (int e = 0; e < 8; ++e)
#pragma unroll
            for (int j = 0; j < FN; ++j)
              s_h[(frow(i) + acc_row(e, lane)) * kHPitch + col0 + j * 16 + acc_col(lane)] =
                  static_cast<uint16_t>(__float_as_uint(acc[i][j][e]) >> 16);
        }
      }
      strix::barrier();
      for (int r = team; r < nfrag * 16; r += kThreads / 16) {
        const int32_t sid = s_sid[r];
        if (sid < 0) continue;
        const uint4 raw = *reinterpret_cast<const uint4*>(s_h + r * kHPitch + l * 8);
        const uint32_t wd[4] = {raw.x, raw.y, raw.z, raw.w};
        float v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          v[2 * i] = __uint_as_float(wd[i] << 16);
          v[2 * i + 1] = __uint_as_float(wd[i] & 0xffff0000u);
        }
        quant_team(v, l, q2 + int64_t(sid) * n_half + blockIdx.x * kHalf + l * 8,
                   sa2 + int64_t(sid) * out_groups + blockIdx.x,
                   ns2 + int64_t(sid) * out_groups + blockIdx.x);
      }
    } else if constexpr (WAVES_M == 2) {
      // Two-pass epilogue by wave row (BM=128, TM=64 rows per pass).
      for (int h = 0; h < WAVES_M; ++h) {
        const int nh = min(FM, max(0, (nfrag - h + WAVES_M - 1) / WAVES_M));
        if (nh == 0) continue;
        if (h > 0) strix::barrier();
        float* s_up = reinterpret_cast<float*>(s_buf);  // [TM][kHalf]
        if (wm == h && up) {
#pragma unroll
          for (int i = 0; i < FM; ++i) {
            if (i >= na) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e)
#pragma unroll
              for (int j = 0; j < FN; ++j)
                s_up[(i * 16 + acc_row(e, lane)) * kHalf + col0 + j * 16 + acc_col(lane)] =
                    acc[i][j][e];
          }
        }
        strix::barrier();
        if (wm == h && !up) {
#pragma unroll
          for (int i = 0; i < FM; ++i) {
            if (i >= na) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const int lr = i * 16 + acc_row(e, lane);
#pragma unroll
              for (int j = 0; j < FN; ++j) {
                const float u = s_up[lr * kHalf + col0 + j * 16 + acc_col(lane)];
                const uint32_t hb = pack_bf16x2(pair_gate<MODE>(acc[i][j][e]) * u, 0.f) << 16;
                acc[i][j][e] = __uint_as_float(hb);
              }
            }
          }
        }
        strix::barrier();
        uint16_t* s_h = reinterpret_cast<uint16_t*>(s_buf);  // [TM][kHPitch]
        if (wm == h && !up) {
#pragma unroll
          for (int i = 0; i < FM; ++i) {
            if (i >= na) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e)
#pragma unroll
              for (int j = 0; j < FN; ++j)
                s_h[(i * 16 + acc_row(e, lane)) * kHPitch + col0 + j * 16 + acc_col(lane)] =
                    static_cast<uint16_t>(__float_as_uint(acc[i][j][e]) >> 16);
          }
        }
        strix::barrier();
        for (int lr = team; lr < nh * 16; lr += kThreads / 16) {
          const int r = ((lr / 16) * WAVES_M + h) * 16 + (lr % 16);
          const int32_t sid = s_sid[r];
          if (sid < 0) continue;
          const uint4 raw = *reinterpret_cast<const uint4*>(s_h + lr * kHPitch + l * 8);
          const uint32_t wd[4] = {raw.x, raw.y, raw.z, raw.w};
          float v[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            v[2 * i] = __uint_as_float(wd[i] << 16);
            v[2 * i + 1] = __uint_as_float(wd[i] & 0xffff0000u);
          }
          quant_team(v, l, q2 + int64_t(sid) * n_half + blockIdx.x * kHalf + l * 8,
                     sa2 + int64_t(sid) * out_groups + blockIdx.x,
                     ns2 + int64_t(sid) * out_groups + blockIdx.x);
        }
      }
    } else {
      // Compact two-pass epilogue for BM=64 WAVES_M=1 (32 rows/pass, 19.3 KiB LDS).
      for (int pass = 0; pass < 2; ++pass) {
        const int f0 = pass * 2;
        const int nh = min(2, max(0, nfrag - f0));
        if (nh == 0) continue;
        if (pass > 0) strix::barrier();
        float* s_up = reinterpret_cast<float*>(s_buf);  // [32][kHalf]
        if (up) {
#pragma unroll
          for (int fi = 0; fi < 2; ++fi) {
            const int i = f0 + fi;
            if (i >= na) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e)
#pragma unroll
              for (int j = 0; j < FN; ++j)
                s_up[(fi * 16 + acc_row(e, lane)) * kHalf + col0 + j * 16 + acc_col(lane)] =
                    acc[i][j][e];
          }
        }
        strix::barrier();
        if (!up) {
#pragma unroll
          for (int fi = 0; fi < 2; ++fi) {
            const int i = f0 + fi;
            if (i >= na) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const int lr = fi * 16 + acc_row(e, lane);
#pragma unroll
              for (int j = 0; j < FN; ++j) {
                const float u = s_up[lr * kHalf + col0 + j * 16 + acc_col(lane)];
                const uint32_t hb = pack_bf16x2(pair_gate<MODE>(acc[i][j][e]) * u, 0.f) << 16;
                acc[i][j][e] = __uint_as_float(hb);
              }
            }
          }
        }
        strix::barrier();
        uint16_t* s_h = reinterpret_cast<uint16_t*>(s_buf);  // [32][kHPitch]
        if (!up) {
#pragma unroll
          for (int fi = 0; fi < 2; ++fi) {
            const int i = f0 + fi;
            if (i >= na) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e)
#pragma unroll
              for (int j = 0; j < FN; ++j)
                s_h[(fi * 16 + acc_row(e, lane)) * kHPitch + col0 + j * 16 + acc_col(lane)] =
                    static_cast<uint16_t>(__float_as_uint(acc[i][j][e]) >> 16);
          }
        }
        strix::barrier();
        for (int lr = team; lr < nh * 16; lr += kThreads / 16) {
          const int r = f0 * 16 + lr;
          const int32_t sid = s_sid[r];
          if (sid < 0) continue;
          const uint4 raw = *reinterpret_cast<const uint4*>(s_h + lr * kHPitch + l * 8);
          const uint32_t wd[4] = {raw.x, raw.y, raw.z, raw.w};
          float v[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            v[2 * i] = __uint_as_float(wd[i] << 16);
            v[2 * i + 1] = __uint_as_float(wd[i] & 0xffff0000u);
          }
          quant_team(v, l, q2 + int64_t(sid) * n_half + blockIdx.x * kHalf + l * 8,
                     sa2 + int64_t(sid) * out_groups + blockIdx.x,
                     ns2 + int64_t(sid) * out_groups + blockIdx.x);
        }
      }
    }
  } else if constexpr (ATOMIC_OUT) {
    const int col_base = n0 + wn * TN + acc_col(lane);
#pragma unroll
    for (int i = 0; i < FM; ++i) {
      if (i >= na) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = frow(i) + acc_row(e, lane);
        const int32_t sid = s_sid[r];
        if (sid < 0) continue;
        const float scale = topk_w ? topk_w[sid] : 1.f;
        float* dst = out_f32 + int64_t(uint32_t(sid) / uint32_t(reduce_top_k)) * ldc + col_base;
#pragma unroll
        for (int j = 0; j < FN; ++j) atomicAdd(dst + j * 16, acc[i][j][e] * scale);
      }
    }
  } else {
    uint16_t* s_c = reinterpret_cast<uint16_t*>(s_buf);  // [BM][kOutPitch]
#pragma unroll
    for (int i = 0; i < FM; ++i) {
      if (i >= na) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = frow(i) + acc_row(e, lane);
        const int32_t sid = s_sid[r];
        const float scale = sid >= 0 && topk_w ? topk_w[sid] : 1.f;
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          const uint32_t packed = pack_bf16x2(acc[i][j][e] * scale, 0.f);
          s_c[r * kOutPitch + wn * TN + j * 16 + acc_col(lane)] =
              static_cast<uint16_t>(packed & 0xffffu);
        }
      }
    }
    strix::barrier();
    constexpr int kPieces = BN / 8;
    for (int p = tid; p < nfrag * 16 * kPieces; p += kThreads) {
      const int r = p / kPieces, q = p % kPieces;
      const int32_t sid = s_sid[r];
      if (sid < 0) continue;
      *reinterpret_cast<uint4*>(c + int64_t(sid) * ldc + n0 + q * 8) =
          *reinterpret_cast<const uint4*>(s_c + r * kOutPitch + q * 8);
    }
  }
}

struct PairGemm {
  const int8_t* qa;
  const float* sa;
  const int32_t* ns;
  const uint8_t* w;
  const uint16_t* scales;
  const int32_t* sorted_ids;
  const int32_t* expert_ids;
  const int32_t* num_post_padded;
  const float* topk_w;
  uint16_t* c;
  float* out_f32;
  int64_t ldc;
  int8_t* q2;
  float* sa2;
  int32_t* ns2;
  int64_t num_valid;
  int top_k, reduce_top_k, k_dim, s_f16;
  int64_t ldw, lds_n, w_expert_stride, s_expert_stride;
  int n_half;
  bool split_b;  // kernel C: whole-line B loads (pays at few rows per expert)
  dim3 grid;
  hipStream_t stream;
};

template <int BM, int BN, int WM, int WN, int MODE, bool SPLIT, bool STREAM_RB, bool TWO_PASS_EPI,
          int WAVES_PER_EU, bool ATOMIC_OUT>
void run_c_kernel(const PairGemm& m) {
  w4a8_pair_gemm_c_kernel<BM, BN, WM, WN, MODE, SPLIT, STREAM_RB, TWO_PASS_EPI, WAVES_PER_EU,
                          ATOMIC_OUT><<<m.grid, WM * WN * kWave, 0, m.stream>>>(
      m.qa, m.sa, m.ns, m.w, m.scales, m.sorted_ids, m.expert_ids, m.num_post_padded, m.topk_w,
      m.c, m.out_f32, m.ldc, m.q2, m.sa2, m.ns2, m.num_valid, m.top_k, m.reduce_top_k, m.k_dim,
      m.s_f16, m.ldw, m.lds_n, m.w_expert_stride, m.s_expert_stride, m.n_half);
}

template <int BM, int BN, int WM, int WN, bool TWO_PASS_EPI, int WAVES_PER_EU>
void launch_w13_c_rb4(const PairGemm& m, bool gelu) {
  if (gelu) {
    if (m.split_b)
      run_c_kernel<BM, BN, WM, WN, kPW13Gelu, true, false, TWO_PASS_EPI, WAVES_PER_EU, false>(m);
    else
      run_c_kernel<BM, BN, WM, WN, kPW13Gelu, false, false, TWO_PASS_EPI, WAVES_PER_EU, false>(m);
  } else {
    if (m.split_b)
      run_c_kernel<BM, BN, WM, WN, kPW13Silu, true, false, TWO_PASS_EPI, WAVES_PER_EU, false>(m);
    else
      run_c_kernel<BM, BN, WM, WN, kPW13Silu, false, false, TWO_PASS_EPI, WAVES_PER_EU, false>(m);
  }
}

template <int BM, int BN, int WM, int WN, bool TWO_PASS_EPI, int WAVES_PER_EU>
void launch_w13_c_rb2(const PairGemm& m, bool gelu) {
  if (gelu)
    run_c_kernel<BM, BN, WM, WN, kPW13Gelu, false, true, TWO_PASS_EPI, WAVES_PER_EU, false>(m);
  else
    run_c_kernel<BM, BN, WM, WN, kPW13Silu, false, true, TWO_PASS_EPI, WAVES_PER_EU, false>(m);
}

template <int BM, int BN, int WM, int WN, int WAVES_PER_EU>
void launch_w2_c(const PairGemm& m) {
  if (m.out_f32)
    run_c_kernel<BM, BN, WM, WN, kPW2, false, true, false, WAVES_PER_EU, true>(m);
  else
    run_c_kernel<BM, BN, WM, WN, kPW2, false, true, false, WAVES_PER_EU, false>(m);
}

template <int BM, int BN, int WM, int WN, int WAVES_PER_EU>
void launch_w2_b(const PairGemm& m) {
  auto run = [&](auto atomic_c) {
    constexpr bool kAtomic = decltype(atomic_c)::value;
    w4a8_pair_gemm_kernel<BM, BN, WM, WN, kPW2, WAVES_PER_EU, kAtomic>
        <<<m.grid, WM * WN * kWave, 0, m.stream>>>(
            m.qa, m.sa, m.ns, m.w, m.scales, m.sorted_ids, m.expert_ids, m.num_post_padded,
            m.topk_w, m.c, m.out_f32, m.ldc, m.q2, m.sa2, m.ns2, m.num_valid, m.top_k,
            m.reduce_top_k, m.k_dim, m.s_f16, m.ldw, m.lds_n, m.w_expert_stride,
            m.s_expert_stride, m.n_half);
  };
  if (m.out_f32)
    run(std::true_type{});
  else
    run(std::false_type{});
}

void check_w(const torch::Tensor& w, const torch::Tensor& s, const char* name) {
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 3 && w.stride(2) == 1 &&
                  w.stride(1) % 16 == 0 && w.stride(0) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "moe_w4a8_pair: ", name, " must be uint8 [E, N, K/2] with 16-byte aligned rows");
  TORCH_CHECK((s.scalar_type() == at::kBFloat16 || s.scalar_type() == at::kHalf) &&
                  s.dim() == 3 && s.stride(2) == 1 && s.size(1) == w.size(1) &&
                  s.size(2) == w.size(2) * 2 / kGK,
              "moe_w4a8_pair: ", name, " scales must be bf16/fp16 [E, N, K/128]");
  TORCH_CHECK(w.size(1) * w.stride(1) < (int64_t(1) << 31) &&
                  s.size(1) * s.stride(1) < (int64_t(1) << 31),
              "moe_w4a8_pair: ", name, " per-expert size exceeds 32-bit offset");
}

}  // namespace

// The moe_w4a8 route's two GEMMs: x [T, H] bf16; w1 uint8 [E, 2I, H/2], w2
// uint8 [E, H, I/2] (Triton WNA16 layout, uint4b8, group 128); s1, s2 their
// bf16/fp16 scales; routing from moe_align_block_size(topk_ids, block_m).
// cache2 [slots, I] bf16 is scratch (the int8 intermediate, its scales and
// sums live in its storage); cache3 receives w2's output ([slots, H] bf16 by
// default, or [T, H] bf16 when reduce_out=true, summed across top_k in fp32
// via atomicAdd and converted to bf16), with topk_weights (fp32 [slots])
// applied when given. block_m 64 (block_n 256 or 128) or 128 (block_n 128).
//
// Runtime A/B selector STRIX_MOE_W4A8_CFG (read per call, default 1) for bm=64:
//   0: w13 KC 1x8 rb4 (6w)         + w2 B-in-LDS 64 x block_n (or STRIX_MOE_W4A8_W2_BN)
//   1: w13 KC 1x8 rb4 (6w)         + w2 B-in-LDS 64x128 (8w)            [default]
//   2: w13 KC 2x8 rb4 (8w, 512t)   + w2 B-in-LDS 64x128 (8w)
//   3: w13 KC 2x8 rb4 (8w, 512t)   + w2 KC 2x4 64x128 rb2 (10w)
//   4: w13 KC 1x8 rb4 (6w)         + w2 KC 2x4 64x128 rb2 (10w)
//   5: w13 KC 2x8 rb2 (12w, 512t)  + w2 KC 1x8 64x128 rb2 (12w)
//   6: w13 KC 1x8 rb2 (8w, 2-pass) + w2 KC 1x8 64x128 rb2 (12w)
//   7: w13 KC 1x8 rb2 (8w, 2-pass) + w2 B-in-LDS 64x128 (8w)
//   8: w13 KC 2x8 rb2 (12w, 512t)  + w2 B-in-LDS 64x128 (8w)
//   9: w13 KC 2x8 rb4 (8w, 512t)   + w2 KC 1x8 64x128 rb2 (12w)
// STRIX_MOE_W4A8_SPLIT_ROWS overrides the split_b threshold (default 128).
void moe_w4a8_pair(torch::Tensor& cache2, torch::Tensor& cache3, const torch::Tensor& x,
                   const torch::Tensor& w1, const torch::Tensor& w2, const torch::Tensor& s1,
                   const torch::Tensor& s2, const torch::Tensor& sorted_ids,
                   const torch::Tensor& expert_ids, const torch::Tensor& num_post_padded,
                   const std::optional<torch::Tensor>& topk_weights, int64_t top_k,
                   int64_t block_m, int64_t block_n, c10::string_view activation,
                   bool reduce_out) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 &&
                  x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "moe_w4a8_pair: x must be bf16 [T, H] with 16-byte aligned rows");
  check_w(w1, s1, "w1");
  check_w(w2, s2, "w2");
  TORCH_CHECK(s1.scalar_type() == s2.scalar_type(), "moe_w4a8_pair: scale dtypes differ");
  const int64_t tokens = x.size(0), hidden = x.size(1);
  const int64_t n13 = w1.size(1), k13 = w1.size(2) * 2;
  const int64_t inter = n13 / 2;
  TORCH_CHECK(k13 == hidden && w2.size(1) == hidden && w2.size(2) * 2 == inter &&
                  w1.size(0) == w2.size(0),
              "moe_w4a8_pair: shape mismatch");
  TORCH_CHECK(hidden % 256 == 0 && inter % 256 == 0 && n13 % 256 == 0,
              "moe_w4a8_pair: H % 256, I % 256 (K steps in pairs)");
  TORCH_CHECK(top_k >= 1, "moe_w4a8_pair: top_k must be >= 1");
  const int64_t slots = tokens * top_k;
#ifndef PAIR_SPLIT_ROWS
#define PAIR_SPLIT_ROWS 128
#endif
  const int split_rows = env_int("STRIX_MOE_W4A8_SPLIT_ROWS", PAIR_SPLIT_ROWS);
  const bool split_b = slots < int64_t(split_rows) * w1.size(0);
  TORCH_CHECK(cache2.scalar_type() == at::kBFloat16 && cache2.is_contiguous() &&
                  cache2.numel() >= slots * inter,
              "moe_w4a8_pair: cache2 must be contiguous bf16 [slots, I]");
  const int64_t want_c3_rows = reduce_out ? tokens : slots;
  TORCH_CHECK(cache3.scalar_type() == at::kBFloat16 && cache3.dim() == 2 &&
                  cache3.size(0) == want_c3_rows && cache3.size(1) == hidden &&
                  cache3.stride(1) == 1 && cache3.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(cache3.data_ptr()) % 16 == 0,
              "moe_w4a8_pair: cache3 must be bf16 [", reduce_out ? "T" : "slots",
              ", H] with 16-byte aligned rows");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(cache2.data_ptr()) % 16 == 0,
              "moe_w4a8_pair: cache2 must be 16-byte aligned");
  TORCH_CHECK(activation == "silu" || activation == "gelu_tanh",
              "moe_w4a8_pair: activation must be silu or gelu_tanh, got ", activation);
  TORCH_CHECK(sorted_ids.scalar_type() == at::kInt && expert_ids.scalar_type() == at::kInt &&
                  num_post_padded.scalar_type() == at::kInt,
              "moe_w4a8_pair: routing tensors must be int32");
  TORCH_CHECK(expert_ids.numel() * block_m >= sorted_ids.numel(),
              "moe_w4a8_pair: expert_ids too short for block_m ", block_m);
  TORCH_CHECK((block_m == 64 && (block_n == 256 || block_n == 128)) ||
                  (block_m == 128 && block_n == 128),
              "moe_w4a8_pair: unsupported block_m/block_n ", block_m, "/", block_n);
  TORCH_CHECK(slots * std::max(hidden, inter) < (int64_t(1) << 31), "moe_w4a8_pair: too many rows");
  const float* tw = nullptr;
  if (topk_weights) {
    TORCH_CHECK(topk_weights->scalar_type() == at::kFloat && topk_weights->is_contiguous() &&
                    topk_weights->numel() == slots,
                "moe_w4a8_pair: topk_weights must be contiguous fp32 [slots]");
    tw = topk_weights->data_ptr<float>();
  }
  if (slots == 0) return;

  const int cfg_env = env_int("STRIX_MOE_W4A8_CFG", -1);
  const int w2_bn_env = env_int("STRIX_MOE_W4A8_W2_BN", 0);
  int cfg = cfg_env >= 0 ? cfg_env : 1;
  if (cfg_env < 0 && w2_bn_env == 256) cfg = 0;
  int64_t w2_bn = block_n;
  if (block_m == 64) {
    if (cfg >= 1 && cfg <= 9) {
      w2_bn = 128;
    } else if (w2_bn_env == 128 || w2_bn_env == 256) {
      w2_bn = w2_bn_env;
    }
  }

  auto stream = at::hip::getCurrentHIPStream();
  const auto opts = x.options();
  const int64_t g1 = hidden / kGK, g2 = inter / kGK;
  torch::Tensor qa = at::empty({tokens, hidden}, opts.dtype(at::kChar));
  torch::Tensor sa = at::empty({tokens, g1}, opts.dtype(at::kFloat));
  torch::Tensor ns = at::empty({tokens, g1}, opts.dtype(at::kInt));
  {
    constexpr int T = 256;
    const int64_t teams = tokens * g1;
    act_quant_p_kernel<T><<<dim3((teams + T / 16 - 1) / (T / 16)), T, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x.data_ptr()), x.stride(0), qa.data_ptr<int8_t>(),
        sa.data_ptr<float>(), ns.data_ptr<int32_t>(), tokens, int(hidden));
  }
  // The int8 intermediate [slots, I], then its scales and kBias - 8 * sums
  // [slots, I/128] each, in cache2's storage (2 * slots * I bytes).
  auto* base = reinterpret_cast<uint8_t*>(cache2.data_ptr());
  int8_t* q2 = reinterpret_cast<int8_t*>(base);
  float* sa2 = reinterpret_cast<float*>(base + slots * inter);
  int32_t* ns2 = reinterpret_cast<int32_t*>(base + slots * inter + slots * g2 * 4);
  const bool s_f16 = s1.scalar_type() == at::kHalf;
  const bool gelu = activation == "gelu_tanh";
  const int64_t mblocks = expert_ids.numel();
  PairGemm m13{qa.data_ptr<int8_t>(),
               sa.data_ptr<float>(),
               ns.data_ptr<int32_t>(),
               reinterpret_cast<const uint8_t*>(w1.data_ptr()),
               reinterpret_cast<const uint16_t*>(s1.data_ptr()),
               sorted_ids.data_ptr<int32_t>(),
               expert_ids.data_ptr<int32_t>(),
               num_post_padded.data_ptr<int32_t>(),
               nullptr,
               nullptr,
               nullptr,
               0,
               q2,
               sa2,
               ns2,
               slots,
               int(top_k),
               1,
               int(hidden),
               int(s_f16),
               w1.stride(1),
               s1.stride(1),
               w1.stride(0),
               s1.stride(0),
               int(inter),
               split_b,
               dim3(n13 / 256, mblocks),
               stream};
  if (block_m == 128) {
    launch_w13_c_rb4<128, 256, 2, 8, true, 4>(m13, gelu);
  } else if (cfg == 2 || cfg == 3 || cfg == 9) {
    launch_w13_c_rb4<64, 256, 2, 8, false, 8>(m13, gelu);
  } else if (cfg == 5 || cfg == 8) {
    if (split_b)
      launch_w13_c_rb4<64, 256, 2, 8, false, 8>(m13, gelu);
    else
      launch_w13_c_rb2<64, 256, 2, 8, false, 12>(m13, gelu);
  } else if (cfg == 6 || cfg == 7) {
    if (split_b)
      launch_w13_c_rb4<64, 256, 1, 8, false, 6>(m13, gelu);
    else
      launch_w13_c_rb2<64, 256, 1, 8, true, 8>(m13, gelu);
  } else {
    launch_w13_c_rb4<64, 256, 1, 8, false, 6>(m13, gelu);
  }

  torch::Tensor out_f32;
  float* out_f32_ptr = nullptr;
  if (reduce_out) {
    out_f32 = at::zeros({tokens, hidden}, opts.dtype(at::kFloat));
    out_f32_ptr = out_f32.data_ptr<float>();
  }
  PairGemm m2{q2,
              sa2,
              ns2,
              reinterpret_cast<const uint8_t*>(w2.data_ptr()),
              reinterpret_cast<const uint16_t*>(s2.data_ptr()),
              sorted_ids.data_ptr<int32_t>(),
              expert_ids.data_ptr<int32_t>(),
              num_post_padded.data_ptr<int32_t>(),
              tw,
              reduce_out ? nullptr : reinterpret_cast<uint16_t*>(cache3.data_ptr()),
              out_f32_ptr,
              reduce_out ? hidden : cache3.stride(0),
              nullptr,
              nullptr,
              nullptr,
              slots,
              1,
              int(top_k),
              int(inter),
              int(s_f16),
              w2.stride(1),
              s2.stride(1),
              w2.stride(0),
              s2.stride(0),
              0,
              split_b,
              dim3(hidden / w2_bn, mblocks),
              stream};
  if (block_m == 128) {
    launch_w2_b<128, 128, 4, 2, 6>(m2);
  } else if (cfg == 3 || cfg == 4) {
    launch_w2_c<64, 128, 2, 4, 10>(m2);
  } else if (cfg == 5 || cfg == 6 || cfg == 9) {
    launch_w2_c<64, 128, 1, 8, 12>(m2);
  } else if (w2_bn == 256) {
    launch_w2_b<64, 256, 2, 4, 4>(m2);
  } else {
    launch_w2_b<64, 128, 2, 4, 8>(m2);
  }
  if (reduce_out) {
    constexpr int T = 256;
    const int64_t total_vecs = tokens * (hidden / 8);
    fp32_to_bf16_kernel<T><<<dim3(unsigned((total_vecs + T - 1) / T)), T, 0, stream>>>(
        out_f32_ptr, reinterpret_cast<uint16_t*>(cache3.data_ptr()), cache3.stride(0), tokens,
        int(hidden));
  }
}

}  // namespace strix
