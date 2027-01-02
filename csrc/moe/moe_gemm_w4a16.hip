// SPDX-License-Identifier: GPL-3.0-only
// Grouped int4 (W4A16) expert GEMM over vLLM's moe_align_block_size layout:
//   C[sid, n] = sum_k A[sid / top_k, k] * W[expert(sid), n, k]  (* w[sid])
// for every valid sorted id `sid`. Same block ownership as moe_gemm_bf16: one
// block owns BM sorted ids (one expert) and BN output columns.
//
// W is vLLM's Triton WNA16 layout (convert_to_wna16_moe_kernel_format, TRITON
// branch) viewed as uint8 [E, N, K/2]: byte j holds logical k=2j in its low
// nibble and k=2j+1 in its high nibble, i.e. plain little-endian nibble order,
// NOT the ExLlama 0 2 4 6 1 3 5 7 permutation of the dense w4a16 kernel.
// Scales are bf16 [E, N, K/group], one per 32-weight group for the
// compressed-tensors checkpoints. Weights are dequantized ((nibble - 8) *
// scale) as they are staged into LDS, so the main loop is the same bf16 WMMA
// loop as moe_gemm_bf16.
//
// ACT fuses vLLM's {silu,gelu_tanh}_and_mul into the w13 GEMM exactly as the
// bf16 kernel does: W rows are [gate (N/2); up (N/2)], a block's BN rows are
// BN/2 gate rows and the matching BN/2 up rows, and c is [slots, N/2].
//
// V2 (STRIX_MOE_STAGE_V2, moe_v2.h; moe_gemm_w4a16_v2_kernel, the V1
// kernel above it unchanged), bitwise V1, for the per-weight staging (not
// DEFER, whose staging V2 would not change). ISA of the V1 128x128
// group-32 instance per K step and wave: 32 WMMAs, ~100 VALU in the load phase
// and ~380 in the staging phase (~12 per weight, a third of it moves into
// register pairs for 32 ds_store_2addr_b32), and the group scale converted
// where it was loaded, so an `s_waitcnt vmcnt(1)` in the load phase waited for
// the next tile's A loads before the WMMAs. V2:
//  - the scale's raw bits are kept with the tile and converted in the staging
//    phase, after the WMMAs;
//  - each weight is staged as fma(128 + q, s, -136 s) with 128 + q built as an
//    fp32 by bit operations (exact: |q - 8| <= 8 times a bf16/fp16 scale needs
//    at most 15 bits, so the fma's single rounding is none; the same fp32 as
//    V1's float(q - 8) * s, up to the sign of a zero), then the same rounding
//    to bf16;
//  - 16-row fragments past a wave's last valid row are not run, the fragment
//    rows interleaved over the wave rows (moe_v2.h);
//  - asks the compiler for the occupancy the LDS allows (V1 128x128: 256
//    VGPRs, 5 waves / 2 workgroups per WGP; V2 ~152, 6 / 3).
// 64x256 / 128x64 keep V1 (the 64x256 V2 instance spilled).
#include <ATen/hip/HIPContext.h>
#include <hip/hip_fp16.h>
#include <torch/all.h>

#include "../strix_common.h"
#include "moe_v2.h"
#include "w4_lut16.h"

namespace strix {
namespace {

constexpr int kBK = 64;   // K per main-loop step; K must be a multiple of it
constexpr int kPad = 8;   // LDS row pitch kBK + kPad keeps 16-byte alignment
constexpr int kPitch = kBK + kPad;

enum Act : int { kActNone = 0, kActSilu = 1, kActGeluTanh = 2 };

template <int ACT>
__device__ __forceinline__ float moe_gate(float g) {
  if constexpr (ACT == kActSilu) {
    return g / (1.f + __expf(-g));
  } else {
    const float z = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    return 0.5f * g * (2.f - 2.f / (__expf(2.f * z) + 1.f));
  }
}

// DEFER (group a multiple of kBK): W is staged as the exact bf16 128 + q with
// bit operations only, WMMA accumulates one group at a time, and the group's
// scale is applied in fp32 at its end: acc += s[n] * (raw - 136 * rowsum(A)),
// the row sums coming from one extra WMMA against a ones fragment. That drops
// the per-weight convert / multiply / round of the default staging (~30 % of
// the kernel at Qwen3.8-Flash-Next shapes) and keeps weights unrounded.

// Waves per SIMD the V2 kernel asks for: what its LDS allows (moe_v2_waves).
template <int BM, int BN, int WM, int WN>
constexpr int w4_v2_waves() {
  return moe_v2_waves<WM * WN * kWave>((BM + BN) * kPitch * 2 + BM * 12 +
                                       4 * ((BM + 31) / 32) + 16);
}

template <int BM, int BN, int WAVES_M, int WAVES_N, int ACT, bool DEFER, bool LUT16 = false>
__global__ __launch_bounds__(WAVES_M* WAVES_N* kWave) void moe_gemm_w4a16_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ scales,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded, const float* __restrict__ topk_w,
    int64_t num_valid, int top_k, int k_dim, int group, int s_f16, int64_t lda,
    int64_t ldw, int64_t lds_n, int64_t w_expert_stride,
    int64_t s_expert_stride, int64_t ldc, int n_half) {
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kChunksA = BM * kBK / 8;    // 16-byte bf16 chunks of A
  constexpr int kChunksB = BN * kBK / 16;   // 8-byte int4 chunks (16 k) of W
  constexpr int kLoadsA = (kChunksA + kThreads - 1) / kThreads;
  constexpr int kLoadsB = (kChunksB + kThreads - 1) / kThreads;
  static_assert(FM >= 1 && FN >= 1 && TM % 16 == 0 && TN % 16 == 0);

  static_assert(ACT == kActNone ||
                    (WAVES_N % 2 == 0 &&
                     BM * (BN / 2) * 4 <= (BM + BN) * kPitch * 2),
                "the fused and-mul epilogue needs an even wave split and LDS "
                "for the up half");
  static_assert(ACT == kActNone || WAVES_N % 2 == 0);
  // One buffer: s_a and s_b are carved from the front, and the fused epilogue
  // reuses the whole thing for the up half once the main loop is done.
  __shared__ __attribute__((aligned(16))) uint16_t s_buf[(BM + BN) * kPitch];
  uint16_t* s_a = s_buf;
  uint16_t* s_b = s_buf + BM * kPitch;
  __shared__ int32_t s_sid[BM];
  __shared__ int64_t s_arow[BM];

  const int mb = blockIdx.y;
  if (mb * BM >= *num_post_padded) return;
  const int expert = expert_ids[mb];
  if (expert < 0) return;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;

  for (int i = tid; i < BM; i += kThreads) {
    const int32_t sid = sorted_ids[mb * BM + i];
    const bool ok = sid < num_valid;
    s_sid[i] = ok ? sid : -1;
    s_arow[i] = ok ? int64_t(sid / top_k) * lda : -1;
  }
  barrier();

  const int64_t w_base = int64_t(expert) * w_expert_stride;
  const int64_t s_base = int64_t(expert) * s_expert_stride;

  typedef uint32_t stage_a_t __attribute__((ext_vector_type(4 * kLoadsA)));
  typedef uint32_t stage_b_t __attribute__((ext_vector_type(2 * kLoadsB)));
  stage_a_t ra = {};
  stage_b_t rb = {};
  float rs[kLoadsB];

  // Tile row brow -> W row. Fused and-mul: tile rows [0, BN/2) are gate rows
  // n0/2.., the rest up rows N/2 + n0/2.. (n_half = N/2); otherwise BN
  // consecutive rows.
  auto w_row = [&](int brow) -> int64_t {
    const int64_t base = ACT != kActNone ? n0 / 2 : n0;
    const bool up = ACT != kActNone && brow >= BN / 2;
    return base + (up ? int64_t(n_half - BN / 2) : 0) + brow;
  };
  auto load_scale = [&](int64_t row, int g) -> float {
    const uint16_t sraw = scales[s_base + row * lds_n + g];
    return s_f16 ? __half2float(*reinterpret_cast<const __half*>(&sraw))
                 : __uint_as_float(uint32_t(sraw) << 16);
  };

  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      uint4 v = {};
      if (ch < kChunksA) {
        const int64_t row = s_arow[ch / (kBK / 8)];
        if (row >= 0)
          v = *reinterpret_cast<const uint4*>(a + row + k0 +
                                              (ch % (kBK / 8)) * 8);
      }
      ra[4 * i] = v.x, ra[4 * i + 1] = v.y, ra[4 * i + 2] = v.z,
      ra[4 * i + 3] = v.w;
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      uint2 v = {};
      float s = 0.f;
      if (ch < kChunksB) {
        const int brow = ch / (kBK / 16);
        const int k16 = (ch % (kBK / 16)) * 16;
        const int64_t row = w_row(brow);
        v = *reinterpret_cast<const uint2*>(w + w_base + row * ldw +
                                            (k0 + k16) / 2);
        if constexpr (!DEFER) s = load_scale(row, (k0 + k16) / group);
      }
      rb[2 * i] = v.x, rb[2 * i + 1] = v.y;
      rs[i] = s;
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      if (ch < kChunksA)
        *reinterpret_cast<uint4*>(s_a + (ch / (kBK / 8)) * kPitch +
                                  (ch % (kBK / 8)) * 8) =
            make_uint4(ra[4 * i], ra[4 * i + 1], ra[4 * i + 2], ra[4 * i + 3]);
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      if (ch < kChunksB) {
        const int brow = ch / (kBK / 16);
        const int k16 = (ch % (kBK / 16)) * 16;
        uint16_t* dst = s_b + brow * kPitch + k16;
        if constexpr (DEFER) {
          // Pair p of word h holds logical k = 8h + 2p (low) and 8h + 2p + 1
          // (high); 0x4300 | q is exactly 128 + q in bf16.
          uint32_t pr[8];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t wd = rb[2 * i + h];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              const uint32_t t = wd >> (8 * p);
              pr[4 * h + p] = (t & 0xFu) | ((t & 0xF0u) << 12) | 0x43004300u;
            }
          }
          *reinterpret_cast<uint4*>(dst) = make_uint4(pr[0], pr[1], pr[2], pr[3]);
          *reinterpret_cast<uint4*>(dst + 8) = make_uint4(pr[4], pr[5], pr[6], pr[7]);
          continue;
        }
        if constexpr (LUT16) {
          uint32_t o[8];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            uint32_t q[4];
            decode_lut16_offset_x8(rb[2 * i + h], q[0], q[1], q[2], q[3]);
#pragma unroll
            for (int p = 0; p < 4; ++p)
              o[4 * h + p] = pack_bf16x2(bf16_lo(q[p]) * rs[i], bf16_hi(q[p]) * rs[i]);
          }
          *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
          *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o[4], o[5], o[6], o[7]);
          continue;
        }
        float f[16];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          // Plain order: nibble j of the word holds logical k = 8h + j.
          const uint32_t wd = rb[2 * i + h];
#pragma unroll
          for (int j = 0; j < 8; ++j)
            f[8 * h + j] = float(int((wd >> (4 * j)) & 15u) - 8) * rs[i];
        }
        uint4 lo = make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                              pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
        uint4 hi = make_uint4(pack_bf16x2(f[8], f[9]), pack_bf16x2(f[10], f[11]),
                              pack_bf16x2(f[12], f[13]), pack_bf16x2(f[14], f[15]));
        *reinterpret_cast<uint4*>(dst) = lo;
        *reinterpret_cast<uint4*>(dst + 8) = hi;
      }
    }
  };

  f32x8 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = f32x8{};
  // DEFER: this group's raw sums and the A row sums (the same value in every
  // column of rsum[i]).
  f32x8 accg[DEFER ? FM : 1][DEFER ? FN : 1];
  f32x8 rsum[DEFER ? FM : 1];
  bf16x16 ones;
  if constexpr (DEFER) {
#pragma unroll
    for (int i = 0; i < FM; ++i) {
      rsum[i] = f32x8{};
#pragma unroll
      for (int j = 0; j < FN; ++j) accg[i][j] = f32x8{};
    }
#pragma unroll
    for (int e = 0; e < 16; ++e) ones[e] = short(0x3F80);  // bf16 1.0
  }

  load(0);
  store();
  barrier();
  for (int k0 = 0; k0 < k_dim; k0 += kBK) {
    const bool more = k0 + kBK < k_dim;
    if (more) load(k0 + kBK);
    const uint16_t* sa = s_a;
    const uint16_t* sb = s_b;
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      bf16x16 fb[FN];
#pragma unroll
      for (int j = 0; j < FN; ++j)
        fb[j] = load_frag_bf16(sb + (wn * TN + j * 16) * kPitch + kk, kPitch,
                               lane);
#pragma unroll
      for (int i = 0; i < FM; ++i) {
        const bf16x16 fa =
            load_frag_bf16(sa + (wm * TM + i * 16) * kPitch + kk, kPitch, lane);
        if constexpr (DEFER) {
          rsum[i] = wmma_bf16(fa, ones, rsum[i]);
#pragma unroll
          for (int j = 0; j < FN; ++j)
            accg[i][j] = wmma_bf16(fa, fb[j], accg[i][j]);
        } else {
#pragma unroll
          for (int j = 0; j < FN; ++j)
            acc[i][j] = wmma_bf16(fa, fb[j], acc[i][j]);
        }
      }
    }
    if constexpr (DEFER) {
      if ((k0 + kBK) % group == 0) {
        const int g = k0 / group;
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          const float sc = load_scale(w_row(wn * TN + j * 16 + acc_col(lane)), g);
#pragma unroll
          for (int i = 0; i < FM; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e)
              acc[i][j][e] += sc * (accg[i][j][e] - 136.f * rsum[i][e]);
            accg[i][j] = f32x8{};
          }
        }
#pragma unroll
        for (int i = 0; i < FM; ++i) rsum[i] = f32x8{};
      }
    }
    if (more) {
      barrier();
      store();
      barrier();
    } else if constexpr (ACT != kActNone) {
      barrier();
    }
  }

  // acc[i][j][e] = C[token row wm*TM + i*16 + acc_row(e)][n wn*TN + j*16 + col]
  if constexpr (ACT != kActNone) {
    constexpr int kHalf = BN / 2;
    float* s_up = reinterpret_cast<float*>(s_buf);  // [BM][BN/2]
    const bool up = wn >= WAVES_N / 2;
    const int col0 = (up ? wn - WAVES_N / 2 : wn) * TN;
    if (up) {
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e)
#pragma unroll
          for (int j = 0; j < FN; ++j)
            s_up[(wm * TM + i * 16 + acc_row(e, lane)) * kHalf + col0 + j * 16 +
                 acc_col(lane)] = acc[i][j][e];
    }
    barrier();
    if (!up) {
#pragma unroll
      for (int i = 0; i < FM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = wm * TM + i * 16 + acc_row(e, lane);
          const int32_t sid = s_sid[r];
          if (sid < 0) continue;
          uint16_t* crow =
              c + int64_t(sid) * ldc + n0 / 2 + col0 + acc_col(lane);
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const float g = acc[i][j][e];
            const float u = s_up[r * kHalf + col0 + j * 16 + acc_col(lane)];
            const uint32_t packed = pack_bf16x2(moe_gate<ACT>(g) * u, 0.f);
            crow[j * 16] = static_cast<uint16_t>(packed & 0xffffu);
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < FM; ++i) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int32_t sid = s_sid[wm * TM + i * 16 + acc_row(e, lane)];
        if (sid < 0) continue;
        const float scale = topk_w ? topk_w[sid] : 1.f;
        uint16_t* crow = c + int64_t(sid) * ldc + n0 + wn * TN + acc_col(lane);
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          const uint32_t packed = pack_bf16x2(acc[i][j][e] * scale, 0.f);
          crow[j * 16] = static_cast<uint16_t>(packed & 0xffffu);
        }
      }
    }
  }
}

// V2 of moe_gemm_w4a16_kernel for the per-weight staging (not DEFER; see the
// header): the group scale's
// raw bits kept with the tile and converted after the WMMAs, each weight
// staged as fma(128 + q, s, -136 s), fragments past a wave row's last valid
// row skipped, and the occupancy its LDS allows asked for (w4_v2_waves).
// group_shift = log2(group) (V2 runs power-of-two groups only): V1's runtime
// division (k0 + k) / group was a VALU division sequence per chunk.
template <int BM, int BN, int WAVES_M, int WAVES_N, int ACT, bool LUT16 = false>
__global__ __launch_bounds__(WAVES_M* WAVES_N* kWave)
__attribute__((amdgpu_waves_per_eu(w4_v2_waves<BM, BN, WAVES_M, WAVES_N>())))
void moe_gemm_w4a16_v2_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ scales,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded, const float* __restrict__ topk_w,
    int64_t num_valid, int top_k, int k_dim, int group_shift, int s_f16,
    int64_t lda, int64_t ldw, int64_t lds_n, int64_t w_expert_stride,
    int64_t s_expert_stride, int64_t ldc, int n_half) {
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kChunksA = BM * kBK / 8;   // 16-byte bf16 chunks of A
  constexpr int kChunksB = BN * kBK / 16;  // 8-byte int4 chunks (16 k) of W
  constexpr int kLoadsA = (kChunksA + kThreads - 1) / kThreads;
  constexpr int kLoadsB = (kChunksB + kThreads - 1) / kThreads;
  static_assert(FM >= 1 && FN >= 1 && TM % 16 == 0 && TN % 16 == 0);
  static_assert(kThreads >= BM, "liveness: one thread per row");
  static_assert(ACT == kActNone ||
                    (WAVES_N % 2 == 0 &&
                     BM * (BN / 2) * 4 <= (BM + BN) * kPitch * 2),
                "the fused and-mul epilogue needs an even wave split and LDS "
                "for the up half");
  __shared__ __attribute__((aligned(16))) uint16_t s_buf[(BM + BN) * kPitch];
  uint16_t* s_a = s_buf;
  uint16_t* s_b = s_buf + BM * kPitch;
  __shared__ int32_t s_sid[BM];
  __shared__ int64_t s_arow[BM];
  __shared__ uint32_t s_live[(BM + 31) / 32];

  const int mb = blockIdx.y;
  if (mb * BM >= *num_post_padded) return;
  const int expert = expert_ids[mb];
  if (expert < 0) return;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;

  for (int i = tid; i < BM; i += kThreads) {
    const int32_t sid = sorted_ids[mb * BM + i];
    const bool ok = sid < num_valid;
    s_sid[i] = ok ? sid : -1;
    s_arow[i] = ok ? int64_t(sid / top_k) * lda : -1;
  }
  moe_live_ballot<BM>(s_live, tid < BM && sorted_ids[mb * BM + tid] < num_valid, tid);
  barrier();
  // This wave row runs its fragments i < nl; fragment i is block rows
  // frow(i) ..+16, interleaved over the wave rows (moe_v2.h).
  const int nl = moe_live_frags_read<BM, WAVES_M, FM>(s_live, wm);
  auto frow = [&](int i) { return (i * WAVES_M + wm) * 16; };

  const int64_t w_base = int64_t(expert) * w_expert_stride;
  const int64_t s_base = int64_t(expert) * s_expert_stride;
  auto w_row = [&](int brow) -> int64_t {
    const int64_t base = ACT != kActNone ? n0 / 2 : n0;
    const bool up = ACT != kActNone && brow >= BN / 2;
    return base + (up ? int64_t(n_half - BN / 2) : 0) + brow;
  };

  typedef uint32_t stage_a_t __attribute__((ext_vector_type(4 * kLoadsA)));
  typedef uint32_t stage_b_t __attribute__((ext_vector_type(2 * kLoadsB)));
  stage_a_t ra = {};
  stage_b_t rb = {};
  uint32_t rsb[kLoadsB];  // the chunk's group scale, raw bf16 / fp16 bits

  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      uint4 v = {};
      if (ch < kChunksA) {
        const int64_t row = s_arow[ch / (kBK / 8)];
        if (row >= 0)
          v = *reinterpret_cast<const uint4*>(a + row + k0 + (ch % (kBK / 8)) * 8);
      }
      ra[4 * i] = v.x, ra[4 * i + 1] = v.y, ra[4 * i + 2] = v.z, ra[4 * i + 3] = v.w;
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      uint2 v = {};
      uint32_t sb = 0;
      if (ch < kChunksB) {
        const int k16 = (ch % (kBK / 16)) * 16;
        const int64_t row = w_row(ch / (kBK / 16));
        v = *reinterpret_cast<const uint2*>(w + w_base + row * ldw + (k0 + k16) / 2);
        sb = scales[s_base + row * lds_n + ((k0 + k16) >> group_shift)];
      }
      rb[2 * i] = v.x, rb[2 * i + 1] = v.y;
      rsb[i] = sb;
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      if (ch < kChunksA)
        *reinterpret_cast<uint4*>(s_a + (ch / (kBK / 8)) * kPitch + (ch % (kBK / 8)) * 8) =
            make_uint4(ra[4 * i], ra[4 * i + 1], ra[4 * i + 2], ra[4 * i + 3]);
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      if (ch >= kChunksB) continue;
      uint16_t* dst = s_b + (ch / (kBK / 16)) * kPitch + (ch % (kBK / 16)) * 16;
      const uint32_t sb = rsb[i];
      const float sc = s_f16 ? __half2float(*reinterpret_cast<const __half*>(&sb))
                             : __uint_as_float(sb << 16);
      float c136 = 0.0f;
      if constexpr (!LUT16) c136 = -136.0f * sc;  // exact: 136 = 17 * 2^3
      uint32_t o[8];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        // Plain order: nibble j of the word holds logical k = 8h + j.
        const uint32_t wd = rb[2 * i + h];
        if constexpr (LUT16) {
          uint32_t q[4];
          decode_lut16_offset_x8(wd, q[0], q[1], q[2], q[3]);
#pragma unroll
          for (int p = 0; p < 4; ++p)
            o[4 * h + p] = pack_bf16x2(bf16_lo(q[p]) * sc, bf16_hi(q[p]) * sc);
        } else {
          float g[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            // Nibble j into bits 16-19 of 0x43000000 (128.0f): the fp32 128 + q.
            const uint32_t sh = j < 4 ? wd << (16 - 4 * j) : wd >> (4 * j - 16);
            g[j] = __builtin_fmaf(__uint_as_float((sh & 0x000F0000u) | 0x43000000u), sc, c136);
          }
#pragma unroll
          for (int p = 0; p < 4; ++p) o[4 * h + p] = pack_bf16x2(g[2 * p], g[2 * p + 1]);
        }
      }
      *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o[4], o[5], o[6], o[7]);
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
  // The K loop over this wave row's first NL fragments, one copy per NL
  // (moe_with_nl).
  auto kloop = [&]<int NL>() {
    for (int k0 = 0; k0 < k_dim; k0 += kBK) {
      const bool more = k0 + kBK < k_dim;
      if (more) load(k0 + kBK);
#pragma unroll
      for (int kk = 0; kk < kBK; kk += 16) {
        bf16x16 fb[FN];
#pragma unroll
        for (int j = 0; j < FN; ++j)
          fb[j] = load_frag_bf16(s_b + (wn * TN + j * 16) * kPitch + kk, kPitch, lane);
#pragma unroll
        for (int i = 0; i < NL; ++i) {
          const bf16x16 fa = load_frag_bf16(s_a + frow(i) * kPitch + kk, kPitch, lane);
#pragma unroll
          for (int j = 0; j < FN; ++j) acc[i][j] = wmma_bf16(fa, fb[j], acc[i][j]);
        }
      }
      if (more) {
        barrier();
        store();
        barrier();
      } else if constexpr (ACT != kActNone) {
        barrier();
      }
    }
  };
  moe_with_nl<FM>(nl, kloop);

  // acc[i][j][e] = C[token row frow(i) + acc_row(e)][n wn*TN + j*16 + col]
  if constexpr (ACT != kActNone) {
    constexpr int kHalf = BN / 2;
    float* s_up = reinterpret_cast<float*>(s_buf);  // [BM][BN/2]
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
                acc[i][j][e];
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
            const float g = acc[i][j][e];
            const float u = s_up[r * kHalf + col0 + j * 16 + acc_col(lane)];
            const uint32_t packed = pack_bf16x2(moe_gate<ACT>(g) * u, 0.f);
            crow[j * 16] = static_cast<uint16_t>(packed & 0xffffu);
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < FM; ++i) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int32_t sid = s_sid[frow(i) + acc_row(e, lane)];
        if (sid < 0) continue;
        const float scale = topk_w ? topk_w[sid] : 1.f;
        uint16_t* crow = c + int64_t(sid) * ldc + n0 + wn * TN + acc_col(lane);
#pragma unroll
        for (int j = 0; j < FN; ++j) {
          const uint32_t packed = pack_bf16x2(acc[i][j][e] * scale, 0.f);
          crow[j * 16] = static_cast<uint16_t>(packed & 0xffffu);
        }
      }
    }
  }
}
}  // namespace

namespace {

struct MoeW4Launch {
  uint16_t* c;
  const uint16_t* a;
  const uint8_t* w;
  const uint16_t* scales;
  const int32_t* sorted_ids;
  const int32_t* expert_ids;
  const int32_t* num_post_padded;
  const float* topk_w;
  int64_t num_valid;
  int top_k, k_dim, group, s_f16;
  int64_t lda, ldw, lds_n, w_expert_stride, s_expert_stride, ldc;
  int n_half;
  dim3 grid;
  hipStream_t stream;
};

// V2 (not DEFER) or V1, one instance each.
template <int BM, int BN, int WM, int WN, int ACT, bool DEFER, bool V2, bool LUT16 = false>
inline void launch_moe_w4(const MoeW4Launch& m) {
  if constexpr (V2) {
    static_assert(!DEFER, "V2 is the per-weight staging only");
    moe_gemm_w4a16_v2_kernel<BM, BN, WM, WN, ACT, LUT16>
        <<<m.grid, WM * WN * kWave, 0, m.stream>>>(
            m.c, m.a, m.w, m.scales, m.sorted_ids, m.expert_ids,
            m.num_post_padded, m.topk_w, m.num_valid, m.top_k, m.k_dim,
            __builtin_ctz(unsigned(m.group)), m.s_f16, m.lda, m.ldw, m.lds_n,
            m.w_expert_stride, m.s_expert_stride, m.ldc, m.n_half);
  } else {
    moe_gemm_w4a16_kernel<BM, BN, WM, WN, ACT, DEFER, LUT16>
        <<<m.grid, WM * WN * kWave, 0, m.stream>>>(
            m.c, m.a, m.w, m.scales, m.sorted_ids, m.expert_ids,
            m.num_post_padded, m.topk_w, m.num_valid, m.top_k, m.k_dim, m.group,
            m.s_f16, m.lda, m.ldw, m.lds_n, m.w_expert_stride, m.s_expert_stride,
            m.ldc, m.n_half);
  }
}

void moe_gemm_w4a16_impl(torch::Tensor& c, const torch::Tensor& a,
                         const torch::Tensor& w, const torch::Tensor& scales,
                         const torch::Tensor& sorted_ids,
                         const torch::Tensor& expert_ids,
                         const torch::Tensor& num_post_padded,
                         const std::optional<torch::Tensor>& topk_weights,
                         int64_t top_k, int64_t block_m, int64_t block_n,
                         bool silu_mul, c10::string_view activation,
                         int64_t group_size, bool lut16) {
  const bool s_f16 = scales.scalar_type() == at::kHalf;
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kByte &&
                  (scales.scalar_type() == at::kBFloat16 || s_f16) &&
                  c.scalar_type() == at::kBFloat16,
              "moe_gemm_w4a16: a, c bf16; scales bf16 or fp16; w uint8");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 3 && scales.dim() == 3 && c.dim() == 2,
              "bad ranks");
  TORCH_CHECK(a.stride(1) == 1 && w.stride(2) == 1 && scales.stride(2) == 1 &&
                  c.stride(1) == 1,
              "last dims must be contiguous");
  const int64_t n = w.size(1), k = w.size(2) * 2;
  TORCH_CHECK(a.size(1) == k && c.size(1) == (silu_mul ? n / 2 : n),
              "shape mismatch");
  TORCH_CHECK(!silu_mul || (n % 2 == 0 && !topk_weights),
              "silu_mul needs even N and no topk weights");
  TORCH_CHECK(activation == "silu" || activation == "gelu_tanh",
              "activation must be silu or gelu_tanh, got ", activation);
  TORCH_CHECK(k % kBK == 0 && n % block_n == 0, "K % ", kBK,
              " and N % block_n");
  TORCH_CHECK(group_size > 0 && group_size % 16 == 0 && k % group_size == 0,
              "group_size > 0, group_size % 16 and K % group_size");
  TORCH_CHECK(scales.size(1) == n && scales.size(2) == k / group_size,
              "scales must be [E, N, K / group]");
  TORCH_CHECK(a.stride(0) % 8 == 0 && w.stride(1) % 8 == 0 &&
                  w.stride(0) % 8 == 0,
              "16-byte aligned rows required");
  TORCH_CHECK(sorted_ids.scalar_type() == at::kInt &&
                  expert_ids.scalar_type() == at::kInt &&
                  num_post_padded.scalar_type() == at::kInt,
              "routing tensors must be int32");
  TORCH_CHECK(expert_ids.numel() * block_m >= sorted_ids.numel(),
              "expert_ids too short for block_m ", block_m);
  const float* tw = nullptr;
  if (topk_weights) {
    TORCH_CHECK(topk_weights->scalar_type() == at::kFloat &&
                    topk_weights->is_contiguous() &&
                    topk_weights->numel() == c.size(0),
                "topk_weights must be contiguous fp32 [num_valid]");
    tw = topk_weights->data_ptr<float>();
  }

  const dim3 grid(n / block_n, expert_ids.numel());
  auto stream = at::hip::getCurrentHIPStream();
  const int act = !silu_mul ? kActNone
                  : activation == "gelu_tanh" ? kActGeluTanh
                                              : kActSilu;
  TORCH_CHECK(!lut16 || act != kActGeluTanh, "moe_gemm_w4a16_lut16 supports none / silu");
  const MoeW4Launch m{
      reinterpret_cast<uint16_t*>(c.data_ptr()),
      reinterpret_cast<const uint16_t*>(a.data_ptr()),
      reinterpret_cast<const uint8_t*>(w.data_ptr()),
      reinterpret_cast<const uint16_t*>(scales.data_ptr()),
      sorted_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_post_padded.data_ptr<int32_t>(),
      tw,
      c.size(0),
      int(top_k),
      int(k),
      int(group_size),
      int(s_f16),
      a.stride(0),
      w.stride(1),
      scales.stride(1),
      w.stride(0),
      scales.stride(0),
      c.stride(0),
      int(n / 2),
      grid,
      stream};
  // All power-of-two groups (16 / 32 / 64 / 128 / ...) take V2 per-weight
  // staging (live-row fragment skipping, 6 waves/EU at 153 VGPRs, zero spills).
  // Retiring V1 DEFER eliminates the 3 pre-existing VGPR spills on the 128x64
  // DEFER=true instances (vspill=6/3/3) and avoids DEFER's extra rsum WMMA +
  // dual-accumulator VGPR pressure.
  const bool v2 = moe_stage_v2_enabled() &&
                  (group_size & (group_size - 1)) == 0;  // group as a shift
#define STRIX_MOE_W4_ACT(BM, BN, WM, WN, V2)                                  \
  do {                                                                        \
    if (act == kActNone) {                                                    \
      launch_moe_w4<BM, BN, WM, WN, kActNone, false, V2>(m);                  \
    } else if (act == kActSilu) {                                             \
      launch_moe_w4<BM, BN, WM, WN, kActSilu, false, V2>(m);                  \
    } else {                                                                  \
      launch_moe_w4<BM, BN, WM, WN, kActGeluTanh, false, V2>(m);              \
    }                                                                         \
  } while (0)
// V2 for the tiles the plugin's tables use; 64x256 keeps V1 (its V2
// instance spilled), as 128x64 does for symmetry with moe_gemm_w8a16.
#define STRIX_MOE_W4(BM, BN, WM, WN)                                          \
  do {                                                                        \
    if (lut16) {                                                              \
      if constexpr (!(BM == 128 && BN == 64) && !(BM == 64 && BN == 256)) {   \
        if (v2) {                                                             \
          if (act == kActNone)                                                \
            launch_moe_w4<BM, BN, WM, WN, kActNone, false, true, true>(m);    \
          else                                                                \
            launch_moe_w4<BM, BN, WM, WN, kActSilu, false, true, true>(m);    \
          break;                                                              \
        }                                                                     \
      }                                                                       \
      if (act == kActNone)                                                    \
        launch_moe_w4<BM, BN, WM, WN, kActNone, false, false, true>(m);       \
      else                                                                    \
        launch_moe_w4<BM, BN, WM, WN, kActSilu, false, false, true>(m);       \
      break;                                                                  \
    }                                                                         \
    if constexpr (!(BM == 128 && BN == 64) && !(BM == 64 && BN == 256)) {     \
      if (v2) {                                                               \
        STRIX_MOE_W4_ACT(BM, BN, WM, WN, true);                               \
        break;                                                                \
      }                                                                       \
    }                                                                         \
    STRIX_MOE_W4_ACT(BM, BN, WM, WN, false);                                  \
  } while (0)
  if (block_m == 16 && block_n == 64) STRIX_MOE_W4(16, 64, 1, 4);
  else if (block_m == 32 && block_n == 64) STRIX_MOE_W4(32, 64, 2, 2);
  else if (block_m == 64 && block_n == 64) STRIX_MOE_W4(64, 64, 2, 2);
  else if (block_m == 64 && block_n == 128) STRIX_MOE_W4(64, 128, 2, 4);
  else if (block_m == 128 && block_n == 64) STRIX_MOE_W4(128, 64, 2, 2);
  else if (block_m == 128 && block_n == 128) STRIX_MOE_W4(128, 128, 4, 2);
  else if (block_m == 64 && block_n == 256) STRIX_MOE_W4(64, 256, 2, 4);
  else TORCH_CHECK(false, "unsupported block_m/block_n ", block_m, "/", block_n);
#undef STRIX_MOE_W4
#undef STRIX_MOE_W4_ACT
}

}  // namespace

void moe_gemm_w4a16(torch::Tensor& c, const torch::Tensor& a,
                    const torch::Tensor& w, const torch::Tensor& scales,
                    const torch::Tensor& sorted_ids,
                    const torch::Tensor& expert_ids,
                    const torch::Tensor& num_post_padded,
                    const std::optional<torch::Tensor>& topk_weights,
                    int64_t top_k, int64_t block_m, int64_t block_n,
                    bool silu_mul, c10::string_view activation,
                    int64_t group_size) {
  moe_gemm_w4a16_impl(c, a, w, scales, sorted_ids, expert_ids, num_post_padded,
                      topk_weights, top_k, block_m, block_n, silu_mul,
                      activation, group_size, false);
}

void moe_gemm_w4a16_lut16(torch::Tensor& c, const torch::Tensor& a,
                          const torch::Tensor& w, const torch::Tensor& scales,
                          const torch::Tensor& sorted_ids,
                          const torch::Tensor& expert_ids,
                          const torch::Tensor& num_post_padded,
                          const std::optional<torch::Tensor>& topk_weights,
                          int64_t top_k, int64_t block_m, int64_t block_n,
                          bool silu_mul, c10::string_view activation,
                          int64_t group_size) {
  moe_gemm_w4a16_impl(c, a, w, scales, sorted_ids, expert_ids, num_post_padded,
                      topk_weights, top_k, block_m, block_n, silu_mul,
                      activation, group_size, true);
}

}  // namespace strix
