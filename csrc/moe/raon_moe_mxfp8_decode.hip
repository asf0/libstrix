// SPDX-License-Identifier: GPL-3.0-only
// Raon-1-mini routed experts at decode and verify sizes (1-64 tokens, top-6
// of 128): MXFP8 weights (e4m3 bytes, one e8m0 scale per 32 k) read once per
// touched expert for every token routed to it, bf16 activations, fp32 sums.
// Two launches per MoE layer, w13 (gate / up rows interleaved, the SiTU-GLU
// in the epilogue) and w2, between the plugin's Triton route and combine
// (strix_vllm/raon1_mini_kernels.py), replacing its per-(token, slot) Triton
// GEMVs, which read an expert once per slot naming it.
//
// Arithmetic: every product is exact. A weight byte becomes the fp16 holding
// value / 2^8 (shifts and masks, as moe_decode's fp8_raw), widened to fp32
// and truncated to bf16 (exact: at most 4 significant bits), and meets the
// bf16 activation in v_dot2_f32_bf16; a lane's 16-k slice (half a scale
// group) is summed from 0 and scaled by 2^(e8m0 - 119) into the lane's fp32
// accumulator, and the wave sums the lanes in a fixed butterfly. The
// summation order depends on the lane mapping only, so a token's outputs do
// not depend on the batch, the routing of other tokens or the token width.
// w13: gate / up sums rounded to bf16 (the fork's grouped GEMM output), then
// 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25) in fp32 (caps as passed),
// rounded once; w2: the sum rounded to bf16 (routing weights apply in the
// combine, as in the fork).
//
// Layout (moe_decode's w4 streaming kernel, moe_w4_stream_kernel, adapted):
// a wave owns ROWS consecutive weight rows of one expert (w13: 16 rows = 8
// interleaved gate / up pairs; w2: 8 rows) and reads them as one contiguous
// byte range, load j being bytes 512 j + 16 lane: every load is 512
// contiguous bytes and a lane's 16 bytes one 16-k slice of row (32 j + lane)
// / KU (KU = K / 16). The pattern repeats every PJ = KU / gcd(KU, 32) loads
// (RPP = 32 / gcd rows), a period; periods alternate between two register
// buffers and each load is refilled with the same step of the period after
// next as soon as it is consumed (w13: 5 loads a period, 10 in flight per
// wave); w2's 8 rows are one period, all 17 loads issued at once. The
// period's rows accumulate at the top of acc and shift down a period at a
// time, so after the last one acc[r] is row r. Activations ([t][16-byte
// piece][slice], conflict-free reads) and the block's scale bytes are staged
// in LDS; their loads are issued before the weights'.
//
// Routing (moe_decode's scheme): block (x, y) belongs to routed slot y of
// T * top_k. A slot whose rank among the slots naming its expert is a
// multiple of TB runs, for itself and the next TB - 1 slots naming that
// expert (the batch's tokens sharing an expert, e.g. one sequence's verify
// tokens); the others exit before reading any weight. A slot whose id is
// outside [0, E) (-1: CUDA-graph / padding tokens) gets a zero row. The grid
// is (N / rows per block, T * top_k), from shapes only (graph-capturable).
//
// A 5-D weight view [E, N / 128, K / 64, 128, 64] (strix_vllm/
// raon1_moe_layout.py) takes the ktile kernel further down: another lane
// mapping and sum order, per-block token count dispatch.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>
#include <utility>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kRmWaves = 8;
constexpr int kRmThreads = kRmWaves * kWave;
constexpr int kRmMaxSlots = 512;  // 64 tokens x top-8
constexpr int kRmLdsMax = 64 * 1024;

constexpr int rm_gcd(int a, int b) { return b == 0 ? a : rm_gcd(b, a % b); }

typedef __bf16 rm_bf16x2 __attribute__((ext_vector_type(2)));
typedef _Float16 rm_f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float rm_dot2(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(rm_bf16x2, a),
                                         __builtin_bit_cast(rm_bf16x2, b), c, false);
}

// Four e4m3 bytes -> two bf16 pairs (bytes 0, 1 in lo; 2, 3 in hi) holding
// value / 2^8, exact (subnormals included).
__device__ __forceinline__ void e4m3x4_bf16(uint32_t q, uint32_t& lo, uint32_t& hi) {
  const uint32_t q2 = q >> 16;
  const uint32_t h01 = ((q & 0x7Fu) << 7) | ((q & 0x80u) << 8) | ((q & 0x7F00u) << 15) |
                       ((q & 0x8000u) << 16);
  const uint32_t h23 = ((q2 & 0x7Fu) << 7) | ((q2 & 0x80u) << 8) | ((q2 & 0x7F00u) << 15) |
                       ((q2 & 0x8000u) << 16);
  const rm_f16x2 a = __builtin_bit_cast(rm_f16x2, h01);
  const rm_f16x2 b = __builtin_bit_cast(rm_f16x2, h23);
  lo = __builtin_amdgcn_perm(__float_as_uint(static_cast<float>(a[1])),
                             __float_as_uint(static_cast<float>(a[0])), 0x07060302u);
  hi = __builtin_amdgcn_perm(__float_as_uint(static_cast<float>(b[1])),
                             __float_as_uint(static_cast<float>(b[0])), 0x07060302u);
}

__device__ __forceinline__ float rm_round_bf16(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}

__device__ __forceinline__ uint16_t rm_bf16_bits(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}

template <int W, int N>
__device__ __forceinline__ void rm_reduce_stage(float (&a)[N]) {
  const bool hi = (threadIdx.x % kWave) & W;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const float keep = hi ? a[i + W] : a[i];
    const float send = hi ? a[i] : a[i + W];
    a[i] = keep + xor_shuffle_f32(send, W);
  }
}

// ROWS partial sums per lane -> lane l holds the wave's sum of row l % ROWS.
template <int ROWS>
__device__ __forceinline__ float rm_row_sums(float (&v)[ROWS]) {
  if constexpr (ROWS >= 16) rm_reduce_stage<8>(v);
  if constexpr (ROWS >= 8) rm_reduce_stage<4>(v);
  rm_reduce_stage<2>(v);
  rm_reduce_stage<1>(v);
  float s = v[0];
#pragma unroll
  for (int x = ROWS; x < kWave; x <<= 1) s += xor_shuffle_f32(s, x);
  return s;
}

template <int KU, int ROWS, bool SITU, int TB>
constexpr int rm_lds_bytes() {
  return TB * 2 * KU * 16 + kRmWaves * ROWS * (KU / 2);
}

// Weight loads with the nontemporal (streaming) hint, both kernels: 1
// __builtin_nontemporal_load, 0 plain loads. The same bytes either way;
// Raon-1-mini decode of 4 sequences runs 4.2 % faster with 1 (hot-A/B,
// 3 rounds, CI +4.1 to +4.3 %; bench/model/hot_candidates/raon_moe_nt.py).
#ifndef RAON_MOE_DEC_NT
#define RAON_MOE_DEC_NT 1
#endif

__device__ __forceinline__ uint4 dec_load_w(const uint4* p) {
#if RAON_MOE_DEC_NT
  typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return make_uint4(v[0], v[1], v[2], v[3]);
#else
  return *p;
#endif
}

template <int KU, int ROWS, bool SITU, int TB>
__global__ __launch_bounds__(kRmThreads) void raon_moe_mxfp8_kernel(
    uint16_t* __restrict__ out, int64_t ldo, const uint16_t* act, int64_t lda,
    const uint8_t* __restrict__ w, int64_t w_es, const uint8_t* __restrict__ w_scale,
    int64_t s_es, const int32_t* __restrict__ ids, int slots, int a_top_k,
    int num_experts, float gate_cap, float up_cap) {
  constexpr int K = KU * 16;
  constexpr int KS = K / 32;  // scale bytes per weight row
  constexpr int kG = rm_gcd(KU, 32);
  constexpr int PJ = KU / kG;   // loads per period
  constexpr int RPP = 32 / kG;  // rows per period
  constexpr int NP = ROWS / RPP;
  static_assert(ROWS % RPP == 0 && (NP == 1 || NP % 2 == 0), "period layout");
  static_assert(ROWS == 8 || ROWS == 16, "rows per wave");
  constexpr int kBlkRows = kRmWaves * ROWS;
  constexpr int kBlkCols = SITU ? kBlkRows / 2 : kBlkRows;
  constexpr int kActU4 = TB * 2 * KU;
  constexpr int kAL = (kActU4 + kRmThreads - 1) / kRmThreads;
  static_assert((kBlkRows * KS) % 16 == 0, "scale rows of a block: whole uint4");
  constexpr int kScU4 = kBlkRows * KS / 16;
  constexpr int kSL = (kScU4 + kRmThreads - 1) / kRmThreads;

  extern __shared__ __attribute__((aligned(16))) uint4 rm_smem[];
  uint4* s_act = rm_smem;                                         // [t][i][slice]
  uint8_t* s_sc = reinterpret_cast<uint8_t*>(rm_smem + kActU4);  // [row][KS]

  const int tid = threadIdx.x, lane = tid % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int slot0 = blockIdx.y;
  const int e = ids[slot0];
  const int r0 = blockIdx.x * kBlkRows;  // the block's first weight row
  const int c0 = SITU ? r0 / 2 : r0;     // and output column

  if (e < 0 || e >= num_experts) {
    for (int c = tid; c < kBlkCols; c += kRmThreads) out[int64_t(slot0) * ldo + c0 + c] = 0;
    return;
  }

  // Routing (every wave the same, so no barrier): lane t < nrows holds the
  // t-th slot naming e from slot0 on. All ids are requested at once.
  int my_slot = slot0, nrows = 1;
  if constexpr (TB > 1) {
    constexpr int kIdRegs = kRmMaxSlots / kWave;
    // Unpredicated (clamped) loads: a predicated one becomes a branch with
    // its own wait, i.e. one memory latency per load.
    int idv[kIdRegs];
#pragma unroll
    for (int i = 0; i < kIdRegs; ++i) idv[i] = ids[min(i * kWave + lane, slots - 1)];
#pragma unroll
    for (int i = 0; i < kIdRegs; ++i) idv[i] = i * kWave + lane < slots ? idv[i] : -1;
    int rank = 0, cnt = 0;
#pragma unroll
    for (int i = 0; i < kIdRegs; ++i) {
      if (i * kWave >= slots) break;  // uniform
      const int j = i * kWave + lane;
      const bool hit = idv[i] == e;
      rank += __builtin_popcount(__builtin_amdgcn_ballot_w32(hit && j < slot0));
      const uint32_t mask = __builtin_amdgcn_ballot_w32(hit && j >= slot0);
      const int kk = lane - cnt;
      if (kk >= 0 && kk < TB && kk < __builtin_popcount(mask)) {
        uint32_t mm = mask;
        for (int q = 0; q < kk; ++q) mm &= mm - 1u;
        my_slot = i * kWave + __builtin_ctz(mm);
      }
      cnt += __builtin_popcount(mask);
    }
    if (rank % TB) return;  // a leader at a lower rank reads e for this slot
    nrows = __builtin_amdgcn_readfirstlane(cnt < TB ? cnt : TB);
  }
  int slot_t[TB], arow_t[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    slot_t[t] = TB > 1 ? __builtin_amdgcn_readlane(my_slot, t < nrows ? t : 0) : slot0;
    arow_t[t] = slot_t[t] / a_top_k;
  }

  // Global loads in the order they are needed: activations, scale bytes,
  // then the first periods' weights (all in flight together).
  typedef uint32_t rm_astage_t __attribute__((ext_vector_type(4 * kAL)));
  rm_astage_t av;
#pragma unroll
  for (int u = 0; u < kAL; ++u) {
    const int q = min(tid + u * kRmThreads, kActU4 - 1);
    const int t = q / (2 * KU), g = q - t * (2 * KU);
    int row = arow_t[0];
#pragma unroll
    for (int tt = 1; tt < TB; ++tt) row = t == tt ? arow_t[tt] : row;
    const uint4 x = reinterpret_cast<const uint4*>(act + int64_t(row) * lda)[g];
    av[4 * u] = x.x, av[4 * u + 1] = x.y, av[4 * u + 2] = x.z, av[4 * u + 3] = x.w;
  }
  const uint4* sg =
      reinterpret_cast<const uint4*>(w_scale + int64_t(e) * s_es + int64_t(r0) * KS);
  typedef uint32_t rm_sstage_t __attribute__((ext_vector_type(4 * kSL)));
  rm_sstage_t sv;
#pragma unroll
  for (int u = 0; u < kSL; ++u) {
    const uint4 x = sg[min(tid + u * kRmThreads, kScU4 - 1)];
    sv[4 * u] = x.x, sv[4 * u + 1] = x.y, sv[4 * u + 2] = x.z, sv[4 * u + 3] = x.w;
  }
  const uint8_t* wbase = w + int64_t(e) * w_es + int64_t(r0 + wave * ROWS) * K;
  auto wptr = [&](int p) {  // the wave's period p, as uint4 (uniform)
    return reinterpret_cast<const uint4*>(wbase + int64_t(p) * (RPP * K));
  };
  auto issue = [&](uint4 (&buf)[PJ], int p) {
    const uint4* q = wptr(p) + lane;
#pragma unroll
    for (int j = 0; j < PJ; ++j) buf[j] = dec_load_w(q + j * kWave);
  };
  __builtin_amdgcn_sched_barrier(0);
  uint4 A[PJ], B[PJ];
  issue(A, 0);
  if constexpr (NP > 1) issue(B, 1);

  // Stage: activation piece g = 2 s + i of token t -> s_act[t][i][s].
#pragma unroll
  for (int u = 0; u < kAL; ++u) {
    const int q = tid + u * kRmThreads;
    if (q < kActU4) {
      const int t = q / (2 * KU), g = q - t * (2 * KU);
      s_act[t * 2 * KU + (g & 1) * KU + (g >> 1)] =
          make_uint4(av[4 * u], av[4 * u + 1], av[4 * u + 2], av[4 * u + 3]);
    }
  }
#pragma unroll
  for (int u = 0; u < kSL; ++u) {
    const int d = tid + u * kRmThreads;
    if (d < kScU4)
      reinterpret_cast<uint4*>(s_sc)[d] =
          make_uint4(sv[4 * u], sv[4 * u + 1], sv[4 * u + 2], sv[4 * u + 3]);
  }
  barrier();

  // Per-lane slice and scale offsets of each step of a period (the same
  // every period): slice (32 J + lane) % KU of period row (32 J + lane) / KU.
  int aoff[PJ], soff[PJ];
#pragma unroll
  for (int j = 0; j < PJ; ++j) {
    const int q = 32 * j + lane;
    aoff[j] = q % KU;
    soff[j] = (wave * ROWS + q / KU) * KS + (q % KU) / 2;
  }

  float acc[ROWS][TB];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[r][t] = 0.f;

  auto shift = [&]() {
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int t = 0; t < TB; ++t) acc[r][t] = r + RPP < ROWS ? acc[r + RPP][t] : 0.f;
  };

  // One load: step J of period p.
  auto step = [&]<int J>(const uint4& wv, int p, const uint4* ap) {
    uint32_t wd[8];
    e4m3x4_bf16(wv.x, wd[0], wd[1]);
    e4m3x4_bf16(wv.y, wd[2], wd[3]);
    e4m3x4_bf16(wv.z, wd[4], wd[5]);
    e4m3x4_bf16(wv.w, wd[6], wd[7]);
    // 2^(e8m0 - 127) times the 2^8 of the decode.
    const uint32_t sb = s_sc[p * (RPP * KS) + soff[J]];
    const float s = __uint_as_float((sb + 8u) << 23);
    constexpr int r_lo = (32 * J) / KU, r_hi = (32 * J + 31) / KU;
    float sm[r_hi - r_lo + 1];
#pragma unroll
    for (int r = r_lo; r <= r_hi; ++r) {
      const int b0 = r * KU - 32 * J, b1 = (r + 1) * KU - 32 * J;  // lanes [b0, b1)
      sm[r - r_lo] = (b0 <= 0 && b1 >= 32) || (lane >= b0 && lane < b1) ? s : 0.f;
    }
    const uint4* ap_j = ap + aoff[J];
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      if (t < nrows) {  // uniform
        const uint4 x0 = ap_j[(2 * t) * KU];
        const uint4 x1 = ap_j[(2 * t + 1) * KU];
        float d = 0.f;
        d = rm_dot2(wd[0], x0.x, d);
        d = rm_dot2(wd[1], x0.y, d);
        d = rm_dot2(wd[2], x0.z, d);
        d = rm_dot2(wd[3], x0.w, d);
        d = rm_dot2(wd[4], x1.x, d);
        d = rm_dot2(wd[5], x1.y, d);
        d = rm_dot2(wd[6], x1.z, d);
        d = rm_dot2(wd[7], x1.w, d);
#pragma unroll
        for (int r = r_lo; r <= r_hi; ++r) {
          float& a = acc[ROWS - RPP + r][t];
          a = __builtin_fmaf(d, sm[r - r_lo], a);
          asm volatile("" : "+v"(a));
        }
      }
    }
  };
  auto period = [&]<bool REFILL>(uint4 (&buf)[PJ], int p) {
    shift();
    // The activation reads are the same every period; an opaque offset keeps
    // the compiler from hoisting them out of the loop (registers).
    int z = 0;
    asm volatile("" : "+s"(z));
    const uint4* ap = s_act + z;
    const uint4* nq = wptr(REFILL ? p + 2 : p) + lane;
    [&]<int... J>(std::integer_sequence<int, J...>) {
      ((__builtin_amdgcn_sched_barrier(0), step.template operator()<J>(buf[J], p, ap),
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

  // acc[r][t]: lane partials of the wave's row r (SITU: even rows gate, odd
  // rows up of pair r / 2).
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    if (t < nrows) {  // uniform
      float v[ROWS];
#pragma unroll
      for (int r = 0; r < ROWS; ++r) v[r] = acc[r][t];
      const float sum = rm_row_sums<ROWS>(v);  // row lane % ROWS
      uint16_t* o = out + int64_t(slot_t[t]) * ldo + c0;
      if constexpr (SITU) {
        const float g = rm_round_bf16(sum);
        const float u = rm_round_bf16(xor_shuffle_f32(sum, 1));
        if (lane < ROWS && !(lane & 1)) {
          const float sig = 1.f / (1.f + expf(-g));
          const float y = ((gate_cap * tanhf(g / gate_cap)) * sig) * (up_cap * tanhf(u / up_cap));
          o[(wave * ROWS + lane) / 2] = rm_bf16_bits(y);
        }
      } else {
        if (lane < ROWS) o[wave * ROWS + lane] = rm_bf16_bits(sum);
      }
    }
  }
}

struct RmArgs {
  uint16_t* out;
  int64_t ldo;
  const uint16_t* act;
  int64_t lda;
  const uint8_t* w;
  int64_t w_es;
  const uint8_t* s;
  int64_t s_es;
  const int32_t* ids;
  int slots, a_top_k, num_experts;
  float gate_cap, up_cap;
  int n;
};

template <int KU, int ROWS, bool SITU, int TB>
void rm_launch(const RmArgs& a, hipStream_t stream) {
  constexpr int kBlkRows = kRmWaves * ROWS;
  constexpr int lds = rm_lds_bytes<KU, ROWS, SITU, TB>();
  static_assert(lds <= kRmLdsMax, "LDS");
  const dim3 grid(a.n / kBlkRows, a.slots);
  hipLaunchKernelGGL((raon_moe_mxfp8_kernel<KU, ROWS, SITU, TB>), grid, dim3(kRmThreads),
                     lds, stream, a.out, a.ldo, a.act, a.lda, a.w, a.w_es, a.s, a.s_es,
                     a.ids, a.slots, a.a_top_k, a.num_experts, a.gate_cap, a.up_cap);
}

bool rm_aligned16(const torch::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

// ------------------------------------------------------------------ ktile
// The same GEMMs on K-tile-major weights (strix_vllm/raon1_moe_layout.py,
// passed as a 5-D view [E, N / 128, K / 64, 128, 64]): each 128-row x
// 64-byte tile of an expert is contiguous, the tiles of a row tile in K
// order. A block's 128 (w13) or 64 (w2) rows are one row tile (or half of
// one); wave w reads its ROWS rows of each K tile as ROWS / 8 loads of 512
// contiguous bytes, lane l the 16-k slice l % 4 of row 8 h + l / 4. So a lane
// keeps ROWS / 8 accumulators per token (the row-major kernel: ROWS, shifted
// a period at a time) and the wave reduces 4 lanes per row (2 shuffles)
// instead of a 16-row butterfly.
//
// Arithmetic: the same exact products and per-slice sums as above (a 16-k
// v_dot2 chain from 0, scaled into the lane's fp32 accumulator); the lane
// then holds slices i, i + 4, i + 8, ... of its row in K order, and the row
// sum is (l0 + l1) + (l2 + l3). Another order than the row-major kernel's,
// still fixed by the lane mapping alone (batch and token-width invariant).
//
// Per block: the leader's routing as above (SR id registers per lane: slots
// <= 32 SR), then the body for NT tokens, NT the power of two >= the
// block's token count (<= TB): only those tokens' activations are staged and
// multiplied. D weight loads in flight per wave, refilled as consumed.
constexpr int kKtRows = 128, kKtCols = 64, kKtBytes = kKtRows * kKtCols;

// Weight loads in flight per wave for w13 (80 loads of 512 bytes per wave
// at 16 rows; must divide them and be a multiple of ROWS / 8).
#ifndef RAON_MOE_DEC_D13
#define RAON_MOE_DEC_D13 10
#endif
// 1: tokens past the block's count skip their dots (a uniform branch per
// token and load); 0: the NT tokens are all multiplied (rows past the count
// read stale LDS and are not stored).
#ifndef RAON_MOE_DEC_GUARD
#define RAON_MOE_DEC_GUARD 0
#endif
// 1: weights load through a buffer descriptor (K tile offset in an SGPR);
// 0: global loads.
#ifndef RAON_MOE_DEC_BUFFER
#define RAON_MOE_DEC_BUFFER 0
#endif
// 1: a scheduling barrier between loads (each load's work in order).
#ifndef RAON_MOE_DEC_SCHED
#define RAON_MOE_DEC_SCHED 1
#endif
// Rows per wave for w13 (16: a block is one 128-row tile; 8: half of one).
#ifndef RAON_MOE_DEC_ROWS13
#define RAON_MOE_DEC_ROWS13 16
#endif

// f(std::integral_constant<int, NT>) for the smallest power of two NT >= n,
// NT <= TB.
template <int NT, int TB, typename F>
__device__ __forceinline__ void rm_dispatch_pow2(int n, F&& f) {
  if constexpr (NT >= TB) {
    f(std::integral_constant<int, TB>{});
  } else {
    if (n <= NT)
      f(std::integral_constant<int, NT>{});
    else
      rm_dispatch_pow2<NT * 2, TB>(n, f);
  }
}

template <int KT, int ROWS, int TB>
constexpr int rm_kt_lds_bytes() {
  return TB * KT * kKtCols * 2 + kRmWaves * ROWS * (KT * 2);
}

template <int KT, int ROWS, bool SITU, int TB, int SR, int D>
__global__ __launch_bounds__(kRmThreads) void raon_moe_mxfp8_kt_kernel(
    uint16_t* __restrict__ out, int64_t ldo, const uint16_t* act, int64_t lda,
    const uint8_t* __restrict__ w, int64_t w_es, const uint8_t* __restrict__ w_scale,
    int64_t s_es, const int32_t* __restrict__ ids, int slots, int a_top_k,
    int num_experts, float gate_cap, float up_cap) {
  constexpr int K = KT * kKtCols;
  constexpr int KS = K / 32;  // scale bytes per weight row
  constexpr int H = ROWS / 8;  // loads per K tile and wave
  constexpr int L = KT * H;    // loads per wave
  static_assert(ROWS == 8 || ROWS == 16, "rows per wave");
  static_assert(D % H == 0 && L % D == 0 && D <= L, "D: whole K tiles, divides the loads");
  constexpr int kBlkRows = kRmWaves * ROWS;
  static_assert(kKtRows % kBlkRows == 0, "a block inside one row tile");
  constexpr int kBlkCols = SITU ? kBlkRows / 2 : kBlkRows;
  constexpr int kRowU4 = K / 8;  // uint4 per activation row
  static_assert((kBlkRows * KS) % 16 == 0, "scale rows of a block: whole uint4");
  constexpr int kScU4 = kBlkRows * KS / 16;
  constexpr int kSL = (kScU4 + kRmThreads - 1) / kRmThreads;
  static_assert(TB == 1 || (SR >= 1 && SR * kWave <= kRmMaxSlots), "id registers");

  extern __shared__ __attribute__((aligned(16))) uint4 rm_smem[];
  uint4* s_act = rm_smem;                                             // [t][K / 8]
  uint8_t* s_sc = reinterpret_cast<uint8_t*>(rm_smem + TB * kRowU4);  // [row][KS]

  const int tid = threadIdx.x, lane = tid % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int slot0 = blockIdx.y;
  const int e = ids[slot0];
  const int r0 = blockIdx.x * kBlkRows;  // the block's first weight row
  const int c0 = SITU ? r0 / 2 : r0;     // and output column

  if (e < 0 || e >= num_experts) {
    for (int c = tid; c < kBlkCols; c += kRmThreads) out[int64_t(slot0) * ldo + c0 + c] = 0;
    return;
  }

  // Routing, as the row-major kernel (SR id registers instead of 16).
  int my_slot = slot0, nrows = 1;
  if constexpr (TB > 1) {
    int idv[SR];
#pragma unroll
    for (int i = 0; i < SR; ++i) idv[i] = ids[min(i * kWave + lane, slots - 1)];
#pragma unroll
    for (int i = 0; i < SR; ++i) idv[i] = i * kWave + lane < slots ? idv[i] : -1;
    int rank = 0, cnt = 0;
#pragma unroll
    for (int i = 0; i < SR; ++i) {
      if (i * kWave >= slots) break;  // uniform
      const int j = i * kWave + lane;
      const bool hit = idv[i] == e;
      rank += __builtin_popcount(__builtin_amdgcn_ballot_w32(hit && j < slot0));
      const uint32_t mask = __builtin_amdgcn_ballot_w32(hit && j >= slot0);
      const int kk = lane - cnt;
      if (kk >= 0 && kk < TB && kk < __builtin_popcount(mask)) {
        uint32_t mm = mask;
        for (int q = 0; q < kk; ++q) mm &= mm - 1u;
        my_slot = i * kWave + __builtin_ctz(mm);
      }
      cnt += __builtin_popcount(mask);
    }
    if (rank % TB) return;  // a leader at a lower rank reads e for this slot
    nrows = __builtin_amdgcn_readfirstlane(cnt < TB ? cnt : TB);
  }
  int slot_t[TB], arow_t[TB];
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    slot_t[t] = TB > 1 ? __builtin_amdgcn_readlane(my_slot, t < nrows ? t : 0) : slot0;
    arow_t[t] = slot_t[t] / a_top_k;
  }

  // This block's row tile of expert e; wave w's first byte in each K tile.
  const uint8_t* wt = w + int64_t(e) * w_es + int64_t(r0 / kKtRows) * (KT * kKtBytes);
  const uint32_t w_lane = uint32_t(((r0 % kKtRows) + wave * ROWS) * kKtCols + lane * 16);
  // Load j: K tile j / H, rows 8 (j % H) .. + 8 of the wave.
#if RAON_MOE_DEC_BUFFER  // (RAON_MOE_DEC_NT applies to the global loads only)
  const __amdgpu_buffer_rsrc_t w_rs =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(wt), (short)0, -1, 0x31004000);
  auto load_w = [&](int kt, int h) -> uint4 {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(
                                         w_rs, w_lane + uint32_t(h * 8 * kKtCols),
                                         kt * kKtBytes, 0));
  };
#else
  const uint8_t* wl = wt + w_lane;
  auto load_w = [&](int kt, int h) -> uint4 {
    return dec_load_w(
        reinterpret_cast<const uint4*>(wl + int64_t(kt) * kKtBytes + h * 8 * kKtCols));
  };
#endif
  const uint4* sg =
      reinterpret_cast<const uint4*>(w_scale + int64_t(e) * s_es + int64_t(r0) * KS);
  const int sl = lane & 3;   // the lane's 16-k slice of a K tile
  const int rq = lane >> 2;  // and its row within 8

  auto body = [&](auto nt_c) __attribute__((always_inline)) {
    constexpr int NT = decltype(nt_c)::value;
    constexpr int kAL = (NT * kRowU4 + kRmThreads - 1) / kRmThreads;
    const int a_lim = nrows * kRowU4;  // uint4 of the live tokens' rows
    // Global loads in the order they are needed: activations, scale bytes,
    // the first D weight loads (all in flight together).
    // Vector registers, not uint4 arrays: an array copied to LDS becomes a
    // private-memory memcpy (scratch), as in the row-major kernel.
    typedef uint32_t rm_kt_astage_t __attribute__((ext_vector_type(4 * kAL)));
    rm_kt_astage_t av;
#pragma unroll
    for (int u = 0; u < kAL; ++u) {
      const int q = min(tid + u * kRmThreads, a_lim - 1);
      const int t = q / kRowU4, g = q - t * kRowU4;
      int row = arow_t[0];
#pragma unroll
      for (int tt = 1; tt < NT; ++tt) row = t == tt ? arow_t[tt] : row;
      const uint4 x = reinterpret_cast<const uint4*>(act + int64_t(row) * lda)[g];
      av[4 * u] = x.x, av[4 * u + 1] = x.y, av[4 * u + 2] = x.z, av[4 * u + 3] = x.w;
    }
    typedef uint32_t rm_kt_sstage_t __attribute__((ext_vector_type(4 * kSL)));
    rm_kt_sstage_t sv;
#pragma unroll
    for (int u = 0; u < kSL; ++u) {
      const uint4 x = sg[min(tid + u * kRmThreads, kScU4 - 1)];
      sv[4 * u] = x.x, sv[4 * u + 1] = x.y, sv[4 * u + 2] = x.z, sv[4 * u + 3] = x.w;
    }
    __builtin_amdgcn_sched_barrier(0);
    uint4 buf[D];
#pragma unroll
    for (int d = 0; d < D; ++d) buf[d] = load_w(d / H, d % H);

    // Activations [t][K / 8] (uint4 q of the live rows is s_act[q]). The
    // stores are unconditional: threads past the end store the clamped last
    // piece again (the same value), so the compiler cannot sink a load into
    // a conditional store behind the weight loads (a wait for all of them).
#pragma unroll
    for (int u = 0; u < kAL; ++u)
      s_act[min(tid + u * kRmThreads, a_lim - 1)] =
          make_uint4(av[4 * u], av[4 * u + 1], av[4 * u + 2], av[4 * u + 3]);
#pragma unroll
    for (int u = 0; u < kSL; ++u)
      reinterpret_cast<uint4*>(s_sc)[min(tid + u * kRmThreads, kScU4 - 1)] =
          make_uint4(sv[4 * u], sv[4 * u + 1], sv[4 * u + 2], sv[4 * u + 3]);
    barrier();

    float acc[H][NT];
#pragma unroll
    for (int h = 0; h < H; ++h)
#pragma unroll
      for (int t = 0; t < NT; ++t) acc[h][t] = 0.f;

    // One load: K tile kt, rows 8 h .. + 8 of the wave.
    auto step = [&](const uint4& wv, int kt, int h) __attribute__((always_inline)) {
      uint32_t wd[8];
      e4m3x4_bf16(wv.x, wd[0], wd[1]);
      e4m3x4_bf16(wv.y, wd[2], wd[3]);
      e4m3x4_bf16(wv.z, wd[4], wd[5]);
      e4m3x4_bf16(wv.w, wd[6], wd[7]);
      // An opaque zero per load keeps the compiler from hoisting every
      // load's LDS reads to the top (registers).
      int z = 0;
      asm volatile("" : "+s"(z));
      // 2^(e8m0 - 127) times the 2^8 of the decode.
      const uint32_t sb = s_sc[z + (wave * ROWS + 8 * h + rq) * KS + 2 * kt + (sl >> 1)];
      const float s = __uint_as_float((sb + 8u) << 23);
      const uint4* ap = s_act + z + kt * (kKtCols / 8) + 2 * sl;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        if (RAON_MOE_DEC_GUARD == 0 || t < nrows) {  // uniform
          const uint4 x0 = ap[t * kRowU4];
          const uint4 x1 = ap[t * kRowU4 + 1];
          float d = 0.f;
          d = rm_dot2(wd[0], x0.x, d);
          d = rm_dot2(wd[1], x0.y, d);
          d = rm_dot2(wd[2], x0.z, d);
          d = rm_dot2(wd[3], x0.w, d);
          d = rm_dot2(wd[4], x1.x, d);
          d = rm_dot2(wd[5], x1.y, d);
          d = rm_dot2(wd[6], x1.z, d);
          d = rm_dot2(wd[7], x1.w, d);
          float& a = acc[h][t];
          a = __builtin_fmaf(d, s, a);
          // Pinned here (volatile asm stays in order), so the compiler cannot
          // sink every load's work to the end and keep all inputs live.
          asm volatile("" : "+v"(a));
        }
      }
    };
    // D loads from load j0 (a multiple of D, so of H): consume each, then
    // refill it with load j0 + D + d.
    auto round = [&]<bool REFILL>(int kt0) __attribute__((always_inline)) {
#pragma unroll
      for (int d = 0; d < D; ++d) {
        if constexpr (RAON_MOE_DEC_SCHED) __builtin_amdgcn_sched_barrier(0);
        step(buf[d], kt0 + d / H, d % H);
        if constexpr (REFILL) buf[d] = load_w(kt0 + (D + d) / H, d % H);
      }
    };
#pragma unroll 1
    for (int kt0 = 0; kt0 < (L - D) / H; kt0 += D / H) round.template operator()<true>(kt0);
    round.template operator()<false>((L - D) / H);

    // Rows: 4 lanes each, (l0 + l1) + (l2 + l3) in every one of them.
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      if (t < nrows) {  // uniform
        uint16_t* o = out + int64_t(slot_t[t]) * ldo + c0;
#pragma unroll
        for (int h = 0; h < H; ++h) {
          float v = acc[h][t];
          v += xor_shuffle_f32(v, 1);
          v += xor_shuffle_f32(v, 2);
          const int row = wave * ROWS + 8 * h + rq;  // in the block
          if constexpr (SITU) {
            // Even rows gate, odd rows up (lane ^ 4: row ^ 1).
            const float g = rm_round_bf16(v);
            const float u = rm_round_bf16(xor_shuffle_f32(v, 4));
            if ((lane & 7) == 0) {
              const float sig = 1.f / (1.f + expf(-g));
              const float y =
                  ((gate_cap * tanhf(g / gate_cap)) * sig) * (up_cap * tanhf(u / up_cap));
              o[row / 2] = rm_bf16_bits(y);
            }
          } else {
            if (sl == 0) o[row] = rm_bf16_bits(v);
          }
        }
      }
    }
  };
  rm_dispatch_pow2<1, TB>(nrows, body);
}

template <int KT, int ROWS, bool SITU, int TB, int SR, int D>
void rm_kt_launch(const RmArgs& a, hipStream_t stream) {
  constexpr int kBlkRows = kRmWaves * ROWS;
  constexpr int lds = rm_kt_lds_bytes<KT, ROWS, TB>();
  static_assert(lds <= kRmLdsMax, "LDS");
  const dim3 grid(a.n / kBlkRows, a.slots);
  hipLaunchKernelGGL((raon_moe_mxfp8_kt_kernel<KT, ROWS, SITU, TB, SR, D>), grid,
                     dim3(kRmThreads), lds, stream, a.out, a.ldo, a.act, a.lda, a.w, a.w_es,
                     a.s, a.s_es, a.ids, a.slots, a.a_top_k, a.num_experts, a.gate_cap,
                     a.up_cap);
}

// Id registers per lane for `slots`: 4 (<= 128 slots, 21 tokens of top-6)
// or 16 (<= 512).
template <int KT, int ROWS, bool SITU, int TB, int D>
void rm_kt_launch_sr(const RmArgs& a, hipStream_t stream) {
  if constexpr (TB == 1) {
    rm_kt_launch<KT, ROWS, SITU, 1, 1, D>(a, stream);
  } else {
    if (a.slots <= 4 * kWave)
      rm_kt_launch<KT, ROWS, SITU, TB, 4, D>(a, stream);
    else
      rm_kt_launch<KT, ROWS, SITU, TB, kRmMaxSlots / kWave, D>(a, stream);
  }
}

}  // namespace

// out[slot] = act[slot / a_top_k] @ w[ids[slot]]^T for every routed slot
// (<= 512), MXFP8 weights w [E, N, K] (float8_e4m3fn), or the same weights
// K-tile-major as the 5-D view [E, N / 128, K / 64, 128, 64] (the ktile
// kernel above), with e8m0 scales w_scale [E, N, K / 32] (uint8). gate_cap > 0: the w13 GEMM with
// interleaved (gate, up) rows, out [slots, N / 2] = SiTU-GLU of the
// bf16-rounded pairs (K 2,560); else the w2 GEMM, out [slots, N] (K 1,088).
// tb: tokens read per expert pass (1, 2, 4, 8; 16 for w2), the batch's
// tokens rounded up to a power of two at most; an expert named by more slots
// streams once per tb of them.
void raon_moe_mxfp8_decode(torch::Tensor& out, const torch::Tensor& act,
                           const torch::Tensor& w, const torch::Tensor& w_scale,
                           const torch::Tensor& ids, int64_t a_top_k, double gate_cap,
                           double up_cap, int64_t tb) {
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous(), "ids: contiguous int32");
  const int64_t slots = ids.numel();
  TORCH_CHECK(slots <= kRmMaxSlots, "raon_moe_mxfp8_decode takes at most ", kRmMaxSlots,
              " routed slots");
  if (slots == 0) return;
  // [E, N, K] rows, or the K-tile-major view [E, N / 128, K / 64, 128, 64].
  const bool ktile = w.dim() == 5;
  TORCH_CHECK(w.scalar_type() == at::kFloat8_e4m3fn && (w.dim() == 3 || ktile) &&
                  w.is_contiguous() && rm_aligned16(w) &&
                  (!ktile || (w.size(3) == kKtRows && w.size(4) == kKtCols)),
              "w: contiguous float8_e4m3fn [E, N, K] or [E, N / 128, K / 64, 128, 64], "
              "16-byte aligned");
  const int64_t e = w.size(0);
  const int64_t n = ktile ? w.size(1) * kKtRows : w.size(1);
  const int64_t k = ktile ? w.size(2) * kKtCols : w.size(2);
  TORCH_CHECK(w_scale.scalar_type() == at::kByte && w_scale.dim() == 3 &&
                  w_scale.is_contiguous() && w_scale.size(0) == e && w_scale.size(1) == n &&
                  w_scale.size(2) * 32 == k && rm_aligned16(w_scale),
              "w_scale: contiguous uint8 (e8m0) [E, N, K / 32], 16-byte aligned");
  const bool situ = gate_cap > 0.0;
  if (situ) {
    TORCH_CHECK(up_cap > 0.0 && k == 2560 && n % (kRmWaves * 16) == 0,
                "w13: K 2,560, N % 128 == 0, positive caps");
  } else {
    TORCH_CHECK(k == 1088 && n % (kRmWaves * 8) == 0, "w2: K 1,088, N % 64 == 0");
  }
  TORCH_CHECK(act.scalar_type() == at::kBFloat16 && act.dim() == 2 && act.stride(1) == 1 &&
                  act.size(1) == k && act.stride(0) % 8 == 0 && rm_aligned16(act),
              "act: bf16 [rows, K] with 16-byte aligned rows");
  TORCH_CHECK(a_top_k >= 1 && (slots - 1) / a_top_k < act.size(0),
              "act has fewer rows than slots / a_top_k");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.stride(1) == 1 &&
                  out.size(0) >= slots && out.size(1) == (situ ? n / 2 : n),
              "out: bf16 [>= slots, situ ? N / 2 : N] with unit column stride");
  TORCH_CHECK(tb == 1 || tb == 2 || tb == 4 || tb == 8 || (tb == 16 && !situ),
              "tb must be 1, 2, 4, 8 (16 for w2)");
  const c10::cuda::OptionalCUDAGuard guard(device_of(w));
  const RmArgs a{reinterpret_cast<uint16_t*>(out.data_ptr()),
                 out.stride(0),
                 reinterpret_cast<const uint16_t*>(act.data_ptr()),
                 act.stride(0),
                 reinterpret_cast<const uint8_t*>(w.data_ptr()),
                 w.stride(0),
                 w_scale.data_ptr<uint8_t>(),
                 w_scale.stride(0),
                 ids.data_ptr<int32_t>(),
                 int(slots),
                 int(a_top_k),
                 int(e),
                 float(gate_cap),
                 float(up_cap),
                 int(n)};
  auto stream = at::hip::getCurrentHIPStream();
  if (ktile) {
    constexpr int R13 = RAON_MOE_DEC_ROWS13, D13 = RAON_MOE_DEC_D13;
    if (situ) {
      TORCH_CHECK(n % (kRmWaves * R13) == 0, "w13: N % ", kRmWaves * R13, " == 0");
      switch (tb) {
        case 1: return rm_kt_launch_sr<40, R13, true, 1, D13>(a, stream);
        case 2: return rm_kt_launch_sr<40, R13, true, 2, D13>(a, stream);
        case 4: return rm_kt_launch_sr<40, R13, true, 4, D13>(a, stream);
        default: return rm_kt_launch_sr<40, R13, true, 8, D13>(a, stream);
      }
    }
    switch (tb) {
      case 1: return rm_kt_launch_sr<17, 8, false, 1, 17>(a, stream);
      case 2: return rm_kt_launch_sr<17, 8, false, 2, 17>(a, stream);
      case 4: return rm_kt_launch_sr<17, 8, false, 4, 17>(a, stream);
      case 8: return rm_kt_launch_sr<17, 8, false, 8, 17>(a, stream);
      default: return rm_kt_launch_sr<17, 8, false, 16, 17>(a, stream);
    }
  }
  if (situ) {
    switch (tb) {
      case 1: return rm_launch<160, 16, true, 1>(a, stream);
      case 2: return rm_launch<160, 16, true, 2>(a, stream);
      case 4: return rm_launch<160, 16, true, 4>(a, stream);
      default: return rm_launch<160, 16, true, 8>(a, stream);
    }
  }
  switch (tb) {
    case 1: return rm_launch<68, 8, false, 1>(a, stream);
    case 2: return rm_launch<68, 8, false, 2>(a, stream);
    case 4: return rm_launch<68, 8, false, 4>(a, stream);
    case 8: return rm_launch<68, 8, false, 8>(a, stream);
    default: return rm_launch<68, 8, false, 16>(a, stream);
  }
}

}  // namespace strix
