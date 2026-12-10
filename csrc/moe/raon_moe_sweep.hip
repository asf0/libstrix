// SPDX-License-Identifier: GPL-3.0-only
// Raon-1-mini routed experts at decode / verify sizes as persistent "sweep"
// kernels on the ktile weight layout (strix_vllm/raon1_moe_layout.py, the 5-D
// view [E, N / 128, K / 64, 128, 64]): w13 with the SiTU-GLU epilogue, then
// w2. A replacement for raon_moe_mxfp8_decode (and the Triton per-(token,
// slot) GEMVs) where the batch has little work: one token routes 6 experts,
// 34.5 MB of w13 and 17.2 MB of w2.
//
// Why (design: .py2cpp/p4-t2-design.md). The ktile kernel streams one 128-row
// tile (320 KiB) per block: at one token w13 is 102 blocks, w2 240 blocks of
// 68 KiB, each block issuing its loads, draining and exiting. That runs at
// 1.31x (w13) and 1.37x (w2) the 243 GB/s read floor at one token, against
// 1.08-1.14x at 8-16 tokens, where the same kernel has 8x the blocks. Here a
// fixed grid of `blocks` workgroups (a multiple of the CU count, all
// resident) splits the whole call into equal work units and keeps one
// rolling window of weight loads in flight per wave from its first unit to
// its last: one ramp and one drain per launch instead of one per block, and
// every CU busy until the end.
//
// Work (grouped by expert). The call's routed slots (<= 512: 64 tokens x
// top-8) are grouped by expert: every expert named by c slots gets
// ceil(c / TB) passes ("entries") of up to TB slots, entries in expert order,
// an expert's slots in slot order. A verify step's rows (and requests) share
// experts, so an expert's weights are read once per TB of its slots, not once
// per slot or token. Every block derives the same plan from `ids` (a bit per
// (expert, slot), popcounts and one block scan: no order-dependent atomics),
// so nothing is laid out on the host. A unit is (entry, group of UR rows, K
// chunk of C K tiles): UR rows x C x 64 bytes of one expert. Units are
// numbered expert-major, then rows, then K (the ktile byte order of an
// expert), then the expert's entries: an expert with more than TB slots
// reads each weight chunk for its passes back to back (the repeats hit the
// L2). They are dealt to blocks as equal contiguous ranges (RAON_SWEEP_ORDER
// 0) or round-robin (1: the blocks sweep memory together). The unit count
// depends on the routing, so the ranges are computed on the device; the grid
// comes from shapes only (graph-capturable).
//
// A block's 8 waves share a unit: wave w owns UR / 8 rows, lane l the 16-k
// slice l % 4 of row 8 h + l / 4 of each K tile (one 512-byte load per 8 rows
// and K tile, as the ktile kernel). Each wave keeps D such loads in flight;
// the load refilled after step s is step s + D of the block's sequence,
// across unit boundaries. Activations and the scale bytes of a unit are
// staged in LDS (double-buffered; loads issued one unit ahead), one barrier
// per unit.
//
// Arithmetic: the ktile kernel's (e4m3 -> exact bf16 via fp16, a 16-k
// v_dot2_f32_bf16 chain from 0 per load, scaled by 2^(e8m0 - 119) into the
// lane's fp32 accumulator, then (l0 + l1) + (l2 + l3) over a row's 4 lanes).
// With C = K / 64 (one chunk) a row's sum is that kernel's bit for bit. With
// C < K / 64 each chunk's sum is a partial (fp32, to `partials`), and the
// last block to finish a (entry, row group) - a counter per group, zeroed by
// that block - adds the partials in K order and runs the epilogue: the order
// depends on C only, never on the timing, the batch or how the slots are
// grouped into passes (a slot's sums are the same for any TB). w13: the gate / up
// sums rounded to bf16, then 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25) in
// fp32 (caps as passed), rounded once; w2: the sum rounded to bf16.
// Slots whose id is outside [0, E) (-1: padding / graph tokens) get zero
// rows.
//
// RAON_SWEEP_PROBE=1 builds a memory-pattern probe instead: the same loads,
// grid and unit order, no arithmetic (the loaded words are xor-folded into the
// output so the loads stay). Its time against the real kernel's separates the
// access pattern from the arithmetic (bench/kernels/raon_moe_sweep.py).
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"

// Unit order: 0 = each block a contiguous range of units, 1 = unit u on block
// u % blocks (the grid sweeps memory front to back together).
#ifndef RAON_SWEEP_ORDER
#define RAON_SWEEP_ORDER 0
#endif
// Weight loads with the nontemporal (streaming) hint: 0 none, 1 both
// matrices, 2 w13 only, 3 w2 only.
#ifndef RAON_SWEEP_NT
#define RAON_SWEEP_NT 0
#endif
// Weight loads in flight per wave (the largest divisor of a unit's loads up
// to this; w2 units of 17 K tiles take 17).
#ifndef RAON_SWEEP_D13
#define RAON_SWEEP_D13 10
#endif
#ifndef RAON_SWEEP_D2
#define RAON_SWEEP_D2 17
#endif
// Rows per unit: 128 (a row tile, 16 rows per wave) or 64 (8 per wave).
#ifndef RAON_SWEEP_ROWS13
#define RAON_SWEEP_ROWS13 128
#endif
#ifndef RAON_SWEEP_ROWS2
#define RAON_SWEEP_ROWS2 64
#endif
// 1: loads only (memory-pattern probe), see above.
#ifndef RAON_SWEEP_PROBE
#define RAON_SWEEP_PROBE 0
#endif

namespace strix {
namespace {

constexpr int kSwWaves = 8;
constexpr int kSwThreads = kSwWaves * kWave;
constexpr int kSwMaxSlots = 512;   // 64 tokens x top-8
constexpr int kSwMaxExperts = 256;
constexpr int kSwRows = 128, kSwCols = 64, kSwTile = kSwRows * kSwCols;

typedef __bf16 sw_bf16x2 __attribute__((ext_vector_type(2)));
typedef _Float16 sw_f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float sw_dot2(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(sw_bf16x2, a),
                                         __builtin_bit_cast(sw_bf16x2, b), c, false);
}

// Four e4m3 bytes -> two bf16 pairs holding value / 2^8, exact (the ktile
// kernel's e4m3x4_bf16).
__device__ __forceinline__ void sw_e4m3x4(uint32_t q, uint32_t& lo, uint32_t& hi) {
  const uint32_t q2 = q >> 16;
  const uint32_t h01 = ((q & 0x7Fu) << 7) | ((q & 0x80u) << 8) | ((q & 0x7F00u) << 15) |
                       ((q & 0x8000u) << 16);
  const uint32_t h23 = ((q2 & 0x7Fu) << 7) | ((q2 & 0x80u) << 8) | ((q2 & 0x7F00u) << 15) |
                       ((q2 & 0x8000u) << 16);
  const sw_f16x2 a = __builtin_bit_cast(sw_f16x2, h01);
  const sw_f16x2 b = __builtin_bit_cast(sw_f16x2, h23);
  lo = __builtin_amdgcn_perm(__float_as_uint(static_cast<float>(a[1])),
                             __float_as_uint(static_cast<float>(a[0])), 0x07060302u);
  hi = __builtin_amdgcn_perm(__float_as_uint(static_cast<float>(b[1])),
                             __float_as_uint(static_cast<float>(b[0])), 0x07060302u);
}

__device__ __forceinline__ float sw_round_bf16(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}
__device__ __forceinline__ uint16_t sw_bf16_bits(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}

template <bool SITU>
__device__ __forceinline__ uint4 sw_load_w(const uint4* p) {
  constexpr bool nt = RAON_SWEEP_NT == 1 || (RAON_SWEEP_NT == 2 && SITU) ||
                      (RAON_SWEEP_NT == 3 && !SITU);
  if constexpr (nt) {
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
  } else {
    return *p;
  }
}

__device__ __forceinline__ float sw_load_coherent(const float* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

constexpr int sw_largest_divisor_le(int n, int cap) {
  int d = 1;
  for (int i = 1; i <= n && i <= cap; ++i)
    if (n % i == 0) d = i;
  return d;
}

// Per-block plan in LDS: the passes (entries) of the call. Entry j holds the
// slots slot_list[ent_start[j] .. + ent_nt[j]); an expert's entries are
// ent_first .. ent_first + ent_nsub - 1 (the same values in each of them).
struct alignas(16) SwPlan {
  int n_ent;
  int16_t ent_e[kSwMaxSlots];
  int16_t ent_start[kSwMaxSlots];
  int16_t ent_nt[kSwMaxSlots];
  int16_t ent_first[kSwMaxSlots];
  int16_t ent_nsub[kSwMaxSlots];
  int16_t slot_list[kSwMaxSlots];
};
constexpr int kSwPlanBytes = (int(sizeof(SwPlan)) + 15) / 16 * 16;

// Scratch of the plan build (aliases the staging buffers): a bit per
// (expert, slot), the experts' packed scan values and 8 wave sums.
__host__ __device__ constexpr int sw_plan_tmp_bytes(int experts, int slots) {
  return (experts * ((slots + 31) / 32) + experts + kSwWaves) * 4;
}

// Every block computes the same plan from ids (all threads; the caller
// barriers after): slot s of expert e sets bit s of e's row; an expert's
// count and rank of a slot are popcounts, so the plan does not depend on the
// order the bits were set in. One block scan of (count | passes << 16) over
// the experts gives each expert's first slot position and first entry.
template <int TB>
__device__ void sw_build_plan(SwPlan& pl, uint32_t* tmp, const int32_t* ids, int slots,
                              int num_experts) {
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int W = (slots + 31) / 32;
  uint32_t* bits = tmp;                                        // [E][W]
  int* base = reinterpret_cast<int*>(tmp + num_experts * W);  // [E]
  int* wsum = base + num_experts;                              // [8]
  for (int i = tid; i < num_experts * W; i += kSwThreads) bits[i] = 0;
  barrier();
  for (int s = tid; s < slots; s += kSwThreads) {
    const int e = ids[s];
    if (e >= 0 && e < num_experts) atomicOr(&bits[e * W + s / 32], 1u << (s % 32));
  }
  barrier();
  int cnt = 0;
  if (tid < num_experts)
    for (int w = 0; w < W; ++w) cnt += __builtin_popcount(bits[tid * W + w]);
  const int nsub = (cnt + TB - 1) / TB;
  const int v = cnt | (nsub << 16);  // both sums <= 512: no carry
  int x = v;
#pragma unroll
  for (int o = 1; o < kWave; o <<= 1) {
    const int y = __shfl_up(x, o, kWave);
    if (lane >= o) x += y;
  }
  if (lane == kWave - 1) wsum[wave] = x;
  barrier();
  int off = 0;
  for (int i = 0; i < wave; ++i) off += wsum[i];
  const int excl = off + x - v;
  if (tid == kSwThreads - 1) pl.n_ent = (off + x) >> 16;
  if (tid < num_experts) {
    base[tid] = excl;
    const int sb = excl & 0xffff, eb = excl >> 16;
    for (int k = 0; k < nsub; ++k) {
      pl.ent_e[eb + k] = int16_t(tid);
      pl.ent_start[eb + k] = int16_t(sb + k * TB);
      pl.ent_nt[eb + k] = int16_t(min(TB, cnt - k * TB));
      pl.ent_first[eb + k] = int16_t(eb);
      pl.ent_nsub[eb + k] = int16_t(nsub);
    }
  }
  barrier();
  for (int s = tid; s < slots; s += kSwThreads) {
    const int e = ids[s];
    if (e >= 0 && e < num_experts) {
      const uint32_t* r = bits + e * W;
      int rank = __builtin_popcount(r[s / 32] & ((1u << (s % 32)) - 1u));
      for (int w = 0; w < s / 32; ++w) rank += __builtin_popcount(r[w]);
      pl.slot_list[(base[e] & 0xffff) + rank] = int16_t(s);
    }
  }
}

template <int KT, int UR, int C, bool SITU, int TB>
struct SwShape {
  static constexpr int K = KT * kSwCols;
  static constexpr int KS = K / 32;         // scale bytes per weight row
  static constexpr int RPW = UR / kSwWaves;  // rows per wave
  static constexpr int H = RPW / 8;          // loads per K tile and wave
  static constexpr int P = KT / C;           // K chunks (partials) per row group
  static constexpr int S = C * H;            // loads per unit and wave
  static constexpr int D =
      sw_largest_divisor_le(S, SITU ? RAON_SWEEP_D13 : RAON_SWEEP_D2);
  static constexpr int SP = C == KT ? KS : 2 * C;  // staged scale bytes per row
  static constexpr int kActU4 = TB * C * kSwCols / 8;  // staged activation uint4
  static constexpr int kScW = UR * SP / 4;             // staged scale words
  static constexpr int kAL = (kActU4 + kSwThreads - 1) / kSwThreads;
  static constexpr int kSL = (kScW + kSwThreads - 1) / kSwThreads;
  static constexpr int kBufBytes = kActU4 * 16 + kScW * 4;
  static_assert(UR == 64 || UR == 128, "rows per unit");
  static_assert(KT % C == 0 && (C == KT || C % 2 == 0), "K chunk: divides K / 64, even");
  static_assert((UR * SP) % 4 == 0, "scale rows: whole words");
  static_assert(kBufBytes % 16 == 0, "LDS buffers: 16-byte aligned");
  // Dynamic LDS: the plan, then the staging buffers (the plan build's scratch
  // before them); plus the kernel's static s_done / s_last_block.
  static constexpr int kLds = kSwPlanBytes + 2 * kBufBytes;
  static constexpr int kStatic = (kSwThreads + 1) * 4;
  static constexpr int kTmpMax = sw_plan_tmp_bytes(kSwMaxExperts, kSwMaxSlots);
  static constexpr bool kFits =
      kSwPlanBytes + (2 * kBufBytes > kTmpMax ? 2 * kBufBytes : kTmpMax) + kStatic <=
      64 * 1024;  // tb 8 needs a K chunk <= 20, tb 16 <= 10
};

template <int KT, int UR, int C, bool SITU, int TB>
__global__ __launch_bounds__(kSwThreads) void raon_moe_sweep_kernel(
    uint16_t* __restrict__ out, int64_t ldo, float* __restrict__ partials,
    int32_t* __restrict__ counters, const uint16_t* act, int64_t lda,
    const uint8_t* __restrict__ w, int64_t w_es, const uint8_t* __restrict__ w_scale,
    int64_t s_es, const int32_t* __restrict__ ids, int slots, int a_top_k, int num_experts,
    int n, float gate_cap, float up_cap) {
  using Sh = SwShape<KT, UR, C, SITU, TB>;
  static_assert(Sh::kFits, "LDS");
  constexpr int K = Sh::K, KS = Sh::KS, RPW = Sh::RPW, H = Sh::H, P = Sh::P, S = Sh::S,
                D = Sh::D, SP = Sh::SP;
  constexpr int kActU4 = Sh::kActU4, kScW = Sh::kScW, kAL = Sh::kAL, kSL = Sh::kSL;
  const int NG = n / UR;         // row groups per expert
  const int UPE = NG * P;        // units per entry

  extern __shared__ __attribute__((aligned(16))) uint4 sw_smem[];
  SwPlan& pl = *reinterpret_cast<SwPlan*>(sw_smem);
  uint8_t* lds = reinterpret_cast<uint8_t*>(sw_smem) + kSwPlanBytes;  // staging

  const int tid = threadIdx.x, lane = tid % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int G = gridDim.x, b = blockIdx.x;

  // Zero rows for slots outside [0, E) (block s % G writes slot s).
  for (int s = b; s < slots; s += G) {
    const int e = ids[s];
    if (e < 0 || e >= num_experts) {
      const int cols = SITU ? n / 2 : n;
      for (int c = tid; c < cols; c += kSwThreads) out[int64_t(s) * ldo + c] = 0;
    }
  }

  sw_build_plan<TB>(pl, reinterpret_cast<uint32_t*>(lds), ids, slots, num_experts);
  barrier();
  const int n_ent = __builtin_amdgcn_readfirstlane(pl.n_ent);
  const int U = n_ent * UPE;
#if RAON_SWEEP_ORDER == 0
  const int u_first = int((int64_t(b) * U) / G);
  const int u_count = int((int64_t(b + 1) * U) / G) - u_first;
  auto unit_of = [&](int i) { return u_first + i; };
  auto holds = [&](int u) { return u >= u_first && u < u_first + u_count; };
#else
  const int u_count = b < U ? (U - b + G - 1) / G : 0;
  auto unit_of = [&](int i) { return b + i * G; };
  auto holds = [&](int u) { return u >= 0 && u < U && u % G == b; };
#endif
  // Split groups (P > 1): the last block to arrive (counters[0]) zeroes the
  // group counters for the next call; every block reads its counters before
  // it arrives.
  __shared__ int s_last_block;
  auto arrive = [&]() {
    barrier();
    if (tid == 0) {
      __threadfence();
      s_last_block = atomicAdd(counters, 1) == G - 1;
    }
    barrier();
    if (s_last_block) {
      for (int i = tid; i < U / P; i += kSwThreads) counters[1 + i] = 0;
      if (tid == 0) counters[0] = 0;
    }
  };
  if (u_count <= 0) {
    if constexpr (P > 1) arrive();
    return;
  }

  struct Unit {
    int j, g, p, e, nsub;
  };
  // Unit u: its expert's units are [first * UPE, (first + nsub) * UPE), in
  // the order (row group, K chunk, entry); u / UPE lies in that range.
  auto decode_any = [&](int u) {
    Unit x;
    const int j0 = u / UPE;
    const int first = pl.ent_first[j0];
    x.nsub = pl.ent_nsub[j0];
    const int r = u - first * UPE;
    const int rest = r / x.nsub;
    x.j = first + (r - rest * x.nsub);
    x.g = rest / P;
    x.p = rest - x.g * P;
    x.e = pl.ent_e[j0];
    return x;
  };
  auto decode = [&](int u) {  // u uniform
    Unit x = decode_any(u);
    x.j = __builtin_amdgcn_readfirstlane(x.j);
    x.g = __builtin_amdgcn_readfirstlane(x.g);
    x.p = __builtin_amdgcn_readfirstlane(x.p);
    x.e = __builtin_amdgcn_readfirstlane(x.e);
    x.nsub = __builtin_amdgcn_readfirstlane(x.nsub);
    return x;
  };
  // Wave w's lane offset inside a K tile of its rows (row 8 h + l / 4 of the
  // wave, 16-byte slice l % 4).
  const int sl = lane & 3, rq = lane >> 2;
  auto unit_wbase = [&](const Unit& x) {
    const int r0 = x.g * UR;
    return w + int64_t(x.e) * w_es + int64_t(r0 / kSwRows) * (KT * kSwTile) +
           int64_t(x.p * C) * kSwTile + ((r0 % kSwRows) + wave * RPW) * kSwCols + lane * 16;
  };
  // Load q of a unit: K tile q / H of the chunk, rows 8 (q % H) of the wave.
  auto load_step = [&](const uint8_t* wb, int q) -> uint4 {
    return sw_load_w<SITU>(reinterpret_cast<const uint4*>(wb + int64_t(q / H) * kSwTile +
                                                    (q % H) * 8 * kSwCols));
  };

  // Staging of a unit (activations [TB][C * 64] bf16, scale bytes [UR][SP])
  // through registers into LDS buffer `buf`.
  typedef uint32_t sw_astage_t __attribute__((ext_vector_type(4 * kAL)));
  typedef uint32_t sw_sstage_t __attribute__((ext_vector_type(kSL)));
  auto stage_load = [&](const Unit& x, sw_astage_t& av, sw_sstage_t& sv) {
    const int nt = __builtin_amdgcn_readfirstlane(pl.ent_nt[x.j]);
    const int st = __builtin_amdgcn_readfirstlane(pl.ent_start[x.j]);
#pragma unroll
    for (int i = 0; i < kAL; ++i) {
      const int q = min(tid + i * kSwThreads, kActU4 - 1);
      const int t = q / (C * 8), g = q - t * (C * 8);
      const int slot = pl.slot_list[st + min(t, nt - 1)];
      const uint4 v = reinterpret_cast<const uint4*>(act + int64_t(slot / a_top_k) * lda)
          [(x.p * C) * 8 + g];
      av[4 * i] = v.x, av[4 * i + 1] = v.y, av[4 * i + 2] = v.z, av[4 * i + 3] = v.w;
    }
    const uint8_t* sb = w_scale + int64_t(x.e) * s_es + int64_t(x.g * UR) * KS;
#pragma unroll
    for (int i = 0; i < kSL; ++i) {
      const int q = min(tid + i * kSwThreads, kScW - 1);
      if constexpr (C == KT) {
        sv[i] = reinterpret_cast<const uint32_t*>(sb)[q];
      } else {
        constexpr int WPR = SP / 4;  // words per row segment
        const int r = q / WPR, c = q - r * WPR;
        sv[i] = *reinterpret_cast<const uint32_t*>(sb + int64_t(r) * KS + 2 * C * x.p + 4 * c);
      }
    }
  };
  auto stage_store = [&](int buf, const sw_astage_t& av, const sw_sstage_t& sv) {
    uint4* a = reinterpret_cast<uint4*>(lds + buf * Sh::kBufBytes);
    uint32_t* s = reinterpret_cast<uint32_t*>(lds + buf * Sh::kBufBytes + kActU4 * 16);
#pragma unroll
    for (int i = 0; i < kAL; ++i)
      a[min(tid + i * kSwThreads, kActU4 - 1)] =
          make_uint4(av[4 * i], av[4 * i + 1], av[4 * i + 2], av[4 * i + 3]);
#pragma unroll
    for (int i = 0; i < kSL; ++i) s[min(tid + i * kSwThreads, kScW - 1)] = sv[i];
  };

  // Prologue: stage unit 0, issue the first D loads, request unit 1's staging.
  sw_astage_t av;
  sw_sstage_t sv;
  const Unit u0 = decode(unit_of(0));
  stage_load(u0, av, sv);
  __builtin_amdgcn_sched_barrier(0);
  uint4 buf[D];
  {
    const uint8_t* wb = unit_wbase(u0);
#pragma unroll
    for (int d = 0; d < D; ++d) buf[d] = load_step(wb, d);
  }
  stage_store(0, av, sv);
  stage_load(decode(unit_of(min(1, u_count - 1))), av, sv);
  barrier();

  float acc[H][TB];
#pragma unroll
  for (int h = 0; h < H; ++h)
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[h][t] = 0.f;
#if RAON_SWEEP_PROBE
  uint32_t fold = 0;
#endif

  // Partials: [slot position][row group][part][UR] fp32 (a position of
  // slot_list: the sums of a slot, whatever pass it is in).
  auto part_ptr = [&](int pos, int g, int p) {
    return partials + ((int64_t(pos) * NG + g) * P + p) * UR;
  };
  // Epilogue of a split row group (P > 1): rows in K order, part 0 + part 1
  // + ..., then the w13 / w2 epilogue.
  auto reduce_group = [&](int j, int g) {
    const int gnt = __builtin_amdgcn_readfirstlane(pl.ent_nt[j]);
    const int st = __builtin_amdgcn_readfirstlane(pl.ent_start[j]);
    const int r0 = g * UR;
    for (int q = tid; q < gnt * UR; q += kSwThreads) {
      const int t = q / UR, row = q - t * UR;
      float part[P];  // all P loads in flight, then summed in K order
#pragma unroll
      for (int p = 0; p < P; ++p) part[p] = sw_load_coherent(part_ptr(st + t, g, p) + row);
      float sum = part[0];
#pragma unroll
      for (int p = 1; p < P; ++p) sum = sum + part[p];
      uint16_t* o = out + int64_t(pl.slot_list[st + t]) * ldo;
      if constexpr (SITU) {
        // Gate on even rows, up on odd: lanes q and q ^ 1 (UR even).
        const float gs = sw_round_bf16(sum);
        const float us = sw_round_bf16(__shfl_xor(sum, 1, kWave));
        if (!(row & 1)) {
          const float sig = 1.f / (1.f + expf(-gs));
          const float y =
              ((gate_cap * tanhf(gs / gate_cap)) * sig) * (up_cap * tanhf(us / up_cap));
          o[(r0 + row) / 2] = sw_bf16_bits(y);
        }
      } else {
        o[r0 + row] = sw_bf16_bits(sum);
      }
    }
  };
  // Outer loop: units; inner: rounds of D loads per wave. Staging is loaded
  // one unit ahead and carried across the inner loop only (a value loaded
  // under a condition inside the round loop makes the compiler copy it
  // behind vmcnt(0)).
  constexpr int RPU = S / D;  // rounds per unit
  for (int ui = 0; ui < u_count; ++ui) {
    const Unit cur = decode(unit_of(ui));
    const int nt = __builtin_amdgcn_readfirstlane(pl.ent_nt[cur.j]);
    const int st = __builtin_amdgcn_readfirstlane(pl.ent_start[cur.j]);
    const uint8_t* cwb = unit_wbase(cur);
    // The last unit refills from itself again (in bounds, never used).
    const uint8_t* nwb = unit_wbase(decode(unit_of(min(ui + 1, u_count - 1))));
    const uint8_t* sbuf = lds + (ui & 1) * Sh::kBufBytes;
    const uint4* s_act = reinterpret_cast<const uint4*>(sbuf);
    const uint8_t* s_sc = sbuf + kActU4 * 16;
    auto round = [&](int rr) {
    const bool last_round = rr + 1 == RPU;
    const uint8_t* rwb = last_round ? nwb : cwb;
    const int rq0 = last_round ? 0 : (rr + 1) * D;
    const int rq_in_unit = rr;
#pragma unroll
    for (int d = 0; d < D; ++d) {
      __builtin_amdgcn_sched_barrier(0);
      const int q = rq_in_unit * D + d;  // load of the unit
      const int c = q / H, h = q % H;
      // The refill goes into buf[d]'s registers once they are consumed (a
      // load into fresh registers makes the compiler rotate the window at
      // the loop latch behind a vmcnt(0)).
#if RAON_SWEEP_PROBE
      fold ^= buf[d].x ^ buf[d].y ^ buf[d].z ^ buf[d].w;
      buf[d] = load_step(rwb, rq0 + d);
      (void)c, (void)h, (void)s_act, (void)s_sc;
#else
      uint32_t wd[8];
      sw_e4m3x4(buf[d].x, wd[0], wd[1]);
      sw_e4m3x4(buf[d].y, wd[2], wd[3]);
      sw_e4m3x4(buf[d].z, wd[4], wd[5]);
      sw_e4m3x4(buf[d].w, wd[6], wd[7]);
      buf[d] = load_step(rwb, rq0 + d);
      int z = 0;
      asm volatile("" : "+s"(z));
      const uint32_t sbyte = s_sc[z + (wave * RPW + 8 * h + rq) * SP + 2 * c + (sl >> 1)];
      const float scl = sbyte == 255u
                            ? __builtin_nanf("")
                            : (sbyte >= 247u ? (__uint_as_float(sbyte << 23) * 256.f)
                                             : __uint_as_float((sbyte + 8u) << 23));
      const uint4* ap = s_act + z + c * (kSwCols / 8) + 2 * sl;
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        if (TB == 1 || t < nt) {  // uniform
          const uint4 x0 = ap[t * (C * 8)];
          const uint4 x1 = ap[t * (C * 8) + 1];
          float dd = 0.f;
          dd = sw_dot2(wd[0], x0.x, dd);
          dd = sw_dot2(wd[1], x0.y, dd);
          dd = sw_dot2(wd[2], x0.z, dd);
          dd = sw_dot2(wd[3], x0.w, dd);
          dd = sw_dot2(wd[4], x1.x, dd);
          dd = sw_dot2(wd[5], x1.y, dd);
          dd = sw_dot2(wd[6], x1.z, dd);
          dd = sw_dot2(wd[7], x1.w, dd);
          float& a = acc[h][t];
          a = __builtin_fmaf(dd, scl, a);
          asm volatile("" : "+v"(a));
        }
      }
#endif
    }
    };
    // Short units unrolled whole (a 2-4 trip loop rotates the window
    // registers at its latch behind a vmcnt(0)); long ones as a loop.
    if constexpr (RPU <= 4) {
#pragma unroll
      for (int rr = 0; rr < RPU; ++rr) round(rr);
    } else {
#pragma unroll 1
      for (int rr = 0; rr < RPU; ++rr) round(rr);
    }

    // ---- end of unit ui: flush, then switch the staging buffers.
    const int r0 = cur.g * UR;
#if RAON_SWEEP_PROBE
    if (lane == 0) {
      const int slot = pl.slot_list[st];
      out[int64_t(slot) * ldo + ((SITU ? r0 / 2 : r0) + wave) % (SITU ? n / 2 : n)] =
          static_cast<uint16_t>(fold);
    }
#else
    if constexpr (P == 1) {
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        if (TB == 1 || t < nt) {  // uniform
          uint16_t* o = out + int64_t(pl.slot_list[st + t]) * ldo;
#pragma unroll
          for (int h = 0; h < H; ++h) {
            float v = acc[h][t];
            v += xor_shuffle_f32(v, 1);
            v += xor_shuffle_f32(v, 2);
            const int row = r0 + wave * RPW + 8 * h + rq;  // in the expert
            if constexpr (SITU) {
              const float g = sw_round_bf16(v);
              const float u = sw_round_bf16(xor_shuffle_f32(v, 4));
              if ((lane & 7) == 0) {
                const float sig = 1.f / (1.f + expf(-g));
                const float y = ((gate_cap * tanhf(g / gate_cap)) * sig) *
                                (up_cap * tanhf(u / up_cap));
                o[row / 2] = sw_bf16_bits(y);
              }
            } else {
              if (sl == 0) o[row] = sw_bf16_bits(v);
            }
          }
        }
      }
    } else {
      // Partials of the unit's slots; each wave then bumps the group's
      // counter (counters[1 + entry * NG + row group]) without a return
      // value, so nothing here waits on a load: the window stays full.
      // Groups are reduced after the last unit (below).
      const int grp = cur.j * NG + cur.g;
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        if (TB == 1 || t < nt) {  // uniform
          float* pp = part_ptr(st + t, cur.g, cur.p);
#pragma unroll
          for (int h = 0; h < H; ++h) {
            float v = acc[h][t];
            v += xor_shuffle_f32(v, 1);
            v += xor_shuffle_f32(v, 2);
            if (sl == 0) pp[wave * RPW + 8 * h + rq] = v;
          }
        }
      }
      // The wave's partial stores performed at L2 before its bump (stores
      // only: vmcnt keeps counting the weight loads).
      asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
      if (lane == 0)
        __hip_atomic_fetch_add(counters + 1 + grp, 1, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
    }
#pragma unroll
    for (int h = 0; h < H; ++h)
#pragma unroll
      for (int t = 0; t < TB; ++t) acc[h][t] = 0.f;
#endif
    // Unconditional (the last unit again at the end): a conditional load
    // makes a phi the compiler resolves with copies behind vmcnt(0).
    stage_store((ui + 1) & 1, av, sv);
    stage_load(decode(unit_of(min(ui + 2, u_count - 1))), av, sv);
    barrier();
  }  // units
#if !RAON_SWEEP_PROBE
  if constexpr (P > 1) {
    // Split groups. A block reduces each group of its units whose counter
    // reads complete (P parts x 8 waves), at the group's unit with the
    // lowest part it holds (the unit of part p - 1 is nsub units earlier).
    // The block that bumped a group last reads it after its own bump, so
    // every group is reduced at least once; two blocks may both reduce one
    // group and write the same bits.
    __shared__ int s_done[kSwThreads];
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
    for (int i0 = 0; i0 < u_count; i0 += kSwThreads) {  // uniform
      barrier();
      if (i0 + tid < u_count) {
        const int u = unit_of(i0 + tid);
        const Unit x = decode_any(u);
        const bool first = x.p == 0 || !holds(u - x.nsub);
        s_done[tid] = first && __hip_atomic_load(counters + 1 + x.j * NG + x.g,
                                                 __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_AGENT) == P * kSwWaves;
      }
      barrier();
      const int n_i = min(kSwThreads, u_count - i0);
      for (int i = 0; i < n_i; ++i) {  // uniform
        if (s_done[i]) {
          const Unit x = decode(unit_of(i0 + i));
          reduce_group(x.j, x.g);
        }
      }
    }
    arrive();
  }
#endif
}

struct SwArgs {
  uint16_t* out;
  int64_t ldo;
  float* partials;
  int32_t* counters;
  const uint16_t* act;
  int64_t lda;
  const uint8_t* w;
  int64_t w_es;
  const uint8_t* s;
  int64_t s_es;
  const int32_t* ids;
  int slots, a_top_k, num_experts, n;
  float gate_cap, up_cap;
  int blocks;
};

template <int KT, int UR, int C, bool SITU, int TB>
void sw_launch(const SwArgs& a, hipStream_t stream) {
  using Sh = SwShape<KT, UR, C, SITU, TB>;
  if constexpr (!Sh::kFits) {
    TORCH_CHECK(false, "raon_moe_sweep: tb ", TB, " with kchunk ", C,
                " does not fit in LDS (take a smaller kchunk or tb)");
  } else {
    const int tmp = sw_plan_tmp_bytes(a.num_experts, a.slots);
    const int lds = kSwPlanBytes + (2 * Sh::kBufBytes > tmp ? 2 * Sh::kBufBytes : tmp);
    // Past 48 KiB: ROCm launches up to the 64 KiB of LDS a gfx11 workgroup
    // has without an opt-in; hipFuncSetAttribute(MaxDynamicSharedMemorySize)
    // returns hipErrorInvalidValue there and leaves it as the last error,
    // which the next launch check reports.
    hipLaunchKernelGGL((raon_moe_sweep_kernel<KT, UR, C, SITU, TB>), dim3(a.blocks),
                     dim3(kSwThreads), lds, stream, a.out, a.ldo, a.partials, a.counters,
                     a.act, a.lda, a.w, a.w_es, a.s, a.s_es, a.ids, a.slots, a.a_top_k,
                     a.num_experts, a.n, a.gate_cap, a.up_cap);
  }
}

template <int KT, int UR, int C, bool SITU>
void sw_launch_tb(const SwArgs& a, int tb, hipStream_t stream) {
  switch (tb) {
    case 1: return sw_launch<KT, UR, C, SITU, 1>(a, stream);
    case 2: return sw_launch<KT, UR, C, SITU, 2>(a, stream);
    case 4: return sw_launch<KT, UR, C, SITU, 4>(a, stream);
    case 8: return sw_launch<KT, UR, C, SITU, 8>(a, stream);
    default:
      if constexpr (SITU) {
        return sw_launch<KT, UR, C, SITU, 16>(a, stream);
      } else {
        TORCH_CHECK(false, "raon_moe_sweep: w2 takes tb <= 8");
      }
  }
}

bool sw_aligned16(const torch::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

}  // namespace

// Partial floats a call of raon_moe_sweep needs (0 when the K chunk is the
// whole K): [slots][N / rows][parts][rows] fp32, whatever tb; counters take
// 1 + slots * N / rows int32 (zeroed once; every call leaves them zero).
// Same formula as the raon_moe_sweep_partials op (csrc/dispatch/raon_moe.cpp).
static int64_t sw_partials(int64_t slots, int64_t n, int64_t k, int64_t kchunk,
                                int64_t tb, bool situ) {
  const int64_t kt = k / kSwCols, rows = situ ? RAON_SWEEP_ROWS13 : RAON_SWEEP_ROWS2;
  if (kchunk <= 0 || kchunk >= kt) return 0;
  (void)tb;
  return slots * (n / rows) * (kt / kchunk) * rows;
}

// out[slot] = act[slot / a_top_k] @ w[ids[slot]]^T for every routed slot
// (<= 512) on ktile MXFP8 weights (5-D view [E, N / 128, K / 64, 128, 64],
// e8m0 scales [E, N, K / 32]); gate_cap > 0: w13 (K 2,560, interleaved gate /
// up rows), out [slots, N / 2] = SiTU-GLU of the bf16-rounded pairs; else w2
// (K 1,088), out [slots, N]. tb: slots naming one expert per pass (1, 2, 4,
// 8; w13 also 16 with kchunk <= 10). E <= 256. blocks: the grid (a multiple of the CU count, all resident). kchunk: K
// tiles per unit (w13: 40, 20, 10, 8, 4 or 2; w2: 17); below K / 64 the sums
// go through `partials` and `counters` (sizes: raon_moe_sweep_partials).
void raon_moe_sweep(torch::Tensor& out, torch::Tensor& partials, torch::Tensor& counters,
                    const torch::Tensor& act, const torch::Tensor& w,
                    const torch::Tensor& w_scale, const torch::Tensor& ids, int64_t a_top_k,
                    double gate_cap, double up_cap, int64_t tb, int64_t blocks,
                    int64_t kchunk) {
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous(), "ids: contiguous int32");
  const int64_t slots = ids.numel();
  TORCH_CHECK(slots <= kSwMaxSlots, "raon_moe_sweep takes at most ", kSwMaxSlots,
              " routed slots");
  if (slots == 0) return;
  TORCH_CHECK(w.scalar_type() == at::kFloat8_e4m3fn && w.dim() == 5 && w.is_contiguous() &&
                  w.size(3) == kSwRows && w.size(4) == kSwCols && sw_aligned16(w),
              "w: the ktile view [E, N / 128, K / 64, 128, 64] float8_e4m3fn, contiguous, "
              "16-byte aligned");
  const int64_t e = w.size(0), n = w.size(1) * kSwRows, k = w.size(2) * kSwCols;
  TORCH_CHECK(w_scale.scalar_type() == at::kByte && w_scale.dim() == 3 &&
                  w_scale.is_contiguous() && w_scale.size(0) == e && w_scale.size(1) == n &&
                  w_scale.size(2) * 32 == k && sw_aligned16(w_scale),
              "w_scale: contiguous uint8 (e8m0) [E, N, K / 32], 16-byte aligned");
  const bool situ = gate_cap > 0.0;
  const int rows = situ ? RAON_SWEEP_ROWS13 : RAON_SWEEP_ROWS2;
  if (situ) {
    TORCH_CHECK(up_cap > 0.0 && k == 2560 && n % rows == 0, "w13: K 2,560, N % ", rows,
                " == 0, positive caps");
    TORCH_CHECK(kchunk == 40 || kchunk == 20 || kchunk == 10 || kchunk == 8 || kchunk == 4 ||
                    kchunk == 2,
                "w13 kchunk: 40, 20, 10, 8, 4 or 2");
  } else {
    TORCH_CHECK(k == 1088 && n % rows == 0, "w2: K 1,088, N % ", rows, " == 0");
    TORCH_CHECK(kchunk == 17, "w2 kchunk: 17");
  }
  TORCH_CHECK(act.scalar_type() == at::kBFloat16 && act.dim() == 2 && act.stride(1) == 1 &&
                  act.size(1) == k && act.stride(0) % 8 == 0 && sw_aligned16(act),
              "act: bf16 [rows, K] with 16-byte aligned rows");
  TORCH_CHECK(a_top_k >= 1 && (slots - 1) / a_top_k < act.size(0),
              "act has fewer rows than slots / a_top_k");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.stride(1) == 1 &&
                  out.size(0) >= slots && out.size(1) == (situ ? n / 2 : n),
              "out: bf16 [>= slots, situ ? N / 2 : N] with unit column stride");
  TORCH_CHECK(tb == 1 || tb == 2 || tb == 4 || tb == 8 || (situ && tb == 16),
              "tb must be 1, 2, 4 or 8 (w13: or 16)");
  TORCH_CHECK(e <= kSwMaxExperts, "raon_moe_sweep takes at most ", kSwMaxExperts, " experts");
  TORCH_CHECK(blocks >= 1 && blocks <= 4096, "blocks: 1..4096");
  const int64_t need = sw_partials(slots, n, k, kchunk, tb, situ);
  if (need > 0) {
    TORCH_CHECK(partials.scalar_type() == at::kFloat && partials.is_contiguous() &&
                    partials.numel() >= need,
                "partials: contiguous fp32 with >= ", need, " elements");
    TORCH_CHECK(counters.scalar_type() == at::kInt && counters.is_contiguous() &&
                    counters.numel() >= 1 + slots * (n / rows),
                "counters: contiguous int32 with >= ", 1 + slots * (n / rows),
                " elements, zeroed");
  }
  const c10::cuda::OptionalCUDAGuard guard(device_of(w));
  const SwArgs a{reinterpret_cast<uint16_t*>(out.data_ptr()),
                 out.stride(0),
                 need > 0 ? partials.data_ptr<float>() : nullptr,
                 need > 0 ? counters.data_ptr<int32_t>() : nullptr,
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
                 int(n),
                 float(gate_cap),
                 float(up_cap),
                 int(blocks)};
  auto stream = at::hip::getCurrentHIPStream();
  constexpr int R13 = RAON_SWEEP_ROWS13, R2 = RAON_SWEEP_ROWS2;
  const int t = int(tb);
  if (situ) {
    switch (kchunk) {
      case 40: return sw_launch_tb<40, R13, 40, true>(a, t, stream);
      case 20: return sw_launch_tb<40, R13, 20, true>(a, t, stream);
      case 10: return sw_launch_tb<40, R13, 10, true>(a, t, stream);
      case 8: return sw_launch_tb<40, R13, 8, true>(a, t, stream);
      case 4: return sw_launch_tb<40, R13, 4, true>(a, t, stream);
      default: return sw_launch_tb<40, R13, 2, true>(a, t, stream);
    }
  }
  return sw_launch_tb<17, R2, 17, false>(a, t, stream);
}

}  // namespace strix
