// SPDX-License-Identifier: GPL-3.0-only
// Raon-1-mini routed experts of a compressed-tensors W4A16-g32 checkpoint at
// decode and verify sizes (1-64 tokens, top-6 of 128): int4 weights packed
// 8-per-int32 along K (`weight_packed` int32 [E, N, K/8], byte-identical to
// uint8 [E, N, K/2] little-endian: byte b of a row holds k 2b (low nibble)
// and 2b+1 (high nibble), stored value = q + 8) with bf16 group scales
// (`weight_scale` [E, N, K/32]), bf16 activations, fp32 sums. Two launches
// per MoE layer, w13 (gate / up rows interleaved, the SiTU-GLU in the
// epilogue) and w2, between the plugin's HIP route and combine
// (strix_vllm/models/raon1), replacing the fork's Triton W4A16 grouped GEMM.
//
// Arithmetic: every product is exact. Each stored weight nibble q + 8 becomes
// the exact signed bf16 integer (q - 8) in [-8, +7] and meets the bf16
// activation in v_dot2_f32_bf16; a lane's 32-k slice (one scale group) is
// summed from 0 and scaled once by the group's bf16 scale into the lane's
// fp32 accumulator, the wave summing lanes in a fixed butterfly. The
// summation order depends on the lane mapping only, so a token's outputs do
// not depend on the batch, the routing of other tokens or the token width.
// w13: gate / up pair sums rounded to bf16, then
// gate_cap * tanh(g / gate_cap) * sigmoid(g) * up_cap * tanh(u / up_cap) in
// fp32 (caps as passed), rounded once; w2: the sum rounded to bf16 (routing
// weights apply in the combine, as in the fork).
//
// The layout, routing and period machinery are raon_moe_mxfp8_decode.hip's
// row-major path with KU = K/16 replaced by Q = K/32 (one uint4 load now
// covers 32 k, one whole scale group): a wave owns ROWS consecutive weight
// rows of one expert and reads them as one contiguous byte range, load j
// being bytes 512 j + 16 lane; the pattern repeats every PJ = Q / gcd(Q, 32)
// loads (RPP = 32 / gcd rows), periods alternate between two register
// buffers and each load is refilled after next as soon as it is consumed.
// Activations ([t][2*KUA] uint4, KUA = K/16, parity-swizzled) and the
// block's bf16 scales are staged in LDS; their loads are issued before the
// weights'. Routing (moe_decode's scheme): block (x, y) belongs to routed
// slot y of T * top_k; a slot whose rank among the slots naming its expert
// is a multiple of TB runs for itself and the next TB - 1 slots naming that
// expert; the others exit before reading any weight. A slot whose id is
// outside [0, E) (-1: CUDA-graph / padding tokens) gets a zero row. The grid
// is (N / rows per block, T * top_k), from shapes only (graph-capturable).
//
// Register/LDS limits: w13 TB in {1, 2, 4, 8}, w2 TB in {1, 2, 4, 8}; the ktile
// layout and persistent sweep variant are follow-ups.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>
#include <utility>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kRwWaves = 8;
constexpr int kRwThreads = kRwWaves * kWave;
constexpr int kRwMaxSlots = 512;  // 64 tokens x top-8
constexpr int kRwLdsMax = 64 * 1024;

constexpr int rw_gcd(int a, int b) { return b == 0 ? a : rw_gcd(b, a % b); }

typedef __bf16 rw_bf16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float rw_dot2(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(rw_bf16x2, a),
                                         __builtin_bit_cast(rw_bf16x2, b), c, false);
}

__device__ __forceinline__ float rw_round_bf16(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}

__device__ __forceinline__ uint16_t rw_bf16_bits(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}

// One 32-k scale group: four packed int32 words (little-endian: byte b holds
// k = 2b low nibble, k = 2b+1 high nibble; stored value = q + 8) -> 16 bf16
// pairs of exact signed integers (q - 8) in [-8, +7].
__device__ __forceinline__ void rw_unpack32(const uint4 q, uint32_t (&o)[16]) {
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    // q ^ 8 is (q - 8) as a 4-bit two's-complement nibble; every integer in
    // [-8, +7] is exact in bf16 (high 16 bits of fp32).
    const uint32_t x = w[j] ^ 0x88888888u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lo = static_cast<int>(x << (28 - 8 * i)) >> 28;
      const int hi = static_cast<int>(x << (24 - 8 * i)) >> 28;
      o[4 * j + i] = __builtin_amdgcn_perm(__float_as_uint(static_cast<float>(hi)),
                                           __float_as_uint(static_cast<float>(lo)),
                                           0x07060302u);
    }
  }
}

template <int W, int N>
__device__ __forceinline__ void rw_reduce_stage(float (&a)[N]) {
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
__device__ __forceinline__ float rw_row_sums(float (&v)[ROWS]) {
  if constexpr (ROWS >= 16) rw_reduce_stage<8>(v);
  if constexpr (ROWS >= 8) rw_reduce_stage<4>(v);
  rw_reduce_stage<2>(v);
  rw_reduce_stage<1>(v);
  float s = v[0];
#pragma unroll
  for (int x = ROWS; x < kWave; x <<= 1) s += xor_shuffle_f32(s, x);
  return s;
}

// Q = K / 32 (uint4 loads per weight row; one load = one 32-k scale group).
// KUA = K / 16 (uint4 per activation row half), the activation staging is
// format-independent.
template <int Q, int ROWS, bool SITU, int TB>
constexpr int rw_lds_bytes() {
  constexpr int KUA = 2 * Q;
  return TB * 2 * KUA * 16 + kRwWaves * ROWS * (2 * Q);
}

// Weight loads with the nontemporal (streaming) hint, as the MXFP8 kernel.
#ifndef RAON_MOE_W4_NT
#define RAON_MOE_W4_NT 1
#endif

__device__ __forceinline__ uint4 rw_load_w(const uint4* p) {
#if RAON_MOE_W4_NT
  typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return make_uint4(v[0], v[1], v[2], v[3]);
#else
  return *p;
#endif
}

template <int Q, int ROWS, bool SITU, int TB>
__global__ __launch_bounds__(kRwThreads) void raon_moe_w4_kernel(
    uint16_t* __restrict__ out, int64_t ldo, const uint16_t* act, int64_t lda,
    const uint8_t* __restrict__ w, int64_t w_es, const uint8_t* __restrict__ w_scale,
    int64_t s_es, const int32_t* __restrict__ ids, int slots, int a_top_k,
    int num_experts, float gate_cap, float up_cap) {
  constexpr int KUA = 2 * Q;          // act uint4 per token half
  constexpr int K = 32 * Q;           // k per weight row
  constexpr int kG = rw_gcd(Q, 32);
  constexpr int PJ = Q / kG;          // loads per period
  constexpr int RPP = 32 / kG;       // rows per period
  constexpr int NP = ROWS / RPP;
  static_assert(ROWS % RPP == 0 && (NP == 1 || NP % 2 == 0), "period layout");
  static_assert(ROWS == 16, "rows per wave");
  constexpr int kBlkRows = kRwWaves * ROWS;
  constexpr int kBlkCols = SITU ? kBlkRows / 2 : kBlkRows;
  constexpr int kActU4 = TB * 2 * KUA;
  constexpr int kAL = (kActU4 + kRwThreads - 1) / kRwThreads;
  // Scale staging: Q bf16 per row = 2 * Q bytes; the block's scale region is
  // kBlkRows * 2Q bytes, a multiple of 16 (kBlkRows * Q / 8 whole uint4 loads).
  static_assert((kBlkRows * 2 * Q) % 16 == 0, "scale region: whole uint4");
  constexpr int kScU4 = (kBlkRows * 2 * Q) / 16;
  constexpr int kSL = (kScU4 + kRwThreads - 1) / kRwThreads;

  extern __shared__ __attribute__((aligned(16))) uint4 rw_smem[];
  uint4* s_act = rw_smem;                                                  // [t][2][KUA]
  uint8_t* s_sc = reinterpret_cast<uint8_t*>(rw_smem + kActU4);             // [row][Q] bf16

  const int tid = threadIdx.x, lane = tid % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int slot0 = blockIdx.y;
  const int e = ids[slot0];
  const int r0 = blockIdx.x * kBlkRows;  // the block's first weight row
  const int c0 = SITU ? r0 / 2 : r0;     // and output column

  if (e < 0 || e >= num_experts) {
    for (int c = tid; c < kBlkCols; c += kRwThreads) out[int64_t(slot0) * ldo + c0 + c] = 0;
    return;
  }

  // Routing (every wave the same, so no barrier): lane t < nrows holds the
  // t-th slot naming e from slot0 on. All ids are requested at once.
  int my_slot = slot0, nrows = 1;
  if constexpr (TB > 1) {
    constexpr int kIdRegs = kRwMaxSlots / kWave;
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
  typedef uint32_t rw_astage_t __attribute__((ext_vector_type(4 * kAL)));
  rw_astage_t av;
#pragma unroll
  for (int u = 0; u < kAL; ++u) {
    const int q = min(tid + u * kRwThreads, kActU4 - 1);
    const int t = q / (2 * KUA), g = q - t * (2 * KUA);
    int row = arow_t[0];
#pragma unroll
    for (int tt = 1; tt < TB; ++tt) row = t == tt ? arow_t[tt] : row;
    const uint4 x = reinterpret_cast<const uint4*>(act + int64_t(row) * lda)[g];
    av[4 * u] = x.x, av[4 * u + 1] = x.y, av[4 * u + 2] = x.z, av[4 * u + 3] = x.w;
  }
  // Scale staging: Q bf16 per row = Q / 2 uint4, rows contiguous.
  const uint4* sg =
      reinterpret_cast<const uint4*>(w_scale + int64_t(e) * s_es + int64_t(r0) * (2 * Q));
  typedef uint32_t rw_sstage_t __attribute__((ext_vector_type(4 * kSL)));
  rw_sstage_t sv;
#pragma unroll
  for (int u = 0; u < kSL; ++u) {
    const uint4 x = sg[min(tid + u * kRwThreads, kScU4 - 1)];
    sv[4 * u] = x.x, sv[4 * u + 1] = x.y, sv[4 * u + 2] = x.z, sv[4 * u + 3] = x.w;
  }
  const uint8_t* wbase = w + int64_t(e) * w_es + int64_t(r0 + wave * ROWS) * (16 * Q);
  auto wptr = [&](int p) {  // the wave's period p, as uint4 (uniform)
    return reinterpret_cast<const uint4*>(wbase + int64_t(p) * (RPP * 16 * Q));
  };
  auto issue = [&](uint4 (&buf)[PJ], int p) {
    const uint4* q = wptr(p) + lane;
#pragma unroll
    for (int j = 0; j < PJ; ++j) buf[j] = rw_load_w(q + j * kWave);
  };
  __builtin_amdgcn_sched_barrier(0);
  uint4 A[PJ], B[PJ];
  issue(A, 0);
  if constexpr (NP > 1) issue(B, 1);

  // Stage: activation piece g = 2 s + i of token t -> s_act[t][i][s].
#pragma unroll
  for (int u = 0; u < kAL; ++u) {
    const int q = tid + u * kRwThreads;
    if (q < kActU4) {
      const int t = q / (2 * KUA), g = q - t * (2 * KUA);
      s_act[t * 2 * KUA + (g & 1) * KUA + (g >> 1)] =
          make_uint4(av[4 * u], av[4 * u + 1], av[4 * u + 2], av[4 * u + 3]);
    }
  }
#pragma unroll
  for (int u = 0; u < kSL; ++u) {
    const int d = tid + u * kRwThreads;
    if (d < kScU4)
      reinterpret_cast<uint4*>(s_sc)[d] =
          make_uint4(sv[4 * u], sv[4 * u + 1], sv[4 * u + 2], sv[4 * u + 3]);
  }
  barrier();

  // Per-lane group and scale offsets of each step of a period (the same
  // every period): load q = 32 J + lane covers row q / Q, 32-k group q % Q.
  // The group's four act uint4 sit at s_act[t][2 g] , [2 g + 1] of half 0
  // and half 1 (parity swizzle), i.e. uint4 offsets 2 g, 2 g + 1, KUA + 2 g,
  // KUA + 2 g + 1 in k order (half 0 low k, half 1 high k of each 16-k
  // slice). Scale byte offset: (row * Q + group) * 2.
  int aoff[PJ], soff[PJ];
#pragma unroll
  for (int j = 0; j < PJ; ++j) {
    const int q = 32 * j + lane;
    aoff[j] = 2 * (q % Q);
    soff[j] = ((wave * ROWS + q / Q) * Q + (q % Q)) * 2;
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

  // One load: step J of period p. The uint4 holds 32 nibbles = one 32-k
  // group of one row; each byte is a (k 2j, k 2j+1) int4 pair unpacked to
  // exact signed bf16 integers (q - 8), dotted with the bf16 activations,
  // and scaled once per 32-k group into acc. The scale read advances by the
  // period (p * RPP rows), as in the MXFP8 kernel.
  auto step = [&]<int J>(const uint4& wv, int p, const uint4* ap) {
    uint32_t wd[16];
    rw_unpack32(wv, wd);
    const uint16_t sb =
        *reinterpret_cast<const uint16_t*>(s_sc + p * (RPP * 2 * Q) + soff[J]);
    const float s = __uint_as_float((uint32_t)sb << 16);
    constexpr int r_lo = (32 * J) / Q, r_hi = (32 * J + 31) / Q;
    float sm[r_hi - r_lo + 1];
#pragma unroll
    for (int r = r_lo; r <= r_hi; ++r) {
      const int b0 = r * Q - 32 * J, b1 = (r + 1) * Q - 32 * J;  // lanes [b0, b1)
      sm[r - r_lo] = (b0 <= 0 && b1 >= 32) || (lane >= b0 && lane < b1) ? s : 0.f;
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      if (t < nrows) {  // uniform
        const uint4* ap_t = ap + aoff[J] + t * 2 * KUA;
        const uint4 a0 = ap_t[0], a1 = ap_t[KUA], a2 = ap_t[1], a3 = ap_t[KUA + 1];
        const uint32_t aw[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                                 a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) d = rw_dot2(wd[j], aw[j], d);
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
        REFILL ? (void)(buf[J] = rw_load_w(nq + J * kWave)) : (void)0),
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
      const float sum = rw_row_sums<ROWS>(v);  // row lane % ROWS
      uint16_t* o = out + int64_t(slot_t[t]) * ldo + c0;
      if constexpr (SITU) {
        const float g = rw_round_bf16(sum);
        const float u = rw_round_bf16(xor_shuffle_f32(sum, 1));
        if (lane < ROWS && !(lane & 1)) {
          const float sig = 1.f / (1.f + expf(-g));
          const float y = ((gate_cap * tanhf(g / gate_cap)) * sig) * (up_cap * tanhf(u / up_cap));
          o[(wave * ROWS + lane) / 2] = rw_bf16_bits(y);
        }
      } else {
        if (lane < ROWS) o[wave * ROWS + lane] = rw_bf16_bits(sum);
      }
    }
  }
}

struct RwArgs {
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

template <int Q, int ROWS, bool SITU, int TB>
void rw_launch(const RwArgs& a, hipStream_t stream) {
  constexpr int kBlkRows = kRwWaves * ROWS;
  constexpr int lds = rw_lds_bytes<Q, ROWS, SITU, TB>();
  static_assert(lds <= kRwLdsMax, "LDS");
  // grid.x covers the weight rows: a block reads kBlkRows rows and writes
  // kBlkRows (w2) or kBlkRows / 2 (w13 SiTU pairs) output columns, so
  // N / kBlkRows blocks cover the row range in both cases.
  const dim3 grid(a.n / kBlkRows, a.slots);
  hipLaunchKernelGGL((raon_moe_w4_kernel<Q, ROWS, SITU, TB>), grid, dim3(kRwThreads), lds,
                     stream, a.out, a.ldo, a.act, a.lda, a.w, a.w_es, a.s, a.s_es, a.ids,
                     a.slots, a.a_top_k, a.num_experts, a.gate_cap, a.up_cap);
}

bool rw_aligned16(const torch::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

}  // namespace

// `strix::raon_moe_w4_decode`: the W4A16-g32 routed experts of a
// compressed-tensors Raon-1-mini checkpoint at decode / verify sizes. out
// [slots, N / 2] (w13, gate_cap > 0: SiTU-GLU of the interleaved pairs, K
// 2,560) or [slots, N] (w2, K 1,088); act bf16 [rows, K]; w the checkpoint's
// packed int32 [E, N, K / 8] (read as bytes: uint8 [E, N, K / 2]); w_scale
// bf16 [E, N, K / 32]; ids int32 [slots] from the HIP route (-1: zero row).
// tb: tokens read per expert pass (w13: 1, 2, 4, 8; w2: 1, 2, 4, 8).
void raon_moe_w4_decode(torch::Tensor& out, const torch::Tensor& act,
                        const torch::Tensor& w, const torch::Tensor& w_scale,
                        const torch::Tensor& ids, int64_t a_top_k, double gate_cap,
                        double up_cap, int64_t tb) {
  TORCH_CHECK(out.is_cuda() && act.is_cuda() && w.is_cuda() && w_scale.is_cuda() &&
                  ids.is_cuda(),
              "raon_moe_w4_decode takes CUDA tensors");
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous(), "ids: contiguous int32");
  const int64_t slots = ids.numel();
  TORCH_CHECK(slots <= kRwMaxSlots, "raon_moe_w4_decode takes at most ", kRwMaxSlots,
              " routed slots");
  if (slots == 0) return;
  TORCH_CHECK(w.scalar_type() == at::kInt && w.dim() == 3 && w.is_contiguous() &&
                  rw_aligned16(w),
              "w: contiguous int32 [E, N, K / 8] (packed int4), 16-byte aligned");
  const int64_t e = w.size(0);
  const int64_t n = w.size(1);
  const int64_t k = w.size(2) * 8;
  TORCH_CHECK(w_scale.scalar_type() == at::kBFloat16 && w_scale.dim() == 3 &&
                  w_scale.is_contiguous() && w_scale.size(0) == e &&
                  w_scale.size(1) == n && w_scale.size(2) * 32 == k && rw_aligned16(w_scale),
              "w_scale: contiguous bf16 [E, N, K / 32], 16-byte aligned");
  const bool situ = gate_cap > 0.0;
  if (situ) {
    TORCH_CHECK(up_cap > 0.0 && k == 2560 && n % (kRwWaves * 16) == 0,
                "w13: K 2,560, N % 128 == 0, positive caps");
    TORCH_CHECK(tb == 1 || tb == 2 || tb == 4 || tb == 8, "w13 tb must be 1, 2, 4 or 8");
  } else {
    TORCH_CHECK(k == 1088 && n % (kRwWaves * 16) == 0, "w2: K 1,088, N % 128 == 0");
    TORCH_CHECK(tb == 1 || tb == 2 || tb == 4 || tb == 8, "w2 tb must be 1, 2, 4 or 8");
  }
  TORCH_CHECK(act.scalar_type() == at::kBFloat16 && act.dim() == 2 && act.stride(1) == 1 &&
                  act.size(1) == k && act.stride(0) % 8 == 0 && rw_aligned16(act),
              "act: bf16 [rows, K] with 16-byte aligned rows");
  TORCH_CHECK(a_top_k >= 1 && (slots - 1) / a_top_k < act.size(0),
              "act has fewer rows than slots / a_top_k");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.stride(1) == 1 &&
                  out.size(0) >= slots && out.size(1) == (situ ? n / 2 : n),
              "out: bf16 [>= slots, situ ? N / 2 : N] with unit column stride");
  // Weight rows are 16-byte aligned for every block (row bytes 16 * Q); the
  // scale region is staged per block from a 16-byte aligned base (the
  // block's kBlkRows * 2Q bytes are a multiple of 16 by construction),
  // individual scale rows need no alignment.
  TORCH_CHECK(w.stride(2) == 1 && w.stride(1) == w.size(2) && (w.stride(0) * 4) % 16 == 0 &&
                  w_scale.stride(2) == 1 && w_scale.stride(1) == w_scale.size(2) &&
                  (w_scale.stride(0) * 2) % 16 == 0,
              "w / w_scale: contiguous rows, 16-byte aligned strides");
  const c10::cuda::OptionalCUDAGuard guard(device_of(w));
  const RwArgs a{reinterpret_cast<uint16_t*>(out.data_ptr()),
                 out.stride(0),
                 reinterpret_cast<const uint16_t*>(act.data_ptr()),
                 act.stride(0),
                 reinterpret_cast<const uint8_t*>(w.data_ptr()),
                 w.stride(0) * 4,  // int32 elements -> bytes
                 reinterpret_cast<const uint8_t*>(w_scale.data_ptr()),
                 w_scale.stride(0) * 2,  // bf16 elements -> bytes
                 ids.data_ptr<int32_t>(),
                 int(slots),
                 int(a_top_k),
                 int(e),
                 float(gate_cap),
                 float(up_cap),
                 int(n)};
  auto stream = at::hip::getCurrentHIPStream();
  if (situ) {
    switch (tb) {
      case 1: return rw_launch<80, 16, true, 1>(a, stream);
      case 2: return rw_launch<80, 16, true, 2>(a, stream);
      case 4: return rw_launch<80, 16, true, 4>(a, stream);
      default: return rw_launch<80, 16, true, 8>(a, stream);
    }
  }
  switch (tb) {
    case 1: return rw_launch<34, 16, false, 1>(a, stream);
    case 2: return rw_launch<34, 16, false, 2>(a, stream);
    case 4: return rw_launch<34, 16, false, 4>(a, stream);
    default: return rw_launch<34, 16, false, 8>(a, stream);
  }
}

}  // namespace strix
