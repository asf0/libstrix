// SPDX-License-Identifier: GPL-3.0-only
// Raon-1-mini routed experts of a compressed-tensors W8A16 (`uint8b128`,
// group_size 32 / 64 / 128) checkpoint at decode and verify sizes (1-64
// tokens, top-6 of 128): uint8 weights packed 4-per-int32 LSB-first along K
// (`weight_packed` int32 [E, N, K/4], byte-identical to uint8 [E, N, K]:
// byte k of a row holds stored value = q + 128) with bf16 group scales
// (`weight_scale` [E, N, K/group_size]), bf16 activations, fp32 sums. Two
// launches per MoE layer, w13 (gate / up rows interleaved, SiTU-GLU in the
// epilogue, K = 2560) and w2 (K = 1088), between the plugin's HIP route and
// combine (strix_vllm/models/raon1), replacing the fork's Triton
// ct_w8a16_grouped_gemm on promoted W8 layers.
//
// Arithmetic: every product is exact. Each stored weight byte q + 128 becomes
// the exact signed bf16 integer (q - 128) in [-128, +127] (every integer in
// [-128, +127] is exact in bf16) and meets the bf16 activation in
// v_dot2_f32_bf16; a lane's 16-k slice is summed from 0 and scaled once by
// its group's bf16 scale into the lane's fp32 accumulator, and the wave sums
// lanes in a fixed butterfly. The summation order depends on the lane
// mapping only, so a token's outputs do not depend on the batch, the routing
// of other tokens or the token width.
// w13: gate / up pair sums rounded to bf16, then
// gate_cap * tanh(g / gate_cap) * sigmoid(g) * up_cap * tanh(u / up_cap) in
// fp32 (caps as passed), rounded once; w2: the sum rounded to bf16 (routing
// weights apply in the combine, as in the fork).
//
// Layout, routing and period machinery match raon_moe_mxfp8_decode.hip's
// row-major path (KU = K / 16 uint4 loads per row; w13: KU=160, ROWS=16,
// PJ=5, RPP=1, NP=16; w2: KU=68, ROWS=8, PJ=17, RPP=8, NP=1).
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>
#include <utility>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kRw8Waves = 8;
constexpr int kRw8Threads = kRw8Waves * kWave;
constexpr int kRw8MaxSlots = 512;  // 64 tokens x top-8
constexpr int kRw8LdsMax = 64 * 1024;

constexpr int rw8_gcd(int a, int b) { return b == 0 ? a : rw8_gcd(b, a % b); }

typedef __bf16 rw8_bf16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float rw8_dot2(uint32_t a, uint32_t b, float c) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(rw8_bf16x2, a),
                                         __builtin_bit_cast(rw8_bf16x2, b), c, false);
}

__device__ __forceinline__ float rw8_round_bf16(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xffff0000u);
}

__device__ __forceinline__ uint16_t rw8_bf16_bits(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}

// One 16-k slice: four packed int32 words (16 uint8 bytes, stored value =
// q + 128) -> 8 bf16 pairs of exact signed integers (q - 128) in [-128, +127].
__device__ __forceinline__ void rw8_unpack16(const uint4 q, uint32_t (&o)[8]) {
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    // q ^ 0x80 turns unsigned (q + 128) into 8-bit two's-complement q in
    // [-128, +127]; every integer in [-128, +127] is exact in bf16.
    const uint32_t x = w[j] ^ 0x80808080u;
    const int b0 = static_cast<int>(x << 24) >> 24;
    const int b1 = static_cast<int>(x << 16) >> 24;
    const int b2 = static_cast<int>(x << 8) >> 24;
    const int b3 = static_cast<int>(x) >> 24;
    o[2 * j] = __builtin_amdgcn_perm(__float_as_uint(static_cast<float>(b1)),
                                     __float_as_uint(static_cast<float>(b0)),
                                     0x07060302u);
    o[2 * j + 1] = __builtin_amdgcn_perm(__float_as_uint(static_cast<float>(b3)),
                                         __float_as_uint(static_cast<float>(b2)),
                                         0x07060302u);
  }
}

template <int W, int N>
__device__ __forceinline__ void rw8_reduce_stage(float (&a)[N]) {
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
__device__ __forceinline__ float rw8_row_sums(float (&v)[ROWS]) {
  if constexpr (ROWS >= 16) rw8_reduce_stage<8>(v);
  if constexpr (ROWS >= 8) rw8_reduce_stage<4>(v);
  rw8_reduce_stage<2>(v);
  rw8_reduce_stage<1>(v);
  float s = v[0];
#pragma unroll
  for (int x = ROWS; x < kWave; x <<= 1) s += xor_shuffle_f32(s, x);
  return s;
}

#ifndef RAON_MOE_W8_NT
#define RAON_MOE_W8_NT 1
#endif

__device__ __forceinline__ uint4 rw8_load_w(const uint4* p) {
#if RAON_MOE_W8_NT
  typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
  const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return make_uint4(v[0], v[1], v[2], v[3]);
#else
  return *p;
#endif
}

template <int KU, int ROWS, bool SITU, int TB>
__global__ __launch_bounds__(kRw8Threads) void raon_moe_w8_kernel(
    uint16_t* __restrict__ out, int64_t ldo, const uint16_t* act, int64_t lda,
    const uint8_t* __restrict__ w, int64_t w_es, const uint8_t* __restrict__ w_scale,
    int64_t s_es, const int32_t* __restrict__ ids, int slots, int a_top_k,
    int num_experts, int ks, int gshift, float gate_cap, float up_cap) {
  constexpr int K = KU * 16;
  constexpr int kG = rw8_gcd(KU, 32);
  constexpr int PJ = KU / kG;   // loads per period
  constexpr int RPP = 32 / kG;  // rows per period
  constexpr int NP = ROWS / RPP;
  static_assert(ROWS % RPP == 0 && (NP == 1 || NP % 2 == 0), "period layout");
  static_assert(ROWS == 8 || ROWS == 16, "rows per wave");
  constexpr int kBlkRows = kRw8Waves * ROWS;
  constexpr int kBlkCols = SITU ? kBlkRows / 2 : kBlkRows;
  constexpr int kActU4 = TB * 2 * KU;
  constexpr int kAL = (kActU4 + kRw8Threads - 1) / kRw8Threads;
  // Scale staging: group_size >= 32 -> ks <= KU / 2 bf16 per row.
  // kBlkRows is 64 or 128 (divisible by 8), so kBlkRows * 2 * ks is always a
  // multiple of 16 bytes (sc_u4 = kBlkRows * ks / 8 whole uint4 loads).
  static_assert(kBlkRows % 8 == 0, "scale region: whole uint4");
  constexpr int kMaxScU4 = kBlkRows * (KU / 2) / 8;
  constexpr int kMaxSL = (kMaxScU4 + kRw8Threads - 1) / kRw8Threads;

  extern __shared__ __attribute__((aligned(16))) uint4 rw8_smem[];
  uint4* s_act = rw8_smem;                                          // [t][2][KU]
  uint8_t* s_sc = reinterpret_cast<uint8_t*>(rw8_smem + kActU4);    // [row][ks] bf16

  const int tid = threadIdx.x, lane = tid % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int slot0 = blockIdx.y;
  const int e = ids[slot0];
  const int r0 = blockIdx.x * kBlkRows;  // the block's first weight row
  const int c0 = SITU ? r0 / 2 : r0;     // and output column

  if (e < 0 || e >= num_experts) {
    for (int c = tid; c < kBlkCols; c += kRw8Threads) out[int64_t(slot0) * ldo + c0 + c] = 0;
    return;
  }

  // Routing (every wave the same, so no barrier): lane t < nrows holds the
  // t-th slot naming e from slot0 on. All ids are requested at once.
  int my_slot = slot0, nrows = 1;
  if constexpr (TB > 1) {
    constexpr int kIdRegs = kRw8MaxSlots / kWave;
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
  typedef uint32_t rw8_astage_t __attribute__((ext_vector_type(4 * kAL)));
  rw8_astage_t av;
#pragma unroll
  for (int u = 0; u < kAL; ++u) {
    const int q = min(tid + u * kRw8Threads, kActU4 - 1);
    const int t = q / (2 * KU), g = q - t * (2 * KU);
    int row = arow_t[0];
#pragma unroll
    for (int tt = 1; tt < TB; ++tt) row = t == tt ? arow_t[tt] : row;
    const uint4 x = reinterpret_cast<const uint4*>(act + int64_t(row) * lda)[g];
    av[4 * u] = x.x, av[4 * u + 1] = x.y, av[4 * u + 2] = x.z, av[4 * u + 3] = x.w;
  }
  const int sc_u4 = (kBlkRows * ks) / 8;
  const uint4* sg =
      reinterpret_cast<const uint4*>(w_scale + int64_t(e) * s_es + int64_t(r0) * (2 * ks));
  typedef uint32_t rw8_sstage_t __attribute__((ext_vector_type(4 * kMaxSL)));
  rw8_sstage_t sv;
#pragma unroll
  for (int u = 0; u < kMaxSL; ++u) {
    const uint4 x = sg[min(tid + u * kRw8Threads, sc_u4 - 1)];
    sv[4 * u] = x.x, sv[4 * u + 1] = x.y, sv[4 * u + 2] = x.z, sv[4 * u + 3] = x.w;
  }
  const uint8_t* wbase = w + int64_t(e) * w_es + int64_t(r0 + wave * ROWS) * K;
  auto wptr = [&](int p) {  // the wave's period p, as uint4 (uniform)
    return reinterpret_cast<const uint4*>(wbase + int64_t(p) * (RPP * K));
  };
  auto issue = [&](uint4 (&buf)[PJ], int p) {
    const uint4* q = wptr(p) + lane;
#pragma unroll
    for (int j = 0; j < PJ; ++j) buf[j] = rw8_load_w(q + j * kWave);
  };
  __builtin_amdgcn_sched_barrier(0);
  uint4 A[PJ], B[PJ];
  issue(A, 0);
  if constexpr (NP > 1) issue(B, 1);

  // Stage: activation piece g = 2 s + i of token t -> s_act[t][i][s].
#pragma unroll
  for (int u = 0; u < kAL; ++u) {
    const int q = tid + u * kRw8Threads;
    if (q < kActU4) {
      const int t = q / (2 * KU), g = q - t * (2 * KU);
      s_act[t * 2 * KU + (g & 1) * KU + (g >> 1)] =
          make_uint4(av[4 * u], av[4 * u + 1], av[4 * u + 2], av[4 * u + 3]);
    }
  }
#pragma unroll
  for (int u = 0; u < kMaxSL; ++u) {
    const int d = tid + u * kRw8Threads;
    if (d < sc_u4)
      reinterpret_cast<uint4*>(s_sc)[d] =
          make_uint4(sv[4 * u], sv[4 * u + 1], sv[4 * u + 2], sv[4 * u + 3]);
  }
  barrier();

  // Per-lane slice and scale offsets of each step of a period (the same
  // every period): slice (32 J + lane) % KU of period row (32 J + lane) / KU.
  // One slice covers 16 columns, so its scale group is slice >> gshift
  // (gshift = 1 for g=32, 2 for g=64, 3 for g=128).
  int aoff[PJ], soff[PJ];
#pragma unroll
  for (int j = 0; j < PJ; ++j) {
    const int q = 32 * j + lane;
    aoff[j] = q % KU;
    soff[j] = ((wave * ROWS + q / KU) * ks + ((q % KU) >> gshift)) * 2;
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

  auto step = [&]<int J>(const uint4& wv, int p, const uint4* ap) {
    uint32_t wd[8];
    rw8_unpack16(wv, wd);
    const uint16_t sb =
        *reinterpret_cast<const uint16_t*>(s_sc + p * (RPP * 2 * ks) + soff[J]);
    const float s = __uint_as_float(uint32_t(sb) << 16);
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
        d = rw8_dot2(wd[0], x0.x, d);
        d = rw8_dot2(wd[1], x0.y, d);
        d = rw8_dot2(wd[2], x0.z, d);
        d = rw8_dot2(wd[3], x0.w, d);
        d = rw8_dot2(wd[4], x1.x, d);
        d = rw8_dot2(wd[5], x1.y, d);
        d = rw8_dot2(wd[6], x1.z, d);
        d = rw8_dot2(wd[7], x1.w, d);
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
    int z = 0;
    asm volatile("" : "+s"(z));
    const uint4* ap = s_act + z;
    const uint4* nq = wptr(REFILL ? p + 2 : p) + lane;
    [&]<int... J>(std::integer_sequence<int, J...>) {
      ((__builtin_amdgcn_sched_barrier(0), step.template operator()<J>(buf[J], p, ap),
        REFILL ? (void)(buf[J] = rw8_load_w(nq + J * kWave)) : (void)0),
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
      const float sum = rw8_row_sums<ROWS>(v);  // row lane % ROWS
      uint16_t* o = out + int64_t(slot_t[t]) * ldo + c0;
      if constexpr (SITU) {
        const float g = rw8_round_bf16(sum);
        const float u = rw8_round_bf16(xor_shuffle_f32(sum, 1));
        if (lane < ROWS && !(lane & 1)) {
          const float sig = 1.f / (1.f + expf(-g));
          const float y = ((gate_cap * tanhf(g / gate_cap)) * sig) * (up_cap * tanhf(u / up_cap));
          o[(wave * ROWS + lane) / 2] = rw8_bf16_bits(y);
        }
      } else {
        if (lane < ROWS) o[wave * ROWS + lane] = rw8_bf16_bits(sum);
      }
    }
  }
}

struct Rw8Args {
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
  int ks, gshift;
  float gate_cap, up_cap;
  int n;
};

template <int KU, int ROWS, bool SITU, int TB>
void rw8_launch(const Rw8Args& a, hipStream_t stream) {
  constexpr int kBlkRows = kRw8Waves * ROWS;
  const int lds = TB * 2 * KU * 16 + kBlkRows * (2 * a.ks);
  TORCH_CHECK(lds <= kRw8LdsMax, "raon_moe_w8_decode LDS overflow: ", lds);
  const dim3 grid(a.n / kBlkRows, a.slots);
  hipLaunchKernelGGL((raon_moe_w8_kernel<KU, ROWS, SITU, TB>), grid, dim3(kRw8Threads), lds,
                     stream, a.out, a.ldo, a.act, a.lda, a.w, a.w_es, a.s, a.s_es, a.ids,
                     a.slots, a.a_top_k, a.num_experts, a.ks, a.gshift, a.gate_cap, a.up_cap);
}

bool rw8_aligned16(const torch::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

}  // namespace

// `strix::raon_moe_w8_decode`: the W8A16 (`uint8b128`, group_size 32 / 64 /
// 128) routed experts of a compressed-tensors Raon-1-mini checkpoint at
// decode / verify sizes. out [slots, N / 2] (w13, gate_cap > 0: SiTU-GLU of
// interleaved pairs, K 2,560) or [slots, N] (w2, K 1,088); act bf16
// [rows, K]; w the checkpoint's packed int32 [E, N, K / 4] (read as uint8
// [E, N, K], stored value = q + 128); w_scale bf16 [E, N, K / group_size];
// ids int32 [slots] from the HIP route (-1: zero row).
// tb: tokens read per expert pass (w13 / w2: 1, 2, 4).
void raon_moe_w8_decode(torch::Tensor& out, const torch::Tensor& act,
                        const torch::Tensor& w, const torch::Tensor& w_scale,
                        const torch::Tensor& ids, int64_t a_top_k, double gate_cap,
                        double up_cap, int64_t tb) {
  TORCH_CHECK(out.is_cuda() && act.is_cuda() && w.is_cuda() && w_scale.is_cuda() &&
                  ids.is_cuda(),
              "raon_moe_w8_decode takes CUDA tensors");
  TORCH_CHECK(!out.is_alias_of(act), "raon_moe_w8_decode: out must not alias act");
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous(), "ids: contiguous int32");
  const int64_t slots = ids.numel();
  TORCH_CHECK(slots <= kRw8MaxSlots, "raon_moe_w8_decode takes at most ", kRw8MaxSlots,
              " routed slots");
  if (slots == 0) return;
  TORCH_CHECK(w.scalar_type() == at::kInt && w.dim() == 3 && w.is_contiguous() &&
                  rw8_aligned16(w),
              "w: contiguous int32 [E, N, K / 4] (packed uint8b128), 16-byte aligned");
  const int64_t e = w.size(0);
  const int64_t n = w.size(1);
  const int64_t k = w.size(2) * 4;
  TORCH_CHECK(w_scale.scalar_type() == at::kBFloat16 && w_scale.dim() == 3 &&
                  w_scale.is_contiguous() && w_scale.size(0) == e &&
                  w_scale.size(1) == n && w_scale.size(2) > 0 && k % w_scale.size(2) == 0 &&
                  rw8_aligned16(w_scale),
              "w_scale: contiguous bf16 [E, N, K / group_size], 16-byte aligned");
  const int64_t ks = w_scale.size(2);
  const int64_t group_size = k / ks;
  TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
              "raon_moe_w8_decode: group_size must be 32, 64 or 128, got ", group_size);
  const int gshift = group_size == 32 ? 1 : (group_size == 64 ? 2 : 3);
  const bool situ = gate_cap > 0.0;
  if (situ) {
    TORCH_CHECK(up_cap > 0.0 && k == 2560 && n % (kRw8Waves * 16) == 0,
                "w13: K 2,560, N % 128 == 0, positive caps");
    TORCH_CHECK(tb == 1 || tb == 2 || tb == 4, "w13 tb must be 1, 2 or 4");
  } else {
    TORCH_CHECK(k == 1088 && n % (kRw8Waves * 8) == 0, "w2: K 1,088, N % 64 == 0");
    TORCH_CHECK(tb == 1 || tb == 2 || tb == 4, "w2 tb must be 1, 2 or 4");
  }
  TORCH_CHECK(act.scalar_type() == at::kBFloat16 && act.dim() == 2 && act.stride(1) == 1 &&
                  act.size(1) == k && act.stride(0) % 8 == 0 && rw8_aligned16(act),
              "act: bf16 [rows, K] with 16-byte aligned rows");
  TORCH_CHECK(a_top_k >= 1 && (slots - 1) / a_top_k < act.size(0),
              "act has fewer rows than slots / a_top_k");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.stride(1) == 1 &&
                  out.size(0) >= slots && out.size(1) == (situ ? n / 2 : n),
              "out: bf16 [>= slots, situ ? N / 2 : N] with unit column stride");
  TORCH_CHECK(w.stride(2) == 1 && w.stride(1) == w.size(2) && (w.stride(0) * 4) % 16 == 0 &&
                  w_scale.stride(2) == 1 && w_scale.stride(1) == w_scale.size(2) &&
                  (w_scale.stride(0) * 2) % 16 == 0,
              "w / w_scale: contiguous rows, 16-byte aligned strides");
  const c10::cuda::OptionalCUDAGuard guard(device_of(w));
  const Rw8Args a{reinterpret_cast<uint16_t*>(out.data_ptr()),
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
                  int(ks),
                  gshift,
                  float(gate_cap),
                  float(up_cap),
                  int(n)};
  auto stream = at::hip::getCurrentHIPStream();
  if (situ) {
    switch (tb) {
      case 1: return rw8_launch<160, 16, true, 1>(a, stream);
      case 2: return rw8_launch<160, 16, true, 2>(a, stream);
      default: return rw8_launch<160, 16, true, 4>(a, stream);
    }
  }
  switch (tb) {
    case 1: return rw8_launch<68, 8, false, 1>(a, stream);
    case 2: return rw8_launch<68, 8, false, 2>(a, stream);
    default: return rw8_launch<68, 8, false, 4>(a, stream);
  }
}

}  // namespace strix
