// SPDX-License-Identifier: GPL-3.0-only
// W2A16 skinny GEMM for 1-16 activation rows (decode and speculative verify):
// C[M, N] = A[M, K] x W[N, K]^T with W asymmetric uint2 (q in {0, 1, 2, 3})
// packed in uint8 [N, K/4] (4 elements per byte in a zero-shift v_perm_b32
// layout, K % 64 == 0) and packed (scale, min_val) pairs in int32 [N, K/group]
// (low 16 bits = scale, high 16 bits = min_val, both in the activation dtype
// bf16/fp16; group in {64, 128}).
//
// Each 64-k slice (16 weight bytes = u32x4 per lane, 2048 k per wave pass)
// never straddles a group of 64 or 128. Unpacked uint2 values {0, 1, 2, 3} are
// exact in both bf16 and fp16, so one v_dot2 per pair accumulates dot(a, q) in
// fp32 and a single dot(a, 1) per row computes sum(a) once across all YT rows:
//   sum_k a[k] * (s * q[k] + m) = s * dot(a, q) + m * sum(a).
//
// Zero-shift byte layout inside each little-endian uint32_t word (16 elements):
//   byte b (0..3): bits [1:0]=q[2b], [3:2]=q[2b+1], [5:4]=q[8+2b], [7:6]=q[9+2b]
// so:
//   e_lo = u & 0x03030303u       -> (q0, q2, q4, q6)
//   o_lo = (u >> 2) & 0x03030303u -> (q1, q3, q5, q7)
//   e_hi = (u >> 4) & 0x03030303u -> (q8, q10, q12, q14)
//   o_hi = (u >> 6) & 0x03030303u -> (q9, q11, q13, q15)
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kLaneK = 64;             // k per lane per pass (16 weight bytes)
constexpr int kPassK = kWave * kLaneK; // 2048 k per wave pass
constexpr int kPieces = kPassK / 8;    // 256 16-byte activation pieces per pass
constexpr int kWaves = 8;
constexpr int kThreads = kWaves * kWave;
constexpr int kMaxRows = 16;

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf2 __attribute__((ext_vector_type(2)));

template <bool BF16>
__device__ __forceinline__ float dot2(uint32_t a, uint32_t w, float c) {
  if constexpr (BF16)
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf2, a),
                                           __builtin_bit_cast(bf2, w), c, false);
  else
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a),
                                  __builtin_bit_cast(h2, w), c, false);
}

template <bool BF16>
__device__ __forceinline__ float to_f32(uint16_t v) {
  if constexpr (BF16)
    return __uint_as_float(uint32_t(v) << 16);
  else
    return static_cast<float>(__builtin_bit_cast(_Float16, v));
}

template <bool BF16>
__device__ __forceinline__ uint16_t from_f32(float x) {
  if constexpr (BF16)
    return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
  else
    return static_cast<uint16_t>(f16_bits(x));
}

template <bool BF16>
__device__ __forceinline__ void decode_pair4(uint32_t e_idx, uint32_t o_idx,
                                             uint32_t& p01, uint32_t& p23,
                                             uint32_t& p45, uint32_t& p67) {
  uint32_t he, le, ho, lo;
  if constexpr (BF16) {
    // BF16 {0.0, 1.0, 2.0, 3.0} = {0x0000, 0x3F80, 0x4000, 0x4040}
    constexpr uint32_t kHi = 0x40403F00u;
    constexpr uint32_t kLo = 0x40008000u;
    he = __builtin_amdgcn_perm(0u, kHi, e_idx);
    le = __builtin_amdgcn_perm(0u, kLo, e_idx);
    ho = __builtin_amdgcn_perm(0u, kHi, o_idx);
    lo = __builtin_amdgcn_perm(0u, kLo, o_idx);
  } else {
    // FP16 {0.0, 1.0, 2.0, 3.0} = {0x0000, 0x3C00, 0x4000, 0x4200}
    constexpr uint32_t kHi = 0x42403C00u;
    he = __builtin_amdgcn_perm(0u, kHi, e_idx);
    le = 0u;
    ho = __builtin_amdgcn_perm(0u, kHi, o_idx);
    lo = 0u;
  }
  const uint32_t e02 = __builtin_amdgcn_perm(he, le, 0x05010400u);
  const uint32_t e46 = __builtin_amdgcn_perm(he, le, 0x07030602u);
  const uint32_t o13 = __builtin_amdgcn_perm(ho, lo, 0x05010400u);
  const uint32_t o57 = __builtin_amdgcn_perm(ho, lo, 0x07030602u);
  p01 = __builtin_amdgcn_perm(o13, e02, 0x05040100u);
  p23 = __builtin_amdgcn_perm(o13, e02, 0x07060302u);
  p45 = __builtin_amdgcn_perm(o57, e46, 0x05040100u);
  p67 = __builtin_amdgcn_perm(o57, e46, 0x07060302u);
}

// One 64-k slice: four packed uint32_t words -> 32 packed bf16x2/fp16x2 pairs
// of exact {0, 1, 2, 3} values in natural k order.
template <bool BF16>
__device__ __forceinline__ void unpack64(const u32x4 q, uint32_t (&o)[32]) {
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t u = w[j];
    decode_pair4<BF16>(u & 0x03030303u, (u >> 2) & 0x03030303u,
                       o[8 * j + 0], o[8 * j + 1], o[8 * j + 2], o[8 * j + 3]);
    decode_pair4<BF16>((u >> 4) & 0x03030303u, (u >> 6) & 0x03030303u,
                       o[8 * j + 4], o[8 * j + 5], o[8 * j + 6], o[8 * j + 7]);
  }
}

template <int C, int S>
__device__ __forceinline__ void rs_stage(float* v, int lane, int& base, bool& writer) {
  if constexpr (C >= 2) {
    constexpr int H = C / 2;
    const bool up = lane & S;
#pragma unroll
    for (int i = 0; i < H; ++i) {
      const float keep = up ? v[i + H] : v[i];
      const float send = up ? v[i] : v[i + H];
      v[i] = keep + xor_shuffle_f32(send, S);
    }
    if (up) base += H;
  } else {
    v[0] += xor_shuffle_f32(v[0], S);
    if (lane & S) writer = false;
  }
}

constexpr int rs_after(int c) { return c >= 2 ? c / 2 : 1; }
constexpr int pow2_ceil(int v) { return v <= 1 ? 1 : 2 * pow2_ceil((v + 1) / 2); }

template <int V>
__device__ __forceinline__ void reduce_scatter(float (&v)[V], int lane, int& base,
                                               bool& writer) {
  static_assert((V & (V - 1)) == 0, "reduce_scatter takes a power of two");
  constexpr int C0 = V, C1 = rs_after(C0), C2 = rs_after(C1), C3 = rs_after(C2),
                C4 = rs_after(C3);
  rs_stage<C0, 16>(v, lane, base, writer);
  rs_stage<C1, 8>(v, lane, base, writer);
  rs_stage<C2, 4>(v, lane, base, writer);
  rs_stage<C3, 2>(v, lane, base, writer);
  rs_stage<C4, 1>(v, lane, base, writer);
}

// Each wave owns YT output rows; each lane covers 64 k per pass (16 weight bytes).
// scales_mins holds packed uint32_t = (min_bits << 16) | scale_bits per group.
template <bool BF16, int M, int YT>
__global__ __launch_bounds__(kThreads) void w2a16_skinny_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint32_t* __restrict__ scales_mins,
    const uint16_t* __restrict__ bias, int N, int K, int span, int gshift,
    int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc) {
  extern __shared__ u32x4 s_act[];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int n0 = (blockIdx.x * kWaves + wave) * YT;
  const int ppr = span / 8;

  const uint8_t* wrow[YT];
  const uint32_t* srow[YT];
#pragma unroll
  for (int y = 0; y < YT; ++y) {
    const int n = min(n0 + y, N - 1);
    wrow[y] = w + int64_t(n) * ldw;
    srow[y] = scales_mins + int64_t(n) * lds_n;
  }

  constexpr int V = pow2_ceil(M * YT);
  float acc[V];
#pragma unroll
  for (int i = 0; i < V; ++i) acc[i] = 0.f;

  auto load = [&](u32x4 (&dst)[YT], uint32_t (&dsm)[YT], int kp) {
    const int k = min(kp + lane * kLaneK, K - kLaneK);
    const int sidx = k >> gshift;
#pragma unroll
    for (int y = 0; y < YT; ++y) {
      dst[y] = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(wrow[y] + (k >> 2)));
      dsm[y] = __builtin_nontemporal_load(srow[y] + sidx);
    }
  };

  auto fill = [&](int kb) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      for (int r = threadIdx.x; r < ppr; r += kThreads) {
        const int pass = r / kPieces, s = r % kPieces;
        const int k = kb + pass * kPassK + (s % kWave) * kLaneK + (s / kWave) * 8;
        u32x4 v = {0u, 0u, 0u, 0u};
        if (k < K) v = *reinterpret_cast<const u32x4*>(a + int64_t(m) * lda + k);
        s_act[m * ppr + r] = v;
      }
    }
  };

  constexpr uint32_t kOnesPair = BF16 ? 0x3F803F80u : 0x3C003C00u;

  auto compute = [&](const u32x4 (&src)[YT], const uint32_t (&ssm)[YT], int kp, int kb) {
    float sc[YT], mn[YT];
#pragma unroll
    for (int y = 0; y < YT; ++y) {
      sc[y] = to_f32<BF16>(static_cast<uint16_t>(ssm[y] & 0xFFFFu));
      mn[y] = to_f32<BF16>(static_cast<uint16_t>(ssm[y] >> 16));
    }
    uint32_t wv[YT][32];
#pragma unroll
    for (int y = 0; y < YT; ++y) unpack64<BF16>(src[y], wv[y]);
    const u32x4* ap = s_act + ((kp - kb) / kPassK) * kPieces + lane;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      uint32_t av[32];
      float asum = 0.f;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const u32x4 t = ap[m * ppr + p * kWave];
        av[4 * p + 0] = t.x;
        av[4 * p + 1] = t.y;
        av[4 * p + 2] = t.z;
        av[4 * p + 3] = t.w;
        asum = dot2<BF16>(t.x, kOnesPair, asum);
        asum = dot2<BF16>(t.y, kOnesPair, asum);
        asum = dot2<BF16>(t.z, kOnesPair, asum);
        asum = dot2<BF16>(t.w, kOnesPair, asum);
      }
#pragma unroll
      for (int y = 0; y < YT; ++y) {
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < 32; ++d) s = dot2<BF16>(av[d], wv[y][d], s);
        acc[m * YT + y] = fmaf(sc[y], s, fmaf(mn[y], asum, acc[m * YT + y]));
      }
    }
  };

  const int npass = (K + kPassK - 1) / kPassK;
  int kb = 0, next_fill = 0;
  auto refill = [&](int kp) {
    if (kp == next_fill) {
      barrier();
      kb = kp;
      next_fill = kp + span;
      fill(kb);
      barrier();
    }
  };

  u32x4 cur[YT], nxt[YT];
  uint32_t csm[YT], nsm[YT];
  load(cur, csm, 0);
  for (int p = 0; p < npass; ++p) {
    const int kp = p * kPassK;
    refill(kp);
    __builtin_amdgcn_sched_barrier(0);
    if (p + 1 < npass) load(nxt, nsm, kp + kPassK);
    __builtin_amdgcn_sched_barrier(0);
    compute(cur, csm, kp, kb);
    __builtin_amdgcn_sched_barrier(0);
    if (p + 1 < npass) {
#pragma unroll
      for (int y = 0; y < YT; ++y) cur[y] = nxt[y], csm[y] = nsm[y];
    }
  }

  int base = 0;
  bool writer = true;
  reduce_scatter(acc, lane, base, writer);
  if (!writer) return;
  constexpr int out_n = V > kWave ? V / kWave : 1;
#pragma unroll
  for (int i = 0; i < out_n; ++i) {
    const int idx = base + i;
    if (idx < M * YT) {
      const int m = idx / YT, n = n0 + idx % YT;
      if (n < N) {
        float v = acc[i];
        if (bias) v += to_f32<BF16>(bias[n]);
        c[int64_t(m) * ldc + n] = from_f32<BF16>(v);
      }
    }
  }
}

typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

template <bool BF16>
__device__ __forceinline__ f32x8 wmma16(bf16x16 a, bf16x16 b, f32x8 c) {
  if constexpr (BF16)
    return wmma_bf16(a, b, c);
  else
    return wmma_f16(a, b, c);
}

// Wave32 WMMA streaming kernel for M = 5..16 (BN=128, kStageK=64 = 16 B/row):
// double-buffered 4.7 KiB LDS, zero permlanex16 (lanes l and l+16 share nrow),
// exact dequant via s * wmma(a, q) + m * sum(a).
template <bool BF16>
__global__ __launch_bounds__(kThreads) void w2a16_wmma16_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint32_t* __restrict__ scales_mins,
    const uint16_t* __restrict__ bias, int M, int N, int K, int gshift,
    int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc) {
  constexpr int kStageK = 64;
  constexpr int kPadK = 72;  // 64 + 8 (16B aligned, bank-conflict free)
  constexpr int kStagger = 7;

  __shared__ __attribute__((aligned(16))) uint16_t s_a[2][16][kPadK];
  __shared__ __attribute__((aligned(16))) float s_asum[2][16];

  const int tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  const int lo = lane & 15, hi = lane >> 4;
  const int n0 = (blockIdx.x * kWaves + wave) * 16;
  const int nrow = min(n0 + lo, N - 1);

  const uint8_t* wrow = w + int64_t(nrow) * ldw;
  const uint32_t* srow = scales_mins + int64_t(nrow) * lds_n;
  const int nstages = K / kStageK;
  const int s0 = (int(blockIdx.x) * kStagger) % nstages;

  auto stage_k = [&](int s) -> int {
    int idx = s + s0;
    if (idx >= nstages) idx -= nstages;
    return idx * kStageK;
  };

  auto load_w = [&](u32x4& dst_w, uint32_t& dst_sm, int k0) {
    dst_w = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(wrow + (k0 >> 2)));
    dst_sm = __builtin_nontemporal_load(srow + (k0 >> gshift));
  };

  const int s_row = tid >> 3;
  const int s_col8 = tid & 7;
  const bool s_live = tid < 128 && s_row < M;
  u32x4 ra = {0u, 0u, 0u, 0u};

  auto load_a = [&](int k0) {
    if (s_live) {
      ra = *reinterpret_cast<const u32x4*>(a + int64_t(s_row) * lda + k0 + s_col8 * 8);
    } else if (tid < 128) {
      ra = {0u, 0u, 0u, 0u};
    }
  };

  auto store_a = [&](int buf) {
    if (tid < 128) {
      *reinterpret_cast<u32x4*>(&s_a[buf][s_row][s_col8 * 8]) = ra;
      float rsum = 0.f;
      if (s_live) {
        const uint32_t p[4] = {ra.x, ra.y, ra.z, ra.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          rsum += to_f32<BF16>(static_cast<uint16_t>(p[i] & 0xFFFFu)) +
                  to_f32<BF16>(static_cast<uint16_t>(p[i] >> 16));
        }
      }
      rsum = group_sum<8>(rsum);
      if (s_col8 == 0) s_asum[buf][s_row] = rsum;
    }
  };

  f32x8 acc = {};
  u32x4 w_cur, w_nxt;
  uint32_t sm_cur, sm_nxt;

  int k_cur = stage_k(0);
  load_w(w_cur, sm_cur, k_cur);
  load_a(k_cur);
  store_a(0);
  barrier();

  int buf = 0;
  for (int s = 0; s < nstages; ++s) {
    const bool has_next = (s + 1 < nstages);
    if (has_next) {
      const int k_nxt = stage_k(s + 1);
      load_w(w_nxt, sm_nxt, k_nxt);
      load_a(k_nxt);
    }

    const uint32_t words[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
    f32x8 q_acc = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const u32x4* ap = reinterpret_cast<const u32x4*>(&s_a[buf][lo][j * 16]);
      const u32x4 a0 = ap[0], a1 = ap[1];
      const u32x8 av = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const uint32_t u = words[j];
      uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
      decode_pair4<BF16>(u & 0x03030303u, (u >> 2) & 0x03030303u,
                         b0, b1, b2, b3);
      decode_pair4<BF16>((u >> 4) & 0x03030303u, (u >> 6) & 0x03030303u,
                         b4, b5, b6, b7);
      const u32x8 bv = {b0, b1, b2, b3, b4, b5, b6, b7};
      q_acc = wmma16<BF16>(__builtin_bit_cast(bf16x16, av),
                           __builtin_bit_cast(bf16x16, bv), q_acc);
    }

    const float sc = to_f32<BF16>(static_cast<uint16_t>(sm_cur & 0xFFFFu));
    const float mn = to_f32<BF16>(static_cast<uint16_t>(sm_cur >> 16));
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float asum = s_asum[buf][2 * e + hi];
      acc[e] = fmaf(sc, q_acc[e], fmaf(mn, asum, acc[e]));
    }

    if (has_next) {
      store_a(buf ^ 1);
      w_cur = w_nxt;
      sm_cur = sm_nxt;
      barrier();
      buf ^= 1;
    }
  }

  const int col = n0 + lo;
  if (col < N) {
    const float b = bias ? to_f32<BF16>(bias[col]) : 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int row = 2 * e + hi;
      if (row < M) c[int64_t(row) * ldc + col] = from_f32<BF16>(acc[e] + b);
    }
  }
}

// Wave32 WMMA streaming kernel for M = 5..16 when K % 512 == 0:
// kStageK = 512 = 128 B/row of packed uint2 weights (1 full DRAM cache line per
// row, zero amplification!). Lanes l and l+16 split the 128 B row (4 u32x4 each)
// and share via permlanex16. Activations are double-buffered in 128-k chunks
// (8.7 KiB LDS) with exact dequant s * wmma(a, q) + m * sum(a).
template <bool BF16, int G>
__global__ __launch_bounds__(kThreads) void w2a16_wmma16_k512_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint32_t* __restrict__ scales_mins,
    const uint16_t* __restrict__ bias, int M, int N, int K,
    int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc) {
  constexpr int kStageK = 512;
  constexpr int kChunkK = 128;
  constexpr int kPadK = 136;  // 128 + 8 (16B aligned, bank-conflict free)
  constexpr int kSubs = kStageK / kChunkK;  // 4
  constexpr int kStagger = 7;

  __shared__ __attribute__((aligned(16))) uint16_t s_a[2][16][kPadK];
  __shared__ __attribute__((aligned(16))) float s_asum[2][2][16];

  const int tid = threadIdx.x;
  const int lane = tid % kWave, wave = tid / kWave;
  const int lo = lane & 15, hi = lane >> 4;
  const int n0 = (blockIdx.x * kWaves + wave) * 16;
  const int nrow = min(n0 + lo, N - 1);

  const uint8_t* wrow = w + int64_t(nrow) * ldw + hi * 16;
  const uint32_t* srow = scales_mins + int64_t(nrow) * lds_n;
  const int nstages = K / kStageK;
  const int s0 = (int(blockIdx.x) * kStagger) % nstages;

  auto stage_k = [&](int s) -> int {
    int idx = s + s0;
    if (idx >= nstages) idx -= nstages;
    return idx * kStageK;
  };

  auto load_w = [&](u32x4 (&dw)[4], u32x4& dsm, int k0) {
    const uint8_t* p = wrow + (k0 >> 2);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      dw[j] = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p + j * 32));
    const uint32_t* sp = srow + (k0 / G);
    if constexpr (G == 64) {
      // 8 uint32_t (32 B) per stage: hi=0 loads groups 0..3, hi=1 loads 4..7.
      dsm = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(sp + hi * 4));
    } else {
      // 4 uint32_t (16 B) per stage: both halves load the same 4 groups.
      dsm = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(sp));
    }
  };

  // All 256 threads cooperate on 16 rows x 16 uint4s (128 bf16/fp16) per chunk.
  const int s_row = tid >> 4;
  const int s_col8 = tid & 15;
  const int s_half = s_col8 >> 3;  // 0 or 1 (64-k group half)
  const bool s_live = s_row < M;
  u32x4 ra = {0u, 0u, 0u, 0u};

  auto load_a = [&](int k0) {
    if (s_live)
      ra = *reinterpret_cast<const u32x4*>(a + int64_t(s_row) * lda + k0 + s_col8 * 8);
    else
      ra = {0u, 0u, 0u, 0u};
  };

  auto store_a = [&](int buf) {
    *reinterpret_cast<u32x4*>(&s_a[buf][s_row][s_col8 * 8]) = ra;
    float rsum = 0.f;
    if (s_live) {
      const uint32_t p[4] = {ra.x, ra.y, ra.z, ra.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        rsum += to_f32<BF16>(static_cast<uint16_t>(p[i] & 0xFFFFu)) +
                to_f32<BF16>(static_cast<uint16_t>(p[i] >> 16));
      }
    }
    rsum = group_sum<8>(rsum);
    if ((s_col8 & 7) == 0) s_asum[buf][s_half][s_row] = rsum;
  };

  auto swap_u4 = [&](u32x4 v) -> u32x4 {
    return u32x4{
        static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
            int(v.x), int(v.x), permlane_identity_lo, permlane_identity_hi, false, false)),
        static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
            int(v.y), int(v.y), permlane_identity_lo, permlane_identity_hi, false, false)),
        static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
            int(v.z), int(v.z), permlane_identity_lo, permlane_identity_hi, false, false)),
        static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
            int(v.w), int(v.w), permlane_identity_lo, permlane_identity_hi, false, false)),
    };
  };

  auto swap_u32 = [&](uint32_t v) -> uint32_t {
    return static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
        int(v), int(v), permlane_identity_lo, permlane_identity_hi, false, false));
  };

  f32x8 acc = {};
  u32x4 w_cur[4], w_nxt[4];
  u32x4 sm_cur, sm_nxt;

  int k_cur = stage_k(0);
  load_w(w_cur, sm_cur, k_cur);
  load_a(k_cur);
  store_a(0);
  barrier();

  int buf = 0;
  for (int s = 0; s < nstages; ++s) {
    const bool has_next_stage = (s + 1 < nstages);
    const int k_next_stage = has_next_stage ? stage_k(s + 1) : 0;

    // Extract the 8 (scale, min) uint32_ts for G==64 or 4 for G==128.
    uint32_t sm_other_x = sm_cur.x, sm_other_y = sm_cur.y,
             sm_other_z = sm_cur.z, sm_other_w = sm_cur.w;
    if constexpr (G == 64) {
      sm_other_x = swap_u32(sm_cur.x);
      sm_other_y = swap_u32(sm_cur.y);
      sm_other_z = swap_u32(sm_cur.z);
      sm_other_w = swap_u32(sm_cur.w);
    }

#pragma unroll
    for (int sub = 0; sub < kSubs; ++sub) {
      const bool has_next_chunk = (sub + 1 < kSubs) || has_next_stage;
      const int k_next_chunk =
          (sub + 1 < kSubs) ? (k_cur + (sub + 1) * kChunkK) : k_next_stage;
      if (sub == 0 && has_next_stage) {
        load_w(w_nxt, sm_nxt, k_next_stage);
      }
      if (has_next_chunk) load_a(k_next_chunk);

      const u32x4 w_pair = w_cur[sub];
      const u32x4 w_other = swap_u4(w_pair);
      const u32x4 w_h0 = hi ? w_other : w_pair;
      const u32x4 w_h1 = hi ? w_pair : w_other;

      // Pick scale/min for the two 64-k halves of this 128-k sub-chunk.
      uint32_t sm0, sm1;
      if constexpr (G == 64) {
        const uint32_t lo_sm[4] = {
            hi ? sm_other_x : sm_cur.x,
            hi ? sm_other_y : sm_cur.y,
            hi ? sm_other_z : sm_cur.z,
            hi ? sm_other_w : sm_cur.w,
        };
        const uint32_t hi_sm[4] = {
            hi ? sm_cur.x : sm_other_x,
            hi ? sm_cur.y : sm_other_y,
            hi ? sm_cur.z : sm_other_z,
            hi ? sm_cur.w : sm_other_w,
        };
        if (sub == 0) sm0 = lo_sm[0], sm1 = lo_sm[1];
        else if (sub == 1) sm0 = lo_sm[2], sm1 = lo_sm[3];
        else if (sub == 2) sm0 = hi_sm[0], sm1 = hi_sm[1];
        else sm0 = hi_sm[2], sm1 = hi_sm[3];
      } else {
        const uint32_t gsm[4] = {sm_cur.x, sm_cur.y, sm_cur.z, sm_cur.w};
        sm0 = gsm[sub];
        sm1 = gsm[sub];
      }

#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const u32x4 wh = h ? w_h1 : w_h0;
        const uint32_t words[4] = {wh.x, wh.y, wh.z, wh.w};
        f32x8 q_acc = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const u32x4* ap = reinterpret_cast<const u32x4*>(&s_a[buf][lo][h * 64 + j * 16]);
          const u32x4 a0 = ap[0], a1 = ap[1];
          const u32x8 av = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
          const uint32_t u = words[j];
          uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
          decode_pair4<BF16>(u & 0x03030303u, (u >> 2) & 0x03030303u,
                             b0, b1, b2, b3);
          decode_pair4<BF16>((u >> 4) & 0x03030303u, (u >> 6) & 0x03030303u,
                             b4, b5, b6, b7);
          const u32x8 bv = {b0, b1, b2, b3, b4, b5, b6, b7};
          q_acc = wmma16<BF16>(__builtin_bit_cast(bf16x16, av),
                               __builtin_bit_cast(bf16x16, bv), q_acc);
        }
        const uint32_t smv = h ? sm1 : sm0;
        const float sc = to_f32<BF16>(static_cast<uint16_t>(smv & 0xFFFFu));
        const float mn = to_f32<BF16>(static_cast<uint16_t>(smv >> 16));
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float asum = s_asum[buf][h][2 * e + hi];
          acc[e] = fmaf(sc, q_acc[e], fmaf(mn, asum, acc[e]));
        }
      }

      if (has_next_chunk) {
        store_a(buf ^ 1);
        barrier();
        buf ^= 1;
      }
    }

    if (has_next_stage) {
#pragma unroll
      for (int j = 0; j < 4; ++j) w_cur[j] = w_nxt[j];
      sm_cur = sm_nxt;
      k_cur = k_next_stage;
    }
  }

  const int col = n0 + lo;
  if (col < N) {
    const float b = bias ? to_f32<BF16>(bias[col]) : 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int row = 2 * e + hi;
      if (row < M) c[int64_t(row) * ldc + col] = from_f32<BF16>(acc[e] + b);
    }
  }
}

template <bool BF16, int M>
void launch_w2_m(dim3 grid, int lds, hipStream_t st, uint16_t* c,
                 const uint16_t* a, const uint8_t* w,
                 const uint32_t* scales_mins, const uint16_t* bias, int N,
                 int K, int span, int gshift, int64_t lda, int64_t ldw,
                 int64_t lds_n, int64_t ldc) {
  w2a16_skinny_kernel<BF16, M, 4><<<grid, kThreads, lds, st>>>(
      c, a, w, scales_mins, bias, N, K, span, gshift, lda, ldw, lds_n, ldc);
}

#define STRIX_W2_CASE(MM)                                                      \
  case MM:                                                                     \
    launch_w2_m<BF16, MM>(dim3(unsigned((N + kWaves * 4 - 1) / (kWaves * 4))), \
                          lds, st, c, a, w, sm, bias, N, K, span, gshift, lda, \
                          ldw, lds_n, ldc);                                    \
    break;

template <bool BF16>
void launch_w2(int M, int N, int K, int span, int gshift, int lds,
               hipStream_t st, uint16_t* c, const uint16_t* a,
               const uint8_t* w, const uint32_t* sm, const uint16_t* bias,
               int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc) {
  if (M >= 5) {
    const dim3 grid(unsigned((N + kWaves * 16 - 1) / (kWaves * 16)));
    if ((K % 512) == 0) {
      if (gshift == 6)
        w2a16_wmma16_k512_kernel<BF16, 64><<<grid, kThreads, 0, st>>>(
            c, a, w, sm, bias, M, N, K, lda, ldw, lds_n, ldc);
      else
        w2a16_wmma16_k512_kernel<BF16, 128><<<grid, kThreads, 0, st>>>(
            c, a, w, sm, bias, M, N, K, lda, ldw, lds_n, ldc);
    } else {
      w2a16_wmma16_kernel<BF16><<<grid, kThreads, 0, st>>>(
          c, a, w, sm, bias, M, N, K, gshift, lda, ldw, lds_n, ldc);
    }
    return;
  }
  switch (M) {
    STRIX_W2_CASE(1)
    STRIX_W2_CASE(2)
    STRIX_W2_CASE(3)
    STRIX_W2_CASE(4)
    default:
      TORCH_CHECK(false, "w2a16_skinny_gemm: M must be in 1..16, got ", M);
  }
}

#undef STRIX_W2_CASE

}  // namespace

torch::Tensor w2a16_skinny_gemm(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& scales_mins,
                                const std::optional<torch::Tensor>& bias,
                                int64_t group_size) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && scales_mins.is_cuda(),
              "w2a16_skinny_gemm: tensors must be CUDA");
  const auto dt = x.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kHalf,
              "w2a16_skinny_gemm: x must be bf16 or fp16");
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 8 == 0 &&
                  (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u,
              "w2a16_skinny_gemm: x must be 16B-aligned [M, K]");
  const int64_t M = x.size(0), K = x.size(1);
  TORCH_CHECK(M >= 0 && M <= kMaxRows,
              "w2a16_skinny_gemm: M must be in 0..16, got ", M);
  TORCH_CHECK(K > 0 && K % kLaneK == 0,
              "w2a16_skinny_gemm: K must be a positive multiple of 64");
  TORCH_CHECK(group_size == 64 || group_size == 128,
              "w2a16_skinny_gemm: group_size must be 64 or 128");
  TORCH_CHECK(K % group_size == 0,
              "w2a16_skinny_gemm: K must be divisible by group_size");
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 2 &&
                  w.stride(1) == 1 && w.stride(0) % 16 == 0 &&
                  (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15u) == 0u,
              "w2a16_skinny_gemm: w must be 16B-aligned uint8 [N, K/4]");
  const int64_t N = w.size(0);
  TORCH_CHECK(w.size(1) == K / 4,
              "w2a16_skinny_gemm: w shape mismatch with K");
  TORCH_CHECK(scales_mins.scalar_type() == at::kInt &&
                  scales_mins.dim() == 2 && scales_mins.size(0) == N &&
                  scales_mins.size(1) == K / group_size &&
                  scales_mins.stride(1) == 1,
              "w2a16_skinny_gemm: scales_mins must be int32 [N, K/group]");
  const uint16_t* bp = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->scalar_type() == dt &&
                    bias->is_contiguous() && bias->numel() == N,
                "w2a16_skinny_gemm: bias must be contiguous [N] in x dtype");
    bp = reinterpret_cast<const uint16_t*>(bias->data_ptr());
  }

  auto out = at::empty({M, N}, x.options());
  if (M == 0 || N == 0) return out;

  const int span = kPassK;
  const int lds = int(M * span * sizeof(uint16_t));
  TORCH_CHECK(lds <= 65536, "w2a16_skinny_gemm: LDS exceeds 64 KiB");
  const int gshift = (group_size == 64) ? 6 : 7;

  const c10::cuda::OptionalCUDAGuard guard(device_of(x));
  auto st = at::hip::getCurrentHIPStream();
  if (dt == at::kBFloat16)
    launch_w2<true>(int(M), int(N), int(K), span, gshift, lds, st,
                    reinterpret_cast<uint16_t*>(out.data_ptr()),
                    reinterpret_cast<const uint16_t*>(x.data_ptr()),
                    w.data_ptr<uint8_t>(),
                    reinterpret_cast<const uint32_t*>(scales_mins.data_ptr()),
                    bp, x.stride(0), w.stride(0), scales_mins.stride(0),
                    out.stride(0));
  else
    launch_w2<false>(int(M), int(N), int(K), span, gshift, lds, st,
                     reinterpret_cast<uint16_t*>(out.data_ptr()),
                     reinterpret_cast<const uint16_t*>(x.data_ptr()),
                     w.data_ptr<uint8_t>(),
                     reinterpret_cast<const uint32_t*>(scales_mins.data_ptr()),
                     bp, x.stride(0), w.stride(0), scales_mins.stride(0),
                     out.stride(0));
  return out;
}

}  // namespace strix
