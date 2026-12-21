// SPDX-License-Identifier: GPL-3.0-only
// W8A16 GEMM for 1-64 activation rows (served for the rows past
// w8a16_skinny_gemm's: speculative verify with several draft tokens or
// requests, batched decode): C[M, N] = A[M, K] x W[N, K]^T, W the dense_w8
// int8 copy of a bf16 linear (uint8b128 bytes [N, K], rows may be padded)
// with bf16 scales per 128-k group [N, K / 128] or per output channel [N].
// Activations stay bf16: no int8 quantization.
//
// Laid out like w4a16_stream_gemm (a weight stream, not a prefill tile):
//  - a wave owns 16 weight rows (one WMMA n-fragment) for the whole of K and
//    reads them straight into registers; a 16-byte slice decodes, in
//    registers, to the exact bf16 integers q - 128 (v_cvt_f32_ubyte, a
//    subtract, the high halves) and is used for all 16 * FM activation rows
//    (FM = 1..4 m-fragments);
//  - the waves of a workgroup sit at the same K and share the activation
//    chunk, staged in LDS as WMMA A fragments (all M rows, double buffered,
//    one barrier per chunk; the next chunk's loads are issued before the
//    weight loads that follow them). Rows past M stage row M - 1 again (never
//    stored); k past K (the 64-k tail of a per-channel K % 128 == 64) stages
//    zeros, and the weight loads there re-read the row's last slice (times
//    zero);
//  - group scales: each 128-k stage sums on the WMMA from zero and its group
//    scale multiplies the sum into the fp32 accumulator; per channel, one
//    fp32 accumulator over K, the scale applied once. The dequantized-weight
//    GEMM with fp32 accumulation (products exact).
//  - split-K (grid.y = S > 1) as w4a16_stream_gemm: split j sums stages
//    [j * nst / S, (j + 1) * nst / S) into fp32 partials and the workgroup
//    that arrives last at its column block's counter adds the S partials in
//    split order (the same sum whichever split finishes last). For small N
//    (Raon-1-mini o_proj / shared expert N 2,560, q_a / kv_a N 576) the
//    column blocks alone leave most WGPs idle.
//
// Two kernels with the same sums, bit for bit (w8a16_stream_plan.h picks one
// and the split-K count, from the same rule for both):
//  - v1: 8 waves; per 128-k stage lanes l and l + 16 load the same 16 bytes
//    of row l % 16 (gfx11 WMMA wants the B operand in both 16-lane halves),
//    8 loads a stage, one stage in flight; one barrier per stage.
//  - v2 (default): no duplicate loads and longer bursts. Per 128-k stage
//    lane l loads the 16 bytes of tile 2 j + l / 16 of row l % 16 (j = 0..3):
//    each load instruction reads 32 contiguous bytes of 16 rows, half v1's
//    VGPRs per byte in flight. A lane decodes its own slice once and takes
//    the other half's with v_permlanex16 (the B fragments of tiles 2 j and
//    2 j + 1, a select apart). Loads come in units of KU stages (16 rows x
//    128 * KU contiguous bytes per wave), DEPTH - 1 units ahead in a register
//    ring, and the activations of a unit are staged in LDS at once (one
//    barrier per unit). Same tiles, same WMMA chain per accumulator (k-tiles
//    in ascending order, group partials from zero, fmaf into the
//    accumulator), same split ranges, same epilogue.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <algorithm>

#include "../strix_common.h"
#include "w8a16_stream_plan.h"

namespace strix {
namespace {

constexpr int kW8Waves = 8;
constexpr int kW8Threads = kW8Waves * kWave;
constexpr int kW8StageK = kW8stStageK;
constexpr int kW8MaxRows = kW8stMaxRows;

typedef uint32_t w8_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t w8_u32x8 __attribute__((ext_vector_type(8)));

// 16 uint8b128 bytes -> the B fragment's 16 bf16 values q - 128 (exact).
__device__ __forceinline__ bf16x16 w8_decode_tile(const w8_u32x4& v) {
  w8_u32x8 o;
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    const uint32_t w = v[d];
    const float f0 = static_cast<float>(w & 0xffu) - 128.f;
    const float f1 = static_cast<float>((w >> 8) & 0xffu) - 128.f;
    const float f2 = static_cast<float>((w >> 16) & 0xffu) - 128.f;
    const float f3 = static_cast<float>(w >> 24) - 128.f;
    o[2 * d] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
    o[2 * d + 1] = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
  }
  return __builtin_bit_cast(bf16x16, o);
}

#if STRIX_W8ST_LEGACY
// v1. Workgroup: 8 waves, wave w owns output columns n0 = (block * 8 + w) *
// 16 .. + 16 and all M rows. Accumulator lane l, element e of m-fragment f
// holds C[16 f + 2 e + l / 16][n0 + l % 16] (the WMMA C layout).
template <int FM, bool PERCH>
__global__ __launch_bounds__(kW8Threads) void w8a16_stream_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a, const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ scales, const uint16_t* __restrict__ bias, int M, int N,
    int K, int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc, float* __restrict__ ws,
    int* __restrict__ counters) {
  constexpr int kTiles = kW8StageK / 16;          // k-tiles per stage
  constexpr int A_BYTES = kTiles * FM * 512;      // [kt][f][row 16][32 B]
  constexpr int kPieces = FM * 16 * (kW8StageK / 8);  // 16-byte A pieces per stage
  constexpr int PPT = kPieces / kW8Threads;           // per thread (= FM)
  static_assert(PPT * kW8Threads == kPieces, "staging");

  __shared__ __attribute__((aligned(16))) uint8_t s_a[2][A_BYTES];

  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int lo = lane & 15, hi = lane >> 4;
  const int n0 = (blockIdx.x * kW8Waves + wave) * 16;
  // Columns past N read row N - 1 (valid memory) and are never stored.
  const int nrow = min(n0 + lo, N - 1);
  const uint8_t* wrow = w + int64_t(nrow) * ldw;
  const uint16_t* srow = scales + (PERCH ? int64_t(nrow) : int64_t(nrow) * lds_n);

  // Staging role: piece q = threadIdx.x + 256 i holds k [8 p, 8 p + 8) of the
  // stage for A row q / 16, p = q % 16.
  const uint16_t* arow[PPT];
  int aoff_lds[PPT], ak[PPT];
#pragma unroll
  for (int i = 0; i < PPT; ++i) {
    const int q = threadIdx.x + i * kW8Threads;
    const int row = q / 16, p = q % 16;
    arow[i] = a + int64_t(min(row, M - 1)) * lda;
    ak[i] = 8 * p;
    const int kt = p >> 1, half = p & 1;
    aoff_lds[i] = ((kt * FM + row / 16) * 16 + row % 16) * 32 + half * 16;
  }

  // This split's stages [sb, se).
  const int nsplit = gridDim.y, split = blockIdx.y;
  const int nst_all = (K + kW8StageK - 1) / kW8StageK;
  const int sb = int(int64_t(split) * nst_all / nsplit);
  const int se = int(int64_t(split + 1) * nst_all / nsplit);

  w8_u32x4 ra[PPT];
  // Clamped, unpredicated loads (a predicated load would make the commit wait
  // for the next stage's weights too); k past K selects zero afterwards.
  auto load_a = [&](int s) {
#pragma unroll
    for (int i = 0; i < PPT; ++i) {
      const int k = s * kW8StageK + ak[i];
      ra[i] = *reinterpret_cast<const w8_u32x4*>(arow[i] + min(k, K - 8));
    }
  };
  auto store_a = [&](int buf, int s) {
#pragma unroll
    for (int i = 0; i < PPT; ++i) {
      const bool in = s * kW8StageK + ak[i] < K;
      const w8_u32x4 z = {0u, 0u, 0u, 0u};
      *reinterpret_cast<w8_u32x4*>(&s_a[buf][aoff_lds[i]]) = in ? ra[i] : z;
    }
  };
  auto load_w = [&](w8_u32x4 (&dw)[kTiles], uint32_t& dsc, int s) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int k = min(s * kW8StageK + 16 * j, K - 16);
      dw[j] = __builtin_nontemporal_load(reinterpret_cast<const w8_u32x4*>(wrow + k));
    }
    if constexpr (!PERCH) dsc = srow[s];
  };

  f32x8 accf[FM];
#pragma unroll
  for (int f = 0; f < FM; ++f) accf[f] = f32x8{};

  auto compute = [&](const w8_u32x4 (&wc)[kTiles], uint32_t sc, int buf) {
    const uint8_t* sa = s_a[buf];
    f32x8 accg[FM];
#pragma unroll
    for (int f = 0; f < FM; ++f) accg[f] = PERCH ? accf[f] : f32x8{};
#pragma unroll
    for (int kt = 0; kt < kTiles; ++kt) {
      const bf16x16 fb = w8_decode_tile(wc[kt]);
#pragma unroll
      for (int f = 0; f < FM; ++f) {
        const int off = (kt * FM + f) * 512 + lo * 32;
        const w8_u32x4 a0 = *reinterpret_cast<const w8_u32x4*>(sa + off);
        const w8_u32x4 a1 = *reinterpret_cast<const w8_u32x4*>(sa + off + 16);
        const w8_u32x8 av = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        accg[f] = wmma_bf16(__builtin_bit_cast(bf16x16, av), fb, accg[f]);
      }
    }
    if constexpr (PERCH) {
#pragma unroll
      for (int f = 0; f < FM; ++f) accf[f] = accg[f];
    } else {
      const float gscale = __uint_as_float(sc << 16);
#pragma unroll
      for (int f = 0; f < FM; ++f)
#pragma unroll
        for (int e = 0; e < 8; ++e) accf[f][e] = fmaf(gscale, accg[f][e], accf[f][e]);
    }
  };

  w8_u32x4 w0[kTiles], w1[kTiles];
  uint32_t s0 = 0, s1 = 0;
  int si = sb;
  load_a(si);
  load_w(w0, s0, si);
  store_a(0, si);
  barrier();
  int buf = 0;
  auto stage = [&](const w8_u32x4 (&wc)[kTiles], uint32_t sc, w8_u32x4 (&wn)[kTiles],
                   uint32_t& sn, bool last) {
    const int nx = last ? si : si + 1;
    // The next A chunk before the next stage's weights, so the LDS commit
    // does not wait for those. The last stage re-requests its own (unused).
    load_a(nx);
    __builtin_amdgcn_sched_barrier(0);
    load_w(wn, sn, nx);
    __builtin_amdgcn_sched_barrier(0);
    compute(wc, sc, buf);
    __builtin_amdgcn_sched_barrier(0);
    store_a(buf ^ 1, nx);
    barrier();
    buf ^= 1;
    si = nx;
  };
  const int nst = se - sb;
  int st = 0;
  for (; st + 2 <= nst; st += 2) {
    stage(w0, s0, w1, s1, false);
    stage(w1, s1, w0, s0, st + 2 == nst);
  }
  if (st < nst) stage(w0, s0, w1, s1, true);

  const int n = n0 + lo;
  const bool ncol = n < N;
  if (nsplit > 1) {
    float* part = ws + int64_t(split) * M * N;
#pragma unroll
    for (int f = 0; f < FM; ++f)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = 16 * f + 2 * e + hi;
        if (m < M && ncol) part[int64_t(m) * N + n] = accf[f][e];
      }
    __shared__ int s_last;
    __threadfence();
    strix::barrier();
    if (threadIdx.x == 0)
      s_last = __hip_atomic_fetch_add(counters + blockIdx.x, 1, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_AGENT) == nsplit - 1;
    strix::barrier();
    if (!s_last) return;
    __threadfence();
#pragma unroll
    for (int f = 0; f < FM; ++f)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = 16 * f + 2 * e + hi;
        if (m < M && ncol) {
          float v = 0.f;
          for (int j = 0; j < nsplit; ++j) {
            const float pj = j == split ? accf[f][e] : ws[(int64_t(j) * M + m) * N + n];
            v = j == 0 ? pj : v + pj;
          }
          accf[f][e] = v;
        }
      }
  }
  if (!ncol) return;
  const float cs = PERCH ? __uint_as_float(uint32_t(srow[0]) << 16) : 1.f;
  const float b = bias ? __uint_as_float(uint32_t(bias[n]) << 16) : 0.f;
#pragma unroll
  for (int f = 0; f < FM; ++f)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = 16 * f + 2 * e + hi;
      if (m < M) {
        const float y = PERCH ? fmaf(accf[f][e], cs, b) : accf[f][e] + b;
        c[int64_t(m) * ldc + n] = static_cast<uint16_t>(round_bf16_hi(y) >> 16);
      }
    }
}

#endif  // STRIX_W8ST_LEGACY

#if STRIX_W8ST_NT
  #define W8ST_WLOAD(p) __builtin_nontemporal_load(p)
#else
  #define W8ST_WLOAD(p) (*(p))
#endif

// v2. Workgroup: WV waves, wave w owns output columns n0 = (block * WV + w) *
// 16 .. + 16 and all M rows (the C layout as v1). A unit is KU stages of
// 128 k; the ring holds DEPTH units, loads DEPTH - 1 units ahead. Loads are
// clamped and unpredicated (a predicated load makes the waits that follow it
// cover later loads too): stages past the split re-read its last one, k past
// K selects zero activations.
template <int FM, bool PERCH, int WV, int KU, int DEPTH>
__global__ __launch_bounds__(WV * kWave) void w8a16_stream_v2_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a, const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ scales, const uint16_t* __restrict__ bias, int M, int N,
    int K, int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc, float* __restrict__ ws,
    int* __restrict__ counters) {
  constexpr int NT = WV * kWave;
  constexpr int kTiles = kW8StageK / 16;           // k-tiles per stage
  constexpr int A_STAGE = kTiles * FM * 512;       // [kt][f][row 16][32 B]
  constexpr int A_UNIT = KU * A_STAGE;
  constexpr int kPieces = KU * FM * 16 * (kW8StageK / 8);  // 16-byte A pieces per unit
  constexpr int PPT = kPieces / NT;
  static_assert(PPT * NT == kPieces, "staging");
  constexpr int LPU = 4 * KU;  // weight loads per lane per unit
  static_assert(DEPTH >= 2, "ring");

  __shared__ __attribute__((aligned(16))) uint8_t s_a[2][A_UNIT];

  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int lo = lane & 15, hi = lane >> 4;
  const bool upper = hi != 0;
  const int n0 = (blockIdx.x * WV + wave) * 16;
  // Columns past N read row N - 1 (valid memory) and are never stored.
  const int nrow = min(n0 + lo, N - 1);
  const uint8_t* wrow = w + int64_t(nrow) * ldw;
  const uint16_t* srow = scales + (PERCH ? int64_t(nrow) : int64_t(nrow) * lds_n);

  // Staging role: piece q = threadIdx.x + NT i holds k [8 p, 8 p + 8) of
  // stage q / (256 FM) of the unit for A row (q % (256 FM)) / 16, p = q % 16
  // (v1's layout per stage).
  const uint16_t* arow[PPT];
  int aoff_lds[PPT], ak[PPT];
#pragma unroll
  for (int i = 0; i < PPT; ++i) {
    const int q = threadIdx.x + i * NT;
    const int cs = q / (FM * 256), rq = q % (FM * 256);
    const int row = rq / 16, p = rq % 16;
    arow[i] = a + int64_t(min(row, M - 1)) * lda;
    ak[i] = cs * kW8StageK + 8 * p;
    const int kt = p >> 1, half = p & 1;
    aoff_lds[i] = cs * A_STAGE + ((kt * FM + row / 16) * 16 + row % 16) * 32 + half * 16;
  }

  // This split's stages [sb, se).
  const int nsplit = gridDim.y, split = blockIdx.y;
  const int nst_all = (K + kW8StageK - 1) / kW8StageK;
  const int sb = int(int64_t(split) * nst_all / nsplit);
  const int se = int(int64_t(split + 1) * nst_all / nsplit);
  const int nst = se - sb;

  w8_u32x4 ra[PPT];
  // The activations of the unit starting at stage s.
  auto load_a = [&](int s) {
#pragma unroll
    for (int i = 0; i < PPT; ++i) {
      const int k = s * kW8StageK + ak[i];
      ra[i] = *reinterpret_cast<const w8_u32x4*>(arow[i] + min(k, K - 8));
    }
  };
  auto store_a = [&](int buf, int s) {
#pragma unroll
    for (int i = 0; i < PPT; ++i) {
      const bool in = s * kW8StageK + ak[i] < K;
      const w8_u32x4 z = {0u, 0u, 0u, 0u};
      *reinterpret_cast<w8_u32x4*>(&s_a[buf][aoff_lds[i]]) = in ? ra[i] : z;
    }
  };
  // The weights (and group scales) of the unit starting at stage s: per
  // stage, load j holds the 16 bytes of k-tile 2 j + hi of row nrow (v1's
  // clamped address for that tile).
  auto load_unit = [&](w8_u32x4 (&dw)[LPU], uint32_t (&dsc)[KU], int s) {
#pragma unroll
    for (int t = 0; t < KU; ++t) {
      const int st = min(s + t, se - 1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int k = min(st * kW8StageK + 16 * (2 * j + hi), K - 16);
        dw[4 * t + j] = W8ST_WLOAD(reinterpret_cast<const w8_u32x4*>(wrow + k));
      }
      if constexpr (!PERCH) dsc[t] = srow[st];
    }
  };

  f32x8 accf[FM];
#pragma unroll
  for (int f = 0; f < FM; ++f) accf[f] = f32x8{};

  // Stage t of a unit: v1's compute, the B fragment of tile kt taken from the
  // lane that loaded it.
  auto compute = [&](const w8_u32x4 (&wc)[LPU], const uint32_t (&scv)[KU], int t,
                     const uint8_t* sa) {
    f32x8 accg[FM];
#pragma unroll
    for (int f = 0; f < FM; ++f) accg[f] = PERCH ? accf[f] : f32x8{};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const w8_u32x8 own = __builtin_bit_cast(w8_u32x8, w8_decode_tile(wc[4 * t + j]));
      w8_u32x8 ev, od;  // tiles 2 j (lower half's load) and 2 j + 1 (upper's)
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const uint32_t x = uint32_t(__builtin_amdgcn_permlanex16(
            int(own[d]), int(own[d]), permlane_identity_lo, permlane_identity_hi, false,
            false));
        ev[d] = upper ? x : own[d];
        od[d] = upper ? own[d] : x;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int kt = 2 * j + h;
        const bf16x16 fb = __builtin_bit_cast(bf16x16, h ? od : ev);
#pragma unroll
        for (int f = 0; f < FM; ++f) {
          const int off = (kt * FM + f) * 512 + lo * 32;
          const w8_u32x4 a0 = *reinterpret_cast<const w8_u32x4*>(sa + off);
          const w8_u32x4 a1 = *reinterpret_cast<const w8_u32x4*>(sa + off + 16);
          const w8_u32x8 av = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
          accg[f] = wmma_bf16(__builtin_bit_cast(bf16x16, av), fb, accg[f]);
        }
      }
    }
    if constexpr (PERCH) {
#pragma unroll
      for (int f = 0; f < FM; ++f) accf[f] = accg[f];
    } else {
      const float gscale = __uint_as_float(scv[t] << 16);
#pragma unroll
      for (int f = 0; f < FM; ++f)
#pragma unroll
        for (int e = 0; e < 8; ++e) accf[f][e] = fmaf(gscale, accg[f][e], accf[f][e]);
    }
  };

  w8_u32x4 wr[DEPTH][LPU];
  uint32_t sr[DEPTH][KU];
  // Unit 0's activations first, so their LDS commit does not wait for the
  // weights requested after them.
  load_a(sb);
  __builtin_amdgcn_sched_barrier(0);
#pragma unroll
  for (int d = 0; d + 1 < DEPTH; ++d) load_unit(wr[d], sr[d], sb + d * KU);
  __builtin_amdgcn_sched_barrier(0);
  store_a(0, sb);
  barrier();
  int buf = 0, r = 0;
  // Unit d of a cycle computes ring slot d and refills the slot computed
  // last. Whole cycles run with no exit inside, so every refill is used on
  // every path (by the next unit, the next cycle or the tail) and stays
  // where it is issued: an exit between a load and its use lets the compiler
  // sink the load to the use, which serializes the stream.
  const int ncyc = nst / (DEPTH * KU);
  for (int cyc = 0; cyc < ncyc; ++cyc) {
#pragma unroll
    for (int d = 0; d < DEPTH; ++d) {
      // The next unit's activations, then the weights DEPTH - 1 units ahead
      // (past the split both re-read, clamped, unused), then this unit.
      load_a(sb + r + KU);
      __builtin_amdgcn_sched_barrier(0);
      load_unit(wr[(d + DEPTH - 1) % DEPTH], sr[(d + DEPTH - 1) % DEPTH],
                sb + r + (DEPTH - 1) * KU);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int t = 0; t < KU; ++t) {
        compute(wr[d], sr[d], t, s_a[buf] + t * A_STAGE);
        __builtin_amdgcn_sched_barrier(0);
      }
      r += KU;
      store_a(buf ^ 1, sb + r);
      barrier();
      buf ^= 1;
    }
  }
  // The last nst % (DEPTH * KU) stages, from slot 0.
  if (r < nst) {
#pragma unroll
    for (int d = 0; d < DEPTH; ++d) {
      load_a(sb + r + KU);
      __builtin_amdgcn_sched_barrier(0);
      load_unit(wr[(d + DEPTH - 1) % DEPTH], sr[(d + DEPTH - 1) % DEPTH],
                sb + r + (DEPTH - 1) * KU);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int t = 0; t < KU; ++t) {
        compute(wr[d], sr[d], t, s_a[buf] + t * A_STAGE);
        __builtin_amdgcn_sched_barrier(0);
        if (++r == nst) goto done;
      }
      store_a(buf ^ 1, sb + r);
      barrier();
      buf ^= 1;
    }
  }
done:

  const int n = n0 + lo;
  const bool ncol = n < N;
  if (nsplit > 1) {
    float* part = ws + int64_t(split) * M * N;
#pragma unroll
    for (int f = 0; f < FM; ++f)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = 16 * f + 2 * e + hi;
        if (m < M && ncol) part[int64_t(m) * N + n] = accf[f][e];
      }
    __shared__ int s_last;
    __threadfence();
    strix::barrier();
    if (threadIdx.x == 0)
      s_last = __hip_atomic_fetch_add(counters + blockIdx.x, 1, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_AGENT) == nsplit - 1;
    strix::barrier();
    if (!s_last) return;
    __threadfence();
#pragma unroll
    for (int f = 0; f < FM; ++f)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = 16 * f + 2 * e + hi;
        if (m < M && ncol) {
          float v = 0.f;
          for (int j = 0; j < nsplit; ++j) {
            const float pj = j == split ? accf[f][e] : ws[(int64_t(j) * M + m) * N + n];
            v = j == 0 ? pj : v + pj;
          }
          accf[f][e] = v;
        }
      }
  }
  if (!ncol) return;
  const float cs = PERCH ? __uint_as_float(uint32_t(srow[0]) << 16) : 1.f;
  const float b = bias ? __uint_as_float(uint32_t(bias[n]) << 16) : 0.f;
#pragma unroll
  for (int f = 0; f < FM; ++f)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = 16 * f + 2 * e + hi;
      if (m < M) {
        const float y = PERCH ? fmaf(accf[f][e], cs, b) : accf[f][e] + b;
        c[int64_t(m) * ldc + n] = static_cast<uint16_t>(round_bf16_hi(y) >> 16);
      }
    }
}
#undef W8ST_WLOAD

struct W8stArgs {
  hipStream_t st;
  uint16_t* c;
  const uint16_t* a;
  const uint8_t* w;
  const uint16_t* s;
  const uint16_t* b;
  int M, N, K;
  int64_t lda, ldw, lds_n, ldc;
  float* ws;
  int* cnt;
};

#if STRIX_W8ST_LEGACY
template <int FM>
void w8_launch_v1(bool perch, dim3 grid, const W8stArgs& g) {
  if (perch)
    w8a16_stream_kernel<FM, true><<<grid, kW8Threads, 0, g.st>>>(
        g.c, g.a, g.w, g.s, g.b, g.M, g.N, g.K, g.lda, g.ldw, g.lds_n, g.ldc, g.ws, g.cnt);
  else
    w8a16_stream_kernel<FM, false><<<grid, kW8Threads, 0, g.st>>>(
        g.c, g.a, g.w, g.s, g.b, g.M, g.N, g.K, g.lda, g.ldw, g.lds_n, g.ldc, g.ws, g.cnt);
}
#endif

template <int FM>
void w8_launch_v2(bool perch, dim3 grid, const W8stArgs& g) {
  constexpr int WV = STRIX_W8ST_WV, KU = w8st_ku(FM), D = w8st_depth(FM);
  if (perch)
    w8a16_stream_v2_kernel<FM, true, WV, KU, D><<<grid, WV * kWave, 0, g.st>>>(
        g.c, g.a, g.w, g.s, g.b, g.M, g.N, g.K, g.lda, g.ldw, g.lds_n, g.ldc, g.ws, g.cnt);
  else
    w8a16_stream_v2_kernel<FM, false, WV, KU, D><<<grid, WV * kWave, 0, g.st>>>(
        g.c, g.a, g.w, g.s, g.b, g.M, g.N, g.K, g.lda, g.ldw, g.lds_n, g.ldc, g.ws, g.cnt);
}

}  // namespace

// x: [M, K] bf16, 1 <= M <= 64, rows 16-byte aligned; w: uint8 [N, K]
// (uint8b128), rows 16-byte aligned (padded strides are fine); scales: bf16
// [N, K / 128] (group_size 128, K % 128 == 0, row stride free) or [N]
// (group_size 0, K % 64 == 0); bias: bf16 [N] or none. Returns [M, N] bf16.
// cfg -1: default; bits 1-3: split-K count (0: pick; at most 4 and the stage
// count); bit 4: the v1 kernel, bit 5: v2 (bench sweeps; w8a16_stream_plan.h).
torch::Tensor w8a16_stream_gemm(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& scales,
                                const std::optional<torch::Tensor>& bias,
                                int64_t group_size, int64_t cfg) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bf16");
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "x must be [M, K] with 16-byte aligned rows");
  TORCH_CHECK(w.scalar_type() == at::kByte && w.dim() == 2 && w.stride(1) == 1 &&
                  w.stride(0) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "w must be uint8 [N, K] with 16-byte aligned rows");
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(m >= 1 && m <= kW8MaxRows, "w8a16_stream_gemm takes 1..", kW8MaxRows,
              " rows, got ", m);
  TORCH_CHECK(w.size(1) == k, "K mismatch");
  TORCH_CHECK(group_size == 0 || group_size == 128, "group_size must be 0 or 128");
  const bool perch = group_size == 0;
  TORCH_CHECK(perch ? k % 64 == 0 : k % kW8StageK == 0,
              perch ? "per channel: K % 64 == 0" : "group 128: K % 128 == 0");
  if (perch) {
    TORCH_CHECK(scales.scalar_type() == at::kBFloat16 && scales.numel() == n &&
                    scales.is_contiguous(),
                "per-channel scales must be contiguous bf16 [N]");
  } else {
    TORCH_CHECK(scales.scalar_type() == at::kBFloat16 && scales.dim() == 2 &&
                    scales.size(0) == n && scales.size(1) == k / 128 && scales.stride(1) == 1,
                "group scales must be bf16 [N, K / 128], contiguous along K");
  }
  if (bias) {
    TORCH_CHECK(bias->scalar_type() == at::kBFloat16 && bias->numel() == n &&
                    bias->is_contiguous(),
                "bias must be bf16 [N]");
  }
  TORCH_CHECK(n <= INT_MAX && k <= INT_MAX, "N, K overflow int");

  auto c = torch::empty({m, n}, x.options());
  if (n == 0) return c;
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  const int wgps = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const W8stPlan pl = w8st_plan(m, n, k, wgps, cfg);
  const dim3 grid{unsigned(pl.blocks), unsigned(pl.split), 1u};
  torch::Tensor ws, cnt;
  if (pl.split > 1) {
    ws = torch::empty({pl.split, m, n}, x.options().dtype(at::kFloat));
    cnt = torch::zeros({pl.blocks}, x.options().dtype(at::kInt));
  }
  const W8stArgs g{stream,
                   reinterpret_cast<uint16_t*>(c.data_ptr()),
                   reinterpret_cast<const uint16_t*>(x.data_ptr()),
                   w.data_ptr<uint8_t>(),
                   reinterpret_cast<const uint16_t*>(scales.data_ptr()),
                   bias ? reinterpret_cast<const uint16_t*>(bias->data_ptr()) : nullptr,
                   int(m), int(n), int(k),
                   x.stride(0), w.stride(0), perch ? 1 : scales.stride(0), c.stride(0),
                   pl.split > 1 ? ws.data_ptr<float>() : nullptr,
                   pl.split > 1 ? cnt.data_ptr<int>() : nullptr};
#if STRIX_W8ST_LEGACY
  #define STRIX_W8ST_V1(F) w8_launch_v1<F>(perch, grid, g)
#else
  #define STRIX_W8ST_V1(F) w8_launch_v2<F>(perch, grid, g)
#endif
#define STRIX_W8ST_FM(F)                \
  case F:                               \
    if (pl.v2)                          \
      w8_launch_v2<F>(perch, grid, g);  \
    else                                \
      STRIX_W8ST_V1(F);                 \
    break;
  switch (pl.fm) {
    STRIX_W8ST_FM(1)
    STRIX_W8ST_FM(2)
    STRIX_W8ST_FM(3)
    default:
    STRIX_W8ST_FM(4)
  }
#undef STRIX_W8ST_FM
#undef STRIX_W8ST_V1
  return c;
}

}  // namespace strix
