// SPDX-License-Identifier: GPL-3.0-only
// W4A16 GEMM for 1-64 activation rows (served for 15-64: the verify step of
// speculative decoding with several requests): C[M, N] = A[M, K] x W[N, K]^T,
// W symmetric int4 (uint4b8) in vLLM's RDNAHybridW4A16 layout (int8 [N, K/2]
// view of ExLlama-shuffled int32 words, k order 0 2 4 6 1 3 5 7 per nibble;
// rows may be padded), fp16/bf16 group scales [N, K / group] (group 32, 64 or
// 128) in the activation dtype. Activations stay fp16/bf16: no int8
// quantization, unlike w4a8_wmma_gemm, which ran these rows before.
//
// At these row counts the WMMA work per weight byte is still about the time
// it takes to read that byte, so the kernel is laid out like the skinny
// kernels (a weight stream) rather than like a prefill tile:
//  - a wave owns 16 weight rows (one WMMA n-fragment) for the whole of K and
//    reads them straight into registers, 256 k (128 B of a row) per stage,
//    with the next stage in flight across this stage's WMMAs (two register
//    buffers). Lanes l and l + 16 load the two 16-byte halves of a 32-byte
//    piece of the row, and one permlanex16 per word gives every lane the
//    whole piece (gfx11 WMMA wants the B operand in both 16-lane halves).
//    Weights never go through LDS, so there is no workgroup barrier between
//    a weight load and its use.
//  - every weight fragment is decoded once, in registers, and used for all
//    16 * FM activation rows (FM = 1..4 m-fragments).
//  - the 8 waves of a workgroup sit at the same K and share the activation
//    chunk, staged in LDS as WMMA A fragments (all M rows, double buffered,
//    one barrier per chunk; the next chunk's loads are issued before this
//    chunk's WMMAs).
//  - bf16: the weight is staged as the exact bf16 128 + q (0x4300 | q, one
//    and-or per pair) and the WMMA sums a * (128 + q) per group from an
//    accumulator that starts at -136 * sum(a) over the group (the row sums
//    come from the activation staging), then the group scale multiplies the
//    group sum into the fp32 accumulator: s * sum a (q - 8), the same
//    products as moe_gemm_w4a16's group-128 path, with fp32 sums. fp16:
//    exact (q - 8) from 1024 + q minus 1032 (as w4a16_skinny_gemm), no row
//    sums. Either way the dequantized-weight GEMM with fp32 accumulation;
//    only the summation order differs.
//  - cfg bit 0 off (default): workgroup b starts its K loop 7 * b stages in
//    and wraps (mxfp4_wmma_gemm's stagger), so the workgroups do not all read
//    the same columns of the weight matrix at the same time.
//  - split-K (grid.y = S > 1): split j sums stages [j * nst / S, (j + 1) *
//    nst / S) and writes fp32 partials; the workgroup that arrives last at its
//    column block's counter adds the S partials in split order (the same sum
//    whichever split finishes last) and writes the output. It is there for
//    balance: the work is N / 128 workgroups, and 42 of them (N = 5376) on
//    20 WGPs leave two WGPs with a third workgroup while the rest idle. cfg
//    bits 1-3 force S (bench sweeps); 0 picks it (pick_split).
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <algorithm>
#include <type_traits>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kWaves = 8;
constexpr int kThreads = kWaves * kWave;
constexpr int kStageK = 256;  // k per weight stage: 128 B of each row
constexpr int kMaxRows = 64;
constexpr int kStaggerStages = 7;
constexpr int kMaxSplit = 4;

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
typedef _Float16 h2 __attribute__((ext_vector_type(2)));

// Geometry for FM m-fragments (M <= 16 * FM).
template <int FM>
struct StreamTile {
  static constexpr int FMS = FM == 3 ? 4 : FM;  // staged fragments (16 * FMS rows)
  static constexpr int CPS = FMS == 4 ? 2 : 1;  // A chunks per weight stage
  static constexpr int KC = kStageK / CPS;      // k per A chunk
  static constexpr int KTC = KC / 16;           // k-tiles per A chunk
  static constexpr int ROWS = 16 * FMS;
  static constexpr int TPR = kThreads / ROWS;   // staging threads per A row
  static constexpr int PPT = KC / (8 * TPR);    // 16-byte A pieces per thread
  static constexpr int LSEG = PPT * 8;          // k per staging thread
  static constexpr int A_BYTES = KTC * FMS * 512;
  static_assert(TPR * ROWS == kThreads && PPT >= 1 && LSEG <= 32);
};

// LDS slot of row lo's 16 bytes in a 256-byte A half-fragment block. The XOR
// keeps the staging stores (lanes of one row at different k-tiles) off each
// other's banks; the fragment reads stay a permutation of one block.
template <int FMS>
__device__ __forceinline__ int a_slot(int lo, int kt) {
  const int s = FMS == 4 ? (kt << 1) : kt;
  return ((lo ^ s) & 15) << 4;
}

template <bool BF16>
__device__ __forceinline__ float h16_to_f32(uint32_t v) {
  if constexpr (BF16)
    return __uint_as_float(v << 16);
  else
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(v)));
}

template <bool BF16>
__device__ __forceinline__ uint16_t f32_to_h16(float x) {
  if constexpr (BF16)
    return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
  else
    return static_cast<uint16_t>(f16_bits(x));
}

// One 16-k tile of a weight row (two ExLlama words, natural k 0-7 then 8-15)
// -> the B fragment's 16 values in natural k order. Word h holds k = 8h + 2i
// at bits 4i and k = 8h + 2i + 1 at bits 16 + 4i, so pair i of word h is
// (word >> 4i) & 0x000F000F. bf16: 128 + q; fp16: q - 8.
template <bool BF16>
__device__ __forceinline__ bf16x16 decode_tile(uint32_t w0, uint32_t w1) {
  u32x8 o;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t wd = h ? w1 : w0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t t = (wd >> (4 * i)) & 0x000F000Fu;
      if constexpr (BF16) {
        o[4 * h + i] = t | 0x43004300u;
      } else {
        const h2 bias = {static_cast<_Float16>(1032.f), static_cast<_Float16>(1032.f)};
        o[4 * h + i] =
            __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, t | 0x64006400u) - bias);
      }
    }
  }
  return __builtin_bit_cast(bf16x16, o);
}

template <bool BF16>
__device__ __forceinline__ f32x8 wmma16(bf16x16 a, bf16x16 b, f32x8 c) {
  if constexpr (BF16)
    return wmma_bf16(a, b, c);
  else
    return wmma_f16(a, b, c);
}

// Workgroup: 8 waves, wave w owns output columns n0 = (block * 8 + w) * 16 ..
// + 16 and all M rows. Accumulator lane l, element e of m-fragment f holds
// C[16 f + 2 e + l / 16][n0 + l % 16] (the WMMA C layout).
// DUP (33-64 rows, where the register budget allows it, dup_ok): lanes l
// and l + 16 load the same 16 weight bytes, 8 loads a stage, instead of two
// halves swapped with permlanex16 (4 loads, 3 VALU per 16-k tile). Those rows
// are bound by issue slots, not by the weight stream.
template <bool BF16, int FM, int G, bool DUP>
__global__ __launch_bounds__(kThreads) void w4a16_stream_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ bias, int M, int N, int K, int stagger,
    int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc, float* __restrict__ ws,
    int* __restrict__ counters) {
  using T = StreamTile<FM>;
  constexpr int FMS = T::FMS, CPS = T::CPS, KC = T::KC, KTC = T::KTC;
  constexpr int TPR = T::TPR, PPT = T::PPT, LSEG = T::LSEG;
  constexpr int GPC = KC / G;       // groups per A chunk
  constexpr int GPS = kStageK / G;  // groups per weight stage
  constexpr int TPG = G / 16;       // k-tiles per group
  constexpr int RED = G / LSEG;     // staging lanes per group row sum
  constexpr int SW = GPS / 2;       // scale words per stage (bf16 pairs)
  constexpr int NW = DUP ? 8 : 4;   // 16-byte weight loads per stage
  static_assert(G == 32 || G == 64 || G == 128, "group 32, 64 or 128");
  static_assert(KC % G == 0 && G % LSEG == 0 && RED <= TPR && SW >= 1);
  // bf16 row sums, pre-multiplied by -136: [chunk buffer][group][fragment]
  // [row parity][8], i.e. the 8 C rows of a lane in accumulator order.
  constexpr float kBias = 136.f;

  __shared__ __attribute__((aligned(16))) uint8_t s_a[2][T::A_BYTES];
  __shared__ __attribute__((aligned(32))) float s_cin[2][BF16 ? GPC * FMS * 16 : 1];

  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int lo = lane & 15, hi = lane >> 4;
  const int n0 = (blockIdx.x * kWaves + wave) * 16;
  // Columns past N read row N - 1 (valid memory) and are never stored. No
  // load below is predicated: a load on one path only makes the compiler's
  // wait before the A commit a vmcnt(0), i.e. wait for the next stage's
  // weights too.
  const int nrow = min(n0 + lo, N - 1);
  const uint8_t* wrow = w + int64_t(nrow) * ldw + (DUP ? 0 : hi * 16);
  const uint16_t* srow = scales + int64_t(nrow) * lds_n;

  // Staging role: thread t stages k [fseg * LSEG, + LSEG) of A row frow of
  // each chunk. Rows past M stage row 0 again: a WMMA output row depends on
  // its own A row (and row sum) only, and rows past M are never stored.
  const int frow = threadIdx.x / TPR, fseg = threadIdx.x % TPR;
  const bool frow_ok = frow < M;  // else row 0, see above
  const uint16_t* arow = a + int64_t(frow_ok ? frow : 0) * lda + fseg * LSEG;
  const int ff = frow / 16, flo = frow % 16;

  // This split's stages [sb, se) (the whole K without split-K).
  const int nsplit = gridDim.y, split = blockIdx.y;
  const int nst_all = K / kStageK;
  const int sb = int(int64_t(split) * nst_all / nsplit);
  const int se = int(int64_t(split + 1) * nst_all / nsplit);
  const int nst = se - sb;
  int si = sb + (stagger ? int((int64_t(blockIdx.x) * kStaggerStages) % nst) : 0);

  u32x4 ra[PPT];
  auto load_a = [&](int kc) {
#pragma unroll
    for (int p = 0; p < PPT; ++p) ra[p] = *reinterpret_cast<const u32x4*>(arow + kc + 8 * p);
  };
  auto store_a = [&](int buf) {
#pragma unroll
    for (int p = 0; p < PPT; ++p) {
      const int kk = fseg * LSEG + 8 * p, kt = kk >> 4, half = (kk >> 3) & 1;
      const int off = ((kt * FMS + ff) * 2 + half) * 256 + a_slot<FMS>(flo, kt);
      *reinterpret_cast<u32x4*>(&s_a[buf][off]) = ra[p];
    }
    if constexpr (BF16) {
      // Plain fp32 adds of the two halves of each word. (v_dot2_f32_bf16
      // against bf16 ones is one instruction a word, but this compiler
      // miscompiles that chain here: it read the first word of the piece
      // four times and wrote the sum over a source word.)
      float rsum = 0.f;
#pragma unroll
      for (int p = 0; p < PPT; ++p)
#pragma unroll
        for (int d = 0; d < 4; ++d) rsum += bf16_lo(ra[p][d]) + bf16_hi(ra[p][d]);
      // A butterfly: every lane of the group ends with the same sum, so all
      // of them store it (same value, same address: no branch, see above).
#pragma unroll
      for (int x = 1; x < RED; x <<= 1) rsum += xor_shuffle_f32(rsum, x);
      const int jc = fseg * LSEG / G;
      s_cin[buf][((jc * FMS + ff) * 2 + (frow & 1)) * 8 + (flo >> 1)] = -kBias * rsum;
    }
  };

  // A stage's weights and its group scales, requested together (loads
  // complete in issue order).
  auto load_w = [&](u32x4 (&dw)[NW], uint32_t (&ds)[SW], int k0) {
    const uint8_t* p = wrow + (k0 >> 1);
#pragma unroll
    for (int j = 0; j < NW; ++j)
      dw[j] = __builtin_nontemporal_load(
          reinterpret_cast<const u32x4*>(p + (DUP ? 16 : 32) * j));
    const uint16_t* sp = srow + k0 / G;
    if constexpr (SW == 4) {
      const u32x4 v = *reinterpret_cast<const u32x4*>(sp);
      ds[0] = v.x, ds[1] = v.y, ds[2] = v.z, ds[3] = v.w;
    } else if constexpr (SW == 2) {
      const uint2 v = *reinterpret_cast<const uint2*>(sp);
      ds[0] = v.x, ds[1] = v.y;
    } else {
      ds[0] = *reinterpret_cast<const uint32_t*>(sp);
    }
  };

  f32x8 accf[FM];
#pragma unroll
  for (int f = 0; f < FM; ++f) accf[f] = f32x8{};

  // Chunk CC of a stage: k-tiles [CC * KTC, + KTC) of the weight registers
  // wc, A from LDS buffer buf. CC is a compile-time constant, so every
  // register array index below is one too.
  auto compute = [&](auto cc_t, const u32x4 (&wc)[NW], const uint32_t (&sc)[SW], int buf) {
    constexpr int cc = decltype(cc_t)::value;
    const uint8_t* sa = s_a[buf];
    u32x4 pq[4][2];  // per weight load j: tiles 4j, 4j + 1 | 4j + 2, 4j + 3
#pragma unroll
    for (int jc = 0; jc < GPC; ++jc) {
      f32x8 accg[FM];
#pragma unroll
      for (int f = 0; f < FM; ++f) {
        if constexpr (BF16)
          accg[f] = *reinterpret_cast<const f32x8*>(&s_cin[buf][((jc * FMS + f) * 2 + hi) * 8]);
        else
          accg[f] = f32x8{};
      }
#pragma unroll
      for (int tt = 0; tt < TPG; ++tt) {
        const int ktc = jc * TPG + tt, kts = cc * KTC + ktc;
        const int j = kts >> 2, r = kts & 3;
        if (!DUP && r == 0) {
          // Lane l < 16 loaded tiles 4j, 4j + 1 of its row, lane l + 16 the
          // next two: swap halves, then each lane picks by its half.
#pragma unroll
          for (int d = 0; d < 4; ++d) {
            const uint32_t x = wc[j][d];
            const uint32_t y = static_cast<uint32_t>(xor_shuffle_b32(static_cast<int>(x), 16));
            pq[j][0][d] = hi ? y : x;
            pq[j][1][d] = hi ? x : y;
          }
        }
        const u32x4& src = DUP ? wc[kts >> 1] : pq[j][r >> 1];
        const bf16x16 fb = decode_tile<BF16>(src[2 * (r & 1)], src[2 * (r & 1) + 1]);
        const int slot = a_slot<FMS>(lo, ktc);
#pragma unroll
        for (int f = 0; f < FM; ++f) {
          const int off = (ktc * FMS + f) * 512 + slot;
          const u32x4 a0 = *reinterpret_cast<const u32x4*>(sa + off);
          const u32x4 a1 = *reinterpret_cast<const u32x4*>(sa + off + 256);
          const u32x8 av = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
          accg[f] = wmma16<BF16>(__builtin_bit_cast(bf16x16, av), fb, accg[f]);
        }
      }
      const int gs = cc * GPC + jc;  // group within the stage
      const uint32_t sw = sc[gs >> 1];
      const float gscale = h16_to_f32<BF16>((gs & 1) ? (sw >> 16) : (sw & 0xffffu));
#pragma unroll
      for (int f = 0; f < FM; ++f)
#pragma unroll
        for (int e = 0; e < 8; ++e) accf[f][e] = fmaf(gscale, accg[f][e], accf[f][e]);
    }
  };

  // Two weight buffers used in turn (no copy between them: a register copy
  // at the end of a stage makes the wave wait for the next stage's weights
  // before the barrier instead of at their first use).
  u32x4 w0[NW], w1[NW];
  uint32_t s0[SW], s1[SW];
  load_a(si * kStageK);
  load_w(w0, s0, si * kStageK);
  store_a(0);
  barrier();
  int buf = 0;
  auto stage = [&](const u32x4 (&wc)[NW], const uint32_t (&sc)[SW], u32x4 (&wn)[NW],
                   uint32_t (&sn_)[SW], bool last) {
    const int sn = si + 1 == se ? sb : si + 1;
    auto chunk = [&](auto cc_t) {
      constexpr int cc = decltype(cc_t)::value;
      // The next A chunk is requested before the next stage's weights, so
      // waiting for it at the LDS commit does not wait for those. After the
      // last chunk this stages the first one again into a buffer nobody
      // reads (unconditional, see above).
      load_a(cc + 1 < CPS ? si * kStageK + (cc + 1) * KC : sn * kStageK);
      __builtin_amdgcn_sched_barrier(0);
      // The last stage re-requests its own weights (cache hits, never used).
      if constexpr (cc == 0) load_w(wn, sn_, (last ? si : sn) * kStageK);
      __builtin_amdgcn_sched_barrier(0);
      compute(cc_t, wc, sc, buf);
      __builtin_amdgcn_sched_barrier(0);
      store_a(buf ^ 1);
      barrier();
      buf ^= 1;
    };
    chunk(std::integral_constant<int, 0>{});
    if constexpr (CPS == 2) chunk(std::integral_constant<int, 1>{});
    si = sn;
  };
  int st = 0;
  for (; st + 2 <= nst; st += 2) {
    stage(w0, s0, w1, s1, false);
    stage(w1, s1, w0, s0, st + 2 == nst);
  }
  if (st < nst) stage(w0, s0, w1, s1, true);

  const int n = n0 + lo;
  const bool ncol = n < N;
  if (nsplit > 1) {
    // Partials out, then one counter per column block: the release fence
    // makes every thread's partials visible before thread 0 counts this
    // split, and the last split's acquire fence before it reads the others.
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
          // Split order, own partial from registers (the same value).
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
  const float b = bias ? h16_to_f32<BF16>(bias[n]) : 0.f;
#pragma unroll
  for (int f = 0; f < FM; ++f)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = 16 * f + 2 * e + hi;
      if (m < M) c[int64_t(m) * ldc + n] = f32_to_h16<BF16>(accf[f][e] + b);
    }
}

// Where duplicate weight loads fit the registers without spilling (FM 4 at
// group 32 / 64 does not).
constexpr bool dup_ok(int fm, int g) { return fm == 3 || (fm == 4 && g == 128); }

template <bool BF16, int FM>
void launch_group(int group, bool dup, dim3 grid, hipStream_t st, uint16_t* c,
                  const uint16_t* a, const uint8_t* w, const uint16_t* s,
                  const uint16_t* b, int M, int N, int K, int stagger, int64_t lda,
                  int64_t ldw, int64_t lds_n, int64_t ldc, float* ws, int* cnt) {
#define STRIX_W4ST(GG)                                                          \
  do {                                                                          \
    if (dup && dup_ok(FM, GG))                                                  \
      w4a16_stream_kernel<BF16, FM, GG, dup_ok(FM, GG)>                         \
          <<<grid, kThreads, 0, st>>>(c, a, w, s, b, M, N, K, stagger, lda,     \
                                      ldw, lds_n, ldc, ws, cnt);                \
    else                                                                        \
      w4a16_stream_kernel<BF16, FM, GG, false><<<grid, kThreads, 0, st>>>(      \
          c, a, w, s, b, M, N, K, stagger, lda, ldw, lds_n, ldc, ws, cnt);      \
  } while (0)
  if (group == 32) STRIX_W4ST(32);
  else if (group == 64) STRIX_W4ST(64);
  else STRIX_W4ST(128);
#undef STRIX_W4ST
}

template <bool BF16>
void launch_rows(int fm, int group, bool dup, dim3 grid, hipStream_t st, uint16_t* c,
                 const uint16_t* a, const uint8_t* w, const uint16_t* s,
                 const uint16_t* b, int M, int N, int K, int stagger, int64_t lda,
                 int64_t ldw, int64_t lds_n, int64_t ldc, float* ws, int* cnt) {
#define STRIX_W4ST_FM(F)                                                        \
  launch_group<BF16, F>(group, dup, grid, st, c, a, w, s, b, M, N, K, stagger, lda, \
                        ldw, lds_n, ldc, ws, cnt)
  switch (fm) {
    case 1: STRIX_W4ST_FM(1); return;
    case 2: STRIX_W4ST_FM(2); return;
    case 3: STRIX_W4ST_FM(3); return;
    default: STRIX_W4ST_FM(4); return;
  }
#undef STRIX_W4ST_FM
}

// Split-K count for `blocks` column blocks of `nst` stages on `wgps` WGPs:
// the smallest S (<= 4, >= 4 stages per split) whose blocks * S fill the
// WGPs to 90 % (blocks * S / wgps over its ceiling), else the best such
// fill, ties to more splits (more waves for a small grid).
int pick_split(int64_t blocks, int nst, int wgps) {
  int best = 1;
  int64_t best_num = 0, best_den = 1;  // fill = num / den
  for (int sp = 1; sp <= kMaxSplit; ++sp) {
    if (sp > 1 && nst < 4 * sp) break;
    const int64_t work = blocks * sp;
    const int64_t den = (work + wgps - 1) / wgps * wgps;
    if (10 * work >= 9 * den) return sp;
    if (work * best_den >= best_num * den) best = sp, best_num = work, best_den = den;
  }
  return best;
}

}  // namespace

// x: [M, K] fp16/bf16, 1 <= M <= 64, rows 16-byte aligned, K % 256 == 0;
// w: int8 [N, K/2] view of vLLM's skinny int4 layout, rows 16-byte aligned
// (padded strides are fine); scales: [N, K / group] in x's dtype, group 32,
// 64 or 128, contiguous along K with a row stride that is a multiple of
// 256 / group (true for every contiguous [N, K / group]); bias: [N] in x's
// dtype or none. Returns [M, N] in x's dtype. cfg -1: default; bit 0: no K
// stagger between workgroups; bits 1-3: split-K count (0: pick_split; at most
// 4 and the stage count); bit 4: the permlanex16 weight exchange at 33-64
// rows instead of duplicate loads (bench sweeps).
torch::Tensor w4a16_stream_gemm(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& scales,
                                const std::optional<torch::Tensor>& bias,
                                int64_t group_size, int64_t cfg) {
  const auto dt = x.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kHalf, "x must be fp16 or bf16");
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "x must be [M, K] with 16-byte aligned rows");
  TORCH_CHECK(w.scalar_type() == at::kChar && w.dim() == 2 && w.stride(1) == 1 &&
                  w.stride(0) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "w must be int8 [N, K/2] with 16-byte aligned rows");
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(m >= 1 && m <= kMaxRows, "w4a16_stream_gemm takes 1..", kMaxRows,
              " rows, got ", m);
  TORCH_CHECK(w.size(1) * 2 == k && k % kStageK == 0, "K mismatch or K % ", kStageK);
  TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
              "group_size must be 32, 64 or 128");
  const int64_t gps = kStageK / group_size;  // scales per stage and row
  TORCH_CHECK(scales.scalar_type() == dt && scales.dim() == 2 && scales.size(0) == n &&
                  scales.size(1) == k / group_size && scales.stride(1) == 1 &&
                  scales.stride(0) % gps == 0 &&
                  reinterpret_cast<uintptr_t>(scales.data_ptr()) % (2 * gps) == 0,
              "scales must be [N, K / group] in x's dtype, rows aligned to ",
              2 * gps, " bytes");
  if (bias) TORCH_CHECK(bias->scalar_type() == dt && bias->numel() == n &&
                            bias->is_contiguous(), "bias must be [N] in x's dtype");
  TORCH_CHECK(n <= INT_MAX && k <= INT_MAX, "N, K overflow int");

  auto c = torch::empty({m, n}, x.options());
  if (n == 0) return c;
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  const int fm = int((m + 15) / 16);
  const int stagger = (cfg >= 0 && (cfg & 1)) ? 0 : 1;
  const bool dup = !(cfg >= 0 && (cfg & 16));
  const int64_t blocks = (n + kWaves * 16 - 1) / (kWaves * 16);
  const int nst = int(k / kStageK);
  const int forced = cfg >= 0 ? int((cfg >> 1) & 7) : 0;
  const int wgps = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int nsplit = forced ? std::min({forced, kMaxSplit, nst})
                            : pick_split(blocks, nst, wgps);
  const dim3 grid{unsigned(blocks), unsigned(nsplit), 1u};
  torch::Tensor ws, cnt;
  if (nsplit > 1) {
    ws = torch::empty({nsplit, m, n}, x.options().dtype(at::kFloat));
    cnt = torch::zeros({blocks}, x.options().dtype(at::kInt));
  }
  float* wsp = nsplit > 1 ? ws.data_ptr<float>() : nullptr;
  int* cntp = nsplit > 1 ? cnt.data_ptr<int>() : nullptr;

  auto* cp = reinterpret_cast<uint16_t*>(c.data_ptr());
  const auto* ap = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const auto* sp = reinterpret_cast<const uint16_t*>(scales.data_ptr());
  const auto* bp = bias ? reinterpret_cast<const uint16_t*>(bias->data_ptr()) : nullptr;
  if (dt == at::kBFloat16)
    launch_rows<true>(fm, int(group_size), dup, grid, stream, cp, ap, wp, sp, bp, int(m),
                      int(n), int(k), stagger, x.stride(0), w.stride(0),
                      scales.stride(0), c.stride(0), wsp, cntp);
  else
    launch_rows<false>(fm, int(group_size), dup, grid, stream, cp, ap, wp, sp, bp, int(m),
                       int(n), int(k), stagger, x.stride(0), w.stride(0),
                       scales.stride(0), c.stride(0), wsp, cntp);
  return c;
}

}  // namespace strix
