// SPDX-License-Identifier: GPL-3.0-only
// W4A16 skinny GEMM for 1-16 activation rows (decode and speculative verify):
// C[M, N] = A[M, K] x W[N, K]^T with W symmetric int4 (uint4b8) in vLLM's
// RDNAHybridW4A16 layout (int8 [N, K/2] view of ExLlama-shuffled int32 words,
// k order 0 2 4 6 1 3 5 7 per nibble; rows may be padded) and fp16/bf16 group
// scales [N, K / group] in the activation dtype. Activations stay fp16/bf16:
// no int8 quantization, unlike w4a8_wmma_gemm.
//
// At these row counts the GEMM is a weight stream (27B in_proj_qkv: 26 MB of
// int4 for 8 x 10240 outputs), so the kernel is built to read every weight
// byte once, for all rows, at full width:
//  - lanes run along K: each lane loads 16 contiguous weight bytes (32 k) of
//    a row per pass, a wave covers 1024 k of YT rows with fully coalesced
//    128-bit loads, and the next pass is requested before this one's dots
//    (a second register buffer), so its latency overlaps the compute.
//  - the activation rows are staged in LDS a K chunk at a time (all M rows,
//    at most 32 KiB, so several workgroups share a WGP) and read back
//    with conflict-free 128-bit loads; one fill serves the 8 x YT weight rows
//    of the workgroup.
//  - each 32-k slice decodes to exact (q - 8) values (fp16: 1024 + q from the
//    exponent trick minus 1032; bf16: sign-extended nibble -> fp32 -> high
//    half, exact for |v| <= 8), one v_dot2 per pair accumulates in fp32, and
//    the slice sum is scaled by its group scale (a 32-k slice never straddles
//    a group of 32, 64 or 128). The arithmetic is the dequantized-weight GEMM
//    with fp32 accumulation, only the summation order differs.
//  - after K, a reduce-scatter across the 32 lanes leaves each lane with
//    distinct outputs, so the M x YT sums cost ~4 VALU ops each instead of a
//    full butterfly per output.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kLaneK = 32;               // k per lane per pass (16 weight bytes)
constexpr int kPassK = kWave * kLaneK;   // k per wave pass
constexpr int kPieces = kPassK / 8;      // 16-byte activation pieces per pass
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

// One 32-k slice: four ExLlama words -> 16 pairs of exact (q - 8) values in
// natural k order. Word j holds k = 8j + 2i at bits 4i and k = 8j + 2i + 1 at
// bits 16 + 4i (i = 0..3), so pair i of word j is (bits 4i, bits 16 + 4i).
template <bool BF16>
__device__ __forceinline__ void unpack32(const u32x4 q, uint32_t (&o)[16]) {
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if constexpr (BF16) {
      // q ^ 8 is (q - 8) as a signed nibble; |q - 8| <= 8 is exact in bf16,
      // so the pair takes the high halves of the two fp32 values.
      const uint32_t x = w[j] ^ 0x88888888u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int lo = static_cast<int>(x << (28 - 4 * i)) >> 28;
        const int hi = static_cast<int>(x << (12 - 4 * i)) >> 28;
        o[4 * j + i] = __builtin_amdgcn_perm(__float_as_uint(static_cast<float>(hi)),
                                             __float_as_uint(static_cast<float>(lo)),
                                             0x07060302u);
      }
    } else {
      // 0x6400 | q is 1024 + q in fp16; subtracting 1032 leaves q - 8 exactly.
      const h2 bias = {static_cast<_Float16>(1032.f), static_cast<_Float16>(1032.f)};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t t = ((w[j] >> (4 * i)) & 0x000F000Fu) | 0x64006400u;
        o[4 * j + i] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, t) - bias);
      }
    }
  }
}

// Reduce-scatter of V (a power of two) per-lane partial sums over the 32
// lanes. Each stage halves the live count C: lanes with the stride bit set
// keep the upper half and add the partner's copy of it. Afterwards a lane
// holds max(V / 32, 1) totals, value j being original index base + j; once C
// is 1 the remaining strides are plain sums and only lanes with those bits
// clear write.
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

// Workgroup: kWaves waves, wave w owns rows n0 = (block * kWaves + w) * YT ..
// + YT. s_act holds the chunk [kb, kb + span) of all M rows: per row, per
// 1024-k pass, 128 pieces of 16 B stored piece-major (piece p of lane l at
// p * 32 + l), so a lane's four reads of its 32 k hit consecutive banks.
template <bool BF16, int M, int YT>
__global__ __launch_bounds__(kThreads) void w4a16_skinny_kernel(
    uint16_t* __restrict__ c, const uint16_t* __restrict__ a,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ bias, int N, int K, int span, int gshift,
    int sgs, int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc) {
  extern __shared__ u32x4 s_act[];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int n0 = (blockIdx.x * kWaves + wave) * YT;
  const int ppr = span / 8;  // pieces per staged row

  // Rows past N read row N - 1 (valid memory) and are never stored.
  const uint8_t* wrow[YT];
  const uint16_t* srow[YT];
#pragma unroll
  for (int y = 0; y < YT; ++y) {
    const int n = min(n0 + y, N - 1);
    wrow[y] = w + int64_t(n) * ldw;
    srow[y] = scales + int64_t(n) * lds_n;
  }

  // Padded to a power of two for the reduce-scatter; the pad stays zero.
  constexpr int V = pow2_ceil(M * YT);
  float acc[V];
#pragma unroll
  for (int i = 0; i < V; ++i) acc[i] = 0.f;

  // A pass's weights and its group scales are loaded together, one pass
  // ahead (loads complete in issue order, so a scale fetched after the next
  // pass's weights would make this pass wait for those too), with no
  // predicate: a lane past K re-reads the row's last slice and its scale (its
  // activations are zero in LDS, so the slice adds exactly 0; decoded weights
  // are always finite), and the prefetch after the last pass re-reads those
  // same 16 bytes in every lane and is never used.
  auto load = [&](u32x4 (&dst)[YT], uint32_t (&dsc)[YT], int kp) {
    const int k = min(kp + lane * kLaneK, K - kLaneK);
    const int sidx = (k >> gshift) * sgs;
#pragma unroll
    for (int y = 0; y < YT; ++y) {
      dst[y] = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(wrow[y] + (k >> 1)));
      dsc[y] = srow[y][sidx];
    }
  };

  auto fill = [&](int kb) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      for (int r = threadIdx.x; r < ppr; r += kThreads) {
        // LDS slot r of this row <- activation piece j: slot p * 32 + l of a
        // pass holds lane l's piece p, i.e. k = 32 l + 8 p.
        const int pass = r / kPieces, s = r % kPieces;
        const int k = kb + pass * kPassK + (s % kWave) * kLaneK + (s / kWave) * 8;
        u32x4 v = {0u, 0u, 0u, 0u};
        if (k < K) v = *reinterpret_cast<const u32x4*>(a + int64_t(m) * lda + k);
        s_act[m * ppr + r] = v;
      }
    }
  };

  auto compute = [&](const u32x4 (&src)[YT], const uint32_t (&ssc)[YT], int kp, int kb) {
    float sc[YT];
#pragma unroll
    for (int y = 0; y < YT; ++y) sc[y] = to_f32<BF16>(static_cast<uint16_t>(ssc[y]));
    uint32_t wv[YT][16];
#pragma unroll
    for (int y = 0; y < YT; ++y) unpack32<BF16>(src[y], wv[y]);
    const u32x4* ap = s_act + ((kp - kb) / kPassK) * kPieces + lane;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      uint32_t av[16];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const u32x4 t = ap[m * ppr + p * kWave];
        av[4 * p] = t.x, av[4 * p + 1] = t.y, av[4 * p + 2] = t.z, av[4 * p + 3] = t.w;
      }
#pragma unroll
      for (int y = 0; y < YT; ++y) {
        float s = 0.f;
#pragma unroll
        for (int d = 0; d < 16; ++d) s = dot2<BF16>(av[d], wv[y][d], s);
        acc[m * YT + y] = fmaf(sc[y], s, acc[m * YT + y]);
      }
    }
  };

  const int npass = (K + kPassK - 1) / kPassK;
  int kb = 0, next_fill = 0;
  auto refill = [&](int kp) {
    if (kp == next_fill) {
      barrier();  // every wave is done with the previous chunk
      kb = kp;
      next_fill = kp + span;
      fill(kb);
      barrier();
    }
  };
  // Software pipeline, one pass per iteration: the next pass's weights and
  // scales are requested before this pass's dots and moved into place after
  // them, so their latency overlaps the compute (and a chunk refill). The
  // loads are unconditional and used in the same iteration: a load used on
  // one path only is sunk below the dots by the compiler, and a loop body
  // holding two passes (two buffers, no copy) doubled the register pressure.
  // The scheduling barriers keep the loads between refill and dots.
  u32x4 cur[YT], nxt[YT];
  uint32_t csc[YT], nsc[YT];
  load(cur, csc, 0);
  for (int p = 0; p < npass; ++p) {
    const int kp = p * kPassK;
    refill(kp);
    __builtin_amdgcn_sched_barrier(0);
    load(nxt, nsc, kp + kPassK);
    __builtin_amdgcn_sched_barrier(0);
    compute(cur, csc, kp, kb);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int y = 0; y < YT; ++y) cur[y] = nxt[y], csc[y] = nsc[y];
  }

  int base = 0;
  bool writer = true;
  reduce_scatter<V>(acc, lane, base, writer);
  if (!writer) return;
  constexpr int R = V / kWave > 0 ? V / kWave : 1;
#pragma unroll
  for (int j = 0; j < R; ++j) {
    const int idx = base + j, m = idx / YT, n = n0 + idx % YT;
    if (idx < M * YT && n < N) {
      float v = acc[j];
      if (bias) v += to_f32<BF16>(bias[n]);
      c[int64_t(m) * ldc + n] = from_f32<BF16>(v);
    }
  }
}

template <bool BF16, int YT>
void launch_rows(int m, dim3 grid, size_t lds, hipStream_t st, uint16_t* c,
                 const uint16_t* a, const uint8_t* w, const uint16_t* s,
                 const uint16_t* b, int N, int K, int span, int gshift, int sgs,
                 int64_t lda, int64_t ldw, int64_t lds_n, int64_t ldc) {
#define STRIX_W4S(MM)                                                         \
  case MM:                                                                    \
    w4a16_skinny_kernel<BF16, MM, YT><<<grid, kThreads, lds, st>>>(           \
        c, a, w, s, b, N, K, span, gshift, sgs, lda, ldw, lds_n, ldc);        \
    return;
  switch (m) {
    STRIX_W4S(1) STRIX_W4S(2) STRIX_W4S(3) STRIX_W4S(4)
    STRIX_W4S(5) STRIX_W4S(6) STRIX_W4S(7) STRIX_W4S(8)
    STRIX_W4S(9) STRIX_W4S(10) STRIX_W4S(11) STRIX_W4S(12)
    STRIX_W4S(13) STRIX_W4S(14) STRIX_W4S(15) STRIX_W4S(16)
    default: TORCH_CHECK(false, "w4a16_skinny_gemm: M must be 1..16");
  }
#undef STRIX_W4S
}

}  // namespace

// x: [M, K] fp16/bf16, 1 <= M <= 16, rows 16-byte aligned, K % 32 == 0;
// w: int8 [N, K/2] view of vLLM's skinny int4 layout, rows 16-byte aligned
// (padded strides are fine); scales: [N, K / group] in x's dtype (any row
// stride), or [N] / [N, 1] per channel; group_size 32, 64 or 128 (ignored
// per channel); bias: [N] in x's dtype or none. Returns [M, N] in x's dtype.
// cfg -1 picks the tile; bench sweeps pass bit 0 = one row per wave instead
// of four, bit 1 = 64 KiB activation chunks instead of 32 KiB.
torch::Tensor w4a16_skinny_gemm(const torch::Tensor& x, const torch::Tensor& w,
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
  TORCH_CHECK(m >= 1 && m <= kMaxRows, "w4a16_skinny_gemm takes 1..", kMaxRows,
              " rows, got ", m);
  TORCH_CHECK(w.size(1) * 2 == k && k % kLaneK == 0, "K mismatch or K % 32");
  TORCH_CHECK(scales.scalar_type() == dt, "scales must have x's dtype");
  int gshift = 0, sgs = 0;
  if (scales.numel() == n) {
    TORCH_CHECK(scales.dim() == 1 || (scales.dim() == 2 && scales.size(1) == 1),
                "per-channel scales must be [N] or [N, 1]");
  } else {
    TORCH_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
                "group_size must be 32, 64 or 128");
    TORCH_CHECK(k % group_size == 0 && scales.dim() == 2 && scales.size(0) == n &&
                    scales.size(1) == k / group_size && scales.stride(1) == 1,
                "scales must be [N, K / group]");
    gshift = group_size == 32 ? 5 : group_size == 64 ? 6 : 7;
    sgs = 1;
  }
  if (bias) TORCH_CHECK(bias->scalar_type() == dt && bias->numel() == n &&
                            bias->is_contiguous(), "bias must be [N] in x's dtype");
  TORCH_CHECK(n <= INT_MAX && k <= INT_MAX, "N, K overflow int");

  auto c = torch::empty({m, n}, x.options());
  if (n == 0) return c;
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();

  // Tile: four rows per wave (32 per workgroup) unless that leaves fewer
  // workgroups than two per WGP; then one row per wave.
  const int wgps = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  bool one_row = (n + kWaves * 4 - 1) / (kWaves * 4) < 2 * wgps;
  int64_t cap = 32 * 1024;
  if (cfg >= 0) {
    one_row = cfg & 1;
    cap = (cfg & 2) ? 64 * 1024 : 32 * 1024;
  }
  const int yt = one_row ? 1 : 4;
  // K chunk: as many 1024-k passes of all M rows as fit the cap, spread
  // evenly over the chunks so the last one is not a stub.
  const int64_t max_passes = std::max<int64_t>(1, cap / (m * kPassK * 2));
  const int64_t passes = (k + kPassK - 1) / kPassK;
  const int64_t chunks = (passes + max_passes - 1) / max_passes;
  const int span = int((passes + chunks - 1) / chunks) * kPassK;
  const size_t lds = size_t(m) * span * 2;
  const dim3 grid(unsigned((n + kWaves * yt - 1) / (kWaves * yt)));

  auto* cp = reinterpret_cast<uint16_t*>(c.data_ptr());
  const auto* ap = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const auto* sp = reinterpret_cast<const uint16_t*>(scales.data_ptr());
  const auto* bp = bias ? reinterpret_cast<const uint16_t*>(bias->data_ptr()) : nullptr;
  const int64_t lds_n = scales.dim() == 2 ? scales.stride(0) : 1;
#define STRIX_W4S_LAUNCH(BF, YT)                                                  \
  launch_rows<BF, YT>(int(m), grid, lds, stream, cp, ap, wp, sp, bp, int(n),       \
                      int(k), span, gshift, sgs, x.stride(0), w.stride(0), lds_n, \
                      c.stride(0))
  if (dt == at::kBFloat16) {
    if (yt == 1) STRIX_W4S_LAUNCH(true, 1);
    else STRIX_W4S_LAUNCH(true, 4);
  } else {
    if (yt == 1) STRIX_W4S_LAUNCH(false, 1);
    else STRIX_W4S_LAUNCH(false, 4);
  }
#undef STRIX_W4S_LAUNCH
  return c;
}

}  // namespace strix
