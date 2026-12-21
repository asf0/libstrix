// SPDX-License-Identifier: GPL-3.0-only
// FP8 (float8_e4m3fn) skinny GEMM for 1-16 activation rows: decode and
// speculative verify on block-scaled (128 x 128) or per-channel checkpoints.
// C[M, N] = A[M, K] x W[N, K]^T, W one e4m3 byte per weight (rows may be
// padded), activations kept in their own dtype: fp16 staged and dotted as
// fp16, bf16 staged and dotted as bf16 (v_dot2_f32_bf16), so an activation
// past the fp16 range stays exact.
//
// The arithmetic is the one of the original skinny kernel (the FP8 variant of
// w8a16_skinny_gemm.hip's wvSplitK_int8_hf_sml_, which this replaced): lane l
// of a wave owns k = 16 l + 512 j, j = 0, 1, ...; each 16-k slice decodes to
// lanes of value / 2^8 (shifts and masks, exact), its eight v_dot2
// results (each from a zero accumulator) are summed in order, the slice sum
// is scaled by its 128-k block scale times 2^8 and added to the lane's fp32
// sum in k order; per channel the scale is applied once at the end; the wave
// reduces with the same DPP tree and lane 31 writes. Every tile gives the
// same bits.
//
// What changed against the original is how the weight stream is organised:
//  - one workgroup per 8 x YT rows (non-persistent) instead of 64-row tiles
//    handed to 20 persistent workgroups, 5.2 rounds of them on Muse-Glimmer
//    down_proj (N = 6656), a sixth of the time with most of the GPU idle:
//    at one row that call went from 612 to 553 us (floor 547), and Muse
//    decode from 134.3 to 125.1 ms/step;
//  - every lane loads its 16 weight bytes per row with one 128-bit load, and
//    the next step's weights and scales are requested before this step's
//    dots (a second register buffer), so their latency overlaps the compute;
//  - block scales are read from the checkpoint's [ceil(N/128), K/128] table
//    (21 KB on a 27B linear, L2-resident) instead of a per-row expanded copy
//    that streamed 3 % more bytes than the weight;
//  - up to 16 rows (the original stops at 8), the activation rows staged in
//    LDS one K chunk at a time (at most 32 KiB, so several workgroups share
//    a WGP).
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>


#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kLaneK = 16;              // e4m3 bytes (= k) per lane per pass
constexpr int kPassK = kWave * kLaneK;  // 512 k per wave pass
constexpr int kPieces = kPassK / 8;     // 16-byte activation pieces per pass
constexpr int kWaves = 8;
constexpr int kThreads = kWaves * kWave;
constexpr int kMaxRows = 16;
constexpr float kFp8Rescale = 256.0f;

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// e4m3 byte pair -> fp16 pair of value / 2^8 (shifts and masks, exact).
__device__ __forceinline__ uint32_t fp8x2_bits(uint32_t qa) {
  return ((qa & 0x7Fu) << 7) | ((qa & 0x80u) << 8) | ((qa & 0x7F00u) << 15) |
         ((qa & 0x8000u) << 16);
}

__device__ __forceinline__ float dot2(uint32_t a, uint32_t w) {
  return __builtin_amdgcn_fdot2(*reinterpret_cast<const half2*>(&a),
                                *reinterpret_cast<const half2*>(&w), 0.0f, false);
}

// bf16 activations dot in bf16 (v_dot2_f32_bf16 on gfx11/gfx12): nothing of
// theirs rounds through fp16, so an activation past the fp16 range is exact.
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t w) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a),
                                         __builtin_bit_cast(bf16x2, w), 0.0f,
                                         false);
}

// e4m3 byte pair -> bf16 pair of value / 2^8. fp8x2_bits's fp16 pair is exact,
// and fp16 -> fp32 -> bf16 keeps it exact for every e4m3 value - three
// mantissa bits against bf16's seven, and the smallest (2^-17) is a normal
// bf16 - so the bf16 weight carries the value the fp16 one does and the same
// kFp8Rescale applies.
__device__ __forceinline__ uint32_t fp8x2_to_bf16(uint32_t qa) {
  const uint32_t h = fp8x2_bits(qa);
  const half lo = __ushort_as_half(static_cast<unsigned short>(h));
  const half hi = __ushort_as_half(static_cast<unsigned short>(h >> 16));
  return pack_bf16x2(__half2float(lo), __half2float(hi));
}

// The original's wave reduction; the total lands in lane 31.
__device__ __forceinline__ float reduce_dpp(float val) {
  val += __builtin_amdgcn_mov_dpp(val, 0x118, 0xf, 0xf, 1); /* shr8 */
  val += __builtin_amdgcn_mov_dpp(val, 0x114, 0xf, 0xf, 1); /* shr4 */
  val += __builtin_amdgcn_mov_dpp(val, 0x112, 0xf, 0xf, 1); /* shr2 */
  val += __builtin_amdgcn_mov_dpp(val, 0x111, 0xf, 0xf, 1); /* shr1 */
  val += __shfl_xor(val, 16);
  return val;
}

struct Args {
  uint16_t* c;
  const uint16_t* a;
  const uint8_t* w;
  const float* scales;
  const uint16_t* bias;
  int N, K, span;     // span: K chunk staged in LDS, a multiple of UNRL passes
  int s_shift;        // scale row = n >> s_shift (7: block table, 0: per row)
  int s_rs;           // scale row stride
  int block;          // 1: 128-k block scales, 0: one scale per output channel
  int bf16;           // activation dtype
  int64_t lda, ldw, ldc;
};

// Workgroup: kWaves waves, wave v owns rows n0 = (block * kWaves + v) * YT ..
// + YT. A step is UNRL passes. s_act holds the chunk [kb, kb + span) of all M
// rows in their own dtype: per row, per 512-k pass, 64 pieces of 16 B, piece
// p of lane l at p * 32 + l, so a lane's two reads of its 16 k hit
// consecutive banks.
template <int M, int YT, int UNRL>
__global__ __launch_bounds__(kThreads) void fp8_skinny_kernel(const Args g) {
  extern __shared__ u32x4 s_act[];
  constexpr int kStepK = kPassK * UNRL;
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int n0 = (blockIdx.x * kWaves + wave) * YT;
  const int K = g.K, N = g.N;
  const int ppr = g.span / 8;  // pieces per staged row

  // Rows past N read row N - 1 (valid memory) and are never stored.
  const uint8_t* wrow[YT];
  const float* srow[YT];
#pragma unroll
  for (int y = 0; y < YT; ++y) {
    const int n = min(n0 + y, N - 1);
    wrow[y] = g.w + int64_t(n) * g.ldw;
    srow[y] = g.scales + int64_t(n >> g.s_shift) * g.s_rs;
  }

  float acc[M][YT];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int y = 0; y < YT; ++y) acc[m][y] = 0.f;

  // A step's weights and block scales load together, one step ahead (loads
  // complete in issue order, so a scale fetched after the next step's
  // weights would make this step wait for those too), with no predicate: a
  // lane past K re-reads the row's last slice (its activations are zero in
  // LDS, so the slice adds 0), and the prefetch after the last step re-reads
  // that slice in every lane and is never used.
  const int smask = g.block ? -1 : 0;  // a select, not a branch around the load
  auto load = [&](u32x4 (&dst)[UNRL][YT], float (&dsc)[UNRL][YT], int ks) {
#pragma unroll
    for (int u = 0; u < UNRL; ++u) {
      const int k = min(ks + u * kPassK + lane * kLaneK, K - kLaneK);
#pragma unroll
      for (int y = 0; y < YT; ++y) {
        dst[u][y] = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(wrow[y] + k));
        dsc[u][y] = srow[y][(k >> 7) & smask];  // per channel: the row's scale
      }
    }
  };

  // Four pieces per thread in flight at a time (one load-convert-store at a
  // time waits out the L2 latency per piece).
  auto fill = [&](int kb) {
    constexpr int kBatch = 4;
    const int total = M * ppr;
#pragma unroll 1
    for (int i0 = threadIdx.x; i0 < total; i0 += kBatch * kThreads) {
      u32x4 v[kBatch];
#pragma unroll
      for (int j = 0; j < kBatch; ++j) {
        const int i = i0 + j * kThreads;
        const int m = i / ppr, r = i - m * ppr;
        // Slot p * 32 + l of a pass holds lane l's piece p: k = 16 l + 8 p.
        const int pass = r / kPieces, s = r % kPieces;
        const int k = kb + pass * kPassK + (s % kWave) * kLaneK + (s / kWave) * 8;
        v[j] = u32x4{0u, 0u, 0u, 0u};
        if (i < total && k < K)
          v[j] = *reinterpret_cast<const u32x4*>(g.a + int64_t(m) * g.lda + k);
      }
#pragma unroll
      for (int j = 0; j < kBatch; ++j) {
        const int i = i0 + j * kThreads;
        if (i >= total) break;
        s_act[i] = v[j];  // row m's slot r is m * ppr + r = i
      }
    }
  };

  auto compute = [&](const u32x4 (&src)[UNRL][YT], const float (&ssc)[UNRL][YT], int ks,
                     int kb) {
#pragma unroll
    for (int u = 0; u < UNRL; ++u) {
      const int kp = ks + u * kPassK;
      if (kp >= K) break;  // uniform: a whole pass past K
      uint32_t wv[YT][8];  // the weight slice as packed fp16 / bf16 pairs
#pragma unroll
      for (int y = 0; y < YT; ++y) {
        const uint32_t q[4] = {src[u][y].x, src[u][y].y, src[u][y].z, src[u][y].w};
        if (g.bf16) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            wv[y][2 * i] = fp8x2_to_bf16(q[i]);
            wv[y][2 * i + 1] = fp8x2_to_bf16(q[i] >> 16);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            wv[y][2 * i] = fp8x2_bits(q[i]);
            wv[y][2 * i + 1] = fp8x2_bits(q[i] >> 16);
          }
        }
      }
      const u32x4* ap = s_act + ((kp - kb) / kPassK) * kPieces + lane;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const u32x4 t0 = ap[m * ppr], t1 = ap[m * ppr + kWave];
        const uint32_t av[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w};
#pragma unroll
        for (int y = 0; y < YT; ++y) {
          float partial = 0;
          if (g.bf16) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              partial += dot2_bf16(av[2 * i], wv[y][2 * i]);
              partial += dot2_bf16(av[2 * i + 1], wv[y][2 * i + 1]);
            }
          } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              partial += dot2(av[2 * i], wv[y][2 * i]);
              partial += dot2(av[2 * i + 1], wv[y][2 * i + 1]);
            }
          }
          if (g.block)
            acc[m][y] += partial * ssc[u][y] * kFp8Rescale;
          else
            acc[m][y] += partial;
        }
      }
    }
  };

  const int nsteps = (K + kStepK - 1) / kStepK;
  int kb = 0, next_fill = 0;
  // Software pipeline, one step per iteration: the next step's weights and
  // scales are requested before this step's dots and moved into place after
  // them. The loads are unconditional and used in the same iteration (a load
  // used on one path only is sunk below the dots by the compiler), and the
  // scheduling barriers keep them between the LDS refill and the dots.
  u32x4 cur[UNRL][YT], nxt[UNRL][YT];
  float csc[UNRL][YT], nsc[UNRL][YT];
  load(cur, csc, 0);
  for (int s = 0; s < nsteps; ++s) {
    const int ks = s * kStepK;
    if (ks == next_fill) {
      barrier();  // every wave is done with the previous chunk
      kb = ks;
      next_fill = ks + g.span;
      fill(kb);
      barrier();
    }
    __builtin_amdgcn_sched_barrier(0);
    load(nxt, nsc, ks + kStepK);
    __builtin_amdgcn_sched_barrier(0);
    compute(cur, csc, ks, kb);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int u = 0; u < UNRL; ++u)
#pragma unroll
      for (int y = 0; y < YT; ++y) cur[u][y] = nxt[u][y], csc[u][y] = nsc[u][y];
  }

#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int y = 0; y < YT; ++y) acc[m][y] = reduce_dpp(acc[m][y]);
  if (lane != kWave - 1) return;
#pragma unroll
  for (int y = 0; y < YT; ++y) {
    const int n = n0 + y;
    if (n >= N) break;
    const float sch = g.block ? 0.f : srow[y][0];
    float bv = 0.f;
    if (g.bias) {
      const uint16_t b = g.bias[n];
      bv = g.bf16 ? __uint_as_float(uint32_t(b) << 16) : __half2float(__ushort_as_half(b));
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float v = acc[m][y];
      if (!g.block) v *= sch * kFp8Rescale;
      if (g.bias) v += bv;
      g.c[int64_t(m) * g.ldc + n] =
          g.bf16 ? __bfloat16_as_ushort(__float2bfloat16(v)) : __half_as_ushort(__float2half(v));
    }
  }
}

// Tile configs: cfg 1..12 = (YT, UNRL, LDS cap).
constexpr int kYt[3] = {1, 2, 4};
constexpr int kUnrl[2] = {1, 2};
constexpr int kNumCfgs = 12;
struct Tile {
  int yt, unrl, cap;
};
inline Tile tile_of(int cfg) {
  const int i = cfg - 1;
  return {kYt[i % 3], kUnrl[(i / 3) % 2], (i / 6) ? 64 * 1024 : 32 * 1024};
}

// YT = 4 spills registers from 13 rows (from 12 with UNRL 2); those tiles
// run at YT = 2 instead and are not built.
constexpr bool yt4_ok(int m, int unrl) { return unrl == 1 ? m <= 12 : m <= 11; }

inline Tile fix_tile(int64_t m, Tile t) {
  if (t.yt == 4 && !yt4_ok(int(m), t.unrl)) t.yt = 2;
  return t;
}

template <int M>
const void* kernel_m(int yt, int unrl) {
  if (unrl == 1) {
    if (yt == 1) return reinterpret_cast<const void*>(&fp8_skinny_kernel<M, 1, 1>);
    if (yt == 2) return reinterpret_cast<const void*>(&fp8_skinny_kernel<M, 2, 1>);
    if constexpr (yt4_ok(M, 1))
      return reinterpret_cast<const void*>(&fp8_skinny_kernel<M, 4, 1>);
    return nullptr;
  }
  if (yt == 1) return reinterpret_cast<const void*>(&fp8_skinny_kernel<M, 1, 2>);
  if (yt == 2) return reinterpret_cast<const void*>(&fp8_skinny_kernel<M, 2, 2>);
  if constexpr (yt4_ok(M, 2))
    return reinterpret_cast<const void*>(&fp8_skinny_kernel<M, 4, 2>);
  return nullptr;
}

const void* kernel_ptr(int m, int yt, int unrl) {
  switch (m) {
#define STRIX_FP8S(MM) \
  case MM:             \
    return kernel_m<MM>(yt, unrl);
    STRIX_FP8S(1) STRIX_FP8S(2) STRIX_FP8S(3) STRIX_FP8S(4)
    STRIX_FP8S(5) STRIX_FP8S(6) STRIX_FP8S(7) STRIX_FP8S(8)
    STRIX_FP8S(9) STRIX_FP8S(10) STRIX_FP8S(11) STRIX_FP8S(12)
    STRIX_FP8S(13) STRIX_FP8S(14) STRIX_FP8S(15) STRIX_FP8S(16)
#undef STRIX_FP8S
  }
  return nullptr;
}

// K chunk: as many UNRL-pass steps of all M rows as fit the cap, spread
// evenly over the chunks so the last one is not a stub.
inline int span_of(int64_t m, int64_t k, const Tile& t) {
  const int64_t step = int64_t(kPassK) * t.unrl;
  const int64_t max_steps = std::max<int64_t>(1, t.cap / (m * step * 2));
  const int64_t steps = (k + step - 1) / step;
  const int64_t chunks = (steps + max_steps - 1) / max_steps;
  return int((steps + chunks - 1) / chunks * step);
}

// Tile when the caller passes cfg -1 (the plugin passes its measured
// per-shape choice, strix_vllm/fp8.py SKINNY_TABLE, and -1 only for other
// shapes). By rows, the tile that won most often over the 26 shapes
// bench/kernels/fp8_skinny.py times: one row per wave to 4 rows,
// two to 8, four to 12, two above (YT 4 spills there). It comes within
// 1.2 % of each shape's best tile on average (12 % at worst) where the
// skinny kernel is the faster path.
inline int auto_cfg(int64_t m) {
  if (m <= 4) return 1;   // YT 1, UNRL 1, 32 KiB
  if (m <= 8) return 2;   // YT 2
  if (m <= 12) return 3;  // YT 4
  return 2;
}

}  // namespace

// in_a: float8_e4m3fn [N, K] (row stride a multiple of 16 bytes; rows may be
// padded), in_b: [M, K] fp16/bf16, 1 <= M <= 16, K % 16 == 0. in_scale:
// fp32 block scales [ceil(N/128), K/128] (or the row-expanded [N, K/128]),
// or per-channel [N]. Returns [M, N] in in_b's dtype. cfg -1 picks the tile
// by rows (auto_cfg), 1..12 pin (YT, UNRL, LDS cap) = ({1, 2, 4}, {1, 2},
// {32, 64} KiB), YT fastest (YT 4 runs as 2 from 13 rows, from 12 with
// UNRL 2).
torch::Tensor fp8_skinny_gemm(const at::Tensor& in_a, const at::Tensor& in_b,
                              const at::Tensor& in_scale,
                              const std::optional<at::Tensor>& in_bias,
                              const int64_t CuCount, const int64_t cfg) {
  TORCH_CHECK(cfg == -1 || (cfg >= 1 && cfg <= kNumCfgs), "fp8_skinny_gemm: cfg -1 or 1..",
              kNumCfgs, ", got ", cfg);
  const auto dt = in_b.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kHalf, "activation must be fp16 or bf16");
  TORCH_CHECK(in_a.scalar_type() == at::kFloat8_e4m3fn, "weights must be float8_e4m3fn");
  TORCH_CHECK(in_a.dim() == 2 && in_a.stride(1) == 1 && in_a.stride(0) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(in_a.data_ptr()) % 16 == 0,
              "weights must be [N, K] with 16-byte aligned rows");
  TORCH_CHECK(in_b.dim() == 2 && in_b.stride(1) == 1 && in_b.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(in_b.data_ptr()) % 16 == 0,
              "activation must be [M, K] with 16-byte aligned rows");
  const int64_t n = in_a.size(0), k = in_a.size(1), m = in_b.size(0);
  TORCH_CHECK(in_b.size(1) == k && k % kLaneK == 0, "K mismatch or K % 16");
  TORCH_CHECK(m >= 1 && m <= kMaxRows, "fp8_skinny_gemm takes 1..", kMaxRows, " rows, got ", m);
  TORCH_CHECK(in_scale.scalar_type() == at::kFloat, "scales must be float32");
  int block = 1, s_shift = 0;
  int64_t s_rs = 0;
  if (in_scale.dim() == 1) {
    TORCH_CHECK(in_scale.numel() == n && in_scale.stride(0) == 1,
                "per-channel scales must be [N] contiguous");
    block = 0;
    s_rs = 1;
  } else {
    TORCH_CHECK(in_scale.dim() == 2 && in_scale.stride(1) == 1 && k % 128 == 0 &&
                    in_scale.size(1) == k / 128,
                "block scales must be [ceil(N/128) or N, K/128], K % 128 == 0");
    if (in_scale.size(0) == n) {
      s_shift = 0;
    } else {
      TORCH_CHECK(in_scale.size(0) == (n + 127) / 128,
                  "block scales must have ceil(N/128) or N rows");
      s_shift = 7;
    }
    s_rs = in_scale.stride(0);
  }
  if (in_bias.has_value() && in_bias->numel() > 0)
    TORCH_CHECK(in_bias->scalar_type() == dt && in_bias->numel() == n &&
                    in_bias->is_contiguous(), "bias must be [N] in the activation dtype");
  TORCH_CHECK(n <= INT_MAX && k <= INT_MAX && s_rs <= INT_MAX, "N, K overflow int");

  auto out = torch::empty({m, n}, in_b.options());
  if (n == 0) return out;
  const c10::cuda::OptionalCUDAGuard device_guard(device_of(in_b));
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();

  const Tile t = fix_tile(m, tile_of(cfg == -1 ? auto_cfg(m) : int(cfg)));
  const int span = span_of(m, k, t);
  Args g;
  g.c = reinterpret_cast<uint16_t*>(out.data_ptr());
  g.a = reinterpret_cast<const uint16_t*>(in_b.data_ptr());
  g.w = reinterpret_cast<const uint8_t*>(in_a.data_ptr());
  g.scales = in_scale.data_ptr<float>();
  g.bias = (in_bias.has_value() && in_bias->numel() > 0)
               ? reinterpret_cast<const uint16_t*>(in_bias->data_ptr())
               : nullptr;
  g.N = int(n);
  g.K = int(k);
  g.span = span;
  g.s_shift = s_shift;
  g.s_rs = int(s_rs);
  g.block = block;
  g.bf16 = dt == at::kBFloat16;
  g.lda = in_b.stride(0);
  g.ldw = in_a.stride(0);
  g.ldc = out.stride(0);
  const dim3 grid(unsigned((n + kWaves * t.yt - 1) / (kWaves * t.yt)));
  const size_t lds = size_t(m) * span * 2;
  const void* fn = kernel_ptr(int(m), t.yt, t.unrl);
  TORCH_CHECK(fn != nullptr, "fp8_skinny_gemm: no kernel for M=", m, " YT=", t.yt);
  void* params[] = {&g};
  TORCH_CHECK(hipLaunchKernel(fn, grid, dim3(kThreads), params, lds, stream) == hipSuccess,
              "fp8_skinny_gemm launch failed");
  return out;
}

}  // namespace strix
