// SPDX-License-Identifier: GPL-3.0-only
// fractional_q4 W4A8 native iu8-WMMA GEMM for prefill & larger verify batches
// on gfx1151 (separate TU from fdot2 kernels to avoid LLVM miscompiles).
//
// Weights: Meta Muse-Glimmer-1.5 packed int4 uint8 [N, K/2] (low nibble = even
// k, high nibble = odd k, group_size = 256) and group-major so_col int32
// [K/256, N] (low 16 bits = fp16 scale, high 16 bits = fp16 fractional offset).
// Activations: BF16 [M, K] dynamically quantized on the fly to signed int8
// [-127, 127] per (row, 256-group) with exact per-group int32 sum stored in
// tile order [G][t16][hi*8 + i] for coalesced 32-byte vector loads at fold.
//
// Math per output element (m, n):
//   out[m,n] = sum_g (sw[n,g] * sa[m,g]) * (sum_{k in g} a_q[m,k] * q[n,k]
//                                           + off[n,g] * sum_{k in g} a_q[m,k])
// Because q in [0, 15] is already non-negative signed int8, iu8 WMMA runs with
// aSign=true, bSign=true and ZERO ^0x80 XOR or per-step float ops. Each group
// spans 4 double-buffered BK=64 LDS chunks (16 x k=16 WMMAs per group fold).
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <hip/hip_fp16.h>
#include <torch/all.h>

#include <algorithm>
#include <climits>

#include "../strix_common.h"

namespace strix {
namespace fq4_w4a8 {

using v4i32 = int __attribute__((ext_vector_type(4)));
using v8i32 = int __attribute__((ext_vector_type(8)));
using v8f32 = float __attribute__((ext_vector_type(8)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr int kGroupK = 256;
constexpr int kBK = 64;
constexpr int kChunksPerGroup = kGroupK / kBK;  // 4
constexpr int kNT = kBK / 16;                   // 4 k-tiles of 16 per chunk

__device__ __forceinline__ float fp16_to_f32(uint16_t v) {
  return static_cast<float>(__builtin_bit_cast(_Float16, v));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float(uint32_t(v) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}

// 1 wave handles one (m, g) group of 256 BF16 elements (8 elems / lane).
// Writes a_q [M, K] (int8), sa_pg [G, t16, 16] (fp32), gs_pg [G, t16, 16] (fp32)
// in WMMA C row order: tile_off = ((m & 1) << 3) + ((m & 15) >> 1).
__global__ __launch_bounds__(256) void fq4_act_quant_i8_kernel(
    const uint16_t* __restrict__ x, signed char* __restrict__ a_q,
    float* __restrict__ sa_pg, float* __restrict__ gs_pg, int M, int K, int G,
    int t16, int64_t ldx) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int idx = blockIdx.x * 8 + wave;
  const int total = M * G;
  if (idx >= total) return;
  const int m = idx / G;
  const int g = idx - m * G;
  const int k0 = g * kGroupK + lane * 8;

  const u32x4 raw =
      *reinterpret_cast<const u32x4*>(x + int64_t(m) * ldx + k0);
  float vals[8];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    vals[2 * i] = bf16_lo(raw[i]);
    vals[2 * i + 1] = bf16_hi(raw[i]);
    amax = fmaxf(amax, fmaxf(fabsf(vals[2 * i]), fabsf(vals[2 * i + 1])));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, xor_shuffle_f32(amax, off));

  const float sa = amax > 0.f ? fmaxf(amax * (1.f / 127.f), 5.960464477539063e-8f) : 1.f;
  const float inv = amax > 0.f ? (1.f / sa) : 0.f;

  uint32_t out_w[2] = {0u, 0u};
  int gsum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int q = static_cast<int>(nearbyintf(vals[i] * inv));
    q = max(-127, min(127, q));
    gsum += q;
    const uint32_t ub = static_cast<uint32_t>(static_cast<uint8_t>(q));
    out_w[i >> 2] |= ub << ((i & 3) * 8);
  }
  uint2 pk{out_w[0], out_w[1]};
  *reinterpret_cast<uint2*>(a_q + int64_t(m) * K + k0) = pk;

#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    gsum += xor_shuffle_b32(gsum, off);

  if (lane == 0) {
    const int t = m >> 4;
    const int r = m & 15;
    const int pos = ((r & 1) << 3) + (r >> 1);
    const size_t soff = (size_t(g) * t16 + t) * 16 + pos;
    sa_pg[soff] = sa;
    gs_pg[soff] = static_cast<float>(gsum);
  }
}

// Per-256-group W4A8 iu8 WMMA GEMM:
// CTA tile BM = 16*BMF*WM rows x BN = 16*BNF*WN cols, BK = 64 (double buffered).
// Total LDS = 2 * 64 * (BM + BN) bytes (32 KiB at 128x128, 24 KiB at 64x128).
template <int BMF, int BNF, int WAVES, int WM, int SWZ, int MIN_CTA = 1>
__global__ __launch_bounds__(WAVES * 32, MIN_CTA) void fq4_w4a8_gemm_kernel(
    const signed char* __restrict__ A,    // [M, K] int8
    const uint8_t* __restrict__ B,        // [N, ldb] packed uint4 (low=even)
    const float* __restrict__ sa_pg,      // [G, t16, 16] fp32
    const float* __restrict__ gs_pg,      // [G, t16, 16] fp32
    const uint32_t* __restrict__ so_col,  // [G, N] packed (fp16 scale, fp16 off)
    const uint16_t* __restrict__ bias,    // [N] bf16 or null
    uint16_t* __restrict__ Cout,          // [M, N] bf16
    float* __restrict__ partials,         // [k_split, M, N] fp32 or null
    int M, int N, int K, int kper, int t16, int64_t ldb) {
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define __HIP__GFX115X__ 1
#endif

#if defined(__HIP__GFX115X__)
  static_assert(WAVES % WM == 0, "wave grid");
  constexpr int WN = WAVES / WM;
  constexpr int BM = 16 * BMF * WM;
  constexpr int BN = 16 * BNF * WN;
  constexpr int NBA = kNT * BMF * WM;
  constexpr int NBB = kNT * BNF * WN;
  constexpr int RA = (NBA + 2 * WAVES - 1) / (2 * WAVES);
  constexpr int RB = (NBB + 2 * WAVES - 1) / (2 * WAVES);
  constexpr bool kTA = (NBA % (2 * WAVES) == 0);
  constexpr bool kTB = (NBB % (2 * WAVES) == 0);

  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int lo = lane & 15, hi = lane >> 4;
  const int wm = wave / WN, wn = wave % WN;

  int bid_m = blockIdx.y, bid_n = blockIdx.x;
  if constexpr (SWZ > 0) {
    const int pid = blockIdx.x + blockIdx.y * int(gridDim.x);
    const int per_group = SWZ * int(gridDim.x);
    const int group = pid / per_group;
    const int first_m = group * SWZ;
    const int gm = min(int(gridDim.y) - first_m, SWZ);
    bid_m = first_m + pid % gm;
    bid_n = (pid % per_group) / gm;
  }
  const int m_base = bid_m * BM;
  const int n_base = bid_n * BN;
  const int t_base = m_base >> 4;
  const int g_begin = int(blockIdx.z) * (kper / kGroupK);
  const int k_begin = int(blockIdx.z) * kper;
  const int nchunks = kper / kBK;

  __shared__ alignas(16) signed char a_lds[2][kNT][BMF * WM][256];
  __shared__ alignas(16) signed char b_lds[2][kNT][BNF * WN][256];

  v8i32 accg[BMF][BNF];
  v8f32 accf[BMF][BNF];
#pragma unroll
  for (int f = 0; f < BMF; ++f)
#pragma unroll
    for (int g = 0; g < BNF; ++g) {
      accg[f][g] = v8i32{0, 0, 0, 0, 0, 0, 0, 0};
      accf[f][g] = v8f32{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

  static_assert(NBA <= 2 * WAVES * RA && NBB <= 2 * WAVES * RB, "staging");
  v4i32 sgA[RA];
  uint2 sgB[RB];

  auto load_stage = [&](int k0) {
#pragma unroll
    for (int r = 0; r < RA; ++r) {
      const int blk = r * 2 * WAVES + wave * 2 + hi;
      v4i32 v = {0, 0, 0, 0};
      if (kTA || blk < NBA) {
        const int f = blk / kNT, t = blk % kNT;
        const int row = m_base + 16 * f + lo;
        if (row < M)
          __builtin_memcpy(&v, A + int64_t(row) * K + k0 + 16 * t, 16);
      }
      sgA[r] = v;
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const int blk = r * 2 * WAVES + wave * 2 + hi;
      uint2 v = {0u, 0u};
      if (kTB || blk < NBB) {
        const int g = blk / kNT, t = blk % kNT;
        const int row = n_base + 16 * g + lo;
        if (row < N)
          __builtin_memcpy(&v, B + int64_t(row) * ldb + (k0 + 16 * t) / 2, 8);
      }
      sgB[r] = v;
    }
  };

  auto store_stage = [&](int buf) {
#pragma unroll
    for (int r = 0; r < RA; ++r) {
      const int blk = r * 2 * WAVES + wave * 2 + hi;
      if (kTA || blk < NBA)
        __builtin_memcpy(&a_lds[buf][blk % kNT][blk / kNT][lo * 16], &sgA[r], 16);
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const int blk = r * 2 * WAVES + wave * 2 + hi;
      if (kTB || blk < NBB) {
        // Low nibble = even k, high nibble = odd k -> signed int8 0..15.
        uint32_t o[4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t wd = h ? sgB[r].y : sgB[r].x;
          const uint32_t lo4 = wd & 0x0F0F0F0Fu;
          const uint32_t hi4 = (wd >> 4) & 0x0F0F0F0Fu;
          o[2 * h] = __builtin_amdgcn_perm(hi4, lo4, 0x05010400u);
          o[2 * h + 1] = __builtin_amdgcn_perm(hi4, lo4, 0x07030602u);
        }
        __builtin_memcpy(&b_lds[buf][blk % kNT][blk / kNT][lo * 16], o, 16);
      }
    }
  };

  load_stage(k_begin);
  store_stage(0);
  barrier();

  const v8i32 Z{0, 0, 0, 0, 0, 0, 0, 0};
  int cur = 0;
  for (int c = 0; c < nchunks; ++c) {
    if (c + 1 < nchunks) load_stage(k_begin + (c + 1) * kBK);
    const bool gstart = (c & (kChunksPerGroup - 1)) == 0;
    const bool gend = (c & (kChunksPerGroup - 1)) == (kChunksPerGroup - 1);

#pragma unroll
    for (int t = 0; t < kNT; ++t) {
      v4i32 af[BMF];
#pragma unroll
      for (int f = 0; f < BMF; ++f)
        __builtin_memcpy(&af[f], &a_lds[cur][t][wm * BMF + f][lo * 16], 16);
#pragma unroll
      for (int g = 0; g < BNF; ++g) {
        v4i32 bf;
        __builtin_memcpy(&bf, &b_lds[cur][t][wn * BNF + g][lo * 16], 16);
#pragma unroll
        for (int f = 0; f < BMF; ++f) {
          const v8i32 cin = (gstart && t == 0) ? Z : accg[f][g];
          accg[f][g] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, af[f], true, bf, cin, true);
        }
      }
    }

    if (gend) {
      const int gidx = g_begin + (c >> 2);
      const float* sag = sa_pg + size_t(gidx) * t16 * 16;
      const float* gsg = gs_pg + size_t(gidx) * t16 * 16;
      float sw[BNF], off[BNF];
#pragma unroll
      for (int g = 0; g < BNF; ++g) {
        const int n = n_base + 16 * (wn * BNF + g) + lo;
        const uint32_t so = (n < N) ? so_col[size_t(gidx) * N + n] : 0u;
        sw[g] = fp16_to_f32(static_cast<uint16_t>(so & 0xFFFFu));
        off[g] = fp16_to_f32(static_cast<uint16_t>(so >> 16));
      }
#pragma unroll
      for (int f = 0; f < BMF; ++f) {
        const int t_idx = t_base + wm * BMF + f;
        if (t_idx < t16) {
          const size_t roff = size_t(t_idx) * 16 + hi * 8;
          v8f32 sa8, gs8;
          __builtin_memcpy(&sa8, sag + roff, 32);
          __builtin_memcpy(&gs8, gsg + roff, 32);
#pragma unroll
          for (int g = 0; g < BNF; ++g) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const float term = fmaf(off[g], gs8[i], static_cast<float>(accg[f][g][i]));
              accf[f][g][i] = fmaf(sw[g] * sa8[i], term, accf[f][g][i]);
            }
          }
        }
      }
    }

    if (c + 1 < nchunks) {
      store_stage(cur ^ 1);
      barrier();
      cur ^= 1;
    }
  }

  // Epilogue: either fp32 split-K partials or BF16 output with optional bias.
  if (partials != nullptr) {
    float* p = partials + size_t(blockIdx.z) * M * N;
#pragma unroll
    for (int f = 0; f < BMF; ++f) {
#pragma unroll
      for (int g = 0; g < BNF; ++g) {
        const int n = n_base + 16 * (wn * BNF + g) + lo;
        if (n < N) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int m = m_base + 16 * (wm * BMF + f) + 2 * i + hi;
            if (m < M) p[size_t(m) * N + n] = accf[f][g][i];
          }
        }
      }
    }
    return;
  }

#pragma unroll
  for (int f = 0; f < BMF; ++f) {
#pragma unroll
    for (int g = 0; g < BNF; ++g) {
      const int n = n_base + 16 * (wn * BNF + g) + lo;
      if (n < N) {
        const float b = bias ? bf16_to_f32(bias[n]) : 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int m = m_base + 16 * (wm * BMF + f) + 2 * i + hi;
          if (m < M) Cout[size_t(m) * N + n] = f32_to_bf16(accf[f][g][i] + b);
        }
      }
    }
  }
#endif
}

__global__ __launch_bounds__(256) void fq4_splitk_reduce_kernel(
    const float* __restrict__ partials, const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ out, int M, int N, int nsplit) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = int64_t(M) * N;
  if (idx >= total) return;
  float v = 0.f;
  for (int s = 0; s < nsplit; ++s) v += partials[int64_t(s) * total + idx];
  if (bias) v += bf16_to_f32(bias[idx % N]);
  out[idx] = f32_to_bf16(v);
}

int pick_split(int64_t blocks, int n_groups, int wgps) {
  if (blocks >= 2 * wgps || n_groups < 4) return 1;
  int best = 1;
  for (int sp = 2; sp <= 4; ++sp) {
    if (n_groups % sp != 0 || n_groups / sp < 2) continue;
    if (blocks * sp <= 4 * wgps) best = sp;
  }
  return best;
}

}  // namespace fq4_w4a8

torch::Tensor fq4_w4a8_wmma_gemm(const torch::Tensor& x,
                                 const torch::Tensor& w_packed,
                                 const torch::Tensor& so_col,
                                 const std::optional<torch::Tensor>& bias) {
  using namespace fq4_w4a8;
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  x.is_contiguous(),
              "fq4_w4a8_wmma_gemm: x must be contiguous bf16 [M, K]");
  TORCH_CHECK(w_packed.scalar_type() == at::kByte && w_packed.dim() == 2 &&
                  w_packed.stride(1) == 1 && w_packed.stride(0) % 8 == 0,
              "fq4_w4a8_wmma_gemm: w_packed must be uint8 [N, K/2]");
  const int64_t m = x.size(0), k = x.size(1), n = w_packed.size(0);
  TORCH_CHECK(w_packed.size(1) * 2 == k && k % kGroupK == 0,
              "fq4_w4a8_wmma_gemm: K mismatch or K % 256 != 0");
  const int64_t G = k / kGroupK;
  TORCH_CHECK(so_col.scalar_type() == at::kInt && so_col.dim() == 2 &&
                  so_col.size(0) == G && so_col.size(1) == n &&
                  so_col.is_contiguous(),
              "fq4_w4a8_wmma_gemm: so_col must be contiguous int32 [K/256, N]");
  if (bias)
    TORCH_CHECK(bias->scalar_type() == at::kBFloat16 && bias->numel() == n &&
                    bias->is_contiguous(),
                "fq4_w4a8_wmma_gemm: bias must be bf16 [N]");
  TORCH_CHECK(m <= INT_MAX && n <= INT_MAX && k <= INT_MAX,
              "M, N, K overflow int");

  auto out = torch::empty({m, n}, x.options());
  if (m == 0 || n == 0) return out;

  const c10::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  const int t16 = int((m + 15) / 16);

  auto a_q = torch::empty({m, k}, x.options().dtype(at::kChar));
  auto sa_pg = torch::empty({G, t16, 16}, x.options().dtype(at::kFloat));
  auto gs_pg = torch::empty({G, t16, 16}, x.options().dtype(at::kFloat));

  const int qblocks = int((m * G + 7) / 8);
  fq4_act_quant_i8_kernel<<<qblocks, 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(x.data_ptr()),
      reinterpret_cast<signed char*>(a_q.data_ptr()), sa_pg.data_ptr<float>(),
      gs_pg.data_ptr<float>(), int(m), int(k), int(G), t16, x.stride(0));

  const int wgps = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  // Tile dispatch tuned on gfx1151 across Muse-Glimmer-1.5 shapes:
  //   M <= 64, K >= 16384: 64x64 4-wave (16 KiB LDS, MIN_CTA=2) avoids tail
  //                        wave waste on down_proj (6656x19968: 585 -> 540 us).
  //   M <= 64 or 129..192: 64x128 8-wave (24 KiB LDS, MIN_CTA=2).
  //   65..128 or M > 192:  128x128 8-wave (32 KiB LDS, 34-40 TF).
  const bool use_64x64 = (m <= 64 && k >= 16384);
  const bool use_large = (m > 64 && (m <= 128 || m > 192));
  const int BM = use_large ? 128 : 64;
  const int BN = use_64x64 ? 64 : 128;
  const int grid_m = int((m + BM - 1) / BM);
  const int grid_n = int((n + BN - 1) / BN);
  const int nsplit = pick_split(int64_t(grid_m) * grid_n, int(G), wgps);
  const int kper = int(G / nsplit) * kGroupK;

  torch::Tensor partials;
  float* part_ptr = nullptr;
  if (nsplit > 1) {
    partials = torch::empty({nsplit, m, n}, x.options().dtype(at::kFloat));
    part_ptr = partials.data_ptr<float>();
  }

  const dim3 grid{unsigned(grid_n), unsigned(grid_m), unsigned(nsplit)};
  const auto* aq_p = reinterpret_cast<const signed char*>(a_q.data_ptr());
  const auto* wp = reinterpret_cast<const uint8_t*>(w_packed.data_ptr());
  const auto* soc = reinterpret_cast<const uint32_t*>(so_col.data_ptr());
  const auto* bp =
      bias ? reinterpret_cast<const uint16_t*>(bias->data_ptr()) : nullptr;
  auto* cp = reinterpret_cast<uint16_t*>(out.data_ptr());

  if (use_64x64)
    fq4_w4a8_gemm_kernel<2, 2, 4, 2, 4, 2><<<grid, 128, 0, stream>>>(
        aq_p, wp, sa_pg.data_ptr<float>(), gs_pg.data_ptr<float>(), soc, bp, cp,
        part_ptr, int(m), int(n), int(k), kper, t16, w_packed.stride(0));
  else if (!use_large)
    fq4_w4a8_gemm_kernel<2, 2, 8, 2, 4, 2><<<grid, 256, 0, stream>>>(
        aq_p, wp, sa_pg.data_ptr<float>(), gs_pg.data_ptr<float>(), soc, bp, cp,
        part_ptr, int(m), int(n), int(k), kper, t16, w_packed.stride(0));
  else
    fq4_w4a8_gemm_kernel<4, 2, 8, 2, 4, 1><<<grid, 256, 0, stream>>>(
        aq_p, wp, sa_pg.data_ptr<float>(), gs_pg.data_ptr<float>(), soc, bp, cp,
        part_ptr, int(m), int(n), int(k), kper, t16, w_packed.stride(0));

  if (nsplit > 1) {
    const int64_t total = m * n;
    const int rblocks = int((total + 255) / 256);
    fq4_splitk_reduce_kernel<<<rblocks, 256, 0, stream>>>(
        part_ptr, bp, cp, int(m), int(n), nsplit);
  }
  return out;
}

}  // namespace strix
