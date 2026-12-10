// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 Mini loop message controllers (`Inkling2LoopDecoderLayer.blend`)
// for prefill-sized batches (from STRIX_INKLING2_LOOP_BIG_MIN_TOKENS = 65
// tokens; csrc/dispatch/inkling2_loop.cpp).
// Same math as csrc/loop/inkling_loop_blend.hip, per stream s, rank R = 64:
//   pair   = [bf16(dest * rstd(dest)), bf16(message * rstd(message))]
//   hidden = bf16(pair @ down[s].T)              down (S, R, 2D) bf16
//   gain, forget = hidden @ up[s].T (fp32)        up (S, 2D, R) bf16
//   x      = (1 - tanh(forget)) * dest + tanh(gain) * message   (no FMA)
//   out    = bf16(x * rstd(x) * norm_w[s])
//
// A block takes BM rows of one stream (BM = 64 for T > 32, 32 for 17..32,
// 16 for 1..16; STRIX_INKLING2_LOOP_BIG_BM=16|32|64 overrides), 512 threads:
//   1. row norms: 16 waves stride across BM rows (1..4 passes of a wave per
//      row), lanes over columns in order, then the wave sum;
//   2. down on bf16 WMMA (16 x 16 x 16): wave w takes a D/8 slice of the pair's
//      2D columns (waves 0-7 the dest half, 8-15 the message half), loads down
//      once per K-step and accumulates all BM/16 M-tiles; reduces each live
//      16-row M-tile through a shared 16-row LDS buffer (40 KiB, bank-conflict
//      free via kPartStride = 80) as (w + (w + 8)) then w = 0..7, rounded once
//      to bf16 into l.h (total LDS 49.5 KiB at BM=64 <= 64 KiB on gfx1151);
//   3. up on WMMA and the blend: iterates one 16-row M-tile at a time so
//      xr[kMaxTiles][8] stays in registers without spilling (0 scratch, 246
//      VGPRs at BM=64); wave w takes D / 256 tiles of 16 columns, computes gain
//      and forget, blends in registers, reduces sumsq over the wave's columns
//      then across waves in order, RMSNorms and stores bf16.
//
// Arithmetic: fixed per-row summation orders, so outputs are bit-identical
// across BM=16/32/64, batch-invariant (every row's bits are independent of
// batch size and block offset), and deterministic.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdlib>

#include "../moe/inkling_moe_common.h"
#include "../strix_common.h"

namespace strix {
namespace {

using namespace strix::inkling;

constexpr int kThreads = 512;
constexpr int kWaves = kThreads / 32;  // 16
constexpr int kRank = 64;
constexpr int kMaxD = 2304;
constexpr int kRowVecs = kMaxD / 128;    // float4 per lane over a row
constexpr int kMaxTiles = kMaxD / 256;   // 16-column tiles per wave in step 3
constexpr int kMaxStreams = 64;
constexpr int kHStride = kRank / 2 + 4;  // 36 u32 per hidden row in LDS (optimal 2-cycle 128b)
constexpr int kPartStride = kRank + 16;  // 80 floats (disjoint half-banks for lanes 0..15 / 16..31)

struct BigArgs {
  const float* dest;
  const float* message;
  const uint16_t* down;  // (S, R, 2D)
  const uint16_t* up;    // (S, 2D, R)
  const uint16_t* norm_w;
  uint16_t* out;  // (S, T, D)
  float pair_eps, norm_eps;
  int64_t dest_stride_s, w_stride_s;
  int t, d;
};

template <int kRows>
struct BigLds {
  // part (40 KiB) and s3 (1.06 KiB) have disjoint lifetimes across steps 2 and 3.
  // Total at kRows=64: 40960 + 9216 + 512 = 50688 B (49.5 KiB <= 64 KiB/WG on gfx1151).
  union {
    float part[kWaves / 2][16][kPartStride];  // one 16-row M-tile of down partials
    struct {
      float sq[kWaves][16];
      float rstd[16];
    } s3;
  };
  uint32_t h[kRows * kHStride];  // hidden, bf16 pairs
  float pair_rstd[2][kRows];
};

#pragma clang fp contract(off)

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor(v, m, 32);
  return v;
}

__device__ __forceinline__ float row_rstd(float sumsq, int d, float eps) {
  return rsqrtf(__fdiv_rn(sumsq, float(d)) + eps);
}

// A row's norm as inkling_loop_blend's load_row / row_rstd_of: every load of
// the row out at once, lanes over columns in order, then the wave sum.
__device__ __forceinline__ float row_norm(const float* row, int d, float eps, int lane) {
  float4 v[kRowVecs];
#pragma unroll
  for (int m = 0; m < kRowVecs; ++m) {
    const int c = lane * 4 + m * 128;
    v[m] = c < d ? *reinterpret_cast<const float4*>(row + c) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  float acc = 0.f;
#pragma unroll
  for (int m = 0; m < kRowVecs; ++m) {
    if (lane * 4 + m * 128 < d) {
      acc = acc + v[m].x * v[m].x;
      acc = acc + v[m].y * v[m].y;
      acc = acc + v[m].z * v[m].z;
      acc = acc + v[m].w * v[m].w;
    }
  }
  return row_rstd(wave_sum(acc), d, eps);
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  return (uint32_t)f32_to_bf16_rtne(lo) | ((uint32_t)f32_to_bf16_rtne(hi) << 16);
}

__device__ __forceinline__ bf16x16 as_bf16x16(const uint4& a, const uint4& b) {
  uint4 v[2] = {a, b};
  bf16x16 r;
  __builtin_memcpy(&r, v, sizeof(r));
  return r;
}

template <int kRows>
__global__ __launch_bounds__(kThreads) void inkling_loop_big_kernel(BigArgs a) {
  constexpr int kMTiles = kRows / 16;
  static_assert(kRows % kWaves == 0 && kRows % 16 == 0, "kRows must be a multiple of 16");
  __shared__ __attribute__((aligned(16))) BigLds<kRows> l;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int s = blockIdx.y;
  const int r0 = blockIdx.x * kRows;
  const int d = a.d;
  const float* dest = a.dest + s * a.dest_stride_s;
  const float* msg = a.message + (int64_t)s * a.t * d;

  // 1. Row norms, 16 waves striding across kRows rows.
  for (int g = 0; g < kRows; g += kWaves) {
    const int lr = g + wave;
    const int r = r0 + lr;
    if (r < a.t) {
      const float rd = row_norm(dest + (int64_t)r * d, d, a.pair_eps, lane);
      const float rm = row_norm(msg + (int64_t)r * d, d, a.pair_eps, lane);
      if (lane == 0) {
        l.pair_rstd[0][lr] = rd;
        l.pair_rstd[1][lr] = rm;
      }
    }
  }
  strix::barrier();

  // 2. hidden = bf16(pair @ down.T): wave w takes a D/8 slice of the pair's
  // 2D columns and reuses each K-16 tile of down across all kMTiles M-tiles.
  {
    const int row = lane & 15;
    const int half = wave / (kWaves / 2);
    const int k0 = (wave % (kWaves / 2)) * (d / 8);
    const int ktiles = d / 128;  // (D / 8) / 16
    const float* base_src = half == 0 ? dest : msg;
    const uint16_t* wrow =
        a.down + ((int64_t)s * kRank + row) * 2 * d + (int64_t)half * d + k0;
    float rs[kMTiles];
    bool live[kMTiles];
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
      const int lr = m * 16 + row;
      live[m] = r0 + lr < a.t;
      rs[m] = live[m] ? l.pair_rstd[half][lr] : 0.f;
    }
    float8 acc[kMTiles][4];
#pragma unroll
    for (int m = 0; m < kMTiles; ++m)
#pragma unroll
      for (int n = 0; n < 4; ++n)
        acc[m][n] = float8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kt = 0; kt < ktiles; ++kt) {
      const int k = kt * 16;
      bf16x16 bf[4];
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const uint4* p = reinterpret_cast<const uint4*>(wrow + (int64_t)n * 16 * 2 * d + k);
        bf[n] = as_bf16x16(p[0], p[1]);
      }
#pragma unroll
      for (int m = 0; m < kMTiles; ++m) {
        if (r0 + m * 16 < a.t) {
          const float* src = base_src + (int64_t)(r0 + m * 16 + row) * d + k0;
          float4 v[4];
#pragma unroll
          for (int i = 0; i < 4; ++i)
            v[i] = live[m] ? *reinterpret_cast<const float4*>(src + k + 4 * i)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
          uint4 a0, a1;
          a0.x = pack_bf16(v[0].x * rs[m], v[0].y * rs[m]);
          a0.y = pack_bf16(v[0].z * rs[m], v[0].w * rs[m]);
          a0.z = pack_bf16(v[1].x * rs[m], v[1].y * rs[m]);
          a0.w = pack_bf16(v[1].z * rs[m], v[1].w * rs[m]);
          a1.x = pack_bf16(v[2].x * rs[m], v[2].y * rs[m]);
          a1.y = pack_bf16(v[2].z * rs[m], v[2].w * rs[m]);
          a1.z = pack_bf16(v[3].x * rs[m], v[3].y * rs[m]);
          a1.w = pack_bf16(v[3].z * rs[m], v[3].w * rs[m]);
          const bf16x16 af = as_bf16x16(a0, a1);
#pragma unroll
          for (int n = 0; n < 4; ++n)
            acc[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf[n], acc[m][n]);
        }
      }
    }

    // Reduce each live 16-row M-tile through l.part in fixed wave order.
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
      if (r0 + m * 16 < a.t) {
        if (wave >= kWaves / 2) {
#pragma unroll
          for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 8; ++i)
              l.part[wave - kWaves / 2][2 * i + (lane >> 4)][n * 16 + (lane & 15)] =
                  acc[m][n][i];
        }
        strix::barrier();
        if (wave < kWaves / 2) {
#pragma unroll
          for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              float& p = l.part[wave][2 * i + (lane >> 4)][n * 16 + (lane & 15)];
              p = acc[m][n][i] + p;
            }
        }
        strix::barrier();
        for (int o = tid; o < 16 * kRank; o += kThreads) {
          const int rr = o / kRank, n = o % kRank;
          float h = 0.f;
#pragma unroll
          for (int w = 0; w < kWaves / 2; ++w) h = h + l.part[w][rr][n];
          reinterpret_cast<uint16_t*>(l.h + (m * 16 + rr) * kHStride)[n] = f32_to_bf16_rtne(h);
        }
        strix::barrier();
      }
    }
  }

  // 3. gain / forget on WMMA, blend kept in registers, RMSNorm. Base pointers
  // + constant tile offsets keep 64-bit address arithmetic out of scratch across
  // the m0 loop.
  const int tpw = d / 256;  // tiles per wave
  const int row_lo = lane >> 4;
  const int col0 = wave * tpw * 16 + (lane & 15);
  const uint16_t* up0 = a.up + ((int64_t)s * 2 * d + col0) * kRank;
  const uint16_t* fp0 = up0 + (int64_t)d * kRank;
  const uint16_t* nw0 = a.norm_w + s * a.w_stride_s + col0;
  uint16_t* out = a.out + (int64_t)s * a.t * d;

  for (int m0 = 0; m0 < kMTiles; ++m0) {
    const int mr0 = r0 + m0 * 16;
    if (mr0 >= a.t) break;
    float xr[kMaxTiles][8];
    float sq[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) sq[i] = 0.f;

    bf16x16 ha[4];
    {
      const uint4* hp = reinterpret_cast<const uint4*>(l.h + (m0 * 16 + (lane & 15)) * kHStride);
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) ha[kt] = as_bf16x16(hp[2 * kt], hp[2 * kt + 1]);
    }
    const float* dest0 = dest + (int64_t)(mr0 + row_lo) * d + col0;
    const float* msg0 = msg + (int64_t)(mr0 + row_lo) * d + col0;

#pragma unroll
    for (int i = 0; i < kMaxTiles; ++i) {
      if (i < tpw) {
        const uint4* gp = reinterpret_cast<const uint4*>(up0 + i * 16 * kRank);
        const uint4* fp = reinterpret_cast<const uint4*>(fp0 + i * 16 * kRank);
        float dv[8], mv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int r = mr0 + 2 * j + row_lo;
          const bool ok = r < a.t;
          dv[j] = ok ? dest0[(int64_t)(2 * j) * d + i * 16] : 0.f;
          mv[j] = ok ? msg0[(int64_t)(2 * j) * d + i * 16] : 0.f;
        }
        float8 g = float8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float8 f = g;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          g = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              ha[kt], as_bf16x16(gp[2 * kt], gp[2 * kt + 1]), g);
          f = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              ha[kt], as_bf16x16(fp[2 * kt], fp[2 * kt + 1]), f);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float x = (1.0f - tanhf(f[j])) * dv[j] + tanhf(g[j]) * mv[j];
          xr[i][j] = x;
          sq[j] = sq[j] + x * x;
        }
      }
    }
    // Each row's squares: the 16 lanes of its half-wave (butterfly), then the
    // waves in order.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
      for (int m = 8; m >= 1; m >>= 1) sq[j] += __shfl_xor(sq[j], m, 32);
    }
    if ((lane & 15) == 0) {
#pragma unroll
      for (int j = 0; j < 8; ++j) l.s3.sq[wave][2 * j + row_lo] = sq[j];
    }
    strix::barrier();
    if (tid < 16) {
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < kWaves; ++w) acc = acc + l.s3.sq[w][tid];
      l.s3.rstd[tid] = row_rstd(acc, d, a.norm_eps);
    }
    strix::barrier();
    uint16_t* out0 = out + (int64_t)(mr0 + row_lo) * d + col0;
#pragma unroll
    for (int i = 0; i < kMaxTiles; ++i) {
      if (i < tpw) {
        const float w = bf16_bits_to_f32(nw0[i * 16]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int rr = 2 * j + row_lo;
          if (mr0 + rr < a.t)
            out0[(int64_t)(2 * j) * d + i * 16] =
                f32_to_bf16_rtne((xr[i][j] * l.s3.rstd[rr]) * w);
        }
      }
    }
    strix::barrier();
  }
}

#pragma clang fp contract(fast)

int pick_bm(int64_t t) {
  if (const char* e = std::getenv("STRIX_INKLING2_LOOP_BIG_BM")) {
    if (e[0] != '\0') {
      const int v = std::atoi(e);
      if (v == 16 || v == 32 || v == 64) return v;
    }
  }
  if (t <= 16) return 16;
  if (t <= 32) return 32;
  return 64;
}

template <int kRows>
void launch_big(const BigArgs& a, int64_t s, int64_t t) {
  const dim3 grid(unsigned((t + kRows - 1) / kRows), unsigned(s));
  hipLaunchKernelGGL((inkling_loop_big_kernel<kRows>), grid, dim3(kThreads), 0,
                     at::hip::getCurrentHIPStream(), a);
}

}  // namespace

void inkling_loop_big(torch::Tensor& out, const torch::Tensor& dest, const torch::Tensor& message,
                      const torch::Tensor& down, const torch::Tensor& up,
                      const torch::Tensor& norm_w, double pair_eps, double norm_eps) {
  TORCH_CHECK(message.dim() == 3 && message.scalar_type() == at::kFloat && message.is_contiguous(),
              "message: contiguous fp32 (S, T, D)");
  const int64_t s = message.size(0), t = message.size(1), d = message.size(2);
  TORCH_CHECK(s >= 1 && s <= kMaxStreams && t >= 1 && t <= INT32_MAX / kMaxD,
              "inkling_loop_big: 1..64 streams, T >= 1");
  TORCH_CHECK(d >= 256 && d % 256 == 0 && d <= kMaxD,
              "inkling_loop_big: D >= 256, D % 256 == 0, D <= 2304");
  TORCH_CHECK(dest.scalar_type() == at::kFloat && dest.dim() == 3 && dest.size(0) == s &&
                  dest.size(1) == t && dest.size(2) == d && dest.stride(1) == d &&
                  dest.stride(2) == 1,
              "dest: fp32 (S, T, D), rows contiguous (stream stride free, 0 to broadcast)");
  TORCH_CHECK(down.scalar_type() == at::kBFloat16 && down.is_contiguous() && down.dim() == 3 &&
                  down.size(0) == s && down.size(1) == kRank && down.size(2) == 2 * d,
              "down: contiguous bf16 (S, 64, 2D)");
  TORCH_CHECK(up.scalar_type() == at::kBFloat16 && up.is_contiguous() && up.dim() == 3 &&
                  up.size(0) == s && up.size(1) == 2 * d && up.size(2) == kRank,
              "up: contiguous bf16 (S, 2D, 64)");
  TORCH_CHECK(norm_w.scalar_type() == at::kBFloat16 && norm_w.dim() == 2 && norm_w.size(0) == s &&
                  norm_w.size(1) == d && norm_w.stride(1) == 1,
              "norm_w: bf16 (S, D), columns contiguous");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                  out.sizes() == message.sizes(),
              "out: contiguous bf16 (S, T, D)");
  // 16-byte row loads.
  TORCH_CHECK(dest.stride(0) % 4 == 0 && reinterpret_cast<uintptr_t>(dest.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(message.data_ptr()) % 16 == 0,
              "dest / message: 16-byte aligned rows");
  BigArgs a{};
  a.dest = dest.data_ptr<float>();
  a.message = message.data_ptr<float>();
  a.down = reinterpret_cast<const uint16_t*>(down.data_ptr());
  a.up = reinterpret_cast<const uint16_t*>(up.data_ptr());
  a.norm_w = reinterpret_cast<const uint16_t*>(norm_w.data_ptr());
  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.pair_eps = float(pair_eps);
  a.norm_eps = float(norm_eps);
  a.dest_stride_s = dest.stride(0);
  a.w_stride_s = norm_w.stride(0);
  a.t = int(t);
  a.d = int(d);
  const int bm = pick_bm(t);
  if (bm == 16)
    launch_big<16>(a, s, t);
  else if (bm == 32)
    launch_big<32>(a, s, t);
  else
    launch_big<64>(a, s, t);
}

}  // namespace strix
