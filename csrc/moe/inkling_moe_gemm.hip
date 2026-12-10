// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 Mini grouped expert GEMM v2 (P4 track T1): every routing tile
// size (16 to 256 rows), NVFP4 (pre-tiled) or MXFP8 experts, fp16 WMMA.
// Replaces the Triton `_nvfp4_bmm_bf16_kernel` / `_mxfp8_bmm_bf16_kernel`
// (+ `_situ_bf16_kernel`, `_scatter_bf16_kernel`) for 65-384 tokens and
// competes with nvfp4_moe_wmma / mxfp8_moe_wmma from 385 (it computes the
// same values: see "Bits" below). With `comb_acc` / `comb_row_token` / `ws`,
// w2 also fuses the combine: each block accumulates via fp32 atomicAdd into
// `comb_acc [T, N]`, and the last block of each 128-column slice converts it
// to bf16 `out [T, N]` and resets its `ws` counter. Design and floors:
// .py2cpp/p4-t1-design.md.
//
// What differs from nvfp4_moe_wmma.hip (CIRU's M128 / M128+64 / M64 kernel):
//  - A block takes an expert's rows in chunks of BM (32, 128 or 256) rows, so
//    a weight tile is decoded once per chunk: at 8k tokens (TILE 256, ~512
//    rows an expert) half the decodes of 128-row blocks, and the 129-192-row
//    case needs no third launch (one launch in all);
//  - 64 x 32 wave tiles (configs M / L): 0.75 fragment reads from LDS per
//    WMMA (4 A + 2 B fragments for 8 WMMAs); 64 x 64 needs ~270 VGPRs with
//    the register prefetch and spills;
//  - the block's 16-row tiles alternate between its wave rows and a wave runs
//    only the tiles holding rows, through a body (K loop and epilogue)
//    compiled per live count (no per-tile branch inside: the Raon round-6
//    lesson; one body per count also keeps the accumulators in place);
//  - the e2m1 decode in about half the instructions (unpack_nvfp4_16_fast);
//  - A can be fp16 already (A_F16): the routing writes x as fp16 once per
//    call and the w13 epilogue writes the SwiGLU rows as fp16 (EPI 2), so
//    the staging copies instead of converting;
//  - barriers wait for LDS only, so the next K tile's loads stay in flight.
//
// Bits: each output element is the chain of fp16 WMMAs over K in order, on
// the same decoded weights (unpack_nvfp4_16's values / unpack_mxfp8_16) and the same
// fp16 activations (A_F16 holds what the bf16 staging would make), with the
// same epilogue, so the output matches nvfp4_moe_wmma / mxfp8_moe_wmma bit for
// bit at every tile size they take.
//
// Rows: the routing layout (inkling_moe_common.h). TILE >= BM: a chunk is
// BM rows of one tile; TILE < BM: BM / TILE consecutive tiles of one expert
// (the expert's first tile and every BM / TILE-th after it start a chunk).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <utility>

#include "inkling_moe_common.h"

namespace strix {
namespace {

using namespace strix::inkling;

constexpr int kNTile = 128;
constexpr int kKTile = 64;
constexpr int kKStride = 72;
#ifndef MMA_UNROLL
#define MMA_UNROLL 1
#endif  // 64 + 8 fp16: conflict-free 16-byte fragment reads

enum Epi { kPlain = 0, kSwigluBf16 = 1, kSwigluF16 = 2, kCombine = 3 };

struct GemmArgs {
  const uint16_t* act;  // bf16 or fp16 [rows or T, K]
  const int32_t* row_token;
  const void* weight;
  const void* scales;
  const float* amax;
  const float* denominator;
  const int32_t* tiles;
  uint16_t* out;
  const float* gammas;
  float gate_cap, up_cap;
  int max_ctas, tile_rows, n, k;
  // Combine epilogue (EPI == kCombine): fp32 atomicAdd into comb_acc [T, N],
  // then the column block's last block converts to bf16 out [T, N].
  float* comb_acc;
  const int32_t* comb_row_token;
  int* comb_count;
  int t, chunks;
};

__device__ __forceinline__ uint32_t perm_b32(uint32_t s0, uint32_t s1, uint32_t sel) {
  uint32_t d;
  asm("v_perm_b32 %0, %1, %2, %3" : "=v"(d) : "v"(s0), "v"(s1), "v"(sel));
  return d;
}

// unpack_nvfp4_16 (inkling_moe_common.h) in fewer instructions, bit for bit
// the same: per 32-bit word the low / high nibbles' magnitudes and signs are
// split into bytes once (6 ops), then per output pair one v_perm builds the
// table selector, one looks the magnitudes up, one places the signs, an or
// and the scale multiply (5 ops per 2 values instead of ~10).
__device__ __forceinline__ void unpack_nvfp4_16_fast(uint32_t p0, uint32_t p1,
                                                     uint32_t scale_byte, uint4& o0, uint4& o1) {
  const uint32_t scale_f16 =
      scale_byte < 8u
          ? static_cast<uint32_t>(
                __builtin_bit_cast(uint16_t, static_cast<_Float16>(float(scale_byte) * 0.0009765625f)))
          : ((scale_byte << 7) + 0x1C00u);
  const uint32_t scale_pk = scale_f16 | (scale_f16 << 16);
  uint32_t dst[8];
  const uint32_t words[2] = {p0, p1};
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    const uint32_t x = words[w];
    const uint32_t lo = x & 0x07070707u, hi = (x >> 4) & 0x07070707u;
    const uint32_t slo = (x << 4) & 0x80808080u, shi = x & 0x80808080u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      // Bytes 0 / 2 zero (selector 0x0C), byte 1 from the low nibble, byte 3
      // from the high one.
      const uint32_t c = 0x0Cu | (uint32_t(b) << 8) | (0x0Cu << 16) | (uint32_t(4 + b) << 24);
      const uint32_t sel = perm_b32(hi, lo, c);
      const uint32_t mags = perm_b32(0x4A484644u, 0x42403C00u, sel);
      const uint32_t sgn = perm_b32(shi, slo, c);
      uint32_t scaled;
      asm("v_pk_mul_f16 %0, %1, %2" : "=v"(scaled) : "v"(mags | sgn), "v"(scale_pk));
      dst[w * 4 + b] = scaled;
    }
  }
  o0 = make_uint4(dst[0], dst[1], dst[2], dst[3]);
  o1 = make_uint4(dst[4], dst[5], dst[6], dst[7]);
}

template <int W_M, int W_N, int WT_M, int WT_N, bool MXFP8, int EPI, bool A_F16>
struct Gemm {
  static constexpr int kThreads = 32 * W_M * W_N;
  static constexpr int kBM = W_M * WT_M * 16;
  static constexpr int kRowTiles = kBM / 16;
  static_assert(W_N * WT_N * 16 == kNTile, "a block covers one 128-row weight tile");
  static constexpr int kAIters = kBM * 8 / kThreads;
  static constexpr int kBIters = kNTile * 4 / kThreads;
  static_assert(kAIters * kThreads == kBM * 8 && kBIters * kThreads == kNTile * 4,
                "whole staging chunks per thread");

  struct Lds {
    uint16_t a[kBM * kKStride];
    uint16_t b[kNTile * kKStride];
  };

  // Chunk `c` -> first row, valid rows and expert; false when it does not run.
  static __device__ __forceinline__ bool chunk(const GemmArgs& p, int c, int& row0, int& valid,
                                               int& expert) {
    const int num_tiles = min(p.tiles[2 * p.max_ctas], p.max_ctas);
    const int tile_rows = p.tile_rows;
    if (tile_rows >= kBM) {
      const int per = tile_rows / kBM;
      const int tile = c / per;
      if (tile >= num_tiles) return false;
      row0 = tile * tile_rows + (c % per) * kBM;
      valid = min(p.tiles[p.max_ctas + tile] - row0, kBM);
      expert = p.tiles[tile];
      return valid > 0;
    }
    const int g = kBM / tile_rows;
    const int tile = c;
    if (tile >= num_tiles) return false;
    expert = p.tiles[tile];
    int before = 0;
    while (tile - before - 1 >= 0 && p.tiles[tile - before - 1] == expert) ++before;
    if (before % g != 0) return false;
    row0 = tile * tile_rows;
    int end = row0;
    for (int j = 0; j < g && tile + j < num_tiles && p.tiles[tile + j] == expert; ++j)
      end = p.tiles[p.max_ctas + tile + j];
    valid = min(end - row0, kBM);
    return valid > 0;
  }

  template <int LIVE>
  static __device__ __forceinline__ void mma(const Lds& s, float8 (&acc)[WT_M][WT_N], int wm,
                                             int wn, int lane16) {
    // Not unrolled across kk: the scheduler would hoist every fragment of
    // the K tile (4 x (LIVE + WT_N) x 8 VGPRs) and spill; one kk step
    // already has LIVE x WT_N independent WMMAs.
#pragma unroll MMA_UNROLL
    for (int kk = 0; kk < kKTile; kk += 16) {
      half16 af[LIVE > 0 ? LIVE : 1];
#pragma unroll
      for (int i = 0; i < LIVE; ++i) {
        const int row = (wm + W_M * i) * 16 + lane16;
        const uint4* ap = reinterpret_cast<const uint4*>(s.a + row * kKStride + kk);
        uint4 pr[2] = {ap[0], ap[1]};
        __builtin_memcpy(&af[i], pr, sizeof(half16));
      }
#pragma unroll
      for (int j = 0; j < WT_N; ++j) {
        const int col = (wn * WT_N + j) * 16 + lane16;
        const uint4* bp = reinterpret_cast<const uint4*>(s.b + col * kKStride + kk);
        uint4 pr[2] = {bp[0], bp[1]};
        half16 bf;
        __builtin_memcpy(&bf, pr, sizeof(half16));
#pragma unroll
        for (int i = 0; i < LIVE; ++i)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf, acc[i][j]);
      }
    }
  }

  static __device__ __forceinline__ void combine_tail(const GemmArgs& p, int n_blk, int& last_flag,
                                                      bool did_write) {
    if (did_write) release_block();
    if (threadIdx.x == 0)
      last_flag = atomic_add_agent(p.comb_count + n_blk, 1) == p.chunks - 1;
    acquire_block();
    if (!last_flag) return;
    if (threadIdx.x == 0) store_relaxed_agent(p.comb_count + n_blk, 0);
    // 128 columns = 16 x 8-column (2 x float4 -> uint4) chunks per token.
    for (int i = threadIdx.x; i < p.t * 16; i += kThreads) {
      const int tok = i >> 4;
      const int col = n_blk * kNTile + ((i & 15) << 3);
      const float4* src =
          reinterpret_cast<const float4*>(p.comb_acc + (int64_t)tok * p.n + col);
      const float4 v0 = src[0], v1 = src[1];
      uint4 dst;
      dst.x = pack_bf16x2(v0.x, v0.y);
      dst.y = pack_bf16x2(v0.z, v0.w);
      dst.z = pack_bf16x2(v1.x, v1.y);
      dst.w = pack_bf16x2(v1.z, v1.w);
      *reinterpret_cast<uint4*>(p.out + (int64_t)tok * p.n + col) = dst;
    }
  }

  // Every wave executes the exact same barrier() instructions in the K loop;
  // only the barrier-free mma<LIVE> section dispatches on the wave's live row
  // tiles (avoiding workgroup-divergent barriers across template bodies).
  static __device__ void run(const GemmArgs& p, Lds& s, int& last_flag) {
    const int n_blocks = p.n / kNTile;
    const int c = blockIdx.x / n_blocks;
    const int n_blk = blockIdx.x % n_blocks;
    int row0, valid, expert;
    if (!chunk(p, c, row0, valid, expert)) {
      if constexpr (EPI == kCombine) combine_tail(p, n_blk, last_flag, false);
      return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int wm = warp / W_N, wn = warp % W_N;
    const int lane16 = lane & 15, half_lane = lane >> 4;
    const int live_tiles = (valid + 15) / 16;
    const int live = __builtin_amdgcn_readfirstlane(
        wm < live_tiles ? min(WT_M, (live_tiles - wm + W_M - 1) / W_M) : 0);

    // Staging indices are affine in `it` (a thread's chunks are kThreads / 8
    // A rows and kThreads / 4 weight rows apart): only the gathered A row
    // offsets live in registers.
    // A: 8 x 16-byte chunks per row; rows past `valid` are zeroed in reg_a.
    constexpr int kARowStep = kThreads / 8;
    const int a_r0 = tid / 8, a_c = (tid % 8) * 8;
    int a_off[kAIters];
#pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int r = a_r0 + it * kARowStep;
      const int row = row0 + (r < valid ? r : 0);
      a_off[it] = (p.row_token ? p.row_token[row] : row) * p.k + a_c;
    }
    // B: 4 x 16-column groups per weight row.
    constexpr int kBRowStep = kThreads / 4;
    const int b_r0 = tid / 4, b_kk = tid % 4;
    const int k_tiles = p.k / kKTile;
    const int n_tiles = p.n / kNTile;
    const int64_t tile0 = ((int64_t)expert * n_tiles + n_blk) * k_tiles;
    const uint8_t* w_row;   // MXFP8: this thread's first weight row, its 16 columns
    const uint8_t* s_row;   // MXFP8: that row's e8m0 scales
    const uint32_t* p_row;  // NVFP4: K tile 0 of the thread's first pre-tiled row
    const uint32_t* q_row;  // NVFP4: that row's 4 scale bytes
    if constexpr (MXFP8) {
      const int64_t wr = (int64_t)expert * p.n + n_blk * kNTile + b_r0;
      w_row = static_cast<const uint8_t*>(p.weight) + wr * p.k + b_kk * 16;
      s_row = static_cast<const uint8_t*>(p.scales) + wr * (p.k / 32) + b_kk / 2;
    } else {
      const int64_t rr = tile0 * kNTile + b_r0;
      p_row = static_cast<const uint32_t*>(p.weight) + rr * 8 + b_kk * 2;
      q_row = static_cast<const uint32_t*>(p.scales) + rr;
    }

    float8 acc[WT_M][WT_N];
#pragma unroll
    for (int i = 0; i < WT_M; ++i)
#pragma unroll
      for (int j = 0; j < WT_N; ++j) acc[i][j] = float8{0, 0, 0, 0, 0, 0, 0, 0};

    uint4 reg_a[kAIters];
    uint2 reg_p[kBIters];
    uint4 reg_w[kBIters];
    uint32_t reg_s[kBIters];
    auto prefetch = [&](int kt) {
#pragma unroll
      for (int it = 0; it < kAIters; ++it)
        reg_a[it] = a_r0 + it * kARowStep < valid
                        ? *reinterpret_cast<const uint4*>(p.act + a_off[it] + kt * kKTile)
                        : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int it = 0; it < kBIters; ++it) {
        if constexpr (MXFP8) {
          const int64_t ro = (int64_t)it * kBRowStep;
          reg_w[it] = *reinterpret_cast<const uint4*>(w_row + ro * p.k + kt * kKTile);
          reg_s[it] = s_row[ro * (p.k / 32) + kt * 2];
        } else {
          const int64_t ro = (int64_t)kt * kNTile + it * kBRowStep;
          reg_s[it] = q_row[ro];
          reg_p[it] = *reinterpret_cast<const uint2*>(p_row + ro * 8);
        }
      }
    };

    prefetch(0);
    for (int kt = 0; kt < k_tiles; ++kt) {
#pragma unroll
      for (int it = 0; it < kAIters; ++it) {
        const int r = a_r0 + it * kARowStep;
        *reinterpret_cast<uint4*>(s.a + r * kKStride + a_c) =
            A_F16 ? reg_a[it] : bf16x8_to_f16x8(reg_a[it]);
      }
#pragma unroll
      for (int it = 0; it < kBIters; ++it) {
        uint4 o0, o1;
        if constexpr (MXFP8) {
          unpack_mxfp8_16(reg_w[it], reg_s[it], o0, o1);
        } else {
          unpack_nvfp4_16_fast(reg_p[it].x, reg_p[it].y, (reg_s[it] >> (b_kk * 8)) & 0xFFu, o0,
                               o1);
        }
        uint4* sp = reinterpret_cast<uint4*>(s.b + (b_r0 + it * kBRowStep) * kKStride + b_kk * 16);
        sp[0] = o0;
        sp[1] = o1;
      }
      barrier();
      if (kt + 1 < k_tiles) prefetch(kt + 1);
      switch (live) {
        case 0: break;
        case 1: mma<1>(s, acc, wm, wn, lane16); break;
        case 2: if constexpr (WT_M >= 2) mma<2>(s, acc, wm, wn, lane16); break;
        case 3: if constexpr (WT_M >= 3) mma<3>(s, acc, wm, wn, lane16); break;
        default: if constexpr (WT_M >= 4) mma<WT_M>(s, acc, wm, wn, lane16); break;
      }
      barrier();
    }

    // Epilogue: element e of a lane is row half_lane + 2 e, column lane16.
    const float outer = MXFP8 ? 1.f : p.amax[expert] / p.denominator[0];
    if constexpr (EPI == kCombine) {
      const int col_base = n_blk * kNTile + wn * WT_N * 16 + lane16;
#pragma unroll
      for (int i = 0; i < WT_M; ++i) {
        if (i >= live) break;
        const int m_base = (wm + W_M * i) * 16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = m_base + half_lane + 2 * e;
          if (r < valid) {
            const int tok = p.comb_row_token[row0 + r];
            if (tok >= 0 && tok < p.t) {
              float* dst = p.comb_acc + (int64_t)tok * p.n + col_base;
#pragma unroll
              for (int j = 0; j < WT_N; ++j) {
                atomicAdd(dst + j * 16, acc[i][j][e] * outer);
              }
            }
          }
        }
      }
      combine_tail(p, n_blk, last_flag, true);
      return;
    }
    const bool gate_lane = (lane16 & 1) == 0;
    const float my_cap = gate_lane ? p.gate_cap : p.up_cap;
    const float my_inv_cap = my_cap > 0.f ? 1.f / my_cap : 0.f;
#pragma unroll
    for (int i = 0; i < WT_M; ++i) {
      if (i >= live) break;
      const int m_base = (wm + W_M * i) * 16;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = m_base + half_lane + 2 * e;
#pragma unroll
        for (int j = 0; j < WT_N; ++j) {
          const int col = n_blk * kNTile + (wn * WT_N + j) * 16 + lane16;
          if constexpr (EPI == kSwigluBf16 || EPI == kSwigluF16) {
            const float gamma = r < valid ? p.gammas[row0 + r] : 0.f;
            const uint16_t v_bits = f32_to_bf16_rtne(acc[i][j][e] * outer);
            const float v = __uint_as_float((uint32_t)v_bits << 16);
            const float sig = gate_lane ? sigmoid_fast(v) : 1.f;
            const float part = softcap_fast(v, my_cap, my_inv_cap) * sig;
            const float y = (part * xor_shuffle_f32(part, 1)) * gamma;
            const uint32_t hb = f32_to_bf16_rtne(y);
            const uint32_t hb_next = uint32_t(xor_shuffle_b32(int(hb), 2));
            if ((lane16 & 3) == 0 && r < valid) {
              uint32_t word;
              if constexpr (EPI == kSwigluF16) {
                const float f0 = __uint_as_float(hb << 16), f1 = __uint_as_float(hb_next << 16);
                asm("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(word) : "v"(f0), "v"(f1));
              } else {
                word = hb | (hb_next << 16);
              }
              *reinterpret_cast<uint32_t*>(p.out + (int64_t)(row0 + r) * (p.n / 2) + (col >> 1)) =
                  word;
            }
          } else {
            const uint16_t h0 = f32_to_bf16_rtne(acc[i][j][e] * outer);
            const uint32_t h1 = uint32_t(xor_shuffle_b32(int(h0), 1));
            if ((lane16 & 1) == 0 && r < valid)
              *reinterpret_cast<uint32_t*>(p.out + (int64_t)(row0 + r) * p.n + col) =
                  (uint32_t)h0 | (h1 << 16);
          }
        }
      }
    }
  }
};

template <class G>
__global__ __launch_bounds__(G::kThreads) void inkling_moe_gemm_kernel(GemmArgs p) {
  __shared__ __attribute__((aligned(16))) typename G::Lds s;
  __shared__ int last_flag;
  G::run(p, s, last_flag);
}

// Configs (block rows x weight rows, waves, wave tile): S 32 x 128, 4 waves
// of 32 x 32 (16 / 32-row tiles); M 128 x 128, 8 waves of 64 x 32 (64-row
// tiles); L 256 x 128, 16 waves of 64 x 32 (128 / 256-row tiles).
enum Config { kAuto = 0, kS = 1, kM = 2, kL = 3 };

template <bool MXFP8, int EPI, bool A_F16>
void launch_cfg(int cfg, const GemmArgs& p, int64_t chunks_s, int64_t chunks_m, int64_t chunks_l,
                hipStream_t stream) {
  const int n_blocks = p.n / kNTile;
  auto go = [&](auto tag, int64_t chunks) {
    using G = decltype(tag);
    hipLaunchKernelGGL(inkling_moe_gemm_kernel<G>, dim3(chunks * n_blocks), dim3(G::kThreads), 0,
                       stream, p);
  };
  switch (cfg) {
    case kS: go(Gemm<1, 4, 2, 2, MXFP8, EPI, A_F16>{}, chunks_s); break;
    case kM: go(Gemm<2, 4, 4, 2, MXFP8, EPI, A_F16>{}, chunks_m); break;
    default: go(Gemm<4, 4, 4, 2, MXFP8, EPI, A_F16>{}, chunks_l); break;
  }
}

}  // namespace

// The config inkling_moe_gemm runs for `tile_rows` when cfg is 0 (auto).
int64_t inkling_moe_gemm_config(int64_t tile_rows) {
  if (tile_rows <= 32) return kS;
  if (tile_rows <= 64 || (tile_rows % 256 != 0)) return kM;
  return kL;
}

void inkling_moe_gemm(torch::Tensor& out, const torch::Tensor& act, const torch::Tensor& weight,
                      const torch::Tensor& scales, const std::optional<torch::Tensor>& amax,
                      const std::optional<torch::Tensor>& denominator, const torch::Tensor& tiles,
                      int64_t max_ctas, int64_t tile_rows,
                      const std::optional<torch::Tensor>& gammas, double gate_cap,
                      double up_cap, const std::optional<torch::Tensor>& row_token, int64_t cfg,
                      const std::optional<torch::Tensor>& comb_acc,
                      const std::optional<torch::Tensor>& comb_row_token,
                      const std::optional<torch::Tensor>& ws) {
  const bool a_f16 = act.scalar_type() == at::kHalf;
  TORCH_CHECK((a_f16 || act.scalar_type() == at::kBFloat16) && act.is_contiguous(),
              "act: contiguous bf16 or fp16");
  TORCH_CHECK(weight.element_size() == 1 && weight.dim() == 3 && weight.is_contiguous(),
              "weight: contiguous [E, N, K/2] u8 (NVFP4, pre-tiled) or [E, N, K] e4m3 (MXFP8)");
  TORCH_CHECK(scales.element_size() == 1 && scales.is_contiguous(), "scales: 1-byte");
  TORCH_CHECK(tiles.scalar_type() == at::kInt, "tiles: int32");
  const bool mxfp8 = weight.scalar_type() != at::kByte;
  const int64_t n = weight.size(1);
  const int64_t k = mxfp8 ? weight.size(2) : weight.size(2) * 2;
  TORCH_CHECK(n % kNTile == 0 && k % kKTile == 0, "N % 128 and K % 64 must be 0");
  if (mxfp8) {
    TORCH_CHECK(scales.size(-1) * 32 == k, "MXFP8 scales: e8m0 [E, N, K/32]");
  } else {
    TORCH_CHECK(amax && denominator && amax->scalar_type() == at::kFloat &&
                    denominator->scalar_type() == at::kFloat,
                "NVFP4: amax / denominator fp32");
  }
  const bool swiglu = gammas.has_value();
  const bool combine = comb_acc.has_value();
  TORCH_CHECK(!(swiglu && combine), "the combine epilogue is w2's (no gammas)");
  const bool out_f16 = out.scalar_type() == at::kHalf;
  TORCH_CHECK((out_f16 || out.scalar_type() == at::kBFloat16) && out.is_contiguous(),
              "out: contiguous bf16 or fp16");
  TORCH_CHECK(!out_f16 || swiglu, "fp16 output is the SwiGLU epilogue's");
  TORCH_CHECK(act.size(1) == k && out.size(1) == (swiglu ? n / 2 : n), "shape mismatch");
  TORCH_CHECK(tile_rows == 16 || tile_rows == 32 || tile_rows == 64 || tile_rows % 128 == 0,
              "tile_rows: 16, 32, 64 or a multiple of 128");
  TORCH_CHECK(max_ctas >= 1, "max_ctas >= 1");
  if (combine) {
    const int64_t t = out.size(0);
    TORCH_CHECK(t >= 1 && t <= (int64_t(1) << 26), "combine: out rows (T) in 1..2^26");
    TORCH_CHECK(comb_row_token && ws, "combine: comb_row_token and the zeroed workspace");
    TORCH_CHECK(comb_acc->scalar_type() == at::kFloat && comb_acc->is_contiguous() &&
                    comb_acc->dim() == 2 && comb_acc->size(0) == t && comb_acc->size(1) == n,
                "comb_acc: contiguous fp32 [T, N]");
    TORCH_CHECK(comb_row_token->scalar_type() == at::kInt && comb_row_token->is_contiguous() &&
                    comb_row_token->numel() >= max_ctas * tile_rows,
                "comb_row_token: contiguous int32 [rows]");
    TORCH_CHECK(ws->scalar_type() == at::kInt && ws->is_contiguous() && ws->numel() >= kWsInts &&
                    n / kNTile <= kMaxNBlocks,
                "ws: int32 [1024]");
  } else {
    TORCH_CHECK(out.size(0) >= max_ctas * tile_rows, "out rows < max_ctas * tile_rows");
  }
  TORCH_CHECK(max_ctas * tile_rows * k < (int64_t(1) << 31), "rows * K must fit in int32");
  if (row_token) {
    TORCH_CHECK(row_token->scalar_type() == at::kInt && row_token->is_contiguous() &&
                    row_token->numel() >= max_ctas * tile_rows,
                "row_token: contiguous int32 [rows]");
  } else {
    TORCH_CHECK(act.size(0) >= max_ctas * tile_rows, "act rows < max_ctas * tile_rows");
  }
  if (swiglu) {
    TORCH_CHECK(gammas->scalar_type() == at::kFloat && gammas->is_contiguous() &&
                    gammas->numel() >= max_ctas * tile_rows,
                "gammas: contiguous fp32 [rows]");
  }
  if (cfg == kAuto) cfg = inkling_moe_gemm_config(tile_rows);
  TORCH_CHECK(cfg >= kS && cfg <= kL, "cfg: 0 (auto), 1 (S), 2 (M) or 3 (L)");
  const int64_t chosen_bm = cfg == kS ? 32 : (cfg == kM ? 128 : 256);
  TORCH_CHECK(tile_rows < chosen_bm ? (chosen_bm % tile_rows == 0) : (tile_rows % chosen_bm == 0),
              "inkling_moe_gemm: tile_rows=", tile_rows, " incompatible with config BM=", chosen_bm);
  auto chunks = [&](int64_t bm) { return tile_rows >= bm ? max_ctas * (tile_rows / bm) : max_ctas; };
  const int64_t cs = chunks(32), cm = chunks(128), cl = chunks(256);
  GemmArgs p{};
  p.act = reinterpret_cast<const uint16_t*>(act.data_ptr());
  p.row_token = row_token ? row_token->data_ptr<int32_t>() : nullptr;
  p.weight = weight.data_ptr();
  p.scales = scales.data_ptr();
  p.amax = mxfp8 ? nullptr : amax->data_ptr<float>();
  p.denominator = mxfp8 ? nullptr : denominator->data_ptr<float>();
  p.tiles = tiles.data_ptr<int32_t>();
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.gammas = swiglu ? gammas->data_ptr<float>() : nullptr;
  p.gate_cap = float(gate_cap);
  p.up_cap = float(up_cap);
  p.max_ctas = int(max_ctas);
  p.tile_rows = int(tile_rows);
  p.n = int(n);
  p.k = int(k);
  if (combine) {
    p.comb_acc = comb_acc->data_ptr<float>();
    p.comb_row_token = comb_row_token->data_ptr<int32_t>();
    p.comb_count = ws->data_ptr<int>() + kWsCombine;
    p.t = int(out.size(0));
    p.chunks = int(chunks(chosen_bm));
  }
  // Chunks launched per config: tiles x (TILE / BM) when TILE >= BM, else
  // one per tile (most exit: only chunk-starting tiles run).
  auto stream = at::hip::getCurrentHIPStream();
  const int epi = swiglu ? (out_f16 ? kSwigluF16 : kSwigluBf16) : (combine ? kCombine : kPlain);
  auto by_epi = [&](auto mx, auto af) {
    constexpr bool kMx = decltype(mx)::value, kAf = decltype(af)::value;
    switch (epi) {
      case kPlain: launch_cfg<kMx, kPlain, kAf>(int(cfg), p, cs, cm, cl, stream); break;
      case kSwigluBf16: launch_cfg<kMx, kSwigluBf16, kAf>(int(cfg), p, cs, cm, cl, stream); break;
      case kSwigluF16: launch_cfg<kMx, kSwigluF16, kAf>(int(cfg), p, cs, cm, cl, stream); break;
      default: launch_cfg<kMx, kCombine, kAf>(int(cfg), p, cs, cm, cl, stream); break;
    }
  };
  if (mxfp8) {
    if (a_f16) by_epi(std::true_type{}, std::true_type{});
    else by_epi(std::true_type{}, std::false_type{});
  } else {
    if (a_f16) by_epi(std::false_type{}, std::true_type{});
    else by_epi(std::false_type{}, std::false_type{});
  }
}

}  // namespace strix
