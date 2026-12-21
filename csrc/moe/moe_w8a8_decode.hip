// SPDX-License-Identifier: GPL-3.0-only
// Decode-sized W8A8 int8 expert GEMM (<= 16 tokens: decode at 1-16 sequences,
// MTP / DFlash verify steps) over vLLM's compressed-tensors int8 MoE layout,
// signed int8 [E, N, K] experts with one fp32 scale per output channel. Every
// touched expert's weight rows are read once, for all of the tokens routed to
// it, at DRAM bandwidth; the arithmetic is the checkpoint's W8A8:
//
//   out[slot, n] = bf16(float(sum_k qa[slot, k] * w[e, n, k]) * sa[slot] * sw[e, n]
//                       (* topk_w[slot]))
//
// with exact int32 sums (v_dot4_i32_iu8). The int8 activations come from
// vLLM's prepare step (int8 rows + one fp32 scale per token), or arrive bf16
// and are quantized per row as the block stages them, with vLLM's
// per_token_quant_int8 rule: s = max(max|x|, 1e-10) / 127, q = round(x * (127 /
// max)), half away from zero, bit-exact to the Triton kernel as it compiles on
// gfx1151 (see q8). That is how the w2 GEMM reads the fused
// silu(gate) * up rows, so stock's separate quantize pass disappears.
//
// Routing. No moe_align_block_size: block (x, y) belongs to routed slot y (of
// T * top_k), and only the slot that is the first to name its expert runs; it
// gathers every slot routed to that expert into LDS, TB rows per pass, and
// streams the expert once per pass (one pass for real routings, which name an
// expert at most once per token; more only for degenerate ones). A slot whose
// id is outside [0, E) - vLLM gives CUDA-graph and DP padding tokens id -1 -
// gets a zero row, as Triton's fused_moe writes. The grid is (N / rows per
// block, T * top_k), from shapes only, so the launch can be captured in a CUDA
// graph.
//
// Weight stream. A wave reads 512 contiguous bytes of one weight row per load
// (32 lanes x 16 B; a row is NC = K / 512 loads), so every request is whole
// cache lines of one row and no layout change is needed: the prefill path
// (Triton or strix) keeps reading the same tensor. Each lane holds partial dot
// products for 32 / TB rows x TB tokens (TB = token count rounded up to a power
// of two), and one butterfly reduce-scatter (31 shuffles) leaves lane l with
// the full sum of row l / TB, token l % TB. A wave owns 32 weight rows; rows
// sharing a column offset and blocks with the same offset inside their expert
// start at rotated rows / chunks, so concurrent requests do not land on the
// same DRAM channels in lockstep (rows 512 B / 2 KiB apart, docs/kernels.md
// hardware notes).
//
// Register plans (all scratch-free, <= 18 KB of code per instantiation):
//   streamed   (TB * NC <= 16, R * NC >= 16; e.g. 1 token): every token's
//              16-byte activation slices in registers, a batch's R * NC row
//              loads issued back to back (15-28 in flight per wave);
//   pipelined  (smaller batches): G batches of weight rows in registers,
//              double-buffered, the next G loaded before this G's dot
//              products; activation slices from registers, or from LDS when
//              TB * NC > 16 (lane l reads bytes 16 l..16 l+15: no conflicts).
// Weight-row scales and routing weights are staged in LDS with the
// activations, so the epilogue never waits on a global load queued behind the
// weight stream.
//
// silu_mul: rows are vLLM's [gate (N/2); up (N/2)]. A batch holds R/2 gate rows
// and the matching up rows, so after the reduce lane l (gate) and lane l + 16
// (up) hold the same (row, token) pair. Both are rounded to bf16 as Triton
// stores intermediate_cache1, then vLLM's silu_and_mul: bf16(silu(g)) * u, and
// out is [slots, N/2].
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kWave = 32;
constexpr int kMaxTokens = 16;
constexpr int kChunk = 512;  // K bytes one wave load covers (32 lanes x 16 B)

__device__ __forceinline__ int dot16(const uint4& w, const uint4& a, int c) {
  c = __builtin_amdgcn_sudot4(true, (int)w.x, true, (int)a.x, c, false);
  c = __builtin_amdgcn_sudot4(true, (int)w.y, true, (int)a.y, c, false);
  c = __builtin_amdgcn_sudot4(true, (int)w.z, true, (int)a.z, c, false);
  return __builtin_amdgcn_sudot4(true, (int)w.w, true, (int)a.w, c, false);
}

// fp32 -> bf16 bits, round to nearest even.
__device__ __forceinline__ uint32_t bf16_bits(float v) {
  uint32_t u = __float_as_uint(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return u >> 16;
}

__device__ __forceinline__ float bf16_round(float v) {
  return __uint_as_float(bf16_bits(v) << 16);
}

__device__ __forceinline__ float bf16_lo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t p) { return __uint_as_float(p & 0xFFFF0000u); }

// vLLM's round(x * inv) as Triton 3.8 compiles it for gfx1151 (its LLVM
// fuses the product into llvm.round's expansion): t = trunc(fl(x * inv)), and
// the fraction tested against 0.5 is fma(x, inv, -t), from the exact product,
// not from the rounded one. A plain roundf(x * inv) leaves that choice to the
// HIP compiler: the image's clang did not fuse, and 8 of 8192 values (products
// that round onto k + 0.5) came out one step off vLLM's. Spelled out here, the
// result does not depend on contraction.
__device__ __forceinline__ uint32_t q8(float x, float inv) {
  const float p = __fmul_rn(x, inv);
  const float t = truncf(p);
  const float frac = __builtin_fmaf(x, inv, -t);
  const float r = t + copysignf(fabsf(frac) >= 0.5f ? 1.f : 0.f, p);
  const float q = fminf(fmaxf(r, -127.f), 127.f);
  return (uint32_t)((int)q) & 0xFFu;
}

// Two bf16 -> two int8 bytes (bits 0-7, 8-15).
__device__ __forceinline__ uint32_t q8x2(uint32_t p, float inv) {
  return q8(bf16_lo(p), inv) | (q8(bf16_hi(p), inv) << 8);
}

__device__ __forceinline__ float amax8(const uint4& v) {
  const float a = fmaxf(fmaxf(fabsf(bf16_lo(v.x)), fabsf(bf16_hi(v.x))),
                        fmaxf(fabsf(bf16_lo(v.y)), fabsf(bf16_hi(v.y))));
  const float b = fmaxf(fmaxf(fabsf(bf16_lo(v.z)), fabsf(bf16_hi(v.z))),
                        fmaxf(fabsf(bf16_lo(v.w)), fabsf(bf16_hi(v.w))));
  return fmaxf(a, b);
}

// One butterfly stage: lanes with bit W set keep values [W, 2W), the others
// [0, W), each adding its partner's copy (W a compile-time constant, so the
// array stays in registers).
template <int W>
__device__ __forceinline__ void reduce_stage(int (&a)[32], int lane) {
  const bool hi = lane & W;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const int keep = hi ? a[i + W] : a[i];
    const int send = hi ? a[i] : a[i + W];
    a[i] = keep + __shfl_xor(send, W, kWave);
  }
}

// 32 partial sums per lane -> lane l holds the wave's sum of value l.
__device__ __forceinline__ int reduce_scatter32(int (&a)[32], int lane) {
  reduce_stage<16>(a, lane);
  reduce_stage<8>(a, lane);
  reduce_stage<4>(a, lane);
  reduce_stage<2>(a, lane);
  reduce_stage<1>(a, lane);
  return a[0];
}

template <int TB>
constexpr int waves_for() {
  return TB >= 8 ? 4 : 2;
}

template <int TB, int NC, bool SILU>
__global__ __launch_bounds__(waves_for<TB>() * kWave) void moe_w8a8_decode_kernel(
    uint16_t* __restrict__ out, int64_t ldo,
    const void* __restrict__ act, int64_t lda,  // elements per activation row
    const float* __restrict__ act_scale,        // int8 act: one per row; null: bf16 act
    const int8_t* __restrict__ w, int64_t w_es, int64_t w_ld,  // bytes
    const float* __restrict__ w_scale,                         // [E, N]
    const int32_t* __restrict__ topk_ids, int slots, int a_top_k,
    const float* __restrict__ topk_w, int n, int num_experts) {
  constexpr int kWaves = waves_for<TB>();
  constexpr int kThreads = kWaves * kWave;
  constexpr int kBlockRows = kWaves * 32;  // weight rows per block
  constexpr int R = 32 / TB;               // weight rows per batch (R * TB = 32 sums)
  constexpr int NB = TB;                   // batches per wave: R * NB = 32 rows
  constexpr int kRowU4 = NC * kChunk / 16;
  // Activation slices in registers (TB * NC uint4) when they fit.
  constexpr bool kActRegs = TB * NC <= 16;
  // Streamed: a batch is >= 16 row loads, issued back to back. Pipelined:
  // smaller batches, G at a time, the next G's rows loaded before this G's
  // dot products (double-buffered registers).
  constexpr bool kStream = kActRegs && R * NC >= 16;
  constexpr int G = R * NC >= 8 ? 1 : 8 / (R * NC);
  static_assert(kStream || R * NC * G <= 16, "no register plan for this (TB, NC)");
  static_assert(NB % G == 0, "batches per group");

  __shared__ uint4 s_act[TB * kRowU4];  // int8 activation rows
  __shared__ float s_as[TB];            // their scales
  __shared__ float s_tw[TB];            // their routing weights (w2)
  __shared__ int s_slot[TB];            // their routed slots
  __shared__ float s_ws[kBlockRows];    // the block's weight-row scales
  __shared__ int s_info[2];             // rows, leader

  const int tid = threadIdx.x, lane = tid % kWave;
  // Wave-uniform, so the row addresses are scalar arithmetic.
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int slot0 = blockIdx.y;
  const int e = topk_ids[slot0];

  // Block rows. Local index li in [0, kBlockRows): without silu the rows
  // r0 + li; with silu li < kBlockRows / 2 is gate row r0 + li and the rest
  // the matching up rows.
  constexpr int kHalfRows = SILU ? kBlockRows / 2 : kBlockRows;
  const int half_n = n / 2;
  const int r0 = blockIdx.x * kHalfRows;

  // A slot with no expert (vLLM routes CUDA-graph / DP padding tokens to -1,
  // VLLM_MOE_SKIP_PADDING) or an id past the table: zeros, as Triton's
  // fused_moe writes for off_experts == -1, so moe_sum adds nothing for it.
  if (e < 0 || e >= num_experts) {
    for (int c = tid; c < kHalfRows; c += kThreads) out[(int64_t)slot0 * ldo + r0 + c] = 0;
    return;
  }
  const int8_t* we = w + (int64_t)e * w_es;

  // Slot y's rank is the number of earlier slots naming expert e. Slots of
  // rank 0, TB, 2 TB, ... run the expert for themselves and the next TB - 1
  // slots naming it. A real router names an expert at most once per token, so
  // with T <= TB one block per touched expert streams it; any other routing
  // (one expert named by every slot) still works, with one block per TB slots.
  if (wave == 0) {
    int rank = 0;
    for (int base = 0; base < slot0; base += kWave) {
      const int j = base + lane;
      rank += __builtin_popcount(__builtin_amdgcn_ballot_w32(j < slot0 && topk_ids[j] == e));
    }
    int cnt = 0;  // slots from slot0 on naming e, the first TB of them gathered
    for (int base = slot0; base < slots && cnt < TB; base += kWave) {
      const int j = base + lane;
      const bool m = j < slots && topk_ids[j] == e;
      const uint32_t mask = __builtin_amdgcn_ballot_w32(m);
      const int pos = cnt + (int)__builtin_amdgcn_mbcnt_lo(mask, 0u);
      if (m && pos < TB) s_slot[pos] = j;
      cnt += __builtin_popcount(mask);
    }
    if (lane == 0) {
      s_info[0] = min(cnt, TB);
      s_info[1] = rank % TB == 0;
    }
  }
  strix::barrier();
  if (!s_info[1]) return;
  const int nrows = s_info[0];

  // Stage the expert's activation rows as int8, the scales of the block's
  // weight rows and the rows' routing weights (all in LDS, so the epilogue
  // never waits on a global load queued behind the weight stream).
  for (int li = tid; li < kBlockRows; li += kThreads) {
    const int row = li < kHalfRows ? r0 + li : half_n + r0 + li - kHalfRows;
    s_ws[li] = w_scale[(int64_t)e * n + row];
  }
  if (tid < nrows) s_tw[tid] = topk_w ? topk_w[s_slot[tid]] : 1.f;
  if (act_scale) {
    const int8_t* a8 = static_cast<const int8_t*>(act);
    for (int i = tid; i < nrows * kRowU4; i += kThreads) {
      const int r = i / kRowU4, v = i % kRowU4;
      const int64_t arow = s_slot[r] / a_top_k;
      s_act[i] = reinterpret_cast<const uint4*>(a8 + arow * lda)[v];
    }
    if (tid < nrows) s_as[tid] = act_scale[s_slot[tid] / a_top_k];
  } else {
    const uint16_t* ab = static_cast<const uint16_t*>(act);
    for (int r = wave; r < nrows; r += kWaves) {
      const int64_t arow = s_slot[r] / a_top_k;
      const uint4* src = reinterpret_cast<const uint4*>(ab + arow * lda);
      uint4 v[2 * NC];
      float amax = 0.f;
#pragma unroll
      for (int p = 0; p < 2 * NC; ++p) {
        v[p] = src[p * kWave + lane];
        amax = fmaxf(amax, amax8(v[p]));
      }
      amax = fmaxf(amax, __shfl_xor(amax, 16, kWave));
      amax = fmaxf(amax, __shfl_xor(amax, 8, kWave));
      amax = fmaxf(amax, __shfl_xor(amax, 4, kWave));
      amax = fmaxf(amax, __shfl_xor(amax, 2, kWave));
      amax = fmaxf(amax, __shfl_xor(amax, 1, kWave));
      amax = fmaxf(amax, 1e-10f);
      const float inv = __fdiv_rn(127.f, amax);  // correctly rounded, as Triton's
      uint2* dst = reinterpret_cast<uint2*>(s_act + r * kRowU4);
#pragma unroll
      for (int p = 0; p < 2 * NC; ++p) {
        dst[p * kWave + lane] =
            make_uint2(q8x2(v[p].x, inv) | (q8x2(v[p].y, inv) << 16),
                       q8x2(v[p].z, inv) | (q8x2(v[p].w, inv) << 16));
      }
      if (lane == 0) s_as[r] = __fdiv_rn(amax, 127.f);
    }
  }
  strix::barrier();

  // This wave's 32 rows (silu: 16 gate rows and their up rows) in NB batches
  // of R; batch order, row order inside a batch and chunk order are rotated
  // per wave and block.
  constexpr int H = SILU ? R / 2 : R;  // rows per half of a batch
  constexpr int kWaveRows = SILU ? 16 : 32;
  const uint32_t rot = blockIdx.x * 5u + blockIdx.y * 7u + wave * 3u;
  const int rot_r = rot & (H - 1);
  const int rot_b = (rot >> 2) & (NB - 1);
  const int rot_c = (rot >> 1) & (NC - 1);
  // (b, rb) -> index into the half (gate rows, or all rows without silu).
  auto half_idx = [&](int b, int rb) -> int {
    const int idx = SILU && rb >= H ? rb - H : rb;
    return wave * kWaveRows + b * H + ((idx + rot_r) & (H - 1));
  };
  auto row_ptr = [&](int b, int rb) {
    const int row = r0 + half_idx(b, rb) + (SILU && rb >= H ? half_n : 0);
    return reinterpret_cast<const uint4*>(we + (int64_t)row * w_ld);
  };
  auto chunk = [&](int j) { return ((j + rot_c) & (NC - 1)) * kWave + lane; };
  auto batch = [&](int bi) { return (bi + rot_b) & (NB - 1); };

  auto epilogue = [&](int b, int s) {
    const int rb = lane / TB, t = lane % TB;
    const bool up = SILU && rb >= H;
    const int hi = half_idx(b, rb);
    const int row = r0 + hi;  // the gate row (the output column) with silu
    const float v = (float)s * s_as[t] * s_ws[hi + (up ? kHalfRows : 0)];
    if constexpr (SILU) {
      const float g = bf16_round(v);  // gate (lanes < 16) or up
      const float u = __shfl_xor(g, 16, kWave);
      if (lane < 16 && t < nrows) {
        const float a = bf16_round(g / (1.f + expf(-g)));
        out[(int64_t)s_slot[t] * ldo + row] = (uint16_t)bf16_bits(a * u);
      }
    } else if (t < nrows) {
      out[(int64_t)s_slot[t] * ldo + row] = (uint16_t)bf16_bits(v * s_tw[t]);
    }
  };

  uint4 ar[kActRegs ? TB : 1][NC];
  if constexpr (kActRegs) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
#pragma unroll
      for (int j = 0; j < NC; ++j) {
        ar[t][j] = t < nrows ? s_act[t * kRowU4 + chunk(j)] : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }

  if constexpr (kStream) {
    for (int bi = 0; bi < NB; ++bi) {
      const int b = batch(bi);
      int acc[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) acc[i] = 0;
#pragma unroll
      for (int rb = 0; rb < R; ++rb) {
        const uint4* wr = row_ptr(b, rb);
        uint4 wv[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) wv[j] = wr[chunk(j)];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
#pragma unroll
          for (int j = 0; j < NC; ++j) acc[rb * TB + t] = dot16(wv[j], ar[t][j], acc[rb * TB + t]);
        }
      }
      epilogue(b, reduce_scatter32(acc, lane));
    }
  } else {
    uint4 wc[G][R][NC], wn[G][R][NC];
    auto load = [&](uint4 (&dst)[G][R][NC], int bi0) {
#pragma unroll
      for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int rb = 0; rb < R; ++rb) {
          const uint4* wr = row_ptr(batch(bi0 + g), rb);
#pragma unroll
          for (int j = 0; j < NC; ++j) dst[g][rb][j] = wr[chunk(j)];
        }
      }
    };
    load(wc, 0);
    for (int bi0 = 0; bi0 < NB; bi0 += G) {
      if (bi0 + G < NB) load(wn, bi0 + G);  // in flight across this group's math
#pragma unroll
      for (int g = 0; g < G; ++g) {
        int acc[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0;
#pragma unroll
        for (int t = 0; t < TB; ++t) {
          if (kActRegs || t < nrows) {  // uniform
#pragma unroll
            for (int j = 0; j < NC; ++j) {
              const uint4 a = kActRegs ? ar[t][j] : s_act[t * kRowU4 + chunk(j)];
#pragma unroll
              for (int rb = 0; rb < R; ++rb) {
                acc[rb * TB + t] = dot16(wc[g][rb][j], a, acc[rb * TB + t]);
              }
            }
          }
        }
        epilogue(batch(bi0 + g), reduce_scatter32(acc, lane));
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int rb = 0; rb < R; ++rb) {
#pragma unroll
          for (int j = 0; j < NC; ++j) wc[g][rb][j] = wn[g][rb][j];
        }
      }
    }
  }
}

template <int TB, int NC>
void launch(uint16_t* out, int64_t ldo, const void* act, int64_t lda, const float* act_scale,
            const int8_t* w, int64_t w_es, int64_t w_ld, const float* w_scale,
            const int32_t* topk_ids, int slots, int a_top_k, const float* topk_w, int n,
            int num_experts, bool silu, hipStream_t stream) {
  constexpr int kWaves = waves_for<TB>();
  const dim3 grid(n / (kWaves * 32), slots);
  auto kernel = silu ? moe_w8a8_decode_kernel<TB, NC, true> : moe_w8a8_decode_kernel<TB, NC, false>;
  hipLaunchKernelGGL(kernel, grid, dim3(kWaves * kWave), 0, stream, out, ldo, act, lda, act_scale,
                     w, w_es, w_ld, w_scale, topk_ids, slots, a_top_k, topk_w, n,
                     num_experts);
}

template <int TB>
void launch_nc(int nc, uint16_t* out, int64_t ldo, const void* act, int64_t lda,
               const float* act_scale, const int8_t* w, int64_t w_es, int64_t w_ld,
               const float* w_scale, const int32_t* topk_ids, int slots, int a_top_k,
               const float* topk_w, int n, int num_experts, bool silu, hipStream_t stream) {
  switch (nc) {
    case 1:
      return launch<TB, 1>(out, ldo, act, lda, act_scale, w, w_es, w_ld, w_scale, topk_ids,
                           slots, a_top_k, topk_w, n, num_experts, silu, stream);
    case 2:
      return launch<TB, 2>(out, ldo, act, lda, act_scale, w, w_es, w_ld, w_scale, topk_ids,
                           slots, a_top_k, topk_w, n, num_experts, silu, stream);
    default:
      return launch<TB, 4>(out, ldo, act, lda, act_scale, w, w_es, w_ld, w_scale, topk_ids,
                           slots, a_top_k, topk_w, n, num_experts, silu, stream);
  }
}

bool aligned16(const torch::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

}  // namespace

void moe_w8a8_decode(torch::Tensor& out, const torch::Tensor& act,
                     const std::optional<torch::Tensor>& act_scale, const torch::Tensor& w,
                     const torch::Tensor& w_scale, const torch::Tensor& topk_ids,
                     const std::optional<torch::Tensor>& topk_weights, int64_t a_top_k,
                     bool silu_mul) {
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.dim() == 2 &&
                  topk_ids.is_contiguous(),
              "topk_ids: contiguous int32 [T, top_k]");
  const int64_t tokens = topk_ids.size(0), slots = tokens * topk_ids.size(1);
  TORCH_CHECK(tokens <= kMaxTokens, "moe_w8a8_decode takes at most 16 tokens");
  if (slots == 0) return;
  TORCH_CHECK(w.scalar_type() == at::kChar && w.dim() == 3 && w.stride(2) == 1 &&
                  w.stride(1) % 16 == 0 && w.stride(0) % 16 == 0 && aligned16(w),
              "w: int8 [E, N, K], unit K stride, 16-byte aligned rows");
  const int64_t e = w.size(0), n = w.size(1), k = w.size(2);
  TORCH_CHECK(k % kChunk == 0 && (k / kChunk == 1 || k / kChunk == 2 || k / kChunk == 4),
              "K must be 512, 1024 or 2048");
  TORCH_CHECK(n % 128 == 0, "N must be a multiple of 128");
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat && w_scale.is_contiguous() &&
                  w_scale.numel() == e * n,
              "w_scale: contiguous fp32, one per output channel ([E, N] or [E, N, 1])");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.stride(1) == 1 &&
                  out.size(0) >= slots && out.size(1) == (silu_mul ? n / 2 : n),
              "out: bf16 [>= T * top_k, silu_mul ? N / 2 : N] with unit column stride");
  TORCH_CHECK(act.dim() == 2 && act.stride(1) == 1 && act.size(1) == k && aligned16(act),
              "act: [rows, K], unit column stride, 16-byte aligned");
  TORCH_CHECK(a_top_k >= 1 && (slots - 1) / a_top_k < act.size(0),
              "act has fewer rows than T * top_k / a_top_k");
  const bool i8 = act.scalar_type() == at::kChar;
  if (i8) {
    TORCH_CHECK(act.stride(0) % 16 == 0, "int8 act rows must be 16-byte aligned");
    TORCH_CHECK(act_scale.has_value() && act_scale->scalar_type() == at::kFloat &&
                    act_scale->is_contiguous() && act_scale->numel() >= act.size(0),
                "int8 act needs fp32 act_scale, one per row");
  } else {
    TORCH_CHECK(act.scalar_type() == at::kBFloat16 && act.stride(0) % 8 == 0,
                "act: int8 (with act_scale) or bf16 with 16-byte aligned rows");
    TORCH_CHECK(!act_scale.has_value(), "bf16 act is quantized per row here: no act_scale");
  }
  if (topk_weights) {
    TORCH_CHECK(!silu_mul, "topk_weights apply to the w2 GEMM (silu_mul=False)");
    TORCH_CHECK(topk_weights->scalar_type() == at::kFloat && topk_weights->is_contiguous() &&
                    topk_weights->numel() >= slots,
                "topk_weights: contiguous fp32 [T * top_k]");
  }

  const int tb = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : tokens <= 8 ? 8 : 16;
  const int nc = int(k / kChunk);
  auto stream = at::hip::getCurrentHIPStream();
  auto* o = reinterpret_cast<uint16_t*>(out.data_ptr());
  const float* as = i8 ? act_scale->data_ptr<float>() : nullptr;
  const auto* wp = reinterpret_cast<const int8_t*>(w.data_ptr());
  const float* tw = topk_weights ? topk_weights->data_ptr<float>() : nullptr;
#define STRIX_W8A8_DECODE(TB)                                                                \
  launch_nc<TB>(nc, o, out.stride(0), act.data_ptr(), act.stride(0), as, wp, w.stride(0),    \
                w.stride(1), w_scale.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),        \
                int(slots), int(a_top_k), tw, int(n), int(e), silu_mul, stream)
  switch (tb) {
    case 1: STRIX_W8A8_DECODE(1); break;
    case 2: STRIX_W8A8_DECODE(2); break;
    case 4: STRIX_W8A8_DECODE(4); break;
    case 8: STRIX_W8A8_DECODE(8); break;
    default: STRIX_W8A8_DECODE(16); break;
  }
#undef STRIX_W8A8_DECODE
}

}  // namespace strix
