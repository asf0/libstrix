// SPDX-License-Identifier: GPL-3.0-only
// Grouped W8A8 int8 expert GEMM at prefill sizes over vLLM's
// moe_align_block_size layout, on the iu8 WMMA, in the checkpoint's own
// arithmetic (compressed-tensors int8 MoE: signed int8 [E, N, K] weights, one
// fp32 scale per output channel, int8 activations with one scale per token):
//
//   v[sid, n] = float(sum_k qa[sid / top_k, k] * w[e, n, k]) * sa[sid / top_k] * sw[e, n]
//
// with an exact int32 sum, then what vLLM's Triton fused_moe + silu_and_mul do
// with it (the same epilogue as moe_w8a8_decode.hip):
//   silu_mul: g = bf16(v_gate), u = bf16(v_up) (Triton stores
//             intermediate_cache1 as bf16), out = bf16(bf16(silu(g)) * u);
//   else:     out = bf16(v * topk_w[sid]).
// Activations come quantized per token by moe_act_quant_tok_i8 below (vLLM's
// per_token_quant_int8 rule, bit-exact: the decode kernel's q8), or straight
// from vLLM's prepare step. The iu8 WMMA runs at the bf16 WMMA's rate, and the
// weights go from global memory to LDS to the WMMA as they are stored: the
// K loop holds no per-weight ALU at all (the bf16-staging kernels spend ~2.5-6
// VALU per weight there), and half the LDS bytes per WMMA of a bf16 tile.
//
// Layout and loop follow the V2 staging kernels (moe_v2.h): 16-row
// fragments interleaved over the wave rows, fragments past a wave row's last
// valid row not run (moe_live_*), per-thread 32-bit byte offsets computed once
// (a padding row reads token 0's row: its results are never written), and the
// occupancy the LDS allows. LDS holds each K step as [k-tile][row] 16-byte
// pieces (a lane's 16 k values of one row are one 16-byte read; planes padded
// by 16 bytes so the staging stores of one row's 4 pieces fall on different
// banks), double-buffered, one barrier per K step.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"
#include "moe_v2.h"

namespace strix {
namespace {

constexpr int kBK = 64;          // K bytes per main-loop step
constexpr int kKT = kBK / 16;    // 16-wide WMMA k-tiles per step

typedef int32_t v4i32 __attribute__((ext_vector_type(4)));
typedef int32_t v8i32 __attribute__((ext_vector_type(8)));

// fp32 -> bf16 bits, round to nearest even (moe_w8a8_decode.hip).
__device__ __forceinline__ uint32_t w8a8_bf16_bits(float v) {
  uint32_t u = __float_as_uint(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return u >> 16;
}
__device__ __forceinline__ float w8a8_bf16_round(float v) {
  return __uint_as_float(w8a8_bf16_bits(v) << 16);
}

// vLLM's per-token round(x * inv) as Triton compiles it for gfx1151: the decode
// kernel's q8 (moe_w8a8_decode.hip), copied so that this file does not depend
// on its internals.
__device__ __forceinline__ uint32_t w8a8_q8(float x, float inv) {
  const float p = __fmul_rn(x, inv);
  const float t = truncf(p);
  const float frac = __builtin_fmaf(x, inv, -t);
  const float r = t + copysignf(fabsf(frac) >= 0.5f ? 1.f : 0.f, p);
  const float q = fminf(fmaxf(r, -127.f), 127.f);
  return (uint32_t)((int)q) & 0xFFu;
}
__device__ __forceinline__ float w8a8_lo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float w8a8_hi(uint32_t p) { return __uint_as_float(p & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t w8a8_q8x2(uint32_t p, float inv) {
  return w8a8_q8(w8a8_lo(p), inv) | (w8a8_q8(w8a8_hi(p), inv) << 8);
}

// One wave per row: s = max(max|x|, 1e-10) / 127, q = round(x * (127 / amax)),
// both divisions correctly rounded (as moe_w8a8_decode stages bf16 rows).
template <int T>
__global__ __launch_bounds__(T) void moe_act_quant_tok_i8_kernel(
    const uint16_t* __restrict__ x, int64_t ldx, int8_t* __restrict__ q,
    int64_t ldq, float* __restrict__ s, int64_t rows, int k_dim) {
  const int64_t row = int64_t(blockIdx.x) * (T / kWave) + threadIdx.x / kWave;
  if (row >= rows) return;  // whole waves leave together
  const int lane = threadIdx.x % kWave;
  const int chunks = k_dim / 8;
  const uint4* src = reinterpret_cast<const uint4*>(x + row * ldx);
  float amax = 0.f;
  for (int c = lane; c < chunks; c += kWave) {
    const uint4 v = src[c];
    const uint32_t wd[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      amax = fmaxf(amax, fmaxf(fabsf(w8a8_lo(wd[i])), fabsf(w8a8_hi(wd[i]))));
  }
  amax = fmaxf(amax, __shfl_xor(amax, 16, kWave));
  amax = fmaxf(amax, __shfl_xor(amax, 8, kWave));
  amax = fmaxf(amax, __shfl_xor(amax, 4, kWave));
  amax = fmaxf(amax, __shfl_xor(amax, 2, kWave));
  amax = fmaxf(amax, __shfl_xor(amax, 1, kWave));
  amax = fmaxf(amax, 1e-10f);
  const float inv = __fdiv_rn(127.f, amax);
  uint2* dst = reinterpret_cast<uint2*>(q + row * ldq);
  for (int c = lane; c < chunks; c += kWave) {
    const uint4 v = src[c];
    dst[c] = make_uint2(w8a8_q8x2(v.x, inv) | (w8a8_q8x2(v.y, inv) << 16),
                        w8a8_q8x2(v.z, inv) | (w8a8_q8x2(v.w, inv) << 16));
  }
  if (lane == 0) s[row] = __fdiv_rn(amax, 127.f);
}

template <int BM, int BN>
constexpr int w8a8_lds() {
  // Two stages of [k-tile][row] pieces (planes padded by 16 B), s_sid, s_sa,
  // s_live.
  return 2 * kKT * (BM + BN + 2) * 16 + BM * 8 + 4 * ((BM + 31) / 32) + 16;
}

template <int BM, int BN, int WAVES_M, int WAVES_N, bool SILU>
__global__ __launch_bounds__(WAVES_M* WAVES_N* kWave)
__attribute__((amdgpu_waves_per_eu(moe_v2_waves<WAVES_M * WAVES_N * kWave>(w8a8_lds<BM, BN>()))))
void moe_gemm_w8a8_kernel(
    uint16_t* __restrict__ c, const int8_t* __restrict__ qa,
    const float* __restrict__ sa, const int8_t* __restrict__ w,
    const float* __restrict__ w_scale, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded, const float* __restrict__ topk_w,
    int64_t num_valid, int top_k, int k_dim, int64_t lda, int64_t ldw,
    int64_t w_expert_stride, int64_t ldc, int n, int n_half) {
  constexpr int kThreads = WAVES_M * WAVES_N * kWave;
  constexpr int TM = BM / WAVES_M, TN = BN / WAVES_N;
  constexpr int FM = TM / 16, FN = TN / 16;
  constexpr int kPlaneA = BM * 16 + 16, kPlaneB = BN * 16 + 16;  // bytes
  constexpr int kStage = kKT * (kPlaneA + kPlaneB);
  constexpr int kChunksA = BM * kKT, kChunksB = BN * kKT;  // 16-byte pieces
  constexpr int kLoadsA = (kChunksA + kThreads - 1) / kThreads;
  constexpr int kLoadsB = (kChunksB + kThreads - 1) / kThreads;
  static_assert(FM >= 1 && FN >= 1 && TM % 16 == 0 && TN % 16 == 0);
  static_assert(kThreads >= BM, "liveness: one thread per row");
  static_assert(!SILU || (WAVES_N % 2 == 0 && BM * (BN / 2) * 4 <= 2 * kStage),
                "the fused and-mul epilogue needs an even wave split and LDS "
                "for the up half");
  __shared__ __attribute__((aligned(16))) int8_t s_buf[2 * kStage];
  __shared__ int32_t s_sid[BM];
  __shared__ float s_sa[BM];
  __shared__ uint32_t s_live[(BM + 31) / 32];

  const int mb = blockIdx.y;
  if (mb * BM >= *num_post_padded) return;
  const int expert = expert_ids[mb];
  if (expert < 0) return;
  const int n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;
  const int32_t* blk = sorted_ids + int64_t(mb) * BM;
  auto has_a = [&](int i) { return kChunksA % kThreads == 0 || tid + i * kThreads < kChunksA; };
  auto has_b = [&](int i) { return kChunksB % kThreads == 0 || tid + i * kThreads < kChunksB; };

  for (int i = tid; i < BM; i += kThreads) {
    const int32_t sid = blk[i];
    const bool ok = sid < num_valid;
    s_sid[i] = ok ? sid : -1;
    s_sa[i] = ok ? sa[sid / top_k] : 0.f;
  }
  moe_live_ballot<BM>(s_live, tid < BM && blk[tid] < num_valid, tid);

  // Tile row brow -> W row (silu: gate rows n0/2.., then the matching up rows).
  auto w_row = [&](int brow) -> int64_t {
    const int64_t base = SILU ? n0 / 2 : n0;
    const bool up = SILU && brow >= BN / 2;
    return base + (up ? int64_t(n_half - BN / 2) : 0) + brow;
  };
  // Piece ch of a step: k-tile ch % kKT of tile row ch / kKT (a row's pieces
  // are read by consecutive threads).
  uint32_t aoff[kLoadsA], woff[kLoadsB];
#pragma unroll
  for (int i = 0; i < kLoadsA; ++i) {
    const int ch = tid + i * kThreads;
    aoff[i] = 0;
    if (has_a(i)) {
      const int32_t sid = blk[ch / kKT];
      const int64_t row = sid < num_valid ? sid / top_k : 0;
      aoff[i] = uint32_t(row * lda + (ch % kKT) * 16);
    }
  }
#pragma unroll
  for (int i = 0; i < kLoadsB; ++i) {
    const int ch = tid + i * kThreads;
    woff[i] = uint32_t(w_row(ch / kKT) * ldw + (ch % kKT) * 16);
  }
  // This wave's weight-row scales (the output columns' sw).
  float sw[FN];
#pragma unroll
  for (int j = 0; j < FN; ++j)
    sw[j] = w_scale[int64_t(expert) * n + w_row(wn * TN + j * 16 + acc_col(lane))];
  __syncthreads();
  const int nl = moe_live_frags_read<BM, WAVES_M, FM>(s_live, wm);
  auto frow = [&](int i) { return (i * WAVES_M + wm) * 16; };

  const int8_t* wexp = w + int64_t(expert) * w_expert_stride;
  v4i32 ra[kLoadsA], rb[kLoadsB];
  auto load = [&](int k0) {
    const int8_t* ak = qa + k0;
    const int8_t* wk = wexp + k0;
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i)
      if (has_a(i)) ra[i] = *reinterpret_cast<const v4i32*>(ak + aoff[i]);
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i)
      if (has_b(i)) rb[i] = *reinterpret_cast<const v4i32*>(wk + woff[i]);
  };
  auto store = [&](int st) {
    int8_t* sa_ = s_buf + st * kStage;
    int8_t* sb_ = sa_ + kKT * kPlaneA;
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int ch = tid + i * kThreads;
      if (has_a(i))
        *reinterpret_cast<v4i32*>(sa_ + (ch % kKT) * kPlaneA + (ch / kKT) * 16) = ra[i];
    }
#pragma unroll
    for (int i = 0; i < kLoadsB; ++i) {
      const int ch = tid + i * kThreads;
      if (has_b(i))
        *reinterpret_cast<v4i32*>(sb_ + (ch % kKT) * kPlaneB + (ch / kKT) * 16) = rb[i];
    }
  };

  v8i32 acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) acc[i][j] = v8i32{0, 0, 0, 0, 0, 0, 0, 0};

  load(0);
  store(0);
  __syncthreads();
  auto kloop = [&]<int NL>() {
    int stage = 0;
    for (int k0 = 0; k0 < k_dim; k0 += kBK) {
      const bool more = k0 + kBK < k_dim;
      if (more) load(k0 + kBK);
      if constexpr (NL > 0) {
        const int8_t* sa_ = s_buf + stage * kStage;
        const int8_t* sb_ = sa_ + kKT * kPlaneA;
#pragma unroll
        for (int t = 0; t < kKT; ++t) {
          v4i32 fb[FN];
#pragma unroll
          for (int j = 0; j < FN; ++j)
            fb[j] = *reinterpret_cast<const v4i32*>(
                sb_ + t * kPlaneB + (wn * TN + j * 16 + lane % 16) * 16);
#pragma unroll
          for (int i = 0; i < NL; ++i) {
            const v4i32 fa = *reinterpret_cast<const v4i32*>(
                sa_ + t * kPlaneA + (frow(i) + lane % 16) * 16);
#pragma unroll
            for (int j = 0; j < FN; ++j)
              acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, true, fb[j],
                                                                     acc[i][j], false);
          }
        }
      }
      if (more) store(stage ^ 1);
      __syncthreads();
      stage ^= 1;
    }
  };
  moe_with_nl<FM>(nl, kloop);

  // acc[i][j][e] = sum for block row frow(i) + acc_row(e), column wn*TN + j*16 + col.
  auto value = [&](int i, int j, int e) {
    return float(acc[i][j][e]) * s_sa[frow(i) + acc_row(e, lane)] * sw[j];
  };
  if constexpr (SILU) {
    constexpr int kHalf = BN / 2;
    float* s_up = reinterpret_cast<float*>(s_buf);  // [BM][BN/2], bf16-rounded
    const bool up = wn >= WAVES_N / 2;
    const int col0 = (up ? wn - WAVES_N / 2 : wn) * TN;
    if (up) {
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e)
#pragma unroll
          for (int j = 0; j < FN; ++j)
            s_up[(frow(i) + acc_row(e, lane)) * kHalf + col0 + j * 16 + acc_col(lane)] =
                w8a8_bf16_round(value(i, j, e));
    }
    __syncthreads();
    if (!up) {
#pragma unroll
      for (int i = 0; i < FM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int r = frow(i) + acc_row(e, lane);
          const int32_t sid = s_sid[r];
          if (sid < 0) continue;
          uint16_t* crow = c + int64_t(sid) * ldc + n0 / 2 + col0 + acc_col(lane);
#pragma unroll
          for (int j = 0; j < FN; ++j) {
            const float g = w8a8_bf16_round(value(i, j, e));
            const float u = s_up[r * kHalf + col0 + j * 16 + acc_col(lane)];
            const float a = w8a8_bf16_round(g / (1.f + expf(-g)));
            crow[j * 16] = static_cast<uint16_t>(w8a8_bf16_bits(a * u));
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < FM; ++i) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int32_t sid = s_sid[frow(i) + acc_row(e, lane)];
        if (sid < 0) continue;
        const float tw = topk_w ? topk_w[sid] : 1.f;
        uint16_t* crow = c + int64_t(sid) * ldc + n0 + wn * TN + acc_col(lane);
#pragma unroll
        for (int j = 0; j < FN; ++j)
          crow[j * 16] = static_cast<uint16_t>(w8a8_bf16_bits(value(i, j, e) * tw));
      }
    }
  }
}

}  // namespace

// x: [rows, K] bf16 (unit last stride, 16-byte aligned rows); q: [rows, K]
// int8 (unit last stride, 8-byte aligned rows); s: [rows] fp32. vLLM's
// per_token_quant_int8, bit-exact (see moe_w8a8_decode.hip q8).
void moe_act_quant_tok_i8(const torch::Tensor& x, torch::Tensor& q, torch::Tensor& s) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && q.scalar_type() == at::kChar &&
                  s.scalar_type() == at::kFloat,
              "moe_act_quant_tok_i8: x bf16, q int8, s fp32");
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 8 == 0,
              "x must be 2-D with 16-byte aligned rows");
  const int64_t rows = x.size(0), k = x.size(1);
  TORCH_CHECK(k % 8 == 0, "K must be a multiple of 8");
  TORCH_CHECK(q.dim() == 2 && q.size(0) == rows && q.size(1) == k && q.stride(1) == 1 &&
                  q.stride(0) % 8 == 0,
              "q must be [rows, K] with 8-byte aligned rows");
  TORCH_CHECK(s.is_contiguous() && s.numel() == rows, "s must be contiguous [rows]");
  if (rows == 0) return;
  constexpr int T = 256;
  moe_act_quant_tok_i8_kernel<T>
      <<<dim3((rows + T / kWave - 1) / (T / kWave)), T, 0,
         at::hip::getCurrentHIPStream()>>>(
          reinterpret_cast<const uint16_t*>(x.data_ptr()), x.stride(0),
          q.data_ptr<int8_t>(), q.stride(0), s.data_ptr<float>(), rows, int(k));
}

// qa: [rows, K] int8 (row = sid / top_k) and sa: [rows] fp32, per token;
// w: int8 [E, N, K]; w_scale: fp32 [E, N] or [E, N, 1], contiguous; c:
// [num_valid, N] bf16 (topk weights on the output), or [num_valid, N / 2] =
// bf16(bf16(silu(bf16(gate))) * bf16(up)) with silu_mul (W rows [gate; up]).
// block_m / block_n: 64/64, 64/128 or 128/128. K % 64 == 0, N % block_n == 0.
void moe_gemm_w8a8(torch::Tensor& c, const torch::Tensor& qa, const torch::Tensor& sa,
                   const torch::Tensor& w, const torch::Tensor& w_scale,
                   const torch::Tensor& sorted_ids, const torch::Tensor& expert_ids,
                   const torch::Tensor& num_post_padded,
                   const std::optional<torch::Tensor>& topk_weights, int64_t top_k,
                   int64_t block_m, int64_t block_n, bool silu_mul) {
  TORCH_CHECK(qa.scalar_type() == at::kChar && sa.scalar_type() == at::kFloat &&
                  w.scalar_type() == at::kChar && w_scale.scalar_type() == at::kFloat &&
                  c.scalar_type() == at::kBFloat16,
              "moe_gemm_w8a8: qa int8, sa fp32, w int8, w_scale fp32, c bf16");
  TORCH_CHECK(qa.dim() == 2 && w.dim() == 3 && c.dim() == 2, "bad ranks");
  const int64_t e = w.size(0), n = w.size(1), k = w.size(2);
  TORCH_CHECK(qa.size(1) == k && qa.stride(1) == 1 && qa.stride(0) % 16 == 0,
              "qa must be [rows, K] with 16-byte aligned rows");
  TORCH_CHECK(sa.is_contiguous() && sa.numel() >= qa.size(0), "sa: fp32, one per row");
  TORCH_CHECK(w.stride(2) == 1 && w.stride(1) % 16 == 0 && w.stride(0) % 16 == 0,
              "w: unit last stride, 16-byte aligned rows");
  TORCH_CHECK(w_scale.is_contiguous() && w_scale.numel() == e * n,
              "w_scale: contiguous fp32 [E, N] or [E, N, 1]");
  TORCH_CHECK(c.stride(1) == 1 && c.size(1) == (silu_mul ? n / 2 : n), "c shape mismatch");
  TORCH_CHECK(!silu_mul || (n % 2 == 0 && !topk_weights),
              "silu_mul needs even N and no topk weights");
  TORCH_CHECK(k % kBK == 0 && n % block_n == 0, "K % ", kBK, " and N % block_n");
  TORCH_CHECK(qa.size(0) * qa.stride(0) + kBK < (int64_t(1) << 32) &&
                  n * w.stride(1) + kBK < (int64_t(1) << 32),
              "moe_gemm_w8a8: operands past 4 GiB");
  TORCH_CHECK(sorted_ids.scalar_type() == at::kInt && expert_ids.scalar_type() == at::kInt &&
                  num_post_padded.scalar_type() == at::kInt,
              "routing tensors must be int32");
  TORCH_CHECK(expert_ids.numel() * block_m >= sorted_ids.numel(),
              "expert_ids too short for block_m ", block_m);
  const float* tw = nullptr;
  if (topk_weights) {
    TORCH_CHECK(topk_weights->scalar_type() == at::kFloat && topk_weights->is_contiguous() &&
                    topk_weights->numel() == c.size(0),
                "topk_weights must be contiguous fp32 [num_valid]");
    tw = topk_weights->data_ptr<float>();
  }
  const dim3 grid(n / block_n, expert_ids.numel());
  auto stream = at::hip::getCurrentHIPStream();
#define STRIX_W8A8(BM, BN, WM, WN)                                                        \
  do {                                                                                    \
    auto kern = silu_mul ? moe_gemm_w8a8_kernel<BM, BN, WM, WN, true>                     \
                         : moe_gemm_w8a8_kernel<BM, BN, WM, WN, false>;                   \
    kern<<<grid, WM * WN * kWave, 0, stream>>>(                                           \
        reinterpret_cast<uint16_t*>(c.data_ptr()), qa.data_ptr<int8_t>(),                 \
        sa.data_ptr<float>(), w.data_ptr<int8_t>(), w_scale.data_ptr<float>(),            \
        sorted_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),                   \
        num_post_padded.data_ptr<int32_t>(), tw, c.size(0), int(top_k), int(k),           \
        qa.stride(0), w.stride(1), w.stride(0), c.stride(0), int(n), int(n / 2));         \
  } while (0)
  if (block_m == 64 && block_n == 64) STRIX_W8A8(64, 64, 2, 2);
  else if (block_m == 64 && block_n == 128) STRIX_W8A8(64, 128, 2, 4);
  else if (block_m == 128 && block_n == 128) STRIX_W8A8(128, 128, 4, 2);
  else TORCH_CHECK(false, "moe_gemm_w8a8: unsupported block_m/block_n ", block_m, "/", block_n);
#undef STRIX_W8A8
}

}  // namespace strix
