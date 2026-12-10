// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 block attention residual (AttnRes) on gfx1151 (RDNA3.5, wave32):
//
// For each token t in [0, T), mixes sources x_0..x_{N_STACK} (stored blocks
// stack[0..N_STACK-1, t] and partial block last[t] (+ addend[t]), all bf16
// widened to fp32) against 1..4 pre-scaled fp32 pseudo-queries queries[i]:
//   rstd[n]     = rsqrt(fma(sum_d(x_n[d]^2), 1/D, eps))
//   logit[i][n] = sum_d(queries[i, d] * x_n[d]) * rstd[n]
//   p[i][n]     = exp(logit[i][n] - max_m logit[i][m])
//   inv_sum[i]  = 1 / sum_n p[i][n]
//   w[i][n]     = normalize_values ? p[i][n] * rstd[n] : p[i][n]
//   acc[i][d]   = (sum_n w[i][n] * x_n[d]) * inv_sum[i]
// If norm_weight is provided, applies per-query RMSNorm:
//   out_rstd[i] = rsqrt(sum_d(acc[i][d]^2) / D + norm_eps)
//   out[i,t,d]  = bf16(acc[i][d] * out_rstd[i] * norm_weight[i, d])
// Otherwise stores fp32 acc[i][d] directly into out[i, t, d].
//
// Design over the fork's Triton kernels (vllm/models/inkling2/amd/ops/attn_res.py):
//   - One workgroup per token processes all Q <= 4 queries together in two
//     source passes (2 source reads total regardless of Q, vs Triton's 3 * Q
//     reads in prefill).
//   - Exact 288 threads (9 waves of 32) x 8 elements/thread for D = 2304
//     (Inkling 2 Mini) with zero masked lanes (Triton pads to 4096 = 44% waste).
//   - General D % 8 == 0 up to 8192 via 256 threads (D <= 2048), 512 threads
//     (D <= 4096), or 512 threads x 2 reps (D <= 8192), still 2 source reads.
//   - Pass 1 writes wave partials per source to LDS without barriers inside
//     the source loop: only 2 barriers total without norm_weight, 3 with it.
//   - Queries (Pass 1) and accumulators (Pass 2) have disjoint lifetimes, so
//     all Q <= 4 fit in VGPRs with zero spills.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <climits>
#include <cmath>
#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kMaxStack = 32;
constexpr int kMaxSrc = kMaxStack + 1;
constexpr int kMaxQueries = 4;
constexpr int kMaxHidden = 8192;

__device__ __forceinline__ void unpack8(uint4 w, float (&v)[8]) {
  v[0] = bf16_lo(w.x);
  v[1] = bf16_hi(w.x);
  v[2] = bf16_lo(w.y);
  v[3] = bf16_hi(w.y);
  v[4] = bf16_lo(w.z);
  v[5] = bf16_hi(w.z);
  v[6] = bf16_lo(w.w);
  v[7] = bf16_hi(w.w);
}

__device__ __forceinline__ uint4 pack8(const float (&v)[8]) {
  return make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]),
                    pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
}

__device__ __forceinline__ void load_f32x8(const float* p, float (&v)[8]) {
  const float4 lo = *reinterpret_cast<const float4*>(p);
  const float4 hi = *reinterpret_cast<const float4*>(p + 4);
  v[0] = lo.x;
  v[1] = lo.y;
  v[2] = lo.z;
  v[3] = lo.w;
  v[4] = hi.x;
  v[5] = hi.y;
  v[6] = hi.z;
  v[7] = hi.w;
}

__device__ __forceinline__ void store_f32x8(float* p, const float (&v)[8]) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

template <int kWarps, int kReps, int kQ, bool kApplyNorm, bool kExact>
__global__ __launch_bounds__(kWarps * kWave) void inkling2_attn_res_kernel(
    void* __restrict__ out, const uint16_t* __restrict__ stack, int64_t stride_s,
    const uint16_t* __restrict__ last, const uint16_t* __restrict__ addend,
    const float* __restrict__ queries, const void* __restrict__ norm_weight,
    bool norm_w_is_fp32, int64_t T, int D, int n_stack, bool normalize_values,
    float eps, float norm_eps) {
  constexpr int kThreads = kWarps * kWave;
  constexpr int kVals = 8 * kReps;

  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int warp = tid / kWave;
  const int n_src = n_stack + 1;
  const int64_t row_off = t * D;
  const float inv_d = __fdiv_rn(1.0f, static_cast<float>(D));

  // Innermost dim of s_red is source index n so wave 0 lanes read conflict-free.
  __shared__ float s_red[1 + kQ][kWarps][kMaxSrc];
  __shared__ float s_probs[kQ][kMaxSrc];
  __shared__ float s_inv_sum[kQ];

  // Pass 1: load all Q queries into VGPRs, then stream every source once to
  // compute per-source sum_sq and all Q dot products simultaneously.
  {
    float qv[kQ][kVals];
#pragma unroll
    for (int i = 0; i < kQ; ++i) {
      const float* qi = queries + int64_t(i) * D;
#pragma unroll
      for (int j = 0; j < kReps; ++j) {
        const int col = 8 * tid + 8 * kThreads * j;
        float tmp[8];
        if (kExact || col < D) {
          load_f32x8(qi + col, tmp);
        } else {
#pragma unroll
          for (int k = 0; k < 8; ++k) tmp[k] = 0.f;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) qv[i][8 * j + k] = tmp[k];
      }
    }

    auto reduce_pass1 = [&](int n, const float (&xv)[kVals]) {
      float ss = 0.f;
      float dot[kQ];
#pragma unroll
      for (int i = 0; i < kQ; ++i) dot[i] = 0.f;
#pragma unroll
      for (int v = 0; v < kVals; ++v) {
        ss = __builtin_fmaf(xv[v], xv[v], ss);
#pragma unroll
        for (int i = 0; i < kQ; ++i)
          dot[i] = __builtin_fmaf(qv[i][v], xv[v], dot[i]);
      }
      ss = group_sum<kWave>(ss);
      if (lane == 0) s_red[0][warp][n] = ss;
#pragma unroll
      for (int i = 0; i < kQ; ++i) {
        const float d_sum = group_sum<kWave>(dot[i]);
        if (lane == 0) s_red[1 + i][warp][n] = d_sum;
      }
    };

    for (int n = 0; n < n_stack; ++n) {
      const uint16_t* src = stack + int64_t(n) * stride_s + row_off;
      float xv[kVals];
#pragma unroll
      for (int j = 0; j < kReps; ++j) {
        const int col = 8 * tid + 8 * kThreads * j;
        float tmp[8];
        if (kExact || col < D) {
          unpack8(*reinterpret_cast<const uint4*>(src + col), tmp);
        } else {
#pragma unroll
          for (int k = 0; k < 8; ++k) tmp[k] = 0.f;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) xv[8 * j + k] = tmp[k];
      }
      reduce_pass1(n, xv);
    }

    // Last source (n = n_stack): last (+ optional addend).
    {
      const uint16_t* last_row = last + row_off;
      const uint16_t* add_row = addend != nullptr ? (addend + row_off) : nullptr;
      float xv[kVals];
#pragma unroll
      for (int j = 0; j < kReps; ++j) {
        const int col = 8 * tid + 8 * kThreads * j;
        float tmp[8];
        if (kExact || col < D) {
          unpack8(*reinterpret_cast<const uint4*>(last_row + col), tmp);
          if (add_row != nullptr) {
            float av[8];
            unpack8(*reinterpret_cast<const uint4*>(add_row + col), av);
#pragma unroll
            for (int k = 0; k < 8; ++k) tmp[k] = __fadd_rn(tmp[k], av[k]);
          }
        } else {
#pragma unroll
          for (int k = 0; k < 8; ++k) tmp[k] = 0.f;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) xv[8 * j + k] = tmp[k];
      }
      reduce_pass1(n_stack, xv);
    }
  }  // qv dead before Pass 2

  barrier();

  // Wave 0 reduces across kWarps for each source and computes softmax over
  // n = 0..n_stack for all Q queries in fp32.
  if (warp == 0) {
    float rstd0 = 0.f;
    float rstd1 = 0.f;
    float logit0[kQ];
    float logit1[kQ];
#pragma unroll
    for (int i = 0; i < kQ; ++i) {
      logit0[i] = -INFINITY;
      logit1[i] = -INFINITY;
    }

    if (lane < n_src) {
      float ss = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) ss = __fadd_rn(ss, s_red[0][w][lane]);
      rstd0 = rsqrtf(__builtin_fmaf(ss, inv_d, eps));
#pragma unroll
      for (int i = 0; i < kQ; ++i) {
        float d_sum = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w)
          d_sum = __fadd_rn(d_sum, s_red[1 + i][w][lane]);
        logit0[i] = __fmul_rn(d_sum, rstd0);
      }
    }

    // Handles n_src == kMaxSrc (33), where lane 0 also covers n = 32.
    const int n1 = lane + kWave;
    if (n1 < n_src) {
      float ss = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) ss = __fadd_rn(ss, s_red[0][w][n1]);
      rstd1 = rsqrtf(__builtin_fmaf(ss, inv_d, eps));
#pragma unroll
      for (int i = 0; i < kQ; ++i) {
        float d_sum = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w)
          d_sum = __fadd_rn(d_sum, s_red[1 + i][w][n1]);
        logit1[i] = __fmul_rn(d_sum, rstd1);
      }
    }

#pragma unroll
    for (int i = 0; i < kQ; ++i) {
      const float mx = group_max<kWave>(fmaxf(logit0[i], logit1[i]));
      const float p0 = (lane < n_src) ? expf(logit0[i] - mx) : 0.f;
      const float p1 = (n1 < n_src) ? expf(logit1[i] - mx) : 0.f;
      const float sum_p = group_sum<kWave>(__fadd_rn(p0, p1));
      if (lane == 0) s_inv_sum[i] = __fdiv_rn(1.0f, sum_p);
      if (lane < n_src)
        s_probs[i][lane] = normalize_values ? __fmul_rn(p0, rstd0) : p0;
      if (n1 < n_src)
        s_probs[i][n1] = normalize_values ? __fmul_rn(p1, rstd1) : p1;
    }
  }

  barrier();

  // Pass 2: stream every source once more, accumulating all Q queries in VGPRs.
  float acc[kQ][kVals];
#pragma unroll
  for (int i = 0; i < kQ; ++i)
#pragma unroll
    for (int v = 0; v < kVals; ++v) acc[i][v] = 0.f;

  for (int n = 0; n < n_stack; ++n) {
    float p[kQ];
#pragma unroll
    for (int i = 0; i < kQ; ++i) p[i] = s_probs[i][n];
    const uint16_t* src = stack + int64_t(n) * stride_s + row_off;
#pragma unroll
    for (int j = 0; j < kReps; ++j) {
      const int col = 8 * tid + 8 * kThreads * j;
      if (kExact || col < D) {
        float xv[8];
        unpack8(*reinterpret_cast<const uint4*>(src + col), xv);
#pragma unroll
        for (int i = 0; i < kQ; ++i)
#pragma unroll
          for (int k = 0; k < 8; ++k)
            acc[i][8 * j + k] = __builtin_fmaf(p[i], xv[k], acc[i][8 * j + k]);
      }
    }
  }

  {
    float p[kQ];
#pragma unroll
    for (int i = 0; i < kQ; ++i) p[i] = s_probs[i][n_stack];
    const uint16_t* last_row = last + row_off;
    const uint16_t* add_row = addend != nullptr ? (addend + row_off) : nullptr;
#pragma unroll
    for (int j = 0; j < kReps; ++j) {
      const int col = 8 * tid + 8 * kThreads * j;
      if (kExact || col < D) {
        float xv[8];
        unpack8(*reinterpret_cast<const uint4*>(last_row + col), xv);
        if (add_row != nullptr) {
          float av[8];
          unpack8(*reinterpret_cast<const uint4*>(add_row + col), av);
#pragma unroll
          for (int k = 0; k < 8; ++k) xv[k] = __fadd_rn(xv[k], av[k]);
        }
#pragma unroll
        for (int i = 0; i < kQ; ++i)
#pragma unroll
          for (int k = 0; k < 8; ++k)
            acc[i][8 * j + k] = __builtin_fmaf(p[i], xv[k], acc[i][8 * j + k]);
      }
    }
  }

  // Epilogue: divide by softmax denominator, then optional per-query RMSNorm.
#pragma unroll
  for (int i = 0; i < kQ; ++i) {
    const float inv_s = s_inv_sum[i];
#pragma unroll
    for (int v = 0; v < kVals; ++v) acc[i][v] = __fmul_rn(acc[i][v], inv_s);
  }

  if constexpr (kApplyNorm) {
    __shared__ float s_out_ss[kQ][kWarps];
#pragma unroll
    for (int i = 0; i < kQ; ++i) {
      float ss = 0.f;
#pragma unroll
      for (int v = 0; v < kVals; ++v)
        ss = __fadd_rn(ss, __fmul_rn(acc[i][v], acc[i][v]));
      ss = group_sum<kWave>(ss);
      if (lane == 0) s_out_ss[i][warp] = ss;
    }

    barrier();

    auto* out_bf16 = reinterpret_cast<uint16_t*>(out);
#pragma unroll
    for (int i = 0; i < kQ; ++i) {
      float tot_ss = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot_ss = __fadd_rn(tot_ss, s_out_ss[i][w]);
      const float out_rstd =
          rsqrtf(__fadd_rn(__fdiv_rn(tot_ss, static_cast<float>(D)), norm_eps));
      uint16_t* dst = out_bf16 + (int64_t(i) * T + t) * D;
#pragma unroll
      for (int j = 0; j < kReps; ++j) {
        const int col = 8 * tid + 8 * kThreads * j;
        if (kExact || col < D) {
          float wv[8];
          if (norm_w_is_fp32) {
            load_f32x8(
                reinterpret_cast<const float*>(norm_weight) + int64_t(i) * D + col,
                wv);
          } else {
            unpack8(*reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(norm_weight) +
                        int64_t(i) * D + col),
                    wv);
          }
          float ov[8];
#pragma unroll
          for (int k = 0; k < 8; ++k)
            ov[k] = __fmul_rn(__fmul_rn(acc[i][8 * j + k], out_rstd), wv[k]);
          *reinterpret_cast<uint4*>(dst + col) = pack8(ov);
        }
      }
    }
  } else {
    auto* out_f32 = reinterpret_cast<float*>(out);
#pragma unroll
    for (int i = 0; i < kQ; ++i) {
      float* dst = out_f32 + (int64_t(i) * T + t) * D;
#pragma unroll
      for (int j = 0; j < kReps; ++j) {
        const int col = 8 * tid + 8 * kThreads * j;
        if (kExact || col < D) {
          float ov[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) ov[k] = acc[i][8 * j + k];
          store_f32x8(dst + col, ov);
        }
      }
    }
  }
}

template <int kWarps, int kReps, int kQ, bool kExact>
void launch_apply(bool apply_norm, void* out, const uint16_t* stack,
                  int64_t stride_s, const uint16_t* last,
                  const uint16_t* addend, const float* queries,
                  const void* norm_weight, bool norm_w_is_fp32, int64_t T,
                  int D, int n_stack, bool normalize_values, float eps,
                  float norm_eps, hipStream_t stream) {
  const dim3 grid(static_cast<uint32_t>(T));
  const dim3 block(kWarps * kWave);
  if (apply_norm) {
    inkling2_attn_res_kernel<kWarps, kReps, kQ, true, kExact>
        <<<grid, block, 0, stream>>>(out, stack, stride_s, last, addend,
                                     queries, norm_weight, norm_w_is_fp32, T, D,
                                     n_stack, normalize_values, eps, norm_eps);
  } else {
    inkling2_attn_res_kernel<kWarps, kReps, kQ, false, kExact>
        <<<grid, block, 0, stream>>>(out, stack, stride_s, last, addend,
                                     queries, norm_weight, norm_w_is_fp32, T, D,
                                     n_stack, normalize_values, eps, norm_eps);
  }
}

template <int kWarps, int kReps, bool kExact>
void launch_q(int Q, bool apply_norm, void* out, const uint16_t* stack,
              int64_t stride_s, const uint16_t* last, const uint16_t* addend,
              const float* queries, const void* norm_weight,
              bool norm_w_is_fp32, int64_t T, int D, int n_stack,
              bool normalize_values, float eps, float norm_eps,
              hipStream_t stream) {
  switch (Q) {
    case 1:
      launch_apply<kWarps, kReps, 1, kExact>(
          apply_norm, out, stack, stride_s, last, addend, queries, norm_weight,
          norm_w_is_fp32, T, D, n_stack, normalize_values, eps, norm_eps,
          stream);
      break;
    case 2:
      launch_apply<kWarps, kReps, 2, kExact>(
          apply_norm, out, stack, stride_s, last, addend, queries, norm_weight,
          norm_w_is_fp32, T, D, n_stack, normalize_values, eps, norm_eps,
          stream);
      break;
    case 3:
      launch_apply<kWarps, kReps, 3, kExact>(
          apply_norm, out, stack, stride_s, last, addend, queries, norm_weight,
          norm_w_is_fp32, T, D, n_stack, normalize_values, eps, norm_eps,
          stream);
      break;
    case 4:
      launch_apply<kWarps, kReps, 4, kExact>(
          apply_norm, out, stack, stride_s, last, addend, queries, norm_weight,
          norm_w_is_fp32, T, D, n_stack, normalize_values, eps, norm_eps,
          stream);
      break;
    default:
      TORCH_CHECK(false, "inkling2_attn_res_bf16: Q must be in 1..4");
  }
}

}  // namespace

void inkling2_attn_res_bf16(torch::Tensor& out, const torch::Tensor& stack,
                            const torch::Tensor& last,
                            const std::optional<torch::Tensor>& addend,
                            const torch::Tensor& queries,
                            const std::optional<torch::Tensor>& norm_weight,
                            double norm_eps, bool normalize_values,
                            double eps) {
  TORCH_CHECK(last.is_cuda(), "inkling2_attn_res_bf16: last must be on GPU");
  TORCH_CHECK(last.dim() == 2 && last.scalar_type() == at::kBFloat16 &&
                  last.is_contiguous(),
              "inkling2_attn_res_bf16: last must be contiguous bf16 [T, D]");
  const int64_t T = last.size(0);
  const int64_t D64 = last.size(1);
  TORCH_CHECK(D64 >= 8 && D64 <= kMaxHidden && D64 % 8 == 0,
              "inkling2_attn_res_bf16: D must be a multiple of 8 in 8..",
              kMaxHidden);
  const int D = static_cast<int>(D64);

  TORCH_CHECK(stack.device() == last.device() && stack.dim() == 3 &&
                  stack.scalar_type() == at::kBFloat16 && stack.size(1) == T &&
                  stack.size(2) == D64 && stack.stride(1) == D64 &&
                  stack.stride(2) == 1,
              "inkling2_attn_res_bf16: stack must be bf16 [N_STACK, T, D] with "
              "stride(1)==D, stride(2)==1");
  const int64_t n_stack64 = stack.size(0);
  TORCH_CHECK(n_stack64 >= 0 && n_stack64 <= kMaxStack,
              "inkling2_attn_res_bf16: N_STACK must be in 0..", kMaxStack);
  const int n_stack = static_cast<int>(n_stack64);

  TORCH_CHECK(queries.device() == last.device() && queries.dim() == 2 &&
                  queries.scalar_type() == at::kFloat &&
                  queries.is_contiguous() && queries.size(1) == D64 &&
                  queries.size(0) >= 1 && queries.size(0) <= kMaxQueries &&
                  reinterpret_cast<uintptr_t>(queries.data_ptr()) % 16 == 0,
              "inkling2_attn_res_bf16: queries must be contiguous 16B-aligned "
              "fp32 [Q, D] with Q in 1..",
              kMaxQueries);
  const int Q = static_cast<int>(queries.size(0));

  const bool apply_norm = norm_weight.has_value();
  bool norm_w_is_fp32 = false;
  const void* norm_w_p = nullptr;
  if (apply_norm) {
    const auto& nw = *norm_weight;
    TORCH_CHECK(nw.device() == last.device() && nw.dim() == 2 &&
                    nw.size(0) == Q && nw.size(1) == D64 && nw.is_contiguous() &&
                    (nw.scalar_type() == at::kBFloat16 ||
                     nw.scalar_type() == at::kFloat) &&
                    reinterpret_cast<uintptr_t>(nw.data_ptr()) % 16 == 0,
                "inkling2_attn_res_bf16: norm_weight must be contiguous "
                "16B-aligned bf16/fp32 [Q, D]");
    norm_w_is_fp32 = nw.scalar_type() == at::kFloat;
    norm_w_p = nw.data_ptr();
  }

  const auto want_out_dtype = apply_norm ? at::kBFloat16 : at::kFloat;
  TORCH_CHECK(out.device() == last.device() && out.dim() == 3 &&
                  out.size(0) == Q && out.size(1) == T && out.size(2) == D64 &&
                  out.is_contiguous() && out.scalar_type() == want_out_dtype,
              "inkling2_attn_res_bf16: out must be contiguous [Q, T, D] in ",
              apply_norm ? "bf16" : "fp32");

  const uint16_t* addend_p = nullptr;
  if (addend.has_value()) {
    const auto& add = *addend;
    TORCH_CHECK(add.device() == last.device() && add.dim() == 2 &&
                    add.scalar_type() == at::kBFloat16 && add.size(0) == T &&
                    add.size(1) == D64 && add.is_contiguous(),
                "inkling2_attn_res_bf16: addend must be contiguous bf16 [T, D]");
    if (T > 0) {
      TORCH_CHECK(reinterpret_cast<uintptr_t>(add.data_ptr()) % 16 == 0,
                  "inkling2_attn_res_bf16: addend must be 16-byte aligned");
      addend_p = reinterpret_cast<const uint16_t*>(add.data_ptr());
    }
  }

  if (T == 0) return;
  TORCH_CHECK(T <= INT_MAX, "inkling2_attn_res_bf16: T exceeds grid limit");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(last.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
              "inkling2_attn_res_bf16: last and out must be 16-byte aligned");

  const uint16_t* stack_p = nullptr;
  int64_t stride_s = 0;
  if (n_stack > 0) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(stack.data_ptr()) % 16 == 0,
                "inkling2_attn_res_bf16: stack must be 16-byte aligned");
    if (n_stack > 1) {
      stride_s = stack.stride(0);
      TORCH_CHECK(stride_s % 8 == 0,
                  "inkling2_attn_res_bf16: stack.stride(0) must be a multiple of 8");
    }
    stack_p = reinterpret_cast<const uint16_t*>(stack.data_ptr());
  }

  const c10::DeviceGuard device_guard(last.device());
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  auto* out_p = out.data_ptr();
  const auto* last_p = reinterpret_cast<const uint16_t*>(last.data_ptr());
  const auto* queries_p = reinterpret_cast<const float*>(queries.data_ptr());
  const float eps_f = static_cast<float>(eps);
  const float norm_eps_f = static_cast<float>(norm_eps);

  if (D == 2304) {
    launch_q<9, 1, true>(Q, apply_norm, out_p, stack_p, stride_s, last_p,
                         addend_p, queries_p, norm_w_p, norm_w_is_fp32, T, D,
                         n_stack, normalize_values, eps_f, norm_eps_f, stream);
  } else if (D <= 2048) {
    launch_q<8, 1, false>(Q, apply_norm, out_p, stack_p, stride_s, last_p,
                          addend_p, queries_p, norm_w_p, norm_w_is_fp32, T, D,
                          n_stack, normalize_values, eps_f, norm_eps_f, stream);
  } else if (D <= 4096) {
    launch_q<16, 1, false>(Q, apply_norm, out_p, stack_p, stride_s, last_p,
                           addend_p, queries_p, norm_w_p, norm_w_is_fp32, T, D,
                           n_stack, normalize_values, eps_f, norm_eps_f, stream);
  } else {
    launch_q<16, 2, false>(Q, apply_norm, out_p, stack_p, stride_s, last_p,
                           addend_p, queries_p, norm_w_p, norm_w_is_fp32, T, D,
                           n_stack, normalize_values, eps_f, norm_eps_f, stream);
  }
}

}  // namespace strix
