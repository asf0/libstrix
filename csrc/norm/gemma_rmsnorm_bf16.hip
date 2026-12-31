// SPDX-License-Identifier: Apache-2.0
// Derived from vLLM (Copyright contributors to the vLLM project):
// Gemma RMSNorm, out = x * rstd * (1 + w), with an optional residual add first
// (residual_out = x + residual, the normed value is of the sum): the fork's
// Triton _gemma_rmsnorm_kernel / _gemma_fused_add_rmsnorm_kernel
// (models/minimax_m3/amd/ops/gemma_rmsnorm.py), which the ROCm Qwen3.5 model
// (Qwen3.5 / 3.6 / 3.8) calls for every input, post-attention and final norm.
//
// Bit for bit with the Triton kernel as Triton 3.8 compiles it for gfx1151,
// one row per block, in its layout and its summation order:
//   - BLOCK_N = next_pow2(n) columns, num_warps 8 (BLOCK_N 2048) or 16 (4096,
//     8192); thread t holds the 8 columns 8t + 8 * threads * j for each
//     repeat j (one or two), columns >= n as zeros;
//   - its square sum: per pair of adjacent columns fma(even, even,
//     odd * odd) (the backend contracts one of the two products), then a
//     pairwise tree over the pairs in register order;
//   - the wave: rows of 16 lanes (DPP row_shr 8, 4, 2, 1), then the two rows
//     (permlanex16); the same tree as an xor butterfly 8, 4, 2, 1, 16;
//   - the waves: their partials through LDS, folded in halves (DPP
//     row_xmask 8 / 4, 2, 1);
//   - var = sum / n and rstd = 1 / sqrt(var + eps) as correctly rounded
//     divides around the bare v_sqrt_f32 (llvm.amdgcn.sqrt);
//   - out = (s * rstd) * (w + 1), stores rounded to nearest even.
// Every operation is written as an intrinsic so -ffp-contract=fast cannot
// fuse a different pair.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include "../strix_common.h"

namespace strix {
namespace {

__device__ __forceinline__ void unpack8(uint4 w, float (&v)[8]) {
  v[0] = bf16_lo(w.x), v[1] = bf16_hi(w.x), v[2] = bf16_lo(w.y), v[3] = bf16_hi(w.y);
  v[4] = bf16_lo(w.z), v[5] = bf16_hi(w.z), v[6] = bf16_lo(w.w), v[7] = bf16_hi(w.w);
}

__device__ __forceinline__ uint4 pack8(const float (&v)[8]) {
  return make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]), pack_bf16x2(v[4], v[5]),
                    pack_bf16x2(v[6], v[7]));
}

constexpr float kInvSqrt128 = 0.08838834764831845f;

// 128-point Walsh-Hadamard transform over 16 consecutive lanes holding 8
// elements each (16 * 8 = 128 elements; stays strictly inside half-waves
// 0..15 and 16..31).
__device__ __forceinline__ void h128_halfwave_8(float (&o)[8], int lane) {
  // Stage 0 (stride 1): pairs (0,1), (2,3), (4,5), (6,7).
  {
    const float a0 = o[0] + o[1], a1 = o[0] - o[1];
    const float a2 = o[2] + o[3], a3 = o[2] - o[3];
    const float a4 = o[4] + o[5], a5 = o[4] - o[5];
    const float a6 = o[6] + o[7], a7 = o[6] - o[7];
    // Stage 1 (stride 2): pairs (0,2), (1,3), (4,6), (5,7).
    const float b0 = a0 + a2, b2 = a0 - a2;
    const float b1 = a1 + a3, b3 = a1 - a3;
    const float b4 = a4 + a6, b6 = a4 - a6;
    const float b5 = a5 + a7, b7 = a5 - a7;
    // Stage 2 (stride 4): pairs (0,4), (1,5), (2,6), (3,7).
    o[0] = b0 + b4;
    o[4] = b0 - b4;
    o[1] = b1 + b5;
    o[5] = b1 - b5;
    o[2] = b2 + b6;
    o[6] = b2 - b6;
    o[3] = b3 + b7;
    o[7] = b3 - b7;
  }
  // Stages 3..6 (strides 8, 16, 32, 64) across the 16-lane half-wave.
#pragma unroll
  for (int mask = 1; mask <= 8; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float p = xor_shuffle_f32(o[i], mask);
      o[i] = hi ? (p - o[i]) : (o[i] + p);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] *= kInvSqrt128;
}

template <int kWarps, int kReps, bool kResidual, bool kHad128>
__global__ __launch_bounds__(kWarps* kWave) void gemma_rmsnorm_kernel(
    const uint16_t* __restrict__ x, int64_t x_row, const uint16_t* __restrict__ res,
    int64_t res_row, const uint16_t* __restrict__ w, uint16_t* __restrict__ out,
    uint16_t* __restrict__ res_out, int n, float eps) {
  constexpr int kThreads = kWarps * kWave, kVals = 8 * kReps;
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid % kWave, warp = tid / kWave;
  __shared__ float s_part[kWarps];

  float s[kVals];
#pragma unroll
  for (int j = 0; j < kReps; ++j) {
    const int col = 8 * tid + 8 * kThreads * j;
    float xv[8], rv[8];
    if (col < n) {
      unpack8(*reinterpret_cast<const uint4*>(x + row * x_row + col), xv);
      if (kResidual) unpack8(*reinterpret_cast<const uint4*>(res + row * res_row + col), rv);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) xv[i] = rv[i] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) s[8 * j + i] = kResidual ? __fadd_rn(xv[i], rv[i]) : xv[i];
    if (kResidual && col < n) {
      float sv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) sv[i] = s[8 * j + i];
      *reinterpret_cast<uint4*>(res_out + int64_t(row) * n + col) = pack8(sv);
    }
  }

  // The thread's sum: fma(even, even, odd * odd) per pair, then pairwise.
  float acc[kVals / 2];
#pragma unroll
  for (int i = 0; i < kVals / 2; ++i)
    acc[i] = __builtin_fmaf(s[2 * i], s[2 * i], __fmul_rn(s[2 * i + 1], s[2 * i + 1]));
#pragma unroll
  for (int len = kVals / 2; len > 1; len /= 2)
#pragma unroll
    for (int i = 0; i < len / 2; ++i) acc[i] = __fadd_rn(acc[2 * i], acc[2 * i + 1]);
  float v = acc[0];
  // The wave: rows of 16 lanes, then the two rows.
#pragma unroll
  for (int m = 8; m >= 1; m /= 2) v = __fadd_rn(v, xor_shuffle_f32(v, m));
  v = __fadd_rn(v, xor_shuffle_f32(v, 16));
  if (lane == 0) s_part[warp] = v;
  barrier();
  // The waves, folded in halves.
  float part[kWarps];
#pragma unroll
  for (int i = 0; i < kWarps; ++i) part[i] = s_part[i];
#pragma unroll
  for (int len = kWarps; len > 1; len /= 2)
#pragma unroll
    for (int i = 0; i < len / 2; ++i) part[i] = __fadd_rn(part[i], part[i + len / 2]);

  // Correctly rounded divides (the HIP default, as LLVM lowers Triton's
  // fdiv) around the bare hardware square root.
  const float var = part[0] / static_cast<float>(n);
  const float rstd = 1.0f / __builtin_amdgcn_sqrtf(__fadd_rn(var, eps));

#pragma unroll
  for (int j = 0; j < kReps; ++j) {
    const int col = 8 * tid + 8 * kThreads * j;
    if (col >= n) continue;
    float wv[8], o[8];
    unpack8(*reinterpret_cast<const uint4*>(w + col), wv);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      o[i] = __fmul_rn(__fmul_rn(s[8 * j + i], rstd), __fadd_rn(wv[i], 1.0f));
    if constexpr (kHad128) h128_halfwave_8(o, lane);
    *reinterpret_cast<uint4*>(out + int64_t(row) * n + col) = pack8(o);
  }
}

template <bool kResidual, bool kHad128>
void launch(int64_t rows, int n, const uint16_t* x, int64_t x_row, const uint16_t* res,
            int64_t res_row, const uint16_t* w, uint16_t* out, uint16_t* res_out, float eps,
            hipStream_t stream) {
  // Triton's num_warps for next_pow2(n), and the repeats of its 8-column
  // thread layout.
  if (n <= 2048)
    gemma_rmsnorm_kernel<8, 1, kResidual, kHad128>
        <<<rows, 8 * kWave, 0, stream>>>(x, x_row, res, res_row, w, out, res_out, n, eps);
  else if (n <= 4096)
    gemma_rmsnorm_kernel<16, 1, kResidual, kHad128>
        <<<rows, 16 * kWave, 0, stream>>>(x, x_row, res, res_row, w, out, res_out, n, eps);
  else
    gemma_rmsnorm_kernel<16, 2, kResidual, kHad128>
        <<<rows, 16 * kWave, 0, stream>>>(x, x_row, res, res_row, w, out, res_out, n, eps);
}

void check_rows(const torch::Tensor& t, int64_t rows, int64_t n, const char* what) {
  TORCH_CHECK(t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.size(0) == rows &&
                  t.size(1) == n && t.stride(1) == 1 && t.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "gemma_rmsnorm_bf16: ", what,
              " must be bf16 [rows, n], unit column stride, 16-byte aligned rows");
}

}  // namespace

void gemma_rmsnorm_bf16(torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& weight,
                        double eps, const std::optional<torch::Tensor>& residual,
                        const std::optional<torch::Tensor>& residual_out, bool hadamard128) {
  TORCH_CHECK(x.dim() == 2, "gemma_rmsnorm_bf16: x must be [rows, n]");
  const int64_t rows = x.size(0), n = x.size(1);
  TORCH_CHECK(n > 1024 && n <= 8192 && n % 8 == 0,
              "gemma_rmsnorm_bf16: n must be a multiple of 8 in 1032..8192");
  if (hadamard128) {
    TORCH_CHECK(n % 128 == 0,
                "gemma_rmsnorm_bf16: hadamard128 requires n % 128 == 0, got ", n);
  }
  check_rows(x, rows, n, "x");
  check_rows(out, rows, n, "out");
  TORCH_CHECK(out.is_contiguous(), "gemma_rmsnorm_bf16: out must be contiguous");
  TORCH_CHECK(weight.scalar_type() == at::kBFloat16 && weight.dim() == 1 && weight.size(0) == n &&
                  weight.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
              "gemma_rmsnorm_bf16: weight must be contiguous bf16 [n], 16-byte aligned");
  TORCH_CHECK(residual.has_value() == residual_out.has_value(),
              "gemma_rmsnorm_bf16: residual and residual_out go together");
  if (rows == 0) return;
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint16_t*>(weight.data_ptr());
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  if (residual) {
    check_rows(*residual, rows, n, "residual");
    check_rows(*residual_out, rows, n, "residual_out");
    TORCH_CHECK(residual_out->is_contiguous(),
                "gemma_rmsnorm_bf16: residual_out must be contiguous");
    const auto* rp = reinterpret_cast<const uint16_t*>(residual->data_ptr());
    auto* rop = reinterpret_cast<uint16_t*>(residual_out->data_ptr());
    if (hadamard128)
      launch<true, true>(rows, n, xp, x.stride(0), rp, residual->stride(0), wp, op, rop,
                         static_cast<float>(eps), stream);
    else
      launch<true, false>(rows, n, xp, x.stride(0), rp, residual->stride(0), wp, op, rop,
                          static_cast<float>(eps), stream);
  } else {
    if (hadamard128)
      launch<false, true>(rows, n, xp, x.stride(0), nullptr, 0, wp, op, nullptr,
                          static_cast<float>(eps), stream);
    else
      launch<false, false>(rows, n, xp, x.stride(0), nullptr, 0, wp, op, nullptr,
                           static_cast<float>(eps), stream);
  }
}

}  // namespace strix
