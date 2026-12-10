// SPDX-License-Identifier: GPL-3.0-only
// Qwen4Exp (Qwen3.8-Flash-Next / Qwen4-35B-A3B) hyper-connection combine +
// per-stream GemmaRMSNorm: HIP twin of qwen4_exp_triton._hc_combine_norm_rows_kernel.
//
// One workgroup per row reads block_output[row] (and norm_weight when shared)
// once into packed uint4 registers, then walks streams 0..hc_count-1 in turn:
//   - inj_s = 2.0 * sigmoid(inj[row, s] / hc_count) using triton_expf and IEEE
//     divides (bit for bit Triton's 2.0 * tl.sigmoid(inj / HC));
//   - out_s = bf16(fma(block, inj_s, res_s)), stored to out and unpacked back
//     to fp32 (vLLM's rounding point);
//   - square sum in Triton's deterministic pairwise -> wave (xor 8, 4, 2, 1, 16)
//     -> cross-wave halving tree (through double-buffered LDS with strix::barrier()
//     so consecutive streams need only one workgroup barrier each);
//   - rrms = 1 / sqrt(sum / hc_dim + eps) (IEEE divides around bare v_sqrt_f32);
//   - y_s = bf16(fma(out_s * rrms, w_s, out_s * rrms)), stored to y;
//   - (hc_combine_norm_inj_bf16, hc_count == 4) dot-product of bf16 y against
//     the 4 injection rows w_inj [4, 4*hc_dim] accumulated across streams in
//     fp32 and reduced once per row into next_inj [rows, 4], letting the down
//     GEMM drop its 4 injection rows (e.g. N = 256 instead of 272).
//
// 16-byte vectorized uint4 path for hc_dim % 8 == 0 in 8..8192, 1 <= hc_count <= 8:
//   - hc_dim <= 2048: 8 waves (256 threads), 8 cols/thread (2 WGs/CU, 100% lanes at 2048);
//   - 2048 < hc_dim <= 4096: 16 waves (512 threads), 8 cols/thread (Triton's exact
//     BLOCK_SIZE=4096, num_warps=16 layout at Flash-Next's hc_dim = 2560);
//   - 4096 < hc_dim <= 8192: 16 waves (512 threads), 16 cols/thread (2 reps).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdint>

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

template <int kWarps, int kReps, bool kShared, bool kInj = false>
__global__ __launch_bounds__(kWarps* kWave) void hc_combine_norm_bf16_kernel(
    uint16_t* __restrict__ out, int64_t stride_out, uint16_t* __restrict__ y, int64_t stride_y,
    uint16_t* __restrict__ next_inj, int64_t stride_ni,
    const uint16_t* __restrict__ residual, int64_t stride_res,
    const uint16_t* __restrict__ block_output, int64_t stride_block,
    const uint16_t* __restrict__ injection_logits, int64_t stride_inj,
    const uint16_t* __restrict__ norm_weight,
    const uint16_t* __restrict__ w_inj, int64_t stride_wi,
    int hc_dim, int hc_count, float eps) {
  constexpr int kThreads = kWarps * kWave;
  constexpr int kVals = 8 * kReps;
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x, lane = tid % kWave, warp = tid / kWave;
  // Double-buffered across streams so stream s+1's lane-0 writes cannot race
  // with stream s's reads while keeping a single barrier() per stream.
  __shared__ float s_part[2][kWarps];
  // Separate reduction buffer for kInj so the post-loop write cannot race with
  // the last stream's s_part reads without adding an extra barrier.
  __shared__ float s_inj[kInj ? 4 : 1][kInj ? kWarps : 1];

  float inj_acc[kInj ? 4 : 1];
  if constexpr (kInj) {
#pragma unroll
    for (int r = 0; r < 4; ++r) inj_acc[r] = 0.0f;
  }

  uint4 blk_p[kReps];
  uint4 wsh_p[kShared ? kReps : 1];
#pragma unroll
  for (int j = 0; j < kReps; ++j) {
    const int col = 8 * tid + 8 * kThreads * j;
    if (col < hc_dim) {
      blk_p[j] = *reinterpret_cast<const uint4*>(block_output + row * stride_block + col);
      if constexpr (kShared) {
        wsh_p[j] = *reinterpret_cast<const uint4*>(norm_weight + col);
      }
    } else {
      blk_p[j] = make_uint4(0, 0, 0, 0);
      if constexpr (kShared) {
        wsh_p[j] = make_uint4(0, 0, 0, 0);
      }
    }
  }

  const float hc_f = static_cast<float>(hc_count);
  const float dim_f = static_cast<float>(hc_dim);

  for (int stream = 0; stream < hc_count; ++stream) {
    const float inj_val =
        bf16_lo(static_cast<uint32_t>(injection_logits[row * stride_inj + stream]));
    const float scaled_inj = __fdiv_rn(inj_val, hc_f);
    const float inj_s = __fmul_rn(2.0f, triton_sigmoid(scaled_inj));

    const int64_t s_off = int64_t(stream) * hc_dim;
    uint4 out_p[kReps];
    float s[kVals];
#pragma unroll
    for (int j = 0; j < kReps; ++j) {
      const int col = 8 * tid + 8 * kThreads * j;
      if (col < hc_dim) {
        float rv[8], bv[8], ov[8];
        unpack8(*reinterpret_cast<const uint4*>(residual + row * stride_res + s_off + col), rv);
        unpack8(blk_p[j], bv);
#pragma unroll
        for (int i = 0; i < 8; ++i) ov[i] = __builtin_fmaf(bv[i], inj_s, rv[i]);
        const uint4 packed = pack8(ov);
        *reinterpret_cast<uint4*>(out + row * stride_out + s_off + col) = packed;
        out_p[j] = packed;
        float rf[8];
        unpack8(packed, rf);
#pragma unroll
        for (int i = 0; i < 8; ++i) s[8 * j + i] = rf[i];
      } else {
        out_p[j] = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < 8; ++i) s[8 * j + i] = 0.0f;
      }
    }

    // Deterministic Triton-order square sum: fma(even, even, odd * odd) per pair,
    // pairwise tree in registers, wave butterfly (8, 4, 2, 1, 16), then halving
    // across waves in LDS.
    float acc[kVals / 2];
#pragma unroll
    for (int i = 0; i < kVals / 2; ++i)
      acc[i] = __builtin_fmaf(s[2 * i], s[2 * i], __fmul_rn(s[2 * i + 1], s[2 * i + 1]));
#pragma unroll
    for (int len = kVals / 2; len > 1; len /= 2)
#pragma unroll
      for (int i = 0; i < len / 2; ++i) acc[i] = __fadd_rn(acc[2 * i], acc[2 * i + 1]);
    float v = acc[0];
#pragma unroll
    for (int m = 8; m >= 1; m /= 2) v = __fadd_rn(v, xor_shuffle_f32(v, m));
    v = __fadd_rn(v, xor_shuffle_f32(v, 16));

    float* sp = s_part[stream & 1];
    if (lane == 0) sp[warp] = v;
    barrier();

    float part[kWarps];
#pragma unroll
    for (int i = 0; i < kWarps; ++i) part[i] = sp[i];
#pragma unroll
    for (int len = kWarps; len > 1; len /= 2)
#pragma unroll
      for (int i = 0; i < len / 2; ++i) part[i] = __fadd_rn(part[i], part[i + len / 2]);

    const float var = __fdiv_rn(part[0], dim_f);
    const float rrms = __fdiv_rn(1.0f, __builtin_amdgcn_sqrtf(__fadd_rn(var, eps)));

#pragma unroll
    for (int j = 0; j < kReps; ++j) {
      const int col = 8 * tid + 8 * kThreads * j;
      if (col >= hc_dim) continue;
      float ov[8], wv[8], yv[8];
      unpack8(out_p[j], ov);
      if constexpr (kShared) {
        unpack8(wsh_p[j], wv);
      } else {
        unpack8(*reinterpret_cast<const uint4*>(norm_weight + s_off + col), wv);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float t = __fmul_rn(ov[i], rrms);
        yv[i] = __builtin_fmaf(t, wv[i], t);
      }
      const uint4 y_packed = pack8(yv);
      *reinterpret_cast<uint4*>(y + row * stride_y + s_off + col) = y_packed;
      if constexpr (kInj) {
        float y_bf16[8];
        unpack8(y_packed, y_bf16);
        uint4 wi[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          wi[r] = *reinterpret_cast<const uint4*>(w_inj + int64_t(r) * stride_wi + s_off + col);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float wiv[8];
          unpack8(wi[r], wiv);
#pragma unroll
          for (int i = 0; i < 8; ++i) inj_acc[r] = __builtin_fmaf(y_bf16[i], wiv[i], inj_acc[r]);
        }
      }
    }
  }

  if constexpr (kInj) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float ws = group_sum<kWave>(inj_acc[r]);
      if (lane == 0) s_inj[r][warp] = ws;
    }
    barrier();
    if (tid < 4) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) total += s_inj[tid][w];
      next_inj[row * stride_ni + tid] = static_cast<uint16_t>(round_bf16_hi(total) >> 16);
    }
  }
}

template <bool kShared, bool kInj>
void launch(int64_t rows, int hc_dim, int hc_count, uint16_t* out, int64_t stride_out, uint16_t* y,
            int64_t stride_y, uint16_t* next_inj, int64_t stride_ni, const uint16_t* res,
            int64_t stride_res, const uint16_t* blk, int64_t stride_block, const uint16_t* inj,
            int64_t stride_inj, const uint16_t* w, const uint16_t* w_inj, int64_t stride_wi,
            float eps, hipStream_t stream) {
  const dim3 grid(static_cast<uint32_t>(rows));
  if (hc_dim <= 2048) {
    hc_combine_norm_bf16_kernel<8, 1, kShared, kInj><<<grid, 8 * kWave, 0, stream>>>(
        out, stride_out, y, stride_y, next_inj, stride_ni, res, stride_res, blk, stride_block, inj,
        stride_inj, w, w_inj, stride_wi, hc_dim, hc_count, eps);
  } else if (hc_dim <= 4096) {
    hc_combine_norm_bf16_kernel<16, 1, kShared, kInj><<<grid, 16 * kWave, 0, stream>>>(
        out, stride_out, y, stride_y, next_inj, stride_ni, res, stride_res, blk, stride_block, inj,
        stride_inj, w, w_inj, stride_wi, hc_dim, hc_count, eps);
  } else {
    hc_combine_norm_bf16_kernel<16, 2, kShared, kInj><<<grid, 16 * kWave, 0, stream>>>(
        out, stride_out, y, stride_y, next_inj, stride_ni, res, stride_res, blk, stride_block, inj,
        stride_inj, w, w_inj, stride_wi, hc_dim, hc_count, eps);
  }
}

void check_rows(const torch::Tensor& t, int64_t rows, int64_t cols, c10::Device dev,
                const char* what, const char* op = "hc_combine_norm_bf16") {
  TORCH_CHECK(t.is_cuda() && t.device() == dev && t.scalar_type() == at::kBFloat16 &&
                  t.dim() == 2 && t.size(0) == rows && t.size(1) == cols && t.stride(1) == 1 &&
                  t.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              op, ": ", what,
              " must be bf16 [rows, cols] on same device, unit col stride, 16-byte aligned rows");
}

}  // namespace

void hc_combine_norm_bf16(torch::Tensor& out, torch::Tensor& y, const torch::Tensor& residual,
                          const torch::Tensor& block_output, const torch::Tensor& injection_logits,
                          const torch::Tensor& norm_weight, double eps, int64_t hc_count) {
  TORCH_CHECK(residual.is_cuda() && residual.dim() == 2,
              "hc_combine_norm_bf16: residual must be a CUDA bf16 [rows, dim] tensor");
  const auto dev = residual.device();
  const int64_t rows = residual.size(0), dim = residual.size(1);
  TORCH_CHECK(hc_count >= 1 && hc_count <= 8,
              "hc_combine_norm_bf16: hc_count must be in 1..8");
  TORCH_CHECK(dim > 0 && dim % hc_count == 0,
              "hc_combine_norm_bf16: dim must be positive and divisible by hc_count");
  const int64_t hc_dim = dim / hc_count;
  TORCH_CHECK(hc_dim >= 8 && hc_dim <= 8192 && hc_dim % 8 == 0,
              "hc_combine_norm_bf16: hc_dim must be a multiple of 8 in 8..8192");
  TORCH_CHECK(rows < (int64_t(1) << 31),
              "hc_combine_norm_bf16: rows must fit in 32-bit grid");

  check_rows(residual, rows, dim, dev, "residual");
  check_rows(out, rows, dim, dev, "out");
  check_rows(y, rows, dim, dev, "y");
  check_rows(block_output, rows, hc_dim, dev, "block_output");
  TORCH_CHECK(injection_logits.is_cuda() && injection_logits.device() == dev &&
                  injection_logits.scalar_type() == at::kBFloat16 &&
                  injection_logits.dim() == 2 && injection_logits.size(0) == rows &&
                  injection_logits.size(1) == hc_count && injection_logits.stride(1) == 1,
              "hc_combine_norm_bf16: injection_logits must be bf16 [rows, hc_count], unit stride");
  TORCH_CHECK(norm_weight.is_cuda() && norm_weight.device() == dev &&
                  norm_weight.scalar_type() == at::kBFloat16 && norm_weight.is_contiguous() &&
                  (norm_weight.numel() == hc_dim || norm_weight.numel() == dim) &&
                  reinterpret_cast<uintptr_t>(norm_weight.data_ptr()) % 16 == 0,
              "hc_combine_norm_bf16: norm_weight must be contiguous bf16 [hc_dim] or [dim], "
              "16-byte aligned");

  if (rows == 0) return;

  const c10::DeviceGuard device_guard(dev);
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  auto* yp = reinterpret_cast<uint16_t*>(y.data_ptr());
  const auto* rp = reinterpret_cast<const uint16_t*>(residual.data_ptr());
  const auto* bp = reinterpret_cast<const uint16_t*>(block_output.data_ptr());
  const auto* ip = reinterpret_cast<const uint16_t*>(injection_logits.data_ptr());
  const auto* wp = reinterpret_cast<const uint16_t*>(norm_weight.data_ptr());
  const bool shared = norm_weight.numel() == hc_dim;

  if (shared) {
    launch<true, false>(rows, int(hc_dim), int(hc_count), op, out.stride(0), yp, y.stride(0),
                        nullptr, 0, rp, residual.stride(0), bp, block_output.stride(0), ip,
                        injection_logits.stride(0), wp, nullptr, 0, static_cast<float>(eps),
                        stream);
  } else {
    launch<false, false>(rows, int(hc_dim), int(hc_count), op, out.stride(0), yp, y.stride(0),
                         nullptr, 0, rp, residual.stride(0), bp, block_output.stride(0), ip,
                         injection_logits.stride(0), wp, nullptr, 0, static_cast<float>(eps),
                         stream);
  }
}

void hc_combine_norm_inj_bf16(torch::Tensor& out, torch::Tensor& y, torch::Tensor& next_inj,
                              const torch::Tensor& residual, const torch::Tensor& block_output,
                              const torch::Tensor& injection_logits,
                              const torch::Tensor& norm_weight, const torch::Tensor& w_inj,
                              double eps, int64_t hc_count) {
  constexpr const char* kOp = "hc_combine_norm_inj_bf16";
  TORCH_CHECK(residual.is_cuda() && residual.dim() == 2,
              kOp, ": residual must be a CUDA bf16 [rows, dim] tensor");
  const auto dev = residual.device();
  const int64_t rows = residual.size(0), dim = residual.size(1);
  TORCH_CHECK(hc_count == 4, kOp, ": hc_count must be 4");
  TORCH_CHECK(dim > 0 && dim % hc_count == 0,
              kOp, ": dim must be positive and divisible by hc_count");
  const int64_t hc_dim = dim / hc_count;
  TORCH_CHECK(hc_dim >= 8 && hc_dim <= 8192 && hc_dim % 8 == 0,
              kOp, ": hc_dim must be a multiple of 8 in 8..8192");
  TORCH_CHECK(rows < (int64_t(1) << 31), kOp, ": rows must fit in 32-bit grid");

  check_rows(residual, rows, dim, dev, "residual", kOp);
  check_rows(out, rows, dim, dev, "out", kOp);
  check_rows(y, rows, dim, dev, "y", kOp);
  check_rows(block_output, rows, hc_dim, dev, "block_output", kOp);
  check_rows(w_inj, hc_count, dim, dev, "w_inj", kOp);
  TORCH_CHECK(injection_logits.is_cuda() && injection_logits.device() == dev &&
                  injection_logits.scalar_type() == at::kBFloat16 &&
                  injection_logits.dim() == 2 && injection_logits.size(0) == rows &&
                  injection_logits.size(1) == hc_count && injection_logits.stride(1) == 1,
              kOp, ": injection_logits must be bf16 [rows, hc_count], unit stride");
  TORCH_CHECK(next_inj.is_cuda() && next_inj.device() == dev &&
                  next_inj.scalar_type() == at::kBFloat16 && next_inj.dim() == 2 &&
                  next_inj.size(0) == rows && next_inj.size(1) == hc_count &&
                  next_inj.stride(1) == 1 && (rows <= 1 || next_inj.stride(0) >= hc_count),
              kOp, ": next_inj must be bf16 [rows, hc_count], unit col stride");
  TORCH_CHECK(norm_weight.is_cuda() && norm_weight.device() == dev &&
                  norm_weight.scalar_type() == at::kBFloat16 && norm_weight.is_contiguous() &&
                  (norm_weight.numel() == hc_dim || norm_weight.numel() == dim) &&
                  reinterpret_cast<uintptr_t>(norm_weight.data_ptr()) % 16 == 0,
              kOp, ": norm_weight must be contiguous bf16 [hc_dim] or [dim], 16-byte aligned");

  if (rows == 0) return;

  const c10::DeviceGuard device_guard(dev);
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  auto* yp = reinterpret_cast<uint16_t*>(y.data_ptr());
  auto* nip = reinterpret_cast<uint16_t*>(next_inj.data_ptr());
  const auto* rp = reinterpret_cast<const uint16_t*>(residual.data_ptr());
  const auto* bp = reinterpret_cast<const uint16_t*>(block_output.data_ptr());
  const auto* ip = reinterpret_cast<const uint16_t*>(injection_logits.data_ptr());
  const auto* wp = reinterpret_cast<const uint16_t*>(norm_weight.data_ptr());
  const auto* wip = reinterpret_cast<const uint16_t*>(w_inj.data_ptr());
  const bool shared = norm_weight.numel() == hc_dim;

  if (shared) {
    launch<true, true>(rows, int(hc_dim), int(hc_count), op, out.stride(0), yp, y.stride(0), nip,
                       next_inj.stride(0), rp, residual.stride(0), bp, block_output.stride(0), ip,
                       injection_logits.stride(0), wp, wip, w_inj.stride(0),
                       static_cast<float>(eps), stream);
  } else {
    launch<false, true>(rows, int(hc_dim), int(hc_count), op, out.stride(0), yp, y.stride(0), nip,
                        next_inj.stride(0), rp, residual.stride(0), bp, block_output.stride(0), ip,
                        injection_logits.stride(0), wp, wip, w_inj.stride(0),
                        static_cast<float>(eps), stream);
  }
}

}  // namespace strix
