// SPDX-License-Identifier: GPL-3.0-only
// Qwen4Exp (Qwen3.8-Flash-Next / Qwen4-35B-A3B) HyperConnection bf16 ops on
// gfx1151 (RDNA3.5, wave32): HIP twins of the remaining 4 Triton kernels in
// vllm/models/qwen4_exp/amd/ops/hc.py (hc_combine_norm_bf16.hip covers the 5th):
//   - hc_silu_bf16:               v = x / hc_count; out = bf16(v * sigmoid(v))
//   - hc_gate_mix_bf16:           out = bf16(sum_s(sigmoid(g_s) * x_s) / hc_count)
//   - hc_combine_bf16:            out_s = bf16(res_s + blk * 2 * sigmoid(inj_s / hc_count))
//   - grouped_gemma_rmsnorm_bf16: per-group Gemma RMSNorm y = t + t * w
//
// All sigmoids use triton_sigmoid (matching Triton 3.8 ROCm tl.sigmoid bit for
// bit), all divides use IEEE __fdiv_rn, and grouped_gemma_rmsnorm_bf16 uses
// Triton's deterministic pairwise -> wave (xor 8, 4, 2, 1, 16) -> cross-wave
// halving reduction with strix::barrier().
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <algorithm>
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

void check_aligned_rows(const torch::Tensor& t, int64_t rows, int64_t cols, c10::Device dev,
                        const char* op, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.device() == dev && t.scalar_type() == at::kBFloat16 &&
                  t.dim() == 2 && t.size(0) == rows && t.size(1) == cols && t.stride(1) == 1 &&
                  (rows <= 1 || t.stride(0) % 8 == 0) &&
                  (rows == 0 || reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0),
              op, ": ", what,
              " must be bf16 [rows, cols] on same device, unit col stride, 16-byte aligned rows");
}

// ---------------------------------------------------------------------------
// 1. hc_silu_bf16
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256) void hc_silu_vec8_kernel(
    uint16_t* out, int64_t stride_out, const uint16_t* x, int64_t stride_x, int64_t vecs_per_row,
    int64_t total_vecs, float hc_f) {
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total_vecs;
       idx += int64_t(gridDim.x) * blockDim.x) {
    const int64_t row = idx / vecs_per_row;
    const int64_t col = (idx - row * vecs_per_row) * 8;
    float xv[8], yv[8];
    unpack8(*reinterpret_cast<const uint4*>(x + row * stride_x + col), xv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = __fdiv_rn(xv[i], hc_f);
      yv[i] = __fmul_rn(v, triton_sigmoid(v));
    }
    *reinterpret_cast<uint4*>(out + row * stride_out + col) = pack8(yv);
  }
}

__global__ __launch_bounds__(256) void hc_silu_scalar_kernel(
    uint16_t* out, int64_t stride_out, const uint16_t* x, int64_t stride_x, int64_t dim,
    int64_t total_elems, float hc_f) {
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total_elems;
       idx += int64_t(gridDim.x) * blockDim.x) {
    const int64_t row = idx / dim;
    const int64_t col = idx - row * dim;
    const float xf = bf16_lo(static_cast<uint32_t>(x[row * stride_x + col]));
    const float v = __fdiv_rn(xf, hc_f);
    const float y = __fmul_rn(v, triton_sigmoid(v));
    out[row * stride_out + col] = static_cast<uint16_t>(round_bf16_hi(y) >> 16);
  }
}

// ---------------------------------------------------------------------------
// 2. hc_gate_mix_bf16
// ---------------------------------------------------------------------------

constexpr int kTileThreadsSmall = 64;   // 2 waves * 8 cols/thread = 512 cols/block (small M)
constexpr int kTileThreadsLarge = 256;  // 8 waves * 8 cols/thread = 2048 cols/block (large M)

template <int kHC, int kThreads>
__global__ __launch_bounds__(kThreads) void hc_gate_mix_bf16_kernel(
    uint16_t* out, int64_t stride_out, const uint16_t* x, int64_t stride_x,
    const uint16_t* __restrict__ gate, int64_t stride_g, int64_t hc_dim, int tile_blocks,
    int hc_count_arg) {
  const int hc_count = (kHC > 0) ? kHC : hc_count_arg;
  const int64_t pid = blockIdx.x;
  const int64_t row = pid / tile_blocks;
  const int64_t tile = pid - row * tile_blocks;
  const int64_t col = (tile * kThreads + threadIdx.x) * 8;
  if (col >= hc_dim) return;

  const uint16_t* x_base = x + row * stride_x + col;
  const uint16_t* g_base = gate + row * stride_g + col;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if constexpr (kHC > 0) {
    uint4 g_raw[kHC];
    uint4 x_raw[kHC];
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
      const int64_t s_off = int64_t(s) * hc_dim;
      g_raw[s] = *reinterpret_cast<const uint4*>(g_base + s_off);
      x_raw[s] = *reinterpret_cast<const uint4*>(x_base + s_off);
    }
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
      float gv[8], xv[8];
      unpack8(g_raw[s], gv);
      unpack8(x_raw[s], xv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[i] = __builtin_fmaf(triton_sigmoid(gv[i]), xv[i], acc[i]);
      }
    }
  } else {
    for (int s = 0; s < hc_count; ++s) {
      const int64_t s_off = int64_t(s) * hc_dim;
      const uint4 g_raw = *reinterpret_cast<const uint4*>(g_base + s_off);
      const uint4 x_raw = *reinterpret_cast<const uint4*>(x_base + s_off);
      float gv[8], xv[8];
      unpack8(g_raw, gv);
      unpack8(x_raw, xv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[i] = __builtin_fmaf(triton_sigmoid(gv[i]), xv[i], acc[i]);
      }
    }
  }

  const float hc_f = static_cast<float>(hc_count);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] = __fdiv_rn(acc[i], hc_f);
  }
  *reinterpret_cast<uint4*>(out + row * stride_out + col) = pack8(acc);
}

// ---------------------------------------------------------------------------
// 3. hc_combine_bf16
// ---------------------------------------------------------------------------

template <int kHC, int kThreads>
__global__ __launch_bounds__(kThreads) void hc_combine_bf16_kernel(
    uint16_t* out, int64_t stride_out, const uint16_t* residual, int64_t stride_res,
    const uint16_t* __restrict__ block_output, int64_t stride_block,
    const uint16_t* __restrict__ injection_logits, int64_t stride_inj, int64_t hc_dim,
    int tile_blocks, int hc_count_arg) {
  const int hc_count = (kHC > 0) ? kHC : hc_count_arg;
  const int64_t pid = blockIdx.x;
  const int64_t row = pid / tile_blocks;
  const int64_t tile = pid - row * tile_blocks;
  const int64_t col = (tile * kThreads + threadIdx.x) * 8;
  if (col >= hc_dim) return;

  const uint4 b_raw = *reinterpret_cast<const uint4*>(block_output + row * stride_block + col);
  const uint16_t* res_base = residual + row * stride_res + col;
  const uint16_t* inj_row = injection_logits + row * stride_inj;
  uint16_t* out_base = out + row * stride_out + col;
  const float hc_f = static_cast<float>(hc_count);

  if constexpr (kHC > 0) {
    uint4 r_raw[kHC];
    float inj_s[kHC];
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
      r_raw[s] = *reinterpret_cast<const uint4*>(res_base + int64_t(s) * hc_dim);
      const float inj_val = bf16_lo(static_cast<uint32_t>(inj_row[s]));
      inj_s[s] = __fmul_rn(2.0f, triton_sigmoid(__fdiv_rn(inj_val, hc_f)));
    }
    float bv[8];
    unpack8(b_raw, bv);
#pragma unroll
    for (int s = 0; s < kHC; ++s) {
      float rv[8], ov[8];
      unpack8(r_raw[s], rv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ov[i] = __builtin_fmaf(bv[i], inj_s[s], rv[i]);
      }
      *reinterpret_cast<uint4*>(out_base + int64_t(s) * hc_dim) = pack8(ov);
    }
  } else {
    float bv[8];
    unpack8(b_raw, bv);
    for (int s = 0; s < hc_count; ++s) {
      const float inj_val = bf16_lo(static_cast<uint32_t>(inj_row[s]));
      const float inj_s = __fmul_rn(2.0f, triton_sigmoid(__fdiv_rn(inj_val, hc_f)));
      const int64_t s_off = int64_t(s) * hc_dim;
      float rv[8], ov[8];
      unpack8(*reinterpret_cast<const uint4*>(res_base + s_off), rv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ov[i] = __builtin_fmaf(bv[i], inj_s, rv[i]);
      }
      *reinterpret_cast<uint4*>(out_base + s_off) = pack8(ov);
    }
  }
}

// ---------------------------------------------------------------------------
// 4. grouped_gemma_rmsnorm_bf16
// ---------------------------------------------------------------------------

template <int kWarps, int kReps, bool kShared>
__global__ __launch_bounds__(kWarps* kWave) void grouped_gemma_rmsnorm_bf16_kernel(
    uint16_t* out, int64_t stride_out, const uint16_t* x, int64_t stride_x,
    const uint16_t* __restrict__ weight, int group_dim, int num_groups, float eps) {
  constexpr int kThreads = kWarps * kWave;
  constexpr int kVals = 8 * kReps;
  const uint32_t pid = blockIdx.x;
  const int group_id = static_cast<int>(pid % static_cast<uint32_t>(num_groups));
  const int64_t row = static_cast<int64_t>(pid / static_cast<uint32_t>(num_groups));
  const int64_t g_off = int64_t(group_id) * group_dim;
  const int tid = threadIdx.x, lane = tid % kWave, warp = tid / kWave;

  const uint16_t* x_grp = x + row * stride_x + g_off;
  const uint16_t* w_grp = kShared ? weight : (weight + g_off);

  float s[kVals];
  uint4 w_raw = make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int j = 0; j < kReps; ++j) {
    const int col = 8 * tid + 8 * kThreads * j;
    if (col < group_dim) {
      float xv[8];
      unpack8(*reinterpret_cast<const uint4*>(x_grp + col), xv);
#pragma unroll
      for (int i = 0; i < 8; ++i) s[8 * j + i] = xv[i];
      if constexpr (kReps == 1) {
        w_raw = *reinterpret_cast<const uint4*>(w_grp + col);
      }
    } else {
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

  __shared__ float s_part[kWarps];
  if (lane == 0) s_part[warp] = v;
  barrier();

  float part[kWarps];
#pragma unroll
  for (int i = 0; i < kWarps; ++i) part[i] = s_part[i];
#pragma unroll
  for (int len = kWarps; len > 1; len /= 2)
#pragma unroll
    for (int i = 0; i < len / 2; ++i) part[i] = __fadd_rn(part[i], part[i + len / 2]);

  const float var = __fdiv_rn(part[0], static_cast<float>(group_dim));
  const float rrms = __fdiv_rn(1.0f, __builtin_amdgcn_sqrtf(__fadd_rn(var, eps)));

  uint16_t* out_grp = out + row * stride_out + g_off;
#pragma unroll
  for (int j = 0; j < kReps; ++j) {
    const int col = 8 * tid + 8 * kThreads * j;
    if (col >= group_dim) continue;
    float wv[8], yv[8];
    if constexpr (kReps == 1) {
      unpack8(w_raw, wv);
    } else {
      unpack8(*reinterpret_cast<const uint4*>(w_grp + col), wv);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float t = __fmul_rn(s[8 * j + i], rrms);
      yv[i] = __builtin_fmaf(t, wv[i], t);
    }
    *reinterpret_cast<uint4*>(out_grp + col) = pack8(yv);
  }
}

template <bool kShared>
void launch_grouped_norm(int64_t total_groups, int group_dim, int num_groups, uint16_t* out,
                         int64_t stride_out, const uint16_t* x, int64_t stride_x,
                         const uint16_t* w, float eps, hipStream_t stream) {
  const dim3 grid(static_cast<uint32_t>(total_groups));
  if (group_dim <= 2048) {
    grouped_gemma_rmsnorm_bf16_kernel<8, 1, kShared>
        <<<grid, 8 * kWave, 0, stream>>>(out, stride_out, x, stride_x, w, group_dim, num_groups,
                                         eps);
  } else if (group_dim <= 4096) {
    grouped_gemma_rmsnorm_bf16_kernel<16, 1, kShared>
        <<<grid, 16 * kWave, 0, stream>>>(out, stride_out, x, stride_x, w, group_dim, num_groups,
                                          eps);
  } else {
    grouped_gemma_rmsnorm_bf16_kernel<16, 2, kShared>
        <<<grid, 16 * kWave, 0, stream>>>(out, stride_out, x, stride_x, w, group_dim, num_groups,
                                          eps);
  }
}

int pick_1d_threads(int64_t work) {
  if (work <= 32) return 32;
  if (work <= 128) return 64;
  if (work <= 1024) return 128;
  return 256;
}

}  // namespace

void hc_silu_bf16(torch::Tensor& out, const torch::Tensor& x, int64_t hc_count) {
  TORCH_CHECK(x.is_cuda() && out.is_cuda() && x.device() == out.device() &&
                  x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 &&
                  x.dim() == 2 && out.dim() == 2 && x.size(0) == out.size(0) &&
                  x.size(1) == out.size(1) && x.stride(1) == 1 && out.stride(1) == 1,
              "hc_silu_bf16: x and out must be matching CUDA bf16 [M, D] tensors with unit col "
              "stride");
  TORCH_CHECK(hc_count >= 1, "hc_silu_bf16: hc_count must be >= 1");

  const int64_t rows = x.size(0), dim = x.size(1);
  if (rows == 0 || dim == 0) return;

  const c10::DeviceGuard device_guard(x.device());
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const float hc_f = static_cast<float>(hc_count);

  const bool vec8 =
      (dim % 8 == 0) && (rows <= 1 || (x.stride(0) % 8 == 0 && out.stride(0) % 8 == 0)) &&
      (reinterpret_cast<uintptr_t>(xp) % 16 == 0) && (reinterpret_cast<uintptr_t>(op) % 16 == 0);

  if (vec8) {
    const int64_t vecs_per_row = dim / 8;
    const int64_t total_vecs = rows * vecs_per_row;
    const int threads = pick_1d_threads(total_vecs);
    const int64_t blocks =
        std::min<int64_t>((total_vecs + threads - 1) / threads, (int64_t(1) << 31) - 1);
    hc_silu_vec8_kernel<<<static_cast<uint32_t>(blocks), threads, 0, stream>>>(
        op, out.stride(0), xp, x.stride(0), vecs_per_row, total_vecs, hc_f);
  } else {
    const int64_t total_elems = rows * dim;
    const int threads = pick_1d_threads(total_elems);
    const int64_t blocks =
        std::min<int64_t>((total_elems + threads - 1) / threads, (int64_t(1) << 31) - 1);
    hc_silu_scalar_kernel<<<static_cast<uint32_t>(blocks), threads, 0, stream>>>(
        op, out.stride(0), xp, x.stride(0), dim, total_elems, hc_f);
  }
}

void hc_gate_mix_bf16(torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& gate,
                      int64_t hc_count) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2,
              "hc_gate_mix_bf16: x must be a CUDA bf16 [M, hc_count * hc_dim] tensor");
  const auto dev = x.device();
  const int64_t rows = x.size(0), dim = x.size(1);
  TORCH_CHECK(hc_count >= 1 && hc_count <= 8, "hc_gate_mix_bf16: hc_count must be in 1..8");
  TORCH_CHECK(dim > 0 && dim % hc_count == 0,
              "hc_gate_mix_bf16: dim must be positive and divisible by hc_count");
  const int64_t hc_dim = dim / hc_count;
  TORCH_CHECK(hc_dim >= 8 && hc_dim % 8 == 0,
              "hc_gate_mix_bf16: hc_dim must be a positive multiple of 8");
  const bool use_large = (rows >= 128 && hc_dim >= 1024);
  const int threads = use_large ? kTileThreadsLarge : kTileThreadsSmall;
  const int64_t tile_blocks = (hc_dim / 8 + threads - 1) / threads;
  const int64_t total_blocks = rows * tile_blocks;
  TORCH_CHECK(total_blocks < (int64_t(1) << 31), "hc_gate_mix_bf16: grid exceeds 32-bit limit");

  check_aligned_rows(x, rows, dim, dev, "hc_gate_mix_bf16", "x");
  check_aligned_rows(gate, rows, dim, dev, "hc_gate_mix_bf16", "gate");
  check_aligned_rows(out, rows, hc_dim, dev, "hc_gate_mix_bf16", "out");

  if (rows == 0) return;

  const c10::DeviceGuard device_guard(dev);
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* gp = reinterpret_cast<const uint16_t*>(gate.data_ptr());
  const uint32_t grid_x = static_cast<uint32_t>(total_blocks);
  const int tb = static_cast<int>(tile_blocks);

  if (use_large) {
    if (hc_count == 4) {
      hc_gate_mix_bf16_kernel<4, kTileThreadsLarge><<<grid_x, kTileThreadsLarge, 0, stream>>>(
          op, out.stride(0), xp, x.stride(0), gp, gate.stride(0), hc_dim, tb, 4);
    } else {
      hc_gate_mix_bf16_kernel<0, kTileThreadsLarge><<<grid_x, kTileThreadsLarge, 0, stream>>>(
          op, out.stride(0), xp, x.stride(0), gp, gate.stride(0), hc_dim, tb,
          static_cast<int>(hc_count));
    }
  } else {
    if (hc_count == 4) {
      hc_gate_mix_bf16_kernel<4, kTileThreadsSmall><<<grid_x, kTileThreadsSmall, 0, stream>>>(
          op, out.stride(0), xp, x.stride(0), gp, gate.stride(0), hc_dim, tb, 4);
    } else {
      hc_gate_mix_bf16_kernel<0, kTileThreadsSmall><<<grid_x, kTileThreadsSmall, 0, stream>>>(
          op, out.stride(0), xp, x.stride(0), gp, gate.stride(0), hc_dim, tb,
          static_cast<int>(hc_count));
    }
  }
}

void hc_combine_bf16(torch::Tensor& out, const torch::Tensor& residual,
                     const torch::Tensor& block_output, const torch::Tensor& injection_logits,
                     int64_t hc_count) {
  TORCH_CHECK(residual.is_cuda() && residual.dim() == 2,
              "hc_combine_bf16: residual must be a CUDA bf16 [M, hc_count * hc_dim] tensor");
  const auto dev = residual.device();
  const int64_t rows = residual.size(0), dim = residual.size(1);
  TORCH_CHECK(hc_count >= 1 && hc_count <= 8, "hc_combine_bf16: hc_count must be in 1..8");
  TORCH_CHECK(dim > 0 && dim % hc_count == 0,
              "hc_combine_bf16: dim must be positive and divisible by hc_count");
  const int64_t hc_dim = dim / hc_count;
  TORCH_CHECK(hc_dim >= 8 && hc_dim % 8 == 0,
              "hc_combine_bf16: hc_dim must be a positive multiple of 8");
  const bool use_large = (rows >= 128 && hc_dim >= 1024);
  const int threads = use_large ? kTileThreadsLarge : kTileThreadsSmall;
  const int64_t tile_blocks = (hc_dim / 8 + threads - 1) / threads;
  const int64_t total_blocks = rows * tile_blocks;
  TORCH_CHECK(total_blocks < (int64_t(1) << 31), "hc_combine_bf16: grid exceeds 32-bit limit");

  check_aligned_rows(residual, rows, dim, dev, "hc_combine_bf16", "residual");
  check_aligned_rows(out, rows, dim, dev, "hc_combine_bf16", "out");
  check_aligned_rows(block_output, rows, hc_dim, dev, "hc_combine_bf16", "block_output");
  TORCH_CHECK(injection_logits.is_cuda() && injection_logits.device() == dev &&
                  injection_logits.scalar_type() == at::kBFloat16 &&
                  injection_logits.dim() == 2 && injection_logits.size(0) == rows &&
                  injection_logits.size(1) == hc_count && injection_logits.stride(1) == 1,
              "hc_combine_bf16: injection_logits must be bf16 [rows, hc_count], unit col stride");

  if (rows == 0) return;

  const c10::DeviceGuard device_guard(dev);
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  const auto* rp = reinterpret_cast<const uint16_t*>(residual.data_ptr());
  const auto* bp = reinterpret_cast<const uint16_t*>(block_output.data_ptr());
  const auto* ip = reinterpret_cast<const uint16_t*>(injection_logits.data_ptr());
  const uint32_t grid_x = static_cast<uint32_t>(total_blocks);
  const int tb = static_cast<int>(tile_blocks);

  if (use_large) {
    if (hc_count == 4) {
      hc_combine_bf16_kernel<4, kTileThreadsLarge><<<grid_x, kTileThreadsLarge, 0, stream>>>(
          op, out.stride(0), rp, residual.stride(0), bp, block_output.stride(0), ip,
          injection_logits.stride(0), hc_dim, tb, 4);
    } else {
      hc_combine_bf16_kernel<0, kTileThreadsLarge><<<grid_x, kTileThreadsLarge, 0, stream>>>(
          op, out.stride(0), rp, residual.stride(0), bp, block_output.stride(0), ip,
          injection_logits.stride(0), hc_dim, tb, static_cast<int>(hc_count));
    }
  } else {
    if (hc_count == 4) {
      hc_combine_bf16_kernel<4, kTileThreadsSmall><<<grid_x, kTileThreadsSmall, 0, stream>>>(
          op, out.stride(0), rp, residual.stride(0), bp, block_output.stride(0), ip,
          injection_logits.stride(0), hc_dim, tb, 4);
    } else {
      hc_combine_bf16_kernel<0, kTileThreadsSmall><<<grid_x, kTileThreadsSmall, 0, stream>>>(
          op, out.stride(0), rp, residual.stride(0), bp, block_output.stride(0), ip,
          injection_logits.stride(0), hc_dim, tb, static_cast<int>(hc_count));
    }
  }
}

void grouped_gemma_rmsnorm_bf16(torch::Tensor& out, const torch::Tensor& x,
                                const torch::Tensor& weight, double eps, int64_t num_groups) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2,
              "grouped_gemma_rmsnorm_bf16: x must be a CUDA bf16 [M, num_groups * group_dim] "
              "tensor");
  const auto dev = x.device();
  const int64_t rows = x.size(0), dim = x.size(1);
  TORCH_CHECK(num_groups >= 1, "grouped_gemma_rmsnorm_bf16: num_groups must be >= 1");
  TORCH_CHECK(dim > 0 && dim % num_groups == 0,
              "grouped_gemma_rmsnorm_bf16: dim must be positive and divisible by num_groups");
  const int64_t group_dim = dim / num_groups;
  TORCH_CHECK(group_dim >= 8 && group_dim <= 8192 && group_dim % 8 == 0,
              "grouped_gemma_rmsnorm_bf16: group_dim must be a multiple of 8 in 8..8192");
  TORCH_CHECK(rows <= ((int64_t(1) << 31) - 1) / num_groups,
              "grouped_gemma_rmsnorm_bf16: rows * num_groups must fit in 32-bit grid");

  check_aligned_rows(x, rows, dim, dev, "grouped_gemma_rmsnorm_bf16", "x");
  check_aligned_rows(out, rows, dim, dev, "grouped_gemma_rmsnorm_bf16", "out");
  TORCH_CHECK(weight.is_cuda() && weight.device() == dev &&
                  weight.scalar_type() == at::kBFloat16 && weight.is_contiguous() &&
                  (weight.numel() == group_dim || weight.numel() == dim) &&
                  reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
              "grouped_gemma_rmsnorm_bf16: weight must be contiguous bf16 [group_dim] or [dim], "
              "16-byte aligned");

  if (rows == 0) return;

  const c10::DeviceGuard device_guard(dev);
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint16_t*>(weight.data_ptr());
  const int64_t total_groups = rows * num_groups;
  const bool shared = weight.numel() == group_dim;

  if (shared) {
    launch_grouped_norm<true>(total_groups, static_cast<int>(group_dim),
                              static_cast<int>(num_groups), op, out.stride(0), xp, x.stride(0), wp,
                              static_cast<float>(eps), stream);
  } else {
    launch_grouped_norm<false>(total_groups, static_cast<int>(group_dim),
                               static_cast<int>(num_groups), op, out.stride(0), xp, x.stride(0), wp,
                               static_cast<float>(eps), stream);
  }
}

}  // namespace strix
