// SPDX-License-Identifier: GPL-3.0-only
// Flint bf16 elementwise / norm / QK-norm+RoPE ops for gfx1151 (RDNA3.5, wave32):
//   - flint_rms_norm_bf16: RMSNorm and in-place fused residual-add RMSNorm
//     (vllm/models/flint/ops/norm.py), unrounded fp32 sum s = x + residual,
//     residual = bf16(s), out = bf16(s * rsqrtf(mean(s^2) + eps) * w).
//   - flint_silu_and_mul_bf16: bf16((g / (1 + exp(-g))) * u) in fp32, single
//     rounding, uint4 vectorized.
//   - flint_qk_norm_rope_bf16: ROCm (k_cache is None) per-head Q/K RMSNorm ->
//     bf16 round-trip -> optional fp32 NeoX RoPE (vllm/models/flint/ops/qk_norm_rope.py).
//     Skips V heads completely; heads fastest in the launch grid to avoid
//     gfx1151 DRAM channel camping; zero LDS (shuffle-based NeoX half swap).
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <optional>

#include "../strix_common.h"

namespace strix {
namespace {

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

void check_bf16_2d(const torch::Tensor& t, int64_t rows, int64_t cols,
                   const char* op, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 2 &&
                  t.size(0) == rows && t.size(1) == cols && t.stride(1) == 1 &&
                  t.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              op, ": ", what,
              " must be CUDA bf16 [", rows, ", ", cols,
              "], unit column stride, 16-byte aligned rows");
}

void check_bf16_1d(const torch::Tensor& t, int64_t n, const char* op,
                   const char* what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 1 &&
                  t.size(0) == n && t.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              op, ": ", what, " must be contiguous CUDA bf16 [", n,
              "], 16-byte aligned");
}

// ---------------------------------------------------------------------------
// 1. flint_rms_norm_bf16 (plain RMSNorm and in-place fused_add_rms_norm)
// ---------------------------------------------------------------------------

constexpr float kInvSqrt128 = 0.08838834764831845f;

// 128-point Walsh-Hadamard transform over 16 consecutive lanes holding 8
// elements each (16 * 8 = 128 elements; stays strictly inside half-waves
// 0..15 and 16..31).
__device__ __forceinline__ void h128_halfwave_8(float (&o)[8], int lane) {
  {
    const float a0 = o[0] + o[1], a1 = o[0] - o[1];
    const float a2 = o[2] + o[3], a3 = o[2] - o[3];
    const float a4 = o[4] + o[5], a5 = o[4] - o[5];
    const float a6 = o[6] + o[7], a7 = o[6] - o[7];
    const float b0 = a0 + a2, b2 = a0 - a2;
    const float b1 = a1 + a3, b3 = a1 - a3;
    const float b4 = a4 + a6, b6 = a4 - a6;
    const float b5 = a5 + a7, b7 = a5 - a7;
    o[0] = b0 + b4;
    o[4] = b0 - b4;
    o[1] = b1 + b5;
    o[5] = b1 - b5;
    o[2] = b2 + b6;
    o[6] = b2 - b6;
    o[3] = b3 + b7;
    o[7] = b3 - b7;
  }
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

// Note: `out` may alias `x` (fused_add_rms_norm is in-place on x), so neither
// `out` nor `x` is __restrict__. Each thread loads its columns into registers
// before any output store (and with a barrier for kWarps > 1).
template <int kWarps, int kReps, bool kResidual, bool kHad128>
__global__ __launch_bounds__(kWarps * kWave) void flint_rms_norm_kernel(
    uint16_t* out, int64_t out_stride, const uint16_t* x, int64_t x_stride,
    const uint16_t* __restrict__ w, uint16_t* res, int64_t res_stride, int n,
    float eps) {
  constexpr int kThreads = kWarps * kWave;
  constexpr int kVals = 8 * kReps;
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int warp = tid / kWave;

  float s[kVals];
  float ss = 0.f;

#pragma unroll
  for (int j = 0; j < kReps; ++j) {
    const int col = 8 * tid + 8 * kThreads * j;
    float xv[8], rv[8];
    if (col < n) {
      unpack8(*reinterpret_cast<const uint4*>(x + row * x_stride + col), xv);
      if constexpr (kResidual) {
        unpack8(*reinterpret_cast<const uint4*>(res + row * res_stride + col), rv);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        xv[i] = 0.f;
        rv[i] = 0.f;
      }
    }
    float sv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sv[i] = kResidual ? (xv[i] + rv[i]) : xv[i];
      s[8 * j + i] = sv[i];
      ss += sv[i] * sv[i];
    }
    if constexpr (kResidual) {
      if (col < n) {
        *reinterpret_cast<uint4*>(res + row * res_stride + col) = pack8(sv);
      }
    }
  }

  // Overlap the weight load with the cross-wave reduction for single-pass rows.
  uint4 w_raw = {};
  if constexpr (kReps == 1) {
    if (8 * tid < n) w_raw = *reinterpret_cast<const uint4*>(w + 8 * tid);
  }

  float v = group_sum<kWave>(ss);
  float total = v;
  if constexpr (kWarps > 1) {
    __shared__ float s_part[kWarps];
    if (lane == 0) s_part[warp] = v;
    barrier();
    total = 0.f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) total += s_part[i];
  }

  const float rs = rsqrtf(total / static_cast<float>(n) + eps);

#pragma unroll
  for (int j = 0; j < kReps; ++j) {
    const int col = 8 * tid + 8 * kThreads * j;
    if (col >= n) continue;
    float wv[8], ov[8];
    if constexpr (kReps == 1) {
      unpack8(w_raw, wv);
    } else {
      unpack8(*reinterpret_cast<const uint4*>(w + col), wv);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) ov[i] = s[8 * j + i] * rs * wv[i];
    if constexpr (kHad128) h128_halfwave_8(ov, lane);
    *reinterpret_cast<uint4*>(out + row * out_stride + col) = pack8(ov);
  }
}

template <bool kResidual, bool kHad128>
void launch_rms_norm(int64_t rows, int n, uint16_t* out, int64_t out_stride,
                     const uint16_t* x, int64_t x_stride, const uint16_t* w,
                     uint16_t* res, int64_t res_stride, float eps,
                     hipStream_t stream) {
  const dim3 grid(static_cast<uint32_t>(rows));
  if (n <= 256) {
    flint_rms_norm_kernel<1, 1, kResidual, kHad128><<<grid, 1 * kWave, 0, stream>>>(
        out, out_stride, x, x_stride, w, res, res_stride, n, eps);
  } else if (n <= 512) {
    flint_rms_norm_kernel<2, 1, kResidual, kHad128><<<grid, 2 * kWave, 0, stream>>>(
        out, out_stride, x, x_stride, w, res, res_stride, n, eps);
  } else if (n <= 1024) {
    flint_rms_norm_kernel<4, 1, kResidual, kHad128><<<grid, 4 * kWave, 0, stream>>>(
        out, out_stride, x, x_stride, w, res, res_stride, n, eps);
  } else if (n <= 2048) {
    flint_rms_norm_kernel<8, 1, kResidual, kHad128><<<grid, 8 * kWave, 0, stream>>>(
        out, out_stride, x, x_stride, w, res, res_stride, n, eps);
  } else if (n <= 4096) {
    flint_rms_norm_kernel<16, 1, kResidual, kHad128><<<grid, 16 * kWave, 0, stream>>>(
        out, out_stride, x, x_stride, w, res, res_stride, n, eps);
  } else {
    flint_rms_norm_kernel<16, 2, kResidual, kHad128><<<grid, 16 * kWave, 0, stream>>>(
        out, out_stride, x, x_stride, w, res, res_stride, n, eps);
  }
}

// ---------------------------------------------------------------------------
// 2. flint_silu_and_mul_bf16 & gelu_tanh_and_mul_bf16
// ---------------------------------------------------------------------------

template <bool kGeluTanh>
__device__ __forceinline__ float gate_act(float g) {
  if constexpr (kGeluTanh) {
    // 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3))) == g * sigmoid(2z).
    const float z = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    return g * triton_sigmoid(2.0f * z);
  } else {
    return g / (1.0f + triton_expf(-g));
  }
}

template <bool kGeluTanh>
__global__ __launch_bounds__(256) void flint_silu_and_mul_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x,
    int64_t x_stride, int64_t d, int64_t vecs_per_row, int64_t total_vecs) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) return;
  const int64_t row = idx / vecs_per_row;
  const int64_t col = (idx - row * vecs_per_row) * 8;
  const uint16_t* x_row = x + row * x_stride;

  float gv[8], uv[8], ov[8];
  unpack8(*reinterpret_cast<const uint4*>(x_row + col), gv);
  unpack8(*reinterpret_cast<const uint4*>(x_row + d + col), uv);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ov[i] = gate_act<kGeluTanh>(gv[i]) * uv[i];
  }
  *reinterpret_cast<uint4*>(out + row * d + col) = pack8(ov);
}

// Fused {SiLU,GeLU-tanh}*up + 128-point Walsh-Hadamard transform in registers:
// each wave32 owns one 128-element chunk (4 elements per lane, zero LDS, zero
// DRAM round-trip).
template <bool kGeluTanh>
__global__ __launch_bounds__(8 * kWave) void flint_silu_and_mul_h128_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x,
    int64_t x_stride, int64_t d, int64_t chunks_per_row, int64_t total_chunks) {
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  const int64_t cid = int64_t(blockIdx.x) * 8 + wave;
  if (cid >= total_chunks) return;

  const int64_t row = cid / chunks_per_row;
  const int64_t col = (cid - row * chunks_per_row) * 128 + lane * 4;
  const uint16_t* x_row = x + row * x_stride;

  const uint2 gw = *reinterpret_cast<const uint2*>(x_row + col);
  const uint2 uw = *reinterpret_cast<const uint2*>(x_row + d + col);
  float v0 = gate_act<kGeluTanh>(bf16_lo(gw.x)) * bf16_lo(uw.x);
  float v1 = gate_act<kGeluTanh>(bf16_hi(gw.x)) * bf16_hi(uw.x);
  float v2 = gate_act<kGeluTanh>(bf16_lo(gw.y)) * bf16_lo(uw.y);
  float v3 = gate_act<kGeluTanh>(bf16_hi(gw.y)) * bf16_hi(uw.y);

  // Stage 0 (stride 1) & Stage 1 (stride 2) intra-lane.
  {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2;
    v2 = a0 - a2;
    v1 = a1 + a3;
    v3 = a1 - a3;
  }
  // Stages 2..6 (strides 4, 8, 16, 32, 64) across the 32 lanes.
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = xor_shuffle_f32(v0, mask);
    const float p1 = xor_shuffle_f32(v1, mask);
    const float p2 = xor_shuffle_f32(v2, mask);
    const float p3 = xor_shuffle_f32(v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  v0 *= kInvSqrt128;
  v1 *= kInvSqrt128;
  v2 *= kInvSqrt128;
  v3 *= kInvSqrt128;
  *reinterpret_cast<uint2*>(out + row * d + col) =
      make_uint2(pack_bf16x2(v0, v1), pack_bf16x2(v2, v3));
}

// ---------------------------------------------------------------------------
// 3. flint_qk_norm_rope_bf16 (ROCm path, k_cache/v_cache None, skips V heads)
// ---------------------------------------------------------------------------

template <int kHeadDim, bool kApplyRope, int kToksPerBlock>
__global__ __launch_bounds__(kWave) void flint_qk_norm_rope_kernel(
    uint16_t* __restrict__ q_out, int64_t q_out_stride,
    uint16_t* __restrict__ qkv, int64_t qkv_stride,
    const int64_t* __restrict__ pos64, const int32_t* __restrict__ pos32,
    int64_t pos_stride, const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ k_weight, const float* __restrict__ cos_sin,
    int64_t cos_sin_stride, int64_t num_tokens, int num_q_heads,
    int total_qk_heads, float eps) {
  constexpr int kLanesPerHead = kHeadDim / 8;
  constexpr int kHalfLanes = kLanesPerHead / 2;
  constexpr int kHeadsPerWave = kWave / kLanesPerHead;

  const int lane_in_head = threadIdx.x % kLanesPerHead;
  const int head_in_wave = threadIdx.x / kLanesPerHead;
  const int head = blockIdx.x * kHeadsPerWave + head_in_wave;
  if (head >= total_qk_heads) return;

  const bool is_q = head < num_q_heads;
  const int col = lane_in_head * 8;

  // Load norm weight once for all tokens processed by this block.
  float wf[8];
  const uint16_t* w_ptr = is_q ? q_weight : k_weight;
  unpack8(*reinterpret_cast<const uint4*>(w_ptr + col), wf);

  const int half_col = (lane_in_head & (kHalfLanes - 1)) * 8;
  const bool is_second = lane_in_head >= kHalfLanes;
  const float sign_sin = is_second ? 1.0f : -1.0f;

  const int64_t num_tok_blocks = (num_tokens + kToksPerBlock - 1) / kToksPerBlock;
  for (int64_t tb = blockIdx.y; tb < num_tok_blocks; tb += gridDim.y) {
    const int64_t t_base = tb * kToksPerBlock;
#pragma unroll
    for (int dt = 0; dt < kToksPerBlock; ++dt) {
      const int64_t t = t_base + dt;
      if (t >= num_tokens) break;

      uint16_t* qkv_head = qkv + t * qkv_stride + int64_t(head) * kHeadDim;
      float xf[8];
      unpack8(*reinterpret_cast<const uint4*>(qkv_head + col), xf);

      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += xf[i] * xf[i];
      const float var =
          group_sum<kLanesPerHead>(ss) * (1.0f / static_cast<float>(kHeadDim));
      const float rs = rsqrtf(var + eps);

      float nf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) nf[i] = xf[i] * rs * wf[i];
      uint4 out_v = pack8(nf);

      if constexpr (kApplyRope) {
        // Exact bf16 round-trip before RoPE, matching qk_norm_rope.py.
        unpack8(out_v, nf);
        const int64_t pos = pos64 ? pos64[t * pos_stride]
                                  : static_cast<int64_t>(pos32[t * pos_stride]);
        const float* cs = cos_sin + pos * cos_sin_stride;
        const float4 c0 = *reinterpret_cast<const float4*>(cs + half_col);
        const float4 c1 = *reinterpret_cast<const float4*>(cs + half_col + 4);
        const float4 s0 =
            *reinterpret_cast<const float4*>(cs + (kHeadDim / 2) + half_col);
        const float4 s1 =
            *reinterpret_cast<const float4*>(cs + (kHeadDim / 2) + half_col + 4);
        const float cf[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float sf[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

        float rf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float partner = xor_shuffle_f32(nf[i], kHalfLanes);
          rf[i] = nf[i] * cf[i] + partner * (sign_sin * sf[i]);
        }
        out_v = pack8(rf);
      }

      uint16_t* dst =
          is_q ? (q_out + t * q_out_stride + int64_t(head) * kHeadDim) : qkv_head;
      *reinterpret_cast<uint4*>(dst + col) = out_v;
    }
  }
}

template <int kHeadDim, bool kApplyRope>
void launch_qk_norm_rope(uint16_t* q_out, int64_t q_out_stride, uint16_t* qkv,
                         int64_t qkv_stride, const int64_t* pos64,
                         const int32_t* pos32, int64_t pos_stride,
                         const uint16_t* q_weight, const uint16_t* k_weight,
                         const float* cos_sin, int64_t cos_sin_stride,
                         int64_t num_tokens, int num_q_heads,
                         int total_qk_heads, float eps, hipStream_t stream) {
  constexpr int kHeadsPerWave = kWave / (kHeadDim / 8);
  const int64_t head_blocks = (total_qk_heads + kHeadsPerWave - 1) / kHeadsPerWave;
  if (num_tokens < 128) {
    const dim3 grid(static_cast<uint32_t>(head_blocks),
                    static_cast<uint32_t>(num_tokens));
    flint_qk_norm_rope_kernel<kHeadDim, kApplyRope, 1>
        <<<grid, kWave, 0, stream>>>(
            q_out, q_out_stride, qkv, qkv_stride, pos64, pos32, pos_stride,
            q_weight, k_weight, cos_sin, cos_sin_stride, num_tokens, num_q_heads,
            total_qk_heads, eps);
  } else {
    constexpr int kToksPerBlock = 4;
    const int64_t tok_blocks = (num_tokens + kToksPerBlock - 1) / kToksPerBlock;
    const dim3 grid(static_cast<uint32_t>(head_blocks),
                    static_cast<uint32_t>(std::min<int64_t>(tok_blocks, 65535)));
    flint_qk_norm_rope_kernel<kHeadDim, kApplyRope, kToksPerBlock>
        <<<grid, kWave, 0, stream>>>(
            q_out, q_out_stride, qkv, qkv_stride, pos64, pos32, pos_stride,
            q_weight, k_weight, cos_sin, cos_sin_stride, num_tokens, num_q_heads,
            total_qk_heads, eps);
  }
}

}  // namespace

void flint_rms_norm_bf16(torch::Tensor& out, const torch::Tensor& x,
                         const torch::Tensor& weight,
                         std::optional<torch::Tensor> residual, double eps,
                         bool hadamard128) {
  TORCH_CHECK(x.dim() == 2, "flint_rms_norm_bf16: x must be 2D [rows, hidden]");
  const int64_t rows = x.size(0);
  const int64_t n = x.size(1);
  TORCH_CHECK(n >= 8 && n <= 8192 && n % 8 == 0,
              "flint_rms_norm_bf16: hidden must be a multiple of 8 in 8..8192, got ",
              n);
  if (hadamard128) {
    TORCH_CHECK(n % 128 == 0,
                "flint_rms_norm_bf16: hadamard128 requires hidden % 128 == 0, got ",
                n);
  }
  check_bf16_2d(x, rows, n, "flint_rms_norm_bf16", "x");
  check_bf16_2d(out, rows, n, "flint_rms_norm_bf16", "out");
  check_bf16_1d(weight, n, "flint_rms_norm_bf16", "weight");
  TORCH_CHECK(out.device() == x.device() && weight.device() == x.device(),
              "flint_rms_norm_bf16: tensors must be on the same device");
  if (residual.has_value()) {
    check_bf16_2d(*residual, rows, n, "flint_rms_norm_bf16", "residual");
    TORCH_CHECK(residual->device() == x.device(),
                "flint_rms_norm_bf16: residual must be on the same device as x");
  }
  if (rows == 0) return;
  TORCH_CHECK(rows < (int64_t(1) << 31),
              "flint_rms_norm_bf16: at most 2^31 - 1 rows");

  const c10::DeviceGuard device_guard(x.device());
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint16_t*>(weight.data_ptr());
  if (residual.has_value()) {
    auto* rp = reinterpret_cast<uint16_t*>(residual->data_ptr());
    if (hadamard128) {
      launch_rms_norm<true, true>(rows, static_cast<int>(n), op, out.stride(0),
                                  xp, x.stride(0), wp, rp, residual->stride(0),
                                  static_cast<float>(eps), stream);
    } else {
      launch_rms_norm<true, false>(rows, static_cast<int>(n), op, out.stride(0),
                                   xp, x.stride(0), wp, rp, residual->stride(0),
                                   static_cast<float>(eps), stream);
    }
  } else {
    if (hadamard128) {
      launch_rms_norm<false, true>(rows, static_cast<int>(n), op, out.stride(0),
                                   xp, x.stride(0), wp, nullptr, 0,
                                   static_cast<float>(eps), stream);
    } else {
      launch_rms_norm<false, false>(rows, static_cast<int>(n), op, out.stride(0),
                                    xp, x.stride(0), wp, nullptr, 0,
                                    static_cast<float>(eps), stream);
    }
  }
}

namespace {

template <bool kGeluTanh>
void launch_gated_mul_bf16(torch::Tensor& out, const torch::Tensor& x,
                           bool hadamard128, const char* op) {
  TORCH_CHECK(x.dim() == 2 && out.dim() == 2, op, ": x and out must be 2D");
  const int64_t rows = x.size(0);
  const int64_t d2 = x.size(1);
  TORCH_CHECK(d2 >= 16 && d2 % 16 == 0, op,
              ": x.size(1) must be 2*D with D > 0, D % 8 == 0");
  const int64_t d = d2 / 2;
  check_bf16_2d(x, rows, d2, op, "x");
  check_bf16_2d(out, rows, d, op, "out");
  TORCH_CHECK(out.is_contiguous(), op, ": out must be contiguous");
  TORCH_CHECK(out.device() == x.device(), op,
              ": out and x must be on the same device");
  if (rows == 0) return;

  const c10::DeviceGuard device_guard(x.device());
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  if (hadamard128) {
    TORCH_CHECK(d % 128 == 0, op, ": hadamard128 requires D % 128 == 0, got ", d);
    const int64_t chunks_per_row = d / 128;
    const int64_t total_chunks = rows * chunks_per_row;
    const int64_t blocks = (total_chunks + 7) / 8;
    TORCH_CHECK(blocks < (int64_t(1) << 31), op,
                ": grid exceeds 2^31 - 1 blocks");
    flint_silu_and_mul_h128_kernel<kGeluTanh>
        <<<static_cast<uint32_t>(blocks), 8 * kWave, 0, stream>>>(
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            reinterpret_cast<const uint16_t*>(x.data_ptr()), x.stride(0), d,
            chunks_per_row, total_chunks);
    return;
  }
  const int64_t vecs_per_row = d / 8;
  const int64_t total_vecs = rows * vecs_per_row;
  constexpr int kMaxThreads = 256;
  const int threads =
      total_vecs < kMaxThreads
          ? static_cast<int>(((total_vecs + kWave - 1) / kWave) * kWave)
          : kMaxThreads;
  const int64_t blocks = (total_vecs + threads - 1) / threads;
  TORCH_CHECK(blocks < (int64_t(1) << 31), op,
              ": grid exceeds 2^31 - 1 blocks");

  flint_silu_and_mul_kernel<kGeluTanh>
      <<<static_cast<uint32_t>(blocks), threads, 0, stream>>>(
          reinterpret_cast<uint16_t*>(out.data_ptr()),
          reinterpret_cast<const uint16_t*>(x.data_ptr()), x.stride(0), d,
          vecs_per_row, total_vecs);
}

}  // namespace

void flint_silu_and_mul_bf16(torch::Tensor& out, const torch::Tensor& x,
                             bool hadamard128) {
  launch_gated_mul_bf16<false>(out, x, hadamard128, "flint_silu_and_mul_bf16");
}

void gelu_tanh_and_mul_bf16(torch::Tensor& out, const torch::Tensor& x,
                            bool hadamard128) {
  launch_gated_mul_bf16<true>(out, x, hadamard128, "gelu_tanh_and_mul_bf16");
}

void flint_qk_norm_rope_bf16(torch::Tensor& q_out, torch::Tensor& qkv,
                             const torch::Tensor& positions,
                             const torch::Tensor& q_weight,
                             const torch::Tensor& k_weight,
                             const std::optional<torch::Tensor>& cos_sin_cache,
                             double eps, int64_t num_q_heads,
                             int64_t num_kv_heads, int64_t head_dim) {
  TORCH_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256,
              "flint_qk_norm_rope_bf16: head_dim must be 64, 128, or 256, got ",
              head_dim);
  TORCH_CHECK(num_q_heads > 0 && num_kv_heads > 0,
              "flint_qk_norm_rope_bf16: num_q_heads and num_kv_heads must be > 0");
  TORCH_CHECK(qkv.dim() == 2 && q_out.dim() == 2,
              "flint_qk_norm_rope_bf16: qkv and q_out must be 2D");
  const int64_t num_tokens = qkv.size(0);
  const int64_t qkv_cols = (num_q_heads + 2 * num_kv_heads) * head_dim;
  const int64_t q_cols = num_q_heads * head_dim;
  check_bf16_2d(qkv, num_tokens, qkv_cols, "flint_qk_norm_rope_bf16", "qkv");
  check_bf16_2d(q_out, num_tokens, q_cols, "flint_qk_norm_rope_bf16", "q_out");
  check_bf16_1d(q_weight, head_dim, "flint_qk_norm_rope_bf16", "q_weight");
  check_bf16_1d(k_weight, head_dim, "flint_qk_norm_rope_bf16", "k_weight");
  TORCH_CHECK(q_out.device() == qkv.device() &&
                  q_weight.device() == qkv.device() &&
                  k_weight.device() == qkv.device(),
              "flint_qk_norm_rope_bf16: tensors must be on the same device");

  const int64_t* pos64 = nullptr;
  const int32_t* pos32 = nullptr;
  int64_t pos_stride = 1;
  const float* cos_sin_ptr = nullptr;
  int64_t cos_sin_stride = 0;
  const bool apply_rope = cos_sin_cache.has_value();

  if (apply_rope) {
    const torch::Tensor& cs = *cos_sin_cache;
    TORCH_CHECK(cs.is_cuda() && cs.device() == qkv.device() &&
                    cs.scalar_type() == at::kFloat && cs.dim() == 2 &&
                    cs.size(1) == head_dim && cs.stride(1) == 1 &&
                    cs.stride(0) % 4 == 0 &&
                    reinterpret_cast<uintptr_t>(cs.data_ptr()) % 16 == 0,
                "flint_qk_norm_rope_bf16: cos_sin_cache must be CUDA fp32 "
                "[max_pos, head_dim], unit col stride, 16-byte aligned rows");
    TORCH_CHECK(positions.is_cuda() && positions.device() == qkv.device() &&
                    positions.dim() == 1 && positions.size(0) == num_tokens &&
                    (positions.scalar_type() == at::kLong ||
                     positions.scalar_type() == at::kInt),
                "flint_qk_norm_rope_bf16: positions must be CUDA int64 or int32 [T]");
    if (positions.scalar_type() == at::kLong) {
      pos64 = positions.data_ptr<int64_t>();
    } else {
      pos32 = positions.data_ptr<int32_t>();
    }
    pos_stride = positions.stride(0);
    cos_sin_ptr = cs.data_ptr<float>();
    cos_sin_stride = cs.stride(0);
  }

  if (num_tokens == 0) return;

  const c10::DeviceGuard device_guard(qkv.device());
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  auto* qp = reinterpret_cast<uint16_t*>(q_out.data_ptr());
  auto* qkvp = reinterpret_cast<uint16_t*>(qkv.data_ptr());
  const auto* qwp = reinterpret_cast<const uint16_t*>(q_weight.data_ptr());
  const auto* kwp = reinterpret_cast<const uint16_t*>(k_weight.data_ptr());
  const int nq = static_cast<int>(num_q_heads);
  const int total_qk = static_cast<int>(num_q_heads + num_kv_heads);
  const float eps_f = static_cast<float>(eps);

#define STRIX_LAUNCH_QK(D)                                                   \
  do {                                                                       \
    if (apply_rope) {                                                        \
      launch_qk_norm_rope<D, true>(qp, q_out.stride(0), qkvp, qkv.stride(0), \
                                   pos64, pos32, pos_stride, qwp, kwp,       \
                                   cos_sin_ptr, cos_sin_stride, num_tokens,  \
                                   nq, total_qk, eps_f, stream);             \
    } else {                                                                 \
      launch_qk_norm_rope<D, false>(qp, q_out.stride(0), qkvp, qkv.stride(0),\
                                    nullptr, nullptr, 0, qwp, kwp, nullptr,  \
                                    0, num_tokens, nq, total_qk, eps_f,      \
                                    stream);                                 \
    }                                                                        \
  } while (0)

  if (head_dim == 128) {
    STRIX_LAUNCH_QK(128);
  } else if (head_dim == 256) {
    STRIX_LAUNCH_QK(256);
  } else {
    STRIX_LAUNCH_QK(64);
  }
#undef STRIX_LAUNCH_QK
}

}  // namespace strix
