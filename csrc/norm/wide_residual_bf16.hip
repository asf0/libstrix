// SPDX-License-Identifier: GPL-3.0-only
// Wave32 HIP kernels for Mistral 5 / NemoChonk WideResidualConnection /
// WideResidualReadout + RMSNorm on gfx1151:
//
//   1. wide_residual_read_norm_bf16:
//        factors[s] = bf16(sigmoid(read_logit[s]))
//        mixed[t, d] = bf16(sum_s factors[s] * streams[t, s, d])
//        normed[t, d] = bf16(mixed[t, d] * rsqrt(mean_D(mixed^2) + eps) * norm_w[d])
//
//   2. wide_residual_write_bf16:
//        w_fac[s] = bf16(2 * sigmoid(write_logit[s]))
//        r_fac[s] = bf16(1 - max_forget * sigmoid(-retention_logit[s]))
//        out[t, s, d] = bf16(streams[t, s, d] * r_fac[s] + update[t, d] * w_fac[s])
//
//   3. wide_residual_write_read_norm_bf16:
//        Fuses (2) directly into (1) in a single pass so streams is read once
//        across sublayer boundaries (1 block per token, 1 LDS barrier,
//        register-cached mixed[t, d] for D <= 4096).
//
// Vectorized 16-byte uint4 (8 bf16) accesses; CUDA-graph safe.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>
#include <tuple>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWave;  // 8 wave32
constexpr int kSmallWriteThreshold = 64;
constexpr int kVec = 8;
constexpr int kMaxStreams = 8;
constexpr int kMaxVecsPerThread = 2;  // D <= 4096 in registers

__device__ __forceinline__ float bf16_round_f32(float x) {
  return __uint_as_float(round_bf16_hi(x) & 0xFFFF0000u);
}

__device__ __forceinline__ float load_scalar_f32(const void* p, int kind,
                                                 int idx) {
  if (kind == 0) return static_cast<const float*>(p)[idx];
  return bf16_lo(static_cast<const uint16_t*>(p)[idx]);
}

__device__ __forceinline__ void load_weight8(const void* w, int w_kind,
                                             int64_t col, float* wf) {
  if (w_kind == 0) {
    const float4 w0 = *reinterpret_cast<const float4*>(
        static_cast<const float*>(w) + col);
    const float4 w1 = *reinterpret_cast<const float4*>(
        static_cast<const float*>(w) + col + 4);
    wf[0] = w0.x, wf[1] = w0.y, wf[2] = w0.z, wf[3] = w0.w;
    wf[4] = w1.x, wf[5] = w1.y, wf[6] = w1.z, wf[7] = w1.w;
  } else {
    const uint4 wv = *reinterpret_cast<const uint4*>(
        static_cast<const uint16_t*>(w) + col);
    const uint32_t wp[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wf[2 * i] = bf16_lo(wp[i]);
      wf[2 * i + 1] = bf16_hi(wp[i]);
    }
  }
}

__device__ __forceinline__ void unpack_u4(uint4 v, float* f) {
  const uint32_t p[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = bf16_lo(p[i]);
    f[2 * i + 1] = bf16_hi(p[i]);
  }
}

__device__ __forceinline__ uint4 pack_u4(const float* f) {
  return make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                    pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
}

inline int scalar_kind(const torch::Tensor& t, const char* name) {
  if (t.scalar_type() == at::kFloat) return 0;
  if (t.scalar_type() == at::kBFloat16) return 1;
  TORCH_CHECK(false, name, " must be fp32 or bf16");
  return 0;
}

__global__ __launch_bounds__(kThreads) void wide_residual_read_norm_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ streams,
    const void* __restrict__ read_logit, int rl_kind,
    const void* __restrict__ norm_w, int w_kind, int S, int d_vecs,
    float eps) {
  __shared__ float s_sum[kWarps];
  __shared__ float s_rf[kMaxStreams];

  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid >> 5;
  const int t = blockIdx.x;
  if (tid < S)
    s_rf[tid] = bf16_round_f32(triton_sigmoid(load_scalar_f32(read_logit, rl_kind, tid)));
  barrier();

  const int64_t t_base = int64_t(t) * S * d_vecs;
  const uint4* st_v = reinterpret_cast<const uint4*>(streams) + t_base;
  const float inv_d = 1.0f / float(d_vecs * kVec);

  if (d_vecs <= kThreads * kMaxVecsPerThread) {
    float mx[kMaxVecsPerThread][kVec];
    float ss = 0.0f;
#pragma unroll
    for (int r = 0; r < kMaxVecsPerThread; ++r) {
      const int v = tid + r * kThreads;
      if (v < d_vecs) {
        float acc[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < S; ++s) {
          const float rf = s_rf[s];
          float sv[kVec];
          unpack_u4(st_v[int64_t(s) * d_vecs + v], sv);
#pragma unroll
          for (int i = 0; i < kVec; ++i) acc[i] += sv[i] * rf;
        }
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          const float mv = bf16_round_f32(acc[i]);
          mx[r][i] = mv;
          ss += mv * mv;
        }
      }
    }
    ss = group_sum<kWave>(ss);
    if (lane == 0) s_sum[wave] = ss;
    barrier();
    float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3] + s_sum[4] +
                s_sum[5] + s_sum[6] + s_sum[7];
    const float inv_rms = rsqrtf(tot * inv_d + eps);

    uint4* dst_v = reinterpret_cast<uint4*>(out) + int64_t(t) * d_vecs;
#pragma unroll
    for (int r = 0; r < kMaxVecsPerThread; ++r) {
      const int v = tid + r * kThreads;
      if (v < d_vecs) {
        float wf[kVec];
        load_weight8(norm_w, w_kind, int64_t(v) * kVec, wf);
        float res[kVec];
#pragma unroll
        for (int i = 0; i < kVec; ++i) res[i] = mx[r][i] * inv_rms * wf[i];
        dst_v[v] = pack_u4(res);
      }
    }
    return;
  }

  // General fallback for D > 4096 (two passes over L2-cached streams).
  float ss = 0.0f;
  for (int v = tid; v < d_vecs; v += kThreads) {
    float acc[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < S; ++s) {
      const float rf = s_rf[s];
      float sv[kVec];
      unpack_u4(st_v[int64_t(s) * d_vecs + v], sv);
#pragma unroll
      for (int i = 0; i < kVec; ++i) acc[i] += sv[i] * rf;
    }
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float mv = bf16_round_f32(acc[i]);
      ss += mv * mv;
    }
  }
  ss = group_sum<kWave>(ss);
  if (lane == 0) s_sum[wave] = ss;
  barrier();
  float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3] + s_sum[4] + s_sum[5] +
              s_sum[6] + s_sum[7];
  const float inv_rms = rsqrtf(tot * inv_d + eps);

  uint4* dst_v = reinterpret_cast<uint4*>(out) + int64_t(t) * d_vecs;
  for (int v = tid; v < d_vecs; v += kThreads) {
    float acc[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < S; ++s) {
      const float rf = s_rf[s];
      float sv[kVec];
      unpack_u4(st_v[int64_t(s) * d_vecs + v], sv);
#pragma unroll
      for (int i = 0; i < kVec; ++i) acc[i] += sv[i] * rf;
    }
    float wf[kVec];
    load_weight8(norm_w, w_kind, int64_t(v) * kVec, wf);
    float res[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i)
      res[i] = bf16_round_f32(acc[i]) * inv_rms * wf[i];
    dst_v[v] = pack_u4(res);
  }
}

__global__ __launch_bounds__(kWave) void wide_residual_write_small_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ streams,
    const uint16_t* __restrict__ update, const void* __restrict__ write_logit,
    int wl_kind, const void* __restrict__ retention_logit, int ret_kind,
    float max_forget, int S, int d_vecs) {
  const int lane = threadIdx.x;
  const int v = blockIdx.x * kWave + lane;
  const int t = blockIdx.y;

  float wf_lane = 0.0f;
  float rf_lane = 0.0f;
  if (lane < S) {
    wf_lane = bf16_round_f32(
        2.0f * triton_sigmoid(load_scalar_f32(write_logit, wl_kind, lane)));
    rf_lane = bf16_round_f32(
        1.0f -
        max_forget *
            triton_sigmoid(-load_scalar_f32(retention_logit, ret_kind, lane)));
  }

  float wf[kMaxStreams];
  float rf[kMaxStreams];
  for (int s = 0; s < S; ++s) {
    wf[s] = __shfl(wf_lane, s, kWave);
    rf[s] = __shfl(rf_lane, s, kWave);
  }

  if (v >= d_vecs) return;

  const int64_t t_base = int64_t(t) * S * d_vecs;
  const uint4* st_v = reinterpret_cast<const uint4*>(streams) + t_base;
  const uint4* up_v = reinterpret_cast<const uint4*>(update) + int64_t(t) * d_vecs;
  uint4* dst_v = reinterpret_cast<uint4*>(out) + t_base;

  float uv[kVec];
  unpack_u4(up_v[v], uv);
  for (int s = 0; s < S; ++s) {
    const float w = wf[s];
    const float r = rf[s];
    float sv[kVec];
    unpack_u4(st_v[int64_t(s) * d_vecs + v], sv);
    float res[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i)
      res[i] = __builtin_fmaf(uv[i], w, sv[i] * r);
    dst_v[int64_t(s) * d_vecs + v] = pack_u4(res);
  }
}

__global__ __launch_bounds__(kThreads) void wide_residual_write_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ streams,
    const uint16_t* __restrict__ update, const void* __restrict__ write_logit,
    int wl_kind, const void* __restrict__ retention_logit, int ret_kind,
    float max_forget, int S, int d_vecs) {
  __shared__ float s_wf[kMaxStreams];
  __shared__ float s_ret[kMaxStreams];

  const int tid = threadIdx.x;
  const int t = blockIdx.x;
  if (tid < S) {
    s_wf[tid] = bf16_round_f32(
        2.0f * triton_sigmoid(load_scalar_f32(write_logit, wl_kind, tid)));
    s_ret[tid] = bf16_round_f32(
        1.0f -
        max_forget *
            triton_sigmoid(-load_scalar_f32(retention_logit, ret_kind, tid)));
  }
  barrier();

  const int64_t t_base = int64_t(t) * S * d_vecs;
  const uint4* st_v = reinterpret_cast<const uint4*>(streams) + t_base;
  const uint4* up_v = reinterpret_cast<const uint4*>(update) + int64_t(t) * d_vecs;
  uint4* dst_v = reinterpret_cast<uint4*>(out) + t_base;

  for (int v = tid; v < d_vecs; v += kThreads) {
    float uv[kVec];
    unpack_u4(up_v[v], uv);
    for (int s = 0; s < S; ++s) {
      const float wf = s_wf[s];
      const float rf = s_ret[s];
      float sv[kVec];
      unpack_u4(st_v[int64_t(s) * d_vecs + v], sv);
      float res[kVec];
#pragma unroll
      for (int i = 0; i < kVec; ++i)
        res[i] = __builtin_fmaf(uv[i], wf, sv[i] * rf);
      dst_v[int64_t(s) * d_vecs + v] = pack_u4(res);
    }
  }
}

template <bool kHasUpdate2>
__global__ __launch_bounds__(kThreads) void wide_residual_write_read_norm_kernel(
    uint16_t* __restrict__ new_streams, uint16_t* __restrict__ normed,
    const uint16_t* __restrict__ streams, const uint16_t* __restrict__ update,
    const uint16_t* __restrict__ update2,
    const void* __restrict__ write_logit, int wl_kind,
    const void* __restrict__ retention_logit, int ret_kind, float max_forget,
    const void* __restrict__ read_logit, int rl_kind,
    const void* __restrict__ norm_w, int w_kind, int S, int d_vecs,
    float eps) {
  __shared__ float s_sum[kWarps];
  __shared__ float s_wf[kMaxStreams];
  __shared__ float s_ret[kMaxStreams];
  __shared__ float s_rf[kMaxStreams];

  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid >> 5;
  const int t = blockIdx.x;
  if (tid < S) {
    s_wf[tid] = bf16_round_f32(
        2.0f * triton_sigmoid(load_scalar_f32(write_logit, wl_kind, tid)));
    s_ret[tid] = bf16_round_f32(
        1.0f -
        max_forget *
            triton_sigmoid(-load_scalar_f32(retention_logit, ret_kind, tid)));
    s_rf[tid] = bf16_round_f32(
        triton_sigmoid(load_scalar_f32(read_logit, rl_kind, tid)));
  }
  barrier();

  const int64_t t_base = int64_t(t) * S * d_vecs;
  const uint4* st_v = reinterpret_cast<const uint4*>(streams) + t_base;
  const uint4* up_v = reinterpret_cast<const uint4*>(update) + int64_t(t) * d_vecs;
  const uint4* up2_v = kHasUpdate2
                           ? (reinterpret_cast<const uint4*>(update2) +
                              int64_t(t) * d_vecs)
                           : nullptr;
  uint4* nst_v = reinterpret_cast<uint4*>(new_streams) + t_base;
  uint4* norm_v = reinterpret_cast<uint4*>(normed) + int64_t(t) * d_vecs;
  const float inv_d = 1.0f / float(d_vecs * kVec);

  if (d_vecs <= kThreads * kMaxVecsPerThread) {
    float mx[kMaxVecsPerThread][kVec];
    float ss = 0.0f;
#pragma unroll
    for (int r = 0; r < kMaxVecsPerThread; ++r) {
      const int v = tid + r * kThreads;
      if (v < d_vecs) {
        float uv[kVec];
        unpack_u4(up_v[v], uv);
        if constexpr (kHasUpdate2) {
          float uv2[kVec];
          unpack_u4(up2_v[v], uv2);
#pragma unroll
          for (int i = 0; i < kVec; ++i)
            uv[i] = bf16_round_f32(uv[i] + uv2[i]);
        }
        float acc[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < S; ++s) {
          const float wf = s_wf[s];
          const float ret = s_ret[s];
          const float rf = s_rf[s];
          float sv[kVec];
          unpack_u4(st_v[int64_t(s) * d_vecs + v], sv);
          float nv[kVec];
#pragma unroll
          for (int i = 0; i < kVec; ++i) {
            const float written =
                bf16_round_f32(__builtin_fmaf(uv[i], wf, sv[i] * ret));
            nv[i] = written;
            acc[i] += written * rf;
          }
          nst_v[int64_t(s) * d_vecs + v] = pack_u4(nv);
        }
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          const float mv = bf16_round_f32(acc[i]);
          mx[r][i] = mv;
          ss += mv * mv;
        }
      }
    }
    ss = group_sum<kWave>(ss);
    if (lane == 0) s_sum[wave] = ss;
    barrier();
    float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3] + s_sum[4] +
                s_sum[5] + s_sum[6] + s_sum[7];
    const float inv_rms = rsqrtf(tot * inv_d + eps);

#pragma unroll
    for (int r = 0; r < kMaxVecsPerThread; ++r) {
      const int v = tid + r * kThreads;
      if (v < d_vecs) {
        float wf[kVec];
        load_weight8(norm_w, w_kind, int64_t(v) * kVec, wf);
        float res[kVec];
#pragma unroll
        for (int i = 0; i < kVec; ++i) res[i] = mx[r][i] * inv_rms * wf[i];
        norm_v[v] = pack_u4(res);
      }
    }
    return;
  }

  // General fallback for D > 4096.
  float ss = 0.0f;
  for (int v = tid; v < d_vecs; v += kThreads) {
    float uv[kVec];
    unpack_u4(up_v[v], uv);
    if constexpr (kHasUpdate2) {
      float uv2[kVec];
      unpack_u4(up2_v[v], uv2);
#pragma unroll
      for (int i = 0; i < kVec; ++i) uv[i] = bf16_round_f32(uv[i] + uv2[i]);
    }
    float acc[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < S; ++s) {
      const float wf = s_wf[s];
      const float ret = s_ret[s];
      const float rf = s_rf[s];
      float sv[kVec];
      unpack_u4(st_v[int64_t(s) * d_vecs + v], sv);
      float nv[kVec];
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float written =
            bf16_round_f32(__builtin_fmaf(uv[i], wf, sv[i] * ret));
        nv[i] = written;
        acc[i] += written * rf;
      }
      nst_v[int64_t(s) * d_vecs + v] = pack_u4(nv);
    }
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float mv = bf16_round_f32(acc[i]);
      ss += mv * mv;
    }
  }
  ss = group_sum<kWave>(ss);
  if (lane == 0) s_sum[wave] = ss;
  barrier();
  float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3] + s_sum[4] + s_sum[5] +
              s_sum[6] + s_sum[7];
  const float inv_rms = rsqrtf(tot * inv_d + eps);

  for (int v = tid; v < d_vecs; v += kThreads) {
    float acc[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < S; ++s) {
      const float rf = s_rf[s];
      float sv[kVec];
      unpack_u4(nst_v[int64_t(s) * d_vecs + v], sv);
#pragma unroll
      for (int i = 0; i < kVec; ++i) acc[i] += sv[i] * rf;
    }
    float wf[kVec];
    load_weight8(norm_w, w_kind, int64_t(v) * kVec, wf);
    float res[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i)
      res[i] = bf16_round_f32(acc[i]) * inv_rms * wf[i];
    norm_v[v] = pack_u4(res);
  }
}

template <bool kHasUpdate2>
__global__ __launch_bounds__(kThreads) void wide_residual_write_read2_norm_kernel(
    uint16_t* __restrict__ new_streams, uint16_t* __restrict__ normed1,
    uint16_t* __restrict__ normed2, const uint16_t* __restrict__ streams,
    const uint16_t* __restrict__ update, const uint16_t* __restrict__ update2,
    const void* __restrict__ write_logit, int wl_kind,
    const void* __restrict__ retention_logit, int ret_kind, float max_forget,
    const void* __restrict__ read_logit1, int rl1_kind,
    const void* __restrict__ norm_w1, int w1_kind, float eps1,
    const void* __restrict__ read_logit2, int rl2_kind,
    const void* __restrict__ norm_w2, int w2_kind, float eps2, int S,
    int d_vecs) {
  __shared__ float s_sum1[kWarps];
  __shared__ float s_sum2[kWarps];
  __shared__ float s_wf[kMaxStreams];
  __shared__ float s_ret[kMaxStreams];
  __shared__ float s_rf1[kMaxStreams];
  __shared__ float s_rf2[kMaxStreams];

  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid >> 5;
  const int t = blockIdx.x;
  if (tid < S) {
    s_wf[tid] = bf16_round_f32(
        2.0f * triton_sigmoid(load_scalar_f32(write_logit, wl_kind, tid)));
    s_ret[tid] = bf16_round_f32(
        1.0f -
        max_forget *
            triton_sigmoid(-load_scalar_f32(retention_logit, ret_kind, tid)));
    s_rf1[tid] = bf16_round_f32(
        triton_sigmoid(load_scalar_f32(read_logit1, rl1_kind, tid)));
    s_rf2[tid] = bf16_round_f32(
        triton_sigmoid(load_scalar_f32(read_logit2, rl2_kind, tid)));
  }
  barrier();

  const int64_t t_base = int64_t(t) * S * d_vecs;
  const uint4* st_v = reinterpret_cast<const uint4*>(streams) + t_base;
  const uint4* up_v = reinterpret_cast<const uint4*>(update) + int64_t(t) * d_vecs;
  const uint4* up2_v = kHasUpdate2
                           ? (reinterpret_cast<const uint4*>(update2) +
                              int64_t(t) * d_vecs)
                           : nullptr;
  uint4* nst_v = reinterpret_cast<uint4*>(new_streams) + t_base;
  uint4* norm1_v = reinterpret_cast<uint4*>(normed1) + int64_t(t) * d_vecs;
  uint4* norm2_v = reinterpret_cast<uint4*>(normed2) + int64_t(t) * d_vecs;
  const float inv_d = 1.0f / float(d_vecs * kVec);

  if (d_vecs <= kThreads * kMaxVecsPerThread) {
    float mx1[kMaxVecsPerThread][kVec];
    float mx2[kMaxVecsPerThread][kVec];
    float ss1 = 0.0f;
    float ss2 = 0.0f;
#pragma unroll
    for (int r = 0; r < kMaxVecsPerThread; ++r) {
      const int v = tid + r * kThreads;
      if (v < d_vecs) {
        float uv[kVec];
        unpack_u4(up_v[v], uv);
        if constexpr (kHasUpdate2) {
          float uv2[kVec];
          unpack_u4(up2_v[v], uv2);
#pragma unroll
          for (int i = 0; i < kVec; ++i)
            uv[i] = bf16_round_f32(uv[i] + uv2[i]);
        }
        float acc1[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc2[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < S; ++s) {
          const float wf = s_wf[s];
          const float ret = s_ret[s];
          const float rf1 = s_rf1[s];
          const float rf2 = s_rf2[s];
          float sv[kVec];
          unpack_u4(st_v[int64_t(s) * d_vecs + v], sv);
          float nv[kVec];
#pragma unroll
          for (int i = 0; i < kVec; ++i) {
            const float written =
                bf16_round_f32(__builtin_fmaf(uv[i], wf, sv[i] * ret));
            nv[i] = written;
            acc1[i] += written * rf1;
            acc2[i] += written * rf2;
          }
          nst_v[int64_t(s) * d_vecs + v] = pack_u4(nv);
        }
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          const float mv1 = bf16_round_f32(acc1[i]);
          const float mv2 = bf16_round_f32(acc2[i]);
          mx1[r][i] = mv1;
          mx2[r][i] = mv2;
          ss1 += mv1 * mv1;
          ss2 += mv2 * mv2;
        }
      }
    }
    ss1 = group_sum<kWave>(ss1);
    ss2 = group_sum<kWave>(ss2);
    if (lane == 0) {
      s_sum1[wave] = ss1;
      s_sum2[wave] = ss2;
    }
    barrier();
    const float tot1 = s_sum1[0] + s_sum1[1] + s_sum1[2] + s_sum1[3] +
                       s_sum1[4] + s_sum1[5] + s_sum1[6] + s_sum1[7];
    const float tot2 = s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3] +
                       s_sum2[4] + s_sum2[5] + s_sum2[6] + s_sum2[7];
    const float inv_rms1 = rsqrtf(tot1 * inv_d + eps1);
    const float inv_rms2 = rsqrtf(tot2 * inv_d + eps2);

#pragma unroll
    for (int r = 0; r < kMaxVecsPerThread; ++r) {
      const int v = tid + r * kThreads;
      if (v < d_vecs) {
        float wf1[kVec], wf2[kVec];
        load_weight8(norm_w1, w1_kind, int64_t(v) * kVec, wf1);
        load_weight8(norm_w2, w2_kind, int64_t(v) * kVec, wf2);
        float res1[kVec], res2[kVec];
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          res1[i] = mx1[r][i] * inv_rms1 * wf1[i];
          res2[i] = mx2[r][i] * inv_rms2 * wf2[i];
        }
        norm1_v[v] = pack_u4(res1);
        norm2_v[v] = pack_u4(res2);
      }
    }
    return;
  }

  // General fallback for D > 4096.
  float ss1 = 0.0f;
  float ss2 = 0.0f;
  for (int v = tid; v < d_vecs; v += kThreads) {
    float uv[kVec];
    unpack_u4(up_v[v], uv);
    if constexpr (kHasUpdate2) {
      float uv2[kVec];
      unpack_u4(up2_v[v], uv2);
#pragma unroll
      for (int i = 0; i < kVec; ++i) uv[i] = bf16_round_f32(uv[i] + uv2[i]);
    }
    float acc1[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc2[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < S; ++s) {
      const float wf = s_wf[s];
      const float ret = s_ret[s];
      const float rf1 = s_rf1[s];
      const float rf2 = s_rf2[s];
      float sv[kVec];
      unpack_u4(st_v[int64_t(s) * d_vecs + v], sv);
      float nv[kVec];
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float written =
            bf16_round_f32(__builtin_fmaf(uv[i], wf, sv[i] * ret));
        nv[i] = written;
        acc1[i] += written * rf1;
        acc2[i] += written * rf2;
      }
      nst_v[int64_t(s) * d_vecs + v] = pack_u4(nv);
    }
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float mv1 = bf16_round_f32(acc1[i]);
      const float mv2 = bf16_round_f32(acc2[i]);
      ss1 += mv1 * mv1;
      ss2 += mv2 * mv2;
    }
  }
  ss1 = group_sum<kWave>(ss1);
  ss2 = group_sum<kWave>(ss2);
  if (lane == 0) {
    s_sum1[wave] = ss1;
    s_sum2[wave] = ss2;
  }
  barrier();
  const float tot1 = s_sum1[0] + s_sum1[1] + s_sum1[2] + s_sum1[3] +
                     s_sum1[4] + s_sum1[5] + s_sum1[6] + s_sum1[7];
  const float tot2 = s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3] +
                     s_sum2[4] + s_sum2[5] + s_sum2[6] + s_sum2[7];
  const float inv_rms1 = rsqrtf(tot1 * inv_d + eps1);
  const float inv_rms2 = rsqrtf(tot2 * inv_d + eps2);

  for (int v = tid; v < d_vecs; v += kThreads) {
    float acc1[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc2[kVec] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < S; ++s) {
      const float rf1 = s_rf1[s];
      const float rf2 = s_rf2[s];
      float sv[kVec];
      unpack_u4(nst_v[int64_t(s) * d_vecs + v], sv);
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        acc1[i] += sv[i] * rf1;
        acc2[i] += sv[i] * rf2;
      }
    }
    float wf1[kVec], wf2[kVec];
    load_weight8(norm_w1, w1_kind, int64_t(v) * kVec, wf1);
    load_weight8(norm_w2, w2_kind, int64_t(v) * kVec, wf2);
    float res1[kVec], res2[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      res1[i] = bf16_round_f32(acc1[i]) * inv_rms1 * wf1[i];
      res2[i] = bf16_round_f32(acc2[i]) * inv_rms2 * wf2[i];
    }
    norm1_v[v] = pack_u4(res1);
    norm2_v[v] = pack_u4(res2);
  }
}

void check_aligned_bf16(const torch::Tensor& t, int dim, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 &&
                  t.is_contiguous() && t.dim() == dim,
              name, " must be contiguous CUDA bf16 ", dim, "D");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u, name,
              " must be 16-byte aligned");
}

}  // namespace

torch::Tensor wide_residual_read_norm_bf16(const torch::Tensor& streams,
                                           const torch::Tensor& read_logit,
                                           const torch::Tensor& norm_w,
                                           double eps) {
  check_aligned_bf16(streams, 2, "streams");
  TORCH_CHECK(read_logit.is_cuda() && read_logit.is_contiguous() &&
                  read_logit.dim() == 1,
              "read_logit must be contiguous CUDA 1D");
  const int rl_kind = scalar_kind(read_logit, "read_logit");
  const int w_kind = scalar_kind(norm_w, "norm_w");
  TORCH_CHECK(norm_w.is_cuda() && norm_w.is_contiguous() && norm_w.dim() == 1 &&
                  (reinterpret_cast<uintptr_t>(norm_w.data_ptr()) & 15u) == 0u,
              "norm_w must be contiguous 16B-aligned CUDA 1D");
  const int64_t T = streams.size(0);
  const int64_t S = read_logit.size(0);
  const int64_t D = norm_w.size(0);
  TORCH_CHECK(S >= 1 && S <= kMaxStreams, "S must be in 1..8, got ", S);
  TORCH_CHECK(D > 0 && D % kVec == 0, "D must be positive multiple of 8, got ", D);
  TORCH_CHECK(streams.size(1) == S * D, "streams.size(1) != S * D");

  auto out = at::empty({T, D}, streams.options());
  if (T == 0) return out;
  TORCH_CHECK(T <= 2147483647LL, "T too large");
  const c10::cuda::OptionalCUDAGuard guard(device_of(streams));
  wide_residual_read_norm_kernel<<<dim3(unsigned(T)), kThreads, 0,
                                   at::hip::getCurrentHIPStream()>>>(
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      reinterpret_cast<const uint16_t*>(streams.data_ptr()),
      read_logit.data_ptr(), rl_kind, norm_w.data_ptr(), w_kind, int(S),
      int(D / kVec), static_cast<float>(eps));
  return out;
}

torch::Tensor wide_residual_write_bf16(const torch::Tensor& streams,
                                       const torch::Tensor& update,
                                       const torch::Tensor& write_logit,
                                       const torch::Tensor& retention_logit,
                                       double max_forget) {
  check_aligned_bf16(streams, 2, "streams");
  check_aligned_bf16(update, 2, "update");
  TORCH_CHECK(write_logit.is_cuda() && write_logit.is_contiguous() &&
                  write_logit.dim() == 1 && retention_logit.is_cuda() &&
                  retention_logit.is_contiguous() && retention_logit.dim() == 1,
              "write_logit / retention_logit must be contiguous CUDA 1D");
  const int wl_kind = scalar_kind(write_logit, "write_logit");
  const int ret_kind = scalar_kind(retention_logit, "retention_logit");
  const int64_t T = streams.size(0);
  const int64_t S = write_logit.size(0);
  const int64_t D = update.size(1);
  TORCH_CHECK(S >= 1 && S <= kMaxStreams && retention_logit.size(0) == S,
              "S must match and be in 1..8");
  TORCH_CHECK(D > 0 && D % kVec == 0, "D must be positive multiple of 8");
  TORCH_CHECK(update.size(0) == T && streams.size(1) == S * D,
              "streams/update shape mismatch");

  auto out = at::empty({T, S * D}, streams.options());
  if (T == 0) return out;
  const c10::cuda::OptionalCUDAGuard guard(device_of(streams));
  const int d_vecs = int(D / kVec);
  if (T < kSmallWriteThreshold) {
    wide_residual_write_small_kernel<<<
        dim3(unsigned((d_vecs + kWave - 1) / kWave), unsigned(T)), kWave, 0,
        at::hip::getCurrentHIPStream()>>>(
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        reinterpret_cast<const uint16_t*>(update.data_ptr()),
        write_logit.data_ptr(), wl_kind, retention_logit.data_ptr(), ret_kind,
        static_cast<float>(max_forget), int(S), d_vecs);
  } else {
    wide_residual_write_kernel<<<dim3(unsigned(T)), kThreads, 0,
                                 at::hip::getCurrentHIPStream()>>>(
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        reinterpret_cast<const uint16_t*>(update.data_ptr()),
        write_logit.data_ptr(), wl_kind, retention_logit.data_ptr(), ret_kind,
        static_cast<float>(max_forget), int(S), d_vecs);
  }
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> wide_residual_write_read_norm_bf16(
    const torch::Tensor& streams, const torch::Tensor& update,
    const torch::Tensor& write_logit, const torch::Tensor& retention_logit,
    double max_forget, const torch::Tensor& read_logit,
    const torch::Tensor& norm_w, double eps,
    const std::optional<torch::Tensor>& update2) {
  check_aligned_bf16(streams, 2, "streams");
  check_aligned_bf16(update, 2, "update");
  const bool has_u2 = update2.has_value();
  if (has_u2) check_aligned_bf16(*update2, 2, "update2");
  TORCH_CHECK(write_logit.is_cuda() && write_logit.is_contiguous() &&
                  write_logit.dim() == 1 && retention_logit.is_cuda() &&
                  retention_logit.is_contiguous() &&
                  retention_logit.dim() == 1 && read_logit.is_cuda() &&
                  read_logit.is_contiguous() && read_logit.dim() == 1,
              "logit tensors must be contiguous CUDA 1D");
  const int wl_kind = scalar_kind(write_logit, "write_logit");
  const int ret_kind = scalar_kind(retention_logit, "retention_logit");
  const int rl_kind = scalar_kind(read_logit, "read_logit");
  const int w_kind = scalar_kind(norm_w, "norm_w");
  TORCH_CHECK(norm_w.is_cuda() && norm_w.is_contiguous() && norm_w.dim() == 1 &&
                  (reinterpret_cast<uintptr_t>(norm_w.data_ptr()) & 15u) == 0u,
              "norm_w must be contiguous 16B-aligned CUDA 1D");
  const int64_t T = streams.size(0);
  const int64_t S = write_logit.size(0);
  const int64_t D = update.size(1);
  TORCH_CHECK(S >= 1 && S <= kMaxStreams && retention_logit.size(0) == S &&
                  read_logit.size(0) == S,
              "S must match and be in 1..8");
  TORCH_CHECK(D > 0 && D % kVec == 0 && norm_w.size(0) == D,
              "D must match norm_w and be positive multiple of 8");
  TORCH_CHECK(update.size(0) == T && streams.size(1) == S * D,
              "streams/update shape mismatch");
  TORCH_CHECK(!has_u2 || (update2->size(0) == T && update2->size(1) == D),
              "update2 shape mismatch");

  auto new_streams = at::empty({T, S * D}, streams.options());
  auto normed = at::empty({T, D}, streams.options());
  if (T == 0) return {new_streams, normed};
  const c10::cuda::OptionalCUDAGuard guard(device_of(streams));
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  if (has_u2) {
    wide_residual_write_read_norm_kernel<true><<<dim3(unsigned(T)), kThreads, 0, stream>>>(
        reinterpret_cast<uint16_t*>(new_streams.data_ptr()),
        reinterpret_cast<uint16_t*>(normed.data_ptr()),
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        reinterpret_cast<const uint16_t*>(update.data_ptr()),
        reinterpret_cast<const uint16_t*>(update2->data_ptr()),
        write_logit.data_ptr(), wl_kind, retention_logit.data_ptr(), ret_kind,
        static_cast<float>(max_forget), read_logit.data_ptr(), rl_kind,
        norm_w.data_ptr(), w_kind, int(S), int(D / kVec),
        static_cast<float>(eps));
  } else {
    wide_residual_write_read_norm_kernel<false><<<dim3(unsigned(T)), kThreads, 0, stream>>>(
        reinterpret_cast<uint16_t*>(new_streams.data_ptr()),
        reinterpret_cast<uint16_t*>(normed.data_ptr()),
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        reinterpret_cast<const uint16_t*>(update.data_ptr()),
        nullptr,
        write_logit.data_ptr(), wl_kind, retention_logit.data_ptr(), ret_kind,
        static_cast<float>(max_forget), read_logit.data_ptr(), rl_kind,
        norm_w.data_ptr(), w_kind, int(S), int(D / kVec),
        static_cast<float>(eps));
  }
  return {new_streams, normed};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
wide_residual_write_read2_norm_bf16(
    const torch::Tensor& streams, const torch::Tensor& update,
    const std::optional<torch::Tensor>& update2,
    const torch::Tensor& write_logit, const torch::Tensor& retention_logit,
    double max_forget, const torch::Tensor& read_logit1,
    const torch::Tensor& norm_w1, double eps1, const torch::Tensor& read_logit2,
    const torch::Tensor& norm_w2, double eps2) {
  check_aligned_bf16(streams, 2, "streams");
  check_aligned_bf16(update, 2, "update");
  const bool has_u2 = update2.has_value();
  if (has_u2) check_aligned_bf16(*update2, 2, "update2");
  TORCH_CHECK(write_logit.is_cuda() && write_logit.is_contiguous() &&
                  write_logit.dim() == 1 && retention_logit.is_cuda() &&
                  retention_logit.is_contiguous() &&
                  retention_logit.dim() == 1 && read_logit1.is_cuda() &&
                  read_logit1.is_contiguous() && read_logit1.dim() == 1 &&
                  read_logit2.is_cuda() && read_logit2.is_contiguous() &&
                  read_logit2.dim() == 1,
              "logit tensors must be contiguous CUDA 1D");
  const int wl_kind = scalar_kind(write_logit, "write_logit");
  const int ret_kind = scalar_kind(retention_logit, "retention_logit");
  const int rl1_kind = scalar_kind(read_logit1, "read_logit1");
  const int rl2_kind = scalar_kind(read_logit2, "read_logit2");
  const int w1_kind = scalar_kind(norm_w1, "norm_w1");
  const int w2_kind = scalar_kind(norm_w2, "norm_w2");
  TORCH_CHECK(norm_w1.is_cuda() && norm_w1.is_contiguous() &&
                  norm_w1.dim() == 1 &&
                  (reinterpret_cast<uintptr_t>(norm_w1.data_ptr()) & 15u) == 0u,
              "norm_w1 must be contiguous 16B-aligned CUDA 1D");
  TORCH_CHECK(norm_w2.is_cuda() && norm_w2.is_contiguous() &&
                  norm_w2.dim() == 1 &&
                  (reinterpret_cast<uintptr_t>(norm_w2.data_ptr()) & 15u) == 0u,
              "norm_w2 must be contiguous 16B-aligned CUDA 1D");
  const int64_t T = streams.size(0);
  const int64_t S = write_logit.size(0);
  const int64_t D = update.size(1);
  TORCH_CHECK(S >= 1 && S <= kMaxStreams && retention_logit.size(0) == S &&
                  read_logit1.size(0) == S && read_logit2.size(0) == S,
              "S must match and be in 1..8");
  TORCH_CHECK(D > 0 && D % kVec == 0 && norm_w1.size(0) == D &&
                  norm_w2.size(0) == D,
              "D must match norm_w1/norm_w2 and be positive multiple of 8");
  TORCH_CHECK(update.size(0) == T && streams.size(1) == S * D,
              "streams/update shape mismatch");
  TORCH_CHECK(!has_u2 || (update2->size(0) == T && update2->size(1) == D),
              "update2 shape mismatch");

  auto new_streams = at::empty({T, S * D}, streams.options());
  auto normed1 = at::empty({T, D}, streams.options());
  auto normed2 = at::empty({T, D}, streams.options());
  if (T == 0) return {new_streams, normed1, normed2};
  const c10::cuda::OptionalCUDAGuard guard(device_of(streams));
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  if (has_u2) {
    wide_residual_write_read2_norm_kernel<true><<<dim3(unsigned(T)), kThreads, 0, stream>>>(
        reinterpret_cast<uint16_t*>(new_streams.data_ptr()),
        reinterpret_cast<uint16_t*>(normed1.data_ptr()),
        reinterpret_cast<uint16_t*>(normed2.data_ptr()),
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        reinterpret_cast<const uint16_t*>(update.data_ptr()),
        reinterpret_cast<const uint16_t*>(update2->data_ptr()),
        write_logit.data_ptr(), wl_kind, retention_logit.data_ptr(), ret_kind,
        static_cast<float>(max_forget), read_logit1.data_ptr(), rl1_kind,
        norm_w1.data_ptr(), w1_kind, static_cast<float>(eps1),
        read_logit2.data_ptr(), rl2_kind, norm_w2.data_ptr(), w2_kind,
        static_cast<float>(eps2), int(S), int(D / kVec));
  } else {
    wide_residual_write_read2_norm_kernel<false><<<dim3(unsigned(T)), kThreads, 0, stream>>>(
        reinterpret_cast<uint16_t*>(new_streams.data_ptr()),
        reinterpret_cast<uint16_t*>(normed1.data_ptr()),
        reinterpret_cast<uint16_t*>(normed2.data_ptr()),
        reinterpret_cast<const uint16_t*>(streams.data_ptr()),
        reinterpret_cast<const uint16_t*>(update.data_ptr()), nullptr,
        write_logit.data_ptr(), wl_kind, retention_logit.data_ptr(), ret_kind,
        static_cast<float>(max_forget), read_logit1.data_ptr(), rl1_kind,
        norm_w1.data_ptr(), w1_kind, static_cast<float>(eps1),
        read_logit2.data_ptr(), rl2_kind, norm_w2.data_ptr(), w2_kind,
        static_cast<float>(eps2), int(S), int(D / kVec));
  }
  return {new_streams, normed1, normed2};
}

__device__ __forceinline__ float clamped_relu2_scalar(float v, float s,
                                                      float inv_s,
                                                      bool round_clamp) {
  if (v <= 0.0f) return 0.0f;
  const float e = __builtin_amdgcn_exp2f((v * inv_s) * -2.8853900817779268f);
  float c = s * ((1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e));
  if (round_clamp) c = bf16_round_f32(c);
  return c * c;
}

template <bool kRoundClamp>
__global__ __launch_bounds__(kThreads) void clamped_relu2_bf16_vec_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x, int64_t n_vecs,
    int64_t n_total, float s, float inv_s) {
  const int64_t idx = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (idx < n_vecs) {
    const uint4 v = reinterpret_cast<const uint4*>(x)[idx];
    float f[kVec];
    unpack_u4(v, f);
#pragma unroll
    for (int i = 0; i < kVec; ++i)
      f[i] = clamped_relu2_scalar(f[i], s, inv_s, kRoundClamp);
    reinterpret_cast<uint4*>(out)[idx] = pack_u4(f);
  } else {
    const int64_t tail_base = n_vecs * kVec;
    const int64_t tail_idx = idx - n_vecs;
    const int64_t pos = tail_base + tail_idx;
    if (pos < n_total) {
      const float v = bf16_lo(x[pos]);
      const float r = clamped_relu2_scalar(v, s, inv_s, kRoundClamp);
      out[pos] = static_cast<uint16_t>(round_bf16_hi(r) >> 16);
    }
  }
}

template <bool kRoundClamp>
__global__ __launch_bounds__(kThreads) void clamped_relu2_bf16_scalar_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x, int64_t n_total,
    float s, float inv_s) {
  const int64_t pos = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (pos < n_total) {
    const float v = bf16_lo(x[pos]);
    const float r = clamped_relu2_scalar(v, s, inv_s, kRoundClamp);
    out[pos] = static_cast<uint16_t>(round_bf16_hi(r) >> 16);
  }
}

torch::Tensor clamped_relu2_bf16(const torch::Tensor& x, double clamp_scale,
                                 bool round_clamp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 &&
                  x.is_contiguous(),
              "clamped_relu2_bf16: x must be a contiguous CUDA bf16 tensor");
  TORCH_CHECK(clamp_scale > 0.0,
              "clamped_relu2_bf16: clamp_scale must be positive");
  auto out = at::empty_like(x);
  const int64_t n_total = x.numel();
  if (n_total == 0) return out;
  const float s = static_cast<float>(clamp_scale);
  const float inv_s = 1.0f / s;
  const c10::cuda::OptionalCUDAGuard guard(device_of(x));
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  const bool aligned = ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(op) & 15u) == 0u);
  if (aligned) {
    const int64_t n_vecs = n_total / kVec;
    const int64_t tail = n_total - n_vecs * kVec;
    const int64_t work = n_vecs + tail;
    const dim3 grid(unsigned((work + kThreads - 1) / kThreads));
    if (round_clamp) {
      clamped_relu2_bf16_vec_kernel<true>
          <<<grid, kThreads, 0, stream>>>(op, xp, n_vecs, n_total, s, inv_s);
    } else {
      clamped_relu2_bf16_vec_kernel<false>
          <<<grid, kThreads, 0, stream>>>(op, xp, n_vecs, n_total, s, inv_s);
    }
  } else {
    const dim3 grid(unsigned((n_total + kThreads - 1) / kThreads));
    if (round_clamp) {
      clamped_relu2_bf16_scalar_kernel<true>
          <<<grid, kThreads, 0, stream>>>(op, xp, n_total, s, inv_s);
    } else {
      clamped_relu2_bf16_scalar_kernel<false>
          <<<grid, kThreads, 0, stream>>>(op, xp, n_total, s, inv_s);
    }
  }
  return out;
}

}  // namespace strix
