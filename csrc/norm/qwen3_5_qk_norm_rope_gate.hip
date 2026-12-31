// SPDX-License-Identifier: GPL-3.0-only
// Qwen3.5 / 3.6 / 3.8 attention front-end and output-gate kernels:
//   1. fused_qk_rmsnorm_rope_gate_bf16: HIP twin of vLLM's Triton
//      _fused_qk_rmsnorm_rope_gate_kernel (fused split + full-head RMSNorm with
//      norm_beta + bf16 round-trip + partial NeoX RoPE for 1D or 2D interleaved
//      mRoPE + verbatim Q gate copy).
//      One wave32 per head, head-fastest grid (1 wave/block when total heads <=
//      160 so decode spreads across all CUs, 4 waves/block above), vectorized
//      loads/stores and a per-wave LDS buffer for arbitrary even rotary_dim <= D
//      with intra-wave barrier only (zero cross-wave sync).
//   2. fused_sigmoid_gate_mul_bf16: HIP twin of vLLM's Triton
//      _fused_sigmoid_gate_mul_kernel: out = bf16(fp32(x) * sigmoid(fp32(gate)))
//      using triton_expf + IEEE divide, 16-byte vectorized uint4 path with clean
//      tail and unaligned fallback.
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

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

__device__ __forceinline__ uint16_t round_bf16_u16(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}

template <int kVals>
struct VecType;
template <>
struct VecType<8> {
  using type = uint4;
};
template <>
struct VecType<4> {
  using type = uint2;
};
template <>
struct VecType<2> {
  using type = uint32_t;
};

template <int kVals>
__device__ __forceinline__ void load_bf16(const uint16_t* p, float (&v)[kVals]) {
  if constexpr (kVals == 8) {
    unpack8(*reinterpret_cast<const uint4*>(p), v);
  } else if constexpr (kVals == 4) {
    const uint2 w = *reinterpret_cast<const uint2*>(p);
    v[0] = bf16_lo(w.x), v[1] = bf16_hi(w.x);
    v[2] = bf16_lo(w.y), v[3] = bf16_hi(w.y);
  } else {
    static_assert(kVals == 2);
    const uint32_t w = *reinterpret_cast<const uint32_t*>(p);
    v[0] = bf16_lo(w), v[1] = bf16_hi(w);
  }
}

template <int kVals>
__device__ __forceinline__ void load_f32(const float* p, float (&v)[kVals]) {
  if constexpr (kVals == 8) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
  } else if constexpr (kVals == 4) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
  } else {
    static_assert(kVals == 2);
    const float2 a = *reinterpret_cast<const float2*>(p);
    v[0] = a.x, v[1] = a.y;
  }
}

template <int kVals>
__device__ __forceinline__ void store_packed(uint16_t* p, const uint32_t (&packed)[kVals / 2]) {
  if constexpr (kVals == 8) {
    *reinterpret_cast<uint4*>(p) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  } else if constexpr (kVals == 4) {
    *reinterpret_cast<uint2*>(p) = make_uint2(packed[0], packed[1]);
  } else {
    static_assert(kVals == 2);
    *reinterpret_cast<uint32_t*>(p) = packed[0];
  }
}

__device__ __forceinline__ int64_t load_pos(const void* ptr, int64_t off, bool is_i64) {
  if (is_i64) return reinterpret_cast<const int64_t*>(ptr)[off];
  return static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[off]);
}

__device__ __forceinline__ float load_cache_f32(const void* ptr, int64_t off, bool is_fp32) {
  if (is_fp32) return reinterpret_cast<const float*>(ptr)[off];
  return bf16_lo(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(ptr)[off]));
}

// Intra-wave LDS hand-off: all 32 lanes share one CU and one in-order LDS
// pipeline; local fences + wave_barrier prevent compiler reordering with zero
// cross-wave s_barrier overhead.
__device__ __forceinline__ void wave_lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <int kHeadDim, int kWavesPerBlock>
__global__ __launch_bounds__(kWavesPerBlock* kWave) void fused_qk_rmsnorm_rope_gate_kernel(
    uint16_t* __restrict__ q_out, int64_t q_out_stride_t, uint16_t* __restrict__ k_out,
    int64_t k_out_stride_t, uint16_t* __restrict__ gate_out, int64_t gate_out_stride_t,
    const uint16_t* __restrict__ q_gate, int64_t q_gate_stride_t, const uint16_t* __restrict__ k,
    int64_t k_stride_t, const void* __restrict__ q_weight, bool qw_fp32,
    const void* __restrict__ k_weight, bool kw_fp32, const void* __restrict__ cos_sin_cache,
    int64_t cache_stride_p, bool cache_fp32, const void* __restrict__ positions,
    int64_t pos_stride_m, int64_t pos_stride_t, bool pos_i64, int num_q_heads, int total_heads,
    int64_t total_work, int rotary_dim, bool has_mrope, int mrope_sec_h, int mrope_sec_w,
    float eps, float norm_beta) {
  constexpr int kVals = kHeadDim / kWave;
  using RawVec = typename VecType<kVals>::type;

  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int warp = tid / kWave;
  __shared__ float s_rot[kWavesPerBlock][kHeadDim];

  // Head varies fastest across waves/blocks to avoid DRAM channel camping on
  // strided qkv rows. Whole waves exit together; no cross-wave barrier exists.
  const int64_t idx = int64_t(blockIdx.x) * kWavesPerBlock + warp;
  if (idx >= total_work) return;

  const uint32_t token_u = uint32_t(idx) / uint32_t(total_heads);
  const int head = static_cast<int>(uint32_t(idx) - token_u * uint32_t(total_heads));
  const int64_t token = static_cast<int64_t>(token_u);
  const bool is_k = head >= num_q_heads;
  const int local_head = is_k ? (head - num_q_heads) : head;

  const uint16_t* in_base;
  const void* w_ptr;
  bool w_fp32;
  uint16_t* out_base;
  if (is_k) {
    in_base = k + token * k_stride_t + int64_t(local_head) * kHeadDim;
    w_ptr = k_weight;
    w_fp32 = kw_fp32;
    out_base = k_out + token * k_out_stride_t + int64_t(local_head) * kHeadDim;
  } else {
    in_base = q_gate + token * q_gate_stride_t + int64_t(local_head) * (2 * kHeadDim);
    w_ptr = q_weight;
    w_fp32 = qw_fp32;
    out_base = q_out + token * q_out_stride_t + int64_t(local_head) * kHeadDim;
  }

  const int base_col = lane * kVals;

  // Issue x, weight, gate (Q only), and position loads up front to overlap
  // memory latency with the RMSNorm reduction.
  float xv[kVals], wv[kVals];
  load_bf16<kVals>(in_base + base_col, xv);
  if (w_fp32) {
    load_f32<kVals>(reinterpret_cast<const float*>(w_ptr) + base_col, wv);
  } else {
    load_bf16<kVals>(reinterpret_cast<const uint16_t*>(w_ptr) + base_col, wv);
  }
  RawVec gate_raw{};
  if (!is_k) {
    gate_raw = *reinterpret_cast<const RawVec*>(in_base + kHeadDim + base_col);
  }

  const int64_t pos_t = load_pos(positions, token * pos_stride_t, pos_i64);
  int64_t pos_h = 0, pos_w = 0;
  if (has_mrope) {
    pos_h = load_pos(positions, pos_stride_m + token * pos_stride_t, pos_i64);
    pos_w = load_pos(positions, 2 * pos_stride_m + token * pos_stride_t, pos_i64);
  }

  // --- Full-head RMSNorm in fp32 ---
  float acc[kVals / 2];
#pragma unroll
  for (int i = 0; i < kVals / 2; ++i)
    acc[i] = __builtin_fmaf(xv[2 * i], xv[2 * i], __fmul_rn(xv[2 * i + 1], xv[2 * i + 1]));
  if constexpr (kVals > 2) {
#pragma unroll
    for (int len = kVals / 2; len > 1; len /= 2)
#pragma unroll
      for (int i = 0; i < len / 2; ++i) acc[i] = __fadd_rn(acc[2 * i], acc[2 * i + 1]);
  }
  float ss = acc[0];
#pragma unroll
  for (int m = 8; m >= 1; m /= 2) ss = __fadd_rn(ss, xor_shuffle_f32(ss, m));
  ss = __fadd_rn(ss, xor_shuffle_f32(ss, 16));

  const float var = __fdiv_rn(ss, static_cast<float>(kHeadDim));
  const float inv_rms = __fdiv_rn(1.0f, __builtin_amdgcn_sqrtf(__fadd_rn(var, eps)));

  // Round-trip through bf16 before RoPE to match unfused/Triton behavior.
  float xn[kVals];
  uint32_t xn_packed[kVals / 2];
#pragma unroll
  for (int i = 0; i < kVals / 2; ++i) {
    const float v0 = __fmul_rn(__fmul_rn(xv[2 * i], inv_rms), __fadd_rn(wv[2 * i], norm_beta));
    const float v1 =
        __fmul_rn(__fmul_rn(xv[2 * i + 1], inv_rms), __fadd_rn(wv[2 * i + 1], norm_beta));
    const uint32_t p = pack_bf16x2(v0, v1);
    xn_packed[i] = p;
    xn[2 * i] = bf16_lo(p);
    xn[2 * i + 1] = bf16_hi(p);
  }

  // --- Stage rotary elements into per-wave LDS, store pass-through tail ---
  float* my_rot = s_rot[warp];

  if (base_col >= rotary_dim) {
    store_packed<kVals>(out_base + base_col, xn_packed);
  } else if (base_col + kVals <= rotary_dim) {
#pragma unroll
    for (int i = 0; i < kVals; ++i) my_rot[base_col + i] = xn[i];
  } else {
    // Boundary lane when rotary_dim is not a multiple of kVals.
#pragma unroll
    for (int i = 0; i < kVals; ++i) {
      const int c = base_col + i;
      if (c < rotary_dim) {
        my_rot[c] = xn[i];
      } else {
        const uint32_t pair = xn_packed[i >> 1];
        out_base[c] = static_cast<uint16_t>((i & 1) ? (pair >> 16) : (pair & 0xffffu));
      }
    }
  }

  // --- Gate copy (Q heads only, verbatim) ---
  if (!is_k) {
    uint16_t* gate_out_base =
        gate_out + token * gate_out_stride_t + int64_t(local_head) * kHeadDim;
    *reinterpret_cast<RawVec*>(gate_out_base + base_col) = gate_raw;
  }

  wave_lds_barrier();

  // --- Partial NeoX RoPE on [0, rotary_dim) ---
  const int half_rotary = rotary_dim >> 1;
  for (int j = lane; j < half_rotary; j += kWave) {
    int64_t pos = pos_t;
    if (has_mrope) {
      const int r = j % 3;
      if (r == 1 && j < 3 * mrope_sec_h) {
        pos = pos_h;
      } else if (r == 2 && j < 3 * mrope_sec_w) {
        pos = pos_w;
      }
    }
    const int64_t cache_off = pos * cache_stride_p + j;
    const float c = load_cache_f32(cos_sin_cache, cache_off, cache_fp32);
    const float s = load_cache_f32(cos_sin_cache, cache_off + half_rotary, cache_fp32);
    const float x1 = my_rot[j];
    const float x2 = my_rot[half_rotary + j];
    const float o1 = __builtin_fmaf(x1, c, -__fmul_rn(x2, s));
    const float o2 = __builtin_fmaf(x2, c, __fmul_rn(x1, s));
    out_base[j] = round_bf16_u16(o1);
    out_base[half_rotary + j] = round_bf16_u16(o2);
  }
}

template <int kHeadDim>
void launch_qk_norm(int64_t total_work, uint16_t* q_out, int64_t q_out_stride_t, uint16_t* k_out,
                    int64_t k_out_stride_t, uint16_t* gate_out, int64_t gate_out_stride_t,
                    const uint16_t* q_gate, int64_t q_gate_stride_t, const uint16_t* k,
                    int64_t k_stride_t, const void* q_weight, bool qw_fp32, const void* k_weight,
                    bool kw_fp32, const void* cos_sin_cache, int64_t cache_stride_p,
                    bool cache_fp32, const void* positions, int64_t pos_stride_m,
                    int64_t pos_stride_t, bool pos_i64, int num_q_heads, int total_heads,
                    int rotary_dim, bool has_mrope, int mrope_sec_h, int mrope_sec_w, float eps,
                    float norm_beta, hipStream_t stream) {
  if (total_work <= 160) {
    constexpr int kW = 1;
    const dim3 grid(static_cast<uint32_t>((total_work + kW - 1) / kW));
    fused_qk_rmsnorm_rope_gate_kernel<kHeadDim, kW><<<grid, kW * kWave, 0, stream>>>(
        q_out, q_out_stride_t, k_out, k_out_stride_t, gate_out, gate_out_stride_t, q_gate,
        q_gate_stride_t, k, k_stride_t, q_weight, qw_fp32, k_weight, kw_fp32, cos_sin_cache,
        cache_stride_p, cache_fp32, positions, pos_stride_m, pos_stride_t, pos_i64, num_q_heads,
        total_heads, total_work, rotary_dim, has_mrope, mrope_sec_h, mrope_sec_w, eps, norm_beta);
  } else {
    constexpr int kW = 4;
    const dim3 grid(static_cast<uint32_t>((total_work + kW - 1) / kW));
    fused_qk_rmsnorm_rope_gate_kernel<kHeadDim, kW><<<grid, kW * kWave, 0, stream>>>(
        q_out, q_out_stride_t, k_out, k_out_stride_t, gate_out, gate_out_stride_t, q_gate,
        q_gate_stride_t, k, k_stride_t, q_weight, qw_fp32, k_weight, kw_fp32, cos_sin_cache,
        cache_stride_p, cache_fp32, positions, pos_stride_m, pos_stride_t, pos_i64, num_q_heads,
        total_heads, total_work, rotary_dim, has_mrope, mrope_sec_h, mrope_sec_w, eps, norm_beta);
  }
}

void check_bf16_rows(const torch::Tensor& t, int64_t rows, int64_t cols, c10::Device dev,
                     const char* what) {
  TORCH_CHECK(t.is_cuda() && t.device() == dev && t.scalar_type() == at::kBFloat16 &&
                  t.dim() == 2 && t.size(0) == rows && t.size(1) == cols && t.stride(1) == 1 &&
                  (rows <= 1 || t.stride(0) % 8 == 0) &&
                  reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              "fused_qk_rmsnorm_rope_gate_bf16: ", what,
              " must be bf16 [rows, cols] on same device, unit col stride, 16-byte aligned rows");
}

void check_weight(const torch::Tensor& w, int64_t head_dim, c10::Device dev, const char* what) {
  TORCH_CHECK(w.is_cuda() && w.device() == dev &&
                  (w.scalar_type() == at::kBFloat16 || w.scalar_type() == at::kFloat) &&
                  w.dim() == 1 && w.size(0) == head_dim && w.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "fused_qk_rmsnorm_rope_gate_bf16: ", what,
              " must be contiguous bf16/fp32 [head_dim] on same device, 16-byte aligned");
}

// ---- fused_sigmoid_gate_mul_bf16 -------------------------------------------

template <int kThreads>
__global__ __launch_bounds__(kThreads) void fused_sigmoid_gate_mul_vec_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x, const uint16_t* __restrict__ gate,
    int64_t vec_n, int64_t numel) {
  const int64_t tid = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * kThreads;
  for (int64_t idx = tid; idx < vec_n; idx += stride) {
    float xv[8], gv[8], ov[8];
    unpack8(reinterpret_cast<const uint4*>(x)[idx], xv);
    unpack8(reinterpret_cast<const uint4*>(gate)[idx], gv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float sig = triton_sigmoid(gv[i]);
      ov[i] = __fmul_rn(xv[i], sig);
    }
    reinterpret_cast<uint4*>(out)[idx] = pack8(ov);
  }
  const int64_t tail_base = vec_n * 8;
  if (tail_base + tid < numel) {
    const int64_t i = tail_base + tid;
    const float xv = bf16_lo(static_cast<uint32_t>(x[i]));
    const float gv = bf16_lo(static_cast<uint32_t>(gate[i]));
    const float sig = triton_sigmoid(gv);
    out[i] = round_bf16_u16(__fmul_rn(xv, sig));
  }
}

template <int kThreads>
__global__ __launch_bounds__(kThreads) void fused_sigmoid_gate_mul_scalar_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x, const uint16_t* __restrict__ gate,
    int64_t numel) {
  const int64_t tid = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * kThreads;
  for (int64_t i = tid; i < numel; i += stride) {
    const float xv = bf16_lo(static_cast<uint32_t>(x[i]));
    const float gv = bf16_lo(static_cast<uint32_t>(gate[i]));
    const float sig = triton_sigmoid(gv);
    out[i] = round_bf16_u16(__fmul_rn(xv, sig));
  }
}

constexpr float kInvSqrt128 = 0.08838834764831845f;

// Fused sigmoid-gate multiply + 128-point Walsh-Hadamard transform in registers
// (1 wave32 per 128-element chunk, 4 bf16 per lane, zero LDS).
__global__ __launch_bounds__(8 * kWave) void fused_sigmoid_gate_mul_h128_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ gate, int64_t chunks) {
  const int tid = threadIdx.x;
  const int lane = tid % kWave;
  const int wave = tid / kWave;
  const int64_t cid = int64_t(blockIdx.x) * 8 + wave;
  if (cid >= chunks) return;

  const int64_t off = cid * kWave + lane;
  const uint2 xw = reinterpret_cast<const uint2*>(x)[off];
  const uint2 gw = reinterpret_cast<const uint2*>(gate)[off];
  float v0 = __fmul_rn(bf16_lo(xw.x), triton_sigmoid(bf16_lo(gw.x)));
  float v1 = __fmul_rn(bf16_hi(xw.x), triton_sigmoid(bf16_hi(gw.x)));
  float v2 = __fmul_rn(bf16_lo(xw.y), triton_sigmoid(bf16_lo(gw.y)));
  float v3 = __fmul_rn(bf16_hi(xw.y), triton_sigmoid(bf16_hi(gw.y)));

  {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2;
    v2 = a0 - a2;
    v1 = a1 + a3;
    v3 = a1 - a3;
  }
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
  reinterpret_cast<uint2*>(out)[off] =
      make_uint2(pack_bf16x2(v0, v1), pack_bf16x2(v2, v3));
}

}  // namespace

void fused_qk_rmsnorm_rope_gate_bf16(torch::Tensor& q_out, torch::Tensor& k_out,
                                     torch::Tensor& gate_out, const torch::Tensor& q_gate,
                                     const torch::Tensor& k, const torch::Tensor& q_weight,
                                     const torch::Tensor& k_weight,
                                     const torch::Tensor& cos_sin_cache,
                                     const torch::Tensor& positions, double eps,
                                     int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim,
                                     int64_t rotary_dim, int64_t mrope_sec_t, int64_t mrope_sec_h,
                                     int64_t mrope_sec_w, double norm_beta) {
  TORCH_CHECK(q_gate.is_cuda() && q_gate.dim() == 2,
              "fused_qk_rmsnorm_rope_gate_bf16: q_gate must be a 2D CUDA tensor");
  const auto dev = q_gate.device();
  const int64_t rows = q_gate.size(0);
  TORCH_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256,
              "fused_qk_rmsnorm_rope_gate_bf16: head_dim must be 64, 128, or 256");
  TORCH_CHECK(rotary_dim > 0 && rotary_dim <= head_dim && (rotary_dim % 2 == 0),
              "fused_qk_rmsnorm_rope_gate_bf16: rotary_dim must be positive even <= head_dim");
  TORCH_CHECK(num_q_heads > 0 && num_kv_heads > 0,
              "fused_qk_rmsnorm_rope_gate_bf16: num_q_heads and num_kv_heads must be positive");
  const int64_t total_heads = num_q_heads + num_kv_heads;
  TORCH_CHECK(total_heads < (int64_t(1) << 31),
              "fused_qk_rmsnorm_rope_gate_bf16: total_heads must fit in int32");

  check_bf16_rows(q_gate, rows, num_q_heads * 2 * head_dim, dev, "q_gate");
  check_bf16_rows(k, rows, num_kv_heads * head_dim, dev, "k");
  check_bf16_rows(q_out, rows, num_q_heads * head_dim, dev, "q_out");
  check_bf16_rows(k_out, rows, num_kv_heads * head_dim, dev, "k_out");
  check_bf16_rows(gate_out, rows, num_q_heads * head_dim, dev, "gate_out");
  check_weight(q_weight, head_dim, dev, "q_weight");
  check_weight(k_weight, head_dim, dev, "k_weight");

  TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.device() == dev &&
                  (cos_sin_cache.scalar_type() == at::kBFloat16 ||
                   cos_sin_cache.scalar_type() == at::kFloat) &&
                  cos_sin_cache.dim() == 2 && cos_sin_cache.size(1) == rotary_dim &&
                  cos_sin_cache.stride(1) == 1,
              "fused_qk_rmsnorm_rope_gate_bf16: cos_sin_cache must be bf16/fp32 [max_pos, "
              "rotary_dim] on same device, unit last stride");

  TORCH_CHECK(positions.is_cuda() && positions.device() == dev &&
                  (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong),
              "fused_qk_rmsnorm_rope_gate_bf16: positions must be int32/int64 on same device");

  const bool has_mrope = mrope_sec_t >= 0;
  int64_t pos_stride_m = 0;
  int64_t pos_stride_t = 0;
  if (has_mrope) {
    TORCH_CHECK(positions.dim() == 2 && positions.size(0) == 3 && positions.size(1) == rows,
                "fused_qk_rmsnorm_rope_gate_bf16: mRoPE positions must have shape [3, T]");
    TORCH_CHECK(mrope_sec_h >= 0 && mrope_sec_w >= 0 &&
                    (mrope_sec_t + mrope_sec_h + mrope_sec_w == rotary_dim / 2),
                "fused_qk_rmsnorm_rope_gate_bf16: mrope_sec_{t,h,w} must be >= 0 and sum to "
                "rotary_dim / 2");
    pos_stride_m = positions.stride(0);
    pos_stride_t = positions.stride(1);
  } else {
    TORCH_CHECK(positions.dim() == 1 && positions.size(0) == rows,
                "fused_qk_rmsnorm_rope_gate_bf16: 1D positions must have shape [T]");
    pos_stride_t = positions.stride(0);
  }

  if (rows == 0) return;

  const int64_t total_work = rows * total_heads;
  TORCH_CHECK(total_work < (int64_t(1) << 31),
              "fused_qk_rmsnorm_rope_gate_bf16: rows * (num_q_heads + num_kv_heads) must fit in "
              "int32");

  const c10::DeviceGuard device_guard(dev);
  const hipStream_t stream = at::hip::getCurrentHIPStream();

  auto* qo_p = reinterpret_cast<uint16_t*>(q_out.data_ptr());
  auto* ko_p = reinterpret_cast<uint16_t*>(k_out.data_ptr());
  auto* go_p = reinterpret_cast<uint16_t*>(gate_out.data_ptr());
  const auto* qg_p = reinterpret_cast<const uint16_t*>(q_gate.data_ptr());
  const auto* k_p = reinterpret_cast<const uint16_t*>(k.data_ptr());
  const bool qw_fp32 = q_weight.scalar_type() == at::kFloat;
  const bool kw_fp32 = k_weight.scalar_type() == at::kFloat;
  const bool cache_fp32 = cos_sin_cache.scalar_type() == at::kFloat;
  const bool pos_i64 = positions.scalar_type() == at::kLong;

  const auto run = [&](auto dim_tag) {
    constexpr int kD = decltype(dim_tag)::value;
    launch_qk_norm<kD>(
        total_work, qo_p, q_out.stride(0), ko_p, k_out.stride(0), go_p, gate_out.stride(0), qg_p,
        q_gate.stride(0), k_p, k.stride(0), q_weight.data_ptr(), qw_fp32, k_weight.data_ptr(),
        kw_fp32, cos_sin_cache.data_ptr(), cos_sin_cache.stride(0), cache_fp32,
        positions.data_ptr(), pos_stride_m, pos_stride_t, pos_i64, static_cast<int>(num_q_heads),
        static_cast<int>(total_heads), static_cast<int>(rotary_dim), has_mrope,
        static_cast<int>(mrope_sec_h), static_cast<int>(mrope_sec_w), static_cast<float>(eps),
        static_cast<float>(norm_beta), stream);
  };

  if (head_dim == 256) {
    run(std::integral_constant<int, 256>{});
  } else if (head_dim == 128) {
    run(std::integral_constant<int, 128>{});
  } else {
    run(std::integral_constant<int, 64>{});
  }
}

void fused_sigmoid_gate_mul_bf16(torch::Tensor& out, const torch::Tensor& x,
                                 const torch::Tensor& gate, bool hadamard128) {
  TORCH_CHECK(x.is_cuda() && gate.is_cuda() && out.is_cuda() && x.device() == gate.device() &&
                  x.device() == out.device(),
              "fused_sigmoid_gate_mul_bf16: out, x, gate must be CUDA tensors on the same device");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gate.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16,
              "fused_sigmoid_gate_mul_bf16: out, x, gate must be bf16");
  TORCH_CHECK(x.sizes() == gate.sizes() && x.sizes() == out.sizes(),
              "fused_sigmoid_gate_mul_bf16: out, x, gate shapes must match");
  TORCH_CHECK(x.is_contiguous() && gate.is_contiguous() && out.is_contiguous(),
              "fused_sigmoid_gate_mul_bf16: out, x, gate must be contiguous");

  const int64_t numel = x.numel();
  if (numel == 0) return;

  const c10::DeviceGuard device_guard(x.device());
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  const auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* gp = reinterpret_cast<const uint16_t*>(gate.data_ptr());

  if (hadamard128) {
    TORCH_CHECK(x.dim() >= 1 && x.size(-1) % 128 == 0,
                "fused_sigmoid_gate_mul_bf16: hadamard128 requires last dim % 128 == 0");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(op) % 8 == 0) &&
                    (reinterpret_cast<uintptr_t>(xp) % 8 == 0) &&
                    (reinterpret_cast<uintptr_t>(gp) % 8 == 0),
                "fused_sigmoid_gate_mul_bf16: hadamard128 requires 8-byte alignment");
    const int64_t chunks = numel / 128;
    const int64_t blocks = (chunks + 7) / 8;
    TORCH_CHECK(blocks < (int64_t(1) << 31),
                "fused_sigmoid_gate_mul_bf16: grid exceeds 2^31 - 1 blocks");
    fused_sigmoid_gate_mul_h128_kernel<<<static_cast<uint32_t>(blocks), 8 * kWave, 0, stream>>>(
        op, xp, gp, chunks);
    return;
  }

  const bool aligned16 = (reinterpret_cast<uintptr_t>(op) % 16 == 0) &&
                         (reinterpret_cast<uintptr_t>(xp) % 16 == 0) &&
                         (reinterpret_cast<uintptr_t>(gp) % 16 == 0);
  constexpr int64_t kMaxGrid = 65535LL * 16;

  if (aligned16) {
    const int64_t vec_n = numel / 8;
    if (vec_n <= 1024) {
      constexpr int kT = 32;
      const int64_t blocks = std::max<int64_t>(1, (vec_n + kT - 1) / kT);
      fused_sigmoid_gate_mul_vec_kernel<kT>
          <<<static_cast<uint32_t>(blocks), kT, 0, stream>>>(op, xp, gp, vec_n, numel);
    } else if (vec_n <= 16384) {
      constexpr int kT = 128;
      const int64_t blocks = (vec_n + kT - 1) / kT;
      fused_sigmoid_gate_mul_vec_kernel<kT>
          <<<static_cast<uint32_t>(blocks), kT, 0, stream>>>(op, xp, gp, vec_n, numel);
    } else {
      constexpr int kT = 256;
      const int64_t blocks = std::min<int64_t>(kMaxGrid, (vec_n + kT - 1) / kT);
      fused_sigmoid_gate_mul_vec_kernel<kT>
          <<<static_cast<uint32_t>(blocks), kT, 0, stream>>>(op, xp, gp, vec_n, numel);
    }
  } else {
    constexpr int kT = 256;
    const int64_t blocks = std::min<int64_t>(kMaxGrid, (numel + kT - 1) / kT);
    fused_sigmoid_gate_mul_scalar_kernel<kT>
        <<<static_cast<uint32_t>(blocks), kT, 0, stream>>>(op, xp, gp, numel);
  }
}

}  // namespace strix
