// SPDX-License-Identifier: GPL-3.0-only
// Wave32 HIP kernel for 1-token GDN decode on packed mixed_qkv (gfx1151).
// Drop-in replacement for vLLM's Triton
// fused_recurrent_gated_delta_rule_packed_decode for K=V=128 bf16 inputs with
// fp32, bf16 or fp16 recurrent state [slots, HV, 128, 128].
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kDimK = 128, kDimV = 128;
constexpr int kBlocksV = 4;
constexpr int kRowsPerBlock = kDimV / kBlocksV;      // 32
constexpr int kThreads = 128;                        // 4 wave32 per block
constexpr int kWarps = kThreads / kWave;             // 4
constexpr int kRowsPerWarp = kRowsPerBlock / kWarps;  // 8
constexpr int kDtF32 = 0, kDtBf16 = 1, kDtF16 = 2;

typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float bf(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }

__device__ __forceinline__ uint16_t to_bf(float x) {
  return static_cast<uint16_t>(pack_bf16x2(x, 0.f) & 0xffffu);
}

__device__ __forceinline__ float softplus_triton(float x) {
  return x > 20.f ? x : log1pf(triton_expf(x));
}

template <typename StateT>
__device__ __forceinline__ float4 load_state4_any(const StateT* s) {
  return load_state4<StateT>(s);
}

template <>
__device__ __forceinline__ float4 load_state4_any<_Float16>(const _Float16* s) {
  const uint2 w = *reinterpret_cast<const uint2*>(s);
  const f16x2 h0 = __builtin_bit_cast(f16x2, w.x);
  const f16x2 h1 = __builtin_bit_cast(f16x2, w.y);
  return make_float4(static_cast<float>(h0[0]), static_cast<float>(h0[1]),
                     static_cast<float>(h1[0]), static_cast<float>(h1[1]));
}

template <typename StateT>
__device__ __forceinline__ void store_state4_any(StateT* s, float4 v) {
  store_state4<StateT>(s, v);
}

template <>
__device__ __forceinline__ void store_state4_any<_Float16>(_Float16* s, float4 v) {
  const f16x2 h0 = {static_cast<_Float16>(v.x), static_cast<_Float16>(v.y)};
  const f16x2 h1 = {static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
  *reinterpret_cast<uint2*>(s) =
      make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
}

// One block handles (batch, value_head, 32 V-rows). Each wave issues all 8 of
// its contiguous V-row loads upfront so LPDDR5x latency overlaps with the
// parallel 4-wave prologue (q norm, k norm, v slice, decay/beta) and barrier.
template <typename StateT, bool UseL2Norm, typename IdxT>
__global__ __launch_bounds__(kThreads, 4) void gdn_decode_kernel(
    const uint16_t* __restrict__ mixed_qkv, const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b, const float* __restrict__ a_log,
    const void* __restrict__ dt_bias, StateT* __restrict__ state,
    uint16_t* __restrict__ out, const IdxT* __restrict__ state_indices,
    int64_t stride_mixed, int64_t stride_a, int64_t stride_b,
    int64_t stride_state_slot, int64_t stride_indices, int H, int HV, int vpk,
    int dt_type, float scale) {
  const int batch = blockIdx.x, vh = blockIdx.y, vb = blockIdx.z;
  const int tid = threadIdx.x, warp = tid / kWave, lane = tid % kWave;

  const int64_t state_idx =
      static_cast<int64_t>(state_indices[int64_t(batch) * stride_indices]);
  const int v_block_base = vb * kRowsPerBlock;
  if (state_idx <= 0) {
    if (tid < kRowsPerBlock) {
      out[(int64_t(batch) * HV + vh) * kDimV + v_block_base + tid] = 0;
    }
    return;
  }

  const int warp_v_base = v_block_base + warp * kRowsPerWarp;
  StateT* const warp_state =
      state + state_idx * stride_state_slot +
      (int64_t(vh) * kDimV + warp_v_base) * kDimK + lane * 4;
  float4 h[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    h[r] = load_state4_any(warp_state + int64_t(r) * kDimK);
  }

  __shared__ __attribute__((aligned(16))) float s_q[kDimK];
  __shared__ __attribute__((aligned(16))) float s_k[kDimK];
  __shared__ float s_v[kRowsPerBlock];
  __shared__ float s_decay;
  __shared__ float s_beta;

  const int kh = vh / vpk;
  const int64_t mixed_base = int64_t(batch) * stride_mixed;

  if (warp == 0) {
    float qv[4], qsq = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qv[i] = bf(mixed_qkv[mixed_base + int64_t(kh) * kDimK + lane + i * 32]);
      qsq += qv[i] * qv[i];
    }
    float q_scale = scale;
    if constexpr (UseL2Norm) q_scale *= rsqrtf(group_sum<32>(qsq) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) s_q[lane + i * 32] = qv[i] * q_scale;
  } else if (warp == 1) {
    float kv[4], ksq = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      kv[i] = bf(mixed_qkv[mixed_base + int64_t(H + kh) * kDimK + lane + i * 32]);
      ksq += kv[i] * kv[i];
    }
    float k_scale = 1.f;
    if constexpr (UseL2Norm) k_scale = rsqrtf(group_sum<32>(ksq) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) s_k[lane + i * 32] = kv[i] * k_scale;
  } else if (warp == 2) {
    s_v[lane] = bf(mixed_qkv[mixed_base + int64_t(2 * H) * kDimK +
                             int64_t(vh) * kDimV + v_block_base + lane]);
  } else if (lane == 0) {
    const float av = bf(a[int64_t(batch) * stride_a + vh]);
    const float bv = bf(b[int64_t(batch) * stride_b + vh]);
    const float dtb =
        dt_type == kDtBf16   ? bf(static_cast<const uint16_t*>(dt_bias)[vh])
        : dt_type == kDtF16 ? static_cast<float>(static_cast<const _Float16*>(dt_bias)[vh])
                            : static_cast<const float*>(dt_bias)[vh];
    const float g = -triton_expf(a_log[vh]) * softplus_triton(av + dtb);
    s_decay = triton_expf(g);
    s_beta = triton_sigmoid(bv);
  }
  barrier();

  const float4 qv = *reinterpret_cast<const float4*>(s_q + lane * 4);
  const float4 kv = *reinterpret_cast<const float4*>(s_k + lane * 4);
  const float decay = s_decay, beta = s_beta;
  uint16_t* const warp_out = out + (int64_t(batch) * HV + vh) * kDimV + warp_v_base;

#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const float4 hr = h[r];
    const float4 h_dec =
        make_float4(hr.x * decay, hr.y * decay, hr.z * decay, hr.w * decay);
    const float dot_hk = group_sum<32>(
        h_dec.x * kv.x + h_dec.y * kv.y + h_dec.z * kv.z + h_dec.w * kv.w);
    const float delta = (s_v[warp * kRowsPerWarp + r] - dot_hk) * beta;
    const float4 h_new =
        make_float4(__builtin_fmaf(delta, kv.x, h_dec.x),
                    __builtin_fmaf(delta, kv.y, h_dec.y),
                    __builtin_fmaf(delta, kv.z, h_dec.z),
                    __builtin_fmaf(delta, kv.w, h_dec.w));
    const float dot_hq = group_sum<32>(
        h_new.x * qv.x + h_new.y * qv.y + h_new.z * qv.z + h_new.w * qv.w);
    store_state4_any(warp_state + int64_t(r) * kDimK, h_new);
    if (lane == 0) warp_out[r] = to_bf(dot_hq);
  }
}

template <typename StateT, bool UseL2Norm, typename IdxT>
void launch_gdn_decode(
    const uint16_t* mixed_qkv, const uint16_t* a, const uint16_t* b,
    const float* a_log, const void* dt_bias, StateT* state, uint16_t* out,
    const IdxT* state_indices, int B, int H, int HV, int vpk, int dt_type,
    float scale, int64_t stride_mixed, int64_t stride_a, int64_t stride_b,
    int64_t stride_state_slot, int64_t stride_indices, hipStream_t stream) {
  const dim3 grid(B, HV, kBlocksV);
  gdn_decode_kernel<StateT, UseL2Norm, IdxT><<<grid, kThreads, 0, stream>>>(
      mixed_qkv, a, b, a_log, dt_bias, state, out, state_indices,
      stride_mixed, stride_a, stride_b, stride_state_slot, stride_indices,
      H, HV, vpk, dt_type, scale);
}

}  // namespace

void gdn_decode_bf16(
    const torch::Tensor& mixed_qkv, const torch::Tensor& a,
    const torch::Tensor& b, const torch::Tensor& a_log,
    const torch::Tensor& dt_bias, torch::Tensor& state, torch::Tensor& out,
    const torch::Tensor& state_indices, double scale, bool use_qk_l2norm) {
  using at::ScalarType;
  TORCH_CHECK(mixed_qkv.is_cuda(), "gdn_decode_bf16 requires CUDA/HIP tensors");
  TORCH_CHECK(mixed_qkv.scalar_type() == ScalarType::BFloat16 &&
                  mixed_qkv.dim() == 2 && mixed_qkv.stride(1) == 1,
              "mixed_qkv must be bf16 [B, 2*H*128 + HV*128] with stride(1)==1");
  TORCH_CHECK(a.scalar_type() == ScalarType::BFloat16 &&
                  b.scalar_type() == ScalarType::BFloat16 && a.dim() == 2 &&
                  b.dim() == 2 && a.stride(1) == 1 && b.stride(1) == 1,
              "a and b must be bf16 [B, HV] with stride(1)==1");
  TORCH_CHECK(a_log.scalar_type() == ScalarType::Float && a_log.dim() == 1 &&
                  a_log.is_contiguous(),
              "A_log must be fp32 contiguous 1D");
  const auto dtt = dt_bias.scalar_type();
  TORCH_CHECK(dt_bias.dim() == 1 && dt_bias.is_contiguous() &&
                  (dtt == ScalarType::Float || dtt == ScalarType::BFloat16 ||
                   dtt == ScalarType::Half),
              "dt_bias must be fp32, bf16 or fp16 contiguous 1D");
  const auto stt = state.scalar_type();
  TORCH_CHECK((stt == ScalarType::Float || stt == ScalarType::BFloat16 ||
               stt == ScalarType::Half) &&
                  state.dim() == 4 && state.size(2) == kDimV &&
                  state.size(3) == kDimK &&
                  state.stride(1) == kDimV * kDimK &&
                  state.stride(2) == kDimK && state.stride(3) == 1,
              "state must be fp32/bf16/fp16 [slots, HV, 128, 128] with contiguous slots");
  const uintptr_t align_bytes = stt == ScalarType::Float ? 16 : 8;
  TORCH_CHECK(reinterpret_cast<uintptr_t>(state.data_ptr()) % align_bytes == 0 &&
                  state.stride(0) % 4 == 0,
              "state slots must keep vector alignment");
  TORCH_CHECK(out.scalar_type() == ScalarType::BFloat16 && out.is_contiguous() &&
                  out.dim() == 4 && out.size(1) == 1 && out.size(3) == kDimV,
              "out must be bf16 contiguous [B, 1, HV, 128]");
  const auto sit = state_indices.scalar_type();
  TORCH_CHECK((sit == ScalarType::Int || sit == ScalarType::Long) &&
                  state_indices.dim() == 1,
              "ssm_state_indices must be 1D int32 or int64");

  const int batch = mixed_qkv.size(0);
  const int hv = state.size(1);
  const int64_t key_width = mixed_qkv.size(1) - int64_t(hv) * kDimV;
  TORCH_CHECK(key_width > 0 && key_width % (2 * kDimK) == 0,
              "mixed_qkv width vs state");
  const int h = key_width / (2 * kDimK);
  TORCH_CHECK(hv % h == 0, "HV must be a multiple of H");
  const int vpk = hv / h;
  TORCH_CHECK(a.size(0) == batch && a.size(1) == hv && b.size(0) == batch &&
                  b.size(1) == hv && a_log.numel() == hv &&
                  dt_bias.numel() == hv && out.size(0) == batch &&
                  out.size(2) == hv && state_indices.size(0) == batch,
              "shape mismatch");
  if (batch == 0) return;

  const int dt_type = dtt == ScalarType::Float      ? kDtF32
                      : dtt == ScalarType::BFloat16 ? kDtBf16
                                                    : kDtF16;
  const hipStream_t stream = at::hip::getCurrentHIPStream();

  const auto* qkv_p = reinterpret_cast<const uint16_t*>(mixed_qkv.data_ptr());
  const auto* a_p = reinterpret_cast<const uint16_t*>(a.data_ptr());
  const auto* b_p = reinterpret_cast<const uint16_t*>(b.data_ptr());
  const float* alog_p = a_log.data_ptr<float>();
  const void* dtb_p = dt_bias.data_ptr();
  auto* out_p = reinterpret_cast<uint16_t*>(out.data_ptr());
  const float fscale = static_cast<float>(scale);

#define STRIX_GDN_DEC_LAUNCH(ST, L2, IT)                                        \
  launch_gdn_decode<ST, L2, IT>(                                                \
      qkv_p, a_p, b_p, alog_p, dtb_p, reinterpret_cast<ST*>(state.data_ptr()), \
      out_p, state_indices.data_ptr<IT>(), batch, h, hv, vpk, dt_type, fscale,  \
      mixed_qkv.stride(0), a.stride(0), b.stride(0), state.stride(0),           \
      state_indices.stride(0), stream)

#define STRIX_GDN_DEC_IDX(ST, L2)               \
  do {                                          \
    if (sit == ScalarType::Int)                 \
      STRIX_GDN_DEC_LAUNCH(ST, L2, int32_t);    \
    else                                        \
      STRIX_GDN_DEC_LAUNCH(ST, L2, int64_t);    \
  } while (0)

#define STRIX_GDN_DEC_L2(ST)                    \
  do {                                          \
    if (use_qk_l2norm)                          \
      STRIX_GDN_DEC_IDX(ST, true);              \
    else                                        \
      STRIX_GDN_DEC_IDX(ST, false);             \
  } while (0)

  if (stt == ScalarType::Float) {
    STRIX_GDN_DEC_L2(float);
  } else if (stt == ScalarType::BFloat16) {
    STRIX_GDN_DEC_L2(uint16_t);
  } else {
    STRIX_GDN_DEC_L2(_Float16);
  }

#undef STRIX_GDN_DEC_L2
#undef STRIX_GDN_DEC_IDX
#undef STRIX_GDN_DEC_LAUNCH
}

}  // namespace strix
