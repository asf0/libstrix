// SPDX-License-Identifier: GPL-3.0-only
// Raon-1-mini RDA (Kimi delta attention with per-key-channel decay and the
// split write gate as a v scale) at decode and speculative verify: the
// recurrence of the fork's Triton fused_recurrent_kda_packed_decode (one
// token per request) and fused_recurrent_kda with num_accepted_tokens (the
// draft positions of a request, a state slot per position), with the RDA v
// scale (_scale_v: bf16(v * scale), fp32 scale per head) folded in, for one
// (request, head) per workgroup.
//
// Per token: q, k l2-normalized in fp32 (rsqrt(sum + 1e-6)), q times
// scale; decay[k] = exp(lb * sigmoid(exp(A_log[h]) * (g[k] + dt_bias[h, k])));
// beta = sigmoid(b); v = bf16(v * v_scale) widened; then on the fp32 state S
// [V, K]: S *= decay (per column), v' = (v - S k) beta, S += v' k^T,
// out = S q (bf16). The state is read once from the request's start slot,
// stays in registers across its tokens and is written to each position's
// slot (slot <= 0: not written; a start slot <= 0 gives zero outputs).
//
// Layout (gdn_decode_mtp_bf16's, the whole V per block): 8 waves x 32 lanes,
// thread (w, l) owns rows v = w + 8 r (r < 16) and columns k = 4 l .. 4 l + 3,
// all 64 state values in registers, read with one 16-byte load per row (a
// wave reads 512 contiguous bytes per row) and all in flight at once. The
// row sums S k and S q are a reduce-scatter over the wave (15 shuffles for
// 16 rows, then one across the halves) that leaves row (l % 16) in lane l;
// the delta of each row goes back to every lane with v_readlane. The
// per-token q, k, decay and v are prepared by one wave per token into LDS.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include "../strix_common.h"
#include "raon_rda_common.h"

namespace strix {
namespace {

constexpr int kKdaD = 128;  // head dim (K = V)
constexpr int kKdaThreads = 256, kKdaWaves = kKdaThreads / kWave;
constexpr int kKdaRows = kKdaD / kKdaWaves;  // rows per thread (16)
constexpr int kKdaMaxTokens = 8;             // positions per request

__device__ __forceinline__ float kda_bf(uint16_t x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ __forceinline__ uint16_t kda_to_bf(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}
__device__ __forceinline__ float kda_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

template <int W>
__device__ __forceinline__ void kda_reduce_stage(float (&a)[kKdaRows], int lane) {
  const bool hi = lane & W;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    const float keep = hi ? a[i + W] : a[i];
    const float send = hi ? a[i] : a[i + W];
    a[i] = keep + xor_shuffle_f32(send, W);
  }
}

// 16 lane partials per row -> lane l holds the wave's sum of row l % 16.
__device__ __forceinline__ float kda_row_sums(float (&a)[kKdaRows], int lane) {
  kda_reduce_stage<8>(a, lane);
  kda_reduce_stage<4>(a, lane);
  kda_reduce_stage<2>(a, lane);
  kda_reduce_stage<1>(a, lane);
  return a[0] + xor_shuffle_f32(a[0], 16);
}

struct KdaArgs {
  uint16_t* out;  // [T, H, D]
  const uint16_t* qkv;
  const uint16_t* g;
  const uint16_t* beta;
  const float* vscale;
  const uint16_t* w_raw;
  const float* a_log;
  const float* dt_bias;
  void* state;
  const int* indices;
  const int* cu_seqlens;  // null: decode (one token per request)
  const int* num_accepted;
  int64_t qkv_row, g_row, beta_row, vs_row, w_row, state_slot, idx_row;
  int H;
  int si_width;  // state_indices columns: 1 when it is a flat [T] tensor
  float scale, lower_bound;
};

template <typename StateT>
__global__ __launch_bounds__(kKdaThreads) void kda_decode_kernel(const KdaArgs p) {
  const int req = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, lane = tid % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(tid / kWave);
  const int H = p.H;

  int bos, ntok, src_slot;
  if (p.cu_seqlens) {
    bos = p.cu_seqlens[req];
    ntok = p.cu_seqlens[req + 1] - bos;
    if (ntok <= 0) return;
    // The start slot and the per-position slots live in this request's row of
    // state_indices: an accepted count past its width must not index it.
    const int acc = p.num_accepted[req];
    src_slot = acc >= 1 && acc <= p.si_width ? p.indices[req * p.idx_row + acc - 1] : 0;
  } else {
    bos = req;
    ntok = 1;
    src_slot = p.indices[req];
  }
  if (src_slot <= 0 || ntok > p.si_width || ntok > kKdaMaxTokens) {
    for (int i = tid; i < ntok * kKdaD; i += kKdaThreads)
      p.out[(int64_t(bos + i / kKdaD) * H + h) * kKdaD + i % kKdaD] = 0;
    return;
  }

  // The state rows first: their loads are the block's traffic.
  const int k0 = lane * 4;
  StateT* const state = static_cast<StateT*>(p.state);
  const StateT* src = state + int64_t(src_slot) * p.state_slot + int64_t(h) * kKdaD * kKdaD;
  float4 S[kKdaRows];
#pragma unroll
  for (int r = 0; r < kKdaRows; ++r)
    S[r] = load_state4(src + (wave + kKdaWaves * r) * kKdaD + k0);

  __shared__ __attribute__((aligned(16))) float s_q[kKdaMaxTokens][kKdaD];
  __shared__ __attribute__((aligned(16))) float s_k[kKdaMaxTokens][kKdaD];
  __shared__ __attribute__((aligned(16))) float s_dec[kKdaMaxTokens][kKdaD];
  __shared__ float s_v[kKdaMaxTokens][kKdaD];
  __shared__ float s_beta[kKdaMaxTokens];

  if (wave < ntok) {
    const int t = wave;
    const int64_t tok = bos + t;
    const uint16_t* row = p.qkv + tok * p.qkv_row;
    const int P = H * kKdaD;
    float qv[4], kv[4], qsq = 0.f, ksq = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = lane + 32 * i;
      qv[i] = kda_bf(row[h * kKdaD + d]);
      kv[i] = kda_bf(row[P + h * kKdaD + d]);
      qsq += qv[i] * qv[i];
      ksq += kv[i] * kv[i];
    }
    const float qn = rsqrtf(group_sum<32>(qsq) + 1e-6f) * p.scale;
    const float kn = rsqrtf(group_sum<32>(ksq) + 1e-6f);
    const bool has_vscale = (p.vscale != nullptr) || (p.w_raw != nullptr);
    float vs = 1.f;
    if (lane == 0) {
      const float raw_b = kda_bf(p.beta[tok * p.beta_row + h]);
      s_beta[t] = kda_sigmoid(raw_b);
      if (p.w_raw != nullptr) {
        const float raw_w = kda_bf(p.w_raw[tok * p.w_row + h]);
        vs = rda_value_scale_f32(raw_b, raw_w);
      }
    }
    if (p.w_raw != nullptr) {
      vs = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(vs), 0));
    } else if (p.vscale != nullptr) {
      vs = p.vscale[tok * p.vs_row + h];
    }
    const float a = expf(p.a_log[h]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = lane + 32 * i;
      s_q[t][d] = qv[i] * qn;
      s_k[t][d] = kv[i] * kn;
      // _scale_v: bf16(v * scale), widened again when v_scale or w_raw is given.
      const float v = kda_bf(row[2 * P + h * kKdaD + d]);
      s_v[t][d] = has_vscale ? kda_bf(kda_to_bf(v * vs)) : v;
      const float g = kda_bf(p.g[tok * p.g_row + h * kKdaD + d]) + p.dt_bias[h * kKdaD + d];
      s_dec[t][d] = expf(p.lower_bound * kda_sigmoid(a * g));
    }
  }
  barrier();

  const int my_row = wave + kKdaWaves * (lane & 15);  // the row lane l sums
  for (int t = 0; t < ntok; ++t) {
    const float4 kk = *reinterpret_cast<const float4*>(&s_k[t][k0]);
    const float4 qq = *reinterpret_cast<const float4*>(&s_q[t][k0]);
    const float4 dd = *reinterpret_cast<const float4*>(&s_dec[t][k0]);
    float part[kKdaRows];
#pragma unroll
    for (int r = 0; r < kKdaRows; ++r) {
      S[r].x *= dd.x, S[r].y *= dd.y, S[r].z *= dd.z, S[r].w *= dd.w;
      part[r] = S[r].x * kk.x + S[r].y * kk.y + S[r].z * kk.z + S[r].w * kk.w;
    }
    const float sk = kda_row_sums(part, lane);
    const float delta = (s_v[t][my_row] - sk) * s_beta[t];
    float o[kKdaRows];
#pragma unroll
    for (int r = 0; r < kKdaRows; ++r) {
      const float dr = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(delta), r));
      S[r].x += kk.x * dr, S[r].y += kk.y * dr, S[r].z += kk.z * dr, S[r].w += kk.w * dr;
      o[r] = S[r].x * qq.x + S[r].y * qq.y + S[r].z * qq.z + S[r].w * qq.w;
    }
    const float out = kda_row_sums(o, lane);
    if (lane < 16) p.out[(int64_t(bos + t) * H + h) * kKdaD + my_row] = kda_to_bf(out);

    const int dst = p.cu_seqlens ? p.indices[req * p.idx_row + t] : src_slot;
    if (dst > 0 && (p.cu_seqlens || t == ntok - 1)) {
      StateT* d = state + int64_t(dst) * p.state_slot + int64_t(h) * kKdaD * kKdaD;
#pragma unroll
      for (int r = 0; r < kKdaRows; ++r)
        store_state4(d + (wave + kKdaWaves * r) * kKdaD + k0, S[r]);
    }
  }
}

// 1-token decode kernel: (requests, heads, 4 V-blocks) x 128 threads (4 wave32,
// 8 contiguous V-rows per wave). All 8 rows load upfront before the 4-wave
// prologue computes q/k/decay/beta/v so LPDDR5x latency overlaps with setup.
template <typename StateT>
__global__ __launch_bounds__(128, 4) void kda_decode_1tok_kernel(const KdaArgs p) {
  constexpr int kBlocksV = 4;
  constexpr int kRowsPerBlock = kKdaD / kBlocksV;  // 32
  constexpr int kThreads1Tok = 128;
  constexpr int kWarps = kThreads1Tok / kWave;         // 4
  constexpr int kRowsPerWarp = kRowsPerBlock / kWarps;  // 8

  const int req = blockIdx.x, h = blockIdx.y, vb = blockIdx.z;
  const int tid = threadIdx.x, lane = tid % kWave;
  const int warp = tid / kWave;
  const int H = p.H;
  const int v_block_base = vb * kRowsPerBlock;

  const int src_slot = p.indices[req];
  if (src_slot <= 0) {
    if (tid < kRowsPerBlock)
      p.out[(int64_t(req) * H + h) * kKdaD + v_block_base + tid] = 0;
    return;
  }

  const int k0 = lane * 4;
  const int warp_v_base = v_block_base + warp * kRowsPerWarp;
  StateT* const state = static_cast<StateT*>(p.state);
  StateT* const warp_state =
      state + int64_t(src_slot) * p.state_slot +
      (int64_t(h) * kKdaD + warp_v_base) * kKdaD + k0;
  float4 S[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) S[r] = load_state4(warp_state + int64_t(r) * kKdaD);

  __shared__ __attribute__((aligned(16))) float s_q[kKdaD];
  __shared__ __attribute__((aligned(16))) float s_k[kKdaD];
  __shared__ __attribute__((aligned(16))) float s_dec[kKdaD];
  __shared__ float s_v[kRowsPerBlock];
  __shared__ float s_beta;

  const float a_exp = expf(p.a_log[h]);
  const float g_val =
      kda_bf(p.g[int64_t(req) * p.g_row + h * kKdaD + tid]) + p.dt_bias[h * kKdaD + tid];
  s_dec[tid] = expf(p.lower_bound * kda_sigmoid(a_exp * g_val));

  const uint16_t* const row = p.qkv + int64_t(req) * p.qkv_row;
  const int P = H * kKdaD;
  if (warp == 0) {
    float qv[4], qsq = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qv[i] = kda_bf(row[h * kKdaD + lane + 32 * i]);
      qsq += qv[i] * qv[i];
    }
    const float qn = rsqrtf(group_sum<32>(qsq) + 1e-6f) * p.scale;
#pragma unroll
    for (int i = 0; i < 4; ++i) s_q[lane + 32 * i] = qv[i] * qn;
  } else if (warp == 1) {
    float kv[4], ksq = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      kv[i] = kda_bf(row[P + h * kKdaD + lane + 32 * i]);
      ksq += kv[i] * kv[i];
    }
    const float kn = rsqrtf(group_sum<32>(ksq) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) s_k[lane + 32 * i] = kv[i] * kn;
  } else if (warp == 2) {
    const bool has_vscale = (p.vscale != nullptr) || (p.w_raw != nullptr);
    float vs = 1.f;
    if (lane == 0) {
      const float raw_b = kda_bf(p.beta[int64_t(req) * p.beta_row + h]);
      s_beta = kda_sigmoid(raw_b);
      if (p.w_raw != nullptr) {
        const float raw_w = kda_bf(p.w_raw[int64_t(req) * p.w_row + h]);
        vs = rda_value_scale_f32(raw_b, raw_w);
      }
    }
    if (p.w_raw != nullptr) {
      vs = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(vs), 0));
    } else if (p.vscale != nullptr) {
      vs = p.vscale[int64_t(req) * p.vs_row + h];
    }
    const float v = kda_bf(row[2 * P + h * kKdaD + v_block_base + lane]);
    s_v[lane] = has_vscale ? kda_bf(kda_to_bf(v * vs)) : v;
  }
  barrier();

  const float4 qq = *reinterpret_cast<const float4*>(&s_q[k0]);
  const float4 kk = *reinterpret_cast<const float4*>(&s_k[k0]);
  const float4 dd = *reinterpret_cast<const float4*>(&s_dec[k0]);
  const float beta = s_beta;
  uint16_t* const warp_out = p.out + (int64_t(req) * H + h) * kKdaD + warp_v_base;

#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    S[r].x *= dd.x, S[r].y *= dd.y, S[r].z *= dd.z, S[r].w *= dd.w;
    const float sk = group_sum<32>(
        S[r].x * kk.x + S[r].y * kk.y + S[r].z * kk.z + S[r].w * kk.w);
    const float delta = (s_v[warp * kRowsPerWarp + r] - sk) * beta;
    S[r].x += kk.x * delta, S[r].y += kk.y * delta, S[r].z += kk.z * delta,
        S[r].w += kk.w * delta;
    const float out = group_sum<32>(
        S[r].x * qq.x + S[r].y * qq.y + S[r].z * qq.z + S[r].w * qq.w);
    store_state4(warp_state + int64_t(r) * kKdaD, S[r]);
    if (lane == 0) warp_out[r] = kda_to_bf(out);
  }
}

}  // namespace

// out [T, H, 128] bf16 <- the RDA recurrence over qkv [T, 3 H 128] (post-conv
// q | k | v, v not yet scaled), raw_g [T, H 128] (bf16, before dt_bias and the
// gate), raw_beta [T, H] (bf16, before the sigmoid), optional v_scale [T, H]
// (fp32) or optional w_raw [T, H] (bf16, computes v_scale from raw_beta and
// w_raw in-kernel); if both are omitted, v is unscaled. Rows may be strided,
// columns contiguous. state [slots, H, 128, 128] fp32 or bf16, updated in
// place. Decode: cu_seqlens / num_accepted absent, state_indices [T] (token i =
// request i, read from and written to its slot). Verify: state_indices [N, S],
// cu_seqlens [N + 1], num_accepted [N] (start slot indices[n, num_accepted[n] -
// 1], position t written to indices[n, t]), at most 8 positions per request.
void kda_decode_bf16(torch::Tensor& out, const torch::Tensor& qkv, const torch::Tensor& raw_g,
                     const torch::Tensor& raw_beta, const std::optional<torch::Tensor>& v_scale,
                     const torch::Tensor& a_log, const torch::Tensor& dt_bias,
                     torch::Tensor& state, const torch::Tensor& state_indices,
                     const std::optional<torch::Tensor>& cu_seqlens,
                     const std::optional<torch::Tensor>& num_accepted, double scale,
                     double lower_bound, const std::optional<torch::Tensor>& w_raw) {
  using at::ScalarType;
  TORCH_CHECK(state.dim() == 4 && state.size(2) == kKdaD && state.size(3) == kKdaD &&
                  state.stride(3) == 1 && state.stride(2) == kKdaD &&
                  state.stride(1) == kKdaD * kKdaD,
              "state: [slots, H, 128, 128] with contiguous slot contents");
  const auto st = state.scalar_type();
  TORCH_CHECK(st == ScalarType::Float || st == ScalarType::BFloat16, "state fp32 or bf16");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0 &&
                  state.stride(0) % (st == ScalarType::Float ? 4 : 8) == 0,
              "state slots must keep 16-byte alignment");
  const int64_t H = state.size(1), T = qkv.size(0);
  TORCH_CHECK(qkv.scalar_type() == ScalarType::BFloat16 && qkv.dim() == 2 &&
                  qkv.stride(1) == 1 && qkv.size(1) == 3 * H * kKdaD,
              "qkv: bf16 [T, 3 H 128], contiguous columns");
  TORCH_CHECK(raw_g.scalar_type() == ScalarType::BFloat16 && raw_g.dim() == 2 &&
                  raw_g.stride(1) == 1 && raw_g.size(0) == T && raw_g.size(1) == H * kKdaD,
              "raw_g: bf16 [T, H 128], contiguous columns");
  TORCH_CHECK(raw_beta.scalar_type() == ScalarType::BFloat16 && raw_beta.dim() == 2 &&
                  raw_beta.stride(1) == 1 && raw_beta.size(0) == T && raw_beta.size(1) == H,
              "raw_beta: bf16 [T, H], contiguous columns");
  TORCH_CHECK(!(v_scale.has_value() && w_raw.has_value()),
              "kda_decode_bf16: pass v_scale or w_raw, not both");
  if (v_scale.has_value()) {
    TORCH_CHECK(v_scale->scalar_type() == ScalarType::Float && v_scale->dim() == 2 &&
                    v_scale->stride(1) == 1 && v_scale->size(0) == T && v_scale->size(1) == H,
                "v_scale: fp32 [T, H], contiguous columns");
  }
  if (w_raw.has_value()) {
    TORCH_CHECK(w_raw->scalar_type() == ScalarType::BFloat16 && w_raw->dim() == 2 &&
                    w_raw->stride(1) == 1 && w_raw->size(0) == T && w_raw->size(1) == H,
                "w_raw: bf16 [T, H], contiguous columns");
  }
  TORCH_CHECK(a_log.scalar_type() == ScalarType::Float && a_log.is_contiguous() &&
                  a_log.numel() == H,
              "A_log: contiguous fp32 [H]");
  TORCH_CHECK(dt_bias.scalar_type() == ScalarType::Float && dt_bias.is_contiguous() &&
                  dt_bias.numel() == H * kKdaD,
              "dt_bias: contiguous fp32 [H 128]");
  TORCH_CHECK(out.scalar_type() == ScalarType::BFloat16 && out.is_contiguous() &&
                  out.numel() == T * H * kKdaD,
              "out: contiguous bf16 [T, H, 128]");
  TORCH_CHECK(state_indices.scalar_type() == ScalarType::Int && state_indices.stride(-1) == 1,
              "state_indices: int32, contiguous last dim");
  const bool spec = cu_seqlens.has_value();
  TORCH_CHECK(spec == num_accepted.has_value(), "cu_seqlens and num_accepted go together");
  int64_t n = T, idx_row = 1;
  if (spec) {
    TORCH_CHECK(state_indices.dim() == 2 && state_indices.size(1) <= kKdaMaxTokens,
                "verify: state_indices [N, S], S <= 8");
    n = state_indices.size(0);
    idx_row = state_indices.stride(0);
    TORCH_CHECK(cu_seqlens->scalar_type() == ScalarType::Int && cu_seqlens->is_contiguous() &&
                    cu_seqlens->numel() >= n + 1,
                "cu_seqlens: contiguous int32 [N + 1]");
    TORCH_CHECK(num_accepted->scalar_type() == ScalarType::Int &&
                    num_accepted->is_contiguous() && num_accepted->numel() >= n,
                "num_accepted: contiguous int32 [N]");
  } else {
    TORCH_CHECK(state_indices.dim() == 1 && state_indices.numel() >= T,
                "decode: state_indices [T]");
  }
  if (n == 0 || T == 0) return;
  const c10::cuda::OptionalCUDAGuard guard(device_of(qkv));
  const KdaArgs p{reinterpret_cast<uint16_t*>(out.data_ptr()),
                  reinterpret_cast<const uint16_t*>(qkv.data_ptr()),
                  reinterpret_cast<const uint16_t*>(raw_g.data_ptr()),
                  reinterpret_cast<const uint16_t*>(raw_beta.data_ptr()),
                  v_scale.has_value() ? v_scale->data_ptr<float>() : nullptr,
                  w_raw.has_value() ? reinterpret_cast<const uint16_t*>(w_raw->data_ptr())
                                    : nullptr,
                  a_log.data_ptr<float>(),
                  dt_bias.data_ptr<float>(),
                  state.data_ptr(),
                  state_indices.data_ptr<int>(),
                  spec ? cu_seqlens->data_ptr<int>() : nullptr,
                  spec ? num_accepted->data_ptr<int>() : nullptr,
                  qkv.stride(0),
                  raw_g.stride(0),
                  raw_beta.stride(0),
                  v_scale.has_value() ? v_scale->stride(0) : 0,
                  w_raw.has_value() ? w_raw->stride(0) : 0,
                  state.stride(0),
                  idx_row,
                  int(H),
                  int(spec ? state_indices.size(1) : 1),
                  float(scale),
                  float(lower_bound)};
  auto stream = at::hip::getCurrentHIPStream();
  if (spec) {
    const dim3 grid{unsigned(n), unsigned(H), 1u};
    if (st == ScalarType::Float)
      kda_decode_kernel<float><<<grid, kKdaThreads, 0, stream>>>(p);
    else
      kda_decode_kernel<uint16_t><<<grid, kKdaThreads, 0, stream>>>(p);
  } else {
    const dim3 grid{unsigned(n), unsigned(H), 4u};
    if (st == ScalarType::Float)
      kda_decode_1tok_kernel<float><<<grid, 128, 0, stream>>>(p);
    else
      kda_decode_1tok_kernel<uint16_t><<<grid, 128, 0, stream>>>(p);
  }
}

}  // namespace strix
