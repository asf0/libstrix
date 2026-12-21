// SPDX-License-Identifier: GPL-3.0-only
// Wave32 HIP kernel for the Gated DeltaProduct decode of Mistral 5's
// MistralGDPAttention (NemoChonk-Nano-95B-A7B-Preview): the single-pass
// replacement for the window vLLM runs as one Triton
// fused_recurrent_gated_delta_rule call per layer (amd/gdp.py:
// gated_delta_net_decode), which expands every token's U Householder updates
// into U GDN steps (the decay g on the first, the query q on the last) and
// repeats each token's pool slot U times so the last step's store is the
// token's snapshot.
//
// Per token (all in fp32 on the register-resident [V, K] head state):
//   h *= exp(g)                                once, before the updates
//   for u in 0..U-1:
//     delta = (v[u] - h k[u]) * beta[u]        k[u] l2-normalized in-kernel
//     h += delta k[u]^T
//   o = h q                                    q l2-normalized, scaled 128^-0.5
//   snapshot h to state_indices[b, t - t0]     null slots are not written
// The state is read once from the request's start slot (the last accepted
// position's slot when speculating) before the token loop, so a snapshot
// written mid-window to that same slot cannot alias the recurrence. A null
// read slot zeroes the window's rows and writes nothing; the row range past
// query_start_loc[B] (CUDA-graph padding) is zeroed by the grid's extra
// block, so the grid depends only on tensor shapes.
//
// Layout: 256 threads = 8 wave32, 2-way V-split (kVSplits = 2, 32 V rows per
// CTA): thread (w, l) owns the 4 V rows [v_base + 4w, v_base + 4w + 4) and the
// 4 K columns [4l, 4l + 4) (16 state registers per lane, two CTAs per
// (request, head) so B=1 with HV=24 launches 48 CTAs across 40 CUs). The
// per-token q, k, v, beta and decay are staged into LDS by one wave each and
// the row dots are group_sum<32> butterflies, as gdn_decode_bf16's.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"

namespace strix {
namespace {

constexpr int kDimK = 128, kDimV = 64;
constexpr int kThreads = 256, kWarps = kThreads / kWave;   // 8 wave32
constexpr int kVSplits = 2;
constexpr int kVPerCta = kDimV / kVSplits;                 // 32 V rows per CTA
constexpr int kRowsPerWarp = kVPerCta / kWarps;            // 4 V rows per wave
constexpr int kColsPerLane = kDimK / kWave;                // 4 K cols per lane
constexpr int kMaxUpdates = 3;
constexpr float kQScale = 0x1.6a09e6p-4f;  // 128^-0.5

__device__ __forceinline__ float gdp_bf(uint16_t x) {
  return __uint_as_float(uint32_t(x) << 16);
}

__device__ __forceinline__ uint16_t gdp_to_bf(float x) {
  return static_cast<uint16_t>(round_bf16_hi(x) >> 16);
}

// Fused-gate dtype tags (matching csrc/gdn/gdp_gates.hip).
constexpr int kGateF32 = 0, kGateBF16 = 1, kGateFP16 = 2;

__device__ __forceinline__ float gate_load_at(const void* p, int kind,
                                              int64_t i) {
  if (kind == kGateF32) return static_cast<const float*>(p)[i];
  if (kind == kGateBF16) return bf16_lo(static_cast<const uint16_t*>(p)[i]);
  return static_cast<float>(static_cast<const _Float16*>(p)[i]);
}

inline int gate_dtype_kind(at::ScalarType t) {
  if (t == at::kFloat) return kGateF32;
  if (t == at::kBFloat16) return kGateBF16;
  if (t == at::kHalf) return kGateFP16;
  TORCH_CHECK(false,
              "gdp_decode_fused_gates_bf16: gate tensors must be fp32, bf16 or fp16");
  return kGateF32;
}

struct GdpArgs {
  uint16_t* out;         // [tokens, HV, 64] bf16
  const uint16_t* q;     // [tokens, HK, 128] bf16
  const uint16_t* k;     // [tokens, HK, U, 128] bf16
  const uint16_t* v;     // [tokens, HV, U, 64] bf16
  const float* g;        // [tokens, HV] log decay (unused when kFusedGates)
  const float* beta;     // [tokens, HV, U] sigmoid (unused when kFusedGates)
  const void* gate_logits;  // [tokens, HV + HV * U] when kFusedGates
  const void* a_log;     // [HV] when kFusedGates
  const void* dt_bias;   // [HV] when kFusedGates
  void* state;           // [slots, HV, 64, 128] fp32 or bf16
  const int* indices;    // [B, S] pool slots, S >= window length
  const int* qsl;        // [B + 1] window offsets
  const int* accepted;   // [B] accepted draft tokens, null without spec
  int64_t out_s0, out_s1;
  int64_t q_s0, q_s1;
  int64_t k_s0, k_s1, k_s2;
  int64_t v_s0, v_s1, v_s2;
  int64_t g_s0, g_s1;
  int64_t beta_s0, beta_s1, beta_s2;
  int64_t gl_s0;
  int64_t state_s0, state_s1;
  int64_t idx_s0;
  int idx_w;   // state_indices columns
  int vpk;     // HV / HK
  int tokens;  // out rows
  int hv_total;
  int gl_kind, a_kind, b_kind;
  int has_lb;
  float decay_lb;
};

template <typename StateT, int U, bool kFusedGates>
__global__ __launch_bounds__(kThreads) void gdp_decode_kernel(const GdpArgs p) {
  const int v_split = blockIdx.y & (kVSplits - 1);
  const int hv = blockIdx.y >> 1;
  const int v_base = v_split * kVPerCta;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int b = blockIdx.x, nreq = gridDim.x - 1;

  __shared__ __attribute__((aligned(16))) float s_q[kDimK];
  __shared__ __attribute__((aligned(16))) float s_k[U][kDimK];
  __shared__ float s_v[U][kVPerCta];
  __shared__ float s_beta[U];
  __shared__ float s_decay;

  // The extra block zeroes this head's rows past the packed windows (the
  // graph's padded tokens), keeping the whole op one capture-safe launch.
  if (b == nreq) {
    const int first = p.qsl[nreq];
    const int count = (p.tokens - first) * kVPerCta;
    for (int i = tid; i < count; i += kThreads)
      p.out[int64_t(first + i / kVPerCta) * p.out_s0 + int64_t(hv) * p.out_s1 +
            v_base + i % kVPerCta] = 0;
    return;
  }

  const int t0 = p.qsl[b], t1 = p.qsl[b + 1];
  if (t0 >= t1) return;  // an empty request owns no rows
  const int ntok = t1 - t0;

  // The start slot: the last accepted position's (or the row's only) slot.
  // An accepted count outside the row, or a window longer than the row,
  // would index state_indices out of bounds: both are null (zero output).
  const int acc = p.accepted ? p.accepted[b] : 1;
  const int read_slot = (acc >= 1 && acc <= p.idx_w && ntok <= p.idx_w)
                            ? p.indices[int64_t(b) * p.idx_s0 + acc - 1]
                            : 0;
  if (read_slot <= 0) {
    const int count = ntok * kVPerCta;
    for (int i = tid; i < count; i += kThreads)
      p.out[int64_t(t0 + i / kVPerCta) * p.out_s0 + int64_t(hv) * p.out_s1 +
            v_base + i % kVPerCta] = 0;
    return;
  }

  // This CTA's [32, 128] half of the head state in registers: all 4 row loads
  // in flight before the first token's staging wave work.
  const int row0 = v_base + wave * kRowsPerWarp;
  const int col0 = lane * kColsPerLane;
  StateT* const state = static_cast<StateT*>(p.state);
  StateT* const warp_state = state + int64_t(read_slot) * p.state_s0 +
                             int64_t(hv) * p.state_s1 +
                             int64_t(row0) * kDimK + col0;
  float4 h[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r)
    h[r] = load_state4(warp_state + int64_t(r) * kDimK);

  const int qk_h = hv / p.vpk;
  for (int t = t0; t < t1; ++t) {
    // Stage this token across the waves: q on wave 0, update u's key on wave
    // 1 + u, its value and beta on wave U + 1 + u, the decay on wave 2U + 1.
    if (wave == 0) {
      const uint16_t* qt = p.q + int64_t(t) * p.q_s0 + int64_t(qk_h) * p.q_s1;
      float qv[4], qsq = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        qv[i] = gdp_bf(qt[lane + 32 * i]);
        qsq += qv[i] * qv[i];
      }
      const float qn = rsqrtf(group_sum<32>(qsq) + 1e-6f) * kQScale;
#pragma unroll
      for (int i = 0; i < 4; ++i) s_q[lane + 32 * i] = qv[i] * qn;
    } else if (wave <= U) {
      const int u = wave - 1;
      const uint16_t* kt = p.k + int64_t(t) * p.k_s0 + int64_t(qk_h) * p.k_s1 +
                           int64_t(u) * p.k_s2;
      float kv[4], ksq = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        kv[i] = gdp_bf(kt[lane + 32 * i]);
        ksq += kv[i] * kv[i];
      }
      const float kn = rsqrtf(group_sum<32>(ksq) + 1e-6f);
#pragma unroll
      for (int i = 0; i < 4; ++i) s_k[u][lane + 32 * i] = kv[i] * kn;
    } else if (wave <= 2 * U) {
      const int u = wave - U - 1;
      const uint16_t* vt = p.v + int64_t(t) * p.v_s0 + int64_t(hv) * p.v_s1 +
                           int64_t(u) * p.v_s2;
      s_v[u][lane] = gdp_bf(vt[v_base + lane]);
      if (lane == 0) {
        if constexpr (kFusedGates) {
          const float raw = gate_load_at(
              p.gate_logits, p.gl_kind,
              int64_t(t) * p.gl_s0 + p.hv_total + hv * U + u);
          s_beta[u] = triton_sigmoid(raw);
        } else {
          s_beta[u] =
              p.beta[int64_t(t) * p.beta_s0 + int64_t(hv) * p.beta_s1 +
                     int64_t(u) * p.beta_s2];
        }
      }
    } else if (wave == 2 * U + 1) {
      if (lane == 0) {
        if constexpr (kFusedGates) {
          const float x = gate_load_at(p.gate_logits, p.gl_kind,
                                       int64_t(t) * p.gl_s0 + hv) +
                          gate_load_at(p.dt_bias, p.b_kind, hv);
          const float sp = x > 20.0f ? x : log1pf(expf(x));
          float val = -expf(gate_load_at(p.a_log, p.a_kind, hv)) * sp;
          if (p.has_lb) val = fmaxf(val, p.decay_lb);
          s_decay = triton_expf(val);
        } else {
          s_decay =
              triton_expf(p.g[int64_t(t) * p.g_s0 + int64_t(hv) * p.g_s1]);
        }
      }
    }
    barrier();

    // Decay once per token, then the U Householder updates in order.
    const float decay = s_decay;
    const float4 qv = *reinterpret_cast<const float4*>(s_q + col0);
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      h[r].x *= decay, h[r].y *= decay, h[r].z *= decay, h[r].w *= decay;
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const float4 kk = *reinterpret_cast<const float4*>(&s_k[u][col0]);
      const float bu = s_beta[u];
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        const float dot = group_sum<32>(
            h[r].x * kk.x + h[r].y * kk.y + h[r].z * kk.z + h[r].w * kk.w);
        const float delta = (s_v[u][wave * kRowsPerWarp + r] - dot) * bu;
        h[r].x = __builtin_fmaf(delta, kk.x, h[r].x);
        h[r].y = __builtin_fmaf(delta, kk.y, h[r].y);
        h[r].z = __builtin_fmaf(delta, kk.z, h[r].z);
        h[r].w = __builtin_fmaf(delta, kk.w, h[r].w);
      }
    }
    float o[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r)
      o[r] = group_sum<32>(
          h[r].x * qv.x + h[r].y * qv.y + h[r].z * qv.z + h[r].w * qv.w);
    if (lane == 0) {
      uint16_t* const out_row =
          p.out + int64_t(t) * p.out_s0 + int64_t(hv) * p.out_s1 + row0;
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) out_row[r] = gdp_to_bf(o[r]);
    }

    // This token's post-update state to its own slot (null slots are not
    // written; the register state carries the recurrence either way).
    const int dst = p.indices[int64_t(b) * p.idx_s0 + (t - t0)];
    if (dst > 0) {
      StateT* const d = state + int64_t(dst) * p.state_s0 +
                        int64_t(hv) * p.state_s1 + int64_t(row0) * kDimK + col0;
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r)
        store_state4(d + int64_t(r) * kDimK, h[r]);
    }
    // Everyone's LDS reads are done before the next token restages them.
    if (t + 1 < t1) barrier();
  }
}

}  // namespace

// Gated DeltaProduct decode over ragged windows: out [tokens, HV, 64] bf16
// (rows past query_start_loc[B] zeroed), q [tokens, HK, 128] / k [tokens,
// HK, U, 128] / v [tokens, HV, U, 64] bf16 with unit last strides and any
// outer strides (packed.split views), g [tokens, HV] fp32 log decay, beta
// [tokens, HV, U] fp32 sigmoid; U in 1..3 and HK divides HV. ssm_state
// [slots, HV, 64, 128] fp32 or bf16, stride(2) == 128, strided slots (a
// paged pool view) kept 16/8-byte aligned; its row b holds the window's per
// token slots, the start slot indices[b, num_accepted_tokens[b] - 1] (or
// indices[b, 0] without speculation). A null start slot (<= 0) zeroes the
// window's rows without writing any state; empty requests write nothing.
void gdp_decode_bf16(torch::Tensor& out, const torch::Tensor& q,
                     const torch::Tensor& k, const torch::Tensor& v,
                     const torch::Tensor& g, const torch::Tensor& beta,
                     torch::Tensor& ssm_state,
                     const torch::Tensor& state_indices,
                     const torch::Tensor& query_start_loc,
                     const std::optional<torch::Tensor>& num_accepted_tokens) {
  using at::ScalarType;
  TORCH_CHECK(q.is_cuda(), "gdp_decode_bf16 requires CUDA/HIP tensors");
  const int64_t tokens = q.size(0), HK = q.size(1), U = k.size(2);
  const int64_t HV = g.size(1);
  TORCH_CHECK(q.scalar_type() == ScalarType::BFloat16 && q.dim() == 3 &&
                  q.size(2) == kDimK && q.stride(2) == 1,
              "q must be bf16 [tokens, HK, 128] with stride(2)==1");
  TORCH_CHECK(k.scalar_type() == ScalarType::BFloat16 && k.dim() == 4 &&
                  k.size(0) == tokens && k.size(1) == HK &&
                  k.size(3) == kDimK && k.stride(3) == 1 && U >= 1 &&
                  U <= kMaxUpdates,
              "k must be bf16 [tokens, HK, U, 128], U in 1..3, stride(3)==1");
  TORCH_CHECK(v.scalar_type() == ScalarType::BFloat16 && v.dim() == 4 &&
                  v.size(0) == tokens && v.size(1) == HV &&
                  v.size(2) == U && v.size(3) == kDimV && v.stride(3) == 1,
              "v must be bf16 [tokens, HV, U, 64] with stride(3)==1");
  TORCH_CHECK(g.scalar_type() == ScalarType::Float && g.dim() == 2 &&
                  g.size(0) == tokens && g.size(1) == HV,
              "g must be fp32 [tokens, HV] log decay");
  TORCH_CHECK(beta.scalar_type() == ScalarType::Float && beta.dim() == 3 &&
                  beta.size(0) == tokens && beta.size(1) == HV &&
                  beta.size(2) == U,
              "beta must be fp32 [tokens, HV, U]");
  const auto stt = ssm_state.scalar_type();
  TORCH_CHECK((stt == ScalarType::Float || stt == ScalarType::BFloat16) &&
                  ssm_state.dim() == 4 && ssm_state.size(1) == HV &&
                  ssm_state.size(2) == kDimV && ssm_state.size(3) == kDimK &&
                  ssm_state.stride(3) == 1 && ssm_state.stride(2) == kDimK,
              "ssm_state must be fp32/bf16 [slots, HV, 64, 128], stride(2)==128");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(ssm_state.data_ptr()) %
                      (stt == ScalarType::Float ? 16 : 8) == 0 &&
                  ssm_state.stride(0) % 4 == 0 && ssm_state.stride(1) % 4 == 0,
              "ssm_state slots must keep vector alignment");
  TORCH_CHECK(out.scalar_type() == ScalarType::BFloat16 && out.dim() == 3 &&
                  out.size(0) == tokens && out.size(1) == HV &&
                  out.size(2) == kDimV && out.stride(2) == 1,
              "out must be bf16 [tokens, HV, 64] with stride(2)==1");
  TORCH_CHECK(HK >= 1 && HV % HK == 0, "HV must be a multiple of HK");
  TORCH_CHECK(state_indices.scalar_type() == ScalarType::Int &&
                  state_indices.dim() == 2 && state_indices.size(1) >= 1 &&
                  state_indices.stride(1) == 1,
              "state_indices must be int32 [B, S] with stride(1)==1");
  const int64_t B = state_indices.size(0);
  TORCH_CHECK(query_start_loc.scalar_type() == ScalarType::Int &&
                  query_start_loc.dim() == 1 &&
                  query_start_loc.is_contiguous() &&
                  query_start_loc.numel() >= B + 1,
              "query_start_loc must be contiguous int32 [B + 1]");
  if (num_accepted_tokens)
    TORCH_CHECK(num_accepted_tokens->scalar_type() == ScalarType::Int &&
                    num_accepted_tokens->dim() == 1 &&
                    num_accepted_tokens->is_contiguous() &&
                    num_accepted_tokens->numel() >= B,
                "num_accepted_tokens must be contiguous int32 [B]");
  if (tokens == 0 || HV == 0) return;

  GdpArgs p{};
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.q = reinterpret_cast<const uint16_t*>(q.data_ptr());
  p.k = reinterpret_cast<const uint16_t*>(k.data_ptr());
  p.v = reinterpret_cast<const uint16_t*>(v.data_ptr());
  p.g = g.data_ptr<float>();
  p.beta = beta.data_ptr<float>();
  p.state = ssm_state.data_ptr();
  p.indices = state_indices.data_ptr<int>();
  p.qsl = query_start_loc.data_ptr<int>();
  p.accepted =
      num_accepted_tokens ? num_accepted_tokens->data_ptr<int>() : nullptr;
  p.out_s0 = out.stride(0);
  p.out_s1 = out.stride(1);
  p.q_s0 = q.stride(0);
  p.q_s1 = q.stride(1);
  p.k_s0 = k.stride(0);
  p.k_s1 = k.stride(1);
  p.k_s2 = k.stride(2);
  p.v_s0 = v.stride(0);
  p.v_s1 = v.stride(1);
  p.v_s2 = v.stride(2);
  p.g_s0 = g.stride(0);
  p.g_s1 = g.stride(1);
  p.beta_s0 = beta.stride(0);
  p.beta_s1 = beta.stride(1);
  p.beta_s2 = beta.stride(2);
  p.state_s0 = ssm_state.stride(0);
  p.state_s1 = ssm_state.stride(1);
  p.idx_s0 = state_indices.stride(0);
  p.idx_w = static_cast<int>(state_indices.size(1));
  p.vpk = static_cast<int>(HV / HK);
  p.tokens = static_cast<int>(tokens);

  const c10::cuda::OptionalCUDAGuard guard(device_of(q));
  auto stream = at::hip::getCurrentHIPStream();
  const dim3 grid{unsigned(B + 1), unsigned(HV * kVSplits), 1u};
  if (stt == ScalarType::Float) {
    if (U == 1)
      gdp_decode_kernel<float, 1, false><<<grid, kThreads, 0, stream>>>(p);
    else if (U == 2)
      gdp_decode_kernel<float, 2, false><<<grid, kThreads, 0, stream>>>(p);
    else
      gdp_decode_kernel<float, 3, false><<<grid, kThreads, 0, stream>>>(p);
  } else {
    if (U == 1)
      gdp_decode_kernel<uint16_t, 1, false><<<grid, kThreads, 0, stream>>>(p);
    else if (U == 2)
      gdp_decode_kernel<uint16_t, 2, false><<<grid, kThreads, 0, stream>>>(p);
    else
      gdp_decode_kernel<uint16_t, 3, false><<<grid, kThreads, 0, stream>>>(p);
  }
}

void gdp_decode_fused_gates_bf16(
    torch::Tensor& out, const torch::Tensor& q, const torch::Tensor& k,
    const torch::Tensor& v, const torch::Tensor& gate_logits,
    const torch::Tensor& a_log, const torch::Tensor& dt_bias,
    std::optional<double> decay_lower_bound, torch::Tensor& ssm_state,
    const torch::Tensor& state_indices, const torch::Tensor& query_start_loc,
    const std::optional<torch::Tensor>& num_accepted_tokens) {
  using at::ScalarType;
  TORCH_CHECK(q.is_cuda(),
              "gdp_decode_fused_gates_bf16 requires CUDA/HIP tensors");
  const int64_t tokens = q.size(0), HK = q.size(1), U = k.size(2);
  const int64_t HV = v.size(1);
  TORCH_CHECK(q.scalar_type() == ScalarType::BFloat16 && q.dim() == 3 &&
                  q.size(2) == kDimK && q.stride(2) == 1,
              "q must be bf16 [tokens, HK, 128] with stride(2)==1");
  TORCH_CHECK(k.scalar_type() == ScalarType::BFloat16 && k.dim() == 4 &&
                  k.size(0) == tokens && k.size(1) == HK &&
                  k.size(3) == kDimK && k.stride(3) == 1 && U >= 1 &&
                  U <= kMaxUpdates,
              "k must be bf16 [tokens, HK, U, 128], U in 1..3, stride(3)==1");
  TORCH_CHECK(v.scalar_type() == ScalarType::BFloat16 && v.dim() == 4 &&
                  v.size(0) == tokens && v.size(1) == HV &&
                  v.size(2) == U && v.size(3) == kDimV && v.stride(3) == 1,
              "v must be bf16 [tokens, HV, U, 64] with stride(3)==1");
  TORCH_CHECK(gate_logits.is_cuda() && gate_logits.dim() == 2 &&
                  gate_logits.size(0) == tokens &&
                  gate_logits.size(1) == HV + HV * U &&
                  gate_logits.stride(1) == 1,
              "gate_logits must be [tokens, HV + HV*U] with stride(1)==1");
  TORCH_CHECK(a_log.is_cuda() && a_log.dim() == 1 && a_log.is_contiguous() &&
                  a_log.size(0) == HV,
              "a_log must be contiguous [HV]");
  TORCH_CHECK(dt_bias.is_cuda() && dt_bias.dim() == 1 &&
                  dt_bias.is_contiguous() && dt_bias.size(0) == HV,
              "dt_bias must be contiguous [HV]");
  const int gl_kind = gate_dtype_kind(gate_logits.scalar_type());
  const int a_kind = gate_dtype_kind(a_log.scalar_type());
  const int b_kind = gate_dtype_kind(dt_bias.scalar_type());
  const auto stt = ssm_state.scalar_type();
  TORCH_CHECK((stt == ScalarType::Float || stt == ScalarType::BFloat16) &&
                  ssm_state.dim() == 4 && ssm_state.size(1) == HV &&
                  ssm_state.size(2) == kDimV && ssm_state.size(3) == kDimK &&
                  ssm_state.stride(3) == 1 && ssm_state.stride(2) == kDimK,
              "ssm_state must be fp32/bf16 [slots, HV, 64, 128], stride(2)==128");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(ssm_state.data_ptr()) %
                      (stt == ScalarType::Float ? 16 : 8) == 0 &&
                  ssm_state.stride(0) % 4 == 0 && ssm_state.stride(1) % 4 == 0,
              "ssm_state slots must keep vector alignment");
  TORCH_CHECK(out.scalar_type() == ScalarType::BFloat16 && out.dim() == 3 &&
                  out.size(0) == tokens && out.size(1) == HV &&
                  out.size(2) == kDimV && out.stride(2) == 1,
              "out must be bf16 [tokens, HV, 64] with stride(2)==1");
  TORCH_CHECK(HK >= 1 && HV % HK == 0, "HV must be a multiple of HK");
  TORCH_CHECK(state_indices.scalar_type() == ScalarType::Int &&
                  state_indices.dim() == 2 && state_indices.size(1) >= 1 &&
                  state_indices.stride(1) == 1,
              "state_indices must be int32 [B, S] with stride(1)==1");
  const int64_t B = state_indices.size(0);
  TORCH_CHECK(query_start_loc.scalar_type() == ScalarType::Int &&
                  query_start_loc.dim() == 1 &&
                  query_start_loc.is_contiguous() &&
                  query_start_loc.numel() >= B + 1,
              "query_start_loc must be contiguous int32 [B + 1]");
  if (num_accepted_tokens)
    TORCH_CHECK(num_accepted_tokens->scalar_type() == ScalarType::Int &&
                    num_accepted_tokens->dim() == 1 &&
                    num_accepted_tokens->is_contiguous() &&
                    num_accepted_tokens->numel() >= B,
                "num_accepted_tokens must be contiguous int32 [B]");
  if (tokens == 0 || HV == 0) return;

  GdpArgs p{};
  p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  p.q = reinterpret_cast<const uint16_t*>(q.data_ptr());
  p.k = reinterpret_cast<const uint16_t*>(k.data_ptr());
  p.v = reinterpret_cast<const uint16_t*>(v.data_ptr());
  p.gate_logits = gate_logits.data_ptr();
  p.a_log = a_log.data_ptr();
  p.dt_bias = dt_bias.data_ptr();
  p.state = ssm_state.data_ptr();
  p.indices = state_indices.data_ptr<int>();
  p.qsl = query_start_loc.data_ptr<int>();
  p.accepted =
      num_accepted_tokens ? num_accepted_tokens->data_ptr<int>() : nullptr;
  p.out_s0 = out.stride(0);
  p.out_s1 = out.stride(1);
  p.q_s0 = q.stride(0);
  p.q_s1 = q.stride(1);
  p.k_s0 = k.stride(0);
  p.k_s1 = k.stride(1);
  p.k_s2 = k.stride(2);
  p.v_s0 = v.stride(0);
  p.v_s1 = v.stride(1);
  p.v_s2 = v.stride(2);
  p.gl_s0 = gate_logits.stride(0);
  p.state_s0 = ssm_state.stride(0);
  p.state_s1 = ssm_state.stride(1);
  p.idx_s0 = state_indices.stride(0);
  p.idx_w = static_cast<int>(state_indices.size(1));
  p.vpk = static_cast<int>(HV / HK);
  p.tokens = static_cast<int>(tokens);
  p.hv_total = static_cast<int>(HV);
  p.gl_kind = gl_kind;
  p.a_kind = a_kind;
  p.b_kind = b_kind;
  p.has_lb = decay_lower_bound.has_value() ? 1 : 0;
  p.decay_lb =
      decay_lower_bound.has_value() ? static_cast<float>(*decay_lower_bound) : 0.0f;

  const c10::cuda::OptionalCUDAGuard guard(device_of(q));
  auto stream = at::hip::getCurrentHIPStream();
  const dim3 grid{unsigned(B + 1), unsigned(HV * kVSplits), 1u};
  if (stt == ScalarType::Float) {
    if (U == 1)
      gdp_decode_kernel<float, 1, true><<<grid, kThreads, 0, stream>>>(p);
    else if (U == 2)
      gdp_decode_kernel<float, 2, true><<<grid, kThreads, 0, stream>>>(p);
    else
      gdp_decode_kernel<float, 3, true><<<grid, kThreads, 0, stream>>>(p);
  } else {
    if (U == 1)
      gdp_decode_kernel<uint16_t, 1, true><<<grid, kThreads, 0, stream>>>(p);
    else if (U == 2)
      gdp_decode_kernel<uint16_t, 2, true><<<grid, kThreads, 0, stream>>>(p);
    else
      gdp_decode_kernel<uint16_t, 3, true><<<grid, kThreads, 0, stream>>>(p);
  }
}

}  // namespace strix
