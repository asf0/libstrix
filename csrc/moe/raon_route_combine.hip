// SPDX-License-Identifier: GPL-3.0-only
// Raon-1-mini MoE routing and combine at decode / verify sizes, bit for bit
// the Triton kernels of strix_vllm/raon1_mini_kernels.py (`_raon_route_kernel`,
// `_raon_combine_kernel`), which stay as the fallback.
//
// raon_route_bf16: the router GEMV and the top-k selection in one launch.
// One wave per (16-expert column tile, 1,024-wide K group, 16-token row
// block) computes its fp32 partial of x @ W^T as the Triton program does: a
// chain of 64 bf16 WMMAs 16x16x16 from zero over the group's K in order
// (columns past H as zero tiles, rows past T as zero rows), so each partial
// is the same bits. The last wave of a row block to finish (a counter per
// block, reset by that wave) selects its tokens' experts:
//   logit = (p0 + p1) + p2 (the K groups in order),
//   key = order-preserving bits of sigmoid(logit) + bias << 16 | (E - e)
//   (ties prefer the lower expert), the top 8 keys in descending order,
//   ids = E - (key & 0xffff) (-1 for padding tokens), score = sigmoid(logit)
//   for the first top_k and 0 for the rest,
//   weight = route_scale * (score / (((s0 + s4) + (s2 + s6)) +
//            ((s1 + s5) + (s3 + s7)) + 1e-20))
// (the Triton kernel's tl.sum over 8 lanes is that butterfly), sigmoid as
// 1 / (1 + exp(-x)) with a correctly rounded division and exp as Triton
// computes it (triton_expf). The sort keys are unique, so the selection is
// exact.
//
// raon_combine_bf16: per token, sum over slots of bf16 rows of `down` times
// the fp32 weights in slot order (acc + v * w, no fma), rounded to bf16; then
// + shared and + alpha * steer, each rounded to bf16.
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <torch/all.h>

#include <cstdint>

#include "../strix_common.h"
#include "inkling_moe_common.h"

// 1: the router WMMA with W as the A operand (Triton's transposed dot) if the
// bit-for-bit check against the Triton kernel ever asks for it.
#ifndef RAON_ROUTE_SWAP
#define RAON_ROUTE_SWAP 0
#endif

namespace strix {
namespace {

constexpr int kRtRows = 16;     // tokens per row block
constexpr int kRtBn = 16;       // experts per column tile
constexpr int kRtGroup = 1024;  // K per group
constexpr int kRtSteps = kRtGroup / 16;
constexpr int kRtDepth = 8;     // K steps of fragments in flight
constexpr int kRtTopPad = 8;
constexpr int kRtMaxExperts = 256;

__device__ __forceinline__ bf16x16 rt_frag(uint4 lo, uint4 hi) {
  bf16x16 f;
  const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    f[2 * i] = static_cast<short>(w[i] & 0xffffu);
    f[2 * i + 1] = static_cast<short>(w[i] >> 16);
  }
  return f;
}

__device__ __forceinline__ float rt_sigmoid(float x) {
  return 1.0f / (1.0f + triton_expf(-x));
}

__device__ __forceinline__ uint64_t rt_shfl_xor_u64(uint64_t v, int m) {
  const uint32_t lo = __shfl_xor(static_cast<uint32_t>(v), m, kWave);
  const uint32_t hi = __shfl_xor(static_cast<uint32_t>(v >> 32), m, kWave);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

__device__ __forceinline__ float rt_load_coherent(const float* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Padding flags of any integer / bool dtype: nonzero = padding.
template <int BYTES>
__device__ __forceinline__ bool rt_padding(const void* p, int t) {
  if constexpr (BYTES == 1) return static_cast<const uint8_t*>(p)[t] != 0;
  else if constexpr (BYTES == 4) return static_cast<const int32_t*>(p)[t] != 0;
  else return static_cast<const int64_t*>(p)[t] != 0;
}

// EPL: experts per lane (E / 32). PAD: bytes per padding flag (0: none).
template <int EPL, int PAD>
__global__ __launch_bounds__(kWave) void raon_route_kernel(
    int32_t* __restrict__ ids, float* __restrict__ weights, float* __restrict__ partials,
    int32_t* __restrict__ counters, const uint16_t* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ gw, const float* __restrict__ bias,
    const void* __restrict__ padding, int T, int H, int groups, int top_k,
    float route_scale) {
  constexpr int E = EPL * kWave;
  constexpr int kTiles = E / kRtBn;
  const int lane = threadIdx.x;
  const int pid = blockIdx.x, rb = blockIdx.y;
  const int tile = pid % kTiles, group = pid / kTiles;
  const int row0 = rb * kRtRows;
  const int r = lane % kRtRows;

  // ---- partial: a 64-step WMMA chain over the group's K.
  {
    const int k_base = group * kRtGroup;
    // Steps past H are zero tiles (Triton masks k >= H to 0).
    const int live_steps = min(max((H - k_base) / 16, 0), kRtSteps);
    const bool row_live = row0 + r < T;
    const uint16_t* xp = x + int64_t(row_live ? row0 + r : 0) * ldx + k_base;
    const uint16_t* wp = gw + int64_t(tile * kRtBn + r) * H + k_base;
    uint4 xa[kRtDepth][2], wa[kRtDepth][2];
    auto issue = [&](int s, int slot) {
      const int k = min(s, max(live_steps - 1, 0)) * 16;  // in bounds
      const uint4* xq = reinterpret_cast<const uint4*>(xp + k);
      const uint4* wq = reinterpret_cast<const uint4*>(wp + k);
      xa[slot][0] = xq[0];
      xa[slot][1] = xq[1];
      wa[slot][0] = wq[0];
      wa[slot][1] = wq[1];
    };
#pragma unroll
    for (int s = 0; s < kRtDepth; ++s) issue(s, s);
    f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int s = 0; s < kRtSteps; ++s) {
      const int slot = s % kRtDepth;
      const bool live = s < live_steps;  // uniform
      const bf16x16 a = rt_frag(live && row_live ? xa[slot][0] : z,
                                live && row_live ? xa[slot][1] : z);
      const bf16x16 b = rt_frag(live ? wa[slot][0] : z, live ? wa[slot][1] : z);
      if (s + kRtDepth < kRtSteps) issue(s + kRtDepth, slot);
#if RAON_ROUTE_SWAP
      acc = wmma_bf16(b, a, acc);
#else
      acc = wmma_bf16(a, b, acc);
#endif
    }
    // partials [row block][group][16 tokens][E]
    float* pp = partials + (int64_t(rb) * groups + group) * kRtRows * E + tile * kRtBn;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if RAON_ROUTE_SWAP
      // D[expert][token]: element e of lane l is expert 2e + l / 16, token l % 16.
      pp[int64_t(lane % 16) * E + acc_row(e, lane)] = acc[e];
#else
      pp[int64_t(acc_row(e, lane)) * E + acc_col(lane)] = acc[e];
#endif
    }
  }

  // ---- the last wave of the row block selects.
  __threadfence();
  int done = 0;
  if (lane == 0) done = atomicAdd(counters + rb, 1);
  done = __shfl(done, 0, kWave);
  if (done != kTiles * groups - 1) return;
  if (lane == 0) counters[rb] = 0;
  __threadfence();

  float bs[EPL];
#pragma unroll
  for (int i = 0; i < EPL; ++i) bs[i] = bias[lane + i * kWave];
  const int rows = min(kRtRows, T - row0);
  for (int tr = 0; tr < rows; ++tr) {  // uniform
    const int t = row0 + tr;
    float logit[EPL];
    uint64_t key[EPL];
    const float* pt = partials + (int64_t(rb) * groups * kRtRows + tr) * E;
#pragma unroll
    for (int i = 0; i < EPL; ++i) logit[i] = rt_load_coherent(pt + lane + i * kWave);
    for (int g = 1; g < groups; ++g) {
#pragma unroll
      for (int i = 0; i < EPL; ++i)
        logit[i] = logit[i] + rt_load_coherent(pt + int64_t(g) * kRtRows * E + lane + i * kWave);
    }
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
      const int e = lane + i * kWave;
      const float sel = rt_sigmoid(logit[i]) + bs[i];
      uint32_t bits = __float_as_uint(sel);
      bits ^= (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
      key[i] = (static_cast<uint64_t>(bits) << 16) | static_cast<uint64_t>(E - e);
    }
    // Top 8 keys, descending; the owner lane drops each winner.
    uint64_t top[kRtTopPad];
#pragma unroll
    for (int k = 0; k < kRtTopPad; ++k) {
      uint64_t m = key[0];
#pragma unroll
      for (int i = 1; i < EPL; ++i) m = key[i] > m ? key[i] : m;
#pragma unroll
      for (int o = 1; o < kWave; o <<= 1) {
        const uint64_t v = rt_shfl_xor_u64(m, o);
        m = v > m ? v : m;
      }
      top[k] = m;
#pragma unroll
      for (int i = 0; i < EPL; ++i) key[i] = key[i] == m ? 0 : key[i];
    }
    // Scores of the first top_k (their logits from the owner lanes).
    float s[kRtTopPad];
#pragma unroll
    for (int k = 0; k < kRtTopPad; ++k) {
      const int e = E - static_cast<int>(top[k] & 0xFFFFu);
      float lg = 0.f;
#pragma unroll
      for (int i = 0; i < EPL; ++i) lg = (e / kWave == i) ? logit[i] : lg;  // uniform e
      lg = __shfl(lg, e % kWave, kWave);
      s[k] = k < top_k ? rt_sigmoid(lg) : 0.f;
    }
    const float sum = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
    const float den = sum + 1e-20f;
    bool live = true;
    if constexpr (PAD > 0) live = !rt_padding<PAD>(padding, t);
#pragma unroll
    for (int k = 0; k < kRtTopPad; ++k) {
      if (lane == k && k < top_k) {
        const int e = E - static_cast<int>(top[k] & 0xFFFFu);
        ids[int64_t(t) * top_k + k] = live ? e : -1;
        weights[int64_t(t) * top_k + k] = route_scale * (s[k] / den);
      }
    }
  }
}

template <int EPL>
void rt_launch_pad(int pad_bytes, dim3 grid, hipStream_t stream, int32_t* ids, float* w,
                   float* partials, int32_t* counters, const uint16_t* x, int64_t ldx,
                   const uint16_t* gw, const float* bias, const void* padding, int T, int H,
                   int groups, int top_k, float route_scale) {
#define RT_GO(P)                                                                         \
  hipLaunchKernelGGL((raon_route_kernel<EPL, P>), grid, dim3(kWave), 0, stream, ids, w,   \
                     partials, counters, x, ldx, gw, bias, padding, T, H, groups, top_k, \
                     route_scale)
  switch (pad_bytes) {
    case 1: RT_GO(1); break;
    case 4: RT_GO(4); break;
    case 8: RT_GO(8); break;
    default: RT_GO(0); break;
  }
#undef RT_GO
}

// ---------------------------------------------------------------- combine

constexpr int kCbThreads = 256;
constexpr int kCbCols = 2 * kCbThreads;  // columns per block (bf16 pairs)

__device__ __forceinline__ float cb_bf(uint32_t bits16) {
  return __uint_as_float(bits16 << 16);
}
// Round to nearest even, NaN to 0x7fc0 (Triton's fptrunc).
__device__ __forceinline__ uint32_t cb_round(float x) {
  return x != x ? 0x7fc0u : round_bf16_hi(x) >> 16;
}

// A product rounded on its own, as the Triton kernel (enable_fp_fusion=False)
// rounds it: the empty asm makes it opaque, so the build's -ffp-contract=fast
// cannot fuse it into the add that follows (neither __fmul_rn, a header
// inline, nor `#pragma clang fp contract(off)`, which "fast" ignores, does).
__device__ __forceinline__ float cb_mul(float a, float b) {
  float p = a * b;
  asm volatile("" : "+v"(p));
  return p;
}

// STEER: 0 none, 1 bf16, 2 fp32.
template <bool IDENTITY, bool SHARED, int STEER>
__global__ __launch_bounds__(kCbThreads) void raon_combine_kernel(
    uint16_t* __restrict__ out, int64_t ldo, const uint16_t* __restrict__ down,
    int64_t ldd, const int32_t* __restrict__ sel, const float* __restrict__ wts,
    const uint16_t* __restrict__ shared, int64_t lds, const void* __restrict__ steer,
    int H, int top_k, float alpha) {
  const int64_t t = blockIdx.x;
  const int c = blockIdx.y * kCbCols + 2 * threadIdx.x;
  if (c >= H) return;
  const bool pair = c + 1 < H;
  float a0 = 0.f, a1 = 0.f;
  for (int s = 0; s < top_k; ++s) {  // uniform
    const int sv = sel[t * top_k + s];
    const float w = wts[t * top_k + s];
    const int64_t row = IDENTITY ? t * top_k + s : int64_t(sv);
    float v0 = 0.f, v1 = 0.f;
    if (sv >= 0) {
      const uint16_t* p = down + row * ldd + c;
      v0 = cb_bf(p[0]);
      v1 = pair ? cb_bf(p[1]) : 0.f;
    }
    a0 = a0 + cb_mul(v0, w);
    a1 = a1 + cb_mul(v1, w);
  }
  uint32_t o0 = cb_round(a0), o1 = cb_round(a1);
  if constexpr (SHARED) {
    const uint16_t* p = shared + t * lds + c;
    o0 = cb_round(cb_bf(o0) + cb_bf(p[0]));
    if (pair) o1 = cb_round(cb_bf(o1) + cb_bf(p[1]));
  }
  if constexpr (STEER > 0) {
    float s0, s1 = 0.f;
    if constexpr (STEER == 1) {
      const uint16_t* p = static_cast<const uint16_t*>(steer) + c;
      s0 = cb_bf(p[0]);
      if (pair) s1 = cb_bf(p[1]);
    } else {
      const float* p = static_cast<const float*>(steer) + c;
      s0 = p[0];
      if (pair) s1 = p[1];
    }
    o0 = cb_round(cb_bf(o0) + cb_mul(alpha, s0));
    if (pair) o1 = cb_round(cb_bf(o1) + cb_mul(alpha, s1));
  }
  uint16_t* q = out + t * ldo + c;
  q[0] = static_cast<uint16_t>(o0);
  if (pair) q[1] = static_cast<uint16_t>(o1);
}

}  // namespace

// Partial floats raon_route_bf16 needs for `tokens` rows of H and E experts
// (the raon_route_partials op, csrc/dispatch/raon_moe.cpp).
static int64_t rt_partials(int64_t tokens, int64_t hidden, int64_t experts) {
  const int64_t rbs = (tokens + kRtRows - 1) / kRtRows;
  const int64_t groups = (hidden + kRtGroup - 1) / kRtGroup;
  return rbs * groups * kRtRows * experts;
}

// ids [T * top_k] int32 (-1: padding token), weights [T * top_k] fp32 of x
// [T <= 64, H] bf16 against the router [E, H] bf16 (E % 32 == 0, <= 256;
// H % 16 == 0) and fp32 selection bias [E]; partials from
// raon_route_partials, counters >= 4 int32 zeroed once (left zeroed).
void raon_route_bf16(torch::Tensor& ids, torch::Tensor& weights, torch::Tensor& partials,
                     torch::Tensor& counters, const torch::Tensor& x,
                     const torch::Tensor& gate_weight, const torch::Tensor& bias,
                     const std::optional<torch::Tensor>& padding, int64_t top_k,
                     double route_scale) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 &&
                  x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "x: bf16 [T, H] with 16-byte aligned rows");
  const int64_t T = x.size(0), H = x.size(1);
  TORCH_CHECK(T >= 1 && T <= 64, "raon_route_bf16 takes 1..64 tokens");
  TORCH_CHECK(gate_weight.scalar_type() == at::kBFloat16 && gate_weight.is_contiguous() &&
                  gate_weight.dim() == 2 && gate_weight.size(1) == H &&
                  reinterpret_cast<uintptr_t>(gate_weight.data_ptr()) % 16 == 0,
              "gate_weight: contiguous bf16 [E, H], 16-byte aligned");
  const int64_t E = gate_weight.size(0);
  TORCH_CHECK(E % kWave == 0 && E <= kRtMaxExperts && H % 16 == 0,
              "router: E % 32 == 0, E <= 256, H % 16 == 0");
  TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.is_contiguous() && bias.numel() == E,
              "bias: fp32 [E]");
  TORCH_CHECK(top_k >= 1 && top_k <= kRtTopPad, "top_k: 1..8");
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous() && ids.numel() == T * top_k,
              "ids: int32 [T * top_k]");
  TORCH_CHECK(weights.scalar_type() == at::kFloat && weights.is_contiguous() &&
                  weights.numel() == T * top_k,
              "weights: fp32 [T * top_k]");
  TORCH_CHECK(partials.scalar_type() == at::kFloat && partials.is_contiguous() &&
                  partials.numel() >= rt_partials(T, H, E),
              "partials: fp32 with >= raon_route_partials(T, H, E) elements");
  const int64_t rbs = (T + kRtRows - 1) / kRtRows;
  TORCH_CHECK(counters.scalar_type() == at::kInt && counters.is_contiguous() &&
                  counters.numel() >= rbs,
              "counters: int32 with >= ", rbs, " elements, zeroed");
  int pad_bytes = 0;
  const void* pad = nullptr;
  if (padding.has_value()) {
    const auto& p = *padding;
    TORCH_CHECK(p.is_contiguous() && p.numel() >= T && !p.is_floating_point(),
                "padding: contiguous integer / bool [>= T]");
    pad_bytes = int(p.element_size());
    TORCH_CHECK(pad_bytes == 1 || pad_bytes == 4 || pad_bytes == 8, "padding: 1, 4 or 8 bytes");
    pad = p.data_ptr();
  }
  const c10::cuda::OptionalCUDAGuard guard(device_of(x));
  auto stream = at::hip::getCurrentHIPStream();
  const int groups = int((H + kRtGroup - 1) / kRtGroup);
  const dim3 grid(unsigned((E / kRtBn) * groups), unsigned(rbs));
  auto go = [&](auto epl) {
    rt_launch_pad<decltype(epl)::value>(
        pad_bytes, grid, stream, ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
        partials.data_ptr<float>(), counters.data_ptr<int32_t>(),
        reinterpret_cast<const uint16_t*>(x.data_ptr()), x.stride(0),
        reinterpret_cast<const uint16_t*>(gate_weight.data_ptr()), bias.data_ptr<float>(),
        pad, int(T), int(H), groups, int(top_k), float(route_scale));
  };
  switch (E / kWave) {
    case 1: return go(std::integral_constant<int, 1>{});
    case 2: return go(std::integral_constant<int, 2>{});
    case 4: return go(std::integral_constant<int, 4>{});
    case 8: return go(std::integral_constant<int, 8>{});
    default: TORCH_CHECK(false, "raon_route_bf16: E must be 32, 64, 128 or 256");
  }
}

// out [T, H] bf16 = sum over slots of bf16 rows of `down` times `weights`
// [T * top_k] fp32 (rows whose `sel` < 0 count 0), rounded; + shared [T, H]
// and + alpha * steer [H] (bf16 or fp32), each rounded. identity: slot s of
// token t is row t * top_k + s; else `sel` is its row of `down`.
void raon_combine_bf16(torch::Tensor& out, const torch::Tensor& down, const torch::Tensor& sel,
                       const torch::Tensor& weights, const std::optional<torch::Tensor>& shared,
                       const std::optional<torch::Tensor>& steer, int64_t top_k, bool identity,
                       double alpha) {
  TORCH_CHECK(top_k >= 1, "top_k >= 1");
  TORCH_CHECK(sel.scalar_type() == at::kInt && sel.is_contiguous(), "sel: contiguous int32");
  TORCH_CHECK(weights.scalar_type() == at::kFloat && weights.is_contiguous() &&
                  weights.numel() == sel.numel() && weights.numel() % top_k == 0,
              "weights: contiguous fp32 [T * top_k]");
  const int64_t T = weights.numel() / top_k;
  TORCH_CHECK(down.scalar_type() == at::kBFloat16 && down.dim() == 2 && down.stride(1) == 1,
              "down: bf16 [rows, H] with unit column stride");
  const int64_t H = down.size(1);
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 2 && out.stride(1) == 1 &&
                  out.size(0) == T && out.size(1) == H,
              "out: bf16 [T, H]");
  if (identity) TORCH_CHECK(down.size(0) >= T * top_k, "down: >= T * top_k rows");
  const uint16_t* sh = nullptr;
  int64_t lds = 0;
  if (shared.has_value()) {
    TORCH_CHECK(shared->scalar_type() == at::kBFloat16 && shared->dim() == 2 &&
                    shared->stride(1) == 1 && shared->size(0) == T && shared->size(1) == H,
                "shared: bf16 [T, H]");
    sh = reinterpret_cast<const uint16_t*>(shared->data_ptr());
    lds = shared->stride(0);
  }
  int steer_kind = 0;
  const void* st = nullptr;
  if (steer.has_value() && alpha != 0.0) {
    TORCH_CHECK(steer->is_contiguous() && steer->numel() == H &&
                    (steer->scalar_type() == at::kBFloat16 || steer->scalar_type() == at::kFloat),
                "steer: contiguous bf16 or fp32 [H]");
    steer_kind = steer->scalar_type() == at::kBFloat16 ? 1 : 2;
    st = steer->data_ptr();
  }
  if (T == 0) return;
  const c10::cuda::OptionalCUDAGuard guard(device_of(down));
  auto stream = at::hip::getCurrentHIPStream();
  const dim3 grid(unsigned(T), unsigned((H + kCbCols - 1) / kCbCols));
  auto o = reinterpret_cast<uint16_t*>(out.data_ptr());
  auto d = reinterpret_cast<const uint16_t*>(down.data_ptr());
#define CB_GO(I, S, K)                                                                    \
  hipLaunchKernelGGL((raon_combine_kernel<I, S, K>), grid, dim3(kCbThreads), 0, stream, o, \
                     out.stride(0), d, down.stride(0), sel.data_ptr<int32_t>(),           \
                     weights.data_ptr<float>(), sh, lds, st, int(H), int(top_k), float(alpha))
#define CB_K(I, S)                 \
  switch (steer_kind) {            \
    case 1: CB_GO(I, S, 1); break; \
    case 2: CB_GO(I, S, 2); break; \
    default: CB_GO(I, S, 0); break; \
  }
  if (identity) {
    if (sh) { CB_K(true, true) } else { CB_K(true, false) }
  } else {
    if (sh) { CB_K(false, true) } else { CB_K(false, false) }
  }
#undef CB_K
#undef CB_GO
}

// ------------------------------------------------------------ layout routing

namespace {

constexpr int kLyThreads = 256;
constexpr int kLyWaves = kLyThreads / kWave;
constexpr int kLyQuarter = 256;
constexpr int kLyLdsStride = kLyQuarter + 8;
constexpr int kLyRouterLdsBytes = 2 * 16 * kLyLdsStride * 2;
constexpr int kLyLargeRows = 32;
constexpr int kLyLargeKTile = 128;
constexpr int kLyLargeStride = kLyLargeKTile + 8;
constexpr int kLyMaxGroups = 4;

struct RouteLayoutArgs {
  const uint16_t* x;
  const uint16_t* w;
  const float* bias;
  const int32_t* bounds;
  const void* padding;
  uint16_t* x16;
  float* partials;
  int* ws;
  int32_t* counts;
  int32_t* slot_ids;
  float* slot_w;
  int32_t* starts;
  int32_t* src2dst;
  float* gammas;
  int32_t* rows;
  int32_t* tiles;
  int32_t* row_token;
  float* weights_out;
  int64_t ldx;
  float route_scale;
  bool renormalize;
  int t, tpad, e, h, groups, n_tiles, row_tiles, topk, num_local, tile, max_ctas;
};

struct SmallLayoutLds {
  unsigned long long masks[inkling::kMaxLocal];
  int tile_start[inkling::kMaxLocal];
  int first_routed[inkling::kMaxLocal];
  int seg_end[inkling::kMaxLocal];
  int local_ids[inkling::kSmallMaxTokens * kRtTopPad];
  float slot_w[inkling::kSmallMaxTokens * kRtTopPad];
  int totals[3];
};

// One wave selects top_k experts and weights with Raon's sigmoid + bias +
// renormalize math (identical to raon_route_bf16). `bias_val` is bias[expert]
// for lane + 32 * j.
template <int KEYS_PER_LANE, class LogitFn>
__device__ __forceinline__ void raon_select_topk(LogitFn logits, const float (&bias_val)[KEYS_PER_LANE],
                                                 int e, int top_k, float route_scale,
                                                 bool renormalize, int (&ids)[kRtTopPad],
                                                 float (&wts)[kRtTopPad]) {
  const int lane = threadIdx.x & 31;
  uint64_t key[KEYS_PER_LANE];
  float sig[KEYS_PER_LANE];
#pragma unroll
  for (int j = 0; j < KEYS_PER_LANE; ++j) {
    const int expert = lane + kWave * j;
    if (expert < e) {
      const float s = rt_sigmoid(logits(expert));
      sig[j] = s;
      const float sel = s + bias_val[j];
      uint32_t bits = __float_as_uint(sel);
      bits ^= (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
      key[j] = (static_cast<uint64_t>(bits) << 16) | static_cast<uint64_t>(e - expert);
    } else {
      sig[j] = 0.f;
      key[j] = 0;
    }
  }
  float s_top[kRtTopPad];
#pragma unroll
  for (int k = 0; k < kRtTopPad; ++k) {
    uint64_t m = key[0];
#pragma unroll
    for (int j = 1; j < KEYS_PER_LANE; ++j) m = key[j] > m ? key[j] : m;
#pragma unroll
    for (int o = 1; o < kWave; o <<= 1) {
      const uint64_t v = rt_shfl_xor_u64(m, o);
      m = v > m ? v : m;
    }
    float mine = 0.f;
    bool own = false;
#pragma unroll
    for (int j = 0; j < KEYS_PER_LANE; ++j) {
      if (key[j] == m && m != 0) {
        mine = sig[j];
        own = true;
        key[j] = 0;
      }
    }
    const uint32_t owner_mask = static_cast<uint32_t>(__ballot(own));
    const int owner = owner_mask ? __builtin_ctz(owner_mask) : 0;
    const float s_win = __shfl(mine, owner, kWave);
    s_top[k] = (k < top_k) ? s_win : 0.f;
    ids[k] = (k < top_k && m != 0) ? (e - static_cast<int>(m & 0xFFFFu)) : -1;
  }
  const float sum =
      ((s_top[0] + s_top[4]) + (s_top[2] + s_top[6])) +
      ((s_top[1] + s_top[5]) + (s_top[3] + s_top[7]));
  const float den = renormalize ? (sum + 1e-20f) : 1.0f;
#pragma unroll
  for (int k = 0; k < kRtTopPad; ++k) {
    wts[k] = (k < top_k) ? (route_scale * (s_top[k] / den)) : 0.f;
  }
}

__device__ __forceinline__ void raon_router_partial_item(
    const uint16_t* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ partials, int t, int tpad, int e, int h, int n_tile, int group, int rt,
    uint16_t* lds) {
  constexpr int kChunks = 2 * 16 * (kRtGroup / 8);
  constexpr int kPerThread = kChunks / kLyThreads;
  const int tid = threadIdx.x;
  uint4 reg[kPerThread];
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int c = i * kLyThreads + tid;
    const bool is_b = c >= kChunks / 2;
    const int cc = is_b ? c - kChunks / 2 : c;
    const int r = cc / (kRtGroup / 8);
    const int col = group * kRtGroup + (cc % (kRtGroup / 8)) * 8;
    const int src_row = is_b ? n_tile * 16 + r : rt * 16 + r;
    const bool ok = col < h && (is_b ? src_row < e : src_row < t);
    const uint16_t* base = is_b ? w : x;
    const int64_t ld = is_b ? int64_t(h) : ldx;
    reg[i] = ok ? *reinterpret_cast<const uint4*>(base + int64_t(src_row) * ld + col)
                : make_uint4(0, 0, 0, 0);
  }
  uint16_t* lds_a = lds;
  uint16_t* lds_b = lds + 16 * kLyLdsStride;
  f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int lane = tid & 31;
#pragma unroll
  for (int q = 0; q < kRtGroup / kLyQuarter; ++q) {
    strix::barrier();
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int c = i * kLyThreads + tid;
      const bool is_b = c >= kChunks / 2;
      const int cc = is_b ? c - kChunks / 2 : c;
      const int r = cc / (kRtGroup / 8);
      const int col = (cc % (kRtGroup / 8)) * 8;
      if (col / kLyQuarter == q) {
        uint16_t* dst = (is_b ? lds_b : lds_a) + r * kLyLdsStride + (col % kLyQuarter);
        *reinterpret_cast<uint4*>(dst) = reg[i];
      }
    }
    strix::barrier();
    if (tid < kWave) {
#pragma unroll
      for (int kk = 0; kk < kLyQuarter; kk += 16) {
        const uint4* ap =
            reinterpret_cast<const uint4*>(lds_a + (lane & 15) * kLyLdsStride + kk);
        const uint4* bp =
            reinterpret_cast<const uint4*>(lds_b + (lane & 15) * kLyLdsStride + kk);
        acc = wmma_bf16(rt_frag(ap[0], ap[1]), rt_frag(bp[0], bp[1]), acc);
      }
    }
  }
  if (tid < kWave) {
    const int expert = n_tile * 16 + (lane & 15);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = rt * 16 + 2 * i + (lane >> 4);
      if (row < tpad && expert < e)
        partials[(int64_t(group) * tpad + row) * e + expert] = acc[i];
    }
  }
}

template <int PAD>
__global__ __launch_bounds__(kLyThreads) void raon_layout_small_kernel(RouteLayoutArgs a) {
  constexpr size_t kLdsSize =
      sizeof(SmallLayoutLds) > size_t(kLyRouterLdsBytes) ? sizeof(SmallLayoutLds)
                                                         : size_t(kLyRouterLdsBytes);
  __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsSize];
  __shared__ int last;
  const int item = blockIdx.x;
  const int n_tile = item % a.n_tiles;
  const int group = (item / a.n_tiles) % a.groups;
  const int rt = item / (a.n_tiles * a.groups);
  raon_router_partial_item(a.x, a.ldx, a.w, a.partials, a.t, a.tpad, a.e, a.h, n_tile, group, rt,
                           reinterpret_cast<uint16_t*>(lds));
  inkling::release_block();
  if (threadIdx.x == 0)
    last = inkling::atomic_add_agent(a.ws + inkling::kWsRouteSmall, 1) == int(gridDim.x) - 1;
  inkling::acquire_block();
  if (!last) return;
  if (threadIdx.x == 0) inkling::store_relaxed_agent(a.ws + inkling::kWsRouteSmall, 0);

  SmallLayoutLds& s = *reinterpret_cast<SmallLayoutLds*>(lds);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int lo = a.bounds ? a.bounds[0] : 0;
  const int hi = a.bounds ? a.bounds[1] : a.e;
  constexpr int kKeys = kRtMaxExperts / kWave;
  float bs[kKeys];
#pragma unroll
  for (int j = 0; j < kKeys; ++j) {
    const int ex = lane + kWave * j;
    bs[j] = ex < a.e ? a.bias[ex] : 0.f;
  }
  for (int tok = wave; tok < a.t; tok += kLyWaves) {
    auto logits = [&](int ex) {
      float total = a.partials[int64_t(tok) * a.e + ex];
      for (int g = 1; g < a.groups; ++g)
        total = total + a.partials[(int64_t(g) * a.tpad + tok) * a.e + ex];
      return total;
    };
    int ids[kRtTopPad];
    float wts[kRtTopPad];
    raon_select_topk<kKeys>(logits, bs, a.e, a.topk, a.route_scale, a.renormalize, ids, wts);
    const bool pad = PAD > 0 ? rt_padding<PAD>(a.padding, tok) : false;
    if (lane < a.topk) {
      int id = ids[0];
      float wt = wts[0];
#pragma unroll
      for (int k = 1; k < kRtTopPad; ++k) {
        if (lane == k) {
          id = ids[k];
          wt = wts[k];
        }
      }
      a.weights_out[tok * a.topk + lane] = wt;
      s.local_ids[tok * a.topk + lane] = (!pad && id >= lo && id < hi) ? id - lo : -1;
      s.slot_w[tok * a.topk + lane] = wt;
    }
  }
  strix::barrier();

  for (int i = tid; i < inkling::kMaxLocal; i += kLyThreads) s.masks[i] = 0ull;
  strix::barrier();
  for (int i = tid; i < a.t * a.topk; i += kLyThreads) {
    const int l = s.local_ids[i];
    if (l >= 0) atomicOr(&s.masks[l], 1ull << (i / a.topk));
  }
  strix::barrier();
  if (tid < kWave) {
    constexpr int kExPerLane = inkling::kMaxLocal / kWave;
    int cnt[kExPerLane], tl[kExPerLane];
    int my_tiles = 0, my_rows = 0;
#pragma unroll
    for (int j = 0; j < kExPerLane; ++j) {
      const int ex = lane * kExPerLane + j;
      cnt[j] = ex < a.num_local ? __popcll(s.masks[ex]) : 0;
      tl[j] = (cnt[j] + a.tile - 1) / a.tile;
      my_tiles += tl[j];
      my_rows += cnt[j];
    }
    int inc_tiles = my_tiles, inc_rows = my_rows;
#pragma unroll
    for (int d = 1; d < kWave; d <<= 1) {
      const int ot = __shfl_up(inc_tiles, d, kWave), orr = __shfl_up(inc_rows, d, kWave);
      if (lane >= d) {
        inc_tiles += ot;
        inc_rows += orr;
      }
    }
    int tile_acc = inc_tiles - my_tiles, row_acc = inc_rows - my_rows;
#pragma unroll
    for (int j = 0; j < kExPerLane; ++j) {
      const int ex = lane * kExPerLane + j;
      s.tile_start[ex] = tile_acc;
      s.first_routed[ex] = row_acc;
      s.seg_end[ex] = tile_acc * a.tile + cnt[j];
      tile_acc += tl[j];
      row_acc += cnt[j];
    }
    if (lane == kWave - 1) {
      s.totals[0] = inc_tiles;
      s.totals[1] = inc_rows;
    }
  }
  strix::barrier();
  const int num_tiles = s.totals[0];
  for (int ex = tid; ex < a.num_local; ex += kLyThreads) {
    const int t0 = s.tile_start[ex];
    const int end = s.seg_end[ex];
    for (int j = t0; j * a.tile < end; ++j) {
      if (j < a.max_ctas) {
        a.tiles[j] = ex;
        a.tiles[a.max_ctas + j] = min((j + 1) * a.tile, end);
      }
    }
  }
  if (tid == 0) {
    a.tiles[2 * a.max_ctas] = num_tiles;
    a.tiles[2 * a.max_ctas + 1] = num_tiles * a.tile;
    a.tiles[2 * a.max_ctas + 2] = s.totals[1];
  }
  for (int i = tid; i < a.t * a.topk; i += kLyThreads) {
    const int l = s.local_ids[i];
    const int tok = i / a.topk;
    int dst = -1;
    if (l >= 0) {
      const unsigned long long m = s.masks[l];
      const int rank = __popcll(m & ((1ull << tok) - 1ull));
      dst = s.tile_start[l] * a.tile + rank;
      a.gammas[dst] = s.slot_w[i];
      a.rows[s.first_routed[l] + rank] = dst;
      a.row_token[dst] = tok;
    }
    a.src2dst[i] = dst;
  }
  if (a.x16 != nullptr) {
    const int vec = a.h / 8;
    for (int i = tid; i < a.t * vec; i += kLyThreads) {
      const int tok = i / vec, v = i % vec;
      *reinterpret_cast<uint4*>(a.x16 + int64_t(tok) * a.h + v * 8) =
          inkling::bf16x8_to_f16x8(
              *reinterpret_cast<const uint4*>(a.x + int64_t(tok) * a.ldx + v * 8));
    }
  }
}

template <int PAD>
__global__ __launch_bounds__(kLyThreads) void raon_layout_select_kernel(RouteLayoutArgs a) {
  constexpr int kARows = kLyLargeRows, kBRows = 128;
  constexpr int kChunks = (kARows + kBRows) * (kLyLargeKTile / 8);
  constexpr int kPer = (kChunks + kLyThreads - 1) / kLyThreads;
  __shared__ __attribute__((aligned(16))) uint16_t lds[(kARows + kBRows) * kLyLargeStride];
  __shared__ int last;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int tok0 = blockIdx.x * kLyLargeRows;
  const int k_tiles = (a.h + kLyLargeKTile - 1) / kLyLargeKTile;
  const int groups = (a.h + kRtGroup - 1) / kRtGroup;

  uint4 reg[kPer];
  auto load = [&](int kt) {
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int c = i * kLyThreads + tid;
      reg[i] = make_uint4(0, 0, 0, 0);
      if (c < kChunks) {
        const int r = c / (kLyLargeKTile / 8);
        const int col = kt * kLyLargeKTile + (c % (kLyLargeKTile / 8)) * 8;
        if (col < a.h) {
          if (r < kARows) {
            if (tok0 + r < a.t)
              reg[i] = *reinterpret_cast<const uint4*>(a.x + int64_t(tok0 + r) * a.ldx + col);
          } else if (r - kARows < a.e) {
            reg[i] = *reinterpret_cast<const uint4*>(a.w + int64_t(r - kARows) * a.h + col);
          }
        }
      }
    }
  };

  f32x8 acc[kLyMaxGroups][2];
#pragma unroll
  for (int g = 0; g < kLyMaxGroups; ++g)
#pragma unroll
    for (int r = 0; r < 2; ++r) acc[g][r] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};

  load(0);
  for (int kt = 0; kt < k_tiles; ++kt) {
    strix::barrier();
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const int c = i * kLyThreads + tid;
      if (c < kChunks) {
        const int r = c / (kLyLargeKTile / 8);
        *reinterpret_cast<uint4*>(lds + r * kLyLargeStride + (c % (kLyLargeKTile / 8)) * 8) =
            reg[i];
      }
    }
    strix::barrier();
    if (kt + 1 < k_tiles) load(kt + 1);
    const int g = kt / (kRtGroup / kLyLargeKTile);
#pragma unroll
    for (int kk = 0; kk < kLyLargeKTile; kk += 16) {
      const uint4* bp = reinterpret_cast<const uint4*>(
          lds + (kARows + wave * 16 + (lane & 15)) * kLyLargeStride + kk);
      const bf16x16 bf = rt_frag(bp[0], bp[1]);
#pragma unroll
      for (int rt = 0; rt < 2; ++rt) {
        const uint4* ap =
            reinterpret_cast<const uint4*>(lds + (rt * 16 + (lane & 15)) * kLyLargeStride + kk);
        const bf16x16 af = rt_frag(ap[0], ap[1]);
        switch (g) {
          case 0: acc[0][rt] = wmma_bf16(af, bf, acc[0][rt]); break;
          case 1: acc[1][rt] = wmma_bf16(af, bf, acc[1][rt]); break;
          case 2: acc[2][rt] = wmma_bf16(af, bf, acc[2][rt]); break;
          default: acc[3][rt] = wmma_bf16(af, bf, acc[3][rt]); break;
        }
      }
    }
  }
  strix::barrier();

  float* logits = reinterpret_cast<float*>(lds);
  const bool short_last = (a.h % kRtGroup) != 0;
#pragma unroll
  for (int rt = 0; rt < 2; ++rt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float total = acc[0][rt][i];
      if (groups == 1 && short_last) total = total + 0.0f;
#pragma unroll
      for (int g = 1; g < kLyMaxGroups; ++g) {
        if (g < groups) {
          float p = acc[g][rt][i];
          if (g == groups - 1 && short_last) p = p + 0.0f;
          total = total + p;
        }
      }
      const int row = rt * 16 + 2 * i + (lane >> 4);
      const int ex = wave * 16 + (lane & 15);
      if (ex < a.e) logits[row * 128 + ex] = total;
    }
  }
  strix::barrier();

  const int lo = a.bounds ? a.bounds[0] : 0;
  const int hi = a.bounds ? a.bounds[1] : a.e;
  constexpr int kKeys = 128 / kWave;
  float bs[kKeys];
#pragma unroll
  for (int j = 0; j < kKeys; ++j) {
    const int ex = lane + kWave * j;
    bs[j] = ex < a.e ? a.bias[ex] : 0.f;
  }
  for (int r = wave; r < kLyLargeRows; r += kLyWaves) {
    const int tok = tok0 + r;
    if (tok >= a.t) break;
    int ids[kRtTopPad];
    float wts[kRtTopPad];
    raon_select_topk<kKeys>([&](int ex) { return logits[r * 128 + ex]; }, bs, a.e, a.topk,
                            a.route_scale, a.renormalize, ids, wts);
    const bool pad = PAD > 0 ? rt_padding<PAD>(a.padding, tok) : false;
    if (lane < a.topk) {
      int id = ids[0];
      float wt = wts[0];
#pragma unroll
      for (int k = 1; k < kRtTopPad; ++k) {
        if (lane == k) {
          id = ids[k];
          wt = wts[k];
        }
      }
      const int64_t slot = int64_t(tok) * a.topk + lane;
      a.weights_out[slot] = wt;
      const int local = (!pad && id >= lo && id < hi) ? id - lo : -1;
      a.slot_ids[slot] = local;
      a.slot_w[slot] = wt;
      if (local >= 0)
        atomicAdd(a.counts + local, 1);
      else
        a.src2dst[slot] = -1;
    }
  }
  if (a.x16 != nullptr) {
    const int vec = a.h / 8;
    for (int i = tid; i < kLyLargeRows * vec; i += kLyThreads) {
      const int r = i / vec, v = i % vec;
      if (tok0 + r < a.t) {
        *reinterpret_cast<uint4*>(a.x16 + int64_t(tok0 + r) * a.h + v * 8) =
            inkling::bf16x8_to_f16x8(
                *reinterpret_cast<const uint4*>(a.x + int64_t(tok0 + r) * a.ldx + v * 8));
      }
    }
  }

  inkling::release_block();
  if (tid == 0)
    last = inkling::atomic_add_agent(a.ws + inkling::kWsRouteLarge, 1) == int(gridDim.x) - 1;
  inkling::acquire_block();
  if (!last) return;

  // Reuse `lds` (43.5 KiB >= 3 * kMaxLocal ints) for prefix sums of `counts`.
  int* cnt_s = reinterpret_cast<int*>(lds);
  int* start_s = cnt_s + inkling::kMaxLocal;
  int* first_s = start_s + inkling::kMaxLocal;
  for (int i = tid; i < inkling::kMaxLocal; i += kLyThreads) {
    cnt_s[i] = i < a.num_local ? __hip_atomic_load(a.counts + i, __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_AGENT)
                               : 0;
  }
  strix::barrier();
  if (tid < kWave) {
    constexpr int kExPerLane = inkling::kMaxLocal / kWave;
    int my_tiles = 0, my_rows = 0;
#pragma unroll
    for (int j = 0; j < kExPerLane; ++j) {
      const int c = cnt_s[lane * kExPerLane + j];
      my_tiles += (c + a.tile - 1) / a.tile;
      my_rows += c;
    }
    int it = my_tiles, ir = my_rows;
#pragma unroll
    for (int d = 1; d < kWave; d <<= 1) {
      const int ot = __shfl_up(it, d, kWave), orr = __shfl_up(ir, d, kWave);
      if (lane >= d) {
        it += ot;
        ir += orr;
      }
    }
    int ta = it - my_tiles, ra = ir - my_rows;
#pragma unroll
    for (int j = 0; j < kExPerLane; ++j) {
      const int ex = lane * kExPerLane + j;
      const int c = cnt_s[ex];
      start_s[ex] = ta;
      first_s[ex] = ra;
      ta += (c + a.tile - 1) / a.tile;
      ra += c;
    }
    if (lane == kWave - 1) {
      a.tiles[2 * a.max_ctas] = it;
      a.tiles[2 * a.max_ctas + 1] = it * a.tile;
      a.tiles[2 * a.max_ctas + 2] = ir;
    }
  }
  strix::barrier();
  for (int ex = tid; ex < a.num_local; ex += kLyThreads) {
    const int t0 = start_s[ex], c = cnt_s[ex];
    const int end = t0 * a.tile + c;
    a.starts[ex] = t0 * a.tile;
    a.starts[inkling::kMaxLocal + ex] = first_s[ex];
    a.starts[2 * inkling::kMaxLocal + ex] = end;
    for (int j = t0; j * a.tile < end; ++j) {
      if (j < a.max_ctas) {
        a.tiles[j] = ex;
        a.tiles[a.max_ctas + j] = min((j + 1) * a.tile, end);
      }
    }
    a.counts[ex] = 0;
  }
  if (tid == 0) inkling::store_relaxed_agent(a.ws + inkling::kWsRouteLarge, 0);
}

// 8 waves per block (one expert per wave): loads each 256-slot chunk of
// slot_ids into LDS once, then each wave ranks its expert's slots by ballot.
__global__ __launch_bounds__(kLyThreads) void raon_layout_place_kernel(RouteLayoutArgs a) {
  __shared__ int s_ids[kLyThreads];
  __shared__ int any_active;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int ex = blockIdx.x * kLyWaves + wave;
  const bool valid_ex = ex < a.num_local;
  const int start = valid_ex ? a.starts[ex] : 0;
  const int first = valid_ex ? a.starts[inkling::kMaxLocal + ex] : 0;
  const int count = valid_ex ? (a.starts[2 * inkling::kMaxLocal + ex] - start) : 0;
  if (tid == 0) any_active = 0;
  strix::barrier();
  if (lane == 0 && count > 0) atomicOr(&any_active, 1);
  strix::barrier();
  if (!any_active) return;

  const int slots = a.t * a.topk;
  int running = 0;
  for (int base = 0; base < slots; base += kLyThreads) {
    const int i = base + tid;
    s_ids[tid] = i < slots ? a.slot_ids[i] : -2;
    strix::barrier();
    if (count > 0) {
#pragma unroll
      for (int sub = 0; sub < kLyWaves; ++sub) {
        const int j = sub * kWave + lane;
        const int id = s_ids[j];
        const bool mine = (id == ex);
        const uint32_t ball = static_cast<uint32_t>(__ballot(mine));
        if (mine) {
          const int rank = running + __popc(ball & ((1u << lane) - 1u));
          const int dst = start + rank;
          const int slot_idx = base + j;
          a.src2dst[slot_idx] = dst;
          a.gammas[dst] = a.slot_w[slot_idx];
          a.rows[first + rank] = dst;
          a.row_token[dst] = slot_idx / a.topk;
        }
        running += __popc(ball);
      }
    }
    strix::barrier();
  }
}

void ly_check_i32(const torch::Tensor& t, int64_t min_numel, const char* name) {
  TORCH_CHECK(t.scalar_type() == at::kInt && t.is_contiguous() && t.numel() >= min_numel, name,
              ": contiguous int32 with at least ", min_numel, " entries");
}

}  // namespace

void raon_route_layout(torch::Tensor& src2dst, torch::Tensor& gammas, torch::Tensor& rows,
                       torch::Tensor& tiles, torch::Tensor& row_token, torch::Tensor& weights_out,
                       torch::Tensor& ws, torch::Tensor& counts, const torch::Tensor& x,
                       const torch::Tensor& gate_weight, const torch::Tensor& bias,
                       const std::optional<torch::Tensor>& expert_bounds,
                       const std::optional<torch::Tensor>& padding,
                       const std::optional<torch::Tensor>& x16,
                       const std::optional<torch::Tensor>& partials, int64_t top_k,
                       double route_scale, bool renormalize, int64_t tile, int64_t max_ctas) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 &&
                  x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "x: bf16 [T, H] with 16-byte aligned rows");
  const int64_t T = x.size(0), H = x.size(1);
  TORCH_CHECK(gate_weight.scalar_type() == at::kBFloat16 && gate_weight.is_contiguous() &&
                  gate_weight.dim() == 2 && gate_weight.size(1) == H &&
                  reinterpret_cast<uintptr_t>(gate_weight.data_ptr()) % 16 == 0,
              "gate_weight: contiguous bf16 [E, H], 16-byte aligned");
  const int64_t E = gate_weight.size(0);
  TORCH_CHECK(top_k >= 1 && top_k <= kRtTopPad, "top_k: 1..8");
  TORCH_CHECK(E >= top_k && E <= kRtMaxExperts && H >= 16 && H % 16 == 0,
              "router: top_k <= E <= 256, H >= 16 and H % 16 == 0");
  TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.is_contiguous() && bias.numel() == E,
              "bias: fp32 [E]");
  const int64_t num_local = counts.numel();
  TORCH_CHECK(num_local >= 1 && num_local <= inkling::kMaxLocal,
              "counts: 1..256 local experts");
  const int32_t* bounds_ptr = nullptr;
  if (expert_bounds.has_value()) {
    ly_check_i32(*expert_bounds, 2, "expert_bounds");
    bounds_ptr = expert_bounds->data_ptr<int32_t>();
  } else {
    TORCH_CHECK(num_local == E, "counts.numel() must equal E when expert_bounds is None");
  }
  TORCH_CHECK(tile >= 1, "tile >= 1");
  TORCH_CHECK(max_ctas >= inkling::plan_max_ctas(T, top_k, num_local, tile),
              "max_ctas below the plan's");
  const int64_t rows_n = tile * max_ctas;
  ly_check_i32(src2dst, T * top_k, "src2dst");
  ly_check_i32(rows, T * top_k, "rows");
  ly_check_i32(tiles, 2 * max_ctas + 3, "tiles");
  ly_check_i32(row_token, rows_n, "row_token");
  ly_check_i32(ws, inkling::kWsInts, "ws");
  ly_check_i32(counts, num_local, "counts");
  TORCH_CHECK(gammas.scalar_type() == at::kFloat && gammas.is_contiguous() &&
                  gammas.numel() >= rows_n,
              "gammas: contiguous fp32 [rows]");
  TORCH_CHECK(weights_out.scalar_type() == at::kFloat && weights_out.is_contiguous() &&
                  weights_out.numel() >= T * top_k,
              "weights_out: contiguous fp32 [T * top_k]");

  int pad_bytes = 0;
  const void* pad_ptr = nullptr;
  if (padding.has_value()) {
    const auto& p = *padding;
    TORCH_CHECK(p.is_contiguous() && p.numel() >= T && !p.is_floating_point(),
                "padding: contiguous integer / bool [>= T]");
    pad_bytes = int(p.element_size());
    TORCH_CHECK(pad_bytes == 1 || pad_bytes == 4 || pad_bytes == 8, "padding: 1, 4 or 8 bytes");
    pad_ptr = p.data_ptr();
  }
  uint16_t* x16_ptr = nullptr;
  if (x16.has_value()) {
    TORCH_CHECK(x16->scalar_type() == at::kHalf && x16->is_contiguous() && x16->numel() >= T * H,
                "x16: contiguous fp16 [T, H]");
    x16_ptr = reinterpret_cast<uint16_t*>(x16->data_ptr());
  }

  const c10::cuda::OptionalCUDAGuard guard(device_of(x));
  if (T == 0) {
    tiles.narrow(0, 2 * max_ctas, 3).zero_();
    return;
  }
  auto stream = at::hip::getCurrentHIPStream();

  if (T <= inkling::kSmallMaxTokens) {
    const int64_t groups = (H + kRtGroup - 1) / kRtGroup;
    const int64_t row_tiles = (T + 15) / 16, tpad = row_tiles * 16;
    const int64_t n_tiles = (E + 15) / 16;
    torch::Tensor part;
    if (partials.has_value()) {
      TORCH_CHECK(partials->scalar_type() == at::kFloat && partials->is_contiguous() &&
                      partials->numel() >= groups * tpad * E,
                  "partials: fp32 with >= raon_route_partials(T, H, E) elements");
      part = *partials;
    } else {
      part = torch::empty({groups, tpad, E}, x.options().dtype(at::kFloat));
    }
    RouteLayoutArgs a{reinterpret_cast<const uint16_t*>(x.data_ptr()),
                      reinterpret_cast<const uint16_t*>(gate_weight.data_ptr()),
                      bias.data_ptr<float>(),
                      bounds_ptr,
                      pad_ptr,
                      x16_ptr,
                      part.data_ptr<float>(),
                      ws.data_ptr<int>(),
                      counts.data_ptr<int32_t>(),
                      nullptr,
                      nullptr,
                      nullptr,
                      src2dst.data_ptr<int32_t>(),
                      gammas.data_ptr<float>(),
                      rows.data_ptr<int32_t>(),
                      tiles.data_ptr<int32_t>(),
                      row_token.data_ptr<int32_t>(),
                      weights_out.data_ptr<float>(),
                      x.stride(0),
                      float(route_scale),
                      renormalize,
                      int(T),
                      int(tpad),
                      int(E),
                      int(H),
                      int(groups),
                      int(n_tiles),
                      int(row_tiles),
                      int(top_k),
                      int(num_local),
                      int(tile),
                      int(max_ctas)};
    const int items = int(n_tiles * groups * row_tiles);
    switch (pad_bytes) {
      case 1: hipLaunchKernelGGL((raon_layout_small_kernel<1>), dim3(items), dim3(kLyThreads), 0, stream, a); break;
      case 4: hipLaunchKernelGGL((raon_layout_small_kernel<4>), dim3(items), dim3(kLyThreads), 0, stream, a); break;
      case 8: hipLaunchKernelGGL((raon_layout_small_kernel<8>), dim3(items), dim3(kLyThreads), 0, stream, a); break;
      default: hipLaunchKernelGGL((raon_layout_small_kernel<0>), dim3(items), dim3(kLyThreads), 0, stream, a); break;
    }
    return;
  }

  TORCH_CHECK(E <= 128, "raon_route_layout: T > 64 supports E <= 128");
  TORCH_CHECK(H <= kLyMaxGroups * kRtGroup,
              "raon_route_layout: T > 64 supports H <= 4096, got ", H);
  auto scratch = torch::empty({T * top_k * 2 + 3 * inkling::kMaxLocal}, x.options().dtype(at::kInt));
  int32_t* sp = scratch.data_ptr<int32_t>();
  RouteLayoutArgs a{reinterpret_cast<const uint16_t*>(x.data_ptr()),
                    reinterpret_cast<const uint16_t*>(gate_weight.data_ptr()),
                    bias.data_ptr<float>(),
                    bounds_ptr,
                    pad_ptr,
                    x16_ptr,
                    nullptr,
                    ws.data_ptr<int>(),
                    counts.data_ptr<int32_t>(),
                    sp,
                    reinterpret_cast<float*>(sp + T * top_k),
                    sp + 2 * T * top_k,
                    src2dst.data_ptr<int32_t>(),
                    gammas.data_ptr<float>(),
                    rows.data_ptr<int32_t>(),
                    tiles.data_ptr<int32_t>(),
                    row_token.data_ptr<int32_t>(),
                    weights_out.data_ptr<float>(),
                    x.stride(0),
                    float(route_scale),
                    renormalize,
                    int(T),
                    0,
                    int(E),
                    int(H),
                    int((H + kRtGroup - 1) / kRtGroup),
                    0,
                    0,
                    int(top_k),
                    int(num_local),
                    int(tile),
                    int(max_ctas)};
  const int sel_blocks = int((T + kLyLargeRows - 1) / kLyLargeRows);
  switch (pad_bytes) {
    case 1: hipLaunchKernelGGL((raon_layout_select_kernel<1>), dim3(sel_blocks), dim3(kLyThreads), 0, stream, a); break;
    case 4: hipLaunchKernelGGL((raon_layout_select_kernel<4>), dim3(sel_blocks), dim3(kLyThreads), 0, stream, a); break;
    case 8: hipLaunchKernelGGL((raon_layout_select_kernel<8>), dim3(sel_blocks), dim3(kLyThreads), 0, stream, a); break;
    default: hipLaunchKernelGGL((raon_layout_select_kernel<0>), dim3(sel_blocks), dim3(kLyThreads), 0, stream, a); break;
  }
  const int place_blocks = int((num_local + kLyWaves - 1) / kLyWaves);
  hipLaunchKernelGGL(raon_layout_place_kernel, dim3(place_blocks), dim3(kLyThreads), 0, stream, a);
}

}  // namespace strix
