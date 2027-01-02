// SPDX-License-Identifier: GPL-3.0-only
// The bf16 and int4 (compressed-tensors WNA16) expert paths of the MoE plugin:
// the per-forward routing and the kernel calls of
// python/strix_vllm/moe_bf16.py (StrixTritonExperts.apply) and moe_wna16.py
// (StrixTritonWNA16Experts.apply, _apply_w4a8, _w4a8_ok, _w4_decode_ok),
// ported line by line (tests/legacy/moe.py holds the frozen original;
// tests/test_dispatch_moe_bf16_wna16.py compares the two).
//
// What stays in Python (the experts classes): the gates on vLLM attributes
// (quant_config, LoRA, bias, zero points, block_shape, the activation enum,
// the clamp limit), the fallback to vLLM's `parent.apply`, the
// `warning_once` text, moe_align_block_size, _resize_cache and moe_sum. Each
// forward is then
//
//   route, bm, bn, why = moe_*_plan(...)      which kernels, which tile
//   moe_align_block_size / _resize_cache       (vLLM, Python)
//   moe_*_run(cache2, cache3, ...)             both expert GEMMs
//   moe_sum                                    (vLLM, Python)
//
// The plans call the shared policies (tile tables, the measured floor, the
// decode checks) through strix::moe::call::* and this family's own gates
// (moe_w4a8_ok, moe_w4_decode_ok) through the dispatcher, and the runs call
// the kernels through OpHandle: a hot-A/B override of any of them at the
// dispatcher (bench/model/hot_candidates/_override.py) reaches this code.
//
// bf16 (moe_gemm_bf16, both GEMMs, the gate nonlinearity, SiLU or gemma-4's
// GELU-tanh, fused into the w13 epilogue): at bandwidth up to ~1k tokens,
// ~30 TFLOPS at prefill sizes; shapes the tile table was not tuned for go
// back to Triton where it wins (moe_min_rows_ok). Cascade's architecture-gated
// RELU2_NO_MUL route instead keeps full-width outputs and uses square(relu(C))
// in the w13 epilogue; the direct moe_decode mode "bf16" path is opt-in.
//
// WNA16 (symmetric uint4, group 32/64/128, 16- or 32-bit scales, no zero
// point; gemma-4-26B AWQ, Qwen3.8-Flash-Next AWQ), in this order:
//   - moe_w4a16_decode (architecture-gated): moe_decode mode "w4" for both
//     GEMMs, up to STRIX_MOE_W4_DECODE_MAX_TOKENS tokens at the shapes of the
//     kernel table, routed from topk_ids (moe_common.h's decode_pair);
//   - moe_w4a8 (prefill, architecture-gated): int8 activations per (row,
//     128-element group) on the iu8 WMMA (moe_act_quant_i8 + moe_gemm_w4a8),
//     from STRIX_MOE_W4A8_MIN_TOKENS tokens, group 128; both GEMMs in one
//     op, moe_w4a8_pair, where its gate (pair_ok) passes;
//   - moe_gemm_w4a16 otherwise.
//
// Ops (torch.ops.strix):
//   moe_bf16_plan(x, w1, w2, topk_ids, activation="silu") -> (route, bm, bn, why)
//   moe_bf16_run(cache2!, cache3!, x, w1, w2, sorted_ids, expert_ids,
//                num_post, topk_weights, top_k, bm, bn, act, rw_on_input)
//   moe_wna16_plan(x, w1, w2, s1?, s2?, topk_ids, group, act, w4a8_on,
//                  w4_decode_on, gates_ok) -> (route, bm, bn, why)
//   moe_wna16_run(cache2!, cache3!, x, w1, w2, s1, s2, sorted_ids?,
//                 expert_ids?, num_post?, topk_weights, topk_ids, route, bm,
//                 bn, group, act, rw_on_input)
//   moe_w4a8_ok(tokens, group, n, k) -> bool
//   moe_w4_decode_ok(tokens, group, act, x, w1, w2, s1, s2) -> bool
// Routes are strix._C.MOE_BF16_* / MOE_WNA16_*.
#include <pybind11/pybind11.h>
#include <torch/library.h>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "dispatch/common.h"
#include "dispatch/moe_common.h"
#include "dispatch/pymodule.h"
#include "registry/registry.h"

namespace strix::moe_bf16_wna16 {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;
using Plan = std::tuple<int64_t, int64_t, int64_t, std::string>;

// ---- routes ------------------------------------------------------------------
//
// kTriton: a capability check failed (vLLM's TritonExperts runs; `why` names
// the failed tensor checks). kFloor: the shape is below the measured floor
// (moe_min_rows_ok; a performance gate, no warning). The rest run here.
enum Bf16Route : int64_t { kBf16Triton = 0, kBf16Floor = 1, kBf16Gemm = 2 };
enum Wna16Route : int64_t {
  kWna16Triton = 0,
  kWna16Floor = 1,
  kWna16W4a16 = 2,
  kWna16W4Decode = 3,
  kWna16W4a8 = 4,
};
enum U8W8a16Route : int64_t {
  kU8W8a16Triton = 0,
  kU8W8a16Decode = 1,
  kU8W8a16Gemm = 2,
};
constexpr const char* kFloorWhy = "min_rows";

// ---- kernels and policies through the dispatcher -------------------------------

// The C++ signatures of the kernels registered in csrc/torch_ops.cpp
// (typed<>() compares them).
using MoeGemmFn = void(Tensor&, CT, CT, CT, CT, CT, COT, int64_t, int64_t, int64_t, bool,
                       c10::string_view);
using MoeGemmW4a16Fn = void(Tensor&, CT, CT, CT, CT, CT, CT, COT, int64_t, int64_t, int64_t,
                            bool, c10::string_view, int64_t);
using MoeGemmW4a8Fn = void(Tensor&, CT, CT, CT, CT, CT, CT, CT, COT, int64_t, int64_t, int64_t,
                           bool, c10::string_view);
const OpHandle<MoeGemmFn> kMoeGemmBf16{"strix::moe_gemm_bf16"};
const OpHandle<MoeGemmW4a16Fn> kMoeGemmW4a16{"strix::moe_gemm_w4a16"};
const OpHandle<MoeGemmW4a16Fn> kMoeGemmW4a16Lut16{"strix::moe_gemm_w4a16_lut16"};
const OpHandle<MoeGemmW4a16Fn> kMoeGemmU8W8a16{"strix::moe_gemm_u8_w8a16"};
const OpHandle<MoeGemmW4a8Fn> kMoeGemmW4a8{"strix::moe_gemm_w4a8"};
const OpHandle<void(CT, Tensor&, Tensor&)> kActQuantI8{"strix::moe_act_quant_i8"};
const OpHandle<void(CT, Tensor&)> kHadamard128{"strix::hadamard128"};
const OpHandle<void(Tensor&, CT, CT, COT, CT, COT, int64_t, c10::string_view, c10::string_view)>
    kMoeDecode{"strix::moe_decode"};
using MoeW4a8PairFn = void(Tensor&, Tensor&, CT, CT, CT, CT, CT, CT, CT, CT, COT, int64_t,
                           int64_t, int64_t, c10::string_view, bool);
const OpHandle<MoeW4a8PairFn> kMoeW4a8Pair{"strix::moe_w4a8_pair"};
// This family's gates, as ops so that a candidate can override them.
const OpHandle<bool(int64_t, int64_t, int64_t, int64_t)> kW4a8Ok{"strix::moe_w4a8_ok"};
const OpHandle<bool(int64_t, int64_t, c10::string_view, CT, CT, CT, CT, CT)> kW4DecodeOk{
    "strix::moe_w4_decode_ok"};

// ---- the gates ------------------------------------------------------------------

// _w4a8_ok. moe_gemm_w4a8 (int8 activations): 1.34x (w13) / 1.19x (w2) over
// moe_gemm_w4a16 at 16k tokens of Qwen3.8-Flash-Next, quantization included;
// measured there only, so architecture-gated (the caller's w4a8_on).
// STRIX_DISABLE=moe_w4a8 is read per call; the floor is moe_init()'s.
bool w4a8_ok(int64_t tokens, int64_t group, int64_t n, int64_t k) {
  return !env::disabled("moe_w4a8") && tokens >= moe::env().w4a8_min_tokens && group == 128 &&
         n % 128 == 0 && k % 128 == 0;
}

// _w4_decode_ok: moe_decode "w4" for both GEMMs: size cap, kernel table,
// layout (the streaming kernel reads contiguous weight and 16-bit scale
// rows). STRIX_DISABLE=moe_w4a16_decode is read per call, the cap is
// moe_init()'s.
bool w4_decode_ok(int64_t tokens, int64_t group, c10::string_view activation, CT x, CT w1, CT w2,
                  CT s1, CT s2) {
  if (env::disabled("moe_w4a16_decode") ||
      !(0 < tokens && tokens <= moe::env().w4_decode_max_tokens))
    return false;
  if (!op_registered("strix::moe_decode")) return false;
  const int64_t n1 = w1.size(1), k1 = w1.size(2) * 2;
  const int64_t n2 = w2.size(1), k2 = w2.size(2) * 2;
  bool scales_ok = true;
  for (const Tensor* s : {&s1, &s2}) {
    scales_ok = s->dim() == 3 &&
                (s->scalar_type() == at::kBFloat16 || s->scalar_type() == at::kHalf) &&
                s->stride(2) == 1 && s->stride(1) == s->size(2) && s->stride(0) % 2 == 0 &&
                reinterpret_cast<uintptr_t>(s->data_ptr()) % 4 == 0;
    if (!scales_ok) break;
  }
  const bool rows_ok = w1.stride(1) == w1.size(2) && w2.stride(1) == w2.size(2);
  return scales_ok && rows_ok &&
         moe::call::w4_decode_geometry(true, group, activation, tokens, n1, k1) &&
         moe::call::w4_decode_geometry(false, group, activation, tokens, n2, k2) &&
         moe::call::decode_aligned(x, w1, w2);
}

// ---- bf16 -----------------------------------------------------------------------

// StrixTritonExperts._strix_ok's tensor checks (in its order, first failure
// named), the floor, then the tile.
bool relu2_registry_ok(std::string_view op, c10::string_view activation, int64_t tokens,
                       int64_t n, int64_t k) {
  registry::Geometry g;
  g.emplace_back("silu_mul", registry::Value::boolean(false));
  g.emplace_back("dtype", registry::Value::str("bf16"));
  g.emplace_back("weight_dtype", registry::Value::str("bf16"));
  g.emplace_back("quant", registry::Value::str("none"));
  g.emplace_back("activation", registry::Value::str(std::string(activation)));
  g.emplace_back("tokens", registry::Value::integer(tokens));
  g.emplace_back("n", registry::Value::integer(n));
  g.emplace_back("k", registry::Value::integer(k));
  return registry::select(op, g) != nullptr;
}

Plan bf16_plan(CT x, CT w1, CT w2, CT topk_ids, c10::string_view activation) {
  if (activation == "relu2_no_mul") {
    // Cascade's non-gated experts have one full-width projection per expert:
    // w13 [E, I, H] -> ReLU² [E, I], then w2 [E, H, I]. Keep this route
    // separate from the gated [gate; up] shape rules. BN=64 divides both the
    // Cascade I=1856 and H=2688 widths (BN=128 would not divide I).
    if (x.dim() != 2 || w1.dim() != 3 || w2.dim() != 3 || topk_ids.dim() != 2)
      return {kBf16Triton, 0, 0, "relu2_ranks"};
    if (x.scalar_type() != at::kBFloat16 || w1.scalar_type() != at::kBFloat16 ||
        w2.scalar_type() != at::kBFloat16)
      return {kBf16Triton, 0, 0, "relu2_dtype"};
    const int64_t tokens = x.size(0);
    if (tokens <= 0 || topk_ids.size(0) != tokens || topk_ids.size(1) <= 0 ||
        w1.size(0) != w2.size(0) || x.size(1) != w1.size(2) ||
        w2.size(2) != w1.size(1))
      return {kBf16Triton, 0, 0, "relu2_shape"};
    if (w1.size(1) % 64 != 0 || w2.size(1) % 64 != 0 || w1.size(2) % 64 != 0 ||
        w2.size(2) % 64 != 0)
      return {kBf16Triton, 0, 0, "relu2_alignment"};
    if (x.stride(1) != 1 || w1.stride(2) != 1 || w2.stride(2) != 1 ||
        x.stride(0) % 8 != 0 || w1.stride(1) % 8 != 0 || w1.stride(0) % 8 != 0 ||
        w2.stride(1) % 8 != 0 || w2.stride(0) % 8 != 0)
      return {kBf16Triton, 0, 0, "relu2_strides"};
    if ((x.size(0) * x.stride(0) + 64) * 2 >= (int64_t(1) << 32) ||
        (w1.size(1) * w1.stride(1) + 64) * 2 >= (int64_t(1) << 32) ||
        (w2.size(1) * w2.stride(1) + 64) * 2 >= (int64_t(1) << 32))
      return {kBf16Triton, 0, 0, "relu2_4gib"};
    if (!relu2_registry_ok("moe_gemm", "relu2_no_mul", tokens, w1.size(1), w1.size(2)) ||
        !relu2_registry_ok("moe_gemm", "none", tokens, w2.size(1), w2.size(2)))
      return {kBf16Triton, 0, 0, "relu2_geometry"};
    const int64_t bm = tokens <= 1024 ? 64 : 128;
    return {kBf16Gemm, bm, 64, ""};
  }
  if (activation != "silu" && activation != "gelu_tanh")
    return {kBf16Triton, 0, 0, "activation"};
  const char* bad = nullptr;
  if (x.dim() != 2)
    bad = "2d";
  else if (x.scalar_type() != at::kBFloat16)
    bad = "act_dtype";
  else if (w1.scalar_type() != at::kBFloat16)
    bad = "w1_dtype";
  else if (w2.scalar_type() != at::kBFloat16)
    bad = "w2_dtype";
  else if (w1.size(2) % 32 != 0)
    bad = "w13_k32";
  else if (w2.size(2) % 32 != 0)
    bad = "w2_k32";
  else if (w1.size(1) % 128 != 0)
    bad = "w13_n128";
  else if (w2.size(1) % 128 != 0)
    bad = "w2_n128";
  else if (w1.size(2) % 64 != 0)
    bad = "w13_k64";
  else if (w2.size(2) % 64 != 0)
    bad = "w2_k64";
  if (bad) return {kBf16Triton, 0, 0, bad};
  // A performance gate, not a capability one: shapes the tile table was not
  // tuned for go back to Triton in the range where it wins.
  const int64_t num_tokens = x.size(0);
  if (!(moe::call::min_rows_ok(num_tokens, w1.size(1), w1.size(2)) &&
        moe::call::min_rows_ok(num_tokens * topk_ids.size(1), w2.size(1), w2.size(2))))
    return {kBf16Floor, 0, 0, kFloorWhy};
  // vLLM's moe_problem_size (E, M, top_k), with its asserts.
  TORCH_CHECK(w1.dim() == 3 && w2.dim() == 3, "moe_bf16_plan: w1 and w2 must be 3-D");
  TORCH_CHECK(topk_ids.size(0) == x.size(0), "moe_bf16_plan: ", topk_ids.size(0),
              " != ", x.size(0));
  TORCH_CHECK(topk_ids.dim() == 2, "moe_bf16_plan: topk_ids must be 2-D");
  const moe::Blocks b = moe::call::bf16_blocks(num_tokens, topk_ids.size(1), w1.size(0));
  return {kBf16Gemm, b.bm, b.bn, ""};
}

// The two moe_gemm_bf16 calls: w13 with its epilogue fused into cache2, then
// w2 with the routing weights (none when they were applied to the input) into
// cache3 [slots, K]. Gated activations write [slots, n / 2]; non-gated ReLU²
// writes the full [slots, n] activation expected by w2.
void bf16_run(CT cache2_in, CT cache3_in, CT x, CT w1, CT w2, CT sorted_ids, CT expert_ids,
              CT num_post, CT topk_weights, int64_t top_k, int64_t bm, int64_t bn,
              c10::string_view act, bool rw_on_input, bool w2_only = false) {
  Tensor cache2 = cache2_in;
  Tensor cache3 = cache3_in;
  const bool relu2 = act == "relu2_no_mul";
  if (!w2_only) {
    kMoeGemmBf16(cache2, x, w1, sorted_ids, expert_ids, num_post, std::nullopt, top_k, bm, bn,
                 !relu2, relu2 ? "relu2_no_mul" : act);
  }
  std::optional<Tensor> weights;
  if (!rw_on_input) weights = topk_weights.reshape(-1).to(at::kFloat);
  const int64_t bn2 = (relu2 && bm == 128 && w2.size(1) % 128 == 0) ? 128 : bn;
  kMoeGemmBf16(cache3, cache2, w2, sorted_ids, expert_ids, num_post, weights, 1, bm, bn2, false,
               relu2 ? "none" : "silu");
}

// ---- WNA16 ------------------------------------------------------------------------

bool scale_dtype_ok(const Tensor& s) {
  const auto t = s.scalar_type();
  return t == at::kBFloat16 || t == at::kHalf || t == at::kFloat;
}

// StrixTritonWNA16Experts._strix_ok's tensor checks (every one evaluated, the
// failed ones named in its order), then, when they and the caller's vLLM
// gates (gates_ok) pass: the floor, the w4 decode route, the w4a8 route, the
// w4a16 tile. `group` is int(block_shape[1]) (the caller's gate checked it).
Plan wna16_plan(CT x, CT w1, CT w2, COT s1, COT s2, CT topk_ids, int64_t group,
                c10::string_view act, bool w4a8_on, bool w4_decode_on, bool gates_ok,
                bool hadamard128, bool lut16) {
  const std::pair<const char*, bool> checks[] = {
      {"2d", x.dim() == 2},
      {"act_dtype", x.scalar_type() == at::kBFloat16},
      {"w1_uint8", w1.scalar_type() == at::kByte},
      {"w2_uint8", w2.scalar_type() == at::kByte},
      {"scales", s1.has_value() && s2.has_value() && scale_dtype_ok(*s1) && scale_dtype_ok(*s2)},
      {"w13_row", w1.size(2) % 8 == 0},
      {"w2_row", w2.size(2) % 8 == 0},
      {"h128_k13", !hadamard128 || (x.dim() >= 2 && x.size(1) % 128 == 0)},
      {"h128_inter", !hadamard128 || (w1.dim() >= 2 && (w1.size(1) / 2) % 128 == 0)},
  };
  std::string why;
  for (const auto& [name, ok] : checks) {
    if (ok) continue;
    if (!why.empty()) why += ", ";
    why += name;
  }
  if (!why.empty() || !gates_ok) return {kWna16Triton, 0, 0, why};
  const int64_t num_tokens = x.size(0);
  const int64_t top_k = topk_ids.size(1);
  if (w4_decode_on && (!lut16 || group == 32 || group == 16) &&
      kW4DecodeOk(num_tokens, group, act, x, w1, w2, *s1, *s2))
    return {kWna16W4Decode, 0, 0, ""};
  // Logical (n, k) is what the floor is keyed on; the weights hold K/2 bytes
  // per row. Same floor as the bf16 path. Rotated / LUT16 checkpoints cannot
  // fall back to Triton (which expects unrotated uniform uint4 weights).
  if (!hadamard128 && !lut16 &&
      !(moe::call::min_rows_ok(num_tokens, w1.size(1), w1.size(2) * 2) &&
        moe::call::min_rows_ok(num_tokens * top_k, w2.size(1), w2.size(2) * 2)))
    return {kWna16Floor, 0, 0, kFloorWhy};
  const int64_t n = w1.size(1), k = w2.size(1);
  if (w4a8_on && !hadamard128 && !lut16 && kW4a8Ok(num_tokens, group, n, k)) {
    const moe::Blocks b = moe::call::w4a8_blocks();
    return {kWna16W4a8, b.bm, b.bn, ""};
  }
  const moe::Blocks b = moe::call::wna16_blocks(num_tokens, n, w1.size(2) * 2);
  return {kWna16W4a16, b.bm, b.bn, ""};
}

// moe_w4a8_pair's reach: 64x256, 64x128 or 128x128 tiles (w13 uses BM x 256 so its
// epilogue quantizes one 128-output group per block; w2 uses BM x BN), hidden
// and intermediate % 256 (K steps go in pairs), 16-byte aligned rows and
// buffers, bf16/fp16 scales of one dtype, contiguous caches.
// STRIX_DISABLE=moe_w4a8_pair (per call) keeps the four-launch route.
bool pair_ok(CT x, CT w1, CT w2, CT s1, CT s2, CT cache2, CT cache3, int64_t bm, int64_t bn) {
  if (env::disabled("moe_w4a8_pair") ||
      !((bm == 64 && (bn == 256 || bn == 128)) || (bm == 128 && bn == 128)))
    return false;
  auto al16 = [](const Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; };
  auto rows16 = [&](const Tensor& w) {
    return w.stride(2) == 1 && w.stride(1) % 16 == 0 && w.stride(0) % 16 == 0 && al16(w);
  };
  auto sdt = [](const Tensor& s) {
    return s.scalar_type() == at::kBFloat16 || s.scalar_type() == at::kHalf;
  };
  return x.size(1) % 256 == 0 && w1.size(1) % 256 == 0 && w2.size(2) * 2 % 256 == 0 &&
         x.stride(1) == 1 && x.stride(0) % 8 == 0 && al16(x) && rows16(w1) && rows16(w2) &&
         sdt(s1) && s1.scalar_type() == s2.scalar_type() && s1.stride(2) == 1 &&
         s2.stride(2) == 1 && cache2.is_contiguous() && al16(cache2) && cache3.stride(1) == 1 &&
         cache3.stride(0) % 8 == 0 && al16(cache3) && op_registered("strix::moe_w4a8_pair");
}

// _act_quant_i8: int8 activations per (row, 128-element group).
std::pair<Tensor, Tensor> act_quant_i8(const Tensor& x) {
  Tensor q = at::empty(x.sizes(), at::TensorOptions().dtype(at::kChar).device(x.device()));
  Tensor sa = at::empty({x.size(0), x.size(1) / 128},
                        at::TensorOptions().dtype(at::kFloat).device(x.device()));
  kActQuantI8(x, q, sa);
  return {q, sa};
}

const Tensor& need(COT t, const char* name) {
  TORCH_CHECK_VALUE(t.has_value(), "moe_wna16_run: ", name, " is required for this route");
  return *t;
}

// The kernel calls of the route the plan chose: w13 into cache2 [slots,
// n / 2], w2 into cache3 [slots, K] (the routing weights on w2 unless they
// were applied to the input). With reduce_out=true (moe_w4a8_pair only),
// cache3 is the final [T, K] bf16 output tensor and w2 reduces across top_k
// directly in fp32 via atomicAdd, replacing vLLM's moe_sum.
void wna16_run(CT cache2_in, CT cache3_in, CT x, CT w1, CT w2, CT s1, CT s2, COT sorted_ids,
               COT expert_ids, COT num_post, CT topk_weights, CT topk_ids, int64_t route,
               int64_t bm, int64_t bn, int64_t group, c10::string_view act, bool rw_on_input,
               bool reduce_out, bool hadamard128, bool lut16, bool w2_only, bool x_prerotated) {
  if (route == kWna16W4Decode) {
    TORCH_CHECK_VALUE(!reduce_out, "moe_wna16_run: reduce_out requires the moe_w4a8_pair route");
    TORCH_CHECK_VALUE(!w2_only, "moe_wna16_run: w2_only requires the w4a16 or w4a8 route");
    if (lut16 && hadamard128 && !x_prerotated && x.size(0) == 1) {
      // Single-token decode: fused in-register H128 activation staging inside
      // moe_w4_stream_kernel eliminates both hadamard128 launches and roundtrips.
      // At T >= 2, standalone hadamard128 (once on T rows) + w4_lut16 avoids
      // redundant per-(N-block, expert) H128 work and runs 1.4-1.65x faster.
      moe::call::decode_pair(cache2_in, cache3_in, x, w1, w2, s1, s2, topk_weights, topk_ids, act,
                             rw_on_input, "w4_lut16_h128");
      return;
    }
    const c10::string_view mode = lut16 ? "w4_lut16" : "w4";
    if (!hadamard128) {
      moe::call::decode_pair(cache2_in, cache3_in, x, w1, w2, s1, s2, topk_weights, topk_ids, act,
                             rw_on_input, mode);
      return;
    }
    TORCH_CHECK_VALUE(topk_ids.dim() == 2, "moe_wna16_run: topk_ids must be [tokens, top_k]");
    const int64_t top_k = topk_ids.size(1);
    Tensor ids = topk_ids;
    if (ids.scalar_type() != at::kInt || !ids.is_contiguous()) ids = ids.to(at::kInt).contiguous();
    Tensor x_rot = x;
    if (!x_prerotated) {
      x_rot = at::empty_like(x);
      kHadamard128(x, x_rot);
    }
    Tensor cache2 = cache2_in;
    kMoeDecode(cache2, x_rot, w1, s1, ids, std::nullopt, top_k, mode, act);
    kHadamard128(cache2, cache2);
    std::optional<Tensor> weights;
    if (!rw_on_input) weights = topk_weights.reshape(-1).to(at::kFloat).contiguous();
    Tensor cache3 = cache3_in;
    kMoeDecode(cache3, cache2, w2, s2, ids, weights, 1, mode, "none");
    return;
  }
  TORCH_CHECK_VALUE(route == kWna16W4a16 || route == kWna16W4a8, "moe_wna16_run: route ", route,
                    " runs no strix kernel");
  TORCH_CHECK_VALUE(!(hadamard128 || lut16) || route != kWna16W4a8,
                    "moe_wna16_run: w4a8 route does not support hadamard128 or lut16");
  const Tensor& srt = need(sorted_ids, "sorted_ids");
  const Tensor& eid = need(expert_ids, "expert_ids");
  const Tensor& npost = need(num_post, "num_post");
  const int64_t top_k = topk_ids.size(1);
  Tensor cache2 = cache2_in;
  Tensor cache3 = cache3_in;
  if (w2_only) {
    TORCH_CHECK_VALUE(!reduce_out, "moe_wna16_run: w2_only does not support reduce_out");
    std::optional<Tensor> weights;
    if (!rw_on_input) weights = topk_weights.reshape(-1).to(at::kFloat);
    if (route == kWna16W4a8) {
      auto [qa2, sa2] = act_quant_i8(cache2);
      kMoeGemmW4a8(cache3, qa2, sa2, w2, s2, srt, eid, npost, weights, 1, bm, bn, false, "silu");
      return;
    }
    if (hadamard128) kHadamard128(cache2, cache2);
    const auto& gemm = lut16 ? kMoeGemmW4a16Lut16 : kMoeGemmW4a16;
    gemm(cache3, cache2, w2, s2, srt, eid, npost, weights, 1, bm, bn, false, "silu", group);
    return;
  }
  if (reduce_out) {
    TORCH_CHECK_VALUE(route == kWna16W4a8 && pair_ok(x, w1, w2, s1, s2, cache2, cache3, bm, bn),
                      "moe_wna16_run: reduce_out requires the moe_w4a8_pair route");
    std::optional<Tensor> weights;
    if (!rw_on_input) weights = topk_weights.reshape(-1).to(at::kFloat);
    kMoeW4a8Pair(cache2, cache3, x, w1, w2, s1, s2, srt, eid, npost, weights, top_k, bm, bn, act,
                 true);
    return;
  }
  if (route == kWna16W4a8 && pair_ok(x, w1, w2, s1, s2, cache2, cache3, bm, bn)) {
    // Both GEMMs in moe_w4a8_pair (csrc/moe/moe_w4a8_pair.hip): the same
    // bits as the four launches below, the w2 input quantized in w13's
    // epilogue.
    std::optional<Tensor> weights;
    if (!rw_on_input) weights = topk_weights.reshape(-1).to(at::kFloat);
    kMoeW4a8Pair(cache2, cache3, x, w1, w2, s1, s2, srt, eid, npost, weights, top_k, bm, bn, act,
                 false);
    return;
  }
  if (route == kWna16W4a8) {
    // Prefill: int8 activations (per row and 128-element group) on the iu8
    // WMMA, see csrc/moe/moe_gemm_w4a8.hip.
    auto [qa, sa] = act_quant_i8(x);
    kMoeGemmW4a8(cache2, qa, sa, w1, s1, srt, eid, npost, std::nullopt, top_k, bm, bn, true, act);
    auto [qa2, sa2] = act_quant_i8(cache2);
    std::optional<Tensor> weights;
    if (!rw_on_input) weights = topk_weights.reshape(-1).to(at::kFloat);
    kMoeGemmW4a8(cache3, qa2, sa2, w2, s2, srt, eid, npost, weights, 1, bm, bn, false, "silu");
    return;
  }
  Tensor a_in = x;
  if (hadamard128 && !x_prerotated) {
    a_in = at::empty_like(x);
    kHadamard128(x, a_in);
  }
  const auto& gemm = lut16 ? kMoeGemmW4a16Lut16 : kMoeGemmW4a16;
  gemm(cache2, a_in, w1, s1, srt, eid, npost, std::nullopt, top_k, bm, bn, true, act, group);
  if (hadamard128) kHadamard128(cache2, cache2);
  std::optional<Tensor> weights;
  if (!rw_on_input) weights = topk_weights.reshape(-1).to(at::kFloat);
  gemm(cache3, cache2, w2, s2, srt, eid, npost, weights, 1, bm, bn, false, "silu", group);
}

// ---- compressed-tensors W8A16 (excess-128 uint8, per-group scales) -------------

// StrixTritonWNA16Experts when quant_config.use_int8_w8a16 is True (e.g.
// GSQ-RCO v4 W8A16-g128/g64 layers on LFM2.5-24B, Agent-Venus, Flash-Next,
// Gemma-4, Flint, etc.). Routes <= 16 tokens to moe_decode("u8_w8a16") and
// larger batches to moe_gemm_u8_w8a16 (V2 live-row-skipping BF16 WMMA).
Plan u8_w8a16_plan(CT x, CT w1, CT w2, COT s1, COT s2, CT topk_ids, int64_t group,
                   c10::string_view act, bool gates_ok) {
  if (env::disabled("moe_u8_w8a16")) return {kU8W8a16Triton, 0, 0, "disabled"};
  const bool grp_ok = group == 16 || group == 32 || group == 64 || group == 128;
  const bool s_ok = s1.has_value() && s2.has_value() && scale_dtype_ok(*s1) &&
                    scale_dtype_ok(*s2) && s1->dim() == 3 && s2->dim() == 3 &&
                    s1->stride(2) == 1 && s2->stride(2) == 1;
  const bool w1_ok = w1.dim() == 3 && w1.scalar_type() == at::kByte && x.dim() == 2 &&
                     x.size(1) == w1.size(2) && w1.size(1) % 128 == 0 && w1.size(2) % 64 == 0 &&
                     grp_ok && w1.size(2) % group == 0 && w1.stride(2) == 1 &&
                     w1.stride(1) % 16 == 0 && w1.stride(0) % 16 == 0 && s_ok &&
                     s1->size(0) == w1.size(0) && s1->size(1) == w1.size(1) &&
                     s1->size(2) == w1.size(2) / group;
  const bool w2_ok = w2.dim() == 3 && w2.scalar_type() == at::kByte && w1.dim() == 3 &&
                     w2.size(0) == w1.size(0) && w2.size(2) == w1.size(1) / 2 &&
                     w2.size(1) % 128 == 0 && w2.size(2) % 64 == 0 && grp_ok &&
                     w2.size(2) % group == 0 && w2.stride(2) == 1 && w2.stride(1) % 16 == 0 &&
                     w2.stride(0) % 16 == 0 && s_ok && s2->size(0) == w2.size(0) &&
                     s2->size(1) == w2.size(1) && s2->size(2) == w2.size(2) / group;
  const std::pair<const char*, bool> checks[] = {
      {"2d", x.dim() == 2 && topk_ids.dim() == 2 && topk_ids.size(0) == x.size(0)},
      {"act_dtype", x.scalar_type() == at::kBFloat16},
      {"w1_uint8", w1.scalar_type() == at::kByte},
      {"w2_uint8", w2.scalar_type() == at::kByte},
      {"scales", s_ok},
      {"group", grp_ok},
      {"activation", act == "silu" || act == "gelu_tanh"},
      {"w13_row", w1_ok},
      {"w2_row", w2_ok},
  };
  std::string why;
  for (const auto& [name, ok] : checks) {
    if (ok) continue;
    if (!why.empty()) why += ", ";
    why += name;
  }
  if (!why.empty() || !gates_ok) return {kU8W8a16Triton, 0, 0, why};
  const int64_t num_tokens = x.size(0);
  constexpr int64_t kU8DecMaxTokens = 16;
  constexpr int64_t kU8ActLdsBudget = 60 * 1024;
  const bool dec_lds_ok =
      w1.size(2) * 2 + 64 * (w1.size(2) / group) * 4 <= kU8ActLdsBudget &&
      w2.size(2) * 2 + 64 * (w2.size(2) / group) * 4 <= kU8ActLdsBudget;
  if (!env::disabled("moe_u8_w8a16_decode") && 0 < num_tokens && num_tokens <= kU8DecMaxTokens &&
      dec_lds_ok && op_registered("strix::moe_decode") && moe::call::decode_aligned(x, w1, w2))
    return {kU8W8a16Decode, 0, 0, ""};
  if (!op_registered("strix::moe_gemm_u8_w8a16"))
    return {kU8W8a16Triton, 0, 0, "no_op"};
  const moe::Blocks b = moe::call::wna16_blocks(num_tokens, w1.size(1), w1.size(2));
  return {kU8W8a16Gemm, b.bm, b.bn, ""};
}

void u8_w8a16_run(CT cache2_in, CT cache3_in, CT x, CT w1, CT w2, CT s1, CT s2, COT sorted_ids,
                  COT expert_ids, COT num_post, CT topk_weights, CT topk_ids, int64_t route,
                  int64_t bm, int64_t bn, int64_t group, c10::string_view act, bool rw_on_input) {
  if (route == kU8W8a16Decode) {
    moe::call::decode_pair(cache2_in, cache3_in, x, w1, w2, s1, s2, topk_weights, topk_ids, act,
                           rw_on_input, "u8_w8a16");
    return;
  }
  TORCH_CHECK_VALUE(route == kU8W8a16Gemm, "moe_u8_w8a16_run: route ", route,
                    " runs no strix kernel");
  const Tensor& srt = need(sorted_ids, "sorted_ids");
  const Tensor& eid = need(expert_ids, "expert_ids");
  const Tensor& npost = need(num_post, "num_post");
  const int64_t top_k = topk_ids.size(1);
  Tensor cache2 = cache2_in;
  Tensor cache3 = cache3_in;
  kMoeGemmU8W8a16(cache2, x, w1, s1, srt, eid, npost, std::nullopt, top_k, bm, bn, true, act,
                  group);
  std::optional<Tensor> weights;
  if (!rw_on_input) weights = topk_weights.reshape(-1).to(at::kFloat);
  kMoeGemmU8W8a16(cache3, cache2, w2, s2, srt, eid, npost, weights, 1, bm, bn, false, "silu",
                  group);
}

// ---- op kernels -------------------------------------------------------------------

void bf16_run_op(const Tensor& cache2, const Tensor& cache3, CT x, CT w1, CT w2, CT sorted_ids,
                 CT expert_ids, CT num_post, CT topk_weights, int64_t top_k, int64_t bm,
                 int64_t bn, c10::string_view act, bool rw_on_input, bool w2_only) {
  bf16_run(cache2, cache3, x, w1, w2, sorted_ids, expert_ids, num_post, topk_weights, top_k, bm,
           bn, act, rw_on_input, w2_only);
}

// Meta / FakeTensor: the runs only write their caches.
void bf16_run_meta(const Tensor&, const Tensor&, CT, CT, CT, CT, CT, CT, CT, int64_t, int64_t,
                   int64_t, c10::string_view, bool, bool) {}
void wna16_run_meta(const Tensor&, const Tensor&, CT, CT, CT, CT, CT, COT, COT, COT, CT, CT,
                    int64_t, int64_t, int64_t, int64_t, c10::string_view, bool, bool, bool, bool,
                    bool, bool) {}
void u8_w8a16_run_meta(const Tensor&, const Tensor&, CT, CT, CT, CT, CT, COT, COT, COT, CT, CT,
                       int64_t, int64_t, int64_t, int64_t, c10::string_view, bool) {}

// strix._C constants: the routes the plans return.
void add_py(pybind11::module_& m) {
  m.attr("MOE_BF16_TRITON") = static_cast<int64_t>(kBf16Triton);
  m.attr("MOE_BF16_FLOOR") = static_cast<int64_t>(kBf16Floor);
  m.attr("MOE_BF16_GEMM") = static_cast<int64_t>(kBf16Gemm);
  m.attr("MOE_WNA16_TRITON") = static_cast<int64_t>(kWna16Triton);
  m.attr("MOE_WNA16_FLOOR") = static_cast<int64_t>(kWna16Floor);
  m.attr("MOE_WNA16_W4A16") = static_cast<int64_t>(kWna16W4a16);
  m.attr("MOE_WNA16_W4_DECODE") = static_cast<int64_t>(kWna16W4Decode);
  m.attr("MOE_WNA16_W4A8") = static_cast<int64_t>(kWna16W4a8);
  m.attr("MOE_U8_W8A16_TRITON") = static_cast<int64_t>(kU8W8a16Triton);
  m.attr("MOE_U8_W8A16_DECODE") = static_cast<int64_t>(kU8W8a16Decode);
  m.attr("MOE_U8_W8A16_GEMM") = static_cast<int64_t>(kU8W8a16Gemm);
}

}  // namespace
}  // namespace strix::moe_bf16_wna16

STRIX_PY_REGISTER(strix::moe_bf16_wna16::add_py);

TORCH_LIBRARY_FRAGMENT(strix, m) {
  // bf16 experts: which path one forward takes. route MOE_BF16_TRITON (a
  // tensor check failed; why names it), MOE_BF16_FLOOR (below the measured
  // floor) or MOE_BF16_GEMM (moe_gemm_bf16 with tile bm x bn). The vLLM
  // gates (quantization, bias, LoRA, activation, clamp) are the caller's.
  m.def(
      "moe_bf16_plan(Tensor x, Tensor w1, Tensor w2, Tensor topk_ids, str activation='silu') "
      "-> (int, int, int, str)");
  // Both moe_gemm_bf16 calls of MOE_BF16_GEMM into the caller's caches
  // (moe_align_block_size's outputs in, moe_sum after). With w2_only=True,
  // skips w13 (used when NPU computed w13 into cache2).
  m.def(
      "moe_bf16_run(Tensor(a!) cache2, Tensor(b!) cache3, Tensor x, Tensor w1, Tensor w2, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor num_post, Tensor topk_weights, int top_k, "
      "int bm, int bn, str act, bool rw_on_input, bool w2_only=False) -> ()");
  // WNA16 experts: route MOE_WNA16_TRITON (why: the failed tensor checks,
  // empty when only the caller's gates failed: gates_ok False),
  // MOE_WNA16_FLOOR, MOE_WNA16_W4_DECODE, MOE_WNA16_W4A8 or MOE_WNA16_W4A16
  // (with the tile).
  m.def(
      "moe_wna16_plan(Tensor x, Tensor w1, Tensor w2, Tensor? s1, Tensor? s2, Tensor topk_ids, "
      "int group, str act, bool w4a8_on, bool w4_decode_on, bool gates_ok=True, "
      "bool hadamard128=False, bool lut16=False) "
      "-> (int, int, int, str)");
  // The kernel calls of a WNA16 route; sorted_ids / expert_ids / num_post are
  // unused (None) on the decode route.
  m.def(
      "moe_wna16_run(Tensor(a!) cache2, Tensor(b!) cache3, Tensor x, Tensor w1, Tensor w2, "
      "Tensor s1, Tensor s2, Tensor? sorted_ids, Tensor? expert_ids, Tensor? num_post, "
      "Tensor topk_weights, Tensor topk_ids, int route, int bm, int bn, int group, str act, "
      "bool rw_on_input, bool reduce_out=False, bool hadamard128=False, "
      "bool lut16=False, bool w2_only=False, bool x_prerotated=False) -> ()");
  // Compressed-tensors W8A16 (excess-128 uint8, per-group scales) experts:
  // route MOE_U8_W8A16_TRITON, MOE_U8_W8A16_DECODE (<= 16 tokens), or
  // MOE_U8_W8A16_GEMM (with tile bm x bn).
  m.def(
      "moe_u8_w8a16_plan(Tensor x, Tensor w1, Tensor w2, Tensor? s1, Tensor? s2, Tensor topk_ids, "
      "int group, str act, bool gates_ok=True) -> (int, int, int, str)");
  m.def(
      "moe_u8_w8a16_run(Tensor(a!) cache2, Tensor(b!) cache3, Tensor x, Tensor w1, Tensor w2, "
      "Tensor s1, Tensor s2, Tensor? sorted_ids, Tensor? expert_ids, Tensor? num_post, "
      "Tensor topk_weights, Tensor topk_ids, int route, int bm, int bn, int group, str act, "
      "bool rw_on_input) -> ()");
  // The w4a8 prefill route's gate (STRIX_DISABLE per call, the token floor
  // of moe_init, group 128, n and k multiples of 128).
  m.def("moe_w4a8_ok(int tokens, int group, int n, int k) -> bool");
  // The w4 decode route's gate: token cap, kernel table, layout.
  m.def(
      "moe_w4_decode_ok(int tokens, int group, str activation, Tensor x, Tensor w1, Tensor w2, "
      "Tensor s1, Tensor s2) -> bool");
}

// Every backend: sizes, strides and ops through the dispatcher. The policy op
// without tensors (moe_w4a8_ok) dispatches here; candidates override the
// others here too (or at CUDA).
TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  namespace f = strix::moe_bf16_wna16;
  m.impl("moe_bf16_plan", &f::bf16_plan);
  m.impl("moe_bf16_run", &f::bf16_run_op);
  m.impl("moe_wna16_plan", &f::wna16_plan);
  m.impl("moe_wna16_run", &f::wna16_run);
  m.impl("moe_u8_w8a16_plan", &f::u8_w8a16_plan);
  m.impl("moe_u8_w8a16_run", &f::u8_w8a16_run);
  m.impl("moe_w4a8_ok", &f::w4a8_ok);
  m.impl("moe_w4_decode_ok", &f::w4_decode_ok);
}

// FakeTensor / Inductor: the runs write their caches and return nothing.
TORCH_LIBRARY_IMPL(strix, Meta, m) {
  namespace f = strix::moe_bf16_wna16;
  m.impl("moe_bf16_run", &f::bf16_run_meta);
  m.impl("moe_wna16_run", &f::wna16_run_meta);
  m.impl("moe_u8_w8a16_run", &f::u8_w8a16_run_meta);
}
