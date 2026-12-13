// SPDX-License-Identifier: GPL-3.0-only
// The FP8 and int8 W8A8 expert paths of the MoE plugin on gfx1151: the routing
// and the kernel calls of strix_vllm.moe_fp8.StrixFp8Experts and
// strix_vllm.moe_int8.StrixInt8Experts, as torch.ops.strix ops. Ported line by
// line from python/strix_vllm/moe_{fp8,int8}.py (frozen copy:
// tests/legacy/moe.py); tests/test_dispatch_moe_fp8_int8.py compares the two.
//
// FP8 (Qwen3.6-35B-A3B-FP8 and the other block-scaled or per-channel
// float8_e4m3fn MoE checkpoints). vLLM's Triton FP8 MoE quantizes the
// activations to FP8 and runs an untuned block-scaled Triton GEMM. Strix keeps
// the activations in bf16 (the experts class asks the prepare step to defer
// input quantization) and decodes the FP8 expert weights into LDS in front of
// a bf16 WMMA loop:
// - moe_fp8_decode (moe_decode mode "fp8_raw", moe::call::decode_pair) at
//   1..STRIX_MOE_FP8_DECODE_MAX_TOKENS tokens when both GEMMs run raw;
// - otherwise moe_gemm_fp8_raw (fp16 activations, exact weights, the scale on
//   the fp32 partial sums) or moe_gemm_fp8 (bf16 staging) over
//   moe_align_block_size, the tile from moe_fp8_raw_blocks / moe_fp8_blocks.
//   No moe_min_rows_ok floor here: that floor compares the bf16 kernels, and
//   vLLM's FP8 Triton MoE is the untuned W8A8 path (4.4 tok/s decode on
//   Qwen3.6-35B-A3B-FP8), never the faster one.
//
// int8 (compressed-tensors W8A8, Qwen3.6-35B-A3B-INT8-W8A8: signed int8 [E, N,
// K] weights, one scale per output channel, activations quantized per token):
// - decode, 1..STRIX_MOE_W8A8_DECODE_MAX_TOKENS tokens: both expert GEMMs on
//   moe_w8a8_decode, routed from topk_ids (no moe_align_block_size), the same
//   W8A8 arithmetic as the reference; a bf16 input is quantized per token
//   inside the kernel (vLLM's per_token_quant_int8 rule, one launch fewer per
//   layer). Ids outside [0, E) (vLLM's -1 for CUDA-graph and DP padding
//   tokens) get zero rows, as in Triton.
// - prefill, from STRIX_MOE_W8A8_PREFILL_MIN_TOKENS tokens: per-token int8
//   activations (moe_act_quant_tok_i8, vLLM's rule bit for bit) and both
//   GEMMs on moe_gemm_w8a8 (exact int32 sums on the iu8 WMMA), the w2 input
//   quantized per row as vLLM quantizes its silu_and_mul output.
// Batches neither takes stay on vLLM's TritonExperts.
//
// Each path is a plan op (which route, which tile, and why the strix path was
// refused) and run ops (the kernel calls into vLLM's workspaces). The Python
// classes keep the vLLM side: the checks on vLLM attributes (quant_config,
// LoRA, bias, expert_map, the activation enum and clamp; passed in as
// `gates`, the names that failed), moe_align_block_size, _resize_cache,
// moe_sum and the Triton fallback, and the warning_once text (the plan's
// `why` plus the shapes).
//
// Shared pieces come from moe_common through strix::moe::call (the
// dispatcher), so a hot-A/B override of a tile policy, a decode geometry
// check or moe_decode_pair reaches these ops; the kernels are called through
// OpHandle, so an override of a kernel does too. moe_w8a8_blocks (the
// prefill tile, moe_rows_blocks clamped to moe_gemm_w8a8's tiles) is a policy
// op of its own.
#include <torch/library.h>

#include <iterator>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "dispatch/common.h"
#include "dispatch/moe_common.h"
#include "dispatch/pymodule.h"

namespace strix::moe_q {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;
using Plan = std::tuple<int64_t, int64_t, int64_t, std::string>;

// ---- routes and tiles ------------------------------------------------------------

enum Fp8Route : int64_t { kFp8Triton = 0, kFp8Decode = 1, kFp8Gemm = 2 };
enum Int8Route : int64_t { kInt8Triton = 0, kInt8Decode = 1, kInt8Prefill = 2 };

// The scale block the FP8 kernels take, and the K step of each scale scheme:
// block scales need whole 128-K blocks; per-channel only the kernel's 64-K
// step (gemma-4's w2 has K = 704).
constexpr int64_t kFp8Block = 128;
constexpr int64_t kFp8ChannelK = 64;
// moe_gemm_w8a8's tiles; moe_rows_blocks' other answers take 64x128.
constexpr moe::Blocks kW8a8Tiles[] = {{64, 64}, {64, 128}, {128, 128}};
constexpr moe::Blocks kW8a8Default{64, 128};

// The warning texts the Python classes complete with the shapes.
constexpr std::string_view kFp8Why = "moe_fp8 falls back to Triton: ";
constexpr std::string_view kInt8DecodeWhy = "moe_w8a8_decode falls back to Triton: ";
constexpr std::string_view kInt8PrefillWhy = "moe_gemm_w8a8 falls back: ";

// The checks each Python class evaluates on vLLM attributes and passes in as
// `gates` (comma-separated names of the failed ones).
constexpr std::string_view kFp8Gates[] = {"act",  "fp8_w8a8",   "bias",
                                          "lora", "expert_map", "activation"};
constexpr std::string_view kInt8Gates[] = {"int8_w8a8", "per_token",  "bias",
                                           "lora",      "expert_map", "activation"};

// ---- the checks ----------------------------------------------------------------

// The failed names of one check list, in the list's order: a C++ check fails
// on its own, a gate when Python named it (a name may be both: fp8's "act").
class Checks {
 public:
  Checks(std::vector<std::string> gates) : gates_(std::move(gates)) {}
  void add(std::string_view name, bool ok) {
    if (!ok || failed_gate(name)) bad_.emplace_back(name);
  }
  void gate(std::string_view name) { add(name, true); }
  bool ok() const { return bad_.empty(); }
  // ", ".join(bad)
  std::string joined() const {
    std::string s;
    for (const std::string& b : bad_) {
      if (!s.empty()) s += ", ";
      s += b;
    }
    return s;
  }

 private:
  bool failed_gate(std::string_view name) const {
    for (const std::string& g : gates_)
      if (g == name) return true;
    return false;
  }
  std::vector<std::string> gates_;
  std::vector<std::string> bad_;
};

// "a,b" -> {"a", "b"}, each checked against the class's gate names.
template <size_t N>
std::vector<std::string> parse_gates(std::string_view gates, const std::string_view (&known)[N],
                                     const char* op) {
  std::vector<std::string> out;
  size_t start = 0;
  while (start < gates.size()) {
    size_t comma = gates.find(',', start);
    if (comma == std::string_view::npos) comma = gates.size();
    std::string_view name = gates.substr(start, comma - start);
    bool found = false;
    for (std::string_view k : known) found = found || k == name;
    TORCH_CHECK_VALUE(found, op, ": unknown gate '", std::string(name), "'");
    out.emplace_back(name);
    start = comma + 1;
  }
  return out;
}

void append_why(std::string& why, std::string_view prefix, const Checks& c) {
  if (!why.empty()) why += '\n';
  why += prefix;
  why += c.joined();
}

// e, n, k = w.shape
void unpack3(CT w, int64_t& e, int64_t& n, int64_t& k) {
  TORCH_CHECK_VALUE(w.dim() == 3, w.dim() < 3 ? "not enough" : "too many",
                    " values to unpack (expected 3, got ", w.dim(), ")");
  e = w.size(0);
  n = w.size(1);
  k = w.size(2);
}

// ---- FP8 -------------------------------------------------------------------------

// StrixFp8Experts._scales: fp32 block scales [E, N/128, K/128] or per-channel
// [E, N] (the checkpoint's dtype), or nullopt when the layout is one the
// kernels do not take. Called on every forward, as in Python (a no-op view
// for the usual fp32 contiguous scales).
std::optional<Tensor> fp8_scales(CT w, CT s, at::OptionalIntArrayRef block) {
  int64_t e, n, k;
  unpack3(w, e, n, k);
  if (block.has_value()) {
    const auto b = *block;
    if (!(b.size() == 2 && b[0] == kFp8Block && b[1] == kFp8Block) || n % kFp8Block ||
        k % kFp8Block)
      return std::nullopt;
    const std::vector<int64_t> want{e, n / kFp8Block, k / kFp8Block};
    if (s.sizes() != at::IntArrayRef(want)) return std::nullopt;
    return s.to(at::kFloat).contiguous();
  }
  if (s.numel() != e * n) return std::nullopt;
  return s.reshape({e, n}).contiguous();
}

bool scales_ok(CT w1, CT w2, COT s1, COT s2, at::OptionalIntArrayRef block) {
  return s1.has_value() && s2.has_value() && fp8_scales(w1, *s1, block).has_value() &&
         fp8_scales(w2, *s2, block).has_value();
}

// StrixFp8Experts._decode_ok, after the strix checks passed: a size gate (no
// warning), both GEMMs raw (a staged GEMM is slower than moe_gemm_fp8), then
// the kernel table's geometry and moe_decode's layout.
bool fp8_decode_ok(CT x, CT w1, CT w2, CT topk_ids, at::OptionalIntArrayRef block,
                   std::string_view act, bool raw, bool raw_w2) {
  const int64_t tokens = x.size(0);
  if (!(0 < tokens && tokens <= moe::env().fp8_decode_max_tokens) || topk_ids.dim() != 2)
    return false;
  if (!(raw && raw_w2)) return false;
  const int64_t group = block.has_value() ? kFp8Block : 0;
  return moe::call::fp8_decode_geometry(true, group, act, tokens, w1.size(1), w1.size(2)) &&
         moe::call::fp8_decode_geometry(false, group, act, tokens, w2.size(1), w2.size(2)) &&
         moe::call::decode_aligned(x, w1, w2);
}

// moe_fp8_plan: (route, block_m, block_n, why). `block`: the quant config's
// block_shape (None: per-channel scales); `raw` / `raw_w2`: the fp16-
// activation kernels for w13 / w2 (StrixFp8Experts._raw / _raw_w2);
// `decode_on`: the decode route is enabled. Every check is evaluated (the
// warning lists all that fail); the decode route and the tile are looked up
// only once the strix path is taken.
Plan fp8_plan(CT x, CT w1, CT w2, COT s1, COT s2, CT topk_ids, at::OptionalIntArrayRef block,
              c10::string_view act, bool raw, bool raw_w2, bool decode_on, c10::string_view gates) {
  Checks c(parse_gates(gates, kFp8Gates, "moe_fp8_plan"));
  const int64_t row = block.has_value() && !block->empty() ? kFp8Block : kFp8ChannelK;
  c.add("2d", x.dim() == 2);
  c.add("act", x.scalar_type() == at::kBFloat16);  // and a1q_scale is None: a gate
  c.add("w1_fp8", w1.scalar_type() == at::kFloat8_e4m3fn);
  c.add("w2_fp8", w2.scalar_type() == at::kFloat8_e4m3fn);
  c.gate("fp8_w8a8");
  c.add("scales", scales_ok(w1, w2, s1, s2, block));
  c.gate("bias");
  c.gate("lora");
  c.gate("expert_map");
  c.gate("activation");
  c.add("w13_row", w1.size(2) % row == 0);
  c.add("w2_row", w2.size(2) % row == 0);
  c.add("n128", w1.size(1) % kFp8Block == 0 && w2.size(1) % kFp8Block == 0);
  c.add("aligned", w1.stride(1) % 16 == 0 && w2.stride(1) % 16 == 0);
  if (!c.ok()) {
    std::string why;
    append_why(why, kFp8Why, c);
    return {kFp8Triton, 0, 0, why};
  }
  if (decode_on && fp8_decode_ok(x, w1, w2, topk_ids, block, act, raw, raw_w2))
    return {kFp8Decode, 0, 0, ""};
  const int64_t tokens = x.size(0);
  const moe::Blocks b = raw ? moe::call::fp8_raw_blocks(tokens, w1.size(1), w1.size(2))
                            : moe::call::fp8_blocks(tokens);
  return {kFp8Gemm, b.bm, b.bn, ""};
}

const OpHandle<void(Tensor&, CT, CT, CT, CT, CT, CT, COT, int64_t, int64_t, int64_t, bool,
                    c10::string_view)>
    kGemmFp8{"strix::moe_gemm_fp8"};
const OpHandle<void(Tensor&, CT, CT, CT, CT, CT, CT, COT, int64_t, int64_t, int64_t, bool,
                    c10::string_view)>
    kGemmFp8Raw{"strix::moe_gemm_fp8_raw"};

// moe_fp8_run: the kernel calls of the plan's route into vLLM's workspaces,
// cache2 [slots, N / 2] and cache3 [slots, K] (moe_sum over cache3 stays with
// the caller). s1 / s2 are the experts' scales as loaded (fp8_scales runs
// here, as in Python); the decode route needs no sorted_ids / expert_ids /
// num_post.
void fp8_run(CT cache2_in, CT cache3_in, CT x, CT w1, CT w2, CT s1_in, CT s2_in,
             at::OptionalIntArrayRef block, CT topk_weights, CT topk_ids, COT sorted_ids,
             COT expert_ids, COT num_post, int64_t route, int64_t bm, int64_t bn,
             c10::string_view act, bool router_w_on_input, bool raw, bool raw_w2) {
  if (route == kFp8Decode) {
    // The raw GEMM path's arithmetic: fp16 activations, exact weights, an
    // fp16 intermediate between the two GEMMs.
    moe::call::decode_pair(cache2_in, cache3_in, x, w1, w2, fp8_scales(w1, s1_in, block),
                           fp8_scales(w2, s2_in, block), topk_weights, topk_ids, act,
                           router_w_on_input, "fp8_raw");
    return;
  }
  TORCH_CHECK_VALUE(route == kFp8Gemm, "moe_fp8_run: route ", route, " runs no strix kernel");
  TORCH_CHECK_VALUE(sorted_ids.has_value() && expert_ids.has_value() && num_post.has_value(),
                    "moe_fp8_run: the GEMM route needs sorted_ids, expert_ids and num_post");
  const int64_t top_k = topk_ids.size(1);
  const std::optional<Tensor> s1 = fp8_scales(w1, s1_in, block);
  const std::optional<Tensor> s2 = fp8_scales(w2, s2_in, block);
  TORCH_CHECK_VALUE(s1.has_value() && s2.has_value(),
                    "moe_fp8_run: the scales have a layout the kernels do not take");
  const auto& gemm = raw ? kGemmFp8Raw : kGemmFp8;
  Tensor cache2 = cache2_in;
  Tensor a = x;
  if (raw) {
    // fp16 activations in. The fused activation is written as fp16 for a raw
    // w2 to read as-is (same itemsize as the bf16 cache), or kept bf16 when it
    // can leave the fp16 range.
    a = x.to(at::kHalf);
    if (raw_w2) cache2 = cache2.view(at::kHalf);
  }
  gemm(cache2, a, w1, *s1, *sorted_ids, *expert_ids, *num_post, std::nullopt, top_k, bm, bn, true,
       act);
  Tensor cache3 = cache3_in;
  std::optional<Tensor> weights;
  if (!router_w_on_input) weights = topk_weights.reshape(-1).to(at::kFloat);
  const auto& gemm2 = !raw || raw_w2 ? gemm : kGemmFp8;
  gemm2(cache3, cache2, w2, *s2, *sorted_ids, *expert_ids, *num_post, weights, 1, bm, bn, false,
        "silu");
}

// ---- int8 W8A8 -------------------------------------------------------------------

// moe_w8a8_blocks: moe_gemm_w8a8's tile, moe_rows_blocks' answer when the
// kernel has it, else 64x128. STRIX_MOE_W8A8_BLOCK=64x64|64x128|128x128
// overrides it for tile sweeps (including moe_w8a8_pair at 64x128 vs 128x128).
moe::Blocks w8a8_blocks(int64_t tokens, int64_t top_k, int64_t num_experts) {
  if (const auto spec = env::raw("STRIX_MOE_W8A8_BLOCK"); spec && !spec->empty()) {
    for (const moe::Blocks& t : kW8a8Tiles) {
      if (*spec == std::to_string(t.bm) + "x" + std::to_string(t.bn) ||
          *spec == std::to_string(t.bm) + "X" + std::to_string(t.bn))
        return t;
    }
    TORCH_CHECK_VALUE(false, "STRIX_MOE_W8A8_BLOCK=", *spec,
                      ": expected one of 64x64, 64x128, 128x128");
  }
  const moe::Blocks b = moe::call::rows_blocks(tokens, top_k, num_experts);
  for (const moe::Blocks& t : kW8a8Tiles)
    if (t == b) return b;
  return kW8a8Default;
}

const OpHandle<std::vector<int64_t>(int64_t, int64_t, int64_t)> kW8a8Blocks{
    "strix::moe_w8a8_blocks"};

moe::Blocks call_w8a8_blocks(int64_t tokens, int64_t top_k, int64_t num_experts) {
  const std::vector<int64_t> v = kW8a8Blocks(tokens, top_k, num_experts);
  TORCH_CHECK(v.size() == 2, "strix: moe_w8a8_blocks returned ", v.size(), " values, want 2");
  return {v[0], v[1]};
}

// s.numel() == E * N for both weights, fp32, contiguous.
bool int8_scales_ok(CT w1, CT w2, COT s1, COT s2) {
  return s1.has_value() && s2.has_value() && s1->scalar_type() == at::kFloat &&
         s2->scalar_type() == at::kFloat && s1->is_contiguous() && s2->is_contiguous() &&
         s1->numel() == w1.size(0) * w1.size(1) && s2->numel() == w2.size(0) * w2.size(1);
}

bool w_strides_ok(CT w1, CT w2) {
  return w1.stride(2) == 1 && w2.stride(2) == 1 && w1.stride(1) % 16 == 0 &&
         w2.stride(1) % 16 == 0 && w1.stride(0) % 16 == 0 && w2.stride(0) % 16 == 0 &&
         moe::aligned16(w1) && moe::aligned16(w2);
}

// StrixInt8Experts._decode_ok's checks (the size gate passed).
Checks int8_decode_checks(CT x, COT a1q, COT a2, CT w1, CT w2, COT s1, COT s2, CT topk_ids,
                          const std::vector<std::string>& gates, int64_t tokens, bool w8a16) {
  const bool i8 = x.scalar_type() == at::kChar;
  const std::string_view act_dtype = i8 ? "int8" : "bf16";
  const bool geometry =
      w8a16
          ? (w1.dim() == 3 && w2.dim() == 3 && w1.size(1) % 128 == 0 && w2.size(1) % 128 == 0 &&
             w1.size(2) % 16 == 0 && w2.size(2) % 16 == 0 && w1.size(2) * 2 <= 32768 &&
             w2.size(2) * 2 <= 32768 && op_registered("strix::moe_decode"))
          : (w1.dim() == 3 && w2.dim() == 3 && w1.size(1) % 128 == 0 && w2.size(1) % 128 == 0 &&
             moe::call::w8a8_decode_geometry(true, act_dtype, tokens, w1.size(1), w1.size(2)) &&
             moe::call::w8a8_decode_geometry(false, "bf16", tokens, w2.size(1), w2.size(2)));
  Checks c(gates);
  // vLLM's prepare step quantizes the input per token (int8 rows + [T, 1]
  // fp32 scales); a bf16 input is quantized inside the kernel (or kept bf16
  // when w8a16 is set).
  c.add("act",
        (!w8a16 && i8 && a1q.has_value() && a1q->scalar_type() == at::kFloat &&
         a1q->numel() == tokens && !a2.has_value()) ||
            (x.scalar_type() == at::kBFloat16 && !a1q.has_value() && !a2.has_value()));
  c.gate("int8_w8a8");
  // The kernel quantizes the w2 input per row; a per-tensor activation scheme
  // would need the reference's tensor scale.
  c.gate("per_token");
  c.add("w_int8", w1.scalar_type() == at::kChar && w2.scalar_type() == at::kChar);
  c.add("scales", int8_scales_ok(w1, w2, s1, s2));
  c.gate("bias");
  c.gate("lora");
  c.gate("expert_map");
  c.gate("activation");
  c.add("geometry", geometry);
  c.add("aligned", w_strides_ok(w1, w2) && x.stride(1) == 1 &&
                       x.stride(0) % (w8a16 ? 8 : 16) == 0 && moe::aligned16(x));
  c.add("topk_ids", topk_ids.dim() == 2);
  return c;
}

// StrixInt8Experts._w8a8_prefill_ok's checks (the size gate passed).
Checks int8_prefill_checks(CT x, COT a1q, COT a2, CT w1, CT w2, COT s1, COT s2, CT topk_ids,
                           const std::vector<std::string>& gates, int64_t tokens, int64_t bn,
                           bool w8a16) {
  TORCH_CHECK(bn != 0, "moe_int8_plan: integer modulo by zero (moe_w8a8_blocks gave block_n 0)");
  Checks c(gates);
  c.add("act", (!w8a16 && x.scalar_type() == at::kChar && a1q.has_value() &&
                a1q->scalar_type() == at::kFloat && a1q->numel() == tokens && !a2.has_value() &&
                x.stride(0) % 16 == 0) ||
                   (x.scalar_type() == at::kBFloat16 && !a1q.has_value() && !a2.has_value() &&
                    x.stride(0) % 8 == 0));
  c.add("2d", x.dim() == 2 && x.stride(1) == 1);
  c.gate("int8_w8a8");
  c.gate("per_token");
  c.add("w_int8", w1.scalar_type() == at::kChar && w2.scalar_type() == at::kChar);
  c.add("scales", int8_scales_ok(w1, w2, s1, s2));
  c.gate("bias");
  c.gate("lora");
  c.gate("expert_map");
  c.gate("activation");
  c.add("geometry", w1.dim() == 3 && w2.dim() == 3 && w1.size(2) % 64 == 0 &&
                        w2.size(2) % 64 == 0 && w1.size(1) % bn == 0 && w2.size(1) % bn == 0 &&
                        (!w8a16 || op_registered("strix::moe_gemm_i8_w8a16")));
  c.add("aligned", w_strides_ok(w1, w2) && moe::aligned16(x));
  c.add("topk_ids", topk_ids.dim() == 2);
  return c;
}

// moe_int8_plan: (route, block_m, block_n, why). The decode route first: a
// size gate (no warning), then its checks; then the prefill route: a size
// gate, checked before its capability checks so that mid-size batches fall
// back without a warning. `why` holds one line per route whose checks failed.
Plan int8_plan(CT x, COT a1q, COT a2, CT w1, CT w2, COT s1, COT s2, CT topk_ids, bool decode_on,
               bool prefill_on, c10::string_view gates_in, bool hadamard128, bool w8a16) {
  const std::vector<std::string> gates = parse_gates(gates_in, kInt8Gates, "moe_int8_plan");
  const moe::Env env = moe::env();
  std::string why;
  if (hadamard128 && (x.scalar_type() != at::kBFloat16 || x.dim() != 2 || x.size(1) % 128 != 0 ||
                      (w1.size(1) / 2) % 128 != 0)) {
    return {kInt8Triton, 0, 0,
            "hadamard128 requires 2-D bf16 inputs with H % 128 == 0 and I % 128 == 0"};
  }
  if (w8a16 && x.scalar_type() != at::kBFloat16) {
    return {kInt8Triton, 0, 0, "w8a16 requires bf16 activations"};
  }
  if (decode_on) {
    const int64_t tokens = x.size(0);
    if (0 < tokens && tokens <= env.w8a8_decode_max_tokens && x.dim() == 2) {
      const Checks c = int8_decode_checks(x, a1q, a2, w1, w2, s1, s2, topk_ids, gates, tokens,
                                          w8a16);
      if (c.ok()) return {kInt8Decode, 0, 0, why};
      append_why(why, kInt8DecodeWhy, c);
    }
  }
  const int64_t tokens = x.size(0);
  if (prefill_on && (hadamard128 || w8a16 || tokens >= env.w8a8_prefill_min_tokens)) {
    const moe::Blocks b = w8a16
                              ? moe::call::rows_blocks(tokens, topk_ids.size(1), w1.size(0))
                              : call_w8a8_blocks(tokens, topk_ids.size(1), w1.size(0));
    const Checks c =
        int8_prefill_checks(x, a1q, a2, w1, w2, s1, s2, topk_ids, gates, tokens, b.bn, w8a16);
    if (c.ok()) return {kInt8Prefill, b.bm, b.bn, why};
    append_why(why, kInt8PrefillWhy, c);
  }
  return {kInt8Triton, 0, 0, why};
}

const OpHandle<void(Tensor&, CT, COT, CT, CT, CT, COT, int64_t, bool)> kW8a8Decode{
    "strix::moe_w8a8_decode"};
const OpHandle<void(CT, Tensor&, Tensor&)> kActQuantTokI8{"strix::moe_act_quant_tok_i8"};
const OpHandle<void(Tensor&, CT, CT, CT, CT, CT, CT, CT, COT, int64_t, int64_t, int64_t, bool)>
    kGemmW8a8{"strix::moe_gemm_w8a8"};
const OpHandle<void(Tensor&, CT, CT, CT, CT, CT, CT, COT, int64_t, int64_t, int64_t, bool,
                    c10::string_view)>
    kGemmI8W8a16{"strix::moe_gemm_i8_w8a16"};
const OpHandle<void(Tensor&, CT, CT, COT, CT, COT, int64_t, c10::string_view, c10::string_view)>
    kMoeDecode{"strix::moe_decode"};
const OpHandle<void(Tensor&, Tensor&, CT, CT, CT, CT, CT, CT, CT, CT, CT, COT, int64_t, int64_t,
                    int64_t)>
    kMoeW8a8Pair{"strix::moe_w8a8_pair"};
const OpHandle<void(CT, Tensor&)> kHadamard128{"strix::hadamard128"};

// moe_w8a8_pair's reach: 64x128 or 128x128 tiles (w13 BN = 128 quantizes one
// 64-element group per block into cache2's storage, eliminating the bf16
// intermediate write/re-read and moe_act_quant_tok_i8 launch), H % 128 == 0,
// I % 64 == 0, 16-byte aligned contiguous caches, and op registered.
// STRIX_DISABLE=moe_w8a8_pair (per call) keeps the unfused path.
bool w8a8_pair_ok(CT cache2, CT cache3, CT qa, CT w1, CT w2, int64_t slots, int64_t bm,
                  int64_t bn) {
  if (!env::enabled("moe_w8a8_pair") || env::disabled("moe_w8a8_pair") ||
      !((bm == 64 || bm == 128) && bn == 128))
    return false;
  const int64_t n13 = w1.size(1), inter = n13 / 2, hidden = w2.size(1);
  return n13 % 128 == 0 && inter % 64 == 0 && hidden % 128 == 0 && w1.size(2) == hidden &&
         w2.size(2) == inter && cache2.scalar_type() == at::kBFloat16 && cache2.is_contiguous() &&
         cache2.numel() >= slots * inter && moe::aligned16(cache2) &&
         cache3.scalar_type() == at::kBFloat16 && cache3.dim() == 2 && cache3.size(0) == slots &&
         cache3.size(1) == hidden && cache3.stride(1) == 1 && cache3.stride(0) % 8 == 0 &&
         moe::aligned16(cache3) && qa.stride(1) == 1 && qa.stride(0) % 16 == 0 &&
         slots * inter + 64 < (int64_t(1) << 32) && op_registered("strix::moe_w8a8_pair");
}

at::TensorOptions on(CT x, at::ScalarType dtype) {
  // torch.empty(..., dtype=dtype, device=x.device)
  return at::TensorOptions().dtype(dtype).device(x.device());
}

// moe_int8_decode_run: StrixInt8Experts._apply_decode up to moe_sum. Both
// expert GEMMs on moe_w8a8_decode, routed from topk_ids, into cache2 [slots,
// N / 2] and cache3 [slots, K].
void int8_decode_run(CT cache2_in, CT cache3_in, CT x, COT a1q, CT w1, CT w2, CT s1, CT s2,
                     CT topk_weights, CT topk_ids, bool router_w_on_input, bool hadamard128,
                     bool w8a16) {
  TORCH_CHECK_VALUE(topk_ids.dim() == 2, "moe_int8_decode_run: topk_ids must be [tokens, top_k]");
  const int64_t top_k = topk_ids.size(1);
  const int64_t e = w1.size(0), n = w1.size(1), k = w2.size(1);
  Tensor ids = topk_ids;
  if (ids.scalar_type() != at::kInt || !ids.is_contiguous()) ids = ids.to(at::kInt).contiguous();
  Tensor x_in = x;
  std::optional<Tensor> x_scale;
  if (hadamard128) {
    TORCH_CHECK_VALUE(x.scalar_type() == at::kBFloat16,
                      "moe_int8_decode_run: hadamard128 requires bf16 activations");
    x_in = at::empty_like(x);
    kHadamard128(x, x_in);
  } else if (!w8a16 && x.scalar_type() == at::kChar) {
    TORCH_CHECK_VALUE(a1q.has_value(), "moe_int8_decode_run: int8 activations need a1q_scale");
    x_scale = a1q->reshape(-1).contiguous();
  }
  Tensor cache2 = cache2_in;
  if (w8a16) {
    TORCH_CHECK_VALUE(x_in.scalar_type() == at::kBFloat16,
                      "moe_int8_decode_run: w8a16 requires bf16 activations");
    kMoeDecode(cache2, x_in, w1, s1.reshape({e, n}), ids, std::nullopt, top_k, "i8_w8a16",
               "silu");
  } else {
    kW8a8Decode(cache2, x_in, x_scale, w1, s1.reshape({e, n}), ids, std::nullopt, top_k, true);
  }
  if (hadamard128) kHadamard128(cache2, cache2);
  Tensor cache3 = cache3_in;
  std::optional<Tensor> weights;
  if (!router_w_on_input) weights = topk_weights.reshape(-1).to(at::kFloat).contiguous();
  if (w8a16) {
    kMoeDecode(cache3, cache2, w2, s2.reshape({e, k}), ids, weights, 1, "i8_w8a16", "none");
  } else {
    kW8a8Decode(cache3, cache2, std::nullopt, w2, s2.reshape({e, k}), ids, weights, 1, false);
  }
}

// moe_int8_prefill_run: StrixInt8Experts._apply_w8a8_prefill after
// moe_align_block_size and up to moe_sum: per-token int8 activations (or bf16
// when w8a16=true), both expert GEMMs.
void int8_prefill_run(CT cache2_in, CT cache3_in, CT x, COT a1q, CT w1, CT w2, CT s1, CT s2,
                      CT sorted_ids, CT expert_ids, CT num_post, CT topk_weights, CT topk_ids,
                      int64_t bm, int64_t bn, bool router_w_on_input, bool hadamard128,
                      bool w8a16) {
  TORCH_CHECK_VALUE(topk_ids.dim() == 2,
                    "moe_int8_prefill_run: topk_ids must be [tokens, top_k]");
  const int64_t tokens = topk_ids.size(0), top_k = topk_ids.size(1);
  const int64_t e = w1.size(0), n = w1.size(1), k = w2.size(1);
  if (w8a16) {
    TORCH_CHECK_VALUE(x.scalar_type() == at::kBFloat16,
                      "moe_int8_prefill_run: w8a16 requires bf16 activations");
    Tensor a_in = x;
    if (hadamard128) {
      a_in = at::empty_like(x);
      kHadamard128(x, a_in);
    }
    Tensor cache2 = cache2_in;
    kGemmI8W8a16(cache2, a_in, w1, s1.reshape({e, n}), sorted_ids, expert_ids, num_post,
                 std::nullopt, top_k, bm, bn, true, "silu");
    if (hadamard128) kHadamard128(cache2, cache2);
    Tensor cache3 = cache3_in;
    std::optional<Tensor> weights;
    if (!router_w_on_input) weights = topk_weights.reshape(-1).to(at::kFloat).contiguous();
    kGemmI8W8a16(cache3, cache2, w2, s2.reshape({e, k}), sorted_ids, expert_ids, num_post,
                 weights, 1, bm, bn, false, "silu");
    return;
  }
  Tensor qa, sa;
  if (hadamard128) {
    TORCH_CHECK_VALUE(x.scalar_type() == at::kBFloat16,
                      "moe_int8_prefill_run: hadamard128 requires bf16 activations");
    Tensor x_rot = at::empty_like(x);
    kHadamard128(x, x_rot);
    qa = at::empty(x.sizes(), on(x, at::kChar));
    sa = at::empty({tokens}, on(x, at::kFloat));
    kActQuantTokI8(x_rot, qa, sa);
  } else if (x.scalar_type() == at::kChar) {
    TORCH_CHECK_VALUE(a1q.has_value(), "moe_int8_prefill_run: int8 activations need a1q_scale");
    qa = x;
    sa = a1q->reshape(-1).contiguous();
  } else {
    qa = at::empty(x.sizes(), on(x, at::kChar));
    sa = at::empty({tokens}, on(x, at::kFloat));
    kActQuantTokI8(x, qa, sa);
  }
  const int64_t slots = tokens * top_k;
  Tensor cache2 = cache2_in;
  if (!hadamard128 && w8a8_pair_ok(cache2, cache3_in, qa, w1, w2, slots, bm, bn)) {
    Tensor cache3 = cache3_in;
    std::optional<Tensor> weights;
    if (!router_w_on_input) weights = topk_weights.reshape(-1).to(at::kFloat).contiguous();
    kMoeW8a8Pair(cache2, cache3, qa, sa, w1, w2, s1.reshape({e, n}), s2.reshape({e, k}),
                 sorted_ids, expert_ids, num_post, weights, top_k, bm, bn);
    return;
  }
  kGemmW8a8(cache2, qa, sa, w1, s1.reshape({e, n}), sorted_ids, expert_ids, num_post,
            std::nullopt, top_k, bm, bn, true);
  if (hadamard128) kHadamard128(cache2, cache2);
  // The w2 input, quantized per row as vLLM quantizes its silu_and_mul output
  // for the second Triton GEMM.
  Tensor q2 = at::empty({slots, n / 2}, on(x, at::kChar));
  Tensor sq2 = at::empty({slots}, on(x, at::kFloat));
  kActQuantTokI8(cache2, q2, sq2);
  Tensor cache3 = cache3_in;
  std::optional<Tensor> weights;
  if (!router_w_on_input) weights = topk_weights.reshape(-1).to(at::kFloat).contiguous();
  kGemmW8a8(cache3, q2, sq2, w2, s2.reshape({e, k}), sorted_ids, expert_ids, num_post, weights, 1,
            bm, bn, false);
}

// ---- op kernels --------------------------------------------------------------------

std::optional<Tensor> fp8_scales_op(CT w, CT s, at::OptionalIntArrayRef block) {
  return fp8_scales(w, s, block);
}

std::vector<int64_t> w8a8_blocks_op(int64_t tokens, int64_t top_k, int64_t num_experts) {
  return w8a8_blocks(tokens, top_k, num_experts).list();
}

// Meta: the run ops write into the caller's workspaces and return nothing.
void fp8_run_meta(CT, CT, CT, CT, CT, CT, CT, at::OptionalIntArrayRef, CT, CT, COT, COT, COT,
                  int64_t, int64_t, int64_t, c10::string_view, bool, bool, bool) {}
void int8_decode_run_meta(CT, CT, CT, COT, CT, CT, CT, CT, CT, CT, bool, bool, bool) {}
void int8_prefill_run_meta(CT, CT, CT, COT, CT, CT, CT, CT, CT, CT, CT, CT, CT, int64_t, int64_t,
                           bool, bool, bool) {}

// strix._C.MOE_FP8_* / MOE_INT8_*: the route numbers the Python classes
// compare the plan's with, and moe_gemm_w8a8's tiles (strix_vllm.moe keeps
// its _W8A8_TILES copy for bench/ and tests/).
void add_moe_fp8_int8(pybind11::module_& m) {
  m.attr("MOE_FP8_ROUTE_TRITON") = static_cast<int64_t>(kFp8Triton);
  m.attr("MOE_FP8_ROUTE_DECODE") = static_cast<int64_t>(kFp8Decode);
  m.attr("MOE_FP8_ROUTE_GEMM") = static_cast<int64_t>(kFp8Gemm);
  m.attr("MOE_INT8_ROUTE_TRITON") = static_cast<int64_t>(kInt8Triton);
  m.attr("MOE_INT8_ROUTE_DECODE") = static_cast<int64_t>(kInt8Decode);
  m.attr("MOE_INT8_ROUTE_PREFILL") = static_cast<int64_t>(kInt8Prefill);
  pybind11::tuple tiles(std::size(kW8a8Tiles));
  for (size_t i = 0; i < std::size(kW8a8Tiles); ++i)
    tiles[i] = pybind11::make_tuple(kW8a8Tiles[i].bm, kW8a8Tiles[i].bn);
  m.attr("MOE_INT8_W8A8_TILES") = tiles;
}

}  // namespace
}  // namespace strix::moe_q

STRIX_PY_REGISTER(strix::moe_q::add_moe_fp8_int8);

TORCH_LIBRARY_FRAGMENT(strix, m) {
  // StrixFp8Experts._scales: the scales the FP8 kernels take, or None.
  m.def("moe_fp8_scales(Tensor w, Tensor s, int[]? block) -> Tensor?");
  // (route: MOE_FP8_ROUTE_*, block_m, block_n, why: the warning without the
  // shapes, "" when the strix path is taken).
  m.def(
      "moe_fp8_plan(Tensor x, Tensor w1, Tensor w2, Tensor? s1, Tensor? s2, Tensor topk_ids, "
      "int[]? block, str activation, bool raw, bool raw_w2, bool decode_on, str gates) -> "
      "(int, int, int, str)");
  m.def(
      "moe_fp8_run(Tensor(a!) cache2, Tensor(b!) cache3, Tensor x, Tensor w1, Tensor w2, "
      "Tensor s1, Tensor s2, int[]? block, Tensor topk_weights, Tensor topk_ids, "
      "Tensor? sorted_ids, Tensor? expert_ids, Tensor? num_post, int route, int block_m, "
      "int block_n, str activation, bool router_w_on_input, bool raw, bool raw_w2) -> ()");
  // The int8 prefill tile (a policy op: no tensors, key
  // CompositeExplicitAutograd).
  m.def("moe_w8a8_blocks(int tokens, int top_k, int num_experts) -> int[]");
  // (route: MOE_INT8_ROUTE_*, block_m, block_n, why: one warning line per
  // route refused, without the shapes).
  m.def(
      "moe_int8_plan(Tensor x, Tensor? a1q_scale, Tensor? a2_scale, Tensor w1, Tensor w2, "
      "Tensor? s1, Tensor? s2, Tensor topk_ids, bool decode_on, bool prefill_on, str gates, "
      "bool hadamard128=False, bool w8a16=False) -> "
      "(int, int, int, str)");
  m.def(
      "moe_int8_decode_run(Tensor(a!) cache2, Tensor(b!) cache3, Tensor x, Tensor? a1q_scale, "
      "Tensor w1, Tensor w2, Tensor s1, Tensor s2, Tensor topk_weights, Tensor topk_ids, "
      "bool router_w_on_input, bool hadamard128=False, bool w8a16=False) -> ()");
  m.def(
      "moe_int8_prefill_run(Tensor(a!) cache2, Tensor(b!) cache3, Tensor x, Tensor? a1q_scale, "
      "Tensor w1, Tensor w2, Tensor s1, Tensor s2, Tensor sorted_ids, Tensor expert_ids, "
      "Tensor num_post, Tensor topk_weights, Tensor topk_ids, int block_m, int block_n, "
      "bool router_w_on_input, bool hadamard128=False, bool w8a16=False) -> ()");
}

// Every backend: plain ATen calls and ops through the dispatcher. On meta
// tensors the plans and moe_fp8_scales run as written (sizes are concrete
// there; they run outside any torch.compile trace, inside vLLM's opaque MoE
// op).
TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  namespace q = strix::moe_q;
  m.impl("moe_fp8_scales", &q::fp8_scales_op);
  m.impl("moe_fp8_plan", &q::fp8_plan);
  m.impl("moe_fp8_run", &q::fp8_run);
  m.impl("moe_w8a8_blocks", &q::w8a8_blocks_op);
  m.impl("moe_int8_plan", &q::int8_plan);
  m.impl("moe_int8_decode_run", &q::int8_decode_run);
  m.impl("moe_int8_prefill_run", &q::int8_prefill_run);
}

// FakeTensorMode and torch.compile: the run ops only mutate their workspaces.
TORCH_LIBRARY_IMPL(strix, Meta, m) {
  namespace q = strix::moe_q;
  m.impl("moe_fp8_run", &q::fp8_run_meta);
  m.impl("moe_int8_decode_run", &q::int8_decode_run_meta);
  m.impl("moe_int8_prefill_run", &q::int8_prefill_run_meta);
}
