// SPDX-License-Identifier: GPL-3.0-only
// W8A16 (compressed-tensors uint8b128) and W4A16 (uint4b8) linears on gfx1151:
// the per-call routing of python/strix_vllm/linear.py (frozen copy:
// tests/legacy/linear.py), ported line by line. tests/test_dispatch_wna16.py
// compares the choices with the frozen Python over a generated grid.
//
// Decode (M <= 5) runs strix::w8a16_skinny_gemm on the int8 weights; larger M
// runs strix::w8a8_wmma_gemm (activations quantized per 128-element group
// inside the op, native iu8 WMMA), or with STRIX_ENABLE=w8a16_stream 9-64 rows
// strix::w8a16_stream_gemm (bf16 activations). 32-element weight groups have
// no W8 WMMA kernel, so above 5 rows they decode the weight and run
// hipBLASLt. Weights are stored once as uint8 [N, K] (raw byte - 128 is the
// signed value) with row strides moved off the 1 KiB-multiple cliff
// (pack_w8_rows). Moved from the fork's RDNAHybridW8A16LinearKernel.
//
// W4A16 keeps vLLM's packed int4 buffer: decode and small verify steps run
// strix::w4a16_skinny_gemm, from 8 (group 128) or 9 (group 32 / 64) rows to 64
// strix::w4a16_stream_gemm (both fp16/bf16 activations), larger M
// strix::w4a8_wmma_gemm (int8 activations).
//
// Ops (all functional; Meta kernels read sizes through sym_size only):
//   linear_w8a16 / linear_w4a16 (x, w_q, w_s, bias, cu_count, group_size)
//       the two apply functions, replacing vllm::strix_w8a16_apply and
//       vllm::strix_w4a16_apply. Kernels are called through the dispatcher
//       (OpHandle), so a hot-A/B override of any of them reaches these callers;
//       the M <= 5 branch of W4A16 calls vLLM's _rocm_C::wvSplitK_int4_g the
//       same way.
//   linear_w8a16_choose / linear_w4a16_choose (same arguments) -> (kernel, cfg)
//       the decision the apply op takes for these tensors, from the same
//       function (kernel is the op's name, "dequant_linear" for the decoded
//       32-element-group path, "error" when no kernel can run the layout; cfg
//       is the cfg argument of the skinny / stream ops, else 0).
//   w4_skinny_cfg(m, n), w8a16_stream_ok(m, group_size, x_bf16, s_bf16),
//   w4a16_stream_ok(x, w_q, w_s, group_size): the policies, small ops of their
//       own that the apply ops call through the dispatcher, so a candidate can
//       override one. The first two take no tensor, so they dispatch to
//       CompositeExplicitAutograd; the third has tensors, so an override of
//       it goes at the CUDA key like the kernels'.
// The W8A8 scale cache and pack_w8_rows are common.h's (strix::w8a8_scales,
// strix::pack_w8_rows).
//
// Environment (plan D6): STRIX_DISABLE=w4a16_stream, STRIX_ENABLE=w8a16_stream
// (and STRIX_DISABLE=w8a16_stream) and STRIX_W8A16_STREAM_MIN are read at the
// first call that needs them and then kept, as the module-level caches of the
// Python they replace were; dispatch_init("linear") makes the next call read
// them again (a fresh import).
#include <torch/library.h>

#include <atomic>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>

#include "dispatch/common.h"

namespace strix::linear {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;
using env::Parse;
using env::When;

constexpr int64_t kMaxSkinnyBatchSize = 5;
constexpr int64_t kW8SkinnyMaxRows = 8;
constexpr int64_t kW4A16MinM = 128;

// W4A16: up to this many rows run strix::w4a16_skinny_gemm (bf16/fp16
// activations, every weight byte read once for all rows) on the shapes the
// stream op does not take (kW4StreamMinRows for the others); above it the
// W4A8 WMMA op. The decode step and a speculative verify step (4-8 rows per
// sequence) are a pure weight stream; the WMMA op (16-row tile, a separate
// int8 activation pass) took 209 us there against 141 us for vLLM's skinny
// kernel on the 27B's in_proj_qkv at 8 rows. From 15 rows the WMMA op is
// faster (bench/kernels/w4a16_skinny.py). Against vLLM's wvSplitK_int4_g up
// to 5 rows (the dispatch before this kernel), 27B AWQ INT4 decode 73.2 ->
// 68.9 ms/step.
constexpr int64_t kW4SkinnyMaxRows = 14;

// W4A16: up to this many rows (a speculative verify step with several
// requests) run strix::w4a16_stream_gemm: bf16/fp16 activations on the WMMA,
// every weight byte read once for all rows, straight into registers. Its
// rows from 15 on ran on the W4A8 WMMA op before, which quantizes the
// activations to int8 per (row, 128-group) in a separate pass and stages the
// weights through LDS (all linears of a 27B AWQ INT4 step, lm_head included, in the
// architecture profiler: 98.1 / 107.0 / 138.5 ms at 16 / 32 / 64 rows against
// 64.3 at 1 row).
constexpr int64_t kW4StreamMaxRows = 64;
// ... and from this many rows on (by group size), where its flat cost per
// step passes the skinny op's, which grows with the rows
// (bench/kernels/w4a16_stream.py, W4 linears per step, us, stream / skinny:
// 27B AWQ group 128 at 7 rows 58,124 / 56,805, at 8 58,283 / 58,948, at 14
// 58,582 / 73,518; 31B QAT group 32 at 8 rows 71,240 / 70,584, at 9 71,452 /
// 77,755, at 14 71,719 / 93,059).
// Group 64 has no checkpoint here and takes group 32's.
int64_t w4_stream_min_rows(int64_t group_size) {
  switch (group_size) {
    case 128:
      return 8;
    case 64:
    case 32:
      return 9;
    default:
      return kW4StreamMaxRows + 1;  // W4_STREAM_MIN_ROWS.get(group, MAX + 1)
  }
}
// The stream op runs N / 128 workgroups of 8 waves, a wave per 16 output
// columns (split-K over up to 4 workgroups when N / 128 fills the WGPs
// unevenly); below this N there are too few waves to keep the weight stream
// busy, and the skinny / W4A8 ops keep those shapes.
constexpr int64_t kW4StreamMinN = 2048;

// W8A16 rows kW8StreamMinRows..kW8StreamMaxRows (batched decode, speculative
// verify) on strix::w8a16_stream_gemm: bf16 activations and the exact
// dequantized weight on the WMMA, every weight byte read once for all rows.
// Default on up to 64 rows (32 under STRIX_ENABLE=w8a16_w8a8 where W8A8 WMMA
// takes over); STRIX_DISABLE=w8a16_stream disables; STRIX_W8A16_STREAM_MIN
// moves the lower bound.
constexpr int64_t kW8StreamMaxRows = 64;
constexpr int64_t kW8StreamMaxRowsW8a8 = 32;

// ---- first-call environment -------------------------------------------------

// A boolean decided at the first call and kept (the Python module caches
// `_W4_STREAM_ON` and `_W8_STREAM["on"]`): registered with the env groups, so
// dispatch_init("linear") forgets it.
class FlagVar final : public env::VarBase {
 public:
  using Fn = bool (*)();
  FlagVar(const char* name, Fn fn) : VarBase("linear", name, When::kFirstCall), fn_(fn) {}
  bool get() {
    if (loaded_.load(std::memory_order_acquire)) return value_.load(std::memory_order_relaxed);
    refresh();
    return value_.load(std::memory_order_relaxed);
  }
  void refresh() override {
    value_.store(fn_(), std::memory_order_relaxed);
    loaded_.store(true, std::memory_order_release);
  }
  void reset() override { loaded_.store(false, std::memory_order_release); }

 private:
  const Fn fn_;
  std::atomic<bool> loaded_{false};
  std::atomic<bool> value_{false};
};

// not disabled("w4a16_stream") and hasattr(torch.ops.strix, "w4a16_stream_gemm")
FlagVar kW4StreamOn{"STRIX_DISABLE", [] {
                      return !env::disabled("w4a16_stream") &&
                             op_registered("strix::w4a16_stream_gemm");
                    }};
// not disabled("w8a16_stream") and hasattr(torch.ops.strix, "w8a16_stream_gemm")
FlagVar kW8StreamOn{"STRIX_DISABLE", [] {
                      return !env::disabled("w8a16_stream") &&
                             op_registered("strix::w8a16_stream_gemm");
                    }};
// Opt-in STRIX_ENABLE=w8a16_w8a8: use lossy int8-activation w8a8_wmma_gemm on
// W8A16 prefill instead of lossless w8a16_dequant + hipBLASLt.
FlagVar kW8UseW8a8{"STRIX_ENABLE", [] {
                     return env::enabled("w8a16_w8a8") && !env::disabled("w8a16_w8a8");
                   }};
// int(os.environ.get("STRIX_W8A16_STREAM_MIN", "") or 9), 9 on ValueError
env::Var<int64_t> kW8StreamMin{"linear", "STRIX_W8A16_STREAM_MIN", 9, Parse::kFallback,
                               When::kFirstCall};

// ---- the kernels and policies, through the dispatcher -----------------------
//
// The C++ signatures are those of the registered kernels (torch_ops.cpp;
// vLLM's csrc/rocm/torch_bindings.cpp for wvSplitK_int4_g).
using Gemm = Tensor(CT, CT, CT, COT, int64_t, int64_t);
const OpHandle<Gemm> kW8Skinny{"strix::w8a16_skinny_gemm"};
const OpHandle<Gemm> kW8Stream{"strix::w8a16_stream_gemm"};
const OpHandle<Tensor(CT, CT, int64_t)> kW8Dequant{"strix::w8a16_dequant"};
const OpHandle<Tensor(CT, CT, CT)> kW8a8Wmma{"strix::w8a8_wmma_gemm"};
const OpHandle<Gemm> kW4Skinny{"strix::w4a16_skinny_gemm"};
const OpHandle<Gemm> kW4Stream{"strix::w4a16_stream_gemm"};
const OpHandle<Tensor(CT, CT, CT, COT, int64_t)> kW4Wmma{"strix::w4a16_wmma_gemm"};
const OpHandle<Tensor(CT, CT, int64_t)> kW4Dequant{"strix::w4a16_dequant"};
const OpHandle<Tensor(CT, CT, CT)> kW4a8Wmma{"strix::w4a8_wmma_gemm"};
// _rocm_C::wvSplitK_int4_g(in_a, in_b, in_scale, in_zero_points, in_bias,
// CuCount, group_size); looked up at the first call that needs it (vLLM
// registers it when its ROCm library loads, after _C.so).
const OpHandle<Tensor(CT, CT, CT, COT, COT, int64_t, int64_t)> kWvSplitKInt4G{
    "_rocm_C::wvSplitK_int4_g"};

const OpHandle<int64_t(int64_t, int64_t)> kW4SkinnyCfg{"strix::w4_skinny_cfg"};
const OpHandle<bool(int64_t, int64_t, bool, bool)> kW8StreamOk{"strix::w8a16_stream_ok"};
const OpHandle<bool(CT, CT, CT, int64_t)> kW4StreamOk{"strix::w4a16_stream_ok"};

// ---- policies -----------------------------------------------------------------

// w4a16_skinny_gemm's tile for M rows (bit 0: one output row per wave instead
// of four, bit 1: 64 KiB activation chunks instead of 32 KiB; -1: the op's own
// choice, which takes one row per wave for small N). From
// bench/kernels/w4a16_skinny.py on the 27B AWQ linears, summed over a step
// (ms): 1 row 52.3 for cfg 3 against 55.9 for -1, 3 rows 53.1 (cfg 1) against
// 55.5, 4-7 rows cfg 2 (54.0-57.1 against 55.6-58.3), from 8 rows -1; from 15
// rows the W4A8 op wins (76.7 against 78.5).
int64_t w4_skinny_cfg(int64_t m, int64_t n) {
  if (m <= 2) return 3;
  if (m == 3) return 1;
  if (m <= 7 && n >= 4096) return 2;
  return -1;
}

// Whether strix::w8a16_stream_gemm takes this W8A16 call: opted in, rows in
// range, bf16 activations and scales, group 128 or per channel.
bool w8a16_stream_ok(int64_t m, int64_t group_size, bool x_bf16, bool s_bf16) {
  if (!kW8StreamOn.get()) return false;
  const int64_t max_rows = kW8UseW8a8.get() ? kW8StreamMaxRowsW8a8 : kW8StreamMaxRows;
  return kW8StreamMin.get() <= m && m <= max_rows && (group_size == 0 || group_size == 128) &&
         x_bf16 && s_bf16;
}

// Whether strix::w4a16_stream_gemm takes this call (rows checked by the
// caller): group 32 / 64 / 128 scales in the activation dtype, contiguous
// along K, K % 256 == 0, N >= kW4StreamMinN.
bool w4a16_stream_ok(CT x, CT w_q, CT w_s, int64_t group_size) {
  if (!kW4StreamOn.get() || (group_size != 32 && group_size != 64 && group_size != 128))
    return false;
  const int64_t gps = 256 / group_size;  // scales per 256-k stage and row
  return w_q.size(0) >= kW4StreamMinN && (2 * w_q.size(1)) % 256 == 0 &&
         w_s.scalar_type() == x.scalar_type() && w_s.dim() == 2 && w_s.stride(1) == 1 &&
         w_s.stride(0) % gps == 0 &&
         (w_s.is_meta() ||
          reinterpret_cast<uintptr_t>(w_s.data_ptr()) % static_cast<uintptr_t>(2 * gps) == 0);
}

// ---- choices ------------------------------------------------------------------

// `x.stride(1) != 1 or x.stride(0) % 8 or x.data_ptr() % 16`: the activation
// layout the stream and W4 skinny ops need (is_meta has no storage to align).
bool x_needs_copy(CT x) {
  return x.stride(1) != 1 || x.stride(0) % 8 != 0 ||
         (!x.is_meta() && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 != 0);
}

void check_2d(const char* op, CT x, CT w_q) {
  TORCH_CHECK_VALUE(x.dim() == 2 && w_q.dim() == 2, op, ": expected 2-D x [M, K] and w_q [N, K], got ",
                    x.dim(), "-D and ", w_q.dim(), "-D");
}

enum class W8Kind { kStream, kSkinny, kDequant, kWmma, kError };
struct W8Plan {
  W8Kind kind;
  std::optional<Tensor> scales;  // kWmma
};

// W8A16 keeps 16-bit activations across every batch size by default:
//   - 1..5 (and 6..8 when dtype/group match): w8a16_skinny_gemm
//   - 9..64 (bf16, group 0 / 128): w8a16_stream_gemm
//   - group 32 and prefill M > 64 (or any M not taken above): w8a16_dequant +
//     hipBLASLt (lossless 16-bit activations, avoiding int8 activation
//     quantization on outlier-heavy late layers of GSQ/W8A16 models).
// Opt-in STRIX_ENABLE=w8a16_w8a8 selects w8a8_wmma_gemm for group 0 / 128.
W8Plan plan_w8a16(CT x, CT w_q, CT w_s, int64_t group_size) {
  const int64_t m = x.size(0);
  const bool use_w8a8 = kW8UseW8a8.get();
  if (kW8StreamOk(m, group_size, x.scalar_type() == at::kBFloat16,
                  w_s.scalar_type() == at::kBFloat16))
    return {W8Kind::kStream, std::nullopt};
  if (m <= kMaxSkinnyBatchSize) return {W8Kind::kSkinny, std::nullopt};
  if (!use_w8a8 && m <= kW8SkinnyMaxRows && w_s.scalar_type() == x.scalar_type() &&
      (group_size == 0 || group_size == 32 || group_size == 64 || group_size == 128))
    return {W8Kind::kSkinny, std::nullopt};
  if (group_size == 32) return {W8Kind::kDequant, std::nullopt};
  if (!use_w8a8) {
    const int64_t n = w_q.size(0), k = w_q.size(1);
    const bool ok =
        k % kW8A8GroupSize == 0 &&
        ((group_size == 0 && w_s.numel() == n) ||
         (group_size == kW8A8GroupSize && w_s.dim() == 2 && w_s.size(0) == n &&
          w_s.size(1) == k / kW8A8GroupSize));
    if (!ok) return {W8Kind::kError, std::nullopt};
    return {W8Kind::kDequant, std::nullopt};
  }
  auto s = w8a8_scales(w_q, w_s, group_size, std::nullopt, {kW8A8GroupSize});
  if (!s) return {W8Kind::kError, std::nullopt};
  return {W8Kind::kWmma, std::move(s)};
}

Tensor add_bias(Tensor out, COT bias) { return bias ? out + *bias : out; }

// add_bias(at::linear(x, w)): the hipBLASLt GEMM on a decoded weight, in
// kSliceRows-row slices when K >= kSliceMinK and M > kSliceRows (hipBLASLt
// drops from ~41 to ~29 TFLOPS past ~1K rows on the long-K linears, e.g. the
// group-32 gemma-4-31B MLP down; the rule of linear_fp8, dispatch/common.h).
// The bias is added once, on the whole output.
Tensor dequant_linear(CT x, CT w, COT bias) {
  const int64_t m = x.size(0);
  Tensor out;
  if (slice_gemm(m, x.size(1))) {
    out = x.new_empty({m, w.size(0)});
    for (int64_t i = 0; i < m; i += kSliceRows)
      out.slice(0, i, i + kSliceRows).copy_(at::linear(x.slice(0, i, i + kSliceRows), w));
  } else {
    out = at::linear(x, w);
  }
  return add_bias(std::move(out), bias);
}

[[noreturn]] void w8_error(CT w_q, int64_t group_size) {
  std::ostringstream s;
  s << "strix W8A16: W8A8 path cannot run N=" << w_q.size(0) << " K=" << w_q.size(1)
    << " group_size=" << group_size;
  throw std::runtime_error(s.str());
}

Tensor linear_w8a16(CT x_in, CT w_q, CT w_s, COT bias, int64_t cu_count, int64_t group_size) {
  check_2d("linear_w8a16", x_in, w_q);
  if (x_in.size(0) == 0) return at::empty({0, w_q.size(0)}, x_in.options());
  Tensor x = x_in;
  W8Plan p = plan_w8a16(x, w_q, w_s, group_size);
  switch (p.kind) {
    case W8Kind::kStream:
      if (x_needs_copy(x)) x = x.clone(at::MemoryFormat::Contiguous);
      return kW8Stream(x, w_q, w_s, bias, group_size, -1);
    case W8Kind::kSkinny:
      return kW8Skinny(w_q, x.contiguous(), w_s, bias, cu_count, group_size);
    case W8Kind::kDequant: {
      const int64_t n = w_q.size(0), k = w_q.size(1);
      const auto dt = x.scalar_type();
      Tensor s = w_s.scalar_type() == dt ? w_s : w_s.to(dt);
      if (group_size == 0 && s.dim() == 2 && s.size(1) == 1) s = s.reshape({n});
      if (!s.is_contiguous()) s = s.contiguous();
      Tensor w;
      if (w_q.is_cuda() && (dt == at::kBFloat16 || dt == at::kHalf) && w_q.stride(1) == 1 &&
          w_q.stride(0) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w_q.data_ptr()) % 16 == 0 && k % 16 == 0 &&
          op_registered("strix::w8a16_dequant")) {
        w = kW8Dequant(w_q, s, group_size);
      } else if (group_size == 0) {
        w = w_q.to(dt).contiguous();
        w.sub_(128).mul_(s.reshape({n, 1}));
      } else {
        // pack_w8_rows pads row strides when K % 1024 == 0, so cast to contiguous
        // activation dtype first before viewing into groups.
        w = w_q.to(dt).contiguous().view({n, k / group_size, group_size});
        w.sub_(128).mul_(s.reshape({n, k / group_size, 1}));
        w = w.reshape({n, k});
      }
      return dequant_linear(x, w, bias);
    }
    case W8Kind::kWmma:
      return add_bias(kW8a8Wmma(w_q, x.contiguous(), *p.scales), bias);
    case W8Kind::kError:
      break;
  }
  w8_error(w_q, group_size);
}

std::tuple<std::string, int64_t> w8a16_choose(CT x, CT w_q, CT w_s, COT, int64_t,
                                              int64_t group_size) {
  check_2d("linear_w8a16_choose", x, w_q);
  switch (plan_w8a16(x, w_q, w_s, group_size).kind) {
    case W8Kind::kStream:
      return {"w8a16_stream_gemm", -1};
    case W8Kind::kSkinny:
      return {"w8a16_skinny_gemm", 0};
    case W8Kind::kDequant:
      return {"w8a16_dequant", 0};
    case W8Kind::kWmma:
      return {"w8a8_wmma_gemm", 0};
    case W8Kind::kError:
      break;
  }
  return {"error", 0};
}

enum class W4Kind { kSkinny, kStream, kWvSplitK, kDequant, kWmma, kW4a8, kError };
struct W4Plan {
  W4Kind kind;
  int64_t cfg = 0;               // kSkinny: w4_skinny_cfg; kStream: -1
  std::optional<Tensor> scales;  // kW4a8
};

// linear._w4_apply_impl's branches, in its order. `x_copy` reports whether the
// skinny / stream ops need the activation cloned.
W4Plan plan_w4a16(CT x, CT w_q, CT w_s, int64_t group_size) {
  const int64_t m = x.size(0);
  const int64_t k = 2 * w_q.size(1);
  if (k % kW8A8GroupSize != 0) {
    // K % 128 != 0 (e.g. K = 576 or 1088 with group_size = 32): stream / WMMA /
    // W4A8 ops require K % 128 == 0, while w4a16_skinny_gemm and w4a16_dequant
    // handle K % 64 == 0 with bf16 scales.
    if (group_size == 32 && k % 64 == 0 && w_s.scalar_type() == at::kBFloat16) {
      // w4a16_skinny_gemm supports up to 16 rows (avoiding weight materialization
      // at b=16 decode / DFlash2 n=4 verify where w4a16_stream_gemm cannot run).
      if (m <= 16 && x.scalar_type() == at::kBFloat16)
        return {W4Kind::kSkinny, kW4SkinnyCfg(m, w_q.size(0)), std::nullopt};
      return {W4Kind::kDequant, 0, std::nullopt};
    }
    if (m <= kMaxSkinnyBatchSize) return {W4Kind::kWvSplitK, 0, std::nullopt};
    return {W4Kind::kError, 0, std::nullopt};
  }
  const bool stream = w4_stream_min_rows(group_size) <= m && m <= kW4StreamMaxRows &&
                      kW4StreamOk(x, w_q, w_s, group_size);
  if (m <= kW4SkinnyMaxRows && w_s.scalar_type() == x.scalar_type() && !stream)
    return {W4Kind::kSkinny, kW4SkinnyCfg(m, w_q.size(0)), std::nullopt};
  if (stream) return {W4Kind::kStream, -1, std::nullopt};
  if (m <= kMaxSkinnyBatchSize) return {W4Kind::kWvSplitK, 0, std::nullopt};
  // 32-element groups at prefill sizes: bf16-dequant WMMA (no per-group folds,
  // bf16 activations) is 1.16-1.24x the W4A8 op from M ~512; W4A8 stays ahead
  // for small M and for 128-element groups.
  if (group_size == 32 && x.size(0) > kW4A16MinM && w_s.scalar_type() == at::kBFloat16) {
    // Prefill M: decode the weight once and run hipBLASLt (1.10-1.41x the
    // fused tile from M 1024 on the gemma-31B shapes; same rule as MXFP4).
    if (mxfp4_use_dequant(x.size(0), x.size(1))) return {W4Kind::kDequant, 0, std::nullopt};
    return {W4Kind::kWmma, 0, std::nullopt};
  }
  static constexpr int64_t kGroups[] = {kW8A8GroupSize, 32};
  auto s = w8a8_scales(w_q, w_s, group_size == -1 ? 0 : group_size, 2 * w_q.size(1), kGroups);
  if (!s) return {W4Kind::kError, 0, std::nullopt};
  return {W4Kind::kW4a8, 0, std::move(s)};
}

Tensor linear_w4a16(CT x_in, CT w_q, CT w_s, COT bias, int64_t cu_count, int64_t group_size) {
  check_2d("linear_w4a16", x_in, w_q);
  if (x_in.size(0) == 0) return at::empty({0, w_q.size(0)}, x_in.options());
  Tensor x = x_in;
  W4Plan p = plan_w4a16(x, w_q, w_s, group_size);
  switch (p.kind) {
    case W4Kind::kSkinny:
      if (x_needs_copy(x)) x = x.clone(at::MemoryFormat::Contiguous);
      return kW4Skinny(x, w_q, w_s, bias, group_size, p.cfg);
    case W4Kind::kStream:
      if (x_needs_copy(x)) x = x.clone(at::MemoryFormat::Contiguous);
      return kW4Stream(x, w_q, w_s, bias, group_size, -1);
    case W4Kind::kWvSplitK:
      return kWvSplitKInt4G(w_q, x, w_s, std::nullopt, bias, cu_count, group_size);
    case W4Kind::kDequant:
      return dequant_linear(x, kW4Dequant(w_q, w_s, 32), bias);
    case W4Kind::kWmma:
      return kW4Wmma(x.contiguous(), w_q, w_s, bias, 32);
    case W4Kind::kW4a8:
      return add_bias(kW4a8Wmma(w_q, x.contiguous(), *p.scales), bias);
    case W4Kind::kError:
      break;
  }
  std::ostringstream s;
  s << "strix W4A16: W4A8 path cannot run N=" << w_q.size(0) << " K=" << 2 * w_q.size(1)
    << " group_size=" << group_size;
  throw std::runtime_error(s.str());
}

std::tuple<std::string, int64_t> w4a16_choose(CT x, CT w_q, CT w_s, COT, int64_t,
                                              int64_t group_size) {
  check_2d("linear_w4a16_choose", x, w_q);
  const W4Plan p = plan_w4a16(x, w_q, w_s, group_size);
  switch (p.kind) {
    case W4Kind::kSkinny:
      return {"w4a16_skinny_gemm", p.cfg};
    case W4Kind::kStream:
      return {"w4a16_stream_gemm", -1};
    case W4Kind::kWvSplitK:
      return {"wvSplitK_int4_g", 0};
    case W4Kind::kDequant:
      return {"w4a16_dequant", 0};
    case W4Kind::kWmma:
      return {"w4a16_wmma_gemm", 0};
    case W4Kind::kW4a8:
      return {"w4a8_wmma_gemm", 0};
    case W4Kind::kError:
      break;
  }
  return {"error", 0};
}

// ---- Meta -------------------------------------------------------------------------

// vllm's _apply_fake: x_2d.new_empty((x_2d.size(0), w_q.size(0))).
Tensor linear_meta(CT x, CT w_q, CT, COT, int64_t, int64_t) {
  return meta::new_empty(x, {x.sym_size(0), w_q.sym_size(0)});
}

}  // namespace
}  // namespace strix::linear

TORCH_LIBRARY_FRAGMENT(strix, m) {
  m.def(
      "linear_w8a16(Tensor x, Tensor w_q, Tensor w_s, Tensor? bias, int cu_count, "
      "int group_size) -> Tensor");
  m.def(
      "linear_w4a16(Tensor x, Tensor w_q, Tensor w_s, Tensor? bias, int cu_count, "
      "int group_size) -> Tensor");
  m.def(
      "linear_w8a16_choose(Tensor x, Tensor w_q, Tensor w_s, Tensor? bias, int cu_count, "
      "int group_size) -> (str, int)");
  m.def(
      "linear_w4a16_choose(Tensor x, Tensor w_q, Tensor w_s, Tensor? bias, int cu_count, "
      "int group_size) -> (str, int)");
  m.def("w4_skinny_cfg(int m, int n) -> int");
  m.def("w8a16_stream_ok(int m, int group_size, bool x_bf16, bool s_bf16) -> bool");
  m.def("w4a16_stream_ok(Tensor x, Tensor w_q, Tensor w_s, int group_size) -> bool");
}

// Every backend: the routing only calls other ops and ATen. Ops without a
// tensor argument dispatch to this key (so does everything on a Meta tensor
// that has no Meta kernel below: the choose ops).
TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  namespace sl = strix::linear;
  m.impl("linear_w8a16", &sl::linear_w8a16);
  m.impl("linear_w4a16", &sl::linear_w4a16);
  m.impl("linear_w8a16_choose", &sl::w8a16_choose);
  m.impl("linear_w4a16_choose", &sl::w4a16_choose);
  m.impl("w4_skinny_cfg", &sl::w4_skinny_cfg);
  m.impl("w8a16_stream_ok", &sl::w8a16_stream_ok);
  m.impl("w4a16_stream_ok", &sl::w4a16_stream_ok);
}

TORCH_LIBRARY_IMPL(strix, Meta, m) {
  m.impl("linear_w8a16", &strix::linear::linear_meta);
  m.impl("linear_w4a16", &strix::linear::linear_meta);
}
