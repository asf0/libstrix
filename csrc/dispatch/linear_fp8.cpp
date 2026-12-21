// SPDX-License-Identifier: GPL-3.0-only
// Block-scaled and per-channel FP8 (float8_e4m3fn) W8A16 linears on gfx1151:
// torch.ops.strix.linear_fp8 and its policy and load-time ops. Ported line by
// line from python/strix_vllm/fp8.py (frozen copy: tests/legacy/fp8.py);
// tests/test_dispatch_fp8.py compares the two.
//
// vLLM's ROCm path for these checkpoints (Qwen3.8-27B-FP8, `quant_method:
// fp8`) is TritonFp8BlockScaledMMKernel, which quantizes the activations to
// fp8 and runs a Triton block-scaled GEMM with no tuned config for this GPU:
// 0.6 tok/s decode on the 27B. gfx1151 has no fp8 WMMA, so the fp8 weights
// are decoded either way; these ops keep them as loaded (1 byte per weight)
// and leave the activations in bf16.
//
// - Small M, per shape (skinny_cfg): strix::fp8_skinny_gemm. The weight is
//   streamed once, the e4m3 bytes decoded in registers, the 128x128 block
//   scales read from the checkpoint's [ceil(N/128), K/128] table. kSkinny
//   holds, per measured shape, the fastest tile at each row count for as
//   long as it beats the WMMA tile; other shapes take it up to 5 rows with
//   the op's own tile rule. On fp16-unsafe models it runs on bf16
//   activations, which the kernel stages and accumulates natively.
// - M < kDequantMinM: strix::fp8_wmma_gemm_raw up to kRawMaxM rows (fp16
//   activations, integer-only FP8 decode, the block scale folded into the
//   fp32 accumulator), strix::fp8_wmma_gemm above (decodes to bf16 as it
//   stages). One weight pass up to M = 16 (the same time as the skinny
//   kernel), then one per m-block of the tile.
// - Larger M: strix::fp8_dequant decodes the weight to bf16 (exact) and
//   hipBLASLt runs the GEMM, as for MXFP4: 1.1-1.3x the fused tile from M 768
//   on the 27B shapes (bench/kernels/fp8_gemm.py), in kSliceRows-row slices
//   when K >= kSliceMinK.
//
// Per-output-channel checkpoints (compressed-tensors "channel" weights with
// dynamic per-token activations: Sage-A1.5, MiniCPM-V-4.7, gemma-4
// FP8-dynamic) take the same ops with an fp32 [N] scale, applied once per
// output; vLLM's choice there is the FP8 _scaled_mm kernel list, so
// StrixFp8ChannelMMKernel goes first in that one. K only needs to be a
// multiple of 64 on that path.
//
// The kernels are called through the dispatcher (OpHandle), so a hot-A/B
// override of fp8_skinny_gemm, fp8_wmma_gemm* or fp8_dequant reaches them, and
// so does one of fp8_skinny_cfg, the one decision a candidate patches.
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <string>
#include <tuple>

#include "dispatch/common.h"
#include "dispatch/pymodule.h"

namespace strix::fp8 {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;

// Rows the skinny kernel takes on a shape the table below does not list (the
// op's own tile rule, cfg -1).
constexpr int64_t kMaxSkinnyRows = 5;
// The op's row limit where its fp16-activation gate is open.
constexpr int64_t kMaxSkinnyRowsRaw = 16;
constexpr int64_t kDequantMinM = 768;
// The mid-size tile kernel with fp16 activations and the scale folded into the
// accumulator (fp8_wmma_gemm_raw): 20-29 % faster than the bf16-staging one at
// 24-128 rows, level at 256 and ~6 % slower from 768 (bench/kernels/fp8_gemm.py).
// STRIX_DISABLE=fp8_raw keeps the bf16 one throughout, as do models whose
// activations leave the fp16 range (strix_vllm.FP16_ACT_UNSAFE, gemma-4).
constexpr int64_t kRawMaxM = 256;
constexpr int64_t kBlock = 128;
// K granularity of the per-channel path (BK = 64 tiles; the scale is not
// blocked along K).
constexpr int64_t kChK = 64;

// Measured per shape (bench/kernels/fp8_skinny.py: CUDA graphs, cold
// weights, one run on gfx1151): (N, K, block scales) -> the
// fastest fp8_skinny_gemm cfg at 1, 2, ... rows, for as many rows as it beats
// the WMMA tile (fp8_wmma_gemm_raw; fp8_wmma_gemm on the fp16-unsafe gemma-4
// shapes) by more than 1 %. Past the entry's length the WMMA tile runs; an
// empty entry sends even one row there. Where the skinny kernel stops:
// Muse-Glimmer down_proj after 12 rows (673 vs 686 us at 12, 943 vs 686 at
// 16), gate_up after 8, qkv after 6; the 27B linears after 5-9 (best tile
// 1-8 % under WMMA up to there); N = 2048 / 2816 outputs never (one row:
// level with WMMA). Served Muse-Glimmer with DFlash 2 (16-row verify, one
// request): 25.2 tok/s with WMMA from 6 rows, 24.3 with the skinny kernel up
// to 8 rows on every shape, 16.9 up to 16.
struct SkinnyShape {
  int64_t n, k;
  bool block;
  int64_t rows;  // entries used of cfg
  std::array<int8_t, 12> cfg;
};
constexpr SkinnyShape kSkinny[] = {
    // Muse-Glimmer-30B FP8 (block): qkv, o_proj, gate_up, down_proj.
    {4608, 6656, true, 6, {1, 2, 4, 4, 1, 8}},
    {6656, 4096, true, 9, {7, 7, 1, 7, 1, 3, 3, 3, 3}},
    {39936, 6656, true, 8, {1, 10, 10, 4, 1, 8, 12, 12}},
    {6656, 19968, true, 12, {10, 4, 4, 4, 4, 4, 2, 5, 3, 3, 6, 3}},
    // Qwen3.8-27B FP8 (block): qkvz, out_proj / o_proj, gated qkv, gate_up,
    // down_proj, and the checkpoint's unmerged up / gate.
    {16384, 5120, true, 7, {7, 7, 4, 10, 11, 1, 8}},
    {5120, 6144, true, 6, {7, 4, 10, 4, 4, 2}},
    {14336, 5120, true, 7, {7, 7, 10, 10, 4, 1, 8}},
    {34816, 5120, true, 9, {7, 7, 1, 10, 11, 12, 8, 12, 6}},
    {5120, 17408, true, 5, {7, 1, 1, 9, 1}},
    {17408, 5120, true, 8, {1, 7, 4, 10, 4, 2, 8, 9}},
    // Qwen3.6-35B-A3B FP8 (block) dense linears: qkvz, out_proj / o_proj, qkv.
    {12288, 2048, true, 8, {7, 7, 7, 1, 10, 2, 2, 2}},
    {2048, 4096, true, 0, {}},
    {9216, 2048, true, 6, {7, 7, 4, 1, 10, 2}},
    // Sage-A1.5 / MiniCPM-V-4.7 FP8 (per channel), the same shapes.
    {12288, 2048, false, 9, {7, 1, 7, 7, 10, 2, 2, 2, 9}},
    {2048, 4096, false, 0, {}},
    {9216, 2048, false, 6, {7, 7, 7, 4, 4, 2}},
    // gemma-4-31B / 26B-A4B FP8-dynamic (per channel; fp16-unsafe, so at most
    // kMaxSkinnyRows rows run skinny).
    {16384, 5376, false, 7, {2, 2, 8, 11, 4, 8, 2}},
    {5376, 8192, false, 0, {}},
    {18432, 5376, false, 9, {8, 2, 8, 11, 2, 8, 2, 9, 3}},
    {5376, 16384, false, 1, {7}},
    {43008, 5376, false, 9, {8, 2, 8, 11, 4, 8, 2, 9, 3}},
    {5376, 21504, false, 6, {9, 10, 1, 10, 4, 1}},
    {8192, 2816, false, 6, {10, 2, 2, 4, 10, 2}},
    {2816, 4096, false, 0, {}},
    {4224, 2816, false, 5, {8, 2, 2, 8, 10}},
    {2816, 2112, false, 0, {}},
};

// skinny_cfg: the fp8_skinny_gemm cfg for an [m, k] x [n, k] call (-1: the
// op's own tile rule), or nullopt when the WMMA tile is the faster path.
// table[m - 1] indexes like the Python tuple does: m = 0 reads the last
// entry, and an index before the first raises IndexError. `raw` is the
// caller's fp16-activation gate (STRIX_DISABLE=fp8_raw / FP16_ACT_UNSAFE);
// linear_fp8 opens it for bf16 activations, which the kernel now stages and
// accumulates natively (see skinny_gate below).
std::optional<int64_t> skinny_cfg(int64_t m, int64_t n, int64_t k, bool block, bool raw) {
  if (!raw || m <= 0) return std::nullopt;
  const int64_t cap = kMaxSkinnyRowsRaw;
  const SkinnyShape* table = nullptr;
  for (const SkinnyShape& s : kSkinny)
    if (s.n == n && s.k == k && s.block == block) {
      table = &s;
      break;
    }
  if (table == nullptr) return m <= kMaxSkinnyRows ? std::optional<int64_t>(-1) : std::nullopt;
  if (m > std::min(cap, table->rows)) return std::nullopt;
  const int64_t i = m - 1;
  return static_cast<int64_t>(table->cfg[static_cast<size_t>(i)]);
}

// Whether fp8_skinny_gemm may run: `raw` (STRIX_DISABLE=fp8_raw off, and the
// model's activations fit fp16), or a bf16 activation. The kernel stages bf16
// activations as they are and accumulates with the native bf16 dot2, so no
// fp16 rounding is left in it and FP16_ACT_UNSAFE no longer reaches it; the
// gate still covers fp8_wmma_gemm_raw, which converts to fp16 inside the op
// (route_for), and any non-bf16 activation.
bool skinny_gate(bool raw, at::ScalarType x_dtype) { return raw || x_dtype == at::kBFloat16; }

// The kernel an [m, k] call runs, given skinny_cfg's answer: the branch
// order of linear_fp8 (and of fp8._apply_impl).
struct Route {
  enum Kind { kSkinnyGemm, kWmmaRaw, kWmma, kDequant } kind;
  int64_t cfg;  // kSkinnyGemm only
  bool sliced;  // kDequant only: hipBLASLt in kSliceRows-row slices
};

Route route_for(int64_t m, int64_t k, bool raw, std::optional<int64_t> cfg) {
  if (cfg.has_value()) return {Route::kSkinnyGemm, *cfg, false};
  if (m < kDequantMinM) return {raw && m <= kRawMaxM ? Route::kWmmaRaw : Route::kWmma, 0, false};
  return {Route::kDequant, 0, slice_gemm(m, k)};
}

const char* kernel_name(Route::Kind kind) {
  switch (kind) {
    case Route::kSkinnyGemm:
      return "fp8_skinny_gemm";
    case Route::kWmmaRaw:
      return "fp8_wmma_gemm_raw";
    case Route::kWmma:
      return "fp8_wmma_gemm";
    case Route::kDequant:
      return "fp8_dequant";
  }
  return "";
}

// ---- calling the kernels and the policy op through the dispatcher -----------

const OpHandle<std::optional<int64_t>(int64_t, int64_t, int64_t, bool, bool)> kSkinnyCfg{
    "strix::fp8_skinny_cfg"};
const OpHandle<Tensor(CT, CT, CT, COT, int64_t, int64_t)> kSkinnyGemm{"strix::fp8_skinny_gemm"};
const OpHandle<Tensor(CT, CT, CT)> kWmmaGemmRaw{"strix::fp8_wmma_gemm_raw"};
const OpHandle<Tensor(CT, CT, CT)> kWmmaGemm{"strix::fp8_wmma_gemm"};
const OpHandle<Tensor(CT, CT)> kDequant{"strix::fp8_dequant"};

// ---- the ops ------------------------------------------------------------------

// fp8_skinny_cfg(int m, int n, int k, bool block, bool raw) -> int?
std::optional<int64_t> skinny_cfg_op(int64_t m, int64_t n, int64_t k, bool block, bool raw) {
  return skinny_cfg(m, n, k, block, raw);
}

// linear_fp8(x_2d [M, K], w [N, K] e4m3 (rows may be padded), scale (block
// [ceil(N/128), K/128] or per-channel [N], fp32), bias, cu_count, raw) ->
// [M, N] in x's dtype. `raw`: the fp16-activation kernels are allowed
// (STRIX_DISABLE=fp8_raw is off and the model's activations fit fp16). A bf16
// activation keeps fp8_skinny_gemm either way (skinny_gate).
Tensor linear_fp8(CT x_2d, CT w, CT block_scale, COT bias, int64_t cu_count, bool raw) {
  TORCH_CHECK(x_2d.dim() == 2, "linear_fp8: expected 2-D x, got ", x_2d.dim(), "-D");
  const int64_t m = x_2d.size(0);
  const int64_t n = w.size(0), k = w.size(1);
  if (m == 0) return at::empty({0, n}, x_2d.options());
  const Route r =
      route_for(m, k, raw,
                kSkinnyCfg(m, n, k, block_scale.dim() == 2, skinny_gate(raw, x_2d.scalar_type())));
  if (r.kind == Route::kSkinnyGemm)
    return kSkinnyGemm(w, x_2d.contiguous(), block_scale, bias, cu_count, r.cfg);
  Tensor out;
  switch (r.kind) {
    case Route::kWmmaRaw:
      out = kWmmaGemmRaw(w, x_2d.to(at::kHalf).contiguous(), block_scale);
      break;
    case Route::kWmma:
      out = kWmmaGemm(w, x_2d.contiguous(), block_scale);
      break;
    default: {
      Tensor w_bf16 = kDequant(w, block_scale);
      if (r.sliced) {
        out = x_2d.new_empty({m, n});
        for (int64_t i = 0; i < m; i += kSliceRows)
          out.slice(0, i, i + kSliceRows)
              .copy_(at::linear(x_2d.slice(0, i, i + kSliceRows), w_bf16));
      } else {
        out = at::linear(x_2d, w_bf16);
      }
    }
  }
  return bias.has_value() ? out + *bias : out;
}

// Meta kernel: fp8._apply_fake. Sizes through sym_size only.
Tensor linear_fp8_meta(CT x_2d, CT w, CT, COT, int64_t, bool) {
  return meta::new_empty(x_2d, {x_2d.sym_size(0), w.sym_size(0)});
}

// linear_fp8_choose(int m, int n, int k, bool block, bool raw) ->
// (str kernel, int cfg): the kernel linear_fp8 calls for these sizes and the
// cfg it passes (the skinny kernel's; 0 for the others). Sizes only: the
// skinny gate is asked for a bf16 activation, the dtype every one of these
// kernels runs (Fp8BlockLinearKernel.can_implement requires bf16 activations)
// and the one linear_fp8 lets past `raw`. An fp16 activation keeps raw's
// answer, which linear_fp8 itself applies.
std::tuple<std::string, int64_t> linear_fp8_choose(int64_t m, int64_t n, int64_t k, bool block,
                                                   bool raw) {
  const Route r = route_for(m, k, raw, kSkinnyCfg(m, n, k, block, true));
  return {kernel_name(r.kind), r.cfg};
}

// StrixFp8BlockScaledMMKernel.process_weights_after_loading, after the base
// class and the dtype check: rows made contiguous, and when K is a multiple of
// 1 KiB padded by 128 bytes (rows whose stride is a multiple of 1 KiB alias
// in the vector caches on gfx11: such rows get one extra cache line); the
// block scales as contiguous fp32. The caller replaces the two parameters.
std::tuple<Tensor, Tensor> fp8_prep_block(CT w_in, CT bs_in) {
  TORCH_CHECK_VALUE(w_in.dim() == 2, "fp8_prep_block: expected a 2-D [N, K] weight, got ",
                    w_in.dim(), "-D");
  const int64_t n = w_in.size(0), k = w_in.size(1);
  Tensor w = w_in.contiguous();
  if (k % kWeightCliffBytes == 0) {
    Tensor buf = at::empty({n, k + kStridePadBytes}, w.options());
    buf.slice(1, 0, k).copy_(w);
    w = buf.slice(1, 0, k);
  }
  // An op below autograd does not hand an input back itself: an alias.
  if (w.is_same(w_in)) w = w_in.alias();
  Tensor bs = bs_in.to(at::kFloat).contiguous();
  if (bs.is_same(bs_in)) bs = bs_in.alias();
  return {w, bs};
}

// StrixFp8ChannelMMKernel.process_weights_after_loading, after the dtype
// check. `n` is the layer's output size (config.weight_shape[0]). The channel
// helper hands the weight over as a (K, N) view. The sizes alone cannot tell
// for a square weight; a transposed view's first stride is 1. The rows are
// always copied into a fresh buffer (padded by 128 bytes when K is a multiple
// of 1 KiB); the scale becomes a flat contiguous fp32 [N].
std::tuple<Tensor, Tensor> fp8_prep_channel(CT w_in, CT s_in, int64_t n_cfg) {
  TORCH_CHECK_VALUE(w_in.dim() == 2, "fp8_prep_channel: expected a 2-D weight, got ", w_in.dim(),
                    "-D");
  Tensor w = w_in;
  const bool square = w.size(0) == w.size(1) && w.size(1) == n_cfg;
  if (w.size(0) != n_cfg || (square && w.stride(0) == 1)) w = w.t();
  const int64_t n = w.size(0), k = w.size(1);
  const int64_t buf_k = k % kWeightCliffBytes == 0 ? k + kStridePadBytes : k;
  Tensor buf = at::empty({n, buf_k}, w.options());
  buf.slice(1, 0, k).copy_(w);
  Tensor s = s_in.to(at::kFloat).reshape({-1}).contiguous();
  if (s.is_same(s_in)) s = s_in.alias();
  TORCH_CHECK(s.numel() == n, "per-channel scale has ", s.numel(), " values for N=", n);
  return {buf.slice(1, 0, k), s};
}

// strix._C.FP8_*: the constants strix_vllm.fp8 (and bench/arch) read.
void add_fp8(pybind11::module_& m) {
  m.attr("FP8_BLOCK") = kBlock;
  m.attr("FP8_CH_K") = kChK;
  m.attr("FP8_MAX_SKINNY_ROWS") = kMaxSkinnyRows;
  m.attr("FP8_MAX_SKINNY_ROWS_RAW") = kMaxSkinnyRowsRaw;
  m.attr("FP8_DEQUANT_MIN_M") = kDequantMinM;
  m.attr("FP8_RAW_MAX_M") = kRawMaxM;
  m.attr("FP8_SLICE_MIN_K") = kSliceMinK;
  m.attr("FP8_SLICE_ROWS") = kSliceRows;
  m.attr("FP8_WEIGHT_CLIFF_BYTES") = kWeightCliffBytes;
  m.attr("FP8_STRIDE_PAD_BYTES") = kStridePadBytes;
}

}  // namespace
}  // namespace strix::fp8

STRIX_PY_REGISTER(strix::fp8::add_fp8);

TORCH_LIBRARY_FRAGMENT(strix, m) {
  // The one decision a hot-A/B candidate patches: the skinny kernel's cfg for
  // these sizes (-1: the op's own tile rule), or None for the WMMA tile. No
  // tensor argument, so it dispatches at CompositeExplicitAutograd.
  m.def("fp8_skinny_cfg(int m, int n, int k, bool block, bool raw) -> int?");
  m.def(
      "linear_fp8(Tensor x_2d, Tensor w, Tensor block_scale, Tensor? bias, int cu_count, "
      "bool raw) -> Tensor");
  m.def("linear_fp8_choose(int m, int n, int k, bool block, bool raw) -> (str, int)");
  // Load-time layout of the weight and scale, see the functions above. The
  // alias annotations say what may share storage, as aten::contiguous does:
  // fp8_prep_block may return an alias of w (contiguous rows, no pad) and of
  // bs (contiguous fp32); fp8_prep_channel always copies the weight and may
  // return a view of s.
  m.def("fp8_prep_block(Tensor(a) w, Tensor(b) bs) -> (Tensor(a), Tensor(b))");
  m.def("fp8_prep_channel(Tensor w, Tensor(a) s, int n) -> (Tensor, Tensor(a))");
}

// Every backend, Meta included: these only call other ops and plain ATen.
TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  m.impl("fp8_skinny_cfg", &strix::fp8::skinny_cfg_op);
  m.impl("linear_fp8", &strix::fp8::linear_fp8);
  m.impl("linear_fp8_choose", &strix::fp8::linear_fp8_choose);
  m.impl("fp8_prep_block", &strix::fp8::fp8_prep_block);
  m.impl("fp8_prep_channel", &strix::fp8::fp8_prep_channel);
}

// Under FakeTensorMode and torch.compile: shapes and dtype only, with a
// symbolic first dimension.
TORCH_LIBRARY_IMPL(strix, Meta, m) { m.impl("linear_fp8", &strix::fp8::linear_fp8_meta); }
