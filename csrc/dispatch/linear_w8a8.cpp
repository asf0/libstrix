// SPDX-License-Identifier: GPL-3.0-only
// W8A8 int8 linears (compressed-tensors int-quantized) on gfx1151: the
// per-forward routing, the load-time repack and the policy of
// python/strix_vllm/int8.py, ported line by line (tests/legacy/int8.py holds
// the frozen original; tests/test_dispatch_w8a8.py compares the two).
//
// vLLM's ROCm fallback is `TritonInt8ScaledMMLinearKernel`: per-channel int8
// weights and dynamic per-token int8 activations. Checkpoints store the
// weights as signed int8 [N, K]; strix::w8a8_wmma_gemm reads the same rows as
// excess-128 bytes (it XORs 0x80 at the LDS commit), so the only repack is a
// byte flip, done in place (w8a8_prep): no second copy of a 30+ GiB expert set.
//
// The op quantizes activations to int8 per 128-element group inside the
// kernel, which is finer than the reference's one scale per token. The
// weights and their per-channel scales are bit-identical to the checkpoint's.
//
// w8a8_decode (architecture-gated, strix_vllm.ARCH_GATED): batches of up to
// kSkinnyMaxRows rows run strix::w8a16_skinny_gemm and up to kStreamMaxRows
// strix::w8a16_stream_gemm on the same bytes, with bf16 activations (no
// activation quantization) and a bf16 copy of the per-channel scales (exact:
// the checkpoint stores bf16). The rows are then re-laid with their stride
// off the 1 KiB multiple (as pack_w8_rows lays out W8A16 weights), once at
// load. Qwen4-35B-A3B W8A8, all 160 quantized dense linears of a decode step
// on the engine's weights under a CUDA graph (hot_candidates/w8a8_kbench.py):
// 1 row 21.0 ms on w8a8_wmma_gemm against 6.6 ms, 4 rows 20.9 / 6.7 ms, 16
// rows (stream) 21.5 / 8.0 ms; error against an fp32 product of the
// dequantized weight 0.0016 against 0.0066 (relative Frobenius). The re-laid
// rows also speed w8a8_wmma_gemm up: the same 160 linears at 2,048 rows 180.4
// -> 173.7 ms, at 8,192 rows 723.5 -> 702.3 ms, at 64 rows 20.0 -> 10.9 ms.
//
// Ops (torch.ops.strix):
//   linear_w8a8(x, w_q, w_s, bias, w_s16=None, cu_count=0) -> Tensor
//   linear_w8a8_choose(...same...) -> (str kernel, int cfg)
//   w8a8_row_bounds(int k) -> int[]       [skinny max rows, stream max rows]
//   w8a8_prep(Tensor(a!) w, Tensor(b) s, decode, act) -> (w, scales, scales16?)
//   w8a8_pad_rows(Tensor(a) w) -> Tensor(a)
// The kernels are called through the dispatcher (OpHandle), so a hot-A/B
// override of w8a8_wmma_gemm, w8a16_skinny_gemm, w8a16_stream_gemm or of
// w8a8_row_bounds reaches this code.
#include <pybind11/pybind11.h>
#include <torch/library.h>

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include "dispatch/common.h"
#include "dispatch/pymodule.h"

namespace strix::w8a8 {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;

// w8a8_wmma_gemm quantizes activations per 128-element group: K % 128 == 0.
constexpr int64_t kGroupK = 128;
// w8a8_decode: rows strix::w8a16_skinny_gemm takes (its limit), then the rows
// strix::w8a16_stream_gemm takes (batched decode, speculative verify). Summed
// over the 160 linears of a Qwen4-35B-A3B W8A8 step (w8a8_kbench.py, us):
// 12-32 rows stream 8,383-8,867 against 8,631-9,488 for w8a8_wmma_gemm
// (padded rows), 40-64 rows 10,900-11,410 against 10,391-10,853; K = 512
// (shared-expert down) streams at every count up to 64 (14.3 us against 30.7
// at 64 rows).
constexpr int64_t kSkinnyMaxRows = 8;
constexpr int64_t kStreamMaxRows = 32;
constexpr int64_t kShortK = 512;
constexpr int64_t kStreamMaxRowsShortK = 64;

const OpHandle<Tensor(CT, CT, CT, COT, int64_t, int64_t)> kSkinny{"strix::w8a16_skinny_gemm"};
const OpHandle<Tensor(CT, CT, CT, COT, int64_t, int64_t)> kStream{"strix::w8a16_stream_gemm"};
const OpHandle<Tensor(CT, CT, CT)> kWmma{"strix::w8a8_wmma_gemm"};
const OpHandle<std::vector<int64_t>(int64_t)> kRowBounds{"strix::w8a8_row_bounds"};

// ---- the choice -----------------------------------------------------------------

enum class Kernel { kSkinny, kStream, kWmma };

struct Choice {
  Kernel kernel;
  // Whether x goes to the kernel as x.contiguous() (the skinny and wmma
  // kernels always get it; the stream kernel only when x is not already
  // unit-stride, 8-element-pitched and 16-byte aligned).
  bool x_contiguous;
};

const char* name_of(Kernel k) {
  switch (k) {
    case Kernel::kSkinny: return "w8a16_skinny_gemm";
    case Kernel::kStream: return "w8a16_stream_gemm";
    case Kernel::kWmma: return "w8a8_wmma_gemm";
  }
  return "";
}

// The trailing configuration argument the kernel is called with: the skinny
// kernel's group_size (0), the stream kernel's cfg (-1); w8a8_wmma_gemm has
// none (0).
int64_t cfg_of(Kernel k) { return k == Kernel::kStream ? -1 : 0; }

// _apply_impl's routing: [skinny max rows, stream max rows] for K = w_q.size(1)
// come from the w8a8_row_bounds op (a hot candidate overrides it), and the
// bf16 route needs the layer's scale copy in the activation's dtype.
Choice choose(CT x, CT w_q, COT w_s16) {
  const int64_t rows = x.size(0);
  if (w_s16.has_value() && w_s16->scalar_type() == x.scalar_type()) {
    const std::vector<int64_t> bounds = kRowBounds(w_q.size(1));
    TORCH_CHECK(bounds.size() == 2, "strix: w8a8_row_bounds returned ", bounds.size(),
                " values, want 2");
    if (rows <= bounds[1]) {
      if (rows <= bounds[0]) return {Kernel::kSkinny, true};
      // w8a16_stream_gemm accepts bfloat16 only.
      if (x.scalar_type() == at::kBFloat16) {
        // is_meta has no storage to align (Meta / fake runs of this op).
        const bool repack =
            x.stride(1) != 1 || x.stride(0) % 8 ||
            (!x.is_meta() && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16);
        return {Kernel::kStream, repack};
      }
    }
  }
  return {Kernel::kWmma, true};
}

// ---- ops ------------------------------------------------------------------------

Tensor linear_w8a8(CT x_2d, CT w_q, CT w_s, COT bias, COT w_s16, int64_t cu_count) {
  TORCH_CHECK(x_2d.dim() == 2, "linear_w8a8: expected 2-D x, got ", x_2d.dim(), "-D");
  if (x_2d.size(0) == 0) return at::empty({0, w_q.size(0)}, x_2d.options());
  const Choice c = choose(x_2d, w_q, w_s16);
  const Tensor x =
      c.x_contiguous
          ? (c.kernel == Kernel::kStream ? x_2d.clone(at::MemoryFormat::Contiguous)
                                         : x_2d.contiguous())
          : x_2d;
  switch (c.kernel) {
    case Kernel::kSkinny:
      return kSkinny(w_q, x, *w_s16, bias, cu_count, 0);
    case Kernel::kStream:
      return kStream(x, w_q, *w_s16, bias, 0, -1);
    case Kernel::kWmma:
      break;
  }
  Tensor out = kWmma(w_q, x, w_s);
  return bias.has_value() ? out + *bias : out;
}

// Meta: [M, N] in the activation's dtype, M kept symbolic.
Tensor linear_w8a8_meta(CT x_2d, CT w_q, CT, COT, COT, int64_t) {
  return meta::new_empty(x_2d, {x_2d.sym_size(0), w_q.sym_size(0)});
}

std::tuple<std::string, int64_t> linear_w8a8_choose(CT x_2d, CT w_q, CT, COT, COT w_s16,
                                                     int64_t) {
  const Choice c = choose(x_2d, w_q, w_s16);
  return {name_of(c.kernel), cfg_of(c.kernel)};
}

std::vector<int64_t> row_bounds(int64_t k) {
  return {kSkinnyMaxRows, k <= kShortK ? kStreamMaxRowsShortK : kStreamMaxRows};
}

// int8._pad_rows: uint8 [N, K] -> the same bytes with the row stride moved
// off a 1 KiB multiple (a view of [N, K + 128]); other strides are returned
// as they are (an alias of w: an op below autograd does not hand its input
// back itself). Not pack_w8_rows: that one repacks int32.
Tensor pad_rows(CT w) {
  TORCH_CHECK_VALUE(w.dim() == 2, "w8a8_pad_rows: expected a 2-D [N, K] tensor, got ", w.dim(),
                    "-D");
  const int64_t n = w.size(0), k = w.size(1);
  if (k % kWeightCliffBytes || w.stride(0) != k) return w.alias();
  Tensor buf = at::empty({n, k + kStridePadBytes}, w.options());
  Tensor out = buf.slice(1, 0, k);
  out.copy_(w);
  return out;
}

// StrixW8A8LinearKernel.process_weights_after_loading, the tensor work:
//  - signed int8 [N, K] -> excess-128 bytes, in place on w's storage (a uint8
//    w is taken as it is);
//  - the scales as contiguous fp32 [N] (per-channel scales come as [N] or
//    [N, 1]);
//  - with `decode` on and K % 64 == 0: the rows re-laid off the 1 KiB stride
//    (pad_rows), and the scales in the model's activation dtype `act` (bf16
//    unless fp16) for the w8a16 kernels.
// Returns (weight bytes, fp32 scales, activation-dtype scales or None). The
// Parameter wrapping stays with the caller.
std::tuple<Tensor, Tensor, std::optional<Tensor>> prep(CT w, CT s, bool decode,
                                                       at::ScalarType act) {
  Tensor w_q = w;
  if (w_q.scalar_type() != at::kByte) {
    // Signed int8 -> excess-128 bytes, in place (shared storage).
    w_q = w_q.view(at::kByte).bitwise_xor_(0x80);
  }
  Tensor scales = s;
  if (scales.dim() > 1) scales = scales.reshape(-1);
  scales = scales.to(at::kFloat).contiguous();
  if (scales.is_same(s)) scales = s.alias();  // s is not mutable: never s itself
  std::optional<Tensor> s16;
  if (decode && w_q.size(1) % 64 == 0) {
    w_q = pad_rows(w_q);
    if (act != at::kBFloat16 && act != at::kHalf) act = at::kBFloat16;
    s16 = scales.to(act);
  }
  return {w_q, scales, s16};
}

// strix._C constants for the compatibility aliases of strix_vllm.int8.
void add_py(pybind11::module_& m) {
  m.attr("W8A8_GROUP_K") = kGroupK;
  m.attr("W8A8_SKINNY_MAX_ROWS") = kSkinnyMaxRows;
  m.attr("W8A8_STREAM_MAX_ROWS") = kStreamMaxRows;
  m.attr("W8A8_SHORT_K") = kShortK;
  m.attr("W8A8_STREAM_MAX_ROWS_SHORT_K") = kStreamMaxRowsShortK;
}

}  // namespace
}  // namespace strix::w8a8

STRIX_PY_REGISTER(strix::w8a8::add_py);

TORCH_LIBRARY_FRAGMENT(strix, m) {
  // The W8A8 int8 linear of StrixW8A8LinearKernel.apply_weights: x [M, K]
  // against uint8 (excess-128) weights [N, K] with fp32 per-channel scales
  // [N]; w_s16 (the same scales in x's dtype, set when w8a8_decode re-laid
  // the weights) and cu_count only matter for the bf16 route. Returns [M, N].
  m.def(
      "linear_w8a8(Tensor x, Tensor w_q, Tensor w_s, Tensor? bias, Tensor? w_s16=None, "
      "int cu_count=0) -> Tensor");
  // Which kernel linear_w8a8 runs (w8a16_skinny_gemm, w8a16_stream_gemm or
  // w8a8_wmma_gemm) and its trailing config argument (0, -1, 0). Meta tensors
  // are enough; nothing runs.
  m.def(
      "linear_w8a8_choose(Tensor x, Tensor w_q, Tensor w_s, Tensor? bias, "
      "Tensor? w_s16=None, int cu_count=0) -> (str, int)");
  // The rows each bf16 route takes at K: [skinny, stream] (stream >= skinny;
  // 0 turns a route off). A policy op with no tensor: hot-A/B candidates
  // override it at CompositeExplicitAutograd.
  m.def("w8a8_row_bounds(int k) -> int[]");
  // Load-time repack: flips signed int8 weights in place to excess-128 bytes
  // and returns (weight bytes, fp32 scales, activation-dtype scales or None);
  // see prep() above. The alias annotations say what may share storage, as
  // aten::contiguous does: the weight may be w itself (mutated in place), a
  // view of its storage or (re-laid rows) a fresh buffer; the fp32 scales may
  // be a view of s; the activation-dtype scales are always a copy.
  m.def(
      "w8a8_prep(Tensor(a!) w, Tensor(b) s, bool decode, ScalarType act) "
      "-> (Tensor(a!), Tensor(b), Tensor?)");
  // An alias of w when the stride needs no move, else a fresh padded buffer.
  m.def("w8a8_pad_rows(Tensor(a) w) -> Tensor(a)");
}

TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  namespace w = strix::w8a8;
  m.impl("linear_w8a8", &w::linear_w8a8);
  m.impl("linear_w8a8_choose", &w::linear_w8a8_choose);
  m.impl("w8a8_row_bounds", &w::row_bounds);
  m.impl("w8a8_prep", &w::prep);
  m.impl("w8a8_pad_rows", &w::pad_rows);
}

// FakeTensor / Inductor: the output with the token dimension left symbolic.
TORCH_LIBRARY_IMPL(strix, Meta, m) {
  m.impl("linear_w8a8", &strix::w8a8::linear_w8a8_meta);
}
