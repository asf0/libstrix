// SPDX-License-Identifier: GPL-3.0-only
// dense_w8 and lm_head_w8: int8 copies of unquantized bf16 weights for small
// batches, and the opt-in int8 LM head. The per-forward routing, the
// load-time quantization and check, and the rescore of
// python/strix_vllm/dense_w8.py and lm_head_w8.py, ported line by line
// (tests/legacy holds the frozen originals; tests/test_dispatch_dense_w8.py
// compares the two). What stays in Python: the vLLM method and
// LogitsProcessor hooks, the memory budget and accounting, the parameter
// surgery (K-major layout, the replace modes' weight swap) and the
// weight -> copy table (_BY_WEIGHT).
//
// ---- dense_w8 ----------------------------------------------------------------
//
// Decode on a bf16 model streams every dense weight once per step: on
// Qwen3.8-Flash-Next (int4 experts, bf16 attention / GDN / shared-expert / HC
// projections) that is ~9 GB and 67 % of a decode step, at the DRAM ceiling.
// dense_w8 keeps the bf16 weight for prefill (hipBLASLt) and adds a symmetric
// int8 copy (scale per 128-element group, or per channel when K is not a
// multiple of 128) for batches of <= 8 rows, run on strix::w8a16_skinny_gemm:
// half the bytes per step for ~+50 % of the dense weight memory. The LM head
// (1.27 GB at Qwen3.8's 248k vocabulary) goes from 5.2 to ~2.6 ms per step.
//
// Rows the copies serve (w8a16_skinny_gemm takes 1-8): decode and MTP verify
// (up to 5) always; 6-8 (DFlash 2 verify with 5-7 draft tokens) only on
// weights of at least kLargeNumel elements. Past 5 rows vLLM's bf16 GEMM
// switches kernels and wins on small weights (Qwen3.8-Flash-Next shared
// expert 1280x2560 at 6 rows: 12.5 us bf16 against 16.3 us int8), while the
// large ones keep 1.5-1.9x (LM head 248320x2560: 3.0 ms against 5.5 ms;
// bench/kernels/dense_w8_rows.py). Larger batches read bf16.
//
// Rows past those (verify steps of speculative decoding: (1 + draft tokens) x
// requests, up to 64) read the int8 copy through strix::w8a16_stream_gemm
// (WMMA, weights streamed once for all rows) instead of the bf16 GEMM, on the
// architectures in ARCH_GATED["dense_w8_verify"] (the caller passes that as
// stream_on). STRIX_DENSE_W8_STREAM_MIN moves the lower bound (default: the
// first row count the skinny kernel does not take; read at the first call).
//
// Every layer's copy is checked once at load against the bf16 product on a
// random row (dense_w8_convert); a layer the kernel cannot take, or that
// disagrees, keeps bf16 only.
//
// ---- lm_head_w8 ----------------------------------------------------------------
//
// A decode step reads the whole LM head once: on Qwen3.8-27B (248,320 x 5,120,
// bf16) that is 2.54 GB, ~10.8 ms of the step at 243 GB/s. The symmetric int8
// copy (absmax per group of `group` elements along K, scale stored in the
// weight dtype and the weight rounded against that stored scale) halves the
// bytes. 1-8 rows run strix::w8a16_skinny_gemm (bf16 activations), more rows
// strix::w8a8_wmma_gemm (activations quantized per (row, 128-group) in the op).
// The rescore mode recomputes each row's top k int8 logits from the gathered
// bf16 rows (bf16 x bf16 summed in fp32, rounded once to the logits dtype, as
// the bf16 head's GEMM does), scatters them back and caps every other logit
// at the smallest recomputed one: greedy argmax then equals the bf16 head's
// whenever the bf16 argmax is in the int8 top k. Fixed shapes, no host sync.
//
// Ops (torch.ops.strix):
//   dense_w8(x, weight, w_q, w_s, bias, cu_count, group, stream_on) -> Tensor
//   dense_w8_choose(...same...) -> (str kernel, int cfg)
//   dense_w8_skinny_ok(int rows, int numel) -> bool             (policy)
//   dense_w8_stream_ok(int rows, int k, int group, bool on) -> bool  (policy)
//   dense_w8_quantize(w) -> (w_q, w_s, group)
//   dense_w8_convert(w, cu_count) -> (w_q, w_s, group, status)
//   lm_head_w8(x, w_q, w_s, w_s32, bias, cu_count, group) -> Tensor
//   lm_head_w8_choose(...same...) -> (str kernel, int cfg)
//   lm_head_w8_rescore(x, w_q, w_s, w_s32, weight, bias, cu_count, group, k,
//                      out_fp32) -> Tensor
//   lm_head_w8_rescore_top(...same...) -> (Tensor logits, Tensor top)
//   lm_head_w8_quantize(w, group, chunk_rows=8192) -> (w_q, w_s, w_s32)
//   lm_head_w8_check(weight, w_q, w_s, w_s32, cu_count, group, k) -> str?
//   lm_head_rescore_select(logits, k) -> top                  (deterministic)
//   lm_head_rescore_apply(logits, top, weight, x, bias) -> logits (deterministic)
//   lm_head_w4_rescore_top(x, w_q4, w_s4, weight, bias, group, k, out_fp32,
//                          stats?) -> (Tensor logits, Tensor top)
//
// Reproducibility. The rescore's first form (torch.topk of the logits, then
// a bf16 x bf16 bmm of the gathered rows) is bit-reproducible run to run at
// 1-4 rows and was not at 5, 8 and 16 (P2b): torch.topk may break a tie at
// the k-th value either way (bf16 logits of a 250k vocabulary tie there
// often), and the batched GEMM behind bmm is picked by batch count and may
// split K with atomics. Past kRescoreStableRows rows, and always for the int4
// head, the rescore takes lm_head_rescore_select (the k-th value from topk,
// a value, then the entries above it and the lowest-index ties, by index:
// one set and order on every run) and lm_head_rescore_apply (fp32 products,
// exact for bf16 and fp16, summed by a fixed-order ATen reduction). 1-4 rows
// keep the first form: their bits are unchanged.
// Kernels, the policy ops and vLLM's bf16 GEMM (vllm::rocm_unquantized_gemm)
// are called through the dispatcher (OpHandle), so hot-A/B overrides of any of
// them reach this code.
#include <pybind11/pybind11.h>
#include <torch/library.h>

#include <ATen/CPUGeneratorImpl.h>
#include <ATen/Context.h>
#include <ATen/detail/CUDAHooksInterface.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "dispatch/common.h"
#include "dispatch/pymodule.h"

namespace strix::dense_w8 {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;

// ---- constants ------------------------------------------------------------------

// dense_w8 (see the header comment for the measurements).
constexpr int64_t kMaxSkinnyBatchSize = 8;
constexpr int64_t kAlwaysRows = 5;
constexpr int64_t kLargeNumel = int64_t{8} << 20;
constexpr int64_t kStreamMaxRows = 64;
constexpr int64_t kGroup = 128;
// Load check: relative Frobenius error of the int8 product on a random row.
constexpr double kMaxErr = 0.05;
// dense_w8_convert's status.
constexpr int64_t kConvertOk = 0;
constexpr int64_t kConvertRefused = 1;    // the skinny kernel raised a RuntimeError
constexpr int64_t kConvertDisagrees = 2;  // error not finite or above kMaxErr

// lm_head_w8.
// Rows strix::w8a16_skinny_gemm takes; more rows run the W8A8 WMMA op.
constexpr int64_t kHeadSkinnyMaxRows = 8;
// Rows rescored per gather: k bf16 head rows each plus their fp32 copy
// (64 rows x 64 x 5120: 126 MB).
constexpr int64_t kRescoreRows = 64;
// Rows up to which the rescore keeps its first form (torch.topk + bmm),
// bit-reproducible there; more rows take the deterministic form.
constexpr int64_t kRescoreStableRows = 4;
// The int4 head (w4rescore): rows per kernel. w4a16_skinny_gemm takes 1-16,
// w4a16_stream_gemm 1-64; more rows (prompt logprobs) run in 64-row chunks.
constexpr int64_t kW4SkinnyMaxRows = 16;
constexpr int64_t kW4MaxRows = 64;
// Rows quantized per pass: the fp32 temporaries of a 248k-row head would
// otherwise take ~15 GB at load.
constexpr int64_t kChunkRows = 8192;
// Load-time check: largest relative error of the int8 logits against bf16 on
// random rows, on the skinny op (1 row) and on the WMMA op (16 rows, whose
// activations are int8 too).
constexpr double kMaxErrSkinny = 0.02;
constexpr double kMaxErrWmma = 0.05;

env::Var<int64_t> kStreamMin{"dense_w8", "STRIX_DENSE_W8_STREAM_MIN", 0, env::Parse::kFallback,
                             env::When::kFirstCall};

const OpHandle<Tensor(CT, CT, CT, COT, int64_t, int64_t)> kSkinny{"strix::w8a16_skinny_gemm"};
const OpHandle<Tensor(CT, CT, CT, COT, int64_t, int64_t)> kStream{"strix::w8a16_stream_gemm"};
const OpHandle<Tensor(CT, CT, CT)> kWmma{"strix::w8a8_wmma_gemm"};
const OpHandle<Tensor(CT, CT, COT)> kBf16Gemm{"vllm::rocm_unquantized_gemm"};
const OpHandle<Tensor(CT, CT, CT, COT, int64_t, int64_t)> kW4Skinny{"strix::w4a16_skinny_gemm"};
const OpHandle<Tensor(CT, CT, CT, COT, int64_t)> kW2Skinny{"strix::w2a16_skinny_gemm"};
const OpHandle<Tensor(CT, CT, CT, COT, int64_t, int64_t)> kW4Stream{"strix::w4a16_stream_gemm"};
const OpHandle<Tensor(CT, int64_t)> kSelect{"strix::lm_head_rescore_select"};
const OpHandle<Tensor(CT, int64_t)> kSelectHip{"strix::lm_head_rescore_select_hip"};
const OpHandle<Tensor(CT, CT, CT, CT, COT)> kApply{"strix::lm_head_rescore_apply"};
const OpHandle<bool(int64_t, int64_t)> kSkinnyOk{"strix::dense_w8_skinny_ok"};
const OpHandle<bool(int64_t, int64_t, int64_t, bool)> kStreamOk{"strix::dense_w8_stream_ok"};

// ---- dense_w8: policy ---------------------------------------------------------

// dense_w8.skinny_ok: whether a matmul of `rows` rows reads the int8 copy of
// `numel` elements.
bool skinny_ok(int64_t rows, int64_t numel) {
  return rows <= kAlwaysRows || (rows <= kMaxSkinnyBatchSize && numel >= kLargeNumel);
}

// dense_w8.stream_ok: whether it reads the copy through w8a16_stream_gemm
// (rows the skinny kernel does not take); `on` is ARCH_GATED's
// dense_w8_verify as the caller decided it at load.
bool stream_ok(int64_t rows, int64_t k, int64_t group, bool on) {
  if (!on || rows > kStreamMaxRows) return false;
  const int64_t lo = kStreamMin.get();
  if (lo && rows < lo) return false;
  return (group == 128 && k % 128 == 0) || (group == 0 && k % 64 == 0);
}

// ---- dense_w8: the choice -------------------------------------------------------

enum class Kernel { kSkinny, kStream, kBf16 };

const char* name_of(Kernel k) {
  switch (k) {
    case Kernel::kSkinny: return "w8a16_skinny_gemm";
    case Kernel::kStream: return "w8a16_stream_gemm";
    case Kernel::kBf16: return "rocm_unquantized_gemm";
  }
  return "";
}

// dense_w8._impl's routing; the policy ops through the dispatcher in the
// order and under the conditions the Python evaluated them.
Kernel choose(CT x_2d, CT w_q, int64_t group, bool stream_on) {
  const int64_t rows = x_2d.size(0);
  const int64_t numel = w_q.numel();
  const int64_t k = w_q.size(1);
  if (kSkinnyOk(rows, numel) && !(kStreamMin.get() && kStreamOk(rows, k, group, stream_on)))
    return Kernel::kSkinny;
  if (kStreamOk(rows, k, group, stream_on)) return Kernel::kStream;
  return Kernel::kBf16;
}

// dense_w8.stream_rows: x as w8a16_stream_gemm takes it, 16-byte aligned rows
// (any row stride that keeps them so, e.g. a column slice of the RDA
// in_proj); else x.contiguous() (which is x itself when x is contiguous).
Tensor stream_rows(CT x) {
  const bool ok = x.stride(-1) == 1 && x.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0;
  return ok ? x : x.clone(at::MemoryFormat::Contiguous);
}

// dense_w8.skinny_rows: packed rows (a linear's input can be a column slice
// of a wider projection; at 1-8 rows the copy is one small launch).
Tensor skinny_rows(CT x) { return x.is_contiguous() ? x : x.contiguous(); }

Tensor dense_w8(CT x_2d, CT weight, CT w_q, CT w_s, COT bias, int64_t cu_count, int64_t group,
                bool stream_on) {
  TORCH_CHECK(x_2d.dim() == 2, "dense_w8: expected 2-D x, got ", x_2d.dim(), "-D");
  if (x_2d.size(0) == 0) return at::empty({0, weight.size(0)}, x_2d.options());
  switch (choose(x_2d, w_q, group, stream_on)) {
    case Kernel::kSkinny:
      return kSkinny(w_q, skinny_rows(x_2d), w_s, bias, cu_count, group);
    case Kernel::kStream:
      return kStream(stream_rows(x_2d), w_q, w_s, bias, group, -1);
    case Kernel::kBf16:
      break;
  }
  // The bf16 GEMM (vLLM's rocm_unquantized_gemm, hipBLASLt under the hood) in
  // kSliceRows-row slices when K >= kSliceMinK: hipBLASLt drops from ~41 to
  // ~29 TFLOPS past ~1K rows on the long-K linears (the rule of linear_fp8,
  // dispatch/common.h). The bias is the GEMM's own, so every slice gets it.
  const int64_t m = x_2d.size(0);
  if (slice_gemm(m, x_2d.size(1))) {
    Tensor out = x_2d.new_empty({m, weight.size(0)});
    for (int64_t i = 0; i < m; i += kSliceRows)
      out.slice(0, i, i + kSliceRows)
          .copy_(kBf16Gemm(x_2d.slice(0, i, i + kSliceRows), weight, bias));
    return out;
  }
  return kBf16Gemm(x_2d, weight, bias);
}

// Meta: [M, N] in x's dtype, M kept symbolic (dense_w8._fake).
Tensor dense_w8_meta(CT x_2d, CT weight, CT, CT, COT, int64_t, int64_t, bool) {
  return meta::new_empty(x_2d, {x_2d.sym_size(0), weight.sym_size(0)});
}

// The kernel and its trailing config argument: the skinny kernel's
// group_size, the stream kernel's cfg (-1), 0 for the bf16 GEMM.
std::tuple<std::string, int64_t> dense_w8_choose(CT x_2d, CT, CT w_q, CT, COT, int64_t,
                                                 int64_t group, bool stream_on) {
  const Kernel k = choose(x_2d, w_q, group, stream_on);
  const int64_t cfg = k == Kernel::kSkinny ? group : k == Kernel::kStream ? -1 : 0;
  return {name_of(k), cfg};
}

// ---- dense_w8: load time --------------------------------------------------------

// dense_w8._quantize: bf16 [N, K] -> (uint8b128 [N, K] padded rows, scales in
// w's dtype, group). Group 128 when K % 128 == 0, else per channel (0).
// Chunked by kChunkRows to bound peak fp32/int32 load memory, and rounded
// against the stored scale (avoiding up to 0.4 % systematic bf16 scale bias).
std::tuple<Tensor, Tensor, int64_t> quantize(CT w) {
  at::NoGradGuard no_grad;
  TORCH_CHECK_VALUE(w.dim() == 2, "dense_w8_quantize: expected a 2-D [N, K] weight, got ", w.dim(),
                    "-D");
  const int64_t n = w.size(0), k = w.size(1);
  const int64_t group = k % kGroup == 0 ? kGroup : 0;
  const int64_t pad = k % kWeightCliffBytes == 0 ? kStridePadBytes : 0;
  const Tensor buf = at::empty({n, k + pad}, at::TensorOptions().dtype(at::kByte).device(w.device()));
  Tensor w_q = buf.slice(1, 0, k);
  Tensor w_s = group
                   ? at::empty({n, k / group}, at::TensorOptions().dtype(w.scalar_type()).device(w.device()))
                   : at::empty({n}, at::TensorOptions().dtype(w.scalar_type()).device(w.device()));
  for (int64_t r0 = 0; r0 < n; r0 += kChunkRows) {
    const Tensor wf = w.slice(0, r0, r0 + kChunkRows).to(at::kFloat);
    Tensor s, q;
    if (group) {
      const Tensor gwf = wf.view({-1, k / group, group});
      s = (gwf.abs().amax(-1) / 127.0).to(w.scalar_type());
      s.masked_fill_(s == 0, 1);
      q = at::round(gwf / s.to(at::kFloat).unsqueeze(-1)).view({-1, k});
    } else {
      s = (wf.abs().amax(-1) / 127.0).to(w.scalar_type());
      s.masked_fill_(s == 0, 1);
      q = at::round(wf / s.to(at::kFloat).unsqueeze(1));
    }
    w_q.slice(0, r0, r0 + kChunkRows).copy_(q.clamp(-127, 127).add_(128));
    w_s.slice(0, r0, r0 + kChunkRows).copy_(s);
  }
  return {w_q, w_s, group};
}

// Tensor.norm() with no arguments: torch.norm sends it to
// linalg.vector_norm(t, 2) (the Frobenius norm of the flattened tensor).
Tensor fro(CT t) { return at::linalg_vector_norm(t, 2); }

// Whether a C++ exception would reach Python as a RuntimeError (or one of its
// subclasses): what dense_w8's and lm_head_w8's `except RuntimeError` caught.
// The c10 errors torch raises as ValueError, TypeError, IndexError,
// BufferError or SyntaxError are not; nor is an exception a Python kernel
// (a hot-A/B override) raised, which crosses C++ as torch's python_error.
template <class F>
bool raised_runtime_error(F&& f, std::string* what = nullptr) {
  try {
    f();
  } catch (const c10::ValueError&) {
    throw;
  } catch (const c10::TypeError&) {
    throw;
  } catch (const c10::IndexError&) {
    throw;
  } catch (const c10::BufferError&) {
    throw;
  } catch (const c10::SyntaxError&) {
    throw;
  } catch (const c10::Error& e) {
    if (what) *what = e.what_without_backtrace();
    return true;
  }
  return false;
}

// The tensor work of dense_w8's convert(): one random row (the global
// generator of w's device, drawn before anything else as the Python did), its
// fp32 product with the bf16 weight, the int8 copy, the copy's product on
// w8a16_skinny_gemm, and the relative error. Returns the copy, its group and
// the status (kConvertOk, kConvertRefused, kConvertDisagrees); the caller
// keeps the copy only on kConvertOk.
// Forward declaration for deterministic load-time check RNG.
at::Generator new_generator(const at::Device& device);

std::tuple<Tensor, Tensor, int64_t, int64_t> convert(CT w, int64_t cu_count) {
  at::NoGradGuard no_grad;
  at::Generator gen = new_generator(w.device());
  gen.set_current_seed(0);
  const Tensor x = at::randn({1, w.size(1)}, gen, w.options());
  // Chunk the fp32 reference product by kChunkRows (matching quantize()) so a
  // large BF16 head never materializes a full [N, K] fp32 copy (e.g. 3 GiB).
  const Tensor xf = x.to(at::kFloat);
  const int64_t n = w.size(0);
  Tensor want = at::empty({1, n}, xf.options());
  for (int64_t r0 = 0; r0 < n; r0 += kChunkRows) {
    const int64_t r1 = std::min(r0 + kChunkRows, n);
    want.slice(1, r0, r1).copy_(at::matmul(xf, w.slice(0, r0, r1).to(at::kFloat).t()));
  }
  auto [w_q, w_s, group] = quantize(w);
  Tensor got;
  if (raised_runtime_error([&] { got = kSkinny(w_q, x, w_s, std::nullopt, cu_count, group); }))
    return {w_q, w_s, group, kConvertRefused};
  got = got.to(at::kFloat);
  const Tensor err = fro(got - want) / fro(want).clamp_min(1e-6);
  if (!at::isfinite(err).item<bool>() || at::gt(err, kMaxErr).item<bool>())
    return {w_q, w_s, group, kConvertDisagrees};
  return {w_q, w_s, group, kConvertOk};
}

// ---- lm_head_w8 -------------------------------------------------------------------

enum class HeadKernel { kNone, kSkinny, kWmma };

HeadKernel head_choose(CT x_2d) {
  const int64_t m = x_2d.size(0);
  if (m == 0) return HeadKernel::kNone;
  return m <= kHeadSkinnyMaxRows ? HeadKernel::kSkinny : HeadKernel::kWmma;
}

// lm_head_w8.head_logits: x [M, K] @ int8 head -> [M, N] in x's dtype.
Tensor head_logits(CT x_in, CT w_q, CT w_s, CT w_s32, COT bias, int64_t cu_count, int64_t group) {
  const int64_t m = x_in.size(0);
  if (m == 0) return at::empty({0, w_q.size(0)}, x_in.options());
  const Tensor x = x_in.contiguous();
  Tensor out;
  if (m <= kHeadSkinnyMaxRows)
    out = kSkinny(w_q, x, w_s, std::nullopt, cu_count, group);
  else
    out = kWmma(w_q, x, w_s32);
  return bias.has_value() ? out + *bias : out;
}

Tensor head_logits_meta(CT x, CT w_q, CT, CT, COT, int64_t, int64_t) {
  return meta::new_empty(x, {x.sym_size(0), w_q.sym_size(0)});
}

std::tuple<std::string, int64_t> head_choose_op(CT x, CT, CT, CT, COT, int64_t, int64_t group) {
  switch (head_choose(x)) {
    case HeadKernel::kNone: return {"none", 0};
    case HeadKernel::kSkinny: return {"w8a16_skinny_gemm", group};
    case HeadKernel::kWmma: return {"w8a8_wmma_gemm", 0};
  }
  return {"", 0};
}

// lm_head_w8.exact_logits: rows [M, K', H] (bf16 head rows), x [M, H] -> fp32
// [M, K']: bf16 products summed in fp32, unrounded.
Tensor exact_logits(CT rows, CT x) {
  return at::bmm(rows.to(at::kFloat), x.to(at::kFloat).unsqueeze(-1)).squeeze(-1);
}

// lm_head_rescore_select: per row of logits [M, N], the indices [M, k]
// (int64) of the k largest values, ties at the k-th value to the lower
// index, in index order. Deterministic: the k-th value comes from topk (a
// value, the same whichever tie topk breaks), the rest is comparisons, an
// integer scan and a scatter to distinct places. Rows with NaN logits may
// select fewer than k entries; the rest point at index 0.
Tensor select_top(CT logits, int64_t k) {
  TORCH_CHECK_VALUE(logits.dim() == 2, "lm_head_rescore_select: logits [M, N]");
  const int64_t m = logits.size(0), n = logits.size(1);
  k = std::min(k, n);
  const auto i64 = logits.options().dtype(at::kLong);
  if (m == 0 || k <= 0) return at::zeros({m, std::max<int64_t>(k, 0)}, i64);
  if (logits.is_cuda() && logits.stride(1) == 1 && k <= 128 &&
      (logits.scalar_type() == at::kBFloat16 || logits.scalar_type() == at::kHalf ||
       logits.scalar_type() == at::kFloat) &&
      op_registered("strix::lm_head_rescore_select_hip")) {
    return kSelectHip(logits, k);
  }
  // Replace NaNs with -inf so a stray NaN does not poison kth -> NaN and
  // collapse every selected index in the row to 0.
  const Tensor clean = at::where(at::isnan(logits),
                                 at::full({}, -std::numeric_limits<double>::infinity(), logits.options()),
                                 logits);
  const Tensor kth =
      std::get<0>(at::topk(clean, k, -1, /*largest=*/true, /*sorted=*/false)).amin(-1, true);
  const Tensor gt = at::gt(clean, kth);
  const Tensor eq = at::eq(clean, kth);
  const Tensor need = at::sub(at::full({m, 1}, k, i64), gt.sum(-1, true, at::kLong));
  const Tensor take = at::logical_and(eq, at::le(eq.cumsum(-1, at::kLong), need));
  const Tensor sel = at::logical_or(gt, take);
  // Selected entries go to 0..k-1 in index order, the rest to column k.
  const Tensor pos = at::where(sel, sel.cumsum(-1, at::kLong) - 1, at::full({}, k, i64));
  Tensor out = at::zeros({m, k + 1}, i64);
  out.scatter_(1, pos, at::arange(n, i64).expand({m, n}));
  return out.narrow(1, 0, k).contiguous();
}

Tensor select_top_meta(CT logits, int64_t k) {
  const c10::SymInt kk = logits.sym_size(1).min(c10::SymInt(std::max<int64_t>(k, 0)));
  return meta::new_empty(logits, {logits.sym_size(0), kk}, at::kLong);
}

// lm_head_rescore_apply: logits [M, N] with the entries `top` [M, k]
// recomputed from the head rows (weight [N, H]) and x [M, H]: the products
// in fp32 (exact for bf16 and fp16 operands) summed by ATen's reduction (no
// atomics: a fixed order for a given shape, so a row's bits may depend on
// how many rows come with it, not on the run), + bias, rounded once to the logits' dtype;
// every other logit capped at the smallest recomputed one. Returns a new
// tensor. Deterministic for distinct indices (select_top's).
Tensor apply_top(CT logits, CT top, CT weight, CT x, COT bias) {
  TORCH_CHECK_VALUE(logits.dim() == 2 && top.dim() == 2 && x.dim() == 2,
                    "lm_head_rescore_apply: logits [M, N], top [M, k], x [M, H]");
  const int64_t m = top.size(0), k = top.size(1), h = x.size(1);
  if (m == 0 || k == 0) return logits.clone();
  const Tensor rows = weight.index_select(0, top.reshape(-1)).view({m, k, h});
  Tensor exact = at::mul(rows.to(at::kFloat), x.to(at::kFloat).unsqueeze(1)).sum(-1);
  if (bias.has_value()) {
    c10::List<std::optional<Tensor>> idx;
    idx.push_back(top);
    exact = exact + at::index(bias->to(at::kFloat), idx);
  }
  exact = exact.to(logits.scalar_type());
  Tensor out = at::minimum(logits, exact.amin(-1, /*keepdim=*/true));
  out.scatter_(1, top, exact);
  return out;
}

Tensor apply_top_meta(CT logits, CT, CT, CT, COT) {
  return meta::new_empty(logits, {logits.sym_size(0), logits.sym_size(1)});
}

// The deterministic rescore of `logits` (rows of x), in chunks of
// kRescoreRows rows (bounded temporaries for prompt logprobs). Returns the
// logits and the [M, k] indices.
std::tuple<Tensor, Tensor> rescore_det(CT logits, CT x_2d, CT weight, COT bias, int64_t k) {
  const int64_t m = logits.size(0);
  if (m <= kRescoreRows) {
    const Tensor top = kSelect(logits, k);
    return {kApply(logits, top, weight, x_2d, bias), top};
  }
  Tensor out = at::empty_like(logits);
  Tensor top = at::empty({m, std::min(k, logits.size(1))}, logits.options().dtype(at::kLong));
  for (int64_t r0 = 0; r0 < m; r0 += kRescoreRows) {
    const Tensor l = logits.slice(0, r0, r0 + kRescoreRows);
    const Tensor t = kSelect(l, k);
    out.slice(0, r0, r0 + kRescoreRows).copy_(
        kApply(l, t, weight, x_2d.slice(0, r0, r0 + kRescoreRows), bias));
    top.slice(0, r0, r0 + kRescoreRows).copy_(t);
  }
  return {out, top};
}

// lm_head_w8.rescore_with_top: int8 logits with each row's top k recomputed
// from the bf16 weight, and the [M, k] indices it recomputed. Up to
// kRescoreStableRows rows the first form (topk + bmm, bits unchanged), past
// it the deterministic one (rescore_det; see the header).
std::tuple<Tensor, Tensor> rescore_top(CT x_2d, CT w_q, CT w_s, CT w_s32, CT weight, COT bias,
                                       int64_t cu_count, int64_t group, int64_t k, bool out_fp32) {
  Tensor logits = head_logits(x_2d, w_q, w_s, w_s32, bias, cu_count, group);
  if (out_fp32) logits = logits.to(at::kFloat);
  const int64_t m = x_2d.size(0), h = x_2d.size(1);
  k = std::min(k, logits.size(1));
  if (m == 0 || k <= 0) return {logits, at::empty({m, std::max<int64_t>(k, 0)}, logits.options().dtype(at::kLong))};
  if (m > kRescoreStableRows) return rescore_det(logits, x_2d, weight, bias, k);
  const Tensor top = std::get<1>(at::topk(logits, k, -1, /*largest=*/true, /*sorted=*/false));
  const Tensor rows = weight.index_select(0, top.reshape(-1)).view({m, k, h});
  Tensor exact = exact_logits(rows, x_2d);
  if (bias.has_value()) {
    c10::List<std::optional<Tensor>> idx;
    idx.push_back(top);
    exact = exact + at::index(bias->to(at::kFloat), idx);
  }
  exact = exact.to(logits.scalar_type());
  // Every logit outside the top k is at most the smallest recomputed one, so
  // an int8 overestimate cannot take the argmax from the rescored set.
  at::minimum_out(logits, logits, exact.amin(-1, /*keepdim=*/true));
  logits.scatter_(1, top, exact);
  return {logits, top};
}

// ---- lm_head w4rescore -----------------------------------------------------------

// The int4 head's logits (w_q4: w4a16_skinny_gemm's packed layout, w_s4
// [N, K / group] scales in x's dtype), [M, n]: 1-16 rows on the skinny op,
// 17-64 on the stream op, more in chunks of 64 rows.
Tensor w4_logits(CT x, CT w_q4, CT w_s4, int64_t group, int64_t n) {
  const int64_t m = x.size(0);
  // w4a16_stream_gemm requires K % 256 == 0; when K % 256 != 0, chunk through
  // w4a16_skinny_gemm in slices of kW4SkinnyMaxRows (16).
  const bool can_stream = (x.size(1) % 256 == 0);
  const int64_t step = can_stream ? kW4MaxRows : kW4SkinnyMaxRows;
  auto one = [&](CT xs) {
    Tensor l = (!can_stream || xs.size(0) <= kW4SkinnyMaxRows)
                   ? kW4Skinny(xs, w_q4, w_s4, std::nullopt, group, -1)
                   : kW4Stream(xs, w_q4, w_s4, std::nullopt, group, -1);
    return l.size(1) > n ? l.narrow(1, 0, n) : l;
  };
  if (m <= step) return one(x);
  Tensor out = at::empty({m, n}, x.options());
  for (int64_t r0 = 0; r0 < m; r0 += step)
    out.slice(0, r0, r0 + step).copy_(one(x.slice(0, r0, r0 + step)));
  return out;
}

// Pure int4 logits without bf16 rescoring (used by shared-head MTP drafts;
// the target verifies every token with the full rescored head).
Tensor lm_head_w4(CT x_in, CT w_q4, CT w_s4, COT bias, int64_t group, int64_t n) {
  const bool aligned = x_in.is_contiguous() &&
                       reinterpret_cast<uintptr_t>(x_in.data_ptr()) % 16 == 0;
  const Tensor x = aligned ? x_in : x_in.clone(at::MemoryFormat::Contiguous);
  const int64_t m = x.size(0);
  if (m == 0) return at::empty({0, n}, x.options());
  Tensor logits = w4_logits(x, w_q4, w_s4, group, n);
  if (bias.has_value()) logits = logits + *bias;
  return logits;
}

Tensor lm_head_w4_meta(CT x, CT, CT, COT, int64_t, int64_t n) {
  return meta::new_empty(x, {x.sym_size(0), c10::SymInt(n)});
}

// lm_head_w4_rescore_top: logits of the int4 head with each row's top k
// recomputed from the bf16 `weight` (rescore_det: deterministic), and the
// [M, k] indices. Greedy argmax is the bf16 head's whenever that argmax is in
// the int4 top k. Any row count (more than kW4MaxRows: prompt logprobs, in
// chunks). `stats` (int64 [3] on the device, optional, diagnostics only):
// adds the rows, the rows whose bf16 argmax (at::linear: one more bf16 head
// pass) is outside the int4 top k, and the rows whose returned argmax
// differs from it. No host sync.
std::tuple<Tensor, Tensor> w4_rescore_top(CT x_in, CT w_q4, CT w_s4, CT weight, COT bias,
                                          int64_t group, int64_t k, bool out_fp32,
                                          const std::optional<Tensor>& stats) {
  // The w4a16 kernels read rows in 16-byte vectors (draft_head._aligned_rows).
  const bool aligned = x_in.is_contiguous() &&
                       reinterpret_cast<uintptr_t>(x_in.data_ptr()) % 16 == 0;
  const Tensor x = aligned ? x_in : x_in.clone(at::MemoryFormat::Contiguous);
  const int64_t m = x.size(0), n = weight.size(0);
  k = std::min(k, n);
  const auto i64 = x.options().dtype(at::kLong);
  if (m == 0) {
    return {at::empty({0, n}, out_fp32 ? x.options().dtype(at::kFloat) : x.options()),
            at::empty({0, k}, i64)};
  }
  Tensor logits = w4_logits(x, w_q4, w_s4, group, n);
  if (bias.has_value()) logits = logits + *bias;
  if (out_fp32) logits = logits.to(at::kFloat);
  auto [out, top] = rescore_det(logits, x, weight, bias, k);
  if (stats.has_value()) {
    const Tensor best = at::linear(x, weight, bias).argmax(-1);
    const Tensor miss = at::eq(top, best.unsqueeze(1)).any(-1).logical_not().sum();
    const Tensor diff = at::ne(out.argmax(-1), best).sum();
    Tensor st = *stats;
    st.narrow(0, 0, 1).add_(m);
    st.narrow(0, 1, 1).add_(miss);
    st.narrow(0, 2, 1).add_(diff);
  }
  return {out, top};
}

std::tuple<Tensor, Tensor> w4_rescore_top_meta(CT x, CT, CT, CT weight, COT, int64_t,
                                               int64_t k, bool out_fp32,
                                               const std::optional<Tensor>&) {
  const c10::SymInt n = weight.sym_size(0);
  Tensor logits = meta::new_empty(x, {x.sym_size(0), n},
                                  out_fp32 ? std::optional<at::ScalarType>(at::kFloat)
                                           : std::nullopt);
  Tensor top = meta::new_empty(x, {x.sym_size(0), n.min(c10::SymInt(k))}, at::kLong);
  return {logits, top};
}

// ---- lm_head w2rescore -----------------------------------------------------------

Tensor w2_logits(CT x, CT w_q2, CT w_sm2, int64_t group, int64_t n) {
  const int64_t m = x.size(0);
  const int64_t step = kW4SkinnyMaxRows;
  auto one = [&](CT xs) {
    Tensor l = kW2Skinny(xs, w_q2, w_sm2, std::nullopt, group);
    return l.size(1) > n ? l.narrow(1, 0, n) : l;
  };
  if (m <= step) return one(x);
  Tensor out = at::empty({m, n}, x.options());
  for (int64_t r0 = 0; r0 < m; r0 += step)
    out.slice(0, r0, r0 + step).copy_(one(x.slice(0, r0, r0 + step)));
  return out;
}

Tensor lm_head_w2(CT x_in, CT w_q2, CT w_sm2, COT bias, int64_t group, int64_t n) {
  const bool aligned = x_in.is_contiguous() &&
                       reinterpret_cast<uintptr_t>(x_in.data_ptr()) % 16 == 0;
  const Tensor x = aligned ? x_in : x_in.clone(at::MemoryFormat::Contiguous);
  const int64_t m = x.size(0);
  if (m == 0) return at::empty({0, n}, x.options());
  Tensor logits = w2_logits(x, w_q2, w_sm2, group, n);
  if (bias.has_value()) logits = logits + *bias;
  return logits;
}

Tensor lm_head_w2_meta(CT x, CT, CT, COT, int64_t, int64_t n) {
  return meta::new_empty(x, {x.sym_size(0), c10::SymInt(n)});
}

std::tuple<Tensor, Tensor> w2_rescore_top(CT x_in, CT w_q2, CT w_sm2, CT weight, COT bias,
                                          int64_t group, int64_t k, bool out_fp32,
                                          const std::optional<Tensor>& stats) {
  const bool aligned = x_in.is_contiguous() &&
                       reinterpret_cast<uintptr_t>(x_in.data_ptr()) % 16 == 0;
  const Tensor x = aligned ? x_in : x_in.clone(at::MemoryFormat::Contiguous);
  const int64_t m = x.size(0), n = weight.size(0);
  k = std::min(k, n);
  const auto i64 = x.options().dtype(at::kLong);
  if (m == 0) {
    return {at::empty({0, n}, out_fp32 ? x.options().dtype(at::kFloat) : x.options()),
            at::empty({0, k}, i64)};
  }
  Tensor logits = w2_logits(x, w_q2, w_sm2, group, n);
  if (bias.has_value()) logits = logits + *bias;
  if (out_fp32) logits = logits.to(at::kFloat);
  auto [out, top] = rescore_det(logits, x, weight, bias, k);
  if (stats.has_value()) {
    const Tensor best = at::linear(x, weight, bias).argmax(-1);
    const Tensor miss = at::eq(top, best.unsqueeze(1)).any(-1).logical_not().sum();
    const Tensor diff = at::ne(out.argmax(-1), best).sum();
    Tensor st = *stats;
    st.narrow(0, 0, 1).add_(m);
    st.narrow(0, 1, 1).add_(miss);
    st.narrow(0, 2, 1).add_(diff);
  }
  return {out, top};
}

std::tuple<Tensor, Tensor> w2_rescore_top_meta(CT x, CT, CT, CT weight, COT, int64_t,
                                               int64_t k, bool out_fp32,
                                               const std::optional<Tensor>&) {
  const c10::SymInt n = weight.sym_size(0);
  Tensor logits = meta::new_empty(x, {x.sym_size(0), n},
                                  out_fp32 ? std::optional<at::ScalarType>(at::kFloat)
                                           : std::nullopt);
  Tensor top = meta::new_empty(x, {x.sym_size(0), n.min(c10::SymInt(k))}, at::kLong);
  return {logits, top};
}

Tensor rescore(CT x_2d, CT w_q, CT w_s, CT w_s32, CT weight, COT bias, int64_t cu_count,
               int64_t group, int64_t k, bool out_fp32) {
  return std::get<0>(rescore_top(x_2d, w_q, w_s, w_s32, weight, bias, cu_count, group, k, out_fp32));
}

Tensor rescore_meta(CT x, CT w_q, CT, CT, CT, COT, int64_t, int64_t, int64_t, bool out_fp32) {
  return meta::new_empty(x, {x.sym_size(0), w_q.sym_size(0)},
                         out_fp32 ? std::optional<at::ScalarType>(at::kFloat) : std::nullopt);
}

std::tuple<Tensor, Tensor> rescore_top_meta(CT x, CT w_q, CT, CT, CT, COT, int64_t, int64_t,
                                            int64_t k, bool out_fp32) {
  const c10::SymInt n = w_q.sym_size(0);
  Tensor logits = meta::new_empty(x, {x.sym_size(0), n},
                                  out_fp32 ? std::optional<at::ScalarType>(at::kFloat)
                                           : std::nullopt);
  Tensor top = meta::new_empty(x, {x.sym_size(0), n.min(c10::SymInt(k))}, at::kLong);
  return {logits, top};
}

// lm_head_w8.quantize: bf16/fp16 [N, K] -> (uint8b128 [N, K] with padded rows,
// scales [N, K/group] in w's dtype for the skinny op, fp32 [K/group, N] for
// the WMMA op). The scale is rounded to w's dtype before the weight is
// divided by it, so the stored scale is the one the weight was rounded
// against (rounding it afterwards adds up to 0.4 % of systematic error per
// bf16 group). `chunk_rows` rows per pass bound the fp32 temporaries.
std::tuple<Tensor, Tensor, Tensor> head_quantize(CT w, int64_t group, int64_t chunk_rows) {
  at::NoGradGuard no_grad;
  TORCH_CHECK_VALUE(w.dim() == 2, "lm_head_w8_quantize: expected a 2-D [N, K] weight, got ",
                    w.dim(), "-D");
  TORCH_CHECK_VALUE(chunk_rows > 0, "lm_head_w8_quantize: chunk_rows must be positive, got ",
                    chunk_rows);
  const int64_t n = w.size(0), k = w.size(1);
  TORCH_CHECK_VALUE(group != 0, "integer division or modulo by zero");
  const int64_t g = k / group - ((k % group != 0 && ((k < 0) != (group < 0))) ? 1 : 0);
  const int64_t pad = k % kWeightCliffBytes == 0 ? kStridePadBytes : 0;
  const Tensor buf = at::empty({n, k + pad}, at::TensorOptions().dtype(at::kByte).device(w.device()));
  Tensor w_q = buf.slice(1, 0, k);
  Tensor w_s = at::empty({n, g}, at::TensorOptions().dtype(w.scalar_type()).device(w.device()));
  for (int64_t r0 = 0; chunk_rows > 0 && r0 < n; r0 += chunk_rows) {
    const Tensor wf = w.slice(0, r0, r0 + chunk_rows).to(at::kFloat).view({-1, g, group});
    Tensor s = (wf.abs().amax(-1) / 127.0).to(w.scalar_type());
    // A group that is (or rounds to) all zero: any scale stores q = 0.
    s.masked_fill_(s == 0, 1);
    const Tensor q = at::round(wf / s.to(at::kFloat).unsqueeze(-1)).clamp_(-127, 127).add_(128);
    w_q.slice(0, r0, r0 + chunk_rows).copy_(q.view({-1, k}));
    w_s.slice(0, r0, r0 + chunk_rows).copy_(s);
  }
  Tensor w_s32 = w_s.to(at::kFloat).t().contiguous();
  return {w_q, w_s, w_s32};
}

// lm_head_w8._rel_err, as a Python float.
double rel_err(CT got, CT want_in) {
  const Tensor want = want_in.to(at::kFloat);
  return (fro(got.to(at::kFloat) - want) / fro(want).clamp_min(1e-6)).item<double>();
}

// Python's f"{v:.4f}".
std::string fmt4(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.4f", v);
  return buf;
}

// A new generator for `device`, as torch.Generator(device=device).
at::Generator new_generator(const at::Device& device) {
  if (device.is_cpu()) return at::detail::createCPUGenerator();
  if (device.is_cuda()) return at::detail::getCUDAHooks().getNewGenerator(device.index());
  return at::globalContext().getAcceleratorHooksInterface(device.type()).getNewGenerator(
      device.index());
}

// lm_head_w8.check: None if the int8 head matches the bf16 one on 16 seeded
// random rows (1 row on the skinny op, 16 on the WMMA op; with k, the
// rescored argmax too), else why.
std::optional<std::string> head_check(CT weight, CT w_q, CT w_s, CT w_s32, int64_t cu_count,
                                      int64_t group, int64_t k) {
  at::NoGradGuard no_grad;
  at::Generator gen = new_generator(weight.device());
  {
    std::lock_guard<std::mutex> lock(gen.mutex());
    gen.set_current_seed(0);
  }
  const Tensor x = at::randn({16, weight.size(1)}, gen, weight.options());
  const Tensor ref = at::linear(x, weight);
  double e1 = 0, e16 = 0;
  std::string what;
  if (raised_runtime_error(
          [&] {
            e1 = rel_err(head_logits(x.slice(0, 0, 1), w_q, w_s, w_s32, std::nullopt, cu_count,
                                     group),
                         ref.slice(0, 0, 1));
            e16 = rel_err(head_logits(x, w_q, w_s, w_s32, std::nullopt, cu_count, group), ref);
          },
          &what))
    return "kernel refused it (" + what + ")";
  if (!(e1 < kMaxErrSkinny && e16 < kMaxErrWmma))
    return "relative error " + fmt4(e1) + " (1 row) / " + fmt4(e16) + " (16 rows)";
  if (k) {
    const Tensor out = rescore(x, w_q, w_s, w_s32, weight, std::nullopt, cu_count, group, k, false);
    const Tensor best = out.argmax(-1);
    // Ties within one bf16 step of the max count as equal.
    const Tensor top = ref.to(at::kFloat).amax(-1);
    const Tensor picked = ref.to(at::kFloat).gather(1, best.unsqueeze(1)).squeeze(1);
    if (((top - picked) > top.abs() * std::ldexp(1.0, -7)).any().item<bool>())
      return std::string("rescored argmax differs from bf16");
  }
  return std::nullopt;
}

// strix._C constants for the compatibility aliases of strix_vllm.dense_w8 and
// strix_vllm.lm_head_w8.
void add_py(pybind11::module_& m) {
  m.attr("DENSE_W8_MAX_SKINNY_BATCH_SIZE") = kMaxSkinnyBatchSize;
  m.attr("DENSE_W8_ALWAYS_ROWS") = kAlwaysRows;
  m.attr("DENSE_W8_LARGE_NUMEL") = kLargeNumel;
  m.attr("DENSE_W8_STREAM_MAX_ROWS") = kStreamMaxRows;
  m.attr("DENSE_W8_GROUP") = kGroup;
  m.attr("DENSE_W8_MAX_ERR") = kMaxErr;
  m.attr("DENSE_W8_CONVERT_OK") = kConvertOk;
  m.attr("DENSE_W8_CONVERT_REFUSED") = kConvertRefused;
  m.attr("DENSE_W8_CONVERT_DISAGREES") = kConvertDisagrees;
  m.attr("LM_HEAD_W8_SKINNY_MAX_ROWS") = kHeadSkinnyMaxRows;
  m.attr("LM_HEAD_W8_RESCORE_ROWS") = kRescoreRows;
  m.attr("LM_HEAD_W8_RESCORE_STABLE_ROWS") = kRescoreStableRows;
  m.attr("LM_HEAD_W4_SKINNY_MAX_ROWS") = kW4SkinnyMaxRows;
  m.attr("LM_HEAD_W4_MAX_ROWS") = kW4MaxRows;
  m.attr("LM_HEAD_W8_CHUNK_ROWS") = kChunkRows;
  m.attr("LM_HEAD_W8_WEIGHT_CLIFF_BYTES") = kWeightCliffBytes;
  m.attr("LM_HEAD_W8_STRIDE_PAD_BYTES") = kStridePadBytes;
  m.attr("LM_HEAD_W8_MAX_ERR_SKINNY") = kMaxErrSkinny;
  m.attr("LM_HEAD_W8_MAX_ERR_WMMA") = kMaxErrWmma;
}

}  // namespace
}  // namespace strix::dense_w8

STRIX_PY_REGISTER(strix::dense_w8::add_py);

TORCH_LIBRARY_FRAGMENT(strix, m) {
  // dense_w8's linear: x [M, K] against the int8 copy (w_q uint8b128 [N, K],
  // w_s [N, K/group] or [N]) of `weight` (bf16 [N, K], for the rows the copy
  // does not serve); stream_on is ARCH_GATED's dense_w8_verify. Returns [M, N].
  m.def(
      "dense_w8(Tensor x, Tensor weight, Tensor w_q, Tensor w_s, Tensor? bias, int cu_count, "
      "int group, bool stream_on) -> Tensor");
  // Which kernel dense_w8 runs (w8a16_skinny_gemm, w8a16_stream_gemm or
  // rocm_unquantized_gemm) and its trailing config argument (group, -1, 0).
  m.def(
      "dense_w8_choose(Tensor x, Tensor weight, Tensor w_q, Tensor w_s, Tensor? bias, "
      "int cu_count, int group, bool stream_on) -> (str, int)");
  // Row policies (no tensor: hot-A/B candidates override them at
  // CompositeExplicitAutograd).
  m.def("dense_w8_skinny_ok(int rows, int numel) -> bool");
  m.def("dense_w8_stream_ok(int rows, int k, int group, bool on) -> bool");
  // Load time: the int8 copy of a bf16 [N, K] weight, and the copy with its
  // check against the bf16 product (status: DENSE_W8_CONVERT_* in strix._C).
  m.def("dense_w8_quantize(Tensor w) -> (Tensor, Tensor, int)");
  m.def("dense_w8_convert(Tensor w, int cu_count) -> (Tensor, Tensor, int, int)");
  // The int8 LM head: x [M, K] -> logits [M, N] in x's dtype.
  m.def(
      "lm_head_w8(Tensor x, Tensor w_q, Tensor w_s, Tensor w_s32, Tensor? bias, int cu_count, "
      "int group) -> Tensor");
  m.def(
      "lm_head_w8_choose(Tensor x, Tensor w_q, Tensor w_s, Tensor w_s32, Tensor? bias, "
      "int cu_count, int group) -> (str, int)");
  // The rescore mode: int8 logits with each row's top k recomputed from the
  // bf16 `weight` (fp32 logits with out_fp32), and with the [M, k] indices.
  m.def(
      "lm_head_w8_rescore(Tensor x, Tensor w_q, Tensor w_s, Tensor w_s32, Tensor weight, "
      "Tensor? bias, int cu_count, int group, int k, bool out_fp32) -> Tensor");
  m.def(
      "lm_head_w8_rescore_top(Tensor x, Tensor w_q, Tensor w_s, Tensor w_s32, Tensor weight, "
      "Tensor? bias, int cu_count, int group, int k, bool out_fp32) -> (Tensor, Tensor)");
  // Load time: the int8 head and its check (None, or why it was refused).
  m.def("lm_head_w8_quantize(Tensor w, int group, int chunk_rows=8192) -> (Tensor, Tensor, Tensor)");
  m.def(
      "lm_head_w8_check(Tensor weight, Tensor w_q, Tensor w_s, Tensor w_s32, int cu_count, "
      "int group, int k) -> str?");
  // The deterministic rescore's two steps (also on CPU tensors): each row's k
  // largest logits, ties to the lower index, by index; and the logits with
  // those entries recomputed from the head rows, the rest capped.
  m.def("lm_head_rescore_select(Tensor logits, int k) -> Tensor");
  m.def(
      "lm_head_rescore_apply(Tensor logits, Tensor top, Tensor weight, Tensor x, Tensor? bias) "
      "-> Tensor");
  m.def(
      "lm_head_w4(Tensor x, Tensor w_q4, Tensor w_s4, Tensor? bias, "
      "int group, int n) -> Tensor");
  // STRIX_LM_HEAD_W8=w4rescore: the int4 head (w4a16 skinny / stream) with
  // each row's top k recomputed from the bf16 weight; stats (int64 [3],
  // optional): rows, bf16 argmax outside the top k, returned argmax differs.
  m.def(
      "lm_head_w4_rescore_top(Tensor x, Tensor w_q4, Tensor w_s4, Tensor weight, Tensor? bias, "
      "int group, int k, bool out_fp32, Tensor(a!)? stats=None) -> (Tensor, Tensor)");
  m.def(
      "lm_head_w2(Tensor x, Tensor w_q2, Tensor w_sm2, Tensor? bias, "
      "int group, int n) -> Tensor");
  m.def(
      "lm_head_w2_rescore_top(Tensor x, Tensor w_q2, Tensor w_sm2, Tensor weight, Tensor? bias, "
      "int group, int k, bool out_fp32, Tensor(a!)? stats=None) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  namespace d = strix::dense_w8;
  m.impl("dense_w8", &d::dense_w8);
  m.impl("dense_w8_choose", &d::dense_w8_choose);
  m.impl("dense_w8_skinny_ok", &d::skinny_ok);
  m.impl("dense_w8_stream_ok", &d::stream_ok);
  m.impl("dense_w8_quantize", &d::quantize);
  m.impl("dense_w8_convert", &d::convert);
  m.impl("lm_head_w8", &d::head_logits);
  m.impl("lm_head_w8_choose", &d::head_choose_op);
  m.impl("lm_head_w8_rescore", &d::rescore);
  m.impl("lm_head_w8_rescore_top", &d::rescore_top);
  m.impl("lm_head_w8_quantize", &d::head_quantize);
  m.impl("lm_head_w8_check", &d::head_check);
  m.impl("lm_head_rescore_select", &d::select_top);
  m.impl("lm_head_rescore_apply", &d::apply_top);
  m.impl("lm_head_w4", &d::lm_head_w4);
  m.impl("lm_head_w4_rescore_top", &d::w4_rescore_top);
  m.impl("lm_head_w2", &d::lm_head_w2);
  m.impl("lm_head_w2_rescore_top", &d::w2_rescore_top);
}

// FakeTensor / Inductor: the outputs with the token dimension left symbolic.
TORCH_LIBRARY_IMPL(strix, Meta, m) {
  namespace d = strix::dense_w8;
  m.impl("dense_w8", &d::dense_w8_meta);
  m.impl("lm_head_w8", &d::head_logits_meta);
  m.impl("lm_head_w8_rescore", &d::rescore_meta);
  m.impl("lm_head_w8_rescore_top", &d::rescore_top_meta);
  m.impl("lm_head_rescore_select", &d::select_top_meta);
  m.impl("lm_head_rescore_apply", &d::apply_top_meta);
  m.impl("lm_head_w4", &d::lm_head_w4_meta);
  m.impl("lm_head_w4_rescore_top", &d::w4_rescore_top_meta);
  m.impl("lm_head_w2", &d::lm_head_w2_meta);
  m.impl("lm_head_w2_rescore_top", &d::w2_rescore_top_meta);
}
