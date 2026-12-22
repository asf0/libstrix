// SPDX-License-Identifier: GPL-3.0-only
// Shared by the C++ dispatch layer (csrc/dispatch/*.cpp, plain C++, symbols
// hidden): the ABI version and build id, environment variables read the way
// the Python plugin reads them, cached dispatcher handles for calling ops,
// SymInt-safe Meta helpers, and helpers more than one family uses
// (pack_w8_rows, the W8A8 scale cache, mxfp4_use_dequant).
//
// Ported line by line from python/strix_vllm (tests/legacy holds the frozen
// originals): same arithmetic, same checks, same thresholds.
#pragma once

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/SymInt.h>

#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

// What python/strix expects of _C.so (strix/__init__.py checks it against
// torch.ops.strix.abi_version() at import). Bump it whenever an op or a
// pybind name the Python side calls is added, removed or changes signature,
// so new Python on an old _C.so (or the reverse) fails at import with a clear
// message instead of at the first call.
#define STRIX_ABI_VERSION 20

namespace strix {

// The id csrc/dispatch/buildid.py derived from the sources (generated
// strix_buildid.cpp); the same text is in python/strix/_C.buildid.
const char* build_id();

// ---- environment ----------------------------------------------------------
//
// The plugin reads STRIX_* variables at three moments, and C++ keeps each
// variable's moment and its parse behaviour (plan D6). os.environ writes go
// through putenv/unsetenv, so getenv here sees what Python set.
//
//   moment                       C++
//   module import                Var(..., When::kImport): read by
//                                dispatch_init(group), called from the module
//                                import that reads it in Python today (or at
//                                first use if nothing called dispatch_init)
//   first call, then cached      Var(..., When::kFirstCall); dispatch_init
//                                forgets the value (a fresh import)
//   every call                   get_int / get_float / raw / disabled
//
// Parse behaviour of the Python expression it replaces:
//   int(os.environ.get(X, "16"))           Parse::kStrict: unset -> default;
//                                          "" or junk raise ValueError
//   int(os.environ.get(X) or 16)           Parse::kEmptyIsDefault: unset or
//                                          "" -> default; junk raises
//   try: int(os.environ.get(X, "") or 9)   Parse::kFallback: unset, "" or
//   except ValueError: 9                   junk -> default
// Values parse as Python's int() / float() do on ASCII text: surrounding
// whitespace, a sign, `_` between digits; float() also takes inf, infinity
// and nan. Non-ASCII digits or whitespace count as junk, and so does an int
// outside int64.
namespace env {

enum class Parse { kStrict, kEmptyIsDefault, kFallback };
enum class When { kImport, kFirstCall };

// getenv(name), every call.
std::optional<std::string> raw(const char* name);
// Python's int(s) / float(s); nullopt where Python raises ValueError.
std::optional<int64_t> parse_int(std::string_view s);
std::optional<double> parse_float(std::string_view s);
// The variable now, parsed per `parse` (kStrict and kEmptyIsDefault raise
// ValueError naming the variable).
int64_t get_int(const char* name, int64_t def, Parse parse);
double get_float(const char* name, double def, Parse parse);
// strix_vllm._env_names(var): the comma-separated names, stripped, non-empty.
std::set<std::string> names(const char* var);
// strix_vllm.disabled(op): "all" or op in STRIX_DISABLE.
bool disabled(std::string_view op);
// op in STRIX_ENABLE (as `"x" in _env_names("STRIX_ENABLE")`; no "all").
bool enabled(std::string_view op);

class VarBase {
 public:
  VarBase(const char* group, const char* name, When when);
  VarBase(const VarBase&) = delete;
  VarBase& operator=(const VarBase&) = delete;
  virtual ~VarBase() = default;
  const char* group() const { return group_; }
  const char* name() const { return name_; }
  When when() const { return when_; }
  virtual void refresh() = 0;  // read and parse now
  virtual void reset() = 0;    // the next get() reads it

 private:
  const char* group_;
  const char* name_;
  When when_;
};

// One cached variable (int64_t or double), declared once at namespace scope:
//   static env::Var<int64_t> kBm64Rows{"moe", "STRIX_MOE_BM64_ROWS", 64,
//                                       env::Parse::kStrict, env::When::kImport};
//   ... kBm64Rows.get() ...
template <class T>
class Var final : public VarBase {
  static_assert(std::is_same_v<T, int64_t> || std::is_same_v<T, double>);

 public:
  Var(const char* group, const char* name, T def, Parse parse, When when)
      : VarBase(group, name, when), def_(def), parse_(parse) {}
  T get() {
    if (loaded_.load(std::memory_order_acquire)) return value_.load(std::memory_order_relaxed);
    refresh();
    return value_.load(std::memory_order_relaxed);
  }
  void refresh() override {
    T v;
    if constexpr (std::is_same_v<T, int64_t>)
      v = get_int(name(), def_, parse_);
    else
      v = get_float(name(), def_, parse_);
    value_.store(v, std::memory_order_relaxed);
    loaded_.store(true, std::memory_order_release);
  }
  void reset() override { loaded_.store(false, std::memory_order_release); }

 private:
  const T def_;
  const Parse parse_;
  std::atomic<bool> loaded_{false};
  std::atomic<T> value_{T{}};
};

// The strix::dispatch_init op: re-reads the kImport variables of `group` and
// forgets its kFirstCall ones ("" = every group). Returns how many it touched.
int64_t init(std::string_view group);

}  // namespace env

// ---- calling ops through the dispatcher ------------------------------------
//
// Family ops call kernels (strix::w8a16_skinny_gemm, vLLM's
// _rocm_C::wvSplitK_int4_g, ...) through the dispatcher, never as C++
// functions, so a dispatcher-level override (hot-A/B,
// bench/model/hot_candidates/_override.py) reaches every caller. The handle
// is looked up at the first call, never when _C.so loads (vLLM registers its
// ops later), and typed<>() checks the C++ signature against the schema then.
// A failed lookup is not cached: the next call tries again. The op must live
// as long as the process (strix ops, vLLM's ops): a handle to an op whose
// defining torch.library.Library is destroyed dangles. Overrides (IMPL
// libraries) come and go freely; the handle sees whichever kernel is current.
//   static const OpHandle<at::Tensor(const at::Tensor&, int64_t)> kOp{"strix::foo"};
//   at::Tensor y = kOp(x, 3);
template <class FuncType>
class OpHandle {
 public:
  constexpr explicit OpHandle(const char* name, const char* overload = "")
      : name_(name), overload_(overload) {}
  OpHandle(const OpHandle&) = delete;
  OpHandle& operator=(const OpHandle&) = delete;

  const c10::TypedOperatorHandle<FuncType>& get() const {
    if (const auto* h = ptr_.load(std::memory_order_acquire)) return *h;
    return lookup();
  }
  template <class... Args>
  decltype(auto) operator()(Args&&... args) const {
    return get().call(std::forward<Args>(args)...);
  }
  const char* name() const { return name_; }

 private:
  const c10::TypedOperatorHandle<FuncType>& lookup() const {
    std::lock_guard<std::mutex> lock(mu_);
    if (const auto* h = ptr_.load(std::memory_order_acquire)) return *h;
    auto op = c10::Dispatcher::singleton().findSchema({name_, overload_});
    TORCH_CHECK(op.has_value(), "strix: op ", name_, overload_[0] ? "." : "", overload_,
                " is not registered (yet)");
    handle_.emplace(op->template typed<FuncType>());
    ptr_.store(&*handle_, std::memory_order_release);
    return *handle_;
  }

  const char* name_;
  const char* overload_;
  mutable std::mutex mu_;
  mutable std::optional<c10::TypedOperatorHandle<FuncType>> handle_;
  mutable std::atomic<const c10::TypedOperatorHandle<FuncType>*> ptr_{nullptr};
};

// Whether the dispatcher has a schema for `name` (hasattr(torch.ops.ns, op)
// in Python): for the "is this op in this build" probes. Not cached.
bool op_registered(const char* name, const char* overload = "");

// ---- Meta kernels ----------------------------------------------------------
//
// vLLM marks the token dimension dynamic, so Meta kernels see symbolic sizes.
// Rule: Meta code reads sizes only through sym_size / sym_sizes (these
// helpers); .size() / .sizes() pin the size (a recompile per M) or throw.
// Outputs must match the real op's dtype and strides: Inductor asserts them.
namespace meta {

inline c10::SymInt rows(const at::Tensor& t) { return t.sym_size(0); }

// like.new_empty(sizes, dtype=dtype): contiguous, like's device.
inline at::Tensor new_empty(const at::Tensor& like, c10::SymIntArrayRef sizes,
                            std::optional<at::ScalarType> dtype = std::nullopt) {
  return at::empty_symint(sizes, like.options().dtype(dtype.value_or(like.scalar_type())));
}
inline at::Tensor new_empty(const at::Tensor& like, std::initializer_list<c10::SymInt> sizes,
                            std::optional<at::ScalarType> dtype = std::nullopt) {
  return new_empty(like, c10::SymIntArrayRef(sizes.begin(), sizes.size()), dtype);
}
inline at::Tensor new_empty_strided(const at::Tensor& like, c10::SymIntArrayRef sizes,
                                    c10::SymIntArrayRef strides,
                                    std::optional<at::ScalarType> dtype = std::nullopt) {
  return at::empty_strided_symint(sizes, strides,
                                  like.options().dtype(dtype.value_or(like.scalar_type())));
}
// x [..., K] -> new [..., n] (a linear's output).
inline at::Tensor with_last_dim(const at::Tensor& x, const c10::SymInt& n,
                                std::optional<at::ScalarType> dtype = std::nullopt) {
  std::vector<c10::SymInt> sizes(x.sym_sizes().begin(), x.sym_sizes().end());
  TORCH_CHECK(!sizes.empty(), "strix: with_last_dim of a 0-d tensor");
  sizes.back() = n;
  return new_empty(x, sizes, dtype);
}

}  // namespace meta

// ---- shared helpers ---------------------------------------------------------

// linear._pack_w8_rows: [N, K] int32 holding 0..255 -> uint8 [N, K]. When K
// is a multiple of 1 KiB the rows get a stride of K + 128 bytes (a view of a
// [N, K + 128] buffer): row strides that are a multiple of 1 KiB alias in the
// vector caches on gfx11, so such rows get one extra cache line. Used at load
// by the W8A16 and dense_w8 paths.
inline constexpr int64_t kWeightCliffBytes = 1024;
inline constexpr int64_t kStridePadBytes = 128;
at::Tensor pack_w8_rows(const at::Tensor& unpacked);

// hipBLASLt row slicing of the decoded-weight (fp8_dequant, mxfp4_dequant,
// w4a16_dequant) and bf16 (dense_w8 prefill) GEMMs: hipBLASLt drops from ~41
// to ~29 TFLOPS on the 27B MLP down (K = 17408) past ~1K rows, and 1K-row
// slices keep it up (python/strix_vllm/gemm.py, same rule). Longer-K only: at
// K = 5120/6144 slicing measured slower. The bias is added once, outside the
// slices (linear_fp8 / linear_mxfp4 / linear_wna16) or by the GEMM itself
// (vllm::rocm_unquantized_gemm).
inline constexpr int64_t kSliceMinK = 16384;
inline constexpr int64_t kSliceRows = 1024;
inline bool slice_gemm(int64_t m, int64_t k) { return k >= kSliceMinK && m > kSliceRows; }

// linear._w8a8_scales: the fp32 scales the W8A8 / W4A8 WMMA ops take ([N]
// per channel, [G, N] grouped), or nullopt when the layout does not fit
// (per channel: N scales; grouped: group_size in `groups`, w_s [N, K/group];
// K a multiple of 128). Cached per weight tensor (w_q's TensorImpl, weakly
// held: the scales of a freed weight are never returned) in a FIFO of 1024
// entries, as linear._W8A8_PREP is: that covers every quantized linear of a
// model (Qwen3.8-27B: 400), so none is rebuilt per forward. `k` defaults to
// w_q.size(1) (the W4 path passes the unpacked K).
inline constexpr int64_t kW8A8GroupSize = 128;
inline constexpr int64_t kW8A8PrepMaxEntries = 1024;
std::optional<at::Tensor> w8a8_scales(const at::Tensor& w_q, const at::Tensor& w_s,
                                      int64_t group_size, std::optional<int64_t> k,
                                      c10::ArrayRef<int64_t> groups);
// {hits, misses, entries} of that cache; clear=true empties it (and the
// counters) after reading.
std::vector<int64_t> w8a8_scales_cache(bool clear);

// mxfp4.use_dequant (also linear's W4A16 path): decode the 4-bit weight once
// and run hipBLASLt, or keep the fused tile. On gemma-4-31B MXFP4, decode +
// hipBLASLt reaches 37-44 TF against the fused tile's ~30 TF on the qkv / o /
// gate_up shapes at M 2048-8192; the 21504-K down projection keeps the fused
// tile from M 4096 (hipBLASLt drops to 26 TF there at M 8192).
inline constexpr int64_t kDequantMinM = 1024;
inline constexpr int64_t kDequantMaxK = 8192;
inline constexpr int64_t kDequantLongKMaxM = 4096;
inline bool mxfp4_use_dequant(int64_t m, int64_t k) {
  return m >= kDequantMinM && (k <= kDequantMaxK || m < kDequantLongKMaxM);
}

}  // namespace strix
