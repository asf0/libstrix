// SPDX-License-Identifier: GPL-3.0-only
// torch.classes.strix.NpuBuilder / NpuRuntime and the tensor-free NPU helpers
// of strix._C (npu_geometry, npu_pitch, npu_sizes, npu_shift_for,
// npu_shift_request, npu_rms_shift): python/strix_vllm/npu.py's runtime,
// ported line by line from its ctypes version (tests/legacy_npu/npu.py, the
// frozen original): the same library calls in the same order, the same
// allocations, the same error types and texts.
//
// Numerics (csrc/npu/c_api.cpp, "Chain programs"): weights int8 per output
// column with b_scale = absmax / 127 (quantized by the runtime), activations
// int8 per row with a_scale = max|x| / 127 (strix::npu_chain_pack_ptr, HIP),
// exact int32 sums S on the NPU stored as int16 C16 = sat((S + 2^(shift-1)) >>
// shift), and the bf16 result bf16(((C16 * 2^shift) * a_scale) * b_scale)
// computed by strix::npu_chain_apply_epilogue_ptr (HIP) straight into the
// tensors the model reads. Both ops are called through the dispatcher, so an
// override at the CUDA key (hot-A/B, a fused-epilogue candidate) reaches them.
//
// The shift. The NPU stores each S as C16 = sat((S + 2^(shift-1)) >> shift),
// one shift per shape (baked into the shape's programs, which every layer of
// the shape shares). The epilogue's error from the shift is at most
// 2^(shift-1) units of S, so the smallest shift that does not saturate is the
// most precise.
//   STRIX_NPU_SHIFT unset or "auto": the runtime's automatic shift, the
//     smallest at which no S can saturate for any activation codes in
//     [-127, 127]: |S| <= 127 * the largest column L1 of the shape's weight
//     codes (Builder::shift). A worst case: real rows are far from it.
//   STRIX_NPU_SHIFT=rms:<r>: the smallest shift at which no S saturates for a
//     row whose activation codes have an RMS of at most r (Cauchy-Schwarz:
//     |S| <= sqrt(2560) * r * the largest column L2 of the weight codes;
//     capped by the automatic bound). r comes from STRIX_NPU_DIAG's report.
//   STRIX_NPU_SHIFT=<n> or gdn_in=<n>,qsa_in=<m> fixes it.
//
// STRIX_NPU_DIAG=<n>: for the first n chains read through result_into
// (warm-up and wake chains are not counted), the C16 values the destinations
// read that sit at +32767 or -32768 and the largest activation code RMS of a
// row, bounded as ||x_row||_2 / (a_scale * sqrt(2560)) + 0.5. Kept on the
// device (no sync per chain); logged once through the logger bridge.
//
// A layer's chain runs only the 1200-column panels that hold its live columns,
// so a narrow layer costs its own width. Programs of one shift and row count
// share a hardware context; switching to another costs ~1.9 ms.
//
// The NpuRuntime holder never closes the runtime when it is destroyed (the
// runtime's own destructor joins the submit thread and calls HIP, after
// torch's teardown at exit): only close() closes, as the Python object did.
#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/custom_class.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "dispatch/common.h"
#include "dispatch/npu_common.h"
#include "dispatch/npu_runtime.h"
#include "dispatch/pymodule.h"

namespace strix::npu_api {

using at::Tensor;
namespace pyb = pybind11;

// ---- tensor-free helpers (npu.py's module functions) ------------------------

std::string name_of(int64_t shape) {
  const char* n = shape_name(shape);
  TORCH_CHECK_INDEX(n != nullptr, std::to_string(shape));  // SHAPE_NAMES[shape]: KeyError
  return n;
}

[[noreturn]] void value_error(const std::string& msg) { TORCH_CHECK_VALUE(false, msg); }

// _check: rc != 0 raises RuntimeError("strix-npu <what>: <last_error>").
void check(RuntimeApi& lib, int rc, const std::string& what) {
  if (rc != 0) throw std::runtime_error("strix-npu " + what + ": " + lib.last_error());
}

// shift_for: the smallest shift (0..31) at which no |S| <= max_abs saturates
// int16 (csrc/npu/runtime.cpp shift_for): max_abs + 2^(shift-1) < 2^(15+shift).
int64_t shift_for(double max_abs) {
  for (int64_t s = 0; s < 31; ++s)
    if (max_abs + static_cast<double>((int64_t{1} << s) >> 1) <
        static_cast<double>(int64_t{1} << (15 + s)))
      return s;
  return 31;
}

// rms_shift: the calibrated shift for rows of code RMS <= r.
int64_t rms_shift(double l1, double l2, double r, int64_t k) {
  const double a = 127.0 * l1;
  const double b = std::sqrt(static_cast<double>(k)) * r * l2;
  return shift_for(b < a ? b : a);  // min(a, b)
}

namespace {

// One shape's entry of shift_request: -1 automatic, a fixed shift, or rms:<r>.
struct ShiftWant {
  bool rms = false;
  int64_t v = -1;
  double r = 0.0;
};
using ShiftRequest = std::array<ShiftWant, 2>;  // SHAPES order (GDN_IN, QSA_IN)

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  size_t i = 0;
  while (true) {
    const size_t j = s.find(sep, i);
    out.push_back(s.substr(i, j == std::string::npos ? std::string::npos : j - i));
    if (j == std::string::npos) break;
    i = j + 1;
  }
  return out;
}

// shift_request: STRIX_NPU_SHIFT (or `env`) parsed; ValueError on a bad value.
ShiftRequest shift_request(const std::optional<std::string>& env_value) {
  const std::string raw =
      py_strip(env_value ? *env_value : env::raw("STRIX_NPU_SHIFT").value_or(""));
  if (raw.empty() || raw == "auto") return {ShiftWant{}, ShiftWant{}};
  if (raw.rfind("rms:", 0) == 0) {
    const double r = py_float(raw.substr(4));
    if (!(0 < r && r <= 127)) value_error("STRIX_NPU_SHIFT=" + raw + ": the RMS must be in (0, 127]");
    return {ShiftWant{true, -1, r}, ShiftWant{true, -1, r}};
  }
  const std::map<std::string, int64_t> names = {
      {"gdn_in", kGdnIn}, {"gdn", kGdnIn}, {"qsa_in", kQsaIn}, {"qsa", kQsaIn}};
  ShiftRequest out{};
  if (raw.find('=') == std::string::npos) {
    const int64_t v = py_int(raw);
    out = {ShiftWant{false, v, 0.0}, ShiftWant{false, v, 0.0}};
  } else {
    for (const std::string& part : split(raw, ',')) {
      const size_t eq = part.find('=');
      const std::string name = py_strip(part.substr(0, eq));
      const std::string val = eq == std::string::npos ? "" : part.substr(eq + 1);
      auto it = names.find(name);
      if (it == names.end()) value_error("STRIX_NPU_SHIFT=" + raw + ": unknown shape " + py_repr(name));
      out[static_cast<size_t>(it->second)].v = py_strip(val) == "auto" ? -1 : py_int(val);
    }
  }
  for (int64_t s = 0; s < 2; ++s) {
    const int64_t v = out[static_cast<size_t>(s)].v;
    if (!(-1 <= v && v <= 31))
      value_error("STRIX_NPU_SHIFT=" + raw + ": " + name_of(s) + " shift " + std::to_string(v) +
                  " outside 0..31");
  }
  return out;
}

}  // namespace

// _diag_chains: STRIX_NPU_DIAG, junk gives 0.
int64_t diag_chains() { return std::max<int64_t>(0, env::get_int("STRIX_NPU_DIAG", 0, env::Parse::kFallback)); }

namespace {

// code_norms: (max column L1, max column L2) of a layer's int8 weight codes,
// the codes of w / (absmax / 127) (csrc/npu/pack.h), 2048-row chunks on the
// weight's device.
std::tuple<double, double> code_norms(const Tensor& w) {
  at::NoGradGuard no_grad;
  double l1 = 0.0, l2 = 0.0;
  for (const Tensor& chunk : w.detach().split(2048)) {
    const Tensor f = chunk.to(at::kFloat);
    const Tensor s = f.abs().amax({1}, true) / 127.0;
    const Tensor c = at::where(s > 0, (f / at::where(s > 0, s, at::Scalar(1.0))).round().clamp(-127, 127),
                               at::Scalar(0.0));
    const double v1 = c.abs().sum({1}).max().item<double>();
    if (v1 > l1) l1 = v1;
    const double v2 = c.square().sum({1}).max().item<double>();
    if (v2 > l2) l2 = v2;
  }
  return {l1, std::sqrt(l2)};
}

// choose_shifts: the shift asked of the builder per shape (-1: automatic).
std::map<int64_t, int64_t> choose_shifts(const Norms& norms, const ShiftRequest& request,
                                         int64_t k = kK) {
  std::map<int64_t, int64_t> out;
  for (int64_t shape = 0; shape < 2; ++shape) {
    const ShiftWant& want = request[static_cast<size_t>(shape)];
    if (want.rms) {
      auto it = norms.find(shape);
      const auto [l1, l2] = it == norms.end() ? std::pair<double, double>{0.0, 0.0} : it->second;
      out[shape] = rms_shift(l1, l2, want.r, k);
    } else {
      out[shape] = want.v;
    }
  }
  return out;
}

std::string py_list(const std::vector<int64_t>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  return s + "]";
}

std::string py_tuple(at::IntArrayRef v) {
  std::string s = "(";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  return s + (v.size() == 1 ? ",)" : ")");
}

// sizes: the NPU row counts of a bank (`var`, else `default_`), sorted.
std::vector<int64_t> sizes(const std::string& default_, const std::string& var) {
  std::string raw = env::raw(var.c_str()).value_or("");
  if (raw.empty()) raw = default_;
  std::vector<int64_t> vals;
  for (const std::string& x : split(raw, ','))
    if (!py_strip(x).empty()) vals.push_back(py_int(x));
  std::sort(vals.begin(), vals.end());
  vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
  if (vals.empty() || vals.front() <= 0 || vals.back() > 65536)
    value_error(var + ": row counts must be in 1..65536, got " + py_list(vals));
  return vals;
}

}  // namespace

// geometry: a chain program's geometry for `shape` at `rows` without a runtime.
ProgramInfo geometry(int64_t shape, int64_t rows, int64_t shift) {
  std::shared_ptr<RuntimeApi> lib = runtime_api();
  ProgramInfo info{};
  info.struct_size = sizeof(info);
  check(*lib,
        lib->geometry(static_cast<int>(kKindChain), static_cast<int>(shape), static_cast<size_t>(rows),
                      static_cast<uint32_t>(shift), &info),
        "geometry");
  return info;
}

// pitch: elements per C row of a chain program of `shape` (16,800 GdnIn,
// 14,400 QsaIn), cached.
int64_t pitch_of(int64_t shape) {
  static std::mutex mu;
  static std::map<int64_t, int64_t> cache;
  {
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = cache.find(shape); it != cache.end()) return it->second;
  }
  const int64_t p = geometry(shape, kRowGranularity, 0).pitch;
  std::lock_guard<std::mutex> lock(mu);
  cache[shape] = p;
  return p;
}

namespace {

// ---- NpuBuilder ----------------------------------------------------------------

// NpuRuntime.open, split so Python can stream the layers in from a generator
// one fused weight at a time (the profile-run memory fix):
//   b = NpuBuilder(rows_max)          # STRIX_NPU_SHIFT, STRIX_NPU_DIAG, builder_new
//   b.add_layer(idx, shape, w) ...    # on an error in the loop: b.free()
//   rt = b.open(pci, banks, keepalive_ms)
struct NpuBuilder : torch::CustomClassHolder {
  explicit NpuBuilder(int64_t rows_max, int64_t k = kK)
      : lib(runtime_api()), rows_max_(rows_max), k_(k) {
    request_ = shift_request(std::nullopt);
    want_norms_ = diag_chains() > 0 || request_[0].rms || request_[1].rms;
    const std::string moe_raw = py_strip(env::raw("STRIX_NPU_MOE_SHIFT").value_or(""));
    want_moe_norms_ = moe_raw.rfind("rms:", 0) == 0;
    b_ = k == kK ? lib->builder_new(static_cast<size_t>(rows_max))
                 : lib->builder_new_k(static_cast<size_t>(rows_max), static_cast<size_t>(k));
    if (!b_) check(*lib, -1, "builder");
  }
  // Always release unconsumed native builder memory (pure host memory).
  ~NpuBuilder() override { free(); }

  // Layer `idx`'s fused weight for `shape`: [n_live, lk], any dtype and device,
  // where `lk` is k_ (or any native K in 512..3200 multiple of 128 on shared PDI).
  void add_layer(int64_t idx, int64_t shape, const Tensor& w_) {
    const int64_t lk = w_.dim() == 2 ? w_.size(1) : -1;
    if (w_.dim() != 2 ||
        (lk != k_ && !(lk >= 0 && strix::npu::valid_chain_k(static_cast<uint32_t>(lk)))))
      value_error("layer " + std::to_string(idx) + ": weight " + py_tuple(w_.sizes()) +
                  ", expected [n, " + std::to_string(k_) + "]");
    if (want_norms_) {
      const auto [l1, l2] = code_norms(w_);
      auto it = norms_.find(shape);
      const auto [o1, o2] = it == norms_.end() ? std::pair<double, double>{0.0, 0.0} : it->second;
      norms_[shape] = {l1 > o1 ? l1 : o1, l2 > o2 ? l2 : o2};
      auto itk = norms_k_.find({shape, lk});
      const auto [k1, k2] = itk == norms_k_.end() ? std::pair<double, double>{0.0, 0.0} : itk->second;
      norms_k_[{shape, lk}] = {l1 > k1 ? l1 : k1, l2 > k2 ? l2 : k2};
    }
    const Tensor w = w_.detach().to(at::kCPU, at::kBFloat16).contiguous();
    const int rc =
        lk == k_
            ? lib->builder_add_layer(b_, static_cast<size_t>(idx), static_cast<int>(shape),
                                     static_cast<const uint16_t*>(w.data_ptr()),
                                     static_cast<size_t>(w.size(0)))
            : lib->builder_add_layer_k(b_, static_cast<size_t>(idx), static_cast<int>(shape),
                                       static_cast<const uint16_t*>(w.data_ptr()),
                                       static_cast<size_t>(w.size(0)), static_cast<size_t>(lk));
    check(*lib, rc, "layer " + std::to_string(idx));
    layer_k_[{idx, shape}] = lk;
    for (auto& [l, s, n] : live_)
      if (l == idx && s == shape) {
        n = w.size(0);
        return;
      }
    live_.emplace_back(idx, shape, w.size(0));
  }

  // Layer `idx`'s pre-quantized int8 (or excess-128 uint8) weight codes [n_live, lk]
  // and per-channel fp32 scales [n_live].
  void add_layer_i8(int64_t idx, int64_t shape, const Tensor& codes_, const Tensor& scales_) {
    const int64_t lk = codes_.dim() == 2 ? codes_.size(1) : -1;
    if (codes_.dim() != 2 ||
        (lk != k_ && !(lk >= 0 && strix::npu::valid_chain_k(static_cast<uint32_t>(lk)))))
      value_error("layer " + std::to_string(idx) + ": weight " + py_tuple(codes_.sizes()) +
                  ", expected [n, " + std::to_string(k_) + "]");
    if (codes_.scalar_type() != at::kChar && codes_.scalar_type() != at::kByte)
      value_error("layer " + std::to_string(idx) + ": expected int8 or uint8 codes");
    const Tensor s_flat = scales_.detach().reshape(-1);
    if (s_flat.numel() != codes_.size(0))
      value_error("layer " + std::to_string(idx) + ": scales length differs from weight rows");
    Tensor codes = codes_.detach();
    if (codes.scalar_type() == at::kByte)
      codes = codes.contiguous().bitwise_xor(0x80).view(at::kChar);
    if (want_norms_) {
      at::NoGradGuard no_grad;
      double l1 = 0.0, l2 = 0.0;
      for (const Tensor& chunk : codes.split(2048)) {
        const Tensor c = chunk.to(at::kFloat);
        const double v1 = c.abs().sum({1}).max().item<double>();
        if (v1 > l1) l1 = v1;
        const double v2 = c.square().sum({1}).max().item<double>();
        if (v2 > l2) l2 = v2;
      }
      auto it = norms_.find(shape);
      const auto [o1, o2] = it == norms_.end() ? std::pair<double, double>{0.0, 0.0} : it->second;
      const double rl2 = std::sqrt(l2);
      norms_[shape] = {l1 > o1 ? l1 : o1, rl2 > o2 ? rl2 : o2};
      auto itk = norms_k_.find({shape, lk});
      const auto [k1, k2] = itk == norms_k_.end() ? std::pair<double, double>{0.0, 0.0} : itk->second;
      norms_k_[{shape, lk}] = {l1 > k1 ? l1 : k1, rl2 > k2 ? rl2 : k2};
    }
    const Tensor c_cpu = codes.to(at::kCPU, at::kChar).contiguous();
    const Tensor s_cpu = s_flat.to(at::kCPU, at::kFloat).contiguous();
    const int rc =
        lk == k_
            ? lib->builder_add_layer_i8(b_, static_cast<size_t>(idx), static_cast<int>(shape),
                                        c_cpu.data_ptr<int8_t>(), s_cpu.data_ptr<float>(),
                                        static_cast<size_t>(c_cpu.size(0)))
            : lib->builder_add_layer_i8_k(b_, static_cast<size_t>(idx), static_cast<int>(shape),
                                          c_cpu.data_ptr<int8_t>(), s_cpu.data_ptr<float>(),
                                          static_cast<size_t>(c_cpu.size(0)),
                                          static_cast<size_t>(lk));
    check(*lib, rc, "layer " + std::to_string(idx));
    layer_k_[{idx, shape}] = lk;
    for (auto& [l, s, n] : live_)
      if (l == idx && s == shape) {
        n = c_cpu.size(0);
        return;
      }
    live_.emplace_back(idx, shape, c_cpu.size(0));
  }

  void add_moe_expert(int64_t group_id, int64_t expert, const Tensor& w_) {
    if (w_.dim() != 2 || w_.size(1) != k_)
      value_error("moe group " + std::to_string(group_id) + " expert " + std::to_string(expert) +
                  ": weight " + py_tuple(w_.sizes()) + ", expected [n, " + std::to_string(k_) + "]");
    if (want_moe_norms_) {
      const auto [l1, l2] = code_norms(w_);
      moe_l1_ = std::max(moe_l1_, l1);
      moe_l2_ = std::max(moe_l2_, l2);
    }
    const Tensor w = w_.detach().to(at::kCPU, at::kBFloat16).contiguous();
    check(*lib,
          lib->builder_add_moe_expert(b_, static_cast<size_t>(group_id),
                                      static_cast<size_t>(expert),
                                      static_cast<const uint16_t*>(w.data_ptr()),
                                      static_cast<size_t>(w.size(0))),
          "moe group " + std::to_string(group_id));
    if (std::find(moe_groups_.begin(), moe_groups_.end(), group_id) == moe_groups_.end())
      moe_groups_.push_back(group_id);
  }

  void add_moe_expert_i8(int64_t group_id, int64_t expert, const Tensor& codes_,
                         const Tensor& scales_) {
    if (codes_.dim() != 2 || codes_.size(1) != k_)
      value_error("moe group " + std::to_string(group_id) + " expert " + std::to_string(expert) +
                  ": weight " + py_tuple(codes_.sizes()) + ", expected [n, " + std::to_string(k_) +
                  "]");
    if (codes_.scalar_type() != at::kChar && codes_.scalar_type() != at::kByte)
      value_error("moe group " + std::to_string(group_id) + ": expected int8 or uint8 codes");
    const Tensor s_flat = scales_.detach().reshape(-1);
    if (s_flat.numel() != codes_.size(0))
      value_error("moe group " + std::to_string(group_id) + ": scales length differs from weight rows");
    Tensor codes = codes_.detach();
    if (codes.scalar_type() == at::kByte)
      codes = codes.contiguous().bitwise_xor(0x80).view(at::kChar);
    if (want_moe_norms_) {
      at::NoGradGuard no_grad;
      for (const Tensor& chunk : codes.split(2048)) {
        const Tensor c = chunk.to(at::kFloat);
        moe_l1_ = std::max(moe_l1_, c.abs().sum({1}).max().item<double>());
        moe_l2_ = std::max(moe_l2_, std::sqrt(c.square().sum({1}).max().item<double>()));
      }
    }
    const Tensor c_cpu = codes.to(at::kCPU, at::kChar).contiguous();
    const Tensor s_cpu = s_flat.to(at::kCPU, at::kFloat).contiguous();
    check(*lib,
          lib->builder_add_moe_expert_i8(b_, static_cast<size_t>(group_id),
                                         static_cast<size_t>(expert), c_cpu.data_ptr<int8_t>(),
                                         s_cpu.data_ptr<float>(), static_cast<size_t>(c_cpu.size(0))),
          "moe group " + std::to_string(group_id));
    if (std::find(moe_groups_.begin(), moe_groups_.end(), group_id) == moe_groups_.end())
      moe_groups_.push_back(group_id);
  }

  void set_moe_shift(int64_t shift) {
    moe_shift_override_ = shift;
  }

  void set_moe_arenas(int64_t a_bytes, int64_t c_bytes) {
    check(*lib, lib->builder_set_moe_arenas(b_, static_cast<size_t>(std::max<int64_t>(0, a_bytes)),
                                            static_cast<size_t>(std::max<int64_t>(0, c_bytes))),
          "moe arenas");
  }

  // Frees a builder that will not be opened.
  void free() {
    if (b_) {
      void* b = b_;
      b_ = nullptr;
      lib->builder_free(b);
    }
  }

  // Sets the shifts, opens the runtime (the builder is consumed) and returns it.
  // keepalive_ms > 0 keeps the NPU out of runtime suspend while it is open.
  c10::intrusive_ptr<NpuRuntime> open(const std::string& pci, int64_t banks, int64_t keepalive_ms) {
    TORCH_CHECK(b_ != nullptr, "strix-npu: the builder was freed or opened already");
    RuntimeApi& L = *lib;
    int64_t watchdog = 1000;
    try {
      shifts_ = choose_shifts(norms_, request_, k_);
      std::vector<int64_t> used;
      for (const auto& [l, s, n] : live_)
        if (std::find(used.begin(), used.end(), s) == used.end()) used.push_back(s);
      std::sort(used.begin(), used.end());
      for (int64_t shape : used)
        check(L, L.builder_set_shift(b_, static_cast<int>(shape), static_cast<int>(shifts_.at(shape))),
              name_of(shape) + " shift");
      if (!moe_groups_.empty()) {
        int64_t msh = moe_shift_override_;
        if (msh == -2) {
          const std::string raw = py_strip(env::raw("STRIX_NPU_MOE_SHIFT").value_or(""));
          if (raw.empty() || raw == "auto") {
            msh = -1;
          } else if (raw.rfind("rms:", 0) == 0) {
            const double r = py_float(raw.substr(4));
            if (!(0 < r && r <= 127))
              value_error("STRIX_NPU_MOE_SHIFT=" + raw + ": the RMS must be in (0, 127]");
            msh = rms_shift(moe_l1_, moe_l2_, r, k_);
          } else {
            msh = py_int(raw);
          }
        }
        check(L, L.builder_set_moe_shift(b_, static_cast<int>(msh)), "moe shift");
      }
      // A chain's NPU time is bounded by the watchdog; an NPU waking from idle
      // has taken 177 ms.
      watchdog = py_int(env::raw("STRIX_NPU_WATCHDOG_MS").value_or("1000"));
    } catch (...) {
      free();
      throw;
    }
    void* b = b_;
    b_ = nullptr;
    void* h = L.open(b, pci.c_str(), static_cast<size_t>(banks), static_cast<uint64_t>(watchdog));
    if (!h) check(L, -1, "open");
    try {
      auto rt = c10::make_intrusive<NpuRuntime>(lib, h, rows_max_, banks, live_, norms_, moe_groups_,
                                                layer_k_, norms_k_);
      if (keepalive_ms) rt->set_keepalive(keepalive_ms);
      return rt;
    } catch (...) {
      L.close(h);
      throw;
    }
  }

  std::shared_ptr<RuntimeApi> lib;

 private:
  int64_t rows_max_;
  int64_t k_ = kK;
  ShiftRequest request_{};
  bool want_norms_ = false;
  void* b_ = nullptr;
  Live live_;
  std::map<std::pair<int64_t, int64_t>, int64_t> layer_k_;
  Norms norms_;
  NormsK norms_k_;
  std::map<int64_t, int64_t> shifts_;
  std::vector<int64_t> moe_groups_;
  bool want_moe_norms_ = false;
  double moe_l1_ = 0.0, moe_l2_ = 0.0;
  int64_t moe_shift_override_ = -2;  // -2: read STRIX_NPU_MOE_SHIFT (default auto=-1)
};

// ---- pybind -----------------------------------------------------------------

pyb::dict info_dict(const ProgramInfo& i) {
  pyb::dict d;
  const std::vector<int64_t> v = info_values(i);
  for (size_t k = 0; k < kInfoFields; ++k) d[kInfoFieldNames[k]] = v[k];
  return d;
}

void add_npu_runtime(pyb::module_& m) {
  m.attr("NPU_INFO_FIELDS") = pyb::cast(std::vector<std::string>(kInfoFieldNames.begin(), kInfoFieldNames.end()));
  m.def("npu_geometry", [](int64_t shape, int64_t rows, int64_t shift) {
    return py_errors([&] { return info_dict(geometry(shape, rows, shift)); });
  }, pyb::arg("shape"), pyb::arg("rows") = kRowGranularity, pyb::arg("shift") = 0);
  m.def("npu_pitch", [](int64_t shape) { return py_errors([&] { return pitch_of(shape); }); });
  m.def("npu_sizes", [](const std::string& default_, const std::string& var) {
    return py_errors([&] {
      const std::vector<int64_t> v = sizes(default_, var);
      pyb::tuple t(v.size());
      for (size_t i = 0; i < v.size(); ++i) t[i] = v[i];
      return t;
    });
  }, pyb::arg("default"), pyb::arg("var") = "STRIX_NPU_SIZES");
  m.def("npu_shift_for", &shift_for, pyb::arg("max_abs"));
  m.def("npu_shift_request", [](std::optional<std::string> env_value) {
    return py_errors([&] {
      const ShiftRequest r = shift_request(env_value);
      pyb::dict d;
      for (int64_t s = 0; s < 2; ++s) {
        const ShiftWant& w = r[static_cast<size_t>(s)];
        if (w.rms)
          d[pyb::int_(s)] = pyb::make_tuple("rms", w.r);
        else
          d[pyb::int_(s)] = w.v;
      }
      return d;
    });
  }, pyb::arg("env") = pyb::none());
  m.def("npu_rms_shift", [](double l1, double l2, double r) { return rms_shift(l1, l2, r); },
        pyb::arg("l1"), pyb::arg("l2"), pyb::arg("r"));
}

}  // namespace

STRIX_PY_REGISTER(add_npu_runtime);

}  // namespace strix::npu_api

TORCH_LIBRARY_FRAGMENT(strix, m) {
  using strix::npu_api::NpuBuilder;
  using strix::npu_api::NpuRuntime;
  m.class_<NpuRuntime>("NpuRuntime")
      .def("kick", &NpuRuntime::kick)
      .def("wait", &NpuRuntime::wait)
      .def("c16", &NpuRuntime::c16)
      .def("result_into", &NpuRuntime::result_into)
      .def("retire", &NpuRuntime::retire)
      .def("busy_ms", &NpuRuntime::busy_ms)
      .def("take_stats", &NpuRuntime::take_stats)
      .def("set_keepalive", &NpuRuntime::set_keepalive)
      .def("counters", &NpuRuntime::counters)
      .def("check", &NpuRuntime::check_error)
      .def("clear_error", &NpuRuntime::clear_error)
      .def("close", &NpuRuntime::close)
      .def("info", &NpuRuntime::info_list)
      .def("pitch", &NpuRuntime::pitch)
      .def("rows_max", &NpuRuntime::rows_max)
      .def("banks", &NpuRuntime::banks)
      .def("pinned_bytes", &NpuRuntime::pinned_bytes)
      .def("layers", &NpuRuntime::layers)
      .def("shapes", &NpuRuntime::shapes)
      .def("live", &NpuRuntime::live)
      .def("shift", &NpuRuntime::shift)
      .def("layer_shift", &NpuRuntime::layer_shift)
      .def("diag_active", &NpuRuntime::diag_active)
      .def("panels", &NpuRuntime::panels)
      .def("a_arena", &NpuRuntime::a_arena)
      .def("c_arena", &NpuRuntime::c_arena)
      .def("a_scale", &NpuRuntime::a_scale)
      .def("b_scale", &NpuRuntime::b_scale)
      .def("kick_grouped", &NpuRuntime::kick_grouped)
      .def("moe_result_act", &NpuRuntime::moe_result_act)
      .def("moe_b_scale", &NpuRuntime::moe_b_scale)
      .def("moe_shift", &NpuRuntime::moe_shift)
      .def("moe_pitch", &NpuRuntime::moe_pitch)
      .def("moe_panels", &NpuRuntime::moe_panels)
      .def("moe_experts", &NpuRuntime::moe_experts)
      .def("moe_groups", &NpuRuntime::moe_groups);
  m.class_<NpuBuilder>("NpuBuilder")
      .def(torch::init<int64_t>())
      .def_static("with_k",
                  [](int64_t rows_max, int64_t k) {
                    return c10::make_intrusive<NpuBuilder>(rows_max, k);
                  })
      .def("add_layer", &NpuBuilder::add_layer)
      .def("add_layer_i8", &NpuBuilder::add_layer_i8)
      .def("add_moe_expert", &NpuBuilder::add_moe_expert)
      .def("add_moe_expert_i8", &NpuBuilder::add_moe_expert_i8)
      .def("set_moe_shift", &NpuBuilder::set_moe_shift)
      .def("set_moe_arenas", &NpuBuilder::set_moe_arenas)
      .def("free", &NpuBuilder::free)
      .def("open", &NpuBuilder::open)
      .def_static("code_norms", [](const at::Tensor& w) { return strix::npu_api::code_norms(w); });
  strix::npu_api::register_npu_raon(m);
  strix::npu_api::register_npu_group(m);
}
