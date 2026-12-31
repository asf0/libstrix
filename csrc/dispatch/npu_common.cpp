// SPDX-License-Identifier: GPL-3.0-only
// csrc/dispatch/npu_common.h: the stream helper, the logger bridge, the
// RuntimeApi adapter over csrc/npu's runtime, strix_testing's fake backend and
// their pybind hooks (strix._C.npu_set_logger, strix._C._testing.npu_fake_*).
#include "dispatch/npu_common.h"

#include <Python.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

#include "dispatch/common.h"
#include "dispatch/pymodule.h"
#include "npu/hip.h"
#include "npu/pack.h"
#include "npu/provider.h"
#include "npu/runtime.h"
#include "npu/xdna.h"

namespace pyb = pybind11;

namespace strix::npu_api {

const char* shape_name(int64_t shape) {
  if (shape == kGdnIn) return "gdn_in";
  if (shape == kQsaIn) return "qsa_in";
  return nullptr;
}

const std::array<const char*, kInfoFields> kInfoFieldNames = {
    "struct_size", "kind",    "rows",    "row_granularity", "k",       "panel_n",
    "panels",      "pitch",   "c_type",  "shift",           "a_scaled", "lean",
    "a_bytes",     "b_bytes", "c_bytes", "c_span",          "c_panel_stride"};

std::vector<int64_t> info_values(const ProgramInfo& i) {
  return {i.struct_size, i.kind,    i.rows,    i.row_granularity,
          i.k,           i.panel_n, i.panels,  i.pitch,
          i.c_type,      i.shift,   i.a_scaled, i.lean,
          static_cast<int64_t>(i.a_bytes), static_cast<int64_t>(i.b_bytes),
          static_cast<int64_t>(i.c_bytes), static_cast<int64_t>(i.c_span),
          static_cast<int64_t>(i.c_panel_stride)};
}

// ---- Python semantics ---------------------------------------------------------

std::string py_repr(std::string_view s) {
  const bool dq = s.find('\'') != std::string_view::npos && s.find('"') == std::string_view::npos;
  const char q = dq ? '"' : '\'';
  std::string out(1, q);
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    if (ch == q || ch == '\\') {
      out += '\\';
      out += ch;
    } else if (ch == '\t') {
      out += "\\t";
    } else if (ch == '\n') {
      out += "\\n";
    } else if (ch == '\r') {
      out += "\\r";
    } else if (c < 0x20 || c == 0x7f) {
      static const char* hex = "0123456789abcdef";
      out += "\\x";
      out += hex[c >> 4];
      out += hex[c & 15];
    } else {
      out += ch;
    }
  }
  out += q;
  return out;
}

std::string py_strip(std::string_view s) {
  auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1c && c <= 0x1f); };
  while (!s.empty() && space(s.front())) s.remove_prefix(1);
  while (!s.empty() && space(s.back())) s.remove_suffix(1);
  return std::string(s);
}

int64_t py_int(std::string_view s) {
  if (const auto v = env::parse_int(s)) return *v;
  TORCH_CHECK_VALUE(false, "invalid literal for int() with base 10: ", py_repr(s));
}

double py_float(std::string_view s) {
  if (const auto v = env::parse_float(s)) return *v;
  TORCH_CHECK_VALUE(false, "could not convert string to float: ", py_repr(s));
}

size_t py_index(int64_t i, size_t size) {
  const auto n = static_cast<int64_t>(size);
  const int64_t j = i < 0 ? i + n : i;
  TORCH_CHECK_INDEX(0 <= j && j < n, "list index out of range");
  return static_cast<size_t>(j);
}

// ---- stream -----------------------------------------------------------------

void* current_stream(const at::Device& device) {
  if (!device.is_cuda()) return nullptr;
  const auto* g = c10::impl::getDeviceGuardImpl(c10::DeviceType::CUDA);
  return g->getStream(g->getDevice()).native_handle();
}

at::Device resolve_device(const at::Device& d, int64_t current) {
  if (!d.is_cuda() || d.has_index()) return d;
  return at::Device(d.type(), static_cast<c10::DeviceIndex>(current));
}

at::Device concrete_device(const at::Device& d) {
  if (!d.is_cuda() || d.has_index()) return d;
  return resolve_device(d, c10::impl::getDeviceGuardImpl(c10::DeviceType::CUDA)->getDevice().index());
}

void synchronize_device(const at::Device& d) {
  if (!d.is_cuda()) return;
  c10::impl::getDeviceGuardImpl(c10::DeviceType::CUDA)->synchronizeDevice(concrete_device(d).index());
}

c10::Stream current_stream_of(const at::Device& d) {
  return c10::impl::getDeviceGuardImpl(c10::DeviceType::CUDA)->getStream(concrete_device(d));
}

// ---- logger bridge ----------------------------------------------------------
namespace {

// A leaked reference: a pyb::object in a static would be destroyed after the
// interpreter finalizes. Set and read with the GIL held.
PyObject* g_logger = nullptr;

void set_logger(pyb::object fn) {
  PyObject* old = g_logger;
  g_logger = fn.is_none() ? nullptr : fn.release().ptr();
  Py_XDECREF(old);
}

}  // namespace

void log(const char* logger, int level, const std::string& msg) {
  if (Py_IsInitialized()) {
    pyb::gil_scoped_acquire gil;
    if (g_logger) {
      pyb::handle fn{g_logger};
      fn(pyb::str(logger), level, pyb::str(msg));
      return;
    }
  }
  std::fprintf(stderr, "%s\n", msg.c_str());
}

// ---- the adapter over strix::npu::Runtime (c_api.cpp's bodies) --------------
namespace {

using strix::npu::Builder;
using strix::npu::Runtime;

class RealApi final : public RuntimeApi {
 public:
  at::Device device() const override { return at::Device(at::kCUDA); }
  std::string last_error() override { return error(); }

  void* builder_new(size_t rows_max) override {
    Builder* b = nullptr;
    guarded([&] { b = new Builder(rows_max); });
    return b;
  }
  void* builder_new_k(size_t rows_max, size_t k) override {
    Builder* b = nullptr;
    guarded([&] { b = new Builder(rows_max, k); });
    return b;
  }
  int builder_add_layer(void* b, size_t layer, int shape, const uint16_t* weight,
                        size_t n_live) override {
    return guarded([&] {
      if (!b) npu::fail("null builder");
      if (!weight) npu::fail("null weight");
      static_cast<Builder*>(b)->add_layer(layer, shape_of(shape), weight, n_live);
    });
  }
  int builder_add_layer_k(void* b, size_t layer, int shape, const uint16_t* weight,
                          size_t n_live, size_t k) override {
    return guarded([&] {
      if (!b) npu::fail("null builder");
      if (!weight) npu::fail("null weight");
      static_cast<Builder*>(b)->add_layer_k(layer, shape_of(shape), weight, n_live, k);
    });
  }
  int builder_add_layer_i8(void* b, size_t layer, int shape, const int8_t* codes,
                           const float* scales, size_t n_live) override {
    return guarded([&] {
      if (!b) npu::fail("null builder");
      if (!codes || !scales) npu::fail("null weight codes or scales");
      static_cast<Builder*>(b)->add_layer_i8(layer, shape_of(shape), codes, scales, n_live);
    });
  }
  int builder_add_layer_i8_k(void* b, size_t layer, int shape, const int8_t* codes,
                             const float* scales, size_t n_live, size_t k) override {
    return guarded([&] {
      if (!b) npu::fail("null builder");
      if (!codes || !scales) npu::fail("null weight codes or scales");
      static_cast<Builder*>(b)->add_layer_i8_k(layer, shape_of(shape), codes, scales, n_live, k);
    });
  }
  int builder_set_shift(void* b, int shape, int shift) override {
    return guarded([&] {
      if (!b) npu::fail("null builder");
      static_cast<Builder*>(b)->set_shift(shape_of(shape), shift);
    });
  }
  int builder_add_moe_expert(void* b, size_t group_id, size_t expert, const uint16_t* weight,
                             size_t n_live) override {
    return guarded([&] {
      if (!b) npu::fail("null builder");
      if (!weight) npu::fail("null weight");
      static_cast<Builder*>(b)->add_moe_expert(group_id, expert, weight, n_live);
    });
  }
  int builder_add_moe_expert_i8(void* b, size_t group_id, size_t expert, const int8_t* codes,
                                const float* scales, size_t n_live) override {
    return guarded([&] {
      if (!b) npu::fail("null builder");
      if (!codes || !scales) npu::fail("null weight codes or scales");
      static_cast<Builder*>(b)->add_moe_expert_i8(group_id, expert, codes, scales, n_live);
    });
  }
  int builder_set_moe_shift(void* b, int shift) override {
    return guarded([&] {
      if (!b) npu::fail("null builder");
      static_cast<Builder*>(b)->set_moe_shift(shift);
    });
  }
  int builder_set_moe_arenas(void* b, size_t a_bytes, size_t c_bytes) override {
    return guarded([&] {
      if (!b) npu::fail("null builder");
      static_cast<Builder*>(b)->set_moe_arenas(a_bytes, c_bytes);
    });
  }
  void builder_free(void* b) override { delete static_cast<Builder*>(b); }
  void* open(void* b, const char* pci, size_t banks, uint64_t watchdog_ms) override {
    std::unique_ptr<Builder> builder(static_cast<Builder*>(b));
    Runtime* rt = nullptr;
    guarded([&] {
      if (!builder || !pci) npu::fail("null builder or pci");
      if (watchdog_ms > 3000)
        npu::fail("watchdog_ms " + std::to_string(watchdog_ms) + ": at most 3000");
      npu::Options options = npu::Options::from_env();
      if (watchdog_ms != 0) options.watchdog = std::chrono::milliseconds(watchdog_ms);
      std::shared_ptr<npu::ProgramProvider> provider = npu::default_provider();
      std::shared_ptr<npu::Gpu> gpu = npu::open_hip_for_pci(pci);
      rt = Runtime::open(std::move(*builder), std::move(gpu), npu::real_sys(), std::move(provider),
                         banks, options)
               .release();
    });
    return rt;
  }
  int arena(void* rt, int kind, size_t bank, int shape, uint64_t* device, void** host,
            size_t* len) override {
    return guarded([&] {
      Runtime& r = runtime_of(rt);
      npu::ArenaView v;
      if (kind == 0) {
        v = r.a_arena(bank);
      } else if (kind == 1) {
        v = r.c_arena(bank, shape_of(shape));
      } else {
        npu::fail("arena kind " + std::to_string(kind));
      }
      *device = v.device;
      *host = v.host;
      *len = v.len;
    });
  }
  size_t chain_rows(void* rt, int shape, size_t rows) override {
    size_t out = 0;
    guarded([&] { out = runtime_of(rt).chain_rows(shape_of(shape), rows); });
    return out;
  }
  int geometry(int kind, int shape, size_t rows, uint32_t shift, ProgramInfo* out) override {
    return guarded([&] {
      kind_of(kind);
      if (rows == 0 || rows > 65536 || rows % npu::kChainRows)
        npu::fail("rows " + std::to_string(rows) + " is not a positive multiple of 16");
      if (shift > 31) npu::fail("shift " + std::to_string(shift) + " is not in 0..31");
      npu::Program p = npu::program_geometry(shape_of(shape), static_cast<uint32_t>(rows), shift);
      p.streams_lean = true;
      fill_info(p, out);
    });
  }
  int program_info(void* rt, int shape, size_t rows, ProgramInfo* out) override {
    return guarded([&] { fill_info(runtime_of(rt).program_info(shape_of(shape), rows), out); });
  }
  int layer_scales(void* rt, size_t layer, int shape, float* out, size_t n) override {
    return guarded([&] {
      if (!out) npu::fail("null output");
      const std::vector<float>& s = runtime_of(rt).layer_scales(layer, shape_of(shape));
      for (size_t i = 0; i < n && i < s.size(); ++i) out[i] = s[i];
    });
  }
  size_t layer_panels(void* rt, size_t layer, int shape) override {
    size_t out = 0;
    guarded([&] { out = runtime_of(rt).layer_panels(layer, shape_of(shape)); });
    return out;
  }
  int layer_shift(void* rt, size_t layer, int shape) override {
    int out = -1;
    guarded([&] { out = static_cast<int>(runtime_of(rt).layer_shift(layer, shape_of(shape))); });
    return out;
  }
  int prepare_bank(void* rt, size_t bank, void* stream) override {
    return guarded([&] { runtime_of(rt).prepare_bank(bank, stream); });
  }
  int kick(void* rt, size_t layer, int shape, size_t bank, size_t rows, void* stream,
           uint32_t* seq) override {
    return guarded([&] { *seq = runtime_of(rt).kick(layer, shape_of(shape), bank, rows, stream); });
  }
  int kick_grouped(void* rt, size_t group_id, size_t bank, const GroupedItemSpec* items,
                   size_t count, void* stream, uint32_t* seq) override {
    return guarded([&] {
      if (!items && count) npu::fail("null grouped items");
      std::vector<npu::GroupedItem> v;
      v.reserve(count);
      for (size_t i = 0; i < count; ++i)
        v.push_back({items[i].expert, items[i].rows, items[i].a_off, items[i].c_off});
      *seq = runtime_of(rt).kick_grouped(group_id, bank, std::move(v), stream);
    });
  }
  int moe_scales(void* rt, size_t group_id, float* out, size_t n) override {
    return guarded([&] {
      if (!out) npu::fail("null output");
      const std::vector<float>& s = runtime_of(rt).moe_scales(group_id);
      for (size_t i = 0; i < n && i < s.size(); ++i) out[i] = s[i];
    });
  }
  size_t moe_experts(void* rt, size_t group_id) override {
    size_t out = 0;
    guarded([&] { out = runtime_of(rt).moe_experts(group_id); });
    return out;
  }
  size_t moe_panels(void* rt, size_t group_id) override {
    size_t out = 0;
    guarded([&] { out = runtime_of(rt).moe_panels(group_id); });
    return out;
  }
  size_t moe_pitch(void* rt, size_t group_id) override {
    size_t out = 0;
    guarded([&] { out = runtime_of(rt).moe_pitch(group_id); });
    return out;
  }
  uint32_t moe_shift(void* rt) override {
    uint32_t out = 0;
    guarded([&] { out = runtime_of(rt).moe_shift(); });
    return out;
  }
  size_t moe_pinned_bytes(void* rt) override {
    size_t out = 0;
    guarded([&] { out = runtime_of(rt).moe_pinned_bytes(); });
    return out;
  }
  int wait_gpu(void* rt, size_t bank, uint32_t seq, void* stream) override {
    return guarded([&] { runtime_of(rt).wait_gpu(bank, seq, stream); });
  }
  int retire(void* rt, size_t bank, uint32_t seq, void* stream) override {
    return guarded([&] { runtime_of(rt).retire(bank, seq, stream); });
  }
  int wait_host(void* rt, size_t bank, uint32_t seq, uint64_t* busy_ns) override {
    return guarded([&] {
      const uint64_t busy = runtime_of(rt).wait_host(bank, seq);
      if (busy_ns) *busy_ns = busy;
    });
  }
  int check_error(void* rt) override {
    return guarded([&] { runtime_of(rt).check_error(); });
  }
  int clear_error(void* rt) override {
    return guarded([&] { runtime_of(rt).clear_error(); });
  }
  int close(void* rt) override {
    if (!rt) return 0;
    std::unique_ptr<Runtime> r(static_cast<Runtime*>(rt));
    return guarded([&] { r->close(); });
  }
  int take_stats(void* rt, uint64_t* out) override {
    return guarded([&] {
      const auto stats = runtime_of(rt).take_stats();
      for (size_t i = 0; i < stats.size(); ++i) {
        out[3 * i] = stats[i].chains;
        out[3 * i + 1] = stats[i].npu_busy_ns;
        out[3 * i + 2] = stats[i].kick_to_done_ns;
      }
    });
  }
  int set_keepalive(void* rt, uint64_t ms) override {
    return guarded([&] {
      if (ms > 3'600'000) npu::fail("keep-alive " + std::to_string(ms) + " ms: at most 3600000");
      runtime_of(rt).set_keepalive(std::chrono::milliseconds(ms));
    });
  }
  int counters(void* rt, uint64_t* out, size_t n) override {
    return guarded([&] {
      if (!out && n) npu::fail("null output");
      const npu::Counters c = runtime_of(rt).counters();
      const uint64_t v[3] = {c.keepalives, c.context_switches, c.full_chains};
      for (size_t i = 0; i < n && i < 3; ++i) out[i] = v[i];
    });
  }

 private:
  // The calling thread's last failure, as strix_npu_last_error.
  static std::string& error() {
    thread_local std::string e;
    return e;
  }
  static int set_error(const std::string& message) {
    std::string& e = error();
    e = message;
    for (char& c : e)
      if (c == '\0') c = ' ';
    return -1;
  }
  template <typename F>
  static int guarded(F&& body) {
    try {
      body();
      return 0;
    } catch (const std::exception& e) {
      return set_error(e.what());
    } catch (...) {
      return set_error("unknown error");
    }
  }
  static npu::Shape shape_of(int id) {
    if (id == 0) return npu::Shape::GdnIn;
    if (id == 1) return npu::Shape::QsaIn;
    npu::fail("shape id " + std::to_string(id) + ": expected 0 (GdnIn) or 1 (QsaIn)");
  }
  static Runtime& runtime_of(const void* rt) {
    if (!rt) npu::fail("null runtime");
    return *static_cast<Runtime*>(const_cast<void*>(rt));
  }
  static npu::ProgramKind kind_of(int id) {
    if (id == 1) return npu::ProgramKind::Chain;
    npu::fail("program kind " + std::to_string(id) + ": only kind 1 (chain) exists");
  }
  static void fill_info(const npu::Program& p, ProgramInfo* out) {
    if (!out) npu::fail("null program info");
    if (out->struct_size < sizeof(ProgramInfo))
      npu::fail("program info struct_size " + std::to_string(out->struct_size) + " < 88");
    ProgramInfo i{};
    i.struct_size = sizeof(i);
    i.kind = static_cast<uint32_t>(p.kind);
    i.rows = p.rows;
    i.row_granularity = p.row_granularity;
    i.k = p.k;
    i.panel_n = p.panel_n;
    i.panels = p.panels;
    i.pitch = p.pitch;
    i.c_type = static_cast<uint32_t>(p.c_type);
    i.shift = p.shift;
    i.a_scaled = 0;
    i.lean = p.streams_lean;
    i.a_bytes = p.a_bytes;
    i.b_bytes = p.b_bytes;
    i.c_bytes = p.c_bytes;
    i.c_span = p.c_span;
    i.c_panel_stride = uint64_t{p.panel_n} * 2;
    *out = i;
  }
};

// ---- strix_testing's fake (tests/legacy_npu/fakelib.py) ---------------------

constexpr size_t kMaxRowVariants = 4;

// The callable the fake reports each call to (a leaked reference, see g_logger).
PyObject* g_fake_log = nullptr;

void fake_log(const LogEntry& entry) {
  pyb::gil_scoped_acquire gil;
  if (!g_fake_log) return;
  pyb::tuple t(entry.size());
  for (size_t i = 0; i < entry.size(); ++i) {
    if (const auto* v = std::get_if<int64_t>(&entry[i]))
      t[i] = pyb::int_(*v);
    else
      t[i] = pyb::str(std::get<std::string>(entry[i]));
  }
  pyb::handle fn{g_fake_log};
  fn(t);
}

int64_t shift_for_int(int64_t max_abs) {
  int64_t s = 0;
  while (s < 31 && max_abs + ((int64_t{1} << s) >> 1) >= (int64_t{1} << (15 + s))) ++s;
  return s;
}

struct FakeLayer {
  int64_t idx = 0;
  int64_t shape = 0;
  at::Tensor codes;  // int8 [n, k]
  at::Tensor scale;  // fp32 [n]
  int64_t n = 0;
  int64_t k = kK;
  int64_t shift = -1;
};

struct FakeBuilder {
  int64_t rows_max = 0;
  int64_t k = kK;
  std::vector<FakeLayer> layers;
  std::array<int64_t, 2> shift{-1, -1};
};

struct FakeRuntime {
  int64_t rows_max = 0, banks = 0, watchdog = 0, k = kK;
  std::string pci;
  std::map<std::pair<int64_t, int64_t>, FakeLayer> layers;
  std::map<int64_t, int64_t> shift;
  std::array<int64_t, 2> full{};
  std::vector<int64_t> variants;
  std::vector<at::Tensor> a;
  std::vector<std::array<at::Tensor, 2>> c;
  std::vector<int64_t> ticket;
  std::vector<std::optional<int64_t>> pending;  // kicked, not retired
  std::array<int64_t, 2> chains{};
  std::array<int64_t, 3> counters{};  // keepalives, context switches, full chains
  std::optional<std::pair<int64_t, int64_t>> last_program;
  std::optional<std::string> broken;
  int64_t keepalive = 0;
};

[[noreturn]] void fake_fail(const std::string& msg) { throw std::runtime_error(msg); }

class FakeApi final : public RuntimeApi {
 public:
  using Spec = std::map<std::pair<int64_t, int64_t>, std::vector<int64_t>>;
  // chain: the A arena holds the chain layout (the real HIP pack, or a
  // reference packer), else fakelib's row-major codes.
  FakeApi(Spec spec, at::Device device, bool pattern, bool chain)
      : spec_(std::move(spec)), device_(device), pattern_(pattern), chain_(chain) {}

  at::Device device() const override { return device_; }
  std::string last_error() override { return error_; }

  void fail_next(const std::string& what, const std::string& msg) { fail_[what] = msg; }

  // ---- the C ABI (fakelib.FakeLib's methods, in its order) ----
  void* builder_new(size_t rows_max_) override {
    const auto rows_max = static_cast<int64_t>(rows_max_);
    fake_log({"builder_new", rows_max});
    if (failed("builder")) return nullptr;
    if (!(0 < rows_max && rows_max <= 65536)) {
      err("rows_max " + std::to_string(rows_max) + " is not in 1..65536");
      return nullptr;
    }
    auto b = std::make_unique<FakeBuilder>();
    b->rows_max = rows_max;
    void* h = b.get();
    builders_[h] = std::move(b);
    return h;
  }
  void* builder_new_k(size_t rows_max_, size_t k_) override {
    const auto k = static_cast<int64_t>(k_);
    if (k == kK) return builder_new(rows_max_);
    const auto rows_max = static_cast<int64_t>(rows_max_);
    fake_log({"builder_new_k", rows_max, k});
    if (failed("builder")) return nullptr;
    if (!(0 < rows_max && rows_max <= 65536)) {
      err("rows_max " + std::to_string(rows_max) + " is not in 1..65536");
      return nullptr;
    }
    if (!npu::valid_chain_k(k_)) {
      err("k " + std::to_string(k) + " is not a multiple of 128 in 512..3200");
      return nullptr;
    }
    auto b = std::make_unique<FakeBuilder>();
    b->rows_max = rows_max;
    b->k = k;
    void* h = b.get();
    builders_[h] = std::move(b);
    return h;
  }
  int builder_add_layer(void* b, size_t idx_, int shape, const uint16_t* ptr,
                        size_t n_live_) override {
    const auto idx = static_cast<int64_t>(idx_);
    const auto n_live = static_cast<int64_t>(n_live_);
    fake_log({"add_layer", idx, int64_t{shape}, n_live});
    if (failed("add_layer")) return -1;
    FakeBuilder& bld = builder(b);
    for (const auto& l : bld.layers)
      if (l.idx == idx && l.shape == shape)
        return err("layer " + std::to_string(idx) + " " + name(shape) + " is already in the builder");
    // bytearray(raw): a copy of the caller's bf16 bits.
    at::Tensor w = at::from_blob(const_cast<uint16_t*>(ptr), {n_live * bld.k}, at::kShort)
                       .clone()
                       .view(at::kBFloat16)
                       .view({n_live, bld.k});
    auto [codes, scale] = quantize(w);
    bld.layers.push_back({idx, shape, codes, scale, n_live, bld.k, -1});
    return 0;
  }
  int builder_add_layer_k(void* b, size_t idx_, int shape, const uint16_t* ptr,
                          size_t n_live_, size_t k_) override {
    const auto idx = static_cast<int64_t>(idx_);
    const auto n_live = static_cast<int64_t>(n_live_);
    const auto lk = static_cast<int64_t>(k_);
    fake_log({"add_layer_k", idx, int64_t{shape}, n_live, lk});
    if (failed("add_layer")) return -1;
    FakeBuilder& bld = builder(b);
    for (const auto& l : bld.layers)
      if (l.idx == idx && l.shape == shape)
        return err("layer " + std::to_string(idx) + " " + name(shape) + " is already in the builder");
    at::Tensor w = at::from_blob(const_cast<uint16_t*>(ptr), {n_live * lk}, at::kShort)
                       .clone()
                       .view(at::kBFloat16)
                       .view({n_live, lk});
    auto [codes, scale] = quantize(w);
    bld.layers.push_back({idx, shape, codes, scale, n_live, lk, -1});
    return 0;
  }
  int builder_add_layer_i8(void* b, size_t idx_, int shape, const int8_t* codes_ptr,
                           const float* scales_ptr, size_t n_live_) override {
    const auto idx = static_cast<int64_t>(idx_);
    const auto n_live = static_cast<int64_t>(n_live_);
    fake_log({"add_layer_i8", idx, int64_t{shape}, n_live});
    if (failed("add_layer")) return -1;
    FakeBuilder& bld = builder(b);
    for (const auto& l : bld.layers)
      if (l.idx == idx && l.shape == shape)
        return err("layer " + std::to_string(idx) + " " + name(shape) + " is already in the builder");
    at::Tensor codes = at::from_blob(const_cast<int8_t*>(codes_ptr), {n_live, bld.k}, at::kChar).clone();
    at::Tensor scale = at::from_blob(const_cast<float*>(scales_ptr), {n_live}, at::kFloat).clone();
    bld.layers.push_back({idx, shape, codes, scale, n_live, bld.k, -1});
    return 0;
  }
  int builder_add_layer_i8_k(void* b, size_t idx_, int shape, const int8_t* codes_ptr,
                             const float* scales_ptr, size_t n_live_, size_t k_) override {
    const auto idx = static_cast<int64_t>(idx_);
    const auto n_live = static_cast<int64_t>(n_live_);
    const auto lk = static_cast<int64_t>(k_);
    fake_log({"add_layer_i8_k", idx, int64_t{shape}, n_live, lk});
    if (failed("add_layer")) return -1;
    FakeBuilder& bld = builder(b);
    for (const auto& l : bld.layers)
      if (l.idx == idx && l.shape == shape)
        return err("layer " + std::to_string(idx) + " " + name(shape) + " is already in the builder");
    at::Tensor codes = at::from_blob(const_cast<int8_t*>(codes_ptr), {n_live, lk}, at::kChar).clone();
    at::Tensor scale = at::from_blob(const_cast<float*>(scales_ptr), {n_live}, at::kFloat).clone();
    bld.layers.push_back({idx, shape, codes, scale, n_live, lk, -1});
    return 0;
  }
  int builder_set_shift(void* b, int shape, int shift) override {
    fake_log({"set_shift", int64_t{shape}, int64_t{shift}});
    if (!(-1 <= shift && shift <= 31))
      return err("shift " + std::to_string(shift) + " is not in -1..31");
    builder(b).shift.at(static_cast<size_t>(shape)) = shift;
    return 0;
  }
  void builder_free(void* b) override {
    fake_log({"builder_free"});
    builders_.erase(b);
  }
  void* open(void* b, const char* pci, size_t banks_, uint64_t watchdog) override {
    auto it = builders_.find(b);
    if (it == builders_.end()) fake_fail("fake: no builder");
    std::unique_ptr<FakeBuilder> bld = std::move(it->second);
    builders_.erase(it);
    const auto banks = static_cast<int64_t>(banks_);
    fake_log({"open", std::string(pci), banks, static_cast<int64_t>(watchdog)});
    if (failed("open")) return nullptr;
    if (banks == 0) {
      err("the runtime needs one bank or more");
      return nullptr;
    }
    auto rt = make_runtime(*bld, banks, pci, static_cast<int64_t>(watchdog));
    void* h = rt.get();
    runtimes_[h] = std::move(rt);
    return h;
  }
  int arena(void* h, int kind, size_t bank, int shape, uint64_t* dev, void** host,
            size_t* n) override {
    FakeRuntime& rt = runtime(h);
    if (static_cast<int64_t>(bank) >= rt.banks) return err("no bank " + std::to_string(bank));
    const at::Tensor& t = kind == 0 ? rt.a.at(bank) : rt.c.at(bank).at(static_cast<size_t>(shape));
    *dev = reinterpret_cast<uint64_t>(t.data_ptr());
    *host = t.data_ptr();
    *n = static_cast<size_t>(t.numel());
    return 0;
  }
  size_t chain_rows(void* h, int shape, size_t rows) override {
    return static_cast<size_t>(rows_of(runtime(h), shape, static_cast<int64_t>(rows)));
  }
  int geometry(int, int shape, size_t rows, uint32_t shift, ProgramInfo* out) override {
    if (rows == 0 || rows > 65536 || rows % 16)
      return err("rows " + std::to_string(rows) + " is not a positive multiple of 16");
    info_of(out, shape, static_cast<int64_t>(rows), shift);
    return 0;
  }
  int program_info(void* h, int shape, size_t rows, ProgramInfo* out) override {
    FakeRuntime& rt = runtime(h);
    const int64_t prog = rows_of(rt, shape, static_cast<int64_t>(rows));
    const auto s = rt.shift.find(shape);
    info_of(out, shape, prog, s == rt.shift.end() ? 0 : static_cast<uint32_t>(s->second), rt.k);
    return 0;
  }
  int layer_scales(void* h, size_t layer, int shape, float* out, size_t n) override {
    const FakeLayer& l = layer_of(runtime(h), static_cast<int64_t>(layer), shape);
    const at::Tensor s = l.scale.cpu();
    const auto* p = s.data_ptr<float>();
    for (int64_t i = 0; i < std::min<int64_t>(static_cast<int64_t>(n), s.numel()); ++i) out[i] = p[i];
    return 0;
  }
  size_t layer_panels(void* h, size_t layer, int shape) override {
    const FakeLayer& l = layer_of(runtime(h), static_cast<int64_t>(layer), shape);
    return static_cast<size_t>((l.n + 1199) / 1200);
  }
  int layer_shift(void* h, size_t layer, int shape) override {
    const FakeRuntime& rt = runtime(h);
    const FakeLayer& l = layer_of(rt, static_cast<int64_t>(layer), shape);
    return static_cast<int>(l.shift >= 0 ? l.shift : rt.shift.at(shape));
  }
  int prepare_bank(void* h, size_t bank, void*) override {
    fake_log({"prepare", static_cast<int64_t>(bank)});
    FakeRuntime& rt = runtime(h);
    if (rt.pending.at(bank).has_value())
      return err("bank " + std::to_string(bank) + ": the readers of its last kick were not retired");
    return 0;
  }
  int kick(void* h, size_t layer_, int shape, size_t bank, size_t rows_, void*,
           uint32_t* seq) override {
    const auto layer = static_cast<int64_t>(layer_);
    const auto rows = static_cast<int64_t>(rows_);
    fake_log({"kick", layer, int64_t{shape}, static_cast<int64_t>(bank), rows});
    FakeRuntime& rt = runtime(h);
    if (rt.broken) return err(*rt.broken);
    if (failed("kick")) return -1;
    if (rows == 0 || rows > rt.rows_max)
      return err("kick of " + std::to_string(rows) + " rows, the runtime takes 1.." +
                 std::to_string(rt.rows_max));
    if (rt.pending.at(bank).has_value())
      return err("bank " + std::to_string(bank) + ": the readers of its last kick were not retired");
    const int64_t prog = rows_of(rt, shape, rows);
    const int64_t pitch = geom(shape, prog).at(7);
    const FakeLayer& l = layer_of(rt, layer, shape);
    at::Tensor c = rt.c.at(bank).at(static_cast<size_t>(shape))
                       .slice(0, 0, prog * pitch * 2)
                       .view(at::kShort)
                       .view({prog, pitch});
    const int64_t ticket = rt.ticket.at(bank) + 1;
    if (pattern_) {
      const auto opts = at::TensorOptions().dtype(at::kLong).device(device_);
      at::Tensor r = at::arange(prog, opts).unsqueeze(1);
      at::Tensor n = at::arange(l.n, opts).unsqueeze(0);
      at::Tensor v = (r * 7919 + n * 104729 + (ticket * 31 + layer * 17)).remainder(65536) - 32768;
      c.slice(1, 0, l.n).copy_(v.to(at::kShort));
    } else {
      // The codes as [prog, lk]: row-major from fakelib's CPU pack; in the
      // chain layout from the real HIP pack (the fake on the GPU) or fill
      // "chain".
      const int64_t lk = l.k;
      at::Tensor a =
          chain_
              ? rt.a.at(bank).index_select(0, chain_offsets(prog, lk)).view(at::kChar).view({prog, lk})
              : rt.a.at(bank).slice(0, 0, prog * lk).view(at::kChar).view({prog, lk});
      a = a.to(at::kDouble);
      // exact: |S| < 2^53; the codes live on the host (from the caller's
      // bf16 bits), the A arena on the fake's device
      at::Tensor s = at::matmul(a, l.codes.to(a.device()).to(at::kDouble).t());
      const int64_t sh = l.shift >= 0 ? l.shift : rt.shift.at(shape);
      at::Tensor c16 = at::floor((s + ((int64_t{1} << sh) >> 1)) / (int64_t{1} << sh))
                           .clamp(-32768, 32767)
                           .to(at::kShort);
      c.slice(1, 0, l.n).copy_(c16);
    }
    const std::pair<int64_t, int64_t> program{shape, prog};
    if (rt.last_program && *rt.last_program != program) rt.counters[1] += 1;
    rt.last_program = program;
    rt.ticket.at(bank) = ticket;
    rt.pending.at(bank) = ticket;
    rt.chains.at(static_cast<size_t>(shape)) += 1;
    if (auto f = fail_.find("chain"); f != fail_.end()) {
      rt.broken = f->second;
      fail_.erase(f);
    }
    *seq = static_cast<uint32_t>(ticket);
    return 0;
  }
  int wait_gpu(void*, size_t bank, uint32_t seq, void*) override {
    fake_log({"wait", static_cast<int64_t>(bank), int64_t{seq}});
    return 0;
  }
  int retire(void* h, size_t bank, uint32_t seq, void*) override {
    fake_log({"retire", static_cast<int64_t>(bank), int64_t{seq}});
    FakeRuntime& rt = runtime(h);
    if (rt.pending.at(bank) != std::optional<int64_t>(seq))
      return err("bank " + std::to_string(bank) + ": no kick " + std::to_string(seq) + " to retire");
    rt.pending.at(bank).reset();
    return 0;
  }
  int wait_host(void*, size_t bank, uint32_t seq, uint64_t* busy) override {
    fake_log({"wait_host", static_cast<int64_t>(bank), int64_t{seq}});
    *busy = 1'000'000;
    return 0;
  }
  int check_error(void* h) override {
    FakeRuntime& rt = runtime(h);
    return rt.broken ? err(*rt.broken) : 0;
  }
  int clear_error(void* h) override {
    fake_log({"clear_error"});
    runtime(h).broken.reset();
    return 0;
  }
  int close(void* h) override {
    fake_log({"close"});
    // Kept until the fake goes: views of its arenas may still be read.
    if (auto it = runtimes_.find(h); it != runtimes_.end()) {
      closed_.push_back(std::move(it->second));
      runtimes_.erase(it);
    }
    return 0;
  }
  int take_stats(void* h, uint64_t* out) override {
    FakeRuntime& rt = runtime(h);
    for (size_t i = 0; i < 2; ++i) {
      const auto n = static_cast<uint64_t>(rt.chains[i]);
      out[3 * i] = n;
      out[3 * i + 1] = n * 1'000'000;
      out[3 * i + 2] = n * 1'100'000;
      rt.chains[i] = 0;
    }
    return 0;
  }
  int set_keepalive(void* h, uint64_t ms) override {
    fake_log({"keepalive", static_cast<int64_t>(ms)});
    if (ms > 3'600'000) return err("keep-alive " + std::to_string(ms) + " ms: at most 3600000");
    runtime(h).keepalive = static_cast<int64_t>(ms);
    return 0;
  }
  int counters(void* h, uint64_t* out, size_t n) override {
    FakeRuntime& rt = runtime(h);
    for (size_t i = 0; i < std::min<size_t>(n, 3); ++i) out[i] = static_cast<uint64_t>(rt.counters[i]);
    return 0;
  }

 private:
  static std::string name(int64_t shape) {
    const char* n = shape_name(shape);
    return n ? n : std::to_string(shape);
  }
  bool failed(const std::string& what) {
    auto it = fail_.find(what);
    if (it == fail_.end()) return false;
    error_ = it->second;
    fail_.erase(it);
    return true;
  }
  int err(const std::string& msg) {
    error_ = msg;
    return -1;
  }
  FakeBuilder& builder(void* b) {
    auto it = builders_.find(b);
    if (it == builders_.end()) fake_fail("fake: no builder");
    return *it->second;
  }
  FakeRuntime& runtime(void* h) {
    auto it = runtimes_.find(h);
    if (it == runtimes_.end()) fake_fail("fake: no runtime");
    return *it->second;
  }
  static const FakeLayer& layer_of(const FakeRuntime& rt, int64_t layer, int64_t shape) {
    auto it = rt.layers.find({layer, shape});
    if (it == rt.layers.end())
      fake_fail("fake: no layer " + std::to_string(layer) + " " + name(shape));
    return it->second;
  }
  const std::vector<int64_t>& geom(int64_t shape, int64_t rows) const {
    auto it = spec_.find({shape, rows});
    if (it == spec_.end())
      fake_fail("fake_spec.json has no " + name(shape) + " program of " + std::to_string(rows) +
                " rows (add it to freeze.py SPEC_ROWS)");
    return it->second;
  }
  static int64_t padded(int64_t rows) { return (rows + 15) / 16 * 16; }
  static int64_t rows_of(FakeRuntime& rt, int64_t shape, int64_t rows) {
    const int64_t full = rt.full.at(static_cast<size_t>(shape));
    if (rows == 0 || rows >= full) return full;
    const int64_t want = padded(rows);
    if (want >= full) return full;
    for (int64_t v : rt.variants)
      if (v == want) return want;
    if (rt.variants.size() == kMaxRowVariants) return full;
    rt.variants.push_back(want);
    return want;
  }
  void info_of(ProgramInfo* out, int64_t shape, int64_t rows, uint32_t shift,
               int64_t k = kK) const {
    const std::vector<int64_t>& g = geom(shape, rows);
    auto u = [&](size_t idx) { return static_cast<uint32_t>(g.at(idx)); };
    auto w = [&](size_t idx) { return static_cast<uint64_t>(g.at(idx)); };
    *out = ProgramInfo{u(0), u(1), u(2), u(3), u(4), u(5), u(6), u(7), u(8), u(9), u(10), u(11),
                       w(12), w(13), w(14), w(15), w(16)};
    out->shift = shift;
    if (k != kK) {
      out->k = static_cast<uint32_t>(k);
      out->a_bytes = npu::chain_a_bytes(static_cast<size_t>(rows), static_cast<size_t>(k));
      out->b_bytes = npu::chain_b_panel_bytes(static_cast<size_t>(k));
    }
  }
  // fakelib.quantize: (codes int8 [n, K], scales fp32 [n]) by pack.cpp's rule.
  static std::pair<at::Tensor, at::Tensor> quantize(const at::Tensor& w) {
    at::Tensor f = w.to(at::kFloat);
    at::Tensor scale = f.abs().amax({1}) / 127.0;
    at::Tensor safe = at::where(scale > 0, scale, at::ones_like(scale));
    at::Tensor q = at::where(scale.unsqueeze(1) > 0,
                             (f / safe.unsqueeze(1)).round().clamp(-127, 127), at::Scalar(0.0));
    return {q.to(at::kChar), scale};
  }
  std::unique_ptr<FakeRuntime> make_runtime(const FakeBuilder& b, int64_t banks,
                                            const std::string& pci, int64_t watchdog) {
    auto rt = std::make_unique<FakeRuntime>();
    rt->rows_max = b.rows_max;
    rt->banks = banks;
    rt->pci = pci;
    rt->watchdog = watchdog;
    rt->k = b.k;
    std::vector<int64_t> used;
    for (const auto& l : b.layers) {
      rt->layers[{l.idx, l.shape}] = l;
      if (std::find(used.begin(), used.end(), l.shape) == used.end()) used.push_back(l.shape);
    }
    std::sort(used.begin(), used.end());
    for (int64_t s : used) {
      int64_t want = b.shift.at(static_cast<size_t>(s));
      if (want < 0) {
        int64_t l1 = 0;
        bool first = true;
        for (const auto& [key, l] : rt->layers) {
          if (key.second != s) continue;
          const int64_t v = l.codes.abs().sum({1}, false, at::kLong).max().item<int64_t>();
          if (first || v > l1) l1 = v;
          first = false;
        }
        want = shift_for_int(127 * l1);
      }
      rt->shift[s] = want;
      for (auto& [key, l] : rt->layers) {
        if (key.second != s) continue;
        // Preserve exact legacy FakeLib parity on uniform-K scenarios while
        // giving custom-K layers their per-layer auto shift.
        if (b.shift.at(static_cast<size_t>(s)) < 0 && l.k != rt->k) {
          const int64_t v = l.codes.abs().sum({1}, false, at::kLong).max().item<int64_t>();
          l.shift = shift_for_int(127 * v);
        } else {
          l.shift = want;
        }
      }
    }
    rt->full = {padded(b.rows_max), padded(b.rows_max)};
    if (used.empty()) TORCH_CHECK_VALUE(false, "max() arg is an empty sequence");
    int64_t a_bytes = 0;
    for (size_t i = 0; i < used.size(); ++i) {
      const int64_t full_rows = rt->full.at(static_cast<size_t>(used[i]));
      int64_t max_k = rt->k;
      for (const auto& [key, l] : rt->layers)
        if (key.second == used[i] && l.k > max_k) max_k = l.k;
      const int64_t v =
          max_k == kK ? geom(used[i], full_rows).at(12)
                      : static_cast<int64_t>(npu::chain_a_bytes(static_cast<size_t>(full_rows),
                                                                static_cast<size_t>(max_k)));
      if (i == 0 || v > a_bytes) a_bytes = v;
    }
    const auto u8 = at::TensorOptions().dtype(at::kByte).device(device_);
    for (int64_t i = 0; i < banks; ++i) rt->a.push_back(at::zeros({a_bytes}, u8));
    for (int64_t i = 0; i < banks; ++i) {
      std::array<at::Tensor, 2> cs;
      for (size_t s = 0; s < 2; ++s)
        cs[s] = at::zeros({std::max<int64_t>(geom(static_cast<int64_t>(s), rt->full[s]).at(14), 4096)}, u8);
      rt->c.push_back(std::move(cs));
    }
    rt->ticket.assign(static_cast<size_t>(banks), 0);
    rt->pending.assign(static_cast<size_t>(banks), std::nullopt);
    return rt;
  }

  Spec spec_;
  // Byte offset of A[r][k] in a `prog`-row chain A arena (csrc/npu/c_api.cpp,
  // "Chain programs"), [prog * K] int64 on the fake's device, per program.
  const at::Tensor& chain_offsets(int64_t prog, int64_t k_dim) {
    const std::pair<int64_t, int64_t> key{prog, k_dim};
    auto it = offsets_.find(key);
    if (it != offsets_.end()) return it->second;
    const int64_t G = prog / 16;
    const int64_t kc = k_dim / 64;
    const int64_t steps = kc * ((G - 1) / 12) + 2 * (((G - 1) % 12) * kc / 24) + kc;
    std::vector<int64_t> off(static_cast<size_t>(prog * k_dim));
    for (int64_t r = 0; r < prog; ++r)
      for (int64_t k = 0; k < k_dim; ++k) {
        const int64_t e = r / 16, band = (r / 8) % 2, i = r % 8, j = e % 12, gen = e / 12;
        const int64_t o = 2 * ((j * kc) / 24), c = k / 64;
        const int64_t n = gen * kc + o + (c - o + kc) % kc;
        const int64_t q = j * 512 + ((k % 64) / 8) * 64 + i * 8 + k % 8;
        const int64_t g = q / 16, ch = g % 2;
        off[static_cast<size_t>(r * k_dim + k)] =
            ((2 * band + ch) * steps + n) * 3072 + (g / 2) * 16 + q % 16;
      }
    at::Tensor t = at::from_blob(off.data(), {prog * k_dim}, at::kLong).clone().to(device_);
    return offsets_.emplace(key, std::move(t)).first->second;
  }

  at::Device device_;
  bool pattern_, chain_;
  std::map<std::pair<int64_t, int64_t>, at::Tensor> offsets_;
  std::string error_;
  std::map<std::string, std::string> fail_;
  std::map<void*, std::unique_ptr<FakeBuilder>> builders_;
  std::map<void*, std::unique_ptr<FakeRuntime>> runtimes_;
  std::vector<std::unique_ptr<FakeRuntime>> closed_;
};

std::mutex g_backend_mu;
std::shared_ptr<FakeApi> g_fake;

}  // namespace

std::shared_ptr<RuntimeApi> real_runtime_api() {
  static const std::shared_ptr<RuntimeApi> api = std::make_shared<RealApi>();
  return api;
}

std::shared_ptr<RuntimeApi> runtime_api() {
  std::lock_guard<std::mutex> lock(g_backend_mu);
  if (g_fake) return g_fake;
  return real_runtime_api();
}

// ---- pybind -----------------------------------------------------------------
namespace {

void add_npu_common(pyb::module_& m) {
  m.def("npu_set_logger", &set_logger, pyb::arg("fn"),
        "fn(logger_name, level, msg): where the NPU classes' log messages go");
}

void add_npu_testing(pyb::module_& m) {
  auto t = m.def_submodule("_testing", "test hooks of the C++ dispatch layer");
  // spec {(shape, rows): [the 17 program info fields]} (fake_spec.json),
  // device "cpu" or "cuda", fill "codes", "chain" or "pattern", log(entry_tuple).
  // "codes" reads the A arena row-major (fakelib's CPU pack) on the CPU and in
  // the chain layout (the real HIP pack) on the GPU; "chain" always in the
  // chain layout.
  t.def("npu_fake_install",
        [](const pyb::dict& spec, const std::string& device, const std::string& fill,
           pyb::object log_fn) {
          TORCH_CHECK_VALUE(fill == "codes" || fill == "chain" || fill == "pattern",
                            "fill must be codes, chain or pattern");
          FakeApi::Spec s;
          for (auto item : spec) {
            auto key = item.first.cast<std::pair<int64_t, int64_t>>();
            auto vals = item.second.cast<std::vector<int64_t>>();
            TORCH_CHECK_VALUE(vals.size() == kInfoFields, "spec values need 17 fields");
            s[key] = std::move(vals);
          }
          const at::Device dev(device);
          auto fake = std::make_shared<FakeApi>(std::move(s), dev, fill == "pattern",
                                                fill == "chain" || (fill == "codes" && dev.is_cuda()));
          PyObject* old = g_fake_log;
          g_fake_log = log_fn.release().ptr();
          Py_XDECREF(old);
          std::lock_guard<std::mutex> lock(g_backend_mu);
          g_fake = std::move(fake);
        });
  // resolve_device(device, current) as a string: what the classes'
  // synchronize / event use for the backend's device ("cuda" -> "cuda:<current>").
  t.def("npu_resolve_device", [](const std::string& device, int64_t current) {
    return resolve_device(at::Device(device), current).str();
  });
  t.def("npu_fake_fail", [](const std::string& what, const std::string& msg) {
    std::lock_guard<std::mutex> lock(g_backend_mu);
    TORCH_CHECK(g_fake, "no NPU fake installed");
    g_fake->fail_next(what, msg);
  });
  t.def("npu_fake_uninstall", [] {
    std::shared_ptr<FakeApi> gone;
    {
      std::lock_guard<std::mutex> lock(g_backend_mu);
      gone = std::move(g_fake);
    }
    gone.reset();
    PyObject* old = g_fake_log;
    g_fake_log = nullptr;
    Py_XDECREF(old);
  });
  t.def("npu_backend", [] {
    std::lock_guard<std::mutex> lock(g_backend_mu);
    return std::string(g_fake ? "fake" : "real");
  });
}

}  // namespace

STRIX_PY_REGISTER(add_npu_common);
STRIX_PY_REGISTER(add_npu_testing);

}  // namespace strix::npu_api
