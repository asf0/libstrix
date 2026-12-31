// SPDX-License-Identifier: GPL-3.0-only
// Shared by the NPU classes of the dispatch layer (csrc/dispatch/npu_*.cpp:
// torch.classes.strix.NpuBuilder / NpuRuntime and the per-model helpers):
//
//   - RuntimeApi: the NPU runtime as the C ABI of csrc/npu/c_api.cpp has it
//     (handles, 0 / -1 return codes, last_error), so the classes are a line by
//     line port of python/strix_vllm/npu.py's ctypes calls (tests/legacy_npu
//     holds the frozen original). Two implementations: the adapter over
//     strix::npu::Runtime (the runtime is linked into _C.so; c_api.cpp is not)
//     and strix_testing's fake, a port of tests/legacy_npu/fakelib.py with the
//     same call log, for the parity tests on the CPU (and on the GPU with real
//     device arenas). runtime_api() is the one the next NpuBuilder uses.
//   - current_stream(): torch's current stream on the CUDA (HIP) device without
//     HIP headers; null for CPU tensors (tests).
//   - log(): the logger bridge. npu.py registers a Python callable once
//     (strix._C.npu_set_logger); C++ messages go through it with the GIL held,
//     so they reach vLLM's logging with the text the Python code logged.
//   - kEnvGroup: the env::Var group of the NPU variables read at the npu.py
//     import (torch.ops.strix.dispatch_init("npu")).
#pragma once

#include <ATen/ATen.h>
#include <c10/core/Stream.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace strix::npu_api {

inline constexpr const char* kEnvGroup = "npu";

// npu.py's constants.
inline constexpr int64_t kGdnIn = 0;
inline constexpr int64_t kQsaIn = 1;
inline constexpr int64_t kK = 2560;
inline constexpr uint32_t kKindChain = 1;  // the C ABI's program kind (chain, the only one)
inline constexpr uint32_t kCInt16 = 1;     // program_info.c_type of a chain program
inline constexpr int64_t kRowGranularity = 16;
// SHAPE_NAMES[shape]; nullptr for another id.
const char* shape_name(int64_t shape);

// struct strix_npu_program_info (csrc/npu/c_api.cpp header, 88 bytes).
struct ProgramInfo {
  uint32_t struct_size, kind, rows, row_granularity, k, panel_n, panels, pitch, c_type, shift,
      a_scaled, lean;
  uint64_t a_bytes, b_bytes, c_bytes, c_span, c_panel_stride;
};
static_assert(sizeof(ProgramInfo) == 88);
inline constexpr size_t kInfoFields = 17;
// The field names in declaration order, and the values in that order.
extern const std::array<const char*, kInfoFields> kInfoFieldNames;
std::vector<int64_t> info_values(const ProgramInfo& info);

// torch.cuda.current_stream().cuda_stream of the current device when `device`
// is CUDA; nullptr otherwise.
void* current_stream(const at::Device& device);

// `d` with an index: the real backend's device is plain "cuda" (the current
// device, as torch.cuda.synchronize() and torch.cuda.Event take it), and the
// CUDA guard's synchronizeDevice / getStream refuse index -1.
at::Device resolve_device(const at::Device& d, int64_t current);
at::Device concrete_device(const at::Device& d);
// torch.cuda.synchronize() on d's device; nothing off CUDA.
void synchronize_device(const at::Device& d);
// The current stream of d's device (CUDA), for c10::Event::record.
c10::Stream current_stream_of(const at::Device& d);

// ---- Python semantics the ports keep (D9) ----------------------------------
// repr(s) of a str (ASCII escapes; other bytes pass through).
std::string py_repr(std::string_view s);
// s.strip() (ASCII whitespace as str.isspace sees it).
std::string py_strip(std::string_view s);
// int(s) / float(s), raising c10::ValueError with Python's text
// ("invalid literal for int() with base 10: 'x'", "could not convert string
// to float: 'x'").
int64_t py_int(std::string_view s);
double py_float(std::string_view s);
// Python's list[i]: negative i counts from the end; IndexError "list index
// out of range" outside.
size_t py_index(int64_t i, size_t size);
// Runs a pybind function body, turning c10::ValueError / IndexError into
// Python's ValueError / IndexError (pybind does not know torch's errors) and
// other c10::Error into RuntimeError, all without the C++ backtrace.
template <class F>
auto py_errors(F&& body) -> decltype(body());

// Python logging levels.
inline constexpr int kInfo = 20;
inline constexpr int kWarning = 30;
inline constexpr int kError = 40;
// logging.getLogger(logger).log(level, msg) through the callable npu.py
// registered (npu_set_logger(fn), fn(name, level, msg)); stderr when none is.
void log(const char* logger, int level, const std::string& msg);

struct GroupedItemSpec {
  uint32_t expert = 0;
  uint32_t rows = 0;
  uint64_t a_off = 0;
  uint64_t c_off = 0;
};

// The C ABI of libstrix_npu.so (ABI version 3) as a C++ interface: every
// function returns 0 on success and -1 on failure (a null pointer or 0 where
// it returns a pointer or a size); last_error() has the message of the last
// failure. Shape ids 0 GdnIn, 1 QsaIn; program kind 1.
class RuntimeApi {
 public:
  virtual ~RuntimeApi() = default;
  // Where the classes allocate their tensors (a_scale, b_scale, diag): the
  // CUDA device for the runtime, the fake's device for strix_testing.
  virtual at::Device device() const = 0;
  virtual std::string last_error() = 0;
  virtual void* builder_new(size_t rows_max) = 0;
  virtual void* builder_new_k(size_t rows_max, size_t k) {
    return k == static_cast<size_t>(kK) ? builder_new(rows_max) : nullptr;
  }
  virtual int builder_add_layer(void* b, size_t layer, int shape, const uint16_t* weight,
                                size_t n_live) = 0;
  virtual int builder_add_layer_k(void* b, size_t layer, int shape, const uint16_t* weight,
                                  size_t n_live, size_t /*k*/) {
    return builder_add_layer(b, layer, shape, weight, n_live);
  }
  virtual int builder_add_layer_i8(void* b, size_t layer, int shape, const int8_t* codes,
                                   const float* scales, size_t n_live) = 0;
  virtual int builder_add_layer_i8_k(void* b, size_t layer, int shape, const int8_t* codes,
                                     const float* scales, size_t n_live, size_t /*k*/) {
    return builder_add_layer_i8(b, layer, shape, codes, scales, n_live);
  }
  virtual int builder_set_shift(void* b, int shape, int shift) = 0;
  virtual int builder_add_moe_expert(void* /*b*/, size_t /*group_id*/, size_t /*expert*/,
                                     const uint16_t* /*weight*/, size_t /*n_live*/) {
    return -1;
  }
  virtual int builder_add_moe_expert_i8(void* /*b*/, size_t /*group_id*/, size_t /*expert*/,
                                        const int8_t* /*codes*/, const float* /*scales*/,
                                        size_t /*n_live*/) {
    return -1;
  }
  virtual int builder_set_moe_shift(void* /*b*/, int /*shift*/) { return -1; }
  virtual int builder_set_moe_arenas(void* /*b*/, size_t /*a_bytes*/, size_t /*c_bytes*/) {
    return -1;
  }
  virtual void builder_free(void* b) = 0;
  // Consumes the builder, also on failure.
  virtual void* open(void* b, const char* pci, size_t banks, uint64_t watchdog_ms) = 0;
  virtual int arena(void* rt, int kind, size_t bank, int shape, uint64_t* device, void** host,
                    size_t* len) = 0;
  virtual size_t chain_rows(void* rt, int shape, size_t rows) = 0;
  virtual int geometry(int kind, int shape, size_t rows, uint32_t shift, ProgramInfo* out) = 0;
  virtual int program_info(void* rt, int shape, size_t rows, ProgramInfo* out) = 0;
  virtual int layer_scales(void* rt, size_t layer, int shape, float* out, size_t n) = 0;
  virtual size_t layer_panels(void* rt, size_t layer, int shape) = 0;
  virtual int layer_shift(void* /*rt*/, size_t /*layer*/, int /*shape*/) { return -1; }
  virtual int prepare_bank(void* rt, size_t bank, void* stream) = 0;
  virtual int kick(void* rt, size_t layer, int shape, size_t bank, size_t rows, void* stream,
                   uint32_t* seq) = 0;
  virtual int kick_grouped(void* /*rt*/, size_t /*group_id*/, size_t /*bank*/,
                           const GroupedItemSpec* /*items*/, size_t /*count*/, void* /*stream*/,
                           uint32_t* /*seq*/) {
    return -1;
  }
  virtual int moe_scales(void* /*rt*/, size_t /*group_id*/, float* /*out*/, size_t /*n*/) {
    return -1;
  }
  virtual size_t moe_experts(void* /*rt*/, size_t /*group_id*/) { return 0; }
  virtual size_t moe_panels(void* /*rt*/, size_t /*group_id*/) { return 0; }
  virtual size_t moe_pitch(void* /*rt*/, size_t /*group_id*/) { return 0; }
  virtual uint32_t moe_shift(void* /*rt*/) { return 0; }
  virtual size_t moe_pinned_bytes(void* /*rt*/) { return 0; }
  virtual int wait_gpu(void* rt, size_t bank, uint32_t seq, void* stream) = 0;
  virtual int retire(void* rt, size_t bank, uint32_t seq, void* stream) = 0;
  virtual int wait_host(void* rt, size_t bank, uint32_t seq, uint64_t* busy_ns) = 0;
  virtual int check_error(void* rt) = 0;
  virtual int clear_error(void* rt) = 0;
  virtual int close(void* rt) = 0;
  virtual int take_stats(void* rt, uint64_t* out) = 0;  // six u64
  virtual int set_keepalive(void* rt, uint64_t ms) = 0;
  virtual int counters(void* rt, uint64_t* out, size_t n) = 0;
};

// The adapter over strix::npu::{Builder, Runtime} (c_api.cpp's bodies).
std::shared_ptr<RuntimeApi> real_runtime_api();
// The backend the next NpuBuilder takes: the real one unless strix_testing
// installed its fake (strix._C._testing.npu_fake_install).
std::shared_ptr<RuntimeApi> runtime_api();

// ---- strix_testing's fake ---------------------------------------------------
//
// tests/legacy_npu/fakelib.py in C++: the same checks, error texts, shift
// rule, row variants, ticket numbers, statistics and call log tuples
// (("kick", layer, shape, bank, rows), ...), reported one by one to a Python
// callable. Arenas are tensors on `device`; their address is the data_ptr.
// fill "codes": a kick computes C16 from the A arena's row-major int8 codes
// (fakelib's CPU pack) and the layer's weight codes, as fakelib does. fill
// "pattern": C16[r][n] = (r * 7919 + n * 104729 + ticket * 31 + layer * 17)
// mod 65536 - 32768 (saturated values included), for the GPU tests whose A
// arena the real HIP pack writes in the program's layout.
using LogValue = std::variant<int64_t, std::string>;
using LogEntry = std::vector<LogValue>;

}  // namespace strix::npu_api

#include <c10/util/Exception.h>
#include <pybind11/pybind11.h>

template <class F>
auto strix::npu_api::py_errors(F&& body) -> decltype(body()) {
  try {
    return body();
  } catch (const c10::ValueError& e) {
    throw pybind11::value_error(e.what_without_backtrace());
  } catch (const c10::IndexError& e) {
    throw pybind11::index_error(e.what_without_backtrace());
  } catch (const c10::Error& e) {
    throw std::runtime_error(e.what_without_backtrace());
  }
}
