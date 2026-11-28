// SPDX-License-Identifier: GPL-3.0-only
#include "hip.h"

#include <dlfcn.h>
#include <strings.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <type_traits>
#include <vector>

#include "xdna.h"

namespace strix::npu {
namespace {

using Handle = void*;
// hipError_t values used here.
constexpr int kHipSuccess = 0;
constexpr int kHipErrorNotReady = 600;
// hipEventDisableTiming | hipEventReleaseToSystem.
constexpr unsigned kSystemEventFlags = 0x2u | 0x80000000u;

struct Api {
  int (*init)(unsigned) = nullptr;
  int (*get_device_count)(int*) = nullptr;
  int (*device_get_pci_bus_id)(char*, int, int) = nullptr;
  int (*set_device)(int) = nullptr;
  const char* (*get_error_string)(int) = nullptr;
  int (*host_register)(void*, std::size_t, unsigned) = nullptr;
  int (*host_get_device_pointer)(void**, void*, unsigned) = nullptr;
  int (*host_unregister)(void*) = nullptr;
  int (*event_create_with_flags)(Handle*, unsigned) = nullptr;
  int (*event_destroy)(Handle) = nullptr;
  int (*event_record)(Handle, Handle) = nullptr;
  int (*event_query)(Handle) = nullptr;
  int (*event_synchronize)(Handle) = nullptr;
  int (*stream_wait_event)(Handle, Handle, unsigned) = nullptr;
  int (*stream_wait_value32)(Handle, void*, std::uint32_t, unsigned, std::uint32_t) = nullptr;
};

// Paths of libamdhip64 files mapped into this process, from /proc/self/maps:
// finds the copy torch loaded whatever its file name or soname.
std::vector<std::string> mapped_hip_libraries() {
  std::vector<std::string> out;
  std::ifstream maps("/proc/self/maps");
  for (std::string line; std::getline(maps, line);) {
    const std::size_t slash = line.find('/');
    if (slash == std::string::npos) continue;
    const std::string path = line.substr(slash);
    const std::size_t base = path.rfind('/') + 1;
    if (path.compare(base, 11, "libamdhip64") != 0) continue;
    bool seen = false;
    for (const auto& p : out) seen |= p == path;
    if (!seen) out.push_back(path);
  }
  return out;
}

void* open_library(std::string* source) {
  if (const char* env = std::getenv("STRIX_NPU_HIP_LIB"); env && *env) {
    void* lib = dlopen(env, RTLD_NOW | RTLD_GLOBAL);
    if (!lib) fail(std::string("STRIX_NPU_HIP_LIB: ") + dlerror());
    *source = env;
    return lib;
  }
  // A runtime the process already has: dlopen of a mapped path returns the
  // loaded object and never maps a second one.
  for (const std::string& path : mapped_hip_libraries()) {
    if (void* lib = dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD)) {
      *source = path;
      return lib;
    }
  }
  std::string last;
  for (const char* name : {"libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"}) {
    if (void* lib = dlopen(name, RTLD_NOW | RTLD_GLOBAL)) {
      *source = name;
      return lib;
    }
    last = dlerror();
  }
  fail("HIP runtime not found (" + last + "); set STRIX_NPU_HIP_LIB to libamdhip64.so");
}

class HipGpu final : public Gpu {
 public:
  explicit HipGpu(const std::string& pci) {
    lib_ = open_library(&source_);
    std::string missing;
    auto sym = [&](auto& fn, const char* name) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib_, name));
      if (!fn) missing += std::string(missing.empty() ? "" : ", ") + name;
    };
    sym(api_.init, "hipInit");
    sym(api_.get_device_count, "hipGetDeviceCount");
    sym(api_.device_get_pci_bus_id, "hipDeviceGetPCIBusId");
    sym(api_.set_device, "hipSetDevice");
    sym(api_.get_error_string, "hipGetErrorString");
    sym(api_.host_register, "hipHostRegister");
    sym(api_.host_get_device_pointer, "hipHostGetDevicePointer");
    sym(api_.host_unregister, "hipHostUnregister");
    sym(api_.event_create_with_flags, "hipEventCreateWithFlags");
    sym(api_.event_destroy, "hipEventDestroy");
    sym(api_.event_record, "hipEventRecord");
    sym(api_.event_query, "hipEventQuery");
    sym(api_.event_synchronize, "hipEventSynchronize");
    sym(api_.stream_wait_event, "hipStreamWaitEvent");
    sym(api_.stream_wait_value32, "hipStreamWaitValue32");
    if (!missing.empty()) fail("HIP runtime " + source_ + " lacks: " + missing);

    check(api_.init(0), "hipInit");
    int count = 0;
    check(api_.get_device_count(&count), "hipGetDeviceCount");
    std::string seen;
    for (int i = 0; i < count && device_ < 0; ++i) {
      char id[64] = {};
      check(api_.device_get_pci_bus_id(id, sizeof(id) - 1, i), "hipDeviceGetPCIBusId");
      if (strcasecmp(id, pci.c_str()) == 0) device_ = i;
      seen += std::string(seen.empty() ? "" : ", ") + id;
    }
    if (device_ < 0) fail("none of the HIP devices (" + seen + ") is the GPU at " + pci);
    select_device();
  }

  void select_device() override { check(api_.set_device(device_), "hipSetDevice"); }

  std::uint64_t host_register(void* host, std::size_t len) override {
    check(api_.host_register(host, len, 0), "hipHostRegister");
    void* device = nullptr;
    const int rc = api_.host_get_device_pointer(&device, host, 0);
    if (rc != kHipSuccess || !device) {
      api_.host_unregister(host);
      check(rc, "hipHostGetDevicePointer");
      fail("hipHostGetDevicePointer returned a null pointer");
    }
    return reinterpret_cast<std::uint64_t>(device);
  }
  void host_unregister(void* host) override { api_.host_unregister(host); }

  void* event_create() override {
    Handle event = nullptr;
    check(api_.event_create_with_flags(&event, kSystemEventFlags), "hipEventCreateWithFlags");
    if (!event) fail("hipEventCreateWithFlags returned a null event");
    return event;
  }
  void event_destroy(void* event) override { api_.event_destroy(event); }
  void event_record(void* event, void* stream) override {
    check(api_.event_record(event, stream), "hipEventRecord");
  }
  bool event_query(void* event) override {
    const int rc = api_.event_query(event);
    if (rc == kHipErrorNotReady) return false;
    check(rc, "hipEventQuery");
    return true;
  }
  void event_synchronize(void* event) override {
    check(api_.event_synchronize(event), "hipEventSynchronize");
  }
  void stream_wait_event(void* stream, void* event) override {
    check(api_.stream_wait_event(stream, event, 0), "hipStreamWaitEvent");
  }
  void stream_wait_value32(void* stream, std::uint64_t device_ptr, std::uint32_t value) override {
    check(api_.stream_wait_value32(stream, reinterpret_cast<void*>(device_ptr), value, 0,
                                   0xFFFFFFFFu),
          "hipStreamWaitValue32");
  }

 private:
  void check(int rc, const char* call) const {
    if (rc == kHipSuccess) return;
    const char* text = api_.get_error_string ? api_.get_error_string(rc) : nullptr;
    fail(std::string(call) + ": " + (text ? text : "error") + " (" + std::to_string(rc) + ")");
  }

  // Not dlclosed: once initialised, HIP stays loaded until the process exits.
  void* lib_ = nullptr;
  std::string source_;
  Api api_;
  int device_ = -1;
};

}  // namespace

std::unique_ptr<Gpu> open_hip_for_pci(const std::string& pci) {
  return std::make_unique<HipGpu>(pci);
}

}  // namespace strix::npu
