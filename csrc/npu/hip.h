// SPDX-License-Identifier: GPL-3.0-only
// The HIP calls the trunk runtime makes on the producer GPU, behind an interface
// so host tests can stand in for the GPU.
//
// The HIP runtime is not linked: open_hip_for_pci finds the libamdhip64 the
// process already has (the one torch loaded) and resolves the entry points from
// it with dlsym. A DT_NEEDED entry would be resolved by soname and search path
// when libstrix_npu.so is loaded, which can map a second HIP runtime next to
// torch's (its wheel carries its own copy) with its own device state; streams
// and events of one are not valid in the other.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace strix::npu {

struct Gpu {
  virtual ~Gpu() = default;
  // hipSetDevice on the calling thread (each thread has its own current device).
  virtual void select_device() = 0;
  // hipHostRegister + hipHostGetDevicePointer: the GPU address of host pages.
  virtual std::uint64_t host_register(void* host, std::size_t len) = 0;
  virtual void host_unregister(void* host) = 0;
  // An event that releases the stream's writes to the system when recorded
  // (hipEventReleaseToSystem | hipEventDisableTiming): the hand-off point to a
  // device that is not the GPU.
  virtual void* event_create() = 0;
  virtual void event_destroy(void* event) = 0;
  virtual void event_record(void* event, void* stream) = 0;
  // hipEventQuery: true once the stream reached the event.
  virtual bool event_query(void* event) = 0;
  // hipEventSynchronize: blocks the calling thread until then.
  virtual void event_synchronize(void* event) = 0;
  // hipStreamWaitEvent: `stream` continues after `event`.
  virtual void stream_wait_event(void* stream, void* event) = 0;
  // hipStreamWaitValue32, >= compare: `stream` continues once the u32 at GPU
  // address `device_ptr` is at least `value`.
  virtual void stream_wait_value32(void* stream, std::uint64_t device_ptr, std::uint32_t value) = 0;
};

// The HIP device with PCI bus id `pci` ("0000:c6:00.0"), selected on the calling
// thread. Library search: STRIX_NPU_HIP_LIB (a path), then a libamdhip64 already
// mapped in the process, then the dynamic loader's `libamdhip64.so`.
std::unique_ptr<Gpu> open_hip_for_pci(const std::string& pci);

}  // namespace strix::npu
