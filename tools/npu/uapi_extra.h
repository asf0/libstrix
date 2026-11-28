// SPDX-License-Identifier: GPL-3.0-only
// The parts of the amdxdna UAPI (Linux 7.4, include/uapi/drm/amdxdna_accel.h)
// that the bring-up tools use and csrc/npu/xdna_uapi.h does not declare: the
// remaining GET_INFO queries and DRM_AMDXDNA_GET_ARRAY. Declared under our own
// names and checked against the kernel header when the build host has one.
#pragma once

#include <cstdint>

#include "xdna_uapi.h"

namespace npu_tools::uapi {

// enum amdxdna_drm_get_param.
inline constexpr std::uint32_t kQueryAieStatus = 0;
inline constexpr std::uint32_t kQueryAieMetadata = 1;
inline constexpr std::uint32_t kQueryAieVersion = 2;
inline constexpr std::uint32_t kQueryClockMetadata = 3;
inline constexpr std::uint32_t kQuerySensors = 4;
inline constexpr std::uint32_t kQueryHwContexts = 5;
inline constexpr std::uint32_t kQueryFirmwareVersion = 8;
inline constexpr std::uint32_t kGetPowerMode = 9;
inline constexpr std::uint32_t kQueryTelemetry = 10;
inline constexpr std::uint32_t kGetForcePreemptState = 11;
inline constexpr std::uint32_t kQueryResourceInfo = 12;
inline constexpr std::uint32_t kGetFrameBoundaryPreemptState = 13;

struct AieStatus {  // amdxdna_drm_query_aie_status
  std::uint64_t buffer;
  std::uint32_t buffer_size;
  std::uint32_t cols_filled;
};
struct AieVersion {  // amdxdna_drm_query_aie_version
  std::uint32_t major, minor;
};
struct Sensor {  // amdxdna_drm_query_sensor
  std::uint8_t label[64];
  std::uint32_t input, max, average, highest;
  std::uint8_t status[64];
  std::uint8_t units[16];
  std::int8_t unitm;
  std::uint8_t type;
  std::uint8_t pad[6];
};
struct QueryHwctx {  // amdxdna_drm_query_hwctx (GET_INFO, the older list)
  std::uint32_t context_id, start_col, num_col, pad;
  std::int64_t pid;
  std::uint64_t command_submissions, command_completions, migrations, preemptions, errors;
};
struct ResourceInfo {  // amdxdna_drm_get_resource_info
  std::uint64_t npu_clk_max, npu_tops_max, npu_task_max, npu_tops_curr, npu_task_curr;
};
struct AttributeState {  // amdxdna_drm_attribute_state
  std::uint8_t state;
  std::uint8_t pad[7];
};
struct TelemetryHeader {  // amdxdna_drm_query_telemetry_header, then u32 map[]
  std::uint32_t major, minor, type, map_num_elements;
};
struct HwctxEntry {  // amdxdna_drm_hwctx_entry (GET_ARRAY)
  std::uint32_t context_id, start_col, num_col, hwctx_id;
  std::int64_t pid;
  std::uint64_t command_submissions, command_completions, migrations, preemptions, errors,
      priority, heap_usage, suspensions;
  std::uint32_t state, pasid, gops, fps, dma_bandwidth, latency, frame_exec_time, txn_op_idx,
      ctx_pc, fatal_error_type, fatal_error_exception_type, fatal_error_exception_pc,
      fatal_error_app_module, pad;
};
struct GetArray {  // amdxdna_drm_get_array
  std::uint32_t param, element_size, num_element, pad;
  std::uint64_t buffer;
};
inline constexpr std::uint32_t kHwContextAll = 0;  // DRM_AMDXDNA_HW_CONTEXT_ALL
inline constexpr unsigned kIoctlGetArray = 10;     // DRM_AMDXDNA_GET_ARRAY
inline constexpr unsigned long kIoctlGetArrayRequest =
    DRM_IOWR(DRM_COMMAND_BASE + kIoctlGetArray, GetArray);

static_assert(sizeof(AieStatus) == 16 && sizeof(Sensor) == 168 && sizeof(QueryHwctx) == 64);
static_assert(sizeof(ResourceInfo) == 40 && sizeof(HwctxEntry) == 144 && sizeof(GetArray) == 24);

#ifdef DRM_IOCTL_AMDXDNA_GET_ARRAY
static_assert(kIoctlGetArrayRequest == DRM_IOCTL_AMDXDNA_GET_ARRAY);
static_assert(sizeof(HwctxEntry) == sizeof(amdxdna_drm_hwctx_entry));
static_assert(sizeof(Sensor) == sizeof(amdxdna_drm_query_sensor));
static_assert(sizeof(QueryHwctx) == sizeof(amdxdna_drm_query_hwctx));
static_assert(sizeof(ResourceInfo) == sizeof(amdxdna_drm_get_resource_info));
static_assert(kQueryTelemetry == DRM_AMDXDNA_QUERY_TELEMETRY);
static_assert(kQueryResourceInfo == DRM_AMDXDNA_QUERY_RESOURCE_INFO);
static_assert(kGetFrameBoundaryPreemptState == DRM_AMDXDNA_GET_FRAME_BOUNDARY_PREEMPT_STATE);
static_assert(kHwContextAll == DRM_AMDXDNA_HW_CONTEXT_ALL);
#endif

}  // namespace npu_tools::uapi
