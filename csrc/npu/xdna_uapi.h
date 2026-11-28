// SPDX-License-Identifier: GPL-3.0-only
// The amdxdna DRM UAPI as this runtime uses it.
//
// The kernel's own header is included when the build host has it. Hosts without
// it (linux-libc-dev older than 6.14) get the declarations below, which mirror
// include/uapi/drm/amdxdna_accel.h of Linux 7.4 (GPL-2.0 WITH Linux-syscall-note:
// a UAPI header may be used by any program).
//
// SET_STATE and the power mode are newer than the first amdxdna header, so they
// are always declared here under strix names and checked against the kernel
// header when that has them.
#pragma once

#include <cstddef>
#include <cstdint>

#if __has_include(<drm/drm.h>)
#include <drm/drm.h>
#else
#include <libdrm/drm.h>
#endif

#if __has_include(<drm/amdxdna_accel.h>)
#include <drm/amdxdna_accel.h>
#else
extern "C" {
enum amdxdna_drm_ioctl_id {
  DRM_AMDXDNA_CREATE_HWCTX,
  DRM_AMDXDNA_DESTROY_HWCTX,
  DRM_AMDXDNA_CONFIG_HWCTX,
  DRM_AMDXDNA_CREATE_BO,
  DRM_AMDXDNA_GET_BO_INFO,
  DRM_AMDXDNA_SYNC_BO,
  DRM_AMDXDNA_EXEC_CMD,
  DRM_AMDXDNA_GET_INFO,
  DRM_AMDXDNA_SET_STATE,
};
struct amdxdna_qos_info {
  __u32 gops;
  __u32 fps;
  __u32 dma_bandwidth;
  __u32 latency;
  __u32 frame_exec_time;
  __u32 priority;
};
struct amdxdna_drm_create_hwctx {
  __u64 ext;
  __u64 ext_flags;
  __u64 qos_p;
  __u32 umq_bo;
  __u32 log_buf_bo;
  __u32 max_opc;
  __u32 num_tiles;
  __u32 mem_size;
  __u32 umq_doorbell;
  __u32 handle;
  __u32 syncobj_handle;
};
struct amdxdna_drm_destroy_hwctx {
  __u32 handle;
  __u32 pad;
};
struct amdxdna_cu_config {
  __u32 cu_bo;
  __u8 cu_func;
  __u8 pad[3];
};
struct amdxdna_hwctx_param_config_cu {
  __u16 num_cus;
  __u16 pad[3];
  struct amdxdna_cu_config cu_configs[];
};
enum amdxdna_drm_config_hwctx_param {
  DRM_AMDXDNA_HWCTX_CONFIG_CU,
};
struct amdxdna_drm_config_hwctx {
  __u32 handle;
  __u32 param_type;
  __u64 param_val;
  __u32 param_val_size;
  __u32 pad;
};
enum amdxdna_bo_type {
  AMDXDNA_BO_INVALID = 0,
  AMDXDNA_BO_SHMEM,
  AMDXDNA_BO_DEV_HEAP,
  AMDXDNA_BO_DEV,
  AMDXDNA_BO_CMD,
};
struct amdxdna_drm_va_entry {
  __u64 vaddr;
  __u64 len;
};
struct amdxdna_drm_va_tbl {
  __s32 dmabuf_fd;
  __u32 num_entries;
  struct amdxdna_drm_va_entry va_entries[];
};
struct amdxdna_drm_create_bo {
  __u64 flags;
  __u64 vaddr;
  __u64 size;
  __u32 type;
  __u32 handle;
};
struct amdxdna_drm_get_bo_info {
  __u64 ext;
  __u64 ext_flags;
  __u32 handle;
  __u32 pad;
  __u64 map_offset;
  __u64 vaddr;
  __u64 xdna_addr;
};
enum amdxdna_cmd_type {
  AMDXDNA_CMD_SUBMIT_EXEC_BUF = 0,
};
struct amdxdna_drm_exec_cmd {
  __u64 ext;
  __u64 ext_flags;
  __u32 hwctx;
  __u32 type;
  __u64 cmd_handles;
  __u64 args;
  __u32 cmd_count;
  __u32 arg_count;
  __u64 seq;
};
struct amdxdna_drm_query_aie_version {
  __u32 major;
  __u32 minor;
};
struct amdxdna_drm_query_aie_tile_metadata {
  __u16 row_count;
  __u16 row_start;
  __u16 dma_channel_count;
  __u16 lock_count;
  __u16 event_reg_count;
  __u16 pad[3];
};
struct amdxdna_drm_query_aie_metadata {
  __u32 col_size;
  __u16 cols;
  __u16 rows;
  struct amdxdna_drm_query_aie_version version;
  struct amdxdna_drm_query_aie_tile_metadata core;
  struct amdxdna_drm_query_aie_tile_metadata mem;
  struct amdxdna_drm_query_aie_tile_metadata shim;
};
struct amdxdna_drm_query_clock {
  __u8 name[16];
  __u32 freq_mhz;
  __u32 pad;
};
struct amdxdna_drm_query_clock_metadata {
  struct amdxdna_drm_query_clock mp_npu_clock;
  struct amdxdna_drm_query_clock h_clock;
};
struct amdxdna_drm_query_firmware_version {
  __u32 major;
  __u32 minor;
  __u32 patch;
  __u32 build;
};
enum amdxdna_drm_get_param {
  DRM_AMDXDNA_QUERY_AIE_STATUS,
  DRM_AMDXDNA_QUERY_AIE_METADATA,
  DRM_AMDXDNA_QUERY_AIE_VERSION,
  DRM_AMDXDNA_QUERY_CLOCK_METADATA,
  DRM_AMDXDNA_QUERY_SENSORS,
  DRM_AMDXDNA_QUERY_HW_CONTEXTS,
  DRM_AMDXDNA_QUERY_FIRMWARE_VERSION = 8,
};
struct amdxdna_drm_get_info {
  __u32 param;
  __u32 buffer_size;
  __u64 buffer;
};
}  // extern "C"

#define DRM_IOCTL_AMDXDNA_CREATE_HWCTX \
  DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_CREATE_HWCTX, struct amdxdna_drm_create_hwctx)
#define DRM_IOCTL_AMDXDNA_DESTROY_HWCTX \
  DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_DESTROY_HWCTX, struct amdxdna_drm_destroy_hwctx)
#define DRM_IOCTL_AMDXDNA_CONFIG_HWCTX \
  DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_CONFIG_HWCTX, struct amdxdna_drm_config_hwctx)
#define DRM_IOCTL_AMDXDNA_CREATE_BO \
  DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_CREATE_BO, struct amdxdna_drm_create_bo)
#define DRM_IOCTL_AMDXDNA_GET_BO_INFO \
  DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_GET_BO_INFO, struct amdxdna_drm_get_bo_info)
#define DRM_IOCTL_AMDXDNA_EXEC_CMD \
  DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_EXEC_CMD, struct amdxdna_drm_exec_cmd)
#define DRM_IOCTL_AMDXDNA_GET_INFO \
  DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_GET_INFO, struct amdxdna_drm_get_info)
#endif  // __has_include(<drm/amdxdna_accel.h>)

namespace strix::npu::uapi {

// enum amdxdna_drm_ioctl_id / amdxdna_drm_get_param / amdxdna_drm_set_param.
inline constexpr unsigned kIoctlSetState = 8;
inline constexpr std::uint32_t kGetPowerMode = 9;
inline constexpr std::uint32_t kSetPowerMode = 0;

// struct amdxdna_drm_set_state.
struct SetState {
  std::uint32_t param;
  std::uint32_t buffer_size;
  std::uint64_t buffer;
};
// struct amdxdna_drm_set_power_mode / amdxdna_drm_get_power_mode.
struct PowerModeArg {
  std::uint8_t power_mode;
  std::uint8_t pad[7];
};
static_assert(sizeof(SetState) == 16 && sizeof(PowerModeArg) == 8);

inline constexpr unsigned long kIoctlSetStateRequest =
    DRM_IOWR(DRM_COMMAND_BASE + kIoctlSetState, SetState);
#ifdef DRM_IOCTL_AMDXDNA_SET_STATE
static_assert(kIoctlSetStateRequest == DRM_IOCTL_AMDXDNA_SET_STATE);
static_assert(kGetPowerMode == DRM_AMDXDNA_GET_POWER_MODE);
static_assert(kSetPowerMode == DRM_AMDXDNA_SET_POWER_MODE);
#endif

// AMDXDNA_QOS_*_PRIORITY (amdxdna_qos_info.priority).
inline constexpr std::uint32_t kQosRealtime = 0x100;
inline constexpr std::uint32_t kQosHigh = 0x180;
inline constexpr std::uint32_t kQosNormal = 0x200;
inline constexpr std::uint32_t kQosLow = 0x280;

// AMDXDNA_INVALID_ADDR: a BO without an NPU address of its own.
inline constexpr std::uint64_t kInvalidAddr = ~std::uint64_t{0};

static_assert(sizeof(amdxdna_drm_create_hwctx) == 56);
static_assert(sizeof(amdxdna_drm_config_hwctx) == 24);
static_assert(sizeof(amdxdna_hwctx_param_config_cu) + sizeof(amdxdna_cu_config) == 16);
static_assert(sizeof(amdxdna_drm_create_bo) == 32);
static_assert(sizeof(amdxdna_drm_get_bo_info) == 48);
static_assert(sizeof(amdxdna_drm_exec_cmd) == 56);
static_assert(sizeof(amdxdna_drm_get_info) == 16);
static_assert(sizeof(drm_syncobj_timeline_wait) == 48);

}  // namespace strix::npu::uapi
