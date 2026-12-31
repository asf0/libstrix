// SPDX-License-Identifier: GPL-3.0-only
// RAII layer over the in-tree amdxdna driver (XDNA2 / AIE2P NPU): device, 64 MiB
// device heap, hardware contexts, buffer objects, START_CU commands, command
// chains, submission and completion. DRM ioctls and libc only.
//
// Lifecycle: Device -> map_heap -> (set_power_mode) -> HwCtx -> config_cu(PDI)
// -> BOs -> Command / Chain -> submit -> wait -> destroy the contexts before the
// BOs they ran on.
//
// Every system call goes through `Sys`, so the host tests run this code against
// a fake driver (csrc/npu/tests/fake.h).
#pragma once

#include <sys/types.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::npu {

// Every failure in csrc/npu is this exception; c_api.cpp turns it into -1 and
// strix_npu_last_error.
struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};
[[noreturn]] void fail(const std::string& message);

// The system-call seam.
struct Sys {
  virtual ~Sys() = default;
  // open/close/ioctl/mmap/munmap/madvise as libc: -1 (MAP_FAILED) and errno.
  virtual int open(const char* path, int flags) = 0;
  virtual int close(int fd) = 0;
  virtual int ioctl(int fd, unsigned long request, void* arg) = 0;
  virtual void* mmap(void* addr, std::size_t len, int prot, int flags, int fd, off_t off) = 0;
  virtual int munmap(void* addr, std::size_t len) = 0;
  virtual int madvise(void* addr, std::size_t len, int advice) = 0;
  // /proc/self/status, for CapEff and VmPin. False when it cannot be read.
  virtual bool process_status(std::string* text) = 0;
  // RLIMIT_MEMLOCK in bytes (RLIM_INFINITY is ~0).
  virtual int get_memlock(std::uint64_t* soft, std::uint64_t* hard) = 0;
  virtual int set_memlock(std::uint64_t soft, std::uint64_t hard) = 0;
};
Sys& real_sys();

// CLOCK_MONOTONIC in nanoseconds (the clock DRM syncobj deadlines use).
std::uint64_t monotonic_ns();

// Writes back and evicts the CPU cache lines of a range (mfence, clflush per
// line, mfence).
void flush_cache(const void* p, std::size_t len);

// ---- Command packets -------------------------------------------------------
// Header word of struct amdxdna_cmd (drivers/accel/amdxdna/amdxdna_ctx.h):
// state [3:0], extra CU masks [11:10], payload word count [22:12], opcode
// [27:23]. Bits [31:28] carry XRT's command type, which the driver ignores.
namespace ert {
inline constexpr std::uint32_t kStartCu = 0;
inline constexpr std::uint32_t kCmdChain = 19;
inline constexpr std::uint32_t kTypeCu = 3;
inline constexpr std::uint32_t kStateNew = 1;
inline constexpr std::uint32_t kStateCompleted = 4;
inline constexpr std::uint32_t kStateError = 5;
inline constexpr std::uint32_t kStateAbort = 6;
inline constexpr std::uint32_t kStateTimeout = 8;
// Transaction-stream opcode, the first payload word the firmware reads.
inline constexpr std::uint32_t kOpTransaction = 3;
constexpr std::uint32_t header(std::uint32_t state, std::uint32_t count, std::uint32_t opcode) {
  return (state & 0xF) | ((count & 0x7FF) << 12) | ((opcode & 0x1F) << 23) | (kTypeCu << 28);
}
}  // namespace ert

// START_CU arguments: at most five buffer addresses.
inline constexpr std::size_t kMaxCommandArgs = 5;
// A START_CU packet: header + 16 words.
//   [1]      CU mask (bit of the CU index)
//   [2..3]   opcode, u64: 3 = run a transaction stream
//   [4..5]   device address of the stream, u64
//   [6]      stream size in bytes
//   [7..16]  five buffer addresses, u64 each, zero when unused
// The driver strips the CU mask and hands words 2..16 to the firmware as they
// are (aie2_message.c: fill_npu_cf / init_exec_cu_req).
using StartCuWords = std::array<std::uint32_t, 17>;
StartCuWords encode_start_cu(std::uint64_t stream_addr, std::uint32_t stream_bytes,
                             std::span<const std::uint64_t> args, std::uint32_t cu_index = 0);

// A chain slot in the driver's 4 KiB chain buffer is struct cmd_chain_slot_npu
// (52 bytes, packed) plus the command's payload (15 words here), so one chain
// carries at most 4096 / 112 = 36 START_CU commands.
inline constexpr std::size_t kMaxChainCommands = 4096 / (52 + 15 * 4);
// A CMD_CHAIN packet over `command_handles` (CMD BO handles, in run order):
// header, then struct amdxdna_cmd_chain: command_count, submit_index,
// error_index, reserved[3], u64 data[count]. The driver writes error_index.
std::vector<std::uint32_t> encode_chain(std::span<const std::uint32_t> command_handles);

// `handles` without repeats, first occurrence order (EXEC_CMD's args array: the
// BOs the driver holds for the job).
std::vector<std::uint32_t> unique_handles(std::span<const std::uint32_t> handles);

// ---- Device ----------------------------------------------------------------
// enum amdxdna_power_mode_type.
enum class PowerMode : std::uint8_t { Default = 0, Low = 1, Medium = 2, High = 3, Turbo = 4 };
const char* power_mode_name(PowerMode mode);

struct TileMetadata {
  std::uint16_t row_count = 0, row_start = 0, dma_channel_count = 0, lock_count = 0,
                event_reg_count = 0;
};
struct AieMetadata {
  std::uint32_t col_size = 0;
  std::uint16_t cols = 0, rows = 0;
  std::uint32_t version_major = 0, version_minor = 0;
  TileMetadata core, mem, shim;
};
struct FirmwareVersion {
  std::uint32_t major = 0, minor = 0, patch = 0, build = 0;
};
struct ClockInfo {
  std::string name;
  std::uint32_t mhz = 0;
};

class Device;

// A buffer object. Move-only; closing the GEM handle (and unmapping what this
// object mapped) on destruction.
class Bo {
 public:
  Bo() = default;
  Bo(Bo&& other) noexcept;
  Bo& operator=(Bo&& other) noexcept;
  Bo(const Bo&) = delete;
  Bo& operator=(const Bo&) = delete;
  ~Bo();

  std::uint32_t handle() const { return handle_; }
  // NPU address the driver assigned, or uapi::kInvalidAddr.
  std::uint64_t xdna_addr() const { return xdna_; }
  // CPU view: inside the heap mapping (DEV), its own mapping (SHMEM, CMD) or the
  // caller's pages (userptr).
  std::uint8_t* host() const { return host_; }
  std::size_t size() const { return size_; }
  // The address a transaction stream's buffer patch needs: the NPU address when
  // the driver gave one, else the host address (the NPU reaches SHMEM and
  // userptr BOs through the process address space, SVA).
  std::uint64_t dev_addr() const;
  void flush() const { flush_cache(host_, size_); }
  explicit operator bool() const { return handle_ != 0; }

 private:
  friend class Device;
  void reset() noexcept;
  Device* dev_ = nullptr;
  std::uint32_t handle_ = 0;
  std::uint64_t xdna_ = ~std::uint64_t{0};
  std::uint8_t* host_ = nullptr;
  std::size_t size_ = 0;
  bool mapped_ = false;
};

class Device {
 public:
  static constexpr const char* kDefaultPath = "/dev/accel/accel0";
  explicit Device(Sys& sys = real_sys(), const char* path = kDefaultPath);
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device();

  Sys& sys() const { return sys_; }
  int fd() const { return fd_; }

  // DRM_AMDXDNA_GET_INFO queries.
  AieMetadata aie_metadata();
  FirmwareVersion firmware_version();
  std::array<ClockInfo, 2> clocks();  // MP-NPU clock, H clock
  PowerMode power_mode();
  // DRM_AMDXDNA_SET_STATE. Root only; TURBO is refused while any hardware context
  // exists on the device (aie2_pm_set_mode), so call it before HwCtx.
  void set_power_mode(PowerMode mode);

  // Maps the DEV_HEAP BO (on a 64 MiB boundary of the address space); the
  // driver places DEV BOs inside it, and contexts need it first.
  void map_heap(std::size_t len = std::size_t{64} << 20);
  // DEV BO holding a copy of `src` (PDI, transaction stream).
  Bo dev_bo(std::span<const std::uint8_t> src);
  // Zero-filled host-shared BO.
  Bo shmem_bo(std::size_t len);
  // Command BO (one page).
  Bo cmd_bo(std::size_t len = 4096);
  // BO over caller-owned pages (page-aligned `ptr` and `len`), through a one
  // entry amdxdna_drm_va_tbl. The driver pins the pages (FOLL_LONGTERM) and
  // counts them against RLIMIT_MEMLOCK; see ensure_pin_headroom. The pages must
  // stay mapped while the BO lives. `host()` is `ptr`; nothing is mapped.
  Bo userptr_bo(void* ptr, std::size_t len);

 private:
  friend class Bo;
  friend class HwCtx;
  void call(unsigned long request, void* arg, const char* what);
  void get_info(std::uint32_t param, void* buffer, std::uint32_t size, const char* what);
  Bo mapped_bo(std::size_t len, std::uint32_t type, const char* what);
  void close_handle(std::uint32_t handle) noexcept;

  Sys& sys_;
  int fd_ = -1;
  std::uint8_t* heap_host_ = nullptr;
  std::uint64_t heap_xdna_ = 0;
  std::size_t heap_len_ = 0;
  std::uint32_t heap_handle_ = 0;
};

// struct amdxdna_qos_info. All zero is what the driver treats as "no request":
// the highest DPM level and, with a preempting firmware, high priority.
struct Qos {
  std::uint32_t gops = 0, fps = 0, dma_bandwidth = 0, latency = 0, frame_exec_time = 0;
  // 0 or uapi::kQos* (0x100 realtime, 0x180 high, 0x200 normal, 0x280 low).
  std::uint32_t priority = 0;
};

// A hardware context: AIE columns the driver assigns, configured from one PDI
// (its compute unit 0).
class HwCtx {
 public:
  // `num_tiles` = columns x core rows asked of the driver's column solver.
  HwCtx(Device& dev, std::uint32_t num_tiles, std::uint32_t max_opc, const Qos& qos = {});
  HwCtx(const HwCtx&) = delete;
  HwCtx& operator=(const HwCtx&) = delete;
  ~HwCtx();

  std::uint32_t handle() const { return handle_; }
  // CONFIG_HWCTX: compute unit 0 of the context runs the PDI in this DEV BO.
  void config_cu(const Bo& pdi, std::uint8_t cu_func = 0);
  // DRM_AMDXDNA_EXEC_CMD of one command BO (START_CU or CMD_CHAIN) with the BOs
  // it uses. Returns the timeline point of its completion.
  std::uint64_t submit(const Bo& cmd, std::span<const std::uint32_t> arg_handles);
  // Waits up to `timeout_ns` for timeline point `seq`. False on timeout.
  bool wait(std::uint64_t seq, std::uint64_t timeout_ns);

 private:
  Device& dev_;
  std::uint32_t handle_ = 0;
  std::uint32_t syncobj_ = 0;
};

// One buffer argument of a command: `offset` bytes into `bo`.
struct ArgRef {
  const Bo* bo = nullptr;
  std::uint64_t offset = 0;
};

// A START_CU command written into its own CMD BO (either once or updated in place).
class Command {
 public:
  explicit Command(Device& dev);
  Command(Device& dev, const Bo& stream, std::span<const ArgRef> args);
  void update(const Bo& stream, std::span<const ArgRef> args);
  const Bo& bo() const { return cmd_; }
  // Stream BO, then argument BOs: what a submission must hold.
  const std::vector<std::uint32_t>& handles() const { return handles_; }
  StartCuWords words() const;

 private:
  Bo cmd_;
  std::vector<std::uint32_t> handles_;
};

// A CMD_CHAIN over prepared commands, in its own CMD BO (either once or updated in place).
class Chain {
 public:
  explicit Chain(Device& dev);
  Chain(Device& dev, std::span<const Command* const> commands);
  void update(std::span<const Command* const> commands);
  const Bo& bo() const { return cmd_; }
  const std::vector<std::uint32_t>& handles() const { return handles_; }
  std::size_t size() const { return count_; }
  // ERT state of the last run (the driver sets NEW before it dispatches).
  std::uint32_t state() const;
  // Index of the failed command after a failed run.
  std::uint32_t error_index() const;
  std::vector<std::uint32_t> words() const;

 private:
  Bo cmd_;
  std::vector<std::uint32_t> handles_;
  std::size_t count_ = 0;
};

// Before the driver pins `need` bytes of userptr pages: with CAP_IPC_LOCK there
// is no limit; else the soft RLIMIT_MEMLOCK is raised to what the process pins
// (VmPin) plus `need` if the hard limit permits it, and otherwise this throws.
void ensure_pin_headroom(Sys& sys, std::size_t need);

}  // namespace strix::npu
