// SPDX-License-Identifier: GPL-3.0-only
#include "xdna.h"

#include <optional>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

#if defined(__x86_64__)
#include <emmintrin.h>
#endif

#include "xdna_uapi.h"

namespace strix::npu {

void fail(const std::string& message) { throw Error(message); }

namespace {

std::string errno_text(const char* what, int err) {
  return std::string(what) + ": " + std::strerror(err) + " (errno " + std::to_string(err) + ")";
}

struct RealSys final : Sys {
  int open(const char* path, int flags) override { return ::open(path, flags); }
  int close(int fd) override { return ::close(fd); }
  int ioctl(int fd, unsigned long request, void* arg) override {
    int rc;
    do {
      rc = ::ioctl(fd, request, arg);
    } while (rc < 0 && (errno == EINTR || errno == EAGAIN));
    return rc;
  }
  void* mmap(void* addr, std::size_t len, int prot, int flags, int fd, off_t off) override {
    return ::mmap(addr, len, prot, flags, fd, off);
  }
  int munmap(void* addr, std::size_t len) override { return ::munmap(addr, len); }
  int madvise(void* addr, std::size_t len, int advice) override {
    return ::madvise(addr, len, advice);
  }
  bool process_status(std::string* text) override {
    std::ifstream f("/proc/self/status");
    if (!f) return false;
    std::ostringstream s;
    s << f.rdbuf();
    *text = s.str();
    return true;
  }
  int get_memlock(std::uint64_t* soft, std::uint64_t* hard) override {
    struct rlimit r {};
    if (::getrlimit(RLIMIT_MEMLOCK, &r) != 0) return -1;
    *soft = r.rlim_cur;
    *hard = r.rlim_max;
    return 0;
  }
  int set_memlock(std::uint64_t soft, std::uint64_t hard) override {
    struct rlimit r {};
    r.rlim_cur = soft;
    r.rlim_max = hard;
    return ::setrlimit(RLIMIT_MEMLOCK, &r);
  }
};

void write_words(const Bo& bo, std::span<const std::uint32_t> words) {
  if (words.size() * 4 > bo.size()) fail("command packet larger than its BO");
  std::memcpy(bo.host(), words.data(), words.size() * 4);
  flush_cache(bo.host(), words.size() * 4);
}

void read_words(const Bo& bo, std::span<std::uint32_t> words) {
  flush_cache(bo.host(), words.size() * 4);
  std::memcpy(words.data(), bo.host(), words.size() * 4);
}

}  // namespace

Sys& real_sys() {
  static RealSys sys;
  return sys;
}

std::uint64_t monotonic_ns() {
  struct timespec ts {};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<std::uint64_t>(ts.tv_sec) * 1'000'000'000ull +
         static_cast<std::uint64_t>(ts.tv_nsec);
}

void flush_cache(const void* p, std::size_t len) {
#if defined(__x86_64__)
  if (len == 0) return;
  const auto begin = reinterpret_cast<std::uintptr_t>(p) & ~std::uintptr_t{63};
  const auto end = reinterpret_cast<std::uintptr_t>(p) + len;
  _mm_mfence();
  for (std::uintptr_t a = begin; a < end; a += 64) _mm_clflush(reinterpret_cast<const void*>(a));
  _mm_mfence();
#else
  (void)p;
  (void)len;
#endif
}

// ---- Packets ----------------------------------------------------------------

StartCuWords encode_start_cu(std::uint64_t stream_addr, std::uint32_t stream_bytes,
                             std::span<const std::uint64_t> args, std::uint32_t cu_index) {
  if (args.size() > kMaxCommandArgs) fail("START_CU takes at most five buffer arguments");
  if (cu_index > 31) fail("CU index above 31");
  StartCuWords w{};
  w[0] = ert::header(ert::kStateNew, static_cast<std::uint32_t>(w.size() - 1), ert::kStartCu);
  w[1] = std::uint32_t{1} << cu_index;
  w[2] = ert::kOpTransaction;
  w[4] = static_cast<std::uint32_t>(stream_addr);
  w[5] = static_cast<std::uint32_t>(stream_addr >> 32);
  w[6] = stream_bytes;
  for (std::size_t i = 0; i < args.size(); ++i) {
    w[7 + 2 * i] = static_cast<std::uint32_t>(args[i]);
    w[8 + 2 * i] = static_cast<std::uint32_t>(args[i] >> 32);
  }
  return w;
}

std::vector<std::uint32_t> encode_chain(std::span<const std::uint32_t> command_handles) {
  const std::size_t n = command_handles.size();
  if (n == 0 || n > kMaxChainCommands)
    fail("a command chain takes 1.." + std::to_string(kMaxChainCommands) + " commands, got " +
         std::to_string(n));
  const std::size_t count = 6 + 2 * n;  // struct amdxdna_cmd_chain with n u64 handles
  std::vector<std::uint32_t> w(count + 1, 0);
  w[0] = ert::header(ert::kStateNew, static_cast<std::uint32_t>(count), ert::kCmdChain);
  w[1] = static_cast<std::uint32_t>(n);
  for (std::size_t i = 0; i < n; ++i) w[7 + 2 * i] = command_handles[i];
  return w;
}

std::vector<std::uint32_t> unique_handles(std::span<const std::uint32_t> handles) {
  std::vector<std::uint32_t> out;
  for (std::uint32_t h : handles) {
    bool seen = false;
    for (std::uint32_t o : out) seen |= o == h;
    if (!seen) out.push_back(h);
  }
  return out;
}

const char* power_mode_name(PowerMode mode) {
  switch (mode) {
    case PowerMode::Default: return "default";
    case PowerMode::Low: return "low";
    case PowerMode::Medium: return "medium";
    case PowerMode::High: return "high";
    case PowerMode::Turbo: return "turbo";
  }
  return "?";
}

// ---- Bo ----------------------------------------------------------------------

Bo::Bo(Bo&& o) noexcept
    : dev_(o.dev_), handle_(o.handle_), xdna_(o.xdna_), host_(o.host_), size_(o.size_),
      mapped_(o.mapped_) {
  o.dev_ = nullptr;
  o.handle_ = 0;
  o.host_ = nullptr;
  o.size_ = 0;
  o.mapped_ = false;
}

Bo& Bo::operator=(Bo&& o) noexcept {
  if (this != &o) {
    reset();
    dev_ = std::exchange(o.dev_, nullptr);
    handle_ = std::exchange(o.handle_, 0);
    xdna_ = o.xdna_;
    host_ = std::exchange(o.host_, nullptr);
    size_ = std::exchange(o.size_, 0);
    mapped_ = std::exchange(o.mapped_, false);
  }
  return *this;
}

Bo::~Bo() { reset(); }

void Bo::reset() noexcept {
  if (!dev_) return;
  if (mapped_) dev_->sys_.munmap(host_, size_);
  if (handle_) dev_->close_handle(handle_);
  dev_ = nullptr;
  handle_ = 0;
}

std::uint64_t Bo::dev_addr() const {
  return xdna_ != uapi::kInvalidAddr ? xdna_ : reinterpret_cast<std::uint64_t>(host_);
}

// ---- Device ------------------------------------------------------------------

Device::Device(Sys& sys, const char* path) : sys_(sys) {
  fd_ = sys_.open(path, O_RDWR | O_CLOEXEC);
  if (fd_ < 0) fail(errno_text((std::string("open ") + path).c_str(), errno));
}

Device::~Device() {
  if (heap_host_) {
    sys_.munmap(heap_host_, heap_len_);
    close_handle(heap_handle_);
  }
  if (fd_ >= 0) sys_.close(fd_);
}

void Device::call(unsigned long request, void* arg, const char* what) {
  if (sys_.ioctl(fd_, request, arg) < 0) fail(errno_text(what, errno));
}

void Device::close_handle(std::uint32_t handle) noexcept {
  drm_gem_close c{};
  c.handle = handle;
  sys_.ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &c);
}

void Device::get_info(std::uint32_t param, void* buffer, std::uint32_t size, const char* what) {
  amdxdna_drm_get_info gi{};
  gi.param = param;
  gi.buffer_size = size;
  gi.buffer = reinterpret_cast<std::uint64_t>(buffer);
  call(DRM_IOCTL_AMDXDNA_GET_INFO, &gi, what);
}

AieMetadata Device::aie_metadata() {
  amdxdna_drm_query_aie_metadata m{};
  get_info(DRM_AMDXDNA_QUERY_AIE_METADATA, &m, sizeof(m), "amdxdna GET_INFO aie metadata");
  auto tile = [](const amdxdna_drm_query_aie_tile_metadata& t) {
    return TileMetadata{t.row_count, t.row_start, t.dma_channel_count, t.lock_count,
                        t.event_reg_count};
  };
  AieMetadata out;
  out.col_size = m.col_size;
  out.cols = m.cols;
  out.rows = m.rows;
  out.version_major = m.version.major;
  out.version_minor = m.version.minor;
  out.core = tile(m.core);
  out.mem = tile(m.mem);
  out.shim = tile(m.shim);
  return out;
}

FirmwareVersion Device::firmware_version() {
  amdxdna_drm_query_firmware_version v{};
  get_info(DRM_AMDXDNA_QUERY_FIRMWARE_VERSION, &v, sizeof(v), "amdxdna GET_INFO firmware version");
  return {v.major, v.minor, v.patch, v.build};
}

std::array<ClockInfo, 2> Device::clocks() {
  amdxdna_drm_query_clock_metadata m{};
  get_info(DRM_AMDXDNA_QUERY_CLOCK_METADATA, &m, sizeof(m), "amdxdna GET_INFO clocks");
  auto one = [](const amdxdna_drm_query_clock& c) {
    const char* name = reinterpret_cast<const char*>(c.name);
    return ClockInfo{std::string(name, strnlen(name, sizeof(c.name))), c.freq_mhz};
  };
  return {one(m.mp_npu_clock), one(m.h_clock)};
}

PowerMode Device::power_mode() {
  uapi::PowerModeArg arg{};
  get_info(uapi::kGetPowerMode, &arg, sizeof(arg), "amdxdna GET_INFO power mode");
  return static_cast<PowerMode>(arg.power_mode);
}

void Device::set_power_mode(PowerMode mode) {
  uapi::PowerModeArg arg{};
  arg.power_mode = static_cast<std::uint8_t>(mode);
  uapi::SetState st{};
  st.param = uapi::kSetPowerMode;
  st.buffer_size = sizeof(arg);
  st.buffer = reinterpret_cast<std::uint64_t>(&arg);
  call(uapi::kIoctlSetStateRequest, &st,
       (std::string("amdxdna SET_STATE power mode ") + power_mode_name(mode)).c_str());
}

void Device::map_heap(std::size_t len) {
  if (heap_host_) fail("device heap mapped twice");
  amdxdna_drm_create_bo cb{};
  cb.size = len;
  cb.type = AMDXDNA_BO_DEV_HEAP;
  call(DRM_IOCTL_AMDXDNA_CREATE_BO, &cb, "amdxdna CREATE_BO dev heap");
  amdxdna_drm_get_bo_info gi{};
  gi.handle = cb.handle;
  if (sys_.ioctl(fd_, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &gi) < 0) {
    const int err = errno;
    close_handle(cb.handle);
    fail(errno_text("amdxdna GET_BO_INFO dev heap", err));
  }
  // The heap is mapped at a multiple of 64 MiB: reserve len + 64 MiB of address
  // space, map the BO over the aligned part and give the rest back.
  const std::size_t align = std::size_t{64} << 20;
  void* reserve =
      sys_.mmap(nullptr, len + align, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (reserve == MAP_FAILED) {
    const int err = errno;
    close_handle(cb.handle);
    fail(errno_text("reserve device heap address space", err));
  }
  const auto base = reinterpret_cast<std::uintptr_t>(reserve);
  const std::uintptr_t aligned = (base + align - 1) & ~(align - 1);
  void* host = sys_.mmap(reinterpret_cast<void*>(aligned), len, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_FIXED, fd_, static_cast<off_t>(gi.map_offset));
  if (host == MAP_FAILED) {
    const int err = errno;
    sys_.munmap(reserve, len + align);
    close_handle(cb.handle);
    fail(errno_text("mmap device heap", err));
  }
  if (aligned > base) sys_.munmap(reserve, aligned - base);
  const std::size_t tail = base + align - aligned;
  if (tail) sys_.munmap(reinterpret_cast<void*>(aligned + len), tail);
  heap_host_ = static_cast<std::uint8_t*>(host);
  heap_xdna_ = gi.xdna_addr;
  heap_len_ = len;
  heap_handle_ = cb.handle;
}

Bo Device::dev_bo(std::span<const std::uint8_t> src) {
  if (!heap_host_) fail("DEV BO before the device heap");
  if (src.empty()) fail("empty DEV BO");
  amdxdna_drm_create_bo cb{};
  cb.size = src.size();
  cb.type = AMDXDNA_BO_DEV;
  call(DRM_IOCTL_AMDXDNA_CREATE_BO, &cb, "amdxdna CREATE_BO dev");
  Bo bo;
  bo.dev_ = this;
  bo.handle_ = cb.handle;
  bo.size_ = src.size();
  amdxdna_drm_get_bo_info gi{};
  gi.handle = cb.handle;
  call(DRM_IOCTL_AMDXDNA_GET_BO_INFO, &gi, "amdxdna GET_BO_INFO dev");
  if (gi.xdna_addr < heap_xdna_ || gi.xdna_addr - heap_xdna_ + src.size() > heap_len_)
    fail("DEV BO outside the device heap");
  bo.xdna_ = gi.xdna_addr;
  bo.host_ = heap_host_ + (gi.xdna_addr - heap_xdna_);
  std::memcpy(bo.host_, src.data(), src.size());
  bo.flush();
  return bo;
}

Bo Device::mapped_bo(std::size_t len, std::uint32_t type, const char* what) {
  amdxdna_drm_create_bo cb{};
  cb.size = len;
  cb.type = type;
  call(DRM_IOCTL_AMDXDNA_CREATE_BO, &cb, what);
  Bo bo;
  bo.dev_ = this;
  bo.handle_ = cb.handle;
  bo.size_ = len;
  amdxdna_drm_get_bo_info gi{};
  gi.handle = cb.handle;
  call(DRM_IOCTL_AMDXDNA_GET_BO_INFO, &gi, "amdxdna GET_BO_INFO");
  void* host = sys_.mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd_,
                         static_cast<off_t>(gi.map_offset));
  if (host == MAP_FAILED) fail(errno_text("mmap BO", errno));
  bo.host_ = static_cast<std::uint8_t*>(host);
  bo.mapped_ = true;
  bo.xdna_ = gi.xdna_addr;
  return bo;
}

Bo Device::shmem_bo(std::size_t len) {
  Bo bo = mapped_bo(len, AMDXDNA_BO_SHMEM, "amdxdna CREATE_BO shmem");
  std::memset(bo.host(), 0, len);
  bo.flush();
  return bo;
}

Bo Device::cmd_bo(std::size_t len) { return mapped_bo(len, AMDXDNA_BO_CMD, "amdxdna CREATE_BO cmd"); }

Bo Device::userptr_bo(void* ptr, std::size_t len) {
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  if (!ptr || len == 0 || addr % 4096 != 0 || len % 4096 != 0)
    fail("userptr BO needs a non-empty page-aligned range");
  // struct amdxdna_drm_va_tbl with one amdxdna_drm_va_entry.
  struct {
    std::int32_t dmabuf_fd;
    std::uint32_t num_entries;
    std::uint64_t vaddr;
    std::uint64_t len;
  } va{};
  static_assert(sizeof(va) == sizeof(amdxdna_drm_va_tbl) + sizeof(amdxdna_drm_va_entry));
  va.dmabuf_fd = -1;
  va.num_entries = 1;
  va.vaddr = addr;
  va.len = len;
  amdxdna_drm_create_bo cb{};
  cb.vaddr = reinterpret_cast<std::uint64_t>(&va);
  cb.size = len;
  cb.type = AMDXDNA_BO_SHMEM;
  call(DRM_IOCTL_AMDXDNA_CREATE_BO, &cb, "amdxdna CREATE_BO userptr");
  Bo bo;
  bo.dev_ = this;
  bo.handle_ = cb.handle;
  bo.size_ = len;
  bo.host_ = static_cast<std::uint8_t*>(ptr);
  amdxdna_drm_get_bo_info gi{};
  gi.handle = cb.handle;
  call(DRM_IOCTL_AMDXDNA_GET_BO_INFO, &gi, "amdxdna GET_BO_INFO userptr");
  bo.xdna_ = gi.xdna_addr;
  return bo;
}

// ---- HwCtx -------------------------------------------------------------------

HwCtx::HwCtx(Device& dev, std::uint32_t num_tiles, std::uint32_t max_opc, const Qos& qos)
    : dev_(dev) {
  amdxdna_qos_info q{};
  q.gops = qos.gops;
  q.fps = qos.fps;
  q.dma_bandwidth = qos.dma_bandwidth;
  q.latency = qos.latency;
  q.frame_exec_time = qos.frame_exec_time;
  q.priority = qos.priority;
  amdxdna_drm_create_hwctx c{};
  c.qos_p = reinterpret_cast<std::uint64_t>(&q);
  c.max_opc = max_opc;
  c.num_tiles = num_tiles;
  dev_.call(DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &c, "amdxdna CREATE_HWCTX");
  handle_ = c.handle;
  syncobj_ = c.syncobj_handle;
}

HwCtx::~HwCtx() {
  drm_syncobj_destroy s{};
  s.handle = syncobj_;
  dev_.sys_.ioctl(dev_.fd_, DRM_IOCTL_SYNCOBJ_DESTROY, &s);
  amdxdna_drm_destroy_hwctx d{};
  d.handle = handle_;
  dev_.sys_.ioctl(dev_.fd_, DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, &d);
}

void HwCtx::config_cu(const Bo& pdi, std::uint8_t cu_func) {
  // struct amdxdna_hwctx_param_config_cu with one amdxdna_cu_config.
  struct {
    std::uint16_t num_cus;
    std::uint16_t pad[3];
    std::uint32_t cu_bo;
    std::uint8_t cu_func;
    std::uint8_t pad2[3];
  } param{};
  static_assert(sizeof(param) ==
                sizeof(amdxdna_hwctx_param_config_cu) + sizeof(amdxdna_cu_config));
  param.num_cus = 1;
  param.cu_bo = pdi.handle();
  param.cu_func = cu_func;
  amdxdna_drm_config_hwctx c{};
  c.handle = handle_;
  c.param_type = DRM_AMDXDNA_HWCTX_CONFIG_CU;
  c.param_val = reinterpret_cast<std::uint64_t>(&param);
  c.param_val_size = sizeof(param);
  dev_.call(DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &c, "amdxdna CONFIG_HWCTX cu");
}

std::uint64_t HwCtx::submit(const Bo& cmd, std::span<const std::uint32_t> arg_handles) {
  amdxdna_drm_exec_cmd ec{};
  ec.hwctx = handle_;
  ec.type = AMDXDNA_CMD_SUBMIT_EXEC_BUF;
  ec.cmd_handles = cmd.handle();
  ec.args = reinterpret_cast<std::uint64_t>(arg_handles.data());
  ec.cmd_count = 1;
  ec.arg_count = static_cast<std::uint32_t>(arg_handles.size());
  dev_.call(DRM_IOCTL_AMDXDNA_EXEC_CMD, &ec, "amdxdna EXEC_CMD");
  return ec.seq;
}

bool HwCtx::wait(std::uint64_t seq, std::uint64_t timeout_ns) {
  std::uint32_t handle = syncobj_;
  std::uint64_t point = seq;
  drm_syncobj_timeline_wait w{};
  w.handles = reinterpret_cast<std::uint64_t>(&handle);
  w.points = reinterpret_cast<std::uint64_t>(&point);
  w.timeout_nsec = static_cast<std::int64_t>(monotonic_ns() + timeout_ns);  // absolute
  w.count_handles = 1;
  w.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
  if (dev_.sys_.ioctl(dev_.fd_, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &w) == 0) return true;
  if (errno == ETIME) return false;
  fail(errno_text("DRM SYNCOBJ_TIMELINE_WAIT", errno));
}

// ---- Command / Chain ---------------------------------------------------------

Command::Command(Device& dev) : cmd_(dev.cmd_bo()) {}

Command::Command(Device& dev, const Bo& stream, std::span<const ArgRef> args) : Command(dev) {
  update(stream, args);
}

void Command::update(const Bo& stream, std::span<const ArgRef> args) {
  if (!cmd_) fail("command BO is not allocated");
  if (args.size() > kMaxCommandArgs) fail("START_CU takes at most five buffer arguments");
  if (!stream) fail("command stream BO is empty");
  if (stream.size() > 0xFFFFFFFFull) fail("transaction stream above 4 GiB");
  std::array<std::uint64_t, kMaxCommandArgs> addrs{};
  std::vector<std::uint32_t> handles;
  handles.reserve(1 + args.size());
  handles.push_back(stream.handle());
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (!args[i].bo || !*args[i].bo) fail("command argument BO is empty");
    const Bo& bo = *args[i].bo;
    if (args[i].offset > bo.size()) fail("command argument offset outside its BO");
    addrs[i] = bo.dev_addr() + args[i].offset;
    handles.push_back(bo.handle());
  }
  const StartCuWords w =
      encode_start_cu(stream.xdna_addr(), static_cast<std::uint32_t>(stream.size()),
                      std::span<const std::uint64_t>(addrs.data(), args.size()));
  write_words(cmd_, w);
  handles_ = std::move(handles);
}

StartCuWords Command::words() const {
  StartCuWords w{};
  read_words(cmd_, w);
  return w;
}

Chain::Chain(Device& dev) : cmd_(dev.cmd_bo()) {}

Chain::Chain(Device& dev, std::span<const Command* const> commands) : Chain(dev) {
  update(commands);
}

void Chain::update(std::span<const Command* const> commands) {
  if (!cmd_) fail("chain BO is not allocated");
  if (commands.empty() || commands.size() > kMaxChainCommands)
    fail("a command chain takes 1.." + std::to_string(kMaxChainCommands) + " commands, got " +
         std::to_string(commands.size()));
  std::vector<std::uint32_t> cmd_handles, all;
  cmd_handles.reserve(commands.size());
  for (const Command* c : commands) {
    if (!c || !c->bo()) fail("null or empty command in chain");
    cmd_handles.push_back(c->bo().handle());
    all.insert(all.end(), c->handles().begin(), c->handles().end());
  }
  const std::vector<std::uint32_t> w = encode_chain(cmd_handles);
  write_words(cmd_, w);
  handles_ = unique_handles(all);
  count_ = commands.size();
}

std::uint32_t Chain::state() const {
  std::uint32_t w = 0;
  read_words(cmd_, std::span<std::uint32_t>(&w, 1));
  return w & 0xF;
}

std::uint32_t Chain::error_index() const {
  std::array<std::uint32_t, 4> w{};
  read_words(cmd_, w);
  return w[3];
}

std::vector<std::uint32_t> Chain::words() const {
  std::vector<std::uint32_t> w(7 + 2 * count_);
  read_words(cmd_, w);
  return w;
}

// ---- RLIMIT_MEMLOCK ----------------------------------------------------------

namespace {
// The text after "<key>:" on its own line of /proc/self/status, trimmed.
std::optional<std::string> status_value(const std::string& status, const std::string& key) {
  std::size_t line = 0;
  while (line < status.size()) {
    const std::size_t end = std::min(status.find('\n', line), status.size());
    if (status.compare(line, key.size() + 1, key + ":") == 0) {
      const std::size_t v = status.find_first_not_of(" \t", line + key.size() + 1);
      return v < end ? status.substr(v, end - v) : std::string();
    }
    line = end + 1;
  }
  return std::nullopt;
}
}  // namespace

void ensure_pin_headroom(Sys& sys, std::size_t need) {
  std::string status;
  if (!sys.process_status(&status)) fail("/proc/self/status is not readable");
  // With CAP_IPC_LOCK (bit 14 of CapEff) the kernel does not limit pinning.
  const auto caps = status_value(status, "CapEff");
  if (!caps) fail("/proc/self/status has no CapEff line");
  if ((std::strtoull(caps->c_str(), nullptr, 16) >> 14) & 1) return;
  // Otherwise pinned pages (VmPin, in kB) count against RLIMIT_MEMLOCK.
  const auto vm_pin = status_value(status, "VmPin");
  if (!vm_pin) fail("/proc/self/status has no VmPin line");
  const std::uint64_t total = std::strtoull(vm_pin->c_str(), nullptr, 10) * 1024 + need;
  std::uint64_t soft = 0, hard = 0;
  if (sys.get_memlock(&soft, &hard) != 0) fail(errno_text("reading RLIMIT_MEMLOCK", errno));
  if (total <= soft) return;
  if (total > hard)
    fail("the NPU arenas need " + std::to_string(need) + " B pinned (" + std::to_string(total) +
         " B with what the process already pins) but RLIMIT_MEMLOCK's hard limit is " + std::to_string(hard) +
         " B; run with an unlimited memlock limit (ulimits memlock -1)");
  if (sys.set_memlock(total, hard) != 0) fail(errno_text("raising RLIMIT_MEMLOCK", errno));
  std::fprintf(stderr, "strix-npu: memlock soft limit %llu B -> %llu B\n", static_cast<unsigned long long>(soft),
               static_cast<unsigned long long>(total));
}

}  // namespace strix::npu
