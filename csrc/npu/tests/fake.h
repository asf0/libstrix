// SPDX-License-Identifier: GPL-3.0-only
// Stand-ins for the amdxdna driver (FakeSys) and the HIP runtime (FakeGpu), so
// the runtime can be exercised on a host without either device. The fake driver
// decodes the same ioctl requests the kernel does, hands out handles and
// addresses, keeps what was submitted and completes chains on demand.
#pragma once

#include <sys/mman.h>
#include <time.h>

#include <atomic>
#include <cerrno>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <algorithm>
#include <vector>

#include "../hip.h"
#include "../xdna.h"
#include "../xdna_uapi.h"

namespace strix::npu::test {

struct FakeBo {
  std::uint32_t type = 0;
  std::uint64_t size = 0;
  std::uint64_t xdna = uapi::kInvalidAddr;
  std::uint8_t* host = nullptr;  // where the runtime mapped it (or the user pages)
  bool userptr = false;
  bool closed = false;
};

struct FakeCtx {
  std::uint32_t syncobj = 0;
  amdxdna_qos_info qos{};
  std::uint32_t num_tiles = 0, max_opc = 0;
  std::uint32_t cu_bo = 0;
  std::uint64_t next_seq = 1;
  bool destroyed = false;
};

struct FakeSubmission {
  std::uint32_t ctx = 0;
  std::uint64_t seq = 0;
  std::uint32_t cmd = 0;
  std::vector<std::uint32_t> args;
  std::vector<std::uint32_t> words;  // the command BO at submission
  bool done = false;
};

class FakeSys final : public Sys {
 public:
  static constexpr int kFd = 4242;
  static constexpr std::uint64_t kHeapXdna = 0x4000000;

  // ---- knobs ----
  std::atomic<bool> hold{false};        // chains do not complete while set
  std::atomic<std::uint32_t> end_state{ert::kStateCompleted};
  std::set<std::size_t> error_at;       // submissions (by index) that end in ERROR (lock `mu`)
  int set_state_errno = 0;              // SET_STATE fails with this
  std::string status = "CapEff:\t0000000000004000\nVmPin:\t       0 kB\n";
  std::uint64_t memlock_soft = ~0ull, memlock_hard = ~0ull;
  std::atomic<int> fw_queries{0};       // DRM_AMDXDNA_QUERY_FIRMWARE_VERSION calls

  // ---- observations (lock `mu` when the relay may be running) ----
  std::mutex mu;
  bool opened = false, closed = false;
  std::map<std::uint32_t, FakeBo> bos;
  std::map<std::uint32_t, FakeCtx> ctxs;
  std::vector<FakeSubmission> submissions;
  std::vector<std::uint8_t> power_modes;  // every SET_STATE power mode
  std::uint8_t power_mode = 0;
  std::size_t max_outstanding = 0;        // most chains submitted and not complete
  std::uint64_t memlock_set = 0;

  std::size_t live_bos() {
    std::lock_guard lock(mu);
    std::size_t n = 0;
    for (auto& [h, bo] : bos) n += !bo.closed;
    return n;
  }
  std::size_t live_ctxs() {
    std::lock_guard lock(mu);
    std::size_t n = 0;
    for (auto& [h, c] : ctxs) n += !c.destroyed;
    return n;
  }
  std::size_t submitted() {
    std::lock_guard lock(mu);
    return submissions.size();
  }
  FakeSubmission submission(std::size_t i) {
    std::lock_guard lock(mu);
    return submissions.at(i);
  }

  // ---- Sys ----
  int open(const char*, int) override {
    opened = true;
    return kFd;
  }
  int close(int) override {
    closed = true;
    return 0;
  }
  void* mmap(void* addr, std::size_t len, int prot, int flags, int fd, off_t off) override {
    if (fd != kFd) return ::mmap(addr, len, prot, flags, fd, off);
    // A BO mapping: anonymous memory in its place.
    int f = MAP_PRIVATE | MAP_ANONYMOUS | (flags & MAP_FIXED);
    void* p = ::mmap(addr, len, prot, f, -1, 0);
    if (p == MAP_FAILED) return p;
    std::lock_guard lock(mu);
    auto it = bos.find(static_cast<std::uint32_t>(static_cast<std::uint64_t>(off) >> 32));
    if (it == bos.end()) {
      ::munmap(p, len);
      errno = EINVAL;
      return MAP_FAILED;
    }
    it->second.host = static_cast<std::uint8_t*>(p);
    return p;
  }
  int munmap(void* addr, std::size_t len) override { return ::munmap(addr, len); }
  int madvise(void* addr, std::size_t len, int advice) override {
    return ::madvise(addr, len, advice);
  }
  bool process_status(std::string* text) override {
    *text = status;
    return true;
  }
  int get_memlock(std::uint64_t* soft, std::uint64_t* hard) override {
    *soft = memlock_soft;
    *hard = memlock_hard;
    return 0;
  }
  int set_memlock(std::uint64_t soft, std::uint64_t) override {
    memlock_set = soft;
    memlock_soft = soft;
    return 0;
  }

  int ioctl(int fd, unsigned long request, void* arg) override {
    if (fd != kFd) return err(EBADF);
    switch (request) {
      case DRM_IOCTL_AMDXDNA_GET_INFO: return get_info(*static_cast<amdxdna_drm_get_info*>(arg));
      case uapi::kIoctlSetStateRequest: return set_state(*static_cast<uapi::SetState*>(arg));
      case DRM_IOCTL_AMDXDNA_CREATE_BO: return create_bo(*static_cast<amdxdna_drm_create_bo*>(arg));
      case DRM_IOCTL_AMDXDNA_GET_BO_INFO: {
        auto& a = *static_cast<amdxdna_drm_get_bo_info*>(arg);
        std::lock_guard lock(mu);
        auto it = bos.find(a.handle);
        if (it == bos.end() || it->second.closed) return err(ENOENT);
        a.map_offset = std::uint64_t{a.handle} << 32;
        a.vaddr = 0;
        a.xdna_addr = it->second.xdna;
        return 0;
      }
      case DRM_IOCTL_GEM_CLOSE: {
        std::lock_guard lock(mu);
        auto it = bos.find(static_cast<drm_gem_close*>(arg)->handle);
        if (it == bos.end() || it->second.closed) return err(EINVAL);
        it->second.closed = true;
        return 0;
      }
      case DRM_IOCTL_AMDXDNA_CREATE_HWCTX: {
        auto& a = *static_cast<amdxdna_drm_create_hwctx*>(arg);
        std::lock_guard lock(mu);
        FakeCtx c;
        std::memcpy(&c.qos, reinterpret_cast<void*>(a.qos_p), sizeof(c.qos));
        c.num_tiles = a.num_tiles;
        c.max_opc = a.max_opc;
        a.handle = next_ctx_++;
        a.syncobj_handle = c.syncobj = 7000 + a.handle;
        ctxs[a.handle] = c;
        return 0;
      }
      case DRM_IOCTL_AMDXDNA_DESTROY_HWCTX: {
        std::lock_guard lock(mu);
        auto it = ctxs.find(static_cast<amdxdna_drm_destroy_hwctx*>(arg)->handle);
        if (it == ctxs.end() || it->second.destroyed) return err(EINVAL);
        // A context must go before the BOs its commands use.
        it->second.destroyed = true;
        return 0;
      }
      case DRM_IOCTL_SYNCOBJ_DESTROY: return 0;
      case DRM_IOCTL_AMDXDNA_CONFIG_HWCTX: {
        auto& a = *static_cast<amdxdna_drm_config_hwctx*>(arg);
        std::lock_guard lock(mu);
        auto it = ctxs.find(a.handle);
        if (it == ctxs.end() || a.param_type != DRM_AMDXDNA_HWCTX_CONFIG_CU ||
            a.param_val_size != 16)
          return err(EINVAL);
        const auto* p = reinterpret_cast<const std::uint8_t*>(a.param_val);
        std::uint16_t num = 0;
        std::memcpy(&num, p, 2);
        std::memcpy(&it->second.cu_bo, p + 8, 4);
        return num == 1 ? 0 : err(EINVAL);
      }
      case DRM_IOCTL_AMDXDNA_EXEC_CMD: return exec(*static_cast<amdxdna_drm_exec_cmd*>(arg));
      case DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT: return wait(*static_cast<drm_syncobj_timeline_wait*>(arg));
      default: return err(ENOTTY);
    }
  }

 private:
  static int err(int e) {
    errno = e;
    return -1;
  }

  int get_info(amdxdna_drm_get_info& a) {
    void* out = reinterpret_cast<void*>(a.buffer);
    if (a.param == DRM_AMDXDNA_QUERY_AIE_METADATA) {
      amdxdna_drm_query_aie_metadata m{};
      m.cols = 8;
      m.rows = 6;
      m.core.row_count = 4;
      m.core.row_start = 2;
      m.version.major = 4;
      std::memcpy(out, &m, std::min<std::size_t>(a.buffer_size, sizeof(m)));
      return 0;
    }
    if (a.param == DRM_AMDXDNA_QUERY_FIRMWARE_VERSION) {
      ++fw_queries;
      amdxdna_drm_query_firmware_version v{1, 2, 3, 4};
      std::memcpy(out, &v, std::min<std::size_t>(a.buffer_size, sizeof(v)));
      return 0;
    }
    if (a.param == DRM_AMDXDNA_QUERY_CLOCK_METADATA) {
      amdxdna_drm_query_clock_metadata c{};
      std::strcpy(reinterpret_cast<char*>(c.mp_npu_clock.name), "MP-NPU Clock");
      c.mp_npu_clock.freq_mhz = 800;
      std::strcpy(reinterpret_cast<char*>(c.h_clock.name), "H Clock");
      c.h_clock.freq_mhz = 1810;
      std::memcpy(out, &c, std::min<std::size_t>(a.buffer_size, sizeof(c)));
      return 0;
    }
    if (a.param == uapi::kGetPowerMode) {
      uapi::PowerModeArg m{};
      m.power_mode = power_mode;
      std::memcpy(out, &m, std::min<std::size_t>(a.buffer_size, sizeof(m)));
      return 0;
    }
    return err(EOPNOTSUPP);
  }

  int set_state(uapi::SetState& a) {
    if (set_state_errno) return err(set_state_errno);
    if (a.param != uapi::kSetPowerMode || a.buffer_size != sizeof(uapi::PowerModeArg))
      return err(EINVAL);
    uapi::PowerModeArg m{};
    std::memcpy(&m, reinterpret_cast<void*>(a.buffer), sizeof(m));
    std::lock_guard lock(mu);
    if (m.power_mode == power_mode) return 0;
    if (m.power_mode == 4) {  // turbo: the driver refuses it with a live context
      for (auto& [h, c] : ctxs)
        if (!c.destroyed) return err(EINVAL);
    }
    power_mode = m.power_mode;
    power_modes.push_back(m.power_mode);
    return 0;
  }

  int create_bo(amdxdna_drm_create_bo& a) {
    std::lock_guard lock(mu);
    FakeBo bo;
    bo.type = a.type;
    bo.size = a.size;
    switch (a.type) {
      case AMDXDNA_BO_DEV_HEAP:
        if (a.size % (std::uint64_t{64} << 20)) return err(EINVAL);
        bo.xdna = kHeapXdna;
        heap_size_ = a.size;
        break;
      case AMDXDNA_BO_DEV:
        if (!heap_size_ || heap_used_ + a.size > heap_size_) return err(ENOMEM);
        bo.xdna = kHeapXdna + heap_used_;
        heap_used_ += (a.size + 4095) / 4096 * 4096;
        break;
      case AMDXDNA_BO_SHMEM:
        if (a.vaddr) {
          struct {
            std::int32_t fd;
            std::uint32_t n;
            std::uint64_t vaddr, len;
          } va;
          std::memcpy(&va, reinterpret_cast<void*>(a.vaddr), sizeof(va));
          if (va.fd != -1 || va.n != 1 || va.vaddr % 4096 || va.len % 4096 || va.len != a.size)
            return err(EINVAL);
          bo.userptr = true;
          bo.host = reinterpret_cast<std::uint8_t*>(va.vaddr);
        }
        break;
      case AMDXDNA_BO_CMD: break;
      default: return err(EINVAL);
    }
    a.handle = next_bo_++;
    bos[a.handle] = bo;
    return 0;
  }

  int exec(amdxdna_drm_exec_cmd& a) {
    std::lock_guard lock(mu);
    auto ctx = ctxs.find(a.hwctx);
    if (ctx == ctxs.end() || ctx->second.destroyed || a.cmd_count != 1 ||
        a.type != AMDXDNA_CMD_SUBMIT_EXEC_BUF)
      return err(EINVAL);
    auto cmd = bos.find(static_cast<std::uint32_t>(a.cmd_handles));
    if (cmd == bos.end() || cmd->second.type != AMDXDNA_BO_CMD || !cmd->second.host)
      return err(ENOENT);
    FakeSubmission s;
    s.ctx = a.hwctx;
    s.cmd = static_cast<std::uint32_t>(a.cmd_handles);
    s.args.assign(reinterpret_cast<const std::uint32_t*>(a.args),
                  reinterpret_cast<const std::uint32_t*>(a.args) + a.arg_count);
    for (std::uint32_t h : s.args)
      if (!bos.count(h) || bos[h].closed) return err(ENOENT);
    std::uint32_t header = 0;
    std::memcpy(&header, cmd->second.host, 4);
    s.words.resize(1 + ((header >> 12) & 0x7FF));
    std::memcpy(s.words.data(), cmd->second.host, s.words.size() * 4);
    s.seq = a.seq = ctx->second.next_seq++;
    submissions.push_back(s);
    std::size_t outstanding = 0;
    for (auto& x : submissions) outstanding += !x.done;
    max_outstanding = std::max(max_outstanding, outstanding);
    return 0;
  }

  int wait(drm_syncobj_timeline_wait& a) {
    const std::uint32_t syncobj = *reinterpret_cast<const std::uint32_t*>(a.handles);
    const std::uint64_t point = *reinterpret_cast<const std::uint64_t*>(a.points);
    for (;;) {
      {
        std::lock_guard lock(mu);
        FakeSubmission* s = nullptr;
        for (auto& x : submissions)
          if (ctxs[x.ctx].syncobj == syncobj && x.seq == point) s = &x;
        if (!s) return err(EINVAL);
        // In order: a chain completes after the ones submitted before it on
        // other contexts. On the same syncobj, waiting for timeline point
        // `point` completes all submissions up to `point` in order.
        bool blocked_by_other = false;
        for (auto& x : submissions)
          if (&x < s && !x.done && ctxs[x.ctx].syncobj != syncobj) blocked_by_other = true;
        if (s->done) return 0;
        if (!hold && !blocked_by_other) {
          for (auto& x : submissions) {
            if (&x > s) break;
            if (x.done || ctxs[x.ctx].syncobj != syncobj) continue;
            x.done = true;
            std::uint32_t header = 0;
            std::uint8_t* host = bos[x.cmd].host;
            std::memcpy(&header, host, 4);
            const std::uint32_t state =
                error_at.count(static_cast<std::size_t>(&x - submissions.data())) ? ert::kStateError
                                                                                   : end_state.load();
            header = (header & ~0xFu) | state;
            std::memcpy(host, &header, 4);
            if (state != ert::kStateCompleted) {
              const std::uint32_t index = 2;
              std::memcpy(host + 12, &index, 4);
            }
          }
          return 0;
        }
      }
      if (static_cast<std::int64_t>(monotonic_ns()) >= a.timeout_nsec) return err(ETIME);
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }

  std::uint32_t next_bo_ = 1;
  std::uint32_t next_ctx_ = 1;
  std::uint64_t heap_size_ = 0, heap_used_ = 0;
};

// HIP stand-in. Events complete when recorded unless `hold_events` is set; the
// calls are logged in order.
class FakeGpu final : public Gpu {
 public:
  static constexpr std::uint64_t kDeviceBias = 0x100000000000ull;
  struct Ev {
    std::atomic<bool> done{false};
    int id = 0;
  };
  std::atomic<bool> hold_events{false};
  std::mutex mu;
  std::vector<std::string> log;
  std::map<void*, std::size_t> registered;
  std::atomic<int> selects{0}, synchronizes{0}, queries{0};
  int live_events = 0;

  void note(std::string s) {
    std::lock_guard lock(mu);
    log.push_back(std::move(s));
  }
  std::vector<std::string> take_log() {
    std::lock_guard lock(mu);
    return std::exchange(log, {});
  }
  // Completes every recorded event.
  void release_events() {
    hold_events = false;
    std::lock_guard lock(mu);
    for (Ev* e : events_) e->done = e->done.load() || recorded_.count(e);
  }

  void select_device() override { ++selects; }
  std::uint64_t host_register(void* host, std::size_t len) override {
    std::lock_guard lock(mu);
    registered[host] = len;
    return reinterpret_cast<std::uint64_t>(host) + kDeviceBias;
  }
  void host_unregister(void* host) override {
    std::lock_guard lock(mu);
    registered.erase(host);
  }
  void* event_create() override {
    std::lock_guard lock(mu);
    Ev* e = new Ev;
    e->id = next_id_++;
    events_.push_back(e);
    ++live_events;
    return e;
  }
  void event_destroy(void*) override {
    std::lock_guard lock(mu);
    --live_events;
  }
  void event_record(void* event, void* stream) override {
    Ev* e = static_cast<Ev*>(event);
    {
      std::lock_guard lock(mu);
      recorded_[e] = true;
    }
    e->done = !hold_events;
    note("record e" + std::to_string(e->id) + " s" + std::to_string(reinterpret_cast<std::uintptr_t>(stream)));
  }
  bool event_query(void* event) override {
    ++queries;
    return static_cast<Ev*>(event)->done;
  }
  void event_synchronize(void* event) override {
    ++synchronizes;
    while (!static_cast<Ev*>(event)->done) std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  void stream_wait_event(void* stream, void* event) override {
    note("wait_event e" + std::to_string(static_cast<Ev*>(event)->id) + " s" +
         std::to_string(reinterpret_cast<std::uintptr_t>(stream)));
  }
  void stream_wait_value32(void* stream, std::uint64_t ptr, std::uint32_t value) override {
    last_wait_ptr = ptr;
    note("wait_value " + std::to_string(value) + " s" +
         std::to_string(reinterpret_cast<std::uintptr_t>(stream)));
  }
  std::uint64_t last_wait_ptr = 0;

 private:
  std::vector<Ev*> events_;  // kept for the life of the test
  std::map<Ev*, bool> recorded_;
  int next_id_ = 0;
};

}  // namespace strix::npu::test
