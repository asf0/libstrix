// SPDX-License-Identifier: GPL-3.0-only
#include "sim.h"

#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>
#include <vector>

#include "aie/txn.h"
#include "uapi_extra.h"

namespace npu_tools {

namespace npu = strix::npu;
namespace aie = strix::npu::aie;

namespace {
int err(int e) {
  errno = e;
  return -1;
}
// Copies `value` into a GET_INFO buffer of `size` bytes.
template <class T>
int answer(amdxdna_drm_get_info& a, const T& value) {
  std::memcpy(reinterpret_cast<void*>(a.buffer), &value,
              std::min<std::size_t>(a.buffer_size, sizeof(value)));
  return 0;
}
}  // namespace

SimSys::SimSys(std::string fault) : fault_(std::move(fault)) {
  static const char* const known[] = {"",         "hang-wait", "hang-config", "cmd-error",
                                      "exec-eio", "no-write",  "corrupt",     "other-context"};
  bool ok = false;
  for (const char* k : known) ok |= fault_ == k;
  if (!ok) throw std::invalid_argument("unknown --fake-fault '" + fault_ + "'");
  if (fault_ == "hang-wait") fake.hold = true;
  if (fault_ == "cmd-error") fake.end_state = npu::ert::kStateError;
}

int SimSys::open(const char* path, int flags) {
  opened_path = path;
  return fake.open(path, flags);
}

int SimSys::ioctl(int fd, unsigned long request, void* arg) {
  if (fd != npu::test::FakeSys::kFd) return err(EBADF);
  switch (request) {
    case DRM_IOCTL_AMDXDNA_GET_INFO: return get_info(arg);
    case uapi::kIoctlGetArrayRequest: return get_array(arg);
    case DRM_IOCTL_AMDXDNA_CONFIG_HWCTX:
      if (fault_ == "hang-config")
        for (;;) std::this_thread::sleep_for(std::chrono::seconds(1));
      break;
    case DRM_IOCTL_AMDXDNA_EXEC_CMD: return exec(arg);
    default: break;
  }
  return fake.ioctl(fd, request, arg);
}

int SimSys::get_info(void* arg) {
  auto& a = *static_cast<amdxdna_drm_get_info*>(arg);
  switch (a.param) {
    case uapi::kQueryAieVersion: return answer(a, uapi::AieVersion{4, 0});
    case uapi::kQueryResourceInfo: return answer(a, uapi::ResourceInfo{1810, 50, 32, 0, 0});
    case uapi::kGetForcePreemptState:
    case uapi::kGetFrameBoundaryPreemptState: return answer(a, uapi::AttributeState{});
    case uapi::kQuerySensors: {
      uapi::Sensor s{};
      std::strcpy(reinterpret_cast<char*>(s.label), "Total Power");
      std::strcpy(reinterpret_cast<char*>(s.units), "mW");
      s.input = 1234;
      answer(a, s);
      a.buffer_size = sizeof(s);
      return 0;
    }
    case uapi::kQueryHwContexts: {
      std::lock_guard lock(fake.mu);
      std::size_t used = 0;
      for (auto& [handle, c] : fake.ctxs) {
        if (c.destroyed) continue;
        if (used + sizeof(uapi::QueryHwctx) > a.buffer_size) return err(ENOSPC);
        uapi::QueryHwctx q{};
        q.context_id = handle;
        q.num_col = c.num_tiles / 4;
        q.pid = ::getpid();
        std::memcpy(reinterpret_cast<std::uint8_t*>(a.buffer) + used, &q, sizeof(q));
        used += sizeof(q);
      }
      a.buffer_size = static_cast<std::uint32_t>(used);
      return 0;
    }
    case uapi::kQueryTelemetry: {
      if (a.buffer_size < sizeof(uapi::TelemetryHeader) + 16) return err(ENOSPC);
      uapi::TelemetryHeader h{1, 0, 0, 4};
      std::memcpy(reinterpret_cast<void*>(a.buffer), &h, sizeof(h));
      const std::uint32_t map[4] = {1, 2, 3, 4};
      std::memcpy(reinterpret_cast<std::uint8_t*>(a.buffer) + sizeof(h), map, sizeof(map));
      a.buffer_size = sizeof(h) + sizeof(map);
      return 0;
    }
    case uapi::kQueryAieStatus: {
      if (a.buffer_size < sizeof(uapi::AieStatus)) return err(EINVAL);
      uapi::AieStatus s{};
      std::memcpy(&s, reinterpret_cast<void*>(a.buffer), sizeof(s));
      std::memset(reinterpret_cast<void*>(s.buffer), 0x5A, s.buffer_size);
      s.cols_filled = 0xFF;
      std::memcpy(reinterpret_cast<void*>(a.buffer), &s, sizeof(s));
      return 0;
    }
    default: return fake.ioctl(npu::test::FakeSys::kFd, DRM_IOCTL_AMDXDNA_GET_INFO, arg);
  }
}

int SimSys::get_array(void* arg) {
  auto& a = *static_cast<uapi::GetArray*>(arg);
  if (a.param != uapi::kHwContextAll) return err(EINVAL);
  std::vector<uapi::HwctxEntry> entries;
  {
    std::lock_guard lock(fake.mu);
    for (auto& [handle, c] : fake.ctxs) {
      if (c.destroyed) continue;
      uapi::HwctxEntry e{};
      e.context_id = e.hwctx_id = handle;
      e.num_col = c.num_tiles / 4;
      e.pid = ::getpid();
      e.priority = c.qos.priority;
      for (const auto& s : fake.submissions) {
        if (s.ctx != handle) continue;
        ++e.command_submissions;
        e.command_completions += s.done;
      }
      entries.push_back(e);
    }
  }
  if (fault_ == "other-context") {
    uapi::HwctxEntry e{};
    e.context_id = 99;
    e.num_col = 8;
    e.pid = 1;
    entries.push_back(e);
  }
  const std::size_t n = std::min<std::size_t>(entries.size(), a.num_element);
  const std::size_t each = std::min<std::size_t>(a.element_size, sizeof(uapi::HwctxEntry));
  for (std::size_t i = 0; i < n; ++i)
    std::memcpy(reinterpret_cast<std::uint8_t*>(a.buffer) + i * a.element_size, &entries[i], each);
  a.num_element = static_cast<std::uint32_t>(n);
  a.element_size = static_cast<std::uint32_t>(each);
  return 0;
}

int SimSys::exec(void* arg) {
  if (fault_ == "exec-eio") return err(EIO);
  const int rc = fake.ioctl(npu::test::FakeSys::kFd, DRM_IOCTL_AMDXDNA_EXEC_CMD, arg);
  if (rc != 0 || fault_ == "no-write" || fault_ == "hang-wait" || fault_ == "cmd-error") return rc;
  const auto& ec = *static_cast<amdxdna_drm_exec_cmd*>(arg);

  // The START_CU packets of the submission, in run order.
  std::vector<Cmd> cmds;
  {
    std::lock_guard lock(fake.mu);
    const std::uint8_t* heap = nullptr;
    for (auto& [handle, bo] : fake.bos)
      if (bo.type == AMDXDNA_BO_DEV_HEAP && !bo.closed) heap = bo.host;
    auto words_of = [&](std::uint32_t handle, std::size_t count) {
      std::vector<std::uint32_t> w(count);
      std::memcpy(w.data(), fake.bos.at(handle).host, count * 4);
      return w;
    };
    auto start_cu = [&](std::uint32_t handle) {
      const std::vector<std::uint32_t> w = words_of(handle, 17);
      Cmd c;
      const std::uint64_t addr = w[4] | (std::uint64_t{w[5]} << 32);
      if (!heap || addr < npu::test::FakeSys::kHeapXdna)
        throw std::runtime_error("sim: transaction stream outside the device heap");
      c.stream = heap + (addr - npu::test::FakeSys::kHeapXdna);
      c.stream_bytes = w[6];
      for (std::size_t i = 0; i < 5; ++i) c.args[i] = w[7 + 2 * i] | (std::uint64_t{w[8 + 2 * i]} << 32);
      cmds.push_back(c);
    };
    const auto top = static_cast<std::uint32_t>(ec.cmd_handles);
    const std::uint32_t header = words_of(top, 1)[0];
    const std::uint32_t opcode = (header >> 23) & 0x1F;
    if (opcode == npu::ert::kCmdChain) {
      const std::uint32_t n = words_of(top, 2)[1];
      const std::vector<std::uint32_t> w = words_of(top, 7 + 2 * std::size_t{n});
      for (std::uint32_t i = 0; i < n; ++i) start_cu(w[7 + 2 * i]);
    } else if (opcode == npu::ert::kStartCu) {
      start_cu(top);
    } else {
      throw std::runtime_error("sim: unknown ERT opcode " + std::to_string(opcode));
    }
  }
  for (const Cmd& c : cmds) {
    if (model) model(c);
    if (fault_ == "corrupt")
      reinterpret_cast<std::uint8_t*>(c.args.at(corrupt_arg))[5] ^= 0x40;
  }
  return 0;
}

SimSys::Model loopback_model() {
  return [](const SimSys::Cmd& c) {
    std::vector<aie::TxnPatch> patches;
    std::string error;
    if (!aie::txn_patches(std::span<const std::uint8_t>(c.stream, c.stream_bytes), &patches, &error))
      throw std::runtime_error("sim: loopback stream does not parse: " + error);
    std::map<unsigned, std::vector<const aie::TxnPatch*>> in, out;
    for (const aie::TxnPatch& p : patches) {
      if (p.arg_index > 1) throw std::runtime_error("sim: loopback stream patches argument > 1");
      (p.arg_index == 0 ? in : out)[aie::addr_tile(p.reg_addr).col].push_back(&p);
    }
    for (auto& [col, sources] : in) {
      const auto& sinks = out[col];
      if (sinks.size() != sources.size())
        throw std::runtime_error("sim: column " + std::to_string(col) +
                                 " has unequal transfers in and out");
      for (std::size_t i = 0; i < sources.size(); ++i) {
        if (sources[i]->length_words != sinks[i]->length_words || !sources[i]->length_words)
          throw std::runtime_error("sim: column " + std::to_string(col) + " transfer lengths differ");
        std::memcpy(reinterpret_cast<void*>(c.args[1] + sinks[i]->arg_plus),
                    reinterpret_cast<const void*>(c.args[0] + sources[i]->arg_plus),
                    std::size_t{sources[i]->length_words} * 4);
      }
    }
  };
}

}  // namespace npu_tools
