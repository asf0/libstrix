// SPDX-License-Identifier: GPL-3.0-only
// npu-info: what the host and the amdxdna driver say about the NPU, without
// creating a hardware context, a buffer object or the device heap. With
// --sysfs-only the device node is not opened at all. See README.md.
#include <sys/resource.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "common.h"

using namespace npu_tools;
namespace fs = std::filesystem;

static const char kHelp[] =
    "npu-info: read-only report of the NPU (no context, no buffer, no heap)\n"
    "  --sysfs-only            host and sysfs attributes only; the device node is not opened\n"
    "  --sysfs-root DIR        read sysfs from DIR instead of /sys (default with --fake: skipped)\n"
    "  --accel NAME            the accel class device (default: the basename of --device, accel0)\n"
    "  --aie-status            also QUERY_AIE_STATUS (the firmware reads back the array's registers)\n"
    "  --aie-status-dump FILE  write that status buffer to FILE\n"
    "  --telemetry TYPE        also QUERY_TELEMETRY of that type\n";

namespace {

std::string slurp(const fs::path& path) {
  std::ifstream f(path);
  if (!f) return {};
  std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
  return text;
}

void host_report() {
  logf(">> host");
  struct utsname u {};
  if (::uname(&u) == 0) logf("   kernel %s %s", u.sysname, u.release);
  std::istringstream meminfo(slurp("/proc/meminfo"));
  for (std::string line; std::getline(meminfo, line);)
    if (line.rfind("MemAvailable:", 0) == 0 || line.rfind("MemTotal:", 0) == 0)
      logf("   %s", line.c_str());
  struct rlimit r {};
  if (::getrlimit(RLIMIT_MEMLOCK, &r) == 0) {
    auto text = [](rlim_t v) { return v == RLIM_INFINITY ? std::string("unlimited") : std::to_string(v); };
    logf("   RLIMIT_MEMLOCK soft %s, hard %s; euid %d", text(r.rlim_cur).c_str(), text(r.rlim_max).c_str(),
         int(::geteuid()));
  }
}

void sysfs_report(const std::string& root, const std::string& accel) {
  std::error_code ec;
  const fs::path cls = fs::path(root) / "class" / "accel";
  logf(">> sysfs %s", cls.c_str());
  if (!fs::is_directory(cls, ec)) {
    logf("   no accel class: is the amdxdna driver loaded?");
    return;
  }
  for (const auto& entry : fs::directory_iterator(cls, ec)) logf("   device %s", entry.path().filename().c_str());
  const fs::path dev = cls / accel / "device";
  if (!fs::is_directory(dev, ec)) {
    logf("   %s has no device directory", accel.c_str());
    return;
  }
  logf("   %s -> %s", dev.c_str(), fs::canonical(dev, ec).c_str());
  const fs::path driver = fs::read_symlink(dev / "driver", ec);
  if (!ec) logf("   driver %s", driver.filename().c_str());
  const fs::path group = fs::read_symlink(dev / "iommu_group", ec);
  if (!ec) logf("   iommu group %s", group.filename().c_str());
  static const char* const attrs[] = {
      "vendor", "device", "revision", "subsystem_vendor", "subsystem_device", "class", "numa_node",
      "enable", "power_state", "power/control", "power/runtime_status", "power/runtime_active_time",
      "power/runtime_suspended_time", "power/autosuspend_delay_ms", "vbnv", "device_type", "fw_version"};
  for (const char* a : attrs) {
    const std::string value = slurp(dev / a);
    if (!value.empty()) logf("   %-30s %s", a, value.c_str());
  }
  const fs::path module = fs::path(root) / "module" / "amdxdna";
  for (const char* a : {"version", "srcversion"}) {
    const std::string value = slurp(module / a);
    if (!value.empty()) logf("   module amdxdna %-15s %s", a, value.c_str());
  }
  for (const auto& entry : fs::directory_iterator(module / "parameters", ec))
    logf("   module parameter %s = %s", entry.path().filename().c_str(), slurp(entry.path()).c_str());
}

// GET_INFO into `buffer`. Returns 0 or the errno; `size` comes back as the
// driver left it.
int get_info(Session& s, std::uint32_t param, void* buffer, std::uint32_t* size) {
  amdxdna_drm_get_info gi{};
  gi.param = param;
  gi.buffer_size = *size;
  gi.buffer = reinterpret_cast<std::uint64_t>(buffer);
  if (s.sys().ioctl(s.dev().fd(), DRM_IOCTL_AMDXDNA_GET_INFO, &gi) != 0) return errno;
  *size = gi.buffer_size;
  return 0;
}

template <class T>
bool query(Session& s, const char* name, std::uint32_t param, T* out) {
  Step step(std::string("GET_INFO ") + name);
  std::uint32_t size = sizeof(T);
  const int err = get_info(s, param, out, &size);
  if (err) logf("   not available: %s (errno %d)", std::strerror(err), err);
  return err == 0;
}

}  // namespace

static int body(Args& args, Session& session) {
  const bool sysfs_only = args.flag("--sysfs-only");
  const auto root = args.opt("--sysfs-root");
  const auto accel_opt = args.opt("--accel");
  const bool aie_status = args.flag("--aie-status");
  const auto status_dump = args.opt("--aie-status-dump");
  const auto telemetry = args.opt("--telemetry");
  const auto device = args.opt("--device");  // already read by the session; here for the name
  args.done();

  host_report();
  const std::string accel = accel_opt.value_or(device ? fs::path(*device).filename().string() : "accel0");
  if (root || !session.fake()) sysfs_report(root.value_or("/sys"), accel);
  else logf(">> sysfs: skipped with --fake (pass --sysfs-root to read a tree)");
  if (sysfs_only) return kPass;

  session.open_only();
  int missing = 0;
  {
    Step s("GET_INFO firmware version");
    try {
      const npu::FirmwareVersion v = session.dev().firmware_version();
      logf("   firmware %u.%u.%u.%u", v.major, v.minor, v.patch, v.build);
    } catch (const npu::Error& e) {
      logf("   failed: %s", e.what());
      ++missing;
    }
  }
  uapi::AieVersion av{};
  if (query(session, "AIE version", uapi::kQueryAieVersion, &av)) logf("   AIE %u.%u", av.major, av.minor);
  npu::AieMetadata meta;
  {
    Step s("GET_INFO AIE metadata");
    try {
      meta = session.dev().aie_metadata();
      logf("   %u columns x %u rows, column size %u bytes, AIE %u.%u", meta.cols, meta.rows, meta.col_size,
           meta.version_major, meta.version_minor);
      const std::pair<const char*, const npu::TileMetadata*> kinds[] = {
          {"core", &meta.core}, {"mem", &meta.mem}, {"shim", &meta.shim}};
      for (const auto& [name, t] : kinds)
        logf("   %-4s rows %u from row %u, %u DMA channels, %u locks, %u event registers", name,
             t->row_count, t->row_start, t->dma_channel_count, t->lock_count, t->event_reg_count);
      if (meta.cols != aie::kCols || meta.rows != aie::kRows) {
        logf("   NOT the 8 x 6 array the programs are built for");
        ++missing;
      }
    } catch (const npu::Error& e) {
      logf("   failed: %s", e.what());
      ++missing;
    }
  }
  {
    Step s("GET_INFO clocks");
    try {
      for (const npu::ClockInfo& c : session.dev().clocks()) logf("   %s: %u MHz", c.name.c_str(), c.mhz);
    } catch (const npu::Error& e) {
      logf("   failed: %s", e.what());
      ++missing;
    }
  }
  {
    Step s("GET_INFO power mode");
    try {
      logf("   power mode %s", npu::power_mode_name(session.dev().power_mode()));
    } catch (const npu::Error& e) {
      logf("   failed: %s", e.what());
      ++missing;
    }
  }
  uapi::ResourceInfo res{};
  if (query(session, "resource info", uapi::kQueryResourceInfo, &res))
    logf("   clock max %llu MHz, TOPS max %llu current %llu, tasks max %llu current %llu",
         static_cast<unsigned long long>(res.npu_clk_max), static_cast<unsigned long long>(res.npu_tops_max),
         static_cast<unsigned long long>(res.npu_tops_curr), static_cast<unsigned long long>(res.npu_task_max),
         static_cast<unsigned long long>(res.npu_task_curr));
  uapi::AttributeState attr{};
  if (query(session, "force-preempt state", uapi::kGetForcePreemptState, &attr))
    logf("   force preemption %s", attr.state ? "on" : "off");
  if (query(session, "frame-boundary-preempt state", uapi::kGetFrameBoundaryPreemptState, &attr))
    logf("   frame boundary preemption %s", attr.state ? "on" : "off");
  {
    Step s("list hardware contexts");
    std::string how;
    const std::vector<uapi::HwctxEntry> ctxs = session.contexts(&how);
    logf("   %zu hardware context(s) (%s)", ctxs.size(), how.c_str());
    for (const uapi::HwctxEntry& e : ctxs)
      logf("   context %u (hw id %u): pid %lld, columns %u..%u, %s, submitted %llu, completed %llu, "
           "errors %llu, priority 0x%llx, heap %llu bytes",
           e.context_id, e.hwctx_id, static_cast<long long>(e.pid), e.start_col, e.start_col + e.num_col - 1,
           e.state == 1 ? "active" : "idle", static_cast<unsigned long long>(e.command_submissions),
           static_cast<unsigned long long>(e.command_completions), static_cast<unsigned long long>(e.errors),
           static_cast<unsigned long long>(e.priority), static_cast<unsigned long long>(e.heap_usage));
  }
  {
    Step s("GET_INFO sensors");
    std::vector<uapi::Sensor> sensors(16);
    std::uint32_t size = std::uint32_t(sensors.size() * sizeof(uapi::Sensor));
    const int err = get_info(session, uapi::kQuerySensors, sensors.data(), &size);
    if (err) logf("   not available: %s (errno %d)", std::strerror(err), err);
    for (std::size_t i = 0; !err && i < std::min<std::size_t>(sensors.size(), size / sizeof(uapi::Sensor)); ++i) {
      const uapi::Sensor& x = sensors[i];
      logf("   %.64s: %u e%d %.16s (max %u, average %u, highest %u) %.64s", x.label, x.input, int(x.unitm),
           x.units, x.max, x.average, x.highest, x.status);
    }
  }
  if (telemetry) {
    Step s("GET_INFO telemetry type " + *telemetry);
    std::vector<std::uint32_t> words(16384, 0);
    words[2] = std::uint32_t(parse_num(*telemetry, "--telemetry"));
    std::uint32_t size = std::uint32_t(words.size() * 4);
    const int err = get_info(session, uapi::kQueryTelemetry, words.data(), &size);
    if (err) {
      logf("   not available: %s (errno %d)", std::strerror(err), err);
    } else {
      logf("   telemetry interface %u.%u, type %u, %u map elements, %u bytes", words[0], words[1], words[2],
           words[3], size);
      for (std::size_t i = 4; i < std::min<std::size_t>(size / 4, 36); i += 8)
        logf("   +%3zu: %08x %08x %08x %08x %08x %08x %08x %08x", i * 4, words[i], words[i + 1], words[i + 2],
             words[i + 3], words[i + 4], words[i + 5], words[i + 6], words[i + 7]);
    }
  }
  if (aie_status || status_dump) {
    Step s("GET_INFO AIE status (the firmware reads the array registers)");
    std::vector<std::uint8_t> buffer(std::size_t{meta.col_size} * meta.cols);
    if (buffer.empty()) {
      logf("   skipped: the metadata gave no column size");
    } else {
      uapi::AieStatus st{};
      st.buffer = reinterpret_cast<std::uint64_t>(buffer.data());
      st.buffer_size = std::uint32_t(buffer.size());
      std::uint32_t size = sizeof(st);
      const int err = get_info(session, uapi::kQueryAieStatus, &st, &size);
      if (err) {
        logf("   not available: %s (errno %d)", std::strerror(err), err);
      } else {
        logf("   columns filled: mask 0x%x, %zu bytes", st.cols_filled, buffer.size());
        for (unsigned col = 0; col < meta.cols; ++col) {
          std::size_t nonzero = 0;
          for (std::size_t i = 0; i < meta.col_size; ++i) nonzero += buffer[col * std::size_t{meta.col_size} + i] != 0;
          logf("   column %u: %zu of %u status bytes are not zero", col, nonzero, meta.col_size);
        }
        if (status_dump) write_file(*status_dump, buffer.data(), buffer.size());
      }
    }
  }
  if (missing) throw Fatal(kSetup, std::to_string(missing) + " required quer(ies) failed or disagree");
  return kPass;
}

int main(int argc, char** argv) { return run_tool("npu-info", argc, argv, kHelp, body); }
