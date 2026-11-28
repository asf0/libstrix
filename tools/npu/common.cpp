// SPDX-License-Identifier: GPL-3.0-only
#include "common.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

#include "aie/cdo.h"
#include "aie/listing.h"
#include "sim.h"

namespace npu_tools {

// ---- Log ---------------------------------------------------------------------

namespace {
std::mutex g_log_mu;
int g_log_fd = -1;
const std::uint64_t g_start_ns = npu::monotonic_ns();

// The watchdog. Leaked on purpose: its thread outlives main's statics.
struct Dog {
  std::mutex mu;
  std::condition_variable cv;
  std::string name;
  std::uint64_t deadline = 0;  // monotonic ns; 0 = nothing armed
  bool started = false;

  void set(const std::string& n, std::uint64_t d) {
    std::lock_guard lock(mu);
    name = n;
    deadline = d;
    if (!started) {
      started = true;
      std::thread([this] { loop(); }).detach();
    }
    cv.notify_all();
  }
  void loop() {
    std::unique_lock lock(mu);
    for (;;) {
      if (!deadline) {
        cv.wait(lock);
        continue;
      }
      const std::uint64_t now = npu::monotonic_ns();
      if (now >= deadline) {
        const std::string what = name;
        lock.unlock();
        logf("WATCHDOG: step '%s' did not return in time. Exiting without cleanup; the kernel "
             "destroys the hardware context when the device file closes. Nothing was retried.",
             what.c_str());
        logf("RESULT: FAIL (%d): hung in '%s'", kHang, what.c_str());
        ::_exit(kHang);
      }
      cv.wait_for(lock, std::chrono::nanoseconds(deadline - now));
    }
  }
};
Dog& dog() {
  static Dog* d = new Dog;
  return *d;
}
}  // namespace

namespace {
std::chrono::milliseconds g_hard_limit{20'000};
}
std::chrono::milliseconds hard_limit() { return g_hard_limit; }
void set_hard_limit(std::chrono::milliseconds limit) { g_hard_limit = limit; }

double now_ms() { return double(npu::monotonic_ns() - g_start_ns) / 1e6; }

void log_open(const std::string& path) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
  if (fd < 0) throw Fatal(kUsage, "cannot open log " + path + ": " + std::strerror(errno));
  std::lock_guard lock(g_log_mu);
  g_log_fd = fd;
}

void logf(const char* fmt, ...) {
  char text[2048];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(text, sizeof(text), fmt, ap);
  va_end(ap);
  char line[2100];
  const int n = std::snprintf(line, sizeof(line), "[%10.3f] %s\n", now_ms(), text);
  std::lock_guard lock(g_log_mu);
  std::fwrite(line, 1, std::size_t(n), stdout);
  std::fflush(stdout);
  if (g_log_fd >= 0) {
    if (::write(g_log_fd, line, std::size_t(n)) < 0) {
    }
    ::fsync(g_log_fd);
  }
}

Step::Step(std::string name, std::chrono::milliseconds limit, bool announce)
    : name_(std::move(name)), start_(now_ms()), exceptions_(std::uncaught_exceptions()),
      announce_(announce) {
  if (announce_) logf(">> %s", name_.c_str());
  Dog& d = dog();
  {
    std::lock_guard lock(d.mu);
    prev_name_ = d.name;
    prev_deadline_ = d.deadline;
  }
  if (limit.count() == 0) limit = hard_limit();
  d.set(name_, npu::monotonic_ns() + std::uint64_t(limit.count()) * 1'000'000ull);
}

Step::~Step() {
  dog().set(prev_name_, prev_deadline_);
  const double took = now_ms() - start_;
  if (std::uncaught_exceptions() > exceptions_)
    logf("!! %s: FAILED after %.3f ms", name_.c_str(), took);
  else if (announce_)
    logf("<< %s: ok, %.3f ms", name_.c_str(), took);
}

// ---- Options -----------------------------------------------------------------

Args::Args(int argc, char** argv) {
  for (int i = 0; i < argc; ++i) {
    if (i) tokens_.push_back(argv[i]);
    line_ += (i ? " " : "") + std::string(argv[i]);
  }
  used_.assign(tokens_.size(), false);
}

bool Args::flag(const char* name) {
  bool found = false;
  for (std::size_t i = 0; i < tokens_.size(); ++i)
    if (tokens_[i] == name) used_[i] = found = true;
  return found;
}

std::optional<std::string> Args::opt(const char* name) {
  std::optional<std::string> value;
  for (std::size_t i = 0; i < tokens_.size(); ++i) {
    if (tokens_[i] != name) continue;
    if (i + 1 >= tokens_.size()) throw Fatal(kUsage, std::string(name) + " needs a value");
    used_[i] = used_[i + 1] = true;
    value = tokens_[i + 1];
  }
  return value;
}

std::string Args::str(const char* name, const std::string& fallback) {
  return opt(name).value_or(fallback);
}

std::uint64_t parse_num(const std::string& text, const char* what) {
  errno = 0;
  char* end = nullptr;
  std::uint64_t v = std::strtoull(text.c_str(), &end, 0);
  std::uint64_t scale = 1;
  if (end && *end && !end[1]) {
    switch (*end) {
      case 'k': case 'K': scale = 1ull << 10; break;
      case 'm': case 'M': scale = 1ull << 20; break;
      case 'g': case 'G': scale = 1ull << 30; break;
      default: scale = 0;
    }
    if (scale) ++end;
  }
  if (text.empty() || text[0] == '-' || errno || *end || !scale)
    throw Fatal(kUsage, std::string(what) + ": bad number '" + text + "'");
  return v * scale;
}

std::vector<std::uint64_t> parse_list(const std::string& text, const char* what) {
  std::vector<std::uint64_t> out;
  std::size_t from = 0;
  while (from <= text.size()) {
    const std::size_t to = std::min(text.find(',', from), text.size());
    out.push_back(parse_num(text.substr(from, to - from), what));
    from = to + 1;
  }
  return out;
}

std::uint64_t Args::num(const char* name, std::uint64_t fallback) {
  const auto v = opt(name);
  return v ? parse_num(*v, name) : fallback;
}

std::vector<std::uint64_t> Args::list(const char* name, const std::string& fallback) {
  return parse_list(str(name, fallback), name);
}

void Args::done() {
  std::string unknown;
  for (std::size_t i = 0; i < tokens_.size(); ++i)
    if (!used_[i]) unknown += " " + tokens_[i];
  if (!unknown.empty()) throw Fatal(kUsage, "unknown option(s):" + unknown);
}

// ---- Numbers -----------------------------------------------------------------

Stat stat_of(std::vector<double> v) {
  Stat s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.n = v.size();
  s.min = v.front();
  s.max = v.back();
  s.median = v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
  // Nearest rank.
  s.p90 = v[std::min(v.size() - 1, std::size_t(std::ceil(0.9 * double(v.size()))) - 1)];
  return s;
}

Fit fit_line(std::span<const double> x, std::span<const double> y) {
  Fit f;
  const std::size_t n = std::min(x.size(), y.size());
  if (n == 0) return f;
  double sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (std::size_t i = 0; i < n; ++i) sx += x[i], sy += y[i], sxx += x[i] * x[i], sxy += x[i] * y[i];
  const double den = double(n) * sxx - sx * sx;
  if (den == 0) {
    f.intercept = sy / double(n);
    return f;
  }
  f.slope = (double(n) * sxy - sx * sy) / den;
  f.intercept = (sy - f.slope * sx) / double(n);
  return f;
}

std::vector<std::uint8_t> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw Fatal(kUsage, "cannot read " + path);
  std::vector<std::uint8_t> out(static_cast<std::size_t>(f.tellg()));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size()));
  if (!f) throw Fatal(kUsage, "cannot read " + path);
  return out;
}

void write_file(const std::string& path, const void* data, std::size_t bytes) {
  std::ofstream f(path, std::ios::binary);
  f.write(static_cast<const char*>(data), std::streamsize(bytes));
  if (!f) throw Fatal(kUsage, "cannot write " + path);
}

// ---- Offline checks ------------------------------------------------------------

namespace {
// Why a write of (`value` under `mask`) to array address `addr` is refused, or
// empty. Shim BD word 5 holds SMID [31:28], AxCACHE [27:24], AxQoS [23:20]; word
// 3 holds the secure bit [30] (aie-rt NOC_MODULE_DMA_BD0_3 / _5).
std::string axi_violation(std::uint32_t addr, std::uint32_t value, std::uint32_t mask) {
  const aie::Tile t = aie::addr_tile(addr);
  const std::uint32_t off = aie::addr_offset(addr);
  if (t.row != 0 || off < aie::reg::kShimBd || off >= aie::reg::kShimBd + 16 * 0x20) return {};
  const unsigned bd = (off - aie::reg::kShimBd) / 0x20, word = (off - aie::reg::kShimBd) % 0x20 / 4;
  std::uint32_t field = 0, want = 0;
  if (word == 5) field = 0xFFF00000u, want = 2u << 24;
  if (word == 3) field = 1u << 30;
  if (!(field & mask) || ((value ^ want) & field & mask) == 0) return {};
  char text[160];
  std::snprintf(text, sizeof(text),
                "column %u shim BD %u word %u = 0x%08x sets non-vendor AXI attributes "
                "(want AxCACHE 2, AxQoS 0, SMID 0, not secure)",
                t.col, bd, word, value);
  return text;
}

struct Scan {
  std::string name;
  unsigned max_col = 0;
  void word(std::uint32_t addr, std::uint32_t value, std::uint32_t mask) {
    max_col = std::max<unsigned>(max_col, aie::addr_tile(addr).col);
    const std::string bad = axi_violation(addr, value, mask);
    if (!bad.empty()) throw Fatal(kUsage, name + ": refused: " + bad);
  }
};

std::string stats_notes(const aie::ListStats& s) {
  if (s.complete()) return {};
  char text[200];
  std::snprintf(text, sizeof(text),
                "%zu of %zu words decoded, %zu unknown commands, %zu unknown registers, %zu "
                "undefined-field writes",
                s.words_decoded, s.words, s.unknown_commands, s.unknown_registers,
                s.undefined_fields);
  return text;
}
}  // namespace

StreamReport check_stream(std::span<const std::uint8_t> txn, const std::string& name) {
  StreamReport r;
  r.bytes = txn.size();
  aie::TxnHeader header;
  std::vector<aie::TxnOp> ops;
  std::string error;
  if (!aie::txn_parse(txn, &header, &ops, &error))
    throw Fatal(kUsage, name + ": not a transaction stream: " + error);
  if (header.dev_gen != aie::kDevGenAie2p || header.cols != aie::kCols || header.rows != aie::kRows)
    throw Fatal(kUsage, name + ": stream header is not for the 8 x 6 AIE2P array");
  Scan scan{name};
  r.ops = ops.size();
  for (const aie::TxnOp& op : ops) {
    switch (op.kind) {
      case aie::TxnOp::Write: scan.word(op.addr, op.value, ~0u); break;
      case aie::TxnOp::MaskWrite: scan.word(op.addr, op.value, op.mask); break;
      case aie::TxnOp::BlockWrite:
        for (std::size_t i = 0; i < op.data.size(); ++i)
          scan.word(op.addr + 4 * std::uint32_t(i), op.data[i], ~0u);
        break;
      case aie::TxnOp::MaskPoll:
      case aie::TxnOp::DdrPatch: scan.max_col = std::max<unsigned>(scan.max_col, aie::addr_tile(op.addr).col); break;
      case aie::TxnOp::Sync:
        ++r.syncs;
        scan.max_col = std::max<unsigned>(scan.max_col, op.col + op.ncol - 1u);
        break;
    }
  }
  r.max_col = scan.max_col;
  if (!aie::txn_patches(txn, &r.patches, &error)) throw Fatal(kUsage, name + ": " + error);
  for (const aie::TxnPatch& p : r.patches) r.max_arg = std::max(r.max_arg, p.arg_index);
  if (r.max_arg >= aie::kTxnMaxArgs)
    throw Fatal(kUsage, name + ": a patch names buffer argument " + std::to_string(r.max_arg));
  if (r.patches.empty()) throw Fatal(kUsage, name + ": the stream patches no buffer address");
  if (r.syncs == 0) throw Fatal(kUsage, name + ": the stream waits for no transfer");
  aie::ListStats stats;
  std::string text;
  if (aie::list_txn(txn, &text, &stats, &error)) {
    r.listing_complete = stats.complete();
    r.notes = stats_notes(stats);
  }
  logf("   %s: %zu bytes, %zu ops, %zu buffer patches (arguments 0..%u), %zu waits, columns 0..%u%s%s",
       name.c_str(), r.bytes, r.ops, r.patches.size(), r.max_arg, r.syncs, r.max_col,
       r.notes.empty() ? "" : "; not fully explained by the device model: ", r.notes.c_str());
  return r;
}

unsigned check_pdi(std::span<const std::uint8_t> bytes, const std::string& name) {
  aie::Pdi pdi;
  std::vector<aie::CdoCmd> cmds;
  std::string error;
  if (!aie::pdi_parse(bytes, &pdi, &error)) throw Fatal(kUsage, name + ": not a PDI: " + error);
  if (!aie::cdo_parse(pdi.cdo, &cmds, &error)) throw Fatal(kUsage, name + ": bad CDO: " + error);
  Scan scan{name};
  for (const aie::CdoCmd& c : cmds) {
    switch (c.kind) {
      case aie::CdoCmd::Write: scan.word(c.addr, c.value, ~0u); break;
      case aie::CdoCmd::MaskWrite: scan.word(c.addr, c.value, c.mask); break;
      case aie::CdoCmd::BlockWrite:
        for (std::size_t i = 0; i < c.data.size(); ++i)
          scan.word(c.addr + 4 * std::uint32_t(i), c.data[i], ~0u);
        break;
      case aie::CdoCmd::Nop: break;
      case aie::CdoCmd::Other:
        throw Fatal(kUsage, name + ": CDO command id 0x" + std::to_string(c.id) + " is not a write");
    }
  }
  aie::ListStats stats;
  std::string text, notes;
  if (aie::list_pdi(bytes, &text, &stats, &error)) notes = stats_notes(stats);
  logf("   %s: %zu bytes, %zu CDO commands, columns 0..%u%s%s", name.c_str(), bytes.size(),
       cmds.size(), scan.max_col,
       notes.empty() ? "" : "; not fully explained by the device model: ", notes.c_str());
  return scan.max_col;
}

// ---- Host buffers ------------------------------------------------------------

HostMem::HostMem(std::size_t bytes) {
  constexpr std::size_t kHuge = std::size_t{2} << 20;
  len_ = (bytes + 4095) / 4096 * 4096;
  raw_len_ = (len_ + kHuge - 1) / kHuge * kHuge + kHuge;
  raw_ = ::mmap(nullptr, raw_len_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw_ == MAP_FAILED) {
    raw_ = nullptr;
    throw Fatal(kSetup, "mmap of " + std::to_string(raw_len_) + " bytes: " + std::strerror(errno));
  }
  const auto base = reinterpret_cast<std::uintptr_t>(raw_);
  p_ = reinterpret_cast<std::uint8_t*>((base + kHuge - 1) & ~(kHuge - 1));
  ::madvise(p_, raw_len_ - kHuge, MADV_HUGEPAGE);
  std::memset(p_, 0, len_);
}

HostMem::HostMem(HostMem&& o) noexcept
    : raw_(std::exchange(o.raw_, nullptr)), raw_len_(o.raw_len_), p_(std::exchange(o.p_, nullptr)),
      len_(std::exchange(o.len_, 0)) {}

HostMem& HostMem::operator=(HostMem&& o) noexcept {
  if (this != &o) {
    if (raw_) ::munmap(raw_, raw_len_);
    raw_ = std::exchange(o.raw_, nullptr);
    raw_len_ = o.raw_len_;
    p_ = std::exchange(o.p_, nullptr);
    len_ = std::exchange(o.len_, 0);
  }
  return *this;
}

HostMem::~HostMem() {
  if (raw_) ::munmap(raw_, raw_len_);
}

BoKind parse_bo_kind(const std::string& text) {
  if (text == "userptr") return BoKind::Userptr;
  if (text == "shmem") return BoKind::Shmem;
  throw Fatal(kUsage, "--bo takes userptr or shmem, not '" + text + "'");
}

// ---- Session -----------------------------------------------------------------

namespace {
npu::PowerMode parse_power(const std::string& s) {
  for (int i = 0; i <= 4; ++i)
    if (s == npu::power_mode_name(static_cast<npu::PowerMode>(i))) return static_cast<npu::PowerMode>(i);
  throw Fatal(kUsage, "--power takes default, low, medium, high or turbo, not '" + s + "'");
}
std::uint32_t parse_priority(const std::string& s) {
  if (s == "realtime") return npu::uapi::kQosRealtime;
  if (s == "high") return npu::uapi::kQosHigh;
  if (s == "normal") return npu::uapi::kQosNormal;
  if (s == "low") return npu::uapi::kQosLow;
  throw Fatal(kUsage, "--priority takes realtime, high, normal or low, not '" + s + "'");
}
std::uint32_t header_of(const npu::Bo& cmd) {
  std::uint32_t h = 0;
  npu::flush_cache(cmd.host(), 64);
  std::memcpy(&h, cmd.host(), 4);
  return h;
}
}  // namespace

const char* ert_state_name(std::uint32_t state) {
  switch (state) {
    case 1: return "NEW";
    case 2: return "QUEUED";
    case 3: return "RUNNING";
    case 4: return "COMPLETED";
    case 5: return "ERROR";
    case 6: return "ABORT";
    case 7: return "SUBMITTED";
    case 8: return "TIMEOUT";
    case 9: return "NORESPONSE";
    default: return "?";
  }
}

Session::Session(Args& args, const char* tool) {
  const bool fake = args.flag("--fake");
  const auto device = args.opt("--device");
  const auto fault = args.opt("--fake-fault");
  dry_run_ = args.flag("--dry-run");
  quiet_ = args.flag("--quiet");
  allow_other_ = args.flag("--allow-other-contexts");
  if (const auto ms = args.opt("--hard-limit-ms")) {
    const std::uint64_t v = parse_num(*ms, "--hard-limit-ms");
    if (v == 0) throw Fatal(kUsage, "--hard-limit-ms must be positive");
    set_hard_limit(std::chrono::milliseconds(v));
  }
  if (const auto p = args.opt("--power")) power_ = parse_power(*p);
  if (const auto p = args.opt("--priority")) qos_.priority = parse_priority(*p);
  if (fake && device) throw Fatal(kUsage, "--fake and --device exclude each other");
  if (fault && !fake) throw Fatal(kUsage, "--fake-fault needs --fake");
  if (!fake && !device && !dry_run_)
    throw Fatal(kUsage, std::string(tool) +
                            ": say which driver: --fake, or --device /dev/accel/accel0 "
                            "(or --dry-run for the offline checks only)");
  if (fake) {
    try {
      sim_ = std::make_unique<SimSys>(fault.value_or(""));
    } catch (const std::invalid_argument& e) {
      throw Fatal(kUsage, e.what());
    }
    device_ = "(fake driver)";
    logf("FAKE DRIVER: no device is opened; times below are host times of the fake, not NPU times");
  } else if (device) {
    device_ = *device;
  }
}

Session::~Session() {
  try {
    if (dev_ && power_before_) {
      Step s(std::string("restore power mode ") + npu::power_mode_name(*power_before_));
      dev_->set_power_mode(*power_before_);
    }
  } catch (const std::exception& e) {
    logf("   power mode not restored: %s", e.what());
  }
  if (dev_) {
    Step s("close device");
    dev_.reset();
  }
}

npu::Sys& Session::sys() { return sim_ ? static_cast<npu::Sys&>(*sim_) : npu::real_sys(); }

void Session::open_only() {
  if (dry_run_) throw Fatal(kUsage, "--dry-run: nothing left to do without a driver");
  Step s("open " + device_);
  dev_ = std::make_unique<npu::Device>(sys(), sim_ ? "(fake)" : device_.c_str());
}

void Session::open() {
  open_only();
  {
    Step s("query firmware version, array metadata, power mode");
    const npu::FirmwareVersion fw = dev_->firmware_version();
    const npu::AieMetadata m = dev_->aie_metadata();
    logf("   firmware %u.%u.%u.%u; array %u columns x %u rows, core rows %u from row %u, AIE %u.%u; "
         "power mode %s",
         fw.major, fw.minor, fw.patch, fw.build, m.cols, m.rows, m.core.row_count, m.core.row_start,
         m.version_major, m.version_minor, npu::power_mode_name(dev_->power_mode()));
    if (m.cols != aie::kCols || m.rows != aie::kRows || m.core.row_count != 4 || m.core.row_start != 2)
      throw Fatal(kSetup, "this is not the 8 x 6 NPU2 array the programs are built for");
  }
  {
    Step s("list hardware contexts");
    std::string how;
    const std::vector<uapi::HwctxEntry> ctxs = contexts(&how);
    logf("   %zu hardware context(s) (%s)", ctxs.size(), how.c_str());
    for (const uapi::HwctxEntry& e : ctxs)
      logf("   context %u: pid %lld, columns %u..%u", e.context_id, static_cast<long long>(e.pid),
           e.start_col, e.start_col + e.num_col - 1);
    if (!ctxs.empty() && !allow_other_)
      throw Fatal(kSetup, "another hardware context exists: something else is using the NPU. "
                          "Stop it, or pass --allow-other-contexts");
  }
  {
    Step s("map the device heap (64 MiB)");
    dev_->map_heap();
  }
  if (power_) {
    Step s(std::string("set power mode ") + npu::power_mode_name(*power_) +
           " (root only; turbo needs a device without contexts)");
    const npu::PowerMode before = dev_->power_mode();
    dev_->set_power_mode(*power_);
    power_before_ = before;
  }
}

void Session::pin_headroom(std::size_t bytes) {
  Step s("check RLIMIT_MEMLOCK for " + std::to_string(bytes) + " bytes of pinned pages");
  npu::ensure_pin_headroom(sys(), bytes);
}

DataBuf Session::buffer(std::size_t bytes, BoKind kind, const char* name) {
  const std::size_t len = (bytes + 4095) / 4096 * 4096;
  Step s(std::string("buffer ") + name + ": " + std::to_string(len) + " bytes, " +
         (kind == BoKind::Userptr ? "userptr BO" : "SHMEM BO"));
  DataBuf b;
  if (kind == BoKind::Userptr) {
    b.mem = HostMem(len);
    b.bo = dev_->userptr_bo(b.mem.data(), len);
  } else {
    b.bo = dev_->shmem_bo(len);
  }
  return b;
}

std::vector<uapi::HwctxEntry> Session::contexts(std::string* how) {
  std::vector<uapi::HwctxEntry> entries(64);
  uapi::GetArray ga{};
  ga.param = uapi::kHwContextAll;
  ga.element_size = sizeof(uapi::HwctxEntry);
  ga.num_element = static_cast<std::uint32_t>(entries.size());
  ga.buffer = reinterpret_cast<std::uint64_t>(entries.data());
  if (sys().ioctl(dev_->fd(), uapi::kIoctlGetArrayRequest, &ga) == 0) {
    entries.resize(std::min<std::size_t>(ga.num_element, entries.size()));
    if (how) *how = "GET_ARRAY, " + std::to_string(ga.element_size) + " bytes per entry";
    return entries;
  }
  const int array_errno = errno;
  std::vector<uapi::QueryHwctx> old(64);
  amdxdna_drm_get_info gi{};
  gi.param = uapi::kQueryHwContexts;
  gi.buffer_size = static_cast<std::uint32_t>(old.size() * sizeof(uapi::QueryHwctx));
  gi.buffer = reinterpret_cast<std::uint64_t>(old.data());
  entries.clear();
  if (sys().ioctl(dev_->fd(), DRM_IOCTL_AMDXDNA_GET_INFO, &gi) != 0) {
    if (how)
      *how = std::string("the driver lists none: GET_ARRAY ") + std::strerror(array_errno) +
             ", GET_INFO " + std::strerror(errno);
    return entries;
  }
  for (std::size_t i = 0; i < std::min<std::size_t>(old.size(), gi.buffer_size / sizeof(uapi::QueryHwctx)); ++i) {
    uapi::HwctxEntry e{};
    e.context_id = old[i].context_id, e.start_col = old[i].start_col, e.num_col = old[i].num_col;
    e.pid = old[i].pid;
    e.command_submissions = old[i].command_submissions;
    e.command_completions = old[i].command_completions;
    e.migrations = old[i].migrations, e.preemptions = old[i].preemptions, e.errors = old[i].errors;
    entries.push_back(e);
  }
  if (how) *how = "GET_INFO hw contexts";
  return entries;
}

void Session::log_own_contexts() {
  try {
    for (const uapi::HwctxEntry& e : contexts()) {
      if (e.pid != ::getpid()) continue;
      logf("   context %u (hw id %u): columns %u..%u, state %s, submitted %llu, completed %llu, "
           "errors %llu, last op index %u, pc 0x%x, fatal type 0x%x exception 0x%x at 0x%x module 0x%x",
           e.context_id, e.hwctx_id, e.start_col, e.start_col + e.num_col - 1,
           e.state == 1 ? "active" : "idle", static_cast<unsigned long long>(e.command_submissions),
           static_cast<unsigned long long>(e.command_completions),
           static_cast<unsigned long long>(e.errors), e.txn_op_idx, e.ctx_pc, e.fatal_error_type,
           e.fatal_error_exception_type, e.fatal_error_exception_pc, e.fatal_error_app_module);
    }
  } catch (const std::exception& e) {
    logf("   context list failed: %s", e.what());
  }
}

std::uint64_t Session::submit(npu::HwCtx& ctx, const npu::Bo& cmd,
                              std::span<const std::uint32_t> handles, const std::string& what,
                              bool announce, std::uint64_t* submit_ns) {
  // The driver sets NEW itself when it dispatches; writing it here as well means
  // a state read after the wait is this run's.
  std::uint32_t h = 0;
  std::memcpy(&h, cmd.host(), 4);
  h = (h & ~0xFu) | npu::ert::kStateNew;
  std::memcpy(cmd.host(), &h, 4);
  npu::flush_cache(cmd.host(), 64);
  Step s("submit " + what, hard_limit(), announce);
  const std::uint64_t t0 = npu::monotonic_ns();
  const std::uint64_t seq = ctx.submit(cmd, handles);
  if (submit_ns) *submit_ns = npu::monotonic_ns() - t0;
  return seq;
}


void Session::wait(npu::HwCtx& ctx, const npu::Bo& cmd, std::uint64_t seq, std::uint64_t timeout_ms,
                   const std::string& what, bool announce, std::uint64_t* wait_ns) {
  Step s("wait for " + what + " (timeout " + std::to_string(timeout_ms) + " ms)",
         std::chrono::milliseconds(timeout_ms) + hard_limit(), announce);
  const std::uint64_t t0 = npu::monotonic_ns();
  const bool done = ctx.wait(seq, timeout_ms * 1'000'000ull);
  if (wait_ns) *wait_ns = npu::monotonic_ns() - t0;
  check_done(ctx, cmd, done, timeout_ms, what);
}

void Session::check_done(npu::HwCtx&, const npu::Bo& cmd, bool done, std::uint64_t timeout_ms,
                         const std::string& what) {
  const std::uint32_t header = header_of(cmd);
  const std::uint32_t state = header & 0xF, opcode = (header >> 23) & 0x1F;
  std::uint32_t error_index = 0;
  if (opcode == npu::ert::kCmdChain) std::memcpy(&error_index, cmd.host() + 12, 4);
  if (!done) {
    logf("TIMEOUT: %s did not complete in %llu ms; command state %s. Not retried.", what.c_str(),
         static_cast<unsigned long long>(timeout_ms), ert_state_name(state));
    log_own_contexts();
    throw Fatal(kHang, what + " timed out after " + std::to_string(timeout_ms) + " ms");
  }
  if (state != npu::ert::kStateCompleted) {
    std::string where;
    if (opcode == npu::ert::kCmdChain) where = ", chain command " + std::to_string(error_index);
    logf("COMMAND FAILED: %s ended in state %s%s", what.c_str(), ert_state_name(state), where.c_str());
    log_own_contexts();
    throw Fatal(kCmdError, what + " ended in state " + ert_state_name(state) + where);
  }
}

Timing Session::run(npu::HwCtx& ctx, const npu::Bo& cmd, std::span<const std::uint32_t> handles,
                    std::uint64_t timeout_ms, const std::string& what, bool announce) {
  const Item item{&cmd, handles};
  return run_batch(ctx, std::span<const Item>(&item, 1), timeout_ms, what, announce);
}

Timing Session::run_batch(npu::HwCtx& ctx, std::span<const Item> items, std::uint64_t timeout_ms,
                          const std::string& what, bool announce) {
  // The driver sets NEW itself when it dispatches; writing it here as well means
  // a state read after the wait is this run's.
  for (const Item& it : items) {
    std::uint32_t h = 0;
    std::memcpy(&h, it.cmd->host(), 4);
    h = (h & ~0xFu) | npu::ert::kStateNew;
    std::memcpy(it.cmd->host(), &h, 4);
    npu::flush_cache(it.cmd->host(), 64);
  }
  Timing t;
  std::vector<std::uint64_t> seq(items.size());
  std::vector<bool> done(items.size(), false);
  {
    // One step from before the first submit to after the last wait: its two
    // log lines are outside the timed interval [t0, t2].
    Step s("submit and wait for " + what + " (timeout " + std::to_string(timeout_ms) + " ms per command)",
           std::chrono::milliseconds(timeout_ms * items.size()) + hard_limit(), announce);
    const std::uint64_t t0 = npu::monotonic_ns();
    for (std::size_t i = 0; i < items.size(); ++i) seq[i] = ctx.submit(*items[i].cmd, items[i].handles);
    const std::uint64_t t1 = npu::monotonic_ns();
    for (std::size_t i = 0; i < items.size(); ++i) {
      done[i] = ctx.wait(seq[i], timeout_ms * 1'000'000ull);
      if (!done[i]) break;
    }
    const std::uint64_t t2 = npu::monotonic_ns();
    t.submit_ns = t1 - t0, t.wait_ns = t2 - t1, t.span_ns = t2 - t0;
  }
  for (std::size_t i = 0; i < items.size(); ++i)
    check_done(ctx, *items[i].cmd, done[i], timeout_ms,
               items.size() == 1 ? what : what + ", command " + std::to_string(i + 1) + " of the batch");
  return t;
}

int run_tool(const char* tool, int argc, char** argv, const char* usage,
             int (*body)(Args& args, Session& session)) {
  static const char* const common =
      "\nEvery tool:\n"
      "  --fake | --device PATH   the fake driver, or the device node (one is required)\n"
      "  --dry-run                offline checks only, nothing is opened\n"
      "  --log FILE               append the step log to FILE, fsync after every line\n"
      "  --hard-limit-ms N        a driver call that takes longer ends the process (default 20000)\n"
      "  --power MODE             default|low|medium|high|turbo before the first context (root)\n"
      "  --priority NAME          realtime|high|normal|low for the hardware context\n"
      "  --allow-other-contexts   go on although another hardware context exists\n"
      "  --quiet                  log only the first run of each configuration\n"
      "  --fake-fault NAME        hang-wait|hang-config|cmd-error|exec-eio|no-write|corrupt|other-context\n"
      "Exit status: 0 pass, 1 wrong data, 2 usage or refused program, 3 hang, 4 failed command, "
      "5 driver call failed, 6 below a rate criterion\n";
  int code = kPass;
  try {
    Args args(argc, argv);
    if (argc < 2 || args.flag("--help") || args.flag("-h")) {
      std::fputs(usage, stdout);
      std::fputs(common, stdout);
      return argc < 2 ? kUsage : kPass;
    }
    if (const auto path = args.opt("--log")) log_open(*path);
    logf("%s: pid %d: %s", tool, int(::getpid()), args.command_line().c_str());
    Session session(args, tool);
    code = body(args, session);
  } catch (const Fatal& f) {
    logf("RESULT: FAIL (%d): %s", f.code, f.what());
    if (f.code == kUsage) std::fprintf(stderr, "%s --help lists the options\n", tool);
    return f.code;
  } catch (const std::exception& e) {
    logf("RESULT: FAIL (%d): %s", kSetup, e.what());
    return kSetup;
  }
  if (code == kPass) logf("RESULT: PASS");
  else logf("RESULT: FAIL (%d)", code);
  return code;
}

}  // namespace npu_tools
