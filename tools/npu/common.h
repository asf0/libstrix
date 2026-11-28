// SPDX-License-Identifier: GPL-3.0-only
// Shared parts of the NPU bring-up tools (tools/npu/README.md): the step log,
// the hard watchdog, option parsing, host buffers, the offline checks of a
// PDI / transaction stream, and the device session every tool opens.
//
// Every tool runs either against the fake driver (--fake: SimSys, no file is
// opened) or against the device node named by --device. Neither is a default.
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "aie/txn.h"
#include "uapi_extra.h"
#include "xdna.h"

namespace npu_tools {

namespace npu = strix::npu;
namespace aie = strix::npu::aie;

// Exit status of every tool.
enum Exit : int {
  kPass = 0,
  kMismatch = 1,  // the device ran the command, the data is wrong
  kUsage = 2,     // bad options, unreadable input, a refused program
  kHang = 3,      // a command or a driver call did not return in time
  kCmdError = 4,  // the driver reported a failed command
  kSetup = 5,     // a driver call failed before any command ran
  kSlow = 6,      // the data is right but a measured rate is below the pass criterion
};

struct Fatal : std::runtime_error {
  int code;
  Fatal(int code, const std::string& message) : std::runtime_error(message), code(code) {}
};

// ---- Log ---------------------------------------------------------------------
// A line on stdout (flushed) and, after log_open, in a file (fsync per line).
void logf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void log_open(const std::string& path);
double now_ms();  // since the process started

// One thing the tool is about to do. The constructor prints ">> name" before it
// happens and arms the hard watchdog; the destructor prints how it ended. When
// the watchdog fires the process logs the step's name and _exits with kHang:
// the kernel then destroys the hardware context with the file descriptor.
class Step {
 public:
  // `announce` false: only a failure is printed (timing loops).
  // `limit` 0: the hard limit of a driver call (--hard-limit-ms, 20 s).
  explicit Step(std::string name, std::chrono::milliseconds limit = std::chrono::milliseconds(0),
                bool announce = true);
  ~Step();
  Step(const Step&) = delete;
  Step& operator=(const Step&) = delete;

 private:
  std::string name_, prev_name_;
  std::uint64_t prev_deadline_ = 0;
  double start_ = 0;
  int exceptions_ = 0;
  bool announce_ = true;
};
// The watchdog limit of a driver call that is not a wait; a wait gets its own
// timeout plus this.
std::chrono::milliseconds hard_limit();
void set_hard_limit(std::chrono::milliseconds limit);

// ---- Options -----------------------------------------------------------------
class Args {
 public:
  Args(int argc, char** argv);
  bool flag(const char* name);
  std::optional<std::string> opt(const char* name);
  std::string str(const char* name, const std::string& fallback);
  // Integers take 0x and the binary suffixes k, m, g.
  std::uint64_t num(const char* name, std::uint64_t fallback);
  std::vector<std::uint64_t> list(const char* name, const std::string& fallback);
  // Throws Fatal(kUsage) naming the options nothing asked for.
  void done();
  const std::string& command_line() const { return line_; }

 private:
  std::vector<std::string> tokens_;
  std::vector<bool> used_;
  std::string line_;
};
std::uint64_t parse_num(const std::string& text, const char* what);
std::vector<std::uint64_t> parse_list(const std::string& text, const char* what);

// ---- Numbers -----------------------------------------------------------------
struct Stat {
  double min = 0, median = 0, p90 = 0, max = 0;
  std::size_t n = 0;
};
Stat stat_of(std::vector<double> values);
// Least squares y = intercept + slope * x.
struct Fit {
  double intercept = 0, slope = 0;
};
Fit fit_line(std::span<const double> x, std::span<const double> y);

std::vector<std::uint8_t> read_file(const std::string& path);
void write_file(const std::string& path, const void* data, std::size_t bytes);

// xorshift64*: the pattern generator of every tool.
struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {
    if (!s) s = 1;
  }
  std::uint64_t next() {
    s ^= s >> 12, s ^= s << 25, s ^= s >> 27;
    return s * 0x2545F4914F6CDD1Dull;
  }
  // Approximately normal, unit variance (sum of 12 uniforms).
  float normal() {
    std::uint64_t a = next(), b = next();
    double sum = 0;
    for (int i = 0; i < 6; ++i) sum += double((a >> (10 * i)) & 1023) + double((b >> (10 * i)) & 1023);
    return float(sum / 1024.0 - 6.0);
  }
};

// ---- Offline checks ------------------------------------------------------------
struct StreamReport {
  std::size_t ops = 0, syncs = 0, bytes = 0;
  std::vector<aie::TxnPatch> patches;
  unsigned max_arg = 0;       // highest buffer argument a patch names
  unsigned max_col = 0;       // highest array column an op addresses
  bool listing_complete = false;
  std::string notes;          // what the device model does not explain
};
// Parses a transaction stream strictly and looks at every shim BD it writes.
// Throws Fatal(kUsage) when it does not parse, names more than five arguments,
// or sets shim AXI attributes other than the vendor's (AxCACHE 2, AxQoS 0, SMID
// 0, not secure): hipfire's notes record AxQoS 15 wedging the fabric until a
// power cycle. There is no override.
StreamReport check_stream(std::span<const std::uint8_t> txn, const std::string& name);
// The same for a PDI's CDO. Returns the highest column it addresses.
unsigned check_pdi(std::span<const std::uint8_t> pdi, const std::string& name);

// ---- Host buffers ------------------------------------------------------------
// Anonymous memory on a 2 MiB boundary, MADV_HUGEPAGE, touched once.
class HostMem {
 public:
  HostMem() = default;
  explicit HostMem(std::size_t bytes);
  HostMem(HostMem&& o) noexcept;
  HostMem& operator=(HostMem&& o) noexcept;
  ~HostMem();
  std::uint8_t* data() const { return p_; }
  std::size_t size() const { return len_; }  // a multiple of 4096

 private:
  void* raw_ = nullptr;
  std::size_t raw_len_ = 0;
  std::uint8_t* p_ = nullptr;
  std::size_t len_ = 0;
};

enum class BoKind { Userptr, Shmem };
BoKind parse_bo_kind(const std::string& text);
// A data buffer the NPU reads or writes: host pages registered as a userptr BO
// (what the runtime does for A and C) or a driver SHMEM BO (B).
struct DataBuf {
  HostMem mem;  // empty for Shmem
  npu::Bo bo;
  std::uint8_t* data() const { return bo.host(); }
  std::size_t size() const { return bo.size(); }
};

// ---- Session -----------------------------------------------------------------
class SimSys;

// Times of one run. total_ns is submit start to completion seen, measured as
// one interval with no log line inside it (the step lines are printed before
// the submit and after the wait); submit_ns is the EXEC_CMD call alone and
// wait_ns the rest.
struct Timing {
  std::uint64_t submit_ns = 0, wait_ns = 0, span_ns = 0;
  std::uint64_t total_ns() const { return span_ns ? span_ns : submit_ns + wait_ns; }
};

class Session {
 public:
  // Reads the options every tool takes:
  //   --fake | --device PATH    which driver (one is required)
  //   --fake-fault NAME         hang-wait, hang-config, cmd-error, exec-eio,
  //                             no-write, corrupt (fake only)
  //   --log FILE                append the step log, fsync per line
  //   --hard-limit-ms N         watchdog limit of one driver call (default 20000)
  //   --power MODE              default|low|medium|high|turbo, restored at exit
  //   --priority NAME           realtime|high|normal|low
  //   --allow-other-contexts    run although another hardware context exists
  //   --dry-run                 stop after the offline checks
  //   --quiet                   log the first run of a configuration only
  Session(Args& args, const char* tool);
  ~Session();

  bool fake() const { return sim_ != nullptr; }
  bool dry_run() const { return dry_run_; }
  bool quiet() const { return quiet_; }
  SimSys* sim() { return sim_.get(); }
  npu::Sys& sys();
  npu::Device& dev() { return *dev_; }
  npu::Qos qos() const { return qos_; }

  // Opens the device, prints firmware / array / power state, refuses to go on
  // when another hardware context exists, maps the heap, sets the power mode.
  void open();
  // Opens the device and nothing else (npu-info).
  void open_only();
  // Raises RLIMIT_MEMLOCK for `bytes` of userptr pages, or fails saying how.
  void pin_headroom(std::size_t bytes);
  DataBuf buffer(std::size_t bytes, BoKind kind, const char* name);

  // Hardware contexts as the driver lists them; empty when it cannot.
  std::vector<uapi::HwctxEntry> contexts(std::string* how = nullptr);
  // Prints the contexts of this process (last op index, PC, fatal error words).
  void log_own_contexts();

  // Submits one command BO (START_CU or CMD_CHAIN) and waits. Throws
  // Fatal(kHang) when it does not complete in `timeout_ms` (after printing the
  // command state and the context's counters; nothing is retried) and
  // Fatal(kCmdError) when the driver ends it in another state than COMPLETED.
  // One step line before the submit and one after the wait: nothing is logged
  // (or fsync'd) between submit and completion.
  Timing run(npu::HwCtx& ctx, const npu::Bo& cmd, std::span<const std::uint32_t> handles,
             std::uint64_t timeout_ms, const std::string& what, bool announce);
  // Several command BOs submitted back to back, then waited for in order, as
  // one step: the times are of the whole batch (divide by the count).
  struct Item {
    const npu::Bo* cmd;
    std::span<const std::uint32_t> handles;
  };
  Timing run_batch(npu::HwCtx& ctx, std::span<const Item> items, std::uint64_t timeout_ms,
                   const std::string& what, bool announce);
  // The two halves, each its own logged step (not for timing).
  std::uint64_t submit(npu::HwCtx& ctx, const npu::Bo& cmd, std::span<const std::uint32_t> handles,
                       const std::string& what, bool announce, std::uint64_t* submit_ns);
  void wait(npu::HwCtx& ctx, const npu::Bo& cmd, std::uint64_t seq, std::uint64_t timeout_ms,
            const std::string& what, bool announce, std::uint64_t* wait_ns);

 private:
  // After a wait returned: the state checks of run/wait (throws).
  void check_done(npu::HwCtx& ctx, const npu::Bo& cmd, bool done, std::uint64_t timeout_ms, const std::string& what);
  std::unique_ptr<SimSys> sim_;
  std::string device_;
  std::unique_ptr<npu::Device> dev_;
  std::optional<npu::PowerMode> power_, power_before_;
  npu::Qos qos_;
  bool allow_other_ = false, dry_run_ = false, quiet_ = false;
};

// Holds an object whose destruction is a driver call: logged as a step, under
// the watchdog, in reverse order of declaration.
template <class T>
struct Owned {
  std::string name;
  std::unique_ptr<T> p;
  explicit Owned(std::string n) : name(std::move(n)) {}
  ~Owned() { reset(); }
  void reset() {
    if (!p) return;
    Step s("destroy " + name);
    p.reset();
  }
  T* operator->() const { return p.get(); }
  T& operator*() const { return *p; }
};

const char* ert_state_name(std::uint32_t state);
// Runs `body` with the usual reporting: Fatal -> its code, any other exception
// -> kSetup. `usage` is printed for --help and after a usage error.
int run_tool(const char* tool, int argc, char** argv, const char* usage,
             int (*body)(Args& args, Session& session));

}  // namespace npu_tools
