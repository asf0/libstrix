// SPDX-License-Identifier: GPL-3.0-only
#include "runtime.h"

#include <sys/mman.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

#include "pack.h"
#include "xdna_uapi.h"

namespace strix::npu {

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kSmallPage = 4096;
constexpr std::size_t kLargePage = std::size_t{2} << 20;
constexpr std::size_t align_up(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }

std::uint64_t to_ns(Clock::duration d) {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
}

std::string ticket_name(std::size_t bank, std::uint32_t ticket) {
  return "bank " + std::to_string(bank) + " ticket " + std::to_string(ticket);
}

// Return freed weight-packing buffers (multi-GiB std::vector<uint8_t> panels
// that glibc retains on the brk heap / thread arenas after dynamically raising
// M_MMAP_THRESHOLD) immediately back to the OS so unified-RAM headroom stays
// accurate for vLLM's KV cache and memory guard.
void release_host_heap() {
#ifdef __GLIBC__
  malloc_trim(0);
#endif
}

// ---- Memory ----------------------------------------------------------------------

// Anonymous read-write memory, a whole number of 4 KiB pages. From 2 MiB up the
// mapping is over-sized by 2 MiB and the ends are cut off so that it begins at
// a 2 MiB-aligned address; MADV_HUGEPAGE before anything touches it lets
// transparent huge pages (madvise mode) back it with 2 MiB pages, so the IOMMU
// and the GPU need fewer translations.
class HostRegion {
 public:
  HostRegion(Sys& sys, std::size_t bytes) : sys_(sys), size_(align_up(bytes, kSmallPage)) {
    const bool large = size_ >= kLargePage;
    const std::size_t mapped = large ? size_ + kLargePage : size_;
    void* p = sys_.mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) fail(std::string("cannot map arena memory: ") + std::strerror(errno));
    auto lo = reinterpret_cast<std::uintptr_t>(p);
    const std::uintptr_t hi = lo + mapped;
    std::uintptr_t begin = lo;
    if (large) {
      begin = align_up(lo, kLargePage);
      if (begin != lo) sys_.munmap(p, begin - lo);
      if (hi != begin + size_) sys_.munmap(reinterpret_cast<void*>(begin + size_), hi - begin - size_);
      sys_.madvise(reinterpret_cast<void*>(begin), size_, MADV_HUGEPAGE);  // advice only
    }
    data_ = reinterpret_cast<std::uint8_t*>(begin);
  }
  HostRegion(const HostRegion&) = delete;
  HostRegion& operator=(const HostRegion&) = delete;
  ~HostRegion() { sys_.munmap(data_, size_); }
  std::uint8_t* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  Sys& sys_;
  std::size_t size_;
  std::uint8_t* data_ = nullptr;
};

// A HostRegion the GPU addresses too (hipHostRegister). The registration is
// dropped before the memory is unmapped.
class SharedRegion {
 public:
  SharedRegion(Sys& sys, Gpu& gpu, std::size_t bytes)
      : mem_(sys, bytes), gpu_(gpu), gpu_address_(gpu.host_register(mem_.data(), mem_.size())) {}
  ~SharedRegion() { gpu_.host_unregister(mem_.data()); }
  std::uint8_t* data() const { return mem_.data(); }
  std::size_t size() const { return mem_.size(); }
  std::uint64_t gpu_address() const { return gpu_address_; }

 private:
  HostRegion mem_;
  Gpu& gpu_;
  std::uint64_t gpu_address_;
};

class GpuEvent {
 public:
  explicit GpuEvent(Gpu& gpu) : gpu_(gpu), h_(gpu.event_create()) {}
  GpuEvent(const GpuEvent&) = delete;
  GpuEvent& operator=(const GpuEvent&) = delete;
  ~GpuEvent() { gpu_.event_destroy(h_); }
  void* get() const { return h_; }

 private:
  Gpu& gpu_;
  void* h_;
};

// ---- Work and verdicts -----------------------------------------------------------

// One kick on its way to the NPU.
struct Work {
  std::size_t bank = 0;
  std::uint32_t ticket = 0;
  std::size_t slot = 0;  // index of the layer in the runtime's layer list
  Shape shape = Shape::GdnIn;
  std::uint32_t rows = 0;  // rows of the program to run
  bool grouped = false;
  std::size_t group_idx = 0;
  std::vector<GroupedItem> items;
  void* a_ready = nullptr;
  Clock::time_point kicked_at;
};

// How a kick ended.
struct Verdict {
  bool ok = false;
  bool permanent = false;  // clear_error() may not forget it (watchdog, shutdown)
  std::uint64_t busy_ns = 0;
  std::uint64_t latency_ns = 0;  // kick to settled
  std::string why;
  static Verdict failed(std::string why, bool permanent = false) {
    Verdict v;
    v.why = std::move(why);
    v.permanent = permanent;
    return v;
  }
};

// Index of `value` in `names`, `fallback` when the variable is unset or empty.
unsigned env_index(const char* var, std::initializer_list<const char*> names, unsigned fallback) {
  const char* value = std::getenv(var);
  if (!value || !*value) return fallback;
  std::string choices;
  unsigned i = 0;
  for (const char* n : names) {
    if (std::strcmp(n, value) == 0) return i;
    choices += (i ? ", " : "") + std::string(n);
    ++i;
  }
  fail(std::string(var) + ": '" + value + "' is not one of " + choices);
}

}  // namespace

// ---- Options / Builder -------------------------------------------------------------

Options Options::from_env() {
  Options o;
  constexpr unsigned kNone = ~0u;
  const unsigned power = env_index("STRIX_NPU_POWER", {"default", "low", "medium", "high", "turbo"}, kNone);
  if (power != kNone) o.power = static_cast<PowerMode>(power);
  constexpr std::uint32_t kQos[] = {uapi::kQosRealtime, uapi::kQosHigh, uapi::kQosNormal, uapi::kQosLow};
  const unsigned qos = env_index("STRIX_NPU_PRIORITY", {"realtime", "high", "normal", "low"}, kNone);
  if (qos != kNone) o.priority = kQos[qos];
  o.relay_block = env_index("STRIX_NPU_RELAY", {"poll", "block"}, 0) == 1;
  o.queue = 1 + env_index("STRIX_NPU_QUEUE", {"1", "2", "3", "4"}, 0);
  if (const char* v = std::getenv("STRIX_NPU_KEEPALIVE_MS"); v && *v) {
    char* end = nullptr;
    errno = 0;
    const unsigned long long ms = std::strtoull(v, &end, 10);
    if (errno != 0 || *end != '\0' || ms > 3'600'000)
      fail(std::string("STRIX_NPU_KEEPALIVE_MS: '") + v + "' is not a number of ms in 0..3600000");
    o.keepalive = std::chrono::milliseconds(ms);
  }
  return o;
}

Builder::Builder(std::size_t rows_max, std::size_t k) : rows_max_(rows_max), k_(k) {
  if (rows_max == 0 || rows_max > 65536) fail("rows_max " + std::to_string(rows_max) + " is not in 1..65536");
  if (k > 65536 || !valid_chain_k(static_cast<std::uint32_t>(k)))
    fail("k " + std::to_string(k) + " must be a multiple of 128 in 512..3200");
}

void Builder::add_layer(std::size_t layer, Shape shape, const std::uint16_t* weight, std::size_t n_live) {
  add_layer_k(layer, shape, weight, n_live, k_);
}

void Builder::add_layer_k(std::size_t layer, Shape shape, const std::uint16_t* weight, std::size_t n_live,
                          std::size_t k) {
  const std::string what = "layer " + std::to_string(layer) + " " + shape_name(shape);
  if (n_live == 0 || n_live > shape_pitch(shape))
    fail(what + ": " + std::to_string(n_live) + " output columns, the shape holds 1.." +
         std::to_string(shape_pitch(shape)));
  if (k > 65536 || !valid_chain_k(static_cast<std::uint32_t>(k)))
    fail(what + ": k " + std::to_string(k) + " must be a multiple of 128 in 512..3200");
  if (std::any_of(layers_.begin(), layers_.end(),
                  [&](const LayerWeights& l) { return l.layer == layer && l.shape == shape; }))
    fail(what + " is already in the builder");
  layers_.push_back({layer, shape, quantize_weight(weight, n_live, k)});
}

void Builder::add_layer_i8(std::size_t layer, Shape shape, const std::int8_t* codes, const float* scales,
                           std::size_t n_live) {
  add_layer_i8_k(layer, shape, codes, scales, n_live, k_);
}

void Builder::add_layer_i8_k(std::size_t layer, Shape shape, const std::int8_t* codes, const float* scales,
                             std::size_t n_live, std::size_t k) {
  const std::string what = "layer " + std::to_string(layer) + " " + shape_name(shape);
  if (n_live == 0 || n_live > shape_pitch(shape))
    fail(what + ": " + std::to_string(n_live) + " output columns, the shape holds 1.." +
         std::to_string(shape_pitch(shape)));
  if (k > 65536 || !valid_chain_k(static_cast<std::uint32_t>(k)))
    fail(what + ": k " + std::to_string(k) + " must be a multiple of 128 in 512..3200");
  if (std::any_of(layers_.begin(), layers_.end(),
                  [&](const LayerWeights& l) { return l.layer == layer && l.shape == shape; }))
    fail(what + " is already in the builder");
  layers_.push_back({layer, shape, quantized_weight_from_i8(codes, scales, n_live, k)});
}

void Builder::set_shift(Shape shape, int shift) {
  if (shift < -1 || shift > 31) fail("shift " + std::to_string(shift) + " is not in -1..31");
  shift_[shape_index(shape)] = shift;
}

std::uint32_t Builder::shift(Shape shape) const {
  const int asked = shift_[shape_index(shape)];
  if (asked >= 0) return static_cast<std::uint32_t>(asked);
  std::uint64_t widest = 0;
  for (const LayerWeights& l : layers_)
    if (l.shape == shape) widest = std::max(widest, l.weight.max_column_l1);
  return shift_for(127 * widest);
}

void Builder::add_moe_expert(std::size_t group_id, std::size_t expert, const std::uint16_t* weight,
                             std::size_t n_live) {
  const std::string what = "moe group " + std::to_string(group_id) + " expert " + std::to_string(expert);
  if (n_live == 0 || n_live > shape_pitch(Shape::GdnIn))
    fail(what + ": " + std::to_string(n_live) + " output columns, the shape holds 1.." +
         std::to_string(shape_pitch(Shape::GdnIn)));
  for (const MoeExpertWeight& e : moe_experts_) {
    if (e.group_id != group_id) continue;
    if (e.expert == expert) fail(what + " is already in the builder");
    if (e.weight.n_live != n_live)
      fail(what + ": n_live " + std::to_string(n_live) + " differs from group's " +
           std::to_string(e.weight.n_live));
  }
  moe_experts_.push_back({group_id, expert, quantize_weight(weight, n_live, k_)});
}

void Builder::add_moe_expert_i8(std::size_t group_id, std::size_t expert, const std::int8_t* codes,
                                const float* scales, std::size_t n_live) {
  const std::string what = "moe group " + std::to_string(group_id) + " expert " + std::to_string(expert);
  if (n_live == 0 || n_live > shape_pitch(Shape::GdnIn))
    fail(what + ": " + std::to_string(n_live) + " output columns, the shape holds 1.." +
         std::to_string(shape_pitch(Shape::GdnIn)));
  for (const MoeExpertWeight& e : moe_experts_) {
    if (e.group_id != group_id) continue;
    if (e.expert == expert) fail(what + " is already in the builder");
    if (e.weight.n_live != n_live)
      fail(what + ": n_live " + std::to_string(n_live) + " differs from group's " +
           std::to_string(e.weight.n_live));
  }
  moe_experts_.push_back({group_id, expert, quantized_weight_from_i8(codes, scales, n_live, k_)});
}

void Builder::set_moe_shift(int shift) {
  if (shift < -1 || shift > 31) fail("moe shift " + std::to_string(shift) + " is not in -1..31");
  moe_shift_ = shift;
}

std::uint32_t Builder::moe_shift() const {
  if (moe_shift_ >= 0) return static_cast<std::uint32_t>(moe_shift_);
  std::uint64_t widest = 0;
  for (const MoeExpertWeight& e : moe_experts_) widest = std::max(widest, e.weight.max_column_l1);
  return shift_for(127 * widest);
}

void Builder::set_moe_arenas(std::size_t a_bytes, std::size_t c_bytes) {
  moe_min_a_bytes_ = a_bytes;
  moe_min_c_bytes_ = c_bytes;
}

std::uint32_t shift_for(std::uint64_t max_abs) {
  std::uint32_t s = 0;
  // Rounding adds up to 2^(s-1) before the shift; the result must stay below 2^15.
  while (s < 31 && max_abs + ((std::uint64_t{1} << s) >> 1) >= (std::uint64_t{1} << (15 + s))) ++s;
  return s;
}

// ---- Ledger: what the host threads and the submit thread share ----------------------

namespace {

class Ledger {
 public:
  Ledger(std::size_t banks, std::vector<std::uint32_t*> flags) : open_(banks), flags_(std::move(flags)) {}

  // ---- tickets ----
  // A new ticket for `bank`. Throws when the runtime is shutting down.
  void issue(std::size_t bank, std::uint32_t ticket) {
    std::lock_guard g(mu_);
    if (shutting_down_) fail("the NPU runtime is closing");
    open_[bank] = {ticket, std::nullopt};
  }

  void require(std::size_t bank, std::uint32_t ticket) {
    std::lock_guard g(mu_);
    require_locked(bank, ticket);
  }

  // Blocks until the ticket is settled; throws after `limit`.
  Verdict await(std::size_t bank, std::uint32_t ticket, Clock::duration limit) {
    std::unique_lock g(mu_);
    const auto until = Clock::now() + limit;
    require_locked(bank, ticket);
    while (!open_[bank].verdict) {
      if (settled_.wait_until(g, until) == std::cv_status::timeout && !open_[bank].verdict)
        fail("no result for " + ticket_name(bank, ticket) + " after " +
             std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(limit).count()) + " ms");
      require_locked(bank, ticket);
    }
    return *open_[bank].verdict;
  }

  // Records how the ticket ended and raises the bank's flag word. A ticket is
  // settled once: a late answer for a ticket already failed (by shutdown) is
  // dropped. A failure is recorded before the GPU sees the flag.
  void settle(std::size_t bank, std::uint32_t ticket, Verdict v) {
    std::lock_guard g(mu_);
    if (bank >= open_.size() || open_[bank].ticket != ticket || open_[bank].verdict) return;
    if (!v.ok) remember(ticket_name(bank, ticket) + ": " + v.why, v.permanent);
    raise_flag(bank, ticket);
    open_[bank].verdict = std::move(v);
    settled_.notify_all();
  }

  // Fails every ticket not settled yet with `why`, raises their flags and stops
  // further kicks and submissions.
  void shut_down(const std::string& why) {
    std::lock_guard g(mu_);
    shutting_down_ = true;
    for (std::size_t bank = 0; bank < open_.size(); ++bank) {
      Open& o = open_[bank];
      if (o.ticket == 0 || o.verdict) continue;
      remember(ticket_name(bank, o.ticket) + ": " + why, true);
      o.verdict = Verdict::failed(why, true);
      raise_flag(bank, o.ticket);
    }
    if (fault_) fault_permanent_ = true;
    settled_.notify_all();
    work_cv_.notify_all();
  }

  bool shutting_down() {
    std::lock_guard g(mu_);
    return shutting_down_;
  }

  // ---- the kept failure ----
  void throw_fault() {
    std::lock_guard g(mu_);
    if (fault_) fail(*fault_);
  }

  void forgive() {
    std::lock_guard g(mu_);
    if (!fault_) return;
    if (shutting_down_) fail("the runtime is closing; its NPU failure stays: " + *fault_);
    if (fault_permanent_) fail("this NPU failure cannot be cleared, reopen the runtime: " + *fault_);
    if (submitted_ || !queue_.empty()) fail("chains are still on the NPU; the failure stays: " + *fault_);
    for (const Open& o : open_)
      if (o.ticket && !o.verdict) fail("a kick has no result yet; the failure stays: " + *fault_);
    fault_.reset();
    ++amnesty_;
  }

  // clear_error() calls so far: the submit thread drops its own record of a
  // failure when this moves past the value it saw.
  std::uint64_t amnesty() {
    std::lock_guard g(mu_);
    return amnesty_;
  }

  // ---- work queue ----
  void set_capacity(std::size_t n) { capacity_ = n; }

  bool post(Work w) {
    std::lock_guard g(mu_);
    if (queue_closed_ || queue_.size() >= capacity_) return false;
    queue_.push_back(std::move(w));
    work_cv_.notify_all();
    return true;
  }

  // The oldest posted work; with `wait`, blocks until there is some, the
  // queue is closed (then nothing, `*closed` true) or `until` passes (nothing).
  std::optional<Work> take(bool wait, std::optional<Clock::time_point> until = std::nullopt,
                           bool* closed = nullptr) {
    std::unique_lock g(mu_);
    const std::uint64_t gen = settings_gen_;  // a set_keepalive call also ends the wait
    auto ready = [&] { return queue_closed_ || !queue_.empty() || settings_gen_ != gen; };
    if (wait && until)
      work_cv_.wait_until(g, *until, ready);
    else if (wait)
      work_cv_.wait(g, ready);
    if (closed) *closed = queue_closed_ && queue_.empty();
    if (queue_.empty()) return std::nullopt;
    Work w = std::move(queue_.front());
    queue_.pop_front();
    return w;
  }

  // The keep-alive interval (0: off); a change wakes the submit thread.
  void set_keepalive(std::chrono::milliseconds ms) {
    std::lock_guard g(mu_);
    keepalive_ = ms;
    ++settings_gen_;
    work_cv_.notify_all();
  }
  std::chrono::milliseconds keepalive() {
    std::lock_guard g(mu_);
    return keepalive_;
  }
  void count(std::uint64_t Counters::*which) {
    std::lock_guard g(mu_);
    ++(counters_.*which);
  }
  Counters counters() {
    std::lock_guard g(mu_);
    return counters_;
  }

  void close_queue() {
    std::lock_guard g(mu_);
    queue_closed_ = true;
    work_cv_.notify_all();
  }

  void count_submitted(int delta) {
    std::lock_guard g(mu_);
    submitted_ = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(submitted_) + delta);
  }

  // ---- statistics and the submit thread's exit ----
  void add_stats(Shape shape, const Verdict& v) {
    std::lock_guard g(mu_);
    ShapeStats& s = stats_[shape_index(shape)];
    ++s.chains;
    s.npu_busy_ns += v.busy_ns;
    s.kick_to_done_ns += v.latency_ns;
  }
  std::array<ShapeStats, kShapes> take_stats() {
    std::lock_guard g(mu_);
    return std::exchange(stats_, {});
  }

  void mark_thread_gone() {
    std::lock_guard g(mu_);
    thread_gone_ = true;
    settled_.notify_all();
  }
  bool wait_thread_gone(Clock::duration limit) {
    std::unique_lock g(mu_);
    return settled_.wait_for(g, limit, [&] { return thread_gone_; });
  }

 private:
  struct Open {
    std::uint32_t ticket = 0;
    std::optional<Verdict> verdict;
  };

  void require_locked(std::size_t bank, std::uint32_t ticket) const {
    if (bank >= open_.size()) fail("no bank " + std::to_string(bank));
    if (ticket == 0 || open_[bank].ticket != ticket)
      fail(ticket_name(bank, ticket) + " is not the bank's current kick");
  }

  void remember(std::string text, bool permanent) {
    if (!fault_) fault_ = "NPU " + std::move(text);
    if (permanent) fault_permanent_ = true;
  }

  // The GPU's stream wait compares the flag word with >= the ticket.
  void raise_flag(std::size_t bank, std::uint32_t ticket) {
    __atomic_store_n(flags_[bank], ticket, __ATOMIC_RELEASE);
    flush_cache(flags_[bank], 64);
  }

  std::mutex mu_;
  std::condition_variable settled_;  // verdicts, the thread's exit
  std::condition_variable work_cv_;
  std::vector<Open> open_;
  std::vector<std::uint32_t*> flags_;
  std::optional<std::string> fault_;
  bool fault_permanent_ = false;
  std::uint64_t amnesty_ = 0;
  bool shutting_down_ = false;
  std::deque<Work> queue_;
  std::size_t capacity_ = 0;
  bool queue_closed_ = false;
  std::size_t submitted_ = 0;  // chains handed to the driver and not yet collected
  bool thread_gone_ = false;
  std::array<ShapeStats, kShapes> stats_{};
  std::chrono::milliseconds keepalive_{0};
  std::uint64_t settings_gen_ = 0;
  Counters counters_{};
};

// ---- The submit thread ---------------------------------------------------------------

struct BankMemory {
  std::uint8_t* a = nullptr;
  std::size_t a_size = 0;
  std::array<std::uint8_t*, kShapes> c{};
  std::array<std::size_t, kShapes> c_size{};
};

struct ResidentLayer {
  Shape shape = Shape::GdnIn;
  std::uint32_t k = kProgramK;
  std::uint32_t shift = 0;
  std::vector<std::vector<std::uint8_t>> panels;  // packed; emptied as they move to the NPU
};

struct ResidentMoeGroup {
  std::size_t group_id = 0;
  std::size_t experts = 0;
  std::size_t panels = 0;
  std::uint32_t pitch = 0;
  // Packed panels in [expert * panels + panel] order; emptied as they move to the NPU.
  std::vector<std::vector<std::uint8_t>> panels_data;
};

struct SubmitterSetup {
  Sys* sys = nullptr;
  std::shared_ptr<Gpu> gpu;
  std::shared_ptr<ProgramProvider> provider;
  std::shared_ptr<Ledger> ledger;
  Options options;
  std::vector<ResidentLayer> layers;
  std::vector<ResidentMoeGroup> moe_groups;
  std::uint32_t moe_shift = 0;
  std::vector<BankMemory> banks;
  std::uint32_t k = kProgramK;
  std::array<std::uint32_t, kShapes> full_rows{};
  std::vector<Program> loaded;  // the full-row programs read at open
  std::promise<void> started;
};

// Holds every driver object and runs on its own thread: takes posted work,
// waits for its A, submits its chain, collects the result.
class Submitter {
 public:
  explicit Submitter(SubmitterSetup& s)
      : ledger_(*s.ledger), gpu_(*s.gpu), provider_(*s.provider), opt_(s.options), nbanks_(s.banks.size()),
        k_(s.k), moe_shift_(s.moe_shift), full_rows_(s.full_rows), loaded_(std::move(s.loaded)),
        dev_(*s.sys, opt_.device_path) {
    dev_.map_heap();
    if (opt_.power) apply_power(*opt_.power);
    qos_.priority = opt_.priority;
    // The arenas' BOs are arguments of every command, so they come first.
    for (const BankMemory& m : s.banks) {
      a_bos_.push_back(dev_.userptr_bo(m.a, m.a_size));
      for (std::size_t sh = 0; sh < kShapes; ++sh) c_bos_.push_back(dev_.userptr_bo(m.c[sh], m.c_size[sh]));
    }
    // Weight panels go into SHMEM BOs; each host copy is freed once copied.
    for (ResidentLayer& l : s.layers) {
      layers_.push_back({l.shape, l.k, l.shift, b_bos_.size(), l.panels.size()});
      for (auto& panel : l.panels) {
        Bo bo = dev_.shmem_bo(panel.size());
        std::memcpy(bo.host(), panel.data(), panel.size());
        bo.flush();
        b_bos_.push_back(std::move(bo));
        std::vector<std::uint8_t>().swap(panel);
      }
      std::vector<std::vector<std::uint8_t>>().swap(l.panels);
    }
    std::vector<ResidentLayer>().swap(s.layers);
    // Pack each MoE group's experts contiguously into ONE SHMEM BO.
    const std::size_t panel_bytes = chain_b_panel_bytes(k_);
    for (ResidentMoeGroup& g : s.moe_groups) {
      const std::size_t total = g.experts * g.panels * panel_bytes;
      Bo bo = dev_.shmem_bo(total);
      std::uint8_t* dst = bo.host();
      for (std::size_t i = 0; i < g.panels_data.size(); ++i) {
        auto& panel = g.panels_data[i];
        std::memcpy(dst + i * panel_bytes, panel.data(), panel_bytes);
        std::vector<std::uint8_t>().swap(panel);
      }
      bo.flush();
      std::vector<std::vector<std::uint8_t>>().swap(g.panels_data);
      moe_groups_.push_back({g.group_id, g.experts, g.panels, g.pitch, panel_bytes});
      moe_b_bos_.push_back(std::move(bo));
    }
    std::vector<ResidentMoeGroup>().swap(s.moe_groups);
    release_host_heap();
    // Ensure contexts_[0] is initialized for Shape::GdnIn when MoE groups are
    // present (even if there are no dense GdnIn layers), and pre-allocate
    // reusable per-bank grouped CMD/Chain slots.
    if (!moe_groups_.empty()) {
      (void)program(Shape::GdnIn, full_rows_[shape_index(Shape::GdnIn)]);
      grouped_slots_.resize(nbanks_);
      for (GroupedSlot& slot : grouped_slots_) {
        slot.commands.reserve(kMaxGroupedCommands);
        for (std::size_t i = 0; i < kMaxGroupedCommands; ++i)
          slot.commands.push_back(std::make_unique<Command>(dev_));
        slot.chains.reserve(kMaxGroupedChains);
        for (std::size_t i = 0; i < kMaxGroupedChains; ++i)
          slot.chains.push_back(std::make_unique<Chain>(dev_));
      }
    }
    // Build the full-row chain of every layer and bank now, so the first kick
    // does not pay for it.
    for (std::size_t l = 0; l < layers_.size(); ++l)
      for (std::size_t b = 0; b < nbanks_; ++b) chain(l, b, full_rows_[shape_index(layers_[l].shape)], false);
    base_contexts_ = contexts_.size();
    // The pages are fresh zeros; write back whatever setup left in the CPU
    // caches, once.
    for (const Bo& bo : a_bos_) bo.flush();
    for (const Bo& bo : c_bos_) bo.flush();
  }

  void loop() {
    last_activity_ = Clock::now();
    for (;;) {
      if (!next_ && running_.size() < opt_.queue) {
        bool closed = false;
        const bool idle = running_.empty();
        next_ = ledger_.take(idle, idle ? keepalive_due() : std::nullopt, &closed);
        if (!next_ && idle) {
          if (closed) return;  // queue closed, nothing left on the NPU
          keep_alive();        // idle for the keep-alive interval (or its setting changed)
          continue;
        }
      }
      if (next_ && try_submit()) continue;
      if (!running_.empty()) collect();
    }
  }

 private:
  struct Layer {
    Shape shape;
    std::uint32_t k;
    std::uint32_t shift;
    std::size_t first_b;
    std::size_t panels;
  };
  struct MoeGroup {
    std::size_t group_id = 0;
    std::size_t experts = 0;
    std::size_t panels = 0;
    std::uint32_t pitch = 0;
    std::size_t panel_bytes = 0;
  };
  struct GroupedSlot {
    std::vector<std::unique_ptr<Command>> commands;
    std::vector<std::unique_ptr<Chain>> chains;
  };
  struct Loaded {
    Shape shape;
    std::uint32_t rows;
    Program info;  // no PDI, no streams
    std::size_t context;
    std::vector<Bo> normal, full;
  };
  struct BuiltChain {
    std::vector<std::unique_ptr<Command>> commands;
    std::unique_ptr<Chain> chain;
    std::size_t context = 0;
    bool lean = false;  // its streams assume a clean context
    bool full = false;  // it runs the program's recovery streams
  };
  struct Running {
    Work work;
    std::size_t context = 0;
    std::vector<const Chain*> chains;  // 1 for dense, 1..kMaxGroupedChains for grouped
    std::uint64_t point = 0;           // timeline point of the final submitted chain
    Clock::time_point submitted;
  };

  // When the next keep-alive query is due, or nothing when it is off.
  std::optional<Clock::time_point> keepalive_due() {
    if (keepalive_broken_) return std::nullopt;
    const std::chrono::milliseconds ms = ledger_.keepalive();
    if (ms.count() <= 0) return std::nullopt;
    return last_activity_ + ms;
  }

  // A firmware query: the driver resumes the device for it and restarts its
  // autosuspend timer, so an idle NPU stays out of runtime suspend. A refused
  // query is printed once and turns the keep-alive off.
  void keep_alive() {
    const std::optional<Clock::time_point> due = keepalive_due();
    if (!due || Clock::now() < *due) return;  // woken early (a setting changed)
    try {
      (void)dev_.firmware_version();
      ledger_.count(&Counters::keepalives);
    } catch (const std::exception& e) {
      keepalive_broken_ = true;
      std::fprintf(stderr, "strix-npu: keep-alive query failed, keep-alive off: %s\n", e.what());
    }
    last_activity_ = Clock::now();
  }

  void apply_power(PowerMode mode) {
    try {
      const PowerMode was = dev_.power_mode();
      if (was == mode) return;
      dev_.set_power_mode(mode);
      power_back_.dev = &dev_;
      power_back_.mode = was;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "strix-npu: power mode %s not set: %s\n", power_mode_name(mode), e.what());
    }
  }

  // The hardware context configured with this program's PDI; programs with the
  // same PDI bytes share one.
  std::size_t context(const Program& p) {
    for (std::size_t i = 0; i < contexts_.size(); ++i)
      if (context_pdi_[i] == p.pdi && context_tiles_[i] == p.num_tiles) return i;
    if (base_contexts_ && contexts_.size() >= base_contexts_ + kMaxRowVariants)
      fail("a program for " + std::to_string(p.rows) + " rows would need more than " +
           std::to_string(kMaxRowVariants) + " extra hardware contexts");
    Bo pdi = dev_.dev_bo(p.pdi);
    auto ctx = std::make_unique<HwCtx>(dev_, p.num_tiles, p.max_opc, qos_);
    ctx->config_cu(pdi);
    pdi_bos_.push_back(std::move(pdi));
    context_pdi_.push_back(p.pdi);
    context_tiles_.push_back(p.num_tiles);
    // Lean streams are valid on a fresh context only if loading the PDI leaves
    // the state they assume.
    needs_full_.push_back(p.streams_lean && !p.lean_after_load);
    last_k_.push_back(0);
    contexts_.push_back(std::move(ctx));
    return contexts_.size() - 1;
  }

  Loaded& program(Shape shape, std::uint32_t rows) {
    for (Loaded& l : programs_)
      if (l.shape == shape && l.rows == rows) return l;
    Program p;
    const auto it = std::find_if(loaded_.begin(), loaded_.end(),
                                 [&](const Program& q) { return q.shape == shape && q.rows == rows; });
    if (it != loaded_.end()) {
      p = std::move(*it);
      loaded_.erase(it);
    } else {
      p = provider_.load(shape, rows);
    }
    validate_program(p, shape, rows, k_);
    Loaded l{shape, rows, {}, context(p), {}, {}};
    for (const auto& s : p.streams) l.normal.push_back(dev_.dev_bo(s));
    for (const auto& s : p.recovery) l.full.push_back(dev_.dev_bo(s));
    p.pdi.clear();
    p.streams.clear();
    p.recovery.clear();
    l.info = std::move(p);
    programs_.push_back(std::move(l));
    return programs_.back();
  }

  // Layer `l`'s chain on `bank` with the program of `rows` rows: per panel one
  // command over the bank's A, the panel's weights and the panel's columns of
  // the bank's C. `mode`: 0 = fast lean (K unchanged, omits K tables/mem BDs),
  // 1 = k-switch lean (panel 0 writes K tables/mem BDs, panels 1..P-1 fast lean),
  // 2 = full recovery. Cached.
  BuiltChain& chain(std::size_t l, std::size_t bank, std::uint32_t rows, int mode) {
    const Layer& layer = layers_.at(l);
    Loaded& prog = program(layer.shape, rows);
    if (!provider_.shared_pdi() && mode == 0) mode = 1;
    if (mode == 2 && !prog.info.streams_lean) mode = 1;
    const auto key = std::make_tuple(l, bank, rows, mode);
    if (const auto it = chains_.find(key); it != chains_.end()) return it->second;
    const Bo& a = a_bos_.at(bank);
    const Bo& c = c_bos_.at(bank * kShapes + shape_index(layer.shape));
    const bool custom_k = layer.k != k_;
    const std::uint64_t a_need = custom_k ? chain_a_bytes(rows, layer.k) : prog.info.a_bytes;
    const std::uint64_t b_need = custom_k ? chain_b_panel_bytes(layer.k) : prog.info.b_bytes;
    if (a_need > a.size()) fail("the program reads more A than the arena holds");
    const bool full = mode == 2;
    BuiltChain built;
    built.context = prog.context;
    built.lean = prog.info.streams_lean && !full;
    built.full = full;
    const bool use_fast_api = provider_.shared_pdi() && prog.info.streams_lean;
    const Bo* p0_stream = nullptr;
    const Bo* rest_stream = nullptr;
    if (use_fast_api) {
      if (mode == 2) {
        p0_stream = &grouped_stream_bo(rows, layer.k, prog.info.pitch, layer.shift, 2);
        rest_stream = &grouped_stream_bo(rows, layer.k, prog.info.pitch, layer.shift, 0);
      } else if (mode == 1) {
        p0_stream = &grouped_stream_bo(rows, layer.k, prog.info.pitch, layer.shift, 1);
        rest_stream = &grouped_stream_bo(rows, layer.k, prog.info.pitch, layer.shift, 0);
      } else {
        p0_stream = &grouped_stream_bo(rows, layer.k, prog.info.pitch, layer.shift, 0);
        rest_stream = p0_stream;
      }
    }
    const std::vector<Bo>& streams = full ? prog.full : prog.normal;
    std::vector<const Command*> order;
    for (std::size_t p = 0; p < layer.panels; ++p) {
      const std::uint64_t c_at = prog.info.c_offset.at(p);
      if (c_at > c.size() || prog.info.c_span > c.size() - c_at) fail("panel output falls outside the C arena");
      const Bo& b = b_bos_.at(layer.first_b + p);
      if (b.size() != b_need) fail("weight panel and program disagree on the panel size");
      const ArgRef args[3] = {{&a, 0}, {&b, 0}, {&c, c_at}};
      const Bo& stream_bo =
          use_fast_api ? *(p == 0 ? p0_stream : rest_stream)
                       : (streams.size() == 1 ? streams[0] : streams.at(p));
      built.commands.push_back(std::make_unique<Command>(dev_, stream_bo, args));
      order.push_back(built.commands.back().get());
    }
    built.chain = std::make_unique<Chain>(dev_, order);
    return chains_.emplace(key, std::move(built)).first->second;
  }

  // Whether the GPU has finished writing A (its event after the writes makes
  // them visible to the NPU's DMA; nothing else is synchronised). `wait` false
  // asks once.
  bool a_written(const Work& w, bool wait) {
    if (!wait) return gpu_.event_query(w.a_ready);
    if (opt_.relay_block) {
      // The blocking relay, bounded: a coarse poll instead of an unbounded
      // event_synchronize, which a lost event or a closing runtime could park
      // on for good. Same kHostWaitLimit and shutdown checks as the poll below.
      while (!gpu_.event_query(w.a_ready)) {
        if (Clock::now() - w.kicked_at >= kHostWaitLimit) fail("the GPU did not finish writing A within 3 s");
        if (ledger_.shutting_down()) fail("the runtime closed while the GPU was still writing A");
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
      return true;
    }
    while (!gpu_.event_query(w.a_ready)) {
      if (Clock::now() - w.kicked_at >= kHostWaitLimit) fail("the GPU did not finish writing A within 3 s");
      if (ledger_.shutting_down()) fail("the runtime closed while the GPU was still writing A");
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    return true;
  }

  // `mode`: 0 = fast lean (no K tables/mem BDs), 1 = k-switch lean, 2 = full recovery.
  const Bo& grouped_stream_bo(std::uint32_t rows, std::uint32_t k, std::uint32_t pitch, std::uint32_t shift,
                              int mode) {
    const auto key = std::make_tuple(rows, k, pitch, shift, mode);
    if (const auto it = stream_bos_.find(key); it != stream_bos_.end()) return it->second;
    const std::vector<std::uint8_t> bytes =
        mode == 2 ? provider_.full_stream(rows, pitch, shift, k)
                  : provider_.lean_stream(rows, pitch, shift, k, mode == 1);
    return stream_bos_.emplace(key, dev_.dev_bo(bytes)).first->second;
  }

  // Hands the staged work to the driver. True when the stage is free again
  // (submitted, or settled as failed); false when it waits for its A or for a
  // chain of another context to finish.
  bool try_submit() {
    const std::size_t bank = next_->bank;
    const std::uint32_t ticket = next_->ticket;
    try {
      if (broken_ && ledger_.amnesty() != broken_amnesty_) broken_.reset();  // clear_error() forgave it
      if (broken_) fail("not submitted after an earlier failure: " + *broken_);
      if (ledger_.shutting_down()) fail("the runtime closed before the chain ran");
      if (!a_written(*next_, running_.empty())) return false;
      // After any idle gap (>= 500 ms) amdxdna may have runtime-suspended and
      // reloaded the all-zero PDI (resetting cores, routing, and locks cleanly
      // while wiping resident K tables and mem-tile BDs). Clearing `last_k_`
      // forces mode 1 (`include_k_state=true`) on the next panel 0.
      if (running_.empty() && last_activity_ != Clock::time_point{} &&
          Clock::now() - last_activity_ >= std::chrono::milliseconds(500)) {
        std::fill(last_k_.begin(), last_k_.end(), 0u);
      }
      if (next_->grouped) {
        const std::size_t ctx = 0;
        if (!running_.empty() && running_.back().context != ctx) return false;
        const MoeGroup& group = moe_groups_.at(next_->group_idx);
        GroupedSlot& slot = grouped_slots_.at(bank);
        const Bo& a = a_bos_.at(bank);
        const Bo& b = moe_b_bos_.at(next_->group_idx);
        const Bo& c = c_bos_.at(bank * kShapes + shape_index(Shape::GdnIn));
        const bool do_recovery = needs_full_[ctx];
        std::size_t cmd_idx = 0;
        for (const GroupedItem& item : next_->items) {
          const std::uint64_t a_need = chain_a_bytes(item.rows, k_);
          const std::uint64_t c_need = std::uint64_t{item.rows} * group.pitch * 2;
          if (item.a_off > a.size() || a_need > a.size() - item.a_off)
            fail("grouped item A range falls outside the A arena");
          if (item.c_off > c.size() || c_need > c.size() - item.c_off)
            fail("grouped item C range falls outside the C arena");
          for (std::size_t p = 0; p < group.panels; ++p) {
            const int smode =
                cmd_idx == 0 ? (do_recovery ? 2 : (last_k_[ctx] == k_ ? 0 : 1)) : 0;
            const Bo& stream_bo = grouped_stream_bo(item.rows, k_, group.pitch, moe_shift_, smode);
            const std::uint64_t b_off = (std::uint64_t{item.expert} * group.panels + p) * group.panel_bytes;
            const std::uint64_t c_off = item.c_off + std::uint64_t{p} * kChainPanelN * 2;
            const ArgRef args[3] = {{&a, item.a_off}, {&b, b_off}, {&c, c_off}};
            slot.commands[cmd_idx]->update(stream_bo, args);
            ++cmd_idx;
          }
        }
        std::vector<const Chain*> submitted_chains;
        std::size_t chunk_idx = 0;
        for (std::size_t start = 0; start < cmd_idx; start += kMaxChainCommands, ++chunk_idx) {
          const std::size_t count = std::min(kMaxChainCommands, cmd_idx - start);
          std::array<const Command*, kMaxChainCommands> ptrs{};
          for (std::size_t i = 0; i < count; ++i) ptrs[i] = slot.commands[start + i].get();
          slot.chains[chunk_idx]->update(std::span<const Command* const>(ptrs.data(), count));
          submitted_chains.push_back(slot.chains[chunk_idx].get());
        }
        if (last_context_ && *last_context_ != ctx) ledger_.count(&Counters::context_switches);
        last_context_ = ctx;
        if (do_recovery) ledger_.count(&Counters::full_chains);
        Running r{std::move(*next_), ctx, std::move(submitted_chains), 0, Clock::now()};
        ledger_.count_submitted(1);
        std::size_t submitted_count = 0;
        try {
          for (const Chain* ch : r.chains) {
            r.point = contexts_[ctx]->submit(ch->bo(), ch->handles());
            ++submitted_count;
          }
        } catch (...) {
          if (submitted_count > 0) {
            needs_full_[ctx] = true;
            last_k_[ctx] = 0;
            try {
              (void)contexts_[ctx]->wait(r.point, static_cast<std::uint64_t>(opt_.watchdog.count()));
            } catch (...) {
            }
          }
          ledger_.count_submitted(-1);
          throw;
        }
        needs_full_[ctx] = false;
        last_k_[ctx] = k_;
        running_.push_back(std::move(r));
      } else {
        const Layer& layer = layers_.at(next_->slot);
        Loaded& prog = program(layer.shape, next_->rows);
        const std::size_t ctx = prog.context;
        if (!running_.empty() && running_.back().context != ctx) return false;
        // After a failure, or on a context whose PDI leaves no lean state, this
        // chain runs the full streams; otherwise use fast lean when K is unchanged
        // or k-switch lean (panel 0 writes K tables/mem BDs) when K changes.
        const int mode = (prog.info.streams_lean && needs_full_[ctx])
                             ? 2
                             : (provider_.shared_pdi() && last_k_[ctx] == layer.k ? 0 : 1);
        BuiltChain* c = &chain(next_->slot, bank, next_->rows, mode);
        if (last_context_ && *last_context_ != ctx) ledger_.count(&Counters::context_switches);
        last_context_ = ctx;
        if (!c->lean && c->full) ledger_.count(&Counters::full_chains);
        Running r{std::move(*next_), ctx, {c->chain.get()}, 0, Clock::now()};
        ledger_.count_submitted(1);
        try {
          r.point = contexts_[ctx]->submit(c->chain->bo(), c->chain->handles());
        } catch (...) {
          ledger_.count_submitted(-1);
          throw;
        }
        needs_full_[ctx] = false;
        last_k_[ctx] = layer.k;
        running_.push_back(std::move(r));
      }
    } catch (const std::exception& e) {
      if (!broken_) broken_amnesty_ = ledger_.amnesty();
      broken_ = e.what();
      ledger_.settle(bank, ticket, Verdict::failed(e.what()));
    }
    next_.reset();
    return true;
  }

  // Waits a while for the oldest running chain. The watchdog runs from the
  // later of its submission and the previous chain's end.
  void collect() {
    Running& r = running_.front();
    const Clock::time_point began = std::max(r.submitted, previous_end_);
    const Clock::time_point limit = began + opt_.watchdog;
    const std::string overdue =
        "the NPU chain did not finish within the " +
        std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(opt_.watchdog).count()) + " ms watchdog";
    Verdict v;
    bool overran = false;
    try {
      Clock::time_point now = Clock::now();
      if (now >= limit) {
        overran = true;
        fail(overdue);
      }
      auto budget = std::chrono::duration_cast<std::chrono::nanoseconds>(limit - now);
      // While there is more to submit, come back often.
      if (next_ || running_.size() < opt_.queue) budget = std::min(budget, std::chrono::nanoseconds(200'000));
      const bool finished = contexts_[r.context]->wait(
          r.point, static_cast<std::uint64_t>(std::max<std::int64_t>(budget.count(), 1)));
      now = Clock::now();
      if (!finished && now < limit) return;  // ask again later
      // A chain that finished is settled as finished: host clock jitter past
      // the watchdog must not fail a chain the NPU completed.
      if (!finished) {
        overran = true;
        fail(overdue);
      }
      for (const Chain* ch : r.chains) {
        if (const std::uint32_t st = ch->state(); st != ert::kStateCompleted)
          fail("the NPU chain ended in ERT state " + std::to_string(st) + " at command " +
               std::to_string(ch->error_index()));
      }
      // The transaction stream ends by syncing the NPU's C writes to memory.
      v.ok = true;
      v.busy_ns = to_ns(now - began);
      v.latency_ns = to_ns(now - r.work.kicked_at);
    } catch (const std::exception& e) {
      broken_ = e.what();
      broken_amnesty_ = ledger_.amnesty();
      v = Verdict::failed(e.what(), overran);
      needs_full_[r.context] = true;  // the context may have stopped mid-chain
      last_k_[r.context] = 0;
    }
    previous_end_ = Clock::now();
    last_activity_ = previous_end_;
    if (v.ok) ledger_.add_stats(r.work.shape, v);
    ledger_.settle(r.work.bank, r.work.ticket, std::move(v));
    ledger_.count_submitted(-1);
    running_.pop_front();
  }

  Ledger& ledger_;
  Gpu& gpu_;
  ProgramProvider& provider_;
  Options opt_;
  std::size_t nbanks_;
  std::uint32_t k_;
  std::uint32_t moe_shift_ = 0;
  std::array<std::uint32_t, kShapes> full_rows_;
  std::vector<Program> loaded_;
  Qos qos_;
  std::vector<Layer> layers_;
  std::vector<MoeGroup> moe_groups_;
  std::size_t base_contexts_ = 0;
  std::optional<Work> next_;
  std::deque<Running> running_;
  std::optional<std::string> broken_;  // a failure this thread saw; later work fails until forgiven
  std::uint64_t broken_amnesty_ = 0;
  Clock::time_point previous_end_{};
  Clock::time_point last_activity_{};  // the last chain's end or keep-alive query
  bool keepalive_broken_ = false;
  std::optional<std::size_t> last_context_;

  struct PowerBack {
    Device* dev = nullptr;
    PowerMode mode = PowerMode::Default;
    ~PowerBack() {
      if (!dev) return;
      try {
        dev->set_power_mode(mode);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-npu: power mode not put back: %s\n", e.what());
      }
    }
  };

  // Members below are destroyed in reverse order, also when the constructor
  // throws: contexts first (destroying a context ends its jobs, after which the
  // BOs they reference may go), then chains/grouped slots, BOs and PDIs, the
  // power mode, and the device last.
  Device dev_;
  PowerBack power_back_;
  std::vector<Bo> pdi_bos_;
  std::vector<std::vector<std::uint8_t>> context_pdi_;
  std::vector<std::uint32_t> context_tiles_;
  std::vector<bool> needs_full_;  // the next chain on that context runs the recovery streams
  std::vector<std::uint32_t> last_k_;  // last K submitted on each context (0 = none/reset)
  std::deque<Loaded> programs_;
  std::vector<Bo> a_bos_, c_bos_, b_bos_;
  std::vector<Bo> moe_b_bos_;
  std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, int>, Bo> stream_bos_;
  std::map<std::tuple<std::size_t, std::size_t, std::uint32_t, int>, BuiltChain> chains_;
  std::vector<GroupedSlot> grouped_slots_;
  std::vector<std::unique_ptr<HwCtx>> contexts_;
};

void submit_thread(SubmitterSetup setup) {
  Ledger& ledger = *setup.ledger;
  std::unique_ptr<Submitter> s;
  try {
    setup.gpu->select_device();
    s = std::make_unique<Submitter>(setup);
    setup.started.set_value();
  } catch (...) {
    s.reset();
    setup.started.set_exception(std::current_exception());
  }
  if (s) {
    try {
      s->loop();
    } catch (const std::exception& e) {
      ledger.shut_down(std::string("the submit thread failed: ") + e.what());
    }
    // Nothing may wait on a flag once the contexts and BOs are gone.
    ledger.shut_down("the submit thread ended before the chain ran");
    s.reset();
  }
  ledger.mark_thread_gone();
}

// What the runtime knows about a bank on the host side.
enum class BankUse {
  Unused,    // never kicked
  Kicked,    // its last kick has GPU readers that have not retired
  Retired,   // retire() was called; the readers may still be running
  Prepared,  // prepare_bank() ordered the next producer after them
};

struct BankBuffers {
  BankBuffers(Sys& sys, Gpu& gpu, std::size_t a_bytes, const std::array<std::size_t, kShapes>& c_bytes)
      : a(sys, gpu, a_bytes), c{SharedRegion(sys, gpu, c_bytes[0]), SharedRegion(sys, gpu, c_bytes[1])},
        flag(sys, gpu, kSmallPage), a_ready(gpu), c_read(gpu), readers_done(gpu) {}
  SharedRegion a;
  std::array<SharedRegion, kShapes> c;
  SharedRegion flag;  // first word: the last settled ticket
  GpuEvent a_ready, c_read, readers_done;
  BankUse use = BankUse::Unused;
  std::uint32_t ticket = 0;
};

Program without_payload(Program p) {
  p.pdi.clear();
  p.streams.clear();
  p.recovery.clear();
  return p;
}

}  // namespace

// ---- Runtime ---------------------------------------------------------------------

struct Runtime::Impl {
  struct MoeGroupInfo {
    std::size_t group_id = 0;
    std::size_t experts = 0;
    std::size_t panels = 0;
    std::uint32_t pitch = 0;
    std::vector<float> scales;  // flat [experts * pitch], 0 past n_live
  };

  Sys* sys = nullptr;
  std::shared_ptr<Gpu> gpu;
  std::shared_ptr<ProgramProvider> provider;
  Options options;
  std::size_t rows_max = 0;
  std::uint32_t k = kProgramK;
  std::array<std::uint32_t, kShapes> full_rows{};  // 0: no layers of that shape
  std::size_t a_bytes = 0;
  std::array<std::size_t, kShapes> c_bytes{};
  std::vector<std::unique_ptr<BankBuffers>> banks;
  std::vector<std::pair<std::size_t, Shape>> layers;  // resident (layer, shape), in builder order
  std::vector<std::vector<float>> scales;             // per entry of `layers`
  std::vector<std::size_t> panels;                    // per entry of `layers`: panels its chains run
  std::vector<std::uint32_t> layer_shifts;            // per entry of `layers`: resolved right-shift
  std::vector<MoeGroupInfo> moe_groups;               // sorted by group_id
  std::uint32_t moe_shift = 0;
  std::size_t moe_pinned_bytes = 0;
  std::shared_ptr<Ledger> ledger;
  std::thread thread;
  bool closed = false;

  std::mutex mu;  // banks' host state, row variants, program infos
  std::vector<std::pair<Shape, std::uint32_t>> variants;  // (shape, padded rows) served
  std::map<std::pair<Shape, std::uint32_t>, bool> available;
  std::map<std::pair<Shape, std::uint32_t>, Program> infos;

  BankBuffers& bank(std::size_t i) const {
    if (i >= banks.size()) fail("no bank " + std::to_string(i));
    return *banks[i];
  }
  std::size_t slot(std::size_t layer, Shape shape) const {
    const auto it = std::find(layers.begin(), layers.end(), std::make_pair(layer, shape));
    if (it == layers.end()) fail("layer " + std::to_string(layer) + " " + shape_name(shape) + " is not resident");
    return static_cast<std::size_t>(it - layers.begin());
  }
  std::size_t moe_group_index(std::size_t group_id) const {
    for (std::size_t i = 0; i < moe_groups.size(); ++i)
      if (moe_groups[i].group_id == group_id) return i;
    fail("moe group " + std::to_string(group_id) + " is not resident");
  }
  void setup(Builder&& builder, std::size_t nbanks);
};

std::unique_ptr<Runtime> Runtime::open(Builder&& builder, std::shared_ptr<Gpu> gpu, Sys& sys,
                                       std::shared_ptr<ProgramProvider> provider, std::size_t banks,
                                       const Options& options) {
  if (options.watchdog <= std::chrono::nanoseconds::zero() || options.watchdog > kHostWaitLimit)
    fail("the chain watchdog must be more than 0 and at most 3000 ms");
  if (options.queue < 1 || options.queue > 4) fail("STRIX_NPU_QUEUE must be 1..4");
  if (banks == 0) fail("the runtime needs one bank or more");
  if (builder.layers().empty() && builder.moe_experts().empty())
    fail("the builder holds no layers or MoE experts");
  if (!gpu || !provider) fail("the runtime needs the GPU interface and a program provider");
  std::unique_ptr<Runtime> rt(new Runtime());
  rt->impl_ = std::make_unique<Impl>();
  Impl& m = *rt->impl_;
  m.sys = &sys;
  m.gpu = std::move(gpu);
  m.provider = std::move(provider);
  m.options = options;
  m.setup(std::move(builder), banks);
  return rt;
}

void Runtime::Impl::setup(Builder&& builder, std::size_t nbanks) {
  rows_max = builder.rows_max();
  k = static_cast<std::uint32_t>(builder.k());
  provider->request_k(k);

  // Validate MoE groups up front (contiguous experts 0..E-1, consistent n_live)
  // before loading programs or opening devices.
  std::map<std::size_t, std::vector<MoeExpertWeight*>> moe_by_group;
  for (MoeExpertWeight& e : builder.moe_experts()) moe_by_group[e.group_id].push_back(&e);
  for (auto& [gid, list] : moe_by_group) {
    std::sort(list.begin(), list.end(),
              [](const MoeExpertWeight* a, const MoeExpertWeight* b) { return a->expert < b->expert; });
    const std::size_t n_live = list[0]->weight.n_live;
    for (std::size_t i = 0; i < list.size(); ++i) {
      if (list[i]->expert != i)
        fail("moe group " + std::to_string(gid) + ": experts must be contiguous 0.." +
             std::to_string(list.size() - 1));
      if (list[i]->weight.n_live != n_live || n_live == 0 || n_live > shape_pitch(Shape::GdnIn))
        fail("moe group " + std::to_string(gid) + ": invalid or mismatched n_live");
    }
  }
  const bool have_moe = !moe_by_group.empty();
  moe_shift = builder.moe_shift();

  // Each shape with layers (plus Shape::GdnIn whenever MoE groups exist so
  // contexts_[0] and c_arena[0] exist): its full-row program sets the arena
  // sizes and the panel count of its layers.
  std::vector<Program> loaded;
  std::array<std::size_t, kShapes> which{};
  for (std::size_t si = 0; si < kShapes; ++si) {
    const Shape shape = static_cast<Shape>(si);
    const bool has_dense = std::any_of(builder.layers().begin(), builder.layers().end(),
                                       [&](const LayerWeights& l) { return l.shape == shape; });
    if (!has_dense && !(si == 0 && have_moe)) continue;
    provider->request_shift(shape, has_dense ? builder.shift(shape) : moe_shift);
    const std::uint32_t rows = provider->padded_rows(shape, static_cast<std::uint32_t>(rows_max));
    Program p = provider->load(shape, rows);
    validate_program(p, shape, rows, k);
    full_rows[si] = rows;
    a_bytes = std::max<std::size_t>(a_bytes, p.a_bytes);
    c_bytes[si] = p.c_bytes;
    infos[{shape, rows}] = without_payload(p);
    which[si] = loaded.size();
    loaded.push_back(std::move(p));
  }
  a_bytes = std::max(a_bytes, builder.moe_min_a_bytes());
  c_bytes[0] = std::max(c_bytes[0], builder.moe_min_c_bytes());

  std::vector<ResidentLayer> resident;
  for (LayerWeights& l : builder.layers()) {
    const Program& p = loaded[which[shape_index(l.shape)]];
    if (l.weight.n_live > p.pitch)
      fail("layer " + std::to_string(l.layer) + " " + shape_name(l.shape) + " has " +
           std::to_string(l.weight.n_live) + " output columns, its program " + std::to_string(p.pitch));
    // Only the panels holding live columns: a chain of fewer commands, and
    // fewer resident panels.
    const auto lk = static_cast<std::uint32_t>(l.weight.k);
    if (lk != k && !provider->shared_pdi())
      fail("layer " + std::to_string(l.layer) + ": per-layer k=" + std::to_string(lk) +
           " requires BuiltinProvider (shared PDI)");
    const int forced_shift = builder.shift_override(l.shape);
    const std::uint32_t lshift =
        (forced_shift < 0 && provider->shared_pdi())
            ? shift_for(127 * l.weight.max_column_l1)
            : p.shift;
    a_bytes = std::max<std::size_t>(a_bytes, chain_a_bytes(p.rows, lk));
    const std::size_t live_panels = (l.weight.n_live + p.panel_n - 1) / p.panel_n;
    resident.push_back({l.shape, lk, lshift, pack_chain_layer(l.weight, live_panels)});
    panels.push_back(live_panels);
    layer_shifts.push_back(lshift);
    layers.emplace_back(l.layer, l.shape);
    scales.push_back(column_scales(l.weight, p.pitch));
    std::vector<std::int8_t>().swap(l.weight.codes);  // in the panels now
    std::vector<float>().swap(l.weight.scales);
  }
  std::vector<LayerWeights>().swap(builder.layers());

  std::vector<ResidentMoeGroup> resident_moe;
  const std::size_t panel_bytes = chain_b_panel_bytes(k);
  for (auto& [gid, list] : moe_by_group) {
    const std::size_t n_live = list[0]->weight.n_live;
    const std::size_t group_panels = (n_live + kChainPanelN - 1) / kChainPanelN;
    const std::uint32_t group_pitch = static_cast<std::uint32_t>(group_panels * kChainPanelN);
    ResidentMoeGroup rg;
    rg.group_id = gid;
    rg.experts = list.size();
    rg.panels = group_panels;
    rg.pitch = group_pitch;
    rg.panels_data.reserve(list.size() * group_panels);
    MoeGroupInfo info;
    info.group_id = gid;
    info.experts = list.size();
    info.panels = group_panels;
    info.pitch = group_pitch;
    info.scales.reserve(list.size() * group_pitch);
    for (MoeExpertWeight* e : list) {
      auto expert_panels = pack_chain_layer(e->weight, group_panels);
      for (auto& p : expert_panels) rg.panels_data.push_back(std::move(p));
      auto sc = column_scales(e->weight, group_pitch);
      info.scales.insert(info.scales.end(), sc.begin(), sc.end());
      std::vector<std::int8_t>().swap(e->weight.codes);
      std::vector<float>().swap(e->weight.scales);
    }
    moe_pinned_bytes += list.size() * group_panels * panel_bytes;
    moe_groups.push_back(std::move(info));
    resident_moe.push_back(std::move(rg));
  }
  std::vector<MoeExpertWeight>().swap(builder.moe_experts());
  release_host_heap();
  // A shape without layers still gets a page per bank: every bank then has
  // the same set of BOs.
  std::array<std::size_t, kShapes> c_map{};
  std::size_t per_bank = align_up(a_bytes, kSmallPage);
  for (std::size_t s = 0; s < kShapes; ++s) {
    c_map[s] = std::max(c_bytes[s], kSmallPage);
    per_bank += align_up(c_map[s], kSmallPage);
  }
  // The driver pins the arenas against RLIMIT_MEMLOCK: check before mapping.
  ensure_pin_headroom(*sys, nbanks * per_bank);

  std::vector<std::uint32_t*> flags;
  SubmitterSetup s;
  for (std::size_t b = 0; b < nbanks; ++b) {
    banks.push_back(std::make_unique<BankBuffers>(*sys, *gpu, a_bytes, c_map));
    const BankBuffers& bb = *banks.back();
    flags.push_back(reinterpret_cast<std::uint32_t*>(bb.flag.data()));
    BankMemory mem;
    mem.a = bb.a.data();
    mem.a_size = bb.a.size();
    for (std::size_t sh = 0; sh < kShapes; ++sh) {
      mem.c[sh] = bb.c[sh].data();
      mem.c_size[sh] = bb.c[sh].size();
    }
    s.banks.push_back(mem);
  }
  ledger = std::make_shared<Ledger>(nbanks, std::move(flags));
  ledger->set_capacity(nbanks);
  ledger->set_keepalive(options.keepalive);
  s.sys = sys;
  s.gpu = gpu;
  s.provider = provider;
  s.ledger = ledger;
  s.options = options;
  s.layers = std::move(resident);
  s.moe_groups = std::move(resident_moe);
  s.moe_shift = moe_shift;
  s.k = k;
  s.full_rows = full_rows;
  s.loaded = std::move(loaded);
  std::future<void> started = s.started.get_future();
  thread = std::thread(submit_thread, std::move(s));
  started.get();  // the thread's setup error, if any; ~Runtime joins it
  release_host_heap();
}

Runtime::Runtime() = default;

Runtime::~Runtime() {
  if (!impl_ || impl_->closed) return;
  try {
    close();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "strix-npu close: %s\n", e.what());
  }
}

ArenaView Runtime::a_arena(std::size_t bank) const {
  const BankBuffers& b = impl_->bank(bank);
  return {b.a.gpu_address(), b.a.data(), impl_->a_bytes};
}

ArenaView Runtime::c_arena(std::size_t bank, Shape shape) const {
  const SharedRegion& c = impl_->bank(bank).c[shape_index(shape)];
  return {c.gpu_address(), c.data(), impl_->c_bytes[shape_index(shape)]};
}

std::uint64_t Runtime::done_word(std::size_t bank) const { return impl_->bank(bank).flag.gpu_address(); }

std::size_t Runtime::chain_rows(Shape shape, std::size_t rows) {
  Impl& m = *impl_;
  std::uint32_t full = m.full_rows[shape_index(shape)];
  if (full == 0) full = m.provider->padded_rows(shape, static_cast<std::uint32_t>(m.rows_max));
  if (rows == 0 || rows >= full) return full;
  std::uint32_t want = m.provider->padded_rows(shape, static_cast<std::uint32_t>(rows));
  if (want >= full) return full;
  std::lock_guard g(m.mu);
  auto [it, fresh] = m.available.try_emplace({shape, want}, false);
  if (fresh) it->second = m.provider->has(shape, want);
  if (!it->second) return full;
  // When programs share one PDI across shapes/rows (BuiltinProvider), every
  // row count reuses the same hardware context so the extra-context cap does
  // not apply. Otherwise cap admitted variants at kMaxRowVariants.
  if (!m.provider->shared_pdi()) {
    const std::pair<Shape, std::uint32_t> variant{shape, want};
    if (std::find(m.variants.begin(), m.variants.end(), variant) != m.variants.end()) return want;
    if (m.variants.size() == kMaxRowVariants) return full;
    m.variants.push_back(variant);
  }
  return want;
}

Program Runtime::program_info(Shape shape, std::size_t rows) {
  Impl& m = *impl_;
  const auto r = static_cast<std::uint32_t>(chain_rows(shape, rows));
  {
    std::lock_guard g(m.mu);
    if (const auto it = m.infos.find({shape, r}); it != m.infos.end()) return it->second;
  }
  Program p = m.provider->load(shape, r);
  validate_program(p, shape, r, m.k);
  std::lock_guard g(m.mu);
  return m.infos.emplace(std::make_pair(shape, r), without_payload(std::move(p))).first->second;
}

const std::vector<float>& Runtime::layer_scales(std::size_t layer, Shape shape) const {
  return impl_->scales[impl_->slot(layer, shape)];
}

std::size_t Runtime::layer_panels(std::size_t layer, Shape shape) const {
  return impl_->panels[impl_->slot(layer, shape)];
}

std::uint32_t Runtime::layer_shift(std::size_t layer, Shape shape) const {
  return impl_->layer_shifts[impl_->slot(layer, shape)];
}

const std::vector<float>& Runtime::moe_scales(std::size_t group_id) const {
  return impl_->moe_groups[impl_->moe_group_index(group_id)].scales;
}

std::size_t Runtime::moe_experts(std::size_t group_id) const {
  return impl_->moe_groups[impl_->moe_group_index(group_id)].experts;
}

std::size_t Runtime::moe_panels(std::size_t group_id) const {
  return impl_->moe_groups[impl_->moe_group_index(group_id)].panels;
}

std::size_t Runtime::moe_pitch(std::size_t group_id) const {
  return impl_->moe_groups[impl_->moe_group_index(group_id)].pitch;
}

std::uint32_t Runtime::moe_shift() const { return impl_->moe_shift; }

std::size_t Runtime::moe_pinned_bytes() const { return impl_->moe_pinned_bytes; }

void Runtime::set_keepalive(std::chrono::milliseconds ms) {
  if (ms.count() < 0 || ms > std::chrono::hours(1)) fail("keep-alive must be 0..3600000 ms");
  impl_->ledger->set_keepalive(ms);
}

Counters Runtime::counters() const { return impl_->ledger->counters(); }

void Runtime::check_error() { impl_->ledger->throw_fault(); }

void Runtime::clear_error() { impl_->ledger->forgive(); }

std::uint64_t Runtime::wait_host(std::size_t bank, std::uint32_t seq) {
  const Verdict v = impl_->ledger->await(bank, seq, kHostWaitLimit);
  if (!v.ok) fail(v.why);
  return v.busy_ns;
}

void Runtime::prepare_bank(std::size_t bank, void* stream) {
  Impl& m = *impl_;
  BankBuffers& b = m.bank(bank);
  std::lock_guard g(m.mu);
  switch (b.use) {
    case BankUse::Unused:
      return;
    case BankUse::Kicked:
      fail("bank " + std::to_string(bank) + ": the readers of its last kick were not retired");
    case BankUse::Retired:
    case BankUse::Prepared:
      // The last kick has a result (a failure is kept until clear_error), and
      // the producer's A writes are ordered after the last C reader.
      m.ledger->await(bank, b.ticket, kHostWaitLimit);
      m.gpu->stream_wait_event(stream, b.readers_done.get());
      b.use = BankUse::Prepared;
  }
}

std::uint32_t Runtime::kick(std::size_t layer, Shape shape, std::size_t bank, std::size_t rows, void* stream) {
  Impl& m = *impl_;
  check_error();
  if (rows == 0 || rows > m.rows_max)
    fail("kick of " + std::to_string(rows) + " rows, the runtime takes 1.." + std::to_string(m.rows_max));
  const std::size_t slot = m.slot(layer, shape);
  BankBuffers& b = m.bank(bank);
  const auto program_rows = static_cast<std::uint32_t>(chain_rows(shape, rows));
  std::lock_guard g(m.mu);
  // Without prepare_bank, the previous readers must already have finished.
  if (b.use == BankUse::Kicked || (b.use == BankUse::Retired && !m.gpu->event_query(b.readers_done.get())))
    fail("bank " + std::to_string(bank) + ": the readers of its last kick were not retired");
  if (b.use != BankUse::Unused) m.ledger->await(bank, b.ticket, kHostWaitLimit);
  // Tickets only grow (the GPU compares with >=), so they must not wrap.
  if (b.ticket >= 0x7FFFFFFFu) fail("bank " + std::to_string(bank) + " has used all its tickets; reopen the runtime");
  const std::uint32_t ticket = b.ticket + 1;
  const Clock::time_point now = Clock::now();
  m.ledger->issue(bank, ticket);
  // From here the bank counts as used even if posting fails: the caller may
  // have queued GPU writes to its A arena already.
  b.ticket = ticket;
  b.use = BankUse::Kicked;
  try {
    m.gpu->event_record(b.a_ready.get(), stream);
    Work w;
    w.bank = bank;
    w.ticket = ticket;
    w.slot = slot;
    w.shape = shape;
    w.rows = program_rows;
    w.a_ready = b.a_ready.get();
    w.kicked_at = now;
    if (!m.ledger->post(w)) fail("the submit queue is full or closed");
  } catch (const std::exception& e) {
    // The kick did not return: its ticket is settled and the bank is retired,
    // not left Kicked, so the next prepare_bank (or kick) can order after the
    // A writes this stream may already hold.
    m.ledger->settle(bank, ticket, Verdict::failed(e.what()));
    b.use = BankUse::Retired;
    throw;
  }
  return ticket;
}

std::uint32_t Runtime::kick_grouped(std::size_t group_id, std::size_t bank,
                                    std::vector<GroupedItem> items, void* stream) {
  Impl& m = *impl_;
  check_error();
  const std::size_t group_idx = m.moe_group_index(group_id);
  const Impl::MoeGroupInfo& group = m.moe_groups[group_idx];
  BankBuffers& b = m.bank(bank);
  if (items.empty()) fail("kick_grouped: items must not be empty");
  const std::size_t total_cmds = items.size() * group.panels;
  if (total_cmds > kMaxGroupedCommands)
    fail("kick_grouped: " + std::to_string(total_cmds) + " commands exceeds kMaxGroupedCommands (" +
         std::to_string(kMaxGroupedCommands) + ")");
  const std::uint32_t kc = chain_kc(m.k);
  for (const GroupedItem& item : items) {
    if (item.expert >= group.experts)
      fail("kick_grouped: expert " + std::to_string(item.expert) + " out of range 0.." +
           std::to_string(group.experts - 1));
    if (item.rows == 0 || item.rows % kChainRows != 0)
      fail("kick_grouped: item rows " + std::to_string(item.rows) + " must be a positive multiple of 16");
    if ((chain_steps(item.rows, m.k) - kc) / kc > 256)
      fail("kick_grouped: item rows " + std::to_string(item.rows) + " exceeds B replay repeat limit");
    const std::uint64_t a_need = chain_a_bytes(item.rows, m.k);
    if (item.a_off > m.a_bytes || a_need > m.a_bytes - item.a_off)
      fail("kick_grouped: item A range falls outside the A arena");
    const std::uint64_t c_need = std::uint64_t{item.rows} * group.pitch * 2;
    if (item.c_off > m.c_bytes[0] || c_need > m.c_bytes[0] - item.c_off)
      fail("kick_grouped: item C range falls outside the C arena");
  }
  std::lock_guard g(m.mu);
  // Without prepare_bank, the previous readers must already have finished.
  if (b.use == BankUse::Kicked || (b.use == BankUse::Retired && !m.gpu->event_query(b.readers_done.get())))
    fail("bank " + std::to_string(bank) + ": the readers of its last kick were not retired");
  if (b.use != BankUse::Unused) m.ledger->await(bank, b.ticket, kHostWaitLimit);
  if (b.ticket >= 0x7FFFFFFFu) fail("bank " + std::to_string(bank) + " has used all its tickets; reopen the runtime");
  const std::uint32_t ticket = b.ticket + 1;
  const Clock::time_point now = Clock::now();
  m.ledger->issue(bank, ticket);
  b.ticket = ticket;
  b.use = BankUse::Kicked;
  try {
    m.gpu->event_record(b.a_ready.get(), stream);
    Work w;
    w.bank = bank;
    w.ticket = ticket;
    w.shape = Shape::GdnIn;
    w.grouped = true;
    w.group_idx = group_idx;
    w.items = std::move(items);
    w.a_ready = b.a_ready.get();
    w.kicked_at = now;
    if (!m.ledger->post(std::move(w))) fail("the submit queue is full or closed");
  } catch (const std::exception& e) {
    m.ledger->settle(bank, ticket, Verdict::failed(e.what()));
    b.use = BankUse::Retired;
    throw;
  }
  return ticket;
}

void Runtime::wait_gpu(std::size_t bank, std::uint32_t seq, void* stream) {
  Impl& m = *impl_;
  m.ledger->require(bank, seq);
  BankBuffers& b = m.bank(bank);
  m.gpu->stream_wait_value32(stream, b.flag.gpu_address(), seq);
  // An event here acquires the NPU's writes before the stream's C reads.
  m.gpu->event_record(b.c_read.get(), stream);
}

void Runtime::retire(std::size_t bank, std::uint32_t seq, void* stream) {
  Impl& m = *impl_;
  m.ledger->require(bank, seq);
  BankBuffers& b = m.bank(bank);
  m.gpu->event_record(b.readers_done.get(), stream);
  {
    std::lock_guard g(m.mu);
    if (b.use == BankUse::Kicked) b.use = BankUse::Retired;
  }
  check_error();
}

std::array<ShapeStats, kShapes> Runtime::take_stats() { return impl_->ledger->take_stats(); }

void Runtime::close() {
  Impl& m = *impl_;
  if (m.closed) return;
  m.closed = true;
  std::optional<std::string> problem;
  if (m.ledger) {
    // Every GPU wait is released before the contexts go away; a chain that
    // finishes later does not undo that.
    m.ledger->shut_down("the runtime closed before the chain finished");
    m.ledger->close_queue();
    if (m.thread.joinable()) {
      if (m.ledger->wait_thread_gone(kHostWaitLimit)) {
        m.thread.join();
      } else {
        m.thread.detach();
        problem = "the submit thread did not return from the NPU driver within 3 s; the arenas stay mapped";
      }
    }
  }
  const Clock::time_point limit = Clock::now() + kHostWaitLimit;
  for (std::size_t i = 0; i < m.banks.size() && !problem; ++i) {
    const BankBuffers& b = *m.banks[i];
    if (b.use == BankUse::Unused) continue;
    if (b.use == BankUse::Kicked) {
      problem = "bank " + std::to_string(i) + " was kicked and its readers never retired";
      break;
    }
    try {
      while (!m.gpu->event_query(b.readers_done.get())) {
        if (Clock::now() >= limit) {
          problem = "bank " + std::to_string(i) + ": the GPU readers did not finish within 3 s";
          break;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    } catch (const std::exception& e) {
      problem = e.what();
    }
  }
  if (problem) {
    // Something may still read or write the arenas: keep them, and what they
    // depend on, for the rest of the process.
    for (auto& b : m.banks) (void)b.release();
    (void)new std::shared_ptr<Gpu>(m.gpu);
    (void)new std::shared_ptr<Ledger>(m.ledger);
    fail(*problem);
  }
  m.banks.clear();
  release_host_heap();
  if (m.ledger) m.ledger->throw_fault();
}

}  // namespace strix::npu
