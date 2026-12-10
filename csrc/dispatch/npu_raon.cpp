// SPDX-License-Identifier: GPL-3.0-only
// torch.classes.strix.NpuRaon: the NPU side of Raon-1-mini's prefill
// (python/strix_vllm/raon1_npu.py), ported line by line from the Python
// version (tests/legacy_npu/raon1_npu.py, the frozen original): the same
// runtime calls in the same order, the same tensors, the same failures and log
// lines. See raon1_npu.py's docstring for the scheme (the RDA in_proj and
// dense MLP row split, the overlapped shared-expert gate_up, the wake chain,
// the speed factor).
//
// The object holds the runtime and the state the Python module kept in
// `_State`: the bank round robin, this step's program and split rows, the
// first layer a cold step keeps on the GPU, the pending wake-chain check, the
// time of the last NPU step (steady clock = time.monotonic), the running
// speed factor and the step's counts, the side stream of the wake waits, and
// (STRIX_NPU_STATS) the CUDA events around each site's wait, read back as
// plain numbers after step_end. Python keeps the weight lookups, the streamed
// open, the warm-up, the hooks (rda_forward, mlp_forward, shared_late,
// model_forward), act_fn / down_proj and the JSON stats line.
//
//   raon = NpuRaon(rt.c_rt, sizes, ratio, lat, wake_ms, cold_after, keepalive,
//                  has_split, wake_layer, wake_x, stats)
//   if raon.step_begin(n): ... model ...; counters = raon.step_end()
//   out = raon.split_project(shape, lid, x, w, sizes, kind, s)   # None: GPU path
//   h = raon.shared_start(lid, x, w, rows, kicks)                # -1: GPU path
//   gate_up = raon.shared_gate_up(h, x, w)
//
// Fused epilogue (NPU-7, set_fused): a shared-expert gate_up kicked in two or
// three chunks gets its epilogues as one strix::npu_chain_epilogue_fused
// launch (one tile per chunk) after all the chunks' waits, bit for bit the
// unfused calls. split_project has one destination and one chain: unchanged.
#include <ATen/ATen.h>
#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/Exception.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/custom_class.h>
#include <torch/library.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "dispatch/common.h"
#include "dispatch/npu_common.h"
#include "dispatch/npu_epilogue.h"
#include "dispatch/npu_runtime.h"
#include "dispatch/pymodule.h"

namespace strix::npu_api {
namespace {

namespace pyb = pybind11;

const char* const kRaonLogger = "vllm.strix_vllm.raon1_npu";
// Epilogue cost on the GPU per NPU row and column, relative to the GEMM's per
// row and column (4 bytes at ~230 GB/s against 5,120 flops at ~38 TFLOPS).
constexpr double kEpilogue = 0.13;
// A warm, unthrottled GdnIn chain's NPU time (submit to done) in ms: fixed +
// per row (in-model fit at 896 and 4,672 rows), for its 14 panels.
constexpr double kBusyFixed = 1.62, kBusyRow = 2.03e-3;
constexpr int64_t kPanels = 14;
// round-9 prefill: 0.49 s / 25 layers at 2,048 rows, 1.91 s at 8,192.
constexpr double kLayerMsPerRow = 0.0093;
// Raon's merged RDA in_proj width.
constexpr int64_t kInProjCols = 20688;
const char* const kTargetNames[] = {"in_proj", "shared", "mlp"};
const char* const kDefaultTargets = "in_proj,shared";

// split_rows: NPU rows s (one of `sizes`, or 0 for none) of an n-row
// projection with `total_cols` output columns whose first `npu_cols` the NPU
// computes, with a chain of `pitch` columns (raon1_npu.split_rows).
int64_t split_rows(int64_t n, const std::vector<int64_t>& sizes, int64_t npu_cols, int64_t total_cols,
                   int64_t pitch, double ratio, double lat) {
  const double f = static_cast<double>(npu_cols) / static_cast<double>(total_cols);
  const double per_row = ratio * static_cast<double>(pitch) / static_cast<double>(total_cols);
  int64_t best = 0;
  double best_t = static_cast<double>(n);
  std::vector<int64_t> sorted = sizes;
  std::sort(sorted.begin(), sorted.end());
  for (int64_t s : sorted) {
    if (s > n) break;
    const double gpu = static_cast<double>(n) - static_cast<double>(s) * f;
    const double npu = per_row * (static_cast<double>(s) + lat);
    const double t = (npu > gpu ? npu : gpu) + kEpilogue * static_cast<double>(s) * f;
    if (t < best_t) {
      best = s;
      best_t = t;
    }
  }
  return best;
}

// full_rows: the largest of `sizes` that is at most n, or 0.
int64_t full_rows(int64_t n, const std::vector<int64_t>& sizes) {
  int64_t best = 0;
  bool any = false;
  for (int64_t s : sizes)
    if (s <= n && (!any || s > best)) {
      best = s;
      any = true;
    }
  return best;
}

// targets: STRIX_NPU_RAON (or `raw`) parsed, sorted; ValueError on a bad name.
std::vector<std::string> targets(const std::optional<std::string>& raw_) {
  const std::string raw = raw_ ? *raw_ : env::raw("STRIX_NPU_RAON").value_or("");
  const std::string use = raw.empty() ? kDefaultTargets : raw;
  std::set<std::string> names, bad;
  size_t i = 0;
  while (true) {
    const size_t j = use.find(',', i);
    const std::string part = py_strip(use.substr(i, j == std::string::npos ? std::string::npos : j - i));
    if (!part.empty()) names.insert(part);
    if (j == std::string::npos) break;
    i = j + 1;
  }
  for (const std::string& n : names)
    if (std::find(std::begin(kTargetNames), std::end(kTargetNames), n) == std::end(kTargetNames)) bad.insert(n);
  if (!bad.empty()) {
    std::string list = "[";
    for (const std::string& b : bad) list += (list.size() > 1 ? ", " : "") + py_repr(b);
    value_error("STRIX_NPU_RAON: unknown " + list + "]; use in_proj, shared, mlp");
  }
  return {names.begin(), names.end()};
}

// str(e) of an exception Python sees as RuntimeError, or nullopt for the
// ValueError / IndexError the Python code did not catch.
std::optional<std::string> runtime_error_text(const std::exception_ptr& p) {
  try {
    std::rethrow_exception(p);
  } catch (const c10::ValueError&) {
    return std::nullopt;
  } catch (const c10::IndexError&) {
    return std::nullopt;
  } catch (const c10::Error& e) {
    return std::string(e.what_without_backtrace());
  } catch (const std::runtime_error& e) {
    return std::string(e.what());
  } catch (...) {
    return std::nullopt;
  }
}

double monotonic() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

using EventPtr = std::shared_ptr<c10::Event>;

// One site of a step's STRIX_NPU_STATS line: GPU work between the kick and
// the wait (ev0 -> ev1), the GPU waiting for the chain (ev1 -> ev2), the
// epilogue (ev2 -> ev3).
struct Site {
  std::string kind;
  int64_t layer, n, npu_rows;
  std::array<EventPtr, 4> ev;
};

struct SharedKick {
  int64_t lid, n, done;
  std::vector<std::array<int64_t, 4>> chunks;  // (lo, hi, seq, bank)
  bool stats;
  EventPtr ev0;
};

struct NpuRaon : torch::CustomClassHolder {
  NpuRaon(c10::intrusive_ptr<NpuRuntime> rt_, std::vector<int64_t> sizes, double ratio, double lat,
          double wake_ms, double cold_after, bool keepalive, bool has_split, int64_t wake_layer,
          Tensor wake_x, bool stats)
      : rt(std::move(rt_)),
        sizes_(std::move(sizes)),
        ratio_(ratio),
        lat_(lat),
        wake_ms_(wake_ms),
        cold_after_(cold_after),
        keepalive_(keepalive),
        has_split_(has_split),
        wake_layer_(wake_layer),
        wake_x_(std::move(wake_x)),
        stats_on_(stats),
        last_(monotonic()) {
    const at::Device dev = rt->lib->device();
    if (dev.is_cuda())
      side_ = c10::impl::getDeviceGuardImpl(c10::DeviceType::CUDA)->getStreamFromGlobalPool(concrete_device(dev), false);
  }

  // ---- the step (raon1_npu._npu_step) ----

  // Resets the step's counts, picks its program and split rows and wakes a
  // cold NPU. False (logged, NPU off from now on) when the wake kick failed:
  // the step then runs on the GPU.
  bool step_begin(int64_t n) {
    stats_ = stats_on_;
    sites_.clear();
    rt->take_stats();  // reset the relay counters
    rows_ = sites_n_ = kicks_ = 0;
    want_ms_ = 0.0;
    const auto [s, p] = program_rows(n);
    split_ = s;
    prog_ = p;
    try {
      wake(n);
    } catch (...) {
      const auto text = runtime_error_text(std::current_exception());
      if (!text) throw;
      fail(*text, "a failed wake kick");
      stats_ = false;
      return false;
    }
    return true;
  }

  // After the step's work is enqueued: waits for the device, checks every
  // chain (raises, NPU off, when one failed: its C rows may be garbage),
  // adapts the speed factor and returns the runtime's counters of the step.
  std::vector<int64_t> step_end() {
    synchronize();
    try {
      rt->check_error();
    } catch (...) {
      const auto text = runtime_error_text(std::current_exception());
      if (text) fail(*text, "a failed NPU chain");
      stats_ = false;
      throw;
    }
    last_ = monotonic();
    std::vector<int64_t> v = rt->take_stats();
    adapt(v);
    return v;
  }

  // The step raised before step_end: no stats line.
  void drop_stats() {
    stats_ = false;
    sites_.clear();
  }

  // ---- sites ----

  // x @ w.T for x [n, 2560], w [total, 2560] bf16, the last s rows' first
  // min(pitch, total) columns on the NPU chain of layer `lid` and everything
  // else on the GPU at the same time (s from split_rows unless given); None
  // when the NPU would not help (s = 0) or refused the kick.
  std::optional<Tensor> split_project(int64_t shape, int64_t lid, const Tensor& x, const Tensor& w,
                                      const std::vector<int64_t>& sizes, const std::string& kind,
                                      std::optional<int64_t> s_) {
    const int64_t n = x.size(0), total = w.size(0);
    const int64_t pitch = rt->pitch(shape);
    const int64_t c_npu = std::min(pitch, total);
    const int64_t s = s_ ? *s_ : split_rows(n, sizes, c_npu, total, pitch, ratio_ * slow_, lat_);
    if (s == 0) return std::nullopt;
    const int64_t r = n - s;
    const auto kicked = kick(lid, shape, x.slice(0, r), std::nullopt);
    if (!kicked) return std::nullopt;
    const auto [seq, bank] = *kicked;
    rows_ += s;
    sites_n_ += 1;
    Tensor out = at::empty({n, total}, x.options());
    const bool stats = stats_;
    EventPtr ev0, ev1, ev2;
    try {
      if (stats) ev0 = event();
      if (r) {
        Tensor o = out.slice(0, 0, r);
        at::mm_out(o, x.slice(0, 0, r), w.t());
      }
      if (c_npu < total) {
        Tensor o = out.slice(0, r).slice(1, c_npu);
        at::mm_out(o, x.slice(0, r), w.slice(0, c_npu).t());
      }
      if (stats) ev1 = event();
      rt->wait(seq, bank);
      if (stats) ev2 = event();
      rt->result_into(seq, {out.slice(0, r)}, {0}, {c_npu}, bank, false, false);
    } catch (...) {
      try {
        rt->retire(seq, bank);
      } catch (...) {
      }
      throw;
    }
    rt->retire(seq, bank);
    if (stats) sites_.push_back({kind, lid, n, s, {ev0, ev1, ev2, event()}});
    return out;
  }

  // Kicks the gate_up `w` for x's rows in chunks of `rows` (each a `rows`-row
  // program, the last zero-padded; at most `kicks` of them, one per bank) on
  // layer `lid` (GdnIn); shared_gate_up finishes it. -1 when nothing was kicked.
  int64_t shared_start(int64_t lid, const Tensor& x, const Tensor& /*w*/, int64_t rows, int64_t kicks) {
    const int64_t n = x.size(0);
    SharedKick sk{lid, n, 0, {}, stats_, nullptr};
    const int64_t want = std::min(kicks, (n + rows - 1) / rows);
    for (int64_t c = 0; c < want; ++c) {
      const int64_t lo = c * rows, hi = std::min(n, (c + 1) * rows);
      const auto kicked = kick(lid, kGdnIn, x.slice(0, lo, hi), rows);
      if (!kicked) break;
      sk.chunks.push_back({lo, hi, kicked->first, kicked->second});
    }
    if (sk.chunks.empty()) return -1;
    sk.done = sk.chunks.back()[1];
    if (sk.stats) sk.ev0 = event();
    const int64_t h = next_handle_++;
    shared_.emplace(h, std::move(sk));
    return h;
  }

  // The gate_up of a shared_start: the rows past the chunks on the GPU, the
  // waits, the epilogues, then the retires. act_fn and down_proj follow in Python.
  Tensor shared_gate_up(int64_t handle, const Tensor& x, const Tensor& w) {
    auto it = shared_.find(handle);
    TORCH_CHECK(it != shared_.end(), "strix-npu: no shared-expert kick ", handle);
    const SharedKick sk = std::move(it->second);
    shared_.erase(it);
    Tensor gate_up = at::empty({sk.n, w.size(0)}, x.options());
    EventPtr ev1, ev2;
    try {
      if (sk.done < sk.n) {
        Tensor o = gate_up.slice(0, sk.done);
        at::mm_out(o, x.slice(0, sk.done), w.t());
      }
      if (sk.stats) ev1 = event();
      if (fused_ && sk.chunks.size() > 1 && sk.chunks.size() <= static_cast<size_t>(npu_epi::kMaxSources)) {
        std::vector<EpiSource> srcs;
        std::vector<Tensor> outs;
        std::vector<int64_t> tiles;
        for (const auto& [lo, hi, seq, bank] : sk.chunks) {
          rt->wait(seq, bank);
          if (sk.stats) ev2 = event();
          srcs.push_back(rt->epi_source(seq, bank, false));
          tiles.insert(tiles.end(), {static_cast<int64_t>(outs.size()), srcs.back().rows, w.size(0), 0, 0,
                                     static_cast<int64_t>(outs.size()), 1});
          outs.push_back(gate_up.slice(0, lo, hi));
        }
        npu_epi::fused_epilogue(srcs, outs, tiles);
        for (const auto& c : sk.chunks) rt->epi_diag(c[2], c[3], {{0, w.size(0)}});
      } else {
        for (const auto& [lo, hi, seq, bank] : sk.chunks) {
          rt->wait(seq, bank);
          if (sk.stats) ev2 = event();
          rt->result_into(seq, {gate_up.slice(0, lo, hi)}, {0}, {w.size(0)}, bank, false, false);
        }
      }
    } catch (...) {
      for (const auto& c : sk.chunks) {
        try {
          rt->retire(c[2], c[3]);
        } catch (...) {
        }
      }
      throw;
    }
    for (const auto& c : sk.chunks) rt->retire(c[2], c[3]);
    if (sk.stats) sites_.push_back({"shared", sk.lid, sk.n, sk.done, {sk.ev0, ev1, ev2, event()}});
    return gate_up;
  }

  // Stats only: the GPU projection a site of a cold step replaces, timed.
  void time_gpu(int64_t lid, const Tensor& x, const Tensor& w) {
    const EventPtr ev0 = event();
    Tensor proj = at::mm(x, w.t());
    const EventPtr ev1 = event();
    sites_.push_back({"gpu", lid, x.size(0), 0, {ev0, ev1, ev1, ev1}});
  }

  // ---- state ----
  bool ready(int64_t lid) const { return !failed_ && lid >= first_layer_; }
  bool failed() const { return failed_; }
  int64_t prog() const { return prog_; }
  int64_t split() const { return split_; }
  int64_t first_layer() const { return first_layer_; }
  double slow() const { return slow_; }
  double want_ms() const { return want_ms_; }
  int64_t kicks() const { return kicks_; }
  int64_t banks() const { return rt->banks(); }
  bool stats_active() const { return stats_; }

  // The fused epilogue on or off (see the header); on only where the op has a
  // kernel for the runtime's device (the CPU reference with allow_cpu: tests).
  // Returns the state in effect.
  bool set_fused(bool on, bool allow_cpu) {
    const at::Device dev = rt->lib->device();
    fused_ = on && (dev.is_cuda() || allow_cpu) && npu_epi::fused_ok(dev);
    return fused_;
  }
  bool fused() const { return fused_; }
  // The step's sites as (kind, layer, n, npu_rows, window_ms, stall_ms,
  // epilogue_ms), after step_end (the events are complete); clears them.
  std::vector<std::tuple<std::string, int64_t, int64_t, int64_t, double, double, double>> take_sites() {
    std::vector<std::tuple<std::string, int64_t, int64_t, int64_t, double, double, double>> out;
    for (const Site& s : sites_)
      out.emplace_back(s.kind, s.layer, s.n, s.npu_rows, s.ev[0]->elapsedTime(*s.ev[1]),
                       s.ev[1]->elapsedTime(*s.ev[2]), s.ev[2]->elapsedTime(*s.ev[3]));
    sites_.clear();
    stats_ = false;
    return out;
  }
  // _fail: logs once and turns the NPU off for the rest of the engine's life.
  void fail(const std::string& text, const std::string& what) {
    failed_ = true;
    log(kRaonLogger, kError, "libstrix: npu prefill off after " + what + ": " + text);
  }

  c10::intrusive_ptr<NpuRuntime> rt;

 private:
  std::pair<int64_t, int64_t> program_rows(int64_t n) const {
    int64_t s = 0;
    if (has_split_) {
      const int64_t pitch = pitch_of(kGdnIn);
      s = split_rows(n, sizes_, pitch, kInProjCols, pitch, ratio_ * slow_, lat_);
    }
    return {s, s ? s : full_rows(n, sizes_)};
  }

  // _wake: when the NPU has been idle long enough to be suspended, kicks the
  // wake chain on the current stream (the side stream waits for it and
  // retires it, so the GPU never waits) and keeps the sites of the first
  // layers, about wake_ms of GPU work at n rows, on the GPU.
  void wake(int64_t n) {
    first_layer_ = 0;
    check_pending_ = false;
    if (keepalive_ || monotonic() - last_ < cold_after_) return;
    const int64_t bank = bank_;
    const int64_t seq = rt->kick(wake_layer_, kGdnIn, wake_x_, bank, std::nullopt);
    bank_ = (bank + 1) % rt->banks();
    {
      std::optional<c10::StreamGuard> guard;
      if (side_) guard.emplace(*side_);
      rt->wait(seq, bank);
      rt->retire(seq, bank);
    }
    check_pending_ = true;
    first_layer_ = static_cast<int64_t>(std::ceil(wake_ms_ / (kLayerMsPerRow * static_cast<double>(n))));
  }

  // _checked: after the first kick that follows a wake chain, false (kick
  // retired, NPU off) when the wake chain has already failed.
  bool checked(int64_t seq, int64_t bank) {
    if (!check_pending_) return true;
    check_pending_ = false;
    try {
      rt->check_error();
      return true;
    } catch (...) {
      const auto text = runtime_error_text(std::current_exception());
      if (!text) throw;
      fail(*text, "a failed wake chain");
      rt->retire(seq, bank);
      return false;
    }
  }

  // _kick: on the runtime's next bank (round robin), as a `rows`-row program
  // when given: (seq, bank), or nullopt (NPU off from now on) when the
  // runtime refuses.
  std::optional<std::pair<int64_t, int64_t>> kick(int64_t lid, int64_t shape, const Tensor& x,
                                                  std::optional<int64_t> rows) {
    const int64_t bank = bank_;
    int64_t seq = 0;
    try {
      seq = rt->kick(lid, shape, x, bank, rows);
    } catch (...) {
      const auto text = runtime_error_text(std::current_exception());
      if (!text) throw;
      fail(*text, "a refused kick");
      return std::nullopt;
    }
    bank_ = (bank + 1) % rt->banks();
    if (!checked(seq, bank)) return std::nullopt;
    count(lid, shape, rows && *rows ? *rows : x.size(0));
    return std::make_pair(seq, bank);
  }

  // _count: adds a kick's chain to the step's expected NPU time.
  void count(int64_t lid, int64_t shape, int64_t rows) {
    int64_t panels = kPanels;
    try {
      panels = rt->panels(lid, shape);
    } catch (const std::out_of_range&) {
    }
    rows = (rows + kRowGranularity - 1) / kRowGranularity * kRowGranularity;
    kicks_ += 1;
    want_ms_ += static_cast<double>(panels) / static_cast<double>(kPanels) *
                (kBusyFixed + kBusyRow * static_cast<double>(rows));
  }

  // _adapt: the speed factor from the step's GdnIn chains' NPU time over
  // their model time, averaged with the previous factor, in [0.7, 2].
  void adapt(const std::vector<int64_t>& v) {
    if (kicks_ == 0 || first_layer_) return;
    const size_t i = 3 * static_cast<size_t>(kGdnIn);
    const int64_t chains = v.at(i);
    const double busy = static_cast<double>(v.at(i + 1)) / 1e6;
    if (chains != kicks_ || want_ms_ <= 0) return;
    const double f = busy / want_ms_;
    slow_ = std::min(2.0, std::max(0.7, 0.5 * slow_ + 0.5 * f));
  }

  void synchronize() const { synchronize_device(rt->lib->device()); }

  // torch.cuda.Event(enable_timing=True) recorded on the current stream.
  EventPtr event() const {
    auto ev = std::make_shared<c10::Event>(c10::DeviceType::CUDA, c10::EventFlag::BACKEND_DEFAULT);
    ev->record(current_stream_of(rt->lib->device()));
    return ev;
  }

  std::vector<int64_t> sizes_;
  double ratio_, lat_, wake_ms_, cold_after_;
  bool keepalive_, has_split_;
  int64_t wake_layer_;
  Tensor wake_x_;
  bool stats_on_;
  double last_;
  std::optional<c10::Stream> side_;
  bool failed_ = false, check_pending_ = false, stats_ = false, fused_ = false;
  int64_t prog_ = 0, split_ = 0, first_layer_ = 0, bank_ = 0;
  int64_t rows_ = 0, sites_n_ = 0, kicks_ = 0;
  double slow_ = 1.0, want_ms_ = 0.0;
  std::vector<Site> sites_;
  std::map<int64_t, SharedKick> shared_;
  int64_t next_handle_ = 0;
};

void add_npu_raon(pyb::module_& m) {
  m.def("npu_raon_split_rows",
        [](int64_t n, const std::vector<int64_t>& sizes, int64_t npu_cols, int64_t total_cols, int64_t pitch,
           double ratio, double lat) { return split_rows(n, sizes, npu_cols, total_cols, pitch, ratio, lat); },
        pyb::arg("n"), pyb::arg("sizes"), pyb::arg("npu_cols"), pyb::arg("total_cols"), pyb::arg("pitch"),
        pyb::arg("ratio"), pyb::arg("lat"));
  m.def("npu_raon_full_rows", &full_rows, pyb::arg("n"), pyb::arg("sizes"));
  m.def("npu_raon_targets", [](std::optional<std::string> raw) { return py_errors([&] { return targets(raw); }); },
        pyb::arg("raw") = pyb::none());
}

}  // namespace

STRIX_PY_REGISTER(add_npu_raon);

}  // namespace strix::npu_api

// Called by npu_runtime.cpp's fragment after NpuRuntime is registered (the
// constructor takes one; fragments of different files run in no fixed order).
void strix::npu_api::register_npu_raon(torch::Library& m) {
  m.class_<NpuRaon>("NpuRaon")
      .def(torch::init<c10::intrusive_ptr<NpuRuntime>, std::vector<int64_t>, double, double, double, double, bool,
                       bool, int64_t, at::Tensor, bool>())
      .def("step_begin", &NpuRaon::step_begin)
      .def("step_end", &NpuRaon::step_end)
      .def("drop_stats", &NpuRaon::drop_stats)
      .def("split_project", &NpuRaon::split_project)
      .def("shared_start", &NpuRaon::shared_start)
      .def("shared_gate_up", &NpuRaon::shared_gate_up)
      .def("time_gpu", &NpuRaon::time_gpu)
      .def("ready", &NpuRaon::ready)
      .def("failed", &NpuRaon::failed)
      .def("prog", &NpuRaon::prog)
      .def("split", &NpuRaon::split)
      .def("first_layer", &NpuRaon::first_layer)
      .def("slow", &NpuRaon::slow)
      .def("want_ms", &NpuRaon::want_ms)
      .def("kicks", &NpuRaon::kicks)
      .def("banks", &NpuRaon::banks)
      .def("stats_active", &NpuRaon::stats_active)
      .def("take_sites", &NpuRaon::take_sites)
      .def("fail", &NpuRaon::fail)
      .def("set_fused", &NpuRaon::set_fused)
      .def("fused", &NpuRaon::fused);
}
