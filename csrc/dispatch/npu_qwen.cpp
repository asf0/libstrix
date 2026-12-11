// SPDX-License-Identifier: GPL-3.0-only
// torch.classes.strix.NpuGroup: the NPU calls of the Qwen bank loops
// (python/strix_vllm/qwen4_exp_npu.py for Qwen3.8-Flash-Next and Qwen4,
// qwen3_5_npu.py for Qwen3.8-27B), ported line by line from the Python versions
// (tests/legacy_npu/qwen4_exp_npu.py and qwen3_5_npu.py, the frozen
// originals): the same runtime calls in the same order, the same tensors, the
// same log lines. The bank loops themselves (metadata, mixers, the 27B's
// compiled dense regions) stay in Python and call one method per site.
//
// A group is K chunks of one projection, each (runtime, layer-id offset, bank
// stride, bank offset, K offset): the chunk's runtime bank for bank b is
// b * stride + offset and it projects columns [k_off, k_off + 2560) of x.
//   Flash-Next / Qwen4:  one chunk (rt, 0, 1, 0, 0).
//   27B, one runtime:    (rt, 0, 2, 0, 0) and (rt, 1024, 2, 1, 2560): both K
//                        halves in one runtime with four banks.
//   27B, two runtimes:   (rt0, 0, 1, 0, 0) and (rt1, 0, 1, 0, 2560)
//                        (STRIX_NPU_HALF_RUNTIMES=1).
// The mapping is data, so a layout change is a change in Python only.
//
// Grouped kicks (NPU-8, csrc/npu Runtime::kick_group): `kick` is the one place
// a projection's chains are submitted. When every chunk of a group sits on one
// runtime (the 27B's one-runtime layout), its loop over the chunks is where a
// single kick_group of the K halves replaces the per-chunk kicks; the sequence
// numbers it returns, and every other method, stay as they are.
//
// Fused epilogue (NPU-7, set_fused): a bank's epilogues as one
// strix::npu_chain_epilogue_fused launch, bit for bit the unfused calls:
// Flash-Next's destinations (QKVZ / BA, attention / indexer) from one chain,
// the 27B's from both K halves (half 1's add done in registers, no
// read-back of half 0's bf16). Without the op's kernel for the device, or
// with STRIX_DISABLE=npu_epilogue_fused, the unfused result_into calls stay.
//
// STRIX_NPU_STATS (Flash-Next): with set_stats(true) each kick records a CUDA
// event, and assemble_qwen4 records the events around its wait and the
// runtime's counter delta of the chain; take_chains returns them as plain
// numbers after the step's synchronize. STRIX_NPU_DEBUG logs each chain's NPU
// time (a blocking wait_host).
#include <ATen/ATen.h>
#include <c10/core/Event.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/Exception.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/custom_class.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "dispatch/common.h"
#include "dispatch/npu_common.h"
#include "dispatch/npu_epilogue.h"
#include "dispatch/npu_runtime.h"
#include "dispatch/pymodule.h"

namespace strix::npu_api {
namespace {

namespace pyb = pybind11;

// Kicks of a group that counts them (the 27B) that went to another runtime
// than the kick before: tracked by opaque runtime id (never a strong
// intrusive_ptr, which would pin GPU scale tensors and crash at teardown).
uint64_t g_last_rt_id = 0;
int64_t g_runtime_switches = 0;

// _rows (27B) / _npu_rows (Flash-Next): rows of an m-row bank the NPU
// projects, the largest of `sizes` that fits (0 under STRIX_NPU_GPU_ONLY).
int64_t npu_rows(int64_t m, const std::vector<int64_t>& sizes, bool gpu_only) {
  if (gpu_only) return 0;
  int64_t best = 0;
  bool any = false;
  for (int64_t r : sizes)
    if (r <= m && (!any || r > best)) {
      best = r;
      any = true;
    }
  return best;
}

// Flash-Next's _split: bank A's token count, about half the step, a multiple of 1024.
int64_t split_qwen4(int64_t n) {
  const int64_t half = n >= 0 ? n / 2 : -((-n + 1) / 2);  // Python floor division
  return (half >= 0 ? half / 1024 : -((-half + 1023) / 1024)) * 1024;
}

// The 27B's _split: the split that covers the most rows on the NPU (both
// banks rounded to programs the NPU has), the more balanced one on ties.
int64_t split_q35(int64_t n, const std::vector<int64_t>& sizes, bool gpu_only) {
  TORCH_CHECK_VALUE(!sizes.empty(), "npu_qwen_split35: sizes must not be empty");
  const int64_t half = n / 2;
  int64_t best_a = half, best_cov = -1, best_bias = n;
  const int64_t first = sizes.front();
  for (int64_t a = first; a < n - first + 1; a += 1024) {
    const int64_t cov = npu_rows(a, sizes, gpu_only) + npu_rows(n - a, sizes, gpu_only);
    const int64_t bias = std::abs(a - half);
    if (cov > best_cov || (cov == best_cov && bias < best_bias)) {
      best_a = a;
      best_cov = cov;
      best_bias = bias;
    }
  }
  return best_a;
}

using EventPtr = std::shared_ptr<c10::Event>;

struct Chain {
  int64_t layer, bank, rows, chains;
  double busy_ms, k2d_ms;
  EventPtr ev, ev2, ev3;
};

struct NpuGroup : torch::CustomClassHolder {
  NpuGroup(std::vector<c10::intrusive_ptr<NpuRuntime>> runtimes, std::vector<int64_t> layer_off,
           std::vector<int64_t> bank_stride, std::vector<int64_t> bank_off, std::vector<int64_t> k_off,
           std::string logger, bool count_switches, bool debug)
      : rts_(std::move(runtimes)),
        layer_off_(std::move(layer_off)),
        stride_(std::move(bank_stride)),
        boff_(std::move(bank_off)),
        koff_(std::move(k_off)),
        logger_(std::move(logger)),
        count_switches_(count_switches),
        debug_(debug) {
    const size_t c = rts_.size();
    TORCH_CHECK_VALUE(c > 0 && layer_off_.size() == c && stride_.size() == c && boff_.size() == c &&
                          koff_.size() == c,
                      "NpuGroup: runtimes, layer_off, bank_stride, bank_off and k_off differ in length");
  }

  int64_t bank_of(size_t c, int64_t bank) const { return bank * stride_[c] + boff_[c]; }

  // The rows' columns of chunk c: x itself when it is the chunk's whole width.
  Tensor cols(size_t c, int64_t shape, const Tensor& x) const {
    const int64_t ck = static_cast<int64_t>(rts_.at(c)->info(shape, rts_.at(c)->rows_max()).k);
    if (koff_[c] == 0 && x.size(1) == ck) return x;
    return x.slice(1, koff_[c], koff_[c] + ck);
  }

  // _kick_on: rt.kick, counting kicks that go to another runtime than the last one.
  int64_t kick_on(size_t c, int64_t layer, int64_t shape, const Tensor& x, int64_t bank) {
    const auto& rt = rts_.at(c);
    if (count_switches_) {
      const uint64_t rid = rt->id();
      if (g_last_rt_id != 0 && g_last_rt_id != rid) g_runtime_switches += 1;
      g_last_rt_id = rid;
    }
    return rt->kick(layer, shape, x, bank, std::nullopt);
  }

  // One chain per chunk over its K columns of x (each with its own per-row
  // activation scale, kept per runtime bank until the retire): the sequence
  // numbers, chunk order. The grouped-kick boundary (see the header).
  std::vector<int64_t> kick(int64_t layer, int64_t shape, const Tensor& x, int64_t bank) {
    std::vector<int64_t> seqs;
    seqs.reserve(rts_.size());
    try {
      for (size_t c = 0; c < rts_.size(); ++c)
        seqs.push_back(kick_on(c, layer + layer_off_[c], shape, cols(c, shape, x), bank_of(c, bank)));
    } catch (...) {
      // Wait and retire any chunks already kicked so their banks never wedge.
      for (size_t c = 0; c < seqs.size(); ++c) {
        try {
          rts_[c]->wait(seqs[c], bank_of(c, bank));
          rts_[c]->retire(seqs[c], bank_of(c, bank));
        } catch (...) {
        }
      }
      throw;
    }
    if (stats_) kick_ev_[bank] = event();
    return seqs;
  }

  // One chunk's kick with the layer id as given (the 27B's wake and warm-up).
  int64_t kick_chunk(int64_t c, int64_t layer, int64_t shape, const Tensor& x, int64_t bank) {
    return kick_on(static_cast<size_t>(c), layer, shape, x, bank);
  }

  // Flash-Next's _assemble: the projection of a bank's rows x as new tensors
  // (one per weight of ws): the first k from the chain (the epilogue writes
  // them in place, a second weight at its column offset), the rest computed
  // by the GPU straight into the same tensors, enqueued before the wait. The
  // caller retires the bank after the mixer is enqueued.
  std::vector<Tensor> assemble_qwen4(int64_t layer_idx, int64_t shape, int64_t seq, int64_t bank, int64_t k,
                                     const Tensor& x, const std::vector<Tensor>& ws) {
    const int64_t m = x.size(0);
    std::vector<Tensor> out;
    for (const Tensor& w : ws) out.push_back(at::empty({m, w.size(0)}, x.options()));
    if (k < m)
      for (size_t j = 0; j < ws.size(); ++j) {
        Tensor o = out[j].slice(0, k);
        at::mm_out(o, x.slice(0, k), ws[j].t());
      }
    finish_qwen4(layer_idx, shape, seq, bank, k, out);
    return out;
  }

  // Runs the NPU wait, epilogue (fused or unfused), debug log and stats into
  // caller-allocated `out` tensors (writing rows [0, k) in place). Used when
  // the GPU tail rows [k, m) were computed by quantized linear modules before
  // waiting on the NPU (e.g. W8A8 checkpoints).
  std::vector<Tensor> assemble_qwen4_into(int64_t layer_idx, int64_t shape, int64_t seq, int64_t bank,
                                          int64_t k, std::vector<Tensor> out) {
    finish_qwen4(layer_idx, shape, seq, bank, k, out);
    return out;
  }

  // The 27B's _assemble: [in_proj_qkvz | in_proj_ba] for x, rows < k from the
  // two K halves (half 0's epilogue writes bf16, half 1's adds its fp32 values
  // and rounds once), the rest computed by the GPU straight into the result;
  // both halves retire right away.
  void finish_q35(int64_t k, const std::vector<int64_t>& seqs, int64_t bank,
                  const std::vector<Tensor>& out) {
    std::vector<Tensor> dests;
    std::vector<int64_t> c_cols, ns;
    int64_t col = 0;
    for (const Tensor& full : out) {
      dests.push_back(full.slice(0, 0, k));
      c_cols.push_back(col);
      ns.push_back(full.size(1));
      col += full.size(1);
    }
    try {
      if (fused_ && k > 0) {
        // every half's wait, then one launch folding the halves in order
        std::vector<EpiSource> srcs;
        for (size_t c = 0; c < rts_.size(); ++c)
          srcs.push_back(rts_[c]->epi_source(seqs.at(c), bank_of(c, bank), true));
        std::vector<int64_t> tiles;
        for (size_t j = 0; j < dests.size(); ++j)
          tiles.insert(tiles.end(), {static_cast<int64_t>(j), srcs[0].rows, ns[j], c_cols[j], 0, 0,
                                     static_cast<int64_t>(srcs.size())});
        npu_epi::fused_epilogue(srcs, dests, tiles);
        for (size_t c = 0; c < rts_.size(); ++c)
          rts_[c]->epi_diag(seqs.at(c), bank_of(c, bank), cols_of(c_cols, ns));
      } else {
        for (size_t c = 0; c < rts_.size(); ++c)
          rts_[c]->result_into(seqs.at(c), dests, c_cols, ns, bank_of(c, bank), c > 0, true);
      }
    } catch (...) {
      for (size_t c = 0; c < rts_.size(); ++c) {
        try {
          rts_[c]->retire(seqs.at(c), bank_of(c, bank));
        } catch (...) {
        }
      }
      throw;
    }
    for (size_t c = 0; c < rts_.size(); ++c) rts_[c]->retire(seqs.at(c), bank_of(c, bank));
  }

  std::vector<Tensor> assemble_q35(const std::vector<Tensor>& ws, const Tensor& x, int64_t k,
                                   const std::vector<int64_t>& seqs, int64_t bank) {
    const int64_t m = x.size(0);
    std::vector<Tensor> out;
    for (const Tensor& w : ws) {
      Tensor full = at::empty({m, w.size(0)}, x.options());
      if (k < m) {
        Tensor o = full.slice(0, k);
        at::mm_out(o, x.slice(0, k), w.t());
      }
      out.push_back(full);
    }
    finish_q35(k, seqs, bank, out);
    return out;
  }

  // assemble_q35 when the GPU tail rows [k, m) were computed by quantized linear
  // modules into caller-allocated `out` tensors before waiting on the NPU.
  std::vector<Tensor> assemble_q35_into(int64_t k, const std::vector<int64_t>& seqs, int64_t bank,
                                        std::vector<Tensor> out) {
    finish_q35(k, seqs, bank, out);
    return out;
  }

  // Flash-Next's _warm: every row-count program once per shape and bank on
  // chunk 0 (first layer of each shape: shapes[i] -> layers[i]).
  void warm_rows_shape_bank(const std::vector<int64_t>& sizes, const std::vector<int64_t>& shapes,
                            const std::vector<int64_t>& layers, int64_t banks) {
    if (sizes.empty() || shapes.empty()) return;
    const auto& rt = rts_.at(0);
    const int64_t rmax = *std::max_element(sizes.begin(), sizes.end());
    const int64_t k = static_cast<int64_t>(rt->info(shapes[0], rt->rows_max()).k);
    const Tensor x =
        at::zeros({rmax, k}, at::TensorOptions().dtype(at::kBFloat16).device(rt->lib->device()));
    for (int64_t rows : sizes)
      for (size_t i = 0; i < shapes.size(); ++i)
        for (int64_t bank = 0; bank < banks; ++bank) {
          const int64_t seq = rt->kick(layers[i], shapes[i], x.slice(0, 0, rows), bank, std::nullopt);
          rt->wait(seq, bank);
          rt->retire(seq, bank);
        }
    synchronize();
    rt->check_error();
  }

  // The 27B's _warm: per chunk, every row-count program once on both banks.
  void warm_rows_bank(const std::vector<int64_t>& sizes, int64_t first) {
    for (size_t c = 0; c < rts_.size(); ++c) {
      const int64_t k = static_cast<int64_t>(rts_[c]->info(kGdnIn, rts_[c]->rows_max()).k);
      for (int64_t rows : sizes) {
        const Tensor x =
            at::zeros({rows, k}, at::TensorOptions().dtype(at::kBFloat16).device(rts_[c]->lib->device()));
        for (int64_t b = 0; b < 2; ++b) {
          const int64_t bank = bank_of(c, b);
          const int64_t seq = kick_on(c, first + layer_off_[c], kGdnIn, x, bank);
          rts_[c]->wait(seq, bank);
          rts_[c]->retire(seq, bank);
        }
      }
      synchronize();
      rts_[c]->check_error();
    }
  }

  // ---- STRIX_NPU_STATS ----
  void set_stats(bool on) {
    stats_ = on;
    chains_.clear();
    kick_ev_.clear();
  }
  // (layer, bank, rows, chains, busy_ms, k2d_ms, window_ms, wait_ms) per
  // assembled chain since set_stats, after the step's synchronize; window
  // and wait are NaN for a chain kicked before the stats were on.
  std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, double, double, double, double>> take_chains() {
    std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t, double, double, double, double>> out;
    for (const Chain& c : chains_) {
      const double nan = std::nan("");
      out.emplace_back(c.layer, c.bank, c.rows, c.chains, c.busy_ms, c.k2d_ms,
                       c.ev ? c.ev->elapsedTime(*c.ev2) : nan, c.ev ? c.ev2->elapsedTime(*c.ev3) : nan);
    }
    chains_.clear();
    kick_ev_.clear();
    stats_ = false;
    return out;
  }

  int64_t size() const { return static_cast<int64_t>(rts_.size()); }

  // The fused epilogue on or off; on only where the op has a kernel for the
  // runtimes' device (the CPU reference with allow_cpu: tests). Returns the
  // state in effect.
  bool set_fused(bool on, bool allow_cpu) {
    const at::Device dev = rts_.at(0)->lib->device();
    fused_ = on && (dev.is_cuda() || allow_cpu) && npu_epi::fused_ok(dev);
    if (fused_ && rts_.size() > static_cast<size_t>(npu_epi::kMaxPerTile)) fused_ = false;
    return fused_;
  }
  bool fused() const { return fused_; }
  // The runtime-switch count's "last kick" is chunk c's runtime (tests: as
  // after a step's wake kick on half 0).
  void set_last_chunk(int64_t c) { g_last_rt_id = rts_.at(static_cast<size_t>(c))->id(); }

 private:
  void finish_qwen4(int64_t layer_idx, int64_t shape, int64_t seq, int64_t bank, int64_t k,
                    const std::vector<Tensor>& out) {
    const auto& rt = rts_.at(0);
    std::vector<Tensor> dests;
    std::vector<int64_t> c_cols, ns;
    int64_t col = 0;
    for (const Tensor& o : out) {
      dests.push_back(o.slice(0, 0, k));
      c_cols.push_back(col);
      ns.push_back(o.size(1));
      col += o.size(1);
    }
    EventPtr ev, ev2, ev3;
    if (stats_) {
      auto it = kick_ev_.find(bank);
      if (it != kick_ev_.end()) ev = it->second;
    }
    if (ev) {
      ev2 = event();
      rt->wait(seq, bank);
      ev3 = event();
      epilogue(*rt, seq, bank, dests, c_cols, ns, false);
    } else {
      epilogue(*rt, seq, bank, dests, c_cols, ns, true);
    }
    if (debug_) {
      char ms[32];
      std::snprintf(ms, sizeof ms, "%.1f", rt->busy_ms(seq, bank));
      log(logger_.c_str(), kInfo,
          "libstrix: npu layer " + std::to_string(layer_idx) + " bank " + std::to_string(bank) + " rows " +
              std::to_string(k) + ": NPU " + ms + " ms");
    }
    if (stats_) {
      const std::vector<int64_t> st = rt->take_stats();  // this chain's delta (chains != 1: see the wake)
      const size_t i = 3 * static_cast<size_t>(shape);
      chains_.push_back({layer_idx, bank, k, st.at(i), static_cast<double>(st.at(i + 1)) / 1e6,
                         static_cast<double>(st.at(i + 2)) / 1e6, ev, ev2, ev3});
    }
  }

  static std::vector<std::pair<int64_t, int64_t>> cols_of(const std::vector<int64_t>& c_cols,
                                                         const std::vector<int64_t>& ns) {
    std::vector<std::pair<int64_t, int64_t>> cols;
    for (size_t j = 0; j < c_cols.size(); ++j) cols.emplace_back(c_cols[j], ns[j]);
    return cols;
  }

  // One chain's epilogues into dests: result_into, or with the fused
  // epilogue and two or more destinations one launch for all of them.
  void epilogue(NpuRuntime& rt, int64_t seq, int64_t bank, const std::vector<Tensor>& dests,
                const std::vector<int64_t>& c_cols, const std::vector<int64_t>& ns, bool wait) {
    if (!fused_ || dests.size() < 2 || dests.size() > static_cast<size_t>(npu_epi::kMaxTiles)) {
      rt.result_into(seq, dests, c_cols, ns, bank, false, wait);
      return;
    }
    const EpiSource src = rt.epi_source(seq, bank, wait);
    std::vector<int64_t> tiles;
    for (size_t j = 0; j < dests.size(); ++j)
      tiles.insert(tiles.end(), {static_cast<int64_t>(j), src.rows, ns[j], c_cols[j], 0, 0, 1});
    npu_epi::fused_epilogue({src}, dests, tiles);
    rt.epi_diag(seq, bank, cols_of(c_cols, ns));
  }

  void synchronize() const { synchronize_device(rts_.at(0)->lib->device()); }

  EventPtr event() const {
    auto ev = std::make_shared<c10::Event>(c10::DeviceType::CUDA, c10::EventFlag::BACKEND_DEFAULT);
    ev->record(current_stream_of(rts_.at(0)->lib->device()));
    return ev;
  }

  std::vector<c10::intrusive_ptr<NpuRuntime>> rts_;
  std::vector<int64_t> layer_off_, stride_, boff_, koff_;
  std::string logger_;
  bool count_switches_, debug_;
  bool stats_ = false;
  bool fused_ = false;
  std::map<int64_t, EventPtr> kick_ev_;
  std::vector<Chain> chains_;
};

void add_npu_qwen(pyb::module_& m) {
  m.def("npu_qwen_rows", &npu_rows, pyb::arg("m"), pyb::arg("sizes"), pyb::arg("gpu_only") = false);
  m.def("npu_qwen_split4", &split_qwen4, pyb::arg("n"));
  m.def("npu_qwen_split35", &split_q35, pyb::arg("n"), pyb::arg("sizes"), pyb::arg("gpu_only") = false);
  m.def("npu_qwen_runtime_switches", [] { return g_runtime_switches; });
  // qwen3_5_npu's `_State.last_rt = None; _State.runtime_switches = n`.
  m.def("npu_qwen_reset_switches", [](int64_t n, bool forget_last) {
    g_runtime_switches = n;
    if (forget_last) g_last_rt_id = 0;
  }, pyb::arg("n") = 0, pyb::arg("forget_last") = true);
}

}  // namespace

STRIX_PY_REGISTER(add_npu_qwen);

}  // namespace strix::npu_api

// Called by npu_runtime.cpp's fragment after NpuRuntime is registered.
void strix::npu_api::register_npu_group(torch::Library& m) {
  m.class_<NpuGroup>("NpuGroup")
      .def(torch::init<std::vector<c10::intrusive_ptr<NpuRuntime>>, std::vector<int64_t>, std::vector<int64_t>,
                       std::vector<int64_t>, std::vector<int64_t>, std::string, bool, bool>())
      .def("kick", &NpuGroup::kick)
      .def("kick_chunk", &NpuGroup::kick_chunk)
      .def("assemble_qwen4", &NpuGroup::assemble_qwen4)
      .def("assemble_qwen4_into", &NpuGroup::assemble_qwen4_into)
      .def("assemble_q35", &NpuGroup::assemble_q35)
      .def("assemble_q35_into", &NpuGroup::assemble_q35_into)
      .def("warm_rows_shape_bank", &NpuGroup::warm_rows_shape_bank)
      .def("warm_rows_bank", &NpuGroup::warm_rows_bank)
      .def("set_stats", &NpuGroup::set_stats)
      .def("take_chains", &NpuGroup::take_chains)
      .def("size", &NpuGroup::size)
      .def("set_last_chunk", &NpuGroup::set_last_chunk)
      .def("set_fused", &NpuGroup::set_fused)
      .def("fused", &NpuGroup::fused);
}
