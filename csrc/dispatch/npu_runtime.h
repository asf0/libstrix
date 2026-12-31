// SPDX-License-Identifier: GPL-3.0-only
// torch.classes.strix.NpuRuntime (npu_runtime.cpp registers it), declared for
// the per-model NPU classes that drive it from their own files: NpuRaon
// (npu_raon.cpp) and NpuGroup (npu_qwen.cpp). See npu_runtime.cpp for the
// numerics, the shift and STRIX_NPU_DIAG.
#pragma once

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <torch/custom_class.h>
#include <torch/library.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "dispatch/common.h"
#include "dispatch/npu_common.h"
#include "npu/program.h"

namespace strix::npu_api {

using at::Tensor;

inline constexpr char kLogger[] = "vllm.strix_vllm.npu";

// npu.py's module helpers (npu_runtime.cpp).
std::string name_of(int64_t shape);                               // SHAPE_NAMES[shape]
[[noreturn]] void value_error(const std::string& msg);            // ValueError(msg)
void check(RuntimeApi& lib, int rc, const std::string& what);     // _check: "strix-npu <what>: ..."
int64_t shift_for(double max_abs);
int64_t rms_shift(double l1, double l2, double r, int64_t k = kK);
int64_t diag_chains();                                            // STRIX_NPU_DIAG
ProgramInfo geometry(int64_t shape, int64_t rows, int64_t shift);
int64_t pitch_of(int64_t shape);                                  // npu.pitch, cached

// The per-model classes, registered by npu_runtime.cpp's fragment right after
// NpuRuntime (their signatures name it, and fragments in different files run
// in no fixed order).
void register_npu_raon(torch::Library& m);   // npu_raon.cpp
void register_npu_group(torch::Library& m);  // npu_qwen.cpp

using Norms = std::map<int64_t, std::pair<double, double>>;  // shape -> (max L1, max L2)

// One chain's C arena and scales, as strix::npu_chain_epilogue_fused takes
// them (NpuRuntime::epi_source).
struct EpiSource {
  int64_t c_ptr, c_len, pitch, shift, rows;
  Tensor a_scale, b_scale;
};

// ---- the dispatcher ops the runtime calls ------------------------------------

using OT = std::optional<Tensor>;
inline const OpHandle<Tensor(const Tensor&, int64_t, int64_t, int64_t, const OT&)> kPack{
    "strix::npu_chain_pack_ptr"};
inline const OpHandle<Tensor(int64_t, int64_t, int64_t, int64_t, const Tensor&, const Tensor&, int64_t,
                      int64_t, int64_t, const OT&, int64_t, int64_t, bool)>
    kEpilogue{"strix::npu_chain_apply_epilogue_ptr"};
inline const OpHandle<Tensor(const Tensor&, const Tensor&, int64_t, const Tensor&, const Tensor&,
                             int64_t, int64_t, Tensor&)>
    kMoePackA{"strix::npu_moe_pack_a_ptr"};
inline const OpHandle<Tensor(int64_t, int64_t, int64_t, int64_t, const Tensor&, const Tensor&,
                             const Tensor&, const Tensor&, int64_t, Tensor&, int64_t)>
    kMoeEpiAct{"strix::npu_moe_epilogue_act_ptr"};

// ---- _Diag ------------------------------------------------------------------

using NormsK = std::map<std::pair<int64_t, int64_t>, std::pair<double, double>>;  // (shape, k) -> (l1, l2)

class Diag {
 public:
  Diag(int64_t chains, std::map<int64_t, int64_t> shifts, Norms norms, at::Device device,
       int64_t k = kK, NormsK norms_k = {})
      : left(chains),
        shifts_(std::move(shifts)),
        norms_(std::move(norms)),
        norms_k_(std::move(norms_k)),
        device_(device),
        k_(k) {
    for (size_t s = 0; s < 2; ++s)
      sat_[s] = at::zeros({}, at::TensorOptions().dtype(at::kLong).device(device));
    for (size_t s = 0; s < 2; ++s)
      rms_[s] = at::zeros({}, at::TensorOptions().dtype(at::kFloat).device(device));
  }

  void kicked(int64_t shape, const Tensor& x, const Tensor& a_scale) {
    if (left <= 0) return;
    const int64_t lk = x.size(1);
    const Tensor n = at::linalg_vector_norm(x.to(at::kFloat), 2, at::IntArrayRef{1});  // x.float().norm(dim=1)
    const Tensor s = a_scale.slice(0, 0, x.size(0));
    const Tensor r = at::where(
        s > 0, n / (at::where(s > 0, s, at::Scalar(1.0)) * std::sqrt(static_cast<double>(lk))),
        at::Scalar(0.0));
    if (lk == k_) {
      Tensor& m = rms_.at(static_cast<size_t>(shape));
      at::maximum_out(m, m, r.max());
    } else {
      auto& b = extra_[{shape, lk}];
      if (!b.rms.defined()) b.rms = at::zeros({}, at::TensorOptions().dtype(at::kFloat).device(device_));
      at::maximum_out(b.rms, b.rms, r.max());
    }
  }

  void read(int64_t shape, int64_t lk, int64_t layer_shift, const Tensor& c16,
            const std::vector<std::pair<int64_t, int64_t>>& cols) {
    if (left <= 0) return;
    if (lk == k_) {
      for (const auto& [c_col, n] : cols) {
        const Tensor v = c16.slice(1, c_col, c_col + n);
        sat_.at(static_cast<size_t>(shape)).add_(((v == 32767) | (v == -32768)).sum());
        values_.at(static_cast<size_t>(shape)) += v.numel();
      }
    } else {
      auto& b = extra_[{shape, lk}];
      if (!b.sat.defined()) b.sat = at::zeros({}, at::TensorOptions().dtype(at::kLong).device(device_));
      b.shift = std::max(b.shift, layer_shift);
      for (const auto& [c_col, n] : cols) {
        const Tensor v = c16.slice(1, c_col, c_col + n);
        b.sat.add_(((v == 32767) | (v == -32768)).sum());
        b.values += v.numel();
      }
    }
    chains_ += 1;
    left -= 1;
    if (left == 0) report();
  }

  int64_t left;

 private:
  struct ExtraBucket {
    Tensor sat;
    Tensor rms;
    int64_t values = 0;
    int64_t shift = 0;
  };
  void report() {
    std::string parts;
    for (int64_t s = 0; s < 2; ++s) {
      const auto si = static_cast<size_t>(s);
      if (!values_[si]) continue;
      const double r = rms_[si].item<double>() + 0.5;
      auto itk = norms_k_.find({s, k_});
      auto it = norms_.find(s);
      const auto [l1, l2] = itk != norms_k_.end()
                                ? itk->second
                                : (it == norms_.end() ? std::pair<double, double>{0.0, 0.0} : it->second);
      char rs[64];
      std::snprintf(rs, sizeof rs, "%.2f", r);
      if (!parts.empty()) parts += "; ";
      parts += name_of(s) + " shift " + std::to_string(shifts_.at(s)) + ": " +
               std::to_string(sat_[si].item<int64_t>()) + " of " + std::to_string(values_[si]) +
               " C16 values at +-32767/-32768, largest row code RMS <= " + rs + " (rms:" + rs +
               " gives shift " + std::to_string(rms_shift(l1, l2, 127.0 < r ? 127.0 : r, k_)) + ")";
    }
    for (const auto& [key, b] : extra_) {
      if (!b.values) continue;
      const auto [s, lk] = key;
      const double r = (b.rms.defined() ? b.rms.item<double>() : 0.0) + 0.5;
      auto itk = norms_k_.find(key);
      const auto [l1, l2] = itk == norms_k_.end() ? std::pair<double, double>{0.0, 0.0} : itk->second;
      char rs[64];
      std::snprintf(rs, sizeof rs, "%.2f", r);
      if (!parts.empty()) parts += "; ";
      parts += name_of(s) + "(K=" + std::to_string(lk) + ") shift " + std::to_string(b.shift) + ": " +
               std::to_string(b.sat.item<int64_t>()) + " of " + std::to_string(b.values) +
               " C16 values at +-32767/-32768, largest row code RMS <= " + rs + " (rms:" + rs +
               " gives shift " + std::to_string(rms_shift(l1, l2, 127.0 < r ? 127.0 : r, lk)) + ")";
    }
    log(kLogger, kWarning, "libstrix: npu diag over " + std::to_string(chains_) + " chains: " + parts);
  }

  int64_t chains_ = 0;
  std::map<int64_t, int64_t> shifts_;
  Norms norms_;
  NormsK norms_k_;
  at::Device device_;
  int64_t k_ = kK;
  std::array<Tensor, 2> sat_, rms_;
  std::array<int64_t, 2> values_{0, 0};
  std::map<std::pair<int64_t, int64_t>, ExtraBucket> extra_;
};

// ---- NpuRuntime ---------------------------------------------------------------

struct Pending {
  int64_t seq, layer, shape, rows;
  ProgramInfo info;
};

struct Arena {
  uint64_t dev = 0;
  size_t n = 0;
};

using Live = std::vector<std::tuple<int64_t, int64_t, int64_t>>;  // (layer, shape, n), dict order

// One NPU runtime with every layer's projection panels resident, `banks`
// independent A/C arena sets. Every call enqueues on the current stream.
struct NpuRuntime : torch::CustomClassHolder {
  NpuRuntime(std::shared_ptr<RuntimeApi> lib_, void* handle, int64_t rows_max, int64_t banks,
             Live live, const Norms& norms, std::vector<int64_t> moe_groups = {},
             std::map<std::pair<int64_t, int64_t>, int64_t> layer_k = {}, NormsK norms_k = {})
      : lib(std::move(lib_)),
        h(handle),
        id_(next_id()),
        rows_max_(rows_max),
        banks_(banks),
        live_(std::move(live)),
        moe_groups_(std::move(moe_groups)),
        layer_k_(std::move(layer_k)) {
    pending_.assign(static_cast<size_t>(std::max<int64_t>(banks, 0)), std::nullopt);
    RuntimeApi& L = *lib;
    for (const auto& [layer, shape, n] : live_)
      if (std::find(used_.begin(), used_.end(), shape) == used_.end()) used_.push_back(shape);
    if (!moe_groups_.empty() && std::find(used_.begin(), used_.end(), kGdnIn) == used_.end())
      used_.push_back(kGdnIn);
    std::sort(used_.begin(), used_.end());
    std::map<int64_t, ProgramInfo> full;
    for (int64_t s : used_) full[s] = info(s, rows_max);
    for (int64_t s : used_) {
      const ProgramInfo& i = full[s];
      if (i.kind != kKindChain || i.c_type != kCInt16)
        throw std::runtime_error(name_of(s) + ": the runtime reports program kind " +
                                 std::to_string(i.kind) +
                                 "; this module drives chain programs (kind 1) only");
    }
    for (int64_t s : used_) shift_[s] = full[s].shift;
    for (int64_t b = 0; b < banks; ++b) {
      uint64_t dev = 0;
      void* host = nullptr;
      size_t n = 0;
      check(L, L.arena(h, 0, static_cast<size_t>(b), 0, &dev, &host, &n), "A arena");
      a_.push_back({dev, n});
      std::map<int64_t, Arena> cs;
      for (int64_t s : used_) {
        check(L, L.arena(h, 1, static_cast<size_t>(b), static_cast<int>(s), &dev, &host, &n), "C arena");
        cs[s] = {dev, n};
      }
      c_.push_back(std::move(cs));
    }
    // Panels and resolved per-layer shift each layer's chain runs.
    bool zero = false;
    for (const auto& [layer, shape, n] : live_) {
      const size_t p = L.layer_panels(h, static_cast<size_t>(layer), static_cast<int>(shape));
      panels_[{layer, shape}] = static_cast<int64_t>(p);
      zero = zero || p == 0;
      const int ls = L.layer_shift(h, static_cast<size_t>(layer), static_cast<int>(shape));
      layer_shift_[{layer, shape}] = ls >= 0 ? static_cast<int64_t>(ls) : shift_.at(shape);
    }
    if (zero) check(L, -1, "layer panels");
    // Host memory the runtime pinned: the A and C arenas and every resident
    // layer's packed weight panels (npu.reserve_for_kv_sizing).
    int64_t pinned = 0;
    for (const Arena& a : a_) pinned += static_cast<int64_t>(a.n);
    for (const auto& cs : c_)
      for (const auto& [s, a] : cs) pinned += static_cast<int64_t>(a.n);
    for (const auto& [layer, shape, n] : live_) {
      auto it = layer_k_.find({layer, shape});
      const int64_t b_bytes =
          (it != layer_k_.end() && it->second != static_cast<int64_t>(full[shape].k))
              ? static_cast<int64_t>(strix::npu::chain_b_panel_bytes(static_cast<uint32_t>(it->second)))
              : static_cast<int64_t>(full[shape].b_bytes);
      pinned += b_bytes * panels_[{layer, shape}];
    }
    pinned_ = pinned;
    // The per-row activation scales of a bank's kick: written by the pack,
    // read by the epilogues, valid from prepare_bank to retire like the A arena.
    if (full.empty()) value_error("max() arg is an empty sequence");
    int64_t a_rows = 0;
    bool first = true;
    for (const auto& [s, i] : full) {
      if (first || i.rows > a_rows) a_rows = i.rows;
      first = false;
    }
    const at::Device dev = lib->device();
    for (int64_t b = 0; b < banks; ++b)
      a_scale_.push_back(at::zeros({a_rows}, at::TensorOptions().dtype(at::kFloat).device(dev)));
    // Each layer's per-column weight scales, once.
    for (const auto& [layer, shape, n] : live_) {
      const int64_t p = full[shape].pitch;
      std::vector<float> buf(static_cast<size_t>(p), 0.0f);
      check(L, L.layer_scales(h, static_cast<size_t>(layer), static_cast<int>(shape), buf.data(),
                              static_cast<size_t>(p)),
            "layer " + std::to_string(layer) + " scales");
      b_scale_[{layer, shape}] = at::from_blob(buf.data(), {p}, at::kFloat).clone().to(dev);
    }
    if (!moe_groups_.empty()) {
      moe_shift_ = static_cast<int64_t>(L.moe_shift(h));
      pinned_ += static_cast<int64_t>(L.moe_pinned_bytes(h));
      for (int64_t gid : moe_groups_) {
        const auto e = static_cast<int64_t>(L.moe_experts(h, static_cast<size_t>(gid)));
        const auto p = static_cast<int64_t>(L.moe_pitch(h, static_cast<size_t>(gid)));
        const auto pn = static_cast<int64_t>(L.moe_panels(h, static_cast<size_t>(gid)));
        if (e <= 0 || p <= 0 || pn <= 0) check(L, -1, "moe group " + std::to_string(gid));
        moe_experts_[gid] = e;
        moe_pitch_[gid] = p;
        moe_panels_[gid] = pn;
        std::vector<float> buf(static_cast<size_t>(e * p), 0.0f);
        check(L, L.moe_scales(h, static_cast<size_t>(gid), buf.data(), buf.size()),
              "moe group " + std::to_string(gid) + " scales");
        moe_b_scale_[gid] = at::from_blob(buf.data(), {e, p}, at::kFloat).clone().to(dev);
      }
    }
    const int64_t chains = diag_chains();
    if (chains) diag_.emplace(chains, shift_, norms, dev, full.begin()->second.k, std::move(norms_k));
  }
  // Releases the runtime without closing it (see the header comment).
  ~NpuRuntime() override = default;

  // The program a `rows`-row kick of `shape` runs, cached per kick size.
  ProgramInfo info(int64_t shape, int64_t rows) {
    const std::pair<int64_t, int64_t> key{shape, rows};
    if (auto it = info_.find(key); it != info_.end()) return it->second;
    ProgramInfo i{};
    i.struct_size = sizeof(i);
    check(*lib, lib->program_info(h, static_cast<int>(shape), static_cast<size_t>(rows), &i),
          "program info");
    info_[key] = i;
    return i;
  }
  std::vector<int64_t> info_list(int64_t shape, int64_t rows) { return info_values(info(shape, rows)); }
  int64_t pitch(int64_t shape) { return info(shape, rows_max_).pitch; }

  // Packs x ([n, 2560] bf16, unit column stride) into the bank's A arena on
  // the current stream and queues the layer's chain. `rows` (>= n) runs the
  // program of that many rows, the rows past n packed as zeros.
  int64_t kick(int64_t layer, int64_t shape, const Tensor& x, int64_t bank, std::optional<int64_t> rows_) {
    const int64_t n = x.size(0);
    const int64_t rows = rows_.value_or(n);
    if (!(0 < n && n <= rows && rows <= rows_max_))
      value_error("kick of " + std::to_string(n) + " rows as " + std::to_string(rows) +
                  ", the runtime holds 1.." + std::to_string(rows_max_));
    if (auto it = layer_k_.find({layer, shape}); it != layer_k_.end()) {
      if (x.dim() != 2 || x.size(1) != it->second)
        value_error("kick layer " + std::to_string(layer) + ": input width " +
                    std::to_string(x.dim() == 2 ? x.size(1) : -1) + ", expected " +
                    std::to_string(it->second));
    }
    ProgramInfo i = info(shape, rows);
    if (auto it = layer_shift_.find({layer, shape}); it != layer_shift_.end())
      i.shift = static_cast<uint32_t>(it->second);
    RuntimeApi& L = *lib;
    void* stream = current_stream(L.device());
    check(L, L.prepare_bank(h, static_cast<size_t>(bank), stream), "prepare");
    const Arena& a = a_.at(py_index(bank, a_.size()));
    const Tensor& a_scale = a_scale_.at(py_index(bank, a_scale_.size()));
    kPack(x, static_cast<int64_t>(a.dev), static_cast<int64_t>(a.n), int64_t{i.rows}, OT(a_scale));
    uint32_t seq = 0;
    check(L,
          L.kick(h, static_cast<size_t>(layer), static_cast<int>(shape), static_cast<size_t>(bank),
                 static_cast<size_t>(rows), stream, &seq),
          "kick");
    pending_.at(py_index(bank, pending_.size())) = Pending{seq, layer, shape, n, i};
    if (diag_) diag_->kicked(shape, x, a_scale);
    return seq;
  }

  // Packs grouped MoE experts into `bank`'s A arena on the current stream and
  // submits a single-context multi-expert chain on XDNA2.
  int64_t kick_grouped(int64_t group_id, int64_t bank, const Tensor& x, const Tensor& slot_ids,
                       int64_t top_k, const Tensor& expert_meta_pack, const Tensor& group_map,
                       const std::vector<int64_t>& items_flat, Tensor a_scales) {
    TORCH_CHECK_VALUE(!items_flat.empty() && items_flat.size() % 4 == 0,
                      "kick_grouped: items_flat must be non-empty 4-tuples (expert, rows, a_off, c_off)");
    const size_t n_items = items_flat.size() / 4;
    std::vector<GroupedItemSpec> items;
    items.reserve(n_items);
    for (size_t i = 0; i < n_items; ++i) {
      items.push_back({static_cast<uint32_t>(items_flat[4 * i]),
                       static_cast<uint32_t>(items_flat[4 * i + 1]),
                       static_cast<uint64_t>(items_flat[4 * i + 2]),
                       static_cast<uint64_t>(items_flat[4 * i + 3])});
    }
    RuntimeApi& L = *lib;
    void* stream = current_stream(L.device());
    check(L, L.prepare_bank(h, static_cast<size_t>(bank), stream), "prepare");
    const Arena& a = a_.at(py_index(bank, a_.size()));
    kMoePackA(x, slot_ids, top_k, expert_meta_pack, group_map, static_cast<int64_t>(a.dev),
              static_cast<int64_t>(a.n), a_scales);
    uint32_t seq = 0;
    check(L,
          L.kick_grouped(h, static_cast<size_t>(group_id), static_cast<size_t>(bank), items.data(),
                         items.size(), stream, &seq),
          "kick_grouped");
    ProgramInfo pi{};
    pi.pitch = static_cast<uint32_t>(moe_pitch_.at(group_id));
    pi.shift = static_cast<uint32_t>(moe_shift_);
    pending_.at(py_index(bank, pending_.size())) = Pending{seq, group_id, kGdnIn, 0, pi};
    return seq;
  }

  // Waits for a grouped MoE kick (when `wait` is true), dequants C16 + applies
  // fused SiLU/GeLU-tanh activation, and scatters directly into cache2[slot_ids].
  void moe_result_act(int64_t seq, int64_t bank, const Tensor& a_scales, const Tensor& slot_ids,
                      const Tensor& expert_meta_epi, int64_t total_rows, Tensor cache2,
                      int64_t act_kind, bool wait) {
    const Pending p = of(seq, bank);
    if (wait)
      check(*lib, lib->wait_gpu(h, static_cast<size_t>(bank), static_cast<uint32_t>(seq),
                                current_stream(lib->device())),
            "wait");
    const Arena& c = c_.at(py_index(bank, c_.size())).at(kGdnIn);
    const Tensor& bs = moe_b_scale_.at(p.layer);
    kMoeEpiAct(static_cast<int64_t>(c.dev), static_cast<int64_t>(c.n), moe_pitch_.at(p.layer),
               moe_shift_, a_scales, bs, slot_ids, expert_meta_epi, total_rows, cache2, act_kind);
  }

  Tensor moe_b_scale(int64_t group_id) const { return moe_b_scale_.at(group_id); }
  int64_t moe_shift() const { return moe_shift_; }
  int64_t moe_pitch(int64_t group_id) const { return moe_pitch_.at(group_id); }
  int64_t moe_panels(int64_t group_id) const { return moe_panels_.at(group_id); }
  int64_t moe_experts(int64_t group_id) const { return moe_experts_.at(group_id); }
  std::vector<int64_t> moe_groups() const { return moe_groups_; }

  const Pending& of(int64_t seq, int64_t bank) const {
    const auto& p = pending_.at(py_index(bank, pending_.size()));
    if (!p || p->seq != seq)
      throw std::runtime_error("strix-npu: bank " + std::to_string(bank) + " has no pending kick " +
                               std::to_string(seq));
    return *p;
  }

  // The current stream waits for the chain (warm-up and wake chains, whose C
  // nobody reads); retire follows.
  void wait(int64_t seq, int64_t bank) {
    of(seq, bank);
    check(*lib, lib->wait_gpu(h, static_cast<size_t>(bank), static_cast<uint32_t>(seq),
                              current_stream(lib->device())),
          "wait");
  }

  // The bank's int16 C arena as a [rows, pitch] view. Read it only after
  // wait, and not after retire.
  Tensor c16(int64_t seq, int64_t bank) {
    TORCH_CHECK(h != nullptr, "strix-npu: runtime is closed");
    const Pending& p = of(seq, bank);
    const Arena& c = c_.at(py_index(bank, c_.size())).at(p.shape);
    const auto pitch = static_cast<int64_t>(p.info.pitch);
    return at::from_blob(reinterpret_cast<void*>(c.dev), {static_cast<int64_t>(c.n)},
                         at::TensorOptions().dtype(at::kByte).device(lib->device()))
        .view(at::kShort)
        .slice(0, 0, p.rows * pitch)
        .view({p.rows, pitch});
  }

  // Enqueues the wait for the chain (unless `wait` is false) and the epilogue
  // of each destination: outs[j] (bf16 [>= rows, ns[j]], unit column stride)
  // gets C columns [c_cols[j], c_cols[j] + ns[j]) of the kick's rows
  // (`accumulate`: added in fp32). The bank stays valid until retire.
  void result_into(int64_t seq, const std::vector<Tensor>& outs, const std::vector<int64_t>& c_cols,
                   const std::vector<int64_t>& ns, int64_t bank, bool accumulate, bool wait) {
    TORCH_CHECK_VALUE(outs.size() == c_cols.size() && outs.size() == ns.size(),
                      "result_into: outs, c_cols and ns differ in length");
    const Pending p = of(seq, bank);
    if (wait)
      check(*lib, lib->wait_gpu(h, static_cast<size_t>(bank), static_cast<uint32_t>(seq),
                                current_stream(lib->device())),
            "wait");
    const Arena& c = c_.at(py_index(bank, c_.size())).at(p.shape);
    const Tensor& b_scale = b_scale_.at({p.layer, p.shape});
    const Tensor& a_scale = a_scale_.at(py_index(bank, a_scale_.size()));
    for (size_t j = 0; j < outs.size(); ++j)
      kEpilogue(static_cast<int64_t>(c.dev), static_cast<int64_t>(c.n), int64_t{p.info.pitch},
                int64_t{p.info.shift}, a_scale, b_scale, p.rows, ns[j], c_cols[j], OT(outs[j]), 0, 0,
                accumulate);
    if (diag_ && diag_->left > 0) {
      std::vector<std::pair<int64_t, int64_t>> cols;
      for (size_t j = 0; j < outs.size(); ++j) cols.emplace_back(c_cols[j], ns[j]);
      auto itk = layer_k_.find({p.layer, p.shape});
      const int64_t lk = itk != layer_k_.end() ? itk->second : static_cast<int64_t>(p.info.k);
      diag_->read(p.shape, lk, static_cast<int64_t>(p.info.shift), c16(seq, bank), cols);
    }
  }

  // The fused epilogue's view of result_into: enqueues the wait (unless
  // `wait` is false) and returns the chain's C arena and scales; the caller
  // folds it into one strix::npu_chain_epilogue_fused launch with the bank's
  // other chains, then calls epi_diag with the columns it read.
  EpiSource epi_source(int64_t seq, int64_t bank, bool wait) {
    const Pending p = of(seq, bank);
    if (wait)
      check(*lib, lib->wait_gpu(h, static_cast<size_t>(bank), static_cast<uint32_t>(seq),
                                current_stream(lib->device())),
            "wait");
    const Arena& c = c_.at(py_index(bank, c_.size())).at(p.shape);
    return {static_cast<int64_t>(c.dev), static_cast<int64_t>(c.n), int64_t{p.info.pitch}, int64_t{p.info.shift},
            p.rows, a_scale_.at(py_index(bank, a_scale_.size())), b_scale_.at({p.layer, p.shape})};
  }
  // STRIX_NPU_DIAG after a fused epilogue: what result_into reads after its own.
  void epi_diag(int64_t seq, int64_t bank, const std::vector<std::pair<int64_t, int64_t>>& cols) {
    if (diag_ && diag_->left > 0) {
      const Pending& p = of(seq, bank);
      auto itk = layer_k_.find({p.layer, p.shape});
      const int64_t lk = itk != layer_k_.end() ? itk->second : static_cast<int64_t>(p.info.k);
      diag_->read(p.shape, lk, static_cast<int64_t>(p.info.shift), c16(seq, bank), cols);
    }
  }

  // After the last consumer of the bank (its epilogues) is enqueued on the
  // current stream: frees the bank's A arena, C arena and a_scale.
  void retire(int64_t seq, int64_t bank) {
    of(seq, bank);
    check(*lib, lib->retire(h, static_cast<size_t>(bank), static_cast<uint32_t>(seq),
                            current_stream(lib->device())),
          "retire");
    pending_.at(py_index(bank, pending_.size())).reset();
  }

  // Blocks until (bank, seq) completes; its NPU time (diagnostics only).
  double busy_ms(int64_t seq, int64_t bank) {
    uint64_t ns = 0;
    check(*lib, lib->wait_host(h, static_cast<size_t>(bank), static_cast<uint32_t>(seq), &ns), "wait_host");
    return static_cast<double>(ns) / 1e6;
  }

  // [chains, busy_ns, kick_to_done_ns] of GdnIn then QsaIn since the last call.
  std::vector<int64_t> take_stats() {
    uint64_t out[6] = {};
    check(*lib, lib->take_stats(h, out), "stats");
    return std::vector<int64_t>(out, out + 6);
  }

  // After `ms` without a chain (and every `ms` while idle) the runtime sends a
  // firmware query that keeps the NPU out of runtime suspend; 0 turns it off.
  bool set_keepalive(int64_t ms) {
    check(*lib, lib->set_keepalive(h, static_cast<uint64_t>(ms)), "keepalive");
    return true;
  }

  // Totals since open: keep-alive queries, chains that switched hardware
  // context within this runtime, chains on the recovery streams.
  c10::Dict<std::string, int64_t> counters() {
    uint64_t out[3] = {};
    check(*lib, lib->counters(h, out, 3), "counters");
    c10::Dict<std::string, int64_t> d;
    d.insert("keepalives", static_cast<int64_t>(out[0]));
    d.insert("context_switches", static_cast<int64_t>(out[1]));
    d.insert("full_chains", static_cast<int64_t>(out[2]));
    return d;
  }

  // Raises if any chain failed: the C rows of that chain are not to be used.
  void check_error() { check(*lib, lib->check_error(h), "chain"); }
  // Forgets a chain error that left the context recoverable.
  void clear_error() { check(*lib, lib->clear_error(h), "clear_error"); }
  void close() {
    if (h) {
      void* hh = h;
      h = nullptr;
      a_.clear();
      c_.clear();
      pending_.clear();
      check(*lib, lib->close(hh), "close");
    }
  }

  // Opaque monotonic runtime identity (never holds a strong reference).
  uint64_t id() const { return id_; }

  // ---- the state npu.py kept as attributes ----
  int64_t rows_max() const { return rows_max_; }
  int64_t banks() const { return banks_; }
  int64_t pinned_bytes() const { return pinned_; }
  // [layer0, shape0, layer1, shape1, ...] in the order the layers were added.
  std::vector<int64_t> layers() const {
    std::vector<int64_t> out;
    for (const auto& [layer, shape, n] : live_) {
      out.push_back(layer);
      out.push_back(shape);
    }
    return out;
  }
  std::vector<int64_t> shapes() const { return used_; }
  int64_t live(int64_t layer, int64_t shape) const {
    for (const auto& [l, s, n] : live_)
      if (l == layer && s == shape) return n;
    TORCH_CHECK_INDEX(false, "no layer ", layer, " of shape ", shape);
  }
  int64_t shift(int64_t shape) const { return shift_.at(shape); }
  int64_t layer_shift(int64_t layer, int64_t shape) const { return layer_shift_.at({layer, shape}); }
  bool diag_active() const { return diag_.has_value() && diag_->left > 0; }
  int64_t panels(int64_t layer, int64_t shape) const { return panels_.at({layer, shape}); }
  std::vector<int64_t> a_arena(int64_t bank) const {
    TORCH_CHECK(h != nullptr, "strix-npu: runtime is closed");
    const Arena& a = a_.at(py_index(bank, a_.size()));
    return {static_cast<int64_t>(a.dev), static_cast<int64_t>(a.n)};
  }
  std::vector<int64_t> c_arena(int64_t bank, int64_t shape) const {
    TORCH_CHECK(h != nullptr, "strix-npu: runtime is closed");
    const Arena& c = c_.at(py_index(bank, c_.size())).at(shape);
    return {static_cast<int64_t>(c.dev), static_cast<int64_t>(c.n)};
  }
  Tensor a_scale(int64_t bank) const { return a_scale_.at(py_index(bank, a_scale_.size())); }
  Tensor b_scale(int64_t layer, int64_t shape) const { return b_scale_.at({layer, shape}); }

  std::shared_ptr<RuntimeApi> lib;
  void* h;

 private:
  static uint64_t next_id() {
    static std::atomic<uint64_t> seq{1};
    return seq.fetch_add(1, std::memory_order_relaxed);
  }
  uint64_t id_;
  int64_t rows_max_, banks_;
  Live live_;
  std::vector<int64_t> used_;
  std::map<std::pair<int64_t, int64_t>, ProgramInfo> info_;
  std::vector<std::optional<Pending>> pending_;
  std::map<int64_t, int64_t> shift_;
  std::vector<Arena> a_;
  std::vector<std::map<int64_t, Arena>> c_;
  std::map<std::pair<int64_t, int64_t>, int64_t> panels_;
  int64_t pinned_ = 0;
  std::vector<Tensor> a_scale_;
  std::map<std::pair<int64_t, int64_t>, Tensor> b_scale_;
  std::vector<int64_t> moe_groups_;
  int64_t moe_shift_ = 0;
  std::map<int64_t, int64_t> moe_experts_;
  std::map<int64_t, int64_t> moe_panels_;
  std::map<int64_t, int64_t> moe_pitch_;
  std::map<int64_t, Tensor> moe_b_scale_;
  std::map<std::pair<int64_t, int64_t>, int64_t> layer_k_;
  std::map<std::pair<int64_t, int64_t>, int64_t> layer_shift_;
  std::optional<Diag> diag_;
};

}  // namespace strix::npu_api

namespace strix::npu_epi {
// npu_epilogue.cpp: whether strix::npu_chain_epilogue_fused has a kernel for
// the device's backend in this process, and the call itself.
bool fused_ok(const at::Device& device);
void fused_epilogue(const std::vector<npu_api::EpiSource>& srcs, const std::vector<at::Tensor>& outs,
                    const std::vector<int64_t>& tiles);
}  // namespace strix::npu_epi
