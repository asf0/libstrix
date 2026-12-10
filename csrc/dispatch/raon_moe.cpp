// SPDX-License-Identifier: GPL-3.0-only
// Raon-1-mini MoE at decode / verify sizes as one op (strix_vllm.raon1_mini
// moe_forward, raon1_moe_sweep, on by default): the HIP route, the routed
// experts on the persistent sweep kernels (w13 with the SiTU-GLU, then w2)
// and the combine with the shared expert's output and the steering. Each
// kernel is called through the dispatcher, so a hot-A/B Override of any of
// them (or of the grid policy raon_moe_sweep_cfg) reaches this op.
#include <torch/library.h>

#include <algorithm>
#include <vector>

#include "common.h"

namespace strix::raon_moe {
namespace {

using at::Tensor;
using CT = const Tensor&;
using COT = const std::optional<Tensor>&;
using IntList = std::vector<int64_t>;

// Layout of the persistent counters (int32, zeroed once; every kernel leaves
// its part zeroed): route [0, 64), w13 sweep [64, 64 + 8768), w2 sweep after.
// A split sweep takes 1 + entries * N / rows: <= 1 + 512 * 17 for w13.
constexpr int64_t kRouteCounters = 64;
constexpr int64_t kSweepCounters = 8768;
constexpr int64_t kCounters = kRouteCounters + 2 * kSweepCounters;

const OpHandle<void(Tensor&, Tensor&, Tensor&, Tensor&, CT, CT, CT, COT, int64_t, double)>
    kRoute{"strix::raon_route_bf16"};
const OpHandle<int64_t(int64_t, int64_t, int64_t)> kRoutePartials{"strix::raon_route_partials"};
const OpHandle<void(Tensor&, Tensor&, Tensor&, CT, CT, CT, CT, int64_t, double, double,
                    int64_t, int64_t, int64_t)>
    kSweep{"strix::raon_moe_sweep"};
const OpHandle<int64_t(int64_t, int64_t, int64_t, int64_t, int64_t, bool)> kSweepPartials{
    "strix::raon_moe_sweep_partials"};
// Partial floats of raon_route_bf16 for T tokens of H, E experts: [row blocks
// of 16][K groups of 1,024][16][E] (csrc/moe/raon_route_combine.hip).
int64_t route_partials(int64_t tokens, int64_t hidden, int64_t experts) {
  return (tokens + 15) / 16 * ((hidden + 1023) / 1024) * 16 * experts;
}

// Partial floats of raon_moe_sweep (0 when kchunk is the whole K):
// [slots][N / rows][K / 64 / kchunk][rows] whatever tb, rows 128 for w13, 64
// for w2 (csrc/moe/raon_moe_sweep.hip, its default RAON_SWEEP_ROWS13 /
// _ROWS2).
int64_t sweep_partials(int64_t slots, int64_t n, int64_t k, int64_t kchunk, int64_t tb,
                       bool situ) {
  (void)tb;
  const int64_t kt = k / 64, rows = situ ? 128 : 64;
  if (kchunk <= 0 || kchunk >= kt) return 0;
  return slots * (n / rows) * (kt / kchunk) * rows;
}

const OpHandle<IntList(int64_t, int64_t, int64_t, bool)> kCfg{"strix::raon_moe_sweep_cfg"};
const OpHandle<void(Tensor&, CT, CT, CT, COT, COT, int64_t, bool, double)> kCombine{
    "strix::raon_combine_bf16"};

// Grid of a sweep call: {blocks, kchunk}, and the pass width each matrix
// takes (sweep_tb). Measured under CUDA graphs on the full 128 experts
// (p4_bench raon_expert_gemv / raon_verify_grouped, P4 T2):
// - w13 up to 8 slots (one or two tokens): K chunks of 4 tiles, 1,020 units at
//   one token (6 experts x 17 row tiles x 10 chunks), 12-13 per block of 80;
//   164 us at one token (Triton GEMV 183, floor 142). Chunks of 2 / 10 / the
//   whole K are within noise, 20 is slower.
// - w13 past 8 slots: the whole K (40 tiles, no partials) at a pass width of
//   at most 2: 648 us at 8 tokens of two requests' verify against 670 with
//   chunks of 4 at width 8 and 1,040-1,440 with chunks of 10-20 at width 8
//   (their staging fills the LDS: one workgroup per CU).
// - w2: whole rows (17 tiles, 64 rows per unit), width at most 4: width 8
//   costs 12-20 % (the staged activations, 17 KB per buffer).
// Two workgroups per CU. tb 16 (grouped verify, w13 only) takes chunks of 4.
// Hot-A/B overrides this op at CompositeExplicitAutograd
// (bench/model/hot_candidates/raon_moe_sweep.py).
constexpr int64_t kSweepWholeKSlots = 8;

int64_t sweep_tb(int64_t slots, int64_t tb, bool situ) {
  if (!situ) return std::min<int64_t>(tb, 4);
  return slots > kSweepWholeKSlots && tb <= 8 ? std::min<int64_t>(tb, 2) : tb;
}

// STRIX_RAON_SWEEP_K13=<40|20|10|8|4|2> fixes the w13 K chunk instead (read
// at each call, i.e. at graph capture), capped at what the pass width fits
// in LDS (40 at tb <= 2, 20 at tb <= 8, 10 at 16): in the live engine chunks
// of 2 measured faster than this policy (hot-A/B, P4 T2), not yet the
// default because it changes the sums' order (quality checks pending).
IntList sweep_cfg(int64_t slots, int64_t tb, int64_t cu_count, bool situ) {
  const int64_t blocks = 2 * std::max<int64_t>(cu_count, 1);
  if (!situ) return {blocks, 17};
  int64_t k = slots > kSweepWholeKSlots && tb <= 2 ? 40 : 4;
  const int64_t want = env::get_int("STRIX_RAON_SWEEP_K13", 0, env::Parse::kFallback);
  if (want == 40 || want == 20 || want == 10 || want == 8 || want == 4 || want == 2)
    k = std::min<int64_t>(want, tb <= 2 ? 40 : tb <= 8 ? 20 : 10);
  return {blocks, k};
}

Tensor decode(CT x, CT gate_weight, CT bias, COT padding, CT w13, CT w13_scale, CT w2,
              CT w2_scale, COT shared, COT steer, Tensor& counters, int64_t top_k,
              double route_scale, double gate_cap, double up_cap, double alpha, int64_t tb,
              int64_t cu_count) {
  TORCH_CHECK(counters.scalar_type() == at::kInt && counters.is_contiguous() &&
                  counters.numel() >= kCounters,
              "raon_moe_decode: counters int32 [>= ", kCounters, "], zeroed");
  TORCH_CHECK(x.dim() == 2, "raon_moe_decode: x [T, H]");
  const int64_t T = x.size(0), H = x.size(1), E = gate_weight.size(0);
  const int64_t slots = T * top_k;
  auto i32 = x.options().dtype(at::kInt);
  auto f32 = x.options().dtype(at::kFloat);
  Tensor ids = at::empty({slots}, i32);
  Tensor weights = at::empty({slots}, f32);
  Tensor route_partials = at::empty({kRoutePartials(T, H, E)}, f32);
  Tensor c_route = counters.narrow(0, 0, kRouteCounters);
  Tensor c13 = counters.narrow(0, kRouteCounters, kSweepCounters);
  Tensor c2 = counters.narrow(0, kRouteCounters + kSweepCounters, kSweepCounters);
  kRoute(ids, weights, route_partials, c_route, x, gate_weight, bias, padding, top_k,
         route_scale);

  // w13 [E, N / 128, K / 64, 128, 64] -> act [slots, N / 2]
  const Tensor s13 = w13_scale.element_size() == 1 ? w13_scale.view(at::kByte) : w13_scale;
  const Tensor s2 = w2_scale.element_size() == 1 ? w2_scale.view(at::kByte) : w2_scale;
  const int64_t n13 = w13.size(1) * w13.size(3), k13 = w13.size(2) * w13.size(4);
  const int64_t tb13 = sweep_tb(slots, tb, true);
  const IntList g13 = kCfg(slots, tb13, cu_count, true);
  TORCH_CHECK(g13.size() == 2, "raon_moe_sweep_cfg: {blocks, kchunk}");
  Tensor act = at::empty({slots, n13 / 2}, x.options());
  Tensor p13 =
      at::empty({std::max<int64_t>(kSweepPartials(slots, n13, k13, g13[1], tb13, true), 1)}, f32);
  kSweep(act, p13, c13, x, w13, s13, ids, top_k, gate_cap, up_cap, tb13, g13[0], g13[1]);

  // w2 [E, H / 128, I / 64, 128, 64] -> down [slots, H]
  const int64_t tb2 = sweep_tb(slots, tb, false);
  const int64_t n2 = w2.size(1) * w2.size(3), k2 = w2.size(2) * w2.size(4);
  const IntList g2 = kCfg(slots, tb2, cu_count, false);
  TORCH_CHECK(g2.size() == 2, "raon_moe_sweep_cfg: {blocks, kchunk}");
  Tensor down = at::empty({slots, n2}, x.options());
  Tensor p2 =
      at::empty({std::max<int64_t>(kSweepPartials(slots, n2, k2, g2[1], tb2, false), 1)}, f32);
  kSweep(down, p2, c2, act, w2, s2, ids, 1, 0.0, 0.0, tb2, g2[0], g2[1]);

  Tensor out = at::empty({T, n2}, x.options());
  kCombine(out, down, ids, weights, shared, steer, top_k, true, alpha);
  return out;
}

// Meta: [T, H] bf16, T kept symbolic.
Tensor decode_meta(CT x, CT, CT, COT, CT, CT, CT, CT, COT, COT, Tensor&, int64_t, double, double,
                   double, double, int64_t, int64_t) {
  return meta::new_empty(x, {x.sym_size(0), x.sym_size(1)});
}

}  // namespace
}  // namespace strix::raon_moe

TORCH_LIBRARY_FRAGMENT(strix, m) {
  // The Raon-1-mini MoE of <= 64 tokens: x [T, H] bf16, the router [E, H]
  // bf16 and fp32 selection bias, optional padding flags [T], ktile MXFP8
  // experts (w13 [E, 2I / 128, H / 64, 128, 64] e4m3 + e8m0 [E, 2I, H / 32],
  // w2 [E, H / 128, I / 64, 128, 64] + [E, H, I / 32]), optional shared expert
  // output [T, H] and steering [H] (bf16 or fp32, used when alpha != 0),
  // persistent counters int32 [17600] zeroed once. tb: slots of one expert per
  // pass (1, 2, 4, 8, or 16 for w13 with w2 at 8: grouped verify). Returns
  // [T, H] bf16.
  m.def(
      "raon_moe_decode(Tensor x, Tensor gate_weight, Tensor bias, Tensor? padding, Tensor w13, "
      "Tensor w13_scale, Tensor w2, Tensor w2_scale, Tensor? shared, Tensor? steer, "
      "Tensor(a!) counters, int top_k, float route_scale, float gate_cap, float up_cap, "
      "float alpha, int tb, int cu_count) -> Tensor");
  // Grid of a raon_moe_sweep call in raon_moe_decode: [blocks, kchunk] for
  // `slots` routed slots, tb tokens per pass, cu_count CUs, w13 (situ) or w2.
  // Its own op so a hot-A/B candidate can override it (key
  // CompositeExplicitAutograd: no tensors).
  m.def("raon_moe_sweep_cfg(int slots, int tb, int cu_count, bool situ) -> int[]");
  // Workspace sizes (fp32 elements) of raon_route_bf16 and raon_moe_sweep.
  m.def("raon_route_partials(int tokens, int hidden, int experts) -> int");
  m.def(
      "raon_moe_sweep_partials(int slots, int n, int k, int kchunk, int tb, bool situ) -> int");
}

TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  m.impl("raon_moe_decode", &strix::raon_moe::decode);
  m.impl("raon_moe_sweep_cfg", &strix::raon_moe::sweep_cfg);
  m.impl("raon_route_partials", &strix::raon_moe::route_partials);
  m.impl("raon_moe_sweep_partials", &strix::raon_moe::sweep_partials);
}

TORCH_LIBRARY_IMPL(strix, Meta, m) {
  m.impl("raon_moe_decode", &strix::raon_moe::decode_meta);
}
