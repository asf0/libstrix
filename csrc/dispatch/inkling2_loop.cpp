// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 Mini loop message controllers in HIP:
// `Inkling2LoopDecoderLayer.blend` in HIP. python/strix_vllm/inkling2_loop.py
// calls `inkling2_loop_blend` for the batches `inkling2_loop_choose` gives a
// fused HIP kernel, and falls back to HIP unfused (`inkling_pair_rms_norm` +
// two hipBLAS bmm + `inkling_blend_rms_norm`) for the rest (`unfused`).
//   inkling_loop_split  STRIX_INKLING2_LOOP_SPLIT_MIN_TOKENS.._MAX_TOKENS
//                       (default 1..4, cap 16; csrc/loop/inkling_loop_split.hip,
//                       2-launch split-K without LDS or persistent spin)
//   inkling_loop_blend  STRIX_INKLING2_LOOP_HIP_MIN_TOKENS.._MAX_TOKENS
//                       (default 5..64, cap 64; csrc/loop/inkling_loop_blend.hip,
//                       WMMA 16x16x16 with 20 KiB LDS)
//   inkling_loop_big    STRIX_INKLING2_LOOP_BIG_MIN_TOKENS.._MAX_TOKENS
//                       (default 193..inf; csrc/loop/inkling_loop_big.hip,
//                       BM=64 for T > 32, down / up on WMMA, x kept in registers)
//
// `STRIX_DISABLE=inkling2_loop_hip` disables all three fused kernels; each
// kernel also has its own `STRIX_DISABLE=inkling2_loop_{split,blend,big}`
// switch.
//
// Ops (torch.ops.strix):
//   inkling2_loop_blend(...) -> Tensor (S, T, D) bf16
//   inkling2_loop_choose(tokens) -> str ("inkling_loop_split",
//                                        "inkling_loop_blend",
//                                        "inkling_loop_big", or "unfused")
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

#include "dispatch/common.h"

namespace strix::inkling2_loop {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using MT = at::Tensor&;

constexpr int64_t kSplitCap = 16;   // csrc/loop/inkling_loop_split.hip max T
constexpr int64_t kBlendCap = 64;   // csrc/loop/inkling_loop_blend.hip kMaxRows
constexpr int64_t kDefaultSplitMin = 1, kDefaultSplitMax = 4;
constexpr int64_t kDefaultHipMin = 5, kDefaultHipMax = 64;
constexpr int64_t kDefaultBigMin = 193;
constexpr int64_t kDefaultBigMax = std::numeric_limits<int64_t>::max();

const OpHandle<void(MT, MT, CT, CT, CT, CT, CT, double, double)> kSplit{
    "strix::inkling_loop_split"};
const OpHandle<void(MT, MT, CT, CT, CT, CT, CT, double, double, int64_t)> kBlend{
    "strix::inkling_loop_blend"};
const OpHandle<void(MT, CT, CT, CT, CT, CT, double, double)> kBig{"strix::inkling_loop_big"};

bool split_ok(int64_t tokens) {
  if (tokens < 1 || env::disabled("inkling2_loop_hip") || env::disabled("inkling2_loop_split"))
    return false;
  const int64_t min_tokens = env::get_int("STRIX_INKLING2_LOOP_SPLIT_MIN_TOKENS",
                                          kDefaultSplitMin, env::Parse::kEmptyIsDefault);
  const int64_t max_tokens = env::get_int("STRIX_INKLING2_LOOP_SPLIT_MAX_TOKENS",
                                          kDefaultSplitMax, env::Parse::kEmptyIsDefault);
  return tokens >= std::max<int64_t>(min_tokens, 1) && tokens <= std::min(max_tokens, kSplitCap);
}

bool hip_ok(int64_t tokens) {
  if (tokens < 1 || env::disabled("inkling2_loop_hip") || env::disabled("inkling2_loop_blend"))
    return false;
  const int64_t min_tokens = env::get_int("STRIX_INKLING2_LOOP_HIP_MIN_TOKENS", kDefaultHipMin,
                                          env::Parse::kEmptyIsDefault);
  const int64_t max_tokens = env::get_int("STRIX_INKLING2_LOOP_HIP_MAX_TOKENS", kDefaultHipMax,
                                          env::Parse::kEmptyIsDefault);
  return tokens >= std::max<int64_t>(min_tokens, 1) && tokens <= std::min(max_tokens, kBlendCap);
}

bool big_ok(int64_t tokens) {
  if (tokens < 1 || env::disabled("inkling2_loop_hip") || env::disabled("inkling2_loop_big"))
    return false;
  const int64_t min_tokens = env::get_int("STRIX_INKLING2_LOOP_BIG_MIN_TOKENS",
                                          kDefaultBigMin, env::Parse::kEmptyIsDefault);
  const int64_t max_tokens = env::get_int("STRIX_INKLING2_LOOP_BIG_MAX_TOKENS",
                                          kDefaultBigMax, env::Parse::kEmptyIsDefault);
  return tokens >= std::max<int64_t>(min_tokens, 1) && tokens <= max_tokens;
}

std::string inkling2_loop_choose(int64_t tokens) {
  if (split_ok(tokens)) return "inkling_loop_split";
  if (hip_ok(tokens)) return "inkling_loop_blend";
  return big_ok(tokens) ? "inkling_loop_big" : "unfused";
}

Tensor inkling2_loop_blend(CT dest, CT message, CT down, CT up, CT norm_w, MT ws, double norm_eps,
                           double pair_eps) {
  TORCH_CHECK(message.dim() == 3, "inkling2_loop_blend: message (S, T, D)");
  const int64_t tokens = message.size(1);
  const bool split = split_ok(tokens);
  const bool small = !split && hip_ok(tokens);
  const bool big = !split && !small && big_ok(tokens);
  TORCH_CHECK(split || small || big,
              "inkling2_loop_blend: no HIP path for this batch (inkling2_loop_choose returns "
              "unfused)");
  Tensor out = at::empty(message.sizes(), message.options().dtype(at::kBFloat16));
  if (split)
    kSplit(out, ws, dest, message, down, up, norm_w, pair_eps, norm_eps);
  else if (small)
    kBlend(out, ws, dest, message, down, up, norm_w, pair_eps, norm_eps, 0);
  else
    kBig(out, dest, message, down, up, norm_w, pair_eps, norm_eps);
  return out;
}

// Meta: (S, T, D) bf16, T kept symbolic.
Tensor inkling2_loop_blend_meta(CT, CT message, CT, CT, CT, MT, double, double) {
  return meta::new_empty(message, {message.sym_size(0), message.sym_size(1), message.sym_size(2)},
                         at::kBFloat16);
}

}  // namespace
}  // namespace strix::inkling2_loop

TORCH_LIBRARY_FRAGMENT(strix, m) {
  // The `streams` controllers of one blend call: fp32 dest (S, T, D) (rows
  // contiguous, stream stride free: 0 broadcasts) and message (S, T, D)
  // contiguous, bf16 down (S, 64, 2D) and up (S, 2D, 64), bf16 norm weight
  // (S, D) (stream stride free), ws int32 [512] zeroed (left zeroed).
  // Returns the RMS-normalized blend, bf16 (S, T, D).
  m.def(
      "inkling2_loop_blend(Tensor dest, Tensor message, Tensor down, Tensor up, Tensor norm_w, "
      "Tensor(a!) ws, float norm_eps, float pair_eps=1e-06) -> Tensor");
  // Which path inkling2_loop_blend takes for a batch of `tokens` (the HIP
  // kernel name, or "unfused" for none). Nothing runs.
  m.def("inkling2_loop_choose(int tokens) -> str");
}

TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  m.impl("inkling2_loop_blend", &strix::inkling2_loop::inkling2_loop_blend);
  m.impl("inkling2_loop_choose", &strix::inkling2_loop::inkling2_loop_choose);
}

TORCH_LIBRARY_IMPL(strix, Meta, m) {
  m.impl("inkling2_loop_blend", &strix::inkling2_loop::inkling2_loop_blend_meta);
}
