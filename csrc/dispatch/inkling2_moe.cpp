// SPDX-License-Identifier: GPL-3.0-only
// Inkling 2 Mini MoE layer in HIP (P4 track T1): routing, experts and combine
// for every batch size, NVFP4 (pre-tiled, python/strix_vllm/inkling2_moe.py
// `pretile_nvfp4`) or MXFP8 experts. python/strix_vllm/inkling2_moe.py calls
// it for the batches inkling2_moe_choose gives a HIP path; the Triton path
// stays the fallback (`STRIX_DISABLE=inkling2_moe_hip`).
//
// Paths (the kernels in csrc/moe/inkling_moe_*.hip):
//   inkling_moe_gemv    T <= 64 (and up to STRIX_INKLING2_GEMV_MAX_TOKENS on
//                       16-row tiles): route, w13 GEMV + SwiGLU, w2 GEMV with
//                       the combine in its epilogue, as separate launches;
//   inkling_moe_decode  opt-in (STRIX_ENABLE=inkling2_moe_decode), T <= 64:
//                       the same in one launch, persistent blocks taking
//                       router, w13 and w2 items by ticket. Slower than the
//                       separate launches on gfx1151 (bench/kernels/
//                       inkling_moe_hip.py, us per NVFP4 layer, decode kernel /
//                       pieces: 1 token 189.3 / 159.3, 8: 1080.5 / 1072.9,
//                       64: 2892.3 / 2673.9; Inkling 2 Mini hot-A/B at 2k,
//                       pieces vs decode kernel, tok/s: no draft +2.53 % at
//                       1 sequence, +1.32 % at 4; DSpark draft +0.76 % at 1);
//   inkling_moe_gemm    larger tiles: route (writes x as fp16 once), w13
//                       GEMM + SwiGLU writing fp16 rows, w2 GEMM with the
//                       combine fused in its epilogue (STRIX_DISABLE=
//                       inkling2_moe_combine falls back to down + combine);
//                       cfg 1/2/3 = 32/128/256-row blocks
//                       (STRIX_INKLING2_GEMM_CFG forces one);
//   nvfp4_moe_wmma /    STRIX_DISABLE=inkling2_moe_gemm_v2: the CIRU-derived
//   mxfp8_moe_wmma      kernels on 64-row and larger tiles (32-row tiles
//                       then go back to Triton);
//   triton              no HIP path: MXFP8 scales outside 105..134 on a WMMA
//                       tile, or the whole path disabled.
// The HIP routing returns the port's experts and weights (bitwise) with each
// expert's rows in token order; outputs do not depend on the row order.
//
// Ops (torch.ops.strix):
//   inkling2_moe(...) -> Tensor [T, hidden] bf16
//   inkling2_moe_choose(tokens, tile, mxfp8, scales_ok) -> (str kernel, int cfg)
// The kernels are called through the dispatcher (OpHandle).
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <tuple>

#include "dispatch/common.h"

namespace strix::inkling2_moe {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;
using MT = at::Tensor&;

constexpr int64_t kDecodeMaxTokens = 64;  // csrc/moe/inkling_moe_common.h kSmallMaxTokens
constexpr int64_t kGemvMaxTile = 16;

const OpHandle<void(MT, MT, MT, MT, MT, MT, MT, CT, CT, CT, CT, COT, COT, COT, int64_t, double,
                    int64_t, int64_t)>
    kRoute{"strix::inkling_moe_route"};
const OpHandle<void(MT, CT, CT, int64_t)> kCombine{"strix::inkling_moe_combine"};
const OpHandle<void(MT, CT, CT, CT, COT, COT, CT, int64_t, int64_t, COT, double, double, COT, COT,
                    COT, COT, int64_t)>
    kGemv{"strix::inkling_moe_gemv"};
const OpHandle<void(MT, CT, CT, CT, COT, COT, CT, int64_t, int64_t, COT, double, double, COT,
                    int64_t, COT, COT, COT)>
    kGemm{"strix::inkling_moe_gemm"};
const OpHandle<void(MT, MT, MT, CT, CT, CT, CT, COT, CT, CT, COT, COT, CT, CT, COT, COT, int64_t,
                    double, double, double, int64_t, int64_t, int64_t)>
    kDecode{"strix::inkling_moe_decode"};
const OpHandle<void(MT, CT, CT, CT, CT, CT, CT, int64_t, int64_t, COT, double, double, COT)>
    kNvfp4Wmma{"strix::nvfp4_moe_wmma"};
const OpHandle<void(MT, CT, CT, CT, CT, int64_t, int64_t, COT, double, double, COT)> kMxfp8Wmma{
    "strix::mxfp8_moe_wmma"};

enum class Path { kTriton, kDecode, kGemv, kGemm, kCiru };

struct Choice {
  Path path;
  int64_t cfg;  // inkling_moe_gemm's block config (kGemm only)
};

// inkling_moe_gemm's auto config for a tile size (csrc/moe/inkling_moe_gemm.hip),
// the fastest by bench/kernels/inkling_moe_hip.py --gemm on gfx1151 (w13 + w2
// us, cfg 1 / 2 / 3): NVFP4 tile 32 (200 tokens) 2564 / 2687 / 3934, tile 64
// (400) 2983 / 3277 / 4412, tile 128 (2048) 11896 / 8772 / 9372, tile 256
// (8192) 46054 / 32212 / 33221; MXFP8 tile 32 4954 / 4638 / 4934, tile 64
// 5020 / 4784 / 5047, tile 128 11343 / 8633 / 9548, tile 256 43580 / 31372 /
// 32752. With the per-count bodies and the faster e2m1 decode, L passes M on
// NVFP4 256-row tiles (profiles/p5g/gemm_host.py, Inkling 2 Mini's routing
// of an 8k prefill, w13 + w2 us: M 20097 + 10220, L 19424 + 9792).
int64_t gemm_cfg(int64_t tile, bool mxfp8) {
  const int64_t forced = env::get_int("STRIX_INKLING2_GEMM_CFG", 0, env::Parse::kEmptyIsDefault);
  if (forced >= 1 && forced <= 3) return forced;
  if (mxfp8) return 2;
  return tile <= 64 ? 1 : tile < 256 ? 2 : 3;
}

Choice choose(int64_t tokens, int64_t tile, bool mxfp8, bool scales_ok) {
  if (env::disabled("inkling2_moe_hip") || tokens < 1) return {Path::kTriton, 0};
  if (tile <= kGemvMaxTile) {
    if (tokens <= kDecodeMaxTokens && env::enabled("inkling2_moe_decode") &&
        !env::disabled("inkling2_moe_decode"))
      return {Path::kDecode, 0};
    const int64_t gemv_max = env::get_int("STRIX_INKLING2_GEMV_MAX_TOKENS", kDecodeMaxTokens,
                                          env::Parse::kEmptyIsDefault);
    if (tokens <= std::max(gemv_max, kDecodeMaxTokens)) return {Path::kGemv, 0};
  }
  // The WMMA kernels apply e8m0 scales to fp16 weights: exact for 105..134.
  if (mxfp8 && !scales_ok) {
    return tile <= kGemvMaxTile ? Choice{Path::kGemv, 0} : Choice{Path::kTriton, 0};
  }
  if (env::disabled("inkling2_moe_gemm_v2")) {
    if (tile >= 64) return {Path::kCiru, 0};
    return tile <= kGemvMaxTile ? Choice{Path::kGemv, 0} : Choice{Path::kTriton, 0};
  }
  return {Path::kGemm, gemm_cfg(tile, mxfp8)};
}

const char* name_of(Path p, bool mxfp8) {
  switch (p) {
    case Path::kTriton: return "triton";
    case Path::kDecode: return "inkling_moe_decode";
    case Path::kGemv: return "inkling_moe_gemv";
    case Path::kGemm: return "inkling_moe_gemm";
    case Path::kCiru: return mxfp8 ? "mxfp8_moe_wmma" : "nvfp4_moe_wmma";
  }
  return "";
}

std::tuple<std::string, int64_t> inkling2_moe_choose(int64_t tokens, int64_t tile, bool mxfp8,
                                                     bool scales_ok) {
  const Choice c = choose(tokens, tile, mxfp8, scales_ok);
  return {name_of(c.path, mxfp8), c.cfg};
}

Tensor inkling2_moe(CT x, CT gate_w, CT bias, CT expert_bounds, MT counts, MT ws, COT padding,
                    CT w13, CT w13_s, COT w13_amax, COT w13_den, CT w2, CT w2_s, COT w2_amax,
                    COT w2_den, int64_t topk, double route_scale, double gate_cap, double up_cap,
                    int64_t tile, int64_t max_ctas, bool scales_ok) {
  const bool mxfp8 = w13.scalar_type() != at::kByte;
  const int64_t t = x.size(0);
  const Choice c = choose(t, tile, mxfp8, scales_ok);
  TORCH_CHECK(c.path != Path::kTriton,
              "inkling2_moe: no HIP path for this batch (inkling2_moe_choose returns triton)");
  const int64_t n13 = w13.size(1), n2 = w2.size(1);
  Tensor out = at::empty({t, n2}, x.options());
  if (c.path == Path::kDecode) {
    kDecode(out, ws, counts, x, gate_w, bias, expert_bounds, padding, w13, w13_s, w13_amax,
            w13_den, w2, w2_s, w2_amax, w2_den, topk, route_scale, gate_cap, up_cap, tile,
            max_ctas, 0);
    return out;
  }
  const int64_t rows_n = tile * max_ctas;
  auto i32 = x.options().dtype(at::kInt);
  Tensor src2dst = at::empty({t * topk}, i32);
  Tensor rows = at::empty({t * topk}, i32);
  Tensor tiles = at::empty({2 * max_ctas + 3}, i32);
  Tensor row_token = at::empty({rows_n}, i32);
  Tensor gammas = at::empty({rows_n}, x.options().dtype(at::kFloat));
  // fp16 rows for the WMMA GEMM, written by the T > 64 routing.
  const bool f16 = c.path == Path::kGemm;
  std::optional<Tensor> x16;
  if (f16 && t > kDecodeMaxTokens) x16 = at::empty_like(x, x.options().dtype(at::kHalf));
  kRoute(src2dst, gammas, rows, tiles, row_token, ws, counts, x, gate_w, bias, expert_bounds,
         padding, x16, std::nullopt, topk, route_scale, tile, max_ctas);
  const std::optional<Tensor> gam = gammas, rt = row_token, ws_opt = ws;
  Tensor act2 = at::empty({rows_n, n13 / 2}, x.options().dtype(f16 ? at::kHalf : at::kBFloat16));
  if (c.path == Path::kGemm && !env::disabled("inkling2_moe_combine") && n2 / 128 <= 64) {
    Tensor comb_acc = at::zeros({t, n2}, x.options().dtype(at::kFloat));
    kGemm(act2, x16 ? *x16 : x, w13, w13_s, w13_amax, w13_den, tiles, max_ctas, tile, gam,
          gate_cap, up_cap, rt, c.cfg, std::nullopt, std::nullopt, std::nullopt);
    kGemm(out, act2, w2, w2_s, w2_amax, w2_den, tiles, max_ctas, tile, std::nullopt, 0.0, 0.0,
          std::nullopt, c.cfg, comb_acc, rt, ws_opt);
    return out;
  }
  Tensor down = at::empty({rows_n, n2}, x.options());
  switch (c.path) {
    case Path::kGemv:
      kGemv(act2, x, w13, w13_s, w13_amax, w13_den, tiles, max_ctas, tile, gam, gate_cap, up_cap,
            rt, std::nullopt, std::nullopt, std::nullopt, topk);
      kGemv(down, act2, w2, w2_s, w2_amax, w2_den, tiles, max_ctas, tile, std::nullopt, 0.0, 0.0,
            std::nullopt, src2dst, out, ws, topk);
      return out;
    case Path::kGemm:
      kGemm(act2, x16 ? *x16 : x, w13, w13_s, w13_amax, w13_den, tiles, max_ctas, tile, gam,
            gate_cap, up_cap, rt, c.cfg, std::nullopt, std::nullopt, std::nullopt);
      kGemm(down, act2, w2, w2_s, w2_amax, w2_den, tiles, max_ctas, tile, std::nullopt, 0.0, 0.0,
            std::nullopt, c.cfg, std::nullopt, std::nullopt, std::nullopt);
      break;
    case Path::kCiru:
      if (mxfp8) {
        kMxfp8Wmma(act2, x, w13, w13_s, tiles, max_ctas, tile, gam, gate_cap, up_cap, rt);
        kMxfp8Wmma(down, act2, w2, w2_s, tiles, max_ctas, tile, std::nullopt, 0.0, 0.0,
                   std::nullopt);
      } else {
        TORCH_CHECK(w13_amax && w13_den && w2_amax && w2_den, "NVFP4: amax and denominators");
        kNvfp4Wmma(act2, x, w13, w13_s, *w13_amax, *w13_den, tiles, max_ctas, tile, gam,
                   gate_cap, up_cap, rt);
        kNvfp4Wmma(down, act2, w2, w2_s, *w2_amax, *w2_den, tiles, max_ctas, tile, std::nullopt,
                   0.0, 0.0, std::nullopt);
      }
      break;
    default:
      TORCH_CHECK(false, "inkling2_moe: unreachable path");
  }
  kCombine(out, down, src2dst, topk);
  return out;
}

// Meta: [T, hidden] bf16, T kept symbolic.
Tensor inkling2_moe_meta(CT x, CT, CT, CT, MT, MT, COT, CT, CT, COT, COT, CT w2, CT, COT, COT,
                         int64_t, double, double, double, int64_t, int64_t, bool) {
  return meta::new_empty(x, {x.sym_size(0), w2.sym_size(1)});
}

}  // namespace
}  // namespace strix::inkling2_moe

TORCH_LIBRARY_FRAGMENT(strix, m) {
  // One Inkling 2 Mini MoE layer: x [T, H] bf16, router gate_w [E, H] bf16 +
  // bias fp32 [E], local experts [expert_bounds[0], expert_bounds[1]),
  // counts int32 [local] and ws int32 [1024] zeroed (left zeroed), w13 / w2
  // NVFP4 pre-tiled (uint8 + e4m3 scales + amax + denominator) or MXFP8
  // (e4m3 + e8m0). tile / max_ctas: the port's expert plan. Returns [T, H].
  m.def(
      "inkling2_moe(Tensor x, Tensor gate_w, Tensor bias, Tensor expert_bounds, "
      "Tensor(a!) counts, Tensor(b!) ws, Tensor? padding, Tensor w13, Tensor w13_s, "
      "Tensor? w13_amax, Tensor? w13_den, Tensor w2, Tensor w2_s, Tensor? w2_amax, "
      "Tensor? w2_den, int topk, float route_scale, float gate_cap, float up_cap, "
      "int tile, int max_ctas, bool scales_ok=True) -> Tensor");
  // Which path inkling2_moe takes (a kernel name, or "triton" for none) and
  // inkling_moe_gemm's block config. Nothing runs.
  m.def("inkling2_moe_choose(int tokens, int tile, bool mxfp8, bool scales_ok=True) -> (str, int)");
}

TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  m.impl("inkling2_moe", &strix::inkling2_moe::inkling2_moe);
  m.impl("inkling2_moe_choose", &strix::inkling2_moe::inkling2_moe_choose);
}

TORCH_LIBRARY_IMPL(strix, Meta, m) {
  m.impl("inkling2_moe", &strix::inkling2_moe::inkling2_moe_meta);
}
