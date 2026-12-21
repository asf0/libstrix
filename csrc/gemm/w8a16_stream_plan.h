// SPDX-License-Identifier: GPL-3.0-only
// Host plan of strix::w8a16_stream_gemm (w8a16_stream_gemm.hip): the split-K
// count, which kernel runs a call (the v2 weight stream or the v1 kernel it
// replaces) and v2's launch. Plain C++ (no HIP), so
// tests/test_w8a16_stream_plan.py compiles it on the CPU. Only shapes, the
// WGP count and the bench config enter it, so a captured graph replays the
// same launch.
//
// The split-K count is part of the arithmetic (each split sums its stages
// from zero; the partials add in split order), so both kernels take it from
// the same rule on the same 128-column blocks: v2 gives v1's bits at every
// knob setting.
//
// Knobs (compile time; bench/model/hot_hip_build.py -D):
//   STRIX_W8ST_V2         1: v2 is the default kernel, 0: v1 unless cfg bit 5
//   STRIX_W8ST_V2_MAX_FM  v2 by default up to this many 16-row m-fragments
//                         (1-4: rows 1-16 / 32 / 48 / 64), v1 above
//   STRIX_W8ST_KU         128-k stages per load unit (1, 2, 4): 16 rows x
//                         128 * KU contiguous bytes per unit and wave, and the
//                         activations of the unit staged in LDS at once (one
//                         barrier per unit); halved per m-fragment count until
//                         the double buffer fits STRIX_W8ST_ALDS_KB
//   STRIX_W8ST_DEPTH      load units in a wave's register ring (2, 3) at KU > 1:
//                         the next DEPTH - 1 units in flight across a unit's
//                         WMMAs; STRIX_W8ST_DEPTH1 the same for 1-stage units
//   STRIX_W8ST_ALDS_KB    LDS budget of the activation double buffer
//   STRIX_W8ST_WV         v2 waves per workgroup (4, 8)
//   STRIX_W8ST_NT         1: weight loads non-temporal (streamed once)
//   STRIX_W8ST_LEGACY     0: leave v1 out (v2 takes every call)
#pragma once

#include <algorithm>
#include <cstdint>

#ifndef STRIX_W8ST_V2
  #define STRIX_W8ST_V2 1
#endif
#ifndef STRIX_W8ST_V2_MAX_FM
  #define STRIX_W8ST_V2_MAX_FM 4
#endif
// 2 x 128 k: 256 contiguous bytes of each of a wave's 16 weight rows per
// unit (v1 reads 128 per stage, one stage ahead), 64 VGPRs for two units.
#ifndef STRIX_W8ST_KU
  #define STRIX_W8ST_KU 2
#endif
#ifndef STRIX_W8ST_DEPTH
  #define STRIX_W8ST_DEPTH 2
#endif
// 1-stage units (3-4 m-fragments at the default budget): two in flight, the
// same 4 KiB per wave as two 2-stage units in a ring of 2.
#ifndef STRIX_W8ST_DEPTH1
  #define STRIX_W8ST_DEPTH1 3
#endif
// 32 KiB: 2-stage units at 1-2 m-fragments (16 / 32 KiB double buffered),
// 1-stage units at 3-4 (24 / 32 KiB); a workgroup of 8 waves leaves room for
// a second in a WGP's 128 KiB.
#ifndef STRIX_W8ST_ALDS_KB
  #define STRIX_W8ST_ALDS_KB 32
#endif
#ifndef STRIX_W8ST_WV
  #define STRIX_W8ST_WV 8
#endif
#ifndef STRIX_W8ST_NT
  #define STRIX_W8ST_NT 1
#endif
#ifndef STRIX_W8ST_LEGACY
  #define STRIX_W8ST_LEGACY 1
#endif
static_assert(STRIX_W8ST_V2_MAX_FM >= 0 && STRIX_W8ST_V2_MAX_FM <= 4,
              "STRIX_W8ST_V2_MAX_FM: 0..4");
static_assert(STRIX_W8ST_KU == 1 || STRIX_W8ST_KU == 2 || STRIX_W8ST_KU == 4,
              "STRIX_W8ST_KU: 1, 2 or 4");
static_assert(STRIX_W8ST_DEPTH == 2 || STRIX_W8ST_DEPTH == 3, "STRIX_W8ST_DEPTH: 2 or 3");
static_assert(STRIX_W8ST_DEPTH1 == 2 || STRIX_W8ST_DEPTH1 == 3 || STRIX_W8ST_DEPTH1 == 4,
              "STRIX_W8ST_DEPTH1: 2..4");
static_assert(STRIX_W8ST_ALDS_KB >= 8 && STRIX_W8ST_ALDS_KB <= 60,
              "STRIX_W8ST_ALDS_KB: 8..60 (one stage of one m-fragment, double "
              "buffered, needs 8)");
static_assert(STRIX_W8ST_WV == 4 || STRIX_W8ST_WV == 8, "STRIX_W8ST_WV: 4 or 8");
static_assert(STRIX_W8ST_V2 || STRIX_W8ST_LEGACY, "no kernel left to run");

namespace strix {

constexpr int kW8stStageK = 128;
constexpr int kW8stMaxRows = 64;
constexpr int kW8stMaxSplit = 4;
constexpr int kW8stSplitCols = 128;  // columns per block in the split-K rule

// Bench config (the op's cfg; -1 = default):
constexpr int kW8stCfgSplitShift = 1;  // bits 1-3: split-K count, 0 = pick
constexpr int kW8stCfgV1 = 16;         // bit 4: the v1 kernel
constexpr int kW8stCfgV2 = 32;         // bit 5: the v2 kernel

// v2's stages per load unit at `fm` m-fragments: STRIX_W8ST_KU, halved
// while the activation double buffer of a unit (2 x stages x fm x 4 KiB)
// exceeds STRIX_W8ST_ALDS_KB; and its register ring depth.
constexpr int w8st_ku(int fm) {
  int ku = STRIX_W8ST_KU;
  while (ku > 1 && 2 * ku * fm * 8 * 512 > STRIX_W8ST_ALDS_KB * 1024) ku /= 2;
  return ku;
}
constexpr int w8st_depth(int fm) {
  return w8st_ku(fm) == 1 ? STRIX_W8ST_DEPTH1 : STRIX_W8ST_DEPTH;
}

// Split-K count for `blocks` 128-column blocks of `nst` stages on `wgps`
// WGPs (w4a16_stream_gemm's rule): the smallest S (<= 4, >= 4 stages per
// split) whose blocks * S fill the WGPs to 90 %, else the best such fill,
// ties to more splits.
inline int w8st_pick_split(int64_t blocks, int nst, int wgps) {
  // When every WGP already owns a full 128-column block and K is short
  // (<= 1536, e.g. NemoChonk GDN o_proj 3072x1536: 24 blocks, 12 stages),
  // split-K atomic reduction doubles latency (52 vs 28 us on gfx1151).
  if (blocks >= wgps && nst <= 12) return 1;
  int best = 1;
  int64_t best_num = 0, best_den = 1;
  for (int sp = 1; sp <= kW8stMaxSplit; ++sp) {
    if (sp > 1 && nst < 4 * sp) break;
    const int64_t work = blocks * sp;
    const int64_t den = (work + wgps - 1) / wgps * wgps;
    if (10 * work >= 9 * den) return sp;
    if (work * best_den >= best_num * den) best = sp, best_num = work, best_den = den;
  }
  return best;
}

struct W8stPlan {
  bool v2;     // false: the v1 kernel
  int fm;      // 16-row m-fragments
  int nst;     // 128-k stages of K
  int split;   // split-K count (grid.y)
  int wv;      // waves per workgroup of the chosen kernel
  int blocks;  // workgroups along N (grid.x)
  int ku;      // v2: stages per load unit
  int depth;   // v2: load units in the register ring
};

// cfg -1 (or 0): default. Bits 1-3 force the split-K count (at most 4 and
// nst). Bit 4 asks for v1, bit 5 for v2 (bit 5 wins); without either, v2
// takes calls of up to STRIX_W8ST_V2_MAX_FM m-fragments when STRIX_W8ST_V2.
// A build without v1 runs v2 always.
inline W8stPlan w8st_plan(int64_t M, int64_t N, int64_t K, int wgps, int64_t cfg,
                          bool legacy_built = STRIX_W8ST_LEGACY != 0) {
  W8stPlan p{};
  p.fm = static_cast<int>((M + 15) / 16);
  p.nst = static_cast<int>((K + kW8stStageK - 1) / kW8stStageK);
  const int64_t blocks128 = (N + kW8stSplitCols - 1) / kW8stSplitCols;
  const int c = cfg >= 0 ? static_cast<int>(cfg) : 0;
  const int forced = (c >> kW8stCfgSplitShift) & 7;
  p.split = forced ? std::min({forced, kW8stMaxSplit, p.nst})
                   : w8st_pick_split(blocks128, p.nst, std::max(1, wgps));
  bool v2 = STRIX_W8ST_V2 && p.fm <= STRIX_W8ST_V2_MAX_FM;
  if (c & kW8stCfgV1) v2 = false;
  if (c & kW8stCfgV2) v2 = true;
  if (!legacy_built) v2 = true;
  p.v2 = v2;
  p.wv = v2 ? STRIX_W8ST_WV : 8;
  p.blocks = static_cast<int>((N + p.wv * 16 - 1) / (p.wv * 16));
  p.ku = w8st_ku(p.fm);
  p.depth = w8st_depth(p.fm);
  return p;
}

}  // namespace strix
