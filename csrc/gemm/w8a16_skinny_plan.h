// SPDX-License-Identifier: GPL-3.0-only
// Host plan of strix::w8a16_skinny_gemm (w8a16_skinny_gemm.hip): which kernel
// runs a call (the v2 schedule or the wvSplitK kernel) and the v2 launch.
// Plain C++ (no HIP), so tests/test_w8a16_skinny_plan.py compiles it on the
// CPU. Only shapes, CuCount and the bench config enter it, so a captured
// graph replays the same launch.
//
// Knobs (compile time; bench/model/hot_hip_build.py -D): STRIX_W8S_WV waves
// per workgroup, STRIX_W8S_DEPTH 16-byte weight loads per lane per group
// (STRIX_W8S_DEPTH_WIDE at 5-8 rows), STRIX_W8S_OCC workgroups per CuCount
// unit, STRIX_W8S_LDS_KB the LDS budget of activations staged whole,
// STRIX_W8S_CHUNK_KB that of a chunk when they do not fit,
// STRIX_W8S_YT4_MIN_K the K from which v2 takes 4 weight rows per wave
// (0: off), STRIX_W8S_V2=0 the
// wvSplitK kernel on gfx115x as well, STRIX_W8S_LEGACY=0 leaves the wvSplitK
// kernel out (side libraries for gfx115x only build faster).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#ifndef STRIX_W8S_WV
  #define STRIX_W8S_WV 8
#endif
// Depth 4 against 8 and 16 (bench/kernels/w8a16_skinny.py on Raon-1-mini,
// Flint, Qwen3.8-Flash-Next and Qwen3.8-27B INT8 shapes): faster or level at
// every row count, 8 and 16 slower at 8 rows and on small shapes.
#ifndef STRIX_W8S_DEPTH
  #define STRIX_W8S_DEPTH 4
#endif
// 5-8 rows: at most 8 (16 spills at 8 rows x 4 rows per wave); the depth-4
// build (4 here too) beat the depth-8 one (8) at 8 rows on every shape.
#ifndef STRIX_W8S_DEPTH_WIDE
  #define STRIX_W8S_DEPTH_WIDE (STRIX_W8S_DEPTH < 8 ? STRIX_W8S_DEPTH : 8)
#endif
#ifndef STRIX_W8S_OCC
  #define STRIX_W8S_OCC 2
#endif
#ifndef STRIX_W8S_LDS_KB
  #define STRIX_W8S_LDS_KB 64
#endif
// Chunk budget (8..LDS_KB): each thread holds its share of a requested chunk
// in registers, twice (one per item buffer): 32 KiB over 256 threads is
// 2 x 8 pieces, 64 VGPRs (238 in all at 8 rows; 64 KiB would spill).
// 16 KiB chunks: Qwen3.8-27B INT8's 8-row verify linears total 115.0 ms per
// step against 115.2 for wvSplitK and 120.0 with 32 KiB chunks
// (bench/kernels/w8a16_skinny.py).
#ifndef STRIX_W8S_CHUNK_KB
  #define STRIX_W8S_CHUNK_KB 16
#endif
#ifndef STRIX_W8S_YT4_MIN_K
  #define STRIX_W8S_YT4_MIN_K 5120
#endif
#ifndef STRIX_W8S_V2
  #define STRIX_W8S_V2 1
#endif
#ifndef STRIX_W8S_LEGACY
  #define STRIX_W8S_LEGACY 1
#endif
static_assert(STRIX_W8S_WV >= 1 && STRIX_W8S_WV <= 16, "STRIX_W8S_WV: 1..16 waves");
static_assert(STRIX_W8S_DEPTH >= 1 && STRIX_W8S_DEPTH <= 32, "STRIX_W8S_DEPTH: 1..32");
static_assert(STRIX_W8S_DEPTH_WIDE >= 1 && STRIX_W8S_DEPTH_WIDE <= 32,
              "STRIX_W8S_DEPTH_WIDE: 1..32");
static_assert(STRIX_W8S_LDS_KB >= 8 && STRIX_W8S_LDS_KB <= 64,
              "STRIX_W8S_LDS_KB: 8..64 (N = 8 rows of one 512-k pass need 8)");
static_assert(STRIX_W8S_CHUNK_KB >= 8 && STRIX_W8S_CHUNK_KB <= STRIX_W8S_LDS_KB,
              "STRIX_W8S_CHUNK_KB: 8..STRIX_W8S_LDS_KB");
static_assert(STRIX_W8S_V2 || STRIX_W8S_LEGACY, "no kernel left to run");

namespace strix {

constexpr int kW8sPass = 512;  // k per v2 item: 32 lanes x 16

// Bench config, CuCount >> 16 (0 = auto):
constexpr int kW8sCfgLegacy = 1;     // bit 0: the wvSplitK kernel
constexpr int kW8sCfgYtShift = 1;    // bits 1-2: rows per wave, 0 auto / 1 / 2 / 4
constexpr int kW8sCfgOccShift = 3;   // bits 3-5: workgroups per CU unit, 0 = OCC
constexpr int kW8sCfgLegacyChunked = 64;  // bit 6: wvSplitK where v2 would chunk

struct W8sPlan {
  bool v2;       // false: run the wvSplitK kernel
  bool chunked;  // activations staged in chunks per tile (4 rows per wave)
  int nchunks;   // chunks per tile (1 when staged whole)
  int yt;        // v2 weight rows per wave (template)
  int grid;    // v2 workgroups (persistent over the tiles)
  int ntiles;  // tiles of STRIX_W8S_WV * yt rows
  int span;    // k of the largest LDS activation chunk (a multiple of 512)
  size_t lds;  // dynamic LDS bytes
};

// Kernel: v2, unless cfg bit 0 (or bit 6 for a call v2 would chunk) asks
// for the wvSplitK kernel and it is built in. v2 stages all of K in LDS when
// N rows of it fit STRIX_W8S_LDS_KB, else chunks of passes of at most
// STRIX_W8S_CHUNK_KB, spread evenly (sizes differ by at most one pass), with
// 4 rows per wave.
// v2 rows per wave otherwise: cfg bits 1-2, else 4 from K >=
// STRIX_W8S_YT4_MIN_K when that still gives every workgroup slot a tile
// (Qwen3.8-27B INT8 gate_up and qkv), else the one of 4 / 2 / 1 that fills
// the most workgroup slots (CuCount x occupancy) over the rounds the tiles
// take, ties to more rows.
inline W8sPlan w8s_v2_plan(int64_t M, int64_t K, int64_t N, int cu, int cfg,
                           bool legacy_built = STRIX_W8S_LEGACY != 0) {
  constexpr int64_t wv = STRIX_W8S_WV;
  constexpr int64_t budget = int64_t(STRIX_W8S_LDS_KB) * 1024;
  constexpr int64_t chunk_budget = int64_t(STRIX_W8S_CHUNK_KB) * 1024;
  W8sPlan pl{};
  const int64_t npass = (K + kW8sPass - 1) / kW8sPass;
  pl.chunked = N * npass * kW8sPass * 2 > budget;
  pl.v2 = !legacy_built ||
          !((cfg & kW8sCfgLegacy) || (pl.chunked && (cfg & kW8sCfgLegacyChunked)));
  int occ = (cfg >> kW8sCfgOccShift) & 7;
  if (occ == 0) occ = STRIX_W8S_OCC;
  const int64_t slots = std::max<int64_t>(1, cu) * occ;
  static constexpr int kYt[4] = {0, 1, 2, 4};
  int yt = pl.chunked ? 4 : kYt[(cfg >> kW8sCfgYtShift) & 3];
  auto tiles_of = [&](int r) { return (M + wv * r - 1) / (wv * r); };
  if (yt == 0 && STRIX_W8S_YT4_MIN_K > 0 && K >= STRIX_W8S_YT4_MIN_K &&
      tiles_of(4) >= slots)
    yt = 4;
  if (yt == 0) {
    double best = -1.0;
    for (int cand : {4, 2, 1}) {
      const int64_t tiles = tiles_of(cand);
      const int64_t rounds = (tiles + slots - 1) / slots;
      const double eff = double(tiles) / double(rounds * slots);
      if (eff > best + 1e-9) best = eff, yt = cand;
    }
  }
  pl.yt = yt;
  const int64_t tiles = tiles_of(yt);
  pl.ntiles = static_cast<int>(tiles);
  pl.grid = static_cast<int>(std::min<int64_t>(tiles, slots));
  int64_t per = npass;
  pl.nchunks = 1;
  if (pl.chunked) {
    const int64_t cap = std::max<int64_t>(1, chunk_budget / (N * kW8sPass * 2));
    pl.nchunks = static_cast<int>((npass + cap - 1) / cap);
    per = (npass + pl.nchunks - 1) / pl.nchunks;
  }
  pl.span = static_cast<int>(per * kW8sPass);
  pl.lds = size_t(N) * size_t(pl.span) * 2;
  return pl;
}

}  // namespace strix
