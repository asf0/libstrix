// SPDX-License-Identifier: GPL-3.0-only
// Bring-up designs for the chain GEMM (tools/npu/README.md, the ladder): parts
// of gemm_design.h's configuration that can run on the device before the
// whole array does. Each is a gemm::Array, so make_design() builds it and
// model::ArrayModel executes it.
//
// The 4-column slice is not here: it is the GEMM itself with Shape::cols = 4
// (store, heads, a member and the tails; 14 workers, 560 output columns).
//
// A one-worker design is not provided: every head program pushes its A
// blocks into the cascade and the A store's lock protocol needs both heads
// (headw releases A_PASS for headn, headn frees the buffer), so one worker
// alone would need a fifth core program.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "gemm_design.h"

namespace strix::npu::gemm {

// ---- Stream-rate probe ----
// The GEMM's B path without cores. Per active column:
//  - the shim's MM2S 0 fills the mem tile buffer of the column's bottom
//    column tile with `kc` chunks of 5120 B (the GEMM's fill BD 21, one
//    chunk per lock release);
//  - the mem tile's MM2S 2 and 3 replay it with the GEMM's split BDs (the
//    16-byte groups of a chunk alternate between the two channels): one
//    pass guarded chunk by chunk behind the fill, then `passes` whole
//    passes;
//  - each of the two streams is broadcast to the S2MM channel of the same
//    number on tiles (col, 4) and (col, 2), whose split BDs fill B buffer 0
//    and 1 in turn, as the GEMM's workers' do, but without locks (no core
//    runs);
//  - after its last chunk each S2MM channel releases one lock; when both
//    have, the tile's MM2S 0 sends B buffers 0 and 1 (the last two chunks) to
//    the shim: row 4 to S2MM 0, row 2 to S2MM 1. The command waits for
//    those, so it ends when every chunk has arrived.
// Arguments:
//   0 "in"   In   active columns x kc x 5120 B; column i's buffer at i * kc * 5120
//   1 "out"  Out  active columns x 2 tiles x 10240 B; (column i, tile t) at (2 i + t) * 10240,
//                 t = 0 for row 4, 1 for row 2
// Every output block equals the last two chunks of its column's input.
//
// Timing: each mem tile channel sends probe_words_per_channel() words per
// command; the per-pass time from a fit over `passes` gives words/cycle.
//
// With images > 1 every pass after the guarded one replays only one of
// `images` equal parts of the buffer (an "image" of kc / images chunks), the
// next one each pass (the replay BD's iteration), so the last two chunks name
// the image of the last pass: a run that sent another number of passes than
// asked returns other data (or hangs, or leaves words that the next command,
// with new input, returns). The BD's iteration count lives in the BD: a full
// stream rewrites it, a lean stream continues from the previous command
// (probe_expected's `passes_before`).
struct ProbeOptions {
  std::vector<unsigned> cols = {0, 1, 2, 3, 4, 5, 6, 7};  // active columns, ascending
  uint32_t kc = 40;      // chunks in the buffer: even, 2..50 (40 = the GEMM's K 2560)
  uint32_t passes = 1;   // whole passes after the guarded one: 0..255, and kc * (1 + passes / images) <= 1538
  uint32_t images = 1;   // distinct pass images: kc % images == 0 and kc / images even
};
// Throws aie::Error on options out of range.
Array make_stream_probe(const ProbeOptions& o);
// 32-bit words one mem tile MM2S channel sends in one command: (kc + passes * kc / images) * 640.
uint64_t probe_words_per_channel(const ProbeOptions& o);
// The output a correct run writes for input `in` (arg 0 bytes), after `passes_before` passes of earlier
// commands of a lean stream (0 after a full stream).
std::vector<uint8_t> probe_expected(const ProbeOptions& o, std::span<const uint8_t> in, uint64_t passes_before = 0);

}  // namespace strix::npu::gemm
