// SPDX-License-Identifier: GPL-3.0-only
// First complete design: a per-column loopback. One command copies `words`
// 32-bit words per column from the input buffer to the output buffer through
// as much of the array as `depth` asks for. Column c reads and writes bytes
// [c * words * 4, (c + 1) * words * 4) of its buffer.
//
//   arg 0 "in"   In   cols * words * 4 bytes
//   arg 1 "out"  Out  cols * words * 4 bytes
//
// It is the bring-up ladder for a new firmware or driver: each depth adds one
// kind of resource to the one before.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "design.h"

namespace strix::npu::aie {

enum class LoopbackDepth : uint8_t {
  Shim,     // shim DMA -> shim switch -> shim DMA
  MemTile,  // ... -> mem tile DMA -> mem tile buffer -> mem tile DMA -> ...
  CoreDma,  // ... -> mem tile -> compute tile DMA -> its data memory -> DMA -> mem tile -> ...
  Core,     // ... -> mem tile -> core stream input, core stream output -> mem tile -> ...
            // (needs `core_elf`: a kernel that copies its input stream to its output)
};

struct LoopbackOptions {
  unsigned cols = kCols;
  uint32_t words = 1024;  // per column; at most 16383 for CoreDma (compute tile BD length field)
  LoopbackDepth depth = LoopbackDepth::CoreDma;
  std::span<const uint8_t> core_elf;  // Depth::Core: placed on row 2 of every column
  bool merge_sync = false;            // one wait op for all columns instead of one per column
  // Data layout probe: the receiving BD of the deepest stage (the shim S2MM at depth Shim, mem tile
  // S2MM 0 at MemTile, compute tile S2MM 0 at CoreDma) writes stream word w at
  // sum over d of index_d(w) * pattern[d].step (inner dimension first, wrap = count, 0 = the outermost
  // used dimension); every other BD is plain. All steps 1 and wraps 0 = a plain copy. The pattern
  // must be a permutation of the column's words.
  Bd::Dim pattern[3] = {};
};

Design make_loopback(const LoopbackOptions& o);

// The data-layout probes of the chain GEMM (aiedump loopback --pattern, npu-loopback --pattern):
//   Split   the two-channel 16-byte split of the GEMM's A/B buffers: words / 8 per half,
//           pattern {1, 4}, {8, words / 8}, {4, 0} (words a multiple of 8)
//   CBlock  the GEMM's staging-to-rows reorder of a worker's output: 320 words,
//           pattern {1, 4}, {32, 10}, {4, 0} (sets o.words)
enum class LayoutPattern : uint8_t { None, Split, CBlock };
// Sets o.pattern (and o.words for CBlock). Throws Error for Split with words % 8 != 0.
void set_layout_pattern(LoopbackOptions& o, LayoutPattern p);

// The output a loopback with `o.pattern` must return for input `in` (all columns), with BD addresses
// computed as mlir-aie's dma_bd documents them: address = sum of index * step per dimension. Throws
// Error when the pattern is not a permutation of `o.words` words.
std::vector<uint32_t> loopback_expected(const LoopbackOptions& o, std::span<const uint32_t> in);

}  // namespace strix::npu::aie
