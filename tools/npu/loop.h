// SPDX-License-Identifier: GPL-3.0-only
// What npu-loopback and npu-dma-bw share: building a loopback program, finding
// the transfers of a stream, and one hardware context with its two buffers.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "aie/loopback.h"
#include "common.h"

namespace npu_tools {

struct LoopSpec {
  unsigned cols = aie::kCols;    // columns of the hardware context, from column 0
  std::vector<unsigned> active;  // columns that move data; empty = all of them
  unsigned channels = 1;         // shim DMA channels per active column (shim depth only)
  std::uint32_t words = 1024;    // 32-bit words per transfer
  aie::LoopbackDepth depth = aie::LoopbackDepth::Shim;
  bool merge_sync = false;
  // Shim MM2S -> a mem tile S2MM channel that discards the data (a cyclic BD
  // over a 16 KiB buffer), nothing comes back: host-to-array bandwidth alone.
  // The command waits for the MM2S channels. Takes `active` and `channels`.
  bool sink_only = false;
  std::vector<std::uint8_t> core_elf;
  // The receiving BD of the deepest stage permutes the words (aie::LayoutPattern; all
  // columns, one channel; CBlock sets words to 320). loopback_options() gives the
  // aie options for loopback_expected.
  aie::LayoutPattern pattern = aie::LayoutPattern::None;
};
aie::LoopbackOptions loopback_options(const LoopSpec& spec);
// aie::make_loopback for all columns on one channel; otherwise the same shim
// loopback built here for the active columns (transfer i of the active list
// uses bytes [i * words * 4, (i + 1) * words * 4) of each buffer; with two
// channels, transfer index = 2 * i + channel). Throws Fatal(kUsage).
aie::Program build_loop(const LoopSpec& spec);

aie::LoopbackDepth parse_depth(const std::string& text);
const char* depth_name(aie::LoopbackDepth depth);

// One transfer pair of a loopback stream.
struct Region {
  unsigned col = 0;
  std::uint64_t in_off = 0, out_off = 0, bytes = 0;
  bool operator==(const Region&) const = default;
};
// The transfers a stream's patches describe (argument 0 = in, 1 = out, paired
// per column in stream order) and the smallest buffers that hold them. Regions
// of a sink-only stream have no out part. Throws Fatal(kUsage).
std::vector<Region> loop_regions(const StreamReport& report, const std::string& name,
                                 std::uint64_t* in_bytes, std::uint64_t* out_bytes,
                                 bool sink_only = false);

class LoopRunner {
 public:
  // Creates the buffers, loads `pdi` into a new hardware context of `cols`
  // columns. The session must be open.
  LoopRunner(Session& session, std::span<const std::uint8_t> pdi, unsigned cols,
             std::uint32_t max_opc, std::uint64_t in_bytes, std::uint64_t out_bytes, BoKind kind);
  // A transaction stream as a DEV BO with its START_CU command.
  std::size_t add_stream(std::span<const std::uint8_t> txn, const std::string& name);
  // Pattern into the input, 0xA5 into the output, both flushed from the caches.
  void fill(std::uint64_t seed);
  Timing run(std::size_t stream, std::uint64_t timeout_ms, const std::string& what, bool announce);
  // Words that differ from the input, plus output bytes outside every region
  // that are no longer 0xA5, plus 1 if the input changed. Prints what it finds.
  std::uint64_t verify(const std::vector<Region>& regions);
  // Words of the output's first expected.size() bytes that differ from
  // `expected`, plus bytes after them that are no longer 0xA5, plus 1 if the
  // input changed. Prints what it finds unless `quiet`.
  std::uint64_t verify_against(std::span<const std::uint8_t> expected, bool quiet = false);
  std::span<const std::uint8_t> input() const { return {in_.data(), in_.size()}; }

 private:
  Session& s_;
  DataBuf in_, out_;
  npu::Bo pdi_;
  std::vector<npu::Bo> streams_;
  std::vector<std::unique_ptr<npu::Command>> commands_;
  Owned<npu::HwCtx> ctx_{"hardware context"};  // destroyed first
  std::uint64_t in_sum_ = 0;
};

}  // namespace npu_tools
