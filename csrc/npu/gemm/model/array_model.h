// SPDX-License-Identifier: GPL-3.0-only
// Cycle model of the chain GEMM on the whole array (host only).
//
// It executes the configuration gemm::make_array() describes, cycle by
// cycle, and moves the real bytes:
//  - DMA channels of the shim, mem and compute tiles run their task queues
//    (start BD, repeat count) and BD chains: lock acquire before a BD,
//    n-dimensional addressing (address = sum of index * step per dimension,
//    as mlir-aie's dma_bd documents it), iteration offsets
//    ((current + run) % wrap) * step, lock release after the last word, the
//    next BD. Each channel moves at most `stream_words_per_cycle` 32-bit words
//    per cycle.
//  - A stream is a net from one MM2S channel to its S2MM channels: a word
//    leaves only when every sink has room (fan-out), and arrives
//    `stream_latency` cycles later.
//  - Shim channels read and write the host buffers through a DDR byte budget
//    per cycle (read, write, total).
//  - Compute-tile memories are banked (16 KiB windows of two 8 KiB banks
//    interleaved every 16 bytes); a bank serves one requester per cycle and
//    the loser waits, alternating priority between the core and the DMA.
//  - Workers execute the per-cycle event tables generated from the same
//    schedule as their bundles (kernels/chain_model.h): lock acquires and
//    cascade reads/writes that cannot proceed stall the whole core for the
//    cycle. The arithmetic of a step uses the A blocks the core actually
//    received and the B buffer as it was in memory at the step's first B
//    load; a conversion writes the int16 staging area into the tile's
//    memory, from where its output DMA takes it.
//
// What it does not model: mem tile bank conflicts, stream-switch arbitration
// inside a switch (each net has its own path), DDR latency, the transaction
// stream's own execution time and the per-command submit cost (added by the
// caller), core instruction fetch.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "../gemm_design.h"

namespace strix::npu::gemm::model {

struct Params {
  // Per DMA channel and stream, 32-bit words. Measured on the device (npu-loopback --stream-rate, mem tile
  // MM2S broadcast to two compute tiles, every pass verified): 1.83 words per 1.8 GHz cycle by the fit,
  // 1.92 between the two largest sizes.
  double stream_words_per_cycle = 1.8;
  unsigned fifo_words = 8;              // buffering per stream sink beyond the words in flight (switch ports, DMA FIFO)
  unsigned stream_latency = 4;          // cycles from a source channel to its sinks
  unsigned bd_gap = 0;                  // idle cycles of a channel between two BDs
  unsigned cascade_depth = 2;           // 512-bit blocks a cascade link holds
  unsigned cascade_latency = 1;
  // DDR port, bytes per cycle at the array clock: hipfire measured 55.4 GB/s read, 54.2 write, 33.6 + 33.6
  // both at once (docs/npu/report.md), i.e. 30.8 / 30.1 / 37.3 B per cycle at 1.8 GHz.
  double ddr_read = 30.8, ddr_write = 30.1, ddr_total = 37.3;
  bool banks = true;      // compute tile bank arbitration
  bool compute = true;    // do the arithmetic (needed for results; off for timing-only runs)
  double clock_ghz = 1.8;
  uint64_t max_cycles = 100'000'000;
  uint64_t deadlock_cycles = 200'000;  // no progress for this long = deadlock
};

enum Cause : unsigned {
  kLockA,         // A lock (store buffer full / passed)
  kLockB,         // B_FULL: the B buffer of the next step is not complete
  kLockOut,       // OUT_DONE: the previous row group has not left
  kCascadeEmpty,  // no A block from the west
  kCascadeFull,   // the east neighbour has not taken the blocks
  kBank,          // lost a bank to a DMA
  kDone,          // all steps of the command done, waiting for the next command
  kCauses
};
const char* cause_name(Cause c);

struct CoreStats {
  aie::Tile tile;
  Role role = Role::None;
  uint64_t mac = 0;      // cycles with a VMAC (960 per step)
  uint64_t conv = 0;     // conversion cycles (block K beyond the seam)
  uint64_t other = 0;    // set-up, first seam
  uint64_t stall[kCauses] = {};
  uint64_t steps = 0;
};

enum DmaWait : unsigned { kWaitLock, kWaitStream, kWaitBank, kWaitDdr, kDmaWaits };
struct ChannelStats {
  Channel channel;
  uint64_t words = 0;     // words moved
  uint64_t active = 0;    // cycles with a task (moving or waiting)
  uint64_t wait[kDmaWaits] = {};
};

struct CommandResult {
  bool completed = false;
  uint64_t cycles = 0;                 // first cycle to the end of the last waited shim transfer
  std::vector<CoreStats> cores;        // this command only
  std::vector<ChannelStats> channels;  // this command only
  uint64_t ddr_read_bytes = 0, ddr_write_bytes = 0;
  uint64_t ddr_read_wait = 0;          // shim-channel-cycles a read waited for the DDR budget
  // Step boundaries of the tail of row 2: the cycle each step began (empty without cores).
  std::vector<uint64_t> step_start;
  std::vector<std::string> errors;     // protocol violations and deadlock report
  double seconds(const Params& p) const { return double(cycles) / (p.clock_ghz * 1e9); }
};

class ArrayModel {
 public:
  ArrayModel(const Array& array, const Params& params);
  ~ArrayModel();
  ArrayModel(const ArrayModel&) = delete;
  ArrayModel& operator=(const ArrayModel&) = delete;

  // One command: arg 0 A (a_bytes), arg 1 B (b_bytes), arg 2 C (c_bytes, written). The first call starts
  // from the configured state (PDI); later calls continue from where the array stopped, as the lean
  // transaction stream does. Runs until every waited transfer completed, a deadlock or max_cycles.
  CommandResult run(std::span<const uint8_t> a, std::span<const uint8_t> b, std::span<uint8_t> c);
  // The same for any argument list (Array::args order; inputs are only read), e.g. the bring-up designs
  // of bringup.h.
  CommandResult run(std::span<const std::span<uint8_t>> args);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace strix::npu::gemm::model
