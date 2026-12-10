// SPDX-License-Identifier: GPL-3.0-only
// libstrix's NPU runtime: every layer's weight panels resident on the NPU, a
// few banks of A / C arenas that the GPU and the NPU share, and one submit
// thread that turns kicks into command chains.
//
// Protocol per bank, every call enqueued on the producer's HIP stream
// (python/strix_vllm/npu.py drives it):
//
//   prepare_bank  the stream waits until the bank's previous C readers are done
//   (the GPU packs A into the bank's A arena)
//   kick          an event recorded after the A writes; the submit thread waits
//                 for it, runs the layer's chain on the NPU and then stores the
//                 kick's ticket number in the bank's flag word
//   wait_gpu      the stream waits until the flag word reaches the ticket
//   (the GPU reads C)
//   retire        an event after the last C reader; the bank may be reused
//
// A chain that fails also sets the flag word, so the GPU never hangs; the
// failure is kept (check_error) and C of that kick is garbage. A chain that
// ended in an error state (not a watchdog timeout) can be forgiven with
// clear_error(); the next chain on that hardware context then runs the
// program's recovery (full) streams.
//
// The provider (provider.h) supplies the programs; the full-row program of
// each shape with layers is loaded at open and sizes the arenas.
//
// Arenas are anonymous memory aligned to 2 MiB (advised for huge pages),
// registered with HIP and given to the driver as userptr BOs: both
// devices address the same pages and nothing is copied. After open the CPU
// does not touch them.
//
// Environment (unset: power mode and priority untouched, polling, one chain in
// the driver at a time):
//   STRIX_NPU_POWER=turbo|high|medium|low|default
//       DRM_AMDXDNA_SET_STATE power mode before the first context, put back at
//       close. Needs root (turbo also an idle device); a refusal is printed on
//       stderr and the runtime goes on.
//   STRIX_NPU_PRIORITY=realtime|high|normal|low
//       amdxdna_qos_info.priority of the hardware contexts.
//   STRIX_NPU_RELAY=poll|block
//       The submit thread checks the A-ready event every 20 us (poll) or waits
//       in hipEventSynchronize (block).
//   STRIX_NPU_QUEUE=1..4
//       Chains handed to the driver at once: above 1 the next bank's chain is
//       submitted behind the running one when it uses the same context.
//   STRIX_NPU_KEEPALIVE_MS=<ms>
//       After that long without a chain the submit thread sends the driver a
//       firmware-version query (and again every <ms> while idle), which keeps
//       the device out of runtime suspend: the amdxdna driver suspends an NPU
//       idle for its autosuspend delay (5 s) and the first chain after a
//       resume takes ~90-130 ms more. 0 or unset: off (set_keepalive also
//       sets it).
//
// A layer's chain runs only the panels that hold its live columns
// (ceil(n_live / 1200) commands); the C columns of the other panels are not
// written by its kicks.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "hip.h"
#include "pack.h"
#include "program.h"
#include "provider.h"
#include "xdna.h"

namespace strix::npu {

// Upper bound of every host-side wait (A-ready event, wait_host, close).
inline constexpr std::chrono::seconds kHostWaitLimit{3};
// NPU time one chain may take unless Options::watchdog says otherwise.
inline constexpr std::chrono::milliseconds kDefaultWatchdog{300};
// Smaller row counts that may get a program (and context) of their own; any
// other row count runs the full-row program.
inline constexpr std::size_t kMaxRowVariants = 4;

struct Options {
  std::chrono::nanoseconds watchdog = kDefaultWatchdog;  // in (0, kHostWaitLimit]
  std::optional<PowerMode> power;                        // STRIX_NPU_POWER
  std::uint32_t priority = 0;                            // STRIX_NPU_PRIORITY
  bool relay_block = false;                              // STRIX_NPU_RELAY=block
  unsigned queue = 1;                                    // STRIX_NPU_QUEUE
  std::chrono::milliseconds keepalive{0};                // STRIX_NPU_KEEPALIVE_MS, 0: off
  const char* device_path = Device::kDefaultPath;
  // Reads the STRIX_NPU_* variables above; an unknown value throws Error.
  static Options from_env();
};

// One layer's quantized weight, before it is packed into panels.
struct LayerWeights {
  std::size_t layer = 0;
  Shape shape = Shape::GdnIn;
  QuantizedWeight weight;
};

// Collects the layers of a runtime before it opens.
class Builder {
 public:
  // Programs of up to `rows_max` rows (1..65536) and input width `k` (a
  // multiple of 128 in 1536..3200; default 2560).
  explicit Builder(std::size_t rows_max, std::size_t k = kProgramK);
  // Layer `layer`'s fused weight for `shape`: `n_live` rows of `k` bf16 values
  // (raw bits, vLLM's [out, in] layout), quantized here. Outputs past n_live
  // are zero.
  void add_layer(std::size_t layer, Shape shape, const std::uint16_t* weight, std::size_t n_live);
  // Layer `layer`'s pre-quantized weight for `shape`: `n_live` rows of `k`
  // signed int8 codes and `n_live` fp32 per-channel scales (zero re-quantization
  // loss for W8A8 checkpoints). Outputs past n_live are zero.
  void add_layer_i8(std::size_t layer, Shape shape, const std::int8_t* codes, const float* scales,
                    std::size_t n_live);
  // The shift of the programs built for `shape` (0..31), or -1 (the default):
  // the smallest shift at which no sum of these weights with activation codes
  // in [-127, 127] saturates (|sum| <= 127 * the largest column L1 norm of the
  // shape's layers). Programs read from a directory keep their own.
  void set_shift(Shape shape, int shift);
  std::uint32_t shift(Shape shape) const;
  std::size_t rows_max() const { return rows_max_; }
  std::size_t k() const { return k_; }
  std::vector<LayerWeights>& layers() { return layers_; }

 private:
  std::size_t rows_max_;
  std::size_t k_;
  std::vector<LayerWeights> layers_;
  std::array<int, kShapes> shift_{-1, -1};
};

// The smallest shift (0..31) at which no |sum| <= max_abs saturates int16:
// max_abs + 2^(shift-1) < 2^(15+shift).
std::uint32_t shift_for(std::uint64_t max_abs);

struct ArenaView {
  std::uint64_t device = 0;  // GPU address
  void* host = nullptr;
  std::size_t len = 0;       // bytes in use (0 for a shape without layers)
};

struct ShapeStats {
  std::uint64_t chains = 0;
  std::uint64_t npu_busy_ns = 0;
  std::uint64_t kick_to_done_ns = 0;
};

// Running totals since open (diagnostics).
struct Counters {
  std::uint64_t keepalives = 0;        // keep-alive queries sent
  std::uint64_t context_switches = 0;  // chains submitted on another hardware context than the one before
  std::uint64_t full_chains = 0;       // chains that ran the recovery (full) streams
};

class Runtime {
 public:
  // Takes the builder's layers. Throws Error on any failure, with everything
  // it opened closed again.
  static std::unique_ptr<Runtime> open(Builder&& builder, std::shared_ptr<Gpu> gpu, Sys& sys,
                                       std::shared_ptr<ProgramProvider> provider,
                                       std::size_t banks, const Options& options);
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  // Runs close() if nobody did, printing a failure on stderr.
  ~Runtime();

  // The A arena of `bank`; the int16 C arena of (`bank`, `shape`), rows x pitch
  // of the shape's full-row program.
  ArenaView a_arena(std::size_t bank) const;
  ArenaView c_arena(std::size_t bank, Shape shape) const;
  // GPU address of the bank's flag word.
  std::uint64_t done_word(std::size_t bank) const;

  // Rows a `rows`-row kick of `shape` packs and runs: `rows` rounded up to 16
  // when the provider has that program (at most kMaxRowVariants of them are
  // used), else the full row count. Stable for the life of the runtime.
  std::size_t chain_rows(Shape shape, std::size_t rows);
  // That program without its PDI and streams (sizes, shift); loaded on first use.
  Program program_info(Shape shape, std::size_t rows);
  // The weight scale of every C column of layer (`layer`, `shape`): pitch
  // floats, zero past the live columns; the consumer multiplies column n by it.
  const std::vector<float>& layer_scales(std::size_t layer, Shape shape) const;
  // Panels (commands) a chain of layer (`layer`, `shape`) runs and keeps resident.
  std::size_t layer_panels(std::size_t layer, Shape shape) const;
  // Idle time after which the submit thread keeps the device awake (see
  // STRIX_NPU_KEEPALIVE_MS); 0 turns it off. Takes effect at once.
  void set_keepalive(std::chrono::milliseconds ms);
  Counters counters() const;

  void prepare_bank(std::size_t bank, void* stream);
  // Returns the kick's ticket number.
  std::uint32_t kick(std::size_t layer, Shape shape, std::size_t bank, std::size_t rows,
                     void* stream);
  void wait_gpu(std::size_t bank, std::uint32_t seq, void* stream);
  void retire(std::size_t bank, std::uint32_t seq, void* stream);
  // Blocks until (bank, seq) is settled; returns its NPU busy time in ns.
  std::uint64_t wait_host(std::size_t bank, std::uint32_t seq);
  // Throws the kept failure, if any.
  void check_error();
  // Forgets the kept failure of a chain that ended in an error state; the next
  // chain on its context runs the recovery streams. Throws when that is not
  // safe: a watchdog timeout (the chain may still run), a dead submit thread,
  // shutdown, or chains not settled yet. No-op without a failure.
  void clear_error();
  // Per-shape statistics of the chains settled since the previous call.
  std::array<ShapeStats, kShapes> take_stats();
  // Checked teardown. If a GPU reader has not retired or the submit thread
  // does not come back from the driver, the arenas stay mapped and registered
  // (the process keeps them) and this throws.
  void close();

  struct Impl;

 private:
  Runtime();
  std::unique_ptr<Impl> impl_;
};

}  // namespace strix::npu
