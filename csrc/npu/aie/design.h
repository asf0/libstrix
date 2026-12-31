// SPDX-License-Identifier: GPL-3.0-only
// Design builder: describe what runs on the array (core programs, stream
// connections, DMA buffer descriptors, locks, the shim transfers of one
// command) and get the PDI and the transaction streams that program it.
//
// The configuration order in the PDI follows what mlir-aie generates for NPU
// designs (lib/Targets/AIERT.cpp: load ELFs with cores held in reset, locks,
// BDs, switch boxes, channel starts, core enable). The PDI holds no clock,
// column-reset or partition setup: the firmware does that when the hardware
// context is created, and mlir-aie's PDIs do not touch it either.
#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "device.h"
#include "dma.h"
#include "router.h"
#include "txn.h"

namespace strix::npu::aie {

enum class ArgKind : uint8_t { In, Out };
// A host buffer of the command. Argument i is the i-th buffer address in the
// ERT_START_CU payload.
struct ArgSpec {
  std::string name;
  ArgKind kind = ArgKind::In;
  uint64_t bytes = 0;  // smallest buffer the design's transfers stay inside
};

// A stream end: a switch port, plus the shim DMA channel behind it when the
// port is one the NoC mux/demux has to hand to the DMA.
struct Endpoint {
  Tile tile;
  Port port;
  bool shim_dma = false;
  Dir dir = Dir::S2MM;
  uint8_t channel = 0;
};
// Data leaving a DMA (MM2S channel) or a core's output stream.
Endpoint dma_source(Tile t, unsigned channel);
Endpoint core_source(Tile t);
// Data entering a DMA (S2MM channel) or a core's input stream.
Endpoint dma_sink(Tile t, unsigned channel);
Endpoint core_sink(Tile t);

struct Program {
  std::vector<uint8_t> pdi;       // for DRM_IOCTL_AMDXDNA_CONFIG_HWCTX
  // Instruction streams for ERT_START_CU. `txn_full` first puts every core,
  // DMA channel, lock and BD of the design back to its configured state
  // (cores restart at PC 0), then does what `txn_lean` does: program the shim
  // BDs, patch the buffer addresses, start the shim channels and wait for the
  // transfers marked `wait`. `txn_lean` is enough when the design returns to
  // its start state by itself after a command (cyclic BD chains, balanced
  // locks, cores that loop).
  std::vector<uint8_t> txn_full, txn_lean;
  std::vector<ArgSpec> args;
  std::vector<TxnPatch> patches_full, patches_lean;  // one per shim transfer, in stream order
  uint8_t cols = kCols;           // columns the hardware context needs (from column 0)
};

class Sink;  // CDO or transaction stream (design.cpp)

class Design {
 public:
  explicit Design(unsigned cols = kCols);

  // ---- cores ----
  // Loads an ELF32 core image; the core is reset, loaded and enabled.
  void place_elf(Tile core, std::span<const uint8_t> elf);
  // Raw program memory image (word 0 = PC 0) for a core without an ELF.
  void place_program(Tile core, std::span<const uint32_t> words);
  // Initial contents of a core's or mem tile's data memory at a byte offset.
  void write_data(Tile t, uint32_t offset, std::span<const uint32_t> words);
  // Per-command contents written into a core's or mem tile's data memory in
  // both transaction streams before run_bd / run_start / shim transfers (not
  // placed in the PDI).
  void run_write_data(Tile t, uint32_t offset, std::span<const uint32_t> words);

  // ---- locks, buffer descriptors, channels of core and mem tiles ----
  void lock(Tile t, unsigned id, unsigned value);
  void bd(Tile t, unsigned id, const Bd& desc);
  // Per-command buffer descriptor written in both transaction streams before
  // run_start / shim transfers (not placed in the PDI).
  void run_bd(Tile t, unsigned id, const Bd& desc);
  // Starts `channel` on BD `first_bd`, running the chain `repeat` times
  // (1..256); a chain whose last BD points back at the first never ends.
  void start(Tile t, Dir d, unsigned channel, unsigned first_bd, unsigned repeat = 1);

  // Per command: queues `first_bd` on a core or mem tile channel (again
  // `repeat` times) in both transaction streams, before the shim transfers
  // start. Several calls for one channel queue several tasks, in call order
  // (a channel's queue holds four). For finite work a command has to hand
  // out anew: a channel with a start() of its own cannot have these.
  void run_start(Tile t, Dir d, unsigned channel, unsigned first_bd, unsigned repeat = 1);

  // ---- cascade ----
  // Direction of a core's 512-bit cascade: input from the west (else north),
  // output to the east (else south). Unset cores keep the reset value
  // (north in, south out).
  void cascade(Tile core, bool from_west, bool to_east);

  // ---- streams ----
  // Throws Error with the router's message when no legal free path exists.
  void connect(const Endpoint& source, const Endpoint& sink);
  const std::vector<Hop>& connections() const { return router_.connections(); }

  // ---- one command ----
  unsigned arg(std::string name, ArgKind kind, uint64_t bytes);
  // A shim DMA transfer per command: `desc.addr` is the byte offset inside
  // argument `arg`. With `wait` the channel issues a completion token and the
  // stream ends with a wait for it.
  void shim_transfer(Tile shim, Dir d, unsigned channel, unsigned bd_id, const Bd& desc, unsigned arg, bool wait);

  // One TCT op per run of adjacent columns waiting on the same channel
  // instead of one per transfer (what mlir-aie emits). Off by default.
  void set_merge_sync(bool on) { merge_sync_ = on; }

  // Configures a shim's completion-token route in the PDI although this
  // design has no waited transfer on it: for a second design that shares the
  // PDI and waits there (gemm's memory read-back).
  void token_route(Tile shim);

  Program build() const;

 private:
  struct Core {
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> program;  // offset, words
  };
  struct Start {
    Tile tile;
    Dir dir;
    uint8_t channel, bd;
    uint16_t repeat;
  };
  struct Transfer {
    Tile shim;
    Dir dir;
    uint8_t channel, bd_id;
    Bd desc;
    unsigned arg;
    bool wait;
  };
  void check_tile(Tile t, const char* what) const;
  void emit_dynamic(Sink& out) const;
  void emit_run(TxnWriter& out) const;

  unsigned cols_;
  bool merge_sync_ = false;
  Router router_;
  std::map<Tile, Core> cores_;
  std::map<Tile, std::vector<std::pair<uint32_t, std::vector<uint32_t>>>> data_, run_data_;
  std::map<Tile, std::map<unsigned, unsigned>> locks_;
  std::map<Tile, std::map<unsigned, Bd>> bds_, run_bds_;
  std::vector<Start> starts_, run_starts_;
  std::map<Tile, uint32_t> cascade_;
  std::map<Tile, std::vector<ShimMux>> mux_;
  std::vector<ArgSpec> args_;
  std::vector<Transfer> transfers_;
  std::set<Tile> token_routes_;
};

}  // namespace strix::npu::aie
