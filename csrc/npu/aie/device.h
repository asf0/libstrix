// SPDX-License-Identifier: GPL-3.0-only
// NPU2 (AMD XDNA2, AIE2P array) device model: geometry, tile addressing, the
// registers libstrix programs, and the stream-switch port tables.
//
// Sources (reference only, nothing is linked):
//  [aie-rt]   Xilinx/aie-rt branch release/main_aig (MIT),
//             driver/src/global/xaie2pgbl_params.h (register offsets and field
//             masks, prefix XAIE2PGBL_), xaie2pgbl_reginit.c (port tables,
//             module sizes), driver/src/stream_switch/xaie_ss_aieml.c
//             (connectivity rules).
//  [mlir-aie] Xilinx/mlir-aie (Apache-2.0 WITH LLVM-exception),
//             lib/Targets/AIERT.cpp (configuration order used for NPU PDIs).
// Offsets are facts about the hardware; the names follow aie-rt so they can be
// looked up there.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace strix::npu::aie {

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

enum class TileKind : uint8_t { Shim, Mem, Core };

struct Tile {
  uint8_t col = 0;
  uint8_t row = 0;
  friend bool operator==(Tile a, Tile b) { return a.col == b.col && a.row == b.row; }
  friend bool operator<(Tile a, Tile b) {
    return a.col != b.col ? a.col < b.col : a.row < b.row;
  }
};

// Array geometry. NPU2: 8 columns, row 0 shim, row 1 mem tile, rows 2..5
// compute tiles ([mlir-aie] TxnEncoding.h header fields: devGen 4, 6 rows,
// 8 columns, 1 mem-tile row; [aie-rt] XAie_Config for the IPU partition).
inline constexpr uint8_t kCols = 8;
inline constexpr uint8_t kRows = 6;
inline constexpr uint8_t kMemRows = 1;
inline constexpr uint8_t kFirstCoreRow = 2;
inline constexpr uint8_t kDevGenAie2p = 4;

constexpr bool tile_valid(Tile t) { return t.col < kCols && t.row < kRows; }
constexpr TileKind tile_kind(Tile t) {
  return t.row == 0 ? TileKind::Shim : t.row == 1 ? TileKind::Mem : TileKind::Core;
}
const char* tile_kind_name(TileKind k);

// Array address = col << 25 | row << 20 | offset ([aie-rt] XAie_GetTileAddr
// with ColShift 25, RowShift 20). Columns are relative to the hardware
// context's first column; the firmware relocates them.
inline constexpr unsigned kColShift = 25;
inline constexpr unsigned kRowShift = 20;
inline constexpr uint32_t kOffsetMask = (1u << kRowShift) - 1;
constexpr uint32_t tile_addr(Tile t, uint32_t off) {
  return (uint32_t(t.col) << kColShift) | (uint32_t(t.row) << kRowShift) | off;
}
constexpr Tile addr_tile(uint32_t a) {
  return Tile{uint8_t(a >> kColShift), uint8_t((a >> kRowShift) & 0x1f)};
}
constexpr uint32_t addr_offset(uint32_t a) { return a & kOffsetMask; }

namespace reg {
// ---- compute tile, core module (XAIE2PGBL_CORE_MODULE_*) ----
inline constexpr uint32_t kCoreProgramMemory = 0x20000;  // PROGRAM_MEMORY, 16 KiB
inline constexpr uint32_t kCoreProgramBytes = 16 * 1024; // reginit ProgMemSize
inline constexpr uint32_t kCorePc = 0x30E00;             // CORE_PC
inline constexpr uint32_t kCoreControl = 0x32000;        // CORE_CONTROL
inline constexpr uint32_t kCoreControlEnable = 1u << 0;  // ..._ENABLE_MASK
inline constexpr uint32_t kCoreControlReset = 1u << 1;   // ..._RESET_MASK
inline constexpr uint32_t kCoreStatus = 0x32004;         // CORE_STATUS
inline constexpr uint32_t kCoreStatusDone = 1u << 20;    // CORE_DONE_MASK
inline constexpr uint32_t kCoreStatusErrorHalt = 1u << 19;
inline constexpr uint32_t kCoreSwitch = 0x3F000;         // STREAM_SWITCH_MASTER_CONFIG_AIE_CORE0
// ACCUMULATOR_CONTROL: where the 512-bit cascade comes from and goes to.
inline constexpr uint32_t kCoreAccumControl = 0x36060;
inline constexpr uint32_t kCoreAccumInputWest = 1u << 0;   // INPUT: 0 north, 1 west
inline constexpr uint32_t kCoreAccumOutputEast = 1u << 1;  // OUTPUT: 0 south, 1 east
inline constexpr uint32_t kCoreModuleClock = 0x60000;    // MODULE_CLOCK_CONTROL (not written)
// ---- compute tile, memory module (XAIE2PGBL_MEMORY_MODULE_*) ----
inline constexpr uint32_t kCoreDataMemory = 0x00000;     // DATAMEMORY, 64 KiB
inline constexpr uint32_t kCoreDataBytes = 64 * 1024;    // reginit DataMemSize
inline constexpr uint32_t kCoreBd = 0x1D000;             // DMA_BD0_0, 0x20 per BD, 6 words
inline constexpr uint32_t kCoreDmaCtrl = 0x1DE00;        // DMA_S2MM_0_CTRL, 8 per channel
inline constexpr uint32_t kCoreDmaStatus = 0x1DF00;      // DMA_S2MM_STATUS_0
inline constexpr uint32_t kCoreLock = 0x1F000;           // LOCK0_VALUE, 0x10 per lock
// ---- mem tile (XAIE2PGBL_MEM_TILE_MODULE_*) ----
inline constexpr uint32_t kMemDataMemory = 0x00000;      // DATAMEMORY, 512 KiB
inline constexpr uint32_t kMemDataBytes = 512 * 1024;
inline constexpr uint32_t kMemBd = 0xA0000;              // DMA_BD0_0, 0x20 per BD, 8 words
inline constexpr uint32_t kMemDmaCtrl = 0xA0600;         // DMA_S2MM_0_CTRL, 8 per channel
inline constexpr uint32_t kMemDmaStatus = 0xA0660;       // DMA_S2MM_STATUS_0
inline constexpr uint32_t kMemSwitch = 0xB0000;          // STREAM_SWITCH_MASTER_CONFIG_DMA0
inline constexpr uint32_t kMemLock = 0xC0000;            // LOCK0_VALUE, 0x10 per lock
inline constexpr uint32_t kMemModuleClock = 0xFFF00;     // MODULE_CLOCK_CONTROL (not written)
// ---- shim tile (XAIE2PGBL_NOC_MODULE_* and XAIE2PGBL_PL_MODULE_*) ----
inline constexpr uint32_t kShimLock = 0x14000;           // NOC LOCK0_VALUE
inline constexpr uint32_t kShimBd = 0x1D000;             // NOC DMA_BD0_0, 0x20 per BD, 8 words
inline constexpr uint32_t kShimDmaCtrl = 0x1D200;        // NOC DMA_S2MM_0_CTRL, 8 per channel
inline constexpr uint32_t kShimDmaStatus = 0x1D220;      // NOC DMA_S2MM_STATUS_0
inline constexpr uint32_t kShimMux = 0x1F000;            // NOC MUX_CONFIG
inline constexpr uint32_t kShimDemux = 0x1F004;          // NOC DEMUX_CONFIG
inline constexpr uint32_t kShimSwitch = 0x3F000;         // PL STREAM_SWITCH_MASTER_CONFIG_TILE_CTRL
inline constexpr uint32_t kShimModuleClock0 = 0xFFF00;   // PL MODULE_CLOCK_CONTROL_0 (not written)
inline constexpr uint32_t kShimColumnClock = 0xFFF20;    // PL COLUMN_CLOCK_CONTROL (not written)
inline constexpr uint32_t kShimColumnReset = 0xFFF28;    // PL COLUMN_RESET_CONTROL (not written)
// ---- DMA channel control / start queue fields (same in all three modules) ----
inline constexpr uint32_t kDmaCtrlReset = 1u << 1;            // ..._CTRL_RESET (core, mem tile)
inline constexpr uint32_t kDmaCtrlControllerId = 0xFF00;      // ..._CTRL_CONTROLLER_ID
inline constexpr uint32_t kDmaQueueToken = 1u << 31;          // ENABLE_TOKEN_ISSUE
inline constexpr uint32_t kDmaQueueRepeatShift = 16;          // REPEAT_COUNT, 8 bits, count - 1
// ---- stream switch (same layout in all three switches) ----
inline constexpr uint32_t kSsSlaveConfig = 0x100; // slave config block, 4 per port
inline constexpr uint32_t kSsSlaveSlot = 0x200;   // slot block, 0x10 per port, 4 per slot
inline constexpr uint32_t kSsEnable = 1u << 31;   // MASTER_ENABLE / SLAVE_ENABLE
inline constexpr uint32_t kSsPacket = 1u << 30;   // PACKET_ENABLE
inline constexpr uint32_t kSsDropHeader = 1u << 7;
}  // namespace reg

// Per-kind resource counts ([aie-rt] xaie2pgbl_reginit.c NumBds / NumLocks /
// channel counts).
struct TileLimits {
  uint8_t bds, locks, channels;  // channels per direction
  uint32_t bd_base, bd_words, ctrl_base, lock_base, switch_base, mem_bytes;
};
constexpr TileLimits limits(TileKind k) {
  switch (k) {
    case TileKind::Core:
      return {16, 16, 2, reg::kCoreBd, 6, reg::kCoreDmaCtrl, reg::kCoreLock, reg::kCoreSwitch,
              reg::kCoreDataBytes};
    case TileKind::Mem:
      return {48, 64, 6, reg::kMemBd, 8, reg::kMemDmaCtrl, reg::kMemLock, reg::kMemSwitch,
              reg::kMemDataBytes};
    default:
      return {16, 16, 2, reg::kShimBd, 8, reg::kShimDmaCtrl, reg::kShimLock, reg::kShimSwitch, 0};
  }
}

enum class Dir : uint8_t { S2MM = 0, MM2S = 1 };  // values as in the TXN sync op

// Offsets within a tile.
uint32_t bd_offset(TileKind k, unsigned bd);
uint32_t dma_ctrl_offset(TileKind k, Dir d, unsigned ch);
inline uint32_t dma_queue_offset(TileKind k, Dir d, unsigned ch) {
  return dma_ctrl_offset(k, d, ch) + 4;
}
uint32_t lock_offset(TileKind k, unsigned lock);
uint32_t dma_queue_word(TileKind k, unsigned start_bd, unsigned repeat, bool token);

// ---- stream switch ports ----
// Order is aie-rt's StrmSwPortType; physical index = group first + number.
enum class PortKind : uint8_t { Core, Dma, Ctrl, Fifo, South, West, North, East, Trace };
struct Port {
  PortKind kind = PortKind::Core;
  uint8_t n = 0;
  friend bool operator==(Port a, Port b) { return a.kind == b.kind && a.n == b.n; }
};
const char* port_kind_name(PortKind k);
std::string port_name(Port p);

// Number of ports of a kind on a switch (0 = absent) and the physical index.
unsigned port_count(TileKind k, PortKind p, bool master);
int port_index(TileKind k, Port p, bool master);            // -1 if absent
bool port_from_index(TileKind k, unsigned index, bool master, Port* out);
unsigned port_total(TileKind k, bool master);

uint32_t ss_master_offset(TileKind k, Port master);
uint32_t ss_slave_offset(TileKind k, Port slave);
uint32_t ss_slot_offset(TileKind k, Port slave, unsigned slot);

// Whether a switch can connect `slave` (input) to `master` (output)
// ([aie-rt] _XAieMl_{AieTile,MemTile,ShimTile}_StrmSwCheckPortValidity).
bool connection_legal(TileKind k, Port slave, Port master);

// The slave port a master port of `t` drives on the neighbouring tile (inter-
// tile wiring: North n <-> South n one row up, East n <-> West n one column
// right). False for ports that leave the array or end in the tile.
bool neighbour(Tile t, Port master, Tile* nt, Port* nslave);

// Shim DMA <-> switch wiring through the NoC mux/demux ([aie-rt]
// NOC_MODULE_MUX_CONFIG SOUTH3/SOUTH7 feed MM2S 0/1 into the switch's south
// slaves 3/7; DEMUX_CONFIG SOUTH2/SOUTH3 take south masters 2/3 to S2MM 0/1).
// Returns the switch port and the (register offset, mask, value) selecting DMA.
struct ShimMux {
  Port port;
  uint32_t offset, mask, value;
};
ShimMux shim_dma_mux(Dir d, unsigned ch);

// Register name for listings ("core.CORE_CONTROL", "mem.BD3[2]", ...); empty
// when the offset is not one this model knows.
std::string reg_name(TileKind k, uint32_t off);
// Explanation of a 32-bit value written to a known register; empty if none.
std::string reg_value_text(TileKind k, uint32_t off, uint32_t value);
// True when (off, value) only uses fields this model defines for the register.
bool reg_value_known(TileKind k, uint32_t off, uint32_t value);

}  // namespace strix::npu::aie
