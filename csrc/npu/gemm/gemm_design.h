// SPDX-License-Identifier: GPL-3.0-only
// The whole-array int8 GEMM ("chain" design): which tile does what, the
// buffer descriptors, locks, routes and per-command transfers, the host
// buffer layouts, and the aie::Program built from them.
//
//   C16[rows, 1200] = srs(A[rows, K] x B[K, 1200], shift)       per command
//
// A and B are int8, the sums are int32 in the cores, and what leaves is
// int16: (sum + 2^(shift-1)) >> shift, saturated. One command is one panel
// of 1200 output columns over all the rows; a layer is a chain of commands
// that differ only in their B and C buffers.
//
// Array (8 columns, compute rows 2..5; band 0 = rows 5 and 4, band 1 = rows
// 3 and 2; each band works on its own half of the rows):
//
//   row 5 / 3   A store   headw    member   ...  member   tail     "top chain"
//   row 4 / 2   headn     member   member   ...  member   tail     "bottom chain"
//   column      0         1        2             6        7
//
//  - 30 workers (kernels/gemm_chain_*.S), each 8 x 80 outputs per slot and 12
//    slots: 512 multiply-accumulates per cycle while it has operands.
//  - A reaches a band once: the two shim streams of the band fill the A store
//    tile (0, 5) or (0, 3), whose core does not run. The top chain's head
//    reads it as its west neighbour's memory, the bottom chain's head as its
//    north neighbour's, one step later, and both pass every block down their
//    row through the 512-bit cascade.
//  - B is resident in the mem tiles for the command: mem tile c holds the two
//    column tiles of its column (the top row's and the bottom row's), each
//    replayed over two streams to the band 0 and the band 1 worker.
//  - Output: 1280 B per worker and finished row group, joined per column in
//    the mem tile into two streams (top rows, bottom rows) to the shim.
//  - BD addressing everywhere: address = sum over dimensions of index * step
//    (mlir-aie's dma_bd documentation); iteration adds
//    ((current + run) % wrap) * step.
//
// model/array_model.h executes this configuration cycle by cycle. Shape::cols
// below 8 builds the same design on columns 0..cols-1 only (a bring-up slice);
// the numbers in this comment are for the whole array.
//
// Column tile ct covers output columns [80 * ct, 80 * ct + 80):
//   ct = 2 * col - 1  workers (col, 5) and (col, 3), col >= 1
//   ct = 2 * col      workers (col, 4) and (col, 2)
//
// Host buffers (the three arguments of a command):
//   arg 0  A  In   a_bytes(): four streams of steps * 3072 B, in the order
//                  band 0 channel 0, band 0 channel 1, band 1 channel 0,
//                  band 1 channel 1. pack_a() is the definition.
//   arg 1  B  In   b_bytes(): per column 0..cols-1, per K chunk, the 5120 B core
//                  images of its column tiles (top row's first; column 0 has
//                  only the bottom one). pack_b() is the definition.
//   arg 2  C  Out  int16. Row-major (default): `pitch` elements per row, the
//                  command writes columns [0, 1200) of every row, so
//                  c_bytes() = ((rows - 1) * pitch + 1200) * 2 and a layer's
//                  panel p is the arena address + p * 2400; the workers' output
//                  DMA turns the core's block-major staging area into rows and
//                  the shim scatters 160-byte row pieces with the pitch.
//                  Block-major (c_row_major = false): rows * 2400 bytes per
//                  panel, per column tile ct, per row group pair e, band 0's
//                  8x80 block then band 1's, each as 10 blocks of 8x8 int16
//                  row-major; every shim write is a contiguous 64-byte-aligned
//                  strip. c_index() is the definition of both.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "../aie/design.h"

namespace strix::npu::gemm {

inline constexpr unsigned kTn = 80;            // columns of a worker
inline constexpr unsigned kSlots = 12;         // row groups in flight per worker
inline constexpr unsigned kGroupRows = 8;
inline constexpr unsigned kChunkK = 64;
inline constexpr unsigned kArrayCols = 8;       // aie::kCols
inline constexpr unsigned kColTiles = 15;
inline constexpr unsigned kPanelN = kColTiles * kTn;  // 1200
inline constexpr unsigned kBands = 2;
inline constexpr unsigned kWorkers = 30;
inline constexpr unsigned kBChunkBytes = kChunkK * kTn;             // 5120
inline constexpr unsigned kAStepBytes = kSlots * kGroupRows * kChunkK;  // 6144
inline constexpr unsigned kOutBytes = kGroupRows * kTn * 2;         // 1280

enum class Role : uint8_t { None, Store, HeadW, HeadN, Member, Tail };
const char* role_name(Role r);
// Role of a compute tile in a design of `cols` columns, its band (0: rows 5,
// 4; 1: rows 3, 2), whether it is in the band's top chain, and its column
// tile (workers only).
Role tile_role(aie::Tile t, unsigned cols = kArrayCols);
constexpr unsigned tile_band(aie::Tile t) { return t.row >= 4 ? 0 : 1; }
constexpr bool tile_top(aie::Tile t) { return t.row == 5 || t.row == 3; }
constexpr unsigned tile_col_tile(aie::Tile t) { return tile_top(t) ? 2u * t.col - 1 : 2u * t.col; }
// Step, within the kc steps of a table pass, in which slot j starts a row group.
constexpr unsigned slot_offset(unsigned j, unsigned kc) { return 2 * (j * kc / 24); }

struct Shape {
  uint32_t rows = 0;   // a multiple of 16
  uint32_t k = 2560;   // a multiple of 128, 512..3200 (the mem tiles hold two column tiles of B each)
  uint32_t shift = 0;  // 0..31
  uint32_t pitch = kPanelN;  // row-major C: int16 elements per row, even, >= panel_n()
  bool c_row_major = true;   // false: block-major C (see the header comment)
  // Array columns used, from column 0: 8 is the whole array; 4..7 is a slice
  // for bring-up (the same roles: column 0 holds the A stores and the bottom
  // heads, column cols-1 the tails; 2 * cols - 1 column tiles). The slice
  // still runs in an 8-column hardware context; the other columns stay idle.
  uint32_t cols = kArrayCols;
  // Derived.
  uint32_t col_tiles() const { return 2 * cols - 1; }
  uint32_t panel_n() const { return kTn * col_tiles(); }  // output columns of a command (1200 at 8 columns)
  uint32_t workers() const { return 2 * col_tiles(); }
  uint32_t kc() const { return k / kChunkK; }
  uint32_t groups() const { return rows / (kGroupRows * kBands); }  // row groups per worker
  uint32_t steps() const;                                           // K chunks a worker runs per command
  uint64_t a_bytes() const { return uint64_t(steps()) * kAStepBytes * kBands; }
  uint64_t b_bytes() const { return uint64_t(col_tiles()) * k * kTn; }
  uint64_t c_bytes() const {
    return c_row_major ? (uint64_t(rows - 1) * pitch + panel_n()) * 2 : uint64_t(rows) * panel_n() * 2;
  }
  // Throws aie::Error naming the first violated rule.
  void check() const;
};

// The array's int32 -> int16 conversion (vst.srs.2x, round half up, saturate):
// (sum + 2^(shift-1)) >> shift, clamped to [-32768, 32767].
constexpr int16_t srs16(int64_t sum, unsigned shift) {
  const int64_t v = (sum + ((int64_t(1) << shift) >> 1)) >> shift;
  return int16_t(v < -32768 ? -32768 : v > 32767 ? 32767 : v);
}
// The smallest shift (0..31) at which no sum with |sum| <= max_abs saturates.
unsigned shift_for(uint64_t max_abs);

// Row group pair e (rows 16 * e .. 16 * e + 15: band 0 the first 8, band 1
// the others) is the e-th group a worker finishes: generation e / 12, slot
// e % 12. In step n slot j works on the group of generation (n - offset_j) / kc
// when n >= offset_j and that group exists, with K chunk n % kc.
// Returns the pair index, or -1 when the slot is idle in that step.
int64_t slot_group(const Shape& s, uint32_t step, unsigned slot);

// Byte index into C of the int16 for (row, column), column < s.panel_n().
uint64_t c_index(const Shape& s, uint32_t row, uint32_t col);

// Reference packers (the GPU does A and C; B is packed once per layer).
// a: [rows][k] int8 row-major -> the A argument (every byte is written; the
// bytes of idle slots are zero, but their value does not matter).
void pack_a(const Shape& s, const int8_t* a, uint8_t* out);
// b: [k][N] int8, N = s.panel_n() (b[kk * N + n] multiplies A[.][kk] into
// column n) -> the B argument.
void pack_b(const Shape& s, const int8_t* b, uint8_t* out);
// The C argument -> [rows][N] int16 row-major.
void unpack_c(const Shape& s, const uint8_t* c, int16_t* out);
// What the array computes, from the unpacked operands.
void reference(const Shape& s, const int8_t* a, const int8_t* b, int16_t* out);

// The split buffer descriptor of the A and B buffers: channel `channel` (0
// or 1) of a buffer of `bytes` at `addr` moves the 16-byte groups with
// (offset / 16) % 2 == channel (word w of its stream at 8 * (w / 4) + w % 4
// words past addr + 16 * channel).
aie::Bd split_bd(uint64_t addr, unsigned channel, uint32_t bytes);

// ---- the array configuration, as data ----
struct Channel {
  aie::Tile tile;
  aie::Dir dir = aie::Dir::S2MM;
  uint8_t ch = 0;
  friend bool operator==(const Channel&, const Channel&) = default;
};
struct LockInit {
  aie::Tile tile;
  unsigned id, value;
};
struct BdDef {
  aie::Tile tile;
  unsigned id;
  aie::Bd bd;
  bool per_command = false;  // written in txn streams instead of the PDI
};
struct Start {
  Channel channel;
  unsigned bd, repeat;
  bool per_command;  // queued by every command instead of once by the configuration
};
struct Net {         // one stream: an MM2S channel to one or more S2MM channels
  Channel source;
  std::vector<Channel> sinks;
};
struct Transfer {    // shim DMA transfer of a command
  Channel channel;
  unsigned bd_id, arg;
  aie::Bd bd;        // bd.addr = byte offset in the argument
  bool wait;
};
struct CoreDef {
  aie::Tile tile;
  Role role;
  std::vector<uint32_t> params;  // written at CHAIN_PARAM_OFFSET
  bool write_run_params = true;  // write steps & shift per command (rows/shift-independent PDI)
};
struct Array {
  Shape shape;
  // The command's buffer arguments in order (make_array: A in, B in, C out).
  std::vector<aie::ArgSpec> args;
  std::vector<CoreDef> cores;
  std::vector<LockInit> locks;
  std::vector<BdDef> bds;
  std::vector<Start> starts;
  std::vector<Net> nets;
  std::vector<Transfer> transfers;
  // Mem tile data memory map (byte offsets): B of the column's top and bottom
  // column tile, the four output buffers (by S2MM channel).
  uint32_t mem_b[2] = {0, 0};
  uint32_t mem_out[4] = {0, 0, 0, 0};
  // Shims whose completion-token route the PDI sets up although no transfer
  // of this array waits there (add_dump).
  std::vector<aie::Tile> token_shims;
};
Array make_array(const Shape& s);

// ---- bring-up diagnostic: reading back compute tile data memories ----
// After a command the cores wait for the next one, so their memories hold the
// command's final state: C slots (int32), the last two B chunks, the staging
// area; an A store holds the last three steps of A. A slice (Shape::cols <= 4)
// leaves the shims of columns 4..7 free; each of up to 8 compute tiles gets a
// stream from its unused MM2S 1 to S2MM (i % 2) of shim column 4 + i / 2.
inline constexpr uint32_t kDumpBytes = 0x10000;  // a compute tile's data memory
inline constexpr unsigned kDumpMax = 8;
// Adds the read-back's BDs (14 and 15 on MM2S 1: 32 KiB each, no locks) and
// streams to `a`, after the GEMM's (whose routes therefore do not change).
void add_dump(Array& a, std::span<const aie::Tile> tiles);
// The read-back command of an array extended by add_dump(): the same tiles,
// BDs, locks and streams, none of the GEMM's per-command work, a task on each
// tile's MM2S 1 and a waited shim transfer per tile into argument 2 ("D",
// tile i at i * kDumpBytes; arguments 0 and 1 are the GEMM's, unused). Run its
// lean stream after a GEMM command, on the PDI of the extended array.
Array dump_command(const Array& a, std::span<const aie::Tile> tiles);

// The four worker programs (ELF files of csrc/npu/kernels).
struct Elfs {
  std::vector<uint8_t> headw, headn, member, tail;
  const std::vector<uint8_t>& of(Role r) const;
};
// Reads gemm_chain_{headw,headn,member,tail}.elf from `dir`; throws aie::Error.
Elfs load_elfs(const std::string& dir);

// The design (routes included; throws aie::Error when a stream cannot be
// routed) and its program: the arguments of `a.args` (A in, B in, C out for
// make_array). Always an 8-column design. `elfs` may be empty for an array
// without cores (bringup.h).
aie::Design make_design(const Array& a, const Elfs& elfs);
aie::Program build_program(const Shape& s, const Elfs& elfs);
// Builds the exact same txn_lean bytes as make_design(make_array(s), elfs).build().txn_lean
// directly with aie::TxnWriter, without building a PDI, loading ELFs, or running the router.
// When `include_k_state` is false, omits K-only tables (TAB_CONV, TAB_INIT) and K-only
// mem-tile BDs (guarded, bd+1, fill 20..21) that already match the previous command's K.
std::vector<uint8_t> build_lean_stream(const Shape& s, bool include_k_state = true);

}  // namespace strix::npu::gemm
