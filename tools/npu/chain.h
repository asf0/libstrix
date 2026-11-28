// SPDX-License-Identifier: GPL-3.0-only
// Host side of the chain GEMM for the tools (npu-gemm): the
// program (built from csrc/npu/gemm, or loaded from a provider directory), the
// test data, the CPU reference (int16 with the shift, and the bf16 epilogue)
// and the fake driver's model of a command.
//
// The definitions of the layouts are gemm::pack_a / pack_b / c_index; the
// runtime's packers (csrc/npu/pack.h) are used where they apply (K 2560, all
// eight columns) so that the bring-up exercises what serving runs.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "gemm/gemm_design.h"
#include "pack.h"
#include "program.h"
#include "sim.h"

namespace npu_tools {

namespace npu = strix::npu;
namespace gemm = strix::npu::gemm;

struct ChainProgram {
  gemm::Shape shape;    // rows, k, shift, pitch, cols
  unsigned panels = 1;  // pitch = panels * panel_n
  std::vector<std::uint8_t> pdi, lean, full;
  // Memory read-back (gemm::add_dump): the tiles and the dump command's stream.
  std::vector<strix::npu::aie::Tile> dump_tiles;
  std::vector<std::uint8_t> dump;
  std::string source;   // where it came from, for the log
  std::uint64_t a_bytes() const { return shape.a_bytes(); }
  std::uint64_t b_bytes() const { return shape.b_bytes(); }
  std::uint64_t c_span() const { return shape.c_bytes(); }  // bytes one command addresses
  std::uint64_t c_arena() const { return std::uint64_t{shape.rows} * shape.pitch * 2; }
  std::uint64_t c_offset(unsigned panel) const { return std::uint64_t{panel} * shape.panel_n() * 2; }
};

// The core ELFs: `dir`, else $STRIX_NPU_CHAIN_ELF_DIR, else the ones embedded at
// build time. Throws Fatal(kUsage) when there are none.
gemm::Elfs find_chain_elfs(const std::optional<std::string>& dir, std::string* source);
// Throws Fatal(kUsage) when the shape is not buildable.
// With `dump_tiles`, the program also carries the memory read-back of those
// tiles (gemm::add_dump; a slice of at most 4 columns).
ChainProgram build_chain_program(const gemm::Shape& s, unsigned panels, const gemm::Elfs& elfs,
                                 const std::vector<strix::npu::aie::Tile>& dump_tiles = {});
// A chain program of csrc/npu/provider.h's directory layout (K 2560, 8 columns).
ChainProgram load_chain_program(const std::string& dir, npu::Shape shape, std::uint32_t rows);
// Writes it in that layout: <dir>/<shape>/<rows>/{pdi.bin, txn.bin, txn_lean.bin, program.txt}.
void save_chain_program(const ChainProgram& p, const std::string& dir, npu::Shape shape);

// Byte offset of A[r][k] / of B[kk][n] (panel column n) in the arguments
// (gemm::pack_a / pack_b inverted; any K and column count).
std::uint64_t chain_a_index(const gemm::Shape& s, std::uint32_t r, std::uint32_t k);
std::uint64_t chain_b_index(const gemm::Shape& s, std::uint32_t kk, std::uint32_t n);

struct ChainData {
  std::uint32_t rows = 0, k = 0;
  std::vector<std::int8_t> a;      // [rows][k] codes; rows past the live ones are zero
  std::vector<float> a_scale;      // [rows], 0 for zero rows
  std::size_t n_live = 0;
  std::vector<std::int8_t> w;      // [n_live][k] codes, one row per output column
  std::vector<float> b_scale;      // [n_live]
};
// Random activations (one row zero, varying gains), quantized per row with
// scale absmax / 127, and random weights quantized per column (pack.h's
// quantize_row).
ChainData make_chain_data(std::uint32_t rows, std::uint32_t live_rows, std::size_t n_live, std::uint32_t k,
                          std::uint64_t seed);
// The largest |sum| over all rows and live columns: exact when it is cheap,
// else the Cauchy-Schwarz bound max ||a_r|| * max ||w_n|| (`exact` says which).
std::uint64_t chain_max_abs(const ChainData& d, bool* exact);

// The int32 sums of rows `rows` for the panel's output columns [col0, col0 +
// ncols) (columns past n_live are 0): out[i * ncols + n]. Multi-threaded.
void chain_sums(const ChainData& d, std::span<const std::uint32_t> rows, std::size_t col0, std::size_t ncols,
                std::int32_t* out);

// The A and B arguments.
std::vector<std::uint8_t> chain_pack_a(const gemm::Shape& s, const ChainData& d);
std::vector<std::uint8_t> chain_pack_b(const gemm::Shape& s, const ChainData& d, unsigned panel);

// The fake driver's model of a command of this program: reads the A and B
// arguments back through chain_a_index / chain_b_index and writes the exact
// int16 result (array = false), or runs the array model on them (array =
// true; slow, small shapes only; the model keeps its state between commands).
SimSys::Model chain_sim_model(const gemm::Shape& s, bool array);

// The array model's time of one command in timing mode (the second command,
// which starts from where the first left the array, as a lean one does).
double chain_model_us(const gemm::Shape& s, std::uint64_t* cycles = nullptr);

}  // namespace npu_tools
