// SPDX-License-Identifier: GPL-3.0-only
// A loadable NPU program, as data: what the runtime (runtime.h) needs to run
// one projection shape at one row count, and nothing about how it was generated.
// A ProgramProvider (provider.h) returns these; the runtime never looks inside
// the PDI or the transaction streams.
//
// The computation: C16[rows, pitch] = A[rows, 2560] x W^T for a layer's fused
// weight W [n_live <= pitch, 2560], int8 x int8 with exact int32 sums stored
// as int16 (`shift`). The output columns are cut into panels of 1200; one
// START_CU command runs one panel over all the rows, and a command chain runs
// a layer's panels in order. The programs are the whole-array GEMM of
// csrc/npu/gemm ("chain" programs): A holds codes only (gemm::pack_a), and the
// consumer applies the scales: bf16(C16 * 2^shift * a_scale[row] * b_scale[col]).
//
// Each command gets three buffer arguments, in this order (the transaction
// stream's buffer patches refer to them by index):
//   arg 0  A   the packed activations of all rows, written by the GPU
//   arg 1  B   one packed weight panel (pack.h), resident
//   arg 2  C   the output arena, row-major [rows, pitch] of int16 elements;
//              the argument address is the arena address plus c_offset[panel]
//              (= panel * panel_n * 2)
//
// Streams. `streams` is what a normal command runs. When `streams_lean` is set
// those streams assume the array state that loading the PDI or completing a
// command leaves (the "lean" stream: shim BDs, patches, per-command channel
// tasks, waits), and `recovery` holds the "full" streams, which first put every
// core, DMA channel, lock and BD back to the configured state; the runtime runs
// them for the first chain on a fresh context unless `lean_after_load`, and
// after a failed chain. Without `streams_lean`, `streams` re-initialise the
// array themselves and `recovery` is empty.
//
// The byte layouts of A, B and C: c_api.cpp's header comment.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strix::npu {

// Projection shapes. The values are the C ABI's shape ids.
enum class Shape : int {
  GdnIn = 0,  // GDN in_proj_qkvz + in_proj_ba: 16480 output columns used
  QsaIn = 1,  // QSA q/k/v + indexer:           13952 output columns used
};
inline constexpr std::size_t kShapes = 2;

// Program kind and C element type: one of each, kept as the C ABI's ids.
enum class ProgramKind : int {
  Chain = 1,  // the whole-array int8 GEMM of csrc/npu/gemm
};
enum class CType : int {
  Int16 = 1,  // C16: the consumer computes bf16(C16 * 2^shift * a_scale[row] * b_scale[col])
};

inline constexpr std::uint32_t kProgramK = 2560;            // default GEMM input width
inline constexpr std::uint32_t kMinChainK = 1536;           // smallest K the chain array supports (24 chunks)
inline constexpr std::uint32_t kMaxChainK = 3200;           // largest K fitting two column tiles in a mem tile
inline constexpr std::uint32_t kChainPanelN = 1200;         // 15 column tiles of 80
inline constexpr std::uint32_t kChainRows = 16;             // row granularity (two bands of 8)
inline constexpr std::uint32_t kChainKc = kProgramK / 64;   // default K chunks: 40
inline constexpr std::uint32_t kChainAStepBytes = 12288;    // A bytes per step (both bands)
inline constexpr std::uint64_t kChainBPanelBytes = 15ull * kProgramK * 80;  // 3,072,000 at K = 2560
constexpr bool valid_chain_k(std::uint32_t k) {
  return k >= kMinChainK && k <= kMaxChainK && k % 128 == 0;
}
constexpr std::uint32_t chain_kc(std::uint32_t k = kProgramK) { return k / 64; }
constexpr std::uint64_t chain_b_panel_bytes(std::uint32_t k = kProgramK) {
  return 15ull * k * 80;
}
// Steps of a chain command: G = rows / 16 row groups per worker, 12 slots,
// slot j starting at step 2 * floor(j * kc / 24) of each kc-step pass.
constexpr std::uint32_t chain_steps(std::uint32_t rows, std::uint32_t k = kProgramK) {
  const std::uint32_t kc = chain_kc(k);
  const std::uint32_t last = rows / kChainRows - 1;
  return kc * (last / 12) + 2 * ((last % 12) * kc / 24) + kc;
}
constexpr std::uint64_t chain_a_bytes(std::uint32_t rows, std::uint32_t k = kProgramK) {
  return std::uint64_t{chain_steps(rows, k)} * kChainAStepBytes;
}

// Panels of a shape: 14 / 12 (pitch 16800 / 14400).
constexpr std::uint32_t shape_panels(Shape s) { return s == Shape::GdnIn ? 14 : 12; }
constexpr std::uint32_t shape_pitch(Shape s) { return shape_panels(s) * kChainPanelN; }
constexpr std::size_t shape_index(Shape s) { return static_cast<std::size_t>(s); }
constexpr const char* shape_name(Shape s) { return s == Shape::GdnIn ? "gdn_in" : "qsa_in"; }
// `rows` rounded up to whole 16-row groups.
constexpr std::uint32_t padded_rows(std::uint32_t rows) {
  return (rows + kChainRows - 1) / kChainRows * kChainRows;
}

struct Program {
  // ---- What it computes ----
  ProgramKind kind = ProgramKind::Chain;
  Shape shape = Shape::GdnIn;
  // Rows it processes: a multiple of `row_granularity`. Rows the caller does
  // not need must still be packed in A (as zero codes).
  std::uint32_t rows = 0;
  std::uint32_t row_granularity = kChainRows;
  // GEMM inputs per row.
  std::uint32_t k = kProgramK;
  // Output columns written by one command.
  std::uint32_t panel_n = kChainPanelN;
  // Elements per row of the C arena (2 bytes each): panels * panel_n.
  std::uint32_t pitch = 0;
  // Commands of a full chain.
  std::uint32_t panels = 0;
  // What C holds; `shift` is the power of two C16 is scaled down by.
  CType c_type = CType::Int16;
  std::uint32_t shift = 0;

  // ---- Hardware context ----
  // AIE tiles asked of the driver (columns x core rows; 32 = the whole array).
  std::uint32_t num_tiles = 32;
  // amdxdna_drm_create_hwctx.max_opc.
  std::uint32_t max_opc = 1;
  // The array configuration, loaded as CU 0 by CONFIG_HWCTX. Programs with the
  // same PDI bytes share one hardware context.
  std::vector<std::uint8_t> pdi;

  // ---- Commands ----
  // Transaction streams of normal commands: one for every panel, or one per
  // panel (index = panel).
  std::vector<std::vector<std::uint8_t>> streams;
  // See the header comment: lean normal streams, their full counterparts.
  bool streams_lean = false;
  bool lean_after_load = false;
  std::vector<std::vector<std::uint8_t>> recovery;
  // Bytes of arg 0 the program reads: chain_a_bytes(rows).
  std::uint64_t a_bytes = 0;
  // Bytes of arg 1: exactly one packed B panel (pack.h).
  std::uint64_t b_bytes = 0;
  // Bytes of the whole C arena: rows * pitch * 2.
  std::uint64_t c_bytes = 0;
  // Byte offset of each panel's arg 2 inside the C arena: panel * panel_n * 2.
  std::vector<std::uint64_t> c_offset;
  // Bytes the program addresses from its arg 2: the last row's panel columns end
  // at ((rows - 1) * pitch + panel_n) * 2. c_offset[p] + c_span <= c_bytes.
  std::uint64_t c_span = 0;

  const std::vector<std::uint8_t>& stream(std::size_t panel) const {
    return streams.size() == 1 ? streams[0] : streams[panel];
  }
  // What a command after a failure (or the first on a fresh context, see
  // above) runs.
  const std::vector<std::uint8_t>& recovery_stream(std::size_t panel) const {
    if (recovery.empty()) return stream(panel);
    return recovery.size() == 1 ? recovery[0] : recovery[panel];
  }
};

}  // namespace strix::npu
