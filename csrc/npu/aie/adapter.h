// SPDX-License-Identifier: GPL-3.0-only
// Hands a built design to the runtime: fills the data-only strix::npu::Program
// (../program.h) from an aie::Program.
#pragma once

#include <string>

#include "../program.h"
#include "design.h"

namespace strix::npu::aie {

// The runtime's command arguments: 0 = A in, 1 = B in, 2 = C out (one command
// per output panel). Throws Error when the design takes anything else.
inline void check_runtime_args(const Program& p, const char* who) {
  if (p.args.size() != 3 || p.args[0].kind != ArgKind::In || p.args[1].kind != ArgKind::In ||
      p.args[2].kind != ArgKind::Out)
    throw Error(std::string(who) + ": the design does not take (A in, B in, C out)");
}

// For a chain design (csrc/npu/gemm: 1200-column panels, int16 C, the
// shift baked into the PDI): normal commands run the lean stream, which is
// valid right after the PDI loads and after every completed command; the full
// stream is the recovery stream. Throws Error when the arguments are not the
// chain geometry's (program.h) for `rows`.
inline strix::npu::Program to_runtime_chain_program(const Program& p, strix::npu::Shape shape, std::uint32_t rows,
                                                    std::uint32_t shift,
                                                    std::uint32_t k = strix::npu::kProgramK) {
  namespace rt = strix::npu;
  check_runtime_args(p, "to_runtime_chain_program");
  rt::Program r;
  r.kind = rt::ProgramKind::Chain;
  r.shape = shape;
  r.rows = rows;
  r.row_granularity = rt::kChainRows;
  r.k = k;
  r.panel_n = rt::kChainPanelN;
  r.pitch = rt::shape_pitch(shape);
  r.panels = rt::shape_panels(shape);
  r.c_type = rt::CType::Int16;
  r.shift = shift;
  r.num_tiles = std::uint32_t(p.cols) * (kRows - kFirstCoreRow);
  r.pdi = p.pdi;
  r.streams = {p.txn_lean};
  r.recovery = {p.txn_full};
  r.streams_lean = true;
  r.lean_after_load = true;
  r.a_bytes = p.args[0].bytes;
  r.b_bytes = p.args[1].bytes;
  r.c_bytes = std::uint64_t(rows) * r.pitch * 2;
  r.c_span = rows ? (std::uint64_t{rows - 1} * r.pitch + r.panel_n) * 2 : 0;
  for (std::uint32_t i = 0; i < r.panels; i++) r.c_offset.push_back(std::uint64_t(i) * r.panel_n * 2);
  if (rows == 0 || rows % rt::kChainRows || !rt::valid_chain_k(k) || r.a_bytes != rt::chain_a_bytes(rows, k) ||
      r.b_bytes != rt::chain_b_panel_bytes(k) || p.args[2].bytes != r.c_span)
    throw Error("to_runtime_chain_program: the arguments are not the chain geometry of " + std::to_string(rows) +
                " rows (K=" + std::to_string(k) + ")");
  return r;
}

}  // namespace strix::npu::aie
