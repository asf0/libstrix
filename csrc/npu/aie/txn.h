// SPDX-License-Identifier: GPL-3.0-only
// Runtime transaction stream ("npu insts", firmware TXN v0.1): the buffer an
// ERT_START_CU command points at. The firmware executes the ops in order
// against the array and patches host buffer addresses into shim DMA BDs.
//
// Format sources (reference only):
//  Xilinx/mlir-aie include/aie/Runtime/TxnEncoding.h (Apache-2.0 WITH
//    LLVM-exception): header and op word layouts, opcode values.
//  Xilinx/aie-rt driver/src/common/xaie_txn.h (MIT): XAie_TxnHeader,
//    XAie_*Hdr structs, patch_op_t.
// Command side (drivers/accel/amdxdna/aie2_message.c, amdxdna_ctx.h): the
// ERT_START_CU payload is [u64 opcode = 3][u64 instruction buffer device
// address][u32 instruction bytes][u64 device address of argument 0..n]; the
// driver copies it into execute_buffer_req.payload (19 words). DDR_PATCH
// `arg_index` selects one of those argument addresses.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "device.h"

namespace strix::npu::aie {

inline constexpr uint32_t kTxnWrite = 0;
inline constexpr uint32_t kTxnBlockWrite = 1;
inline constexpr uint32_t kTxnMaskWrite = 3;
inline constexpr uint32_t kTxnMaskPoll = 4;
inline constexpr uint32_t kTxnTct = 0x80;       // wait for a DMA task-complete token
inline constexpr uint32_t kTxnDdrPatch = 0x81;  // add a host buffer address to a register
// The firmware translates the addresses of the first five buffer arguments
// (mlir-aie kNumFirmwareTranslatedArgs); a command carries at most five.
inline constexpr unsigned kTxnMaxArgs = 5;

struct TxnOp {
  enum Kind : uint8_t { Write, BlockWrite, MaskWrite, MaskPoll, Sync, DdrPatch } kind = Write;
  uint32_t addr = 0, value = 0, mask = 0;
  std::vector<uint32_t> data;          // BlockWrite
  uint8_t bw_col = 0, bw_row = 0;      // BlockWrite header tile field
  // Sync: the first channel and how many columns / rows of it to wait for.
  uint8_t col = 0, row = 0, dir = 0, channel = 0, ncol = 1, nrow = 1;
  // DdrPatch: register `addr` += address of argument `arg_index` + `arg_plus`.
  uint32_t arg_index = 0;
  uint64_t arg_plus = 0;
};

struct TxnHeader {
  uint8_t major = 0, minor = 1, dev_gen = kDevGenAie2p, rows = kRows, cols = kCols, mem_rows = kMemRows;
};

// Where a command's host buffer addresses enter the stream. All offsets are
// byte offsets into the stream; the host may rewrite the u64 at
// `plus_offset` (and the u32 at `length_offset`) to move a transfer inside
// its buffer without rebuilding the stream.
struct TxnPatch {
  uint32_t arg_index = 0;      // buffer argument of the command
  uint64_t arg_plus = 0;       // byte offset added to its address
  uint32_t reg_addr = 0;       // array address of the BD address-low word
  uint32_t op_offset = 0;      // the DDR_PATCH op
  uint32_t plus_offset = 0;    // its 64-bit arg_plus field
  uint32_t length_offset = 0;  // BD word 0 (length in 32-bit words) of the block write it patches; 0 if none
  uint32_t length_words = 0;   // that length
};

class TxnWriter {
 public:
  explicit TxnWriter(TxnHeader h = {}) : header_(h) {}
  void write(uint32_t addr, uint32_t value);
  void mask_write(uint32_t addr, uint32_t value, uint32_t mask);
  void mask_poll(uint32_t addr, uint32_t value, uint32_t mask);
  void block_write(uint32_t addr, std::span<const uint32_t> data);
  void sync(Tile first, Dir dir, unsigned channel, unsigned ncol = 1, unsigned nrow = 1);
  void ddr_patch(uint32_t addr, uint32_t arg_index, uint64_t arg_plus);
  void append(const TxnOp& op);  // verbatim
  size_t ops() const { return nops_; }
  size_t byte_size() const { return 16 + 4 * words_.size(); }  // offset of the next op
  std::vector<uint8_t> bytes() const;

 private:
  TxnHeader header_;
  std::vector<uint32_t> words_;
  size_t nops_ = 0;
};

// Strict parse: sizes, op count and every reserved word are checked; an
// unknown opcode is an error.
bool txn_parse(std::span<const uint8_t> bytes, TxnHeader* header, std::vector<TxnOp>* ops, std::string* err);
std::vector<uint8_t> txn_encode(const TxnHeader& header, const std::vector<TxnOp>& ops);
// The patch table of a stream (every DDR_PATCH, paired with the block write
// that precedes it when that one writes the BD the patch targets).
bool txn_patches(std::span<const uint8_t> bytes, std::vector<TxnPatch>* out, std::string* err);

}  // namespace strix::npu::aie
