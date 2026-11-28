// SPDX-License-Identifier: GPL-3.0-only
#include "txn.h"

#include <cstring>

namespace strix::npu::aie {

namespace {
bool fail(std::string* err, const std::string& m) {
  if (err) *err = m;
  return false;
}
}  // namespace

// WRITE: [op, 0, addr, 0, value, 24]   (XAie_Write32Hdr: u64 RegOff, Value, Size)
void TxnWriter::write(uint32_t addr, uint32_t value) {
  words_.insert(words_.end(), {kTxnWrite, 0u, addr, 0u, value, 24u});
  nops_++;
}
// MASKWRITE / MASKPOLL: [op, 0, addr, 0, value, mask, 28]
void TxnWriter::mask_write(uint32_t addr, uint32_t value, uint32_t mask) {
  words_.insert(words_.end(), {kTxnMaskWrite, 0u, addr, 0u, value, mask, 28u});
  nops_++;
}
void TxnWriter::mask_poll(uint32_t addr, uint32_t value, uint32_t mask) {
  words_.insert(words_.end(), {kTxnMaskPoll, 0u, addr, 0u, value, mask, 28u});
  nops_++;
}
// BLOCKWRITE: [op | col << 8 | row << 16, col | row << 8, addr, 16 + 4n, data...]
// (XAie_BlockWrite32Hdr has the tile both in the op header bytes, left zero
// by mlir-aie, and in a col/row word; the address carries it a third time.)
void TxnWriter::block_write(uint32_t addr, std::span<const uint32_t> data) {
  Tile t = addr_tile(addr);
  words_.insert(words_.end(), {kTxnBlockWrite, uint32_t(t.col) | uint32_t(t.row) << 8, addr,
                               uint32_t(16 + 4 * data.size())});
  words_.insert(words_.end(), data.begin(), data.end());
  nops_++;
}
// TCT: [op, 16, dir | row << 8 | col << 16, nrow << 8 | ncol << 16 | channel << 24]
void TxnWriter::sync(Tile first, Dir dir, unsigned channel, unsigned ncol, unsigned nrow) {
  words_.insert(words_.end(), {kTxnTct, 16u, uint32_t(dir) | uint32_t(first.row) << 8 | uint32_t(first.col) << 16,
                               uint32_t(nrow & 0xff) << 8 | uint32_t(ncol & 0xff) << 16 | uint32_t(channel) << 24});
  nops_++;
}
// DDR_PATCH: [op, 48, 0, 0, 0, 0, addr, 0, arg, 0, plus_lo, plus_hi]
// (XAie_CustomOpHdr + patch_op_t {action, u64 regaddr, u64 argidx, u64 argplus})
void TxnWriter::ddr_patch(uint32_t addr, uint32_t arg_index, uint64_t arg_plus) {
  words_.insert(words_.end(), {kTxnDdrPatch, 48u, 0u, 0u, 0u, 0u, addr, 0u, arg_index, 0u, uint32_t(arg_plus),
                               uint32_t(arg_plus >> 32)});
  nops_++;
}
void TxnWriter::append(const TxnOp& op) {
  switch (op.kind) {
    case TxnOp::Write: write(op.addr, op.value); break;
    case TxnOp::MaskWrite: mask_write(op.addr, op.value, op.mask); break;
    case TxnOp::MaskPoll: mask_poll(op.addr, op.value, op.mask); break;
    case TxnOp::BlockWrite:
      block_write(op.addr, op.data);
      words_[words_.size() - op.data.size() - 3] = uint32_t(op.bw_col) | uint32_t(op.bw_row) << 8;
      break;
    case TxnOp::Sync: sync(Tile{op.col, op.row}, Dir(op.dir), op.channel, op.ncol, op.nrow); break;
    case TxnOp::DdrPatch: ddr_patch(op.addr, op.arg_index, op.arg_plus); break;
  }
}
std::vector<uint8_t> TxnWriter::bytes() const {
  // XAie_TxnHeader: major, minor, dev_gen, rows, cols, mem rows, u16 pad, u32 ops, u32 bytes.
  std::vector<uint8_t> out(byte_size(), 0);
  const uint8_t h[8] = {header_.major, header_.minor, header_.dev_gen, header_.rows, header_.cols, header_.mem_rows, 0, 0};
  std::memcpy(out.data(), h, 8);
  uint32_t n = uint32_t(nops_), size = uint32_t(out.size());
  std::memcpy(out.data() + 8, &n, 4);
  std::memcpy(out.data() + 12, &size, 4);
  if (!words_.empty()) std::memcpy(out.data() + 16, words_.data(), 4 * words_.size());
  return out;
}

namespace {
// One op at word `i`; returns its length in words, 0 on error.
size_t parse_op(std::span<const uint32_t> w, size_t i, TxnOp* op, std::string* err) {
  auto need = [&](size_t n) { return w.size() - i >= n; };
  uint32_t h = w[i];
  char m[96];
  switch (h) {
    case kTxnWrite:
      if (!need(6) || w[i + 1] || w[i + 3] || w[i + 5] != 24) break;
      op->kind = TxnOp::Write, op->addr = w[i + 2], op->value = w[i + 4];
      return 6;
    case kTxnMaskWrite:
    case kTxnMaskPoll:
      if (!need(7) || w[i + 1] || w[i + 3] || w[i + 6] != 28) break;
      op->kind = h == kTxnMaskWrite ? TxnOp::MaskWrite : TxnOp::MaskPoll;
      op->addr = w[i + 2], op->value = w[i + 4], op->mask = w[i + 5];
      return 7;
    case kTxnBlockWrite: {
      if (!need(4) || w[i + 3] < 16 || w[i + 3] % 4 || !need(w[i + 3] / 4) || (w[i + 1] >> 16)) break;
      size_t n = w[i + 3] / 4;
      op->kind = TxnOp::BlockWrite, op->addr = w[i + 2];
      op->bw_col = uint8_t(w[i + 1]), op->bw_row = uint8_t(w[i + 1] >> 8);
      op->data.assign(w.begin() + i + 4, w.begin() + i + n);
      return n;
    }
    case kTxnTct:
      if (!need(4) || w[i + 1] != 16 || (w[i + 2] >> 24) || (w[i + 3] & 0xff)) break;
      op->kind = TxnOp::Sync;
      op->dir = uint8_t(w[i + 2]), op->row = uint8_t(w[i + 2] >> 8), op->col = uint8_t(w[i + 2] >> 16);
      op->nrow = uint8_t(w[i + 3] >> 8), op->ncol = uint8_t(w[i + 3] >> 16), op->channel = uint8_t(w[i + 3] >> 24);
      if (op->dir > 1) break;
      return 4;
    case kTxnDdrPatch:
      if (!need(12) || w[i + 1] != 48 || w[i + 2] || w[i + 3] || w[i + 4] || w[i + 5] || w[i + 7] || w[i + 9]) break;
      op->kind = TxnOp::DdrPatch, op->addr = w[i + 6], op->arg_index = w[i + 8];
      op->arg_plus = uint64_t(w[i + 10]) | uint64_t(w[i + 11]) << 32;
      return 12;
    default:
      std::snprintf(m, sizeof m, "TXN: unknown opcode word 0x%08x at byte %zu", h, 16 + 4 * i);
      fail(err, m);
      return 0;
  }
  std::snprintf(m, sizeof m, "TXN: malformed op 0x%x at byte %zu", h, 16 + 4 * i);
  fail(err, m);
  return 0;
}

bool split(std::span<const uint8_t> bytes, TxnHeader* h, std::vector<uint32_t>* w, uint32_t* nops, std::string* err) {
  if (bytes.size() < 16 || bytes.size() % 4) return fail(err, "TXN: size is not a header plus 32-bit words");
  *h = TxnHeader{bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5]};
  if (bytes[6] || bytes[7]) return fail(err, "TXN: header padding is not zero");
  uint32_t size;
  std::memcpy(nops, bytes.data() + 8, 4);
  std::memcpy(&size, bytes.data() + 12, 4);
  if (size != bytes.size()) return fail(err, "TXN: header size does not match the buffer");
  w->resize(bytes.size() / 4 - 4);
  if (!w->empty()) std::memcpy(w->data(), bytes.data() + 16, 4 * w->size());
  return true;
}
}  // namespace

bool txn_parse(std::span<const uint8_t> bytes, TxnHeader* header, std::vector<TxnOp>* ops, std::string* err) {
  std::vector<uint32_t> w;
  uint32_t nops;
  ops->clear();
  if (!split(bytes, header, &w, &nops, err)) return false;
  for (size_t i = 0; i < w.size();) {
    TxnOp op;
    size_t n = parse_op(w, i, &op, err);
    if (!n) return false;
    ops->push_back(std::move(op));
    i += n;
  }
  if (ops->size() != nops) return fail(err, "TXN: header op count does not match the ops found");
  return true;
}

std::vector<uint8_t> txn_encode(const TxnHeader& header, const std::vector<TxnOp>& ops) {
  TxnWriter w(header);
  for (const TxnOp& op : ops) w.append(op);
  return w.bytes();
}

bool txn_patches(std::span<const uint8_t> bytes, std::vector<TxnPatch>* out, std::string* err) {
  std::vector<uint32_t> w;
  TxnHeader h;
  uint32_t nops;
  out->clear();
  if (!split(bytes, &h, &w, &nops, err)) return false;
  TxnOp prev;
  size_t prev_at = 0;
  for (size_t i = 0; i < w.size();) {
    TxnOp op;
    size_t n = parse_op(w, i, &op, err);
    if (!n) return false;
    if (op.kind == TxnOp::DdrPatch) {
      TxnPatch p;
      p.arg_index = op.arg_index, p.arg_plus = op.arg_plus, p.reg_addr = op.addr;
      p.op_offset = uint32_t(16 + 4 * i), p.plus_offset = p.op_offset + 40;
      if (prev.kind == TxnOp::BlockWrite && !prev.data.empty() && prev.addr + 4 == op.addr) {
        p.length_offset = uint32_t(16 + 4 * (prev_at + 4));
        p.length_words = prev.data[0];
      }
      out->push_back(p);
    }
    prev = std::move(op), prev_at = i;
    i += n;
  }
  return true;
}

}  // namespace strix::npu::aie
