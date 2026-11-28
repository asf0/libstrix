// SPDX-License-Identifier: GPL-3.0-only
#include "listing.h"

#include <cstdarg>
#include <cstdio>
#include <vector>

#include "cdo.h"
#include "device.h"
#include "dma.h"
#include "router.h"
#include "txn.h"

namespace strix::npu::aie {

namespace {
struct Out {
  std::string* text;
  ListStats* stats;
  size_t max_data;
  void line(const char* f, ...) __attribute__((format(printf, 2, 3))) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    *text += buf;
    *text += '\n';
  }
  // "c0r2 core.CORE_CONTROL" or "c0r2 +0x12345 ?" for an unknown offset.
  std::string where(uint32_t addr, bool count = true) {
    Tile t = addr_tile(addr);
    char buf[48];
    if (!tile_valid(t)) {
      if (count) stats->unknown_registers++;
      std::snprintf(buf, sizeof buf, "0x%08x ?", addr);
      return buf;
    }
    std::string n = reg_name(tile_kind(t), addr_offset(addr));
    if (n.empty()) {
      if (count) stats->unknown_registers++;
      std::snprintf(buf, sizeof buf, "+0x%05x ?", addr_offset(addr));
      n = buf;
    }
    return tile_name(t) + " " + n;
  }
  std::string value(uint32_t addr, uint32_t v, uint32_t mask = 0xFFFFFFFF) {
    Tile t = addr_tile(addr);
    if (!tile_valid(t) || reg_name(tile_kind(t), addr_offset(addr)).empty()) return "";
    TileKind k = tile_kind(t);
    std::string s = reg_value_text(k, addr_offset(addr), v);
    if (!reg_value_known(k, addr_offset(addr), v & mask)) {
      stats->undefined_fields++;
      s += s.empty() ? "UNDEFINED FIELD" : " UNDEFINED FIELD";
    }
    return s.empty() ? s : "  ; " + s;
  }
  void block(const char* op, uint32_t addr, std::span<const uint32_t> data) {
    Tile t = addr_tile(addr);
    TileKind k = tile_kind(t);
    uint32_t off = addr_offset(addr);
    TileLimits l = limits(k);
    line("%-10s %s  %zu words", op, where(addr).c_str(), data.size());
    bool is_bd = tile_valid(t) && off >= l.bd_base && off < l.bd_base + 0x20u * l.bds && (off - l.bd_base) % 0x20 == 0 &&
                 data.size() == l.bd_words;
    if (is_bd) {
      Bd bd;
      bool ok = decode_bd(k, data, &bd);
      if (!ok) stats->undefined_fields++;
      std::string w;
      char buf[16];
      for (uint32_t x : data) std::snprintf(buf, sizeof buf, " %08x", x), w += buf;
      line("             %s", w.c_str() + 1);
      line("             %s%s", bd_text(k, bd).c_str(), ok ? "" : " UNDEFINED FIELD");
      return;
    }
    // Every word of a block must land in a known register or memory.
    for (size_t i = 0; i < data.size(); i++)
      if (!tile_valid(t) || reg_name(k, off + 4 * uint32_t(i)).empty()) {
        stats->unknown_registers++;
        break;
      }
    std::string w;
    char buf[16];
    for (size_t i = 0; i < data.size() && i < max_data; i++) std::snprintf(buf, sizeof buf, " %08x", data[i]), w += buf;
    if (data.size() > max_data) w += " ...";
    if (!w.empty()) line("             %s", w.c_str() + 1);
  }
};
}  // namespace

bool list_pdi(std::span<const uint8_t> bytes, std::string* text, ListStats* stats, std::string* err, size_t max_data) {
  Pdi pdi;
  std::vector<CdoCmd> cmds;
  ListStats local;
  if (!stats) stats = &local;
  *stats = {};
  if (!pdi_parse(bytes, &pdi, err) || !cdo_parse(pdi.cdo, &cmds, err)) return false;
  Out o{text, stats, max_data};
  stats->words = bytes.size() / 4;
  // pdi_parse accounts for every header word and the padding, cdo_parse for
  // every CDO word (it fails on a length mismatch).
  stats->words_decoded = stats->words;
  o.line("PDI  %zu bytes  image '%s'  id_code 0x%08x  ext 0x%x  image_id 0x%08x  attrs 0x%08x", bytes.size(),
         pdi.image_name.c_str(), pdi.id_code, pdi.extended_id_code, pdi.image_id, pdi.partition_attributes);
  o.line("CDO  %zu words  %zu commands", pdi.cdo.size(), cmds.size());
  for (const CdoCmd& c : cmds) {
    stats->commands++;
    switch (c.kind) {
      case CdoCmd::Write:
        o.line("WRITE      %s = 0x%08x%s", o.where(c.addr).c_str(), c.value, o.value(c.addr, c.value).c_str());
        break;
      case CdoCmd::MaskWrite:
        o.line("MASKWRITE  %s mask 0x%08x = 0x%08x%s", o.where(c.addr).c_str(), c.mask, c.value,
               o.value(c.addr, c.value, c.mask).c_str());
        break;
      case CdoCmd::BlockWrite:
        if (c.addr_hi) stats->unknown_registers++;
        o.block("BLOCKWRITE", c.addr, c.data);
        break;
      case CdoCmd::Nop: {
        bool zero = true;
        for (uint32_t x : c.data) zero &= x == 0;
        if (!zero) stats->unknown_commands++;
        o.line("NOP        %zu words%s", c.data.size(), zero ? "" : "  NONZERO PADDING");
        break;
      }
      case CdoCmd::Other:
        stats->unknown_commands++;
        o.line("UNKNOWN    id 0x%x  %zu words", c.id, c.data.size());
        break;
    }
  }
  return true;
}

bool list_txn(std::span<const uint8_t> bytes, std::string* text, ListStats* stats, std::string* err, size_t max_data) {
  TxnHeader h;
  std::vector<TxnOp> ops;
  ListStats local;
  if (!stats) stats = &local;
  *stats = {};
  if (!txn_parse(bytes, &h, &ops, err)) return false;
  Out o{text, stats, max_data};
  stats->words = stats->words_decoded = bytes.size() / 4;  // txn_parse is strict about every word
  o.line("TXN  %zu bytes  v%u.%u  dev_gen %u  %u rows x %u cols  %u mem rows  %zu ops", bytes.size(), h.major, h.minor,
         h.dev_gen, h.rows, h.cols, h.mem_rows, ops.size());
  if (h.major != 0 || h.minor != 1 || h.dev_gen != kDevGenAie2p || h.rows != kRows || h.cols != kCols || h.mem_rows != kMemRows)
    stats->undefined_fields++, o.line("     HEADER IS NOT THE NPU2 ONE");
  for (const TxnOp& op : ops) {
    stats->commands++;
    switch (op.kind) {
      case TxnOp::Write:
        o.line("WRITE      %s = 0x%08x%s", o.where(op.addr).c_str(), op.value, o.value(op.addr, op.value).c_str());
        break;
      case TxnOp::MaskWrite:
      case TxnOp::MaskPoll:
        o.line("%-10s %s mask 0x%08x = 0x%08x%s", op.kind == TxnOp::MaskWrite ? "MASKWRITE" : "MASKPOLL",
               o.where(op.addr, op.kind == TxnOp::MaskWrite).c_str(), op.mask, op.value,
               op.kind == TxnOp::MaskWrite ? o.value(op.addr, op.value, op.mask).c_str() : "");
        break;
      case TxnOp::BlockWrite: {
        Tile t = addr_tile(op.addr);
        // The header tile field is the tile of the address, or left zero.
        if (!((op.bw_col == t.col && op.bw_row == t.row) || (op.bw_col == 0 && op.bw_row == 0))) stats->undefined_fields++;
        o.block("BLOCKWRITE", op.addr, op.data);
        break;
      }
      case TxnOp::Sync:
        o.line("SYNC       c%ur%u %s%u  x %u cols, %u rows", op.col, op.row, op.dir ? "MM2S" : "S2MM", op.channel, op.ncol,
               op.nrow);
        break;
      case TxnOp::DdrPatch:
        stats->patches++;
        o.line("DDR_PATCH  %s += address of arg %u + 0x%llx", o.where(op.addr).c_str(), op.arg_index,
               (unsigned long long)op.arg_plus);
        break;
    }
  }
  return true;
}

}  // namespace strix::npu::aie
