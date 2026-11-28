// SPDX-License-Identifier: GPL-3.0-only
// Host-only tests of the NPU2 configuration library. No device access.
//
//   aie_tests                 run everything
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "../adapter.h"
#include "../cdo.h"
#include "../design.h"
#include "../dma.h"
#include "../elf.h"
#include "../listing.h"
#include "../loopback.h"
#include "../router.h"
#include "../txn.h"

using namespace strix::npu::aie;

static int g_failed = 0, g_checks = 0;
#define CHECK(...)                                                                  \
  do {                                                                              \
    g_checks++;                                                                     \
    if (!(__VA_ARGS__)) {                                                                \
      g_failed++;                                                                   \
      std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__);              \
    }                                                                               \
  } while (0)
#define CHECK_THROWS(expr)                                                          \
  do {                                                                              \
    bool threw = false;                                                             \
    try {                                                                           \
      (void)(expr);                                                                 \
    } catch (const Error&) {                                                        \
      threw = true;                                                                 \
    }                                                                               \
    g_checks++;                                                                     \
    if (!threw) {                                                                   \
      g_failed++;                                                                   \
      std::printf("  FAIL %s:%d: no Error from %s\n", __FILE__, __LINE__, #expr);   \
    }                                                                               \
  } while (0)

// Little-endian u32 at byte `off`.
static uint32_t rd32(const std::vector<uint8_t>& b, size_t off) {
  uint32_t v;
  std::memcpy(&v, b.data() + off, 4);
  return v;
}

// ---------------------------------------------------------------- device
static void test_device() {
  CHECK(tile_addr({0, 2}, reg::kCoreControl) == 0x00232000);
  CHECK(tile_addr({7, 1}, reg::kMemBd) == 0x0E1A0000);
  CHECK(addr_tile(0x0E1A0000) == (Tile{7, 1}) && addr_offset(0x0E1A0004) == 0xA0004);
  CHECK(tile_kind({3, 0}) == TileKind::Shim && tile_kind({3, 1}) == TileKind::Mem && tile_kind({3, 5}) == TileKind::Core);
  // Port indices that the vendor flow's register values pin down.
  CHECK(ss_master_offset(TileKind::Shim, {PortKind::South, 2}) == 0x3F010);
  CHECK(ss_master_offset(TileKind::Shim, {PortKind::North, 0}) == 0x3F030);
  CHECK(port_index(TileKind::Shim, {PortKind::South, 3}, false) == 5);
  CHECK(port_index(TileKind::Shim, {PortKind::North, 0}, false) == 14);
  CHECK(ss_slave_offset(TileKind::Shim, {PortKind::North, 0}) == 0x3F138);
  CHECK(ss_master_offset(TileKind::Mem, {PortKind::South, 0}) == 0xB001C);
  CHECK(ss_slave_offset(TileKind::Mem, {PortKind::North, 0}) == 0xB0134);
  CHECK(ss_master_offset(TileKind::Core, {PortKind::Dma, 0}) == 0x3F004);
  CHECK(ss_slave_offset(TileKind::Core, {PortKind::South, 1}) == 0x3F118);
  CHECK(ss_slot_offset(TileKind::Shim, {PortKind::Ctrl, 0}, 0) == 0x3F200);
  CHECK(port_index(TileKind::Mem, {PortKind::East, 0}, true) == -1);
  CHECK(port_index(TileKind::Core, {PortKind::North, 6}, true) == -1);
  CHECK_THROWS(ss_master_offset(TileKind::Mem, {PortKind::Core, 0}));
  for (TileKind k : {TileKind::Core, TileKind::Mem, TileKind::Shim})
    for (bool m : {true, false})
      for (unsigned i = 0; i < port_total(k, m); i++) {
        Port p;
        CHECK(port_from_index(k, i, m, &p) && port_index(k, p, m) == int(i));
      }
  // DMA registers.
  CHECK(dma_ctrl_offset(TileKind::Core, Dir::MM2S, 1) == 0x1DE18);
  CHECK(dma_queue_offset(TileKind::Mem, Dir::MM2S, 0) == 0xA0634);
  CHECK(dma_queue_offset(TileKind::Shim, Dir::S2MM, 1) == 0x1D20C);
  CHECK(dma_queue_offset(TileKind::Shim, Dir::MM2S, 0) == 0x1D214);
  CHECK(bd_offset(TileKind::Mem, 47) == 0xA05E0);
  CHECK(lock_offset(TileKind::Mem, 4) == 0xC0040);
  CHECK(dma_queue_word(TileKind::Shim, 1, 1, true) == 0x80000001);
  CHECK(dma_queue_word(TileKind::Mem, 0x1E, 0x28, false) == 0x0027001E);
  CHECK_THROWS(bd_offset(TileKind::Core, 16));
  CHECK_THROWS(dma_queue_word(TileKind::Core, 0, 257, false));
  // Shim mux: MM2S0 enters on south slave 3, S2MM0 leaves on south master 2.
  ShimMux m = shim_dma_mux(Dir::MM2S, 0);
  CHECK(m.port == (Port{PortKind::South, 3}) && m.offset == 0x1F000 && m.mask == 0xC00 && m.value == 0x400);
  m = shim_dma_mux(Dir::S2MM, 1);
  CHECK(m.port == (Port{PortKind::South, 3}) && m.offset == 0x1F004 && m.mask == 0xC0 && m.value == 0x40);
  // Connectivity.
  using P = PortKind;
  CHECK(connection_legal(TileKind::Core, {P::South, 0}, {P::Dma, 0}));
  CHECK(connection_legal(TileKind::Core, {P::Dma, 0}, {P::South, 3}));
  CHECK(!connection_legal(TileKind::Core, {P::Dma, 0}, {P::Dma, 1}));
  CHECK(!connection_legal(TileKind::Core, {P::Core, 0}, {P::Core, 0}));
  CHECK(!connection_legal(TileKind::Core, {P::North, 1}, {P::North, 2}));
  CHECK(connection_legal(TileKind::Core, {P::South, 1}, {P::North, 4}));
  CHECK(!connection_legal(TileKind::Mem, {P::South, 1}, {P::North, 2}));
  CHECK(connection_legal(TileKind::Mem, {P::South, 1}, {P::North, 1}));
  CHECK(connection_legal(TileKind::Mem, {P::North, 3}, {P::Dma, 0}));
  CHECK(connection_legal(TileKind::Shim, {P::South, 3}, {P::South, 2}));
  CHECK(!connection_legal(TileKind::Shim, {P::Dma, 0}, {P::North, 0}));
  Tile nt;
  Port ns;
  CHECK(neighbour({2, 1}, {P::North, 5}, &nt, &ns) && nt == (Tile{2, 2}) && ns == (Port{P::South, 5}));
  CHECK(neighbour({2, 2}, {P::East, 1}, &nt, &ns) && nt == (Tile{3, 2}) && ns == (Port{P::West, 1}));
  CHECK(!neighbour({2, 0}, {P::South, 0}, &nt, &ns));
  CHECK(!neighbour({7, 2}, {P::East, 0}, &nt, &ns));
  CHECK(!neighbour({2, 5}, {P::North, 0}, &nt, &ns));
  // Names and value checks.
  CHECK(reg_name(TileKind::Core, 0x32000) == "core.CORE_CONTROL");
  CHECK(reg_name(TileKind::Mem, 0xA0044) == "mem.BD2[1]");
  CHECK(reg_name(TileKind::Shim, 0x3F138) == "shim.SS_SLAVE_North0");
  CHECK(reg_name(TileKind::Core, 0x60000).empty());  // clock control: known, never written
  CHECK(reg_value_known(TileKind::Core, 0x32000, 3) && !reg_value_known(TileKind::Core, 0x32000, 4));
  CHECK(!reg_value_known(TileKind::Core, 0x1DE00, 1));  // CTRL bit 0 is not a field on AIE2P
  CHECK(!reg_value_known(TileKind::Core, 0x3F004, 0x80000000u | 30));  // no such slave
}

// ---------------------------------------------------------------- CDO / PDI
static void test_cdo_pdi() {
  CdoWriter w;
  w.mask_write(0x00232000, 3, 2);
  std::vector<uint32_t> data(300);
  for (size_t i = 0; i < data.size(); i++) data[i] = uint32_t(i * 2654435761u);
  w.block_write(0x00220000, data);                       // long form
  w.write(0x0023F004, 0x8000000A);
  w.block_write(0x0021D000, std::span(data).first(6));   // short form
  w.block_write(0x0021D020, std::span(data).first(6));
  std::vector<uint32_t> words = w.words();
  CHECK(words[0] == 4 && words[1] == 0x004F4443 && words[2] == 0x200 && words[3] == words.size() - 5);
  CHECK(words[4] == ~(words[0] + words[1] + words[2] + words[3]));
  std::vector<CdoCmd> cmds;
  std::string err;
  CHECK(cdo_parse(words, &cmds, &err));
  // Every block write's data starts on a 16-byte boundary of the CDO.
  size_t pos = 5, blocks = 0;
  for (const CdoCmd& c : cmds) {
    size_t hdr = c.long_form ? 2 : 1;
    if (c.kind == CdoCmd::BlockWrite) {
      CHECK((pos + hdr + 2) % 4 == 0);
      CHECK(c.long_form == (c.data.size() + 2 >= 255));
      blocks++;
    }
    pos += hdr + (c.kind == CdoCmd::Write ? 2 : c.kind == CdoCmd::MaskWrite ? 3 : c.kind == CdoCmd::BlockWrite ? c.data.size() + 2 : c.data.size());
  }
  CHECK(blocks == 3 && pos == words.size());
  CHECK(cmds[0].kind == CdoCmd::MaskWrite && cmds[0].addr == 0x00232000 && cmds[0].mask == 3 && cmds[0].value == 2);
  CHECK(cdo_encode(cmds) == words);
  // Damage is detected.
  std::vector<uint32_t> bad = words;
  bad[4] ^= 1;
  CHECK(!cdo_parse(bad, &cmds, &err));
  bad = words;
  bad[3]++;
  bad[4] = ~(bad[0] + bad[1] + bad[2] + bad[3]);
  CHECK(!cdo_parse(bad, &cmds, &err));
  bad = words;
  bad.pop_back();
  CHECK(!cdo_parse(bad, &cmds, &err));
  // An unknown command id survives a round trip as Other.
  CdoCmd other;
  other.kind = CdoCmd::Other, other.id = 0x104, other.data = {7};
  CdoWriter w2;
  w2.append(other);
  CHECK(cdo_parse(w2.words(), &cmds, &err) && cmds.size() == 1 && cmds[0].kind == CdoCmd::Other && cmds[0].id == 0x104);

  Pdi pdi;
  pdi.cdo = words;
  std::vector<uint8_t> bytes = pdi_build(pdi);
  CHECK(bytes.size() % 16 == 0 && bytes.size() >= 0x150 + words.size() * 4);
  CHECK(rd32(bytes, 0) == 0xDD && rd32(bytes, 0x28) == 0x14CA8093 && rd32(bytes, 0x38) == 0x50504449);
  Pdi back;
  CHECK(pdi_parse(bytes, &back, &err));
  CHECK(back.cdo == words && back.image_name == "aie_image" && back.id_code == pdi.id_code);
  CHECK(pdi_build(back) == bytes);
  std::vector<uint8_t> b2 = bytes;
  b2[0x94] ^= 1;  // image header field without fixing its checksum
  CHECK(!pdi_parse(b2, &back, &err));
  b2 = bytes;
  b2[0x70] = 1;  // a reserved word of the image header table, checksum fixed up
  uint32_t ck = rd32(b2, 0x8C) - 1;
  std::memcpy(b2.data() + 0x8C, &ck, 4);
  CHECK(!pdi_parse(b2, &back, &err) && err.find("0x70") != std::string::npos);
  b2 = bytes;
  b2.resize(b2.size() + 16);
  CHECK(!pdi_parse(b2, &back, &err));
}

// ---------------------------------------------------------------- TXN
static void test_txn() {
  TxnWriter w;
  const uint32_t bd[8] = {0x1000, 0, 0, 0, 0xC0000000, 0x02000000, 0, 0x02000000};
  w.block_write(tile_addr({0, 0}, 0x1D000), bd);
  w.ddr_patch(tile_addr({0, 0}, 0x1D004), 0, 0);
  w.write(tile_addr({0, 0}, 0x1D214), 0);
  w.block_write(tile_addr({0, 0}, 0x1D020), bd);
  w.ddr_patch(tile_addr({0, 0}, 0x1D024), 1, 0x123456789ull);
  w.mask_write(tile_addr({0, 0}, 0x1D200), 0xF00, 0x1F00);
  w.write(tile_addr({0, 0}, 0x1D204), 0x80000001);
  w.sync({0, 0}, Dir::S2MM, 0, 1, 1);
  w.mask_poll(tile_addr({1, 2}, 0x32004), 0x100000, 0x100000);
  std::vector<uint8_t> b = w.bytes();
  // Header: v0.1, AIE2P, 6 rows, 8 columns, 1 mem row; op count; size.
  const uint8_t head[8] = {0, 1, 4, 6, 8, 1, 0, 0};
  CHECK(!std::memcmp(b.data(), head, 8) && rd32(b, 8) == 9 && rd32(b, 12) == b.size());
  // First op, word for word (the layout mlir-aie's TxnEncoding.h writes).
  CHECK(rd32(b, 16) == 1 && rd32(b, 20) == 0 && rd32(b, 24) == 0x1D000 && rd32(b, 28) == 48 && rd32(b, 32) == 0x1000);
  size_t patch = 16 + 48;
  CHECK(rd32(b, patch) == 0x81 && rd32(b, patch + 4) == 48 && rd32(b, patch + 24) == 0x1D004 && rd32(b, patch + 32) == 0);
  TxnHeader h;
  std::vector<TxnOp> ops;
  std::string err;
  CHECK(txn_parse(b, &h, &ops, &err) && ops.size() == 9);
  CHECK(ops[4].kind == TxnOp::DdrPatch && ops[4].arg_index == 1 && ops[4].arg_plus == 0x123456789ull);
  CHECK(ops[7].kind == TxnOp::Sync && ops[7].ncol == 1 && ops[7].nrow == 1 && ops[7].dir == 0);
  CHECK(ops[8].kind == TxnOp::MaskPoll && ops[8].mask == 0x100000);
  CHECK(txn_encode(h, ops) == b);
  std::vector<TxnPatch> ps;
  CHECK(txn_patches(b, &ps, &err) && ps.size() == 2);
  CHECK(ps[1].arg_index == 1 && ps[1].arg_plus == 0x123456789ull && ps[1].length_words == 0x1000);
  CHECK(rd32(b, ps[1].length_offset) == 0x1000 && rd32(b, ps[1].plus_offset) == 0x23456789 && rd32(b, ps[1].plus_offset + 4) == 1);
  CHECK(rd32(b, ps[0].op_offset) == 0x81);
  // Sync encoding of a column range on a mem-tile-row-free shim channel.
  TxnWriter s;
  s.sync({0, 0}, Dir::S2MM, 1, 8, 1);
  std::vector<uint8_t> sb = s.bytes();
  CHECK(rd32(sb, 16) == 0x80 && rd32(sb, 20) == 16 && rd32(sb, 24) == 0 && rd32(sb, 28) == 0x01080100);
  // Strictness.
  std::vector<uint8_t> bad = b;
  bad[16] = 9;  // LOAD_PM_START: not an op this stack emits or accepts
  CHECK(!txn_parse(bad, &h, &ops, &err) && err.find("unknown opcode") != std::string::npos);
  bad = b;
  bad[8]++;
  CHECK(!txn_parse(bad, &h, &ops, &err));
  bad = b;
  bad[20] = 1;  // reserved word of a block write
  bad[22] = 1;
  CHECK(!txn_parse(bad, &h, &ops, &err));
  bad = b;
  bad.resize(bad.size() - 4);
  CHECK(!txn_parse(bad, &h, &ops, &err));
}

// ---------------------------------------------------------------- BDs
static Bd random_bd(TileKind k, std::mt19937& rng) {
  auto r = [&](uint32_t bits) { return bits >= 32 ? uint32_t(rng()) : uint32_t(rng()) & ((1u << bits) - 1); };
  Bd b;
  bool core = k == TileKind::Core, mem = k == TileKind::Mem;
  b.len_words = r(core ? 14 : mem ? 17 : 32);
  b.addr = core ? uint64_t(r(14)) * 4 : mem ? uint64_t(r(19)) * 4 : (uint64_t(r(30)) << 2) | (uint64_t(r(16)) << 32);
  unsigned sb = core ? 13 : mem ? 17 : 20, wb = core ? 8 : 10;
  for (int d = 0; d < (mem ? 4 : 3); d++) b.dim[d].step = r(sb) + 1;
  for (int d = 0; d < (mem ? 3 : 2); d++) b.dim[d].wrap = r(wb);
  b.iter_step = r(sb) + 1, b.iter_wrap = r(6) + 1, b.iter_current = r(6);
  b.lock_acq = r(1), b.lock_acq_id = uint8_t(r(mem ? 8 : 4)), b.lock_rel_id = uint8_t(r(mem ? 8 : 4));
  b.lock_acq_value = int8_t(int(r(7)) - 64), b.lock_rel_value = int8_t(int(r(7)) - 64);
  b.use_next = r(1), b.next = uint8_t(r(mem ? 6 : 4));
  b.packet = r(1), b.packet_id = uint8_t(r(5)), b.packet_type = uint8_t(r(3)), b.out_of_order_id = uint8_t(r(6));
  b.tlast_suppress = r(1), b.valid = r(1);
  if (k != TileKind::Shim) b.compression = r(1);
  if (mem) {
    b.pad_before[0] = uint8_t(r(6)), b.pad_before[1] = uint8_t(r(5)), b.pad_before[2] = uint8_t(r(4));
    b.pad_after[0] = uint8_t(r(6)), b.pad_after[1] = uint8_t(r(5)), b.pad_after[2] = uint8_t(r(4));
  }
  if (k == TileKind::Shim) {
    b.burst = uint8_t(r(2)), b.axcache = uint8_t(r(4)), b.axqos = uint8_t(r(4)), b.smid = uint8_t(r(4)), b.secure = r(1);
    b.unsafe_axi = b.axcache != 2 || b.axqos != 0 || b.smid != 0 || b.secure;
  }
  return b;
}

static void test_bd() {
  // Words the vendor flow writes for the same descriptions (mlir-aie npu2
  // add_one design).
  Bd b;
  b.addr = 0x8000, b.len_words = 16;
  b.lock_acq = true, b.lock_acq_id = 0, b.lock_acq_value = -1, b.lock_rel_id = 1, b.lock_rel_value = 1;
  b.use_next = true, b.next = 1;
  CHECK(encode_bd(TileKind::Core, b) == (std::vector<uint32_t>{0x08000010, 0, 0, 0, 0, 0x0E043FE0}));
  b.addr = 0x4000, b.lock_acq_id = 3, b.lock_rel_id = 2, b.next = 2;
  CHECK(encode_bd(TileKind::Core, b) == (std::vector<uint32_t>{0x04000010, 0, 0, 0, 0, 0x16045FE3}));
  Bd s;
  s.len_words = 0x1000;
  CHECK(encode_bd(TileKind::Shim, s) == (std::vector<uint32_t>{0x1000, 0, 0, 0, 0xC0000000, 0x02000000, 0, 0x02000000}));
  // Mem tile: own memory at 0x8E000, lock 64 acquire -1, lock 65 release +1, next BD 29.
  Bd m;
  m.addr = kMemOwnAddr + 0xE000, m.len_words = 0x480;
  m.lock_acq = true, m.lock_acq_id = 64, m.lock_acq_value = -1, m.lock_rel_id = 65, m.lock_rel_value = 1;
  m.use_next = true, m.next = 29;
  CHECK(encode_bd(TileKind::Mem, m) == (std::vector<uint32_t>{0x480, 0x01DA3800, 0, 0, 0, 0, 0, 0x8141FF40}));
  // Shim strides: 40 words, then step 8320 over 128, outer step 40.
  Bd t;
  t.len_words = 0x2800;
  t.dim[0] = {1, 40}, t.dim[1] = {8320, 128}, t.dim[2] = {40, 0};
  t.use_next = true, t.next = 4;
  CHECK(encode_bd(TileKind::Shim, t) == (std::vector<uint32_t>{0x2800, 0, 0, 0x02800000, 0xC800207F, 0x02000027, 0, 0x26000000}));

  // Field-by-field round trip in both directions.
  std::mt19937 rng(1234);
  for (TileKind k : {TileKind::Core, TileKind::Mem, TileKind::Shim})
    for (int i = 0; i < 2000; i++) {
      Bd in = random_bd(k, rng), out;
      std::vector<uint32_t> w = encode_bd(k, in);
      bool ok = decode_bd(k, w, &out);
      if (k != TileKind::Shim) out.burst = in.burst, out.axcache = in.axcache, out.axqos = in.axqos;
      CHECK(ok && out == in);
      if (!(ok && out == in)) break;
    }
  // Bits outside every field are reported.
  Bd o;
  std::vector<uint32_t> w = encode_bd(TileKind::Core, b);
  w[5] |= 1u << 4;  // between LOCK_ACQ_ID and LOCK_ACQ_VALUE
  CHECK(!decode_bd(TileKind::Core, w, &o));
  w = encode_bd(TileKind::Shim, s);
  w[1] |= 1;  // address low bits
  CHECK(!decode_bd(TileKind::Shim, w, &o));

  // Range and safety checks.
  Bd e = b;
  e.len_words = 1 << 14;
  CHECK_THROWS(encode_bd(TileKind::Core, e));
  e = b, e.addr = 0x8002;
  CHECK_THROWS(encode_bd(TileKind::Core, e));
  e = b, e.dim[0].step = 0;
  CHECK_THROWS(encode_bd(TileKind::Core, e));
  e = b, e.dim[3].step = 2;  // a compute tile BD has three dimensions
  CHECK_THROWS(encode_bd(TileKind::Core, e));
  e = b, e.pad_before[0] = 1;
  CHECK_THROWS(encode_bd(TileKind::Core, e));
  e = b, e.lock_acq_value = 64;
  CHECK_THROWS(encode_bd(TileKind::Core, e));
  e = m, e.next = 64;
  CHECK_THROWS(encode_bd(TileKind::Mem, e));
  e = s, e.axqos = 15;
  CHECK_THROWS(encode_bd(TileKind::Shim, e));
  e.unsafe_axi = true;
  CHECK((encode_bd(TileKind::Shim, e)[5] >> 20 & 15) == 15);
  e = s, e.axcache = 3;
  CHECK_THROWS(encode_bd(TileKind::Shim, e));
}

// ---------------------------------------------------------------- router
static void test_router() {
  using P = PortKind;
  Router r;
  std::vector<Hop> hops;
  std::string err;
  // Shim MM2S0 (south slave 3) up to the mem tile's S2MM0: two connections.
  CHECK(r.route({0, 0}, {P::South, 3}, {0, 1}, {P::Dma, 0}, &hops, &err));
  CHECK(hops.size() == 2 && hops[0].tile == (Tile{0, 0}) && hops[0].slave == (Port{P::South, 3}) && hops[0].master == (Port{P::North, 0}));
  CHECK(hops[1].tile == (Tile{0, 1}) && hops[1].slave == (Port{P::South, 0}) && hops[1].master == (Port{P::Dma, 0}));
  // The sink is taken now.
  CHECK(!r.route({0, 1}, {P::Dma, 1}, {0, 1}, {P::Dma, 0}, nullptr, &err) && err.find("driven by c0r0.South3") != std::string::npos);
  // Fan-out from the same source reuses the first connection.
  hops.clear();
  CHECK(r.route({0, 0}, {P::South, 3}, {0, 1}, {P::Dma, 2}, &hops, &err));
  CHECK(hops.size() == 1 && hops[0].slave == (Port{P::South, 0}) && hops[0].master == (Port{P::Dma, 2}));
  CHECK(!r.route({0, 0}, {P::South, 3}, {0, 1}, {P::Dma, 2}, nullptr, &err) && err.find("already connected") != std::string::npos);
  // A second net takes the next north port.
  hops.clear();
  CHECK(r.route({0, 0}, {P::South, 7}, {0, 2}, {P::Dma, 0}, &hops, &err));
  CHECK(hops.size() == 3 && hops[0].master == (Port{P::North, 1}) && hops[1].tile == (Tile{0, 1}) &&
        hops[1].slave == (Port{P::South, 1}) && hops[1].master == (Port{P::North, 1}));
  // Every connection made is legal and no master has two drivers.
  std::map<std::pair<Tile, int>, int> drivers;
  for (const Hop& h : r.connections()) {
    CHECK(connection_legal(tile_kind(h.tile), h.slave, h.master));
    CHECK(++drivers[{h.tile, port_index(tile_kind(h.tile), h.master, true)}] == 1);
  }
  // Across columns and rows: core (0,2) DMA out to core (3,4) DMA in.
  Router x;
  hops.clear();
  CHECK(x.route({0, 2}, {P::Dma, 0}, {3, 4}, {P::Dma, 1}, &hops, &err));
  CHECK(hops.size() == 6 && hops.front().tile == (Tile{0, 2}) && hops.back().tile == (Tile{3, 4}));
  for (size_t i = 0; i + 1 < hops.size(); i++) {
    Tile nt;
    Port ns;
    CHECK(neighbour(hops[i].tile, hops[i].master, &nt, &ns) && nt == hops[i + 1].tile && ns == hops[i + 1].slave);
  }
  // A mem tile's south side has four masters: the fifth stream down from the
  // same column has no path inside a one-column design.
  Router one(1);
  for (unsigned i = 0; i < 4; i++) CHECK(one.route({0, 1}, {P::Dma, uint8_t(i)}, {0, 0}, {P::South, uint8_t(i)}, nullptr, &err));
  CHECK(!one.route({0, 1}, {P::Dma, 4}, {0, 0}, {P::South, 4}, nullptr, &err) && err.find("no free path") != std::string::npos);
  // With more columns it goes up into the compute row (mem tiles have no
  // east/west ports), down the next column and back along the shim row.
  Router wide;
  for (unsigned i = 0; i < 4; i++) CHECK(wide.route({0, 1}, {P::Dma, uint8_t(i)}, {0, 0}, {P::South, uint8_t(i)}, nullptr, &err));
  hops.clear();
  CHECK(wide.route({0, 1}, {P::Dma, 4}, {0, 0}, {P::South, 4}, &hops, &err));
  CHECK(hops.size() == 6 && hops[1].tile == (Tile{0, 2}) && hops[4].tile == (Tile{1, 0}) && hops[5].slave == (Port{P::East, 0}));
  // A compute tile's fifth stream down goes round through the next column.
  Router c;
  for (unsigned i = 0; i < 4; i++) CHECK(c.route({0, 2}, {P::South, uint8_t(i)}, {0, 0}, {P::South, uint8_t(i)}, nullptr, &err));
  hops.clear();
  CHECK(c.route({0, 2}, {P::Dma, 0}, {0, 0}, {P::South, 4}, &hops, &err));
  bool detour = false;
  for (const Hop& h : hops) detour |= h.tile.col == 1;
  CHECK(detour && hops.back().tile == (Tile{0, 0}));
  Router d;
  CHECK(d.route({0, 3}, {P::Dma, 0}, {0, 2}, {P::Dma, 0}, nullptr, &err));
  // DMA 0 output may not feed DMA 1 input inside the switch; the route leaves
  // the tile and comes back.
  hops.clear();
  CHECK(d.route({1, 2}, {P::Dma, 0}, {1, 2}, {P::Dma, 1}, &hops, &err) && hops.size() == 3);
  // Bad ports and tiles.
  CHECK(!d.route({0, 1}, {P::Core, 0}, {0, 2}, {P::Dma, 0}, nullptr, &err));
  CHECK(!d.route({0, 2}, {P::Dma, 0}, {9, 2}, {P::Dma, 0}, nullptr, &err));
  // A source port that another net passes through cannot start a net.
  Router e;
  CHECK(e.route({0, 0}, {P::South, 3}, {0, 2}, {P::Dma, 0}, nullptr, &err));
  CHECK(!e.route({0, 1}, {P::South, 0}, {0, 1}, {P::Dma, 0}, nullptr, &err) && err.find("already carries") != std::string::npos);
}

// ---------------------------------------------------------------- ELF
struct Seg {
  uint32_t type, paddr, filesz, memsz;
  uint8_t fill;
};
static std::vector<uint8_t> make_elf(const std::vector<Seg>& segs, uint8_t cls = 1) {
  std::vector<uint8_t> f(52 + 32 * segs.size(), 0);
  const uint8_t ident[7] = {0x7F, 'E', 'L', 'F', cls, 1, 1};
  std::memcpy(f.data(), ident, 7);
  auto put16 = [&](size_t o, uint16_t v) { std::memcpy(f.data() + o, &v, 2); };
  auto put32 = [&](size_t o, uint32_t v) { std::memcpy(f.data() + o, &v, 4); };
  put16(16, 2), put16(18, 264 /* EM_AIENGINE in llvm-aie */), put32(20, 1), put32(24, 0), put32(28, 52);
  put16(40, 52), put16(42, 32), put16(44, uint16_t(segs.size()));
  for (size_t i = 0; i < segs.size(); i++) {
    size_t ph = 52 + 32 * i, off = f.size();
    f.insert(f.end(), segs[i].filesz, segs[i].fill);
    put32(ph, segs[i].type), put32(ph + 4, uint32_t(off)), put32(ph + 8, segs[i].paddr), put32(ph + 12, segs[i].paddr);
    put32(ph + 16, segs[i].filesz), put32(ph + 20, segs[i].memsz), put32(ph + 24, 5), put32(ph + 28, 4);
  }
  return f;
}

static void test_elf() {
  std::vector<uint8_t> elf = make_elf({
      {1, 0x0, 10, 10, 0xAA},        // text, 10 bytes -> 3 words
      {1, 0x70100, 6, 12, 0xBB},     // data + zero tail in the tile's own memory
      {1, 0x70200, 0, 64, 0},        // bss
      {1, 0x40020, 4, 4, 0xCC},      // data in the south neighbour
      {6, 0x1000, 8, 8, 0xDD},       // PT_PHDR: ignored
      {1, 0x70400, 0, 0, 0},         // empty: ignored
  });
  ElfImage img;
  std::string err;
  CHECK(elf_parse(elf, &img, &err));
  CHECK(img.loads.size() == 4);
  if (img.loads.size() == 4) {
    const ElfLoad& t = img.loads[0];
    CHECK(t.target == ElfLoad::Program && t.offset == 0 && t.words == (std::vector<uint32_t>{0xAAAAAAAA, 0xAAAAAAAA, 0x0000AAAA}));
    const ElfLoad& d = img.loads[1];
    CHECK(d.target == ElfLoad::Data && d.offset == 0x100 && d.dcol == 0 && d.drow == 0);
    CHECK(d.words == (std::vector<uint32_t>{0xBBBBBBBB, 0x0000BBBB, 0}));
    CHECK(img.loads[2].offset == 0x200 && img.loads[2].words == std::vector<uint32_t>(16, 0));
    CHECK(img.loads[3].drow == -1 && img.loads[3].dcol == 0 && img.loads[3].offset == 0x20);
  }
  // West and north quadrants.
  CHECK(elf_parse(make_elf({{1, 0, 4, 4, 1}, {1, 0x50000, 4, 4, 1}, {1, 0x6FFFC, 4, 4, 1}}), &img, &err));
  CHECK(img.loads[1].dcol == -1 && img.loads[1].drow == 0 && img.loads[2].drow == 1 && img.loads[2].offset == 0xFFFC);
  // Rejections.
  CHECK(!elf_parse(std::span(elf).first(40), &img, &err));
  CHECK(!elf_parse(make_elf({{1, 0, 4, 4, 0}}, 2), &img, &err));                 // ELF64
  CHECK(!elf_parse(make_elf({{1, 0x3FFC, 8, 8, 0}}), &img, &err));               // overflows program memory
  CHECK(!elf_parse(make_elf({{1, 0x20000, 4, 4, 0}}), &img, &err));              // neither memory
  CHECK(!elf_parse(make_elf({{1, 0x7FFFC, 8, 8, 0}}), &img, &err));              // past the data view
  CHECK(!elf_parse(make_elf({{1, 0x5FFFC, 8, 8, 0}}), &img, &err));              // crosses two tiles' memories
  CHECK(!elf_parse(make_elf({{1, 0x70002, 4, 4, 0}}), &img, &err));              // misaligned
  CHECK(!elf_parse(make_elf({{1, 0, 8, 4, 0}}), &img, &err));                    // filesz > memsz
  CHECK(!elf_parse(make_elf({{6, 0, 4, 4, 0}}), &img, &err));                    // nothing to load
  std::vector<uint8_t> cut = elf;
  cut.resize(cut.size() - 10);  // the ignored PT_PHDR's 8 bytes and half of the last loaded segment
  CHECK(!elf_parse(cut, &img, &err));                                            // segment data cut off
  std::vector<uint8_t> magic = elf;
  magic[1] = 'X';
  CHECK(!elf_parse(magic, &img, &err));
}

// ---------------------------------------------------------------- designs
// Follows the switch configuration of a PDI from a slave port to the port
// where the stream ends; "" if it dead-ends or forks.
struct Wiring {
  std::map<std::pair<Tile, int>, int> driver;  // (tile, master index) -> slave index
  std::map<std::pair<Tile, int>, bool> slave_on;
};
static Wiring wiring_of(const std::vector<uint8_t>& pdi_bytes) {
  Pdi pdi;
  std::vector<CdoCmd> cmds;
  std::string err;
  Wiring w;
  if (!pdi_parse(pdi_bytes, &pdi, &err) || !cdo_parse(pdi.cdo, &cmds, &err)) return w;
  for (const CdoCmd& c : cmds) {
    if (c.kind != CdoCmd::Write) continue;
    Tile t = addr_tile(c.addr);
    TileKind k = tile_kind(t);
    uint32_t off = addr_offset(c.addr), sb = limits(k).switch_base;
    if (off >= sb && off < sb + 4 * port_total(k, true) && (c.value >> 30) == 2) w.driver[{t, int(off - sb) / 4}] = int(c.value & 0x7F);
    if (off >= sb + 0x100 && off < sb + 0x100 + 4 * port_total(k, false) && (c.value >> 31)) w.slave_on[{t, int(off - sb - 0x100) / 4}] = true;
  }
  return w;
}
static std::string trace(const Wiring& w, Tile t, Port slave) {
  for (int guard = 0; guard < 64; guard++) {
    TileKind k = tile_kind(t);
    int si = port_index(k, slave, false), found = -1;
    if (!w.slave_on.count({t, si})) return "";
    for (const auto& [key, s] : w.driver)
      if (key.first == t && s == si) {
        if (found >= 0) return "";
        found = key.second;
      }
    if (found < 0) return "";
    Port m;
    port_from_index(k, unsigned(found), true, &m);
    Tile nt;
    Port ns;
    if (!neighbour(t, m, &nt, &ns)) return tile_name(t) + "." + port_name(m);
    t = nt, slave = ns;
  }
  return "";
}

static void check_program(const Program& p, unsigned cols, uint32_t words) {
  std::string text, err;
  ListStats st;
  CHECK(list_pdi(p.pdi, &text, &st, &err) && st.complete());
  CHECK(list_txn(p.txn_full, &text, &st, &err) && st.complete() && st.patches == 2 * cols);
  CHECK(list_txn(p.txn_lean, &text, &st, &err) && st.complete() && st.patches == 2 * cols);
  // Round trips of our own output.
  Pdi pdi;
  std::vector<CdoCmd> cmds;
  CHECK(pdi_parse(p.pdi, &pdi, &err) && pdi_build(pdi) == p.pdi);
  CHECK(cdo_parse(pdi.cdo, &cmds, &err) && cdo_encode(cmds) == pdi.cdo);
  TxnHeader h;
  std::vector<TxnOp> ops;
  CHECK(txn_parse(p.txn_full, &h, &ops, &err) && txn_encode(h, ops) == p.txn_full);
  CHECK(txn_parse(p.txn_lean, &h, &ops, &err) && txn_encode(h, ops) == p.txn_lean);
  // The full stream ends with exactly the lean stream's ops.
  size_t lean_ops = p.txn_lean.size() - 16;
  CHECK(p.txn_full.size() >= p.txn_lean.size() &&
        !std::memcmp(p.txn_full.data() + p.txn_full.size() - lean_ops, p.txn_lean.data() + 16, lean_ops));
  // Arguments and patch table.
  CHECK(p.args.size() == 2 && p.args[0].kind == ArgKind::In && p.args[1].kind == ArgKind::Out);
  CHECK(p.args[0].bytes == uint64_t(cols) * words * 4 && p.args[1].bytes == p.args[0].bytes);
  CHECK(p.patches_lean.size() == 2 * cols && p.patches_full.size() == 2 * cols);
  std::map<uint32_t, std::vector<uint64_t>> per_arg;
  for (const std::vector<TxnPatch>* ps : {&p.patches_lean, &p.patches_full}) {
    const std::vector<uint8_t>& txn = ps == &p.patches_lean ? p.txn_lean : p.txn_full;
    for (const TxnPatch& q : *ps) {
      CHECK(q.arg_index < 2 && q.length_words == words && rd32(txn, q.length_offset) == words);
      CHECK(rd32(txn, q.plus_offset) == uint32_t(q.arg_plus) && rd32(txn, q.op_offset) == kTxnDdrPatch);
      CHECK(q.arg_plus + 4ull * q.length_words <= p.args[q.arg_index].bytes);
      CHECK(addr_tile(q.reg_addr).row == 0 && (addr_offset(q.reg_addr) & 0x1F) == 4);
      if (ps == &p.patches_lean) per_arg[q.arg_index].push_back(q.arg_plus);
    }
  }
  for (unsigned a = 0; a < 2; a++) {
    CHECK(per_arg[a].size() == cols);
    for (unsigned c = 0; c < per_arg[a].size(); c++) CHECK(per_arg[a][c] == uint64_t(c) * words * 4);
  }
  // Outputs are armed before inputs are sent, and one wait per column closes the stream.
  CHECK(txn_parse(p.txn_lean, &h, &ops, &err));
  int last_s2mm_start = -1, first_mm2s_start = -1, syncs = 0;
  for (size_t i = 0; i < ops.size(); i++) {
    if (ops[i].kind == TxnOp::Write && addr_offset(ops[i].addr) == 0x1D204) last_s2mm_start = int(i);
    if (ops[i].kind == TxnOp::Write && addr_offset(ops[i].addr) == 0x1D214 && first_mm2s_start < 0) first_mm2s_start = int(i);
    if (ops[i].kind == TxnOp::Sync) syncs += ops[i].ncol;
  }
  CHECK(last_s2mm_start >= 0 && first_mm2s_start > last_s2mm_start && syncs == int(cols));
  CHECK(ops.back().kind == TxnOp::Sync);
}

static void test_loopback() {
  for (LoopbackDepth depth : {LoopbackDepth::Shim, LoopbackDepth::MemTile, LoopbackDepth::CoreDma}) {
    LoopbackOptions o;
    o.depth = depth;
    o.words = 1024;
    Design d = make_loopback(o);
    Program p = d.build();
    check_program(p, 8, 1024);
    for (const Hop& h : d.connections()) CHECK(connection_legal(tile_kind(h.tile), h.slave, h.master));
    Wiring w = wiring_of(p.pdi);
    for (uint8_t c = 0; c < 8; c++) {
      Tile shim{c, 0}, mem{c, 1}, core{c, 2};
      std::string cn = "c" + std::to_string(c);
      Port in{PortKind::South, 3};  // shim MM2S0
      if (depth == LoopbackDepth::Shim) {
        CHECK(trace(w, shim, in) == cn + "r0.South2");
      } else if (depth == LoopbackDepth::MemTile) {
        CHECK(trace(w, shim, in) == cn + "r1.Dma0");
        CHECK(trace(w, mem, {PortKind::Dma, 0}) == cn + "r0.South2");
      } else {
        CHECK(trace(w, shim, in) == cn + "r1.Dma0");
        CHECK(trace(w, mem, {PortKind::Dma, 0}) == cn + "r2.Dma0");
        CHECK(trace(w, core, {PortKind::Dma, 0}) == cn + "r1.Dma1");
        CHECK(trace(w, mem, {PortKind::Dma, 1}) == cn + "r0.South2");
      }
    }
    // What the PDI holds for column 3.
    std::string text, err;
    ListStats st;
    CHECK(list_pdi(p.pdi, &text, &st, &err));
    auto has = [&](const char* s) { return text.find(s) != std::string::npos; };
    CHECK(has("MASKWRITE  c3r0 shim.MUX_CONFIG mask 0x00000c00 = 0x00000400"));
    CHECK(has("MASKWRITE  c3r0 shim.DEMUX_CONFIG mask 0x00000030 = 0x00000010"));
    CHECK(has("WRITE      c3r0 shim.SS_MASTER_South0 = 0xc0000045"));   // token route, vendor values
    CHECK(has("WRITE      c3r0 shim.SS_SLAVE_Ctrl0 = 0xc0000000"));
    CHECK(has("WRITE      c3r0 shim.SS_SLOT_Ctrl0[0] = 0x0f1f0135"));
    CHECK(!has("CLOCK") && !has(" ?"));
    if (depth != LoopbackDepth::Shim) {
      CHECK(has("WRITE      c3r1 mem.LOCK0 = 0x00000001") && has("WRITE      c3r1 mem.LOCK1 = 0x00000000"));
      CHECK(has("addr 0x80000 len 1024 words acq(lock 64 -1) rel(lock 65 +1) next 0"));
      CHECK(has("addr 0x80000 len 1024 words acq(lock 65 -1) rel(lock 64 +1) next 1"));
      CHECK(has("WRITE      c3r1 mem.S2MM0_QUEUE = 0x00000000") && has("WRITE      c3r1 mem.MM2S0_QUEUE = 0x00000001"));
    }
    if (depth == LoopbackDepth::CoreDma) {
      CHECK(has("addr 0x81000 len 1024 words acq(lock 66 -1) rel(lock 67 +1) next 24"));
      CHECK(has("WRITE      c3r1 mem.S2MM1_QUEUE = 0x00000018") && has("WRITE      c3r1 mem.MM2S1_QUEUE = 0x00000019"));
      CHECK(has("addr 0x1000 len 1024 words acq(lock 0 -1) rel(lock 1 +1) next 0"));
      CHECK(has("WRITE      c3r2 core.MM2S0_QUEUE = 0x00000001"));
      CHECK(!has("CORE_CONTROL"));  // no program placed: cores are left alone
    }
  }
  // Fewer columns, merged wait.
  LoopbackOptions o;
  o.cols = 2, o.words = 64, o.merge_sync = true, o.depth = LoopbackDepth::MemTile;
  Program p = make_loopback(o).build();
  check_program(p, 2, 64);
  TxnHeader h;
  std::vector<TxnOp> ops;
  std::string err;
  CHECK(txn_parse(p.txn_lean, &h, &ops, &err) && ops.back().kind == TxnOp::Sync && ops.back().ncol == 2 && ops.back().col == 0);
  CHECK(p.cols == 2);
  // Core depth with a (synthetic) ELF: program and data are loaded, the core
  // is reset, released and enabled, in that order.
  std::vector<uint8_t> elf = make_elf({{1, 0, 16, 16, 0x11}, {1, 0x70000, 8, 8, 0x22}});
  o = {};
  o.depth = LoopbackDepth::Core, o.core_elf = elf, o.cols = 8;
  Design dc = make_loopback(o);
  p = dc.build();
  check_program(p, 8, 1024);
  std::string text;
  ListStats st;
  CHECK(list_pdi(p.pdi, &text, &st, &err));
  size_t reset = text.find("MASKWRITE  c5r2 core.CORE_CONTROL mask 0x00000003 = 0x00000002");
  size_t prog = text.find("BLOCKWRITE c5r2 core.PROGRAM[0x0]  4 words");
  size_t data = text.find("BLOCKWRITE c5r2 core.DATA[0x0]  2 words");
  size_t unreset = text.find("MASKWRITE  c5r2 core.CORE_CONTROL mask 0x00000002 = 0x00000000");
  size_t enable = text.find("MASKWRITE  c5r2 core.CORE_CONTROL mask 0x00000001 = 0x00000001");
  CHECK(reset != std::string::npos && prog != std::string::npos && data != std::string::npos && unreset != std::string::npos &&
        enable != std::string::npos);
  CHECK(reset < prog && prog < unreset && data < unreset && unreset < enable);
  Wiring w = wiring_of(p.pdi);
  CHECK(trace(w, {5, 1}, {PortKind::Dma, 0}) == "c5r2.Core0" && trace(w, {5, 2}, {PortKind::Core, 0}) == "c5r1.Dma1");
  // The full stream restarts the core at PC 0; the lean one does not touch it.
  text.clear();
  CHECK(list_txn(p.txn_full, &text, &st, &err) && text.find("WRITE      c5r2 core.CORE_PC = 0x00000000") != std::string::npos);
  text.clear();
  CHECK(list_txn(p.txn_lean, &text, &st, &err) && text.find("core.") == std::string::npos && text.find("mem.") == std::string::npos);

  // Option checks.
  LoopbackOptions bad;
  bad.words = 20000;  // over the compute tile BD length
  CHECK_THROWS(make_loopback(bad));
  bad = {};
  bad.depth = LoopbackDepth::Core;  // no ELF
  CHECK_THROWS(make_loopback(bad));
  bad = {};
  bad.cols = 9;
  CHECK_THROWS(make_loopback(bad));
}

// The layout probe: the receiving BD of the deepest stage carries the pattern; the expected output follows
// "address = sum of index * step", which the GEMM's BDs rely on and which a device run settles.
static void test_loopback_pattern() {
  for (LoopbackDepth depth : {LoopbackDepth::Shim, LoopbackDepth::MemTile, LoopbackDepth::CoreDma}) {
    LoopbackOptions o;
    o.depth = depth, o.cols = 2, o.words = 1024;
    o.pattern[0] = {1, 4}, o.pattern[1] = {8, 128}, o.pattern[2] = {4, 0};  // the A/B split, both halves
    Program p = make_loopback(o).build();
    std::string text, err;
    ListStats st;
    CHECK(list_pdi(p.pdi, &text, &st, &err) && st.complete());
    std::string lean;
    CHECK(list_txn(p.txn_lean, &lean, &st, &err) && st.complete());
    const char* dims = "d0(step 1 wrap 4) d1(step 8 wrap 128) d2(step 4 wrap 0)";
    CHECK((depth == LoopbackDepth::Shim ? lean : text).find(dims) != std::string::npos);
    std::vector<uint32_t> in(2 * 1024);
    for (size_t i = 0; i < in.size(); i++) in[i] = uint32_t(i);
    std::vector<uint32_t> out = loopback_expected(o, in);
    // Word 4 lands at 8 (absolute strides); "advance by the step after each wrap" would put it elsewhere.
    CHECK(out[8] == 4 && out[3] == 3 && out[4] == 512 && out[1024 + 8] == 1024 + 4 && out[1023] == 1023);
    std::vector<bool> seen(1024);
    for (uint32_t w = 0; w < 1024; w++) seen[out[w]] = true;
    CHECK(std::all_of(seen.begin(), seen.end(), [](bool b) { return b; }));
  }
  // The C staging reorder of the GEMM: 10 blocks of 8x8 int16 (32 words each) read row by row.
  LoopbackOptions c;
  c.depth = LoopbackDepth::CoreDma, c.words = 320;
  c.pattern[0] = {1, 4}, c.pattern[1] = {32, 10}, c.pattern[2] = {4, 0};
  make_loopback(c).build();
  std::vector<uint32_t> in(8 * 320);
  for (size_t i = 0; i < in.size(); i++) in[i] = uint32_t(i);
  std::vector<uint32_t> out = loopback_expected(c, in);
  CHECK(out[32] == 4 && out[4] == 40);  // stream word 4 (block 1, row 0) goes to offset 32
  // Plain = copy; not a permutation = error; depth Core cannot take a pattern.
  LoopbackOptions plain;
  plain.cols = 1, plain.words = 16;
  std::vector<uint32_t> id(16);
  for (uint32_t i = 0; i < 16; i++) id[i] = i * 3;
  CHECK(loopback_expected(plain, id) == id);
  LoopbackOptions bad = plain;
  bad.words = 1024, bad.pattern[0] = {1, 4}, bad.pattern[1] = {5, 0};
  CHECK_THROWS(make_loopback(bad));
  bad = plain;
  bad.depth = LoopbackDepth::Core, bad.pattern[0] = {2, 8};
  CHECK_THROWS(make_loopback(bad));
}

static void test_design_errors() {
  Design d(2);
  Bd b;
  b.len_words = 16;
  CHECK_THROWS(d.bd({2, 1}, 0, b));                    // column outside a 2-column design
  CHECK_THROWS(d.bd({0, 0}, 0, b));                    // shim BDs are per command
  CHECK_THROWS(d.bd({0, 2}, 16, b));                   // 16 BDs on a compute tile
  CHECK_THROWS(d.lock({0, 2}, 16, 0));
  CHECK_THROWS(d.lock({0, 1}, 0, 64));
  d.bd({0, 1}, 0, b);
  d.bd({0, 1}, 24, b);
  CHECK_THROWS(d.start({0, 1}, Dir::S2MM, 1, 0));      // odd channel, BD of the even half
  CHECK_THROWS(d.start({0, 1}, Dir::S2MM, 0, 24));
  d.start({0, 1}, Dir::S2MM, 1, 24);
  CHECK_THROWS(d.start({0, 1}, Dir::S2MM, 1, 25));     // channel started twice
  CHECK_THROWS(d.place_program({0, 1}, std::vector<uint32_t>{1}));
  CHECK_THROWS(d.place_program({0, 2}, std::vector<uint32_t>(4097, 0)));
  d.place_program({0, 2}, std::vector<uint32_t>{1, 2, 3});
  CHECK_THROWS(d.place_program({0, 2}, std::vector<uint32_t>{1}));
  CHECK_THROWS(d.write_data({0, 2}, 0xFFFC, std::vector<uint32_t>{1, 2}));
  // An ELF whose data lies in the mem tile below row 2 is refused.
  std::vector<uint8_t> elf = make_elf({{1, 0, 4, 4, 1}, {1, 0x40000, 4, 4, 1}});
  CHECK_THROWS(d.place_elf({1, 2}, elf));
  unsigned in = d.arg("in", ArgKind::In, 64), out = d.arg("out", ArgKind::Out, 64);
  CHECK_THROWS(d.shim_transfer({0, 0}, Dir::S2MM, 0, 0, b, in, true));   // input argument on an S2MM channel
  CHECK_THROWS(d.shim_transfer({0, 1}, Dir::MM2S, 0, 0, b, in, false));  // not a shim tile
  Bd big = b;
  big.addr = 8;
  CHECK_THROWS(d.shim_transfer({0, 0}, Dir::MM2S, 0, 0, big, in, false));  // 8 + 64 bytes > 64
  d.shim_transfer({0, 0}, Dir::MM2S, 0, 0, b, in, false);
  CHECK_THROWS(d.shim_transfer({0, 0}, Dir::S2MM, 0, 0, b, out, true));  // BD 0 already used
  CHECK_THROWS(d.shim_transfer({0, 0}, Dir::MM2S, 0, 1, b, in, false));  // channel already used
  d.arg("a2", ArgKind::In, 4), d.arg("a3", ArgKind::In, 4), d.arg("a4", ArgKind::In, 4);
  CHECK_THROWS(d.arg("a5", ArgKind::In, 4));                             // five arguments at most
  // Routing conflicts surface as errors naming the port.
  d.connect(dma_source({0, 0}, 0), dma_sink({0, 1}, 0));
  bool named = false;
  try {
    d.connect(dma_source({0, 0}, 1), dma_sink({0, 1}, 0));
  } catch (const Error& e) {
    named = std::string(e.what()).find("c0r1.Dma0") != std::string::npos;
  }
  CHECK(named);
  // build() refuses dangling references.
  Design e(1);
  Bd chained = b;
  chained.use_next = true, chained.next = 5;
  e.bd({0, 2}, 0, chained);
  CHECK_THROWS(e.build());
  Design f(1);
  f.bd({0, 2}, 0, b);
  f.start({0, 2}, Dir::S2MM, 0, 1);
  CHECK_THROWS(f.build());
}

// Design::cascade (ACCUMULATOR_CONTROL in the PDI only) and Design::run_start
// (per-command channel tasks in both transaction streams, before the shim).
static void test_cascade_run_start() {
  auto list = [](const std::vector<uint8_t>& bytes, bool pdi) {
    std::string text, err;
    ListStats st;
    bool ok = pdi ? list_pdi(bytes, &text, &st, &err) : list_txn(bytes, &text, &st, &err);
    CHECK(ok && st.complete());
    return text;
  };
  Design d(2);
  d.place_program({0, 2}, std::vector<uint32_t>{1, 2, 3, 4});
  d.place_program({1, 2}, std::vector<uint32_t>{1, 2, 3, 4});
  d.place_program({1, 3}, std::vector<uint32_t>{1, 2, 3, 4});
  d.cascade({0, 2}, false, true);   // north in, east out: 2
  d.cascade({1, 2}, true, false);   // west in, south out: 1
  d.cascade({1, 3}, true, true);    // 3
  d.cascade({1, 3}, true, true);    // setting it again keeps one write
  CHECK_THROWS(d.cascade({0, 1}, true, true));   // mem tile
  CHECK_THROWS(d.cascade({0, 0}, true, true));   // shim
  CHECK_THROWS(d.cascade({2, 2}, true, true));   // outside a 2-column design
  CHECK(reg_name(TileKind::Core, reg::kCoreAccumControl) == "core.ACCUMULATOR_CONTROL");
  CHECK(reg_value_known(TileKind::Core, reg::kCoreAccumControl, 3) && !reg_value_known(TileKind::Core, reg::kCoreAccumControl, 4));

  // run_start: a mem tile channel with two queued tasks, a compute tile channel with one.
  Bd b;
  b.len_words = 64;
  b.addr = kMemOwnAddr;
  d.bd({1, 1}, 2, b);
  d.bd({1, 1}, 3, b);
  d.bd({1, 1}, 30, b);
  Bd c;
  c.len_words = 64;
  d.bd({0, 2}, 5, c);
  d.run_start({1, 1}, Dir::MM2S, 2, 2, 7);
  d.run_start({1, 1}, Dir::MM2S, 2, 3, 1);
  d.run_start({0, 2}, Dir::S2MM, 1, 5, 256);
  CHECK_THROWS(d.run_start({1, 1}, Dir::MM2S, 2, 30));  // even channel, odd half of the BD table
  CHECK_THROWS(d.run_start({1, 1}, Dir::MM2S, 3, 2));   // odd channel, even half
  CHECK_THROWS(d.run_start({1, 0}, Dir::MM2S, 0, 0));   // shim channels go through shim_transfer
  CHECK_THROWS(d.run_start({0, 2}, Dir::S2MM, 1, 5, 0)); // repeat 1..256
  CHECK_THROWS(d.run_start({0, 2}, Dir::S2MM, 2, 5));   // compute tiles have channels 0 and 1
  d.run_start({1, 1}, Dir::MM2S, 2, 2);
  d.run_start({1, 1}, Dir::MM2S, 2, 2);
  CHECK_THROWS(d.run_start({1, 1}, Dir::MM2S, 2, 2));   // a queue holds four tasks
  // A channel started by the configuration cannot also take per-command tasks.
  d.bd({1, 1}, 4, b);
  d.start({1, 1}, Dir::S2MM, 0, 4);
  CHECK_THROWS(d.run_start({1, 1}, Dir::S2MM, 0, 4));
  unsigned in = d.arg("in", ArgKind::In, 256);
  Bd s;
  s.len_words = 64;
  d.shim_transfer({1, 0}, Dir::MM2S, 0, 0, s, in, false);
  Program p = d.build();

  std::string pdi = list(p.pdi, true), full = list(p.txn_full, false), lean = list(p.txn_lean, false);
  auto at = [](const std::string& t, const char* s) { return t.find(s); };
  constexpr auto npos = std::string::npos;
  CHECK(at(pdi, "WRITE      c0r2 core.ACCUMULATOR_CONTROL = 0x00000002") != npos);
  CHECK(at(pdi, "WRITE      c1r2 core.ACCUMULATOR_CONTROL = 0x00000001") != npos);
  size_t acc13 = at(pdi, "WRITE      c1r3 core.ACCUMULATOR_CONTROL = 0x00000003");
  CHECK(acc13 != npos && pdi.find("c1r3 core.ACCUMULATOR_CONTROL", acc13 + 20) == npos);
  // Written before the cores are enabled; never by a transaction stream.
  CHECK(acc13 < at(pdi, "MASKWRITE  c1r3 core.CORE_CONTROL mask 0x00000001 = 0x00000001"));
  CHECK(at(full, "ACCUMULATOR_CONTROL") == npos && at(lean, "ACCUMULATOR_CONTROL") == npos);

  // The per-command tasks: in both streams, in call order, before the shim channel start; not in the PDI,
  // whose queue writes are only the configuration's starts.
  const char* q1 = "WRITE      c1r1 mem.MM2S2_QUEUE = 0x00060002";  // BD 2, repeat 7
  const char* q2 = "WRITE      c1r1 mem.MM2S2_QUEUE = 0x00000003";
  const char* q3 = "WRITE      c0r2 core.S2MM1_QUEUE = 0x00ff0005"; // BD 5, repeat 256
  for (const std::string* t : {&full, &lean}) {
    size_t a = at(*t, q1), b2 = at(*t, q2), c3 = at(*t, q3), shim = at(*t, "c1r0 shim.MM2S0_QUEUE");
    CHECK(a != npos && b2 != npos && c3 != npos && shim != npos);
    CHECK(a < b2 && b2 < shim && c3 < shim);
    size_t n = 0;
    for (size_t i = t->find("mem.MM2S2_QUEUE"); i != npos; i = t->find("mem.MM2S2_QUEUE", i + 1)) n++;
    CHECK(n == 4);
  }
  CHECK(at(pdi, "MM2S2_QUEUE") == npos && at(pdi, "core.S2MM1_QUEUE") == npos);
  CHECK(at(pdi, "WRITE      c1r1 mem.S2MM0_QUEUE = 0x00000004") != npos);
  // Channels with per-command tasks are reset (then released) by the PDI and the full stream, not the lean one.
  const char* reset = "MASKWRITE  c1r1 mem.MM2S2_CTRL mask 0x00000002 = 0x00000002";
  const char* release = "MASKWRITE  c1r1 mem.MM2S2_CTRL mask 0x00000002 = 0x00000000";
  CHECK(at(pdi, reset) != npos && at(pdi, reset) < at(pdi, release));
  CHECK(at(full, reset) != npos && at(full, reset) < at(full, release) && at(full, release) < at(full, q1));
  CHECK(at(full, "MASKWRITE  c0r2 core.S2MM1_CTRL mask 0x00000002 = 0x00000002") != npos);
  CHECK(at(lean, "mem.MM2S2_CTRL") == npos && at(lean, "core.S2MM1_CTRL") == npos);
  // build() refuses a per-command task on an undefined BD.
  Design e(1);
  e.run_start({0, 1}, Dir::S2MM, 0, 7);
  CHECK_THROWS(e.build());
}

static void test_adapter() {
  Bd bd;
  bd.len_words = 16;
  // A design that does not take (A in, B in, C out) is refused.
  LoopbackOptions o;
  CHECK_THROWS(to_runtime_chain_program(make_loopback(o).build(), strix::npu::Shape::GdnIn, 256, 0));
  // A chain design: lean normal stream, full recovery, int16 C with the shift.
  {
    Design dc(8);
    const uint64_t a_bytes = strix::npu::chain_a_bytes(208), c_span = (207ull * 16800 + 1200) * 2;
    unsigned ca = dc.arg("A", ArgKind::In, a_bytes), cb = dc.arg("B", ArgKind::In, 3072000), cc = dc.arg("C", ArgKind::Out, c_span);
    dc.shim_transfer({0, 0}, Dir::MM2S, 0, 0, bd, ca, false);
    dc.shim_transfer({1, 0}, Dir::MM2S, 0, 0, bd, cb, false);
    dc.shim_transfer({0, 0}, Dir::S2MM, 0, 1, bd, cc, true);
    Program pc = dc.build();
    strix::npu::Program rc = to_runtime_chain_program(pc, strix::npu::Shape::GdnIn, 208, 6);
    CHECK(rc.kind == strix::npu::ProgramKind::Chain && rc.streams_lean && rc.lean_after_load && rc.shift == 6);
    CHECK(rc.streams[0] == pc.txn_lean && rc.recovery[0] == pc.txn_full && rc.c_type == strix::npu::CType::Int16);
    CHECK(rc.pitch == 16800 && rc.panels == 14 && rc.c_span == c_span && rc.c_offset[13] == 13 * 2400 && rc.a_bytes == a_bytes);
    CHECK_THROWS(to_runtime_chain_program(pc, strix::npu::Shape::QsaIn, 208, 6));  // C span of another pitch
    CHECK_THROWS(to_runtime_chain_program(pc, strix::npu::Shape::GdnIn, 224, 6));
  }
}

// ---------------------------------------------------------------- round trips
// Parses a PDI, re-encodes it verbatim and through the writer (every BD decoded
// and encoded again, every route checked against the device model): the
// bytes must come back identical.
static void round_trip_pdi(const std::string& name, const std::vector<uint8_t>& bytes) {
  std::string err, text;
  ListStats st;
    Pdi pdi;
    std::vector<CdoCmd> cmds;
    bool ok = pdi_parse(bytes, &pdi, &err) && cdo_parse(pdi.cdo, &cmds, &err);
    CHECK(ok);
    if (!ok) {
      std::printf("  %s: %s\n", name.c_str(), err.c_str());
      return;
    }
    // 1. Verbatim re-encode of the parsed structures.
    CHECK(cdo_encode(cmds) == pdi.cdo && pdi_build(pdi) == bytes);
    // 2. Rebuild through the writer's own calls: the NOPs are dropped and
    //    must come back from the alignment rule alone.
    // 3. Every BD is decoded to fields and encoded again; every circuit
    //    connection must be one the device model allows.
    CdoWriter w;
    size_t bds = 0, routes = 0;
    for (const CdoCmd& c : cmds) {
      Tile t = addr_tile(c.addr);
      TileKind k = tile_kind(t);
      uint32_t off = addr_offset(c.addr);
      switch (c.kind) {
        case CdoCmd::Write: {
          w.write(c.addr, c.value);
          uint32_t sb = limits(k).switch_base;
          if (off >= sb && off < sb + 4 * port_total(k, true) && (c.value >> 30) == 2) {
            Port m, s;
            bool known = port_from_index(k, (off - sb) / 4, true, &m) && port_from_index(k, c.value & 0x7F, false, &s);
            CHECK(known && connection_legal(k, s, m));
            routes++;
          }
          break;
        }
        case CdoCmd::MaskWrite: w.mask_write(c.addr, c.mask, c.value); break;
        case CdoCmd::BlockWrite: {
          std::vector<uint32_t> data = c.data;
          if (off >= limits(k).bd_base && off < limits(k).bd_base + 0x20u * limits(k).bds) {
            Bd bd;
            CHECK(decode_bd(k, c.data, &bd));
            data = encode_bd(k, bd);
            bds++;
          }
          w.block_write(c.addr, data);
          break;
        }
        case CdoCmd::Nop: break;
        case CdoCmd::Other: CHECK(false); break;
      }
    }
    Pdi rebuilt = pdi;
    rebuilt.cdo = w.words();
    CHECK(pdi_build(rebuilt) == bytes);
    CHECK(list_pdi(bytes, &text, &st, &err) && st.complete());
    std::printf("  %-18s %7zu bytes: %zu commands (%zu BDs, %zu routes) rebuilt byte-identical: %s\n", name.c_str(),
                bytes.size(), cmds.size(), bds, routes, pdi_build(rebuilt) == bytes ? "yes" : "NO");
}

// The same for a transaction stream.
static void round_trip_txn(const std::string& name, const std::vector<uint8_t>& bytes) {
  std::string err, text;
  ListStats st;
    TxnHeader h;
    std::vector<TxnOp> ops;
    bool ok = txn_parse(bytes, &h, &ops, &err);
    CHECK(ok);
    if (!ok) {
      std::printf("  %s: %s\n", name.c_str(), err.c_str());
      return;
    }
    CHECK(txn_encode(h, ops) == bytes);
    // Rebuild through the writer's own calls (the block-write tile field is
    // derived from the address) with every BD re-encoded from its fields.
    TxnWriter w(h);
    size_t bds = 0, ctrl_bit0 = 0;
    for (const TxnOp& op : ops) {
      Tile t = addr_tile(op.addr);
      TileKind k = tile_kind(t);
      uint32_t off = addr_offset(op.addr);
      switch (op.kind) {
        case TxnOp::Write: w.write(op.addr, op.value); break;
        case TxnOp::MaskWrite:
          w.mask_write(op.addr, op.value, op.mask);
          if (k == TileKind::Core && off >= reg::kCoreDmaCtrl && off < reg::kCoreDmaCtrl + 0x20 && op.mask == 1) ctrl_bit0++;
          break;
        case TxnOp::MaskPoll: w.mask_poll(op.addr, op.value, op.mask); break;
        case TxnOp::BlockWrite: {
          std::vector<uint32_t> data = op.data;
          if (off >= limits(k).bd_base && off < limits(k).bd_base + 0x20u * limits(k).bds) {
            Bd bd;
            CHECK(decode_bd(k, op.data, &bd));
            data = encode_bd(k, bd);
            bds++;
          }
          w.block_write(op.addr, data);
          break;
        }
        case TxnOp::Sync: w.sync({op.col, op.row}, Dir(op.dir), op.channel, op.ncol, op.nrow); break;
        case TxnOp::DdrPatch:
          w.ddr_patch(op.addr, op.arg_index, op.arg_plus);
          CHECK(op.arg_index < kTxnMaxArgs && t.row == 0 && (off & 0x1F) == 4);
          break;
      }
    }
    CHECK(w.bytes() == bytes);
    CHECK(list_txn(bytes, &text, &st, &err));
    // The reference streams set bit 0 of the compute tiles' DMA channel
    // control registers, which aie-rt's AIE2P register map does not
    // define. Nothing else may be outside the model.
    CHECK(st.words == st.words_decoded && st.unknown_registers == 0 && st.unknown_commands == 0 && st.undefined_fields == ctrl_bit0);
    std::printf("  %-18s %7zu bytes: %zu ops (%zu BDs, %zu patches) rebuilt byte-identical: %s; outside the model: %zu "
                "writes of DMA CTRL bit 0\n",
                name.c_str(), bytes.size(), ops.size(), bds, st.patches, w.bytes() == bytes ? "yes" : "NO", st.undefined_fields);
  
}

// Round trips of the library's own designs: every loopback depth, the layout
// patterns, and a design with a cascade and per-command channel starts.
static void test_round_trip() {
  std::vector<std::pair<std::string, Program>> built;
  for (LoopbackDepth d : {LoopbackDepth::Shim, LoopbackDepth::MemTile, LoopbackDepth::CoreDma}) {
    LoopbackOptions o;
    o.depth = d;
    built.emplace_back("loopback-" + std::to_string(int(d)), make_loopback(o).build());
  }
  for (LayoutPattern lp : {LayoutPattern::Split, LayoutPattern::CBlock}) {
    LoopbackOptions o;
    o.depth = LoopbackDepth::MemTile;
    set_layout_pattern(o, lp);
    built.emplace_back("pattern-" + std::to_string(int(lp)), make_loopback(o).build());
  }
  {
    Design d(2);
    d.place_program({0, 2}, std::vector<uint32_t>{1, 2, 3, 4});
    d.place_program({1, 2}, std::vector<uint32_t>{1, 2, 3, 4});
    d.cascade({0, 2}, false, true);
    d.cascade({1, 2}, true, false);
    built.emplace_back("cascade", d.build());
  }
  for (const auto& [name, p] : built) {
    round_trip_pdi(name + ".pdi", p.pdi);
    round_trip_txn(name + ".full", p.txn_full);
    round_trip_txn(name + ".lean", p.txn_lean);
  }
}

int main() {
  struct T {
    const char* name;
    std::function<void()> fn;
  };
  std::vector<T> tests = {
      {"device", test_device},       {"cdo_pdi", test_cdo_pdi}, {"txn", test_txn},
      {"bd", test_bd},               {"router", test_router},   {"elf", test_elf},
      {"loopback", test_loopback},   {"loopback_pattern", test_loopback_pattern}, {"design_errors", test_design_errors},
      {"cascade_run_start", test_cascade_run_start}, {"adapter", test_adapter}, {"round_trip", test_round_trip},
  };
  for (const T& t : tests) {
    int before = g_failed;
    try {
      t.fn();
    } catch (const std::exception& e) {
      g_failed++;
      std::printf("  FAIL %s: unexpected exception: %s\n", t.name, e.what());
    }
    std::printf("%s %s\n", g_failed == before ? "PASS" : "FAIL", t.name);
  }
  std::printf("%d checks, %d failed\n", g_checks, g_failed);
  return g_failed ? 1 : 0;
}
