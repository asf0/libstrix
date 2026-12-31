// SPDX-License-Identifier: GPL-3.0-only
// Host-only tests of the chain GEMM: the shape rules, the host layouts, the
// array configuration (limits, routes, PDI / transaction streams) and the
// array model (exact results, known-bad configurations caught, timing).
// No device access.
//
//   gemm_tests                       everything; the tests that place the core ELFs need
//                                    STRIX_NPU_CHAIN_ELF_DIR (configured or in the environment)
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "../../aie/listing.h"
#include "../../kernels/chain_abi.h"
#include "../../kernels/chain_sched.h"
#include "../bringup.h"
#include "../gemm_design.h"
#include "../model/array_model.h"

using namespace strix::npu;
using namespace strix::npu::gemm;
using aie::Dir;
using aie::Tile;
using aie::TileKind;

static int g_failed = 0, g_checks = 0;
#define CHECK(...)                                                         \
  do {                                                                     \
    g_checks++;                                                            \
    if (!(__VA_ARGS__)) {                                                  \
      g_failed++;                                                          \
      std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
    }                                                                      \
  } while (0)
#define CHECK_THROWS(expr)                                                        \
  do {                                                                            \
    bool threw = false;                                                           \
    try {                                                                         \
      (void)(expr);                                                               \
    } catch (const aie::Error&) {                                                 \
      threw = true;                                                               \
    }                                                                             \
    g_checks++;                                                                   \
    if (!threw) {                                                                 \
      g_failed++;                                                                 \
      std::printf("  FAIL %s:%d: no Error from %s\n", __FILE__, __LINE__, #expr); \
    }                                                                             \
  } while (0)

static std::string elf_dir() {
  if (const char* e = std::getenv("STRIX_NPU_CHAIN_ELF_DIR")) return e;
  return STRIX_NPU_CHAIN_ELF_DIR;
}

static Shape shape(uint32_t rows, uint32_t k = 2560, uint32_t shift = 0) {
  Shape s;
  s.rows = rows, s.k = k, s.shift = shift;
  return s;
}

static const uint32_t kRowSizes[] = {16, 2048, 4096, 8192, 16384};

// ---------------------------------------------------------------- shapes and layouts
static void test_shape() {
  Shape s = shape(8192);
  CHECK(s.kc() == 40 && s.groups() == 512 && s.steps() == 1742);
  CHECK(s.a_bytes() == 1742ull * 12288 && s.b_bytes() == 3072000 && s.c_bytes() == (8191ull * 1200 + 1200) * 2);
  s.pitch = 16800;
  CHECK(s.c_bytes() == (8191ull * 16800 + 1200) * 2);
  CHECK(shape(16).steps() == 40 && shape(16384).steps() == 3450);
  CHECK_THROWS(shape(8).check());
  CHECK_THROWS(shape(24).check());
  CHECK_THROWS(shape(256, 384).check());   // K below 8 chunks
  CHECK_THROWS(shape(256, 3328).check());  // two column tiles of B do not fit a mem tile
  CHECK_THROWS(shape(256, 2560, 32).check());
  Shape p = shape(256);
  p.pitch = 1199;
  CHECK_THROWS(p.check());
  p.pitch = 1201;
  CHECK_THROWS(p.check());
  for (uint32_t r : kRowSizes) shape(r).check();
  for (uint32_t k : {512u, 640u, 768u, 896u, 1024u, 1536u, 3200u}) shape(256, k).check();
}

// Every (row group pair, K chunk) is worked on in exactly one step by one slot, within the command.
static void test_schedule() {
  for (uint32_t rows : {16u, 192u, 208u, 2048u, 8192u})
    for (uint32_t k : {512u, 640u, 768u, 1024u, 1536u, 2560u, 3200u}) {
      Shape s = shape(rows, k);
      std::vector<int> seen(uint64_t(s.groups()) * s.kc(), 0);
      int64_t outside = 0;
      bool slot_ok = true;
      for (uint32_t n = 0; n < s.steps(); n++)
        for (unsigned j = 0; j < kSlots; j++) {
          int64_t e = slot_group(s, n, j);
          if (e < 0) continue;
          if (uint64_t(e) >= s.groups()) outside++;
          else seen[uint64_t(e) * s.kc() + n % s.kc()]++;
          slot_ok &= uint64_t(e) % kSlots == j;
        }
      bool once = outside == 0 && slot_ok;
      for (int v : seen) once &= v == 1;
      CHECK(once);
      // A group's chunks run in consecutive steps starting at chunk 0, so the slot's sums are whole.
      bool starts = true;
      for (uint32_t e = 0; e < s.groups(); e++) {
        unsigned j = e % kSlots;
        uint32_t first = s.kc() * (e / kSlots) + slot_offset(j, s.kc());
        starts &= slot_group(s, first, j) == int64_t(e) && first % s.kc() == slot_offset(j, s.kc());
      }
      CHECK(starts);
    }
}

// pack_a puts A[row][k] where the core reads it: invert the layout and compare; idle slots are zero.
static void test_pack_a() {
  Shape s = shape(208, 1536);
  std::vector<int8_t> a(uint64_t(s.rows) * s.k);
  std::mt19937 rng(7);
  for (auto& v : a) v = int8_t(rng() | 1);  // never zero
  std::vector<uint8_t> out(s.a_bytes(), 0xEE);
  pack_a(s, a.data(), out.data());
  const uint64_t stream = uint64_t(s.steps()) * (kAStepBytes / 2);
  bool ok = true;
  std::vector<int> used(a.size(), 0);
  for (unsigned band = 0; band < kBands; band++)
    for (uint32_t n = 0; n < s.steps(); n++)
      for (unsigned off = 0; off < kAStepBytes; off++) {
        unsigned g = off / 16, ch = g % 2;
        uint8_t byte = out[(band * 2 + ch) * stream + uint64_t(n) * (kAStepBytes / 2) + (g / 2) * 16 + off % 16];
        unsigned j = off / 512, kb = (off % 512) / 64, i = (off % 64) / 8, kk = off % 8;
        int64_t e = slot_group(s, n, j);
        if (e < 0) {
          ok &= byte == 0;
          continue;
        }
        uint64_t row = uint64_t(e) * 16 + 8 * band + i, col = uint64_t(n % s.kc()) * kChunkK + 8 * kb + kk;
        ok &= int8_t(byte) == a[row * s.k + col];
        used[row * s.k + col]++;
      }
  CHECK(ok);
  bool once = true;
  for (int u : used) once &= u == 1;
  CHECK(once);
}

// pack_b: the 5120-byte core image of (column tile, chunk) at its place in the B argument.
static void test_pack_b() {
  Shape s = shape(16, 1536);
  std::vector<int8_t> b(uint64_t(s.k) * kPanelN);
  std::mt19937 rng(9);
  for (auto& v : b) v = int8_t(rng());
  std::vector<uint8_t> out(s.b_bytes(), 0xEE);
  pack_b(s, b.data(), out.data());
  bool ok = true;
  for (unsigned ct = 0; ct < kColTiles; ct++) {
    unsigned col = (ct + 1) / 2, first = col ? 2 * col - 1 : 0, count = col ? 2 : 1, t = ct - first;
    for (uint32_t c = 0; c < s.kc(); c++) {
      const uint8_t* image = out.data() + uint64_t(first) * s.kc() * kBChunkBytes + (uint64_t(c) * count + t) * kBChunkBytes;
      for (unsigned off = 0; off < kBChunkBytes; off++) {
        unsigned blk = off / 64, pair = blk / 16, kb = (blk / 2) % 8, sh = blk % 2, kk = (off % 64) / 8, j = off % 8;
        uint64_t row = uint64_t(c) * kChunkK + 8 * kb + kk, n = ct * kTn + 16 * pair + 8 * sh + j;
        ok &= int8_t(image[off]) == b[row * kPanelN + n];
      }
    }
  }
  CHECK(ok);
}

// c_index: row-major with the pitch, or block-major; every element once, inside c_bytes.
static void test_c_layout() {
  for (uint32_t pitch : {1200u, 16800u, 0u}) {
    Shape s = shape(48);
    s.pitch = pitch ? pitch : kPanelN;
    s.c_row_major = pitch != 0;
    std::set<uint64_t> seen;
    bool inside = true;
    for (uint32_t r = 0; r < s.rows; r++)
      for (uint32_t c = 0; c < kPanelN; c++) {
        uint64_t i = c_index(s, r, c);
        inside &= i + 2 <= s.c_bytes() && (!pitch || i == (uint64_t(r) * pitch + c) * 2);
        seen.insert(i);
      }
    CHECK(inside && seen.size() == uint64_t(s.rows) * kPanelN);
    if (!pitch) CHECK(s.c_bytes() == 48ull * 2400 && c_index(s, 8, 80) == 3 * 2560 + 1280);
    std::vector<uint8_t> c(s.c_bytes());
    for (size_t i = 0; i < c.size(); i++) c[i] = uint8_t(i * 31 + 7);
    std::vector<int16_t> u(uint64_t(s.rows) * kPanelN);
    unpack_c(s, c.data(), u.data());
    int16_t v;
    std::memcpy(&v, &c[c_index(s, 47, 1199)], 2);
    CHECK(u.back() == v);
  }
}

// ---------------------------------------------------------------- array configuration
static void test_array_limits() {
  for (uint32_t rows : kRowSizes)
    for (uint32_t k : {1536u, 2560u, 3200u}) {
      Shape s = shape(rows, k);
      Array a = make_array(s);
      std::map<Tile, std::set<unsigned>> bds, locks;
      bool fit = true, unique = true;
      for (const BdDef& b : a.bds) {
        TileKind kind = aie::tile_kind(b.tile);
        unique &= bds[b.tile].insert(b.id).second;  // one definition per id
        aie::encode_bd(kind, b.bd);                 // every field fits (throws otherwise)
        uint64_t last = b.bd.addr + 4ull * b.bd.len_words;
        if (b.bd.dim[0].wrap == 4 && b.bd.dim[1].step == 8) last = b.bd.addr + 8ull * b.bd.len_words - 16;  // split halves
        if (b.bd.iter_wrap > 1) last += 4ull * b.bd.iter_step * (b.bd.iter_wrap - 1);
        if (kind == TileKind::Mem) fit &= b.bd.addr >= aie::kMemOwnAddr && last <= aie::kMemOwnAddr + aie::reg::kMemDataBytes;
        if (kind == TileKind::Core) {
          fit &= last <= aie::reg::kCoreDataBytes;
          if (tile_role(b.tile) == Role::Store) fit &= last <= 3 * CHAIN_A_RING_STRIDE;
          else fit &= b.bd.addr >= CHAIN_B0_OFFSET;  // the DMA never touches the parameters or the C slots
        }
        if (b.bd.lock_acq) locks[b.tile].insert(b.bd.lock_acq_id);
        if (b.bd.lock_rel_value) locks[b.tile].insert(b.bd.lock_rel_id);
      }
      CHECK(fit && unique);
      bool values = true;
      for (const LockInit& l : a.locks) {
        values &= l.value <= 63;
        locks[l.tile].insert(aie::tile_kind(l.tile) == TileKind::Mem ? l.id + aie::kMemOwnLock : l.id);
      }
      CHECK(values);
      for (const auto& [t, ids] : bds) {
        TileKind kind = aie::tile_kind(t);
        if (kind == TileKind::Core) CHECK(ids.size() == (tile_role(t) == Role::Store ? 6u : 4u + CHAIN_OUT_RING) && *ids.rbegin() < 16);
        if (kind == TileKind::Mem) CHECK(ids.size() <= 22 && *ids.rbegin() < 48);
      }
      for (const auto& [t, ids] : locks) {
        TileKind kind = aie::tile_kind(t);
        if (kind == TileKind::Core) CHECK(*ids.rbegin() < 16);
        if (kind == TileKind::Mem) CHECK(*ids.begin() >= aie::kMemOwnLock && *ids.rbegin() < aie::kMemOwnLock + 16);
      }
      // Mem tile channels run BDs of their half of the table; a queue holds four tasks.
      std::map<std::pair<Tile, int>, unsigned> queued;
      for (const Start& st : a.starts) {
        if (aie::tile_kind(st.channel.tile) == TileKind::Mem) CHECK((st.bd >= 24) == (st.channel.ch % 2 == 1));
        if (st.per_command) queued[{st.channel.tile, int(st.channel.dir) * 8 + st.channel.ch}]++;
        CHECK(st.repeat >= 1 && st.repeat <= 256);
      }
      for (const auto& [ch, n] : queued) CHECK(n <= 4);
      CHECK(a.mem_out[3] + kOutBytes <= aie::reg::kMemDataBytes);
      // Channels per mem tile: 6 MM2S (4 B replay, 2 output) and 5 S2MM; column 0 holds one column tile.
      std::map<std::pair<Tile, int>, std::set<unsigned>> ch;
      for (const Net& n : a.nets) {
        ch[{n.source.tile, 1}].insert(n.source.ch);
        for (const Channel& c : n.sinks) ch[{c.tile, 0}].insert(c.ch);
      }
      for (unsigned col = 1; col < aie::kCols; col++)
        CHECK(ch[{Tile{uint8_t(col), 1}, 1}].size() == 6 && ch[{Tile{uint8_t(col), 1}, 0}].size() == 5);
      CHECK(ch[{Tile{0, 1}, 1}].size() == 3 && ch[{Tile{0, 1}, 0}].size() == 3);
    }
}

// The routes of a built design: every sink traced back to its source, no master driven twice, column 0's
// upward lanes; the PDI and both streams fully explained by the device model; the ELF loader.
static void test_design(const Elfs& elfs) {
  for (uint32_t rows : kRowSizes) {
    Shape s = shape(rows);
    s.pitch = 16800;
    Array a = make_array(s);
    aie::Design d = make_design(a, elfs);
    aie::Program p = d.build();
    std::map<std::pair<Tile, int>, aie::Port> driver;  // (tile, master index) -> slave
    bool once = true, legal = true;
    for (const aie::Hop& h : d.connections()) {
      int mi = aie::port_index(aie::tile_kind(h.tile), h.master, true);
      once &= driver.emplace(std::make_pair(h.tile, mi), h.slave).second;
      legal &= aie::connection_legal(aie::tile_kind(h.tile), h.slave, h.master);
    }
    CHECK(once && legal);
    bool traced = true;
    unsigned longest = 0;
    for (const Net& n : a.nets) {
      aie::Endpoint src = aie::dma_source(n.source.tile, n.source.ch);
      for (const Channel& sink : n.sinks) {
        aie::Endpoint dst = aie::dma_sink(sink.tile, sink.ch);
        Tile t = dst.tile;
        aie::Port m = dst.port;
        unsigned hops = 0;
        bool reached = false;
        while (hops < 64) {
          auto it = driver.find({t, aie::port_index(aie::tile_kind(t), m, true)});
          if (it == driver.end()) break;
          aie::Port sl = it->second;
          hops++;
          if (t == src.tile && sl == src.port) {
            reached = true;
            break;
          }
          Tile u = t;
          aie::PortKind back;
          switch (sl.kind) {
            case aie::PortKind::South: u.row--, back = aie::PortKind::North; break;
            case aie::PortKind::North: u.row++, back = aie::PortKind::South; break;
            case aie::PortKind::West: u.col--, back = aie::PortKind::East; break;
            case aie::PortKind::East: u.col++, back = aie::PortKind::West; break;
            default: hops = 64, back = aie::PortKind::Core; break;
          }
          t = u, m = aie::Port{back, sl.n};
        }
        traced &= reached;
        longest = std::max(longest, hops);
      }
    }
    CHECK(traced);
    CHECK(longest <= 12);
    // The A streams of band 1 do not climb column 0: the shortest free paths go up columns 2 and 3 and west
    // along row 3, so column 0's mem tile carries only two upward streams besides its own B replay.
    unsigned north0 = 0;
    for (const aie::Hop& h : d.connections())
      if (h.tile == Tile{0, 1} && h.master.kind == aie::PortKind::North) north0++;
    CHECK(north0 <= 6);
    for (const std::vector<uint8_t>* img : {&p.pdi, &p.txn_full, &p.txn_lean}) {
      std::string text, err;
      aie::ListStats st;
      bool ok = img == &p.pdi ? aie::list_pdi(*img, &text, &st, &err) : aie::list_txn(*img, &text, &st, &err);
      CHECK(ok && st.complete());
      if (img != &p.pdi) continue;
      // The ELF loader: one program block per worker at PC 0 with the generated size, no data segment;
      // the cascade direction of every worker; the parameters.
      size_t blocks = 0, acc = 0;
      bool sizes = true;
      for (size_t i = text.find("core.PROGRAM[0x0]"); i != std::string::npos; i = text.find("core.PROGRAM[0x0]", i + 1)) {
        blocks++;
        std::string line = text.substr(i, text.find('\n', i) - i);
        bool known = false;
        for (unsigned bytes : {CHAIN_PROGRAM_BYTES_HEADW, CHAIN_PROGRAM_BYTES_HEADN, CHAIN_PROGRAM_BYTES_MEMBER, CHAIN_PROGRAM_BYTES_TAIL})
          known |= line.find(" " + std::to_string(bytes / 4) + " words") != std::string::npos;
        sizes &= known;
      }
      for (size_t i = text.find("ACCUMULATOR_CONTROL = 0x00000003"); i != std::string::npos;
           i = text.find("ACCUMULATOR_CONTROL = 0x00000003", i + 1))
        acc++;
      CHECK(blocks == kWorkers && sizes && acc == kWorkers);
      CHECK(text.find("core.PROGRAM[0x") == text.find("core.PROGRAM[0x0]"));  // nothing loaded elsewhere
      CHECK(text.find("core.DATA[0x0]") != std::string::npos);
    }
    // One buffer patch per shim transfer: 8 B fills, 4 A streams, 15 C strips.
    CHECK(p.patches_lean.size() == 27 && p.patches_full.size() == 27 && p.args.size() == 3);
    CHECK(p.args[0].bytes == s.a_bytes() && p.args[1].bytes == s.b_bytes() && p.args[2].bytes == s.c_bytes());
  }
  CHECK(build_program(shape(2048), elfs).pdi == make_design(make_array(shape(2048)), elfs).build().pdi);
  // Variable-rows and variable-shift share one identical PDI (single hardware context).
  {
    const aie::Program p16 = build_program(shape(16, 2560, 2), elfs);
    const aie::Program p208 = build_program(shape(208, 2560, 7), elfs);
    Shape s4096 = shape(4096, 2560, 9);
    s4096.pitch = 16800;
    const aie::Program p4096 = build_program(s4096, elfs);
    CHECK(p16.pdi == p208.pdi && p208.pdi == p4096.pdi);
    CHECK(p16.txn_lean != p208.txn_lean && p208.txn_lean != p4096.txn_lean);
  }
  // The 4-column slice: 14 workers with the cascade set, nothing outside columns 0..3, clean listings.
  {
    Shape sl = shape(256, 2560, 6);
    sl.cols = 4, sl.pitch = 560;
    aie::Program ps = build_program(sl, elfs);
    std::string text, err;
    aie::ListStats st;
    CHECK(aie::list_pdi(ps.pdi, &text, &st, &err) && st.complete());
    size_t acc = 0;
    for (size_t i = text.find("ACCUMULATOR_CONTROL = 0x00000003"); i != std::string::npos;
         i = text.find("ACCUMULATOR_CONTROL = 0x00000003", i + 1))
      acc++;
    CHECK(acc == 14);
    for (const char* col : {"c4r", "c5r", "c6r", "c7r"}) CHECK(text.find(col) == std::string::npos);
    CHECK(aie::list_txn(ps.txn_lean, &text, &st, &err) && st.complete() && ps.patches_lean.size() == 4 + 4 + 7);
  }
  // Block-major C builds too, and differs only in the worker output BDs and the shim C transfers.
  Shape bm = shape(2048);
  bm.c_row_major = false;
  aie::Program pb = build_program(bm, elfs), pr = build_program(shape(2048), elfs);
  std::string text, err;
  aie::ListStats st;
  CHECK(aie::list_pdi(pb.pdi, &text, &st, &err) && st.complete() && pb.pdi.size() == pr.pdi.size() && pb.pdi != pr.pdi);
  CHECK(aie::list_txn(pb.txn_lean, &text, &st, &err) && st.complete() && pb.args[2].bytes == bm.c_bytes());
}

// build_lean_stream matches build_program(...).txn_lean byte-for-byte across shapes.
static void test_build_lean_stream(const Elfs& elfs) {
  CHECK_THROWS(build_lean_stream(shape(8)));
  for (uint32_t cols : {4u, 8u}) {
    for (bool c_row_major : {true, false}) {
      std::vector<uint8_t> ref_pdi;
      for (uint32_t rows : {16u, 64u, 192u, 208u, 256u, 2048u}) {
        for (uint32_t k : {512u, 640u, 768u, 1024u, 1536u, 2048u, 2560u, 2816u, 3200u}) {
          for (uint32_t shift : {0u, 7u, 9u}) {
            for (uint32_t pitch : {1200u, 2400u, 16800u}) {
              Shape s = shape(rows, k, shift);
              s.cols = cols;
              s.pitch = pitch;
              s.c_row_major = c_row_major;
              const std::vector<uint8_t> fast = build_lean_stream(s);
              const aie::Program full = build_program(s, elfs);
              CHECK(fast == full.txn_lean);
              if (ref_pdi.empty())
                ref_pdi = full.pdi;
              else
                CHECK(full.pdi == ref_pdi);
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------- the model
struct Run {
  std::vector<int8_t> a, b;
  std::vector<uint8_t> pa, pb, c;
};
static Run inputs(const Shape& s, uint64_t seed, int range = 256) {
  Run r;
  std::mt19937_64 rng(seed);
  r.a.resize(uint64_t(s.rows) * s.k), r.b.resize(uint64_t(s.k) * kPanelN);
  for (auto& v : r.a) v = int8_t(int(rng() % range) - range / 2);
  for (auto& v : r.b) v = int8_t(int(rng() % range) - range / 2);
  r.pa.resize(s.a_bytes()), r.pb.resize(s.b_bytes()), r.c.assign(s.c_bytes(), 0xA5);
  pack_a(s, r.a.data(), r.pa.data());
  pack_b(s, r.b.data(), r.pb.data());
  return r;
}
static size_t mismatches(const Shape& s, const Run& r) {
  std::vector<int16_t> got(uint64_t(s.rows) * kPanelN), want(got.size());
  unpack_c(s, r.c.data(), got.data());
  reference(s, r.a.data(), r.b.data(), want.data());
  size_t bad = 0;
  for (size_t i = 0; i < got.size(); i++) bad += got[i] != want[i];
  return bad;
}

static void test_model_exact() {
  struct Case {
    uint32_t rows, k, shift, pitch;
    int range;
    bool row_major;
  } cases[] = {
      {192, 1536, 4, 1200, 256, true},   // two passes of the slot table, rounding
      {208, 2560, 0, 1260, 256, true},   // shift 0: sums beyond int16 saturate; a wider pitch
      {64, 3200, 0, 1200, 8, true},      // shift 0, small values: the int16 equals the int32 sum
      {192, 1536, 7, 1200, 256, false},  // block-major C
      {16, 512, 3, 1200, 256, true},     // Stage 3C: K=512 (3 slots/phase, 1 live group)
      {192, 512, 4, 1200, 256, true},    // Stage 3C: K=512 (12 groups, multi-pass)
      {208, 512, 4, 1200, 256, true},    // Stage 3C: K=512 (13 groups, partial tail phase)
      {192, 640, 4, 1200, 256, true},    // Stage 3C: K=640 (mixed 2/3 slots/phase)
      {208, 768, 4, 1200, 256, true},    // Stage 3C: K=768 (2 slots/phase, partial tail)
      {208, 1024, 5, 1200, 256, true},   // Stage 3C: K=1024 (mixed 1/2 slots/phase)
  };
  for (const Case& cs : cases) {
    Shape s = shape(cs.rows, cs.k, cs.shift);
    s.pitch = cs.pitch, s.c_row_major = cs.row_major;
    model::ArrayModel m(make_array(s), model::Params{});
    for (uint64_t cmd = 0; cmd < 2; cmd++) {  // the second command starts where the first left the array
      Run r = inputs(s, 100 * cs.rows + cmd, cs.range);
      model::CommandResult res = m.run(r.pa, r.pb, r.c);
      CHECK(res.completed && res.errors.empty());
      for (const std::string& e : res.errors) std::printf("    %s\n", e.c_str());
      CHECK(mismatches(s, r) == 0);
      bool steps = true;
      for (const model::CoreStats& c : res.cores) steps &= c.steps == s.steps();
      CHECK(steps);
      if (s.pitch > kPanelN) CHECK(r.c[c_index(s, 0, kPanelN)] == 0xA5);  // columns past the panel untouched
    }
  }
}

// The model is not vacuous: the two configuration bugs fixed in make_array are caught.
static void test_model_catches() {
  Shape s = shape(192, 1536, 4);
  // (1) The A/B split written as "advance by step 1 after every wrap of dimension 0" instead of
  //     "address = sum of index * step": the 16-byte groups land in the wrong places.
  Array a = make_array(s);
  for (BdDef& b : a.bds)
    if (b.bd.dim[0].wrap == 4 && b.bd.dim[1].step == 8) b.bd.dim[1].step = 5;
  {
    model::ArrayModel m(a, model::Params{});
    Run r = inputs(s, 5);
    model::CommandResult res = m.run(r.pa, r.pb, r.c);
    CHECK(!res.completed || mismatches(s, r) > 0);
  }
  // (2) Column 0's mem tile without a receiver for row 4's output (the S2MM loop started at channel 2):
  //     the worker's staging area is never drained and the command never completes.
  a = make_array(s);
  Channel row4{Tile{0, 1}, Dir::S2MM, 1};
  std::erase_if(a.starts, [&](const Start& st) { return st.channel == row4; });
  for (Net& n : a.nets)
    if (n.source == Channel{Tile{0, 4}, Dir::MM2S, 0}) n.sinks = {row4};  // connected, never started
  {
    model::Params p;
    p.deadlock_cycles = 20000;
    model::ArrayModel m(a, p);
    Run r = inputs(s, 6);
    model::CommandResult res = m.run(r.pa, r.pb, r.c);
    CHECK(!res.completed && !res.errors.empty());
  }
}

static void test_model_timing() {
  Shape s = shape(2048);
  model::Params p;
  p.compute = false;
  p.banks = false;  // the cycle facts of the programs alone (with bank arbitration the period is ~1.2 % longer)
  model::ArrayModel m(make_array(s), p);
  std::vector<uint8_t> a(s.a_bytes()), b(s.b_bytes()), c(s.c_bytes());
  model::CommandResult r = m.run(a, b, c);
  CHECK(r.completed && r.errors.empty());
  const auto& ss = r.step_start;
  CHECK(ss.size() >= s.steps());
  size_t i0 = ss.size() / 4, i1 = 3 * ss.size() / 4;
  double period = double(ss[i1] - ss[i0]) / double(i1 - i0);
  // Steady state: the heads' step period (960 cycles of VMACs and the step boundary's lock window) plus
  // their conversion for 12 of every kc steps.
  double expect = CHAIN_STEP_PERIOD_HEADW + CHAIN_CONV_CYCLES_HEADW * double(kSlots) / s.kc();
  if (!(period > expect - 1 && period < expect + 2)) std::printf("  steady-state period %.2f, expected %.2f\n", period, expect);
  CHECK(period > expect - 1 && period < expect + 2);
  // The first K pass waits for B (3 MB through the DDR port and one stream per column).
  CHECK(double(ss[s.kc()] - ss[0]) > 2 * s.kc() * expect);
  CHECK(r.ddr_read_bytes == s.a_bytes() + s.b_bytes() && r.ddr_write_bytes == uint64_t(s.rows) * kPanelN * 2);
}

// ---------------------------------------------------------------- conversion and shift choice
static void test_srs_shift() {
  CHECK(srs16(5, 1) == 3 && srs16(-5, 1) == -2 && srs16(4, 0) == 4 && srs16(1 << 20, 0) == 32767 && srs16(-(1 << 20), 0) == -32768);
  CHECK(srs16(32767, 0) == 32767 && srs16(65534, 1) == 32767 && srs16(65535, 1) == 32767 && srs16(-65536, 1) == -32768);
  CHECK(shift_for(0) == 0 && shift_for(32767) == 0 && shift_for(32768) == 1 && shift_for(65534) == 1 && shift_for(65535) == 2);
  // Worst case of K 2560 with codes in [-127, 127]: 41,290,240 needs 11.
  CHECK(shift_for(127ull * 127 * 2560) == 11);
  for (uint64_t m : {1ull, 1000ull, 70000ull, 41290240ull, 1ull << 40}) {
    unsigned sh = shift_for(m);
    CHECK(srs16(int64_t(m), sh) < 32767 || (int64_t(m) + ((int64_t(1) << sh) >> 1)) >> sh == 32767);
    CHECK(srs16(-int64_t(m), sh) > -32768 || (-int64_t(m) + ((int64_t(1) << sh) >> 1)) >> sh == -32768);
    if (sh) CHECK((int64_t(m) + ((int64_t(1) << (sh - 1)) >> 1)) >> (sh - 1) > 32767);  // one less saturates
  }
}

// ---------------------------------------------------------------- the bring-up designs
// The column slice: roles, sizes, exact results in the model with garbage in A's idle-slot bytes.
static void test_slice() {
  Shape s = shape(192, 1536, 5);
  s.cols = 4, s.pitch = 600;
  s.check();
  CHECK(s.col_tiles() == 7 && s.panel_n() == 560 && s.workers() == 14 && s.b_bytes() == 7ull * 1536 * 80);
  CHECK(tile_role(Tile{3, 5}, 4) == Role::Tail && tile_role(Tile{3, 5}) == Role::Member && tile_role(Tile{4, 4}, 4) == Role::None);
  Shape bad = s;
  bad.cols = 3;
  CHECK_THROWS(bad.check());
  bad = s, bad.pitch = 558;
  CHECK_THROWS(bad.check());
  Array a = make_array(s);
  CHECK(a.cores.size() == 14 && a.args.size() == 3 && a.args[2].bytes == s.c_bytes());
  bool inside = true;
  for (const BdDef& b : a.bds) inside &= b.tile.col < 4;
  for (const Transfer& t : a.transfers) inside &= t.channel.tile.col < 4;
  CHECK(inside);
  model::ArrayModel m(a, model::Params{});
  for (uint64_t cmd = 0; cmd < 2; cmd++) {
    Run r = inputs(s, 77 + cmd);
    // Bytes of idle slots are don't-care: fill them with noise.
    std::vector<uint8_t> zero(s.a_bytes(), 0);
    std::vector<int8_t> ones(r.a.size(), 1);
    pack_a(s, ones.data(), zero.data());  // nonzero exactly where pack_a puts data
    std::mt19937 rng(3);
    for (size_t i = 0; i < zero.size(); i++)
      if (!zero[i]) r.pa[i] = uint8_t(rng());
    model::CommandResult res = m.run(r.pa, r.pb, r.c);
    CHECK(res.completed && res.errors.empty());
    for (const std::string& e : res.errors) std::printf("    %s\n", e.c_str());
    CHECK(mismatches(s, r) == 0);
    CHECK(r.c[c_index(s, 0, 560)] == 0xA5 && r.c[c_index(s, 0, 560) + 1] == 0xA5);  // the rest of the row untouched
  }
}

static void test_probe() {
  ProbeOptions o;
  o.passes = 2;
  Array a = make_stream_probe(o);
  CHECK(a.cores.empty() && a.args.size() == 2 && a.args[0].bytes == 8ull * 40 * 5120 && a.args[1].bytes == 8ull * 2 * 10240);
  CHECK(probe_words_per_channel(o) == 3ull * 40 * 640);
  // Limits: queues of at most four tasks, BD ids and locks inside the tables.
  std::map<std::pair<Tile, int>, unsigned> queued;
  for (const Start& st : a.starts) {
    CHECK(st.per_command && st.repeat >= 1 && st.repeat <= 256);
    if (aie::tile_kind(st.channel.tile) == TileKind::Mem) CHECK((st.bd >= 24) == (st.channel.ch % 2 == 1));
    queued[{st.channel.tile, int(st.channel.dir) * 8 + st.channel.ch}]++;
  }
  for (const auto& [ch, n] : queued) CHECK(n <= 4);
  for (const BdDef& b : a.bds) {
    aie::encode_bd(aie::tile_kind(b.tile), b.bd);
    CHECK(b.id < aie::limits(aie::tile_kind(b.tile)).bds);
  }
  CHECK_THROWS(make_stream_probe(ProbeOptions{{0}, 41, 1}));
  CHECK_THROWS(make_stream_probe(ProbeOptions{{0}, 40, 256}));
  CHECK_THROWS(make_stream_probe(ProbeOptions{{0}, 40, 39}));  // 1600 chunks: more than four tasks
  CHECK_THROWS(make_stream_probe(ProbeOptions{{3, 1}, 40, 1}));
  // Builds, routes, decodes; the PDI does not depend on the number of passes.
  aie::Program p = make_design(a, Elfs{}).build();
  for (const std::vector<uint8_t>* img : {&p.pdi, &p.txn_full, &p.txn_lean}) {
    std::string text, err;
    aie::ListStats st;
    bool ok = img == &p.pdi ? aie::list_pdi(*img, &text, &st, &err) : aie::list_txn(*img, &text, &st, &err);
    CHECK(ok && st.complete());
  }
  CHECK(p.patches_lean.size() == 24);
  ProbeOptions o2 = o;
  o2.passes = 7;
  aie::Program p2 = make_design(make_stream_probe(o2), Elfs{}).build();
  CHECK(p2.pdi == p.pdi && p2.txn_lean != p.txn_lean);
  o2.passes = 0;
  CHECK(make_design(make_stream_probe(o2), Elfs{}).build().pdi == p.pdi);
  // The model: exact data, and the per-pass time gives the configured stream rate.
  for (double rate : {1.0, 0.8}) {
    model::Params mp;
    mp.stream_words_per_cycle = rate;
    uint64_t cycles[2];
    for (int i = 0; i < 2; i++) {
      ProbeOptions q;
      q.cols = {0, 5}, q.passes = i ? 6 : 1;
      Array arr = make_stream_probe(q);
      std::vector<uint8_t> in(arr.args[0].bytes), out(arr.args[1].bytes, 0xA5);
      std::mt19937 rng(11 + i);
      for (auto& v : in) v = uint8_t(rng());
      model::ArrayModel m(arr, mp);
      std::span<uint8_t> args[2] = {in, out};
      model::CommandResult r = m.run(args);
      CHECK(r.completed && r.errors.empty() && out == probe_expected(q, in));
      cycles[i] = r.cycles;
    }
    double measured = 5.0 * 40 * 640 / double(cycles[1] - cycles[0]);
    CHECK(measured > 0.97 * rate && measured < 1.03 * rate);
  }
  // Pass images: each pass replays the next tenth of the buffer, and the BD's iteration count carries over
  // to the next command of a lean stream (the model continues like one). A wrong count of passes is seen.
  {
    ProbeOptions q;
    q.cols.assign(1, 2u), q.images = 10, q.passes = 3;
    CHECK(probe_words_per_channel(q) == (40ull + 3 * 4) * 640);
    ProbeOptions bad = q;
    bad.images = 8;  // parts of 5 chunks: odd
    CHECK_THROWS(make_stream_probe(bad));
    // The same command three times on one model (it continues like a lean stream): 0, 3, 6 passes before.
    model::ArrayModel m(make_stream_probe(q), model::Params{});
    uint64_t before = 0;
    for (uint32_t np : {1u, 2u, 3u}) {
      Array arr = make_stream_probe(q);
      std::vector<uint8_t> in(arr.args[0].bytes), out(arr.args[1].bytes, 0xA5);
      std::mt19937 rng(np + unsigned(before));
      for (auto& v : in) v = uint8_t(rng());
      std::span<uint8_t> args[2] = {in, out};
      model::CommandResult r = m.run(args);
      CHECK(r.completed && r.errors.empty() && out == probe_expected(q, in, before));
      CHECK(out != probe_expected(q, in, before + 1));
      before += q.passes;
    }
  }
}

int main() {
  struct T {
    const char* name;
    std::function<void()> fn;
  };
  std::vector<T> tests = {
      {"shape", test_shape},
      {"schedule", test_schedule},
      {"pack_a", test_pack_a},
      {"pack_b", test_pack_b},
      {"c_layout", test_c_layout},
      {"array_limits", test_array_limits},
      {"model_exact", test_model_exact},
      {"model_catches", test_model_catches},
      {"model_timing", test_model_timing},
      {"srs_shift", test_srs_shift},
      {"slice", test_slice},
      {"probe", test_probe},
  };
  std::string dir = elf_dir();
  bool have_elfs = false;
  Elfs elfs;
  if (!dir.empty()) {
    try {
      elfs = load_elfs(dir);
      have_elfs = true;
    } catch (const aie::Error&) {
    }
  }
  if (have_elfs) {
    tests.push_back({"design", [&] { test_design(elfs); }});
    tests.push_back({"build_lean_stream", [&] { test_build_lean_stream(elfs); }});
  }
  for (const T& t : tests) {
    int before = g_failed;
    try {
      t.fn();
    } catch (const std::exception& e) {
      g_failed++;
      std::printf("  FAIL %s: unexpected exception: %s\n", t.name, e.what());
    }
    std::printf("%s %s\n", g_failed == before ? "PASS" : "FAIL", t.name);
    std::fflush(stdout);
  }
  if (!have_elfs) std::printf("SKIP design (set STRIX_NPU_CHAIN_ELF_DIR to the directory of gemm_chain_*.elf)\n");
  std::printf("%d checks, %d failed\n", g_checks, g_failed);
  return g_failed ? 1 : 0;
}
