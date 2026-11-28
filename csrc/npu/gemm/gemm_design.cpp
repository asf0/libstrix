// SPDX-License-Identifier: GPL-3.0-only
#include "gemm_design.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "../kernels/chain_abi.h"

namespace strix::npu::gemm {

using aie::Bd;
using aie::Dir;
using aie::Error;
using aie::Tile;

static_assert(kTn == CHAIN_TN && kSlots == CHAIN_SLOTS && kGroupRows == CHAIN_GROUP_ROWS && kChunkK == CHAIN_CHUNK_K);
static_assert(kBChunkBytes == CHAIN_B_BYTES && kAStepBytes == CHAIN_A_STEP_BYTES && kOutBytes == CHAIN_OUT_BYTES);

namespace {
constexpr unsigned kCols = aie::kCols;
constexpr uint32_t kMemBytes = aie::reg::kMemDataBytes;

// Mem tile locks (own ids). B: the fill releases kLockFill(t) once per K
// chunk, channel 0 of column tile t takes it and hands kLockNext(t) to
// channel 1. Output buffer i (S2MM channel i): empty / full.
constexpr unsigned lock_fill(unsigned t) { return 2 * t; }
constexpr unsigned lock_next(unsigned t) { return 2 * t + 1; }
constexpr unsigned lock_out_empty(unsigned i) { return 8 + 2 * i; }
constexpr unsigned lock_out_full(unsigned i) { return 9 + 2 * i; }

// A buffer filled by two channels: channel c carries the 16-byte groups
// with (offset / 16) % 2 == c, i.e. 4 words, skip 4 words. BD addressing is
// address = sum over dimensions of index * step (mlir-aie AIEOps.td, dma_bd
// "DMA Data Layout Transformations"): word w at 8 * (w / 4) + w % 4.
Bd half(uint64_t addr, unsigned channel, uint32_t bytes) { return split_bd(addr, channel, bytes); }
void acquire(Bd& b, unsigned id) { b.lock_acq = true, b.lock_acq_id = uint8_t(id), b.lock_acq_value = -1; }
void release(Bd& b, unsigned id) { b.lock_rel_id = uint8_t(id), b.lock_rel_value = 1; }
void chain(Bd& b, unsigned next) { b.use_next = true, b.next = uint8_t(next); }

std::vector<uint8_t> read_file(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw Error("cannot read " + path);
  std::vector<uint8_t> out;
  uint8_t buf[4096];
  for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) out.insert(out.end(), buf, buf + n);
  std::fclose(f);
  return out;
}
}  // namespace

Bd split_bd(uint64_t addr, unsigned channel, uint32_t bytes) {
  Bd b;
  b.addr = addr + 16 * channel;
  b.len_words = bytes / 8;
  b.dim[0] = {1, 4};
  b.dim[1] = {8, 0};
  return b;
}

const char* role_name(Role r) {
  static const char* const n[] = {"none", "store", "headw", "headn", "member", "tail"};
  return n[unsigned(r)];
}

Role tile_role(Tile t, unsigned cols) {
  if (t.col >= cols || t.row < aie::kFirstCoreRow || t.row >= aie::kRows) return Role::None;
  if (tile_top(t)) return t.col == 0 ? Role::Store : t.col == 1 ? Role::HeadW : t.col == cols - 1 ? Role::Tail : Role::Member;
  return t.col == 0 ? Role::HeadN : t.col == cols - 1 ? Role::Tail : Role::Member;
}

uint32_t Shape::steps() const {
  uint32_t last = groups() - 1;
  return kc() * (last / kSlots) + slot_offset(last % kSlots, kc()) + kc();
}

void Shape::check() const {
  if (rows == 0 || rows % (kGroupRows * kBands)) throw Error("gemm: rows must be a positive multiple of 16");
  // Four columns at least: the four A streams leave from the shims of columns 0..3.
  if (cols < 4 || cols > kCols) throw Error("gemm: cols must be 4..8");
  if (k % (2 * kChunkK) || kc() < CHAIN_KC_MIN || kc() > CHAIN_KC_MAX) throw Error("gemm: K must be a multiple of 128, 1536..7936");
  if (2ull * k * kTn + 4 * kOutBytes > kMemBytes) throw Error("gemm: two column tiles of B do not fit a mem tile (K <= 3200)");
  if (kc() > 64) throw Error("gemm: a buffer descriptor iterates over at most 64 K chunks");
  if (shift > 31) throw Error("gemm: shift must be 0..31");
  if (pitch < panel_n() || pitch % 2 || pitch / 2 * 16ull > (1u << 20))
    throw Error("gemm: pitch must be even, panel_n().." + std::to_string(131072));
  if ((steps() - kc()) / kc() > 256) throw Error("gemm: too many rows for one command (B replay repeat count)");
}

unsigned shift_for(uint64_t max_abs) {
  for (unsigned s = 0; s < 31; s++) {
    // Both ends: (max + 2^(s-1)) >> s <= 32767 and (-max + 2^(s-1)) >> s >= -32768.
    const uint64_t half = (uint64_t(1) << s) >> 1;
    if (max_abs + half < (uint64_t(1) << (15 + s))) return s;
  }
  return 31;
}

int64_t slot_group(const Shape& s, uint32_t step, unsigned slot) {
  uint32_t off = slot_offset(slot, s.kc());
  if (step < off) return -1;
  uint64_t e = uint64_t((step - off) / s.kc()) * kSlots + slot;
  return e < s.groups() ? int64_t(e) : -1;
}

uint64_t c_index(const Shape& s, uint32_t row, uint32_t col) {
  if (s.c_row_major) return (uint64_t(row) * s.pitch + col) * 2;
  uint32_t e = row / 16, band = (row / 8) % 2, i = row % 8, ct = col / kTn, nb = (col % kTn) / 8, j = col % 8;
  return uint64_t(ct) * s.groups() * (kBands * kOutBytes) + uint64_t(e) * (kBands * kOutBytes) + band * kOutBytes +
         nb * 128 + i * 16 + j * 2;
}

void pack_a(const Shape& s, const int8_t* a, uint8_t* out) {
  const uint32_t steps = s.steps(), kc = s.kc();
  std::vector<uint8_t> image(kAStepBytes);
  for (unsigned band = 0; band < kBands; band++)
    for (uint32_t n = 0; n < steps; n++) {
      std::fill(image.begin(), image.end(), uint8_t(0));
      for (unsigned j = 0; j < kSlots; j++) {
        int64_t e = slot_group(s, n, j);
        if (e < 0) continue;
        const int8_t* rows = a + (uint64_t(e) * 16 + 8 * band) * s.k + uint64_t(n % kc) * kChunkK;
        for (unsigned kb = 0; kb < 8; kb++)
          for (unsigned i = 0; i < 8; i++)
            std::memcpy(&image[j * 512 + kb * 64 + 8 * i], rows + uint64_t(i) * s.k + 8 * kb, 8);
      }
      for (unsigned ch = 0; ch < 2; ch++) {
        uint8_t* stream = out + (uint64_t(band) * 2 + ch) * steps * (kAStepBytes / 2) + uint64_t(n) * (kAStepBytes / 2);
        for (unsigned g = ch; g < kAStepBytes / 16; g += 2) std::memcpy(stream + (g / 2) * 16, &image[g * 16], 16);
      }
    }
}

void pack_b(const Shape& s, const int8_t* b, uint8_t* out) {
  const uint32_t kc = s.kc(), n_panel = s.panel_n();
  for (unsigned col = 0; col < s.cols; col++) {
    unsigned first = col ? 2 * col - 1 : 0, count = col ? 2 : 1;
    uint8_t* base = out + uint64_t(first) * kc * kBChunkBytes;
    for (uint32_t c = 0; c < kc; c++)
      for (unsigned t = 0; t < count; t++) {
        uint8_t* image = base + (uint64_t(c) * count + t) * kBChunkBytes;
        unsigned ct = first + t;
        for (unsigned pair = 0; pair < kTn / 16; pair++)
          for (unsigned kb = 0; kb < 8; kb++)
            for (unsigned half_ = 0; half_ < 2; half_++)
              for (unsigned kk = 0; kk < 8; kk++)
                std::memcpy(image + ((pair * 8 + kb) * 2 + half_) * 64 + 8 * kk,
                            b + (uint64_t(c) * kChunkK + 8 * kb + kk) * n_panel + ct * kTn + 16 * pair + 8 * half_, 8);
      }
  }
}

void unpack_c(const Shape& s, const uint8_t* c, int16_t* out) {
  const uint32_t np = s.panel_n();
  for (uint32_t r = 0; r < s.rows; r++)
    for (uint32_t n = 0; n < np; n += 8) std::memcpy(out + uint64_t(r) * np + n, c + c_index(s, r, n), 16);
}

void reference(const Shape& s, const int8_t* a, const int8_t* b, int16_t* out) {
  const uint32_t np = s.panel_n();
  std::vector<int32_t> acc(np);
  for (uint32_t r = 0; r < s.rows; r++) {
    std::fill(acc.begin(), acc.end(), 0);
    for (uint32_t kk = 0; kk < s.k; kk++) {
      const int32_t av = a[uint64_t(r) * s.k + kk];
      const int8_t* bv = b + uint64_t(kk) * np;
      for (unsigned n = 0; n < np; n++) acc[n] += av * bv[n];
    }
    for (unsigned n = 0; n < np; n++) out[uint64_t(r) * np + n] = srs16(acc[n], s.shift);
  }
}

Array make_array(const Shape& s) {
  s.check();
  Array a;
  a.shape = s;
  a.args = {{"A", aie::ArgKind::In, s.a_bytes()}, {"B", aie::ArgKind::In, s.b_bytes()}, {"C", aie::ArgKind::Out, s.c_bytes()}};
  const unsigned cols = s.cols;
  const uint32_t kc = s.kc(), steps = s.steps();
  a.mem_b[0] = 0;
  a.mem_b[1] = kc * kBChunkBytes;
  for (unsigned i = 0; i < 4; i++) a.mem_out[i] = 2 * kc * kBChunkBytes + i * kOutBytes;

  std::vector<uint32_t> params(CHAIN_PARAM_WORDS, 0);
  params[CHAIN_PARAM_STEPS] = steps, params[CHAIN_PARAM_SHIFT] = s.shift, params[CHAIN_PARAM_KC] = kc;
  for (unsigned p = 0; p < CHAIN_KC_MAX; p++) params[CHAIN_TAB_INIT + p] = uint32_t(-1);
  for (unsigned j = 0; j < kSlots; j++) {
    params[CHAIN_TAB_CONV + slot_offset(j, kc)] = CHAIN_DM_BASE + CHAIN_C_OFFSET + j * CHAIN_SLOT_BYTES;
    params[CHAIN_TAB_INIT + slot_offset(j, kc)] = j;
  }

  auto in = [](Tile t, unsigned ch) { return Channel{t, Dir::S2MM, uint8_t(ch)}; };
  auto out = [](Tile t, unsigned ch) { return Channel{t, Dir::MM2S, uint8_t(ch)}; };

  // ---- compute tiles ----
  for (unsigned col = 0; col < cols; col++)
    for (unsigned row = aie::kFirstCoreRow; row < aie::kRows; row++) {
      Tile t{uint8_t(col), uint8_t(row)};
      Role role = tile_role(t, cols);
      if (role == Role::Store) {
        // Three A buffers, one 16 KiB window each, filled in turn by both channels; counting locks per
        // channel over the ring (chain_abi.h).
        for (unsigned ch = 0; ch < 2; ch++) {
          for (unsigned k = 0; k < CHAIN_A_RING; k++) {
            Bd b = half(k * CHAIN_A_RING_STRIDE, ch, kAStepBytes);
            acquire(b, CHAIN_LOCK_A_EMPTY(ch));
            release(b, CHAIN_LOCK_A_FULL(ch));
            chain(b, 3 * ch + (k + 1) % CHAIN_A_RING);
            a.bds.push_back({t, 3 * ch + k, b});
          }
          a.locks.push_back({t, unsigned(CHAIN_LOCK_A_EMPTY(ch)), CHAIN_LOCK_A_EMPTY_INIT});
          a.locks.push_back({t, unsigned(CHAIN_LOCK_A_FULL(ch)), 0});
          a.starts.push_back({in(t, ch), 3 * ch, 1, false});
        }
        a.locks.push_back({t, unsigned(CHAIN_LOCK_A_PASS), 0});
        continue;
      }
      a.cores.push_back({t, role, params});
      for (unsigned ch = 0; ch < 2; ch++) {
        for (unsigned buf = 0; buf < 2; buf++) {
          Bd b = half(buf ? CHAIN_B1_OFFSET : CHAIN_B0_OFFSET, ch, kBChunkBytes);
          acquire(b, CHAIN_LOCK_B_EMPTY(ch));
          release(b, CHAIN_LOCK_B_FULL(ch));
          chain(b, 2 * ch + 1 - buf);
          a.bds.push_back({t, 2 * ch + buf, b});
        }
        a.locks.push_back({t, unsigned(CHAIN_LOCK_B_EMPTY(ch)), CHAIN_LOCK_B_EMPTY_INIT});
        a.locks.push_back({t, unsigned(CHAIN_LOCK_B_FULL(ch)), 0});
        a.starts.push_back({in(t, ch), 2 * ch, 1, false});
      }
      // The staging area is 10 blocks of 8x8 int16 (block nb at 128 * nb); read it row by row: word
      // 4 * nb + q of row i at 32 * nb + 4 * i + q.
      Bd o;
      o.addr = CHAIN_OUT_OFFSET, o.len_words = kOutBytes / 4;
      if (s.c_row_major) o.dim[0] = {1, 4}, o.dim[1] = {32, kTn / 8}, o.dim[2] = {4, 0};
      acquire(o, CHAIN_LOCK_OUT_READY);
      release(o, CHAIN_LOCK_OUT_DONE);
      chain(o, 4);
      a.bds.push_back({t, 4, o});
      a.locks.push_back({t, CHAIN_LOCK_OUT_READY, 0});
      a.locks.push_back({t, CHAIN_LOCK_OUT_DONE, 1});
      a.starts.push_back({out(t, 0), 4, 1, false});
    }

  // ---- mem tiles: B resident and replayed, output joined ----
  const uint32_t passes = (steps - kc) / kc, rest = (steps - kc) % kc;
  for (unsigned col = 0; col < cols; col++) {
    Tile mem{uint8_t(col), 1}, shim{uint8_t(col), 0};
    const unsigned first = col ? 0 : 1;  // column 0 has only the bottom rows' column tile
    // Fill: per K chunk the top tile's image, then the bottom tile's.
    for (unsigned t = first; t < 2; t++) {
      Bd b;
      b.addr = aie::kMemOwnAddr + a.mem_b[t], b.len_words = kBChunkBytes / 4;
      b.iter_step = kBChunkBytes / 4, b.iter_wrap = kc;
      release(b, aie::kMemOwnLock + lock_fill(t));
      if (t == 0) chain(b, 21);
      a.bds.push_back({mem, 20 + t, b});
      a.locks.push_back({mem, lock_fill(t), 0});
      a.locks.push_back({mem, lock_next(t), 0});
    }
    a.starts.push_back({in(mem, 4), 20 + first, kc, true});
    a.nets.push_back({out(shim, 0), {in(mem, 4)}});
    Bd fill;
    fill.addr = uint64_t(col ? 2 * col - 1 : 0) * kc * kBChunkBytes;
    fill.len_words = (2 - first) * kc * (kBChunkBytes / 4);
    a.transfers.push_back({out(shim, 0), 0, 1, fill, false});
    // Replay: channel 2 * t + c sends channel c's half of column tile t, once guarded chunk by chunk behind
    // the fill, then whole passes, then the chunks of the last partial pass.
    for (unsigned t = first; t < 2; t++)
      for (unsigned c = 0; c < 2; c++) {
        unsigned ch = 2 * t + c, bd = (c ? 24 : 0) + 3 * t;
        Bd guarded = half(aie::kMemOwnAddr + a.mem_b[t], c, kBChunkBytes);
        guarded.iter_step = kBChunkBytes / 4, guarded.iter_wrap = kc;
        acquire(guarded, aie::kMemOwnLock + (c ? lock_next(t) : lock_fill(t)));
        if (c == 0) release(guarded, aie::kMemOwnLock + lock_next(t));
        a.bds.push_back({mem, bd, guarded});
        a.starts.push_back({out(mem, ch), bd, kc, true});
        if (passes) {
          a.bds.push_back({mem, bd + 1, half(aie::kMemOwnAddr + a.mem_b[t], c, kc * kBChunkBytes)});
          a.starts.push_back({out(mem, ch), bd + 1, passes, true});
        }
        if (rest) {
          a.bds.push_back({mem, bd + 2, half(aie::kMemOwnAddr + a.mem_b[t], c, rest * kBChunkBytes)});
          a.starts.push_back({out(mem, ch), bd + 2, 1, true});
        }
        Net net{out(mem, ch), {}};
        for (unsigned band = 0; band < kBands; band++)
          net.sinks.push_back(in(Tile{uint8_t(col), uint8_t((band ? 3 : 5) - t)}, c));
        a.nets.push_back(net);
      }
    // Output: S2MM channel i takes the worker of row 5 - i; MM2S 4 sends the top rows' blocks (band 0 then
    // band 1 per row group pair), MM2S 5 the bottom rows'.
    for (unsigned i = 0; i < 4; i++) {
      if (!col && i % 2 == 0) continue;  // column 0: rows 4 and 2 only (rows 5 and 3 are the A stores)
      Tile worker{uint8_t(col), uint8_t(5 - i)};
      Bd b;
      b.addr = aie::kMemOwnAddr + a.mem_out[i], b.len_words = kOutBytes / 4;
      acquire(b, aie::kMemOwnLock + lock_out_empty(i));
      release(b, aie::kMemOwnLock + lock_out_full(i));
      unsigned id = (i % 2 ? 32 : 8) + i / 2;
      chain(b, id);
      a.bds.push_back({mem, id, b});
      a.locks.push_back({mem, lock_out_empty(i), 1});
      a.locks.push_back({mem, lock_out_full(i), 0});
      a.starts.push_back({in(mem, i), id, 1, false});
      a.nets.push_back({out(worker, 0), {in(mem, i)}});
    }
    for (unsigned t = first; t < 2; t++) {
      unsigned base = t ? 30 : 6;
      for (unsigned band = 0; band < kBands; band++) {
        unsigned i = 2 * band + t;
        Bd b;
        b.addr = aie::kMemOwnAddr + a.mem_out[i], b.len_words = kOutBytes / 4;
        acquire(b, aie::kMemOwnLock + lock_out_full(i));
        release(b, aie::kMemOwnLock + lock_out_empty(i));
        chain(b, base + 1 - band);
        a.bds.push_back({mem, base + band, b});
      }
      a.starts.push_back({out(mem, 4 + t), base, 1, false});
      a.nets.push_back({out(mem, 4 + t), {in(shim, t)}});
      // Row-major: rows arrive in order (band 0's 8 rows of a pair, then band 1's), 40 words per row at the
      // column tile's offset, rows `pitch` apart. Block-major: one contiguous strip per column tile.
      Bd c;
      const uint32_t pitch_words = s.pitch / 2, ct = col ? 2 * col - 1 + t : 0;
      c.len_words = s.rows * (kTn / 2);
      if (s.c_row_major) {
        c.addr = uint64_t(ct) * kTn * 2;
        c.dim[0] = {1, kTn / 2}, c.dim[1] = {pitch_words, 16}, c.dim[2] = {16 * pitch_words, 0};
      } else {
        c.addr = uint64_t(ct) * s.groups() * (kBands * kOutBytes);
      }
      a.transfers.push_back({in(shim, t), 2 + t, 2, c, true});
    }
  }

  // ---- A: four shim streams into the two store tiles ----
  for (unsigned band = 0; band < kBands; band++)
    for (unsigned ch = 0; ch < 2; ch++) {
      Tile shim{uint8_t(2 * band + ch), 0}, store{0, uint8_t(band ? 3 : 5)};
      a.nets.push_back({out(shim, 1), {in(store, ch)}});
      Bd b;
      b.addr = uint64_t(2 * band + ch) * steps * (kAStepBytes / 2);
      b.len_words = steps * (kAStepBytes / 8);
      a.transfers.push_back({out(shim, 1), 1, 0, b, false});
    }
  return a;
}

void add_dump(Array& a, std::span<const Tile> tiles) {
  if (a.shape.cols > 4) throw Error("gemm dump: needs a slice of at most 4 columns (the shims of columns 4..7)");
  if (tiles.empty() || tiles.size() > kDumpMax) throw Error("gemm dump: 1..8 tiles");
  for (size_t i = 0; i < tiles.size(); i++) {
    const Tile t = tiles[i];
    if (t.col >= a.shape.cols || t.row < aie::kFirstCoreRow || t.row >= aie::kRows)
      throw Error("gemm dump: tile " + aie::tile_name(t) + " is not a compute tile of the slice");
    for (size_t j = 0; j < i; j++)
      if (tiles[j] == t) throw Error("gemm dump: tile " + aie::tile_name(t) + " named twice");
    for (unsigned h = 0; h < 2; h++) {
      Bd b;
      b.addr = h * (kDumpBytes / 2), b.len_words = kDumpBytes / 8;
      if (!h) chain(b, 15);
      a.bds.push_back({t, 14u + h, b});
    }
    const Tile shim{uint8_t(4 + i / 2), 0};
    a.nets.push_back({Channel{t, Dir::MM2S, 1}, {Channel{shim, Dir::S2MM, uint8_t(i % 2)}}});
    if (std::find(a.token_shims.begin(), a.token_shims.end(), shim) == a.token_shims.end()) a.token_shims.push_back(shim);
  }
}

Array dump_command(const Array& a, std::span<const Tile> tiles) {
  Array d = a;
  d.args = {a.args.at(0), a.args.at(1), {"D", aie::ArgKind::Out, uint64_t(tiles.size()) * kDumpBytes}};
  std::erase_if(d.starts, [](const Start& s) { return s.per_command; });
  d.transfers.clear();
  for (size_t i = 0; i < tiles.size(); i++) {
    d.starts.push_back({Channel{tiles[i], Dir::MM2S, 1}, 14, 1, true});
    Bd b;
    b.addr = i * kDumpBytes, b.len_words = kDumpBytes / 4;
    d.transfers.push_back({Channel{Tile{uint8_t(4 + i / 2), 0}, Dir::S2MM, uint8_t(i % 2)}, unsigned(i % 2), 2, b, true});
  }
  return d;
}

const std::vector<uint8_t>& Elfs::of(Role r) const {
  switch (r) {
    case Role::HeadW: return headw;
    case Role::HeadN: return headn;
    case Role::Member: return member;
    case Role::Tail: return tail;
    default: throw Error("gemm: no program for this role");
  }
}

Elfs load_elfs(const std::string& dir) {
  Elfs e;
  e.headw = read_file(dir + "/gemm_chain_headw.elf");
  e.headn = read_file(dir + "/gemm_chain_headn.elf");
  e.member = read_file(dir + "/gemm_chain_member.elf");
  e.tail = read_file(dir + "/gemm_chain_tail.elf");
  return e;
}

aie::Design make_design(const Array& a, const Elfs& elfs) {
  aie::Design d(kCols);
  d.set_merge_sync(true);
  for (const aie::ArgSpec& arg : a.args) d.arg(arg.name, arg.kind, arg.bytes);
  for (const CoreDef& c : a.cores) {
    d.place_elf(c.tile, elfs.of(c.role));
    d.write_data(c.tile, CHAIN_PARAM_OFFSET, c.params);
    d.cascade(c.tile, true, true);  // from the west, to the east
  }
  for (const LockInit& l : a.locks) d.lock(l.tile, l.id, l.value);
  for (const BdDef& b : a.bds) d.bd(b.tile, b.id, b.bd);
  for (const Start& s : a.starts) {
    if (s.per_command)
      d.run_start(s.channel.tile, s.channel.dir, s.channel.ch, s.bd, s.repeat);
    else
      d.start(s.channel.tile, s.channel.dir, s.channel.ch, s.bd, s.repeat);
  }
  // The A streams first: they end in column 0, whose lanes the B and output streams would otherwise take
  // (the router then sends band 1's A up columns 2 and 3 and west along row 3).
  std::vector<const Net*> order;
  for (const Net& n : a.nets)
    if (tile_role(n.sinks[0].tile, a.shape.cols) == Role::Store) order.push_back(&n);
  for (const Net& n : a.nets)
    if (tile_role(n.sinks[0].tile, a.shape.cols) != Role::Store) order.push_back(&n);
  for (const Net* n : order)
    for (const Channel& sink : n->sinks)
      d.connect(aie::dma_source(n->source.tile, n->source.ch), aie::dma_sink(sink.tile, sink.ch));
  for (const Transfer& t : a.transfers) d.shim_transfer(t.channel.tile, t.channel.dir, t.channel.ch, t.bd_id, t.bd, t.arg, t.wait);
  for (const Tile& t : a.token_shims) d.token_route(t);
  return d;
}

aie::Program build_program(const Shape& s, const Elfs& elfs) { return make_design(make_array(s), elfs).build(); }

}  // namespace strix::npu::gemm
