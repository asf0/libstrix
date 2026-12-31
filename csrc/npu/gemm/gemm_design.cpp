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
// Fixed mem-tile B layout for all K = 512..3200 (kc <= 50):
// 2 * 50 * 5120 + 4 * 1280 = 517,120 B <= 524,288 B, so the PDI is 100%
// independent of K (zero context switches across mixed-K chains).
constexpr uint32_t kMaxMemKc = 50;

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
  if (k % (2 * kChunkK) || kc() < CHAIN_KC_MIN || kc() > CHAIN_KC_MAX) throw Error("gemm: K must be a multiple of 128, 512..7936");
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
  a.mem_b[1] = kMaxMemKc * kBChunkBytes;
  for (unsigned i = 0; i < 4; i++) a.mem_out[i] = 2 * kMaxMemKc * kBChunkBytes + i * kOutBytes;

  std::vector<uint32_t> params(CHAIN_PARAM_WORDS, 0);
  params[CHAIN_PARAM_STEPS] = steps, params[CHAIN_PARAM_SHIFT] = s.shift, params[CHAIN_PARAM_KC] = kc;
  params[CHAIN_PARAM_GROUPS] = s.groups();
  for (unsigned j = 0; j < kSlots; j++) {
    const unsigned p = slot_offset(j, kc);
    params[CHAIN_TAB_INIT + p] |= (1u << j);
    if (params[CHAIN_TAB_CONV + p] == 0)
      params[CHAIN_TAB_CONV + p] = (CHAIN_DM_BASE + CHAIN_C_OFFSET + j * CHAIN_SLOT_BYTES) | 1u;
    else
      params[CHAIN_TAB_CONV + p] += 1u;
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
      // 3-buffer staging ring in window 3 (0xe000, 0xe800, 0xf000): each buffer
      // holds 10 blocks of 8x8 int16 (block nb at 128 * nb); read it row by row:
      // word 4 * nb + q of row i at 32 * nb + 4 * i + q.
      for (unsigned r = 0; r < CHAIN_OUT_RING; r++) {
        Bd o;
        o.addr = CHAIN_OUT_OFFSET + r * CHAIN_OUT_STRIDE, o.len_words = kOutBytes / 4;
        if (s.c_row_major) o.dim[0] = {1, 4}, o.dim[1] = {32, kTn / 8}, o.dim[2] = {4, 0};
        acquire(o, CHAIN_LOCK_OUT_READY);
        release(o, CHAIN_LOCK_OUT_DONE);
        chain(o, 4 + (r + 1) % CHAIN_OUT_RING);
        a.bds.push_back({t, 4 + r, o});
      }
      a.locks.push_back({t, CHAIN_LOCK_OUT_READY, 0});
      a.locks.push_back({t, CHAIN_LOCK_OUT_DONE, CHAIN_LOCK_OUT_DONE_INIT});
      a.starts.push_back({out(t, 0), 4, 1, false});
    }

  // ---- mem tiles: B resident and replayed, output joined ----
  const uint32_t passes = (steps - kc) / kc, rest = (steps - kc) % kc;
  for (unsigned col = 0; col < cols; col++) {
    Tile mem{uint8_t(col), 1}, shim{uint8_t(col), 0};
    const unsigned first = col ? 0 : 1;  // column 0 has only the bottom rows' column tile
    // Fill: per K chunk the top tile's image, then the bottom tile's.
    // Written per command so a single PDI serves any K in 512..3200.
    for (unsigned t = first; t < 2; t++) {
      Bd b;
      b.addr = aie::kMemOwnAddr + a.mem_b[t], b.len_words = kBChunkBytes / 4;
      b.iter_step = kBChunkBytes / 4, b.iter_wrap = kc;
      release(b, aie::kMemOwnLock + lock_fill(t));
      if (t == 0) chain(b, 21);
      a.bds.push_back({mem, 20 + t, b, true});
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
    // All replay BDs depend on kc / rest and are written per command so the PDI is invariant across K.
    for (unsigned t = first; t < 2; t++)
      for (unsigned c = 0; c < 2; c++) {
        unsigned ch = 2 * t + c, bd = (c ? 24 : 0) + 3 * t;
        Bd guarded = half(aie::kMemOwnAddr + a.mem_b[t], c, kBChunkBytes);
        guarded.iter_step = kBChunkBytes / 4, guarded.iter_wrap = kc;
        acquire(guarded, aie::kMemOwnLock + (c ? lock_next(t) : lock_fill(t)));
        if (c == 0) release(guarded, aie::kMemOwnLock + lock_next(t));
        a.bds.push_back({mem, bd, guarded, true});
        a.starts.push_back({out(mem, ch), bd, kc, true});
        a.bds.push_back({mem, bd + 1, half(aie::kMemOwnAddr + a.mem_b[t], c, kc * kBChunkBytes), true});
        if (passes) a.starts.push_back({out(mem, ch), bd + 1, passes, true});
        if (rest) {
          a.bds.push_back({mem, bd + 2, half(aie::kMemOwnAddr + a.mem_b[t], c, rest * kBChunkBytes), true});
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
  std::erase_if(d.bds, [](const BdDef& b) { return b.per_command; });
  for (CoreDef& c : d.cores) c.write_run_params = false;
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
    // Keep the PDI 100% independent of per-command rows, K, and shift by placing
    // zero placeholders in PDI data memory and writing [steps, shift, kc, groups,
    // TAB_CONV[0..kc-1]] and TAB_INIT[0..kc-1] per command.
    std::vector<uint32_t> pdi_params(c.params.size(), 0);
    d.write_data(c.tile, CHAIN_PARAM_OFFSET, pdi_params);
    if (c.write_run_params && c.params.size() >= CHAIN_PARAM_WORDS) {
      const uint32_t kc = c.params[CHAIN_PARAM_KC];
      d.run_write_data(c.tile, CHAIN_PARAM_OFFSET,
                       std::span<const uint32_t>(c.params.data(), 4 + kc));
      d.run_write_data(c.tile, CHAIN_PARAM_OFFSET + 4 * CHAIN_TAB_INIT,
                       std::span<const uint32_t>(c.params.data() + CHAIN_TAB_INIT, kc));
    }
    d.cascade(c.tile, true, true);  // from the west, to the east
  }
  for (const LockInit& l : a.locks) d.lock(l.tile, l.id, l.value);
  for (const BdDef& b : a.bds) {
    if (b.per_command)
      d.run_bd(b.tile, b.id, b.bd);
    else
      d.bd(b.tile, b.id, b.bd);
  }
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

std::vector<uint8_t> build_lean_stream(const Shape& s, bool include_k_state) {
  s.check();
  const unsigned cols = s.cols;
  const uint32_t kc = s.kc(), steps = s.steps();
  const uint32_t passes = (steps - kc) / kc, rest = (steps - kc) % kc;
  const uint32_t mem_b[2] = {0, kMaxMemKc * kBChunkBytes};

  std::vector<uint32_t> hdr_conv(include_k_state ? (4 + kc) : 4, 0);
  std::vector<uint32_t> tab_init;
  hdr_conv[CHAIN_PARAM_STEPS] = steps;
  hdr_conv[CHAIN_PARAM_SHIFT] = s.shift;
  hdr_conv[CHAIN_PARAM_KC] = kc;
  hdr_conv[CHAIN_PARAM_GROUPS] = s.groups();
  if (include_k_state) {
    tab_init.assign(kc, 0);
    for (unsigned j = 0; j < kSlots; j++) {
      const unsigned p = slot_offset(j, kc);
      tab_init[p] |= (1u << j);
      if (hdr_conv[CHAIN_TAB_CONV + p] == 0)
        hdr_conv[CHAIN_TAB_CONV + p] = (CHAIN_DM_BASE + CHAIN_C_OFFSET + j * CHAIN_SLOT_BYTES) | 1u;
      else
        hdr_conv[CHAIN_TAB_CONV + p] += 1u;
    }
  }

  aie::TxnWriter out;

  // 1. run_data_: sorted by Tile (col, row). Every worker tile gets either the
  //    4-word header (when K did not change) or [header, TAB_CONV] + TAB_INIT.
  for (unsigned col = 0; col < cols; col++) {
    for (unsigned row = aie::kFirstCoreRow; row < aie::kRows; row++) {
      const Tile t{uint8_t(col), uint8_t(row)};
      if (tile_role(t, cols) == Role::Store) continue;
      out.block_write(aie::tile_addr(t, CHAIN_PARAM_OFFSET), hdr_conv);
      if (include_k_state) out.block_write(aie::tile_addr(t, CHAIN_PARAM_OFFSET + 4 * CHAIN_TAB_INIT), tab_init);
    }
  }

  // 2. run_bds_: sorted by Tile (col, row), then BD id ascending.
  // When `include_k_state` is false, guarded / bd+1 / fill 20..21 are already
  // resident for this K, so only `bd+2` (rows-dependent `rest`) needs writing.
  auto emit_mem_bd = [&](Tile mem, unsigned bd_id, const Bd& desc) {
    out.block_write(aie::tile_addr(mem, aie::bd_offset(aie::TileKind::Mem, bd_id)),
                    aie::encode_bd(aie::TileKind::Mem, desc));
  };
  if (include_k_state || rest) {
    for (unsigned col = 0; col < cols; col++) {
      const Tile mem{uint8_t(col), 1};
      const unsigned first = col ? 0 : 1;
      for (unsigned t = first; t < 2; t++) {
        const unsigned bd = 3 * t;
        if (include_k_state) {
          Bd guarded = half(aie::kMemOwnAddr + mem_b[t], 0, kBChunkBytes);
          guarded.iter_step = kBChunkBytes / 4, guarded.iter_wrap = kc;
          acquire(guarded, aie::kMemOwnLock + lock_fill(t));
          release(guarded, aie::kMemOwnLock + lock_next(t));
          emit_mem_bd(mem, bd, guarded);
          emit_mem_bd(mem, bd + 1, half(aie::kMemOwnAddr + mem_b[t], 0, kc * kBChunkBytes));
        }
        if (rest) emit_mem_bd(mem, bd + 2, half(aie::kMemOwnAddr + mem_b[t], 0, rest * kBChunkBytes));
      }
      if (include_k_state) {
        for (unsigned t = first; t < 2; t++) {
          Bd fill_bd;
          fill_bd.addr = aie::kMemOwnAddr + mem_b[t], fill_bd.len_words = kBChunkBytes / 4;
          fill_bd.iter_step = kBChunkBytes / 4, fill_bd.iter_wrap = kc;
          release(fill_bd, aie::kMemOwnLock + lock_fill(t));
          if (t == 0) chain(fill_bd, 21);
          emit_mem_bd(mem, 20 + t, fill_bd);
        }
      }
      for (unsigned t = first; t < 2; t++) {
        const unsigned bd = 24 + 3 * t;
        if (include_k_state) {
          Bd guarded = half(aie::kMemOwnAddr + mem_b[t], 1, kBChunkBytes);
          guarded.iter_step = kBChunkBytes / 4, guarded.iter_wrap = kc;
          acquire(guarded, aie::kMemOwnLock + lock_next(t));
          emit_mem_bd(mem, bd, guarded);
          emit_mem_bd(mem, bd + 1, half(aie::kMemOwnAddr + mem_b[t], 1, kc * kBChunkBytes));
        }
        if (rest) emit_mem_bd(mem, bd + 2, half(aie::kMemOwnAddr + mem_b[t], 1, rest * kBChunkBytes));
      }
    }
  }

  // 3. run_starts_: in make_array order (per col: fill S2MM 4, then replay MM2S t outer, c inner).
  for (unsigned col = 0; col < cols; col++) {
    const Tile mem{uint8_t(col), 1};
    const unsigned first = col ? 0 : 1;
    out.write(aie::tile_addr(mem, aie::dma_queue_offset(aie::TileKind::Mem, Dir::S2MM, 4)),
              aie::dma_queue_word(aie::TileKind::Mem, 20 + first, kc, false));
    for (unsigned t = first; t < 2; t++) {
      for (unsigned c = 0; c < 2; c++) {
        const unsigned ch = 2 * t + c;
        const unsigned bd = (c ? 24 : 0) + 3 * t;
        const uint32_t q_addr = aie::tile_addr(mem, aie::dma_queue_offset(aie::TileKind::Mem, Dir::MM2S, ch));
        out.write(q_addr, aie::dma_queue_word(aie::TileKind::Mem, bd, kc, false));
        if (passes) out.write(q_addr, aie::dma_queue_word(aie::TileKind::Mem, bd + 1, passes, false));
        if (rest) out.write(q_addr, aie::dma_queue_word(aie::TileKind::Mem, bd + 2, 1, false));
      }
    }
  }

  // 4. transfers_: S2MM (C output) before MM2S (B fills, then A streams), in make_array order.
  constexpr unsigned kTokenControllerId = 15;
  auto emit_transfer = [&](Tile shim, Dir dir, unsigned ch, unsigned bd_id, Bd desc, unsigned arg, bool wait) {
    const uint32_t ctrl = aie::tile_addr(shim, aie::dma_ctrl_offset(aie::TileKind::Shim, dir, ch));
    if (wait) out.mask_write(ctrl, kTokenControllerId << 8, 0x1Fu << 8);
    const uint64_t addr_off = desc.addr;
    desc.addr = 0;
    const uint32_t bd = aie::tile_addr(shim, aie::bd_offset(aie::TileKind::Shim, bd_id));
    out.block_write(bd, aie::encode_bd(aie::TileKind::Shim, desc));
    out.ddr_patch(bd + 4, arg, addr_off);
    out.write(ctrl + 4, aie::dma_queue_word(aie::TileKind::Shim, bd_id, 1, wait));
  };

  const uint32_t pitch_words = s.pitch / 2;
  for (unsigned col = 0; col < cols; col++) {
    const Tile shim{uint8_t(col), 0};
    const unsigned first = col ? 0 : 1;
    for (unsigned t = first; t < 2; t++) {
      Bd c;
      const uint32_t ct = col ? 2 * col - 1 + t : 0;
      c.len_words = s.rows * (kTn / 2);
      if (s.c_row_major) {
        c.addr = uint64_t(ct) * kTn * 2;
        c.dim[0] = {1, kTn / 2}, c.dim[1] = {pitch_words, 16}, c.dim[2] = {16 * pitch_words, 0};
      } else {
        c.addr = uint64_t(ct) * s.groups() * (kBands * kOutBytes);
      }
      emit_transfer(shim, Dir::S2MM, t, 2 + t, c, 2, true);
    }
  }
  for (unsigned col = 0; col < cols; col++) {
    const Tile shim{uint8_t(col), 0};
    const unsigned first = col ? 0 : 1;
    Bd fill;
    fill.addr = uint64_t(col ? 2 * col - 1 : 0) * kc * kBChunkBytes;
    fill.len_words = (2 - first) * kc * (kBChunkBytes / 4);
    emit_transfer(shim, Dir::MM2S, 0, 0, fill, 1, false);
  }
  for (unsigned band = 0; band < kBands; band++) {
    for (unsigned ch = 0; ch < 2; ch++) {
      const Tile shim{uint8_t(2 * band + ch), 0};
      Bd b;
      b.addr = uint64_t(2 * band + ch) * steps * (kAStepBytes / 2);
      b.len_words = steps * (kAStepBytes / 8);
      emit_transfer(shim, Dir::MM2S, 1, 1, b, 0, false);
    }
  }

  // 5. merge_sync waits: sorted by (dir, channel, col) and merged across contiguous columns.
  out.sync(Tile{1, 0}, Dir::S2MM, 0, cols - 1, 1);
  out.sync(Tile{0, 0}, Dir::S2MM, 1, cols, 1);
  return out.bytes();
}

}  // namespace strix::npu::gemm
