// SPDX-License-Identifier: GPL-3.0-only
#include "bringup.h"

#include <algorithm>
#include <cstring>

#include "../kernels/chain_abi.h"

namespace strix::npu::gemm {

using aie::Bd;
using aie::Dir;
using aie::Error;
using aie::Tile;

namespace {
constexpr unsigned kChunkWords = kBChunkBytes / 4;  // 1280
constexpr unsigned kTileOutBytes = 2 * kBChunkBytes;  // B buffers 0 and 1
// The GEMM's mem tile numbering for the bottom column tile (t = 1).
constexpr unsigned kLockFill = 2, kLockNext = 3, kFillBd = 21;
constexpr unsigned kLockDone = 10;  // compute tile: both channels finished (the GEMM uses 0..9)

void acquire(Bd& b, unsigned id, int value = -1) { b.lock_acq = true, b.lock_acq_id = uint8_t(id), b.lock_acq_value = int8_t(value); }
void release(Bd& b, unsigned id) { b.lock_rel_id = uint8_t(id), b.lock_rel_value = 1; }
void chain(Bd& b, unsigned next) { b.use_next = true, b.next = uint8_t(next); }

uint64_t chunks(const ProbeOptions& o) { return uint64_t(o.kc) + uint64_t(o.passes) * (o.kc / o.images); }

void check(const ProbeOptions& o) {
  if (o.cols.empty() || o.cols.size() > aie::kCols) throw Error("probe: 1..8 active columns");
  for (size_t i = 0; i < o.cols.size(); i++)
    if (o.cols[i] >= aie::kCols || (i && o.cols[i] <= o.cols[i - 1])) throw Error("probe: active columns must ascend within 0..7");
  if (o.kc < 2 || o.kc % 2 || o.kc > 50) throw Error("probe: kc must be even, 2..50");
  if (o.passes > 255) throw Error("probe: passes must be 0..255");
  if (o.images == 0 || o.kc % o.images || (o.kc / o.images) % 2 || o.images > 64)
    throw Error("probe: images must divide kc into even parts (1..64)");
  // A compute tile channel queues at most three loop tasks of 256 buffer pairs, then the final pair.
  if (chunks(o) / 2 - 1 > 3 * 256) throw Error("probe: kc + passes * kc / images must be at most 1538");
}
}  // namespace

uint64_t probe_words_per_channel(const ProbeOptions& o) { return chunks(o) * (kChunkWords / 2); }

Array make_stream_probe(const ProbeOptions& o) {
  check(o);
  Array a;
  a.shape.rows = 16;  // unused by the probe; kept valid
  const uint32_t kc = o.kc;
  const uint64_t n = o.cols.size(), in_col = uint64_t(kc) * kBChunkBytes;
  a.args = {{"in", aie::ArgKind::In, n * in_col}, {"out", aie::ArgKind::Out, n * 2 * kTileOutBytes}};
  a.mem_b[1] = kc * kBChunkBytes;  // the GEMM's place of the bottom column tile
  auto in = [](Tile t, unsigned ch) { return Channel{t, Dir::S2MM, uint8_t(ch)}; };
  auto out = [](Tile t, unsigned ch) { return Channel{t, Dir::MM2S, uint8_t(ch)}; };
  const uint64_t pairs = chunks(o) / 2;

  for (size_t i = 0; i < o.cols.size(); i++) {
    const uint8_t col = uint8_t(o.cols[i]);
    Tile shim{col, 0}, mem{col, 1};
    // Fill: the GEMM's BD 21, chunk by chunk.
    {
      Bd b;
      b.addr = aie::kMemOwnAddr + a.mem_b[1], b.len_words = kChunkWords;
      b.iter_step = kChunkWords, b.iter_wrap = kc;
      release(b, aie::kMemOwnLock + kLockFill);
      a.bds.push_back({mem, kFillBd, b});
      a.locks.push_back({mem, kLockFill, 0});
      a.locks.push_back({mem, kLockNext, 0});
      a.starts.push_back({in(mem, 4), kFillBd, kc, true});
      a.nets.push_back({out(shim, 0), {in(mem, 4)}});
      Bd fill;
      fill.addr = i * in_col, fill.len_words = uint32_t(in_col / 4);
      a.transfers.push_back({out(shim, 0), 0, 0, fill, false});
    }
    // Replay: the GEMM's channels 2 and 3 with BDs 3, 4 and 27, 28.
    for (unsigned c = 0; c < 2; c++) {
      const unsigned ch = 2 + c, bd = (c ? 24 : 0) + 3;
      Bd guarded = split_bd(aie::kMemOwnAddr + a.mem_b[1], c, kBChunkBytes);
      guarded.iter_step = kChunkWords, guarded.iter_wrap = kc;
      acquire(guarded, aie::kMemOwnLock + (c ? kLockNext : kLockFill));
      if (c == 0) release(guarded, aie::kMemOwnLock + kLockNext);
      a.bds.push_back({mem, bd, guarded});
      a.starts.push_back({out(mem, ch), bd, kc, true});
      // Defined for every size, so the PDI does not depend on `passes`; with images, one image per run.
      Bd pass = split_bd(aie::kMemOwnAddr + a.mem_b[1], c, kc / o.images * kBChunkBytes);
      if (o.images > 1) pass.iter_step = kc / o.images * kChunkWords, pass.iter_wrap = o.images;
      a.bds.push_back({mem, bd + 1, pass});
      if (o.passes) a.starts.push_back({out(mem, ch), bd + 1, o.passes, true});
      a.nets.push_back({out(mem, ch), {in(Tile{col, 4}, c), in(Tile{col, 2}, c)}});
    }
    // The two receivers.
    for (unsigned t = 0; t < 2; t++) {
      Tile tile{col, uint8_t(t ? 2 : 4)};
      for (unsigned c = 0; c < 2; c++) {
        // Loop pair 2c -> 2c+1 and the final pair 8+2c -> 9+2c, which releases the done lock.
        Bd b0 = split_bd(CHAIN_B0_OFFSET, c, kBChunkBytes), b1 = split_bd(CHAIN_B1_OFFSET, c, kBChunkBytes);
        chain(b0, 2 * c + 1);
        a.bds.push_back({tile, 2 * c, b0});
        a.bds.push_back({tile, 2 * c + 1, b1});
        Bd f0 = split_bd(CHAIN_B0_OFFSET, c, kBChunkBytes), f1 = split_bd(CHAIN_B1_OFFSET, c, kBChunkBytes);
        chain(f0, 9 + 2 * c);
        release(f1, kLockDone);
        a.bds.push_back({tile, 8 + 2 * c, f0});
        a.bds.push_back({tile, 9 + 2 * c, f1});
        for (uint64_t left = pairs - 1; left;) {
          const unsigned r = unsigned(std::min<uint64_t>(left, 256));
          a.starts.push_back({in(tile, c), 2 * c, r, true});
          left -= r;
        }
        a.starts.push_back({in(tile, c), 8 + 2 * c, 1, true});
      }
      a.locks.push_back({tile, kLockDone, 0});
      Bd s0, s1;
      s0.addr = CHAIN_B0_OFFSET, s0.len_words = kChunkWords;
      acquire(s0, kLockDone, -2);
      chain(s0, 5);
      s1.addr = CHAIN_B1_OFFSET, s1.len_words = kChunkWords;
      a.bds.push_back({tile, 4, s0});
      a.bds.push_back({tile, 5, s1});
      a.starts.push_back({out(tile, 0), 4, 1, true});
      a.nets.push_back({out(tile, 0), {in(shim, t)}});
      Bd c;
      c.addr = (2 * i + t) * kTileOutBytes, c.len_words = kTileOutBytes / 4;
      a.transfers.push_back({in(shim, t), 2 + t, 1, c, true});
    }
  }
  return a;
}

std::vector<uint8_t> probe_expected(const ProbeOptions& o, std::span<const uint8_t> in, uint64_t passes_before) {
  check(o);
  const uint64_t in_col = uint64_t(o.kc) * kBChunkBytes;
  if (in.size() < o.cols.size() * in_col) throw Error("probe_expected: input too short");
  // The last two chunks sent: the end of the buffer (no passes or one image), else the end of the last image.
  const uint64_t part = o.kc / o.images;
  const uint64_t end = o.passes == 0 || o.images == 1 ? o.kc : ((passes_before + o.passes - 1) % o.images + 1) * part;
  std::vector<uint8_t> out(o.cols.size() * 2 * kTileOutBytes);
  for (size_t i = 0; i < o.cols.size(); i++)
    for (unsigned t = 0; t < 2; t++)
      std::memcpy(&out[(2 * i + t) * kTileOutBytes], &in[i * in_col + (end - 2) * uint64_t(kBChunkBytes)], kTileOutBytes);
  return out;
}

}  // namespace strix::npu::gemm
