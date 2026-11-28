// SPDX-License-Identifier: GPL-3.0-only
#include "loopback.h"

namespace strix::npu::aie {

namespace {
// A one-buffer FIFO stage: the S2MM BD fills the buffer when lock `free` is 1
// and hands it over through lock `full`; the MM2S BD drains it the other way
// round. Each BD chains to itself, so the stage serves every command and is
// back in its start state (free = 1, full = 0) after each.
Bd stage_bd(uint64_t addr, uint32_t words, unsigned acq, unsigned rel, unsigned self) {
  Bd b;
  b.addr = addr, b.len_words = words;
  b.lock_acq = true, b.lock_acq_id = uint8_t(acq), b.lock_acq_value = -1;
  b.lock_rel_id = uint8_t(rel), b.lock_rel_value = 1;
  b.use_next = true, b.next = uint8_t(self);
  return b;
}

bool plain(const Bd::Dim* p) {
  for (int i = 0; i < 3; i++)
    if (p[i].step != 1 || p[i].wrap != 0) return false;
  return true;
}

// Word offset of stream word w under a pattern.
uint64_t pattern_offset(const Bd::Dim* p, uint64_t w) {
  uint64_t off = 0;
  for (int i = 0; i < 3; i++) {
    if (p[i].wrap && i < 2) {
      off += (w % p[i].wrap) * p[i].step;
      w /= p[i].wrap;
    } else {
      return off + w * p[i].step;
    }
  }
  return off;
}

// Mem tile stage on channel `ch` (S2MM ch in, MM2S ch out), buffer `slot`.
void mem_stage(Design& d, Tile mem, unsigned ch, uint32_t words, const Bd::Dim* in_pattern = nullptr) {
  // Even channels own BD 0..23, odd channels BD 24..47.
  unsigned bd = (ch % 2 ? 24 : 0) + 2 * (ch / 2), lk = 2 * ch;
  uint64_t addr = kMemOwnAddr + uint64_t(ch) * words * 4;
  d.lock(mem, lk, 1);
  d.lock(mem, lk + 1, 0);
  Bd fill = stage_bd(addr, words, kMemOwnLock + lk, kMemOwnLock + lk + 1, bd);
  if (in_pattern)
    for (int i = 0; i < 3; i++) fill.dim[i] = in_pattern[i];
  d.bd(mem, bd, fill);
  d.bd(mem, bd + 1, stage_bd(addr, words, kMemOwnLock + lk + 1, kMemOwnLock + lk, bd + 1));
  d.start(mem, Dir::S2MM, ch, bd);
  d.start(mem, Dir::MM2S, ch, bd + 1);
}
}  // namespace

Design make_loopback(const LoopbackOptions& o) {
  if (o.words == 0) throw Error("loopback: words must be positive");
  if (o.depth == LoopbackDepth::Core && o.core_elf.empty()) throw Error("loopback: depth Core needs a core ELF");
  if (o.depth != LoopbackDepth::Shim && o.words > 0x1FFFF) throw Error("loopback: a mem tile BD moves at most 131071 words");
  if (o.depth != LoopbackDepth::Shim && 2ull * o.words * 4 > reg::kMemDataBytes) throw Error("loopback: two buffers of that size do not fit a mem tile");
  if (o.depth == LoopbackDepth::CoreDma && o.words > 0x3FFF) throw Error("loopback: a compute tile BD moves at most 16383 words");
  if (!plain(o.pattern)) {
    if (o.depth == LoopbackDepth::Core) throw Error("loopback: a layout pattern needs depth Shim, MemTile or CoreDma");
    LoopbackOptions one = o;
    one.cols = 1;
    std::vector<uint32_t> probe(o.words);
    loopback_expected(one, probe);  // throws unless a permutation
  }
  Design d(o.cols);
  d.set_merge_sync(o.merge_sync);
  uint64_t bytes = uint64_t(o.cols) * o.words * 4;
  unsigned in = d.arg("in", ArgKind::In, bytes), out = d.arg("out", ArgKind::Out, bytes);
  for (unsigned c = 0; c < o.cols; c++) {
    Tile shim{uint8_t(c), 0}, mem{uint8_t(c), 1}, core{uint8_t(c), kFirstCoreRow};
    switch (o.depth) {
      case LoopbackDepth::Shim:
        d.connect(dma_source(shim, 0), dma_sink(shim, 0));
        break;
      case LoopbackDepth::MemTile:
        mem_stage(d, mem, 0, o.words, o.pattern);
        d.connect(dma_source(shim, 0), dma_sink(mem, 0));
        d.connect(dma_source(mem, 0), dma_sink(shim, 0));
        break;
      case LoopbackDepth::CoreDma:
      case LoopbackDepth::Core:
        mem_stage(d, mem, 0, o.words);
        mem_stage(d, mem, 1, o.words);
        d.connect(dma_source(shim, 0), dma_sink(mem, 0));
        if (o.depth == LoopbackDepth::CoreDma) {
          const uint32_t buf = 0x1000;  // byte offset in the tile's data memory
          d.lock(core, 0, 1);
          d.lock(core, 1, 0);
          Bd fill = stage_bd(buf, o.words, 0, 1, 0);
          for (int i = 0; i < 3; i++) fill.dim[i] = o.pattern[i];
          d.bd(core, 0, fill);
          d.bd(core, 1, stage_bd(buf, o.words, 1, 0, 1));
          d.start(core, Dir::S2MM, 0, 0);
          d.start(core, Dir::MM2S, 0, 1);
          d.connect(dma_source(mem, 0), dma_sink(core, 0));
          d.connect(dma_source(core, 0), dma_sink(mem, 1));
        } else {
          d.place_elf(core, o.core_elf);
          d.connect(dma_source(mem, 0), core_sink(core));
          d.connect(core_source(core), dma_sink(mem, 1));
        }
        d.connect(dma_source(mem, 1), dma_sink(shim, 0));
        break;
    }
    Bd b;
    b.addr = uint64_t(c) * o.words * 4;
    b.len_words = o.words;
    Bd w = b;
    if (o.depth == LoopbackDepth::Shim)
      for (int i = 0; i < 3; i++) w.dim[i] = o.pattern[i];
    d.shim_transfer(shim, Dir::S2MM, 0, 0, w, out, true);
    d.shim_transfer(shim, Dir::MM2S, 0, 1, b, in, false);
  }
  return d;
}

void set_layout_pattern(LoopbackOptions& o, LayoutPattern p) {
  for (Bd::Dim& d : o.pattern) d = {};
  switch (p) {
    case LayoutPattern::None: break;
    case LayoutPattern::Split:
      if (o.words % 8) throw Error("loopback: the split pattern needs words a multiple of 8");
      o.pattern[0] = {1, 4}, o.pattern[1] = {8, o.words / 8}, o.pattern[2] = {4, 0};
      break;
    case LayoutPattern::CBlock:
      o.words = 320;
      o.pattern[0] = {1, 4}, o.pattern[1] = {32, 10}, o.pattern[2] = {4, 0};
      break;
  }
}

std::vector<uint32_t> loopback_expected(const LoopbackOptions& o, std::span<const uint32_t> in) {
  const uint64_t n = o.words;
  if (in.size() < uint64_t(o.cols) * n) throw Error("loopback_expected: input shorter than cols * words");
  std::vector<uint32_t> out(uint64_t(o.cols) * n, 0);
  std::vector<bool> hit(n, false);
  for (uint64_t w = 0; w < n; w++) {
    uint64_t a = pattern_offset(o.pattern, w);
    if (a >= n || hit[a]) throw Error("loopback: the layout pattern is not a permutation of the words");
    hit[a] = true;
  }
  for (unsigned c = 0; c < o.cols; c++)
    for (uint64_t w = 0; w < n; w++) out[c * n + pattern_offset(o.pattern, w)] = in[c * n + w];
  return out;
}

}  // namespace strix::npu::aie
