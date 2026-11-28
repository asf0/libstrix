// SPDX-License-Identifier: GPL-3.0-only
#include "loop.h"

#include <algorithm>
#include <cstring>
#include <map>

namespace npu_tools {

aie::LoopbackDepth parse_depth(const std::string& s) {
  if (s == "shim") return aie::LoopbackDepth::Shim;
  if (s == "mem") return aie::LoopbackDepth::MemTile;
  if (s == "coredma") return aie::LoopbackDepth::CoreDma;
  if (s == "core") return aie::LoopbackDepth::Core;
  throw Fatal(kUsage, "--depth takes shim, mem, coredma or core, not '" + s + "'");
}

const char* depth_name(aie::LoopbackDepth d) {
  switch (d) {
    case aie::LoopbackDepth::Shim: return "shim";
    case aie::LoopbackDepth::MemTile: return "mem";
    case aie::LoopbackDepth::CoreDma: return "coredma";
    case aie::LoopbackDepth::Core: return "core";
  }
  return "?";
}

aie::LoopbackOptions loopback_options(const LoopSpec& spec) {
  aie::LoopbackOptions o;
  o.cols = spec.cols;
  o.words = spec.words;
  o.depth = spec.depth;
  o.core_elf = spec.core_elf;
  o.merge_sync = spec.merge_sync;
  aie::set_layout_pattern(o, spec.pattern);
  return o;
}

aie::Program build_loop(const LoopSpec& spec) {
  try {
    if (spec.cols == 0 || spec.cols > aie::kCols) throw aie::Error("columns must be 1..8");
    std::vector<unsigned> active = spec.active;
    if (active.empty())
      for (unsigned c = 0; c < spec.cols; ++c) active.push_back(c);
    for (std::size_t i = 0; i < active.size(); ++i) {
      if (active[i] >= spec.cols) throw aie::Error("active column outside the context");
      if (i && active[i] <= active[i - 1]) throw aie::Error("active columns must ascend");
    }
    if (spec.channels != 1 && spec.channels != 2) throw aie::Error("channels must be 1 or 2");
    const bool plain = active.size() == spec.cols && spec.channels == 1 && !spec.sink_only;
    if (plain) return aie::make_loopback(loopback_options(spec)).build();
    if (spec.pattern != aie::LayoutPattern::None) throw aie::Error("a layout pattern runs on all columns, one channel");
    if (spec.depth != aie::LoopbackDepth::Shim)
      throw aie::Error("a column subset, two channels and the sink need --depth shim");
    if (spec.words == 0) throw aie::Error("words must be positive");
    aie::Design d(spec.cols);
    d.set_merge_sync(spec.merge_sync);
    const std::uint64_t bytes = std::uint64_t{active.size()} * spec.channels * spec.words * 4;
    const unsigned in = d.arg("in", aie::ArgKind::In, bytes);
    const unsigned out = spec.sink_only ? 0 : d.arg("out", aie::ArgKind::Out, bytes);
    for (std::size_t i = 0; i < active.size(); ++i) {
      const aie::Tile shim{std::uint8_t(active[i]), 0}, mem{std::uint8_t(active[i]), 1};
      for (unsigned ch = 0; ch < spec.channels; ++ch) {
        aie::Bd b;
        b.addr = (std::uint64_t{i} * spec.channels + ch) * spec.words * 4;
        b.len_words = spec.words;
        if (spec.sink_only) {
          // Mem tile S2MM `ch` swallows the stream into a 16 KiB buffer forever.
          constexpr std::uint32_t kSinkWords = 4096;
          const unsigned bd_id = ch % 2 ? 24 : 0;
          aie::Bd sink;
          sink.addr = aie::kMemOwnAddr + std::uint64_t{ch} * kSinkWords * 4;
          sink.len_words = kSinkWords;
          sink.use_next = true;
          sink.next = std::uint8_t(bd_id);
          d.bd(mem, bd_id, sink);
          d.start(mem, aie::Dir::S2MM, ch, bd_id);
          d.connect(aie::dma_source(shim, ch), aie::dma_sink(mem, ch));
          d.shim_transfer(shim, aie::Dir::MM2S, ch, ch, b, in, true);
        } else {
          d.connect(aie::dma_source(shim, ch), aie::dma_sink(shim, ch));
          d.shim_transfer(shim, aie::Dir::S2MM, ch, 2 * ch, b, out, true);
          d.shim_transfer(shim, aie::Dir::MM2S, ch, 2 * ch + 1, b, in, false);
        }
      }
    }
    return d.build();
  } catch (const aie::Error& e) {
    throw Fatal(kUsage, std::string("cannot build the loopback: ") + e.what());
  }
}

std::vector<Region> loop_regions(const StreamReport& report, const std::string& name,
                                 std::uint64_t* in_bytes, std::uint64_t* out_bytes, bool sink_only) {
  std::map<unsigned, std::vector<const aie::TxnPatch*>> in, out;
  for (const aie::TxnPatch& p : report.patches) {
    if (p.arg_index > 1) throw Fatal(kUsage, name + ": a loopback stream has arguments 0 and 1 only");
    if (!p.length_words) throw Fatal(kUsage, name + ": a buffer patch without its BD write");
    (p.arg_index == 0 ? in : out)[aie::addr_tile(p.reg_addr).col].push_back(&p);
  }
  std::vector<Region> regions;
  *in_bytes = *out_bytes = 0;
  if (sink_only && !out.empty()) throw Fatal(kUsage, name + ": a sink stream writes no buffer");
  for (auto& [col, sources] : in) {
    const auto& sinks = out[col];
    if (!sink_only && sinks.size() != sources.size())
      throw Fatal(kUsage, name + ": column " + std::to_string(col) + " reads and writes unequal transfers");
    for (std::size_t i = 0; i < sources.size(); ++i) {
      Region r;
      r.col = col;
      r.in_off = sources[i]->arg_plus;
      r.bytes = std::uint64_t{sources[i]->length_words} * 4;
      *in_bytes = std::max(*in_bytes, r.in_off + r.bytes);
      if (!sink_only) {
        if (sinks[i]->length_words != sources[i]->length_words)
          throw Fatal(kUsage, name + ": column " + std::to_string(col) + " transfer lengths differ");
        r.out_off = sinks[i]->arg_plus;
        *out_bytes = std::max(*out_bytes, r.out_off + r.bytes);
      }
      regions.push_back(r);
    }
  }
  if (regions.empty()) throw Fatal(kUsage, name + ": no transfer found");
  return regions;
}

LoopRunner::LoopRunner(Session& session, std::span<const std::uint8_t> pdi, unsigned cols,
                       std::uint32_t max_opc, std::uint64_t in_bytes, std::uint64_t out_bytes,
                       BoKind kind)
    : s_(session) {
  // A sink program still gets a (one page) output buffer: nothing reads it.
  out_bytes = std::max<std::uint64_t>(out_bytes, 4096);
  if (kind == BoKind::Userptr) s_.pin_headroom(in_bytes + out_bytes + 8192);
  in_ = s_.buffer(in_bytes, kind, "in");
  out_ = s_.buffer(out_bytes, kind, "out");
  {
    Step s("PDI into a DEV BO (" + std::to_string(pdi.size()) + " bytes)");
    pdi_ = s_.dev().dev_bo(pdi);
  }
  {
    Step s("create hardware context: " + std::to_string(cols) + " columns (num_tiles " +
           std::to_string(cols * 4) + "), max_opc " + std::to_string(max_opc));
    ctx_.p = std::make_unique<npu::HwCtx>(s_.dev(), cols * 4, max_opc, s_.qos());
    logf("   context handle %u", ctx_->handle());
  }
  {
    Step s("configure the context with the PDI (the firmware loads the array configuration)");
    ctx_->config_cu(pdi_);
  }
}

std::size_t LoopRunner::add_stream(std::span<const std::uint8_t> txn, const std::string& name) {
  Step s("stream '" + name + "' into a DEV BO, START_CU command (" + std::to_string(txn.size()) +
         " bytes)");
  streams_.push_back(s_.dev().dev_bo(txn));
  const npu::ArgRef args[2] = {{&in_.bo, 0}, {&out_.bo, 0}};
  commands_.push_back(std::make_unique<npu::Command>(s_.dev(), streams_.back(), args));
  return commands_.size() - 1;
}

void LoopRunner::fill(std::uint64_t seed) {
  Rng rng(seed);
  auto* words = reinterpret_cast<std::uint64_t*>(in_.data());
  in_sum_ = 0;
  for (std::size_t i = 0; i < in_.size() / 8; ++i) {
    words[i] = rng.next();
    in_sum_ ^= words[i] + i;
  }
  std::memset(out_.data(), 0xA5, out_.size());
  in_.bo.flush();
  out_.bo.flush();
}

Timing LoopRunner::run(std::size_t stream, std::uint64_t timeout_ms, const std::string& what,
                       bool announce) {
  const npu::Command& c = *commands_.at(stream);
  return s_.run(*ctx_, c.bo(), c.handles(), timeout_ms, what, announce);
}

std::uint64_t LoopRunner::verify_against(std::span<const std::uint8_t> expected, bool quiet) {
  if (expected.size() > out_.size()) throw Fatal(kUsage, "expected output larger than the output buffer");
  npu::flush_cache(out_.data(), out_.size());
  std::uint64_t wrong = 0, untouched = 0, first = ~0ull;
  for (std::uint64_t w = 0; w < expected.size() / 4; ++w) {
    std::uint32_t a, b;
    std::memcpy(&a, expected.data() + 4 * w, 4);
    std::memcpy(&b, out_.data() + 4 * w, 4);
    if (a == b) continue;
    ++wrong;
    untouched += b == 0xA5A5A5A5u;
    if (first == ~0ull) first = w;
  }
  if (wrong && !quiet) {
    std::uint32_t a, b;
    std::memcpy(&a, expected.data() + 4 * first, 4);
    std::memcpy(&b, out_.data() + 4 * first, 4);
    logf("MISMATCH: %llu of %zu words differ, %llu still hold the 0xA5 fill; first at word %llu: got 0x%08x, want "
         "0x%08x",
         static_cast<unsigned long long>(wrong), expected.size() / 4, static_cast<unsigned long long>(untouched),
         static_cast<unsigned long long>(first), b, a);
  }
  std::uint64_t stray = 0;
  for (std::size_t i = expected.size(); i < out_.size(); ++i) stray += out_.data()[i] != 0xA5;
  if (stray && !quiet) logf("MISMATCH: %llu output bytes past the expected ones were written", static_cast<unsigned long long>(stray));
  std::uint64_t sum = 0;
  const auto* words = reinterpret_cast<const std::uint64_t*>(in_.data());
  for (std::size_t i = 0; i < in_.size() / 8; ++i) sum ^= words[i] + i;
  if (sum != in_sum_ && !quiet) logf("MISMATCH: the input buffer changed during the command");
  return wrong + stray + (sum != in_sum_);
}

std::uint64_t LoopRunner::verify(const std::vector<Region>& regions) {
  std::uint64_t bad = 0;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> covered;
  for (const Region& r : regions) {
    if (!r.bytes || r.out_off + r.bytes > out_.size() || r.in_off + r.bytes > in_.size())
      throw Fatal(kUsage, "transfer outside its buffer");
    covered.push_back({r.out_off, r.out_off + r.bytes});
    const std::uint8_t* want = in_.data() + r.in_off;
    const std::uint8_t* got = out_.data() + r.out_off;
    if (std::memcmp(want, got, r.bytes) == 0) continue;
    std::uint64_t wrong = 0, first = ~0ull, untouched = 0;
    for (std::uint64_t w = 0; w < r.bytes / 4; ++w) {
      std::uint32_t a, b;
      std::memcpy(&a, want + 4 * w, 4);
      std::memcpy(&b, got + 4 * w, 4);
      if (a == b) continue;
      ++wrong;
      untouched += b == 0xA5A5A5A5u;
      if (first == ~0ull) first = w;
    }
    std::uint32_t a, b;
    std::memcpy(&a, want + 4 * first, 4);
    std::memcpy(&b, got + 4 * first, 4);
    logf("MISMATCH column %u (out offset 0x%llx): %llu of %llu words differ, %llu still hold the "
         "0xA5 fill; first at word %llu: got 0x%08x, want 0x%08x",
         r.col, static_cast<unsigned long long>(r.out_off), static_cast<unsigned long long>(wrong),
         static_cast<unsigned long long>(r.bytes / 4), static_cast<unsigned long long>(untouched),
         static_cast<unsigned long long>(first), b, a);
    bad += wrong;
  }
  // Nothing outside the transfers may have been written.
  std::sort(covered.begin(), covered.end());
  std::uint64_t at = 0, stray = 0;
  covered.push_back({out_.size(), out_.size()});
  for (auto [from, to] : covered) {
    for (std::uint64_t i = at; i < from; ++i) stray += out_.data()[i] != 0xA5;
    at = std::max(at, to);
  }
  if (stray) logf("MISMATCH: %llu output bytes outside every transfer were written",
                  static_cast<unsigned long long>(stray));
  std::uint64_t sum = 0;
  const auto* words = reinterpret_cast<const std::uint64_t*>(in_.data());
  for (std::size_t i = 0; i < in_.size() / 8; ++i) sum ^= words[i] + i;
  if (sum != in_sum_) logf("MISMATCH: the input buffer changed during the command");
  return bad + stray + (sum != in_sum_);
}

}  // namespace npu_tools
