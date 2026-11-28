// SPDX-License-Identifier: GPL-3.0-only
#include "dma.h"

#include <cstdio>

namespace strix::npu::aie {

namespace {
// One register field of a BD: which Bd member, its word and bit range, and
// how the member maps to the stored bits.
enum class F : uint8_t {
  Len, AddrWords, AddrLow, AddrHigh,
  Step0, Step1, Step2, Step3, Wrap0, Wrap1, Wrap2,
  IterStep, IterWrap, IterCur,
  AcqEn, AcqId, AcqVal, RelId, RelVal,
  UseNext, Next, Packet, PktId, PktType, Ooo, Tlast, Valid, Compress,
  PadB0, PadB1, PadB2, PadA0, PadA1, PadA2,
  Burst, Cache, Qos, Smid, Secure,
};
struct Field {
  F f;
  uint8_t word, lsb, bits;
};

// MEMORY_MODULE_DMA_BD0_0..5
constexpr Field kCoreBd[] = {
    {F::AddrWords, 0, 14, 14}, {F::Len, 0, 0, 14},
    {F::Compress, 1, 31, 1}, {F::Packet, 1, 30, 1}, {F::Ooo, 1, 24, 6}, {F::PktId, 1, 19, 5}, {F::PktType, 1, 16, 3},
    {F::Step1, 2, 13, 13}, {F::Step0, 2, 0, 13},
    {F::Wrap1, 3, 21, 8}, {F::Wrap0, 3, 13, 8}, {F::Step2, 3, 0, 13},
    {F::IterCur, 4, 19, 6}, {F::IterWrap, 4, 13, 6}, {F::IterStep, 4, 0, 13},
    {F::Tlast, 5, 31, 1}, {F::Next, 5, 27, 4}, {F::UseNext, 5, 26, 1}, {F::Valid, 5, 25, 1},
    {F::RelVal, 5, 18, 7}, {F::RelId, 5, 13, 4}, {F::AcqEn, 5, 12, 1}, {F::AcqVal, 5, 5, 7}, {F::AcqId, 5, 0, 4},
};
// MEM_TILE_MODULE_DMA_BD0_0..7
constexpr Field kMemBd[] = {
    {F::Packet, 0, 31, 1}, {F::PktType, 0, 28, 3}, {F::PktId, 0, 23, 5}, {F::Ooo, 0, 17, 6}, {F::Len, 0, 0, 17},
    {F::PadB0, 1, 26, 6}, {F::Next, 1, 20, 6}, {F::UseNext, 1, 19, 1}, {F::AddrWords, 1, 0, 19},
    {F::Tlast, 2, 31, 1}, {F::Wrap0, 2, 17, 10}, {F::Step0, 2, 0, 17},
    {F::PadB1, 3, 27, 5}, {F::Wrap1, 3, 17, 10}, {F::Step1, 3, 0, 17},
    {F::Compress, 4, 31, 1}, {F::PadB2, 4, 27, 4}, {F::Wrap2, 4, 17, 10}, {F::Step2, 4, 0, 17},
    {F::PadA2, 5, 28, 4}, {F::PadA1, 5, 23, 5}, {F::PadA0, 5, 17, 6}, {F::Step3, 5, 0, 17},
    {F::IterCur, 6, 23, 6}, {F::IterWrap, 6, 17, 6}, {F::IterStep, 6, 0, 17},
    {F::Valid, 7, 31, 1}, {F::RelVal, 7, 24, 7}, {F::RelId, 7, 16, 8}, {F::AcqEn, 7, 15, 1}, {F::AcqVal, 7, 8, 7},
    {F::AcqId, 7, 0, 8},
};
// NOC_MODULE_DMA_BD0_0..7
constexpr Field kShimBd[] = {
    {F::Len, 0, 0, 32},
    {F::AddrLow, 1, 2, 30},
    {F::Packet, 2, 30, 1}, {F::Ooo, 2, 24, 6}, {F::PktId, 2, 19, 5}, {F::PktType, 2, 16, 3}, {F::AddrHigh, 2, 0, 16},
    {F::Secure, 3, 30, 1}, {F::Wrap0, 3, 20, 10}, {F::Step0, 3, 0, 20},
    {F::Burst, 4, 30, 2}, {F::Wrap1, 4, 20, 10}, {F::Step1, 4, 0, 20},
    {F::Smid, 5, 28, 4}, {F::Cache, 5, 24, 4}, {F::Qos, 5, 20, 4}, {F::Step2, 5, 0, 20},
    {F::IterCur, 6, 26, 6}, {F::IterWrap, 6, 20, 6}, {F::IterStep, 6, 0, 20},
    {F::Tlast, 7, 31, 1}, {F::Next, 7, 27, 4}, {F::UseNext, 7, 26, 1}, {F::Valid, 7, 25, 1},
    {F::RelVal, 7, 18, 7}, {F::RelId, 7, 13, 4}, {F::AcqEn, 7, 12, 1}, {F::AcqVal, 7, 5, 7}, {F::AcqId, 7, 0, 4},
};

std::span<const Field> fields(TileKind k) {
  switch (k) {
    case TileKind::Core: return kCoreBd;
    case TileKind::Mem: return kMemBd;
    default: return kShimBd;
  }
}

const char* fname(F f) {
  static const char* const n[] = {
      "length", "address", "address", "address", "step0", "step1", "step2", "step3", "wrap0", "wrap1", "wrap2",
      "iteration step", "iteration wrap", "iteration current", "lock acquire enable", "lock acquire id",
      "lock acquire value", "lock release id", "lock release value", "use next", "next BD", "packet enable",
      "packet id", "packet type", "out-of-order id", "tlast suppress", "valid", "compression",
      "pad before 0", "pad before 1", "pad before 2", "pad after 0", "pad after 1", "pad after 2",
      "burst", "AxCACHE", "AxQoS", "SMID", "secure"};
  return n[unsigned(f)];
}

// Stored (raw) value of a field. `ok` goes false when the member cannot be
// represented at all (zero step, misaligned address, lock value range).
uint64_t raw_of(const Bd& b, F f, bool* ok) {
  auto minus1 = [&](uint32_t v) -> uint64_t {
    if (v == 0) *ok = false;
    return v - 1u;
  };
  auto s7 = [&](int v) -> uint64_t {
    if (v < -64 || v > 63) *ok = false;
    return uint32_t(v) & 0x7f;
  };
  switch (f) {
    case F::Len: return b.len_words;
    case F::AddrWords:
      if (b.addr % 4) *ok = false;
      return b.addr / 4;
    case F::AddrLow:
      if (b.addr % 4) *ok = false;
      return (b.addr & 0xFFFFFFFFu) >> 2;
    case F::AddrHigh: return b.addr >> 32;
    case F::Step0: return minus1(b.dim[0].step);
    case F::Step1: return minus1(b.dim[1].step);
    case F::Step2: return minus1(b.dim[2].step);
    case F::Step3: return minus1(b.dim[3].step);
    case F::Wrap0: return b.dim[0].wrap;
    case F::Wrap1: return b.dim[1].wrap;
    case F::Wrap2: return b.dim[2].wrap;
    case F::IterStep: return minus1(b.iter_step);
    case F::IterWrap: return minus1(b.iter_wrap);
    case F::IterCur: return b.iter_current;
    case F::AcqEn: return b.lock_acq;
    case F::AcqId: return b.lock_acq_id;
    case F::AcqVal: return s7(b.lock_acq_value);
    case F::RelId: return b.lock_rel_id;
    case F::RelVal: return s7(b.lock_rel_value);
    case F::UseNext: return b.use_next;
    case F::Next: return b.next;
    case F::Packet: return b.packet;
    case F::PktId: return b.packet_id;
    case F::PktType: return b.packet_type;
    case F::Ooo: return b.out_of_order_id;
    case F::Tlast: return b.tlast_suppress;
    case F::Valid: return b.valid;
    case F::Compress: return b.compression;
    case F::PadB0: return b.pad_before[0];
    case F::PadB1: return b.pad_before[1];
    case F::PadB2: return b.pad_before[2];
    case F::PadA0: return b.pad_after[0];
    case F::PadA1: return b.pad_after[1];
    case F::PadA2: return b.pad_after[2];
    case F::Burst: return b.burst;
    case F::Cache: return b.axcache;
    case F::Qos: return b.axqos;
    case F::Smid: return b.smid;
    case F::Secure: return b.secure;
  }
  return 0;
}

void set_raw(Bd& b, F f, uint32_t v) {
  auto s7 = [](uint32_t r) { return int8_t(r & 0x40 ? int(r) - 128 : int(r)); };
  switch (f) {
    case F::Len: b.len_words = v; break;
    case F::AddrWords: b.addr = uint64_t(v) * 4; break;
    case F::AddrLow: b.addr = (b.addr & ~0xFFFFFFFFull) | (uint64_t(v) << 2); break;
    case F::AddrHigh: b.addr = (b.addr & 0xFFFFFFFFull) | (uint64_t(v) << 32); break;
    case F::Step0: b.dim[0].step = v + 1; break;
    case F::Step1: b.dim[1].step = v + 1; break;
    case F::Step2: b.dim[2].step = v + 1; break;
    case F::Step3: b.dim[3].step = v + 1; break;
    case F::Wrap0: b.dim[0].wrap = v; break;
    case F::Wrap1: b.dim[1].wrap = v; break;
    case F::Wrap2: b.dim[2].wrap = v; break;
    case F::IterStep: b.iter_step = v + 1; break;
    case F::IterWrap: b.iter_wrap = v + 1; break;
    case F::IterCur: b.iter_current = v; break;
    case F::AcqEn: b.lock_acq = v; break;
    case F::AcqId: b.lock_acq_id = uint8_t(v); break;
    case F::AcqVal: b.lock_acq_value = s7(v); break;
    case F::RelId: b.lock_rel_id = uint8_t(v); break;
    case F::RelVal: b.lock_rel_value = s7(v); break;
    case F::UseNext: b.use_next = v; break;
    case F::Next: b.next = uint8_t(v); break;
    case F::Packet: b.packet = v; break;
    case F::PktId: b.packet_id = uint8_t(v); break;
    case F::PktType: b.packet_type = uint8_t(v); break;
    case F::Ooo: b.out_of_order_id = uint8_t(v); break;
    case F::Tlast: b.tlast_suppress = v; break;
    case F::Valid: b.valid = v; break;
    case F::Compress: b.compression = v; break;
    case F::PadB0: b.pad_before[0] = uint8_t(v); break;
    case F::PadB1: b.pad_before[1] = uint8_t(v); break;
    case F::PadB2: b.pad_before[2] = uint8_t(v); break;
    case F::PadA0: b.pad_after[0] = uint8_t(v); break;
    case F::PadA1: b.pad_after[1] = uint8_t(v); break;
    case F::PadA2: b.pad_after[2] = uint8_t(v); break;
    case F::Burst: b.burst = uint8_t(v); break;
    case F::Cache: b.axcache = uint8_t(v); break;
    case F::Qos: b.axqos = uint8_t(v); break;
    case F::Smid: b.smid = uint8_t(v); break;
    case F::Secure: b.secure = v; break;
  }
}
}  // namespace

std::vector<uint32_t> encode_bd(TileKind kind, const Bd& bd) {
  std::span<const Field> fs = fields(kind);
  // A member the kind has no field for must be at its default, or the BD
  // would silently lose it.
  static const Bd def;
  bool seen[unsigned(F::Secure) + 1] = {};
  for (const Field& f : fs) seen[unsigned(f.f)] = true;
  bool ok = true;
  for (unsigned i = 0; i <= unsigned(F::Secure); i++) {
    F f = F(i);
    if (seen[i]) continue;
    if (kind == TileKind::Shim && (f == F::AddrWords)) continue;
    if (kind != TileKind::Shim && (f == F::AddrLow || f == F::AddrHigh || f == F::Burst || f == F::Cache || f == F::Qos))
      continue;  // shim-only attributes carry vendor defaults; ignored elsewhere
    if (raw_of(bd, f, &ok) != raw_of(def, f, &ok))
      throw Error(std::string(tile_kind_name(kind)) + " BD has no " + fname(f) + " field");
  }
  if (kind == TileKind::Shim && !bd.unsafe_axi && (bd.axcache != 2 || bd.axqos != 0 || bd.smid != 0 || bd.secure))
    throw Error("shim BD: AxCACHE/AxQoS/SMID/secure other than the vendor values (2/0/0/0) need unsafe_axi");
  std::vector<uint32_t> w(limits(kind).bd_words, 0);
  for (const Field& f : fs) {
    ok = true;
    uint64_t raw = raw_of(bd, f.f, &ok);
    if (!ok || (f.bits < 32 && (raw >> f.bits)))
      throw Error(std::string(tile_kind_name(kind)) + " BD: " + fname(f.f) + " out of range");
    w[f.word] |= uint32_t(raw) << f.lsb;
  }
  return w;
}

bool decode_bd(TileKind kind, std::span<const uint32_t> words, Bd* out) {
  std::span<const Field> fs = fields(kind);
  Bd b;
  b.valid = false;
  if (words.size() != limits(kind).bd_words) return false;
  uint32_t covered[8] = {};
  for (const Field& f : fs) {
    uint32_t mask = f.bits == 32 ? 0xFFFFFFFFu : ((1u << f.bits) - 1);
    set_raw(b, f.f, (words[f.word] >> f.lsb) & mask);
    covered[f.word] |= mask << f.lsb;
  }
  if (kind == TileKind::Shim) b.unsafe_axi = b.axcache != 2 || b.axqos != 0 || b.smid != 0 || b.secure;
  *out = b;
  for (size_t i = 0; i < words.size(); i++)
    if (words[i] & ~covered[i]) return false;
  return true;
}

std::string bd_text(TileKind kind, const Bd& b) {
  char buf[128];
  std::string s;
  auto add = [&](const char* f, unsigned long long a = 0, long long c = 0, long long d = 0) {
    std::snprintf(buf, sizeof buf, f, a, c, d);
    s += buf;
  };
  add("addr 0x%llx len %lld words", (unsigned long long)b.addr, (long long)b.len_words);
  for (int d = 0; d < 4; d++)
    if (b.dim[d].step != 1 || b.dim[d].wrap) add(" d%llu(step %lld wrap %lld)", unsigned(d), b.dim[d].step, b.dim[d].wrap);
  if (b.iter_step != 1 || b.iter_wrap != 1 || b.iter_current)
    add(" iter(step %llu wrap %lld cur %lld)", b.iter_step, b.iter_wrap, b.iter_current);
  if (b.lock_acq) add(" acq(lock %llu %+lld)", b.lock_acq_id, b.lock_acq_value);
  if (b.lock_rel_value || b.lock_rel_id) add(" rel(lock %llu %+lld)", b.lock_rel_id, b.lock_rel_value);
  if (b.use_next) add(" next %llu", b.next);
  if (b.packet) add(" packet(id %llu type %lld)", b.packet_id, b.packet_type);
  if (b.tlast_suppress) s += " tlast-suppress";
  if (b.compression) s += " compression";
  if (!b.valid) s += " INVALID";
  if (kind == TileKind::Shim) add(" axi(burst %llu cache %lld qos %lld)", b.burst, b.axcache, b.axqos);
  return s;
}

}  // namespace strix::npu::aie
