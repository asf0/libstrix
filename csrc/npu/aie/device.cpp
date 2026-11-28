// SPDX-License-Identifier: GPL-3.0-only
#include "device.h"

#include <cstdio>

namespace strix::npu::aie {

namespace {
struct Group {
  uint8_t first, count;
};
// Index: [PortKind]. From [aie-rt] xaie2pgbl_reginit.c Aie2P{Tile,MemTile,Shim}
// Strm{Mstr,Slv}: the NumPorts of each type, laid out in register order
// (xaie2pgbl_params.h ..._STREAM_SWITCH_{MASTER,SLAVE}_CONFIG_*).
//                              Core    Dma     Ctrl    Fifo    South   West     North    East     Trace
constexpr Group kCoreMaster[9] = {{0, 1}, {1, 2}, {3, 1}, {4, 1}, {5, 4}, {9, 4}, {13, 6}, {19, 4}, {0, 0}};
constexpr Group kCoreSlave[9] = {{0, 1}, {1, 2}, {3, 1}, {4, 1}, {5, 6}, {11, 4}, {15, 4}, {19, 4}, {23, 2}};
constexpr Group kMemMaster[9] = {{0, 0}, {0, 6}, {6, 1}, {0, 0}, {7, 4}, {0, 0}, {11, 6}, {0, 0}, {0, 0}};
constexpr Group kMemSlave[9] = {{0, 0}, {0, 6}, {6, 1}, {0, 0}, {7, 6}, {0, 0}, {13, 4}, {0, 0}, {17, 1}};
constexpr Group kShimMaster[9] = {{0, 0}, {0, 0}, {0, 1}, {1, 1}, {2, 6}, {8, 4}, {12, 6}, {18, 4}, {0, 0}};
constexpr Group kShimSlave[9] = {{0, 0}, {0, 0}, {0, 1}, {1, 1}, {2, 8}, {10, 4}, {14, 4}, {18, 4}, {22, 1}};

const Group* table(TileKind k, bool master) {
  switch (k) {
    case TileKind::Core: return master ? kCoreMaster : kCoreSlave;
    case TileKind::Mem: return master ? kMemMaster : kMemSlave;
    default: return master ? kShimMaster : kShimSlave;
  }
}

std::string fmt(const char* f, unsigned a = 0, unsigned b = 0, unsigned c = 0, unsigned d = 0) {
  char buf[160];
  std::snprintf(buf, sizeof buf, f, a, b, c, d);
  return buf;
}
}  // namespace

const char* tile_kind_name(TileKind k) {
  return k == TileKind::Shim ? "shim" : k == TileKind::Mem ? "mem" : "core";
}

const char* port_kind_name(PortKind k) {
  static const char* const n[] = {"Core", "Dma", "Ctrl", "Fifo", "South", "West", "North", "East", "Trace"};
  return n[unsigned(k)];
}
std::string port_name(Port p) { return std::string(port_kind_name(p.kind)) + std::to_string(p.n); }

unsigned port_count(TileKind k, PortKind p, bool master) { return table(k, master)[unsigned(p)].count; }
int port_index(TileKind k, Port p, bool master) {
  Group g = table(k, master)[unsigned(p.kind)];
  return p.n < g.count ? g.first + p.n : -1;
}
bool port_from_index(TileKind k, unsigned index, bool master, Port* out) {
  const Group* t = table(k, master);
  for (unsigned i = 0; i < 9; i++)
    if (t[i].count && index >= t[i].first && index < unsigned(t[i].first + t[i].count)) {
      *out = Port{PortKind(i), uint8_t(index - t[i].first)};
      return true;
    }
  return false;
}
unsigned port_total(TileKind k, bool master) {
  const Group* t = table(k, master);
  unsigned n = 0;
  for (unsigned i = 0; i < 9; i++) n += t[i].count;
  return n;
}

static uint32_t need_index(TileKind k, Port p, bool master) {
  int i = port_index(k, p, master);
  if (i < 0)
    throw Error(std::string(tile_kind_name(k)) + " switch has no " + (master ? "master " : "slave ") +
                port_name(p));
  return uint32_t(i);
}
uint32_t ss_master_offset(TileKind k, Port m) { return limits(k).switch_base + 4 * need_index(k, m, true); }
uint32_t ss_slave_offset(TileKind k, Port s) {
  return limits(k).switch_base + reg::kSsSlaveConfig + 4 * need_index(k, s, false);
}
uint32_t ss_slot_offset(TileKind k, Port s, unsigned slot) {
  if (slot > 3) throw Error("stream switch slot out of range");
  return limits(k).switch_base + reg::kSsSlaveSlot + 0x10 * need_index(k, s, false) + 4 * slot;
}

bool connection_legal(TileKind k, Port s, Port m) {
  if (port_index(k, s, false) < 0 || port_index(k, m, true) < 0) return false;
  using P = PortKind;
  auto dir = [](P p) { return p == P::South || p == P::West || p == P::North || p == P::East; };
  switch (k) {
    case TileKind::Core:
      switch (s.kind) {
        case P::Trace: return m.kind == P::Fifo || m.kind == P::South || (m.kind == P::Dma && m.n == 0);
        case P::Core: return m.kind != P::Core;
        case P::Dma: return m.kind != P::Dma || s.n == m.n;
        case P::Ctrl: return m.kind != P::Dma && m.kind != P::Ctrl;
        case P::Fifo: return true;
        default: return !(s.kind == m.kind && s.n != m.n);
      }
    case TileKind::Mem:
      switch (s.kind) {
        case P::Trace: return m.kind == P::South || (m.kind == P::Dma && m.n == 5);
        case P::Dma: return m.kind != P::Dma || s.n == m.n;
        case P::Ctrl: return !((m.kind == P::Dma && m.n != 5) || m.kind == P::Ctrl);
        case P::South:
        case P::North: return !((m.kind == P::South || m.kind == P::North) && s.n != m.n);
        default: return false;
      }
    default:
      switch (s.kind) {
        case P::Trace:
          return m.kind == P::Fifo || m.kind == P::South || ((m.kind == P::West || m.kind == P::East) && m.n == 0);
        case P::Ctrl: return m.kind != P::Ctrl;
        case P::Fifo:
        case P::South: return true;
        default: return dir(s.kind) && !(s.kind == m.kind && s.n != m.n);
      }
  }
}

bool neighbour(Tile t, Port m, Tile* nt, Port* ns) {
  Tile o = t;
  PortKind back;
  switch (m.kind) {
    case PortKind::North: o.row++; back = PortKind::South; break;
    case PortKind::South:
      if (t.row == 0) return false;
      o.row--; back = PortKind::North; break;
    case PortKind::East: o.col++; back = PortKind::West; break;
    case PortKind::West:
      if (t.col == 0) return false;
      o.col--; back = PortKind::East; break;
    default: return false;
  }
  if (!tile_valid(o)) return false;
  Port s{back, m.n};
  if (port_index(tile_kind(t), m, true) < 0 || port_index(tile_kind(o), s, false) < 0) return false;
  *nt = o;
  *ns = s;
  return true;
}

ShimMux shim_dma_mux(Dir d, unsigned ch) {
  if (ch > 1) throw Error("shim DMA has channels 0 and 1");
  // MUX_CONFIG: SOUTH3 bits 11:10, SOUTH7 bits 15:14; DEMUX_CONFIG: SOUTH2
  // bits 5:4, SOUTH3 bits 7:6. Selection 1 = DMA (0 = PL, the reset value).
  if (d == Dir::MM2S) {
    unsigned sh = ch ? 14 : 10;
    return {Port{PortKind::South, uint8_t(ch ? 7 : 3)}, reg::kShimMux, 3u << sh, 1u << sh};
  }
  unsigned sh = ch ? 6 : 4;
  return {Port{PortKind::South, uint8_t(ch ? 3 : 2)}, reg::kShimDemux, 3u << sh, 1u << sh};
}

uint32_t bd_offset(TileKind k, unsigned bd) {
  TileLimits l = limits(k);
  if (bd >= l.bds) throw Error(std::string(tile_kind_name(k)) + fmt(" tile has %u BDs, BD %u asked", l.bds, bd));
  return l.bd_base + 0x20 * bd;
}
uint32_t dma_ctrl_offset(TileKind k, Dir d, unsigned ch) {
  TileLimits l = limits(k);
  if (ch >= l.channels) throw Error(std::string(tile_kind_name(k)) + " DMA channel out of range");
  return l.ctrl_base + (d == Dir::MM2S ? 8u * l.channels : 0u) + 8 * ch;
}
uint32_t lock_offset(TileKind k, unsigned lock) {
  TileLimits l = limits(k);
  if (lock >= l.locks) throw Error(std::string(tile_kind_name(k)) + " lock id out of range");
  return l.lock_base + 0x10 * lock;
}
uint32_t dma_queue_word(TileKind k, unsigned start_bd, unsigned repeat, bool token) {
  if (start_bd >= limits(k).bds) throw Error("queue start BD out of range");
  if (repeat < 1 || repeat > 256) throw Error("queue repeat count must be 1..256");
  return (token ? reg::kDmaQueueToken : 0) | ((repeat - 1) << reg::kDmaQueueRepeatShift) | start_bd;
}

// ---- names and value checks for listings ----
namespace {
enum class RegClass { None, Program, Data, Bd, DmaCtrl, DmaQueue, DmaStatus, Lock, SsMaster, SsSlave, SsSlot,
                      CoreControl, CoreStatus, CorePc, Mux, Demux, AccumControl };
struct RegId {
  RegClass cls = RegClass::None;
  unsigned a = 0, b = 0;  // BD id / word, channel index, lock id, port index / slot
};

RegId classify(TileKind k, uint32_t off) {
  TileLimits l = limits(k);
  if (off % 4) return {};
  if (k != TileKind::Shim && off < l.mem_bytes) return {RegClass::Data, off, 0};
  if (off >= l.bd_base && off < l.bd_base + 0x20u * l.bds) {
    unsigned bd = (off - l.bd_base) / 0x20, w = ((off - l.bd_base) % 0x20) / 4;
    return w < l.bd_words ? RegId{RegClass::Bd, bd, w} : RegId{};
  }
  if (off >= l.ctrl_base && off < l.ctrl_base + 16u * l.channels) {
    unsigned i = (off - l.ctrl_base) / 8;
    return {(off & 4) ? RegClass::DmaQueue : RegClass::DmaCtrl, i, 0};
  }
  if (off >= l.lock_base && off < l.lock_base + 0x10u * l.locks && (off & 0xf) == 0)
    return {RegClass::Lock, (off - l.lock_base) / 0x10, 0};
  uint32_t sb = l.switch_base;
  if (off >= sb && off < sb + 4 * port_total(k, true)) return {RegClass::SsMaster, (off - sb) / 4, 0};
  if (off >= sb + reg::kSsSlaveConfig && off < sb + reg::kSsSlaveConfig + 4 * port_total(k, false))
    return {RegClass::SsSlave, (off - sb - reg::kSsSlaveConfig) / 4, 0};
  if (off >= sb + reg::kSsSlaveSlot && off < sb + reg::kSsSlaveSlot + 0x10 * port_total(k, false))
    return {RegClass::SsSlot, (off - sb - reg::kSsSlaveSlot) / 0x10, ((off - sb) & 0xf) / 4};
  if (k == TileKind::Core) {
    if (off >= reg::kCoreProgramMemory && off < reg::kCoreProgramMemory + reg::kCoreProgramBytes)
      return {RegClass::Program, off - reg::kCoreProgramMemory, 0};
    if (off == reg::kCoreControl) return {RegClass::CoreControl};
    if (off == reg::kCoreStatus) return {RegClass::CoreStatus};
    if (off == reg::kCorePc) return {RegClass::CorePc};
    if (off == reg::kCoreAccumControl) return {RegClass::AccumControl};
  }
  if (k == TileKind::Shim) {
    if (off == reg::kShimMux) return {RegClass::Mux};
    if (off == reg::kShimDemux) return {RegClass::Demux};
  }
  return {};
}

std::string channel_name(TileKind k, unsigned i) {
  unsigned n = limits(k).channels;
  return fmt(i < n ? "S2MM%u" : "MM2S%u", i < n ? i : i - n);
}
}  // namespace

std::string reg_name(TileKind k, uint32_t off) {
  RegId r = classify(k, off);
  std::string p = std::string(tile_kind_name(k)) + ".";
  Port port;
  switch (r.cls) {
    case RegClass::None: return "";
    case RegClass::Program: return p + fmt("PROGRAM[0x%x]", r.a);
    case RegClass::Data: return p + fmt("DATA[0x%x]", r.a);
    case RegClass::Bd: return p + fmt("BD%u[%u]", r.a, r.b);
    case RegClass::DmaCtrl: return p + channel_name(k, r.a) + "_CTRL";
    case RegClass::DmaQueue: return p + channel_name(k, r.a) + "_QUEUE";
    case RegClass::DmaStatus: return p + "DMA_STATUS";
    case RegClass::Lock: return p + fmt("LOCK%u", r.a);
    case RegClass::SsMaster:
      port_from_index(k, r.a, true, &port);
      return p + "SS_MASTER_" + port_name(port);
    case RegClass::SsSlave:
      port_from_index(k, r.a, false, &port);
      return p + "SS_SLAVE_" + port_name(port);
    case RegClass::SsSlot:
      port_from_index(k, r.a, false, &port);
      return p + "SS_SLOT_" + port_name(port) + fmt("[%u]", r.b);
    case RegClass::CoreControl: return p + "CORE_CONTROL";
    case RegClass::CoreStatus: return p + "CORE_STATUS";
    case RegClass::CorePc: return p + "CORE_PC";
    case RegClass::Mux: return p + "MUX_CONFIG";
    case RegClass::Demux: return p + "DEMUX_CONFIG";
    case RegClass::AccumControl: return p + "ACCUMULATOR_CONTROL";
  }
  return "";
}

bool reg_value_known(TileKind k, uint32_t off, uint32_t v) {
  RegId r = classify(k, off);
  uint32_t allowed;
  switch (r.cls) {
    case RegClass::None: return false;
    case RegClass::Program:
    case RegClass::Data:
    case RegClass::Bd:  // BD words are checked by decode_bd / encode_bd
    case RegClass::CorePc: return true;
    case RegClass::CoreStatus:
    case RegClass::DmaStatus: return false;  // read-only
    case RegClass::DmaCtrl:
      // FOT_MODE 17:16, CONTROLLER_ID 15:8, (DE)COMPRESSION_ENABLE 4, ENABLE_OUT_OF_ORDER 3 (S2MM),
      // RESET 1 (core, mem) or PAUSE_STREAM 2 / PAUSE_MEM 1 (shim).
      allowed = 0x3FF1A | (k == TileKind::Shim ? 0x6u : 0x2u);
      if (k == TileKind::Shim) allowed &= ~0x10u;
      break;
    case RegClass::DmaQueue: allowed = 0x80FF0000u | (k == TileKind::Mem ? 0x3F : 0xF); break;
    case RegClass::Lock: allowed = 0x3F; break;
    case RegClass::SsMaster: {
      allowed = reg::kSsEnable | reg::kSsPacket | reg::kSsDropHeader | 0x7F;
      if (!(v & reg::kSsPacket) && (v & reg::kSsEnable)) {
        Port s;
        if ((v & reg::kSsDropHeader) || !port_from_index(k, v & 0x7F, false, &s)) return false;
      }
      break;
    }
    case RegClass::SsSlave: allowed = reg::kSsEnable | reg::kSsPacket; break;
    case RegClass::SsSlot: allowed = 0x1F1F0137; break;  // ID, MASK, ENABLE, MSEL, ARBIT
    case RegClass::CoreControl: allowed = 3; break;
    case RegClass::Mux: allowed = 0xFF00; break;   // SOUTH2,3,6,7
    case RegClass::Demux: allowed = 0xFF0; break;  // SOUTH2..5
    case RegClass::AccumControl: allowed = 3; break;
    default: return false;
  }
  return (v & ~allowed) == 0;
}

std::string reg_value_text(TileKind k, uint32_t off, uint32_t v) {
  RegId r = classify(k, off);
  switch (r.cls) {
    case RegClass::SsMaster: {
      if (!(v & reg::kSsEnable)) return "off";
      if (v & reg::kSsPacket)
        return fmt("packet arbiter %u msel-mask 0x%x", v & 7, (v >> 3) & 0xf) +
               ((v & reg::kSsDropHeader) ? " drop-header" : "");
      Port s;
      if (port_from_index(k, v & 0x7F, false, &s)) return "from " + port_name(s);
      return "from ?";
    }
    case RegClass::SsSlave:
      return !(v & reg::kSsEnable) ? "off" : (v & reg::kSsPacket) ? "on packet" : "on circuit";
    case RegClass::SsSlot:
      return fmt("id %u mask 0x%x msel %u arbiter %u", (v >> 24) & 0x1f, (v >> 16) & 0x1f, (v >> 4) & 3, v & 7) +
             ((v & 0x100) ? "" : " (disabled)");
    case RegClass::DmaQueue:
      return fmt("start BD %u repeat %u", v & 0x3F, ((v >> 16) & 0xFF) + 1) + ((v >> 31) ? " token" : "");
    case RegClass::DmaCtrl: {
      std::string s;
      if (k != TileKind::Shim && (v & 2)) s += "reset ";
      if (v & 0xFF00) s += fmt("controller-id %u ", (v >> 8) & 0xFF);
      if (v & 0x30000) s += fmt("fot %u ", (v >> 16) & 3);
      if (!s.empty()) s.pop_back();
      return s;
    }
    case RegClass::Lock: return fmt("value %u", v & 0x3F);
    case RegClass::CoreControl:
      return std::string((v & 1) ? "enable" : "disable") + ((v & 2) ? " reset" : "");
    case RegClass::Mux:
      return fmt("S2=%u S3=%u S6=%u S7=%u", (v >> 8) & 3, (v >> 10) & 3, (v >> 12) & 3, (v >> 14) & 3);
    case RegClass::Demux:
      return fmt("S2=%u S3=%u S4=%u S5=%u", (v >> 4) & 3, (v >> 6) & 3, (v >> 8) & 3, (v >> 10) & 3);
    default: return "";
  }
}

}  // namespace strix::npu::aie
