// SPDX-License-Identifier: GPL-3.0-only
#include "array_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <tuple>

#include "../../kernels/chain_abi.h"
#include "../../kernels/chain_model.h"
#include "../../kernels/chain_sched.h"

namespace strix::npu::gemm::model {

using aie::Bd;
using aie::Dir;
using aie::Tile;
using aie::TileKind;

const char* cause_name(Cause c) {
  static const char* const n[] = {"lock A", "lock B", "lock out", "cascade empty", "cascade full", "bank", "done"};
  return c < kCauses ? n[c] : "?";
}

namespace {

constexpr unsigned kNCols = aie::kCols, kNRows = aie::kRows;
constexpr uint32_t kCBase = CHAIN_DM_BASE + CHAIN_C_OFFSET;

std::string tname(Tile t) { return aie::tile_name(t); }
std::string chname(const Channel& c) {
  return tname(c.tile) + (c.dir == Dir::S2MM ? ".S2MM" : ".MM2S") + std::to_string(c.ch);
}

// Ring buffer of words with arrival times.
struct Fifo {
  std::vector<uint32_t> data;
  std::vector<uint64_t> ready;
  unsigned head = 0, size = 0, cap = 0;
  void init(unsigned c) {
    cap = c, data.assign(c, 0), ready.assign(c, 0), head = size = 0;
  }
  bool full() const { return size >= cap; }
  bool can_pop(uint64_t now) const { return size && ready[head] <= now; }
  void push(uint32_t v, uint64_t at) {
    unsigned i = (head + size) % cap;
    data[i] = v, ready[i] = at, size++;
  }
  uint32_t pop() {
    uint32_t v = data[head];
    head = (head + 1) % cap, size--;
    return v;
  }
};

struct Block64 {
  uint8_t b[64];
};
struct Cascade {
  std::vector<Block64> data;
  std::vector<uint64_t> ready;
  unsigned head = 0, size = 0, cap = 0;
  void init(unsigned c) { cap = c, data.assign(c, {}), ready.assign(c, 0); }
  bool full() const { return size >= cap; }
  bool can_pop(uint64_t now) const { return size && ready[head] <= now; }
  void push(const uint8_t* v, uint64_t at) {
    unsigned i = (head + size) % cap;
    std::memcpy(data[i].b, v, 64), ready[i] = at, size++;
  }
  void pop(uint8_t* out) {
    std::memcpy(out, data[head].b, 64);
    head = (head + 1) % cap, size--;
  }
};

struct TileState {
  Tile t;
  TileKind kind = TileKind::Core;
  std::vector<uint8_t> mem;
  int lock[64] = {};
  Bd bd[48];
  bool bd_defined[48] = {};
  uint32_t iter[48] = {};
  uint64_t bank_claim[8] = {};    // cycle + 1 of the last claim
  const void* bank_owner[8] = {};  // and who made it
  uint64_t window_writes[4] = {};  // DMA writes per 16 KiB window (compute tiles)
  bool worker = false, store = false;
};

struct Task {
  unsigned bd, repeat;
};

struct Chan {
  Channel id;
  TileState* tile = nullptr;
  std::deque<Task> queue;
  enum State { Idle, Acquire, Run } state = Idle;
  unsigned bd = 0;
  Bd desc;
  uint64_t base = 0;  // byte address of the BD's first word (tile memory or argument offset)
  uint32_t w = 0;     // words done in this BD
  // incremental n-dimensional address: index per dimension and the word offset
  uint32_t idx[4] = {};
  uint64_t off = 0;
  double credit = 0;
  unsigned gap = 0;
  int net = -1, fifo = -1;
  int arg = -1;
  bool wait = false, done = true;
  ChannelStats st;
};

struct SNet {
  int src = -1;
  std::vector<int> fifos;
};

// ---- worker event tables ----
enum Blk : uint8_t { kE, kF, kB, kS, kKPre, kKSlot, kKPost, kBlocks };
struct Ev {
  uint8_t kind, arg;
};
struct BlockTab {
  unsigned cycles = 0;
  std::vector<std::vector<Ev>> at;
  std::vector<uint8_t> bload;  // 0 none, 1 new / current step's buffer, 2 the old step's
};
struct Variant {
  BlockTab blk[kBlocks];
};

BlockTab make_block(unsigned cycles, const chain_event* ev, unsigned n) {
  BlockTab b;
  b.cycles = cycles, b.at.resize(cycles), b.bload.assign(cycles, 0);
  for (unsigned i = 0; i < n; i++) {
    const chain_event& e = ev[i];
    if (e.kind == 0) continue;
    if (e.kind == CHAIN_EV_BLOAD || e.kind == CHAIN_EV_BLOAD_OLD) {
      for (unsigned c = 0; c < e.arg; c++) b.bload[e.cycle + c] = e.kind == CHAIN_EV_BLOAD ? 1 : 2;
      continue;
    }
    b.at[e.cycle].push_back({e.kind, e.arg});
  }
  return b;
}

#define CHAIN_VARIANT(V)                                                                             \
  Variant v;                                                                                         \
  v.blk[kE] = make_block(CHAIN_##V##_E_CYCLES, CHAIN_##V##_E, CHAIN_##V##_E_EVENTS);                 \
  v.blk[kF] = make_block(CHAIN_##V##_F_CYCLES, CHAIN_##V##_F, CHAIN_##V##_F_EVENTS);                 \
  v.blk[kB] = make_block(CHAIN_##V##_B_CYCLES, CHAIN_##V##_B, CHAIN_##V##_B_EVENTS);                 \
  v.blk[kS] = make_block(CHAIN_##V##_S_CYCLES, CHAIN_##V##_S, CHAIN_##V##_S_EVENTS);                 \
  v.blk[kKPre] = make_block(CHAIN_##V##_K_PRE_CYCLES, CHAIN_##V##_K_PRE, CHAIN_##V##_K_PRE_EVENTS);  \
  v.blk[kKSlot] = make_block(CHAIN_##V##_K_SLOT_CYCLES, CHAIN_##V##_K_SLOT, CHAIN_##V##_K_SLOT_EVENTS); \
  v.blk[kKPost] = make_block(CHAIN_##V##_K_POST_CYCLES, CHAIN_##V##_K_POST, CHAIN_##V##_K_POST_EVENTS); \
  return v;
Variant variant_headw() { CHAIN_VARIANT(HEADW) }
Variant variant_headn() { CHAIN_VARIANT(HEADN) }
Variant variant_member() { CHAIN_VARIANT(MEMBER) }
Variant variant_tail() { CHAIN_VARIANT(TAIL) }
#undef CHAIN_VARIANT

struct Core {
  Tile t;
  Role role = Role::None;
  const Variant* v = nullptr;
  TileState* tile = nullptr;
  TileState* atile = nullptr;  // heads: the A store
  Cascade* in = nullptr;       // members, tail: the west neighbour's output
  Cascade out;                 // all but the tail
  Chan* out_dma = nullptr;     // MM2S 0
  uint32_t steps = 0, shift = 0, kc = 0, groups = 0, rem_groups = 0;
  std::vector<int> conv_slot, conv_cnt;  // per table position p
  std::vector<uint32_t> init_mask;       // 12-bit slot-start mask per p
  Blk blk = kE;
  unsigned idx = 0;
  uint64_t g = 0;               // global step of block B, or the old step of a seam
  uint32_t n = 0, n_next = 0;   // step within the command
  int conv = -1;
  uint32_t conv_rem = 0;
  uint32_t out_idx = 0;
  bool cmd_done = false;        // all steps of the command done (waiting for the next)
  bool started = false;
  // data
  uint8_t a[2][96][64] = {};
  uint8_t bsnap[2][CHAIN_B_BYTES] = {};
  uint64_t bsnap_writes[2] = {};
  bool bsnap_taken[2] = {}, arith_done[2] = {};
  uint32_t arith_n[2] = {};
  std::vector<int32_t> acc;  // [12][8][80]
  CoreStats st;
};

}  // namespace

struct ArrayModel::Impl {
  Params p;
  Array arr;
  Variant var[4];
  TileState tiles[kNCols][kNRows];
  std::vector<Chan> chans;
  std::map<std::tuple<int, int, int, int>, int> chan_index;
  std::vector<Fifo> fifos;
  std::vector<SNet> nets;
  std::vector<Core> cores;
  std::vector<std::string> errors;
  uint64_t now = 0;
  bool first_run = true;
  double ddr_r = 0, ddr_w = 0, ddr_t = 0;
  uint64_t ddr_read_bytes = 0, ddr_write_bytes = 0, ddr_read_wait = 0;
  bool progress = false;
  std::vector<std::span<uint8_t>> args;
  std::vector<uint64_t> step_start;
  Core* probe = nullptr;

  void error(const std::string& m) {
    if (errors.size() < 64) errors.push_back("cycle " + std::to_string(now) + ": " + m);
  }

  TileState& tile(Tile t) { return tiles[t.col][t.row]; }

  Chan& chan(const Channel& c) {
    auto key = std::make_tuple(int(c.tile.col), int(c.tile.row), int(c.dir), int(c.ch));
    auto it = chan_index.find(key);
    if (it != chan_index.end()) return chans[it->second];
    throw aie::Error("model: channel " + chname(c) + " is not part of the design");
  }
  int add_chan(const Channel& c) {
    auto key = std::make_tuple(int(c.tile.col), int(c.tile.row), int(c.dir), int(c.ch));
    auto it = chan_index.find(key);
    if (it != chan_index.end()) return it->second;
    Chan ch;
    ch.id = c, ch.tile = &tile(c.tile), ch.st.channel = c;
    chans.push_back(ch);
    chan_index[key] = int(chans.size() - 1);
    return int(chans.size() - 1);
  }

  Impl(const Array& a, const Params& pr) : p(pr), arr(a) {
    var[0] = variant_headw(), var[1] = variant_headn(), var[2] = variant_member(), var[3] = variant_tail();
    for (unsigned c = 0; c < kNCols; c++)
      for (unsigned r = 0; r < kNRows; r++) {
        TileState& t = tiles[c][r];
        t.t = Tile{uint8_t(c), uint8_t(r)};
        t.kind = aie::tile_kind(t.t);
        t.mem.assign(aie::limits(t.kind).mem_bytes, 0);
        t.store = !a.cores.empty() && tile_role(t.t, a.shape.cols) == Role::Store;
      }
    for (const CoreDef& d : a.cores) tile(d.tile).worker = true;
    // Channels: everything the starts, nets and transfers name.
    for (const Start& s : a.starts) add_chan(s.channel);
    for (const Net& n : a.nets) {
      add_chan(n.source);
      for (const Channel& s : n.sinks) add_chan(s);
    }
    for (const Transfer& t : a.transfers) add_chan(t.channel);
    // chans is final now: pointers into it stay valid.
    for (const Net& n : a.nets) {
      SNet net;
      net.src = chan_index[std::make_tuple(int(n.source.tile.col), int(n.source.tile.row), int(n.source.dir), int(n.source.ch))];
      if (n.source.dir != Dir::MM2S) throw aie::Error("model: a net must start at an MM2S channel");
      if (chans[net.src].net >= 0) throw aie::Error("model: " + chname(n.source) + " drives two nets");
      for (const Channel& s : n.sinks) {
        if (s.dir != Dir::S2MM) throw aie::Error("model: a net must end at S2MM channels");
        Chan& sc = chan(s);
        if (sc.fifo >= 0) throw aie::Error("model: " + chname(s) + " is fed by two nets");
        Fifo f;
        // Buffering at the sink plus the words in flight on the path.
        f.init(std::max(1u, p.fifo_words + std::max(1u, p.stream_latency) * unsigned(std::ceil(p.stream_words_per_cycle))));
        fifos.push_back(f);
        sc.fifo = int(fifos.size() - 1);
        net.fifos.push_back(sc.fifo);
      }
      nets.push_back(net);
      chans[net.src].net = int(nets.size() - 1);
    }
    for (const Chan& c : chans)
      if ((c.id.dir == Dir::S2MM && c.fifo < 0) || (c.id.dir == Dir::MM2S && c.net < 0))
        throw aie::Error("model: " + chname(c.id) + " is not connected to a stream");
    // Cores.
    cores.resize(a.cores.size());
    for (size_t i = 0; i < a.cores.size(); i++) {
      const CoreDef& d = a.cores[i];
      Core& c = cores[i];
      c.t = d.tile, c.role = d.role, c.tile = &tile(d.tile);
      c.st.tile = d.tile, c.st.role = d.role;
      switch (d.role) {
        case Role::HeadW: c.v = &var[0], c.atile = &tile(Tile{uint8_t(d.tile.col - 1), d.tile.row}); break;
        case Role::HeadN: c.v = &var[1], c.atile = &tile(Tile{d.tile.col, uint8_t(d.tile.row + 1)}); break;
        case Role::Member: c.v = &var[2]; break;
        case Role::Tail: c.v = &var[3]; break;
        default: throw aie::Error("model: core without a worker role");
      }
      if (c.atile && !c.atile->store) throw aie::Error("model: head " + tname(d.tile) + " has no A store beside it");
      c.steps = d.params.at(CHAIN_PARAM_STEPS), c.shift = d.params.at(CHAIN_PARAM_SHIFT),
      c.kc = d.params.at(CHAIN_PARAM_KC), c.groups = d.params.at(CHAIN_PARAM_GROUPS);
      c.conv_slot.assign(c.kc, -1), c.conv_cnt.assign(c.kc, 0), c.init_mask.assign(c.kc, 0);
      for (unsigned q = 0; q < c.kc; q++) {
        uint32_t raw = d.params.at(CHAIN_TAB_CONV + q);
        if (raw) {
          c.conv_cnt[q] = int(raw & 3u);
          c.conv_slot[q] = int(((raw & ~3u) - kCBase) / CHAIN_SLOT_BYTES);
        }
        c.init_mask[q] = d.params.at(CHAIN_TAB_INIT + q);
      }
      if (c.role != Role::Tail) c.out.init(std::max(1u, p.cascade_depth));
      c.acc.assign(CHAIN_SLOTS * 8 * CHAIN_TN, 0);
      Channel od{d.tile, Dir::MM2S, 0};
      c.out_dma = &chan(od);
    }
    for (Core& c : cores) {
      if (c.role != Role::Member && c.role != Role::Tail) continue;
      Tile w{uint8_t(c.t.col - 1), c.t.row};
      for (Core& o : cores)
        if (o.t == w) c.in = &o.out;
      if (!c.in) throw aie::Error("model: " + tname(c.t) + " has no cascade source in the west");
    }
    for (Core& c : cores)
      if (c.role == Role::Tail && c.t.row == aie::kFirstCoreRow) probe = &c;
  }

  // ---- configuration (PDI) ----
  void configure() {
    for (const LockInit& l : arr.locks) tile(l.tile).lock[l.id] = int(l.value);
    for (const BdDef& b : arr.bds) {
      TileState& t = tile(b.tile);
      t.bd[b.id] = b.bd, t.bd_defined[b.id] = true, t.iter[b.id] = b.bd.iter_current;
    }
    for (const CoreDef& d : arr.cores)
      for (size_t i = 0; i < d.params.size(); i++)
        std::memcpy(&tile(d.tile).mem[CHAIN_PARAM_OFFSET + 4 * i], &d.params[i], 4);
    for (const Start& s : arr.starts)
      if (!s.per_command) chan(s.channel).queue.push_back({s.bd, s.repeat});
  }

  // ---- locks ----
  void lock_release(TileState* t, unsigned id, int v, const char* who) {
    int& l = t->lock[id];
    l += v;
    if (l > 63 || l < 0) error(std::string(who) + ": lock " + std::to_string(id) + " of " + tname(t->t) + " out of range (" + std::to_string(l) + ")");
  }

  // ---- banks ----
  bool bank_free(TileState* t, unsigned bank, const void* who) const {
    return t->bank_claim[bank] != now + 1 || t->bank_owner[bank] == who;
  }
  void bank_take(TileState* t, unsigned bank, const void* who) { t->bank_claim[bank] = now + 1, t->bank_owner[bank] = who; }
  static unsigned bank_of(uint32_t addr) { return (addr >> 14) * 2 + ((addr >> 4) & 1); }

  // ---- DMA ----
  // Byte address of the current word, relative to the tile memory (or the argument).
  uint64_t cur_addr(const Chan& c) const { return c.base + 4 * c.off; }
  void advance_addr(Chan& c) {
    const Bd& d = c.desc;
    for (int i = 0; i < 4; i++) {
      c.idx[i]++;
      c.off += d.dim[i].step;
      if (i < 3 && d.dim[i].wrap && c.idx[i] == d.dim[i].wrap) {
        c.off -= uint64_t(d.dim[i].wrap) * d.dim[i].step;
        c.idx[i] = 0;
        continue;
      }
      break;
    }
  }

  bool begin_bd(Chan& c) {
    TileState* t = c.tile;
    if (!t->bd_defined[c.bd]) {
      error(chname(c.id) + " runs undefined BD " + std::to_string(c.bd));
      c.state = Chan::Idle, c.queue.clear();
      return false;
    }
    const Bd& d = t->bd[c.bd];
    if (d.lock_acq) {
      unsigned id = d.lock_acq_id;
      TileState* lt = t;
      if (t->kind == TileKind::Mem) {
        if (id < aie::kMemOwnLock) {
          error(chname(c.id) + " acquires a neighbour's lock");
          return false;
        }
        id -= aie::kMemOwnLock;
      }
      int& l = lt->lock[id];
      if (d.lock_acq_value < 0) {
        if (l < -d.lock_acq_value) {
          c.st.wait[kWaitLock]++;
          return false;
        }
        l += d.lock_acq_value;
      } else if (l != d.lock_acq_value) {
        c.st.wait[kWaitLock]++;
        return false;
      }
    }
    c.desc = d;
    uint64_t base = d.addr + 4ull * d.iter_step * (t->iter[c.bd] % std::max(1u, d.iter_wrap));
    if (t->kind == TileKind::Mem) {
      if (base < aie::kMemOwnAddr) {
        error(chname(c.id) + " addresses a neighbour's memory");
        return false;
      }
      base -= aie::kMemOwnAddr;
    }
    c.base = base, c.w = 0, c.off = 0;
    std::fill(std::begin(c.idx), std::end(c.idx), 0u);
    c.state = Chan::Run;
    progress = true;
    return true;
  }

  void end_bd(Chan& c) {
    TileState* t = c.tile;
    const Bd& d = c.desc;
    if (d.lock_rel_value) {
      unsigned id = d.lock_rel_id;
      if (t->kind == TileKind::Mem) id -= aie::kMemOwnLock;
      lock_release(t, id, d.lock_rel_value, chname(c.id).c_str());
    }
    if (d.iter_wrap > 1) t->iter[c.bd] = (t->iter[c.bd] + 1) % d.iter_wrap;
    c.gap = p.bd_gap;
    if (d.use_next) {
      c.bd = d.next, c.state = Chan::Acquire;
      return;
    }
    Task& task = c.queue.front();
    if (--task.repeat > 0) {
      c.bd = task.bd, c.state = Chan::Acquire;
      return;
    }
    c.queue.pop_front();
    c.state = Chan::Idle;
    if (c.id.tile.row == 0 && c.queue.empty()) c.done = true;
  }

  // One word of an MM2S channel; false when it cannot move this cycle.
  bool mm2s_word(Chan& c) {
    TileState* t = c.tile;
    const SNet& net = nets[c.net];
    for (int f : net.fifos)
      if (fifos[f].full()) {
        c.st.wait[kWaitStream]++;
        return false;
      }
    uint64_t a = cur_addr(c);
    uint32_t v = 0;
    if (t->kind == TileKind::Shim) {
      if (ddr_r < 4 || ddr_t < 4) {
        c.st.wait[kWaitDdr]++;
        ddr_read_wait++;
        return false;
      }
      std::span<const uint8_t> src = args[c.arg];
      if (a + 4 > src.size()) {
        error(chname(c.id) + " reads past its argument");
        return false;
      }
      std::memcpy(&v, src.data() + a, 4);
      ddr_r -= 4, ddr_t -= 4, ddr_read_bytes += 4;
    } else {
      if (a + 4 > t->mem.size()) {
        error(chname(c.id) + " reads outside the tile memory");
        return false;
      }
      if (t->kind == TileKind::Core && p.banks) {
        unsigned b = bank_of(uint32_t(a));
        if (!bank_free(t, b, &c)) {
          c.st.wait[kWaitBank]++;
          return false;
        }
        bank_take(t, b, &c);
      }
      std::memcpy(&v, &t->mem[a], 4);
    }
    for (int f : net.fifos) fifos[f].push(v, now + std::max(1u, p.stream_latency));
    return true;
  }

  bool s2mm_word(Chan& c) {
    TileState* t = c.tile;
    Fifo& f = fifos[c.fifo];
    if (!f.can_pop(now)) {
      c.st.wait[kWaitStream]++;
      return false;
    }
    uint64_t a = cur_addr(c);
    if (t->kind == TileKind::Shim) {
      if (ddr_w < 4 || ddr_t < 4) {
        c.st.wait[kWaitDdr]++;
        return false;
      }
      std::span<uint8_t> dst = args[c.arg];
      if (a + 4 > dst.size()) {
        error(chname(c.id) + " writes past its argument");
        return false;
      }
      uint32_t v = f.pop();
      std::memcpy(dst.data() + a, &v, 4);
      ddr_w -= 4, ddr_t -= 4, ddr_write_bytes += 4;
      return true;
    }
    if (a + 4 > t->mem.size()) {
      error(chname(c.id) + " writes outside the tile memory");
      return false;
    }
    if (t->kind == TileKind::Core) {
      if (t->worker && a < CHAIN_B0_OFFSET) error(chname(c.id) + " writes the parameters or C slots");
      if (p.banks) {
        unsigned b = bank_of(uint32_t(a));
        if (!bank_free(t, b, &c)) {
          c.st.wait[kWaitBank]++;
          return false;
        }
        bank_take(t, b, &c);
      }
      t->window_writes[a >> 14]++;
    }
    uint32_t v = f.pop();
    std::memcpy(&t->mem[a], &v, 4);
    return true;
  }

  void dma_cycle(Chan& c) {
    if (c.state == Chan::Idle) {
      if (c.queue.empty()) return;
      c.bd = c.queue.front().bd, c.state = Chan::Acquire;
    }
    c.st.active++;
    if (c.gap) {
      c.gap--;
      return;
    }
    if (c.state == Chan::Acquire && !begin_bd(c)) return;
    // At most ceil(rate) words per cycle, `rate` on average; a channel that could not use its credit keeps
    // at most one word of it.
    c.credit += p.stream_words_per_cycle;
    unsigned moved = 0, limit = unsigned(std::ceil(p.stream_words_per_cycle));
    bool blocked = false;
    while (c.credit >= 1 && moved < limit && c.state == Chan::Run) {
      bool ok = c.id.dir == Dir::MM2S ? mm2s_word(c) : s2mm_word(c);
      if (!ok) {
        blocked = true;
        break;
      }
      progress = true;
      c.credit -= 1, c.st.words++, moved++;
      c.w++;
      advance_addr(c);
      if (c.w == c.desc.len_words) end_bd(c);
    }
    if (blocked || c.state != Chan::Run) c.credit = std::min(c.credit, 1.0);
  }

  // ---- workers ----
  int step_k(uint64_t g) const { return int(g % CHAIN_A_RING); }

  // Lock (tile, own id) of an event for step g_new (the new / current step) and g_old.
  std::pair<TileState*, unsigned> core_lock(Core& c, uint8_t kind, uint64_t g_new, uint64_t g_old) {
    (void)g_new, (void)g_old;
    bool w = c.role == Role::HeadW;
    switch (kind) {
      // Counting locks (chain_abi.h): the ids do not depend on the ring position.
      case CHAIN_EV_ACQ_A0: return {c.atile, w ? CHAIN_LOCK_A_FULL(0) : CHAIN_LOCK_A_PASS};
      case CHAIN_EV_ACQ_A1: return {c.atile, CHAIN_LOCK_A_FULL(1)};
      case CHAIN_EV_REL_A0: return {c.atile, w ? CHAIN_LOCK_A_PASS : CHAIN_LOCK_A_EMPTY(0)};
      case CHAIN_EV_REL_A1: return {c.atile, CHAIN_LOCK_A_EMPTY(1)};
      case CHAIN_EV_ACQ_B0: return {c.tile, CHAIN_LOCK_B_FULL(0)};
      case CHAIN_EV_ACQ_B1: return {c.tile, CHAIN_LOCK_B_FULL(1)};
      case CHAIN_EV_REL_B0: return {c.tile, CHAIN_LOCK_B_EMPTY(0)};
      case CHAIN_EV_REL_B1: return {c.tile, CHAIN_LOCK_B_EMPTY(1)};
      case CHAIN_EV_ACQ_OUT: return {c.tile, CHAIN_LOCK_OUT_DONE};
      case CHAIN_EV_REL_OUT: return {c.tile, CHAIN_LOCK_OUT_READY};
    }
    return {nullptr, 0};
  }

  void finish_step(Core& c, uint64_t g) {
    unsigned par = unsigned(g % 2);
    if (c.arith_done[par]) return;
    c.arith_done[par] = true;
    if (!c.bsnap_taken[par]) error(tname(c.t) + ": step without B loads");
    c.bsnap_taken[par] = false;  // the next step of this parity takes a new snapshot
    if (!p.compute) return;
    const uint32_t init = c.init_mask[c.arith_n[par] % c.kc];
    const uint8_t* bb = c.bsnap[par];
    for (unsigned j = 0; j < CHAIN_SLOTS; j++) {
      int32_t* acc = &c.acc[j * 8 * CHAIN_TN];
      if ((init >> j) & 1u) std::fill(acc, acc + 8 * CHAIN_TN, 0);
      for (unsigned kb = 0; kb < 8; kb++) {
        const int8_t* av = reinterpret_cast<const int8_t*>(c.a[par][8 * j + kb]);  // a[8 i + k]
        for (unsigned nb = 0; nb < CHAIN_TN / 8; nb++) {
          unsigned pair = nb / 2, s = nb % 2;
          const int8_t* bv = reinterpret_cast<const int8_t*>(bb + ((pair * 8 + kb) * 2 + s) * 64);  // b[8 k + j]
          for (unsigned i = 0; i < 8; i++) {
            int32_t* row = acc + i * CHAIN_TN + 8 * nb;
            for (unsigned k = 0; k < 8; k++) {
              const int32_t x = av[8 * i + k];
              for (unsigned jj = 0; jj < 8; jj++) row[jj] += x * bv[8 * k + jj];
            }
          }
        }
      }
    }
  }

  void convert(Core& c) {
    const uint32_t out_off = CHAIN_OUT_OFFSET + c.out_idx * CHAIN_OUT_STRIDE;
    if (c.out_dma->state == Chan::Run && c.out_dma->base == out_off)
      error(tname(c.t) + ": conversion overwrites the staging area while it is sent");
    if (p.compute) {
      const int32_t* acc = &c.acc[c.conv * 8 * CHAIN_TN];
      uint8_t* out = &c.tile->mem[out_off];
      for (unsigned nb = 0; nb < CHAIN_TN / 8; nb++)
        for (unsigned i = 0; i < 8; i++)
          for (unsigned jj = 0; jj < 8; jj++) {
            int64_t v = (int64_t(acc[i * CHAIN_TN + 8 * nb + jj]) + ((int64_t(1) << c.shift) >> 1)) >> c.shift;
            int16_t s = int16_t(std::clamp<int64_t>(v, -32768, 32767));
            std::memcpy(out + 128 * nb + 16 * i + 2 * jj, &s, 2);
          }
    }
    c.conv++;
    c.out_idx = (c.out_idx + 1) % CHAIN_OUT_RING;
  }

  void core_cycle(Core& c) {
    const BlockTab& tab = c.v->blk[c.blk];
    const std::vector<Ev>& evs = tab.at[c.idx];
    const uint8_t bl = tab.bload[c.idx];
    const bool seam = c.blk == kS || c.blk == kKPre || c.blk == kKSlot || c.blk == kKPost || c.blk == kF;
    const uint64_t g_new = c.blk == kF ? 0 : seam ? c.g + 1 : c.g;  // step of AREAD / PUSH / ACQ / BLOAD
    const uint64_t g_old = c.g;                                       // step of REL_B / BLOAD_OLD / STEP_END
    Cause cause = kCauses;
    unsigned banks[8];
    TileState* bank_tile[8];
    unsigned nb = 0;
    for (const Ev& e : evs) {
      switch (e.kind) {
        case CHAIN_EV_ACQ_A0:
        case CHAIN_EV_ACQ_A1:
        case CHAIN_EV_ACQ_B0:
        case CHAIN_EV_ACQ_B1:
        case CHAIN_EV_ACQ_OUT: {
          auto [t, id] = core_lock(c, e.kind, g_new, g_old);
          if (t->lock[id] < 1 && cause == kCauses)
            cause = e.kind == CHAIN_EV_ACQ_OUT ? kLockOut : (e.kind == CHAIN_EV_ACQ_B0 || e.kind == CHAIN_EV_ACQ_B1) ? kLockB : kLockA;
          break;
        }
        case CHAIN_EV_AREAD:
          if (c.atile) {
            unsigned w = unsigned(g_new % CHAIN_A_RING);
            banks[nb] = 2 * w, bank_tile[nb++] = c.atile;
            banks[nb] = 2 * w + 1, bank_tile[nb++] = c.atile;
          } else if (!c.in->can_pop(now) && cause == kCauses) {
            cause = kCascadeEmpty;
          }
          break;
        case CHAIN_EV_PUSH:
          if (c.out.full() && cause == kCauses) cause = kCascadeFull;
          break;
        case CHAIN_EV_SRS:
          banks[nb] = 6, bank_tile[nb++] = c.tile;
          banks[nb] = 7, bank_tile[nb++] = c.tile;
          break;
      }
    }
    unsigned bwin = 0;
    if (bl) {
      bwin = 2 + unsigned((bl == 1 ? g_new : g_old) % 2);
      banks[nb] = 2 * bwin, bank_tile[nb++] = c.tile;
      banks[nb] = 2 * bwin + 1, bank_tile[nb++] = c.tile;
    }
    if (cause == kCauses && p.banks)
      for (unsigned i = 0; i < nb; i++)
        if (!bank_free(bank_tile[i], banks[i], &c)) cause = kBank;
    if (cause != kCauses) {
      c.st.stall[c.cmd_done && cause != kLockOut ? kDone : cause]++;
      return;
    }
    if (p.banks)
      for (unsigned i = 0; i < nb; i++) bank_take(bank_tile[i], banks[i], &c);
    progress = true;
    if (c.cmd_done && c.blk == kB) c.cmd_done = false;
    // Effects.
    if (bl) {
      uint64_t gs = bl == 1 ? g_new : g_old;
      unsigned par = unsigned(gs % 2);
      if (!c.bsnap_taken[par]) {
        c.bsnap_taken[par] = true;
        if (p.compute) std::memcpy(c.bsnap[par], &c.tile->mem[bwin == 2 ? CHAIN_B0_OFFSET : CHAIN_B1_OFFSET], CHAIN_B_BYTES);
        c.bsnap_writes[par] = c.tile->window_writes[bwin];
        c.arith_done[par] = false;
        c.arith_n[par] = bl == 1 ? (c.blk == kF ? 0 : seam ? c.n_next : c.n) : c.n;
      } else if (c.tile->window_writes[bwin] != c.bsnap_writes[par]) {
        error(tname(c.t) + ": B buffer written by the DMA while the core reads it");
        c.bsnap_writes[par] = c.tile->window_writes[bwin];
      }
    }
    for (const Ev& e : evs) {
      switch (e.kind) {
        case CHAIN_EV_ACQ_A0:
        case CHAIN_EV_ACQ_A1:
        case CHAIN_EV_ACQ_B0:
        case CHAIN_EV_ACQ_B1:
        case CHAIN_EV_ACQ_OUT: {
          auto [t, id] = core_lock(c, e.kind, g_new, g_old);
          t->lock[id]--;
          break;
        }
        case CHAIN_EV_REL_A0:
        case CHAIN_EV_REL_A1:
        case CHAIN_EV_REL_B0:
        case CHAIN_EV_REL_B1:
        case CHAIN_EV_REL_OUT: {
          auto [t, id] = core_lock(c, e.kind, g_new, g_old);
          lock_release(t, id, 1, tname(c.t).c_str());
          break;
        }
        case CHAIN_EV_AREAD: {
          uint8_t* dst = c.a[g_new % 2][e.arg];
          if (c.atile) {
            unsigned w = unsigned(g_new % CHAIN_A_RING);
            std::memcpy(dst, &c.atile->mem[w * CHAIN_A_RING_STRIDE + 64 * e.arg], 64);
          } else {
            c.in->pop(dst);
          }
          break;
        }
        case CHAIN_EV_PUSH:
          c.out.push(c.a[g_new % 2][e.arg], now + std::max(1u, p.cascade_latency));
          break;
        case CHAIN_EV_STEP_END:
          finish_step(c, g_old);
          break;
        case CHAIN_EV_SRS:
          if (e.arg == 0) {
            finish_step(c, g_old);
            convert(c);
          }
          break;
      }
    }
    // Cycle accounting.
    // A seam block starts with the old step's last VMAC cycles; the rest is the lock window and the next
    // step's loads (other) or, in K, the conversion.
    if (c.blk == kB || ((c.blk == kS || c.blk == kKPre) && c.idx < CHAIN_SEAM_OLD_CYCLES))
      c.st.mac++;
    else if (c.blk == kKSlot || (c.blk == kKPre && c.idx >= CHAIN_SEAM_OLD_CYCLES))
      c.st.conv++;
    else
      c.st.other++;
    // Next cycle.
    if (++c.idx < tab.cycles) return;
    c.idx = 0;
    switch (c.blk) {
      case kE: c.blk = kF; break;
      case kF:
        c.blk = kB, c.g = 0, c.n = 0, c.rem_groups = c.groups;
        if (&c == probe) step_start.push_back(now + 1);
        break;
      case kB: {
        if (c.n == 0) c.rem_groups = c.groups;
        uint32_t n1 = c.n + 1;
        uint32_t p1 = n1 % c.kc;
        uint32_t cnt = (n1 >= c.kc && c.conv_slot[p1] >= 0) ? std::min<uint32_t>(c.conv_cnt[p1], c.rem_groups) : 0;
        c.conv = cnt ? c.conv_slot[p1] : -1;
        c.conv_rem = cnt;
        c.rem_groups -= cnt;
        c.n_next = n1 == c.steps ? 0 : n1;
        c.blk = cnt ? kKPre : kS;
        c.st.steps++;
        if (c.n_next == 0) c.cmd_done = true;
        break;
      }
      case kKPre:
        c.blk = kKSlot;
        break;
      case kKSlot:
        if (--c.conv_rem > 0)
          c.blk = kKSlot;
        else
          c.blk = kKPost;
        break;
      default:
        c.g++, c.n = c.n_next, c.blk = kB;
        if (&c == probe) step_start.push_back(now + 1);
        break;
    }
  }

  std::string state_report() {
    std::string s = "deadlock; state:";
    char buf[256];
    for (Core& c : cores) {
      std::snprintf(buf, sizeof buf, "\n  core %s %s block %d cycle %u step %llu (n %u)", tname(c.t).c_str(), role_name(c.role),
                    int(c.blk), c.idx, (unsigned long long)c.g, c.n);
      s += buf;
    }
    for (Chan& c : chans) {
      if (c.state == Chan::Idle && c.queue.empty()) continue;
      std::snprintf(buf, sizeof buf, "\n  %s state %d bd %u word %u/%u tasks %zu", chname(c.id).c_str(), int(c.state), c.bd, c.w,
                    c.desc.len_words, c.queue.size());
      s += buf;
    }
    return s;
  }

  CommandResult run(std::span<const std::span<uint8_t>> in_args) {
    if (in_args.size() != arr.args.size()) throw aie::Error("model: wrong number of argument buffers");
    for (size_t i = 0; i < in_args.size(); i++)
      if (in_args[i].size() < arr.args[i].bytes) throw aie::Error("model: argument buffer '" + arr.args[i].name + "' is too small");
    if (first_run) configure();
    first_run = false;
    errors.clear();
    step_start.clear();
    args.assign(in_args.begin(), in_args.end());
    std::vector<CoreStats> core0;
    for (Core& c : cores) core0.push_back(c.st);
    std::vector<ChannelStats> chan0;
    for (Chan& c : chans) chan0.push_back(c.st);
    uint64_t r0 = ddr_read_bytes, w0 = ddr_write_bytes, rw0 = ddr_read_wait;
    // The transaction stream: per-command channel tasks, then the shim transfers.
    for (const Start& st : arr.starts)
      if (st.per_command) chan(st.channel).queue.push_back({st.bd, st.repeat});
    std::vector<Chan*> waited;
    for (const Transfer& t : arr.transfers) {
      Chan& c = chan(t.channel);
      TileState& ts = tile(t.channel.tile);
      ts.bd[t.bd_id] = t.bd, ts.bd_defined[t.bd_id] = true, ts.iter[t.bd_id] = 0;
      c.arg = int(t.arg), c.wait = t.wait, c.done = false;
      if (t.arg >= arr.args.size() || (t.channel.dir == Dir::MM2S) != (arr.args[t.arg].kind == aie::ArgKind::In))
        throw aie::Error("model: transfer direction does not match its argument");
      c.queue.push_back({t.bd_id, 1});
      if (t.wait) waited.push_back(&c);
    }
    for (Core& c : cores) c.cmd_done = false;
    const uint64_t start = now;
    uint64_t last_progress = now;
    CommandResult r;
    std::vector<Chan*> shim, other;
    for (Chan& c : chans) (c.id.tile.row == 0 ? shim : other).push_back(&c);
    unsigned rot = 0;
    while (true) {
      bool all = true;
      for (Chan* c : waited) all &= c->done;
      if (all) {
        r.completed = true;
        break;
      }
      if (now - start >= p.max_cycles) {
        errors.push_back("max_cycles reached");
        break;
      }
      if (now - last_progress > p.deadlock_cycles) {
        errors.push_back(state_report());
        break;
      }
      ddr_r = std::min(ddr_r + p.ddr_read, 8 * p.ddr_read);
      ddr_w = std::min(ddr_w + p.ddr_write, 8 * p.ddr_write);
      ddr_t = std::min(ddr_t + p.ddr_total, 8 * p.ddr_total);
      progress = false;
      auto dmas = [&] {
        for (size_t i = 0; i < shim.size(); i++) dma_cycle(*shim[(i + rot) % shim.size()]);
        for (Chan* c : other) dma_cycle(*c);
      };
      if (now % 2 == 0) {
        for (Core& c : cores) core_cycle(c);
        dmas();
      } else {
        dmas();
        for (Core& c : cores) core_cycle(c);
      }
      rot++;
      if (progress) last_progress = now;
      now++;
    }
    r.cycles = now - start;
    for (size_t i = 0; i < cores.size(); i++) {
      CoreStats d = cores[i].st;
      d.mac -= core0[i].mac, d.conv -= core0[i].conv, d.other -= core0[i].other, d.steps -= core0[i].steps;
      for (unsigned k = 0; k < kCauses; k++) d.stall[k] -= core0[i].stall[k];
      r.cores.push_back(d);
    }
    for (size_t i = 0; i < chans.size(); i++) {
      ChannelStats d = chans[i].st;
      d.words -= chan0[i].words, d.active -= chan0[i].active;
      for (unsigned k = 0; k < kDmaWaits; k++) d.wait[k] -= chan0[i].wait[k];
      r.channels.push_back(d);
    }
    r.ddr_read_bytes = ddr_read_bytes - r0, r.ddr_write_bytes = ddr_write_bytes - w0, r.ddr_read_wait = ddr_read_wait - rw0;
    for (uint64_t& t : step_start) t -= start;
    r.step_start = step_start;
    r.errors = errors;
    return r;
  }
};

ArrayModel::ArrayModel(const Array& array, const Params& params) : impl_(std::make_unique<Impl>(array, params)) {}
ArrayModel::~ArrayModel() = default;
CommandResult ArrayModel::run(std::span<const uint8_t> a, std::span<const uint8_t> b, std::span<uint8_t> c) {
  // The inputs are only read.
  std::span<uint8_t> args[3] = {{const_cast<uint8_t*>(a.data()), a.size()}, {const_cast<uint8_t*>(b.data()), b.size()}, c};
  return impl_->run(args);
}
CommandResult ArrayModel::run(std::span<const std::span<uint8_t>> args) { return impl_->run(args); }

}  // namespace strix::npu::gemm::model
