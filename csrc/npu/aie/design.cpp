// SPDX-License-Identifier: GPL-3.0-only
#include "design.h"

#include <algorithm>
#include <set>
#include <tuple>

#include "cdo.h"
#include "elf.h"

namespace strix::npu::aie {

Endpoint dma_source(Tile t, unsigned ch) {
  if (tile_kind(t) != TileKind::Shim) return {t, Port{PortKind::Dma, uint8_t(ch)}};
  return {t, shim_dma_mux(Dir::MM2S, ch).port, true, Dir::MM2S, uint8_t(ch)};
}
Endpoint dma_sink(Tile t, unsigned ch) {
  if (tile_kind(t) != TileKind::Shim) return {t, Port{PortKind::Dma, uint8_t(ch)}};
  return {t, shim_dma_mux(Dir::S2MM, ch).port, true, Dir::S2MM, uint8_t(ch)};
}
Endpoint core_source(Tile t) { return {t, Port{PortKind::Core, 0}}; }
Endpoint core_sink(Tile t) { return {t, Port{PortKind::Core, 0}}; }

// Where configuration goes: the CDO of the PDI or a transaction stream.
class Sink {
 public:
  virtual ~Sink() = default;
  virtual void write(uint32_t addr, uint32_t value) = 0;
  virtual void mask_write(uint32_t addr, uint32_t mask, uint32_t value) = 0;
  virtual void block_write(uint32_t addr, std::span<const uint32_t> data) = 0;
};
namespace {
struct CdoSink final : Sink {
  CdoWriter w;
  void write(uint32_t a, uint32_t v) override { w.write(a, v); }
  void mask_write(uint32_t a, uint32_t m, uint32_t v) override { w.mask_write(a, m, v); }
  void block_write(uint32_t a, std::span<const uint32_t> d) override { w.block_write(a, d); }
};
struct TxnSink final : Sink {
  TxnWriter w;
  void write(uint32_t a, uint32_t v) override { w.write(a, v); }
  void mask_write(uint32_t a, uint32_t m, uint32_t v) override { w.mask_write(a, v, m); }
  void block_write(uint32_t a, std::span<const uint32_t> d) override { w.block_write(a, d); }
};

// Token routing of a shim tile: DMA task-complete tokens leave the DMA as
// control packets with the channel's controller id and must reach the array
// controller through the switch's Ctrl slave -> South0 master. Values are the
// ones mlir-aie's NPU designs configure (packet id 15, arbiter 5, msel 3).
constexpr unsigned kTokenControllerId = 15, kTokenArbiter = 5, kTokenMsel = 3;
}  // namespace

Design::Design(unsigned cols) : cols_(cols), router_(cols) {
  if (cols < 1 || cols > kCols) throw Error("design width must be 1..8 columns");
}

void Design::check_tile(Tile t, const char* what) const {
  if (!tile_valid(t) || t.col >= cols_) throw Error(std::string(what) + ": tile " + tile_name(t) + " is outside the design");
}

void Design::place_program(Tile core, std::span<const uint32_t> words) {
  check_tile(core, "place_program");
  if (tile_kind(core) != TileKind::Core) throw Error("place_program: " + tile_name(core) + " is not a compute tile");
  if (words.empty() || words.size() * 4 > reg::kCoreProgramBytes) throw Error("place_program: program must be 1 word..16 KiB");
  if (cores_.count(core)) throw Error("core " + tile_name(core) + " already has a program");
  cores_[core].program.push_back({0, {words.begin(), words.end()}});
}

void Design::place_elf(Tile core, std::span<const uint8_t> elf) {
  check_tile(core, "place_elf");
  if (tile_kind(core) != TileKind::Core) throw Error("place_elf: " + tile_name(core) + " is not a compute tile");
  if (cores_.count(core)) throw Error("core " + tile_name(core) + " already has a program");
  ElfImage img;
  std::string err;
  if (!elf_parse(elf, &img, &err)) throw Error(err);
  Core c;
  for (ElfLoad& l : img.loads) {
    if (l.target == ElfLoad::Program) {
      c.program.push_back({l.offset, std::move(l.words)});
      continue;
    }
    int col = core.col + l.dcol, row = core.row + l.drow;
    Tile t{uint8_t(col), uint8_t(row)};
    if (col < 0 || unsigned(col) >= cols_ || row < kFirstCoreRow || row >= kRows)
      throw Error("place_elf: a data segment of " + tile_name(core) + " lies in a neighbour that is not a compute tile");
    write_data(t, l.offset, l.words);
  }
  if (c.program.empty()) throw Error("place_elf: ELF has no program-memory segment");
  cores_[core] = std::move(c);
}

void Design::write_data(Tile t, uint32_t offset, std::span<const uint32_t> words) {
  check_tile(t, "write_data");
  TileKind k = tile_kind(t);
  if (k == TileKind::Shim) throw Error("write_data: shim tiles have no data memory");
  if (offset % 4 || offset + 4ull * words.size() > limits(k).mem_bytes) throw Error("write_data: range outside the tile's data memory");
  data_[t].push_back({offset, {words.begin(), words.end()}});
}

void Design::run_write_data(Tile t, uint32_t offset, std::span<const uint32_t> words) {
  check_tile(t, "run_write_data");
  TileKind k = tile_kind(t);
  if (k == TileKind::Shim) throw Error("run_write_data: shim tiles have no data memory");
  if (words.empty()) throw Error("run_write_data: empty write");
  if (offset % 4 || offset + 4ull * words.size() > limits(k).mem_bytes)
    throw Error("run_write_data: range outside the tile's data memory");
  run_data_[t].push_back({offset, {words.begin(), words.end()}});
}

void Design::lock(Tile t, unsigned id, unsigned value) {
  check_tile(t, "lock");
  lock_offset(tile_kind(t), id);
  if (value > 63) throw Error("lock value must be 0..63");
  locks_[t][id] = value;
}

void Design::bd(Tile t, unsigned id, const Bd& desc) {
  check_tile(t, "bd");
  TileKind k = tile_kind(t);
  if (k == TileKind::Shim) throw Error("bd: shim BDs are per command, use shim_transfer");
  bd_offset(k, id);
  encode_bd(k, desc);  // validates the fields now, where the caller can see which BD
  if (desc.use_next && desc.next >= limits(k).bds) throw Error("bd: next BD out of range");
  if (k == TileKind::Core && desc.addr + 4ull * desc.len_words > limits(k).mem_bytes && desc.dim[0].wrap == 0)
    throw Error("bd: transfer runs past the compute tile's data memory");
  bds_[t][id] = desc;
}

void Design::run_bd(Tile t, unsigned id, const Bd& desc) {
  check_tile(t, "run_bd");
  TileKind k = tile_kind(t);
  if (k == TileKind::Shim) throw Error("run_bd: shim BDs are per command, use shim_transfer");
  bd_offset(k, id);
  encode_bd(k, desc);
  if (desc.use_next && desc.next >= limits(k).bds) throw Error("run_bd: next BD out of range");
  if (k == TileKind::Core && desc.addr + 4ull * desc.len_words > limits(k).mem_bytes && desc.dim[0].wrap == 0)
    throw Error("run_bd: transfer runs past the compute tile's data memory");
  run_bds_[t][id] = desc;
}

void Design::start(Tile t, Dir d, unsigned channel, unsigned first_bd, unsigned repeat) {
  check_tile(t, "start");
  TileKind k = tile_kind(t);
  if (k == TileKind::Shim) throw Error("start: shim channels are started per command, use shim_transfer");
  dma_queue_offset(k, d, channel);
  dma_queue_word(k, first_bd, repeat, false);
  // A mem tile channel can only run BDs of its half of the table: even
  // channels BD 0..23, odd channels BD 24..47 (mlir-aie AIE2 target model).
  if (k == TileKind::Mem && (first_bd >= 24) != (channel % 2 == 1))
    throw Error("start: mem tile channel " + std::to_string(channel) + " cannot run BD " + std::to_string(first_bd) +
                " (even channels use BD 0..23, odd channels 24..47)");
  for (const Start& s : starts_)
    if (s.tile == t && s.dir == d && s.channel == channel) throw Error("start: channel already started");
  starts_.push_back({t, d, uint8_t(channel), uint8_t(first_bd), uint16_t(repeat)});
}

void Design::run_start(Tile t, Dir d, unsigned channel, unsigned first_bd, unsigned repeat) {
  check_tile(t, "run_start");
  TileKind k = tile_kind(t);
  if (k == TileKind::Shim) throw Error("run_start: shim channels are started by shim_transfer");
  dma_queue_offset(k, d, channel);
  dma_queue_word(k, first_bd, repeat, false);
  if (k == TileKind::Mem && (first_bd >= 24) != (channel % 2 == 1))
    throw Error("run_start: mem tile channel " + std::to_string(channel) + " cannot run BD " + std::to_string(first_bd));
  unsigned queued = 0;
  for (const Start& s : starts_)
    if (s.tile == t && s.dir == d && s.channel == channel) throw Error("run_start: channel is started by the configuration");
  for (const Start& s : run_starts_) queued += s.tile == t && s.dir == d && s.channel == channel;
  if (queued >= 4) throw Error("run_start: a channel queue holds four tasks");
  run_starts_.push_back({t, d, uint8_t(channel), uint8_t(first_bd), uint16_t(repeat)});
}

void Design::cascade(Tile core, bool from_west, bool to_east) {
  check_tile(core, "cascade");
  if (tile_kind(core) != TileKind::Core) throw Error("cascade: " + tile_name(core) + " is not a compute tile");
  cascade_[core] = (from_west ? reg::kCoreAccumInputWest : 0) | (to_east ? reg::kCoreAccumOutputEast : 0);
}

void Design::connect(const Endpoint& source, const Endpoint& sink) {
  check_tile(source.tile, "connect");
  check_tile(sink.tile, "connect");
  std::string err;
  if (!router_.route(source.tile, source.port, sink.tile, sink.port, nullptr, &err)) throw Error(err);
  for (const Endpoint* e : {&source, &sink})
    if (e->shim_dma) {
      ShimMux m = shim_dma_mux(e->dir, e->channel);
      auto& v = mux_[e->tile];
      if (std::none_of(v.begin(), v.end(), [&](const ShimMux& o) { return o.offset == m.offset && o.mask == m.mask; }))
        v.push_back(m);
    }
}

unsigned Design::arg(std::string name, ArgKind kind, uint64_t bytes) {
  if (args_.size() >= kTxnMaxArgs) throw Error("a command carries at most 5 buffer arguments");
  args_.push_back({std::move(name), kind, bytes});
  return unsigned(args_.size() - 1);
}

void Design::shim_transfer(Tile shim, Dir d, unsigned channel, unsigned bd_id, const Bd& desc, unsigned arg, bool wait) {
  check_tile(shim, "shim_transfer");
  if (tile_kind(shim) != TileKind::Shim) throw Error("shim_transfer: " + tile_name(shim) + " is not a shim tile");
  if (arg >= args_.size()) throw Error("shim_transfer: unknown argument");
  if ((d == Dir::MM2S) != (args_[arg].kind == ArgKind::In)) throw Error("shim_transfer: direction does not match the argument kind");
  dma_queue_offset(TileKind::Shim, d, channel);
  bd_offset(TileKind::Shim, bd_id);
  encode_bd(TileKind::Shim, desc);
  if (desc.use_next) throw Error("shim_transfer: chained shim BDs are not supported");
  bool plain = true;
  for (const Bd::Dim& dm : desc.dim) plain &= dm.step == 1 && dm.wrap == 0;
  if (plain && desc.iter_wrap == 1 && desc.addr + 4ull * desc.len_words > args_[arg].bytes)
    throw Error("shim_transfer: transfer runs past argument '" + args_[arg].name + "'");
  for (const Transfer& t : transfers_) {
    if (t.shim == shim && t.bd_id == bd_id) throw Error("shim_transfer: BD already used on " + tile_name(shim));
    if (t.shim == shim && t.dir == d && t.channel == channel) throw Error("shim_transfer: channel already has a transfer");
  }
  transfers_.push_back({shim, d, uint8_t(channel), uint8_t(bd_id), desc, arg, wait});
}

void Design::token_route(Tile shim) {
  check_tile(shim, "token_route");
  if (tile_kind(shim) != TileKind::Shim) throw Error("token_route: " + tile_name(shim) + " is not a shim tile");
  token_routes_.insert(shim);
}

// Locks, BDs, channel starts and core state: everything a command can leave
// changed. Emitted into the PDI and again at the start of the full stream.
void Design::emit_dynamic(Sink& out) const {
  // DMA channels the design starts, per tile.
  std::set<std::pair<Tile, uint32_t>> channels;
  for (const std::vector<Start>* v : {&starts_, &run_starts_})
    for (const Start& s : *v) channels.insert({s.tile, dma_ctrl_offset(tile_kind(s.tile), s.dir, s.channel)});
  for (const auto& [t, c] : cores_)  // disable and hold in reset
    out.mask_write(tile_addr(t, reg::kCoreControl), reg::kCoreControlEnable | reg::kCoreControlReset, reg::kCoreControlReset);
  for (const auto& [t, off] : channels) out.mask_write(tile_addr(t, off), reg::kDmaCtrlReset, reg::kDmaCtrlReset);
  for (const auto& [t, off] : channels) out.mask_write(tile_addr(t, off), reg::kDmaCtrlReset, 0);
  // Every lock the design declares or one of the tile's own BDs uses gets a
  // defined value (0 unless declared).
  std::map<Tile, std::map<unsigned, unsigned>> lock_values = locks_;
  for (const auto& [t, m] : bds_)
    for (const auto& [id, desc] : m) {
      unsigned base = tile_kind(t) == TileKind::Mem ? kMemOwnLock : 0, n = limits(tile_kind(t)).locks;
      auto use = [&, tile = t](unsigned lk) {
        if (lk >= base && lk < base + n) lock_values[tile].emplace(lk - base, 0);
      };
      if (desc.lock_acq) use(desc.lock_acq_id);
      if (desc.lock_rel_value) use(desc.lock_rel_id);
    }
  for (const auto& [t, m] : lock_values)
    for (const auto& [id, v] : m) out.write(tile_addr(t, lock_offset(tile_kind(t), id)), v);
  for (const auto& [t, m] : bds_)
    for (const auto& [id, desc] : m) {
      TileKind k = tile_kind(t);
      std::vector<uint32_t> w = encode_bd(k, desc);
      out.block_write(tile_addr(t, bd_offset(k, id)), w);
    }
}

// The per-command part: per-command data/BDs, channel starts, shim BDs,
// address patches, shim channel starts, waits.
void Design::emit_run(TxnWriter& out) const {
  for (const auto& [t, loads] : run_data_)
    for (const auto& [off, words] : loads) {
      if (words.size() == 1)
        out.write(tile_addr(t, off), words[0]);
      else
        out.block_write(tile_addr(t, off), words);
    }
  for (const auto& [t, m] : run_bds_)
    for (const auto& [id, desc] : m) {
      TileKind k = tile_kind(t);
      std::vector<uint32_t> w = encode_bd(k, desc);
      out.block_write(tile_addr(t, bd_offset(k, id)), w);
    }
  for (const Start& s : run_starts_) {
    TileKind k = tile_kind(s.tile);
    out.write(tile_addr(s.tile, dma_queue_offset(k, s.dir, s.channel)), dma_queue_word(k, s.bd, s.repeat, false));
  }
  std::vector<const Transfer*> order;
  for (Dir d : {Dir::S2MM, Dir::MM2S})  // receivers are armed before data is sent
    for (const Transfer& t : transfers_)
      if (t.dir == d) order.push_back(&t);
  for (const Transfer* t : order) {
    uint32_t ctrl = tile_addr(t->shim, dma_ctrl_offset(TileKind::Shim, t->dir, t->channel));
    // Controller id for the completion token; mask and value as mlir-aie's
    // runtime sequences write them (5 bits of CONTROLLER_ID).
    if (t->wait) out.mask_write(ctrl, kTokenControllerId << 8, 0x1Fu << 8);
    Bd desc = t->desc;
    desc.addr = 0;  // the DDR_PATCH adds buffer address + offset
    uint32_t bd = tile_addr(t->shim, bd_offset(TileKind::Shim, t->bd_id));
    out.block_write(bd, encode_bd(TileKind::Shim, desc));
    out.ddr_patch(bd + 4, t->arg, t->desc.addr);
    out.write(ctrl + 4, dma_queue_word(TileKind::Shim, t->bd_id, 1, t->wait));
  }
  std::vector<const Transfer*> waits;
  for (const Transfer* t : order)
    if (t->wait) waits.push_back(t);
  if (merge_sync_)
    std::stable_sort(waits.begin(), waits.end(), [](const Transfer* a, const Transfer* b) {
      return std::tuple(a->dir, a->channel, a->shim.col) < std::tuple(b->dir, b->channel, b->shim.col);
    });
  for (size_t i = 0; i < waits.size();) {
    size_t n = 1;
    while (merge_sync_ && i + n < waits.size() && waits[i + n]->dir == waits[i]->dir &&
           waits[i + n]->channel == waits[i]->channel && waits[i + n]->shim.col == waits[i]->shim.col + n)
      n++;
    out.sync(waits[i]->shim, waits[i]->dir, waits[i]->channel, unsigned(n), 1);
    i += n;
  }
}

Program Design::build() const {
  auto has_bd = [&](Tile t, unsigned id, bool allow_run) {
    if (auto it = bds_.find(t); it != bds_.end() && it->second.count(id)) return true;
    if (allow_run) {
      if (auto it = run_bds_.find(t); it != run_bds_.end() && it->second.count(id)) return true;
    }
    return false;
  };
  for (const Start& s : starts_)
    if (!has_bd(s.tile, s.bd, false))
      throw Error("start: " + tile_name(s.tile) + " BD " + std::to_string(s.bd) + " is not defined");
  for (const Start& s : run_starts_)
    if (!has_bd(s.tile, s.bd, true))
      throw Error("start: " + tile_name(s.tile) + " BD " + std::to_string(s.bd) + " is not defined");
  for (const auto& [t, m] : bds_)
    for (const auto& [id, desc] : m)
      if (desc.use_next && !m.count(desc.next))
        throw Error(tile_name(t) + " BD " + std::to_string(id) + " chains to undefined BD " + std::to_string(desc.next));
  for (const auto& [t, m] : run_bds_)
    for (const auto& [id, desc] : m)
      if (desc.use_next && !has_bd(t, desc.next, true))
        throw Error(tile_name(t) + " run BD " + std::to_string(id) + " chains to undefined BD " + std::to_string(desc.next));
  std::set<Tile> token_shims = token_routes_;
  for (const Transfer& t : transfers_)
    if (t.wait) token_shims.insert(t.shim);

  auto emit_starts = [&](Sink& out, bool reset_pc) {
    for (const Start& s : starts_) {
      TileKind k = tile_kind(s.tile);
      out.write(tile_addr(s.tile, dma_queue_offset(k, s.dir, s.channel)), dma_queue_word(k, s.bd, s.repeat, false));
    }
    for (const auto& [t, c] : cores_) {
      out.mask_write(tile_addr(t, reg::kCoreControl), reg::kCoreControlReset, 0);
      if (reset_pc) out.write(tile_addr(t, reg::kCorePc), 0);
    }
    for (const auto& [t, c] : cores_)
      out.mask_write(tile_addr(t, reg::kCoreControl), reg::kCoreControlEnable, reg::kCoreControlEnable);
  };

  // ---- PDI ----
  CdoSink cdo;
  // Cores are held in reset while their memories are written: this first
  // pass of emit_dynamic's reset writes is repeated inside it, harmlessly.
  for (const auto& [t, c] : cores_)
    cdo.mask_write(tile_addr(t, reg::kCoreControl), reg::kCoreControlEnable | reg::kCoreControlReset, reg::kCoreControlReset);
  for (const auto& [t, c] : cores_)
    for (const auto& [off, words] : c.program) cdo.block_write(tile_addr(t, reg::kCoreProgramMemory + off), words);
  for (const auto& [t, loads] : data_)
    for (const auto& [off, words] : loads) cdo.block_write(tile_addr(t, off), words);
  emit_dynamic(cdo);
  for (const Hop& h : router_.connections()) {
    TileKind k = tile_kind(h.tile);
    // Master first, then the slave enable, as aie-rt's XAie_StrmConnCctEnable.
    cdo.write(tile_addr(h.tile, ss_master_offset(k, h.master)), reg::kSsEnable | uint32_t(port_index(k, h.slave, false)));
    cdo.write(tile_addr(h.tile, ss_slave_offset(k, h.slave)), reg::kSsEnable);
  }
  for (const auto& [t, v] : cascade_) cdo.write(tile_addr(t, reg::kCoreAccumControl), v);
  for (const auto& [t, v] : mux_)
    for (const ShimMux& m : v) cdo.mask_write(tile_addr(t, m.offset), m.mask, m.value);
  for (Tile t : token_shims) {
    Port ctrl{PortKind::Ctrl, 0}, south0{PortKind::South, 0};
    cdo.write(tile_addr(t, ss_master_offset(TileKind::Shim, south0)),
              reg::kSsEnable | reg::kSsPacket | (1u << (3 + kTokenMsel)) | kTokenArbiter);
    cdo.write(tile_addr(t, ss_slave_offset(TileKind::Shim, ctrl)), reg::kSsEnable | reg::kSsPacket);
    cdo.write(tile_addr(t, ss_slot_offset(TileKind::Shim, ctrl, 0)),
              (kTokenControllerId << 24) | (0x1Fu << 16) | (1u << 8) | (kTokenMsel << 4) | kTokenArbiter);
  }
  emit_starts(cdo, false);

  Program p;
  Pdi pdi;
  pdi.cdo = cdo.w.words();
  p.pdi = pdi_build(pdi);
  p.args = args_;
  p.cols = uint8_t(cols_);

  // ---- transaction streams ----
  TxnWriter lean;
  emit_run(lean);
  p.txn_lean = lean.bytes();
  TxnSink full;
  emit_dynamic(full);
  emit_starts(full, true);
  emit_run(full.w);
  p.txn_full = full.w.bytes();
  std::string err;
  if (!txn_patches(p.txn_lean, &p.patches_lean, &err) || !txn_patches(p.txn_full, &p.patches_full, &err)) throw Error(err);
  return p;
}

}  // namespace strix::npu::aie
