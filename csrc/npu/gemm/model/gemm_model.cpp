// SPDX-License-Identifier: GPL-3.0-only
// gemm_model: runs the array model of the chain GEMM and reports cycles, TOPS,
// per-core idle time by cause and the busiest channels. Host only.
//
//   gemm_model [options]                timing of one shape (no arithmetic)
//   gemm_model --check [options]        random int8 inputs, arithmetic on, compare with gemm::reference
//   gemm_model --dump DIR [options]     write DIR/chain_<rows>.pdi, _full.txn, _lean.txn (needs the ELFs);
//                                       with --cols N < 8: DIR/chain_<rows>_c<N>.*
//   gemm_model --probe [--kc N] [--passes LIST] [--probe-cols LIST] [--dump DIR]
//                                       the stream-rate probe (bringup.h) in the model: data check and
//                                       words per cycle per mem tile channel; --dump writes
//                                       DIR/probe_p<passes>.pdi, _full.txn, _lean.txn for each passes value
//
// Options: --rows N (8192) --k K (2560) --shift S (0) --rate WORDS_PER_CYCLE (1.8, measured) --fifo N (8)
//   --latency N (4) --gap N (0) --cascade N (2) --ddr READ,WRITE,TOTAL (bytes/cycle; 30.8,30.1,37.3)
//   --no-banks --commands N (2) --used-n N (16480) --submit-us X (25) --seed N --elf-dir DIR --cores
//   --pitch N (1200; C row pitch in int16) --block-major (block-major C instead of row-major)
//   --cols N (8; 4..7 = the bring-up slice on columns 0..N-1)
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "../bringup.h"
#include "../gemm_design.h"
#include "array_model.h"

using namespace strix::npu;
using namespace strix::npu::gemm;

static void usage() {
  std::fprintf(stderr, "usage: gemm_model [--check | --dump DIR] [--rows N] [--k K] [--shift S] [--rate R] [--fifo N]\n"
                       "  [--latency N] [--gap N] [--cascade N] [--ddr R,W,T] [--no-banks] [--commands N] [--used-n N]\n"
                       "  [--submit-us X] [--seed N] [--elf-dir DIR] [--cores] [--pitch N] [--block-major] [--cols N]\n"
                       "  gemm_model --probe [--kc N] [--passes LIST] [--probe-cols LIST] [--rate R] [--dump DIR]\n");
  std::exit(64);
}

static bool write_file(const std::string& path, const std::vector<uint8_t>& b) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
  return bool(f);
}

static bool g_cores = false;

static void report(const model::CommandResult& r, const model::Params& p, const Shape& s, unsigned index) {
  std::printf("command %u: %s, %llu cycles = %.1f us\n", index, r.completed ? "completed" : "NOT completed",
              (unsigned long long)r.cycles, r.seconds(p) * 1e6);
  for (const std::string& e : r.errors) std::printf("  error: %s\n", e.c_str());
  // Cores: averages over the 30 workers.
  double tot = double(r.cycles), mac = 0, conv = 0, other = 0, stall[model::kCauses] = {};
  double mac_min = 1, mac_max = 0;
  for (const model::CoreStats& c : r.cores) {
    double f = c.mac / tot;
    mac += f, conv += c.conv / tot, other += c.other / tot;
    mac_min = std::min(mac_min, f), mac_max = std::max(mac_max, f);
    for (unsigned k = 0; k < model::kCauses; k++) stall[k] += c.stall[k] / tot;
  }
  double n = double(r.cores.size());
  std::printf("  workers: VMAC %.2f %% of cycles (min %.2f, max %.2f), conversion %.2f %%, start %.2f %%\n", 100 * mac / n,
              100 * mac_min, 100 * mac_max, 100 * conv / n, 100 * other / n);
  std::printf("  stalls (%% of cycles, mean over workers):");
  for (unsigned k = 0; k < model::kCauses; k++) std::printf(" %s %.2f;", model::cause_name(model::Cause(k)), 100 * stall[k] / n);
  std::printf("\n");
  // Per role.
  for (Role role : {Role::HeadW, Role::HeadN, Role::Member, Role::Tail}) {
    double m = 0, cnt = 0, st[model::kCauses] = {};
    for (const model::CoreStats& c : r.cores)
      if (c.role == role) {
        m += c.mac / tot, cnt++;
        for (unsigned k = 0; k < model::kCauses; k++) st[k] += c.stall[k] / tot;
      }
    std::printf("    %-6s x%-2.0f VMAC %.2f %%:", role_name(role), cnt, 100 * m / cnt);
    for (unsigned k = 0; k < model::kCauses; k++)
      if (st[k] > 0) std::printf(" %s %.2f;", model::cause_name(model::Cause(k)), 100 * st[k] / cnt);
    std::printf("\n");
  }
  if (g_cores)
    for (const model::CoreStats& c : r.cores) {
      std::printf("    core %s %-6s steps %llu VMAC %.2f %% conv %.2f %% idle %.2f %%:", aie::tile_name(c.tile).c_str(),
                  role_name(c.role), (unsigned long long)c.steps, 100 * c.mac / tot, 100 * c.conv / tot,
                  100 * (1 - (c.mac + c.conv) / tot));
      for (unsigned k = 0; k < model::kCauses; k++)
        if (c.stall[k]) std::printf(" %s %.2f;", model::cause_name(model::Cause(k)), 100 * c.stall[k] / tot);
      std::printf("\n");
    }
  // Channels: utilization by group.
  struct G {
    const char* name;
    double util = 0, maxu = 0, cnt = 0, wait[model::kDmaWaits] = {};
  };
  auto group = [&](const model::ChannelStats& c) -> int {
    const Channel& ch = c.channel;
    Role role = tile_role(ch.tile);
    if (ch.tile.row == 0) return ch.dir == aie::Dir::S2MM ? 0 : ch.ch == 0 ? 1 : 2;
    if (ch.tile.row == 1) return ch.dir == aie::Dir::S2MM ? (ch.ch == 4 ? 3 : 4) : (ch.ch < 4 ? 5 : 6);
    if (role == Role::Store) return 7;
    return ch.dir == aie::Dir::S2MM ? 8 : 9;
  };
  G g[10] = {{"shim S2MM (C out)"},     {"shim MM2S0 (B fill)"},    {"shim MM2S1 (A)"},
             {"mem S2MM4 (B fill)"},    {"mem S2MM0-3 (C in)"},     {"mem MM2S0-3 (B replay)"},
             {"mem MM2S4-5 (C out)"},   {"store S2MM (A)"},         {"worker S2MM (B)"},
             {"worker MM2S (C)"}};
  for (const model::ChannelStats& c : r.channels) {
    G& x = g[group(c)];
    double u = c.words / tot;
    x.util += u, x.maxu = std::max(x.maxu, u), x.cnt++;
    for (unsigned k = 0; k < model::kDmaWaits; k++) x.wait[k] += double(c.wait[k]) / tot;
  }
  std::printf("  channels (words per cycle, mean / max; waits as fraction of cycles):\n");
  for (G& x : g)
    if (x.cnt)
      std::printf("    %-24s x%-3.0f %.3f / %.3f   lock %.3f stream %.3f bank %.4f ddr %.3f\n", x.name, x.cnt, x.util / x.cnt,
                  x.maxu, x.wait[0] / x.cnt, x.wait[1] / x.cnt, x.wait[2] / x.cnt, x.wait[3] / x.cnt);
  std::printf("  DDR: read %.2f MB (%.1f GB/s), write %.2f MB (%.1f GB/s); read waits %llu channel-cycles\n",
              r.ddr_read_bytes / 1e6, r.ddr_read_bytes / r.seconds(p) / 1e9, r.ddr_write_bytes / 1e6,
              r.ddr_write_bytes / r.seconds(p) / 1e9, (unsigned long long)r.ddr_read_wait);
  // Steady state from the probe worker's step starts (middle half of the command).
  const auto& ss = r.step_start;
  if (ss.size() > 8) {
    size_t a = ss.size() / 4, b = 3 * ss.size() / 4;
    double period = double(ss[b] - ss[a]) / double(b - a);
    double tops = s.workers() * 960.0 * 512 * 2 / (period / (p.clock_ghz * 1e9)) / 1e12;
    size_t f = std::min<size_t>(s.kc(), ss.size() - 1);
    std::printf("  steady state (tail of row 2, steps %zu..%zu): %.1f cycles per step = %.2f TOPS on %u workers; "
                "first K pass %.1f cycles per step\n",
                a, b, period, tops, s.workers(), double(ss[f] - ss[0]) / double(f));
  }
}

static std::vector<unsigned> parse_list(const char* text) {
  std::vector<unsigned> v;
  for (const char* p = text; *p;) {
    v.push_back(unsigned(std::strtoul(p, const_cast<char**>(&p), 0)));
    if (*p == ',') p++;
    else if (*p) usage();
  }
  return v;
}

// The stream-rate probe in the model: per passes value one command with random input, checked, and the
// rate from the difference of the command times.
static int run_probe(ProbeOptions o, const std::vector<unsigned>& passes, model::Params p, const std::string& dump, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<double> x, y;
  int failures = 0;
  for (unsigned np : passes) {
    o.passes = np;
    Array arr = make_stream_probe(o);
    if (!dump.empty()) {
      aie::Program prog = make_design(arr, Elfs{}).build();
      std::string base = dump + "/probe_p" + std::to_string(np);
      if (!write_file(base + ".pdi", prog.pdi) || !write_file(base + "_full.txn", prog.txn_full) ||
          !write_file(base + "_lean.txn", prog.txn_lean))
        throw aie::Error("cannot write to " + dump);
      std::printf("wrote %s.pdi (%zu B), _full.txn (%zu B), _lean.txn (%zu B)\n", base.c_str(), prog.pdi.size(),
                  prog.txn_full.size(), prog.txn_lean.size());
    }
    std::vector<uint8_t> in(arr.args[0].bytes), out(arr.args[1].bytes, 0xA5);
    for (auto& v : in) v = uint8_t(rng());
    model::ArrayModel m(arr, p);
    std::span<uint8_t> args[2] = {in, out};
    model::CommandResult r = m.run(args);
    bool exact = out == probe_expected(o, in);
    std::printf("probe kc %u passes %u, %zu columns: %s, %llu cycles, %llu words per mem tile channel; data %s\n", o.kc, np,
                o.cols.size(), r.completed ? "completed" : "NOT completed", (unsigned long long)r.cycles,
                (unsigned long long)probe_words_per_channel(o), exact ? "exact" : "WRONG");
    for (const std::string& e : r.errors) std::printf("  error: %s\n", e.c_str());
    failures += !r.completed || !r.errors.empty() || !exact;
    x.push_back(double(probe_words_per_channel(o))), y.push_back(double(r.cycles));
  }
  if (x.size() >= 2 && x.back() > x.front())
    std::printf("probe rate: %.3f words per cycle per mem tile channel (difference of the first and last command)\n",
                (x.back() - x.front()) / (y.back() - y.front()));
  return failures ? 1 : 0;
}

int main(int argc, char** argv) {
  Shape s;
  s.rows = 8192;
  model::Params p;
  bool check = false, probe = false;
  ProbeOptions po;
  std::vector<unsigned> passes = {1, 4};
  std::string dump, elf_dir = STRIX_NPU_CHAIN_ELF_DIR;
  if (const char* e = std::getenv("STRIX_NPU_CHAIN_ELF_DIR")) elf_dir = e;
  unsigned commands = 2, used_n = 16480;
  double submit_us = 25;
  uint64_t seed = 1;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto val = [&]() -> const char* {
      if (i + 1 >= argc) usage();
      return argv[++i];
    };
    if (a == "--check") check = true;
    else if (a == "--dump") dump = val();
    else if (a == "--rows") s.rows = uint32_t(std::atoi(val()));
    else if (a == "--k") s.k = uint32_t(std::atoi(val()));
    else if (a == "--shift") s.shift = uint32_t(std::atoi(val()));
    else if (a == "--rate") p.stream_words_per_cycle = std::atof(val());
    else if (a == "--fifo") p.fifo_words = unsigned(std::atoi(val()));
    else if (a == "--latency") p.stream_latency = unsigned(std::atoi(val()));
    else if (a == "--gap") p.bd_gap = unsigned(std::atoi(val()));
    else if (a == "--cascade") p.cascade_depth = unsigned(std::atoi(val()));
    else if (a == "--ddr") {
      if (std::sscanf(val(), "%lf,%lf,%lf", &p.ddr_read, &p.ddr_write, &p.ddr_total) != 3) usage();
    } else if (a == "--no-banks") p.banks = false;
    else if (a == "--commands") commands = unsigned(std::atoi(val()));
    else if (a == "--used-n") used_n = unsigned(std::atoi(val()));
    else if (a == "--submit-us") submit_us = std::atof(val());
    else if (a == "--seed") seed = uint64_t(std::atoll(val()));
    else if (a == "--elf-dir") elf_dir = val();
    else if (a == "--cores") g_cores = true;
    else if (a == "--pitch") s.pitch = uint32_t(std::atoi(val()));
    else if (a == "--block-major") s.c_row_major = false;
    else if (a == "--cols") s.cols = uint32_t(std::atoi(val()));
    else if (a == "--probe") probe = true;
    else if (a == "--kc") po.kc = uint32_t(std::atoi(val()));
    else if (a == "--passes") passes = parse_list(val());
    else if (a == "--probe-cols") po.cols = parse_list(val());
    else usage();
  }
  try {
    if (probe) return run_probe(po, passes, p, dump, seed);
    s.check();
    Array arr = make_array(s);
    if (!dump.empty()) {
      if (elf_dir.empty()) throw aie::Error("--dump needs the ELF directory (--elf-dir or STRIX_NPU_CHAIN_ELF_DIR)");
      aie::Program prog = build_program(s, load_elfs(elf_dir));
      std::string base = dump + "/chain_" + std::to_string(s.rows) + (s.cols < kArrayCols ? "_c" + std::to_string(s.cols) : "");
      if (!write_file(base + ".pdi", prog.pdi) || !write_file(base + "_full.txn", prog.txn_full) ||
          !write_file(base + "_lean.txn", prog.txn_lean))
        throw aie::Error("cannot write to " + dump);
      std::printf("wrote %s.pdi (%zu B), %s_full.txn (%zu B), %s_lean.txn (%zu B)\n", base.c_str(), prog.pdi.size(),
                  base.c_str(), prog.txn_full.size(), base.c_str(), prog.txn_lean.size());
      return 0;
    }
    p.compute = check;
    std::printf("shape: rows %u, K %u, shift %u; %u steps per command; A %.2f MB, B %.2f MB, C %.2f MB\n", s.rows, s.k, s.shift,
                s.steps(), s.a_bytes() / 1e6, s.b_bytes() / 1e6, s.c_bytes() / 1e6);
    std::printf("params: %.2f words/cycle per stream, fifo %u, latency %u, BD gap %u, cascade depth %u, DDR %.1f/%.1f/%.1f B/cycle, "
                "banks %s\n",
                p.stream_words_per_cycle, p.fifo_words, p.stream_latency, p.bd_gap, p.cascade_depth, p.ddr_read, p.ddr_write,
                p.ddr_total, p.banks ? "on" : "off");
    model::ArrayModel m(arr, p);
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> a(s.a_bytes()), b(s.b_bytes()), c(s.c_bytes());
    std::vector<model::CommandResult> results;
    int failures = 0;
    for (unsigned cmd = 0; cmd < commands; cmd++) {
      std::vector<int8_t> au, bu;
      if (check) {
        au.resize(uint64_t(s.rows) * s.k), bu.resize(uint64_t(s.k) * s.panel_n());
        for (auto& v : au) v = int8_t(rng());
        for (auto& v : bu) v = int8_t(rng());
        pack_a(s, au.data(), a.data());
        pack_b(s, bu.data(), b.data());
        std::fill(c.begin(), c.end(), uint8_t(0xA5));
      }
      model::CommandResult r = m.run(a, b, c);
      report(r, p, s, cmd);
      if (check) {
        std::vector<int16_t> got(uint64_t(s.rows) * s.panel_n()), want(got.size());
        unpack_c(s, c.data(), got.data());
        reference(s, au.data(), bu.data(), want.data());
        size_t bad = 0;
        for (size_t i = 0; i < got.size(); i++) bad += got[i] != want[i];
        std::printf("  result: %zu of %zu int16 differ from the reference\n", bad, got.size());
        failures += bad != 0;
      }
      failures += !r.completed || !r.errors.empty();
      results.push_back(r);
    }
    // Layer estimate from the last (lean) command.
    const model::CommandResult& r = results.back();
    const unsigned pn = s.panel_n();
    unsigned panels = (used_n + pn - 1) / pn;
    double cmd_s = r.seconds(p), macs_used = double(s.rows) * s.k * used_n;
    double array_tops = 2.0 * s.rows * s.k * pn / cmd_s / 1e12;
    double layer_s = panels * (cmd_s + submit_us * 1e-6);
    std::printf("layer: %u panels of %u (N %u used): command %.1f us -> %.2f TOPS per command on one panel; "
                "with %.0f us submit per command %.2f ms per layer = %.2f TOPS on the used N\n",
                panels, pn, used_n, cmd_s * 1e6, array_tops, submit_us, layer_s * 1e3, 2.0 * macs_used / layer_s / 1e12);
    // Where the peak goes, each factor from the model run (submit from --submit-us).
    const auto& ss = r.step_start;
    if (ss.size() > 8) {
      size_t i0 = ss.size() / 4, i1 = 3 * ss.size() / 4;
      double period = double(ss[i1] - ss[i0]) / double(i1 - i0);
      double peak = 32 * 512 * 2 * p.clock_ghz * 1e9 / 1e12, t = peak;
      double ideal_steps = double(s.groups()) * s.kc() / kSlots;
      struct F {
        const char* what;
        double f;
      } fs[] = {{"workers of the 32 cores", s.workers() / 32.0},
                {"conversion (steady-state cycles per step vs 960)", 960.0 / period},
                {"idle slots of the staggered start (ideal steps / steps)", ideal_steps / s.steps()},
                {"first K pass (B fill), pipeline fill and drain", s.steps() * period / double(r.cycles)},
                {"padding of N to whole panels", double(used_n) / (panels * pn)},
                {"submit per command", cmd_s / (cmd_s + submit_us * 1e-6)}};
      std::printf("gap to peak: %.2f TOPS (32 cores x 512 MAC x 2 x %.2f GHz)\n", peak, p.clock_ghz);
      for (const F& f : fs) {
        double next = t * f.f;
        std::printf("  %-58s x %.4f  %6.2f -> %6.2f TOPS (-%.2f)\n", f.what, f.f, t, next, t - next);
        t = next;
      }
    }
    return failures ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gemm_model: %s\n", e.what());
    return 2;
  }
}
