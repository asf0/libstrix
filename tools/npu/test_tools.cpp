// SPDX-License-Identifier: GPL-3.0-only
// Host tests of the tool library: the offline program checks, the loopback
// builders, the chain GEMM helpers. No driver, fake or real.
#include <cmath>
#include <cstdio>
#include <cstring>

#include <filesystem>
#include <random>
#include <unistd.h>

#include "aie/listing.h"
#include "chain.h"
#include "gemm/bringup.h"
#include "loop.h"
#include "program.h"

using namespace npu_tools;

static int g_failed = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
      ++g_failed;                                                      \
    }                                                                  \
  } while (0)

template <class F>
static int fatal_code(F&& f) {
  try {
    f();
  } catch (const Fatal& e) {
    return e.code;
  }
  return -1;
}

static void test_programs() {
  // Every loopback the tools build parses, is fully explained by the device
  // model, and yields the transfers it was asked for.
  struct {
    LoopSpec spec;
    std::size_t transfers;
  } cases[] = {
      {{8, {}, 1, 1024, aie::LoopbackDepth::Shim, false, false, {}}, 8},
      {{8, {}, 1, 1024, aie::LoopbackDepth::MemTile, true, false, {}}, 8},
      {{8, {}, 1, 1024, aie::LoopbackDepth::CoreDma, false, false, {}}, 8},
      {{8, {3}, 1, 4096, aie::LoopbackDepth::Shim, false, false, {}}, 1},
      {{8, {0, 1, 2, 3}, 2, 1 << 20, aie::LoopbackDepth::Shim, true, false, {}}, 8},
      {{8, {}, 2, 256, aie::LoopbackDepth::Shim, false, true, {}}, 16},
      {{2, {}, 1, 64, aie::LoopbackDepth::Shim, false, false, {}}, 2},
  };
  for (const auto& c : cases) {
    const aie::Program p = build_loop(c.spec);
    CHECK(check_pdi(p.pdi, "pdi") < c.spec.cols);
    for (const auto* txn : {&p.txn_full, &p.txn_lean}) {
      const StreamReport r = check_stream(*txn, "stream");
      CHECK(r.listing_complete);
      std::uint64_t in = 0, out = 0;
      const std::vector<Region> regions = loop_regions(r, "stream", &in, &out, c.spec.sink_only);
      CHECK(regions.size() == c.transfers);
      CHECK(in == c.transfers * c.spec.words * 4ull);
      CHECK(out == (c.spec.sink_only ? 0 : in));
      for (std::size_t i = 0; i < regions.size(); ++i) {
        CHECK(regions[i].bytes == c.spec.words * 4ull);
        if (!c.spec.sink_only) CHECK(regions[i].in_off == regions[i].out_off);
      }
    }
    aie::ListStats stats;
    std::string text, err;
    CHECK(aie::list_pdi(p.pdi, &text, &stats, &err) && stats.complete());
  }
  CHECK(fatal_code([] { build_loop({8, {1, 1}, 1, 16, aie::LoopbackDepth::Shim, false, false, {}}); }) == kUsage);
  CHECK(fatal_code([] { build_loop({8, {2}, 1, 16, aie::LoopbackDepth::MemTile, false, false, {}}); }) == kUsage);
  CHECK(fatal_code([] { build_loop({8, {}, 1, 70000, aie::LoopbackDepth::MemTile, false, false, {}}); }) == kUsage);

  // A stream that sets AxQoS, AxCACHE or the secure bit on a shim BD is refused.
  const aie::Program p = build_loop({});
  aie::TxnHeader header;
  std::vector<aie::TxnOp> ops;
  std::string err;
  CHECK(aie::txn_parse(p.txn_full, &header, &ops, &err));
  for (int variant = 0; variant < 4; ++variant) {
    std::vector<aie::TxnOp> bent = ops;
    bool done = false;
    for (aie::TxnOp& op : bent) {
      if (done || op.kind != aie::TxnOp::BlockWrite || aie::addr_tile(op.addr).row != 0 || op.data.size() != 8) continue;
      if (variant == 0) op.data[5] |= 15u << 20;                         // AxQoS 15
      if (variant == 1) op.data[5] = (op.data[5] & ~(15u << 24)) | (3u << 24);  // AxCACHE 3
      if (variant == 2) op.data[3] |= 1u << 30;                          // secure
      if (variant == 3) op.data[4] &= ~(3u << 30);                       // burst only: allowed
      done = true;
    }
    CHECK(done);
    const std::vector<std::uint8_t> bytes = aie::txn_encode(header, bent);
    CHECK(fatal_code([&] { check_stream(bytes, "bent"); }) == (variant == 3 ? -1 : kUsage));
  }
  std::vector<std::uint8_t> junk = p.txn_full;
  junk.resize(junk.size() - 4);
  CHECK(fatal_code([&] { check_stream(junk, "junk"); }) == kUsage);
  CHECK(fatal_code([&] { check_pdi(junk, "junk"); }) == kUsage);
}

static void test_small_things() {
  const Stat s = stat_of({5, 1, 3, 2, 4, 6, 7, 8, 9, 10});
  CHECK(s.min == 1 && s.max == 10 && s.median == 5.5 && s.p90 == 9 && s.n == 10);
  const double x[] = {1, 2, 4, 13}, y[] = {110, 210, 410, 1310};
  const Fit f = fit_line(x, y);
  CHECK(std::fabs(f.intercept - 10) < 1e-9 && std::fabs(f.slope - 100) < 1e-9);
  CHECK(parse_num("64k", "x") == 65536 && parse_num("0x10", "x") == 16 && parse_num("2g", "x") == 2ull << 30);
  CHECK(fatal_code([] { parse_num("12q", "x"); }) == kUsage);
  CHECK(fatal_code([] { parse_num("-1", "x"); }) == kUsage);
  CHECK((parse_list("1,2,4,13", "x") == std::vector<std::uint64_t>{1, 2, 4, 13}));
  const char* argv[] = {"tool", "--words", "4k", "--fake", "--oops"};
  Args args(5, const_cast<char**>(argv));
  CHECK(args.num("--words", 1) == 4096 && args.flag("--fake") && !args.flag("--lean"));
  CHECK(fatal_code([&] { args.done(); }) == kUsage);
  HostMem mem(5000);
  CHECK(mem.size() == 8192 && reinterpret_cast<std::uintptr_t>(mem.data()) % (2 << 20) == 0);
}

// The chain GEMM's host side: index formulas against the gemm packers, the
// tools' packers, the fake model against gemm::reference, save/load.
static void test_chain() {
  for (std::uint32_t cols : {8u, 4u})
    for (std::uint32_t k : {2560u, 1536u}) {
      gemm::Shape s;
      s.rows = 48, s.k = k, s.cols = cols, s.pitch = s.panel_n();
      std::mt19937 rng(cols * k);
      std::vector<std::int8_t> a(std::size_t{s.rows} * k), b(std::size_t{k} * s.panel_n());
      for (auto& v : a) v = std::int8_t(rng() | 1);
      for (auto& v : b) v = std::int8_t(rng() | 1);
      std::vector<std::uint8_t> pa(s.a_bytes()), pb(s.b_bytes());
      gemm::pack_a(s, a.data(), pa.data());
      gemm::pack_b(s, b.data(), pb.data());
      bool ok = true;
      for (std::uint32_t r = 0; r < s.rows; ++r)
        for (std::uint32_t kk = 0; kk < k; ++kk) ok &= std::int8_t(pa[chain_a_index(s, r, kk)]) == a[std::size_t{r} * k + kk];
      for (std::uint32_t kk = 0; kk < k; ++kk)
        for (std::uint32_t n = 0; n < s.panel_n(); ++n)
          ok &= std::int8_t(pb[chain_b_index(s, kk, n)]) == b[std::size_t{kk} * s.panel_n() + n];
      CHECK(ok);
      // The tools' packers and the fake's model (reference path) give gemm::reference.
      ChainData d = make_chain_data(s.rows, 40, s.panel_n() + 100, k, 3);
      s.pitch = 2 * s.panel_n();
      bool exact = false;
      s.shift = gemm::shift_for(chain_max_abs(d, &exact));
      CHECK(exact);
      const std::vector<std::uint8_t> A = chain_pack_a(s, d);
      for (unsigned panel = 0; panel < 2; ++panel) {
        std::vector<std::uint8_t> B = chain_pack_b(s, d, panel);
        std::vector<std::int16_t> arena(std::size_t{s.rows} * s.pitch, -32768);
        SimSys::Cmd cmd;
        cmd.args[0] = reinterpret_cast<std::uint64_t>(A.data());
        cmd.args[1] = reinterpret_cast<std::uint64_t>(B.data());
        cmd.args[2] = reinterpret_cast<std::uint64_t>(arena.data() + panel * s.panel_n());
        chain_sim_model(s, false)(cmd);
        std::vector<std::uint32_t> rows(s.rows);
        for (std::uint32_t r = 0; r < s.rows; ++r) rows[r] = r;
        std::vector<std::int32_t> sums(std::size_t{s.rows} * s.panel_n());
        chain_sums(d, rows, std::size_t{panel} * s.panel_n(), s.panel_n(), sums.data());
        bool same = true;
        for (std::uint32_t r = 0; r < s.rows; ++r)
          for (std::uint32_t n = 0; n < s.panel_n(); ++n)
            same &= arena[std::size_t{r} * s.pitch + panel * s.panel_n() + n] == gemm::srs16(sums[std::size_t{r} * s.panel_n() + n], s.shift);
        CHECK(same);
        // Nothing outside the panel.
        bool outside = true;
        for (std::uint32_t r = 0; r < s.rows; ++r)
          for (std::uint32_t n = 0; n < s.panel_n(); ++n)
            outside &= arena[std::size_t{r} * s.pitch + (1 - panel) * s.panel_n() + n] == -32768;
        CHECK(outside);
      }
    }
  // Save and load in the provider layout, with built-in-like contents.
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("npu-tools-chain-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  ChainProgram p;
  p.shape.rows = 32, p.shape.shift = 3, p.shape.pitch = 14400;
  p.panels = 12;
  p.pdi = {1, 2, 3}, p.full = {4, 5}, p.lean = {6};
  save_chain_program(p, dir.string(), npu::Shape::QsaIn);
  const ChainProgram q = load_chain_program(dir.string(), npu::Shape::QsaIn, 32);
  CHECK(q.shape.rows == 32 && q.shape.shift == 3 && q.shape.pitch == 14400 && q.panels == 12);
  CHECK(q.pdi == p.pdi && q.full == p.full && q.lean == p.lean);
  p.panels = 11;
  CHECK(fatal_code([&] { save_chain_program(p, dir.string(), npu::Shape::QsaIn); }) == kUsage);
  CHECK(fatal_code([&] { load_chain_program(dir.string(), npu::Shape::GdnIn, 32); }) == kUsage);
  fs::remove_all(dir);
  // Patterns of the layout probes.
  aie::LoopbackOptions o;
  aie::set_layout_pattern(o, aie::LayoutPattern::CBlock);
  CHECK(o.words == 320 && o.pattern[1].step == 32 && o.pattern[1].wrap == 10);
  o.words = 12;
  CHECK(fatal_code([&] {
          try {
            aie::set_layout_pattern(o, aie::LayoutPattern::Split);
          } catch (const aie::Error& e) {
            throw Fatal(kUsage, e.what());
          }
        }) == kUsage);
}

int main() {
  test_programs();
  test_small_things();
  test_chain();
  if (g_failed) {
    std::printf("%d check(s) failed\n", g_failed);
    return 1;
  }
  std::printf("all tool tests passed\n");
  return 0;
}
