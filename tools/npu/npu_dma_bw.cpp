// SPDX-License-Identifier: GPL-3.0-only
// npu-dma-bw: shim DMA throughput. Runs shim loopbacks (host -> shim MM2S ->
// shim switch -> shim S2MM -> host) of growing size on single columns and on
// column groups inside 8-column contexts, and fits time = fixed + bytes / rate
// per group. --mode sink sends the data into mem tiles that discard it, which
// times the host-to-array direction alone. See README.md.
#include <map>

#include "loop.h"
#include "program.h"
#include "sim.h"

using namespace npu_tools;

static const char kHelp[] =
    "npu-dma-bw: shim DMA bandwidth per column and per column group\n"
    "  --mode loop|sink        loop: in and out together through the shim switch (default);\n"
    "                          sink: in only, mem tiles discard the data (run after loop passes)\n"
    "  --sets all|quick        all: every column alone, then 0-1, 0-3, 0-7; quick: 0-7 only (default all)\n"
    "  --set LIST              one custom group instead, e.g. 0,2,4,6\n"
    "  --channels 1|2|both     shim DMA channels per column (default 1)\n"
    "  --bytes LIST            bytes per transfer, ascending (default 64k,1m,4m,16m)\n"
    "  --repeat N              timed commands per size (default 5)\n"
    "  --stream full|lean      stream of the timed commands (default full); the first command of\n"
    "                          every context is a checked full one\n"
    "  --merge-sync            one wait op per column run instead of one per column\n"
    "  --timeout-ms N          per command (default 5000)\n"
    "  --max-opc N             CREATE_HWCTX max_opc (default: the runtime's, 1)\n"
    "  --bo userptr|shmem      how the buffers are registered (default userptr)\n";

static std::string set_name(const std::vector<unsigned>& set) {
  std::string s;
  for (unsigned c : set) s += (s.empty() ? "" : ",") + std::to_string(c);
  return s;
}

static int body(Args& args, Session& session) {
  const std::string mode = args.str("--mode", "loop");
  const std::string sets_opt = args.str("--sets", "all");
  const auto custom = args.opt("--set");
  const std::string channels_opt = args.str("--channels", "1");
  const std::vector<std::uint64_t> sizes = args.list("--bytes", "64k,1m,4m,16m");
  const std::uint64_t repeat = args.num("--repeat", 5);
  const std::string which = args.str("--stream", "full");
  const bool merge_sync = args.flag("--merge-sync");
  const std::uint64_t timeout_ms = args.num("--timeout-ms", 5000);
  const std::uint32_t max_opc = std::uint32_t(args.num("--max-opc", npu::Program().max_opc));
  const BoKind kind = parse_bo_kind(args.str("--bo", "userptr"));
  args.done();
  if (mode != "loop" && mode != "sink") throw Fatal(kUsage, "--mode takes loop or sink");
  if (which != "full" && which != "lean") throw Fatal(kUsage, "--stream takes full or lean");
  if (repeat == 0 || timeout_ms == 0) throw Fatal(kUsage, "--repeat and --timeout-ms must be positive");
  const bool sink = mode == "sink";
  std::vector<unsigned> channel_counts;
  if (channels_opt == "1" || channels_opt == "both") channel_counts.push_back(1);
  if (channels_opt == "2" || channels_opt == "both") channel_counts.push_back(2);
  if (channel_counts.empty()) throw Fatal(kUsage, "--channels takes 1, 2 or both");
  std::vector<std::vector<unsigned>> sets;
  if (custom) {
    sets.emplace_back();
    for (std::uint64_t c : parse_list(*custom, "--set")) sets.back().push_back(unsigned(c));
  } else if (sets_opt == "quick") {
    sets.push_back({0, 1, 2, 3, 4, 5, 6, 7});
  } else if (sets_opt == "all") {
    for (unsigned c = 0; c < aie::kCols; ++c) sets.push_back({c});
    sets.push_back({0, 1});
    sets.push_back({0, 1, 2, 3});
    sets.push_back({0, 1, 2, 3, 4, 5, 6, 7});
  } else {
    throw Fatal(kUsage, "--sets takes all or quick");
  }
  for (std::size_t i = 0; i < sizes.size(); ++i)
    if (sizes[i] == 0 || sizes[i] % 4 || sizes[i] / 4 > 0xFFFFFFFFull || (i && sizes[i] <= sizes[i - 1]))
      throw Fatal(kUsage, "--bytes: ascending multiples of 4");

  // ---- offline: every program of the sweep ----
  struct Case {
    std::vector<unsigned> set;
    unsigned channels;
    std::vector<aie::Program> programs;       // by size
    std::vector<std::vector<Region>> regions; // by size
    std::uint64_t in_bytes = 0, out_bytes = 0;
  };
  std::vector<Case> cases;
  logf(">> build and check %zu program(s): %zu column group(s) x %zu channel count(s) x %zu size(s)",
       sets.size() * channel_counts.size() * sizes.size(), sets.size(), channel_counts.size(), sizes.size());
  for (const auto& set : sets) {
    for (unsigned channels : channel_counts) {
      Case c{set, channels, {}, {}};
      for (std::uint64_t bytes : sizes) {
        LoopSpec spec;
        spec.active = set;
        spec.channels = channels;
        spec.words = std::uint32_t(bytes / 4);
        spec.merge_sync = merge_sync;
        spec.sink_only = sink;
        aie::Program prog = build_loop(spec);
        const std::string name = "columns " + set_name(set) + " x" + std::to_string(channels) + ", " +
                                 std::to_string(bytes) + " bytes";
        if (c.programs.empty()) check_pdi(prog.pdi, "pdi of columns " + set_name(set));
        else if (prog.pdi != c.programs[0].pdi)
          throw Fatal(kSetup, "the PDI changes with the transfer size; one context per size is not implemented");
        std::uint64_t in_bytes = 0, out_bytes = 0, lean_in = 0, lean_out = 0;
        const StreamReport full = check_stream(prog.txn_full, name + ", full");
        const StreamReport lean = check_stream(prog.txn_lean, name + ", lean");
        c.regions.push_back(loop_regions(full, name, &in_bytes, &out_bytes, sink));
        if (loop_regions(lean, name, &lean_in, &lean_out, sink) != c.regions.back())
          throw Fatal(kUsage, "the full and the lean stream move different transfers");
        c.in_bytes = std::max(c.in_bytes, in_bytes);
        c.out_bytes = std::max(c.out_bytes, out_bytes);
        c.programs.push_back(std::move(prog));
      }
      cases.push_back(std::move(c));
    }
  }
  if (session.dry_run()) {
    logf("--dry-run: stopping before the device");
    return kPass;
  }

  if (session.fake()) {
    if (!sink) session.sim()->model = loopback_model();
    session.sim()->corrupt_arg = 1;
  }
  session.open();
  std::uint64_t bad = 0;
  std::vector<std::string> summary;
  for (const Case& c : cases) {
    if (bad) break;
    const std::string group = "columns " + set_name(c.set) + " x" + std::to_string(c.channels) + " channel(s)";
    logf(">> %s: one 8-column context", group.c_str());
    // One context per group; the previous one is destroyed before this is created.
    LoopRunner runner(session, c.programs[0].pdi, aie::kCols, max_opc, c.in_bytes, c.out_bytes, kind);
    std::vector<double> fit_x, fit_y;
    for (std::size_t si = 0; si < sizes.size() && !bad; ++si) {
      const std::uint64_t total = sizes[si] * c.set.size() * c.channels;
      const std::string what = group + ", " + std::to_string(sizes[si]) + " bytes per transfer";
      const std::size_t full_index = runner.add_stream(c.programs[si].txn_full, "full");
      std::size_t index = full_index;
      if (which == "lean") {
        runner.fill(si + 1);
        runner.run(full_index, timeout_ms, what + ", full stream before lean", true);
        if (!sink) bad += runner.verify(c.regions[si]);
        if (bad) break;
        index = runner.add_stream(c.programs[si].txn_lean, "lean");
      }
      std::vector<double> us;
      for (std::uint64_t i = 0; i < repeat && !bad; ++i) {
        const bool edge = i == 0 || i + 1 == repeat;
        if (edge) runner.fill(100 * (si + 1) + i);
        const Timing t = runner.run(index, timeout_ms, what + ", run " + std::to_string(i + 1),
                                    i == 0 || !session.quiet());
        us.push_back(double(t.total_ns()) / 1e3);
        if (edge && !sink) bad += runner.verify(c.regions[si]);
      }
      if (bad) break;
      const Stat s = stat_of(us);
      logf("%s: %llu bytes %s per command: min %.1f us, median %.1f us, p90 %.1f us -> %.3f GB/s at the "
           "fastest (fixed cost included)",
           what.c_str(), static_cast<unsigned long long>(total), sink ? "in" : "each way", s.min, s.median,
           s.p90, double(total) / (s.min * 1e-6) / 1e9);
      fit_x.push_back(double(total));
      fit_y.push_back(s.min);
    }
    if (bad || fit_x.empty()) break;
    char line[256];
    if (fit_x.size() >= 2) {
      const Fit f = fit_line(fit_x, fit_y);  // us = intercept + slope * bytes
      const double rate = f.slope > 0 ? 1.0 / f.slope * 1e6 / 1e9 : 0.0;
      std::snprintf(line, sizeof(line),
                    "%-28s fixed %8.1f us, %7.3f GB/s %s in total, %7.3f GB/s per column", group.c_str(),
                    f.intercept, rate, sink ? "in" : "each way", rate / double(c.set.size()));
    } else {
      const double rate = fit_x[0] / (fit_y[0] * 1e-6) / 1e9;
      std::snprintf(line, sizeof(line), "%-28s %7.3f GB/s %s in total at %.0f bytes (one size: no fit)",
                    group.c_str(), rate, sink ? "in" : "each way", fit_x[0]);
    }
    summary.push_back(line);
  }
  if (bad) {
    logf("%llu wrong word(s): the measurement stops at the first wrong command",
         static_cast<unsigned long long>(bad));
    return kMismatch;
  }
  logf("summary (%s; rate from the slope of the fastest time over the sizes):",
       sink ? "host to array only" : "loopback: the same bytes go in and come out at once");
  for (const std::string& line : summary) logf("  %s", line.c_str());
  return kPass;
}

int main(int argc, char** argv) { return run_tool("npu-dma-bw", argc, argv, kHelp, body); }
