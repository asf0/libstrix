// SPDX-License-Identifier: GPL-3.0-only
// npu-loopback: builds (csrc/npu/aie make_loopback) or loads a loopback
// program, loads it into a hardware context, runs it on a pattern buffer and
// compares the output. See README.md for the bring-up order.
#include <cstring>
#include <filesystem>

#include "common.h"
#include "gemm/bringup.h"
#include "gemm/model/array_model.h"
#include "loop.h"
#include "program.h"
#include "sim.h"

using namespace npu_tools;
namespace gemm = strix::npu::gemm;

static const char kHelp[] =
    "npu-loopback: copy a pattern through the NPU array and compare\n"
    "  --depth shim|mem|coredma|core   how far into the array the data goes (default shim)\n"
    "  --core-elf FILE                 the stream-copy kernel for --depth core\n"
    "  --cols N                        columns of the context (default 8; fewer needs --allow-fewer-cols)\n"
    "  --active LIST                   shim depth: only these columns move data, e.g. 0,3\n"
    "  --channels 1|2                  shim depth: DMA channels per column (default 1)\n"
    "  --words N                       32-bit words per transfer (default 1024)\n"
    "  --repeat N                      commands to run and check (default 1)\n"
    "  --stream full|lean              which transaction stream (default full). lean runs one\n"
    "                                  checked full command first unless --no-full-first\n"
    "  --merge-sync                    one wait op for all columns instead of one per column\n"
    "  --timeout-ms N                  per command (default 2000)\n"
    "  --max-opc N                     CREATE_HWCTX max_opc (default: the runtime's, 1)\n"
    "  --bo userptr|shmem              how the two buffers are registered (default userptr)\n"
    "  --load DIR                      run DIR/loopback.pdi, loopback_full.txn, loopback_lean.txn\n"
    "                                  (aiedump loopback) instead of building\n"
    "  --save DIR                      write the program that is run to DIR\n"
    "  --seed N                        pattern seed (default 1)\n"
    "  --pattern split|cblock          the receiving BD of the deepest stage permutes the words like the\n"
    "                                  chain GEMM's buffers (split: the two-channel 16-byte split, words a\n"
    "                                  multiple of 8; cblock: the staging-to-rows reorder, 320 words); the\n"
    "                                  output is compared with the permutation (aiedump loopback --pattern)\n"
    "--stream-rate: the stream-rate probe of csrc/npu/gemm/bringup.h instead of a loopback: a mem tile\n"
    "  MM2S stream broadcast to two compute tiles with the GEMM's split BDs, timed over growing sizes\n"
    "  --passes LIST                   whole passes over the buffer per command (default 1,4,8,16,32)\n"
    "  --kc N                          5120-byte chunks in the buffer, even, 2..50 (default 40)\n"
    "  --images N                      each pass after the guarded one replays the next of N equal parts of\n"
    "                                  the buffer, so the returned chunks name the last pass (default: the\n"
    "                                  most parts up to 10 of an even number of chunks; 1 = whole passes)\n"
    "  --active LIST                   columns that run it (default all 8)\n"
    "  --clock-mhz N                   array clock for words per cycle (default 1800)\n"
    "  --min-rate R                    pass criterion, words per cycle per channel (default 0.8; exit 6 below)\n"
    "  --repeat, --warmup, --stream, --timeout-ms, --max-opc, --bo, --seed  as above\n";

static int body_rate(Args& args, Session& session);

static int body(Args& args, Session& session) {
  if (args.flag("--stream-rate")) return body_rate(args, session);
  LoopSpec spec;
  spec.depth = parse_depth(args.str("--depth", "shim"));
  spec.cols = unsigned(args.num("--cols", aie::kCols));
  spec.channels = unsigned(args.num("--channels", 1));
  spec.words = std::uint32_t(args.num("--words", 1024));
  spec.merge_sync = args.flag("--merge-sync");
  if (const auto a = args.opt("--active"))
    for (std::uint64_t c : parse_list(*a, "--active")) spec.active.push_back(unsigned(c));
  if (const auto elf = args.opt("--core-elf")) spec.core_elf = read_file(*elf);
  const bool fewer = args.flag("--allow-fewer-cols");
  const std::uint64_t repeat = args.num("--repeat", 1);
  const std::string which = args.str("--stream", "full");
  const bool no_full_first = args.flag("--no-full-first");
  const std::uint64_t timeout_ms = args.num("--timeout-ms", 2000);
  const std::uint32_t max_opc = std::uint32_t(args.num("--max-opc", npu::Program().max_opc));
  const BoKind kind = parse_bo_kind(args.str("--bo", "userptr"));
  const auto load = args.opt("--load");
  const auto save = args.opt("--save");
  const std::uint64_t seed = args.num("--seed", 1);
  const std::string pattern = args.str("--pattern", "none");
  args.done();
  if (pattern == "split") spec.pattern = aie::LayoutPattern::Split;
  else if (pattern == "cblock") spec.pattern = aie::LayoutPattern::CBlock;
  else if (pattern != "none") throw Fatal(kUsage, "--pattern takes split or cblock");
  if (spec.pattern != aie::LayoutPattern::None && (load || spec.depth == aie::LoopbackDepth::Core))
    throw Fatal(kUsage, "--pattern builds the loopback at depth shim, mem or coredma");
  if (which != "full" && which != "lean") throw Fatal(kUsage, "--stream takes full or lean");
  if (repeat == 0 || timeout_ms == 0) throw Fatal(kUsage, "--repeat and --timeout-ms must be positive");
  if (spec.cols != aie::kCols && !fewer)
    throw Fatal(kUsage, "contexts of fewer than 8 columns come after the 8-column ones have "
                        "passed: add --allow-fewer-cols");

  // ---- offline: the program and what it will do ----
  aie::Program prog;
  if (load) {
    logf(">> load the loopback program from %s", load->c_str());
    prog.pdi = read_file(*load + "/loopback.pdi");
    prog.txn_full = read_file(*load + "/loopback_full.txn");
    prog.txn_lean = read_file(*load + "/loopback_lean.txn");
    prog.cols = std::uint8_t(spec.cols);
  } else {
    logf(">> build the loopback: depth %s, %u columns, %u words per transfer%s%s", depth_name(spec.depth),
         spec.cols, spec.pattern == aie::LayoutPattern::CBlock ? 320u : spec.words, spec.merge_sync ? ", merged wait" : "",
         pattern == "none" ? "" : (", layout pattern " + pattern).c_str());
    prog = build_loop(spec);
  }
  // With a pattern the output is the input permuted per column.
  auto expected_of = [&](std::span<const std::uint8_t> in) {
    aie::LoopbackOptions o;
    try {
      o = loopback_options(spec);
    } catch (const aie::Error& e) {
      throw Fatal(kUsage, e.what());
    }
    std::vector<std::uint32_t> words(std::size_t{o.cols} * o.words);
    std::memcpy(words.data(), in.data(), words.size() * 4);
    const std::vector<std::uint32_t> out = aie::loopback_expected(o, words);
    std::vector<std::uint8_t> bytes(out.size() * 4);
    std::memcpy(bytes.data(), out.data(), bytes.size());
    return bytes;
  };
  const bool permuted = spec.pattern != aie::LayoutPattern::None;
  logf(">> offline checks of the PDI and both streams");
  const unsigned pdi_cols = check_pdi(prog.pdi, "pdi") + 1;
  const StreamReport full = check_stream(prog.txn_full, "full stream");
  const StreamReport lean = check_stream(prog.txn_lean, "lean stream");
  if (pdi_cols > prog.cols || full.max_col >= prog.cols || lean.max_col >= prog.cols)
    throw Fatal(kUsage, "the program addresses columns outside its " + std::to_string(prog.cols) +
                            "-column context");
  std::uint64_t in_bytes = 0, out_bytes = 0, in2 = 0, out2 = 0;
  const std::vector<Region> regions = loop_regions(full, "full stream", &in_bytes, &out_bytes);
  const std::vector<Region> lean_regions = loop_regions(lean, "lean stream", &in2, &out2);
  if (lean_regions.size() != regions.size() || in2 != in_bytes || out2 != out_bytes)
    throw Fatal(kUsage, "the full and the lean stream move different transfers");
  for (std::size_t i = 0; i < regions.size(); ++i)
    if (regions[i] != lean_regions[i])
      throw Fatal(kUsage, "the full and the lean stream move different transfers");
  if (!load && (prog.args.size() != 2 || prog.args[0].bytes != in_bytes || prog.args[1].bytes != out_bytes))
    throw Fatal(kUsage, "the design's argument sizes disagree with the transfers in its stream");
  std::uint64_t moved = 0;
  for (const Region& r : regions) moved += r.bytes;
  logf("   %zu transfers, %llu bytes each way per command; buffers in %llu, out %llu bytes",
       regions.size(), static_cast<unsigned long long>(moved),
       static_cast<unsigned long long>(in_bytes), static_cast<unsigned long long>(out_bytes));
  if (save) {
    std::filesystem::create_directories(*save);
    write_file(*save + "/loopback.pdi", prog.pdi.data(), prog.pdi.size());
    write_file(*save + "/loopback_full.txn", prog.txn_full.data(), prog.txn_full.size());
    write_file(*save + "/loopback_lean.txn", prog.txn_lean.data(), prog.txn_lean.size());
    logf("   program written to %s", save->c_str());
  }
  if (session.dry_run()) {
    logf("--dry-run: stopping before the device");
    return kPass;
  }

  // ---- device ----
  if (session.fake()) {
    session.sim()->model = loopback_model();
    if (permuted) {
      const std::uint64_t n = in_bytes;
      session.sim()->model = [&expected_of, n](const SimSys::Cmd& c) {
        const std::vector<std::uint8_t> out =
            expected_of(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(c.args[0]), n));
        std::memcpy(reinterpret_cast<void*>(c.args[1]), out.data(), out.size());
      };
    }
    session.sim()->corrupt_arg = 1;
  }
  session.open();
  LoopRunner runner(session, prog.pdi, prog.cols, max_opc, in_bytes, out_bytes, kind);
  const std::size_t full_index = runner.add_stream(prog.txn_full, "full");
  std::uint64_t bad = 0;
  std::size_t run_index = full_index;
  if (which == "lean") {
    if (!no_full_first) {
      runner.fill(seed);
      runner.run(full_index, timeout_ms, "the full-stream command that goes before any lean one", true);
      Step s("compare the output of the full-stream command");
      bad = permuted ? runner.verify_against(expected_of(runner.input())) : runner.verify(regions);
      if (bad) throw Fatal(kMismatch, "the full stream already returns wrong data; lean not run");
    }
    run_index = runner.add_stream(prog.txn_lean, "lean");
  }
  std::vector<double> submit_us, wait_us, total_us;
  for (std::uint64_t i = 0; i < repeat; ++i) {
    const bool announce = i == 0 || !session.quiet();
    runner.fill(seed + 1 + i);
    const std::string what = which + "-stream loopback command " + std::to_string(i + 1) + " of " +
                             std::to_string(repeat);
    const Timing t = runner.run(run_index, timeout_ms, what, announce);
    submit_us.push_back(double(t.submit_ns) / 1e3);
    wait_us.push_back(double(t.wait_ns) / 1e3);
    total_us.push_back(double(t.total_ns()) / 1e3);
    const std::uint64_t wrong = permuted ? runner.verify_against(expected_of(runner.input())) : runner.verify(regions);
    if (announce || wrong)
      logf("   command %llu: submit %.1f us, wait %.1f us, %s", static_cast<unsigned long long>(i + 1),
           submit_us.back(), wait_us.back(), wrong ? "DATA WRONG" : "data equal");
    bad += wrong;
    if (wrong) break;  // the first wrong command is the one to look at
  }
  const Stat s = stat_of(submit_us), w = stat_of(wait_us), t = stat_of(total_us);
  logf("time per command over %zu run(s), us: submit min %.1f median %.1f p90 %.1f | wait min %.1f "
       "median %.1f p90 %.1f | total min %.1f median %.1f p90 %.1f",
       t.n, s.min, s.median, s.p90, w.min, w.median, w.p90, t.min, t.median, t.p90);
  logf("%llu bytes each way per command: %.3f GB/s each way at the fastest command (includes the "
       "fixed cost of a command; npu-dma-bw separates it)",
       static_cast<unsigned long long>(moved), double(moved) / (t.min * 1e-6) / 1e9);
  if (bad) {
    logf("%llu wrong word(s)", static_cast<unsigned long long>(bad));
    return kMismatch;
  }
  return kPass;
}

// ---- --stream-rate ---------------------------------------------------------------

static int body_rate(Args& args, Session& session) {
  std::vector<std::uint64_t> passes = args.list("--passes", "1,4,8,16,32");
  const std::uint32_t kc = std::uint32_t(args.num("--kc", 40));
  // Default: the most parts up to 10 that split the buffer into an even number of chunks each.
  std::uint32_t auto_images = 1;
  for (std::uint32_t d = 1; d <= 10; ++d)
    if (kc % d == 0 && (kc / d) % 2 == 0) auto_images = d;
  const std::uint32_t images = std::uint32_t(args.num("--images", auto_images));
  std::vector<unsigned> active;
  if (const auto a = args.opt("--active"))
    for (std::uint64_t c : parse_list(*a, "--active")) active.push_back(unsigned(c));
  const double clock_mhz = double(args.num("--clock-mhz", 1800));
  const double min_rate = std::stod(args.str("--min-rate", "0.8"));
  const std::uint64_t repeat = args.num("--repeat", 3), warmup = args.num("--warmup", 1);
  const std::string which = args.str("--stream", "full");
  const std::uint64_t timeout_ms = args.num("--timeout-ms", 2000);
  const std::uint32_t max_opc = std::uint32_t(args.num("--max-opc", npu::Program().max_opc));
  const BoKind kind = parse_bo_kind(args.str("--bo", "userptr"));
  const std::uint64_t seed = args.num("--seed", 1);
  args.done();
  if (which != "full" && which != "lean") throw Fatal(kUsage, "--stream takes full or lean");
  if (repeat == 0 || timeout_ms == 0 || clock_mhz <= 0) throw Fatal(kUsage, "--repeat, --timeout-ms, --clock-mhz must be positive");
  std::sort(passes.begin(), passes.end());
  passes.erase(std::unique(passes.begin(), passes.end()), passes.end());
  if (passes.size() < 2) throw Fatal(kUsage, "--passes needs two values or more for the fit");

  // ---- offline: one design per size; they share the PDI ----
  logf(">> build the stream-rate probe: kc %u chunks, %u pass image(s) of %u chunks", kc, images, images ? kc / images : 0);
  std::vector<gemm::ProbeOptions> opts;
  std::vector<aie::Program> progs;
  try {
    for (std::uint64_t np : passes) {
      gemm::ProbeOptions o;
      if (!active.empty()) o.cols = active;
      o.kc = kc, o.passes = std::uint32_t(np), o.images = images;
      progs.push_back(gemm::make_design(gemm::make_stream_probe(o), gemm::Elfs{}).build());
      opts.push_back(o);
    }
  } catch (const aie::Error& e) {
    throw Fatal(kUsage, std::string("cannot build the probe: ") + e.what());
  }
  for (const aie::Program& p : progs)
    if (p.pdi != progs[0].pdi) throw Fatal(kUsage, "probe sizes differ in their PDI");
  logf(">> offline checks of the PDI and the streams");
  check_pdi(progs[0].pdi, "pdi");
  for (std::size_t i = 0; i < progs.size(); ++i) {
    const StreamReport r = check_stream(which == "lean" ? progs[i].txn_lean : progs[i].txn_full,
                                        which + " stream, passes " + std::to_string(passes[i]));
    if (r.max_arg > 1) throw Fatal(kUsage, "the probe stream patches a third argument");
  }
  const std::uint64_t in_bytes = progs[0].args[0].bytes, out_bytes = progs[0].args[1].bytes;
  logf("   %zu columns; per command each mem tile channel sends %llu .. %llu words; in %llu, out %llu bytes",
       opts[0].cols.size(), static_cast<unsigned long long>(gemm::probe_words_per_channel(opts.front())),
       static_cast<unsigned long long>(gemm::probe_words_per_channel(opts.back())),
       static_cast<unsigned long long>(in_bytes), static_cast<unsigned long long>(out_bytes));
  {
    // The model's times of the smallest and largest size (1 word per cycle per stream).
    std::vector<double> mus;
    for (std::size_t i : {std::size_t{0}, opts.size() - 1}) {
      gemm::model::Params mp;
      gemm::model::ArrayModel m(gemm::make_stream_probe(opts[i]), mp);
      std::vector<std::uint8_t> in(in_bytes), out(out_bytes);
      std::span<std::uint8_t> margs[2] = {in, out};
      mus.push_back(m.run(margs).seconds(mp) * 1e6);
    }
    logf("   array model at 1 word per cycle: %.1f us (passes %llu) .. %.1f us (passes %llu) per command, no submit cost",
         mus[0], static_cast<unsigned long long>(passes.front()), mus[1], static_cast<unsigned long long>(passes.back()));
  }
  if (session.dry_run()) {
    logf("--dry-run: stopping before the device");
    return kPass;
  }

  // ---- device ----
  if (session.fake()) {
    // The fake plays the device: it tells the sizes apart by their stream and keeps the BD iteration count
    // across the commands of a lean stream.
    session.sim()->corrupt_arg = 1;
    std::vector<std::vector<std::uint8_t>> streams;
    for (const aie::Program& p : progs) streams.push_back(which == "lean" ? p.txn_lean : p.txn_full);
    auto before = std::make_shared<std::uint64_t>(0);
    session.sim()->model = [opts, streams, in_bytes, before, lean = which == "lean"](const SimSys::Cmd& c) {
      for (std::size_t i = 0; i < streams.size(); ++i) {
        if (c.stream_bytes != streams[i].size() || std::memcmp(c.stream, streams[i].data(), streams[i].size())) continue;
        const std::vector<std::uint8_t> out = gemm::probe_expected(
            opts[i], std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(c.args[0]), in_bytes),
            lean ? *before : 0);
        std::memcpy(reinterpret_cast<void*>(c.args[1]), out.data(), out.size());
        *before += opts[i].passes;
        return;
      }
      throw std::runtime_error("the fake does not know this stream");
    };
  }
  session.open();
  LoopRunner runner(session, progs[0].pdi, aie::kCols, max_opc, in_bytes, out_bytes, kind);
  std::vector<std::size_t> index;
  for (std::size_t i = 0; i < progs.size(); ++i)
    index.push_back(runner.add_stream(which == "lean" ? progs[i].txn_lean : progs[i].txn_full,
                                      "passes " + std::to_string(passes[i])));
  std::vector<double> x, y;
  std::uint64_t bad = 0;
  // Passes the replay BDs have iterated over since their last rewrite (a full stream rewrites them; the lean
  // stream runs right after the PDI, which wrote them).
  std::uint64_t passes_before = 0;
  for (std::size_t i = 0; i < progs.size() && !bad; ++i) {
    std::vector<double> us;
    for (std::uint64_t r = 0; r < warmup + repeat && !bad; ++r) {
      const bool first = r == 0, last = r + 1 == warmup + repeat;
      runner.fill(seed + r);
      const Timing t = runner.run(index[i], timeout_ms,
                                  "probe, passes " + std::to_string(passes[i]) + ", run " + std::to_string(r + 1),
                                  first || !session.quiet());
      if (first || last) {
        Step s("compare the probe output (the last two chunks per tile)");
        bad += runner.verify_against(gemm::probe_expected(opts[i], runner.input(), which == "lean" ? passes_before : 0));
        if (bad && images > 1)
          for (std::uint64_t d = 1; d < images; ++d)
            if (runner.verify_against(gemm::probe_expected(opts[i], runner.input(), (which == "lean" ? passes_before : 0) + d), true) == 0)
              logf("   the output is that of %llu more pass(es) (mod %u)", static_cast<unsigned long long>(d), images);
      }
      passes_before += opts[i].passes;
      if (r >= warmup) us.push_back(double(t.total_ns()) / 1e3);
    }
    if (us.empty()) break;
    const Stat st = stat_of(us);
    const double words = double(gemm::probe_words_per_channel(opts[i]));
    logf("passes %llu: %.0f words per channel, us per command min %.1f median %.1f p90 %.1f",
         static_cast<unsigned long long>(passes[i]), words, st.min, st.median, st.p90);
    x.push_back(words);
    y.push_back(st.median);
  }
  if (bad) {
    logf("%llu wrong word(s)", static_cast<unsigned long long>(bad));
    return kMismatch;
  }
  const Fit f = fit_line(x, y);
  const double rate = f.slope > 0 ? 1.0 / (f.slope * clock_mhz) : 0.0;  // words per cycle
  logf("fit: %.1f us fixed per command + %.4f us per word per channel = %.3f words per cycle at %.0f MHz (%.2f GB/s per "
       "channel, broadcast to 2 tiles)",
       f.intercept, f.slope, rate, clock_mhz, rate * 4 * clock_mhz * 1e6 / 1e9);
  if (session.fake()) {
    logf("   --fake: times are the fake's, the rate is not judged");
    return kPass;
  }
  if (rate < min_rate) {
    logf("RATE BELOW THE CRITERION: %.3f < %.2f words per cycle per channel", rate, min_rate);
    return kSlow;
  }
  logf("   rate criterion met: %.3f >= %.2f words per cycle per channel", rate, min_rate);
  return kPass;
}

int main(int argc, char** argv) { return run_tool("npu-loopback", argc, argv, kHelp, body); }
