// SPDX-License-Identifier: GPL-3.0-only
// npu-gemm: builds (or loads) a chain GEMM program and runs its panel
// commands or command chains through the csrc/npu device layer, the way the
// runtime does (A and C as userptr BOs, each B panel a SHMEM BO, one START_CU
// per panel, CMD_CHAIN over them), compares C with a CPU reference and times
// it. See README.md.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <set>

#include "chain.h"
#include "common.h"
#include "provider.h"
#include "sim.h"

using namespace npu_tools;

static const char kHelp[] =
    "npu-gemm: build (or load) a chain GEMM program (csrc/npu/gemm: int8 x int8 -> int16 C with a shift,\n"
    "panels of 1200 columns), run its commands or chains on the NPU and check C against a CPU reference\n"
    "  --rows N                program rows, a multiple of 16 (required)\n"
    "  --shape gdn_in|qsa_in   14 or 12 panels, pitch 16800 or 14400 (default gdn_in)\n"
    "  --cols N                array columns 4..8 (default 8); below 8 the bring-up slice: 80 * (2N-1)\n"
    "                          columns per panel, --panels panels (default 1)\n"
    "  --panels N              panels of the layer (default: the shape's; 1 for a slice)\n"
    "  --k K                   GEMM inputs, a multiple of 128 in 1536..3200 (default 2560)\n"
    "  --shift auto|S          the int16 shift: auto = smallest with |sum| + 2^(S-1) < 2^(15+S) over the\n"
    "                          data (exact sums when cheap, else a Cauchy-Schwarz bound); default auto\n"
    "  --program-dir DIR       load <DIR>/<shape>/<rows> (csrc/npu/provider.h layout) instead of building\n"
    "  --elf-dir DIR           core ELFs (default $STRIX_NPU_CHAIN_ELF_DIR, else embedded at build time)\n"
    "  --save DIR              write the built program in the provider layout (pdi, txn, txn_lean, program.txt)\n"
    "  --stream full|lean      the stream of the timed commands (default full); lean starts right after\n"
    "                          the PDI unless --full-first\n"
    "  --full-first            with --stream lean: one checked full-stream chain first\n"
    "  --live-rows N           rows that carry data, the rest are packed as zeros (default all)\n"
    "  --panel P               first panel (default 0)\n"
    "  --chain LIST            chain lengths to run, e.g. 1 or 1,2,4,14 (default 1)\n"
    "  --breakdown             chain lengths 1,2,4 and all panels, with a fixed-cost fit\n"
    "  --repeat N              timed runs per chain length (default 1)\n"
    "  --warmup N              untimed runs before them (default 0)\n"
    "  --queue N               chains submitted before the first wait, 1..4 (default 1)\n"
    "  --timeout-ms N          per chain (default 3000)\n"
    "  --max-opc N             CREATE_HWCTX max_opc (default: the program's)\n"
    "  --seed N                random activations and weights (default 1)\n"
    "  --n-live N              output columns with weights, the rest are zero (default all)\n"
    "  --no-check              do not compare with the CPU reference\n"
    "  --check-rows N|all      rows compared per checked run (default 256)\n"
    "  --dump-a/-b/-c FILE     write packed A, the packed B panels, the C arena of the last run\n"
    "  --bo userptr|shmem      how A and C are registered (default userptr)\n"
    "  --no-model              skip the array model's predicted time per command\n"
    "  --dump-tiles C.R,...    slice (--cols 4) only: after the first checked run, read back the 64 KiB data\n"
    "                          memory of up to 8 compute tiles (gemm::add_dump) into <--dump-mem>_C_R.bin\n"
    "  --dump-mem PREFIX       file prefix for --dump-tiles (required with it)\n"
    "  --dump-repeat N         read back N times in a row (files _1.._N-1 after the first; default 1)\n"
    "  --a-pattern random|blockid  diagnostic: blockid makes each 8x8 A block a constant naming its position\n"
    "  --k-chunks LIST         diagnostic: weights are zero outside these K chunks (64 values of k each)\n"
    "  --sim ref|array         with --fake: compute C with the CPU reference (default) or run the array\n"
    "                          model on the packed buffers (slow: small shapes)\n";

namespace {

std::vector<std::uint32_t> pick_rows(std::uint32_t rows, const std::string& how, std::uint64_t seed) {
  std::set<std::uint32_t> pick;
  const std::uint64_t n = how == "all" ? rows : parse_num(how, "--check-rows");
  if (n >= rows) {
    for (std::uint32_t t = 0; t < rows; ++t) pick.insert(t);
  } else {
    pick.insert(0);
    pick.insert(rows - 1);
    Rng rng(seed ^ 0xC0FFEE);
    while (pick.size() < std::max<std::uint64_t>(n, 2)) pick.insert(std::uint32_t(rng.next() % rows));
  }
  return {pick.begin(), pick.end()};
}

}  // namespace

namespace {
// Never produced when the shift is at least the automatic one (the sums stay
// inside (-2^(15+s) + 2^(s-1), 2^(15+s) - 2^(s-1)), so C16 > -32768).
constexpr std::int16_t kSentinel16 = -32768;
}  // namespace

static int body(Args& args, Session& session) {
  const std::string shape_text = args.str("--shape", "gdn_in");
  const std::uint32_t rows = std::uint32_t(args.num("--rows", 0));
  const std::uint32_t live_rows = std::uint32_t(args.num("--live-rows", rows));
  const std::uint32_t cols = std::uint32_t(args.num("--cols", gemm::kArrayCols));
  const auto panels_opt = args.opt("--panels");
  const std::uint32_t k = std::uint32_t(args.num("--k", npu::kProgramK));
  const std::string shift_text = args.str("--shift", "auto");
  const auto dir = args.opt("--program-dir");
  const auto elf_dir = args.opt("--elf-dir");
  const auto save = args.opt("--save");
  const std::string stream = args.str("--stream", "full");
  const bool full_first = args.flag("--full-first");
  const std::uint32_t panel0 = std::uint32_t(args.num("--panel", 0));
  std::vector<std::uint64_t> lengths = args.list("--chain", "1");
  const bool breakdown = args.flag("--breakdown");
  const std::string submit = args.str("--submit", "chain");
  const std::uint64_t repeat = args.num("--repeat", 1), warmup = args.num("--warmup", 0);
  const std::uint64_t queue = args.num("--queue", 1);
  const std::uint64_t timeout_ms = args.num("--timeout-ms", 3000);
  const auto max_opc_opt = args.opt("--max-opc");
  const std::uint64_t seed = args.num("--seed", 1);
  const auto n_live_opt = args.opt("--n-live");
  const bool no_check = args.flag("--no-check");
  const std::string check_rows = args.str("--check-rows", "256");
  const auto dump_a = args.opt("--dump-a"), dump_b = args.opt("--dump-b"), dump_c = args.opt("--dump-c");
  const BoKind kind = parse_bo_kind(args.str("--bo", "userptr"));
  const bool no_model = args.flag("--no-model");
  const std::string sim = args.str("--sim", "ref");
  const auto dump_tiles_text = args.opt("--dump-tiles"), dump_mem = args.opt("--dump-mem");
  const auto k_chunks_text = args.opt("--k-chunks");
  const std::string a_pattern = args.str("--a-pattern", "random");
  const std::uint64_t dump_repeat = args.num("--dump-repeat", 1);
  args.done();
  if (dump_repeat < 1 || dump_repeat > 8) throw Fatal(kUsage, "--dump-repeat is 1..8");

  std::vector<aie::Tile> dump_tiles;
  if (dump_tiles_text) {
    if (!dump_mem) throw Fatal(kUsage, "--dump-tiles needs --dump-mem PREFIX");
    std::string text = *dump_tiles_text;
    for (std::size_t at = 0; at <= text.size();) {
      std::size_t end = text.find(',', at);
      if (end == std::string::npos) end = text.size();
      const std::string item = text.substr(at, end - at);
      const std::size_t dot = item.find('.');
      if (dot == std::string::npos) throw Fatal(kUsage, "--dump-tiles takes C.R items, e.g. 0.4,1.5");
      dump_tiles.push_back({std::uint8_t(parse_num(item.substr(0, dot), "--dump-tiles")),
                            std::uint8_t(parse_num(item.substr(dot + 1), "--dump-tiles"))});
      at = end + 1;
    }
  } else if (dump_mem) {
    throw Fatal(kUsage, "--dump-mem goes with --dump-tiles");
  }

  npu::Shape shape;
  if (shape_text == "gdn_in") shape = npu::Shape::GdnIn;
  else if (shape_text == "qsa_in") shape = npu::Shape::QsaIn;
  else throw Fatal(kUsage, "--shape takes gdn_in or qsa_in");
  if (rows == 0 || rows % 16) throw Fatal(kUsage, "--rows must be a positive multiple of 16");
  if (live_rows == 0 || live_rows > rows) throw Fatal(kUsage, "--live-rows must be 1..rows");
  if (stream != "full" && stream != "lean") throw Fatal(kUsage, "--stream takes full or lean");
  if (full_first && stream != "lean") throw Fatal(kUsage, "--full-first goes with --stream lean");
  if (submit != "chain" && submit != "bare") throw Fatal(kUsage, "--submit takes chain or bare");
  if (sim != "ref" && sim != "array") throw Fatal(kUsage, "--sim takes ref or array");
  if (queue < 1 || queue > 4 || repeat == 0 || timeout_ms == 0)
    throw Fatal(kUsage, "--queue is 1..4; --repeat and --timeout-ms are positive");
  if (dir && (cols != gemm::kArrayCols || k != npu::kProgramK || panels_opt))
    throw Fatal(kUsage, "--program-dir programs have 8 columns, K 2560 and the shape's panels");

  // ---- offline: shape and data ----
  gemm::Shape s;
  s.rows = rows, s.k = k, s.cols = cols;
  if (cols < 4 || cols > gemm::kArrayCols) throw Fatal(kUsage, "--cols must be 4..8");
  const unsigned panels = panels_opt ? unsigned(parse_num(*panels_opt, "--panels"))
                                     : cols == gemm::kArrayCols ? npu::shape_panels(shape) : 1;
  if (panels == 0 || panels > 64) throw Fatal(kUsage, "--panels must be 1..64");
  s.pitch = panels * s.panel_n();
  if (panel0 >= panels) throw Fatal(kUsage, "--panel outside the layer");
  if (breakdown) lengths = {1, 2, 4, panels - panel0};
  std::sort(lengths.begin(), lengths.end());
  lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());
  while (breakdown && lengths.size() > 1 && lengths[lengths.size() - 2] >= lengths.back()) lengths.erase(lengths.end() - 2);
  for (std::uint64_t n : lengths)
    if (n == 0 || n > panels - panel0 || n > npu::kMaxChainCommands)
      throw Fatal(kUsage, "chain length " + std::to_string(n) + " does not fit panels " + std::to_string(panel0) +
                              ".." + std::to_string(panels - 1));
  if (submit == "bare" && (lengths.size() != 1 || lengths[0] != 1 || queue != 1))
    throw Fatal(kUsage, "--submit bare runs one panel: --chain 1 --queue 1");
  const std::uint32_t max_len = std::uint32_t(lengths.back());
  const std::size_t n_live = n_live_opt ? parse_num(*n_live_opt, "--n-live") : s.pitch;
  if (n_live == 0 || n_live > s.pitch) throw Fatal(kUsage, "--n-live must be 1..pitch");

  logf(">> test data: %u rows (%u live) x K %u int8 codes, per-row scale absmax / 127; %zu weight columns "
       "quantized per column (seed %llu)",
       rows, live_rows, k, n_live, static_cast<unsigned long long>(seed));
  ChainData data = make_chain_data(rows, live_rows, n_live, k, seed);
  if (a_pattern == "blockid") {
    // Diagnostic: every 8 x 8 block of A (8 rows of a group, 8 values of k) is one constant that names its
    // K chunk and position kb: chunk * 8 + kb + 1 up to 120, then -(chunk * 8 + kb - 119). A worker's int32
    // sums then determine, per pair of output blocks, which A block each VMAC used.
    if (k / 8 > 120 + 127) throw Fatal(kUsage, "--a-pattern blockid needs K <= 1976");
    for (std::uint32_t r = 0; r < rows; ++r)
      for (std::uint32_t kk = 0; kk < k; ++kk) {
        const int id = int(kk / 8);
        data.a[std::size_t{r} * k + kk] = std::int8_t(id < 120 ? id + 1 : -(id - 119));
      }
    logf("   A is the block-id pattern");
  } else if (a_pattern != "random") {
    throw Fatal(kUsage, "--a-pattern takes random or blockid");
  }
  if (k_chunks_text) {
    // Diagnostic: weights only in the named K chunks (64 values of k each), so that a worker's int32 sums
    // determine the A it used in those steps.
    std::vector<bool> keep(k / gemm::kChunkK, false);
    for (std::uint64_t c : parse_list(*k_chunks_text, "--k-chunks")) {
      if (c >= keep.size()) throw Fatal(kUsage, "--k-chunks: chunk out of range");
      keep[c] = true;
    }
    for (std::size_t n = 0; n < data.n_live; ++n)
      for (std::uint32_t kk = 0; kk < k; ++kk)
        if (!keep[kk / gemm::kChunkK]) data.w[n * k + kk] = 0;
    logf("   weights zero outside K chunks %s", k_chunks_text->c_str());
  }
  bool exact = false;
  const std::uint64_t max_abs = chain_max_abs(data, &exact);
  const unsigned auto_shift = gemm::shift_for(max_abs);

  // ---- offline: program ----
  ChainProgram prog;
  if (dir) {
    logf(">> load the chain program %s/%s/%u", dir->c_str(), npu::shape_name(shape), rows);
    prog = load_chain_program(*dir, shape, rows);
    s = prog.shape;
    s.cols = gemm::kArrayCols;
  } else {
    s.shift = shift_text == "auto" ? auto_shift : unsigned(parse_num(shift_text, "--shift"));
    if (s.shift > 31) throw Fatal(kUsage, "--shift must be 0..31 or auto");
    std::string source;
    const gemm::Elfs elfs = find_chain_elfs(elf_dir, &source);
    logf(">> build the chain program: %u rows, K %u, shift %u, %u columns, pitch %u (core ELFs: %s)", rows, k, s.shift,
         cols, s.pitch, source.c_str());
    prog = build_chain_program(s, panels, elfs, dump_tiles);
    if (!dump_tiles.empty()) {
      write_file(*dump_mem + "_readback.txn", prog.dump.data(), prog.dump.size());
      write_file(*dump_mem + "_pdi.bin", prog.pdi.data(), prog.pdi.size());
      logf("   memory read-back of %zu tile(s) after the first checked run: a %zu-byte stream (%s_readback.txn)",
           dump_tiles.size(), prog.dump.size(), dump_mem->c_str());
    }
  }
  if (dir && !dump_tiles.empty()) throw Fatal(kUsage, "--dump-tiles builds its own program (no --program-dir)");
  logf("   max |sum| %s %llu: automatic shift %u; the program's shift is %u%s", exact ? "=" : "<=",
       static_cast<unsigned long long>(max_abs), auto_shift, s.shift,
       s.shift < auto_shift ? " (BELOW the automatic one: sums may saturate, and the never-written check is approximate)" : "");
  if (save) {
    save_chain_program(prog, *save, shape);
    logf("   program written to %s/%s/%u", save->c_str(), npu::shape_name(shape), rows);
  }
  const std::uint32_t np = s.panel_n();
  const std::uint32_t max_opc = max_opc_opt ? std::uint32_t(parse_num(*max_opc_opt, "--max-opc")) : 1;
  logf("   %u steps per command; %u panels of %u columns, pitch %u; A %llu, B %llu bytes per panel, C arena %llu "
       "(a command addresses %llu); source %s",
       s.steps(), panels, np, s.pitch, static_cast<unsigned long long>(prog.a_bytes()),
       static_cast<unsigned long long>(prog.b_bytes()), static_cast<unsigned long long>(prog.c_arena()),
       static_cast<unsigned long long>(prog.c_span()), prog.source.c_str());
  logf(">> offline checks of the PDI and the stream(s)");
  if (check_pdi(prog.pdi, "pdi") >= aie::kCols) throw Fatal(kUsage, "the PDI addresses columns outside the context");
  if (stream == "lean" && prog.lean.empty()) throw Fatal(kUsage, "the program has no lean stream");
  const std::uint64_t dump_bytes = std::uint64_t(dump_tiles.size()) * gemm::kDumpBytes;
  for (const auto* bytes : {&prog.full, &prog.lean, &prog.dump}) {
    if (bytes->empty()) continue;
    const std::string name = bytes == &prog.full ? "full stream" : bytes == &prog.lean ? "lean stream" : "read-back stream";
    const StreamReport r = check_stream(*bytes, name);
    if (r.max_arg > 2) throw Fatal(kUsage, name + " patches a fourth argument");
    const std::uint64_t limit[3] = {prog.a_bytes(), prog.b_bytes(), bytes == &prog.dump ? dump_bytes : prog.c_span()};
    for (const aie::TxnPatch& patch : r.patches)
      if (patch.arg_plus >= limit[patch.arg_index])
        throw Fatal(kUsage, name + ": a transfer starts past its argument");
  }
  double model_us = 0;
  if (!no_model) {
    logf(">> array model of one command (timing only; csrc/npu/gemm/model)");
    std::uint64_t cycles = 0;
    model_us = chain_model_us(s, &cycles);
    logf("   predicted %.1f us per command (%llu cycles at 1.8 GHz) = %.2f TOPS per panel, before the submit cost",
         model_us, static_cast<unsigned long long>(cycles), 2.0 * rows * np * k / (model_us * 1e-6) / 1e12);
  }

  // ---- offline: buffers and reference ----
  logf(">> pack A (%llu bytes) and B panels %u..%u", static_cast<unsigned long long>(prog.a_bytes()), panel0,
       panel0 + max_len - 1);
  const std::vector<std::uint8_t> a_bytes = chain_pack_a(s, data);
  std::vector<std::vector<std::uint8_t>> b_panels(panels);
  for (std::uint32_t p = panel0; p < panel0 + max_len; ++p) b_panels[p] = chain_pack_b(s, data, p);
  if (dump_a) write_file(*dump_a, a_bytes.data(), a_bytes.size());
  if (dump_b) {
    std::vector<std::uint8_t> all;
    for (std::uint32_t p = panel0; p < panel0 + max_len; ++p) all.insert(all.end(), b_panels[p].begin(), b_panels[p].end());
    write_file(*dump_b, all.data(), all.size());
  }
  const std::vector<std::uint32_t> check = no_check ? std::vector<std::uint32_t>{} : pick_rows(rows, check_rows, seed);
  std::vector<std::vector<std::int32_t>> sums(panels);  // by panel, [check][np]
  auto sums_of = [&](std::uint32_t panel) -> const std::vector<std::int32_t>& {
    if (sums[panel].empty()) {
      sums[panel].resize(check.size() * np);
      chain_sums(data, check, std::size_t{panel} * np, np, sums[panel].data());
    }
    return sums[panel];
  };
  if (!no_check) {
    logf(">> CPU reference: exact int32 sums of %zu rows of each run panel, then (sum + 2^(s-1)) >> s saturated",
         check.size());
    for (std::uint32_t p = panel0; p < panel0 + max_len; ++p) sums_of(p);
  }
  if (session.dry_run()) {
    logf("--dry-run: stopping before the device");
    return kPass;
  }

  // ---- device ----
  if (session.fake()) {
    session.sim()->corrupt_arg = 2;
    session.sim()->model = chain_sim_model(s, sim == "array");
    if (!prog.dump.empty()) {
      // The read-back command: the fake has no tile memories; it writes a pattern.
      session.sim()->model = [inner = session.sim()->model, dump = prog.dump, dump_bytes](const SimSys::Cmd& c) {
        if (c.stream_bytes == dump.size() && std::memcmp(c.stream, dump.data(), dump.size()) == 0) {
          std::memset(reinterpret_cast<std::uint8_t*>(c.args[2]), 0x5a, dump_bytes);
          return;
        }
        inner(c);
      };
    }
    if (sim == "array") logf("   the fake driver runs the array model on the packed buffers");
  }
  session.open();
  if (kind == BoKind::Userptr) session.pin_headroom(prog.a_bytes() + prog.c_arena() + 8192);
  DataBuf a = session.buffer(prog.a_bytes(), kind, "A");
  DataBuf c = session.buffer(prog.c_arena(), kind, "C");
  std::vector<npu::Bo> b(panels);
  {
    Step st("B panels " + std::to_string(panel0) + ".." + std::to_string(panel0 + max_len - 1) + " into SHMEM BOs (" +
            std::to_string(prog.b_bytes()) + " bytes each)");
    for (std::uint32_t p = panel0; p < panel0 + max_len; ++p) {
      b[p] = session.dev().shmem_bo(b_panels[p].size());
      std::memcpy(b[p].host(), b_panels[p].data(), b_panels[p].size());
      b[p].flush();
    }
  }
  std::memcpy(a.data(), a_bytes.data(), a_bytes.size());
  a.bo.flush();
  auto* c16 = reinterpret_cast<std::int16_t*>(c.data());
  auto reset_c = [&] {
    std::fill(c16, c16 + c.size() / 2, kSentinel16);
    c.bo.flush();
  };
  reset_c();

  npu::Bo pdi;
  std::vector<npu::Bo> stream_bos;
  struct Set {
    std::vector<std::unique_ptr<npu::Command>> commands;
    std::vector<std::unique_ptr<npu::Chain>> chains;
  };
  std::vector<Set> full_sets, lean_sets;
  Owned<npu::HwCtx> ctx("hardware context");
  {
    Step st("PDI into a DEV BO (" + std::to_string(prog.pdi.size()) + " bytes)");
    pdi = session.dev().dev_bo(prog.pdi);
  }
  {
    Step st("create hardware context: num_tiles 32, max_opc " + std::to_string(max_opc));
    ctx.p = std::make_unique<npu::HwCtx>(session.dev(), 32, max_opc, session.qos());
    logf("   context handle %u", ctx->handle());
  }
  {
    Step st("configure the context with the PDI (the firmware loads the array configuration)");
    ctx->config_cu(pdi);
  }
  auto build = [&](const std::vector<std::uint8_t>& bytes, std::vector<Set>& out, const char* name) {
    Step st(std::string(name) + " stream into a DEV BO, " + std::to_string(max_len * queue) + " START_CU commands, " +
            std::to_string(lengths.size() * queue) + " chains");
    stream_bos.push_back(session.dev().dev_bo(bytes));
    const npu::Bo& sbo = stream_bos.back();
    for (std::uint64_t q = 0; q < queue; ++q) {
      Set set;
      for (std::uint32_t i = 0; i < max_len; ++i) {
        const std::uint32_t panel = panel0 + i;
        const npu::ArgRef refs[3] = {{&a.bo, 0}, {&b[panel], 0}, {&c.bo, prog.c_offset(panel)}};
        set.commands.push_back(std::make_unique<npu::Command>(session.dev(), sbo, refs));
      }
      for (std::uint64_t n : lengths) {
        std::vector<const npu::Command*> refs;
        for (std::uint64_t i = 0; i < n; ++i) refs.push_back(set.commands[i].get());
        set.chains.push_back(std::make_unique<npu::Chain>(session.dev(), refs));
      }
      out.push_back(std::move(set));
    }
  };
  build(prog.full, full_sets, "full");
  if (stream == "lean") build(prog.lean, lean_sets, "lean");
  // The memory read-back: its own command on its own buffer, run once after the first checked run.
  std::optional<DataBuf> dump_buf;
  npu::Bo dump_stream;
  std::unique_ptr<npu::Command> dump_cmd;
  if (!prog.dump.empty()) {
    dump_buf.emplace(session.buffer(dump_bytes, BoKind::Shmem, "D (memory read-back)"));
    Step st("read-back stream into a DEV BO and its command");
    dump_stream = session.dev().dev_bo(prog.dump);
    const npu::ArgRef refs[3] = {{&a.bo, 0}, {&b[panel0], 0}, {&dump_buf->bo, 0}};
    dump_cmd = std::make_unique<npu::Command>(session.dev(), dump_stream, refs);
  }
  auto read_back = [&] {
    if (!dump_cmd) return;
    for (std::uint64_t rep = 0; rep < dump_repeat; ++rep) {
      std::memset(dump_buf->data(), 0xA5, dump_bytes);
      dump_buf->bo.flush();
      session.run(*ctx, dump_cmd->bo(), dump_cmd->handles(), timeout_ms, "memory read-back of " +
                  std::to_string(dump_tiles.size()) + " tile(s)", true);
      npu::flush_cache(dump_buf->data(), dump_bytes);
      for (std::size_t i = 0; i < dump_tiles.size(); ++i) {
        const std::string path = *dump_mem + "_" + std::to_string(dump_tiles[i].col) + "_" + std::to_string(dump_tiles[i].row) +
                                 (rep ? "_" + std::to_string(rep) : std::string()) + ".bin";
        write_file(path, dump_buf->data() + i * gemm::kDumpBytes, gemm::kDumpBytes);
        logf("   tile (%u, %u) memory written to %s", dump_tiles[i].col, dump_tiles[i].row, path.c_str());
      }
    }
    dump_cmd.reset();  // once
  };

  auto run = [&](std::vector<Set>& from, std::size_t li, const std::string& what, bool announce) {
    if (submit == "bare") {
      const npu::Command& cmd = *from[0].commands[0];
      return session.run(*ctx, cmd.bo(), cmd.handles(), timeout_ms, what, announce);
    }
    std::vector<Session::Item> items;
    for (std::uint64_t q = 0; q < queue; ++q) items.push_back({&from[q].chains[li]->bo(), from[q].chains[li]->handles()});
    Timing t = session.run_batch(*ctx, items, timeout_ms, what, announce);
    t.submit_ns /= queue, t.wait_ns /= queue, t.span_ns /= queue;
    return t;
  };
  std::uint64_t bad = 0;
  // Wrong, unwritten and stray elements after a run of panels [first, first + count).
  auto checked = [&](std::uint32_t count, const std::string& what) {
    Step st("compare C with the CPU reference after " + what);
    npu::flush_cache(c16, c.size());
    std::uint64_t wrong_all = 0;
    for (std::uint32_t panel = 0; panel < panels; ++panel) {
      const bool ran = panel >= panel0 && panel < panel0 + count;
      const std::size_t col0 = std::size_t{panel} * np;
      std::uint64_t wrong = 0, unwritten = 0, stray = 0;
      std::size_t first_i = 0, first_n = 0;
      if (ran && !no_check) {
        const std::vector<std::int32_t>& sm = sums_of(panel);
        for (std::size_t i = 0; i < check.size(); ++i)
          for (std::size_t n = 0; n < np; ++n) {
            const std::int16_t g = c16[std::size_t{check[i]} * s.pitch + col0 + n];
            if (g == gemm::srs16(sm[i * np + n], s.shift)) continue;
            if (!wrong) first_i = i, first_n = n;
            ++wrong;
          }
      }
      if (ran && s.shift < auto_shift) {
        // Saturated sums can equal the fill: judge written-ness on the compared rows only.
        if (!no_check) {
          const std::vector<std::int32_t>& sm = sums_of(panel);
          for (std::size_t i = 0; i < check.size(); ++i)
            for (std::size_t n = 0; n < np; ++n)
              unwritten += c16[std::size_t{check[i]} * s.pitch + col0 + n] == kSentinel16 &&
                           gemm::srs16(sm[i * np + n], s.shift) != kSentinel16;
        }
      } else {
        for (std::size_t t = 0; t < rows; ++t)
          for (std::size_t n = 0; n < np; ++n) {
            const bool sent = c16[t * s.pitch + col0 + n] == kSentinel16;
            if (ran) unwritten += sent;
            else stray += !sent;
          }
      }
      if (wrong) {
        const std::uint32_t row = check[first_i];
        logf("MISMATCH panel %u: %llu of %zu compared elements differ; first at row %u column %zu: got %d, want %d "
             "(sum %d)",
             panel, static_cast<unsigned long long>(wrong), check.size() * np, row, col0 + first_n,
             int(c16[std::size_t{row} * s.pitch + col0 + first_n]), int(gemm::srs16(sums_of(panel)[first_i * np + first_n], s.shift)),
             sums_of(panel)[first_i * np + first_n]);
      }
      if (unwritten)
        logf("MISMATCH panel %u: %llu elements still hold the %d fill (never written)", panel,
             static_cast<unsigned long long>(unwritten), int(kSentinel16));
      if (stray)
        logf("MISMATCH panel %u was not run but %llu of its elements were written", panel,
             static_cast<unsigned long long>(stray));
      wrong_all += wrong + unwritten + stray;
    }
    if (!wrong_all)
      logf("   C equals the reference on %zu rows x %u panel(s); every element of the run panels was written, no other",
           check.size(), count);
    bad += wrong_all;
  };

  std::vector<Set>* active = &full_sets;
  if (stream == "lean") {
    if (full_first) {
      reset_c();
      run(full_sets, 0, "the full-stream chain that goes before the lean ones", true);
      checked(std::uint32_t(lengths[0]), "the full-stream chain");
      if (bad) throw Fatal(kMismatch, "the full stream already returns wrong data; lean not run");
    }
    active = &lean_sets;
  }

  std::vector<double> fit_x, fit_y;
  for (std::size_t li = 0; li < lengths.size() && !bad; ++li) {
    const std::uint32_t n = std::uint32_t(lengths[li]);
    const std::string name = std::string(submit == "bare" ? "START_CU" : "chain") + " of " + std::to_string(n) +
                             " panel(s) from panel " + std::to_string(panel0) + ", " + stream + " stream";
    std::vector<double> total_us, per_cmd_us;
    for (std::uint64_t i = 0; i < warmup + repeat && !bad; ++i) {
      const bool first = i == 0, last = i + 1 == warmup + repeat;
      const bool announce = first || !session.quiet();
      if (first || last) reset_c();
      const Timing t = run(*active, li, name + ", run " + std::to_string(i + 1), announce);
      if (first || last) checked(n, name + ", run " + std::to_string(i + 1));
      if (first) read_back();
      if (i < warmup) continue;
      total_us.push_back(double(t.total_ns()) / 1e3);
      per_cmd_us.push_back(double(t.total_ns()) / 1e3 / n);
    }
    if (total_us.empty()) break;
    const Stat t = stat_of(total_us), pc = stat_of(per_cmd_us);
    const double ops = 2.0 * rows * (double(n) * np) * k;
    logf("%s, %zu run(s)%s: us per chain (submit to completion, nothing logged in between) min %.1f median %.1f "
         "p90 %.1f | per command min %.1f median %.1f p90 %.1f | %.2f TOPS at the median (2 * %u rows * %u * %u)",
         name.c_str(), t.n, queue > 1 ? (", queue depth " + std::to_string(queue)).c_str() : "", t.min, t.median,
         t.p90, pc.min, pc.median, pc.p90, ops / (t.median * 1e-6) / 1e12, rows, unsigned(n * np), k);
    if (model_us > 0)
      logf("   per command: measured median %.1f us, array model %.1f us: %.2fx the model (the difference holds the "
           "submit and stream cost)",
           pc.median, model_us, pc.median / model_us);
    fit_x.push_back(n);
    fit_y.push_back(t.median);
  }
  if (fit_x.size() >= 2 && !bad) {
    const Fit f = fit_line(fit_x, fit_y);
    logf("fit over chain lengths: %.1f us fixed per chain + %.1f us per panel; %.2f TOPS for the panels alone%s",
         f.intercept, f.slope, f.slope > 0 ? 2.0 * rows * np * k / (f.slope * 1e-6) / 1e12 : 0.0,
         model_us > 0 ? (" (model " + std::to_string(model_us).substr(0, 7) + " us per panel)").c_str() : "");
  }
  // The full epilogue on the first run panel, against the exact bf16 result (information, not a criterion).
  if (!bad && !no_check) {
    const std::vector<std::int32_t>& sm = sums_of(panel0);
    std::vector<std::int16_t> got(check.size() * np);
    std::vector<float> as(check.size());
    for (std::size_t i = 0; i < check.size(); ++i) {
      as[i] = data.a_scale[check[i]];
      std::memcpy(&got[i * np], c16 + std::size_t{check[i]} * s.pitch + std::size_t{panel0} * np, np * 2);
    }
    std::vector<float> bs(np, 0.0f);
    for (std::size_t n = 0; n < np && panel0 * np + n < n_live; ++n) bs[n] = data.b_scale[panel0 * np + n];
    std::vector<std::uint16_t> y(check.size() * np);
    npu::chain_epilogue(got.data(), std::uint32_t(check.size()), np, np, s.shift, as.data(), bs.data(), y.data());
    std::uint64_t same = 0, total = 0;
    double worst = 0;  // |y - ideal| relative to the largest |ideal| of the row
    for (std::size_t i = 0; i < check.size(); ++i) {
      double row_max = 0;
      for (std::size_t n = 0; n < np; ++n) row_max = std::max(row_max, std::fabs(double(sm[i * np + n]) * as[i] * bs[n]));
      for (std::size_t n = 0; n < np; ++n) {
        const double ideal = double(sm[i * np + n]) * as[i] * bs[n];
        ++total;
        same += y[i * np + n] == npu::f32_to_bf16_rne(float(ideal));
        if (row_max > 0) worst = std::max(worst, std::fabs(double(npu::bf16_to_f32(y[i * np + n])) - ideal) / row_max);
      }
    }
    logf("epilogue bf16(C16 * 2^%u * a_scale * b_scale) on panel %u: %.2f %% of %llu elements equal bf16(sum * a_scale * "
         "b_scale); largest error %.3g of the row's largest output",
         s.shift, panel0, total ? 100.0 * double(same) / double(total) : 0.0, static_cast<unsigned long long>(total), worst);
  }
  if (dump_c) {
    write_file(*dump_c, c.data(), prog.c_arena());
    logf("C arena (%llu bytes, int16 [%u, %u]) written to %s", static_cast<unsigned long long>(prog.c_arena()), rows,
         s.pitch, dump_c->c_str());
  }
  if (bad) {
    logf("%llu wrong element(s)", static_cast<unsigned long long>(bad));
    return kMismatch;
  }
  if (no_check) logf("C was not compared with the reference (--no-check); written-ness was checked");
  return kPass;
}

int main(int argc, char** argv) { return run_tool("npu-gemm", argc, argv, kHelp, body); }
