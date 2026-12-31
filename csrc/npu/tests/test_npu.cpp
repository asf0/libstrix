// SPDX-License-Identifier: GPL-3.0-only
// Host tests of csrc/npu: no NPU, no GPU. The driver and HIP are the fakes in
// fake.h; packing is checked against references written here independently of
// pack.cpp.
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <set>

#include "../gemm/gemm_design.h"
#include "../pack.h"
#include "../provider.h"
#include "../runtime.h"
#include "fake.h"

using namespace strix::npu;
using namespace strix::npu::test;

// The C ABI (c_api.cpp), as python/strix_vllm/npu.py declares it.
extern "C" {
const char* strix_npu_last_error();
void* strix_npu_builder_new(std::size_t rows_max);
int strix_npu_builder_add_layer(void* b, std::size_t layer, int shape, const std::uint16_t* weight,
                                std::size_t n_live);
void strix_npu_builder_free(void* b);
void* strix_npu_open(void* b, const char* pci, std::size_t banks, std::uint64_t watchdog_ms);
int strix_npu_arena(const void* rt, int kind, std::size_t bank, int shape, std::uint64_t* device,
                    void** host, std::size_t* len);
std::size_t strix_npu_chain_rows(const void* rt, int shape, std::size_t rows);
std::size_t strix_npu_pitch(int shape);
int strix_npu_prepare_bank(const void* rt, std::size_t bank, void* stream);
int strix_npu_kick(const void* rt, std::size_t layer, int shape, std::size_t bank, std::size_t rows,
                   void* stream, std::uint32_t* seq);
int strix_npu_wait_gpu(const void* rt, std::size_t bank, std::uint32_t seq, void* stream);
int strix_npu_retire(const void* rt, std::size_t bank, std::uint32_t seq, void* stream);
int strix_npu_wait_host(const void* rt, std::size_t bank, std::uint32_t seq, std::uint64_t* busy_ns);
int strix_npu_check_error(const void* rt);
int strix_npu_close(void* rt);
int strix_npu_take_stats(const void* rt, std::uint64_t* out);
// ABI version 3.
std::size_t strix_npu_layer_panels(const void* rt, std::size_t layer, int shape);
int strix_npu_set_keepalive(void* rt, std::uint64_t ms);
int strix_npu_counters(const void* rt, std::uint64_t* out, std::size_t n);
// ABI version 2.
struct strix_npu_program_info {
  std::uint32_t struct_size, kind, rows, row_granularity, k, panel_n, panels, pitch, c_type, shift, a_scaled, lean;
  std::uint64_t a_bytes, b_bytes, c_bytes, c_span, c_panel_stride;
};
std::uint32_t strix_npu_abi_version();
int strix_npu_builder_set_shift(void* b, int shape, int shift);
int strix_npu_geometry(int kind, int shape, std::size_t rows, std::uint32_t shift, struct strix_npu_program_info* out);
int strix_npu_program_info(const void* rt, int shape, std::size_t rows, struct strix_npu_program_info* out);
int strix_npu_layer_scales(const void* rt, std::size_t layer, int shape, float* out, std::size_t n);
int strix_npu_clear_error(void* rt);
int strix_npu_ref_pack_a(int kind, std::size_t rows, const std::int8_t* a, std::uint8_t* out, std::size_t out_len);
int strix_npu_ref_epilogue(const std::int16_t* c16, std::size_t rows, std::size_t pitch, std::size_t n,
                           std::uint32_t shift, const float* a_scale, const float* b_scale, std::uint16_t* out);
}

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    ++g_checks;                                                            \
    if (!(cond)) {                                                         \
      ++g_failures;                                                        \
      std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
    }                                                                      \
  } while (0)

#define CHECK_EQ(a, b)                                                     \
  do {                                                                     \
    ++g_checks;                                                            \
    const auto va_ = (a);                                                  \
    const auto vb_ = (b);                                                  \
    if (!(va_ == vb_)) {                                                   \
      ++g_failures;                                                        \
      std::printf("  FAIL %s:%d: %s == %s (%lld vs %lld)\n", __FILE__, __LINE__, #a, #b, \
                  static_cast<long long>(va_), static_cast<long long>(vb_)); \
    }                                                                      \
  } while (0)

// `expr` throws an Error whose message contains `text`.
#define CHECK_THROWS(expr, text)                                           \
  do {                                                                     \
    ++g_checks;                                                            \
    std::string what_ = "(no exception)";                                  \
    try {                                                                  \
      expr;                                                                \
    } catch (const std::exception& e_) {                                   \
      what_ = e_.what();                                                   \
    }                                                                      \
    if (what_.find(text) == std::string::npos) {                           \
      ++g_failures;                                                        \
      std::printf("  FAIL %s:%d: %s threw \"%s\", expected \"%s\"\n", __FILE__, __LINE__, #expr, \
                  what_.c_str(), text);                                    \
    }                                                                      \
  } while (0)

struct Test {
  const char* name;
  std::function<void()> body;
};
std::vector<Test>& tests() {
  static std::vector<Test> t;
  return t;
}
struct Register {
  Register(const char* name, std::function<void()> body) { tests().push_back({name, std::move(body)}); }
};
#define TEST(name)                                  \
  void test_##name();                               \
  Register register_##name(#name, test_##name);     \
  void test_##name()

std::uint16_t f32_to_bf16(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<std::uint16_t>(u >> 16);  // truncation is fine for test inputs
}

// ---- Packing: independent references ---------------------------------------

int ref_round_half_even(float q) {
  const float lo = std::floor(q);
  const float d = q - lo;
  if (d < 0.5f) return static_cast<int>(lo);
  if (d > 0.5f) return static_cast<int>(lo) + 1;
  const int i = static_cast<int>(lo);
  return i % 2 == 0 ? i : i + 1;
}

// The weight rule of pack.h, written out: scale = absmax / 127 in float, codes
// rounded half to even and clamped.
float ref_quantize_row(const std::uint16_t* row, std::size_t k, std::int8_t* codes) {
  float absmax = 0;
  for (std::size_t i = 0; i < k; ++i) absmax = std::max(absmax, std::fabs(bf16_to_f32(row[i])));
  const float scale = absmax / 127.0f;
  for (std::size_t i = 0; i < k; ++i) {
    int q = scale == 0.0f ? 0 : ref_round_half_even(bf16_to_f32(row[i]) / scale);
    codes[i] = static_cast<std::int8_t>(std::min(127, std::max(-127, q)));
  }
  return scale;
}

TEST(quantize_row_matches_reference) {
  std::mt19937 rng(7);
  std::vector<std::uint16_t> row(kK);
  std::vector<std::int8_t> got(kK), want(kK);
  int mismatches = 0;
  for (int trial = 0; trial < 200; ++trial) {
    // Mixed magnitudes, exact ties and a few tiny values.
    const float span = std::ldexp(1.0f, static_cast<int>(rng() % 40) - 30);
    for (std::size_t i = 0; i < kK; ++i) {
      const float u = static_cast<float>(static_cast<int>(rng() % 20001) - 10000) / 10000.0f;
      row[i] = f32_to_bf16(u * span);
    }
    if (trial % 3 == 0) row[rng() % kK] = f32_to_bf16(span);
    const float a = quantize_row(row.data(), kK, got.data());
    const float b = ref_quantize_row(row.data(), kK, want.data());
    mismatches += a != b || got != want;
  }
  CHECK_EQ(mismatches, 0);

  // Hand-checked: absmax 127 gives scale exactly 1, so the codes are the values.
  std::vector<std::uint16_t> r = {f32_to_bf16(127.0f), f32_to_bf16(-127.0f), f32_to_bf16(2.5f),
                                  f32_to_bf16(3.5f),   f32_to_bf16(-0.5f),   f32_to_bf16(-1.5f),
                                  f32_to_bf16(0.0f),   f32_to_bf16(63.25f)};
  std::int8_t c[8];
  CHECK(quantize_row(r.data(), 8, c) == 1.0f);
  const std::int8_t expect[8] = {127, -127, 2, 4, 0, -2, 0, 63};  // ties to even
  CHECK(std::memcmp(c, expect, 8) == 0);

  // All zero: zero scale, zero codes. NaN: code 0, ignored by the maximum.
  std::vector<std::uint16_t> z(16, 0);
  std::int8_t zc[16];
  std::memset(zc, 1, 16);
  CHECK(quantize_row(z.data(), 16, zc) == 0.0f);
  CHECK(std::all_of(zc, zc + 16, [](std::int8_t v) { return v == 0; }));
  std::vector<std::uint16_t> n = {0x7FC0, f32_to_bf16(127.0f), f32_to_bf16(-1.0f)};
  std::int8_t nc[3];
  CHECK(quantize_row(n.data(), 3, nc) == 1.0f);
  CHECK(nc[0] == 0 && nc[1] == 127 && nc[2] == -1);
  std::vector<std::uint16_t> inf = {0x7F80, 0x3F80};
  CHECK_THROWS(quantize_row(inf.data(), 2, nc), "infinite weight");
}

TEST(ioctl_numbers) {
  // _IOWR('d', 0x40 + id, size): dir 3 << 30 | size << 16 | 'd' << 8 | nr.
  CHECK_EQ(static_cast<unsigned long>(DRM_IOCTL_AMDXDNA_CREATE_HWCTX), 0xC0386440ul);
  CHECK_EQ(static_cast<unsigned long>(DRM_IOCTL_AMDXDNA_DESTROY_HWCTX), 0xC0086441ul);
  CHECK_EQ(static_cast<unsigned long>(DRM_IOCTL_AMDXDNA_CONFIG_HWCTX), 0xC0186442ul);
  CHECK_EQ(static_cast<unsigned long>(DRM_IOCTL_AMDXDNA_CREATE_BO), 0xC0206443ul);
  CHECK_EQ(static_cast<unsigned long>(DRM_IOCTL_AMDXDNA_GET_BO_INFO), 0xC0306444ul);
  CHECK_EQ(static_cast<unsigned long>(DRM_IOCTL_AMDXDNA_EXEC_CMD), 0xC0386446ul);
  CHECK_EQ(static_cast<unsigned long>(DRM_IOCTL_AMDXDNA_GET_INFO), 0xC0106447ul);
  CHECK_EQ(static_cast<unsigned long>(uapi::kIoctlSetStateRequest), 0xC0106448ul);
  CHECK_EQ(static_cast<unsigned long>(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT), 0xC03064CAul);
  CHECK_EQ(static_cast<unsigned long>(DRM_IOCTL_GEM_CLOSE), 0x40086409ul);
}

TEST(start_cu_packet) {
  const std::uint64_t args[3] = {0x00007f0012345000ull, 0x00007f00abcde000ull, 0x00007e8000000a00ull};
  const StartCuWords w = encode_start_cu(0x0000000004003000ull, 0xB6D0, args);
  // Header: state NEW (1), 16 payload words << 12, opcode 0 << 23, type 3 << 28.
  const StartCuWords expect = {0x30010001, 1,          3,          0,          0x04003000, 0,
                               0xB6D0,     0x12345000, 0x00007f00, 0xabcde000, 0x00007f00, 0x00000a00,
                               0x00007e80, 0,          0,          0,          0};
  CHECK(w == expect);
  // As the driver reads it (amdxdna_ctx.h masks): count, opcode, extra CU masks.
  CHECK_EQ((w[0] >> 12) & 0x7FF, 16u);
  CHECK_EQ((w[0] >> 23) & 0x1F, 0u);
  CHECK_EQ((w[0] >> 10) & 0x3, 0u);
  CHECK_EQ(encode_start_cu(0, 0, {}, 5)[1], 32u);  // CU mask bit
  const std::uint64_t six[6] = {};
  CHECK_THROWS(encode_start_cu(0, 0, six), "at most five");
}

TEST(chain_packet) {
  const std::uint32_t handles[3] = {21, 22, 23};
  const auto w = encode_chain(handles);
  // 6 + 2 * 3 = 12 payload words; opcode 19.
  const std::vector<std::uint32_t> expect = {0x30000001u | (12u << 12) | (19u << 23),
                                             3, 0, 0, 0, 0, 0, 21, 0, 22, 0, 23, 0};
  CHECK(w == expect);
  CHECK_EQ(w[0], 0x3980C001u);
  CHECK_EQ(kMaxChainCommands, 36u);
  std::vector<std::uint32_t> many(36, 1);
  const auto big = encode_chain(many);
  CHECK_EQ((big[0] >> 12) & 0x7FF, 78u);
  CHECK_EQ(big.size(), 79u);
  many.push_back(1);
  CHECK_THROWS(encode_chain(many), "1..36");
  CHECK_THROWS(encode_chain({}), "1..36");
  const std::uint32_t dup[7] = {40, 12, 40, 13, 12, 14, 40};
  CHECK(unique_handles(dup) == (std::vector<std::uint32_t>{40, 12, 13, 14}));
}

// ---- The device layer against the fake driver --------------------------------

TEST(device_layer) {
  FakeSys sys;
  {
    Device dev(sys);
    CHECK(sys.opened);
    const AieMetadata meta = dev.aie_metadata();
    CHECK(meta.cols == 8 && meta.rows == 6 && meta.core.row_count == 4);
    CHECK_EQ(dev.firmware_version().patch, 3u);
    CHECK(dev.clocks()[1].name == "H Clock" && dev.clocks()[1].mhz == 1810);
    CHECK(dev.power_mode() == PowerMode::Default);
    dev.set_power_mode(PowerMode::Turbo);
    CHECK(dev.power_mode() == PowerMode::Turbo);
    dev.set_power_mode(PowerMode::High);

    CHECK_THROWS(dev.dev_bo(std::vector<std::uint8_t>(4, 1)), "before the device heap");
    dev.map_heap();
    const std::vector<std::uint8_t> pdi = {1, 2, 3, 4, 5};
    Bo a = dev.dev_bo(pdi);
    Bo b = dev.dev_bo(std::vector<std::uint8_t>(100, 7));
    CHECK_EQ(a.xdna_addr(), FakeSys::kHeapXdna);
    CHECK_EQ(b.xdna_addr(), FakeSys::kHeapXdna + 4096);
    CHECK_EQ(reinterpret_cast<std::uintptr_t>(a.host()) % (std::size_t{64} << 20), 0u);  // heap alignment
    CHECK(b.host() == a.host() + 4096 && std::memcmp(a.host(), pdi.data(), 5) == 0 && b.host()[99] == 7);
    CHECK_EQ(a.dev_addr(), a.xdna_addr());

    Bo s = dev.shmem_bo(8192);
    CHECK(s.xdna_addr() == uapi::kInvalidAddr && s.dev_addr() == reinterpret_cast<std::uint64_t>(s.host()));
    CHECK(sys.bos[s.handle()].host == s.host() && s.host()[8191] == 0);

    void* pages = ::mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    Bo u = dev.userptr_bo(pages, 8192);
    CHECK(sys.bos[u.handle()].userptr && sys.bos[u.handle()].host == pages && u.host() == pages);
    CHECK_THROWS(dev.userptr_bo(static_cast<char*>(pages) + 1, 4096), "page-aligned");
    CHECK_THROWS(dev.userptr_bo(pages, 100), "page-aligned");

    Qos qos;
    qos.priority = uapi::kQosRealtime;
    {
      HwCtx ctx(dev, 32, 1, qos);
      CHECK(sys.ctxs[ctx.handle()].num_tiles == 32 && sys.ctxs[ctx.handle()].max_opc == 1);
      CHECK_EQ(sys.ctxs[ctx.handle()].qos.priority, 0x100u);
      // Turbo is refused while a context exists.
      CHECK_THROWS(dev.set_power_mode(PowerMode::Turbo), "SET_STATE power mode turbo");
      ctx.config_cu(a);
      CHECK_EQ(sys.ctxs[ctx.handle()].cu_bo, a.handle());

      const ArgRef args[3] = {{&u, 0}, {&s, 0}, {&u, 4096}};
      Command c0(dev, b, args), c1(dev, b, args);
      const StartCuWords w = c0.words();
      CHECK(w[4] == b.xdna_addr() && w[6] == 100);
      const std::uint64_t arg2 = w[11] | (std::uint64_t{w[12]} << 32);
      CHECK_EQ(arg2, reinterpret_cast<std::uint64_t>(pages) + 4096);
      CHECK(c0.handles() == (std::vector<std::uint32_t>{b.handle(), u.handle(), s.handle(), u.handle()}));
      const Command* list[2] = {&c0, &c1};
      Chain chain(dev, list);
      CHECK(chain.handles() == (std::vector<std::uint32_t>{b.handle(), u.handle(), s.handle()}));
      CHECK(chain.words()[1] == 2 && chain.words()[7] == c0.bo().handle() && chain.words()[9] == c1.bo().handle());

      sys.hold = true;
      const std::uint64_t seq = ctx.submit(chain.bo(), chain.handles());
      CHECK_EQ(seq, 1u);
      const auto t0 = monotonic_ns();
      CHECK(!ctx.wait(seq, 3'000'000));  // 3 ms, times out
      CHECK(monotonic_ns() - t0 >= 3'000'000);
      CHECK_EQ(chain.state(), ert::kStateNew);
      sys.hold = false;
      CHECK(ctx.wait(seq, 1'000'000'000));
      CHECK_EQ(chain.state(), ert::kStateCompleted);
      const FakeSubmission sub = sys.submission(0);
      CHECK(sub.cmd == chain.bo().handle() && sub.args == chain.handles());
    }
    CHECK_EQ(sys.live_ctxs(), 0u);
    ::munmap(pages, 8192);
  }
  CHECK_EQ(sys.live_bos(), 0u);
  CHECK(sys.closed);
}

TEST(pin_headroom) {
  FakeSys sys;
  sys.status = "Name:\tx\nVmPin:\t    1024 kB\nCapEff:\t0000000000000000\n";
  sys.memlock_soft = 8 << 20;
  sys.memlock_hard = 64 << 20;
  ensure_pin_headroom(sys, 1 << 20);  // 1 MiB pinned + 1 MiB fits in 8 MiB
  CHECK_EQ(sys.memlock_set, 0u);
  ensure_pin_headroom(sys, 16 << 20);  // raised to pinned + need
  CHECK_EQ(sys.memlock_set, (16u << 20) + (1u << 20));
  CHECK_THROWS(ensure_pin_headroom(sys, 128 << 20), "RLIMIT_MEMLOCK's hard limit is");
  sys.status = "CapEff:\t0000000000004000\n";  // CAP_IPC_LOCK: no limit applies
  ensure_pin_headroom(sys, std::size_t{1} << 40);
  sys.status = "Name:\tx\n";
  CHECK_THROWS(ensure_pin_headroom(sys, 1), "no CapEff line");
}

// ---- Providers ------------------------------------------------------------------

std::vector<std::uint8_t> bytes_of(const std::string& s) { return {s.begin(), s.end()}; }

void write_file(const std::filesystem::path& p, const std::string& s) {
  std::filesystem::create_directories(p.parent_path());
  std::ofstream(p, std::ios::binary) << s;
}

TEST(dir_provider) {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("strix-npu-test-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  write_file(dir / "gdn_in/512/pdi.bin", "PDI512");
  write_file(dir / "gdn_in/512/txn.bin", "TXN");
  write_file(dir / "qsa_in/256/pdi.bin", "PDI256");
  for (int p = 0; p < 12; ++p) write_file(dir / "qsa_in/256" / ("txn." + std::to_string(p) + ".bin"), "T" + std::to_string(p));
  write_file(dir / "qsa_in/256/program.txt", "# dumped\nnum_tiles = 16\nmax_opc=2\n");
  auto provider = make_dir_provider(dir.string());
  CHECK(provider->has(Shape::GdnIn, 512) && !provider->has(Shape::GdnIn, 256) && provider->has(Shape::QsaIn, 256));

  const Program g = provider->load(Shape::GdnIn, 512);
  CHECK(g.pdi == bytes_of("PDI512") && g.streams.size() == 1 && g.streams[0] == bytes_of("TXN"));
  CHECK(g.rows == 512 && g.pitch == 16800 && g.panels == 14 && g.num_tiles == 32 && g.max_opc == 1);
  CHECK(g.kind == ProgramKind::Chain && g.c_type == CType::Int16 && !g.streams_lean);
  CHECK_EQ(g.a_bytes, chain_a_bytes(512));
  CHECK_EQ(g.b_bytes, 3'072'000u);
  CHECK_EQ(g.c_bytes, 512ull * 16800 * 2);
  CHECK_EQ(g.c_span, (511ull * 16800 + 1200) * 2);
  CHECK(g.c_offset.size() == 14 && g.c_offset[0] == 0 && g.c_offset[13] == 13 * 2400);
  CHECK_EQ(g.c_offset[13] + g.c_span, g.c_bytes);  // the last panel ends the arena

  const Program q = provider->load(Shape::QsaIn, 256);
  CHECK(q.streams.size() == 12 && q.stream(11) == bytes_of("T11") && q.num_tiles == 16 && q.max_opc == 2);
  CHECK(q.pitch == 14400 && q.panels == 12);

  CHECK_THROWS(provider->load(Shape::GdnIn, 256), "pdi.bin");
  write_file(dir / "gdn_in/768/pdi.bin", "P");
  CHECK_THROWS(provider->load(Shape::GdnIn, 768), "txn.bin");
  write_file(dir / "gdn_in/768/txn.bin", "T");
  write_file(dir / "gdn_in/768/program.txt", "pitch=12800\n");
  CHECK_THROWS(provider->load(Shape::GdnIn, 768), "pitch or panel count");
  write_file(dir / "gdn_in/768/program.txt", "bogus=1\n");
  CHECK_THROWS(provider->load(Shape::GdnIn, 768), "unknown key");
  write_file(dir / "gdn_in/768/program.txt", "k=12x\n");
  CHECK_THROWS(provider->load(Shape::GdnIn, 768), "bad integer");
  write_file(dir / "gdn_in/768/program.txt", "c_span=999999999999\n");
  CHECK_THROWS(provider->load(Shape::GdnIn, 768), "outside the C arena");
  write_file(dir / "gdn_in/768/program.txt", "kind=wave\n");
  CHECK_THROWS(provider->load(Shape::GdnIn, 768), "only kind=chain");
  write_file(dir / "gdn_in/768/program.txt", "kind=chain\n");
  CHECK(provider->load(Shape::GdnIn, 768).rows == 768);
  fs::remove_all(dir);

  Program bad = program_geometry(Shape::GdnIn, 300);
  bad.pdi = {1};
  bad.streams = {{1}};
  CHECK_THROWS(validate_program(bad, Shape::GdnIn, 300), "row count mismatch");
}

// ---- The runtime against the fakes ----------------------------------------------

// Programs made up in memory: the PDI depends on the row count only, like the
// real one (both shapes share a context); the stream names shape and rows.
// kind Chain: lean normal streams ("lean-<shape>-<rows>") with full recovery
// streams ("full-<shape>-<rows>!"), 16-row granularity, the requested shift.
struct MemProvider final : ProgramProvider {
  std::set<std::pair<int, std::uint32_t>> available;
  bool all = false;
  int loads = 0;
  bool lean_after_load = true;
  std::array<std::uint32_t, kShapes> shift{};
  bool has(Shape shape, std::uint32_t rows) override {
    return all || available.count({static_cast<int>(shape), rows});
  }
  std::uint32_t padded_rows(Shape, std::uint32_t rows) override { return strix::npu::padded_rows(rows); }
  void request_shift(Shape shape, std::uint32_t s) override { shift[shape_index(shape)] = s; }
  Program load(Shape shape, std::uint32_t rows) override {
    ++loads;
    if (!has(shape, rows)) fail(std::string("no program for ") + shape_name(shape) + "/" + std::to_string(rows));
    Program p = program_geometry(shape, rows, shift[shape_index(shape)]);
    p.pdi = bytes_of("pdi-" + std::to_string(rows) + "-" + std::to_string(p.shift));
    const std::string tag = std::string(shape_name(shape)) + "-" + std::to_string(rows);
    p.streams = {bytes_of("lean-" + tag)};
    p.recovery = {bytes_of("full-" + tag + "!")};
    p.streams_lean = true;
    p.lean_after_load = lean_after_load;
    return p;
  }
};

std::vector<std::uint16_t> weight(std::size_t n_live) {
  std::vector<std::uint16_t> w(n_live * kK);
  for (std::size_t i = 0; i < w.size(); ++i) w[i] = f32_to_bf16(static_cast<float>(i % 251) - 125.0f);
  return w;
}

struct Fixture {
  FakeSys sys;
  std::shared_ptr<FakeGpu> gpu = std::make_shared<FakeGpu>();
  std::shared_ptr<MemProvider> provider = std::make_shared<MemProvider>();
  std::unique_ptr<Runtime> rt;
  Options options;

  Fixture() { options.watchdog = std::chrono::seconds(3); }

  // layers: (index, shape) with min(n_live, the shape's pitch) live columns each.
  void open(std::size_t rows_max, std::size_t banks,
            std::vector<std::pair<std::size_t, Shape>> layers = {{5, Shape::GdnIn}}, std::size_t n_live = 3) {
    Builder b(rows_max);
    for (auto& [index, shape] : layers) {
      const std::size_t n = std::min<std::size_t>(n_live, shape_pitch(shape));
      const auto w = weight(n);
      b.add_layer(index, shape, w.data(), n);
    }
    provider->available.insert({0, padded_rows(static_cast<std::uint32_t>(rows_max))});
    provider->available.insert({1, padded_rows(static_cast<std::uint32_t>(rows_max))});
    rt = Runtime::open(std::move(b), gpu, sys, provider, banks, options);
  }
  std::uint32_t done_word(std::size_t bank) {
    std::uint32_t v;
    std::memcpy(&v, reinterpret_cast<void*>(rt->done_word(bank) - FakeGpu::kDeviceBias), 4);
    return v;
  }
  template <typename F>
  bool eventually(F&& cond, int ms = 2000) {
    for (int i = 0; i < ms * 10; ++i) {
      if (cond()) return true;
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return cond();
  }
};

void* stream(std::uintptr_t n) { return reinterpret_cast<void*>(n); }

TEST(runtime_open_arenas_and_teardown) {
  Fixture f;
  f.open(300, 2, {{5, Shape::GdnIn}, {5, Shape::QsaIn}, {9, Shape::GdnIn}});
  Runtime& rt = *f.rt;
  // rows_max 300 pads to 304 rows.
  const ArenaView a = rt.a_arena(0), cg = rt.c_arena(0, Shape::GdnIn), cq = rt.c_arena(1, Shape::QsaIn);
  CHECK_EQ(a.len, chain_a_bytes(304));
  CHECK_EQ(cg.len, 304u * 16800 * 2);
  CHECK_EQ(cq.len, 304u * 14400 * 2);
  CHECK_EQ(a.device, reinterpret_cast<std::uint64_t>(a.host) + FakeGpu::kDeviceBias);
  CHECK_EQ(reinterpret_cast<std::uintptr_t>(cg.host) % (2u << 20), 0u);  // huge-page aligned
  CHECK(rt.a_arena(1).host != a.host);
  CHECK_THROWS(rt.a_arena(2), "no bank");
  CHECK_EQ(f.gpu->registered.size(), 2u * 4);  // A, two C, control per bank
  CHECK_EQ(f.gpu->registered[cg.host], (304u * 16800 * 2 + 4095) / 4096 * 4096);
  CHECK_EQ(f.gpu->selects.load(), 1);  // the relay thread selects the device
  // Both shapes share the full-row PDI: one context, default QoS.
  CHECK_EQ(f.sys.live_ctxs(), 1u);
  CHECK(f.sys.ctxs[1].num_tiles == 32 && f.sys.ctxs[1].max_opc == 1 && f.sys.ctxs[1].qos.priority == 0);
  CHECK(f.sys.power_modes.empty());
  CHECK_EQ(f.provider->loads, 2);
  // BOs: heap, PDI, a lean and a full stream per shape, per bank A + 2 C, the
  // B panels holding live columns (3 columns: one per layer), and per (layer,
  // bank) the panel commands plus the chain.
  const std::size_t commands = 2 * ((1 + 1) + (1 + 1) + (1 + 1));
  CHECK_EQ(f.sys.live_bos(), 1u + 1 + 4 + 2 * 3 + 3 + commands);
  // The userptr BOs are the arenas themselves.
  std::size_t userptrs = 0;
  bool found_a = false;
  for (auto& [h, bo] : f.sys.bos) {
    userptrs += bo.userptr;
    found_a |= bo.userptr && bo.host == a.host && bo.size == chain_a_bytes(304);
  }
  CHECK_EQ(userptrs, 6u);
  CHECK(found_a);
  rt.close();
  CHECK_EQ(f.sys.live_ctxs(), 0u);
  CHECK_EQ(f.sys.live_bos(), 0u);
  CHECK(f.sys.closed && f.gpu->registered.empty());
  CHECK_EQ(f.gpu->live_events, 0);
}

TEST(runtime_kick_wait_retire) {
  Fixture f;
  f.open(300, 1, {{5, Shape::GdnIn}, {5, Shape::QsaIn}}, 16800);  // every panel live
  Runtime& rt = *f.rt;
  f.gpu->take_log();
  CHECK_THROWS(rt.kick(6, Shape::GdnIn, 0, 10, stream(1)), "is not resident");
  CHECK_THROWS(rt.kick(5, Shape::GdnIn, 0, 0, stream(1)), "the runtime takes 1..");
  CHECK_THROWS(rt.kick(5, Shape::GdnIn, 0, 301, stream(1)), "the runtime takes 1..");
  CHECK_THROWS(rt.kick(5, Shape::GdnIn, 3, 10, stream(1)), "no bank");
  CHECK_THROWS(rt.wait_gpu(0, 1, stream(1)), "is not the bank's current kick");
  CHECK_EQ(f.done_word(0), 0u);

  rt.prepare_bank(0, stream(1));  // nothing to wait for on a fresh bank
  CHECK(f.gpu->take_log().empty());
  const std::uint32_t seq = rt.kick(5, Shape::GdnIn, 0, 300, stream(1));
  CHECK_EQ(seq, 1u);
  rt.wait_gpu(0, seq, stream(1));
  CHECK_EQ(f.gpu->last_wait_ptr, rt.done_word(0));
  rt.wait_host(0, seq);
  CHECK_EQ(f.done_word(0), 1u);
  // Bank 0's events: e0 ready, e1 acquire, e2 retired.
  CHECK(f.gpu->take_log() == (std::vector<std::string>{"record e0 s1", "wait_value 1 s1", "record e1 s1"}));

  // The submitted chain: 14 panel commands of one lean stream against A, B[p], C + p * 2400.
  const FakeSubmission sub = f.sys.submission(0);
  CHECK_EQ(sub.words[0], 0x30000001u | (34u << 12) | (19u << 23));
  CHECK_EQ(sub.words[1], 14u);
  CHECK_EQ(sub.args.size(), 1u + 1 + 14 + 1);  // stream, A, 14 B, C: each once
  const ArenaView a = rt.a_arena(0), c = rt.c_arena(0, Shape::GdnIn);
  std::set<std::uint32_t> held(sub.args.begin(), sub.args.end());
  std::uint64_t stream_addr = 0;
  std::set<std::uint64_t> b_addrs;
  for (std::size_t p = 0; p < 14; ++p) {
    const std::uint32_t cmd = sub.words[7 + 2 * p];
    CHECK_EQ(sub.words[8 + 2 * p], 0u);
    std::uint32_t w[17];
    std::memcpy(w, f.sys.bos[cmd].host, sizeof(w));
    auto u64 = [&](int i) { return w[i] | (std::uint64_t{w[i + 1]} << 32); };
    CHECK(w[0] == 0x30010001 && w[1] == 1 && w[2] == 3 && w[3] == 0);
    if (p == 0) stream_addr = u64(4);
    CHECK(u64(4) == stream_addr && u64(4) >= FakeSys::kHeapXdna);
    CHECK_EQ(w[6], std::strlen("lean-gdn_in-304"));
    CHECK_EQ(u64(7), reinterpret_cast<std::uint64_t>(a.host));
    b_addrs.insert(u64(9));
    CHECK_EQ(u64(11), reinterpret_cast<std::uint64_t>(c.host) + p * 2400);
    CHECK(u64(13) == 0 && u64(15) == 0);
  }
  CHECK_EQ(b_addrs.size(), 14u);
  // Each B address is a resident SHMEM BO the submission holds, holding the packed panel.
  const auto wl = weight(16800);
  const auto packed = pack_chain_layer(quantize_weight(wl.data(), 16800), 14);
  std::size_t matched = 0;
  for (std::uint32_t h : held) {
    const FakeBo& bo = f.sys.bos[h];
    if (bo.type == AMDXDNA_BO_SHMEM && !bo.userptr && b_addrs.count(reinterpret_cast<std::uint64_t>(bo.host)))
      for (std::size_t p = 0; p < 14; ++p) matched += std::memcmp(bo.host, packed[p].data(), kChainPanelBytes) == 0;
  }
  CHECK_EQ(matched, 14u);

  // The bank is busy until its consumer retires.
  CHECK_THROWS(rt.kick(5, Shape::QsaIn, 0, 10, stream(1)), "were not retired");
  CHECK_THROWS(rt.prepare_bank(0, stream(1)), "were not retired");
  f.gpu->take_log();
  rt.retire(0, seq, stream(1));
  rt.prepare_bank(0, stream(2));
  CHECK(f.gpu->take_log() == (std::vector<std::string>{"record e2 s1", "wait_event e2 s2"}));
  const std::uint32_t seq2 = rt.kick(5, Shape::QsaIn, 0, 10, stream(2));
  CHECK_EQ(seq2, 2u);
  CHECK_THROWS(rt.wait_gpu(0, seq, stream(2)), "is not the bank's current kick");
  CHECK_THROWS(rt.wait_host(0, seq), "is not the bank's current kick");
  rt.wait_host(0, seq2);
  CHECK_EQ(f.done_word(0), 2u);
  CHECK_EQ(f.sys.submission(1).words[1], 12u);  // QsaIn: 12 panels
  rt.check_error();

  auto stats = rt.take_stats();
  CHECK(stats[0].chains == 1 && stats[1].chains == 1);
  CHECK(stats[0].kick_to_done_ns >= stats[0].npu_busy_ns && stats[0].kick_to_done_ns > 0);
  stats = rt.take_stats();
  CHECK(stats[0].chains == 0 && stats[1].chains == 0 && stats[1].npu_busy_ns == 0);

  // Without prepare_bank, a kick needs the retirement event to have passed.
  rt.retire(0, seq2, stream(2));
  CHECK_EQ(rt.kick(5, Shape::GdnIn, 0, 1, stream(2)), 3u);
  rt.wait_host(0, 3);
  f.gpu->hold_events = true;
  rt.retire(0, 3, stream(2));  // recorded, not yet reached by the GPU
  CHECK_THROWS(rt.kick(5, Shape::GdnIn, 0, 1, stream(2)), "were not retired");
  f.gpu->release_events();
  CHECK_EQ(rt.kick(5, Shape::GdnIn, 0, 1, stream(2)), 4u);
  rt.wait_host(0, 4);
  rt.retire(0, 4, stream(2));
  rt.close();
  CHECK_EQ(f.sys.live_bos(), 0u);
}

TEST(runtime_panel_trimming) {
  // A chain runs the panels holding live columns only, and only those are resident.
  Fixture f;
  Builder b(64);
  const std::size_t lives[3] = {3, 1201, 16800};
  for (std::size_t i = 0; i < 3; ++i) {
    const auto w = weight(lives[i]);
    b.add_layer(i, Shape::GdnIn, w.data(), lives[i]);
  }
  const auto w = weight(2400);
  b.add_layer(7, Shape::QsaIn, w.data(), 2400);
  f.provider->available.insert({0, 64});
  f.provider->available.insert({1, 64});
  f.rt = Runtime::open(std::move(b), f.gpu, f.sys, f.provider, 1, f.options);
  Runtime& rt = *f.rt;
  CHECK(rt.layer_panels(0, Shape::GdnIn) == 1 && rt.layer_panels(1, Shape::GdnIn) == 2 &&
        rt.layer_panels(2, Shape::GdnIn) == 14 && rt.layer_panels(7, Shape::QsaIn) == 2);
  CHECK_THROWS(rt.layer_panels(7, Shape::GdnIn), "is not resident");
  CHECK_EQ(strix_npu_layer_panels(&rt, 1, 0), 2u);
  CHECK_EQ(strix_npu_layer_panels(&rt, 9, 0), 0u);
  // Resident B panels: 1 + 2 + 14 + 2.
  std::size_t panels = 0;
  for (auto& [h, bo] : f.sys.bos) panels += bo.type == AMDXDNA_BO_SHMEM && !bo.userptr && bo.size == kChainPanelBytes;
  CHECK_EQ(panels, 19u);
  const std::pair<std::size_t, Shape> kicks[4] = {{0, Shape::GdnIn}, {1, Shape::GdnIn}, {2, Shape::GdnIn}, {7, Shape::QsaIn}};
  const std::uint32_t want[4] = {1, 2, 14, 2};
  for (std::size_t i = 0; i < 4; ++i) {
    rt.prepare_bank(0, stream(1));
    const std::uint32_t seq = rt.kick(kicks[i].first, kicks[i].second, 0, 64, stream(1));
    rt.wait_host(0, seq);
    CHECK_EQ(f.sys.submission(i).words[1], want[i]);
    rt.retire(0, seq, stream(1));
  }
  // The scales still cover the whole pitch, zero past the live columns.
  const std::vector<float>& s1 = rt.layer_scales(1, Shape::GdnIn);
  CHECK(s1.size() == 16800 && s1[1200] != 0.0f && s1[1201] == 0.0f);
  rt.close();
  CHECK_EQ(f.sys.live_bos(), 0u);
}

TEST(runtime_keepalive) {
  Fixture f;
  f.open(64, 1);
  Runtime& rt = *f.rt;
  // Off by default: no queries while idle.
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  CHECK_EQ(f.sys.fw_queries.load(), 0);
  CHECK_EQ(rt.counters().keepalives, 0u);
  CHECK_EQ(strix_npu_set_keepalive(&rt, 3'600'001), -1);
  CHECK_EQ(strix_npu_set_keepalive(&rt, 10), 0);
  CHECK(f.eventually([&] { return rt.counters().keepalives >= 3; }));
  CHECK(f.sys.fw_queries.load() >= 3);
  std::uint64_t c[3] = {0, 0, 0};
  CHECK_EQ(strix_npu_counters(&rt, c, 3), 0);
  CHECK(c[0] >= 3 && c[1] == 0);
  // A chain still runs while the keep-alive is on; off again stops the queries.
  rt.prepare_bank(0, stream(1));
  const std::uint32_t seq = rt.kick(5, Shape::GdnIn, 0, 64, stream(1));
  rt.wait_host(0, seq);
  rt.retire(0, seq, stream(1));
  rt.set_keepalive(std::chrono::milliseconds(0));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  const int seen = f.sys.fw_queries.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  CHECK_EQ(f.sys.fw_queries.load(), seen);
  rt.close();
}

TEST(runtime_row_variants) {
  Fixture f;
  f.provider->available.insert({0, 256});  // GdnIn only
  f.open(600, 1, {{5, Shape::GdnIn}, {5, Shape::QsaIn}});
  Runtime& rt = *f.rt;
  CHECK_EQ(rt.chain_rows(Shape::GdnIn, 600), 608u);
  CHECK_EQ(rt.chain_rows(Shape::GdnIn, 9999), 608u);
  CHECK_EQ(rt.chain_rows(Shape::GdnIn, 0), 608u);
  CHECK_EQ(rt.chain_rows(Shape::GdnIn, 250), 256u);
  CHECK_EQ(rt.chain_rows(Shape::QsaIn, 250), 608u);  // no 256-row QsaIn program
  CHECK_EQ(rt.chain_rows(Shape::GdnIn, 300), 608u);  // no 304-row program
  CHECK_EQ(f.sys.live_ctxs(), 1u);
  const std::uint32_t seq = rt.kick(5, Shape::GdnIn, 0, 250, stream(1));
  rt.wait_host(0, seq);
  // The 256-row program has its own PDI, hence its own context, built on first use.
  CHECK_EQ(f.sys.live_ctxs(), 2u);
  const FakeSubmission sub = f.sys.submission(0);
  CHECK_EQ(sub.ctx, 2u);
  std::uint32_t w[17];
  std::memcpy(w, f.sys.bos[sub.words[7]].host, sizeof(w));
  CHECK_EQ(w[6], std::strlen("lean-gdn_in-256"));
  rt.retire(0, seq, stream(1));
  const std::size_t bos = f.sys.live_bos();
  const std::uint32_t seq2 = rt.kick(5, Shape::GdnIn, 0, 256, stream(1));  // cached
  rt.wait_host(0, seq2);
  CHECK_EQ(f.sys.live_bos(), bos);
  CHECK_EQ(f.sys.submission(1).cmd, sub.cmd);
  rt.retire(0, seq2, stream(1));
  rt.close();

  // At most four row counts get their own program.
  Fixture g;
  g.provider->all = true;
  g.open(2048, 1);
  CHECK_EQ(g.rt->chain_rows(Shape::GdnIn, 100), 112u);
  CHECK_EQ(g.rt->chain_rows(Shape::GdnIn, 300), 304u);
  CHECK_EQ(g.rt->chain_rows(Shape::QsaIn, 700), 704u);
  CHECK_EQ(g.rt->chain_rows(Shape::GdnIn, 1000), 1008u);
  CHECK_EQ(g.rt->chain_rows(Shape::GdnIn, 1100), 2048u);  // a fifth: full rows
  CHECK_EQ(g.rt->chain_rows(Shape::GdnIn, 290), 304u);    // admitted ones stay
  CHECK_EQ(g.rt->chain_rows(Shape::GdnIn, 2000), 2048u);
  g.rt->close();
}

TEST(runtime_watchdog_and_sticky_error) {
  Fixture f;
  f.options.watchdog = std::chrono::milliseconds(20);
  f.open(256, 1);
  Runtime& rt = *f.rt;
  f.sys.hold = true;  // the chain never completes
  const auto t0 = std::chrono::steady_clock::now();
  const std::uint32_t seq = rt.kick(5, Shape::GdnIn, 0, 256, stream(1));
  rt.wait_gpu(0, seq, stream(1));
  CHECK_THROWS(rt.wait_host(0, seq), "ms watchdog");
  const auto took = std::chrono::steady_clock::now() - t0;
  CHECK(took >= std::chrono::milliseconds(20) && took < std::chrono::milliseconds(1000));
  CHECK_EQ(f.done_word(0), seq);  // the GPU wait is released all the same
  CHECK_THROWS(rt.check_error(), "NPU bank 0 ticket 1: the NPU chain did not finish within");
  CHECK_THROWS(rt.retire(0, seq, stream(1)), "watchdog");  // retires, and reports
  CHECK_THROWS(rt.kick(5, Shape::GdnIn, 0, 256, stream(1)), "watchdog");
  CHECK(rt.take_stats()[0].chains == 0);
  CHECK_THROWS(rt.close(), "watchdog");
  CHECK_EQ(f.sys.live_ctxs(), 0u);
  CHECK_EQ(f.sys.live_bos(), 0u);
  CHECK(f.gpu->registered.empty());
}

TEST(runtime_chain_error_state) {
  Fixture f;
  f.open(256, 1);
  f.sys.end_state = ert::kStateError;
  const std::uint32_t seq = f.rt->kick(5, Shape::GdnIn, 0, 256, stream(1));
  CHECK_THROWS(f.rt->wait_host(0, seq), "ERT state 5 at command 2");
  CHECK_EQ(f.done_word(0), seq);
  CHECK_THROWS(f.rt->retire(0, seq, stream(1)), "ERT state 5");
  CHECK_THROWS(f.rt->close(), "ERT state 5");
}

TEST(runtime_close_needs_retirement) {
  Fixture f;
  f.open(256, 1);
  const std::uint32_t seq = f.rt->kick(5, Shape::GdnIn, 0, 256, stream(1));
  f.rt->wait_host(0, seq);
  // Not retired: the arenas must stay (they are left mapped and registered).
  CHECK_THROWS(f.rt->close(), "its readers never retired");
  CHECK_EQ(f.gpu->registered.size(), 4u);
  CHECK_EQ(f.sys.live_ctxs(), 0u);  // the NPU side is gone
}

TEST(runtime_close_releases_pending_waits) {
  Fixture f;
  f.options.watchdog = std::chrono::milliseconds(50);
  f.open(256, 1);
  f.sys.hold = true;  // the chain does not complete
  const std::uint32_t seq = f.rt->kick(5, Shape::GdnIn, 0, 256, stream(1));
  f.rt->retire(0, seq, stream(1));
  CHECK_EQ(f.done_word(0), 0u);
  // close() cancels the chain and reports it; everything is released (the
  // watchdog bounds how long the relay stays in the driver).
  CHECK_THROWS(f.rt->close(), "NPU bank 0 ticket 1: the runtime closed before the chain finished");
  CHECK_EQ(f.sys.live_ctxs(), 0u);
  CHECK_EQ(f.sys.live_bos(), 0u);
  CHECK(f.gpu->registered.empty());
}

void queue_scenario(unsigned depth, std::size_t expect_outstanding) {
  Fixture f;
  f.options.queue = depth;
  f.open(256, 2, {{5, Shape::GdnIn}, {5, Shape::QsaIn}});
  Runtime& rt = *f.rt;
  f.sys.hold = true;
  const std::uint32_t s0 = rt.kick(5, Shape::GdnIn, 0, 256, stream(1));
  const std::uint32_t s1 = rt.kick(5, Shape::QsaIn, 1, 256, stream(1));
  CHECK(f.eventually([&] { return f.sys.submitted() >= 1; }));
  if (depth >= 2) {
    // The second bank's chain reaches the driver while the first is running.
    CHECK(f.eventually([&] { return f.sys.submitted() == 2; }));
  } else {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK_EQ(f.sys.submitted(), 1u);
  }
  CHECK_EQ(f.done_word(0), 0u);
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  f.sys.hold = false;
  const std::uint64_t busy0 = rt.wait_host(0, s0);
  const std::uint64_t busy1 = rt.wait_host(1, s1);
  CHECK(busy0 >= 30'000'000);
  CHECK(f.done_word(0) == s0 && f.done_word(1) == s1);
  CHECK_EQ(f.sys.submitted(), 2u);
  {
    std::lock_guard lock(f.sys.mu);
    CHECK_EQ(f.sys.max_outstanding, expect_outstanding);
  }
  // A chain's NPU time starts when the one before it finished, also when it was
  // queued behind it.
  CHECK(busy1 < 25'000'000);
  const auto stats = rt.take_stats();
  CHECK(stats[0].chains == 1 && stats[1].chains == 1);
  rt.retire(0, s0, stream(1));
  rt.retire(1, s1, stream(1));
  rt.close();
  CHECK_EQ(f.sys.live_bos(), 0u);
}

TEST(runtime_queue_depth_1_is_serial) { queue_scenario(1, 1); }
TEST(runtime_queue_depth_2_queues_ahead) { queue_scenario(2, 2); }

TEST(runtime_open_validation) {
  Fixture f;
  f.open(256, 2);
  CHECK_THROWS(
      Runtime::open(Builder(256), f.gpu, f.sys, f.provider, 1, f.options), "holds no layers");
  Options bad = f.options;
  bad.queue = 5;
  Builder b(256);
  const auto w = weight(1);
  b.add_layer(0, Shape::GdnIn, w.data(), 1);
  CHECK_THROWS(Runtime::open(std::move(b), f.gpu, f.sys, f.provider, 1, bad), "STRIX_NPU_QUEUE must be 1..4");
  f.rt->close();
}

void relay_wait_scenario(bool block) {
  Fixture f;
  f.options.relay_block = block;
  f.open(256, 1);
  f.gpu->hold_events = true;
  const int queries0 = f.gpu->queries.load();
  const std::uint32_t seq = f.rt->kick(5, Shape::GdnIn, 0, 256, stream(1));
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  CHECK_EQ(f.sys.submitted(), 0u);  // nothing runs before the GPU released A
  f.gpu->release_events();
  f.rt->wait_host(0, seq);
  CHECK_EQ(f.sys.submitted(), 1u);
  if (block) {
    // The blocking relay is bounded: no unbounded event_synchronize, a coarse
    // poll under kHostWaitLimit instead.
    CHECK_EQ(f.gpu->synchronizes.load(), 0);
    CHECK(f.gpu->queries.load() - queries0 > 3);
  } else {
    CHECK_EQ(f.gpu->synchronizes.load(), 0);
    CHECK(f.gpu->queries.load() - queries0 > 10);
  }
  f.rt->retire(0, seq, stream(1));
  f.rt->close();
}

TEST(runtime_relay_poll) { relay_wait_scenario(false); }
TEST(runtime_relay_block) { relay_wait_scenario(true); }

TEST(runtime_power_and_priority) {
  {
    Fixture f;
    f.options.power = PowerMode::Turbo;
    f.options.priority = uapi::kQosRealtime;
    f.open(256, 1);
    CHECK(f.sys.power_modes == (std::vector<std::uint8_t>{4}));  // before the first context
    CHECK_EQ(f.sys.ctxs[1].qos.priority, 0x100u);
    f.rt->close();
    CHECK(f.sys.power_modes == (std::vector<std::uint8_t>{4, 0}));  // put back after the contexts
  }
  {
    Fixture f;  // not root: reported, not fatal
    f.options.power = PowerMode::High;
    f.sys.set_state_errno = EACCES;
    f.open(256, 1);
    CHECK(f.sys.power_modes.empty());
    f.rt->close();
  }
  {
    Fixture f;  // already in the requested mode: nothing set, nothing restored
    f.options.power = PowerMode::Default;
    f.open(256, 1);
    f.rt->close();
    CHECK(f.sys.power_modes.empty());
  }
}

TEST(runtime_open_failures_release_everything) {
  {
    Fixture f;  // the full-row program is missing
    Builder b(256);
    const auto w = weight(1);
    b.add_layer(0, Shape::GdnIn, w.data(), 1);
    CHECK_THROWS(Runtime::open(std::move(b), f.gpu, f.sys, f.provider, 1, f.options),
                 "no program for gdn_in/256");
    CHECK_EQ(f.sys.live_bos(), 0u);
    CHECK_EQ(f.sys.live_ctxs(), 0u);
    CHECK(!f.sys.opened && f.gpu->registered.empty());  // programs load before the device opens
    CHECK_EQ(f.gpu->live_events, 0);
  }
  {
    Fixture f;  // memlock too low for the arenas: fails before anything is opened
    f.sys.status = "VmPin:\t0 kB\nCapEff:\t0000000000000000\n";
    f.sys.memlock_soft = f.sys.memlock_hard = 8 << 20;
    CHECK_THROWS(f.open(256, 1), "RLIMIT_MEMLOCK's hard limit is");
    CHECK(!f.sys.opened && f.gpu->registered.empty());
  }
  {
    Fixture f;
    f.options.watchdog = std::chrono::seconds(4);
    CHECK_THROWS(f.open(256, 1), "watchdog must be more than 0");
    Fixture g;
    CHECK_THROWS(g.open(256, 0), "one bank or more");
  }
}

TEST(builder_validation) {
  CHECK_THROWS(Builder(0), "rows_max 0 is not in 1..65536");
  CHECK_THROWS(Builder(65537), "is not in 1..65536");
  Builder b(65536);
  const auto w = weight(2);
  CHECK_THROWS(b.add_layer(0, Shape::GdnIn, w.data(), 0), "gdn_in: 0 output columns, the shape holds 1..16800");
  CHECK_THROWS(b.add_layer(0, Shape::QsaIn, w.data(), 14401), "the shape holds 1..14400");
  b.add_layer(0, Shape::QsaIn, w.data(), 2);
  CHECK_THROWS(b.add_layer(0, Shape::QsaIn, w.data(), 2), "layer 0 qsa_in is already in the builder");
  b.add_layer(0, Shape::GdnIn, w.data(), 2);
  CHECK(b.layers().size() == 2 && b.layers()[0].weight.n_live == 2 && b.layers()[1].weight.codes.size() == 2 * kK);
  CHECK_THROWS(b.set_shift(Shape::GdnIn, 32), "is not in -1..31");
  b.set_shift(Shape::QsaIn, 7);
  CHECK_EQ(b.shift(Shape::QsaIn), 7u);
  // Automatic: 127 x the largest column L1 norm.
  CHECK_EQ(b.shift(Shape::GdnIn), shift_for(127 * b.layers()[1].weight.max_column_l1));
}

TEST(options_from_env) {
  for (const char* v : {"STRIX_NPU_POWER", "STRIX_NPU_PRIORITY", "STRIX_NPU_RELAY", "STRIX_NPU_QUEUE"})
    ::unsetenv(v);
  Options o = Options::from_env();
  // Unset: power mode and priority untouched, polling, one chain at a time.
  CHECK(!o.power && o.priority == 0 && !o.relay_block && o.queue == 1);
  CHECK(o.watchdog == std::chrono::milliseconds(300));
  ::setenv("STRIX_NPU_POWER", "turbo", 1);
  ::setenv("STRIX_NPU_PRIORITY", "realtime", 1);
  ::setenv("STRIX_NPU_RELAY", "block", 1);
  ::setenv("STRIX_NPU_QUEUE", "2", 1);
  o = Options::from_env();
  CHECK(o.power == PowerMode::Turbo && o.priority == 0x100 && o.relay_block && o.queue == 2);
  ::setenv("STRIX_NPU_POWER", "high", 1);
  ::setenv("STRIX_NPU_PRIORITY", "low", 1);
  ::setenv("STRIX_NPU_RELAY", "poll", 1);
  o = Options::from_env();
  CHECK(o.power == PowerMode::High && o.priority == 0x280 && !o.relay_block);
  ::setenv("STRIX_NPU_QUEUE", "9", 1);
  CHECK_THROWS(Options::from_env(), "STRIX_NPU_QUEUE: '9' is not one of 1, 2, 3, 4");
  ::unsetenv("STRIX_NPU_QUEUE");
  ::setenv("STRIX_NPU_POWER", "max", 1);
  CHECK_THROWS(Options::from_env(), "STRIX_NPU_POWER: 'max'");
  ::unsetenv("STRIX_NPU_POWER");
  CHECK(Options::from_env().keepalive.count() == 0);
  ::setenv("STRIX_NPU_KEEPALIVE_MS", "2000", 1);
  CHECK(Options::from_env().keepalive == std::chrono::milliseconds(2000));
  ::setenv("STRIX_NPU_KEEPALIVE_MS", "2s", 1);
  CHECK_THROWS(Options::from_env(), "STRIX_NPU_KEEPALIVE_MS: '2s'");
  ::unsetenv("STRIX_NPU_KEEPALIVE_MS");
  for (const char* v : {"STRIX_NPU_POWER", "STRIX_NPU_PRIORITY", "STRIX_NPU_RELAY", "STRIX_NPU_QUEUE"})
    ::unsetenv(v);
}

// The C ABI up to where it would touch a device. With STRIX_NPU_PROGRAM_DIR
// unset, strix_npu_open fails before it loads HIP or opens the NPU.
TEST(c_api_errors) {
  ::unsetenv("STRIX_NPU_PROGRAM_DIR");
  ::setenv("STRIX_NPU_PROVIDER", "dir", 1);  // never the built-in provider: open would then load HIP
  CHECK(strix_npu_builder_new(0) == nullptr);
  CHECK(std::string(strix_npu_last_error()) == "rows_max 0 is not in 1..65536");
  CHECK_EQ(strix_npu_pitch(0), 16800u);
  CHECK_EQ(strix_npu_pitch(1), 14400u);
  CHECK_EQ(strix_npu_pitch(2), 0u);
  void* b = strix_npu_builder_new(256);
  CHECK(b != nullptr);
  const auto w = weight(2);
  CHECK_EQ(strix_npu_builder_add_layer(b, 0, 7, w.data(), 2), -1);
  CHECK(std::string(strix_npu_last_error()) == "shape id 7: expected 0 (GdnIn) or 1 (QsaIn)");
  CHECK_EQ(strix_npu_builder_add_layer(b, 0, 0, nullptr, 2), -1);
  CHECK(std::string(strix_npu_last_error()) == "null weight");
  CHECK_EQ(strix_npu_builder_add_layer(nullptr, 0, 0, w.data(), 2), -1);
  CHECK_EQ(strix_npu_builder_add_layer(b, 0, 0, w.data(), 2), 0);
  CHECK_EQ(strix_npu_builder_add_layer(b, 0, 0, w.data(), 2), -1);
  CHECK(strix_npu_open(b, "0000:c6:00.0", 1, 5000) == nullptr);  // consumes b
  CHECK(std::string(strix_npu_last_error()).find("watchdog_ms 5000") != std::string::npos);
  b = strix_npu_builder_new(256);
  strix_npu_builder_add_layer(b, 0, 0, w.data(), 2);
  CHECK(strix_npu_open(b, "0000:c6:00.0", 1, 1000) == nullptr);
  CHECK(std::string(strix_npu_last_error()).find("STRIX_NPU_PROGRAM_DIR") != std::string::npos);
  strix_npu_builder_free(strix_npu_builder_new(1));
  strix_npu_builder_free(nullptr);
  CHECK(strix_npu_open(nullptr, "x", 1, 0) == nullptr);
  CHECK(std::string(strix_npu_last_error()) == "null builder or pci");

  std::uint64_t dev = 0;
  void* host = nullptr;
  std::size_t len = 0;
  std::uint32_t seq = 0;
  std::uint64_t out[6];
  CHECK_EQ(strix_npu_arena(nullptr, 0, 0, 0, &dev, &host, &len), -1);
  CHECK(std::string(strix_npu_last_error()) == "null runtime");
  CHECK_EQ(strix_npu_chain_rows(nullptr, 0, 5), 0u);
  CHECK_EQ(strix_npu_prepare_bank(nullptr, 0, nullptr), -1);
  CHECK_EQ(strix_npu_kick(nullptr, 0, 0, 0, 1, nullptr, &seq), -1);
  CHECK_EQ(strix_npu_wait_gpu(nullptr, 0, 1, nullptr), -1);
  CHECK_EQ(strix_npu_retire(nullptr, 0, 1, nullptr), -1);
  CHECK_EQ(strix_npu_wait_host(nullptr, 0, 1, nullptr), -1);
  CHECK_EQ(strix_npu_check_error(nullptr), -1);
  CHECK_EQ(strix_npu_take_stats(nullptr, out), -1);
  CHECK_EQ(strix_npu_close(nullptr), 0);
  ::unsetenv("STRIX_NPU_PROVIDER");
}


// ---- Chain programs: packers, geometry, providers --------------------------------

std::vector<std::int8_t> random_codes(std::size_t n, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<std::int8_t> v(n);
  for (auto& x : v) x = static_cast<std::int8_t>(static_cast<int>(rng() % 255) - 127);
  return v;
}

TEST(chain_pack_b_matches_gemm) {
  const std::size_t n_live = 1200 + 777;  // panel 1 partly live
  const auto codes = random_codes(n_live * kK, 3);
  gemm::Shape s;
  s.rows = 16;
  for (std::size_t panel = 0; panel < 2; ++panel) {
    std::vector<std::int8_t> b(kK * 1200, 0);  // b[kk * 1200 + n]
    for (std::size_t n = 0; n < 1200 && panel * 1200 + n < n_live; ++n)
      for (std::size_t kk = 0; kk < kK; ++kk) b[kk * 1200 + n] = codes[(panel * 1200 + n) * kK + kk];
    std::vector<std::uint8_t> want(s.b_bytes()), got(kChainPanelBytes, 0xEE);
    gemm::pack_b(s, b.data(), want.data());
    pack_chain_panel(codes.data(), n_live, panel, got.data());
    CHECK(want == got);
  }
  CHECK_EQ(kChainPanelBytes, kChainBPanelBytes);
  // The documented byte formula (pack.h), spot-checked.
  std::vector<std::uint8_t> p1(kChainPanelBytes);
  pack_chain_panel(codes.data(), n_live, 0, p1.data());
  std::mt19937 rng(5);
  bool ok = true;
  for (int t = 0; t < 20000; ++t) {
    const std::size_t k = rng() % kK, n = rng() % 1200;
    const std::size_t ct = n / 80, col = (ct + 1) / 2, first = col ? 2 * col - 1 : 0, count = col ? 2 : 1;
    const std::size_t off = first * 204800 + ((k / 64) * count + (ct - first)) * 5120 +
                            ((((n % 80) / 16) * 8 + (k % 64) / 8) * 2 + (n % 16) / 8) * 64 + (k % 8) * 8 + n % 8;
    ok &= static_cast<std::int8_t>(p1[off]) == codes[n * kK + k];
  }
  CHECK(ok);
  // A layer: quantize once, panels, scales per column.
  const auto w = weight(1300);
  const QuantizedWeight q = quantize_weight(w.data(), 1300);
  const auto chain = pack_chain_layer(q, 14);
  CHECK(chain.size() == 14 && chain[13].size() == kChainPanelBytes);
  CHECK(std::all_of(chain[2].begin(), chain[2].end(), [](std::uint8_t v) { return v == 0; }));
  const auto sc = column_scales(q, 16800);
  CHECK(sc.size() == 16800 && sc[1299] > 0 && sc[1300] == 0.0f);
  CHECK(sc[7] == q.scales[7]);
  std::uint64_t l1 = 0;
  for (std::size_t r = 0; r < 1300; ++r) {
    std::uint64_t sum = 0;
    for (std::size_t k = 0; k < kK; ++k) sum += static_cast<std::uint64_t>(std::abs(q.codes[r * kK + k]));
    l1 = std::max(l1, sum);
  }
  CHECK_EQ(q.max_column_l1, l1);
  CHECK_THROWS(pack_chain_layer(q, 1), "live columns outside");
}

TEST(chain_pack_a_matches_gemm) {
  for (std::uint32_t rows : {16u, 208u, 512u, 1040u}) {
    gemm::Shape s;
    s.rows = rows;
    CHECK_EQ(chain_steps(rows), s.steps());
    CHECK_EQ(chain_a_bytes(rows), s.a_bytes());
    const auto a = random_codes(std::size_t{rows} * kK, rows);
    std::vector<std::uint8_t> want(s.a_bytes()), got(s.a_bytes(), 0xEE);
    gemm::pack_a(s, a.data(), want.data());
    pack_chain_a(a.data(), rows, got.data());
    CHECK(want == got);
  }
  CHECK_EQ(chain_steps(8192), 1742u);
  // Offsets are distinct and inside.
  std::set<std::uint64_t> seen;
  bool inside = true;
  for (std::uint32_t r = 0; r < 208; ++r)
    for (std::uint32_t k = 0; k < kK; k += 3) {
      const std::uint64_t o = chain_a_offset(208, r, k);
      inside &= o < chain_a_bytes(208);
      seen.insert(o);
    }
  CHECK(inside && seen.size() == 208u * ((kK + 2) / 3));
  CHECK_THROWS(pack_chain_a(nullptr, 24, nullptr), "multiple of 16");
  for (std::uint64_t m : {0ull, 32767ull, 32768ull, 41290240ull, 1ull << 45}) CHECK_EQ(shift_for(m), gemm::shift_for(m));
}

TEST(chain_epilogue) {
  const std::int16_t c16[6] = {1, -2, 300, 32767, -32768, 0};
  const float a[2] = {0.5f, 3.0f}, b[3] = {1.0f, 0.25f, 2.0f};
  std::uint16_t out[6];
  chain_epilogue(c16, 2, 3, 3, 4, a, b, out);
  auto val = [](std::uint16_t h) { return bf16_to_f32(h); };
  CHECK(val(out[0]) == 8.0f && val(out[1]) == -4.0f && val(out[2]) == 4800.0f);
  CHECK(val(out[3]) == bf16_to_f32(f32_to_bf16_rne(32767.0f * 16 * 3)) && val(out[4]) == -32768.0f * 16 * 3 * 0.25f);
  CHECK(out[5] == 0);
  CHECK(f32_to_bf16_rne(1.0f + 1.0f / 256) == 0x3F80 && f32_to_bf16_rne(1.0f + 3.0f / 256) == 0x3F82);
}

TEST(chain_geometry_and_validation) {
  Program p = program_geometry(Shape::GdnIn, 8192, 6);
  CHECK(p.kind == ProgramKind::Chain && p.row_granularity == 16 && p.panel_n == 1200 && p.panels == 14 && p.pitch == 16800);
  CHECK(p.c_type == CType::Int16 && p.shift == 6 && p.lean_after_load);
  CHECK_EQ(p.a_bytes, 1742ull * 12288);
  CHECK_EQ(p.b_bytes, 3072000u);
  CHECK_EQ(p.c_bytes, 8192ull * 16800 * 2);
  CHECK_EQ(p.c_span, (8191ull * 16800 + 1200) * 2);
  CHECK(p.c_offset.size() == 14 && p.c_offset[13] == 13 * 2400);
  CHECK_EQ(p.c_offset[13] + p.c_span, p.c_bytes);
  CHECK(program_geometry(Shape::QsaIn, 16, 0).pitch == 14400);
  p.pdi = {1};
  p.streams = {{2}};
  validate_program(p, Shape::GdnIn, 8192);  // full normal streams, no recovery: fine
  p.streams_lean = true;
  CHECK_THROWS(validate_program(p, Shape::GdnIn, 8192), "lean normal streams need full recovery");
  p.recovery = {{3}};
  validate_program(p, Shape::GdnIn, 8192);
  Program q = p;
  q.a_bytes = 8192ull * 2880;
  CHECK_THROWS(validate_program(q, Shape::GdnIn, 8192), "chain_steps(rows, k) * 12288");
  q = p, q.c_type = static_cast<CType>(0);
  CHECK_THROWS(validate_program(q, Shape::GdnIn, 8192), "not a chain program");
  q = p, q.c_offset[3] += 2;
  CHECK_THROWS(validate_program(q, Shape::GdnIn, 8192), "panel * panel_n * 2");
  q = p, q.shift = 32;
  CHECK_THROWS(validate_program(q, Shape::GdnIn, 8192), "shift must be 0..31");
  q = p, q.recovery = {{1}, {2}};
  CHECK_THROWS(validate_program(q, Shape::GdnIn, 8192), "one recovery stream");
  CHECK_THROWS(validate_program(p, Shape::GdnIn, 8208), "row count mismatch");
  Program w = program_geometry(Shape::GdnIn, 256);
  w.pdi = {1};
  w.streams = {{1}};
  // The recovery stream of a program without one is its normal stream.
  CHECK(&w.recovery_stream(3) == &w.streams[0] && &p.recovery_stream(5) == &p.recovery[0]);
}

TEST(dir_provider_chain) {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("strix-npu-chain-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  // A program at 208 rows with both streams.
  write_file(dir / "gdn_in/208/pdi.bin", "P208");
  write_file(dir / "gdn_in/208/txn.bin", "FULL");
  write_file(dir / "gdn_in/208/txn_lean.bin", "LEAN");
  write_file(dir / "gdn_in/208/program.txt", "kind = chain\nshift = 5\n");
  auto provider = make_dir_provider(dir.string());
  CHECK_EQ(provider->padded_rows(Shape::GdnIn, 200), 208u);  // 16-row groups
  CHECK_EQ(provider->padded_rows(Shape::QsaIn, 250), 256u);
  Program p = provider->load(Shape::GdnIn, 208);
  CHECK(p.kind == ProgramKind::Chain && p.shift == 5 && p.c_type == CType::Int16 && p.pitch == 16800);
  CHECK(p.streams_lean && p.lean_after_load && p.streams[0] == bytes_of("LEAN") && p.recovery[0] == bytes_of("FULL"));
  CHECK_EQ(p.a_bytes, chain_a_bytes(208));
  // stream=full runs txn.bin always; lean_after_load=0.
  write_file(dir / "gdn_in/208/program.txt", "kind=chain\nstream=full\n");
  p = provider->load(Shape::GdnIn, 208);
  CHECK(!p.streams_lean && p.recovery.empty() && p.streams[0] == bytes_of("FULL"));
  write_file(dir / "gdn_in/208/program.txt", "kind=chain\nlean_after_load=0\n");
  p = provider->load(Shape::GdnIn, 208);
  CHECK(p.streams_lean && !p.lean_after_load);
  // Per-panel lean streams; a missing one is named.
  fs::remove(dir / "gdn_in/208/txn_lean.bin");
  for (int i = 0; i < 13; ++i) write_file(dir / "gdn_in/208" / ("txn_lean." + std::to_string(i) + ".bin"), "L");
  write_file(dir / "gdn_in/208/program.txt", "kind=chain\nstream=lean\n");
  CHECK_THROWS(provider->load(Shape::GdnIn, 208), "txn_lean.13.bin");
  write_file(dir / "gdn_in/208/txn_lean.13.bin", "L");
  CHECK(provider->load(Shape::GdnIn, 208).streams.size() == 14);
  // Without a manifest: lean when txn_lean.bin exists, else full; the
  // geometry is the shape's.
  write_file(dir / "qsa_in/256/pdi.bin", "P");
  write_file(dir / "qsa_in/256/txn.bin", "F");
  Program w = provider->load(Shape::QsaIn, 256);
  CHECK(!w.streams_lean && w.streams[0] == bytes_of("F") && w.pitch == 14400);
  write_file(dir / "qsa_in/256/txn_lean.bin", "L");
  w = provider->load(Shape::QsaIn, 256);
  CHECK(w.streams_lean && w.lean_after_load && w.streams[0] == bytes_of("L") && w.recovery[0] == bytes_of("F"));
  write_file(dir / "qsa_in/256/program.txt", "a_bytes=737280\n");
  CHECK_THROWS(provider->load(Shape::QsaIn, 256), "a_bytes is not chain_steps");
  write_file(dir / "qsa_in/256/program.txt", "kind=fast\n");
  CHECK_THROWS(provider->load(Shape::QsaIn, 256), "only kind=chain");
  write_file(dir / "qsa_in/256/program.txt", "c_type=int16\n");
  CHECK_THROWS(provider->load(Shape::QsaIn, 256), "unknown key");
  fs::remove_all(dir);
}

std::string elf_dir() {
  if (const char* e = std::getenv("STRIX_NPU_CHAIN_ELF_DIR")) return e;
  return STRIX_NPU_CHAIN_ELF_DIR;
}

TEST(builtin_provider) {
  std::string source;
  const bool have = builtin_available(&source);
  if (!have) {
    std::printf("  skip: no chain ELFs embedded or in STRIX_NPU_CHAIN_ELF_DIR\n");
    CHECK_THROWS(make_builtin_provider(), "no core ELFs");
    return;
  }
  std::printf("  ELFs: %s\n", source.c_str());
  auto provider = make_builtin_provider();
  CHECK(provider->has(Shape::GdnIn, 16) && provider->has(Shape::QsaIn, 8192) && !provider->has(Shape::GdnIn, 24));
  CHECK_EQ(provider->padded_rows(Shape::GdnIn, 100), 112u);
  Program p = provider->load(Shape::GdnIn, 256);
  CHECK(p.kind == ProgramKind::Chain && p.streams_lean && p.lean_after_load && p.num_tiles == 32);
  CHECK(p.streams.size() == 1 && p.recovery.size() == 1 && p.recovery[0].size() > p.streams[0].size());
  CHECK_EQ(p.shift, 0u);
  provider->request_shift(Shape::GdnIn, 9);
  Program p9 = provider->load(Shape::GdnIn, 256);
  // Shift and row count live in the per-command transaction stream so one PDI
  // (one hardware context) serves every shape, shift, and row count.
  CHECK(p9.shift == 9 && p9.pdi == p.pdi && p9.streams[0] != p.streams[0]);
  Program p16 = provider->load(Shape::GdnIn, 16);
  Program p4096 = provider->load(Shape::GdnIn, 4096);
  CHECK(p16.pdi == p.pdi && p4096.pdi == p.pdi && p16.streams[0] != p4096.streams[0]);
  Program q = provider->load(Shape::QsaIn, 256);  // same PDI as GdnIn: one context for both
  CHECK(q.pitch == 14400 && q.pdi == p.pdi && q.streams[0] != p.streams[0]);
  CHECK(provider->shared_pdi());
  CHECK_THROWS(provider->request_shift(Shape::QsaIn, 40), "outside 0..31");
  // The same bytes as building it directly.
  if (!elf_dir().empty()) {
    gemm::Shape s;
    s.rows = 256, s.pitch = 16800, s.shift = 9;
    const aie::Program direct = gemm::build_program(s, gemm::load_elfs(elf_dir()));
    CHECK(direct.pdi == p9.pdi && direct.txn_lean == p9.streams[0] && direct.txn_full == p9.recovery[0]);
  }
}

// ---- The runtime with chain programs ---------------------------------------------

TEST(runtime_chain_programs) {
  Fixture f;
  f.provider->all = true;
  Builder b(200);
  const auto w = weight(3), wg = weight(16800);  // the GdnIn layer has every panel live
  b.add_layer(5, Shape::GdnIn, wg.data(), 16800);
  b.add_layer(5, Shape::QsaIn, w.data(), 3);
  b.set_shift(Shape::QsaIn, 4);
  const std::uint32_t auto_shift = b.shift(Shape::GdnIn);
  f.rt = Runtime::open(std::move(b), f.gpu, f.sys, f.provider, 1, f.options);
  Runtime& rt = *f.rt;
  CHECK(f.provider->shift[0] == auto_shift && f.provider->shift[1] == 4);
  // 200 rows: 208-row programs; arenas sized from them.
  CHECK_EQ(rt.chain_rows(Shape::GdnIn, 200), 208u);
  CHECK_EQ(rt.a_arena(0).len, chain_a_bytes(208));
  CHECK_EQ(rt.c_arena(0, Shape::GdnIn).len, 208u * 16800 * 2);
  CHECK_EQ(rt.c_arena(0, Shape::QsaIn).len, 208u * 14400 * 2);
  const Program info = rt.program_info(Shape::QsaIn, 150);  // a 160-row variant
  CHECK(info.kind == ProgramKind::Chain && info.rows == 160 && info.shift == 4 && info.pdi.empty() && info.streams.empty());
  CHECK(rt.program_info(Shape::GdnIn, 200).shift == auto_shift);
  const std::vector<float>& sc = rt.layer_scales(5, Shape::GdnIn);
  CHECK(sc.size() == 16800 && sc[2] > 0 && sc[16799] > 0);
  CHECK_THROWS(rt.layer_scales(6, Shape::GdnIn), "is not resident");
  // A chain of 14 lean commands against chain B panels.
  const std::uint32_t seq = rt.kick(5, Shape::GdnIn, 0, 200, stream(1));
  rt.wait_host(0, seq);
  const FakeSubmission sub = f.sys.submission(0);
  CHECK_EQ(sub.words[1], 14u);
  std::uint32_t cw[17];
  std::memcpy(cw, f.sys.bos[sub.words[7]].host, sizeof(cw));
  CHECK_EQ(cw[6], std::strlen("lean-gdn_in-208"));
  const auto packed = pack_chain_layer(quantize_weight(wg.data(), 16800), 14);
  const std::uint64_t b0 = cw[9] | (std::uint64_t{cw[10]} << 32);
  CHECK(std::memcmp(reinterpret_cast<const void*>(b0), packed[0].data(), kChainPanelBytes) == 0);
  std::memcpy(cw, f.sys.bos[sub.words[7 + 2 * 13]].host, sizeof(cw));
  const std::uint64_t c13 = cw[11] | (std::uint64_t{cw[12]} << 32);
  CHECK_EQ(c13, reinterpret_cast<std::uint64_t>(rt.c_arena(0, Shape::GdnIn).host) + 13 * 2400);
  rt.retire(0, seq, stream(1));
  rt.close();
  CHECK_EQ(f.sys.live_bos(), 0u);
}

// Stream size of the first command of submission `i`.
std::uint32_t first_stream_bytes(FakeSys& sys, std::size_t i) {
  const FakeSubmission sub = sys.submission(i);
  std::uint32_t cw[17];
  std::lock_guard lock(sys.mu);
  std::memcpy(cw, sys.bos[sub.words[7]].host, sizeof(cw));
  return cw[6];
}

TEST(runtime_lean_recovery) {
  Fixture f;
  f.provider->all = true;
  f.open(256, 1);
  Runtime& rt = *f.rt;
  const std::uint32_t lean = std::strlen("lean-gdn_in-256"), full = std::strlen("full-gdn_in-256!");
  std::uint32_t seq = rt.kick(5, Shape::GdnIn, 0, 256, stream(1));
  rt.wait_host(0, seq);
  CHECK_EQ(first_stream_bytes(f.sys, 0), lean);  // lean right after the PDI
  rt.retire(0, seq, stream(1));
  rt.clear_error();  // nothing to clear
  {
    std::lock_guard lock(f.sys.mu);
    f.sys.error_at.insert(1);
  }
  seq = rt.kick(5, Shape::GdnIn, 0, 256, stream(1));
  CHECK_THROWS(rt.wait_host(0, seq), "ERT state 5");
  CHECK_THROWS(rt.retire(0, seq, stream(1)), "ERT state 5");
  CHECK_THROWS(rt.kick(5, Shape::GdnIn, 0, 256, stream(1)), "ERT state 5");  // sticky
  auto stats = rt.take_stats();
  CHECK_EQ(stats[0].chains, 1u);
  rt.clear_error();
  rt.check_error();
  // The chain after the failure runs the full streams, the next ones lean again.
  seq = rt.kick(5, Shape::GdnIn, 0, 256, stream(1));
  rt.wait_host(0, seq);
  CHECK_EQ(first_stream_bytes(f.sys, 2), full);
  rt.retire(0, seq, stream(1));
  seq = rt.kick(5, Shape::GdnIn, 0, 256, stream(1));
  rt.wait_host(0, seq);
  CHECK_EQ(first_stream_bytes(f.sys, 3), lean);
  rt.retire(0, seq, stream(1));
  // A failed recovery chain leaves the context dirty: the next one is full again.
  {
    std::lock_guard lock(f.sys.mu);
    f.sys.error_at.insert(4);
    f.sys.error_at.insert(5);
  }
  seq = rt.kick(5, Shape::GdnIn, 0, 256, stream(1));
  CHECK_THROWS(rt.wait_host(0, seq), "state 5");
  CHECK_THROWS(rt.retire(0, seq, stream(1)), "state 5");
  rt.clear_error();
  seq = rt.kick(5, Shape::GdnIn, 0, 256, stream(1));
  CHECK_THROWS(rt.wait_host(0, seq), "state 5");
  CHECK_EQ(first_stream_bytes(f.sys, 5), full);
  CHECK_THROWS(rt.retire(0, seq, stream(1)), "state 5");
  rt.clear_error();
  seq = rt.kick(5, Shape::GdnIn, 0, 256, stream(1));
  rt.wait_host(0, seq);
  CHECK_EQ(first_stream_bytes(f.sys, 6), full);
  rt.retire(0, seq, stream(1));
  stats = rt.take_stats();
  CHECK_EQ(stats[0].chains, 3u);
  rt.close();
  CHECK_EQ(f.sys.live_bos(), 0u);

  // A watchdog timeout cannot be cleared.
  Fixture g;
  g.options.watchdog = std::chrono::milliseconds(20);
  g.provider->all = true;
  g.open(256, 1);
  g.sys.hold = true;
  seq = g.rt->kick(5, Shape::GdnIn, 0, 256, stream(1));
  CHECK_THROWS(g.rt->wait_host(0, seq), "watchdog");
  CHECK_THROWS(g.rt->clear_error(), "reopen the runtime");
  CHECK_THROWS(g.rt->retire(0, seq, stream(1)), "watchdog");
  g.sys.hold = false;
  CHECK_THROWS(g.rt->close(), "watchdog");

  // A program whose lean stream is not valid after the PDI: the first chain runs full.
  Fixture h;
  h.provider->all = true;
  h.provider->lean_after_load = false;
  h.open(256, 1);
  seq = h.rt->kick(5, Shape::GdnIn, 0, 256, stream(1));
  h.rt->wait_host(0, seq);
  CHECK_EQ(first_stream_bytes(h.sys, 0), full);
  h.rt->retire(0, seq, stream(1));
  seq = h.rt->kick(5, Shape::GdnIn, 0, 256, stream(1));
  h.rt->wait_host(0, seq);
  CHECK_EQ(first_stream_bytes(h.sys, 1), lean);
  h.rt->retire(0, seq, stream(1));
  h.rt->close();
}

TEST(builder_rejects_wide_layers) {
  Builder b(256);
  const auto w = weight(16801);
  CHECK_THROWS(b.add_layer(0, Shape::GdnIn, w.data(), 16801), "the shape holds 1..16800");
  CHECK_THROWS(b.add_layer(0, Shape::QsaIn, w.data(), 14401), "the shape holds 1..14400");
  b.add_layer(0, Shape::GdnIn, w.data(), 16800);
  CHECK_THROWS(b.add_layer(0, Shape::GdnIn, w.data(), 3), "already in the builder");
}

TEST(c_api_v2) {
  CHECK_EQ(strix_npu_abi_version(), 3u);
  struct strix_npu_program_info info{};
  CHECK_EQ(strix_npu_geometry(1, 0, 8192, 7, &info), -1);
  CHECK(std::string(strix_npu_last_error()).find("struct_size 0") != std::string::npos);
  info.struct_size = sizeof(info);
  CHECK_EQ(strix_npu_geometry(1, 0, 8192, 7, &info), 0);
  CHECK(info.struct_size == 88 && info.kind == 1 && info.rows == 8192 && info.row_granularity == 16 && info.k == 2560);
  CHECK(info.panel_n == 1200 && info.panels == 14 && info.pitch == 16800 && info.c_type == 1 && info.shift == 7);
  CHECK(info.a_scaled == 0 && info.lean == 1 && info.a_bytes == 1742ull * 12288 && info.b_bytes == 3072000);
  CHECK(info.c_bytes == 8192ull * 16800 * 2 && info.c_span == (8191ull * 16800 + 1200) * 2 && info.c_panel_stride == 2400);
  CHECK_EQ(strix_npu_geometry(1, 1, 512, 0, &info), 0);
  CHECK(info.kind == 1 && info.pitch == 14400 && info.panels == 12 && info.a_bytes == chain_a_bytes(512));
  CHECK_EQ(strix_npu_geometry(1, 0, 500, 0, &info), -1);
  CHECK(std::string(strix_npu_last_error()).find("multiple of 16") != std::string::npos);
  CHECK_EQ(strix_npu_geometry(1, 0, 8, 0, &info), -1);
  CHECK_EQ(strix_npu_geometry(0, 0, 16, 0, &info), -1);
  CHECK(std::string(strix_npu_last_error()).find("program kind 0") != std::string::npos);
  CHECK_EQ(strix_npu_geometry(1, 0, 256, 32, &info), -1);
  CHECK_EQ(strix_npu_program_info(nullptr, 0, 16, &info), -1);
  CHECK(std::string(strix_npu_last_error()) == "null runtime");
  float sc[4];
  CHECK_EQ(strix_npu_layer_scales(nullptr, 0, 0, sc, 4), -1);
  CHECK_EQ(strix_npu_clear_error(nullptr), -1);
  void* b = strix_npu_builder_new(256);
  CHECK_EQ(strix_npu_builder_set_shift(b, 0, 9), 0);
  CHECK_EQ(strix_npu_builder_set_shift(b, 0, -1), 0);
  CHECK_EQ(strix_npu_builder_set_shift(b, 0, 32), -1);
  CHECK_EQ(strix_npu_builder_set_shift(b, 3, 1), -1);
  CHECK_EQ(strix_npu_builder_set_shift(nullptr, 0, 1), -1);
  strix_npu_builder_free(b);
  // The reference A packer is pack_chain_a.
  const auto a = random_codes(48 * kK, 9);
  std::vector<std::uint8_t> got(chain_a_bytes(48)), want(chain_a_bytes(48));
  CHECK_EQ(strix_npu_ref_pack_a(1, 48, a.data(), got.data(), got.size()), 0);
  pack_chain_a(a.data(), 48, want.data());
  CHECK(got == want);
  CHECK_EQ(strix_npu_ref_pack_a(0, 48, a.data(), got.data(), got.size()), -1);
  CHECK_EQ(strix_npu_ref_pack_a(1, 40, a.data(), got.data(), got.size()), -1);
  CHECK_EQ(strix_npu_ref_pack_a(1, 48, a.data(), got.data(), got.size() - 1), -1);
  const std::int16_t c16[2] = {3, -5};
  const float as[1] = {2.0f}, bs[2] = {1.0f, 0.5f};
  std::uint16_t out[2];
  CHECK_EQ(strix_npu_ref_epilogue(c16, 1, 2, 2, 1, as, bs, out), 0);
  CHECK(bf16_to_f32(out[0]) == 12.0f && bf16_to_f32(out[1]) == -10.0f);
  CHECK_EQ(strix_npu_ref_epilogue(c16, 1, 2, 3, 1, as, bs, out), -1);
}

// ---- Stage 3B Component 1: reusable Command/Chain & grouped MoE ------------------

TEST(command_and_chain_update) {
  FakeSys sys;
  {
    Device dev(sys);
    dev.map_heap();
    Bo s0 = dev.dev_bo(std::vector<std::uint8_t>(64, 1));
    Bo s1 = dev.dev_bo(std::vector<std::uint8_t>(128, 2));
    Bo a0 = dev.shmem_bo(8192);
    Bo a1 = dev.shmem_bo(8192);
    Bo empty;

    Command c0(dev), c1(dev);
    Chain ch(dev);
    const std::size_t bos_after_alloc = sys.live_bos();
    const std::uint32_t c0_handle = c0.bo().handle();
    const std::uint32_t ch_handle = ch.bo().handle();

    // Validation errors leave BO count untouched.
    const ArgRef bad_off[1] = {{&a0, 8193}};
    CHECK_THROWS(c0.update(s0, bad_off), "outside its BO");
    const ArgRef bad_null[1] = {{nullptr, 0}};
    CHECK_THROWS(c0.update(s0, bad_null), "empty");
    const ArgRef bad_empty[1] = {{&empty, 0}};
    CHECK_THROWS(c0.update(s0, bad_empty), "empty");
    CHECK_THROWS(c0.update(empty, {}), "stream BO is empty");
    const ArgRef six[6] = {{&a0, 0}, {&a0, 0}, {&a0, 0}, {&a0, 0}, {&a0, 0}, {&a0, 0}};
    CHECK_THROWS(c0.update(s0, six), "at most five");
    CHECK_THROWS(ch.update({}), "1..36");
    std::vector<const Command*> too_many(kMaxChainCommands + 1, &c0);
    CHECK_THROWS(ch.update(too_many), "1..36");
    const Command* null_cmd[1] = {nullptr};
    CHECK_THROWS(ch.update(null_cmd), "null or empty command");

    // First in-place update: 2 commands.
    const ArgRef args0[3] = {{&a0, 0}, {&a1, 1024}, {&a0, 4096}};
    const ArgRef args1[2] = {{&a1, 0}, {&a0, 2048}};
    c0.update(s0, args0);
    c1.update(s1, args1);
    const Command* list2[2] = {&c0, &c1};
    ch.update(list2);
    CHECK_EQ(sys.live_bos(), bos_after_alloc);  // zero new BOs
    CHECK_EQ(c0.bo().handle(), c0_handle);
    CHECK_EQ(ch.bo().handle(), ch_handle);
    CHECK_EQ(ch.size(), 2u);
    CHECK(c0.handles() == (std::vector<std::uint32_t>{s0.handle(), a0.handle(), a1.handle(), a0.handle()}));
    CHECK(ch.handles() == (std::vector<std::uint32_t>{s0.handle(), a0.handle(), a1.handle(), s1.handle()}));
    {
      const StartCuWords w = c0.words();
      CHECK_EQ(w[4], static_cast<std::uint32_t>(s0.xdna_addr()));
      CHECK_EQ(w[6], 64u);
      const std::uint64_t arg1 = w[9] | (std::uint64_t{w[10]} << 32);
      CHECK_EQ(arg1, a1.dev_addr() + 1024);
    }

    // Second in-place update: shrink chain to 1 command with different stream & args.
    const ArgRef args0_new[1] = {{&a1, 512}};
    c0.update(s1, args0_new);
    const Command* list1[1] = {&c0};
    ch.update(list1);
    CHECK_EQ(sys.live_bos(), bos_after_alloc);
    CHECK_EQ(ch.size(), 1u);
    CHECK(c0.handles() == (std::vector<std::uint32_t>{s1.handle(), a1.handle()}));
    CHECK(ch.handles() == (std::vector<std::uint32_t>{s1.handle(), a1.handle()}));
    {
      const StartCuWords w = c0.words();
      CHECK_EQ(w[4], static_cast<std::uint32_t>(s1.xdna_addr()));
      CHECK_EQ(w[6], 128u);
      const std::uint64_t arg0 = w[7] | (std::uint64_t{w[8]} << 32);
      const std::uint64_t arg1 = w[9] | (std::uint64_t{w[10]} << 32);
      CHECK_EQ(arg0, a1.dev_addr() + 512);
      CHECK_EQ(arg1, 0u);  // stale arg cleared
      const auto cw = ch.words();
      CHECK_EQ(cw.size(), 9u);
      CHECK_EQ(cw[1], 1u);
      CHECK_EQ(cw[7], c0.bo().handle());
    }
  }
  CHECK_EQ(sys.live_bos(), 0u);
}

TEST(builder_moe_validation) {
  Builder b(256);
  const auto w1024 = weight(1024);
  const auto w2048 = weight(2048);
  CHECK_THROWS(b.add_moe_expert(0, 0, w1024.data(), 0), "1..16800");
  CHECK_THROWS(b.add_moe_expert(0, 0, w1024.data(), 16801), "1..16800");
  b.add_moe_expert(0, 0, w1024.data(), 1024);
  CHECK_THROWS(b.add_moe_expert(0, 0, w1024.data(), 1024), "already in the builder");
  CHECK_THROWS(b.add_moe_expert(0, 1, w2048.data(), 2048), "differs from group's 1024");
  // i8 expert in same group must also match n_live and be unique.
  const auto codes = random_codes(1024 * kK, 42);
  const std::vector<float> scales(1024, 0.25f);
  CHECK_THROWS(b.add_moe_expert_i8(0, 0, codes.data(), scales.data(), 1024), "already in the builder");
  CHECK_THROWS(b.add_moe_expert_i8(0, 1, codes.data(), scales.data(), 512), "differs from group's 1024");
  b.add_moe_expert_i8(0, 1, codes.data(), scales.data(), 1024);
  // Another group can have a different n_live.
  b.add_moe_expert(1, 0, w2048.data(), 2048);
  CHECK_EQ(b.moe_experts().size(), 3u);

  CHECK_THROWS(b.set_moe_shift(-2), "not in -1..31");
  CHECK_THROWS(b.set_moe_shift(32), "not in -1..31");
  std::uint64_t max_l1 = 0;
  for (const auto& e : b.moe_experts()) max_l1 = std::max(max_l1, e.weight.max_column_l1);
  CHECK_EQ(b.moe_shift(), shift_for(127 * max_l1));
  b.set_moe_shift(8);
  CHECK_EQ(b.moe_shift(), 8u);
  b.set_moe_shift(-1);
  CHECK_EQ(b.moe_shift(), shift_for(127 * max_l1));

  b.set_moe_arenas(4u << 20, 8u << 20);
  CHECK_EQ(b.moe_min_a_bytes(), 4u << 20);
  CHECK_EQ(b.moe_min_c_bytes(), 8u << 20);

  // Non-contiguous expert indices are rejected at Runtime::open.
  Fixture f;
  f.provider->all = true;
  Builder bad(64);
  bad.add_moe_expert(0, 0, w1024.data(), 1024);
  bad.add_moe_expert(0, 2, w1024.data(), 1024);
  CHECK_THROWS(Runtime::open(std::move(bad), f.gpu, f.sys, f.provider, 1, f.options),
               "experts must be contiguous 0..1");
}

TEST(runtime_moe_only_and_grouped_kick) {
  // MoE-only runtime (no dense layers): contexts_[0] and c_arena[0] still exist,
  // set_moe_arenas sizes them, and multi-chunk (>36 cmds) kick_grouped works.
  Fixture f;
  f.provider->all = true;
  Builder b(64);
  const std::size_t E = 4;
  const std::size_t n_live = 2048;  // 2 panels, pitch = 2400
  const auto w0 = weight(n_live);
  std::vector<std::int8_t> codes_e1 = random_codes(n_live * kK, 101);
  std::vector<float> scales_e1(n_live, 0.5f);
  // Add out of order to verify sorting by expert index.
  b.add_moe_expert(7, 2, w0.data(), n_live);
  b.add_moe_expert(7, 0, w0.data(), n_live);
  b.add_moe_expert(7, 3, w0.data(), n_live);
  b.add_moe_expert_i8(7, 1, codes_e1.data(), scales_e1.data(), n_live);
  b.set_moe_shift(6);
  // Ensure arenas are big enough for 50 items of 16 rows each.
  const std::uint64_t a_item = chain_a_bytes(16);
  const std::uint64_t c_item = 16ull * 2400 * 2;
  const std::size_t min_a = 60 * a_item;
  const std::size_t min_c = 60 * c_item;
  b.set_moe_arenas(min_a, min_c);

  f.rt = Runtime::open(std::move(b), f.gpu, f.sys, f.provider, 1, f.options);
  Runtime& rt = *f.rt;

  CHECK_EQ(f.sys.live_ctxs(), 1u);
  CHECK(rt.a_arena(0).len >= min_a);
  CHECK(rt.c_arena(0, Shape::GdnIn).len >= min_c);
  CHECK_EQ(rt.moe_experts(7), E);
  CHECK_EQ(rt.moe_panels(7), 2u);
  CHECK_EQ(rt.moe_pitch(7), 2400u);
  CHECK_EQ(rt.moe_shift(), 6u);
  CHECK_EQ(rt.moe_pinned_bytes(), E * 2u * kChainPanelBytes);
  CHECK_THROWS(rt.moe_experts(99), "not resident");

  const std::vector<float>& sc = rt.moe_scales(7);
  CHECK_EQ(sc.size(), E * 2400u);
  CHECK(sc[0] > 0.0f && sc[n_live - 1] > 0.0f && sc[n_live] == 0.0f && sc[2399] == 0.0f);
  CHECK(sc[2400 + 0] == 0.5f && sc[2400 + n_live - 1] == 0.5f && sc[2400 + n_live] == 0.0f);

  // Verify the single contiguous SHMEM BO holds all E * panels packed bytes.
  std::size_t moe_bos = 0;
  const std::uint8_t* moe_bo_host = nullptr;
  for (const auto& [h, bo] : f.sys.bos) {
    if (bo.type == AMDXDNA_BO_SHMEM && !bo.userptr && bo.size == E * 2u * kChainPanelBytes) {
      ++moe_bos;
      moe_bo_host = bo.host;
    }
  }
  CHECK_EQ(moe_bos, 1u);
  CHECK(moe_bo_host != nullptr);
  const auto packed_e1 = pack_chain_layer(quantized_weight_from_i8(codes_e1.data(), scales_e1.data(), n_live), 2);
  CHECK(std::memcmp(moe_bo_host + (1 * 2 + 0) * kChainPanelBytes, packed_e1[0].data(), kChainPanelBytes) == 0);
  CHECK(std::memcmp(moe_bo_host + (1 * 2 + 1) * kChainPanelBytes, packed_e1[1].data(), kChainPanelBytes) == 0);

  // Error checks on kick_grouped.
  CHECK_THROWS(rt.kick_grouped(99, 0, {{0, 16, 0, 0}}, stream(1)), "not resident");
  CHECK_THROWS(rt.kick_grouped(7, 2, {{0, 16, 0, 0}}, stream(1)), "no bank");
  CHECK_THROWS(rt.kick_grouped(7, 0, {}, stream(1)), "must not be empty");
  CHECK_THROWS(rt.kick_grouped(7, 0, {{4, 16, 0, 0}}, stream(1)), "out of range");
  CHECK_THROWS(rt.kick_grouped(7, 0, {{0, 0, 0, 0}}, stream(1)), "multiple of 16");
  CHECK_THROWS(rt.kick_grouped(7, 0, {{0, 24, 0, 0}}, stream(1)), "multiple of 16");
  CHECK_THROWS(rt.kick_grouped(7, 0, {{0, 16, rt.a_arena(0).len, 0}}, stream(1)), "outside the A arena");
  CHECK_THROWS(rt.kick_grouped(7, 0, {{0, 16, 0, rt.c_arena(0, Shape::GdnIn).len}}, stream(1)), "outside the C arena");
  std::vector<GroupedItem> too_many(73, GroupedItem{0, 16, 0, 0});  // 73 * 2 = 146 > 144
  CHECK_THROWS(rt.kick_grouped(7, 0, too_many, stream(1)), "exceeds kMaxGroupedCommands");

  // Multi-chunk kick: 50 items * 2 panels = 100 commands -> 3 chunks (36, 36, 28).
  std::vector<GroupedItem> items;
  for (std::uint32_t i = 0; i < 50; ++i) {
    items.push_back({i % 4, 16, i * a_item, i * c_item});
  }
  const std::uint32_t seq1 = rt.kick_grouped(7, 0, items, stream(1));
  CHECK_EQ(seq1, 1u);
  rt.wait_host(0, seq1);
  CHECK_EQ(f.done_word(0), 1u);
  CHECK_EQ(f.sys.submitted(), 3u);
  CHECK_EQ(f.sys.submission(0).words[1], 36u);
  CHECK_EQ(f.sys.submission(1).words[1], 36u);
  CHECK_EQ(f.sys.submission(2).words[1], 28u);
  CHECK_EQ(f.sys.submission(0).ctx, 1u);
  CHECK_EQ(f.sys.submission(1).ctx, 1u);
  CHECK_EQ(f.sys.submission(2).ctx, 1u);

  // Spot-check command 0 (item 0, panel 0) and command 73 (chunk 2 cmd 1 = item 36, panel 1).
  const ArenaView a_view = rt.a_arena(0), c_view = rt.c_arena(0, Shape::GdnIn);
  {
    const FakeSubmission sub0 = f.sys.submission(0);
    std::uint32_t cw[17];
    std::memcpy(cw, f.sys.bos[sub0.words[7]].host, sizeof(cw));
    auto u64 = [&](int i) { return cw[i] | (std::uint64_t{cw[i + 1]} << 32); };
    CHECK_EQ(u64(7), reinterpret_cast<std::uint64_t>(a_view.host));
    CHECK_EQ(u64(9), reinterpret_cast<std::uint64_t>(moe_bo_host));
    CHECK_EQ(u64(11), reinterpret_cast<std::uint64_t>(c_view.host));
  }
  {
    const FakeSubmission sub2 = f.sys.submission(2);
    // Chunk 2 command index 1 is global command 72 + 1 = 73 -> item 36 (expert 0), panel 1.
    std::uint32_t cw[17];
    std::memcpy(cw, f.sys.bos[sub2.words[7 + 2 * 1]].host, sizeof(cw));
    auto u64 = [&](int i) { return cw[i] | (std::uint64_t{cw[i + 1]} << 32); };
    CHECK_EQ(u64(7), reinterpret_cast<std::uint64_t>(a_view.host) + 36 * a_item);
    CHECK_EQ(u64(9), reinterpret_cast<std::uint64_t>(moe_bo_host) + (0 * 2 + 1) * kChainPanelBytes);
    CHECK_EQ(u64(11), reinterpret_cast<std::uint64_t>(c_view.host) + 36 * c_item + 2400);
  }
  rt.retire(0, seq1, stream(1));

  // Second kick with cached stream allocates ZERO new DRM BOs.
  const std::size_t bos_cached = f.sys.live_bos();
  const std::uint32_t seq2 = rt.kick_grouped(7, 0, items, stream(1));
  rt.wait_host(0, seq2);
  CHECK_EQ(f.sys.live_bos(), bos_cached);
  CHECK_EQ(f.sys.submitted(), 6u);
  rt.retire(0, seq2, stream(1));

  // Inject an error on the middle chunk (submission 7 of {6, 7, 8}) and verify
  // collect() catches it, clear_error() forgives it, and the next grouped kick
  // runs recovery full stream on command 0.
  {
    std::lock_guard lock(f.sys.mu);
    f.sys.error_at.insert(7);
  }
  const std::uint32_t seq3 = rt.kick_grouped(7, 0, items, stream(1));
  CHECK_THROWS(rt.wait_host(0, seq3), "ERT state 5 at command 2");
  CHECK_THROWS(rt.retire(0, seq3, stream(1)), "ERT state 5");
  rt.clear_error();
  const std::uint32_t seq4 = rt.kick_grouped(7, 0, {{0, 16, 0, 0}}, stream(1));
  rt.wait_host(0, seq4);
  CHECK_EQ(first_stream_bytes(f.sys, 9), std::strlen("full-gdn_in-16!"));
  CHECK_EQ(rt.counters().full_chains, 1u);
  rt.retire(0, seq4, stream(1));
  rt.close();
  CHECK_EQ(f.sys.live_bos(), 0u);
}

TEST(runtime_dense_and_moe_zero_context_switches) {
  // Alternating dense kick() and grouped kick_grouped() share contexts_[0] with
  // zero context switches.
  Fixture f;
  f.provider->all = true;
  Builder b(128);
  const auto wd = weight(1200);
  const auto wm = weight(1024);
  b.add_layer(0, Shape::GdnIn, wd.data(), 1200);
  b.add_moe_expert(0, 0, wm.data(), 1024);
  b.add_moe_expert(0, 1, wm.data(), 1024);
  b.set_moe_arenas(chain_a_bytes(16) + chain_a_bytes(32), 48ull * 1200 * 2);
  f.rt = Runtime::open(std::move(b), f.gpu, f.sys, f.provider, 2, f.options);
  Runtime& rt = *f.rt;
  CHECK_EQ(f.sys.live_ctxs(), 1u);

  for (int iter = 0; iter < 3; ++iter) {
    const std::size_t bank = static_cast<std::size_t>(iter % 2);
    rt.prepare_bank(bank, stream(1));
    const std::uint32_t sd = rt.kick(0, Shape::GdnIn, bank, 128, stream(1));
    rt.wait_host(bank, sd);
    rt.retire(bank, sd, stream(1));

    rt.prepare_bank(bank, stream(1));
    const std::uint32_t sm = rt.kick_grouped(0, bank, {{0, 16, 0, 0}, {1, 32, chain_a_bytes(16), 16ull * 1200 * 2}},
                                             stream(1));
    rt.wait_host(bank, sm);
    rt.retire(bank, sm, stream(1));
  }
  CHECK_EQ(rt.counters().context_switches, 0u);
  CHECK_EQ(f.sys.live_ctxs(), 1u);
  rt.close();
  CHECK_EQ(f.sys.live_bos(), 0u);

  // Also test with BuiltinProvider (real gemm::build_lean_stream) when ELFs are available.
  if (builtin_available()) {
    FakeSys bsys;
    auto bgpu = std::make_shared<FakeGpu>();
    std::shared_ptr<ProgramProvider> bprov = make_builtin_provider();
    Options bopt;
    bopt.watchdog = std::chrono::seconds(3);
    Builder bb(128);
    bb.add_layer(0, Shape::GdnIn, wd.data(), 1200);
    bb.add_moe_expert(0, 0, wm.data(), 1024);
    bb.add_moe_expert(0, 1, wm.data(), 1024);
    bb.set_moe_shift(7);
    bb.set_moe_arenas(chain_a_bytes(16) + chain_a_bytes(48), 64ull * 1200 * 2);
    auto brt = Runtime::open(std::move(bb), bgpu, bsys, bprov, 1, bopt);
    CHECK_EQ(bsys.live_ctxs(), 1u);
    const std::uint32_t sd = brt->kick(0, Shape::GdnIn, 0, 128, stream(1));
    brt->wait_host(0, sd);
    brt->retire(0, sd, stream(1));
    const std::uint32_t sm = brt->kick_grouped(0, 0, {{0, 16, 0, 0}, {1, 48, chain_a_bytes(16), 16ull * 1200 * 2}},
                                               stream(1));
    brt->wait_host(0, sm);
    brt->retire(0, sm, stream(1));
    CHECK_EQ(brt->counters().context_switches, 0u);
    CHECK_EQ(bsys.live_ctxs(), 1u);
    // Verify submission 1 (same K as submission 0) uses the compact fast-lean stream.
    gemm::Shape s16;
    s16.rows = 16, s16.pitch = 1200, s16.shift = 7;
    CHECK_EQ(first_stream_bytes(bsys, 1), gemm::build_lean_stream(s16, false).size());
    brt->close();
    CHECK_EQ(bsys.live_bos(), 0u);

    // Per-layer auto shift on BuiltinProvider: a narrow K=512 layer alongside
    // K=2048 gets its own tighter shift (2 bits lower for constant weights),
    // while an explicit set_shift overrides both.
    {
      FakeSys psys;
      auto pgpu = std::make_shared<FakeGpu>();
      Builder b(128, 2048);
      const std::vector<std::uint16_t> w2048(16 * 2048, 0x3F80u);
      const std::vector<std::uint16_t> w512(16 * 512, 0x3F80u);
      b.add_layer_k(0, Shape::GdnIn, w2048.data(), 16, 2048);
      b.add_layer_k(1, Shape::GdnIn, w512.data(), 16, 512);
      auto prt = Runtime::open(std::move(b), pgpu, psys, make_builtin_provider(), 1, bopt);
      const std::uint32_t s2048 = prt->layer_shift(0, Shape::GdnIn);
      const std::uint32_t s512 = prt->layer_shift(1, Shape::GdnIn);
      CHECK_EQ(s2048, shift_for(127ull * 127ull * 2048ull));
      CHECK_EQ(s512, shift_for(127ull * 127ull * 512ull));
      CHECK_EQ(s2048 - s512, 2u);
      prt->close();
    }
    {
      FakeSys psys;
      auto pgpu = std::make_shared<FakeGpu>();
      Builder b(128, 2048);
      const std::vector<std::uint16_t> w2048(16 * 2048, 0x3F80u);
      const std::vector<std::uint16_t> w512(16 * 512, 0x3F80u);
      b.add_layer_k(0, Shape::GdnIn, w2048.data(), 16, 2048);
      b.add_layer_k(1, Shape::GdnIn, w512.data(), 16, 512);
      b.set_shift(Shape::GdnIn, 9);
      auto prt = Runtime::open(std::move(b), pgpu, psys, make_builtin_provider(), 1, bopt);
      CHECK_EQ(prt->layer_shift(0, Shape::GdnIn), 9u);
      CHECK_EQ(prt->layer_shift(1, Shape::GdnIn), 9u);
      prt->close();
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  int ran = 0;
  for (const Test& t : tests()) {
    if (!only.empty() && only != t.name) continue;
    const int before = g_failures;
    std::printf("%s\n", t.name);
    std::fflush(stdout);
    try {
      t.body();
    } catch (const std::exception& e) {
      ++g_failures;
      std::printf("  FAIL uncaught: %s\n", e.what());
    }
    if (g_failures != before) std::printf("  (failed)\n");
    ++ran;
  }
  std::printf("%d tests, %d checks, %d failures\n", ran, g_checks, g_failures);
  return g_failures ? 1 : 0;
}
