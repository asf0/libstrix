// SPDX-License-Identifier: GPL-3.0-only
// The C ABI of libstrix_npu.so, loaded by python/strix_vllm/npu.py with ctypes.
//
// Every function returns 0 on success and -1 on failure (a null pointer or 0
// where it returns a pointer or a size); strix_npu_last_error has the message of
// the calling thread's last failure. Shape ids: 0 GdnIn, 1 QsaIn. Program kind
// id: 1 (chain, csrc/npu/gemm; the only kind). ABI version 3
// (strix_npu_abi_version): version 1's functions are unchanged; version 2 adds
// strix_npu_abi_version, strix_npu_builder_set_shift, strix_npu_geometry,
// strix_npu_program_info, strix_npu_layer_scales, strix_npu_clear_error,
// strix_npu_ref_pack_a and strix_npu_ref_epilogue. Version 3 adds
// strix_npu_layer_panels, strix_npu_set_keepalive and strix_npu_counters, and
// a layer's chain runs only the panels holding its live columns.
//
// Flow:
//   1. strix_npu_builder_new(rows_max), then strix_npu_builder_add_layer per
//      layer with its fused bf16 weight [n_live, 2560]; optionally
//      strix_npu_builder_set_shift per shape.
//   2. strix_npu_open loads the programs (provider.h: the built-in ones, or
//      STRIX_NPU_PROGRAM_DIR), opens the NPU, packs and pins the panels and the
//      arenas and starts the submit thread.
//   3. strix_npu_program_info(shape, rows) tells the GPU side what to pack and
//      how to read C: a_bytes, shift, pitch. strix_npu_layer_scales gives each
//      layer's per-column weight scales once.
//   4. Per kick, on the producer's HIP stream: prepare_bank, pack A into the A
//      arena (GPU kernel), kick, wait_gpu, the epilogue reads C, retire.
//
// ---- Byte layouts the GPU side writes and reads ----------------------------
//
// rows below is the program's row count: strix_npu_chain_rows(rt, shape, n)
// for a kick of n rows (= program_info.rows). Rows n .. rows-1 must be packed
// as zero codes. All integers little-endian.
//
// Chain programs, K = 2560, kc = 40 chunks of 64:
//   A: int8 codes only, program_info.a_bytes = steps * 12288 bytes with
//        G = rows / 16, steps = 40 * ((G-1) / 12) + 2 * (((G-1) % 12) * 40 / 24) + 40
//      (integer division). Code A[r][k] (r < rows, k < 2560) is at
//        e = r / 16, band = (r / 8) % 2, i = r % 8, j = e % 12, gen = e / 12,
//        o = 2 * ((j * 40) / 24), c = k / 64,
//        n = gen * 40 + o + (c - o + 40) % 40                  (the step that reads chunk c)
//        p = j * 512 + ((k % 64) / 8) * 64 + i * 8 + k % 8     (byte of the step's 6144-byte image)
//        g = p / 16, ch = g % 2,
//        offset = ((2 * band + ch) * steps + n) * 3072 + (g / 2) * 16 + p % 16
//      Every (r, k) has one offset; the other bytes of the arena are never
//      read into a result (any value). strix_npu_ref_pack_a is this formula.
//      The codes are the caller's: codes[r][k] = clamp(round(x[r][k] / a_scale[r]), -127, 127)
//      with any positive per-row a_scale[r] (absmax / 127 is the natural choice).
//   B: packed by the library from the weights (pack.h); the per-column weight
//      scale b_scale[n] comes from strix_npu_layer_scales (pitch floats, zero
//      past the layer's live columns).
//   C: int16 C16[rows][pitch], element (r, n) at byte (r * pitch + n) * 2, for
//      the layer's output column n (panel n / 1200 writes columns 1200 * p ..
//      1200 * p + 1199 of every row; C argument of panel p = arena + p * 2400).
//      A kick runs panels 0 .. strix_npu_layer_panels - 1 only (those holding
//      the layer's n_live columns); columns of later panels keep whatever an
//      earlier kick left there.
//      C16 = clamp((S + 2^(shift-1)) >> shift, -32768, 32767) of the exact int32
//      sum S = sum_k codes[r][k] * wcode[n][k] (arithmetic shift, 2^-1 = 0).
//      Epilogue: y[r][n] = bf16(((float(C16) * 2^shift) * a_scale[r]) * b_scale[n]),
//      fp32 left to right, round to nearest even (strix_npu_ref_epilogue).
//      Error against bf16(S * a_scale * b_scale): at most 2^(shift-1) units of S
//      before the bf16 rounding (exact for shift 0), unless |S| >= 2^(15+shift)
//      - 2^(shift-1), which saturates. The library's default shift saturates for
//      no activation codes at all (127 x the largest weight column L1 norm);
//      strix_npu_builder_set_shift picks a smaller one from calibration.
//
// struct strix_npu_program_info (88 bytes, natural alignment):
//   uint32 struct_size      in: sizeof the caller's struct (>= 88); out: bytes written
//   uint32 kind             1 (chain)
//   uint32 rows             program rows (multiple of row_granularity)
//   uint32 row_granularity  16
//   uint32 k                2560
//   uint32 panel_n          1200
//   uint32 panels           14 / 12 (GdnIn / QsaIn)
//   uint32 pitch            elements per C row: panels * panel_n
//   uint32 c_type           1 (int16: needs the epilogue)
//   uint32 shift            the C16 exponent
//   uint32 a_scaled         0 (A carries codes only)
//   uint32 lean             1: normal commands run lean streams (recovery: full)
//   uint64 a_bytes          A bytes the program reads
//   uint64 b_bytes          bytes of one packed B panel
//   uint64 c_bytes          C arena bytes: rows * pitch * 2
//   uint64 c_span           bytes one command addresses from its C argument
//   uint64 c_panel_stride   C argument of panel p = arena + p * c_panel_stride (panel_n * 2)
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>

#include "hip.h"
#include "pack.h"
#include "provider.h"
#include "runtime.h"
#include "xdna.h"

#define STRIX_NPU_API extern "C" __attribute__((visibility("default")))

namespace {

using namespace strix::npu;

thread_local std::string last_error;

int set_error(const std::string& message) {
  last_error = message;
  for (char& c : last_error)
    if (c == '\0') c = ' ';
  return -1;
}

// Runs `body`; -1 and the message when it throws.
template <typename F>
int guarded(F&& body) {
  try {
    body();
    return 0;
  } catch (const std::exception& e) {
    return set_error(e.what());
  } catch (...) {
    return set_error("unknown error");
  }
}

Shape shape_of(int id) {
  if (id == 0) return Shape::GdnIn;
  if (id == 1) return Shape::QsaIn;
  fail("shape id " + std::to_string(id) + ": expected 0 (GdnIn) or 1 (QsaIn)");
}

Runtime& runtime_of(const void* rt) {
  if (!rt) fail("null runtime");
  return *static_cast<Runtime*>(const_cast<void*>(rt));
}

ProgramKind kind_of(int id) {
  if (id == 1) return ProgramKind::Chain;
  fail("program kind " + std::to_string(id) + ": only kind 1 (chain) exists");
}

}  // namespace

// The C layout of the header comment.
struct strix_npu_program_info {
  std::uint32_t struct_size, kind, rows, row_granularity, k, panel_n, panels, pitch, c_type, shift, a_scaled, lean;
  std::uint64_t a_bytes, b_bytes, c_bytes, c_span, c_panel_stride;
};
static_assert(sizeof(strix_npu_program_info) == 88);

namespace {
void fill_info(const Program& p, strix_npu_program_info* out) {
  if (!out) fail("null program info");
  if (out->struct_size < sizeof(strix_npu_program_info))
    fail("program info struct_size " + std::to_string(out->struct_size) + " < 88");
  strix_npu_program_info i{};
  i.struct_size = sizeof(i);
  i.kind = static_cast<std::uint32_t>(p.kind);
  i.rows = p.rows;
  i.row_granularity = p.row_granularity;
  i.k = p.k;
  i.panel_n = p.panel_n;
  i.panels = p.panels;
  i.pitch = p.pitch;
  i.c_type = static_cast<std::uint32_t>(p.c_type);
  i.shift = p.shift;
  i.a_scaled = 0;
  i.lean = p.streams_lean;
  i.a_bytes = p.a_bytes;
  i.b_bytes = p.b_bytes;
  i.c_bytes = p.c_bytes;
  i.c_span = p.c_span;
  i.c_panel_stride = std::uint64_t{p.panel_n} * 2;
  *out = i;
}
}  // namespace

// Message of this thread's last failure (empty if none). Valid until the next
// failure on this thread.
STRIX_NPU_API const char* strix_npu_last_error() { return last_error.c_str(); }

// Starts a weight set for programs of up to `rows_max` rows (1..=65536).
STRIX_NPU_API void* strix_npu_builder_new(std::size_t rows_max) {
  Builder* b = nullptr;
  guarded([&] { b = new Builder(rows_max); });
  return b;
}

// Adds layer `layer`'s fused weight for `shape`: `n_live` rows of 2560 bf16
// values (raw bits), row-major. Outputs past `n_live` up to the shape's pitch
// (16800 / 14400) are zero.
STRIX_NPU_API int strix_npu_builder_add_layer(void* b, std::size_t layer, int shape,
                                              const std::uint16_t* weight, std::size_t n_live) {
  return guarded([&] {
    if (!b) fail("null builder");
    if (!weight) fail("null weight");
    static_cast<Builder*>(b)->add_layer(layer, shape_of(shape), weight, n_live);
  });
}

// Frees a builder that was not opened.
STRIX_NPU_API void strix_npu_builder_free(void* b) { delete static_cast<Builder*>(b); }

// Opens the NPU runtime with the builder's layers (consumes the builder, also
// on failure). `pci` is the producer GPU's PCI bus id ("0000:c6:00.0"); `banks`
// the number of independent A/C arena sets; `watchdog_ms` bounds one chain's NPU
// time (0: 300 ms; at most 3000).
STRIX_NPU_API void* strix_npu_open(void* b, const char* pci, std::size_t banks,
                                   std::uint64_t watchdog_ms) {
  std::unique_ptr<Builder> builder(static_cast<Builder*>(b));
  Runtime* rt = nullptr;
  guarded([&] {
    if (!builder || !pci) fail("null builder or pci");
    if (watchdog_ms > 3000) fail("watchdog_ms " + std::to_string(watchdog_ms) + ": at most 3000");
    Options options = Options::from_env();
    if (watchdog_ms != 0) options.watchdog = std::chrono::milliseconds(watchdog_ms);
    std::shared_ptr<ProgramProvider> provider = default_provider();
    std::shared_ptr<Gpu> gpu = open_hip_for_pci(pci);
    rt = Runtime::open(std::move(*builder), std::move(gpu), real_sys(), std::move(provider), banks,
                       options)
             .release();
  });
  return rt;
}

// An arena: `kind` 0 = the packed-A arena of `bank` (`shape` ignored), 1 = the
// int16 C arena of (`bank`, `shape`).
// Writes its GPU address, host address and length.
STRIX_NPU_API int strix_npu_arena(const void* rt, int kind, std::size_t bank, int shape,
                                  std::uint64_t* device, void** host, std::size_t* len) {
  return guarded([&] {
    if (!device || !host || !len) fail("null arena output");
    Runtime& r = runtime_of(rt);
    ArenaView v;
    if (kind == 0) {
      v = r.a_arena(bank);
    } else if (kind == 1) {
      v = r.c_arena(bank, shape_of(shape));
    } else {
      fail("arena kind " + std::to_string(kind));
    }
    *device = v.device;
    *host = v.host;
    *len = v.len;
  });
}

// Padded rows a `rows`-row kick of `shape` packs A for and runs (0 on error).
STRIX_NPU_API std::size_t strix_npu_chain_rows(const void* rt, int shape, std::size_t rows) {
  std::size_t out = 0;
  guarded([&] { out = runtime_of(rt).chain_rows(shape_of(shape), rows); });
  return out;
}

// Pitch (elements) of a shape's C arena rows (0 for an unknown shape).
STRIX_NPU_API std::size_t strix_npu_pitch(int shape) {
  return shape == 0 || shape == 1 ? shape_pitch(static_cast<Shape>(shape)) : 0;
}

// Enqueues the bank's retirement on `stream` before the producer writes A.
STRIX_NPU_API int strix_npu_prepare_bank(const void* rt, std::size_t bank, void* stream) {
  return guarded([&] { runtime_of(rt).prepare_bank(bank, stream); });
}

// Records a release after the A writes on `stream` and queues layer `layer`'s
// chain of `shape` over `rows` rows of `bank`. Writes the sequence value to wait
// on.
STRIX_NPU_API int strix_npu_kick(const void* rt, std::size_t layer, int shape, std::size_t bank,
                                 std::size_t rows, void* stream, std::uint32_t* seq) {
  return guarded([&] {
    if (!seq) fail("null sequence output");
    *seq = runtime_of(rt).kick(layer, shape_of(shape), bank, rows, stream);
  });
}

// Enqueues on `stream` the wait for (`bank`, `seq`) before the C consumers. A
// failed chain also releases the wait: call strix_npu_check_error before
// trusting C.
STRIX_NPU_API int strix_npu_wait_gpu(const void* rt, std::size_t bank, std::uint32_t seq,
                                     void* stream) {
  return guarded([&] { runtime_of(rt).wait_gpu(bank, seq, stream); });
}

// After the last C consumer of (`bank`, `seq`) is enqueued on `stream`.
STRIX_NPU_API int strix_npu_retire(const void* rt, std::size_t bank, std::uint32_t seq,
                                   void* stream) {
  return guarded([&] { runtime_of(rt).retire(bank, seq, stream); });
}

// Blocks the host until (`bank`, `seq`) completes; writes the NPU busy time
// (ns) when `busy_ns` is not null.
STRIX_NPU_API int strix_npu_wait_host(const void* rt, std::size_t bank, std::uint32_t seq,
                                      std::uint64_t* busy_ns) {
  return guarded([&] {
    const std::uint64_t busy = runtime_of(rt).wait_host(bank, seq);
    if (busy_ns) *busy_ns = busy;
  });
}

// The kept failure (nonblocking): -1 with the message if any chain failed.
STRIX_NPU_API int strix_npu_check_error(const void* rt) {
  return guarded([&] { runtime_of(rt).check_error(); });
}

// Checked teardown; `rt` is not used again. A null `rt` is fine.
STRIX_NPU_API int strix_npu_close(void* rt) {
  if (!rt) return 0;
  std::unique_ptr<Runtime> r(static_cast<Runtime*>(rt));
  return guarded([&] { r->close(); });
}

// Per-shape counters, reset by each call: `out` gets
// six u64, [chains, summed NPU busy ns, summed kick-to-done ns] of GdnIn, then
// of QsaIn. Nonblocking.
STRIX_NPU_API int strix_npu_take_stats(const void* rt, std::uint64_t* out) {
  return guarded([&] {
    if (!out) fail("null stats output");
    const auto stats = runtime_of(rt).take_stats();
    for (std::size_t i = 0; i < stats.size(); ++i) {
      out[3 * i] = stats[i].chains;
      out[3 * i + 1] = stats[i].npu_busy_ns;
      out[3 * i + 2] = stats[i].kick_to_done_ns;
    }
  });
}

// ---- ABI version 2 -------------------------------------------------------------

// 3: the functions below exist, version 3's at the end.
STRIX_NPU_API std::uint32_t strix_npu_abi_version() { return 3; }

// The shift of the chain programs built for `shape`: 0..31, or -1 for the
// automatic one (no activation codes in [-127, 127] can saturate). Before
// strix_npu_open; programs read from STRIX_NPU_PROGRAM_DIR keep their own.
STRIX_NPU_API int strix_npu_builder_set_shift(void* b, int shape, int shift) {
  return guarded([&] {
    if (!b) fail("null builder");
    static_cast<Builder*>(b)->set_shift(shape_of(shape), shift);
  });
}

// The geometry of a program (`kind` 1) for `shape` at `rows` program rows (a
// multiple of 16) and `shift`, without a runtime. `out->struct_size` must be set.
STRIX_NPU_API int strix_npu_geometry(int kind, int shape, std::size_t rows, std::uint32_t shift,
                                     strix_npu_program_info* out) {
  return guarded([&] {
    kind_of(kind);
    if (rows == 0 || rows > 65536 || rows % kChainRows)
      fail("rows " + std::to_string(rows) + " is not a positive multiple of 16");
    if (shift > 31) fail("shift " + std::to_string(shift) + " is not in 0..31");
    Program p = program_geometry(shape_of(shape), static_cast<std::uint32_t>(rows), shift);
    p.streams_lean = true;
    fill_info(p, out);
  });
}

// The program a `rows`-row kick of `shape` runs (rows as passed to kick).
STRIX_NPU_API int strix_npu_program_info(const void* rt, int shape, std::size_t rows, strix_npu_program_info* out) {
  return guarded([&] { fill_info(runtime_of(rt).program_info(shape_of(shape), rows), out); });
}

// The per-column weight scales of layer (`layer`, `shape`): writes min(n,
// pitch) floats, b_scale[col] (zero past the live columns).
STRIX_NPU_API int strix_npu_layer_scales(const void* rt, std::size_t layer, int shape, float* out, std::size_t n) {
  return guarded([&] {
    if (!out) fail("null output");
    const std::vector<float>& s = runtime_of(rt).layer_scales(layer, shape_of(shape));
    for (std::size_t i = 0; i < n && i < s.size(); ++i) out[i] = s[i];
  });
}

// Forgets the sticky error of a chain that ended in an error state; the next
// chain on that context runs the recovery streams. -1 when the error cannot be
// cleared (watchdog timeout, shutdown, chains in flight): close and reopen.
STRIX_NPU_API int strix_npu_clear_error(void* rt) {
  return guarded([&] { runtime_of(rt).clear_error(); });
}

// Reference A packer (`kind` 1): `a` is [rows][2560] int8
// row-major, `out` gets chain_a_bytes(rows) bytes (out_len at least that).
STRIX_NPU_API int strix_npu_ref_pack_a(int kind, std::size_t rows, const std::int8_t* a, std::uint8_t* out,
                                       std::size_t out_len) {
  return guarded([&] {
    kind_of(kind);
    if (!a || !out) fail("null buffer");
    if (rows == 0 || rows > 65536 || rows % kChainRows) fail("rows must be a positive multiple of 16");
    if (out_len < chain_a_bytes(static_cast<std::uint32_t>(rows))) fail("out_len below the A size");
    pack_chain_a(a, static_cast<std::uint32_t>(rows), out);
  });
}

// Reference chain epilogue: out[r * n + c] (bf16 bits) from C16 [rows][pitch].
STRIX_NPU_API int strix_npu_ref_epilogue(const std::int16_t* c16, std::size_t rows, std::size_t pitch, std::size_t n,
                                         std::uint32_t shift, const float* a_scale, const float* b_scale,
                                         std::uint16_t* out) {
  return guarded([&] {
    if (!c16 || !a_scale || !b_scale || !out) fail("null buffer");
    if (n > pitch || shift > 31) fail("n above pitch or shift above 31");
    chain_epilogue(c16, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(pitch),
                   static_cast<std::uint32_t>(n), shift, a_scale, b_scale, out);
  });
}

// ---- ABI version 3 -------------------------------------------------------------

// Panels (commands) a chain of layer (`layer`, `shape`) runs: ceil(n_live / 1200).
// 0 on error.
STRIX_NPU_API std::size_t strix_npu_layer_panels(const void* rt, std::size_t layer, int shape) {
  std::size_t out = 0;
  guarded([&] { out = runtime_of(rt).layer_panels(layer, shape_of(shape)); });
  return out;
}

// After `ms` without a chain (and every `ms` while idle) the submit thread sends
// a firmware query that keeps the device out of runtime suspend; 0 turns it
// off. Overrides STRIX_NPU_KEEPALIVE_MS. At most 3600000.
STRIX_NPU_API int strix_npu_set_keepalive(void* rt, std::uint64_t ms) {
  return guarded([&] {
    if (ms > 3'600'000) fail("keep-alive " + std::to_string(ms) + " ms: at most 3600000");
    runtime_of(rt).set_keepalive(std::chrono::milliseconds(ms));
  });
}

// Totals since open: writes min(n, 3) u64, [keep-alive queries sent, chains
// submitted on another hardware context than the chain before, chains that ran
// the recovery streams].
STRIX_NPU_API int strix_npu_counters(const void* rt, std::uint64_t* out, std::size_t n) {
  return guarded([&] {
    if (!out && n) fail("null output");
    const Counters c = runtime_of(rt).counters();
    const std::uint64_t v[3] = {c.keepalives, c.context_switches, c.full_chains};
    for (std::size_t i = 0; i < n && i < 3; ++i) out[i] = v[i];
  });
}

// ---- Variable K (e.g. K = 2048) & pre-quantized int8 weight loading -----------

// Starts a weight set for programs of up to `rows_max` rows (1..=65536) and
// input width `k` (multiple of 128 in 512..3200, e.g. 2048 or 2560).
STRIX_NPU_API void* strix_npu_builder_new_k(std::size_t rows_max, std::size_t k) {
  Builder* b = nullptr;
  guarded([&] { b = new Builder(rows_max, k); });
  return b;
}

// Adds layer `layer`'s pre-quantized weight for `shape`: `n_live` rows of `k`
// signed int8 codes and `n_live` fp32 per-channel scales (zero re-quantization
// loss for W8A8 checkpoints).
STRIX_NPU_API int strix_npu_builder_add_layer_i8(void* b, std::size_t layer, int shape,
                                                 const std::int8_t* codes, const float* scales,
                                                 std::size_t n_live) {
  return guarded([&] {
    if (!b) fail("null builder");
    if (!codes || !scales) fail("null weight codes or scales");
    static_cast<Builder*>(b)->add_layer_i8(layer, shape_of(shape), codes, scales, n_live);
  });
}

STRIX_NPU_API int strix_npu_builder_add_layer_k(void* b, std::size_t layer, int shape,
                                                const std::uint16_t* weight, std::size_t n_live,
                                                std::size_t k) {
  return guarded([&] {
    if (!b) fail("null builder");
    if (!weight) fail("null weight");
    static_cast<Builder*>(b)->add_layer_k(layer, shape_of(shape), weight, n_live, k);
  });
}

STRIX_NPU_API int strix_npu_builder_add_layer_i8_k(void* b, std::size_t layer, int shape,
                                                   const std::int8_t* codes, const float* scales,
                                                   std::size_t n_live, std::size_t k) {
  return guarded([&] {
    if (!b) fail("null builder");
    if (!codes || !scales) fail("null weight codes or scales");
    static_cast<Builder*>(b)->add_layer_i8_k(layer, shape_of(shape), codes, scales, n_live, k);
  });
}

// Resolved int32->int16 right-shift for resident layer (`layer`, `shape`), or
// -1 on error.
STRIX_NPU_API int strix_npu_layer_shift(const void* rt, std::size_t layer, int shape) {
  int out = -1;
  guarded([&] { out = static_cast<int>(runtime_of(rt).layer_shift(layer, shape_of(shape))); });
  return out;
}

// Geometry of a chain program for `shape` at `rows` rows, `shift` and input width `k`.
STRIX_NPU_API int strix_npu_geometry_k(int kind, int shape, std::size_t rows, std::uint32_t shift,
                                       std::uint32_t k, struct strix_npu_program_info* out) {
  return guarded([&] {
    kind_of(kind);
    if (rows == 0 || rows > 65536 || rows % kChainRows)
      fail("rows " + std::to_string(rows) + " is not a positive multiple of 16");
    if (shift > 31) fail("shift " + std::to_string(shift) + " is not in 0..31");
    if (!valid_chain_k(k)) fail("k " + std::to_string(k) + " must be a multiple of 128 in 512..3200");
    Program p = program_geometry(shape_of(shape), static_cast<std::uint32_t>(rows), shift, k);
    p.streams_lean = true;
    fill_info(p, out);
  });
}

// Reference A packer for arbitrary `k` (multiple of 64 in 64..4096): `a` is
// [rows][k] int8 row-major, `out` gets chain_a_bytes(rows, k) bytes.
STRIX_NPU_API int strix_npu_ref_pack_a_k(int kind, std::size_t rows, std::size_t k, const std::int8_t* a,
                                         std::uint8_t* out, std::size_t out_len) {
  return guarded([&] {
    kind_of(kind);
    if (!a || !out) fail("null buffer");
    if (rows == 0 || rows > 65536 || rows % kChainRows) fail("rows must be a positive multiple of 16");
    if (k == 0 || k > 4096 || k % 64) fail("k must be a multiple of 64 in 64..4096");
    const auto ku = static_cast<std::uint32_t>(k);
    if (out_len < chain_a_bytes(static_cast<std::uint32_t>(rows), ku)) fail("out_len below the A size");
    pack_chain_a(a, static_cast<std::uint32_t>(rows), out, ku);
  });
}
