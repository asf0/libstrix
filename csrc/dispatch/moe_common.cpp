// SPDX-License-Identifier: GPL-3.0-only
// csrc/dispatch/moe_common.h and its ops (torch.ops.strix.moe_*). Ported line
// by line from the shared half of python/strix_vllm/moe.py (frozen copy:
// tests/legacy/moe.py); tests/test_moe_common.py compares the two.
#include "dispatch/moe_common.h"

#include <torch/library.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>

#include "dispatch/common.h"
#include "dispatch/pymodule.h"
#include "registry/registry.h"

namespace strix::moe {
namespace {

using at::Tensor;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;
using env::Parse;
using env::When;

// Declared in moe.py's order, so a bad value raises for the first one, as the
// module-level reads did.

// Prefill batches whose mean rows per expert (tokens * top_k / E) is at most
// this take 64-row blocks (rows_blocks): moe_align pads every expert to a
// multiple of block_m, so 128-row blocks at 64 rows per expert
// (Qwen3.6-35B-A3B at a 2k chunk) are half padding. 0 keeps strix_blocks'
// tile.
env::Var<int64_t> kBm64Rows{"moe", "STRIX_MOE_BM64_ROWS", 64, Parse::kStrict, When::kImport};
// moe_gemm_w4a8 (int8 activations): 1.34x (w13) / 1.19x (w2) over
// moe_gemm_w4a16 at 16k tokens of Qwen3.8-Flash-Next, quantization included.
// Teacher-forced top-1 vs the w4a16 path 1820/1820, mean |dlogprob| 0.038
// (switching w4a16's own weight staging moves it 0.036). Measured there only,
// so it is on for that architecture alone (strix_vllm.ARCH_GATED);
// STRIX_ENABLE=moe_w4a8 tries it elsewhere, STRIX_DISABLE=moe_w4a8 turns it
// off. STRIX_MOE_W4A8_MIN_TOKENS lowers the floor for accuracy runs on short
// prompts.
env::Var<int64_t> kW4a8MinTokens{"moe", "STRIX_MOE_W4A8_MIN_TOKENS", 1024, Parse::kStrict,
                                 When::kImport};
// moe_w4a16_decode (moe_decode mode "w4") takes batches of up to this many
// tokens (kernel limit 128) where the kernel table has a row for the shapes and
// the token count: up to 16 at the Qwen3.8-Flash-Next shapes (w13 K = 2560,
// w2 K = 640, group 128), up to 128 at the Qwen4-35B-A3B ones
// (w13 K = 2048, w2 K = 512; MTP verify at 8 sequences is 24 tokens); larger
// batches keep moe_gemm_w4a16's tiles. The route is architecture-gated
// (Flash-Next and Qwen4-35B-A3B on, other models through
// STRIX_ENABLE=moe_w4a16_decode). Its streaming kernel against moe_gemm_w4a16
// on the Flash-Next expert block (bench/kernels/moe_decode.py --model
// flash-next-w4, floor 104.3 us at 1 token): 131.5 vs 160.8 us at 1 token,
// 256.4 vs 285.7 at 2, 462.1 vs 516.0 at 4, 865.7 vs 952.5 at 8, 1562.1 vs
// 1688.8 at 16. STRIX_MOE_W4_DECODE_MAX_TOKENS=N sets the cap (0 = off, as
// STRIX_DISABLE=moe_w4a16_decode). Compose passes it empty when unset, so
// empty means the default.
env::Var<int64_t> kW4DecodeMaxTokens{"moe", "STRIX_MOE_W4_DECODE_MAX_TOKENS", 128,
                                     Parse::kEmptyIsDefault, When::kImport};
// moe_w8a8_decode takes batches of up to this many tokens (the kernel's limit
// is 16). Lower it to find the crossover with Triton; 0 leaves every batch on
// Triton.
env::Var<int64_t> kW8a8DecodeMaxTokens{"moe", "STRIX_MOE_W8A8_DECODE_MAX_TOKENS", 16,
                                       Parse::kStrict, When::kImport};
// W8A8 prefill: batches of at least this many tokens leave vLLM's Triton W8A8
// fused_moe (8.8 ms per layer at a 2k chunk on Qwen3.6-35B-A3B-INT8-W8A8
// against a 5.7 ms hipBLASLt floor, ~20 % of prefill) for
// moe_act_quant_tok_i8 + moe_gemm_w8a8: the checkpoint's own arithmetic
// (per-token int8 activations, vLLM's quantization rule bit for bit, exact
// int32 sums on the iu8 WMMA, Triton's roundings around silu_and_mul), no
// per-weight ALU in the K loop. 2k / 8k prefill 0.487 / 2.16 s against 0.521
// / 2.16 s for a W8A16 GEMM (bf16 activations, bf16(q * s) weights) and
// 0.630 / 2.41 s on Triton. On gfx1151 (E=256, top-8, H=2048, I=512), Triton
// wins at 16..64 tokens (0.60x-0.67x), while moe_gemm_w8a8 beats Triton from
// 128 tokens onward (1.27x at 128, 1.07x at 256/512, 1.09x at 1024). 0 turns
// the route off (as STRIX_DISABLE=moe_w8a8_prefill does).
env::Var<int64_t> kW8a8PrefillMinTokens{"moe", "STRIX_MOE_W8A8_PREFILL_MIN_TOKENS", 128,
                                        Parse::kStrict, When::kImport};
// moe_fp8_decode (moe_decode mode "fp8_raw") takes batches of up to this many
// tokens (the kernel's limit is 16) of FP8 experts whose two GEMMs both run
// raw; 0 leaves every batch on the GEMM path. Whole expert block, cold
// weights, us (bench/kernels/moe_decode.py, profiles/arch-runs/fixes7/b-moe.log),
// decode / strix GEMM: Qwen3.6-35B FP8 1: 145.5 / 149.9, 8: 849.1 / 904.1,
// 16: 1828 / 1574. The same kernel on bf16 experts and in bf16-staged FP8
// arithmetic was slower than the GEMM paths at every size (gemma-4-26B bf16
// 1 token 489.9 against Triton's 468.4; Flint FP8 123.6 vs 115.3; gemma-4-26B
// FP8 440.1 vs 259.6), so those keep the GEMMs.
env::Var<int64_t> kFp8DecodeMaxTokens{"moe", "STRIX_MOE_FP8_DECODE_MAX_TOKENS", 8,
                                      Parse::kStrict, When::kImport};

int64_t clamp16(int64_t v) { return std::min<int64_t>(kDecodeKernelMaxTokens, v); }
int64_t clamp_w4(int64_t v) { return std::min<int64_t>(kW4DecodeKernelMaxTokens, v); }

// Rows of a per-model tile table: up to max_tokens tokens take bm x bn.
struct TileRow {
  int64_t max_tokens, bm, bn;
};
struct ShapeTiles {
  int64_t n, k;
  TileRow rows[4];
};
constexpr int64_t kAnyTokens = int64_t{1} << 62;

// The first row of (n, k)'s table that takes `tokens`, or nullptr.
template <size_t N>
const TileRow* lookup(const ShapeTiles (&table)[N], int64_t tokens, int64_t n, int64_t k) {
  for (const ShapeTiles& s : table) {
    if (s.n != n || s.k != k) continue;
    for (const TileRow& r : s.rows)
      if (tokens <= r.max_tokens) return &r;
    return nullptr;
  }
  return nullptr;
}

// Raw FP8 expert tiles per model, keyed by the w13 (n, k): [(max tokens,
// block_m, block_n)], from bench/kernels/moe_fp8.py --raw with the model's E /
// top-k / activation and its row padding. Shapes not listed take the
// Qwen3.6-35B-A3B-FP8 table in fp8_raw_blocks.
constexpr ShapeTiles kFp8RawBlocks[] = {
    // Qwen3.6-35B-A3B / Qwen4-35B-A3B FP8 (E=256, top-8, silu, block, padded;
    // w13 N=1024 K=2048, w2 N=2048 K=512): same small/mid tiles as the default
    // table, switching to 128x128 from 4096 tokens (~128 mean rows/expert,
    // halving weight reads vs 64x128).
    {1024, 2048, {{8, 16, 64}, {1024, 64, 64}, {4095, 64, 128}, {kAnyTokens, 128, 128}}},
    {2048, 512, {{8, 16, 64}, {1024, 64, 64}, {4095, 64, 128}, {kAnyTokens, 128, 128}}},
    // gemma-4-26B-A4B FP8 (E=128, top-8, gelu, per-channel, unpadded): 64x128
    // is 4 % ahead of 64x64 at 1k tokens and 128x128 3 % ahead at 4k. End to
    // end (same session), 128x128 from 1025 tokens: 2k prefill 0.587 s vs
    // 0.60 s with 64x128 up to 2048, 8k 2.24 s vs 2.32 s.
    {1408, 2816, {{64, 16, 64}, {256, 32, 64}, {1024, 64, 128}, {kAnyTokens, 128, 128}}},
    // LFM2.5-24B-A2B FP8 (E=64, top-4, block, padded): 64x64 from 16 tokens,
    // 64x128 from 1k (2 % ahead of 64x64).
    {3072, 2048, {{4, 16, 64}, {64, 64, 64}, {256, 32, 64}, {kAnyTokens, 64, 128}}},
};

// int4 experts, (w13 n, k) -> [(max tokens, block_m, block_n)], from
// bench/kernels/moe_wna16.py. Qwen3.8-Flash-Next GSQ-W4A16 (E=512, top-10,
// inter 640, group 32): 64x64 V2 beats 16x64/32x64 by 1.20-1.28x at T<=256
// (w13+w2: 6.94 vs 8.33 ms at T=128, 7.65 vs 9.31 at T=256); 64x128 V2 beats
// 32x64 at T=512..1024 (7.84 vs 9.43, 8.81 vs 9.93) and beats 64x256 V1 by
// 1.37x at T=2048 (11.16 vs 15.24 ms, since 64x256 skips V2); 128x128 V2 wins
// at T>=4096 (17.90 / 30.54 / 53.90 ms at 4k / 8k / 16k).
constexpr ShapeTiles kWna16Blocks[] = {
    {1280, 2560, {{256, 64, 64}, {2048, 64, 128}, {kAnyTokens, 128, 128}}},
    // Gemma-4-26B-A4B AWQ (E=128, top-8, inter 704, group 32): full-block
    // sweep showed 64x64 beats 32x64/64x128 by 1.22x at T=2, 1.21x at T=4,
    // 1.12x at T=8, 1.07x-1.08x at T=16-32, and 1.02x-1.05x at T=64-256;
    // 64x128 wins at T=512; 128x128 wins at T>=1024.
    {1408, 2816, {{256, 64, 64}, {512, 64, 128}, {kAnyTokens, 128, 128}}},
};

// (n, k) -> the fewest rows at which moe_gemm_bf16 beat vLLM's Triton expert
// GEMM on gfx1151. Rows are tokens for w13 and tokens * top_k for w2; a
// missing key means "no measured floor", i.e. the strix kernel is taken.
// Measured on gemma-4-26B-A4B bf16, whole step, 2k context, 128 steps, with
// moe_pad on both sides (bench/model/profile_model.py, profiles/moe-gate):
// strix is 11% slower at batch 1 and 6% at batch 2, then 23% faster at 4,
// parity at 8, and faster at 16/32/64. Triton wins only in the tiny range
// where it takes its per-(token, expert) naive path (no moe_align_block_size).
// gemma-4-26B-A4B: w13 N=1408 K=2816, w2 N=2816 K=704 (top_k 8), so a floor
// of 3 tokens is rows>=3 for w13 and rows>=24 for w2.
struct MinRows {
  int64_t n, k, rows;
};
constexpr MinRows kMinRows[] = {
    {1408, 2816, 3},
    {2816, 704, 17},
};

// moe_gemm_w4a8's tile. 64x256 (see moe_gemm_w4a8.hip); STRIX_MOE_W4A8_BLOCK
// =64x128 or 128x128 for tile sweeps.
constexpr Blocks kW4a8Tiles[] = {{64, 256}, {64, 128}, {128, 128}};

// One cached registry query per distinct argument tuple (functools.cache).
template <class Key>
class GeometryCache {
 public:
  template <class Query>
  bool get(const Key& key, Query&& query) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = seen_.find(key);
    if (it != seen_.end()) return it->second;
    const bool ok = query();
    seen_.emplace(key, ok);
    return ok;
  }

 private:
  std::mutex mu_;
  std::map<Key, bool> seen_;
};

using reg_value = registry::Value;

// The geometry moe.py passed to strix.select, keys in its order; act_dtype
// is the w8a8 table's activation_dtype (between dtype and weight_dtype).
registry::Geometry decode_geometry(bool silu_mul, const std::optional<std::string>& act_dtype,
                                   const char* weight_dtype, int64_t weight_bits, const char* quant,
                                   int64_t group, std::string_view activation, int64_t tokens,
                                   int64_t n, int64_t k) {
  registry::Geometry g;
  g.emplace_back("silu_mul", reg_value::boolean(silu_mul));
  g.emplace_back("dtype", reg_value::str("bf16"));
  if (act_dtype) g.emplace_back("activation_dtype", reg_value::str(*act_dtype));
  g.emplace_back("weight_dtype", reg_value::str(weight_dtype));
  g.emplace_back("weight_bits", reg_value::integer(weight_bits));
  g.emplace_back("quant", reg_value::str(quant));
  g.emplace_back("group_size", reg_value::integer(group));
  g.emplace_back("activation", reg_value::str(std::string(activation)));
  g.emplace_back("tokens", reg_value::integer(tokens));
  g.emplace_back("k", reg_value::integer(k));
  g.emplace_back("n", reg_value::integer(n));
  return g;
}

using DecodeKey = std::tuple<bool, int64_t, std::string, int64_t, int64_t, int64_t>;
using W8a8Key = std::tuple<bool, std::string, int64_t, int64_t, int64_t>;

GeometryCache<DecodeKey>& w4_cache() {
  static auto* c = new GeometryCache<DecodeKey>();
  return *c;
}
GeometryCache<W8a8Key>& w8a8_cache() {
  static auto* c = new GeometryCache<W8a8Key>();
  return *c;
}
GeometryCache<DecodeKey>& fp8_cache() {
  static auto* c = new GeometryCache<DecodeKey>();
  return *c;
}

at::TensorOptions like(const Tensor& w) {
  // torch.empty(..., dtype=w.dtype, device=w.device)
  return at::TensorOptions().dtype(w.scalar_type()).device(w.device());
}

// _pad_fp8_rows / _pad_int8_rows: [E, N, K] of `dtype`, K % 512 == 0, packed
// rows -> a view of [E, N, K + 16]; else an alias of w (an op below autograd
// does not hand its input back itself).
Tensor pad_3d_rows(const Tensor& w, at::ScalarType dtype) {
  if (w.dim() != 3 || w.scalar_type() != dtype || w.size(2) % kPadPitchMultiple != 0 ||
      w.stride(1) != w.size(2))
    return w.alias();
  const int64_t e = w.size(0), n = w.size(1), k = w.size(2);
  Tensor buf = at::empty({e, n, k + kFp8RowPad}, like(w));
  Tensor out = buf.slice(2, 0, k);
  out.copy_(w);
  return out;
}

}  // namespace

// ---- environment ----------------------------------------------------------------

std::vector<int64_t> Env::list() const {
  return {bm64_rows,           w4a8_min_tokens,         w4_decode_max_tokens,
          w8a8_decode_max_tokens, w8a8_prefill_min_tokens, fp8_decode_max_tokens};
}

Env env() {
  return {kBm64Rows.get(),
          kW4a8MinTokens.get(),
          clamp_w4(kW4DecodeMaxTokens.get()),
          clamp16(kW8a8DecodeMaxTokens.get()),
          kW8a8PrefillMinTokens.get(),
          clamp16(kFp8DecodeMaxTokens.get())};
}

Env init() {
  env::init("moe");
  return env();
}

// ---- tile policies ---------------------------------------------------------------

Blocks strix_blocks(int64_t tokens) {
  if (tokens <= 2) return {32, 64};
  if (tokens <= 1024) return {64, 128};
  return {128, 128};
}

Blocks rows_blocks(int64_t tokens, int64_t top_k, int64_t num_experts) {
  // Only E / top_k = 32 reaches it past 1024 tokens (Qwen3.6-35B-A3B: E 256,
  // top-8, up to 2048 tokens); gemma-4-26B-A4B and LFM2.5-24B-A2B
  // (E / top_k = 16) cross 64 rows at 1024 tokens, where strix_blocks already
  // switches. Products in 128 bits: Python ints do not overflow.
  const Blocks b = strix_blocks(tokens);
  if (b.bm == 128 && num_experts > 0 &&
      static_cast<__int128>(tokens) * top_k <=
          static_cast<__int128>(kBm64Rows.get()) * num_experts)
    return {64, 128};
  return b;
}

Blocks bf16_blocks(int64_t tokens, int64_t top_k, int64_t num_experts) {
  // rows_blocks' 64x128 tile loses for bf16: Qwen3.6-35B-A3B at 2048 tokens,
  // bench 8.73 ms (64x128) vs 8.45 ms (128x128), in the model 2k prefill
  // 0.60-0.61 s vs 0.57-0.58 s.
  (void)top_k;
  (void)num_experts;
  return strix_blocks(tokens);
}

Blocks fp8_raw_blocks(int64_t tokens, int64_t n, int64_t k) {
  // From bench/kernels/moe_fp8.py --raw (cold weights, padded rows): its
  // cheaper weight decode lets the mid-size tiles win from a few tokens up,
  // and a narrower tile than the bf16-staging kernel's 128x128 at prefill
  // sizes.
  if (const TileRow* r = lookup(kFp8RawBlocks, tokens, n, k)) return {r->bm, r->bn};
  if (tokens <= 8) return {16, 64};
  if (tokens <= 1024) return {64, 64};
  return {64, 128};
}

Blocks fp8_blocks(int64_t tokens) {
  // bench/kernels/moe_fp8.py (cold weights, padded rows, Qwen3.6-35B-A3B-FP8).
  // Decode is a weight stream: 16x64 reaches ~205 GB/s up to 256 tokens
  // (every expert active), 32x64 wins to 1k tokens, and prefill sizes want the
  // 128x128 tile.
  if (tokens <= 256) return {16, 64};
  if (tokens <= 1024) return {32, 64};
  return {128, 128};
}

Blocks wna16_blocks(int64_t tokens, int64_t n, int64_t k) {
  if (const TileRow* r = lookup(kWna16Blocks, tokens, n, k)) return {r->bm, r->bn};
  return strix_blocks(tokens);
}

Blocks w4a8_blocks() {
  const auto spec = env::raw("STRIX_MOE_W4A8_BLOCK");
  if (spec && !spec->empty()) {
    // bm, bn = (int(v) for v in spec.lower().split("x"))
    std::string s = *spec;
    for (char& c : s)
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    std::vector<int64_t> parts;
    size_t start = 0;
    while (true) {
      const size_t x = s.find('x', start);
      const std::string part = s.substr(start, x == std::string::npos ? std::string::npos : x - start);
      const auto v = env::parse_int(part);
      TORCH_CHECK_VALUE(v.has_value(), "invalid literal for int() with base 10: '", part,
                        "' (environment variable STRIX_MOE_W4A8_BLOCK)");
      parts.push_back(*v);
      if (x == std::string::npos) break;
      start = x + 1;
    }
    TORCH_CHECK_VALUE(parts.size() == 2, "STRIX_MOE_W4A8_BLOCK=", *spec,
                      ": expected BMxBN (", parts.size() < 2 ? "not enough" : "too many",
                      " values to unpack)");
    const Blocks b{parts[0], parts[1]};
    for (const Blocks& t : kW4a8Tiles)
      if (t == b) return b;
  }
  return {64, 256};
}

bool min_rows_ok(int64_t rows, int64_t n, int64_t k) {
  int64_t floor = 0;
  for (const MinRows& m : kMinRows)
    if (m.n == n && m.k == k) floor = m.rows;
  return rows >= floor;
}

// ---- pads ------------------------------------------------------------------------

at::Tensor pad_rows(const at::Tensor& w) {
  TORCH_CHECK_VALUE(w.dim() >= 1, "moe_pad_rows: expected at least one dimension");
  // *lead, k = old.shape; store = torch.empty(*lead, k + ROW_PAD);
  // store[..., :k].copy_(old); new = store[..., :k]
  const int64_t k = w.size(-1);
  std::vector<int64_t> sizes(w.sizes().begin(), w.sizes().end());
  sizes.back() = k + kRowPad;
  Tensor store = at::empty(sizes, like(w));
  store.slice(-1, 0, k).copy_(w);
  return store.slice(-1, 0, k);
}

at::Tensor pad_fp8_rows(const at::Tensor& w) { return pad_3d_rows(w, at::kFloat8_e4m3fn); }

at::Tensor pad_int8_rows(const at::Tensor& w) { return pad_3d_rows(w, at::kChar); }

// ---- decode routes: kernel table and layout --------------------------------------

bool w4_decode_geometry(bool silu_mul, int64_t group, std::string_view activation, int64_t tokens,
                        int64_t n, int64_t k) {
  DecodeKey key{silu_mul, group, std::string(activation), tokens, n, k};
  return w4_cache().get(key, [&] {
    return registry::select("moe_w4a16_decode",
                            decode_geometry(silu_mul, std::nullopt, "uint8", 4, "wna16", group,
                                            activation, tokens, n, k)) != nullptr;
  });
}

bool w8a8_decode_geometry(bool silu_mul, std::string_view act_dtype, int64_t tokens, int64_t n,
                          int64_t k) {
  W8a8Key key{silu_mul, std::string(act_dtype), tokens, n, k};
  return w8a8_cache().get(key, [&] {
    return registry::select(
               "moe_w8a8_decode",
               decode_geometry(silu_mul, std::string(act_dtype), "int8", 8, "int8", 0, "silu",
                               tokens, n, k)) !=
           nullptr;
  });
}

bool fp8_decode_geometry(bool silu_mul, int64_t group, std::string_view activation, int64_t tokens,
                         int64_t n, int64_t k) {
  DecodeKey key{silu_mul, group, std::string(activation), tokens, n, k};
  return fp8_cache().get(key, [&] {
    return registry::select("moe_fp8_decode",
                            decode_geometry(silu_mul, std::nullopt, "fp8_e4m3", 8, "fp8", group,
                                            activation, tokens, n, k)) != nullptr;
  });
}

bool aligned16(const at::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

bool decode_aligned(const at::Tensor& x, const at::Tensor& w1, const at::Tensor& w2) {
  bool ok = x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 8 == 0 && aligned16(x);
  for (const Tensor* w : {&w1, &w2}) {
    const int64_t size = w->element_size();
    ok = ok && (w->dim() == 3 && w->stride(2) == 1 && (w->stride(1) * size) % 16 == 0 &&
                (w->stride(0) * size) % 16 == 0 && aligned16(*w));
  }
  return ok;
}

// ---- decode routes: the two moe_decode calls -------------------------------------

namespace {
const OpHandle<void(Tensor&, CT, CT, COT, CT, COT, int64_t, c10::string_view, c10::string_view)>
    kMoeDecode{"strix::moe_decode"};
}  // namespace

void decode_pair(const at::Tensor& cache2_in, const at::Tensor& cache3_in, const at::Tensor& x,
                 const at::Tensor& w1, const at::Tensor& w2, const std::optional<at::Tensor>& s1,
                 const std::optional<at::Tensor>& s2, const at::Tensor& topk_weights,
                 const at::Tensor& topk_ids, std::string_view activation, bool router_w_on_input,
                 std::string_view mode) {
  // tokens, top_k = topk_ids.shape
  TORCH_CHECK_VALUE(topk_ids.dim() == 2, "moe_decode_pair: topk_ids must be [tokens, top_k], got ",
                    topk_ids.dim(), "-D");
  const int64_t top_k = topk_ids.size(1);
  Tensor ids = topk_ids;
  if (ids.scalar_type() != at::kInt || !ids.is_contiguous()) ids = ids.to(at::kInt).contiguous();
  Tensor cache2 = cache2_in;
  if (mode == "fp8_raw") cache2 = cache2.view(at::kHalf);
  kMoeDecode(cache2, x, w1, s1, ids, std::nullopt, top_k, mode, activation);
  std::optional<Tensor> weights;
  if (!router_w_on_input) weights = topk_weights.reshape(-1).to(at::kFloat).contiguous();
  Tensor cache3 = cache3_in;
  kMoeDecode(cache3, cache2, w2, s2, ids, weights, 1, mode, "none");
}

// ---- the same, through the dispatcher --------------------------------------------
namespace call {
namespace {

using IntList = std::vector<int64_t>;
Blocks blocks(const IntList& v) {
  TORCH_CHECK(v.size() == 2, "strix: a MoE tile policy returned ", v.size(), " values, want 2");
  return {v[0], v[1]};
}

const OpHandle<IntList(int64_t)> kStrixBlocks{"strix::moe_strix_blocks"};
const OpHandle<IntList(int64_t, int64_t, int64_t)> kRowsBlocks{"strix::moe_rows_blocks"};
const OpHandle<IntList(int64_t, int64_t, int64_t)> kBf16Blocks{"strix::moe_bf16_blocks"};
const OpHandle<IntList(int64_t, int64_t, int64_t)> kFp8RawBlocks{"strix::moe_fp8_raw_blocks"};
const OpHandle<IntList(int64_t)> kFp8Blocks{"strix::moe_fp8_blocks"};
const OpHandle<IntList(int64_t, int64_t, int64_t)> kWna16Blocks{"strix::moe_wna16_blocks"};
const OpHandle<IntList()> kW4a8Blocks{"strix::moe_w4a8_blocks"};
const OpHandle<bool(int64_t, int64_t, int64_t)> kMinRowsOk{"strix::moe_min_rows_ok"};
const OpHandle<bool(bool, int64_t, c10::string_view, int64_t, int64_t, int64_t)> kW4Geometry{
    "strix::moe_w4_decode_geometry"};
const OpHandle<bool(bool, c10::string_view, int64_t, int64_t, int64_t)> kW8a8Geometry{
    "strix::moe_w8a8_decode_geometry"};
const OpHandle<bool(bool, int64_t, c10::string_view, int64_t, int64_t, int64_t)> kFp8Geometry{
    "strix::moe_fp8_decode_geometry"};
const OpHandle<bool(CT, CT, CT)> kDecodeAligned{"strix::moe_decode_aligned"};
// The C++ signature of the registered kernel (decode_pair_op): typed<>()
// compares it, so the mutable caches are const& here too.
const OpHandle<void(CT, CT, CT, CT, CT, COT, COT, CT, CT, c10::string_view, bool,
                    c10::string_view)>
    kDecodePair{"strix::moe_decode_pair"};

}  // namespace

Blocks strix_blocks(int64_t tokens) { return blocks(kStrixBlocks(tokens)); }
Blocks rows_blocks(int64_t tokens, int64_t top_k, int64_t num_experts) {
  return blocks(kRowsBlocks(tokens, top_k, num_experts));
}
Blocks bf16_blocks(int64_t tokens, int64_t top_k, int64_t num_experts) {
  return blocks(kBf16Blocks(tokens, top_k, num_experts));
}
Blocks fp8_raw_blocks(int64_t tokens, int64_t n, int64_t k) {
  return blocks(kFp8RawBlocks(tokens, n, k));
}
Blocks fp8_blocks(int64_t tokens) { return blocks(kFp8Blocks(tokens)); }
Blocks wna16_blocks(int64_t tokens, int64_t n, int64_t k) {
  return blocks(kWna16Blocks(tokens, n, k));
}
Blocks w4a8_blocks() { return blocks(kW4a8Blocks()); }
bool min_rows_ok(int64_t rows, int64_t n, int64_t k) { return kMinRowsOk(rows, n, k); }
bool w4_decode_geometry(bool silu_mul, int64_t group, std::string_view activation, int64_t tokens,
                        int64_t n, int64_t k) {
  return kW4Geometry(silu_mul, group, activation, tokens, n, k);
}
bool w8a8_decode_geometry(bool silu_mul, std::string_view act_dtype, int64_t tokens, int64_t n,
                          int64_t k) {
  return kW8a8Geometry(silu_mul, act_dtype, tokens, n, k);
}
bool fp8_decode_geometry(bool silu_mul, int64_t group, std::string_view activation, int64_t tokens,
                         int64_t n, int64_t k) {
  return kFp8Geometry(silu_mul, group, activation, tokens, n, k);
}
bool decode_aligned(const at::Tensor& x, const at::Tensor& w1, const at::Tensor& w2) {
  return kDecodeAligned(x, w1, w2);
}
void decode_pair(const at::Tensor& cache2, const at::Tensor& cache3, const at::Tensor& x,
                 const at::Tensor& w1, const at::Tensor& w2, const std::optional<at::Tensor>& s1,
                 const std::optional<at::Tensor>& s2, const at::Tensor& topk_weights,
                 const at::Tensor& topk_ids, std::string_view activation, bool router_w_on_input,
                 std::string_view mode) {
  kDecodePair(cache2, cache3, x, w1, w2, s1, s2, topk_weights, topk_ids, activation,
              router_w_on_input, mode);
}

}  // namespace call

// ---- op kernels ------------------------------------------------------------------
namespace {

std::vector<int64_t> init_op() { return init().list(); }
std::vector<int64_t> strix_blocks_op(int64_t t) { return strix_blocks(t).list(); }
std::vector<int64_t> rows_blocks_op(int64_t t, int64_t top_k, int64_t e) {
  return rows_blocks(t, top_k, e).list();
}
std::vector<int64_t> bf16_blocks_op(int64_t t, int64_t top_k, int64_t e) {
  return bf16_blocks(t, top_k, e).list();
}
std::vector<int64_t> fp8_raw_blocks_op(int64_t t, int64_t n, int64_t k) {
  return fp8_raw_blocks(t, n, k).list();
}
std::vector<int64_t> fp8_blocks_op(int64_t t) { return fp8_blocks(t).list(); }
std::vector<int64_t> wna16_blocks_op(int64_t t, int64_t n, int64_t k) {
  return wna16_blocks(t, n, k).list();
}
std::vector<int64_t> w4a8_blocks_op() { return w4a8_blocks().list(); }
bool w4_geometry_op(bool silu_mul, int64_t group, c10::string_view act, int64_t tokens, int64_t n,
                    int64_t k) {
  return w4_decode_geometry(silu_mul, group, act, tokens, n, k);
}
bool w8a8_geometry_op(bool silu_mul, c10::string_view act_dtype, int64_t tokens, int64_t n,
                      int64_t k) {
  return w8a8_decode_geometry(silu_mul, act_dtype, tokens, n, k);
}
bool fp8_geometry_op(bool silu_mul, int64_t group, c10::string_view act, int64_t tokens, int64_t n,
                     int64_t k) {
  return fp8_decode_geometry(silu_mul, group, act, tokens, n, k);
}
void decode_pair_op(const Tensor& cache2, const Tensor& cache3, CT x, CT w1, CT w2, COT s1, COT s2,
                    CT topk_weights, CT topk_ids, c10::string_view activation,
                    bool router_w_on_input, c10::string_view mode) {
  decode_pair(cache2, cache3, x, w1, w2, s1, s2, topk_weights, topk_ids, activation,
              router_w_on_input, mode);
}

// strix._C.MOE_ROW_PAD / MOE_FP8_ROW_PAD: strix_vllm.moe.ROW_PAD / FP8_ROW_PAD.
void add_moe_common(pybind11::module_& m) {
  m.attr("MOE_ROW_PAD") = kRowPad;
  m.attr("MOE_FP8_ROW_PAD") = kFp8RowPad;
}

}  // namespace
}  // namespace strix::moe

STRIX_PY_REGISTER(strix::moe::add_moe_common);

TORCH_LIBRARY_FRAGMENT(strix, m) {
  // Re-reads the MoE environment variables (group "moe"; see moe_common.h)
  // and returns [bm64_rows, w4a8_min_tokens, w4_decode_max_tokens,
  // w8a8_decode_max_tokens, w8a8_prefill_min_tokens, fp8_decode_max_tokens].
  // strix_vllm.moe calls it at import.
  m.def("moe_init() -> int[]");
  // Tile policies: [block_m, block_n]. Small separate ops so that a hot-A/B
  // candidate can override one (key CompositeExplicitAutograd: no tensors).
  m.def("moe_strix_blocks(int tokens) -> int[]");
  m.def("moe_rows_blocks(int tokens, int top_k, int num_experts) -> int[]");
  m.def("moe_bf16_blocks(int tokens, int top_k, int num_experts) -> int[]");
  m.def("moe_fp8_raw_blocks(int tokens, int n=0, int k=0) -> int[]");
  m.def("moe_fp8_blocks(int tokens) -> int[]");
  m.def("moe_wna16_blocks(int tokens, int n, int k) -> int[]");
  m.def("moe_w4a8_blocks() -> int[]");
  // The measured floor: whether the strix expert GEMM beats Triton.
  m.def("moe_min_rows_ok(int rows, int n, int k) -> bool");
  // Expert-row pads, at load. moe_pad_rows always copies; the fp8 / int8 pads
  // return w itself when it does not need one.
  m.def("moe_pad_rows(Tensor w) -> Tensor");
  // An alias of w when it needs no pad (pad_3d_rows), else a fresh buffer.
  m.def("moe_pad_fp8_rows(Tensor(a) w) -> Tensor(a)");
  m.def("moe_pad_int8_rows(Tensor(a) w) -> Tensor(a)");
  // Decode routes: the kernel table (one registry query per distinct
  // arguments) and moe_decode's layout.
  m.def(
      "moe_w4_decode_geometry(bool silu_mul, int group, str activation, int tokens, int n, "
      "int k) -> bool");
  m.def(
      "moe_w8a8_decode_geometry(bool silu_mul, str act_dtype, int tokens, int n, int k) -> bool");
  m.def(
      "moe_fp8_decode_geometry(bool silu_mul, int group, str activation, int tokens, int n, "
      "int k) -> bool");
  m.def("moe_decode_aligned(Tensor x, Tensor w1, Tensor w2) -> bool");
  // Both moe_decode calls of a decode route (mode "fp8_raw" or "w4"): w13
  // into cache2 [slots, N / 2], w2 into cache3 [slots, K]; moe_sum stays
  // with the caller.
  m.def(
      "moe_decode_pair(Tensor(a!) cache2, Tensor(b!) cache3, Tensor x, Tensor w1, Tensor w2, "
      "Tensor? s1, Tensor? s2, Tensor topk_weights, Tensor topk_ids, str activation, "
      "bool router_w_on_input, str mode) -> ()");
}

// Every backend, Meta included: plain ATen calls and ops through the
// dispatcher. Ops without a tensor argument dispatch to this key.
TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  namespace mc = strix::moe;
  m.impl("moe_init", &mc::init_op);
  m.impl("moe_strix_blocks", &mc::strix_blocks_op);
  m.impl("moe_rows_blocks", &mc::rows_blocks_op);
  m.impl("moe_bf16_blocks", &mc::bf16_blocks_op);
  m.impl("moe_fp8_raw_blocks", &mc::fp8_raw_blocks_op);
  m.impl("moe_fp8_blocks", &mc::fp8_blocks_op);
  m.impl("moe_wna16_blocks", &mc::wna16_blocks_op);
  m.impl("moe_w4a8_blocks", &mc::w4a8_blocks_op);
  m.impl("moe_min_rows_ok", &mc::min_rows_ok);
  m.impl("moe_pad_rows", &mc::pad_rows);
  m.impl("moe_pad_fp8_rows", &mc::pad_fp8_rows);
  m.impl("moe_pad_int8_rows", &mc::pad_int8_rows);
  m.impl("moe_w4_decode_geometry", &mc::w4_geometry_op);
  m.impl("moe_w8a8_decode_geometry", &mc::w8a8_geometry_op);
  m.impl("moe_fp8_decode_geometry", &mc::fp8_geometry_op);
  m.impl("moe_decode_aligned", &mc::decode_aligned);
  m.impl("moe_decode_pair", &mc::decode_pair_op);
}

// Test hooks (tests/test_moe_common.py): C++ callers of the policy ops and of
// moe_decode_pair through strix::moe::call, so a test sees a dispatcher
// override reach C++ as it will reach the phase-2 family ops.
TORCH_LIBRARY_FRAGMENT(strix_testing, m) {
  m.def("moe_call_bf16_blocks(int tokens, int top_k, int num_experts) -> int[]");
  m.def("moe_call_min_rows_ok(int rows, int n, int k) -> bool");
  m.def(
      "moe_call_decode_pair(Tensor(a!) cache2, Tensor(b!) cache3, Tensor x, Tensor w1, "
      "Tensor w2, Tensor? s1, Tensor? s2, Tensor topk_weights, Tensor topk_ids, str activation, "
      "bool router_w_on_input, str mode) -> ()");
}

TORCH_LIBRARY_IMPL(strix_testing, CompositeExplicitAutograd, m) {
  m.impl("moe_call_bf16_blocks", [](int64_t t, int64_t top_k, int64_t e) {
    return strix::moe::call::bf16_blocks(t, top_k, e).list();
  });
  m.impl("moe_call_min_rows_ok", [](int64_t rows, int64_t n, int64_t k) {
    return strix::moe::call::min_rows_ok(rows, n, k);
  });
  m.impl("moe_call_decode_pair",
         [](const at::Tensor& c2, const at::Tensor& c3, const at::Tensor& x, const at::Tensor& w1,
            const at::Tensor& w2, const std::optional<at::Tensor>& s1,
            const std::optional<at::Tensor>& s2, const at::Tensor& tw, const at::Tensor& ids,
            c10::string_view act, bool rw, c10::string_view mode) {
           strix::moe::call::decode_pair(c2, c3, x, w1, w2, s1, s2, tw, ids, act, rw, mode);
         });
}
