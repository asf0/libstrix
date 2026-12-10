// SPDX-License-Identifier: GPL-3.0-only
// The part of the MoE plugin every expert family shares (the old shared half
// of python/strix_vllm/moe.py; tests/legacy/moe.py is the frozen original):
// tile policies, the measured performance floor, the import-time environment
// snapshot, the expert-row pads, the decode routes' kernel-table and layout
// checks, and the two moe_decode calls of the decode routes.
//
// Each piece is also a torch.ops.strix op (moe_common.cpp), so the Python
// families call it there and a hot-A/B candidate can override it at the
// dispatcher (bench/model/hot_candidates/_override.py). The policy ops take
// no tensor, so their kernel (and an override) sits at the
// CompositeExplicitAutograd key: Override("strix", "CompositeExplicitAutograd").
//
// For C++ family ops (phase 2): call the policies, the checks and
// decode_pair through `strix::moe::call::*` (the dispatcher), not the plain
// functions, so those overrides keep reaching the family op as they reach
// the Python code today. The plain functions are the implementations.
//
// Ported line by line: same arithmetic (Python ints, so products are taken
// without overflow), same thresholds, same allocations and kernel order.
#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace strix::moe {

// ---- constants ---------------------------------------------------------------

// moe_pad: bf16 expert rows get this many extra elements of pitch. Packed rows
// of 2048 / 512 bf16 are 4 KiB / 1 KiB apart, so the rows a GEMM tile reads
// together camp on the same DRAM channels (1.2-1.45x on Triton's fused_moe at
// prefill sizes); (K + 64) * 2 bytes has a small power-of-two factor.
inline constexpr int64_t kRowPad = 64;
// Bytes added to each FP8 (and int8) expert weight row whose pitch is a
// multiple of 512 B (K = 2048 for w13, 512 for w2): such rows land on the same
// DRAM channels in lockstep. Qwen3.6-35B-A3B-FP8's w13 GEMM streamed 38 GB/s at
// one token and 4.5x that with a 16-byte pad (bench/kernels/moe_fp8.py --pad);
// 16 keeps the 16-byte vector loads aligned.
inline constexpr int64_t kFp8RowPad = 16;
inline constexpr int64_t kPadPitchMultiple = 512;
// The decode kernels' batch limit (moe_decode fp8_raw, moe_w8a8_decode).
inline constexpr int64_t kDecodeKernelMaxTokens = 16;
// moe_decode mode "w4": its streaming kernel routes any batch; the kernel
// table's token range per shape is where it beats moe_gemm_w4a16.
inline constexpr int64_t kW4DecodeKernelMaxTokens = 128;

// ---- the environment snapshot ------------------------------------------------
//
// Read when strix_vllm.moe is imported (it calls torch.ops.strix.moe_init()),
// as the module-level reads of moe.py were, with each variable's own parse:
//   STRIX_MOE_BM64_ROWS               int(get(X, "64"))              strict
//   STRIX_MOE_W4A8_MIN_TOKENS         int(get(X, "1024"))            strict
//   STRIX_MOE_W4_DECODE_MAX_TOKENS    min(128, int(get(X) or 128))   empty = 128
//   STRIX_MOE_W8A8_DECODE_MAX_TOKENS  min(16, int(get(X, "16")))     strict
//   STRIX_MOE_W8A8_PREFILL_MIN_TOKENS int(get(X, "1024"))            strict
//   STRIX_MOE_FP8_DECODE_MAX_TOKENS   min(16, int(get(X, "8")))      strict
// Group "moe" of env::Var (dispatch_init("moe") re-reads it too). Nothing
// read means read at first use. STRIX_MOE_W4A8_BLOCK is read on every
// w4a8_blocks() call, as before.
struct Env {
  int64_t bm64_rows;
  int64_t w4a8_min_tokens;
  int64_t w4_decode_max_tokens;     // clamped to 128
  int64_t w8a8_decode_max_tokens;   // clamped to 16
  int64_t w8a8_prefill_min_tokens;
  int64_t fp8_decode_max_tokens;    // clamped to 16
  // In moe_init()'s int[] order.
  std::vector<int64_t> list() const;
};
// The values now (read at first use if moe_init never ran).
Env env();
// Re-reads the group (raises ValueError as int() did for a bad value) and
// returns it: the strix::moe_init op.
Env init();

// ---- tile policies -------------------------------------------------------------

struct Blocks {
  int64_t bm, bn;
  std::vector<int64_t> list() const { return {bm, bn}; }
  bool operator==(const Blocks& o) const { return bm == o.bm && bn == o.bn; }
};

// (block_m, block_n) for both GEMMs, from bench/kernels/moe_gemm.py on
// Qwen3.6-35B-A3B shapes. Both GEMMs share one alignment, so one block_m.
Blocks strix_blocks(int64_t tokens);
// strix_blocks, but above 1024 tokens the 64x128 tile while the mean rows per
// expert (tokens * top_k / E) stay at or below STRIX_MOE_BM64_ROWS.
Blocks rows_blocks(int64_t tokens, int64_t top_k, int64_t num_experts);
// moe_gemm_bf16's tile: strix_blocks (rows_blocks' 64x128 loses for bf16).
Blocks bf16_blocks(int64_t tokens, int64_t top_k, int64_t num_experts);
// moe_gemm_fp8_raw's tile; (n, k) is the w13 shape, keyed models carry their
// own rows.
Blocks fp8_raw_blocks(int64_t tokens, int64_t n, int64_t k);
// moe_gemm_fp8's (bf16-staging) tile.
Blocks fp8_blocks(int64_t tokens);
// moe_gemm_w4a16's tile; (n, k) the logical w13 shape.
Blocks wna16_blocks(int64_t tokens, int64_t n, int64_t k);
// moe_gemm_w4a8's tile: 64x256, or STRIX_MOE_W4A8_BLOCK ("64x128",
// "128x128"; read per call; a malformed value raises ValueError, an unbuilt
// tile is ignored).
Blocks w4a8_blocks();
// Whether the strix expert GEMM beats Triton at (rows, n, k): rows at or
// above the measured floor of (n, k); no floor for an unmeasured shape.
bool min_rows_ok(int64_t rows, int64_t n, int64_t k);

// ---- expert-row pads (load time) ------------------------------------------------

// [..., K] -> the same values as a view [..., :K] of a fresh [..., K + 64]
// buffer (moe_pad; the Parameter surgery stays in Python).
at::Tensor pad_rows(const at::Tensor& w);
// [E, N, K] float8_e4m3fn with K % 512 == 0 and packed rows -> a view of
// [E, N, K + 16]; anything else is returned as is (the same tensor).
at::Tensor pad_fp8_rows(const at::Tensor& w);
// The same for int8 experts.
at::Tensor pad_int8_rows(const at::Tensor& w);

// ---- decode routes: kernel table and layout -----------------------------------
//
// Whether a row of the kernel table (csrc/registry/kernels.py) takes this
// GEMM. Each distinct query goes to the registry once and its answer is kept
// (functools.cache did this in Python), so strix.selections() lists it once.

// moe_w4a16_decode (moe_decode mode "w4").
bool w4_decode_geometry(bool silu_mul, int64_t group, std::string_view activation, int64_t tokens,
                        int64_t n, int64_t k);
// moe_w8a8_decode.
bool w8a8_decode_geometry(bool silu_mul, std::string_view act_dtype, int64_t tokens, int64_t n,
                          int64_t k);
// moe_fp8_decode (moe_decode mode "fp8_raw").
bool fp8_decode_geometry(bool silu_mul, int64_t group, std::string_view activation, int64_t tokens,
                         int64_t n, int64_t k);

// t.data_ptr() % 16 == 0 (meta tensors: the byte offset in their storage).
bool aligned16(const at::Tensor& t);
// moe_decode's layout needs: unit K stride, 16-byte aligned weight rows and
// activation rows.
bool decode_aligned(const at::Tensor& x, const at::Tensor& w1, const at::Tensor& w2);

// ---- decode routes: the two moe_decode calls ------------------------------------
//
// Both expert GEMMs on moe_decode (<= 16 tokens, mode "fp8_raw" or "w4"),
// routed from topk_ids (no moe_align_block_size): w13 into cache2 [slots,
// N / 2] (viewed as fp16 for fp8_raw: the fused activation reaches w2 as fp16,
// as moe_gemm_fp8_raw does), w2 into cache3 [slots, K] with the routing
// weights (none when they were applied to the input). Ids outside [0, E)
// (vLLM's -1 for CUDA-graph and DP padding tokens) get zero rows. vLLM's
// moe_sum over cache3 stays with the caller (strix_vllm.moe._run_decode).
void decode_pair(const at::Tensor& cache2, const at::Tensor& cache3, const at::Tensor& x,
                 const at::Tensor& w1, const at::Tensor& w2, const std::optional<at::Tensor>& s1,
                 const std::optional<at::Tensor>& s2, const at::Tensor& topk_weights,
                 const at::Tensor& topk_ids, std::string_view activation, bool router_w_on_input,
                 std::string_view mode);

// ---- the same, through the dispatcher (for C++ family ops) ----------------------
namespace call {
Blocks strix_blocks(int64_t tokens);
Blocks rows_blocks(int64_t tokens, int64_t top_k, int64_t num_experts);
Blocks bf16_blocks(int64_t tokens, int64_t top_k, int64_t num_experts);
Blocks fp8_raw_blocks(int64_t tokens, int64_t n, int64_t k);
Blocks fp8_blocks(int64_t tokens);
Blocks wna16_blocks(int64_t tokens, int64_t n, int64_t k);
Blocks w4a8_blocks();
bool min_rows_ok(int64_t rows, int64_t n, int64_t k);
bool w4_decode_geometry(bool silu_mul, int64_t group, std::string_view activation, int64_t tokens,
                        int64_t n, int64_t k);
bool w8a8_decode_geometry(bool silu_mul, std::string_view act_dtype, int64_t tokens, int64_t n,
                          int64_t k);
bool fp8_decode_geometry(bool silu_mul, int64_t group, std::string_view activation, int64_t tokens,
                         int64_t n, int64_t k);
bool decode_aligned(const at::Tensor& x, const at::Tensor& w1, const at::Tensor& w2);
void decode_pair(const at::Tensor& cache2, const at::Tensor& cache3, const at::Tensor& x,
                 const at::Tensor& w1, const at::Tensor& w2, const std::optional<at::Tensor>& s1,
                 const std::optional<at::Tensor>& s2, const at::Tensor& topk_weights,
                 const at::Tensor& topk_ids, std::string_view activation, bool router_w_on_input,
                 std::string_view mode);
}  // namespace call

}  // namespace strix::moe
