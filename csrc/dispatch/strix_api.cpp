// SPDX-License-Identifier: GPL-3.0-only
// The functions of python/strix/__init__.py that wrap one kernel op (alloc
// workspaces, convert cu_seqlens, derive tile counts, call the kernel), as
// composite ops: torch.ops.strix.<name>. `strix.<name>` in Python is that op.
// Each schema keeps the argument names, order and defaults of the Python
// function it replaces, so strix.attn_prefill(..., num_splits=4) still works.
//
// Ported line by line from tests/legacy/strix_init.py (the frozen original):
// same arithmetic, same allocations (shape, dtype, device, strides), same
// kernel-call order. The kernels are called through the dispatcher (OpHandle),
// so a dispatcher-level override (hot-A/B) still reaches them. The ops run on
// every backend (CompositeExplicitAutograd) and have no Meta kernel of their
// own: under FakeTensorMode they run as written and reach the kernels' fakes.
// They read sizes, so a symbolic first dimension is not supported (vLLM calls
// them from inside opaque ops, never from traced code).
//
// Names the Python function shared with a kernel op (a different signature
// under the same torch.ops.strix name): gdn_gated_rmsnorm_h128_bf16 (the op
// is gdn_gated_rmsnorm, activation a string), npu_chain_pack_a and
// npu_chain_epilogue (npu_chain_pack, npu_chain_apply_epilogue; the Python
// functions pick the _ptr form for an (address, bytes) tuple).
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include "dispatch/common.h"
#include "dispatch/pymodule.h"

namespace strix {
namespace {

using at::Tensor;
using OptTensor = std::optional<at::Tensor>;
using CT = const at::Tensor&;
using COT = const std::optional<at::Tensor>&;

// csrc/attn/mla_prefill_bf16.hip kBM, csrc/gdn kda_chunk kWsElems.
constexpr int64_t kMlaPrefillQk = 192;
constexpr int64_t kMlaPrefillV = 128;
constexpr int64_t kMlaPrefillBlockM = 128;  // queries per workgroup
constexpr int64_t kKdaWsElems = 4 * 64 * 128 + 64 * 64;  // bf16 per (chunk, head)

// Python's // and % on ints (rounding toward -inf).
int64_t py_floordiv(int64_t a, int64_t b) {
  int64_t q = a / b;
  return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}
int64_t py_mod(int64_t a, int64_t b) { return a - py_floordiv(a, b) * b; }

// torch.empty(shape, dtype=dtype, device=device)
Tensor empty_on(at::IntArrayRef shape, at::ScalarType dtype, c10::Device device) {
  return at::empty(shape, at::TensorOptions().dtype(dtype).device(device));
}

// (cu[1:] - cu[:-1] + chunk - 1) // chunk, cumulated into zeros_like(cu)[1:]
// (a tile/chunk offset table).
Tensor offsets_of(const Tensor& cu, int64_t per) {
  TORCH_CHECK(cu.dim() == 1 && cu.numel() >= 1,
              "strix: cu_seqlens must be a non-empty 1-D tensor");
  Tensor counts = at::floor_divide(cu.slice(0, 1) - cu.slice(0, 0, -1) + (per - 1), per);
  Tensor offsets = at::zeros_like(cu);
  Tensor tail = offsets.slice(0, 1);
  at::cumsum_out(tail, counts, 0);
  return offsets;
}

// ---- kernels (torch_ops.cpp), through the dispatcher -------------------------

const OpHandle<void(Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, CT, CT, CT, CT, CT, CT, CT, CT,
                    int64_t, double)>
    kGdnChunk{"strix::gdn_chunk_fwd_k128_v128_c64_bf16"};

const OpHandle<void(Tensor&, CT, CT, CT, CT, CT, CT, CT, CT, double, int64_t, int64_t, int64_t,
                    int64_t)>
    kAttnRows{"strix::attn_rows_q8"};

const OpHandle<void(Tensor&, CT, CT, CT, COT, COT, CT, CT, CT, CT, int64_t, double, int64_t,
                    int64_t, COT, int64_t, int64_t)>
    kAttnPrefill{"strix::attn_prefill_bf16"};

const OpHandle<void(Tensor&, CT, CT, CT, CT, CT, CT, CT, int64_t, double)> kAttnPrefill32{
    "strix::attn_prefill32_bf16"};

const OpHandle<void(Tensor&, CT, CT, CT, CT, CT, double, int64_t, int64_t, COT, COT, COT)>
    kAttnDecode{"strix::attn_decode_bf16"};

const OpHandle<void(Tensor&, CT, CT, COT, Tensor&, CT, CT, COT, bool)> kConv1d{
    "strix::gdn_causal_conv1d_w4_bf16"};

const OpHandle<void(Tensor&, CT, CT, COT, Tensor&, int64_t, COT, COT, COT, COT, COT, COT, int64_t)>
    kShortConv{"strix::short_conv_bf16"};

const OpHandle<void(Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, CT, CT, CT, CT, CT, double)>
    kPostConv{"strix::gdn_post_conv_bf16"};

const OpHandle<void(Tensor&, COT, CT, CT, CT, CT, CT, int64_t, double, bool)> kMlaPrefill{
    "strix::mla_prefill_bf16"};

const OpHandle<void(Tensor&, Tensor&, COT, COT, Tensor&, Tensor&, CT, CT, CT, CT, CT, COT, CT, CT,
                    CT, CT, CT, int64_t, double, double)>
    kKdaChunk{"strix::kda_chunk_fwd_k128_v128_c64_bf16"};

const OpHandle<Tensor(CT, CT, CT, double, int64_t)> kGatedRmsnorm{
    "strix::gdn_gated_rmsnorm_h128_bf16"};

const OpHandle<void(CT, Tensor&, int64_t, Tensor&)> kPackA{"strix::npu_chain_pack_a"};
const OpHandle<void(CT, int64_t, int64_t, int64_t, Tensor&)> kPackAPtr{
    "strix::npu_chain_pack_a_ptr"};
const OpHandle<void(CT, int64_t, int64_t, CT, CT, Tensor&, int64_t, int64_t, int64_t, int64_t,
                    int64_t, bool)>
    kEpilogue{"strix::npu_chain_epilogue"};
const OpHandle<void(int64_t, int64_t, int64_t, int64_t, CT, CT, Tensor&, int64_t, int64_t, int64_t,
                    int64_t, int64_t, bool)>
    kEpiloguePtr{"strix::npu_chain_epilogue_ptr"};

// ---- ops ----------------------------------------------------------------------

std::tuple<Tensor, Tensor> gdn_chunk_fwd(CT q, CT k, CT v, CT g, CT beta, CT initial_state,
                                         CT cu_seqlens, std::optional<double> scale, COT out,
                                         const std::optional<c10::List<Tensor>>& workspace) {
  TORCH_CHECK(!workspace || workspace->size() == 3,
              "strix::gdn_chunk_fwd: workspace is (a, p, gc), got ", workspace->size(), " tensors");
  Tensor cu = cu_seqlens.to(at::kInt);
  Tensor offsets = offsets_of(cu, 64);
  int64_t max_chunks = py_floordiv(q.size(0) + 63, 64) + cu.numel() - 1;
  Tensor o = out ? *out : at::empty_like(v);
  Tensor final_state =
      empty_on(initial_state.sizes(), initial_state.scalar_type(), v.device());
  Tensor ws_a, ws_p, ws_gc;
  if (!workspace) {
    std::vector<int64_t> shape{max_chunks, v.size(1), 64, 64};
    ws_a = v.new_empty(shape);
    ws_p = v.new_empty(shape);
    ws_gc = v.new_empty({max_chunks, v.size(1), 64}, at::TensorOptions().dtype(at::kFloat));
  } else {
    ws_a = (*workspace)[0];
    ws_p = (*workspace)[1];
    ws_gc = (*workspace)[2];
  }
  Tensor g32 = g.to(at::kFloat).contiguous();
  Tensor beta32 = beta.to(at::kFloat).contiguous();
  kGdnChunk(o, final_state, ws_a, ws_p, ws_gc, q, k, v, g32, beta32, initial_state, cu, offsets,
            max_chunks, scale ? *scale : std::pow(static_cast<double>(q.size(-1)), -0.5));
  return {o, final_state};
}

Tensor attn_prefill(CT out, CT q, CT key_cache, CT value_cache, CT cu_seqlens_q, CT seq_lens,
                    CT block_table, double scale, int64_t num_splits, int64_t window_left,
                    COT k_scale, COT v_scale, COT sinks, int64_t split_keys, int64_t pack_tiles) {
  Tensor cu = cu_seqlens_q.to(at::kInt);
  int64_t max_tiles = py_floordiv(q.size(0) + 15, 16) + cu.numel() - 1;
  Tensor out_ = out;
  Tensor sl = seq_lens.to(at::kInt);
  Tensor bt = block_table.to(at::kInt);
  // tile_offsets: the kernel derives the tiles from cu
  kAttnPrefill(out_, q, key_cache, value_cache, k_scale, v_scale, cu, sl, bt, cu, max_tiles, scale,
               num_splits, window_left, sinks, split_keys, pack_tiles);
  return out;
}

Tensor attn_prefill32(CT out, CT q, CT key_cache, CT value_cache, CT cu_seqlens_q, CT seq_lens,
                      CT block_table, double scale) {
  Tensor cu = cu_seqlens_q.to(at::kInt);
  Tensor offsets = offsets_of(cu, 16);
  int64_t max_tiles = py_floordiv(q.size(0) + 15, 16) + cu.numel() - 1;
  Tensor out_ = out;
  Tensor sl = seq_lens.to(at::kInt);
  Tensor bt = block_table.to(at::kInt);
  kAttnPrefill32(out_, q, key_cache, value_cache, cu, sl, bt, offsets, max_tiles, scale);
  return out;
}

Tensor attn_decode(CT out, CT q, CT key_cache, CT value_cache, CT seq_lens, CT block_table,
                   double scale, int64_t num_splits, int64_t window_left, COT k_scale, COT v_scale,
                   COT sinks) {
  Tensor out_ = out;
  Tensor sl = seq_lens.to(at::kInt);
  Tensor bt = block_table.to(at::kInt);
  kAttnDecode(out_, q, key_cache, value_cache, sl, bt, scale, num_splits, window_left, k_scale,
              v_scale, sinks);
  return out;
}

Tensor attn_rows(CT out, CT q, CT key_cache, CT value_cache, CT k_scale, CT v_scale,
                 CT cu_seqlens_q, CT seq_lens, CT block_table, double scale, int64_t rows,
                 int64_t num_splits, int64_t split_keys, int64_t window_left) {
  Tensor out_ = out;
  Tensor cu = cu_seqlens_q.to(at::kInt);
  Tensor sl = seq_lens.to(at::kInt);
  Tensor bt = block_table.to(at::kInt);
  kAttnRows(out_, q, key_cache, value_cache, k_scale, v_scale, cu, sl, bt, scale, rows, num_splits,
            split_keys, window_left);
  return out;
}

Tensor gdn_gated_rmsnorm(CT x, CT z, CT weight, double eps, c10::string_view activation) {
  int64_t act = activation == "sigmoid" ? 1 : 0;
  return kGatedRmsnorm(x, z, weight, eps, act);
}

Tensor gdn_causal_conv1d(CT x, CT weight, COT bias, CT conv_states, CT cu_seqlens,
                         CT cache_indices, COT has_initial_state, bool silu) {
  Tensor out = empty_on(x.sizes(), x.scalar_type(), x.device());
  Tensor conv_states_ = conv_states;
  kConv1d(out, x, weight, bias, conv_states_, cu_seqlens, cache_indices, has_initial_state, silu);
  return out;
}

Tensor short_conv(CT bcx, CT weight, COT bias, CT conv_states, int64_t num_decode_tokens,
                  COT idx_d, COT qsl_d, COT num_accepted, COT qsl_p, COT idx_p, COT has_init_p,
                  COT out, int64_t tok_per_block) {
  Tensor y = out ? *out : bcx.new_empty({bcx.size(0), weight.size(0)});
  Tensor conv_states_ = conv_states;
  kShortConv(y, bcx, weight, bias, conv_states_, num_decode_tokens, idx_d, qsl_d, num_accepted,
             qsl_p, idx_p, has_init_p, tok_per_block);
  return y;
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> gdn_post_conv(CT conv, CT a, CT b, CT a_log,
                                                                 CT dt_bias, int64_t num_k_heads,
                                                                 double eps) {
  int64_t t = conv.size(0), hv = a_log.numel();
  Tensor q = conv.new_empty({t, num_k_heads, 128});
  Tensor k = conv.new_empty({t, num_k_heads, 128});
  Tensor v = conv.new_empty({t, hv, 128});
  Tensor g = conv.new_empty({t, hv}, at::TensorOptions().dtype(at::kFloat));
  Tensor beta = conv.new_empty({t, hv}, at::TensorOptions().dtype(at::kFloat));
  Tensor a_log32 = a_log.to(at::kFloat);
  Tensor dt_bias32 = dt_bias.to(at::kFloat);
  kPostConv(q, k, v, g, beta, conv, a, b, a_log32, dt_bias32, eps);
  return {q, k, v, g, beta};
}

std::tuple<Tensor, OptTensor> mla_prefill(CT q, CT k, CT v, CT cu_seqlens_q, CT cu_seqlens_k,
                                          double scale, bool causal, bool return_lse, COT out) {
  int64_t tq = q.size(0), heads = q.size(1);
  Tensor o = out ? *out : q.new_empty({tq, heads, kMlaPrefillV});
  OptTensor lse;
  if (return_lse) lse = empty_on({heads, tq}, at::kFloat, q.device());
  int64_t nseq = cu_seqlens_q.numel() - 1;
  Tensor cu_q = cu_seqlens_q.scalar_type() == at::kInt ? cu_seqlens_q : cu_seqlens_q.to(at::kInt);
  Tensor cu_k = cu_seqlens_k.scalar_type() == at::kInt ? cu_seqlens_k : cu_seqlens_k.to(at::kInt);
  int64_t max_tiles = py_floordiv(tq + kMlaPrefillBlockM - 1, kMlaPrefillBlockM) + nseq;
  if (tq != 0 && nseq != 0) {
    kMlaPrefill(o, lse, q, k, v, cu_q.contiguous(), cu_k.contiguous(), max_tiles, scale, causal);
  } else if (lse) {
    lse->fill_(-std::numeric_limits<double>::infinity());
  }
  return {o, lse};
}

std::tuple<Tensor, Tensor> kda_chunk_fwd(CT q, CT k, CT v, CT raw_g, CT raw_beta, CT A_log,
                                         CT dt_bias, double lower_bound, CT initial_state,
                                         CT cu_seqlens, std::optional<double> scale, COT v_scale,
                                         COT checkpoint_state, COT checkpoint_offsets, COT out) {
  int64_t tokens = q.size(0), heads = q.size(1);
  Tensor cu = cu_seqlens.scalar_type() == at::kInt ? cu_seqlens : cu_seqlens.to(at::kInt);
  cu = cu.contiguous();
  int64_t nseq = cu.numel() - 1;
  Tensor offsets = offsets_of(cu, 64);
  int64_t max_chunks = py_floordiv(tokens + 63, 64) + nseq;
  Tensor o = out ? *out : q.new_empty({tokens, heads, 128});
  Tensor final_state = empty_on({nseq, heads, 128, 128}, at::kFloat, q.device());
  int64_t slots = std::max<int64_t>(max_chunks, 1) * heads;
  Tensor ws = q.new_empty({slots * kKdaWsElems});
  Tensor egl = empty_on({slots * 128}, at::kFloat, q.device());
  OptTensor ckpt_offsets = checkpoint_offsets;
  if (ckpt_offsets && ckpt_offsets->scalar_type() != at::kInt)
    ckpt_offsets = ckpt_offsets->to(at::kInt);
  OptTensor ckpt_offsets_c = ckpt_offsets ? OptTensor(ckpt_offsets->contiguous()) : std::nullopt;
  Tensor a_log32 = A_log.to(at::kFloat).contiguous().reshape(-1);
  Tensor dt_bias32 = dt_bias.to(at::kFloat).contiguous().reshape(-1);
  Tensor init = initial_state.contiguous();
  kKdaChunk(o, final_state, checkpoint_state, ckpt_offsets_c, ws, egl, q, k, v, raw_g, raw_beta,
            v_scale, a_log32, dt_bias32, init, cu, offsets, tokens != 0 ? max_chunks : 0,
            scale ? *scale : std::pow(static_cast<double>(q.size(-1)), -0.5), lower_bound);
  return {o, final_state};
}

int64_t npu_chain_a_bytes(int64_t padded_rows) {
  int64_t last = py_floordiv(padded_rows, 16) - 1;
  return (40 * py_floordiv(last, 12) + 2 * py_floordiv(py_mod(last, 12) * 40, 24) + 40) * 12288;
}

Tensor npu_chain_pack(CT x, CT arena, int64_t padded_rows, COT a_scale) {
  Tensor scale = a_scale ? *a_scale : empty_on({x.size(0)}, at::kFloat, x.device());
  Tensor arena_ = arena;
  kPackA(x, arena_, padded_rows, scale);
  return scale;
}

Tensor npu_chain_pack_ptr(CT x, int64_t arena_ptr, int64_t arena_len, int64_t padded_rows,
                          COT a_scale) {
  Tensor scale = a_scale ? *a_scale : empty_on({x.size(0)}, at::kFloat, x.device());
  kPackAPtr(x, arena_ptr, arena_len, padded_rows, scale);
  return scale;
}

Tensor epilogue_out(COT out, int64_t rows, int64_t n, bool accumulate, c10::Device device) {
  if (out) return *out;
  TORCH_CHECK(!accumulate, "accumulate needs an out tensor");
  return empty_on({rows, n}, at::kBFloat16, device);
}

Tensor npu_chain_apply_epilogue(CT c16, int64_t pitch, int64_t shift, CT a_scale, CT b_scale,
                                int64_t rows, int64_t n, int64_t c_col, COT out, int64_t row_off,
                                int64_t col_off, bool accumulate) {
  Tensor o = epilogue_out(out, rows, n, accumulate, a_scale.device());
  kEpilogue(c16, pitch, shift, a_scale, b_scale, o, rows, n, c_col, row_off, col_off, accumulate);
  return o;
}

Tensor npu_chain_apply_epilogue_ptr(int64_t c_ptr, int64_t c_len, int64_t pitch, int64_t shift,
                                    CT a_scale, CT b_scale, int64_t rows, int64_t n, int64_t c_col,
                                    COT out, int64_t row_off, int64_t col_off, bool accumulate) {
  Tensor o = epilogue_out(out, rows, n, accumulate, a_scale.device());
  kEpiloguePtr(c_ptr, c_len, pitch, shift, a_scale, b_scale, o, rows, n, c_col, row_off, col_off,
               accumulate);
  return o;
}

// The constants the Python wrappers' callers read: strix.MLA_PREFILL_QK, ...
void add_strix_api(pybind11::module_& m) {
  m.attr("MLA_PREFILL_QK") = kMlaPrefillQk;
  m.attr("MLA_PREFILL_V") = kMlaPrefillV;
  m.attr("MLA_PREFILL_BLOCK_M") = kMlaPrefillBlockM;
  m.attr("KDA_WS_ELEMS") = kKdaWsElems;
}

}  // namespace
}  // namespace strix

STRIX_PY_REGISTER(strix::add_strix_api);

TORCH_LIBRARY_FRAGMENT(strix, m) {
  // Chunked gated delta rule over varlen sequences (no host sync).
  // q, k: [T, Hk, 128]; v: [T, Hv, 128] bf16; g (log gate), beta: [T, Hv];
  // initial_state: [N, Hv, 128 (V), 128 (K)] fp32 or bf16, whichever
  // --mamba-ssm-cache-dtype selects; cu_seqlens: [N + 1]. Returns (o [T, Hv,
  // 128] bf16, final_state [N, Hv, 128, 128] in the state dtype). workspace is
  // (a, p, gc): [chunks, Hv, 64, 64] x2 and fp32 [chunks, Hv, 64].
  m.def(
      "gdn_chunk_fwd(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor initial_state, Tensor cu_seqlens, float? scale=None, Tensor(a!)? out=None, "
      "Tensor(b!)[]? workspace=None) -> (Tensor, Tensor)");
  // Causal paged attention for prefill (no host sync).
  //
  // window_left >= 0 is vLLM's sliding window (window - 1, 0): the query at
  // position p sees keys p - window_left .. p. Below -1 it is non-causal
  // (DFlash and DSpark draft blocks), where a query also sees every key after
  // it: -2 has no window, -3 - w a window of w keys before the query.
  //
  // num_splits > 1 splits each 16-query tile's keys (split-KV), for short
  // queries (decode, speculative verify) over long contexts. split_keys > 0
  // lets a tile use only as many of the num_splits segments as give each
  // split_keys of its keys (the rest stay empty), so one grid serves every
  // context depth. pack_tiles picks the row tiles per block of a launch that
  // packs (head, query) rows (num_splits > 1, at most 12 queries per
  // sequence); 0 is the geometry's default, other values must be built (see
  // strix_vllm.attn.VERIFY_TABLE).
  //
  // sinks: optional fp32 [Hq] attention-sink logits (one extra, unscaled
  // logit per query head in every softmax, as in vLLM).
  //
  // q, out: [T, Hq, D]; caches: [blocks, block_size, Hkv, D] views, D = 64
  // (GQA 4), 128 (GQA 4 / 8 / 16), 256 (GQA 2 / 6 / 8) or 512 (GQA 8); the
  // queries of sequence n are the last q_len of its seq_lens[n] positions.
  // The caches are bf16, or int8 with k_scale/v_scale ([blocks, block_size,
  // Hkv] fp32) as the dequant scales, one per (key, head): vLLM's
  // int8_per_token_head layout. Returns out.
  m.def(
      "attn_prefill(Tensor(a!) out, Tensor q, Tensor key_cache, Tensor value_cache, "
      "Tensor cu_seqlens_q, Tensor seq_lens, Tensor block_table, float scale, "
      "int num_splits=1, int window_left=-1, Tensor? k_scale=None, Tensor? v_scale=None, "
      "Tensor? sinks=None, int split_keys=0, int pack_tiles=0) -> Tensor(a!)");
  // Experimental D=512 prefill with 32 query columns per K/V stage. bf16 KV,
  // causal, no window, single KV segment. Only the first tile of each
  // 32-query group runs, so the tile grid is the same as attn_prefill's.
  m.def(
      "attn_prefill32(Tensor(a!) out, Tensor q, Tensor key_cache, Tensor value_cache, "
      "Tensor cu_seqlens_q, Tensor seq_lens, Tensor block_table, float scale) -> Tensor(a!)");
  // Paged attention for one query token per sequence (decode), split-KV.
  // q, out: [N, Hq, D]; caches: [blocks, block_size, Hkv, D] views; the query
  // is position seq_lens[n] - 1. Built for (D, GQA) = (64, 4), (128, 8),
  // (128, 16), (256, 2), (256, 6), (256, 8), (512, 8). sinks: optional fp32
  // [Hq] attention-sink logits. Caches as in attn_prefill. Returns out.
  m.def(
      "attn_decode(Tensor(a!) out, Tensor q, Tensor key_cache, Tensor value_cache, "
      "Tensor seq_lens, Tensor block_table, float scale, int num_splits=1, "
      "int window_left=-1, Tensor? k_scale=None, Tensor? v_scale=None, "
      "Tensor? sinks=None) -> Tensor(a!)");
  // Decode and speculative verify on an int8_per_token_head cache: up to
  // `rows` causal query rows per sequence (the last positions of seq_lens[n]
  // keys), q, out [T, Hq, D]; caches and scales as in attn_decode's int8 path.
  // Built for (D, GQA) = (256, 6), (512, 8). Returns out.
  m.def(
      "attn_rows(Tensor(a!) out, Tensor q, Tensor key_cache, Tensor value_cache, "
      "Tensor k_scale, Tensor v_scale, Tensor cu_seqlens_q, Tensor seq_lens, "
      "Tensor block_table, float scale, int rows, int num_splits=1, int split_keys=0, "
      "int window_left=-1) -> Tensor(a!)");
  // gdn_gated_rmsnorm_h128_bf16 with the activation by name ("sigmoid", or
  // silu for anything else).
  m.def(
      "gdn_gated_rmsnorm(Tensor x, Tensor z, Tensor weight, float eps, "
      "str activation='silu') -> Tensor");
  // Width-4 causal depthwise conv over varlen x [T, dim]; returns [T, dim]
  // and updates conv_states [lines, dim, 3] at cache_indices.
  m.def(
      "gdn_causal_conv1d(Tensor x, Tensor weight, Tensor? bias, Tensor(a!) conv_states, "
      "Tensor cu_seqlens, Tensor cache_indices, Tensor? has_initial_state, "
      "bool silu=True) -> Tensor");
  // LFM2 ShortConv between in_proj and out_proj: bcx [T, 3 dim] (B | C | x)
  // -> y [T, dim] = C * conv(B * x), updating conv_states [lines, dim, S].
  // Rows [0, num_decode_tokens) are decode rows (idx_d, plus qsl_d and
  // num_accepted for speculative batches), the rest prefill rows (qsl_p
  // relative to the first prefill row, idx_p, has_init_p). Returns out, or a
  // new tensor.
  m.def(
      "short_conv(Tensor bcx, Tensor weight, Tensor? bias, Tensor(a!) conv_states, "
      "int num_decode_tokens, Tensor? idx_d=None, Tensor? qsl_d=None, "
      "Tensor? num_accepted=None, Tensor? qsl_p=None, Tensor? idx_p=None, "
      "Tensor? has_init_p=None, Tensor(b!)? out=None, int tok_per_block=0) -> Tensor");
  // Splits conv [T, (2 hk + hv) * 128] into L2-normalized q, k and v, and
  // computes g = -exp(a_log) softplus(a + dt_bias) and beta = sigmoid(b).
  m.def(
      "gdn_post_conv(Tensor conv, Tensor a, Tensor b, Tensor a_log, Tensor dt_bias, "
      "int num_k_heads, float eps=1e-6) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
  // MLA prefill attention (no host sync): q [Tq, H, 192] over k [Tk, H, 192],
  // v [Tk, H, 128] (bf16, ragged by the cu seqlens; causal is bottom-right
  // aligned). Returns (out [Tq, H, 128], lse): lse is the natural-log lse [H,
  // Tq] fp32 (-inf for a row with no key) with return_lse, else None.
  m.def(
      "mla_prefill(Tensor q, Tensor k, Tensor v, Tensor cu_seqlens_q, Tensor cu_seqlens_k, "
      "float scale, bool causal, bool return_lse, Tensor? out=None) -> (Tensor, Tensor?)");
  // Chunked Kimi Delta Attention with the gate fused (no host sync), the
  // fork's chunk_kda_with_fused_gate with use_qk_l2norm_in_kernel and a lower
  // bound. q, k, v: [T, H, 128] bf16 (q / k before the l2 norm); raw_g: [T, H,
  // 128] bf16; raw_beta: [T, H] bf16; A_log [H], dt_bias [H * 128] fp32;
  // initial_state [N, H, 128 (V), 128 (K)] fp32 or bf16; v_scale: optional [T,
  // H] fp32 applied to v (rounded to bf16) first. Returns (o [T, H, 128]
  // bf16, final_state [N, H, 128, 128] fp32); checkpoint_state (state dtype)
  // receives the state after checkpoint_offsets[n] tokens.
  m.def(
      "kda_chunk_fwd(Tensor q, Tensor k, Tensor v, Tensor raw_g, Tensor raw_beta, "
      "Tensor A_log, Tensor dt_bias, float lower_bound, Tensor initial_state, "
      "Tensor cu_seqlens, float? scale=None, Tensor? v_scale=None, "
      "Tensor(a!)? checkpoint_state=None, Tensor? checkpoint_offsets=None, "
      "Tensor(b!)? out=None) -> (Tensor, Tensor)");
  // Bytes of a chain program's A argument for `padded_rows` (a multiple of
  // 16): steps * 12288 (csrc/npu/c_api.cpp).
  m.def("npu_chain_a_bytes(int padded_rows) -> int");
  // Quantizes x [rows, 2560] bf16 per row (a_scale = max|x| / 127) and packs
  // the int8 codes into a chain program's A layout for `padded_rows` rows
  // (rows past x's zero). `arena` is a CUDA uint8 tensor; the _ptr form takes
  // the NPU A arena as (device address, bytes). Returns a_scale (fp32
  // [rows], or the given tensor), which the epilogue of the same chain needs.
  m.def(
      "npu_chain_pack(Tensor x, Tensor(a!) arena, int padded_rows, "
      "Tensor(b!)? a_scale=None) -> Tensor");
  m.def(
      "npu_chain_pack_ptr(Tensor x, int arena_ptr, int arena_len, int padded_rows, "
      "Tensor(a!)? a_scale=None) -> Tensor");
  // bf16(((C16 * 2^shift) * a_scale[r]) * b_scale[c_col + j]) for C rows
  // [0, rows) and columns [c_col, c_col + n) of the int16 C arena (c16: a CUDA
  // int16 tensor, or (device address, bytes) for the _ptr form; row pitch
  // `pitch` elements), written to out[row_off + r, col_off + j] (a new
  // [rows, n] tensor when `out` is None), or added to it in fp32 with
  // `accumulate`. Returns out.
  m.def(
      "npu_chain_apply_epilogue(Tensor c, int pitch, int shift, Tensor a_scale, "
      "Tensor b_scale, int rows, int n, *, int c_col=0, Tensor(a!)? out=None, "
      "int row_off=0, int col_off=0, bool accumulate=False) -> Tensor");
  m.def(
      "npu_chain_apply_epilogue_ptr(int c_ptr, int c_len, int pitch, int shift, "
      "Tensor a_scale, Tensor b_scale, int rows, int n, *, int c_col=0, "
      "Tensor(a!)? out=None, int row_off=0, int col_off=0, bool accumulate=False) -> Tensor");
}

// Every backend, Meta included: these only allocate and call other ops.
TORCH_LIBRARY_IMPL(strix, CompositeExplicitAutograd, m) {
  m.impl("gdn_chunk_fwd", &strix::gdn_chunk_fwd);
  m.impl("attn_prefill", &strix::attn_prefill);
  m.impl("attn_prefill32", &strix::attn_prefill32);
  m.impl("attn_decode", &strix::attn_decode);
  m.impl("attn_rows", &strix::attn_rows);
  m.impl("gdn_gated_rmsnorm", &strix::gdn_gated_rmsnorm);
  m.impl("gdn_causal_conv1d", &strix::gdn_causal_conv1d);
  m.impl("short_conv", &strix::short_conv);
  m.impl("gdn_post_conv", &strix::gdn_post_conv);
  m.impl("mla_prefill", &strix::mla_prefill);
  m.impl("kda_chunk_fwd", &strix::kda_chunk_fwd);
  m.impl("npu_chain_a_bytes", &strix::npu_chain_a_bytes);
  m.impl("npu_chain_pack", &strix::npu_chain_pack);
  m.impl("npu_chain_pack_ptr", &strix::npu_chain_pack_ptr);
  m.impl("npu_chain_apply_epilogue", &strix::npu_chain_apply_epilogue);
  m.impl("npu_chain_apply_epilogue_ptr", &strix::npu_chain_apply_epilogue_ptr);
}
