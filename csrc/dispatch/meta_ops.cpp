// SPDX-License-Identifier: GPL-3.0-only
// Meta kernels of the strix ops: what torch.compile / FakeTensorMode run in
// place of the HIP kernels to learn an op's output, so no Python
// register_fake exists any more (a Python fake silently wins over a C++ Meta
// kernel, so python/strix/__init__.py has none).
//
// Rules (plan D1):
//  - Sizes come from sym_size / sym_sizes only. vLLM marks the token
//    dimension dynamic; .size() / .sizes() on it pin M (a recompile per M).
//  - Dtype and strides are those of the real op's output (csrc/*/*.hip):
//    Inductor emits assert_size_stride on extern outputs. Every output is a
//    fresh contiguous tensor.
//  - Void ops write into their `Tensor(a!)` arguments and return (): a no-op.
//
// The ops themselves are defined by torch_ops.cpp (TORCH_LIBRARY(strix)), in
// the full build in this same _C.so; the dispatch-only build has no
// definitions, and the CPU test harness loads a kernel library that has them
// before this one. Registering an impl does not need the schema to exist yet,
// and the kernel signatures below are checked against the schemas whenever
// both are present.
#include <ATen/core/stack.h>
#include <torch/library.h>

#include "dispatch/common.h"

namespace strix {
namespace {

using at::Tensor;
using c10::SymInt;

// Void ops: nothing to compute, nothing to return. Drops the arguments.
void noop(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  torch::jit::drop(stack, op.schema().arguments().size());
}

// [a.rows, b.rows] in `like`'s dtype (or `dtype`): the GEMM-family output,
// activations [M, K] against weights [N, K].
Tensor rows_by_rows(const Tensor& a, const Tensor& b, const Tensor& like,
                    std::optional<at::ScalarType> dtype = std::nullopt) {
  return meta::new_empty(like, {a.sym_size(0), b.sym_size(0)}, dtype);
}

// Activations first, weights second: x [M, K], w [N, K] -> [M, N].
Tensor x_w(const Tensor& x, const Tensor& w, std::optional<at::ScalarType> dtype = std::nullopt) {
  return rows_by_rows(x, w, x, dtype);
}
// Weights first, activations second: w [N, K], x [M, K] -> [M, N].
Tensor w_x(const Tensor& w, const Tensor& x, std::optional<at::ScalarType> dtype = std::nullopt) {
  return rows_by_rows(x, w, x, dtype);
}

// ---- x [M, K] against w [N, K'], output in x's dtype -------------------------

Tensor mxfp4_wmma_gemm(const Tensor& w, const Tensor& x, const Tensor&,
                       const std::optional<Tensor>&) {
  return w_x(w, x);
}
Tensor mxfp4_wmma_gemm_cfg(const Tensor& w, const Tensor& x, const Tensor&,
                           const std::optional<Tensor>&, int64_t) {
  return w_x(w, x);
}
Tensor mxfp4_gemv(const Tensor& x, const Tensor& w, const Tensor&) { return x_w(x, w); }
Tensor w4a16_wmma_gemm(const Tensor& x, const Tensor& w, const Tensor&,
                       const std::optional<Tensor>&, int64_t) {
  return x_w(x, w);
}
Tensor w4a16_skinny_gemm(const Tensor& x, const Tensor& w, const Tensor&,
                         const std::optional<Tensor>&, int64_t, int64_t) {
  return x_w(x, w);
}
Tensor w4a16_stream_gemm(const Tensor& x, const Tensor& w, const Tensor&,
                         const std::optional<Tensor>&, int64_t, int64_t) {
  return x_w(x, w);
}
Tensor w8a16_stream_gemm(const Tensor& x, const Tensor& w, const Tensor&,
                         const std::optional<Tensor>&, int64_t, int64_t) {
  return x_w(x, w);
}
// in_a: weights [N, K], in_b: activations [M, K] (1..8 rows); out [M, N].
Tensor w8a16_skinny_gemm(const Tensor& in_a, const Tensor& in_b, const Tensor&,
                         const std::optional<Tensor>&, int64_t, int64_t) {
  return w_x(in_a, in_b);
}
Tensor fp8_skinny_gemm(const Tensor& in_a, const Tensor& in_b, const Tensor&,
                       const std::optional<Tensor>&, int64_t, int64_t) {
  return w_x(in_a, in_b);
}
// Activations in_act [M, K] (fp16 or bf16), weights [N, K]: out in the
// activation's dtype.
Tensor w8a8_wmma_gemm(const Tensor& in_w8, const Tensor& in_act, const Tensor&) {
  return w_x(in_w8, in_act);
}
Tensor w8a8_wmma_gemm_cfg(const Tensor& in_w8, const Tensor& in_act, const Tensor&, int64_t) {
  return w_x(in_w8, in_act);
}
Tensor w4a8_wmma_gemm(const Tensor& in_w4, const Tensor& in_act, const Tensor&) {
  return w_x(in_w4, in_act);
}

// ---- always bf16 -------------------------------------------------------------

// fp8_gemm_impl: x is bf16 (raw: fp16), the output bf16.
Tensor fp8_wmma_gemm(const Tensor& w, const Tensor& x, const Tensor&) {
  return w_x(w, x, at::kBFloat16);
}
Tensor fp8_wmma_gemm_cfg(const Tensor& w, const Tensor& x, const Tensor&, int64_t) {
  return w_x(w, x, at::kBFloat16);
}
Tensor fp8_wmma_gemm_raw(const Tensor& w, const Tensor& x, const Tensor&) {
  return w_x(w, x, at::kBFloat16);
}
Tensor fp8_wmma_gemm_raw_cfg(const Tensor& w, const Tensor& x, const Tensor&, int64_t) {
  return w_x(w, x, at::kBFloat16);
}

// ---- dequantizers: the bf16 [N, K] matrix of weights [N, K / pack] ----------

// fp8: one byte per element.
Tensor fp8_dequant(const Tensor& w, const Tensor&) {
  return meta::new_empty(w, {w.sym_size(0), w.sym_size(1)}, at::kBFloat16);
}
// fp4 / int4: two elements per byte.
Tensor mxfp4_dequant(const Tensor& w, const Tensor&) {
  return meta::new_empty(w, {w.sym_size(0), w.sym_size(1) * 2}, at::kBFloat16);
}
Tensor w4a16_dequant(const Tensor& w, const Tensor&, int64_t) {
  return meta::new_empty(w, {w.sym_size(0), w.sym_size(1) * 2}, at::kBFloat16);
}

// ---- the rest ------------------------------------------------------------------

// Same shape, dtype and (contiguous) layout as x, whatever x's strides.
Tensor gdn_gated_rmsnorm_h128_bf16(const Tensor& x, const Tensor&, const Tensor&, double,
                                   int64_t) {
  return meta::new_empty(x, x.sym_sizes());
}
// The bf16 WMMA layout test: always one 16 x 16 fp32 tile.
Tensor wmma_bf16_tile(const Tensor& a, const Tensor&) {
  return at::empty({16, 16}, a.options().dtype(at::kFloat));
}
// No tensor argument, so the dispatcher never reaches a Meta kernel for it
// (torch_ops.cpp registers it as a catch-all); listed with the others so every
// strix op has one. Keep in step with the constant there.
int64_t raon_moe_ktile() { return 1; }

}  // namespace

TORCH_LIBRARY_IMPL(strix, Meta, m) {
  const auto kNoop = [] { return torch::CppFunction::makeFromBoxedFunction<&noop>(); };
  // Void ops (76).
  m.impl("attn_decode_bf16", kNoop());
  m.impl("attn_prefill32_bf16", kNoop());
  m.impl("attn_prefill_bf16", kNoop());
  m.impl("attn_rows_q8", kNoop());
  m.impl("causal_conv1d_update_bf16", kNoop());
  m.impl("flint_qk_norm_rope_bf16", kNoop());
  m.impl("flint_rms_norm_bf16", kNoop());
  m.impl("flint_silu_and_mul_bf16", kNoop());
  m.impl("fused_qk_rmsnorm_rope_gate_bf16", kNoop());
  m.impl("fused_sigmoid_gate_mul_bf16", kNoop());
  m.impl("gdn_causal_conv1d_w4_bf16", kNoop());
  m.impl("gdn_chunk_fwd_k128_v128_c64_bf16", kNoop());
  m.impl("gdn_chunk_fwd_ckpt_k128_v128_c64_bf16", kNoop());
  m.impl("gdn_decode_mtp_bf16", kNoop());
  m.impl("gdn_post_conv_bf16", kNoop());
  m.impl("gdn_conv_post_fused_bf16", kNoop());
  m.impl("gdn_recoverssm_commit", kNoop());
  m.impl("gdn_recoverssm_verify_bf16", kNoop());
  m.impl("gemma4_routing_bf16", kNoop());
  m.impl("gemma_rmsnorm_bf16", kNoop());
  m.impl("grouped_gemma_rmsnorm_bf16", kNoop());
  m.impl("hadamard128", kNoop());
  m.impl("hc_combine_bf16", kNoop());
  m.impl("hc_combine_norm_bf16", kNoop());
  m.impl("hc_combine_norm_inj_bf16", kNoop());
  m.impl("hc_dec_mix", kNoop());
  m.impl("hc_gate_mix_bf16", kNoop());
  m.impl("hc_prefill_mix_bf16", kNoop());
  m.impl("hc_silu_bf16", kNoop());
  m.impl("hc_up_gate_mix_bf16", kNoop());
  m.impl("inkling2_attn_res_bf16", kNoop());
  m.impl("inkling2_kv_conv", kNoop());
  m.impl("inkling2_qr_rel_bf16", kNoop());
  m.impl("inkling2_sconv_bf16", kNoop());
  m.impl("inkling_blend_rms_norm", kNoop());
  m.impl("inkling_loop_big", kNoop());
  m.impl("inkling_loop_blend", kNoop());
  m.impl("inkling_loop_split", kNoop());
  m.impl("inkling_pair_rms_norm", kNoop());
  m.impl("inkling_moe_combine", kNoop());
  m.impl("inkling_moe_decode", kNoop());
  m.impl("inkling_moe_gemm", kNoop());
  m.impl("inkling_moe_gemv", kNoop());
  m.impl("inkling_moe_route", kNoop());
  m.impl("inkling_rel_attn_decode", kNoop());
  m.impl("inkling_rel_attn_prefill", kNoop());
  m.impl("kda_chunk_fwd_k128_v128_c64_bf16", kNoop());
  m.impl("kda_decode_bf16", kNoop());
  m.impl("kv_cache_write_i8", kNoop());
  m.impl("mhc_post_bf16", kNoop());
  m.impl("mhc_post_pre_bf16", kNoop());
  m.impl("mhc_pre_bf16", kNoop());
  m.impl("mla_decode_bf16", kNoop());
  m.impl("mla_prefill_bf16", kNoop());
  m.impl("moe_act_quant_i8", kNoop());
  m.impl("moe_act_quant_tok_i8", kNoop());
  m.impl("moe_decode", kNoop());
  m.impl("moe_gated_add_bf16", kNoop());
  m.impl("moe_gemm_bf16", kNoop());
  m.impl("moe_gemm_fp8", kNoop());
  m.impl("moe_gemm_fp8_raw", kNoop());
  m.impl("moe_gemm_i8_w8a16", kNoop());
  m.impl("moe_gemm_w4a16", kNoop());
  m.impl("moe_gemm_w4a16_lut16", kNoop());
  m.impl("moe_gemm_w4a8", kNoop());
  m.impl("moe_gemm_w8a8", kNoop());
  m.impl("moe_w4a8_pair", kNoop());
  m.impl("moe_w8a8_decode", kNoop());
  m.impl("moe_w8a8_pair", kNoop());
  m.impl("mxfp8_moe_wmma", kNoop());
  m.impl("npu_chain_epilogue", kNoop());
  m.impl("npu_chain_epilogue_ptr", kNoop());
  m.impl("npu_chain_pack_a", kNoop());
  m.impl("npu_chain_pack_a_ptr", kNoop());
  m.impl("nvfp4_moe_gemv", kNoop());
  m.impl("nvfp4_moe_wmma", kNoop());
  m.impl("qsa_decode_fp8", kNoop());
  m.impl("qsa_expand_indices", kNoop());
  m.impl("qsa_indexer_bf16", kNoop());
  m.impl("qsa_kv_to_f16", kNoop());
  m.impl("qsa_prepare_bf16", kNoop());
  m.impl("qsa_rows_attn_bf16", kNoop());
  m.impl("qsa_union_attn_bf16", kNoop());
  m.impl("raon_moe_mxfp8_decode", kNoop());
  m.impl("raon_moe_mxfp8_wmma", kNoop());
  m.impl("raon_moe_sweep", kNoop());
  m.impl("raon_route_bf16", kNoop());
  m.impl("raon_route_layout", kNoop());
  m.impl("raon_combine_bf16", kNoop());
  m.impl("raon_rda_value_scale", kNoop());
  m.impl("raon_rda_scale_v", kNoop());
  m.impl("short_conv_bf16", kNoop());

  // Tensor-returning ops (21) and raon_moe_ktile.
  m.impl("mxfp4_wmma_gemm", &mxfp4_wmma_gemm);
  m.impl("mxfp4_wmma_gemm_cfg", &mxfp4_wmma_gemm_cfg);
  m.impl("mxfp4_gemv", &mxfp4_gemv);
  m.impl("mxfp4_dequant", &mxfp4_dequant);
  m.impl("w4a16_wmma_gemm", &w4a16_wmma_gemm);
  m.impl("w4a16_skinny_gemm", &w4a16_skinny_gemm);
  m.impl("w4a16_stream_gemm", &w4a16_stream_gemm);
  m.impl("w4a16_dequant", &w4a16_dequant);
  m.impl("w8a16_stream_gemm", &w8a16_stream_gemm);
  m.impl("w8a16_skinny_gemm", &w8a16_skinny_gemm);
  m.impl("w8a8_wmma_gemm", &w8a8_wmma_gemm);
  m.impl("w8a8_wmma_gemm_cfg", &w8a8_wmma_gemm_cfg);
  m.impl("w4a8_wmma_gemm", &w4a8_wmma_gemm);
  m.impl("fp8_skinny_gemm", &fp8_skinny_gemm);
  m.impl("fp8_wmma_gemm", &fp8_wmma_gemm);
  m.impl("fp8_wmma_gemm_cfg", &fp8_wmma_gemm_cfg);
  m.impl("fp8_wmma_gemm_raw", &fp8_wmma_gemm_raw);
  m.impl("fp8_wmma_gemm_raw_cfg", &fp8_wmma_gemm_raw_cfg);
  m.impl("fp8_dequant", &fp8_dequant);
  m.impl("gdn_gated_rmsnorm_h128_bf16", &gdn_gated_rmsnorm_h128_bf16);
  m.impl("_wmma_bf16_tile", &wmma_bf16_tile);
  m.impl("raon_moe_ktile", &raon_moe_ktile);
}

}  // namespace strix
