// SPDX-License-Identifier: GPL-3.0-only
// The only file that registers ops with torch; kernels stay plain HIP + ATen.
#include <torch/all.h>
#include <torch/library.h>

namespace strix {
torch::Tensor gdn_gated_rmsnorm_h128_bf16(const torch::Tensor& x,
                                          const torch::Tensor& z,
                                          const torch::Tensor& weight,
                                          double eps, int64_t activation);
torch::Tensor _wmma_bf16_tile(const torch::Tensor& a, const torch::Tensor& b);
void moe_gemm_bf16(torch::Tensor& c, const torch::Tensor& a,
                   const torch::Tensor& b, const torch::Tensor& sorted_ids,
                   const torch::Tensor& expert_ids,
                   const torch::Tensor& num_post_padded,
                   const std::optional<torch::Tensor>& topk_weights,
                   int64_t top_k, int64_t block_m, int64_t block_n,
                   bool silu_mul, c10::string_view activation);
void nvfp4_moe_wmma(torch::Tensor& out, const torch::Tensor& act,
                    const torch::Tensor& packed, const torch::Tensor& scales,
                    const torch::Tensor& amax, const torch::Tensor& denominator,
                    const torch::Tensor& tiles, int64_t max_ctas, int64_t tile_rows,
                    const std::optional<torch::Tensor>& gammas, double gate_cap,
                    double up_cap, const std::optional<torch::Tensor>& row_token);
void nvfp4_moe_gemv(torch::Tensor& out, const torch::Tensor& act, const torch::Tensor& packed,
                    const torch::Tensor& scales, const torch::Tensor& amax,
                    const torch::Tensor& denominator, const torch::Tensor& tiles,
                    int64_t max_ctas, int64_t tile_rows,
                    const std::optional<torch::Tensor>& gammas, double gate_cap,
                    double up_cap, const std::optional<torch::Tensor>& row_token);
void mxfp8_moe_wmma(torch::Tensor& out, const torch::Tensor& act,
                    const torch::Tensor& weight, const torch::Tensor& scales,
                    const torch::Tensor& tiles, int64_t max_ctas, int64_t tile_rows,
                    const std::optional<torch::Tensor>& gammas, double gate_cap,
                    double up_cap, const std::optional<torch::Tensor>& row_token);
void moe_gemm_w4a16(torch::Tensor& c, const torch::Tensor& a,
                    const torch::Tensor& b, const torch::Tensor& scales,
                    const torch::Tensor& sorted_ids,
                    const torch::Tensor& expert_ids,
                    const torch::Tensor& num_post_padded,
                    const std::optional<torch::Tensor>& topk_weights,
                    int64_t top_k, int64_t block_m, int64_t block_n,
                    bool silu_mul, c10::string_view activation,
                    int64_t group_size);
void hc_dec_mix(torch::Tensor& res_out, torch::Tensor& xn_out, torch::Tensor& down_out,
                torch::Tensor& y, torch::Tensor& part, const torch::Tensor& residual,
                const torch::Tensor& block_output, const torch::Tensor& injection,
                const torch::Tensor& norm_w, const torch::Tensor& wd,
                const torch::Tensor& wd_s, const torch::Tensor& wu,
                const torch::Tensor& wu_s, double eps);
void hc_up_gate_mix_bf16(torch::Tensor& y, const torch::Tensor& x,
                         const torch::Tensor& a, const torch::Tensor& w);
void hc_prefill_mix_bf16(torch::Tensor& out, torch::Tensor& y, torch::Tensor& down,
                         torch::Tensor& lowrank, torch::Tensor& part, torch::Tensor& rrms,
                         const torch::Tensor& residual, const torch::Tensor& block_output,
                         const torch::Tensor& injection, const torch::Tensor& norm_w,
                         const torch::Tensor& w_down, const torch::Tensor& w_up, double eps);
void mhc_pre_bf16(torch::Tensor& branch_in, torch::Tensor& coef,
                  const torch::Tensor& stream, const torch::Tensor& phi,
                  const torch::Tensor& params, const torch::Tensor& norm_weight,
                  torch::Tensor& counters, double sel_eps, double norm_eps,
                  double post_factor);
void mhc_post_pre_bf16(torch::Tensor& new_stream, torch::Tensor& branch_in,
                       torch::Tensor& coef, const torch::Tensor& stream,
                       const torch::Tensor& branch_out, const torch::Tensor& coef_in,
                       const torch::Tensor& phi, const torch::Tensor& params,
                       const torch::Tensor& norm_weight, torch::Tensor& counters,
                       double sel_eps, double norm_eps, double post_factor);
void mhc_post_bf16(torch::Tensor& new_stream, const torch::Tensor& stream,
                   const torch::Tensor& branch_out, const torch::Tensor& coef_in);
void qsa_indexer_bf16(torch::Tensor& logits, torch::Tensor& visible,
                      const torch::Tensor& q, const torch::Tensor& k_cache,
                      const torch::Tensor& block_table,
                      const torch::Tensor& positions, const torch::Tensor& seq_lens,
                      int64_t compress_ratio, double score_divisor);
void qsa_kv_to_f16(torch::Tensor& k16, torch::Tensor& v16,
                   const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                   const torch::Tensor& block_table, int64_t tokens,
                   const std::optional<torch::Tensor>& k_scale,
                   const std::optional<torch::Tensor>& v_scale);
void qsa_union_attn_bf16(torch::Tensor& out, const torch::Tensor& q,
                         const torch::Tensor& key_cache,
                         const torch::Tensor& value_cache,
                         const torch::Tensor& indices,
                         const torch::Tensor& block_table, int64_t tokens,
                         const std::optional<torch::Tensor>& k_scale,
                         const std::optional<torch::Tensor>& v_scale);
void qsa_rows_attn_bf16(torch::Tensor& out, const torch::Tensor& q,
                        const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                        const torch::Tensor& indices, const torch::Tensor& block_table,
                        const std::optional<torch::Tensor>& token_to_req);
void qsa_decode_fp8(torch::Tensor& out, const torch::Tensor& q,
                    const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                    const torch::Tensor& indices, const torch::Tensor& block_table,
                    const std::optional<torch::Tensor>& token_to_req);
void moe_act_quant_i8(const torch::Tensor& x, torch::Tensor& q, torch::Tensor& sa);
void moe_gemm_w4a8(torch::Tensor& c, const torch::Tensor& qa,
                   const torch::Tensor& sa, const torch::Tensor& w,
                   const torch::Tensor& scales, const torch::Tensor& sorted_ids,
                   const torch::Tensor& expert_ids,
                   const torch::Tensor& num_post_padded,
                   const std::optional<torch::Tensor>& topk_weights,
                   int64_t top_k, int64_t block_m, int64_t block_n,
                   bool silu_mul, c10::string_view activation);
void moe_gemm_fp8(torch::Tensor& c, const torch::Tensor& a,
                    const torch::Tensor& b, const torch::Tensor& scales,
                    const torch::Tensor& sorted_ids,
                    const torch::Tensor& expert_ids,
                    const torch::Tensor& num_post_padded,
                    const std::optional<torch::Tensor>& topk_weights,
                    int64_t top_k, int64_t block_m, int64_t block_n,
                    bool silu_mul, c10::string_view activation);
void moe_gemm_fp8_raw(torch::Tensor& c, const torch::Tensor& a,
                    const torch::Tensor& b, const torch::Tensor& scales,
                    const torch::Tensor& sorted_ids,
                    const torch::Tensor& expert_ids,
                    const torch::Tensor& num_post_padded,
                    const std::optional<torch::Tensor>& topk_weights,
                    int64_t top_k, int64_t block_m, int64_t block_n,
                    bool silu_mul, c10::string_view activation);
void moe_act_quant_tok_i8(const torch::Tensor& x, torch::Tensor& q, torch::Tensor& s);
void moe_gemm_w8a8(torch::Tensor& c, const torch::Tensor& qa, const torch::Tensor& sa,
                   const torch::Tensor& w, const torch::Tensor& w_scale,
                   const torch::Tensor& sorted_ids, const torch::Tensor& expert_ids,
                   const torch::Tensor& num_post_padded,
                   const std::optional<torch::Tensor>& topk_weights, int64_t top_k,
                   int64_t block_m, int64_t block_n, bool silu_mul);
void moe_w8a8_decode(torch::Tensor& out, const torch::Tensor& act,
                     const std::optional<torch::Tensor>& act_scale, const torch::Tensor& w,
                     const torch::Tensor& w_scale, const torch::Tensor& topk_ids,
                     const std::optional<torch::Tensor>& topk_weights, int64_t a_top_k,
                     bool silu_mul);
void moe_decode(torch::Tensor& out, const torch::Tensor& act, const torch::Tensor& w,
                const std::optional<torch::Tensor>& w_scale, const torch::Tensor& topk_ids,
                const std::optional<torch::Tensor>& topk_weights, int64_t a_top_k,
                c10::string_view mode, c10::string_view activation);
void raon_moe_mxfp8_decode(torch::Tensor& out, const torch::Tensor& act,
                           const torch::Tensor& w, const torch::Tensor& w_scale,
                           const torch::Tensor& ids, int64_t a_top_k, double gate_cap,
                           double up_cap, int64_t tb);
void raon_moe_mxfp8_wmma(torch::Tensor& out, const torch::Tensor& act,
                         const torch::Tensor& weight, const torch::Tensor& scales,
                         const torch::Tensor& tiles, int64_t max_ctas, int64_t tile_rows,
                         const std::optional<torch::Tensor>& gammas, double gate_cap,
                         double up_cap, const std::optional<torch::Tensor>& row_token);
void gdn_chunk_fwd_k128_v128_c64_bf16(
    torch::Tensor& o, torch::Tensor& final_state, torch::Tensor& a,
    torch::Tensor& p, torch::Tensor& gc, const torch::Tensor& q,
    const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& g,
    const torch::Tensor& beta, const torch::Tensor& initial_state,
    const torch::Tensor& cu_seqlens, const torch::Tensor& chunk_offsets,
    int64_t max_chunks, double scale);
void kda_chunk_fwd_k128_v128_c64_bf16(
    torch::Tensor& o, torch::Tensor& final_state,
    const std::optional<torch::Tensor>& checkpoint_state,
    const std::optional<torch::Tensor>& checkpoint_offsets, torch::Tensor& ws,
    torch::Tensor& egl, const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& raw_g, const torch::Tensor& raw_beta,
    const std::optional<torch::Tensor>& v_scale, const torch::Tensor& A_log,
    const torch::Tensor& dt_bias, const torch::Tensor& initial_state,
    const torch::Tensor& cu_seqlens, const torch::Tensor& chunk_offsets, int64_t max_chunks,
    double scale, double lower_bound);
void mla_prefill_bf16(torch::Tensor& out, const std::optional<torch::Tensor>& lse,
                      const torch::Tensor& q, const torch::Tensor& k,
                      const torch::Tensor& v, const torch::Tensor& cu_seqlens_q,
                      const torch::Tensor& cu_seqlens_k, int64_t max_tiles,
                      double scale, bool causal);
void mla_decode_bf16(torch::Tensor& out, const std::optional<torch::Tensor>& lse,
                     const torch::Tensor& q_nope, const torch::Tensor& q_pe,
                     const torch::Tensor& kv_cache, const torch::Tensor& seq_lens,
                     const torch::Tensor& block_table, int64_t num_splits,
                     int64_t min_chunk, double scale, bool causal);
void attn_prefill32_bf16(torch::Tensor& out, const torch::Tensor& q,
                         const torch::Tensor& key_cache,
                         const torch::Tensor& value_cache,
                         const torch::Tensor& cu_seqlens_q,
                         const torch::Tensor& seq_lens,
                         const torch::Tensor& block_table,
                         const torch::Tensor& tile_offsets, int64_t max_tiles,
                         double scale);
void attn_prefill_bf16(torch::Tensor& out, const torch::Tensor& q,
                            const torch::Tensor& key_cache,
                            const torch::Tensor& value_cache,
                            const std::optional<torch::Tensor>& k_scale,
                            const std::optional<torch::Tensor>& v_scale,
                            const torch::Tensor& cu_seqlens_q,
                            const torch::Tensor& seq_lens,
                            const torch::Tensor& block_table,
                            const torch::Tensor& tile_offsets,
                            int64_t max_tiles, double scale,
                            int64_t num_splits, int64_t window_left,
                            const std::optional<torch::Tensor>& sinks,
                            int64_t split_keys, int64_t pack_tiles);
void inkling_rel_attn_prefill(torch::Tensor& out, const torch::Tensor& q,
                              const torch::Tensor& key_cache,
                              const torch::Tensor& value_cache,
                              const std::optional<torch::Tensor>& k_scale,
                              const std::optional<torch::Tensor>& v_scale,
                              const torch::Tensor& rel_logits,
                              const torch::Tensor& gate, const torch::Tensor& sinks,
                              const torch::Tensor& cu_seqlens_q,
                              const torch::Tensor& seq_lens,
                              const torch::Tensor& block_table,
                              const torch::Tensor& tile_offsets, int64_t max_tiles,
                              double scale, int64_t window_left, int64_t q_tiles,
                              int64_t block_n,
                              const std::optional<torch::Tensor>& rel_proj_t);
void inkling_rel_attn_decode(torch::Tensor& out, const torch::Tensor& q,
                             const torch::Tensor& key_cache,
                             const torch::Tensor& value_cache,
                             const std::optional<torch::Tensor>& k_scale,
                             const std::optional<torch::Tensor>& v_scale,
                             const torch::Tensor& rel_logits,
                             const torch::Tensor& gate, const torch::Tensor& sinks,
                             const torch::Tensor& cu_seqlens_q,
                             const torch::Tensor& seq_lens,
                             const torch::Tensor& block_table, double scale,
                             int64_t num_splits, int64_t window_left, int64_t q_rows);
void inkling2_kv_conv(const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& wk,
                      const torch::Tensor& wv, const std::optional<torch::Tensor>& k_dyn,
                      const std::optional<torch::Tensor>& v_dyn, const torch::Tensor& cache,
                      const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                      const torch::Tensor& kv_slot_mapping, const torch::Tensor& positions,
                      const torch::Tensor& seq_idx, const torch::Tensor& slot_mapping,
                      const torch::Tensor& block_table, const torch::Tensor& query_start,
                      double scale, double clip_threshold, double clip_eps, double norm_eps);
void attn_decode_bf16(torch::Tensor& out, const torch::Tensor& q,
                      const torch::Tensor& key_cache,
                      const torch::Tensor& value_cache,
                      const torch::Tensor& seq_lens,
                      const torch::Tensor& block_table, double scale,
                      int64_t num_splits, int64_t window_left,
                      const std::optional<torch::Tensor>& k_scale,
                      const std::optional<torch::Tensor>& v_scale,
                      const std::optional<torch::Tensor>& sinks);
torch::Tensor w4a16_wmma_gemm(const torch::Tensor& x, const torch::Tensor& w,
                              const torch::Tensor& scales,
                              const std::optional<torch::Tensor>& bias,
                              int64_t group_size);
void gdn_decode_mtp_bf16(
    const torch::Tensor& mixed_qkv, const torch::Tensor& a, const torch::Tensor& b,
    const torch::Tensor& a_log, const torch::Tensor& dt_bias,
    const torch::Tensor& state_indices, const torch::Tensor& cu_seqlens,
    const torch::Tensor& num_accepted_tokens, torch::Tensor& state,
    const torch::Tensor& output_gate, const torch::Tensor& norm_weight,
    torch::Tensor& out, double scale, double norm_eps,
    c10::string_view output_gate_activation);
void gdn_recoverssm_verify_bf16(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& a_log,
    const torch::Tensor& dt_bias, const torch::Tensor& state,
    torch::Tensor& correction, torch::Tensor& keys, torch::Tensor& decays,
    const torch::Tensor& cu_seqlens, const torch::Tensor& state_indices,
    torch::Tensor& out, double scale, int64_t null_block);
void kda_decode_bf16(torch::Tensor& out, const torch::Tensor& qkv, const torch::Tensor& raw_g,
                     const torch::Tensor& raw_beta, const torch::Tensor& v_scale,
                     const torch::Tensor& a_log, const torch::Tensor& dt_bias,
                     torch::Tensor& state, const torch::Tensor& state_indices,
                     const std::optional<torch::Tensor>& cu_seqlens,
                     const std::optional<torch::Tensor>& num_accepted, double scale,
                     double lower_bound);
torch::Tensor w8a16_skinny_gemm(const at::Tensor& in_a, const at::Tensor& in_b,
                                const at::Tensor& in_scale,
                                const std::optional<at::Tensor>& in_bias,
                                const int64_t CuCount, const int64_t group_size);
torch::Tensor fp8_skinny_gemm(const at::Tensor& in_a, const at::Tensor& in_b,
                              const at::Tensor& in_scale,
                              const std::optional<at::Tensor>& in_bias,
                              const int64_t CuCount, const int64_t cfg);
torch::Tensor fp8_dequant(const torch::Tensor& w, const torch::Tensor& scales);
torch::Tensor fp8_wmma_gemm(const torch::Tensor& w, const torch::Tensor& x,
                            const torch::Tensor& scales);
torch::Tensor fp8_wmma_gemm_cfg(const torch::Tensor& w, const torch::Tensor& x,
                                const torch::Tensor& scales, int64_t cfg);
torch::Tensor fp8_wmma_gemm_raw(const torch::Tensor& w, const torch::Tensor& x,
                                const torch::Tensor& scales);
torch::Tensor fp8_wmma_gemm_raw_cfg(const torch::Tensor& w, const torch::Tensor& x,
                                    const torch::Tensor& scales, int64_t cfg);
void gdn_causal_conv1d_w4_bf16(torch::Tensor& out, const torch::Tensor& x,
                               const torch::Tensor& weight,
                               const std::optional<torch::Tensor>& bias,
                               torch::Tensor& conv_states,
                               const torch::Tensor& cu_seqlens,
                               const torch::Tensor& cache_indices,
                               const std::optional<torch::Tensor>& has_initial_state,
                               bool silu);
void short_conv_bf16(torch::Tensor& y, const torch::Tensor& bcx,
                     const torch::Tensor& weight,
                     const std::optional<torch::Tensor>& bias,
                     torch::Tensor& conv_states, int64_t num_decode_tokens,
                     const std::optional<torch::Tensor>& idx_d,
                     const std::optional<torch::Tensor>& qsl_d,
                     const std::optional<torch::Tensor>& num_accepted,
                     const std::optional<torch::Tensor>& qsl_p,
                     const std::optional<torch::Tensor>& idx_p,
                     const std::optional<torch::Tensor>& has_init_p,
                     int64_t tok_per_block);
void gdn_post_conv_bf16(torch::Tensor& q, torch::Tensor& k, torch::Tensor& v,
                        torch::Tensor& g, torch::Tensor& beta,
                        const torch::Tensor& conv, const torch::Tensor& a,
                        const torch::Tensor& b, const torch::Tensor& a_log,
                        const torch::Tensor& dt_bias, double eps);
torch::Tensor w8a8_wmma_gemm(const at::Tensor& in_w8, const at::Tensor& in_act,
                             const at::Tensor& in_scale);
torch::Tensor w8a8_wmma_gemm_cfg(const at::Tensor& in_w8,
                                 const at::Tensor& in_act,
                                 const at::Tensor& in_scale, int64_t cfg);
torch::Tensor w4a8_wmma_gemm(const at::Tensor& in_w4, const at::Tensor& in_act,
                             const at::Tensor& in_scale);
torch::Tensor w4a16_skinny_gemm(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& scales,
                                const std::optional<torch::Tensor>& bias,
                                int64_t group_size, int64_t cfg);
torch::Tensor w4a16_stream_gemm(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& scales,
                                const std::optional<torch::Tensor>& bias,
                                int64_t group_size, int64_t cfg);
torch::Tensor w8a16_stream_gemm(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& scales,
                                const std::optional<torch::Tensor>& bias,
                                int64_t group_size, int64_t cfg);
torch::Tensor mxfp4_wmma_gemm(const torch::Tensor& w, const torch::Tensor& x,
                              const torch::Tensor& scales,
                              const std::optional<torch::Tensor>& bias);
torch::Tensor mxfp4_wmma_gemm_cfg(const torch::Tensor& w, const torch::Tensor& x,
                                  const torch::Tensor& scales,
                                  const std::optional<torch::Tensor>& bias,
                                  int64_t cfg);
torch::Tensor mxfp4_dequant(const torch::Tensor& w, const torch::Tensor& scales);
torch::Tensor w4a16_dequant(const torch::Tensor& w, const torch::Tensor& scales,
                            int64_t group_size);
torch::Tensor mxfp4_gemv(const torch::Tensor& x, const torch::Tensor& w,
                         const torch::Tensor& scales);
void npu_chain_pack_a(const torch::Tensor& x, torch::Tensor& arena, int64_t padded_rows,
                      torch::Tensor& a_scale);
void npu_chain_pack_a_ptr(const torch::Tensor& x, int64_t arena_ptr, int64_t arena_len,
                          int64_t padded_rows, torch::Tensor& a_scale);
void npu_chain_epilogue(const torch::Tensor& c16, int64_t pitch, int64_t shift,
                        const torch::Tensor& a_scale, const torch::Tensor& b_scale,
                        torch::Tensor& out, int64_t rows, int64_t n, int64_t c_col,
                        int64_t row_off, int64_t col_off, bool accumulate);
void npu_chain_epilogue_ptr(int64_t c_ptr, int64_t c_len, int64_t pitch, int64_t shift,
                            const torch::Tensor& a_scale, const torch::Tensor& b_scale,
                            torch::Tensor& out, int64_t rows, int64_t n, int64_t c_col,
                            int64_t row_off, int64_t col_off, bool accumulate);
}

TORCH_LIBRARY(strix, m) {
  m.def(
      "gdn_gated_rmsnorm_h128_bf16(Tensor x, Tensor z, Tensor weight, "
      "float eps, int activation) -> Tensor");
  m.def("_wmma_bf16_tile(Tensor a, Tensor b) -> Tensor");
  // `activation` (only read when silu_mul) selects the fused epilogue's gate.
  m.def(
      "moe_gemm_bf16(Tensor(a!) c, Tensor a, Tensor b, Tensor sorted_ids, "
      "Tensor expert_ids, Tensor num_post_padded, Tensor? topk_weights, "
      "int top_k, int block_m, int block_n, bool silu_mul=False, "
      "str activation='silu') -> ()");
  m.def(
      "moe_gemm_w4a16(Tensor(a!) c, Tensor a, Tensor b, Tensor scales, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, "
      "Tensor? topk_weights, int top_k, int block_m, int block_n, "
      "bool silu_mul=False, str activation='silu', int group_size=32) -> ()");
  // Inkling 2 Mini NVFP4 expert GEMM, pre-tiled weights (CIRU-derived).
  m.def(
      "nvfp4_moe_wmma(Tensor(a!) out, Tensor act, Tensor packed, Tensor scales, "
      "Tensor amax, Tensor denominator, Tensor tiles, int max_ctas, "
      "int tile_rows, Tensor? gammas=None, float gate_cap=0.0, "
      "float up_cap=0.0, Tensor? row_token=None) -> ()");
  m.def(
      "nvfp4_moe_gemv(Tensor(a!) out, Tensor act, Tensor packed, Tensor scales, "
      "Tensor amax, Tensor denominator, Tensor tiles, int max_ctas, "
      "int tile_rows, Tensor? gammas=None, float gate_cap=0.0, "
      "float up_cap=0.0, Tensor? row_token=None) -> ()");
  m.def(
      "mxfp8_moe_wmma(Tensor(a!) out, Tensor act, Tensor weight, Tensor scales, "
      "Tensor tiles, int max_ctas, int tile_rows, Tensor? gammas=None, "
      "float gate_cap=0.0, float up_cap=0.0, Tensor? row_token=None) -> ()");
  // Qwen3.8-Flash-Next hyper-connection up GEMM fused with the gated mix.
  m.def("hc_up_gate_mix_bf16(Tensor(a!) y, Tensor x, Tensor a, Tensor w) -> ()");
  // Qwen4-35B-A3B hyper-connection combine_and_mix for prefill rows.
  m.def(
      "hc_prefill_mix_bf16(Tensor(a!) out, Tensor(b!) y, Tensor(c!) down, Tensor(d!) lowrank, "
      "Tensor(e!) part, Tensor(f!) rrms, Tensor residual, Tensor block_output, "
      "Tensor injection, Tensor norm_w, Tensor w_down, Tensor w_up, float eps) -> ()");
  m.def(
      "hc_dec_mix(Tensor(a!) res_out, Tensor(b!) xn_out, Tensor(c!) down_out, Tensor(d!) y, "
      "Tensor(e!) part, Tensor residual, Tensor block_output, Tensor injection, Tensor norm_w, "
      "Tensor wd, Tensor wd_s, Tensor wu, Tensor wu_s, float eps) -> ()");
  // Raon-1-mini mHC residual sites (4 streams): route + aggregate + RMSNorm of a
  // site, the mix of a site fused with the next site's route, the mix alone.
  // coef [T, 24] fp32 = h_pre, h_post, h_res; counters int32, zeroed once.
  m.def(
      "mhc_pre_bf16(Tensor(a!) branch_in, Tensor(b!) coef, Tensor stream, "
      "Tensor phi, Tensor params, Tensor norm_weight, Tensor(c!) counters, "
      "float sel_eps, float norm_eps, float post_factor) -> ()");
  m.def(
      "mhc_post_pre_bf16(Tensor(a!) new_stream, Tensor(b!) branch_in, "
      "Tensor(c!) coef, Tensor stream, Tensor branch_out, Tensor coef_in, "
      "Tensor phi, Tensor params, Tensor norm_weight, Tensor(d!) counters, "
      "float sel_eps, float norm_eps, float post_factor) -> ()");
  m.def(
      "mhc_post_bf16(Tensor(a!) new_stream, Tensor stream, Tensor branch_out, "
      "Tensor coef_in) -> ()");
  // Qwen3.8-Flash-Next QSA indexer scores (single request).
  m.def(
      "qsa_indexer_bf16(Tensor(a!) logits, Tensor(b!) visible, Tensor q, "
      "Tensor k_cache, Tensor block_table, Tensor positions, Tensor seq_lens, "
      "int compress_ratio, float score_divisor) -> ()");
  // Qwen3.8-Flash-Next QSA sparse attention over row unions (single request).
  m.def(
      "qsa_kv_to_f16(Tensor(a!) k16, Tensor(b!) v16, Tensor key_cache, "
      "Tensor value_cache, Tensor block_table, int tokens, Tensor? k_scale=None, "
      "Tensor? v_scale=None) -> ()");
  m.def(
      "qsa_union_attn_bf16(Tensor(a!) out, Tensor q, Tensor key_cache, "
      "Tensor value_cache, Tensor indices, Tensor block_table, int tokens=0, "
      "Tensor? k_scale=None, Tensor? v_scale=None) -> ()");
  // The same attention one query row per wave pair (dense per-row math), any batch.
  m.def(
      "qsa_rows_attn_bf16(Tensor(a!) out, Tensor q, Tensor key_cache, "
      "Tensor value_cache, Tensor indices, Tensor block_table, "
      "Tensor? token_to_req=None) -> ()");
  // The same attention at decode / verify batch sizes on an fp8 cache.
  m.def(
      "qsa_decode_fp8(Tensor(a!) out, Tensor q, Tensor key_cache, "
      "Tensor value_cache, Tensor indices, Tensor block_table, "
      "Tensor? token_to_req=None) -> ()");
  // int8 activations per (row, 128-element group) for moe_gemm_w4a8.
  m.def("moe_act_quant_i8(Tensor x, Tensor(a!) q, Tensor(b!) sa) -> ()");
  m.def(
      "moe_gemm_w4a8(Tensor(a!) c, Tensor qa, Tensor sa, Tensor b, Tensor scales, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, "
      "Tensor? topk_weights, int top_k, int block_m, int block_n, "
      "bool silu_mul=False, str activation='silu') -> ()");
  m.def(
      "moe_gemm_fp8(Tensor(a!) c, Tensor a, Tensor b, Tensor scales, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, "
      "Tensor? topk_weights, int top_k, int block_m, int block_n, "
      "bool silu_mul=False, str activation='silu') -> ()");
  m.def(
      "moe_gemm_fp8_raw(Tensor(a!) c, Tensor a, Tensor b, Tensor scales, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, "
      "Tensor? topk_weights, int top_k, int block_m, int block_n, "
      "bool silu_mul=False, str activation='silu') -> ()");
  // W8A8 int8 experts at prefill sizes (moe_align layout, iu8 WMMA), and the
  // per-token int8 quantization (vLLM's per_token_quant_int8) feeding them.
  m.def("moe_act_quant_tok_i8(Tensor x, Tensor(a!) q, Tensor(b!) s) -> ()");
  m.def(
      "moe_gemm_w8a8(Tensor(a!) c, Tensor qa, Tensor sa, Tensor b, Tensor w_scale, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, "
      "Tensor? topk_weights, int top_k, int block_m, int block_n, "
      "bool silu_mul=False) -> ()");
  // W8A8 int8 experts at decode sizes (<= 16 tokens), routed from topk_ids
  // directly; int8 act + act_scale, or bf16 act quantized per row in-kernel.
  m.def(
      "moe_w8a8_decode(Tensor(a!) out, Tensor act, Tensor? act_scale, Tensor w, "
      "Tensor w_scale, Tensor topk_ids, Tensor? topk_weights, int a_top_k, "
      "bool silu_mul) -> ()");
  // FP8 / int4 experts at decode sizes (<= 16 tokens), routed from topk_ids
  // directly; mode fp8_raw or w4, activation silu / gelu_tanh / none.
  m.def(
      "moe_decode(Tensor(a!) out, Tensor act, Tensor w, Tensor? w_scale, "
      "Tensor topk_ids, Tensor? topk_weights, int a_top_k, str mode, "
      "str activation) -> ()");
  // Raon-1-mini MXFP8 experts at decode / verify sizes (<= 512 routed
  // slots): w13 + SiTU-GLU (gate_cap > 0) or w2, each touched expert read
  // once for up to tb tokens routed to it.
  m.def(
      "raon_moe_mxfp8_decode(Tensor(a!) out, Tensor act, Tensor w, Tensor w_scale, "
      "Tensor ids, int a_top_k, float gate_cap, float up_cap, int tb) -> ()");
  // Raon-1-mini MXFP8 experts at prefill sizes (mxfp8_moe_wmma's layout and
  // launches): 16-row tiles past a block's rows skipped, fp16 activations in
  // (w2) and fp16 SiTU output (w13, out fp16).
  m.def(
      "raon_moe_mxfp8_wmma(Tensor(a!) out, Tensor act, Tensor weight, Tensor scales, "
      "Tensor tiles, int max_ctas, int tile_rows, Tensor? gammas=None, "
      "float gate_cap=0.0, float up_cap=0.0, Tensor? row_token=None) -> ()");
  // 1: both Raon MXFP8 expert ops above take the ktile weight layout (a 5-D
  // view, strix_vllm/raon1_moe_layout.py); the plugin repacks only then.
  m.def("raon_moe_ktile() -> int", []() -> int64_t { return 1; });
  m.def(
      "gdn_chunk_fwd_k128_v128_c64_bf16(Tensor(a!) o, Tensor(b!) final_state, "
      "Tensor(c!) a, Tensor(d!) p, Tensor(e!) gc, "
      "Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor initial_state, Tensor cu_seqlens, Tensor chunk_offsets, "
      "int max_chunks, float scale) -> ()");
  // Raon-1-mini RDA (Kimi Delta Attention, per-key-channel decay) chunked
  // prefill: gate, l2 norm, initial / final state and prefix-cache checkpoint
  // as the fork's chunk_kda_with_fused_gate; ws / egl are workspaces.
  m.def(
      "kda_chunk_fwd_k128_v128_c64_bf16(Tensor(a!) o, Tensor(b!) final_state, "
      "Tensor(c!)? checkpoint_state, Tensor? checkpoint_offsets, Tensor(d!) ws, "
      "Tensor(e!) egl, Tensor q, Tensor k, Tensor v, Tensor raw_g, Tensor raw_beta, "
      "Tensor? v_scale, Tensor A_log, Tensor dt_bias, Tensor initial_state, "
      "Tensor cu_seqlens, Tensor chunk_offsets, int max_chunks, float scale, "
      "float lower_bound) -> ()");
  // MLA prefill attention, q/k head 192, v head 128, one KV head per query
  // head, causal (new tokens) or not (context chunk), optional LSE [H, Tq].
  m.def(
      "mla_prefill_bf16(Tensor(a!) out, Tensor(b!)? lse, Tensor q, Tensor k, "
      "Tensor v, Tensor cu_seqlens_q, Tensor cu_seqlens_k, int max_tiles, "
      "float scale, bool causal) -> ()");
  // Absorbed MLA decode / verify attention: q_nope [B, H, 512] + q_pe
  // [B, H, 64] over one paged latent KV head [blocks, block_size, 576] (V =
  // its first 512), qlen = B / N query tokens per request, split-KV.
  m.def(
      "mla_decode_bf16(Tensor(a!) out, Tensor(b!)? lse, Tensor q_nope, "
      "Tensor q_pe, Tensor kv_cache, Tensor seq_lens, Tensor block_table, "
      "int num_splits, int min_chunk, float scale, bool causal) -> ()");
  m.def(
      "attn_prefill_bf16(Tensor(a!) out, Tensor q, Tensor key_cache, "
      "Tensor value_cache, Tensor? k_scale, Tensor? v_scale, "
      "Tensor cu_seqlens_q, Tensor seq_lens, "
      "Tensor block_table, Tensor tile_offsets, int max_tiles, float scale, "
      "int num_splits, int window_left=-1, Tensor? sinks=None, "
      "int split_keys=0, int pack_tiles=0) -> ()");
  m.def(
      "inkling_rel_attn_prefill(Tensor(a!) out, Tensor q, Tensor key_cache, "
      "Tensor value_cache, Tensor? k_scale, Tensor? v_scale, Tensor rel_logits, "
      "Tensor gate, Tensor sinks, Tensor cu_seqlens_q, Tensor seq_lens, "
      "Tensor block_table, Tensor tile_offsets, int max_tiles, float scale, "
      "int window_left, int q_tiles, int block_n, "
      "Tensor? rel_proj_t=None) -> ()");
  m.def(
      "inkling_rel_attn_decode(Tensor(a!) out, Tensor q, Tensor key_cache, "
      "Tensor value_cache, Tensor? k_scale, Tensor? v_scale, Tensor rel_logits, "
      "Tensor gate, Tensor sinks, Tensor cu_seqlens_q, Tensor seq_lens, "
      "Tensor block_table, float scale, int num_splits, "
      "int window_left=-1, int q_rows=1) -> ()");
  m.def(
      "inkling2_kv_conv(Tensor k, Tensor v, Tensor wk, Tensor wv, Tensor? k_dyn, "
      "Tensor? v_dyn, Tensor(a!) cache, Tensor(b!) key_cache, Tensor(c!) value_cache, "
      "Tensor kv_slot_mapping, Tensor positions, Tensor seq_idx, Tensor slot_mapping, "
      "Tensor block_table, Tensor query_start, float scale, float clip_threshold, "
      "float clip_eps, float norm_eps) -> ()");
  m.def(
      "attn_prefill32_bf16(Tensor(a!) out, Tensor q, Tensor key_cache, "
      "Tensor value_cache, Tensor cu_seqlens_q, Tensor seq_lens, "
      "Tensor block_table, Tensor tile_offsets, int max_tiles, float scale)"
      " -> ()");
  m.def(
      "w8a16_skinny_gemm(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_bias, int CuCount, int group_size) -> Tensor");
  // 1-16 rows; cfg -1 picks the tile by rows, 1..12 pin one
  // (bench/kernels/fp8_skinny.py). Block scales [ceil(N/128), K/128] or
  // row-expanded [N, K/128], or per-channel [N].
  m.def(
      "fp8_skinny_gemm(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_bias, int CuCount, int cfg=-1) -> Tensor");
  m.def("fp8_dequant(Tensor w, Tensor scales) -> Tensor");
  m.def("fp8_wmma_gemm(Tensor w, Tensor x, Tensor scales) -> Tensor");
  m.def("fp8_wmma_gemm_cfg(Tensor w, Tensor x, Tensor scales, int cfg) -> Tensor");
  m.def("fp8_wmma_gemm_raw(Tensor w, Tensor x, Tensor scales) -> Tensor");
  m.def("fp8_wmma_gemm_raw_cfg(Tensor w, Tensor x, Tensor scales, int cfg) -> Tensor");
  m.def(
      "attn_decode_bf16(Tensor(a!) out, Tensor q, Tensor key_cache, "
      "Tensor value_cache, Tensor seq_lens, Tensor block_table, float scale, "
      "int num_splits, int window_left=-1, Tensor? k_scale=None, "
      "Tensor? v_scale=None, Tensor? sinks=None) -> ()");
  m.def(
      "w4a16_wmma_gemm(Tensor x, Tensor w, Tensor scales, Tensor? bias, "
      "int group_size) -> Tensor");
  // Same schema as vLLM's _C::fused_gdn_decode_post_conv_mtp.
  m.def(
      "gdn_decode_mtp_bf16("
      "Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
      "Tensor state_indices, Tensor cu_seqlens, Tensor num_accepted_tokens, "
      "Tensor! state, Tensor output_gate, Tensor norm_weight, Tensor! out, "
      "float scale, float norm_eps=1e-5, "
      "str output_gate_activation='silu') -> ()");
  // vLLM's gdn_recoverssm_verify (ReplaySSM speculation): records the window in
  // correction / keys / decays, the checkpoint state is read only.
  m.def(
      "gdn_recoverssm_verify_bf16("
      "Tensor q, Tensor k, Tensor v, Tensor a, Tensor b, Tensor A_log, "
      "Tensor dt_bias, Tensor state, Tensor! correction, Tensor! keys, "
      "Tensor! decays, Tensor cu_seqlens, Tensor state_indices, Tensor! out, "
      "float scale, int null_block) -> ()");
  // Raon-1-mini RDA recurrence (per-key-channel decay, v scale folded in) at
  // decode (state_indices [T]) and verify (cu_seqlens / num_accepted).
  m.def(
      "kda_decode_bf16(Tensor(a!) out, Tensor qkv, Tensor raw_g, Tensor raw_beta, "
      "Tensor v_scale, Tensor A_log, Tensor dt_bias, Tensor(b!) state, "
      "Tensor state_indices, Tensor? cu_seqlens, Tensor? num_accepted, "
      "float scale, float lower_bound) -> ()");
  m.def("w8a8_wmma_gemm(Tensor in_w8, Tensor in_act, Tensor in_scale) -> Tensor");
  // Bench-only: the same GEMM on one of the fixed tile configs, for
  // bench/kernels/w8a8_gemm.py. M must be a multiple of 128.
  m.def(
      "w8a8_wmma_gemm_cfg(Tensor in_w8, Tensor in_act, Tensor in_scale, "
      "int cfg) -> Tensor");
  m.def("w4a8_wmma_gemm(Tensor in_w4, Tensor in_act, Tensor in_scale) -> Tensor");
  // W4A16 for 1-16 activation rows on vLLM's skinny int4 layout; cfg -1 picks
  // the tile, bench sweeps pass bit 0 (one row per wave) / bit 1 (64 KiB chunks).
  m.def(
      "w4a16_skinny_gemm(Tensor x, Tensor w, Tensor scales, Tensor? bias, "
      "int group_size, int cfg=-1) -> Tensor");
  // W4A16 for 1-64 rows (served for 15-64, speculative verify with several
  // requests) on the same layout: bf16 WMMA, weights streamed into registers.
  // cfg -1 default, bit 0 = no K stagger between workgroups (bench sweeps).
  m.def(
      "w4a16_stream_gemm(Tensor x, Tensor w, Tensor scales, Tensor? bias, "
      "int group_size, int cfg=-1) -> Tensor");
  // W8A16 for 1-64 rows (served past the skinny kernel's rows: speculative
  // verify) on dense_w8's uint8b128 copies: bf16 WMMA, weights streamed into
  // registers. group_size 128 or 0 (per channel); cfg bits 1-3 force split-K.
  m.def(
      "w8a16_stream_gemm(Tensor x, Tensor w, Tensor scales, Tensor? bias, "
      "int group_size, int cfg=-1) -> Tensor");
  // Native MXFP4 W4A16: packed e2m1 weights read in place, bf16 activations.
  m.def(
      "mxfp4_wmma_gemm(Tensor w, Tensor x, Tensor scales, Tensor? bias) "
      "-> Tensor");
  // Bench-only: the same GEMM on one fixed tile config, for
  // bench/kernels/mxfp4_gemm.py.
  m.def(
      "mxfp4_wmma_gemm_cfg(Tensor w, Tensor x, Tensor scales, Tensor? bias, "
      "int cfg) -> Tensor");
  m.def("mxfp4_gemv(Tensor x, Tensor w, Tensor scales) -> Tensor");
  m.def("mxfp4_dequant(Tensor w, Tensor scales) -> Tensor");
  m.def("w4a16_dequant(Tensor w, Tensor scales, int group_size) -> Tensor");
  m.def(
      "gdn_causal_conv1d_w4_bf16(Tensor(a!) out, Tensor x, Tensor weight, "
      "Tensor? bias, Tensor(b!) conv_states, Tensor cu_seqlens, "
      "Tensor cache_indices, Tensor? has_initial_state, bool silu) -> ()");
  // LFM2 ShortConv between in_proj and out_proj: bf16(B * x), causal conv
  // with the state update, times C, for decode / verify / prefill rows.
  m.def(
      "short_conv_bf16(Tensor(a!) y, Tensor bcx, Tensor weight, Tensor? bias, "
      "Tensor(b!) conv_states, int num_decode_tokens, Tensor? idx_d, "
      "Tensor? qsl_d, Tensor? num_accepted, Tensor? qsl_p, Tensor? idx_p, "
      "Tensor? has_init_p, int tok_per_block=0) -> ()");
  m.def(
      "gdn_post_conv_bf16(Tensor(a!) q, Tensor(b!) k, Tensor(c!) v, "
      "Tensor(d!) g, Tensor(e!) beta, Tensor conv, Tensor a, Tensor b, "
      "Tensor a_log, Tensor dt_bias, float eps) -> ()");
  // XDNA2 NPU chain programs (csrc/npu/c_api.cpp): bf16 activations -> per-row
  // fp32 scales + int8 codes in the chain A layout, and the int16 C arena ->
  // bf16 (strix_npu_ref_epilogue). The _ptr forms take the NPU's
  // host-registered arenas as raw device addresses.
  m.def(
      "npu_chain_pack_a(Tensor x, Tensor(a!) arena, int padded_rows, "
      "Tensor(b!) a_scale) -> ()");
  m.def(
      "npu_chain_pack_a_ptr(Tensor x, int arena_ptr, int arena_len, "
      "int padded_rows, Tensor(a!) a_scale) -> ()");
  m.def(
      "npu_chain_epilogue(Tensor c16, int pitch, int shift, Tensor a_scale, "
      "Tensor b_scale, Tensor(a!) out, int rows, int n, int c_col=0, "
      "int row_off=0, int col_off=0, bool accumulate=False) -> ()");
  m.def(
      "npu_chain_epilogue_ptr(int c_ptr, int c_len, int pitch, int shift, "
      "Tensor a_scale, Tensor b_scale, Tensor(a!) out, int rows, int n, "
      "int c_col=0, int row_off=0, int col_off=0, bool accumulate=False) -> ()");
}

TORCH_LIBRARY_IMPL(strix, CUDA, m) {
  m.impl("gdn_gated_rmsnorm_h128_bf16", &strix::gdn_gated_rmsnorm_h128_bf16);
  m.impl("_wmma_bf16_tile", &strix::_wmma_bf16_tile);
  m.impl("moe_gemm_bf16", &strix::moe_gemm_bf16);
  m.impl("moe_gemm_w4a16", &strix::moe_gemm_w4a16);
  m.impl("nvfp4_moe_wmma", &strix::nvfp4_moe_wmma);
  m.impl("mxfp8_moe_wmma", &strix::mxfp8_moe_wmma);
  m.impl("nvfp4_moe_gemv", &strix::nvfp4_moe_gemv);
  m.impl("moe_act_quant_i8", &strix::moe_act_quant_i8);
  m.impl("qsa_union_attn_bf16", &strix::qsa_union_attn_bf16);
  m.impl("qsa_rows_attn_bf16", &strix::qsa_rows_attn_bf16);
  m.impl("qsa_decode_fp8", &strix::qsa_decode_fp8);
  m.impl("qsa_kv_to_f16", &strix::qsa_kv_to_f16);
  m.impl("qsa_indexer_bf16", &strix::qsa_indexer_bf16);
  m.impl("hc_up_gate_mix_bf16", &strix::hc_up_gate_mix_bf16);
  m.impl("hc_prefill_mix_bf16", &strix::hc_prefill_mix_bf16);
  m.impl("hc_dec_mix", &strix::hc_dec_mix);
  m.impl("mhc_pre_bf16", &strix::mhc_pre_bf16);
  m.impl("mhc_post_pre_bf16", &strix::mhc_post_pre_bf16);
  m.impl("mhc_post_bf16", &strix::mhc_post_bf16);
  m.impl("moe_gemm_w4a8", &strix::moe_gemm_w4a8);
  m.impl("moe_gemm_fp8", &strix::moe_gemm_fp8);
  m.impl("moe_gemm_fp8_raw", &strix::moe_gemm_fp8_raw);
  m.impl("moe_act_quant_tok_i8", &strix::moe_act_quant_tok_i8);
  m.impl("moe_gemm_w8a8", &strix::moe_gemm_w8a8);
  m.impl("moe_w8a8_decode", &strix::moe_w8a8_decode);
  m.impl("moe_decode", &strix::moe_decode);
  m.impl("raon_moe_mxfp8_decode", &strix::raon_moe_mxfp8_decode);
  m.impl("raon_moe_mxfp8_wmma", &strix::raon_moe_mxfp8_wmma);
  m.impl("gdn_chunk_fwd_k128_v128_c64_bf16",
         &strix::gdn_chunk_fwd_k128_v128_c64_bf16);
  m.impl("kda_chunk_fwd_k128_v128_c64_bf16", &strix::kda_chunk_fwd_k128_v128_c64_bf16);
  m.impl("mla_prefill_bf16", &strix::mla_prefill_bf16);
  m.impl("mla_decode_bf16", &strix::mla_decode_bf16);
  m.impl("attn_prefill_bf16", &strix::attn_prefill_bf16);
  m.impl("inkling_rel_attn_prefill", &strix::inkling_rel_attn_prefill);
  m.impl("inkling_rel_attn_decode", &strix::inkling_rel_attn_decode);
  m.impl("inkling2_kv_conv", &strix::inkling2_kv_conv);
  m.impl("attn_prefill32_bf16", &strix::attn_prefill32_bf16);
  m.impl("w8a16_skinny_gemm", &strix::w8a16_skinny_gemm);
  m.impl("fp8_skinny_gemm", &strix::fp8_skinny_gemm);
  m.impl("fp8_dequant", &strix::fp8_dequant);
  m.impl("fp8_wmma_gemm", &strix::fp8_wmma_gemm);
  m.impl("fp8_wmma_gemm_cfg", &strix::fp8_wmma_gemm_cfg);
  m.impl("fp8_wmma_gemm_raw", &strix::fp8_wmma_gemm_raw);
  m.impl("fp8_wmma_gemm_raw_cfg", &strix::fp8_wmma_gemm_raw_cfg);
  m.impl("w8a8_wmma_gemm", &strix::w8a8_wmma_gemm);
  m.impl("w8a8_wmma_gemm_cfg", &strix::w8a8_wmma_gemm_cfg);
  m.impl("gdn_decode_mtp_bf16", &strix::gdn_decode_mtp_bf16);
  m.impl("gdn_recoverssm_verify_bf16", &strix::gdn_recoverssm_verify_bf16);
  m.impl("kda_decode_bf16", &strix::kda_decode_bf16);
  m.impl("w4a16_wmma_gemm", &strix::w4a16_wmma_gemm);
  m.impl("attn_decode_bf16", &strix::attn_decode_bf16);
  m.impl("w4a8_wmma_gemm", &strix::w4a8_wmma_gemm);
  m.impl("w4a16_skinny_gemm", &strix::w4a16_skinny_gemm);
  m.impl("w4a16_stream_gemm", &strix::w4a16_stream_gemm);
  m.impl("w8a16_stream_gemm", &strix::w8a16_stream_gemm);
  m.impl("mxfp4_wmma_gemm", &strix::mxfp4_wmma_gemm);
  m.impl("mxfp4_wmma_gemm_cfg", &strix::mxfp4_wmma_gemm_cfg);
  m.impl("mxfp4_gemv", &strix::mxfp4_gemv);
  m.impl("mxfp4_dequant", &strix::mxfp4_dequant);
  m.impl("w4a16_dequant", &strix::w4a16_dequant);
  m.impl("gdn_causal_conv1d_w4_bf16", &strix::gdn_causal_conv1d_w4_bf16);
  m.impl("gdn_post_conv_bf16", &strix::gdn_post_conv_bf16);
  m.impl("short_conv_bf16", &strix::short_conv_bf16);
  m.impl("npu_chain_pack_a", &strix::npu_chain_pack_a);
  m.impl("npu_chain_pack_a_ptr", &strix::npu_chain_pack_a_ptr);
  m.impl("npu_chain_epilogue", &strix::npu_chain_epilogue);
  m.impl("npu_chain_epilogue_ptr", &strix::npu_chain_epilogue_ptr);
}
