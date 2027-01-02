// SPDX-License-Identifier: GPL-3.0-only
// TORCH_LIBRARY(strix): the schemas of the HIP kernel ops and their CUDA
// kernels. The kernels themselves stay plain HIP + ATen (csrc/<family>/*.hip)
// and are declared here.
//
// The rest of the strix namespace is added by csrc/dispatch/ with
// TORCH_LIBRARY_FRAGMENT(strix):
//  - the family ops that route a call to a kernel (linear_fp8, linear_w8a16,
//    linear_w4a16, linear_w8a8, linear_mxfp4, dense_w8, lm_head_w8*, the MoE
//    plan and run ops), each with a *_choose twin that names the kernel;
//  - the policy ops a hot-A/B candidate overrides at the dispatcher
//    (fp8_skinny_cfg, w8a8_row_bounds, dense_w8_skinny_ok, the moe_* tile and
//    floor checks, ...) and the load-time prep ops;
//  - the Meta kernels of every op here (meta_ops.cpp), the select / registry
//    plumbing (strix_api.cpp, common.cpp) and the test ops (testing.cpp).
// The family ops call kernels and policies through the dispatcher
// (OpHandle), never directly, so an override of one reaches them. The pybind
// module strix._C (pymodule.cpp) carries the C++ constants and the registry.
// With STRIX_DISPATCH_ONLY=ON (build.sh) _C.so is built from csrc/dispatch/
// and csrc/registry/ alone, without this file: the CPU test build.
#include <torch/all.h>
#include <torch/library.h>

#include <tuple>

namespace strix {
torch::Tensor gdn_gated_rmsnorm_h128_bf16(const torch::Tensor& x,
                                          const torch::Tensor& z,
                                          const torch::Tensor& weight,
                                          double eps, int64_t activation);
torch::Tensor gdn_gated_rmsnorm_g64_bf16(const torch::Tensor& x,
                                         const torch::Tensor& z,
                                         const torch::Tensor& weight,
                                         double eps, int64_t activation,
                                         bool norm_before_gate);
torch::Tensor mamba_gated_rmsnorm_bf16(const torch::Tensor& x,
                                       const torch::Tensor& gate,
                                       const torch::Tensor& weight,
                                       int64_t group_size, double eps);
void rht2_bf16(const torch::Tensor& x, torch::Tensor& out);
torch::Tensor moe_topk_sum_bf16(const torch::Tensor& down, int64_t tokens,
                                int64_t top_k);
torch::Tensor moe_topk_sum_rmsnorm_bf16(const torch::Tensor& down,
                                        int64_t tokens, int64_t top_k,
                                        const torch::Tensor& norm_w,
                                        double eps);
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
void inkling_moe_route(torch::Tensor& src2dst, torch::Tensor& gammas, torch::Tensor& rows,
                       torch::Tensor& tiles, torch::Tensor& row_token, torch::Tensor& ws,
                       torch::Tensor& counts, const torch::Tensor& x, const torch::Tensor& gate_w,
                       const torch::Tensor& bias, const torch::Tensor& expert_bounds,
                       const std::optional<torch::Tensor>& padding,
                       const std::optional<torch::Tensor>& x16,
                       const std::optional<torch::Tensor>& partials, int64_t topk,
                       double route_scale, int64_t tile, int64_t max_ctas);
void inkling_moe_combine(torch::Tensor& out, const torch::Tensor& down,
                         const torch::Tensor& src2dst, int64_t topk);
void inkling_moe_gemv(torch::Tensor& out, const torch::Tensor& act, const torch::Tensor& weight,
                      const torch::Tensor& scales, const std::optional<torch::Tensor>& amax,
                      const std::optional<torch::Tensor>& denominator, const torch::Tensor& tiles,
                      int64_t max_ctas, int64_t tile_rows,
                      const std::optional<torch::Tensor>& gammas, double gate_cap,
                      double up_cap, const std::optional<torch::Tensor>& row_token,
                      const std::optional<torch::Tensor>& src2dst,
                      const std::optional<torch::Tensor>& comb_out,
                      const std::optional<torch::Tensor>& ws, int64_t topk);
void inkling_moe_gemm(torch::Tensor& out, const torch::Tensor& act, const torch::Tensor& weight,
                      const torch::Tensor& scales, const std::optional<torch::Tensor>& amax,
                      const std::optional<torch::Tensor>& denominator, const torch::Tensor& tiles,
                      int64_t max_ctas, int64_t tile_rows,
                      const std::optional<torch::Tensor>& gammas, double gate_cap,
                      double up_cap, const std::optional<torch::Tensor>& row_token, int64_t cfg,
                      const std::optional<torch::Tensor>& comb_acc,
                      const std::optional<torch::Tensor>& comb_row_token,
                      const std::optional<torch::Tensor>& ws);
void inkling_loop_blend(torch::Tensor& out, torch::Tensor& ws, const torch::Tensor& dest,
                        const torch::Tensor& message, const torch::Tensor& down,
                        const torch::Tensor& up, const torch::Tensor& norm_w, double pair_eps,
                        double norm_eps, int64_t grid);
void inkling_loop_big(torch::Tensor& out, const torch::Tensor& dest, const torch::Tensor& message,
                      const torch::Tensor& down, const torch::Tensor& up,
                      const torch::Tensor& norm_w, double pair_eps, double norm_eps);
void inkling_loop_split(torch::Tensor& out, torch::Tensor& ws, const torch::Tensor& dest,
                        const torch::Tensor& message, const torch::Tensor& down,
                        const torch::Tensor& up, const torch::Tensor& norm_w, double pair_eps,
                        double norm_eps);
void inkling_pair_rms_norm(torch::Tensor& out, const torch::Tensor& dest,
                           const torch::Tensor& message, double eps);
void inkling_blend_rms_norm(torch::Tensor& out, const torch::Tensor& dest,
                            const torch::Tensor& message, const torch::Tensor& gain_forget,
                            const torch::Tensor& norm_w, double norm_eps);
void inkling_moe_decode(torch::Tensor& out, torch::Tensor& ws, torch::Tensor& counts,
                        const torch::Tensor& x, const torch::Tensor& gate_w,
                        const torch::Tensor& bias, const torch::Tensor& expert_bounds,
                        const std::optional<torch::Tensor>& padding, const torch::Tensor& w13,
                        const torch::Tensor& w13_s, const std::optional<torch::Tensor>& w13_amax,
                        const std::optional<torch::Tensor>& w13_den, const torch::Tensor& w2,
                        const torch::Tensor& w2_s, const std::optional<torch::Tensor>& w2_amax,
                        const std::optional<torch::Tensor>& w2_den, int64_t topk,
                        double route_scale, double gate_cap, double up_cap, int64_t tile,
                        int64_t max_ctas, int64_t grid);
void moe_gemm_w4a16(torch::Tensor& c, const torch::Tensor& a,
                    const torch::Tensor& b, const torch::Tensor& scales,
                    const torch::Tensor& sorted_ids,
                    const torch::Tensor& expert_ids,
                    const torch::Tensor& num_post_padded,
                    const std::optional<torch::Tensor>& topk_weights,
                    int64_t top_k, int64_t block_m, int64_t block_n,
                    bool silu_mul, c10::string_view activation,
                    int64_t group_size);
void moe_gemm_w4a16_lut16(torch::Tensor& c, const torch::Tensor& a,
                          const torch::Tensor& b, const torch::Tensor& scales,
                          const torch::Tensor& sorted_ids,
                          const torch::Tensor& expert_ids,
                          const torch::Tensor& num_post_padded,
                          const std::optional<torch::Tensor>& topk_weights,
                          int64_t top_k, int64_t block_m, int64_t block_n,
                          bool silu_mul, c10::string_view activation,
                          int64_t group_size);
void hadamard128(const torch::Tensor& x, torch::Tensor& out);
torch::Tensor proj_ablate_bf16(const torch::Tensor& x, const torch::Tensor& r,
                               double alpha, bool norm_preserving,
                               bool positive_only);
torch::Tensor proj_ablate_multi_bf16(const torch::Tensor& x,
                                     const torch::Tensor& r_basis,
                                     const torch::Tensor& alphas,
                                     bool norm_preserving,
                                     bool positive_only);
void hc_combine_norm_bf16(torch::Tensor& out, torch::Tensor& y,
                          const torch::Tensor& residual,
                          const torch::Tensor& block_output,
                          const torch::Tensor& injection_logits,
                          const torch::Tensor& norm_weight, double eps,
                          int64_t hc_count);
void hc_combine_norm_inj_bf16(torch::Tensor& out, torch::Tensor& y,
                              torch::Tensor& next_inj,
                              const torch::Tensor& residual,
                              const torch::Tensor& block_output,
                              const torch::Tensor& injection_logits,
                              const torch::Tensor& norm_weight,
                              const torch::Tensor& w_inj, double eps,
                              int64_t hc_count);
void hc_silu_bf16(torch::Tensor& out, const torch::Tensor& x, int64_t hc_count);
void hc_gate_mix_bf16(torch::Tensor& out, const torch::Tensor& x,
                      const torch::Tensor& gate, int64_t hc_count);
void hc_combine_bf16(torch::Tensor& out, const torch::Tensor& residual,
                     const torch::Tensor& block_output,
                     const torch::Tensor& injection_logits, int64_t hc_count);
void grouped_gemma_rmsnorm_bf16(torch::Tensor& out, const torch::Tensor& x,
                                const torch::Tensor& weight, double eps,
                                int64_t num_groups);
void gemma4_routing_bf16(torch::Tensor& topk_weights, torch::Tensor& topk_ids,
                         const torch::Tensor& gating_output, int64_t top_k,
                         const std::optional<torch::Tensor>& per_expert_scale,
                         const std::optional<torch::Tensor>& is_padding);
void inkling2_sconv_bf16(torch::Tensor& out, const torch::Tensor& x,
                         const torch::Tensor& weight, torch::Tensor& cache,
                         const torch::Tensor& positions,
                         const torch::Tensor& block_table,
                         const torch::Tensor& seq_idx,
                         const torch::Tensor& slot_mapping,
                         const torch::Tensor& query_start,
                         int64_t stream_offset, int64_t stream_width,
                         double scale,
                         const std::optional<torch::Tensor>& addend,
                         const std::optional<torch::Tensor>& residual);
void inkling2_qr_rel_bf16(torch::Tensor& q_out, torch::Tensor& rel_out,
                          const torch::Tensor& q, const torch::Tensor& r,
                          const torch::Tensor& q_scale,
                          const torch::Tensor& r_scale,
                          const std::optional<torch::Tensor>& tau,
                          const std::optional<torch::Tensor>& rel_proj,
                          const std::optional<torch::Tensor>& seq_idx,
                          const std::optional<torch::Tensor>& cu_seqlens_q,
                          const std::optional<torch::Tensor>& seq_lens,
                          double clip_threshold, double rel_threshold,
                          double clip_eps, bool r_only);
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
void qsa_decode_i8(torch::Tensor& out, const torch::Tensor& q,
                   const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                   const torch::Tensor& k_scale, const torch::Tensor& v_scale,
                   const torch::Tensor& indices, const torch::Tensor& block_table,
                   const std::optional<torch::Tensor>& token_to_req);
void qsa_decode_k8v4(torch::Tensor& out, const torch::Tensor& q,
                     const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                     const torch::Tensor& k_scale, const torch::Tensor& v_scale,
                     const torch::Tensor& indices, const torch::Tensor& block_table,
                     const std::optional<torch::Tensor>& token_to_req);
void qsa_expand_indices(torch::Tensor& out,
                        const torch::Tensor& block_indices,
                        const torch::Tensor& query_positions,
                        const torch::Tensor& sequence_lengths,
                        const torch::Tensor& token_to_req,
                        int64_t compress_ratio, int64_t token_topk);
void qsa_prepare_bf16(
    torch::Tensor& q_out, torch::Tensor& state_cache,
    torch::Tensor& compressed_cache, torch::Tensor& main_q_out,
    torch::Tensor& main_gate_out, torch::Tensor& main_kv_cache,
    const torch::Tensor& q, const torch::Tensor& k,
    const torch::Tensor& positions, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& q_norm_weight, const torch::Tensor& k_norm_weight,
    const torch::Tensor& state_slots, const torch::Tensor& state_block_table,
    const torch::Tensor& query_start_loc,
    const torch::Tensor& logical_positions,
    const torch::Tensor& compressed_slots, const torch::Tensor& k_work_metadata,
    const torch::Tensor& main_qkv, const torch::Tensor& main_q_norm_weight,
    const torch::Tensor& main_k_norm_weight,
    const torch::Tensor& main_slot_mapping, double eps, double main_eps,
    double main_k_scale, double main_v_scale, int64_t compress_ratio,
    int64_t mrope_h, int64_t mrope_w, bool is_k_mrope,
    bool cache_has_rope_pos);
void moe_act_quant_i8(const torch::Tensor& x, torch::Tensor& q, torch::Tensor& sa);
void moe_gemm_w4a8(torch::Tensor& c, const torch::Tensor& qa,
                   const torch::Tensor& sa, const torch::Tensor& w,
                   const torch::Tensor& scales, const torch::Tensor& sorted_ids,
                   const torch::Tensor& expert_ids,
                   const torch::Tensor& num_post_padded,
                   const std::optional<torch::Tensor>& topk_weights,
                   int64_t top_k, int64_t block_m, int64_t block_n,
                   bool silu_mul, c10::string_view activation);
void moe_w4a8_pair(torch::Tensor& cache2, torch::Tensor& cache3, const torch::Tensor& x,
                   const torch::Tensor& w1, const torch::Tensor& w2, const torch::Tensor& s1,
                   const torch::Tensor& s2, const torch::Tensor& sorted_ids,
                   const torch::Tensor& expert_ids, const torch::Tensor& num_post_padded,
                   const std::optional<torch::Tensor>& topk_weights, int64_t top_k,
                   int64_t block_m, int64_t block_n, c10::string_view activation,
                   bool reduce_out);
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
void moe_gemm_i8_w8a16(torch::Tensor& c, const torch::Tensor& a,
                       const torch::Tensor& b, const torch::Tensor& scales,
                       const torch::Tensor& sorted_ids,
                       const torch::Tensor& expert_ids,
                       const torch::Tensor& num_post_padded,
                       const std::optional<torch::Tensor>& topk_weights,
                       int64_t top_k, int64_t block_m, int64_t block_n,
                       bool silu_mul, c10::string_view activation);
void moe_gemm_u8_w8a16(torch::Tensor& c, const torch::Tensor& a,
                       const torch::Tensor& b, const torch::Tensor& scales,
                       const torch::Tensor& sorted_ids,
                       const torch::Tensor& expert_ids,
                       const torch::Tensor& num_post_padded,
                       const std::optional<torch::Tensor>& topk_weights,
                       int64_t top_k, int64_t block_m, int64_t block_n,
                       bool silu_mul, c10::string_view activation,
                       int64_t group_size);
void moe_act_quant_tok_i8(const torch::Tensor& x, torch::Tensor& q, torch::Tensor& s);
void moe_gemm_w8a8(torch::Tensor& c, const torch::Tensor& qa, const torch::Tensor& sa,
                   const torch::Tensor& w, const torch::Tensor& w_scale,
                   const torch::Tensor& sorted_ids, const torch::Tensor& expert_ids,
                   const torch::Tensor& num_post_padded,
                   const std::optional<torch::Tensor>& topk_weights, int64_t top_k,
                   int64_t block_m, int64_t block_n, bool silu_mul);
void moe_w8a8_pair(torch::Tensor& cache2, torch::Tensor& cache3, const torch::Tensor& qa,
                   const torch::Tensor& sa, const torch::Tensor& w1, const torch::Tensor& w2,
                   const torch::Tensor& s1, const torch::Tensor& s2,
                   const torch::Tensor& sorted_ids, const torch::Tensor& expert_ids,
                   const torch::Tensor& num_post_padded,
                   const std::optional<torch::Tensor>& topk_weights, int64_t top_k,
                   int64_t block_m, int64_t block_n);
void moe_w8a8_decode(torch::Tensor& out, const torch::Tensor& act,
                     const std::optional<torch::Tensor>& act_scale, const torch::Tensor& w,
                     const torch::Tensor& w_scale, const torch::Tensor& topk_ids,
                     const std::optional<torch::Tensor>& topk_weights, int64_t a_top_k,
                     bool silu_mul);
void moe_decode(torch::Tensor& out, const torch::Tensor& act, const torch::Tensor& w,
                const std::optional<torch::Tensor>& w_scale, const torch::Tensor& topk_ids,
                const std::optional<torch::Tensor>& topk_weights, int64_t a_top_k,
                c10::string_view mode, c10::string_view activation);
void moe_gated_add_bf16(torch::Tensor& out, const torch::Tensor& routed,
                        const torch::Tensor& shared,
                        const torch::Tensor& gate_logit);
void raon_moe_mxfp8_decode(torch::Tensor& out, const torch::Tensor& act,
                           const torch::Tensor& w, const torch::Tensor& w_scale,
                           const torch::Tensor& ids, int64_t a_top_k, double gate_cap,
                           double up_cap, int64_t tb);
void raon_moe_w4_decode(torch::Tensor& out, const torch::Tensor& act,
                        const torch::Tensor& w, const torch::Tensor& w_scale,
                        const torch::Tensor& ids, int64_t a_top_k, double gate_cap,
                        double up_cap, int64_t tb);
void raon_moe_w8_decode(torch::Tensor& out, const torch::Tensor& act,
                        const torch::Tensor& w, const torch::Tensor& w_scale,
                        const torch::Tensor& ids, int64_t a_top_k, double gate_cap,
                        double up_cap, int64_t tb);
void raon_situ_glu_interleaved(torch::Tensor& out, const torch::Tensor& gate_up,
                               double gate_beta, double value_beta);
void raon_moe_sweep(torch::Tensor& out, torch::Tensor& partials, torch::Tensor& counters,
                    const torch::Tensor& act, const torch::Tensor& w,
                    const torch::Tensor& w_scale, const torch::Tensor& ids, int64_t a_top_k,
                    double gate_cap, double up_cap, int64_t tb, int64_t blocks,
                    int64_t kchunk);
void raon_route_bf16(torch::Tensor& ids, torch::Tensor& weights, torch::Tensor& partials,
                     torch::Tensor& counters, const torch::Tensor& x,
                     const torch::Tensor& gate_weight, const torch::Tensor& bias,
                     const std::optional<torch::Tensor>& padding, int64_t top_k,
                     double route_scale);
void raon_combine_bf16(torch::Tensor& out, const torch::Tensor& down, const torch::Tensor& sel,
                       const torch::Tensor& weights, const std::optional<torch::Tensor>& shared,
                       const std::optional<torch::Tensor>& steer, int64_t top_k, bool identity,
                       double alpha);
void raon_rda_value_scale(torch::Tensor& out, const torch::Tensor& beta_raw,
                          const torch::Tensor& w_raw);
void raon_rda_scale_v(torch::Tensor& out, const torch::Tensor& v, const torch::Tensor& scale,
                      int64_t head_dim);
void raon_route_layout(torch::Tensor& src2dst, torch::Tensor& gammas, torch::Tensor& rows,
                       torch::Tensor& tiles, torch::Tensor& row_token,
                       torch::Tensor& weights_out, torch::Tensor& ws, torch::Tensor& counts,
                       const torch::Tensor& x, const torch::Tensor& gate_weight,
                       const torch::Tensor& bias,
                       const std::optional<torch::Tensor>& expert_bounds,
                       const std::optional<torch::Tensor>& padding,
                       const std::optional<torch::Tensor>& x16,
                       const std::optional<torch::Tensor>& partials, int64_t top_k,
                       double route_scale, bool renormalize, int64_t tile, int64_t max_ctas);
void raon_moe_mxfp8_wmma(torch::Tensor& out, const torch::Tensor& act,
                         const torch::Tensor& weight, const torch::Tensor& scales,
                         const torch::Tensor& tiles, int64_t max_ctas, int64_t tile_rows,
                         const std::optional<torch::Tensor>& gammas, double gate_cap,
                         double up_cap, const std::optional<torch::Tensor>& row_token,
                         int64_t cfg = 0,
                         const std::optional<torch::Tensor>& comb_acc = std::nullopt,
                         const std::optional<torch::Tensor>& comb_row_token = std::nullopt,
                         const std::optional<torch::Tensor>& ws = std::nullopt,
                         const std::optional<torch::Tensor>& shared = std::nullopt,
                         const std::optional<torch::Tensor>& steer = std::nullopt,
                         double alpha = 0.0);
void gdn_chunk_fwd_k128_v128_c64_bf16(
    torch::Tensor& o, torch::Tensor& final_state, torch::Tensor& a,
    torch::Tensor& p, torch::Tensor& gc, const torch::Tensor& q,
    const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& g,
    const torch::Tensor& beta, const torch::Tensor& initial_state,
    const torch::Tensor& cu_seqlens, const torch::Tensor& chunk_offsets,
    int64_t max_chunks, double scale);
void gdn_chunk_fwd_ckpt_k128_v128_c64_bf16(
    torch::Tensor& o, torch::Tensor& final_state, torch::Tensor& checkpoint_state,
    const torch::Tensor& checkpoint_offsets, torch::Tensor& a, torch::Tensor& p,
    torch::Tensor& gc, const torch::Tensor& q, const torch::Tensor& k,
    const torch::Tensor& v, const torch::Tensor& g, const torch::Tensor& beta,
    const torch::Tensor& initial_state, const torch::Tensor& cu_seqlens,
    const torch::Tensor& chunk_offsets, int64_t max_chunks, double scale);
void gdn_chunk_fwd_k128_v64_c64_bf16(
    torch::Tensor& o, torch::Tensor& final_state, torch::Tensor& a,
    torch::Tensor& p, torch::Tensor& gc, const torch::Tensor& q,
    const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& g,
    const torch::Tensor& beta, const torch::Tensor& initial_state,
    const torch::Tensor& cu_seqlens, const torch::Tensor& chunk_offsets,
    int64_t max_chunks, double scale, bool l2norm);
void gdp_chunk_fwd_u2_k128_v64_c64_bf16(
    torch::Tensor& o, torch::Tensor& final_state, torch::Tensor& a,
    torch::Tensor& p, torch::Tensor& gc, const torch::Tensor& q,
    const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& g,
    const torch::Tensor& beta, const torch::Tensor& initial_state,
    const torch::Tensor& cu_seqlens, const torch::Tensor& chunk_offsets,
    int64_t max_chunks, double scale, bool l2norm);
void gdp_chunk_fwd_u3_k128_v64_c48_bf16(
    torch::Tensor& o, torch::Tensor& final_state, torch::Tensor& a,
    torch::Tensor& p, torch::Tensor& gc, const torch::Tensor& q,
    const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& g,
    const torch::Tensor& beta, const torch::Tensor& initial_state,
    const torch::Tensor& cu_seqlens, const torch::Tensor& chunk_offsets,
    int64_t max_chunks, double scale, bool l2norm);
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
void attn_rows_q8(torch::Tensor& out, const torch::Tensor& q, const torch::Tensor& key_cache,
                  const torch::Tensor& value_cache, const torch::Tensor& k_scale,
                  const torch::Tensor& v_scale, const torch::Tensor& cu_seqlens_q,
                  const torch::Tensor& seq_lens, const torch::Tensor& block_table, double scale,
                  int64_t rows, int64_t num_splits, int64_t split_keys, int64_t window_left);
void kv_cache_write_i8(const torch::Tensor& key, const torch::Tensor& value,
                       torch::Tensor& key_cache, torch::Tensor& value_cache,
                       torch::Tensor& k_scale, torch::Tensor& v_scale,
                       const torch::Tensor& slot_mapping);
void kv_cache_write_k8v4(const torch::Tensor& key, const torch::Tensor& value,
                         torch::Tensor& key_cache, torch::Tensor& value_cache,
                         torch::Tensor& k_scale, torch::Tensor& v_scale,
                         const torch::Tensor& slot_mapping);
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
void gdn_decode_bf16(
    const torch::Tensor& mixed_qkv, const torch::Tensor& a,
    const torch::Tensor& b, const torch::Tensor& a_log,
    const torch::Tensor& dt_bias, torch::Tensor& state, torch::Tensor& out,
    const torch::Tensor& state_indices, double scale, bool use_qk_l2norm);
void gdn_decode_mtp_bf16(
    const torch::Tensor& mixed_qkv, const torch::Tensor& a, const torch::Tensor& b,
    const torch::Tensor& a_log, const torch::Tensor& dt_bias,
    const torch::Tensor& state_indices, const torch::Tensor& cu_seqlens,
    const torch::Tensor& num_accepted_tokens, torch::Tensor& state,
    const torch::Tensor& output_gate, const torch::Tensor& norm_weight,
    torch::Tensor& out, double scale, double norm_eps,
    c10::string_view output_gate_activation);
void gdp_decode_bf16(torch::Tensor& out, const torch::Tensor& q,
                     const torch::Tensor& k, const torch::Tensor& v,
                     const torch::Tensor& g, const torch::Tensor& beta,
                     torch::Tensor& ssm_state,
                     const torch::Tensor& state_indices,
                     const torch::Tensor& query_start_loc,
                     const std::optional<torch::Tensor>& num_accepted_tokens);
void gdp_decode_fused_gates_bf16(
    torch::Tensor& out, const torch::Tensor& q, const torch::Tensor& k,
    const torch::Tensor& v, const torch::Tensor& gate_logits,
    const torch::Tensor& a_log, const torch::Tensor& dt_bias,
    std::optional<double> decay_lower_bound, torch::Tensor& ssm_state,
    const torch::Tensor& state_indices, const torch::Tensor& query_start_loc,
    const std::optional<torch::Tensor>& num_accepted_tokens);
torch::Tensor wide_residual_read_norm_bf16(const torch::Tensor& streams,
                                           const torch::Tensor& read_logit,
                                           const torch::Tensor& norm_w,
                                           double eps);
torch::Tensor wide_residual_write_bf16(const torch::Tensor& streams,
                                       const torch::Tensor& update,
                                       const torch::Tensor& write_logit,
                                       const torch::Tensor& retention_logit,
                                       double max_forget);
std::tuple<torch::Tensor, torch::Tensor> wide_residual_write_read_norm_bf16(
    const torch::Tensor& streams, const torch::Tensor& update,
    const torch::Tensor& write_logit, const torch::Tensor& retention_logit,
    double max_forget, const torch::Tensor& read_logit,
    const torch::Tensor& norm_w, double eps,
    const std::optional<torch::Tensor>& update2 = std::nullopt);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
wide_residual_write_read2_norm_bf16(
    const torch::Tensor& streams, const torch::Tensor& update,
    const std::optional<torch::Tensor>& update2,
    const torch::Tensor& write_logit, const torch::Tensor& retention_logit,
    double max_forget, const torch::Tensor& read_logit1,
    const torch::Tensor& norm_w1, double eps1, const torch::Tensor& read_logit2,
    const torch::Tensor& norm_w2, double eps2);
torch::Tensor clamped_relu2_bf16(const torch::Tensor& x, double clamp_scale,
                                 bool round_clamp);
std::tuple<torch::Tensor, torch::Tensor> gdp_gates(
    const torch::Tensor& gate_logits, const torch::Tensor& a_log,
    const torch::Tensor& dt_bias, int64_t num_v_heads,
    int64_t num_householder, std::optional<double> decay_lower_bound);
void gdn_recoverssm_verify_bf16(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& a_log,
    const torch::Tensor& dt_bias, const torch::Tensor& state,
    torch::Tensor& correction, torch::Tensor& keys, torch::Tensor& decays,
    const torch::Tensor& cu_seqlens, const torch::Tensor& state_indices,
    torch::Tensor& out, double scale, int64_t null_block);
void gdn_recoverssm_commit(
    const torch::Tensor& num_accepted, const std::optional<torch::Tensor>& request_indices,
    const torch::Tensor& state_indices, const torch::Tensor& query_start_loc,
    const std::optional<torch::Tensor>& block_table,
    const std::optional<torch::Tensor>& num_computed, torch::Tensor& commit_lens,
    torch::Tensor& final_indices, torch::Tensor& boundary_indices,
    torch::Tensor& boundary_lens, torch::Tensor& state, const torch::Tensor& state_addrs,
    const torch::Tensor& state_block_strides, const torch::Tensor& correction,
    const torch::Tensor& correction_addrs, const torch::Tensor& correction_block_strides,
    const torch::Tensor& keys, const torch::Tensor& key_addrs,
    const torch::Tensor& key_block_strides, const torch::Tensor& decays,
    const torch::Tensor& decay_addrs, const torch::Tensor& decay_block_strides,
    torch::Tensor& conv, const torch::Tensor& conv_addrs,
    const torch::Tensor& conv_block_strides, const torch::Tensor& conv_dim_strides,
    const torch::Tensor& conv_token_strides, int64_t conv_history, int64_t spec_query_len,
    int64_t mamba_block_size, int64_t null_block, int64_t rows);
void gemma_rmsnorm_bf16(torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& weight,
                        double eps, const std::optional<torch::Tensor>& residual,
                        const std::optional<torch::Tensor>& residual_out,
                        bool hadamard128 = false);
void fused_qk_rmsnorm_rope_gate_bf16(torch::Tensor& q_out, torch::Tensor& k_out,
                                     torch::Tensor& gate_out, const torch::Tensor& q_gate,
                                     const torch::Tensor& k, const torch::Tensor& q_weight,
                                     const torch::Tensor& k_weight,
                                     const torch::Tensor& cos_sin_cache,
                                     const torch::Tensor& positions, double eps,
                                     int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim,
                                     int64_t rotary_dim, int64_t mrope_sec_t, int64_t mrope_sec_h,
                                     int64_t mrope_sec_w, double norm_beta);
void fused_sigmoid_gate_mul_bf16(torch::Tensor& out, const torch::Tensor& x,
                                 const torch::Tensor& gate, bool hadamard128 = false);
void flint_rms_norm_bf16(torch::Tensor& out, const torch::Tensor& x,
                         const torch::Tensor& weight,
                         std::optional<torch::Tensor> residual, double eps,
                         bool hadamard128 = false);
void flint_silu_and_mul_bf16(torch::Tensor& out, const torch::Tensor& x,
                             bool hadamard128 = false);
void gelu_tanh_and_mul_bf16(torch::Tensor& out, const torch::Tensor& x,
                            bool hadamard128 = false);
void flint_qk_norm_rope_bf16(torch::Tensor& q_out, torch::Tensor& qkv,
                             const torch::Tensor& positions,
                             const torch::Tensor& q_weight,
                             const torch::Tensor& k_weight,
                             const std::optional<torch::Tensor>& cos_sin_cache,
                             double eps, int64_t num_q_heads,
                             int64_t num_kv_heads, int64_t head_dim);
void inkling2_attn_res_bf16(torch::Tensor& out, const torch::Tensor& stack,
                            const torch::Tensor& last,
                            const std::optional<torch::Tensor>& addend,
                            const torch::Tensor& queries,
                            const std::optional<torch::Tensor>& norm_weight,
                            double norm_eps, bool normalize_values,
                            double eps);
void kda_decode_bf16(torch::Tensor& out, const torch::Tensor& qkv, const torch::Tensor& raw_g,
                     const torch::Tensor& raw_beta, const std::optional<torch::Tensor>& v_scale,
                     const torch::Tensor& a_log, const torch::Tensor& dt_bias,
                     torch::Tensor& state, const torch::Tensor& state_indices,
                     const std::optional<torch::Tensor>& cu_seqlens,
                     const std::optional<torch::Tensor>& num_accepted, double scale,
                     double lower_bound, const std::optional<torch::Tensor>& w_raw);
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
void fp8_mqa_logits(torch::Tensor& out, const torch::Tensor& q,
                    const torch::Tensor& k, const torch::Tensor& k_scale,
                    const torch::Tensor& weights, const torch::Tensor& cu_seqlen_ks,
                    const torch::Tensor& cu_seqlen_ke);
void fp8_paged_mqa_logits(torch::Tensor& out, const torch::Tensor& q,
                          const torch::Tensor& kv_cache,
                          const torch::Tensor& weights,
                          const torch::Tensor& context_lens,
                          const torch::Tensor& block_tables,
                          int64_t max_model_len, bool ctx_per_row);
void sparse_mqa_fp8(torch::Tensor& out, torch::Tensor& max_logits,
                    torch::Tensor& lse, const torch::Tensor& q,
                    const torch::Tensor& kv, const torch::Tensor& indices,
                    const std::optional<torch::Tensor>& topk_length,
                    double sm_scale, int64_t num_splits,
                    const std::optional<torch::Tensor>& ws_o,
                    const std::optional<torch::Tensor>& ws_ml);
void gdn_causal_conv1d_w4_bf16(torch::Tensor& out, const torch::Tensor& x,
                               const torch::Tensor& weight,
                               const std::optional<torch::Tensor>& bias,
                               torch::Tensor& conv_states,
                               const torch::Tensor& cu_seqlens,
                               const torch::Tensor& cache_indices,
                               const std::optional<torch::Tensor>& has_initial_state,
                               bool silu);
std::tuple<torch::Tensor, torch::Tensor> mamba_chunk_cumsum(
    const torch::Tensor& dt, const torch::Tensor& A,
    const std::optional<torch::Tensor>& dt_bias,
    const torch::Tensor& cu_chunk_seqlens, int64_t chunk_size, bool dt_softplus,
    double dt_min, double dt_max);
torch::Tensor mamba_state_passing(
    const torch::Tensor& states, const torch::Tensor& dA_cumsum,
    const torch::Tensor& last_chunk_indices,
    const std::optional<torch::Tensor>& initial_states,
    const std::optional<torch::Tensor>& final_states,
    const std::optional<torch::Tensor>& final_state_indices);
torch::Tensor mamba_bmm(const torch::Tensor& c_input, const torch::Tensor& b_input,
                        const torch::Tensor& cu_chunk_seqlens, int64_t chunk_size);
void mamba_chunk_state(const torch::Tensor& x, const torch::Tensor& b,
                       const torch::Tensor& dt, const torch::Tensor& dA_cumsum,
                       const torch::Tensor& cu_chunk_seqlens, torch::Tensor& states);
void mamba_chunk_scan(
    const torch::Tensor& cb, const torch::Tensor& x, const torch::Tensor& dt,
    const torch::Tensor& dA_cumsum, const torch::Tensor& C,
    const torch::Tensor& states, const torch::Tensor& seq_idx,
    const torch::Tensor& cu_chunk_seqlens, torch::Tensor& out,
    const std::optional<torch::Tensor>& D,
    const std::optional<torch::Tensor>& initial_states);
void mamba_selective_scan_update(
    torch::Tensor& out, torch::Tensor& state, const torch::Tensor& x,
    const torch::Tensor& dt, const torch::Tensor& A, const torch::Tensor& B,
    const torch::Tensor& C, const torch::Tensor& D,
    const std::optional<torch::Tensor>& dt_bias,
    const torch::Tensor& state_batch_indices,
    const torch::Tensor& dst_state_batch_indices, int64_t null_block_id,
    bool dt_softplus);
void causal_conv1d_update_bf16(
    torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& weight,
    const std::optional<torch::Tensor>& bias, torch::Tensor& conv_states,
    const std::optional<torch::Tensor>& conv_state_indices,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    const std::optional<torch::Tensor>& query_start_loc, int64_t null_block_id,
    bool has_null_block, bool silu);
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
void gdn_conv_post_fused_bf16(
    torch::Tensor& q, torch::Tensor& k, torch::Tensor& v,
    torch::Tensor& g, torch::Tensor& beta,
    const torch::Tensor& x, const torch::Tensor& weight,
    const std::optional<torch::Tensor>& bias,
    torch::Tensor& conv_states,
    const torch::Tensor& cu_seqlens,
    const torch::Tensor& cache_indices,
    const std::optional<torch::Tensor>& has_initial_state,
    const torch::Tensor& a, const torch::Tensor& b,
    const torch::Tensor& a_log, const torch::Tensor& dt_bias,
    double eps, bool silu);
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
torch::Tensor w2a16_skinny_gemm(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& scales_mins,
                                const std::optional<torch::Tensor>& bias,
                                int64_t group_size);
torch::Tensor w4a16_stream_gemm(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& scales,
                                const std::optional<torch::Tensor>& bias,
                                int64_t group_size, int64_t cfg);
torch::Tensor fq4_w4a16_skinny_gemm(const torch::Tensor& x,
                                    const torch::Tensor& w_packed,
                                    const torch::Tensor& so_row,
                                    const std::optional<torch::Tensor>& bias,
                                    int64_t cfg);
torch::Tensor fq4_w4a16_stream_gemm(const torch::Tensor& x,
                                    const torch::Tensor& w_packed,
                                    const torch::Tensor& so_row,
                                    const std::optional<torch::Tensor>& bias,
                                    int64_t cfg);
torch::Tensor fq4_w4a8_wmma_gemm(const torch::Tensor& x,
                                 const torch::Tensor& w_packed,
                                 const torch::Tensor& so_col,
                                 const std::optional<torch::Tensor>& bias);
torch::Tensor fq4_dequant(const torch::Tensor& w_packed,
                          const torch::Tensor& so_row);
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
torch::Tensor lut16_wmma_gemm(const torch::Tensor& w, const torch::Tensor& x,
                              const torch::Tensor& scales,
                              const std::optional<torch::Tensor>& bias);
torch::Tensor lut16_stream_gemm(const torch::Tensor& x, const torch::Tensor& w,
                                const torch::Tensor& scales,
                                const std::optional<torch::Tensor>& bias,
                                int64_t cfg);
torch::Tensor lut16_gemv(const torch::Tensor& x, const torch::Tensor& w,
                         const torch::Tensor& scales);
torch::Tensor lut16_dequant(const torch::Tensor& w, const torch::Tensor& scales);
torch::Tensor w5_wmma_gemm(const torch::Tensor& w, const torch::Tensor& x,
                           const torch::Tensor& scales,
                           const std::optional<torch::Tensor>& bias);
torch::Tensor w5_stream_gemm(const torch::Tensor& x, const torch::Tensor& w,
                             const torch::Tensor& scales,
                             const std::optional<torch::Tensor>& bias,
                             int64_t cfg);
torch::Tensor w5_gemv(const torch::Tensor& x, const torch::Tensor& w,
                      const torch::Tensor& scales);
torch::Tensor w5_dequant(const torch::Tensor& w, const torch::Tensor& scales);
torch::Tensor w4a16_dequant(const torch::Tensor& w, const torch::Tensor& scales,
                            int64_t group_size);
torch::Tensor w8a16_dequant(const torch::Tensor& w, const torch::Tensor& scales,
                            int64_t group_size);
torch::Tensor lm_head_rescore_select_hip(const torch::Tensor& logits, int64_t k);
torch::Tensor bf16_gemv_f32(const torch::Tensor& x, const torch::Tensor& w);
void mistral5_sigmoid_routing(torch::Tensor& topk_weights,
                              torch::Tensor& topk_ids,
                              const torch::Tensor& gating_output,
                              const std::optional<torch::Tensor>& router_biases,
                              const std::optional<torch::Tensor>& is_padding,
                              double routed_scale, int64_t bias_space);
torch::Tensor mxfp4_gemv(const torch::Tensor& x, const torch::Tensor& w,
                         const torch::Tensor& scales);
torch::Tensor mxfp4_moe_gemm(const torch::Tensor& a, const torch::Tensor& w,
                             const torch::Tensor& w_scale,
                             const std::optional<torch::Tensor>& topk_weights,
                             const torch::Tensor& sorted_token_ids,
                             const torch::Tensor& expert_ids,
                             const torch::Tensor& num_tokens_post_padded,
                             int64_t n, int64_t k, int64_t top_k,
                             bool mul_routed_weight, int64_t block_size_m,
                             int64_t act_type, double clamp_scale,
                             bool round_clamp, bool sorted_io);
torch::Tensor mxfp4_moe_gemv(const torch::Tensor& a, const torch::Tensor& w,
                             const torch::Tensor& w_scale,
                             const std::optional<torch::Tensor>& topk_weights,
                             const torch::Tensor& topk_ids, int64_t n,
                             int64_t k, bool mul_routed_weight, int64_t act_type,
                             double clamp_scale, bool round_clamp);
torch::Tensor mxfp8_wmma_gemm(const torch::Tensor& x, const torch::Tensor& w,
                              const torch::Tensor& scales,
                              const std::optional<torch::Tensor>& bias);
torch::Tensor mxfp8_wmma_gemm_cfg(const torch::Tensor& x, const torch::Tensor& w,
                                  const torch::Tensor& scales,
                                  const std::optional<torch::Tensor>& bias,
                                  int64_t cfg);
torch::Tensor mxfp8_gemv(const torch::Tensor& x, const torch::Tensor& w,
                         const torch::Tensor& scales);
torch::Tensor mxfp8_dequant(const torch::Tensor& w, const torch::Tensor& scales);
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
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> npu_moe_bucket(
    const torch::Tensor& topk_ids, int64_t e_npu);
torch::Tensor npu_moe_pack_a_ptr(const torch::Tensor& x, const torch::Tensor& slot_ids,
                                 int64_t top_k, const torch::Tensor& expert_meta,
                                 const torch::Tensor& group_map, int64_t arena_ptr,
                                 int64_t arena_len, torch::Tensor& a_scales);
torch::Tensor npu_moe_epilogue_act_ptr(int64_t c_ptr, int64_t c_len, int64_t pitch,
                                       int64_t shift, const torch::Tensor& a_scales,
                                       const torch::Tensor& b_scales,
                                       const torch::Tensor& slot_ids,
                                       const torch::Tensor& expert_meta, int64_t total_rows,
                                       torch::Tensor& cache2, int64_t act_kind);
void suffix_cascade_propose(
    const torch::Tensor& token_ids, const torch::Tensor& idx_mapping,
    const torch::Tensor& total_len, const torch::Tensor& num_sampled,
    const torch::Tensor& last_sampled, const torch::Tensor& neural_drafts,
    torch::Tensor& scratch, const torch::Tensor& corpus,
    const torch::Tensor& table, torch::Tensor& out_drafts,
    torch::Tensor& used_suffix, torch::Tensor& match_len_out,
    torch::Tensor& num_valid_out,
    const std::optional<torch::Tensor>& accept_stats,
    const std::optional<torch::Tensor>& last_bucket,
    const std::optional<torch::Tensor>& last_valid,
    const std::optional<torch::Tensor>& neural_conf,
    const std::optional<torch::Tensor>& out_conf,
    const std::optional<torch::Tensor>& neural_valid, int64_t eff_k_neural,
    int64_t max_depth, int64_t min_match, int64_t min_valid,
    int64_t max_model_len, bool has_corpus, bool adaptive, bool extend);
void suffix_corpus_ingest(const torch::Tensor& token_ids,
                          const torch::Tensor& docs,
                          const torch::Tensor& total_len,
                          torch::Tensor& corpus, torch::Tensor& corpus_head,
                          torch::Tensor& doc_seq, torch::Tensor& ingest_out,
                          torch::Tensor& table, int64_t max_model_len);
void suffix_observe(const torch::Tensor& idx_mapping,
                    const torch::Tensor& num_sampled,
                    const torch::Tensor& num_rejected,
                    torch::Tensor& accept_stats, torch::Tensor& last_bucket,
                    const torch::Tensor& last_valid);
void suffix_cascade_sync_logits(
    torch::Tensor& draft_logits,
    const std::optional<torch::Tensor>& row_mapping,
    const torch::Tensor& idx_mapping, const torch::Tensor& used_suffix,
    const torch::Tensor& out_drafts, torch::Tensor& prev_suffix_tok,
    const std::optional<torch::Tensor>& cached_cand, int64_t eff_k_neural,
    int64_t k_neural);
}

TORCH_LIBRARY(strix, m) {
  m.def(
      "gdn_gated_rmsnorm_h128_bf16(Tensor x, Tensor z, Tensor weight, "
      "float eps, int activation) -> Tensor");
  m.def(
      "gdn_gated_rmsnorm_g64_bf16(Tensor x, Tensor z, Tensor weight, "
      "float eps, int activation, bool norm_before_gate) -> Tensor");
  m.def(
      "mamba_gated_rmsnorm_bf16(Tensor x, Tensor gate, Tensor weight, "
      "int group_size, float eps) -> Tensor");
  m.def("rht2_bf16(Tensor x, Tensor(a!) out) -> ()");
  m.def("moe_topk_sum_bf16(Tensor down, int tokens, int top_k) -> Tensor");
  m.def(
      "moe_topk_sum_rmsnorm_bf16(Tensor down, int tokens, int top_k, "
      "Tensor norm_w, float eps) -> Tensor");
  m.def("_wmma_bf16_tile(Tensor a, Tensor b) -> Tensor");
  // `activation` selects the fused epilogue: silu/gelu_tanh for gated w13,
  // relu2_no_mul for full-width non-gated w13, or none for w2.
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
  m.def(
      "moe_gemm_w4a16_lut16(Tensor(a!) c, Tensor a, Tensor b, Tensor scales, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, "
      "Tensor? topk_weights, int top_k, int block_m, int block_n, "
      "bool silu_mul=False, str activation='silu', int group_size=32) -> ()");
  // Orthogonal 128-point Walsh-Hadamard transform along the last dim of bf16 [R, D].
  m.def("hadamard128(Tensor x, Tensor(a!) out) -> ()");
  // v1 single-direction projection of contiguous BF16 rows against an FP32
  // unit direction.  The output is freshly allocated and contiguous.
  m.def(
      "proj_ablate_bf16(Tensor x, Tensor r, float alpha, bool norm_preserving, "
      "bool positive_only) -> Tensor");
  // v2 multi-direction (K in 1..4) orthonormal subspace projection of
  // contiguous BF16 rows against an FP32 [K, D] basis and FP32 [K] alphas.
  m.def(
      "proj_ablate_multi_bf16(Tensor x, Tensor r_basis, Tensor alphas, "
      "bool norm_preserving, bool positive_only) -> Tensor");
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
  // Inkling 2 Mini MoE in HIP (csrc/moe/inkling_moe_*.hip; the family op
  // inkling2_moe in csrc/dispatch/inkling2_moe.cpp calls them). Routing: the
  // router, top-8 and the tile layout (T <= 64 one launch; T > 64 two, and
  // x16 gets x as fp16); counts / ws zeroed and left zeroed.
  m.def(
      "inkling_moe_route(Tensor(a!) src2dst, Tensor(b!) gammas, Tensor(c!) rows, "
      "Tensor(d!) tiles, Tensor(e!) row_token, Tensor(f!) ws, Tensor(g!) counts, "
      "Tensor x, Tensor gate_w, Tensor bias, Tensor expert_bounds, Tensor? padding, "
      "Tensor(h!)? x16, Tensor(i!)? partials, int topk, float route_scale, int tile, "
      "int max_ctas) -> ()");
  m.def("inkling_moe_combine(Tensor(a!) out, Tensor down, Tensor src2dst, int topk) -> ()");
  // Expert GEMV for <= 16-row tiles, NVFP4 or MXFP8; comb_out fuses the
  // combine into w2 (ws: the zeroed workspace).
  m.def(
      "inkling_moe_gemv(Tensor(a!) out, Tensor act, Tensor weight, Tensor scales, "
      "Tensor? amax, Tensor? denominator, Tensor tiles, int max_ctas, int tile_rows, "
      "Tensor? gammas=None, float gate_cap=0.0, float up_cap=0.0, Tensor? row_token=None, "
      "Tensor? src2dst=None, Tensor(b!)? comb_out=None, Tensor(c!)? ws=None, "
      "int topk=8) -> ()");
  // Grouped expert GEMM v2, every tile size; act / out fp16 or bf16.
  // When comb_acc (fp32 [T, N], zeroed), comb_row_token (int32 [rows]) and
  // ws (int32 [1024], zeroed and left zero) are passed, w2 accumulates into
  // comb_acc via fp32 atomicAdd and reduces to bf16 out [T, N] in the
  // epilogue (fusing combine without a down buffer).
  m.def(
      "inkling_moe_gemm(Tensor(a!) out, Tensor act, Tensor weight, Tensor scales, "
      "Tensor? amax, Tensor? denominator, Tensor tiles, int max_ctas, int tile_rows, "
      "Tensor? gammas=None, float gate_cap=0.0, float up_cap=0.0, Tensor? row_token=None, "
      "int cfg=0, Tensor(b!)? comb_acc=None, Tensor? comb_row_token=None, "
      "Tensor(c!)? ws=None) -> ()");
  // Inkling 2 loop controllers (inkling2_loop_blend in
  // csrc/dispatch/inkling2_loop.cpp calls it): pair norms, down, up, blend
  // and RMSNorm of 1..64 tokens of every stream in one launch; ws int32
  // [>= 512] zeroed (left zeroed); grid 0 = one wave of persistent blocks.
  m.def(
      "inkling_loop_blend(Tensor(a!) out, Tensor(b!) ws, Tensor dest, Tensor message, "
      "Tensor down, Tensor up, Tensor norm_w, float pair_eps, float norm_eps, int grid=0) -> ()");
  // The same blend for any batch (prefill sizes; csrc/dispatch/inkling2_loop.cpp
  // calls it, opt-in): a block per 16 rows of a stream, down and up on WMMA.
  m.def(
      "inkling_loop_big(Tensor(a!) out, Tensor dest, Tensor message, Tensor down, Tensor up, "
      "Tensor norm_w, float pair_eps, float norm_eps) -> ()");
  // Two-launch split-K blend for T <= 16 without persistent ticket spinning.
  m.def(
      "inkling_loop_split(Tensor(a!) out, Tensor(b!) ws, Tensor dest, Tensor message, "
      "Tensor down, Tensor up, Tensor norm_w, float pair_eps, float norm_eps) -> ()");
  // General-D fp32->bf16 pair RMSNorm and blend+RMSNorm for Inkling 2 loop.
  m.def(
      "inkling_pair_rms_norm(Tensor(a!) out, Tensor dest, Tensor message, float eps) -> ()");
  m.def(
      "inkling_blend_rms_norm(Tensor(a!) out, Tensor dest, Tensor message, "
      "Tensor gain_forget, Tensor norm_w, float norm_eps) -> ()");
  // The whole layer for T <= 64 in one launch (route, w13, w2, combine).
  m.def(
      "inkling_moe_decode(Tensor(a!) out, Tensor(b!) ws, Tensor(c!) counts, Tensor x, "
      "Tensor gate_w, Tensor bias, Tensor expert_bounds, Tensor? padding, Tensor w13, "
      "Tensor w13_s, Tensor? w13_amax, Tensor? w13_den, Tensor w2, Tensor w2_s, "
      "Tensor? w2_amax, Tensor? w2_den, int topk, float route_scale, float gate_cap, "
      "float up_cap, int tile, int max_ctas, int grid=0) -> ()");
  // Qwen4Exp hyper-connection combine + per-stream GemmaRMSNorm (one workgroup
  // per row, HIP twin of qwen4_exp_triton._hc_combine_norm_rows_kernel).
  m.def(
      "hc_combine_norm_bf16(Tensor(a!) out, Tensor(b!) y, Tensor residual, "
      "Tensor block_output, Tensor injection_logits, Tensor norm_weight, "
      "float eps, int hc_count) -> ()");
  m.def(
      "hc_combine_norm_inj_bf16(Tensor(a!) out, Tensor(b!) y, Tensor(c!) next_inj, "
      "Tensor residual, Tensor block_output, Tensor injection_logits, "
      "Tensor norm_weight, Tensor w_inj, float eps, int hc_count) -> ()");
  // Qwen4Exp hyper-connection elementwise & grouped GemmaRMSNorm ops
  // (HIP twins of vllm/models/qwen4_exp/amd/ops/hc.py).
  m.def("hc_silu_bf16(Tensor(a!) out, Tensor x, int hc_count) -> ()");
  m.def("hc_gate_mix_bf16(Tensor(a!) out, Tensor x, Tensor gate, int hc_count) -> ()");
  m.def(
      "hc_combine_bf16(Tensor(a!) out, Tensor residual, Tensor block_output, "
      "Tensor injection_logits, int hc_count) -> ()");
  m.def(
      "grouped_gemma_rmsnorm_bf16(Tensor(a!) out, Tensor x, Tensor weight, "
      "float eps, int num_groups) -> ()");
  // Gemma-4 MoE routing: top-k selection (ties to lower index), top-k
  // renormalized softmax, optional per-expert scale, optional padding mask.
  m.def(
      "gemma4_routing_bf16(Tensor(a!) topk_weights, Tensor(b!) topk_ids, "
      "Tensor gating_output, int top_k, Tensor? per_expert_scale=None, "
      "Tensor? is_padding=None) -> ()");
  // Inkling 2 hidden-stream short conv over the paged conv-state cache.
  m.def(
      "inkling2_sconv_bf16(Tensor(a!) out, Tensor x, Tensor weight, "
      "Tensor(b!) cache, Tensor positions, Tensor block_table, Tensor seq_idx, "
      "Tensor slot_mapping, Tensor query_start, int stream_offset, "
      "int stream_width, float scale, Tensor? addend=None, "
      "Tensor(a)? residual=None) -> ()");
  // Inkling 2 attention-prologue Q/R per-head L2 clipping and sheared relative
  // logits (r @ rel_proj + pad, or clipped r when r_only=True).
  m.def(
      "inkling2_qr_rel_bf16(Tensor(a!) q_out, Tensor(b!) rel_out, Tensor q, "
      "Tensor r, Tensor q_scale, Tensor r_scale, Tensor? tau, "
      "Tensor? rel_proj, Tensor? seq_idx, Tensor? cu_seqlens_q, "
      "Tensor? seq_lens, float clip_threshold, float rel_threshold, "
      "float clip_eps=1e-6, bool r_only=False) -> ()");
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
  // The same attention at decode / verify batch sizes on an int8_per_token_head cache.
  m.def(
      "qsa_decode_i8(Tensor(a!) out, Tensor q, Tensor key_cache, "
      "Tensor value_cache, Tensor k_scale, Tensor v_scale, Tensor indices, "
      "Tensor block_table, Tensor? token_to_req=None) -> ()");
  // The same attention at decode / verify batch sizes on a k8v4_per_token_head cache.
  m.def(
      "qsa_decode_k8v4(Tensor(a!) out, Tensor q, Tensor key_cache, "
      "Tensor value_cache, Tensor k_scale, Tensor v_scale, Tensor indices, "
      "Tensor block_table, Tensor? token_to_req=None) -> ()");
  // Qwen4Exp QSA compressed-block index expansion + causal open-group tail.
  m.def(
      "qsa_expand_indices(Tensor(a!) out, Tensor block_indices, "
      "Tensor query_positions, Tensor sequence_lengths, Tensor token_to_req, "
      "int compress_ratio, int token_topk) -> ()");
  // Qwen4Exp fused QSA prepare (main QK-norm/RoPE/gate/KV-cache + indexer Q
  // norm/RoPE + indexer K group compression and raw-state ring commit).
  m.def(
      "qsa_prepare_bf16(Tensor(a!) q_out, Tensor(b!) state_cache, "
      "Tensor(c!) compressed_cache, Tensor(d!) main_q_out, "
      "Tensor(e!) main_gate_out, Tensor(f!) main_kv_cache, "
      "Tensor q, Tensor k, Tensor positions, Tensor cos_sin_cache, "
      "Tensor q_norm_weight, Tensor k_norm_weight, Tensor state_slots, "
      "Tensor state_block_table, Tensor query_start_loc, "
      "Tensor logical_positions, Tensor compressed_slots, "
      "Tensor k_work_metadata, Tensor main_qkv, Tensor main_q_norm_weight, "
      "Tensor main_k_norm_weight, Tensor main_slot_mapping, "
      "float eps, float main_eps, float main_k_scale, float main_v_scale, "
      "int compress_ratio, int mrope_h, int mrope_w, "
      "bool is_k_mrope, bool cache_has_rope_pos) -> ()");
  // int8 activations per (row, 128-element group) for moe_gemm_w4a8.
  m.def("moe_act_quant_i8(Tensor x, Tensor(a!) q, Tensor(b!) sa) -> ()");
  m.def(
      "moe_gemm_w4a8(Tensor(a!) c, Tensor qa, Tensor sa, Tensor b, Tensor scales, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, "
      "Tensor? topk_weights, int top_k, int block_m, int block_n, "
      "bool silu_mul=False, str activation='silu') -> ()");
  // Both w4a8 expert GEMMs (quantize x, w13 with its output quantized in
  // the epilogue, w2): bit-identical to moe_act_quant_i8 + moe_gemm_w4a8 x2.
  m.def(
      "moe_w4a8_pair(Tensor(a!) cache2, Tensor(b!) cache3, Tensor x, Tensor w1, Tensor w2, "
      "Tensor s1, Tensor s2, Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, "
      "Tensor? topk_weights, int top_k, int block_m, int block_n, str activation='silu', "
      "bool reduce_out=False) -> ()");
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
  m.def(
      "moe_gemm_i8_w8a16(Tensor(a!) c, Tensor a, Tensor b, Tensor scales, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, "
      "Tensor? topk_weights, int top_k, int block_m, int block_n, "
      "bool silu_mul=False, str activation='silu') -> ()");
  m.def(
      "moe_gemm_u8_w8a16(Tensor(a!) c, Tensor a, Tensor b, Tensor scales, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, "
      "Tensor? topk_weights, int top_k, int block_m, int block_n, "
      "bool silu_mul=False, str activation='silu', int group_size=128) -> ()");
  // W8A8 int8 experts at prefill sizes (moe_align layout, iu8 WMMA), and the
  // per-token int8 quantization (vLLM's per_token_quant_int8) feeding them.
  m.def("moe_act_quant_tok_i8(Tensor x, Tensor(a!) q, Tensor(b!) s) -> ()");
  m.def(
      "moe_gemm_w8a8(Tensor(a!) c, Tensor qa, Tensor sa, Tensor b, Tensor w_scale, "
      "Tensor sorted_ids, Tensor expert_ids, Tensor num_post_padded, "
      "Tensor? topk_weights, int top_k, int block_m, int block_n, "
      "bool silu_mul=False) -> ()");
  // Both W8A8 prefill expert GEMMs in two launches: w13 fuses silu_and_mul +
  // per-64-group int8 quantization into cache2's storage, w2 folds per-64-group
  // scales and writes coalesced bf16 rows to cache3.
  m.def(
      "moe_w8a8_pair(Tensor(a!) cache2, Tensor(b!) cache3, Tensor qa, Tensor sa, "
      "Tensor w1, Tensor w2, Tensor s1, Tensor s2, Tensor sorted_ids, Tensor expert_ids, "
      "Tensor num_post_padded, Tensor? topk_weights, int top_k, int block_m, "
      "int block_n) -> ()");
  // W8A8 int8 experts at decode sizes (<= 16 tokens), routed from topk_ids
  // directly; int8 act + act_scale, or bf16 act quantized per row in-kernel.
  m.def(
      "moe_w8a8_decode(Tensor(a!) out, Tensor act, Tensor? act_scale, Tensor w, "
      "Tensor w_scale, Tensor topk_ids, Tensor? topk_weights, int a_top_k, "
      "bool silu_mul) -> ()");
  // BF16 / FP8 / int4 experts at decode sizes (<= 16 tokens), routed from
  // topk_ids directly; mode bf16 / fp8_raw / w4, with the corresponding
  // non-gated ReLU² or gated activation epilogue.
  m.def(
      "moe_decode(Tensor(a!) out, Tensor act, Tensor w, Tensor? w_scale, "
      "Tensor topk_ids, Tensor? topk_weights, int a_top_k, str mode, "
      "str activation) -> ()");
  // MoE shared-expert gated residual combine (out may alias routed in place):
  // out = bf16(routed + bf16(bf16(sigmoid(gate_logit)) * shared)).
  m.def(
      "moe_gated_add_bf16(Tensor(a!) out, Tensor(a) routed, Tensor shared, "
      "Tensor gate_logit) -> ()");
  // Raon-1-mini MXFP8 experts at decode / verify sizes (<= 512 routed
  // slots): w13 + SiTU-GLU (gate_cap > 0) or w2, each touched expert read
  // once for up to tb tokens routed to it.
  m.def(
      "raon_moe_mxfp8_decode(Tensor(a!) out, Tensor act, Tensor w, Tensor w_scale, "
      "Tensor ids, int a_top_k, float gate_cap, float up_cap, int tb) -> ()");
  // Raon-1-mini W4A16-g32 (compressed-tensors) experts at decode / verify
  // sizes: same routing and SiTU epilogue as raon_moe_mxfp8_decode, weights
  // packed int32 [E, N, K / 8] with bf16 group scales [E, N, K / 32].
  m.def(
      "raon_moe_w4_decode(Tensor(a!) out, Tensor act, Tensor w, Tensor w_scale, "
      "Tensor ids, int a_top_k, float gate_cap, float up_cap, int tb) -> ()");
  // Raon-1-mini W8A16 (compressed-tensors uint8b128, group_size 32/64/128)
  // experts at decode / verify sizes: packed int32 [E, N, K / 4] with bf16
  // group scales [E, N, K / group_size].
  m.def(
      "raon_moe_w8_decode(Tensor(a!) out, Tensor act, Tensor w, Tensor w_scale, "
      "Tensor ids, int a_top_k, float gate_cap, float up_cap, int tb) -> ()");
  // Raon-1-mini SiTU-GLU of interleaved (gate, up) pairs on the
  // compressed-tensors prefill path (M > 64 tokens): bit for bit the fork's
  // eager fp32 situ_glu_interleaved, one round-to-nearest-even bf16 store.
  m.def(
      "raon_situ_glu_interleaved(Tensor(a!) out, Tensor gate_up, float gate_beta, "
      "float value_beta) -> ()");
  // Raon-1-mini MXFP8 experts at prefill sizes: BM=32/64/128/256 with 64x32
  // wave tiles, fp16 activations in (w2, or x16 on w13), fp16 SiTU output
  // (w13, out fp16), and optional fused w2 combine into comb_acc / bf16 out.
  m.def(
      "raon_moe_mxfp8_wmma(Tensor(a!) out, Tensor act, Tensor weight, Tensor scales, "
      "Tensor tiles, int max_ctas, int tile_rows, Tensor? gammas=None, "
      "float gate_cap=0.0, float up_cap=0.0, Tensor? row_token=None, int cfg=0, "
      "Tensor(b!)? comb_acc=None, Tensor? comb_row_token=None, Tensor(c!)? ws=None, "
      "Tensor? shared=None, Tensor? steer=None, float alpha=0.0) -> ()");
  // Raon-1-mini router + top-k + tile-padded expert layout (single launch for
  // T <= 64, select + place for T > 64), optional fp16 copy `x16`; ws and
  // counts zeroed on entry and left zeroed.
  m.def(
      "raon_route_layout(Tensor(a!) src2dst, Tensor(b!) gammas, Tensor(c!) rows, "
      "Tensor(d!) tiles, Tensor(e!) row_token, Tensor(f!) weights_out, "
      "Tensor(g!) ws, Tensor(h!) counts, Tensor x, Tensor gate_weight, Tensor bias, "
      "Tensor? expert_bounds=None, Tensor? padding=None, Tensor(i!)? x16=None, "
      "Tensor(j!)? partials=None, int top_k=6, float route_scale=1.0, "
      "bool renormalize=True, int tile=64, int max_ctas=1) -> ()");
  // 1: both Raon MXFP8 expert ops above take the ktile weight layout (a 5-D
  // view, strix_vllm/raon1_moe_layout.py); the plugin repacks only then.
  m.def("raon_moe_ktile() -> int", []() -> int64_t { return 1; });
  // Raon-1-mini routed experts at decode / verify sizes (<= 64 routed slots)
  // as one persistent grid of `blocks` workgroups over the call's (expert
  // pass, row group, K chunk) units; kchunk < K / 64 sums K chunks through
  // fp32 `partials` and self-resetting `counters` (sizes from
  // raon_moe_sweep_partials, csrc/dispatch/raon_moe.cpp).
  m.def(
      "raon_moe_sweep(Tensor(a!) out, Tensor(b!) partials, Tensor(c!) counters, Tensor act, "
      "Tensor w, Tensor w_scale, Tensor ids, int a_top_k, float gate_cap, float up_cap, "
      "int tb, int blocks, int kchunk) -> ()");
  // Raon-1-mini router + top-k selection of <= 64 tokens in one launch, bit
  // for bit raon1_mini_kernels._raon_route_kernel: ids [T * top_k] int32 (-1
  // for padding tokens), weights [T * top_k] fp32; partials fp32
  // [raon_route_partials(T, H, E)] (csrc/dispatch/raon_moe.cpp), counters
  // int32 zeroed once.
  m.def(
      "raon_route_bf16(Tensor(a!) ids, Tensor(b!) weights, Tensor(c!) partials, "
      "Tensor(d!) counters, Tensor x, Tensor gate_weight, Tensor bias, Tensor? padding, "
      "int top_k, float route_scale) -> ()");
  // The Raon-1-mini combine, bit for bit raon1_mini_kernels._raon_combine_kernel:
  // out [T, H] = bf16(sum_s down[row(t, s)] * weights[t, s]) (+ shared, +
  // alpha * steer, each rounded).
  m.def(
      "raon_combine_bf16(Tensor(a!) out, Tensor down, Tensor sel, Tensor weights, "
      "Tensor? shared, Tensor? steer, int top_k, bool identity, float alpha) -> ()");
  // The Raon-1-mini RDA write gate as a value scale, bit for bit
  // raon1_mini_kernels._rda_value_scale_kernel / _rda_scale_v_kernel.
  m.def("raon_rda_value_scale(Tensor(a!) out, Tensor beta_raw, Tensor w_raw) -> ()");
  m.def("raon_rda_scale_v(Tensor(a!) out, Tensor v, Tensor scale, int head_dim) -> ()");
  m.def(
      "gdn_chunk_fwd_k128_v128_c64_bf16(Tensor(a!) o, Tensor(b!) final_state, "
      "Tensor(c!) a, Tensor(d!) p, Tensor(e!) gc, "
      "Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor initial_state, Tensor cu_seqlens, Tensor chunk_offsets, "
      "int max_chunks, float scale) -> ()");
  m.def(
      "gdn_chunk_fwd_ckpt_k128_v128_c64_bf16(Tensor(a!) o, Tensor(b!) final_state, "
      "Tensor(f!) checkpoint_state, Tensor checkpoint_offsets, "
      "Tensor(c!) a, Tensor(d!) p, Tensor(e!) gc, "
      "Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor initial_state, Tensor cu_seqlens, Tensor chunk_offsets, "
      "int max_chunks, float scale) -> ()");
  // NemoChonk-Nano Gated DeltaProduct chunk prefill: head_k 128 / head_v 64,
  // each token's U Householder updates as U flat steps (the wrapper expands
  // them), optional in-kernel fla l2 norm of q / k, fp32 or bf16 state.
  // a / p / gc are the same workspaces gdn_chunk_fwd takes.
  m.def(
      "gdn_chunk_fwd_k128_v64_c64_bf16(Tensor(a!) o, Tensor(b!) final_state, "
      "Tensor(c!) a, Tensor(d!) p, Tensor(e!) gc, "
      "Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor initial_state, Tensor cu_seqlens, Tensor chunk_offsets, "
      "int max_chunks, float scale, bool l2norm) -> ()");
  m.def(
      "gdp_chunk_fwd_u2_k128_v64_c64_bf16(Tensor(a!) o, Tensor(b!) final_state, "
      "Tensor(c!) a, Tensor(d!) p, Tensor(e!) gc, "
      "Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor initial_state, Tensor cu_seqlens, Tensor chunk_offsets, "
      "int max_chunks, float scale, bool l2norm=True) -> ()");
  m.def(
      "gdp_chunk_fwd_u3_k128_v64_c48_bf16(Tensor(a!) o, Tensor(b!) final_state, "
      "Tensor(c!) a, Tensor(d!) p, Tensor(e!) gc, "
      "Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor initial_state, Tensor cu_seqlens, Tensor chunk_offsets, "
      "int max_chunks, float scale, bool l2norm=True) -> ()");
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
  // [B, H, 64] over one paged latent KV head [blocks, block_size, 576] bf16
  // (V = its first 512) or the int8_per_token_head rows [blocks, block_size,
  // 584] int8, qlen = B / N query tokens per request, split-KV.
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
  // Mistral 5 sparse-indexer FP8 MQA logits (DeepGEMM fp8_mqa_logits contract).
  m.def(
      "fp8_mqa_logits(Tensor(a!) out, Tensor q, Tensor k, Tensor k_scale, "
      "Tensor weights, Tensor cu_seqlen_ks, Tensor cu_seqlen_ke) -> ()");
  // Mistral 5 sparse-indexer paged FP8 MQA logits for decode and MTP verify.
  m.def(
      "fp8_paged_mqa_logits(Tensor(a!) out, Tensor q, Tensor kv_cache, "
      "Tensor weights, Tensor context_lens, Tensor block_tables, "
      "int max_model_len, bool ctx_per_row) -> ()");
  // Mistral 5 sparse MQA decode over the flat fp8_ds_mla KV cache.
  m.def(
      "sparse_mqa_fp8(Tensor(a!) out, Tensor(b!) max_logits, Tensor(c!) lse, "
      "Tensor q, Tensor kv, Tensor indices, Tensor? topk_length, "
      "float sm_scale, int num_splits, Tensor(d!)? ws_o, Tensor(e!)? ws_ml) "
      "-> ()");
  m.def(
      "attn_rows_q8(Tensor(a!) out, Tensor q, Tensor key_cache, Tensor value_cache, "
      "Tensor k_scale, Tensor v_scale, Tensor cu_seqlens_q, Tensor seq_lens, "
      "Tensor block_table, float scale, int rows, int num_splits, int split_keys=0, "
      "int window_left=-1) -> ()");
  // vLLM's int8_per_token_head KV cache write, bit for bit as the fork's
  // Triton _reshape_cache_per_token_head (csrc/attn/kv_cache_write_i8.hip).
  m.def(
      "kv_cache_write_i8(Tensor key, Tensor value, Tensor(a!) key_cache, "
      "Tensor(b!) value_cache, Tensor(c!) k_scale, Tensor(d!) v_scale, "
      "Tensor slot_mapping) -> ()");
  // Asymmetric k8v4_per_token_head KV cache write: symmetric per-(token, head)
  // int8 K with fp32 k_scale + group-64 asymmetric uint4 V packed in uint8
  // [B, bs, H, D/2] with packed fp16 (scale, zero) in v_scale [B, bs, H, D/64, 2].
  m.def(
      "kv_cache_write_k8v4(Tensor key, Tensor value, Tensor(a!) key_cache, "
      "Tensor(b!) value_cache, Tensor(c!) k_scale, Tensor(d!) v_scale, "
      "Tensor slot_mapping) -> ()");
  m.def(
      "attn_decode_bf16(Tensor(a!) out, Tensor q, Tensor key_cache, "
      "Tensor value_cache, Tensor seq_lens, Tensor block_table, float scale, "
      "int num_splits, int window_left=-1, Tensor? k_scale=None, "
      "Tensor? v_scale=None, Tensor? sinks=None) -> ()");
  m.def(
      "w4a16_wmma_gemm(Tensor x, Tensor w, Tensor scales, Tensor? bias, "
      "int group_size) -> Tensor");
  m.def(
      "gdn_decode_bf16("
      "Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
      "Tensor! state, Tensor! out, Tensor state_indices, "
      "float scale, bool use_qk_l2norm=False) -> ()");
  // Same schema as vLLM's _C::fused_gdn_decode_post_conv_mtp.
  m.def(
      "gdn_decode_mtp_bf16("
      "Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
      "Tensor state_indices, Tensor cu_seqlens, Tensor num_accepted_tokens, "
      "Tensor! state, Tensor output_gate, Tensor norm_weight, Tensor! out, "
      "float scale, float norm_eps=1e-5, "
      "str output_gate_activation='silu') -> ()");
  // Mistral 5 Gated DeltaProduct decode (MistralGDPAttention, NemoChonk-Nano):
  // the U Householder updates of every token in a ragged window in one pass,
  // replacing the U repeated fused_recurrent_gated_delta_rule calls.
  m.def(
      "gdp_decode_bf16(Tensor(a!) out, Tensor q, Tensor k, Tensor v, "
      "Tensor g, Tensor beta, Tensor(b!) ssm_state, Tensor state_indices, "
      "Tensor query_start_loc, Tensor? num_accepted_tokens=None) -> ()");
  m.def(
      "gdp_decode_fused_gates_bf16(Tensor(a!) out, Tensor q, Tensor k, Tensor v, "
      "Tensor gate_logits, Tensor a_log, Tensor dt_bias, "
      "float? decay_lower_bound, Tensor(b!) ssm_state, Tensor state_indices, "
      "Tensor query_start_loc, Tensor? num_accepted_tokens=None) -> ()");
  m.def(
      "wide_residual_read_norm_bf16(Tensor streams, Tensor read_logit, "
      "Tensor norm_w, float eps) -> Tensor");
  m.def(
      "wide_residual_write_bf16(Tensor streams, Tensor update, "
      "Tensor write_logit, Tensor retention_logit, float max_forget) -> Tensor");
  m.def(
      "wide_residual_write_read_norm_bf16(Tensor streams, Tensor update, "
      "Tensor write_logit, Tensor retention_logit, float max_forget, "
      "Tensor read_logit, Tensor norm_w, float eps, "
      "Tensor? update2=None) -> (Tensor, Tensor)");
  m.def(
      "wide_residual_write_read2_norm_bf16(Tensor streams, Tensor update, "
      "Tensor? update2, Tensor write_logit, Tensor retention_logit, "
      "float max_forget, Tensor read_logit1, Tensor norm_w1, float eps1, "
      "Tensor read_logit2, Tensor norm_w2, float eps2) -> (Tensor, Tensor, Tensor)");
  m.def(
      "clamped_relu2_bf16(Tensor x, float clamp_scale, "
      "bool round_clamp=False) -> Tensor");
  // The GDP gates of the same layers (`MistralGDPAttention._gates`): the log
  // decay from the first HV columns of the packed gate logits and the
  // Householder sigmoid strengths from the rest, in one launch.
  m.def(
      "gdp_gates(Tensor gate_logits, Tensor a_log, Tensor dt_bias, "
      "int num_v_heads, int num_householder, "
      "float? decay_lower_bound=None) -> (Tensor, Tensor)");
  // vLLM's gdn_recoverssm_verify (ReplaySSM speculation): records the window in
  // correction / keys / decays, the checkpoint state is read only.
  m.def(
      "gdn_recoverssm_verify_bf16("
      "Tensor q, Tensor k, Tensor v, Tensor a, Tensor b, Tensor A_log, "
      "Tensor dt_bias, Tensor state, Tensor! correction, Tensor! keys, "
      "Tensor! decays, Tensor cu_seqlens, Tensor state_indices, Tensor! out, "
      "float scale, int null_block) -> ()");
  // ReplaySSM commit of one KV cache group (strix_vllm.gdn_recoverssm_hip):
  // the plan, the conv history and the recorded window replayed onto every
  // layer's state, the layers given by their base addresses and block strides
  // (state / correction / keys / decays / conv are layer 0's, for the shared
  // strides). Writes the plan buffers and the states and conv states.
  m.def(
      "gdn_recoverssm_commit(Tensor num_accepted, Tensor? request_indices, "
      "Tensor state_indices, Tensor query_start_loc, Tensor? block_table, "
      "Tensor? num_computed, Tensor(a!) commit_lens, Tensor(b!) final_indices, "
      "Tensor(c!) boundary_indices, Tensor(d!) boundary_lens, Tensor(e!) state, "
      "Tensor state_addrs, Tensor state_block_strides, Tensor correction, "
      "Tensor correction_addrs, Tensor correction_block_strides, Tensor keys, "
      "Tensor key_addrs, Tensor key_block_strides, Tensor decays, Tensor decay_addrs, "
      "Tensor decay_block_strides, Tensor(f!) conv, Tensor conv_addrs, "
      "Tensor conv_block_strides, Tensor conv_dim_strides, Tensor conv_token_strides, "
      "int conv_history, int spec_query_len, int mamba_block_size, int null_block, "
      "int rows=32) -> ()");
  // Gemma RMSNorm (x * rstd * (1 + w)) of bf16 rows, with the residual added
  // first when given (residual_out = x + residual): the fork's Triton
  // gemma_rmsnorm / gemma_fused_add_rmsnorm bit for bit, n in 1032..8192.
  m.def(
      "gemma_rmsnorm_bf16(Tensor(a!) out, Tensor x, Tensor weight, float eps, "
      "Tensor? residual=None, Tensor(b!)? residual_out=None, bool hadamard128=False) -> ()");
  // Qwen3.5 / 3.6 / 3.8 fused QK-RMSNorm + partial NeoX RoPE (1D or 2D mRoPE)
  // + verbatim gate copy, and post-attention sigmoid-gate multiply.
  m.def(
      "fused_qk_rmsnorm_rope_gate_bf16(Tensor(a!) q_out, Tensor(b!) k_out, "
      "Tensor(c!) gate_out, Tensor q_gate, Tensor k, Tensor q_weight, "
      "Tensor k_weight, Tensor cos_sin_cache, Tensor positions, float eps, "
      "int num_q_heads, int num_kv_heads, int head_dim, int rotary_dim, "
      "int mrope_sec_t, int mrope_sec_h, int mrope_sec_w, "
      "float norm_beta) -> ()");
  m.def(
      "fused_sigmoid_gate_mul_bf16(Tensor(a!) out, Tensor x, "
      "Tensor gate, bool hadamard128=False) -> ()");
  // Flint RMSNorm / fused add+RMSNorm, SiLU-and-mul, GeLU-tanh-and-mul, and ROCm QK-norm + NeoX RoPE.
  m.def(
      "flint_rms_norm_bf16(Tensor(a!) out, Tensor(a) x, Tensor weight, "
      "Tensor(b!)? residual=None, float eps=1e-6, bool hadamard128=False) -> ()");
  m.def("flint_silu_and_mul_bf16(Tensor(a!) out, Tensor x, bool hadamard128=False) -> ()");
  m.def("gelu_tanh_and_mul_bf16(Tensor(a!) out, Tensor x, bool hadamard128=False) -> ()");
  m.def(
      "flint_qk_norm_rope_bf16(Tensor(a!) q_out, Tensor(b!) qkv, "
      "Tensor positions, Tensor q_weight, Tensor k_weight, "
      "Tensor? cos_sin_cache, float eps, int num_q_heads, int num_kv_heads, "
      "int head_dim) -> ()");
  // Inkling 2 block attention residual (AttnRes) over up to 32 stack entries
  // and 1..4 simultaneous queries.
  m.def(
      "inkling2_attn_res_bf16(Tensor(a!) out, Tensor stack, Tensor last, "
      "Tensor? addend, Tensor queries, Tensor? norm_weight, float norm_eps, "
      "bool normalize_values, float eps=1e-6) -> ()");
  // Raon-1-mini RDA recurrence (per-key-channel decay, v scale folded in) at
  // decode (state_indices [T]) and verify (cu_seqlens / num_accepted).
  m.def(
      "kda_decode_bf16(Tensor(a!) out, Tensor qkv, Tensor raw_g, Tensor raw_beta, "
      "Tensor? v_scale, Tensor A_log, Tensor dt_bias, Tensor(b!) state, "
      "Tensor state_indices, Tensor? cu_seqlens, Tensor? num_accepted, "
      "float scale, float lower_bound, Tensor? w_raw=None) -> ()");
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
  // W2A16 asymmetric int2 skinny GEMM for 1-16 activation rows (packed uint8
  // [N, K/4], int32 [N, K/group] packed (scale, min_val) in x dtype).
  m.def(
      "w2a16_skinny_gemm(Tensor x, Tensor w, Tensor scales_mins, Tensor? bias, "
      "int group_size=64) -> Tensor");
  // W4A16 for 1-64 rows (served for 15-64, speculative verify with several
  // requests) on the same layout: bf16 WMMA, weights streamed into registers.
  // cfg -1 default, bit 0 = no K stagger between workgroups (bench sweeps).
  m.def(
      "w4a16_stream_gemm(Tensor x, Tensor w, Tensor scales, Tensor? bias, "
      "int group_size, int cfg=-1) -> Tensor");
  // Meta Muse-Glimmer-1.5 fractional_q4 (group_size=256, packed fp16
  // scale/offset int32): skinny (M=1..16), WMMA stream (M=1..64), and native
  // iu8 WMMA W4A8 (prefill).
  m.def(
      "fq4_w4a16_skinny_gemm(Tensor x, Tensor w_packed, Tensor so_row, "
      "Tensor? bias, int cfg=-1) -> Tensor");
  m.def(
      "fq4_w4a16_stream_gemm(Tensor x, Tensor w_packed, Tensor so_row, "
      "Tensor? bias, int cfg=-1) -> Tensor");
  m.def(
      "fq4_w4a8_wmma_gemm(Tensor x, Tensor w_packed, Tensor so_col, "
      "Tensor? bias) -> Tensor");
  m.def("fq4_dequant(Tensor w_packed, Tensor so_row) -> Tensor");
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
  m.def("lm_head_rescore_select_hip(Tensor logits, int k) -> Tensor");
  m.def("bf16_gemv_f32(Tensor x, Tensor w) -> Tensor");
  m.def(
      "mistral5_sigmoid_routing(Tensor(a!) topk_weights, Tensor(b!) topk_ids, "
      "Tensor gating_output, Tensor? router_biases, Tensor? is_padding, "
      "float routed_scale, int bias_space) -> ()");
  m.def("mxfp4_gemv(Tensor x, Tensor w, Tensor scales) -> Tensor");
  m.def("mxfp4_dequant(Tensor w, Tensor scales) -> Tensor");
  // LUT16-G32 W4A16: sign-magnitude Lloyd-Max Gaussian nibbles + bf16 group-32 scales.
  m.def(
      "lut16_wmma_gemm(Tensor w, Tensor x, Tensor scales, Tensor? bias) "
      "-> Tensor");
  m.def(
      "lut16_stream_gemm(Tensor x, Tensor w, Tensor scales, Tensor? bias, "
      "int cfg=-1) -> Tensor");
  m.def("lut16_gemv(Tensor x, Tensor w, Tensor scales) -> Tensor");
  m.def("lut16_dequant(Tensor w, Tensor scales) -> Tensor");
  // W5A16-G32: packed 5-bit split 4+1 signed integers (u - 16) + bf16 group-32 scales.
  m.def(
      "w5_wmma_gemm(Tensor w, Tensor x, Tensor scales, Tensor? bias) "
      "-> Tensor");
  m.def(
      "w5_stream_gemm(Tensor x, Tensor w, Tensor scales, Tensor? bias, "
      "int cfg=-1) -> Tensor");
  m.def("w5_gemv(Tensor x, Tensor w, Tensor scales) -> Tensor");
  m.def("w5_dequant(Tensor w, Tensor scales) -> Tensor");
  // MXFP4 routed experts (NemoChonk-Nano-95B-A7B): vLLM's moe_align_block_size
  // layout, the non-gated w1 GEMM with fused clamped_relu2 (act_type 1, PR
  // #75400) or the w2 GEMM with the routing weights (mul_routed_weight).
  m.def(
      "mxfp4_moe_gemm(Tensor a, Tensor w, Tensor w_scale, Tensor? topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, Tensor num_tokens_post_padded, "
      "int N, int K, int top_k, bool mul_routed_weight, int block_size_m, "
      "int act_type=0, float clamp_scale=0.0, bool round_clamp=False, "
      "bool sorted_io=False) -> Tensor");
  // The same GEMMs routed straight from topk_ids at decode sizes (<= 8
  // tokens), without moe_align_block_size's padding.
  m.def(
      "mxfp4_moe_gemv(Tensor a, Tensor w, Tensor w_scale, Tensor? topk_weights, "
      "Tensor topk_ids, int N, int K, bool mul_routed_weight, "
      "int act_type=0, float clamp_scale=0.0, bool round_clamp=False) -> Tensor");
  // Native MXFP8 W8A16: e4m3 weights with e8m0 block-32 scales read in
  // place, bf16 activations (NemoChonk-Nano dense linears).
  m.def(
      "mxfp8_wmma_gemm(Tensor x, Tensor w, Tensor scales, Tensor? bias) "
      "-> Tensor");
  // Bench-only: the same GEMM on one fixed tile config, for
  // bench/kernels/mxfp8_gemm.py.
  m.def(
      "mxfp8_wmma_gemm_cfg(Tensor x, Tensor w, Tensor scales, Tensor? bias, "
      "int cfg) -> Tensor");
  m.def("mxfp8_gemv(Tensor x, Tensor w, Tensor scales) -> Tensor");
  m.def("mxfp8_dequant(Tensor w, Tensor scales) -> Tensor");
  m.def("w4a16_dequant(Tensor w, Tensor scales, int group_size) -> Tensor");
  m.def("w8a16_dequant(Tensor w, Tensor scales, int group_size) -> Tensor");
  m.def(
      "gdn_causal_conv1d_w4_bf16(Tensor(a!) out, Tensor x, Tensor weight, "
      "Tensor? bias, Tensor(b!) conv_states, Tensor cu_seqlens, "
      "Tensor cache_indices, Tensor? has_initial_state, bool silu) -> ()");
  m.def(
      "mamba_chunk_cumsum(Tensor dt, Tensor A, Tensor? dt_bias, "
      "Tensor cu_chunk_seqlens, int chunk_size, bool dt_softplus, "
      "float dt_min, float dt_max) -> (Tensor, Tensor)");
  m.def(
      "mamba_state_passing(Tensor states, Tensor dA_cumsum, "
      "Tensor last_chunk_indices, Tensor? initial_states, "
      "Tensor? final_states, Tensor? final_state_indices) -> Tensor");
  m.def(
      "mamba_bmm(Tensor c_input, Tensor b_input, Tensor cu_chunk_seqlens, "
      "int chunk_size) -> Tensor");
  m.def(
      "mamba_chunk_state(Tensor x, Tensor b, Tensor dt, Tensor dA_cumsum, "
      "Tensor cu_chunk_seqlens, Tensor(a!) states) -> ()");
  m.def(
      "mamba_chunk_scan(Tensor cb, Tensor x, Tensor dt, Tensor dA_cumsum, "
      "Tensor C, Tensor states, Tensor seq_idx, Tensor cu_chunk_seqlens, "
      "Tensor(a!) out, Tensor? D, Tensor? initial_states) -> ()");
  m.def(
      "mamba_selective_scan_update(Tensor(a!) out, Tensor(b!) state, Tensor x, "
      "Tensor dt, Tensor A, Tensor B, Tensor C, Tensor D, Tensor? dt_bias, "
      "Tensor state_batch_indices, Tensor dst_state_batch_indices, "
      "int null_block_id, bool dt_softplus) -> ()");
  m.def(
      "causal_conv1d_update_bf16(Tensor(a!) out, Tensor(a) x, Tensor weight, "
      "Tensor? bias, Tensor(b!) conv_states, Tensor? conv_state_indices, "
      "Tensor? num_accepted_tokens, Tensor? query_start_loc, "
      "int null_block_id=0, bool has_null_block=True, bool silu=True) -> ()");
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
  m.def(
      "gdn_conv_post_fused_bf16(Tensor(a!) q, Tensor(b!) k, Tensor(c!) v, "
      "Tensor(d!) g, Tensor(e!) beta, Tensor x, Tensor weight, Tensor? bias, "
      "Tensor(f!) conv_states, Tensor cu_seqlens, Tensor cache_indices, "
      "Tensor? has_initial_state, Tensor a, Tensor b, Tensor a_log, "
      "Tensor dt_bias, float eps=1e-6, bool silu=True) -> ()");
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
  // Grouped-MoE XDNA2 NPU helpers (csrc/npu_gpu/npu_moe_ops.hip): pure-GPU
  // expert bucketing, gathered A packing into the NPU arena, and fused
  // dequant + gated activation scatter into cache2.
  m.def("npu_moe_bucket(Tensor topk_ids, int e_npu) -> (Tensor, Tensor, Tensor)");
  m.def(
      "npu_moe_pack_a_ptr(Tensor x, Tensor slot_ids, int top_k, Tensor expert_meta, "
      "Tensor group_map, int arena_ptr, int arena_len, Tensor(a!) a_scales) -> Tensor(a!)");
  m.def(
      "npu_moe_epilogue_act_ptr(int c_ptr, int c_len, int pitch, int shift, "
      "Tensor a_scales, Tensor b_scales, Tensor slot_ids, Tensor expert_meta, "
      "int total_rows, Tensor(a!) cache2, int act_kind) -> Tensor(a!)");
  // Zero-host-sync GPU suffix -> neural draft cascade (csrc/spec/suffix_cascade.hip).
  m.def(
      "suffix_cascade_propose(Tensor token_ids, Tensor idx_mapping, "
      "Tensor total_len, Tensor num_sampled, Tensor last_sampled, "
      "Tensor neural_drafts, Tensor(a!) scratch, Tensor corpus, Tensor table, "
      "Tensor(b!) out_drafts, Tensor(c!) used_suffix, Tensor(d!) match_len_out, "
      "Tensor(e!) num_valid_out, Tensor? accept_stats, Tensor(f!)? last_bucket, "
      "Tensor(g!)? last_valid, Tensor? neural_conf, Tensor(h!)? out_conf, "
      "Tensor(i!)? neural_valid, int eff_k_neural, int max_depth, "
      "int min_match, int min_valid, int max_model_len, bool has_corpus, "
      "bool adaptive, bool extend=False) -> ()");
  m.def(
      "suffix_corpus_ingest(Tensor token_ids, Tensor docs, Tensor total_len, "
      "Tensor(a!) corpus, Tensor(b!) corpus_head, Tensor(c!) doc_seq, "
      "Tensor(d!) ingest_out, Tensor(e!) table, int max_model_len) -> ()");
  m.def(
      "suffix_observe(Tensor idx_mapping, Tensor num_sampled, "
      "Tensor num_rejected, Tensor(a!) accept_stats, Tensor(b!) last_bucket, "
      "Tensor last_valid) -> ()");
  m.def(
      "suffix_cascade_sync_logits(Tensor(a!) draft_logits, Tensor? row_mapping, "
      "Tensor idx_mapping, Tensor used_suffix, Tensor out_drafts, "
      "Tensor(b!) prev_suffix_tok, Tensor? cached_cand, int eff_k_neural, "
      "int k_neural) -> ()");
}

TORCH_LIBRARY_IMPL(strix, CUDA, m) {
  m.impl("gdn_gated_rmsnorm_h128_bf16", &strix::gdn_gated_rmsnorm_h128_bf16);
  m.impl("gdn_gated_rmsnorm_g64_bf16", &strix::gdn_gated_rmsnorm_g64_bf16);
  m.impl("mamba_gated_rmsnorm_bf16", &strix::mamba_gated_rmsnorm_bf16);
  m.impl("rht2_bf16", &strix::rht2_bf16);
  m.impl("moe_topk_sum_bf16", &strix::moe_topk_sum_bf16);
  m.impl("moe_topk_sum_rmsnorm_bf16", &strix::moe_topk_sum_rmsnorm_bf16);
  m.impl("_wmma_bf16_tile", &strix::_wmma_bf16_tile);
  m.impl("moe_gemm_bf16", &strix::moe_gemm_bf16);
  m.impl("moe_gemm_w4a16", &strix::moe_gemm_w4a16);
  m.impl("moe_gemm_w4a16_lut16", &strix::moe_gemm_w4a16_lut16);
  m.impl("hadamard128", &strix::hadamard128);
  m.impl("proj_ablate_bf16", &strix::proj_ablate_bf16);
  m.impl("proj_ablate_multi_bf16", &strix::proj_ablate_multi_bf16);
  m.impl("nvfp4_moe_wmma", &strix::nvfp4_moe_wmma);
  m.impl("mxfp8_moe_wmma", &strix::mxfp8_moe_wmma);
  m.impl("nvfp4_moe_gemv", &strix::nvfp4_moe_gemv);
  m.impl("inkling_moe_route", &strix::inkling_moe_route);
  m.impl("inkling_moe_combine", &strix::inkling_moe_combine);
  m.impl("inkling_moe_gemv", &strix::inkling_moe_gemv);
  m.impl("inkling_moe_gemm", &strix::inkling_moe_gemm);
  m.impl("inkling_moe_decode", &strix::inkling_moe_decode);
  m.impl("inkling_loop_blend", &strix::inkling_loop_blend);
  m.impl("inkling_loop_big", &strix::inkling_loop_big);
  m.impl("inkling_loop_split", &strix::inkling_loop_split);
  m.impl("inkling_pair_rms_norm", &strix::inkling_pair_rms_norm);
  m.impl("inkling_blend_rms_norm", &strix::inkling_blend_rms_norm);
  m.impl("moe_act_quant_i8", &strix::moe_act_quant_i8);
  m.impl("qsa_union_attn_bf16", &strix::qsa_union_attn_bf16);
  m.impl("qsa_rows_attn_bf16", &strix::qsa_rows_attn_bf16);
  m.impl("qsa_decode_fp8", &strix::qsa_decode_fp8);
  m.impl("qsa_decode_i8", &strix::qsa_decode_i8);
  m.impl("qsa_decode_k8v4", &strix::qsa_decode_k8v4);
  m.impl("qsa_kv_to_f16", &strix::qsa_kv_to_f16);
  m.impl("qsa_indexer_bf16", &strix::qsa_indexer_bf16);
  m.impl("qsa_expand_indices", &strix::qsa_expand_indices);
  m.impl("qsa_prepare_bf16", &strix::qsa_prepare_bf16);
  m.impl("hc_combine_norm_bf16", &strix::hc_combine_norm_bf16);
  m.impl("hc_combine_norm_inj_bf16", &strix::hc_combine_norm_inj_bf16);
  m.impl("hc_silu_bf16", &strix::hc_silu_bf16);
  m.impl("hc_gate_mix_bf16", &strix::hc_gate_mix_bf16);
  m.impl("hc_combine_bf16", &strix::hc_combine_bf16);
  m.impl("grouped_gemma_rmsnorm_bf16", &strix::grouped_gemma_rmsnorm_bf16);
  m.impl("gemma4_routing_bf16", &strix::gemma4_routing_bf16);
  m.impl("inkling2_sconv_bf16", &strix::inkling2_sconv_bf16);
  m.impl("inkling2_qr_rel_bf16", &strix::inkling2_qr_rel_bf16);
  m.impl("hc_up_gate_mix_bf16", &strix::hc_up_gate_mix_bf16);
  m.impl("hc_prefill_mix_bf16", &strix::hc_prefill_mix_bf16);
  m.impl("hc_dec_mix", &strix::hc_dec_mix);
  m.impl("mhc_pre_bf16", &strix::mhc_pre_bf16);
  m.impl("mhc_post_pre_bf16", &strix::mhc_post_pre_bf16);
  m.impl("mhc_post_bf16", &strix::mhc_post_bf16);
  m.impl("moe_gemm_w4a8", &strix::moe_gemm_w4a8);
  m.impl("moe_w4a8_pair", &strix::moe_w4a8_pair);
  m.impl("moe_gemm_fp8", &strix::moe_gemm_fp8);
  m.impl("moe_gemm_fp8_raw", &strix::moe_gemm_fp8_raw);
  m.impl("moe_gemm_i8_w8a16", &strix::moe_gemm_i8_w8a16);
  m.impl("moe_gemm_u8_w8a16", &strix::moe_gemm_u8_w8a16);
  m.impl("moe_act_quant_tok_i8", &strix::moe_act_quant_tok_i8);
  m.impl("moe_gemm_w8a8", &strix::moe_gemm_w8a8);
  m.impl("moe_w8a8_pair", &strix::moe_w8a8_pair);
  m.impl("moe_w8a8_decode", &strix::moe_w8a8_decode);
  m.impl("moe_decode", &strix::moe_decode);
  m.impl("moe_gated_add_bf16", &strix::moe_gated_add_bf16);
  m.impl("raon_moe_mxfp8_decode", &strix::raon_moe_mxfp8_decode);
  m.impl("raon_moe_w4_decode", &strix::raon_moe_w4_decode);
  m.impl("raon_moe_w8_decode", &strix::raon_moe_w8_decode);
  m.impl("raon_situ_glu_interleaved", &strix::raon_situ_glu_interleaved);
  m.impl("raon_moe_mxfp8_wmma", &strix::raon_moe_mxfp8_wmma);
  m.impl("raon_route_layout", &strix::raon_route_layout);
  m.impl("raon_moe_sweep", &strix::raon_moe_sweep);
  m.impl("raon_route_bf16", &strix::raon_route_bf16);
  m.impl("raon_combine_bf16", &strix::raon_combine_bf16);
  m.impl("raon_rda_value_scale", &strix::raon_rda_value_scale);
  m.impl("raon_rda_scale_v", &strix::raon_rda_scale_v);
  m.impl("gdn_chunk_fwd_k128_v128_c64_bf16",
         &strix::gdn_chunk_fwd_k128_v128_c64_bf16);
  m.impl("gdn_chunk_fwd_ckpt_k128_v128_c64_bf16",
         &strix::gdn_chunk_fwd_ckpt_k128_v128_c64_bf16);
  m.impl("gdn_chunk_fwd_k128_v64_c64_bf16",
         &strix::gdn_chunk_fwd_k128_v64_c64_bf16);
  m.impl("gdp_chunk_fwd_u2_k128_v64_c64_bf16",
         &strix::gdp_chunk_fwd_u2_k128_v64_c64_bf16);
  m.impl("gdp_chunk_fwd_u3_k128_v64_c48_bf16",
         &strix::gdp_chunk_fwd_u3_k128_v64_c48_bf16);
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
  m.impl("fp8_mqa_logits", &strix::fp8_mqa_logits);
  m.impl("fp8_paged_mqa_logits", &strix::fp8_paged_mqa_logits);
  m.impl("sparse_mqa_fp8", &strix::sparse_mqa_fp8);
  m.impl("w8a8_wmma_gemm", &strix::w8a8_wmma_gemm);
  m.impl("w8a8_wmma_gemm_cfg", &strix::w8a8_wmma_gemm_cfg);
  m.impl("gdn_decode_bf16", &strix::gdn_decode_bf16);
  m.impl("gdn_decode_mtp_bf16", &strix::gdn_decode_mtp_bf16);
  m.impl("gdp_decode_bf16", &strix::gdp_decode_bf16);
  m.impl("gdp_decode_fused_gates_bf16", &strix::gdp_decode_fused_gates_bf16);
  m.impl("wide_residual_read_norm_bf16", &strix::wide_residual_read_norm_bf16);
  m.impl("wide_residual_write_bf16", &strix::wide_residual_write_bf16);
  m.impl("wide_residual_write_read_norm_bf16",
         &strix::wide_residual_write_read_norm_bf16);
  m.impl("wide_residual_write_read2_norm_bf16",
         &strix::wide_residual_write_read2_norm_bf16);
  m.impl("clamped_relu2_bf16", &strix::clamped_relu2_bf16);
  m.impl("gdp_gates", &strix::gdp_gates);
  m.impl("gdn_recoverssm_verify_bf16", &strix::gdn_recoverssm_verify_bf16);
  m.impl("gdn_recoverssm_commit", &strix::gdn_recoverssm_commit);
  m.impl("gemma_rmsnorm_bf16", &strix::gemma_rmsnorm_bf16);
  m.impl("fused_qk_rmsnorm_rope_gate_bf16", &strix::fused_qk_rmsnorm_rope_gate_bf16);
  m.impl("fused_sigmoid_gate_mul_bf16", &strix::fused_sigmoid_gate_mul_bf16);
  m.impl("flint_rms_norm_bf16", &strix::flint_rms_norm_bf16);
  m.impl("flint_silu_and_mul_bf16", &strix::flint_silu_and_mul_bf16);
  m.impl("gelu_tanh_and_mul_bf16", &strix::gelu_tanh_and_mul_bf16);
  m.impl("flint_qk_norm_rope_bf16", &strix::flint_qk_norm_rope_bf16);
  m.impl("inkling2_attn_res_bf16", &strix::inkling2_attn_res_bf16);
  m.impl("kda_decode_bf16", &strix::kda_decode_bf16);
  m.impl("w4a16_wmma_gemm", &strix::w4a16_wmma_gemm);
  m.impl("attn_decode_bf16", &strix::attn_decode_bf16);
  m.impl("attn_rows_q8", &strix::attn_rows_q8);
  m.impl("kv_cache_write_i8", &strix::kv_cache_write_i8);
  m.impl("kv_cache_write_k8v4", &strix::kv_cache_write_k8v4);
  m.impl("w4a8_wmma_gemm", &strix::w4a8_wmma_gemm);
  m.impl("w4a16_skinny_gemm", &strix::w4a16_skinny_gemm);
  m.impl("w2a16_skinny_gemm", &strix::w2a16_skinny_gemm);
  m.impl("w4a16_stream_gemm", &strix::w4a16_stream_gemm);
  m.impl("fq4_w4a16_skinny_gemm", &strix::fq4_w4a16_skinny_gemm);
  m.impl("fq4_w4a16_stream_gemm", &strix::fq4_w4a16_stream_gemm);
  m.impl("fq4_w4a8_wmma_gemm", &strix::fq4_w4a8_wmma_gemm);
  m.impl("fq4_dequant", &strix::fq4_dequant);
  m.impl("w8a16_stream_gemm", &strix::w8a16_stream_gemm);
  m.impl("mxfp4_wmma_gemm", &strix::mxfp4_wmma_gemm);
  m.impl("mxfp4_wmma_gemm_cfg", &strix::mxfp4_wmma_gemm_cfg);
  m.impl("lm_head_rescore_select_hip", &strix::lm_head_rescore_select_hip);
  m.impl("bf16_gemv_f32", &strix::bf16_gemv_f32);
  m.impl("mistral5_sigmoid_routing", &strix::mistral5_sigmoid_routing);
  m.impl("mxfp4_gemv", &strix::mxfp4_gemv);
  m.impl("mxfp4_dequant", &strix::mxfp4_dequant);
  m.impl("lut16_wmma_gemm", &strix::lut16_wmma_gemm);
  m.impl("lut16_stream_gemm", &strix::lut16_stream_gemm);
  m.impl("lut16_gemv", &strix::lut16_gemv);
  m.impl("lut16_dequant", &strix::lut16_dequant);
  m.impl("w5_wmma_gemm", &strix::w5_wmma_gemm);
  m.impl("w5_stream_gemm", &strix::w5_stream_gemm);
  m.impl("w5_gemv", &strix::w5_gemv);
  m.impl("w5_dequant", &strix::w5_dequant);
  m.impl("mxfp4_moe_gemm", &strix::mxfp4_moe_gemm);
  m.impl("mxfp4_moe_gemv", &strix::mxfp4_moe_gemv);
  m.impl("mxfp8_wmma_gemm", &strix::mxfp8_wmma_gemm);
  m.impl("mxfp8_wmma_gemm_cfg", &strix::mxfp8_wmma_gemm_cfg);
  m.impl("mxfp8_gemv", &strix::mxfp8_gemv);
  m.impl("mxfp8_dequant", &strix::mxfp8_dequant);
  m.impl("w4a16_dequant", &strix::w4a16_dequant);
  m.impl("w8a16_dequant", &strix::w8a16_dequant);
  m.impl("gdn_causal_conv1d_w4_bf16", &strix::gdn_causal_conv1d_w4_bf16);
  m.impl("mamba_chunk_cumsum", &strix::mamba_chunk_cumsum);
  m.impl("mamba_state_passing", &strix::mamba_state_passing);
  m.impl("mamba_bmm", &strix::mamba_bmm);
  m.impl("mamba_chunk_state", &strix::mamba_chunk_state);
  m.impl("mamba_chunk_scan", &strix::mamba_chunk_scan);
  m.impl("mamba_selective_scan_update", &strix::mamba_selective_scan_update);
  m.impl("causal_conv1d_update_bf16", &strix::causal_conv1d_update_bf16);
  m.impl("gdn_post_conv_bf16", &strix::gdn_post_conv_bf16);
  m.impl("gdn_conv_post_fused_bf16", &strix::gdn_conv_post_fused_bf16);
  m.impl("short_conv_bf16", &strix::short_conv_bf16);
  m.impl("npu_chain_pack_a", &strix::npu_chain_pack_a);
  m.impl("npu_chain_pack_a_ptr", &strix::npu_chain_pack_a_ptr);
  m.impl("npu_chain_epilogue", &strix::npu_chain_epilogue);
  m.impl("npu_chain_epilogue_ptr", &strix::npu_chain_epilogue_ptr);
  m.impl("npu_moe_bucket", &strix::npu_moe_bucket);
  m.impl("npu_moe_pack_a_ptr", &strix::npu_moe_pack_a_ptr);
  m.impl("npu_moe_epilogue_act_ptr", &strix::npu_moe_epilogue_act_ptr);
  m.impl("suffix_cascade_propose", &strix::suffix_cascade_propose);
  m.impl("suffix_corpus_ingest", &strix::suffix_corpus_ingest);
  m.impl("suffix_observe", &strix::suffix_observe);
  m.impl("suffix_cascade_sync_logits", &strix::suffix_cascade_sync_logits);
}
