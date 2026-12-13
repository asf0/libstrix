# Kernels and the vLLM plugin

## Turning kernels on and off

Installing the package registers the `vllm.general_plugins` entry point `strix`
(active only on ROCm `gfx1151`). `STRIX_DISABLE=all` or a comma-separated list
of names keeps vLLM's own kernels for A/B runs; `STRIX_ENABLE` turns on opt-in
kernels (`STRIX_DISABLE` wins). Three exceptions always register because a model
cannot load or run without them: `dgpp_mixed` (Flint FP8 config), GDN
RecoverSSM (`python/strix_vllm/gdn_recoverssm.py` via `register_gdn_recoverssm`),
and Inkling 2 Mini's `inkling2_moe` (whose NVFP4 experts have no fallback;
turning off individual sub-ops under it keeps the reference).

Architecture-gated switches turn on automatically only for measured
architectures (`ARCH_GATED` in [\_\_init\_\_.py](../python/strix_vllm/__init__.py);
`STRIX_ENABLE=<name>` opts into other models):

- `dense_w8`: Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.6-35B-A3B (`Qwen3_5Moe`), MiniCPM-V-4.7, LFM2.5, Flint, Inkling 2 Mini, Raon-1-mini (`STRIX_DENSE_W8_MAX_GB`, default 12).
- `dense_w8_verify`: Raon-1-mini, Qwen4-35B-A3B, Inkling 2 Mini, Qwen3.6-35B-A3B (`Qwen3_5Moe`), MiniCPM-V-4.7, LFM2.5, Flint.
- `w8a8_decode`, `moe_w4a8`: Qwen3.8-Flash-Next, Qwen4-35B-A3B; `moe_w4a16_decode`: Qwen3.8-Flash-Next, Qwen4-35B-A3B, Gemma-4 (`Gemma4ForConditionalGeneration`).

| switch (`STRIX_DISABLE`) | kernel(s) | replaces / role | constraints & env vars |
| --- | --- | --- | --- |
| `rms_norm_gated` | `gdn_gated_rmsnorm_h128_bf16` | `RMSNormGated`, `_rms_norm_gated_cuda`, `_fused_gdn_gated_rms_norm` | bf16, 128 ch, norm before gate, no bias; `STRIX_GATED_NORM_TWO_ROWS_FROM` |
| `gdn_zero_copy_norm` | `gdn_gated_rmsnorm_h128_bf16` | Zero-copy strided-`z` gated RMSNorm for non-interleaved Qwen GDN (Qwen4Exp) | bf16, 128 ch, 16B aligned |
| `gemma_rmsnorm` | `gemma_rmsnorm_bf16` | Qwen3.5/3.6/3.8 `gemma_rmsnorm` / `gemma_fused_add_rmsnorm` | bf16, H in 1032..8192 (`% 8 == 0`), 16B aligned |
| `qwen3_5_qk_norm` | `fused_qk_rmsnorm_rope_gate_bf16` | Qwen3.5/3.6/3.8 & MiniCPM-V-4.7 full-attn QK-norm + partial NeoX/mRoPE + Q-gate copy | `head_dim` in `{64,128,256}`, even `rotary_dim`, bf16 |
| `qwen3_5_gate_mul` | `fused_sigmoid_gate_mul_bf16` | Qwen3.5/3.6/3.8 & MiniCPM-V-4.7 post-attn sigmoid-gate multiply | contiguous 2D bf16, `scale=None` |
| `flint_norm` | `flint_rms_norm_bf16` | Flint RMSNorm / `fused_add_rms_norm` | bf16, H in 8..8192 (`% 8 == 0`), 16B aligned |
| `flint_silu_mul` | `flint_silu_and_mul_bf16` | Flint `silu_and_mul` | bf16 `[M, 2D]`, `D % 8 == 0`, 16B aligned |
| `flint_qk_norm_rope` | `flint_qk_norm_rope_bf16` | Flint `qk_norm_rope_cache` (Q/K norm + NeoX RoPE) | `k_cache=v_cache=None`, `head_dim` in `{64,128,256}`, bf16 |
| `gemma4_routing` | `gemma4_routing_bf16` | Gemma-4 MoE fused softmax top-k routing | E in 1..512, top-k in 1..16 |
| `inkling2_attn_res` | `inkling2_attn_res_bf16` | Inkling 2 block attention residual across 1..4 queries | contiguous bf16, `D % 8 == 0` in 8..8192, 16B aligned |
| `inkling2_sconv` | `inkling2_sconv_bf16` | Inkling 2 hidden-stream short conv over paged conv cache | bf16, W in 1..8, `C % 8 == 0`, power-of-2 block |
| `inkling2_qr_rel` | `inkling2_qr_rel_bf16` | Inkling 2 attention-prologue Q/R clip + sheared `rel_proj` | `D % 8 == 0`, `D_REL` 16..64 (`% 16 == 0`), `E % 8 == 0`, `qr_tokens > 0` |
| `moe_pad` | (weight layout) | Pads bf16 MoE weights and `K % 512 == 0` int8 experts by 16 B | bf16 / W8A8 TRITON backend |
| `moe_gemm` | `moe_gemm_bf16`, v2 staged FP8/W4A16 | `TritonExperts` bf16 prefill GEMMs (fused gate-and-mul); `STRIX_MOE_STAGE_V2=0` keeps v1 | bf16, SiLU or GELU-tanh, no bias/LoRA/EP |
| `moe_w4a16` | `moe_gemm_w4a16`, `moe_gemm_w4a16_lut16` | `TritonWNA16Experts` uint4 expert GEMMs with fused SiLU-and-mul (`moe_gemm_w4a16_lut16` decodes 4-bit nibbles via the 16-level Gaussian LUT when `strix_w4_lut="lut16"`) | uint4, group 16/32/64/128, bf16 scales, TRITON backend |
| `moe_w4a16_decode` | `moe_decode` (mode `w4` / `w4_lut16`) | Arch-gated uint4 streaming expert decode/verify up to `STRIX_MOE_W4_DECODE_MAX_TOKENS` (128) | group 128 (`<= 48` tok Flash-Next K 2560/640), group 16/32/64/128 (`<= 128` Qwen4 K 2048/512; `w4_lut16` at group 16/32); group 32 `gelu_tanh` (`1` tok Gemma-4 26B K 2816/704); `STRIX_MOE_W4_DECODE_TB` |
| `hadamard128` | `hadamard128` | Orthogonal 128-pt Walsh-Hadamard transform on bf16 expert activations when `strix_expert_hadamard=128` (W4A16 & W8A8 MoE) | contiguous 2D bf16, `D % 128 == 0`, 8B aligned |
| `moe_w4a8` | `moe_gemm_w4a8` + `moe_act_quant_i8` | Arch-gated W4A8 expert prefill from 1024 tokens | uint4 group 128, `K % 128 == 0`, `STRIX_MOE_W4A8_BLOCK` (default `64x256`) |
| `moe_w4a8_pair` | `moe_w4a8_pair` | 3-launch fused W4A8 prefill expert pair (opt-out when `moe_w4a8` on) | `64x256` block, H/inter `% 256 == 0` |
| `moe_w8a8_prefill` | `moe_act_quant_tok_i8`, `moe_gemm_w8a8` | Int8 expert prefill from `STRIX_MOE_W8A8_PREFILL_MIN_TOKENS` (1024) | int8 `[E,N,K]`, fp32 channel scales, `K % 64 == 0`, `N % 128 == 0` |
| `moe_w8a8_pair` | `moe_w8a8_pair` | **Opt-in** (`STRIX_ENABLE=moe_w8a8_pair`) 2-launch fused W8A8 prefill pair | int8 per-channel, `STRIX_MOE_W8A8_BLOCK` |
| `moe_w8a8_decode` | `moe_w8a8_decode` | Int8 expert decode/verify (`<= STRIX_MOE_W8A8_DECODE_MAX_TOKENS`, 16) with fused activation quant | int8 `[E,N,K]`, `K in {512,1024,2048}`, `N % 128 == 0` |
| `moe_i8_w8a16` | `moe_decode` (`i8_w8a16`), `moe_gemm_i8_w8a16` | **Opt-in** (`STRIX_MOE_INT8_W8A16=1`) bf16-activation W8A16 path over compressed-tensors int8 experts | int8 `[E,N,K]`, per-channel scales, bf16 activations, `N % 128 == 0` |
| `moe_mixed_w4w8` | `moe_decode` + `moe_gemm_w4a16*` / `moe_w8a8_*` | Per-projection mixed W4A16 (`w13`) + W8A8 (`w2`) MoE path (`python/strix_vllm/moe_mixed.py`) | `w13` symmetric group uint4, `w2` per-channel int8 |
| `moe_fp8` | `moe_gemm_fp8_raw` (`moe_gemm_fp8` if `moe_fp8_raw` off) | `TritonExperts` FP8 MoE without input quantization (W8A16); sets `VLLM_ROCM_USE_AITER_MOE=0` when AITER enabled | e4m3, 128x128 block or channel scales, `N % 128 == 0` |
| `moe_fp8_decode` | `moe_decode` (mode `fp8_raw` / stream) | FP8 raw expert decode/verify (`<= STRIX_MOE_FP8_DECODE_MAX_TOKENS`, default 8, max 16); `STRIX_MOE_FP8_STREAM=0` disables streaming | both GEMMs raw; block (`K % 128 == 0`) or channel scales (`<= 2` tok `K=2048` silu / `<= 4` `K=512`) |
| `gdn_chunk` | `gdn_chunk_fwd_k128_v128_c64_bf16` | `ChunkGatedDeltaRule` GDN prefill; `gdn_inplace_out` writes `core_attn_out` in place | head 128, bf16, no in-kernel L2 norm |
| `gdn_prefill_ckpt` | `gdn_chunk_fwd_ckpt_k128_v128_c64_bf16` | GDN chunk prefill with internal 64-token prefix-cache checkpoints | head 128, bf16, chunk 64 |
| `gdn_conv` | `gdn_causal_conv1d_w4_bf16`, `gdn_post_conv_bf16` | `causal_conv1d_fn` + `fused_post_conv_prep`; also `gdn_conv_post_fused` combines both in one launch | width 4, bf16, heads 128, L2 norm on |
| `gdn_conv_update` | `causal_conv1d_update_bf16` | Wave32 causal conv1d decode/verify update across Raon-1-mini's 18 RDA layers | width 4, bf16, varlen / `num_accepted_tokens` |
| `gdn_mtp` | `gdn_decode_mtp_bf16` | Qwen GDN fused speculative decode without ReplaySSM up to `STRIX_GDN_MTP_HIP_MAX_HEADS` (1024 blocks) | K=V=128, `<= 8` tok/req, `STRIX_GDN_MTP_CHUNKS`, `STRIX_GDN_MTP_NT` |
| `gdn_recoverssm` | `gdn_recoverssm_verify_bf16` | ReplaySSM GDN verify step (`<= 8` tok/req) | head 128, bf16 q/k/v, fp32/bf16 state |
| `gdn_recoverssm_commit` | `gdn_recoverssm_commit` | Single-launch-per-group ReplaySSM state commit | head 128, window/history `<= 8` |
| `short_conv` | `short_conv_bf16` | LFM2 `ShortConv.forward_cuda` (B*x, conv, state update, C*y, vstack) | width 2..4, `dim % 8 == 0`, bf16 |
| `gemm_rows` | hipBLASLt (1024-row slices) | `rocm_unquantized_gemm` for bf16 linears with `K >= 16384` | bf16 dense linears past 1024 rows |
| `attn_prefill` | `attn_prefill_bf16` | `TRITON_ATTN` prefill, verify, and DFlash attention; `STRIX_ATTN_MID=split\|prefill\|off` | head 64/128/256/512, bf16/int8 KV, `STRIX_ATTN_MID_SPLITS` |
| `kv_write` | `kv_cache_write_i8` | `int8_per_token_head` KV cache write across target and draft | head 64/128/256/512, bf16 K/V |
| `attn_verify_fill` | `attn_prefill_bf16` (split-KV table) | Per-geometry single-seq verify split/tile schedule (`VERIFY_TABLE`) | non-window geometries; `STRIX_VERIFY_SPLITS`, `_TILES`, `_SPLIT_KEYS` |
| `attn_rows` | `attn_rows_q8` | Causal multi-row decode/verify on int8 KV (ahead of `attn_decode` / `attn_verify_fill`) | head 512 GQA 8 (`1..8q`), head 256 GQA 8 (`2..8q`), head 256 GQA 6 (`2..5q`), head 128 GQA 16 (`2q`) |
| `attn_decode` | `attn_decode_bf16` + vendored `unified_attention` | Pure-decode `TRITON_ATTN` (plus fork Triton fallback for uncovered shapes) | head 64/128/256/512, bf16 or int8 KV |
| `w8a16` | `w8a16_skinny_gemm`, `w8a8_wmma_gemm` | `MPLinearKernel` W8A16 linears; **opt-in** `STRIX_ENABLE=w8a16_stream` adds `9..64` rows on `w8a16_stream_gemm` | uint8b128, group 128/channel, `K % 128 == 0`, `STRIX_W8A16_STREAM_MIN` |
| `w8a8` | `w8a8_wmma_gemm` | `TritonInt8LinearKernel` W8A8 int8 linears | per-channel int8, `K % 128 == 0` |
| `w8a8_decode` | `w8a16_skinny_gemm` (1-8), `w8a16_stream_gemm` (9-32/64) | Arch-gated decode/verify for W8A8 linears with bf16 activations + row re-layout | `w8a8`, `K % 64 == 0`, Qwen3.8-Flash-Next & Qwen4 |
| `w4a16` | `w4a16_skinny_gemm`, `w4a16_stream_gemm`, `w4a8_wmma_gemm`, `w4a16_wmma_gemm` | `RDNAHybridW4A16LinearKernel` symmetric int4 decode & prefill | uint4b8, group 32/128, `K % 128 == 0` |
| `w4a16_stream` | `w4a16_stream_gemm` | Streaming WMMA for 8-64 rows (`9..64` at g32/g64) without activation quant | needs `w4a16`, `K % 256 == 0`, `N >= 2048` |
| `fp8` | `fp8_skinny_gemm`, `fp8_wmma_gemm_raw`, `fp8_wmma_gemm`, `fp8_dequant` + hipBLASLt | Block/channel FP8 linear; `fp8_raw` / `fp8_channel` disable sub-paths | e4m3, 128x128 block or channel scales |
| `mxfp4` | `mxfp4_gemv` (`<= 8`), `mxfp4_wmma_gemm` | `EmulationMxfp4LinearKernel` (Quark MXFP4) | fp4 + e8m0 scales, bf16 acts, `K % 128 == 0` |
| `qsa_rows` | `qsa_union_attn_bf16`, `qsa_rows_attn_bf16` | Qwen4Exp QSA prefill (`STRIX_QSA_UNION_MAX_TOKENS`, `STRIX_QSA_MIN_ROWS`) | head 256, GQA 8/12; **opt-in** `STRIX_ENABLE=qsa_union_batch` (`STRIX_QSA_UNION_REQ_ROWS`) |
| `qsa_decode` | `qsa_decode_fp8` | Qwen4Exp QSA fp8 decode/verify below 1024 rows | head 256, GQA 8/12, unit-scale fp8 cache |
| `qsa_indexer` | `qsa_indexer_bf16` | QSA `qsa_mqa_paged` scores for single-request prefill `>= 128` rows | 4 indexer heads, head 128, bf16 |
| `qsa_expand_indices` | `qsa_expand_indices` | HIP compressed-block index expansion in QSA | Qwen4Exp QSA sparse attention |
| `qsa_prepare` | `qsa_prepare_bf16` | Fused QSA QK-norm, RoPE/MRoPE, KV-scatter and indexer prep | Qwen4Exp QSA attention |
| `qsa_gate_mul` | `fused_sigmoid_gate_mul_bf16` | Fused QSA post-attention sigmoid-gate multiply | Qwen4Exp QSA attention |
| `hc_up_gate_mix` | `hc_up_gate_mix_bf16` | Qwen4Exp hyper-connection up projection fused with `hc_gate_mix` | `hc_count=4`, bf16, `K % 64 == 0`, `>= 512` rows |
| `hc_combine_norm` | `hc_combine_norm_bf16` | Qwen4Exp stream combine + norm (delegates to fork `hc._hc_combine_norm` when HIP off) | bf16, `hc_count` 1..8, `hc_dim` 8..8192 (`% 8 == 0`) |
| `hc_combine_norm_inj` | `hc_combine_norm_inj_bf16` | Fuses 4-row injection dot product into `hc_combine_norm` so down GEMM skips injection rows | `hc_count=4`, per-stream norm, bf16 |
| `hc_ops` | `hc_silu_bf16`, `hc_gate_mix_bf16`, `hc_combine_bf16`, `grouped_gemma_rmsnorm_bf16` | Remaining Qwen4Exp HC ops (also toggleable by individual kernel name) | bf16, `hc_count` 1..8, 16B aligned |
| `hc_dec_mix` | `hc_dec_mix` | Fused 2/3-launch `combine_and_mix` at decode/verify (`<= 8` rows) on `dense_w8` | `hc_count=4`, per-stream norm, Flash-Next & Qwen4 |
| `hc_prefill_mix` | `hc_prefill_mix_bf16` | **Opt-in** (`STRIX_ENABLE=hc_prefill_mix` or `hc_prefill_mix_all`): 3-kernel prefill HC fusion | `>= STRIX_HC_PF_MIN_ROWS` (512); off by default (chain with `hc_combine_norm_inj` is faster) |
| `dense_w8` | `w8a16_skinny_gemm` | Arch-gated int8 decode copies (`<= 5`, or `6..8` past 8M elements); load check once per geometry (`STRIX_DENSE_W8_CHECK=all` checks every layer) | bf16 2D weights, `K % 16 == 0`, vision excluded |
| `dense_w8_verify` | `w8a16_stream_gemm` on `dense_w8` copies | Arch-gated `9..64`-row verify GEMMs (Raon-1-mini, Qwen4, Inkling 2 Mini) | needs `dense_w8`; `STRIX_DENSE_W8_STREAM_MIN` |
| `dense_kmajor` | hipBLASLt (K-major view) | Re-lays `2048 x 512` `dense_w8` weights (Qwen4 shared `down_proj`) K-major for prefill | bf16 `2048 x 512` with `dense_w8` copy |
| `draft_head` | FP8 copy or `w4a16_skinny_gemm` shortlist | Draft-shared LM head as private FP8 copy or int4 shortlist (`STRIX_DRAFT_HEAD_W4`, `STRIX_DRAFT_HEAD_W4_K`) | bf16 LM head, `<= 16` draft rows |
| `lm_head_w8` | `w8a16_*` / `w8a8_*` / `w4a16_*` | **Opt-in** `STRIX_LM_HEAD_W8` (`replace128\|replace64\|rescore\|w4rescore`) | `ParallelLMHead`, `K % 128 == 0` |
| `inkling2_moe` | `nvfp4_moe_wmma`, `mxfp8_moe_wmma`, `nvfp4_moe_gemv` | Required Inkling 2 NVFP4/MXFP8 MoE forward + pre-tiled weights (fork fallback if HIP off) | `K % 64 == 0`, `N % 128 == 0` |
| `inkling2_moe_hip` | `inkling_moe_route`, `_gemv`, `_combine`, `_gemm` | Full HIP MoE pipeline (`inkling2_moe` dispatch, GEMV `<= STRIX_INKLING2_GEMV_MAX_TOKENS` 64) | top-k 8, `<= 256` experts, `H % 128 == 0` |
| `inkling2_moe_decode` | `inkling_moe_decode` | **Opt-in** (`STRIX_ENABLE=inkling2_moe_decode`) single-launch persistent MoE (`<= 64` tok) | needs `inkling2_moe_hip` |
| `inkling2_moe_gemm_v2` | `inkling_moe_gemm` | S/M/L grouped fp16-WMMA prefill MoE (`65+` tokens; `STRIX_INKLING2_GEMM_CFG`) | needs `inkling2_moe_hip`, MXFP8 scales 105..134 |
| `inkling2_moe_combine` | `inkling_moe_gemm` combine epilogue | Fuses `w2` reduction into `inkling_moe_gemm` via fp32 `atomicAdd` | `N / 128 <= 64`, `inkling_moe_gemm` path |
| `inkling2_loop` | `inkling_pair_rms_norm`, `inkling_blend_rms_norm` + 2 `bmm` | Unfused HIP loop blend (`65..192` tokens, or all tokens when fused kernels disabled) | rank 16..128, `H % 64 == 0` |
| `inkling2_loop_split` | `inkling_loop_split` | 2-launch split-K HIP loop blend (`STRIX_INKLING2_LOOP_SPLIT_MIN_TOKENS.._MAX_TOKENS`, default 1..4, cap 16) | rank 64, `H % 128 == 0 <= 4096` |
| `inkling2_loop_hip` | `inkling_loop_split`, `inkling_loop_blend`, `inkling_loop_big` | Fused HIP loop blend family (`_blend` `STRIX_INKLING2_LOOP_HIP_MIN_TOKENS.._MAX_TOKENS`, default 5..64) | rank 64, `H % 256 == 0 <= 2304`, `<= 64` streams |
| `inkling2_loop_big` | `inkling_loop_big` | Multi-BM HIP loop blend (`STRIX_INKLING2_LOOP_BIG_MIN_TOKENS.._MAX_TOKENS`, default `193+`, `STRIX_INKLING2_LOOP_BIG_BM`) | `<= 64` streams, `H % 256 == 0 <= 2304` |
| `inkling2_attention` | `inkling_rel_attn_prefill` | Prefill/mixed gated relative attention (skips 315 MB table on window layers) | head 128, GQA 3, page `% 32 == 0` |
| `inkling2_rel_decode` | `inkling_rel_attn_decode` | Split-KV decode/verify relative attention (`<= 16` queries/req) | head 128, GQA 3, bf16/int8 KV |
| `inkling2_kv_conv` | `inkling2_kv_conv` | Attention prologue K/V short convs, K-clip, V-norm, KV/conv cache write | W=4, head 128, power-of-2 pages |
| `inkling2_linear` | `w4a16_skinny_gemm` (1-16), `w4a16_stream_gemm` (17-64) | Decode/verify int4-g32 copies of attention projections (`STRIX_INKLING2_W4=0` keeps int8) | needs `dense_w8`, `K % 32 == 0` (`% 256` for stream) |
| `inkling2_draft_head` | `w8a16_skinny_gemm` | DSpark draft base logits / `draft_linear` on `dense_w8` | needs `dense_w8` |
| `inkling2_w4_skinny` | `w4a16_skinny_gemm` | Replaces `wvSplitK_int4_g` on `<= 16` rows in `inkling2_linear` | needs `inkling2_linear`, `STRIX_INKLING2_W4=1` |
| `inkling2_w4_qkv` | `w4a16_skinny_gemm` / `w4a16_stream_gemm` | Single stacked `qkvr` call (`3T <= 64`) when `q`/`k`/`v` inputs differ | needs `inkling2_linear`, `<= 21` tokens |
| `raon1_moe` | `raon_moe_decode` / `raon_moe_mxfp8_wmma` | Raon-1-mini MoE forward (routing, MXFP8 experts, `raon_combine_bf16` + steering) | MXFP8 scales 105..134, `K % 64 == 0`, `N % 128 == 0` |
| `raon1_route` | `raon_route_bf16`, `raon_moe_mxfp8_decode` | HIP route + decode/verify experts + combine (`<= 64` tokens) | needs `raon1_moe`, `topk <= 8` |
| `raon1_prefill_route` | `raon_route_layout` + `raon1_prefill_x16` | HIP large-T prefill router, tile layout, and optional fp16 `x16` activation cast | `1 <= topk <= 8`, `E <= 128` (`<= 256` at `T <= 64`), `H <= 4096` |
| `raon1_moe_prefill` | `raon_moe_mxfp8_wmma` | Grouped MXFP8 WMMA (`BM=64/128/256`, `STRIX_RAON_MOE_CFG`) with ktile 5D support | `tile in {16,32,64,128*}`, `K % 64 == 0`, `N % 128 == 0` |
| `raon1_moe_combine` | `raon_moe_mxfp8_wmma` combine epilogue | **Opt-in** (`STRIX_ENABLE=raon1_moe_combine`): fuses `w2` combine into `[T,H]` (off; double-combines with `raon1_shared_stream`) | needs `raon1_moe_prefill`, `N / 128 <= 64` |
| `raon1_moe_hip` | `raon_moe_mxfp8_decode` | Grouped-by-expert streaming MXFP8 decode GEMVs (`<= 64` tokens, nontemporal loads) | w13 `K=2560`, w2 `K=1088`, `topk <= 8` |
| `raon1_moe_ktile` | `raon1_moe_layout.py` | In-place `128x64` K-tile-major repacking for routed MXFP8 experts | all expert paths on plugin + `strix::raon_moe_ktile` |
| `raon1_moe_sweep` | `raon_moe_decode` | Persistent-grid sweep MoE (`raon_route_bf16`, `raon_moe_sweep` x2, `raon_combine_bf16`); `STRIX_RAON_SWEEP_K13` | `raon1_moe_ktile` + `32..256` experts, `<= 64` tokens |
| `raon1_shared_stream` | shared expert on aux stream | Runs shared expert on vLLM's aux stream concurrently with `raon1_moe_sweep` | needs `raon1_moe_sweep` |
| `raon1_verify_grouped` | `raon_moe_sweep` | **Opt-in** (`STRIX_ENABLE=raon1_verify_grouped`): 16-slot w13 passes for `> 8` verify tokens | needs `raon1_moe_sweep` |
| `raon1_route_hip` | `raon_route_bf16` | Bit-exact HIP router for `raon1_route` | 32..256 experts, `H % 16 == 0`, fp32 bias |
| `raon1_combine_hip` | `raon_combine_bf16` | Bit-exact HIP weighted combine + shared + steering add | bf16 or fp32 steering |
| `raon1_rda_hip` | `raon_rda_value_scale`, `raon_rda_scale_v` | Bit-exact HIP RDA value gate & scale | head dim `% 8 == 0` |
| `mhc` | `mhc_pre_bf16`, `mhc_post_pre_bf16`, `mhc_post_bf16` | Fused 4-stream `RaonMHC` residual + cross-layer selector (`STRIX_MHC_SPLIT=1` splits prefill) | 4 streams, bf16, `H % 256 == 0 <= 4096` |
| `raon1_rda_vscale` | `raon_rda_value_scale`, `raon_rda_scale_v` | HIP RDA write-gate value scale & V scaling (fork fallback when off) | bf16, head dim `% 8 == 0` |
| `raon1_kda_decode` | `kda_decode_bf16` | Single-launch RDA decode/verify recurrence with fused `w_raw` write-gate scaling | head 128, bf16, fp32/bf16 state, `<= 8` pos/req |
| `mla_prefill` | `mla_prefill_bf16` | Fused MLA prefill (Q/K 192, V 128) | bf16, 16B aligned |
| `mla_decode` | `mla_decode_bf16` | Split-KV MLA decode/verify (`Raon1MiniMLA`, 512+64 latent) | bf16 or `int8_per_token_head` cache (`584` B/tok), `block % 16 == 0` |
| `kda_chunk` | `kda_chunk_fwd_k128_v128_c64_bf16` | 2-launch RDA chunk prefill (`STRIX_KDA_SCAN=1` selects LDS scan) with fused `v_scale` | head 128, bf16, L2 norm in kernel |
| `npu` | XDNA2 NPU chains (`csrc/npu`) | Prefill input projections on NPU (`STRIX_NPU_MAX_UTIL=0.82`); see [NPU prefill](#npu-prefill) | usable `/dev/accel/accel0`, `--gpu-memory-utilization <= 0.82` |
| `npu_epilogue_fused` | `npu_chain_epilogue_fused` | Combines multi-destination/multi-half NPU chain epilogues per bank | needs `npu`, `<= 16` tiles, `<= 4` chunks/tile |
| `startup` | none (`startup.py`) | Startup plan cache, skipped encoder profile when KV fixed, GPU dtype conversion, low-concurrency CUDA graph trimming (`STRIX_TRIM_CUDAGRAPHS=0` disables), multimodal warmup gc + malloc_trim, `PYTHONPYCACHEPREFIX=/cache/pycache` | disabled for A/B (`STRIX_PREFETCH=0` disables prefetch) |

**Runtime checks & compile cache:** Most switches gate class registration in
Python (`strix_vllm.disabled`), while C++ dispatchers (`csrc/dispatch/common.h`
`env::disabled` / `env::enabled`) check `moe_w4a8`, `moe_w4a16_decode`,
`w4a16_stream`, `w8a16_stream`, `inkling2_moe_*`, `inkling2_loop_*`, and
`moe_w8a8_pair` / `moe_w4a8_pair`. `STRIX_VLLM_CACHE_KEY` hashes graph-relevant
`STRIX_*` env vars, plugin + `strix` Python sources, and `_C.buildid` into
vLLM's compile key so flag flips never replay stale graphs, while excluding
startup-only files (`startup.py`, `prefetch.py`) and runtime-only `STRIX_*`
switches (`STRIX_PREFETCH`, `STRIX_MIN_AVAIL_GB`, `STRIX_MIN_GPU_FREE_GB`,
`STRIX_NPU_DIAG`, `STRIX_DENSE_W8_CHECK`, `STRIX_TRIM_CUDAGRAPHS`) so
edits or toggles do not invalidate compiled graphs.

## int8 LM head

`STRIX_LM_HEAD_W8=<mode>` quantizes the target `ParallelLMHead` cleanly for A/B
or memory savings (`python/strix_vllm/lm_head_w8.py`, ops in `csrc/dispatch/dense_w8.cpp`,
scales absmax along K in bf16):

| mode | group | bf16 weight | behavior |
| --- | --- | --- | --- |
| `replace128` | 128 | freed | All logits from int8 (except tied heads, which keep embeddings) |
| `replace64` | 64 | freed | Higher-accuracy group-64 int8 head |
| `rescore` | 128 | kept | Int8 logits, top `STRIX_LM_HEAD_RESCORE_K` (64) recomputed in fp32 from bf16, rest capped |
| `w4rescore` | 128 (int4) | kept | Same exact rescore on `draft_head` int4 copy (`w4a16_skinny`/`w4a16_stream`/64-row chunks); `STRIX_LM_HEAD_W4_MISS=1` logs top-K misses |

Past 4 rows (`rescore`) and at all row counts (`w4rescore`), `lm_head_rescore_select`
+ `lm_head_rescore_apply` break ties deterministically toward the lower index in
fixed fp32 sum order, keeping outputs bit-reproducible inside CUDA graphs.

## NPU prefill

Automatic when `/dev/accel/accel0` is readable/writable, memlock is unlimited,
and `--gpu-memory-utilization <= STRIX_NPU_MAX_UTIL` (`0.82`). `STRIX_DISABLE=npu`
turns it off; `STRIX_ENABLE=npu` forces past the memlock/utilization checks
(Docker setup: [docker.md#npu-prefill](docker.md#npu-prefill)). Driver/open or
timeout failures (`STRIX_NPU_WATCHDOG_MS`, default 1000) log
`libstrix: npu prefill off: <reason>` and stay on GPU.

| model (`module`) | triggers at | NPU sites (`K`) | notes |
| --- | --- | --- | --- |
| Qwen4-35B-A3B (`qwen4_banks3_npu.py`, `qwen4_unsplit_npu.py`) | `>= 2048` tok | GDN/QSA `in_proj`, `shared`, `out_proj` (+ `STRIX_NPU_INDEXER=1`) (`K=2048`) | Default `STRIX_NPU_QWEN4_MODE=auto` (`banks3` 3-bank pipeline with an unsplit hybrid fast-path for PLE layers and sub-4096 steps); works on bf16, FP8, Strix-W8, Strix-Mixed16, and Strix-W4-G16 |
| Qwen3.8-Flash-Next (`qwen4_exp_npu.py`) | `>= 4096` tok | GDN `in_proj_qkvz`+`ba`, QSA `qkv_proj` (`+index_qk_proj` opt-in) (`K=2560`) | Dual-bank overlap across layers 2+; eager loop |
| Qwen3.8-27B & Qwen3.6 (`qwen3_5_npu.py`) | `>= 4096` tok (1 req) | GDN `in_proj_qkvz`+`ba` across 47 dense layers (`K=5120`: bf16, FP8, W8A16 int8, symmetric W4A16) or 29 MoE layers (`K=2048` 1-chunk) | Dense: 4-bank single runtime (`STRIX_NPU_HALF_RUNTIMES=1` splits, `4.87 GiB` pinned) + compiled tails; MoE: 2-bank runtime (`1.27 GiB` pinned) + eager tails |
| Raon-1-mini (`raon1_npu.py`) | `>= 1024` tok | RDA `in_proj`, shared `gate_up` (`STRIX_NPU_RAON=in_proj,shared`) | **Opt-in** (`STRIX_ENABLE=npu`); `STRIX_NPU_KEEPALIVE_MS` |

- **Numerics:** Exact W8A8 (`csrc/npu/pack.cpp` weights packed once into `strix._C`,
  HIP `npu_chain_pack_a` row-quantized activations, AIE2P int32 accumulation
  right-shifted by `STRIX_NPU_SHIFT` (auto = 9, prevents int16 saturation; `rms:<r>`
  or `<shape>=<n>` overrides; `STRIX_NPU_DIAG` logs saturation), HIP
  `npu_chain_epilogue` / `npu_chain_epilogue_fused` rescale to bf16). Verified
  by `bench/kernels/npu_proj.py` and `bench/kernels/npu_proj_qwen35.py`.
- **Runtime switches:** `STRIX_NPU_SIZES`, `STRIX_NPU_MIN_TOKENS`, `STRIX_NPU_INDEXER`,
  `STRIX_NPU_GPU_ONLY`, `STRIX_NPU_POWER`, `STRIX_NPU_PRIORITY`, `STRIX_NPU_RELAY`,
  `STRIX_NPU_QUEUE`, `STRIX_NPU_CHAIN_ELF_DIR`, `STRIX_NPU_PROGRAM_DIR`,
  `STRIX_NPU_PCI`, `STRIX_NPU_STATS` (for `bench/model/npu_stats.py`). See
  [tools/npu/README.md](../tools/npu/README.md) for bring-up tools.

## The kernel table

`csrc/registry/kernels.py` is the single source of truth for compiled kernel
capabilities (`constraints`, `spec`), generated into C++ (`csrc/registry/gen_table.py`,
matched by `csrc/registry/registry.cpp`):

- `strix.kernels()` / `strix.ops()` — inspect all registered kernels grouped by op.
- `strix.select(op, **geometry)` / `strix.explain(op, **geometry)` — match or explain rejection.
- `strix.geometries(op, *keys)` — enumerate supported shapes (used by plugin gates; enforced by `tests/test_registry.py` and `tests/test_registry_cpp.py`).

### Dispatch

Family ops (`csrc/dispatch/`) pick the best kernel per call in C++:

| family | op | kernels |
| --- | --- | --- |
| FP8 linear | `linear_fp8` | `fp8_skinny_gemm`, `fp8_wmma_gemm_raw`, `fp8_wmma_gemm`, `fp8_dequant` + hipBLASLt |
| W8A16 linear | `linear_w8a16` | `w8a16_skinny_gemm`, `w8a16_stream_gemm`, `w8a8_wmma_gemm`, `dequant_linear` (g32) |
| W4A16 linear | `linear_w4a16` | `w4a16_skinny_gemm`, `w4a16_stream_gemm`, `w4a8_wmma_gemm`, `w4a16_wmma_gemm`, `w4a16_dequant` |
| W8A8 linear | `linear_w8a8` | `w8a8_wmma_gemm` (+ `w8a16_skinny_gemm` / `w8a16_stream_gemm` under `w8a8_decode`) |
| MXFP4 linear | `linear_mxfp4` | `mxfp4_gemv`, `mxfp4_wmma_gemm`, `mxfp4_dequant` + hipBLASLt |
| Dense bf16 / LM head | `dense_w8`, `lm_head_w8*` | `w8a16_skinny_gemm`, `w8a16_stream_gemm`, `w8a8_wmma_gemm`, `w4a16_*` (`w4rescore`) |
| MoE & Inkling loop | `moe_*_plan` / run, `inkling2_moe`, `inkling2_loop_blend` | `moe_gemm_*`, `moe_decode`, `moe_w8a8_*`, `inkling_moe_*`, `inkling_loop_*` (`split`/`blend`/`big`/`pair_rms_norm`/`blend_rms_norm`) |

Each family provides `*_choose` inspection ops (`meta` tensor safe) and
`CompositeExplicitAutograd` policy ops (`fp8_skinny_cfg`, `dense_w8_skinny_ok`,
`moe_min_rows_ok`, etc.) so `hot_ab.py` can override thresholds through the
dispatcher ([hot-ab.md#python-name-or-dispatcher](hot-ab.md#python-name-or-dispatcher)).
All ops implement C++ Meta kernels in `csrc/dispatch/meta_ops.cpp` (`tests/test_meta_ops.py`).

## Against upstream vLLM

Kernels run on stock upstream vLLM (`bench/upstream.sh`), while the
[strix-vllm](https://github.com/asf0/strix-vllm) fork shipped in Docker adds:
disk-offloaded / int8 n-gram tables for Qwen3.8-Flash-Next and Qwen4 (`qwen4_moe`),
RecoverSSM `--use-replayssm` hooks on Qwen3.5/3.6/3.8 GDN, Raon-1-mini and Flint
ROCm support, `int8_per_token_head` MLA KV cache + Triton MLA decode (`584` B/tok on
Raon-1-mini), PLE short-conv speculative block skipping (`#72629`), hidden-state
forwarding for DFlash/DSpark drafts, and per-draft KV cache pools (avoiding padding
target pages up to draft page sizes).

## Hardware notes that shaped the kernels

- **DRAM channel banking:** Rows 4–16 KiB apart at the same column offset collide on DRAM channels (4–8x slowdown); weights are padded or grids sweep head/feature fastest.
- **VGPR pressure:** Keep register staging in `ext_vector_type` vectors (avoid spilling `uint4` arrays) and verify zero scratch with `-Rpass-analysis=kernel-resource-usage`.
- **LDS barriers:** Use `strix::barrier()` (`s_waitcnt lgkmcnt(0)` + barrier) for LDS hand-offs.

## Profiling an architecture

`bench/arch_profile.py` (`bench/arch/`) inventories checkpoint layers and times
distinct shapes against vLLM/hardware-floor baselines without loading full weights:

```sh
python3 bench/arch_profile.py inventory /path/to/models/gemma-4-31B-it
MODELS=/path/to/models bench/container/run.sh python bench/arch_profile.py bench /models/gemma-4-31B-it
python3 bench/arch_profile.py report gemma-4-31B-it --checkpoint /path/to/models/gemma-4-31B-it
```

- **`inventory`:** Reads `config.json` and safetensors headers; run inside the container to resolve torch/plugin decode & prefill coverage columns (`bench/arch/coverage.py`).
- **`bench`:** Times each shape on synthetic tensors (`--families`, `--rows`, `--depths`, `--kv-dtypes`, `--reps`, `--mem-fraction`, `--layers`, `--json`) into `profiles/results.db` (Inkling helpers in `bench/arch/inkling.py`, Raon in `bench/arch/raon.py`; `dense_w8` + `dense_w8_verify` rows reflect arch-gated copies; QSA real-selection benches live in `bench/kernels/qsa_*.py`).
- **`report`:** Emits per-family tables (`strix us`, `stock us`, `floor us`, speedup, TFLOPS), step budget by row count/depth, gap ranking, "No HIP kernel" list, and check line vs newest `profile_model.py` run. Follow up with [AGENTS.md](../AGENTS.md#verification-tiers).
- **Adding rules/families:** Tensor matching lives in `bench/arch/inventory.py` (`RULES`), formats in `bench/arch/schema.py` + `coverage.py`, and family modules in `bench/arch/` (`FAMILIES`, `cases()`).

## Adding a kernel

1. Profile first ([Profiling an architecture](#profiling-an-architecture)) and pick the top gap.
2. Write `csrc/<family>/<name>.hip` for `gfx1151` wave32, CUDA-graph capture safe (zero CPU syncs), rejecting invalid shapes/alignments.
3. Bind in `csrc/torch_ops.cpp`, add C++ Meta fake in `csrc/dispatch/meta_ops.cpp` (+ `tests/test_meta_ops.py`), and register constraints in `csrc/registry/kernels.py`.
4. Wire C++ dispatch (`csrc/dispatch/`) or Python hook (`python/strix_vllm/`, checking `disabled()` and gating arch-specific numerics in `ARCH_GATED`).
5. Add unit/GPU parity tests (`tests/`), microbench (`bench/kernels/`), and a row in [Turning kernels on and off](#turning-kernels-on-and-off).
