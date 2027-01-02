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
architectures (`ARCH_GATED` in [\_\_init\_\_.py](../python/strix_vllm/__init__.py), built
from the per-family gates in
[models/\_\_init\_\_.py](../python/strix_vllm/models/__init__.py); `STRIX_ENABLE=<name>`
opts into other models):

- `dense_w8`: Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.6-35B-A3B (`Qwen3_5Moe`), MiniCPM-V-4.7, Gemma-4 (`Gemma4*`), LFM2.5, Flint, Inkling 2 Mini, Raon-1-mini, Mistral 5 / NemoChonk-Nano, Nemotron-Labs-Cascade-3 (`NemotronHForCausalLM`) (`STRIX_DENSE_W8_MAX_GB`, default 12).
- `dense_w8_verify`: Qwen3.8-Flash-Next (`Qwen4Exp*`), Qwen4-35B-A3B, Qwen3.6-35B-A3B (`Qwen3_5Moe`), MiniCPM-V-4.7, Gemma-4 (`Gemma4*`), LFM2.5, Flint, Inkling 2 Mini, Raon-1-mini, Mistral 5 / NemoChonk-Nano, Nemotron-Labs-Cascade-3 (`NemotronHForCausalLM`).
- `w8a8_decode`, `moe_w4a8`: Qwen3.8-Flash-Next, Qwen4-35B-A3B; `moe_w4a16_decode`: Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.6-35B-A3B (`Qwen3_5Moe*`), LFM2.5 (`Lfm2MoeForCausalLM`), Gemma-4 (`Gemma4ForConditionalGeneration`).
- `moe_gemm_relu2`: `NemotronHForCausalLM` (Nemotron-Labs-Cascade-3-30B-A3B), for its non-gated ReLU² BF16 routed experts.

A family's op hooks install only for the architectures the loaded checkpoint and
its speculative draft name. `vllm.general_plugins` loads before vLLM knows the
model, so `register()` activates the matching families
(`plugins_for_architectures` in
[models/\\_\\_init\\_\\_.py](../python/strix_vllm/models/__init__.py)) from three
seams: `VllmConfig.__post_init__`, before the config's own model hooks run;
`WorkerBase.__init__`, for a worker spawned with a config pickled by its parent
(whose `__post_init__` never ran in that process); and
`set_current_vllm_config`, which covers a config built elsewhere and a draft
model filled in after `__post_init__`
(`speculative_config.draft_model_config`). A submodel config
(`is_submodel_config`, a derived view whose parent already activated) and a
core-only model activate nothing. `STRIX_EAGER_PLUGINS=1` installs every family
in `register()` instead, for A/B against the lazy path.

| switch (`STRIX_DISABLE`) | kernel(s) | replaces / role | constraints & env vars |
| --- | --- | --- | --- |
| `rms_norm_gated` | `gdn_gated_rmsnorm_h128_bf16` | `RMSNormGated`, `_rms_norm_gated_cuda`, `_fused_gdn_gated_rms_norm` | bf16, 128 ch, norm before gate, no bias; `STRIX_GATED_NORM_TWO_ROWS_FROM` |
| `abliteration` | `proj_ablate_bf16`, `proj_ablate_multi_bf16` | v1 single-direction (`K=1`) and v2 multi-direction (`K=1..4` orthonormal subspace) post-layer residual projection for Muse-Glimmer, Mistral5, and Qwen4, including their NPU prefill boundaries | contiguous BF16 rows, FP32 unit-normalized `[D]` or orthonormal `[K, D]` (`K=1..4`) directions; local/`hf://` overlay via `STRIX_ABLITERATION_OVERLAY`; `STRIX_DISABLE=abliteration` |
| `gdn_zero_copy_norm` | `gdn_gated_rmsnorm_h128_bf16` | Zero-copy strided-`z` gated RMSNorm for non-interleaved Qwen GDN (Qwen4Exp) | bf16, 128 ch, 16B aligned |
| `gemma_rmsnorm` | `gemma_rmsnorm_bf16` | Qwen3.5/3.6/3.8 & Muse-Glimmer `gemma_rmsnorm` / `gemma_fused_add_rmsnorm` (optional fused `hadamard128=True` 128-pt Walsh-Hadamard transform) | bf16, H in 1032..8192 (`% 8 == 0`, `% 128 == 0` when `hadamard128=True`), 16B aligned |
| `qwen3_5_qk_norm` | `fused_qk_rmsnorm_rope_gate_bf16` | Qwen3.5/3.6/3.8 & MiniCPM-V-4.7 full-attn QK-norm + partial NeoX/mRoPE + Q-gate copy | `head_dim` in `{64,128,256}`, even `rotary_dim`, bf16 |
| `qwen3_5_gate_mul` | `fused_sigmoid_gate_mul_bf16` | Qwen3.5/3.6/3.8, MiniCPM-V-4.7 & Muse-Glimmer post-attn sigmoid-gate multiply (optional fused `hadamard128=True`) | contiguous 2D bf16, `scale=None` (`D % 128 == 0` when `hadamard128=True`) |
| `flint_norm` | `flint_rms_norm_bf16` | Flint & Gemma-4 RMSNorm / `fused_add_rms_norm` (optional fused `hadamard128=True`) | bf16, H in 8..8192 (`% 8 == 0`, `% 128 == 0` when `hadamard128=True`), 16B aligned |
| `flint_silu_mul` | `flint_silu_and_mul_bf16` | Flint & Muse-Glimmer `silu_and_mul` (optional fused `hadamard128=True`) | bf16 `[M, 2D]`, `D % 8 == 0` (`D % 128 == 0` when `hadamard128=True`), 16B aligned |
| `gelu_tanh_mul` | `gelu_tanh_and_mul_bf16` | Gemma-4 `gelu_tanh_and_mul` (`gelu_pytorch_tanh(g) * u`, optional fused `hadamard128=True`) | bf16 `[M, 2D]`, `D % 8 == 0` (`D % 128 == 0` when `hadamard128=True`), 16B aligned |
| `flint_qk_norm_rope` | `flint_qk_norm_rope_bf16` | Flint `qk_norm_rope_cache` (Q/K norm + NeoX RoPE) | `k_cache=v_cache=None`, `head_dim` in `{64,128,256}`, bf16 |
| `gemma4_routing` | `gemma4_routing_bf16` | Gemma-4 MoE fused softmax top-k routing | E in 1..512, top-k in 1..16 |
| `inkling2_attn_res` | `inkling2_attn_res_bf16` | Inkling 2 block attention residual across 1..4 queries | contiguous bf16, `D % 8 == 0` in 8..8192, 16B aligned |
| `inkling2_sconv` | `inkling2_sconv_bf16` | Inkling 2 hidden-stream short conv over paged conv cache | bf16, W in 1..8, `C % 8 == 0`, power-of-2 block |
| `inkling2_qr_rel` | `inkling2_qr_rel_bf16` | Inkling 2 attention-prologue Q/R clip + sheared `rel_proj` | `D % 8 == 0`, `D_REL` 16..64 (`% 16 == 0`), `E % 8 == 0`, `qr_tokens > 0` |
| `moe_pad` | (weight layout) | Pads bf16 MoE weights and `K % 512 == 0` int8 experts by 16 B | bf16 / W8A8 TRITON backend |
| `moe_gemm` | `moe_gemm_bf16`, v2 staged FP8/W4A16 | `TritonExperts` bf16 prefill GEMMs (fused gate-and-mul); `STRIX_MOE_STAGE_V2=0` keeps v1 | bf16, SiLU or GELU-tanh, no bias/LoRA/EP |
| `moe_gemm_relu2` | `moe_gemm_bf16` | Architecture-gated Cascade non-gated ReLU² BF16 routed experts: full-width grouped WMMA at every batch size | BF16, `K`/`N` multiples of 64, no bias/LoRA/EP; `STRIX_DISABLE=moe_gemm_relu2` restores Triton |
| `cascade_routing` | `mistral5_sigmoid_routing` | Fused wave32 sigmoid-bias MoE routing for Cascade (`GroupedTopKRouter` with 1 group, `scoring_func="sigmoid"`) | `E <= 512`, `top_k <= 16`, `num_expert_group=1`, `renormalize=True`; `STRIX_DISABLE=cascade_routing` restores Inductor Triton |
| `moe_bf16_decode` | `moe_decode` (`bf16`) | **Opt-in** direct Cascade ReLU² decode; grouped WMMA is the default because it is faster at the measured decode shapes | BF16, `K`/`N` multiples of 64, `<= 16` tokens; requires `STRIX_ENABLE=moe_bf16_decode` |
| `moe_w4a16` | `moe_gemm_w4a16`, `moe_gemm_w4a16_lut16` | `TritonWNA16Experts` uint4 expert GEMMs with fused SiLU-and-mul (`moe_gemm_w4a16_lut16` decodes 4-bit nibbles via register-only `v_perm_b32` 16-level Gaussian LUT `decode_lut16_offset_x8` when `strix_w4_lut="lut16"`, zero `.rodata` global loads; group-64 routes onto zero-spill V2) | uint4, group 16/32/64/128, bf16 scales, TRITON backend |
| `moe_w4a16_decode` | `moe_decode` (mode `w4` / `w4_lut16` / `w4_lut16_h128`) | Arch-gated uint4 streaming expert decode/verify up to `STRIX_MOE_W4_DECODE_MAX_TOKENS` (128); `w4_lut16` uses register-only `v_perm_b32` nibble decode (`kSc16`), and `w4_lut16_h128` fuses `H128` rotation at `T == 1` (`!x_prerotated`) | group 128 (`<= 48` tok Flash-Next K 2560/640), group 64 (`<= 64` tok Agent-Venus-125B K 2560/640), group 32 (`<= 64` tok Flash-Next K 2560/640, `TB <= 2` cap on w13), group 16/32/64/128 (`<= 128` Qwen4 / Qwen3.6 K 2048/512; `w4_lut16` / `w4_lut16_h128` at group 16/32), group 32 (`<= 48` tok LFM2.5 K 2048/1536), group 32 `gelu_tanh` (`1` tok Gemma-4 26B K 2816/704); `STRIX_MOE_W4_DECODE_TB` |
| `moe_u8_w8a16` | `moe_gemm_u8_w8a16`, `moe_decode` (mode `u8_w8a16`), `moe_u8_w8a16_plan`, `moe_u8_w8a16_run` | Native HIP W8A16 path for compressed-tensors excess-128 uint8 MoE experts (`TritonWNA16Experts` 8-bit layers such as LFM2.5 & Agent-Venus GSQ promoted layers): `moe_decode` (`<= 16` tokens, `STRIX_DISABLE=moe_u8_w8a16_decode` disables decode only) and V2 live-row-skipping `moe_gemm_u8_w8a16` (`> 16` tokens) with fused SiLU/GELU-tanh epilogue | uint8 excess-128 `[E,N,K]`, bf16 group scales (group 16/32/64/128), bf16 activations, `N % 128 == 0`, `K % 16 == 0` (decode) / `K % 64 == 0` (GEMM); `STRIX_DISABLE=moe_u8_w8a16` / `moe_u8_w8a16_decode` |
| `hadamard128` | `hadamard128` | Orthogonal 128-pt Walsh-Hadamard transform on bf16 expert activations when `strix_expert_hadamard=128` (W4A16 & W8A8 MoE) | contiguous 2D bf16, `D % 128 == 0`, 8B aligned |
| `moe_w4a8` | `moe_gemm_w4a8` + `moe_act_quant_i8` | Arch-gated W4A8 expert prefill from 1024 tokens | uint4 group 128, `K % 128 == 0`, `STRIX_MOE_W4A8_BLOCK` (default `64x256`) |
| `moe_w4a8_pair` | `moe_w4a8_pair` | 3-launch fused W4A8 prefill expert pair (opt-out when `moe_w4a8` on) | `64x256` block, H/inter `% 256 == 0` |
| `moe_w8a8_prefill` | `moe_act_quant_tok_i8`, `moe_gemm_w8a8` | Int8 expert prefill from `STRIX_MOE_W8A8_PREFILL_MIN_TOKENS` (128) | int8 `[E,N,K]`, fp32 channel scales, `K % 64 == 0`, `N % 128 == 0` |
| `moe_w8a8_pair` | `moe_w8a8_pair` | **Opt-in** (`STRIX_ENABLE=moe_w8a8_pair`) 2-launch fused W8A8 prefill pair | int8 per-channel, `STRIX_MOE_W8A8_BLOCK` |
| `moe_w8a8_decode` | `moe_w8a8_decode` | Int8 expert decode/verify (`<= STRIX_MOE_W8A8_DECODE_MAX_TOKENS`, 16) with fused activation quant | int8 `[E,N,K]`, `K in {512,1024,2048}`, `N % 128 == 0` |
| `moe_i8_w8a16` | `moe_decode` (`i8_w8a16`), `moe_gemm_i8_w8a16` | **Opt-in** (`STRIX_MOE_INT8_W8A16=1`) bf16-activation W8A16 path over compressed-tensors int8 experts | int8 `[E,N,K]`, per-channel scales, bf16 activations, `N % 128 == 0` |
| `moe_mixed_w4w8` | `moe_decode` + `moe_gemm_w4a16*` / `moe_w8a8_*` | Per-projection mixed W4A16 (`w13`) + W8A8 (`w2`) MoE path (`python/strix_vllm/moe_mixed.py`) | `w13` symmetric group uint4, `w2` per-channel int8 |
| `mistral5` | `amd/__init__.py`, `amd/sparse_mqa.py`, `amd/mxfp4_routed_experts.py` (`python/strix_vllm/models/mistral5/ops.py`) | Mistral Large 5 (NemoChonk) on gfx1151: accepts gfx1151 in the fork's device check, in the sparse MQA backend's capability `(11, 5)` and in `SparseMQAImpl`'s constructor (the gate is restored right after it), and lets `MistralMxfp4TritonExperts` select | gfx1151 only; `STRIX_DISABLE=mxfp4_moe` keeps its Triton experts |
| `mxfp4_moe` | `mxfp4_moe_gemm`, `mxfp4_moe_gemv` (`<= 32` tok) | NemoChonk-Nano-95B-A7B routed MXFP4 experts: non-gated `w1` with fused `clamped_relu2` (`act_type=1`, `v <= 0` early-exit, branchless `exp2f`/`rcpf` `tanh` exact in BF16 for `v >= 0.05`, PR #75400) and `w2` with routed weights, over `moe_align_block_size` (GEMM: vectorized `v_perm_b32` FP4 LUT decode, `block_m=64` narrow-N `64x64 2x2` tile for `w2` `N <= 1024`, `block_m=128` 16-wave no-K-stagger tile for `T >= 3072`, contiguous `sorted_io` intermediate buffer for `T >= 256`) or `topk_ids` (GEMV: LDS-only expert deduplication, up to 8 tokens/expert on single-chunk `sub8` `w1` and 4 tokens/expert on `16 KiB` LDS `kChunk=2048` warp-staggered `full16k` `w2`, `STRIX_MX4_MOE_DEDUP=0` disables); installed by the `mistral5` family hook for `fused_mxfp4_experts` (`python/strix_vllm/models/mistral5/ops.py`), other geometries keep the fork's Triton experts | e2m1 + e8m0 block-32 scales, bf16 acts, `K % 64 == 0` (GEMV `K % 32`), `N % 16 == 0`, packed rows 16 B aligned |
| `moe_fp8` | `moe_gemm_fp8_raw` (`moe_gemm_fp8` if `moe_fp8_raw` off) | `TritonExperts` FP8 MoE without input quantization (W8A16); sets `VLLM_ROCM_USE_AITER_MOE=0` when AITER enabled | e4m3, 128x128 block or channel scales, `N % 128 == 0` |
| `moe_fp8_decode` | `moe_decode` (mode `fp8_raw` / stream) | FP8 raw expert decode/verify (`<= STRIX_MOE_FP8_DECODE_MAX_TOKENS`, default 8, max 16); `STRIX_MOE_FP8_STREAM=0` disables streaming | both GEMMs raw; block (`K % 128 == 0`) or channel scales (`<= 2` tok `K=2048` silu / `<= 4` `K=512`) |
| `gdn_chunk` | `gdn_chunk_fwd_k128_v128_c64_bf16` | `ChunkGatedDeltaRule` GDN prefill; `gdn_inplace_out` writes `core_attn_out` in place | head 128, bf16, no in-kernel L2 norm |
| `gdn_prefill_ckpt` | `gdn_chunk_fwd_ckpt_k128_v128_c64_bf16` | GDN chunk prefill with internal 64-token prefix-cache checkpoints | head 128, bf16, chunk 64 |
| `gdn_conv` | `gdn_causal_conv1d_w4_bf16`, `gdn_post_conv_bf16` | `causal_conv1d_fn` + `fused_post_conv_prep`; also `gdn_conv_post_fused` combines both in one launch | width 4, bf16, heads 128, L2 norm on |
| `gdn_conv_update` | `causal_conv1d_update_bf16` | Wave32 causal conv1d decode/verify update across Qwen GDN and Raon-1-mini RDA layers, supporting varlen (`query_start_loc`) per-request draft widths for `enable_adaptive_verification` | width 4, bf16, varlen `query_start_loc` / `num_accepted_tokens`; `STRIX_DISABLE=gdn_conv_update` |
| `mamba_conv` | `gdn_causal_conv1d_w4_bf16`, `causal_conv1d_update_bf16` | Cascade Mamba2 width-4 causal convolution for prefill and decode/verify | BF16 activations and transposed `[lines, dim, state]` conv state, aligned rows; `STRIX_DISABLE=mamba_conv` restores Triton |
| `mamba_ssd` | `mamba_chunk_cumsum`, `mamba_chunk_state`, `mamba_chunk_scan`, `mamba_state_passing`, `mamba_bmm`, `mamba_selective_scan_update` | Cascade Mamba2 chunk dt/cumsum, intra-chunk state GEMM, causal chunk scan, inter-chunk state recurrence, batched BMM, and single-token SSM decode update | BF16/FP32 `dt`, FP32 SSD state, tied-head scalars, strided indices and unit hdim/dstate strides; chunk scan is limited to `chunk_size,dstate <= 128` with no `z` gate; `STRIX_DISABLE=mamba_ssd` restores Triton |
| `gdn_decode` | `gdn_decode_bf16` | Non-speculative 1-token GDN decode (`fused_recurrent_gated_delta_rule_packed_decode`) | K=V=128, bf16, fp32/bf16/fp16 state, optional in-kernel Q/K L2 norm |
| `gdn_mtp` | `gdn_decode_mtp_bf16` | Qwen GDN fused speculative decode without ReplaySSM up to `STRIX_GDN_MTP_HIP_MAX_HEADS` (1024 blocks), including varlen (`query_start_loc`) adaptive verification | K=V=128, `<= 16` tok/req (varlen or uniform), `STRIX_GDN_MTP_CHUNKS`, `STRIX_GDN_MTP_NT` |
| `gdn_recoverssm` | `gdn_recoverssm_verify_bf16` | ReplaySSM GDN verify step (`<= 8` tok/req), including varlen (`query_start_loc`) adaptive verification | head 128, bf16 q/k/v, fp32/bf16 state |
| `gdn_recoverssm_commit` | `gdn_recoverssm_commit` | Single-launch-per-group ReplaySSM state commit with varlen (`query_start_loc`) adaptive verification support | head 128, window/history `<= 8` |
| `gdp_decode` | `gdp_decode_bf16`, `gdp_decode_fused_gates_bf16` | Mistral 5 / NemoChonk-Nano `MistralGDPAttention` decode (`gated_delta_net_decode` and fused `_decode`): a token's U Householder updates in one pass with 2-way V-split (32 V rows per CTA, 2x CTAs to fill 40 CUs at B=1), inline `gdp_gates` softplus/sigmoid in the staging waves, and zero-copy `out=` write; `gdp.causal_conv1d_update` routes to `causal_conv1d_update_bf16` (installed by the `mistral5` family hook in `python/strix_vllm/models/mistral5/ops.py`) | K=128, V=64, U in 1..3, bf16 q/k/v, fp32/bf16/fp16 gates, fp32/bf16 state; `STRIX_DISABLE=gdn_conv` keeps Triton conv |
| `gdp_prefill` | `gdn_chunk_fwd_k128_v64_c64_bf16` | Mistral 5 / NemoChonk-Nano `MistralGDPAttention` prefill (`gated_delta_net_prefill`): fallback expanded-step 64-token chunked scan (U >= 1) in place of the fork's Triton chunked kernel, fla's l2 norm of q / k in kernel; `gdp.causal_conv1d_fn` also takes the `gdn_conv` wrapper (installed by the `mistral5` family hook in `python/strix_vllm/models/mistral5/ops.py`) | K=128, V=64, U >= 1, bf16 q/k/v, fp32 `g`/`beta`, fp32/bf16 state, `hv % hk == 0`; `STRIX_DISABLE=gdp_prefill` keeps its Triton prefill, `gdn_conv` its causal conv |
| `gdp_prefill_u2` | `gdp_chunk_fwd_u2_k128_v64_c64_bf16` | Native U=2 Gated DeltaProduct chunked prefill (32 real tokens/chunk, 64 flat steps): eliminates `T -> 2T` expansion and `o[1::2]` slice copy, halves Q L2-norm and Q@K/Q@S/P@Vn WMMAs | K=128, V=64, U=2, bf16 q/k/v, fp32 `g`/`beta` (`stride(2)==1, stride(1)==2`), fp32/bf16 state; `STRIX_DISABLE=gdp_prefill_u2` reverts to expanded `gdp_prefill` |
| `gdp_prefill_u3` | `gdp_chunk_fwd_u3_k128_v64_c48_bf16` | Native U=3 Gated DeltaProduct chunked prefill (NemoChonk-Nano `num_householder=3`; 16 real tokens/chunk, 48 flat steps; balanced 8-wave `scan` moving `QS`/`O_last` onto idle `tt==3` waves + unrolled `t=0..48` with 0 VGPR spills): eliminates `T -> 3T` expansion and `o[2::3]` slice copy, cuts Q/P/O WMMAs to 1/3 (~45% faster vs expanded; balanced scan cuts `scan` 21.5% / -23 ms @ 8k across 32 layers) | K=128, V=64, U=3, bf16 q/k/v, fp32 `g`/`beta` (`stride(2)==1, stride(1)==3`), fp32/bf16 state; `STRIX_DISABLE=gdp_prefill_u3` reverts to expanded `gdp_prefill` |
| `gdp_gates` | `gdp_gates` | Mistral 5 / NemoChonk-Nano `MistralGDPAttention._gates`: the fp32 log decay (`-exp(A_log) * softplus(decay + dt_bias)`, clamped up to the layer's `decay_lower_bound`) and the Householder sigmoid strengths taken from the packed gate logits, one thread per (token, v head) in place of the fork's chain of elementwise ATen kernels | `gate_logits` `[T, HV + HV*H]` bf16/fp16/fp32 with `stride(-1) == 1` and any row stride, `A_log` / `dt_bias` fp32/bf16/fp16 |
| `mistral5_gate` | `bf16_gemv_f32` | Keeps Mistral 5 / NemoChonk-Nano `mlp.gate` weights in native BF16 when lossless (`== bf16.float()`) and computes FP32 router logits via wave32 `v_dot2_f32_bf16` GEMV (`M <= 16`, `kRows=8`, `kChunk=1536` for `M <= 4`) and exact BF16-WMMA FP32-output prefill kernel (`M > 16`, `K % 64 == 0`, M-panel swizzle & K-stagger, ~31.8 TF @ 8k; falls back to `at::mm(..., out_dtype=fp32)` for unaligned shapes) | BF16 `[N, K]`, `K % 8 == 0`, 16B aligned |
| `mistral5_routing` | `mistral5_sigmoid_routing` | Wave32 Mistral 5 / NemoChonk sigmoid-bias MoE routing (`sigmoid_bias_routing`) replacing `torch.argsort(..., stable=True)` and ATen chain; uses `triton_sigmoid`, packed `uint64_t` tie-break keys, and 4-warp per-token kernel on `T <= 32, E > 128` | `E <= 512`, `top_k <= 16`, fp32/bf16/fp16 logits |
| `moe_topk_sum` | `moe_topk_sum_bf16`, `moe_topk_sum_rmsnorm_bf16` | Fused fp32-accumulated top-k slot reduction for routed MoE outputs (`down.view(T, K, H).sum(1, fp32).to(bf16)`), with optional fused RMSNorm (`moe_topk_sum_rmsnorm_bf16`, 1 block/token, fp32/bf16 weights); also skips redundant `(ids >= 0)` weight masking on `mxfp4_moe_gemv` path | contiguous bf16, `H % 8 == 0`, 16B aligned; `STRIX_DISABLE=moe_topk_sum` reverts |
| `rms_norm_gated` (g64) | `gdn_gated_rmsnorm_g64_bf16` | Wave32 grouped gated RMSNorm (`group_size=64`) for Mistral 5 / NemoChonk `RMSNormGated(1536, silu)`, accepting strided `z` directly from packed `wqkv_gate` (zero copy) | bf16 `[T, D]`, `D % 64 == 0`, bf16/fp32 weights, `norm_before_gate` True/False, silu/sigmoid, 16B aligned |
| `mamba_gated_rmsnorm` | `mamba_gated_rmsnorm_bf16` | Wave32 grouped gated RMSNorm (`group_size` 256/512/1024) for Mamba2 `Mixer2RMSNormGated` (silu, `norm_before_gate=False`), accepting strided `gate` directly from packed `in_proj` (zero copy, zero LDS) | bf16 `[T, D]`, `group_size` in `{256, 512, 1024}`, `D % group_size == 0`, bf16/fp32 weights, 16B aligned |
| `rht2` | `rht2_bf16` | Fused 2-pass randomized block-128 Walsh-Hadamard transform (`s1 -> H128 -> block transpose -> s2 -> H128` in FP32 LDS) crushing channel outliers & ReLU² DC spikes before NPU per-row INT8 quantization | contiguous 2D bf16, `128 <= D <= 8192`, `D % 128 == 0`, 8B aligned |
| `wide_residual` | `wide_residual_read_norm_bf16`, `wide_residual_write_bf16`, `wide_residual_write_read_norm_bf16`, `wide_residual_write_read2_norm_bf16` | Wave32 Mistral 5 wide-residual readout+RMSNorm, write (with 1-wave zero-LDS `T < 64` path), fused write+read_norm (optional `update2` added in registers), and dual-readout write+read2_norm (`normed` + MoE `shortcut` in one pass, 1 LDS barrier); `mistral5/ops.py` hooks `WideResidualReadout.read_normed`, intra-layer `Mistral5DecoderLayer.forward`, and cross-layer `Mistral5Model.forward` (Dynamo `fullgraph=True` safe), and `mistral5/npu.py` runs the same fusion inside its eager NPU prefill loop | `1 <= S <= 8`, `D % 8 == 0`, bf16 contiguous 16B aligned; `STRIX_DISABLE=wide_residual` reverts |
| `clamped_relu2` | `clamped_relu2_bf16` | Wave32 fused Mistral 5 clamped ReLU^2 activation (`v <= 0` early-exit, branchless `exp2f`/`rcpf` `tanh` exact in BF16 for `v >= 0.05`, optional `round_clamp`); hooked on `mlp.clamped_relu2` and `moe.clamped_relu2` by `mistral5/ops.py` | contiguous bf16, `clamp_scale > 0`, `uint4` with scalar tail; `STRIX_DISABLE=clamped_relu2` reverts |
| `fp8_mqa_logits` | `fp8_mqa_logits` | Mistral 5 / NemoChonk sparse-indexer FP8 MQA logits (`rocm_fp8_mqa_logits`, DeepGEMM's `fp8_mqa_logits` contract): `out[m, n] = -inf` outside `[cu_seqlen_ks[m], cu_seqlen_ke[m])`, the weighted head sum of `relu(q[m, h] . k[n] * k_scale[n])` inside it, over the block-flat e4m3 indexer K cache with per-key fp32 scales; `D == 128, M >= 16, N >= 16` uses `128x128 4x2` WMMA (`BK=32`, coalesced `float4` stores via aliased `32x128 s_out`, -28% to -32% vs `64x64` at `32k–131k`), other `D % 16 == 0, M >= 16, N >= 16` uses `64x64 4x2` WMMA (installed by `python/strix_vllm/models/mistral5/ops.py`) | e4m3 q/k, fp32 per-key `k_scale` (`[N]` / `[N, 1]`), fp32 weights, int32 `cu_seqlen_ks`/`ke`, `D % 8 == 0`, any `M`/`N`/`H` |
| `fp8_paged_mqa_logits` | `fp8_paged_mqa_logits` | Mistral 5 / NemoChonk sparse-indexer paged FP8 MQA logits for decode and MTP verify (`rocm_fp8_paged_mqa_logits` when `block_size % 64 == 0`), replacing Triton's `_fp8_paged_mqa_logits_decode_kernel`; wave-ballot nonzero-head compaction, grouped `next_n<=4` queries, 8 lanes/key `uint4` loads, VGPR Q on `next_n=1, D=128, na<=4`, coalesced LDS output stores (installed by `mistral5` family hook) | e4m3 q `[B, NEXT_N, H, D]`, uint8/e4m3 block-flat NORMAL `kv_cache`, `block_size % 64 == 0`, `1 <= H <= 256`, `D % 4 == 0`; `STRIX_DISABLE=fp8_paged_mqa_logits` keeps Triton |
| `sparse_mqa_draft_meta` | `MistralSparseMQABackend` | Marks `SparseMQAMetadataBuilder.supports_draft_decode_metadata_update = True` with no-op `update_draft_decode_metadata` (metadata holds only persistent/in-place tensors), unlocking vLLM's `_run_fused_multi_step_decode` for MTP | `mistral5` family hook; `STRIX_DISABLE=sparse_mqa_draft_meta` reverts |
| `sparse_mqa_fp8` | `sparse_mqa_fp8` | Mistral 5 / NemoChonk sparse MQA decode/prefill on the `fp8_ds_mla` KV cache (`triton_sparse_mqa_fp8_fwd`): each query row attends its own top-k selected rows with direct `e4m3 -> fp16` (`wmma_f16`, 10-bit mantissa) and exact 256× `s_vs` rescale; 2-wave 16-head kernel for `heads <= 16` (splitting head_dim 256 with `v_permlanex16`, padded `s_vt` pitch `PV=24`, single-step prefetch) and 4-wave 32-head shared-KV kernel (`sparse_mqa_fp8_h32_kernel`, 2-barrier V-overlapped) for `heads > 16`; `sparse_mqa_fp8_merge_kernel` combines split-k partials; `max_logits`/`lse` base-e, lse `+inf` on empty selection (installed by `python/strix_vllm/models/mistral5/ops.py`) | bf16 q `[tokens, heads, 256]`, uint8 flat KV `[rows, 1, 528]`, int32 `indices` `[tokens, 1, topk]`, `num_splits` in {1, 2, 4, 8, 16}, 16-byte aligned KV rows / heads; `STRIX_DISABLE=sparse_mqa_fp8` keeps the fork's Triton kernel |
| `short_conv` | `short_conv_bf16` | LFM2 `ShortConv.forward_cuda` (B*x, conv, state update, C*y, vstack), supporting varlen (`query_start_loc`) per-request draft widths for `enable_adaptive_verification` | width 2..4, `dim % 8 == 0`, bf16, varlen `query_start_loc` |
| `gemm_rows` | hipBLASLt (1024-row slices) | `rocm_unquantized_gemm` for bf16 linears with `K >= 16384`, sliced the same way inside `linear_fp8` / `linear_mxfp4` / `linear_wna16`'s dequantize GEMM and `dense_w8`'s bf16 prefill | bf16 dense linears past 1024 rows |
| `attn_prefill` | `attn_prefill_bf16` | `TRITON_ATTN` prefill, verify, and DFlash attention across bf16, `int8_per_token_head`, and opt-in `k8v4_per_token_head` (`V4` asymmetric group-64 uint4 V path); `STRIX_ATTN_MID=split\|prefill\|off` | head 64/128/256/512 (incl. GQA-4 `(256, 4)`, `(512, 4)`), bf16/int8/k8v4 KV (uncovered/multimodal `mm_prefix` k8v4 falls back to active-block dequant + Triton), `STRIX_ATTN_MID_SPLITS` |
| `kv_write` | `kv_cache_write_i8`, `kv_cache_write_k8v4` | `int8_per_token_head` (`kv_cache_write_i8`) and opt-in asymmetric `k8v4_per_token_head` (`kv_cache_write_k8v4`: symmetric int8 K + asymmetric group-64 uint4 V with fp16 scale/zero) KV cache writes across target and draft | head 64/128/256/512, bf16 K/V; opt-in via `--kv-cache-dtype=k8v4_per_token_head` |
| `attn_verify_fill` | `attn_prefill_bf16` (split-KV table) | Per-geometry single-seq verify split/tile schedule (`VERIFY_TABLE`) | non-window geometries; `STRIX_VERIFY_SPLITS`, `_TILES`, `_SPLIT_KEYS` |
| `attn_rows` | `attn_rows_q8` | Causal multi-row decode/verify on `int8_per_token_head` and `k8v4_per_token_head` (`V4`) KV (ahead of `attn_decode` / `attn_verify_fill`) | head 512 GQA 8 (`1..8q`), head 256 GQA 8 (`2..8q`), head 256 GQA 6 (`2..5q`), head 128 GQA 16 (`2q`) |
| `attn_decode` | `attn_decode_bf16` + vendored `unified_attention` | Pure-decode `TRITON_ATTN` (plus fork Triton fallback for uncovered shapes), supporting bf16, `int8_per_token_head`, and `k8v4_per_token_head` (`V4`) KV | head 64/128/256/512 (incl. GQA-4 `(128, 4)`, `(256, 4)`, `(512, 4)`), bf16, int8, or k8v4 KV |
| `w8a16` | `w8a16_skinny_gemm`, `w8a16_stream_gemm`, `w8a16_dequant` + hipBLASLt | `MPLinearKernel` W8A16 linears: lossless 16-bit activations across all batch sizes (`<= 8` skinny, `9..64` stream with `w8a16_stream_plan.h` split guard, prefill / group 32 via single-pass `w8a16_dequant` + hipBLASLt); `STRIX_DISABLE=w8a16_stream` disables stream, `STRIX_ENABLE=w8a16_w8a8` opts into legacy int8-activation `w8a8_wmma_gemm` | uint8b128, group 32/128/channel, `K % 128 == 0`, `STRIX_W8A16_STREAM_MIN` |
| `w8a8` | `w8a8_wmma_gemm` | `TritonInt8LinearKernel` W8A8 int8 linears | per-channel int8, `K % 128 == 0` |
| `w8a8_decode` | `w8a16_skinny_gemm` (1-8), `w8a16_stream_gemm` (9-32/64) | Arch-gated decode/verify for W8A8 linears with bf16 activations + row re-layout | `w8a8`, `K % 64 == 0`, Qwen3.8-Flash-Next & Qwen4 |
| `w4a16` | `w4a16_skinny_gemm`, `w4a16_stream_gemm`, `w4a8_wmma_gemm`, `w4a16_wmma_gemm` | `RDNAHybridW4A16LinearKernel` symmetric int4 decode & prefill | uint4b8, group 32/128, `K % 128 == 0` |
| `w4a16_stream` | `w4a16_stream_gemm` | Streaming WMMA for 8-64 rows (`9..64` at g32/g64) without activation quant | needs `w4a16`, `K % 256 == 0`, `N >= 2048` |
| `fractional_q4` | `fq4_w4a16_skinny_gemm`, `fq4_w4a16_stream_gemm`, `fq4_w4a8_wmma_gemm`, `fq4_dequant` + hipBLASLt | `FractionalQ4LinearMethod` / `linear_fq4` (Muse-Glimmer-1.5 INT4, `(q + offset) * scale` with `group_size=256`); pads `K/2 % 1024 == 0` (`o_proj`) row stride by `+128 B` to avoid MALL aliasing; `fq4_w4a8_wmma_gemm` dispatches `64x64_4w` (`M<=64, K>=16384`), `64x128_m2` (`M<=64` or `129..192`), and `128x128` (`65..128` or `M>192`) | uint8 packed + fp16 scale/offset, `K % 256 == 0`; `STRIX_FQ4_SKINNY_MAX` (5), `STRIX_FQ4_STREAM_MAX` (48), `STRIX_FQ4_DEQUANT_MIN_M` (2048; `o_proj` `6656x4096` stays on `fq4_w4a8_wmma_gemm`), `STRIX_FQ4_PREFILL=w4a8\|w4a16` |
| `fp8` | `fp8_skinny_gemm`, `fp8_wmma_gemm_raw`, `fp8_wmma_gemm`, `fp8_dequant` + hipBLASLt | Block/channel FP8 linear; `fp8_channel` disables the per-channel sub-path, `fp8_raw` only `fp8_wmma_gemm_raw` (`fp8_skinny_gemm` stages and dots bf16 activations natively) | e4m3, 128x128 block or channel scales |
| `mxfp4` | `mxfp4_gemv` (`<= 8`), `mxfp4_wmma_gemm` | `EmulationMxfp4LinearKernel` (Quark MXFP4) | fp4 + e8m0 scales, bf16 acts, `K % 128 == 0`; `mxfp4_gemv` compile switches `STRIX_MX4_GEMV_ROWS` (16), `_NT` (1), `_STAGGER` (1); `mxfp4_wmma_gemm` uses vectorized `v_perm_b32` FP4 LUT decode (`decode_fp4x8_lut`; `mxfp4_dequant` keeps `mxfp4_pair`), `load_frag_v2`, occupancy attr, and M-panel swizzle; `linear_mxfp4` uses local `mxfp4_linear_use_dequant` (`K <= 2048 -> M >= 512`; `K == 4096` or `K >= 8192 ->` fused WMMA; else `M >= 4096`) |
| `mxfp8` | `mxfp8_gemv` (`<= 8`), `mxfp8_wmma_gemm`, `mxfp8_dequant` + hipBLASLt | `StrixMxfp8LinearKernel` (`python/strix_vllm/mxfp8.py`, first in `_POSSIBLE_MXFP8_KERNELS[ROCM]`): MXFP8 dense W8A16 linears (`linear_mxfp8`, NemoChonk-Nano, Mistral Large 5; no native ROCm kernel upstream), keeping the e4m3 bytes and e8m0 scales instead of the emulation's bf16 copy; `mxfp8_gemv` adds 16-lane (`K <= 1536`) and 8-lane (`K <= 768`) sub-warp kernels for short K; `mxfp8_wmma_gemm` uses `16x64` (`N >= 4096`) / `16x32` (`N < 4096`) with streaming non-temporal weight loads (`load_w16<true>`) and cached scales for `M <= 16` (cached weights for `M > 16`); `mxfp8_use_dequant` routes prefill shapes to `mxfp8_dequant` + hipBLASLt (`M >= 256` for `N*K <= 5M`, `M >= 2048` for `K <= 3072`, `M >= 4096` for `K > 3072`) | e4m3 + e8m0 block-32 scales, bf16 acts, `K % 32 == 0` (fused tiles `K % 128 == 0`); `mxfp8_gemv` compile switches `STRIX_MX8_GEMV_ROWS` (default 16), `_NT` (1), `_PREFETCH2` (0), `_STAGGER` (1, immune to 4 KiB row-stride DRAM bank camping) |
| `mistral5_overlay` | `lut16_gemv`, `lut16_stream_gemm`, `lut16_wmma_gemm`, `lut16_dequant`, `w5_gemv`, `w5_wmma_gemm`, `w5_stream_gemm`, `w5_dequant`, `linear_w8a16` | Auto-loaded baked `strix_overlay.safetensors` (standalone checkpoints declaring `"strix_overlay"` in `params.json`) or explicit `STRIX_MISTRAL5_OVERLAY` (`lut16g32`, `w5g32` split 4+1 bit-packed, `w4g32`, `w8g32` repacked to `w8g128` at load when `K % 128 == 0`, `norm`), plus optional Depth-5 MTP (`STRIX_MISTRAL5_MTP_OVERLAY`, `STRIX_MISTRAL5_MTP_NORM_SCALE`, recomputing fresh MXFP8 `qscale_weight`) overlays over NemoChonk-Nano-95B (`python/strix_vllm/models/mistral5/overlay.py`, local path or `hf://<org>/<repo>/<file>` via `overlay_io.py`) | TP=1; `lut16g32`/`w5g32`: `K % 32 == 0` (fused WMMA `K % 128 == 0`, stream `K % 256 == 0`), bf16 scales; `STRIX_OVERLAY_DIR` (`/models/overlays`), `STRIX_LUT16_STREAM_MIN` (4), `STRIX_W5_GEMV_MAX` (5), `STRIX_DISABLE=lut16_stream`, `STRIX_ENABLE=w5_stream` |
| `qwen4_mtp_overlay` | `Qwen4ExpMTP.load_weights` | Load-time Depth-5 distilled MTP drafter overlay (`STRIX_QWEN4_MTP_OVERLAY`, local path or `hf://<org>/<repo>/<file>`) over Qwen4-35B-A3B checkpoints (`python/strix_vllm/models/qwen4/overlay.py`; `qwen4-35b-{gsq,strix-w4,strix-w8,strix-mix}` and all four `agent-venus-*` checkpoints bake Depth-5 MTP directly into their shards) | TP=1, dense BF16 MTP weights; `STRIX_OVERLAY_DIR` (`/models/overlays`) |
| `muse_overlay` | `lut16_*`, `w5_*`, `linear_w8a16`, fused `hadamard128=True` norms/silu/gate-mul | Auto-loaded baked `strix_overlay.safetensors` (standalone checkpoints declaring `"strix_overlay"` in `config.json`) or explicit `STRIX_MUSE_OVERLAY` (`local` or `hf://<org>/<repo>/<file>`) over Muse-Glimmer-1.5-30B, keeping vision encoder and DFlash2 draft untouched (`python/strix_vllm/models/muse_glimmer/overlay.py`); on `_strix_hadamard128=True` overlays, fuses all 4 `hadamard128` sites into `gemma_rmsnorm_bf16`, `fused_sigmoid_gate_mul_bf16`, and `flint_silu_and_mul_bf16` inside `MuseGlimmerDecoderLayer` decode/verify CUDA graphs (`apply_prerotated`) | TP=1, same formats as `mistral5_overlay`; `STRIX_OVERLAY_DIR` (`/models/overlays`) |
| `qwen3_5_overlay` | `lut16_*`, `w5_*`, `linear_w8a16`, fused `hadamard128=True` norms/silu/gate-mul | Auto-loaded baked `strix_overlay.safetensors` or explicit `STRIX_QWEN35_OVERLAY` over Qwen3.5 / Qwen3.8-27B / MiniCPM-V-4.7 dense layers, keeping vision encoder, routed MoE, and drafters untouched (`python/strix_vllm/models/qwen3_5/overlay.py`); on dense `_strix_hadamard128=True` overlays, fuses `hadamard128=True` into `gemma_rmsnorm_bf16` (with pre-rotated BF16 `in_proj_ba`), `fused_sigmoid_gate_mul_bf16`, and `flint_silu_and_mul_bf16` inside `Qwen3_5DecoderLayer` decode/verify CUDA graphs (`apply_prerotated`) | TP=1, same formats as `mistral5_overlay`; `STRIX_OVERLAY_DIR` (`/models/overlays`) |
| `qsa_rows` | `qsa_union_attn_bf16`, `qsa_rows_attn_bf16` | Qwen4Exp QSA prefill (`STRIX_QSA_UNION_MAX_TOKENS`, `STRIX_QSA_MIN_ROWS`) | head 256, GQA 8/12; **opt-in** `STRIX_ENABLE=qsa_union_batch` (`STRIX_QSA_UNION_REQ_ROWS`) |
| `qsa_decode` | `qsa_decode_fp8` | Qwen4Exp QSA fp8 decode/verify below 1024 rows | head 256, GQA 8/12, unit-scale fp8 cache |
| `qsa_decode_i8` | `qsa_decode_i8` | Qwen4Exp QSA `int8_per_token_head` sparse paged decode/verify below 1024 rows | head 256, GQA 8/12, int8 KV with per-token-head fp32 K/V scales; `STRIX_DISABLE=qsa_decode_i8` falls back to fork Triton |
| `qsa_decode_k8v4` | `qsa_decode_k8v4` | Qwen4Exp QSA asymmetric `k8v4_per_token_head` sparse paged decode/verify below 1024 rows (`+18.1–20.4%` KV token capacity on QSA models vs `int8`, `-50%` V bandwidth) | head 256, GQA 8/12, int8 K + group-64 uint4 V with packed fp16 `(scale, zero)` metadata; opt-in `KV_CACHE_DTYPE=k8v4_per_token_head` |
| `qsa_indexer` | `qsa_indexer_bf16` | QSA `qsa_mqa_paged` scores for single-request prefill `>= 128` rows | 4 indexer heads, head 128, bf16 |
| `qsa_expand_indices` | `qsa_expand_indices` | HIP compressed-block index expansion in QSA | Qwen4Exp QSA sparse attention |
| `qsa_prepare` | `qsa_prepare_bf16` | Fused QSA QK-norm, RoPE/MRoPE, KV-scatter (bf16, `fp8`, `int8_per_token_head`, and `k8v4_per_token_head` quantization + scale/meta writes), and indexer prep | Qwen4Exp QSA attention |
| `qsa_gate_mul` | `fused_sigmoid_gate_mul_bf16` | Fused QSA post-attention sigmoid-gate multiply | Qwen4Exp QSA attention |
| `hc_up_gate_mix` | `hc_up_gate_mix_bf16` | Qwen4Exp hyper-connection up projection fused with `hc_gate_mix` | `hc_count=4`, bf16, `K % 64 == 0`, `>= 512` rows |
| `hc_combine_norm` | `hc_combine_norm_bf16` | Qwen4Exp stream combine + norm (delegates to fork `hc._hc_combine_norm` when HIP off) | bf16, `hc_count` 1..8, `hc_dim` 8..8192 (`% 8 == 0`) |
| `hc_combine_norm_inj` | `hc_combine_norm_inj_bf16` | Fuses 4-row injection dot product into `hc_combine_norm` so down GEMM skips injection rows | `hc_count=4`, per-stream norm, bf16 |
| `hc_ops` | `hc_silu_bf16`, `hc_gate_mix_bf16`, `hc_combine_bf16`, `grouped_gemma_rmsnorm_bf16` | Remaining Qwen4Exp HC ops (also toggleable by individual kernel name) | bf16, `hc_count` 1..8, 16B aligned |
| `hc_dec_mix` | `hc_dec_mix` | Fused 2/3-launch `combine_and_mix` at decode/verify (`<= 8` rows) on `dense_w8` | `hc_count=4`, per-stream norm, Flash-Next & Qwen4 |
| `hc_prefill_mix` | `hc_prefill_mix_bf16` | **Opt-in** (`STRIX_ENABLE=hc_prefill_mix` or `hc_prefill_mix_all`): 3-kernel prefill HC fusion | `>= STRIX_HC_PF_MIN_ROWS` (512); off by default (chain with `hc_combine_norm_inj` is faster) |
| `dense_w8` | `w8a16_skinny_gemm` | Arch-gated int8 decode copies (`<= 5`, or `6..8` past 8M elements); load check once per geometry (`STRIX_DENSE_W8_CHECK=all` checks every layer); `STRIX_DENSE_W8_DROP_BF16=1` frees owned bf16 weights (including cache-aliasing non-contiguous `o_proj`/`down_proj` Parameters) after load validation and routes prefill through lossless `w8a16_dequant` + hipBLASLt | bf16 2D weights, `K % 16 == 0`, vision excluded; `STRIX_DENSE_W8_DROP_BF16=1` |
| `dense_w8_verify` | `w8a16_stream_gemm` on `dense_w8` copies | Arch-gated `9..64`-row verify GEMMs (Qwen3.8-Flash-Next, Qwen4, Qwen3.6, MiniCPM-V-4.7, Gemma-4, LFM2.5, Flint, Inkling 2 Mini, Raon-1-mini, Mistral 5) | needs `dense_w8`; `STRIX_DENSE_W8_STREAM_MIN` |
| `dense_kmajor` | hipBLASLt (K-major view) | Re-lays `2048 x 512` `dense_w8` weights (Qwen4 shared `down_proj`) K-major for prefill | bf16 `2048 x 512` with `dense_w8` copy |
| `draft_head` | FP8 copy, `w4a16_*` shortlist, or MTP draft head (`lm_head_w2`/`w4`/`w8`) | Draft-shared LM head as private FP8 copy, DFlash2/Gemma4 int4 shortlist (`STRIX_DRAFT_HEAD_W4`, `STRIX_DRAFT_HEAD_W4_K`), or MTP reduced-vocab / independent quant (`STRIX_DRAFT_HEAD_VOCAB`, `STRIX_DRAFT_HEAD_QUANT=w4\|w4rescore[:K]\|w8\|w2\|w2rescore[:K]\|bf16`, local argmax); supports `w4w8rescore` targets by reusing target `(w_q4, w_s4)` zero-copy and rescoring top-K from `(w_q8, w_s8)` | bf16 (or `w4w8rescore` uint8) LM head, `K % 128 == 0` (`% 64` for `w2`) |
| `draft_moe_quant` | `moe_wna16` (`W4A16-G32`) / `moe_int8` (`W8A16`) | **Opt-in** (`STRIX_DRAFT_MOE_QUANT=w4\|w8`): online load-time quantization of unquantized BF16 MoE layers inside MTP drafters (e.g. Qwen4 `mtp.layers.0` freeing `1.1 GiB`, Agent-Venus-125B freeing `3.45 GiB` in `w4`) | unquantized BF16 3D MoE inside draft model, `N % 64 == 0`, `K % 64 == 0` |
| `hybrid_adaptive` | none (`hybrid_adaptive.py`) | **Opt-in** (`STRIX_ENABLE=hybrid_adaptive` or `STRIX_HYBRID_ADAPTIVE=1` / `key=val` list): batch-uniform adaptive speculative verification width for hybrid `UNIFORM_BATCH` models, with startup FULL `(B, q)` graph profiling, zero-host-sync `AsyncStepTimer` online calibration, and `AsyncConfidenceBridge` | FULL CUDA graph capture; `STRIX_DISABLE=hybrid_adaptive` wins |
| `suffix_cascade` | `suffix_cascade_propose`, `suffix_corpus_ingest`, `suffix_observe`, `suffix_cascade_sync_logits` | **Opt-in** (`STRIX_SUFFIX_CASCADE=[f][e]min_match[/min_valid[/neural]]`): zero-host-sync wave32 HIP GPU suffix matcher (ballot early-exit local scan + cross-request corpus ring & SuffixDecoding vote, `7–11 µs/step` up to 131k ctx) cascaded ahead of any `DraftModelSpeculator` (MTP, DFlash/DFlash2, DSpark, EAGLE); `e` enables tail-extension hybrid (keeps neural `0..K_neural-1`, extends `K_neural..W-1` via `history + neural`), with default zero-sync dynamic-width hysteresis (`K_neural ↔ W` FULL CUDA graphs, `f` for fixed width) and exact one-hot `draft_logits` sync | `max_depth <= 32`, `W <= 64`, `STRIX_SUFFIX_CORPUS_TOKENS` (default `262144`), `STRIX_DISABLE=suffix_cascade` |
| `draft_head_skip_rescore` | `lm_head_w4` / `lm_head_w8` | **Opt-in** (`STRIX_ENABLE=draft_head_skip_rescore`): skips bf16 rescoring on `EagleSpeculator` / `MTPSpeculator` / `MultiModuleMTPSpeculator` draft steps that share a target `rescore` / `w4rescore` head (target still verifies with full rescore; off by default because unrescored int4 drafts slightly lower `accept_len`) | needs `draft_head` and `lm_head_w8` |
| `lm_head_w8` | `w8a16_*` / `w8a8_*` / `w4a16_*` / `w2a16_*` | **Opt-in** `STRIX_LM_HEAD_W8` (`replace128\|replace64\|rescore\|w4rescore\|w4w8rescore\|w2rescore`); `STRIX_LM_HEAD_FREE_BF16=1` upgrades `w4rescore` to `w4w8rescore` | `ParallelLMHead`, `K % 128 == 0`; `STRIX_LM_HEAD_W4_MAX_ROWS` (default 16, up to 64 on `K % 256 == 0` via `w4a16_stream_gemm`) |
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
| `raon1_moe_w4_hip` | `raon_moe_w4_decode` | Streaming decode GEMVs for compressed-tensors W4A16-g32 experts (packed int32 `[E,N,K/8]`, bf16 scales, factored-scale exact nibble decode, SiTU epilogue; on by default with `raon1_shared_stream` aux-stream overlap, `STRIX_DISABLE=raon1_moe_w4_hip` keeps the fork Triton path; w13/w2 `tb in {1, 2, 4, 8}`, row-major layout) | CT experts (`num_bits=4, g=32`), w13 `K=2560`, w2 `K=1088`, `topk <= 8` |
| `raon1_moe_w8_hip` | `raon_moe_w8_decode` | Streaming decode GEMVs for per-layer promoted compressed-tensors W8A16 (`uint8b128`, `g=32/64/128`) experts (packed int32 `[E,N,K/4]`, bf16 scales, factored-scale exact int8 decode, SiTU epilogue; on by default with `raon1_shared_stream` aux-stream overlap, `STRIX_DISABLE=raon1_moe_w8_hip` keeps the fork `ct_w8a16_grouped_gemm` path; w13/w2 `tb in {1, 2, 4}`) | CT experts (`num_bits=8, g in {32,64,128}`), w13 `K=2560`, w2 `K=1088`, `topk <= 8` |
| `raon1_ct_prefill_hip` | `raon_situ_glu_interleaved` + `raon_combine_bf16` (identity=False) | CT prefill (`> 64` tokens) fallback: fork tiled layout / router / Triton W4A16 GEMMs, but the SiTU-GLU bit-for-bit the fork's eager fp32 chain on HIP and the weighted combine on the HIP combine; on by default, `STRIX_DISABLE=raon1_ct_prefill_hip` keeps the fork's eager pointwise chain | CT experts, `> 64` tokens |
| `raon1_ct_prefill_wmma` | `moe_gemm_w4a16` ×2 + `raon_situ_glu_interleaved` + `raon_combine_bf16` (identity=True) | CT prefill (`> 64` tokens) default: fork eager router + vLLM `moe_align_block_size` layout + grouped WMMA W4A16 GEMMs (w13 `top_k=6`, w2 `top_k=1`; packed int32 viewed as uint8 `[E,N,K/2]`, bf16 group-32 scales) + bit-exact HIP SiTU + HIP combine (GEMMs write C at `c[sid]`, original token-slot order); padding tokens get zero router weights. On by default, `STRIX_DISABLE=raon1_ct_prefill_wmma` falls back to `raon1_ct_prefill_hip` | CT experts, `> 64` tokens |
| `raon1_moe_ktile` | `models/raon1/moe_layout.py` | In-place `128x64` K-tile-major repacking for routed MXFP8 experts | all expert paths on plugin + `strix::raon_moe_ktile` |
| `raon1_moe_sweep` | `raon_moe_decode` | Persistent-grid sweep MoE (`raon_route_bf16`, `raon_moe_sweep` x2, `raon_combine_bf16`); `STRIX_RAON_SWEEP_K13` | `raon1_moe_ktile` + `32..256` experts, `<= 64` tokens |
| `raon1_shared_stream` | shared expert on aux stream | Runs shared expert on vLLM's aux stream concurrently with `raon1_moe_sweep`, `raon1_moe_w4_hip`, or `raon1_moe_w8_hip` | needs `raon1_moe_sweep`, `raon1_moe_w4_hip`, or `raon1_moe_w8_hip` |
| `raon1_verify_grouped` | `raon_moe_sweep` | **Opt-in** (`STRIX_ENABLE=raon1_verify_grouped`): 16-slot w13 passes for `> 8` verify tokens | needs `raon1_moe_sweep` |
| `raon1_route_hip` | `raon_route_bf16` | Bit-exact HIP router for `raon1_route` | 32..256 experts, `H % 16 == 0`, fp32 bias |
| `raon1_combine_hip` | `raon_combine_bf16` | Bit-exact HIP weighted combine + shared + steering add | bf16 or fp32 steering |
| `raon1_rda_hip` | `raon_rda_value_scale`, `raon_rda_scale_v` | Bit-exact HIP RDA value gate & scale | head dim `% 8 == 0` |
| `mhc` | `mhc_pre_bf16`, `mhc_post_pre_bf16`, `mhc_post_bf16` | Fused 4-stream `RaonMHC` residual + cross-layer selector (`STRIX_MHC_SPLIT=1` splits prefill) | 4 streams, bf16, `H % 256 == 0 <= 4096` |
| `raon1_rda_vscale` | `raon_rda_value_scale`, `raon_rda_scale_v` | HIP RDA write-gate value scale & V scaling (fork fallback when off) | bf16, head dim `% 8 == 0` |
| `raon1_kda_decode` | `kda_decode_bf16`, `kda_decode_1tok_kernel` | Single-launch RDA decode/verify recurrence with fused `w_raw` write-gate scaling (dedicated 1-token `kda_decode_1tok_kernel` for non-spec decode) | head 128, bf16, fp32/bf16 state, `<= 8` pos/req |
| `mla_prefill` | `mla_prefill_bf16` | Fused MLA prefill (Q/K 192, V 128) | bf16, 16B aligned |
| `mla_decode` | `mla_decode_bf16` | Split-KV MLA decode/verify (`Raon1MiniMLA`, 512+64 latent) | bf16 or `int8_per_token_head` cache (`584` B/tok), `block % 16 == 0` |
| `kda_chunk` | `kda_chunk_fwd_k128_v128_c64_bf16` | 2-launch RDA chunk prefill (`STRIX_KDA_SCAN=1` selects LDS scan) with fused `v_scale` | head 128, bf16, L2 norm in kernel |
| `npu` | XDNA2 NPU chains (`csrc/npu`) | Prefill input projections on NPU (`STRIX_NPU_MAX_UTIL=0.82`); see [NPU prefill](#npu-prefill) | usable `/dev/accel/accel0`, `--gpu-memory-utilization <= 0.82` |
| `npu_epilogue_fused` | `npu_chain_epilogue_fused` | Combines multi-destination/multi-half NPU chain epilogues per bank (optional `clamp_scale > 0` fuses `clamped_relu2`) | needs `npu`, `<= 16` tiles, `<= 4` chunks/tile |
| `startup` | none (`startup.py`) | Startup plan cache, skipped encoder profile when KV fixed, GPU dtype conversion, low-concurrency CUDA graph trimming (`STRIX_TRIM_CUDAGRAPHS=0` disables), multimodal warmup gc + malloc_trim, `PYTHONPYCACHEPREFIX=/cache/pycache` | disabled for A/B (`STRIX_PREFETCH=0` disables prefetch) |

**Runtime checks & compile cache:** Most switches gate class registration in
Python (`strix_vllm.disabled`), while C++ dispatchers (`csrc/dispatch/common.h`
`env::disabled` / `env::enabled`) check `moe_w4a8`, `moe_w4a16_decode`,
`moe_u8_w8a16`, `moe_u8_w8a16_decode`, `w4a16_stream`, `w8a16_stream`,
`w8a16_w8a8`, `inkling2_moe_*`, `inkling2_loop_*`, and `moe_w8a8_pair` /
`moe_w4a8_pair`. `STRIX_VLLM_CACHE_KEY` hashes graph-relevant
`STRIX_*` env vars, plugin + `strix` Python sources, and `_C.buildid` into
vLLM's compile key so flag flips never replay stale graphs, while excluding
startup-only files (`startup.py`, `prefetch.py`) and runtime-only `STRIX_*`
switches (`STRIX_PREFETCH`, `STRIX_MIN_AVAIL_GB`, `STRIX_MIN_GPU_FREE_GB`,
`STRIX_NPU_DIAG`, `STRIX_DENSE_W8_CHECK`, `STRIX_TRIM_CUDAGRAPHS`) so
edits or toggles do not invalidate compiled graphs. The key follows the model
plugins in use: `models/<family>/` counts only for the families the loaded
checkpoint and its draft name, so editing one model's ops leaves the other
models' compile caches valid. `models/__init__.py` and the shared modules always
count, and `STRIX_EAGER_PLUGINS` keeps every family in the key.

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
| `w4w8rescore` | 128 (int4 + int8) | freed | Int4 shortlist + fp32 top-K rescore from group-128 int8 copy (also via `STRIX_LM_HEAD_W8=w4rescore` + `STRIX_LM_HEAD_FREE_BF16=1`); frees target bf16 `lm_head` and stays compatible with DFlash2 & MTP `draft_head` |
| `w2rescore` | 64 (int2 asym) | kept | Same exact rescore on asymmetric int2 copy (`w2a16_skinny_gemm` for `M=1..4`, cache-line `w2a16_wmma16_k512_kernel` for `M=5..16`, `252 MB` at `262144x3072`, `-39%` vs int4); keeps bf16 |

Past 4 rows (`rescore`) and at all row counts (`w4rescore`), `lm_head_rescore_select`
(dispatched to the wave32 two-stage streaming HIP kernel `lm_head_rescore_select_hip`
for `stride(1) == 1`, `k <= 128`, `bf16`/`fp16`/`fp32`) + `lm_head_rescore_apply`
break ties deterministically toward the lower index in fixed fp32 sum order,
keeping outputs bit-reproducible inside CUDA graphs.

## NPU prefill

Automatic when `/dev/accel/accel0` is readable/writable, memlock is unlimited,
and `--gpu-memory-utilization <= STRIX_NPU_MAX_UTIL` (`0.82`). `STRIX_DISABLE=npu`
turns it off; `STRIX_ENABLE=npu` forces past the memlock/utilization checks
(Docker setup: [docker.md#npu-prefill](docker.md#npu-prefill)). Driver/open or
timeout failures (`STRIX_NPU_WATCHDOG_MS`, default 1000) log
`libstrix: npu prefill off: <reason>` and stay on GPU.

| model (`module`) | triggers at | NPU sites (`K`) | notes |
| --- | --- | --- | --- |
| Qwen4-35B-A3B (`models/qwen4/banks3_npu.py`, `models/qwen4/unsplit_npu.py`) | `>= 2048` tok | GDN/QSA `in_proj`, `shared` + async `shared_down` (`K=512`), `out_proj` (+ `STRIX_NPU_INDEXER=1`) (`K=2048`) | Default `STRIX_NPU_QWEN4_MODE=auto` (`banks3` 4-bank pipeline with disjoint `shared_down` bank on `side_stream`, unsplit hybrid fast-path for PLE layers and sub-4096 steps, `STRIX_NPU_SHARED_DOWN=1` default) and `rht2_bf16` rotation (`STRIX_NPU_QWEN4_HADAMARD=2` default, auto-defaults to `1` shared H128 on baked `_strix_hadamard128` checkpoints, `0` = off, reusable in-place `rot_buf`); `shift=7..9` per-layer (`shared_down=7`, `2.55 GiB` pinned); works on bf16, FP8, Strix-W8, Strix-Mixed16, Strix-W4-G16, Strix-Mix-H128, and compressed-tensors W4A16/W8A16; optional grouped-MoE `w13` offload via `STRIX_ENABLE=npu_moe` |
| Mistral 5 / NemoChonk-Nano (`models/mistral5/npu.py`) | `>= 1024` tok (`mlp_down`, `o_proj >= 4096`) | GDN `wqkv_gate` (`[0, 16800)`), `shared_experts.w1` + 2-chunk `shared_down` (`shared_experts.w2`, `3072+1024` zero-pad), dense `mlp.w1` + 4-chunk row-split `mlp_down` (`mlp.w2`), Sparse MQA `qkv_proj` + 2-chunk `o_proj` (`3072+1024` zero-pad, `STRIX_NPU_MISTRAL5_OPROJ_COLS=1200`), MoE `routed_expert_down_proj` (`K=3072`, `STRIX_NPU_MISTRAL5=in_proj,shared,shared_down,mlp,mlp_down,qkv,o_proj,down`) | Auto-enabled (`GPU_UTIL <= 0.82`); `priority=-1` `side_stream` for `down`, `shared_both`, `mlp_down`, and `o_proj`; BF16/MXFP8/MXFP4 and GSQ overlays (`lut16`, `w5`, `w8g32`, `w8g128`) streamed per layer; single-dequant zero-copy `dequant + torch.mm(..., out=...)` on GPU splits (`w5`/`w8` included); overlaps `w_decay_beta` and `moe.gate` inside `in_proj`/`qkv` windows; `3.34 GiB` pinned (native `K=1024` tails, optional `STRIX_NPU_MISTRAL5_SD_HADAMARD=2` `rht2_bf16`); `STRIX_NPU_SIZES=544,1024,2048,4096,4608` (quantized) / `544,896,1792,3584` (BF16), 3 banks, fused multi-bank epilogue (incl. `clamped_relu2` on `mlp`/`shared`), eager wide-residual |
| Muse-Glimmer-1.5-30B (`models/muse_glimmer/npu.py`) | `>= 1024` tok (`gate_up`/`down`/`o_proj >= 1536`, `qkv >= 4096`) | Pipelined `qkv_proj` (`STRIX_NPU_QKV_COLS=1200`, `>= 4096` tok), `output_gate_proj` (`3600` cols on 39 sliding layers / `4096` cols on 13 full-attn layers, overlapped w/ GPU `qkv` + attn), `o_proj` column-split (`STRIX_NPU_OPROJ_COLS=2400`, `2x2048` zero-pad), `gate_up_proj` column-split (`[0, 15600)` NPU + `[15600, 39936)` GPU, `STRIX_NPU_GATEUP_COLS=15600`, `STRIX_NPU_GATEUP_CHUNK_K=0`, staged 2+1 epilogue at `>= 4096` tok), and `down_proj` column-split (`[0, 2400)` NPU in 3 waves of 3 chunks interleaved with 3 `K=6656` GPU `mm`/`addmm` chunks, `STRIX_NPU_DOWN_COLS=2400`, `STRIX_NPU_DOWN_MIN_TOKENS=1536`; `down`/`o_proj`/`qkv` auto-enabled on `fq4` INT4, compressed-tensors W4A16/W8A16, and GSQ overlays, opt-in on BF16 via `STRIX_NPU_MUSE=gate_up,out_gate,down,o_proj,qkv`) | Auto-enabled (`GPU_UTIL <= 0.82`; skips Muse-Glimmer 1.0 FP8); `priority=-1` `side_stream`; zero-padding Multi-`K` (`K=6656 -> 2304+2304+2048`, `K_oproj=4096 -> 2x2048`, `K_down=19968 -> 8x2304+1536`), `banks=3`, zero-copy strided `npu_chain_pack_a`, single `npu_chain_epilogue_fused` launch per wave; `hadamard128` rotation (`STRIX_NPU_MUSE_HADAMARD=1` default, `2` = `rht2_bf16`, `0` = off; fuses `hadamard128=True` into `gemma_rmsnorm_bf16`, `fused_sigmoid_gate_mul_bf16`, and `flint_silu_and_mul_bf16` on `_strix_hadamard128` overlays for zero standalone rotation calls); BF16, `fractional_q4` INT4, compressed-tensors W4A16/W8A16, and GSQ overlays streamed per layer; `10.29 GiB` pinned w/ all 5 sites, per-layer auto shifts; leaves `@support_torch_compile` decode/verify graphs untouched |
| Qwen3.8-Flash-Next (`models/qwen4/banks3_npu.py`, `models/qwen4/unsplit_npu.py`) | `>= 2048` tok | GDN/QSA `in_proj`, `shared` + async `shared_down` (`K=640`, bank 4), 3-chunk `out_proj`/`o_proj` (`K=6144 -> 2560+2560+1024` native zero-pad), + `indexer` (`K=2560`) | Default `STRIX_NPU_QWEN4_MODE=auto` (`banks3` 5-bank pipeline with unsplit hybrid fast-path for PLE layers and sub-4096 steps; fused 3-chunk `assemble_q35_into`, `STRIX_NPU_QWEN4_HADAMARD=2` `rht2_bf16` default and `1` shared H128 on baked H128 overlays, `4.60 GiB` pinned); `STRIX_NPU_QWEN4_MODE=banks` selects legacy 2-bank `in_proj`-only loop (`models/qwen4/npu.py`) |
| Qwen3.6-35B-A3B & MiniCPM-V-4.7-35B-A3B (`models/qwen3_5/banks3_npu.py`) | `>= 2048` tok (`banks3` 2-bank `>= 4096`, unsplit `>= 2048`) | All 40 layers: 30 GDN `in_proj_qkvz`+`ba` + 10 full-attn `qkv_proj`, 40 `shared_expert.gate_up_proj` + async `shared_down` (`K=512`), 40 2-chunk `out_proj`/`o_proj` (`K=4096 = 2x2048`) (`K=2048`) | Default `STRIX_NPU_QWEN35_MODE=auto` (`banks3` 4-bank pipeline with disjoint `shared_down` bank on `side_stream`, Step 3 `out_proj_1` reorder behind `MoE_0`, `STRIX_NPU_QWEN35_HADAMARD=1` `hadamard128` default [`2` = `rht2_bf16`, `0` = off], reusable `rot_buf`); works on BF16, FP8, W8A8, W8A16, W4A16; `STRIX_NPU_QWEN35_MODE=banks` selects legacy GDN-only path; optional grouped-MoE `w13` offload via `STRIX_ENABLE=npu_moe` |
| Qwen3.8-27B (`models/qwen3_5/npu.py`, `models/qwen3_5/overlay.py`) | `>= 1536` tok (MLP/out split) / `>= 4096` tok (2-bank `in_proj`) | 47 GDN `in_proj_qkvz`+`ba`, 16 full-attn `qkv_proj`, 64 column-split `mlp.gate_up_proj` (`STRIX_NPU_GATEUP_COLS=14400`, `K=5120 = 2x2560`), 64 column-split `mlp.down_proj` (`STRIX_NPU_QWEN35_DOWN_COLS=2400`, `6x2560+2048` zero-pad, `STRIX_NPU_QWEN35_DOWN_MIN_TOKENS=1536`), and 64 column-split `out_proj`/`o_proj` (`STRIX_NPU_QWEN35_OUT_COLS=2400`, `2x2560+1024` zero-pad, active on unsplit steps; `priority=-1` `side_stream`) | `STRIX_NPU_QWEN35_DENSE_MLP=auto` enables all 4 sites automatically on quantized checkpoints (`GSQ-W4A16`, `FP8`, and GSQ overlays `lut16g32`/`w5g32`/`w8g32`/`w8g128`; `13.73 GiB` pinned, `keep-alive 2000 ms`) and keeps BF16 (`4.87 GiB` pinned, GDN `in_proj` only) opt-in via `STRIX_NPU_QWEN35_DENSE_MLP=1`; `STRIX_NPU_QWEN35_HADAMARD` auto-defaults to `1` (shared zero-rotation H128) on baked `_strix_hadamard128` checkpoints (with `qwen3_5/overlay.py` fusing `hadamard128=True` into `gemma_rmsnorm_bf16`, `fused_sigmoid_gate_mul_bf16`, and `flint_silu_and_mul_bf16` for both NPU prefill and decode/DFlash2 CUDA graphs); 1-shot GPU `gate_up` tail (`STRIX_NPU_QWEN35_GU_CHUNK=0` default); optional `STRIX_NPU_QWEN35_DOWN_HADAMARD` / `STRIX_NPU_QWEN35_OPROJ_HADAMARD` / `STRIX_NPU_QWEN35_OUT_IN_2BANK` / `STRIX_NPU_QWEN35_UNSPLIT_IN_SPLIT` |
| Gemma-4 / Nemotron-3.5-Bolt-E4B (`models/gemma4/npu.py`, `models/gemma4/overlay.py`) | `>= 1024` tok (`>= 1536` split sites) | Column-split `mlp.gate_up_proj` + `mlp.down_proj` (`Bolt-E4B` `K=2560`, `9600`/`1200` cols, `1.99 GiB` pinned; `gemma-4-31B` `K=2688`, `16800`/`2400` cols, `8.49 GiB` BF16; quantized `gemma-4-31B` also adds `qkv_proj` `6000` cols + `o_proj` `2400` cols at zero-pad `2x2048`/`4x2048`, `11.57 GiB` pinned; `gemma-4-26B` `K=2816` `mlp.gate_up` + `mlp.down` at native `K=2176` hidden behind routed MoE, `1.71 GiB`) | Auto-enabled on `Bolt-E4B`, `gemma-4-31B`, and `gemma-4-26B` (`GPU_UTIL <= 0.82`); `priority=-1` `side_stream`, fused `_C` `flint_rms_norm_bf16` / `gelu_tanh_and_mul_bf16` (with fused `hadamard128=True` on `_strix_hadamard128` overlays for both NPU prefill and decode/DFlash CUDA graphs), and `rht2_bf16` rotation (`STRIX_NPU_GEMMA4_HADAMARD=2` default, auto-defaults to `1` shared H128 on baked H128 checkpoints with selective `rht2_bf16` on `o_proj` via `STRIX_NPU_GEMMA4_OPROJ_HADAMARD=2`); supports BF16, FP8, compressed-tensors W4A16/W8A16, and GSQ overlays (`lut16g32`, `w5g32`, `w8g128`) |
| Raon-1-mini (`models/raon1/npu.py`) | `>= 1024` tok | RDA `in_proj`, shared `gate_up`, opt-in L0 dense `mlp` (`STRIX_NPU_RAON=in_proj,shared`) and opt-in 2-chunk `o_proj` (`STRIX_NPU_RAON_OPROJ=1`, `2x2560`, `+0.43 GiB` pinned) | Auto-enabled (`GPU_UTIL <= 0.82`); `hadamard128` rotation (`STRIX_NPU_RAON_HADAMARD=1` default, `2` = `rht2_bf16`, `0` = off; `side_stream(priority=-1)`); `STRIX_NPU_RAON_FREE_PANELS=1` (default) frees temporary CT `.npu_panel` BF16 tensors (`2.02 GiB` VRAM) immediately after `open()` (`=0` keeps legacy panels for A/B); `STRIX_NPU_KEEPALIVE_MS` |
| Flint (`models/flint/npu.py`) | `>= 1024` tok | 49L `qkv_proj`, 2L dense `mlp.gate_up_proj`, 47L `shared_expert` `gate_up_proj` + native `K=1024` `down_proj`, opt-in 2-chunk `o_proj` (`K=2048`, `STRIX_NPU_FLINT=qkv,shared,shared_down,mlp`, `1.34 GiB` pinned; `+o_proj` `1.79 GiB`) | Auto-enabled (`GPU_UTIL <= 0.82`); `banks=3`, `priority=-1` `side_stream`, `rht2_bf16` rotation (`STRIX_NPU_FLINT_HADAMARD=2` default), preserves DFlash2 `aux_hidden_state_layers` |
| Inkling 2 Mini (`models/inkling2/npu.py`) | `>= 1024` tok (`wo_ud >= 3072`, 3-bank `qkv_sep >= 4096`) | Row-split `qkvr`, `qkv_sep` (1-chain `q_side` at `< 4096`, 3-bank equal-row `q_side`/`k`/`v` at `>= 4096`), and `wo_ud` (`K=2304/3072`, `STRIX_NPU_INKLING2=qkvr,qkv_sep,wo_ud`, `1.19 GiB` pinned) | Auto-enabled (`GPU_UTIL <= 0.82`, 10/10 NPU families auto-on); exact zero-pad 5-bucket schedule (`STRIX_NPU_SIZES=512,1536,2432,2944,3200`), `priority=-1` `side_stream`, `STRIX_NPU_INKLING2_HADAMARD=0` default (`0` C16 saturations), patches both `Inkling2Model` and `Inkling2LoopModel` |
| Nemotron-Labs-Cascade-3-30B-A3B (`models/cascade/npu.py`) | `>= 1024` tok | Mamba2 `in_proj` (23L, row-split), MoE `shared_experts` `up_proj` + 2-chunk `down_proj` (`2688+1024` native zero-pad, 23L, overlapped on `priority=-1` `side_stream` behind GPU routed MoE), Attention `qkv_proj` (6L, row-split) (`STRIX_NPU_CASCADE=in_proj,shared,shared_down,qkv`) | Auto-enabled (`GPU_UTIL <= 0.82`); native Multi-`K` (`K=2688` + `1024` tail, `banks=3`, single context, zero context switches), fused 2-pass randomized Hadamard `rht2_bf16` rotation (`STRIX_NPU_HADAMARD=2` default, `1` = `hadamard128`, `0` = off) to crush ~48x activation outliers and ReLU² DC spikes, direct `_C` `fused_add_rms_norm` + `mamba_gated_rmsnorm_bf16`, `1.67 GiB` pinned; leaves `@support_torch_compile` decode graphs untouched |
| LFM2.5-24B-A2B (`models/lfm2/npu.py`) | `>= 1024` tok (`banks3` 2-bank `>= 4096`, unsplit `>= 1024`) | All 40 layers at native `K=2048`: 30 ShortConv `in_proj` + 10 Attention `qkv_proj`/`out_proj`, plus L0–L1 dense `feed_forward.w13` col-split (`12000` of `23552` cols) | Auto-enabled (`GPU_UTIL <= 0.82`); 3-bank `banks3` (`STRIX_NPU_LFM2_SC_SWAP=1` default hides `ShortConv` Bank 1 `in_proj` behind `MoE_0` for `0.4 ms` total stall, skipping unused ShortConv `out_proj` panels), hybrid unsplit row-split (`STRIX_NPU_LFM2_ROW_SPLIT=0.375`, `768` rows at 2k), fused HIP `flint_rms_norm_bf16` / `_C.rms_norm` / `_C.rotary_embedding`, `rht2_bf16` (`STRIX_NPU_LFM2_HADAMARD=2` default), `1.39 GiB` pinned, `0` context switches, preserves DSpark `aux_hidden_state_layers` |

- **Numerics & Multi-`K` Runtime:** Exact W8A8 (`csrc/npu/pack.cpp` weights packed
  once into `strix._C`, HIP `npu_chain_pack_a` row-quantized activations, AIE2P
  int32 accumulation across native `K = 512..3200` in steps of 128 on one shared
  all-zero PDI context with 0 hardware context switches and 5,580 B unchanged-`K`
  fast-lean command streams, right-shifted per layer by `STRIX_NPU_SHIFT` [auto
  computes the minimal non-saturating shift per layer, e.g. `7` for `K=512`
  `shared_down` alongside `9` for `K=2048` `in_proj`; `rms:<r>` or `<shape>=<n>`
  overrides; `STRIX_NPU_DIAG` logs per-`(shape, K)` saturation and only bypasses
  fused epilogue while `diag_active()`], HIP `npu_chain_epilogue` /
  `npu_chain_epilogue_fused` rescale to bf16). Verified by
  `bench/kernels/npu_proj.py` and `bench/kernels/npu_proj_qwen35.py`.
- **Runtime switches:** `STRIX_NPU_BUDGET_GB` (optional GiB cap on NPU pinned SHMEM, greedily keeping highest-ROI sites first), `STRIX_NPU_SIZES`, `STRIX_NPU_MIN_TOKENS`, `STRIX_NPU_CASCADE`,
  `STRIX_NPU_HADAMARD`, `STRIX_NPU_MUSE_HADAMARD`, `STRIX_NPU_QWEN4_HADAMARD`,
  `STRIX_NPU_QWEN35_HADAMARD`, `STRIX_NPU_QWEN35_DOWN_HADAMARD`,
  `STRIX_NPU_QWEN35_OPROJ_HADAMARD`, `STRIX_NPU_RAON_HADAMARD`,
  `STRIX_NPU_GEMMA4_HADAMARD`, `STRIX_NPU_GEMMA4_OPROJ_HADAMARD`,
  `STRIX_NPU_FLINT_HADAMARD`, `STRIX_NPU_INKLING2`, `STRIX_NPU_INKLING2_HADAMARD`,
  `STRIX_NPU_INKLING2_MIN_TOKENS`, `STRIX_NPU_INKLING2_WO_MIN_TOKENS`,
  `STRIX_NPU_INKLING2_SEP_KV_MIN_TOKENS`, `STRIX_NPU_MISTRAL5_SD_HADAMARD`,
  `STRIX_NPU_LFM2_HADAMARD`, `STRIX_NPU_LFM2_BANKS3_MIN_TOKENS`,
  `STRIX_NPU_LFM2_ROW_SPLIT`, `STRIX_NPU_LFM2_GU_COLS`, `STRIX_NPU_LFM2_SC_SWAP`,
  `STRIX_NPU_GATEUP_COLS`, `STRIX_NPU_DOWN_COLS`, `STRIX_NPU_OPROJ_COLS`,
  `STRIX_NPU_QKV_COLS`, `STRIX_NPU_QWEN35_DOWN_COLS`, `STRIX_NPU_QWEN35_OUT_COLS`,
  `STRIX_NPU_QWEN35_DOWN_MIN_TOKENS`, `STRIX_NPU_QWEN35_GU_CHUNK`,
  `STRIX_NPU_QWEN35_OUT_IN_2BANK`, `STRIX_NPU_QWEN35_UNSPLIT_IN_SPLIT`,
  `STRIX_NPU_GEMMA4_GU_COLS`, `STRIX_NPU_GEMMA4_DOWN_COLS`,
  `STRIX_NPU_GEMMA4_QKV_COLS`, `STRIX_NPU_GEMMA4_OPROJ_COLS`,
  `STRIX_NPU_MISTRAL5_OPROJ_COLS`, `STRIX_NPU_SHARED_DOWN`, `STRIX_NPU_INDEXER`,
  `STRIX_ENABLE=npu_moe` (`STRIX_NPU_MOE_EXPERTS`, `STRIX_NPU_MOE_MIN_TOKENS`,
  `STRIX_NPU_MOE_MAX_ROW_FRAC`, `STRIX_NPU_MOE_SHIFT`),
  `STRIX_NPU_GPU_ONLY`, `STRIX_NPU_POWER`, `STRIX_NPU_PRIORITY`, `STRIX_NPU_RELAY`,
  `STRIX_NPU_QUEUE`, `STRIX_NPU_KEEPALIVE_MS`, `STRIX_NPU_CHAIN_ELF_DIR`,
  `STRIX_NPU_PROGRAM_DIR`, `STRIX_NPU_PCI`, `STRIX_NPU_STATS` (for
  `bench/model/npu_stats.py`). See [tools/npu/README.md](../tools/npu/README.md)
  for bring-up tools.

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
| W8A16 linear | `linear_w8a16` | `w8a16_skinny_gemm` (`<= 8`), `w8a16_stream_gemm` (`9..64`), `w8a16_dequant` + hipBLASLt (lossless default; `STRIX_ENABLE=w8a16_w8a8` opts into `w8a8_wmma_gemm`) |
| W4A16 linear | `linear_w4a16` | `w4a16_skinny_gemm`, `w4a16_stream_gemm`, `w4a8_wmma_gemm`, `w4a16_wmma_gemm`, `w4a16_dequant` |
| Fractional Q4 linear | `linear_fq4` | `fq4_w4a16_skinny_gemm`, `fq4_w4a16_stream_gemm`, `fq4_w4a8_wmma_gemm`, `fq4_dequant` + hipBLASLt |
| W8A8 linear | `linear_w8a8` | `w8a8_wmma_gemm` (+ `w8a16_skinny_gemm` / `w8a16_stream_gemm` under `w8a8_decode`) |
| MXFP4 linear | `linear_mxfp4` | `mxfp4_gemv`, `mxfp4_wmma_gemm`, `mxfp4_dequant` + hipBLASLt |
| LUT16 linear | `linear_lut16` | `lut16_gemv` (`<= 3`), `lut16_stream_gemm` (`4..64`, `K % 256 == 0`), `lut16_wmma_gemm`, `lut16_dequant` + hipBLASLt |
| W5A16 linear | `linear_w5` | `w5_gemv` (`<= 5`), `w5_wmma_gemm` (`BK=128` for `M<=64`, zero-`v_cvt` bit-trick decode), `w5_stream_gemm` (`STRIX_ENABLE=w5_stream`), `w5_dequant` + hipBLASLt |
| MXFP8 linear | `linear_mxfp8` | `mxfp8_gemv`, `mxfp8_wmma_gemm`, `mxfp8_dequant` + hipBLASLt |
| Dense bf16 / LM head | `dense_w8`, `lm_head_w8*`, `lm_head_w4*`, `lm_head_w2*` | `w8a16_skinny_gemm`, `w8a16_stream_gemm`, `w8a8_wmma_gemm`, `w4a16_*` (`w4rescore`), `w2a16_skinny_gemm` (`w2rescore`) |
| MoE & Inkling loop | `moe_*_plan` / run (incl. `moe_u8_w8a16_plan` / `moe_u8_w8a16_run`), `inkling2_moe`, `inkling2_loop_blend` | `moe_gemm_*` (incl. `moe_gemm_u8_w8a16`), `moe_decode`, `moe_w8a8_*`, `inkling_moe_*`, `inkling_loop_*` (`split`/`blend`/`big`/`pair_rms_norm`/`blend_rms_norm`) |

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
forwarding for DFlash/DSpark drafts, per-draft KV cache pools (avoiding padding
target pages up to draft page sizes), the ROCm/AMD Mistral 5 / NemoChonk
implementation (`vllm/models/mistral/mistral5/amd/`, unified `mistral5` quant
config with MXFP4 dense/MoE + MXFP8), Muse-Glimmer-1.5 support
(`fractional_q4` embeddings, load-time vision `int4_affine`/`int8_symmetric`
dequant, `use_ij_pos_encoding`), varlen FULL CUDA-graph / `enable_adaptive_verification`
support for hybrid GDN (`gdn_attn.py` mixed prefill+spec RecoverSSM `spec_state_slots`),
ShortConv (`short_conv_attn.py`, `mamba_attn.py` persistent `decode_query_start_loc`),
QSA / QSAIndexer (`qwen4_exp/common/qsa*.py`, plus UMA `empty_cache()` between
eager `tail_sizes` in `profile_adaptive_verification`), and `PIECEWISE` breakable
CUDA graphs (`config/vllm.py`, `adaptive_verification.py`, `cudagraph_utils.py`,
`model_runner.py` for disk-PLE `Flash-Next`), `qwen3_dflash.py` `_reads_raw_weights`
empty-placeholder guard for opt-in `STRIX_DENSE_W8_DROP_BF16=1`, native `int8_per_token_head`
and opt-in `k8v4_per_token_head` QSA KV cache (`qwen4_exp/amd/qsa.py`, `ops/qsa.py`,
`ops/qsa_prepare.py`), and asymmetric `k8v4_per_token_head` `TRITON_ATTN` KV cache support
(`config/cache.py`, `utils/torch_utils.py`, `kv_cache_interface.py`, `triton_attn.py`,
`worker/utils.py`).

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

## v1 abliteration overlays

Set `STRIX_ABLITERATION_OVERLAY` to a local safetensors file or an `hf://` URI
to enable the single-direction post-layer projection. The overlay manifest uses
`strix_ablate_v1`, `K=1`, a FP32 unit-normalized `layer.{index}.r` vector per
layer, and per-layer alphas in `[0,1]`. `positive_only` copies rows with a
non-positive dot product unchanged; `norm_preserving` uses the runtime's
degenerate-row guard. The residual streams must be contiguous BF16 (Mistral5
FP32 residual mode is rejected). `STRIX_DISABLE=abliteration` restores the stock
path. Set it before process startup; changing, unsetting, or disabling an
already validated overlay is rejected rather than mixing old layer bindings
with a new compile-cache identity.

`bench/model/calibrate_abliteration.py` extracts directions from harmless and
refusal prompts, sweeps layer windows and alphas on held-out data, and writes a
validated overlay. Run it with `--help` for the prompt formats and evaluation
options; use the guarded host script or the appropriate container for model
calibration.

## Adding a kernel

1. Profile first ([Profiling an architecture](#profiling-an-architecture)) and pick the top gap.
2. Write `csrc/<family>/<name>.hip` for `gfx1151` wave32, CUDA-graph capture safe (zero CPU syncs), rejecting invalid shapes/alignments.
3. Bind in `csrc/torch_ops.cpp`, add C++ Meta fake in `csrc/dispatch/meta_ops.cpp` (+ `tests/test_meta_ops.py`), and register constraints in `csrc/registry/kernels.py`.
4. Wire C++ dispatch (`csrc/dispatch/`) or Python hook (`python/strix_vllm/`, checking `disabled()` and gating arch-specific numerics in `ARCH_GATED`).
5. Add unit/GPU parity tests (`tests/`), microbench (`bench/kernels/`), and a row in [Turning kernels on and off](#turning-kernels-on-and-off).
