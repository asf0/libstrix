# Kernels and the vLLM plugin

## Turning kernels on and off

Installing the package registers the `vllm.general_plugins` entry point
`strix`. It activates only on ROCm + gfx1151 and logs a single line when it
does. `STRIX_DISABLE=all`, or a comma-separated list of the names below, keeps
vLLM's own kernels for A/B runs. Two things register whatever `STRIX_DISABLE`
says, because a model cannot load or run without them: the `dgpp_mixed`
quantization config (Flint FP8's checkpoint format) and the Triton kernels of
GDN RecoverSSM (`--use-replayssm`, `python/strix_vllm/gdn_recoverssm.py`),
which the strix-vllm fork calls through its `register_gdn_recoverssm` seam.
Inkling 2 Mini's NVFP4 experts have no kernel outside the plugin:
`STRIX_DISABLE=all` (or `inkling2_moe`) stops that checkpoint at startup, so
its references are the plugin with the kernel under test turned off.

`dense_w8`, `dense_w8_verify`, `w8a8_decode`, `moe_w4a8` and
`moe_w4a16_decode` change numerics or memory, so they turn on only for the
architectures they were measured on (`dense_w8`: Qwen3.8-Flash-Next,
Qwen4-35B-A3B, Flint, Inkling 2 and Raon-1-mini; `dense_w8_verify`:
Raon-1-mini; `w8a8_decode`: Qwen4-35B-A3B; `moe_w4a8`, `moe_w4a16_decode`:
Qwen3.8-Flash-Next) and log `libstrix: <op> on/off for <arch>` at load.
`STRIX_ENABLE=dense_w8,moe_w4a8` turns them on for another model;
`STRIX_DISABLE` still wins. `moe_w4a16_decode` also has a token cap,
`STRIX_MOE_W4_DECODE_MAX_TOKENS` (16 by default, 0 turns it off). `dense_w8` stops adding int8 copies at
`STRIX_DENSE_W8_MAX_GB` (default 12).

The NPU path (`npu`) runs the input projections of long prefill steps on the
XDNA2 NPU; it is on by itself where the NPU is usable, see
[NPU prefill](#npu-prefill).

| `STRIX_DISABLE` name | kernel | replaces | when |
| --- | --- | --- | --- |
| `rms_norm_gated` | `gdn_gated_rmsnorm_h128_bf16` | `RMSNormGated` (GDN output norm; Raon-1-mini's RDA output norm, sigmoid gate), and the Qwen GDN layers' `_rms_norm_gated_cuda`, the gated norm of prefill and mixed batches once a draft is configured, which FLA's Triton `layer_norm_fwd` runs otherwise (Qwen4-35B-A3B FP8 with its MTP head, FLA / strix: 11.8 / 1.5 ms per layer call at 8k rows; prefill in hot-A/B 2.67 / 2.36 s at 8k, 11.79 / 10.34 s at 32k; served time to first token with the DFlash 2 draft, FLA / strix: Qwen3.6-35B-A3B FP8 2.41 / 2.15 s at 8k and 11.55 / 10.55 s at 32k, Qwen3.8-Flash-Next AWQ 4.89 / 4.51 s and 21.46 / 19.40 s, Qwen3.8-27B FP8 12.74 / 12.19 s and 55.25 / 52.79 s; equal at 2k) | bf16, 128 channels, norm before gate, no bias |
| `moe_pad` | (weight layout) | MoE expert weight storage | bf16: padded row pitch after loading; vLLM's own ROCm padding is undone by #46009. int8 (W8A8) experts with K % 512 == 0: rows padded by 16 bytes as the weights are converted for the TRITON backend (every strix and Triton int8 MoE kernel takes the pitch) |
| `moe_gemm` | `moe_gemm_bf16` | both expert GEMMs in `TritonExperts`, gate-and-mul fused into w13. By default (`STRIX_MOE_STAGE_V2=0` turns it off) the plugin runs the second version of the weight-staging kernels (`moe_gemm_fp8` / `fp8_raw`, `moe_gemm_w4a16`'s per-weight staging) on the 16x64 to 128x128 tiles: no scale load waiting in the K loop, a cheaper e4m3 decode, 16-row fragments holding only padding skipped, the occupancy the LDS allows; bitwise the first version; 2k / 8k prefill in the model +6 to +17 % / +7 to +14 % (gemma-4-26B AWQ and FP8, LFM2.5 FP8, Flint FP8, Qwen3.6 FP8). The V2 `moe_gemm_fp8` / `fp8_raw` kernels also compute each thread's A and W offsets once before the K loop (bitwise). `moe_gemm_bf16` skips 16-row fragments holding only padding, computes A / B offsets once before the K loop and asks for the occupancy the LDS allows; against a kernel without those (same bits), 2k / 8k prefill in the model: LFM2.5-24B-A2B 0.408 -> 0.384 s / 1.35 -> 1.25 s, gemma-4-26B-A4B 0.543 -> 0.524 s / 2.04 -> 2.01 s, Qwen3.6-35B-A3B 8k 2.23 -> 2.20 s. The bf16 tile stays by token count (64x128 up to 1024 tokens, then 128x128) | bf16, no quant/LoRA/bias/EP, SiLU or GELU-tanh |
| `moe_w4a16` | `moe_gemm_w4a16` | both expert GEMMs in `TritonWNA16Experts` (compressed-tensors int4), gate-and-mul fused into w13 | uint4, group 32/64/128, bf16 scales, no zero-point/bias/LoRA/EP; TRITON backend only |
| `moe_w4a16_decode` | `moe_decode` (mode `w4`) | both expert GEMMs of the `moe_w4a16` path for batches of up to `STRIX_MOE_W4_DECODE_MAX_TOKENS` tokens (kernel limit 16), architecture-gated (Qwen3.8-Flash-Next; `STRIX_ENABLE=moe_w4a16_decode` for another model with the same expert shapes); the cap is 16 by default, 0 turns it off. Flash-Next expert block (`bench/kernels/moe_decode.py --model flash-next-w4`, floor 104.3 us at 1 token) against `moe_gemm_w4a16`: 131.5 vs 160.8 us at 1 token, 256.4 vs 285.7 at 2, 462.1 vs 516.0 at 4, 865.7 vs 952.5 at 8, 1562.1 vs 1688.8 at 16. Routed from `topk_ids` as `moe_fp8_decode` (no `moe_align_block_size`; each touched expert's rows read once for all of its tokens; ids outside [0, E) give zero rows). Arithmetic: a lane's 16-byte load is a 32-k slice inside one scale group, decoded to exact (q - 8) bf16 pairs, `v_dot2_f32_bf16` sums the slice per token from 0, and the group scale multiplies the slice sum into the fp32 accumulator: the dequantized-weight GEMM, not bitwise `moe_gemm_w4a16` (whose group-128 path folds s * (sum a(128 + q) - 136 sum a) per group), within bf16 rounding of it. A streaming kernel: a wave owns 16 rows of one expert (w13: 8 gate rows and their up rows) and reads them as one contiguous range, every load 512 contiguous bytes; 9-10 loads in flight per wave from two register buffers refilled as they are consumed (no copies, no drain); the block stages activations and fp32 group scales in LDS, their loads issued before the first weight loads, one barrier; token width 1 at one token, else 2 (`STRIX_MOE_W4_DECODE_TB` caps it: 1, 2, 4; token width 2 is the fastest at 5-16 tokens and within 3 % of width 1 at 2-4). A token's outputs do not depend on the rest of the batch or on the token width | uint4 WNA16, group 128, bf16/fp16 scales with contiguous rows, contiguous weight rows, bf16 activations, SiLU, w13 K = 2560 and w2 K = 640 (the Flash-Next shapes), N % 128 == 0, no zero-point/bias/LoRA/EP; `moe_w4a16` on |
| `moe_w8a8_prefill` | `moe_act_quant_tok_i8`, `moe_gemm_w8a8` | both expert GEMMs in the int8 MoE path (`oracle/int8.py`, `TritonExperts`) for batches of at least `STRIX_MOE_W8A8_PREFILL_MIN_TOKENS` (1024; 0 = off), in the checkpoint's W8A8 arithmetic (2k / 8k prefill 0.487 / 2.16 s against 0.521 / 2.16 s for a W8A16 GEMM with bf16 activations, 0.630 / 2.41 s on Triton): each GEMM's input quantized per token with vLLM's per_token_quant_int8 rule bit for bit (`moe_w8a8_decode`'s), the iu8 WMMA on the int8 weights as stored over `moe_align_block_size` (no per-weight ALU in the K loop), exact int32 sums times the token and channel scales, Triton's bf16 roundings of gate / up and vLLM's silu_and_mul fused into w13, the routing weights on the w2 output; 16-row fragments holding only padding skipped. Tiles 64x128 / 128x128 by mean rows per expert as `moe_gemm` | int8 [E, N, K] experts with one fp32 scale per output channel, dynamic per-token activations, SiLU, no bias/LoRA/EP, K % 64 == 0, N % 128 == 0; TRITON backend only |
| `moe_w8a8_decode` | `moe_w8a8_decode` | both expert GEMMs in the int8 MoE path (`oracle/int8.py`, `TritonExperts`) for batches of <= 16 tokens (decode, MTP / DFlash verify), in the checkpoint's W8A8 arithmetic: int8 activations per token with vLLM's per_token_quant_int8 rule, applied as each kernel stages its rows (the experts class defers the prepare step's input quantization into the w13 kernel; the w2 input is quantized inside the w2 kernel), exact int32 sums on `v_dot4_i32_iu8`, per-channel scales, vLLM's silu_and_mul fused into w13, the routing weights on the w2 output. Routed from `topk_ids` directly (no `moe_align_block_size`): each touched expert is streamed once for all of its tokens, a wave reading 512 contiguous bytes of one weight row per load; any routing is taken (an expert named by more slots than the block's token width runs once per group of that many), and slots whose expert id is outside [0, E) (vLLM's -1 for padding tokens) get zero rows, as Triton's fused_moe does. Larger batches keep Triton, prefill batches take `moe_w8a8_prefill`. `STRIX_MOE_W8A8_DECODE_MAX_TOKENS` lowers the 16-token limit | int8 [E, N, K] experts with one fp32 scale per output channel, dynamic per-token activations, SiLU, no bias/LoRA/EP, K = 512, 1024 or 2048, N % 128 == 0; TRITON backend only |
| `moe_fp8` | `moe_gemm_fp8_raw` (`moe_gemm_fp8` with `STRIX_DISABLE=moe_fp8_raw`) | both expert GEMMs in vLLM's Triton FP8 MoE (`oracle/fp8.py`, `TritonExperts`), gate-and-mul fused into w13; the experts class defers input quantization, so activations stay unrounded (W8A16) instead of being quantized to FP8. The raw kernel widens the e4m3 bytes to fp16 with integer ops, runs the fp16 WMMA and applies the scale to the fp32 accumulator | float8_e4m3fn [E, N, K] with fp32 128x128 block scales [E, N/128, K/128] (K % 128 == 0) or one scale per output channel (K % 64 == 0), no bias/LoRA/EP, N % 128 == 0; TRITON backend only. Expert rows are padded by 16 bytes as the weights are loaded: a K = 2048 pitch streamed w13 at 38 GB/s, 4.5x slower. Serving scripts that export `VLLM_ROCM_USE_AITER=1` also need `VLLM_ROCM_USE_AITER_MOE=0` |
| `moe_fp8_decode` | `moe_decode` (mode `fp8_raw`) | both expert GEMMs of the `moe_fp8` path for batches of up to `STRIX_MOE_FP8_DECODE_MAX_TOKENS` tokens (default 8, kernel limit 16), only where both GEMMs run raw (Qwen3.6-35B-A3B FP8: 145.5 vs 149.9 us at 1 token, 849.1 vs 904.1 at 8, 1,828 vs 1,574 at 16); a bf16-staged GEMM (Flint's w2, both of gemma-4's) and bf16 experts measured slower on this kernel (Flint 123.6 vs 115.3 us at 1 token, gemma-4-26B FP8 440.1 vs 259.6, gemma-4-26B bf16 489.9 vs Triton's 468.4) and keep the GEMM paths. Routed from `topk_ids` like `moe_w8a8_decode` (each touched expert streamed once for all of its tokens, 512 contiguous bytes of one weight row per wave load, any routing, ids outside [0, E) give zero rows), in `moe_gemm_fp8_raw`'s arithmetic: exact fp16 weights, fp16 activations (rounded from bf16 as they are staged), `v_dot2_f32_f16` sums and the scale on fp32 partial sums (per 128-K block, or once per output channel), an fp16 intermediate between the GEMMs and the strix act(g) * up epilogue. A block whose activation rows would pass 60 KiB of LDS (K = 2048 at 16 tokens) takes half the tokens, so an expert named by more of them is streamed twice. With block scales at the Qwen3.6-35B-A3B / Qwen4-35B-A3B shapes (w13 K = 2048 at <= 2 tokens, w2 K = 512 at <= 4) a streaming kernel takes the GEMM, the same arithmetic on `moe_w4a16_decode`'s memory schedule: a wave reads 16 whole weight rows as 512-byte loads, two periods of loads in flight and each refilled as it is consumed, no drain; outputs match the kernel above to fp32 summation order (Qwen4-35B-A3B FP8 experts under a CUDA graph, us per layer, the kernel above / streaming: w13 90.3 / 86.1 at 1 token, 165.7 / 159.2 at 2; w2 49.9 / 46.0 at 1, 166.0 / 159.4 at 4; decode in hot-A/B, no draft, 2k context: 48.26 -> 50.45 tok/s at 1 sequence, 70.08 -> 72.12 at 2, 108.34 -> 110.07 at 4). Served with the DFlash 2 draft at `GPU_UTIL` 0.75, `STRIX_MOE_FP8_STREAM=0` / default, tok/s at 1 and 8 requests, outputs identical on all 8 prompts: Qwen3.6-35B-A3B FP8 87.6 / 94.1 and 237.4 / 234.3, Sage-A1.5 FP8 77.2 / 77.1 and 198.0 / 197.8, MiniCPM-V-4.7 FP8 69.0 / 71.2 and 192.9 / 195.1. `STRIX_MOE_FP8_STREAM=0` keeps the kernel above | float8_e4m3fn experts with fp32 128x128 block scales (K % 128 == 0, K <= 8192, w13 N / 2 % 128 == 0) or per-channel scales (fp32/bf16/fp16, K % 16 == 0), SiLU or GELU-tanh, no bias/LoRA/EP, N % 128 == 0; `moe_fp8` on, both GEMMs raw |
| `gdn_chunk` | `gdn_chunk_fwd_k128_v128_c64_bf16` | `ChunkGatedDeltaRule` (FLA chunk prefill, or vLLM's HIP chunk, its gfx1151 default) | head 128, bf16, no in-kernel l2norm |
| `gdn_conv` | `gdn_causal_conv1d_w4_bf16`, `gdn_post_conv_bf16` | `causal_conv1d_fn` and `fused_post_conv_prep` in the GDN prefill path (module globals rebound); `causal_conv1d_fn` of Raon-1-mini's RDA prefill (one packed q / k / v call) | width 4, bf16 x/state, heads 128, L2 norm on, plain g |
| `gdn_recoverssm` | `gdn_recoverssm_verify_bf16` | ReplaySSM's speculative verify of the Qwen GDN layers (`gdn_recoverssm_verify`, module global rebound): the window's output and its decay / key / correction records from the read-only checkpoint; the commit stays vLLM's | head 128, bf16 q/k/v, fp32 or bf16 state, HV / H in {1, 2, 3, 4, 8}, up to 8 tokens per request |
| `short_conv` | `short_conv_bf16` | LFM2 `ShortConv.forward_cuda` between `in_proj` and `out_proj` (method rebound): vLLM's B * x, `causal_conv1d_fn` / `causal_conv1d_update`, C * y and vstack as one launch for decode, speculative verify, prefill and mixed batches, with the conv-state update; same roundings, bitwise (B * x, conv and C * conv rounded to nearest bf16; each tap product truncated to bf16, as the `v_dot2_bf16_bf16` Triton emits for vLLM's bf16 multiply does, and summed in fp32). Prefill token blocks are cut so that only a sequence's first block reads its old state, which it rewrites right after. With a prefix-cache checkpoint in the batch, B * x is also materialized for vLLM's exporter. The profile run and other metadata classes keep vLLM's path | width 2-4, dim % 8 == 0, bf16 activations / conv weight / conv state (either layout), int32 indices |
| `gemm_rows` | (hipBLASLt, sliced) | `rocm_unquantized_gemm` for bf16 linears with K >= 16384 | runs > 1024 rows as 1024-row slices (31 -> 41 TFLOPS on 27B MLP down at 8k rows) |
| `attn_prefill` | `attn_prefill_bf16` | `TRITON_ATTN` impl for prefill and speculative verify, and the draft models' attention | head 64 GQA 4 (LFM2.5; verify on int8 KV only), head 128 GQA 4 (DFlash drafts, 2048-key window), GQA 8 (Flint, with attention sinks) and GQA 16 (Muse-Glimmer), head 256 GQA 2/6/8, head 512 GQA 8 (Gemma-4 full layers), bf16 or int8 KV (`int8_per_token_head`), causal or non-causal (draft blocks, with or without a window), optional sliding window; verify batches of 2-16 queries per sequence |
| `attn_verify_fill` | `attn_prefill_bf16` (split-KV) | how `attn_prefill` launches verify batches of one sequence on full-attention layers (causal, no window; `strix_vllm/attn.py` `VERIFY_TABLE`): per head dim, GQA, KV dtype, KV heads and query count, the launch measured fastest at 8k, 32k and 128k where it was no slower than the `VERIFY_SPLITS` route at any of them: more split-KV segments, and for some cases a packed block of fewer row tiles (head 256 GQA 6 and head 512 GQA 8: two; head 128 GQA 16: four or eight), which leaves no staging-only waves and lets more blocks share a WGP. Qwen3.8-27B (both KV dtypes, 3-4, 8 and 16 queries), Flint (both, 3-4, 8, 16), gemma-4-31B (int8 3-4 and 8; bf16 3-4), gemma-4-26B and Muse-Glimmer (int8 3-4 and 8) take one; Qwen3.6-35B-A3B, LFM2.5, every other query count and batches of more than one sequence keep the route. The grid is fixed when the graph is captured, so on the GPU each tile uses only one segment per `split_keys` (256) of its own keys and leaves the rest as empty partials, which the reduce skips. `STRIX_VERIFY_SPLITS`, `STRIX_VERIFY_TILES` and `STRIX_VERIFY_SPLIT_KEYS` fix the segment count, the row tiles and the keys per segment of every such batch (sweeps: `bench/kernels/attn_verify_fill.py`). Disabled: the `VERIFY_SPLITS` route for every batch | the `attn_prefill` geometries without a window: head 64 GQA 4 (int8 KV), 128 GQA 8 and 16, 256 GQA 6 and 8, 512 GQA 8 |
| `attn_decode` | `attn_decode_bf16` | `TRITON_ATTN` impl for pure-decode batches | head 64 GQA 4 (LFM2.5), head 128 GQA 8 (Flint, sinks, sliding window) and GQA 16 (Muse-Glimmer, sliding window), head 256 GQA 2 (sliding window), head 256 GQA 6 (Qwen3.8-27B) and GQA 8 (Qwen3.6-35B), head 512 GQA 8 (Gemma-4), bf16 or int8 KV |
| `attn_decode` | fork's Triton `unified_attention` (vendored) | `unified_attention` inside `TRITON_ATTN` for every batch strix kernels skip | the fork's gfx1151 split-KV decode, pooled-KV buffer loads, prefill configs; sets vLLM's extensible KV cache off unless asked for (it maps the pages these loads address only after warmup) |
| `w8a16` | `w8a16_skinny_gemm` (M <= 5; the op takes up to 8), `w8a8_wmma_gemm` | compressed-tensors W8A16 linears (`MPLinearKernel`, first in the ROCm list); **opt-in** `STRIX_ENABLE=w8a16_stream` runs 9-64 rows (`STRIX_W8A16_STREAM_MIN`) on `w8a16_stream_gemm` (bf16 activations) instead of `w8a8_wmma_gemm`. On gfx115x the skinny op runs its v2 schedule: a wave streams 512-k passes of its weight rows across all of its tiles, the next group of weight and group-scale loads in flight during the current dots, rows per wave and grid picked per shape on the host (`csrc/gemm/w8a16_skinny_plan.h`). The activation rows sit in LDS whole when rows x K x 2 bytes fit 64 KiB; past that (deep K at several rows: the Qwen3.8-27B INT8 linears on a verify step, its down_proj from 2 rows) in chunks of at most 16 KiB per tile, each chunk requested with the weights of its first pass one pass ahead and written to LDS when the wave reaches it. The sums are bit-identical to the wvSplitK kernel it replaced, which other gfx11 / gfx12 and builds with `-DSTRIX_W8S_V2=0` keep; sweeps: `bench/kernels/w8a16_skinny.py` | uint8b128 symmetric, per-channel or group 128, K % 128 == 0 |
| `w8a8` | `w8a8_wmma_gemm` | compressed-tensors W8A8 int8 linears (`Int8ScaledMMLinearKernel`, first in the ROCm int8 list) | int8 per-channel weights, dynamic per-token activations (quantized per 128-group inside the op), symmetric, K % 128 == 0 |
| `w8a8_decode` | `w8a16_skinny_gemm` (1-8 rows), `w8a16_stream_gemm` (9-32 rows, 9-64 at K <= 512) | the `w8a8` linears at decode and verify sizes with bf16 activations against the stored int8 weights (no activation quantization, a bf16 copy of the per-channel scales, which the checkpoint stores as bf16), and their rows re-laid once at load off the 1 KiB stride, which `w8a8_wmma_gemm` reads too. Architecture-gated (Qwen4-35B-A3B; `STRIX_ENABLE=w8a8_decode` for another model). Qwen4-35B-A3B W8A8, the 160 quantized linears of a step under a CUDA graph (`hot_candidates/w8a8_kbench.py`): 1 row 21.0 -> 6.6 ms, 4 rows 20.9 -> 6.7 ms, 32 rows 23.3 -> 8.9 ms, 2,048 rows (`w8a8_wmma_gemm` on the re-laid rows) 180.4 -> 173.7 ms; relative error against fp32 products of the dequantized weights on live inputs 0.0017 against 0.007-0.021 for `w8a8_wmma_gemm`; decode (hot-A/B, no draft, 2k context) 29.6 -> 50.2 tok/s at 1 sequence, 81.9 -> 110.4 at 4, prefill unchanged | `w8a8`, K % 64 == 0, bf16/fp16 activations |
| `w4a16` | `w4a16_skinny_gemm` (M <= 7 at group 128, <= 8 at group 32), `w4a16_stream_gemm` (to 64 rows, see `w4a16_stream`), `w4a8_wmma_gemm` (M > 64), `w4a16_wmma_gemm` (g32, M > 128) | `RDNAHybridW4A16LinearKernel` for symmetric int4: its HIP skinny decode (`wvSplitK_int4_g`) and Triton prefill. `w4a16_skinny_gemm` serves decode and speculative verify with fp16/bf16 activations (no int8 quantize, unlike `w4a8_wmma_gemm`): lanes run along K with 16-byte weight loads, so the weights are read once for all rows, and the activation rows are staged in LDS per K chunk; exact (q - 8) decode, fp32 accumulation; the tile per row count comes from a sweep (`bench/kernels/w4a16_skinny.py`). Against the dispatch it replaced (vLLM's `wvSplitK_int4_g` to 5 rows), Qwen3.8-27B AWQ INT4 decode 73.23 -> 68.89 ms/step at one sequence | uint4b8, group 128 / 32, K % 128 == 0, scales in the activation dtype for the skinny op; vLLM's packed layout, no extra weight copy |
| `w4a16_stream` | `w4a16_stream_gemm` | the `w4a16` linears at 8-64 rows (9-64 at group 32/64; speculative verify with several requests): a wave owns 16 output columns for all of K and streams their weights straight into registers, 256 k per stage, double-buffered, no LDS or barrier on the weight path; each weight fragment is decoded once for all rows (exact 128 + q with the group sum folded in fp32 for bf16, q - 8 for fp16) and fed to the bf16/fp16 WMMA, so activations stay in bf16/fp16 (the `w4a8_wmma_gemm` it replaces quantized them to int8). The 8 waves of a workgroup share the activation chunk in LDS; workgroups start at staggered K; split-K across workgroups (1-4 splits, fixed summation order) where N / 128 workgroups fill the GPU badly (N = 5376). Linear time per step, all W4 linears without lm_head (`bench/kernels/w4a16_stream.py`), against the route it replaced and the weight-read floor: Qwen3.8-27B AWQ INT4 at 14 / 32 / 64 rows 58.5 / 59.9 / 105.8 ms against 73.7 / 84.4 / 122.0 (floor 52.4 / 53.3 / 55.0); gemma-4-31B QAT W4A16 71.5 / 73.3 / 141.5 against 93.3 / 109.1 / 179.0 (floor 68.6 / 69.6 / 71.3). At 48-64 rows it is bound by WMMA throughput | uint4b8, group 32 / 64 / 128, scales in the activation dtype and contiguous along K, K % 256 == 0, N >= 2048 (smaller N keeps the skinny / W4A8 ops); needs `w4a16` on |
| `fp8` | `fp8_skinny_gemm` (small M, per shape: see below), `fp8_wmma_gemm_raw` (M <= 256; `STRIX_DISABLE=fp8_raw` keeps the bf16-staging `fp8_wmma_gemm`) and `fp8_wmma_gemm` (M < 768), `fp8_dequant` + hipBLASLt (M >= 768, in 1024-row slices when K >= 16384) | vLLM's block-scaled FP8 linear (`TritonFp8BlockScaledMMKernel`, no tuned config here: 0.57 tok/s decode on the 27B) | float8_e4m3fn weights with 128x128 block scales (K % 128 == 0) or per-channel scales (compressed-tensors `channel`, K % 64 == 0; vLLM's `_POSSIBLE_FP8_KERNELS` list, `STRIX_DISABLE=fp8_channel` keeps stock), bf16 activations (W8A16, the per-token activation quantize is skipped); weights stay one byte each and the skinny kernel reads the block scales from the checkpoint's table. It runs one workgroup per 8 x YT rows and loads the next step's weights before the current step's dots; every tile gives the same bits. `strix_vllm/fp8.py` `SKINNY_TABLE` holds, per benched shape, the fastest tile at each row count for as long as it beats the WMMA tile by 1 %: Muse-Glimmer down_proj to 12 rows (one row 553 against 612 us for the kernel it replaced and 675 for WMMA, floor 547; 12 rows 673 against 686), its gate_up to 8, qkv to 6; the Qwen3.8-27B linears to 5-9 rows (1-8 % under WMMA); N = 2048 / 2816 outputs never. Other shapes take the skinny kernel up to 5 rows with a by-rows tile; fp16-unsafe models (gemma-4) at most 5 rows. Muse-Glimmer decode 134.3 -> 125.1 ms/step (sweeps: `bench/kernels/fp8_skinny.py`) |
| `mxfp4` | `mxfp4_gemv` (M <= 2), `mxfp4_wmma_gemm` | `EmulationMxfp4LinearKernel` for Quark MXFP4 linears | fp4 weights + e8m0 scales used in place, bf16 activations (W4A16), K % 128 == 0 |
| `moe_w4a8` | `moe_gemm_w4a8` + `moe_act_quant_i8` | takes over the WNA16 expert GEMMs from `moe_w4a16` for batch >= 1024 tokens: int8 activations per (row, 128-group) on the iu8 WMMA, int4 -> int8 at the LDS commit (1.2-1.34x the W4A16 tile at 16k Qwen3.8-Flash-Next tokens). Flash-Next w13 + w2 on 64x256 (`bench/kernels/moe_prefill_blocks.py`): 9.268 ms at 2k tokens, 28.296 at 8k, 52.703 at 16k. `STRIX_MOE_W4A8_BLOCK` (64x256 default, 64x128, 128x128) for tile sweeps | uint4, **group 128**, no zero-point/bias/LoRA/EP, bf16 activations, K % 128 == 0; TRITON backend only |
| `qsa_rows` | `qsa_union_attn_bf16` (one request of at most 49152 tokens, `STRIX_QSA_UNION_MAX_TOKENS`), `qsa_rows_attn_bf16` (longer requests, batched prefill) | Qwen4Exp QSA sparse attention (`qsa_sparse_paged_attention`) for prefill. The union kernel gathers the union of 16 rows' selections once, cheap early in a prompt where neighbouring rows select nearly the same tokens; the per-row kernel puts a row's 12 (Qwen4-35B-A3B: 8) query heads in the WMMA columns over its own selection, 1.5x the gfx1151 Triton kernel on real selections (300 to 15k rows, 45k to 205k context) and steady with context (64k-token prefill, ms per QSA layer, union / per-row: 69 / 102 at 0-16k, 105 / 113 at 16-32k, 108 / 114 at 32-48k, 121 / 116 at 48-64k; one layer at 135k 191 / 117). Qwen4-35B-A3B (GQA 8, fp8 cache, no draft), hot-A/B prefill of one request, vLLM's kernel / strix: 1.157 / 0.639 s at 2k tokens, 4.486 / 2.387 s at 8k, 17.95 / 10.04 s at 32k | head_dim 256, GQA 12 or 8, bf16 cache from 128 rows (union from 1024); an fp8 (unit scales) or int8_per_token_head cache from 1024 rows (`STRIX_QSA_MIN_ROWS`), cast or dequantized to a bf16 copy of the pages each request uses (the union kernel reads int8 through its compact fp16 copy; a host sync for the length); smaller fp8 / int8 batches (decode) keep vLLM's kernel |
| `qsa_decode` | `qsa_decode_fp8` | Qwen4Exp QSA sparse attention for fp8 batches below 1024 rows (decode, verify, a prompt's last chunk): the per-row WMMA form reading the fp8 cache directly, each row's selection split over blocks, then a merge (under a CUDA graph, vLLM's Triton kernel / strix per layer: 1 row 67.5 / 29.7 us, 5 rows 179.5 / 74.9, 16 rows 967 / 200; served Flash-Next with DFlash 2, one request, 16 prompts: 96.7 -> 94.9 ms per drafted step, 3 % less time; GSM8K 243 / 244 of 250 off / on, McNemar p = 1.0). GQA 8 (Qwen4-35B-A3B) runs fp16 WMMA: e4m3 widens to fp16 exactly with four integer ops per pair, a thread stages a key pair per 32-bit LDS write, and the split count keeps rows x splits near one wave of resident blocks (96), at least 64 selected keys a split; live 2049-token selections under a CUDA graph, vLLM's kernel / strix per layer: 1 row 77.0 / 22.3 us, 4 rows 210.7 / 34.3, 5 rows 197.5 / 37.3, 8 rows 283.5 / 49.1, 16 rows 1227.0 / 91.9, 32 rows 2187.8 / 168.2; decode in hot-A/B (FP8, no draft, 2k context) 32.79 -> 33.72 tok/s at 1 sequence and 82.15 -> 86.17 at 4 | head_dim 256, GQA 12 or 8, two KV heads, fp8 e4m3 cache with unit scales, 16-byte aligned cache rows |
| `qsa_indexer` | `qsa_indexer_bf16` | the QSA indexer's paged scores (`qsa_mqa_paged`) for a single-request prefill of >= 128 rows (vLLM's Triton kernel / strix, 16k rows: 10.9 / 10.2 ms at 16k context, 72.8 / 45.4 at 64k, 156 / 92 at 128k; entries past a row's visible keys are left unwritten, as vLLM's contract allows) | 4 indexer heads, head_dim 128, one KV head, bf16, one request |
| `hc_up_gate_mix` | `hc_up_gate_mix_bf16` | Qwen4Exp hyper-connection up projection fused with `hc_gate_mix` (6.7 -> 4.4-4.7 ms per site at 16k rows, no gate in memory) | hc_count 4, bf16, K % 64 == 0, batch >= 512 rows |
| `hc_combine_norm` | Triton, moved from the fork (`strix_vllm/qwen4_exp_triton.py`) | Qwen4Exp `hc_combine_norm` with one program per row (9.2 -> 5.2 ms at 16k rows) | batch >= 512 rows |
| `hc_dec_mix` | `hc_dec_mix` | Qwen4-35B-A3B hyper-connection `combine_and_mix` (80 sites per step) for decode and verify batches as one custom op: combine, per-stream RMSNorm, down GEMV, silu, up GEMV and gate mix in two kernels (three at 7-8 rows) on the `dense_w8` int8 copies, with the rounding points of the five kernels it replaces (`hc_combine_norm`, two skinny GEMVs, `hc_silu`, `hc_gate_mix`). Stage A takes 16 rows of the down weight over one stream's normalized state in LDS, the four streams' partials summed in order by stage B, which takes 32 output columns of the up weight and mixes them; at 7-8 rows a separate kernel combines and normalizes once instead of in every stage-A block. Larger batches run the chain inside the op. The 80 sites with their own weights under a CUDA graph (`hot_candidates/qwen4_hc_kbench.py`), chain / fused us per site: 1 row 35.0 / 31.2, 4 rows 42.4 / 38.8, 6 rows 64.0 / 44.6, 8 rows 64.1 / 49.0 (weight-read floor 19.1); on live inputs equal to the chain at 1 and 4 rows, and at 8 rows 1.3 % (largest error against fp32 over the largest value) against 8.8 % for the chain. Decode (hot-A/B, FP8, no draft, 2k context): -1.90 % [-2.00, -1.80] step time at 1 sequence, -1.86 % [-2.54, -1.18] at 8; GSM8K (FP8, n = 250) 243 off / 241 on, the 2 questions only one side got right both off, McNemar p = 0.5 | hc_count 4, per-stream norm, bf16, `dense_w8` copies with group 128, columns per stream a multiple of 512 (<= 4096), low rank a multiple of 128 (<= 512), down rows a multiple of 16 (<= 544), 1-8 rows; needs `hc_combine_norm` and `hc_up_gate_mix` on |
| `hc_prefill_mix` | `hc_prefill_mix_bf16` | Qwen4-35B-A3B hyper-connection `combine_and_mix` for prefill batches inside the `hc_dec_mix` op, three kernels instead of five: (1) per stream and 64 rows, the combine, the stream's RMSNorm and its share of the down GEMM (256 low-rank columns on WMMA, the 4 injection columns as dot products), 1/rms applied to the partial product, so the normed [M, 4C] state is never written; blocks start at staggered 256-column offsets of the rows (2.13 -> 0.86 ms at 2k rows: equal offsets put every block on the same memory channels); (2) the four partials summed in stream order, the injection columns stored, silu; (3) `hc_up_gate_mix` with the normed value rebuilt from the combined streams and 1/rms. Under a CUDA graph on one site's weights (`hot_candidates/qwen4_hc_pf_kbench.py`), chain / fused ms per site: 2k rows 1.58 / 1.40, 8k rows 5.60 / 5.34; on live inputs the error against fp32 (largest over the largest value) equals the chain's for out, the block input and the injection. Prefill (hot-A/B, no draft, the op turned off in place by `hot_candidates/qwen4_pf_off.py`; W8A8, where `dense_kmajor` moves no weight): 2k 0.6144 s against 0.6259 off (+1.90 % [+1.60, +2.20] off), 8k 2.3027 against 2.3296 (+1.23 % [+0.96, +1.50]), 32k 9.747 against 9.860 (+1.19 % [+1.04, +1.34]) | hc_count 4, per-stream norm, bf16, low rank 256, columns per stream a multiple of 256, >= 512 rows; needs `hc_dec_mix` (and with it `hc_combine_norm`, `hc_up_gate_mix`) on |
| `dense_w8` | `w8a16_skinny_gemm` on int8 copies | **decode** copies of unquantized bf16 linears and the LM head: the bf16 weight stays for prefill, batches of <= 5 rows read an int8 copy, and 6-8 rows (a DFlash 2 verify step) on weights of 8M elements or more (Qwen3.8-Flash-Next decode 51 -> 37 ms/step; GSM8K 93 vs 92; LM head at 7 rows 3.3 ms against 5.5 ms bf16; Qwen4-35B-A3B FP8, bf16 dense layers, hot-A/B: decode 33.7 -> 48.2 tok/s at 1 sequence and 86.3 -> 107.2 at 4 after 2k of context, prefill unchanged, model load 56.14 -> 58.57 GiB, int8 outputs within 0.4-1.3 % (mean relative error) of fp32 on live decode inputs against 0.17 % for bf16). A vision encoder's linears keep no copy | bf16 2-D weights, K % 16 == 0; each copy is checked against bf16 at load |
| `dense_w8_verify` | `w8a16_stream_gemm` on `dense_w8` copies | the bf16 GEMM `dense_w8` falls back to past the skinny kernel's rows: 9-64 rows (speculative verify, (1 + draft tokens) x requests) read the int8 copy too, on the WMMA with the weights streamed into registers once for all rows (a wave per 16 columns; each lane loads distinct 16-byte slices and takes the other half-wave's with `v_permlanex16`, so a load instruction reads 32 contiguous bytes of 16 rows; units of 2 x 128 k (256 contiguous bytes per row) with the next unit in flight at up to 32 rows, 1-stage units two ahead at 33-64; activations in LDS as A fragments, one barrier per unit; exact q - 128 bf16 weights; split-K with an in-order last-block sum for small N; the v1 kernel it replaced gives the same bits, `cfg` bit 4, knobs in `csrc/gemm/w8a16_stream_plan.h`, sweeps `bench/kernels/w8a16_stream.py`); also the fp32-head path and, when on, Inkling 2's projections past their int4 rows. Architecture-gated (Raon-1-mini); `STRIX_DENSE_W8_STREAM_MIN` moves the lower row bound (e.g. 6 to take rows 6-8 from the skinny kernel) | needs `dense_w8`; bf16, group 128 (K % 128) or per channel (K % 64), <= 64 rows |
| `dense_kmajor` | hipBLASLt (vLLM's bf16 GEMM) | `dense_w8` layers whose bf16 weight is 2048 x 512 (Qwen4-35B-A3B's shared-expert down projection) are stored K-major, the same [N, K] tensor with strides (1, N): the prefill GEMM then runs on a contiguous [K, N] operand, for which hipBLASLt picks a faster kernel. Under a CUDA graph (`hot_candidates/qwen4_pf_gemm_kbench.py`), row-major / K-major ms: 96 rows 0.069 / 0.060, 512 rows 0.154 / 0.080, 2k 0.476 / 0.211, 8k 1.56 / 0.75, 16k 3.00 / 1.45; no extra memory. Prefill (hot-A/B on K-major copies, FP8, no draft, 5 rounds): -1.29 % [-1.55, -1.03] at 32k; at 8k -1.41 % [-2.30, -0.52] without the first round, whose prefills made the copies; 2k within noise. Measured and left row-major: 12288 x 2048 and 9216 x 2048 (equal to F.linear on the checkpoint's padded rows), 2048 x 4096, 1024 x 2048, 256 x 2048, 64 x 2048 (slower at some row counts) | bf16 weight 2048 x 512 with a `dense_w8` copy |
| `draft_head` | strix FP8 linear on vLLM's `quantized_lm_head_copy`; `w4a16_skinny_gemm` for the int4 shortlist | a DFlash or DSpark draft that shares the target's LM head gets a private FP8 copy of it when its speculative config asks for an FP8 draft (`"quantization": "fp8_per_channel"`). With `STRIX_DRAFT_HEAD_W4=<group>` (32, 64 or 128; `raon-1-mini-dflash2` sets 128) a DFlash 2 draft reads an int4 shortlist of the shared head instead (`python/strix_vllm/draft_head.py`): int4 logits for every token, their top `STRIX_DRAFT_HEAD_W4_K` (default 64) recomputed from the bf16 head rows (bf16 products summed in fp32, rounded once, as the bf16 GEMM), the selector's top-k (16) taken among those, so the draft proposes what the bf16 head would whenever that top-k is inside the int4 top 64; half a byte per weight (327 MB on Raon-1-mini). Where `dense_w8` is on and the shortlist is off, the draft reads the head's int8 copy. The target keeps its own head, so every verified token is checked as before | bf16 LM head without bias; the shortlist for <= 16 draft rows (more keep the draft's path) and only after a load-time check of the int4 product on a random row |
| `lm_head_w8` | `w8a16_skinny_gemm` (1-8 rows), `w8a8_wmma_gemm` (more rows) | **opt-in** (`STRIX_LM_HEAD_W8=replace128`, `replace64` or `rescore`): the target's LM head in int8, see [int8 LM head](#int8-lm-head); takes the head from `dense_w8` | bf16/fp16 `ParallelLMHead`, K % 128 == 0; checked against bf16 at load |
| `inkling2_moe` | `nvfp4_moe_wmma`, `mxfp8_moe_wmma` (prefill, fp16 WMMA with the e2m1 / e4m3 decode at the LDS commit), `nvfp4_moe_gemv` (decode-sized tiles of <= 16 rows) | the ROCm Inkling2 port's MoE forward (`Inkling2MoE.forward`): bf16 rows instead of MXFP8 activations, the experts rewritten in place to a pre-tiled layout, the port's softcapped SwiGLU and the routing weights in the w13 epilogue (hardware exp2 / rcp), w13 reading token rows directly | NVFP4 experts with e4m3 block scales and MXFP8 experts (layers 20-23 of Inkling 2 Mini, scale bytes in the fp16 range), K % 64 == 0, N % 128 == 0 |
| `inkling2_route` | `inkling2_route_fused` (Triton, `python/strix_vllm/inkling2_moe.py`) | the routing inside `inkling2_moe` for batches of <= 2 tokens (single-stream decode): the port's three launches (router `k_group_partials`, `_route_tokens_kernel`, scatter) as one. Each program computes one 1024-wide K group of the router for 16 experts (24 programs on Inkling 2 Mini: 128 experts, hidden 2304) with all eight 128-wide K tiles loaded before the first dot (the port's loop waits for each tile); the last to finish selects every token's top-k and lays out the rows with no waiting on other programs. Same dot chain, selection and weight math as the port: experts and routing weights match its kernels bitwise; a tile's rows are in token order instead of atomic order. The MXFP8 blocks (bf16 rows copied into the layout) take a second launch for the copy. Larger batches keep the port's kernels | needs `inkling2_moe`; top-k a power of two, <= 256 local experts |
| `raon1_moe` | `raon1_moe_decode` (Triton, `python/strix_vllm/raon1_mini_kernels.py`) with `raon_moe_mxfp8_decode` for <= 64 tokens (Triton GEMVs for <= 16 without it); `mxfp8_moe_wmma` (w13 with the SiTU epilogue reading token rows, w2), the Triton MXFP8 GEMV (w13) and bf16-row grouped kernel (w2, K 1,088) of `inkling2_moe` for larger batches | the strix-vllm fork's Raon-1-mini MoE (`Raon1MiniMoE.forward`): routed experts, routing weights after w2 in fp32 and gamma 1 in the SwiGLU as the fork's W8A16 path; one combine kernel adds the slots in slot order, then the shared expert's output and (inside `mhc`) the reasoning-effort steering, each rounded to bf16 as the fork's torch ops round them. Larger batches keep the fork's top-6 routing and expert layout | MXFP8 experts with scale bytes in the fp16 range; WMMA from 64-row token tiles (K % 64, N % 128) |
| `raon1_route` | `raon1_moe_decode` | inside `raon1_moe`, for batches of <= 64 tokens (<= 16 without `raon1_moe_hip`; the route kernel takes 16-token row blocks, a counter each): the fork's torch routing and layout (about 70 launches per layer: router, top-k, argsort / searchsorted layout, combine) as four launches: Inkling 2's split-K router programs, the last to finish selecting every token's top-6 (top 8 sort keys of sigmoid + selection bias, two lanes dropped) and the renormalized weights; per-(token, slot) MXFP8 GEMVs (w13 with the SiTU-GLU in its epilogue, w2) with no expert layout; the combine. Products exact, fp32 sums in another order: the same experts except at near-ties, weights equal to fp32 rounding | needs `raon1_moe`; renormalized sigmoid routing, top-k <= 8, w13 K % 128, w2 K % 64 |
| `raon1_moe_prefill` | `raon_moe_mxfp8_wmma` | inside `raon1_moe`, for batches on 64-row or larger token tiles: the two `mxfp8_moe_wmma` calls (w13 with the SiTU epilogue reading token rows, w2) as a Raon-only copy of that kernel, so Inkling 2's compiled kernels stay as they are. Same routing, layout, launches (M128, M128+64, M64 blocks) and exact e4m3 -> fp16 decode; 16-row tiles past an expert block's last row skip their WMMAs, A fragments, staging and epilogue (a 2k-token chunk routes ~96 rows to an expert, which an M128 block ran as 128); w13 writes the SiTU output as fp16 (round toward zero, the values the bf16 output takes in w2's staging) and w2 stages it without conversion; the K loop is compiled per count of live 16-row tiles of a wave (no per-tile branch in it), keeps two K tiles of A and weights in flight in registers (M128 and M64 launches), loaded through buffer descriptors and issued before the tile's WMMAs, behind LDS-only barriers, an M128 block's 16-row tiles alternate between its two warp rows (96 rows: three tiles each), and e4m3 -> fp16 takes three ops per pair (byte permute, packed shift, mask). The K loop guards its last pass per tile (`RAON_MOE_FULL_PASSES=1` builds the variant with whole passes unguarded and w2's odd 17th K tile after them; slower in the served model). Takes the `raon1_moe_ktile` layout as a 5-D view. Output bitwise the `mxfp8_moe_wmma` path's. w13 + w2 on the ktile layout at 2048 / 8192 tokens: 8408 / 25307 us (1.91x / 1.83x the floor: routed FLOPs at the WMMA peak or the touched experts' bytes at 243 GB/s, whichever is larger) | needs `raon1_moe`; token tile 64 or a multiple of 128, w13 / w2 N % 128 and K % 64, scale bytes in 105..134 |
| `raon1_moe_hip` | `raon_moe_mxfp8_decode` | inside `raon1_route`, the per-(token, slot) Triton MXFP8 GEMVs: w13 (interleaved gate / up rows, sums rounded to bf16, the SiTU-GLU in the epilogue) and w2 as two HIP launches in which each touched expert's rows are read once for up to 8 tokens routed to it (a verify step's positions share experts), extending the route + experts + combine path from 16 to 64 tokens. A wave streams 16 (w13) or 8 (w2) contiguous weight rows, 512 contiguous bytes per load, 10-17 loads in flight; e4m3 to exact bf16 (via fp16), v_dot2_f32_bf16, fp32 sums in an order fixed by the lane mapping, so a token's outputs do not depend on the batch | needs `raon1_route`; Raon-1-mini shapes (w13 K 2,560, w2 K 1,088), <= 64 tokens, top-k <= 8. Plain decode of a single request (one token) and verify batches of two or more requests up to 8 tokens keep the Triton GEMVs, faster there; plain decode of 2-16 requests takes the HIP kernel; the batch shape comes from the attention metadata's host counts (fixed per captured graph) |
| `raon1_moe_ktile` | the K-tile-major expert layout (`python/strix_vllm/raon1_moe_layout.py`) with the kernels above | after loading, the routed experts' w13 / w2 are repacked in place: each 128-row x 64-byte tile contiguous, a row tile's K tiles in order (scales stay [E, N, K / 32]; no second copy). `raon_moe_mxfp8_wmma` then reads one 8 KiB block per K tile and workgroup (same staged values, same result bits); `raon_moe_mxfp8_decode` runs its ktile kernel: a lane holds one 16-k slice of 1 or 2 rows across K, 4 lanes per row reduced by 2 shuffles, each block stages and multiplies only its own tokens (another fp32 sum order than the row kernel, still independent of the batch and the token width); the Triton GEMVs address the tiles (same bits). Batches past the decode paths are laid out on token tiles of at least 64 rows, so the WMMA kernel takes all of them. The gate between the Triton GEMVs and the HIP kernel has its own thresholds for this layout (`raon1_mini.GEMV_*_KTILE`: the GEMVs for one-token single-request decode only). `raon_moe_mxfp8_decode` w13 + w2 alone (route excluded) at 8 x 1 / 16 x 1 / 4 x 4 requests x tokens: 2017 / 3797 / 2548 us on rows, 1525 / 2833 / 2053 us on ktile, 1.10 / 1.08 / 1.14x the touched experts' bytes at 243 GB/s | repacked only when every expert path reads the layout: `raon1_moe` and `raon1_moe_prefill` swapped in and taking the experts, and the library's `strix::raon_moe_ktile` present (an older `_C.so` under newer plugin Python keeps rows). With either off, or this name in `STRIX_DISABLE`, the experts stay in the checkpoint's rows and every kernel reads rows (the Inkling 2 kernels and the fork's path read rows only). The plugin's `load_weights` wrapper puts ktile experts back in rows before the fork's loader runs |
| `mhc` | `mhc_pre_bf16`, `mhc_post_pre_bf16`, `mhc_post_bf16` | Raon-1-mini's 4-stream Raon_mHC residual (the fork's torch `RaonMHC`: about 15 launches per site, 50 sites per step): each site's selector GEMV (bf16-rounded output), RMS, sigmoid, Helmert chart, aggregate and RMSNorm in one launch for <= 64 tokens (the last of a token's C / 256 workgroups finalizes it); in prefill one pass of a C / 4-thread workgroup per 4 tokens that holds the tokens' streams in registers, mixes and stores them once, takes all 17 selector rows (phi read per 4 tokens, from L2) and the aggregate + RMSNorm from the same registers, every sum in the order of the previous split path (partials per 256 channels, then a workgroup per token; `STRIX_MHC_SPLIT=1` keeps it), so both give the same bits; the mix of site i in the same launch as the route of site i + 1, across layer boundaries (`Raon1MiniModel.forward`). fp32 sums and the checkpoint's bf16 roundings | 4 streams, bf16, hidden % 256 == 0 and <= 4096 |
| `raon1_rda_vscale` | Triton (`python/strix_vllm/raon1_mini_kernels.py`) | the RDA write gate as a value scale in the fork's rda.py (`rda_value_scale`: seven torch ops; `_scale_v`: three), one launch each, torch's fp32 formulas (scaled v bitwise the fork's for the same scale) | bf16 column slices with unit column stride, power-of-two head dim |
| `raon1_kda_decode` | `kda_decode_bf16` | the RDA recurrence at decode and verify in the fork's rda.py (`kda_decode` / `kda_verify`, module globals: `_scale_v` in place, Kimi's Triton `fused_recurrent_kda_packed_decode` / `fused_recurrent_kda` with `num_accepted_tokens`, an output copy) as one launch per layer: a workgroup per (request, head) holds the 128 x 128 fp32 state in registers for the request's positions, per-key-channel decay, beta, the v scale folded in (bf16(v * scale) as `_scale_v`), l2-normalized q / k, row sums by wave reduce-scatter, each position's state to its slot, output into the layer's buffer | head 128, bf16, a lower bound, fp32 or bf16 state, <= 8 positions per request |
| `mla_prefill` | `mla_prefill_bf16` | `mla_prefill_attention`, the function behind the strix-vllm fork's Triton MLA prefill backend (the ROCm fallback without AITER or flash-attn; Raon-1-mini's 7 MLA layers): the new tokens of a chunk (causal, bottom-right aligned) and every context chunk (non-causal, with the natural-log LSE the context merge takes), per head over the up-projected q / k (192 wide) and v (128). 128 queries of one head per workgroup walk 32-key steps (K and V^T tiles in LDS, the next step's in registers), Q channels 0-127 in registers and 128-191 in the wave's LDS slice (under 240 VGPRs: three workgroups per WGP), transposed scores as `attn_prefill_bf16`; workgroups run in groups of 16 query tiles x every head (head-major in a group), so the tiles walking one head's keys share each step through L2 and the heads in flight read neighbouring bytes of the same token rows; fp32 softmax and sums, P rounded to bf16 as the Triton kernel does, a row with no key gives 0 and LSE -inf. The backend class, the context gather, the kv_b up-projection and `merge_attn_states` stay the fork's | bf16 q / k / v with 16-byte aligned rows (any token / head strides), q / k head 192, v head 128, one KV head per query head |
| `mla_decode` | `mla_decode_bf16` | `TritonMLAImpl.forward_mqa`, the strix-vllm fork's Triton MLA decode (decode_attention_fwd: split-KV stage 1 over 16-head blocks, as many splits as max_model_len allows, 80 in the served graphs, and its reduce), for the impls of `Raon1MiniMLA` only (Raon-1-mini's 7 MLA layers, marked when built): plain decode and causal verify rows, the absorbed query [ql_nope 512 | q_pe 64] over the one latent KV head (bf16 cache rows of 576, V their first 512). A workgroup owns 48 query rows (three 16-row tiles, token-major, two per CU) of one request for plain decode and verify batches of fewer than 4 requests, 32 query rows (two tiles, three per CU's LDS; 40 x qlen rows fill whole workgroups for even qlen) for verify batches of 4 or more, and one key segment; the 8 waves split the latent dims (64 each, plus a 16-dim pe slice for waves 0-3) and load their slice of each 16-key step straight from the cache into bf16 WMMA fragments (the cache is read once per workgroup for its rows), partial S^T summed through LDS in a fixed order by one owner wave per tile, which runs the fp32 online softmax and hands P and the rescale factors back through LDS (accumulators rescaled only in steps where a row's max moved, an exact skip), P rounded to bf16 as the Triton kernel does, O^T += V^T P^T from a per-wave transposed slice; a second kernel combines the segments. The segment length comes from each request's seq_len on the device and the split count from (requests, rows per request, max_model_len), so one captured graph serves every context length. The fork's W_UK absorption and W_UV up-projection stay | bf16 q and cache with 16-byte aligned rows, latent 512 + 64, cache block size % 16 == 0, no sliding window, no decode context parallel, not under `VLLM_BATCH_INVARIANT` |
| `kda_chunk` | `kda_chunk_fwd_k128_v128_c64_bf16` | `chunk_kda_with_fused_gate` in the fork's Raon-1-mini RDA prefill (`rda.py` module global; Kimi's Triton chunk KDA: eight Triton launches, a memset and a host sync for the chunk indices) as two launches: a prep kernel per (64-token chunk, head) builds the gate lb * sigmoid(exp(A_log) (g + dt_bias)) and its in-chunk cumulative sum, beta, the l2-normalized q / k, P = scale tril(q k^T decay) and A = (I + beta strict_lower(k k^T decay))^-1 from fp32 sums (each decay split around a reference row so every factor off the diagonal is <= 1), w = A (beta k decay) and u = A (beta v) on the WMMA; the scan walks one sequence per head, each of its 8 waves holding 16 V columns of the state in registers (a WMMA accumulator becomes the next product's B operand through one lane-half swap, the other operands come straight from the workspace: no LDS, no barrier, every head of a sequence at once), four GEMMs per chunk (`STRIX_KDA_SCAN=1`: the previous scan over 64-wide V slices staged in LDS, for A/B runs). The initial state, the fp32 final state and the prefix-cache checkpoint (the state after `checkpoint_offsets[n]` tokens on a chunk boundary) as the fork's; the fork's bf16 roundings (q / k after the norm, P, A, w, u, scale q decay, k decay, the new values, the state as WMMA operand). The kernel also takes the RDA v scale (fp32 [T, H]) and applies it as `_scale_v` does, bit for bit: the fork's prefill call `chunk_rda` (v scaled by the write gate, then the chunk KDA) runs as the same two launches on the raw v, without the separate v-scale launch and its copy of v | head 128, bf16, l2 norm in kernel, a lower bound, fp32 or bf16 state |
| `inkling2_loop` | Triton (`python/strix_vllm/inkling2_loop.py`) | the loop message controllers (`Inkling2LoopDecoderLayer.blend`): by batch size: a two-launch split-K blend for 1-2 tokens, split-K controllers + blend for 3-16 and 129-383, the port's hipBLAS bmm for 17-128, and from 384 one launch that makes gain/forget in place inside the blend and RMSNorm (never stored) | rank 16-128, hidden % 128 == 0 |
| `inkling2_attention` | `inkling_rel_attn_prefill` (`attn_prefill_bf16` with Inkling's relative logits and gate/sink epilogue) | the port's `gated_rel_attention` (prefill and mixed batches) and its `rel_attention_prefill` hook: window layers compute their relative logits in the kernel from the clipped r (one WMMA per 16 distances, sheared through LDS), so the prologue skips the 315 MB sheared table of a 5k-token chunk; full layers read the table. The output gate and the per-token sink are applied in the epilogue (bf16 out) | head 128, GQA 3, bf16 or int8 KV (`int8_per_token_head`), page % 32 == 0; 4 query tiles per block on full layers, 2 on window layers |
| `inkling2_rel_decode` | `inkling_rel_attn_decode` | the port's `rel_decode_attention` (decode and verify batches, <= 16 queries per request): one block per (query token, KV head, key segment), split-KV over the token's visible keys, the relative logits from the sheared table, the gate and the per-token sink after the segments combine | head 128, GQA 3, bf16 or int8 KV (`int8_per_token_head`) |
| `inkling2_kv_conv` | `inkling2_kv_conv` | the K/V short convolutions of the port's attention prologue, with the K clip, V RMS norm and the KV- and conv-cache writes (prefill batches >= 2048 tokens: 1.15-1.19 -> 0.78-0.85 ms a layer at 5k tokens; every batch for an int8 cache - the port's Triton prologue stores bf16 only), the int8 values with the per-(token, head) scale stored inline in the cache | W = 4 taps (static or dynamic), head 128, bf16 or int8 KV (`int8_per_token_head`), power-of-two KV page and conv block |
| `inkling2_linear` | `w4a16_skinny_gemm` (vLLM's `wvSplitK_int4_g` with `STRIX_DISABLE=inkling2_w4_skinny`) / `w8a16_skinny_gemm` | the port's `inkling2_linear` (attention projections) for decode and verify batches: int4-g32 copies for <= 16 rows (a verify step reads the decode steps' weights; vLLM's kernel runs in slices of 8 past 8 rows), `dense_w8`'s int8 copies with `STRIX_INKLING2_W4=0` | needs `dense_w8`; bf16 weights, K % 32 == 0 |
| `inkling2_draft_head` | `w8a16_skinny_gemm` on `dense_w8` copies | the DSpark draft's base logits and draft-layer GEMMs (`draft_linear`) for skinny batches | needs `dense_w8` |
| `inkling2_w4_skinny` | `w4a16_skinny_gemm` | vLLM's `wvSplitK_int4_g` on `inkling2_linear`'s int4-g32 copies (<= 16 rows): the same dequantized weights summed in fp32 in another order, so some outputs differ from vLLM's in the last bf16 bit. A row's output does not depend on the row count (vLLM's moves by a bf16 ulp from 2 rows on), so decode and verify rows agree bitwise. With `inkling2_w4_qkv`: 3.246 -> 3.162 ms per step | needs `inkling2_linear`, `STRIX_INKLING2_W4=1` |
| `inkling2_w4_qkv` | `w4a16_skinny_gemm` | the port's three projections of a layer whose q, k and v inputs differ (full layers, loop passes after the first: 6552 + 1024 + 1024 rows on Inkling 2 Mini): when the inputs are the rows of one (3, T, D) tensor, one call on the 3T rows against the whole `qkvr` copy, keeping the q-side columns of rows [0, T), k of [T, 2T) and v of [2T, 3T). An output's sum does not depend on the row count: bitwise three calls of the kernel | needs `inkling2_w4_skinny`; <= 5 tokens |
| `npu` | the NPU's chain programs (`csrc/npu`), with `npu_chain_pack_a` and `npu_chain_epilogue` on the GPU | the input projections of a prefill step of 4,096 tokens or more (Qwen3.8-Flash-Next: GDN `in_proj_qkvz` + `in_proj_ba`, QSA `qkv_proj`; Qwen3.8-27B bf16: GDN `in_proj_qkvz` + `in_proj_ba`) | a usable NPU, `--gpu-memory-utilization` <= 0.82, bf16 weights with K = 2,560 (Flash-Next) or 5,120 (the 27B); see [NPU prefill](#npu-prefill) |

Some swaps live in code that `torch.compile` traces. vLLM keys its compile
caches on its own env vars and config only, so the plugin adds
`STRIX_VLLM_CACHE_KEY` (a digest of `STRIX_DISABLE`, `STRIX_ENABLE` and the
plugin source) to vLLM's cache key; without it, a graph traced with the plugin
off could be replayed with it on.

## int8 LM head

`STRIX_LM_HEAD_W8=<mode>` (unset: bf16) turns the target model's LM head
into symmetric int8 (`python/strix_vllm/lm_head_w8.py`), for A/B runs against
the bf16 head. vLLM computes logits only for the sampled positions, so the head
sees 1 row per sequence in prefill, 1 + drafts per sequence in a verify step
and one per sequence in batched decode: 1-8 rows run `w8a16_skinny_gemm`, more
rows `w8a8_wmma_gemm` (activations quantized per (row, 128-group) in the op).
Scales are absmax per group along K, stored in bf16, and the weight is rounded
against the stored scale.

| mode | group | bf16 weight | Qwen3.8-27B head (248,320 x 5,120) against 2.37 GiB bf16 |
| --- | --- | --- | --- |
| `replace128` | 128 | freed | 1.27 GiB (int8 with 128 B row pad, bf16 + fp32 scales): -1.10 GiB |
| `replace64` | 64 | freed | 1.32 GiB: -1.04 GiB |
| `rescore` | 128 | kept | +1.27 GiB |

- **Error.** On the Qwen3.8-27B head (every 4th 4,096-row chunk) the
  dequantized weight is off by 0.688 % (relative Frobenius) at group 128,
  0.620 % at 64 and 0.552 % at 32; rounding the scale to bf16 after
  quantizing, as `dense_w8` does, gives 0.706 % at 128. Logits of random
  rows follow the weight error (0.696 / 0.627 / 0.559 %).
- **rescore.** Logits come from int8; per row the top
  `STRIX_LM_HEAD_RESCORE_K` (default 64) are recomputed from the gathered bf16
  rows (bf16 products summed in fp32, rounded once, as the bf16 GEMM) and
  scattered back, and every other logit is capped at the smallest recomputed
  one. Greedy argmax equals the bf16 head's whenever the bf16 argmax is in the
  int8 top K. Fixed shapes, no host sync: it runs inside CUDA graphs.
- **Drafts.** Only the target's head converts. A draft that shares it reads
  the int8 head; with a replace mode `draft_head` makes no FP8 copy of it
  (`"quantization": "fp8_per_channel"`), which saves that copy's byte per
  weight as well.
- **After the matmul.** Soft-capping, scaling and the vocabulary cut stay in
  vLLM's `LogitsProcessor`; an fp32 head (`head_dtype`) gets fp32 logits. A
  tied head shares the embeddings' weight, so a replace mode frees nothing
  there.
- **Load check.** The int8 product is compared with bf16 on random rows (1 row
  on the skinny op, 16 on the WMMA op, and the rescored argmax); a head that
  fails keeps bf16 and logs why. The load logs `libstrix: lm_head int8 <mode>
  (<MB> int8 + scales, <MB> bf16 freed)`.

## NPU prefill

On by itself where the NPU is usable (`python/strix_vllm/npu.py`
`unavailable()`): `/dev/accel/accel0` readable and writable, `libstrix_npu.so`
found and an unlimited memlock limit, with `--gpu-memory-utilization` at most
`STRIX_NPU_MAX_UTIL` (0.82). `STRIX_DISABLE=npu` turns it off, `STRIX_ENABLE=npu`
forces it past the memlock and utilization checks. A device that is there but
not usable, or anything that fails when the runtime opens (no `amdxdna`
driver, a library of another ABI, a context the firmware refuses), logs
`libstrix: npu prefill off: <reason>` and leaves every step on the GPU.
Docker: [docker.md](docker.md#npu-prefill).

**What runs where.** The NPU runs int8 x int8 GEMMs with K = 2,560 for whole
layers: Qwen3.8-Flash-Next's GDN `in_proj_qkvz` + `in_proj_ba` (16,480 output
columns) and QSA `qkv_proj` (13,312), and Qwen3.8-27B bf16's GDN `in_proj_qkvz` +
`in_proj_ba`. The GPU quantizes each bank's activations, waits for the chain on
its own stream and turns the int16 result into the bf16 tensors the mixers
read; it runs the rest of the layer meanwhile.

**Bank loop (Flash-Next, `qwen4_exp_npu.py`).** A prefill step of N >=
`STRIX_NPU_MIN_TOKENS` (4,096) tokens — one request or several — is split into
two banks, the first ~N/2 tokens and the rest, each with its own attention /
GDN / QSA metadata (the model state's `prepare_attn` on sliced input batches;
the request slices come from the scheduler's own microbatch slicer, so a
request straddling the boundary appears in both banks, its query truncated to
the tokens each owns — bank B's suffix reads the GDN state bank A wrote — and
whole requests inside a bank are independent; steps carrying draft rows or
whose scheduled tokens do not line up with the token layout stay on the GPU).
Each bank gets its own query bound (`max_query_len`), and the GDN state slots
of the whole step: with prefix caching (and under ReplaySSM) vLLM picks a
request's state block from its sequence length, which would give bank B the
block of the step's last token while bank A wrote the block of its own, so
both banks take the step's (`compute_aligned_state_indices` and
`mamba_get_block_table_tensor` see the step's sequence lengths during the
banks' metadata builds). Layers 0 and 1 (PLE, a convolution across tokens) run
on all rows; from layer 2 on each layer runs bank A, then bank B, while the NPU
computes the other bank's input projection, so the GPU runs none from layer 3
on. `STRIX_NPU_INDEXER=1` also puts the QSA indexer's `index_qk_proj` on the
QSA panels after `qkv_proj` (off by default). A bank's rows past the largest
NPU program size (`STRIX_NPU_SIZES`, up to 8,192) are projected on the GPU
into the same tensor. The step runs eagerly (outside torch.compile); other
steps keep the compiled path.

**Bank loop (Qwen3.8-27B, `qwen3_5_npu.py`).** The same split for a
single-request step. The projections are K = 5,120 wide, so each runs as two
chains over the K halves from two runtimes, each half with its own per-row
activation scale: half 0's epilogue writes the bf16 projection, half 1's adds
its fp32 values to it (one rounding). Only the GDN layers from layer 1 go to
the NPU (47 of the 48; full-attention layers stay on the GPU). The bank loop's
dense regions (each bank's input norm and post-mixer tail) are torch.compiled,
the mixers and NPU calls stay eager (`STRIX_NPU_COMPILE=0` keeps the whole loop
eager). The loop records the draft's hidden states the way the model does, so
it also runs under DFlash 2. The hook patches the Qwen3.5 classes vLLM's
registry loads (`vllm.models.qwen3_5`, per platform) and the older
`vllm.model_executor.models.qwen3_5`. The step splits at the boundary that
covers the most NPU rows (`STRIX_NPU_SIZES`, default 2,048 / 3,072 / 4,096 /
6,144 / 7,168 / 8,192): the served engine chunks prefill at sizes that do not
halve cleanly. Quantized checkpoints (FP8, INT8, AWQ) and any other projection
shape keep the GPU path.

**gemma-4-31B bf16** (`gemma4_npu.py`, the sliding layers' `qkv_proj`, K 5,120
on the NPU and the last 256 on the GPU) is experimental and opt-in only
(`STRIX_ENABLE=npu_gemma`): its bank loop does not match the compiled model,
even with no NPU rows, and is slower than it, so it never turns on by itself. `STRIX_NPU_GPU_ONLY=1` (debug) runs the 27B and gemma
bank loops with every projection on the GPU.

**Numerics.** W8A8 with exact integer sums:

| step | where | rule |
| --- | --- | --- |
| weights | `libstrix_npu.so`, once at open | int8 per output column, fp32 scale `b_scale = absmax / 127`, codes `clamp(rint(w / b_scale), -127, 127)` (`csrc/npu/pack.cpp`) |
| activations | `npu_chain_pack_a` (HIP) | int8 per row, `a_scale = max|x| / 127`, codes `clamp(rint(x / a_scale), -127, 127)`, written straight into the NPU's A arena in its stream layout |
| sums | NPU | exact int32 `S`, stored as int16 `C16 = sat((S + 2^(shift-1)) >> shift)` |
| result | `npu_chain_epilogue` (HIP) | `bf16(((C16 * 2^shift) * a_scale) * b_scale)` in fp32, into the destination tensor at a row / column offset, or added to it in fp32 |

The shift is one per shape. By default (`STRIX_NPU_SHIFT` unset or `auto`) it
is the smallest at which no sum can saturate for any activation codes (127 x
the largest weight column L1 norm over the shape's layers): 9 on both
models. `STRIX_NPU_SHIFT=<n>`, `gdn_in=<n>,qsa_in=<m>` or `rms:<r>` (the smallest
shift that cannot saturate for rows of code RMS <= r) override it, and
`STRIX_NPU_DIAG=<chains>` logs the saturated C16 values and the largest row
code RMS over that many chains. `csrc/npu/c_api.cpp` ("Chain programs") is the
contract; `bench/kernels/npu_proj.py` (Flash-Next) and
`bench/kernels/npu_proj_qwen35.py` (the 27B) check a real layer against an
exact integer model of it.

**The chain GEMM** (`csrc/npu/gemm`, core programs in `csrc/npu/kernels`). One
command computes one panel of 1,200 output columns over all rows; a layer is a
chain of commands that differ only in their B and C buffers (14 panels for
GDN, 12 for QSA). 30 of the 32 AIE2P cores are workers, each 12 slots of 8 rows
x 80 columns against one K chunk of 64 per step (one 8x8x8 int8 VMAC per
cycle); the other two tiles hold a band's activations, which reach every worker
of an array row through the 512-bit core-to-core cascade. Weights stay
resident in the mem tiles for a command, and each worker's int16 rows leave
through its mem tile straight into the row-major C arena. The core programs
are hand-scheduled assembly generated by `gen_gemm_chain.py`, which also
checks them against a timing model; `csrc/npu/gemm/model` simulates the whole
array cycle by cycle. The image builds them with llvm-aie ("Peano", the
Dockerfile's `aie` stage) and `libstrix_npu.so` embeds them.

**The runtime** (`csrc/npu`, C ABI version 3 in `c_api.cpp`) talks to the
`amdxdna` driver directly: it builds the array configuration and the command
streams itself (`csrc/npu/aie`), packs every layer's weights once and pins
them, keeps two banks of A and C arenas registered with the GPU (the hooks
reserve the pinned size in vLLM's startup profile run, so the KV cache is
sized with it counted), and orders the
GPU and the NPU through a submit thread (`prepare / kick / wait / retire` on the
GPU stream). A chain that does not finish within `STRIX_NPU_WATCHDOG_MS`
(1,000) fails its request and turns the NPU off for later steps. Runtime
switches, for diagnosis: `STRIX_NPU_POWER`, `STRIX_NPU_PRIORITY`,
`STRIX_NPU_RELAY` (`poll` / `block`), `STRIX_NPU_QUEUE` (1-4 commands in
flight), `STRIX_NPU_LIB`, `STRIX_NPU_CHAIN_ELF_DIR`, `STRIX_NPU_PCI`,
`STRIX_NPU_PROGRAM_DIR` (programs saved by `npu-gemm --save` instead of the
built-in ones).
`STRIX_NPU_STATS=<file>` (Flash-Next) logs per-chain NPU time and the GPU
window each chain had, for `bench/model/npu_stats.py`. The device tools
(`npu-info`, `npu-loopback`, `npu-gemm`, `npu-dma-bw`) and the bring-up rules
are in [tools/npu/README.md](../tools/npu/README.md).

## The kernel table

`python/strix/registry.py` is the source of truth for what this library can
do: one row per kernel, the geometry it takes (`constraints`) and how it is
built (`spec`: tile, staging, why).

- `strix.kernels()` dumps the table, `strix.ops()` groups it by op.
- `strix.explain(op, **geometry)` says why a shape matches a row or not.
- `strix.select(op, **geometry)` returns the kernel a caller should use, or
  `None` to keep vLLM's own path.
- `strix.geometries(op, *keys)` returns the shape points a family covers.

The plugin builds its dispatch gates from the table rather than repeating
them: `python/strix_vllm/attn.py` reads the (head_dim, GQA) pairs it routes
from `geometries()`, and `tests/test_registry.py` fails if a `torch.ops.strix`
registration has no row.

## Against upstream vLLM

The kernels need no patched vLLM sources: the plugin runs on a stock upstream
build. A few things the recipes use come from the
[strix-vllm](https://github.com/asf0/strix-vllm) fork
instead, which the Docker image ships:

- streaming Qwen3.8-Flash-Next's n-gram table from disk
  ([docker.md](docker.md#recipes));
- serving Qwen4-35B-A3B (`qwen4_moe`, on the Flash-Next code), with its
  n-gram table stored as int8 rows while loading or streamed from disk;
- RecoverSSM for `--use-replayssm` on Qwen3.5-class GDN models (Qwen3.6,
  Qwen3.8-27B): upstream runs ReplaySSM on its Triton path; the fork keeps one
  GDN state per request under speculative decoding and forwards verify and
  commit to the plugin, which supplies the kernels;
- the KV cache layout for draft models: a draft's layers get their own cache
  pool at their own page size instead of padding every page of the target up
  to theirs (with ReplaySSM, the 35B with DFlash 2 goes from 1.45M to 3.92M
  tokens of KV).

`bench/upstream.sh <cmd>` runs a command against a stock upstream checkout
named by `VLLM_UPSTREAM` that has the installed build's `vllm/*.so` copied in
and its own `vllm/_version.py` (the version is part of the compile-cache
key). It also puts the ROCm SDK's bundled `amdsmi` on `PYTHONPATH`, which
upstream needs to detect ROCm on this APU.

## Hardware notes that shaped the kernels

- Rows 4-16 KiB apart read at the same column offset camp on the same DRAM
  channels (4-8x slower). Pad weight row pitch, or order the grid so the
  head / feature index varies fastest.
- Keep staging registers in `ext_vector_type` vectors and check
  `-Rpass-analysis=kernel-resource-usage` for scratch: `uint4` arrays spilled.
- Use `strix::barrier()` for LDS hand-offs (explicit `lgkmcnt(0)`).

## Profiling an architecture

`bench/arch_profile.py` (code in `bench/arch/`) takes a checkpoint folder and
says which layers the model uses, which strix kernel takes each one or why
none does, and how fast each distinct layer runs: with the plugin, with vLLM's
own kernel, and against the hardware floor. It never loads the model in vLLM,
so it also works for an architecture vLLM cannot serve yet.

| command | runs on | does |
| --- | --- | --- |
| `inventory <dir>...` | CPU; plain `python3` on the host | reads `config.json` and the safetensors headers (weights are never read): one row per distinct layer with role, count, shape, format and bytes, the path the plugin gives it at decode and prefill, architecture and checkpoint notes, and every tensor no rule matched |
| `bench <dir>` | the GPU, inside the image | times every distinct layer shape on synthetic tensors and records each result in `profiles/results.db` (phase `arch`) as it arrives, so an interrupted run keeps what it measured |
| `report <name>` | CPU | rebuilds the timing tables from the newest `arch` run of the model (`--run RUN_ID` for another, `--from-json` for a `bench --json` file) and adds the step budget, the gap ranking and the check line |

```sh
python3 bench/arch_profile.py inventory /path/to/models/gemma-4-31B-it
python3 bench/arch_profile.py inventory --summary /path/to/models/*
MODELS=/path/to/models bench/container/run.sh python bench/arch_profile.py bench /models/gemma-4-31B-it
python3 bench/arch_profile.py report gemma-4-31B-it --checkpoint /path/to/models/gemma-4-31B-it
```

- **Paths need torch.** The decode / prefill path columns come from the
  kernel table and the plugin's gates (`bench/arch/coverage.py`), which load
  torch but neither the HIP library nor vLLM. Plain `python3` prints the
  inventory without them and says so once; for the paths run the same command
  in the image (`bench/container/run.sh python bench/arch_profile.py inventory
  /models/<checkpoint>`).
- **`bench` refuses to run outside a container**: HIP initialization reaches
  every GPU it can see. `--allow-host` overrides it.
- **`bench` options**: `--families` (default
  `linear,moe,attn,gdn,qsa,inkling,conv,mla,kda,mhc`: dense linears, MoE
  blocks, softmax attention, Qwen GDN, Qwen4Exp QSA, Inkling 2, short convs,
  multi-head latent attention, Kimi delta attention (Raon's RDA), multi-stream
  hyper-connection sites), `--rows` (default
  1,3,4,8,16,2048,8192), `--depths` (attention and MLA context, default
  2048,32768,131072), `--kv-dtypes` (default `bf16,int8_per_token_head`;
  MLA rows are bf16 only, its latent cache has no int8 layout),
  `--reps` (default 20), `--no-stock`, `--mem-fraction` (the process's GPU
  memory cap, default 0.3), `--layers REGEX` (layer keys), `--json FILE`. One
  GPU job at a time.

### Synthetic weights

Every case feeds random tensors of the checkpoint's shapes and format, laid
out as the plugin's `process_weights_after_loading` leaves them, to the real
entry points. A kernel's time depends on shape, format and layout, not on the
values, so no checkpoint is loaded. The values that do matter are generated
valid: scales finite and in the format's range, MoE routing random top-k over
the checkpoint's experts. Weights smaller than the 32 MB Infinity Cache rotate
over copies so each call reads DRAM, and batches of 16 rows or fewer are timed
under a CUDA graph, as decode runs.

Where this does not hold, the layer is listed but not timed, and the bench
names the scripts that measure it:

- **QSA** (Qwen3.8-Flash-Next): its cost depends on the real token
  selections. `bench/kernels/qsa_union.py` (`--indices` takes dumped real
  selections), `qsa_indexer.py`, `qsa_sparse.py`.
- **Attention pages**: every case uses vLLM's default 64-token page; the
  hybrid models serve larger ones.

Paths that depend on the model code, not only on the format:

- **dense_w8**: where it is on for the architecture (`ARCH_GATED`), the
  strix column of a bf16 linear is its int8 copy at the rows it serves (up
  to 5, or 8 for weights of at least 8M elements) and the floor reads the
  int8 bytes; above, the bf16 GEMM without `gemm_rows` slicing (dense_w8's
  apply bypasses it). Where it is off, the int8 time is in
  `extra["dense_w8_us"]`.
- **Inkling 2**: the port multiplies q, r, gate, sink, k and v as one merged
  `qkvr` weight, so the inventory adds `qkvr` (local layers, one GEMM),
  `qkvr_q` and `qkvr_kv` (full layers: row slices) and takes the checkpoint's
  six tensors out of the budget. These and `wo_ud` run the plugin's
  `inkling2_linear`: int4-g32 copy up to 16 rows (`w4a16_skinny_gemm`), bf16
  above.
  The router weight is read inside the MoE block, and the dynamic conv taps
  (`k_sconv` / `v_sconv.weight_proj`) are a bare `F.linear` dense_w8 does not
  reach. The MoE rows time the plugin's whole `moe_forward` (routing,
  scatter, both GEMMs, SwiGLU, combine) with the router forced onto the
  routing's experts; the relative attention, KV convs, loop controllers and
  short convs are timed on the plugin's and the port's own entry points
  (`bench/arch/inkling.py`). The port's kernels are bf16 only, so int8 KV
  rows have no stock column; the attention-residual mixing is not timed.
- **Raon-1-mini** (`bench/arch/raon.py`): KDA sub-ops (conv, write gate,
  chunk, decode, verify, gated norm) on what the plugin serves (the GDN conv
  and gated norm, `raon1_rda_vscale`, `kda_chunk`, `raon1_kda_decode` with
  the write-gate scale folded in) against Kimi-K3's AMD Triton kernels and
  the torch reference; MLA decode / verify on `mla_decode` against vLLM's
  TRITON_MLA kernel (without it, an `attn_decode` proxy on the same latent),
  prefill per head on attn.py's case; mHC sites on `mhc_post_pre_bf16`
  against their torch sub-ops, the floor the bytes the fused boundary
  moves. A windowed attention row (the DFlash 2 draft's 2,048)
  says how many keys its depth leaves visible: past the window the floor is
  flat.

### Reading the tables

**Backend** (all tables): `hip` is a libstrix kernel; `triton`, `hipblaslt`
and `vllm` mean no HIP kernel runs the layer at that batch; `none` means no
path is known.

Layer table (`inventory`):

| column | holds |
| --- | --- |
| layer | tensor name with the layer index as `N` and `.weight` dropped (`@<type, format or shape>` when two rows would share it) |
| role, count | role in its family; how many layers hold it |
| shape | (N, K) for a linear, (E, N, K) of the up/gate projection for MoE, the main tensor otherwise |
| format, bytes | weight format from the dtype and companion tensors, cross-checked with `quantization_config`; bytes of all instances |
| decode path, prefill path | the kernel and backend, or why no HIP kernel takes it: the kernel table's failing constraint, an architecture gate or "no strix op" |
| note | caveats from the classifier; "not in the step budget" for vision, audio and draft heads |

Timing tables (`bench`, `report`), one per family, one row per layer, batch
and (attention) depth and KV dtype, or (GDN) sub-op:

| column | holds |
| --- | --- |
| strix us | one call on the plugin's path; where the plugin leaves the layer on vLLM's path, vLLM's time with that backend |
| stock us | one call with `STRIX_DISABLE=all` |
| floor us | `read`: the bytes the call must move at 243 GB/s, the measured read bandwidth (`READ_GBPS` in `bench/arch/timing.py`), empty for a prefill attention chunk (compute-bound) and for reads under 1 MiB (launch-bound); `hipblaslt`: hipBLASLt bf16 on the same shape and rows, timed in the run (linears above 16 rows) |
| speedup, vs floor | stock / strix; strix / floor (1.00 is at the floor; a quantized format can go below the hipBLASLt floor) |
| TFLOPS | strix / stock / floor for prefill linears, strix / stock for prefill attention |
| kernel, note | the entry point that ran; why a column is empty |

Step budget (`report`, and at the end of `bench`): per row count and per
attention (depth, KV dtype), the sum over the text and draft layers of one
call's time times the calls a step makes, per family with its share, plugin
and stock. A step of R rows is R sequences of one token at 1, 4 and 16 rows,
one sequence verifying R tokens at the other counts up to 16, and one
sequence's chunk of R tokens above:

| family | one timed call | calls per step |
| --- | --- | --- |
| linear | R activation rows | instances (times loop passes); the LM head counts its 1-row time in a prefill chunk |
| moe | a whole expert pass of one block for R tokens | MoE blocks a token passes |
| attn | R sequences x 1 query (decode), 1 x R queries (verify) or a chunk of R queries, at the line's depth | layers of that type |
| gdn | decode: recurrent step + gated norm; verify: ReplaySSM verify; prefill: chunk + conv + post-conv + gated norm | GDN layers |
| conv | R sequences (decode) or one sequence (prefill); verify is not timed | instances |

A layer without a time at that row count is listed under the table as "not
timed" with its bytes and the reason, never counted as zero. Where the
plugin leaves a layer on vLLM's path the stock time stands in for the
plugin's. The sum leaves out sampling, embeddings, norms, residual adds, the
scheduler and Python.

Gap ranking (`report`): per row count, layers sorted by calls per step x
(time - floor), with the backend: where kernel work pays. Under it, "No HIP
kernel" lists every layer whose path at that row count is Triton, hipBLASLt or
vLLM, with its time against the floor when timed and the coverage reason when
not.

Check line (`report`): when `bench/model/profile_model.py` recorded a
plugin-on `decode_ms` for the same checkpoint, the predicted 1-row decode step
(closest depth, same KV dtype) against the newest measured one, with that
run's commit and depth. The ratio says how much of a real step the synthetic
sum explains.

### Bringing up a new model

1. `inventory` on the host. A non-empty unclassified section lists what is
   new in the architecture: extend the rules (below) until it is empty.
2. `inventory` in the image: the layers whose path is not `hip`, and why, are
   the candidates.
3. `bench` in the image, then `report`: the gap ranking and the "No HIP
   kernel" list say which layer to work on first.
4. Write or extend the kernel ([Adding a kernel](#adding-a-kernel)), then
   `bench --families <family> --layers <key regex>` again and compare.
5. Then the "Testing a model" steps in
   [AGENTS.md](../AGENTS.md#testing-a-model).

### Adding a format or a family

- **Tensor names**: a row in `RULES` in `bench/arch/inventory.py` (name
  pattern, kind, role); first match wins.
- **Format**: its constant in `bench/arch/schema.py`, its companion-tensor
  layout in `inventory.decode_weight` (or `_moe_geometry` for experts), its
  verdict in `bench/arch/coverage.py`, and a strix and a stock path in the
  family module (`linear.py`, `moe.py`).
- **Family**: a module in `bench/arch/` with `FAMILIES` and `cases(layers,
  opts)`, a generator that yields one `Timing` per case and a `Timing` with
  a note instead of raising; add it to `FAMILY_MODULES` in
  `bench/arch_profile.py`, give it a coverage rule, and a multiplier in
  `report.multiplier` if one call is not one instance per step.

## Adding a kernel

1. Profile the checkpoint ([Profiling an architecture](#profiling-an-architecture))
   and start from its gap ranking and "No HIP kernel" list.
2. `csrc/<family>/<entry_point>.hip`, geometry in the name, checks that reject
   a mismatch.
3. Declare and register it in `csrc/torch_ops.cpp`; add a fake impl in
   `python/strix/__init__.py`.
4. Add a row to `python/strix/registry.py`.
5. Test against a torch reference in `tests/`, benchmark against vLLM's
   current kernel in `bench/`.
6. Hook it up in `python/strix_vllm/` behind `select()` with fallback to the
   parent class.
