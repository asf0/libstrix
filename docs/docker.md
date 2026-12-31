# Docker recipes

Compose recipes under `docker/recipes/` run `ghcr.io/asf0/strix-vllm` (`strix-vllm`
fork + `libstrix` + ROCm). Host setup and quick start are in [README](../README.md#docker).

## Recipes

Measured from each recipe's startup log at the default `GPU_UTIL=0.80` (44 of 47
recipes auto-enable XDNA2 NPU prefill; `flint-1.1-gsq-df2` is opt-in via
`STRIX_ENABLE=npu`). Multimodal checkpoints serve images via
`--mm-encoder-attn-backend=TRITON_ATTN`. `✓` = verified text + image answers
(`smoke.py` + `long_prefill` + `long_image` + tool/reasoning parsers).

| recipe | model | weights | KV cache | KV tokens | 131k requests | images |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `qwen4-35b` | Qwen/Qwen4-35B-A3B (disk n-gram table) + dynamic MTP (`[[1,4,3],[5,8,2]]`, NPU on) | 74.6 GiB | 14.9 GiB | 968,037 | 7.4 | ✓ |
| `qwen4-35b-fp8` | Qwen/Qwen4-35B-A3B-FP8 + dynamic MTP (`[[1,4,3],[5,8,2]]`, NPU on) | 59.9 GiB | 29.6 GiB | 1,928,179 | 14.7 | ✓ |
| `qwen4-35b-gsq` | asf0/Qwen4-35B-A3B-GSQ-W4A16 (universal v4.5, baked Depth-5 MTP, `[[1,4,3],[5,8,2]]`, NPU on) | 45.1 GiB | 44.6 GiB | 2,900,954 | 22.1 | ✓ |
| `qwen4-35b-strix-w8` | asf0/Qwen4-35B-A3B-Strix-W8 (baked Depth-5 MTP, `[[1,4,3],[5,8,2]]`, NPU on) | 60.9 GiB | 28.5 GiB | 1,926,758 | 14.7 | ✓ |
| `qwen4-35b-strix-w4` | asf0/Qwen4-35B-A3B-Strix-W4-G16 (baked Depth-5 MTP, `[[1,4,3],[5,8,2]]`, NPU on) | 49.0 GiB | 40.4 GiB | 2,726,297 | 20.8 | ✓ |
| `qwen4-35b-strix-mix` | asf0/Qwen4-35B-A3B-Strix-Mix-H128 (37L LUT16-g16+H128 + 3L INT8+H128 + baked dense overlay & Depth-5 MTP, `[[1,4,3],[5,8,2]]`, NPU on) | 46.7 GiB | 42.6 GiB | 2,771,462 | 21.1 | ✓ |
| `agent-venus-35b-gsq` | asf0/Agent-Venus-35BA3B-GSQ-W4A16 (universal v4.5, native MTP-1, NPU on) | 45.1 GiB | 45.1 GiB | 3,175,592 | 24.2 | ✓ |
| `agent-venus-35b-strix-mix` | asf0/Agent-Venus-35BA3B-Strix-Mix-H128 (LUT16-g16+H128 + baked dense overlay, native MTP-1, NPU on) | 46.7 GiB | 43.1 GiB | 3,034,565 | 23.2 | ✓ |
| `agent-venus-125b-gsq` | asf0/Agent-Venus-125BA6B-GSQ-W4A16 (universal v4.5, disk FP8 PLE, native MTP-1, NPU on) | 77.6 GiB | 8.6 GiB | 545,687 | 4.2 (2.1 @ 262k) | ✓ |
| `agent-venus-125b-strix-mix` | asf0/Agent-Venus-125BA6B-Strix-Mix-H128 (LUT16-g32+H128 + 192 W8+H128 baked overlay, disk FP8 PLE, native MTP-1, NPU on) | 80.8 GiB | 8.6 GiB | 545,687 | 4.2 (2.1 @ 262k) | ✓ |
| `nemochonk-95b` | mistralai/NemoChonk-Nano-95B-A7B-Preview + MTP (2 draft tokens, int4 LM head, NPU on) | 60.7 GiB | 31.2 GiB | 4,824,369 | 36.8 | ✓ |
| `nemochonk-95b-strix-w5` | asf0/NemoChonk-Nano-95B-Strix-W5 (standalone baked GSQ-RCO W5+W8 dense & Depth-5 MTP, `MTP=2`, int4 LM head, NPU on) | 55.9 GiB | 35.6 GiB | 5,509,623 | 42.0 | ✓ |
| `glimmer-1.5-df2` | meta-models/Muse-Glimmer-1.5-30B + meta-models/Muse-Glimmer-1.5-30B-assistant (7 draft tokens + adaptive verification, `dense_w8`, FP8 draft, NPU on, video off) | 83.6 GiB | 4.0 GiB | 383,932 | 2.9 | ✓ |
| `glimmer-1.5-int4-df2` | meta-models/Muse-Glimmer-1.5-30B-INT4 + meta-models/Muse-Glimmer-1.5-30B-INT4-assistant (7 draft tokens + adaptive verification, NPU on) | 19.7 GiB | 60.5 GiB | 5,813,271 | 44.4 | ✓ |
| `glimmer-1.5-gsq-df2` | asf0/Muse-Glimmer-1.5-30B-GSQ-W4A16 (universal W4A16-g32 + W8A16 dense) + FP8 DFlash2 (7 draft tokens + adaptive verification, NPU on) | 30.1 GiB | 51.9 GiB | 4,991,593 | 38.1 | ✓ |
| `glimmer-1.5-strix-w5-df2` | asf0/Muse-Glimmer-1.5-30B-Strix-W5 (standalone baked GSQ-RCO W5+W8 dense, H128) + FP8 DFlash2 (7 draft tokens + adaptive verification, NPU on, video on) | 30.0 GiB | 51.8 GiB | 4,975,228 | 38.0 | ✓ |
| `gemma-4-26b` | google/gemma-4-26B-A4B-it + google/gemma-4-26B-A4B-it-assistant (`STRIX_SUFFIX_CASCADE=e4/1/4`, `W=7`, int4 draft head, bf16 KV, NPU on) | 55.2 GiB | 38.9 GiB | 1,222,160 | 9.3 (4.7 @ 262k) | ✓ |
| `gemma-4-26b-fp8` | RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic + google/gemma-4-26B-A4B-it-assistant (`STRIX_SUFFIX_CASCADE=e4/1/4`, `W=7`, int4 draft head, bf16 KV, NPU on) | 27.6 GiB | 66.5 GiB | 2,091,314 | 16.0 (8.0 @ 262k) | ✓ |
| `gemma-4-26b-gsq` | asf0/gemma-4-26B-A4B-it-GSQ-W4A16 (universal v4.5) + google/gemma-4-26B-A4B-it-assistant (`STRIX_SUFFIX_CASCADE=e4/1/4`, `W=7`, int4 draft head, bf16 KV, NPU on) | 20.4 GiB | 73.7 GiB | 2,319,048 | 17.7 (8.8 @ 262k) | ✓ |
| `gemma-4-31b-df` | google/gemma-4-31B-it + z-lab/gemma-4-31B-it-DFlash (7 draft tokens + adaptive verification, NPU on) | 74.9 GiB | 15.0 GiB | 160,471 | 1.2 | ✓ |
| `gemma-4-31b-fp8-df` | RedHatAI/gemma-4-31B-it-FP8-dynamic + z-lab/gemma-4-31B-it-DFlash (7 draft tokens + adaptive verification, bf16 KV, NPU on) | 35.5 GiB | 48.2 GiB | 263,918 | 2.0 | ✓ |
| `gemma-4-31b-gsq-df` | asf0/gemma-4-31B-it-GSQ-W4A16 (universal W4A16-g32 + W8A16 dense) + z-lab/gemma-4-31B-it-DFlash (7 draft tokens + adaptive verification, bf16 KV, NPU on) | 29.0 GiB | 54.6 GiB | 298,565 | 2.3 | ✓ |
| `gemma-4-31b-strix-mix-df` | asf0/gemma-4-31B-it-Strix-Mix-H128 (standalone baked 3-tier LUT16+W5+W8 H128) + z-lab/gemma-4-31B-it-DFlash (7 draft tokens + adaptive verification, bf16 KV, NPU on) | 26.6 GiB | 56.8 GiB | 311,126 | 2.4 | ✓ |
| `bolt-e4b` | nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 (int4 LM head, text-only, 64k context, NPU on) | 19.0 GiB | 76.6 GiB | 4,342,059 | 66.3 (64k) | text only |
| `bolt-e4b-gsq-w8` | asf0/NVIDIA-Nemotron-3.5-Bolt-E4B-W8A16 (universal W8A16-g128, int4 LM head, text-only, 64k context, NPU on) | 11.1 GiB | 83.9 GiB | 4,758,069 | 72.6 (64k) | text only |
| `cascade-3-30b` | nvidia/Nemotron-Labs-Cascade-3-30B-A3B (int4 LM head, text-only, 128k default context, NPU on) | 62.2 GiB | 33.1 GiB | 9,979,676 | 76.1 | text model |
| `qwen3.6-35b-df2` | Qwen/Qwen3.6-35B-A3B + incoai/Qwen3.6-35B-A3B-DFlash2 (dynamic `[[1,2,7],[3,4,5],[5,8,3]]`, NPU on) | 72.7 GiB | 18.0 GiB | 1,566,622 | 12.0 (6.0 @ 262k) | ✓ |
| `qwen3.6-35b-fp8-df2` | Qwen/Qwen3.6-35B-A3B-FP8 + incoai/Qwen3.6-35B-A3B-DFlash2 (dynamic `[[1,2,7],[3,4,5],[5,8,3]]`, NPU on) | 35.8 GiB | 55.3 GiB | 4,805,973 | 36.7 (18.3 @ 262k) | ✓ |
| `qwen3.6-35b-gsq-df2` | asf0/Qwen3.6-35B-A3B-GSQ-W4A16 (universal v4) + incoai/Qwen3.6-35B-A3B-DFlash2 (dynamic `[[1,2,7],[3,4,5],[5,8,3]]`, NPU on) | 23.4 GiB | 67.7 GiB | 5,885,756 | 44.9 (22.5 @ 262k) | ✓ |
| `qwen3.6-35b-strix-mix-df2` | asf0/Qwen3.6-35B-A3B-Strix-Mix-H128 (37L LUT16-g32+H128 + 3L INT8+H128 + baked dense overlay) + DFlash2 (dynamic `[[1,2,7],[3,4,5],[5,8,3]]`, NPU on) | 23.3 GiB | 67.2 GiB | 5,844,146 | 44.6 (22.3 @ 262k) | ✓ |
| `minicpm-4.7-35b-fp8-ds` | openbmb/MiniCPM-V-4.7-35B-A3B-FP8 + openbmb/MiniCPM-V-4.7-35B-A3B-DSpark (dynamic `[[1,2,5],[3,8,3]]`, NPU on) | 39.7 GiB | 48.5 GiB | 3,114,571 | 23.8 (11.9 @ 262k) | ✓ |
| `minicpm-4.7-35b-gsq-ds` | asf0/MiniCPM-V-4.7-35B-A3B-GSQ-W4A16 (universal v4) + openbmb/MiniCPM-V-4.7-35B-A3B-DSpark (dynamic `[[1,2,5],[3,8,3]]`, NPU on) | 24.6 GiB | 63.7 GiB | 4,091,165 | 31.2 (15.6 @ 262k) | ✓ |
| `minicpm-4.7-35b-strix-mix-ds` | asf0/MiniCPM-V-4.7-35B-A3B-Strix-Mix-H128 (37L LUT16-g32+H128 + 3L INT8+H128 + baked dense overlay) + DSpark (dynamic `[[1,2,5],[3,8,3]]`, NPU on) | 24.5 GiB | 63.5 GiB | 4,076,124 | 31.1 (15.5 @ 262k) | ✓ |
| `flashnext-gsq-df2` | asf0/Qwen3.8-Flash-Next-GSQ-W4A16 (universal v4.5, disk FP8 PLE) + incoai/Qwen3.8-Flash-Next-DFlash2 (4 draft tokens, FP8 draft, int4 LM + draft head, NPU on) | 76.1 GiB | 8.6 GiB | 523,057 | 4.0 (2.0 @ 262k) | ✓ |
| `qwen3.8-27b-df2` | Qwen/Qwen3.8-27B + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens, NPU on) | 56.9 GiB | 33.3 GiB | 942,176 | 7.2 (3.6 @ 262k) | ✓ |
| `qwen3.8-27b-fp8-df2` | Qwen/Qwen3.8-27B-FP8 + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens, NPU on) | 31.7 GiB | 49.4 GiB | 1,400,157 | 10.7 (5.3 @ 262k) | ✓ |
| `qwen3.8-27b-gsq-df2` | asf0/Qwen3.8-27B-GSQ-W4A16 (universal W4A16-g32 + W8A16 dense) + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens, NPU on) | 25.6 GiB | 55.1 GiB | 1,562,069 | 11.9 (6.0 @ 262k) | ✓ |
| `qwen3.8-27b-strix-w5-df2` | Qwen/Qwen3.8-27B + `qwen38-27b-strix-w5-h128.safetensors` overlay (80% W5 + 20% W8 H128) + DFlash2 (7 draft tokens, NPU on) | 26.9 GiB | 53.9 GiB | 1,526,603 | 11.6 (5.8 @ 262k) | ✓ |
| `qwen3.8-27b-strix-mix-df2` | asf0/Qwen3.8-27B-Strix-Mix-H128 (standalone baked 3-tier LUT16+W5+W8 H128) + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens, NPU on) | 24.6 GiB | 56.1 GiB | 1,591,368 | 12.1 (6.1 @ 262k) | ✓ |
| `raon-1-mini-df2` | KRAFTON/Raon-1-mini + KRAFTON/Raon-1-mini-dflash2 (3 draft tokens, int4 draft head, NPU on) | 34.6 GiB | 58.0 GiB | 10,139,471 | 77.4 (38.7 @ 262k) | text model |
| `raon-1-mini-gsq-df2` | asf0/Raon-1-mini-GSQ-W4A16 + KRAFTON/Raon-1-mini-dflash2 (3 draft tokens, int4 LM + draft head, NPU on — temporary CT bf16 panels freed after open) | 22.4 GiB | 72.3 GiB | 12,637,929 | 96.4 (48.2 @ 262k) | text model |
| `inkling-2-mini-df2` | thinkingmachines/Inkling-2-Mini + incoai/Inkling-2-Mini-DFlash2 (7 draft tokens, 8 seqs, `MAX_BATCHED_TOKENS` 8192) | 19.9 GiB | 76.1 GiB | 2,748,548 | 21.0 | ✓ |
| `lfm2.5-24b` | LiquidAI/LFM2.5-24B-A2B (NPU on) | 47.0 GiB | 48.7 GiB | 4,782,821 | 36.5 | text model |
| `lfm2.5-24b-fp8-ds` | LiquidAI/LFM2.5-24B-A2B-FP8 + LiquidAI/LFM2.5-24B-A2B-DSpark (4 draft tokens, NPU on) | 25.1 GiB | 70.0 GiB | 4,573,472 | 34.9 | text model |
| `lfm2.5-24b-gsq-ds` | asf0/LFM2.5-24B-A2B-GSQ-W4A16 (universal v4.5) + LiquidAI/LFM2.5-24B-A2B-DSpark (4 draft tokens, NPU on) | 16.1 GiB | 78.9 GiB | 5,157,765 | 39.4 | text model |
| `flint-1.1-gsq-df2` | asf0/flint-v1.1-GSQ-W4A16 (universal v4.5) + incoai/Flint-DFlash2 (`STRIX_SUFFIX_CASCADE=e4/1/3`, `W=7`, NPU opt-in) | 24.8 GiB | 72.7 GiB | 4,237,908 | 32.3 (16.2 @ 262k) | text model |
| `qwen3-embedding-4b` | Qwen/Qwen3-Embedding-4B (`--runner=pooling`, bf16 KV) | 7.57 GiB | 88.9 GiB | 647,360 | 19.8 (32k) | embedding |

### Overrides & cache

- **Compose `.env` / shell overrides:** `GPU_UTIL` (default 0.80 on all 47 recipes), `KV_CACHE_DTYPE`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `MAX_BATCHED_TOKENS`, `MTP` (`0` = off), `MTP_VOCAB`, `MTP_SCHEDULE` (JSON `num_speculative_tokens_per_batch_size` schedule for MTP recipes, e.g. `[[1,4,3],[5,8,2]]`), `SPEC_TOKENS`, `STRIX_SUFFIX_CASCADE` (dynamic-width GPU suffix → neural tail extension, e.g. `e4/1/4`), `REPLAYSSM` (`1` on Qwen3.6 and Qwen3.8-27B), `SERVED_MODEL_NAME`, `STRIX_DISABLE`, `STRIX_ENABLE` ([kernels.md](kernels.md)), `STRIX_EAGER_PLUGINS`, `STRIX_DENSE_W8_MAX_GB`, `STRIX_MOE_INT8_W8A16`, `STRIX_LM_HEAD_W8`, `STRIX_LM_HEAD_RESCORE_K`, `STRIX_LM_HEAD_W4_MAX_ROWS`, `STRIX_LM_HEAD_W4_MISS`, `STRIX_DRAFT_HEAD_W4`, `STRIX_MISTRAL5_OVERLAY`, `STRIX_MISTRAL5_MTP_OVERLAY`, `STRIX_QWEN4_MTP_OVERLAY`, `STRIX_MUSE_OVERLAY`, `STRIX_QWEN35_OVERLAY`, `STRIX_ABLITERATION_OVERLAY`, `STRIX_OVERLAY_DIR` (default `/models/overlays`; checked before `hf://` auto-download), `EXPECTED_WEIGHTS_SHA` / `STRIX_SKIP_WEIGHTS_SHA` (offline index-file SHA256 drift check on mounted `asf0/*` checkpoints), `STRIX_NPU_RAON`, `STRIX_NPU_MISTRAL5`, `STRIX_NPU_MUSE`, `STRIX_NPU_CASCADE`, `STRIX_NPU_GATEUP_COLS`, `STRIX_NPU_DOWN_COLS`, `STRIX_NPU_OPROJ_COLS`, `STRIX_NPU_QKV_COLS`, `STRIX_NPU_MISTRAL5_OPROJ_COLS`, `STRIX_NPU_QWEN4_MODE`, `STRIX_NPU_SHIFT`, `STRIX_NPU_DIAG`, `HF_TOKEN`, `PARSER_PATH`, `PORT`, `EXTRA_ARGS`.
- **Compile cache (`CACHE`):** Keeps compilation caches across starts (container runs as root, so cleanup uses `sudo`). For temporary bench runs, point `CACHE=/dev/shm/strix-cache` or pass `CACHE_TMPFS=1` to harnesses (`bench/container/common.py` keeps `- /dev/accel:/dev/accel` mounted when `CACHE_TMPFS=1` is set).

### Per-family notes

- **`qwen4-35b*`:** Needs the `strix-vllm` fork (`qwen4_moe` architecture, native `qwen4` tokenizer via `--trust-remote-code` without Jinja templates; pass `reasoning_effort: "none"` to disable thinking). All recipes default to `GPU_UTIL=0.80` (XDNA2 NPU prefill auto-on), dynamic MTP (`MTP=3` with `MTP_SCHEDULE=[[1,4,3],[5,8,2]]`), `MAX_BATCHED_TOKENS=16384`, and `--kv-cache-dtype=fp8`. The `gsq`, `strix-w8`, `strix-w4`, and `strix-mix` checkpoints ship with the Depth-5 distilled MTP head baked directly into their `mtp.*` shards (zero external overlay; stock `bf16`/`fp8` recipes still load `hf://asf0/Qwen4-35B-A3B-Strix-Overlays/qwen4-mtp-d5.safetensors` by default, pass `STRIX_QWEN4_MTP_OVERLAY=` to keep stock MTP). Quantized recipes default `STRIX_LM_HEAD_W8=w4rescore`; `strix-w8` and `strix-mix` set `STRIX_MOE_INT8_W8A16=1` for their INT8 MoE layers. `qwen4-35b-gsq` serves the universal stock-vLLM `compressed-tensors` v4.5 checkpoint (`W4A16-g32` routed experts + `100% W8A16-g128` dense + 3L `W8A16` MoE + FP8 PLE); `qwen4-35b-strix-mix` serves the Strix Halo–exclusive `LUT16-g16 + H128` + baked `W8+H128` dense overlay checkpoint. The n-gram table is FP8 (~20 GB) in GPU memory with full graphs, or streamed from disk for bf16.
- **`agent-venus-*`:** Needs the `strix-vllm` fork (`Qwen4Moe` for 35B-A3B, `Qwen4Exp` for 125B-A6B with disk-offloaded 47.7 GiB FP8 PLE and pinned `8.6 GiB` KV). All four recipes preserve native `MTP=1`, enable `STRIX_LM_HEAD_W8=w4rescore`, and auto-enable XDNA2 NPU prefill (`banks3` 4-bank on 35B, 5-bank on 125B). `*-gsq` serves universal stock-vLLM v4.5 (`compressed-tensors` `W4A16-g32` on 35B / `W4A16-g64` on 125B + `100% W8A16-g128` dense + 3L W8-MoE); `*-strix-mix` serves Strix Halo–exclusive `LUT16+H128` routed experts + baked `W8+H128` dense overlay + `STRIX_MOE_INT8_W8A16=1` on the 3 INT8 MoE layers.
- **`nemochonk-95b*`:** Needs the `strix-vllm` fork (`vllm/models/mistral/mistral5/amd/` ROCm port). Both recipes use `--tokenizer-mode=mistral`, `--config-format=mistral`, `--load-format=mistral`, `--safetensors-load-strategy=lazy`, `GPU_UTIL=0.80` (XDNA2 NPU prefill auto-on, `K=3072`), `MAX_BATCHED_TOKENS=8192`, `MAX_NUM_SEQS=8`, `MTP=2`, `STRIX_LM_HEAD_W8=w4rescore` (or `w2rescore` for the 252 MB int2 head), `mistral` tool/reasoning parsers, and `--kv-cache-dtype=auto` (`fp8_ds_mla` KV). `nemochonk-95b` loads the Depth-5 distilled MTP overlay (`STRIX_MISTRAL5_MTP_OVERLAY=` keeps stock MTP); `nemochonk-95b-strix-w5` serves the standalone baked `GSQ-RCO W5A16-G32 + W8A16` dense + Depth-5 MTP checkpoint.
- **`glimmer-1.5*`:** Needs the `strix-vllm` fork (`fractional_q4` embeddings, load-time vision `int4_affine`/`int8_symmetric` dequant, `use_ij_pos_encoding`). All recipes use `SPEC_TOKENS=7` with `"enable_adaptive_verification": true`, `int8_per_token_head` KV, `muse_glimmer` tool/reasoning parsers, and auto-enabled XDNA2 NPU prefill at `GPU_UTIL=0.80`. BF16 (`glimmer-1.5-df2`) enables `dense_w8,dense_w8_verify` (`STRIX_DENSE_W8_MAX_GB=28`), `fp8_per_channel` DFlash2 draft, `w4rescore` + `STRIX_LM_HEAD_W4_MAX_ROWS=64` + `STRIX_DRAFT_HEAD_W4=128`, and disables video (`--limit-mm-per-prompt={"video": 0}`). `glimmer-1.5-gsq-df2` serves the universal `compressed-tensors` `W4A16-g32 + W8A16` checkpoint; `glimmer-1.5-strix-w5-df2` serves the standalone baked `GSQ-RCO W5+W8` H128 checkpoint (video enabled on both).
- **`gemma-4*`:** All three `gemma-4-26b*` recipes use Google's assistant drafter with `STRIX_SUFFIX_CASCADE=e4/1/4` (`SPEC_TOKENS=7`), `STRIX_DRAFT_HEAD_W4=128`, auto-enabled XDNA2 NPU prefill, and bf16 KV (`auto`). All four `gemma-4-31b*` recipes use z-lab's DFlash (`SPEC_TOKENS=7`) with `"enable_adaptive_verification": true` and auto-enabled XDNA2 NPU prefill (`gemma-4-31b-df` keeps `int8_per_token_head` KV to fit 131k at `GPU_UTIL=0.80`; `fp8`, `gsq`, and `strix-mix` use bf16 KV `auto`). `dense_w8` and `dense_w8_verify` are on by default.
- **`bolt-e4b*`:** Gemma-4-E4B post-train (`Gemma4ForConditionalGeneration`) served text-only (`--language-model-only`), 64k context (`65536`), `gemma4` tool/reasoning parsers, `STRIX_LM_HEAD_W8=w4rescore`, and auto-enabled XDNA2 NPU prefill (`bolt-e4b-gsq-w8` serves universal `W8A16-g128`).
- **`cascade-3-30b`:** NemotronH hybrid Mamba2 / non-gated MoE / attention, served by the fork's native `NemotronHForCausalLM`. BF16 weights with `dense_w8` + `dense_w8_verify`, `STRIX_LM_HEAD_W8=w4rescore`, `int8_per_token_head` attention KV, FP32 Mamba SSM state, native gfx1151 HIP kernels (ReLU² BF16 MoE, `cascade_routing`, Mamba2 conv/SSD, `mamba_gated_rmsnorm_bf16`), and auto-enabled XDNA2 NPU prefill (`K=2688`, `rht2_bf16`, `1.67 GiB` pinned). Default context is 131,072 tokens; prefix caching is off.
- **`qwen3.6-35b*` & `minicpm-4.7-35b*`:** All four `qwen3.6-35b*` recipes use DFlash2 with dynamic batch-size schedule `[[1,2,7],[3,4,5],[5,8,3]]`, `REPLAYSSM=1`, and auto-enabled `banks3` XDNA2 NPU prefill; all three `minicpm-4.7-35b*` recipes use DSpark with dynamic schedule `[[1,2,5],[3,8,3]]` (`SPEC_TOKENS=5`) and auto-enabled `banks3` NPU prefill. Both families include universal `*-gsq-*` (`W4A16-g32` MoE + `W8A16-g128` dense) and Strix Halo–exclusive `*-strix-mix-*` (`37L LUT16-g32+H128 + 3L INT8+H128` + baked dense overlay, `STRIX_MOE_INT8_W8A16=1`).
- **`flashnext-gsq-df2`:** Needs the `strix-vllm` fork to stream its 47.7 GiB FP8 PLE n-gram table from disk (`asf0/Qwen3.8-Flash-Next-GSQ-W4A16` v4.5; `GPU_UTIL=0.80` leaves page cache and auto-enables `banks3` 5-bank NPU prefill). Passes `--hf-overrides={"aux_hidden_state": "hc_mean"}` for `incoai/Qwen3.8-Flash-Next-DFlash2` (`fp8_per_channel` draft, `SPEC_TOKENS=4`), enables `STRIX_LM_HEAD_W8=w4rescore` + `STRIX_DRAFT_HEAD_W4=128`, uses `MAX_BATCHED_TOKENS=16384`, `--kv-cache-dtype=fp8`, pinned `8.6 GiB` KV, and `REPLAYSSM=0`.
- **`qwen3.8-27b*`:** All five recipes (`bf16`, `fp8`, universal `gsq`, overlay `strix-w5` via `STRIX_QWEN35_OVERLAY`, and standalone `strix-mix`) use DFlash2 (`SPEC_TOKENS=7`), `REPLAYSSM=1`, `int8_per_token_head` KV, 262k context, and auto-enabled XDNA2 NPU prefill (4-site Multi-`K` zero-pad on quantized variants).
- **`raon-1-mini*`:** Needs the fork (`Raon1MiniForCausalLM`) and ships `--kv-cache-dtype=int8_per_token_head` on its 7 MLA layers (`584` B/token); `RAON_REASONING_EFFORT` (`none|low|medium|high|xhigh|max`) sets steering globally. Sets `SPEC_TOKENS=3`, `STRIX_DRAFT_HEAD_W4=128` (327 MB), and auto-enables XDNA2 NPU prefill. `raon-1-mini-gsq-df2` runs `asf0/Raon-1-mini-GSQ-W4A16` through `raon1_mini_ct` (`raon_moe_w4_decode` + `moe_gemm_w4a16` WMMA + `STRIX_NPU_RAON_FREE_PANELS=1` freeing the `2.02 GiB` temporary CT bf16 panels right after NPU open).
- **`inkling-2-mini-df2`:** Uses `int8_per_token_head` KV (`STRIX_DISABLE=all` or `inkling2_moe` fails at load), `GPU_UTIL=0.80`, `MAX_BATCHED_TOKENS=8192`, `SPEC_TOKENS=7`, and `INKLING2_CONV_STATE_TAIL=1`.
- **`lfm2.5-24b*`:** BF16, FP8 + DSpark (`SPEC_TOKENS=4`), and universal GSQ-W4A16 v4.5 + DSpark (`SPEC_TOKENS=4`) all auto-enable `lfm2/npu.py` XDNA2 NPU prefill (`K=2048` 3-bank `SC_SWAP=1`, `1.39 GiB` pinned) at `GPU_UTIL=0.80`.
- **`flint-1.1-gsq-df2`:** Needs the fork for Flint support and DFlash2 hidden-state forwarding. Serves universal v4.5 `asf0/flint-v1.1-GSQ-W4A16` + `incoai/Flint-DFlash2` with `STRIX_SUFFIX_CASCADE=e4/1/3` (`SPEC_TOKENS=7`), `glm45` parsers, `int8_per_token_head` KV, and opt-in XDNA2 NPU prefill (`STRIX_ENABLE=npu`, `1.34 GiB` pinned).
- **`qwen3-embedding-4b`:** Text embedding model (`--runner=pooling`, `--convert=embed`, `--kv-cache-dtype=auto` bf16 KV, 32,768-token context, `/v1/embeddings`). Lower `GPU_UTIL` (e.g. `0.20`) when sharing memory alongside another service since weights take only `7.57 GiB`.

### Parsers and default sampling

Recipes configure matching tool-call and reasoning parsers (`minicpm-4.7-35b-*` also sets `--default-chat-template-kwargs` to enable thinking) and `--override-generation-config` defaults:

| family | temperature | top_p | top_k | other |
| --- | ---: | ---: | ---: | --- |
| Qwen4-35B-A3B & Agent-Venus (all) | 1.0 | 0.95 | 20 | |
| NemoChonk-Nano-95B (all) | 1.0 | 1.0 | | min_p 0.005 |
| Muse-Glimmer-1.5 (all) | 1.0 | 0.95 | 64 | |
| gemma-4 (all), Nemotron-3.5-Bolt-E4B (all) | 1.0 | 0.95 | 64 | |
| Nemotron-Labs-Cascade-3-30B-A3B | 1.0 | 0.95 | -1 | nano_v3 reasoning / qwen3_coder tools |
| Qwen3.6-35B-A3B (all) | 1.0 | 0.95 | 20 | presence_penalty 1.5 |
| MiniCPM-V-4.7, Qwen3.8-27B (all), Flash-Next, Flint | 1.0 | 0.95 | 20 | |
| Raon-1-mini (all) | 1.0 | 0.95 | 20 | presence_penalty 1.5 |
| LFM2.5-24B-A2B (all) | 0.1 | | 50 | repetition_penalty 1.05 |

## NPU prefill

Long prefill steps run input/MLP projections on the XDNA2 NPU (`>= 2048` tokens on Qwen4-35B-A3B, Agent-Venus, Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, and MiniCPM-V-4.7-35B-A3B; `>= 1536` on quantized Qwen3.8-27B MLP / `>= 4096` on BF16 Qwen3.8-27B; `>= 1024` on Nemotron-3.5-Bolt-E4B, gemma-4, Raon-1-mini, NemoChonk-Nano-95B, Muse-Glimmer-1.5-30B, Nemotron-Labs-Cascade-3-30B-A3B, LFM2.5-24B-A2B, and opt-in Flint v1.1), while the GPU executes the rest of the layer ([kernels.md#npu-prefill](kernels.md#npu-prefill), [performance.md#npu-prefill](performance.md#npu-prefill)).

- **Automatic:** Enabled across all ten auto-on NPU families (44 of 47 recipes) where `/dev/accel/accel0` is usable (`kernel 7.4+`, `amdxdna`, IOMMU enabled with GPU passthrough, `ulimits: memlock: -1`) and `GPU_UTIL <= 0.82` (`STRIX_NPU_MAX_UTIL`). All recipes ship at `GPU_UTIL=0.80`. Above 0.82 it switches off to stay above the memory guard (`STRIX_ENABLE=npu` forces on or enables opt-in Flint v1.1; `STRIX_DISABLE=npu` disables).
- **Qwen4-35B-A3B & Agent-Venus-35B (`GPU_UTIL=0.80`):** Uses `banks3` (`STRIX_NPU_QWEN4_MODE=auto`, 4 banks, 40 layers of `in_proj`, `shared`, `shared_down` `K=512`, `out_proj`, indexer; `2.55 GiB` pinned, shared H128 on baked H128 overlays).
- **Agent-Venus-125B & Qwen3.8-Flash-Next:** Uses `banks3` (`STRIX_NPU_QWEN4_MODE=auto`, 5 banks, 48 layers of `in_proj`, `shared`, `shared_down` `K=640`, 3-chunk `out_proj`, indexer; `4.60 GiB` pinned, shared H128 on baked H128 overlays) alongside a pinned `8.6 GiB` KV cache budget.
- **Qwen3.6-35B-A3B, MiniCPM-V-4.7-35B-A3B & Qwen3.8-27B:** Qwen3.6 and MiniCPM-V-4.7 (`bf16`, `FP8`, `GSQ-W4A16`, `Strix-Mix-H128`) auto-enable `banks3` (`STRIX_NPU_QWEN35_MODE=auto`, 40 layers of `in_proj`/`qkv` + `shared` + `shared_down` + 2-chunk `out_proj`, `2.21–2.55 GiB` pinned); Qwen3.8-27B pins `4.87 GiB` on BF16 (GDN `in_proj` only) and `13.73 GiB` on quantized `FP8`/`GSQ-W4A16`/`Strix-W5-H128`/`Strix-Mix-H128` (`STRIX_NPU_QWEN35_DENSE_MLP=auto` 4-site zero-pad Multi-`K`, shared H128 on baked overlays).
- **Gemma-4 & Nemotron-3.5-Bolt-E4B (`gemma4/npu.py`):** Auto-enabled at `GPU_UTIL=0.80` on `Bolt-E4B` (`K=2560`, `1.99 GiB` pinned), `gemma-4-26B` (`K=2816` + native `K=2176` `down` + `qkv`, `1.71 GiB` pinned), and `gemma-4-31B` (`8.49 GiB` BF16; `11.57 GiB` quantized 4-site zero-pad Multi-`K`).
- **Nemotron-Labs-Cascade-3-30B-A3B:** Auto-enabled at `GPU_UTIL=0.80` (`K=2688` + `1024` tail, `STRIX_NPU_CASCADE=in_proj,shared,shared_down,qkv`, `1.67 GiB` pinned, `rht2_bf16`).
- **LFM2.5-24B-A2B (`lfm2/npu.py`):** Auto-enabled at `GPU_UTIL=0.80` across `bf16`, `FP8`, and `GSQ-W4A16` (`K=2048` 3-bank `SC_SWAP=1` + unsplit hybrid, `1.39 GiB` pinned, `rht2_bf16`).
- **Raon-1-mini:** Auto-enabled at `GPU_UTIL=0.80` for RDA `in_proj` + shared `gate_up` (`STRIX_NPU_RAON`, default `in_proj,shared`, `1.33 GiB` pinned; `STRIX_NPU_RAON_FREE_PANELS=1` frees the `2.02 GiB` temporary CT panels after open; opt-in `STRIX_NPU_RAON_OPROJ=1` adds 2-chunk `o_proj`).
- **Flint v1.1 (`flint/npu.py`):** Opt-in via `STRIX_ENABLE=npu` (`K=2048` + `1024` `shared_down`, `STRIX_NPU_FLINT=qkv,shared,shared_down,mlp`, `rht2_bf16`, `1.34 GiB` pinned).
- **NemoChonk-Nano-95B:** Auto-enabled at `GPU_UTIL=0.80` for `in_proj`, `shared`, `shared_down`, `mlp`, `mlp_down`, `qkv`, and `down` (`K=3072` + zero-pad `K=1024`, `3.34 GiB` pinned; opt-in `o_proj` via `STRIX_NPU_MISTRAL5_OPROJ_COLS=1200`).
- **Muse-Glimmer-1.5-30B:** Auto-enabled at `GPU_UTIL=0.80` (`K=6656 -> 3x2304`, `priority=-1` `side_stream`, `8.05 GiB` pinned on BF16 and `10.29 GiB` on quantized `GSQ-W4A16`/`Strix-W5`/`INT4` with 5-site Multi-`K` zero-pad; `STRIX_NPU_MUSE=gate_up,out_gate` drops `down`/`o_proj`/`qkv`).

## Memory guard

Because GPU memory is shared host RAM, [entrypoint.sh](../docker/entrypoint.sh) terminates vLLM (`exit 137`) before a kernel OOM-kill if either limit trips (`0` disables):

| variable | default | stops vLLM when |
| --- | ---: | --- |
| `STRIX_MIN_AVAIL_GB` | 9 | host `MemAvailable` falls below this many GB |
| `STRIX_MIN_GPU_FREE_GB` | 14 | free GTT under the cap falls below this many GB |
| `STRIX_AUTO_GPU_UTIL` | 1 | clamps `--gpu-memory-utilization` at startup to fit free GTT/RAM margins (`0` disables; leaves unchanged below `0.50`) |

## Startup

Cold starts read weights into the page cache while vLLM boots via [prefetch.py](../python/strix_vllm/prefetch.py) (`STRIX_PREFETCH=0` disables), cache sized KV plans under `CACHE/vllm/startup_plan/` (`VLLM_ENABLE_STARTUP_PLAN`), skip redundant multimodal encoder profiling when KV size is fixed, free profile activation caches before KV allocation, convert fp16-to-bf16 weight metadata (e.g. AWQ scales) on GPU, store Python `.pyc` bytecode in `CACHE/pycache` (`PYTHONPYCACHEPREFIX=/cache/pycache`) rather than baking it into the image, deduplicate `dense_w8` load-time checks by weight shape (`STRIX_DENSE_W8_CHECK=all` checks every layer), and trim default prefill CUDA graph capture sizes on low-concurrency recipes (`max_num_seqs <= 8` without explicit capture sizes; `STRIX_TRIM_CUDAGRAPHS=0` disables). `STRIX_DISABLE=startup` disables all plugin startup optimizations except prefetch and bytecode caching:

Measured with [startup_profile.py](../bench/container/startup_profile.py) (`strix-vllm:test` on `strix-vllm:compact`, `CACHE=/dev/shm/strix-cache`, default `GPU_UTIL=0.80`):

| recipe | cold | warm |
| --- | ---: | ---: |
| `qwen4-35b-fp8` | — | 52 s |

A/B baseline (`STRIX_PREFETCH=0 STRIX_DISABLE=startup`) vs. plugin startup on (prior image, `GPU_UTIL=0.55` unless noted):

| recipe | cold | cold (`STRIX_PREFETCH=0 STRIX_DISABLE=startup`) | warm | warm (`STRIX_PREFETCH=0 STRIX_DISABLE=startup`) |
| --- | ---: | ---: | ---: | ---: |
| `qwen3.8-27b-fp8-df2` | 269 s | 295 s | 50 s | 81 s |
| `raon-1-mini-df2` (`GPU_UTIL=0.85`) | 244 s | 263 s | 33 s | 36 s |

## Building the image

- **Full image build:** Run `docker/build-and-push.sh` (tags `ghcr.io/asf0/strix-vllm:<libstrix>-<fork>`, plus `:latest` when `PUSH=1`; `STRIX_VLLM_LOCAL=/path/to/strix-vllm` builds a non-pushed `strix-vllm:local` from a local fork checkout; `TOOLCHAIN=<image>` reuses a prebuilt toolchain stage).
- **Fast dev overlay:** `STRIX_VLLM=/path/to/strix-vllm STRIX_C_SO=python/strix/_C.so docker/build-test-image.sh` layers Python / `_C.so` changes onto the base image as `strix-vllm:test` in seconds.
- **Releases:** Pushing tag `vX.Y.Z` triggers `.github/workflows/image.yml` to build `docker/strix-vllm.ref`, publish `ghcr.io/asf0/strix-vllm:X.Y.Z`, and attach `libstrix-recipes-X.Y.Z.zip`.
- **Runtime image trimming:** Keeps only runtime libraries and dependencies needed by the recipes (`pytest`, `opentelemetry-api`, `apache-tvm-ffi`, and slim `mistral-common`/`pycountry` without `data/` or `locales/` stay). Leaves out the build-stage ROCm compiler (`hipcc`/clang/lld), `g++`/static archives/docs, CUDA Triton binaries (~370 MB), `libproton`, `FileCheck`, NVIDIA Helion configs, unreferenced ROCm libraries/kpacks/headers/tools (`libMIOpenCKGroupedConv_gfx1151.so`, unused `.kpack`s, OpenBLAS64, profiler/debugger/hipify/video-decode libs), PyTorch C++ tests and headers, non-kpack ELF debug symbols (`strip --strip-unneeded`), Python `.pyc` bytecode (omitted via `PYTHONDONTWRITEBYTECODE=1` during the build check only and written to `PYTHONPYCACHEPREFIX=/cache/pycache` at runtime when `/cache` is writable), and unused build, cloud, telemetry, plotting, ONNX, video (`opencv-python-headless`), and audio (`scipy`, `torchaudio`) wheels, plus runtime-JIT packages (`tilelang`, `flydsl`, `aiter`). See [Dockerfile](../docker/Dockerfile) if adding them back (e.g. DeepSeek V4 / GLM-5-Next tilelang mHC layers).
