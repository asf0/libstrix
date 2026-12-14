# Docker recipes

Compose recipes under `docker/recipes/` run `ghcr.io/asf0/strix-vllm` (`strix-vllm`
fork + `libstrix` + ROCm). Host setup and quick start are in [README](../README.md#docker).

## Recipes

Measured from each recipe's startup log (`GPU_UTIL=0.85` unless noted).
Multimodal checkpoints serve images via `--mm-encoder-attn-backend=TRITON_ATTN`.
`✓` = verified text + image answers.

| recipe | model | weights | KV cache | KV tokens | 131k requests | images |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `qwen3-embedding-4b` | Qwen/Qwen3-Embedding-4B (`--runner=pooling`, bf16 KV) | 7.57 GiB | 95.1 GiB | 692,544 | 21.1 (32k) | embedding |
| `qwen3.6-35b-a3b` | Qwen/Qwen3.6-35B-A3B + incoai/Qwen3.6-35B-A3B-DFlash2 (7 draft tokens) | 70.5 GiB | 26.0 GiB | 2,259,431 | 17.2 | ✓ |
| `qwen3.6-35b-a3b-fp8-dflash2` | Qwen/Qwen3.6-35B-A3B-FP8 + incoai/Qwen3.6-35B-A3B-DFlash2 (7 draft tokens) | 36.3 GiB | 64.1 GiB | 5,571,600 | 42.5 | ✓ |
| `minicpm-v-4.7-35b-a3b-fp8` | openbmb/MiniCPM-V-4.7-35B-A3B-FP8 + openbmb/MiniCPM-V-4.7-35B-A3B-DSpark (4 draft tokens) | 39.7 GiB | 54.8 GiB | 3,544,360 | 27.0 | ✓ |
| `qwen3.8-27b` | Qwen/Qwen3.8-27B + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens) | 56.3 GiB | 46.1 GiB | 1,306,093 | 10.0 | ✓ |
| `qwen3.8-27b-int8` | lued/Qwen3.8-27B-INT8-W8A16-MTP + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens, 40 seqs) | 34.2 GiB | 67.0 GiB | 1,898,230 | 14.5 | ✓ |
| `qwen3.8-27b-awq-int4` | amd/Qwen3.8-27B-Quark-AWQ-INT4-W4A16 + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens) | 22.9 GiB | 79.2 GiB | 2,243,644 | 17.1 | ✓ |
| `qwen3.8-27b-fp8-dflash2` | Qwen/Qwen3.8-27B-FP8 + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens) | 32.9 GiB | 69.3 GiB | 1,962,995 | 15.0 | ✓ |
| `qwen3.8-flash-next-dflash2` | wtdcode/Qwen3.8-Flash-Next-AWQ-W4A16 (disk n-gram table) + incoai/Qwen3.8-Flash-Next-DFlash2 (4 draft tokens, 8 seqs) | 74.4 GiB | 8.6 GiB | 523,057 | 4.0 | ✓ |
| `qwen4-35b-a3b` | Qwen/Qwen4-35B-A3B (disk n-gram table) + MTP (2 draft tokens, `GPU_UTIL` 0.80, NPU on) | 74.6 GiB | 13.3 GiB | 894,566 | 6.8 | ✓ |
| `qwen4-35b-a3b-fp8` | Qwen/Qwen4-35B-A3B-FP8 + MTP (2 draft tokens, `GPU_UTIL` 0.80, NPU on) | 60.1 GiB | 27.8 GiB | 1,880,883 | 14.4 | ✓ |
| `qwen4-35b-a3b-int8` | asf0/Qwen4-35B-A3B-Strix-W8 + MTP (2 draft tokens, `GPU_UTIL` 0.80, NPU on) | 61.1 GiB | 28.4 GiB | 1,916,928 | 14.6 | ✓ |
| `qwen4-35b-a3b-int4` | asf0/Qwen4-35B-A3B-Strix-W4-G16 + MTP (2 draft tokens, `GPU_UTIL` 0.80, NPU on) | 49.0 GiB | 40.3 GiB | 2,718,105 | 20.7 | ✓ |
| `qwen4-35b-a3b-mixed16` | asf0/Qwen4-35B-A3B-Strix-Mixed16 + MTP (2 draft tokens, `GPU_UTIL` 0.80, NPU on) | 53.8 GiB | 35.5 GiB | 2,398,617 | 18.3 | ✓ |
| `lfm2.5-24b-a2b` | LiquidAI/LFM2.5-24B-A2B | 46.2 GiB | 58.0 GiB | 5,700,771 | 43.5 | text model |
| `lfm2.5-24b-a2b-fp8-dspark` | LiquidAI/LFM2.5-24B-A2B-FP8 + LiquidAI/LFM2.5-24B-A2B-DSpark (4 draft tokens) | 24.1 GiB | 79.7 GiB | 5,207,346 | 39.7 | text model |
| `muse-glimmer-30b-fp8-dflash2` | RedHatAI/Muse-Glimmer-30B-FP8-block + meta-models/Muse-Glimmer-30B-assistant (15 draft tokens) | 36.2 GiB | 65.8 GiB | 6,324,499 | 48.3 | ✓ |
| `flint-fp8` | HawkBearPig/flint-FP8-BF16 + incoai/Flint-DFlash2 (3 draft tokens) | 42.6 GiB | 60.6 GiB | 3,537,247 | 27.0 | text model |
| `inkling-2-mini-dflash2` | thinkingmachines/Inkling-2-Mini + incoai/Inkling-2-Mini-DFlash2 (7 draft tokens, `GPU_UTIL` 0.75, 8 seqs, `MAX_BATCHED_TOKENS` 8192) | 20.3 GiB | 69.4 GiB | 2,505,747 | 19.1 | ✓ |
| `gemma-4-26b-a4b` | google/gemma-4-26B-A4B-it + google/gemma-4-26B-A4B-it-assistant (4 draft tokens, int4 draft head) | 52.8 GiB | 50.0 GiB | 3,098,030 | 23.6 | ✓ |
| `gemma-4-26b-a4b-awq-int4` | cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit + google/gemma-4-26B-A4B-it-assistant (4 draft tokens, int4 draft head) | 18.1 GiB | 84.7 GiB | 5,244,569 | 40.0 | ✓ |
| `gemma-4-26b-a4b-fp8` | RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic + google/gemma-4-26B-A4B-it-assistant (4 draft tokens, int4 draft head) | 26.8 GiB | 75.9 GiB | 4,703,153 | 35.9 | ✓ |
| `gemma-4-31b` | google/gemma-4-31B-it + z-lab/gemma-4-31B-it-DFlash (7 draft tokens) | 62.0 GiB | 40.2 GiB | 429,970 | 3.3 | ✓ |
| `gemma-4-31b-fp8` | RedHatAI/gemma-4-31B-it-FP8-dynamic + z-lab/gemma-4-31B-it-DFlash (7 draft tokens) | 34.8 GiB | 67.4 GiB | 720,490 | 5.5 | ✓ |
| `gemma-4-31b-qat-int4` | google/gemma-4-31B-it-qat-w4a16-ct + z-lab/gemma-4-31B-it-DFlash (3 draft tokens) | 26.6 GiB | 75.4 GiB | 806,026 | 6.1 | ✓ |
| `raon-1-mini-dflash2` | KRAFTON/Raon-1-mini + KRAFTON/Raon-1-mini-dflash2 (3 draft tokens, int4 draft head) | 35.2 GiB | 66.4 GiB | 11,602,299 | 88.5 | text model |
| `nemotron-3.5-bolt-e4b` | nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 (int4 LM head, text-only, 64k context) | 14.7 GiB | 89.2 GiB | 5,058,910 | 77.2 (64k) | text only |

### Overrides & cache

- **Compose `.env` / shell overrides:** `GPU_UTIL` (default 0.85; 0.80 on Qwen4, 0.75 on Inkling 2 Mini), `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `MAX_BATCHED_TOKENS`, `MTP` (`0` = off), `SPEC_TOKENS`, `REPLAYSSM` (`1` on Qwen3.6 and Qwen3.8-27B), `SERVED_MODEL_NAME`, `STRIX_DISABLE`, `STRIX_ENABLE` ([kernels.md](kernels.md)), `STRIX_MOE_INT8_W8A16`, `STRIX_LM_HEAD_W8`, `STRIX_LM_HEAD_RESCORE_K`, `STRIX_LM_HEAD_W4_MISS`, `STRIX_DRAFT_HEAD_W4`, `STRIX_NPU_RAON`, `STRIX_NPU_QWEN4_MODE`, `STRIX_NPU_SHIFT`, `STRIX_NPU_DIAG`, `HF_TOKEN`, `PORT`, `EXTRA_ARGS`.
- **Compile cache (`CACHE`):** Keeps compilation caches across starts (container runs as root, so cleanup uses `sudo`). For temporary bench runs, point `CACHE=/dev/shm/strix-cache` or pass `CACHE_TMPFS=1` to harnesses (note: `CACHE_TMPFS=1` overrides `volumes:` in compose, dropping `- /dev/accel:/dev/accel` — omit `CACHE_TMPFS=1` when testing XDNA2 NPU prefill).

### Per-family notes

- **`qwen3-embedding-4b`:** Text embedding model (`--runner=pooling`, `--convert=embed`, `--kv-cache-dtype=auto` bf16 KV, 32,768-token context, `/v1/embeddings`). Lower `GPU_UTIL` (e.g. `0.20`) when sharing memory alongside another service since weights take only `7.57 GiB`.

- **`qwen3.8-flash-next-dflash2`:** Needs the `strix-vllm` fork to stream its 102 GB n-gram table from disk (must use AWQ W4A16; `GPU_UTIL=0.85` leaves page cache). Uses `MAX_BATCHED_TOKENS=16384`, `--kv-cache-dtype=fp8`, `REPLAYSSM=0`, and requires `gdn_conv` enabled (`STRIX_DISABLE=all` fails at startup).
- **`qwen4-35b-a3b*`:** Needs the `strix-vllm` fork (`qwen4_moe` architecture, native `qwen4` tokenizer via `--trust-remote-code` without Jinja templates; pass `reasoning_effort: "none"` to disable thinking). All five recipes default to `GPU_UTIL=0.80` (XDNA2 NPU prefill auto-on), `MTP=2`, and `--kv-cache-dtype=fp8`; `int4` and `mixed16` also default `STRIX_LM_HEAD_W8=w4rescore`, while `int8` (`asf0/Qwen4-35B-A3B-Strix-W8`, calibrated H128 + FP8 PLE; pass `STRIX_MOE_INT8_W8A16=0` for W8A8) and `mixed16` (`asf0/Qwen4-35B-A3B-Strix-Mixed16`, 16 layers int8 + 24 layers W4-G16) set `STRIX_MOE_INT8_W8A16=1` (`int4` serves `asf0/Qwen4-35B-A3B-Strix-W4-G16`, GPTQ group-16 + H128 + Gaussian LUT16). At `GPU_UTIL=0.85` (NPU off), KV grows to `37.7 / 44.9 / 49.6 GiB` (`19.4 / 23.1 / 25.6` 131k reqs) on `int8` / `mixed16` / `int4`. The n-gram table is FP8 (~20 GB) in GPU memory with full graphs, or streamed from disk for bf16 (`"table_dtype": "int8"` fits bf16 weights + int8 table in GPU memory at ~19.4 GiB without MTP).
  - Quantization from `Qwen/Qwen4-35B-A3B`: `Strix-W8` via `bench/model/quant_w8a8.py`; `Strix-W4-G16` via `bench/model/quant_w4a16.py` + `bench/model/capture_moe_inputs.py`.
- **`flint-fp8` & `lfm2.5-24b-a2b-fp8-dspark`:** Need the fork for Flint support and hidden-state forwarding to DFlash/DSpark drafts.
- **`gemma-4*`:** All three `gemma-4-26b-a4b*` recipes (`gemma-4-26b-a4b`, `gemma-4-26b-a4b-awq-int4`, `gemma-4-26b-a4b-fp8`) use Google's assistant drafter (`SPEC_TOKENS=4`) + `STRIX_DRAFT_HEAD_W4=128` (`132 MB`). `STRIX_ENABLE=dense_w8` opts into int8 decode copies (up to `STRIX_DENSE_W8_MAX_GB`, default 12 GB).
- **`inkling-2-mini-dflash2`:** Uses `int8_per_token_head` KV (`STRIX_DISABLE=all` or `inkling2_moe` fails at load), `GPU_UTIL=0.75`, `MAX_BATCHED_TOKENS=8192`, and `INKLING2_CONV_STATE_TAIL=1`.
- **`raon-1-mini-dflash2`:** Needs the fork (`Raon1MiniForCausalLM`) and ships `--kv-cache-dtype=int8_per_token_head` on its 7 MLA layers (`584` B/token); `RAON_REASONING_EFFORT` (`none|low|medium|high|xhigh|max`) sets steering globally (`none` also needs `"chat_template_kwargs": {"enable_thinking": false}`). Sets `SPEC_TOKENS=3` and `STRIX_DRAFT_HEAD_W4=128` (327 MB).
- **`nemotron-3.5-bolt-e4b`:** Gemma-4-E4B post-train (`Gemma4ForConditionalGeneration`) served text-only (`--language-model-only`), 64k context (`65536`), `gemma4` tool/reasoning parsers, and `STRIX_LM_HEAD_W8=w4rescore` (`346 MB` int4 LM head). `STRIX_ENABLE=dense_w8` opts into int8 decode copies.

### Parsers and default sampling

Recipes configure matching tool-call and reasoning parsers (`minicpm-v-4.7-35b-a3b-fp8` also sets `--default-chat-template-kwargs` to enable thinking) and `--override-generation-config` defaults (Muse-Glimmer stays greedy):

| family | temperature | top_p | top_k | other |
| --- | ---: | ---: | ---: | --- |
| Qwen3.6-35B-A3B (all) | 1.0 | 0.95 | 20 | presence_penalty 1.5 |
| MiniCPM-V-4.7, Qwen3.8-27B (all), Flash-Next, Qwen4-35B-A3B (all), Flint | 1.0 | 0.95 | 20 | |
| LFM2.5-24B-A2B (all) | 0.1 | | 50 | repetition_penalty 1.05 |
| gemma-4 (all), Nemotron-3.5-Bolt-E4B | 1.0 | 0.95 | 64 | |
| Raon-1-mini | 1.0 | 0.95 | 20 | presence_penalty 1.5 |

## NPU prefill

Long prefill steps run input projections on the XDNA2 NPU (`>= 4096` tokens on Qwen3.8-Flash-Next and Qwen3.8-27B bf16; `>= 2048` on Qwen4-35B-A3B; `>= 1024` opt-in on Raon-1-mini), while the GPU executes the rest of the layer ([kernels.md#npu-prefill](kernels.md#npu-prefill), [performance.md#npu-prefill](performance.md#npu-prefill)).

- **Automatic:** Enabled where `/dev/accel/accel0` is usable (`kernel 7.4+`, `amdxdna`, IOMMU enabled with GPU passthrough, `ulimits: memlock: -1`) and `GPU_UTIL <= 0.82` (`STRIX_NPU_MAX_UTIL`). Above 0.82 it switches off to stay above the memory guard (`STRIX_ENABLE=npu` forces on; `STRIX_DISABLE=npu` disables).
- **Qwen4-35B-A3B (`GPU_UTIL=0.80`):** Uses `banks3` (`STRIX_NPU_QWEN4_MODE=auto`) across 40 layers (`in_proj`, `shared`, `out_proj`, optional indexer; `2.24 GiB` pinned).
- **Flash-Next, Qwen3.8-27B & Qwen3.6:** Flash-Next pins `2.77 GiB` alongside a pinned `KV_CACHE_BYTES` budget (`8.6 GiB` KV); Qwen3.8-27B (`bf16`, `FP8`, `INT8`, `AWQ-INT4`) pins `4.87 GiB` (`37.36 GiB` KV at `GPU_UTIL=0.82` on bf16, vs `43.34 GiB` NPU off); Qwen3.6-35B-A3B (`K=2048`) pins `1.27 GiB` across 29 GDN layers (`GPU_UTIL <= 0.82` or `STRIX_ENABLE=npu`).
- **Raon-1-mini (opt-in):** `STRIX_ENABLE=npu` enables RDA `in_proj` + shared `gate_up` (`STRIX_NPU_RAON`, default `in_proj,shared`, `1.33 GiB` pinned).

## Memory guard

Because GPU memory is shared host RAM, [entrypoint.sh](../docker/entrypoint.sh) terminates vLLM (`exit 137`) before a kernel OOM-kill if either limit trips (`0` disables):

| variable | default | stops vLLM when |
| --- | ---: | --- |
| `STRIX_MIN_AVAIL_GB` | 9 | host `MemAvailable` falls below this many GB |
| `STRIX_MIN_GPU_FREE_GB` | 14 | free GTT under the cap falls below this many GB |

## Startup

Cold starts read weights into the page cache while vLLM boots via [prefetch.py](../python/strix_vllm/prefetch.py) (`STRIX_PREFETCH=0` disables), cache sized KV plans under `CACHE/vllm/startup_plan/` (`VLLM_ENABLE_STARTUP_PLAN`), skip redundant multimodal encoder profiling when KV size is fixed, free profile activation caches before KV allocation, convert fp16-to-bf16 weight metadata (e.g. AWQ scales) on GPU, store Python `.pyc` bytecode in `CACHE/pycache` (`PYTHONPYCACHEPREFIX=/cache/pycache`) rather than baking it into the image, deduplicate `dense_w8` load-time checks by weight shape (`STRIX_DENSE_W8_CHECK=all` checks every layer), and trim default prefill CUDA graph capture sizes on low-concurrency recipes (`max_num_seqs <= 8` without explicit capture sizes; `STRIX_TRIM_CUDAGRAPHS=0` disables). `STRIX_DISABLE=startup` disables all plugin startup optimizations except prefetch and bytecode caching:

Measured with [startup_profile.py](../bench/container/startup_profile.py) (`strix-vllm:test` on `strix-vllm:compact`, `CACHE=/dev/shm/strix-cache`, default `GPU_UTIL=0.80`):

| recipe | cold | warm |
| --- | ---: | ---: |
| `qwen4-35b-a3b-fp8` | — | 52 s |

A/B baseline (`STRIX_PREFETCH=0 STRIX_DISABLE=startup`) vs. plugin startup on (prior image, `GPU_UTIL=0.55` unless noted):

| recipe | cold | cold (`STRIX_PREFETCH=0 STRIX_DISABLE=startup`) | warm | warm (`STRIX_PREFETCH=0 STRIX_DISABLE=startup`) |
| --- | ---: | ---: | ---: | ---: |
| `qwen3.8-27b-fp8-dflash2` | 269 s | 295 s | 50 s | 81 s |
| `gemma-4-26b-a4b-awq-int4` | 172 s | 215 s | 55 s | 87 s |
| `raon-1-mini-dflash2` (`GPU_UTIL=0.85`) | 244 s | 263 s | 33 s | 36 s |

## Building the image

- **Full image build:** Run `docker/build-and-push.sh` (tags `ghcr.io/asf0/strix-vllm:<libstrix>-<fork>`, plus `:latest` when `PUSH=1`; `STRIX_VLLM_LOCAL=/path/to/strix-vllm` builds a non-pushed `strix-vllm:local` from a local fork checkout; `TOOLCHAIN=<image>` reuses a prebuilt toolchain stage).
- **Fast dev overlay:** `STRIX_VLLM=/path/to/strix-vllm STRIX_C_SO=python/strix/_C.so docker/build-test-image.sh` layers Python / `_C.so` changes onto the base image as `strix-vllm:test` in seconds.
- **Releases:** Pushing tag `vX.Y.Z` triggers `.github/workflows/image.yml` to build `docker/strix-vllm.ref`, publish `ghcr.io/asf0/strix-vllm:X.Y.Z`, and attach `libstrix-recipes-X.Y.Z.zip`.
- **Runtime image trimming:** Keeps only runtime libraries and dependencies needed by the recipes (`pytest`, `opentelemetry-api`, `apache-tvm-ffi`, and slim `mistral-common`/`pycountry` without `data/` or `locales/` stay). Leaves out the build-stage ROCm compiler (`hipcc`/clang/lld), `g++`/static archives/docs, CUDA Triton binaries (~370 MB), `libproton`, `FileCheck`, NVIDIA Helion configs, unreferenced ROCm libraries/kpacks/headers/tools (`libMIOpenCKGroupedConv_gfx1151.so`, unused `.kpack`s, OpenBLAS64, profiler/debugger/hipify/video-decode libs), PyTorch C++ tests and headers, non-kpack ELF debug symbols (`strip --strip-unneeded`), Python `.pyc` bytecode (omitted via `PYTHONDONTWRITEBYTECODE=1` during the build check only and written to `PYTHONPYCACHEPREFIX=/cache/pycache` at runtime when `/cache` is writable), and unused build, cloud, telemetry, plotting, ONNX, video (`opencv-python-headless`), and audio (`scipy`, `torchaudio`) wheels, plus runtime-JIT packages (`tilelang`, `flydsl`, `aiter`). See [Dockerfile](../docker/Dockerfile) if adding them back (e.g. DeepSeek V4 / GLM-5-Next tilelang mHC layers).
