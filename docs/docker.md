# Docker recipes

`docker/recipes/` has one compose file per tested model, all built on
`ghcr.io/asf0/strix-vllm` (the strix-vllm fork, this plugin and ROCm). Host
setup and the quick start are in the [README](../README.md#docker).

## Recipes

Memory at the default `GPU_UTIL=0.85`, from each recipe's startup log: the
weights, the KV cache left after them, and how many full 131k-token requests
that cache holds at once. Multimodal checkpoints serve images
(`--mm-encoder-attn-backend=TRITON_ATTN`); the vision encoder and its input
budget take 1-2 GiB of KV. Every recipe marked ✓ answered a text and an image
request in this configuration.

| recipe | model | weights | KV cache | KV tokens | 131k requests | images |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `qwen3.6-35b-a3b` | Qwen/Qwen3.6-35B-A3B + incoai/Qwen3.6-35B-A3B-DFlash2 (7 draft tokens) | 70.5 GiB | 26.0 GiB | 2,318,802 | 17.7 | ✓ |
| `qwen3.6-35b-a3b-w8a8` | Avesed/Qwen3.6-35B-A3B-INT8-W8A8 + incoai/Qwen3.6-35B-A3B-DFlash2 (7 draft tokens) | 37.4 GiB | 58.9 GiB | 5,247,142 | 40.0 | ✓ |
| `qwen3.6-35b-a3b-fp8-dflash2` | Qwen/Qwen3.6-35B-A3B-FP8 + incoai/Qwen3.6-35B-A3B-DFlash2 (7 draft tokens) | 36.0 GiB | 60.6 GiB | 5,400,592 | 41.2 | ✓ |
| `sage-a1.5-fp8` | InternScience/Sage-A1.5-FP8 + incoai/Qwen3.6-35B-A3B-DFlash2 (7 draft tokens) | 36.9 GiB | 54.4 GiB | 4,315,878 | 32.9 | ✓ |
| `minicpm-v-4.7-35b-a3b-fp8` | openbmb/MiniCPM-V-4.7-35B-A3B-FP8 + openbmb/MiniCPM-V-4.7-35B-A3B-DSpark (4 draft tokens) | 37.0 GiB | 54.7 GiB | 3,570,619 | 27.2 | ✓ |
| `qwen3.8-27b` | Qwen/Qwen3.8-27B + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens) | 55.2 GiB | 47.1 GiB | 1,359,381 | 10.4 | ✓ |
| `qwen3.8-27b-int8` | lued/Qwen3.8-27B-INT8-W8A16-MTP + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens, 40 sequences) | 32.5 GiB | 69.0 GiB | 1,988,841 | 15.2 | ✓ |
| `qwen3.8-27b-awq-int4` | amd/Qwen3.8-27B-Quark-AWQ-INT4-W4A16 + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens) | 21.2 GiB | 81.0 GiB | 2,337,319 | 17.8 | ✓ |
| `qwen3.8-27b-awq-mxfp4` | amd/Qwen3.8-27B-Quark-AWQ-MXFP4 + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens, not benchmarked) | 20.8 GiB | 81.6 GiB | 2,354,586 | 18.0 | ✓ |
| `qwen3.8-27b-fp8-dflash2` | Qwen/Qwen3.8-27B-FP8 + incoai/Qwen3.8-27B-DFlash2 (7 draft tokens) | 30.0 GiB | 72.1 GiB | 2,081,454 | 15.9 | ✓ |
| `qwen3.8-flash-next-dflash2` | wtdcode/Qwen3.8-Flash-Next-AWQ-W4A16 (n-gram table streamed from disk) + incoai/Qwen3.8-Flash-Next-DFlash2 (4 draft tokens, 8 sequences) | 75.5 GiB | 8.6 GiB | 530,529 | 4.0 | ✓ |
| `qwen4-35b-a3b` | Qwen/Qwen4-35B-A3B (n-gram table streamed from disk) + its MTP head (2 draft tokens) | 75.1 GiB | 22.5 GiB | 1,559,420 | 11.9 | ✓ |
| `qwen4-35b-a3b-w8a8` | Qwen4-35B-A3B W8A8 (local conversion) + its MTP head (2 draft tokens) | 58.6 GiB | 38.8 GiB | 2,683,615 | 20.5 | ✓ |
| `qwen4-35b-a3b-fp8` | Qwen/Qwen4-35B-A3B-FP8 + its MTP head (2 draft tokens) | 60.2 GiB | 37.1 GiB | 2,565,986 | 19.6 | ✓ |
| `lfm2.5-24b-a2b` | LiquidAI/LFM2.5-24B-A2B | 46.2 GiB | 58.1 GiB | 5,709,883 | 43.6 | text model |
| `lfm2.5-24b-a2b-fp8-dspark` | LiquidAI/LFM2.5-24B-A2B-FP8 + LiquidAI/LFM2.5-24B-A2B-DSpark (4 draft tokens) | 24.1 GiB | 79.5 GiB | 5,198,129 | 39.7 | text model |
| `muse-glimmer-30b-fp8-dflash2` | RedHatAI/Muse-Glimmer-30B-FP8-block + meta-models/Muse-Glimmer-30B-assistant (15 draft tokens) | 36.2 GiB | 64.8 GiB | 6,231,033 | 47.5 | ✓ |
| `flint-fp8` | HawkBearPig/flint-FP8-BF16 + incoai/Flint-DFlash2 (3 draft tokens) | 42.9 GiB | 60.1 GiB | 3,509,994 | 26.8 | text model |
| `inkling-2-mini-dflash2` | thinkingmachines/Inkling-2-Mini + incoai/Inkling-2-Mini-DFlash2 (7 draft tokens; `GPU_UTIL` 0.75; 8 sequences; `MAX_BATCHED_TOKENS` 8192; `bench-inkling-2-mini` is the 32k benchmark variant with no external draft: it speculates with the checkpoint's own DSpark head, 2 tokens at 1 request and none at 2+) | 21.4 GiB | 68.5 GiB | 2,472,806 | 18.9 | ✓ |
| `gemma-4-26b-a4b` | google/gemma-4-26B-A4B-it + z-lab/gemma-4-26B-A4B-it-DFlash (3 draft tokens) | 52.8 GiB | 49.0 GiB | 2,400,460 | 18.3 | ✓ |
| `gemma-4-26b-a4b-awq-int4` | cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit + z-lab/gemma-4-26B-A4B-it-DFlash (7 draft tokens) | 17.7 GiB | 84.1 GiB | 4,124,055 | 31.5 | ✓ |
| `gemma-4-26b-a4b-fp8` | RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic + z-lab/gemma-4-26B-A4B-it-DFlash (3 draft tokens) | 27.1 GiB | 74.9 GiB | 3,672,337 | 28.0 | ✓ |
| `gemma-4-31b` | google/gemma-4-31B-it + z-lab/gemma-4-31B-it-DFlash (7 draft tokens) | 62.0 GiB | 39.0 GiB | 416,920 | 3.2 | ✓ |
| `gemma-4-31b-fp8` | RedHatAI/gemma-4-31B-it-FP8-dynamic + z-lab/gemma-4-31B-it-DFlash (7 draft tokens) | 34.8 GiB | 66.3 GiB | 709,391 | 5.4 | ✓ |
| `gemma-4-31b-mxfp4` | amd/gemma-4-31B-it-MXFP4 + z-lab/gemma-4-31B-it-DFlash (3 draft tokens) | 20.7 GiB | 80.8 GiB | 864,220 | 6.6 | text only |
| `gemma-4-31b-qat-int4` | google/gemma-4-31B-it-qat-w4a16-ct + z-lab/gemma-4-31B-it-DFlash (3 draft tokens) | 26.6 GiB | 74.3 GiB | 794,025 | 6.1 | ✓ |
| `raon-1-mini` | KRAFTON/Raon-1-mini (bf16 KV) | 33.1 GiB | 69.8 GiB | 8,563,370 | 65.3 | text model |
| `raon-1-mini-dflash2` | KRAFTON/Raon-1-mini + KRAFTON/Raon-1-mini-dflash2 (3 draft tokens, int4 draft head; bf16 KV) | 35.3 GiB | 66.4 GiB | 6,653,831 | 50.8 | text model |

Rows for recipes that gained a draft after their last smoke run still show the
no-draft weights/KV numbers; they are re-measured at the next smoke.

Overrides go in `.env` or the shell: `GPU_UTIL` (default 0.85), `MAX_MODEL_LEN`,
`MAX_NUM_SEQS`, `MAX_BATCHED_TOKENS`, `MTP` (draft tokens, `0` = off),
`SPEC_TOKENS` (DFlash and DSpark draft tokens), `REPLAYSSM` (`1` = one GDN state per
request when speculating; on in the Qwen3.6, Sage-A1.5 and Qwen3.8-27B
recipes), `SERVED_MODEL_NAME`, `STRIX_DISABLE`,
`STRIX_ENABLE` (see [kernels.md](kernels.md)), `STRIX_LM_HEAD_W8`
(`replace128`, `replace64` or `rescore`: an int8 LM head, see
[kernels.md](kernels.md#int8-lm-head)) with `STRIX_LM_HEAD_RESCORE_K`
(default 64), `HF_TOKEN`, `PORT`, and `EXTRA_ARGS` (appended to `vllm serve`). `CACHE` keeps the compile
caches, so later starts skip recompiling; the container runs as root, so
removing it needs `sudo`. For local test runs that should not write compile
artifacts to the SSD, point `CACHE` at a tmpfs directory such as
`/dev/shm/strix-cache`; `bench/container/run.sh` and the Python harness also
take `CACHE_TMPFS=1`, which mounts a sized tmpfs (`CACHE_SIZE`, default 8g)
for the container only. Models must be present under `MODELS` with a tmpfs: a
Hugging Face download will not fit.

`qwen3.8-flash-next-dflash2` needs the strix-vllm fork: its 102 GB n-gram
(engram) table does not fit next to the weights, so the fork streams it from
disk
([engram docs](https://github.com/asf0/strix-vllm/blob/gfx1151/docs/features/engram.md#disk-offload)).
Use the AWQ W4A16 checkpoint; bf16 does not fit.

- `GPU_UTIL=0.85` leaves page cache for the table rows; lower prefills slower.
  0.88 holds more KV but leaves only about 11 GiB of host memory free, 2 GiB
  above the memory guard.
- 16k prefill chunks (`MAX_BATCHED_TOKENS`) are the measured best.
- Speculation runs with the incoai/Qwen3.8-Flash-Next-DFlash2 draft: 1.95x
  for one request and 1.42x with 8 at once at the default 4 draft tokens
  ([speculative decoding](performance.md#speculative-decoding)).
  `REPLAYSSM` stays off: the fork accepts `--use-replayssm` on this model
  code (upstream #62004), but it is not measured here, and on ROCm it would
  take vLLM's Triton ReplaySSM path, not libstrix's GDN RecoverSSM kernels.
- Keep `gdn_conv` enabled: with vLLM's own GDN causal conv this model fails at
  startup, so `STRIX_DISABLE=all` does not run.
- fp8 KV (`--kv-cache-dtype=fp8`, unit scales): vLLM's fp8 QSA cache, which
  libstrix casts to bf16 per request for its union prefill kernel, at the
  bf16 kernel's speed (vLLM's own fp8 kernel is 4-7.6x slower per layer).
  KLD 0.0225 against bf16 KV at 2k
  ([checkpoint notes](performance.md#checkpoint-notes)).

The `qwen4-35b-a3b` recipes need the strix-vllm fork: it serves the
`qwen4_moe` architecture with its Qwen3.8-Flash-Next code (QSA attention, GDN,
hyper-connections, the n-gram table) and loads the table as int8 or from disk.
They load the checkpoint's own tokenizer with `--trust-remote-code`; vLLM then
uses its `qwen4` tokenizer mode and native chat encoder (no Jinja template,
so `--chat-template` does not apply), with the `qwen4` tool and reasoning
parsers. Thinking is turned off per request with `reasoning_effort: "none"`.

- Speculation runs with the checkpoint's MTP head, `MTP=2` by default: at 1
  and 8 requests it is faster than no draft, than MTP 3 and than the
  RadixArk/Qwen4-35B-A3B-Dflash2 draft, and it adds the head's own prefill
  pass to every prompt
  ([appendix](performance.md#appendix-qwen4-35b-a3b)).
- n-gram table: FP8 (about 20 GB) and int8 (about 21 GB, W8A8) in GPU memory,
  with full CUDA graphs. The bf16 table (38 GiB) is streamed from disk, which
  leaves room for KV and the MTP head but runs piecewise graphs only;
  `'--engram-config={"disk_offload": false, "cpu_offload": false, "table_dtype": "int8"}'`
  instead stores it as int8 rows while loading (19.4 GiB): full graphs, but
  little room for KV (2.09 GiB, 153,506 tokens, at `GPU_UTIL=0.78` without
  the MTP head)
  ([checkpoint notes](performance.md#checkpoint-notes)).
- The W8A8 folder is not on the Hub: build it from Qwen/Qwen4-35B-A3B with
  `bench/model/quant_w8a8.py --src /models/Qwen4-35B-A3B --dst /models/Qwen4-35B-A3B-W8A8`
  (no calibration data).
- At the default `GPU_UTIL=0.85` host `MemAvailable` falls to 12-14 GiB
  during startup, above the [memory guard](#memory-guard).

`flint-fp8` and `lfm2.5-24b-a2b-fp8-dspark` need the
strix-vllm fork: it runs Flint on ROCm, and hands Flint's and LFM2.5's hidden
states to their draft models. Flint writes `<think>` blocks and `<tool_call>`
calls in the GLM layout, so its recipes use the `glm45` tool and reasoning
parsers.

Every recipe sets the tool-call and reasoning parsers its chat template needs
(`qwen3_coder` + `qwen3` for Qwen, Sage and Raon-1-mini, `qwen4` for
Qwen4-35B-A3B, `gemma4`, `lfm2` +
`deepseek_r1`, `glm45`, `muse_glimmer`, `qwen3_coder` + `minicpmv`), so chat clients that send
`tool_choice: auto` work and the thinking comes back as `reasoning` instead of
in the answer. `minicpm-v-4.7-35b-a3b-fp8` also sets
`--default-chat-template-kwargs` to turn thinking on: its template leaves
thinking off unless asked, and then the answer has no `</think>` for the
parser to split on.

Every recipe except Muse-Glimmer (greedy, `do_sample: false` in its
`generation_config.json`) sets the model card's sampling defaults with
`--override-generation-config`, so a client that sends no sampling fields gets
them even when the checkpoint folder has no `generation_config.json`. A
request's own values win.

| family | temperature | top_p | top_k | other |
| --- | ---: | ---: | ---: | --- |
| Qwen3.6-35B-A3B (bf16, W8A8, FP8), Sage-A1.5 | 1.0 | 0.95 | 20 | presence_penalty 1.5 |
| MiniCPM-V-4.7, Qwen3.8-27B (all), Qwen3.8-Flash-Next, Qwen4-35B-A3B (all), Flint | 1.0 | 0.95 | 20 | |
| LFM2.5-24B-A2B (bf16, FP8) | 0.1 | | 50 | repetition_penalty 1.05 |
| gemma-4 (all) | 1.0 | 0.95 | 64 | |
| Raon-1-mini | 1.0 | 0.95 | 20 | presence_penalty 1.5 |

Sage-A1.5 needs them for tool calls: greedy, it reasons in circles past 4,096
tokens without calling the tool; with its defaults it called it in 7 of 8
tries, after 52-251 tokens.

`raon-1-mini` and `raon-1-mini-dflash2` need the strix-vllm fork (it runs
Raon-1-mini on ROCm; there is no stock vLLM support).

- **KV cache:** bf16 (`--kv-cache-dtype=auto`). Only the 7 MLA layers keep KV
  (a 576-wide latent per token), vLLM's MLA backend has no
  `int8_per_token_head` path, and the 18 RDA layers keep fixed-size recurrent
  state.
- **Reasoning effort:** the checkpoint's steering applies one level to every
  request, `RAON_REASONING_EFFORT` (`none`, `low`, `medium`, `high`, `xhigh`,
  `max`; empty: the config's default, `high`), because vLLM hands the model no
  per-request effort; `none` (thinking off) also needs
  `"chat_template_kwargs": {"enable_thinking": false}` in the request.
- **Draft:** `raon-1-mini-dflash2` speculates with KRAFTON/Raon-1-mini-dflash2
  at `SPEC_TOKENS` 3 by default: 4 is level for one request (inside the
  noise) and slower with 8 at once
  ([speculative decoding](performance.md#speculative-decoding)). The RDA
  layers keep one recurrent state per verified position; ReplaySSM does not
  cover them, so leave `REPLAYSSM` unset.
- **Draft head:** the draft shares the target's LM head and reads an int4
  shortlist of it, `STRIX_DRAFT_HEAD_W4` (the int4 group: the recipe sets
  128, 32 and 64 also work; `0` reads the head's int8 copy instead): int4
  logits for every token, the top `STRIX_DRAFT_HEAD_W4_K` (default 64)
  recomputed from the bf16 rows, so the draft proposes what the bf16 head
  would, at the same acceptance. It takes 327 MB (38,551 fewer KV tokens).
  The target's own head is unchanged, and so is every verified token
  ([kernels.md](kernels.md#turning-kernels-on-and-off), `draft_head`).

## NPU prefill

Qwen3.8-Flash-Next and Qwen3.8-27B bf16 run the input projections of prefill
steps of 4,096 tokens or more on the XDNA2 NPU while the GPU runs the rest of
the layer; how it works is in [kernels.md](kernels.md#npu-prefill), speed and
accuracy in [performance.md](performance.md#npu-prefill). It is on by itself
wherever the host has the NPU; the FP8, INT8 and AWQ checkpoints and every
other model but Raon-1-mini run the GPU path. Every recipe passes `/dev/accel`
in when it exists (`common.yaml`), so it needs no override, only room for the
NPU's pinned memory:

```sh
docker compose -f qwen3.8-flash-next-dflash2.yaml up -d   # NPU on, KV pinned
GPU_UTIL=0.82 docker compose -f qwen3.8-27b.yaml up -d
STRIX_ENABLE=npu docker compose -f raon-1-mini-dflash2.yaml up -d   # opt-in
```

Raon-1-mini's path is opt-in: `STRIX_ENABLE=npu` puts the RDA layers'
`in_proj` (rows split with the GPU) and the MoE shared experts' `gate_up`
(beside the routed experts) on the NPU for steps of 1,024 tokens or more
(`STRIX_NPU_RAON`, default `in_proj,shared`). It pins 1.33 GiB: at
`GPU_UTIL=0.80` the KV cache is 58.33 GiB against 60.14 GiB with it off, and
served TTFT is 4.9-6.4 % lower (8.9k-35k tokens).

Above `GPU_UTIL=0.82` (`STRIX_NPU_MAX_UTIL`) it stays off and the log says
why; `STRIX_ENABLE=npu` forces it on anyway, `STRIX_DISABLE=npu` turns it off.

| needs | why |
| --- | --- |
| kernel 7.4+, `amdxdna` loaded (`/dev/accel/accel0`), the IOMMU enabled with the GPU in a passthrough (identity) group | `common.yaml` bind-mounts `/dev/accel` and allows its character devices (major 261); `amd_iommu=off`, the GPU-only recommendation, keeps the NPU off. On a host without it Docker creates an empty `/dev/accel` and the GPU path runs |
| `ulimits: memlock: -1` (in `common.yaml`) | weight panels and arenas are pinned host memory |
| a pinned KV cache (Flash-Next DFlash 2) | the recipe sets `STRIX_ENABLE=npu` and `KV_CACHE_BYTES=9234179686` at its default `GPU_UTIL=0.85`: 8.6 GiB of KV, 530,529 tokens (2.02 requests at 262k), with host MemAvailable ~20 GiB at startup. Sized by `GPU_UTIL` alone, 0.85 would take 17.64 GiB of KV and MemAvailable falls to 6.1 GiB through 129k-token prompts, below the [memory guard](#memory-guard) |
| `GPU_UTIL` <= 0.82 (the 27B, or Flash-Next without the pinned KV cache) | the runtime pins its memory in vLLM's startup profile run and reserves as much there, so the KV cache is sized after it; at 0.82 the lowest host `MemAvailable` (table below) stays above the memory guard's 9 GB |

Memory at `GPU_UTIL=0.82` from each recipe's startup log (Flash-Next without
its pinned KV cache), and the lowest host `MemAvailable` over the startup and
a 35,314-token prompt:

| recipe | pinned by the NPU | KV cache, NPU on | KV cache, `STRIX_DISABLE=npu` | lowest host `MemAvailable`, NPU on |
| --- | ---: | ---: | ---: | ---: |
| `qwen3.8-27b` | 4.87 GiB | 37.36 GiB, 1,078,400 tokens | 43.34 GiB, 1,251,070 tokens | 14.1 GiB |
| `qwen3.8-flash-next-dflash2` | 2.77 GiB | 12.14 GiB, 748,982 tokens | 16.21 GiB, 999,892 tokens | 14.3 GiB |

The log shows `libstrix: npu prefill on: 46 layers resident ..., <n> GiB
pinned` (Flash-Next) or `libstrix: npu prefill on (Qwen3.5): 47 GDN layers ...`
(the 27B) after startup. Flash-Next steps of several requests take the NPU
path too (the banks are token ranges; a request straddling the boundary
appears in both). `STRIX_NPU_INDEXER=1` also moves the QSA indexer's
projection onto the NPU (off by default).

Without the device the patch is not installed and nothing is logged. With
the device but no usable NPU it logs `libstrix: npu prefill off: <reason>` at
startup and runs the GPU path with the KV cache of `STRIX_DISABLE=npu`: the
memlock limit, a missing `libstrix_npu.so` or device permissions are caught
before the model loads, a driver or firmware failure (or no device under
`STRIX_ENABLE=npu`) when the runtime opens. A failed NPU chain during a step
fails that request and turns the NPU off for later steps.

Overrides that `common.yaml` passes through: `STRIX_NPU_SHIFT` (the int16
shift: empty for the automatic one, `<n>`, `gdn_in=<n>,qsa_in=<m>` or
`rms:<r>`) and `STRIX_NPU_DIAG=<chains>` (logs the saturated int16 values
over that many chains). The other `STRIX_NPU_*` switches in
[kernels.md](kernels.md#npu-prefill) need an `environment:` entry in an
override file.

## Memory guard

GPU memory here is host RAM, so a run that asks for too much does not fail
with an out-of-memory error: the kernel OOM-kills the whole machine. The
entrypoint watches two numbers and stops vLLM (exit 137) before that happens:

| variable | default | stops vLLM when |
| --- | ---: | --- |
| `STRIX_MIN_AVAIL_GB` | 9 | host `MemAvailable` drops below this many GB |
| `STRIX_MIN_GPU_FREE_GB` | 14 | less than this many GB are left under the GPU memory cap (the driver fails a few GB before the cap, while `MemAvailable` still looks fine) |

`0` turns a check off. Every recipe stays within both at `GPU_UTIL=0.85` and
the 117 GiB cap.

## Building the image

`docker/build-and-push.sh`, or `docker build -f docker/Dockerfile .` from
the repo root. From a prebuilt toolchain a cold build takes about 15 minutes
on the Strix Halo (vLLM's C++ about 6 of them, 8 jobs); a rebuild after a
libstrix change about 10 seconds. The script tags
`ghcr.io/asf0/strix-vllm:<libstrix>-<fork>`, and `:latest` only with
`PUSH=1`, so a local build does not replace the image the recipes run.

**Layers and caches.** The image is layered from least to most often changed:
ROCm, torch, Triton and the pinned Python packages (they change only with
`docker/constraints.txt` or the toolchain block of the Dockerfile), vLLM,
libstrix (with the NPU runtime `libstrix_npu.so` and its core programs, which
the `aie` stage builds with llvm-aie), then the commit stamps. An update re-downloads only the
layers after the first one that changed. vLLM and libstrix compile through
ccache in a BuildKit cache mount, so a local rebuild recompiles only the
files that changed, and libstrix's kernels compile from `csrc/`,
`CMakeLists.txt` and `build.sh` alone: an edit elsewhere does not recompile
them. `TOOLCHAIN=<image> docker/build-and-push.sh` starts from a prebuilt
toolchain stage (`docker buildx build --target toolchain`) instead of
building it. In CI the toolchain image is rebuilt only when its block or the
pins change, and the image job keeps its BuildKit cache in
`ghcr.io/asf0/strix-vllm-buildcache`.

**Releases.** GitHub Actions builds the published image (`.github/workflows/image.yml`,
no GPU needed). Pushing a tag `vX.Y.Z` builds the strix-vllm commit pinned in
`docker/strix-vllm.ref`, pushes `ghcr.io/asf0/strix-vllm:X.Y.Z` (and `:latest` when X.Y.Z is the highest
release version, so a patch for an older line does not move it), and
publishes a GitHub release whose notes are the top entry of
[CHANGELOG.md](../CHANGELOG.md) plus the libstrix and fork commits (the fork commit
is also tagged `strix/vX.Y.Z` in asf0/strix-vllm). The release carries
`libstrix-recipes-X.Y.Z.zip`: these recipes with the image pinned to `X.Y.Z`, ready to
unzip and `docker compose up` without cloning. Pin a version in
your recipes (`IMAGE=ghcr.io/asf0/strix-vllm:0.1.0`) to keep it across releases. A
manual run of the workflow (any fork branch or commit) builds a dev image tagged
`<libstrix commit>-<fork commit>`, without a release.

**What the image leaves out.** Only the build stage has the full ROCm SDK. The
runtime keeps `_rocm_sdk_core` and `_rocm_sdk_libraries` without the ROCm
compiler (`hipcc`, clang, lld), headers, static libraries and MLIR, and the
Python packages that compile kernels with `hipcc` at runtime: tilelang,
flydsl and aiter. No recipe needs them.

- DeepSeek V4 and GLM-5-Next use tilelang for their mHC layers on gfx1151;
  without it vLLM runs its PyTorch version of those layers (not measured).
- To serve them with tilelang, build an image that keeps the compiler and
  installs tilelang: keep `_rocm_sdk_core/lib/llvm/bin`,
  `_rocm_sdk_core/lib/llvm/include` and clang's `libclang_rt` builtins in the
  `runtime-libs` stage of `docker/Dockerfile`, link `_rocm_sdk_core/amdgcn` to
  `lib/llvm/amdgcn` (where clang looks for the device libraries), add the
  unversioned `lib*.so` names `hipcc` links against, and `pip install
  tilelang==0.1.15 z3-solver==4.15.4.0`.

`STRIX_VLLM_LOCAL=/path/to/strix-vllm docker/build-and-push.sh` builds from a
local fork checkout instead of GitHub: its committed HEAD goes in as the
BuildKit named context `strix-vllm-local`, the image is tagged
`strix-vllm:local`, and the script will not push it.
