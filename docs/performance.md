# Performance

libstrix on one gfx1151 APU (Strix Halo, 128 GB unified memory), every
recipe in [docker.md](docker.md). Your ROCm and vLLM versions will move these
numbers; the ratios are the point.

- [Setup and method](#setup-and-method)
- [Summary](#summary)
- [Speed by depth](#speed-by-depth)
- [Speculative decoding](#speculative-decoding)
- [Against stock vLLM](#against-stock-vllm)
- [NPU prefill](#npu-prefill)
- [Accuracy](#accuracy)
- [Checkpoint notes](#checkpoint-notes)
- [Appendix: Qwen4-35B-A3B](#appendix-qwen4-35b-a3b)

## Setup and method

- **Image:** vLLM 0.35 (the strix-vllm fork on upstream main of
  2026-12-05) with libstrix, torch 2.14.0+rocm10.1.0, HIP 7.16.
- **Depth:** `bench/model/profile_model.py` inside the image, one request
  per depth in a fresh engine: a prompt of exactly that many random tokens,
  then 128 decode steps. Prefill is depth / TTFT, decode 1000 / ms per step.
  2k and 32k run twice and report the faster run. `--max-num-seqs 1`, prefix
  caching off, 8,192-token prefill chunks, `--gpu-memory-utilization 0.60`.
  The memory setting sizes the KV cache only: Qwen3.6-35B-A3B FP8 at 0.80 and
  0.85 measured 0.578 / 0.577 s prefill and 21.20 / 21.18 ms decode at 2k,
  2.094 / 2.095 s and 21.71 / 21.69 ms at 8k.
- **Depth with a draft:** the same script with the recipe's own speculative
  config (`bench/model/recipe_spec.py`), int8 KV, and a real prompt instead
  of random tokens (source code cut to the depth, then "Write pytest unit
  tests for the code above."), 256 decode tokens. Decode is output tok/s, the
  mean of the runs at each depth. Qwen3.8-Flash-Next differs in both: see
  [Checkpoint notes](#checkpoint-notes).
- **Served:** `bench/container/spec_equiv.py`, each recipe as it ships
  (`GPU_UTIL` 0.85, its own KV dtype and context), started once without its
  draft and once with it. 8 coding prompts, greedy, 256 tokens each, sent one at a
  time, then 4 and 8 at once; output tok/s summed over the requests.
- **Stock** is vLLM with the plugin off (`STRIX_DISABLE=all`), on its own
  kernels. See [Against stock vLLM](#against-stock-vllm) for the version it
  was measured on.
- **Qwen4-35B-A3B** is measured with other tools: speed without a draft in
  one persistent hot-A/B engine, speculation with `spec_equiv.py` at
  `GPU_UTIL` 0.75-0.80, and prefill with its MTP head as served TTFT; see
  [its appendix](#appendix-qwen4-35b-a3b) for the method and every number.

## Summary

int8 KV (`int8_per_token_head`, the recipes' cache; Qwen3.8-Flash-Next and
Qwen4-35B-A3B fp8, Raon-1-mini bf16), tok/s. Prefill and
decode are one request without a draft; the draft columns are the served
recipe. Qwen4-35B-A3B rows come from hot-A/B (2k only) and its served runs
(see [its appendix](#appendix-qwen4-35b-a3b)); its bf16 row keeps the
n-gram table in memory as int8 rows for the no-draft columns and streams it
from disk, as the recipe does, for the draft columns.

| model | prefill 2k / 64k | decode 2k / 64k | with draft, 1 / 8 requests | draft gain, 1 / 8 requests |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | 3,677 / 2,443 | 34.2 / 31.1 | 47.2 / 130.0 | 1.47× / 1.37× |
| Qwen3.6-35B-A3B W8A8 | 4,249 / 2,478 | 41.5 / 37.0 | 59.3 / 180.9 | 1.53× / 1.41× |
| Qwen3.6-35B-A3B FP8 | 3,793 / 2,380 | 53.3 / 45.0 | 86.0 / 235.2 | 1.73× / 1.62× |
| Sage-A1.5 FP8 | 3,901 / 2,371 | 42.4 / 36.7 | 76.0 / 204.6 | 1.90× / 1.52× |
| MiniCPM-V-4.7 FP8 | 3,923 / 2,593 | 42.3 / 37.5 | 68.8 / 209.7 | 1.72× / 1.52× |
| Qwen3.8-27B | 774 / 561 | 4.5 / 4.3 | 13.7 / 54.8 | 3.11× / 1.99× |
| Qwen3.8-27B INT8 | 689 / 519 | 7.9 / 7.3 | 21.7 / 72.5 | 2.78× / 1.76× |
| Qwen3.8-27B AWQ INT4 | 688 / 517 | 14.5 / 12.9 | 30.8 / 75.8 | 2.18× / 1.34× |
| Qwen3.8-27B AWQ MXFP4 | 656 / 519 | 13.3 / 11.7 | 23.3 / 62.5 | 1.85× / 1.36× |
| Qwen3.8-27B FP8 | 661 / 539 | 8.3 / 7.7 | 21.7 / 70.9 | 2.68× / 1.70× |
| Qwen3.8-Flash-Next AWQ | 1,603 / 1,536 | 27.8 / 27.7 | 39.9 / 96.5 | 1.94× / 1.66× |
| Qwen4-35B-A3B | 2,924 / - | 37.7 / - | 49.6 / 92.8 | 1.45× / 1.14× |
| Qwen4-35B-A3B W8A8 | 3,333 / - | 51.0 / - | 68.0 / 163.1 | 1.48× / 1.19× |
| Qwen4-35B-A3B FP8 | 3,358 / - | 51.5 / - | 69.9 / 159.8 | 1.52× / 1.20× |
| LFM2.5-24B-A2B | 5,389 / 4,231 | 39.7 / 35.1 | no draft | no draft |
| LFM2.5-24B-A2B FP8 | 5,769 / 4,045 | 55.2 / 46.9 | 68.0 / 231.3 | 1.31× / 1.45× |
| Muse-Glimmer-30B FP8 | 706 / 654 | 8.3 / 8.2 | 32.6 / 117.6 | 4.13× / 1.95× |
| Flint FP8 | 4,763 / 2,545 | 65.9 / 51.4 | 72.6 / 194.2 | 1.20× / 1.14× |
| Inkling 2 Mini | 2,663 / 2,285 | 48.9 / 39.2 | 65.1 / 137.7 | 1.51× / 1.33× |
| gemma-4-26B-A4B | 4,008 / 2,436 | 26.8 / 24.8 | 34.6 / 141.0 | 1.35× / 1.41× |
| gemma-4-26B-A4B AWQ | 3,938 / 2,338 | 38.7 / 34.6 | 54.4 / 237.1 | 1.49× / 1.37× |
| gemma-4-26B-A4B FP8 | 3,871 / 2,358 | 40.4 / 36.1 | 56.0 / 236.3 | 1.48× / 1.46× |
| gemma-4-31B | 625 / 419 | 3.8 / 3.  6 | 10.2 / 60.9 | 2.76× / 2.26× |
| gemma-4-31B FP8 | 546 / 405 | 6.9 / 6.3 | 16.4 / 80.8 | 2.52× / 1.75× |
| gemma-4-31B MXFP4 | 539 / 392 | 9.8 / 8.5 | 15.6 / 77.2 | 1.75× / 1.48× |
| gemma-4-31B QAT W4A16 | 536 / 385 | 11.0 / 9.5 | 15.9 / 89.7 | 1.61× / 1.36× |
| Raon-1-mini | 4,163 / 2,491 | 47.9 / 42.4 | 60.8 / 155.9 | 1.38× / 1.17× |

- **Prefill** runs at 3.7-5.8k tok/s at 2k on the Qwen3.6, LFM2.5, Flint,
  gemma-4-26B and Raon-1-mini MoE models (2.3-4.2k at 64k), 2.9-3.4k on
  Qwen4-35B-A3B, 2.7k on Inkling 2 Mini, 1.6k on Qwen3.8-Flash-Next and
  540-770 on the dense 27B and 31B checkpoints.
- **Decode** follows the bytes read per token: the quantized checkpoints
  decode 1.2-1.6x faster than bf16 on the MoE models and 1.8-3.2x on the
  dense ones (Qwen3.8-27B 4.5 tok/s, AWQ INT4 14.5; gemma-4-31B 3.8, QAT
  11.0).
- **The draft** speeds up every recipe, from 1.20x (Flint FP8) to 4.13x
  (Muse-Glimmer-30B FP8) for one request and 1.14-2.26x with 8 at once; the
  dense models gain most (Qwen3.8-27B 1.85-3.11x, gemma-4-31B 1.61-2.76x).

## Speed by depth

tok/s, one request, no draft. int8 KV (Qwen3.8-Flash-Next: fp8 KV, its
served cache):

| model | prefill 2k / 32k / 64k | decode 2k / 32k / 64k |
| --- | --- | --- |
| Qwen3.6-35B-A3B | 3,677 / 3,068 / 2,443 | 34.2 / 32.6 / 31.1 |
| Qwen3.6-35B-A3B W8A8 | 4,249 / 3,117 / 2,478 | 41.5 / 39.1 / 37.0 |
| Qwen3.6-35B-A3B FP8 | 3,793 / 2,968 / 2,380 | 53.3 / 49.1 / 45.0 |
| Sage-A1.5 FP8 | 3,901 / 2,959 / 2,371 | 42.4 / 39.7 / 36.7 |
| MiniCPM-V-4.7 FP8 | 3,923 / 3,321 / 2,593 | 42.3 / 39.6 / 37.5 |
| Qwen3.8-27B | 774 / 640 / 561 | 4.5 / 4.4 / 4.3 |
| Qwen3.8-27B INT8 | 689 / 581 / 519 | 7.9 / 7.6 / 7.3 |
| Qwen3.8-27B AWQ INT4 | 688 / 580 / 517 | 14.5 / 13.7 / 12.9 |
| Qwen3.8-27B AWQ MXFP4 | 656 / 583 / 519 | 13.3 / 12.5 / 11.7 |
| Qwen3.8-27B FP8 | 661 / 608 / 539 | 8.3 / 8.0 / 7.7 |
| Qwen3.8-Flash-Next AWQ | 1,603 / 1,737 / 1,536 | 27.8 / 29.3 / 27.7 |
| LFM2.5-24B-A2B | 5,389 / 5,356 / 4,231 | 39.7 / 37.3 / 35.1 |
| LFM2.5-24B-A2B FP8 | 5,769 / 5,023 / 4,045 | 55.2 / 50.7 / 46.9 |
| Muse-Glimmer-30B FP8 | 706 / 706 / 654 | 8.3 / 8.2 / 8.2 |
| Flint FP8 | 4,763 / 3,564 / 2,545 | 65.9 / 57.7 / 51.4 |
| Inkling 2 Mini | 2,663 / 2,591 / 2,285 | 48.9 / 43.6 / 39.2 |
| gemma-4-26B-A4B | 4,008 / 3,216 / 2,436 | 26.8 / 25.8 / 24.8 |
| gemma-4-26B-A4B AWQ | 3,938 / 3,060 / 2,338 | 38.7 / 36.6 / 34.6 |
| gemma-4-26B-A4B FP8 | 3,871 / 3,087 / 2,358 | 40.4 / 38.2 / 36.1 |
| gemma-4-31B | 625 / 506 / 419 | 3.8 / 3.7 / 3.6 |
| gemma-4-31B FP8 | 546 / 485 / 405 | 6.9 / 6.6 / 6.3 |
| gemma-4-31B MXFP4 | 539 / 467 / 392 | 9.8 / 9.1 / 8.5 |
| gemma-4-31B QAT W4A16 | 536 / 457 / 385 | 11.0 / 10.2 / 9.5 |
| Raon-1-mini | - | - |

bf16 KV:

| model | prefill 2k / 32k / 64k | decode 2k / 32k / 64k |
| --- | --- | --- |
| Qwen3.6-35B-A3B | 3,677 / 3,105 / 2,502 | 34.1 / 31.3 / 28.8 |
| Qwen3.6-35B-A3B W8A8 | 4,258 / 3,171 / 2,553 | 41.3 / 37.2 / 33.7 |
| Qwen3.6-35B-A3B FP8 | 3,758 / 3,021 / 2,442 | 52.7 / 46.0 / 40.9 |
| Sage-A1.5 FP8 | 3,908 / 3,003 / 2,436 | 42.2 / 37.8 / 34.2 |
| MiniCPM-V-4.7 FP8 | 3,879 / 3,345 / 2,651 | 41.4 / 37.1 / 34.0 |
| Qwen3.8-27B | 777 / 644 / 568 | 4.5 / 4.3 / 4.1 |
| Qwen3.8-27B INT8 | 690 / 584 / 522 | 7.8 / 7.3 / 6.9 |
| Qwen3.8-27B AWQ INT4 | 684 / 582 / 521 | 14.5 / 12.9 / 11.4 |
| Qwen3.8-27B AWQ MXFP4 | 663 / 586 / 526 | 13.2 / 11.7 / 10.6 |
| Qwen3.8-27B FP8 | 662 / 612 / 544 | 8.3 / 7.7 / 7.2 |
| Qwen3.8-Flash-Next AWQ | 1,595 / 1,653 / 1,683 | 27.8 / 29.5 / 29.3 |
| LFM2.5-24B-A2B | 5,404 / 5,631 / 4,594 | 39.6 / 35.8 / 32.5 |
| LFM2.5-24B-A2B FP8 | 5,802 / 5,273 / 4,358 | 54.9 / 47.9 / 42.2 |
| Muse-Glimmer-30B FP8 | 707 / 710 / 660 | 8.3 / 8.2 / 8.0 |
| Flint FP8 | 4,819 / 3,623 / 2,588 | 65.0 / 52.1 / 43.3 |
| Inkling 2 Mini | 2,695 / 2,617 / 2,297 | 47.5 / 37.8 / 31.2 |
| gemma-4-26B-A4B | 3,938 / 3,404 / 2,609 | 26.4 / 24.6 / 22.9 |
| gemma-4-26B-A4B AWQ | 4,000 / 3,244 / 2,513 | 37.8 / 34.2 / 31.1 |
| gemma-4-26B-A4B FP8 | 3,984 / 3,268 / 2,528 | 39.5 / 35.6 / 32.3 |
| gemma-4-31B | - | - |
| gemma-4-31B FP8 | 555 / 504 / 425 | 6.8 / 6.3 / 5.9 |
| gemma-4-31B MXFP4 | 554 / 484 / 412 | 9.6 / 8.6 / 7.9 |
| gemma-4-31B QAT W4A16 | 546 / 473 / 403 | 10.7 / 9.6 / 8.6 |
| Raon-1-mini | 4,163 / 3,305 / 2,491 | 47.9 / 44.9 / 42.4 |

gemma-4-31B in bf16 with a bf16 cache does not fit a 64k request at
`--gpu-memory-utilization 0.60` (18.5 GiB of KV needed, 13.3 GiB left).
Raon-1-mini has no int8 KV (see [Checkpoint notes](#checkpoint-notes)); at
128k it prefills at 1,679 tok/s and decodes at 38.1.

- **int8 KV** costs nothing at 2k and decodes faster as the context grows: it
  reads half the cache bytes (Qwen3.6-35B-A3B FP8 at 64k: 45.0 against 40.9
  tok/s; Inkling 2 Mini: 39.2 against 31.2).
- **Muse-Glimmer-30B FP8** keeps its prefill rate to 32k (706 tok/s) and
  decodes at 8.2-8.3 at every depth.
- **Qwen3.8-Flash-Next** prefill depends on what the page cache holds of its
  n-gram table (see [Checkpoint notes](#checkpoint-notes)) and varies from
  run to run: its 64k fp8 run (1,455) is below the bf16 one (1,683).
- **Qwen4-35B-A3B** was measured with hot-A/B to 32k, not with this script:
  see [its appendix](#appendix-qwen4-35b-a3b).

With the recipe's draft, decode tok/s and tokens accepted per step:

| model | without draft 2k / 32k / 64k | with draft 2k / 32k / 64k | tokens per step 2k / 32k / 64k |
| --- | --- | --- | --- |
| Qwen3.6-35B-A3B | 34.2 / 32.6 / 31.1 | 46.8 / 42.5 / 50.8 | 3.26 / 3.07 / 3.79 |
| Qwen3.6-35B-A3B W8A8 | 41.5 / 39.1 / 37.0 | 65.2 / 56.7 / 66.8 | 3.45 / 3.12 / 3.91 |
| Qwen3.6-35B-A3B FP8 | 53.3 / 49.1 / 45.0 | 66.9 / 74.9 / 74.1 | 2.92 / 3.51 / 3.70 |
| Sage-A1.5 FP8 | 42.4 / 39.7 / 36.7 | 59.4 / 53.0 / 47.5 | 3.20 / 2.94 / 2.74 |
| MiniCPM-V-4.7 FP8 | 42.3 / 39.6 / 37.5 | 54.7 / 20.8 / 11.7 | 2.64 / 1.58 / 1.23 |
| Qwen3.8-27B | 4.5 / 4.4 / 4.3 | 12.9 / 15.1 / 12.0 | 3.42 / 4.17 / 3.34 |
| Qwen3.8-27B INT8 | 7.9 / 7.6 / 7.3 | 21.2 / 23.4 / 16.1 | 3.44 / 4.02 / 2.86 |
| Qwen3.8-27B AWQ INT4 | 14.5 / 13.7 / 12.9 | 33.4 / 31.7 / 28.6 | 3.56 / 3.63 / 3.43 |
| Qwen3.8-27B AWQ MXFP4 | 13.3 / 12.5 / 11.7 | 23.0 / 28.6 / 27.1 | 3.27 / 4.31 / 4.31 |
| Qwen3.8-27B FP8 | 8.3 / 8.0 / 7.7 | 21.4 / 24.9 / 17.3 | 3.15 / 3.89 / 2.75 |
| Qwen3.8-Flash-Next AWQ | 27.8 / 29.3 / 27.7 | 42.1 / 45.9 / 47.3 | 2.84 / 3.05 / 3.12 |
| LFM2.5-24B-A2B FP8 | 55.2 / 50.7 / 46.9 | 80.9 / 49.7 / 31.0 | 3.35 / 2.17 / 1.48 |
| Muse-Glimmer-30B FP8 | 8.3 / 8.2 / 8.2 | 32.6 / 16.8 / 16.5 | 5.29 / 2.78 / 2.78 |
| Flint FP8 | 65.9 / 57.7 / 51.4 | 73.5 / 65.0 / 58.1 | 2.45 / 2.31 / 2.22 |
| Inkling 2 Mini | 48.9 / 43.6 / 39.2 | 70.0 / 67.9 / 44.5 | 4.16 / 4.37 / 3.07 |
| gemma-4-26B-A4B | 26.8 / 25.8 / 24.8 | 39.8 / 33.0 / 31.3 | 2.62 / 2.27 / 2.21 |
| gemma-4-26B-A4B AWQ | 38.7 / 36.6 / 34.6 | 63.2 / 45.9 / 40.4 | 3.17 / 2.48 / 2.26 |
| gemma-4-26B-A4B FP8 | 40.4 / 38.2 / 36.1 | 65.5 / 54.4 / 49.2 | 2.65 / 2.33 / 2.19 |
| gemma-4-31B | 3.8 / 3.7 / 3.6 | 11.5 / 9.3 / 7.9 | 3.46 / 2.85 / 2.52 |
| gemma-4-31B FP8 | 6.9 / 6.6 / 6.3 | 20.5 / 17.0 / 13.3 | 3.52 / 3.13 / 2.56 |
| gemma-4-31B MXFP4 | 9.8 / 9.1 / 8.5 | 19.4 / 15.9 / 14.4 | 2.81 / 2.51 / 2.38 |
| gemma-4-31B QAT W4A16 | 11.0 / 10.2 / 9.5 | 19.6 / 16.1 / 13.3 | 2.41 / 2.10 / 1.86 |

- **The DSpark drafts lose acceptance with depth.** MiniCPM-V-4.7 drops from
  2.64 tokens a step at 2k to 1.23 at 64k and LFM2.5-24B-A2B FP8 from 3.35 to
  1.48; past 32k both decode slower than without the draft (11.7 against
  37.5 and 31.0 against 46.9 tok/s at 64k). It is the draft model, not the
  kernels: stock vLLM with the same LFM2.5 draft (bf16 KV) accepts 3.21 /
  2.29 / 1.50 tokens a step at 2k / 32k / 64k, libstrix 3.19 / 2.07 / 1.53.
  MiniCPM's drafted step also grows from 48 to 105 ms between 2k and 64k,
  where LFM2.5's and Qwen3.6-35B-A3B FP8's grow 5-7 ms.
- **The DFlash 2 drafts hold up:** the Qwen, Sage, Flash-Next and Inkling
  drafts accept 2.7-4.4 tokens a step at every depth, Flint 2.2-2.5.
- **The gemma-4 drafts** (3 tokens; 7 on gemma-4-26B-A4B AWQ) stay ahead at
  64k: gemma-4-26B-A4B 1.26x, AWQ 1.17x, FP8 1.36x, gemma-4-31B QAT W4A16
  1.40x, MXFP4 1.69x.

## Speculative decoding

Served, each recipe as it ships. tok/s at 1 request / 4 / 8 at once, without
the draft and with it; tokens accepted per step; the largest top-1 / top-2
logprob gap of the baseline at a token where the drafted output differs.

| model | without draft 1 / 4 / 8 | with draft 1 / 4 / 8 | draft gain 1 / 8 | tokens per step | largest gap at a divergence |
| --- | --- | --- | --- | ---: | ---: |
| Qwen3.6-35B-A3B | 32.2 / 68.7 / 95.0 | 47.2 / 98.1 / 130.0 | 1.47× / 1.37× | 3.74 | 0.25 |
| Qwen3.6-35B-A3B W8A8 | 38.7 / 90.9 / 128.1 | 59.3 / 123.4 / 180.9 | 1.53× / 1.41× | 3.53 | 0.25 |
| Qwen3.6-35B-A3B FP8 | 49.6 / 109.7 / 145.2 | 86.0 / 218.1 / 235.2 | 1.73× / 1.62× | 4.41 | 0.25 |
| Sage-A1.5 FP8 | 40.1 / 94.3 / 134.9 | 76.0 / 199.4 / 204.6 | 1.90× / 1.52× | 4.21 | 0.5 |
| MiniCPM-V-4.7 FP8 | 40.1 / 99.6 / 138.4 | 68.8 / 165.5 / 209.7 | 1.72× / 1.52× | 3.44 | 0.375 |
| Qwen3.8-27B | 4.4 / 15.9 / 27.5 | 13.7 / 39.5 / 54.8 | 3.11× / 1.99× | 3.86 | 0.125 |
| Qwen3.8-27B INT8 | 7.8 / 26.1 / 41.2 | 21.7 / 54.3 / 72.5 | 2.78× / 1.76× | 3.93 | 0.25 |
| Qwen3.8-27B AWQ INT4 | 14.1 / 41.9 / 56.7 | 30.8 / 69.9 / 75.8 | 2.18× / 1.34× | 3.78 | 0.125 |
| Qwen3.8-27B AWQ MXFP4 | 12.6 / 30.0 / 46.1 | 23.3 / 49.9 / 62.5 | 1.85× / 1.36× | 3.82 | 0.125 |
| Qwen3.8-27B FP8 | 8.1 / 27.7 / 41.7 | 21.7 / 52.5 / 70.9 | 2.68× / 1.70× | 3.74 | 0.125 |
| Qwen3.8-Flash-Next AWQ | 20.6 / 49.4 / 58.3 | 39.9 / 72.9 / 96.5 | 1.94× / 1.66× | 3.11 | 0.625 |
| Qwen4-35B-A3B | 34.3 / - / 81.7 | 49.6 / - / 92.8 | 1.45× / 1.14× | 2.41 | 0.625 |
| Qwen4-35B-A3B W8A8 | 45.9 / - / 136.9 | 68.0 / - / 163.1 | 1.48× / 1.19× | 2.35 | 0.75 |
| Qwen4-35B-A3B FP8 | 46.1 / - / 133.2 | 69.9 / - / 159.8 | 1.52× / 1.20× | 2.42 | 0.625 |
| LFM2.5-24B-A2B FP8 | 51.9 / 111.2 / 159.6 | 68.0 / 134.1 / 231.3 | 1.31× / 1.45× | 3.06 | 0.125 |
| Muse-Glimmer-30B FP8 | 7.9 / 29.7 / 60.3 | 32.6 / 77.7 / 117.6 | 4.13× / 1.95× | 7.08 | 0.062 |
| Flint FP8 | 60.5 / 135.1 / 170.2 | 72.6 / 146.9 / 194.2 | 1.20× / 1.14× | 2.59 | 0.75 |
| Inkling 2 Mini | 43.1 / 80.5 / 103.3 | 65.1 / 103.8 / 137.7 | 1.51× / 1.33× | 4.73 | 0.193 |
| gemma-4-26B-A4B | 25.6 / 65.8 / 99.8 | 34.6 / 86.6 / 141.0 | 1.35× / 1.41× | 2.42 | 0.5 |
| gemma-4-26B-A4B AWQ | 36.4 / 108.9 / 173.1 | 54.4 / 153.7 / 237.1 | 1.49× / 1.37× | 2.99 | 0.375 |
| gemma-4-26B-A4B FP8 | 37.8 / 105.0 / 161.9 | 56.0 / 143.4 / 236.3 | 1.48× / 1.46× | 2.48 | 0.125 |
| gemma-4-31B | 3.7 / 13.9 / 26.9 | 10.2 / 35.0 / 60.9 | 2.76× / 2.26× | 3.36 | 0.375 |
| gemma-4-31B FP8 | 6.5 / 26.0 / 46.3 | 16.4 / 52.2 / 80.8 | 2.52× / 1.75× | 3.39 | 0.437 |
| gemma-4-31B MXFP4 | 8.9 / 28.8 / 52.3 | 15.6 / 56.5 / 77.2 | 1.75× / 1.48× | 2.75 | 0.125 |
| gemma-4-31B QAT W4A16 | 9.9 / 38.2 / 65.9 | 15.9 / 51.9 / 89.7 | 1.61× / 1.36× | 2.31 | 0.125 |
| Raon-1-mini | 44.1 / - / 133.8 | 60.8 / - / 155.9 | 1.38× / 1.17× | 2.63 | 0.125 |

The check passes when every divergence from the no-draft output falls on a
baseline near-tie (gap at most 1.0; 1.5 for LFM2.5-24B-A2B FP8; Qwen4-35B-A3B
is judged by prefill regret instead; see
[Checkpoint notes](#checkpoint-notes)). Speed figures from a few requests
swing by up to 20 % between runs. Qwen4-35B-A3B speculates with its MTP head
(2 tokens), ran at 1 and 8 requests only, at `GPU_UTIL` 0.80 (bf16) and 0.75
(W8A8, FP8); its KV tokens per configuration, MTP 3 and the DFlash 2 draft
are in [its appendix](#appendix-qwen4-35b-a3b).

KV cache tokens each recipe leaves (`GPU_UTIL` 0.85, 0.84 for Qwen3.8-27B
INT8, gemma-4-26B-A4B and gemma-4-31B QAT W4A16; the draft's own caches come
out of the same memory):

| model | without draft | with draft | draft takes |
| --- | ---: | ---: | ---: |
| Qwen3.6-35B-A3B | 3,119,713 | 2,318,802 | 26 % |
| Qwen3.6-35B-A3B W8A8 | 6,335,480 | 5,247,142 | 17 % |
| Qwen3.6-35B-A3B FP8 | 6,511,576 | 5,396,330 | 17 % |
| Sage-A1.5 FP8 | 5,998,918 | 4,310,179 | 28 % |
| MiniCPM-V-4.7 FP8 | 5,976,246 | 3,565,158 | 40 % |
| Qwen3.8-27B | 1,602,162 | 1,359,381 | 15 % |
| Qwen3.8-27B INT8 | 2,254,438 | 1,954,307 | 13 % |
| Qwen3.8-27B AWQ INT4 | 2,669,242 | 2,338,889 | 12 % |
| Qwen3.8-27B AWQ MXFP4 | 2,676,952 | 2,356,156 | 12 % |
| Qwen3.8-27B FP8 | 2,328,455 | 2,081,454 | 11 % |
| Qwen3.8-Flash-Next AWQ | 634,219 | 530,529 | 16 % |
| LFM2.5-24B-A2B FP8 | 7,956,777 | 5,209,571 | 35 % |
| Muse-Glimmer-30B FP8 | 7,762,160 | 6,329,062 | 18 % |
| Flint FP8 | 3,795,540 | 3,525,214 | 7 % |
| Inkling 2 Mini | 2,679,926 | 2,473,679 | 8 % |
| gemma-4-26B-A4B | 3,118,614 | 2,355,905 | 24 % |
| gemma-4-26B-A4B AWQ | 5,351,639 | 4,120,470 | 23 % |
| gemma-4-26B-A4B FP8 | 4,796,167 | 3,672,337 | 23 % |
| gemma-4-31B | 488,406 | 430,850 | 12 % |
| gemma-4-31B FP8 | 788,846 | 721,269 | 9 % |
| gemma-4-31B MXFP4 | 947,405 | 864,220 | 9 % |
| gemma-4-31B QAT W4A16 | 905,982 | 822,067 | 9 % |
| Raon-1-mini | 8,563,370 | 6,653,831 | 22 % |

- **Sage-A1.5 FP8** passes: three of the eight outputs match the no-draft
  run and the other five diverge at gaps of 0.5 or less. Stock vLLM cannot
  load this checkpoint.
- **Flint FP8:** stock vLLM with the same draft also passes (largest gap
  0.731).
- **Scaling with requests:** the draft adds least where 8 requests already
  fill the GPU. Qwen3.8-27B AWQ INT4 gains 2.18x for one request and 1.34x
  for 8: 8 requests with 7 draft tokens verify 64 rows a step, where its W4
  linears (`w4a16_stream_gemm`) are bound by WMMA throughput at 1.9x the
  weight-read floor (105.8 against 55.0 ms a step, lm_head excluded); at
  15-32 rows the same kernel is within 12 % of the floor. It takes 8-64 rows
  (9-64 at group 32); with it off (`STRIX_DISABLE=w4a16_stream`) the same
  recipe serves 30.2 / 65.5 / 71.0 tok/s and gemma-4-31B QAT W4A16 16.0 /
  50.9 / 82.9.

Raon-1-mini ran at 1, 2 and 8 requests at once (its 4-request cells above
are "-"), with the DFlash 2 draft at 3 tokens on the int4 draft head (the
recipe default, `STRIX_DRAFT_HEAD_W4=128`, see
[docker.md](docker.md#recipes)), at 3 tokens on the int8
head (`STRIX_DRAFT_HEAD_W4=0`) and at 4 tokens; all pass:

| Raon-1-mini | 1 / 2 / 8 requests | tokens per step | KV tokens | largest gap at a divergence |
| --- | --- | ---: | ---: | ---: |
| no draft | 44.1 / 70.0 / 133.8 | | 8,563,370 | |
| DFlash 2, 3 tokens, int4 draft head | 60.8 / 99.5 / 155.9 | 2.63 | 6,653,831 | 0.125 |
| DFlash 2, 3 tokens, int8 draft head | 59.5 / 96.3 / 155.6 | 2.64 | 6,692,382 | 0.125 |
| DFlash 2, 4 tokens, int4 draft head | 61.8 / 99.7 / 147.2 | 2.92 | 6,506,451 | 0.125 |

- **int4 draft head:** same acceptance as the int8 head; in a hot-swap A/B
  (experts in rows, 1 and 2 requests after 2k and 32k) it takes 1.8-3.4 % off
  the drafted step. Its 327 MB leave 38,551 fewer KV tokens.
- **Draft tokens:** 4 is within 2 % of 3 at 1 and 2 requests and 6 % slower
  at 8, so the recipe keeps 3.

How the recipe defaults were chosen (one request / 8 at once, the
checkpoint's MTP head against the draft, 8 mixed prompts of up to 512
tokens):

- **Draft against MTP:** DFlash 2 decodes Qwen3.8-27B FP8 at 29.6 / 132.9
  tok/s (MTP 3: 18.5 / 98.4) and Qwen3.6-35B-A3B FP8 at 85.1 / 188.5 (MTP 3:
  62.7 / 188.1).
- **Draft tokens:** 7 beats 3 on the Qwen models (35B 75.4 / 187.4, 27B 20.4
  / 106.9). Muse-Glimmer is fastest at 15 for one request and at 7 for
  several. LFM2.5 is fastest at 4 for one request and at 6 for several.
  Flint at 5 tokens gives 64.2 / 140.3, at 7 58.5 / 124.0: a longer verify
  reads more of its 256 experts than the extra tokens pay for, so it uses 3.
  Qwen3.8-Flash-Next is fastest at 4 (48.8 / 81.8; 7 tokens 45.1 / 78.4):
  each checked token reads up to 10 more of its 512 experts.
- **FP8 drafts:** the Qwen3.6-35B-A3B FP8, Qwen3.8-27B FP8,
  Muse-Glimmer-30B FP8, gemma-4-26B-A4B FP8 and gemma-4-31B MXFP4 recipes run
  the draft's layers in FP8 (`"quantization": "fp8_per_channel"`) with an FP8
  copy of the target's LM head. One request, bf16 against FP8 draft: 35B 81.0
  -> 89.0 tok/s, Muse 23.1 -> 26.2, gemma-4-26B-A4B 55.6 -> 60.1, 27B 27.5 ->
  29.7, gemma-4-31B 24.3 -> 26.0, same acceptance; 8 at once level. Flint
  gains nothing (74.9 / 78.9 against 78.4 / 77.9) and keeps its bf16 draft.
- **gemma-4 draft length** (1 / 8 requests): gemma-4-31B QAT W4A16 3 tokens
  15.9 / 82.9, 7 tokens 16.6 / 65.9, 15 tokens 15.0 / 42.6; MXFP4 3 tokens
  15.6 / 77.2, 7 tokens 18.0 / 72.1, 15 tokens 17.8 / 56.2; gemma-4-26B-A4B 3
  tokens 34.6 / 141.0, 15 tokens 29.5 / 116.9; AWQ 7 tokens 54.4 / 237.1, 15
  tokens 48.3 / 182.5 (3 tokens 52.3 / 231.7 fails the check at one gap of
  1.125); FP8 3 tokens 56.0 / 236.3, 15 tokens 49.9 / 173.3. Acceptance
  rises little past 3 tokens (2.3-3.4 a step at every length), while each
  extra token adds verify rows on every request.
- **Concurrency:** Inkling 2 Mini and Qwen3.8-Flash-Next serve 8 requests at
  once (`MAX_NUM_SEQS` 8, same KV cache); capped at 4 they serve 108.4 and
  71.1 tok/s with the draft at 8 requests, against 137.7 and 96.5.
- **Accuracy with the draft:** GSM8K (n = 250) without / with: Flint 196 /
  200 (McNemar p = 0.57), LFM2.5 197 / 198 (p = 1.0), Raon-1-mini 236 / 236
  (against stock's 239: p = 0.250 / 0.375; on all 1319 questions 1228 / 1229
  against 1230, p = 0.851 / 1.000).
- **KV under pressure** (`kv_pressure.py`, 12 requests copying back 140
  records on a cache too small for all of them): no record copied right
  alone comes back wrong under pressure. Qwen3.6-35B-A3B FP8 + DFlash 2 (1
  preemption) and + MTP 2 with ReplaySSM (58), Qwen4-35B-A3B + MTP 2 (bf16
  6, W8A8 4, FP8 4) and + DFlash 2 (W8A8 9, FP8 6), LFM2.5 + DSpark (9),
  Flint + DFlash 2 (1, at 30 % of the tokens needed), Raon-1-mini + DFlash 2
  (6).

## Against stock vLLM

Stock and strix measured on upstream vLLM `899a1689e2` (unpatched) with the
libstrix of that time, int8 KV, one request; a stock request at 128k takes
30 minutes or more, so stock stops at 64k. Batched is 16 sequences decoding
together after 8k of context, total tok/s. stock → strix (speedup):

| model | prefill 2k | prefill 64k | decode 2k | decode 64k | batched 16 |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | 1,331 → 3,589 (2.70×) | 132 → 2,558 (19.3×) | 17.6 → 32.8 (1.86×) | 12.5 → 29.3 (2.35×) | 84 → 152 (1.82×) |
| Qwen3.6-35B-A3B W8A8 | 1,504 → 3,221 (2.14×) | 133 → 2,432 (18.3×) | 29.0 → 29.7 (1.03×) | 17.6 → 27.0 (1.53×) | 153 → 167 (1.09×) |
| Qwen3.6-35B-A3B FP8 | 341 → 3,541 (10.4×) | - | 4.4 → 47.2 (10.8×) | - | - |
| Qwen3.8-27B | 423 → 709 (1.67×) | 37.6 → 539 (14.3×) | 4.34 → 4.37 (1.01×) | 3.64 → 4.14 (1.14×) | 49 → 58 (1.17×) |
| Qwen3.8-27B INT8 | 270 → 692 (2.56×) | 36.6 → 532 (14.6×) | 3.26 → 7.77 (2.38×) | 2.84 → 6.62 (2.33×) | 40 → 84 (2.08×) |
| Qwen3.8-27B AWQ INT4 | 335 → 688 (2.05×) | 37.3 → 528 (14.2×) | 12.84 → 12.98 (1.01×) | 8.22 → 10.06 (1.22×) | 79 → 104 (1.31×) |
| Qwen3.8-27B FP8 | - | - | 0.57 → 7.70 (13.5×) | - | - |
| Qwen3.8-Flash-Next AWQ | 881 → 1,604 (1.82×) | 996 → 1,646 (1.65×) | 17.3 → 26.0 (1.51×) | 17.4 → 27.6 (1.58×) | 78 → 90 (1.16×) |
| LFM2.5-24B-A2B | 2,530 → 5,124 (2.02×) | 311 → 3,540 (11.4×) | 17.8 → 38.3 (2.15×) | 14.5 → 31.7 (2.18×) | 90 → 153 (1.71×) |
| Flint FP8 | 471 → 4,137 (8.78×) | 127 → 2,121 (16.7×) | 13.8 → 63.0 (4.58×) | 11.0 → 48.7 (4.44×) | - |
| gemma-4-26B-A4B | 890 → 3,877 (4.35×) | 75 → 2,336 (31.1×) | 20.3 → 25.9 (1.28×) | 7.1 → 23.5 (3.33×) | 74 → 175 (2.36×) |
| gemma-4-26B-A4B AWQ | 867 → 3,358 (3.87×) | 76 → 2,151 (28.2×) | 28.1 → 38.2 (1.36×) | 7.8 → 33.3 (4.28×) | 78 → 225 (2.89×) |
| gemma-4-31B MXFP4 | 203 → 542 (2.67×) | 18.6 → 389 (21.0×) | 1.56 → 9.69 (6.21×) | 1.19 → 8.30 (6.99×) | 12 → 83 (6.81×) |
| gemma-4-31B QAT W4A16 | 179 → 535 (2.99×) | 17.0 → 382 (22.5×) | 8.16 → 10.76 (1.32×) | 3.09 → 9.22 (2.99×) | 17 → 93 (5.45×) |

- **Prefill** is where the plugin matters most: stock prefill time grows
  about 4x per doubling of context on this APU, strix's about 3x. At 256k
  Qwen3.6-35B-A3B takes 241 s with strix and 7,568 s stock (31x).
- **Decode** doubles on the 35B, LFM2.5 and the 27B INT8, and on every gemma
  at depth. On the 27B bf16, the 27B AWQ INT4 and the 35B W8A8 it is at
  parity at 2k: nothing the plugin replaces dominates their decode step.
- **FP8:** stock runs block FP8 through an untuned Triton FP8 GEMM (the 27B
  FP8 at 0.57 tok/s) and cannot load per-channel FP8 at all; strix decodes
  from the one-byte weights (W8A16).
- **No configuration is slower than stock** (lowest 0.98x, 16 sequences at
  2k on the 35B W8A8, inside run-to-run noise), except Qwen3.8-Flash-Next's
  2k prompts when their n-gram rows come from disk (median 541 against 716
  tok/s).
- **Rows missing:** stock cannot load the per-channel FP8 checkpoints
  (Sage-A1.5, MiniCPM-V-4.7, gemma-4-26B-A4B FP8) or run Inkling 2 Mini on
  gfx1151; it was not measured on the block-FP8 LFM2.5-24B-A2B FP8 and
  Muse-Glimmer-30B FP8. gemma-4-31B MXFP4 stock is fp4 x fp4 emulation, a
  slow path. Qwen3.8-Flash-Next's baseline keeps the libstrix GDN conv
  (stock's fails at start-up on this model) and fp8 KV; its batched column is
  bf16 KV.

Raon-1-mini runs only on the strix-vllm fork, so its stock is the image of
[Setup and method](#setup-and-method) with the plugin off
(`STRIX_DISABLE=all`): bf16 KV, the depth method above, stock stopped at 32k.
One request, stock → strix (speedup):

| Raon-1-mini | prefill | decode |
| --- | --- | --- |
| 2k | 1,138 → 4,163 (3.66×) | 19.0 → 47.9 (2.52×) |
| 8k | 1,140 → 4,291 (3.77×) | 18.6 → 47.1 (2.53×) |
| 32k | 898 → 3,305 (3.68×) | 16.7 → 44.9 (2.68×) |

Batched, 4-32 sequences decoding together after 2k or 8k of context, total
tok/s:

| sequences | after 2k | after 8k |
| ---: | --- | --- |
| 4 | 56 → 133 (2.37×) | 49 → 105 (2.15×) |
| 8 | 91 → 203 (2.23×) | 84 → 195 (2.32×) |
| 16 | 131 → 262 (2.00×) | 103 → 210 (2.05×) |
| 32 | 194 → 339 (1.75×) | 161 → 309 (1.92×) |

## NPU prefill

On wherever the host has the XDNA2 NPU and `GPU_UTIL` is at most 0.82
([docker.md](docker.md#npu-prefill)); how it works is in
[kernels.md](kernels.md#npu-prefill). Served, the recipe as it ships (DFlash 2,
prefix caching on, int8 KV for the 27B, fp8 for Flash-Next, bf16 for
Raon-1-mini) at
`GPU_UTIL=0.80`, the same image with `STRIX_DISABLE=npu` as the baseline
(`bench/container/ttft.py`); TTFT of the second send of each length, one
server run each; kernel 7.4.0-rc2. Raon-1-mini's NPU path is opt-in
(`STRIX_ENABLE=npu`); its row runs the default sites, the RDA layers'
`in_proj` and the MoE shared experts.

| model | prompt | NPU off | NPU on |
| --- | ---: | ---: | ---: |
| Qwen3.8-27B | 8,842 tokens | 12.33 s (717 tok/s) | 11.54 s (766 tok/s, **-6.4 %**) |
| | 17,628 tokens | 25.05 s (704 tok/s) | 23.49 s (751 tok/s, **-6.2 %**) |
| | 35,314 tokens | 53.95 s (655 tok/s) | 50.15 s (704 tok/s, **-7.0 %**) |
| Qwen3.8-Flash-Next AWQ | 8,842 tokens | 4.93 s (1,793 tok/s) | 4.66 s (1,898 tok/s, **-5.5 %**) |
| | 17,628 tokens | 10.15 s (1,738 tok/s) | 9.38 s (1,880 tok/s, **-7.6 %**) |
| | 32,237 tokens | 19.08 s (1,690 tok/s) | 17.57 s (1,835 tok/s, **-7.9 %**) |
| | 61,475 tokens | 36.88 s (1,667 tok/s) | 33.98 s (1,809 tok/s, **-7.9 %**) |
| Raon-1-mini (opt-in, `STRIX_ENABLE=npu`) | 8,911 tokens | 2.34 s (3,802 tok/s) | 2.19 s (4,073 tok/s, **-6.4 %**) |
| | 17,690 tokens | 5.08 s (3,484 tok/s) | 4.83 s (3,666 tok/s, **-4.9 %**) |
| | 35,379 tokens | 11.85 s (2,985 tok/s) | 11.25 s (3,146 tok/s, **-5.1 %**) |

Accuracy, NPU on against `STRIX_DISABLE=npu` on the same image
(`bench/model/kld_check.py`, four wikitext sequences, the 512-token tail
scored, chunked prefill of 8,192 so every step takes the NPU path; Flash-Next
with fp8 KV and its n-gram table on disk at `--gpu-memory-utilization 0.80`,
the 27B with int8 KV at 0.60). The floor is a second NPU-off run against the
first:

| model | depth | KLD mean / p95 | top-1 | perplexity | floor: KLD mean / top-1 / perplexity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 16,384 | 0.00187 / 0.00722 | 98.3 % | +0.34 % | 0 / 100 % / +0.00 % |
| Qwen3.8-Flash-Next AWQ | 16,384 | 0.01447 / 0.06494 | 95.5 % | +0.18 % | 0.01045 / 96.4 % / +0.26 % |
| | 32,768 | 0.01113 / 0.04266 | 95.8 % | +0.39 % | not measured |

GSM8K (250 questions, greedy, thinking off) with a 32-shot prefix from the
training split in front of every question, so each prompt (5,521-5,631
tokens) is prefilled in one step of more than 4,096 tokens and takes the NPU
path; one request at a time and prefix caching off, so no step carries draft
rows or a cached prefix (the plain `bench/container/gsm8k.py` prompts are far
below 4,096 tokens and never reach the NPU): Qwen3.8-Flash-Next AWQ 245/250 with
the NPU off and 246/250 with it on (1 and 2 questions only one side got right,
McNemar p = 1.0; the NPU-on run at `GPU_UTIL=0.72` and `MAX_MODEL_LEN=16384`,
which change no arithmetic, to keep 20 GiB of host memory free).

One layer's projection on real weights against an exact integer model of the
contract and against the bf16 GPU product (`bench/kernels/npu_proj.py`,
`npu_proj_qwen35.py`, Gaussian activations), and the NPU GEMM alone
(`npu-gemm`, random int8 data, checked against a CPU reference):

| what | rows | C16 vs integer model | error vs bf16 `torch.mm` | NPU | GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B GDN, layer 1 (16,480 x 5,120, two chains) | 8,192 | 100 % | 1.31 % | 39.9 ms | 31.4 ms |
| Qwen3.8-Flash-Next AWQ GDN, layer 0 (16,480 x 2,560) | 8,192 | 100 % | 1.73 % | 18.0 ms | 17.1 ms |
| Qwen3.8-Flash-Next AWQ QSA + indexer, layer 3 (13,952 x 2,560) | 8,192 | 100 % | 1.82 % | 15.4 ms | 13.9 ms |
| NPU GEMM alone, GDN shape (16,800 x 2,560, 14 commands) | 8,192 | equal to the CPU reference | | 15.43 ms (45.7 TOPS) | |

The NPU column of the projections includes the activation pack and the
epilogues on the GPU. The integer and epilogue checks cover 64 rows spread
over the kick (both bands, every row group), the error and the saturation
count all rows: no C16 value saturated.

Reading it:

- **Only prefill moves.** Steps below 4,096 tokens (1,024 on Raon-1-mini),
  steps carrying draft rows and graph capture keep the GPU path. One request at a time with DFlash 2,
  greedy, 16 prompts with up to 384 output tokens each, `GPU_UTIL=0.72` in both arms,
  generation takes 58.8 ms per token on the 27B with the NPU on and off (per
  prompt 0.999 +- 0.004 of the NPU-off time) and 19.5 / 19.9 ms on Flash-Next
  (0.983 +- 0.024). Eight requests at once on Flash-Next with the same KV cache
  in both arms (46,421 tokens): 62.8 +- 3.2 tok/s with the NPU and 64.3 +- 2.4
  without, over six waves each. The NPU's pinned memory makes the KV cache
  smaller at a given `GPU_UTIL`; at 0.72 that cache holds only two Flash-Next
  requests at a time (83.6 +- 8.2 tok/s with four, from 75,548 tokens), while at
  0.80-0.82 it holds far more than the recipe's four.
- **The NPU is not faster per row, it is hidden.** An 8,192-row projection
  takes 5-27 % longer on the NPU (with the pack and the epilogues) than on the
  GPU; the gain is that it runs while the GPU does the other bank's layer, so
  the GPU runs no input projection from the third layer on.
- **Accuracy** is the W8A8 projections, a change of arithmetic on purpose: the
  C16 values equal the integer model bit for bit, the bf16 results equal the
  model's epilogue, and what is left is int8 quantization of weights and
  activations and the shift's rounding (shift 9, the automatic one, on both
  models; no C16 value saturated in the 64 chains `STRIX_NPU_DIAG` counted in
  the KLD runs). The 27B's NPU-off path is deterministic, so its floor is 0;
  0.00187 is inside the plugin-against-stock range of the Qwen checkpoints
  (0.001-0.006). On Flash-Next the NPU adds 0.004 to a floor of 0.010, with
  the perplexity change inside the floor's.
- **Memory.** The runtime pins its weight panels and arenas (4.87 GiB for the
  27B's two runtimes) when it opens in vLLM's startup profile run and reserves
  as much in that run's peak, so `GPU_UTIL` covers the NPU too. Above
  `GPU_UTIL=0.82` the path stays off (`STRIX_NPU_MAX_UTIL`).
- **Scope.** Flash-Next's GDN and QSA input projections, and the 27B bf16's
  GDN projections (K = 5,120 as two chains); with `STRIX_ENABLE=npu`, also
  Raon-1-mini's RDA `in_proj` and shared experts. The quantized 27B
  checkpoints and every other model run the GPU path.

## Accuracy

KLD and GSM8K were measured on the same upstream vLLM as
[Against stock vLLM](#against-stock-vllm), Raon-1-mini's and
Qwen4-35B-A3B's on the image of [Setup and method](#setup-and-method) with
stock `STRIX_DISABLE=all`.

### KLD against stock

Each pair scores a 512-token teacher-forced tail of wikitext after
2k, 32k or 128k tokens of context and stores the top-20 logprobs at every
scored position, once stock and once with the plugin. KLD is the mean
per-position KL(stock ‖ strix) over the top-20; top-1 is how often both pick
the same argmax. PPL deltas are only comparable within a row.

| model | depth | top-1 | PPL stock → strix | KLD mean | KLD p95 |
| --- | ---: | ---: | --- | ---: | ---: |
| Qwen3.6-35B-A3B | 2k | 97.1% | 3.688 → 3.694 | 0.0049 | 0.0200 |
| | 32k | 97.0% | 3.306 → 3.304 | 0.0038 | 0.0111 |
| | 128k | 97.9% | 2.683 → 2.698 | 0.0027 | 0.0078 |
| Qwen3.6-35B-A3B FP8 | 2k | 97.0% | 3.648 → 3.671 | 0.0080 | 0.030 |
| | 32k | 97.0% | 3.324 → 3.331 | 0.0060 | 0.018 |
| Sage-A1.5 FP8 | 2k | 96.9% | 3.869 → 3.882 | 0.0049 | 0.015 |
| | 32k | 97.3% | 3.401 → 3.408 | 0.0038 | 0.013 |
| MiniCPM-V-4.7 FP8 | 2k | 97.6% | 3.720 → 3.739 | 0.0052 | 0.022 |
| | 32k | 97.8% | 3.420 → 3.435 | 0.0025 | 0.0095 |
| Qwen3.8-27B | 2k | 99.0% | 3.798 → 3.800 | 0.0008 | 0.0029 |
| | 32k | 99.3% | 3.360 → 3.376 | 0.0036 | 0.0025 |
| Qwen3.8-27B INT8 | 2k | 98.5% | 3.813 → 3.832 | 0.0022 | 0.0073 |
| | 32k | 97.6% | 3.375 → 3.394 | 0.0018 | 0.0063 |
| | 128k | 98.3% | 2.673 → 2.673 | 0.0022 | 0.0068 |
| Qwen3.8-27B AWQ INT4 | 2k | 98.3% | 3.865 → 3.874 | 0.0065 | 0.0067 |
| | 32k | 98.2% | 3.469 → 3.476 | 0.0015 | 0.0052 |
| Qwen3.8-27B FP8 | 2k | 97.4% | 3.807 → 3.806 | 0.0032 | 0.0092 |
| Qwen3.8-Flash-Next AWQ | 2k | 96.9% | 1.670 → 1.670 | 0.019 | 0.095 |
| | 32k | 96.8% | 3.056 → 3.074 | 0.0091 | 0.037 |
| | 128k | 98.1% | 2.442 → 2.443 | 0.0078 | 0.029 |
| Qwen4-35B-A3B | 2k | 94.6% | 3.717 → 3.767 | 0.0205 | 0.079 |
| | 32k | 95.1% | 3.478 → 3.473 | 0.0130 | 0.048 |
| LFM2.5-24B-A2B | 2k | 94.2% | 6.488 → 6.509 | 0.034 | 0.094 |
| | 32k | 95.5% | 5.711 → 5.798 | 0.023 | 0.082 |
| LFM2.5-24B-A2B FP8 | 2k | 90.2% | 6.404 → 6.687 | 0.077 | 0.25 |
| | 32k | 91.1% | 5.867 → 6.025 | 0.080 | 0.20 |
| Muse-Glimmer-30B FP8 | 2k | 98.3% | 3.894 → 3.893 | 0.0030 | 0.0096 |
| | 32k | 98.3% | 3.324 → 3.329 | 0.0023 | 0.0079 |
| gemma-4-26B-A4B | 2k | 85.5% | 16.33 → 16.50 | 0.28 | 1.28 |
| | 32k | 88.4% | 51.95 → 55.06 | 0.22 | 1.00 |
| | 128k | 88.5% | 28.95 → 33.80 | 0.20 | 0.98 |
| gemma-4-26B-A4B AWQ | 2k | 82.4% | 16.73 → 19.73 | 0.34 | 1.83 |
| | 32k | 88.3% | 19.59 → 22.02 | 0.23 | 0.89 |
| | 128k | 83.3% | 7.462 → 7.725 | 0.26 | 1.35 |
| gemma-4-26B-A4B FP8 | 2k | 100% | 14.34 → 14.34 | 0.0000 | 0.0000 |
| | 32k | 90.6% | 42.97 → 43.00 | 0.17 | 0.68 |
| gemma-4-31B MXFP4 | 2k | 59.7% | 13.44 → 13.29 | 1.54 | 5.58 |
| | 32k | 53.1% | 51.81 → 29.45 | 1.58 | 5.84 |
| gemma-4-31B QAT W4A16 | 2k | 92.0% | 14.78 → 14.94 | 0.028 | 0.091 |
| | 32k | 95.9% | 12.93 → 13.21 | 0.0062 | 0.020 |
| Raon-1-mini | 2k | 96.8% | 3.577 → 3.636 | 0.0090 | 0.034 |
| | 32k | 90.4% | 5.765 → 5.982 | 0.10 | 0.49 |

With int8 KV (`int8_per_token_head`, the recipes' cache), the same method;
Inkling 2 Mini's reference is the plugin on bf16 KV (an int8 cache needs the
plugin's kernels, so stock cannot run it):

| model | depth | top-1 | PPL ref → strix | KLD mean | KLD p95 |
| --- | ---: | ---: | --- | ---: | ---: |
| Qwen3.6-35B-A3B FP8 | 2k | 96.4% | 3.638 → 3.618 | 0.0081 | 0.032 |
| | 32k | 96.7% | 3.354 → 3.368 | 0.0059 | 0.020 |
| Qwen3.8-27B FP8 | 2k | 97.7% | 3.814 → 3.805 | 0.0033 | 0.011 |
| LFM2.5-24B-A2B FP8 | 2k | 88.4% | 6.436 → 6.678 | 0.074 | 0.27 |
| | 32k | 91.8% | 5.638 → 5.746 | 0.089 | 0.19 |
| Muse-Glimmer-30B FP8 | 2k | 98.3% | 3.888 → 3.882 | 0.0030 | 0.011 |
| | 32k | 98.2% | 3.319 → 3.325 | 0.0024 | 0.0087 |
| Flint FP8 | 2k | 91.9% | 5.527 → 5.540 | 0.057 | 0.16 |
| | 32k | 93.8% | 5.054 → 5.156 | 0.057 | 0.095 |
| Inkling 2 Mini | 2k | 97.4% | 3.804 → 3.804 | 0.0028 | 0.0094 |
| | 32k | 98.2% | 3.585 → 3.595 | 0.0027 | 0.0097 |

Reading it:

- **Qwen3.6 and Qwen3.8-27B are at the noise floor.** Two stock runs of the 27B INT8 differ by
  0.0006 on their own; every Qwen row is within a few times that, with
  97-99% top-1 agreement at every depth.
- **Qwen3.6-35B-A3B FP8** (0.006-0.008) is above the bf16 35B (0.003-0.005) for
  the same reason as the 27B FP8: stock quantizes activations to FP8, the plugin
  keeps them in bf16. Against the stock bf16 model the plugin is the closer of
  the two (table below). The speed fixes that kept the arithmetic (row padding, tile table)
  left every number bit-identical, since each output sums over K in the same
  order whatever the tile; the raw-decode kernels (exact fp16 weights, scale on
  the fp32 accumulator) moved KLD by less than 0.001.
- **Qwen3.8-27B FP8** (0.0032 at 2k) is slightly above the INT8 row. The two
  sides are different arithmetic: vLLM quantizes activations to FP8 and
  multiplies FP8 × FP8, the plugin keeps them in bf16. Perplexity is unchanged
  (-0.04%). Stock was run at 2k only; a 32k stock prefill was not attempted.
  The table below scores the plugin against stock bf16 instead, which is the
  quantization error plus the kernels.
- **Qwen3.8-Flash-Next** (0.008-0.019) is above the 27B floor. Its MoE GEMM
  quantizes activations to int8 per 128-group (`moe_w4a8`), which is a different
  arithmetic, not a bf16 reordering. Perplexity is unchanged at 2k and 128k
  and 0.6% higher at 32k. The reference is near-stock
  (every kernel off but `gdn_conv`; see Checkpoint notes).
- **Qwen4-35B-A3B** (0.0205 / 0.0130) is near its own floor: two stock runs
  differ by 0.0174 at 2k and 0.0119 at 32k (table below). KLD scores
  prefill only; decode also reads the bf16 dense layers from int8 copies
  (`dense_w8`), a change of arithmetic on purpose, and GSM8K is unchanged
  (245 / 243, McNemar p = 0.625).
- **LFM2.5** (0.02-0.03) is a real, small difference owned by attention.
- **gemma-4-26B** (0.2-0.3) is real but not a kernel defect. The plugin's
  attention is within 2-4 bf16 ulp of an fp32 reference at every context
  length, and on short chat text each replaced op moves the model by only
  0.02-0.03 nats with no top-1 flips. Over long context gemma amplifies
  bf16-level differences between two equally valid computations; Qwen,
  given the same kernels, does not. GSM8K is unchanged (247 / 247). Which
  side is closer to an fp32 model is not measured.
- **gemma-4-31B MXFP4** compares two different arithmetics (fp4 × fp4
  emulation against fp4 × bf16), so its KLD is not a pass/fail number.
- **gemma-4-31B qat** sits at its own floor: stock's Triton W4A16 kernel is
  split-K with a varying reduction order, so two stock runs differ by 0.014.
- **Raon-1-mini** (0.0090 at 2k, 0.10 at 32k) is as far from stock as stock
  is from the checkpoint's own Hugging Face code (0.0106 / 0.102), and one
  rounding-level change alone moves it 0.10-0.12 at 32k; GSM8K decides (see
  Checkpoint notes).

### FP8 against stock bf16

#### Qwen3.8-27B FP8

The plugin on the FP8 checkpoint, scored against the stock bf16 Qwen3.8-27B
reference sequences (same wikitext tails, top-20 logprobs). This is quantization
plus kernels, not kernel error alone.

| depth | top-1 | PPL bf16 stock → FP8 strix | KLD mean | KLD p95 |
| ---: | ---: | --- | ---: | ---: |
| 2k | 97.3% | 3.798 → 3.813 | 0.0043 | 0.0122 |
| 32k | 97.9% | 3.360 → 3.390 | 0.0051 | 0.0095 |

#### Qwen3.6-35B-A3B FP8

Same method: the plugin and stock vLLM on the FP8 checkpoint, each scored against
the stock bf16 Qwen3.6-35B-A3B reference sequences.

| depth | side | top-1 | PPL (bf16 stock → FP8) | KLD mean | KLD p95 |
| ---: | --- | ---: | --- | ---: | ---: |
| 2k | strix | 95.9% | 3.688 → 3.695 | 0.0090 | 0.031 |
| 2k | stock | 96.3% | 3.688 → 3.681 | 0.0114 | 0.043 |
| 32k | strix | 96.3% | 3.306 → 3.307 | 0.0070 | 0.021 |
| 32k | stock | 95.6% | 3.306 → 3.308 | 0.0084 | 0.027 |

The plugin is closer to bf16 than stock FP8 at both depths (KLD 17-21% lower).
The 128k point was not run for this model.

#### Qwen4-35B-A3B

Every run scored against one stock bf16 run (bf16 KV, n-gram table on disk),
same method; the first row is a second stock run of the same setup. The W8A8
and FP8 runs use fp8 KV, the recipes' cache. The bf16 checkpoint with its
table as int8 rows did not start stock at 32k.

| depth | run | top-1 | PPL (bf16 stock → run) | KLD mean | KLD p95 |
| ---: | --- | ---: | --- | ---: | ---: |
| 2k | stock again (floor) | 94.9% | 3.717 → 3.758 | 0.0174 | 0.070 |
| 2k | bf16, table on disk, strix | 94.6% | 3.717 → 3.767 | 0.0205 | 0.079 |
| 2k | bf16, table int8, stock | 94.5% | 3.717 → 3.779 | 0.0202 | 0.072 |
| 2k | bf16, table int8, strix | 94.1% | 3.717 → 3.746 | 0.0204 | 0.082 |
| 2k | W8A8, strix | 93.6% | 3.717 → 3.772 | 0.0266 | 0.111 |
| 2k | FP8, stock | 93.1% | 3.717 → 3.731 | 0.0290 | 0.123 |
| 2k | FP8, strix | 93.2% | 3.717 → 3.753 | 0.0240 | 0.091 |
| 32k | stock again (floor) | 95.7% | 3.478 → 3.485 | 0.0119 | 0.044 |
| 32k | bf16, table on disk, strix | 95.1% | 3.478 → 3.473 | 0.0130 | 0.048 |
| 32k | bf16, table int8, strix | 96.0% | 3.478 → 3.476 | 0.0132 | 0.048 |
| 32k | W8A8, strix | 94.6% | 3.478 → 3.473 | 0.0205 | 0.073 |
| 32k | FP8, stock | 95.0% | 3.478 → 3.488 | 0.0206 | 0.074 |
| 32k | FP8, strix | 95.1% | 3.478 → 3.494 | 0.0173 | 0.060 |

- **Stock is not deterministic here:** two stock runs differ by more than
  the plugin adds to the bf16 checkpoint (0.0174 against 0.0205 at 2k,
  0.0119 against 0.0130 at 32k).
- **The int8 n-gram table** scores as the table on disk (0.0204 / 0.0132
  against 0.0205 / 0.0130), and stock with it 0.0202 at 2k.
- **FP8:** the plugin is closer to bf16 than stock FP8 at both depths (0.0240
  against 0.0290 at 2k, 0.0173 against 0.0206 at 32k): stock quantizes
  activations to FP8, the plugin keeps them in bf16.
- **W8A8** (0.0266 / 0.0205) is the local data-free conversion, int8 weights
  and activations; it has no stock run.

### The compressed-tensors FP8 checkpoints

- **LFM2.5 FP8** (0.08) differs because stock rounds activations to FP8 and the
  plugin does not: against the bf16 LFM2.5 at 2k the plugin is the closer of
  the two (KLD 0.078 vs 0.092 for stock FP8).
- **gemma-4-26B FP8** is bit-identical to its bf16 weights at 2k. At 32k the
  scored tail is a 512-token last chunk, which the fused FP8 kernel takes (it
  applies the scale in fp32 to the exact FP8 values; the bf16 copy holds
  rounded weights). Sending those rows through the dequant + hipBLASLt path
  instead makes 32k bit-identical too (KLD 0.0000, 100 % top-1), so the 0.17 is
  that rounding difference, which gemma amplifies as it does for the bf16
  checkpoint (0.2-0.3 above).
- **Sage-A1.5 and MiniCPM-V-4.7** (0.004-0.005) sit at the bf16 35B's level.

### GSM8K

Greedy, n = 250 unless noted; "-" is a side not run.

| model | stock | strix |
| --- | ---: | ---: |
| Qwen3.6-35B-A3B (n = 1319) | 1254 | 1249 |
| Qwen3.6-35B-A3B + MTP 2 | 237 | 238 |
| Qwen3.6-35B-A3B FP8 | - | 240 |
| Sage-A1.5 FP8 | - | 236 |
| MiniCPM-V-4.7 FP8 | - | 242 |
| Qwen3.8-27B | 237 | 235 |
| Qwen3.8-27B AWQ INT4 | 241 | 238 |
| Qwen3.8-27B FP8 | - | 238 |
| Qwen3.8-Flash-Next AWQ, bf16 / int8 KV | - | 242 / 244 |
| Qwen4-35B-A3B | 245 | 243 |
| Qwen4-35B-A3B W8A8 | 244 | 241 |
| Qwen4-35B-A3B FP8 | 244 | 241 |
| LFM2.5-24B-A2B | 196 | 197 |
| LFM2.5-24B-A2B FP8 | - | 202 |
| Muse-Glimmer-30B FP8 | - | 224 |
| Flint FP8 | - | 224 |
| gemma-4-26B-A4B | 247 | 247 |
| gemma-4-26B-A4B FP8 | - | 242 |
| Raon-1-mini, without / with DFlash 2 | 239 | 236 / 236 |
| Raon-1-mini, without / with DFlash 2 (n = 1319) | 1230 | 1228 / 1229 |

No paired difference is significant (Raon-1-mini against stock: McNemar p =
0.250 without the draft and 0.375 with it; on all 1319 questions 0.851 and
1.000; Qwen4-35B-A3B 0.625, W8A8 and FP8 0.375). Stock was not run on the
other FP8 checkpoints: per-channel FP8 does not load, and the 27B FP8 decodes at 0.57
tok/s, which would take hours.

## Checkpoint notes

- **Qwen3.8-Flash-Next AWQ** streams its 102 GB n-gram table from disk
  (`engram_config={"disk_offload": true}`; it does not fit in RAM beside the
  model). Its runs use the served settings: fp8 KV, 16,384-token prefill
  chunks, `--gpu-memory-utilization 0.75` in the depth runs (0.85 served). Each token reads 16
  rows of the table and only about 17 GB stays in the page cache, so a
  request whose rows are not cached waits on the drive (about 100k random
  reads a second): about 0.3 s at 2k. A row cache of the same size would
  save 17 % of the reads (59.8 % against 66.5 % hits replaying 6 million
  tokens of real chats). fp8 KV scores KLD 0.0225 against bf16 KV at 2k
  (top-1 96.96 %), about what any numeric change costs at 2k (int8 K alone
  0.0204, V alone 0.0197). Its stock reference keeps the libstrix GDN conv:
  with vLLM's own the engine fails at start-up.
- **Qwen4-35B-A3B** needs the fork (`qwen4_moe`, served by the Flash-Next
  code) and runs fp8 KV.
  - **n-gram table:** the FP8 checkpoint's FP8 table (about 20 GB) and the
    W8A8 int8 table (about 21 GB) sit in GPU memory. The bf16 table, 38 GiB,
    is streamed from disk by the recipe (piecewise CUDA graphs only), or
    stored as int8 rows while loading with `"table_dtype": "int8"` (19.4 GiB,
    full graphs); the hot-A/B bf16 numbers use the int8 table. Relative L2
    error of the table rows against bf16: int8 per row 0.0064, FP8 0.0266.
    KLD against stock bf16 is the same either way (table on disk 0.0205 /
    0.0130 at 2k / 32k, int8 table 0.0204 / 0.0132; see
    [the KLD table](#qwen4-35b-a3b)).
  - **W8A8** is converted locally from the bf16 checkpoint by
    `bench/model/quant_w8a8.py`, without calibration data: int8 weights with
    one scale per output channel (the scale chosen data-free per row), int8
    activations per token at run time (decode-sized batches keep bf16
    activations, `w8a8_decode` in
    [kernels.md](kernels.md#turning-kernels-on-and-off)), the n-gram table
    int8 with one fp16 scale per row.
  - **W8A8 prefill does not beat FP8** (hot-A/B, 2k / 8k / 32k: 0.6144 /
    2.3027 / 9.7473 s against 0.6098 / 2.2853 / 9.7864 s): int8 WMMA runs at
    the bf16 rate on gfx1151, and the experts are bound by weight reads, one
    byte per weight in both checkpoints.
  - **Speculative check:** `spec_equiv.py` at its 1.0 margin fails on some
    settings and passes on their neighbours, stock included: stock with MTP 2
    diverged where its no-draft baseline's top two were 4.88 apart, while the
    plugin's MTP 2 runs pass; the plugin fails with MTP 4 (2.0) and with the
    DFlash 2 draft at 4 and 5 tokens (2.625, 1.5) and passes at 3, 6 and 7
    tokens. Plain decode without a draft departs from what a prefill
    of the same text predicts at a few ambiguous positions (by up to 3.5 nats
    stock, 4.875 with the plugin), so each output is scored instead by its
    prefill regret: every generated token's logprob gap to the top token when
    the no-draft model prefills prompt and output (FP8, 8 prompts, 256
    tokens). With a draft the largest regrets stay within what plain decode
    reaches (3.5-4.875): stock MTP 2 4.5, MTP 4 2.5, DFlash 2 at 4 tokens 4.375; plugin MTP 4
    4.625, DFlash 2 at 4 tokens 3.0. Every run, with or without a draft, has
    6-13 of its 1,830-1,902 tokens above 1.0. The decode kernels give a row
    the same result whatever the batch (`hc_dec_mix` and `w8a16_skinny_gemm`
    bitwise over 1-8 rows, `qsa_decode` within 2.4e-4, `moe_decode` within
    1.9e-6).
  - **DFlash 2 draft:** slower than MTP 2. FP8 at 1 / 8 requests: MTP 2
    69.9 / 163.9 tok/s, the draft at its best (3 tokens) 67.7 / 144.4 and
    below that at 2 and 4-7 tokens; W8A8: MTP 2 68.0 / 158.4, the draft at 2
    tokens 67.9 / 153.4 ([appendix](#appendix-qwen4-35b-a3b)). The recipes
    ship MTP 2.
  - **Settings:** speculation served at `GPU_UTIL` 0.75 (W8A8, FP8) and 0.80
    (bf16); hot-A/B at 0.60 (W8A8, FP8) and 0.78 (bf16 with the int8 table,
    4 sequences, 8,192-token chunks). The bf16 GSM8K runs use
    `--enforce-eager`, `--language-model-only` and a 4,096-token context.
- **Flint FP8, gemma-4-26B-A4B FP8, gemma-4-31B MXFP4** move far under a
  change of attention kernel alone: switching only the prefill attention to
  vLLM's Triton kernel scores KLD 0.32 against the plugin's own gemma-4-26B-A4B
  FP8 output at 2k, and Flint FP8 at 32k gives 0.036 to 0.057 against stock
  depending on which of three prefill kernels runs (0.049 on Triton). Their
  KLD rows reflect that spread, not one kernel's error.
- **Qwen3.8-27B INT8, gemma-4-26B-A4B, gemma-4-31B QAT W4A16** are served at
  `GPU_UTIL` 0.84 in the speculative tables: at 0.85 with the draft the container's memory
  guard stopped them on this host (lowest free memory at 0.84: Qwen3.8-27B
  INT8 12.0 GiB, gemma-4-31B QAT W4A16 10.2 GiB).
- **LFM2.5-24B-A2B FP8** greedy output depends on the batch shape even
  without speculation: the same 8 prompts alone and 8 at once diverge at
  top-1 / top-2 gaps up to 1.375 (its logprobs move in bf16 steps of 0.125),
  so its speculative check accepts gaps up to 1.5.
- **Flint FP8** needs the strix-vllm fork, which runs it on ROCm. Its experts
  run the FP8 kernel with a bf16 intermediate (the fused silu(gate) * up
  reaches 90,112, past the fp16 range).
- **Inkling 2 Mini** needs the fork; its int8 KV needs the plugin's kernels.
  Its depth runs use 8,192-token prefill chunks.
- **Sage-A1.5 FP8, MiniCPM-V-4.7 FP8, gemma-4-26B-A4B FP8** are
  compressed-tensors per-channel FP8; for KLD the stock side is an exact bf16
  copy of the same weights. MiniCPM-V-4.7 is measured text only.
- **Sage-A1.5** decodes slower than Qwen3.6-35B-A3B FP8 (42.4 against 53.3
  tok/s at 2k): it keeps the linear-attention projections in bf16.
- **Raon-1-mini** needs the fork (no stock vLLM runs it on ROCm), so its
  stock is the same image with `STRIX_DISABLE=all`. Every run used the
  default reasoning effort, `high` (`RAON_REASONING_EFFORT` is one level for
  every request, see [docker.md](docker.md#recipes)).
  - **bf16 KV only:** only its 7 MLA layers keep KV, and vLLM's MLA backend
    has no `int8_per_token_head` path, so it is absent from the int8 tables.
  - **int8 dense linears:** the plugin decodes its bf16 dense linears and LM
    head from int8 copies (`dense_w8`, and `dense_w8_verify` for 9-64 verify
    rows), a change of arithmetic on purpose, accepted on GSM8K (236 against
    stock's 239, McNemar p = 0.250; on all 1319 questions 1228 against 1230,
    p = 0.851).
  - **KLD at 32k** is about 0.10 for any rounding-level change. Stock is
    bit-deterministic (a second stock run: KLD 0, 100 % top-1), but each of
    the MoE expert, conv and gated-norm kernels on alone scores 0.10-0.12
    against it (top-1 89.9-90.8 %), and stock against the checkpoint's own
    Hugging Face code in bf16 scores 0.0106 at 2k and 0.102 at 32k, as far
    as the plugin is from stock (0.0090 / 0.10). GSM8K is the arbiter.

## Appendix: Qwen4-35B-A3B

All three checkpoints with the plugin on, fp8 KV (the recipes' cache).
Stock was not timed on this model; its stock runs are KLD and GSM8K only.

- **No-draft speed:** `bench/model/hot_ab.py` in one persistent engine
  ([hot-ab.md](hot-ab.md#persistent-engine)), the recipe with `NO_SPEC=1`,
  wikitext prompts, prefix caching off, a 34,816-token context; medians over
  4 rounds (prefill) or 3 (decode). Prefill is one request; decode is 1, 4
  or 8 sequences decoding together after 2k of context, 128 steps (batch 8:
  64 steps, a second engine on the same decode kernels), total tok/s. W8A8
  and FP8 at `--gpu-memory-utilization 0.60`, 16,384-token chunks, 8
  sequences; bf16 with the n-gram table stored as int8 rows at 0.78,
  8,192-token chunks, 4 sequences (no batch 8).
- **Speculation:** `bench/container/spec_equiv.py` as in
  [Setup and method](#setup-and-method), at 1 and 8 requests, the recipe as
  it ships (bf16: table on disk) at `GPU_UTIL` 0.80 (bf16) and 0.75 (W8A8,
  FP8), with `MTP=0`, 2 (the default) and 3.
- **Prefill with the MTP head:** served TTFT of a chat request with
  `max_tokens=1`, the recipe with `MTP=0` and `MTP=2` at the same
  `GPU_UTIL`, median of three different prompts per length.
- **KLD and GSM8K:** as in [Accuracy](#accuracy); the KLD reference is one
  stock run of the bf16 checkpoint with bf16 KV and the table on disk.

No draft (hot-A/B):

| | Qwen4-35B-A3B (int8 table) | Qwen4-35B-A3B W8A8 | Qwen4-35B-A3B FP8 |
| --- | ---: | ---: | ---: |
| decode, 1 / 4 / 8 sequences, tok/s | 37.7 / 84.9 / - | 51.0 / 117.2 / 154.5 | 51.5 / 115.1 / 150.0 |
| prefill 2k, s (tok/s) | 0.7004 (2,924) | 0.6144 (3,333) | 0.6098 (3,358) |
| prefill 8k, s (tok/s) | 2.3108 (3,545) | 2.3027 (3,558) | 2.2853 (3,585) |
| prefill 32k, s (tok/s) | 9.9161 (3,305) | 9.7473 (3,362) | 9.7864 (3,348) |

Served, tok/s at 1 / 8 requests, tokens accepted per step, KV tokens at the
`GPU_UTIL` of the run, and the largest top-1 / top-2 gap of the baseline at
a divergence:

| | Qwen4-35B-A3B | Qwen4-35B-A3B W8A8 | Qwen4-35B-A3B FP8 |
| --- | ---: | ---: | ---: |
| no draft | 34.3 / 81.7 | 45.9 / 136.9 | 46.1 / 133.2 |
| MTP 2 (recipe) | 49.6 / 92.8 | 68.0 / 163.1 | 69.9 / 159.8 |
| MTP 3 | 45.1 / 82.7 | 61.4 / 151.5 | 64.3 / 147.4 |
| tokens per step, MTP 2 / 3 | 2.41 / 2.61 | 2.35 / 2.53 | 2.42 / 2.60 |
| KV tokens, no draft | 1,816,803 | 2,677,873 | 2,461,240 |
| KV tokens, MTP 2 / 3 | 1,130,916 / 1,094,930 | 1,824,925 / 1,758,282 | 1,707,296 / 1,646,392 |
| largest gap, MTP 2 / 3 | 0.625 / 0.625 | 0.75 / 0.75 | 0.625 / 0.5 |

The Qwen4-35B-A3B DFlash 2 draft against the MTP head, served the same way
(FP8 rows from two runs: no draft 46.1 / 133.4 tok/s in the one with MTP and
2-4 draft tokens, 45.5 / 129.9 in the one with 5-7; W8A8 no draft 45.9 /
136.5):

| checkpoint | configuration | 1 / 8 requests | tokens per step | KV tokens | largest gap | check |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| W8A8 | MTP 2 | 68.0 / 158.4 | 2.35 | 1,824,925 | 0.75 | pass |
| | DFlash 2, 2 tokens | 67.9 / 153.4 | 2.20 | 1,972,321 | 0.75 | pass |
| | DFlash 2, 3 tokens | 67.8 / 150.6 | 2.46 | 1,905,012 | 0.75 | pass |
| FP8 | MTP 2 | 69.9 / 163.9 | 2.42 | 1,707,296 | 0.5 | pass |
| | MTP 3 | 64.3 / 148.8 | 2.60 | 1,646,392 | 0.5 | pass |
| | DFlash 2, 2 tokens | 66.0 / 140.0 | 2.16 | 1,795,998 | 0.5 | pass |
| | DFlash 2, 3 tokens | 67.7 / 144.4 | 2.43 | 1,735,214 | 0.5 | pass |
| | DFlash 2, 4 tokens | 65.3 / 141.6 | 2.62 | 1,555,767 | 2.625 | fail |
| | DFlash 2, 5 tokens | 58.5 / 124.0 | 2.68 | 1,465,246 | 1.5 | fail |
| | DFlash 2, 6 tokens | 59.9 / 123.6 | 2.79 | 1,346,466 | 0.5 | pass |
| | DFlash 2, 7 tokens | 56.4 / 121.5 | 2.85 | 1,313,265 | 0.5 | pass |

With a bf16 KV cache the draft (FP8, 3 tokens) accepts the same 2.43 tokens
per step (64.5 / 143.0 tok/s, 1,032,951 KV tokens). The failed checks are
the 1.0-margin failures this model shows with and without the plugin; the
outputs are judged by prefill regret (see
[Checkpoint notes](#checkpoint-notes)).

Prefill with the MTP head, served TTFT, `MTP=0` → `MTP=2` (W8A8 not
measured):

| prompt | Qwen4-35B-A3B (table on disk) | Qwen4-35B-A3B FP8 |
| ---: | --- | --- |
| 2,036 tokens | 0.680 → 0.696 s (+2.3 %) | 0.594 → 0.615 s (+3.5 %) |
| 8,180 tokens | 2.472 → 2.584 s (+4.5 %) | 2.396 → 2.492 s (+4.0 %) |
| 32,623 tokens | 10.637 → 11.124 s (+4.6 %) | 10.655 → 11.213 s (+5.2 %) |

The extra time is the MTP head's own prefill pass over the prompt. With a
draft configured, the GDN layers' gated norm of prefill batches runs on the
strix kernel (`rms_norm_gated` in
[kernels.md](kernels.md#turning-kernels-on-and-off)); on FLA's kernel the
same FP8 prefill takes 11.8 ms instead of 1.5 ms per layer call at 8k rows.

Accuracy and memory:

| | Qwen4-35B-A3B | Qwen4-35B-A3B W8A8 | Qwen4-35B-A3B FP8 |
| --- | ---: | ---: | ---: |
| KLD against stock bf16, 2k / 32k (floor 0.0174 / 0.0119) | 0.0205 / 0.0130 | 0.0266 / 0.0205 | 0.0240 / 0.0173 |
| top-1, 2k / 32k | 94.6 / 95.1 % | 93.6 / 94.6 % | 93.2 / 95.1 % |
| GSM8K, stock → strix (McNemar p) | 245 → 243 (0.625) | 244 → 241 (0.375) | 244 → 241 (0.375) |
| weights / KV cache, `GPU_UTIL` 0.85, MTP 2 | 75.1 / 22.5 GiB | 58.6 / 38.8 GiB | 60.2 / 37.1 GiB |
| KV tokens / 131k requests | 1,559,420 / 11.9 | 2,683,615 / 20.5 | 2,565,986 / 19.6 |
| lowest host `MemAvailable` during startup | 13 GiB | 12 GiB | 14 GiB |

With the bf16 table stored as int8 rows instead of on disk, the bf16
checkpoint loads 91.05 GiB and leaves 2.09 GiB of KV (153,506 tokens) at
`GPU_UTIL` 0.78 without the MTP head.
