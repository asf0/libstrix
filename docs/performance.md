# Performance

libstrix on one gfx1151 APU (Strix Halo, 128 GB unified memory); every recipe
lives in [docker.md](docker.md). Ratios are the durable reference across ROCm
and vLLM versions.

- [Setup and method](#setup-and-method)
- [Summary and speed by depth](#summary-and-speed-by-depth)
- [Speculative decoding](#speculative-decoding)
- [Against stock vLLM](#against-stock-vllm)
- [NPU prefill](#npu-prefill)
- [Accuracy](#accuracy)
- [Checkpoint notes](#checkpoint-notes)

## Setup and method

- **Base image:** vLLM 0.35 (`strix-vllm` fork on upstream main 2026-12-09),
  torch 2.14.0+rocm10.1.0, HIP 7.16.
- **Depth (`bench/model/profile_model.py`):** 1 request per depth in a fresh
  engine (random tokens, 128 decode steps, `--max-num-seqs 1`, prefix caching
  off, 8,192-tok chunks or 16,384 on Qwen4/Flash-Next; 2k/32k take faster of 2).
- **Served (`bench/container/spec_equiv.py`):** shipped recipes, 8 coding
  prompts x 256 tokens greedy (1, 4, 8 concurrent requests); `spec_speed.py`
  runs 16 prompts (plus `--thinking` at 512 tokens); `ttft.py` measures served
  prefill TTFT (`max_tokens=1`).
- **Quality (`bench/model/kld_check.py`, `bench/container/gsm8k.py`):** 512-tok
  wikitext tail mean KLD over top-20 logprobs and paired greedy GSM8K (`n = 250`
  or `1,319`, McNemar test).
- **Stock:** `STRIX_DISABLE=all` (or upstream `899a1689e2` where noted).

## Summary and speed by depth

Default KV (`int8_per_token_head`; Qwen3.8-Flash-Next and Qwen4-35B-A3B `fp8` KV),
tok/s. Auto-NPU models (`Qwen3.8-27B`, `Qwen3.8-Flash-Next AWQ`, `Qwen4-35B-A3B`)
run with XDNA2 NPU prefill on (`STRIX_NPU=1`):

| model | prefill 2k / 32k / 64k | decode 2k / 32k / 64k | served w/ draft (1 / 8) | draft gain (1 / 8) |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | 3,677 / 3,068 / 2,443 | 34.2 / 32.6 / 31.1 | 47.2 / 130.0 | 1.47× / 1.37× |
| Qwen3.6-35B-A3B W8A8 | 4,249 / 3,117 / 2,478 | 41.5 / 39.1 / 37.0 | 59.3 / 180.9 | 1.53× / 1.41× |
| Qwen3.6-35B-A3B FP8 | 3,793 / 2,968 / 2,380 | 53.3 / 49.1 / 45.0 | 94.6 / 229.1 | 1.81× / 1.57× |
| Sage-A1.5 FP8 | 3,901 / 2,959 / 2,371 | 42.4 / 39.7 / 36.7 | 76.0 / 204.6 | 1.90× / 1.52× |
| MiniCPM-V-4.7 FP8 | 3,923 / 3,321 / 2,593 | 42.3 / 39.6 / 37.5 | 68.8 / 209.7 | 1.72× / 1.52× |
| Qwen3.8-27B | 801 / 761 / 658 | 4.5 / 4.4 / 4.3 | 13.7 / 54.8 | 3.11× / 1.99× |
| Qwen3.8-27B INT8 | 689 / 581 / 519 | 7.9 / 7.6 / 7.3 | 21.7 / 72.5 | 2.78× / 1.76× |
| Qwen3.8-27B AWQ INT4 | 688 / 580 / 517 | 14.5 / 13.7 / 12.9 | 44.5 / 167.1 | 3.07× / 1.94× |
| Qwen3.8-27B AWQ MXFP4 | 656 / 583 / 519 | 13.3 / 12.5 / 11.7 | 23.3 / 62.5 | 1.85× / 1.36× |
| Qwen3.8-27B FP8 | 661 / 608 / 539 | 8.3 / 8.0 / 7.7 | 31.0 / 137.6 | 3.73× / 2.49× |
| Qwen3.8-Flash-Next AWQ | 1,532 / 1,940 / 1,906 | 29.8 / 31.2 / 30.9 | 39.9 / 96.5 | 1.94× / 1.66× |
| Qwen4-35B-A3B | 2,626 / 3,957 / 3,633 | 40.1 / 39.1 / 39.1 | 49.6 / 92.8 | 1.45× / 1.14× |
| Qwen4-35B-A3B W8A8 | 3,730 / 4,392 / 3,965 | 51.3 / 50.7 / 50.3 | 72.8 / 177.4 | 1.47× / 1.32× |
| Qwen4-35B-A3B GPTQ-Int4 | 3,864 / 4,413 / 3,967 | 60.5 / 59.7 / 59.2 | 83.7 / 240.8¹ | 1.48× / 1.34× |
| Qwen4-35B-A3B FP8 | 3,631 / 4,243 / 3,844 | 51.7 / 51.1 / 50.6 | 73.1 / 185.9 | 1.45× / 1.38× |
| LFM2.5-24B-A2B | 5,389 / 5,356 / 4,231 | 39.7 / 37.3 / 35.1 | no draft | no draft |
| LFM2.5-24B-A2B FP8 | 5,769 / 5,023 / 4,045 | 55.2 / 50.7 / 46.9 | 68.0 / 231.3 | 1.31× / 1.45× |
| Muse-Glimmer-30B FP8 | 706 / 706 / 654 | 8.3 / 8.2 / 8.2 | 32.6 / 117.6 | 4.13× / 1.95× |
| Flint FP8 | 4,763 / 3,564 / 2,545 | 65.9 / 57.7 / 51.4 | 72.6 / 194.2 | 1.20× / 1.14× |
| Inkling 2 Mini | 2,663 / 2,591 / 2,285 | 48.9 / 43.6 / 39.2 | 74.2 / 183.5 | 1.54× / 1.43× |
| gemma-4-26B-A4B | 4,008 / 3,216 / 2,436 | 26.8 / 25.8 / 24.8 | 52.3 / 160.3 | 1.97× / 1.95× |
| gemma-4-26B-A4B AWQ | 3,938 / 3,060 / 2,338 | 38.7 / 36.6 / 34.6 | 82.2 / 317.6 | 2.13× / 1.99× |
| gemma-4-26B-A4B FP8 | 3,871 / 3,087 / 2,358 | 40.4 / 38.2 / 36.1 | 80.4 / 266.2 | 2.01× / 1.86× |
| gemma-4-31B | 625 / 506 / 419 | 3.8 / 3.7 / 3.6 | 10.2 / 60.9 | 2.76× / 2.26× |
| gemma-4-31B FP8 | 546 / 485 / 405 | 6.9 / 6.6 / 6.3 | 16.4 / 80.8 | 2.52× / 1.75× |
| gemma-4-31B MXFP4 | 539 / 467 / 392 | 9.8 / 9.1 / 8.5 | 15.6 / 77.2 | 1.75× / 1.48× |
| gemma-4-31B QAT W4A16 | 536 / 457 / 385 | 11.0 / 10.2 / 9.5 | 15.9 / 89.7 | 1.61× / 1.36× |
| Raon-1-mini | 4,154 / 3,294 / 2,497 | 47.9 / 45.3 / 43.0 | 70.0 / 159.5 | 1.48× / 1.26× |

¹ `Qwen4-35B-A3B GPTQ-Int4` `spec_equiv` (`dense_w8_verify`); with recipe default `STRIX_LM_HEAD_W8=w4rescore`, `spec_speed.py` measures `89.4 / 231.2 tok/s` (`89.0 / 226.3` thinking).

- **Prefill:** 3.6–5.8k tok/s at 2k on MoE models (`2.3–4.2k` at 64k), `3,957–4,413 tok/s` across Qwen4 at 32k depth with `banks3` NPU prefill (`4,554 tok/s` offline 8k on GPTQ-Int4), 2.7k on Inkling 2 Mini, `1.5–1.9k` on Flash-Next (`1,940 / 1,906` at 32k/64k with NPU), and `540–801` on dense 27B/31B (`761 / 658` at 32k/64k on 27B bf16 with NPU).
- **Decode & KV dtype:** Quantized MoEs gain 1.2–1.6× over bf16 (`60.5 tok/s` at 2k on Qwen4 GPTQ-Int4; Raon-1-mini 128k `1,684` prefill / `39.0` decode) and quantized dense models gain 1.8–3.2× (Qwen3.8-27B `4.5 -> 14.5`, gemma-4-31B `3.8 -> 11.0`). Default `int8_per_token_head` KV doubles capacity and lifts 64k decode over bf16 KV (Qwen3.6 FP8 `45.0` vs `40.9`, Inkling 2 Mini `39.2` vs `31.2`, Flint `51.4` vs `43.3`).
- **NPU & memory settings:** Depth sweeps ran with `STRIX_NPU=1` on `Qwen4-35B-A3B` ×4 (`GPU_UTIL=0.80`), `Qwen3.8-Flash-Next AWQ` (`0.75`), and `Qwen3.8-27B` (`0.60`), and GPU-only at `0.60` elsewhere (`Qwen4 GPTQ-Int4` with `w4rescore`; bf16 with disk-offloaded n-gram table).
- **Speculation:** Speeds every recipe (`1.20–4.13×` at 1 request, `1.14–2.49×` at 8), with Qwen3.6 FP8 `94.6 / 229.1`, Qwen4 GPTQ-Int4 `89–90 / 231–241` (`MTP=2`), and gemma-4-26B AWQ `82.2 / 317.6 tok/s`.

## Speculative decoding

Served `spec_equiv.py` (1 / 4 / 8 concurrent requests; diverges only on baseline near-ties `<= 1.0`, `1.5` LFM2.5 FP8, or within plain-decode prefill regret on Qwen4):

| model | without draft (1 / 4 / 8) | with draft (1 / 4 / 8) | tok/step | max gap | draft KV |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen3.6-35B-A3B | 32.2 / 68.7 / 95.0 | 47.2 / 98.1 / 130.0 | 3.74 | 0.25 | 26 % |
| Qwen3.6-35B-A3B W8A8 | 38.7 / 90.9 / 128.1 | 59.3 / 123.4 / 180.9 | 3.53 | 0.25 | 17 % |
| Qwen3.6-35B-A3B FP8 | 52.2 / 109.2 / 146.3 | 94.6 / 206.3 / 229.1 | 4.42 | 0.5 | 17 % |
| Sage-A1.5 FP8 | 40.1 / 94.3 / 134.9 | 76.0 / 199.4 / 204.6 | 4.21 | 0.5 | 28 % |
| MiniCPM-V-4.7 FP8 | 40.1 / 99.6 / 138.4 | 68.8 / 165.5 / 209.7 | 3.44 | 0.375 | 40 % |
| Qwen3.8-27B | 4.4 / 15.9 / 27.5 | 13.7 / 39.5 / 54.8 | 3.86 | 0.125 | 15 % |
| Qwen3.8-27B INT8 | 7.8 / 26.1 / 41.2 | 21.7 / 54.3 / 72.5 | 3.93 | 0.25 | 13 % |
| Qwen3.8-27B AWQ INT4 | 14.5 / 49.5 / 86.3 | 44.5 / 149.2 / 167.1 | 4.91 | 0.125 | 12 % |
| Qwen3.8-27B AWQ MXFP4 | 12.6 / 30.0 / 46.1 | 23.3 / 49.9 / 62.5 | 3.82 | 0.125 | 12 % |
| Qwen3.8-27B FP8 | 8.3 / 30.4 / 55.3 | 31.0 / 104.8 / 137.6 | 4.72 | 0.125 | 12 % |
| Qwen3.8-Flash-Next AWQ | 20.6 / 49.4 / 58.3 | 39.9 / 72.9 / 96.5 | 3.11 | 0.625 | 16 % |
| Qwen4-35B-A3B | 34.3 / - / 81.7 | 49.6 / - / 92.8 | 2.41 | 0.625 | 38 % |
| Qwen4-35B-A3B W8A8 | 49.6 / 101.0 / 134.1 | 72.8 / 141.3 / 177.4 | 2.53 | 0.375 | 28 % |
| Qwen4-35B-A3B GPTQ-Int4 | 56.6 / 125.3 / 180.1 | 83.7 / 184.1 / 240.8 | 2.47–2.51 | 1.0 | 29 % |
| Qwen4-35B-A3B FP8 | 50.4 / 99.9 / 134.9 | 73.1 / 143.5 / 185.9 | 2.57 | 0.875 | 27 % |
| LFM2.5-24B-A2B FP8 | 51.9 / 111.2 / 159.6 | 68.0 / 134.1 / 231.3 | 3.06 | 0.125 | 35 % |
| Muse-Glimmer-30B FP8 | 7.9 / 29.7 / 60.3 | 32.6 / 77.7 / 117.6 | 7.08 | 0.062 | 18 % |
| Flint FP8 | 60.5 / 135.1 / 170.2 | 72.6 / 146.9 / 194.2 | 2.59 | 0.75 | 7 % |
| Inkling 2 Mini | 48.2 / - / 128.5 | 74.2 / - / 183.5 | 4.08 | 0.25 | 7 % |
| gemma-4-26B-A4B | 26.6 / 61.0 / 82.0 | 52.3 / 121.3 / 160.3 | 3.77 | 0.312 | 3 % |
| gemma-4-26B-A4B AWQ | 38.6 / 107.6 / 159.7 | 82.2 / 241.8 / 317.6 | 3.76 | 0.625 | 2 % |
| gemma-4-26B-A4B FP8 | 40.0 / - / 142.8 | 80.4 / - / 266.2 | 3.82 | - | 23 % |
| gemma-4-31B | 3.7 / 13.9 / 26.9 | 10.2 / 35.0 / 60.9 | 3.36 | 0.375 | 12 % |
| gemma-4-31B FP8 | 6.5 / 26.0 / 46.3 | 16.4 / 52.2 / 80.8 | 3.39 | 0.437 | 9 % |
| gemma-4-31B MXFP4 | 8.9 / 28.8 / 52.3 | 15.6 / 56.5 / 77.2 | 2.75 | 0.125 | 9 % |
| gemma-4-31B QAT W4A16 | 9.9 / 38.2 / 65.9 | 15.9 / 51.9 / 89.7 | 2.31 | 0.125 | 9 % |
| Raon-1-mini | 47.2 / - / 126.2 | 70.0 / - / 159.5 | 2.75 | 0.25 | 26 % |

- **Depth behavior (`recipe_spec.py`):** DFlash 2 holds `2.7–4.4` tok/step across 2k–64k (Qwen3.6 FP8 `66.9 / 74.9 / 74.1`, Inkling 2 Mini `70.0 / 67.9 / 44.5`, gemma-4 DFlash `1.17–1.69×` ahead at 64k). DSpark acceptance drops with depth (MiniCPM-V-4.7 `2.64 -> 1.23`, `54.7 -> 11.7 tok/s`; LFM2.5 FP8 `3.35 -> 1.48`, `80.9 -> 31.0`).
- **`spec_speed.py` (1 / 4 / 8 tok/s):** Qwen4-35B-A3B GPTQ-Int4 (`w4rescore + dense_w8_verify`) `89.4 / 168.9 / 231.2` non-thinking (`90.5` 1-req without `dense_w8_verify`, `89.0 / 167.3 / 226.3` thinking); Qwen4-35B-A3B FP8 `73.3 / 137.6 / 183.3` (`247.0` at `n=16`); Qwen3.8-Flash-Next AWQ `54.3 / 87.8 / 115.0`; Qwen3.6-35B-A3B FP8 (`w4rescore + STRIX_DRAFT_HEAD_W4=128`) `98.4 / 172.3 / 223.9` (`91.2 / 164.2 / 215.6` prior to `STRIX_DRAFT_HEAD_W4=128` + `#72349`); Sage-A1.5 FP8 `92.0 / 156.1 / 208.9`; MiniCPM-V-4.7 FP8 `91.7 / 153.8 / 205.3`; Inkling 2 Mini `72.3 / 137.9 / 178.8`; Raon-1-mini `69.6 / 121.7 / 165.6`; LFM2.5-24B-A2B FP8 `88.2 / 150.4 / 231.2`; Flint FP8 `85.7 / 137.6 / 190.7`; gemma-4-26B-A4B AWQ (`moe_w4a16_decode`) `86.1 / 186.6` (`n=1,4`); Qwen3.8-27B AWQ INT4 `41.1 / 115.2 / 136.8`, AWQ MXFP4 (`BN=64` tiles) `38.4 / 78.8 / 110.7`, INT8 `30.1 / 80.5 / 117.5`, FP8 `29.6 / 80.7 / 115.2`.

### Draft selection

- **Qwen4-35B-A3B:** Native `MTP=2` beats `MTP=3` and DFlash 2 across all variants (`bf16 49.6/92.8` vs `45.1/82.7`; `W8A8` `68.0/163.1` vs DFlash `67.8/150.6`; `GPTQ-Int4` `89.4/231.2` vs DFlash-3 `86.8/208.8`; `FP8` `69.9/163.9` vs DFlash-3 `67.7/144.4`), adding `+2.3–5.2 %` prefill overhead.
- **DFlash 2 & draft-token defaults:** Beats MTP on Qwen3.6-35B-A3B FP8 (`85.1/188.5` vs `62.7/188.1`) and Qwen3.8-27B FP8 (`29.6/132.9` vs `18.5/98.4`). Ships the fastest 1/8-req token count: Flint `3`, Flash-Next `4`, gemma-4-31B `3`, Raon-1-mini `3` (`int4` head `67.3/152.7` vs `int8` `64.8/152.0` vs `4` tok `66.6/141.1`). FP8 drafts gain at 1 request everywhere except Flint.
- **gemma-4 assistant vs DFlash:** All three `gemma-4-26B-A4B` recipes use Google's 4-token assistant + `STRIX_DRAFT_HEAD_W4=128` (`52.3/160.3` bf16, `82.2/317.6` AWQ, `80.4/266.2` FP8 vs DFlash `38.5/122.2`, `62.2/223.7`, `65.4/213.0`), using `2–3 %` KV on bf16/AWQ; `gemma-4-31B FP8` keeps z-lab DFlash (`22.5/102.2`).
- **Safety checks:** GSM8K with/without draft unchanged (McNemar `p > 0.5` everywhere); `kv_pressure.py` passed under preemption on Qwen3.6, Qwen4 (`bf16`/`W8A8`/`FP8` and `GPTQ-Int4`), Flash-Next, LFM2.5, Flint, and Raon-1-mini.

## Against stock vLLM

Upstream vLLM `899a1689e2`, int8 KV, 1 request (batched: 16 sequences after 8k, total tok/s); stock → strix:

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

- At 256k Qwen3.6-35B-A3B prefills in `241 s` vs `7,568 s` stock (`31×`). Stock fails to load per-channel FP8 or Inkling 2 Mini.
- **Raon-1-mini** (`strix-vllm` image, `STRIX_DISABLE=all` baseline, bf16 KV): prefill `3.66–3.77×` (`1,138–1,140 -> 4,163–4,291` at 2k/8k, `898 -> 3,305` at 32k), decode `2.52–2.68×` (`19.0 -> 47.9` at 2k, `16.7 -> 44.9` at 32k), batched after 2k / 8k: 4 seqs `56 -> 133` / `49 -> 105`, 8 seqs `91 -> 203` / `84 -> 195`, 16 seqs `131 -> 262` / `103 -> 210`, 32 seqs `194 -> 339` / `161 -> 309 tok/s`.

## NPU prefill

Served TTFT (`bench/container/ttft.py`, `GPU_UTIL=0.80`, kernel 7.4.0-rc2; [docker.md#npu-prefill](docker.md#npu-prefill), [kernels.md#npu-prefill](kernels.md#npu-prefill)):

| model | prompt | NPU off | NPU on |
| --- | ---: | ---: | ---: |
| Qwen3.8-27B | 8,842 / 17,628 / 35,314 | 12.33 / 25.05 / 53.95 s (717 / 704 / 655) | 11.54 / 23.49 / 50.15 s (766 / 751 / 704, **-6.2–7.0 %**) |
| Qwen3.8-27B FP8 (`STRIX_ENABLE=npu`) | 8,881 / 17,668 | 12.94 / 26.42 s (687 / 669) | 12.41 / 25.65 s (716 / 689, **-2.9–4.1 %**) |
| Qwen3.8-27B INT8 (`STRIX_ENABLE=npu`) | 8,881 / 17,668 | 13.25 / 27.22 s (670 / 649) | 12.18 / 25.14 s (729 / 703, **-7.6–8.1 %**) |
| Qwen3.8-27B AWQ INT4 (`STRIX_ENABLE=npu`) | 8,881 / 17,668 | 13.51 / 27.81 s (658 / 635) | 12.47 / 25.69 s (712 / 688, **-7.6–7.7 %**) |
| Qwen3.6-35B-A3B FP8 (`STRIX_ENABLE=npu`) | 8,881 / 17,668 | 2.19 / 4.77 s (4,054 / 3,705) | 2.05 / 4.42 s (4,322 / 3,995, **-6.4–7.3 %**) |
| Sage-A1.5 FP8 (`STRIX_ENABLE=npu`) | 8,881 / 17,668 | 2.04 / 4.43 s (4,349 / 3,989) | 1.97 / 4.28 s (4,498 / 4,132, **-3.4 %**) |
| Qwen3.8-Flash-Next AWQ | 8,842 / 17,628 / 32,237 / 61,475 | 4.93 / 10.15 / 19.08 / 36.88 s (1,793–1,667) | 4.66 / 9.38 / 17.57 / 33.98 s (1,898–1,809, **-5.5–7.9 %**) |
| Raon-1-mini (`STRIX_ENABLE=npu`, bf16 KV) | 8,911 / 17,690 / 35,379 | 2.34 / 5.08 / 11.85 s (3,802 / 3,484 / 2,985) | 2.19 / 4.83 / 11.25 s (4,073 / 3,666 / 3,146, **-4.9–6.4 %**) |

Qwen4-35B-A3B served TTFT (`banks3` NPU on, `MTP=0`, `fp8` KV; `GPTQ-Int4` also `4,554 tok/s` offline at 8,192 tokens):

| model (`GPU_UTIL`) | 2,231 tokens | 8,124 tokens | 8,892 tokens | 15,876 tokens |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B (`0.78`) | 0.69 s (3,214) | 2.01 s (4,051) | 2.19 s (4,062) | 3.87 s (4,100) |
| Qwen4-35B-A3B W8A8 (`0.75`) | 0.61 s (3,668) | 1.86 s (4,358) | 2.03 s (4,384) | 3.73 s (4,256) |
| Qwen4-35B-A3B GPTQ-Int4 (`0.75`) | 0.58 s (3,859) | 1.84 s (4,423) | 2.01 s (4,425) | 3.71 s (4,284) |
| Qwen4-35B-A3B FP8 (`0.75`) | 0.62 s (3,620) | 1.93 s (4,219) | 2.08 s (4,276) | 3.84 s (4,131) |

- **Behavior & quality:** NPU overlaps behind GPU bank/layer work (`-3–8 %` TTFT; `15.43 ms / 45.7 TOPS` standalone GDN GEMM), leaves decode untouched, keeps depth-8192 NPU vs GPU KLD at `0.00187` (27B bf16), `0.00609` (27B FP8), `0.00612` (27B INT8), `0.00505` (27B AWQ INT4), `0.00409` (Qwen3.6 FP8), `0.00404` (Sage-A1.5 FP8), `0.011–0.014` (Flash-Next), and passes GSM8K (`245` off vs `246` on, `p=1.0`). MiniCPM-V-4.7 FP8 (`CompilationMode.VLLM_COMPILE: 3`) keeps GPU prefill (`2.02 / 4.31 s` vs `2.10 / 4.46 s` on NPU).
- **Scope:** Automatic at `GPU_UTIL <= 0.82` (or `STRIX_ENABLE=npu`) on Qwen4-35B-A3B (`banks3`, `2.24 GiB` pinned), Qwen3.8-Flash-Next, Qwen3.8-27B (`bf16`, `FP8`, `INT8`, `AWQ-INT4`; `4.87 GiB` pinned), and Qwen3.6-35B-A3B / Sage-A1.5 (`K=2048`, `1.27 GiB` pinned); opt-in on Raon-1-mini (`STRIX_ENABLE=npu`, `1.33 GiB` pinned).

## Accuracy

`kld_check.py` (512-token wikitext tail vs stock unless noted) and paired greedy `gsm8k.py` (`n = 250` unless noted; McNemar `p > 0.05` everywhere):

| model | KLD mean (2k / 32k, or 8k) | top-1 | GSM8K (stock → strix) |
| --- | --- | ---: | --- |
| Qwen3.6-35B-A3B | 0.0049 / 0.0038 (128k: 0.0027) | 97.0–97.9% | 1254 → 1249 (`n=1319`), +MTP 237 → 238 |
| Qwen3.6-35B-A3B FP8 | 0.0080 / 0.0060 (int8 KV: 0.0081 / 0.0059) | 96.4–97.0% | 240 |
| Sage-A1.5 FP8 | 0.0049 / 0.0038 | 96.9–97.3% | 236 |
| MiniCPM-V-4.7 FP8 | 0.0052 / 0.0025 | 97.6–97.8% | 242 |
| Qwen3.8-27B | 0.0008 / 0.0036 | 99.0–99.3% | 237 → 235 |
| Qwen3.8-27B INT8 | 0.0022 / 0.0018 (128k: 0.0022) | 97.6–98.5% | - |
| Qwen3.8-27B AWQ INT4 | 0.0065 / 0.0015 | 98.2–98.3% | 241 → 238 |
| Qwen3.8-27B FP8 | 0.0032 (int8 KV: 0.0033) | 97.4–97.7% | 238 |
| Qwen3.8-Flash-Next AWQ | 0.019 / 0.0091 (128k: 0.0078) | 96.8–98.1% | 242 / 244 (bf16 / int8 KV) |
| Qwen4-35B-A3B (`0.78`, NPU) | 8k: 0.01654 (2k/32k: 0.0205 / 0.0130) | 94.4–95.1% | 245 → 243 |
| Qwen4-35B-A3B W8A8 (`0.75`, NPU) | 8k: 0.02267 (vs bf16: 0.0266 / 0.0205) | 92.8–94.6% | 244 → 241 |
| Qwen4-35B-A3B GPTQ-Int4 (`0.75`, NPU) | 8k: 0.01758 | 94.93% | 245 → 245 (`p=1.0`) |
| Qwen4-35B-A3B FP8 (`0.75`, NPU) | 8k: 0.01943 (vs bf16: 0.0240 / 0.0173) | 93.2–95.1% | 244 → 241 |
| LFM2.5-24B-A2B | 0.034 / 0.023 | 94.2–95.5% | 196 → 197 |
| LFM2.5-24B-A2B FP8 | 0.077 / 0.080 (int8 KV: 0.074 / 0.089) | 88.4–91.8% | 202 |
| Muse-Glimmer-30B FP8 | 0.0030 / 0.0023 (int8 KV: 0.0030 / 0.0024) | 98.2–98.3% | 224 |
| Flint FP8 | int8 KV: 0.057 / 0.057 | 91.9–93.8% | 224 |
| Inkling 2 Mini | 8k: 0.00248 (int8 KV: 0.0027 / 0.0027) | 97.3–99.1% | 215 → 213 |
| gemma-4-26B-A4B | 0.28 / 0.22 (128k: 0.20) | 85.5–88.5% | 247 → 247 |
| gemma-4-26B-A4B AWQ | 0.34 / 0.23 (128k: 0.26) | 82.4–88.3% | - |
| gemma-4-26B-A4B FP8 | 0.0000 / 0.17 | 90.6–100% | 242 |
| gemma-4-31B MXFP4 | 1.54 / 1.58 | 53.1–59.7% | - |
| gemma-4-31B QAT W4A16 | 0.028 / 0.0062 | 92.0–95.9% | - |
| Raon-1-mini | 0.0090 / 0.10 (int8 KV 8k: 0.01649) | 90.4–96.8% | 239 → 236 (`n=1319`: 1230 → 1228/1229) |

- **Noise floors & FP8 arithmetic:** Qwen3.6 (`0.004–0.009` vs bf16 stock), Qwen3.8-27B (`0.0006` floor, `0.004–0.005` FP8 vs bf16), Qwen4 (`0.0174 / 0.0119` run-to-run stock floor), and QAT (`0.014` split-K floor) sit at their baselines; keeping bf16 activations (`W8A16`) puts Strix FP8 closer to bf16 than stock on Qwen3.6, Qwen4 (`0.0240` vs `0.0290`), and LFM2.5 (`0.078` vs `0.092`).
- **Expected deltas:** gemma-4 (`2–4` ulp attention differences; GSM8K `247/247`), MXFP4 (`fp4 x bf16` vs `fp4 x fp4`), and Raon-1-mini (`int8_per_token_head` MLA KV `0.00525 / 0.0931`, GSM8K `235` vs `236`) stay within expected bounds.

## Checkpoint notes

- **Disk-offloaded n-gram tables:** `Qwen3.8-Flash-Next AWQ` (102 GB table, `~17 GB` page-cached, `~0.3 s` cold miss latency) and `Qwen4-35B-A3B` bf16 (`2,513–2,626 tok/s` GPU 2k, `10.178–11.015 s` at 32k) vary with page cache residency.
- **`dense_w8` / `dense_w8_verify`:** Default on for Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.6-35B-A3B / Sage-A1.5 (`Qwen3_5Moe`), MiniCPM-V-4.7 (`dense_w8` + `dense_w8_verify` across both; `LFM2.5` + `Flint` also enable both), Inkling 2 Mini, and Raon-1-mini; opt-in on gemma-4 (`STRIX_ENABLE=dense_w8` lifts AWQ `82.0/196.0/293.0 -> 93.8/203.2/305.6`, FP8 `78.4/173.5/255.2 -> 89.1/180.8/259.0`, 31B `12.8/39.7 -> 15.5/40.0` at GSM8K `248/248`). Also `STRIX_LM_HEAD_W8=w4rescore` + `STRIX_DRAFT_HEAD_W4=128` ship across non-Qwen4 DFlash/DSpark/assistant recipes (`qwen3.8-27b-awq-int4` `spec_equiv` `47.7 / 166.5`, `8/8` identical).
- **Qwen4-35B-A3B:** Plain decode diverges slightly from prefill (`3.5–4.875` nats regret), so speculation is scored against prefill regret; `moe_decode` / `qsa_decode` stay invariant across batch sizes.
- **High-memory speculative recipes:** Qwen3.8-27B INT8, gemma-4-26B-A4B, and gemma-4-31B QAT W4A16 served at `GPU_UTIL=0.84` during `spec_equiv` to stay inside the memory guard.
- **Stock reference adjustments:** `Flash-Next` stock keeps `gdn_conv`; `Inkling 2 Mini` reference keeps `inkling2_moe_hip,inkling2_loop_hip`; per-channel FP8 / Inkling 2 Mini cannot run on upstream stock.
