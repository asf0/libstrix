# Performance

libstrix on one gfx1151 APU (Strix Halo, 128 GB unified memory); every recipe
lives in [docker.md](docker.md). Ratios are the durable reference across ROCm
and vLLM versions.

- [Setup and method](#setup-and-method)
- [Summary (with speculative decoding)](#summary-with-speculative-decoding)
- [Speed by depth (no draft)](#speed-by-depth-no-draft)
- [Speculative decoding](#speculative-decoding)
- [Against stock vLLM](#against-stock-vllm)
- [NPU prefill](#npu-prefill)
- [Accuracy](#accuracy)
- [Checkpoint notes](#checkpoint-notes)

## Setup and method

- **Base image:** vLLM 0.35 (`strix-vllm` fork `d8f4f920b9` on upstream main `2414464a76`; prior roster sweeps on `3ffc4c0b67`),
  torch 2.14.0+rocm10.1.0, HIP 7.16.
- **Depth (`bench/model/profile_model.py`):** 1 request per depth in a fresh
  engine (random tokens, 128 decode steps, `--max-num-seqs 1`, prefix caching
  off, 8,192-tok chunks or 16,384 on Qwen4/Flash-Next; 2k/32k take faster of 2).
  Batched decode (`b=16 @ 8k`) runs 16 concurrent 8,192-tok prompts with 128
  decode steps (no draft).
- **Served (`bench/container/spec_equiv.py`):** shipped recipes (`GPU_UTIL=0.80`),
  8 coding prompts x 256 tokens greedy (1, 4, 8 concurrent requests);
  `spec_speed.py` runs 16 prompts (plus `--thinking` at 512 tokens); `ttft.py`
  measures served prefill TTFT (`max_tokens=1`).
- **Quality (`bench/model/kld_check.py`, `bench/container/gsm8k.py`):** 512-tok
  wikitext tail mean KLD over top-20 logprobs and paired greedy GSM8K (`n = 250`
  or `1,319`, McNemar test).
- **Stock:** `STRIX_DISABLE=all` (or upstream `899a1689e2` where noted).

## Summary (with speculative decoding)

Shipped defaults (`GPU_UTIL=0.80`, XDNA2 NPU prefill auto-enabled on all 20
NPU-capable recipes: Qwen4-35B-A3B, NemoChonk-Nano-95B, Muse-Glimmer-1.5-30B,
Qwen3.6, Qwen3.8-Flash-Next AWQ, Qwen3.8-27B, and Raon-1-mini), tok/s. Served
decode uses `spec_equiv.py` (with drafter on); prefill is from
`profile_model.py`:

| model | served decode w/ draft (1 / 4 / 8) | draft gain (1 / 8) | prefill 2k / 32k / 64k |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | **53.7 / 91.3 / 110.6** | 1.46× / 1.29× | 3,084 / 4,219 / 3,825 |
| Qwen4-35B-A3B FP8 | **80.4 / 152.5 / 184.7** | 1.51× / 1.33× | 3,651 / 4,280 / 3,870 |
| Qwen4-35B-A3B Strix-W8 | **78.2 / 143.1 / 176.3** | 1.52× / 1.27× | 3,380 / 4,054 / 3,710 |
| Qwen4-35B-A3B Strix-W4-G16 | **85.4 / 157.8 / 199.1** | 1.56× / 1.22× | 3,525 / 4,154 / 3,768 |
| Qwen4-35B-A3B Strix-Mixed16 | **82.5 / 157.3 / 194.1** | 1.55× / 1.28× | 3,501 / 4,141 / 3,759 |
| NemoChonk-Nano-95B | **47.8 / 106.9 / 134.7** | 1.37× / 1.07× | 2,612 / 3,034 / 2,929 |
| NemoChonk-Nano-95B Strix-W8 | **47.5 / 106.0 / 126.3** | 1.37× / 1.05× | 2,560 / 3,015 / 2,918 |
| NemoChonk-Nano-95B Strix-W4 | **56.7 / 122.0 / 139.6** | 1.20× / 1.08× | 2,632 / 3,060 / 2,959 |
| NemoChonk-Nano-95B GSQ-W5 | **52.2 / 105.0 / 134.2** | 1.26× / 1.00× | 2,501 / 2,989 / 2,813 |
| Muse-Glimmer-1.5-30B | **25.7 / 88.1 / 113.7** | 3.02× / 1.80× | 930 / 854 / 785 |
| Muse-Glimmer-1.5-30B INT4 | **44.6 / 139.6 / 155.4** | 2.90× / 1.39× | 912 / 882 / 810 |
| Muse-Glimmer-1.5-30B GSQ-W5 | **29.5 / 92.9 / 109.3** | 3.14× / 1.50× | 869 / 869 / 798 |
| gemma-4-26B-A4B | **62.6 / 132.7 / 166.3** | 1.68× / 1.83× | 4,055 / 3,282 / 2,459 |
| gemma-4-26B-A4B AWQ | **107.6 / 269.6 / 343.8** | 1.75× / 1.73× | 4,032 / 3,117 / 2,376 |
| gemma-4-26B-A4B FP8 | **92.5 / 222.3 / 266.6** | 1.93× / 1.72× | 3,992 / 3,107 / 2,384 |
| gemma-4-31B | **16.0 / 56.5 / 73.8** | 3.27× / 2.22× | 643 / 512 / 424 |
| gemma-4-31B FP8 | **22.9 / 70.2 / 95.4** | 3.09× / 2.00× | 554 / 488 / 408 |
| gemma-4-31B QAT W4A16 | **26.6 / 86.3 / 127.7** | 2.16× / 1.72× | 561 / 462 / 390 |
| Qwen3.6-35B-A3B | **70.0 / 140.6 / 146.5** | 1.47× / 1.45× | 3,992 / 3,709 / 2,799 |
| Qwen3.6-35B-A3B FP8 | **103.0 / 228.7 / 222.9** | 1.66× / 1.40× | 4,080 / 3,539 / 2,690 |
| MiniCPM-V-4.7 FP8 | **107.0 / 227.8 / 230.3** | 1.70× / 1.37× | 4,339 / 3,652 / 2,782 |
| Qwen3.8-Flash-Next AWQ | **51.1 / 101.9 / 107.2** | 1.69× / 1.54× | 1,519 / 1,652 / 1,587 |
| Qwen3.8-27B | **18.4 / 68.2 / 93.2** | 4.00× / 2.80× | 798 / 685 / 601 |
| Qwen3.8-27B INT8 | **30.8 / 112.2 / 142.8** | 3.54× / 2.46× | 720 / 627 / 555 |
| Qwen3.8-27B AWQ INT4 | **51.0 / 177.0 / 180.8** | 3.13× / 1.83× | 698 / 614 / 545 |
| Qwen3.8-27B FP8 | **28.6 / 106.7 / 142.1** | 3.21× / 2.81× | 683 / 652 / 575 |
| Raon-1-mini | **68.3 / 142.5 / 158.8** | 1.44× / 1.26× | 4,339 / 3,368 / 2,542 |
| Inkling 2 Mini | **72.1 / 172.5 / 187.8** | 1.49× / 1.46× | 2,702 / 2,475 / 2,200 |
| LFM2.5-24B-A2B FP8 | **90.6 / 187.9 / 226.0** | 1.35× / 1.40× | 5,802 / 5,029 / 3,989 |
| Flint FP8 | **83.5 / 156.9 / 195.0** | 1.25× / 1.10× | 4,741 / 3,610 / 2,570 |
| Muse-Glimmer-30B FP8 | **26.5 / 81.3 / 89.6** | 2.98× / 1.64× | 708 / 704 / 654 |

*No-draft-only recipes (`Nemotron-3.5-Bolt-E4B` and `LFM2.5-24B-A2B`) are listed in [Speed by depth (no draft)](#speed-by-depth-no-draft).*

- **Speculation:** Speeds every recipe (`1.20–4.00×` at 1 request, `1.05–2.81×` at 8), led by `gemma-4-26B-A4B AWQ` `107.6 / 343.8`, `MiniCPM-V-4.7 FP8` `107.0 / 230.3`, `Qwen3.6-35B-A3B FP8` `103.0 / 222.9`, `gemma-4-26B-A4B FP8` `92.5 / 266.6`, `LFM2.5-24B-A2B FP8` `90.6 / 226.0`, and `Qwen4 Strix-W4-G16` `85.4 / 199.1 tok/s`.
- **Prefill:** 3.99–5.80k tok/s at 2k on MoE models (`2.38–4.25k` at 64k), `4,054–4,280 tok/s` across all five Qwen4 variants (`bf16` / `FP8` / `Strix-*`) at 32k depth with `banks3` NPU prefill (`3,710–3,870` at 64k), `3,015–3,060 tok/s` at 32k NPU on NemoChonk-Nano-95B (`2,918–2,959` at 64k), `2,702` on Inkling 2 Mini, `1,519–1,652` on Flash-Next, `854–930 tok/s` at 2k/32k NPU on Muse-Glimmer-1.5-30B (`785–810` at 64k), and `554–798` on dense 27B/31B.
- **Flagship 131k depth (no draft, NPU on where supported):** `Qwen4-35B-A3B Strix-W4-G16` `3,397` prefill / `54.3` decode, `Qwen3.6-35B-A3B FP8` `1,855 / 46.1`, `Raon-1-mini` `1,713 / 39.6`, `gemma-4-26B-A4B AWQ` `1,611 / 45.4`, and `NemoChonk-Nano-95B Strix-W4` `2,783 / 49.2`.

## Speed by depth (no draft)

Default KV (`int8_per_token_head`; Qwen3.8-Flash-Next and Qwen4-35B-A3B `fp8` KV;
NemoChonk-Nano-95B `auto` `fp8_ds_mla` KV), tok/s, all 33 generation recipes at
`GPU_UTIL=0.80` (`profile_model.py`, drafter off, auto-NPU on across all 20
NPU-capable recipes):

| model | prefill 2k / 32k / 64k | decode 2k / 32k / 64k | b=16 @ 8k |
| --- | --- | --- | ---: |
| Qwen4-35B-A3B | 3,084 / 4,219 / 3,825 | 40.1 / 39.2 / 38.4 | 184 |
| Qwen4-35B-A3B FP8 | 3,651 / 4,280 / 3,870 | 54.6 / 53.9 / 53.4 | 317 |
| Qwen4-35B-A3B Strix-W8 | 3,380 / 4,054 / 3,710 | 52.7 / 52.1 / 51.6 | 280 |
| Qwen4-35B-A3B Strix-W4-G16 | 3,525 / 4,154 / 3,768 | 56.1 / 55.5 / 55.0 | 306 |
| Qwen4-35B-A3B Strix-Mixed16 | 3,501 / 4,141 / 3,759 | 54.5 / 53.9 / 53.4 | 286 |
| NemoChonk-Nano-95B | 2,612 / 3,034 / 2,929 | 37.3 / 37.0 / 36.7 | 269 |
| NemoChonk-Nano-95B Strix-W8 | 2,560 / 3,015 / 2,918 | 36.9 / 36.6 / 36.3 | 270 |
| NemoChonk-Nano-95B Strix-W4 | 2,632 / 3,060 / 2,959 | 51.6 / 50.9 / 50.4 | 285 |
| NemoChonk-Nano-95B GSQ-W5 | 2,501 / 2,989 / 2,813 | 44.7 / 44.2 / 43.7 | 284 |
| Muse-Glimmer-1.5-30B | 930 / 854 / 785 | 8.5 / 8.5 / 8.4 | 112 |
| Muse-Glimmer-1.5-30B INT4 | 912 / 882 / 810 | 15.5 / 15.2 / 15.0 | 206 |
| Muse-Glimmer-1.5-30B GSQ-W5 | 869 / 869 / 798 | 9.5 / 9.4 / 9.3 | 133 |
| gemma-4-26B-A4B | 4,055 / 3,282 / 2,459 | 37.6 / 35.7 / 33.8 | 154 |
| gemma-4-26B-A4B AWQ | 4,032 / 3,117 / 2,376 | 62.2 / 56.6 / 52.2 | 275 |
| gemma-4-26B-A4B FP8 | 3,992 / 3,107 / 2,384 | 48.8 / 45.7 / 42.9 | 259 |
| gemma-4-31B | 643 / 512 / 424 | 4.8 / 4.7 / 4.5 | 54 |
| gemma-4-31B FP8 | 554 / 488 / 408 | 7.3 / 7.0 / 6.7 | 75 |
| gemma-4-31B QAT W4A16 | 561 / 462 / 390 | 12.1 / 11.2 / 10.4 | 99 |
| Nemotron-3.5-Bolt-E4B (64k) | 4,284 / 3,386 / 2,760 | 45.9 / 41.7 / 38.1 | 421 |
| Qwen3.6-35B-A3B | 3,992 / 3,709 / 2,799 | 48.9 / 45.6 / 42.7 | 147 |
| Qwen3.6-35B-A3B FP8 | 4,080 / 3,539 / 2,690 | 63.9 / 57.9 / 53.4 | 218 |
| MiniCPM-V-4.7 FP8 | 4,339 / 3,652 / 2,782 | 66.4 / 60.4 / 55.3 | 272 |
| Qwen3.8-Flash-Next AWQ | 1,519 / 1,652 / 1,587 | 31.3 / 31.7 / 31.5 | 120 |
| Qwen3.8-27B | 798 / 685 / 601 | 4.6 / 4.5 / 4.4 | 59 |
| Qwen3.8-27B INT8 | 720 / 627 / 555 | 8.7 / 8.4 / 8.1 | 94 |
| Qwen3.8-27B AWQ INT4 | 698 / 614 / 545 | 16.4 / 15.4 / 14.3 | 139 |
| Qwen3.8-27B FP8 | 683 / 652 / 575 | 8.9 / 8.5 / 8.2 | 94 |
| Raon-1-mini | 4,339 / 3,368 / 2,542 | 48.7 / 45.9 / 43.6 | 298 |
| Inkling 2 Mini | 2,702 / 2,475 / 2,200 | 48.4 / 43.3 / 38.9 | 200 |
| LFM2.5-24B-A2B | 5,418 / 5,400 / 4,246 | 47.6 / 44.2 / 41.2 | 139 |
| LFM2.5-24B-A2B FP8 | 5,802 / 5,029 / 3,989 | 70.0 / 63.0 / 57.1 | 267 |
| Flint FP8 | 4,741 / 3,610 / 2,570 | 67.7 / 59.0 / 52.5 | 272 |
| Muse-Glimmer-30B FP8 | 708 / 704 / 654 | 8.9 / 8.8 / 8.7 | 117 |

- **Decode & KV dtype:** Quantized MoEs reach up to `70.0 tok/s` at 2k (`LFM2.5-24B-A2B FP8`), `67.7` (`Flint FP8`), `66.4` (`MiniCPM-V-4.7 FP8`), `63.9` (`Qwen3.6-35B-A3B FP8`), `62.2` (`gemma-4-26B-A4B AWQ`), `56.1` (`Qwen4 Strix-W4-G16`), and `51.6` (`NemoChonk-Nano-95B Strix-W4`); dense quantized models gain 1.8–3.6× over bf16 (Qwen3.8-27B `4.6 -> 16.4`, gemma-4-31B `4.8 -> 12.1`). Default `int8_per_token_head` KV doubles capacity and lifts 64k decode over bf16 KV (Qwen3.6 FP8 `53.4` vs `40.9`, Inkling 2 Mini `38.9` vs `31.2`, Flint `52.5` vs `43.3`).
- **Batched `b=16 @ 8k` (no draft):** Total throughput peaks at `421 tok/s` (`Nemotron-3.5-Bolt-E4B`), `317` (`Qwen4-35B-A3B FP8`), `306` (`Qwen4 Strix-W4-G16`), `298` (`Raon-1-mini`), `285` (`NemoChonk-Nano-95B Strix-W4`), `275` (`gemma-4-26B-A4B AWQ`), and `272` (`MiniCPM-V-4.7 FP8` and `Flint FP8`).

## Speculative decoding

Served `spec_equiv.py` at `GPU_UTIL=0.80` (1 / 4 / 8 concurrent requests;
29/31 pass directly with `max gap <= 0.75`, `Qwen4-35B-A3B Strix-W4-G16` has
`2.25` within its `3.5–4.875` plain-decode prefill regret, and
`LFM2.5-24B-A2B FP8` shows one `2.875` FP8 jitter token):

| model | without draft (1 / 4 / 8) | with draft (1 / 4 / 8) | tok/step | max gap | draft KV |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | 36.9 / 64.6 / 85.5 | 53.7 / 91.3 / 110.6 | 2.55 | 0.625 | 32 % |
| Qwen4-35B-A3B FP8 | 53.1 / 105.7 / 138.5 | 80.4 / 152.5 / 184.7 | 2.52 | 0.75 | 23 % |
| Qwen4-35B-A3B Strix-W8 | 51.4 / 103.1 / 139.0 | 78.2 / 143.1 / 176.3 | 2.52 | 0.375 | 26 % |
| Qwen4-35B-A3B Strix-W4-G16 | 54.6 / 114.4 / 163.4 | 85.4 / 157.8 / 199.1 | 2.52 | 2.25 | 23 % |
| Qwen4-35B-A3B Strix-Mixed16 | 53.1 / 106.4 / 151.6 | 82.5 / 157.3 / 194.1 | 2.52 | 0.625 | 24 % |
| NemoChonk-Nano-95B | 34.8 / 82.3 / 126.4 | 47.8 / 106.9 / 134.7 | 2.09 | 0.467 | 22 % |
| NemoChonk-Nano-95B Strix-W8 | 34.6 / 81.8 / 120.1 | 47.5 / 106.0 / 126.3 | 2.11 | 0.365 | 21 % |
| NemoChonk-Nano-95B Strix-W4 | 47.1 / 102.1 / 129.1 | 56.7 / 122.0 / 139.6 | 2.12 | 0.668 | 21 % |
| NemoChonk-Nano-95B GSQ-W5 | 41.3 / 92.9 / 133.7 | 52.2 / 105.0 / 134.2 | 2.08 | 0.141 | 21 % |
| Muse-Glimmer-1.5-30B | 8.5 / 33.1 / 63.0 | 25.7 / 88.1 / 113.7 | 3.86 | 0.188 | 58 % |
| Muse-Glimmer-1.5-30B INT4 | 15.4 / 61.4 / 111.9 | 44.6 / 139.6 / 155.4 | 3.89 | 0.125 | 15 % |
| Muse-Glimmer-1.5-30B GSQ-W5 | 9.4 / 34.7 / 73.1 | 29.5 / 92.9 / 109.3 | 3.97 | 0.125 | 18 % |
| gemma-4-26B-A4B | 37.2 / 73.2 / 91.1 | 62.6 / 132.7 / 166.3 | 3.71 | 0.25 | 4 % |
| gemma-4-26B-A4B AWQ | 61.4 / 144.3 / 198.6 | 107.6 / 269.6 / 343.8 | 3.76 | 0.125 | 2 % |
| gemma-4-26B-A4B FP8 | 47.9 / 114.9 / 154.7 | 92.5 / 222.3 / 266.6 | 3.78 | 0.312 | 2 % |
| gemma-4-31B | 4.9 / 16.5 / 33.3 | 16.0 / 56.5 / 73.8 | 3.81 | 0.375 | 18 % |
| gemma-4-31B FP8 | 7.4 / 25.1 / 47.7 | 22.9 / 70.2 / 95.4 | 3.81 | 0.125 | 9 % |
| gemma-4-31B QAT W4A16 | 12.3 / 40.9 / 74.3 | 26.6 / 86.3 / 127.7 | 2.61 | 0.125 | 11 % |
| Qwen3.6-35B-A3B | 47.5 / 83.3 / 100.9 | 70.0 / 140.6 / 146.5 | 4.20 | 0.25 | 22 % |
| Qwen3.6-35B-A3B FP8 | 61.9 / 125.8 / 158.7 | 103.0 / 228.7 / 222.9 | 4.30 | 0.375 | 13 % |
| MiniCPM-V-4.7 FP8 | 62.9 / 131.6 / 167.5 | 107.0 / 227.8 / 230.3 | 3.57 | 0.25 | 38 % |
| Qwen3.8-Flash-Next AWQ | 30.2 / 66.4 / 69.7 | 51.1 / 101.9 / 107.2 | 3.57 | 0.125 | 14 % |
| Qwen3.8-27B | 4.6 / 17.1 / 33.3 | 18.4 / 68.2 / 93.2 | 4.72 | 0.125 | 19 % |
| Qwen3.8-27B INT8 | 8.7 / 31.7 / 58.0 | 30.8 / 112.2 / 142.8 | 4.65 | 0.125 | 15 % |
| Qwen3.8-27B AWQ INT4 | 16.3 / 56.7 / 98.6 | 51.0 / 177.0 / 180.8 | 4.83 | 0.125 | 13 % |
| Qwen3.8-27B FP8 | 8.9 / 33.0 / 50.6 | 28.6 / 106.7 / 142.1 | 4.68 | 0.125 | 12 % |
| Raon-1-mini | 47.4 / 88.6 / 126.4 | 68.3 / 142.5 / 158.8 | 2.67 | 0.25 | 26 % |
| Inkling 2 Mini | 48.3 / 98.5 / 128.3 | 72.1 / 172.5 / 187.8 | 3.99 | 0.166 | 7 % |
| LFM2.5-24B-A2B FP8 | 66.9 / 128.4 / 161.8 | 90.6 / 187.9 / 226.0 | 3.22 | 2.875 | 35 % |
| Flint FP8 | 66.6 / 136.5 / 176.7 | 83.5 / 156.9 / 195.0 | 2.66 | 0.281 | 7 % |
| Muse-Glimmer-30B FP8 | 8.9 / 35.0 / 54.6 | 26.5 / 81.3 / 89.6 | 4.21 | 0.188 | 18 % |

- **Depth behavior (`recipe_spec.py`):** DFlash 2 holds `2.7–4.4` tok/step across 2k–64k (Qwen3.6 FP8 `66.9 / 74.9 / 74.1`, Inkling 2 Mini `70.0 / 67.9 / 44.5`, gemma-4 DFlash `1.17–1.69×` ahead at 64k). DSpark acceptance drops with depth (MiniCPM-V-4.7 `2.64 -> 1.23`, `54.7 -> 11.7 tok/s`; LFM2.5 FP8 `3.35 -> 1.48`, `80.9 -> 31.0`).
- **`spec_speed.py` (1 / 4 / 8 tok/s):** Qwen4-35B-A3B Strix-W4-G16 `80.5 / 149.1 / 200.2` (`2.47–2.52` tok/step; with `STRIX_QWEN4_MTP_OVERLAY` `83.3 / 164.1 / 201.2` at `MTP=2`, `84.0 / 161.2 / 190.4` / `2.91–2.97` tok/step at `MTP=3`), Strix-Mixed16 `78.2 / 139.9 / 178.0` (`2.46–2.48`), Strix-W8 `71.2 / 124.4 / 176.1` (`2.47–2.48`); NemoChonk-Nano-95B GSQ-W5 `57.0 / 114.7 / 141.6` (optional `LUT16` overlay `59.9 / 115.1 / 139.8`); Qwen4-35B-A3B FP8 `73.3 / 137.6 / 183.3` (`247.0` at `n=16`); Qwen3.8-Flash-Next AWQ `54.3 / 87.8 / 115.0`; Qwen3.6-35B-A3B FP8 (`w4rescore + STRIX_DRAFT_HEAD_W4=128`) `98.4 / 172.3 / 223.9` (`91.2 / 164.2 / 215.6` prior to `STRIX_DRAFT_HEAD_W4=128` + `#72349`); MiniCPM-V-4.7 FP8 `91.7 / 153.8 / 205.3`; Inkling 2 Mini `72.3 / 137.9 / 178.8`; Raon-1-mini `69.6 / 121.7 / 165.6`; LFM2.5-24B-A2B FP8 `88.2 / 150.4 / 231.2`; Flint FP8 `85.7 / 137.6 / 190.7`; gemma-4-26B-A4B AWQ (`moe_w4a16_decode`) `86.1 / 186.6` (`n=1,4`), and with default `dense_w8` `94.6 / 220.9 / 323.6` (`+9.4%` at `n=1`, `+7.8%` at `n=4`); Muse-Glimmer-1.5-30B (`K=7`) `24.5 / 74.3 / 110.2`; Muse-Glimmer-1.5-30B GSQ-W5 (`K=7`) `28.6 / 83.5 / 107.7` (optional `LUT16` overlay `32.3 / 101.1 / 126.2`); Muse-Glimmer-1.5-30B INT4 (`K=7`) `41.3 / 122.8 / 156.7` (`K=15`: `45.5` at `n=1`; `K=3`: `170.6` at `n=8`); Qwen3.8-27B AWQ INT4 `41.1 / 115.2 / 136.8`, INT8 `30.1 / 80.5 / 117.5`, FP8 `29.6 / 80.7 / 115.2`.

### Draft selection

- **Qwen4-35B-A3B:** Native `MTP=2` beats `MTP=3` and DFlash 2 across tested variants (`bf16` `49.6/92.8` vs `45.1/82.7`; `FP8` `69.9/163.9` vs DFlash-3 `67.7/144.4`), adding `+2.3–5.2 %` prefill overhead.
- **DFlash 2 & draft-token defaults:** Beats MTP on Qwen3.6-35B-A3B FP8 (`85.1/188.5` vs `62.7/188.1`) and Qwen3.8-27B FP8 (`29.6/132.9` vs `18.5/98.4`). Ships the fastest 1/8-req token count: Flint `3`, Flash-Next `4`, gemma-4-31B `3`, Raon-1-mini `3` (`int4` head `67.3/152.7` vs `int8` `64.8/152.0` vs `4` tok `66.6/141.1`). FP8 drafts gain at 1 request everywhere except Flint.
- **Muse-Glimmer-1.5:** Default `SPEC_TOKENS=7` beats `K=15` at every concurrency on BF16 (`24.5–25.0 / 74.3–76.0 / 101.8–110.2` vs `24.5 / 67.8 / 76.4`) and balances `n=1/4/8` on INT4 (`41.3 / 122.8 / 156.7`; `K=15` reaches `45.5` at `n=1` and `K=3` reaches `170.6` at `n=8`).
- **NemoChonk-Nano-95B:** Native `MTP=2` beats `MTP=3` at both `n=1` and `n=4` (`W4` `57.2 / 103.8` vs `53.1 / 92.0`); optional `w2rescore` lifts `W4` to `61.4 / 116.7` (`MTP=2`) and `Original` to `49.1 / 107.2`.
- **gemma-4 assistant vs DFlash:** All three `gemma-4-26B-A4B` recipes use Google's 4-token assistant + `STRIX_DRAFT_HEAD_W4=128` (`52.3/160.3` bf16, `82.2/317.6` AWQ, `80.4/266.2` FP8 vs DFlash `38.5/122.2`, `62.2/223.7`, `65.4/213.0`), using `2–3 %` KV on bf16/AWQ; `gemma-4-31B FP8` keeps z-lab DFlash (`22.5/102.2`).
- **Safety checks:** GSM8K with/without draft unchanged (McNemar `p > 0.5` everywhere); `kv_pressure.py` passed under preemption on Qwen3.6, Qwen4 (`bf16` and `FP8`), Flash-Next, LFM2.5, Flint, Raon-1-mini, NemoChonk-Nano-95B (`Strix-W4` and `GSQ-W5`), and Muse-Glimmer-1.5-30B (`BF16`, `INT4`, and `GSQ-W5`).

## Against stock vLLM

Upstream vLLM `899a1689e2`, int8 KV, 1 request (batched: 16 sequences after 8k, total tok/s); stock → strix:

| model | prefill 2k | prefill 64k | decode 2k | decode 64k | batched 16 |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | 1,331 → 3,589 (2.70×) | 132 → 2,558 (19.3×) | 17.6 → 32.8 (1.86×) | 12.5 → 29.3 (2.35×) | 84 → 152 (1.82×) |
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
| gemma-4-31B QAT W4A16 | 179 → 535 (2.99×) | 17.0 → 382 (22.5×) | 8.16 → 10.76 (1.32×) | 3.09 → 9.22 (2.99×) | 17 → 93 (5.45×) |

- At 256k Qwen3.6-35B-A3B prefills in `241 s` vs `7,568 s` stock (`31×`). Stock fails to load per-channel FP8 or Inkling 2 Mini.
- **Raon-1-mini** (`strix-vllm` image, `STRIX_DISABLE=all` baseline, bf16 KV): prefill `3.66–3.77×` (`1,138–1,140 -> 4,163–4,291` at 2k/8k, `898 -> 3,305` at 32k), decode `2.52–2.68×` (`19.0 -> 47.9` at 2k, `16.7 -> 44.9` at 32k), batched after 2k / 8k: 4 seqs `56 -> 133` / `49 -> 105`, 8 seqs `91 -> 203` / `84 -> 195`, 16 seqs `131 -> 262` / `103 -> 210`, 32 seqs `194 -> 339` / `161 -> 309 tok/s`.
- **NemoChonk-Nano-95B Strix-W4** (`strix-vllm` image, pre-plugin `MTP=3` stock baseline `25.5 / 58.7 tok/s` at `n=1/4`): served `MTP=2` `59.1 / 116.4 tok/s` (`2.32× / 1.98×` stock; `w2rescore` `61.4 / 116.7`, `2.41× / 1.99×`); `MTP=0` batched `b=16` `349.5 tok/s` at 8k and `291.1 tok/s` at 32k; 8k prefill `2,037 -> 2,769 tok/s` GPU (`1.36×`) / `3,173 tok/s` NPU (`1.56×`).
- **Muse-Glimmer-1.5-30B** (`strix-vllm` image, `STRIX_DISABLE=all` BF16 baseline): prefill `2k / 8k / 32k` `658 / 525 / 353 → 930 / 929 / 865 tok/s` (`1.41× / 1.77× / 2.45×` with NPU); decode `4.38 → 8.6 tok/s` (`1.96×` nospec `dense_w8`) and `24.5–25.7 tok/s` (`5.9×` with DFlash2 `K=7`).

## NPU prefill

Served TTFT (`bench/container/ttft.py` and `profile_model.py` prefill sweeps for NemoChonk / Muse-Glimmer-1.5, `GPU_UTIL=0.80`, kernel 7.4.0-rc2; [docker.md#npu-prefill](docker.md#npu-prefill), [kernels.md#npu-prefill](kernels.md#npu-prefill)):

Qwen4-35B-A3B served TTFT (`banks3` NPU on, `MTP=0`, `fp8` KV):

| model (`GPU_UTIL`) | 2,231 tokens | 8,124 tokens | 8,892 tokens | 15,876 tokens |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B (`0.78`) | 0.69 s (3,214) | 2.01 s (4,051) | 2.19 s (4,062) | 3.87 s (4,100) |
| Qwen4-35B-A3B FP8 (`0.75`) | 0.62 s (3,620) | 1.93 s (4,219) | 2.08 s (4,276) | 3.84 s (4,131) |

| model | prompt | NPU off | NPU on |
| --- | ---: | ---: | ---: |
| NemoChonk-Nano-95B | 2,048 / 8,192 | 0.83 / 2.97 s (2,473 / 2,755) | 0.76 / 2.62 s (2,709 / 3,121, **-8.7–11.7 %**) |
| NemoChonk-Nano-95B Strix-W8 | 2,048 / 8,192 | 0.86 / 3.00 s (2,393 / 2,729) | 0.79 / 2.64 s (2,596 / 3,100, **-7.8–12.0 %**) |
| NemoChonk-Nano-95B Strix-W4 | 2,048 / 8,192 / 32,768 / 131,072 | 0.83 / 2.96 / 12.26 / 54.67 s (2,473 / 2,769 / 2,674 / 2,398) | 0.75 / 2.58 / 10.64 / 47.09 s (2,716 / 3,173 / 3,081 / 2,783, **-9.0–13.9 %**) |
| Muse-Glimmer-1.5-30B | 2,048 / 8,192 / 32,768 | 2.55 / 10.49 / 45.08 s (804 / 781 / 727) | 2.20 / 8.82 / 37.89 s (930 / 929 / 865, **-13.5–16.0 %**) |
| Muse-Glimmer-1.5-30B INT4 | 2,048 / 8,192 / 32,768 | 2.87 / 10.82 / 46.32 s (714 / 757 / 707) | 2.53 / 8.34 / 36.84 s (810 / 982 / 890, **-11.9–22.9 %**) |
| Qwen3.6-35B-A3B FP8 (`STRIX_ENABLE=npu`) | 8,881 / 17,668 | 2.19 / 4.77 s (4,054 / 3,705) | 2.05 / 4.42 s (4,322 / 3,995, **-6.4–7.3 %**) |
| Qwen3.8-Flash-Next AWQ | 8,842 / 17,628 / 32,237 / 61,475 | 4.93 / 10.15 / 19.08 / 36.88 s (1,793–1,667) | 4.66 / 9.38 / 17.57 / 33.98 s (1,898–1,809, **-5.5–7.9 %**) |
| Qwen3.8-27B | 8,842 / 17,628 / 35,314 | 12.33 / 25.05 / 53.95 s (717 / 704 / 655) | 11.54 / 23.49 / 50.15 s (766 / 751 / 704, **-6.2–7.0 %**) |
| Qwen3.8-27B FP8 (`STRIX_ENABLE=npu`) | 8,881 / 17,668 | 12.94 / 26.42 s (687 / 669) | 12.41 / 25.65 s (716 / 689, **-2.9–4.1 %**) |
| Qwen3.8-27B INT8 (`STRIX_ENABLE=npu`) | 8,881 / 17,668 | 13.25 / 27.22 s (670 / 649) | 12.18 / 25.14 s (729 / 703, **-7.6–8.1 %**) |
| Qwen3.8-27B AWQ INT4 (`STRIX_ENABLE=npu`) | 8,881 / 17,668 | 13.51 / 27.81 s (658 / 635) | 12.47 / 25.69 s (712 / 688, **-7.6–7.7 %**) |
| Raon-1-mini (bf16 KV) | 8,911 / 17,690 / 35,379 | 2.34 / 5.08 / 11.85 s (3,802 / 3,484 / 2,985) | 2.19 / 4.83 / 11.25 s (4,073 / 3,666 / 3,146, **-4.9–6.4 %**) |

- **Behavior & quality:** NPU overlaps behind GPU bank/layer work (`-3–8 %` TTFT on Qwen/Raon, `-8–14 %` on NemoChonk-Nano-95B, `-12–23 %` on Muse-Glimmer-1.5-30B; `15.43 ms / 45.7 TOPS` standalone GDN GEMM), leaves decode untouched, keeps depth-8192 NPU vs GPU KLD at `0.00187` (27B bf16), `0.00609` (27B FP8), `0.00612` (27B INT8), `0.00505` (27B AWQ INT4), `0.00409` (Qwen3.6 FP8), `0.011–0.014` (Flash-Next), depth-32k KLD at `0.00190` / `0.02408` (NemoChonk Original / W4), `0.00205 / 0.00122` (Muse-Glimmer-1.5 BF16 2k/32k), and `0.04712 / 0.03831` (Muse-Glimmer-1.5 INT4 2k/32k), and passes GSM8K (`245` off vs `246` on, `p=1.0`). MiniCPM-V-4.7 FP8 (`CompilationMode.VLLM_COMPILE: 3`) keeps GPU prefill (`2.02 / 4.31 s` vs `2.10 / 4.46 s` on NPU).
- **Scope:** Automatic at `GPU_UTIL <= 0.82` across all five NPU families (20 recipes, all shipped at `GPU_UTIL=0.80`; `STRIX_ENABLE=npu` forces past the cap, `STRIX_DISABLE=npu` disables): Qwen4-35B-A3B (`banks3`, `2.24 GiB` pinned), Qwen3.8-Flash-Next (`2.77 GiB`), Qwen3.8-27B (`bf16`, `FP8`, `INT8`, `AWQ-INT4`; `4.87 GiB`), Qwen3.6-35B-A3B (`K=2048`, `1.27 GiB`), Raon-1-mini (`1.33 GiB`), NemoChonk-Nano-95B (`2.65–2.66 GiB`), and Muse-Glimmer-1.5-30B (`8.05 GiB` BF16, `10.46 GiB` INT4 and GSQ with `down_proj`). Muse-Glimmer 1.0 FP8 is skipped automatically.

## Accuracy

`kld_check.py` (512-token wikitext tail vs stock unless noted) and paired greedy `gsm8k.py` (`n = 250` unless noted; McNemar `p > 0.05` everywhere):

| model | KLD mean (2k / 32k, or 8k) | top-1 | GSM8K (stock → strix) |
| --- | --- | ---: | --- |
| Qwen4-35B-A3B (`0.78`, NPU) | 8k: 0.01654 (2k/32k: 0.0205 / 0.0130) | 94.4–95.1% | 245 → 243 |
| Qwen4-35B-A3B FP8 (`0.75`, NPU) | 8k: 0.01943 (vs bf16: 0.0240 / 0.0173) | 93.2–95.1% | 244 → 241 |
| Qwen4-35B-A3B Strix-W8 (vs bf16) | 8k / 32k: 0.0158 / 0.0128 | 94.3–95.9% | 240 → 245 (`p=0.125`) |
| Qwen4-35B-A3B Strix-W4-G16 (vs bf16) | 8k / 32k: 0.0276 / 0.0249 | 92.1–93.6% | 240 → 244 (`p=0.219`) |
| Qwen4-35B-A3B Strix-Mixed16 (vs bf16) | 8k / 32k: 0.0229 / 0.0193 | 92.9–94.9% | 240 → 245 (`p=0.125`) |
| NemoChonk-Nano-95B (vs bf16) | 0.00176 / 0.00177 (NPU: 0.00355 / 0.00190) | 98.0–98.3% | 244 |
| NemoChonk-Nano-95B Strix-W8 (vs bf16) | 2k: 0.00320 (NPU: 0.00413) | 97.4–97.8% | - |
| NemoChonk-Nano-95B Strix-W4 (vs bf16) | 0.02496 / 0.02381 (NPU: 0.02623 / 0.02408) | 92.0–93.5% | - |
| NemoChonk-Nano-95B GSQ-W5 (vs bf16, NPU) | 0.00775 / 0.00699 | 96.4–96.6% | 244 → 245 (`p=1.0`) |
| Muse-Glimmer-1.5-30B (vs bf16, NPU) | 0.00205 / 0.00122 | 98.5–99.2% | 232 |
| Muse-Glimmer-1.5-30B INT4 (vs bf16, NPU) | 0.04712 / 0.03831 (ref: 0.04548 / 0.03800) | 92.0–92.4% | - |
| Muse-Glimmer-1.5-30B GSQ-W5 (vs bf16, NPU) | 0.01527 / 0.01109 | 95.6–95.7% | 232 → 237 (`p=0.125`) |
| gemma-4-26B-A4B | 0.28 / 0.22 (128k: 0.20) | 85.5–88.5% | 247 → 247 |
| gemma-4-26B-A4B AWQ | 0.34 / 0.23 (128k: 0.26) | 82.4–88.3% | - |
| gemma-4-26B-A4B FP8 | 0.0000 / 0.17 | 90.6–100% | 242 |
| gemma-4-31B QAT W4A16 | 0.028 / 0.0062 | 92.0–95.9% | - |
| Nemotron-3.5-Bolt-E4B | 0.00334 / 0.00166 | 98.0–99.0% | - |
| Qwen3.6-35B-A3B | 0.0049 / 0.0038 (128k: 0.0027) | 97.0–97.9% | 1254 → 1249 (`n=1319`), +MTP 237 → 238 |
| Qwen3.6-35B-A3B FP8 | 0.0080 / 0.0060 (int8 KV: 0.0081 / 0.0059) | 96.4–97.0% | 240 |
| MiniCPM-V-4.7 FP8 | 0.0052 / 0.0025 | 97.6–97.8% | 242 |
| Qwen3.8-Flash-Next AWQ | 0.019 / 0.0091 (128k: 0.0078) | 96.8–98.1% | 242 / 244 (bf16 / int8 KV) |
| Qwen3.8-27B | 0.0008 / 0.0036 | 99.0–99.3% | 237 → 235 |
| Qwen3.8-27B INT8 | 0.0022 / 0.0018 (128k: 0.0022) | 97.6–98.5% | - |
| Qwen3.8-27B AWQ INT4 | 0.0065 / 0.0015 | 98.2–98.3% | 241 → 238 |
| Qwen3.8-27B FP8 | 0.0032 (int8 KV: 0.0033) | 97.4–97.7% | 238 |
| Raon-1-mini | 0.0090 / 0.10 (int8 KV 8k: 0.01649) | 90.4–96.8% | 239 → 236 (`n=1319`: 1230 → 1228/1229) |
| Inkling 2 Mini | 8k: 0.00248 (int8 KV: 0.0027 / 0.0027) | 97.3–99.1% | 215 → 213 |
| LFM2.5-24B-A2B | 0.034 / 0.023 | 94.2–95.5% | 196 → 197 |
| LFM2.5-24B-A2B FP8 | 0.077 / 0.080 (int8 KV: 0.074 / 0.089) | 88.4–91.8% | 202 |
| Flint FP8 | int8 KV: 0.057 / 0.057 | 91.9–93.8% | 224 |
| Muse-Glimmer-30B FP8 | 0.0030 / 0.0023 (int8 KV: 0.0030 / 0.0024) | 98.2–98.3% | 224 |

- **Noise floors & FP8 arithmetic:** Qwen3.6 (`0.004–0.009` vs bf16 stock), Qwen3.8-27B (`0.0006` floor, `0.004–0.005` FP8 vs bf16), Qwen4 (`0.0174 / 0.0119` run-to-run stock floor), and QAT (`0.014` split-K floor) sit at their baselines; keeping bf16 activations (`W8A16`) puts Strix FP8 closer to bf16 than stock on Qwen3.6, Qwen4 (`0.0240` vs `0.0290`), and LFM2.5 (`0.078` vs `0.092`).
- **Expected deltas:** gemma-4 (`2–4` ulp attention differences; GSM8K `247/247`), and Raon-1-mini (`int8_per_token_head` MLA KV `0.00525 / 0.0931`, GSM8K `235` vs `236`) stay within expected bounds.
- **Qwen4 4-suite gauntlet (`bench/container/gauntlet.py`):** Across HumanEval (164), IFEval (541), MATH-500 (500), and NIAH (15/15), `Strix-W8` (`150/164`, `433/541`, `338/500`, `15/15`), `Strix-Mixed16` (`150/164`, `424/541`, `340/500`, `15/15`), and `Strix-W4-G16` (`152/164`, `430/541`, `337/500`, `15/15`) all match bf16 (`151/164`, `426/541`, `343/500`, `15/15`) with every paired McNemar `p > 0.3`.

## Checkpoint notes

- **Disk-offloaded n-gram tables:** `Qwen3.8-Flash-Next AWQ` (102 GB table, `~17 GB` page-cached, `~0.3 s` cold miss latency) and `Qwen4-35B-A3B` bf16 (`2,513–2,626 tok/s` GPU 2k, `10.178–11.015 s` at 32k) vary with page cache residency.
- **`dense_w8` / `dense_w8_verify`:** Default on for Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.6-35B-A3B (`Qwen3_5Moe`), MiniCPM-V-4.7, gemma-4 (`AWQ` `spec_speed.py` `94.6 / 220.9 / 323.6 tok/s`, FP8 `89.1 / 180.8 / 259.0`, 31B `15.5 / 40.0` at GSM8K `248/248`), LFM2.5, Flint, Inkling 2 Mini, Raon-1-mini, and Mistral 5 / NemoChonk-Nano. Also `STRIX_LM_HEAD_W8=w4rescore` + `STRIX_DRAFT_HEAD_W4=128` ship across non-Qwen4 DFlash/DSpark/assistant recipes (`qwen3.8-27b-awq-int4` `spec_equiv` `47.7 / 166.5`, `8/8` identical).
- **NemoChonk-Nano-95B:** Ships `w4rescore` by default; optional `w2rescore` (252 MB int2 head) reaches `2k` KLD `0.00186` (Original) / `0.02492` (W4). `nemochonk-nano-95b-gsq` layers the GSQ-RCO `W5A16-G32 + W8A16` dense (`2.37 GiB`, 32k KLD `0.00699`, `3.4×` lower than `Strix-W4`, 131k NPU prefill `2,735 tok/s` / decode `42.8 tok/s`) and Depth-5 MTP (`147 MiB`) overlays over the stock checkpoint; swapping `STRIX_MISTRAL5_OVERLAY` to `nemochonk-gsq-rco-lut16.safetensors` (`2.10 GiB`) lifts `spec_speed.py` to `59.9 / 115.1 / 139.8 tok/s` at `0.01266 / 0.01002` 2k/32k KLD (`95.4–95.5%` top-1).
- **Muse-Glimmer-1.5-30B:** QAT `fractional_q4` Python reference KLD is `0.04548 / 0.03800` (2k/32k vs BF16); the `fq4` HIP kernels + XDNA2 NPU overlap stay within `0.0016 / 0.0003`. `muse-glimmer-1.5-30b-gsq-dflash2` layers the GSQ-RCO `W5A16-G32 + W8A16` dense overlay (`30.0 GiB` total weights, `49.9 GiB` KV, video on, `0.01527 / 0.01109` 2k/32k KLD — `3.5×` lower than INT4 at 32k, `95.6–95.7%` top-1); swapping `STRIX_MUSE_OVERLAY` to `muse-glimmer-1.5-30b-gsq-rco-lut16.safetensors` (`27.6 GiB` weights, `52.6 GiB` KV) reaches `32.3 / 101.1 / 126.2 tok/s` on `spec_speed.py` (`lut16_stream_gemm` at `236 GB/s`) at `0.02641 / 0.02023` 2k/32k KLD (`93.3–94.4%` top-1).
- **Qwen4-35B-A3B:** Plain decode diverges slightly from prefill (`3.5–4.875` nats regret), so speculation is scored against prefill regret; `moe_decode` / `qsa_decode` stay invariant across batch sizes.
- **Stock reference adjustments:** `Flash-Next` stock keeps `gdn_conv`; `Inkling 2 Mini` reference keeps `inkling2_moe_hip,inkling2_loop_hip`; per-channel FP8 / Inkling 2 Mini cannot run on upstream stock.
