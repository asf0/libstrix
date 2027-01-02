# Performance

libstrix on one gfx1151 APU (Strix Halo, 128 GB unified memory); every recipe
lives in [docker.md](docker.md). Ratios are the durable reference across ROCm
and vLLM versions.

- [Setup and method](#setup-and-method)
- [Summary (with speculative decoding)](#summary-with-speculative-decoding)
- [Speed by depth (no draft)](#speed-by-depth-no-draft)
- [Speculative decoding](#speculative-decoding)
- [Opt-in extensions (`k8v4` KV)](#opt-in-extensions-k8v4-kv)
- [Against stock vLLM](#against-stock-vllm)
- [NPU prefill](#npu-prefill)
- [Accuracy](#accuracy)
- [Checkpoint notes](#checkpoint-notes)

## Setup and method

- **Base image:** vLLM 0.35 (`strix-vllm` fork `2bb41ee495` + `libstrix` `v0.3.8`
  sweep `profiles/v0.3.8/` and baseline `profiles/refresh-2026-12-27/`), torch
  2.14.0+rocm10.1.0, HIP 7.16.
- **Depth (`bench/model/profile_model.py`):** 1 request per depth in a fresh
  engine (random tokens, 128 decode steps, `--max-num-seqs 1`, prefix caching
  off, `GPU_UTIL=0.80` or `0.75` on 125B disk-PLE models, 8,192-tok chunks or
  16,384 on Qwen4/Agent-Venus/Flash-Next; 2k/32k take faster of 2; Bolt-E4B 64k
  depth is `64,512` to fit `MAX_MODEL_LEN=65536`). Batched decode (`b=16 @ 8k`)
  runs 16 concurrent 8,192-tok prompts with 128 decode steps (no draft).
- **Served (`bench/container/spec_speed.py`, `spec_equiv.py`):** shipped recipes
  (`GPU_UTIL=0.80`), 16 fixed chat prompts × 256 tokens greedy (1, 4, 8
  concurrent requests), paired back-to-back without draft (`MTP=0` or
  `nospec/`) vs with each recipe's default speculator; `spec_equiv.py` verifies
  greedy token equivalence on 8 coding prompts.
- **NPU A/B (`profile_model.py`, `profiles/v0.3.8/` & `profiles/refresh-2026-12-27/npu_ab/`):** paired
  `STRIX_DISABLE=npu` vs auto-NPU on at 2,048 and 8,192 tokens on the same image.
- **Quality (`bench/model/kld_check.py`, `profiles/kld/gsq_eval/eval_bos_and_speed.py`,
  `eval_gsm8k_offline.py`, `bench/container/gsm8k.py`):** 512-tok wikitext tail
  mean KLD over top-20 logprobs and paired greedy GSM8K (`n = 250` or `1,319`,
  McNemar test).
- **Stock:** `STRIX_DISABLE=all` (or upstream `899a1689e2` where noted).

## Summary (with speculative decoding)

Shipped defaults across all 41 speculating recipes (`GPU_UTIL=0.80`, XDNA2 NPU
prefill auto-enabled across all 10 NPU families / 48 generation recipes; tok/s).
Served decode uses `spec_speed.py --concurrency 4,8`; prefill is from `profile_model.py`:

| model | served decode w/ draft (1 / 4 / 8) | draft gain (1 / 8) | prefill 2k / 32k / 64k |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | **52.5 / 84.8 / 106.8** | 1.38× / 1.25× | 3,057 / 4,089 / 3,816 |
| Qwen4-35B-A3B FP8 | **81.8 / 142.9 / 185.4** | 1.52× / 1.32× | 3,638 / 4,135 / 3,829 |
| Qwen4-35B-A3B GSQ-W4A16 | **100.2 / 183.7 / 214.8** | 1.91× / 1.46× | 3,501 / 4,026 / 3,731 |
| Qwen4-35B-A3B Strix-Mix-H128 | **95.2 / 174.3 / 218.4** | 1.74× / 1.34× | 3,454 / 4,074 / 3,774 |
| Agent-Venus-35B-A3B GSQ-W4A16 | **91.0 / 162.2 / 201.2** | 1.74× / 1.46× | 3,454 / 3,978 / 3,666 |
| Agent-Venus-35B-A3B Strix-Mix-H128 | **85.3 / 154.4 / 199.4** | 1.56× / 1.31× | 3,430 / 4,040 / 3,710 |
| Agent-Venus-125B-A6B GSQ-W4A16 | **48.6 / 81.0 / 96.4** | 1.53× / 1.27× | 1,725 / 1,813 / 1,734 |
| Agent-Venus-125B-A6B Strix-Mix-H128 | **46.1 / 76.7 / 92.4** | 1.58× / 1.30× | 1,578 / 1,887 / 1,799 |
| ThinkingCap-Qwen4-35B-A3B GSQ-W4A16 | **96.5 / 177.6 / 219.7** | 1.66× / 1.24× | 3,580 / 4,140 / 3,821 |
| NemoChonk-Nano-95B | **53.3 / 110.4 / 148.4** | 1.44× / 1.15× | 2,749 / 3,262 / 3,141 |
| NemoChonk-Nano-95B Strix-W5 | **59.6 / 111.9 / 152.4** | 1.35× / 1.11× | 2,749 / 3,225 / 3,054 |
| Muse-Glimmer-1.5-30B | **24.9 / 76.8 / 112.6** | 2.90× / 1.77× | 935 / 898 / 826 |
| Muse-Glimmer-1.5-30B GSQ-W4A16 | **35.8 / 97.8 / 143.4** | 2.71× / 1.52× | 961 / 907 / 830 |
| Muse-Glimmer-1.5-30B Strix-W5 | **27.8 / 79.2 / 113.4** | 2.93× / 1.57× | 980 / 959 / 874 |
| gemma-4-26B-A4B | **62.7 / 126.1 / 179.1** | 1.66× / 1.99× | 4,414 / 3,624 / 2,725 |
| gemma-4-26B-A4B FP8 | **92.4 / 199.0 / 294.1** | 1.86× / 1.91× | 4,592 / 3,484 / 2,667 |
| gemma-4-26B-A4B GSQ-W4A16 | **96.0 / 219.9 / 325.3** | 1.96× / 2.03× | 4,055 / 3,188 / 2,473 |
| gemma-4-31B | **16.4 / 52.7 / 81.5** | 3.35× / 2.38× | 726 / 566 / 462 |
| gemma-4-31B FP8 | **23.7 / 70.5 / 103.4** | 3.20× / 2.08× | 694 / 595 / 491 |
| gemma-4-31B GSQ-W4A16 | **33.6 / 104.0 / 147.4** | 3.03× / 2.10× | 701 / 597 / 492 |
| gemma-4-31B Strix-Mix-H128 | **30.7 / 91.4 / 139.3** | 3.01× / 2.15× | 744 / 628 / 514 |
| Qwen3.6-35B-A3B | **71.4 / 118.6 / 134.7** | 1.48× / 1.34× | 4,104 / 3,930 / 2,928 |
| Qwen3.6-35B-A3B FP8 | **103.7 / 173.9 / 218.6** | 1.63× / 1.38× | 4,423 / 4,075 / 3,032 |
| Qwen3.6-35B-A3B GSQ-W4A16 | **107.9 / 197.9 / 244.5** | 1.72× / 1.50× | 4,284 / 4,035 / 2,954 |
| Qwen3.6-35B-A3B Strix-Mix-H128 | **128.4 / 237.4 / 288.0** | 1.96× / 1.53× | 4,240 / 4,002 / 2,966 |
| MiniCPM-V-4.7-35B FP8 | **98.9 / 175.9 / 220.9** | 1.50× / 1.33× | 4,654 / 4,138 / 3,009 |
| MiniCPM-V-4.7-35B GSQ-W4A16 | **98.6 / 185.3 / 220.3** | 1.54× / 1.23× | 4,312 / 4,013 / 2,952 |
| MiniCPM-V-4.7-35B Strix-Mix-H128 | **120.9 / 234.2 / 273.5** | 1.80× / 1.36× | 4,258 / 4,030 / 2,972 |
| Qwen3.8-Flash-Next GSQ-W4A16 | **56.3 / 92.9 / 114.1** | 1.94× / 1.41× | 1,705 / 2,051 / 1,974 |
| Qwen3.8-Flash-Next Strix-Mix-H128 | **54.3 / 92.0 / 114.2** | 1.87× / 1.48× | 1,697 / 2,074 / 1,996 |
| Qwen3.8-27B | **18.1 / 54.4 / 85.5** | 3.93× / 2.57× | 794 / 759 / 656 |
| Qwen3.8-27B FP8 | **28.1 / 92.7 / 123.1** | 3.19× / 2.43× | 856 / 683 / 599 |
| Qwen3.8-27B GSQ-W4A16 | **45.1 / 121.0 / 146.9** | 3.32× / 1.80× | 810 / 803 / 685 |
| Qwen3.8-27B Strix-W5-H128 | **38.1 / 105.3 / 124.3** | 3.43× / 1.80× | 834 / 817 / 695 |
| Qwen3.8-27B Strix-Mix-H128 | **40.5 / 113.1 / 143.8** | 3.27× / 1.89× | 839 / 817 / 695 |
| Raon-1-mini | **63.9 / 118.2 / 160.9** | 1.51× / 1.32× | 4,312 / 3,380 / 2,537 |
| Raon-1-mini GSQ-W4A16 | **82.5 / 161.6 / 199.4** | 1.47× / 1.18× | 4,000 / 3,318 / 2,500 |
| Inkling 2 Mini | **63.1 / 133.0 / 173.0** | 1.51× / 1.40× | 2,889 / 2,606 / 2,299 |
| LFM2.5-24B-A2B FP8 | **88.1 / 152.2 / 223.1** | 1.27× / 1.36× | 5,785 / 5,363 / 4,240 |
| LFM2.5-24B-A2B GSQ-W4A16 | **108.6 / 186.6 / 224.9** | 1.46× / 1.34× | 5,347 / 5,317 / 4,222 |
| Flint v1.1 GSQ-W4A16 | **62.3 / 121.3 / 182.3** | 1.16× / 1.29× | 4,339 / 3,455 / 2,502 |

*No-draft-only recipes (`Nemotron-3.5-Bolt-E4B`, `Nemotron-3.5-Bolt-E4B GSQ-W8`, `Nemotron-Labs-Cascade-3-30B-A3B`, and `LFM2.5-24B-A2B`) are listed in [Speed by depth (no draft)](#speed-by-depth-no-draft) (served `spec_speed.py` at `n = 1 / 4 / 8`: `Bolt-E4B` `46.2 / 157.6 / 292.0`, `Bolt-E4B GSQ-W8` `46.2 / 157.8 / 287.2`, `Cascade-3-30B` `41.6 / 67.6 / 82.1`, `LFM2.5-24B` `44.7 / 72.5 / 92.0 tok/s`).*

- **Speculation:** Speeds every speculating recipe (`1.16–3.93×` at `n=1`, up to `2.57×` at `n=8`), led at `n=1` by `Qwen3.6-35B-A3B Strix-Mix-H128` **`128.4 / 237.4 / 288.0`**, `MiniCPM-V-4.7-35B Strix-Mix-H128` **`120.9 / 234.2 / 273.5`**, `LFM2.5-24B-A2B GSQ-W4A16` **`108.6 / 186.6 / 224.9`**, `Qwen3.6-35B-A3B GSQ-W4A16` **`107.9 / 197.9 / 244.5`**, `Qwen4-35B-A3B GSQ-W4A16` **`100.2 / 183.7 / 214.8`** (`Strix-Mix-H128` **`95.2 / 174.3 / 218.4`**), `gemma-4-26B-A4B GSQ-W4A16` **`96.0 / 219.9 / 325.3`**, and `Agent-Venus-35B-A3B GSQ-W4A16` **`91.0 / 162.2 / 201.2 tok/s`**. Dense 27B–31B models reach **`45.1 / 146.9`** (`Qwen3.8-27B GSQ-W4A16`), **`40.5 / 143.8`** (`Qwen3.8-27B Strix-Mix-H128`), **`35.8 / 143.4`** (`Muse-Glimmer-1.5 GSQ-W4A16`), and **`33.6 / 147.4 tok/s`** (`gemma-4-31B GSQ-W4A16`).
- **Universal GSQ vs. Strix-Mix-H128:** On `Qwen3.6` and `MiniCPM-V-4.7`, Strix Halo–exclusive `Strix-Mix-H128` (`LUT16+H128` with register-only `v_perm_b32` nibble decode + baked `W8+H128` dense overlay) outperforms universal `GSQ-W4A16` on both speed and accuracy (`Qwen3.6` `128.4 / 288.0` vs `107.9 / 244.5`, `MiniCPM-V-4.7` `120.9 / 273.5` vs `98.6 / 220.3`); on `Qwen4-35B` and `Flash-Next`, `Strix-Mix-H128` leads at `n=8` (`218.4` vs `214.8`, `114.2` vs `114.1`) while `GSQ-W4A16` leads at `n=1/4` (`100.2 / 183.7`, `56.3 / 92.9`). On dense 27B–31B models, `GSQ-W4A16` is fastest (`45.1` / `35.8` / `33.6`), while `Strix-Mix-H128` and `Strix-W5-H128` trade ~10–22% decode speed for 2–4× lower KLD.
- **Prefill:** `4.0–5.8k tok/s` at 2k on MoE models (`2.5–4.3k` at 64k), `5,347 / 5,317` on `LFM2.5-24B GSQ-W4A16`, `4,026–4,135 tok/s` across all Qwen4 variants at 32k (`3,978–4,040` on Agent-Venus-35B, `4,683` on Cascade-3-30B, `3,225–3,262` on NemoChonk-95B, `2,889 / 2,606` on Inkling 2 Mini), `1,813–2,074` at 32k on 125B disk-PLE models, `898–980` on Muse-Glimmer-1.5, and `694–856` on dense 27B/31B.

## Speed by depth (no draft)

Default KV (`int8_per_token_head` across all models except NemoChonk `auto`
`fp8_ds_mla` KV), tok/s, all 45 active generation recipes at `GPU_UTIL=0.80`
(`0.75` on 125B disk-PLE models; `profile_model.py`, drafter off, auto-NPU on
across all 10 NPU families):

| model | prefill 2k / 32k / 64k | decode 2k / 32k / 64k | b=16 @ 8k |
| --- | --- | --- | ---: |
| Qwen4-35B-A3B | 3,057 / 4,089 / 3,816 | 40.1 / 39.4 / 38.9 | 201 |
| Qwen4-35B-A3B FP8 | 3,638 / 4,135 / 3,829 | 54.6 / 53.9 / 53.4 | 306 |
| Qwen4-35B-A3B GSQ-W4A16 | 3,501 / 4,026 / 3,731 | 55.0 / 54.3 / 53.8 | 329 |
| Qwen4-35B-A3B Strix-Mix-H128 | 3,454 / 4,074 / 3,774 | 55.5 / 54.9 / 54.3 | 307 |
| Agent-Venus-35B-A3B GSQ-W4A16 | 3,454 / 3,978 / 3,666 | 53.1 / 52.6 / 52.1 | 251 |
| Agent-Venus-35B-A3B Strix-Mix-H128 | 3,430 / 4,040 / 3,710 | 55.5 / 54.9 / 54.4 | 256 |
| Agent-Venus-125B-A6B GSQ-W4A16 | 1,725 / 1,813 / 1,734 | 31.7 / 31.7* / 29.8 | 117 |
| Agent-Venus-125B-A6B Strix-Mix-H128 | 1,578 / 1,887 / 1,799 | 30.4 / 30.1 / 29.3 | 128 |
| ThinkingCap-Qwen4-35B-A3B GSQ-W4A16 | 3,580 / 4,140 / 3,821 | 55.6 / 54.9 / 54.4 | 309 |
| NemoChonk-Nano-95B | 2,749 / 3,262 / 3,141 | 37.4 / 37.0 / 36.7 | 275 |
| NemoChonk-Nano-95B Strix-W5 | 2,749 / 3,225 / 3,054 | 44.9 / 44.3 / 43.9 | 285 |
| Muse-Glimmer-1.5-30B | 935 / 898 / 826 | 8.0 / 8.0 / 7.9 | 113 |
| Muse-Glimmer-1.5-30B GSQ-W4A16 | 961 / 907 / 830 | 13.2 / 13.1 / 12.9 | 171 |
| Muse-Glimmer-1.5-30B Strix-W5 | 980 / 959 / 874 | 9.5 / 9.4 / 9.3 | 133 |
| gemma-4-26B-A4B | 4,414 / 3,624 / 2,725 | 37.0 / 33.5 / 30.6 | 146 |
| gemma-4-26B-A4B FP8 | 4,592 / 3,484 / 2,667 | 47.7 / 42.1 / 37.6 | 210 |
| gemma-4-26B-A4B GSQ-W4A16 | 4,055 / 3,188 / 2,473 | 48.7 / 45.4 / 42.5 | 257 |
| gemma-4-31B | 726 / 566 / 462 | 4.8 / 4.7 / 4.5 | 55 |
| gemma-4-31B FP8 | 694 / 595 / 491 | 7.2 / 6.7 / 6.2 | 59 |
| gemma-4-31B GSQ-W4A16 | 701 / 597 / 492 | 10.7 / 9.6 / 8.6 | 70 |
| gemma-4-31B Strix-Mix-H128 | 744 / 628 / 514 | 9.8 / 9.2 / 8.6 | 88 |
| Nemotron-3.5-Bolt-E4B (64k) | 4,613 / 3,572 / 2,853 | 45.9 / 41.7 / 38.1 | 422 |
| Nemotron-3.5-Bolt-E4B GSQ-W8 (64k) | 3,872 / 3,337 / 2,692 | 45.9 / 41.7 / 38.1 | 421 |
| Nemotron-Labs-Cascade-3-30B-A3B | 4,223 / 4,683 / 3,805 | 43.0 / 42.1 / 41.3 | 199 |
| Qwen3.6-35B-A3B | 4,104 / 3,930 / 2,928 | 49.3 / 46.0 / 43.1 | 152 |
| Qwen3.6-35B-A3B FP8 | 4,423 / 4,075 / 3,032 | 64.2 / 58.4 / 53.8 | 216 |
| Qwen3.6-35B-A3B GSQ-W4A16 | 4,284 / 4,035 / 2,954 | 63.7 / 58.5 / 53.7 | 230 |
| Qwen3.6-35B-A3B Strix-Mix-H128 | 4,240 / 4,002 / 2,966 | 66.5 / 62.2 / 56.9 | 283 |
| MiniCPM-V-4.7-35B FP8 | 4,654 / 4,138 / 3,009 | 66.9 / 60.9 / 55.9 | 253 |
| MiniCPM-V-4.7-35B GSQ-W4A16 | 4,312 / 4,013 / 2,952 | 65.1 / 59.5 / 54.6 | 260 |
| MiniCPM-V-4.7-35B Strix-Mix-H128 | 4,258 / 4,030 / 2,972 | 68.1 / 61.7 / 56.4 | 298 |
| Qwen3.8-Flash-Next GSQ-W4A16 | 1,705 / 2,051 / 1,974 | 30.3 / 30.1 / 29.8 | 131 |
| Qwen3.8-Flash-Next Strix-Mix-H128 | 1,697 / 2,074 / 1,996 | 30.4 / 30.3 / 29.9 | 126 |
| Qwen3.8-27B | 794 / 759 / 656 | 4.6 / 4.5 / 4.4 | 59 |
| Qwen3.8-27B FP8 | 856 / 683 / 599 | 8.9 / 8.5 / 8.2 | 95 |
| Qwen3.8-27B GSQ-W4A16 | 810 / 803 / 685 | 13.6 / 12.8 / 12.1 | 124 |
| Qwen3.8-27B Strix-W5-H128 | 834 / 817 / 695 | 11.1 / 10.6 / 10.1 | 109 |
| Qwen3.8-27B Strix-Mix-H128 | 839 / 817 / 695 | 12.4 / 11.7 / 11.1 | 117 |
| Raon-1-mini | 4,312 / 3,380 / 2,537 | 43.0 / 40.8 / 38.9 | 282 |
| Raon-1-mini GSQ-W4A16 | 4,000 / 3,318 / 2,500 | 57.0 / 53.7 / 50.6 | 294 |
| Inkling 2 Mini | 2,889 / 2,606 / 2,299 | 42.0 / 38.0 / 34.6 | 194 |
| LFM2.5-24B-A2B | 5,520 / 5,530 / 4,347 | 45.5 / 42.5 / 39.8 | 150 |
| LFM2.5-24B-A2B FP8 | 5,785 / 5,363 / 4,240 | 70.5 / 63.3 / 57.4 | 271 |
| LFM2.5-24B-A2B GSQ-W4A16 | 5,347 / 5,317 / 4,222 | 74.3 / 66.2 / 59.7 | 276 |
| Flint v1.1 GSQ-W4A16 | 4,339 / 3,455 / 2,502 | 50.7 / 45.7 / 41.8 | 173 |

*\* `Agent-Venus-125B GSQ-W4A16` decode middle column is measured at `8k` (`31.52 ms/step = 31.7 tok/s`, `profiles/v0.3.8/s03-anomalies/`).*

- **Decode & KV dtype:** Quantized MoEs reach `74.3 tok/s` at 2k (`LFM2.5-24B-A2B GSQ-W4A16`), `70.5` (`LFM2.5-24B-A2B FP8`), `68.1` (`MiniCPM-V-4.7 Strix-Mix-H128`), `66.5` (`Qwen3.6-35B Strix-Mix-H128`), `57.0` (`Raon-1-mini GSQ-W4A16`), `55.5` (`Qwen4` / `Agent-Venus-35B Strix-Mix-H128`), and `44.9` (`NemoChonk-Nano-95B Strix-W5`). `int8_per_token_head` KV on Gemma-4 delivers `+9–15%` faster 64k decode and `+24–33%` faster `b=16 @ 8k` (`gemma-4-26B GSQ` `257`, `gemma-4-31B Strix-Mix` `88 tok/s`).
- **Batched `b=16 @ 8k` (no draft):** Total throughput peaks at `422 tok/s` (`Nemotron-3.5-Bolt-E4B`), `329` (`Qwen4-35B GSQ-W4A16`), `307` (`Qwen4-35B Strix-Mix-H128`), `306` (`Qwen4-35B FP8`), `298` (`MiniCPM-V-4.7 Strix-Mix-H128`), `294` (`Raon-1-mini GSQ-W4A16`), `285` (`NemoChonk-Nano-95B Strix-W5`), `283` (`Qwen3.6-35B Strix-Mix-H128`), and `276` (`LFM2.5-24B GSQ-W4A16`).

## Speculative decoding

Served `spec_speed.py --concurrency 4,8` at `GPU_UTIL=0.80` (16 prompts × 256
tokens greedy, paired without draft vs shipped default across all 41
speculating recipes; logs in `profiles/v0.3.8/` & `profiles/refresh-2026-12-27/spec_speed/`):

| model | draft config | without draft (1 / 4 / 8) | with draft (1 / 4 / 8) | tok/step |
| --- | --- | --- | --- | ---: |
| Qwen4-35B-A3B | MTP `[[1,4,3],[5,8,2]]` + `w2rescore` + `draft_moe=w4` | 38.0 / 68.2 / 85.4 | **52.5 / 84.8 / 106.8** | 2.98 |
| Qwen4-35B-A3B FP8 | MTP `[[1,4,3],[5,8,2]]` + `w2rescore` | 53.9 / 107.8 / 140.0 | **81.8 / 142.9 / 185.4** | 2.98 |
| Qwen4-35B-A3B GSQ-W4A16 | MTP `[[1,4,3],[5,8,2]]` + `w2rescore` + `draft_moe=w4` | 52.5 / 108.6 / 146.9 | **100.2 / 183.7 / 214.8** | 2.93 |
| Qwen4-35B-A3B Strix-Mix-H128 | MTP `[[1,4,3],[5,8,2]]` + `w2rescore` + `draft_moe=w4` | 54.8 / 120.4 / 162.4 | **95.2 / 174.3 / 218.4** | 2.92 |
| Agent-Venus-35B-A3B GSQ-W4A16 | MTP `[[1,2,3],[3,4,2],[5,8,1]]` + `w2rescore` + `draft_moe=w4` | 52.4 / 105.4 / 138.2 | **91.0 / 162.2 / 201.2** | 2.69 |
| Agent-Venus-35B-A3B Strix-Mix-H128 | MTP `[[1,2,3],[3,4,2],[5,8,1]]` + `w2rescore` + `draft_moe=w4` | 54.7 / 115.7 / 152.7 | **85.3 / 154.4 / 199.4** | 2.64 |
| Agent-Venus-125B-A6B GSQ-W4A16 | MTP `[[1,4,3],[5,8,2]]` + `w2rescore` + `draft_moe=w4` | 31.7 / 58.0 / 76.2 | **48.6 / 81.0 / 96.4** | 2.95 |
| Agent-Venus-125B-A6B Strix-Mix-H128 | MTP `[[1,4,3],[5,8,2]]` + `w2rescore` + `draft_moe=w4` | 29.1 / 58.6 / 71.3 | **46.1 / 76.7 / 92.4** | 2.91 |
| ThinkingCap-Qwen4-35B-A3B GSQ-W4A16 | MTP `[[1,4,3],[5,8,2]]` + `w2rescore` + `draft_moe=w4` | 58.0 / 132.1 / 176.5 | **96.5 / 177.6 / 219.7** | 2.91 |
| NemoChonk-Nano-95B | MTP `[[1,4,2],[5,8,1]]` + `w2rescore` | 36.9 / 90.4 / 128.7 | **53.3 / 110.4 / 148.4** | 2.12 |
| NemoChonk-Nano-95B Strix-W5 | MTP `[[1,4,2],[5,8,1]]` + `w2rescore` | 44.1 / 100.8 / 137.4 | **59.6 / 111.9 / 152.4** | 2.15 |
| Muse-Glimmer-1.5-30B | DFlash2 `K=7` + adaptive | 8.6 / 33.3 / 63.5 | **24.9 / 76.8 / 112.6** | 3.67 |
| Muse-Glimmer-1.5-30B GSQ-W4A16 | DFlash2 `K=7` + adaptive | 13.2 / 49.8 / 94.5 | **35.8 / 97.8 / 143.4** | 3.88 |
| Muse-Glimmer-1.5-30B Strix-W5 | DFlash2 `K=7` + adaptive | 9.5 / 34.7 / 72.1 | **27.8 / 79.2 / 113.4** | 3.75 |
| gemma-4-26B-A4B | asst `e4/1/4` (`W=7`) | 37.8 / 69.0 / 90.0 | **62.7 / 126.1 / 179.1** | 3.72 |
| gemma-4-26B-A4B FP8 | asst `e4/1/4` (`W=7`) | 49.6 / 107.9 / 154.1 | **92.4 / 199.0 / 294.1** | 3.75 |
| gemma-4-26B-A4B GSQ-W4A16 | asst `e4/1/4` (`W=7`) | 48.9 / 113.6 / 160.3 | **96.0 / 219.9 / 325.3** | 3.72 |
| gemma-4-31B | DFlash `K=7` + adaptive | 4.9 / 17.5 / 34.2 | **16.4 / 52.7 / 81.5** | 3.90 |
| gemma-4-31B FP8 | DFlash `K=7` + adaptive | 7.4 / 26.8 / 49.8 | **23.7 / 70.5 / 103.4** | 3.81 |
| gemma-4-31B GSQ-W4A16 | DFlash `K=7` + adaptive | 11.1 / 38.8 / 70.1 | **33.6 / 104.0 / 147.4** | 3.87 |
| gemma-4-31B Strix-Mix-H128 | DFlash `K=7` + adaptive | 10.2 / 34.7 / 64.7 | **30.7 / 91.4 / 139.3** | 3.90 |
| Qwen3.6-35B-A3B | DFlash2 `K=7` + adaptive | 48.4 / 83.3 / 100.5 | **71.4 / 118.6 / 134.7** | 4.22 |
| Qwen3.6-35B-A3B FP8 | DFlash2 `K=7` + adaptive | 63.8 / 124.4 / 157.9 | **103.7 / 173.9 / 218.6** | 4.28 |
| Qwen3.6-35B-A3B GSQ-W4A16 | DFlash2 `K=7` + adaptive | 62.7 / 123.6 / 163.2 | **107.9 / 197.9 / 244.5** | 4.34 |
| Qwen3.6-35B-A3B Strix-Mix-H128 | DFlash2 `K=7` + adaptive | 65.6 / 142.4 / 188.6 | **128.4 / 237.4 / 288.0** | 4.54 |
| MiniCPM-V-4.7-35B FP8 | DSpark `K=5` + adaptive | 66.0 / 129.1 / 166.0 | **98.9 / 175.9 / 220.9** | 3.60 |
| MiniCPM-V-4.7-35B GSQ-W4A16 | DSpark `K=5` + adaptive | 64.2 / 129.1 / 179.0 | **98.6 / 185.3 / 220.3** | 3.52 |
| MiniCPM-V-4.7-35B Strix-Mix-H128 | DSpark `K=5` + adaptive | 67.0 / 146.9 / 201.4 | **120.9 / 234.2 / 273.5** | 3.71 |
| Qwen3.8-Flash-Next GSQ-W4A16 | DFlash2 `K=7` + adaptive (`PIECEWISE`) | 29.0 / 62.3 / 81.0 | **56.3 / 92.9 / 114.1** | 3.84 |
| Qwen3.8-Flash-Next Strix-Mix-H128 | DFlash2 `K=7` + adaptive (`PIECEWISE`) | 29.1 / 60.6 / 77.2 | **54.3 / 92.0 / 114.2** | 3.80 |
| Qwen3.8-27B | DFlash2 `K=7` + adaptive | 4.6 / 17.3 / 33.3 | **18.1 / 54.4 / 85.5** | 4.64 |
| Qwen3.8-27B FP8 | DFlash2 `K=7` + adaptive | 8.8 / 33.6 / 50.7 | **28.1 / 92.7 / 123.1** | 4.60 |
| Qwen3.8-27B GSQ-W4A16 | DFlash2 `K=7` + adaptive | 13.6 / 47.5 / 81.8 | **45.1 / 121.0 / 146.9** | 4.58 |
| Qwen3.8-27B Strix-W5-H128 | DFlash2 `K=7` + adaptive | 11.1 / 40.2 / 69.0 | **38.1 / 105.3 / 124.3** | 4.66 |
| Qwen3.8-27B Strix-Mix-H128 | DFlash2 `K=7` + adaptive | 12.4 / 43.4 / 76.2 | **40.5 / 113.1 / 143.8** | 4.52 |
| Raon-1-mini | DFlash2 `K=3` | 42.3 / 90.2 / 122.2 | **63.9 / 118.2 / 160.9** | 2.70 |
| Raon-1-mini GSQ-W4A16 | DFlash2 `K=3` | 56.2 / 124.7 / 169.1 | **82.5 / 161.6 / 199.4** | 2.69 |
| Inkling 2 Mini | DFlash2 `K=7` | 41.8 / 87.7 / 123.6 | **63.1 / 133.0 / 173.0** | 3.92 |
| LFM2.5-24B-A2B FP8 | DSpark `K=4` + adaptive | 69.5 / 125.2 / 163.7 | **88.1 / 152.2 / 223.1** | 3.12 |
| LFM2.5-24B-A2B GSQ-W4A16 | DSpark `K=4` + adaptive | 74.3 / 136.0 / 167.6 | **108.6 / 186.6 / 224.9** | 3.18 |
| Flint v1.1 GSQ-W4A16 | DFlash2 `e4/1/3` (`W=7`) | 53.9 / 85.7 / 162.1 | **62.3 / 121.3 / 182.3** | 2.73 |

### Dynamic speculation selection

Each speculating family was A/B tested across static `K`, batch-size schedules
(`num_speculative_tokens_per_batch_size` / `MTP_SCHEDULE`), native per-request
adaptive verification (`enable_adaptive_verification: true`, now supported on
hybrid GDN / ShortConv models as well as pure `TRITON_ATTN`), batch-uniform
`STRIX_ENABLE=hybrid_adaptive`, and the HIP GPU suffix → neural tail-extension
cascade (`STRIX_SUFFIX_CASCADE=e4/1/K`, logs in `profiles/v0.3.8/s09-varlen-and-qsa-i8/`,
`profiles/v0.3.8/s04-draft-quant/`, `profiles/v0.3.8/s05-hybrid-adaptive/`,
`profiles/v0.3.8/followups/flashnext_adaptive/`, and
`profiles/refresh-2026-12-27/dynspec_ab/`). Twelve families ship a dynamic method
as their recipe default:

| family (representative tested) | baseline (`1 / 4 / 8`) | dynamic winner (`1 / 4 / 8`) | method shipped |
| --- | ---: | ---: | --- |
| Qwen4 (`qwen4-35b-strix-mix`) | `84.6 / 151.0 / 196.8` (`K=2`) | **`95.2 / 174.3 / 218.4`** | `MTP=3`, `MTP_SCHEDULE=[[1,4,3],[5,8,2]]` + `w2rescore` + `draft_moe=w4` |
| Agent-Venus-35B (`agent-venus-35b-strix-mix`) | `80.4 / 151.3 / 193.8` (`MTP=1`) | **`85.3 / 154.4 / 199.4`** (`+6.1% / +2.9%`) | baked D5 `MTP=3`, `MTP_SCHEDULE=[[1,2,3],[3,4,2],[5,8,1]]` + `w2rescore` + `draft_moe=w4` |
| Agent-Venus-125B (`agent-venus-125b-strix-mix`) | `41.0 / 74.9 / 90.1` (`MTP=1`) | **`46.1 / 76.7 / 92.4`** (`+12.4% / +2.6%`) | baked D5 `MTP=3`, `MTP_SCHEDULE=[[1,4,3],[5,8,2]]` + `w2rescore` + `draft_moe=w4` |
| NemoChonk-95B (`nemochonk-95b-strix-w5`) | `57.7 / 116.0 / 142.8` (`MTP=2`) | **`59.6 / 111.9 / 152.4`** (`+6.7%` @ n=8) | `MTP=2`, `MTP_SCHEDULE=[[1,4,2],[5,8,1]]` + `w2rescore` |
| Qwen3.6 (`qwen3.6-35b-strix-mix-df2`) | `128.2 / 223.5 / 271.8` (sched) | **`128.4 / 237.4 / 288.0`** (`+6.2% / +6.0%`) | `SPEC_TOKENS=7`, `"enable_adaptive_verification": true` |
| MiniCPM-V-4.7 (`minicpm-4.7-35b-strix-mix-ds`) | `118.0 / 220.1 / 270.5` (sched) | **`120.9 / 234.2 / 273.5`** (`+6.4%` @ n=4) | `SPEC_TOKENS=5`, `"enable_adaptive_verification": true` |
| Qwen3.8-Flash-Next (`flashnext-strix-mix-df2`) | `52.8 / 89.9 / 107.4` (`K=4`) | **`54.3 / 92.0 / 114.2`** (`+2.8% / +6.3%`; GSQ `56.3 / 92.9 / 114.1`) | `SPEC_TOKENS=7`, `"enable_adaptive_verification": true` (`PIECEWISE`) |
| Qwen3.8-27B (`qwen3.8-27b-strix-mix-df2`) | `40.8 / 113.8 / 131.5` (`K=7`) | **`40.5 / 113.1 / 143.8`** (`+9.4%` @ n=8; `+18.3%` sampling) | `SPEC_TOKENS=7`, `"enable_adaptive_verification": true` |
| LFM2.5 (`lfm2.5-24b-gsq-ds`) | `107.0 / 158.8 / 203.3` (`K=4`) | **`108.6 / 186.6 / 224.9`** (`+17.5% / +10.6%`) | `SPEC_TOKENS=4`, `"enable_adaptive_verification": true` |
| gemma-4-31B (`gemma-4-31b-strix-mix-df`) | `31.5 / 92.5 / 112.0` (`K=7`) | **`30.7 / 91.4 / 139.3`** (`+24.4%` @ n=8) | `"enable_adaptive_verification": true` |
| Muse-Glimmer-1.5 (`glimmer-1.5-strix-w5-df2`) | `27.0 / 79.2 / 102.6` (`K=7`) | **`27.2 / 76.1 / 118.0`** (`+15.0%` @ n=8) | `"enable_adaptive_verification": true` |
| Flint v1.1 (`flint-1.1-gsq-df2`) | `54.0 / 104.0 / 161.7` (`K=3`) | **`62.3 / 121.3 / 182.3`** (`+12.7%` @ n=8) | `SPEC_TOKENS=7`, `STRIX_SUFFIX_CASCADE=e4/1/3` |
| gemma-4-26B (`gemma-4-26b-gsq`) | `95.1 / 202.8 / 287.2` (`K=4`) | **`96.0 / 219.9 / 325.3`** (`+13.3%` @ n=8) | `SPEC_TOKENS=7`, `STRIX_SUFFIX_CASCADE=e4/1/4` |

- **Code-edit `STRIX_SUFFIX_CASCADE` (`profiles/suffix_cascade/EXPERIMENTS.md`):** On repetitive code-edit workloads, opting into `STRIX_SUFFIX_CASCADE` also boosts static-default models (`Qwen4-35B Strix-Mix` `MTP=7, e4/1/3`: `97.9/191.6 → 106.5 (+8.8%) / 231.5 (+20.8%)`, `MTP=15`: `284.0 (+48.2%)`; `Qwen3.8-27B Strix-Mix` `SPEC_TOKENS=15, e4/1/7`: `56.2/126.6 → 68.2 (+21.4%) / 148.5 (+17.3%)`, `9.73` tok/step; `NemoChonk-95B Strix-W5` `MTP=7, e4/1/2`: `56.2 → 59.2 (+5.3%)`).
- **Safety checks (`spec_equiv.py` & `kv_pressure.py`):** Every wired dynamic-spec mechanism passes `spec_equiv.py` with `0` bad divergences and `kv_pressure.py` with `0` corrupted records under preemption (`profiles/v0.3.8/s09-varlen-and-qsa-i8/`, `profiles/v0.3.8/s04-draft-quant/`, `profiles/v0.3.8/s02-flashnext-strix-mix/`, `profiles/v0.3.8/s07a-gemma4-kv/`). GSM8K with/without draft is unchanged (McNemar `p > 0.5`).

## Opt-in extensions (`k8v4` KV)

### Asymmetric `k8v4_per_token_head` KV cache (`KV_CACHE_DTYPE=k8v4_per_token_head`)

Opt-in asymmetric int8-K + group-64 uint4-V KV cache (`profiles/v0.3.8/s07b-k8v4/`
for `TRITON_ATTN`, `profiles/v0.3.8/followups/qsa_k8v4/` for native QSA HIP
`qsa_decode_k8v4`), measured paired against `int8_per_token_head` (`GPU_UTIL=0.80`):

| model | KV tokens (`int8 → k8v4`) | 131k `b=1` decode (`int8 → k8v4`) | `b=16 @ 8k` (`int8 → k8v4`) | KLD `2k / 32k` (vs `int8` or `bf16` KV) | GSM8K (`n=250`) / gates |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B Strix-Mix-H128 | `5.84M → 7.29M` (**+24.7%**) | `48.7 → 51.1` (**+5.0%**) | `283.4 → 283.1` (`-0.1%`) | `0.00838 / 0.00648` (`128k: 0.00565`) | `239 → 239` (`p=1.0`) / NIAH `15/15` |
| Qwen3.8-27B Strix-Mix-H128 | `1.59M → 2.03M` (**+27.6%**) | `10.1 → 10.4` (**+3.7%**) | `116.7 → 120.2` (**+3.0%**) | `0.00312 / 0.00244` | `kv_pressure` PASS |
| gemma-4-31B Strix-Mix-H128 | `608k → 782k` (**+28.7%**) | `7.86 → 8.55` (**+8.8%**) | `88.7 → 99.0` (**+11.7%**) | `0.535 / 0.623` *(k_eq_v + no-BOS)* | `248 → 248` (`p=1.0`) |
| Qwen4-35B-A3B GSQ-W4A16 *(QSA)* | `2.93M → 3.46M` (**+18.1%**) | `53.1` (`2k: 55.5`, `32k: 54.6`, `64k: 54.1`) | — | `0.02175 / 0.01304` *(vs bf16 KV)* | `spec_equiv` + `kv_pressure` PASS |
| Agent-Venus-125B Strix-Mix-H128 *(QSA)* | `706k → 846k` (**+19.9%**) | — *(spec `50.0 / 95.6`)* | — | — | `smoke` + `spec_equiv` + `kv_pressure` PASS |
| Qwen3.8-Flash-Next Strix-Mix-H128 *(QSA)* | `768k → 925k` (**+20.4%**, @ 13G) | — | — | — | `smoke` PASS (NPU on) |

## Against stock vLLM

Upstream vLLM `899a1689e2`, int8 KV, 1 request (batched: 16 sequences after 8k, total tok/s); stock → strix:

| model | prefill 2k | prefill 64k | decode 2k | decode 64k | batched 16 |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | 1,331 → 3,589 (2.70×) | 132 → 2,558 (19.3×) | 17.6 → 32.8 (1.86×) | 12.5 → 29.3 (2.35×) | 84 → 152 (1.82×) |
| Qwen3.6-35B-A3B FP8 | 341 → 3,541 (10.4×) | - | 4.4 → 47.2 (10.8×) | - | - |
| Qwen3.8-27B | 423 → 709 (1.67×) | 37.6 → 539 (14.3×) | 4.34 → 4.37 (1.01×) | 3.64 → 4.14 (1.14×) | 49 → 58 (1.17×) |
| Qwen3.8-27B FP8 | - | - | 0.57 → 7.70 (13.5×) | - | - |
| Qwen3.8-Flash-Next AWQ | 881 → 1,604 (1.82×) | 996 → 1,646 (1.65×) | 17.3 → 26.0 (1.51×) | 17.4 → 27.6 (1.58×) | 78 → 90 (1.16×) |
| LFM2.5-24B-A2B | 2,530 → 5,124 (2.02×) | 311 → 3,540 (11.4×) | 17.8 → 38.3 (2.15×) | 14.5 → 31.7 (2.18×) | 90 → 153 (1.71×) |
| Flint FP8 | 471 → 4,137 (8.78×) | 127 → 2,121 (16.7×) | 13.8 → 63.0 (4.58×) | 11.0 → 48.7 (4.44×) | - |
| gemma-4-26B-A4B | 890 → 3,877 (4.35×) | 75 → 2,336 (31.1×) | 20.3 → 25.9 (1.28×) | 7.1 → 23.5 (3.33×) | 74 → 175 (2.36×) |

- **Post-rebase `STRIX_DISABLE=all` parity (`c1a571ff80`, `eval_bos_and_speed.py`, 2k prefill / decode):**
  - `Qwen4-35B-A3B GSQ-W4A16`: prefill `1,268 → 1,817 tok/s` (`1.43×`), decode `29.68 → 50.02 tok/s` (`1.69×`), KLD `0.01729`.
  - `Agent-Venus-35B-A3B GSQ-W4A16`: prefill `1,279 → 2,633 tok/s` (`2.06×`), decode `29.68 → 50.06 tok/s` (`1.69×`), KLD `0.01992`.
  - `Agent-Venus-125B-A6B GSQ-W4A16`: prefill `648 → 1,038 tok/s` (`1.60×`), decode `17.64 → 22.72 tok/s` (`1.29×`), KLD `0.02403`.
  - `Qwen3.8-Flash-Next GSQ-W4A16`: prefill `633 → 1,279 tok/s` (`2.02×`), decode `17.91 → 28.32 tok/s` (`1.58×`), KLD `0.01874`.
  - `Flint v1.1 GSQ-W4A16`: prefill `1,345 → 2,874 tok/s` (`2.14×`), decode `42.69 → 50.93 tok/s` (`1.19×`).
- **Raon-1-mini** (`strix-vllm` image, `STRIX_DISABLE=all` baseline, bf16 KV): prefill `3.66–3.77×` (`1,138 → 4,291` at 8k, `898 → 3,305` at 32k), decode `2.52–2.68×` (`19.0 → 47.9` at 2k, `16.7 → 44.9` at 32k).
- **Muse-Glimmer-1.5-30B** (`STRIX_DISABLE=all` BF16 baseline): prefill `2k / 8k / 32k` `658 / 525 / 353 → 930 / 929 / 865 tok/s` (`1.41× / 1.77× / 2.45×`); decode `4.38 → 8.6 tok/s` (`1.96×` nospec `dense_w8`).
- **Nemotron-Labs-Cascade-3-30B-A3B** (`STRIX_DISABLE=all` baseline): 2k/32k prefill `2,943 / 917 → 4,223 / 4,683 tok/s` (`1.43× / 5.11×`), decode `32.1 / 29.7 → 43.0 / 42.1 tok/s` (`1.34× / 1.42×`).

## NPU prefill

Paired `STRIX_DISABLE=npu` vs auto-NPU on across all 45 active generation
recipes (10/10 NPU families auto-on; `profile_model.py`, `GPU_UTIL=0.80`, `0.75`
on 125B disk-PLE; logs in `profiles/v0.3.8/` &
`profiles/refresh-2026-12-27/npu_ab/`; [docker.md#npu-prefill](docker.md#npu-prefill),
[kernels.md#npu-prefill](kernels.md#npu-prefill)):

| model | 2k off → on (tok/s, TTFT Δ) | 8k off → on (tok/s, TTFT Δ) |
| --- | --- | --- |
| Qwen4-35B-A3B | 3,048 → 3,043 (+0.1%) | 3,633 → **3,952** (**-8.1%**) |
| Qwen4-35B-A3B FP8 | 3,631 → 3,599 (+0.9%) | 3,826 → **4,312** (**-11.3%**) |
| Qwen4-35B-A3B GSQ-W4A16 | 3,230 → 3,507 (-7.9%) | 3,571 → **4,195** (**-14.9%**) |
| Qwen4-35B-A3B Strix-Mix-H128 | 3,180 → 3,436 (-7.5%) | 3,505 → **4,256** (**-17.6%**) |
| Agent-Venus-35B-A3B GSQ-W4A16 | 3,240 → 3,501 (-7.4%) | 3,563 → **4,201** (**-15.2%**) |
| Agent-Venus-35B-A3B Strix-Mix-H128 | 3,165 → 3,454 (-8.3%) | 3,507 → **4,251** (**-17.5%**) |
| Agent-Venus-125B-A6B GSQ-W4A16 | 1,695 → 1,725 (-1.7%) | 1,887 → **2,158** (**-12.6%**) |
| Agent-Venus-125B-A6B Strix-Mix-H128 | 1,644 → 1,642 (+0.1%) | 1,838 → **2,131** (**-13.8%**) |
| ThinkingCap-Qwen4-35B-A3B GSQ-W4A16 | 3,293 → 3,593 (-8.4%) | 3,644 → **4,314** (**-15.5%**) |
| NemoChonk-Nano-95B | 2,424 → 2,695 (-10.1%) | 2,784 → **3,370** (**-17.4%**) |
| NemoChonk-Nano-95B Strix-W5 | 2,293 → 2,713 (-15.5%) | 2,741 → **3,366** (**-18.6%**) |
| Muse-Glimmer-1.5-30B | 808 → 976 (-17.2%) | 772 → **949** (**-18.6%**) |
| Muse-Glimmer-1.5-30B GSQ-W4A16 | 723 → 959 (-24.7%) | 689 → **982** (**-29.9%**) |
| Muse-Glimmer-1.5-30B Strix-W5 | 623 → 981 (-36.5%) | 692 → **1,044** (**-33.8%**) |
| gemma-4-26B-A4B | 4,112 → 4,348 (-5.4%) | 4,362 → **4,722** (**-7.6%**) |
| gemma-4-26B-A4B FP8 | 4,039 → 4,582 (-11.8%) | 4,165 → **4,554** (**-8.5%**) |
| gemma-4-26B-A4B GSQ-W4A16 | 3,631 → 4,096 (-11.3%) | 3,756 → **4,068** (**-7.7%**) |
| gemma-4-31B | 647 → 726 (-10.9%) | 610 → **687** (**-11.2%**) |
| gemma-4-31B FP8 | 558 → 693 (-19.5%) | 581 → **696** (**-16.5%**) |
| gemma-4-31B GSQ-W4A16 | 563 → 703 (-19.9%) | 553 → **716** (**-22.8%**) |
| gemma-4-31B Strix-Mix-H128 | 532 → 740 (-28.1%) | 571 → **758** (**-24.7%**) |
| Nemotron-3.5-Bolt-E4B (64k) | 4,321 → 4,623 (-6.5%) | 4,110 → **4,521** (**-9.1%**) |
| Nemotron-3.5-Bolt-E4B GSQ-W8 (64k) | 3,568 → 3,850 (-7.3%) | 3,507 → **4,137** (**-15.2%**) |
| Nemotron-Labs-Cascade-3-30B-A3B | 4,016 → 4,154 (-3.3%) | 4,816 → **5,491** (**-12.3%**) |
| Qwen3.6-35B-A3B | 4,055 → 3,984 (+1.8%) | 4,744 → **5,159** (**-8.0%**) |
| Qwen3.6-35B-A3B FP8 | 4,072 → 4,433 (-8.2%) | 4,501 → **5,539** (**-18.7%**) |
| Qwen3.6-35B-A3B GSQ-W4A16 | 3,901 → 4,231 (-7.8%) | 4,332 → **5,175** (**-16.3%**) |
| Qwen3.6-35B-A3B Strix-Mix-H128 | 3,857 → 4,223 (-8.7%) | 4,236 → **4,986** (**-15.0%**) |
| MiniCPM-V-4.7-35B FP8 | 4,339 → 4,654 (-6.8%) | 4,700 → **5,600** (**-16.1%**) |
| MiniCPM-V-4.7-35B GSQ-W4A16 | 3,779 → 4,339 (-12.9%) | 4,267 → **5,323** (**-19.8%**) |
| MiniCPM-V-4.7-35B Strix-Mix-H128 | 3,765 → 4,267 (-11.8%) | 4,182 → **5,337** (**-21.6%**) |
| Qwen3.8-Flash-Next GSQ-W4A16 | 1,662 → 1,684 (-1.3%) | 1,828 → **2,183** (**-16.3%**) |
| Qwen3.8-Flash-Next Strix-Mix-H128 | 1,638 → 1,680 (-2.5%) | 1,836 → **2,205** (**-16.7%**) |
| Qwen3.8-27B | 802 → 798 (+0.5%) | 774 → **868** (**-10.8%**) |
| Qwen3.8-27B FP8 | 680 → 856 (-20.5%) | 724 → **981** (**-26.2%**) |
| Qwen3.8-27B GSQ-W4A16 | 696 → 814 (-14.5%) | 692 → **976** (**-29.2%**) |
| Qwen3.8-27B Strix-W5-H128 | 637 → 825 (-22.8%) | 714 → **986** (**-27.5%**) |
| Qwen3.8-27B Strix-Mix-H128 | 649 → 822 (-21.0%) | 706 → **989** (**-28.6%**) |
| Raon-1-mini | 4,104 → 4,312 (-4.8%) | 4,154 → **4,469** (**-7.0%**) |
| Raon-1-mini GSQ-W4A16 | 3,638 → 4,032 (-9.8%) | 3,835 → **4,357** (**-12.0%**) |
| Inkling 2 Mini | 2,860 → 2,889 (-1.0%) | 2,777 → **2,919** (**-4.9%**) |
| LFM2.5-24B-A2B | 5,418 → 5,361 (+1.1%) | 6,660 → **6,810** (**-2.2%**) |
| LFM2.5-24B-A2B FP8 | 5,785 → 5,802 (-0.3%) | 6,095 → **6,628** (**-8.0%**) |
| LFM2.5-24B-A2B GSQ-W4A16 | 4,730 → 4,785 (-1.2%) | 5,344 → **5,697** (**-6.2%**) |
| Flint v1.1 GSQ-W4A16 | 4,039 → 4,339 (-6.9%) | 4,649 → **5,175** (**-10.2%**) |

- **Behavior & quality:** All 44 active generation recipes across all 10 NPU families speed up at 8k (`-2.2%` to **`-33.8%` TTFT**, led by `Muse-Glimmer-1.5 Strix-W5` `-33.8%` / `+51.0%`, `GSQ-W4A16` `-29.9%`, `Qwen3.8-27B FP8/GSQ/Strix-Mix/Strix-W5` `-26.2–29.2%`, `gemma-4-31B Strix-Mix/GSQ` `-22.8–24.7%`, `MiniCPM-V-4.7 Strix-Mix/GSQ` `-19.8–21.6%`, `Qwen3.6 FP8/GSQ/Strix-Mix` `-15.0–18.7%`, `NemoChonk-95B` `-17.4–18.6%`, `Qwen4 / Agent-Venus-35B Strix-Mix` `-17.5–17.6%`, `Flash-Next Strix-Mix` `-16.7%`, and `Agent-Venus-125B GSQ` `-12.6%`), running on the unified Multi-`K` (`512..3200`) single-context runtime with `0` hardware context switches, `5,580 B` fast-lean streams, and per-layer auto `shift`. Decode is untouched, `C16` saturations stay at `0`, and `kv_pressure.py` passes under preemption across every family.

## Accuracy

`kld_check.py` / `eval_bos_and_speed.py` (512-token wikitext tail vs stock or
BF16) and paired greedy `gsm8k.py` / `eval_gsm8k_offline.py` (`n = 250` unless
noted; McNemar `p > 0.05` everywhere):

| model | KLD mean (2k / 32k, or 2k BOS) | top-1 | GSM8K (ref → strix) |
| --- | --- | ---: | --- |
| Qwen4-35B-A3B (`0.78`, NPU) | 8k: 0.01654 (2k/32k: 0.0205 / 0.0130) | 94.4–95.1% | 245 → 243 |
| Qwen4-35B-A3B FP8 (`0.75`, NPU) | 8k: 0.01943 (vs bf16: 0.0240 / 0.0173) | 93.2–95.1% | 244 → 241 |
| Qwen4-35B-A3B GSQ-W4A16 (v4.5, NPU, int8 KV) | 2k/32k int8 vs bf16 KV: 0.01592 / 0.00961 (vs stock: 0.01729) | 94.5% vs stock | 243 → **245** (`p=0.625`) |
| Qwen4-35B-A3B Strix-Mix-H128 (NPU) | 2k vs bf16: 0.03570 (8k w4_lut16 parity: 0.00896) | 92.8% (96.4% parity) | 243 → **245** |
| Agent-Venus-35B-A3B GSQ-W4A16 (v4.5, NPU) | 2k vs stock: 0.01992 | 93.3% | 239 |
| Agent-Venus-35B-A3B Strix-Mix-H128 (NPU) | — | — | **243** |
| Agent-Venus-125B-A6B GSQ-W4A16 (v4.5, NPU) | 8k `moe_u8_w8a16` parity: 0.00596 (2k vs stock: 0.02403) | 97.2% (95.9% vs stock) | 242 |
| Agent-Venus-125B-A6B Strix-Mix-H128 (NPU) | 2k NPU vs GPU: 0.02279 | 95.5% | 242 → **245** (`p=0.250`) |
| ThinkingCap-Qwen4-35B-A3B GSQ-W4A16 (v4.5, NPU, int8 KV) | 2k/32k vs stock: 0.01743 / 0.01201 | 94.8–95.8% | 242 |
| NemoChonk-Nano-95B (vs bf16) | 0.00176 / 0.00177 (NPU: 0.00355 / 0.00190) | 98.0–98.3% | 244 |
| NemoChonk-Nano-95B Strix-W5 (vs bf16, NPU) | 0.00775 / 0.00699 | 96.4–96.6% | 244 → **245** (`p=1.0`) |
| Muse-Glimmer-1.5-30B (vs bf16, NPU, `DROP_BF16=1`) | 0.00188 / 0.00150 (`drop=1` vs `drop=0`) | 98.4–98.7% | 187 → **187** (`p=1.000`) |
| Muse-Glimmer-1.5-30B GSQ-W4A16 (vs bf16) | 2k: 0.03826 | 92.3% | 192 *(250-q offline)* |
| Muse-Glimmer-1.5-30B Strix-W5 (vs bf16, NPU) | 0.01527 / 0.01109 | 95.6–95.7% | 232 → **237** (`p=0.125`) |
| gemma-4-26B-A4B (int8 KV) | 0.265 / 0.185 (128k int8 KV: 0.20) | 85.3–90.1% | 247 → 247 |
| gemma-4-26B-A4B FP8 | 0.0000 / 0.17 | 90.6–100% | 242 |
| gemma-4-26B-A4B GSQ-W4A16 (v4.5, int8 KV) | 2k/32k int8 vs bf16 KV: 0.232 / 0.238 (vs stock: 0.14341) | 85.5–88.7% | 241 → **242** (`p=1.000`) |
| gemma-4-31B (`DROP_BF16=1` opt-in, int8 KV) | — | — | 248 → **248** (`p=1.000`, `0/0` diff) |
| gemma-4-31B GSQ-W4A16 (NPU, int8 KV) | 32k int8 vs bf16 KV: 0.12187 (2k vs bf16: 0.05162) | 88.4–96.1% | 248 |
| gemma-4-31B Strix-Mix-H128 (NPU, int8 KV) | 2k/32k/64k int8 vs bf16 KV: 0.137 / 0.132 / 0.093 | 89.4–92.4% | 247 → **248** (`p=1.000`) |
| Nemotron-3.5-Bolt-E4B | 0.00334 / 0.00166 | 98.0–99.0% | 232 |
| Nemotron-3.5-Bolt-E4B GSQ-W8 (vs bf16) | 2k: 0.00434 | 97.9% | 232 → 231 |
| Nemotron-Labs-Cascade-3-30B-A3B (NPU) | 0.01129 / 0.01467 (GPU: 0.00804 / 0.01039) | 95.0–96.0% | 223 → **225** (`p=0.774`) |
| Qwen3.6-35B-A3B | 0.0049 / 0.0038 (128k: 0.0027) | 97.0–97.9% | 1254 → 1249 (`n=1319`) |
| Qwen3.6-35B-A3B FP8 | 0.0080 / 0.0060 | 96.4–97.0% | 240 |
| Qwen3.6-35B-A3B GSQ-W4A16 (v4, vs bf16) | 2k: 0.01761 | 94.1% | 238 → 235 |
| Qwen3.6-35B-A3B Strix-Mix-H128 (NPU, vs bf16) | 2k: 0.01563 | 95.4% | 238 → **238** |
| MiniCPM-V-4.7-35B FP8 | 0.0052 / 0.0025 | 97.6–97.8% | 242 |
| MiniCPM-V-4.7-35B GSQ-W4A16 (v4, vs bf16) | 2k: 0.02305 | 95.1% | 242 → 242 |
| MiniCPM-V-4.7-35B Strix-Mix-H128 (NPU, vs bf16) | 2k: 0.02121 | 95.0% | 242 → **243** |
| Qwen3.8-Flash-Next GSQ-W4A16 (v4.5, NPU, int8 KV) | 2k/32k int8 vs bf16 KV: 0.01359 / 0.00823 (vs AWQ: 0.09671, PPL `-2.87%`) | 97.0% vs stock | 243 → **244** (`p=1.000`) |
| Qwen3.8-Flash-Next Strix-Mix-H128 (NPU) | 2k NPU vs GPU: 0.01816 (vs GSQ: 0.06502, PPL `-1.88%` GPU / `-4.19%` vs AWQ) | 96.7% NPU vs GPU | 244 → **240** (`p=0.125`) |
| Qwen3.8-27B | 0.0008 / 0.0036 | 99.0–99.3% | 237 → 235 |
| Qwen3.8-27B FP8 (NPU) | 8k NPU vs GPU: 0.00662 (int8 KV: 0.0033) | 97.2–97.7% | 238 |
| Qwen3.8-27B GSQ-W4A16 (vs bf16) | 2k: 0.02846 | 93.7% | 242 |
| Qwen3.8-27B Strix-W5-H128 (NPU, vs bf16) | 2k: 0.00628 | 97.0% | 237 |
| Qwen3.8-27B Strix-Mix-H128 (NPU, vs bf16) | 2k: 0.00939 | 96.1% | 239 |
| Raon-1-mini | 0.0090 / 0.10 (int8 KV 8k: 0.01649) | 90.4–96.8% | 239 → 236 (`n=1319`: 1230 → 1229) |
| Raon-1-mini GSQ-W4A16 (vs stock CT path) | 0.0073 / 0.0791 | 91.8–96.7% | 234 → **236** (`p=0.774`) |
| Inkling 2 Mini (NPU) | 2k/32k NPU vs GPU: 0.00287 / 0.00283 (int8 KV: 0.0027 / 0.0027) | 97.7–97.8% | 215 → 213 |
| LFM2.5-24B-A2B | 0.034 / 0.023 | 94.2–95.5% | 196 → 197 |
| LFM2.5-24B-A2B FP8 | 0.077 / 0.080 | 88.4–91.8% | 202 |
| LFM2.5-24B-A2B GSQ-W4A16 (v4.5) | 8k `moe_u8_w8a16` parity: 0.03050 (2k vs bf16: 0.06889) | 95.7% parity | 183 → 179 *(offline stripped)* |
| Flint v1.1 GSQ-W4A16 (v4.5, NPU) | 2k vs bf16: 0.19796 (stock: 0.21405, vs FP8: 1.4548) | 85.4% | 201 → **206** (`p=0.383`) |

- **Noise floors & FP8 arithmetic:** Qwen3.6 (`0.004–0.009` vs bf16 stock), Qwen3.8-27B (`0.0006` floor, `0.004–0.005` FP8 vs bf16), and Qwen4 (`0.0174 / 0.0119` run-to-run stock floor) sit at their baselines; keeping bf16 activations (`W8A16`) puts Strix FP8 closer to bf16 than stock on Qwen3.6, Qwen4 (`0.0240` vs `0.0290`), and LFM2.5 (`0.078` vs `0.092`).
- **Expected deltas:** gemma-4-26B-A4B is inherently sensitive to 1-ULP BF16 accumulation-order changes because outlier experts (`100+` output norm) sit on its top-8 MoE router boundary — even stock vLLM (`STRIX_DISABLE=all`, bf16 KV) diverges by `0.271` KLD between `enforce_eager` and `torch.compile`, and `0.338` vs HuggingFace BF16 eager (`libstrix` bf16 KV sits at `0.347` vs HF with identical wikitext top-1 accuracy `25.05%` and GSM8K `247/247`). Raon-1-mini stays within its 32k recurrence floor (`0.10`). Flint v1.1 GSQ-W4A16 v4.5 (`0.198–0.214` vs bf16, `7×` lower KLD than FP8's `1.455`) beats BF16 on paired GSM8K (`206/250` vs `201/250`, `p=0.383`).
- **Qwen4 4-suite gauntlet (`bench/container/gauntlet.py`):** Across HumanEval (164), IFEval (541), MATH-500 (500), and NIAH (15/15), `Strix-W8` (`150/164`, `433/541`, `338/500`, `15/15`), `Strix-Mixed16` (`150/164`, `424/541`, `340/500`, `15/15`), and `Strix-W4-G16` (`152/164`, `430/541`, `337/500`, `15/15`) all match bf16 (`151/164`, `426/541`, `343/500`, `15/15`) with every paired McNemar `p > 0.3`.

## Checkpoint notes

- **Disk-offloaded n-gram tables:** `Qwen3.8-Flash-Next` (`GSQ-W4A16` & `Strix-Mix-H128`), `Agent-Venus-125B` (47.7 GiB FP8 PLE table), and `Qwen4-35B-A3B` bf16 stream n-gram tables from disk; prefill/TTFT varies slightly with page cache residency.
- **`dense_w8` / `dense_w8_verify` & memory-saving opt-ins:** Default on across Qwen4 / Agent-Venus / Flash-Next, Qwen3.6, MiniCPM-V-4.7, gemma-4, Bolt-E4B, Cascade-3, LFM2.5, Flint, Inkling 2 Mini, Raon-1-mini, and NemoChonk-Nano. `glimmer-1.5-df2` enables load-time W8A16 (`STRIX_DENSE_W8_DROP_BF16=1`, `0.00150` 32k KLD, GSM8K `187/250` vs `187/250`, `-2.1–2.6%` 32k/64k TTFT) because Muse-Glimmer has no official FP8 checkpoint and barely fits KV in raw BF16 (pass `STRIX_DISABLE=dense_w8` for pure BF16; for quantized Muse-Glimmer, `glimmer-1.5-gsq-df2` and `glimmer-1.5-strix-w5-df2` are the primary choices). Other BF16 dense recipes stay pure BF16 by default and support `STRIX_ENABLE=dense_w8,dense_w8_verify STRIX_DENSE_W8_DROP_BF16=1` as an opt-in (`gemma-4-31b-df`: `35.9 GiB` wt / `47.8 GiB` KV, `23.4 / 75.5 / 105.7 tok/s`, GSM8K `248/250` vs `248/250` `p=1.000`; `qwen3.8-27b-df2`: `32.6 GiB` wt / `48.5 GiB` KV, `32.2 / 89.6 / 130.4 tok/s`). `STRIX_LM_HEAD_W8=w4rescore` + `STRIX_DRAFT_HEAD_W4=128` ship across quantized and DFlash/DSpark/assistant recipes; opt-in `w4w8rescore` (`STRIX_LM_HEAD_FREE_BF16=1`) reaches `0.01022` 8k KLD parity on `Qwen4-35B GSQ`.
- **NemoChonk-Nano-95B:** Ships `w4rescore` target head and `w2rescore` draft head with dynamic `MTP_SCHEDULE=[[1,4,2],[5,8,1]]`; `nemochonk-95b-strix-w5` bakes the GSQ-RCO `W5A16-G32 + W8A16` dense (`32k` KLD `0.00699`) and Depth-5 MTP directly into the standalone checkpoint.
- **Muse-Glimmer-1.5-30B:** `glimmer-1.5-gsq-df2` serves universal `W4A16-g32 + W8A16`; `glimmer-1.5-strix-w5-df2` serves the standalone baked `GSQ-RCO W5+W8` H128 checkpoint (`0.01527 / 0.01109` 2k/32k KLD).
- **Qwen4-35B-A3B, Agent-Venus, ThinkingCap (`thinkingcap-35b-gsq`) & Flash-Next:** Native `int8_per_token_head` QSA KV (`qsa_decode_i8` + `qsa_prepare_bf16`) lowers 32k KLD by `7–18%` vs `fp8` KV while matching or slightly improving decode latency; opt-in `k8v4_per_token_head` (`qsa_decode_k8v4`) adds `+18.1–20.4%` KV capacity at `0.01304` 32k KLD with flat decode to 131k (`55.5 → 53.1 tok/s`). Plain decode diverges slightly from prefill (`3.5–4.875` nats regret), so speculation is scored against prefill regret; `moe_decode` / `qsa_decode_i8` stay invariant across batch sizes.
- **Stock reference adjustments:** `Inkling 2 Mini` reference keeps `inkling2_moe_hip,inkling2_loop_hip`; per-channel FP8 / Inkling 2 Mini cannot run on upstream stock.
