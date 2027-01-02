# Changelog

## v0.3.8 (2027-01-02): Native adaptive verification across hybrid & `PIECEWISE` models, 10/10 auto-NPU families, register-only `LUT16` + `moe_u8_w8a16`, native `int8`/`k8v4` QSA & `TRITON_ATTN` KV, baked Depth-5 Agent-Venus MTP, `Flash-Next Strix-Mix` & `ThinkingCap`

Fork commit: `4ff4920c48` (branch `dev`, based on `2bb41ee495`).

### Highlights

- **Native per-request adaptive verification on hybrid GDN / ShortConv AND `PIECEWISE` breakable-graph models:** Extended varlen `query_start_loc` support across `gdn_recoverssm_verify_bf16`, `gdn_recoverssm_commit`, `gdn_decode_mtp_bf16`, `causal_conv1d_update_bf16`, `short_conv_bf16`, and `strix-vllm`'s `PIECEWISE` CUDA-graph runner — unlocking `enable_adaptive_verification: true` across **Qwen3.6-35B** (**`128.4 / 237.4 / 288.0 tok/s`**, `+6.2% / +6.0%`), **MiniCPM-V-4.7** (**`120.9 / 234.2 / 273.5`**), **Qwen3.8-27B** (`+9.4%` @ `n=8`), **LFM2.5-24B** (**`108.6 / 186.6 / 224.9`**, `+17.5% / +10.6%`), and disk-PLE **Qwen3.8-Flash-Next** (`K=7`: GSQ **`56.3 / 92.9 / 114.1`** `+8.5% / +8.4%`, Strix-Mix **`54.3 / 92.0 / 114.2`** `+2.8% / +6.3%`).
- **10/10 XDNA2 NPU families auto-enabled (48/49 recipes) + `STRIX_NPU_BUDGET_GB` + `STRIX_DENSE_W8_DROP_BF16=1`:** Added auto-on XDNA2 NPU prefill for **Inkling 2 Mini** (`1.19 GiB` pinned, `0` C16 saturations) and promoted **Flint v1.1** (`1.34 GiB` pinned, `-10.2%` 8k TTFT) to auto-on; wired `STRIX_NPU_BUDGET_GB` ROI site pruning and `STRIX_DENSE_W8_DROP_BF16=1` (`glimmer-1.5-df2` weights `75 → 39.6 GiB`, `+41 GiB` KV, 32k KLD `0.00150`, GSM8K `187/250` `p=1.000`; opt-in on `gemma-4-31b-df` `35.9 GiB` wt / `47.8 GiB` KV / `23.4 / 75.5 / 105.7 tok/s`, GSM8K `248/250` `p=1.000`, and `qwen3.8-27b-df2` `32.6 GiB` wt / `48.5 GiB` KV / `32.2 / 89.6 / 130.4 tok/s`).
- **Native `int8_per_token_head` QSA KV + opt-in asymmetric `k8v4_per_token_head` KV across `TRITON_ATTN` & QSA:** Added spill-free `qsa_decode_i8` (`7–18%` lower 32k KLD than `fp8` KV across Qwen4 / Agent-Venus / Flash-Next / ThinkingCap) and opt-in `k8v4_per_token_head` (int8 K + group-64 uint4 V via `kv_cache_write_k8v4`, `attn_decode_bf16`/`attn_prefill_bf16`/`attn_rows_q8`, and `qsa_decode_k8v4`), expanding KV token capacity by **`+24.7–28.7%`** on `TRITON_ATTN` (`+3.7–8.8%` 131k decode, GSM8K `p=1.0`) and **`+18.1–20.4%`** on QSA (`32k` KLD `0.01304`, flat `55.5 → 53.1 tok/s` to 131k).
- **Register-only `v_perm_b32` `LUT16` + native `moe_u8_w8a16` + `w2rescore` / `draft_moe=w4` MTP quantization:** Replaced `.rodata` LUT16 loads with register-only `v_perm_b32` nibble decoding + fused `T=1` `H128` (`Qwen3.6` `122.0 → 128.4`, `MiniCPM-V-4.7` `114.9 → 120.9`), added native HIP `moe_u8_w8a16` for promoted W8A16 MoE layers (`LFM2.5 GSQ` `88.1 → 108.6`), and wired `STRIX_DRAFT_HEAD_QUANT=w2rescore` + `STRIX_DRAFT_MOE_QUANT=w4` across all Qwen4 / Agent-Venus / ThinkingCap / NemoChonk MTP recipes (`-1.0–3.45 GiB` draft VRAM, `Qwen4-35B GSQ` `78.9 → 100.2 tok/s`).
- **Baked Depth-5 MTP on all 4 `Agent-Venus` checkpoints + new `Flash-Next Strix-Mix-H128` & `ThinkingCap-Qwen4-35B GSQ` recipes:** Distilled and baked Depth-5 MTP directly into all 4 `asf0/Agent-Venus-*` HF repos (`35B` up to **`91.0 / 162.2 / 201.2`**, `125B` up to **`48.6 / 81.0 / 96.4 tok/s`**), shipped standalone **`asf0/Qwen3.8-Flash-Next-Strix-Mix-H128`**, and onboarded **`ThinkingCap-Qwen4-35B-A3B-GSQ-W4A16`** (**`96.5 / 177.6 / 219.7 tok/s`**, 32k KLD `0.01201`).

### Performance & Efficiency

Before (`v0.3.7`) vs. After (`v0.3.8`, `GPU_UTIL=0.80`, shipped defaults; full tables in [docs/performance.md](docs/performance.md) & [docs/docker.md](docs/docker.md)):

| Model | `v0.3.7` Served (`1 / 4 / 8`) | `v0.3.8` Served (`1 / 4 / 8`) | Gain (`n=1 / n=8`) | Key Driver |
| --- | ---: | ---: | ---: | --- |
| **Qwen4-35B-A3B GSQ-W4A16** | `78.9 / 147.4 / 190.7` | **`100.2 / 183.7 / 214.8`** | **`+27.0% / +12.6%`** | `w2rescore` + `draft_moe=w4` + `qsa_decode_i8` |
| **Qwen4-35B-A3B Strix-Mix-H128** | `85.4 / 159.9 / 199.9` | **`95.2 / 174.3 / 218.4`** | **`+11.5% / +9.3%`** | `v_perm_b32` `LUT16` + `w2rescore` + `draft_moe=w4` |
| **Agent-Venus-35B-A3B GSQ-W4A16** | `75.9 / 143.3 / 188.5` *(Mix)* | **`91.0 / 162.2 / 201.2`** | **`+19.9% / +6.7%`** | Baked Depth-5 MTP + `w2rescore` + `draft_moe=w4` |
| **Agent-Venus-125B-A6B Strix-Mix** | `39.8 / 71.3 / 85.0` | **`46.1 / 76.7 / 92.4`** | **`+15.8% / +8.7%`** | Baked Depth-5 MTP + `draft_moe=w4` (`12G` KV) |
| **Qwen3.6-35B-A3B Strix-Mix-H128** | `122.0 / 212.1 / 254.1` | **`128.4 / 237.4 / 288.0`** | **`+5.2% / +13.3%`** | Varlen GDN adaptive verify + `v_perm_b32` `LUT16` |
| **MiniCPM-V-4.7-35B Strix-Mix** | `114.9 / 209.5 / 244.7` | **`120.9 / 234.2 / 273.5`** | **`+5.2% / +11.8%`** | Varlen GDN adaptive verify + `v_perm_b32` `LUT16` |
| **LFM2.5-24B-A2B GSQ-W4A16** | `88.1 / 152.2 / 223.1` *(FP8)* | **`108.6 / 186.6 / 224.9`** | **`+23.3% / +0.8%`** | Native `moe_u8_w8a16` + ShortConv adaptive verify |
| **gemma-4-26B-A4B GSQ-W4A16** | `93.0 / 207.6 / 285.5` | **`96.0 / 219.9 / 325.3`** | **`+3.2% / +13.9%`** | `int8` KV + `gqa4` HIP attn + suffix cascade |
| **Qwen3.8-Flash-Next GSQ-W4A16** | `51.9 / 87.7 / 105.3` | **`56.3 / 92.9 / 114.1`** | **`+8.5% / +8.4%`** | `PIECEWISE` adaptive `K=7` + 5-bank NPU |
| **Qwen3.8-27B Strix-Mix-H128** | `40.8 / 113.3 / 129.6` | **`40.5 / 113.1 / 143.8`** | **`-0.7% / +11.0%`** | Varlen GDN adaptive verify |
| **NemoChonk-Nano-95B Strix-W5** | `57.4 / 112.4 / 138.6` | **`59.6 / 111.9 / 152.4`** | **`+3.8% / +10.0%`** | `MTP_SCHEDULE` + `w2rescore` draft head |
| **Muse-Glimmer-1.5-30B (`df2`)** | `75 GiB` wt / `~8 GiB` KV | **`39.6 GiB` wt / `45.4 GiB` KV** | **`5.6×` KV** | `STRIX_DENSE_W8_DROP_BF16=1` (`0.00150` KLD) |

### New Models & Recipes

- [flashnext-strix-mix-df2.yaml](docker/recipes/flashnext-strix-mix-df2.yaml) (`asf0/Qwen3.8-Flash-Next-Strix-Mix-H128`: 45L `LUT16-g32+H128` + 3L `INT8+H128` + 192 `W8-g32+H128` baked overlay, disk FP8 PLE, DFlash2 adaptive `K=7`, `54.3 / 92.0 / 114.2 tok/s`).
- [thinkingcap-35b-gsq.yaml](docker/recipes/thinkingcap-35b-gsq.yaml) (`asf0/ThinkingCap-Qwen4-35B-A3B-GSQ-W4A16`: universal v4.5 + baked Depth-5 MTP `[[1,4,3],[5,8,2]]`, `96.5 / 177.6 / 219.7 tok/s`, 32k KLD `0.01201`, GSM8K `242/250`).

### Features

- **Opt-in asymmetric `k8v4_per_token_head` KV (`TRITON_ATTN` + QSA):** Set `KV_CACHE_DTYPE=k8v4_per_token_head` for `+24.7–28.7%` KV tokens on `TRITON_ATTN` and `+18.1–20.4%` on QSA (`Qwen4`, `Agent-Venus`, `Flash-Next`, `ThinkingCap`).
- **Opt-in `STRIX_LM_HEAD_W8=w4w8rescore` (`STRIX_LM_HEAD_FREE_BF16=1`):** Frees the target BF16 LM head while keeping DFlash2 & MTP `draft_head` zero-copy compatible (`0.01022` 8k KLD parity).
- **Opt-in `STRIX_DENSE_W8_DROP_BF16=1` & `STRIX_NPU_BUDGET_GB`:** Load-time BF16 dense weight freeing (default on `glimmer-1.5-df2`, opt-in on `gemma-4-31b-df` and `qwen3.8-27b-df2`) and deterministic ROI pruning of NPU pinned SHMEM.
- **Opt-in `STRIX_ENABLE=hybrid_adaptive` (`python/strix_vllm/hybrid_adaptive.py`):** Batch-uniform adaptive speculative width controller for hybrid models with zero-host-sync timing.

### Bug Fixes

- Fixed `STRIX_DENSE_W8_DROP_BF16=1` on `Qwen3.8-27B` BF16 + BF16 DFlash2: guarded empty `(0, 0)` dropped placeholders in `qwen3_5/npu.py:_assemble_layer()` and `qwen3_dflash.py:_reads_raw_weights()`.
- Fixed `PIECEWISE` adaptive verification step-cost profiling (`cudagraph_utils.py:captured_token_counts()` fallback to `_capture_descs[PIECEWISE]`).
- Fixed `lm_head_w8.py` logging to report `MB bf16 released` when `w4w8rescore` replaces `lm_head.weight` and freed CUDA memory is cached by the allocator.
- Fixed `kv_cache_write_k8v4.hip` host `.is_cuda()` guard check and UMA `torch.cuda.empty_cache()` between eager `tail_sizes` in `profile_adaptive_verification`.

<details>
<summary>Technical & kernel details</summary>

- **QSA `int8` & `k8v4` KV (`csrc/attn/{qsa_decode_i8,qsa_decode_k8v4,qsa_prepare_bf16,qsa_kv_to_f16,qsa_union_bf16}.hip`, `python/strix_vllm/models/qwen4/exp.py`, `strix-vllm/vllm/models/qwen4_exp/amd/qsa.py`):** Wave32 FP16-WMMA 0-spill sparse paged decode kernels (`qsa_decode_i8`, `qsa_decode_k8v4` with 404 B packed `D=256` rows and exact fp16 FMA `q*s+z`), `kK8V4Pth=4` prepare/scatter (`store_v_u4_g64`), and `qsa_kv_k8v4_to_f16` / `qsa_union_bf16` prefill support.
- **`TRITON_ATTN` `k8v4` & GQA-4 (`csrc/attn/{kv_cache_write_k8v4,attn_decode_bf16,attn_prefill_bf16,attn_rows_q8}.hip`, `python/strix_vllm/attn.py`):** Asymmetric int8-K + group-64 uint4-V KV cache writes and decode/prefill/rows attention paths, plus native GQA-4 `(128/256/512, 4)` Gemma-4 attention kernels.
- **Varlen hybrid & `PIECEWISE` adaptive verification (`csrc/gdn/{gdn_recoverssm_verify_bf16,gdn_recoverssm_commit,gdn_decode_mtp_bf16,causal_conv1d_update_bf16}.hip`, `csrc/conv/short_conv_bf16.hip`, `strix-vllm/vllm/{config/vllm,v1/attention/backends/{gdn,mamba,short_conv}_attn,v1/worker/gpu/{cudagraph_utils,model_runner,spec_decode/adaptive_verification}}.py`):** Added per-request `query_start_loc` support across GDN/ShortConv verify, commit, and conv kernels plus `PIECEWISE` adaptive graph capture/replay.
- **MoE & LUT16 (`csrc/moe/{w4_lut16.h,moe_decode.hip,moe_gemm_w4a16.hip,moe_gemm_w8a16.hip}`, `csrc/dispatch/moe_bf16_wna16.cpp`, `python/strix_vllm/moe_wna16.py`):** Register-only `v_perm_b32` `decode_lut16_offset_x8`, fused `T=1` `w4_lut16_h128` decode, and native HIP `moe_u8_w8a16` (`moe_decode` + V2 live-row-skipping `moe_gemm_u8_w8a16`).
- **NPU (`python/strix_vllm/models/{inkling2,flint,gemma4,qwen3_5,qwen4,lfm2,mistral5,cascade}/npu*.py`, `python/strix_vllm/npu.py`):** Auto-on `inkling2/npu.py` (5-bucket zero-pad, `1.19 GiB` pinned) and `flint/npu.py`, `STRIX_NPU_BUDGET_GB` greedy ROI pruning, `dense_w8_dropped_params` dequant audit across all NPU plugins, and 5-bank `shared_down` on `Flash-Next` / `Agent-Venus-125B`.

</details>

## v0.3.7 (2026-12-31): Multi-K XDNA2 NPU across 9 families, dynamic speculation defaults, GSQ-RCO v4.5 & Strix-Mix-H128 fleet, Cascade-3, `strix_ablate_v2`, upstream vLLM sync

Fork commit: `c1a571ff80` (branch `dev`, rebased 390 commits past `v0.3.6` onto upstream vLLM `cfafcf1416`).

### Highlights

- **Multi-`K` (`512..3200`) single-context XDNA2 NPU prefill across 9 model families (41 auto-on + 1 opt-in recipes):** Unified the AIE2P chain-GEMM core ELFs and C++ runtime onto one shared all-zero PDI context (`0` hardware context switches across mixed `K`), adding per-layer auto `shift`, `3.45×` smaller fast-lean streams (`last_k_` tracking), zero-padding elimination, async `K=512` `shared_down`, runtime Walsh-Hadamard rotation (`1.2–3.5×` lower pure NPU KLD with `0` C16 saturations), and `~8 GiB` glibc heap trimming. Expanded NPU coverage to **LFM2.5**, **Gemma-4-26B/31B**, **Nemotron-3.5-Bolt-E4B**, **Nemotron-Labs-Cascade-3**, **Qwen3.6 / MiniCPM-V-4.7** (`banks3`), **Qwen3.8-27B** (4-site dense MLP), **Qwen3.8-Flash-Next** (4-bank 3-chunk), and opt-in **Flint v1.1** — cutting 8k prompt TTFT by **2.0–33.8%** (up to **`+51%`** prefill throughput) across all 42 NPU recipes at `0%` decode overhead.
- **Dynamic speculation defaults wired across 25 recipes + zero-sync HIP GPU suffix cascade:** Per-family A/B sweeps wired the fastest concurrency-aware speculation policy into every recipe (`MTP_SCHEDULE` on `qwen4-35b*`, `num_speculative_tokens_per_batch_size` on `qwen3.6-35b*` & `minicpm-4.7-35b*`, `enable_adaptive_verification` on `gemma-4-31b*` & `glimmer-1.5*` for **`+15.0–21.6%`** at `n=8`, and `STRIX_SUFFIX_CASCADE` on `gemma-4-26b*` & `flint-1.1-gsq-df2` for **`+4.4–11.9%`** at `n=8`, up to **`294.1 tok/s`**), alongside new 16-token `gdn_decode_mtp_bf16` verify and universal `STRIX_DRAFT_HEAD_QUANT` / `STRIX_DRAFT_MOE_QUANT` MTP controls.
- **Universal GSQ-RCO v4.5 & Strix-Mix-H128 fleet + Cascade-3 onboarding (47-recipe roster):** Added full native gfx1151 HIP + XDNA2 NPU support for **Nemotron-Labs-Cascade-3-30B-A3B** (`5.16×` 32k prefill vs. stock), lossless `w8a16_dequant` + hipBLASLt prefill, `K=1536` / `K=2560` / `K=640` `moe_w4a16_decode` (including `w4_lut16` 125B MoE decode), zero-spill fused `hadamard128=True` norms/activations, and verified universal `GSQ-W4A16` / `GSQ-W8` and Strix Halo–exclusive `Strix-Mix-H128` / `Strix-W5-H128` recipes across all active families (`44/44` intact `smoke.py` PASS, paired GSM8K `p > 0.05` vs. BF16/ref).
- **`strix_ablate_v2` multi-rank (`K=1..4`) dual-hook runtime abliteration:** Added zero-spill wave32 `proj_ablate_multi_bf16` (orthonormal basis `K ∈ 1..4`, per-direction alphas, exact Pythagorean norm preservation, CUDA-graph capture safe) with `post_attn`, `post_layer`, and `post_attn_and_post_layer` hooks across both GPU and XDNA2 NPU paths on Qwen4 and Mistral-5 / NemoChonk (`100%` backward-compatible with `strix_ablate_v1`).
- **Spill-free QSA prefill, NemoChonk prefill speedups, leaner release binaries, & upstream vLLM sync (`c1a571ff80`):** Streaming K-pairs in `qsa_rows_attn_bf16` eliminates all 13–15 VGPR spills (bit-identical, **`-4.3–4.8%`** cached/batched QSA prefill); balanced `gdp_chunk_u3` (`-21.5%` scan) + direct `fp16` `sparse_mqa_fp8` + NPU `o_proj` speed up NemoChonk prefill; `STRIX_W8S_LEGACY=0` trims `~20 MiB` of legacy `.hip_fatbin` from release images; and `strix-vllm` syncs 390 commits including `raon1_mini` CT W4A16/W8A16, adaptive verification, and `muse_glimmer.common.model`.

### Performance & Efficiency

Post-rebase fleet highlights (`strix-vllm` `c1a571ff80`, `GPU_UTIL=0.80`, shipped dynamic speculation + auto-NPU on; full 43-recipe speed, 42-recipe NPU, and accuracy tables in [docs/performance.md](docs/performance.md)):

| Model | Served decode w/ draft (`n = 1 / 4 / 8`) | Prefill `2k / 32k / 64k` (`tok/s`) | 8k NPU TTFT (`off → on`) | Accuracy (KLD vs. ref / GSM8K `n=250`) |
| --- | ---: | ---: | ---: | --- |
| **Qwen3.6-35B-A3B Strix-Mix-H128** | **122.0 / 212.1 / 254.1** | `4,240 / 4,002 / 2,966` | `1.972 → 1.540 s` (**`-21.9%`**) | — |
| **MiniCPM-V-4.7-35B Strix-Mix-H128** | **114.9 / 209.5 / 244.7** | `4,258 / 4,030 / 2,972` | `1.981 → 1.552 s` (**`-21.7%`**) | — |
| **Qwen3.6-35B-A3B GSQ-W4A16** | **107.9 / 197.9 / 244.5** | `4,284 / 4,035 / 2,954` | `1.946 → 1.546 s` (**`-20.6%`**) | `0.04754` vs. BF16 (stock parity) |
| **gemma-4-26B-A4B GSQ-W4A16** | **93.0 / 207.6 / 285.5** | `4,055 / 3,188 / 2,473` | `2.337 → 2.138 s` (**`-8.5%`**) | `0.0684` vs. BF16 |
| **gemma-4-26B-A4B FP8** | **92.4 / 199.0 / 294.1** | `4,592 / 3,484 / 2,667` | `2.238 → 2.025 s` (**`-9.5%`**) | — |
| **Qwen4-35B-A3B Strix-Mix-H128** | **85.4 / 159.9 / 199.9** | `3,454 / 4,074 / 3,774` | `2.339 → 1.954 s` (**`-16.5%`**) | `0.03556` NPU vs. `0.03695` GPU |
| **Qwen4-35B-A3B GSQ-W4A16** | **78.9 / 147.4 / 190.7** | `3,501 / 4,026 / 3,731` | `2.345 → 1.969 s` (**`-16.0%`**) | `0.04215` vs. BF16; **245/250** (`p=0.625`) |
| **Raon-1-mini GSQ-W4A16** | **82.5 / 161.6 / 199.4** | `4,000 / 3,318 / 2,500` | `2.078 → 1.976 s` (**`-4.9%`**) | `0.00725` pure NPU (`had=1`) |
| **LFM2.5-24B-A2B FP8** | **88.1 / 152.2 / 223.1** | `5,785 / 5,363 / 4,240` | `1.375 → 1.295 s` (**`-5.8%`**) | `0.03120` 8k NPU KLD (`PPL -0.49%`) |
| **Agent-Venus-35B-A3B Strix-Mix-H128** | **75.9 / 143.3 / 188.5** | `3,430 / 4,040 / 3,710` | `2.330 → 1.958 s` (**`-16.0%`**) | — |
| **NemoChonk-Nano-95B Strix-W5** | **57.4 / 112.4 / 138.6** | `2,749 / 3,225 / 3,054` | `2.658 → 2.419 s` (**`-9.0%`**) | `0.00644` 32k KLD |
| **Flint v1.1 GSQ-W4A16** *(opt-in NPU)* | **54.3 / 121.3 / 181.7** | `4,039 / 3,455 / 2,502` | `1.699 → 1.585 s` (**`-6.7%`**) | `0.19796` vs. BF16; **206/250** (`p=0.383`) |
| **Qwen3.8-Flash-Next GSQ-W4A16** | **51.9 / 87.7 / 105.3** | `1,705 / 2,051 / 1,974` | `5.041 → 3.841 s` (**`-23.8%`**) | `0.09671` vs. AWQ; **244/250** (`p=1.000`) |
| **Agent-Venus-125B-A6B Strix-Mix-H128** | **39.8 / 71.3 / 85.0** | `1,578 / 1,887 / 1,799` | `5.327 → 4.027 s` (**`-24.4%`**) | `0.02279` NPU vs. GPU; **245/250** (`p=0.250`) |
| **Qwen3.8-27B GSQ-W4A16** | **45.1 / 121.0 / 146.9** | `810 / 803 / 685` | `11.127 → 8.310 s` (**`-25.3%`**) | `0.00144` vs. stock |
| **Qwen3.8-27B Strix-Mix-H128** | **40.8 / 113.3 / 129.6** | `839 / 817 / 695` | `10.909 → 8.079 s` (**`-25.9%`**) | `0.00939` NPU vs. GPU |
| **Muse-Glimmer-1.5-30B GSQ-W4A16** | **35.8 / 97.8 / 143.4** | `961 / 907 / 830` | `11.797 → 8.151 s` (**`-30.9%`**) | — |
| **gemma-4-31B GSQ-W4A16** | **33.6 / 104.0 / 147.4** | `701 / 597 / 492` | `15.568 → 10.677 s` (**`-31.4%`**) | `0.05162` NPU KLD |
| **gemma-4-31B Strix-Mix-H128** | **31.3 / 91.7 / 135.4** | `744 / 628 / 514` | `15.557 → 10.303 s` (**`-33.8%`**) | `0.13577` NPU KLD |
| **Nemotron-Labs-Cascade-3-30B-A3B** *(no draft)* | `41.6 / 67.6 / 82.1` | `4,223 / 4,683 / 3,805` | `1.970 → 1.716 s` (**`-12.9%`**) | `0.01129 / 0.01467` 2k/32k KLD (`5.16×` stock) |

Dynamic speculation A/B winners wired into recipes (`spec_speed.py`, `n=1 / 4 / 8` tok/s, `spec_equiv` PASS):

| Family | Static Baseline (`n = 1 / 4 / 8`) | Wired Dynamic Default (`n = 1 / 4 / 8`) | `n = 8` Gain |
| --- | ---: | ---: | ---: |
| **gemma-4-31B** (`enable_adaptive_verification`) | `31.0 / 85.4 / 112.1` | **`30.7 / 91.6 / 136.3`** | **`+21.6%`** |
| **Muse-Glimmer-1.5** (`enable_adaptive_verification`) | `27.7 / 78.6 / 102.7` | **`27.6 / 83.2 / 118.1`** | **`+15.0%`** |
| **Flint v1.1** (`STRIX_SUFFIX_CASCADE=e4/1/3`, `K=7`) | `55.6 / 119.3 / 162.8` | **`54.3 / 121.3 / 181.7`** | **`+11.9%`** |
| **gemma-4-26B** (`STRIX_SUFFIX_CASCADE=e4/1/4`, `K=7`) | `94.0 / 206.3 / 287.2` | **`95.2 / 212.5 / 299.7`** | **`+4.4%`** |
| **Qwen3.6-35B** (`[[1,2,7],[3,4,5],[5,8,3]]`) | `109.7 / 192.6 / 225.7` | **`110.9 / 202.3 / 241.0`** | **`+6.8%`** |
| **MiniCPM-V-4.7** (`[[1,2,5],[3,8,3]]`, `K=5`) | `97.9 / 172.0 / 210.0` | **`98.1 / 179.9 / 222.0`** | **`+5.7%`** |
| **Qwen4-35B** (`MTP=3`, `MTP_SCHEDULE=[[1,4,3],[5,8,2]]`) | `84.4 / 161.4 / 191.5` | **`85.4 / 159.9 / 199.9`** | **`+4.4%`** |

Bit-identical `qsa_rows_attn_bf16` K-pair streaming (paired end-to-end medians, `0` invalid cells, all 95% CIs exclude 0):

| Model (`G`) | Workload | Before | After | Delta (95% CI) |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B (`G=8`)** | Cached append `64k + 2k` / `112k + 2k` | `0.9776 s` / `1.5461 s` | **`0.9357 s` / `1.4777 s`** | **-4.37%** / **-4.38%** |
| **Qwen4-35B-A3B (`G=8`)** | Batched prefill `4×4096` / `4×8192` | `5.1738 s` / `10.7199 s` | **`4.9477 s` / `10.2155 s`** | **-4.30%** / **-4.82%** |
| **Qwen4-35B-A3B (`G=8`)** | Cold prefill `64k` / `112k` | `20.8511 s` / `39.8891 s` | **`20.5820 s` / `38.6519 s`** | **-1.30%** / **-3.10%** |
| **Qwen3.8-Flash-Next (`G=12`)** | Cached `64k + 2k` / `4×4096` / cold `64k` | `2.2096 s` / `10.7402 s` / `44.6696 s` | **`2.1564 s` / `10.4988 s` / `44.2241 s`** | **-2.35%** / **-2.22%** / **-1.03%** |

### New Models & Recipes

Expanded the compose roster to **47 recipes** (44 active verified in `smoke.py` + 3 archived local-shard recipes, full memory/KV table in [docs/docker.md](docs/docker.md)):

- **New architectures & bases:**
  - [cascade-3-30b.yaml](docker/recipes/cascade-3-30b.yaml) (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`, full native HIP Mamba2 SSD + ReLU² MoE + `rht2_bf16` XDNA2 NPU prefill)
  - [flint-1.1-gsq-df2.yaml](docker/recipes/flint-1.1-gsq-df2.yaml) (`Flint v1.1` GSQ-RCO v4.5 W4A16 + DFlash2 + `STRIX_SUFFIX_CASCADE=e4/1/3`, opt-in NPU)
  - [agent-venus-35b-gsq.yaml](docker/recipes/agent-venus-35b-gsq.yaml), [agent-venus-35b-strix-mix.yaml](docker/recipes/agent-venus-35b-strix-mix.yaml), [agent-venus-125b-gsq.yaml](docker/recipes/agent-venus-125b-gsq.yaml), [agent-venus-125b-strix-mix.yaml](docker/recipes/agent-venus-125b-strix-mix.yaml) (Agent-Venus 35B-A3B & 125B-A6B disk-PLE MoEs, universal GSQ-W4A16 & Strix-Mix-H128)
- **Universal stock-vLLM GSQ-RCO v4 / v4.5 recipes (`-gsq`, `-gsq-w8`):** [qwen4-35b-gsq.yaml](docker/recipes/qwen4-35b-gsq.yaml), [glimmer-1.5-gsq-df2.yaml](docker/recipes/glimmer-1.5-gsq-df2.yaml), [gemma-4-26b-gsq.yaml](docker/recipes/gemma-4-26b-gsq.yaml), [gemma-4-31b-gsq-df.yaml](docker/recipes/gemma-4-31b-gsq-df.yaml), [bolt-e4b-gsq-w8.yaml](docker/recipes/bolt-e4b-gsq-w8.yaml), [qwen3.6-35b-gsq-df2.yaml](docker/recipes/qwen3.6-35b-gsq-df2.yaml), [minicpm-4.7-35b-gsq-ds.yaml](docker/recipes/minicpm-4.7-35b-gsq-ds.yaml), [flashnext-gsq-df2.yaml](docker/recipes/flashnext-gsq-df2.yaml), [qwen3.8-27b-gsq-df2.yaml](docker/recipes/qwen3.8-27b-gsq-df2.yaml), [raon-1-mini-gsq-df2.yaml](docker/recipes/raon-1-mini-gsq-df2.yaml), [lfm2.5-24b-gsq-ds.yaml](docker/recipes/lfm2.5-24b-gsq-ds.yaml).
- **Strix Halo–exclusive Hadamard-128 & W5 recipes (`-strix-mix`, `-strix-w5`):** [qwen4-35b-strix-mix.yaml](docker/recipes/qwen4-35b-strix-mix.yaml), [nemochonk-95b-strix-w5.yaml](docker/recipes/nemochonk-95b-strix-w5.yaml), [glimmer-1.5-strix-w5-df2.yaml](docker/recipes/glimmer-1.5-strix-w5-df2.yaml), [gemma-4-31b-strix-mix-df.yaml](docker/recipes/gemma-4-31b-strix-mix-df.yaml), [qwen3.6-35b-strix-mix-df2.yaml](docker/recipes/qwen3.6-35b-strix-mix-df2.yaml), [minicpm-4.7-35b-strix-mix-ds.yaml](docker/recipes/minicpm-4.7-35b-strix-mix-ds.yaml), [qwen3.8-27b-strix-mix-df2.yaml](docker/recipes/qwen3.8-27b-strix-mix-df2.yaml), [qwen3.8-27b-strix-w5-df2.yaml](docker/recipes/qwen3.8-27b-strix-w5-df2.yaml).

### Features

- **`strix_ablate_v2` multi-rank & dual-hook runtime abliteration:** Extended `STRIX_ABLITERATION_OVERLAY` to `strix_ablate_v2` (`K ∈ 1..4` orthonormal basis via `proj_ablate_multi_bf16`, per-direction `alphas <= 1.5`, `hook_point ∈ {post_layer, post_attn, post_attn_and_post_layer}`), wiring `post_attn` + `post_layer` across GPU and NPU paths on Qwen4 (`mlp_hyper_connection.combine_and_mix`) and Mistral-5 / NemoChonk (`ops.py` + `npu.py`).
- **Dynamic speculation & GPU suffix cascade:** Added `MTP_SCHEDULE` support in `docker/entrypoint.sh` / `common.yaml`, zero-host-sync `STRIX_SUFFIX_CASCADE` HIP GPU suffix→neural cascade (`7–11 µs/step` up to 131k, tail-extension hybrid `e4/1/K` with dynamic-width `K_neural ↔ W` FULL CUDA graphs), 16-token `gdn_decode_mtp_bf16` verify, and universal MTP `STRIX_DRAFT_HEAD_VOCAB` / `STRIX_DRAFT_HEAD_QUANT` (`w4|w4rescore|w8|w2|w2rescore|bf16`) and opt-in `STRIX_DRAFT_MOE_QUANT=w4|w8`.
- **Overlays, prefetch, & quantization tooling:** Added baked `strix_overlay.safetensors` auto-loading & prefetch (`overlay_io.py`, `prefetch.py`), Cascade overlay (`models/cascade/overlay.py`), VLM shard deferral, opt-in grouped-MoE NPU co-execution (`STRIX_ENABLE=npu_moe`), `STRIX_W8S_LEGACY=0` lean release builds, and GSQ-RCO v4 quantization/baking scripts (`bench/model/colab_*_gsq_rco.py`, `bake_strix_overlays.py`, `upgrade_dense_local.py`).
- **Benchmarking (`bench/model/hot_ab.py` & `docs/hot-ab.md`):** Added cached-context mode (`--serve --prefix-caching`, `--append-tokens`, `--cached-decode`, `--shared-prefix`, KV capacity checks, hash-tracked LRU eviction recovery), per-kernel AMDHSA VGPR/spill diffs (`hip_notes.py`), live dispatch env-knob sweeper (`strix_env.py`), speculative `draft_step_ms`, `hwmon` drift telemetry, and host memory guards.

### Bug Fixes

- **125B `Qwen4Exp` `w4_lut16` MoE decode (`csrc/moe/moe_decode.hip`):** Added `K=2560/640` (`KU=80/20`) `w4_lut16` streaming decode dispatch, unblocking `Agent-Venus-125B-A6B-Strix-Mix-H128` (`+24%` decode vs. GSQ) and `Qwen3.8-Flash-Next-Strix-Mix-H128`.
- **~8 GiB glibc heap retention after XDNA2 NPU panel packing (`csrc/npu/runtime.cpp`, `python/strix_vllm/npu.py`):** Explicitly freed `Builder::layers()` / `SubmitterSetup::layers` and called `malloc_trim(0)` + `torch.cuda.empty_cache()` after SHMEM transfer (`EngineCore` `AnonPages` drops `17 GiB → 6 GiB` on `gemma-4-31b-strix-mix-df`, keeping `MemAvailable >= 12 GiB` at `GPU_UTIL=0.80`).
- **Multi-stream caching-allocator race in Mistral 5 NPU prefill (`mistral5/npu.py`):** Allocated NPU epilogue outputs on `side_stream` with `record_stream(cur)`, eliminating intermittent 2k KLD drift and 32k NaNs (`0.00644` 32k KLD, `12/12` `kv_pressure.py` PASS).
- **NPU runtime & lifecycle hardening:** Reset `last_k_` after `>= 500 ms` `amdxdna` idle-suspend gaps, validated `kick` input widths, exposed `rt.diag_active()` so `STRIX_NPU_DIAG` no longer permanently disables fused epilogues, fixed `shared_down.record_stream(side)` and per-chunk rotation slicing, ensured `profile_run` runs at full `max_num_batched_tokens` to prevent locked `FusedMoE` workspace crashes, fixed `muse_glimmer.common.model` import path after upstream rebase, fixed `mistral5` `post_attn` abliteration import & multi-rank registry order, fixed `moe_wna16._act_quant_i8` split-module binding, and fixed `hot_ab` cached prefix LRU tracking & Mamba `align`-mode prefix lengths.

### Trade-offs & Breaking Changes

- **Standardized compose recipe naming across all 47 recipes:** Adopted concise family names (dropping `-aXb` active-param tags), short drafter suffixes (`-df2` = DFlash2, `-df` = DFlash, `-ds` = DSpark), `-gsq` / `-gsq-w8` for universal stock-vLLM GSQ-RCO v4/v4.5 checkpoints, and `-strix-w4` / `-strix-w8` / `-strix-mix` / `-strix-w5` for Strix Halo–exclusive custom quants and overlays (e.g., `qwen4-35b-strix-mix.yaml`, `nemochonk-95b-strix-w5.yaml`, `glimmer-1.5-gsq-df2.yaml`, `flashnext-gsq-df2.yaml`, `bolt-e4b.yaml`, `cascade-3-30b.yaml`).
- **Trimmed superseded third-party & legacy compose recipes:** Removed `flint-fp8.yaml` (superseded by `flint-1.1-gsq-df2.yaml`), `muse-glimmer-30b-fp8-dflash2.yaml` (superseded by `glimmer-1.5-*`), `nemochonk-nano-95b-{gsq,w4}.yaml` (consolidated into `nemochonk-95b-strix-w5.yaml`), `gemma-4-26b-a4b-awq-int4.yaml`, `gemma-4-31b-qat-int4.yaml`, and `qwen3.8-27b-{int8,awq-int4}.yaml`. **All underlying `libstrix` HIP kernels remain in the library and continue to auto-dispatch** for users serving those checkpoints directly or with custom compose files.

<details>
<summary>Technical & kernel details</summary>

- **Abliteration v2 (`csrc/norm/proj_ablate.hip`, `python/strix_vllm/abliteration*.py`, `models/{qwen4,mistral5}/`):** Added `strix::proj_ablate_multi_bf16` (`K ∈ 1..4` orthonormal basis, per-direction alphas, Pythagorean norm preservation, wave32 `uint4`/`float4`, CUDA-graph safe, `csrc/registry/kernels.py` priority ahead of `proj_ablate_bf16` when `K` specified), `strix_ablate_v2` loader/runtime (`hook_point` `post_layer` / `post_attn` / `post_attn_and_post_layer`), Qwen4 `mlp_hyper_connection.combine_and_mix` + Mistral-5 `ops.py`/`npu.py` dual hooks.
- **Dynamic speculation & suffix cascade (`csrc/spec/suffix_cascade.hip`, `csrc/gdn/gdn_decode_mtp_bf16.hip`, `python/strix_vllm/{suffix_cascade,draft_head}.py`, `docker/{entrypoint.sh,recipes/}`):** Added 9 zero-spill wave32 suffix-cascade kernels (`7–11 µs/step` up to 131k, ballot local scan + corpus ring + SuffixDecoding vote + dynamic `K_neural ↔ W` FULL CUDA graphs), extended `gdn_decode_mtp_bf16` to `MaxTok=16` (`160/160` variants `0` spills), added `STRIX_DRAFT_HEAD_VOCAB`/`STRIX_DRAFT_HEAD_QUANT`/`STRIX_DRAFT_MOE_QUANT`, added `MTP_SCHEDULE` in `docker/entrypoint.sh`/`common.yaml`, and wired winning dynamic-spec defaults across 25 recipes (`spec_equiv` PASS).
- **Multi-`K` XDNA2 NPU runtime & 9-family prefill (`csrc/npu/`, `csrc/npu_gpu/npu_moe_ops.hip`, `python/strix_vllm/{npu,npu_moe}.py`, `models/{cascade,flint,gemma4,lfm2,mistral5,muse_glimmer,qwen3_5,qwen4,raon1}/*npu*.py`):** Unified Multi-`K` (`512..3200`, step 128) AIE2P chain-GEMM core ELFs on one shared all-zero PDI context (`0` context switches), `5,580 B` fast-lean streams (`last_k_` + `>= 500 ms` idle-suspend reset), per-layer auto `shift`, `rt.diag_active()`, `malloc_trim(0)` heap release, shared CT/FP8/overlay extraction (`fp8_params`/`linear_spec`/`extract_bf16_rows`/`chunked_mm`), shared `hadamard128`/`rht2_bf16` rotation (`STRIX_NPU_*_HADAMARD`), async `K=512` `shared_down` on `qwen4`/`qwen3_5` `banks3`, zero-padding elimination across all families, auto-on LFM2.5 (`SC_SWAP=1` ShortConv overlap), auto-on Gemma-4-26B/31B & Bolt-E4B, 4-site dense `Qwen3.8-27B` & `gemma-4-31B`, 5-site `Muse-Glimmer-1.5`, `NemoChonk` `o_proj` + allocator-race fix, `Raon-1-mini` `FREE_PANELS=1` (`+1.79 GiB` KV), opt-in `flint/npu.py`, and opt-in `STRIX_ENABLE=npu_moe`.
- **Cascade-3, GSQ-RCO v4, & Strix-Mix-H128 HIP kernels (`csrc/`):**
  - `csrc/mamba/*`, `csrc/norm/{mamba_gated_rmsnorm,rht2}_bf16.hip`, `csrc/moe/moe_gemm_bf16.hip`, `models/cascade/`: native HIP Mamba2 SSD (`chunk_cumsum`, `chunk_state`, `chunk_scan`, `state_passing`, `bmm`, `selective_scan_update`), `kActRelu2NoMul` BF16 MoE, `cascade_routing`, `mamba_gated_rmsnorm_bf16` (30 VGPR), `rht2_bf16` (27 VGPR), and `models/cascade/overlay.py`.
  - `csrc/gemm/w8a16_dequant.hip`, `csrc/dispatch/linear_wna16.cpp`: spill-free single-pass `w8a16_dequant` + hipBLASLt lossless default for `linear_w8a16` (`STRIX_ENABLE=w8a16_w8a8` opt-in).
  - `csrc/moe/moe_decode.hip`, `csrc/dispatch/moe_common.cpp`: `K=1536` (`KU=48`, `g=32`, LFM2.5 & Qwen3.6/MiniCPM-V-4.7), `K=2560`/`640` (`g=32`, `TB=2` LDS cap, Flash-Next GSQ), `K=2560`/`640` `w4_lut16` (`KU=80/20`, 125B `Qwen4Exp` Strix-Mix-H128), Raon-1 CT W4A16/W8A16 `K%64` MoE kernels, and `{1280, 2560}` prefill tile thresholds.
  - `csrc/norm/{gemma_rmsnorm_bf16,flint_ops_bf16,qwen3_5_qk_norm_rope_gate}.hip`, `python/strix_vllm/{overlay_io,prefetch}.py`, `models/{gemma4,muse_glimmer,qwen3_5,qwen4,mistral5}/overlay.py`: zero-spill `hadamard128=True` wave32 fusion across `gemma_rmsnorm_bf16`, `flint_rms_norm_bf16`, `flint_silu_and_mul_bf16`, `gelu_tanh_and_mul_bf16`, and `fused_sigmoid_gate_mul_bf16` for CUDA-graphed decode/verify (`apply_prerotated`), baked `strix_overlay.safetensors` auto-resolution & prefetch, and VLM shard deferral.
  - `csrc/attn/qsa_rows_bf16.hip`: K-pair streaming (`bf16x16 kf[2]`) eliminating all 13–15 VGPR spills (`256 → 212–215` VGPRs, `0 B` priv, bit-identical).
  - `csrc/gdn/gdp_chunk_u3_k128_v64_c48_bf16.hip`, `csrc/attn/sparse_mqa_fp8.hip`: balanced 8-wave GDP u3 scan (`-21.5%`), direct `e4m3 -> fp16` `wmma_f16` + 4-wave 32-head shared-KV `sparse_mqa_fp8`.
  - `CMakeLists.txt`, `build.sh`, `docker/Dockerfile`, `csrc/gemm/{w8a8,mxfp8}_wmma_gemm.hip`: `STRIX_W8S_LEGACY=0` release pruning and dead W4 instantiation removal.
- **`asf0/strix-vllm` fork sync (`c1a571ff80`, 390 commits past `d8f4f920b9`):** Upstream vLLM `cfafcf1416`, `raon1_mini` CT W4A16 + per-layer W8A16 MoE (`0350abed30`), adaptive verification (`1bd5951a94`), `muse_glimmer.common.model` support (`28e6fee`), and KV cache mock config fix (`c1a571ff80`).
- **Benchmark harness & tests:** `bench/model/{hip_notes,hot_ab,hot_candidates/strix_env,bake_strix_overlays,colab_*_gsq_rco,upgrade_dense_local}.py`, `.agents/skills/` workflows & freshness tests, `tests/test_{proj_ablate,w4_lut16,model_plugins,moe_split,raon1_npu_cpp,lfm2_npu,strix_h128_overlays,suffix_cascade,draft_head_mtp,hot_env,hot_hip_build,universal_gsq_rco}.py`.

</details>

## v0.3.6 (2026-12-22): GSQ-RCO W5/LUT16 quantization overlays & HIP kernels, Depth-5 MTP distillation, runtime abliteration overlays, Issue #3 loader/memory fixes, upstream vLLM sync

Fork commit: `d8f4f920b9` (branch `dev`, rebased onto upstream vLLM `2414464a76`).

### Highlights

- **Clean-room GSQ-RCO `W5A16-G32 + W8A16` (and optional `LUT16-G32`) quantization overlays for NemoChonk-Nano-95B & Muse-Glimmer-1.5-30B:** New compact runtime weight overlays preserve BF16-class accuracy at a fraction of the KLD of 4-bit checkpoints — cutting 32k KLD by **3.4×** on NemoChonk (`0.00699` vs. `0.02408` `Strix-W4`, GSM8K **`245/250`** vs. `244/250` stock, `p = 1.0`) and **3.5×** on Muse-Glimmer-1.5 (`0.01109` vs. `0.03831` INT4, GSM8K **`237/250`** vs. `232/250` BF16, `p = 0.125`) while unlocking **2.5×** more KV cache (`49.9 GiB` vs. `20.2 GiB`) and video input on Muse-Glimmer-1.5 at `GPU_UTIL=0.80`.
- **New `gfx1151` wave32 `W5A16-G32` & `LUT16-G32` HIP kernels + XDNA2 NPU overlay streaming:** Added `lut16_stream_gemm` (zero-LDS-weight streaming WMMA hitting **`236.0 GB/s`** on `M = 4..64`, **`1.25–1.89×`** faster than `lut16_wmma_gemm`), upgraded `w5_wmma_gemm` (`BK=128` + zero-`v_cvt` BF16 bit-trick FMA, **`195–223 GB/s`** at `M=8`, **`1.47×`** at `M=32`), and wired XDNA2 NPU prefill streaming directly over `w5` / `lut16` / `w8g32` overlays (including Muse-Glimmer `down_proj` overlap).
- **Depth-5 distilled MTP drafter overlays on all Qwen4 & NemoChonk recipes (`STRIX_QWEN4_MTP_OVERLAY`, `STRIX_MISTRAL5_MTP_OVERLAY`):** Compact single-file `hf://` overlays auto-download into `/cache/huggingface` when not mounted under `/models/overlays` (no re-downloading 35–60 GB base checkpoints), lifting `Qwen4-35B-A3B Strix-W4-G16` `spec_speed` from `80.5 / 149.1 / 200.2` → **`83.3 / 164.1 / 201.2 tok/s`** (`+3.5% / +10.1%` at `MTP=2`; **`84.0 / 161.2 / 190.4`** at `MTP=3`, `2.91–2.97` tok/step) and pairing with NemoChonk (`57.0 / 114.7 / 141.6 tok/s` `W5`, `59.9 / 115.1 / 139.8 tok/s` `LUT16`).
- **v1 runtime abliteration direction overlays (`STRIX_ABLITERATION_OVERLAY`):** Compact FP32 per-layer direction overlays (`proj_ablate_bf16` wave32 HIP kernel, norm-preserving & `positive_only` modes, ABI 20) work across BF16/FP8/INT8/INT4/MXFP4/GSQ and MoE models with full eager + XDNA2 NPU prefill parity on Muse-Glimmer-1.5, Mistral 5 / NemoChonk, and Qwen4, plus an offline calibrator (`bench/model/calibrate_abliteration.py`, supporting both `--backend vllm` and `--backend hf`).
- **Draft-load & `dense_w8` memory fixes (Issue #3) + upstream vLLM sync (`2414464a76`):** Skipped unused safetensors weights per tensor before `get_tensor()` (`NemoChonk-Nano-95B` `MTP=2` 2nd-pass load **`21–22 s → 0.43–0.60 s`**, host swap-out **`1.93 GiB → 28 MiB`**), deferred shared `embed_tokens`/`lm_head` placeholders on `Mistral5MTP`/`DFlash2`/`Qwen3_5MTP` (saving `1.3–3.0 GiB` dead/transient GPU allocations and lifting KV on `Raon-1-mini`, `Inkling-2-Mini`, and `Flint`), chunked `dense_w8::convert()` FP32 checks (`3.00 GiB → 96 MiB`), rebased `strix-vllm` onto upstream `2414464a76` (79 commits past `v0.3.5`, including `#76099` Muse-Glimmer vision `-3.7 GiB` peak VRAM lifting `Muse-Glimmer-1.5 INT4` KV `57.9 → 60.5 GiB` and Rust `muse_glimmer` parser `#76077`), hardened Qwen4 NPU deepstack ownership, added CPU-only CI contract gating, and exposed `KV_CACHE_DTYPE` across all 34 recipes.

### Performance & Efficiency

New GSQ-RCO overlay recipes and post-kernel speculative decode gains (`GPU_UTIL=0.80`, auto-NPU on):

| Model / Overlay | Weights / KV (`GPU_UTIL=0.80`) | 2k / 32k KLD vs. BF16 (top-1) | Served w/ draft `1 / 4 / 8` (`spec_equiv` / `spec_speed`) | Prefill `2k / 32k / 64k` (`b=16 @ 8k`) |
| --- | --- | --- | --- | --- |
| **NemoChonk-Nano-95B GSQ-W5** *(new)* | `56.0 / 36.2 GiB` (`42.7` 131k reqs) | **`0.00775 / 0.00699`** (`96.4–96.6%`, **3.4×** lower than W4; GSM8K `245/250`) | `52.2 / 105.0 / 134.2` (`spec_speed`: **`57.0 / 114.7 / 141.6`**) | `2,501 / 2,989 / 2,813` (`284`, 131k: `2,735 / 42.8`) |
| **NemoChonk-Nano-95B GSQ-LUT16** *(opt)* | `~55.8 GiB` weights | **`0.01266 / 0.01002`** (`95.4–95.5%`, **2.4×** lower than W4) | `spec_speed`: **`59.9 / 115.1 / 139.8`** | — |
| **Muse-Glimmer-1.5-30B GSQ-W5** *(new)* | `30.0 / 49.9 GiB` (`36.6` 131k reqs, video on) | **`0.01527 / 0.01109`** (`95.6–95.7%`, **3.5×** lower than INT4; GSM8K `237/250`, `p=0.125`) | **`29.5 / 92.9 / 109.3`** (`3.14×` draft gain; `spec_speed`: `25.6 / 76.5 / 107.5` → **`28.6 / 83.5 / 107.7`**) | `869 / 869 / 798` (`133`, **+19%** vs. BF16) |
| **Muse-Glimmer-1.5-30B GSQ-LUT16** *(opt)* | `27.6 / 52.6 GiB` (`38.6` 131k reqs, video on) | **`0.02641 / 0.02023`** (`93.3–94.4%`, **1.9×** lower than INT4) | `spec_speed`: `28.8 / 81.3 / 113.3` → **`32.3 / 101.1 / 126.2`** (**+12% / +24% / +11%**) | — |
| **Qwen4-35B-A3B Strix-W4-G16 + MTP D5** *(opt)* | `+100 MiB` overlay | Parity (draft-only) | `spec_speed` `MTP=2`: `80.5 / 149.1 / 200.2` → **`83.3 / 164.1 / 201.2`** (`MTP=3`: **`84.0 / 161.2 / 190.4`**) | Unchanged |

### New Models & Recipes

- [nemochonk-nano-95b-gsq.yaml](docker/recipes/nemochonk-nano-95b-gsq.yaml): NemoChonk-Nano-95B over the stock checkpoint with GSQ-RCO `W5A16-G32 + W8A16` dense overlay (`nemochonk-gsq-rco-w5.safetensors`; swap to `nemochonk-gsq-rco-lut16.safetensors` via `STRIX_MISTRAL5_OVERLAY`) and Depth-5 distilled MTP drafter overlay (`nemochonk-mtp-d5.safetensors`), `MTP=2`, `w4rescore`, auto-NPU prefill, `GPU_UTIL=0.80`.
- [muse-glimmer-1.5-30b-gsq-dflash2.yaml](docker/recipes/muse-glimmer-1.5-30b-gsq-dflash2.yaml) (and `nospec/` counterpart): Muse-Glimmer-1.5-30B over the stock BF16 checkpoint with GSQ-RCO `W5A16-G32 + W8A16` dense overlay (`muse-glimmer-1.5-30b-gsq-rco-w5.safetensors`; swap to `muse-glimmer-1.5-30b-gsq-rco-lut16.safetensors` via `STRIX_MUSE_OVERLAY`), FP8 DFlash2 (`SPEC_TOKENS=7`), video enabled, and auto-NPU prefill with `down_proj` overlap (`GPU_UTIL=0.80`).

### Features

- **Runtime quantization & MTP overlays (`hf://` auto-download):** Added `STRIX_MISTRAL5_OVERLAY` (`mistral5_overlay`), `STRIX_MISTRAL5_MTP_OVERLAY`, `STRIX_QWEN4_MTP_OVERLAY` (`qwen4_mtp_overlay`), and `STRIX_MUSE_OVERLAY` (`muse_overlay`) with `overlay_io.py` (`hf://<org>/<repo>/<file>` auto-downloads via `hf_hub_download` when not pre-mounted under `STRIX_OVERLAY_DIR`, default `/models/overlays`), supporting `w5g32`, `lut16g32`, `w8g32`, `w8g128`, and calibrated norm weights without modifying upstream checkpoints. Defaulted Depth-5 MTP overlays across all 5 `qwen4-35b-a3b*.yaml` and all 4 `nemochonk-nano-95b*.yaml` recipes (pass empty env var to revert to stock MTP).
- **5-bit & LUT16 linear kernels (`linear_w5`, `linear_lut16`):** Added `gfx1151` wave32 GEMV, WMMA GEMM, streaming WMMA GEMM, and dequant HIP kernels for `W5A16-G32` (`w5_gemv`, `w5_wmma_gemm`, opt-in `w5_stream_gemm` via `STRIX_ENABLE=w5_stream`) and `LUT16-G32` (`lut16_gemv`, `lut16_stream_gemm`, `lut16_wmma_gemm`, `lut16_dequant`), plus full XDNA2 NPU prefill weight streaming (`gate_up`, `out_gate`, and Muse-Glimmer `down_proj`).
- **Clean-room Colab calibration & distillation scripts:** Added `bench/model/colab_mistral5_{common,gsq_rco,mtp}.py`, `bench/model/colab_qwen4_mtp.py`, and `bench/model/colab_muse_glimmer_gsq_rco.py` (fits 40 GB GPUs for 30B Stage-2 KL-QAD and uses exact unit-normalized HIP LUT16 centroids).
- **v1 runtime abliteration overlays & calibrator:** Added `STRIX_ABLITERATION_OVERLAY` (local or `hf://` `strix_ablate_v1` `K=1` FP32 unit-direction overlays, `STRIX_DISABLE=abliteration`, overlay-aware `STRIX_VLLM_CACHE_KEY` fingerprinting), wave32 `proj_ablate_bf16` HIP kernel (norm-preserving + `positive_only` + degenerate-row guard, ABI 20), eager + NPU prefill hooks across Muse-Glimmer, Mistral 5, and Qwen4, and `bench/model/calibrate_abliteration.py` (with `--backend auto|vllm|hf` so Mistral5/Qwen4/Muse checkpoints calibrate directly via in-process vLLM).
- **Recipe & verification tooling:** Added `KV_CACHE_DTYPE` override across all 34 compose recipes and `nospec/` overlays, added offline `EXPECTED_WEIGHTS_SHA` index-file drift detection in `docker/entrypoint.sh` across all 5 `asf0/*` checkpoint recipes (`STRIX_SKIP_WEIGHTS_SHA=1` to silence), added CPU-only vLLM contract tests (`tests/test_vllm_contracts.py`), Docker build-time contract verification (`docker/Dockerfile`, `docker/build-test-image.sh`), upstream rebase audit script (`tools/check_vllm_rebase.py`), and `long_image` (`>= 4,096`-token multimodal + NPU) served smoke checks (`bench/container/smoke.py`), plus 15 new unit suites (`test_w5_linear.py`, `test_lut16_linear.py`, `test_mistral5_overlay.py`, `test_muse_glimmer_overlay.py`, `test_qwen4_mtp_overlay.py`, `test_overlay_io.py`, `test_entrypoint_weights_sha.py`, `test_proj_ablate.py`, `test_abliteration*.py`, `test_calibrate_abliteration.py`, `test_{muse_glimmer,mistral5,qwen4}_abliteration.py`).

### Bug Fixes

- **Issue #3 draft-load thrashing & `dense_w8` peak memory (`02cb90d`, `strix-vllm` `35a0f14663` / `d8f4f920b9`):** Forwarded `source.is_unused_weight` into `safetensors_weights_iterator()` to skip unused tensors before `get_tensor()`, deferred shared `embed_tokens`/`lm_head` placeholders to `None` in `Mistral5MTP`, `DFlash2`, and `Qwen3_5MTP`, chunked `strix::dense_w8::convert()` FP32 reference checks (`kChunkRows = 8192`, `3.00 GiB → 96 MiB`), skipped unloaded draft `ParallelLMHead` conversion in `dense_w8.py`, and called `torch.cuda.empty_cache()` in `drop_orphan_w8()`.
- **Qwen4 NPU deepstack lifecycle (`f318bbe`):** Hooked `Qwen4ExpModel.forward` directly in `python/strix_vllm/models/qwen4/{banks3_npu,npu}.py` instead of bypassing `Qwen3VLForConditionalGeneration.forward`, keeping vLLM in charge of `_get_deepstack_input_embeds` / `_clear_deepstack_input_embeds`.
- **Empty `STRIX_OVERLAY_DIR` in compose recipes:** Treated empty `STRIX_OVERLAY_DIR` (from `common.yaml`'s `${STRIX_OVERLAY_DIR:-}`) as the default `/models/overlays` in `python/strix_vllm/overlay_io.py` so pre-mounted local overlays resolve offline without hitting Hugging Face Hub (pass `STRIX_OVERLAY_DIR=0` or `none` to bypass).
- **Abliteration non-`nn.Module` guard & `fq4` kernel registry:** Guarded `layer._buffers` access in `python/strix_vllm/abliteration_runtime.py` for duck-typed layers, fixed swapped `(name, op)` fields on the three `fq4_*` entries in `csrc/registry/kernels.py`, and registered `fq4_dequant` (`207` total registered kernels).
- **Padded `W8G32` fallback view crash:** Fixed `linear_w8a16` (`W8Kind::kDequant32` in `csrc/dispatch/linear_wna16.cpp`) to cast `pack_w8_rows`-padded weights (`K % 1024 == 0`) to a contiguous tensor before reshaping into 32-element groups.
- **Smoke harness resilience:** Catch `OSError` / HTTP transport errors cleanly during served `smoke.py` checks, report `runtime` failures distinctly from startup failures, and match Muse-Glimmer 1.0 FP8's `no eligible BF16/fq4/overlay layers` NPU skip line.

<details>
<summary>Technical & kernel details</summary>

- **New HIP kernels & C++ dispatch (`csrc/`):**
  - `csrc/gemm/lut16_gemv.hip`, `csrc/gemm/lut16_stream_gemm.hip` (zero-LDS-weight streaming WMMA `M = 4..64`, `K % 256 == 0`, `v_perm_b32` nibble decode, `236.0 GB/s`), `csrc/gemm/lut16_wmma_gemm.hip` (`lut16_wmma_gemm` + `lut16_dequant`), `csrc/dispatch/linear_lut16.cpp` (`STRIX_LUT16_STREAM_MIN=4`).
  - `csrc/gemm/w5_gemv.hip`, `csrc/gemm/w5_wmma_gemm.hip` (`BK=128` for `M <= 64`, cached 32-bit loads, zero-`v_cvt` BF16 bit-trick `0x4200 | (u << 2)` FMA with `-48 * sf`), `csrc/gemm/w5_stream_gemm.hip` (opt-in `STRIX_ENABLE=w5_stream`), `csrc/dispatch/linear_w5.cpp` (`STRIX_W5_GEMV_MAX=5`).
  - `csrc/norm/proj_ablate.hip` (`proj_ablate_bf16`, ABI bumped `19 -> 20` in `csrc/dispatch/common.h` and `python/strix/__init__.py`).
  - `csrc/dispatch/dense_w8.cpp` (`02cb90d`: chunked FP32 check `kChunkRows = 8192`).
  - Registered `linear_lut16`, `lut16_gemv`, `lut16_stream_gemm`, `lut16_wmma_gemm`, `lut16_dequant`, `linear_w5`, `w5_gemv`, `w5_wmma_gemm`, `w5_stream_gemm`, `w5_dequant`, `proj_ablate_bf16`, and `fq4_dequant` (plus corrected `fq4_*` op/name fields) in `csrc/torch_ops.cpp`, `csrc/dispatch/meta_ops.cpp`, and `csrc/registry/kernels.py`.
- **Plugin & NPU hooks (`python/strix_vllm/`):**
  - `abliteration.py`, `abliteration_runtime.py`, and `models/{muse_glimmer,mistral5,qwen4}/abliteration.py` (with NPU loop parity in `muse_glimmer/npu.py`, `mistral5/npu.py`, `qwen4/{banks3_npu,npu,unsplit_npu}.py`, and bind-time `hidden_size` checks).
  - `overlay_io.py` (`parse_hf_uri`, `resolve_overlay_path` checking `STRIX_OVERLAY_DIR` before `hf_hub_download`), `models/mistral5/overlay.py` & `models/mistral5/npu.py` (`w5`/`lut16`/`w8g32` NPU panel streaming and `MTP` overlay replacement).
  - `models/muse_glimmer/overlay.py`, `models/muse_glimmer/__init__.py`, & `models/muse_glimmer/npu.py` (`STRIX_MUSE_OVERLAY`, NPU `gate_up`/`out_gate`/`down_proj` streaming for `w5`/`lut16`/`w8g32`/`w8g128`).
  - `models/qwen4/overlay.py` & `models/qwen4/__init__.py` (`STRIX_QWEN4_MTP_OVERLAY`).
  - `models/qwen4/{banks3_npu,npu}.py` (`f318bbe`: direct `Qwen4ExpModel.forward` hook); `dense_w8.py` & `draft_head.py` (`02cb90d`: placeholder draft head skip & `drop_orphan_w8()` `empty_cache()`).
- **CI & contract tooling (`e4d7655`):** `tests/test_vllm_contracts.py`, `tools/check_vllm_rebase.py`, `docker/Dockerfile` build-time contract test gate, and `bench/container/smoke.py` `long_image` check + expanded `FAST_RECIPES`.
- **Fork sync (`strix-vllm` `d8f4f920b9`):** Rebased all 29 fork commits cleanly onto upstream vLLM `2414464a76` (79 upstream commits past `v0.3.5`, including Muse-Glimmer vision `-3.7 GiB` peak VRAM `#76099`, Rust `muse_glimmer` unified parser `#76077`, fastsafetensors fit planner `#55985`, GDN `__stcs` streaming stores `#76217`, `--linear-backend` `#76479`, and online FP8 drafter fixes `#75120`), plus `35a0f14663` and `d8f4f920b9` for Issue #3 per-tensor safetensors filtering and deferred draft placeholders.

</details>

## v0.3.5.1 (2026-12-21): Fix Qwen4 & Qwen3.8-Flash-Next NPU prefill crash on long prompts

Fork commit: `3ffc4c0b67` (unchanged from `v0.3.5`).

### Highlights

- **Fixed `TypeError` crash on long prompts (`>= 2,048` tokens) with XDNA2 NPU prefill on Qwen4-35B-A3B and Qwen3.8-Flash-Next:** Updated both Qwen4 NPU prefill hooks to match upstream vLLM's 0-argument `_clear_deepstack_input_embeds()` signature introduced in the `v0.3.5` rebase.
- **Hardened default smoke testing against this regression:** `bench/container/smoke.py` now runs a `>= 4,096`-token needle-in-a-haystack prefill check on every served recipe so multimodal `inputs_embeds` + NPU prefill paths are exercised before release.

### Bug Fixes

- Fixed `TypeError: Qwen3VLForConditionalGeneration._clear_deepstack_input_embeds() takes 1 positional argument but 2 were given` on served Qwen4-35B-A3B (`>= 2,048` tokens, `banks3` / `unsplit` NPU) and Qwen3.8-Flash-Next (`>= 4,096` tokens, `banks` NPU) prefill steps, including text-only prompts where vLLM's multimodal runner still supplies `inputs_embeds`.
- Allowed 4-part hotfix release tags (`vX.Y.Z.W`) in `.github/workflows/image.yml` to update `:latest` when they are the highest final release tag.

<details>
<summary>Technical & kernel details</summary>

- Updated `python/strix_vllm/models/qwen4/banks3_npu.py` (`maybe_forward`) and `python/strix_vllm/models/qwen4/npu.py` (`patched`) to call `_clear_deepstack_input_embeds()` with no arguments and guard both `_get_deepstack_input_embeds` / `_clear_deepstack_input_embeds` with `hasattr`.
- Added unit regression tests (`tests/test_qwen4_npu_deepstack.py`, `tests/test_smoke_npu.py`) and the `long_prefill` served check in `bench/container/smoke.py`.

</details>

## v0.3.5 (2026-12-20): Mistral 5 / NemoChonk-Nano-95B, Muse-Glimmer-1.5-30B, auto-NPU across all 5 families, per-model plugins, upstream vLLM sync

Fork commit: `3ffc4c0b67` (branch `dev`, rebased onto upstream vLLM `895ce66e29`).

### Highlights

- **Mistral 5 / NemoChonk-Nano-95B bring-up, optimization & auto-NPU prefill:** Added full ROCm `gfx1151` support for `Original`, calibrated `Strix-W8`, and `Strix-W4` checkpoints (`nemochonk-nano-95b{,-w8,-w4}.yaml`), reaching **56.7 / 122.0 / 139.6 tok/s** (`n=1/4/8`, `MTP=2`), **3,100–3,173 tok/s** 8k NPU prefill, and **2,783 tok/s** prefill / **49.2–51.6 tok/s** decode at **131k** context (KLD `0.00190` Original / `0.02408` W4 at 32k).
- **Meta Muse-Glimmer-1.5-30B (BF16 & native INT4 `fractional_q4`) + DFlash2 + auto-NPU prefill:** Added native `fractional_q4` HIP kernels (`fq4_skinny`, `fq4_stream`, `fq4_w4a8_wmma`, `fq4_dequant`), vision load-time dequant, and `K=6656 -> 3x2304` NPU prefill overlap (including `down_proj` split overlap), delivering **44.6 / 139.6 / 155.4 tok/s** (INT4) and **25.7 / 88.1 / 113.7 tok/s** (BF16) at `n=1/4/8` (`SPEC_TOKENS=7`), with 8k prefill **982 / 929 tok/s** and 32k **890 / 865 tok/s**.
- **Uniform `GPU_UTIL=0.80` & auto-enabled XDNA2 NPU across all 5 NPU families (18 recipes):** Promoted `mistral5`, `muse_glimmer`, and `raon1` to auto-NPU (`GPU_UTIL <= 0.82`) alongside `qwen4` and `qwen3_5`, standardized all 32 recipes to `GPU_UTIL=0.80` (Muse-Glimmer 1.0 FP8 skips NPU automatically), and refreshed all 32 smoke / 31 depth / 31 `b=16 @ 8k` / 29 speculative benchmarks (`107.6 / 343.8 tok/s` on `gemma-4-26B-A4B AWQ`, `107.0 / 230.3` on `MiniCPM-V-4.7 FP8`, `103.0 / 222.9` on `Qwen3.6-35B-A3B FP8`, `85.4 / 199.1` on `Qwen4-35B-A3B Strix-W4-G16`).
- **Per-model plugin registry, lazy activation & scoped compile cache:** Refactored model hooks into `python/strix_vllm/models/<family>/` subpackages with lazy activation via `VllmConfig.__post_init__`, `WorkerBase.__init__`, and `set_current_vllm_config`, plus per-family `STRIX_VLLM_CACHE_KEY` scoping (`STRIX_EAGER_PLUGINS=1` for eager mode).
- **Cross-family decode, prefill & upstream sync (`895ce66e29`):** Enabled `dense_w8` + `dense_w8_verify` by default on Gemma-4, added GQA-4 HIP attention kernels, `1024`-row `K >= 16384` GEMM slicing, native BF16 `v_dot2_f32_bf16` skinny GEMMs, default `w8a16_stream` (`9..32` rows), `w4a16_stream_gemm` draft head rows `10..64`, 1-token `gdn_decode_bf16` & `kda_decode_1tok`, `STRIX_AUTO_GPU_UTIL`, rebased `strix-vllm` onto upstream `895ce66e29` (including upstream Muse Glimmer 1.5 `#75696` and GDN fused MTP slicing `#71075`), and added `Qwen3-Embedding-4B` & `Nemotron-3.5-Bolt-E4B` recipes.

### Performance & Efficiency

Full roster **Before (`v0.3.4` / `HEAD:docs/performance.md`) → After (`strix-vllm:local`, `GPU_UTIL=0.80`, auto-NPU on across all 5 NPU families)**, all values in **tok/s**:

| Model | Prefill `2k / 32k / 64k` (Before → After) | Base decode `2k / 64k` (Before → After) | Served w/ draft `1 / 8 req` (Before → After) | `b=16 @ 8k` |
| --- | --- | --- | --- | ---: |
| Qwen4-35B-A3B | 2,626 / 3,957 / 3,633 → **3,084 / 4,219 / 3,825** | 40.1 / 39.1 → **40.1 / 38.4** | 49.6 / 92.8 → **53.7 / 110.6** (+8% / +19%) | 184 |
| Qwen4-35B-A3B FP8 | 3,631 / 4,243 / 3,844 → **3,651 / 4,280 / 3,870** | 51.7 / 50.6 → **54.6 / 53.4** | 73.1 / 185.9 → **80.4 / 184.7** (+10% / -1%) | 317 |
| Qwen4-35B-A3B Strix-W8 | 3,442 / 4,173 / 3,742 → **3,380 / 4,054 / 3,710** | 50.0 / 49.0 → **52.7 / 51.6** | 71.6 / 179.4 → **78.2 / 176.3** (+9% / -2%) | 280 |
| Qwen4-35B-A3B Strix-W4-G16 | 3,612 / 4,169 / 3,698 → **3,525 / 4,154 / 3,768** | 55.3 / 54.2 → **56.1 / 55.0** | 80.2 / 193.7 → **85.4 / 199.1** (+6% / +3%) | 306 |
| Qwen4-35B-A3B Strix-Mixed16 | 3,225 / 3,914 / 3,569 → **3,501 / 4,141 / 3,759** | 53.6 / 52.5 → **54.5 / 53.4** | 78.2 / 177.0 → **82.5 / 194.1** (+5% / +10%) | 286 |
| NemoChonk-Nano-95B | *(new)* → **2,612 / 3,034 / 2,929** | *(new)* → **37.3 / 36.7** | *(new)* → **47.8 / 134.7** | 269 |
| NemoChonk-Nano-95B Strix-W8 | *(new)* → **2,560 / 3,015 / 2,918** | *(new)* → **36.9 / 36.3** | *(new)* → **47.5 / 126.3** | 270 |
| NemoChonk-Nano-95B Strix-W4 | *(new)* → **2,632 / 3,060 / 2,959** | *(new)* → **51.6 / 50.4** | *(new)* → **56.7 / 139.6** | 285 |
| Muse-Glimmer-1.5-30B | *(new)* → **930 / 854 / 785** | *(new)* → **8.5 / 8.4** | *(new)* → **25.7 / 113.7** | 112 |
| Muse-Glimmer-1.5-30B INT4 | *(new)* → **912 / 882 / 810** | *(new)* → **15.5 / 15.0** | *(new)* → **44.6 / 155.4** | 206 |
| gemma-4-26B-A4B | 4,008 / 3,216 / 2,436 → **4,055 / 3,282 / 2,459** | 26.8 / 24.8 → **37.6 / 33.8** | 52.3 / 160.3 → **62.6 / 166.3** (+20% / +4%) | 154 |
| gemma-4-26B-A4B AWQ | 3,938 / 3,060 / 2,338 → **4,032 / 3,117 / 2,376** | 38.7 / 34.6 → **62.2 / 52.2** | 82.2 / 317.6 → **107.6 / 343.8** (+31% / +8%) | 275 |
| gemma-4-26B-A4B FP8 | 3,871 / 3,087 / 2,358 → **3,992 / 3,107 / 2,384** | 40.4 / 36.1 → **48.8 / 42.9** | 80.4 / 266.2 → **92.5 / 266.6** (+15% / +0%) | 259 |
| gemma-4-31B | 625 / 506 / 419 → **643 / 512 / 424** | 3.8 / 3.6 → **4.8 / 4.5** | 10.2 / 60.9 → **16.0 / 73.8** (+57% / +21%) | 54 |
| gemma-4-31B FP8 | 546 / 485 / 405 → **554 / 488 / 408** | 6.9 / 6.3 → **7.3 / 6.7** | 16.4 / 80.8 → **22.9 / 95.4** (+40% / +18%) | 75 |
| gemma-4-31B QAT W4A16 | 536 / 457 / 385 → **561 / 462 / 390** | 11.0 / 9.5 → **12.1 / 10.4** | 15.9 / 89.7 → **26.6 / 127.7** (+67% / +42%) | 99 |
| Nemotron-3.5-Bolt-E4B | *(new)* → **4,284 / 3,386 / 2,760** | *(new)* → **45.9 / 38.1** | *(new)* → **no draft** | 421 |
| Qwen3.6-35B-A3B | 3,677 / 3,068 / 2,443 → **3,992 / 3,709 / 2,799** | 34.2 / 31.1 → **48.9 / 42.7** | 47.2 / 130.0 → **70.0 / 146.5** (+48% / +13%) | 147 |
| Qwen3.6-35B-A3B FP8 | 3,793 / 2,968 / 2,380 → **4,080 / 3,539 / 2,690** | 53.3 / 45.0 → **63.9 / 53.4** | 94.6 / 229.1 → **103.0 / 222.9** (+9% / -3%) | 218 |
| MiniCPM-V-4.7 FP8 | 3,923 / 3,321 / 2,593 → **4,339 / 3,652 / 2,782** | 42.3 / 37.5 → **66.4 / 55.3** | 68.8 / 209.7 → **107.0 / 230.3** (+56% / +10%) | 272 |
| Qwen3.8-Flash-Next AWQ | 1,532 / 1,940 / 1,906 → **1,519 / 1,652 / 1,587** | 29.8 / 30.9 → **31.3 / 31.5** | 39.9 / 96.5 → **51.1 / 107.2** (+28% / +11%) | 120 |
| Qwen3.8-27B | 801 / 761 / 658 → **798 / 685 / 601** | 4.5 / 4.3 → **4.6 / 4.4** | 13.7 / 54.8 → **18.4 / 93.2** (+34% / +70%) | 59 |
| Qwen3.8-27B INT8 | 689 / 581 / 519 → **720 / 627 / 555** | 7.9 / 7.3 → **8.7 / 8.1** | 21.7 / 72.5 → **30.8 / 142.8** (+42% / +97%) | 94 |
| Qwen3.8-27B AWQ INT4 | 688 / 580 / 517 → **698 / 614 / 545** | 14.5 / 12.9 → **16.4 / 14.3** | 44.5 / 167.1 → **51.0 / 180.8** (+15% / +8%) | 139 |
| Qwen3.8-27B FP8 | 661 / 608 / 539 → **683 / 652 / 575** | 8.3 / 7.7 → **8.9 / 8.2** | 31.0 / 137.6 → **28.6 / 142.1** (-8% / +3%) | 94 |
| Raon-1-mini | 4,154 / 3,294 / 2,497 → **4,339 / 3,368 / 2,542** | 47.9 / 43.0 → **48.7 / 43.6** | 70.0 / 159.5 → **68.3 / 158.8** (-2% / -0%) | 298 |
| Inkling 2 Mini | 2,663 / 2,591 / 2,285 → **2,702 / 2,475 / 2,200** | 48.9 / 39.2 → **48.4 / 38.9** | 74.2 / 183.5 → **72.1 / 187.8** (-3% / +2%) | 200 |
| LFM2.5-24B-A2B | 5,389 / 5,356 / 4,231 → **5,418 / 5,400 / 4,246** | 39.7 / 35.1 → **47.6 / 41.2** | no draft → **no draft** | 139 |
| LFM2.5-24B-A2B FP8 | 5,769 / 5,023 / 4,045 → **5,802 / 5,029 / 3,989** | 55.2 / 46.9 → **70.0 / 57.1** | 68.0 / 231.3 → **90.6 / 226.0** (+33% / -2%) | 267 |
| Flint FP8 | 4,763 / 3,564 / 2,545 → **4,741 / 3,610 / 2,570** | 65.9 / 51.4 → **67.7 / 52.5** | 72.6 / 194.2 → **83.5 / 195.0** (+15% / +0%) | 272 |
| Muse-Glimmer-30B FP8 | 706 / 706 / 654 → **708 / 704 / 654** | 8.3 / 8.2 → **8.9 / 8.7** | 32.6 / 117.6 → **26.5 / 89.6** (-19% / -24%) | 117 |

New-model highlights vs. stock / GPU-only baselines:

| Model | Workload | Baseline | With libstrix | Gain |
| --- | --- | ---: | ---: | ---: |
| `NemoChonk-Nano-95B Strix-W4` | `MTP` served `n=1 / 4 / 8` | `25.5 / 58.7 / — tok/s` (`MTP=3` stock) | **`56.7 / 122.0 / 139.6 tok/s`** (`MTP=2`) | **`2.22× / 2.08×`** |
| `NemoChonk-Nano-95B Strix-W4` | Prefill `8k / 131k` | `2,037 / 2,398 tok/s` (8k O1 / 131k GPU) | **`3,173 / 2,783 tok/s`** (NPU) | **`+55.8% / +16.1%`** |
| `Muse-Glimmer-1.5-30B` (BF16) | Prefill `2k / 8k / 32k` | `658 / 525 / 353 tok/s` (stock) | **`930 / 929 / 865 tok/s`** (`dense_w8` + NPU) | **`1.41× / 1.77× / 2.45×`** |
| `Muse-Glimmer-1.5-30B` (BF16) | Decode `n=1 / 4 / 8` | `4.38 tok/s` (stock `n=1`) | **`8.5 tok/s`** (`nospec`) / **`25.7 / 88.1 / 113.7 tok/s`** (`K=7`) | **`1.94× / 5.87×`** (`n=1`) |
| `Muse-Glimmer-1.5-30B INT4` | Prefill `8k / 32k` | `757 / 707 tok/s` (`fq4` GPU) | **`982 / 890 tok/s`** (`+NPU down_proj`) | **`+29.7% / +25.9%`** |
| `Muse-Glimmer-1.5-30B INT4` | Decode `n=1 / 4 / 8` | `6.4 tok/s` (Py-ref `n=1` drafted) | **`44.6 / 139.6 / 155.4 tok/s`** (`K=7`) | **`6.97×`** (`n=1`) |
| `Nemotron-3.5-Bolt-E4B` | `b=16 @ 8k` / KLD `2k / 32k` | stock BF16 baseline | **`421 tok/s`** / KLD **`0.00334 / 0.00166`** | `98.0–99.0%` top-1 |

### New Models & Recipes

- [nemochonk-nano-95b.yaml](docker/recipes/nemochonk-nano-95b.yaml), [nemochonk-nano-95b-w8.yaml](docker/recipes/nemochonk-nano-95b-w8.yaml), [nemochonk-nano-95b-w4.yaml](docker/recipes/nemochonk-nano-95b-w4.yaml): Mistral 5 NemoChonk-Nano-95B (`Original`, calibrated `asf0/NemoChonk-Nano-95B-Strix-W8`, `asf0/NemoChonk-Nano-95B-Strix-W4`; `MTP=2`, `w4rescore`, `GPU_UTIL=0.80`).
- [muse-glimmer-1.5-30b-dflash2.yaml](docker/recipes/muse-glimmer-1.5-30b-dflash2.yaml), [muse-glimmer-1.5-30b-int4-dflash2.yaml](docker/recipes/muse-glimmer-1.5-30b-int4-dflash2.yaml): Muse-Glimmer-1.5-30B BF16 (`dense_w8`, FP8 draft, video off) & INT4 (`fractional_q4`, `GPU_UTIL=0.80`), both with `SPEC_TOKENS=7` and XDNA2 NPU prefill overlap (plus `nospec/` overlays).
- [qwen3-embedding-4b.yaml](docker/recipes/qwen3-embedding-4b.yaml): `Qwen/Qwen3-Embedding-4B` pooling/embedding recipe (`--runner=pooling`, 32k context, `7.57 GiB` weights).
- [nemotron-3.5-bolt-e4b.yaml](docker/recipes/nemotron-3.5-bolt-e4b.yaml): `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` text-only recipe (64k context, `w4rescore`, default `dense_w8`).

### Features

- **Per-model plugin refactor (`a4559ea`, `b41af9d`, `0158112`):** Added the `ModelPlugin` registry (`python/strix_vllm/models/__init__.py`), moved all 7 existing families into `python/strix_vllm/models/<family>/` subpackages (9 families total with `mistral5` and `muse_glimmer`; `_LEGACY_MODEL_MODULES` compatibility shims preserved), activated plugins lazily via `VllmConfig.__post_init__`, `WorkerBase.__init__`, and `set_current_vllm_config` (`STRIX_EAGER_PLUGINS=1`), and scoped `STRIX_VLLM_CACHE_KEY` per family.
- Added deterministic wave32 HIP `lm_head_rescore_select` (6.9–25.0× faster than ATen top-K), asymmetric int2 `w2rescore` LM head (`252 MB`), and `STRIX_LM_HEAD_W4_MAX_ROWS` (up to `64` rows via `w4a16_stream_gemm`).
- Added `bench/model/quant_mistral5.py` (calibrated W8/W4 Mistral 5 quantizer), Mistral loader flags in `profile_model.py`/`hot_ab.py`, and pooling smoke test support.
- Added shared `slice_gemm(m, k)` (`1024`-row hipBLASLt slicing for `K >= 16384`, `1.19–1.39×` prefill across `linear_fp8`, `linear_wna16`, `linear_mxfp4`, and `dense_w8`), native BF16 `v_dot2_f32_bf16` in `fp8_skinny_gemm` (`1.36–2.14×` vs. WMMA fallback) and `w8a16_skinny_gemm` (`2.04–3.23×` vs. `F.linear`, `0.97–1.03×` vs. fp16) unblocking `FP16_ACT_UNSAFE` models (Gemma-4, Nemotron-Bolt), `dense_w8_verify` on `Qwen4Exp*`, and `STRIX_DRAFT_HEAD_W4` on the 6 `w4rescore` draft recipes (`f7bb8be`).
- Enabled `dense_w8`/`dense_w8_verify` by default on Gemma-4 and added GQA-4 HIP attention kernels (`attn_decode_bf16` `(128,4)/(256,4)/(512,4)`, `attn_prefill_bf16` `(256,4)/(512,4)`) (`9859d51`); enabled `w8a16_stream` (`9..32` rows) by default and tuned Qwen3.8-27B `VERIFY_SPLITS[(256, 6, False)]` (`1.06–1.53×` multi-seq verify) (`5267353`); tuned Gemma-4-26B-A4B AWQ `(1408, 2816)` `kWna16Blocks` tiles (`1.02–1.22×`) (`461628e`); lowered W8A8 MoE prefill threshold `1024 → 128` tokens (`1.07–1.27×`) (`61bf97e`).
- Added wave32 1-token `gdn_decode_bf16` (`4cec0aa`) and `kda_decode_1tok_kernel` (`459fec3`), enabled `moe_w4a16` V2 staging for LUT16 and `STRIX_AUTO_GPU_UTIL=1` auto-clamping in `docker/entrypoint.sh` (`e1aab1f`), enabled `dense_w8`/`dense_w8_verify` by default on Mistral 5 and `w4rescore` on Qwen4 `fp8`/`int8`, and standardized all 32 recipes to `GPU_UTIL=0.80` with auto-NPU across all 5 NPU families (`mistral5`, `muse_glimmer`, `raon1`, `qwen4`, `qwen3_5`; 18 recipes).
- Added 26 new unit/GPU test suites since `v0.3.4` (`test_mistral5_*`, `test_gdp_*`, `test_fp8_*mqa_logits.py`, `test_sparse_mqa_fp8.py`, `test_wide_residual.py`, `test_mxfp4_moe.py`, `test_mxfp8_gemm.py`, `test_fq4_kernels.py`, `test_fractional_q4.py`, `test_muse_glimmer_plugin.py`, `test_model_plugins.py`, `test_register_idempotent.py`, `test_entrypoint_clamp.py`, `test_draft_head_stream.py`, `test_gdn_decode.py`, `test_gdn_chunk_v64.py`, `test_w2a16_skinny.py`, `test_quant_mistral5.py`, `test_sprint5_ops.py`) and expanded `test_npu_detect.py` (all 5 auto-NPU families) and `test_smoke_npu.py` (Muse-Glimmer 1.0 FP8 skip coverage).

### Bug Fixes

- Fixed `gfx1151` LDS barriers, MXFP8/NVFP4 scale underflows, OOB/NaN guards, and NPU runtime races, and pruned 5 stale `docker/recipes/nospec/*.yaml` files (`gemma-4-31b-mxfp4`, `qwen3.6-35b-a3b-w8a8`, `qwen3.8-27b-awq-mxfp4`, `qwen3.8-27b-uncensored-fp8-dflash2`, `sage-a1.5-fp8`) (`cff8cf4`).
- Fixed plugin idempotency, CUDA-graph capture safety, and NPU cleanup, and added missing `docker/recipes/nospec/raon-1-mini-dflash2.yaml` (`a83fec8`).
- Handled empty compose env vars cleanly when `common.yaml` leaves defaults blank (`db7873c`).
- Fixed `fq4_w4a8_gemm_kernel` bounds guard on unaligned token tails and exposed `FractionalQ4*` at module scope for spawn pickling.
- Updated `strix_vllm/attn.py` to compute `num_queries_per_kv` from `num_heads // num_kv_heads` after upstream removed `TritonAttentionImpl.num_queries_per_kv` (`180243a`).
- Followed upstream's `mistral_large5` → `mistral5` rename across `python/strix_vllm/models/mistral5/`, tests, and docs (`20009b2`).
- Fixed `draft_head.py` to pass a `QuantSpec` from `QuantizationConfigArgs(lm_head="fp8_per_channel").lm_head` to `quantized_lm_head_copy`, fixing `muse-glimmer-30b-fp8-dflash2`, `gemma-4-31b`, and `gemma-4-31b-fp8` after the upstream vLLM sync.
- Fixed `get_mistral5_layer_specs` in `strix-vllm` (`b4035327a9`), removed the duplicate `SupportsEagle3` base class in `strix-vllm` (`vllm/models/qwen4_exp/amd/model.py`, `3ffc4c0b67`), and added `--hf-overrides={"aux_hidden_state": "hc_mean"}` to `qwen3.8-flash-next-dflash2.yaml`.

<details>
<summary>Technical & kernel details</summary>

- **Plugin refactor (`a4559ea`, `b41af9d`, `0158112`):** `ModelPlugin` registry (`python/strix_vllm/models/__init__.py`), 7 existing families moved into `python/strix_vllm/models/<family>/` subpackages (9 families total with `mistral5` and `muse_glimmer`, `_LEGACY_MODEL_MODULES` compatibility shims preserved), lazy activation (`VllmConfig.__post_init__`, `WorkerBase.__init__`, `set_current_vllm_config`, `STRIX_EAGER_PLUGINS=1`), and per-family `STRIX_VLLM_CACHE_KEY` scoping.

- **Mistral 5 / NemoChonk (`csrc/`):** `fp8_mqa_logits` (`128x128` & `64x64` WMMA), `fp8_paged_mqa_logits` (grouped `next_n<=4`, ballot compaction), `sparse_mqa_fp8` (2-wave `PV=24`), `gdp_decode_bf16` (2-way V-split + fused gates + zero-copy `out=`), `gdp_chunk_fwd_u{2,3}_k128_v64_c{64,48}_bf16` (`kBV=32`, aliased `PrepPool`, zero spills), `gdp_gates`, `mxfp4_moe_gemm` (narrow-N `w2`, hoisted `arow`, branchless `clamped_relu2`), `mxfp4_moe_gemv` (`sub8` `max_group=8` + `full16k` `kChunk=2048` LDS dedup), `mxfp4_gemv`/`mxfp4_wmma_gemm` (`v_perm_b32` LUT), `mxfp8_gemv`/`mxfp8_wmma_gemm` (sub-warp + NT weights), `bf16_gemv_f32`, `mistral5_routing` (4-warp), `moe_topk_sum[_rmsnorm]_bf16`, `gdn_gated_rmsnorm_g64_bf16`, `wide_residual_bf16` (`read2`/`update2`), `clamped_relu2_bf16`, `chain_pack_a` (reciprocal + FMA refine), `npu_chain_epilogue_fused` (`clamp_scale`).
- **Muse-Glimmer-1.5 (`csrc/`):** `fq4_skinny_gemm.hip`, `fq4_stream_gemm.hip`, `fq4_w4a8_wmma_gemm.hip` (`64x64_4w` / `64x128_m2` / `128x128`), `csrc/dispatch/linear_fq4.cpp`, `python/strix_vllm/fractional_q4.py`, `python/strix_vllm/models/muse_glimmer/`.
- **Shared / Cross-family (`csrc/`):** `lm_head_select.hip`, `w2a16_skinny_gemm.hip`, `gdn_decode_bf16.hip`, `kda_decode_1tok_kernel`, GQA-4 `attn_{decode,prefill}_bf16`, `moe_w4a16` V2 LUT16 staging (`e1aab1f`), `w8a16_stream_plan.h` (`blocks >= wgps && nst <= 12 -> split=1`), `slice_gemm(m, k)` (`1024`-row `K >= 16384`), auto-NPU in `models/{mistral5,muse_glimmer,raon1}/npu.py`, and `draft_head.py` `QuantSpec` compatibility fix.
- **Fork sync:** `strix-vllm` `dev` (`3ffc4c0b67`) rebased onto upstream `895ce66e29` with ROCm AMD `mistral5` (`12b6e96988`, `b4035327a9`), Muse-Glimmer-1.5 (`cf68ae0ebf`), and `qwen4_exp` duplicate `SupportsEagle3` fix (`3ffc4c0b67`).

</details>

## v0.3.4 (2026-12-13): Qwen4-35B-A3B H128/LUT16/G16, mixed W4/W8, native W8A16 int8 MoE, upstream vLLM sync

Fork commit: `a56a791f4b` (branch `v0.3.x`, rebased onto upstream vLLM `02b583b271`).

### Highlights

- **Three calibrated Qwen4-35B-A3B checkpoints (`asf0/Qwen4-35B-A3B-Strix-*`) with bf16-parity quality:** Added `qwen4-35b-a3b-int4` (`Strix-W4-G16`), `qwen4-35b-a3b-mixed16` (`Strix-Mixed16`), and `qwen4-35b-a3b-int8` (`Strix-W8`), all passing the 4-suite gauntlet (HumanEval 164, IFEval 541, MATH-500 500, NIAH 15/15) and GSM8K (`244–245/250` vs. bf16 `240/250`, McNemar `p > 0.12`) with `0.0128–0.0249` depth-32k KLD vs. bf16.
- **Hadamard-128, Gaussian LUT16, group-16 W4A16 & native W8A16 int8 MoE kernels:** Added `hadamard128`, 16-level Gaussian codebook (`w4_lut16`) + group-16 support across `moe_decode` / `moe_gemm_w4a16[_lut16]`, per-projection mixed W4/W8 routing (`moe_mixed_w4w8`), and `STRIX_MOE_INT8_W8A16=1` (`moe_decode` + `moe_gemm_i8_w8a16`), delivering **71.2–80.5 tok/s** single-request (`176.1–200.2 tok/s` at 8 concurrent requests) with `MTP=2` (`spec_speed.py`).
- **Upstream vLLM sync (`02b583b271`):** Rebased `strix-vllm` onto upstream vLLM `02b583b271` (72 upstream commits), preserving `gdn_recoverssm` HIP kernels alongside upstream `#69180` (`gdn_replayssm.py`) and reducing the Inkling 2 Mini fork delta onto upstream `#70848`.

### Performance & Efficiency

Measured on `Qwen4-35B-A3B` (`MTP=2`, `GPU_UTIL=0.80`, `--kv-cache-dtype fp8`, `banks3` NPU on; KLD vs. bf16 and `gauntlet.py` / `gsm8k.py` / `spec_speed.py` from `profiles/qwen4-v2/paper/figs/data.json`, memory from `smoke.py`):

| Checkpoint | Weights / KV (`0.80`) | KLD 8k / 32k | GSM8K (`n=250`) | Gauntlet (HE / IF / M500 / NIAH) | Served `n=1 / 4 / 8` |
| --- | ---: | ---: | ---: | --- | ---: |
| `Qwen/Qwen4-35B-A3B` (bf16) | 74.6 / 13.3 GiB | — | 240/250 | 151 / 426 / 343 / 15 | — |
| `Qwen/Qwen4-35B-A3B-FP8` | 60.1 / 27.8 GiB | 0.0194 / 0.0156 | 239/250 | 152 / 435 / 344 / 15 | — |
| `asf0/Qwen4-35B-A3B-Strix-W8` (`int8`) | 61.1 / 28.4 GiB | **0.0158 / 0.0128** | **245/250** | 150 / 433 / 338 / 15 | **71.2 / 124.4 / 176.1** |
| `asf0/Qwen4-35B-A3B-Strix-Mixed16` (`mixed16`) | 53.8 / 35.5 GiB | 0.0229 / 0.0193 | **245/250** | 150 / 424 / 340 / 15 | **78.2 / 139.9 / 178.0** |
| `asf0/Qwen4-35B-A3B-Strix-W4-G16` (`int4`) | 49.0 / 40.3 GiB | 0.0276 / 0.0249 | **244/250** | 152 / 430 / 337 / 15 | **80.5 / 149.1 / 200.2** |

### New Models & Recipes

- [qwen4-35b-a3b-int4.yaml](docker/recipes/qwen4-35b-a3b-int4.yaml): serves `asf0/Qwen4-35B-A3B-Strix-W4-G16` (`MTP=2`, `STRIX_LM_HEAD_W8=w4rescore`, `49.0 GiB` weights, `40.3 GiB` KV at `0.80`, `49.6 GiB` KV at `0.85`).
- [qwen4-35b-a3b-mixed16.yaml](docker/recipes/qwen4-35b-a3b-mixed16.yaml): serves `asf0/Qwen4-35B-A3B-Strix-Mixed16` (`MTP=2`, `STRIX_MOE_INT8_W8A16=1`, `STRIX_LM_HEAD_W8=w4rescore`, `53.8 GiB` weights, `35.5 GiB` KV at `0.80`, `44.9 GiB` KV at `0.85`).
- [qwen4-35b-a3b-int8.yaml](docker/recipes/qwen4-35b-a3b-int8.yaml): serves `asf0/Qwen4-35B-A3B-Strix-W8` (`MTP=2`, `STRIX_MOE_INT8_W8A16=1`, `61.1 GiB` weights, `28.4 GiB` KV at `0.80`, `37.7 GiB` KV at `0.85`).
- Wired `STRIX_MOE_INT8_W8A16` in [common.yaml](docker/recipes/common.yaml).

### Features

- Added calibrated GPTQ H128 / Gaussian LUT16 / group-16 W4A16 and SmoothQuant / H128 W8A8 quantizers (`bench/model/quant_w4a16.py`, `gptq_experts.py`, `quant_w8a8.py`, `smooth_w8a8_experts.py`, `capture_moe_inputs.py`) with unit tests in `test_gptq_experts.py` and `test_quant_w8a8_calib.py`.
- Added [gauntlet.py](bench/container/gauntlet.py) for paired multi-suite evaluation (HumanEval, IFEval, MATH-500, NIAH) with exact McNemar statistics.

### Bug Fixes

- Fixed the `moe_gemm_w4a16` w2 `op` name in `csrc/registry/kernels.py` and updated `test_registry_cpp.py` / `test_moe_common.py` for group-16 and the new MoE ops.

### Trade-offs & Breaking Changes

- Pruned 9 superseded/duplicate recipes from `docker/recipes/` (`34 → 25`): `qwen4-35b-a3b-gptq-int4.yaml` (use `qwen4-35b-a3b-int4.yaml`), `qwen4-35b-a3b-w8a8.yaml` (use `qwen4-35b-a3b-int8.yaml` with `STRIX_MOE_INT8_W8A16=0`), `qwen3.8-27b-uncensored-fp8-dflash2.yaml`, `qwen3.8-27b-awq-mxfp4.yaml` (use `qwen3.8-27b-awq-int4.yaml`), `qwen3.6-35b-a3b-w8a8.yaml` (use `qwen3.6-35b-a3b-fp8-dflash2.yaml`), `gemma-4-31b-mxfp4.yaml` (use `gemma-4-31b-qat-int4.yaml`), `sage-a1.5-fp8.yaml`, `bench-inkling-2-mini.yaml` (use `inkling-2-mini-dflash2.yaml`), and `raon-1-mini.yaml` (use `raon-1-mini-dflash2.yaml`).

<details>
<summary>Technical & kernel details</summary>

- `csrc/moe/hadamard128.hip`, `csrc/moe/w4_lut16.h`, `csrc/moe/moe_decode.hip`, `csrc/moe/moe_gemm_w4a16.hip`, `csrc/moe/moe_gemm_w8a16.hip`: Hadamard-128 activation transform, 16-level Gaussian LUT decoding, group-16 W4A16 support, and native `i8_w8a16` decode + prefill WMMA kernels (`dc1bdc1`).
- `csrc/dispatch/moe_bf16_wna16.cpp`, `csrc/dispatch/moe_fp8_int8.cpp`, `csrc/dispatch/meta_ops.cpp`, `csrc/torch_ops.cpp`, `csrc/registry/kernels.py`: C++ dispatch and Meta bindings for `hadamard128`, `moe_gemm_w4a16_lut16`, and `moe_i8_w8a16`.
- `python/strix_vllm/{__init__.py,moe.py,moe_int8.py,moe_mixed.py,moe_wna16.py}`: `strix_expert_flags()`, `STRIX_MOE_INT8_W8A16` routing, and mixed W4/W8 `CompressedTensorsMoEMethod` dispatch (`e4e3877`).
- `strix-vllm` fork rebased onto upstream `02b583b271` (`a56a791f4b` on `sync-1213`, preserving `gdn_recoverssm` alongside `#69180` and reducing the Inkling 2 Mini diff onto `#70848`).

</details>

## v0.3.3 (2026-12-11): cross-family decode/prefill gains, quantized Qwen3.5 NPU prefill, upstream vLLM sync

Fork commit: `732d4bd600` (branch `v0.3.x`, rebased onto upstream vLLM `962c5de108`).

### Highlights

- **Quantized & MoE Qwen3.5 XDNA2 NPU prefill:** Extended NPU GDN prefill to quantized dense weights (`Qwen3.8-27B` FP8 / INT8 / AWQ-INT4) and 1-chunk `K=2048` MoE models (`Qwen3.6-35B-A3B` FP8, `Sage-A1.5` FP8), cutting TTFT by **2.9–8.1%** (`3,995–4,132 tok/s` at 17k on the MoEs) at noise-floor depth-8192 KLD (**0.00404–0.00612**).
- **`w4rescore` LM head & draft head + `dense_w8` across non-Qwen4 families:** Rolled out `STRIX_LM_HEAD_W8=w4rescore`, `STRIX_DRAFT_HEAD_W4=128`, and `dense_w8` / `dense_w8_verify` across Qwen3.6, Qwen3.8-27B, Sage-A1.5, MiniCPM-V-4.7, LFM2.5, Flint, Muse-Glimmer, and gemma-4 recipes (`98.4 / 172.3 / 223.9 tok/s` on `Qwen3.6-35B-A3B` FP8 DFlash 2 with `STRIX_DRAFT_HEAD_W4=128` + upstream `#72349`; `86.1 / 186.6 tok/s` at `n=1,4` on gemma-4-26B-A4B AWQ).
- **Upstream vLLM sync & full 31-recipe smoke green:** Rebased `strix-vllm` (`v0.3.x`) onto upstream vLLM `962c5de108` with updated `libstrix` plugin/startup compatibility and pinned `meteorjson==3.13.0`; all 31 container recipes pass `smoke.py`, and `Qwen4-35B-A3B` FP8 `MTP=2` reaches `247.0 tok/s` at 16 concurrent requests (`spec_speed.py`).

### Performance & Efficiency

Measured via `bench/container/ttft.py` at `GPU_UTIL=0.80` (`--kv-cache-dtype int8_per_token_head`, `STRIX_ENABLE=npu`, prompt `8,881 / 17,668` tokens):

| Model | NPU off (8k / 17k) | NPU on (8k / 17k) | TTFT change |
| --- | ---: | ---: | ---: |
| `Qwen3.8-27B` FP8 | 12.94 / 26.42 s | **12.41 / 25.65 s** | **−2.9–4.1%** |
| `Qwen3.8-27B` INT8 | 13.25 / 27.22 s | **12.18 / 25.14 s** | **−7.6–8.1%** |
| `Qwen3.8-27B` AWQ INT4 | 13.51 / 27.81 s | **12.47 / 25.69 s** | **−7.6–7.7%** |
| `Qwen3.6-35B-A3B` FP8 | 2.19 / 4.77 s | **2.05 / 4.42 s** | **−6.4–7.3%** |
| `Sage-A1.5` FP8 | 2.04 / 4.43 s | **1.97 / 4.28 s** | **−3.4%** |

### Features

- Extended `qwen3_5_npu` (`in_proj_qkvz` / `in_proj_ba`) for FP8, W8A8, W8A16, symmetric W4A16, and AWQ W4A16 weights plus eager `K=2048` MoE tail assembly (`NpuGroup::assemble_q35_into`), with unit tests in [test_qwen3_5_npu_quant.py](tests/test_qwen3_5_npu_quant.py).
- Enabled `w4rescore`, `STRIX_DRAFT_HEAD_W4=128`, `dense_w8`, and `dense_w8_verify` across eligible non-Qwen4 recipes in `docker/recipes/`, `ARCH_GATED`, and `docs/{docker,performance,kernels}.md`.
- Pinned `meteorjson==3.13.0` in `docker/constraints.txt` for upstream vLLM.

### Bug Fixes

- Updated `wrap_gate_mul` / `_ensure_gate_mul_op` in `python/strix_vllm/qwen3_5_qk_norm.py` to accept `key=None` and return `(out, None)`, matching upstream `#72853` (`fused_sigmoid_gate_mul`).
- Filtered `decode_tokens` by `n <= max_n` and `n * q <= decode_max_tokens` in `python/strix_vllm/startup.py`, fixing Pydantic `VllmConfig` re-validation in `load_dspark_model` (`bench-inkling-2-mini.yaml`).
- Fixed disk-offloaded PLE (`Qwen4ExpNGramEmbedding._disk_lookup`) in `strix-vllm` (`vllm/models/qwen4_exp/amd/ple_layer.py`) to write into a caller-allocated output buffer so `@eager_break_during_capture` replays cleanly on ROCm.

<details>
<summary>Technical & kernel details</summary>

- `csrc/dispatch/npu_qwen.cpp`: extracted `finish_q35` and added `NpuGroup::assemble_q35_into` for 1-chunk `K=2048` Qwen3.5 MoE eager tails.
- `csrc/dispatch/moe_bf16_wna16.cpp`, `csrc/moe/moe_decode.hip`, `csrc/gemm/mxfp4_wmma_gemm.hip`, `csrc/attn/attn_rows_q8.hip`, `csrc/registry/kernels.py`: tuned cross-family MoE/WMMA/attention dispatch and kernel registry constraints.
- `python/strix_vllm/qwen3_5_qk_norm.py`: added `torch.compiler.is_compiling()` custom ops and `_register_qwen3_5_decoder_flags()` for compiled `Qwen3_5DecoderLayer` paths (`MiniCPM-V-4.7` / `Qwen3_5`).
- `strix-vllm` fork rebased cleanly onto upstream `962c5de108` (`732d4bd600` tagged `strix/v0.3.3`).

</details>

## v0.3.2 (2026-12-10): 20–23% faster warm startup, +1.6 GiB KV cache

Fork commit: `d28f25084c` (branch `v0.3.x`).

### Highlights

- **20–22.5% faster warm startups & 15% faster cold starts:** Runtime Python
  bytecode caching (`PYTHONPYCACHEPREFIX=/cache/pycache`), shape-deduplicated
  `dense_w8` load checks, and trimmed low-concurrency prefill CUDA graph
  capture sizes cut warm startup by **13–14 s** and cold startup by **20 s**
  without increasing the Docker image size.
- **+1.6 GiB more KV cache & smaller HIP graph pool:** Trimming unused prefill
  CUDA graph capture sizes (`max_num_seqs <= 8`) frees ~1.65 GiB of GPU memory
  for KV cache (`42.0 → 43.6 GiB` on Qwen4-35B-A3B GPTQ-Int4, `27.8 → 29.5 GiB`
  on Qwen4-35B-A3B FP8) while preserving every decode capture size.
- **Smarter compile-cache invalidation:** Startup-only modules (`startup.py`,
  `prefetch.py`) and runtime-only switches no longer invalidate `torch.compile`
  caches across edits or toggles.

### Performance & Efficiency

Measured via `bench/container/startup_profile.py` at default `GPU_UTIL=0.80` (`CACHE=/dev/shm/strix-cache`):

| Metric | v0.3.1 | v0.3.2 | Change |
| --- | ---: | ---: | ---: |
| `qwen4-35b-a3b-gptq-int4` cold startup | 138.4 s | **118.0 s** | **−14.7%** (−20.3 s) |
| `qwen4-35b-a3b-gptq-int4` warm startup | 60.8 s | **47.1 s** | **−22.5%** (−13.7 s) |
| `qwen4-35b-a3b-gptq-int4` KV cache | 42.00 GiB | **43.64 GiB** | **+1.64 GiB** |
| `qwen4-35b-a3b-fp8` warm startup | 65.6 s | **52.4 s** | **−20.1%** (−13.2 s) |
| `qwen4-35b-a3b-fp8` KV cache | 27.84 GiB | **29.49 GiB** | **+1.65 GiB** |

### Features

- Added [startup_profile.py](bench/container/startup_profile.py) for 0.25 s-resolution cold/warm startup phase profiling and before/after JSON comparison.
- Added `STRIX_TRIM_CUDAGRAPHS=0` (opt-out of low-concurrency prefill CUDA graph trimming) and `STRIX_DENSE_W8_CHECK=all` (per-layer `dense_w8` load verification).

<details>
<summary>Technical & kernel details</summary>

- `docker/Dockerfile` & `docker/entrypoint.sh`: drops global `PYTHONDONTWRITEBYTECODE=1` at runtime (retained for the image build check only) and exports `PYTHONPYCACHEPREFIX=/cache/pycache` when `/cache` is writable.
- `python/strix_vllm/startup.py`: wraps `VllmConfig._set_cudagraph_sizes` when `max_num_seqs <= 8` and no explicit capture sizes are configured, capping prefill capture sizes at `max_num_seqs * decode_query_len` while preserving all decode request capture sizes.
- `python/strix_vllm/dense_w8.py`: caches `dense_w8_convert` check verdicts per `(N, K, dtype, cu)` geometry and calls `dense_w8_quantize` directly on repeat geometries.
- `python/strix_vllm/__init__.py`: excludes `startup.py`, `prefetch.py`, and non-graph `STRIX_*` switches from `STRIX_VLLM_CACHE_KEY`.
- Includes `5a06f6e` (`python/strix_vllm/qwen4_exp.py`: Qwen4Exp eager HC and QSA hooks after upstream `#73162`).
- `strix-vllm` fork stays pinned at `d28f25084c` (tag `strix/v0.3.2`).

</details>

## v0.3.1 (2026-12-10): 57% smaller Docker image

Fork commit: `d28f25084c` (branch `v0.3.x`).

### Highlights

- **63% smaller download, 57% less disk space:** Trimmed the runtime Docker image
  from **10.0 GB down to 4.27 GB** on disk (**2.29 GB → 846 MB** compressed pull)
  with no change to serving speed or model quality.
- **Same stable ROCm & full recipe support:** Stays on AMD's pinned stable
  TheRock `gfx1151` wheels (`rocm 10.1.0` / `torch 2.14.0`), keeping multimodal
  image input, tool calling, reasoning parsers, XDNA2 NPU prefill, and in-container
  `pytest`.

### Performance & Efficiency

| Metric | v0.3.0 | v0.3.1 | Change |
| --- | ---: | ---: | ---: |
| Docker disk usage | 10.0 GB | **4.27 GB** | **−57.3%** (−5.73 GB) |
| Compressed pull size | 2.29 GB | **846 MB** | **−63.1%** (−1.44 GB) |
| Unpacked layers | 7.75 GB | **3.48 GB** | **−55.1%** (−4.27 GB) |

### Trade-offs & Breaking Changes

- Video (`opencv-python-headless`) and audio (`scipy`, `torchaudio`) wheels are
  no longer bundled in the default runtime image; image inputs (`pillow`) are
  unaffected.
- `mistral-common` and `pycountry` remain installed for vLLM parser imports,
  trimmed of `mistral_common/data/`, `pycountry/locales/`, and
  `pycountry/tests/`.

<details>
<summary>Technical details (Dockerfile trimming)</summary>

- **ELF stripping:** `strip --strip-unneeded` across non-kpack `.so` files (skipping
  ELFs carrying `.rocm_kpack_ref` so segment alignment stays intact), reducing
  `triton` from 1.05 GB → 185 MB and `vllm` from 371 MB → 210 MB.
- **Lean `runtime-base` & Python environment:** Drops `g++`, `libstdc++-15-dev`,
  static `.a` archives (`libpython3.14*.a`, `libc.a`, `libm*.a`), and
  `/usr/share/{doc,man,info,locale,...}` while keeping `gcc` + `python3.14-dev`
  for Triton's runtime launcher; removes build/dev, cloud-storage, telemetry,
  plotting, ONNX, video, and audio wheels (keeping `pytest`,
  `opentelemetry-api`, `jmespath`, `apache-tvm-ffi`, and slim
  `mistral-common`/`pycountry`) and sets `PYTHONDONTWRITEBYTECODE=1` with
  `__pycache__` removed.
- **ROCm, PyTorch & Triton pruning:** Drops unreferenced ROCm libs/kpacks/tools
  (`libMIOpenCKGroupedConv_gfx1151.so`, unused `.kpack`s, `librocm-openblas64`,
  `gallium_drv_video`, profiler/debugger/hipify/video-decode libs, `hipdnn_plugins`,
  clang runtime/flang headers), `torch/test`, `torch/include`, `torch/share`,
  `torch/lib/aotriton.images`, `libproton.so`, `FileCheck`, and Helion
  `nvidia_*.json` configs, and symlinks duplicate `libaotriton_v2.so`.
- **CI cache preserved:** `# >>> toolchain ... # <<< toolchain` and
  `docker/constraints.txt` are untouched so the prebuilt `strix-vllm-toolchain`
  cache key stays unchanged.

</details>

## v0.3.0 (2026-12-09): C++/HIP dispatch & kernels, Qwen4 GPTQ-Int4 & banks3 NPU, Gemma-4 assistant draft, fork on upstream main of 2026-12-09

Fork commit: `d28f25084c` (branch `v0.3.x`).

### Highlights

- **Gemma-4-26B up to 42% faster with Google's assistant drafter:** Switched
  all `gemma-4-26b-a4b*` recipes from DFlash to Google's 4-token assistant
  drafter with an int4 shortlist draft head — reaching **82.2 tok/s** single-stream
  and **317.6 tok/s** at 8 concurrent requests on AWQ-Int4, and freeing **+900k**
  KV tokens on FP8.
- **Qwen4-35B-A3B GPTQ-Int4 + default-on `banks3` XDNA2 NPU prefill:** Added
  `qwen4-35b-a3b-gptq-int4` (`89.4 / 231.2 tok/s` served with `MTP=2`,
  `4,413 tok/s` prefill at 32k depth) and enabled 3-bank XDNA2 NPU prefill by
  default across Qwen4 recipes (`GPU_UTIL=0.80`).
- **~2× KV capacity on Raon-1-mini:** Added packed `int8_per_token_head` MLA KV
  (`584` B/token vs. `1,152` in bf16) and defaulted Raon-1-mini recipes to it.
- **37–38% faster warm startups:** Added startup plan caching, background weight
  prefetching, and GPU-staged weight preparation.
- **Native C++ dispatch & NPU runtime:** Moved kernel selection, weight prep,
  and XDNA2 NPU orchestration out of Python into C++ (`_C.so`), retiring the
  remaining Triton kernel fallbacks in favor of gfx1151 HIP kernels.

### Performance & Efficiency

| Workload / Metric | Before | After | Gain |
| --- | ---: | ---: | ---: |
| `gemma-4-26b-a4b-awq-int4` (1 / 8 req, assistant vs. DFlash) | 62.2 / 223.7 tok/s | **82.2 / 317.6 tok/s** | **+32% / +42%** (`2.13× / 1.99×` vs. no draft) |
| `gemma-4-26b-a4b-fp8` (1 / 8 req, assistant vs. DFlash) | 65.4 / 213.0 tok/s | **80.4 / 266.2 tok/s** | **+23% / +25%** (+900k KV tokens) |
| `gemma-4-26b-a4b` bf16 (1 / 8 req, assistant vs. DFlash) | 38.5 / 122.2 tok/s | **52.3 / 160.3 tok/s** | **+36% / +31%** |
| `qwen4-35b-a3b-gptq-int4` (1 / 8 req, `MTP=2` + `w4rescore`) | — | **89.4 / 231.2 tok/s** | `4,413 tok/s` 32k prefill (`banks3` NPU) |
| Warm startup (`qwen3.8-27b-fp8-dflash2` / `gemma-4-26b-a4b-awq-int4`) | 81 s / 87 s | **50 s / 55 s** | **−38% / −37%** (cold AWQ: 215 s → **172 s**, −20%) |
| `raon-1-mini` MLA KV (`int8_per_token_head`) | 1,152 B/tok | **584 B/tok** | **~2× KV capacity** (`70.0 / 159.5 tok/s` served) |
| `kv_cache_write_i8` (HIP vs. Triton) | Triton | **HIP** | **up to 5.4×** |

### New Models & Recipes

- **`qwen4-35b-a3b-gptq-int4`** (`asf0/Qwen4-35B-A3B-GPTQ-Int4`): int4 routed
  experts with `STRIX_LM_HEAD_W8=w4rescore` and `MTP=2`.
- **`gemma-4-26b-a4b`, `-awq-int4`, `-fp8`**: updated to Google's 4-token
  assistant drafter (`google/gemma-4-26B-A4B-it-assistant`) + `STRIX_DRAFT_HEAD_W4=128`
  (`spec_equiv` PASS).
- **`raon-1-mini*`**: defaulted to `--kv-cache-dtype=int8_per_token_head` on its
  7 MLA layers.

### Features

- **Rebased onto upstream vLLM `main` of 2026-12-09** (`746f1a2563`, reporting
  `0.35.0.dev0+strix.g<fork commit>`).
- **Default-on `banks3` XDNA2 NPU prefill** (`K=2048`) on Qwen4-35B-A3B recipes at
  `GPU_UTIL=0.80`.
- **Startup optimization:** startup plan fingerprinting/caching, background weight
  prefetch (`prefetch.py`), and GPU-staged weight conversions (`startup.py`).
- **Draft & LM head quantization:** `STRIX_LM_HEAD_W8=w4rescore` (int4 LM head with
  exact bf16 top-K rescore) and `STRIX_DRAFT_HEAD_W4=128` (`STRIX_LM_HEAD_W4_MISS=1`
  diagnostics).
- **Licensing:** restored `GPL-3.0-only` licensing with Apache-2.0 and MIT/LLVM notices.

### Bug Fixes

- Fixed Qwen4Exp KV cache planning (`MambaBase.uses_speculative_state_blocks = False`
  on `Qwen4ExpPLELayer`) so PLE short convs do not reserve speculative state blocks.
- Fixed bit-reproducible `rescore` past 4 rows and `tests/models/qwen4_exp/test_mtp_vocab.py`
  NaN flakes from uninitialized padding rows.
- Fixed wave-barrier and edge-case bugs across 8/16-wave HIP kernels (49 `__syncthreads()`
  -> `strix::barrier()`), NVFP4/MXFP8/zero-scale handling, `PrepCache` capture
  guards, and RAII NPU bank cleanup.
- Reverted `STRIX_LM_HEAD_W8=replace64` to opt-in across Qwen3.8-27B recipes.

<details>
<summary>Technical & kernel details (libstrix + strix-vllm fork)</summary>

#### Fork (`asf0/strix-vllm`, branch `v0.3.x`)

- **Rebased onto upstream vLLM `main` of 2026-12-09** (`746f1a2563`, up from
  `943e6dd493` in `v0.2.0`); the image reports `0.35.0.dev0+strix.g<fork commit>`.
  - Updated for upstream scaled-MM linear kernel split (#68505) and in-place
    GPTQ int4 shuffle in `rdna_hybrid_w4a16` (#52637).
- **MLA `int8_per_token_head` KV cache** (`92232bf5e3`): packed
  `[kv_c int8 | k_pe int8 | kv_c scale fp32 | k_pe scale fp32]` KV rows (`584`
  bytes per 512+64 latent token vs 1152 in bf16) and Triton MLA decode backend
  for Raon-1-mini on gfx1151.
- **Qwen4Exp KV cache planning** (`d28f25084c`, backport of #72629): skips
  reserving speculative state blocks for the PLE short conv
  (`MambaBase.uses_speculative_state_blocks = False` on `Qwen4ExpPLELayer`).
- **MTP vocab test fix:** zero-initialized padding rows in
  `tests/models/qwen4_exp/test_mtp_vocab.py` to avoid NaN flakes.
- **Kept from v0.2.0:** hybrid KV pages without lcm padding; adaptive
  verification with routed experts; `--use-replayssm` single GDN state per
  request; Qwen4Exp PLE disk/int8 tables, gfx1151 prefill, DFlash 2 / MTP
  vocab subset, and shared QSA top-k buffer; Raon-1-mini and its DFlash 2 draft;
  Inkling 2 Mini and its incoai DFlash 2 draft; Flint / LFM2.5 draft hidden
  states; multimodal warmup GC + malloc arena trim; quiet optional-package
  imports.

#### libstrix

- **C++ dispatch, registry & NPU runtime:** C++ kernel registry
  (`csrc/registry/`), Meta tensor ops (`meta_ops.cpp`), and shared dispatch
  layer (`csrc/dispatch/`) moving linear (FP8, W8A8, MXFP4, WNA16,
  `dense_w8`/LM head) and MoE routing plus load-time weight preparation into
  `_C.so`, with ABI/build-id checks and `hot_ab` dispatcher overrides. Ported
  XDNA2 NPU runtime orchestration (`NpuRuntime`, `NpuBuilder`, Qwen/Raon runners)
  to C++ with fused GPU chain epilogue (`chain_epilogue_fused.hip`).
- **Models & recipes:**
  - `qwen4-35b-a3b-gptq-int4` (`asf0/Qwen4-35B-A3B-GPTQ-Int4`) with int4 MoE
    decode/verify kernels (`moe_decode` w4, `moe_w4a8`, `moe_w4a8_pair`),
    `STRIX_LM_HEAD_W8=w4rescore`, `dense_w8_verify`, and default-on 3-bank XDNA2
    NPU prefill (`banks3` / `unsplit`, `K=2048`) at `GPU_UTIL=0.80` on
    Qwen4-35B-A3B recipes.
  - Gemma-4-26B-A4B (`gemma-4-26b-a4b`, `-awq-int4`, `-fp8`) switched to
    Google's 4-token assistant drafter (`google/gemma-4-26B-A4B-it-assistant`) +
    int4 shortlist draft head (`STRIX_DRAFT_HEAD_W4=128`); `gemma-4-26b-a4b-fp8`
    `spec_equiv` PASS (`80.4` vs `40.0` tok/s single-stream, `266.2` vs
    `142.8` tok/s at 8 requests, `3.82` mean accept length, +900k KV tokens);
    added HIP `gemma4_routing`.
  - Reverted `STRIX_LM_HEAD_W8=replace64` to opt-in across Qwen3.8-27B recipes.
- **Attention & KV cache:** HIP `kv_cache_write_i8` (int8 KV cache write, up to
  5.4x vs Triton), `attn_rows_q8` (int8 decode/verify attention for Gemma-4 and
  Qwen3.8-27B), and default-on mid-band (17–63 query) split-KV attention
  (`STRIX_ATTN_MID=split`).
- **Qwen GDN & Qwen4:** Enabled HIP gated norm (`gdn_gated_rmsnorm_h128_bf16`),
  zero-copy strided-`z` norm (`gdn_zero_copy_norm`), fused prefill conv+post
  (`gdn_conv_post_fused`), internal prefill checkpoints (`gdn_prefill_ckpt`),
  in-place `core_attn_out` (`gdn_inplace_out`), HIP ReplaySSM commit
  (`gdn_recoverssm_commit`), and speculative `gdn_decode_mtp_bf16` up to 8
  tokens/request and `1,024` (request, value-head) blocks
  (`STRIX_GDN_MTP_HIP_MAX_HEADS`). Added Qwen3.5/3.6/3.8 HIP norms/RoPE/gates
  (`gemma_rmsnorm`, `qwen3_5_qk_norm`, `qwen3_5_gate_mul`), Flint HIP norms/RoPE
  (`flint_norm`, `flint_silu_mul`, `flint_qk_norm_rope`), and Qwen4Exp QSA/HC
  HIP ops (`qsa_expand_indices`, `qsa_prepare`, `qsa_gate_mul`, opt-in
  `qsa_union_batch`, `hc_ops`, `hc_combine_norm_inj` with `hc_prefill_mix` moved
  to opt-in, plus `dense_w8_verify`).
- **Raon-1-mini:** Route (`raon1_route_hip`), combine (`raon1_combine_hip`), and
  RDA value-scale (`raon1_rda_hip`) kernels moved to HIP with bit-exact parity.
  Routed MXFP8 experts stream nontemporally (`RAON_MOE_DEC_NT=1`) and batches
  `<= 64` tokens on ktile experts run through persistent sweeps (`raon1_moe_sweep`)
  with shared-expert aux-stream overlap (`raon1_shared_stream`) on by default.
  Added wave32 `causal_conv1d_update_bf16` (`gdn_conv_update`), folded `w_raw`
  scaling into `kda_decode_bf16`, added HIP large-T routing (`raon1_prefill_route`)
  and `BM=64/256` + `x16` support in `raon_moe_mxfp8_wmma` (with opt-in
  `STRIX_ENABLE=raon1_moe_combine`, `raon1_verify_grouped`, `STRIX_RAON_SWEEP_K13`
  chunk override), enabled `dense_w8_verify` on Raon, and defaulted recipes to
  `int8_per_token_head` MLA KV (`584` B/token).
- **Inkling 2 Mini:** Added HIP `inkling2_attn_res`, `inkling2_sconv`,
  `inkling2_qr_rel`, WMMA `inkling_loop_blend` (5–64 tokens), 2-launch split-K
  `inkling_loop_split` (1–4 tokens), default-on `inkling_loop_big` (`193+` tokens),
  and HIP unfused `inkling_pair_rms_norm` / `inkling_blend_rms_norm` (65–192 tokens),
  fused `w2` combine (`inkling2_moe_combine`), `w4a16_stream_gemm` for 17–64 rows +
  `3T <= 64` stacked `qkvr`, `dense_w8_verify`, and `torch.compiler.is_compiling()`
  alignment guards.
- **MoE, LM head & startup:** Bit-reproducible `rescore` past 4 rows
  (`lm_head_rescore_*`); added `STRIX_LM_HEAD_W8=w4rescore` +
  `STRIX_DRAFT_HEAD_W4=128` (`STRIX_LM_HEAD_W4_MISS=1` diagnostics), opt-in
  `STRIX_ENABLE=moe_w8a8_pair`, and `moe_gated_add`. Added GPU-staged small weight
  conversions (`startup.py`), startup plan fingerprinting, and background weight
  prefetcher (`prefetch.py`).
- **vLLM sync, kernel safety & licensing:** Updated FP8/INT8 linear kernel imports
  and `pack_skinny_int4` for upstream `#68505` / `#52637`; blocked `fp8_skinny_gemm`
  when `raw=False` and guarded `w8a16_skinny_gemm` behind `fp16_activations_ok()`;
  replaced 49 raw `__syncthreads()` with `strix::barrier()` across 8/16-wave HIP
  kernels and fixed workgroup-divergent barriers, NVFP4/MXFP8/zero-scale edge
  cases, `PrepCache` capture guards, and RAII NPU bank cleanup; restored
  `GPL-3.0-only` licensing with Apache-2.0 and MIT/LLVM notices.
- **Tooling & cleanup:** Fixed `hot_ab` / `hot_hip_build` and pruned obsolete
  one-off probes; added `spec_speed.py` and P4 parity/benchmark harnesses; removed
  experimental gemma-4-31B bf16 NPU prefill (`gemma4_npu.py`), retired Triton
  loop/MoE/HC fallbacks (`inkling2_loop_triton.py`, `qwen4_exp_triton.py`, and
  Triton kernels in `inkling2_loop.py`, `inkling2_moe.py`,
  `raon1_mini_kernels.py`), retired `legacy_triton` snapshots/stale bench scripts,
  and rewrote `AGENTS.md` and trimmed `README.md` and `docs/`.

</details>

## v0.2.0 (2026-12-05): Qwen4-35B-A3B, Raon-1-mini, fork on upstream main of 2026-12-05

Fork commit: `5cb4fb97c6` (branch `v0.2.x`).

### Fork (asf0/strix-vllm, branch `v0.2.x`)

- **Rebased onto upstream vLLM `main` of 2026-12-05** (`943e6dd493`); the
  image reports `0.35.0.dev0+strix.g<fork commit>`. From upstream:
  - **Qwen4 MoE** (`Qwen4MoeForConditionalGeneration`, upstream #71659) on
    the Qwen4Exp (Qwen3.8-Flash-Next) model code, with the native `qwen4`
    tokenizer mode and chat encoder and the `qwen4` tool and reasoning
    parsers.
  - **Prefix-cache checkpoints for hybrid models:** GDN / Mamba states kept
    at common cache-block boundaries, and prefill checkpoints planned apart
    from the block slots (#70838, #70994).
  - **Inkling 2 Small on ROCm** (#67685), which v0.1.0 carried as a fork
    commit.
  - `transformers` stays at 5.21.1 in the image (`docker/constraints.txt`);
    upstream's `qwen4_moe` config adapter covers the config.
- **New over strix/v0.1.0:**
  - **Raon-1-mini** on AMD: model and config (18 RDA + 7 MLA layers, 4-stream
    mHC residual), MXFP8 experts, a Triton MLA prefill backend for builds
    without AITER or flash-attn; and its DFlash 2 draft (KV pages for a
    sliding-window draft beside an MLA + Mamba target, aux states from the
    mHC carrier).
  - **Inkling 2 Mini:** serves the incoai DFlash 2 draft; takes an
    `int8_per_token_head` KV cache through libstrix's kernels; sizes the K/V
    conv state as a window instead of per token
    (`INKLING2_CONV_STATE_TAIL=0` turns it off).
  - **Qwen4Exp n-gram (PLE) table:** `"table_dtype": "int8"` in
    `--engram-config` stores a bf16 table as int8 rows while loading (38 ->
    19.4 GiB on Qwen4-35B-A3B); int8 checkpoint tables load as they are; a
    disk table may span several safetensors files; one QSA top-k buffer for
    all layers (port of upstream #65619).
  - An optional package that is not installed no longer logs an import
    failure at every start.
  - **API server memory:** after the multimodal warmup the renderer collects
    its garbage and trims glibc's malloc arenas. Building the HF processors
    deep-copies the tokenizer about 30 times (gemma-4), and when the GC freed
    those copies late their pages stayed in the warmup thread's arena:
    gemma-4-26B-A4B FP8's API server 3.74 -> 1.23 GB anonymous memory, and
    about 1.5 GB less on Qwen3.6-35B-A3B.
- **Kept from v0.1.0:** hybrid KV pages without lcm padding; adaptive
  verification with routed experts; one GDN state per request under
  speculative decoding (`--use-replayssm`) with the `register_gdn_recoverssm`
  seam libstrix fills; Qwen3.8-Flash-Next's disk-streamed n-gram table,
  gfx1151 prefill, DFlash 2 and MTP draft vocab subset; Flint on ROCm and the
  Flint / LFM2.5 hidden states for their drafts; Inkling 2 Mini on ROCm and
  gfx1151.
- **Dropped:**
  - Covered by upstream: Inkling 2 Small on ROCm, the Qwen4-35B-A3B alias
    and tokenizer-compat processor patch written during this release
    (upstream's Qwen4 MoE and `qwen4` tokenizer mode replace them), and the
    QSA indexer's `max_seq_len` score bound (#65474).
  - Moved to libstrix: the `dgpp_mixed` quantization config, the GDN
    RecoverSSM Triton kernels, the Qwen4Exp hyper-connection ops (libstrix
    now hooks upstream's unmodified `GatedResidual`), the Inkling 2 loop
    controller norms, the Inkling 2 NVFP4 BMM, and the gfx1151 requirement
    floors (now in `docker/constraints.txt`).
  - Not used by the image: the native RMSNorm for DFlash on gfx1151, which
    only applied with aiter installed and `VLLM_ROCM_USE_AITER=1`; the image
    ships neither.

### libstrix

Models:

- **Qwen3.8-27B int8 LM head:** every Qwen3.8-27B recipe serves the head in
  int8, group 64 (`STRIX_LM_HEAD_W8=replace64`, 1.04 GiB less than bf16;
  `STRIX_LM_HEAD_W8=off` keeps bf16); see
  [docs/kernels.md](docs/kernels.md#int8-lm-head).
- **Qwen4-35B-A3B** in bf16, W8A8 and FP8 (`qwen4-35b-a3b`,
  `qwen4-35b-a3b-w8a8`, `qwen4-35b-a3b-fp8`):
  - **MTP 2:** speculates with the checkpoint's MTP head (`MTP: ${MTP:-2}`),
    faster than no draft, MTP 3 and the RadixArk DFlash 2 draft at 1 and 8
    requests. Served, 1 / 8 requests: 49.6 / 92.8 tok/s (bf16), 68.0 / 163.1
    (W8A8), 69.9 / 159.8 (FP8), 1.45-1.52x / 1.14-1.20x over no draft.
  - **n-gram table:** FP8 (FP8) and int8 (W8A8) in GPU memory with full CUDA
    graphs; bf16 streamed from disk (piecewise graphs), or stored as int8
    rows with `"table_dtype": "int8"` (19.4 GiB).
  - **Tokenizer and parsers:** the checkpoint's own tokenizer with
    `--trust-remote-code`, upstream's `qwen4` tokenizer mode and native chat
    encoder, the `qwen4` tool and reasoning parsers.
  - **Flags:** fp8 KV, 131k context, 16,384-token prefill chunks, 8
    sequences, `--mm-encoder-attn-backend=TRITON_ATTN` (images answer),
    sampling 1.0 / 0.95 / 20 from the model card.
  - **W8A8** is a local conversion without calibration data
    (`bench/model/quant_w8a8.py`, int8 n-gram table included).
  - Prefill 2,924-3,358 tok/s at 2k, decode 37.7 (bf16) to 51.5 (FP8) tok/s
    without a draft; GSM8K against stock 245 -> 243, 244 -> 241, 244 -> 241
    (McNemar p >= 0.375); see
    [docs/performance.md](docs/performance.md#draft-selection).
- **Inkling 2 Mini DFlash 2:** `inkling-2-mini-dflash2` (the incoai DFlash 2
  draft, 7 draft tokens, int8 KV, 8 sequences, `GPU_UTIL` 0.75) replaces the
  DSpark recipe `inkling-2-mini` as the served recipe: 65.1 / 137.7 tok/s at
  1 / 8 requests, 1.51x / 1.33x over no draft. `bench-inkling-2-mini` (32k)
  still speculates with the checkpoint's own DSpark head.
- **gemma-4-31B bf16 and FP8:** `gemma-4-31b` and `gemma-4-31b-fp8` with the
  z-lab DFlash draft in FP8, 7 draft tokens: 10.2 and 16.4 tok/s for one
  request, 2.76x and 2.52x over no draft.
- **Raon-1-mini** (`raon-1-mini`, `raon-1-mini-dflash2`), on the fork only:
  bf16 KV, 262k context, `RAON_REASONING_EFFORT`; the DFlash 2 recipe runs
  the KRAFTON draft at 3 tokens on an int4 shortlist of the shared LM head
  (`STRIX_DRAFT_HEAD_W4=128`). Against the plugin off: prefill 4,163 tok/s at
  2k (3.66x), decode 47.9 tok/s (2.52x); with the draft 60.8 / 155.9 tok/s at
  1 / 8 requests (1.38x / 1.17x); GSM8K on all 1319 questions 1228 (1229 with
  the draft) against 1230.

Recipes:

- **Speculation by default:** every recipe except `lfm2.5-24b-a2b`,
  `raon-1-mini` and `bench-inkling-2-mini` speculates: the incoai DFlash 2
  drafts (Qwen3.6/3.8, Flint, Flash-Next, Inkling 2 Mini), the meta-models
  Muse-Glimmer assistant, the z-lab gemma-4 DFlash drafts, the DSpark drafts
  (LFM2.5 FP8, MiniCPM-V-4.7), the KRAFTON Raon-1-mini DFlash 2 draft, and
  the Qwen4-35B-A3B MTP head.
- **`MTP=<n>` works in every recipe** (`MTP: ${MTP:-0}`; the entrypoint
  appends its MTP config after the recipe's, and the last one wins).
- **FP8 drafts:** the Qwen3.6-35B-A3B FP8, Qwen3.8-27B FP8,
  Muse-Glimmer-30B FP8, gemma-4-26B-A4B FP8 and every gemma-4-31B recipe but
  QAT W4A16 run the draft in FP8 with an FP8 copy of the target's LM head
  (one request: 35B 81.0 -> 89.0 tok/s, Muse 23.1 -> 26.2, 27B 27.5 -> 29.7).
- **Draft tokens** are the measured best: gemma-4 3 or 7 per checkpoint;
  Inkling 2 Mini and Flash-Next DFlash serve 8 sequences.
- **Removed** the draftless duplicates: `qwen3.6-35b-a3b-fp8`,
  `qwen3.8-27b-fp8`, `qwen3.8-27b-uncensored-fp8`, `qwen3.8-flash-next`,
  `muse-glimmer-30b-fp8`, `lfm2.5-24b-a2b-fp8`; `flint-fp8-dflash2` is now
  `flint-fp8`; `inkling-2-mini` is now `inkling-2-mini-dflash2`.
  `docker/recipes/nospec/` holds draft-free overlays of the draft recipes,
  the baseline for `spec_equiv.py` (test only).
- **NPU prefill** (Qwen3.8-Flash-Next, Qwen3.8-27B bf16) turns on by itself
  where the host has the XDNA2 NPU and `GPU_UTIL` is at most 0.82:
  `common.yaml` passes `/dev/accel` in when it exists and sets unlimited
  memlock, so the `npu/` overrides are gone. `STRIX_DISABLE=npu` turns it
  off; `STRIX_ENABLE=npu` forces it above 0.82. `qwen3.8-flash-next-dflash2`
  forces it and pins 8.6 GiB of KV (530,529 tokens, 2.02 requests at 262k).

Kernels:

- **Attention:** split-KV routing tables per geometry (decode and verify);
  `attn_prefill_bf16` adds head 128 GQA 4 with non-causal masks (DFlash
  drafts) and `attn_decode_bf16` head 64 GQA 4 (LFM2.5); verify batches of
  one sequence take the launch measured fastest for their shape
  (`attn_verify_fill`).
- **GDN:** `gdn_recoverssm_verify_bf16` replaces vLLM's Triton ReplaySSM
  verify (bitwise the order of vLLM's commit). With a draft configured, the
  gated norm of prefill batches runs on the strix kernel instead of FLA's
  Triton `layer_norm_fwd` (`rms_norm_gated`); served time to first token with
  the DFlash 2 draft, 8k / 32k: Qwen3.6-35B-A3B FP8 2.41 -> 2.15 s / 11.55 ->
  10.55 s, Qwen3.8-Flash-Next 4.89 -> 4.51 s / 21.46 -> 19.40 s, Qwen3.8-27B
  FP8 12.74 -> 12.19 s / 55.25 -> 52.79 s; Qwen4-35B-A3B FP8 with MTP
  (hot-A/B) 2.67 -> 2.36 s / 11.79 -> 10.34 s; equal at 2k.
- **MoE:**
  - Second version of the weight-staging kernels for the bf16, FP8 and
    W4A16 expert GEMMs (`STRIX_MOE_STAGE_V2=0` keeps the first);
    `moe_gemm_w8a16` takes FP8 weights only, and the slower opt-in int8 MoE
    path is gone.
  - `moe_decode` streams each touched expert once for a batch's tokens: FP8
    experts (`moe_fp8_decode`, Qwen3.6-35B-A3B FP8, up to 8 tokens) and int4
    experts (`moe_w4a16_decode`, Qwen3.8-Flash-Next, up to 16).
  - **FP8 expert decode streaming kernel** for the block-scaled shapes of
    Qwen3.6-35B-A3B FP8 and Qwen4-35B-A3B (`STRIX_MOE_FP8_STREAM=0` keeps
    the previous kernel): Qwen3.6-35B-A3B FP8 decode without a draft, int8
    KV, 50.2 -> 53.3 tok/s at 2k, 46.4 -> 49.1 at 32k, 43.5 -> 45.0 at 64k;
    Qwen4-35B-A3B FP8 48.26 -> 50.45 tok/s at 1 sequence (hot-A/B).
    Sage-A1.5 FP8 and MiniCPM-V-4.7 FP8 decode unchanged.
  - W8A8 int8 experts in the checkpoint's own arithmetic: `moe_w8a8_decode`
    (<= 16 tokens) and `moe_w8a8_prefill` (>= 1024 tokens).
- **GEMM:**
  - `w4a16_skinny_gemm` (1-14 rows) replaces vLLM's `wvSplitK_int4_g`;
    `fp8_skinny_gemm` takes 1-16 rows with a tile per shape.
  - **int8 skinny GEMM v2:** `w8a16_skinny_gemm` streams 512-k passes with
    the next loads in flight and chunks deep-K activations through LDS
    (bitwise the old kernel); `w8a16_stream_gemm` v2 for 9-64 rows
    (`dense_w8_verify`, Raon-1-mini).
  - `w8a8_decode` (Qwen4-35B-A3B): W8A8 linears at 1-32 rows on the W8A16
    skinny and stream kernels with bf16 activations, rows re-laid off the
    1 KiB stride; W8A8 decode 29.6 -> 50.2 tok/s at 1 sequence.
  - `dense_w8` on Qwen4-35B-A3B (FP8 decode 33.7 -> 48.2 tok/s at 1
    sequence); vision encoder linears get no int8 copy; `dense_kmajor`
    stores the 2048 x 512 shared-expert down weight K-major for a faster
    hipBLASLt prefill kernel (-1.3 % prefill at 32k, no extra memory).
  - `lm_head_w8`: int8 LM head, `STRIX_LM_HEAD_W8=replace128`, `replace64`
    or `rescore`; the experimental `STRIX_DENSE_W4` copies are gone.
  - `draft_head`: a draft that shares the target's LM head gets a private
    FP8 copy of it, or with `STRIX_DRAFT_HEAD_W4` an int4 shortlist rescored
    from bf16.
- **QSA and hyper-connections (Qwen3.8-Flash-Next, Qwen4-35B-A3B):**
  - `qsa_rows_attn_bf16`, the per-row prefill kernel for long and batched
    prompts (1.5x vLLM's Triton kernel on real selections); `qsa_decode_fp8`
    for decode and verify on the fp8 cache; `qsa_indexer` walks key tiles
    fastest (72.8 -> 45.4 ms at 16k rows over 64k context).
  - **GQA 8** (Qwen4-35B-A3B's 16 query heads over 2 KV heads) for the
    decode, rows and union kernels, which otherwise fall back to vLLM's
    Triton path: prefill 1.157 -> 0.639 s at 2k and 17.95 -> 10.04 s at 32k.
  - `hc_up_gate_mix` in 32-wide K steps, three blocks per CU.
  - `hc_dec_mix` (Qwen4-35B-A3B): the hyper-connection `combine_and_mix` of
    decode and verify batches in two kernels on the `dense_w8` copies (-1.9 %
    step time); `hc_prefill_mix_bf16` for prefill batches, three kernels
    instead of five (prefill -1.2 to -1.9 %).
- **LFM2.5:** `short_conv_bf16`, the ShortConv between `in_proj` and
  `out_proj` in one launch, bitwise.
- **Inkling 2 Mini:** int8 KV (relative-attention decode kernel, int8 prefill
  tiles, K/V conv cache writes); routing for 1-2 tokens in one launch; loop
  controllers picked by batch size; int4-g32 attention projections up to 16
  rows; expert tiles with a remainder block.
- **Raon-1-mini:** `mla_prefill_bf16` and split-KV `mla_decode_bf16`;
  `kda_chunk` and `kda_decode` for the RDA layers; `mhc_*_bf16` for the
  4-stream residual; `raon_moe_mxfp8_wmma` (prefill) and
  `raon_moe_mxfp8_decode` (decode and verify) on the K-tile-major expert
  layout; fused routing.
- **Moved from the fork:** the `dgpp_mixed` quantization config (Flint FP8)
  and the GDN RecoverSSM Triton kernels register whatever `STRIX_DISABLE`
  says; the Qwen4Exp hyper-connection hooks and `hc_combine_norm`; the
  Inkling 2 loop controller norms.
- Every `STRIX_*` switch counts in the compile-cache digest.

NPU:

- **Own NPU stack:** NPU prefill runs on a C++ runtime (`csrc/npu`,
  `libstrix_npu.so`, C ABI 3) that drives the `amdxdna` driver and builds the
  array configuration itself, instead of the Rust shim over hipfire; a
  whole-array int8 GEMM ("chain" design, 30 cores, int16 output, 45.7 TOPS at
  8,192 rows) whose core programs the image builds with llvm-aie (new `aie`
  stage; no Rust toolchain or hipfire clone); HIP kernels for the activation
  pack and the epilogue (`npu_chain_pack_a`, `npu_chain_epilogue`). Weights
  and activations are int8 with fp32 max-abs / 127 scales.
- **Speed and accuracy:** served TTFT 6.2-7.0 % lower on the 27B (8.8k-35k
  tokens), 5.5-7.9 % on Flash-Next (8.8k-61k tokens); decode unchanged. KLD
  at 16k against the NPU off: 0.00187 on the 27B, 0.01447 on Flash-Next (its
  NPU-off floor 0.01045); GSM8K with 5.5k-token prompts on Flash-Next
  246/250 against 245/250 (McNemar p = 1.0).
- **ABI 3:** a layer's chain runs only the 1,200-column panels that hold its
  live columns (panel trimming), a keep-alive query keeps the NPU out of
  runtime suspend while a runtime is open (`STRIX_NPU_KEEPALIVE_MS`), and
  counters report keep-alives, context switches and recovery chains. Kicks of
  different row counts share one hardware context.
- **Raon-1-mini NPU prefill**, opt-in (`STRIX_ENABLE=npu`): the RDA layers'
  merged `in_proj` is row-split between NPU and GPU, and the MoE shared
  expert's `gate_up` runs on the NPU while the GPU runs the routed experts,
  in one runtime (`STRIX_NPU_RAON`: `in_proj`, `shared`, `mlp`). Served TTFT
  4.9-6.4 % lower with the default sites (`in_proj` and the shared experts,
  8.9k-35k tokens).
- **Memory:** the runtime's pinned memory (2.77 GiB Flash-Next, 4.87 GiB the
  27B) is reserved in vLLM's profile run and held until the step's forward
  returns, so the KV cache is sized with all of it counted; the layers' fused
  weights go to the runtime one at a time.
- `STRIX_NPU_SHIFT` (the int16 shift, automatic by default) and
  `STRIX_NPU_DIAG` (saturation count) are passed by `common.yaml`; the QSA
  indexer's projection stays on the GPU unless `STRIX_NPU_INDEXER=1`;
  `STRIX_NPU_VIEWS` is gone (the epilogue writes into the mixers' tensors).
- With `/dev/accel/accel0` present but unusable (memlock, library,
  permissions) the plugin logs `libstrix: npu prefill off: <reason>`.
- Experimental: gemma-4-31B bf16 NPU prefill (`STRIX_ENABLE=npu_gemma`), not
  correct yet.

Tools:

- **Hot-swap A/B** (`bench/model/hot_ab.py`, [docs/hot-ab.md](docs/hot-ab.md)):
  kernel variants swapped into one running engine with a CUDA graph
  recapture and measured interleaved; a persistent engine (`--serve` /
  `--submit`, job spool); screening, workload choice, parameter sweeps with
  sequential elimination; HIP kernels as `.hip` side libraries; recompiles
  for compiled models; candidates for Qwen, Qwen4-35B-A3B, gemma-4 and
  Raon-1-mini.
- **Architecture profiler** (`bench/arch_profile.py`): `inventory` lists a
  checkpoint's layers and the path the plugin gives each, `bench` times every
  layer shape in the image, `report` ranks the gaps per decode, verify and
  prefill row count; covers Inkling 2 and Raon-1-mini, MoE prefill against
  the hipBLASLt floor and `dense_w8` linears on their int8 copies. Step 1 of
  testing a new checkpoint in AGENTS.md.
- `bench/model/quant_w8a8.py` converts a bf16 checkpoint to
  compressed-tensors W8A8 without calibration (`--rules qwen4`);
  `kld_check.py` takes `--engram-config` and `--tokenizer`.
- `profile_model.py --text-file` / `--text-instruction` builds real-text
  prompts of exact length; `spec_equiv.py --prompts-file`;
  `recipe_spec.py` prints a recipe's speculative config;
  `spec_step_profile.py` times a speculative step's phases; the served tests
  print the server log on a failed request and wait for the previous
  server's GPU memory to return.
- `docker/build-test-image.sh` overlays on bases built from uncommitted
  changes (`<sha>-dirty`) and refuses compiled changes unless
  `COMPILED_IN_BASE=1`.

Image and releases:

- Layered so an update re-downloads only what changed (ROCm, torch, Triton
  and the pinned packages change only with the pins; libstrix is its own
  layer); vLLM and libstrix compile through ccache; CI rebuilds the toolchain
  image only when its block of the Dockerfile or the pins change.
- `docker/build-and-push.sh` builds the fork's `dev` branch by default; CI
  builds the commit in `docker/strix-vllm.ref`. `:latest` moves only for the
  highest release.
- Each release carries `libstrix-recipes-X.Y.Z.zip` (the recipes with the
  image pinned to that version; `docker/release-recipes.sh`), attached to a
  draft release before it is published; the fork commit it builds is tagged
  `strix/vX.Y.Z` in asf0/strix-vllm.

Fixes:

- **NPU prefill on the current vLLM:** the two banks share the step's GDN
  state slots (with prefix caching, and under ReplaySSM, the second bank read
  a slot the first never wrote: wrong output on both models); the 27B hook
  patches `vllm.models.qwen3_5`, the classes vLLM loads; the 27B loop records
  the draft's hidden states, so it runs under DFlash 2.
- **FP8 MoE row padding** goes through upstream's `prepare_fp8_weights` hook
  where the fork has it, and wraps `convert_to_fp8_moe_kernel_format` only on
  older forks.
- **Inkling 2:** the routing kernel launches with upstream's runtime
  `max_ctas` and `CTAS_POW2`; relative-attention padding rows are zeroed from
  `cu_seqlens_q` under CUDA graph capture, so a replay on a smaller batch
  leaves no stale rows.
- **Qwen4-35B-A3B disk n-gram table** (fork): the disk lookup op hashes the
  n-gram ids itself; run eagerly inside a piecewise graph it read ids the
  captured hash kernel had not written yet.
- **GDN on the current vLLM:** the post-conv wrapper takes vLLM's
  `beta_scale` (every Qwen GDN model failed at startup); the MTP decode op
  schema takes upstream's `enable_pdl`.
- **FP8 per-channel linears:** a square weight's transposed view is
  recognised by its stride (an online-FP8 draft's 2048 x 2048 `o_proj`
  proposed garbage).
- **Weights memory:** the plugin sets `VLLM_RELOAD_MODE=layerwise` unless it
  is already set. Upstream #71565 turns direct weight reload (RL weight
  updates only) on by default, and its checkpoint-layout record kept a
  draft's own `embed_tokens` and `lm_head` alive after the target's replaced
  them, and ROCm-padded FP8 storages after the strix FP8 repack: 1-5.5 GiB
  more weights on every recipe with a draft.
- **W4A16 scale cache:** the W4A8 op's fp32 scales are built when the weights
  load, so vLLM counts them before sizing the KV cache. With 32-element
  groups that op runs only at 65-128 rows, which startup never runs: the
  cache appeared at the first such prompt (3.4 GiB on gemma-4-31B QAT) and
  took the host under the memory guard at `GPU_UTIL=0.85`.
- Loading the plugin no longer prints torch's `torch.jit.script_method`
  FutureWarning.

## v0.1.0 (2026-11-23): Inkling 2 Mini, fork on upstream main

Fork commit: `5c214f256f` (branch `v0.1.x`).

### Fork (asf0/strix-vllm, branch `v0.1.x`)

- Follows upstream vLLM `main` instead of the v0.34.0 release; the image
  reports `0.35.0.dev0+strix.g<fork commit>`. The `gfx1151` branch (v0.34.0
  based) is unchanged.
- KV-cache subpools are gone: hybrid KV blocks are sized for the speculative
  drafter's page when the lcm with the target's would be over twice it, so GDN
  pages pay ~1.5% padding instead of 2x.
- Inkling 2 Small (upstream PR #67685) and Inkling 2 Mini (the looped model)
  on ROCm and gfx1151: NVFP4/MXFP8 experts without FP8 hardware, gfx1151
  attention launch shapes, DSpark drafting only the steps its batch-size
  schedule verifies, and hooks for libstrix's kernels.
- Adaptive verification profiles verify costs with routed experts.

### libstrix

Added:

- Inkling 2 Mini (`python/strix_vllm/inkling2*.py`; switches `inkling2_moe`,
  `inkling2_loop`, `inkling2_attention`, `inkling2_kv_conv`, `inkling2_linear`,
  `inkling2_draft_head`, see [docs/kernels.md](docs/kernels.md)):
  - MoE: fp16-WMMA NVFP4 / MXFP8 grouped GEMMs for prefill (derived from CIRU
    AI's kernel, see NOTICE) with the softcapped SwiGLU and routing weights in
    the epilogue, and a HIP NVFP4 GEMV for decode-sized tiles.
  - Attention: `inkling_rel_attn_prefill`, prefill relative attention with the
    output gate and per-token sink in its epilogue; window layers compute
    their relative logits in the kernel instead of reading a 315 MB table.
  - `inkling2_kv_conv`: the attention prologue's K/V short convolutions.
  - Loop message controllers for decode and prefill; int4 / int8 decode
    copies of the attention projections and the DSpark draft head.
- Recipe `bench-inkling-2-mini` (DSpark, 2 drafts for a single request).
- Tests: `tests/test_inkling_rel_attn.py`,
  `bench/container/test_inkling2_conv.py`,
  `bench/container/test_inkling2_nvfp4_bmm.py`.

Changed:

- `attn_prefill_kernel` takes the query tiles per block (`QT`) and Inkling's
  relative-attention mode as template parameters; one-wave heads no longer
  allocate the cross-wave score buffer (same outputs on every existing
  config).
- `dense_w8`: fp32-head logits read the int8 LM head copy in decode; on for
  Inkling 2 as well as Qwen3.8-Flash-Next and Flint.
- Image: `xgrammar` 0.2.9 (vLLM main pins it); the QSA indexer wrapper
  forwards vLLM's extra kwargs; the Flash-Next DFlash 2 draft runs on
  TRITON_ATTN.

Inkling 2 Mini on this image: prefill 2,674 / 2,688 / 2,570 tok/s at 2.7k /
10.8k / 21.5k tokens; decode 47 tok/s at one request (56 with DSpark), 94 /
111 / 155 tok/s total at 4 / 8 / 16; GSM8K 213-216 of 250.

## Before v0.1.0

Images were built from the fork's `gfx1151` branch (vLLM v0.34.0 plus the
fork's commits) and libstrix `main` up to `a83589d`, without a changelog; see
the git history of both repositories.
