# Changelog

One entry per release, newest first, covering both libstrix and the vLLM fork
the image is built with ([asf0/strix-vllm](https://github.com/asf0/strix-vllm)).
Versions follow [semantic versioning](https://semver.org): the minor version
for new models and features, the patch version for fixes and tuning; 0.x
until the API is called stable.

Changes land under **Unreleased**. To release: rename that heading to
`vX.Y.Z (date): summary`, set `version` in `pyproject.toml`, pin the fork
commit in `docker/strix-vllm.ref`, commit, tag that fork commit
`strix/vX.Y.Z` in asf0/strix-vllm (upstream vLLM owns the plain `vX.Y.Z`
tags there), and push the tag `vX.Y.Z` here. The image workflow then
publishes `ghcr.io/asf0/strix-vllm:X.Y.Z` (and `:latest` if it is the highest
release) and a GitHub
release with this entry, the two commits it was built from and
`libstrix-recipes-X.Y.Z.zip` (the recipes pinned to that image).

## Unreleased

Recipes:

- Every recipe except `lfm2.5-24b-a2b` speculates with a draft by default:
  the incoai DFlash 2 drafts (Qwen3.6/3.8, Flint, Flash-Next), the
  meta-models Muse-Glimmer assistant, the z-lab gemma-4 DFlash drafts and the
  DSpark drafts (LFM2.5 FP8, MiniCPM-V-4.7); `MTP=<n>` still selects a
  checkpoint's own MTP head.
- Removed the draftless duplicates: `qwen3.6-35b-a3b-fp8`, `qwen3.8-27b-fp8`,
  `qwen3.8-27b-uncensored-fp8`, `qwen3.8-flash-next`, `muse-glimmer-30b-fp8`,
  `lfm2.5-24b-a2b-fp8`; `flint-fp8-dflash2` is now `flint-fp8`. The NPU
  overlay `npu/qwen3.8-flash-next.yaml` went with `qwen3.8-flash-next`.
- New `inkling-2-mini`: Inkling 2 Mini with its DSpark draft, 131k context
  (smoke: text, image, tool call and reasoning pass).
- NPU prefill (Qwen3.8-Flash-Next, Qwen3.8-27B bf16) turns on by itself
  where the host has the XDNA2 NPU and `GPU_UTIL` is at most 0.82:
  `common.yaml` passes `/dev/accel` in when it exists and sets unlimited
  memlock, so the `npu/` overrides are gone. `STRIX_DISABLE=npu` turns it
  off; `STRIX_ENABLE=npu` forces it above 0.82.

NPU:

- NPU prefill runs on libstrix's own NPU stack instead of the Rust shim over
  hipfire's transport and programs: a C++ runtime (`csrc/npu`,
  `libstrix_npu.so`, C ABI 2) that drives the `amdxdna` driver and builds the
  array configuration itself, a
  whole-array int8 GEMM ("chain" design, 30 cores, int16 output) whose core
  programs the image builds with llvm-aie (new `aie` stage; no Rust toolchain
  or hipfire clone any more), and HIP kernels for the activation pack and the
  epilogue (`npu_chain_pack_a`, `npu_chain_epilogue`); weights and activations
  are int8 with fp32 max-abs / 127 scales. Served TTFT NPU on
  against off: 8.0-9.2 % lower on the 27B (8.9k-35k tokens), 7.7-9.5 % on
  Flash-Next (8.9k-62k). KLD at 16k against the NPU off: 0.00187 on the 27B,
  0.01447 on Flash-Next (its NPU-off floor 0.01045); GSM8K with 5.5k-token
  prompts on Flash-Next 246/250 against 245/250 (McNemar p = 1.0).
- The runtime's pinned memory (2.77 GiB Flash-Next, 4.87 GiB the 27B) is
  reserved in vLLM's profile run, so the KV cache is sized with it counted;
  the layers' fused weights are handed to the runtime one at a time instead of
  all at once (the 27B at `GPU_UTIL=0.80`: 1,028,169 KV tokens with the NPU
  instead of 839,802).
- `STRIX_NPU_SHIFT` (the int16 shift, automatic by default) and
  `STRIX_NPU_DIAG` (saturation count) are new and passed by `common.yaml`; the
  QSA indexer's projection stays on the GPU unless `STRIX_NPU_INDEXER=1`;
  `STRIX_NPU_VIEWS` is gone (the epilogue writes into the mixers' tensors).
- With `/dev/accel/accel0` present but unusable (memlock, library,
  permissions) the plugin now logs `libstrix: npu prefill off: <reason>`.

Fixes:

- NPU prefill on the current vLLM: the two banks now share the step's GDN
  state slots (with prefix caching, and under ReplaySSM, the second bank read
  a slot the first never wrote: wrong output on both models); the 27B hook
  follows Qwen3.5's move to `vllm.models.qwen3_5`; the 27B loop records the
  draft's hidden states, so it runs under DFlash 2.

Experimental: gemma-4-31B bf16 NPU prefill (`STRIX_ENABLE=npu_gemma`), not
correct yet.

Image: layered so an update re-downloads only what changed (ROCm, torch,
Triton and the pinned packages change only with the pins; libstrix is its own
47 MB layer); vLLM and libstrix compile through ccache; CI rebuilds the
toolchain image only when its block of the Dockerfile or the pins change.

Releases: each version's GitHub release carries `libstrix-recipes-X.Y.Z.zip`
(the recipes with the image pinned to that version; `docker/release-recipes.sh`),
and the fork commit it builds is tagged `strix/vX.Y.Z` in asf0/strix-vllm.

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
