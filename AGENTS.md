# Working on libstrix

libstrix accelerates vLLM on **AMD Strix Halo** (`gfx1151`, wave32) + **XDNA2 NPU** using HIP kernels, C++ dispatch/kernel-selection, and a Python plugin (`python/strix_vllm/`). Read this before editing code, recipes, or docs.

## Hard rules

- **One GPU job at a time.** On Strix Halo, GPU memory is host RAM; an overcommitted run crashes the host. Confirm `docker ps -q` is empty before building or running GPU containers, and use `bench/run_guarded.sh` for any host GPU script.
- **C++/HIP first.** Write new device code in C++/HIP (`csrc/`), not `@triton.jit`. Do not add frozen Triton snapshots or Python kernel fallbacks.
- **Test in the Docker image.** Run GPU and served tests inside the image via `bench/container/` (`MODELS` must be set), not against a host vLLM install. Never pipe stdin heredocs into `bench/container/run.sh` (it runs `docker run --rm` without `-i`; pass `-c '...'`).
- **GPL-3.0-only headers.** Start every new `.hip`, `.cpp`, `.h`, and `.py` file with `# SPDX-License-Identifier: GPL-3.0-only` (or `// SPDX-License-Identifier: GPL-3.0-only` in C++/HIP).
- **Git discipline.** Never commit or push unless explicitly asked. Never push dev work to `public` (`origin` = `libstrix-dev`, `public` = `libstrix`). Keep commits scoped by milestone.

## Repository map

| Path | Owns |
| --- | --- |
| `csrc/attn/`, `conv/`, `gdn/`, `gemm/`, `loop/`, `mhc/`, `moe/`, `norm/` | gfx1151 wave32 HIP kernels (shared helpers in `csrc/strix_common.h`) |
| `csrc/dispatch/`, `csrc/registry/` | C++ op selection, runtime switches (`dispatch_init`), kernel registry (`csrc/registry/kernels.py`) |
| `csrc/npu/`, `csrc/npu_gpu/` | XDNA2 AIE2P runtime, core assembly (`csrc/npu/kernels/`), GPU pack/epilogue kernels |
| `csrc/torch_ops.cpp`, `csrc/dispatch/meta_ops.cpp` | `torch.ops.strix.*` PyTorch bindings and Meta/fake kernels |
| `python/strix/`, `python/strix_vllm/` | Native loader (`_C.so`) and vLLM plugin hooks (`ARCH_GATED`, `STRIX_DISABLE`/`STRIX_ENABLE`) |
| `docker/recipes/`, `docker/entrypoint.sh` | Per-model compose recipes (`common.yaml` base) and container startup/memory guard |
| `bench/` | `bench/arch_profile.py` (`bench/arch/`), `bench/container/*`, `bench/model/*`, `bench/kernels/*` |
| `tests/` | Unit tests (`test_*.py`) and legacy C++/NPU parity references (`tests/legacy/`, `tests/legacy_npu/`) |

## Building & test images

1. **Build `_C.so` locally** (embedding XDNA2 core ELFs when present; expect zero compiler/linker/occupancy warnings):
   ```sh
   STRIX_NPU_CHAIN_ELF_DIR=/path/to/gemm_chain_elfs ./build.sh
   ```
2. **Fast iteration image (`strix-vllm:test`)**:
   - Python-only edits (`python/`, `strix-vllm` Python files, `docker/entrypoint.sh`):
     ```sh
     STRIX_VLLM=/path/to/strix-vllm docker/build-test-image.sh
     ```
   - `csrc/` edits built into `python/strix/_C.so` against the base image's torch/ROCm: pass `STRIX_C_SO=python/strix/_C.so` to `docker/build-test-image.sh`.
3. **Full image build** (CMake changes, vLLM C++/CUDA changes, or release verification): run `docker/build-and-push.sh` without `PUSH=1`, then pass `IMAGE=<tag>` to `bench/container/*`.

## Adding or changing a kernel

1. **HIP kernel (`csrc/<group>/<name>.hip`):** target `gfx1151` wave32 (`kWave` / `__launch_bounds__`), keep dispatch **CUDA-graph capture safe** (no CPU syncs or dynamic host-to-device allocations during forward), and match exact shape/alignment constraints.
2. **Register PyTorch op:** declare and bind in `csrc/torch_ops.cpp`, add a Meta/fake implementation in `csrc/dispatch/meta_ops.cpp`, and document constraints in `csrc/registry/kernels.py` so `strix.select(...)` stays accurate.
3. **Wire C++/Python routing:** place runtime shape/fallback selection in `csrc/dispatch/` and hook into vLLM in `python/strix_vllm/`. Respect `STRIX_DISABLE=<name>`; if an optimization is architecture-specific, gate it behind `ARCH_GATED` / `STRIX_ENABLE` in `python/strix_vllm/__init__.py` rather than turning it on globally without testing other models.
4. **Add unit tests:** add `tests/test_<name>.py` covering shapes, dtypes, boundary/non-aligned sizes, and CUDA-graph capture replay where applicable.
5. **Update docs:** add the kernel/switch entry to `docs/kernels.md`.

## Verification tiers

All served container tests start port `18200` in an isolated compose project and stop afterwards. "Stock" baseline = same image with `STRIX_DISABLE=all`.

### Fast dev checks (run after code/recipe changes)
- **Compose config:** `docker compose -f docker/recipes/<recipe> config -q`
- **Targeted unit tests inside container:**
  ```sh
  bench/container/run.sh python -m pytest tests/test_<relevant>.py -q
  ```
- **Smoke on touched recipe:** `python bench/container/smoke.py <recipe>` (verifies startup, text/image response, tool/reasoning parsers, active kernel choices, and prints memory numbers for `docs/docker.md`).
- **Quick quality & throughput spot-check:**
  - `bench/container/run.sh python bench/model/kld_check.py --model /models/<M> --depth 8192 --out /work/new.json --compare /work/ref.json` (pass `--trust-remote-code` for checkpoints that require it).
  - `python bench/container/spec_speed.py <recipe> [--thinking] --concurrency 4,8`
  - `python bench/container/spec_equiv.py --baseline <recipe>:MTP=0 <recipe>`

### New checkpoint / pre-push release checks (in order; stop and fix failures)
1. **Architecture profile:** host `python3 bench/arch_profile.py inventory /path/to/<M>`, container `bench/container/run.sh python bench/arch_profile.py bench /models/<M>`, then `python3 bench/arch_profile.py report <M>`.
2. **Smoke across all recipes:** `python bench/container/smoke.py` (every recipe must pass before pushing an image).
3. **Full unit suite:** `bench/container/run.sh python -m pytest tests -q` (note: `tests/test_mxfp4.py` auto-skips in the trimmed runtime image where ROCm devel `clang++` for Quark JIT is omitted).
4. **Greedy A/B:** `e2e_check.py` plugin off (`STRIX_DISABLE=all`) vs on.
5. **KLD at depth:** `kld_check.py` at 2k and 32k (plus 128k where context allows) with `STRIX_WIKITEXT` set. Pass bar: noise-floor KLD (`~0.001–0.02` depending on quant/op) and unchanged PPL/top-1 unless intentionally changing arithmetic (document in `docs/performance.md`).
6. **Paired GSM8K (n = 250):** `python bench/container/gsm8k.py` off vs on + `--compare` (McNemar `p > 0.05`).
7. **Speed by depth & batched decode:** `bench/model/profile_model.py` (`2k–131k`, plus `256k` with int8 KV at `--gpu-memory-utilization 0.72`; batch `4,16` at `2k,8k`); no depth or batch slower than stock.
8. **Speculative equivalence & KV pressure:** `bench/container/spec_equiv.py` PASS across candidate draft counts, and `bench/container/kv_pressure.py <recipe>` PASS (confirming preemption occurred without corruption).

## Recipes & documentation

### File ownership
| File | Owns | Does not hold |
| --- | --- | --- |
| `README.md` | Overview, requirements, quick start, headline results, layout, license | Full recipe/kernel/result tables |
| `docs/docker.md` | Recipe roster, memory table (weights/KV/tokens/concurrency), overrides, memory guard, image build | Speed numbers |
| `docs/kernels.md` | `STRIX_DISABLE`/`STRIX_ENABLE` table, kernel registry, `strix-vllm` fork hooks, hardware notes | Model results |
| `docs/performance.md` | Method, summary, speed/speculation/NPU/accuracy tables, checkpoint notes | Recipe settings |
| `docs/hot-ab.md` | `bench/model/hot_ab.py` usage, arms, screening, limits | Model results |
| `CHANGELOG.md` | User-first release notes (Highlights, gains tables, collapsible kernel details) | Release-process boilerplate |
| `NOTES.md`, `docs/handoff.md` | Local working notes (gitignored, never published) | |

### Recipe conventions
- Recipe files under `docker/recipes/` are `<model>-<size>[-<quant>][-dflash2|-dspark].yaml`, lowercase, with matching service name. Allowed quant suffixes: none (`bf16`), `fp8`, `int8` (W8A16), `w8a8`, `int4`, `awq-int4`, `gptq-int4`, `awq-mxfp4`, `mxfp4`, `qat-int4`. Drop repo noise (`-it`, `-quark`, `-ct`, `-dynamic`, `-block`, `-mtp`); keep the checkpoint's own directory name under `/models/`.
- Each recipe `extends` `common.yaml` and overrides only what differs (defaults: `GPU_UTIL=0.85`, `int8_per_token_head` KV unless fp8/auto measured better, `TRITON_ATTN`, `131072` context, `--override-generation-config={...}` last from the model card or `generation_config.json`).
- Keep `docs/docker.md` as the single source of truth for per-checkpoint rows and memory numbers measured from `smoke.py` at `GPU_UTIL=0.85`. Keep family order consistent across `docs/docker.md` and `docs/performance.md` (bf16 first, then quantized in suffix order; `-dflash2`/`-dspark` directly under its base).
- Every published number must trace to a log or result file. Describe current behavior only (no stale "before fix" notes or cross-table footnotes); use relative links (`docker.md#memory-guard`).

### Changelog & releases
- Keep `CHANGELOG.md` free of boilerplate intro paragraphs (`# Changelog` goes straight into newest-first `## vX.Y.Z (YYYY-MM-DD): summary` entries covering both `libstrix` and `asf0/strix-vllm`, following semantic versioning).
- Order each release entry for humans first (omit sections that do not apply):
  1. `### Highlights` — 3–5 plain-English bullets, outcomes and numbers first.
  2. `### Performance & Efficiency` — compact Before vs. After table using measured numbers from `docs/performance.md` / `docs/docker.md`.
  3. `### New Models & Recipes`
  4. `### Features`
  5. `### Bug Fixes`
  6. `### Trade-offs & Breaking Changes`
  7. `<details><summary>Technical & kernel details</summary>` — collapsible block for HIP kernel names, C++ dispatch changes, and `strix-vllm` fork sync commits.
- **To cut a release:** add/rename the top `## vX.Y.Z (date): summary` entry in `CHANGELOG.md`, bump `version` in `pyproject.toml`, pin the fork commit in `docker/strix-vllm.ref`, commit, tag that fork commit `strix/vX.Y.Z` in `asf0/strix-vllm` (upstream vLLM owns plain `vX.Y.Z` tags there), and push tag `vX.Y.Z` here. `.github/workflows/image.yml` publishes `ghcr.io/asf0/strix-vllm:X.Y.Z` (`:latest` when highest), the GitHub release using the top `## ` block of `CHANGELOG.md`, and `libstrix-recipes-X.Y.Z.zip`.
