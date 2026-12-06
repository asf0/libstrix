# libstrix

**Fast vLLM on AMD Strix Halo** (Ryzen AI Max, Radeon 8060S, gfx1151).
One `docker compose` command serves Qwen3.6, Qwen3.8, Qwen4, gemma-4, LFM2.5,
MiniCPM-V, Muse-Glimmer, Flint and Inkling 2 Mini behind an OpenAI-compatible API, with
prefill 11-31x faster than stock vLLM at 64k context and decode up to 2.4x
faster (more on gemma-4 and the FP8 27B).

```sh
git clone https://github.com/asf0/libstrix && cd libstrix/docker/recipes
cp .env.example .env              # set MODELS=/path/to/your/models
docker compose -f qwen3.6-35b-a3b-fp8-dflash2.yaml up -d
```

Host setup (GPU memory cap, BIOS) is a one-time step; see [Docker](#docker).

Under the hood: HIP kernels tuned for gfx1151, a vLLM plugin that swaps them
into stock vLLM with no vLLM source changes, and an option to run prefill input
projections on the Strix Halo **XDNA2 NPU** while the GPU runs the rest of the
layer. Each kernel is compiled for one geometry, named in its entry point, and
rejects any shape it was not built for. `strix.select(op, **geometry)` reports
whether a kernel covers a shape; `None` means vLLM keeps its own path. The
plugin is a no-op on every other GPU.

## Results

Against stock upstream vLLM on one gfx1151 APU, single stream, int8 KV
(full tables in [docs/performance.md](docs/performance.md)):

- **Prefill** 1.7-4.4× faster at 2k and 11-31× at 64k (Flash-Next 1.7×,
  against a different baseline; Flint FP8 8.8× at 2k); at 256k the 35B
  prefills in 241 s against 7,568 s stock.
- **Decode** 1.9-2.4× on the 35B, LFM2.5 and the INT8 27B, 3-7× on gemma-4 at
  64k, 4.6× on Flint FP8, 13.5× on the FP8 27B, and at parity on the bf16 and
  AWQ 27B and the 35B W8A8. No configuration, single stream or batched, is
  slower than stock, apart from Qwen3.8-Flash-Next's short prompts on its
  disk-backed n-gram table.
- **Accuracy:** KLD against stock 0.001-0.006 on Qwen3.6 and Qwen3.8-27B (97-99 %
  top-1), higher on Flash-Next, gemma-4-26B and Raon-1-mini; GSM8K unchanged
  within noise on every model checked.
- **Speculative decoding:** every recipe but `lfm2.5-24b-a2b` and
  `raon-1-mini` speculates, with a draft model or the checkpoint's own head
  (Qwen4-35B-A3B's MTP head, `bench-inkling-2-mini`'s DSpark head); served, one
  request, it decodes Qwen3.8-27B FP8 at 21.7 tok/s
  (8.1 without), Muse-Glimmer-30B FP8 at 32.6 (7.9) and Qwen3.6-35B-A3B FP8
  at 86.0 (49.6). Outputs match the no-draft run except at near-ties.
- **Inkling 2 Mini** (NVFP4/MXFP8 experts, which gfx1151 has no FP4/FP8 hardware
  for): prefill 2.7k tok/s at 2k and 2.3k at 64k, decode 48.9 tok/s for one
  request; served with its DFlash 2 draft 65.1 tok/s for one request and 137.7
  for eight; recipe `inkling-2-mini-dflash2`. See
  [docs/performance.md](docs/performance.md#summary).
- **NPU prefill** (Flash-Next and the 27B bf16, on by itself where the XDNA2
  NPU is there, kernel 7.4+): libstrix's own NPU runtime and whole-array int8
  GEMM take the layers' input projections; served TTFT 6.2-7.0 % lower on the
  27B (8.8k-35k tokens) and 5.5-7.9 % on Flash-Next (8.8k-61k), single-request
  decode and short prompts unchanged, KLD at 16k against the NPU off 0.0019
  (27B) and 0.0145 (Flash-Next), GSM8K unchanged. Raon-1-mini has an opt-in
  path (`STRIX_ENABLE=npu`): TTFT 4.9-6.4 % lower (8.9k-35k tokens). See
  [docs/docker.md](docs/docker.md#npu-prefill).

## Docker

`ghcr.io/asf0/strix-vllm` bundles the [strix-vllm](https://github.com/asf0/strix-vllm)
fork (the commit pinned in `docker/strix-vllm.ref`, on a `vX.Y.x` release line,
currently `v0.1.x`), this plugin and ROCm 10.1 on Ubuntu 26.04 / Python 3.14.
Nothing to build. `docker/recipes/` has one compose file per tested model.

### Host setup (once)

The image cannot set these; they belong to the host kernel.

- **GPU memory.** By default the iGPU can map only part of the 128 GB, and
  every recipe asks for 85 % of it. Raise the cap on the kernel command line,
  but not to all of RAM: GPU memory is host memory the kernel cannot reclaim,
  so a cap near the total lets one run take the whole machine down. The
  recipes were tested with a 117 GiB cap (`amdgpu.gttsize` in MiB,
  `ttm.pages_limit` in 4 KiB pages). `amd_iommu=off` is also recommended for
  the GPU alone — every number in this README was measured with it — but it
  keeps the NPU off: the XDNA2 prefill path needs the IOMMU enabled, the GPU
  in a passthrough (identity) group, a kernel at 7.4 or newer, and the NPU's
  memory pinnable (`ulimits: memlock: -1`, set in every recipe through
  `common.yaml`). On Ubuntu, GPU-only:

  ```sh
  sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="/&amdgpu.gttsize=120000 ttm.pages_limit=30720000 amd_iommu=off /' /etc/default/grub
  sudo update-grub && sudo reboot
  cat /sys/class/drm/card*/device/mem_info_gtt_total   # ~117 GiB afterwards
  ```

  With the NPU, drop `amd_iommu=off` and boot with the GPU's IOMMU group in
  passthrough (e.g. `iommu.passthrough=1`); `/dev/accel/accel0` must exist
  after the reboot (the `amdxdna` driver).

- **BIOS.** Keep the dedicated VRAM (UMA frame buffer) small, e.g. 2 GB; the
  GPU uses the shared memory above, so a large carve-out only takes it away.
- **Docker** with Compose v2 (`docker.io docker-compose-v2` on Ubuntu). The
  amdgpu kernel driver must expose `/dev/kfd` and `/dev/dri`; no ROCm install is
  needed on the host.

### Running a model

```sh
git clone https://github.com/asf0/libstrix && cd libstrix/docker/recipes
cp .env.example .env              # set MODELS=/path/to/your/models
docker compose -f qwen3.8-flash-next-dflash2.yaml up -d
docker compose -f qwen3.8-flash-next-dflash2.yaml logs -f   # first start compiles: minutes
curl localhost:8000/v1/models
```

Each recipe serves `/models/<folder>` and downloads the model's Hugging Face
repo into `CACHE` when the folder is missing (gated repos such as gemma-4 need
`HF_TOKEN` in `.env`). For local testing that should not write compile
artifacts to the SSD, point `CACHE` at a tmpfs directory such as
`/dev/shm/strix-cache`, or set `CACHE_TMPFS=1` for the bench scripts. Run one
model at a time; each takes most of the 128 GB.

See [docs/docker.md](docs/docker.md) for every recipe with its memory and KV
capacity, the settings you can override (`GPU_UTIL`, `MAX_MODEL_LEN`, `MTP`,
`SPEC_TOKENS`, ...), the memory guard and how to build the image.

The image ships the [strix-vllm](https://github.com/asf0/strix-vllm) fork
rather than stock vLLM: it streams Qwen3.8-Flash-Next's n-gram table from
disk, runs Flint and Raon-1-mini on ROCm, supports
`--use-replayssm` on the Qwen GDN models, hands Flint's and LFM2.5's hidden
states to their DFlash 2 and DSpark drafts, and gives draft models their own
KV cache pool. The kernels themselves run on stock vLLM.

## Building from source

### Requirements

- A gfx1151 APU (Strix Halo / Radeon 8060S) and a ROCm install that ships
  `hipcc`.
- The ROCm build of PyTorch, CMake >= 3.26 and Ninja.
- vLLM with `vllm.general_plugins` entry-point support.

Build against the same torch and ROCm that the vLLM process loads — the
extension links against that torch, and a mismatch fails at import.

### Build and install

```sh
export ROCM_PATH=/opt/rocm          # your ROCm install
source /path/to/venv/bin/activate   # the python that runs vLLM
./build.sh                          # -> python/strix/_C.so, build/npu/libstrix_npu.so
pip install --no-deps --no-build-isolation -e .
```

`build.sh` compiles with `$ROCM_PATH/lib/llvm/bin/clang++`; `STRIX_GPU_ARCH`
overrides the target architecture (default `gfx1151`) and `MAX_JOBS` the build
parallelism (default 8). The NPU runtime `libstrix_npu.so` is plain C++ (no
torch or ROCm link). Its core programs are built with llvm-aie, AMD's compiler
for the NPU's AIE2P cores (the version the Dockerfile's `aie` stage pins):
`make -C csrc/npu/kernels PEANO=/path/to/llvm-aie OUT=<dir> chain`, then
`STRIX_NPU_CHAIN_ELF_DIR=<dir> ./build.sh` embeds them; without them the
library needs `STRIX_NPU_CHAIN_ELF_DIR` at run time.

## Using it with vLLM

Installing the package registers the `vllm.general_plugins` entry point
`strix`. It activates only on ROCm + gfx1151 and logs a single line when it
does. `STRIX_DISABLE=all`, or a comma-separated list of kernel names, keeps
vLLM's own kernels for A/B runs; `STRIX_ENABLE` turns on the ones that are
off by default. [docs/kernels.md](docs/kernels.md) lists every kernel, what
it replaces and when it applies, plus how to add one.

## Tests and benchmarks

```sh
python -m pytest tests -q          # per-kernel correctness vs torch references
bench/run_guarded.sh python bench/kernels/moe_gemm.py   # etc.; one GPU job at a time
```

`bench/run_guarded.sh` kills the whole process group if host `MemAvailable`
drops below `STRIX_MIN_AVAIL_GB` (default 10) or after `STRIX_TIMEOUT_S`
(default 3600): GPU memory is host RAM on this APU and an OOM takes the
machine down.

`bench/model/profile_model.py` + `tools/analyze_trace.py` give per-kernel phase
breakdowns under rocprofv3 (use `--enforce-eager` for models whose graph
replay hangs the profiler); the W8A16/W4A16 linears report their mainloop,
activation-quantize pass and split-K reduce as separate categories, since
which of the three dominates decides the next tile change.
`bench/model/e2e_check.py` and `bench/model/gsm8k_check.py` are greedy and
accuracy A/B checks with and without the plugin; `bench/model/kld_check.py`
needs a wikitext-2-raw directory via `--corpus` or `STRIX_WIKITEXT`.
`bench/model/hot_ab.py` ranks kernel variants inside one running engine,
edited HIP kernels included ([docs/hot-ab.md](docs/hot-ab.md)).

## Layout

```
csrc/           HIP kernels (attn, gdn, gemm, moe, norm) + shared headers
csrc/npu/       the XDNA2 NPU runtime, array configuration, chain GEMM and core programs
python/strix/   torch.ops.strix bindings and the kernel/geometry table
python/strix_vllm/  the vLLM plugin: one module per swapped subsystem
bench/kernels/  per-kernel microbenchmarks against vLLM's own kernels
bench/model/    model-level checks: phase profiling, KLD, e2e and GSM8K A/B
bench/arch/     architecture profiler: layers, kernel coverage, per-layer timings (docs/kernels.md#profiling-an-architecture)
tools/          trace analysis and kernel tuning helpers
tools/npu/      NPU device tools and bring-up rules (tools/npu/README.md)
tests/          per-kernel correctness against torch references
```

Conventions for docs, recipes and model names are in [AGENTS.md](AGENTS.md).

## Support

libstrix is built and tested on one machine in spare time. If it saves you
time, [a Ko-fi tip](https://ko-fi.com/asfdev) helps keep the tests and
development going.

## License

| what | license |
| --- | --- |
| libstrix 0.1.0 and 0.2.0, this repository (the commits `release: v0.1.0` and `release: v0.2.0` on `main`) | GPL-3.0-only (`LICENSE`) |
| files derived from [vLLM](https://github.com/vllm-project/vllm) and the Inkling 2 Mini CIRU runtime | Apache-2.0, in their headers; `NOTICE` lists them |
| the history of `main` up to commit `4f1c06f` | MIT |
| libstrix in the images `ghcr.io/asf0/strix-vllm:0.1.0` and `:0.2.0`, every build | GPL-3.0-only |
| libstrix in the images from 0.3.0 on | libstrix License ([docs/image-license.md](docs/image-license.md)) |
| the strix-vllm fork, [asf0/strix-vllm](https://github.com/asf0/strix-vllm) | Apache-2.0 |

- **Source:** this repository holds libstrix up to 0.2.0. From 0.3.0 on,
  libstrix ships in the image only. The GPL images carry `LICENSE`, `NOTICE`
  and `SOURCE` (the source link) in `/opt/strix`; `docker/relicense/` builds
  their license layer.
- **libstrix License, 0.3.0 on:** run the libstrix components for any
  purpose, personal or commercial, and share the unmodified image; do not
  copy them out, modify or reverse engineer them.
- **Third-party software** in the images (vLLM through the strix-vllm fork,
  PyTorch, ROCm) keeps its own licenses. `NOTICE` lists the register maps and
  formats the NPU runtime implements.
