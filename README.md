# libstrix

**Fast vLLM on AMD Strix Halo** (Ryzen AI Max, Radeon 8060S, gfx1151).
One `docker compose` command serves Qwen3.6, Qwen3.8, Qwen4, gemma-4, LFM2.5,
MiniCPM-V, Muse-Glimmer, Flint, Inkling 2 Mini and Raon-1-mini behind an
OpenAI-compatible API, with prefill 11–31x faster than stock vLLM at 64k and
decode up to 2.4x faster (more on gemma-4 and FP8 27B).

```sh
git clone https://github.com/asf0/libstrix && cd libstrix/docker/recipes
cp .env.example .env              # set MODELS=/path/to/your/models
docker compose -f qwen3.6-35b-a3b-fp8-dflash2.yaml up -d
```

First-time host setup (memory cap, BIOS) is in [Docker](#docker).

Under the hood, libstrix swaps gfx1151 HIP kernels and an optional **XDNA2 NPU**
prefill path into vLLM through a plugin with no vLLM source edits. Each kernel
rejects shapes outside its compiled geometry (`strix.select(op, **geometry)`),
leaving uncovered shapes on vLLM's own path.

## Results

Against stock upstream vLLM on one gfx1151 APU, single stream, int8 KV (full
tables in [docs/performance.md](docs/performance.md)):

- **Prefill:** 1.7–4.4x faster at 2k and 11–31x at 64k (Flash-Next 1.7x vs
  stock baseline; Flint FP8 8.8x at 2k); at 256k Qwen3.6-35B-A3B prefills in
  241 s vs 7,568 s stock.
- **Decode:** 1.9–2.4x on 35B, LFM2.5 and INT8 27B, 3–7x on gemma-4 at 64k, 4.6x
  on Flint FP8, 13.5x on FP8 27B, and at parity on bf16/AWQ 27B and 35B W8A8.
- **Speculative decoding:** served single-request outputs match no-draft runs
  except near-ties — Qwen3.8-27B AWQ/FP8 `44.5 / 31.0` tok/s (`167.1 / 137.6` at 8),
  Muse-Glimmer-30B FP8 `32.6` (7.9), Qwen3.6-35B-A3B FP8 **94.6** (`229.1` at 8),
  Qwen4-35B-A3B GPTQ-Int4 **89–90** (`231` at 8 with `w4rescore`, `83.7 / 240.8`
  `spec_equiv`), gemma-4-26B-A4B AWQ/FP8 **82.2 / 80.4** (`317.6 / 266.2` at 8),
  Inkling 2 Mini DFlash 2 **74.2** (`183.5` at 8; `72.3 / 137.9 / 178.8` across
  `1 / 4 / 8`), and Raon-1-mini DFlash 2 **70.0** (`159.5` at 8;
  `69.6 / 121.7 / 165.6` across `1 / 4 / 8`).
- **Accuracy:** KLD vs stock 0.001–0.006 on Qwen3.6 / Qwen3.8-27B (97–99 % top-1),
  `0.00248` (`0.9910` top-1) on Inkling 2 Mini at 8k, and `0.01649` (`0.9532`
  top-1) on Raon-1-mini at 8k (int8 KV); GSM8K unchanged within noise.
- **NPU prefill:** automatic on Qwen4-35B-A3B (`GPU_UTIL=0.80`, up to
  `4,425 tok/s` served prefill and `4,554 tok/s` offline on GPTQ-Int4),
  Qwen3.8-Flash-Next and Qwen3.8-27B bf16 when the XDNA2 NPU
  (`/dev/accel/accel0`) is available (kernel 7.4+); opt-in on Raon-1-mini
  (`STRIX_ENABLE=npu`). Cuts long-prompt TTFT by ~5–8 % at parity KLD/GSM8K
  ([docs/docker.md#npu-prefill](docs/docker.md#npu-prefill)).

## Docker

`ghcr.io/asf0/strix-vllm` bundles [strix-vllm](https://github.com/asf0/strix-vllm)
(pinned in `docker/strix-vllm.ref`), this plugin and ROCm on Ubuntu 26.04 /
Python 3.14.

### Host setup (once)

- **GPU memory cap:** Raise GTT above the default, below total RAM (~117 GiB on
  128 GB hosts so OOM guards work). Keep `amd_iommu=off` for GPU-only runs, or
  drop it and boot with `iommu.passthrough=1` (`amdxdna`, kernel 7.4+) for NPU
  prefill:
  ```sh
  # GPU-only (omit amd_iommu=off and add iommu.passthrough=1 when using XDNA2 NPU)
  sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="/&amdgpu.gttsize=120000 ttm.pages_limit=30720000 amd_iommu=off /' /etc/default/grub
  sudo update-grub && sudo reboot
  ```
- **BIOS & Docker:** Set UMA frame buffer small (e.g. 2 GB) and install Docker
  with Compose v2 (`docker.io docker-compose-v2`). Recipes bind `/dev/kfd`,
  `/dev/dri` and `/dev/accel` with `ulimits: memlock: -1` via
  [common.yaml](docker/recipes/common.yaml).

### Running a model

```sh
cd docker/recipes && cp .env.example .env   # set MODELS=/path/to/models
docker compose -f qwen3.8-flash-next-dflash2.yaml up -d
curl localhost:8000/v1/models
```

Run one model at a time. Missing weights download into `MODELS` using `HF_TOKEN`
if gated; set `CACHE=/dev/shm/strix-cache` (or `CACHE_TMPFS=1` for harnesses)
to keep compile caches off SSD. See [docs/docker.md](docs/docker.md) for the
recipe table, overrides, memory guard and image builds.

## Building from source

Requires a `gfx1151` APU, ROCm (`hipcc`), PyTorch ROCm matching vLLM,
CMake >= 3.26, Ninja and vLLM with `vllm.general_plugins` support:

```sh
export ROCM_PATH=/opt/rocm
source /path/to/vllm-venv/bin/activate
./build.sh                          # -> python/strix/_C.so (and embedded NPU ELFs if configured)
pip install --no-deps --no-build-isolation -e .
```

Key build variables: `STRIX_GPU_ARCH` (default `gfx1151`), `MAX_JOBS` (8),
`STRIX_NPU_CHAIN_ELF_DIR` (embedded XDNA2 chain ELFs built via
`make -C csrc/npu/kernels PEANO=... OUT=<dir> chain`).

## Using it with vLLM

Installing registers the `strix` `vllm.general_plugins` entry point (active only
on ROCm `gfx1151`). Use `STRIX_DISABLE=<name|all>` or `STRIX_ENABLE=<name>` to
toggle individual kernels for A/B testing; see [docs/kernels.md](docs/kernels.md).

## Tests and benchmarks

```sh
python -m pytest tests -q
bench/run_guarded.sh python bench/kernels/moe_gemm.py
```

`bench/run_guarded.sh` aborts if host `MemAvailable` drops below
`STRIX_MIN_AVAIL_GB` (default 10) or past `STRIX_TIMEOUT_S` (3600). Model checks
in `bench/model/` include `profile_model.py` (+ `tools/analyze_trace.py`),
`e2e_check.py`, `gsm8k_check.py`, `kld_check.py` (`STRIX_WIKITEXT`) and
`hot_ab.py` ([docs/hot-ab.md](docs/hot-ab.md)). Container tests live under
`bench/container/`.

## Layout

- `csrc/` — HIP kernels (`attn`, `conv`, `gdn`, `gemm`, `loop`, `mhc`, `moe`,
  `norm`), `dispatch/`, `registry/`, `npu/`, `npu_gpu/`
- `python/strix/`, `python/strix_vllm/` — `_C` bindings, kernel table and vLLM hooks
- `docker/` — `Dockerfile`, `entrypoint.sh` memory guard, compose recipes (`docker/recipes/`)
- `bench/` — `kernels/`, `model/`, `container/`, `arch/` (`bench/arch_profile.py`)
- `tools/` — trace analyzers and NPU bring-up tools ([tools/npu/README.md](tools/npu/README.md))
- `tests/` — unit and GPU parity suite

See [AGENTS.md](AGENTS.md) for development, naming and testing rules.

## Support

Built and maintained on one machine in spare time — [Ko-fi tips](https://ko-fi.com/asfdev)
help cover hardware and testing costs.

## License

[GNU General Public License v3.0 only](LICENSE) (`GPL-3.0-only`). Files derived
from [vLLM](https://github.com/vllm-project/vllm) and the Inkling 2 Mini CIRU
runtime keep their Apache-2.0 license, and `csrc/moe/triton_math.h` retains
upstream ROCm OCML / Triton / LLVM attribution; see `NOTICE` for full third-party
and register-map notices.
