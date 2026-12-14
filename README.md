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

First-time host setup (memory cap, BIOS) is in [Docker](#docker). Interactive benchmarks, install guide and model browser are at **[asf0.dev/libstrix](https://asf0.dev/libstrix/)**.

Under the hood, libstrix swaps gfx1151 HIP kernels and an optional **XDNA2 NPU**
prefill path into vLLM through a plugin with no vLLM source edits. Each kernel
rejects shapes outside its compiled geometry (`strix.select(op, **geometry)`),
leaving uncovered shapes on vLLM's own path. The Qwen4-35B-A3B 4-bit, mixed-precision
and W8A16 quantization kernels are written up in [Pushing Scalar Quantization Quality Without Unpacking Overhead](https://asf0.dev/research/scalar-quantization-strix-halo/).

## Results

One AMD Strix Halo (`gfx1151`) APU, default quantized KV (25-recipe roster in [docs/docker.md](docs/docker.md); benchmark tables in [docs/performance.md](docs/performance.md)):

| Model | Prefill (2k / 64k) | Served decode (1 / 8 req) |
| --- | ---: | ---: |
| **Qwen3.6-35B-A3B FP8** | 3,793 / 2,380 tok/s | **94.6 / 229.1 tok/s** |
| **Qwen4-35B-A3B Strix-W4-G16** | — | **80.5 / 200.2 tok/s** |
| **gemma-4-26B-A4B AWQ-Int4** | 3,938 / 2,338 tok/s | **82.2 / 317.6 tok/s** |
| **Inkling 2 Mini** | 2,663 / 2,285 tok/s | **74.2 / 183.5 tok/s** |
| **Flint FP8** | 4,763 / 2,545 tok/s | **72.6 / 194.2 tok/s** |
| **Raon-1-mini** | 4,154 / 2,497 tok/s | **70.0 / 159.5 tok/s** |
| **LFM2.5-24B-A2B FP8** | 5,769 / 4,045 tok/s | **68.0 / 231.3 tok/s** |
| **Qwen3.8-27B AWQ-Int4** | 688 / 517 tok/s | **44.5 / 167.1 tok/s** |
| **Qwen3.8-Flash-Next AWQ** | 1,532 / 1,906 tok/s | **39.9 / 96.5 tok/s** |

- **vs. stock vLLM:** Prefill 11–31× faster at 64k and decode up to 2.4–13.5× faster (256k Qwen3.6-35B-A3B: 241 s vs. 7,568 s stock).
- **Quality:** Noise-floor KLD vs. stock (95–99% top-1 agreement) and unchanged GSM8K (McNemar `p > 0.05`); speculative drafts match no-draft outputs.
- **XDNA2 NPU prefill:** Automatic where supported (kernel 7.4+), cutting long-prompt TTFT by ~5–8% at parity accuracy ([docs/docker.md#npu-prefill](docs/docker.md#npu-prefill)).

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
`bench/container/` (including `smoke.py`, `spec_equiv.py`, `spec_speed.py`,
`kv_pressure.py`, `gsm8k.py`, and `gauntlet.py`).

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
