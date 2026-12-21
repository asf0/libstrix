# libstrix

**Fast vLLM on AMD Strix Halo** (Ryzen AI Max, Radeon 8060S, gfx1151).
One `docker compose` command serves Qwen4, NemoChonk-Nano-95B (Mistral 5),
Muse-Glimmer 1.5, gemma-4, Nemotron-3.5-Bolt-E4B, Qwen3.6, MiniCPM-V, Qwen3.8,
Raon-1-mini, Inkling 2 Mini, LFM2.5, Flint, Muse-Glimmer 1.0, and Qwen3-Embedding-4B behind an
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

One AMD Strix Halo (`gfx1151`) APU, default quantized KV (32-recipe roster in [docs/docker.md](docs/docker.md); benchmark tables in [docs/performance.md](docs/performance.md)):

| Model | Served decode w/ draft (1 / 8 req) | Prefill (2k / 64k) |
| --- | ---: | ---: |
| **Qwen4-35B-A3B Strix-W4-G16** | **85.4 / 199.1 tok/s** | 3,525 / 3,768 tok/s |
| **NemoChonk-Nano-95B Strix-W4** | **56.7 / 139.6 tok/s** | 2,632 / 2,959 tok/s |
| **Muse-Glimmer-1.5-30B INT4** | **44.6 / 155.4 tok/s** | 912 / 810 tok/s |
| **gemma-4-26B-A4B AWQ-Int4** | **107.6 / 343.8 tok/s** | 4,032 / 2,376 tok/s |
| **Qwen3.6-35B-A3B FP8** | **103.0 / 222.9 tok/s** | 4,080 / 2,690 tok/s |
| **MiniCPM-V-4.7 FP8** | **107.0 / 230.3 tok/s** | 4,339 / 2,782 tok/s |
| **Qwen3.8-Flash-Next AWQ** | **51.1 / 107.2 tok/s** | 1,519 / 1,587 tok/s |
| **Qwen3.8-27B AWQ-Int4** | **51.0 / 180.8 tok/s** | 698 / 545 tok/s |
| **Raon-1-mini** | **68.3 / 158.8 tok/s** | 4,339 / 2,542 tok/s |
| **Inkling 2 Mini** | **72.1 / 187.8 tok/s** | 2,702 / 2,200 tok/s |
| **LFM2.5-24B-A2B FP8** | **90.6 / 226.0 tok/s** | 5,802 / 3,989 tok/s |
| **Flint FP8** | **83.5 / 195.0 tok/s** | 4,741 / 2,570 tok/s |

- **vs. stock vLLM:** Prefill 11–31× faster at 64k and decode up to 2.4–13.5× faster (256k Qwen3.6-35B-A3B: 241 s vs. 7,568 s stock).
- **Quality:** Noise-floor KLD vs. stock (95–99% top-1 agreement) and unchanged GSM8K (McNemar `p > 0.05`); speculative drafts match no-draft outputs.
- **XDNA2 NPU prefill:** Automatic across all 5 NPU families (18 recipes, `GPU_UTIL=0.80`, kernel 7.4+), cutting long-prompt TTFT by ~3–23% at parity accuracy ([docs/docker.md#npu-prefill](docs/docker.md#npu-prefill)).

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
