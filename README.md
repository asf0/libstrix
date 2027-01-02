# libstrix

**Fast vLLM on AMD Strix Halo** (Ryzen AI Max, Radeon 8060S, gfx1151).
One `docker compose` command serves Qwen4, Agent-Venus, ThinkingCap, NemoChonk-Nano-95B (Mistral 5),
Muse-Glimmer 1.5, gemma-4, Nemotron-3.5-Bolt-E4B, Nemotron-Labs-Cascade-3, Qwen3.6, MiniCPM-V, Qwen3.8,
Raon-1-mini, Inkling 2 Mini, LFM2.5, Flint, and Qwen3-Embedding-4B behind an
OpenAI-compatible API, with prefill 11–31x faster than stock vLLM at 64k and
decode up to 2.4x faster (more on gemma-4 and FP8 27B).

```sh
git clone https://github.com/asf0/libstrix && cd libstrix/docker/recipes
cp .env.example .env              # set MODELS=/path/to/your/models
docker compose -f qwen3.6-35b-fp8-df2.yaml up -d
```

First-time host setup (memory cap, BIOS) is in [Docker](#docker). Interactive benchmarks, install guide and model browser are at **[asf0.dev/libstrix](https://asf0.dev/libstrix/)**.

Under the hood, libstrix swaps gfx1151 HIP kernels and an optional **XDNA2 NPU**
prefill path into vLLM through a plugin with no vLLM source edits. Each kernel
rejects shapes outside its compiled geometry (`strix.select(op, **geometry)`),
leaving uncovered shapes on vLLM's own path. The Qwen4-35B-A3B 4-bit, mixed-precision
and W8A16 quantization kernels are written up in [Pushing Scalar Quantization Quality Without Unpacking Overhead](https://asf0.dev/research/scalar-quantization-strix-halo/).

## Results

One AMD Strix Halo (`gfx1151`) APU, default quantized KV (49-recipe roster in [docs/docker.md](docs/docker.md); full benchmark tables in [docs/performance.md](docs/performance.md)):

| Model | Served decode w/ draft (1 / 8 req) | Prefill (2k / 64k) |
| --- | ---: | ---: |
| **Qwen4-35B-A3B Strix-Mix-H128** | **95.2 / 218.4 tok/s** | 3,454 / 3,774 tok/s |
| **ThinkingCap-Qwen4-35B-A3B GSQ-W4A16** | **96.5 / 219.7 tok/s** | 3,580 / 3,821 tok/s |
| **Agent-Venus-125B-A6B Strix-Mix-H128** | **46.1 / 92.4 tok/s** | 1,578 / 1,799 tok/s |
| **NemoChonk-Nano-95B Strix-W5** | **59.6 / 152.4 tok/s** | 2,749 / 3,054 tok/s |
| **Muse-Glimmer-1.5-30B GSQ-W4A16** | **35.8 / 143.4 tok/s** | 961 / 830 tok/s |
| **gemma-4-26B-A4B GSQ-W4A16** | **96.0 / 325.3 tok/s** | 4,055 / 2,473 tok/s |
| **gemma-4-31B GSQ-W4A16** | **33.6 / 147.4 tok/s** | 701 / 492 tok/s |
| **Qwen3.6-35B-A3B Strix-Mix-H128** | **128.4 / 288.0 tok/s** | 4,240 / 2,966 tok/s |
| **MiniCPM-V-4.7-35B Strix-Mix-H128** | **120.9 / 273.5 tok/s** | 4,258 / 2,972 tok/s |
| **Qwen3.8-Flash-Next Strix-Mix-H128** | **54.3 / 114.2 tok/s** | 1,697 / 1,996 tok/s |
| **Qwen3.8-27B GSQ-W4A16** | **45.1 / 146.9 tok/s** | 810 / 685 tok/s |
| **Raon-1-mini GSQ-W4A16** | **82.5 / 199.4 tok/s** | 4,000 / 2,500 tok/s |
| **Inkling 2 Mini** | **63.1 / 173.0 tok/s** | 2,889 / 2,299 tok/s |
| **LFM2.5-24B-A2B GSQ-W4A16** | **108.6 / 224.9 tok/s** | 5,347 / 4,222 tok/s |
| **Flint v1.1 GSQ-W4A16** | **62.3 / 182.3 tok/s** | 4,339 / 2,502 tok/s |

- **vs. stock vLLM:** Prefill 11–31× faster at 64k and decode up to 2.4–13.5× faster (256k Qwen3.6-35B-A3B: 241 s vs. 7,568 s stock).
- **Quality:** Noise-floor KLD vs. stock (95–99% top-1 agreement) and unchanged GSM8K (McNemar `p > 0.05`); speculative drafts match no-draft outputs.
- **XDNA2 NPU prefill:** Automatic across all 10 NPU families (48 of 49 recipes — every generation recipe, `GPU_UTIL=0.80`, kernel 7.4+), cutting 8k prompt TTFT by 2–34% (up to `+51%` prefill throughput) at parity accuracy ([docs/docker.md#npu-prefill](docs/docker.md#npu-prefill)).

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
docker compose -f flashnext-gsq-df2.yaml up -d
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

## Support

Built and maintained on one machine in spare time — [Ko-fi tips](https://ko-fi.com/asfdev)
help cover hardware and testing costs.

## License

[GNU General Public License v3.0 only](LICENSE) (`GPL-3.0-only`). Files derived
from [vLLM](https://github.com/vllm-project/vllm) and the Inkling 2 Mini CIRU
runtime keep their Apache-2.0 license, and `csrc/moe/triton_math.h` retains
upstream ROCm OCML / Triton / LLVM attribution; see `NOTICE` for full third-party
and register-map notices.
