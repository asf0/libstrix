# syntax=docker/dockerfile:1
# strix-vllm: the asf0/strix-vllm fork + the libstrix plugin, built for gfx1151
# (Strix Halo). ROCm, torch and Triton come as gfx1151 wheels from AMD's index;
# only vLLM's C++ and libstrix compile here. Build from the libstrix checkout:
#
#   docker build -f docker/Dockerfile -t strix-vllm .
#
# STRIX_VLLM_REF pins the fork; libstrix is the build context. A local fork
# checkout (commits not on GitHub yet) comes in as the named context
# strix-vllm-local, a git repository (docker/build-and-push.sh passes a bare
# clone with STRIX_VLLM_LOCAL=/path/to/strix-vllm):
#
#   docker build --build-context strix-vllm-local=/tmp/strix-vllm.git ...
#
# Layers, least to most often changed, so an update re-downloads only what
# changed: ROCm, torch, Triton and the pinned packages (all from the toolchain
# stage: they change only with the pins), vLLM, libstrix (with the NPU
# runtime libstrix_npu.so and its core ELFs), then the commit stamps. vLLM and
# libstrix compile through ccache in a BuildKit cache mount, so a local rebuild
# recompiles only the files that changed.

ARG UBUNTU=ubuntu:26.04
# The builder stage starts from this: the local `toolchain` stage by default,
# or a prebuilt toolchain image (CI passes ghcr.io/asf0/strix-vllm-toolchain:<hash>).
ARG TOOLCHAIN=toolchain

# Empty unless --build-context strix-vllm-local=... replaces it.
FROM scratch AS strix-vllm-local

# The programs of the XDNA2 NPU's AIE2P cores for the chain GEMM
# (csrc/npu/kernels, gemm_chain_{headw,headn,member,tail}.elf): hand-scheduled
# assembly assembled and linked with llvm-aie ("Peano"), AMD's open-source
# compiler for those cores, from its pinned nightly wheel (the one mlir-aie
# pins in utils/peano-requirements.txt). The checked-in assembly is the
# generator's output: the touch keeps make from regenerating it whatever the
# checkout's file times, and check-chain runs the generator's schedule through
# its timing model and compares its output with the checked-in files.
# _C.so and libstrix_npu.so embed the ELFs (builder stage, STRIX_NPU_CHAIN_ELF_DIR).
FROM python:3.13-slim-trixie AS aie
ARG LLVM_AIE_VERSION=22.0.0.2026102001+4f5df13d
ARG LLVM_AIE_SHA256=63c988f06bd7359737f881443b5166ade847efd1e5d27d57d8481ee406e62d41
RUN apt-get update && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir numpy==2.5.4 \
    && pip install --no-cache-dir --no-deps "llvm-aie @ https://github.com/Xilinx/llvm-aie/releases/download/nightly/llvm_aie-${LLVM_AIE_VERSION}-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl#sha256=${LLVM_AIE_SHA256}"
COPY csrc/npu/kernels /src/libstrix/csrc/npu/kernels
RUN cd /src/libstrix/csrc/npu/kernels \
    && touch gemm_chain_*.S chain_sched.h chain_model.h \
    && make OUT=/stage/npu-kernels \
        PEANO="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/llvm-aie" \
        chain check-chain \
    && find /stage/npu-kernels -type f ! -name 'gemm_chain_*.elf' -delete \
    && find /stage/npu-kernels -mindepth 1 -type d -empty -delete \
    && ls -l /stage/npu-kernels

# >>> toolchain: .github/workflows/image.yml keys the prebuilt toolchain image
# on the text from here to "<<< toolchain" plus docker/constraints.txt, so
# edits elsewhere in this file do not rebuild it.
FROM ${UBUNTU} AS base
ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
# Triton builds its launcher with the host C compiler and Python headers at
# first use, so both stages need them.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.14 python3.14-venv python3.14-dev gcc g++ libnuma1 libdrm2 \
        libelf1t64 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && python3.14 -m venv /opt/venv
# The ROCm SDK lives inside the wheels; these mirror the host env script.
ENV SP=/opt/venv/lib/python3.14/site-packages
ENV ROCM_PATH=${SP}/_rocm_sdk_devel \
    ROCM_HOME=${SP}/_rocm_sdk_devel \
    HIP_PATH=${SP}/_rocm_sdk_devel \
    LD_LIBRARY_PATH=${SP}/torch/lib:${SP}/_rocm_sdk_core/lib:${SP}/_rocm_sdk_devel/lib:${SP}/_rocm_sdk_libraries/lib \
    PYTHONPATH=${SP}/_rocm_sdk_core/share/amd_smi \
    VLLM_TARGET_DEVICE=rocm \
    PYTORCH_ROCM_ARCH=gfx1151

# Everything that depends only on the pins below (docker/constraints.txt), not
# on the fork or libstrix: built once and
# reused by .github/workflows/image.yml.
FROM base AS toolchain
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ \
        rocm==10.1.0 rocm-bootstrap==0.1.0 rocm-sdk-core==10.1.0 rocm-sdk-devel==10.1.0 \
        rocm-sdk-libraries==10.1.0 rocm-sdk-device-gfx1151==10.1.0 \
        torch==2.14.0+rocm10.1.0 amd-torch-device-gfx1151==2.14.0+rocm10.1.0 \
        amd-torch-device-gfx115x==2.14.0+rocm10.1.0 \
        torchvision==0.29.0a0+rocm10.1.0 amd-torchvision-device-gfx1151==0.29.0a0+rocm10.1.0 \
        torchaudio==2.11.0.3+rocm10.1.0 triton==3.8.0+git669b31ac.rocm10.1.0
# Expands the devel tree (hipcc, headers, CMake configs) and links the gfx1151
# device files into it; ROCM_PATH points there.
RUN rocm-sdk init && test -x "$ROCM_PATH/lib/llvm/bin/clang++"
COPY docker/constraints.txt /tmp/constraints.txt
# The rest of the working venv at its exact versions. --no-deps: that venv was
# assembled with several no-deps installs, so the set runs but does not resolve.
# --ignore-requires-python: amd-quark's py3 wheel is capped below 3.14 but runs.
RUN pip install --no-deps --ignore-requires-python -r /tmp/constraints.txt \
    && python -c "import torch; assert torch.version.hip, torch.__version__"
# <<< toolchain

FROM ${TOOLCHAIN} AS runtime-libs
# Uninstall build-only, dev, cloud-storage, telemetry, plotting, ONNX, video,
# audio, and Mistral packages before staging /opt/venv for runtime. Keep
# opentelemetry-api (imported by vllm's API server) and pytest (for
# bench/container tests).
RUN pip uninstall -y \
        llvmlite numba pyarrow pandas plotly datasets evaluate \
        onnx onnx-ir onnxscript onnxslim \
        cmake ruff build wheel pyproject-hooks setuptools-scm setuptools-rust pybind11 \
        runai-model-streamer runai-model-streamer-azure runai-model-streamer-gcs runai-model-streamer-s3 \
        boto3 botocore s3transfer \
        azure-core azure-identity azure-storage-blob isodate msal msal-extensions \
        google-api-core google-auth google-cloud-core google-cloud-storage \
        google-crc32c google-resumable-media googleapis-common-protos proto-plus pyasn1 pyasn1-modules \
        anthropic torchaudio timm grpcio grpcio-reflection \
        opentelemetry-exporter-http-transport opentelemetry-exporter-otlp \
        opentelemetry-exporter-otlp-common opentelemetry-exporter-otlp-proto-common \
        opentelemetry-exporter-otlp-proto-grpc opentelemetry-exporter-otlp-proto-http \
        opentelemetry-proto opentelemetry-sdk opentelemetry-semantic-conventions \
        opentelemetry-semantic-conventions-ai \
        peft accelerate tensorizer \
        opencv-python-headless scipy \
        cryptography redis hiredis sentry-sdk narwhals rignore supervisor fastapi-cloud-cli \
    && pip uninstall -y pip
# The runtime needs only _rocm_sdk_core and _rocm_sdk_libraries: no recipe
# loads a file from _rocm_sdk_devel, and nothing compiles with hipcc at
# runtime (Triton has its own LLVM and builds its launcher with gcc; the image
# leaves out tilelang, see docs/docker.md#building-the-image). Also unused at
# runtime: static libraries, rpp, unreferenced ROCm libs/kpacks (keep
# libhipdnn_backend.so* because torch/_rocm_init.py preloads it), LLVM's
# tools, headers and MLIR (comgr links only libLLVM and libclang-cpp; the clang
# resource headers and device bitcode stay for hiprtc), hipify, rocgdb and its
# per-Python bindings for versions other than 3.14, PyTorch tests/headers/AOTriton
# flash images, and Triton's NVIDIA CUDA binaries. Strip non-kpack ELFs (ELFs
# carrying .rocm_kpack_ref break if passed through GNU strip) and drop .pyc
# bytecode caches.
# This stage depends only on the toolchain, so its layers keep their digests
# from one build to the next until the pins change. The big trees move to
# /stage so the runtime stage copies each as its own layer (no layer near the
# registry's 10 GB limit); what stays in /opt/venv is the pinned packages.
RUN mkdir -p /stage/rocm \
    && mv "$SP"/_rocm_sdk_core "$SP"/_rocm_sdk_libraries /stage/rocm/ \
    && rm -rf "$SP"/_rocm_sdk_devel \
    && cd /stage/rocm \
    && find . -name '*.a' -delete \
    && rm -rf _rocm_sdk_libraries/lib/librpp.so* \
        _rocm_sdk_libraries/lib/libMIOpenCKGroupedConv_gfx1151.so \
        _rocm_sdk_libraries/lib/hipdnn_plugins \
        _rocm_sdk_libraries/.kpack/solver_lib_gfx1151.kpack \
        _rocm_sdk_libraries/.kpack/rccl_lib_gfx1151.kpack \
        _rocm_sdk_libraries/.kpack/sparse_lib_gfx1151.kpack \
        _rocm_sdk_libraries/.kpack/rand_lib_gfx1151.kpack \
        _rocm_sdk_core/lib/host-math/lib/librocm-openblas64.so* \
        _rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_gallium_drv_video.so* \
        _rocm_sdk_core/lib/rocprofiler-sdk \
        _rocm_sdk_core/lib/librocjitsu_gfx1250_b0_to_a0.so* \
        _rocm_sdk_core/lib/libhsa_hotswap_rocjitsu.so* \
        _rocm_sdk_core/lib/librocdxg.so* \
        _rocm_sdk_core/lib/librocdecode.so* \
        _rocm_sdk_core/lib/librocjpeg.so* \
        _rocm_sdk_core/lib/librocm-dbgapi.so* \
        _rocm_sdk_core/lib/roctracer \
        _rocm_sdk_core/lib/opencl \
        _rocm_sdk_core/share/roctracer \
        _rocm_sdk_core/share/opencl \
        _rocm_sdk_core/share/rocprofiler-sdk \
        _rocm_sdk_core/share/rocprofiler-sdk-rocpd \
        _rocm_sdk_core/share/rocgdb \
        _rocm_sdk_core/share/doc \
        _rocm_sdk_core/libexec/hipify \
        _rocm_sdk_core/bin/roccoremerge \
        _rocm_sdk_core/bin/hipify-perl \
        _rocm_sdk_core/bin/hrr-playback \
        _rocm_sdk_core/bin/clinfo \
        _rocm_sdk_core/bin/rocprofv3 \
        _rocm_sdk_core/include/CL \
        _rocm_sdk_core/include/roctracer \
        _rocm_sdk_core/lib/llvm/bin _rocm_sdk_core/lib/llvm/include \
        _rocm_sdk_core/lib/llvm/lib/libMLIR* _rocm_sdk_core/lib/llvm/lib/libmlir_* \
        _rocm_sdk_core/lib/llvm/lib/libclang.so* _rocm_sdk_core/lib/llvm/lib/libomptarget* \
        _rocm_sdk_core/lib/llvm/lib/libLLVMOffload* \
        _rocm_sdk_core/lib/llvm/lib/clang/*/lib \
        _rocm_sdk_core/lib/llvm/lib/clang/*/finclude \
        _rocm_sdk_core/bin/hipify-clang _rocm_sdk_core/bin/rocgdb* _rocm_sdk_core/bin/rocgcore* \
        _rocm_sdk_core/lib/python3.1[0-3] \
    && rm -rf "$SP"/triton/backends/nvidia/bin "$SP"/triton/backends/nvidia/lib \
        "$SP"/triton/backends/nvidia/include \
        "$SP"/mistral_common/data "$SP"/pycountry/locales "$SP"/pycountry/tests \
    && mv "$SP/torch" "$SP/triton" /stage/ \
    && rm -rf /stage/torch/test /stage/torch/include /stage/torch/share \
        /stage/torch/lib/libtorchbind_test.so \
        /stage/torch/lib/libjitbackend_test.so /stage/torch/lib/libc10d_hip_test.so \
        /stage/triton/FileCheck /stage/triton/_C/libproton.so \
    && find /stage/torch/bin -mindepth 1 ! -name torch_shm_manager -delete \
    && for v in /stage/torch/lib/libaotriton_v2.so.*; do \
        [ -f "$v" ] && ln -sf "$(basename "$v")" /stage/torch/lib/libaotriton_v2.so && break; \
       done \
    && python - <<'EOF'
import os, subprocess
for base_dir in ("/stage", "/opt/venv"):
    for root, _, files in os.walk(base_dir):
        for f in files:
            if ".so" not in f:
                continue
            p = os.path.join(root, f)
            if os.path.islink(p):
                continue
            try:
                with open(p, "rb") as fp:
                    if fp.read(4) != b"\x7fELF":
                        continue
            except OSError:
                continue
            sec = subprocess.check_output(["readelf", "-S", "-W", p], text=True, stderr=subprocess.DEVNULL)
            if "kpack" in sec:
                continue
            subprocess.run(["strip", "--strip-unneeded", p], stderr=subprocess.DEVNULL)
EOF
RUN find /stage /opt/venv -name __pycache__ -type d -exec rm -rf {} +

FROM ${TOOLCHAIN} AS builder
RUN apt-get update && apt-get install -y --no-install-recommends ccache \
    && rm -rf /var/lib/apt/lists/*
# ccache in a BuildKit cache mount (kept across local builds, not in the image).
# vLLM's setup.py uses ccache when it is installed; libstrix's CMake reads the
# launcher variables. BASEDIR/NOHASHDIR keep hits across source directories.
ENV CCACHE_DIR=/root/.cache/ccache \
    CCACHE_BASEDIR=/src \
    CCACHE_NOHASHDIR=true \
    CCACHE_MAXSIZE=20G \
    CMAKE_CXX_COMPILER_LAUNCHER=ccache \
    CMAKE_HIP_COMPILER_LAUNCHER=ccache
ARG STRIX_VLLM_REPO=https://github.com/asf0/strix-vllm.git
ARG STRIX_VLLM_REF=dev
RUN --mount=type=bind,from=strix-vllm-local,target=/mnt/strix-vllm \
    if git -C /mnt/strix-vllm rev-parse --git-dir >/dev/null 2>&1; then \
        git -c safe.directory='*' clone /mnt/strix-vllm /src/strix-vllm; \
    else \
        git clone --filter=blob:none "$STRIX_VLLM_REPO" /src/strix-vllm; \
    fi \
    && git -C /src/strix-vllm checkout "$STRIX_VLLM_REF" \
    && git -C /src/strix-vllm rev-parse HEAD > /src/strix-vllm.ref
# The fork clone has no upstream release tags; stamp the next release (the fork
# follows upstream main) plus the fork commit instead of setuptools-scm's 0.1.devN
# fallback.
ARG VLLM_BASE_VERSION=0.35.0.dev0
ARG MAX_JOBS=8
RUN --mount=type=cache,target=/root/.cache/ccache,id=strix-ccache \
    cd /src/strix-vllm \
    && VLLM_VERSION_OVERRIDE="$VLLM_BASE_VERSION+strix.g$(cut -c1-10 /src/strix-vllm.ref)" \
       MAX_JOBS=$MAX_JOBS pip install --no-build-isolation --no-deps . \
    && ccache --show-stats | grep -E "Hits|Misses" || true
# Kernels first, from only the files they compile from: an edit to the docs,
# recipes, tests or Python does not recompile them. build.sh builds _C.so (with
# the NPU runtime linked in) and the runtime's C ABI build libstrix_npu.so, both
# with the chain core ELFs embedded (the build fails if CMake did not embed them).
COPY CMakeLists.txt build.sh /src/libstrix/
COPY csrc /src/libstrix/csrc
COPY --from=aie /stage/npu-kernels /src/npu-kernels
RUN --mount=type=cache,target=/root/.cache/ccache,id=strix-ccache \
    cd /src/libstrix && MAX_JOBS=$MAX_JOBS STRIX_W8S_LEGACY=0 STRIX_NPU_CHAIN_ELF_DIR=/src/npu-kernels ./build.sh \
    && test -s build/strix_npu_chain_elfs.cpp \
    && install -D build/npu/libstrix_npu.so /stage/strix-lib/libstrix_npu.so
COPY pyproject.toml LICENSE NOTICE /src/libstrix/
COPY LICENSES /src/libstrix/LICENSES
COPY python /src/libstrix/python
ARG LIBSTRIX_REF=unknown
RUN cd /src/libstrix && pip install --no-build-isolation --no-deps . \
    && echo "$LIBSTRIX_REF" > /src/libstrix.ref
# vLLM's and libstrix's installed files (their RECORD), each staged as a tree
# the runtime stage copies over / as its own layer (without .pyc bytecode;
# non-kpack ELF shared objects are stripped).
RUN python - <<'EOF'
import importlib.metadata as md, os, pathlib, shutil, subprocess
sp = os.environ["SP"]
for dist, dest in (("vllm", "/stage/vllm"), ("libstrix", "/stage/libstrix")):
    n = 0
    for f in md.distribution(dist).files:
        p = pathlib.Path(str(f))
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        if "helion" in p.parts and p.name.startswith("nvidia_") and p.suffix == ".json":
            continue
        src = os.path.normpath(os.path.join(sp, str(f)))
        if os.path.isfile(src):
            dst = dest + src
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            if ".so" in os.path.basename(dst) and not os.path.islink(dst):
                try:
                    with open(dst, "rb") as fp:
                        is_elf = fp.read(4) == b"\x7fELF"
                except OSError:
                    is_elf = False
                if is_elf:
                    sec = subprocess.check_output(["readelf", "-S", "-W", dst], text=True, stderr=subprocess.DEVNULL)
                    if "kpack" not in sec:
                        subprocess.run(["strip", "--strip-unneeded", dst], stderr=subprocess.DEVNULL)
            n += 1
    print(dist, n, "files")
EOF

FROM ${UBUNTU} AS runtime-base
ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH
# Triton compiles its C launcher stub with gcc and Python headers at first use.
# g++ and static Python/libc archives are not needed at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.14 python3.14-dev gcc libnuma1 libdrm2 \
        libelf1t64 ca-certificates curl tini \
    && rm -rf /var/lib/apt/lists/* \
    /usr/lib/python3.14/config-*/libpython3.14*.a \
    /usr/lib/x86_64-linux-gnu/libc.a \
    /usr/lib/x86_64-linux-gnu/libm*.a \
    /usr/share/doc /usr/share/man /usr/share/info /usr/share/locale \
    /usr/share/bash-completion /usr/share/fish /usr/share/zsh /usr/share/lintian
ENV SP=/opt/venv/lib/python3.14/site-packages
# Without the devel tree the ROCm root is _rocm_sdk_core.
ENV ROCM_PATH=${SP}/_rocm_sdk_core \
    ROCM_HOME=${SP}/_rocm_sdk_core \
    HIP_PATH=${SP}/_rocm_sdk_core \
    LD_LIBRARY_PATH=${SP}/torch/lib:${SP}/_rocm_sdk_core/lib:${SP}/_rocm_sdk_libraries/lib \
    PYTHONPATH=${SP}/_rocm_sdk_core/share/amd_smi \
    VLLM_TARGET_DEVICE=rocm \
    PYTORCH_ROCM_ARCH=gfx1151

FROM runtime-base AS runtime
# Layers from least to most often changed (see the header). Both _rocm_sdk_*
# trees in one layer.
COPY --from=runtime-libs /stage/rocm/ ${SP}/
COPY --from=runtime-libs /stage/torch ${SP}/torch
COPY --from=runtime-libs /stage/triton ${SP}/triton
COPY --from=runtime-libs /opt/venv /opt/venv
COPY docker/entrypoint.sh /opt/strix/entrypoint.sh
COPY --from=builder /stage/vllm/ /
COPY --from=builder /stage/libstrix/ /
# The NPU runtime's C ABI build, for the frozen ctypes copy of npu.py
# (tests/legacy_npu) that bench/kernels/npu_port_check.py compares strix._C's
# runtime with on the device; strix_vllm uses the runtime linked into _C.so.
COPY --from=builder /stage/strix-lib/libstrix_npu.so /opt/strix/lib/libstrix_npu.so
COPY --from=builder /src/strix-vllm.ref /src/libstrix.ref /opt/strix/
# libstrix's license and third-party notices (LICENSE covers strix, strix_vllm,
# _C.so and libstrix_npu.so; vLLM, torch and ROCm keep their own).
COPY --from=builder /src/libstrix/LICENSE /src/libstrix/NOTICE /opt/strix/
COPY --from=builder /src/libstrix/LICENSES /opt/strix/LICENSES
# Compile, Triton and HF caches go to /cache; the recipes mount a persistent
# host directory there by default, or a tmpfs for local test runs.
ENV XDG_CACHE_HOME=/cache \
    PYTHONPYCACHEPREFIX=/cache/pycache \
    VLLM_CACHE_ROOT=/cache/vllm \
    TRITON_CACHE_DIR=/cache/triton \
    HF_HOME=/cache/huggingface
# A check, not a layer of files: no bytecode written; verify imports, CPU-only
# vLLM hook contracts (catches upstream signature/module breaks before push),
# and Triton's gcc launcher path.
RUN --mount=type=bind,source=tests,target=/tmp/tests,readonly \
    cd /tmp && PYTHONDONTWRITEBYTECODE=1 python -c "import ctypes, vllm, vllm.entrypoints.launchers.api_server.entry, vllm.parser.engine.registered_adapters, model_hosting_container_standards.sagemaker, strix, strix_vllm, torch; torch.classes.strix.NpuRuntime; print('vllm', vllm.__version__, '| strix kernels', len(strix.kernels()), '| npu abi', ctypes.CDLL('/opt/strix/lib/libstrix_npu.so').strix_npu_abi_version())" \
    && PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider /tmp/tests/test_vllm_contracts.py /tmp/tests/test_qwen4_npu_deepstack.py -q \
    && inc=$(python -c "import sysconfig; print(sysconfig.get_path('include'))") \
    && printf '#include <Python.h>\nint probe(void) { return 0; }\n' > /tmp/triton_probe.c \
    && gcc /tmp/triton_probe.c -O3 -shared -fPIC -Wno-psabi -I"$inc" -o /tmp/triton_probe.so \
    && rm -f /tmp/triton_probe.c /tmp/triton_probe.so
ARG BUILD_DATE
LABEL org.opencontainers.image.source=https://github.com/asf0/libstrix \
      org.opencontainers.image.description="vLLM (asf0/strix-vllm) with the libstrix plugin for AMD Strix Halo (gfx1151)" \
      org.opencontainers.image.licenses="GPL-3.0-only AND Apache-2.0 AND MIT" \
      org.opencontainers.image.created=${BUILD_DATE}
EXPOSE 8000
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/strix/entrypoint.sh"]
