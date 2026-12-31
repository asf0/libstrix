#!/usr/bin/env bash
# Builds python/strix/_C.so for gfx1151, with the NPU runtime (csrc/npu) linked
# in, and the dev-only C ABI build of that runtime, build/npu/libstrix_npu.so.
# Source the vLLM env script first so python, hipcc and torch come from the venv
# the library will be loaded into.
#
# STRIX_NPU_CHAIN_ELF_DIR=<dir> embeds the chain GEMM's core ELFs from <dir>
# (`make -C csrc/npu/kernels chain OUT=<dir> PEANO=...`) in _C.so and
# libstrix_npu.so; without it the CMake cache keeps its value (empty: the
# runtime then needs the variable at run time).
#
# STRIX_W8S_LEGACY=0 omits the legacy wvSplitK schedule in w8a16_skinny_gemm.hip
# (1,152 kernels / ~20 MB of .hip_fatbin); default ON locally so dev/bench tests
# keep the wvSplitK oracle, OFF in docker/Dockerfile release images.
#
# STRIX_DISPATCH_ONLY=1 builds only the C++ dispatch layer of _C.so
# (csrc/dispatch, csrc/registry, and the NPU runtime csrc/npu; no HIP kernels)
# in build-dispatch/ (BUILD_DIR), writing build-dispatch/strix/_C.so and
# _C.buildid and leaving python/strix alone: a few seconds, for CPU tests of
# that layer (tests/test_dispatch_common.py). The full build also writes
# python/strix/_C.buildid, the build id strix_vllm hashes into vLLM's
# compile-cache key.
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="${TMPDIR:-$HOME/.cache/pip-tmp}"
mkdir -p "$TMPDIR"
# torch's CMake config builds for every GPU it detects unless this is set, and
# a second GPU (an R9700, gfx1201) may be present next to the gfx1151.
export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-${STRIX_GPU_ARCH:-gfx1151}}"
opts=()
[ -n "${STRIX_NPU_CHAIN_ELF_DIR:-}" ] && opts+=(-DSTRIX_NPU_CHAIN_ELF_DIR="$STRIX_NPU_CHAIN_ELF_DIR")
if [ "${STRIX_DISPATCH_ONLY:-0}" = 1 ]; then
  build=${BUILD_DIR:-build-dispatch}
  opts+=(-DSTRIX_DISPATCH_ONLY=ON)
else
  build=${BUILD_DIR:-build}
  opts+=(-DSTRIX_DISPATCH_ONLY=OFF)
fi
cmake -S . -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="${ROCM_PATH:?source the ROCm env first}/lib/llvm/bin/clang++" \
  -DCMAKE_CXX_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
  -DPython_EXECUTABLE="$(command -v python)" \
  -DSTRIX_GPU_ARCH="${STRIX_GPU_ARCH:-gfx1151}" \
  -DSTRIX_W8S_LEGACY="${STRIX_W8S_LEGACY:-ON}" \
  "${opts[@]}"
cmake --build "$build" -j "${MAX_JOBS:-8}"
