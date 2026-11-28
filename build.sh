#!/usr/bin/env bash
# Builds python/strix/_C.so for gfx1151 and the NPU runtime build/npu/libstrix_npu.so.
# Source the vLLM env script first so python, hipcc and torch come from the venv
# the library will be loaded into.
#
# STRIX_NPU_CHAIN_ELF_DIR=<dir> embeds the chain GEMM's core ELFs from <dir>
# (`make -C csrc/npu/kernels chain OUT=<dir> PEANO=...`) in libstrix_npu.so;
# without it the CMake cache keeps its value (empty: the library then needs
# the variable at run time).
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="${TMPDIR:-$HOME/.cache/pip-tmp}"
mkdir -p "$TMPDIR"
# torch's CMake config builds for every GPU it detects unless this is set, and
# a second GPU (an R9700, gfx1201) may be present next to the gfx1151.
export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-${STRIX_GPU_ARCH:-gfx1151}}"
npu=()
[ -n "${STRIX_NPU_CHAIN_ELF_DIR:-}" ] && npu=(-DSTRIX_NPU_CHAIN_ELF_DIR="$STRIX_NPU_CHAIN_ELF_DIR")
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="${ROCM_PATH:?source the ROCm env first}/lib/llvm/bin/clang++" \
  -DCMAKE_CXX_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
  -DPython_EXECUTABLE="$(command -v python)" \
  -DSTRIX_GPU_ARCH="${STRIX_GPU_ARCH:-gfx1151}" \
  "${npu[@]}"
cmake --build build -j "${MAX_JOBS:-8}"
