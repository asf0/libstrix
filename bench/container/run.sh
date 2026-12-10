#!/usr/bin/env bash
# Runs a command inside the image, with this checkout at /work (the working
# directory), $MODELS at /models and the compile cache at /cache, so the offline bench
# scripts (bench/model/*.py) test the same build users get:
#
#   MODELS=/path/to/models bench/container/run.sh \
#     python bench/model/kld_check.py --model /models/Qwen3.6-35B-A3B-FP8 \
#       --depth 32768 --out /work/profiles/kld/ref.json
#
# STRIX_NPU=1 adds the NPU device and unlimited memlock (the NPU prefill path).
# STRIX_*, VLLM_*, RAON_* and HF_TOKEN from the shell are passed through; STRIX_WIKITEXT
# (the KLD corpus directory) is mounted at /wikitext. IMAGE
# defaults to strix-vllm:test (docker/build-test-image.sh).
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
: "${MODELS:?set MODELS to the host directory holding the model folders}"
# CACHE_TMPFS=1 keeps the compile caches in RAM instead of on disk, so local
# test runs do not write torch.compile/Triton artifacts to the SSD. Off by
# default; CACHE_SIZE caps it (default 8g).
if [ "${CACHE_TMPFS:-0}" = 1 ]; then
  cache_mount=(--tmpfs "/cache:size=${CACHE_SIZE:-8g},mode=1777,exec")
else
  cache=${CACHE:-$repo/docker/recipes/cache}
  mkdir -p "$cache"
  cache_mount=(-v "$cache":/cache)
fi
envs=()
while IFS='=' read -r k _; do
  case $k in STRIX_WIKITEXT) ;; STRIX_*|VLLM_*|RAON_*|HF_TOKEN) envs+=(-e "$k") ;; esac
done < <(env)
# The KLD corpus lives on the host: mount it and point the script at it.
if [ -n "${STRIX_WIKITEXT:-}" ]; then
  envs+=(-v "$STRIX_WIKITEXT":/wikitext:ro -e STRIX_WIKITEXT=/wikitext)
fi
# STRIX_NPU=1 gives the container the XDNA2 NPU and an unlimited memlock limit
# (the NPU runtime pins its weight panels and arenas).
npu=()
if [ "${STRIX_NPU:-0}" = 1 ]; then
  npu=(--device /dev/accel/accel0 --ulimit memlock=-1)
fi
# STRIX_DRI as in docker/recipes/.env (default /dev/dri): the gfx1151 only.
if [ -z "${STRIX_DRI:-}" ] && [ -f "$repo/docker/recipes/.env" ]; then
  STRIX_DRI=$(sed -n 's/^STRIX_DRI=//p' "$repo/docker/recipes/.env" | tail -1)
fi
exec docker run --rm --device /dev/kfd --device "${STRIX_DRI:-/dev/dri}" "${npu[@]}" --ipc host \
  --security-opt seccomp=unconfined \
  -v "$MODELS":/models:ro -v "$repo":/work "${cache_mount[@]}" -w /work \
  "${envs[@]}" "${IMAGE:-strix-vllm:test}" "$@"
