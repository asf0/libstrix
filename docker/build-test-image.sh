#!/usr/bin/env bash
# Builds a local test image (default tag strix-vllm:test) for the container
# tests in bench/container/, without a full 40-minute build or a push: it takes
# a published image (BASE, default ghcr.io/asf0/strix-vllm:latest) and copies
# over the Python files that changed since that image was built, in this
# libstrix checkout and in the strix-vllm checkout at STRIX_VLLM (both compared
# with the commits recorded in the image). Changes that need compiling (csrc/,
# CMake, vLLM C++/CUDA sources) are refused: run docker/build-and-push.sh for
# those.
#
#   STRIX_VLLM=/path/to/strix-vllm docker/build-test-image.sh
#
# A local BASE built from uncommitted changes records "<sha>-dirty": files are
# then compared with that commit, so compiled sources that were uncommitted at
# build time show as changed. COMPILED_IN_BASE=1 states that BASE already holds
# the compiled code of this checkout and copies only the Python files.
#
# STRIX_C_SO=/path/to/_C.so layers that library (built on the host with
# ./build.sh, or in a container, against the base image's torch and ROCm)
# and the _C.buildid next to it over the image's, for fast iteration on the
# C++ dispatch layer without a full build: changes to csrc/, CMakeLists.txt
# and build.sh are then taken as compiled into that library. The script warns
# when the library's build id differs from this checkout's sources. Every
# image built here is checked with `import strix` (no GPU needed).
set -euo pipefail
c_so=${STRIX_C_SO:+$(realpath -m "$STRIX_C_SO")}
cd "$(dirname "$0")/.."
BASE=${BASE:-ghcr.io/asf0/strix-vllm:latest}
TAG=${TAG:-strix-vllm:test}
STRIX_VLLM=${STRIX_VLLM:?set STRIX_VLLM to the strix-vllm checkout}
SP=/opt/venv/lib/python3.14/site-packages

refs=$(docker run --rm --entrypoint cat "$BASE" /opt/strix/strix-vllm.ref /opt/strix/libstrix.ref)
vllm_ref=$(echo "$refs" | sed -n 1p)
strix_ref=$(echo "$refs" | sed -n 2p)

# A local build from a checkout with uncommitted changes records "<sha>-dirty"
# (docker/build-and-push.sh). Diff against the commit itself: that copies
# every file changed since it, a superset of what differs from the image.
# A file that was dirty in the image and has since been reverted is not
# copied, so the image keeps its old contents.
base_commit() { # repo name ref -> commit, or exit
  local ref=${3%-dirty}
  if ! git -C "$1" cat-file -e "$ref^{commit}" 2>/dev/null; then
    echo "$2: commit ${3:-<none>} recorded in $BASE is not in $1; fetch it or use another BASE" >&2
    exit 1
  fi
  [ "$ref" = "$3" ] || echo "$2: $BASE was built from uncommitted changes on ${ref:0:10}; files changed then and reverted since keep the image's contents" >&2
  echo "$ref"
}
case "$vllm_ref $strix_ref" in *-dirty*) dirty_base=1 ;; *) dirty_base=0 ;; esac
if [ -n "$c_so" ]; then
  c_id=$(dirname "$c_so")/_C.buildid
  [ -f "$c_so" ] || { echo "STRIX_C_SO=$c_so: no such file" >&2; exit 1; }
  [ -f "$c_id" ] || { echo "$c_id missing: STRIX_C_SO needs the _C.buildid built with it" >&2; exit 1; }
  so_id=$(tr -d '[:space:]' < "$c_id")
  grep -q "$so_id" "$c_so" || { echo "$c_id ($so_id) was not written by the build of $c_so" >&2; exit 1; }
  here_id_on=$(python3 csrc/dispatch/buildid.py --root . --extra "arch=${STRIX_GPU_ARCH:-gfx1151}" --extra dispatch_only=0 --extra w8s_legacy=1)
  here_id_off=$(python3 csrc/dispatch/buildid.py --root . --extra "arch=${STRIX_GPU_ARCH:-gfx1151}" --extra dispatch_only=0 --extra w8s_legacy=0)
  if [ "$so_id" != "$here_id_on" ] && [ "$so_id" != "$here_id_off" ]; then
    echo "note: $c_so was built from other C++ sources than this checkout (build id ${so_id:0:12}, checkout ${here_id_on:0:12})" >&2
  fi
fi
compiled() { # repo-name path -> refuse, unless COMPILED_IN_BASE=1 or STRIX_C_SO
  if [ -n "$c_so" ] && [ "$1" = libstrix ]; then
    return 0
  fi
  if [ "${COMPILED_IN_BASE:-0}" = 1 ]; then
    echo "$1: $2 differs from the base commit; COMPILED_IN_BASE=1, taking the image's build" >&2
    return 0
  fi
  echo "$1: $2 changed and needs a full build (docker/build-and-push.sh)" >&2
  [ "$dirty_base" = 0 ] || echo "    (if $BASE was built with this change, COMPILED_IN_BASE=1)" >&2
  exit 1
}
vllm_ref=$(base_commit "$STRIX_VLLM" strix-vllm "$vllm_ref")
strix_ref=$(base_commit . libstrix "$strix_ref")

changed() { # repo base_ref -> changed and untracked paths, one per line
  { git -C "$1" diff --name-only "$2"; git -C "$1" ls-files --others --exclude-standard; } | sort -u
}
# Listed before the loops: a git failure inside their process substitution
# would not stop the script under set -e.
vllm_changed=$(changed "$STRIX_VLLM" "$vllm_ref")
strix_changed=$(changed . "$strix_ref")

ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
{
  echo "FROM $BASE"
  n=0
  while read -r f; do
    [ -n "$f" ] || continue
    case $f in
      vllm/*.py) ;;
      vllm/*|csrc/*|CMakeLists.txt|cmake/*|setup.py|requirements/*)
        compiled strix-vllm "$f"
        continue ;;
      *) continue ;;
    esac
    if [ ! -e "$STRIX_VLLM/$f" ]; then
      echo "strix-vllm: $f was deleted; a full build is needed" >&2
      exit 1
    fi
    mkdir -p "$ctx/vllm-src/$(dirname "$f")"
    cp "$STRIX_VLLM/$f" "$ctx/vllm-src/$f"
    n=$((n + 1))
  done <<< "$vllm_changed"
  [ -d "$ctx/vllm-src" ] && echo "COPY vllm-src/vllm/ $SP/vllm/"
  rm_strix=()
  while read -r f; do
    [ -n "$f" ] || continue
    case $f in
      python/strix/*.py|python/strix_vllm/*.py)
        if [ -e "$f" ]; then
          mkdir -p "$ctx/strix-src/$(dirname "${f#python/}")"
          cp "$f" "$ctx/strix-src/${f#python/}"
        else
          rm_strix+=("$SP/${f#python/}")
        fi ;;
      docker/entrypoint.sh) cp "$f" "$ctx/entrypoint.sh" ;;
      csrc/*|CMakeLists.txt|build.sh|pyproject.toml)
        compiled libstrix "$f" ;;
    esac
  done <<< "$strix_changed"
  if [ -n "$c_so" ]; then
    mkdir -p "$ctx/strix-src/strix"
    cp "$c_so" "$ctx/strix-src/strix/_C.so"
    cp "$c_id" "$ctx/strix-src/strix/_C.buildid"
  fi
  [ -d "$ctx/strix-src" ] && echo "COPY strix-src/ $SP/"
  [ "${#rm_strix[@]}" -gt 0 ] && echo "RUN rm -f ${rm_strix[*]}"
  [ -f "$ctx/entrypoint.sh" ] && echo "COPY entrypoint.sh /opt/strix/entrypoint.sh"
  echo "LABEL org.opencontainers.image.description=\"test overlay on $BASE\""
} > "$ctx/Dockerfile"
echo "--- overlay on $BASE (strix-vllm ${vllm_ref:0:10}, libstrix ${strix_ref:0:10}):"
(cd "$ctx" && find . -type f ! -name Dockerfile | sort | sed 's/^/    /')
docker build -q -t "$TAG" "$ctx" > /dev/null
# No GPU needed: catches Python on a _C.so of another ABI (a base from before
# a C++ change, or STRIX_C_SO built from other sources) and vLLM hook/signature
# drift before running any container test.
docker run --rm --entrypoint "" "$TAG" python -c "import strix" \
  || { echo "$TAG: import strix fails in the new image" >&2; exit 1; }
docker run --rm --entrypoint "" -v "$PWD/tests:/tmp/tests:ro" "$TAG" \
  python -m pytest -p no:cacheprovider /tmp/tests/test_vllm_contracts.py /tmp/tests/test_qwen4_npu_deepstack.py -q \
  || { echo "$TAG: vLLM contract / deepstack checks failed in the new image" >&2; exit 1; }
echo "built $TAG"
