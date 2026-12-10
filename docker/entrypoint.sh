#!/usr/bin/env bash
# `vllm serve <model> <flags>` for the recipes in recipes/. A first argument
# that is a command on PATH runs instead (`... bash`, `... python -c`).
# The model folder falls back to $HF_REPO (downloaded into /cache/huggingface)
# when it is not mounted under /models. MTP=<n> adds the MTP speculative config;
# MTP_VOCAB=<n> restricts a Qwen4Exp MTP draft head to a vocabulary prefix.
# REPLAYSSM=1 adds --use-replayssm whenever the run speculates (MTP, or a
# --speculative-config in the recipe, e.g. DFlash 2),
# EXTRA_ARGS (word-split) are appended last and win over the recipe's flags.
#
# gfx1151 GPU memory is host RAM, and the kernel cannot reclaim it: a run that
# overcommits takes the whole machine down rather than this container. vLLM
# therefore runs in its own process group, and the group is killed when host
# MemAvailable drops below STRIX_MIN_AVAIL_GB (default 9), or when less than
# STRIX_MIN_GPU_FREE_GB (default 14) of the GPU's memory cap is left: the
# driver runs out a few GB before mem_info_gtt_used reaches the cap, and then
# the kernel OOM-kills the host while MemAvailable still looks healthy.
# 0 disables either check.
set -euo pipefail
# Store Python bytecode under /cache/pycache instead of /opt/venv so the
# runtime image stays small while warm boots skip re-parsing Python modules.
if [ -w /cache ]; then
  unset PYTHONDONTWRITEBYTECODE
  export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/cache/pycache}"
  mkdir -p "$PYTHONPYCACHEPREFIX"
else
  export PYTHONDONTWRITEBYTECODE=1
fi
# Compose passes unset switches as empty strings; vLLM cannot parse an empty
# VLLM_ENABLE_STARTUP_PLAN (the plugin then picks its default).
[ -n "${VLLM_ENABLE_STARTUP_PLAN:-}" ] || unset VLLM_ENABLE_STARTUP_PLAN

if [ $# -gt 0 ] && command -v "$1" >/dev/null 2>&1; then
  exec "$@"
fi
model=${1:?usage: <model path or HF id> [vllm serve flags]}
shift
if [ ! -e "$model" ] && [ -n "${HF_REPO:-}" ]; then
  echo "strix-vllm: $model not mounted, using $HF_REPO from Hugging Face" >&2
  model=$HF_REPO
fi
spec=()
speculates=0
if [ -n "${MTP:-}" ] && [ "$MTP" != 0 ]; then
  draft_vocab=
  if [ -n "${MTP_VOCAB:-}" ] && [ "$MTP_VOCAB" != 0 ]; then
    draft_vocab=", \"mtp_draft_vocab_size\": $MTP_VOCAB"
  fi
  spec=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $MTP$draft_vocab}")
  speculates=1
fi
for arg in "$@"; do
  case $arg in --speculative-config*) speculates=1 ;; --use-replayssm) speculates=0; break ;; esac
done
# ReplaySSM: one GDN state per request instead of one per draft position, which
# frees KV cache (Qwen3.5-family GDN models; the recipes that support it set
# REPLAYSSM=1). Skipped when the recipe already passes the flag itself.
if [ "$speculates" = 1 ] && [ "${REPLAYSSM:-0}" = 1 ]; then
  spec+=(--use-replayssm)
fi
echo "strix-vllm: vllm $(cut -c1-10 /opt/strix/strix-vllm.ref)," \
  "libstrix $(cut -c1-10 /opt/strix/libstrix.ref), model $model" >&2

# shellcheck disable=SC2086
setsid vllm serve "$model" --host 0.0.0.0 --port 8000 \
  --served-model-name "${SERVED_MODEL_NAME:-$(basename "$model")}" \
  "$@" "${spec[@]}" ${EXTRA_ARGS:-} &
pid=$!

# Read the checkpoint, then the draft's, into the page cache with one
# sequential reader while vLLM imports, resolves its config and starts the
# engine (15-30 s before its loader opens the first weight file); it stops
# when the engine starts, if vLLM exits, or if MemAvailable drops low
# (python/strix_vllm/prefetch.py). STRIX_PREFETCH=0 turns it off.
prefetch_pid=
if [ "${STRIX_PREFETCH:-1}" != 0 ]; then
  prefetch_dirs=("$model")
  next_is_spec=0
  for arg in "$@" "${spec[@]}"; do
    if [ "$next_is_spec" = 1 ]; then
      next_is_spec=0
      d=$(sed -n 's/.*"model": *"\([^"]*\)".*/\1/p' <<<"$arg")
      [ -n "$d" ] && prefetch_dirs+=("$d")
      continue
    fi
    case $arg in
      --speculative-config) next_is_spec=1 ;;
      --speculative-config=*)
        d=$(sed -n 's/.*"model": *"\([^"]*\)".*/\1/p' <<<"$arg")
        [ -n "$d" ] && prefetch_dirs+=("$d") ;;
    esac
  done
  python3 -m strix_vllm.prefetch --vllm-pid "$pid" "${prefetch_dirs[@]}" &
  prefetch_pid=$!
fi

# setsid makes vLLM its own process-group leader; wait until it has, so a
# group kill reaches the API server and its EngineCore child.
for _ in $(seq 50); do
  [ "$(cut -d' ' -f5 "/proc/$pid/stat" 2>/dev/null)" = "$pid" ] && break
  sleep 0.1
done
stop_prefetch() {
  if [ -n "$prefetch_pid" ]; then
    kill "-${1:-TERM}" "$prefetch_pid" 2>/dev/null || true
    wait "$prefetch_pid" 2>/dev/null || true
    prefetch_pid=
  fi
}
stop() {
  stop_prefetch "$1"
  kill "-$1" -- "-$pid" 2>/dev/null || kill "-$1" "$pid" 2>/dev/null || true
}
trap 'stop TERM' TERM INT

min_kb=$(( ${STRIX_MIN_AVAIL_GB:-9} * 1024 * 1024 ))
gpu_min=$(( ${STRIX_MIN_GPU_FREE_GB:-14} * 1024 * 1024 * 1024 ))
# Watch the gfx1151's GTT: /sys/class/drm lists every GPU in the machine, also
# ones the container cannot open (KFD refuses to describe those).
strix_render=
for node in /sys/class/kfd/kfd/topology/nodes/*; do
  gfx=0 minor=
  while read -r key val; do
    case $key in gfx_target_version) gfx=$val ;; drm_render_minor) minor=$val ;; esac
  done < "$node/properties" 2>/dev/null
  if [ "$gfx" = 110501 ] && [ -e "/dev/dri/renderD$minor" ]; then
    strix_render=$minor
    break
  fi
done
if [ -n "$strix_render" ] && [ -r "/sys/class/drm/renderD$strix_render/device/mem_info_gtt_used" ]; then
  gtt=/sys/class/drm/renderD$strix_render/device
else
  gtt=$(ls -d /sys/class/drm/card*/device 2>/dev/null | while read -r d; do
    [ -r "$d/mem_info_gtt_used" ] && echo "$d" && break; done)
fi
gtt_total=0
[ -n "$gtt" ] && read -r gtt_total < "$gtt/mem_info_gtt_total"
overcommit() { # $1 = reason
  echo "strix-vllm: $1; stopping vLLM before the machine runs out of memory." \
    "Lower GPU_UTIL, MAX_MODEL_LEN or MAX_NUM_SEQS." >&2
  stop KILL
  wait "$pid" 2>/dev/null || true
  exit 137
}
while kill -0 "$pid" 2>/dev/null; do
  # Reap prefetch as soon as it finishes so PID 1 never leaves a zombie.
  if [ -n "$prefetch_pid" ] && ! kill -0 "$prefetch_pid" 2>/dev/null; then
    wait "$prefetch_pid" 2>/dev/null || true
    prefetch_pid=
  fi
  if (( gpu_min > 0 && gtt_total > 0 )); then
    read -r used < "$gtt/mem_info_gtt_used"
    if (( gtt_total - used < gpu_min )); then
      overcommit "GPU memory $(( used >> 30 ))/$(( gtt_total >> 30 )) GiB, less than STRIX_MIN_GPU_FREE_GB=${STRIX_MIN_GPU_FREE_GB:-14} left"
    fi
  fi
  if (( min_kb > 0 )); then
    while read -r key kb _; do
      [ "$key" = MemAvailable: ] && break
    done < /proc/meminfo
    if (( kb < min_kb )); then
      overcommit "host MemAvailable $(( kb >> 20 )) GiB < STRIX_MIN_AVAIL_GB=${STRIX_MIN_AVAIL_GB:-9}"
    fi
  fi
  sleep 0.2
done
stop_prefetch TERM
wait "$pid"
