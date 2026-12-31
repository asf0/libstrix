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
# Offline drift check for locally mounted checkpoints (e.g. asf0/*): hashes a
# single small index/config file (<15 ms) against EXPECTED_WEIGHTS_SHA
# (`<file>:<sha256>` or `<sha256>`) and prints a non-blocking warning on mismatch.
if [ -d "$model" ] && [ -n "${EXPECTED_WEIGHTS_SHA:-}" ] && [ "${STRIX_SKIP_WEIGHTS_SHA:-0}" != 1 ]; then
  sha_spec=${EXPECTED_WEIGHTS_SHA}
  sha_file=
  case "$sha_spec" in
    *:*)
      sha_file=${sha_spec%%:*}
      sha_want=${sha_spec#*:}
      ;;
    *)
      sha_want=$sha_spec
      for cand in model.safetensors.index.json consolidated.safetensors.index.json config.json params.json; do
        if [ -r "$model/$cand" ]; then
          sha_file=$cand
          break
        fi
      done
      ;;
  esac
  sha_want=$(printf '%s' "$sha_want" | tr 'A-F' 'a-f')
  if [ -z "$sha_file" ] || [ ! -r "$model/$sha_file" ]; then
    echo "strix-vllm: WARNING: expected metadata file '${sha_file:-index.json}' not found in $model (EXPECTED_WEIGHTS_SHA check skipped)" >&2
  elif command -v sha256sum >/dev/null 2>&1; then
    sha_got=$(sha256sum "$model/$sha_file" | awk '{print $1}')
    case "$sha_got" in
      "$sha_want"*) ;;
      *)
        hint_repo=${HF_REPO:-<repo>}
        hint_dir=$(basename "$model")
        echo "strix-vllm: WARNING: $model/$sha_file SHA256 mismatch (local ${sha_got:0:12} != recipe ${sha_want:0:12}); local weights may be outdated. Refresh with: hf download $hint_repo --local-dir \"\$MODELS/$hint_dir\" (or pass STRIX_SKIP_WEIGHTS_SHA=1 to silence)" >&2
        ;;
    esac
  fi
fi
spec=()
speculates=0
if [ -n "${MTP:-}" ] && [ "$MTP" != 0 ]; then
  draft_vocab=
  if [ -n "${MTP_VOCAB:-}" ] && [ "$MTP_VOCAB" != 0 ]; then
    draft_vocab=", \"mtp_draft_vocab_size\": $MTP_VOCAB"
  fi
  mtp_schedule=
  if [ -n "${MTP_SCHEDULE:-}" ]; then
    mtp_schedule=", \"num_speculative_tokens_per_batch_size\": $MTP_SCHEDULE"
  fi
  spec=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $MTP$draft_vocab$mtp_schedule}")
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
echo "strix-vllm: vllm $(cut -c1-10 /opt/strix/strix-vllm.ref 2>/dev/null || echo unknown)," \
  "libstrix $(cut -c1-10 /opt/strix/libstrix.ref 2>/dev/null || echo unknown), model $model" >&2

min_kb=$(( ${STRIX_MIN_AVAIL_GB:-9} * 1024 * 1024 ))
gpu_min=$(( ${STRIX_MIN_GPU_FREE_GB:-14} * 1024 * 1024 * 1024 ))
sys_root=${STRIX_SYSFS:-/sys}
meminfo=${STRIX_MEMINFO:-/proc/meminfo}
# Watch the gfx1151's GTT: /sys/class/drm lists every GPU in the machine, also
# ones the container cannot open (KFD refuses to describe those).
strix_render=
for node in "$sys_root"/class/kfd/kfd/topology/nodes/*; do
  gfx=0 minor=
  while read -r key val; do
    case $key in gfx_target_version) gfx=$val ;; drm_render_minor) minor=$val ;; esac
  done < "$node/properties" 2>/dev/null || true
  if [ "$gfx" = 110501 ] && [ -e "/dev/dri/renderD$minor" ]; then
    strix_render=$minor
    break
  fi
done
if [ -n "$strix_render" ] && [ -r "$sys_root/class/drm/renderD$strix_render/device/mem_info_gtt_used" ]; then
  gtt="$sys_root/class/drm/renderD$strix_render/device"
else
  gtt=$(ls -d "$sys_root"/class/drm/card*/device 2>/dev/null | while read -r d; do
    [ -r "$d/mem_info_gtt_used" ] && echo "$d" && break; done || true)
fi
gtt_total=0
[ -n "$gtt" ] && [ -r "$gtt/mem_info_gtt_total" ] && read -r gtt_total < "$gtt/mem_info_gtt_total"

if [ "${STRIX_AUTO_GPU_UTIL:-1}" != 0 ]; then
  req_util=
  req_idx=
  req_eq=0
  # EXTRA_ARGS is appended last and wins over the recipe's flags, so the clamp
  # pass has to read it too: word-split it into the list it inspects, and stop
  # passing it separately once its words are part of "$@".
  # shellcheck disable=SC2206
  extra_args=(${EXTRA_ARGS:-})
  nargs=$#
  args=("$@" "${extra_args[@]}")
  i=0
  while [ "$i" -lt "${#args[@]}" ]; do
    case "${args[$i]}" in
      --gpu-memory-utilization=*)
        req_util=${args[$i]#--gpu-memory-utilization=}
        req_idx=$i
        req_eq=1
        ;;
      --gpu-memory-utilization)
        if [ $((i + 1)) -lt "${#args[@]}" ]; then
          req_util=${args[$((i + 1))]}
          req_idx=$((i + 1))
          req_eq=0
          i=$((i + 1))
        fi
        ;;
    esac
    i=$((i + 1))
  done
  if [ -n "$req_util" ]; then
    gtt_used=0
    [ -n "$gtt" ] && [ -r "$gtt/mem_info_gtt_used" ] && read -r gtt_used < "$gtt/mem_info_gtt_used"
    mem_total_kb=0
    mem_avail_kb=0
    if [ -r "$meminfo" ]; then
      while read -r key kb _; do
        case $key in
          MemTotal:) mem_total_kb=$kb ;;
          MemAvailable:) mem_avail_kb=$kb ;;
        esac
      done < "$meminfo"
    fi
    clamp_res=$(awk -v req="$req_util" -v gpu_min="$gpu_min" -v gtt_total="$gtt_total" -v gtt_used="$gtt_used" \
                    -v min_kb="$min_kb" -v mem_total="$mem_total_kb" -v mem_avail="$mem_avail_kb" '
      BEGIN {
        has_cap = 0; cap = 1.0;
        two_gib = 2 * 1024 * 1024 * 1024;
        two_gib_kb = 2 * 1024 * 1024;
        if (gpu_min > 0 && gtt_total > 0) {
          gtt_cap = (gtt_total - gtt_used - gpu_min - two_gib) / gtt_total;
          cap = gtt_cap;
          has_cap = 1;
        }
        if (min_kb > 0 && mem_total > 0) {
          ram_cap = (mem_avail - min_kb - two_gib_kb) / mem_total;
          if (!has_cap || ram_cap < cap) cap = ram_cap;
          has_cap = 1;
        }
        if (!has_cap) {
          print "noop";
          exit;
        }
        if (cap < 0) {
          max_util = 0.0;
        } else {
          max_util = int(cap * 100 + 1e-9) / 100;
        }
        if (max_util < 0.50) {
          printf "low %.2f\n", max_util;
        } else if (req + 0 > max_util) {
          printf "clamp %.2f\n", max_util;
        } else {
          print "noop";
        }
      }')
    case "$clamp_res" in
      clamp\ *)
        max_util=${clamp_res#clamp }
        if [ "$req_eq" = 1 ]; then
          args[$req_idx]="--gpu-memory-utilization=$max_util"
        else
          args[$req_idx]="$max_util"
        fi
        if [ "$req_idx" -lt "$nargs" ]; then
          # The flag was one of the recipe's: only those stay positional.
          set -- "${args[@]:0:$nargs}"
        else
          # The flag was one of EXTRA_ARGS: hand its words back as a string,
          # which the serve line word-splits exactly as before.
          extra_args=("${args[@]:$nargs}")
          EXTRA_ARGS="${extra_args[*]}"
        fi
        echo "strix-vllm: clamping --gpu-memory-utilization $req_util -> $max_util (STRIX_AUTO_GPU_UTIL=0 to disable)" >&2
        ;;
      low\ *)
        max_util=${clamp_res#low }
        echo "strix-vllm: warning: safe --gpu-memory-utilization cap is $max_util (< 0.50); leaving $req_util unchanged" >&2
        ;;
    esac
  fi
fi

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
    used=
    read -r used < "$gtt/mem_info_gtt_used" 2>/dev/null || true
    if [ -n "$used" ] && (( gtt_total - used < gpu_min )); then
      overcommit "GPU memory $(( used >> 30 ))/$(( gtt_total >> 30 )) GiB, less than STRIX_MIN_GPU_FREE_GB=${STRIX_MIN_GPU_FREE_GB:-14} left"
    fi
  fi
  if (( min_kb > 0 )); then
    kb=
    scanned=0
    # `|| continue` skips a read that failed (a signal, a short read) instead of
    # leaving `kb` unset; MemTotal and MemAvailable sit at the top of
    # /proc/meminfo, and the scanned-line cap stops the loop at EOF rather than
    # spinning on it.
    while read -r key kb _ || continue; do
      if [ "$key" = MemAvailable: ]; then
        break
      fi
      kb=
      scanned=$(( scanned + 1 ))
      [ "$scanned" -lt 4096 ] || break
    done < "$meminfo"
    if [ -n "$kb" ] && (( kb < min_kb )); then
      overcommit "host MemAvailable $(( kb >> 20 )) GiB < STRIX_MIN_AVAIL_GB=${STRIX_MIN_AVAIL_GB:-9}"
    fi
  fi
  sleep 0.2
done
stop_prefetch TERM
wait "$pid"
