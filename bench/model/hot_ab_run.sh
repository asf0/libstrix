#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Runs one hot_ab.py job (or any command bench/container/run.sh takes) in the
# image: one GPU job at a time, stopped by SIGTERM when host memory runs low.
#
#   IMAGE=strix-vllm:test MODELS=/path/to/models bench/model/hot_ab_run.sh LOG \
#     python bench/model/hot_ab.py --recipe raon-1-mini --arm baseline ... \
#       --out /work/profiles/hot-ab/x.json
#
# - Waits until no container has been running for IDLE_S consecutive seconds
#   (default 10).
# - Starts bench/container/run.sh "$@" in the background with
#   VLLM_ENABLE_V1_MULTIPROCESSING=0 exported, its output appended to LOG.
#   IMAGE, MODELS, CACHE, STRIX_DRI, STRIX_* ... come from the environment as
#   run.sh reads them.
# - Every POLL_S (default 1) seconds: SIGTERM to the docker client when
#   MemAvailable is below MIN_FREE_GIB (default 20), after TIMEOUT_S
#   (default 2400; 0 = no limit, for --serve), or when another container
#   shows up within the first 90 s; again every GRACE_S (default 15) seconds
#   until it exits. A second SIGTERM makes hot_ab.py --serve leave its
#   current job. Never SIGKILL: the docker client forwards SIGTERM to the
#   container (tini, the image's pid 1, passes it to python); a killed
#   client leaves the container running.
# - LOG starts with `start <time> MemAvailable N GiB` and ends with
#   `exit <rc>`; the script exits with the command's code.
set -uo pipefail

if [ $# -lt 2 ]; then
  echo "usage: $0 LOG cmd [args...]   (cmd as bench/container/run.sh takes it)" >&2
  exit 2
fi
log_file=$1
shift
if [ -z "${MODELS:-}" ]; then
  echo "hot_ab_run: set MODELS to the host directory holding the model folders" >&2
  exit 2
fi
if ! command -v docker >/dev/null 2>&1; then
  echo "hot_ab_run: docker not found" >&2
  exit 2
fi
repo=$(cd "$(dirname "$0")/../.." && pwd)
idle_s=${IDLE_S:-10}
min_free_gib=${MIN_FREE_GIB:-20}
timeout_s=${TIMEOUT_S:-2400}
grace_s=${GRACE_S:-15}
poll_s=${POLL_S:-1}
meminfo=${MEMINFO:-/proc/meminfo}
conflict_window_s=90
for v in idle_s min_free_gib timeout_s grace_s; do
  case ${!v} in
    ''|*[!0-9]*) echo "hot_ab_run: ${v^^} must be a whole number of seconds/GiB, got '${!v}'" >&2; exit 2 ;;
  esac
done

mkdir -p "$(dirname "$log_file")"
note() { printf '%s\n' "$*" >> "$log_file"; printf 'hot_ab_run: %s\n' "$*" >&2; }
avail_kb() { awk '/^MemAvailable:/ {print $2; exit}' "$meminfo"; }
running() { docker ps -q | wc -l; }

# One GPU job at a time: wait for idle_s seconds without a container.
idle=0
waited=0
while [ "$idle" -lt "$idle_s" ]; do
  if [ "$(running)" -gt 0 ]; then
    if [ "$waited" = 0 ]; then
      printf 'hot_ab_run: waiting for the running container(s) to finish\n' >&2
      waited=1
    fi
    idle=0
  else
    idle=$((idle + 1))
  fi
  sleep 1
done

printf 'start %s MemAvailable %d GiB\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" \
  $(( $(avail_kb) / 1048576 )) >> "$log_file"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export STRIX_HOT_IMAGE="${STRIX_HOT_IMAGE:-${IMAGE:-strix-vllm:test}}"
export STRIX_HOT_MIN_FREE_GIB="${min_free_gib}"
# run.sh execs docker: $! is the docker client.
"$repo/bench/container/run.sh" "$@" >> "$log_file" 2>&1 &
pid=$!

reason=
trap 'reason=${reason:-"hot_ab_run got a signal"}' INT TERM
min_kb=$(( min_free_gib * 1048576 ))
t0=$SECONDS
last_term=-1
while kill -0 "$pid" 2>/dev/null; do
  elapsed=$(( SECONDS - t0 ))
  if [ -z "$reason" ]; then
    kb=$(avail_kb)
    if [ "$kb" -lt "$min_kb" ]; then
      reason="MemAvailable $(( kb / 1048576 )) GiB < MIN_FREE_GIB $min_free_gib"
    elif [ "$timeout_s" -gt 0 ] && [ "$elapsed" -ge "$timeout_s" ]; then
      reason="timeout after TIMEOUT_S $timeout_s s"
    elif [ "$elapsed" -le "$conflict_window_s" ] && [ "$(running)" -gt 1 ]; then
      reason="another container started within the first $conflict_window_s s"
    fi
  fi
  if [ -n "$reason" ] && { [ "$last_term" -lt 0 ] || [ $(( SECONDS - last_term )) -ge "$grace_s" ]; }; then
    note "$reason: SIGTERM to the docker client (pid $pid)"
    kill -TERM "$pid" 2>/dev/null
    last_term=$SECONDS
  fi
  sleep "$poll_s"
done
wait "$pid"
rc=$?
printf 'exit %d\n' "$rc" >> "$log_file"
exit "$rc"
