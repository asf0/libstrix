#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-only
# Runs every tool against the fake driver (--fake: no device is opened) and
# checks the exit status of each run, the failure paths included.
#
#   fake_runs.sh BUILD_DIR
#
# Optional input:
#   NPU_SAMPLE_LOOPBACK  a directory written by `aiedump loopback`: the --load run
# The npu-gemm runs need the chain core ELFs: embedded at build time
# (-DSTRIX_NPU_CHAIN_ELF_DIR=...) or in STRIX_NPU_CHAIN_ELF_DIR; skipped otherwise.
set -u
B=${1:?usage: fake_runs.sh BUILD_DIR}
T=$(mktemp -d "${TMPDIR:-/tmp}/npu-fake-runs.XXXXXX")
trap 'rm -rf "$T"' EXIT
failed=0
n=0

# expect STATUS command...
expect() {
  want=$1
  shift
  n=$((n + 1))
  "$@" >"$T/out.$n" 2>&1
  got=$?
  if [ "$got" -ne "$want" ]; then
    failed=$((failed + 1))
    echo "FAIL (exit $got, want $want): $*"
    tail -n 12 "$T/out.$n" | sed 's/^/    /'
  else
    echo "ok   (exit $got): $*"
  fi
}

# ---- npu-info ----
expect 0 "$B/npu-info" --fake
expect 0 "$B/npu-info" --fake --telemetry 0 --aie-status
mkdir -p "$T/sys/class/accel/accel0/device/power" "$T/sys/module/amdxdna/parameters"
echo 0x1022 >"$T/sys/class/accel/accel0/device/vendor"
echo suspended >"$T/sys/class/accel/accel0/device/power/runtime_status"
expect 0 "$B/npu-info" --fake --sysfs-only --sysfs-root "$T/sys"
grep -q "runtime_status *suspended" "$T/out.$n" || { failed=$((failed + 1)); echo "FAIL: sysfs attribute not printed"; }
expect 2 "$B/npu-info"
expect 2 "$B/npu-info" --fake --device /dev/null
expect 2 "$B/npu-info" --fake --no-such-option

# ---- npu-loopback ----
for depth in shim mem coredma; do
  expect 0 "$B/npu-loopback" --fake --depth $depth --repeat 3 --log "$T/log.txt"
  expect 0 "$B/npu-loopback" --fake --depth $depth --stream lean --merge-sync --words 4096
done
expect 0 "$B/npu-loopback" --fake --depth shim --words 1m --bo shmem
expect 0 "$B/npu-loopback" --fake --depth shim --active 2,5 --channels 2 --repeat 2 --quiet
expect 0 "$B/npu-loopback" --fake --depth mem --cols 4 --allow-fewer-cols --priority high --power high
expect 0 "$B/npu-loopback" --dry-run --depth coredma --save "$T/saved"
expect 0 "$B/npu-loopback" --fake --load "$T/saved" --stream lean
expect 2 "$B/npu-loopback" --fake --depth mem --cols 4
expect 2 "$B/npu-loopback" --fake --depth coredma --words 20000
expect 2 "$B/npu-loopback" --fake --depth core
expect 1 "$B/npu-loopback" --fake --fake-fault corrupt
expect 1 "$B/npu-loopback" --fake --fake-fault no-write --stream lean
expect 3 "$B/npu-loopback" --fake --fake-fault hang-wait --timeout-ms 200
expect 3 "$B/npu-loopback" --fake --fake-fault hang-config --hard-limit-ms 300
expect 4 "$B/npu-loopback" --fake --fake-fault cmd-error
expect 5 "$B/npu-loopback" --fake --fake-fault exec-eio
expect 5 "$B/npu-loopback" --fake --fake-fault other-context
expect 0 "$B/npu-loopback" --fake --fake-fault other-context --allow-other-contexts
grep -q "RESULT: PASS" "$T/log.txt" || { failed=$((failed + 1)); echo "FAIL: --log file has no result line"; }
if [ -n "${NPU_SAMPLE_LOOPBACK:-}" ]; then
  expect 0 "$B/npu-loopback" --fake --load "$NPU_SAMPLE_LOOPBACK" --repeat 2
fi

# ---- npu-loopback: layout probes and the stream-rate probe ----
expect 0 "$B/npu-loopback" --fake --depth coredma --pattern split
expect 0 "$B/npu-loopback" --fake --depth mem --pattern cblock --stream lean --repeat 2
expect 0 "$B/npu-loopback" --fake --depth shim --pattern split --words 4096 --merge-sync
expect 0 "$B/npu-loopback" --dry-run --depth mem --pattern cblock --save "$T/cblock"
expect 2 "$B/npu-loopback" --fake --depth mem --pattern split --words 100
expect 2 "$B/npu-loopback" --fake --depth shim --pattern split --channels 2
expect 2 "$B/npu-loopback" --fake --depth mem --pattern rows
expect 1 "$B/npu-loopback" --fake --depth mem --pattern split --fake-fault corrupt
expect 0 "$B/npu-loopback" --fake --stream-rate --passes 1,2,4 --repeat 2 --quiet --log "$T/rate.txt"
expect 0 "$B/npu-loopback" --fake --stream-rate --active 0,3 --kc 8 --passes 0,3 --stream lean
expect 0 "$B/npu-loopback" --dry-run --stream-rate
expect 1 "$B/npu-loopback" --fake --stream-rate --passes 1,2 --fake-fault corrupt
expect 3 "$B/npu-loopback" --fake --stream-rate --passes 1,2 --fake-fault hang-wait --timeout-ms 200
expect 2 "$B/npu-loopback" --fake --stream-rate --passes 4
expect 2 "$B/npu-loopback" --fake --stream-rate --kc 41
grep -q "words per cycle" "$T/rate.txt" || { failed=$((failed + 1)); echo "FAIL: --stream-rate printed no rate"; }

# ---- npu-dma-bw ----
expect 0 "$B/npu-dma-bw" --fake --bytes 64k,256k,1m --repeat 3 --quiet
expect 0 "$B/npu-dma-bw" --fake --sets quick --channels both --bytes 4k,64k --stream lean
expect 0 "$B/npu-dma-bw" --fake --mode sink --set 0,1,2,3 --channels 2 --bytes 4k,64k
expect 0 "$B/npu-dma-bw" --dry-run
expect 1 "$B/npu-dma-bw" --fake --sets quick --bytes 4k --fake-fault corrupt
expect 3 "$B/npu-dma-bw" --fake --sets quick --bytes 4k --fake-fault hang-wait --timeout-ms 200
expect 2 "$B/npu-dma-bw" --fake --bytes 1m,64k

# ---- npu-gemm (the chain GEMM) ----
expect 2 "$B/npu-gemm" --fake --rows 40
if "$B/npu-gemm" --dry-run --rows 16 --no-model --no-check >/dev/null 2>&1; then
  N="--no-model"
  expect 0 "$B/npu-gemm" --fake $N --rows 32 --chain 1,2 --repeat 2 --check-rows all --log "$T/chain.txt"
  expect 0 "$B/npu-gemm" --fake --rows 32 --k 1536 --panels 2 --chain 2 --sim array --stream lean --check-rows all
  expect 0 "$B/npu-gemm" --fake $N --rows 48 --cols 4 --panels 2 --chain 1,2 --sim array --check-rows all
  expect 0 "$B/npu-gemm" --fake $N --rows 64 --breakdown --repeat 2 --quiet --check-rows 8 --save "$T/chain"
  expect 0 "$B/npu-gemm" --fake $N --rows 64 --program-dir "$T/chain" --stream lean --full-first --chain 14 --check-rows 8
  expect 0 "$B/npu-gemm" --fake $N --rows 64 --program-dir "$T/chain" --stream lean --chain 3 --queue 2 --warmup 1 --repeat 3 --quiet --check-rows 8
  expect 0 "$B/npu-gemm" --fake $N --rows 32 --shape qsa_in --panel 10 --chain 2 --live-rows 20 --n-live 13000
  expect 0 "$B/npu-gemm" --fake $N --rows 32 --submit bare --shift 9 --bo shmem --dump-a "$T/ca.bin" --dump-c "$T/cc.bin"
  expect 0 "$B/npu-gemm" --fake $N --rows 48 --cols 4 --shift 2 --check-rows all
  expect 0 "$B/npu-gemm" --dry-run --rows 2048 --no-check
  expect 1 "$B/npu-gemm" --fake $N --rows 32 --fake-fault corrupt
  expect 1 "$B/npu-gemm" --fake $N --rows 32 --fake-fault no-write --chain 2
  expect 3 "$B/npu-gemm" --fake $N --rows 32 --fake-fault hang-wait --timeout-ms 200
  expect 4 "$B/npu-gemm" --fake $N --rows 32 --fake-fault cmd-error --chain 3
  expect 2 "$B/npu-gemm" --fake $N --rows 40
  expect 2 "$B/npu-gemm" --fake $N --rows 32 --cols 3
  expect 2 "$B/npu-gemm" --fake $N --rows 32 --program-dir "$T/no-such-dir"
  expect 2 "$B/npu-gemm" --fake $N --rows 32 --full-first
  expect 2 "$B/npu-gemm" --fake $N --rows 32 --chain 15
  expect 2 "$B/npu-gemm" --fake --design new --rows 32
  grep -q "per command" "$T/chain.txt" || { failed=$((failed + 1)); echo "FAIL: npu-gemm printed no per-command time"; }
else
  echo "skip npu-gemm: no chain core ELFs (build with -DSTRIX_NPU_CHAIN_ELF_DIR or set STRIX_NPU_CHAIN_ELF_DIR)"
fi

echo "$n runs, $failed failed"
[ "$failed" -eq 0 ]
