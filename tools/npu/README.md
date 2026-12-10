# NPU bring-up and measurement tools

Standalone host/XDNA2 diagnostic tools built on `csrc/npu/xdna.h`,
`csrc/npu/aie/`, and `csrc/npu/gemm/` (host memory via userptr or SHMEM; no
GPU, HIP, or Python runtime needed):

| tool | does | creates context |
| --- | --- | --- |
| `npu-info` | Host, sysfs, `GET_INFO`/`GET_ARRAY`, `--aie-status`, `--telemetry` | no |
| `npu-loopback` | Memory/core/shim loopbacks, layout probes (`--pattern`), `--stream-rate` | yes |
| `npu-gemm` | Chain GEMM builder/loader, CPU check, timing (`--submit bare`, `--live-rows`, `--n-live`, `--no-model`) | yes |
| `npu-dma-bw` | Shim DMA bandwidth per column/group (`--mode sink`) | yes (1/group) |

## Build and host tests

```sh
make -C csrc/npu/kernels PEANO=/path/to/llvm-aie OUT=/tmp/npu-elves all check -j8
cmake -S tools/npu -B /tmp/npu-tools -DCMAKE_BUILD_TYPE=Release \
      -DSTRIX_NPU_CHAIN_ELF_DIR=/tmp/npu-elves
cmake --build /tmp/npu-tools -j8
ctest --test-dir /tmp/npu-tools --output-on-failure
```

If ELFs are not embedded at compile time, pass `--elf-dir DIR` or
`STRIX_NPU_CHAIN_ELF_DIR`. `ctest` runs `npu_tools_tests` and `fake_runs.sh`.

## Rules built into every tool

- **Explicit backend:** Pass `--fake` (in-memory host model), `--device /dev/accel/accel0`, or `--dry-run`.
- **Offline validation (exit 2):** Rejects invalid PDIs, out-of-context columns, or non-vendor AXI attributes (`AxCACHE 2`, `AxQoS 0`, `SMID 0`, non-secure).
- **Ordered logging & timing:** Every step prints/fsyncs `>> step` before submit and `<<` after completion (`--log FILE` on disk, not tmpfs; `--quiet` trims repeated runs); queue timings (`--queue N`) exclude log I/O.
- **Watchdogs & exclusion:** `--timeout-ms` dumps ERT state/counters and destroys context (`exit 3`); `--hard-limit-ms` (20 s) terminates stuck driver calls (`exit 3`); foreign contexts abort (`exit 5`) unless `--allow-other-contexts`; data mismatches abort (`exit 1`).
- **Exit codes:** `0` pass, `1` data mismatch, `2` usage/validation failure, `3` hang/timeout, `4` command error, `5` driver failure, `6` stream-rate threshold missed.

## Hazards

- Step through the verification ladder in order; after any exit `3`, `4`, or `5`, inspect `dmesg | grep -i xdna` and re-run health check (rung 1) — stop if `npu-info` fails.
- Never force non-vendor shim AXI attributes (`AxQoS 15` can wedge the fabric).
- Chain GEMMs run in 8-column contexts (`npu-loopback --cols` narrow checks belong last). Aborted chains leave cascade/FIFO state; reset with `--stream full` before `--stream lean`.
- Large runs need `ulimit -l unlimited` and free host RAM (`--rows 8192` pins ~300 MB).

## Ladder

Setup (log directory on disk):
```sh
T=/tmp/npu-tools; D=/dev/accel/accel0; L=$HOME/npu-bringup/$(date +%m%d-%H%M); mkdir -p $L
G="$T/npu-gemm --device $D"
```

| rung | command (`--log` per step) | checks & pass criteria |
| --- | --- | --- |
| 0. Host preflight | `ctest --test-dir $T`, `$T/npu-loopback --dry-run --stream-rate`, `$G --dry-run --rows 8192 --breakdown`, `$T/npu-info --device $D --sysfs-only` | All dry runs `PASS` (~1046 us model/cmd) |
| 1. Health | `$T/npu-info --device $D`; `$T/npu-loopback --device $D --depth mem --repeat 5` | Clean sysfs/driver info, zero lingering contexts, `mem` loopback `PASS` |
| 2. Core DMA | `$T/npu-loopback --device $D --depth coredma --repeat 20` | Compute-tile 6-word BD, locks, and mem-to-core routes |
| 3. Layouts | `$T/npu-loopback --device $D --depth {mem,coredma} --pattern split`; `mem --pattern cblock`; `shim --pattern split --words 4096` | 16B `split` and `cblock` BD permutation match host permutation (`exit 0`) |
| 4. Sync / lean | `for d in mem coredma; do ... --merge-sync; ... --stream lean --repeat 20; done` | Multi-column wait op and state reset between lean commands |
| 5. Stream rate | `$T/npu-loopback --device $D --stream-rate [--active 0 \| --stream lean --repeat 10]` | Exact data + rate `>= 0.8` words/cycle/ch (`exit 6` below; measured `1.83–1.92`, ~13–14 GB/s) |
| 6. 4-col slice | `$G --cols 4 --rows {16,192} --k 1536 --check-rows all`; `--rows 208 [--shift 0] --check-rows all` | First chain ELF run (`K=1536`, slot wrap, `K=2560`, saturation); bit-exact `C` |
| 7. Slice chains | `$G --cols 4 --panels 3 --rows 208 --chain 1,3 --repeat 5`; `--chain 3 --stream lean [--full-first] --repeat 10` | Clean state reset across chains (`lean_after_load` behavior) |
| 8. Whole array | `$G --rows {16,256} --check-rows all`; `--rows 256 --shape qsa_in --panel 11 --check-rows all` | Columns `4..7` streams, A rings, panel `11` |
| 9. Full chains | `$G --rows 2048 --chain {1,14} --repeat 3`; `--shape qsa_in --chain 12 --stream lean`; `--chain 14 --stream lean --queue 2` | Multi-panel state stability & multi-command queues (`256` sampled rows exact) |
| 10. Program I/O | `$G --rows 8192 --save $L/programs --no-check`; `--program-dir $L/programs --stream lean --chain 2` | Saved `pdi.bin`/`txn*.bin` parity with built-in provider |
| 11. 8k timing | `$G --rows 8192 --breakdown --stream lean --warmup 3 --repeat 20 --quiet`; `$T/npu-dma-bw --device $D --sets quick --channels both --bytes 1m,16m --repeat 5` | Per-panel fit vs 48.1 TOPS model + host/shim DMA ceiling |
| 12. Full layer | `$G --rows 8192 --chain 14 --stream lean --repeat 10 --check-rows 512`; `--shape qsa_in --chain 12 ...` | Full layer parity + epilogue accuracy (GdnIn model 46.1 TOPS) |

### Failure symptoms & diagnostics (Rung 6+)

| symptom | likely cause | diagnostic flag |
| --- | --- | --- |
| Timeout (`RUNNING`) | Cascade direction (`ACCUMULATOR_CONTROL`), neighbor locks (`16..`/`32..`), A/B lock stall | `--dump-tiles C.R,... --dump-mem PREFIX` |
| Top/bottom chain wrong | West (`0x50000`) or North neighbor view / `headn` step skew | `--k-chunks N`, `--a-pattern blockid` |
| All wrong / rounding / sat | VMAC control word, B layout, crRnd / crSat mismatch | `--dump-a/-b/-c`, `--shift 0` |
| Non-deterministic across runs | Core ELF barrier/lock-spacing rule violated | `gen_gemm_chain.py --check` |

One-off runtime switches tested atop Rungs 9/11: `--power turbo` (root),
`--priority realtime|high|normal|low`, `--queue 2..4`, `--max-opc 2048`,
`--bo shmem`, `--shift N`, `npu-loopback --cols 4 --allow-fewer-cols`.

## What `--fake` does not show

`--fake` tests host packet builders, buffer offsets, packers, CPU/cycle-model
(`--sim array`) comparison, and error handling without opening `/dev/accel`.
It does not validate firmware PDI/stream acceptance or real NPU timings.
