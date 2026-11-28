# NPU bring-up and measurement tools

Four programs that drive the XDNA2 NPU through libstrix's own stack: the device
layer in `csrc/npu/xdna.h`, the array configuration library in `csrc/npu/aie/`
and the whole-array GEMM in `csrc/npu/gemm/`. No GPU, HIP or Python is
involved; buffers are host memory registered as userptr or SHMEM buffer
objects.

| tool | does | creates a hardware context |
| --- | --- | --- |
| `npu-info` | prints what the host, sysfs and the driver's `GET_INFO` / `GET_ARRAY` queries say | no |
| `npu-loopback` | loopbacks at growing depth, the GEMM's layout probes (`--pattern`), the stream-rate probe (`--stream-rate`) | yes |
| `npu-gemm` | builds (or loads) a chain GEMM program, runs its panel commands or chains, compares C with a CPU reference, times it | yes |
| `npu-dma-bw` | shim DMA throughput per column and per column group | yes, one per group |

## Build and host tests

```sh
cmake -S tools/npu -B /tmp/npu-tools -DCMAKE_BUILD_TYPE=Release \
      -DSTRIX_NPU_CHAIN_ELF_DIR=/path/to/kernel-out     # gemm_chain_*.elf, embedded for npu-gemm
cmake --build /tmp/npu-tools -j8
ctest --test-dir /tmp/npu-tools --output-on-failure
```

The core ELFs come from `make -C csrc/npu/kernels PEANO=... OUT=/path/to/kernel-out all check -j8`.
Without the CMake option, `--elf-dir DIR` or the environment variable
`STRIX_NPU_CHAIN_ELF_DIR` provides them at run time.

`ctest` runs the unit tests (`npu_tools_tests`) and `fake_runs.sh`, which runs
every tool against the fake driver, failure paths included. Without the ELFs
the `npu-gemm` runs are skipped.

## Rules built into every tool

- **No default driver.** A run needs `--fake` (the fake driver of
  `csrc/npu/tests/fake.h` plus a model that executes the commands on host
  memory; no file is opened) or `--device /dev/accel/accel0`. `--dry-run` does
  the offline part only.
- **Offline checks first.** The PDI and every transaction stream are parsed
  before the device is opened. A program is refused (exit 2) when it does not
  parse, addresses a column outside its context, or writes a shim BD with
  anything but the vendor AXI attributes (AxCACHE 2, AxQoS 0, SMID 0, not
  secure). There is no override.
- **Every step is printed before it happens** (`>> step`), flushed, and with
  `--log FILE` appended to the file with an fsync per line. The last `>>` line
  without a `<<` line is where a hang or a host freeze happened.
- **Timing excludes the log.** A timed run is one step: its `>>` line is
  written before the submit and its `<<` line after the completion, and the
  time is measured from just before the submit to the completion with nothing
  logged in between. Chains in a queue (`--queue N`) are submitted back to
  back and waited for in order, timed as one interval.
- **Two watchdogs, no retry.** A command that does not complete within
  `--timeout-ms` is reported with its ERT state and the context's counters
  (last op index, PC, fatal error words from `GET_ARRAY`), the context is
  destroyed and the tool exits 3. A driver call that does not return within
  `--hard-limit-ms` (20 s) ends the process with exit 3; the kernel destroys the
  context when the file descriptor closes.
- **Another context on the device stops the run** (exit 5) unless
  `--allow-other-contexts`.
- **A wrong result stops the run** at the first wrong command (exit 1).

Exit status: 0 pass, 1 wrong data, 2 usage or refused program, 3 hang,
4 command ended in an error state, 5 a driver call failed, 6 the data is right
but a measured rate is below its criterion (`--stream-rate`).

`--quiet` prints only the first run of each configuration.

## Hazards

- A bad array configuration can hang the NPU or the host. Go down the ladder in
  order, one rung at a time, and stop at the first failure.
- Never use non-vendor shim AXI attributes. hipfire's notes record AxQoS 15
  wedging the fabric, with SMU resume failing afterwards. The tools refuse such
  programs.
- 8-column contexts only. The 4-column slice of the chain GEMM still runs in an
  8-column context; narrower contexts (`npu-loopback --cols`,
  `--allow-fewer-cols`) are a switch for the end.
- A chain-GEMM command that is aborted leaves words in stream FIFOs and blocks
  in the cascade: the next command must use the full stream (`--stream full`,
  the default), and even that may not flush the cascade. A worker whose output
  is not drained stalls its whole chain, so a wrong C transfer hangs the
  command until `--timeout-ms`.
- Large pinned buffers need `ulimit -l unlimited` (or CAP_IPC_LOCK). GPU memory
  is host RAM on this machine: check the free memory before a large run (the
  8192-row layer pins about 300 MB: A 21 MB, C 275 MB).
- After any exit 3, 4 or 5: do not rerun. Read `dmesg | grep -i xdna`, then run
  the health check (rung 1) again. If `npu-info` fails or hangs, stop and leave
  the machine to its owner.

## Ladder

From where the device is (shim and mem tile loopbacks passed) to the full
8192-row layer of the chain GEMM. Set these first; the log directory must be on
a disk, not tmpfs.

```sh
T=/tmp/npu-tools                       # build directory (built with the ELFs, see above)
D=/dev/accel/accel0
L=$HOME/npu-bringup/$(date +%m%d-%H%M) && mkdir -p $L
G="$T/npu-gemm --device $D"
```

**0. Before touching the device**

```sh
docker ps; free -g; ulimit -l
ctest --test-dir $T --output-on-failure
$T/npu-loopback --dry-run --stream-rate
$T/npu-gemm --dry-run --rows 8192 --breakdown
$T/npu-info --device $D --sysfs-only --log $L/00-sysfs.log
```

Pass: ctest `100% tests passed`, every dry run `RESULT: PASS` (the 8192-row one
prints the model's ~1046 us per command). Suspect on failure: a host problem;
fix it before the device.

**1. Health check** (repeat after any failure and at the start of a session)

```sh
$T/npu-info --device $D --log $L/01-info.log
$T/npu-loopback --device $D --depth mem --repeat 5 --log $L/01-mem.log
```

Pass: exit 0, no hardware context listed, `RESULT: PASS`. Suspect: power state
or firmware (`dmesg`), another process's context.

**2. Compute tile DMA loopback**

```sh
$T/npu-loopback --device $D --depth coredma --log $L/02-coredma.log
$T/npu-loopback --device $D --depth coredma --repeat 20 --log $L/02-coredma.log
```

Pass: exit 0. Suspect: compute tile BD encoding (6 words), its locks, the mem
tile to core routes.

**3. Layout probes** (the BD addressing the GEMM's buffers rely on)

```sh
$T/npu-loopback --device $D --depth mem --pattern split --log $L/03-layout.log
$T/npu-loopback --device $D --depth coredma --pattern split --log $L/03-layout.log
$T/npu-loopback --device $D --depth mem --pattern cblock --log $L/03-layout.log
$T/npu-loopback --device $D --depth shim --pattern split --words 4096 --log $L/03-layout.log
```

The receiving BD writes stream word w at the sum over dimensions of
index x step (mlir-aie's dma_bd semantics): `split` is the two-channel 16-byte
split of the A and B buffers, `cblock` the reorder of a worker's int16 staging
block into rows. Pass: exit 0 (`data equal` against the permutation). Suspect:
`MISMATCH` with data present means the hardware's dimension semantics differ
(step stored as value - 1, wrap meaning, the outer dimension); compare the
output with `aiedump loopback DIR --pattern split` and its `loopback_perm.bin`.
Only the shim one failing: the shim BD's dimension fields.

**4. Lean streams and the merged wait on the loopbacks**

```sh
for d in mem coredma; do
  $T/npu-loopback --device $D --depth $d --merge-sync --repeat 5 --log $L/04-$d.log
  $T/npu-loopback --device $D --depth $d --stream lean --repeat 20 --log $L/04-$d.log
done
```

Pass: exit 0 for all four. Suspect: `--merge-sync` alone failing is the
multi-column wait op; lean failing after its full command passed is state the
lean stream assumes and the design does not restore.

**5. Stream-rate probe** (mem tile broadcast with the GEMM's split BDs)

```sh
$T/npu-loopback --device $D --stream-rate --active 0 --log $L/05-rate.log
$T/npu-loopback --device $D --stream-rate --log $L/05-rate.log
$T/npu-loopback --device $D --stream-rate --stream lean --repeat 10 --quiet --log $L/05-rate.log
```

Per column the shim fills a 40-chunk B buffer, the mem tile replays it through
MM2S 2 and 3 (one guarded pass, then 1..255 more passes), each stream broadcast
to tiles (col, 4) and (col, 2), which receive with the GEMM's split BDs and then
return the last two chunks. Each pass after the guarded one replays the next of
`--images` equal parts of the buffer (default 10: four chunks each; the replay
BD's iteration), and every run has new input, so the returned chunks name the
last pass: a run that sent another number of passes returns other data (the
tool says how many passes off, modulo the image count), hangs, or leaves words
that the next checked run returns. With `--stream lean` the BD's iteration
count carries over from command to command (the expected data follow it).
The fit of time over size gives words per cycle per channel at 1800 MHz
(`--clock-mhz`). Pass: exit 0, i.e. data exact and `rate criterion met`
(>= 0.8; exit 6 below it). Measured (2026-11-27, `--passes 1,64,128,255`):
1.83 words per cycle per channel by the fit, 1.92 between the two largest
sizes (13-14 GB/s per stream); the array model's default stream rate is 1.8.
Suspect: a hang is new mechanism (per-command task queues on compute tiles,
mem tile BD iteration, a lock acquire of 2); wrong odd 16-byte groups are the
split BD of one channel; a rate below 0.8 means the GEMM's B and A budgets are
at risk: rerun the model with it (`gemm_model --rows 8192 --rate R`).

**6. Chain GEMM, 4-column slice, smallest command**

```sh
$G --cols 4 --rows 16 --k 1536 --check-rows all --log $L/06-slice.log
$G --cols 4 --rows 192 --k 1536 --check-rows all --log $L/06-slice.log
$G --cols 4 --rows 208 --check-rows all --log $L/06-slice.log
$G --cols 4 --rows 208 --shift 0 --check-rows all --log $L/06-slice.log
```

Columns 0..3 only (store tiles, both heads, a member, the tails: 14 workers, 560
output columns), full stream. First use of the chain core programs, the
512-bit cascade and ACCUMULATOR_CONTROL, a core reading its west and north
neighbour's data memory and locks, and `vst.srs.2x`. The second command covers
two passes of the slot table, the third K 2560, the last saturation. Pass: exit
0, C bit-exact on every row. Suspect, by symptom:

| symptom | suspect |
| --- | --- |
| timeout, state RUNNING | a core stalled: cascade direction (ACCUMULATOR_CONTROL not applied), neighbour lock ids (west 16.., north 32..), B or A locks; the context line's PC |
| top chain (rows 5, 3) wrong, bottom right | the west neighbour view (0x50000 / locks 16..) |
| bottom chain wrong, top right | the north view, or headn one step behind |
| every value wrong | VMAC control word, B layout, the A split |
| off by one where sum mod 2^shift = 2^(shift-1) | rounding mode (crRnd) |
| only the `--shift 0` run wrong at large sums | saturation (crSat) |
| `never written` on whole column tiles | that worker's output path (mem tile S2MM, join BDs) |
| results differ from run to run, B of the wrong step | the core programs' silicon rules (chain_abi.h: lock spacing, no memory access around lock requests, delay slots, no ZOL); `gen_gemm_chain.py --check` asserts them |

Diagnostics for this rung (slice only): `--dump-tiles C.R,... --dump-mem
PREFIX` reads back up to 8 tiles' 64 KiB data memory after the first checked
run (a second command through each tile's MM2S 1 and the shims of columns
4..7; the C slots hold the int32 sums); `--k-chunks N` zeroes the weights
outside K chunk N, so a worker's int32 sums determine the A it used in that
step; `--a-pattern blockid` makes every 8x8 A block a constant naming its K
chunk and position, so the sums name the A block of every VMAC per output
block; `--dump-a/-b/-c` write the packed operands and C.

**7. Slice: chains, repeats, lean**

```sh
$G --cols 4 --panels 3 --rows 208 --chain 1,3 --repeat 5 --log $L/07-slice.log
$G --cols 4 --panels 3 --rows 208 --chain 3 --stream lean --full-first --repeat 10 --log $L/07-slice.log
$G --cols 4 --panels 3 --rows 208 --chain 3 --stream lean --repeat 10 --log $L/07-slice.log
```

Pass: exit 0. Suspect: the second command failing after the first passed means
the design did not return to its start state (slot tables, B fill / replay lock
counts, the A ring); lean failing only without `--full-first` means the lean
stream is not valid right after the PDI (then the runtime must run the full
stream first: `lean_after_load=0`).

**8. Whole array, one panel**

```sh
$G --rows 16 --check-rows all --log $L/08-array.log
$G --rows 256 --check-rows all --log $L/08-array.log
$G --rows 256 --shape qsa_in --panel 11 --check-rows all --log $L/08-array.log
```

Pass: exit 0. Suspect, with the slice passing: the streams of columns 4..7, the
four A streams' routes (column 0's lanes), column 7's mem tile.

**9. Whole array, chains**

```sh
$G --rows 2048 --chain 1,14 --repeat 3 --log $L/09-chain.log
$G --rows 2048 --shape qsa_in --chain 12 --stream lean --log $L/09-chain.log
$G --rows 2048 --chain 14 --stream lean --queue 2 --repeat 5 --log $L/09-chain.log
```

Pass: exit 0, every panel equal on 256 sampled rows. Suspect: `chain command N`
in a failed chain names the command; panels after the first failing only in
chains means a command leaves state behind.

**10. The runtime's program**

```sh
$G --rows 8192 --save $L/programs --no-check --log $L/10-program.log
$G --rows 8192 --program-dir $L/programs --stream lean --chain 2 --log $L/10-program.log
```

`--save` writes the program as the runtime's directory provider reads it
(`pdi.bin`, `txn.bin` full, `txn_lean.bin` lean, `program.txt`);
the built-in provider builds the same bytes. Pass: exit 0. Suspect: a provider
layout problem (host side).

**11. Timing at 8192 rows**

```sh
$G --rows 8192 --breakdown --stream lean --warmup 3 --repeat 20 --quiet --log $L/11-timing.log
$T/npu-dma-bw --device $D --sets quick --channels both --bytes 1m,16m --repeat 5 --quiet --log $L/11-bw.log
```

Prints, per chain length, submit-to-completion time per chain and per command,
TOPS, the ratio to the array model's ~1046 us per command, and the fit of fixed
cost per chain and time per panel. Pass: exit 0. The numbers to read: time per
panel from the fit against the model (48.1 TOPS per command modelled; the
per-panel submit cost the model does not have); a ratio far above 1.0 at 8192
rows points at a slow stream (rung 5), bank conflicts or the DDR port
(`npu-dma-bw`).

**12. The full layer**

```sh
$G --rows 8192 --chain 14 --stream lean --repeat 10 --check-rows 512 --log $L/12-layer.log
$G --rows 8192 --shape qsa_in --chain 12 --stream lean --repeat 10 --check-rows 512 --log $L/12-layer.log
```

Pass: exit 0, every panel equal on 512 sampled rows, the epilogue line close to
100 % bf16-equal. The layer time (GdnIn: 14 panels) against the model's 46.1
TOPS on the 16,480 used columns is the result of the bring-up.

### Switches, one at a time

| switch | command (add to a rung 9 or 11 line) | notes |
| --- | --- | --- |
| power mode | `sudo ... --power turbo` | root only; set before the context, restored at exit |
| priority | `--priority realtime` | `realtime`, `high`, `normal`, `low` |
| queue depth | `--queue 2` (up to 4) | chains submitted before the first wait; times are per chain |
| `max_opc` | `--max-opc 2048` | the runtime's programs default to 1 |
| buffer registration | `--bo shmem` | A and C as driver SHMEM BOs instead of userptr |
| shift | `--shift N` | below the automatic one sums saturate; the check then judges written-ness on compared rows only |
| narrow context | `npu-loopback --cols 4 --allow-fewer-cols` | last: the driver places the columns |

**Pass:** exit 0 and the same data as without the switch; compare the timing
lines against rung 11.

## What `--fake` does not show

The fake driver accepts any PDI and stream and executes commands with a host
model: a copy (or the permutation) for loopbacks, the expected chunks for the
stream-rate probe, the CPU reference for the GEMM, or with
`npu-gemm --sim array` the cycle model of the array on the packed
buffers (exact, slow: small shapes). It checks the tools' own plumbing: packets,
argument addresses, buffer offsets, the packers, the comparison, the failure
paths. It says nothing about whether the firmware accepts a PDI, a stream or a
command, and its times are not NPU times.
