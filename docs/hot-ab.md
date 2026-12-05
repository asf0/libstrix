# Hot-swap A/B

`bench/model/hot_ab.py` compares kernel variants inside one running engine.
It builds one `LLM` from a recipe, swaps each variant in, captures the CUDA
graphs again and measures all arms interleaved, round by round. Use it to
rank launch settings, Triton variants and edited HIP kernels; the gates in
[AGENTS.md](../AGENTS.md#testing-a-model) (KLD, GSM8K, served speed) stay the
final check for whatever wins.

- [Files](#files)
- [Quick start](#quick-start)
- [Launcher](#launcher)
- [Persistent engine](#persistent-engine)
- [Writing a candidate](#writing-a-candidate)
- [Sweeps and early stopping](#sweeps-and-early-stopping)
- [Screening](#screening)
- [Workload](#workload)
- [HIP kernels](#hip-kernels)
- [Changing a weight layout](#changing-a-weight-layout)
- [Reading the output](#reading-the-output)
- [A candidate in a served container](#a-candidate-in-a-served-container)
- [Compiled models](#compiled-models)
- [Models checked](#models-checked)
- [Adding a model](#adding-a-model)
- [Noise](#noise)
- [Limits](#limits)

## Files

| file | role |
| --- | --- |
| `bench/model/hot_ab.py` | driver: engine, rounds, correctness check, tables, JSON; `--serve` / `--submit` |
| `bench/model/hot_ab_run.sh` | launcher: runs one job (or a server) in the image with a memory, time and one-GPU-job guard |
| `bench/model/hot_swap_ext.py` | vLLM worker extension: `strix_swap`, `strix_restore`, `strix_state`, `counted()` |
| `bench/model/hot_ab_util.py` | recipe to `LLM` arguments, statistics, job and spool schema, `sessions` comparison (no torch) |
| `bench/model/hot_hip_build.py` | host: one op's `.hip` source into a side library |
| `bench/model/spec_step_profile.py` | one engine: CUDA-event time per phase of a speculative step (target verify, draft, sampling, host gap) and the draft's parts under graphs |
| `bench/model/hot_candidates/` | candidates: `noop`, `launch_*`, `verify_*`; `hip_op`, `hip_op_eager`, `hip_op_recapture` (side libraries, see [HIP kernels](#hip-kernels); `hip_op_recapture` for an op called only from inside an opaque custom op of a compiled model, such as `moe_decode` in the MoE runner); `qwen_noop`, `qwen_slow` (Qwen GDN layers); `qwen4_noop`, `qwen4_slow` (counted pass-through and fixed-cost control of the Qwen4-35B-A3B / Qwen3.8-Flash-Next QSA calls, eager only); `gemma_noop`, `gemma_slow`, `gemma_traced_noop`, `gemma_stale_probe` (gemma-4-26B-A4B, compiled); `raon_moe_wmma`, `raon_kda_chunk`, `raon_mhc`, `raon_prefill_all`, `raon_prefill7` (Raon-1-mini prefill side libraries); `raon_mla_decode`, `raon_mla_verify`, `raon_moe_gate` (Raon-1-mini decode); `raon_moe_ktile` (Raon-1-mini experts repacked in place into the ktile layout with every expert kernel swapped, see [Changing a weight layout](#changing-a-weight-layout)); `raon_draft_head`, `raon_draft_bf16` (the DFlash 2 draft's LM head and linears; `_runner.py` finds the live model runner); `w8s_v2` (`w8a16_skinny_gemm` side library at a forced launch config); `w8st_v2` (`w8a16_stream_gemm` side library, a forced kernel / split, and per-arm routing of more 9-64-row calls to it); `qwen4_qsa` (Qwen4-35B-A3B: QSA decode, rows and union side libraries with the plugin's gate opened for GQA 8; `check=N` compares the first N calls with vLLM's kernel and an fp32 reference); `qwen4_qsa_kbench` (the engine's output unchanged; on live QSA decode inputs it times vLLM's kernel and each side library under a CUDA graph, 1-40 rows, optionally at forced split counts, with errors against an fp32 reference); Qwen4-35B-A3B decode probes, the output unchanged unless said: `dense_w8_toggle` (`dense_w8` copies off in place, `check=N` compares int8 and bf16 outputs with fp32 on live calls), `qwen4_skip` (one kernel family skipped, output garbage: its cost inside the graph; `moe_bf16` for bf16 experts), `w8s_kbench`, `moe_dec_kbench` (`ref=1`: fp32 reference), `moe_bf16_dec_kbench` (bf16 experts: moe_align and the two `moe_gemm_bf16` calls per layer under CUDA graphs, GB/s against the experts touched, an optional `moe_decode` side library beside them), `qwen4_qsa_dec_prof` (skinny GEMM per copy shape, expert decode, QSA selection and attention under CUDA graphs), `qwen4_eager_count` (layer bodies run outside the graphs), `qwen4_glue_kbench` (the small HC and MoE kernels between the GEMVs under CUDA graphs), `qwen4_hc_dec` (HC `combine_and_mix` as one custom op on an `hc_dec_mix` side library, `fused=0` the op boundary alone, `check=N` live rows against the chain and fp32; needs `--recompile`), `qwen4_hc_traced_noop` (a counted pass-through of `combine_and_mix`, the `--recompile` control), `qwen4_hc_kbench` (the 80 HC sites with their own weights under a CUDA graph, chain against `hc_dec_mix`); prefill: `prefill_gemm_time` (CUDA events around the bf16 hipBLASLt GEMMs and the Triton launches of a prefill), `qwen4_pf_gemm_kbench` (the slow prefill GEMM shapes against padded, transposed and K-major weight forms), `dense_kmajor` (unquantized linears of chosen shapes on a K-major copy of the weight at prefill), `qwen4_hc_pf` (HC `combine_and_mix` of prefill batches on an `hc_prefill_mix_bf16` side library; `check=N` live calls against the chain and fp32), `qwen4_hc_pf_kbench` (that op, its kernels and the chain under a CUDA graph on one site's weights), `qwen4_qsa_probe` (the shapes of the QSA attention and indexer calls of a prefill, each marked when it ran in the draft's prefill pass), `qwen4_prof` (GPU time per layer type of a prefill: QSA, its indexer and attention, GDN, MoE, PLE; with a draft, the draft's prefill pass as a whole and its parts as `draft_<part>`), `gdn_spec_norm` (Qwen GDN with a draft: the gated norm of prefill batches on FLA's kernel or the strix one, `time=1` CUDA events per call, `check=N` both against fp32), `qwen4_pf_off` (`hc_prefill_mix` and `dense_kmajor` turned off in place: the control for both on one image), `moe_pf_kbench` (FP8 expert GEMMs on recorded live calls, tiles and side libraries), `moe_fp8_tiles` (the FP8 prefill tile in place); W8A8 int8 models: `w8a8_skinny` (the `w8a8` linears' small batches on the W8A16 skinny / stream kernels, optionally on rows re-laid off the 1 KiB stride; `check=N` compares with `w8a8_wmma_gemm` and fp32 on live calls), `w8a8_decode_toggle` (`w8a8_decode` off or skinny-only in an engine that loaded with it), `w8a8_kbench` (dense linears per shape and row count on every kernel and tile, and the int8 expert decode, under CUDA graphs), `moe_i8_pf_kbench` (int8 expert prefill GEMMs and their quantize passes on recorded live calls), `strix_optime` (CUDA-event time of every eager `torch.ops.strix` call; int8, bf16 and FP8 checkpoints) |
| `tests/test_hot_ab.py`, `tests/test_hot_hip_build.py` | CPU tests |

## Quick start

```sh
IMAGE=strix-vllm:test MODELS=/path/to/models STRIX_WIKITEXT=/path/to/wikitext-2-raw \
bench/model/hot_ab_run.sh profiles/hot-ab/run.log \
  python bench/model/hot_ab.py \
  --recipe bench-inkling-2-mini \
  --arm baseline \
  --arm noop=bench/model/hot_candidates/verify_noop.py \
  --arm half=bench/model/hot_candidates/verify_waves_half.py \
  --rounds 10 --depths 2048,8192 --batches 1,4 --decode-steps 128 \
  --text-file /wikitext/wiki.test.raw --gpu-util 0.60 \
  --out /work/profiles/hot-ab/run.json
```

- The engine runs in-process, in the image; the launcher exports
  `VLLM_ENABLE_V1_MULTIPROCESSING=0`, which `hot_ab.py` requires (set it
  yourself when you call `bench/container/run.sh` directly).
- The checkout is `/work` in the container; candidate and output paths are
  given as the container sees them.
- One GPU job at a time, see [Launcher](#launcher).

| option | effect |
| --- | --- |
| `--recipe name[:ENV=VAL,...]` | recipe settings as `LLM` arguments, its environment exported |
| `--arm baseline` | no patch |
| `--arm NAME=file.py[:key=val,...]` | one candidate, optionally with parameters |
| `--arm NAME=file.hip[:op=...,D=...]`, `--sweep file.hip:D=...` | an edited HIP source as an arm, see [HIP kernels](#hip-kernels) |
| `--sweep file.py:key=a\|b,key2=c\|d` | one arm per combination, at most `--max-arms` (24) |
| `--rounds`, `--depths`, `--batches`, `--decode-steps` | 10; `2048,8192`; `1,4`; 128 |
| `--text-file`, `--seed`, `--check-depth`, `--check-prompts`, `--check-tokens` | corpus for the prompts (else random tokens); 0; 2048; 2; 48 |
| `--eliminate`, `--stop-when-decided` | see [Sweeps and early stopping](#sweeps-and-early-stopping) |
| `--screen N`, `--screen-steps`, `--screen-keep` | see [Screening](#screening) |
| `--workload both\|prefill\|decode`, `--prefill-reps R` | see [Workload](#workload) |
| `--allow-divergence` | benchmark an arm whose greedy token ids differ from the baseline |
| `--no-recapture NAME` | control: that arm is patched without capturing again |
| `--recompile` | compiled models: trace the patched code again, see [Compiled models](#compiled-models) |
| `--gpu-util`, `--max-model-len`, `--language-model-only` | override the recipe |
| `--serve DIR`, `--submit DIR`, `--stop`, `--idle-exit` | see [Persistent engine](#persistent-engine) |
| recipe overrides `KV=<dtype\|auto>`, `NO_SPEC=1` | harness only: KV cache dtype (`bf16` and `fp16` stand for vLLM's `bfloat16` and `float16`), no draft |

`bench-inkling-2-mini` carries a DSpark draft and an int8 KV cache. Runs
without a draft use `NO_SPEC=1`; a bf16 KV cache is `KV=bf16` (or `auto`),
for example `bench-inkling-2-mini:KV=bf16,NO_SPEC=1,STRIX_DISABLE=inkling2_rel_decode`
for the Triton decode path.

## Launcher

`bench/model/hot_ab_run.sh LOG cmd...` runs `cmd` through
`bench/container/run.sh` (the `python bench/model/hot_ab.py ...` of the Quick
start). It needs `MODELS`; `IMAGE`, `CACHE`, `STRIX_DRI` and `STRIX_WIKITEXT`
are read by `run.sh`. Only `STRIX_*`, `VLLM_*`, `RAON_*` and `HF_TOKEN`
reach the container, so everything else goes through the recipe overrides.

- It waits until no container has run for `IDLE_S` seconds, then starts the
  job with its output appended to `LOG`.
- It sends SIGTERM to the docker client when host memory runs low, on a
  timeout, or when another container appears within the first 90 s, and
  again every `GRACE_S` seconds until the job exits. The docker client
  forwards SIGTERM to the container; a SIGKILL of the client leaves the
  container running, so never use it.
- `LOG` starts with `start <time> MemAvailable N GiB` and ends with
  `exit <code>`; the script exits with the command's code (143 after a
  SIGTERM stop).

| env | default | meaning |
| --- | --- | --- |
| `IDLE_S` | 10 | seconds without a container before the job starts |
| `MIN_FREE_GIB` | 20 | SIGTERM when `MemAvailable` falls below this |
| `TIMEOUT_S` | 2400 | SIGTERM after this many seconds; `0` = no limit, use it for `--serve` |
| `GRACE_S` | 15 | seconds between repeated SIGTERMs |
| `POLL_S` | 1 | seconds between checks |

A `--serve` run under the launcher takes the guard's repeated SIGTERM as the
second one (see [Persistent engine](#persistent-engine)): it leaves the job
it is running.

## Persistent engine

A one-shot run builds the engine for every job. `--serve DIR` builds it once
and runs the jobs that `--submit DIR` queues, one after another, each ending
with a restore to the baseline.

```sh
# the server holds the GPU; TIMEOUT_S=0 because it has no end time
TIMEOUT_S=0 bench/model/hot_ab_run.sh profiles/hot-ab/serve.log \
  python bench/model/hot_ab.py --recipe bench-inkling-2-mini \
  --serve /work/profiles/hot-ab/spool --gpu-util 0.55 --max-model-len 16384 --idle-exit 1800

# on the host, plain python3 (no torch, no docker)
python3 bench/model/hot_ab.py --submit profiles/hot-ab/spool --out profiles/hot-ab/run1.json \
  --arm baseline --arm noop=bench/model/hot_candidates/noop.py --rounds 3 --depths 2048 --batches 1
python3 bench/model/hot_ab.py --submit profiles/hot-ab/spool --stop
```

| side | flags |
| --- | --- |
| `--serve DIR` (engine, fixed at start) | `--recipe` (required), `--gpu-util`, `--max-model-len`, `--language-model-only`, `--idle-exit` (seconds without a job before it exits, default 900, `0` = never) |
| `--submit DIR` (per run) | everything else: `--arm`, `--sweep`, `--rounds`, `--depths`, `--batches`, `--workload`, `--screen`, `--recompile`, `--text-file` and so on; `--out` is required; `--stop` alone ends the server |

A per-run flag given to `--serve`, or an engine flag given to `--submit`, is
refused with a message. Relative paths (`DIR`, candidates, `--out`,
`--text-file`) resolve against the checkout on both sides, so a job
submitted from the host runs in a container that mounts the checkout at
`/work`; an `--out` outside the checkout is refused then, because the
server cannot see it. The server
reads `--text-file`, so give it as the server sees it (`/wikitext/...`).

| spool path | holds |
| --- | --- |
| `queue/<id>.json` | submitted jobs, run in name order (ids sort by time); `queue/stop` asks the server to end after its current job |
| `jobs/<id>/job.json` | the claimed job |
| `jobs/<id>/log` | the job's output, as `--submit` prints it |
| `jobs/<id>/status` | `running`, `done <code>` or `failed <code>: <reason>` |
| `server.json` | pid, recipe, limits, state (`starting`, `idle`, `running`, `stopped`), jobs run, stop reason; rewritten every 5 s as a heartbeat |

**Exit codes of `--submit`**:

| code | meaning |
| --- | --- |
| the job's | 0, or 1 when an arm was rejected or excluded, the job failed, or its settings were refused |
| 3 | no server: `server.json` missing, state `stopped`, or a heartbeat older than 60 s; a job still queued is withdrawn |
| 130 | Ctrl-C: a queued job is withdrawn, a running one keeps running on the server |

- **Limits refusal.** `--submit` checks the job against the server's limits
  (`server.json`) before queuing it and exits 1 with, for example, `depth
  16384 + 1 + 128 decode steps > the server's max_model_len 16384` or `batch 8
  > the server's max_num_seqs 4`. The server checks again when it runs the
  job.
- **A failing job leaves the server running.** A rejected arm, an exception
  or a refused setting ends that job with exit 1; the server restores the
  baseline and takes the next job. It stops only when that restore fails.
- **Helper modules are re-read between jobs.** After each job the server
  drops the modules loaded from the candidate directory (`_launch.py` and
  the like; the `purged=[...]` list in the log), so an edited helper is
  imported by the next job. Within one job they stay loaded across swaps.
  A candidate file itself is imported at every swap. Code outside the
  candidate directory (the plugin, vLLM) is imported once per server.
- **The baseline reference is reused** by a later job when its correctness
  prompts are the same (same depths, batches, seed, text file, `--check-*`
  and `--recompile`) and the earlier baseline pair was bit-identical; the
  log says `baseline_vs_baseline identical (reference of job <id>, reused)`.
  A job of 3 rounds and 3 arms ran 1339.6 s with the reference taken and
  1320.2 s with it reused.
- **Stopping.** One SIGTERM, or `--submit DIR --stop`, ends the server after
  the current job. A second SIGTERM stops it now: the running job is
  recorded as failed with exit 1.
- **Idle exit.** A server holds the GPU until it exits, and only one GPU job
  runs at a time, so an unused server must not linger: after `--idle-exit`
  seconds without a job it logs `stopped (no job for N s (--idle-exit))`
  and exits. Stop it yourself when you are done.
- **Start.** A second server on one spool is refused. A server that finds a
  job `running` from a dead earlier server marks it failed.

Measured on Inkling 2 Mini (engine build 130.1 s):

| | |
| --- | --- |
| one-shot, 3 rounds, 3 arms, 2 depths, 2 batch sizes: total | 1474.9 s, of which 133.0 s engine build |
| the same job on a server | 1339.6 s |
| 10 short jobs in a row (2 arms, 2 rounds, depth 2048, batch 1, 64 steps) | 41.7 s each, first arm's result 19.8 s after the job started |
| free device memory over those 10 jobs | unchanged (no drift) |
| restore after a job | 1.55-1.57 s |

## Writing a candidate

A candidate is a Python file with `patch() -> undo`. `patch()` replaces
module attributes; `undo` restores exactly those. The op it changes goes
through `counted()`.

```python
from hot_swap_ext import counted

PARAMS = {"block_n": None}          # optional: the parameters patch() takes

def patch(block_n=None):
    from vllm.models.inkling2.amd.ops import attention as ops
    old = ops._launch, ops._RDNA_DECODE_BLOCK_N
    ops._launch = counted(ops._launch)
    if block_n is not None:
        ops._RDNA_DECODE_BLOCK_N = block_n
    def undo():
        ops._launch, ops._RDNA_DECODE_BLOCK_N = old
    return undo
```

- **Import inside `patch()`**, so the file loads without torch.
- **Patch the name the caller looks up.** A function imported by name into
  another module (`from .ops import f`) has its own binding there; patch
  that module's attribute.
- **`counted()` is required.** A swap fails unless a counted function ran
  during graph capture (or, with `--recompile` on a compiled model, was
  traced): "patched function never ran during graph capture" means another
  implementation owns that path (a plugin HIP op in front of a Triton
  kernel, for example), or nothing was captured.
- **`RECAPTURE_ONLY = True`** on a compiled model, for a candidate whose
  patched code runs only outside the torch.compile trace; see
  [Compiled models](#compiled-models).
- **`EAGER_ONLY = True`** for a candidate whose op only runs outside the
  captured graphs (prefill kernels): the capture check is skipped and the
  arm is refused instead when no counted function ran in its correctness
  pass (`eager_calls` in the JSON). Time it with `--workload prefill`.
- **Constants** that the code reads as module globals at call time can be
  set directly; wrap the function that uses them in `counted()`.
- **Keep two parts of one computation consistent.** A split count used by a
  launch and by its reduce is changed where it is planned, not in one of
  the two.
- **A slower variant of an op that updates state in place** (a conv state,
  a cache) adds fixed extra work after one call of the original, on a
  scratch tensor nobody reads (`qwen_slow.py`). Calling the op twice would
  change the state.

## Sweeps and early stopping

```sh
--sweep 'bench/model/hot_candidates/launch_params.py:block_n=16|64,per_cu=1|8' \
--eliminate --stop-when-decided --rounds 8 --min-rounds 3
```

- Arms are named `<file>[key=val,...]`; parameter names are checked against
  the file before the engine starts.
- `--eliminate` drops an arm, from round `--min-rounds` on, when its
  interval on `--primary` is entirely worse than the baseline and it is not
  the best arm. `--primary` defaults to the first `decode_tok_s_*` metric,
  or `prefill_s_<first depth>` with `--workload prefill`.
- `--stop-when-decided` ends the run when every remaining arm's interval
  excludes 0 or is narrower than `--resolution` (0.5 %).
- Decisions use alpha 0.05 / planned looks; the reported intervals stay
  95 %. With three arms equal to the baseline, 8 rounds and looks from round
  3, a simulation of 2000 runs eliminated some arm in 4.3 % of them (16.6 %
  with a plain 95 % interval at every look).

## Screening

`--screen N` (N >= 3) runs a short stage before the main rounds, so that
arms that are clearly worse never cost a full round:

```sh
... --submit DIR --sweep '...' --screen 4 --screen-steps 32 --rounds 4
```

- **The cell.** N rounds of every qualified arm on `--primary`'s cell only:
  its depth and batch with `--screen-steps` decode steps (default
  `--decode-steps`, never more), or its depth's prefill for a prefill
  metric.
- **The drop rule.** One look at the end: an arm whose interval lies
  entirely on the worse side of the baseline is dropped, as `--eliminate`
  does. `--screen-keep K` then keeps at most the K best of the rest. The
  best arm is never dropped, so a lone candidate always goes on.
- **One look.** The screen counts as one planned look in the alpha split
  (0.05 / planned looks, the main looks included).
- **Results.** Screen rounds are kept apart from the main rounds (JSON
  `screen`: `rounds`, `summary`, `dropped`, `survivors`, `look`, `wall_s`)
  and never pooled with them. A dropped arm has status `dropped_in_screen`
  and the reason in `arms.<name>.screen`; the log says `DROPPED <arm> in the
  screen`.

Measured on Inkling 2 Mini (bf16 KV, DSpark draft), a sweep of 4 candidates
(5 arms), 4 main rounds at 2 depths and 2 batch sizes, `--screen 4
--screen-steps 32`:

| | with the screen | without |
| --- | --- | --- |
| one arm-round | 8.4 s in the screen (20 in 169 s) | 123-146 s in the main rounds |
| arms that reach the main rounds | 1 of 4 (3 dropped at -12.3 %, -9.1 %, -6.3 %) | 4 |
| total | 1326.7 s | 2883.5 s |

With `--screen-keep 1` on a no-op, an equal arm and a slow one, the slow one
was dropped (-9.24 %) and the equal one was not among the best (3 rounds,
12 arm-rounds in 68 s). A lone slow candidate (-9.25 %) was kept.

## Workload

`--workload` chooses what a round times.

| value | times | primary default |
| --- | --- | --- |
| `both` (default) | prefill at every depth, then decode at every batch | first `decode_tok_s_*` |
| `decode` | decode only | first `decode_tok_s_*` |
| `prefill` | prefill only, for `EAGER_ONLY` candidates | `prefill_s_<first depth>` |

- The correctness check decodes in every workload.
- `--workload prefill` takes no `--batches` or `--decode-steps` other than
  their defaults, and a `--primary` that is not a prefill metric is
  refused. `--primary` drives `--eliminate`, `--stop-when-decided` and
  `--screen`; without them it is only checked against the workload.
- **`--prefill-reps R`** times each prefill R times per round and records
  the median (`prefill_samples` in each round's JSON record). It is
  refused with `--workload decode`.
- Decode only saves about 4 s per arm-round of the 2-depth, 2-batch shape
  above: 119.4 s against 123.3 s. Prefill only took 10.8 s per arm-round at
  1 repeat and 26.1 s at 5.

## HIP kernels

The kernels behind `torch.ops.strix.*` are compiled into `_C.so`. An edited
kernel reaches the live engine as a side library. The shortest way is to
give the `.hip` file as an arm to `--submit`, which builds it on the host:

```sh
# on the host, in the environment _C.so is built in (same torch, ROCm, clang)
python bench/model/hot_ab.py --submit profiles/hot-ab/spool --out profiles/hot-ab/hip1.json \
  --arm baseline \
  --arm mine=my_copy.hip:op=inkling_rel_attn_decode \
  --sweep 'my_copy.hip:op=inkling_rel_attn_decode,D=MAXSPLIT=1|MAXSPLIT=4'
```

| arm option | meaning |
| --- | --- |
| `op=NAME` | the strix op the source defines; default: the file's stem when that is an op, else the one op the file defines |
| `D=A=1;B=2` | compile-time defines, `;` apart; in a sweep `\|` separates the variants (`D=A=1\|A=2`) |
| `extra=x.hip;y.hip` | more sources for an op that calls a function defined elsewhere |
| `eager=1` | an op that only runs eagerly (prefill): the arm uses `hip_op_eager.py`, which is `EAGER_ONLY` |

- **`--submit` builds, the engine looks up.** `--submit` needs a live server
  (else exit 3 before any build), builds each library into
  `profiles/hot-ab/hip` and prints `HOTAB hip arm=... built in N s`. A one-shot
  run or a server finds a library built before (the tag is computed from the
  files, no compiler needed). When it is missing the run stops before the
  engine starts with `no side library built yet for arm NAME (the image has
  no HIP compiler)`, the host command to build it, and exit 1. `settings.hip_arms`
  in the JSON records source, op, defines and tag of each.
- **Precompiled headers.** `hot_hip_build.py` keeps a host and a device
  precompiled header of `torch/all.h`, `ATen/hip/HIPContext.h` and
  `torch/library.h`, keyed by clang, torch, flags and arch, under
  `<out>/.pch` (about 290 MB per key, the two newest keys kept).
  `--pch-dir` moves the cache, `--no-pch` compiles without it. A source
  takes them only when nothing but `#include <...>` and `#pragma once` comes
  before its first include of one of those headers and no `-D` names a macro
  they mention; otherwise it compiles as without and says why. The kernel
  code is the same either way: a build with and one without were both
  identical to the baseline, decode within 0.03 %.

The same build by hand, and the candidate it feeds:

```sh
python bench/model/hot_hip_build.py --op inkling_rel_attn_decode \
  --src my_copy.hip --out profiles/hot-ab/hip
# prints profiles/hot-ab/hip/inkling_rel_attn_decode_<tag>.so

... hot_ab.py --arm baseline \
  --arm mine=bench/model/hot_candidates/hip_op.py:lib=/work/profiles/hot-ab/hip/inkling_rel_attn_decode_<tag>.so
```

- The library registers the op as `torch.ops.strix_hot_<tag>.<op>`;
  `hip_op.py` points `torch.ops.strix.<op>` at it, and `undo` puts the
  built-in back.
- `<tag>` hashes the source, its headers, the defines and the flags: an
  edit gives a new library, an unchanged rebuild reuses the old one.
- **One library per tag in a process.** A second library whose tag is
  already loaded is reused; one with the same tag but different content is
  refused (that arm is rejected, the engine keeps running).
- `-D NAME=VAL` builds compile-time variants from one source; `--sweep
  hip_op.py:lib=a.so|b.so` runs them.
- `--extra-src other.hip` for an op that calls a function defined in another
  source file; `--schema` and a candidate of its own for a changed
  signature; `--csrc` for the `csrc` of another checkout.
- The image has no working HIP compiler, so the build runs on the host.

| measured on `inkling_rel_attn_decode` | |
| --- | --- |
| compile without precompiled headers | 13.8-14.2 s |
| compile, first build with precompiled headers | 11.8 s, of which 8.3 s build the headers |
| compile, headers cached | 3.5 s |
| load | 1.3-3.7 ms |
| rebuilt unchanged against the built-in, batch 1 after 16k, 6 rounds | bit-identical, +0.16 % (95 % interval -0.20 to +0.52 %) |
| 12 libraries loaded in one engine | 3.3 MiB less free GPU memory, same swap time |

`inkling_rel_attn_prefill` (an `eager=1` arm) builds in 13.8 s with the
headers cached. `qsa_union_attn_bf16` with its extra source compiles in 39 s
and `w8a16_skinny_gemm` in 345 s (many template variants: trim the dispatch
in the candidate copy to the shapes the model uses).

## Changing a weight layout

A candidate may repack weights in place when it swaps every consumer of
those weights in the same patch and its undo restores the original bytes
before it puts the functions back. `raon_moe_ktile.py` does this for
Raon-1-mini's routed experts (about 25 GB, permuted one expert chunk at a
time, ~89 MiB scratch): it takes the expert modules from the model runner's
model (`_runner.py`), loads both side libraries, swaps this checkout's
Triton GEMVs and MoE forward, and compiles the new Triton kernels before
returning, so none compiles during graph capture.

```sh
python bench/model/hot_hip_build.py --op raon_moe_mxfp8_wmma    # prints .../raon_moe_mxfp8_wmma_<a>.so
python bench/model/hot_hip_build.py --op raon_moe_mxfp8_decode  # prints .../raon_moe_mxfp8_decode_<b>.so
... hot_ab.py --arm baseline \
  --arm kt=bench/model/hot_candidates/raon_moe_ktile.py:moe=/work/.../raon_moe_mxfp8_wmma_<a>.so,dec=/work/.../raon_moe_mxfp8_decode_<b>.so
```

## Reading the output

| line or key | meaning |
| --- | --- |
| `HOTAB state {...}` | graph mode of the engine: `compiled`, `cudagraph_mode`, `breakable`, `num_capture_descs`, `compiled_of` |
| `HOTAB swap ... capture_calls=N` | counted calls during graph capture; with `--recompile` on a compiled model also `traced_calls=N` (counted calls traced by torch.compile) and `compiled_of=<candidate>` (whose trace the compiled code holds); a refused swap prints `REJECTED` with the reason |
| `HOTAB baseline_vs_baseline ...` | the baseline against itself after a second restore and capture: the engine's own run-to-run difference, see below |
| `HOTAB correctness NAME: identical` | token ids and top-2 logprobs equal to the in-process baseline |
| `ids_equal` | same token ids, logprobs differ |
| `diverged [0:@8 ... gap 0.143]` | request 0 differs from token 8; the baseline's top-1/top-2 gap there (below 0.1 is a near-tie) |
| table per metric | arm median, paired difference from the baseline, 95 % interval, median swap seconds |
| JSON `settings`, `arms`, `swaps`, `rounds`, `summary` | inputs, verdict per arm, one record per swap, one per arm and round, medians and paired statistics |
| JSON `total_s`, `engine_build_s`, `time_to_first_result_s` | seconds of the whole job (from its start; in a one-shot run from the engine build), of the engine build, and per arm until its first result |
| JSON `screen`, `serve`, `arms.<name>.eager_calls` | the [screen](#screening); the job id, spool and `baseline_ref_from` of a server job; counted calls of an `EAGER_ONLY` arm's correctness pass |

- Metrics: `prefill_s_<depth>`, `decode_tok_s_b<batch>_ctx<depth>`,
  `decode_ms_*`, and `accept_*` (tokens per step) with a draft.
- An arm that diverges with a draft changes the token path and the
  acceptance, so its speed difference is not kernel time alone.
- **Read `baseline_vs_baseline` before trusting `identical` or `ids_equal`
  on a compiled model.** A recapture gives the baseline back bit-identically
  (`identical`); a recompile (`--recompile`) traces the baseline again, and
  on `inkling-2-mini-dflash2` (a compiled draft) that fresh trace was not
  bit-identical: `baseline_vs_baseline` was `ids_equal`, max |dlogprob|
  0.0199, so an arm's `ids_equal` at that level is the recompile and not the
  candidate. On gemma-4-26B-A4B it was `identical`.
- `python3 bench/model/hot_ab_util.py sessions a.json b.json ...
  [--in-process aa.json --arm noop]` compares baseline-only runs of separate
  engine starts with an in-process A/A.

## A candidate in a served container

`STRIX_HOT_CANDIDATE=/work/bench/model/hot_candidates/<file>.py`, with
`--worker-extension-cls hot_swap_ext.StrixHotSwap` in the `vllm serve`
arguments and `/work/bench/model` on `PYTHONPATH`, applies one candidate
before the first warmup and graph capture. The log says `applied before
warmup and graph capture` and prints the counters after capture. Memory
profiling runs before the candidate is applied; it also traces a compiled
model, so there only `RECAPTURE_ONLY` candidates are accepted.

## Compiled models

Under torch.compile (vLLM's `@support_torch_compile` modules, such as
gemma-4's `Gemma4Model`), Dynamo traces the model's Python once and the
compiled code then runs without it, so a recapture alone replays the old
trace. A swap takes one of two routes:

| candidate | route | swap, gemma-4-26B-A4B |
| --- | --- | --- |
| `RECAPTURE_ONLY = True`: patched code runs only inside an opaque custom op (`vllm.moe_forward`, the MoE experts) or outside the compiled module | recapture | 1.9-3.3 s |
| any other | `--recompile`: every compiled module reset, profiling run, warmup, capture | 9.1-11.6 s (the first traces of an engine: up to 13.5 s) |

- **`--recompile` re-traces.** It resets every compiled module (after
  `torch.compiler.reset()`), runs the profiling run and warmup, and captures
  again, so Dynamo traces the patched code and Inductor compiles it. A
  `Gemma4Router.forward` that scaled its logits (`gemma_stale_probe.py`)
  changed the output of 6 of 6 requests after a recompile, first at token 3;
  `gemma_traced_noop.py` on the same function was `identical`.
- **Accepted** when a counted function ran during capture or, with
  `--recompile`, was traced (`traced_calls` in the swap line: 30 for the
  router on gemma-4-26B-A4B). `counted()` counts a trace through
  `torch._dynamo.comptime`, which leaves nothing in the graph: a traced
  no-op compiles to the baseline's graph.
- **Compile cache.** vLLM's own cache (the AOT model artifact and
  `vllm_compile_cache.py`) is off during a recompile: it is keyed by config
  and source files, which a runtime patch does not change, so it would hand
  back the unpatched graph. Inductor's content-keyed caches stay on.
- **Restore** traces again only when the compiled code holds a candidate's
  trace. With `--recompile` the second baseline reference is a fresh trace,
  so `baseline_vs_baseline` shows whether a recompile gives the baseline
  back bit-identically: it did on gemma-4-26B-A4B and did not on
  `inkling-2-mini-dflash2` (`ids_equal`, max |dlogprob| 0.0199; swaps there:
  1.98 s recapture, 6.6-6.7 s recompile, 8.3 s for the first).
- **`RECAPTURE_ONLY` is refused** when a counted function did not run
  during capture, or was traced by a compile of this engine (the functions
  Dynamo inlined are logged from the first compile on).
- **`RECAPTURE_ONLY` is checked on the counted functions only.** An
  uncounted patch of traced code in the same candidate is not detected and
  measures the old trace. Count every function such a candidate patches.
- **A served container** (`STRIX_HOT_CANDIDATE`) on a compiled model accepts
  `RECAPTURE_ONLY` candidates only.
- **Cost of a recompile.** The first recompile of an engine leaves about
  21 MiB less free device memory and each later one 1.4-1.5 MiB (44 MiB over
  17 recompiles in one run, 35 MiB over 11 in another); recapture-only swaps
  leave none. A recompile takes about 0.04 s longer than the one before it
  (9.14 s to 9.79 s over 17).

## Models checked

Graph mode is read from the `HOTAB state` line of a baseline-only run
(`--rounds 1`, `--depths 2048`, `--batches 1,4`, `--decode-steps 32`,
`--gpu-util 0.55`, `--max-model-len 16384`, `NO_SPEC=1`); "not run" marks a
model whose swap was not tried.

| model | graphs | swap | no-op candidate |
| --- | --- | --- | --- |
| Qwen3.8-27B FP8, no draft | `FULL_AND_PIECEWISE`, breakable, 9 (35 with the DFlash 2 draft) | 2.42 s | bit-identical |
| Qwen4-35B-A3B, no draft, n-gram table in GPU memory (bf16 checkpoint: as int8 rows, `--gpu-util 0.78`, 4 sequences) | `FULL_AND_PIECEWISE`, 7 (W8A8 and FP8 at 8 sequences: 9), compiled; `PIECEWISE`, 5 with the table on disk | 2.44 s | greedy diverges even baseline against baseline; decode within 0.1 % at batch 1 (3 rounds) |
| LFM2.5-24B-A2B, no draft | `FULL_AND_PIECEWISE`, 9, compiled | not run | not run |
| Muse-Glimmer-30B FP8, no draft | `FULL_AND_PIECEWISE`, 9, compiled | not run | not run |
| Flint FP8, no draft | `FULL_DECODE_ONLY`, 4 | not run | not run |
| Inkling 2 Mini, bf16 KV, no draft | `FULL_DECODE_ONLY`, 3 | 1.31 s | bit-identical |
| Inkling 2 Mini, int8 KV, DSpark draft | `FULL_DECODE_ONLY`, 9 | 1.45 s | bit-identical |
| Inkling 2 Mini DFlash 2 draft, int8 KV | `FULL_DECODE_ONLY`, 16, compiled draft | 1.98 s recapture, 6.6-6.7 s recompile | `ids_equal` (an unchanged rebuilt HIP kernel; max \|dlogprob\| 0.0199, the same as `baseline_vs_baseline`) |
| gemma-4-26B-A4B, no draft | `FULL_AND_PIECEWISE`, 9 (21 with the DFlash draft), compiled | 1.9-3.3 s recapture, 9.1-11.6 s recompile | bit-identical (MoE helpers; `Gemma4Router.forward`, traced) |
| Raon-1-mini | `FULL_DECODE_ONLY`, 4 | 1.38 s | bit-identical |

Qwen3.6-35B-A3B did not start at `--gpu-util 0.55` in that survey (no memory
for KV cache blocks), so it has no row.

Swappable from Python on these:

| model | names |
| --- | --- |
| Qwen3.8-27B FP8 | `vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn`: `causal_conv1d_update` (decode path: accepted, 192 capture calls). `causal_conv1d_fn` and `fused_post_conv_prep` run only in prefill (0 calls during capture), so they need an `EAGER_ONLY` candidate |
| gemma-4-26B-A4B | `strix_vllm.moe`: `strix_moe_ok`, `bf16_blocks` (`RECAPTURE_ONLY`); traced code such as `vllm.model_executor.models.gemma4.Gemma4Router.forward` with `--recompile` |
| Inkling 2 Mini, Triton decode (`STRIX_DISABLE=inkling2_rel_decode`, `KV=bf16`) | `vllm.models.inkling2.amd.ops.attention`: `_launch`, `_RDNA_DECODE_BLOCK_N`, `_RDNA_DECODE_WARPS`, `_RDNA_SPLIT_PROGRAMS_PER_CU` |
| Inkling 2 Mini, HIP decode | `strix_vllm.inkling2._verify_plan`; `inkling_rel_attn_decode` as a side library |
| Raon-1-mini | `strix_vllm.raon1_mini_kernels`: `route_decode`, `expert_gemv`, `expert_mxfp8`, `expert_tb`, `combine`, `_GEMV_BN`, `_COMBINE_BH`, `_ROUTE_BN`; `strix_vllm.raon1_mini.moe_forward`, `_routed_layout`; the routed experts' weight layout (`raon_moe_ktile.py`); `strix_vllm.raon1_decode`: `set_op`, `VERIFY_BLOCK_ROWS`, `VERIFY_BLOCKS_PER_CU`, `VERIFY_MIN_SEQS` |

On Qwen3.8-27B FP8 the `qwen_slow.py` arm (a fixed extra matmul after
`causal_conv1d_update`) measured -28.6 to -28.9 % decode tok/s over 4 rounds
and the no-op arm 0.0 %; the same slow arm swapped with `--no-recapture`
measured -0.04 to +0.05 %.

## Adding a model

1. **Graph mode.** Run `--arm baseline --rounds 1` on its recipe (the
   survey flags in [Models checked](#models-checked)) and read the `HOTAB
   state` line: `compiled`, `cudagraph_mode`, `breakable`,
   `num_capture_descs`.

   | state | what a swap needs |
   | --- | --- |
   | not compiled, full graphs | nothing more (Inkling 2 Mini, Raon-1-mini, Flint FP8) |
   | `breakable` | same; ops in eager segments also change without a capture (Qwen3.8-27B FP8) |
   | `compiled` | `--recompile`, or `RECAPTURE_ONLY` candidates: [Compiled models](#compiled-models) (gemma-4-26B-A4B; LFM2.5-24B-A2B and Muse-Glimmer-30B FP8 by the survey, no swap run) |
   | model state with inner graphs | refused by `strix_swap` |

2. **Find the names.** In `python/strix_vllm/<model>.py`, list what
   `register()` replaces and how the decode path reaches each kernel: a
   module attribute looked up at call time can be patched, a kernel bound
   when a layer is built cannot, a `torch.ops.strix.*` call is a HIP kernel
   (side library).
3. **No-op first.** Write `hot_candidates/<model>_noop.py` wrapping one op
   of the decode path in `counted()`. It must be accepted, be `identical`,
   and stay within the noise of the baseline. A refusal names the counters:
   pick the op that owns the path. A function that ran only in the eager
   passes (`capture` 0) is a prefill op: `EAGER_ONLY`.
4. **On a compiled model, decide the route.** Patched code that runs only
   inside an opaque custom op or outside the compiled module is
   `RECAPTURE_ONLY`; anything Dynamo traces needs `--recompile`. The no-op's
   counters say which (`capture` against `compiling`), and `gemma_noop.py`
   against `gemma_traced_noop.py` show both.
5. **A known-slower variant**, to see that a difference shows up, with
   `--allow-divergence` if it changes a reduction order. For an op that
   updates state in place, add fixed extra work instead of calling the op
   twice (`qwen_slow.py`).
6. **Record it**: a row in [Models checked](#models-checked) and the
   swappable names.

A recipe flag that `hot_ab_util.recipe_llm_kwargs` does not map is listed
as `ignored_flags` in the settings line; add it to the mapper when the
model needs it in-process.

## Noise

Inkling 2 Mini, bf16 KV, no draft; decode tok/s, relative.

| | batch 1, 2k | batch 4, 2k | batch 1, 8k | batch 4, 8k |
| --- | --- | --- | --- | --- |
| baseline against a no-op candidate, 12 rounds, 95 % half-width | 0.04 % | 0.01 % | 0.06 % | 0.05 % |
| range of the medians of 6 engine starts | 0.11 % | 0.11 % | 0.18 % | 0.06 % |

- Prefill: half-width 0.24 % at 2k and 0.28 % at 8k in one engine; 0.60 %
  and 1.53 % across the 6 starts, where the 8k time rose 1.5 % from the
  first start to the last.
- **Prefill repeats.** With 6 rounds, bf16 KV and the DSpark draft, `--prefill-reps
  5` narrowed the 2k half-width from 0.21 % to 0.09 % and left the 8k one at
  0.22 %.
- **The first prefill after a swap is faster.** At 2k it ran 2.4 % faster
  than the four that followed (median of 12 rounds, 1.4-2.5 %: 0.791 s
  against 0.811-0.812 s); at 8k, 0.2 %. `--prefill-reps 1` times that first
  one, so compare arms at one setting and do not mix absolute prefill times
  of different settings.
- With few rounds at 2k a single outlier round widens the interval to
  several percent; use 6 or more rounds, or a deeper context.

## Limits

- **Cost of a job.** A full-workload job costs the same on a server as in
  a one-shot run apart from the engine build (1339.6 s against 1474.9 s,
  of which 133.0 s engine build): the time is the workload. Decode only
  saves about 4 s per arm-round; a server saves the engine build, the
  baseline reference when it can be reused, and for short jobs nearly
  everything else (41.7 s per job).
- **No candidate qualifies.** When candidates were given and none passes
  the correctness check, no screen and no round runs: the results are saved
  and the exit code is 1. A baseline-only run (no candidate given) still
  runs its rounds.
- **Side libraries.** A second library with a tag that is already loaded is
  reused; one with the same tag but different content is refused. Libraries
  stay loaded until the process ends, and the host toolchain must match the
  image's torch, ROCm and clang. A side library does not redirect a call
  one op makes to another inside `_C.so`, and it has no fake implementation
  for torch.compile tracing.
- **A server's engine is fixed**: recipe, `--gpu-util`, `--max-model-len`.
  A job that does not fit (batch above `max_num_seqs`, depth and steps above
  `max_model_len`) is refused; start another server for another recipe.
  The server stops when the restore after a job fails.
- A model under torch.compile is refused without `--recompile`, except
  for `RECAPTURE_ONLY` candidates.
- `RECAPTURE_ONLY` is checked on the counted functions only: an uncounted
  patch of traced code in the same candidate is not detected and measures
  the old trace. Count every function such a candidate patches.
- A served container (`STRIX_HOT_CANDIDATE`) on a compiled model accepts
  `RECAPTURE_ONLY` candidates only.
- A model compiled with stock torch.compile (`_compiled_call_impl`, no
  `@support_torch_compile` module) takes `RECAPTURE_ONLY` candidates only.
- A recompile does not always give the baseline back bit-identically (see
  [Reading the output](#reading-the-output)): read `baseline_vs_baseline`
  first. Each recompile also leaves free device memory lower, see
  [Compiled models](#compiled-models).
- Decode kernels are captured in graphs; prefill and mixed batches run them
  eagerly, so a patch without a capture changes prefill only.
- A layer that binds its kernel at construction (`StrixRMSNormGated`) does
  not see a later patch.
- Changing a split count or tile shape changes the reduction order and can
  diverge at near-ties; read the gap before trusting such an arm's speed.
