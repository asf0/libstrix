# Hot-swap A/B

`bench/model/hot_ab.py` compares kernel variants inside one running engine by
swapping candidates, recapturing CUDA graphs, and timing interleaved rounds.
Final ship checks stay in [AGENTS.md](../AGENTS.md#verification-tiers) (`kld_check.py`, `gsm8k.py`, served speed).

## Files

| file | role |
| --- | --- |
| `bench/model/hot_ab.py` | Driver: engine setup, interleaved rounds, correctness check, JSON (`--serve` / `--submit`) |
| `bench/model/hot_ab_run.sh` | Launcher: runs in container under memory/timeout/one-GPU-job guards |
| `bench/model/hot_swap_ext.py` | vLLM worker extension (`strix_swap`, `strix_restore`, `strix_state`, `counted()`) |
| `bench/model/hot_ab_util.py` | Recipe-to-LLM conversion, paired stats, spool schema, `sessions` comparison (no torch) |
| `bench/model/hot_hip_build.py` | Compiles a single op's `.hip` source into a host-built side library and records AMDHSA notes |
| `bench/model/hip_notes.py` | Shared `.hip_fatbin` AMDHSA kernel-notes extractor and per-kernel diff formatter |
| `bench/model/spec_step_profile.py` | CUDA-event breakdown of speculative steps |
| `bench/model/hot_candidates/` | Swap candidates (`noop.py`, `strix_disable.py`, `strix_env.py`, `strix_optime.py`, `hip_op.py`, `hip_op_eager.py`, `legacy_dispatch.py`, `_override.py`, `_hip.py`, `_runner.py`, `_checkout.py`) |
| `tests/test_hot_*.py`, `tests/test_legacy_dispatch.py` | CPU guard, `Override`, env-knob, HIP build/notes, and dispatch parity unit tests |

## Quick start

```sh
IMAGE=strix-vllm:test MODELS=/path/to/models STRIX_WIKITEXT=/path/to/wikitext-2-raw \
bench/model/hot_ab_run.sh profiles/hot-ab/run.log \
  python bench/model/hot_ab.py \
  --recipe inkling-2-mini-dflash2 \
  --arm baseline --arm noop=bench/model/hot_candidates/noop.py \
  --rounds 10 --depths 2048,8192 --batches 1,4 --decode-steps 128 \
  --text-file /wikitext/wiki.test.raw --gpu-util 0.60 --out /work/profiles/hot-ab/run.json
```

The harness runs with `VLLM_ENABLE_V1_MULTIPROCESSING=0` inside `/work`
(container path of the checkout). One GPU job at a time.

| option | default / effect |
| --- | --- |
| `--recipe name[:ENV=VAL,...]` | Recipe config + overrides (`KV=<dtype\|auto>`, `NO_SPEC=1`) |
| `--arm baseline` / `--arm NAME=file.py[:k=v,...]` | Unpatched baseline or Python candidate |
| `--arm NAME=file.hip[:op=...,D=...]` / `--sweep file.hip:...` | Host-compiled HIP side library arm / parameter sweep |
| `--sweep file.py:k=a\|b,k2=c\|d` | Sweep combinations (up to `--max-arms` 24) |
| `--rounds`, `--depths`, `--batches`, `--decode-steps` | `10`; `2048,8192`; `1,4`; `128` |
| `--text-file`, `--seed`, `--check-depth`, `--check-prompts`, `--check-tokens` | Corpus file (`/wikitext/...`); `0`; `2048`; `2`; `48` |
| `--eliminate`, `--stop-when-decided`, `--resolution` | Early stopping at alpha `0.05 / planned_looks` from `--min-rounds` (default resolution 0.5%) |
| `--screen N`, `--screen-steps`, `--screen-keep K` | Short pre-screen (`N >= 3`) on `--primary` cell before main rounds |
| `--workload both\|prefill\|decode`, `--prefill-reps R` | Times prefill+decode (`both`), decode, or prefill (`EAGER_ONLY`) with R medians (defaults to `3` with `--append-tokens`, else `1`) |
| `--prefix-caching` | Engine flag (default off): enables vLLM prefix caching for cached-context jobs |
| `--append-tokens N`, `--cached-decode`, `--shared-prefix` | Cached-context workload: prime prefix `D` once, append `N` disjoint uncached tokens (`append_prefill_s_<D>+<N>`); reuse primed prefixes for decode (optionally sharing one prefix across batch slots) |
| `--allow-divergence`, `--no-recapture NAME`, `--recompile` | Allow greedy mismatch; skip capture control; re-trace `@support_torch_compile` modules |
| `--serve DIR`, `--submit DIR`, `--stop`, `--idle-exit` | Persistent engine server and client submission |

## Launcher

`bench/model/hot_ab_run.sh LOG cmd...` wraps `bench/container/run.sh` (only
`STRIX_*`, `VLLM_*`, `RAON_*`, `HF_TOKEN` pass into the container), waits until
no container runs for `IDLE_S` (10 s), exports `STRIX_HOT_MIN_FREE_GIB` to the
container so `hot_ab.py` warns within 5 GiB of the floor, and sends SIGTERM if
host `MemAvailable` drops below `MIN_FREE_GIB` (20), after `TIMEOUT_S` (2400 s;
set `0` for `--serve`), or if a second container appears within 90 s
(`GRACE_S=15`, `POLL_S=1`). Never `SIGKILL` the client.

## Persistent engine

`--serve DIR` builds the engine once and serves queued `--submit DIR` jobs
(`queue/<id>.json`, `jobs/<id>/{job.json,log,status}`, `server.json`), restoring
to baseline between jobs and reloading helpers from `hot_candidates/`.

```sh
TIMEOUT_S=0 bench/model/hot_ab_run.sh profiles/hot-ab/serve.log \
  python bench/model/hot_ab.py --recipe inkling-2-mini-dflash2 \
  --serve /work/profiles/hot-ab/spool --gpu-util 0.55 --max-model-len 16384 --idle-exit 1800

python3 bench/model/hot_ab.py --submit profiles/hot-ab/spool --out profiles/hot-ab/run1.json \
  --arm baseline --arm noop=bench/model/hot_candidates/noop.py --rounds 3 --depths 2048 --batches 1
python3 bench/model/hot_ab.py --submit profiles/hot-ab/spool --stop
```

- **Side flags:** `--serve` owns `--recipe`, `--gpu-util`, `--max-model-len`, `--language-model-only`, `--prefix-caching`, `--idle-exit` (900 s default, `0` = never). `--submit` owns `--arm`, `--sweep`, rounds/depths/batches, `--append-tokens`/`--cached-decode`/`--shared-prefix`, `--out` (must live inside `/work`), `--stop`.
- **Exit codes:** job exit (`0` ok, `1` rejected/excluded/failed — server restores and continues), `3` (no/stale server), `130` (Ctrl-C withdraws queued job).
- **Reuse & stopping:** Identical baseline configs reuse the prior `baseline_vs_baseline` reference (`reference of job <id>, reused`). One `SIGTERM` or `--stop` finishes the active job first; a second `SIGTERM` aborts immediately.

## Writing a candidate

Candidates expose `patch(...) -> undo` (importing `torch`/vLLM inside `patch()`
so parameter validation works on the host) and wrap every patched Python target
with `hot_swap_ext.counted()` or `_override.Override`:

```python
from hot_swap_ext import counted

PARAMS = {"block_n": None}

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

- **Reached guard:** Every `counted()` target and `Override` must execute in
  the qualification/capture (or `--recompile` trace) pass; otherwise the arm is
  `REJECTED`. Mark conditionally unused targets with `optional="..."` or
  `REACH_OPTIONAL`. Swapping a callable to an uncounted function or changing an
  unread module constant is refused immediately (and undone/cleaned up if leaked).
- **Modes:** Set `RECAPTURE_ONLY = True` for candidates inside opaque custom ops
  on compiled models; `EAGER_ONLY = True` for prefill-only paths timed with
  `--workload prefill`; `REPRIME_PREFIX_CACHE = True` (or pass reserved arm
  param `reprime=true` / `.hip` option `reprime=1`) for arms that alter prefill
  or KV-write arithmetic on cached-context workloads.
- **Cached-context workload:** Start the engine with `--prefix-caching` (default
  off so cold runs are unchanged). Cold cells and cold checks set
  `SamplingParams(skip_reading_prefix_cache=True)` so they stay cold without
  wiping primed prefixes. Depths share prefix streams (`stream[:D]`, primed in
  ascending depth order without closing template tokens for GDN/Mamba tail
  checkpoints) while every appended suffix and `--shared-prefix` tail comes from
  a disjoint corpus offset; suffix blocks are evicted via `KVCacheManager`
  between reps/arms, and `limit_errors` checks KV capacity upfront. Arms with
  `reprime=true` stay resident under distinct `cache_salt`s when KV capacity
  allows (falling back to reset + re-prime otherwise). Each candidate also runs
  a short cached-prefix check compared against its own cold verdict to catch a
  missing re-prime flag.
- **Weight repacks:** Candidates permuting weights in place must swap every
  consumer in the same `patch()` and restore original bytes in `undo()`.

### Python name or dispatcher

C++ family ops ([kernels.md](kernels.md#dispatch)) look up kernels and policy
ops through the PyTorch dispatcher, so direct Python attribute assignment on
`torch.ops.strix.X` is invisible to C++. Use `_override.Override`:

```python
from _override import Override

def patch(rows=8):
    pol = Override("strix", "CompositeExplicitAutograd")     # policy ops (no tensors)
    pol.wrap("w8a8_row_bounds", lambda orig, k: [rows, max(rows, orig(k)[1])])
    ov = Override("strix", "CUDA")                            # tensor ops
    ov.wrap("w8a16_skinny_gemm", lambda orig, *a: orig(*a))
    return lambda: (ov.undo(), pol.undo())
```

Undo nested `Override` objects in reverse order. To benchmark C++ routing
overhead against frozen Python routing, run
`hot_candidates/legacy_dispatch.py:family=<f>` (loads `tests/legacy` from `/work`;
must stay token-identical).

### Dispatch threshold knobs (`strix_env.py`)

C++ dispatch thresholds (`csrc/dispatch/`) are cached on import or first call
and refreshed via `torch.ops.strix.dispatch_init(group)`. `hot_candidates/strix_env.py`
(`RECAPTURE_ONLY = True`) sweeps audited live-safe knobs (and clears any
Python-side cached copy, such as `strix_vllm.dense_w8._STREAM["min"]`),
refusing unaudited or load-time variables:

```sh
--sweep bench/model/hot_candidates/strix_env.py:var=STRIX_FQ4_SKINNY_MAX,val=4|8|12|16
--arm combo=bench/model/hot_candidates/strix_env.py:set=STRIX_FQ4_SKINNY_MAX=8;STRIX_FQ4_STREAM_MAX=64
```

## HIP kernels

Because the container has no HIP compiler, `.hip` arms passed to `--submit`
compile automatically on the host via `bench/model/hot_hip_build.py` (which
auto-detects `_rocm_sdk_devel` next to `torch` when `ROCM_PATH` is unset) into
content-hashed side libraries under `profiles/hot-ab/hip` (`<out>/.pch` caches
torch/ROCm headers; `--no-pch` disables). `hip_op.py` and `hip_op_eager.py` set
`RECAPTURE_ONLY = True`, so `.hip` arms work on compiled models without
`--recompile`:

```sh
python bench/model/hot_ab.py --submit profiles/hot-ab/spool --out profiles/hot-ab/hip1.json \
  --arm baseline --arm mine=my_copy.hip:op=inkling_rel_attn_decode \
  --sweep 'my_copy.hip:op=inkling_rel_attn_decode,D=MAXSPLIT=1|MAXSPLIT=4'
```

- **Arm options:** `op=NAME`, `D=A=1;B=2` (`|` in `--sweep`), `extra=x.hip;y.hip`, `eager=1` (uses `hip_op_eager.py`), `reprime=1` (marks arm as KV-affecting for cached-context workloads).
- **Kernel resource diff:** Each host build extracts raw AMDHSA notes (`vgpr`, `sgpr`, `vspill`, `sspill`, `priv`, `lds`, `wf`, `wg` via `hip_notes.py`) into `<lib>.so.json`. `--submit` and `hot_ab.py` print only changed/added kernels against the unedited reference (preferring an unedited arm or cached side library for the same op, else `python/strix/_C.so`, printing which reference was used). Pass `--resources` to `hot_hip_build.py` to print the diff standalone.
- **Constraints:** A side library swaps `torch.ops.strix.<op>` at the Python/dispatcher level only; it cannot intercept C++-to-C++ calls inside `_C.so`, has no `torch.compile` Meta kernel, and cannot load two different libraries with the same hash tag in one process.

### New op (new schema)

When the side `.hip` defines a new op or signature not yet in `csrc/torch_ops.cpp`,
build it with `--schema` and wire a call site or dispatcher wrapper via `_hip.load`:

```sh
python bench/model/hot_hip_build.py --op my_op --src my_op.hip \
  --schema "my_op(Tensor(a!) out, Tensor x) -> ()"
```

```python
from _hip import load
from _override import Override
from hot_swap_ext import counted

RECAPTURE_ONLY = True

def patch(lib=None):
    _, packet, _ = load(lib)
    ov = Override("strix", "CUDA")
    ov.replace("existing_op", counted(lambda *a, **kw: packet(*a, **kw), "my_op"))
    return ov.undo
```

## Compiled models & served containers

- **Compiled models (`@support_torch_compile`):** Dynamo-traced code replays old
  graphs unless `--recompile` is passed (resets `torch.compiler` per swap,
  disables vLLM's AOT cache, leaves a small per-recompile memory cost) or the
  candidate sets `RECAPTURE_ONLY = True` (opaque custom op only).
- **Served container hook:** Pass `STRIX_HOT_CANDIDATE=/work/bench/model/hot_candidates/<file>.py`
  with `--worker-extension-cls hot_swap_ext.StrixHotSwap` and `/work/bench/model` on
  `PYTHONPATH` (`RECAPTURE_ONLY` only on compiled models).

## Reading the output

- `HOTAB state`: compiled/CUDA-graph mode of the engine.
- `HOTAB baseline_vs_baseline`: run-to-run repeatability of the baseline (check before interpreting `ids_equal` after `--recompile`).
- Correctness verdicts: `identical`, `ids_equal` (logprobs differ), or `diverged [req:@tok ... gap X]` (margin `< 0.1` is a near-tie).
- Paired stats: median, baseline delta, 95% confidence interval (alpha split across planned looks when `--eliminate`/`--screen` are active). Speculative recipes report `draft_step_ms_*` (`decode_ms * accept`, isolating per-step kernel speed from acceptance-rate changes) alongside `accept_*`. Compare separate one-shot JSONs with `python3 bench/model/hot_ab_util.py sessions ...`.
- Telemetry & memory: rounds sample `amdgpu` (temp, sclk, power) and `k10temp` (CPU temp) via `/sys/class/hwmon`, flag >2% early-vs-late (or cross-job `--serve`) baseline slowdowns (`HOTAB DRIFT WARNING`; explicitly logs `HOTAB baseline_drift: skipped` when `< 4` rounds), record active `STRIX_*`/`VLLM_*`/`RAON_*` overrides in `settings.env_overrides` and effective `uncached_tokens` per cached cell, and track per-arm `VmRSS`, `VmHWM`, and host `MemAvailable` (`HOTAB MEMORY WARNING` within 5 GiB of `STRIX_HOT_MIN_FREE_GIB`). Send `SIGUSR2` to dump all thread tracebacks if a run stalls. For cached decode keep `--decode-steps >= 128` (the default); shorter bursts (`64`) have been observed to be bimodal on some cells.

## Limits

- If all candidates fail correctness or `REJECTED`, rounds are skipped (`exit 1`).
- Server engines cannot change `--recipe`, `--gpu-util`, or `--max-model-len`; over-budget requests fail with `exit 1`.
- Patches are captured/verified only for shapes executed during capture or qualification; class attributes are checked by counter only; layers binding kernels at `__init__` (`StrixRMSNormGated`) do not see later patches.
- Changing split counts or tile shapes alters reduction order and may diverge at near-ties.
