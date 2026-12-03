# Hot-swap A/B

`bench/model/hot_ab.py` compares kernel variants inside one running engine.
It builds one `LLM` from a recipe, swaps each variant in, captures the CUDA
graphs again and measures all arms interleaved, round by round. Use it to
rank launch settings, Triton variants and edited HIP kernels; the gates in
[AGENTS.md](../AGENTS.md#testing-a-model) (KLD, GSM8K, served speed) stay the
final check for whatever wins.

- [Files](#files)
- [Quick start](#quick-start)
- [Writing a candidate](#writing-a-candidate)
- [Sweeps and early stopping](#sweeps-and-early-stopping)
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
| `bench/model/hot_ab.py` | driver: engine, rounds, correctness check, tables, JSON |
| `bench/model/hot_swap_ext.py` | vLLM worker extension: `strix_swap`, `strix_restore`, `strix_state`, `counted()` |
| `bench/model/hot_ab_util.py` | recipe to `LLM` arguments, statistics, `sessions` comparison (no torch) |
| `bench/model/hot_hip_build.py` | host: one op's `.hip` source into a side library |
| `bench/model/spec_step_profile.py` | one engine: CUDA-event time per phase of a speculative step (target verify, draft, sampling, host gap) and the draft's parts under graphs |
| `bench/model/hot_candidates/` | candidates: `noop`, `launch_*`, `verify_*`, `hip_op`; `raon_moe_wmma`, `raon_kda_chunk`, `raon_mhc`, `raon_prefill_all`, `raon_prefill7` (Raon-1-mini prefill side libraries); `raon_mla_decode`, `raon_mla_verify`, `raon_moe_gate` (Raon-1-mini decode); `raon_moe_ktile` (Raon-1-mini experts repacked in place into the ktile layout with every expert kernel swapped, see [Changing a weight layout](#changing-a-weight-layout)); `raon_draft_head`, `raon_draft_bf16` (the DFlash 2 draft's LM head and linears; `_runner.py` finds the live model runner); `w8s_v2` (`w8a16_skinny_gemm` side library at a forced launch config); `w8st_v2` (`w8a16_stream_gemm` side library, a forced kernel / split, and per-arm routing of more 9-64-row calls to it) |
| `tests/test_hot_ab.py`, `tests/test_hot_hip_build.py` | CPU tests |

## Quick start

```sh
IMAGE=strix-vllm:test MODELS=/path/to/models STRIX_WIKITEXT=/path/to/wikitext-2-raw \
VLLM_ENABLE_V1_MULTIPROCESSING=0 bench/container/run.sh python bench/model/hot_ab.py \
  --recipe bench-inkling-2-mini \
  --arm baseline \
  --arm noop=bench/model/hot_candidates/verify_noop.py \
  --arm half=bench/model/hot_candidates/verify_waves_half.py \
  --rounds 10 --depths 2048,8192 --batches 1,4 --decode-steps 128 \
  --text-file /wikitext/wiki.test.raw --gpu-util 0.60 \
  --out /work/profiles/hot-ab/run.json
```

- The engine runs in-process: `VLLM_ENABLE_V1_MULTIPROCESSING=0` is required.
- The checkout is `/work` in the container; candidate and output paths are
  given as the container sees them.
- One GPU job at a time. To stop a run, send SIGTERM to the `docker run`
  client; a SIGKILL of the client leaves the container running.

| option | effect |
| --- | --- |
| `--recipe name[:ENV=VAL,...]` | recipe settings as `LLM` arguments, its environment exported |
| `--arm baseline` | no patch |
| `--arm NAME=file.py[:key=val,...]` | one candidate, optionally with parameters |
| `--sweep file.py:key=a\|b,key2=c\|d` | one arm per combination, at most `--max-arms` (24) |
| `--rounds`, `--depths`, `--batches`, `--decode-steps` | 10; `2048,8192`; `1,4`; 128 |
| `--eliminate`, `--stop-when-decided` | see [Sweeps and early stopping](#sweeps-and-early-stopping) |
| `--allow-divergence` | benchmark an arm whose greedy token ids differ from the baseline |
| `--no-recapture NAME` | control: that arm is patched without capturing again |
| `--recompile` | compiled models: trace the patched code again, see [Compiled models](#compiled-models) |
| `--gpu-util`, `--max-model-len`, `--language-model-only` | override the recipe |
| recipe overrides `KV=<dtype\|auto>`, `NO_SPEC=1` | harness only: KV cache dtype, no draft |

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
  pass (`eager_calls` in the JSON).
- **Constants** that the code reads as module globals at call time can be
  set directly; wrap the function that uses them in `counted()`.
- **Keep two parts of one computation consistent.** A split count used by a
  launch and by its reduce is changed where it is planned, not in one of
  the two.

## Sweeps and early stopping

```sh
--sweep 'bench/model/hot_candidates/launch_params.py:block_n=16|64,per_cu=1|8' \
--eliminate --stop-when-decided --rounds 8 --min-rounds 3
```

- Arms are named `<file>[key=val,...]`; parameter names are checked against
  the file before the engine starts.
- `--eliminate` drops an arm, from round `--min-rounds` on, when its
  interval on `--primary` (default: the first `decode_tok_s_*` metric) is
  entirely worse than the baseline and it is not the best arm.
- `--stop-when-decided` ends the run when every remaining arm's interval
  excludes 0 or is narrower than `--resolution` (0.5 %).
- Decisions use alpha 0.05 / planned looks; the reported intervals stay
  95 %. With three arms equal to the baseline, 8 rounds and looks from round
  3, a simulation of 2000 runs eliminated some arm in 4.3 % of them (16.6 %
  with a plain 95 % interval at every look).

## HIP kernels

The kernels behind `torch.ops.strix.*` are compiled into `_C.so`. An edited
kernel reaches the live engine as a side library:

```sh
# on the host, in the environment _C.so is built in (same torch, ROCm, clang)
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
- `-D NAME=VAL` builds compile-time variants from one source; `--sweep
  hip_op.py:lib=a.so|b.so` runs them.
- `--extra-src other.hip` for an op that calls a function defined in another
  source file; `--schema` and a candidate of its own for a changed
  signature; `--csrc` for the `csrc` of another checkout.
- The image has no working HIP compiler, so the build runs on the host.

| measured on `inkling_rel_attn_decode` | |
| --- | --- |
| compile | 15 s |
| load | 1.3-3.7 ms |
| rebuilt unchanged against the built-in, batch 1 after 16k, 6 rounds | bit-identical, +0.16 % (95 % interval -0.20 to +0.52 %) |
| 12 libraries loaded in one engine | 3.3 MiB less free GPU memory, same swap time |

`qsa_union_attn_bf16` with its extra source compiles in 39 s and
`w8a16_skinny_gemm` in 345 s (many template variants: trim the dispatch in
the candidate copy to the shapes the model uses).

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
| `HOTAB swap ... capture_calls=N` | counted calls during graph capture; a refused swap prints `REJECTED` with the reason |
| `HOTAB correctness NAME: identical` | token ids and top-2 logprobs equal to the in-process baseline |
| `ids_equal` | same token ids, logprobs differ |
| `diverged [0:@8 ... gap 0.143]` | request 0 differs from token 8; the baseline's top-1/top-2 gap there (below 0.1 is a near-tie) |
| table per metric | arm median, paired difference from the baseline, 95 % interval, median swap seconds |
| JSON `settings`, `arms`, `swaps`, `rounds`, `summary` | inputs, verdict per arm, one record per swap, one per arm and round, medians and paired statistics |

- Metrics: `prefill_s_<depth>`, `decode_tok_s_b<batch>_ctx<depth>`,
  `decode_ms_*`, and `accept_*` (tokens per step) with a draft.
- An arm that diverges with a draft changes the token path and the
  acceptance, so its speed difference is not kernel time alone.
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
| `RECAPTURE_ONLY = True`: patched code runs only inside an opaque custom op (`vllm.moe_forward`, the MoE experts) or outside the compiled module | recapture | 2.75 s |
| any other | `--recompile`: every compiled module reset, profiling run, warmup, capture | 9.1-11.6 s (the first traces of an engine: up to 13.5 s) |

- **Accepted** when a counted function ran during capture or, with
  `--recompile`, was traced (`traced_calls` in the swap line). `counted()`
  counts a trace through `torch._dynamo.comptime`, which leaves nothing in
  the graph: a traced no-op compiles to the baseline's graph.
- **Compile cache.** vLLM's own cache (the AOT model artifact and
  `vllm_compile_cache.py`) is off during a recompile: it is keyed by config
  and source files, which a runtime patch does not change, so it would hand
  back the unpatched graph. Inductor's content-keyed caches stay on.
- **Restore** traces again only when the compiled code holds a candidate's
  trace. With `--recompile` the second baseline reference is a fresh trace,
  so `baseline_vs_baseline` also shows that a recompile gives the baseline
  back bit-identically.
- **`RECAPTURE_ONLY` is refused** when a counted function did not run
  during capture, or was traced by a compile of this engine (the functions
  Dynamo inlines are logged from the first compile on).

## Models checked

| model | graphs | swap | no-op candidate |
| --- | --- | --- | --- |
| Inkling 2 Mini, bf16 KV, no draft | `FULL_DECODE_ONLY`, 3 | 1.31 s | bit-identical |
| Inkling 2 Mini, int8 KV, DSpark draft | `FULL_DECODE_ONLY`, 9 | 1.45 s | bit-identical |
| Raon-1-mini | `FULL_DECODE_ONLY`, 4 | 1.38 s | bit-identical |
| gemma-4-26B-A4B, no draft | `FULL_AND_PIECEWISE`, 9, compiled | 2.75 s recapture, 9.1-11.6 s recompile | bit-identical (MoE helpers; `Gemma4Router.forward`, traced) |

Swappable from Python on these:

| model | names |
| --- | --- |
| Inkling 2 Mini, Triton decode (`STRIX_DISABLE=inkling2_rel_decode`, bf16 KV) | `vllm.models.inkling2.amd.ops.attention`: `_launch`, `_RDNA_DECODE_BLOCK_N`, `_RDNA_DECODE_WARPS`, `_RDNA_SPLIT_PROGRAMS_PER_CU` |
| gemma-4-26B-A4B | `strix_vllm.moe`: `strix_moe_ok`, `bf16_blocks` (`RECAPTURE_ONLY`); traced code such as `vllm.model_executor.models.gemma4.Gemma4Router.forward` with `--recompile` |
| Inkling 2 Mini, HIP decode | `strix_vllm.inkling2._verify_plan`; `inkling_rel_attn_decode` as a side library |
| Raon-1-mini | `strix_vllm.raon1_mini_kernels`: `route_decode`, `expert_gemv`, `expert_mxfp8`, `expert_tb`, `combine`, `_GEMV_BN`, `_COMBINE_BH`, `_ROUTE_BN`; `strix_vllm.raon1_mini.moe_forward`, `_routed_layout`; the routed experts' weight layout (`raon_moe_ktile.py`); `strix_vllm.raon1_decode`: `set_op`, `VERIFY_BLOCK_ROWS`, `VERIFY_BLOCKS_PER_CU`, `VERIFY_MIN_SEQS` |

## Adding a model

1. **Graph mode.** Run `--arm baseline --rounds 1` on its recipe and read
   the `HOTAB state` line: `compiled`, `cudagraph_mode`, `breakable`,
   `num_capture_descs`.

   | state | what a swap needs |
   | --- | --- |
   | not compiled, full graphs | nothing more (the models above) |
   | `breakable` | same; ops in eager segments also change without a capture |
   | `compiled` | `--recompile`, or `RECAPTURE_ONLY` candidates: [Compiled models](#compiled-models) |
   | model state with inner graphs | refused by `strix_swap` |

2. **Find the names.** In `python/strix_vllm/<model>.py`, list what
   `register()` replaces and how the decode path reaches each kernel: a
   module attribute looked up at call time can be patched, a kernel bound
   when a layer is built cannot, a `torch.ops.strix.*` call is a HIP kernel
   (side library).
3. **No-op first.** Write `hot_candidates/<model>_noop.py` wrapping one op
   of the decode path in `counted()`. It must be accepted, be `identical`,
   and stay within the noise of the baseline. A refusal names the counters:
   pick the op that owns the path.
4. **A known-slower variant**, to see that a difference shows up, with
   `--allow-divergence` if it changes a reduction order.
5. **Record it**: a row in [Models checked](#models-checked) and the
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
- With few rounds at 2k a single outlier round widens the interval to
  several percent; use 6 or more rounds, or a deeper context.

## Limits

- A model under torch.compile is refused without `--recompile`, except
  for `RECAPTURE_ONLY` candidates.
- `RECAPTURE_ONLY` is checked on the counted functions only: an uncounted
  patch of traced code in the same candidate is not detected and measures
  the old trace. Count every function such a candidate patches.
- A served container (`STRIX_HOT_CANDIDATE`) on a compiled model accepts
  `RECAPTURE_ONLY` candidates only.
- A model compiled with stock torch.compile (`_compiled_call_impl`, no
  `@support_torch_compile` module) takes `RECAPTURE_ONLY` candidates only.
- Each recompile leaves 2.6-2.9 MiB less free device memory (44 MiB over
  17 recompiles on gemma-4-26B-A4B) and takes 0.04-0.1 s longer than the
  one before.
- Decode kernels are captured in graphs; prefill and mixed batches run them
  eagerly, so a patch without a capture changes prefill only.
- A layer that binds its kernel at construction (`StrixRMSNormGated`) does
  not see a later patch.
- Changing a split count or tile shape changes the reduction order and can
  diverge at near-ties; read the gap before trusting such an arm's speed.
- A side library does not redirect a call one op makes to another inside
  `_C.so`, and it has no fake implementation for torch.compile tracing.
- Side libraries stay loaded until the process ends.
- The host toolchain must match the image's torch, ROCm and clang.
