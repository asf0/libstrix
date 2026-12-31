# SPDX-License-Identifier: GPL-3.0-only
"""In-process A/B of kernel candidates: one engine, candidates hot-swapped.

One `vllm.LLM` is built from a recipe; each arm is either the baseline (no
patch) or a candidate file (`patch() -> undo`, see hot_swap_ext.py). Rounds
run every arm once, in an order shuffled per round; before each arm the
engine is drained and the arm swapped in (`strix_swap`) or the baseline
restored (`strix_restore`), both with a full CUDA graph recapture, so every
arm is measured on graphs captured the same way.

    VLLM_ENABLE_V1_MULTIPROCESSING=0 STRIX_HOT_IMAGE=$IMAGE bench/container/run.sh \\
      python bench/model/hot_ab.py \\
        --recipe 'bench-inkling-2-mini:KV=auto,NO_SPEC=1,STRIX_DISABLE=inkling2_rel_decode' \\
        --arm baseline --arm noop=bench/model/hot_candidates/noop.py \\
        --rounds 10 --depths 2048,8192 --batches 1,4 --decode-steps 128 \\
        --text-file /wikitext/wiki.test.raw --out /work/profiles/hot-ab/x.json

Per round and arm, for each depth: a prefill (1 token; `prefill_s_<d>` from
the engine timestamps, `prefill_wall_s_<d>`), then for each batch size a
greedy decode of --decode-steps tokens after that depth:
`decode_tok_s_b<bs>_ctx<d>` = batch size / time per token of the request
submitted last (first to last token, engine timestamps; the others hold the
batch full through its window, as profile_model.py measures), and
`decode_ms_b<bs>_ctx<d>`. A speculative recipe adds `accept_b<bs>_ctx<d>`
(tokens per engine step). The prompts are fixed: the same for every arm and
round, a different corpus offset per batch slot.

Correctness: greedy 48 tokens with logprobs=2 on a few prompts at
--check-depth (one by one) and one batch of 4, against the baseline taken
in-process after a recapture; the baseline is also compared with itself
after a second restore + recapture (the engine's own run-to-run noise).
Arms whose token ids diverge are not benchmarked unless
--allow-divergence; when candidates were given and none qualifies, no round
runs (results saved, exit 1). Each round re-checks one prompt.

No-op guard: after that check every patched target of the arm (each
counted() function and _override.Override kernel) must have run since the
swap, at capture, traced, or eagerly (hot_ab_util.reach_problems); one that
never ran rejects the arm, since "no difference" would then be a patch that
was never called (a Python name whose caller moved to C++). Targets a
parameter or the model leaves unused are marked optional in the candidate.

An edited HIP kernel (a strix op's .hip source) comes in as its own small
library: build it on the host with hot_hip_build.py (one op, ~15-40 s), then
arm hot_candidates/hip_op.py:lib=<the .so under /work>; no image rebuild.

`--no-recapture NAME` swaps that arm without recapturing (negative control:
captured decode keeps the baseline kernels). Lines starting with HOTAB are
printed as results come in; everything is in --out (JSON).

Parameters and sweeps: a candidate may define `patch(key=default, ...)` and
`PARAMS` (hot_swap_ext.py). `--arm NAME=path.py:key=val,key=val` is one
parametrized arm (values parsed as int, float, true/false, none, else
string); `--sweep path.py:key=v1|v2,key2=a|b` adds one arm per combination,
named `<stem>[key=v1,key2=a]`. More than --max-arms candidate arms is an
error. In a sweep many arms change the summation order and diverge from the
baseline; they are excluded as above unless --allow-divergence, and the
qualification block prints one verdict line per arm.

Sequential design (`--eliminate`, `--stop-when-decided`), on --primary (the
first decode_tok_s_* metric by default; tok/s and accept higher is better,
seconds and ms lower): after every round from --min-rounds on (a "look"),
each surviving arm gets a t interval of its paired relative difference to
the baseline over the rounds it ran. `--eliminate` drops an arm from later
rounds when that interval lies entirely on the worse side of 0, unless it is
the current best arm; the baseline always runs. `--stop-when-decided` ends
the run when every surviving arm's interval excludes 0 or is narrower than
+-resolution. --rounds stays the maximum.

Looking at a 95 % interval after every round and acting on it inflates the
error rate (optional stopping). The decisions therefore use a Bonferroni
per-look alpha, 0.05 / planned looks (planned looks = rounds - min_rounds +
1): the chance that an arm which does not differ from the baseline is ever
eliminated stays below 2.5 % per arm (one-sided), whichever look it happens
at. With several null arms the chance that one of them is dropped grows
with their number (about 4 % for 3 arms at 8 rounds, min 3, in
tests/test_hot_ab.py's simulation). The reported intervals are the plain
95 % ones over the rounds each arm ran (fewer for an eliminated arm), and
the result block states how many looks were taken.

Screen (`--screen N`, N >= 3): before the main rounds, N rounds over every
qualified arm on the primary's cell only (its depth and batch with
--screen-steps decode steps, or its depth's prefill for a prefill metric),
then one look: an arm whose interval lies entirely on the worse side of the
baseline is dropped unless it is the best arm (the --eliminate rule), and
--screen-keep K keeps at most the K best of the rest. The look takes its
share of the Bonferroni split (planned looks = 1 + the main looks). Screen
rounds are kept apart (JSON `screen`), never pooled with the main rounds.

Workload (`--workload both|prefill|decode`): what a round times; prefill
only for EAGER_ONLY candidates (the primary defaults to prefill_s_<first
depth>), decode only for decode kernels. `--prefill-reps R` times each
prefill R times per round and records the median (samples in the round's
`prefill_samples`). The correctness check decodes in every workload.

`.hip` arms: `--arm NAME=file.hip[:op=OP,D=A=1;B=2,extra=x.hip,eager=1]` (and
`--sweep file.hip:D=A=1|A=2`) is an edited strix op source. `--submit`
builds it on the host (hot_hip_build.build: the library under the checkout's
profiles/hot-ab/hip) and queues the arm as hot_candidates/hip_op.py (or
hip_op_eager.py with eager=1) with that library; a one-shot run or a server
finds a library built before (the tag is computed from the files, no
compiler) and otherwise stops before the engine starts, printing the host
command. op defaults to the file's stem when that is an op, else the one op
the file defines.

Persistent engine: `--serve DIR` builds the engine once (the engine flags
--recipe, --gpu-util, --max-model-len, --language-model-only) and runs the
jobs queued in DIR one after another, each ending with a restore to the
baseline; `--submit DIR` (plain python3, no torch) queues one run with the
per-run flags, prints its output as it comes and exits with the code the
one-shot run would have returned (3: no server). Relative paths (DIR,
candidates, --out, --text-file) resolve against the checkout on both sides,
so a job submitted on the host runs in a container that mounts the checkout
at /work. `--submit DIR --stop`, SIGTERM and --idle-exit seconds without a
job end the server after its current job. Spool layout: hot_ab_util.Spool.
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import json
import math
import os
import random
import signal
import socket
import statistics
import sys
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hip_notes  # noqa: E402
import hot_ab_util as util  # noqa: E402
import hot_hip_build as hip_build  # noqa: E402
from text_prompts import TextPrompts  # noqa: E402

# The checkout: relative paths of --serve / --submit resolve against it.
ROOT = Path(__file__).resolve().parents[2]
HOLD_MARGIN_STEPS = util.HOLD_MARGIN_STEPS
hold_tokens = util.hold_tokens
# Baseline top-1 / top-2 log-probability gap below which a divergence is
# reported as a near-tie.
TIE_GAP = 0.1
EXTENSION = "hot_swap_ext.StrixHotSwap"
# Exit code of --submit when no server runs on the spool (or it went away).
NO_SERVER = 3
POLL_S = 0.5
# Fixed when the server starts: refused by --submit.
ENGINE_FLAGS = {"recipe": "--recipe", "gpu_util": "--gpu-util",
                "max_model_len": "--max-model-len",
                "language_model_only": "--language-model-only",
                "prefix_caching": "--prefix-caching"}
# Per run: refused by --serve.
JOB_DESTS = ("arm", "sweep", "max_arms", "eliminate", "stop_when_decided", "min_rounds",
             "primary", "resolution", "rounds", "depths", "batches", "decode_steps",
             "text_file", "out", "recompile", "no_recapture", "allow_divergence", "seed",
             "check_depth", "check_prompts", "check_tokens", "screen", "screen_steps",
             "screen_keep", "workload", "prefill_reps", "append_tokens", "cached_decode",
             "shared_prefix")


def alive_through_last(metrics: list) -> int:
    """Requests decoding from the first to the last token of the one
    submitted last (profile_model.py)."""
    last = metrics[-1]
    return sum(
        m.first_token_ts <= last.first_token_ts and m.last_token_ts >= last.last_token_ts
        for m in metrics
    )


def hotab(*parts) -> None:
    print("HOTAB", *parts, flush=True)


# Family alpha of the sequential decisions (split over the planned looks).
SEQ_ALPHA = util.SEQ_ALPHA


def ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x]


def versions() -> dict:
    out: dict = {"image": os.environ.get("STRIX_HOT_IMAGE")}
    try:
        import vllm

        out["vllm"] = vllm.__version__
    except Exception as e:  # pragma: no cover
        out["vllm"] = repr(e)
    try:
        from importlib.metadata import version

        out["libstrix"] = version("libstrix")
    except Exception:
        out["libstrix"] = None
    for name in ("libstrix", "strix-vllm"):
        ref = Path(f"/opt/strix/{name}.ref")
        out[f"{name}_ref"] = ref.read_text().strip() if ref.exists() else None
    return out


def top2(entry) -> list[float]:
    vals = sorted((lp.logprob for lp in entry.values()), reverse=True)
    return vals[:2]


def record(out) -> dict:
    o = out.outputs[0]
    return {"ids": list(o.token_ids), "lp": [top2(e) for e in (o.logprobs or [])]}


def compare(base: list[dict], new: list[dict]) -> dict:
    """Per request: identical (ids and top-2 logprobs bit-equal), or the
    first divergence, max |d top-1 logprob| before it, and the baseline gap
    there."""
    reqs = []
    for a, b in zip(base, new):
        n = util.first_divergence(a["ids"], b["ids"])
        upto = len(a["ids"]) if n is None else n
        d = [abs(x[0] - y[0]) for x, y in zip(a["lp"][:upto], b["lp"][:upto]) if x and y]
        r: dict = {
            "diverge": n,
            "lp_equal": a["lp"][:upto] == b["lp"][:upto],
            "max_dlogprob": max(d) if d else 0.0,
        }
        if n is not None and n < len(a["lp"]) and len(a["lp"][n]) > 1:
            gap = a["lp"][n][0] - a["lp"][n][1]
            r["base_gap"] = gap
            r["near_tie"] = gap < TIE_GAP
        reqs.append(r)
    if all(r["diverge"] is None and r["lp_equal"] for r in reqs):
        status = "identical"
    elif all(r["diverge"] is None for r in reqs):
        status = "ids_equal"
    else:
        status = "diverged"
    return {"status": status, "requests": reqs}


def describe(c: dict) -> str:
    if c["status"] == "identical":
        return "identical"
    parts = []
    for i, r in enumerate(c["requests"]):
        if r["diverge"] is None:
            parts.append(f"{i}:ids= dlp<={r['max_dlogprob']:.3g}")
        else:
            gap = r.get("base_gap")
            parts.append(
                f"{i}:@{r['diverge']} dlp<={r['max_dlogprob']:.3g}"
                + ("" if gap is None else f" gap {gap:.3f}{' (near-tie)' if r['near_tie'] else ''}")
            )
    return f"{c['status']} [{'; '.join(parts)}]"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--recipe", help="recipe[:ENV=VAL,...] (KV=, NO_SPEC=1 too)")
    ap.add_argument("--arm", action="append", default=[],
                    help="baseline, NAME=PATH or NAME=PATH:key=val,key=val")
    ap.add_argument("--sweep", action="append", default=[], metavar="PATH:key=v1|v2,...",
                    help="one arm per combination of the listed values")
    ap.add_argument("--max-arms", type=int, default=24,
                    help="most candidate arms (--arm and --sweep together)")
    ap.add_argument("--eliminate", action="store_true",
                    help="drop arms that are clearly worse on --primary (sequential)")
    ap.add_argument("--stop-when-decided", action="store_true",
                    help="end once every arm is decided on --primary (sequential)")
    ap.add_argument("--min-rounds", type=int, default=3, help="first look of the sequential design")
    ap.add_argument("--primary", help="metric of --eliminate, --stop-when-decided and --screen "
                    "(default: the first decode_tok_s_*; prefill_s_<first depth> with "
                    "--workload prefill); without them it is only checked against the workload")
    ap.add_argument("--resolution", type=float, default=0.005,
                    help="relative half-width that counts as decided (default 0.5 %%)")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--depths", default="2048,8192")
    ap.add_argument("--batches", default="1,4")
    ap.add_argument("--decode-steps", type=int, default=128)
    ap.add_argument("--text-file", help="UTF-8 corpus for the prompts (else random tokens)")
    ap.add_argument("--out")
    ap.add_argument("--recompile", action="store_true", help="swap with a compile reset")
    ap.add_argument("--no-recapture", action="append", default=[], metavar="NAME")
    ap.add_argument("--allow-divergence", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-util", type=float)
    ap.add_argument("--max-model-len", type=int)
    ap.add_argument("--language-model-only", action="store_true")
    ap.add_argument("--prefix-caching", action="store_true",
                    help="enable vLLM prefix caching (required for --append-tokens / "
                    "--cached-decode; default off so cold runs are unchanged)")
    ap.add_argument("--check-depth", type=int, default=2048)
    ap.add_argument("--check-prompts", type=int, default=2, help="single prompts checked")
    ap.add_argument("--check-tokens", type=int, default=48)
    s = ap.add_argument_group("screen and workload")
    s.add_argument("--screen", type=int, default=0, metavar="N",
                   help="N >= 3 short rounds on --primary's cell first; drop arms clearly "
                   "worse than the baseline (default 0: off)")
    s.add_argument("--screen-steps", type=int, metavar="STEPS",
                   help="decode steps of a screen round (default: --decode-steps)")
    s.add_argument("--screen-keep", type=int, metavar="K",
                   help="after the screen keep at most the K best candidate arms")
    s.add_argument("--workload", choices=util.WORKLOADS, default="both",
                   help="what a round times: prefill and decode (default), prefill only "
                   "(EAGER_ONLY candidates), decode only")
    s.add_argument("--prefill-reps", type=int, default=None, metavar="R",
                   help="time each prefill R times per round, record the median "
                   "(default: 3 with --append-tokens, else 1)")
    s.add_argument("--append-tokens", type=int, default=0, metavar="N",
                   help="cached-context mode: prime each depth D and append N uncached "
                   "tokens (implies --cached-decode; needs --prefix-caching)")
    s.add_argument("--cached-decode", action="store_true",
                   help="reuse primed prefixes for decode cells instead of cold-prefilling "
                   "each arm and round (needs --prefix-caching)")
    s.add_argument("--shared-prefix", action="store_true",
                   help="with --cached-decode / --append-tokens: batched decode slots share "
                   "one primed prefix with disjoint short tails")
    g = ap.add_argument_group("persistent engine")
    g.add_argument("--serve", metavar="DIR",
                   help="build the engine once (engine flags) and run the jobs queued in DIR")
    g.add_argument("--submit", metavar="DIR",
                   help="queue this run (per-run flags) on the server of DIR and follow it")
    g.add_argument("--stop", action="store_true",
                   help="with --submit DIR: end the server after its current job")
    g.add_argument("--idle-exit", type=float, default=900, metavar="SECONDS",
                   help="--serve: exit after this long without a job (0: never; default 900)")
    return ap


def job_from_args(args) -> util.Job:
    prefill_reps = args.prefill_reps
    if prefill_reps is None:
        prefill_reps = 3 if (args.append_tokens > 0 and args.workload != "decode") else 1
    return util.Job(
        out=args.out or "", arms=list(args.arm), sweeps=list(args.sweep),
        max_arms=args.max_arms, rounds=args.rounds, depths=ints(args.depths),
        batches=ints(args.batches), decode_steps=args.decode_steps,
        eliminate=args.eliminate, stop_when_decided=args.stop_when_decided,
        min_rounds=args.min_rounds, primary=args.primary, resolution=args.resolution,
        allow_divergence=args.allow_divergence, no_recapture=list(args.no_recapture),
        recompile=args.recompile, check_depth=args.check_depth,
        check_prompts=args.check_prompts, check_tokens=args.check_tokens, seed=args.seed,
        text_file=args.text_file, screen=args.screen, screen_steps=args.screen_steps,
        screen_keep=args.screen_keep, workload=args.workload, prefill_reps=prefill_reps,
        append_tokens=args.append_tokens, cached_decode=args.cached_decode,
        shared_prefix=args.shared_prefix,
    )


def make_plan(job: util.Job) -> dict:
    """util.plan_job, its errors as SystemExit."""
    try:
        return util.plan_job(job)
    except ValueError as e:
        raise SystemExit(str(e)) from None


def resolve_hip(job: util.Job, mode: str, lib_root: str | None = None) -> util.Job:
    """util.resolve_hip_arms against this checkout, its errors as SystemExit
    (mode "build" on the host for --submit, "lookup" where the engine runs)."""
    try:
        return util.resolve_hip_arms(job, ROOT, mode, lib_root=lib_root)
    except (ValueError, FileNotFoundError, hip_build.ToolchainError) as e:
        raise SystemExit(str(e)) from None
    except hip_build.BuildError as e:
        raise SystemExit(f"{e} (the compiler's output is above)") from None


class Session:
    """One engine, built once from a recipe; jobs run on it one at a time.

    The constructor maps the recipe and exports its environment (no vllm
    import yet); start() builds the LLM. gen / drain / rpc / state drive
    the engine, limits() is what a job must fit in, and refs caches the
    baseline references of the correctness check across jobs.
    """

    def __init__(self, recipe: str, gpu_util: float | None = None,
                 max_model_len: int | None = None, language_model_only: bool = False,
                 prefix_caching: bool = False):
        if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
            raise SystemExit("set VLLM_ENABLE_V1_MULTIPROCESSING=0: the swap runs in-process")
        if os.environ.get("STRIX_HOT_CANDIDATE"):
            raise SystemExit("unset STRIX_HOT_CANDIDATE: it would patch the engine at startup")
        kwargs, env = util.recipe_llm_kwargs(recipe)
        self.ignored = util.recipe_ignored_flags(recipe)
        # STRIX_* are read when the plugin registers: before vllm is imported.
        os.environ.update(env)
        if gpu_util is not None:
            kwargs["gpu_memory_utilization"] = gpu_util
            kwargs.pop("kv_cache_memory_bytes", None)
        if max_model_len is not None:
            kwargs["max_model_len"] = max_model_len
        if language_model_only:
            kwargs["language_model_only"] = True
        self.prefix_caching = bool(prefix_caching)
        kwargs.update(
            worker_extension_cls=EXTENSION,
            enable_prefix_caching=self.prefix_caching,
            disable_log_stats=False,
        )
        self.recipe, self.kwargs, self.env = recipe, kwargs, env
        self.max_seqs = kwargs.get("max_num_seqs")
        self.check_bs = 4 if self.max_seqs is None else min(4, self.max_seqs)
        self.llm = None
        self.kv_block_size: int | None = None
        self.kv_cache_tokens: int | None = None
        # Correctness-check key -> (baseline reference, baseline vs itself, job id).
        self.refs: dict = {}
        # Cross-job baseline medians on a persistent server: metric -> (job_id, value).
        self.baseline_history: dict[str, tuple[str | None, float]] = {}

    def _kv_capacity(self) -> tuple[int | None, int | None]:
        """(prefix_block_alignment, kv_cache_size_tokens) from vLLM's own
        group-aware KV capacity (`cache_config.kv_cache_size_tokens`) and the
        LCM of KV cache group block sizes (`kv lcm block sizes`)."""
        cfg = getattr(getattr(self.llm, "llm_engine", None), "vllm_config", None)
        cc = getattr(cfg, "cache_config", None)
        cap = getattr(cc, "kv_cache_size_tokens", None)
        kvc = getattr(getattr(self.core, "scheduler", None), "kv_cache_manager", None)
        if kvc is None:
            return None, (int(cap) if cap is not None else None)
        coord = getattr(kvc, "coordinator", None)
        mgrs = list(getattr(coord, "single_type_managers", None) or ())
        if mgrs:
            block_size = math.lcm(*(int(m.block_size) for m in mgrs if getattr(m, "block_size", 0)))
        else:
            pool = getattr(kvc, "block_pool", None)
            block_size = int(getattr(pool, "hash_block_size", 16) or 16) if pool is not None else 16
        if cap is None:
            pool = getattr(kvc, "block_pool", None)
            if pool is not None:
                usable = max(0, int(getattr(pool, "num_gpu_blocks", 0)) - 1)
                cap = usable * block_size
        return block_size, (int(cap) if cap is not None else None)

    def start(self) -> None:
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt

        self._sampling_params, self._tokens_prompt = SamplingParams, TokensPrompt
        self.t_start = time.perf_counter()
        self.llm = LLM(**self.kwargs)
        self.build_s = time.perf_counter() - self.t_start
        hotab(f"engine built in {self.build_s:.1f} s")
        self.vinfo = versions()
        cfg = self.llm.llm_engine.vllm_config
        self.spec = cfg.speculative_config
        self.per_step = 1 + ((self.spec.num_speculative_tokens or 0) if self.spec else 0)
        self.budget = cfg.scheduler_config.max_num_batched_tokens
        self.max_len = cfg.model_config.max_model_len
        self.max_num_seqs = cfg.scheduler_config.max_num_seqs
        self.core = self.llm.llm_engine.engine_core.engine_core  # InprocClient -> EngineCore
        self.kv_block_size, self.kv_cache_tokens = self._kv_capacity()

    def limits(self) -> dict:
        """What a job must fit in (util.limit_errors)."""
        out = {
            "max_model_len": self.max_len,
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.budget,
            "spec_tokens": self.per_step - 1,
            "draft": bool(self.spec),
            "check_batch": self.check_bs,
            "prefix_caching": self.prefix_caching,
        }
        if self.kv_block_size is not None:
            out["kv_block_size"] = self.kv_block_size
        if self.kv_cache_tokens is not None:
            out["kv_cache_tokens"] = self.kv_cache_tokens
        return out

    def sp(self, n: int, skip_prefix_cache: bool = False, **kw):
        if skip_prefix_cache and self.prefix_caching:
            kw["skip_reading_prefix_cache"] = True
        return self._sampling_params(max_tokens=n, temperature=0.0, ignore_eos=True, **kw)

    def gen(self, prompts: list[list[int]], sps, cache_salt: str | None = None):
        t0 = time.perf_counter()
        extra = {"cache_salt": cache_salt} if cache_salt is not None else {}
        outs = self.llm.generate(
            [self._tokens_prompt(prompt_token_ids=p, **extra) for p in prompts],
            sps,
            use_tqdm=False,
        )
        return outs, time.perf_counter() - t0

    def reset_prefix_cache(self) -> bool:
        if not self.prefix_caching:
            return True
        self.drain()
        return bool(self.llm.reset_prefix_cache())

    def snapshot_cached_block_hashes(self) -> list[dict[int, object]]:
        """Mapping of cached `block_id -> block_hash` per KV cache group."""
        if not self.prefix_caching:
            return []
        self.drain()
        kvc = self.core.scheduler.kv_cache_manager
        coord = getattr(kvc, "coordinator", None)
        mgrs = list(getattr(coord, "single_type_managers", None) or ())
        if not mgrs:
            return [
                {b.block_id: b.block_hash for b in kvc.block_pool.blocks if b.block_hash is not None}
            ]
        return [
            {b.block_id: b.block_hash for b in m.block_pool.blocks if b.block_hash is not None}
            for m in mgrs
        ]

    def snapshot_cached_blocks(self) -> list[set[int]]:
        """Cached block IDs per KV cache group (manager-level snapshot)."""
        return [set(g.keys()) for g in self.snapshot_cached_block_hashes()]

    def evict_unpinned_blocks(self, pinned: list[set[int]] | None) -> int:
        """Evict every cached block not in `pinned` via KVCacheManager."""
        if not self.prefix_caching or pinned is None:
            return 0
        current = self.snapshot_cached_blocks()
        if not current:
            return 0
        kvc = self.core.scheduler.kv_cache_manager
        to_evict = [cur - pin for cur, pin in zip(current, pinned)]
        n = sum(len(s) for s in to_evict)
        if n == 0:
            return 0
        if len(to_evict) == 1:
            kvc.evict_blocks(to_evict[0])
        else:
            kvc.evict_blocks_by_group(to_evict)
        return n

    def spec_counts(self) -> tuple[float, float]:
        drafts = accepted = 0.0
        for m in self.llm.get_metrics():
            if m.name == "vllm:spec_decode_num_drafts":
                drafts += getattr(m, "value", 0.0)
            elif m.name == "vllm:spec_decode_num_accepted_tokens":
                accepted += getattr(m, "value", 0.0)
        return drafts, accepted

    def drain(self) -> None:
        if self.llm.llm_engine.has_unfinished_requests():
            raise RuntimeError("drain: the engine still has unfinished requests")
        core = self.core
        for _ in range(10000):
            if (
                not core.scheduler.has_requests()
                and not core.batch_queue
                and core.deferred_step is None
            ):
                return
            _, executed = core.step_fn()
            core.post_step(executed)
            if not executed:
                time.sleep(0.001)
        raise RuntimeError("drain: the engine core did not go idle")

    def rpc(self, method: str, *a, **kw) -> dict:
        self.drain()
        return self.llm.collective_rpc(method, args=a, kwargs=kw)[0]

    def state(self) -> dict:
        self.drain()
        return self.llm.collective_rpc("strix_state")[0]

    def reset(self, recompile: bool = False) -> dict:
        """After a job, whatever happened in it: abort the requests it left,
        restore the baseline (recapture) and drop the candidates' helper
        modules, so the next job starts from the baseline and re-reads them."""
        eng = self.llm.llm_engine
        left = list(eng.output_processor.request_states)
        if left:
            eng.abort_request(left)
        self.reset_prefix_cache()
        return self.rpc("strix_restore", recapture=True, recompile=recompile,
                        purge_helpers=True)


_ENV_OVERRIDE_PREFIXES = ("STRIX_", "VLLM_", "RAON_")
_ENV_OVERRIDE_IGNORE = frozenset({
    "STRIX_HOT_IMAGE",
    "STRIX_HOT_MIN_FREE_GIB",
    "VLLM_ENABLE_V1_MULTIPROCESSING",
})
# Stock image / plugin defaults (docker/Dockerfile & strix_vllm startup): skip
# only when unchanged so user overrides (e.g. VLLM_ENABLE_STARTUP_PLAN=0) still
# show up in settings["env_overrides"].
_ENV_IMAGE_DEFAULTS: dict[str, str] = {
    "VLLM_CACHE_ROOT": "/cache/vllm",
    "VLLM_ENABLE_STARTUP_PLAN": "1",
    "VLLM_RELOAD_MODE": "layerwise",
    "VLLM_TARGET_DEVICE": "rocm",
    "VLLM_USE_TRITON_AWQ": "1",
}


def _env_overrides(recipe_env: dict | None) -> dict[str, str]:
    """Runtime STRIX_*/VLLM_*/RAON_* env vars that differ from recipe_env and
    stock image defaults."""
    base = recipe_env or {}
    out: dict[str, str] = {}
    for k in sorted(os.environ):
        if k in _ENV_OVERRIDE_IGNORE or not k.startswith(_ENV_OVERRIDE_PREFIXES):
            continue
        v = os.environ[k]
        if k in base:
            if str(base[k]) != v:
                out[k] = v
        elif _ENV_IMAGE_DEFAULTS.get(k) != v:
            out[k] = v
    return out


def job_settings(session: Session, job: util.Job, plan: dict, serve: dict | None = None) -> dict:
    """The settings block of the results (printed before the run)."""
    max_seqs = session.max_seqs
    if max_seqs is not None and job.workload != "prefill" and max(job.batches) > max_seqs:
        raise SystemExit(f"--batches {','.join(map(str, job.batches))}: the recipe's "
                         f"max_num_seqs is {max_seqs}")
    settings = {
        "recipe": session.recipe,
        "llm_kwargs": session.kwargs,
        "recipe_env": session.env,
        "ignored_flags": session.ignored,
        "arms": plan["arms"],
        "arm_params": plan["arm_params"],
        "rounds": job.rounds,
        "depths": job.depths,
        "batches": job.batches,
        "decode_steps": job.decode_steps,
        "text_file": job.text_file,
        "recompile": job.recompile,
        "no_recapture": job.no_recapture,
        "allow_divergence": job.allow_divergence,
        "seed": job.seed,
        "check": {"depth": job.check_depth, "prompts": job.check_prompts,
                  "batch": session.check_bs, "tokens": job.check_tokens},
        "sequential": plan["sequential"],
    }
    env_ov = _env_overrides(session.env)
    if env_ov:
        settings["env_overrides"] = env_ov
    # Keys of the newer options only when used: a default run's settings
    # keep their shape.
    if job.workload != "both":
        settings["workload"] = job.workload
    if job.prefill_reps != 1:
        settings["prefill_reps"] = job.prefill_reps
    if job.uses_prefix_cache:
        settings["cached_context"] = {
            "append_tokens": job.append_tokens,
            "cached_decode": job.cached_decode or job.append_tokens > 0,
            "shared_prefix": job.shared_prefix,
        }
    if plan.get("screen"):
        settings["screen"] = plan["screen"]
    if job.hip:
        settings["hip_arms"] = job.hip
    if serve is not None:
        settings["serve"] = serve
    return settings


def run_job(session: Session, job: util.Job, plan: dict, settings: dict,
            t_start: float | None = None, serve: dict | None = None) -> int:
    """One A/B run on a started session: prompts, baseline reference,
    qualification, rounds, results file and table. Returns the exit code
    (1 when an arm was rejected or excluded). `t_start` (default: the engine
    build start) is the origin of time_to_first_result_s and total_s."""
    arms, arm_params, sequential = plan["arms"], plan["arm_params"], plan["sequential"]
    depths, batches = job.depths, job.batches
    spec, per_step = session.spec, session.per_step
    budget, max_len = session.budget, session.max_len
    build_s, vinfo = session.build_s, session.vinfo
    t_start = session.t_start if t_start is None else t_start
    check_bs = session.check_bs
    sp, gen, state = session.sp, session.gen, session.state
    spec_counts, rpc = session.spec_counts, session.rpc

    screen = plan.get("screen")
    cached_mode = job.uses_prefix_cache
    prefix_caching_on = bool(getattr(session, "prefix_caching", False))
    block_size = getattr(session, "kv_block_size", None) or 16
    tail_len = util.cached_decode_tail(block_size) if cached_mode and job.append_tokens == 0 else 0
    if cached_mode and not prefix_caching_on:
        raise SystemExit(
            "cached-context workload (--append-tokens / --cached-decode) requires --prefix-caching"
        )
    if cached_mode and job.append_tokens == 0:
        for d in depths:
            if d <= tail_len:
                raise SystemExit(
                    f"--cached-decode depth {d} must be > uncached tail length {tail_len}"
                )

    def _sp_cold(n: int, **kw):
        return sp(n, skip_prefix_cache=True, **kw) if prefix_caching_on else sp(n, **kw)

    def _gen(prompts: list[list[int]], sps, cache_salt: str | None = None):
        if cache_salt is not None:
            return gen(prompts, sps, cache_salt=cache_salt)
        return gen(prompts, sps)

    def prefix_depth_for(d: int) -> int:
        return d if job.append_tokens > 0 else d - tail_len

    def uncached_len_for() -> int:
        return job.append_tokens if job.append_tokens > 0 else tail_len

    def hold_for(bs: int, depth: int, steps: int | None = None) -> int | None:
        if bs == 1:
            return None
        plen = depth + job.append_tokens
        prefill_lens = [uncached_len_for()] * bs if cached_mode else [depth] * bs
        h = hold_tokens(prefill_lens, job.decode_steps if steps is None else steps,
                        budget, per_step)
        if plen + h > max_len:
            raise SystemExit(
                f"batch {bs} at {plen}: {plen + h} tokens > max_model_len {max_len}"
            )
        return h

    if job.workload != "prefill":
        for bs in batches:
            for d in depths:
                hold_for(bs, d)
    names = util.metric_names(depths, batches, bool(spec), job.workload, job.append_tokens)
    primary = (sequential or screen or {}).get("primary") or job.primary
    if primary and primary not in names:
        raise SystemExit(f"--primary {primary}: not a metric of this workload "
                         f"({', '.join(names)})")

    # Fixed prompts: built once, the same for every arm and round.
    tok = session.llm.get_tokenizer()
    rng = random.Random(job.seed)
    text = TextPrompts(tok, job.text_file, seed=job.seed) if job.text_file else None
    vocab_hi = min(150000, len(tok))

    def make(n: int, depth: int) -> list[list[int]]:
        if text is not None:
            return text.batch(n, depth)
        return [[rng.randrange(1000, vocab_hi) for _ in range(depth)] for _ in range(n)]

    def make_prefix(depth: int) -> list[int]:
        if text is not None:
            return text.prefix(depth, text.next_offset())
        return [rng.randrange(1000, vocab_hi) for _ in range(depth)]

    def make_disjoint_suffix(length: int, avoid_starts: list[list[int]]) -> list[int]:
        if text is not None:
            return text.disjoint_suffix(length, avoid_starts)
        probe = max((len(a) for a in avoid_starts), default=0)
        avoid = {tuple(a) for a in avoid_starts if a}
        for _ in range(128):
            cand = [rng.randrange(1000, vocab_hi) for _ in range(length)]
            if not probe or tuple(cand[:probe]) not in avoid:
                return cand
        cand = [rng.randrange(1000, vocab_hi) for _ in range(length)]
        avoid_first = {a[0] for a in avoid if a}
        while cand[0] in avoid_first:
            cand[0] = 1000 + ((cand[0] - 1000 + 1) % max(vocab_hi - 1000, 1))
        return cand

    check_single = make(job.check_prompts, job.check_depth)
    check_batch = make(check_bs, job.check_depth)

    prime_prefixes: list[list[int]] = []
    check_cached_prefix: list[int] | None = None
    check_cached_suffix: list[int] | None = None
    if not cached_mode:
        prefill_p = {d: make(1, d)[0] for d in depths}
        decode_p = {(bs, d): make(bs, d) for bs in batches for d in depths}
    else:
        # Shared prefix streams across depths so nested depths reuse KV blocks
        # instead of multiplying KV demand across cells. Every suffix and every
        # --shared-prefix tail is drawn from a disjoint offset so a suffix at
        # D < max(depths) never collides with deeper primed prefix blocks.
        pdepths = sorted({prefix_depth_for(d) for d in depths})
        max_pd = pdepths[-1]
        max_slots = 1 if (job.shared_prefix or job.workload == "prefill") else max(batches)
        prefix_streams = [make_prefix(max_pd) for _ in range(max_slots)]
        avoid_starts: list[list[int]] = [
            s[pd : pd + 32] for s in prefix_streams for pd in pdepths if pd < max_pd
        ]
        # Strictly greater than block_size so mamba_cache_mode=align (which
        # caches up to len(prompt) - 1 during prefill) stores at least 1 block.
        check_cached_depth = max(job.check_depth, block_size + 1)
        check_cached_prefix = make_prefix(check_cached_depth)
        check_cached_suffix = make_disjoint_suffix(util.CACHED_CHECK_SUFFIX, avoid_starts)
        avoid_starts.append(check_cached_suffix[:32])

        prefill_p = {}
        for d in depths:
            if job.append_tokens > 0:
                sfx = make_disjoint_suffix(job.append_tokens, avoid_starts)
                avoid_starts.append(sfx[:32])
                prefill_p[d] = prefix_streams[0][:d] + sfx
            else:
                prefill_p[d] = make(1, d)[0]

        decode_p = {}
        sl = uncached_len_for()
        for bs in batches:
            for d in depths:
                pd = prefix_depth_for(d)
                prompts_cell = []
                for slot_i in range(bs):
                    use_slot0 = job.shared_prefix or job.workload == "prefill"
                    stream = prefix_streams[0 if use_slot0 else slot_i]
                    sfx = make_disjoint_suffix(sl, avoid_starts)
                    avoid_starts.append(sfx[:32])
                    prompts_cell.append(stream[:pd] + sfx)
                decode_p[(bs, d)] = prompts_cell

        # Prime in ascending depth order so GDN/Mamba tail checkpoints land at
        # every depth `pd`, followed by the cached correctness check prefix.
        seen_p: set[tuple[int, int]] = set()
        for pd in pdepths:
            for slot_i, stream in enumerate(prefix_streams):
                if (slot_i, pd) not in seen_p:
                    seen_p.add((slot_i, pd))
                    prime_prefixes.append(stream[:pd])
        prime_prefixes.append(check_cached_prefix)

    # Prefix-cache priming & owner residency state (used only in cached_mode).
    # Track primed blocks by block_hash per group (not bare block_id) so we
    # both detect LRU eviction of deeper primed prefixes during qualification
    # and never false-pin suffix blocks that reuse an evicted physical block_id.
    job_salt_id = (serve or {}).get("job") or util.new_job_id()
    owner_salts: dict[str, str] = {}
    primed_owners: set[str] = set()
    owner_pinned_hashes: dict[str, list[set[object]]] = {}
    pinned_hashes: list[set[object]] | None = None
    current_cache_owner: str | None = None
    reprime_events = 0
    arm_reprime: dict[str, bool] = {"baseline": False}
    use_salt = cached_mode and util.salted_owners_fit(job, session.limits(), 2)

    def _snapshot_hashes() -> list[dict[int, object]]:
        fn = getattr(session, "snapshot_cached_block_hashes", None)
        if callable(fn):
            return fn()
        return [{bid: bid for bid in s} for s in session.snapshot_cached_blocks()]

    def _rebuild_pinned_hashes() -> None:
        nonlocal pinned_hashes
        if not owner_pinned_hashes:
            pinned_hashes = None
            return
        groups = next(iter(owner_pinned_hashes.values()))
        merged = [set() for _ in groups]
        for hs in owner_pinned_hashes.values():
            for acc, g in zip(merged, hs):
                acc.update(g)
        pinned_hashes = merged

    def _record_owner_hashes(
        owner: str,
        before: list[dict[int, object]],
        after: list[dict[int, object]],
    ) -> None:
        if not after:
            return
        prev = owner_pinned_hashes.get(owner)
        updated: list[set[object]] = []
        for idx, a in enumerate(after):
            a_vals = set(a.values())
            b_vals = set(before[idx].values()) if idx < len(before) else set()
            added = a_vals - b_vals
            if prev is not None and idx < len(prev):
                updated.append((prev[idx] & a_vals) | added)
            else:
                updated.append(added)
        owner_pinned_hashes[owner] = updated
        _rebuild_pinned_hashes()

    def _owner_blocks_intact(owner: str) -> tuple[bool, int, int]:
        expected = owner_pinned_hashes.get(owner)
        if not expected:
            return True, 0, 0
        cur = _snapshot_hashes()
        if len(cur) != len(expected):
            tot = sum(len(s) for s in expected)
            return False, tot, tot
        missing = 0
        total = 0
        for exp_g, cur_g in zip(expected, cur):
            cur_vals = set(cur_g.values())
            total += len(exp_g)
            missing += len(exp_g - cur_vals)
        return missing == 0, missing, total

    def _evict_suffixes() -> None:
        if not cached_mode or pinned_hashes is None:
            return
        cur = _snapshot_hashes()
        if not cur or len(cur) != len(pinned_hashes):
            return
        intact_ids = [
            {bid for bid, h in cur_g.items() if h in pin_h}
            for cur_g, pin_h in zip(cur, pinned_hashes)
        ]
        session.evict_unpinned_blocks(intact_ids)

    def _prime_list(prefixes: list[list[int]], salt: str | None) -> float:
        t0_p = time.perf_counter()
        for p in prefixes:
            _gen([p], sp(1), cache_salt=salt)
        return time.perf_counter() - t0_p

    def ensure_primed(owner: str) -> str | None:
        """Ensure `owner`'s prefix set is resident in KV cache; return the
        `cache_salt` to pass to `_gen` (or None in single-owner reset mode)."""
        nonlocal pinned_hashes, current_cache_owner, reprime_events, use_salt
        if not cached_mode:
            return None
        if use_salt and owner not in primed_owners:
            if not util.salted_owners_fit(job, session.limits(), len(primed_owners) + 1):
                use_salt = False
                primed_owners.clear()
                owner_pinned_hashes.clear()
                pinned_hashes = None
                current_cache_owner = None
                hotab("NOTE cached_context: switching from salted residency to reset + "
                      "re-prime because adding owner "
                      f"{owner!r} exceeds simultaneous KV capacity")
        if use_salt:
            salt = owner_salts.setdefault(owner, f"hotab:{job_salt_id}:{owner}")
            if owner not in primed_owners:
                _evict_suffixes()
                before = _snapshot_hashes()
                dt = _prime_list(prime_prefixes, salt)
                _record_owner_hashes(owner, before, _snapshot_hashes())
                primed_owners.add(owner)
                reprime_events += 1
                hotab(f"prime owner={owner} mode=salted prefixes={len(prime_prefixes)} "
                      f"in {dt:.2f} s")
            else:
                intact, missing, total = _owner_blocks_intact(owner)
                if not intact:
                    hotab(f"NOTE cached_context: owner={owner} lost {missing}/{total} "
                          "primed block(s) (LRU eviction); re-priming")
                    _evict_suffixes()
                    before = _snapshot_hashes()
                    dt = _prime_list(prime_prefixes, salt)
                    _record_owner_hashes(owner, before, _snapshot_hashes())
                    reprime_events += 1
                    hotab(f"reprime owner={owner} mode=salted prefixes={len(prime_prefixes)} "
                          f"in {dt:.2f} s")
            return salt
        if current_cache_owner != owner:
            session.reset_prefix_cache()
            owner_pinned_hashes.clear()
            pinned_hashes = None
            before = _snapshot_hashes()
            dt = _prime_list(prime_prefixes, None)
            _record_owner_hashes(owner, before, _snapshot_hashes())
            current_cache_owner = owner
            reprime_events += 1
            hotab(f"prime owner={owner} mode=reset prefixes={len(prime_prefixes)} in {dt:.2f} s")
        else:
            intact, missing, total = _owner_blocks_intact(owner)
            if not intact:
                hotab(f"NOTE cached_context: owner={owner} lost {missing}/{total} "
                      "primed block(s) (LRU eviction); re-priming")
                _evict_suffixes()
                before = _snapshot_hashes()
                dt = _prime_list(prime_prefixes, None)
                _record_owner_hashes(owner, before, _snapshot_hashes())
                reprime_events += 1
                hotab(f"reprime owner={owner} mode=reset prefixes={len(prime_prefixes)} "
                      f"in {dt:.2f} s")
        return None

    def owner_of(name: str) -> str:
        return name if arm_reprime.get(name) else "baseline"

    # What a round times: the main workload, or the screen's cell.
    main_wl = {"workload": job.workload, "depths": depths,
               "batches": [] if job.workload == "prefill" else batches,
               "decode_steps": job.decode_steps, "prefill_reps": job.prefill_reps}

    def workload(label: str, timed: bool = True, wl: dict | None = None,
                 cache_salt: str | None = None
                 ) -> tuple[dict, list[str], dict, dict, dict]:
        """(metrics, invalid cells, prefill samples when repeated, cached_tokens, uncached_tokens)."""
        wl = wl or main_wl
        steps, reps = wl["decode_steps"], wl["prefill_reps"]
        metrics: dict[str, float] = {}
        invalid: list[str] = []
        samples: dict[str, list[float]] = {}
        cached_toks: dict[str, list[int]] = {}
        uncached_toks: dict[str, list[int]] = {}
        for d in wl["depths"]:
            if wl["workload"] != "decode":
                vals, walls, hits = [], [], []
                is_append = cached_mode and job.append_tokens > 0
                m_name = f"append_prefill_s_{d}+{job.append_tokens}" if is_append else f"prefill_s_{d}"
                w_name = (f"append_prefill_wall_s_{d}+{job.append_tokens}"
                          if is_append else f"prefill_wall_s_{d}")
                for _ in range(reps):
                    if is_append:
                        _evict_suffixes()
                        outs, wall = _gen([prefill_p[d]], sp(1), cache_salt=cache_salt)
                        _evict_suffixes()
                    else:
                        outs, wall = _gen([prefill_p[d]], _sp_cold(1))
                        if prefix_caching_on:
                            _evict_suffixes()
                    m = outs[0].metrics
                    nc = int(getattr(outs[0], "num_cached_tokens", None) or 0)
                    vals.append(m.first_token_ts - m.scheduled_ts)
                    walls.append(wall)
                    hits.append(nc)
                if is_append:
                    cached_toks[m_name] = hits
                    eff = [len(prefill_p[d]) - nc for nc in hits]
                    uncached_toks[m_name] = eff
                    min_hit = max(1, d - block_size)
                    bad = [nc for nc in hits if nc < min_hit or nc > d]
                    if bad:
                        invalid.append(
                            f"{m_name}: num_cached_tokens={hits} outside [{min_hit}, {d}]"
                        )
                elif prefix_caching_on and any(nc > 0 for nc in hits):
                    invalid.append(f"{m_name}: cold prefill had num_cached_tokens={hits}")
                metrics[m_name] = statistics.median(vals)
                metrics[w_name] = statistics.median(walls)
                if reps > 1:
                    samples[m_name] = vals
                    samples[w_name] = walls
                if timed:
                    hit_s = (f" cached={hits[0]}/{d} uncached={len(prefill_p[d]) - hits[0]}"
                             if is_append else "")
                    hotab(label, f"{m_name}={metrics[m_name]:.4f}{hit_s}"
                          + (f" (median of {reps}: {min(vals):.4f}..{max(vals):.4f})"
                             if reps > 1 else ""))
            if wl["workload"] == "prefill":
                continue
            ctx = f"{d}+{job.append_tokens}" if job.append_tokens > 0 else str(d)
            for bs in wl["batches"]:
                batch = decode_p[(bs, d)]
                h = hold_for(bs, d, steps)
                sp_fn = sp if cached_mode else _sp_cold
                sps = [sp_fn(1 + steps)] if h is None else (
                    [sp_fn(h) for _ in batch[1:]] + [sp_fn(1 + steps)]
                )
                if cached_mode:
                    _evict_suffixes()
                d0, a0 = spec_counts() if spec else (0.0, 0.0)
                outs, wall = _gen(batch, sps, cache_salt=cache_salt if cached_mode else None)
                if prefix_caching_on:
                    _evict_suffixes()
                o = outs[-1]
                n_out = len(o.outputs[0].token_ids)
                key = f"b{bs}_ctx{ctx}"
                ok = n_out == 1 + steps
                ncs = [int(getattr(x, "num_cached_tokens", None) or 0) for x in outs]
                if cached_mode:
                    pd = prefix_depth_for(d)
                    cached_toks[f"decode_{key}"] = ncs
                    uncached_toks[f"decode_{key}"] = [len(p) - nc for p, nc in zip(batch, ncs)]
                    min_hit = max(1, pd - block_size)
                    if any(nc < min_hit or nc > pd for nc in ncs):
                        ok = False
                        invalid.append(
                            f"{key}: num_cached_tokens={ncs} outside [{min_hit}, {pd}]"
                        )
                elif prefix_caching_on and any(nc > 0 for nc in ncs):
                    ok = False
                    invalid.append(f"{key}: cold decode had num_cached_tokens={ncs}")
                if bs > 1:
                    ms = [x.metrics for x in outs]
                    alive = alive_through_last(ms)
                    pre = sum(x.num_preemptions for x in ms)
                    ok = ok and alive == bs and pre == 0
                    if not ok:
                        invalid.append(f"{key}: alive {alive}/{bs}, {pre} preemptions")
                if ok:
                    step = (o.metrics.last_token_ts - o.metrics.first_token_ts) / (n_out - 1)
                    metrics[f"decode_tok_s_{key}"] = bs / step
                    metrics[f"decode_ms_{key}"] = step * 1e3
                if spec:
                    d1, a1 = spec_counts()
                    if d1 > d0:
                        acc = 1 + (a1 - a0) / (d1 - d0)
                        metrics[f"accept_{key}"] = acc
                        if ok and f"decode_ms_{key}" in metrics:
                            metrics[f"draft_step_ms_{key}"] = metrics[f"decode_ms_{key}"] * acc
                if timed:
                    hit_s = (f" cached={ncs[-1]}/{prefix_depth_for(d)}"
                             f" uncached={len(batch[-1]) - ncs[-1]}"
                             if cached_mode else "")
                    step_s = (f" step_ms={metrics[f'draft_step_ms_{key}']:.3f}"
                              if f"draft_step_ms_{key}" in metrics else "")
                    hotab(label, f"decode_{key}",
                          f"tok_s={metrics.get(f'decode_tok_s_{key}', float('nan')):.2f}",
                          f"ms={metrics.get(f'decode_ms_{key}', float('nan')):.3f}{step_s}{hit_s}",
                          "" if ok else "INVALID")
        return metrics, invalid, samples, cached_toks, uncached_toks

    def short_pass(cache_salt: str | None = None) -> None:
        """Untimed: warm active batch sizes at the shallowest depth (Triton
        variants compile on first eager use). Under --workload prefill only
        the single-request prefill shape runs; in cached mode uses primed
        prefixes so deep runs do not cold-prefill every swap."""
        if job.workload == "prefill":
            if cached_mode and job.append_tokens > 0:
                _evict_suffixes()
                _gen([prefill_p[depths[0]]], sp(1), cache_salt=cache_salt)
                _evict_suffixes()
            else:
                _gen([prefill_p[depths[0]]], _sp_cold(1))
                if prefix_caching_on:
                    _evict_suffixes()
            return
        for bs in batches:
            if cached_mode:
                _evict_suffixes()
                _gen(decode_p[(bs, depths[0])], sp(4), cache_salt=cache_salt)
                _evict_suffixes()
            else:
                _gen(decode_p[(bs, depths[0])], _sp_cold(4))
                if prefix_caching_on:
                    _evict_suffixes()

    def check(full: bool) -> list[dict]:
        csp = _sp_cold(job.check_tokens, logprobs=2)
        recs = [record(_gen([p], csp)[0][0]) for p in (check_single if full else check_single[:1])]
        if full:
            recs += [record(o) for o in _gen(check_batch, csp)[0]]
        if prefix_caching_on:
            _evict_suffixes()
        return recs

    def check_cached(salt: str | None) -> tuple[list[dict], int]:
        assert check_cached_prefix is not None and check_cached_suffix is not None
        _evict_suffixes()
        outs, _ = _gen(
            [check_cached_prefix + check_cached_suffix],
            sp(job.check_tokens, logprobs=2),
            cache_salt=salt,
        )
        nc = int(getattr(outs[0], "num_cached_tokens", None) or 0)
        _evict_suffixes()
        return [record(outs[0])], nc

    swaps: list[dict] = []
    min_free_gib = float(os.environ.get("STRIX_HOT_MIN_FREE_GIB") or 20.0)
    warn_free_bytes = int((min_free_gib + 5.0) * (2 ** 30))
    arm_mem: dict[str, dict] = {}

    def _record_mem(name: str, mem_before: dict | None, mem_after: dict | None) -> None:
        if not mem_after:
            return
        m = arm_mem.setdefault(name, {
            "peak_rss_bytes": None,
            "peak_hwm_bytes": None,
            "peak_rss_delta_bytes": None,
            "min_host_avail_bytes": None,
            "min_gpu_free_bytes": None,
        })
        rss = mem_after.get("rss_bytes")
        hwm = mem_after.get("hwm_bytes")
        avail = mem_after.get("host_avail_bytes")
        gfree = mem_after.get("free")
        if rss is not None:
            m["peak_rss_bytes"] = rss if m["peak_rss_bytes"] is None else max(m["peak_rss_bytes"], rss)
            if mem_before and mem_before.get("rss_bytes") is not None:
                delta = rss - mem_before["rss_bytes"]
                m["peak_rss_delta_bytes"] = (
                    delta if m["peak_rss_delta_bytes"] is None else max(m["peak_rss_delta_bytes"], delta)
                )
        if hwm is not None:
            m["peak_hwm_bytes"] = hwm if m["peak_hwm_bytes"] is None else max(m["peak_hwm_bytes"], hwm)
        if avail is not None:
            m["min_host_avail_bytes"] = (
                avail if m["min_host_avail_bytes"] is None else min(m["min_host_avail_bytes"], avail)
            )
            if avail < warn_free_bytes:
                hotab(f"MEMORY WARNING arm={name}: host MemAvailable "
                      f"{avail / 2**30:.1f} GiB is within 5 GiB of launcher floor "
                      f"{min_free_gib:.0f} GiB (STRIX_HOT_MIN_FREE_GIB)")
        if gfree is not None:
            m["min_gpu_free_bytes"] = (
                gfree if m["min_gpu_free_bytes"] is None else min(m["min_gpu_free_bytes"], gfree)
            )

    def switch(name: str, rnd, force_recompile: bool = False) -> dict:
        if arms[name] is None:
            # On a compiled model the extension recompiles a restore only when
            # the compiled code holds a candidate's trace; force_recompile
            # re-traces the baseline anyway (the second reference).
            kw = {"force_recompile": True} if force_recompile else {}
            res = rpc("strix_restore", recapture=True, recompile=job.recompile, **kw)
        else:
            kw = {"params": arm_params[name]} if name in arm_params else {}
            res = rpc("strix_swap", arms[name], recompile=job.recompile,
                      recapture=name not in job.no_recapture, **kw)
        res = {"round": rnd, "arm": name, **res}
        swaps.append(res)
        ma = res.get("gpu_mem_after") or {}
        _record_mem(name, res.get("gpu_mem_before"), ma)
        compiled = (f" traced_calls={res.get('traced_calls')} compiled_of={res.get('compiled_of')}"
                    if res.get("compiled") else "")
        reprime_tag = " reprime=1" if res.get("reprime_prefix_cache") else ""
        host_mem_s = ""
        if ma.get("rss_bytes") is not None:
            host_mem_s += f" rss_GiB={ma['rss_bytes'] / 2**30:.2f}"
        if ma.get("host_avail_bytes") is not None:
            host_mem_s += f" avail_GiB={ma['host_avail_bytes'] / 2**30:.1f}"
        hotab(f"swap round={rnd} arm={name} mode={res['mode']} swap_s={res['swap_s']:.2f}",
              f"release_s={res['release_s']:.2f} capture_s={res['capture_s']:.2f}",
              f"graph_MiB={res['graph_bytes'] / 2**20:.0f} capture_calls={res['capture_calls']}"
              + compiled + reprime_tag,
              f"descs={res['num_capture_descs']} graphs_of={res['graphs_of']}",
              f"free_GiB={ma['free'] / 2**30:.2f}{host_mem_s}")
        return res

    st0 = state()
    hotab("state", json.dumps(st0))

    # Untimed warmup of the whole workload on the startup graphs.
    t0 = time.perf_counter()
    warmup_salt = ensure_primed("baseline") if cached_mode else None
    workload("warmup", timed=False, cache_salt=warmup_salt)
    hotab(f"warmup pass {time.perf_counter() - t0:.1f} s")

    # Baseline reference after a recapture, then baseline vs itself after a
    # second restore + recapture. A later job of the same session with the
    # same check prompts reuses a bit-identical one (the engine is back on
    # the baseline after every job). Cold and cached checks keep separate keys.
    ref_key = ("cold", json.dumps([check_single, check_batch]), job.check_tokens, job.recompile)
    cached_ref_entry = session.refs.get(ref_key)
    ref_from = None
    if cached_ref_entry is None:
        switch("baseline", "ref")
        ref = check(True)
        # With --recompile the second reference is taken on a fresh trace of
        # the baseline: baseline_vs_baseline then also shows that a recompile
        # gives the baseline back bit-identically.
        switch("baseline", "ref2", force_recompile=job.recompile)
        bb = compare(ref, check(True))
        hotab("baseline_vs_baseline", describe(bb))
        if bb["status"] == "identical":
            session.refs[ref_key] = (ref, bb, serve and serve.get("job"))
    else:
        ref, bb, ref_from = cached_ref_entry
        hotab("baseline_vs_baseline", describe(bb), f"(reference of job {ref_from}, reused)")
    if bb["status"] != "identical":
        hotab("NOTE baseline is not bit-identical to itself after a recapture:"
              " compare candidates with that in mind")

    # Cached-path baseline reference (distinct session.refs key from cold!).
    cached_ref = None
    bb_cached = None
    if cached_mode:
        base_salt = ensure_primed("baseline")
        cref_key = (
            "cached",
            json.dumps([check_cached_prefix, check_cached_suffix]),
            job.check_tokens,
            job.recompile,
            "baseline",
        )
        cached_c = session.refs.get(cref_key)
        if cached_c is None:
            cached_ref, nc1 = check_cached(base_salt)
            cached_ref2, nc2 = check_cached(base_salt)
            bb_cached = compare(cached_ref, cached_ref2)
            hotab("baseline_vs_baseline_cached", describe(bb_cached),
                  f"cached_tokens={nc1},{nc2}/{len(check_cached_prefix)}")
            if bb_cached["status"] == "identical":
                session.refs[cref_key] = (cached_ref, bb_cached, serve and serve.get("job"))
        else:
            cached_ref, bb_cached, cref_from = cached_c
            hotab("baseline_vs_baseline_cached", describe(bb_cached),
                  f"(reference of job {cref_from}, reused)")

    arm_info: dict[str, dict] = {
        "baseline": {
            "path": None, "status": "baseline", "correctness": bb,
            **({} if bb_cached is None else {"cached_correctness": bb_cached}),
        }
    }
    active = ["baseline"]
    failed = False
    for name, path in arms.items():
        if path is None:
            continue
        info: dict = {"path": path, "recapture": name not in job.no_recapture}
        if name in arm_params:
            info["params"] = arm_params[name]
        hip_res = _hip_arm_resources(job, name, arm_params.get(name))
        if hip_res is not None:
            info["hip_resources"] = hip_res
        arm_info[name] = info
        try:
            qres = switch(name, "qualify")
        except Exception as e:
            info["status"] = "rejected"
            info["error"] = str(e)
            hotab(f"REJECTED {name}: {e}")
            failed = True
            continue
        is_reprime = bool(qres.get("reprime_prefix_cache"))
        arm_reprime[name] = is_reprime
        if is_reprime:
            info["reprime_prefix_cache"] = True
        q_salt = ensure_primed(owner_of(name)) if cached_mode else None
        short_pass(q_salt)
        c = compare(ref, check(True))
        # Cached-path correctness check (comparing against the arm's own cold
        # verdict so an arithmetic-changing arm is not misflagged, while a
        # forgotten REPRIME_PREFIX_CACHE on a KV-affecting arm is caught).
        cc = None
        if cached_mode and cached_ref is not None:
            q_salt = ensure_primed(owner_of(name))
            crecs, q_nc = check_cached(q_salt)
            cc = compare(cached_ref, crecs)
            info["cached_correctness"] = {**cc, "cached_tokens": q_nc,
                                          "owner": owner_of(name)}
            chk_d = len(check_cached_prefix)
            hotab(f"cached_correctness {name}: {describe(cc)} "
                  f"(owner={owner_of(name)}, cached={q_nc}/{chk_d})")
            min_chk = max(1, chk_d - block_size)
            if q_nc < min_chk or q_nc > chk_d:
                info["status"] = "rejected"
                info["error"] = (
                    f"cached-prefix check had num_cached_tokens={q_nc} outside "
                    f"[{min_chk}, {chk_d}]"
                )
                hotab(f"REJECTED {name}: {info['error']}")
                failed = True
                continue
        # The no-op guard: every patched target (counted function, dispatcher
        # override) must have run since the swap, in its capture or in the
        # eager passes just made (util.reach_problems). EAGER_ONLY candidates
        # skipped the capture check and are judged here alone.
        qst = state()
        counters = qst["counters"]
        if qres.get("eager_only"):
            info["eager_calls"] = sum(cn["total"] for cn in counters)
        problems = util.reach_problems(counters, qst.get("reach_optional"))
        info["reach"] = {"counters": counters, "patched": qst.get("patched", []),
                         "overrides": qst.get("overrides", []),
                         "optional": qst.get("reach_optional", {})}
        if problems:
            info["status"] = "rejected"
            info["error"] = ("patch not reached in the qualification pass (an arm that "
                             "changes nothing is an error, not a result): " + "; ".join(problems))
            hotab(f"REJECTED {name}: {info['error']}")
            failed = True
            continue
        if cached_mode and cc is not None and not is_reprime:
            degraded, detail = util.cached_check_degraded(c, cc)
            if degraded:
                info["status"] = "rejected"
                info["error"] = (
                    f"cached-prefix check degraded vs cold check ({detail}): "
                    "if this arm changes prefill or KV-write arithmetic, set "
                    "REPRIME_PREFIX_CACHE = True or pass reprime=true"
                )
                hotab(f"REJECTED {name}: {info['error']}")
                failed = True
                continue
        info["correctness"] = c
        info["status"] = c["status"]
        hotab(f"correctness {name}: {describe(c)}")
        if c["status"] == "diverged" and not job.allow_divergence:
            hotab(f"EXCLUDED {name}: token ids diverge from the baseline "
                  "(--allow-divergence benchmarks it anyway)")
            failed = True
            continue
        if is_reprime and cc is not None and cc["status"] == "diverged" and not job.allow_divergence:
            info["status"] = "diverged"
            hotab(f"EXCLUDED {name}: cached-prefix check diverges from baseline "
                  "(--allow-divergence benchmarks it anyway)")
            failed = True
            continue
        active.append(name)

    hotab(f"qualification: {len(active) - 1} of {len(arms) - 1} candidate arms benchmarked")
    for name, info in arm_info.items():
        if name == "baseline":
            continue
        _, info["verdict"] = util.qualify_verdict(info, job.allow_divergence)
        hotab(f"  {name}: {info['verdict']}")
    # Decide whether all surviving cache owners fit simultaneously via cache_salt.
    if cached_mode:
        surviving_owners = list(dict.fromkeys(owner_of(a) for a in active))
        if len(surviving_owners) > 1:
            can_salt = util.salted_owners_fit(job, session.limits(), len(surviving_owners))
            if can_salt:
                use_salt = True
                hotab(f"cached_context: {len(surviving_owners)} cache owners "
                      f"({', '.join(surviving_owners)}) stay resident via cache_salt")
            else:
                use_salt = False
                primed_owners.clear()
                owner_pinned_hashes.clear()
                pinned_hashes = None
                current_cache_owner = None
                hotab(f"NOTE cached_context: {len(surviving_owners)} cache owners exceed KV "
                      "capacity for simultaneous salted residency; falling back to reset + "
                      "re-prime on owner switch (adds up to 2 re-primes per shuffled round)")
    # Candidates asked for and none left: rounds of the baseline alone would
    # measure nothing (a baseline-only run, no candidate given, still runs).
    requested = [n for n, p in arms.items() if p is not None]
    none_qualified = bool(requested) and len(active) < 2

    def timed_round(rnd, label: str, name: str, wl: dict | None = None) -> dict:
        """Swap `name` in, re-check one prompt, time the workload: the
        round record."""
        t_arm = time.perf_counter()
        res = switch(name, rnd)
        r_salt = ensure_primed(owner_of(name)) if cached_mode else None
        short_pass(r_salt)
        c = compare(ref[:1], check(False))
        if cached_mode:
            r_salt = ensure_primed(owner_of(name))
        before = state()["counters"]
        tel_before = util.sample_telemetry()
        mem_before_wl = util.host_mem_snapshot()
        metrics, invalid, samples, cached_toks, uncached_toks = workload(
            label, wl=wl, cache_salt=r_salt
        )
        tel_after = util.sample_telemetry()
        mem_after_wl = util.host_mem_snapshot()
        if mem_after_wl:
            _record_mem(name, mem_before_wl, mem_after_wl)
        st_after = state()
        after = st_after["counters"]
        if name != "baseline":
            missed = util.reach_problems(after, st_after.get("reach_optional"))
            if missed:
                invalid.append("patch not reached in this round: " + "; ".join(missed))
        rec = {
            "round": rnd if isinstance(rnd, int) else int(rnd.removeprefix("screen")),
            "arm": name,
            "metrics": metrics,
            "invalid": invalid,
            "check": describe(c),
            "swap_s": res["swap_s"],
            "counters_before": before,
            "counters_after": after,
            "wall_s": time.perf_counter() - t_arm,
        }
        if samples:
            rec["prefill_samples"] = samples
        if cached_toks:
            rec["cached_tokens"] = cached_toks
        if uncached_toks:
            rec["uncached_tokens"] = uncached_toks
        if tel_before or tel_after:
            rec["telemetry"] = {"before": tel_before, "after": tel_after}
        if mem_after_wl:
            rec["host_mem_after"] = mem_after_wl
        hotab(f"{label} check {describe(c)}" + (f" INVALID {invalid}" if invalid else ""))
        return rec

    # The screen: short rounds on the primary's cell, one look, the losers
    # dropped before the main rounds (whose statistics never see these).
    screen_out = None
    if screen and not none_qualified:
        swl = {k: screen[k] for k in ("workload", "depths", "batches", "decode_steps",
                                       "prefill_reps")}
        t_screen = time.perf_counter()
        screen_active = active[:]
        screen_rounds: list[dict] = []
        cell = (f"prefill at {swl['depths'][0]}" if swl["workload"] == "prefill" else
                f"batch {swl['batches'][0]} at {swl['depths'][0]}, "
                f"{swl['decode_steps']} decode steps")
        hotab(f"screen: {screen['rounds']} rounds of {len(active)} arms on "
              f"{screen['primary']} ({cell}); one look at alpha {screen['alpha_look']:.4g} "
              f"(0.05 / {screen['planned_looks']} planned looks)")
        srng = random.Random(f"screen-{job.seed}")
        for r in range(screen["rounds"]):
            order = active[:]
            srng.shuffle(order)
            hotab(f"screen round {r} order {order}")
            for name in order:
                screen_rounds.append(timed_round(f"screen{r}", f"screen round={r} arm={name}",
                                                 name, swl))
        dec = util.sequential_decision(screen_rounds, active, screen["primary"],
                                       screen["alpha_look"], job.resolution, eliminate=True)
        for a, st_a in dec["arms"].items():
            ci = st_a["ci"]
            hotab(f"screen {a}: {st_a['verdict']}",
                  "" if ci is None else
                  f"rel {100 * st_a['rel_diff_mean']:+.2f}% "
                  f"CI({1 - dec['alpha']:.4f}) [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}]%"
                  f" n={st_a['n']}")
        dropped = util.screen_drop(dec, active, screen["keep"])
        for a, d in dropped.items():
            arm_info[a]["status"] = "dropped_in_screen"
            arm_info[a]["screen"] = d
            hotab(f"DROPPED {a} in the screen: {d['reason']}")
        active = [a for a in active if a not in dropped]
        wall = time.perf_counter() - t_screen
        screen_out = {
            "rounds": screen_rounds,
            "summary": util.summarize(screen_rounds),
            "dropped": dropped,
            "arms": screen_active,
            "survivors": active,
            "look": {k: dec[k] for k in ("alpha", "primary", "direction", "best", "arms")},
            "wall_s": wall,
        }
        hotab(f"screen: {len(active) - 1} of {len(screen_active) - 1} candidate arms go on "
              f"({', '.join(active[1:]) or 'none'}); {len(screen_rounds)} arm-rounds in "
              f"{wall:.0f} s")
        print(f"\nscreen ({screen['rounds']} rounds, kept apart from the main rounds)")
        print_table(screen_out["summary"], screen_rounds, swaps, screen_active)

    rounds: list[dict] = []
    first_result: dict[str, float] = {}
    order_rng = random.Random(job.seed)
    alive = active[:]  # arms still run (all of them without --eliminate)
    looks: list[dict] = []
    eliminated: dict[str, dict] = {}
    stopped_at = None

    def seq_summary() -> dict:
        walls = [r["wall_s"] for r in rounds]
        mean_wall = statistics.fmean(walls) if walls else None
        full = sequential["max_rounds"] * len(active)
        return {
            **sequential,
            "label": "sequential, Bonferroni-corrected over looks (per-look alpha "
                     f"{sequential['alpha_look']:.4g}); reported CIs are plain 95 %",
            "n_looks": len(looks),
            "rounds_run": 1 + max((r["round"] for r in rounds), default=-1),
            "stopped_at_round": stopped_at,
            "eliminated": eliminated,
            "survivors": alive,
            "arm_rounds_run": len(rounds),
            "arm_rounds_full": full,
            "mean_arm_round_s": mean_wall,
            "est_full_rounds_s": None if mean_wall is None else full * mean_wall,
            "looks": looks,
        }

    def full_summary() -> dict:
        out = util.summarize(rounds)
        if sequential:
            out["sequential"] = seq_summary()
        drift = util.baseline_drift(rounds)
        if drift["metrics"] or drift.get("skipped"):
            out["baseline_drift"] = drift
        tel = util.telemetry_summary(rounds)
        if tel:
            out["telemetry"] = tel
        for a, mem in arm_mem.items():
            if a in arm_info:
                arm_info[a]["memory"] = mem
        return out

    def save(summary=None) -> None:
        summary = summary or full_summary()
        util.write_results(
            job.out, settings, vinfo.get("image"), arm_info, rounds, summary,
            extra={
                "versions": vinfo,
                "engine_build_s": build_s,
                "time_to_first_result_s": first_result,
                # Up to this write (the last one: the whole run).
                "total_s": time.perf_counter() - t_start,
                "baseline_vs_baseline": bb,
                "swaps": swaps,
                "startup_state": st0,
                **({} if not cached_mode else {
                    "cached_context": {
                        "use_salt": use_salt,
                        "reprime_events": reprime_events,
                        "kv_block_size": block_size,
                        "kv_cache_tokens": getattr(session, "kv_cache_tokens", None),
                        "baseline_vs_baseline_cached": bb_cached,
                    }
                }),
                **({} if screen_out is None else {"screen": screen_out}),
                **({} if serve is None else
                   {"serve": {**serve, "baseline_ref_from": ref_from}}),
            },
        )

    if none_qualified:
        summary = full_summary()
        summary["rounds_skipped"] = "no candidate arm qualified"
        save(summary)
        n_rej = sum(arm_info[a]["status"] == "rejected" for a in requested)
        hotab(f"no candidate arm qualified ({n_rej} rejected, {len(requested) - n_rej} excluded"
              f" of {len(requested)}): no rounds run; results {job.out}")
        return 1
    if screen_out is not None:
        save()  # the screen's results, before the main rounds
    main_rounds = job.rounds
    if screen and len(active) < 2:
        hotab("screen: no candidate arm left; the main rounds are skipped")
        main_rounds = 0
    for rnd in range(main_rounds):
        order = alive[:]
        order_rng.shuffle(order)
        hotab(f"round {rnd} order {order}")
        for name in order:
            rounds.append(timed_round(rnd, f"round={rnd} arm={name}", name))
            first_result.setdefault(name, time.perf_counter() - t_start)
        if sequential and rnd + 1 >= job.min_rounds:
            dec = util.sequential_decision(
                rounds, alive, sequential["primary"], sequential["alpha_look"],
                job.resolution, eliminate=job.eliminate,
            )
            looks.append({"round": rnd, "alive": alive[:], "best": dec["best"],
                          "eliminate": dec["eliminate"], "decided": dec["decided"],
                          "arms": dec["arms"]})
            for a, st_a in dec["arms"].items():
                ci = st_a["ci"]
                hotab(f"look {len(looks)} round={rnd} {a}: {st_a['verdict']}",
                      "" if ci is None else
                      f"rel {100 * st_a['rel_diff_mean']:+.2f}% "
                      f"CI({1 - dec['alpha']:.4f}) [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}]%"
                      f" n={st_a['n']}")
            for a in dec["eliminate"]:
                st_a = dec["arms"][a]
                eliminated[a] = {"round": rnd, "n": st_a["n"], "ci": st_a["ci"],
                                 "rel_diff_mean": st_a["rel_diff_mean"], "alpha": dec["alpha"]}
                arm_info[a]["eliminated_at_round"] = rnd
                arm_info[a]["eliminated_ci"] = st_a["ci"]
                alive.remove(a)
                hotab(f"ELIMINATED {a} after round {rnd}")
            if job.stop_when_decided and dec["decided"]:
                stopped_at = rnd
                hotab(f"STOP after round {rnd}: every surviving arm is decided on "
                      f"{sequential['primary']}")
                break
        save()

    summary = full_summary()
    save(summary)
    print_hip_resources(arm_info, active)
    print_table(summary, rounds, swaps, active, eliminated)
    # Report thermal/telemetry range and within-job + cross-job baseline drift.
    tel = summary.get("telemetry")
    if tel:
        parts = []
        for k, label, unit in (
            ("gpu_temp_c", "gpu_temp", "C"),
            ("cpu_temp_c", "cpu_temp", "C"),
            ("gpu_sclk_mhz", "sclk", "MHz"),
            ("gpu_power_w", "power", "W"),
        ):
            if k in tel:
                t = tel[k]
                parts.append(f"{label}={t['min']:.1f}..{t['max']:.1f}{unit} (med {t['median']:.1f})")
        if parts:
            hotab("telemetry:", " ".join(parts))
    drift = summary.get("baseline_drift")
    if drift and drift.get("skipped"):
        hotab(f"baseline_drift: skipped ({drift['skipped']})")
    elif drift and drift.get("drifted"):
        for m in drift["drifted"]:
            dm = drift["metrics"][m]
            hotab(f"DRIFT WARNING baseline {m} slowed by {100 * dm['slowdown']:+.2f}% "
                  f"(early med {dm['early_median']:.4f} -> late med {dm['late_median']:.4f}, "
                  f"n={dm['n']})")
    # Track cross-job baseline drift on persistent --serve sessions.
    bhist = getattr(session, "baseline_history", None)
    if isinstance(bhist, dict) and summary["arms"].get("baseline"):
        jid = (serve or {}).get("job")
        for m, st in summary["arms"]["baseline"].items():
            med = st.get("median")
            if med is None or not med:
                continue
            prev = bhist.get(m)
            if prev is not None:
                prev_jid, prev_med = prev
                try:
                    d_sign = util.metric_direction(m)
                except ValueError:
                    continue
                slowdown = -d_sign * ((med - prev_med) / prev_med)
                if slowdown > 0.02:
                    hotab(f"SERVER DRIFT WARNING baseline {m} slowed by {100 * slowdown:+.2f}% "
                          f"since job {prev_jid} ({prev_med:.4f} -> {med:.4f})")
            else:
                bhist[m] = (jid, med)
    # Per-arm host memory summary.
    for a in active:
        mem = arm_info.get(a, {}).get("memory")
        if mem and mem.get("peak_rss_bytes") is not None:
            avail_s = (f" min_avail={mem['min_host_avail_bytes'] / 2**30:.1f} GiB"
                       if mem.get("min_host_avail_bytes") is not None else "")
            hwm_s = (f" hwm={mem['peak_hwm_bytes'] / 2**30:.2f} GiB"
                     if mem.get("peak_hwm_bytes") is not None else "")
            hotab(f"memory arm={a} peak_rss={mem['peak_rss_bytes'] / 2**30:.2f} GiB{hwm_s}{avail_s}")
    if sequential:
        q = summary["sequential"]
        hotab(f"sequential: {q['n_looks']} looks (after rounds {job.min_rounds - 1}.."
              f"{q['rounds_run'] - 1} of max {job.rounds - 1}), decisions at per-look alpha "
              f"{q['alpha_look']:.4g} (0.05 / {q['planned_looks']} planned looks"
              f"{', the screen one of them' if q.get('screen_looks') else ''}); "
              f"{'stopped early' if stopped_at is not None and stopped_at + 1 < job.rounds else 'ran to --rounds'}"
              f"; eliminated {json.dumps({a: e['round'] for a, e in eliminated.items()})};"
              f" {q['arm_rounds_run']} of {q['arm_rounds_full']} arm-rounds run"
              + ("" if q["est_full_rounds_s"] is None else
                 f" (~{q['mean_arm_round_s']:.1f} s each, full rounds ~{q['est_full_rounds_s']:.0f} s)"))
        hotab("sequential: the CIs above are plain 95 % over the rounds each arm ran;"
              " eliminate/stop verdicts are sequential, Bonferroni-corrected over looks")
    if len(swaps) > 1:
        # Each swap ends with empty_cache, so free memory after one swap and
        # after the next should match; a drift is memory the runtime keeps.
        d = swaps[-1]["gpu_mem_after"]["free"] - swaps[0]["gpu_mem_after"]["free"]
        hotab(f"device free memory after swap 1 vs swap {len(swaps)}: {d / 2**20:+.0f} MiB "
              f"({d / 2**20 / (len(swaps) - 1):+.1f} MiB per swap)")
    hotab(f"total_s={time.perf_counter() - t_start:.1f}")
    hotab(f"engine_build_s={build_s:.1f}", "time_to_first_result_s",
          json.dumps({k: round(v, 1) for k, v in first_result.items()}))
    hotab(f"results {job.out}")
    return 1 if failed else 0


def _hip_arm_resources(job: util.Job, name: str, params: dict | None) -> dict | None:
    """Per-kernel AMDHSA resource diff for a `.hip` arm (from job.hip as
    resolved on the host, or raw notes from `<lib>.so.json` for direct
    `hip_op.py:lib=...` arms)."""
    rec = (job.hip or {}).get(name)
    if rec and rec.get("resources"):
        return rec["resources"]
    lib = (params or {}).get("lib") if isinstance(params, dict) else None
    if not lib:
        return None
    meta_path = Path(str(lib)).with_suffix(".so.json")
    try:
        meta = json.loads(meta_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    kernels = meta.get("kernels")
    if not isinstance(kernels, list):
        return None
    return {
        "reference": "none",
        "kernels": kernels,
        "diff": hip_notes.diff_kernels(None, kernels),
    }


def print_hip_resources(arm_info: dict[str, dict], active: list[str]) -> None:
    """Print per-kernel AMDHSA resource diffs for `.hip` arms (raw numbers)."""
    rows = [(a, arm_info[a]["hip_resources"]) for a in active
            if a in arm_info and arm_info[a].get("hip_resources")]
    if not rows:
        return
    print("\nHIP kernel resources (raw AMDHSA notes)")
    for a, res in rows:
        lines = hip_notes.format_diff_lines(res["diff"], reference=res.get("reference"))
        print(f"  {a}: {lines[0]}")
        for line in lines[1:]:
            print(f"  {line}")


def print_table(summary: dict, rounds: list, swaps: list, active: list[str],
                eliminated: dict | None = None) -> None:
    eliminated = eliminated or {}
    w = max([24, *(len(a) for a in active)])
    metrics = list(dict.fromkeys(m for r in rounds for m in r["metrics"]))
    swap_med = {
        a: statistics.median(
            s["swap_s"] for s in swaps if s["arm"] == a and isinstance(s["round"], int)
        )
        for a in active
        if any(s["arm"] == a and isinstance(s["round"], int) for s in swaps)
    }
    for m in metrics:
        print(f"\n{m}")
        print(f"  {'arm':<{w}} {'median':>12} {'rel vs base':>12} {'95% CI (t)':>22} {'swap_s':>8}")
        for a in active:
            st = summary["arms"].get(a, {}).get(m)
            if not st or st["median"] is None:
                continue
            p = summary["paired"].get(a, {}).get(m)
            rel = ci = ""
            if p and p["rel_diff_mean"] is not None:
                rel = f"{100 * p['rel_diff_mean']:+.2f}%"
                if p["ci95_t"]:
                    lo, hi = p["ci95_t"]
                    ci = f"[{100 * lo:+.2f}, {100 * hi:+.2f}]%"
            sw = swap_med.get(a)
            print(f"  {a:<{w}} {st['median']:>12.4f} {rel:>12} {ci:>22} "
                  f"{'' if sw is None or math.isnan(sw) else f'{sw:.2f}':>8}"
                  + (f"  eliminated after round {eliminated[a]['round']} (n={st['n']})"
                     if a in eliminated else ""))


# -- persistent engine: --serve / --submit ------------------------------------


class Shutdown(BaseException):
    """A second SIGTERM: leave the current job now."""


class _Tee:
    """stdout, copied to a job log."""

    def __init__(self, out, log):
        self.out, self.log = out, log

    def write(self, s: str) -> int:
        self.out.write(s)
        self.log.write(s)
        return len(s)

    def flush(self) -> None:
        self.out.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.out, name)


class Server:
    """server.json of a --serve process: pid, recipe, limits, state, and a
    heartbeat that a thread rewrites every util.HEARTBEAT_S seconds (a
    round can take minutes, the heartbeat shows the process is alive
    meanwhile). `stop` holds the reason once a stop was asked for."""

    def __init__(self, spool: util.Spool, recipe: str, idle_exit: float):
        self.spool = spool
        now = time.time()
        self.info = {"pid": os.getpid(), "host": socket.gethostname(), "root": str(ROOT),
                     "recipe": recipe, "idle_exit_s": idle_exit, "started": now,
                     "heartbeat": now, "state": "starting", "job": None, "limits": None,
                     "jobs_run": 0}
        self.stop: str | None = None
        self._lock = threading.Lock()
        self._done = threading.Event()
        self.update()
        self._thread = threading.Thread(target=self._beat, name="hot_ab-heartbeat", daemon=True)
        self._thread.start()

    def update(self, **kw) -> None:
        with self._lock:
            self.info.update(kw)
            self.info["heartbeat"] = time.time()
            self.spool.write_server(self.info)

    def _beat(self) -> None:
        while not self._done.wait(util.HEARTBEAT_S):
            try:
                self.update()
            except OSError:
                pass

    def close(self, reason: str) -> None:
        self._done.set()
        self._thread.join()
        self.update(state="stopped", job=None, stopped=time.time(), reason=reason)


def run_spooled(session: Session, spool: util.Spool, server: Server, path: Path) -> bool:
    """Claim and run one queued job, then restore the baseline. The job's
    output goes to stdout and jobs/<id>/log, its outcome to jobs/<id>/status.
    Returns False when the engine is unusable afterwards."""
    try:
        jid, jdir = spool.claim(path)
    except FileNotFoundError:
        return True  # withdrawn by its submitter
    server.update(state="running", job=jid)
    spool.write_status(jid, "running")
    state, code, reason = "failed", 1, None
    usable = True
    log_path = jdir / "log"
    try:
        with open(log_path, "a", buffering=1) as log, \
                contextlib.redirect_stdout(_Tee(sys.stdout, log)):
            spool.own(log_path)
            t0 = time.perf_counter()
            hotab(f"job {jid} start")
            recompile = False
            try:
                rec = json.loads((jdir / "job.json").read_text())
                job = util.Job.from_dict(rec.get("job")).with_paths(
                    lambda p: util.repo_path(p, ROOT))
                recompile = job.recompile
                job = resolve_hip(job, "lookup")
                plan = make_plan(job)
                info = {"job": jid, "spool": str(spool.root), "submitted": rec.get("submitted"),
                        "submit_root": rec.get("root")}
                settings = job_settings(session, job, plan, serve=info)
                hotab("settings", json.dumps(settings))
                errs = util.limit_errors(job, plan, session.limits())
                if errs:
                    raise SystemExit("the job exceeds the server's limits: " + "; ".join(errs))
                code = run_job(session, job, plan, settings, t_start=t0, serve=info)
                state = "done"
            except SystemExit as e:
                code = 1 if isinstance(e.code, str) else (e.code or 0)
                reason = e.code if isinstance(e.code, str) else f"exit {code}"
                print(f"error: {reason}", flush=True)
            except Exception as e:
                traceback.print_exc(file=sys.stdout)
                reason = f"{type(e).__name__}: {e}"
            try:
                res = session.reset(recompile)
                hotab(f"job {jid} restore swap_s={res['swap_s']:.2f}",
                      f"graphs_of={res['graphs_of']} purged={json.dumps(res.get('purged'))}")
            except Exception as e:
                traceback.print_exc(file=sys.stdout)
                usable = False
                hotab(f"job {jid} restore failed ({type(e).__name__}: {e}): the server stops")
                if state != "done":
                    reason = f"{reason}; restore failed: {e}"
            hotab(f"job {jid} {state} exit={code} in {time.perf_counter() - t0:.1f} s")
    except BaseException as e:
        spool.write_status(jid, "failed", 1, f"server stopped during the job ({e!r})")
        raise
    spool.write_status(jid, state, code, reason)
    server.update(state="idle", job=None, jobs_run=server.info["jobs_run"] + 1)
    return usable


def serve_loop(session: Session, spool: util.Spool, server: Server,
               idle_exit: float) -> tuple[str, int]:
    """Run queued jobs in name order until a stop; (reason, exit code)."""
    last = time.time()
    while True:
        if server.stop:
            return server.stop, 0
        if spool.stop_file.exists():
            spool.stop_file.unlink(missing_ok=True)
            return "stop requested (--submit --stop)", 0
        pending = spool.pending()
        if not pending:
            if idle_exit and time.time() - last > idle_exit:
                return f"no job for {idle_exit:.0f} s (--idle-exit)", 0
            time.sleep(POLL_S)
            continue
        if not run_spooled(session, spool, server, pending[0]):
            return "the engine is unusable: the restore after a job failed", 1
        last = time.time()


def serve(args, ap) -> int:
    given = ["--" + d.replace("_", "-") for d in JOB_DESTS
             if getattr(args, d) != ap.get_default(d)]
    if given:
        ap.error(f"{', '.join(given)}: per-run settings; give them to --submit "
                 "(--serve takes the engine flags)")
    if args.recipe is None:
        ap.error("--serve needs --recipe")
    if args.stop:
        ap.error("--stop goes with --submit")
    spool = util.Spool(util.repo_path(args.serve, ROOT))
    if spool.alive()[0]:
        info = spool.server() or {}
        raise SystemExit(f"{spool.root}: a server already runs on this spool (pid "
                         f"{info.get('pid')} on {info.get('host')}, {info.get('recipe')})")
    spool.reap_stale()
    spool.create()
    spool.stop_file.unlink(missing_ok=True)  # a stop meant for an earlier server
    for jid in spool.orphaned():
        spool.write_status(jid, "failed", 1, "the server died during the job")
    server = Server(spool, args.recipe, args.idle_exit)

    def on_term(signum, frame):
        if server.stop:
            raise Shutdown(f"signal {signum} twice")
        server.stop = f"signal {signum}"
        print(f"HOTAB serve: signal {signum}, stopping after the current job "
              "(again to stop now)", flush=True)

    old = signal.signal(signal.SIGTERM, on_term)
    reason, code = "error", 1
    try:
        session = Session(args.recipe, args.gpu_util, args.max_model_len,
                          args.language_model_only, args.prefix_caching)
        session.start()
        server.update(state="idle", limits=session.limits(), engine_build_s=session.build_s)
        hotab(f"serve {spool.root}: ready, limits {json.dumps(session.limits())}")
        reason, code = serve_loop(session, spool, server, args.idle_exit)
        return code
    except BaseException as e:
        reason = f"{type(e).__name__}: {e}"
        raise
    finally:
        signal.signal(signal.SIGTERM, old)
        server.close(reason)
        hotab(f"serve {spool.root}: stopped ({reason})")


def _print_from(path: Path, pos: int, final: bool = False) -> int:
    """Print what `path` holds past byte `pos` (whole lines unless final);
    the new position."""
    try:
        with open(path, "rb") as f:
            f.seek(pos)
            data = f.read()
    except FileNotFoundError:
        return pos
    if not final:
        data = data[: data.rfind(b"\n") + 1]
    if data:
        sys.stdout.write(data.decode("utf-8", "replace"))
        sys.stdout.flush()
    return pos + len(data)


def follow(spool: util.Spool, jid: str) -> int:
    """Print a job's log until its status is final; its exit code
    (NO_SERVER when the server goes away first)."""
    log = spool.job_dir(jid) / "log"
    queued = spool.queue / f"{jid}.json"
    pos = 0
    try:
        while True:
            st = spool.read_status(jid)
            final = bool(st and st["state"] in util.FINAL_STATES)
            pos = _print_from(log, pos, final)  # the log is complete once final
            if final:
                if st["state"] == "failed":
                    print(f"job {jid} failed: {st['reason']}", file=sys.stderr)
                return 1 if st["code"] is None else st["code"]
            alive, why = spool.alive()
            if not alive:
                st = spool.read_status(jid)
                if st and st["state"] in util.FINAL_STATES:
                    continue
                spool.reap_stale()
                if queued.exists():
                    queued.unlink(missing_ok=True)
                    print(f"{why}; job {jid} withdrawn from the queue", file=sys.stderr)
                else:
                    print(f"{why}; job {jid} did not finish (log {log})", file=sys.stderr)
                return NO_SERVER
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        if queued.exists():
            queued.unlink(missing_ok=True)
            print(f"\njob {jid} withdrawn from the queue", file=sys.stderr)
        else:
            print(f"\njob {jid} keeps running on the server (log {log})", file=sys.stderr)
        return 130


def submit_stop(spool: util.Spool) -> int:
    alive, why = spool.alive()
    if not alive:
        print(why, file=sys.stderr)
        return NO_SERVER
    info = spool.server() or {}
    spool.write(spool.stop_file, "")
    print(f"stop requested: the server ({info.get('recipe')}, pid {info.get('pid')}) ends "
          "after its current job" + (f" ({info['job']})" if info.get("job") else ""), flush=True)
    try:
        while spool.alive()[0]:
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        return 130
    # server.json says "stopped" once the job loop has ended; the engine then
    # shuts down, and the process (its container) exits a few seconds later.
    print("server stopped: no more jobs; the engine is shutting down", flush=True)
    return 0


def submit(args, ap) -> int:
    engine = [f for d, f in ENGINE_FLAGS.items() if getattr(args, d) not in (None, False)]
    if engine:
        ap.error(f"{', '.join(engine)}: engine settings, fixed when the server starts; "
                 "give them to --serve")
    spool = util.Spool(util.repo_path(args.submit, ROOT))
    if args.stop:
        spool.reap_stale()
        return submit_stop(spool)
    if not args.out:
        ap.error("--submit needs --out")
    job = job_from_args(args).with_paths(lambda p: util.repo_path(p, ROOT))
    try:
        job.validate()
        hip = bool(util.hip_arms(job, ROOT))
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if hip:
        # Build the .hip arms here, on the host (the engine side has no HIP
        # compiler), once a server is there to run them; lib= names the
        # library as the server sees the checkout.
        alive, why = spool.alive()
        if not alive:
            spool.reap_stale()
            print(why, file=sys.stderr)
            return NO_SERVER
        job = resolve_hip(job, "build", lib_root=(spool.server() or {}).get("root"))
    try:
        plan = util.plan_job(job)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    alive, why = spool.alive()
    if not alive:
        spool.reap_stale()
        print(why, file=sys.stderr)
        return NO_SERVER
    info = spool.server() or {}
    errs = util.limit_errors(job, plan, info.get("limits") or {})
    if errs:
        raise SystemExit("the job exceeds the server's limits: " + "; ".join(errs))
    rel = job.with_paths(lambda p: util.repo_relative(p, ROOT))
    if info.get("root") != str(ROOT) and Path(rel.out).is_absolute():
        raise SystemExit(f"--out {rel.out}: outside the checkout, which the server sees at "
                         f"{info.get('root')}; give a path inside the checkout")
    ahead = len(spool.pending())
    jid = spool.submit(rel, root=str(ROOT))
    print(f"job {jid} queued on {spool.root} (server {info.get('recipe')}, "
          f"{info.get('state')}; {ahead} job(s) ahead)", flush=True)
    return follow(spool, jid)


def main(argv: list[str] | None = None) -> int:
    try:
        faulthandler.register(signal.SIGUSR2, file=sys.stderr, all_threads=True)
    except (AttributeError, RuntimeError, ValueError):
        pass
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.serve and args.submit:
        ap.error("--serve and --submit exclude each other")
    if args.submit:
        return submit(args, ap)
    if args.serve:
        return serve(args, ap)
    missing = [f for f, v in (("--recipe", args.recipe), ("--out", args.out)) if v is None]
    if missing:
        ap.error(f"the following arguments are required: {', '.join(missing)}")
    if args.stop:
        ap.error("--stop goes with --submit")

    job = resolve_hip(job_from_args(args), "lookup")
    plan = make_plan(job)
    if job.uses_prefix_cache and not args.prefix_caching:
        ap.error("--append-tokens / --cached-decode require --prefix-caching")
    session = Session(args.recipe, args.gpu_util, args.max_model_len,
                      args.language_model_only, args.prefix_caching)
    settings = job_settings(session, job, plan)
    hotab("settings", json.dumps(settings))
    session.start()
    errs = util.limit_errors(job, plan, session.limits())
    if errs:
        raise SystemExit("the job exceeds the engine's limits: " + "; ".join(errs))
    return run_job(session, job, plan, settings)


if __name__ == "__main__":
    sys.exit(main())
