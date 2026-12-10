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
                "language_model_only": "--language-model-only"}
# Per run: refused by --serve.
JOB_DESTS = ("arm", "sweep", "max_arms", "eliminate", "stop_when_decided", "min_rounds",
             "primary", "resolution", "rounds", "depths", "batches", "decode_steps",
             "text_file", "out", "recompile", "no_recapture", "allow_divergence", "seed",
             "check_depth", "check_prompts", "check_tokens", "screen", "screen_steps",
             "screen_keep", "workload", "prefill_reps")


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
    s.add_argument("--prefill-reps", type=int, default=1, metavar="R",
                   help="time each prefill R times per round, record the median")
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
        screen_keep=args.screen_keep, workload=args.workload, prefill_reps=args.prefill_reps,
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
                 max_model_len: int | None = None, language_model_only: bool = False):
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
        kwargs.update(
            worker_extension_cls=EXTENSION, enable_prefix_caching=False, disable_log_stats=False
        )
        self.recipe, self.kwargs, self.env = recipe, kwargs, env
        self.max_seqs = kwargs.get("max_num_seqs")
        self.check_bs = 4 if self.max_seqs is None else min(4, self.max_seqs)
        self.llm = None
        # Correctness-check key -> (baseline reference, baseline vs itself, job id).
        self.refs: dict = {}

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

    def limits(self) -> dict:
        """What a job must fit in (util.limit_errors)."""
        return {
            "max_model_len": self.max_len,
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.budget,
            "spec_tokens": self.per_step - 1,
            "draft": bool(self.spec),
            "check_batch": self.check_bs,
        }

    def sp(self, n: int, **kw):
        return self._sampling_params(max_tokens=n, temperature=0.0, ignore_eos=True, **kw)

    def gen(self, prompts: list[list[int]], sps):
        t0 = time.perf_counter()
        outs = self.llm.generate(
            [self._tokens_prompt(prompt_token_ids=p) for p in prompts], sps, use_tqdm=False
        )
        return outs, time.perf_counter() - t0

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
        return self.rpc("strix_restore", recapture=True, recompile=recompile,
                        purge_helpers=True)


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
    # Keys of the newer options only when used: a default run's settings
    # keep their shape.
    if job.workload != "both":
        settings["workload"] = job.workload
    if job.prefill_reps != 1:
        settings["prefill_reps"] = job.prefill_reps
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

    def hold_for(bs: int, depth: int, steps: int | None = None) -> int | None:
        if bs == 1:
            return None
        h = hold_tokens([depth] * bs, job.decode_steps if steps is None else steps,
                        budget, per_step)
        if depth + h > max_len:
            raise SystemExit(
                f"batch {bs} at {depth}: {depth + h} tokens > max_model_len {max_len}"
            )
        return h

    if job.workload != "prefill":
        for bs in batches:
            for d in depths:
                hold_for(bs, d)
    names = util.metric_names(depths, batches, bool(spec), job.workload)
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

    prefill_p = {d: make(1, d)[0] for d in depths}
    decode_p = {(bs, d): make(bs, d) for bs in batches for d in depths}
    check_single = make(job.check_prompts, job.check_depth)
    check_batch = make(check_bs, job.check_depth)

    # What a round times: the main workload, or the screen's cell.
    main_wl = {"workload": job.workload, "depths": depths,
               "batches": [] if job.workload == "prefill" else batches,
               "decode_steps": job.decode_steps, "prefill_reps": job.prefill_reps}

    def workload(label: str, timed: bool = True, wl: dict | None = None
                 ) -> tuple[dict, list[str], dict]:
        """(metrics, invalid cells, prefill samples when repeated)."""
        wl = wl or main_wl
        steps, reps = wl["decode_steps"], wl["prefill_reps"]
        metrics: dict[str, float] = {}
        invalid: list[str] = []
        samples: dict[str, list[float]] = {}
        for d in wl["depths"]:
            if wl["workload"] != "decode":
                vals, walls = [], []
                for _ in range(reps):
                    outs, wall = gen([prefill_p[d]], sp(1))
                    m = outs[0].metrics
                    vals.append(m.first_token_ts - m.scheduled_ts)
                    walls.append(wall)
                metrics[f"prefill_s_{d}"] = statistics.median(vals)
                metrics[f"prefill_wall_s_{d}"] = statistics.median(walls)
                if reps > 1:
                    samples[f"prefill_s_{d}"] = vals
                    samples[f"prefill_wall_s_{d}"] = walls
                if timed:
                    hotab(label, f"prefill_s_{d}={metrics[f'prefill_s_{d}']:.4f}"
                          + (f" (median of {reps}: {min(vals):.4f}..{max(vals):.4f})"
                             if reps > 1 else ""))
            if wl["workload"] == "prefill":
                continue
            for bs in wl["batches"]:
                batch = decode_p[(bs, d)]
                h = hold_for(bs, d, steps)
                sps = [sp(1 + steps)] if h is None else (
                    [sp(h) for _ in batch[1:]] + [sp(1 + steps)]
                )
                d0, a0 = spec_counts() if spec else (0.0, 0.0)
                outs, wall = gen(batch, sps)
                o = outs[-1]
                n_out = len(o.outputs[0].token_ids)
                key = f"b{bs}_ctx{d}"
                ok = n_out == 1 + steps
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
                        metrics[f"accept_{key}"] = 1 + (a1 - a0) / (d1 - d0)
                if timed:
                    hotab(label, f"decode_{key}",
                          f"tok_s={metrics.get(f'decode_tok_s_{key}', float('nan')):.2f}",
                          f"ms={metrics.get(f'decode_ms_{key}', float('nan')):.3f}",
                          "" if ok else "INVALID")
        return metrics, invalid, samples

    def short_pass() -> None:
        """Untimed: every batch size at the shallowest depth, a few tokens
        (Triton variants compile on first eager use)."""
        for bs in batches:
            gen(decode_p[(bs, depths[0])], sp(4))

    def check(full: bool) -> list[dict]:
        csp = sp(job.check_tokens, logprobs=2)
        recs = [record(gen([p], csp)[0][0]) for p in (check_single if full else check_single[:1])]
        if full:
            recs += [record(o) for o in gen(check_batch, csp)[0]]
        return recs

    swaps: list[dict] = []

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
        compiled = (f" traced_calls={res.get('traced_calls')} compiled_of={res.get('compiled_of')}"
                    if res.get("compiled") else "")
        hotab(f"swap round={rnd} arm={name} mode={res['mode']} swap_s={res['swap_s']:.2f}",
              f"release_s={res['release_s']:.2f} capture_s={res['capture_s']:.2f}",
              f"graph_MiB={res['graph_bytes'] / 2**20:.0f} capture_calls={res['capture_calls']}"
              + compiled,
              f"descs={res['num_capture_descs']} graphs_of={res['graphs_of']}",
              f"free_GiB={res['gpu_mem_after']['free'] / 2**30:.2f}")
        return res

    st0 = state()
    hotab("state", json.dumps(st0))

    # Untimed warmup of the whole workload on the startup graphs.
    t0 = time.perf_counter()
    workload("warmup", timed=False)
    hotab(f"warmup pass {time.perf_counter() - t0:.1f} s")

    # Baseline reference after a recapture, then baseline vs itself after a
    # second restore + recapture. A later job of the same session with the
    # same check prompts reuses a bit-identical one (the engine is back on
    # the baseline after every job).
    ref_key = (json.dumps([check_single, check_batch]), job.check_tokens, job.recompile)
    cached = session.refs.get(ref_key)
    ref_from = None
    if cached is None:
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
        ref, bb, ref_from = cached
        hotab("baseline_vs_baseline", describe(bb), f"(reference of job {ref_from}, reused)")
    if bb["status"] != "identical":
        hotab("NOTE baseline is not bit-identical to itself after a recapture:"
              " compare candidates with that in mind")

    arm_info: dict[str, dict] = {
        "baseline": {"path": None, "status": "baseline", "correctness": bb}
    }
    active = ["baseline"]
    failed = False
    for name, path in arms.items():
        if path is None:
            continue
        info: dict = {"path": path, "recapture": name not in job.no_recapture}
        if name in arm_params:
            info["params"] = arm_params[name]
        arm_info[name] = info
        try:
            qres = switch(name, "qualify")
        except Exception as e:
            info["status"] = "rejected"
            info["error"] = str(e)
            hotab(f"REJECTED {name}: {e}")
            failed = True
            continue
        short_pass()
        c = compare(ref, check(True))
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
        info["correctness"] = c
        info["status"] = c["status"]
        hotab(f"correctness {name}: {describe(c)}")
        if c["status"] == "diverged" and not job.allow_divergence:
            hotab(f"EXCLUDED {name}: token ids diverge from the baseline "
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
    # Candidates asked for and none left: rounds of the baseline alone would
    # measure nothing (a baseline-only run, no candidate given, still runs).
    requested = [n for n, p in arms.items() if p is not None]
    none_qualified = bool(requested) and len(active) < 2

    def timed_round(rnd, label: str, name: str, wl: dict | None = None) -> dict:
        """Swap `name` in, re-check one prompt, time the workload: the
        round record."""
        t_arm = time.perf_counter()
        res = switch(name, rnd)
        short_pass()
        c = compare(ref[:1], check(False))
        before = state()["counters"]
        metrics, invalid, samples = workload(label, wl=wl)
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
    print_table(summary, rounds, swaps, active, eliminated)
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
                          args.language_model_only)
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
            print(why, file=sys.stderr)
            return NO_SERVER
        job = resolve_hip(job, "build", lib_root=(spool.server() or {}).get("root"))
    try:
        plan = util.plan_job(job)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    alive, why = spool.alive()
    if not alive:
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
    session = Session(args.recipe, args.gpu_util, args.max_model_len, args.language_model_only)
    settings = job_settings(session, job, plan)
    hotab("settings", json.dumps(settings))
    session.start()
    return run_job(session, job, plan, settings)


if __name__ == "__main__":
    sys.exit(main())
