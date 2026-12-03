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
--allow-divergence. Each round re-checks one prompt.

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
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hot_ab_util as util  # noqa: E402
from text_prompts import TextPrompts  # noqa: E402

# Decode steps of slack for requests that must outlive the timed one
# (profile_model.py).
HOLD_MARGIN_STEPS = 16
# Baseline top-1 / top-2 log-probability gap below which a divergence is
# reported as a near-tie.
TIE_GAP = 0.1
EXTENSION = "hot_swap_ext.StrixHotSwap"


def hold_tokens(lens: list[int], steps: int, budget: int, per_step: int) -> int:
    """max_tokens keeping a batch member decoding through the timed window
    (profile_model.py's hold_tokens)."""
    chunk = budget - len(lens) * per_step
    if chunk <= 0:
        raise ValueError(f"max_num_batched_tokens {budget} leaves no prefill chunk")
    prefill_steps = sum(-(-n // chunk) for n in lens)
    return 1 + per_step * (steps + prefill_steps + HOLD_MARGIN_STEPS)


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
SEQ_ALPHA = 0.05


def parse_arms(
    specs: list[str], sweeps: list[str] | None = None, max_arms: int = 24
) -> tuple[dict[str, str | None], dict[str, dict]]:
    """(arms, params) from --arm and --sweep (hot_ab_util.build_arms)."""
    try:
        return util.build_arms(specs, sweeps or [], max_arms)
    except ValueError as e:
        raise SystemExit(str(e)) from None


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--recipe", required=True, help="recipe[:ENV=VAL,...] (KV=, NO_SPEC=1 too)")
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
    ap.add_argument("--primary", help="metric of the sequential decisions "
                    "(default: the first decode_tok_s_*)")
    ap.add_argument("--resolution", type=float, default=0.005,
                    help="relative half-width that counts as decided (default 0.5 %%)")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--depths", default="2048,8192")
    ap.add_argument("--batches", default="1,4")
    ap.add_argument("--decode-steps", type=int, default=128)
    ap.add_argument("--text-file", help="UTF-8 corpus for the prompts (else random tokens)")
    ap.add_argument("--out", required=True)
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
    args = ap.parse_args()

    arms, arm_params = parse_arms(args.arm or ["baseline"], args.sweep, args.max_arms)
    for name in args.no_recapture:
        if name not in arms or name == "baseline":
            raise SystemExit(f"--no-recapture {name}: not a candidate arm")
    depths, batches = ints(args.depths), ints(args.batches)
    sequential = None
    if args.eliminate or args.stop_when_decided:
        primary = args.primary or util.default_primary(depths, batches)
        try:
            util.metric_direction(primary)
            alpha_look = util.look_alpha(SEQ_ALPHA, args.rounds, args.min_rounds)
        except ValueError as e:
            raise SystemExit(f"--primary/--min-rounds: {e}") from None
        if args.min_rounds < 2:
            raise SystemExit("--min-rounds must be >= 2 (no interval from one round)")
        sequential = {
            "primary": primary,
            "direction": util.metric_direction(primary),
            "eliminate": args.eliminate,
            "stop_when_decided": args.stop_when_decided,
            "min_rounds": args.min_rounds,
            "max_rounds": args.rounds,
            "planned_looks": args.rounds - args.min_rounds + 1,
            "alpha": SEQ_ALPHA,
            "alpha_look": alpha_look,
            "resolution": args.resolution,
        }

    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise SystemExit("set VLLM_ENABLE_V1_MULTIPROCESSING=0: the swap runs in-process")
    if os.environ.get("STRIX_HOT_CANDIDATE"):
        raise SystemExit("unset STRIX_HOT_CANDIDATE: it would patch the engine at startup")
    kwargs, env = util.recipe_llm_kwargs(args.recipe)
    ignored = util.recipe_ignored_flags(args.recipe)
    # STRIX_* are read when the plugin registers: before vllm is imported.
    os.environ.update(env)
    if args.gpu_util is not None:
        kwargs["gpu_memory_utilization"] = args.gpu_util
    if args.max_model_len is not None:
        kwargs["max_model_len"] = args.max_model_len
    if args.language_model_only:
        kwargs["language_model_only"] = True
    kwargs.update(
        worker_extension_cls=EXTENSION, enable_prefix_caching=False, disable_log_stats=False
    )
    max_seqs = kwargs.get("max_num_seqs")
    check_bs = 4 if max_seqs is None else min(4, max_seqs)
    if max_seqs is not None and max(batches) > max_seqs:
        raise SystemExit(f"--batches {args.batches}: the recipe's max_num_seqs is {max_seqs}")
    settings = {
        "recipe": args.recipe,
        "llm_kwargs": kwargs,
        "recipe_env": env,
        "ignored_flags": ignored,
        "arms": arms,
        "arm_params": arm_params,
        "rounds": args.rounds,
        "depths": depths,
        "batches": batches,
        "decode_steps": args.decode_steps,
        "text_file": args.text_file,
        "recompile": args.recompile,
        "no_recapture": args.no_recapture,
        "allow_divergence": args.allow_divergence,
        "seed": args.seed,
        "check": {"depth": args.check_depth, "prompts": args.check_prompts,
                  "batch": check_bs, "tokens": args.check_tokens},
        "sequential": sequential,
    }
    hotab("settings", json.dumps(settings))

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t_start = time.perf_counter()
    llm = LLM(**kwargs)
    build_s = time.perf_counter() - t_start
    hotab(f"engine built in {build_s:.1f} s")
    vinfo = versions()
    cfg = llm.llm_engine.vllm_config
    spec = cfg.speculative_config
    per_step = 1 + ((spec.num_speculative_tokens or 0) if spec else 0)
    budget = cfg.scheduler_config.max_num_batched_tokens
    max_len = cfg.model_config.max_model_len

    def hold_for(bs: int, depth: int) -> int | None:
        if bs == 1:
            return None
        h = hold_tokens([depth] * bs, args.decode_steps, budget, per_step)
        if depth + h > max_len:
            raise SystemExit(
                f"batch {bs} at {depth}: {depth + h} tokens > max_model_len {max_len}"
            )
        return h

    for bs in batches:
        for d in depths:
            hold_for(bs, d)
    if sequential and sequential["primary"] not in util.metric_names(depths, batches, bool(spec)):
        raise SystemExit(f"--primary {sequential['primary']}: not a metric of this workload "
                         f"({', '.join(util.metric_names(depths, batches, bool(spec)))})")

    # Fixed prompts: built once, the same for every arm and round.
    tok = llm.get_tokenizer()
    rng = random.Random(args.seed)
    text = TextPrompts(tok, args.text_file, seed=args.seed) if args.text_file else None
    vocab_hi = min(150000, len(tok))

    def make(n: int, depth: int) -> list[list[int]]:
        if text is not None:
            return text.batch(n, depth)
        return [[rng.randrange(1000, vocab_hi) for _ in range(depth)] for _ in range(n)]

    prefill_p = {d: make(1, d)[0] for d in depths}
    decode_p = {(bs, d): make(bs, d) for bs in batches for d in depths}
    check_single = make(args.check_prompts, args.check_depth)
    check_batch = make(check_bs, args.check_depth)

    def sp(n: int, **kw) -> SamplingParams:
        return SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True, **kw)

    def gen(prompts: list[list[int]], sps):
        t0 = time.perf_counter()
        outs = llm.generate(
            [TokensPrompt(prompt_token_ids=p) for p in prompts], sps, use_tqdm=False
        )
        return outs, time.perf_counter() - t0

    def spec_counts() -> tuple[float, float]:
        drafts = accepted = 0.0
        for m in llm.get_metrics():
            if m.name == "vllm:spec_decode_num_drafts":
                drafts += getattr(m, "value", 0.0)
            elif m.name == "vllm:spec_decode_num_accepted_tokens":
                accepted += getattr(m, "value", 0.0)
        return drafts, accepted

    def workload(label: str, timed: bool = True) -> tuple[dict, list[str]]:
        metrics: dict[str, float] = {}
        invalid: list[str] = []
        for d in depths:
            outs, wall = gen([prefill_p[d]], sp(1))
            m = outs[0].metrics
            metrics[f"prefill_s_{d}"] = m.first_token_ts - m.scheduled_ts
            metrics[f"prefill_wall_s_{d}"] = wall
            if timed:
                hotab(label, f"prefill_s_{d}={metrics[f'prefill_s_{d}']:.4f}")
            for bs in batches:
                batch = decode_p[(bs, d)]
                h = hold_for(bs, d)
                sps = [sp(1 + args.decode_steps)] if h is None else (
                    [sp(h) for _ in batch[1:]] + [sp(1 + args.decode_steps)]
                )
                d0, a0 = spec_counts() if spec else (0.0, 0.0)
                outs, wall = gen(batch, sps)
                o = outs[-1]
                n_out = len(o.outputs[0].token_ids)
                key = f"b{bs}_ctx{d}"
                ok = n_out == 1 + args.decode_steps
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
        return metrics, invalid

    def short_pass() -> None:
        """Untimed: every batch size at the shallowest depth, a few tokens
        (Triton variants compile on first eager use)."""
        for bs in batches:
            gen(decode_p[(bs, depths[0])], sp(4))

    def check(full: bool) -> list[dict]:
        csp = sp(args.check_tokens, logprobs=2)
        recs = [record(gen([p], csp)[0][0]) for p in (check_single if full else check_single[:1])]
        if full:
            recs += [record(o) for o in gen(check_batch, csp)[0]]
        return recs

    core = llm.llm_engine.engine_core.engine_core  # InprocClient -> EngineCore

    def drain() -> None:
        if llm.llm_engine.has_unfinished_requests():
            raise RuntimeError("drain: the engine still has unfinished requests")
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

    swaps: list[dict] = []

    def rpc(method: str, *a, **kw) -> dict:
        drain()
        return llm.collective_rpc(method, args=a, kwargs=kw)[0]

    def switch(name: str, rnd) -> dict:
        if arms[name] is None:
            res = rpc("strix_restore", recapture=True, recompile=args.recompile)
        else:
            kw = {"params": arm_params[name]} if name in arm_params else {}
            res = rpc("strix_swap", arms[name], recompile=args.recompile,
                      recapture=name not in args.no_recapture, **kw)
        res = {"round": rnd, "arm": name, **res}
        swaps.append(res)
        hotab(f"swap round={rnd} arm={name} mode={res['mode']} swap_s={res['swap_s']:.2f}",
              f"release_s={res['release_s']:.2f} capture_s={res['capture_s']:.2f}",
              f"graph_MiB={res['graph_bytes'] / 2**20:.0f} capture_calls={res['capture_calls']}",
              f"descs={res['num_capture_descs']} graphs_of={res['graphs_of']}",
              f"free_GiB={res['gpu_mem_after']['free'] / 2**30:.2f}")
        return res

    def state() -> dict:
        drain()
        return llm.collective_rpc("strix_state")[0]

    st0 = state()
    hotab("state", json.dumps(st0))

    # Untimed warmup of the whole workload on the startup graphs.
    t0 = time.perf_counter()
    workload("warmup", timed=False)
    hotab(f"warmup pass {time.perf_counter() - t0:.1f} s")

    # Baseline reference after a recapture, then baseline vs itself after a
    # second restore + recapture.
    switch("baseline", "ref")
    ref = check(True)
    switch("baseline", "ref2")
    bb = compare(ref, check(True))
    hotab("baseline_vs_baseline", describe(bb))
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
        info: dict = {"path": path, "recapture": name not in args.no_recapture}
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
        if qres.get("eager_only"):
            # EAGER_ONLY candidates skip the capture check: their counted
            # functions must have run in the eager passes just made.
            calls = sum(cn["total"] for cn in state()["counters"])
            info["eager_calls"] = calls
            if calls == 0:
                info["status"] = "rejected"
                info["error"] = "eager-only candidate: patched function never ran"
                hotab(f"REJECTED {name}: {info['error']}")
                failed = True
                continue
        info["correctness"] = c
        info["status"] = c["status"]
        hotab(f"correctness {name}: {describe(c)}")
        if c["status"] == "diverged" and not args.allow_divergence:
            hotab(f"EXCLUDED {name}: token ids diverge from the baseline "
                  "(--allow-divergence benchmarks it anyway)")
            failed = True
            continue
        active.append(name)

    hotab(f"qualification: {len(active) - 1} of {len(arms) - 1} candidate arms benchmarked")
    for name, info in arm_info.items():
        if name == "baseline":
            continue
        _, info["verdict"] = util.qualify_verdict(info, args.allow_divergence)
        hotab(f"  {name}: {info['verdict']}")

    rounds: list[dict] = []
    first_result: dict[str, float] = {}
    order_rng = random.Random(args.seed)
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
            args.out, settings, vinfo.get("image"), arm_info, rounds, summary,
            extra={
                "versions": vinfo,
                "engine_build_s": build_s,
                "time_to_first_result_s": first_result,
                "baseline_vs_baseline": bb,
                "swaps": swaps,
                "startup_state": st0,
            },
        )

    for rnd in range(args.rounds):
        order = alive[:]
        order_rng.shuffle(order)
        hotab(f"round {rnd} order {order}")
        for name in order:
            t_arm = time.perf_counter()
            res = switch(name, rnd)
            short_pass()
            c = compare(ref[:1], check(False))
            before = state()["counters"]
            metrics, invalid = workload(f"round={rnd} arm={name}")
            after = state()["counters"]
            rounds.append({
                "round": rnd,
                "arm": name,
                "metrics": metrics,
                "invalid": invalid,
                "check": describe(c),
                "swap_s": res["swap_s"],
                "counters_before": before,
                "counters_after": after,
                "wall_s": time.perf_counter() - t_arm,
            })
            hotab(f"round={rnd} arm={name} check {describe(c)}"
                  + (f" INVALID {invalid}" if invalid else ""))
            first_result.setdefault(name, time.perf_counter() - t_start)
        if sequential and rnd + 1 >= args.min_rounds:
            dec = util.sequential_decision(
                rounds, alive, sequential["primary"], sequential["alpha_look"],
                args.resolution, eliminate=args.eliminate,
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
            if args.stop_when_decided and dec["decided"]:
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
        hotab(f"sequential: {q['n_looks']} looks (after rounds {args.min_rounds - 1}.."
              f"{q['rounds_run'] - 1} of max {args.rounds - 1}), decisions at per-look alpha "
              f"{q['alpha_look']:.4g} (0.05 / {q['planned_looks']} planned looks); "
              f"{'stopped early' if stopped_at is not None and stopped_at + 1 < args.rounds else 'ran to --rounds'}"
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
    hotab(f"results {args.out}")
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


if __name__ == "__main__":
    sys.exit(main())
