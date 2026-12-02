# SPDX-License-Identifier: GPL-3.0-only
"""Pure-Python helpers of the in-process kernel A/B tool (hot_ab.py).

No torch or vllm: recipe to `vllm.LLM` arguments, paired statistics over
interleaved rounds, the results file, and a cross-session comparison.

    python3 bench/model/hot_ab_util.py sessions A1.json B1.json C1.json \
        [--in-process aa.json] [--json out.json]

`sessions` takes results files of separate engine starts that ran only the
baseline arm and shows how far the per-session medians of each metric are
apart, next to the interval of the in-process A/A comparison of one start.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import shlex
import statistics
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_spec  # noqa: E402

# Harness-only target overrides: not passed to the engine environment.
HARNESS_KEYS = ("KV", "NO_SPEC")
# --flag -> (vllm.LLM keyword, converter)
FLAGS = {
    "--kv-cache-dtype": ("kv_cache_dtype", str),
    "--gpu-memory-utilization": ("gpu_memory_utilization", float),
    "--max-model-len": ("max_model_len", int),
    "--max-num-batched-tokens": ("max_num_batched_tokens", int),
    "--max-num-seqs": ("max_num_seqs", int),
    "--speculative-config": ("speculative_config", json.loads),
}
# Student t, two-sided 95 %, df 1..30
T975 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)


def _parse_target(target: str) -> tuple[str, dict[str, str]]:
    name, _, env = target.partition(":")
    return name, dict(kv.split("=", 1) for kv in env.split(",") if kv)


def _as_env(env) -> dict[str, str]:
    if isinstance(env, list):
        env = dict(str(e).split("=", 1) if "=" in str(e) else (str(e), "") for e in env)
    return {str(k): "" if v is None else str(v) for k, v in (env or {}).items()}


def _service(path: Path) -> dict:
    return next(iter(yaml.safe_load(path.read_text())["services"].values()))


def _lookup_env(overrides: dict[str, str], base_env: dict | None) -> dict[str, str]:
    """Names compose interpolation sees: empty values count as unset."""
    base = os.environ if base_env is None else base_env
    return {k: v for k, v in {**base, **overrides}.items() if v != ""}


def _load(target: str) -> tuple[Path, dict, dict[str, str]]:
    """The recipe file, its service and the target's overrides."""
    name, overrides = _parse_target(target)
    path = recipe_spec.recipe_path(name)
    return path, _service(path), overrides


def _command(svc: dict, lookup: dict[str, str]) -> tuple[str, list[tuple[str, str | None]]]:
    cmd = svc.get("command") or []
    if isinstance(cmd, str):
        cmd = shlex.split(cmd)
    args = [recipe_spec.interpolate(str(c), lookup) for c in cmd]
    model = args[0] if args and not args[0].startswith("--") else ""
    flags: list[tuple[str, str | None]] = []
    i = 1 if model else 0
    while i < len(args):
        arg = args[i]
        i += 1
        if not arg.startswith("--"):
            continue
        if "=" in arg:
            flag, _, value = arg.partition("=")
            flags.append((flag, value))
        elif i < len(args) and not args[i].startswith("--"):
            flags.append((arg, args[i]))
            i += 1
        else:
            flags.append((arg, None))
    return model, flags


def _env(path: Path, svc: dict, lookup: dict[str, str], overrides: dict[str, str]) -> dict[str, str]:
    """The service environment over the one of the service it extends."""
    merged: dict[str, str] = {}
    ext = svc.get("extends")
    if ext:
        base = _service(path.parent / ext["file"]) if isinstance(ext, dict) else {}
        merged.update(_as_env(base.get("environment")))
    merged.update(_as_env(svc.get("environment")))
    env = {k: recipe_spec.interpolate(v, lookup) for k, v in merged.items()}
    env = {k: v for k, v in env.items() if v != ""}
    env.update({k: v for k, v in overrides.items() if k not in HARNESS_KEYS and v != ""})
    return env


def recipe_llm_kwargs(target: str, base_env: dict | None = None) -> tuple[dict, dict]:
    """`vllm.LLM(**kwargs)` arguments and engine environment of a recipe.

    `target` is `recipe[:ENV=VAL,...]`. `${VAR:-default}` in the command and
    the environment resolve against the overrides, then `base_env` (default
    os.environ), then the default. Returns `(kwargs, env)`:

    - kwargs: `model` (first command element) and the flags --kv-cache-dtype,
      --gpu-memory-utilization, --max-model-len, --max-num-batched-tokens,
      --max-num-seqs and --speculative-config (omitted when absent), as
      `--flag=value` or `--flag value`. Other flags are listed by
      `recipe_ignored_flags`.
    - env: the service's `environment:` over the one of the service it
      extends (common.yaml), interpolated, empty values dropped, then the
      target overrides on top. `MTP=<n>` with n > 0 replaces the speculative
      config by `{"method": "mtp", "num_speculative_tokens": n}` as
      docker/entrypoint.sh does (`MTP_VOCAB` adds `mtp_draft_vocab_size`);
      `MTP=0` keeps the recipe's.

    Two overrides exist for the harness only and do not reach `env`:
    `KV=<dtype>` sets kv_cache_dtype (`auto` removes the keyword) and
    `NO_SPEC=1` drops speculative_config.
    """
    path, svc, overrides = _load(target)
    lookup = _lookup_env(overrides, base_env)
    model, flags = _command(svc, lookup)
    kwargs: dict = {"model": model}
    for flag, value in flags:
        if flag in FLAGS and value is not None:
            key, conv = FLAGS[flag]
            kwargs[key] = conv(value)
    env = _env(path, svc, lookup, overrides)
    mtp = env.get("MTP", "0")
    if mtp.isdigit() and int(mtp) > 0:
        spec = {"method": "mtp", "num_speculative_tokens": int(mtp)}
        if env.get("MTP_VOCAB", "0") not in ("", "0"):
            spec["mtp_draft_vocab_size"] = int(env["MTP_VOCAB"])
        kwargs["speculative_config"] = spec
    if overrides.get("NO_SPEC", "") not in ("", "0"):
        kwargs.pop("speculative_config", None)
    if overrides.get("KV"):
        if overrides["KV"] == "auto":
            kwargs.pop("kv_cache_dtype", None)
        else:
            kwargs["kv_cache_dtype"] = overrides["KV"]
    return kwargs, env


def recipe_ignored_flags(target: str) -> list[str]:
    """Command flags of the recipe that `recipe_llm_kwargs` does not map, as
    `--flag=value` (`--flag` without a value), in command order."""
    _, svc, overrides = _load(target)
    _, flags = _command(svc, _lookup_env(overrides, None))
    return [f if v is None else f"{f}={v}" for f, v in flags if f not in FLAGS]


def first_divergence(base_ids: list[int], ids: list[int]) -> int | None:
    """Index of the first token that differs; the shorter length when one
    list is a prefix of the other; None when identical."""
    n = next((j for j, (x, y) in enumerate(zip(base_ids, ids)) if x != y), None)
    if n is None and len(base_ids) != len(ids):
        n = min(len(base_ids), len(ids))
    return n


def _t975(df: int) -> float:
    return T975[df - 1] if 1 <= df <= len(T975) else 1.96


def paired_stats(a: list[float], b: list[float], seed: int = 0) -> dict:
    """Relative difference (b - a) / a over pairs of the same round.

    The 95 % intervals are of the mean per-pair relative difference: Student t
    and a percentile bootstrap (10000 resamples). `significant`: the t
    interval excludes 0. Pairs with a == 0 are dropped; n < 2 has no CI.
    """
    pairs = [(x, y) for x, y in zip(a, b) if x != 0]
    d = [(y - x) / x for x, y in pairs]
    n = len(d)
    out: dict = {
        "n": n,
        "median_a": statistics.median(x for x, _ in pairs) if n else None,
        "median_b": statistics.median(y for _, y in pairs) if n else None,
        "rel_diff_mean": statistics.fmean(d) if n else None,
        "rel_diff_median": statistics.median(d) if n else None,
        "ci95_t": None,
        "ci95_boot": None,
        "ci95_halfwidth": None,
        "significant": None,
    }
    if n < 2:
        return out
    mean = out["rel_diff_mean"]
    half = _t975(n - 1) * statistics.stdev(d) / math.sqrt(n)
    out["ci95_t"] = [mean - half, mean + half]
    out["ci95_halfwidth"] = half
    out["significant"] = mean - half > 0 or mean + half < 0
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(d, k=n)) for _ in range(10000))
    out["ci95_boot"] = [means[int(0.025 * len(means))], means[int(0.975 * len(means)) - 1]]
    return out


def spread_stats(xs: list[float]) -> dict:
    """Median, mean, extremes, (max - min) / median and stdev / mean."""
    n = len(xs)
    if n == 0:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None,
                "range_rel": None, "cv": None}
    med = statistics.median(xs)
    mean = statistics.fmean(xs)
    return {
        "n": n,
        "median": med,
        "mean": mean,
        "min": min(xs),
        "max": max(xs),
        "range_rel": (max(xs) - min(xs)) / med if med else None,
        "cv": statistics.stdev(xs) / mean if n > 1 and mean else None,
    }


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def summarize(rounds: list[dict], baseline: str = "baseline") -> dict:
    """Per-arm spread of every metric, and for every non-baseline arm the
    paired statistics against the baseline of the same round.

    `rounds`: `{"round": int, "arm": str, "metrics": {name: float}}`.
    """
    by_arm: dict[str, dict[int, dict]] = {}
    for r in rounds:
        by_arm.setdefault(r["arm"], {})[r["round"]] = r["metrics"]
    arms: dict[str, dict] = {}
    for arm, per_round in by_arm.items():
        names = dict.fromkeys(m for ms in per_round.values() for m in ms)
        arms[arm] = {
            m: spread_stats([ms[m] for _, ms in sorted(per_round.items())
                             if _finite(ms.get(m))])
            for m in names
        }
    paired: dict[str, dict] = {}
    base = by_arm.get(baseline, {})
    for arm, per_round in by_arm.items():
        if arm == baseline:
            continue
        paired[arm] = {}
        for m in arms[arm]:
            idx = [i for i in sorted(per_round)
                   if i in base and _finite(base[i].get(m)) and _finite(per_round[i].get(m))]
            if idx:
                paired[arm][m] = paired_stats(
                    [base[i][m] for i in idx], [per_round[i][m] for i in idx]
                )
    return {"arms": arms, "paired": paired}


def write_results(
    path: str,
    settings: dict,
    image: str | None,
    arms: dict,
    rounds: list,
    summary: dict,
    extra: dict | None = None,
) -> None:
    """Write the results JSON (indent 1, as the other bench outputs)."""
    data = {"settings": settings, "image": image, "arms": arms, "rounds": rounds,
            "summary": summary, **(extra or {})}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=1))


def _session_medians(data: dict) -> dict[str, float]:
    """Median per metric over the baseline arm's rounds of one results file
    (the only arm when there is no arm called baseline)."""
    arms = list(dict.fromkeys(r["arm"] for r in data["rounds"]))
    arm = "baseline" if "baseline" in arms else (arms[0] if arms else None)
    vals: dict[str, list[float]] = {}
    for r in data["rounds"]:
        if r["arm"] == arm:
            for m, v in r["metrics"].items():
                if _finite(v):
                    vals.setdefault(m, []).append(v)
    return {m: statistics.median(v) for m, v in vals.items()}


def compare_sessions(paths: list[str]) -> dict:
    """Per metric: the median of each session (separate engine start), the
    spread of those medians, and the relative differences between every pair
    of sessions ((later - earlier) / earlier): max and mean of the absolute
    values. Only metrics present in every session."""
    meds = [_session_medians(json.loads(Path(p).read_text())) for p in paths]
    names = [m for m in meds[0] if all(m in s for s in meds)] if meds else []
    metrics: dict[str, dict] = {}
    for m in names:
        xs = [s[m] for s in meds]
        diffs = [abs((y - x) / x) for x, y in itertools.combinations(xs, 2) if x]
        metrics[m] = {
            "session_medians": xs,
            "spread": spread_stats(xs),
            "pairwise_abs_rel_max": max(diffs) if diffs else None,
            "pairwise_abs_rel_mean": statistics.fmean(diffs) if diffs else None,
        }
    return {"sessions": list(paths), "metrics": metrics}


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.2f}%"


def _sessions_table(res: dict) -> str:
    rows = [["metric", "median", "range", "max|d|", "mean|d|", "aa_ci95", "aa_mean"]]
    for m, v in res["metrics"].items():
        aa = res.get("in_process", {}).get(m, {})
        rows.append([
            m,
            f"{v['spread']['median']:.4g}",
            _pct(v["spread"]["range_rel"]),
            _pct(v["pairwise_abs_rel_max"]),
            _pct(v["pairwise_abs_rel_mean"]),
            "-" if aa.get("ci95_halfwidth") is None else "+-" + _pct(aa["ci95_halfwidth"]),
            _pct(aa.get("rel_diff_mean")),
        ])
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join(
        r[0].ljust(widths[0]) + "  " + "  ".join(c.rjust(w) for c, w in zip(r[1:], widths[1:]))
        for r in rows
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sessions", help="compare baseline-only results of separate starts")
    s.add_argument("files", nargs="+")
    s.add_argument("--in-process", help="results file of an in-process A/A run")
    s.add_argument("--arm", help="arm of that file's summary.paired (default: the first)")
    s.add_argument("--json", help="write the comparison here")
    args = ap.parse_args()
    res = compare_sessions(args.files)
    if args.in_process:
        paired = json.loads(Path(args.in_process).read_text())["summary"]["paired"]
        arm = args.arm or next(iter(paired), None)
        res["in_process"] = {
            m: {"ci95_halfwidth": p["ci95_halfwidth"], "rel_diff_mean": p["rel_diff_mean"]}
            for m, p in paired.get(arm, {}).items()
        }
        res["in_process_arm"] = arm
    print(_sessions_table(res))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
