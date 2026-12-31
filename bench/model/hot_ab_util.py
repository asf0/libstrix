# SPDX-License-Identifier: GPL-3.0-only
"""Pure-Python helpers of the in-process kernel A/B tool (hot_ab.py).

No torch or vllm: recipe to `vllm.LLM` arguments, paired statistics over
interleaved rounds, the results file, a cross-session comparison, and the
job schema and spool of `hot_ab.py --serve` / `--submit`.

    python3 bench/model/hot_ab_util.py sessions A1.json B1.json C1.json \
        [--in-process aa.json] [--json out.json]

`sessions` takes results files of separate engine starts that ran only the
baseline arm and shows how far the per-session medians of each metric are
apart, next to the interval of the in-process A/A comparison of one start.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import itertools
import json
import math
import os
import random
import re
import shlex
import statistics
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_spec  # noqa: E402

# Harness-only target overrides: not passed to the engine environment.
HARNESS_KEYS = ("KV", "NO_SPEC")
# KV=<short name> -> vLLM's kv_cache_dtype (CacheDType has no "bf16").
KV_ALIASES = {"bf16": "bfloat16", "fp16": "float16"}
# --flag -> (vllm.LLM keyword, converter)
def _switch(value: str | None) -> bool:
    """A flag without a value (`--trust-remote-code`) is on; `=true` /
    `=false` set it explicitly."""
    return value is None or value.lower() in ("1", "true", "yes")


FLAGS = {
    "--kv-cache-dtype": ("kv_cache_dtype", str),
    "--kv-cache-memory-bytes": ("kv_cache_memory_bytes", int),
    "--attention-backend": ("attention_backend", str),
    "--mm-encoder-attn-backend": ("mm_encoder_attn_backend", str),
    "--gpu-memory-utilization": ("gpu_memory_utilization", float),
    "--max-model-len": ("max_model_len", int),
    "--max-num-batched-tokens": ("max_num_batched_tokens", int),
    "--max-num-seqs": ("max_num_seqs", int),
    "--speculative-config": ("speculative_config", json.loads),
    "--tokenizer": ("tokenizer", str),
    "--tokenizer-mode": ("tokenizer_mode", str),
    "--load-format": ("load_format", str),
    "--config-format": ("config_format", str),
    "--safetensors-load-strategy": ("safetensors_load_strategy", str),
    "--engram-config": ("engram_config", json.loads),
    "--hf-overrides": ("hf_overrides", json.loads),
    "--trust-remote-code": ("trust_remote_code", _switch),
    "--language-model-only": ("language_model_only", _switch),
    "--use-replayssm": ("use_replayssm", _switch),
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
      --kv-cache-memory-bytes, --attention-backend,
      --mm-encoder-attn-backend, --gpu-memory-utilization, --max-model-len,
      --max-num-batched-tokens, --max-num-seqs, --speculative-config,
      --tokenizer, --tokenizer-mode, --engram-config, --trust-remote-code,
      --language-model-only and --use-replayssm (omitted when absent), as
      `--flag=value` or `--flag value` (`--trust-remote-code` alone is True).
      Other flags are listed by `recipe_ignored_flags`.
    - env: the service's `environment:` over the one of the service it
      extends (common.yaml), interpolated, empty values dropped, then the
      target overrides on top. `MTP=<n>` with n > 0 replaces the speculative
      config by `{"method": "mtp", "num_speculative_tokens": n}` as
      docker/entrypoint.sh does (`MTP_VOCAB` adds `mtp_draft_vocab_size`);
      `MTP=0` keeps the recipe's. `REPLAYSSM=1` sets `use_replayssm=True`
      when `speculative_config` is present (and `NO_SPEC` is off).

    Two overrides exist for the harness only and do not reach `env`:
    `KV=<dtype>` sets kv_cache_dtype (`auto` removes the keyword; `bf16`
    and `fp16` stand for vLLM's `bfloat16` and `float16`) and `NO_SPEC=1`
    drops speculative_config.
    """
    path, svc, overrides = _load(target)
    lookup = _lookup_env(overrides, base_env)
    model, flags = _command(svc, lookup)
    kwargs: dict = {"model": model}
    for flag, value in flags:
        if flag in FLAGS and (value is not None or FLAGS[flag][1] is _switch):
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
    if "speculative_config" in kwargs and env.get("REPLAYSSM", "0") == "1":
        kwargs.setdefault("use_replayssm", True)
    if overrides.get("KV"):
        if overrides["KV"] == "auto":
            kwargs.pop("kv_cache_dtype", None)
        else:
            kv = overrides["KV"]
            kwargs["kv_cache_dtype"] = KV_ALIASES.get(kv, kv)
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


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the regularized incomplete beta function
    (modified Lentz, as in Numerical Recipes' betacf)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)),
                   -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: float) -> float:
    """P(T > t) of Student's t with df degrees of freedom."""
    p = 0.5 * _betai(df / 2.0, 0.5, df / (df + t * t))
    return p if t >= 0 else 1.0 - p


@functools.lru_cache(maxsize=None)
def t_crit(alpha: float, df: int) -> float:
    """Two-sided critical value: P(|T| > t) = alpha (bisection on t_sf)."""
    if not 0 < alpha < 1 or df < 1:
        raise ValueError(f"t_crit: alpha {alpha} must be in (0, 1), df {df} >= 1")
    target = alpha / 2.0
    lo, hi = 0.0, 2.0
    while t_sf(hi, df) > target:
        lo, hi = hi, 2.0 * hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_sf(mid, df) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * hi:
            break
    return 0.5 * (lo + hi)


def rel_diffs(a: list[float], b: list[float]) -> list[float]:
    """(b - a) / a per pair; pairs with a == 0 dropped."""
    return [(y - x) / x for x, y in zip(a, b) if x != 0]


def t_interval(d: list[float], alpha: float = 0.05) -> dict:
    """Mean of `d` and its two-sided (1 - alpha) Student t interval (exact
    critical value from t_crit); no interval for n < 2."""
    n = len(d)
    mean = statistics.fmean(d) if n else None
    if n < 2:
        return {"n": n, "mean": mean, "ci": None, "halfwidth": None}
    half = t_crit(alpha, n - 1) * statistics.stdev(d) / math.sqrt(n)
    return {"n": n, "mean": mean, "ci": [mean - half, mean + half], "halfwidth": half}


def paired_stats(a: list[float], b: list[float], seed: int = 0,
                 alpha: float | None = None) -> dict:
    """Relative difference (b - a) / a over pairs of the same round.

    The 95 % intervals are of the mean per-pair relative difference: Student t
    and a percentile bootstrap (10000 resamples). `significant`: the t
    interval excludes 0. Pairs with a == 0 are dropped; n < 2 has no CI.

    With `alpha`, also `alpha`, `ci_t` and `ci_halfwidth`: the (1 - alpha)
    Student t interval with the exact critical value (t_crit), and
    `significant_alpha` (it excludes 0). The ci95_* keys do not change.
    """
    pairs = [(x, y) for x, y in zip(a, b) if x != 0]
    d = rel_diffs(a, b)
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
    if alpha is not None:
        iv = t_interval(d, alpha)
        out.update(alpha=alpha, ci_t=iv["ci"], ci_halfwidth=iv["halfwidth"],
                   significant_alpha=None if iv["ci"] is None
                   else iv["ci"][0] > 0 or iv["ci"][1] < 0)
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


# -- metric direction and the sequential design (hot_ab.py --eliminate,
#    --stop-when-decided) ---------------------------------------------------

# Prefix -> +1 when higher is better, -1 when lower is better.
DIRECTIONS = (
    ("decode_tok_s_", 1),
    ("accept_", 1),
    ("draft_step_ms_", -1),
    ("decode_ms_", -1),
    ("append_prefill_wall_s_", -1),
    ("append_prefill_s_", -1),
    ("prefill_wall_s_", -1),
    ("prefill_s_", -1),
)


def metric_direction(name: str) -> int:
    """+1 if a larger value of metric `name` is better, -1 if smaller is."""
    for prefix, sign in DIRECTIONS:
        if name.startswith(prefix):
            return sign
    raise ValueError(f"metric {name!r}: unknown direction (prefixes "
                     f"{', '.join(p for p, _ in DIRECTIONS)})")


# hot_ab.py --workload: what each round times.
WORKLOADS = ("both", "prefill", "decode")
_DECODE_CELL = re.compile(
    r"^(?:decode_tok_s|decode_ms|draft_step_ms|accept)_b(\d+)_ctx(\d+)(?:\+(\d+))?$"
)
_PREFILL_CELL = re.compile(r"^(?:prefill_s|prefill_wall_s)_(\d+)$")
_APPEND_PREFILL_CELL = re.compile(r"^(?:append_prefill_s|append_prefill_wall_s)_(\d+)\+(\d+)$")


def metric_names(depths: list[int], batches: list[int], spec: bool,
                 workload: str = "both", append_tokens: int = 0) -> list[str]:
    """Metrics hot_ab.py's workload produces, in its order."""
    out = []
    for d in depths:
        if workload != "decode":
            if append_tokens > 0:
                out += [f"append_prefill_s_{d}+{append_tokens}",
                        f"append_prefill_wall_s_{d}+{append_tokens}"]
            else:
                out += [f"prefill_s_{d}", f"prefill_wall_s_{d}"]
        if workload == "prefill":
            continue
        ctx = f"{d}+{append_tokens}" if append_tokens > 0 else str(d)
        for bs in batches:
            key = f"b{bs}_ctx{ctx}"
            out += [f"decode_tok_s_{key}", f"decode_ms_{key}"] + (
                [f"accept_{key}", f"draft_step_ms_{key}"] if spec else []
            )
    return out


def default_primary(depths: list[int], batches: list[int], workload: str = "both",
                    append_tokens: int = 0) -> str:
    """The first decode_tok_s_* metric of the workload; (append_)prefill_s_<first
    depth> when it times prefill only."""
    if workload == "prefill":
        return (f"append_prefill_s_{depths[0]}+{append_tokens}"
                if append_tokens > 0 else f"prefill_s_{depths[0]}")
    return next(
        m for m in metric_names(depths, batches, False, workload, append_tokens)
        if m.startswith("decode_tok_s_")
    )


def metric_cell(name: str) -> dict:
    """The workload cell a metric is measured in: {"kind": "decode",
    "depth", "batch"} or {"kind": "prefill", "depth"} (plus "append_tokens"
    when > 0); ValueError otherwise."""
    m = _DECODE_CELL.match(name)
    if m:
        out = {"kind": "decode", "depth": int(m.group(2)), "batch": int(m.group(1))}
        if m.group(3):
            out["append_tokens"] = int(m.group(3))
        return out
    m = _APPEND_PREFILL_CELL.match(name)
    if m:
        return {"kind": "prefill", "depth": int(m.group(1)), "append_tokens": int(m.group(2))}
    m = _PREFILL_CELL.match(name)
    if m:
        return {"kind": "prefill", "depth": int(m.group(1))}
    raise ValueError(
        f"metric {name!r}: not a prefill_s_<depth>, append_prefill_s_<depth>+<append>, "
        "or *_b<batch>_ctx<depth>[+<append>] metric"
    )


def look_alpha(alpha: float, rounds: int, min_rounds: int) -> float:
    """Bonferroni per-look alpha: alpha over the planned looks, one after
    each round from min_rounds to rounds."""
    looks = rounds - min_rounds + 1
    if looks < 1:
        raise ValueError(f"min_rounds {min_rounds} > rounds {rounds}: no look is planned")
    return alpha / looks


def sequential_decision(
    rounds: list[dict],
    alive: list[str],
    primary: str,
    alpha: float,
    resolution: float,
    eliminate: bool = True,
    baseline: str = "baseline",
) -> dict:
    """One look of the sequential design on the primary metric.

    For every surviving non-baseline arm: the relative difference to the
    baseline of the same round (the rounds the arm ran), its (1 - alpha)
    t interval (alpha = the per-look alpha), and `gain` = the mean signed so
    that > 0 is better. An arm is `losing` when the interval lies entirely on
    the worse side of 0; with `eliminate`, losing arms are dropped except the
    current best (largest gain). `decided`: every arm left has an interval
    that excludes 0 or a half-width below `resolution`.
    """
    sign = metric_direction(primary)
    base = {r["round"]: r["metrics"].get(primary) for r in rounds if r["arm"] == baseline}
    arms: dict[str, dict] = {}
    for arm in alive:
        if arm == baseline:
            continue
        pairs = [(base[r["round"]], r["metrics"][primary]) for r in rounds
                 if r["arm"] == arm and _finite(r["metrics"].get(primary))
                 and _finite(base.get(r["round"]))]
        iv = t_interval(rel_diffs([x for x, _ in pairs], [y for _, y in pairs]), alpha)
        ci = iv["ci"]
        arms[arm] = {
            "n": iv["n"],
            "rel_diff_mean": iv["mean"],
            "gain": None if iv["mean"] is None else sign * iv["mean"],
            "ci": ci,
            "halfwidth": iv["halfwidth"],
            "losing": ci is not None and (ci[1] < 0 if sign > 0 else ci[0] > 0),
            "excludes_0": ci is not None and (ci[0] > 0 or ci[1] < 0),
        }
    scored = [a for a in arms if arms[a]["gain"] is not None]
    best = max(scored, key=lambda a: arms[a]["gain"]) if scored else None
    drop = [a for a, s in arms.items() if eliminate and s["losing"] and a != best]
    for a, s in arms.items():
        s["verdict"] = (
            "eliminated" if a in drop
            else "undecided" if s["ci"] is None
            else ("better" if s["gain"] > 0 else "worse") if s["excludes_0"]
            else "equal within resolution" if s["halfwidth"] < resolution
            else "undecided"
        )
    left = [a for a in arms if a not in drop]
    decided = all(arms[a]["verdict"] not in ("undecided",) for a in left)
    return {"alpha": alpha, "primary": primary, "direction": sign, "best": best,
            "arms": arms, "eliminate": drop, "decided": decided}


# -- arms, parameters and sweeps --------------------------------------------


def parse_value(s: str):
    """A parameter value: int, float, bool (true/false), None (none/null),
    else the string itself."""
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    for conv in (int, float):
        try:
            return conv(s)
        except ValueError:
            pass
    return s


def _split_params(text: str, what: str) -> list[tuple[str, str]]:
    out = []
    for item in text.split(","):
        key, sep, val = item.partition("=")
        if not sep or not key.isidentifier():
            raise ValueError(f"{what}: {item!r} is not key=value")
        if key in (k for k, _ in out):
            raise ValueError(f"{what}: {key} given twice")
        out.append((key, val))
    return out


def _candidate_file(path: str, what: str) -> str:
    p = Path(path).resolve()
    if not p.is_file():
        raise ValueError(f"{what}: no file {p}")
    return str(p)


def candidate_params(path: str) -> dict | None:
    """Parameters a candidate file accepts, read without importing it: its
    literal `PARAMS` dict, else the keyword parameters of `def patch(...)`
    with their defaults (non-literal defaults as their source). None when
    unknown: `patch` takes **kwargs, or is not a plain def."""
    import ast

    tree = ast.parse(Path(path).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PARAMS" for t in node.targets
        ):
            return dict(ast.literal_eval(node.value))
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "patch"),
              None)
    if fn is None or fn.args.kwarg is not None:
        return None
    a = fn.args
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    out = {}
    for arg, dflt in [*zip(pos, defaults), *zip(a.kwonlyargs, a.kw_defaults)]:
        try:
            out[arg.arg] = None if dflt is None else ast.literal_eval(dflt)
        except ValueError:
            out[arg.arg] = ast.unparse(dflt)
    return out


RESERVED_ARM_PARAMS = frozenset(("reprime",))


def check_params(path: str, params: dict, what: str) -> None:
    """ValueError when `params` names a parameter the candidate does not
    accept (as far as candidate_params can tell), allowing harness-reserved
    parameters (`reprime`)."""
    if "reprime" in params:
        v = params["reprime"]
        if v is not None and not isinstance(v, bool) and v not in (0, 1):
            raise ValueError(f"{what}: reprime={v!r} must be true/false")
    accepted = candidate_params(path)
    if accepted is None:
        return
    unknown = sorted(set(params) - set(accepted) - RESERVED_ARM_PARAMS)
    if unknown:
        raise ValueError(f"{what}: {Path(path).name} takes no parameter {', '.join(unknown)} "
                         f"(accepts {sorted(accepted) or 'none'})")


def split_arm(spec: str) -> tuple[str, str, str]:
    """`NAME=REST` as (NAME, "=", REST), like str.partition("="), except that
    a NAME holding `[...]` (a sweep arm's name, `stem[key=val]`) keeps the
    `=` inside the brackets."""
    head = spec.partition("=")[0]
    if "[" in head:
        close = spec.find("]", spec.index("["))
        if close != -1 and spec[close + 1:close + 2] == "=":
            return spec[:close + 1], "=", spec[close + 2:]
    return spec.partition("=")


def _no_hip(path: str, what: str) -> None:
    if is_hip(path):
        raise ValueError(f"{what}: a .hip arm is built into a side library first "
                         "(resolve_hip_arms; hot_ab.py does it before planning)")


def parse_arm(spec: str) -> tuple[str, str | None, dict | None]:
    """`baseline`, `NAME=path.py` or `NAME=path.py:key=val,key=val` ->
    (name, absolute path or None, params or None)."""
    name, sep, rest = split_arm(spec)
    if not sep:
        if name != "baseline":
            raise ValueError(f"--arm {spec}: give NAME=PATH (or baseline)")
        return "baseline", None, None
    if name == "baseline":
        raise ValueError(f"--arm {spec}: duplicate or reserved name")
    path, sep, ptext = rest.partition(":")
    _no_hip(path, f"--arm {spec}")
    path = _candidate_file(path, f"--arm {spec}")
    if not sep:
        return name, path, None
    params = {k: parse_value(v) for k, v in _split_params(ptext, f"--arm {spec}")}
    check_params(path, params, f"--arm {spec}")
    return name, path, params


def parse_sweep(spec: str) -> list[tuple[str, str, dict]]:
    """`path.py:key=v1|v2,key2=a|b` -> one arm per combination (cartesian
    product, keys in the given order), named `<stem>[key=v1,key2=a]` with
    the values as written."""
    path, sep, ptext = spec.partition(":")
    if not sep or not ptext:
        raise ValueError(f"--sweep {spec}: give path.py:key=v1|v2,...")
    _no_hip(path, f"--sweep {spec}")
    path = _candidate_file(path, f"--sweep {spec}")
    axes = [(k, v.split("|")) for k, v in _split_params(ptext, f"--sweep {spec}")]
    check_params(path, {k: None for k, _ in axes}, f"--sweep {spec}")
    stem = Path(path).stem
    out = []
    for combo in itertools.product(*(vals for _, vals in axes)):
        label = ",".join(f"{k}={v}" for (k, _), v in zip(axes, combo))
        out.append((f"{stem}[{label}]", path,
                    {k: parse_value(v) for (k, _), v in zip(axes, combo)}))
    return out


def build_arms(
    arm_specs: list[str], sweep_specs: list[str], max_arms: int
) -> tuple[dict[str, str | None], dict[str, dict]]:
    """(arms, params): arms is `{"baseline": None, name: path, ...}` (the
    --arm arms, then the sweep arms, in order), params `{name: params}` for
    the parametrized ones. ValueError on duplicate names or more than
    `max_arms` candidate arms."""
    arms: dict[str, str | None] = {}
    params: dict[str, dict] = {}
    entries = [parse_arm(s) for s in arm_specs]
    entries += [e for s in sweep_specs for e in parse_sweep(s)]
    for name, path, p in entries:
        if name in arms and name != "baseline":
            raise ValueError(f"arm {name}: duplicate name")
        arms[name] = path
        if p is not None:
            params[name] = p
    n = sum(1 for a in arms if a != "baseline")
    if n > max_arms:
        raise ValueError(f"{n} candidate arms > --max-arms {max_arms}: narrow the sweep "
                         "or raise --max-arms")
    return {"baseline": None, **{k: v for k, v in arms.items() if k != "baseline"}}, params


def reach_problems(counters: list[dict], optional: dict | None = None) -> list[str]:
    """Why an arm's patch was not shown to be reached ([] when it was).

    `counters`: hot_swap_ext's counters of the candidate (one per counted
    target: counted() functions and _override.Override kernels), read after
    the qualification pass. A target is reached when it ran at least once
    since patch(): during the swap's warmup and graph capture (a kernel
    inside a captured graph runs in Python only then: replays run no host
    code), traced by torch.compile, or eagerly in the short pass and the
    correctness check (prefill, decode outside graphs).

    Each target must be reached, except those marked optional (counted(...,
    optional=reason), Override(..., optional=reason), or named in the
    candidate's REACH_OPTIONAL = {name: reason}); REACH_OPTIONAL = "reason"
    (`optional == {"*": reason}`) makes every target optional. Some target
    must always run: a candidate none of whose targets ran changed nothing.
    """
    optional = optional or {}
    if not counters:
        return ["the candidate counts nothing (no counted() function, no Override): "
                "whether its patch is reached cannot be checked"]
    if not any(c.get("total", 0) for c in counters):
        names = ", ".join(sorted({c["name"] for c in counters}))
        return [f"none of its patched targets ran ({names}): another implementation owns "
                "the path, the caller moved to C++ (patch at the dispatcher with "
                "_override.Override), or the workload never takes it"]
    if "*" in optional:
        return []
    return [f"{c['name']} never ran (caller moved to C++? a Python name nothing calls? "
            "mark it optional with the reason if a parameter or the model leaves it unused)"
            for c in counters
            if not c.get("total", 0) and not c.get("optional") and c["name"] not in optional]


def qualify_verdict(info: dict, allow_divergence: bool) -> tuple[bool, str]:
    """(benchmarked, one-line verdict) of an arm after qualification
    (`info`: hot_ab.py's arm_info entry)."""
    if info.get("status") == "rejected":
        return False, f"REJECTED: {info.get('error')}"
    c = info.get("correctness") or {}
    reqs = c.get("requests", [])
    status = info.get("status")
    if status == "identical":
        return True, "benchmarked: identical to the baseline"
    lp = max((r["max_dlogprob"] for r in reqs), default=0.0)
    if status == "ids_equal":
        return True, f"benchmarked: token ids equal, logprobs differ (max |dlogprob| {lp:.3g})"
    div = [r for r in reqs if r["diverge"] is not None]
    first = min(div, key=lambda r: r["diverge"]) if div else {}
    ties = sum(1 for r in div if r.get("near_tie"))
    what = (f"{len(div)}/{len(reqs)} requests diverge, first at token {first.get('diverge')}"
            f", {ties} at a baseline near-tie, max |dlogprob| before {lp:.3g}")
    if allow_divergence:
        return True, f"benchmarked (--allow-divergence): {what}"
    return False, f"EXCLUDED: {what}"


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
    """Write the results JSON (indent 1, as the other bench outputs). Run as
    root (the container), the file and the directories made for it go to
    the owner of the nearest existing parent, as the spool's files do."""
    data = {"settings": settings, "image": image, "arms": arms, "rounds": rounds,
            "summary": summary, **(extra or {})}
    write_owned(path, json.dumps(data, indent=1))


def host_owner(path) -> tuple[int, int] | None:
    """(uid, gid) of the nearest existing parent of `path` (itself included)
    when this process runs as root and that parent is not root's: whom files
    made by the container are given to. None otherwise."""
    if not (hasattr(os, "geteuid") and os.geteuid() == 0):
        return None
    parent = Path(path)
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    st = parent.stat()
    return None if st.st_uid == 0 else (st.st_uid, st.st_gid)


def write_owned(path, text: str) -> None:
    """Write `text` to `path`, making its parent directories; as root, the
    file and the directories made here go to host_owner(path)."""
    p = Path(path)
    owner = host_owner(p)
    made = []
    d = p.parent
    while not d.exists() and d != d.parent:
        made.append(d)
        d = d.parent
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    if owner is not None:
        for x in [*made, p]:
            os.chown(x, *owner)


# -- jobs and the spool (hot_ab.py --serve / --submit) ----------------------

# Family alpha of the sequential decisions (split over the planned looks).
SEQ_ALPHA = 0.05
# Decode steps of slack for requests that must outlive the timed one
# (profile_model.py).
HOLD_MARGIN_STEPS = 16
# The server rewrites server.json this often; older than STALE_S = dead.
HEARTBEAT_S = 5.0
STALE_S = 60.0
FINAL_STATES = ("done", "failed")


def hold_tokens(lens: list[int], steps: int, budget: int, per_step: int) -> int:
    """max_tokens keeping a batch member decoding through the timed window
    (profile_model.py's hold_tokens)."""
    chunk = budget - len(lens) * per_step
    if chunk <= 0:
        raise ValueError(f"max_num_batched_tokens {budget} leaves no prefill chunk")
    prefill_steps = sum(-(-n // chunk) for n in lens)
    return 1 + per_step * (steps + prefill_steps + HOLD_MARGIN_STEPS)


@dataclasses.dataclass
class Job:
    """One A/B run: hot_ab.py's per-run options (the engine ones belong to
    the server). `arms`, `sweeps` are --arm / --sweep specs as written."""

    out: str = ""
    arms: list = dataclasses.field(default_factory=list)
    sweeps: list = dataclasses.field(default_factory=list)
    max_arms: int = 24
    rounds: int = 10
    depths: list = dataclasses.field(default_factory=lambda: [2048, 8192])
    batches: list = dataclasses.field(default_factory=lambda: [1, 4])
    decode_steps: int = 128
    eliminate: bool = False
    stop_when_decided: bool = False
    min_rounds: int = 3
    primary: str | None = None
    resolution: float = 0.005
    allow_divergence: bool = False
    no_recapture: list = dataclasses.field(default_factory=list)
    recompile: bool = False
    check_depth: int = 2048
    check_prompts: int = 2
    check_tokens: int = 48
    seed: int = 0
    text_file: str | None = None
    # --screen N rounds on the primary's cell before the main rounds.
    screen: int = 0
    screen_steps: int | None = None
    screen_keep: int | None = None
    # --workload both|prefill|decode, --prefill-reps R (median per round).
    workload: str = "both"
    prefill_reps: int = 1
    # Cached-context workload: --append-tokens N, --cached-decode, --shared-prefix.
    append_tokens: int = 0
    cached_decode: bool = False
    shared_prefix: bool = False
    # Set by resolve_hip_arms: arm name -> the .hip build behind its library.
    hip: dict = dataclasses.field(default_factory=dict)

    @property
    def uses_prefix_cache(self) -> bool:
        return self.append_tokens > 0 or self.cached_decode

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Job:
        """A validated job; ValueError on unknown fields or bad values."""
        if not isinstance(d, dict):
            raise ValueError(f"job: expected an object, got {type(d).__name__}")
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(f"job: unknown field {', '.join(unknown)}")
        job = cls(**d)
        job.validate()
        return job

    def validate(self) -> None:
        """Types and ranges (the arms themselves: plan_job)."""
        for name, kind in _JOB_KINDS.items():
            v = getattr(self, name)
            ok = {
                "int": isinstance(v, int) and not isinstance(v, bool),
                "pos": isinstance(v, int) and not isinstance(v, bool) and v >= 1,
                "float": isinstance(v, (int, float)) and not isinstance(v, bool),
                "bool": isinstance(v, bool),
                "str": isinstance(v, str) and v != "",
                "optstr": v is None or (isinstance(v, str) and v != ""),
                "strs": isinstance(v, list) and all(isinstance(x, str) for x in v),
                "posints": isinstance(v, list) and len(v) > 0 and all(
                    isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in v),
                "nonneg": isinstance(v, int) and not isinstance(v, bool) and v >= 0,
                "optpos": v is None or (isinstance(v, int) and not isinstance(v, bool) and v >= 1),
                "workload": v in WORKLOADS,
                "dict": isinstance(v, dict),
            }[kind]
            if not ok:
                raise ValueError(f"job: {name}={v!r} is not {_KIND_TEXT[kind]}")

    def with_paths(self, fn) -> Job:
        """A copy with `fn` applied to the candidate paths of the arm and
        sweep specs, `out` and `text_file` (parameters such as lib= stay)."""
        return dataclasses.replace(
            self,
            arms=[map_spec_path(s, fn) for s in self.arms],
            sweeps=[map_spec_path(s, fn, sweep=True) for s in self.sweeps],
            out=fn(self.out) if self.out else self.out,
            text_file=fn(self.text_file) if self.text_file else self.text_file,
        )


_JOB_KINDS = {
    "out": "str", "arms": "strs", "sweeps": "strs", "max_arms": "pos", "rounds": "pos",
    "depths": "posints", "batches": "posints", "decode_steps": "pos", "eliminate": "bool",
    "stop_when_decided": "bool", "min_rounds": "int", "primary": "optstr",
    "resolution": "float", "allow_divergence": "bool", "no_recapture": "strs",
    "recompile": "bool", "check_depth": "pos", "check_prompts": "pos", "check_tokens": "pos",
    "seed": "int", "text_file": "optstr", "screen": "nonneg", "screen_steps": "optpos",
    "screen_keep": "optpos", "workload": "workload", "prefill_reps": "pos",
    "append_tokens": "nonneg", "cached_decode": "bool", "shared_prefix": "bool",
    "hip": "dict",
}
_KIND_TEXT = {
    "int": "an integer", "pos": "an integer >= 1", "float": "a number", "bool": "true/false",
    "str": "a non-empty string", "optstr": "a non-empty string or null",
    "strs": "a list of strings", "posints": "a non-empty list of integers >= 1",
    "nonneg": "an integer >= 0", "optpos": "an integer >= 1 or null",
    "workload": f"one of {', '.join(WORKLOADS)}", "dict": "an object",
}
# The screen's t interval from 2 rounds has 1 degree of freedom: critical
# value 12.7 at alpha 0.05, 89 at 0.05 / 7 (a screen plus 6 main looks), an
# interval of 0.6-4 % at the in-engine decode noise (per-round sd ~0.06 %).
# From 3 rounds it is 4.3 / 11.8 (0.16-0.43 %), from 5 rounds 2.8 / 5.1.
MIN_SCREEN_ROUNDS = 3


def map_spec_path(spec: str, fn, sweep: bool = False) -> str:
    """An --arm (`baseline`, `NAME=path[:params]`) or --sweep
    (`path:params`) spec with its path replaced by fn(path)."""
    if sweep:
        path, sep, rest = spec.partition(":")
        return fn(path) + sep + rest
    name, sep, rest = split_arm(spec)
    if not sep:
        return spec
    path, sep2, params = rest.partition(":")
    return f"{name}={fn(path)}{sep2}{params}"


def repo_path(path: str, root) -> str:
    """`path`, resolved against `root` when relative."""
    p = Path(path)
    return str(p if p.is_absolute() else Path(root) / p)


def repo_relative(path: str, root) -> str:
    """`path` (relative = against `root`) relative to `root` when it lies
    inside it, else absolute."""
    p = Path(repo_path(path, root)).resolve()
    try:
        return p.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(p)


def plan_job(job: Job) -> dict:
    """Arms, their params and the sequential settings of a job; ValueError
    with hot_ab.py's messages when the arms or the design are invalid.
    Candidate paths resolve against the working directory."""
    arms, arm_params = build_arms(job.arms or ["baseline"], job.sweeps, job.max_arms)
    for name in job.no_recapture:
        if name not in arms or name == "baseline":
            raise ValueError(f"--no-recapture {name}: not a candidate arm")
    check_workload(job)
    sequential = screen = None
    seq = job.eliminate or job.stop_when_decided
    primary = job.primary or default_primary(
        job.depths, job.batches, job.workload, job.append_tokens
    )
    # A given --primary is checked even when nothing sequential uses it.
    if seq or job.screen or job.primary is not None:
        try:
            metric_direction(primary)
            if seq:
                look_alpha(SEQ_ALPHA, job.rounds, job.min_rounds)
        except ValueError as e:
            raise ValueError(f"--primary/--min-rounds: {e}") from None
        check_primary(primary, job)
    # Every look, the screen's included, takes an equal share of the family
    # alpha (Bonferroni over all planned looks).
    main_looks = job.rounds - job.min_rounds + 1 if seq else 0
    planned = main_looks + (1 if job.screen else 0)
    if seq:
        if job.min_rounds < 2:
            raise ValueError("--min-rounds must be >= 2 (no interval from one round)")
        sequential = {
            "primary": primary,
            "direction": metric_direction(primary),
            "eliminate": job.eliminate,
            "stop_when_decided": job.stop_when_decided,
            "min_rounds": job.min_rounds,
            "max_rounds": job.rounds,
            "planned_looks": planned,
            "alpha": SEQ_ALPHA,
            "alpha_look": SEQ_ALPHA / planned,
            "resolution": job.resolution,
        }
        if job.screen:
            sequential["screen_looks"] = 1
    if job.screen:
        screen = plan_screen(job, primary, arms, SEQ_ALPHA / planned, planned)
    elif job.screen_steps is not None or job.screen_keep is not None:
        raise ValueError("--screen-steps / --screen-keep go with --screen N")
    return {"arms": arms, "arm_params": arm_params, "sequential": sequential, "screen": screen}


def check_workload(job: Job) -> None:
    """ValueError for --workload / --prefill-reps / cached-context combinations
    that make no sense."""
    if job.workload == "decode" and job.prefill_reps > 1:
        raise ValueError(f"--prefill-reps {job.prefill_reps}: --workload decode times no prefill")
    if job.workload == "prefill":
        given = [f for f, v, d in (("--batches", job.batches, [1, 4]),
                                   ("--decode-steps", job.decode_steps, 128)) if v != d]
        if given:
            raise ValueError(f"{', '.join(given)}: --workload prefill runs no timed decode "
                             "(leave them at their defaults)")
        if job.cached_decode and job.append_tokens == 0:
            raise ValueError("--cached-decode: --workload prefill runs no timed decode "
                             "(use --append-tokens N to time cached append prefill)")
    if job.shared_prefix and not job.uses_prefix_cache:
        raise ValueError("--shared-prefix goes with --cached-decode or --append-tokens N")


def check_primary(primary: str, job: Job) -> None:
    """ValueError when `primary` is not measured by the job's workload
    (accept_* is allowed: whether there is a draft is known at run time)."""
    names = metric_names(job.depths, job.batches, False, job.workload, job.append_tokens)
    try:
        cell = metric_cell(primary)
    except ValueError:
        cell = None
    ok = cell is not None and (primary in names or (
        primary.startswith(("accept_", "draft_step_ms_")) and job.workload != "prefill"
        and cell["depth"] in job.depths and cell["batch"] in job.batches
        and cell.get("append_tokens", 0) == job.append_tokens))
    if not ok:
        raise ValueError(f"--primary {primary}: not a metric of this workload "
                         f"({', '.join(names)})")


def plan_screen(job: Job, primary: str, arms: dict, alpha_look: float, planned: int) -> dict:
    """The screen of --screen N: N rounds over the primary's cell only (its
    depth and batch, --screen-steps decode steps; its depth's prefill for a
    prefill metric), one look at alpha_look; ValueError when it cannot work."""
    n = job.screen
    if n < MIN_SCREEN_ROUNDS:
        raise ValueError(f"--screen {n}: give >= {MIN_SCREEN_ROUNDS} rounds (the screen drops an "
                         "arm on a t interval; from 2 rounds it has 1 degree of freedom, a "
                         f"critical value of {t_crit(alpha_look, 1):.0f} at this alpha, and "
                         "drops only grossly slower arms)" if n == 2 else
                         f"--screen {n}: give >= {MIN_SCREEN_ROUNDS} rounds (no t interval "
                         "from one round)")
    if sum(1 for a in arms if a != "baseline") == 0:
        raise ValueError("--screen: no candidate arm to screen")
    cell = metric_cell(primary)
    if cell["kind"] == "prefill":
        if job.screen_steps is not None:
            raise ValueError(f"--screen-steps: the screen times {primary}, a prefill metric "
                             "(no decode steps)")
        wl = {"workload": "prefill", "depths": [cell["depth"]], "batches": [],
              "decode_steps": None, "prefill_reps": job.prefill_reps}
    else:
        steps = job.decode_steps if job.screen_steps is None else job.screen_steps
        if steps > job.decode_steps:
            raise ValueError(f"--screen-steps {steps} > --decode-steps {job.decode_steps}: "
                             "the screen is the reduced workload")
        wl = {"workload": "decode", "depths": [cell["depth"]], "batches": [cell["batch"]],
              "decode_steps": steps, "prefill_reps": 1}
    return {"rounds": n, "primary": primary, "direction": metric_direction(primary), **wl,
            "keep": job.screen_keep, "alpha": SEQ_ALPHA, "alpha_look": alpha_look,
            "planned_looks": planned, "resolution": job.resolution}


def screen_drop(decision: dict, alive: list[str], keep: int | None,
                baseline: str = "baseline") -> dict[str, dict]:
    """The arms the screen drops, from one sequential_decision look over
    `alive`: those it eliminates (interval entirely worse than the baseline,
    not the best arm), then with `keep` all but the `keep` best survivors by
    gain. {arm: {"reason", "n", "rel_diff_mean", "ci", "alpha"}}."""
    def rec(a: str, reason: str) -> dict:
        st = decision["arms"][a]
        return {"reason": reason, "n": st["n"], "rel_diff_mean": st["rel_diff_mean"],
                "ci": st["ci"], "alpha": decision["alpha"]}

    dropped = {a: rec(a, "interval entirely worse than the baseline")
               for a in decision["eliminate"]}
    left = [a for a in alive if a != baseline and a not in dropped]
    if keep is not None and len(left) > keep:
        def gain(a):
            g = decision["arms"][a]["gain"]
            return -math.inf if g is None else g
        ranked = sorted(left, key=gain, reverse=True)  # stable: ties keep arm order
        for a in ranked[keep:]:
            dropped[a] = rec(a, f"not among the {keep} best (--screen-keep)")
    return dropped


# -- .hip files as arms ------------------------------------------------------

HIP_OPTIONS = ("op", "D", "extra", "eager", "reprime")
HIP_OUT = "profiles/hot-ab/hip"  # side libraries, under the checkout
HIP_CANDIDATE = "bench/model/hot_candidates/hip_op.py"
HIP_CANDIDATE_EAGER = "bench/model/hot_candidates/hip_op_eager.py"


def is_hip(path: str) -> bool:
    return str(path).endswith(".hip")


@dataclasses.dataclass
class HipArm:
    """One arm given as a .hip file: `NAME=file.hip[:op=..,D=A=1;B=2,
    extra=x.hip;y.hip,eager=1,reprime=1]`."""

    name: str
    src: str
    op: str | None = None
    defines: list = dataclasses.field(default_factory=list)
    extra: list = dataclasses.field(default_factory=list)
    eager: bool = False
    reprime: bool = False


def _hip_options(pairs: list[tuple[str, str]], what: str, root=None) -> dict:
    out: dict = {}
    for key, val in pairs:
        if key not in HIP_OPTIONS:
            raise ValueError(f"{what}: a .hip arm takes {', '.join(HIP_OPTIONS)}, not {key}")
        if key == "D":
            defs = [d for d in val.split(";") if d]
            for d in defs:
                if not re.fullmatch(r"[A-Za-z_]\w*(=.*)?", d):
                    raise ValueError(f"{what}: D={val}: {d!r} is not NAME or NAME=VAL")
            out["defines"] = defs
        elif key == "extra":
            extras = []
            for e in val.split(";"):
                if not e:
                    continue
                p = Path(repo_path(e, root) if root is not None else e).resolve()
                if not p.is_file():
                    raise ValueError(f"{what}: extra={val}: no file {p}")
                extras.append(str(p))
            out["extra"] = extras
        elif key in ("eager", "reprime"):
            v = parse_value(val)
            if not isinstance(v, bool) and v not in (0, 1):
                raise ValueError(f"{what}: {key}={val}: give true/false")
            out[key] = bool(v)
        else:
            if not val:
                raise ValueError(f"{what}: op= is empty")
            out["op"] = val
    return out


def parse_hip_arm(spec: str, root=None) -> HipArm:
    """`NAME=file.hip[:options]` -> HipArm (paths absolute)."""
    name, _, rest = split_arm(spec)
    path, sep, ptext = rest.partition(":")
    what = f"--arm {spec}"
    if name == "baseline":
        raise ValueError(f"{what}: duplicate or reserved name")
    src = _candidate_file(path, what)
    opts = _hip_options(_split_params(ptext, what), what, root=root) if sep else {}
    return HipArm(name=name, src=src, **opts)


def parse_hip_sweep(spec: str, root=None) -> list[HipArm]:
    """`file.hip:key=v1|v2,...` -> one HipArm per combination, named
    `<stem>[key=v1,...]` as parse_sweep names them; a D value is one
    `;`-separated list of defines (`D=A=1;B=2|A=2;B=2`)."""
    path, sep, ptext = spec.partition(":")
    what = f"--sweep {spec}"
    if not sep or not ptext:
        raise ValueError(f"{what}: give file.hip:key=v1|v2,...")
    src = _candidate_file(path, what)
    axes = [(k, v.split("|")) for k, v in _split_params(ptext, what)]
    stem = Path(src).stem
    out = []
    for combo in itertools.product(*(vals for _, vals in axes)):
        pairs = [(k, v) for (k, _), v in zip(axes, combo)]
        label = ",".join(f"{k}={v}" for k, v in pairs)
        out.append(HipArm(name=f"{stem}[{label}]", src=src,
                          **_hip_options(pairs, what, root=root)))
    return out


def hip_arms(job: Job, root=None) -> list[tuple[int | None, HipArm]]:
    """The .hip arms of a job: (index in job.arms, arm) for --arm, (None,
    arm) for each combination of a .hip --sweep."""
    out: list[tuple[int | None, HipArm]] = []
    for i, spec in enumerate(job.arms):
        name, sep, rest = split_arm(spec)
        if sep and is_hip(rest.partition(":")[0]):
            out.append((i, parse_hip_arm(spec, root=root)))
    for spec in job.sweeps:
        if is_hip(spec.partition(":")[0]):
            out += [(None, a) for a in parse_hip_sweep(spec, root=root)]
    return out


def resolve_hip_arms(job: Job, root, mode: str, out=None, lib_root=None, build=None,
                     log=None) -> Job:
    """`job` with every .hip arm (and .hip sweep) turned into an arm of
    hot_candidates/hip_op.py (hip_op_eager.py with eager=1) and
    `lib=<side library>`, and `job.hip` recording each build.

    mode "build" (host, hot_ab.py --submit): build(spec, out) builds each
    library (default hot_hip_build.build); mode "lookup" (the engine side,
    no compiler): only libraries built before are used, and a missing one is
    a ValueError giving the host commands. The tag is computed from the
    files in either mode (hot_hip_build.plan). Libraries go to `out`
    (default <root>/profiles/hot-ab/hip), which must lie inside the
    checkout `root`; `lib=` names it as the engine sees the checkout,
    `lib_root` (default root). Sweep arms come after the --arm arms."""
    import hip_notes
    import hot_hip_build as hb

    found = hip_arms(job, root=root)
    if not found:
        return job
    if mode not in ("build", "lookup"):
        raise ValueError(f"resolve_hip_arms: mode {mode!r}")
    log = log or (lambda s: print(s, flush=True))
    build = build or hb.build
    root = Path(root)
    out = Path(out) if out else root / HIP_OUT
    csrc = root / "csrc"
    arms, extra_arms, missing = list(job.arms), [], []
    records = dict(job.hip)
    built_entries: list[tuple[HipArm, hb.Spec, Path, list[dict] | None]] = []
    for idx, a in found:
        try:
            op = a.op or hb.infer_op(Path(a.src), csrc)
            spec = hb.plan(op, a.src, a.extra, a.defines, csrc)
        except (ValueError, FileNotFoundError) as e:
            raise ValueError(f"arm {a.name}: {e}") from None
        kernels = None
        if mode == "build":
            t0 = time.perf_counter()
            res = build(spec, out)
            lib = Path(res["lib"])
            kernels = res.get("kernels")
            if kernels is None:
                try:
                    meta = json.loads(lib.with_suffix(".so.json").read_text())
                    if isinstance(meta.get("kernels"), list):
                        kernels = meta["kernels"]
                except (FileNotFoundError, json.JSONDecodeError, OSError):
                    pass
            log(f"HOTAB hip arm={a.name} op={op} tag={spec.tag} "
                + (f"built in {time.perf_counter() - t0:.1f} s (precompiled headers: "
                   f"{res.get('pch')})" if res.get("built") else "built before, reused")
                + f" lib={repo_relative(str(lib), root)}")
        else:
            lib = hb.existing(spec, out)
            if lib is None:
                missing.append((a, spec))
                continue
            try:
                meta = json.loads(lib.with_suffix(".so.json").read_text())
                if isinstance(meta.get("kernels"), list):
                    kernels = meta["kernels"]
            except (FileNotFoundError, json.JSONDecodeError, OSError):
                pass
            log(f"HOTAB hip arm={a.name} op={op} tag={spec.tag} built before: {lib}")
        rel = repo_relative(str(lib), root)
        if Path(rel).is_absolute():
            raise ValueError(f"arm {a.name}: the library {lib} lies outside the checkout "
                             f"{root}, which the engine sees")
        cand = root / (HIP_CANDIDATE_EAGER if a.eager else HIP_CANDIDATE)
        reprime_sfx = ",reprime=true" if a.reprime else ""
        new = f"{a.name}={cand}:lib={repo_path(rel, lib_root or root)}{reprime_sfx}"
        if idx is None:
            extra_arms.append(new)
        else:
            arms[idx] = new
        records[a.name] = {"src": a.src, "op": op, "defines": list(a.defines),
                           "extra": list(a.extra), "eager": a.eager,
                           **({"reprime": True} if a.reprime else {}),
                           "tag": spec.tag, "lib": rel}
        built_entries.append((a, spec, lib, kernels))
    if missing:
        cmds = "\n".join(f"  {s.command(root)}" for _, s in missing)
        raise ValueError(
            f"no side library built yet for arm {', '.join(a.name for a, _ in missing)} "
            f"(the image has no HIP compiler); on the host, in the checkout:\n{cmds}\n"
            "or queue the run with hot_ab.py --submit, which builds them")

    # Per-kernel raw AMDHSA diff against the unedited reference (preferring an
    # unedited arm in the same job, else a cached unedited side lib, else _C.so
    # on the host).
    unedited_arms: dict[str, tuple[str, list[dict]]] = {}
    for a, spec, _, kernels in built_entries:
        if kernels is not None and hb.is_unedited_spec(spec, csrc):
            unedited_arms.setdefault(spec.op, (a.name, kernels))
    llvm_bin = None
    if mode == "build":
        try:
            llvm_bin = Path(hb.toolchain()[0]).parent
        except hb.ToolchainError:
            llvm_bin = None
    for a, spec, _, kernels in built_entries:
        if kernels is None:
            continue
        arm_refs = {
            op: pair for op, pair in unedited_arms.items() if pair[0] != a.name
        }
        base_k, ref_label, scoped = hb.reference_kernels(
            spec,
            out,
            root=root,
            llvm_bin=llvm_bin,
            arm_refs=arm_refs,
            allow_c_so=(mode == "build"),
        )
        diff = hip_notes.diff_kernels(base_k, kernels, scope_to_arm=scoped)
        records[a.name]["resources"] = {
            "reference": ref_label,
            "kernels": kernels,
            "diff": diff,
        }
        for line in hip_notes.format_diff_lines(diff, reference=ref_label):
            log(f"HOTAB hip_res arm={a.name} {line}")
    return dataclasses.replace(
        job, arms=arms + extra_arms,
        sweeps=[s for s in job.sweeps if not is_hip(s.partition(":")[0])], hip=records)


# Minimum uncached tail length for --cached-decode (with --append-tokens 0):
# large enough to hold a chat template suffix (`post`) plus at least one block.
CACHED_DECODE_MIN_TAIL = 64
# Uncached suffix length for the short cached-prefix correctness check.
CACHED_CHECK_SUFFIX = 64


def _align_up(n: int, block: int) -> int:
    return ((n + block - 1) // block) * block if block > 0 else n


def cached_decode_tail(block_size: int = 16) -> int:
    """Uncached tail length for `--cached-decode` when `--append-tokens 0`."""
    return _align_up(CACHED_DECODE_MIN_TAIL, max(block_size, 1))


def cached_kv_tokens_needed(
    job: Job,
    budget: int | None,
    per_step: int,
    block_size: int = 16,
    owners: int = 1,
) -> dict:
    """Conservative simultaneous KV-token requirement for a cached-context job:
    `owners` resident primed prefix sets (each sharing `max_slots` streams
    across depths + one cached-check prefix) plus the largest active cell's
    uncached suffix and decode generation tokens."""
    bs_align = max(int(block_size or 16), 1)
    max_d = max(job.depths)
    n_slots = 1 if (job.shared_prefix or job.workload == "prefill") else max(job.batches)
    # Shorter depths reuse the blocks of `stream[slot][:max_d]`; reserve one
    # boundary block per extra depth for hybrid/Mamba checkpoint alignment.
    extra_depth_blocks = max(0, len(job.depths) - 1) * bs_align
    primed_per_slot = _align_up(max_d, bs_align) + extra_depth_blocks
    check_primed = _align_up(max(job.check_depth, bs_align), bs_align)
    primed_per_owner = n_slots * primed_per_slot + check_primed

    uncached = job.append_tokens if job.append_tokens > 0 else cached_decode_tail(bs_align)
    if job.workload == "prefill":
        active_extra = _align_up(uncached + 1, bs_align)
    else:
        active_extra = 0
        for bs in job.batches:
            if bs == 1 or budget is None:
                h = 1 + job.decode_steps
            else:
                h = hold_tokens([uncached] * bs, job.decode_steps, budget, per_step)
            active_extra = max(active_extra, bs * _align_up(uncached + h, bs_align))
    # Also ensure the cached check itself fits.
    check_extra = _align_up(CACHED_CHECK_SUFFIX + job.check_tokens, bs_align)
    active_extra = max(active_extra, check_extra)
    total = owners * primed_per_owner + active_extra
    return {
        "n_slots": n_slots,
        "primed_per_owner": primed_per_owner,
        "active_extra": active_extra,
        "owners": owners,
        "total": total,
    }


def salted_owners_fit(job: Job, limits: dict, owners: int, headroom: float = 0.90) -> bool:
    """Whether `owners` distinct salted prefix sets fit simultaneously in the
    engine's KV cache (leaving `1 - headroom` slack against LRU eviction)."""
    if owners <= 1:
        return True
    kv_cap = limits.get("kv_cache_tokens")
    if kv_cap is None:
        return False
    block_size = limits.get("kv_block_size") or 16
    budget = limits.get("max_num_batched_tokens")
    per_step = 1 + (limits.get("spec_tokens") or 0)
    try:
        req = cached_kv_tokens_needed(job, budget, per_step, block_size=block_size, owners=owners)
    except ValueError:
        return False
    return req["total"] <= int(kv_cap * headroom)


_CHECK_RANK = {"identical": 0, "ids_equal": 1, "diverged": 2}


def cached_check_degraded(cold: dict, cached: dict) -> tuple[bool, str]:
    """Compare an arm's cached-prefix check verdict against its own cold check.

    Returns `(degraded, detail)`. Flags only when the cached verdict is worse
    than the cold verdict (e.g. cold identical/ids_equal but cached diverged,
    or ids_equal with a much larger logprob drift), so arithmetic-changing arms
    that already diverge cold under `--allow-divergence` are not misflagged.
    """
    rc = _CHECK_RANK.get(cold.get("status", "diverged"), 2)
    rk = _CHECK_RANK.get(cached.get("status", "diverged"), 2)
    cold_dlp = max((r.get("max_dlogprob", 0.0) for r in cold.get("requests", ())), default=0.0)
    cached_dlp = max((r.get("max_dlogprob", 0.0) for r in cached.get("requests", ())), default=0.0)
    if rk > rc:
        return True, f"cold={cold.get('status')} vs cached={cached.get('status')}"
    if rc == 1 and rk == 1 and cached_dlp > max(0.05, 5.0 * cold_dlp):
        return True, (f"cold ids_equal (max |dlp| {cold_dlp:.3g}) vs "
                      f"cached ids_equal (max |dlp| {cached_dlp:.3g})")
    return False, ""


# -- Phase 2: thermal telemetry, baseline drift, and host memory --------------


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def sample_telemetry(hwmon_root: str | Path = "/sys/class/hwmon") -> dict[str, float]:
    """Sample AMD GPU (`amdgpu`: temp, sclk, power) and CPU (`k10temp`: temp)
    hwmon sensors. Returns `{}` when sysfs hwmon is unavailable."""
    root = Path(hwmon_root)
    if not root.is_dir():
        return {}
    out: dict[str, float] = {}
    for d in sorted(root.glob("hwmon*")):
        try:
            name = (d / "name").read_text().strip()
        except OSError:
            continue
        if name == "amdgpu" and "gpu_temp_c" not in out:
            t = _read_int(d / "temp1_input")
            if t is not None:
                out["gpu_temp_c"] = round(t / 1000.0, 1)
            f = _read_int(d / "freq1_input")
            if f is not None:
                out["gpu_sclk_mhz"] = round(f / 1e6, 1)
            p = _read_int(d / "power1_average")
            if p is None:
                p = _read_int(d / "power1_input")
            if p is not None:
                out["gpu_power_w"] = round(p / 1e6, 2)
        elif name == "k10temp" and "cpu_temp_c" not in out:
            t = _read_int(d / "temp1_input")
            if t is not None:
                out["cpu_temp_c"] = round(t / 1000.0, 1)
    return out


def telemetry_summary(rounds: list[dict]) -> dict[str, dict[str, float]]:
    """Aggregate min/median/max across round telemetry snapshots."""
    buckets: dict[str, list[float]] = {}
    for r in rounds:
        tel = r.get("telemetry") or {}
        for phase in ("before", "after"):
            snap = tel.get(phase) or {}
            for k, v in snap.items():
                if _finite(v):
                    buckets.setdefault(k, []).append(float(v))
    return {
        k: {
            "min": min(vs),
            "median": round(statistics.median(vs), 2),
            "max": max(vs),
            "n": len(vs),
        }
        for k, vs in sorted(buckets.items())
        if vs
    }


def baseline_drift(
    rounds: list[dict],
    baseline: str = "baseline",
    threshold: float = 0.02,
    min_rounds: int = 4,
) -> dict:
    """Detect within-job baseline slowdown (early half median vs late half
    median). `slowdown > 0` means the baseline got slower over time."""
    n_baseline = sum(1 for r in rounds if r.get("arm") == baseline)
    by_metric: dict[str, list[tuple[int, float]]] = {}
    for r in rounds:
        if r.get("arm") != baseline:
            continue
        rnd = r.get("round", 0)
        for m, v in (r.get("metrics") or {}).items():
            if _finite(v):
                by_metric.setdefault(m, []).append((rnd, float(v)))
    metrics: dict[str, dict] = {}
    drifted: list[str] = []
    for m, pairs in by_metric.items():
        if len(pairs) < min_rounds:
            continue
        try:
            direction = metric_direction(m)
        except ValueError:
            continue
        vals = [v for _, v in sorted(pairs)]
        mid = len(vals) // 2
        early = statistics.median(vals[:mid])
        late = statistics.median(vals[mid:])
        if not early:
            continue
        rel = (late - early) / early
        slowdown = -direction * rel
        flag = slowdown > threshold
        metrics[m] = {
            "n": len(vals),
            "early_median": early,
            "late_median": late,
            "rel_change": rel,
            "slowdown": slowdown,
            "drifted": flag,
        }
        if flag:
            drifted.append(m)
    out = {
        "threshold": threshold,
        "min_rounds": min_rounds,
        "n_baseline": n_baseline,
        "drifted": drifted,
        "metrics": metrics,
    }
    if not metrics and n_baseline > 0:
        out["skipped"] = f"need >= {min_rounds} baseline rounds (got {n_baseline})"
    return out


def host_mem_snapshot() -> dict[str, int]:
    """Process VmRSS/VmHWM and host MemAvailable in bytes (best effort)."""
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                out["rss_bytes"] = int(line.split()[1]) * 1024
            elif line.startswith("VmHWM:"):
                out["hwm_bytes"] = int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                out["host_avail_bytes"] = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    return out


def limit_errors(job: Job, plan: dict, limits: dict) -> list[str]:
    """What in `job` exceeds a server's engine `limits` (hot_ab.py
    Session.limits: max_model_len, max_num_seqs, max_num_batched_tokens,
    spec_tokens, draft, prefix_caching, kv_cache_tokens, kv_block_size);
    empty when it fits. Missing limits are not checked."""
    errs = []
    max_len = limits.get("max_model_len")
    seqs = limits.get("max_num_seqs")
    decode = job.workload != "prefill"
    cached = job.uses_prefix_cache
    if cached and limits.get("prefix_caching") is False:
        errs.append("job uses cached context (--append-tokens / --cached-decode), "
                    "but the engine was started without --prefix-caching")
    if seqs is not None and decode and max(job.batches) > seqs:
        errs.append(f"batch {max(job.batches)} > the server's max_num_seqs {seqs}")
    block_size = limits.get("kv_block_size") or 16
    budget = limits.get("max_num_batched_tokens")
    per_step = 1 + (limits.get("spec_tokens") or 0)
    if max_len is not None:
        d = max(job.depths)
        prompt_len = d + job.append_tokens
        plabel = f"depth {d} + {job.append_tokens} append" if job.append_tokens else f"depth {d}"
        if decode and prompt_len + 1 + job.decode_steps > max_len:
            errs.append(f"{plabel} + 1 + {job.decode_steps} decode steps > the "
                        f"server's max_model_len {max_len}")
        elif not decode and prompt_len + 1 > max_len:
            errs.append(f"{plabel} + 1 > the server's max_model_len {max_len}")
        check_len = job.check_depth + (CACHED_CHECK_SUFFIX if cached else 0)
        clabel = (f"check depth {job.check_depth} + {CACHED_CHECK_SUFFIX} suffix"
                  if cached else f"check depth {job.check_depth}")
        if check_len + job.check_tokens > max_len:
            errs.append(f"{clabel} + {job.check_tokens} tokens > the "
                        f"server's max_model_len {max_len}")
        if budget is not None and decode:
            uncached = (
                job.append_tokens if job.append_tokens > 0
                else cached_decode_tail(block_size) if cached
                else None
            )
            for bs in job.batches:
                for depth in job.depths:
                    if bs == 1:
                        continue
                    plen = depth + job.append_tokens
                    prefill_lens = [depth] * bs if uncached is None else [uncached] * bs
                    try:
                        need = plen + hold_tokens(prefill_lens, job.decode_steps, budget, per_step)
                    except ValueError as e:
                        errs.append(f"batch {bs} at {depth}: {e}")
                        continue
                    if need > max_len:
                        errs.append(f"batch {bs} at {depth}: {need} tokens > the server's "
                                    f"max_model_len {max_len}")
    if cached and limits.get("kv_cache_tokens") is not None:
        kv_cap = int(limits["kv_cache_tokens"])
        try:
            req = cached_kv_tokens_needed(job, budget, per_step, block_size=block_size, owners=1)
        except ValueError:
            req = None
        if req is not None and req["total"] > kv_cap:
            hint = (
                " (try --shared-prefix, smaller --depths/--batches, or higher --gpu-util)"
                if not job.shared_prefix and decode and max(job.batches) > 1
                else " (try smaller --depths/--batches or higher --gpu-util)"
            )
            errs.append(
                f"cached workload needs ~{req['total']} KV tokens "
                f"({req['primed_per_owner']} primed across {req['n_slots']} slot(s) + "
                f"{req['active_extra']} active) > server KV capacity {kv_cap}{hint}"
            )
    primary = (plan.get("sequential") or plan.get("screen") or {}).get("primary") or job.primary
    if primary and limits.get("draft") is not None:
        names = metric_names(
            job.depths, job.batches, bool(limits["draft"]), job.workload, job.append_tokens
        )
        if primary not in names:
            errs.append(f"--primary {primary}: not a metric of this workload "
                        f"({', '.join(names)})")
    return errs


def new_job_id(t: float | None = None) -> str:
    """Sortable job id: UTC time to the microsecond, then the pid (host and
    container share the clock, not the time zone)."""
    t = time.time() if t is None else t
    return (time.strftime("%Y%m%d-%H%M%S", time.gmtime(t))
            + f"-{int(t * 1e6) % 1000000:06d}-{os.getpid()}")


def format_status(state: str, code: int | None = None, reason: str | None = None) -> str:
    """`running`, `done <code>` or `failed <code>: <reason>` (one line)."""
    out = state if code is None else f"{state} {code}"
    if reason:
        out += ": " + " | ".join(str(reason).splitlines())
    return out + "\n"


def parse_status(text: str) -> dict:
    """{"state", "code", "reason"} of a status file (format_status)."""
    head, _, reason = text.strip().partition(": ")
    state, _, code = head.partition(" ")
    return {"state": state, "code": int(code) if code.lstrip("-").isdigit() else None,
            "reason": reason or None}


class Spool:
    """hot_ab.py's job spool directory:

    - queue/<id>.json: submitted jobs, run in name order; queue/stop asks
      the server to end after its current job
    - jobs/<id>/job.json (the claimed job), log (its output), status
    - server.json: pid, recipe, limits, state and heartbeat of the server
    """

    def __init__(self, root):
        self.root = Path(root)
        self.queue = self.root / "queue"
        self.jobs = self.root / "jobs"
        self.server_file = self.root / "server.json"
        self.stop_file = self.queue / "stop"
        self.owner: tuple[int, int] | None = None

    def create(self) -> None:
        """Make the directories (server side). Run as root (the container),
        everything the server makes is given to the owner of the nearest
        existing parent, so a host user can still submit and clean up."""
        self.owner = host_owner(self.root)
        for d in (self.root, self.queue, self.jobs):
            d.mkdir(parents=True, exist_ok=True)
            self.own(d)

    def own(self, path) -> None:
        if self.owner is not None:
            os.chown(path, *self.owner)

    def write(self, path, text: str) -> None:
        """Atomic: write <path>.tmp, then rename it over path."""
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text)
        self.own(tmp)
        os.replace(tmp, path)

    def job_dir(self, jid: str) -> Path:
        return self.jobs / jid

    def submit(self, job: Job, **meta) -> str:
        """Queue `job`; returns its id."""
        jid = new_job_id()
        rec = {"id": jid, "submitted": time.time(), **meta, "job": job.to_dict()}
        self.write(self.queue / f"{jid}.json", json.dumps(rec, indent=1))
        return jid

    def pending(self) -> list[Path]:
        """Queued jobs in run order."""
        return sorted(self.queue.glob("*.json"))

    def claim(self, path: Path) -> tuple[str, Path]:
        """Move a queued job to jobs/<id>/job.json; (id, its directory)."""
        jid = path.stem
        d = self.job_dir(jid)
        d.mkdir(parents=True, exist_ok=True)
        self.own(d)
        os.replace(path, d / "job.json")
        return jid, d

    def write_status(self, jid: str, state: str, code: int | None = None,
                     reason: str | None = None) -> None:
        self.write(self.job_dir(jid) / "status", format_status(state, code, reason))

    def read_status(self, jid: str) -> dict | None:
        try:
            return parse_status((self.job_dir(jid) / "status").read_text())
        except FileNotFoundError:
            return None

    def orphaned(self) -> list[str]:
        """Jobs still `running`: left by a server that died (call it only
        when no server is alive)."""
        return [d.name for d in sorted(self.jobs.glob("*")) if d.is_dir()
                and (self.read_status(d.name) or {}).get("state") == "running"]

    def write_server(self, info: dict) -> None:
        self.write(self.server_file, json.dumps(info, indent=1))

    def server(self) -> dict | None:
        try:
            return json.loads(self.server_file.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def alive(self, now: float | None = None, stale: float = STALE_S) -> tuple[bool, str]:
        """(whether a server is running on this spool, why not)."""
        info = self.server()
        if info is None:
            return False, (f"no server: {self.server_file} is missing "
                           f"(start one with hot_ab.py --serve {self.root})")
        if info.get("state") == "stopped":
            return False, (f"no server: the server on {self.root} stopped"
                           + (f" ({info['reason']})" if info.get("reason") else ""))
        age = (time.time() if now is None else now) - float(info.get("heartbeat", 0))
        if age > stale:
            return False, (f"no server: the heartbeat in {self.server_file} is {age:.0f} s old "
                           f"(pid {info.get('pid')} on {info.get('host')} died); start one "
                           f"with hot_ab.py --serve {self.root}")
        return True, ""

    def reap_stale(self, now: float | None = None, stale: float = STALE_S) -> bool:
        """If server.json is still active past `stale`, mark the server stopped
        and fail any orphaned `running` jobs so dead spools do not stay marked
        running."""
        info = self.server()
        if info is None or info.get("state") == "stopped":
            return False
        t = time.time() if now is None else now
        age = t - float(info.get("heartbeat", 0))
        if age <= stale:
            return False
        reason = f"server died (stale heartbeat: {age:.0f} s)"
        info = dict(info, state="stopped", job=None, stopped=t, reason=reason)
        self.write_server(info)
        for jid in self.orphaned():
            self.write_status(jid, "failed", 1, reason)
        return True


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
