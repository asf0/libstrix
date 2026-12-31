# SPDX-License-Identifier: GPL-3.0-only
"""Sweep C++ dispatch environment threshold knobs in a live engine.

Sets one or more audited `STRIX_*` runtime dispatch knobs, refreshes C++ cached
values via `torch.ops.strix.dispatch_init(group)`, resets any Python-side cached
copies, and lets hot_ab recapture CUDA graphs; `undo()` restores the prior
environment and refreshes both C++ and Python caches again.

Only variables explicitly audited as `live_safe=True` in `_KNOB_META` are
accepted; unaudited or load-time variables are refused so a live arm cannot
silently disagree with startup-time weight layouts or init-bound state.

    --arm skinny8=bench/model/hot_candidates/strix_env.py:var=STRIX_FQ4_SKINNY_MAX,val=8
    --sweep bench/model/hot_candidates/strix_env.py:var=STRIX_FQ4_SKINNY_MAX,val=4|8|12|16
    --arm combo=bench/model/hot_candidates/strix_env.py:set=STRIX_FQ4_SKINNY_MAX=8;STRIX_FQ4_STREAM_MAX=64
    --arm dflt=bench/model/hot_candidates/strix_env.py:var=STRIX_FQ4_SKINNY_MAX,val=none
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {
    "set": None,
    "var": None,
    "val": None,
    "group": None,
    "op": None,
    "wrap": None,
}
RECAPTURE_ONLY = True


def _reset_dense_w8_stream_min() -> None:
    """Clear Python's cached STRIX_DENSE_W8_STREAM_MIN in strix_vllm.dense_w8."""
    mod = sys.modules.get("strix_vllm.dense_w8")
    if mod is not None and isinstance(getattr(mod, "_STREAM", None), dict):
        mod._STREAM["min"] = None


# Audited runtime dispatch knobs.
# - `cached`: True for C++ `env::Var` variables (re-read via dispatch_init(group)),
#   False for per-call `env::get_int` / `env::raw` knobs.
# - `group`: `dispatch_init(group)` group name (None when not cached in C++).
# - `op`: default `strix::<op>` wrapped via `_override.Override` for the no-op guard.
# - `live_safe`: audited safe to change between recaptures in a live engine.
# - `note`: exact C++ read site / audit rationale.
# - `reason`: why `live_safe=False` knobs are refused live.
# - `py_reset`: optional zero-arg callback clearing any Python-side cache of the var.
_KNOB_META: dict[str, dict] = {
    # -- C++ env::Var (cached; reset by dispatch_init) --
    "STRIX_FQ4_SKINNY_MAX": {
        "cached": True,
        "group": "fq4",
        "op": "linear_fq4",
        "live_safe": True,
        "note": "csrc/dispatch/linear_fq4.cpp:kSkinnyMax (When::kFirstCall; runtime kernel threshold)",
    },
    "STRIX_FQ4_STREAM_MAX": {
        "cached": True,
        "group": "fq4",
        "op": "linear_fq4",
        "live_safe": True,
        "note": "csrc/dispatch/linear_fq4.cpp:kStreamMax (When::kFirstCall; runtime kernel threshold)",
    },
    "STRIX_FQ4_DEQUANT_MIN_M": {
        "cached": True,
        "group": "fq4",
        "op": "linear_fq4",
        "live_safe": True,
        "note": "csrc/dispatch/linear_fq4.cpp:kDequantMinM (When::kFirstCall; runtime kernel threshold)",
    },
    "STRIX_DENSE_W8_STREAM_MIN": {
        "cached": True,
        "group": "dense_w8",
        "op": "dense_w8",
        "live_safe": True,
        "note": "csrc/dispatch/dense_w8.cpp:kStreamMin (When::kFirstCall) + python/strix_vllm/dense_w8.py:_STREAM['min']",
        "py_reset": _reset_dense_w8_stream_min,
    },
    "STRIX_W8A16_STREAM_MIN": {
        "cached": True,
        "group": "linear",
        "op": "linear_w8a16",
        "live_safe": True,
        "note": "csrc/dispatch/linear_wna16.cpp:kW8StreamMin (When::kFirstCall; runtime kernel threshold)",
    },
    "STRIX_MOE_BM64_ROWS": {
        "cached": True,
        "group": "moe",
        "op": "moe_rows_blocks",
        "live_safe": True,
        "note": "csrc/dispatch/moe_common.cpp:kBm64Rows (When::kImport; runtime tile policy in rows_blocks)",
    },
    "STRIX_MOE_W4A8_MIN_TOKENS": {
        "cached": True,
        "group": "moe",
        "op": "moe_w4a8_ok",
        "live_safe": True,
        "note": "csrc/dispatch/moe_common.cpp:kW4a8MinTokens (When::kImport; runtime route gate in moe_bf16_wna16.cpp)",
    },
    "STRIX_MOE_W4_DECODE_MAX_TOKENS": {
        "cached": True,
        "group": "moe",
        "op": "moe_w4_decode_ok",
        "live_safe": True,
        "note": "csrc/dispatch/moe_common.cpp:kW4DecodeMaxTokens (When::kImport; runtime route gate in moe_bf16_wna16.cpp)",
    },
    "STRIX_MOE_W8A8_DECODE_MAX_TOKENS": {
        "cached": True,
        "group": "moe",
        "op": "moe_int8_plan",
        "live_safe": True,
        "note": "csrc/dispatch/moe_common.cpp:kW8a8DecodeMaxTokens (When::kImport; runtime route gate in moe_fp8_int8.cpp)",
    },
    "STRIX_MOE_W8A8_PREFILL_MIN_TOKENS": {
        "cached": True,
        "group": "moe",
        "op": "moe_int8_plan",
        "live_safe": True,
        "note": "csrc/dispatch/moe_common.cpp:kW8a8PrefillMinTokens (When::kImport; runtime route gate in moe_fp8_int8.cpp)",
    },
    "STRIX_MOE_FP8_DECODE_MAX_TOKENS": {
        "cached": True,
        "group": "moe",
        "op": "moe_fp8_plan",
        "live_safe": True,
        "note": "csrc/dispatch/moe_common.cpp:kFp8DecodeMaxTokens (When::kImport; runtime route gate in moe_fp8_int8.cpp)",
    },
    # -- Function-local static (NOT reset by dispatch_init; refused live) --
    "STRIX_FQ4_PREFILL": {
        "cached": False,
        "group": None,
        "op": "linear_fq4",
        "live_safe": False,
        "note": "csrc/dispatch/linear_fq4.cpp:prefill_w4a16() caches in function-local static",
        "reason": "cached in function-local static in csrc/dispatch/linear_fq4.cpp:prefill_w4a16() (not reset by dispatch_init)",
    },
    # -- Per-call C++ env::get_int / env::raw runtime dispatch knobs --
    "STRIX_W5_GEMV_MAX": {
        "cached": False,
        "group": None,
        "op": "linear_w5",
        "live_safe": True,
        "note": "csrc/dispatch/linear_w5.cpp:choose() reads env::get_int per call",
    },
    "STRIX_MOE_W4A8_BLOCK": {
        "cached": False,
        "group": None,
        "op": "moe_w4a8_blocks",
        "live_safe": True,
        "note": "csrc/dispatch/moe_common.cpp:w4a8_blocks() reads env::raw per call",
    },
    "STRIX_MOE_W8A8_BLOCK": {
        "cached": False,
        "group": None,
        "op": "moe_w8a8_blocks",
        "live_safe": True,
        "note": "csrc/dispatch/moe_fp8_int8.cpp:w8a8_blocks() reads env::raw per call",
    },
    "STRIX_INKLING2_GEMM_CFG": {
        "cached": False,
        "group": None,
        "op": "inkling2_moe_choose",
        "live_safe": True,
        "note": "csrc/dispatch/inkling2_moe.cpp:gemm_cfg() reads env::get_int per call",
    },
    "STRIX_INKLING2_GEMV_MAX_TOKENS": {
        "cached": False,
        "group": None,
        "op": "inkling2_moe_choose",
        "live_safe": True,
        "note": "csrc/dispatch/inkling2_moe.cpp:choose() reads env::get_int per call",
    },
    "STRIX_INKLING2_LOOP_SPLIT_MIN_TOKENS": {
        "cached": False,
        "group": None,
        "op": "inkling2_loop_choose",
        "live_safe": True,
        "note": "csrc/dispatch/inkling2_loop.cpp:split_ok() reads env::get_int per call",
    },
    "STRIX_INKLING2_LOOP_SPLIT_MAX_TOKENS": {
        "cached": False,
        "group": None,
        "op": "inkling2_loop_choose",
        "live_safe": True,
        "note": "csrc/dispatch/inkling2_loop.cpp:split_ok() reads env::get_int per call",
    },
    "STRIX_INKLING2_LOOP_HIP_MIN_TOKENS": {
        "cached": False,
        "group": None,
        "op": "inkling2_loop_choose",
        "live_safe": True,
        "note": "csrc/dispatch/inkling2_loop.cpp:blend_ok() reads env::get_int per call",
    },
    "STRIX_INKLING2_LOOP_HIP_MAX_TOKENS": {
        "cached": False,
        "group": None,
        "op": "inkling2_loop_choose",
        "live_safe": True,
        "note": "csrc/dispatch/inkling2_loop.cpp:blend_ok() reads env::get_int per call",
    },
    "STRIX_INKLING2_LOOP_BIG_MIN_TOKENS": {
        "cached": False,
        "group": None,
        "op": "inkling2_loop_choose",
        "live_safe": True,
        "note": "csrc/dispatch/inkling2_loop.cpp:big_ok() reads env::get_int per call",
    },
    "STRIX_INKLING2_LOOP_BIG_MAX_TOKENS": {
        "cached": False,
        "group": None,
        "op": "inkling2_loop_choose",
        "live_safe": True,
        "note": "csrc/dispatch/inkling2_loop.cpp:big_ok() reads env::get_int per call",
    },
}

CACHED_VARS: frozenset[str] = frozenset(k for k, m in _KNOB_META.items() if m["cached"])


def _parse_assignments(set_spec, var, val) -> dict[str, str | None]:
    """Parse `set=K=V;K2=V2` and/or `var=K,val=V` into {name: str_or_None}."""
    out: dict[str, str | None] = {}
    if set_spec is not None:
        for item in str(set_spec).split(";"):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(
                    f"strix_env: set={set_spec!r}: expected VAR=VAL (or VAR= to unset), got {item!r}"
                )
            k, _, v = item.partition("=")
            k = k.strip()
            if not k:
                raise ValueError(f"strix_env: empty variable name in {item!r}")
            if k in out:
                raise ValueError(f"strix_env: variable {k} given twice")
            out[k] = None if v == "" else v
    if var is not None:
        k = str(var).strip()
        if not k:
            raise ValueError("strix_env: var= is empty")
        if k in out:
            raise ValueError(f"strix_env: variable {k} given in both set= and var=")
        out[k] = None if val is None or val == "" else str(val)
    elif val is not None:
        raise ValueError("strix_env: val= requires var=")
    if not out:
        raise ValueError("strix_env: give var=NAME,val=VALUE or set=NAME=VALUE[;...]")
    return out


def _validate_knobs(assignments: dict[str, str | None]) -> list[tuple[str, dict]]:
    entries: list[tuple[str, dict]] = []
    for k in assignments:
        meta = _KNOB_META.get(k)
        if meta is None:
            raise ValueError(
                f"strix_env: {k} is not an audited live-safe dispatch knob "
                "(load-time or unaudited env vars need a --recipe override; "
                "audit and add it to strix_env._KNOB_META if it is safe to change live)"
            )
        if not meta.get("live_safe"):
            why = meta.get("reason") or "not live-safe"
            raise ValueError(f"strix_env: {k} cannot be changed live ({why}); use --recipe")
        entries.append((k, meta))
    return entries


def _wrap_python(target: str):
    from hot_swap_ext import counted

    mod_name, attr = target.split(":", 1)
    mod = importlib.import_module(mod_name)
    if "." in attr:
        cls_name, meth = attr.split(".", 1)
        owner = getattr(mod, cls_name)
        orig = owner.__dict__[meth]
        attr_name = meth
    else:
        owner = mod
        orig = getattr(owner, attr)
        attr_name = attr
    setattr(owner, attr_name, counted(orig, name=attr))
    return owner, attr_name, orig


def patch(set=None, var=None, val=None, group=None, op=None, wrap=None):
    import torch
    from _override import Override

    assignments = _parse_assignments(set, var, val)
    entries = _validate_knobs(assignments)

    # Determine dispatch_init groups and Python cache resets.
    groups: list[str] = []
    if group is not None:
        groups.append(str(group))
    else:
        for _, meta in entries:
            g = meta.get("group")
            if g and g not in groups:
                groups.append(g)

    py_resets: list[Callable[[], None]] = []
    for _, meta in entries:
        fn = meta.get("py_reset")
        if fn is not None and fn not in py_resets:
            py_resets.append(fn)

    # Install counted guard target(s).
    wrapped = []
    overrides: list[Override] = []
    if wrap is not None:
        wrapped.append(_wrap_python(str(wrap)))
    else:
        ops: list[str] = []
        if op is not None:
            ops = [o.strip() for o in str(op).split(";") if o.strip()]
        else:
            for _, meta in entries:
                o = meta.get("op")
                if o and o not in ops:
                    ops.append(o)
        if not ops:
            raise ValueError(
                "strix_env: no default op for the no-op guard; pass op=<strix_op> or wrap=mod:attr"
            )
        for op_name in ops:
            ov = Override("strix", "CUDA")
            if not ov.has_kernel(op_name):
                ov = Override("strix", "CompositeExplicitAutograd")
            ov.wrap(op_name, lambda orig, *a, **kw: orig(*a, **kw))
            overrides.append(ov)

    # Snapshot and apply env changes, then refresh C++ and Python caches.
    old_env = {k: os.environ.get(k) for k in assignments}
    for k, v in assignments.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

    def _refresh() -> None:
        for g in groups:
            touched = int(torch.ops.strix.dispatch_init(g))
            if touched <= 0:
                raise RuntimeError(
                    f"strix_env: dispatch_init({g!r}) touched {touched} variables "
                    "(expected > 0 for cached dispatch group)"
                )
        for fn in py_resets:
            fn()

    try:
        _refresh()
    except BaseException:
        for ov in reversed(overrides):
            ov.undo()
        for owner, attr_name, orig in wrapped:
            setattr(owner, attr_name, orig)
        for k, prev in old_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        raise

    def undo() -> None:
        for ov in reversed(overrides):
            ov.undo()
        for owner, attr_name, orig in wrapped:
            setattr(owner, attr_name, orig)
        for k, prev in old_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        _refresh()

    return undo
