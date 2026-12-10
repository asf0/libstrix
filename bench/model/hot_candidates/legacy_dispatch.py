# SPDX-License-Identifier: GPL-3.0-only
"""The speed A/B of the Python-to-C++ dispatch move: one family's dispatch
back on the frozen Python routing of tests/legacy, in the same engine, on the
same kernels, so the baseline (C++ dispatch) and this arm must be
token-identical and differ only in host-side routing cost.

    --arm legacy=bench/model/hot_candidates/legacy_dispatch.py:family=w8a8
    --arm legacy=bench/model/hot_candidates/legacy_dispatch.py:family=fp8+moe_common
    --arm legacy=bench/model/hot_candidates/legacy_dispatch.py:family=all

What each family puts back (FAMILIES below):

| family | overridden | with (tests/legacy) |
| --- | --- | --- |
| `w8a8` | `strix::linear_w8a8` at CUDA | `int8._apply_impl` |
| `mxfp4` | `strix::linear_mxfp4` at CUDA | `mxfp4._apply_impl` |
| `fp8` | `strix::linear_fp8` at CUDA | `fp8._apply_impl` (skinny table included) |
| `wna16` | `strix::linear_w8a16`, `strix::linear_w4a16` at CUDA | `linear._apply_impl`, `linear._w4_apply_impl` |
| `dense_w8` | `strix::dense_w8`, `lm_head_w8`, `lm_head_w8_rescore`, `lm_head_w8_rescore_top` at CUDA | `dense_w8._impl` (with `stream_on` as its `_STREAM["on"]`), `lm_head_w8.head_logits`, `rescore_logits`, `rescore_with_top` |
| `moe_common` | the MoE policy ops (no tensor: CompositeExplicitAutograd), `moe_decode_aligned` and `moe_decode_pair` at CUDA | `moe.strix_blocks`, `rows_blocks`, `bf16_blocks`, `fp8_raw_blocks`, `fp8_blocks`, `wna16_blocks`, `w4a8_blocks`, `strix_moe_ok`, the three `*_decode_geometry` (frozen Python registry), `_decode_aligned`, `_run_decode` minus moe_sum |
| `moe_bf16` | the class of the live `StrixTritonExperts` objects (strix_vllm.moe_bf16) | legacy `moe._make_experts_cls()` |
| `moe_wna16` | ... `StrixTritonWNA16Experts` (strix_vllm.moe_wna16) | `moe._make_wna16_experts_cls()` |
| `moe_fp8` | ... `StrixFp8Experts` (strix_vllm.moe_fp8) | `moe._make_fp8_experts_cls()` |
| `moe_int8` | ... `StrixInt8Experts` (strix_vllm.moe_int8) | `moe._make_int8_experts_cls(decode, prefill)` with the live class's flags |
| `all` | every family above, each target optional (no model has them all) | |

- The override sits at the dispatcher, so the family op's callers (the vLLM
  kernel classes, Inductor's extern calls, C++ callers of the policy ops) all
  reach it. The legacy function then calls the kernels through
  `torch.ops.strix` (and F.linear), as the old `direct_register_custom_op`
  impls did: one Python trampoline per call either way.
- The MoE expert families have no single op: their routing is the experts
  class (gates, plan op, run op, moe_align_block_size, moe_sum). The arm
  sets each live experts object's `__class__` to the legacy class built by
  the frozen factory (a subclass of the same vLLM base, so the instance
  layout and attributes match: `_raw`, `_raw_w2`, `_decode`, `_strix_w4a8`,
  `_strix_w4_decode` are set by both `__init__`s), with `apply` counted.
  Swapping `apply` alone would not do: the legacy `apply` calls helpers
  whose signatures changed (`_strix_ok`) and `super()` bound to the legacy
  class. Undo puts each object's class back.
- Load-time ops (`w8a8_prep`, `fp8_prep_*`, `dense_w8_quantize` /
  `_convert`, `lm_head_w8_quantize` / `_check`, the MoE pads, `moe_init`)
  are not overridden: the weights are laid out already when an arm swaps in, and
  their bytes are checked by the GPU bitwise tests.
- RECAPTURE_ONLY: everything runs inside opaque ops (the family op, the MoE
  runner), outside the torch.compile trace; the decode graphs bake the
  legacy route's kernels at capture.
- Each overridden op is a counted target (_override.Override): the no-op
  guard rejects the arm if the model never calls one. Ops a model may not
  call are optional within a family (the decode routes, the policy op of a
  quantization the checkpoint does not have, the LM head ops); the family's
  main op is not. An expert family named on a model without its experts
  class fails at swap; under `family=all` it is skipped.
- tests/legacy is not in the image (only python/ is copied): it is loaded
  from the checkout mounted at /work, next to this file (ROOT/tests/legacy),
  the way _checkout.py loads plugin files. While the arm is in, the legacy
  modules' `torch` is the real module, not legacy's recording proxy, so the
  routing pays exactly the old attribute lookups.

`key=Meta` (tests only) registers the tensor ops at the Meta key, so the CPU
tests run the legacy routing on meta tensors.

Adding a family when its C++ op lands (FAMILIES): one `_op` / `_policy`
entry per op, `_op(name, lambda L: <legacy function with the op's schema>)`
(an adapter when the schema differs, as `_dense_w8`); an experts class is
`_experts(live module, class name, lambda L, live_cls: <legacy class>)`.
Families named in PENDING fail with what to add.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"family": None, "key": None}
RECAPTURE_ONLY = True

ROOT = Path(__file__).resolve().parents[3]
LEGACY = ROOT / "tests" / "legacy"

_POLICY_KEY = "CompositeExplicitAutograd"


class _Entry(NamedTuple):
    kind: str  # "op" (tensor op, key CUDA), "policy" (no tensor, composite), "experts"
    name: str  # op name, or "module:Class" for an experts class
    make: Callable  # make(load) -> the legacy function; experts: make(load, live_cls)
    optional: str | None = None


def _op(name, make, optional=None) -> _Entry:
    return _Entry("op", name, make, optional)


def _policy(name, make, optional=None) -> _Entry:
    return _Entry("policy", name, make, optional)


def _experts(module, cls_name, make, optional=None) -> _Entry:
    return _Entry("experts", f"{module}:{cls_name}", make, optional)


def _as_list(fn):
    """A legacy policy returns a tuple; the op returns int[]."""

    def policy(*args):
        return list(fn(*args))

    policy.__name__ = getattr(fn, "__name__", "policy")
    return policy


def _decode_pair(L):
    """moe_decode_pair's schema on top of legacy moe._run_decode: the same
    two moe_decode calls into the caller's buffers; moe_sum stays with the
    caller (the C++ op leaves it there too)."""
    import types

    run = L("moe")._run_decode
    no_sum = types.SimpleNamespace(moe_sum=lambda *a, **k: None)

    def decode_pair(cache2, cache3, x, w1, w2, s1, s2, topk_weights, topk_ids, activation,
                    router_weight_on_input, mode):
        # _run_decode sizes its buffers from the workspaces with vLLM's
        # _resize_cache (a view of the first elements): cache2 / cache3 are
        # those views already, so it lands on the same memory.
        run(no_sum, None, x, w1, w2, s1, s2, topk_weights, topk_ids,
            types.SimpleNamespace(value=activation), cache2, cache3,
            router_weight_on_input, mode)

    return decode_pair


def _dense_w8(L):
    """strix::dense_w8's schema on legacy dense_w8._impl: `stream_on` (an
    op argument, fixed at trace time) is what the old plugin kept in the
    module's _STREAM["on"]."""
    mod = L("dense_w8")
    impl, stream = mod._impl, mod._STREAM

    def dense_w8(x, weight, w_q, w_s, bias, cu_count, group, stream_on):
        stream["on"] = stream_on
        return impl(x, weight, w_q, w_s, bias, cu_count, group)

    return dense_w8


def _int8_experts(L, live):
    return L("moe")._make_int8_experts_cls(decode=live._decode, prefill=live._prefill)


_DECODE = "only models with a strix MoE decode route (moe_decode) call it"
_HEAD = "only models with the int8 LM head (lm_head_w8 mode) call it"
_W4 = "W4A16 MoE checkpoints only"
_FP8 = "FP8 MoE checkpoints only"
_INT8 = "W8A8 MoE checkpoints only"

FAMILIES: dict[str, tuple[_Entry, ...]] = {
    "w8a8": (_op("linear_w8a8", lambda L: L("int8")._apply_impl),),
    "mxfp4": (_op("linear_mxfp4", lambda L: L("mxfp4")._apply_impl),),
    "fp8": (_op("linear_fp8", lambda L: L("fp8")._apply_impl),),
    "wna16": (
        _op("linear_w8a16", lambda L: L("linear")._apply_impl,
            "W8A16 checkpoints only (a W4A16 one calls linear_w4a16)"),
        _op("linear_w4a16", lambda L: L("linear")._w4_apply_impl,
            "W4A16 checkpoints only (a W8A16 one calls linear_w8a16)"),
    ),
    "dense_w8": (
        _op("dense_w8", _dense_w8),
        _op("lm_head_w8", lambda L: L("lm_head_w8").head_logits, _HEAD),
        _op("lm_head_w8_rescore", lambda L: L("lm_head_w8").rescore_logits,
            "the lm_head_w8 rescore mode only"),
        _op("lm_head_w8_rescore_top", lambda L: L("lm_head_w8").rescore_with_top,
            "the rescore mode's callers that want the indices only"),
    ),
    "moe_common": (
        _policy("moe_strix_blocks", lambda L: _as_list(L("moe").strix_blocks),
                "called by the family policies only on some routes"),
        _policy("moe_rows_blocks", lambda L: _as_list(L("moe").rows_blocks), _INT8),
        _policy("moe_bf16_blocks", lambda L: _as_list(L("moe").bf16_blocks),
                "bf16 MoE checkpoints only"),
        _policy("moe_fp8_raw_blocks", lambda L: _as_list(L("moe").fp8_raw_blocks), _FP8),
        _policy("moe_fp8_blocks", lambda L: _as_list(L("moe").fp8_blocks), _FP8),
        _policy("moe_wna16_blocks", lambda L: _as_list(L("moe").wna16_blocks), _W4),
        _policy("moe_w4a8_blocks", lambda L: _as_list(L("moe").w4a8_blocks),
                "W4A16 MoE prefill of >= STRIX_MOE_W4A8_MIN_TOKENS only"),
        _policy("moe_min_rows_ok", lambda L: L("moe").strix_moe_ok,
                "the bf16 / W4A16 Triton floor; other checkpoints never ask"),
        _policy("moe_w4_decode_geometry", lambda L: L("moe")._w4_decode_geometry, _W4),
        _policy("moe_w8a8_decode_geometry", lambda L: L("moe")._w8a8_decode_geometry, _INT8),
        _policy("moe_fp8_decode_geometry", lambda L: L("moe")._decode_geometry, _FP8),
        _op("moe_decode_aligned", lambda L: L("moe")._decode_aligned, _DECODE),
        _op("moe_decode_pair", _decode_pair, _DECODE),
    ),
    "moe_bf16": (_experts("strix_vllm.moe_bf16", "StrixTritonExperts",
                          lambda L, live: L("moe")._make_experts_cls()),),
    "moe_wna16": (_experts("strix_vllm.moe_wna16", "StrixTritonWNA16Experts",
                           lambda L, live: L("moe")._make_wna16_experts_cls()),),
    # The factory's raw / decode only reach __init__ (instance attributes the
    # live objects already hold).
    "moe_fp8": (_experts("strix_vllm.moe_fp8", "StrixFp8Experts",
                         lambda L, live: L("moe")._make_fp8_experts_cls()),),
    "moe_int8": (_experts("strix_vllm.moe_int8", "StrixInt8Experts", _int8_experts),),
}

# Families of other work packages: what to add when their C++ op lands
# (none left in this branch).
PENDING: dict[str, str] = {}


def legacy():
    """The tests/legacy package of the checkout this file sits in, imported
    once per process as `legacy` (the tests use the same name)."""
    import importlib.util

    mod = sys.modules.get("legacy")
    if mod is not None:
        if Path(getattr(mod, "__file__", "")).resolve() != (LEGACY / "__init__.py").resolve():
            raise RuntimeError(f"legacy_dispatch: a module `legacy` from {mod.__file__} is "
                               f"loaded, not {LEGACY}")
        return mod
    init = LEGACY / "__init__.py"
    if not init.is_file():
        raise FileNotFoundError(
            f"legacy_dispatch: no {init}: tests/legacy is not in the image, it comes from "
            "the checkout mounted at /work (run hot_ab from the checkout)")
    spec = importlib.util.spec_from_file_location("legacy", init)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["legacy"] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop("legacy", None)
        raise
    return mod


def families(spec: str | None) -> list[str]:
    """`a+b` or `all` -> the family names, checked."""
    names = [f for f in str(spec or "").split("+") if f]
    if not names:
        raise ValueError("legacy_dispatch: give family=" + "|".join([*FAMILIES, "all"]))
    if names == ["all"]:
        return list(FAMILIES)
    for f in names:
        if f in PENDING:
            raise ValueError(f"legacy_dispatch: family {f} is not in this branch yet; "
                             f"{PENDING[f]}")
        if f not in FAMILIES:
            raise ValueError(f"legacy_dispatch: unknown family {f!r}; have "
                             f"{', '.join([*FAMILIES, 'all'])} (pending: {', '.join(PENDING)})")
    return names


_ALL = "family=all: a model calls some of the families' ops"
# Class attributes not copied from a live experts class's subclasses.
_TYPE_ATTRS = {"__dict__", "__weakref__", "__module__", "__qualname__", "__doc__"}


def _live_experts(module: str, cls_name: str) -> dict[type, list]:
    """{live family class: [its live objects]}: objects whose class is (or
    derives from) the class `cls_name` defined in `module` (the factories
    build one class per configuration)."""
    from _runner import _live_objects

    out: dict[type, list] = {}
    for o in _live_objects():
        for c in type(o).__mro__:
            if c.__name__ == cls_name and c.__module__ == module:
                out.setdefault(c, []).append(o)
                break
    return out


def _swapped_class(obj_type: type, live: type, legacy_cls: type, apply) -> type:
    """The class a live object of `obj_type` gets: the legacy class with the
    counted `apply`, plus the class attributes of `obj_type`'s classes below
    the family class (none in the engine; the tests' stubs put the vLLM
    attributes there)."""
    extra: dict = {}
    for c in reversed(obj_type.__mro__[: obj_type.__mro__.index(live)]):
        extra.update({k: v for k, v in vars(c).items() if k not in _TYPE_ATTRS})
    extra["apply"] = apply
    extra["__module__"] = legacy_cls.__module__
    return type(obj_type.__name__, (legacy_cls,), extra)


def patch(family=None, key=None):
    import torch
    from _override import Override
    from hot_swap_ext import counted

    names = families(family)
    every = str(family) == "all"
    leg = legacy()
    ns = torch.ops.strix
    entries = [(f, e) for f in names for e in FAMILIES[f]]
    for f, e in entries:
        if e.kind != "experts" and not hasattr(ns, e.name):
            raise RuntimeError(f"legacy_dispatch: strix::{e.name} (family {f}) is not in this "
                               "build's _C.so")

    # The legacy copies resolve `torch` to a recording proxy (tests); the
    # arm runs them on the real module, as the old plugin did (set below,
    # once the copies are loaded; put back at undo).
    proxied: dict = {}
    ov_op = Override("strix", key or "CUDA")
    ov_policy = Override("strix", _POLICY_KEY)
    swapped: list[tuple[object, type]] = []  # (live experts object, its class)
    skipped: list[str] = []

    def undo() -> None:
        try:
            ov_policy.undo()
            ov_op.undo()
        finally:
            for obj, cls in reversed(swapped):
                obj.__class__ = cls
            swapped.clear()
            for n, t in proxied.items():
                leg._modules[n].__dict__["torch"] = t

    try:
        for f, e in entries:
            label = f"legacy.{f}.{e.name}"
            optional = _ALL if every else e.optional
            if e.kind == "op":
                ov_op.replace(e.name, counted(e.make(leg.load), name=label, optional=optional))
            elif e.kind == "policy":
                ov_policy.replace(e.name, counted(e.make(leg.load), name=label,
                                                  optional=optional))
            else:
                module, cls_name = e.name.split(":")
                live = _live_experts(module, cls_name)
                if not live:
                    if every:
                        skipped.append(f)
                        continue
                    raise RuntimeError(f"legacy_dispatch: no live {cls_name} object (family "
                                       f"{f}): this model does not use it")
                for live_cls, objs in live.items():
                    legacy_cls = e.make(leg.load, live_cls)
                    apply = counted(legacy_cls.apply, name=f"legacy.{f}.{cls_name}.apply",
                                    optional=optional)
                    made: dict[type, type] = {}
                    for obj in objs:
                        t = type(obj)
                        if t not in made:
                            made[t] = _swapped_class(t, live_cls, legacy_cls, apply)
                        swapped.append((obj, t))
                        obj.__class__ = made[t]
        for n, m in list(leg._modules.items()):
            if m is not None and "torch" in m.__dict__ and m.__dict__["torch"] is not torch:
                proxied.setdefault(n, m.__dict__["torch"])
                m.__dict__["torch"] = torch
    except BaseException:
        undo()
        raise
    note = f" (no live experts: {', '.join(skipped)})" if skipped else ""
    print(f"HOTAB legacy_dispatch: {', '.join(names)}: "
          f"{len(ov_op.ops)} ops at {ov_op.key}, {len(ov_policy.ops)} policy ops, "
          f"{len(swapped)} experts objects on the frozen Python routing{note}", flush=True)
    return undo
