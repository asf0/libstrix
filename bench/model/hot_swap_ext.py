# SPDX-License-Identifier: GPL-3.0-only
"""vLLM worker extension: swap kernel candidates into a live engine.

Loaded with `worker_extension_cls="hot_swap_ext.StrixHotSwap"` (this
directory on sys.path), driven by hot_ab.py through `collective_rpc`:

- `strix_swap(path, recompile=False, recapture=True, params=None)`: undo
  the current candidate, import `path` (a Python file with `patch() ->
  undo`), call `patch(**params)`, then release every CUDA graph and capture
  them again into a fresh graph pool, so kernels baked into decode graphs
  change too.
- `strix_restore(recapture=True, recompile=False, purge_helpers=False)`:
  back to no patch, same recapture. Every recapture runs on the stream of
  the startup capture (see _strix_one_capture_stream). `purge_helpers`
  also drops the candidates' helper modules from sys.modules (see
  _purge_helpers): hot_ab.py --serve does it after each job, so a later job
  imports edited helpers again.
- `strix_state()`: current candidate, compile and graph modes, counters.

A candidate replaces module attributes (an op, or launch constants read as
module globals at call time) and returns a zero-argument function restoring
them. A parametrized candidate defines `patch(key=default, ...)` (or
`patch(**params)`) and optionally `PARAMS = {"key": default, ...}`; `params`
is a plain dict of JSON scalars, refused unless `patch` accepts every key
(and PARAMS, when defined, lists it).

A candidate wraps the function it expects to run in `counted(fn)` (imported
from this module): after a recapture the swap fails unless a counted
function ran during graph capture (or, with a recompile, was traced by
torch.compile), so a candidate whose target is owned by another
implementation (or never captured) is refused, not benchmarked. A candidate
for an eager-only path (prefill kernels outside the decode graphs) sets
`EAGER_ONLY = True`: the capture check is skipped, the swap result says
`eager_only`, and hot_ab.py refuses the arm instead if no counted function
ran in its correctness pass.

No-op guard: each counted function (and each kernel an _override.Override
registers, counted by itself) is one target; hot_ab.py rejects an arm when
a target never ran in its qualification pass (hot_ab_util.reach_problems),
unless it is optional (counted(..., optional=reason), REACH_OPTIONAL in the
candidate). Around patch() the module attributes of the plugin, vLLM and
the torch.ops namespaces are compared: a callable rebound to an uncounted
function and a plugin constant no function reads are refused at swap (see
the comment above _SCAN_ROOTS). After every undo, a patched attribute or an
Override the candidate left is restored by the harness (`leftover`).

Compiled models (vLLM's @support_torch_compile modules): Dynamo traces the
model's Python into a graph once; afterwards the compiled code runs and the
traced Python never does, so a recapture alone replays an old trace. A swap
is therefore refused unless `recompile=True`, which resets every compiled
submodule (`reset_compile_wrapper` on each, after `torch.compiler.reset()`)
and runs the profiling run and compile_or_warm_up_model again: Dynamo traces
the patched code, Inductor compiles it, the graphs are captured again.
During that recompile vLLM's own compile caches (the AOT model artifact and
vllm_compile_cache.py, keyed by config and source files, which a runtime
patch does not change) are bypassed, see _strix_compile_env; Inductor's
content-keyed caches stay on. A candidate whose patched code only runs
outside the traced region (inside an opaque custom op such as
`vllm.moe_forward`, or outside the compiled module) sets
`RECAPTURE_ONLY = True`: it is swapped with a recapture and no recompile,
and refused if one of its counted functions was traced by any compile of
this engine or did not run during capture.

In a served container, `STRIX_HOT_CANDIDATE=/path/to/candidate.py` applies a
candidate at startup (`--worker-extension-cls hot_swap_ext.StrixHotSwap`,
this directory on PYTHONPATH): right before the first warmup and graph
capture, after the libstrix plugin and model loading. A compiled model is
already traced by then (the memory profiling run compiles it), so there
only RECAPTURE_ONLY candidates are accepted.
"""

from __future__ import annotations

import functools
import gc
import importlib.util
import inspect
import logging
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable

import torch

logger = logging.getLogger("vllm.hot_swap_ext")


class _Counter:
    """Calls of one counted function: all, during CUDA graph capture, while
    torch.compile traces. `optional`: why this target may legitimately stay
    at zero calls (the no-op guard skips it), or None."""

    __slots__ = ("name", "total", "capture", "compiling", "code", "optional")

    def __init__(self, name: str, code=None, optional: str | None = None):
        self.name = name
        self.total = 0
        self.capture = 0
        self.compiling = 0
        self.code = code  # code object of the wrapped function (traced check)
        self.optional = optional

    def as_dict(self) -> dict:
        d = {
            "name": self.name,
            "total": self.total,
            "capture": self.capture,
            "compiling": self.compiling,
        }
        if self.optional:
            d["optional"] = self.optional
        return d


# Counters of the wrappers made since the last patch(); cleared before each.
_COUNTERS: list[_Counter] = []


def _comptime():
    """torch._dynamo.comptime: `comptime(fn, fallback)` runs fn(ctx) while
    Dynamo traces the call and emits nothing into the graph; outside Dynamo
    it calls fallback(). Dynamo recognises it by identity, so this must be
    the real object (a stand-in without torch._dynamo, e.g. the CPU tests)."""
    try:
        from torch._dynamo.comptime import comptime
    except ImportError:
        def comptime(fn, fallback_fn=lambda: None):
            fallback_fn()
    return comptime


def _code_of(fn):
    try:
        return getattr(inspect.unwrap(fn), "__code__", None)
    except ValueError:  # an unwrap cycle
        return None


def _capturing_fn() -> Callable[[], bool]:
    """torch.cuda.is_current_stream_capturing, or a constant False in a
    process without a GPU (where the query raises: CPU tests, host tools)."""
    cuda = torch.cuda
    available = getattr(cuda, "is_available", None)
    if available is not None and not available():
        return lambda: False
    return cuda.is_current_stream_capturing


def counted(fn: Callable, name: str | None = None, optional: str | None = None) -> Callable:
    """`fn` wrapped in a call counter (same signature, via __wrapped__).

    Counts every call (`total`), the calls made while the current stream
    captures a CUDA graph (`capture`), and the times torch.compile's Dynamo
    traced the wrapper (`compiling`, also in `total`). The trace count runs
    at trace time through torch._dynamo.comptime, which leaves nothing in
    the compiled graph: no op, guard or graph break, so a traced no-op
    compiles to the graph the original compiles to. Inside a captured graph
    the wrapper only runs at capture time; on eager paths it costs one call
    and a flag check per call.

    Every counter is a target of the no-op guard: an arm whose counted
    function never ran in the qualification pass is rejected (see
    reach_problems in hot_ab_util.py). `optional="reason"` exempts this one,
    for a target that a parameter or the model legitimately leaves unused
    (the candidate-wide form is REACH_OPTIONAL, at module level).
    """
    c = _Counter(name or getattr(fn, "__qualname__", None) or repr(fn), _code_of(fn),
                 optional)
    capturing = _capturing_fn()
    comptime = _comptime()

    def traced(ctx) -> None:  # Dynamo, at trace time
        c.total += 1
        c.compiling += 1

    def ran() -> None:  # every call outside Dynamo
        c.total += 1
        if capturing():
            c.capture += 1

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        comptime(traced, ran)
        return fn(*args, **kwargs)

    wrapper.strix_counter = c  # type: ignore[attr-defined]
    _COUNTERS.append(c)
    return wrapper


# Side libraries of hot_candidates/_hip.py loaded in this process, by torch
# op namespace: a second library of one namespace would abort the process,
# and _hip itself is purged after every job, so the record lives here.
HOT_HIP_LIBS: dict = {}

# Code objects Dynamo inlined in any compile of this process (the startup
# compile and every recompile), recorded by _install_trace_log.
_TRACED_CODES: set = set()
_TRACE_LOG_INSTALLED = False


def _install_trace_log() -> bool:
    """Record every function Dynamo inlines while it traces (the hook vLLM's
    support_torch_compile uses to collect traced files: it saves
    InliningInstructionTranslator.inline_call_ when a compile starts and
    calls it, so this sits under vLLM's own patch). Costs one set.add per
    inlined call at trace time, nothing at run time. False when this torch
    has no such hook."""
    global _TRACE_LOG_INSTALLED
    if _TRACE_LOG_INSTALLED:
        return True
    try:
        from torch._dynamo.symbolic_convert import InliningInstructionTranslator
    except ImportError:
        return False
    orig = InliningInstructionTranslator.inline_call_

    def inline_call_(self_, *a, **kw):
        code = getattr(self_, "f_code", None)
        if code is not None:
            _TRACED_CODES.add(code)
        return orig(self_, *a, **kw)

    InliningInstructionTranslator.inline_call_ = inline_call_
    _TRACE_LOG_INSTALLED = True
    return True


def _counters() -> list[dict]:
    return [c.as_dict() for c in _COUNTERS]


# -- no-op guard: what a patch() changed ----------------------------------
#
# A candidate that rebinds a Python name (setattr, `mod.f = ...`) reaches
# only callers that look that name up at call time. Once a caller moves into
# _C.so (the C++ dispatch layer calls kernels and policy ops through the
# dispatcher), the rebound name is never called and the arm measures nothing
# while looking like a valid "no difference". So around every patch() the
# module attributes are compared (_attr_snapshot / _patched_attrs):
#
# - a callable replaced by an uncounted callable is refused: each patched
#   target must count its calls (counted(), or an _override.Override, which
#   counts by itself), so the guard can tell whether it was reached;
# - a constant of strix / strix_vllm replaced where no function of those
#   modules (or of its own module) reads that name is refused: it is read at
#   import only, or from C++ (moved to csrc/dispatch), so the change is dead;
# - anything listed in the candidate's REACH_OPTIONAL is exempt.
#
# Class attributes (`Cls.method = ...`) are not scanned: count them.
# Overrides registered at the dispatcher are tracked by _override.Override
# itself (_OVERRIDES below), so the harness can undo one a candidate left.

_SCAN_ROOTS = ("strix", "strix_vllm", "vllm")
_SCAN_EXACT = ("torch.nn.functional",)
_OP_NAMESPACES = ("strix", "vllm", "_rocm_C", "_C")
_DEAD_CHECKED = ("strix", "strix_vllm")  # roots whose dead constants are refused
_MISSING = object()

# Live _override.Override objects with registrations (they add and remove
# themselves); the harness undoes what a candidate's undo() left.
_OVERRIDES: list = []


def _scan_modules(skip_dirs=()) -> dict[str, Any]:
    """name -> module of the plugin, vLLM and torch.nn.functional; never the
    candidates (strix_hot_*, modules of the candidate directories)."""
    skip = {str(Path(d).resolve()) for d in skip_dirs}
    out = {}
    for name, mod in list(sys.modules.items()):
        if mod is None or name.startswith("strix_hot_"):
            continue
        if name.split(".", 1)[0] not in _SCAN_ROOTS and name not in _SCAN_EXACT:
            continue
        f = getattr(mod, "__file__", None)
        if f and skip:
            try:
                if str(Path(f).resolve().parent) in skip:
                    continue
            except (OSError, ValueError):
                pass
        out[name] = mod
    return out


def _op_namespaces() -> dict[str, Any]:
    ops = getattr(torch, "ops", None)
    out = {}
    if ops is None:
        return out
    for ns in _OP_NAMESPACES:
        try:
            out[f"torch.ops.{ns}"] = getattr(ops, ns)
        except (AttributeError, RuntimeError):
            continue
    return out


def _attr_snapshot(skip_dirs=()) -> dict[tuple[str, str], Any]:
    """(owner, attribute) -> value of every module attribute in scope and of
    every entry of the torch.ops namespaces above."""
    snap: dict[tuple[str, str], Any] = {}
    for owner, obj in (*_scan_modules(skip_dirs).items(), *_op_namespaces().items()):
        d = getattr(obj, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for k, v in list(d.items()):
            if not (k.startswith("__") and k.endswith("__")):
                snap[(owner, k)] = v
    return snap


def _is_packet(v) -> bool:
    packet = getattr(getattr(torch, "_ops", None), "OpOverloadPacket", None)
    return packet is not None and isinstance(v, packet)


def _owner_obj(owner: str):
    if owner.startswith("torch.ops."):
        return getattr(torch.ops, owner.removeprefix("torch.ops."))
    return sys.modules.get(owner)


def _code_names(modules) -> set[str]:
    """Every name any function (methods and nested functions included) of
    `modules` loads as a global or attribute."""
    names: set[str] = set()
    seen: set[int] = set()

    def code(c) -> None:
        if id(c) in seen:
            return
        seen.add(id(c))
        names.update(c.co_names)
        for k in c.co_consts:
            if hasattr(k, "co_names"):
                code(k)

    def obj(o, depth: int = 0) -> None:
        f = getattr(o, "__func__", o)
        f = inspect.unwrap(f) if callable(f) else f
        c = getattr(f, "__code__", None)
        if c is not None:
            code(c)
        elif isinstance(o, type) and depth < 2:
            for v in list(vars(o).values()):
                obj(v, depth + 1)
        elif isinstance(o, property):
            for g in (o.fget, o.fset):
                if g is not None:
                    obj(g, depth)

    for m in modules:
        for v in list(getattr(m, "__dict__", {}).values()):
            if isinstance(v, type) and v.__module__ != getattr(m, "__name__", None):
                continue
            try:
                obj(v)
            except Exception:  # pragma: no cover - exotic objects
                continue
    return names


def _patched_attrs(before: dict, after: dict) -> list[dict]:
    """What patch() rebound, one record per attribute: `target`
    ("module.attr"), `kind` ("counted", "callable": uncounted, "constant",
    "op": an uncounted entry in a torch.ops namespace), `old` (the value to
    restore, _MISSING for an entry patch() added). First assignments of a
    module global that was None (a lazy cache filled while patch() ran) and
    entries torch.ops added on first lookup are not patches."""
    out = []
    for key, new in after.items():
        old = before.get(key, _MISSING)
        if old is new:
            continue
        owner, attr = key
        is_ns = owner.startswith("torch.ops.")
        if old is _MISSING and not (is_ns and not _is_packet(new)):
            continue  # a new attribute (an import, a first op lookup)
        if old is None and not is_ns:
            continue  # a lazy cache filled
        if getattr(new, "strix_counter", None) is not None:
            kind = "counted"
        elif is_ns:
            kind = "op"
        elif callable(new) and not isinstance(new, type) and not inspect.ismodule(new):
            kind = "callable"
        else:
            kind = "constant"
        out.append({"target": f"{owner}.{attr}", "owner": owner, "attr": attr, "kind": kind,
                    "old": old})
    return out


def _guard_patched(patched: list[dict], optional: dict[str, str], skip_dirs=()) -> list[str]:
    """Refusals for the patched attributes (see the comment block above):
    uncounted callables and ops, dead plugin constants; REACH_OPTIONAL
    entries (by target name, or "*") exempt."""
    if "*" in optional:
        return []
    problems = []
    dead_check = [p for p in patched if p["kind"] == "constant"
                  and p["owner"].split(".", 1)[0] in _DEAD_CHECKED
                  and p["target"] not in optional]
    names = None
    if dead_check:
        # The plugin's modules and the plugin copies candidates load from the
        # checkout (_checkout.py: strix_hot_*), never the candidates.
        skip = {str(Path(d).resolve()) for d in skip_dirs}
        mods = [m for n, m in _scan_modules().items() if n.split(".", 1)[0] in _DEAD_CHECKED]
        for n, m in list(sys.modules.items()):
            f = getattr(m, "__file__", None)
            if n.startswith("strix_hot_") and m is not None and not (
                    f and str(Path(f).resolve().parent) in skip):
                mods.append(m)
        names = _code_names(mods)
    for p in patched:
        if p["target"] in optional:
            continue
        if p["kind"] in ("callable", "op"):
            problems.append(
                f"{p['target']} was replaced by an uncounted function: wrap it in "
                "hot_swap_ext.counted() (or replace the kernel at the dispatcher with "
                "_override.Override, which counts), so the guard can tell whether it is "
                "reached; or list it in REACH_OPTIONAL with the reason")
        elif p in dead_check and p["attr"] not in names:
            problems.append(
                f"{p['target']} was changed, but no plugin function reads that name at call "
                "time (it is read at import, or from C++ in csrc/dispatch): the change has no "
                "effect; patch the policy op at the dispatcher instead, or list it in "
                "REACH_OPTIONAL with the reason")
    return problems


def _restore_attrs(patched: list[dict]) -> list[str]:
    """Puts back every patched attribute an undo() left changed; returns
    their names."""
    left = []
    for p in patched:
        obj = _owner_obj(p["owner"])
        if obj is None:
            continue
        cur = vars(obj).get(p["attr"], _MISSING)
        if cur is p["old"]:
            continue
        left.append(p["target"])
        if p["old"] is _MISSING:
            try:
                delattr(obj, p["attr"])
            except AttributeError:
                pass
        else:
            setattr(obj, p["attr"], p["old"])
    return left


def _undo_overrides() -> list[str]:
    """Undoes every _override.Override still registered; returns the
    `namespace::op@key` names it dropped."""
    left = []
    for ov in list(_OVERRIDES):
        if getattr(ov, "ops", None):
            left += [f"{ov.namespace}::{op}@{ov.key}" for op in ov.ops]
        try:
            ov.undo()
        finally:
            if ov in _OVERRIDES:
                _OVERRIDES.remove(ov)
    return left


def _reach_optional(mod) -> dict[str, str]:
    """The candidate's REACH_OPTIONAL as {target: reason}; a string means
    every target ("*")."""
    v = getattr(mod, "REACH_OPTIONAL", None)
    if v is None:
        return {}
    if isinstance(v, str) and v.strip():
        return {"*": v}
    if isinstance(v, dict) and all(isinstance(k, str) and isinstance(r, str) and r.strip()
                                   for k, r in v.items()):
        return dict(v)
    raise TypeError("REACH_OPTIONAL must be a reason string or a dict {target: reason} "
                    f"with non-empty reasons, got {v!r}")


# Reserved arm parameters handled by the harness (stripped before mod.patch
# unless the candidate explicitly lists them in PARAMS).
RESERVED_PARAMS = ("reprime",)


def _split_reserved_params(mod, p: Path, params: dict | None) -> tuple[dict | None, dict]:
    """Separate harness-reserved arm params (`reprime`) from candidate params."""
    if not params:
        return params, {}
    declared = getattr(mod, "PARAMS", None)
    reserved: dict = {}
    rest: dict = {}
    for k, v in params.items():
        if k in RESERVED_PARAMS and (declared is None or k not in declared):
            if k == "reprime":
                if not isinstance(v, bool) and v not in (0, 1):
                    raise TypeError(
                        f"strix_swap: {p.name}: reprime={v!r} must be true/false (or 0/1)"
                    )
                reserved[k] = bool(v)
        else:
            rest[k] = v
    return (rest or None), reserved


def _call_patch(mod, p: Path, params: dict | None):
    """`mod.patch(**params)`, after checking that params are JSON scalars
    the candidate accepts."""
    if not params:
        return mod.patch()
    if not isinstance(params, dict) or not all(
        isinstance(k, str) and (v is None or isinstance(v, (bool, int, float, str)))
        for k, v in params.items()
    ):
        raise TypeError(f"strix_swap: {p.name}: params must be a dict of JSON scalars, "
                        f"got {params!r}")
    declared = getattr(mod, "PARAMS", None)
    if declared is not None and set(params) - set(declared):
        raise TypeError(
            f"strix_swap: {p.name} takes params {sorted(declared)}, not "
            f"{sorted(set(params) - set(declared))}"
        )
    sig = inspect.signature(mod.patch)
    try:
        sig.bind(**params)
    except TypeError as e:
        raise TypeError(
            f"strix_swap: {p.name}: patch{sig} does not accept params {params} ({e})"
        ) from None
    return mod.patch(**params)


def _purge_helpers(dirs) -> list[str]:
    """Drop from sys.modules every module loaded from one of `dirs` (the
    candidate directories, not their subdirectories) and the names listed in
    those modules' `HOT_MODULES` (what _checkout.load_module registered), so
    the next candidate import reads edited helpers again. Never this module
    or __main__. Dropped modules stay alive while something refers to them
    (an earlier candidate's functions keep their globals)."""
    dirs = {Path(d).resolve() for d in dirs}
    me = sys.modules.get(__name__)
    keep = {"__main__", "__mp_main__", __name__, "hot_swap_ext"}
    names: set[str] = set()
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f or name in keep or mod is me:
            continue
        try:
            parent = Path(f).resolve().parent
        except (OSError, ValueError):
            continue
        if parent in dirs:
            names.add(name)
            names.update(str(n) for n in getattr(mod, "HOT_MODULES", ()))
    for name in names - keep:
        if sys.modules.get(name) is not me:
            sys.modules.pop(name, None)
    importlib.invalidate_caches()
    return sorted(names - keep)


def _host_mem() -> dict:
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


def _gpu_mem() -> dict:
    free, total = torch.cuda.mem_get_info()
    return {
        "free": int(free),
        "total": int(total),
        "reserved": int(torch.cuda.memory_reserved()),
        "allocated": int(torch.cuda.memory_allocated()),
        **_host_mem(),
    }


class StrixHotSwap:
    """Mixed into vLLM's Worker (worker_base asserts no name collides with a
    Worker attribute: everything here is prefixed strix_ / _strix_)."""

    # -- state ------------------------------------------------------------

    def _strix_st(self) -> dict:
        st = getattr(self, "_strix_hot_state", None)
        if st is None:
            st = {
                "candidate": "baseline",  # what is patched now
                "path": None,
                "params": None,
                "undo": None,
                "modules": [],  # strong refs to every imported candidate
                "n": 0,
                "graphs_of": "baseline",  # what the live graphs were captured with
                # What the live compiled code (compiled models) was traced
                # with: "baseline", or the candidate patched at the last
                # recompile (RECAPTURE_ONLY candidates leave it "baseline").
                "compiled_of": "baseline",
                "pending_env": None,  # STRIX_HOT_CANDIDATE before first capture
            }
            self._strix_hot_state = st
        return st

    def _strix_managers(self) -> list:
        """The runner's CudaGraphManager and every one the speculator holds
        (draft graphs bake the same kernels)."""
        from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

        runner = self.model_runner
        out = []
        if runner.cudagraph_manager is not None:
            out.append(runner.cudagraph_manager)
        spec = runner.speculator
        if spec is not None:
            for v in vars(spec).values():
                vals = (
                    v
                    if isinstance(v, (list, tuple))
                    else v.values()
                    if isinstance(v, dict)
                    else (v,)
                )
                for x in vals:
                    if isinstance(x, CudaGraphManager) and x not in out:
                        out.append(x)
        return out

    def _strix_models(self) -> list:
        """The target model and the draft model, if any."""
        runner = self.model_runner
        models = [runner.get_model()]
        draft = runner.get_draft_model()
        if draft is None:
            draft = getattr(runner.speculator, "model", None)
        if draft is not None and all(draft is not m for m in models):
            models.append(draft)
        return models

    def _strix_compiled_modules(self) -> list:
        """Every active @support_torch_compile module of the target and the
        draft (has_compiled_submodule's test), each once."""
        from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

        out: list = []
        for m in self._strix_models():
            for mod in m.modules():
                if (isinstance(mod, TorchCompileWithNoGuardsWrapper)
                        and not getattr(mod, "do_not_compile", True)
                        and not any(mod is o for o in out)):
                    out.append(mod)
        return out

    def _strix_compile_info(self) -> dict:
        from vllm.v1.worker.gpu.cudagraph_utils import has_compiled_submodule

        runner = self.model_runner
        models = self._strix_models()
        compiled_sub = any(has_compiled_submodule(m) for m in models)
        compiled_call = any(
            getattr(mod, "_compiled_call_impl", None) is not None
            for m in models
            for mod in m.modules()
        )
        cc = self.vllm_config.compilation_config
        mgr = runner.cudagraph_manager
        managers = self._strix_managers()
        return {
            "compilation_mode": str(cc.mode),
            "cudagraph_mode": str(mgr.cudagraph_mode if mgr is not None else cc.cudagraph_mode),
            "breakable": bool(mgr is not None and mgr.use_breakable_cg),
            "has_compiled_submodule": compiled_sub,
            "compiled_call_impl": compiled_call,
            "compiled": compiled_sub or compiled_call,
            "num_capture_descs": sum(
                len(d) for m in managers for d in m._capture_descs.values()
            ),
            "num_graph_managers": len(managers),
        }

    # -- recapture --------------------------------------------------------

    def _strix_release(self, recompile: bool) -> None:
        """Drop every captured graph and point all graph holders at a fresh
        pool (elastic EP's _release_cuda_graphs / _switch_to_fresh_graph_pool:
        capture-time tensors can keep the old pool in use, and capturing into
        it again trips the allocator's use_count > 0 assert)."""
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
        from vllm.compilation.cuda_graph import CUDAGraphWrapper
        from vllm.config import set_current_vllm_config
        from vllm.platforms import current_platform

        runner = self.model_runner
        torch.accelerator.synchronize()
        managers = self._strix_managers()
        for m in managers:
            m.release_graphs()
        ms = runner.model_state
        if getattr(ms, "supports_mm_inputs", False) and ms.encoder_runner.has_cudagraph():
            ms.encoder_runner.clear()
        CUDAGraphWrapper.clear_all_graphs()
        BreakableCUDAGraphWrapper.clear_all_graphs()
        if recompile:
            self._strix_reset_compiled()
        gc.collect()
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()

        platform_cls = type(current_platform)
        if platform_cls._global_graph_pool is None:
            return
        pool = current_platform.graph_pool_handle()
        platform_cls._global_graph_pool = pool
        for m in managers:
            if m.pool is not None:
                m.pool = pool
        for w in (*CUDAGraphWrapper._all_instances, *BreakableCUDAGraphWrapper._all_instances):
            w.graph_pool = pool

    def _strix_reset_compiled(self) -> int:
        """Forget every compiled graph, so the next forward traces again.

        Elastic EP's _release_cuda_graphs calls reset_compile_wrapper on
        runner.get_model() and the draft only; it resets a module only if
        that module (or its `.model`) is the @support_torch_compile wrapper
        itself (vllm/compilation/wrapper.py, reset_compile_wrapper). Models
        whose compiled part sits deeper, such as gemma-4's
        Gemma4ForConditionalGeneration -> language_model (Gemma4ForCausalLM)
        -> model (Gemma4Model, compiled), keep their compiled code: the AOT
        function (`aot_compiled_fn`) or the Dynamo bytecode
        (`_compiled_bytecode`) the wrapper dispatches to. So every compiled
        module is reset here: reset_compile_wrapper clears
        `aot_compiled_fn` and re-runs TorchCompileWithNoGuardsWrapper.__init__,
        which sets `compiled = False`, drops `_compiled_bytecode` and builds
        a new torch.compile callable (and a new VllmBackend) on the class's
        current `forward`. torch.compiler.reset() drops Dynamo's code caches.
        Returns the number of modules reset."""
        from vllm.compilation.wrapper import reset_compile_wrapper
        from vllm.config import set_current_vllm_config

        mods = self._strix_compiled_modules()
        torch.compiler.reset()
        with set_current_vllm_config(self.vllm_config):
            for mod in mods:
                reset_compile_wrapper(mod)
        return len(mods)

    @contextmanager
    def _strix_compile_env(self):
        """vLLM's compile caches off for the duration of a recompile.

        vLLM looks a compiled model up on disk by keys a runtime patch does
        not change: the AOT artifact by config and the forward's qualname and
        line (decorators.py, _model_hash_key / _try_load_aot_compiled_fn,
        whose _verify_source_unchanged compares source files), and the
        piecewise graphs in vllm_compile_cache.py under a directory hashed
        from config and traced source files (backends.py, VllmBackend /
        CompilerManager.load). With the cache on, a recompile of a patched
        model gets the unpatched graphs back. VLLM_DISABLE_COMPILE_CACHE
        turns both off (no load, no save); Inductor's own FX graph and
        AOTAutograd caches are keyed by graph content and stay on.

        vllm.envs caches every variable once the engine core is up
        (enable_envs_cache), so setting os.environ now would not be seen;
        the module's __getattr__ is replaced for the duration instead.
        VLLM_USE_AOT_COMPILE and VLLM_USE_MEGA_AOT_ARTIFACT default to off
        when the cache is off: they are pinned to their startup values, so
        the recompile takes the same compile path as the startup compile.
        """
        import vllm.envs as envs

        pinned = {
            "VLLM_DISABLE_COMPILE_CACHE": True,
            "VLLM_USE_AOT_COMPILE": envs.VLLM_USE_AOT_COMPILE,
            "VLLM_USE_MEGA_AOT_ARTIFACT": envs.VLLM_USE_MEGA_AOT_ARTIFACT,
        }
        ns = vars(envs)
        orig = ns["__getattr__"]

        def __getattr__(name: str):
            if name in pinned:
                return pinned[name]
            return orig(name)

        ns["__getattr__"] = __getattr__
        try:
            yield pinned
        finally:
            ns["__getattr__"] = orig

    @contextmanager
    def _strix_one_capture_stream(self):
        """Every capture on one stream: the one the startup capture used.

        vLLM's graph_capture(device, stream=None) takes a new stream from
        torch's pool (32 per priority, handed out round-robin) for every
        capture, and the HIP runtime creates a hardware queue (ring buffer,
        kernarg pool) on a stream's first launch, about 42 MiB of device
        memory never returned while the process lives. A recapture per swap
        thus cost 42 MiB per capture until all 32 pool streams had a queue
        (~1.3 GiB). graph_capture accepts a stream to reuse; this passes the
        runner's own capture stream for the duration of a capture.
        """
        from vllm.distributed import parallel_state as ps

        st = self._strix_st()
        if st.get("capture_stream") is None:
            mgr = self.model_runner.cudagraph_manager
            st["capture_stream"] = getattr(mgr, "capture_stream", None) or torch.cuda.Stream(
                device=self.device
            )
        stream = st["capture_stream"]
        orig = ps.graph_capture

        def graph_capture(device, stream_arg=None):
            return orig(device, stream if stream_arg is None else stream_arg)

        # Modules that imported the function by name hold their own binding.
        mods = [m for m in list(sys.modules.values())
                if getattr(m, "__dict__", {}).get("graph_capture") is orig]
        for m in mods:
            m.graph_capture = graph_capture
        try:
            yield
        finally:
            for m in mods:
                m.graph_capture = orig

    def _strix_capture(self, recompile: bool) -> None:
        """capture_model() as compile_or_warm_up_model runs it; with
        recompile, elastic EP's warm_and_capture minus its EP state."""
        from vllm.config import set_current_vllm_config

        runner = self.model_runner
        eplb = getattr(runner, "eplb", None)
        suppress = eplb.suppress if eplb is not None else nullcontext
        fixed = (nullcontext() if self._strix_st().get("new_capture_stream")
                 else self._strix_one_capture_stream())
        no_cache = self._strix_compile_env() if recompile else nullcontext()
        with set_current_vllm_config(self.vllm_config), fixed, no_cache:
            if recompile:
                from vllm.v1.worker.gpu.eplb_utils import preserve_serving_state
                from vllm.v1.worker.workspace import lock_workspace, unlock_workspace

                unlock_workspace()
                with suppress(), preserve_serving_state(runner):
                    runner._dummy_run(
                        runner.max_num_tokens,
                        is_profile=True,
                        skip_eplb=True,
                        randomize_inputs=getattr(self, "randomize_dummy_inputs", False),
                    )
                    self.compile_or_warm_up_model()
                lock_workspace()
            else:
                ctx = getattr(self, "_get_cudagraph_capture_context", None)
                with suppress(), (ctx() if ctx is not None else nullcontext()):
                    runner.capture_model()
        # compile_or_warm_up_model ends by refreezing the GC heap; so do we,
        # so collections between arms scan the same objects.
        try:
            from vllm.utils.gc_utils import freeze_gc_heap

            gc.unfreeze()
            freeze_gc_heap()
        except ImportError:
            gc.collect()

    def _strix_recapture(self, recompile: bool) -> dict:
        from vllm.v1.worker.gpu.model_states.interface import ModelState

        ms = self.model_runner.model_state
        if type(ms).capture_inner_cudagraphs is not ModelState.capture_inner_cudagraphs:
            raise RuntimeError(
                f"strix_swap: {type(ms).__name__} captures inner CUDA graphs; "
                "releasing and recapturing them is not supported here"
            )
        t0 = time.perf_counter()
        self._strix_release(recompile)
        t1 = time.perf_counter()
        torch.accelerator.synchronize()
        free0 = torch.cuda.mem_get_info()[0]
        self._strix_capture(recompile)
        torch.accelerator.synchronize()
        free1 = torch.cuda.mem_get_info()[0]
        t2 = time.perf_counter()
        return {"release_s": t1 - t0, "capture_s": t2 - t1, "graph_bytes": int(free0 - free1),
                "free_after_release": int(free0)}

    # -- candidates -------------------------------------------------------

    def _strix_undo(self) -> None:
        """The candidate's undo(), then whatever it left: patched module
        attributes are put back and dispatcher overrides dropped (each named
        in st["leftover"] and logged), so the next arm starts from the
        baseline's kernels."""
        st = self._strix_st()
        undo = st["undo"]
        name = st["candidate"]
        st["undo"] = None
        st["candidate"], st["path"], st["params"] = "baseline", None, None
        st["eager_only"] = False
        st["recapture_only"] = False
        st["reprime_prefix_cache"] = False
        st["reach_optional"] = {}
        patched, st["patched"] = st.get("patched") or [], []
        try:
            if undo is not None:
                undo()
        finally:
            left = _restore_attrs(patched) + _undo_overrides()
            st["leftover"] = left
            if left:
                logger.warning("hot_swap_ext: undo of %s left %s changed; restored by the "
                               "harness", name, ", ".join(left))
                print(f"HOTAB WARNING undo of {name} left {', '.join(left)} changed; "
                      "restored by the harness", flush=True)

    def _strix_patch(self, path: str, params: dict | None = None,
                     check: Callable | None = None) -> None:
        """Import the candidate and call its patch(); `check(module)` runs
        between the two (refusals that depend on the candidate's flags).
        Module attributes are compared around patch() (_patched_attrs); an
        uncounted or dead patch is undone and refused (_guard_patched)."""
        st = self._strix_st()
        p = Path(path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"strix_swap: no candidate file {p}")
        st["n"] += 1
        name = f"strix_hot_{st['n']}_{p.stem}"
        spec = importlib.util.spec_from_file_location(name, p)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"strix_swap: cannot import {p}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        st.setdefault("dirs", set()).add(str(p.parent))
        spec.loader.exec_module(mod)
        if not callable(getattr(mod, "patch", None)):
            raise RuntimeError(f"strix_swap: {p} has no patch() function")
        if check is not None:
            check(mod)
        optional = _reach_optional(mod)
        patch_params, reserved = _split_reserved_params(mod, p, params)
        _COUNTERS.clear()
        before = _attr_snapshot(st["dirs"])
        undo = _call_patch(mod, p, patch_params)
        if not callable(undo):
            raise RuntimeError(f"strix_swap: {p}: patch() must return an undo function")
        patched = _patched_attrs(before, _attr_snapshot(st["dirs"]))
        del before
        problems = _guard_patched(patched, optional, st["dirs"])
        if problems:
            try:
                undo()
            finally:
                _restore_attrs(patched)
                _undo_overrides()
            raise RuntimeError(f"strix_swap: {p.stem}: " + "; ".join(problems))
        st["modules"].append(mod)
        st["undo"], st["candidate"], st["path"] = undo, p.stem, str(p)
        st["eager_only"] = bool(getattr(mod, "EAGER_ONLY", False))
        st["recapture_only"] = bool(getattr(mod, "RECAPTURE_ONLY", False))
        st["reprime_prefix_cache"] = (
            bool(getattr(mod, "REPRIME_PREFIX_CACHE", False))
            or bool(reserved.get("reprime", False))
        )
        st["params"] = dict(params) if params else None
        st["reach_optional"] = optional
        st["patched"] = patched

    def _strix_check_idle(self, what: str) -> None:
        n = self.model_runner.req_states.num_reqs
        if n != 0:
            raise RuntimeError(
                f"{what}: {n} requests are in flight in the model runner; drain "
                "the engine (no unfinished requests, scheduler idle) first"
            )

    def _strix_need_recompile(self, compiled: bool, requested: bool, traced: bool,
                              force: bool = False) -> bool:
        """Whether the next release + capture re-traces the model.

        Not compiled: as requested (the recompile path is then a profiling
        run and compile_or_warm_up_model before the capture). Compiled:
        always for a candidate whose code may be traced (`traced`: not
        RECAPTURE_ONLY; strix_swap refuses it without recompile); otherwise
        when the live compiled code holds another trace than the baseline's
        (an earlier candidate's, or a recompile that did not finish), or
        when forced."""
        if not compiled:
            return requested
        if traced:
            return True
        return force or self._strix_st()["compiled_of"] != "baseline"

    def _strix_recapture_as(self, recompile: bool, compiled: bool, compiled_of: str) -> dict:
        """_strix_recapture, keeping track of what the compiled code holds:
        `compiled_of` once the recompile finished ("reset" until then, so a
        failed recompile is redone by the next restore)."""
        st = self._strix_st()
        if recompile and compiled:
            st["compiled_of"] = "reset"
        timing = self._strix_recapture(recompile)
        if recompile and compiled:
            st["compiled_of"] = compiled_of
        return timing

    def _strix_traced_hits(self) -> list[str]:
        """Counted functions whose code Dynamo traced in a compile of this
        engine (inlined, or the compiled module's own forward)."""
        codes = set(_TRACED_CODES)
        try:
            codes.update(m.original_code_object() for m in self._strix_compiled_modules())
        except Exception:  # pragma: no cover - informative only
            pass
        return [c.name for c in _COUNTERS if c.code is not None and c.code in codes]

    def _strix_took_effect(self, recompile: bool, compiled: bool = False) -> int:
        """Capture-time calls of the candidate's counted functions; raises
        when the swap cannot be shown to have reached the captured graphs.

        Under torch.compile a traced function runs in Python only while
        Dynamo traces it (`compiling`), never at capture (the compiled code
        replays without it). So after a recompile of a compiled model the
        swap is accepted when a counted function ran during capture or was
        traced during this recompile; otherwise a counted function must have
        run during capture."""
        st = self._strix_st()
        name = st["candidate"]
        if not _COUNTERS:
            raise RuntimeError(
                f"strix_swap {name}: the candidate wrapped nothing in "
                "hot_swap_ext.counted(), so the swap cannot be verified; wrap "
                "the function it expects to run"
            )
        cap = sum(c.capture for c in _COUNTERS)
        traced = sum(c.compiling for c in _COUNTERS)
        ro = bool(st.get("recapture_only"))
        if compiled and ro and traced:
            raise RuntimeError(
                f"strix_swap {name}: RECAPTURE_ONLY, but torch.compile traced a "
                "counted function into the compiled graph during this recompile: "
                "its code is inside the traced region, so a recapture alone would "
                "replay the old trace; drop RECAPTURE_ONLY (and use --recompile) "
                f"(counters {_counters()})"
            )
        if cap == 0 and traced == 0 and st.get("eager_only"):
            return 0  # checked on the eager calls instead (hot_ab.py)
        if recompile and compiled:
            if cap == 0 and traced == 0:
                raise RuntimeError(
                    f"strix_swap {name}: patched function neither ran during graph "
                    "capture nor was traced while torch.compile traced the model "
                    "again: another implementation owns this path, or the patched "
                    f"name is not the one the code looks up (counters {_counters()})"
                )
            return cap
        if cap == 0:
            hint = ""
            if compiled and ro:
                hint = ("; on a compiled model a function inside the traced region "
                        "runs only while torch.compile traces, never at capture: drop "
                        "RECAPTURE_ONLY and use --recompile")
            raise RuntimeError(
                f"strix_swap {name}: patched function never ran during "
                "graph capture: another implementation owns this path, or "
                f"nothing was captured{hint} (counters {_counters()})"
            )
        if not recompile and traced:
            raise RuntimeError(
                f"strix_swap {name}: patched function ran under "
                "torch.compile tracing; it is baked into a compiled graph, "
                f"rerun with recompile (counters {_counters()})"
            )
        if compiled and ro:
            hits = self._strix_traced_hits()
            if hits:
                raise RuntimeError(
                    f"strix_swap {name}: RECAPTURE_ONLY, but {', '.join(hits)} "
                    "was traced into the compiled graph when this engine compiled "
                    "(Dynamo inlined it): a recapture alone replays that trace; "
                    "drop RECAPTURE_ONLY and use --recompile"
                )
        return cap

    def _strix_result(self, mode: str, t0: float, mem0: dict, timing: dict | None, cap) -> dict:
        st = self._strix_st()
        info = self._strix_compile_info()
        timing = timing or {}
        return {
            "candidate": st["candidate"],
            "path": st["path"],
            "params": st["params"],
            "swap_s": time.perf_counter() - t0,
            "release_s": timing.get("release_s", 0.0),
            "capture_s": timing.get("capture_s", 0.0),
            "graph_bytes": timing.get("graph_bytes", 0),
            "free_after_release": timing.get("free_after_release"),
            "mode": mode,
            "graphs_of": st["graphs_of"],
            "compiled_of": st["compiled_of"],
            "cudagraph_mode": info["cudagraph_mode"],
            "compilation_mode": info["compilation_mode"],
            "breakable": info["breakable"],
            "compiled": info["compiled"],
            "capture_calls": cap,
            "traced_calls": sum(c.compiling for c in _COUNTERS),
            "eager_only": bool(st.get("eager_only")),
            "recapture_only": bool(st.get("recapture_only")),
            "reprime_prefix_cache": bool(st.get("reprime_prefix_cache")),
            "num_capture_descs": info["num_capture_descs"],
            "counters": _counters(),
            **self._strix_guard_state(),
            "gpu_mem_before": mem0,
            "gpu_mem_after": _gpu_mem(),
        }

    def _strix_guard_state(self) -> dict:
        """The no-op guard's view of the current candidate: REACH_OPTIONAL,
        the module attributes patch() rebound, the dispatcher overrides
        registered, and what the last undo left (restored by the harness)."""
        st = self._strix_st()
        return {
            "reach_optional": dict(st.get("reach_optional") or {}),
            "patched": [{"target": p["target"], "kind": p["kind"]}
                        for p in st.get("patched") or []],
            "overrides": [f"{ov.namespace}::{op}@{ov.key}" for ov in _OVERRIDES
                          for op in getattr(ov, "ops", ())],
            "leftover": list(st.get("leftover") or []),
        }

    # -- RPC entry points -------------------------------------------------

    def strix_swap(
        self, path: str, recompile: bool = False, recapture: bool = True,
        params: dict | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        self._strix_check_idle("strix_swap")
        st = self._strix_st()
        info = self._strix_compile_info()
        compiled = info["compiled"]
        if recompile and not recapture:
            raise ValueError("strix_swap: recompile needs recapture")

        def check(mod) -> None:
            if not compiled or getattr(mod, "RECAPTURE_ONLY", False):
                return
            if not recompile:
                raise RuntimeError(
                    "strix_swap: the model is torch-compiled (compilation mode "
                    f"{info['compilation_mode']}, compiled submodule "
                    f"{info['has_compiled_submodule']}, _compiled_call_impl "
                    f"{info['compiled_call_impl']}): the swapped function may be "
                    "traced into the compiled graph, and a recapture would replay "
                    "it unchanged; --recompile is required (or RECAPTURE_ONLY = True "
                    "in a candidate whose patched code only runs outside the traced "
                    "region: inside an opaque custom op, or outside the compiled "
                    "module)"
                )
            if info["compiled_call_impl"] and not info["has_compiled_submodule"]:
                raise RuntimeError(
                    "strix_swap: the model is compiled with stock torch.compile "
                    "(_compiled_call_impl, no @support_torch_compile module): "
                    "--recompile resets @support_torch_compile modules only; "
                    "only RECAPTURE_ONLY candidates can be swapped"
                )

        mem0 = _gpu_mem()
        timing = None
        if not recapture:
            # The negative control measures the candidate on eager paths over
            # baseline graphs: recapture the baseline first (always, so this
            # arm goes through the same release + capture as the others).
            self._strix_undo()
            timing = self._strix_recapture_as(
                self._strix_need_recompile(compiled, False, False), compiled, "baseline")
            st["graphs_of"] = "baseline"
        self._strix_undo()
        self._strix_patch(path, params, check)
        ro = bool(st.get("recapture_only"))
        cap = None
        did_recompile = False
        if recapture:
            do_recompile = self._strix_need_recompile(compiled, recompile, traced=not ro)
            try:
                timing = self._strix_recapture_as(
                    do_recompile, compiled, "baseline" if ro else st["candidate"])
                did_recompile = do_recompile
                st["graphs_of"] = st["candidate"]
                if info["num_capture_descs"] > 0:
                    cap = self._strix_took_effect(do_recompile, compiled)
            except BaseException as e:
                failed = st["candidate"]
                self._strix_undo()
                try:
                    self._strix_recapture_as(
                        self._strix_need_recompile(compiled, recompile, False),
                        compiled, "baseline")
                    st["graphs_of"] = "baseline"
                except BaseException as e2:
                    st["graphs_of"] = "broken"
                    raise RuntimeError(
                        f"strix_swap {failed} failed ({e!r}), and recapturing the "
                        f"baseline failed too ({e2!r}): the engine is unusable"
                    ) from e
                raise RuntimeError(
                    f"{e} [strix_swap {failed}: undone, baseline graphs recaptured]"
                ) from e
        mode = "recompile" if did_recompile else "recapture" if recapture else "no-recapture"
        return self._strix_result(mode, t0, mem0, timing, cap)

    def strix_restore(self, recapture: bool = True, recompile: bool = False,
                      new_capture_stream: bool = False, purge_helpers: bool = False,
                      force_recompile: bool = False) -> dict:
        """Back to the baseline. On a compiled model the code is traced again
        only when the live compiled code is not the baseline's (or with
        force_recompile); otherwise this is a recapture."""
        # new_capture_stream: capture on a new pool stream as vLLM does by
        # default (_strix_one_capture_stream), to measure the memory it costs.
        self._strix_st()["new_capture_stream"] = new_capture_stream
        t0 = time.perf_counter()
        self._strix_check_idle("strix_restore")
        st = self._strix_st()
        if (recompile or force_recompile) and not recapture:
            raise ValueError("strix_restore: recompile needs recapture")
        compiled = self._strix_compile_info()["compiled"]
        mem0 = _gpu_mem()
        self._strix_undo()
        _COUNTERS.clear()
        # After the undo: nothing patched refers to the helpers any more.
        purged = _purge_helpers(st.get("dirs", ())) if purge_helpers else None
        timing = None
        did_recompile = False
        if recapture:
            did_recompile = self._strix_need_recompile(compiled, recompile, False,
                                                       force_recompile)
            timing = self._strix_recapture_as(did_recompile, compiled, "baseline")
            st["graphs_of"] = "baseline"
        mode = "recompile" if did_recompile else "recapture" if recapture else "no-recapture"
        out = self._strix_result(mode, t0, mem0, timing, None)
        if purged is not None:
            out["purged"] = purged
        return out

    def strix_state(self) -> dict:
        st = self._strix_st()
        return {
            "candidate": st["candidate"],
            "path": st["path"],
            "params": st["params"],
            "graphs_of": st["graphs_of"],
            "compiled_of": st["compiled_of"],
            "eager_only": bool(st.get("eager_only")),
            "recapture_only": bool(st.get("recapture_only")),
            "reprime_prefix_cache": bool(st.get("reprime_prefix_cache")),
            "num_reqs": self.model_runner.req_states.num_reqs,
            "counters": _counters(),
            **self._strix_guard_state(),
            **self._strix_compile_info(),
        }

    # -- startup candidate (served confirmation) ---------------------------

    def init_worker_extension(self) -> None:
        """Called by WorkerWrapperBase.init_device right after Worker.init_device.

        Order in a worker: load_general_plugins() (strix_vllm.register()
        patches vllm.models.inkling2.amd.* there) -> Worker construction ->
        init_device -> this hook -> load_model -> memory profiling (the
        first forward: compiled models are traced and compiled here) -> KV
        cache -> compile_or_warm_up_model (warmup, first capture). The
        candidate is applied by wrapping compile_or_warm_up_model, so it sits
        on top of everything the plugin and model loading installed, at the
        same point of the lifecycle where strix_swap applies it in-process.
        On a compiled model that is after the trace, so only RECAPTURE_ONLY
        candidates are accepted there.

        Always: the trace log (_install_trace_log) goes in before the first
        compile, for the RECAPTURE_ONLY check.
        """
        _install_trace_log()
        path = os.environ.get("STRIX_HOT_CANDIDATE")
        if not path:
            return
        st = self._strix_st()
        st["pending_env"] = path
        original = self.compile_or_warm_up_model

        def compile_or_warm_up_model(*args, **kwargs):
            if st["pending_env"] is not None:
                st["pending_env"] = None
                compiled = self._strix_compile_info()["compiled"]

                def check(mod) -> None:
                    if compiled and not getattr(mod, "RECAPTURE_ONLY", False):
                        raise RuntimeError(
                            f"STRIX_HOT_CANDIDATE {path}: the model is torch-compiled "
                            "and the memory profiling run has traced it already, so "
                            "patched code inside the traced region would not reach "
                            "the compiled graph; only RECAPTURE_ONLY candidates apply "
                            "at startup (hot_ab.py --recompile swaps the others)"
                        )

                self._strix_patch(path, check=check)
                logger.warning(
                    "hot_swap_ext: STRIX_HOT_CANDIDATE %s applied before warmup "
                    "and graph capture", path,
                )
                out = original(*args, **kwargs)
                st["graphs_of"] = st["candidate"]
                info = self._strix_compile_info()
                cap = sum(c.capture for c in _COUNTERS)
                logger.warning(
                    "hot_swap_ext: %s after capture: %d capture descs, counters %s",
                    st["candidate"], info["num_capture_descs"], _counters(),
                )
                if (info["num_capture_descs"] > 0 and _COUNTERS and cap == 0
                        and not st.get("eager_only")):
                    raise RuntimeError(
                        f"STRIX_HOT_CANDIDATE {path}: patched function never ran "
                        "during graph capture: another implementation owns this "
                        f"path (counters {_counters()})"
                    )
                hits = self._strix_traced_hits() if compiled else []
                if hits:
                    raise RuntimeError(
                        f"STRIX_HOT_CANDIDATE {path}: RECAPTURE_ONLY, but "
                        f"{', '.join(hits)} was traced into the compiled graph"
                    )
                return out
            return original(*args, **kwargs)

        # Instance attribute: the executor's collective_rpc resolves
        # "compile_or_warm_up_model" on this worker object.
        self.compile_or_warm_up_model = compile_or_warm_up_model
        logger.warning("hot_swap_ext: STRIX_HOT_CANDIDATE %s pending (first capture)", path)
