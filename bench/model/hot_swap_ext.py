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
function ran during graph capture, so a candidate whose target is owned by
another implementation (or never captured) is refused, not benchmarked. A
candidate for an eager-only path (prefill kernels outside the decode graphs)
sets `EAGER_ONLY = True`: the capture check is skipped, the swap result says
`eager_only`, and hot_ab.py refuses the arm instead if no counted function
ran in its correctness pass.

Compiled models (torch.compile, compiled submodules) are refused unless
`recompile=True`: a swapped function may be traced into the compiled graph,
which a recapture alone replays unchanged.

In a served container, `STRIX_HOT_CANDIDATE=/path/to/candidate.py` applies a
candidate at startup (`--worker-extension-cls hot_swap_ext.StrixHotSwap`,
this directory on PYTHONPATH): right before the first warmup and graph
capture, after the libstrix plugin and model loading.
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
    torch.compile traces."""

    __slots__ = ("name", "total", "capture", "compiling")

    def __init__(self, name: str):
        self.name = name
        self.total = 0
        self.capture = 0
        self.compiling = 0

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "total": self.total,
            "capture": self.capture,
            "compiling": self.compiling,
        }


# Counters of the wrappers made since the last patch(); cleared before each.
_COUNTERS: list[_Counter] = []


def counted(fn: Callable, name: str | None = None) -> Callable:
    """`fn` wrapped in a call counter (same signature, via __wrapped__).

    Counts every call, the calls made while the current stream captures a
    CUDA graph, and those made while torch.compile traces. Inside a captured
    graph the wrapper only runs at capture time; on eager paths it costs two
    flag checks per call.
    """
    c = _Counter(name or getattr(fn, "__qualname__", None) or repr(fn))
    capturing = torch.cuda.is_current_stream_capturing
    compiling = torch.compiler.is_compiling

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        c.total += 1
        if capturing():
            c.capture += 1
        if compiling():
            c.compiling += 1
        return fn(*args, **kwargs)

    wrapper.strix_counter = c  # type: ignore[attr-defined]
    _COUNTERS.append(c)
    return wrapper


def _counters() -> list[dict]:
    return [c.as_dict() for c in _COUNTERS]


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


def _gpu_mem() -> dict:
    free, total = torch.cuda.mem_get_info()
    return {
        "free": int(free),
        "total": int(total),
        "reserved": int(torch.cuda.memory_reserved()),
        "allocated": int(torch.cuda.memory_allocated()),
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

    def _strix_compile_info(self) -> dict:
        from vllm.v1.worker.gpu.cudagraph_utils import has_compiled_submodule

        runner = self.model_runner
        models = [runner.get_model()]
        draft = runner.get_draft_model()
        if draft is not None:
            models.append(draft)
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
            from vllm.compilation.wrapper import reset_compile_wrapper

            torch.compiler.reset()
            with set_current_vllm_config(self.vllm_config):
                reset_compile_wrapper(runner.get_model())
                draft = getattr(runner.speculator, "model", None)
                if draft is not None:
                    reset_compile_wrapper(draft)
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
        with set_current_vllm_config(self.vllm_config), fixed:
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
        st = self._strix_st()
        undo = st["undo"]
        st["undo"] = None
        st["candidate"], st["path"], st["params"] = "baseline", None, None
        st["eager_only"] = False
        if undo is not None:
            undo()

    def _strix_patch(self, path: str, params: dict | None = None) -> None:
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
        _COUNTERS.clear()
        undo = _call_patch(mod, p, params)
        if not callable(undo):
            raise RuntimeError(f"strix_swap: {p}: patch() must return an undo function")
        st["modules"].append(mod)
        st["undo"], st["candidate"], st["path"] = undo, p.stem, str(p)
        st["eager_only"] = bool(getattr(mod, "EAGER_ONLY", False))
        st["params"] = dict(params) if params else None

    def _strix_check_idle(self, what: str) -> None:
        n = self.model_runner.req_states.num_reqs
        if n != 0:
            raise RuntimeError(
                f"{what}: {n} requests are in flight in the model runner; drain "
                "the engine (no unfinished requests, scheduler idle) first"
            )

    def _strix_took_effect(self, recompile: bool) -> int:
        """Capture-time calls of the candidate's counted functions; raises
        when the swap cannot be shown to have reached the captured graphs."""
        st = self._strix_st()
        if not _COUNTERS:
            raise RuntimeError(
                f"strix_swap {st['candidate']}: the candidate wrapped nothing in "
                "hot_swap_ext.counted(), so the swap cannot be verified; wrap "
                "the function it expects to run"
            )
        cap = sum(c.capture for c in _COUNTERS)
        if cap == 0 and st.get("eager_only"):
            return 0  # checked on the eager calls instead (hot_ab.py)
        if cap == 0:
            raise RuntimeError(
                f"strix_swap {st['candidate']}: patched function never ran during "
                "graph capture: another implementation owns this path, or "
                f"nothing was captured (counters {_counters()})"
            )
        if not recompile and any(c.compiling for c in _COUNTERS):
            raise RuntimeError(
                f"strix_swap {st['candidate']}: patched function ran under "
                "torch.compile tracing; it is baked into a compiled graph, "
                f"rerun with recompile (counters {_counters()})"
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
            "cudagraph_mode": info["cudagraph_mode"],
            "compilation_mode": info["compilation_mode"],
            "breakable": info["breakable"],
            "compiled": info["compiled"],
            "capture_calls": cap,
            "eager_only": bool(st.get("eager_only")),
            "num_capture_descs": info["num_capture_descs"],
            "counters": _counters(),
            "gpu_mem_before": mem0,
            "gpu_mem_after": _gpu_mem(),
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
        if info["compiled"] and not recompile:
            raise RuntimeError(
                "strix_swap: the model is torch-compiled (compilation mode "
                f"{info['compilation_mode']}, compiled submodule "
                f"{info['has_compiled_submodule']}, _compiled_call_impl "
                f"{info['compiled_call_impl']}): the swapped function may be "
                "traced into the compiled graph, and a recapture would replay "
                "it unchanged; --recompile is required"
            )
        if recompile and not recapture:
            raise ValueError("strix_swap: recompile needs recapture")
        mem0 = _gpu_mem()
        timing = None
        if not recapture:
            # The negative control measures the candidate on eager paths over
            # baseline graphs: recapture the baseline first (always, so this
            # arm goes through the same release + capture as the others).
            self._strix_undo()
            timing = self._strix_recapture(False)
            st["graphs_of"] = "baseline"
        self._strix_undo()
        self._strix_patch(path, params)
        cap = None
        if recapture:
            try:
                timing = self._strix_recapture(recompile)
                st["graphs_of"] = st["candidate"]
                if info["num_capture_descs"] > 0:
                    cap = self._strix_took_effect(recompile)
            except BaseException as e:
                failed = st["candidate"]
                self._strix_undo()
                try:
                    self._strix_recapture(recompile)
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
        mode = "recompile" if recompile else "recapture" if recapture else "no-recapture"
        return self._strix_result(mode, t0, mem0, timing, cap)

    def strix_restore(self, recapture: bool = True, recompile: bool = False,
                      new_capture_stream: bool = False, purge_helpers: bool = False) -> dict:
        # new_capture_stream: capture on a new pool stream as vLLM does by
        # default (_strix_one_capture_stream), to measure the memory it costs.
        self._strix_st()["new_capture_stream"] = new_capture_stream
        t0 = time.perf_counter()
        self._strix_check_idle("strix_restore")
        st = self._strix_st()
        if recompile and not recapture:
            raise ValueError("strix_restore: recompile needs recapture")
        mem0 = _gpu_mem()
        self._strix_undo()
        _COUNTERS.clear()
        # After the undo: nothing patched refers to the helpers any more.
        purged = _purge_helpers(st.get("dirs", ())) if purge_helpers else None
        timing = None
        if recapture:
            timing = self._strix_recapture(recompile)
            st["graphs_of"] = "baseline"
        mode = "recompile" if recompile else "recapture" if recapture else "no-recapture"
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
            "eager_only": bool(st.get("eager_only")),
            "num_reqs": self.model_runner.req_states.num_reqs,
            "counters": _counters(),
            **self._strix_compile_info(),
        }

    # -- startup candidate (served confirmation) ---------------------------

    def init_worker_extension(self) -> None:
        """Called by WorkerWrapperBase.init_device right after Worker.init_device.

        Order in a worker: load_general_plugins() (strix_vllm.register()
        patches vllm.models.inkling2.amd.* there) -> Worker construction ->
        init_device -> this hook -> load_model -> memory profiling -> KV
        cache -> compile_or_warm_up_model (warmup, first capture). The
        candidate is applied by wrapping compile_or_warm_up_model, so it sits
        on top of everything the plugin and model loading installed, at the
        same point of the lifecycle where strix_swap applies it in-process.
        """
        path = os.environ.get("STRIX_HOT_CANDIDATE")
        if not path:
            return
        st = self._strix_st()
        st["pending_env"] = path
        original = self.compile_or_warm_up_model

        def compile_or_warm_up_model(*args, **kwargs):
            if st["pending_env"] is not None:
                st["pending_env"] = None
                self._strix_patch(path)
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
                return out
            return original(*args, **kwargs)

        # Instance attribute: the executor's collective_rpc resolves
        # "compile_or_warm_up_model" on this worker object.
        self.compile_or_warm_up_model = compile_or_warm_up_model
        logger.warning("hot_swap_ext: STRIX_HOT_CANDIDATE %s pending (first capture)", path)
