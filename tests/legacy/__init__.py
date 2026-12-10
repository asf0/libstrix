# SPDX-License-Identifier: GPL-3.0-only
"""Frozen copies of the plugin's Python routing, the oracle for the C++ port.

The files next to this one are byte-for-byte copies, taken before the
Python-to-C++ migration, of

    python/strix/registry.py   -> registry.py
    python/strix/__init__.py   -> strix_init.py
    python/strix_vllm/{moe,linear,fp8,dense_w8,lm_head_w8,int8,mxfp4}.py

Never edit them. They are loaded here under the names `legacy.<name>`, next to
the live `strix` / `strix_vllm` modules and without touching them:

- each copy gets its own `__import__`, so its imports of `strix`,
  `strix.registry` and the seven `strix_vllm` files resolve to the other
  copies, and everything else in `strix_vllm` (`disabled`, `model_gate`, ...)
  to the live package;
- its `torch` is a thin proxy: `torch.ops.strix` and
  `torch.nn.functional.linear` are the real ones, or a `Recorder` inside
  `recording()` (recorder.py); `torch.ops.load_library` does nothing (the live
  `strix` loads `_C.so`) and `torch.library.register_fake` only collects the
  fake (see `fakes()`), so loading `strix_init` registers nothing.

    import legacy
    lin = legacy.load("linear")          # or: from legacy import linear
    with legacy.recording() as rec:
        lin._w4_apply_impl(x, w_q, w_s, None, 40, 32)   # meta tensors
    rec.ops  # ["w4a16_skinny_gemm"]

Module-level env reads run when a copy is loaded: `load(name, fresh=True)`
(or `reset()`) re-runs it after changing os.environ. Not shipped: pyproject
packages only python/strix and python/strix_vllm, and the image copies only
python/ into its builder stage.
"""

from __future__ import annotations

import builtins
import contextlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import torch

DIR = Path(__file__).resolve().parent

# legacy name -> frozen file
FILES = {
    "registry": "registry.py",
    "strix": "strix_init.py",
    "moe": "moe.py",
    "linear": "linear.py",
    "fp8": "fp8.py",
    "dense_w8": "dense_w8.py",
    "lm_head_w8": "lm_head_w8.py",
    "int8": "int8.py",
    "mxfp4": "mxfp4.py",
}
# live module name -> legacy name, for imports inside the copies
_LIVE = {"strix": "strix", "strix.registry": "registry"}
_LIVE.update({f"strix_vllm.{n}": n for n in FILES if n not in ("registry", "strix")})
_VLLM_PARTS = {n for n in FILES if n not in ("registry", "strix")}

_modules: dict[str, types.ModuleType] = {}
_fakes: dict[str, object] = {}
_state = {"rec": None, "loading": None}
_real_import = builtins.__import__

# No submodule lookup on disk: `import legacy.linear` would run the copy with
# its real imports. The copies come from load(), recorder.py from below.
__path__: list[str] = []


def load(name: str, fresh: bool = False) -> types.ModuleType:
    """The frozen copy `name` (a key of FILES), loaded once; fresh=True
    loads it again (module-level env reads and caches start over)."""
    if name not in FILES:
        raise KeyError(f"no legacy module {name!r}; have {sorted(FILES)}")
    if not fresh and name in _modules:
        return _modules[name]
    qual = f"{__name__}.{name}"
    spec = importlib.util.spec_from_file_location(qual, DIR / FILES[name])
    mod = importlib.util.module_from_spec(spec)
    mod.__dict__["__builtins__"] = dict(builtins.__dict__, __import__=_import)
    _modules[name] = mod
    sys.modules[qual] = mod
    prev, _state["loading"] = _state["loading"], name
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        _modules.pop(name, None)
        sys.modules.pop(qual, None)
        raise
    finally:
        _state["loading"] = prev
    return mod


def reset() -> None:
    """Forget every loaded copy (the next load() runs it again)."""
    for name in list(_modules):
        sys.modules.pop(f"{__name__}.{name}", None)
    _modules.clear()


def fakes() -> dict[str, object]:
    """op name -> the frozen register_fake function of strix_init (all 47,
    the 10 `_fake_if_built` ones included)."""
    load("strix")
    return dict(_fakes)


def op_schemas() -> dict[str, str]:
    """op name -> schema of the 68 strix ops, frozen from the 0.2.0 _C.so."""
    return json.loads((DIR / "op_schemas.json").read_text())


def snapshot() -> list[dict]:
    """registry_snapshot.json decoded: equal to the frozen registry's
    kernels() (Range values are legacy.registry.Range)."""
    reg = load("registry")

    def dec(v):
        if isinstance(v, list):
            return [dec(x) for x in v]
        if isinstance(v, dict):
            if set(v) == {"Range"}:
                return reg.Range(*v["Range"])
            if set(v) == {"tuple"}:
                return tuple(dec(x) for x in v["tuple"])
            return {k: dec(x) for k, x in v.items()}
        return v

    return dec(json.loads((DIR / "registry_snapshot.json").read_text()))


def encode_kernels(rows: list[dict]) -> list[dict]:
    """kernels() as JSON-safe data: Range -> {"Range": [lo, hi, multiple]},
    tuple -> {"tuple": [...]}; key order, bools and None kept."""
    reg = load("registry")

    def enc(v):
        if isinstance(v, reg.Range):
            return {"Range": [v.lo, v.hi, v.multiple]}
        if isinstance(v, tuple):
            return {"tuple": [enc(x) for x in v]}
        if isinstance(v, list):
            return [enc(x) for x in v]
        if isinstance(v, dict):
            return {k: enc(x) for k, x in v.items()}
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        raise TypeError(f"cannot freeze {type(v).__name__}: {v!r}")

    return enc(rows)


@contextlib.contextmanager
def recording(rec=None):
    """Within the block, the copies' torch.ops.strix, F.linear,
    vllm._custom_ops.wvSplitK_int4_g and rocm_unquantized_gemm_impl are the
    recorder's: they log the call and return an empty tensor."""
    if rec is None:
        rec = recorder.Recorder()
    prev, _state["rec"] = _state["rec"], rec
    try:
        yield rec
    finally:
        _state["rec"] = prev


def __getattr__(name: str):
    if name in FILES:
        return load(name)
    raise AttributeError(name)


# ----------------------------------------------------------------- proxies


class _Proxy(types.ModuleType):
    """Delegates every attribute to `target()` except those in `over`, which
    map to a zero-argument function giving the value."""

    def __init__(self, name, target, over):
        super().__init__(name)
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_over", over)

    def __getattr__(self, attr):
        over = object.__getattribute__(self, "_over")
        if attr in over:
            return over[attr]()
        return getattr(object.__getattribute__(self, "_target")(), attr)

    def __setattr__(self, attr, value):  # copies never set torch attributes
        setattr(object.__getattribute__(self, "_target")(), attr, value)


def _strix_ops():
    rec = _state["rec"]
    if rec is not None:
        return rec
    if _state["loading"] == "strix":
        # _fake_if_built probes ops by attribute: answer from the frozen
        # schemas so every fake is collected, whatever _C.so is loaded.
        return recorder.Recorder()
    return torch.ops.strix


def _register_fake(qualname, fn=None, *args, **kwargs):
    name = qualname.split("::", 1)[1]

    def deco(f):
        _fakes[name] = f
        return f

    return deco(fn) if fn is not None else deco


def _rec_or(name, real):
    def get():
        rec = _state["rec"]
        return getattr(rec, name) if rec is not None else real()

    return get


_ops = _Proxy(
    "torch.ops",
    lambda: torch.ops,
    {"strix": _strix_ops, "load_library": lambda: (lambda path: None)},
)
_functional = _Proxy(
    "torch.nn.functional",
    lambda: torch.nn.functional,
    {"linear": _rec_or("F_linear", lambda: torch.nn.functional.linear)},
)
_nn = _Proxy("torch.nn", lambda: torch.nn, {"functional": lambda: _functional})
_library = _Proxy("torch.library", lambda: torch.library, {"register_fake": lambda: _register_fake})
_torch = _Proxy(
    "torch",
    lambda: torch,
    {"ops": lambda: _ops, "nn": lambda: _nn, "library": lambda: _library},
)


def _custom_ops():
    import vllm._custom_ops as ops

    return ops


def _layers_utils():
    import vllm.model_executor.layers.utils as utils

    return utils


_vllm_custom_ops = _Proxy(
    "vllm._custom_ops",
    _custom_ops,
    {"wvSplitK_int4_g": _rec_or("wvSplitK_int4_g", lambda: _custom_ops().wvSplitK_int4_g)},
)
_vllm_layers_utils = _Proxy(
    "vllm.model_executor.layers.utils",
    _layers_utils,
    {
        "rocm_unquantized_gemm_impl": _rec_or(
            "rocm_unquantized_gemm_impl",
            lambda: _layers_utils().rocm_unquantized_gemm_impl,
        )
    },
)


def _vllm():
    import vllm

    return vllm


_vllm_top = _Proxy("vllm", _vllm, {"_custom_ops": lambda: _vllm_custom_ops})


def _strix_vllm():
    import strix_vllm

    return strix_vllm


_strix_vllm_proxy = _Proxy(
    "strix_vllm", _strix_vllm, {n: (lambda n=n: load(n)) for n in _VLLM_PARTS}
)


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0:
        if name == "torch" and not fromlist:
            return _torch
        if name in _LIVE:
            if fromlist or "." not in name:
                return load(_LIVE[name])
            return _strix_vllm_proxy if name.startswith("strix_vllm.") else load("strix")
        if name == "strix_vllm":
            return _strix_vllm_proxy
        if name == "vllm._custom_ops":
            return _vllm_custom_ops if fromlist else _vllm_top
        if name == "vllm.model_executor.layers.utils" and fromlist:
            return _vllm_layers_utils
    return _real_import(name, globals, locals, fromlist, level)


def _load_recorder() -> types.ModuleType:
    qual = f"{__name__}.recorder"
    spec = importlib.util.spec_from_file_location(qual, DIR / "recorder.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[qual] = mod
    spec.loader.exec_module(mod)
    return mod


recorder = _load_recorder()
