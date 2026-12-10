# SPDX-License-Identifier: GPL-3.0-only
"""Frozen copies of the NPU orchestration Python, the oracle for the C++ port
(.py2cpp/npu-plan.md, NPU-0).

The files next to this one are byte-for-byte copies, taken before the port, of

    python/strix_vllm/{npu,qwen4_exp_npu,raon1_npu}.py

(v0.2.0 with the GPL-3.0-only header). Never edit them; freeze.py
refuses to overwrite one. They load here as `legacy_npu.<name>`, next to the
live modules and without touching them:

- each copy gets its own `__import__`: `from strix_vllm import npu` (and
  `qwen4_exp_npu`, `raon1_npu`) gives the copies; `disabled`, `_env_names`,
  `raon1_mini`, vLLM and `strix` resolve to the live modules;
- after the `npu` copy loads, its `_LIB` is a fakelib.FakeLib (no
  libstrix_npu.so), `_stream()` a null stream and `_view()` the fake's arena
  memory, so nothing needs a device.

qwen3_5_npu.py is frozen with the one-runtime layout of the 27B (one runtime
holds both K halves; STRIX_NPU_HALF_RUNTIMES=1 restores two). gemma4_npu.py
was deleted (user decision 1) and is never frozen.

    import legacy_npu
    npu = legacy_npu.load("npu")
    fake = legacy_npu.FakeLib()
    with legacy_npu.fake_device(fake, npu):          # "cuda" tensors on the CPU
        rt = npu.NpuRuntime.open(64, [(1, npu.GDN_IN, w)], "0000:c5:00.0", banks=2)
        seq = rt.kick(1, npu.GDN_IN, x, 0)
        rt.result_into(seq, [(out, 0, n)], 0)
    fake.log  # [("builder_new", 64), ("add_layer", 1, 0, n), ...]

`fake_device` works on the live `strix_vllm.npu` too, so a test can run the
same calls through the copy and through the port and compare logs and
tensors. Module-level env reads run when a copy loads: `load(name,
fresh=True)` (or `reset()`) runs it again. Not shipped (pyproject packages
python/ only).
"""

from __future__ import annotations

import builtins
import contextlib
import ctypes
import importlib.util
import sys
import types
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode

DIR = Path(__file__).resolve().parent

# legacy name -> frozen file
FILES = {
    "npu": "npu.py",
    "qwen4_exp_npu": "qwen4_exp_npu.py",
    "raon1_npu": "raon1_npu.py",
    "qwen3_5_npu": "qwen3_5_npu.py",
}

_modules: dict[str, types.ModuleType] = {}
_real_import = builtins.__import__

# No submodule lookup on disk: `import legacy_npu.npu` would run the copy with
# its real imports. The copies come from load(), fakelib from below.
__path__: list[str] = []


def _load_helper(name: str) -> types.ModuleType:
    qual = f"{__name__}.{name}"
    spec = importlib.util.spec_from_file_location(qual, DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[qual] = mod
    spec.loader.exec_module(mod)
    return mod


fakelib = _load_helper("fakelib")
FakeLib = fakelib.FakeLib


def load(name: str, fresh: bool = False) -> types.ModuleType:
    """The frozen copy `name` (a key of FILES), loaded once; fresh=True loads
    it again (module-level env reads and state start over)."""
    if name not in FILES:
        raise KeyError(f"no legacy NPU module {name!r}; have {sorted(FILES)}")
    if not fresh and name in _modules:
        return _modules[name]
    qual = f"{__name__}.{name}"
    spec = importlib.util.spec_from_file_location(qual, DIR / FILES[name])
    mod = importlib.util.module_from_spec(spec)
    mod.__dict__["__builtins__"] = dict(builtins.__dict__, __import__=_import)
    _modules[name] = mod
    sys.modules[qual] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        _modules.pop(name, None)
        sys.modules.pop(qual, None)
        raise
    if name == "npu":
        install(FakeLib(), mod)
    return mod


def reset() -> None:
    """Forget every loaded copy (the next load() runs it again)."""
    for name in list(_modules):
        sys.modules.pop(f"{__name__}.{name}", None)
    _modules.clear()


def install(fake: FakeLib, npu_module: types.ModuleType) -> None:
    """Points an npu module (a copy or the live one) at `fake`: its library,
    a null stream and the fake's arena memory for raw device addresses."""
    npu_module._LIB = fake
    npu_module._stream = lambda: ctypes.c_void_p(0)
    npu_module._view = fake.view


def __getattr__(name: str):
    if name in FILES:
        return load(name)
    raise AttributeError(name)


# ----------------------------------------------------------------- the fake device


class _CpuAsCuda(TorchFunctionMode):
    """device="cuda" in factories and .to() becomes the CPU."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        dev = kwargs.get("device")
        if dev is not None and torch.device(dev).type == "cuda":
            kwargs["device"] = "cpu"
        args = tuple("cpu" if isinstance(a, str) and a.startswith("cuda")
                     else torch.device("cpu") if isinstance(a, torch.device) and a.type == "cuda"
                     else a for a in args)
        return func(*args, **kwargs)


class _NullStream:
    cuda_stream = 0

    def synchronize(self) -> None:
        pass

    def wait_stream(self, other) -> None:
        pass


@contextlib.contextmanager
def fake_device(fake: FakeLib, *npu_modules: types.ModuleType):
    """Within the block: each npu module drives `fake`; "cuda" tensors are CPU
    tensors; torch.cuda.synchronize / current_stream are no-ops; the pack and
    epilogue ops run fakelib's CPU kernels over the fake arenas."""
    saved = [(m, m._LIB, m._stream, m._view) for m in npu_modules]
    cuda_saved = (torch.cuda.synchronize, torch.cuda.current_stream)
    for m in npu_modules:
        install(fake, m)
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.current_stream = lambda *a, **k: _NullStream()
    try:
        with fakelib.chain_ops(fake), _CpuAsCuda():
            yield fake
    finally:
        torch.cuda.synchronize, torch.cuda.current_stream = cuda_saved
        for m, lib, stream, view in saved:
            m._LIB, m._stream, m._view = lib, stream, view


# ----------------------------------------------------------------- imports


def _strix_vllm():
    import strix_vllm

    return strix_vllm


class _Proxy(types.ModuleType):
    """strix_vllm with the frozen NPU modules in place of the live ones."""

    def __getattr__(self, attr):
        if attr in FILES:
            return load(attr)
        return getattr(_strix_vllm(), attr)


_strix_vllm_proxy = _Proxy("strix_vllm")
_LIVE = {f"strix_vllm.{n}": n for n in FILES}


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0:
        if name in _LIVE:
            return load(_LIVE[name]) if fromlist else _strix_vllm_proxy
        if name == "strix_vllm":
            return _strix_vllm_proxy
    return _real_import(name, globals, locals, fromlist, level)
