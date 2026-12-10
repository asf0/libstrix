# SPDX-License-Identifier: GPL-3.0-only
"""bench/model/hot_candidates/_override.py: kernels replaced or wrapped at
the dispatcher reach every caller (Python and C++ through a cached
dispatcher handle), wrappers run the kernel they replace, overrides nest and
undo restores the built-in kernel. A test op defined here covers the helper
on CPU; strix_testing (in _C.so) adds a C++ caller, and with a GPU a CUDA
graph captured with the override, replayed, and recaptured after undo."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model" / "hot_candidates"))
from _override import Override  # noqa: E402

# One library per process (a namespace is defined once).
_LIB: list = []


def _ovtest():
    if not _LIB:
        lib = torch.library.Library("strix_ovtest", "DEF")
        lib.define("scale(Tensor x, *, float k=2.0) -> Tensor")
        lib.define("fill(Tensor(a!) out, Tensor x) -> ()")

        def fill(out, x):
            out.copy_(x)

        lib.impl("scale", lambda x, *, k=2.0: x * k, "CPU")
        lib.impl("fill", fill, "CPU")
        _LIB.append(lib)
    return torch.ops.strix_ovtest


def test_replace_and_undo():
    ops = _ovtest()
    x = torch.ones(3)
    ov = Override("strix_ovtest", "CPU")
    ov.replace("scale", lambda x, *, k=2.0: x - k)
    assert torch.equal(ops.scale(x, k=5.0), x - 5) and ov.ops == ["scale"]
    ov.undo()
    assert torch.equal(ops.scale(x, k=5.0), x * 5) and ov.ops == []
    ov.undo()  # twice is harmless


def test_wrap_calls_the_replaced_kernel():
    ops = _ovtest()
    x = torch.ones(2)
    seen = []

    def timed(orig, *args, **kwargs):
        seen.append(sorted(kwargs))
        return orig(*args, **kwargs) + 100

    ov = Override("strix_ovtest", "CPU")
    ov.wrap("scale", timed)
    try:
        assert torch.equal(ops.scale(x, k=3.0), x * 3 + 100)
        assert torch.equal(ops.scale(x), x * 2 + 100)
        assert seen == [["k"], []]
    finally:
        ov.undo()
    assert torch.equal(ops.scale(x), x * 2)


def test_wrap_void_op():
    ops = _ovtest()
    x, out = torch.ones(2), torch.empty(2)
    ov = Override("strix_ovtest", "CPU")
    ov.wrap("fill", lambda orig, out, x: orig(out, x * 7))
    try:
        assert ops.fill(out, x) is None and torch.equal(out, x * 7)
    finally:
        ov.undo()
    ops.fill(out, x)
    assert torch.equal(out, x)


def test_overrides_nest():
    ops = _ovtest()
    x = torch.ones(2)
    outer = Override("strix_ovtest", "CPU")
    outer.wrap("scale", lambda orig, *a, **k: orig(*a, **k) + 1000)
    inner = Override("strix_ovtest", "CPU")
    inner.wrap("scale", lambda orig, *a, **k: -orig(*a, **k))
    try:
        assert torch.equal(ops.scale(x), -(x * 2 + 1000))
        inner.undo()
        assert torch.equal(ops.scale(x), x * 2 + 1000)
    finally:
        inner.undo()
        outer.undo()
    assert torch.equal(ops.scale(x), x * 2)


def test_has_kernel():
    _ovtest()
    assert Override("strix_ovtest", "CPU").has_kernel("scale")
    assert not Override("strix_ovtest", "CUDA").has_kernel("scale")


# -- C++ callers (strix_testing in _C.so) -----------------------------------------


def _testing_ops():
    try:
        import strix  # noqa: F401  (loads _C.so)

        return torch.ops.strix_testing
    except (ImportError, OSError, RuntimeError):
        return None


needs_testing = pytest.mark.skipif(
    _testing_ops() is None or not hasattr(_testing_ops(), "call_add_one"),
    reason="_C.so without strix_testing (before the C++ dispatch layer)",
)


@needs_testing
def test_cpp_caller_sees_replace_and_wrap():
    t = torch.ops.strix_testing
    x = torch.arange(4.0)
    ov = Override("strix_testing", "CPU")
    ov.replace("add_one", lambda x: x + 100)
    try:
        assert torch.equal(t.call_add_one(x), (x + 100) * 2)
    finally:
        ov.undo()
    assert torch.equal(t.call_add_one(x), (x + 1) * 2)
    calls = []
    ov.wrap("add_one", lambda orig, x: calls.append(1) or orig(x) * 10)
    try:
        with torch.inference_mode():  # how vLLM runs the model
            assert torch.equal(t.call_add_one(x), (x + 1) * 10 * 2)
    finally:
        ov.undo()
    assert calls == [1] and torch.equal(t.call_add_one(x), (x + 1) * 2)


@needs_testing
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_override_under_cuda_graph_capture():
    t = torch.ops.strix_testing
    x = torch.arange(4.0, device="cuda")
    static_x = x.clone()
    ran = []
    ov = Override("strix_testing", "CUDA")
    ov.wrap("add_one", lambda orig, x: ran.append(1) or orig(x) + 100)

    def capture():
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            t.call_add_one(static_x)  # warm up
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = t.call_add_one(static_x)
        return g, out

    try:
        g, out = capture()
    finally:
        ov.undo()
    n = len(ran)
    static_x.copy_(x * 10)
    g.replay()
    torch.cuda.synchronize()
    # the override ran at capture only; the graph replays its kernels
    assert len(ran) == n and n >= 1
    assert torch.equal(out, (x * 10 + 1 + 100) * 2)
    static_x.copy_(x)
    g2, out2 = capture()
    static_x.copy_(x * 10)
    g2.replay()
    torch.cuda.synchronize()
    assert torch.equal(out2, (x * 10 + 1) * 2)  # recaptured after undo: built-in
