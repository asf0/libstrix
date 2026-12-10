# SPDX-License-Identifier: GPL-3.0-only
"""The hot-A/B no-op guard (bench/model/hot_swap_ext.py,
hot_ab_util.reach_problems, hot_candidates/_override.py), on CPU with the
real torch and the C++ test ops of _C.so (strix_testing: call_add_one calls
add_one through the dispatcher, as the C++ dispatch layer calls kernels):

- a candidate that rebinds a Python name of an op whose only caller is C++
  is accepted at swap but flagged as not reached; the same change as a
  dispatcher Override is reached;
- an uncounted rebinding and a dead plugin constant are refused at swap,
  and undone;
- REACH_OPTIONAL and optional targets;
- Override counts its kernels, checks its undo, and the harness undoes what
  a candidate left;
- a persistent engine (strix_swap / strix_restore, as hot_ab.py --serve)
  gets the built-in kernel back after an Override candidate, with a
  recapture each time.
"""

import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "bench" / "model"
CAND = MODEL / "hot_candidates"
for p in (str(MODEL), str(CAND)):
    if p not in sys.path:
        sys.path.insert(0, p)

import hot_ab_util as util  # noqa: E402


def _testing_ops():
    try:
        import strix  # noqa: F401  (loads _C.so)

        t = torch.ops.strix_testing
        t.call_add_one  # noqa: B018
        return t
    except (ImportError, OSError, RuntimeError, AttributeError):
        return None


needs_testing = pytest.mark.skipif(_testing_ops() is None,
                                   reason="_C.so without strix_testing")

PLUGIN = "strix_vllm._hot_guard_test"


@pytest.fixture
def ext(monkeypatch):
    """The real hot_swap_ext (fresh module state) as `hot_swap_ext`."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("hot_swap_ext", MODEL / "hot_swap_ext.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "hot_swap_ext", mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def plugin(monkeypatch):
    """A plugin module (scanned like strix_vllm.*) holding a Python alias of
    strix_testing::add_one, a constant nothing reads and one a function reads."""
    m = types.ModuleType(PLUGIN)
    m.__file__ = str(ROOT / "python" / "strix_vllm" / "_hot_guard_test.py")
    exec(textwrap.dedent("""
        import torch
        _DEAD_ROWS = 8          # read by no function (as a constant moved to C++)
        _LIVE_ROWS = 8

        def live_rows():
            return _LIVE_ROWS
    """), m.__dict__)
    t = _testing_ops()
    if t is not None:
        m.add_one = t.add_one
    monkeypatch.setitem(sys.modules, PLUGIN, m)
    return m


def _cand(tmp_path, name, body, header=""):
    p = tmp_path / f"{name}.py"
    p.write_text(f'"""test candidate"""\nimport sys\nsys.path.insert(0, {str(CAND)!r})\n'
                 + header + "def patch():\n" + textwrap.indent(textwrap.dedent(body), "    "))
    return str(p)


SETATTR = """
from hot_swap_ext import counted
p = sys.modules[{plugin!r}]
orig = p.add_one
p.add_one = counted(lambda x: orig(x) + 100, name="plugin.add_one")
def undo():
    p.add_one = orig
return undo
""".format(plugin=PLUGIN)

OVERRIDE = """
from _override import Override
ov = Override("strix_testing", "CPU")
ov.replace("add_one", lambda x: x + 100)
return ov.undo
"""


# -- reach_problems (no torch needed) ----------------------------------------------------


def _c(name, total, **kw):
    return {"name": name, "total": total, "capture": 0, "compiling": 0, **kw}


def test_reach_problems_rules():
    assert util.reach_problems([_c("a", 3), _c("b", 1)]) == []
    assert "counts nothing" in util.reach_problems([])[0]
    p = util.reach_problems([_c("a", 0), _c("b", 0)])
    assert len(p) == 1 and "none of its patched targets ran (a, b)" in p[0]
    p = util.reach_problems([_c("a", 2), _c("b", 0)])
    assert len(p) == 1 and p[0].startswith("b never ran")
    # optional on the counter, by name in REACH_OPTIONAL, or every target
    assert util.reach_problems([_c("a", 2), _c("b", 0, optional="why")]) == []
    assert util.reach_problems([_c("a", 2), _c("b", 0)], {"b": "why"}) == []
    assert util.reach_problems([_c("a", 2), _c("b", 0)], {"*": "why"}) == []
    # ... but something must run
    assert util.reach_problems([_c("a", 0, optional="why")], {"*": "why"})


# -- the C++-only caller ---------------------------------------------------------------


@needs_testing
def test_setattr_target_called_only_from_cpp_is_flagged(ext, plugin, tmp_path):
    t = torch.ops.strix_testing
    x = torch.arange(4.0)
    w = ext.StrixHotSwap()
    w._strix_patch(_cand(tmp_path, "py_alias", SETATTR))
    st = w._strix_guard_state()
    assert st["patched"] == [{"target": f"{PLUGIN}.add_one", "kind": "counted"}]
    # The workload reaches add_one only through C++ (call_add_one's OpHandle):
    # the rebound Python name never runs and the output is the baseline's.
    assert torch.equal(t.call_add_one(x), (x + 1) * 2)
    problems = util.reach_problems(ext._counters(), st["reach_optional"])
    assert problems and "plugin.add_one" in problems[0]
    w._strix_undo()
    assert plugin.add_one is t.add_one


@needs_testing
def test_override_candidate_reaches_cpp_caller(ext, plugin, tmp_path):
    t = torch.ops.strix_testing
    x = torch.arange(4.0)
    before = torch._C._dispatch_dump("strix_testing::add_one")
    w = ext.StrixHotSwap()
    w._strix_patch(_cand(tmp_path, "ov", OVERRIDE))
    assert w._strix_guard_state()["overrides"] == ["strix_testing::add_one@CPU"]
    assert torch.equal(t.call_add_one(x), (x + 100) * 2)
    counters = ext._counters()
    assert counters == [{"name": "strix_testing::add_one", "total": 1, "capture": 0,
                         "compiling": 0}]
    assert util.reach_problems(counters, w._strix_st()["reach_optional"]) == []
    w._strix_undo()
    assert torch.equal(t.call_add_one(x), (x + 1) * 2)
    assert torch._C._dispatch_dump("strix_testing::add_one") == before
    assert ext._OVERRIDES == [] and w._strix_st()["leftover"] == []


# -- refusals at swap --------------------------------------------------------------------


@needs_testing
def test_uncounted_rebinding_is_refused_and_undone(ext, plugin, tmp_path):
    orig = plugin.add_one
    w = ext.StrixHotSwap()
    body = SETATTR.replace('counted(lambda x: orig(x) + 100, name="plugin.add_one")',
                           "lambda x: orig(x) + 100")
    with pytest.raises(RuntimeError, match=r"_hot_guard_test\.add_one was replaced by an "
                                           r"uncounted function"):
        w._strix_patch(_cand(tmp_path, "uncounted", body))
    assert plugin.add_one is orig and w._strix_st()["candidate"] == "baseline"
    # The same, opted out with a reason.
    path = _cand(tmp_path, "uncounted_ok", body.replace("lambda x: orig(x) + 100",
                                                       "counted(lambda x: orig(x))\n"
                                                       "p.add_one = lambda x: orig(x) + 100"),
                 header=f"REACH_OPTIONAL = {{'{PLUGIN}.add_one': 'test'}}\n")
    w._strix_patch(path)
    assert w._strix_guard_state()["patched"][0]["kind"] == "callable"
    w._strix_undo()
    assert plugin.add_one is orig


def test_dead_plugin_constant_is_refused(ext, plugin, tmp_path):
    body = """
    from hot_swap_ext import counted
    p = sys.modules[{plugin!r}]
    old = p.{name}
    p.{name} = 16
    p.live_rows = counted(p.live_rows, name="live_rows")
    f = p.live_rows
    def undo():
        p.{name} = old
        p.live_rows = f.__wrapped__
    return undo
    """
    w = ext.StrixHotSwap()
    with pytest.raises(RuntimeError, match=r"_DEAD_ROWS was changed, but no plugin function "
                                           r"reads that name"):
        w._strix_patch(_cand(tmp_path, "dead", body.format(plugin=PLUGIN, name="_DEAD_ROWS")))
    assert plugin._DEAD_ROWS == 8 and getattr(plugin.live_rows, "strix_counter", None) is None
    w._strix_patch(_cand(tmp_path, "live", body.format(plugin=PLUGIN, name="_LIVE_ROWS")))
    assert plugin.live_rows() == 16
    assert {"target": f"{PLUGIN}._LIVE_ROWS", "kind": "constant"} in \
        w._strix_guard_state()["patched"]
    w._strix_undo()
    assert plugin._LIVE_ROWS == 8 and plugin.live_rows() == 8
    w._strix_patch(_cand(tmp_path, "dead_ok", body.format(plugin=PLUGIN, name="_DEAD_ROWS"),
                         header="REACH_OPTIONAL = 'test: every target optional'\n"))
    w._strix_undo()


def test_reach_optional_validated(ext, tmp_path):
    w = ext.StrixHotSwap()
    with pytest.raises(TypeError, match="REACH_OPTIONAL must be"):
        w._strix_patch(_cand(tmp_path, "bad", "return lambda: None\n",
                             header="REACH_OPTIONAL = {'x': ''}\n"))


def test_lazy_caches_and_imports_are_not_patches(ext, plugin, tmp_path):
    plugin._CACHE = None
    body = f"""
    from hot_swap_ext import counted
    p = sys.modules[{PLUGIN!r}]
    p._CACHE = object()       # a lazy cache filled while patch() runs
    p.fresh = lambda: None    # a new attribute
    f = counted(lambda: None, name="t")
    return lambda: None
    """
    w = ext.StrixHotSwap()
    w._strix_patch(_cand(tmp_path, "lazy", body))
    assert w._strix_guard_state()["patched"] == []
    w._strix_undo()


# -- Override ----------------------------------------------------------------------------


@needs_testing
def test_override_counts_with_optional(ext):
    from _override import Override

    t = torch.ops.strix_testing
    ov = Override("strix_testing", "CPU", optional="test")
    ov.wrap("add_one", lambda orig, x: orig(x))
    try:
        t.call_add_one(torch.ones(1))
        assert ext._counters() == [{"name": "strix_testing::add_one", "total": 1,
                                    "capture": 0, "compiling": 0, "optional": "test"}]
        assert ext._OVERRIDES == [ov]
    finally:
        ov.undo()
    assert ext._OVERRIDES == []
    ov2 = Override("strix_testing", "CPU")
    ov2.replace("add_one", lambda x: x, count=False)
    ov2.undo()
    assert len(ext._counters()) == 1


@needs_testing
def test_override_undo_out_of_order_raises(ext):
    from _override import Override

    outer, inner = Override("strix_testing", "CPU"), Override("strix_testing", "CPU")
    outer.wrap("add_one", lambda orig, x: orig(x) + 10)
    inner.wrap("add_one", lambda orig, x: orig(x) * 10)
    with pytest.raises(RuntimeError, match="not back to its kernel"):
        outer.undo()
    with pytest.raises(RuntimeError, match="not back to its kernel"):
        inner.undo()  # its "before" was the outer wrapper, gone now
    assert torch.equal(torch.ops.strix_testing.call_add_one(torch.zeros(1)), torch.full((1,), 2.0))


@needs_testing
def test_harness_restores_what_undo_left(ext, plugin, tmp_path, capsys):
    t = torch.ops.strix_testing
    body = f"""
    from _override import Override
    from hot_swap_ext import counted
    p = sys.modules[{PLUGIN!r}]
    p.add_one = counted(lambda x: x, name="plugin.add_one")
    Override("strix_testing", "CPU").replace("add_one", lambda x: x + 100)
    return lambda: None    # forgets both
    """
    orig = plugin.add_one
    w = ext.StrixHotSwap()
    w._strix_patch(_cand(tmp_path, "leaky", body))
    w._strix_undo()
    left = w._strix_st()["leftover"]
    assert left == [f"{PLUGIN}.add_one", "strix_testing::add_one@CPU"]
    assert plugin.add_one is orig and ext._OVERRIDES == []
    assert torch.equal(t.call_add_one(torch.zeros(1)), torch.full((1,), 2.0))
    assert "HOTAB WARNING undo of leaky left" in capsys.readouterr().out


# -- persistent engine: swap and restore an Override candidate -----------------------------


def _worker(ext, monkeypatch, descs=0):
    """StrixHotSwap over a stub engine; each recapture runs `on_capture`."""
    w = ext.StrixHotSwap()
    info = {"compiled": False, "compilation_mode": "0", "has_compiled_submodule": False,
            "compiled_call_impl": False, "num_capture_descs": descs,
            "cudagraph_mode": "FULL", "breakable": False}
    w._strix_compile_info = lambda: dict(info)
    w._strix_check_idle = lambda what: None
    monkeypatch.setattr(ext, "_gpu_mem", lambda: {"free": 0})
    captures: list = []

    def recapture(recompile):
        captures.append(w._strix_st()["candidate"])
        torch.ops.strix_testing.call_add_one(torch.zeros(1))  # the "captured" decode step
        return {"release_s": 0.0, "capture_s": 0.0, "graph_bytes": 0, "free_after_release": 0}

    w._strix_recapture = recapture
    return w, captures


@needs_testing
def test_serve_swap_restore_override_candidate(ext, plugin, tmp_path, monkeypatch):
    t = torch.ops.strix_testing
    dump = torch._C._dispatch_dump("strix_testing::add_one")
    w, captures = _worker(ext, monkeypatch)
    ov = _cand(tmp_path, "ov", OVERRIDE)
    for job in range(2):  # two jobs of one server
        res = w.strix_swap(ov)
        assert res["overrides"] == ["strix_testing::add_one@CPU"]
        assert res["counters"][0]["total"] == 1  # the recapture reached the override
        assert torch.equal(t.call_add_one(torch.zeros(1)), torch.full((1,), 200.0))
        res = w.strix_restore(purge_helpers=True)  # Session.reset after a job
        assert res["overrides"] == [] and res["leftover"] == [] and res["mode"] == "recapture"
        assert torch.equal(t.call_add_one(torch.zeros(1)), torch.full((1,), 2.0))
        assert torch._C._dispatch_dump("strix_testing::add_one") == dump
    # every swap and restore recaptured: the new graphs hold the right kernel
    assert captures == ["ov", "baseline"] * 2
    # One candidate straight after another: the first is undone first.
    w.strix_swap(ov)
    w.strix_swap(_cand(tmp_path, "py_alias", SETATTR))
    assert torch.equal(t.call_add_one(torch.zeros(1)), torch.full((1,), 2.0))
    assert ext._OVERRIDES == []
    w.strix_restore()
    assert plugin.add_one is t.add_one


@needs_testing
def test_serve_restore_undoes_a_leaked_override(ext, tmp_path, monkeypatch):
    t = torch.ops.strix_testing
    w, _ = _worker(ext, monkeypatch)
    leaky = _cand(tmp_path, "leaky", """
    from _override import Override
    Override("strix_testing", "CPU").replace("add_one", lambda x: x + 100)
    return lambda: None
    """)
    w.strix_swap(leaky)
    res = w.strix_restore(purge_helpers=True)
    assert res["leftover"] == ["strix_testing::add_one@CPU"]
    assert torch.equal(t.call_add_one(torch.zeros(1)), torch.full((1,), 2.0))


def test_counted_without_a_gpu(ext):
    """counted() on a host without a GPU: the capture query is not made."""
    f = ext.counted(lambda: 1, name="f")
    assert f() == 1 and ext._counters()[0]["total"] == 1


@pytest.mark.skipif(not hasattr(torch.ops.strix, "linear_w8a8"), reason="no linear_w8a8")
@pytest.mark.parametrize("mode", ["setattr", "override"])
def test_guard_negative_candidate_installs_and_undoes(ext, mode):
    """hot_candidates/guard_negative.py (the GPU self-check): what it patches,
    and its undo; the reach verdict itself needs the GPU run."""
    names = ["linear_w8a8", "w8a16_skinny_gemm"]
    dumps = {n: torch._C._dispatch_dump(f"strix::{n}") for n in names}
    orig = torch.ops.strix.w8a16_skinny_gemm
    w = ext.StrixHotSwap()
    w._strix_patch(str(CAND / "guard_negative.py"), {"mode": mode})
    st = w._strix_guard_state()
    if mode == "setattr":
        assert st["overrides"] == ["strix::linear_w8a8@CUDA"]
        assert st["patched"] == [{"target": "torch.ops.strix.w8a16_skinny_gemm",
                                  "kind": "counted"}]
    else:
        assert st["overrides"] == ["strix::linear_w8a8@CUDA", "strix::w8a16_skinny_gemm@CUDA"]
        assert st["patched"] == []
    w._strix_undo()
    assert torch.ops.strix.w8a16_skinny_gemm is orig and w._strix_st()["leftover"] == []
    assert {n: torch._C._dispatch_dump(f"strix::{n}") for n in names} == dumps
