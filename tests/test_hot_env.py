# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only tests for bench/model/hot_candidates/strix_env.py:
- Every C++ `env::Var` in `csrc/dispatch/*.cpp` (excluding testing.cpp) is
  registered in `_KNOB_META` with matching group and explicit `live_safe` audit.
- Any Python module reading a registered knob from `os.environ` has a `py_reset`
  entry so Python and C++ caches cannot diverge after a live swap.
- Unaudited knobs are refused; `patch()` / `undo()` round-trip env, `dispatch_init`,
  `py_reset`, and `Override` cleanly; `--sweep` expands cleanly.
"""

from __future__ import annotations

import os
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model"))
sys.path.insert(0, str(ROOT / "bench" / "model" / "hot_candidates"))
import hot_ab_util as util  # noqa: E402
import strix_env  # noqa: E402

_CPP_VAR_RE = re.compile(
    r'env::Var<[^>]+>\s+\w+\s*\{\s*"([^"]+)"\s*,\s*"([^"]+)"',
    re.DOTALL,
)


def _discover_cpp_env_vars() -> dict[str, str]:
    """Scan `csrc/dispatch/*.cpp` (excluding testing.cpp) for every `env::Var`
    declaration -> {env_var_name: dispatch_group}."""
    found: dict[str, str] = {}
    for cpp in sorted((ROOT / "csrc" / "dispatch").glob("*.cpp")):
        if cpp.name == "testing.cpp":
            continue
        text = cpp.read_text(encoding="utf-8")
        for group, name in _CPP_VAR_RE.findall(text):
            found[name] = group
    return found


def test_all_dispatch_env_vars_registered_and_audited():
    cpp_vars = _discover_cpp_env_vars()
    assert cpp_vars, "expected env::Var declarations in csrc/dispatch/*.cpp"
    # Exact set equality — no hardcoded count.
    assert set(cpp_vars) == set(strix_env.CACHED_VARS)
    for name, group in cpp_vars.items():
        meta = strix_env._KNOB_META[name]
        assert meta["group"] == group, f"{name}: group {meta['group']!r} != C++ {group!r}"
        assert isinstance(meta.get("live_safe"), bool), f"{name}: missing live_safe audit mark"
        assert meta.get("op"), f"{name}: missing default guard op"
    for name, meta in strix_env._KNOB_META.items():
        assert isinstance(meta.get("live_safe"), bool), f"{name}: missing live_safe audit mark"
        note = meta.get("note", "")
        assert isinstance(note, str) and note.strip(), f"{name}: missing audit note"
        m = re.search(r"csrc/dispatch/[A-Za-z0-9_]+\.cpp", note)
        assert m and (ROOT / m.group(0)).is_file(), f"{name}: audit note must cite existing csrc/dispatch/*.cpp ({note!r})"
        if not meta["live_safe"]:
            assert meta.get("reason"), f"{name}: live_safe=False must explain reason"


def _enclosing_function_body(text: str, pos: int) -> str:
    """Return the C++ function body enclosing character offset `pos`."""
    # Walk backwards to find the opening '{' of the enclosing function (brace depth 0->1).
    depth = 0
    start = None
    for i in range(pos, -1, -1):
        ch = text[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            if depth == 0:
                start = i
                break
            depth -= 1
    if start is None:
        return ""
    # Walk forwards to the matching '}'.
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start : j + 1]
    return text[start:]


def test_per_call_live_safe_knobs_are_not_static_cached():
    """Every registered `cached=False, live_safe=True` knob must be read per call
    in csrc/dispatch/*.cpp and MUST NOT sit inside a function with a `static`
    cache variable (catches bugs like STRIX_FQ4_PREFILL in prefill_w4a16())."""
    cpp_files = {
        p.name: p.read_text(encoding="utf-8")
        for p in sorted((ROOT / "csrc" / "dispatch").glob("*.cpp"))
        if p.name != "testing.cpp"
    }
    read_pat = lambda var: re.compile(r'env::(?:raw|get_int|get_float)\(\s*"' + re.escape(var) + r'"')  # noqa: E731
    static_re = re.compile(r"\bstatic\b")

    for name, meta in strix_env._KNOB_META.items():
        if meta["cached"] or not meta["live_safe"]:
            continue
        sites = []
        for fname, text in cpp_files.items():
            for m in read_pat(name).finditer(text):
                body = _enclosing_function_body(text, m.start())
                sites.append((fname, body))
        assert sites, f"{name}: marked cached=False, live_safe=True but no env::raw/get_int/get_float read found in csrc/dispatch/*.cpp"
        for fname, body in sites:
            # Strip comments before checking for function-local static caching.
            code = re.sub(r"//[^\n]*", "", body)
            code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
            assert not static_re.search(code), (
                f"{name} ({fname}) is read inside a function containing `static`; "
                "cannot be marked cached=False, live_safe=True"
            )

    # Specifically verify STRIX_FQ4_PREFILL is marked live_safe=False and refused.
    assert strix_env._KNOB_META["STRIX_FQ4_PREFILL"]["live_safe"] is False
    with pytest.raises(ValueError, match="cannot be changed live.*function-local static"):
        strix_env._validate_knobs({"STRIX_FQ4_PREFILL": "w4a16"})


def test_python_side_env_copies_have_py_reset():
    """Every knob read via `os.environ` in `python/strix_vllm/` must declare a
    `py_reset` callback so C++ `dispatch_init` and Python caches stay in sync."""
    py_root = ROOT / "python" / "strix_vllm"
    py_texts = {
        p: p.read_text(encoding="utf-8")
        for p in sorted(py_root.rglob("*.py"))
    }
    env_read = re.compile(r"os\.environ(?:\.get)?\s*[\[\(]\s*['\"](STRIX_[A-Z0-9_]+)['\"]")
    readers: dict[str, list[str]] = {}
    for p, text in py_texts.items():
        for var in env_read.findall(text):
            if var in strix_env._KNOB_META:
                readers.setdefault(var, []).append(str(p.relative_to(ROOT)))
    assert "STRIX_DENSE_W8_STREAM_MIN" in readers
    for var, files in readers.items():
        assert callable(strix_env._KNOB_META[var].get("py_reset")), (
            f"{var} is read in Python ({files}) but has no py_reset in strix_env._KNOB_META"
        )


def test_unaudited_knob_refused(monkeypatch):
    with pytest.raises(ValueError, match="not an audited live-safe"):
        strix_env._validate_knobs({"STRIX_UNAUDITED_KNOB": "1"})

    monkeypatch.setitem(
        strix_env._KNOB_META,
        "STRIX_FAKE_LOADTIME",
        {"cached": False, "group": None, "op": "linear_fq4", "live_safe": False,
         "reason": "read at weight load"},
    )
    with pytest.raises(ValueError, match="cannot be changed live.*read at weight load"):
        strix_env._validate_knobs({"STRIX_FAKE_LOADTIME": "1"})


def test_parse_assignments_and_sweep():
    assert strix_env._parse_assignments(None, "STRIX_FQ4_SKINNY_MAX", 8) == {
        "STRIX_FQ4_SKINNY_MAX": "8"
    }
    assert strix_env._parse_assignments(None, "STRIX_FQ4_SKINNY_MAX", None) == {
        "STRIX_FQ4_SKINNY_MAX": None
    }
    assert strix_env._parse_assignments(
        "STRIX_FQ4_SKINNY_MAX=8;STRIX_FQ4_STREAM_MAX=", None, None
    ) == {"STRIX_FQ4_SKINNY_MAX": "8", "STRIX_FQ4_STREAM_MAX": None}
    with pytest.raises(ValueError, match="give var=NAME"):
        strix_env._parse_assignments(None, None, None)
    with pytest.raises(ValueError, match="val= requires var="):
        strix_env._parse_assignments(None, None, 8)

    cand = str(ROOT / "bench" / "model" / "hot_candidates" / "strix_env.py")
    arms = util.parse_sweep(f"{cand}:var=STRIX_FQ4_SKINNY_MAX,val=4|8|none")
    assert [a[0] for a in arms] == [
        "strix_env[var=STRIX_FQ4_SKINNY_MAX,val=4]",
        "strix_env[var=STRIX_FQ4_SKINNY_MAX,val=8]",
        "strix_env[var=STRIX_FQ4_SKINNY_MAX,val=none]",
    ]
    assert [a[2] for a in arms] == [
        {"var": "STRIX_FQ4_SKINNY_MAX", "val": 4},
        {"var": "STRIX_FQ4_SKINNY_MAX", "val": 8},
        {"var": "STRIX_FQ4_SKINNY_MAX", "val": None},
    ]


def test_patch_and_undo_refresh_cpp_and_python(monkeypatch):
    dispatch_calls: list[str] = []
    wrapped_ops: list[tuple[str, str]] = []
    undone_ops: list[tuple[str, str]] = []

    class _FakeOverride:
        def __init__(self, ns="strix", key="CUDA", optional=None):
            self.ns, self.key, self.ops = ns, key, []

        def has_kernel(self, op):
            return op == "dense_w8" and self.key == "CUDA"

        def wrap(self, op, fn, **kw):
            self.ops.append(op)
            wrapped_ops.append((self.key, op))

        def undo(self):
            for op in self.ops:
                undone_ops.append((self.key, op))
            self.ops.clear()

    fake_torch = types.ModuleType("torch")
    fake_torch.ops = types.SimpleNamespace(
        strix=types.SimpleNamespace(dispatch_init=lambda g="": (dispatch_calls.append(g), 1)[1])
    )
    fake_override_mod = types.ModuleType("_override")
    fake_override_mod.Override = _FakeOverride
    fake_dense_w8 = types.ModuleType("strix_vllm.dense_w8")
    fake_dense_w8._STREAM = {"on": True, "min": 99}

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "_override", fake_override_mod)
    monkeypatch.setitem(sys.modules, "strix_vllm.dense_w8", fake_dense_w8)
    monkeypatch.setenv("STRIX_DENSE_W8_STREAM_MIN", "12")
    monkeypatch.delenv("STRIX_MOE_BM64_ROWS", raising=False)

    undo = strix_env.patch(
        set="STRIX_DENSE_W8_STREAM_MIN=4;STRIX_MOE_BM64_ROWS=32"
    )
    assert os.environ["STRIX_DENSE_W8_STREAM_MIN"] == "4"
    assert os.environ["STRIX_MOE_BM64_ROWS"] == "32"
    assert dispatch_calls == ["dense_w8", "moe"]
    assert fake_dense_w8._STREAM["min"] is None
    assert wrapped_ops == [("CUDA", "dense_w8"), ("CompositeExplicitAutograd", "moe_rows_blocks")]

    # Simulate Python re-caching during the arm run, then undo.
    fake_dense_w8._STREAM["min"] = 4
    undo()
    assert os.environ["STRIX_DENSE_W8_STREAM_MIN"] == "12"
    assert "STRIX_MOE_BM64_ROWS" not in os.environ
    assert dispatch_calls == ["dense_w8", "moe", "dense_w8", "moe"]
    assert fake_dense_w8._STREAM["min"] is None
    assert undone_ops == [("CompositeExplicitAutograd", "moe_rows_blocks"), ("CUDA", "dense_w8")]


def test_dispatch_init_zero_touched_raises_and_rolls_back(monkeypatch):
    class _FakeOverride:
        def __init__(self, ns="strix", key="CUDA", optional=None):
            self.ops = []
            self.undone = False

        def has_kernel(self, op):
            return True

        def wrap(self, op, fn, **kw):
            self.ops.append(op)

        def undo(self):
            self.undone = True
            self.ops.clear()

    fake_torch = types.ModuleType("torch")
    fake_torch.ops = types.SimpleNamespace(
        strix=types.SimpleNamespace(dispatch_init=lambda g="": 0)
    )
    fake_override_mod = types.ModuleType("_override")
    fake_override_mod.Override = _FakeOverride
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "_override", fake_override_mod)
    monkeypatch.setenv("STRIX_FQ4_SKINNY_MAX", "5")

    with pytest.raises(RuntimeError, match="dispatch_init.*touched 0"):
        strix_env.patch(var="STRIX_FQ4_SKINNY_MAX", val=12)
    # Rolled back cleanly on failure.
    assert os.environ["STRIX_FQ4_SKINNY_MAX"] == "5"
