# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only: bench/model/hot_hip_build.py (schema and source lookup, build
tags, the generated translation unit) and hot_candidates/_hip.py's
redirection of torch.ops.strix.<op> (against a fake torch)."""

import json
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model"))
import hot_hip_build as hb  # noqa: E402

TORCH_OPS = (ROOT / "csrc" / "torch_ops.cpp").read_text()
IMPL_OPS = re.findall(r'm\.impl\("(\w+)"', TORCH_OPS)
DECODE = "inkling_rel_attn_decode"


@pytest.mark.parametrize("op", IMPL_OPS)
def test_every_op_has_schema_and_one_source(op):
    assert hb.op_schema(TORCH_OPS, op).startswith(op + "(")
    src = hb.find_source(op)
    assert src.suffix == ".hip" and src.is_relative_to(hb.CSRC)
    hb.local_includes(src, [src.parent, hb.CSRC])  # every quoted include resolves


def test_decode_schema_and_includes():
    schema = hb.op_schema(TORCH_OPS, DECODE)
    assert schema.endswith("int window_left=-1, int q_rows=1) -> ()")
    src = hb.find_source(DECODE)
    assert src.name == "inkling_rel_attn_decode_bf16.hip"
    assert [p.name for p in hb.local_includes(src, [src.parent, hb.CSRC])] == [
        "inkling_kv.h", "strix_common.h"]


def test_unknown_op():
    with pytest.raises(ValueError):
        hb.op_schema(TORCH_OPS, "no_such_op")
    with pytest.raises(ValueError):
        hb.find_source("no_such_op")


def test_copy_elsewhere_resolves_includes(tmp_path):
    src = hb.find_source(DECODE)
    copy = tmp_path / "x.hip"
    copy.write_text(src.read_text())
    assert [p.name for p in hb.local_includes(copy, [src.parent, hb.CSRC])] == [
        "inkling_kv.h", "strix_common.h"]
    with pytest.raises(FileNotFoundError):
        hb.local_includes(copy, [hb.CSRC])  # "inkling_kv.h" lives in csrc/attn


def test_tag_follows_content(tmp_path):
    src, hdr = tmp_path / "k.hip", tmp_path / "k.h"
    src.write_text('#include "k.h"\n')
    hdr.write_text("// a\n")
    tag = lambda d=(): hb.build_tag("op", src, [hdr], list(d), ["-O3"], "op() -> ()")  # noqa: E731
    t0 = tag()
    assert t0 == tag() and re.fullmatch(r"[0-9a-f]{12}", t0)
    assert tag(["X=1"]) not in (t0, tag(["X=2"]))
    hdr.write_text("// b\n")
    assert tag() != t0


def test_wrapper_registers_the_op():
    schema = hb.op_schema(TORCH_OPS, DECODE)
    text = hb.wrapper("strix_hot_abc", DECODE, schema, Path("/x/k.hip"))
    assert '#include "/x/k.hip"' in text
    assert f"TORCH_LIBRARY(strix_hot_abc, m) {{ m.def({json.dumps(schema)}); }}" in text
    assert f'm.impl("{DECODE}", &strix::{DECODE})' in text


def test_compile_cmd_hides_symbols():
    cmd = hb.compile_cmd("clang++", Path("/t"), [Path("/o/u.hip")], Path("/o/u.so"), ["A=1"],
                         "gfx1151", [Path("/c")])
    for flag in ("-fvisibility=hidden", "-Wl,-Bsymbolic", "-Wl,--no-undefined", "--offload-arch=gfx1151", "-DA=1",
                 "-I/c", "-shared", "-ltorch_hip"):
        assert flag in cmd


# -- _hip.make_patch -----------------------------------------------------------


class _Packet:
    def __init__(self, qualname, sig):
        self.default = types.SimpleNamespace(_schema=f"{qualname}{sig}")
        self.calls = 0

    def __call__(self, *a):
        self.calls += 1


def _fake_torch(monkeypatch, side_sig):
    sig = "(Tensor(a!) out, int q_rows=1) -> ()"
    builtin = _Packet(f"strix::{DECODE}", sig)
    side = _Packet(f"strix_hot_t::{DECODE}", side_sig)
    loaded = []
    torch = types.ModuleType("torch")
    torch.ops = types.SimpleNamespace(
        strix=types.SimpleNamespace(**{DECODE: builtin}),
        strix_hot_t=types.SimpleNamespace(**{DECODE: side}),
        load_library=loaded.append,
    )
    torch.accelerator = types.SimpleNamespace(synchronize=lambda: None)
    torch.cuda = types.SimpleNamespace(mem_get_info=lambda: (1 << 30, 2 << 30))
    counted_names = []

    def counted(fn, name=None):
        counted_names.append(name)
        return fn

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "hot_swap_ext", types.SimpleNamespace(counted=counted))
    return torch, builtin, side, loaded, counted_names


def _hip_module(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench" / "model" / "hot_candidates"))
    import importlib

    import _hip

    importlib.reload(_hip)  # fresh LOADED
    return _hip


def _lib(tmp_path):
    lib = tmp_path / "x.so"
    lib.write_bytes(b"")
    (tmp_path / "x.so.json").write_text(json.dumps({"namespace": "strix_hot_t", "op": DECODE}))
    return str(lib)


def test_hip_patch_redirects_and_undoes(monkeypatch, tmp_path):
    torch, builtin, side, loaded, names = _fake_torch(
        monkeypatch, "(Tensor(a!) out, int q_rows=1) -> ()")
    _hip = _hip_module(monkeypatch)
    lib = _lib(tmp_path)
    undo = _hip.make_patch(lib)()
    getattr(torch.ops.strix, DECODE)("out")
    assert side.calls == 1 and builtin.calls == 0
    assert names == [f"strix_hot_t::{DECODE}"]
    undo()
    assert getattr(torch.ops.strix, DECODE) is builtin
    _hip.make_patch(lib)()()  # same library again: not loaded twice
    assert loaded == [lib] and list(_hip.LOADED) == [lib]


def test_hip_patch_refuses_other_signature(monkeypatch, tmp_path):
    torch, builtin, *_ = _fake_torch(monkeypatch, "(Tensor(a!) out, int q_rows=3) -> ()")
    _hip = _hip_module(monkeypatch)
    with pytest.raises(TypeError, match="does not match"):
        _hip.make_patch(_lib(tmp_path))()
    assert getattr(torch.ops.strix, DECODE) is builtin
