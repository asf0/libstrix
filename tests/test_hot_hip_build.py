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


# -- plan(), op inference, lookup -----------------------------------------------


def test_plan_tag_is_the_old_tag():
    """plan() computes the tag as main() always did: libraries built before
    keep their name (and are found by a lookup without a compiler)."""
    src = hb.find_source(DECODE)
    spec = hb.plan(DECODE)
    headers = hb.local_includes(src, [src.parent, hb.CSRC])
    assert spec.tag == hb.build_tag(DECODE, src, headers, [], hb.HIP_FLAGS + ["gfx1151"],
                                    hb.op_schema(TORCH_OPS, DECODE))
    assert spec.namespace == f"strix_hot_{spec.tag}"
    assert spec.library("/o") == Path(f"/o/{DECODE}_{spec.tag}.so")
    assert hb.plan(DECODE, defines=["A=1"]).tag != spec.tag


def test_op_names_and_infer_op(tmp_path):
    names = hb.op_names(TORCH_OPS)
    assert DECODE in names and set(IMPL_OPS) <= set(names)
    src = hb.find_source(DECODE)
    assert hb.infer_op(src) == DECODE  # the one op the file defines
    named = tmp_path / f"{DECODE}.hip"
    named.write_text("// nothing\n")
    assert hb.infer_op(named) == DECODE  # the stem
    other = tmp_path / "x.hip"
    other.write_text("// nothing\n")
    with pytest.raises(ValueError, match="give op=<name>"):
        hb.infer_op(other)


def test_spec_command_and_existing(tmp_path):
    copy = tmp_path / "k.hip"
    copy.write_text(hb.find_source(DECODE).read_text())
    spec = hb.plan(DECODE, copy, (), ["A=1", "B"])
    assert spec.command(tmp_path) == (f"python bench/model/hot_hip_build.py --op {DECODE} "
                                      "--src k.hip -D A=1 -D B")
    assert hb.existing(spec, tmp_path) is None
    lib = spec.library(tmp_path)
    lib.write_bytes(b"")
    assert hb.existing(spec, tmp_path) is None  # no .json next to it
    lib.with_suffix(".so.json").write_text("{}")
    assert hb.existing(spec, tmp_path) == lib
    # built before: no toolchain needed
    assert hb.build(spec, tmp_path)["built"] is False


def test_toolchain_errors(monkeypatch, tmp_path):
    monkeypatch.delenv("ROCM_PATH", raising=False)
    with pytest.raises(hb.ToolchainError, match="ROCM_PATH unset") as e:
        hb.toolchain()
    assert "rocm-10.0.sh" in str(e.value) and "_C.so" in str(e.value)
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    with pytest.raises(hb.ToolchainError, match="no clang"):
        hb.toolchain()


# -- precompiled headers ----------------------------------------------------------


@pytest.mark.parametrize("text,ok", [
    ("// c\n/* b\n */\n#pragma once\n#include <cstdint>\n#include <torch/all.h>\n", True),
    ("#include <ATen/hip/HIPContext.h>\n#define X 1\n", True),
    ("#define X 1\n#include <torch/all.h>\n", False),
    ('#include "mine.h"\n#include <torch/all.h>\n', False),
    ("#if 1\n#include <torch/all.h>\n#endif\n", False),
    ("#include <cstdint>\nint f();\n", False),
])
def test_pch_eligible(tmp_path, text, ok):
    f = tmp_path / "k.hip"
    f.write_text(text)
    assert hb.pch_eligible(f)[0] is ok


def test_every_shipped_source_takes_the_pch():
    srcs = {hb.find_source(op) for op in IMPL_OPS}
    assert all(hb.pch_eligible(s)[0] for s in srcs), [s for s in srcs if not hb.pch_eligible(s)[0]]


def test_with_pch_injects_by_side():
    jobs = [["clang", "-cc1", "-fcuda-is-device", "/o/u.hip", "-o", "d.o"],
            ["lld", "d.o"],
            ["clang", "-cc1", "/o/u.hip", "-o", "h.o"],
            ["clang", "-cc1", "/o/e.hip", "-o", "e.o"]]
    out, n = hb.with_pch(jobs, {"host": "/p/host.pch", "device": "/p/device.pch"},
                         {"/o/u.hip": True, "/o/e.hip": False})
    assert n == 2
    assert out[0][-2:] == ["-include-pch", "/p/device.pch"]
    assert out[1] == jobs[1] and out[3] == jobs[3]
    assert out[2][-2:] == ["-include-pch", "/p/host.pch"]


def test_parse_deps():
    text = "x.o: /a/b.h \\\n  /c/d\\ e.h /f.h\n"
    assert hb.parse_deps(text) == ["/a/b.h", "/c/d e.h", "/f.h"]


FAKE_CLANG = r'''#!{python}
import json, os, sys
a = sys.argv[1:]
if os.environ.get("FAKE_LOG"):
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps(a) + "\n")
def opt(name):
    return a[a.index(name) + 1] if name in a else None
if a == ["--version"]:
    print("fake clang 1.0"); sys.exit(0)
if "-###" in a:
    me, out = sys.argv[0], opt("-o")
    for s in [x for x in a if x.endswith(".hip")]:
        for dev in (True, False):
            job = [me, "-cc1"] + (["-fcuda-is-device"] if dev else []) + [s, "-o", s + ".o"]
            print(" " + " ".join(json.dumps(x) for x in job), file=sys.stderr)
    print(" " + " ".join(json.dumps(x) for x in [me, "--link", "-o", out]), file=sys.stderr)
    sys.exit(0)
if a[0] == "-cc1":
    if "-include-pch" in a and os.environ.get("FAKE_PCH_FAIL"):
        print("fatal error: PCH file built by another compiler", file=sys.stderr); sys.exit(1)
    if os.environ.get("FAKE_SRC_FAIL"):
        print("k.hip:1:1: error: expected ';'", file=sys.stderr); sys.exit(1)
    sys.exit(0)
if "-emit-pch" in a:
    i = next(k for k in range(1, len(a)) if a[k] == "-o" and a[k - 1] == "-Xclang")
    open(a[i + 2], "w").write("pch")
    if "-MF" in a:
        open(opt("-MF"), "w").write("p.o: " + " ".join(os.environ["FAKE_DEPS"].split(":")) + "\n")
    sys.exit(0)
open(opt("-o"), "w").write("lib")
'''


def _fake_toolchain(tmp_path, monkeypatch):
    rocm = tmp_path / "rocm"
    clang = rocm / "lib/llvm/bin/clang++"
    clang.parent.mkdir(parents=True)
    clang.write_text(FAKE_CLANG.replace("{python}", sys.executable))
    clang.chmod(0o755)
    dep = tmp_path / "dep.h"
    dep.write_text("#define FOO_MACRO 1\nint torch_thing;\n")
    log = tmp_path / "clang.log"
    monkeypatch.setenv("ROCM_PATH", str(rocm))
    monkeypatch.setenv("FAKE_DEPS", str(dep))
    monkeypatch.setenv("FAKE_LOG", str(log))
    for k in ("FAKE_PCH_FAIL", "FAKE_SRC_FAIL"):
        monkeypatch.delenv(k, raising=False)
    return str(clang), dep, log


def test_ensure_pch_cache(tmp_path, monkeypatch):
    clang, dep, _ = _fake_toolchain(tmp_path, monkeypatch)
    torch_dir = tmp_path / "torch"
    torch_dir.mkdir()
    seen = []
    p = hb.ensure_pch(clang, torch_dir, "gfx1151", tmp_path / "pch", seen.append)
    assert p["state"] == "built" and p["host"].read_text() == "pch" and p["device"].is_file()
    assert {"FOO_MACRO", "torch_thing"} <= p["idents"]
    assert hb.ensure_pch(clang, torch_dir, "gfx1151", tmp_path / "pch")["state"] == "warm"
    import os

    st = dep.stat()
    os.utime(dep, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))  # a header changed
    assert hb.ensure_pch(clang, torch_dir, "gfx1151", tmp_path / "pch")["state"] == "rebuilt"
    # another arch or toolchain version: another key
    assert hb.pch_key(clang, torch_dir, "gfx1151", "v1") != hb.pch_key(clang, torch_dir,
                                                                        "gfx1100", "v1")
    assert hb.pch_key(clang, torch_dir, "gfx1151", "v1") != hb.pch_key(clang, torch_dir,
                                                                        "gfx1151", "v2")
    before = hb.pch_key(clang, torch_dir, "gfx1151", "v1")
    (torch_dir / "version.py").write_text("__version__ = '9'\n")  # another torch
    assert hb.pch_key(clang, torch_dir, "gfx1151", "v1") != before


def test_build_with_pch_and_fallbacks(tmp_path, monkeypatch):
    _, dep, log = _fake_toolchain(tmp_path, monkeypatch)
    copy = tmp_path / "k.hip"
    copy.write_text(hb.find_source(DECODE).read_text())
    out, pch = tmp_path / "out", tmp_path / "pch"
    spec = hb.plan(DECODE, copy)
    res = hb.build(spec, out, pch_dir=pch, log=lambda s: None)
    assert res["built"] and res["pch"] == "built" and res["lib"].read_text() == "lib"
    cc1 = [json.loads(line) for line in log.read_text().splitlines()
           if json.loads(line)[:1] == ["-cc1"]]
    assert len(cc1) == 2
    for job in cc1:
        side = "device" if "-fcuda-is-device" in job else "host"
        assert job[-2] == "-include-pch" and job[-1].endswith(f"/{side}.pch")
    meta = json.loads(res["lib"].with_suffix(".so.json").read_text())
    assert meta["pch"] == "built" and meta["namespace"] == spec.namespace
    assert hb.build(spec, out, pch_dir=pch, force=True, log=lambda s: None)["pch"] == "warm"
    # a -D the PCH headers mention: compiled without the PCH
    res = hb.build(hb.plan(DECODE, copy, defines=["FOO_MACRO=2"]), out, pch_dir=pch,
                   log=lambda s: None)
    assert res["pch"].startswith("off: -D FOO_MACRO") and res["lib"].is_file()
    # the PCH refused at compile time: the plain compile
    monkeypatch.setenv("FAKE_PCH_FAIL", "1")
    res = hb.build(spec, out, pch_dir=pch, force=True, log=lambda s: None)
    assert res["pch"].startswith("fallback") and res["lib"].read_text() == "lib"
    monkeypatch.delenv("FAKE_PCH_FAIL")
    # an error in the source is the source's: no second compile
    monkeypatch.setenv("FAKE_SRC_FAIL", "1")
    n = len(log.read_text().splitlines())
    with pytest.raises(hb.BuildError):
        hb.build(spec, out, pch_dir=pch, force=True, log=lambda s: None)
    assert not any("-###" not in json.loads(line) and json.loads(line)[:1] != ["-cc1"]
                   and "--version" not in json.loads(line)
                   for line in log.read_text().splitlines()[n:])
    assert not list(out.glob("*.tmp*"))
    # --no-pch
    monkeypatch.delenv("FAKE_SRC_FAIL")
    assert hb.build(spec, out, pch=False, force=True, log=lambda s: None)["pch"] == "off"


def test_prune_pch_keeps_the_recent(tmp_path):
    import os

    for i, name in enumerate(("old", "mid", "new", "cur")):
        d = tmp_path / name
        d.mkdir()
        (d / "ok.json").write_text("{}")
        os.utime(d / "ok.json", (1000 + i, 1000 + i))
        (tmp_path / f"{name}.lock").write_text("")
    os.utime(tmp_path / "cur" / "ok.json", (1, 1))  # the current one stays, whatever its age
    gone = hb.prune_pch(tmp_path, "cur", keep=2)
    assert sorted(p.name for p in gone) == ["mid", "old"]
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_dir()) == ["cur", "new"]
    assert not (tmp_path / "old.lock").exists() and (tmp_path / "cur.lock").exists()
