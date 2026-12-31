# SPDX-License-Identifier: GPL-3.0-only
"""CPU-only: bench/model/hot_hip_build.py (schema and source lookup, build
tags, the generated translation unit) and hot_candidates/_hip.py's
dispatcher override of strix::<op> (against a fake torch whose ops consult
the kernels registered through torch.library.Library)."""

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


# (namespace, op, key) -> stack of Python kernels registered over the built-in.
_KERNELS: dict = {}


class _Packet:
    def __init__(self, qualname, sig):
        self.default = types.SimpleNamespace(_schema=f"{qualname}{sig}")
        self.qualname = qualname
        self.calls = 0

    def __call__(self, *a, **kw):
        ns, op = self.qualname.split("::")
        stack = _KERNELS.get((ns, op, "CUDA"))
        if stack:
            return stack[-1](*a, **kw)
        self.calls += 1


class _Library:
    """torch.library.Library(ns, "IMPL"): impl() stacks a kernel, _destroy()
    drops this library's."""

    def __init__(self, ns, kind):
        assert kind == "IMPL"
        self.ns, self.mine = ns, []

    def impl(self, op, fn, key, with_keyset=False):
        assert not with_keyset
        _KERNELS.setdefault((self.ns, op, key), []).append(fn)
        self.mine.append(((self.ns, op, key), fn))

    def _destroy(self):
        for k, fn in self.mine:
            _KERNELS[k].remove(fn)
        self.mine = []


def _fake_torch(monkeypatch, side_sig):
    sig = "(Tensor(a!) out, int q_rows=1) -> ()"
    builtin = _Packet(f"strix::{DECODE}", sig)
    side = _Packet(f"strix_hot_t::{DECODE}", side_sig)
    loaded = []
    _KERNELS.clear()
    torch = types.ModuleType("torch")
    torch.ops = types.SimpleNamespace(
        strix=types.SimpleNamespace(**{DECODE: builtin}),
        strix_hot_t=types.SimpleNamespace(**{DECODE: side}),
        load_library=loaded.append,
    )
    torch.library = types.SimpleNamespace(Library=_Library)
    torch.accelerator = types.SimpleNamespace(synchronize=lambda: None)
    torch.cuda = types.SimpleNamespace(mem_get_info=lambda: (1 << 30, 2 << 30))
    counted_names = []

    def counted(fn, name=None, optional=None):
        counted_names.append(name)
        fn.strix_counter = name  # as the real one marks its wrappers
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
    # at the dispatcher, not by attribute: the namespace object is untouched
    assert getattr(torch.ops.strix, DECODE) is builtin
    assert len(_KERNELS[("strix", DECODE, "CUDA")]) == 1
    undo()
    getattr(torch.ops.strix, DECODE)("out")
    assert builtin.calls == 1 and side.calls == 1
    assert _KERNELS[("strix", DECODE, "CUDA")] == []
    _hip.make_patch(lib)()()  # same library again: not loaded twice
    assert loaded == [lib] and list(_hip.LOADED) == [lib]


def test_hip_patch_refuses_other_signature(monkeypatch, tmp_path):
    torch, builtin, *_ = _fake_torch(monkeypatch, "(Tensor(a!) out, int q_rows=3) -> ()")
    _hip = _hip_module(monkeypatch)
    with pytest.raises(TypeError, match="does not match"):
        _hip.make_patch(_lib(tmp_path))()
    assert getattr(torch.ops.strix, DECODE) is builtin and not _KERNELS


SIG = "(Tensor(a!) out, int q_rows=1) -> ()"


def _lib_at(d: Path, data: bytes = b"lib", **meta) -> str:
    d.mkdir(parents=True, exist_ok=True)
    lib = d / "x.so"
    lib.write_bytes(data)
    rec = {"namespace": "strix_hot_t", "op": DECODE, "schema": DECODE + SIG, "defines": [],
           "arch": "gfx1151", "pch": "built", **meta}
    (d / "x.so.json").write_text(json.dumps(rec))
    return str(lib.resolve())


def _reuse_lines(out: str) -> list[dict]:
    return [json.loads(line.removeprefix("HOTHIP reuse "))
            for line in out.splitlines() if line.startswith("HOTHIP reuse ")]


def test_hip_namespace_registry_survives_the_purge(monkeypatch, tmp_path, capsys):
    """The record of loaded namespaces lives on hot_swap_ext: a fresh _hip
    (the purge after a job) reuses the library instead of loading it again."""
    *_, loaded, _ = _fake_torch(monkeypatch, SIG)
    _hip = _hip_module(monkeypatch)
    lib = _lib_at(tmp_path / "a")
    _hip.make_patch(lib)()()
    _hip = _hip_module(monkeypatch)  # reloaded: LOADED is empty again
    assert _hip.LOADED == {}
    _hip.make_patch(lib)()()
    assert loaded == [lib]
    out = capsys.readouterr().out
    assert out.count("HOTHIP load ") == 1
    assert _reuse_lines(out) == [{"lib": "x.so", "namespace": "strix_hot_t", "loaded_from": lib,
                                  "match": "same file"}]
    reg = sys.modules["hot_swap_ext"].HOT_HIP_LIBS
    assert list(reg) == ["strix_hot_t"] and reg["strix_hot_t"]["path"] == lib


def test_hip_same_namespace_other_file(monkeypatch, tmp_path, capsys):
    """Another file of a loaded namespace: identical bytes or the same build
    record (precompiled headers aside) reuse the loaded op; another build
    record is refused with both paths named, nothing loaded or patched."""
    torch, builtin, side, loaded, _ = _fake_torch(monkeypatch, SIG)
    _hip = _hip_module(monkeypatch)
    a = _lib_at(tmp_path / "a")
    _hip.make_patch(a)()()
    copy = _lib_at(tmp_path / "copy")  # same bytes elsewhere
    nopch = _lib_at(tmp_path / "nopch", b"lib, other cuid", pch="off")
    for lib in (copy, nopch):
        undo = _hip.make_patch(lib)()
        getattr(torch.ops.strix, DECODE)("out")
        undo()
    assert loaded == [a] and side.calls == 2
    assert [r["match"] for r in _reuse_lines(capsys.readouterr().out)] == [
        "identical bytes", "same build, other bytes (precompiled headers: off here, built loaded)"]
    other = _lib_at(tmp_path / "other", b"lib, another build", defines=["X=1"])
    with pytest.raises(_hip.SideLibraryConflict) as e:
        _hip.make_patch(other)()
    msg = str(e.value)
    assert other in msg and a in msg and "differ in defines" in msg and "abort" in msg
    assert loaded == [a] and getattr(torch.ops.strix, DECODE) is builtin
    assert not _KERNELS.get(("strix", DECODE, "CUDA"))
    assert other not in _hip.LOADED
    assert sys.modules["hot_swap_ext"].HOT_HIP_LIBS["strix_hot_t"]["path"] == a


def test_hip_namespace_registered_in_torch(monkeypatch, tmp_path, capsys):
    """A namespace torch already has (a library loaded outside this loader):
    not loaded again, the registered op is used."""
    torch, _, _, loaded, _ = _fake_torch(monkeypatch, SIG)
    asked = []

    def find(name, overload):
        asked.append(name)
        if name != f"strix_hot_t::{DECODE}":
            raise RuntimeError(f"Could not find schema for {name}.")

    torch._C = types.SimpleNamespace(_dispatch_find_schema_or_throw=find)
    _hip = _hip_module(monkeypatch)
    _hip.make_patch(_lib_at(tmp_path / "a"))()()
    assert loaded == [] and asked == [f"strix_hot_t::{DECODE}"]
    assert _reuse_lines(capsys.readouterr().out)[0]["match"] == (
        "registered before by a library this loader did not load")


# A side library's registration without HIP: one op on the CPU key, built
# with the host C++ compiler against the test python's torch (~2 s).
CPU_LIB = r"""
#include <torch/library.h>
namespace strix { void myop(const at::Tensor& x, int64_t q_rows) {} }
TORCH_LIBRARY(strix_hot_cputest01, m) { m.def("myop(Tensor x, int q_rows=1) -> ()"); }
TORCH_LIBRARY_IMPL(strix_hot_cputest01, CPU, m) { m.impl("myop", &strix::myop); }
"""

DOUBLE_LOAD = r"""
import importlib, json, sys
import torch
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/hot_candidates"]
torch.accelerator.synchronize = lambda: None  # no GPU in this test
torch.cuda.mem_get_info = lambda: (1 << 30, 2 << 30)
import hot_swap_ext
import _hip
libs = json.loads(sys.argv[2])
_hip.load(libs["a"])
del sys.modules["_hip"]  # the purge after a job
import _hip
for k in ("same", "copy", "nopch"):
    meta, packet, stats = _hip.load(libs[k])
    print("OK", k, stats["match"], packet.default._schema, flush=True)
try:
    _hip.load(libs["other"])
except _hip.SideLibraryConflict as e:
    print("REFUSED", e, flush=True)
hot_swap_ext.HOT_HIP_LIBS.clear()  # no record: torch knows the namespace
_hip.LOADED.clear()
print("OK torch", _hip.load(libs["nopch"])[2]["match"], flush=True)
print("ALIVE", flush=True)
"""


@pytest.fixture(scope="module")
def cpu_libs(tmp_path_factory):
    import importlib.util
    import shutil
    import subprocess

    gxx = shutil.which("g++") or shutil.which("c++")
    spec = importlib.util.find_spec("torch")
    if gxx is None or spec is None or not spec.submodule_search_locations:
        pytest.skip("needs a host C++ compiler and torch")
    td = Path(next(iter(spec.submodule_search_locations)))
    d = tmp_path_factory.mktemp("cpu_libs")
    (d / "k.cpp").write_text(CPU_LIB)
    a = d / "a" / "x.so"
    a.parent.mkdir()
    r = subprocess.run([gxx, "-O0", "-std=gnu++20", "-fPIC", "-shared", str(d / "k.cpp"),
                        f"-I{td / 'include'}", f"-I{td / 'include/torch/csrc/api/include'}",
                        f"-L{td / 'lib'}", "-lc10", "-ltorch_cpu", f"-Wl,-rpath,{td / 'lib'}",
                        "-o", str(a)], capture_output=True, text=True, check=False)
    if r.returncode != 0:
        pytest.skip(f"cannot build a torch library here: {r.stderr[-300:]}")
    meta = {"namespace": "strix_hot_cputest01", "op": "myop",
            "schema": "myop(Tensor x, int q_rows=1) -> ()", "defines": [], "arch": "gfx1151",
            "pch": "built"}
    libs = {"a": str(a), "same": str(a)}
    for name, extra, m in (("copy", b"", {}), ("nopch", b"\0cuid", {"pch": "off"}),
                           ("other", b"\0other", {"schema": "myop(Tensor x) -> ()"})):
        lib = d / name / "x.so"
        lib.parent.mkdir()
        lib.write_bytes(a.read_bytes() + extra)  # trailing bytes: dlopen ignores them
        lib.with_suffix(".so.json").write_text(json.dumps({**meta, **m}))
        libs[name] = str(lib)
    a.with_suffix(".so.json").write_text(json.dumps(meta))
    return libs


def test_real_double_load_aborts_without_the_loader(cpu_libs):
    """Why the loader exists: a second library of one namespace kills the
    process from inside dlopen (no Python exception to catch)."""
    import subprocess

    code = ("import sys, torch\ntorch.ops.load_library(sys.argv[1])\n"
            "torch.ops.load_library(sys.argv[2])\nprint('ALIVE')\n")
    r = subprocess.run([sys.executable, "-c", code, cpu_libs["a"], cpu_libs["nopch"]],
                       capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode != 0 and "ALIVE" not in r.stdout
    assert "Only a single TORCH_LIBRARY can be used to register the namespace" in r.stderr


def test_real_double_load_through_the_loader(cpu_libs):
    """The same libraries through _hip.load in one process: reused or
    refused, the process lives."""
    import subprocess

    r = subprocess.run([sys.executable, "-c", DOUBLE_LOAD, str(ROOT / "bench" / "model"),
                        json.dumps(cpu_libs)], capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    lines = r.stdout.splitlines()
    assert lines[-1] == "ALIVE"
    assert sum(line.startswith("HOTHIP load ") for line in lines) == 1
    ok = {line.split()[1]: line for line in lines if line.startswith("OK ")}
    assert "same file" in ok["same"] and "identical bytes" in ok["copy"]
    assert "same build, other bytes (precompiled headers: off here, built loaded)" in ok["nopch"]
    assert "strix_hot_cputest01::myop(Tensor x, int q_rows=1) -> ()" in ok["nopch"]
    assert "registered before by a library this loader did not load" in ok["torch"]
    refused = next(line for line in lines if line.startswith("REFUSED "))
    assert cpu_libs["other"] in refused and cpu_libs["a"] in refused
    assert "differ in schema" in refused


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


def test_defines_op_complex_return_types():
    src = (
        "std::tuple<torch::Tensor, torch::Tensor> my_tuple_op(int x) {\n"
        "  return {};\n"
        "}\n"
        "torch::Tensor* ptr_op(const torch::Tensor& a) { return nullptr; }\n"
    )
    assert hb.defines_op(src, "my_tuple_op")
    assert hb.defines_op(src, "ptr_op")
    assert not hb.defines_op("std::tuple<torch::Tensor, torch::Tensor> decl_only(int x);\n",
                             "decl_only")


def test_toolchain_errors(monkeypatch, tmp_path):
    monkeypatch.delenv("ROCM_PATH", raising=False)
    td = tmp_path / "venv" / "torch"
    td.mkdir(parents=True)
    monkeypatch.setattr(hb, "_torch_dir", lambda: td)
    with pytest.raises(hb.ToolchainError, match="ROCM_PATH unset") as e:
        hb.toolchain()
    assert "rocm-10.0.sh" in str(e.value) and "_C.so" in str(e.value)
    clang = td.parent / "_rocm_sdk_devel" / "lib" / "llvm" / "bin" / "clang++"
    clang.parent.mkdir(parents=True)
    clang.write_text("#!/bin/sh\n")
    clang.chmod(0o755)
    assert hb.toolchain() == (str(clang), td)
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


# -- hip_notes & per-kernel resource diff report -------------------------------


SAMPLE_NOTES = """\
amdhsa.kernels:
  - .args:
      - .offset: 0
    .group_segment_fixed_size: 16384
    .max_flat_workgroup_size: 256
    .name:           _ZN5strix12_GLOBAL__N_111foo_kernelILb1EEEvPfPKf
    .private_segment_fixed_size: 0
    .sgpr_count:     48
    .sgpr_spill_count: 0
    .vgpr_count:     78
    .vgpr_spill_count: 0
    .wavefront_size: 32
  - .group_segment_fixed_size: 0
    .max_flat_workgroup_size: 128
    .name:           _ZN5strix12_GLOBAL__N_111foo_kernelILb0EEEvPfPKf
    .private_segment_fixed_size: 16
    .sgpr_count:     40
    .sgpr_spill_count: 2
    .vgpr_count:     96
    .vgpr_spill_count: 4
    .wavefront_size: 32
amdhsa.version:
  - 1
  - 2
"""


def test_hip_notes_parse_diff_and_format():
    import hip_notes

    parsed = hip_notes.parse_notes(SAMPLE_NOTES)
    assert len(parsed) == 2
    assert parsed[0]["vgpr_count"] == 78 and parsed[0]["group_segment_fixed_size"] == 16384
    assert parsed[0]["wavefront_size"] == 32 and parsed[0]["max_flat_workgroup_size"] == 256
    assert parsed[1]["vgpr_spill_count"] == 4 and parsed[1]["private_segment_fixed_size"] == 16
    assert hip_notes.short_kernel_name(
        "_ZN5strix12_GLOBAL__N_111foo_kernelILb1EEEvPfPKf",
        "void strix::(anonymous namespace)::foo_kernel<true>(float*, float const*)",
    ) == "foo_kernel<true>"

    # Simulate _C.so having an unrelated kernel + one matching kernel + one changed kernel.
    unrelated = {**parsed[0], "name": "_ZN5strix9unrelatedEv"}
    edited_0 = {**parsed[0], "vgpr_count": 72}
    added_k = {**parsed[0], "name": "_ZN5strix10new_kernelEv", "short_name": "new_kernel"}
    diff_scoped = hip_notes.diff_kernels(
        [unrelated, parsed[0], parsed[1]], [edited_0, parsed[1], added_k], scope_to_arm=True
    )
    assert diff_scoped["has_reference"] is True
    assert diff_scoped["unchanged_count"] == 1
    assert len(diff_scoped["changed"]) == 1
    assert diff_scoped["changed"][0]["delta"] == {"vgpr_count": -6}
    assert len(diff_scoped["added"]) == 1
    assert diff_scoped["removed"] == []  # unrelated _C.so kernel is NOT listed as removed

    # Same-op unedited side-lib comparison reports removed kernels too.
    diff_full = hip_notes.diff_kernels(
        [parsed[0], parsed[1]], [edited_0], scope_to_arm=False
    )
    assert len(diff_full["removed"]) == 1
    assert diff_full["removed"][0]["name"] == parsed[1]["name"]

    lines = hip_notes.format_diff_lines(diff_scoped, reference="python/strix/_C.so")
    text = "\n".join(lines)
    assert "ref=python/strix/_C.so" in lines[0]
    assert "vgpr=78->72(-6)" in text
    assert "occupancy" not in text.lower() and "blocks/wgp" not in text.lower()


def test_hip_notes_backfill_and_reference_priority(tmp_path, monkeypatch):
    import hip_notes
    import hot_ab_util as util

    src = hb.find_source(DECODE)
    unedited = tmp_path / "unedited.hip"
    unedited.write_text(src.read_text())
    edited = tmp_path / "edited.hip"
    edited.write_text(src.read_text() + "\n// edited\n")

    k_base = [{
        "name": "_ZN5strix6kernelEv", "short_name": "kernel",
        "vgpr_count": 80, "sgpr_count": 40, "vgpr_spill_count": 0,
        "sgpr_spill_count": 0, "private_segment_fixed_size": 0,
        "group_segment_fixed_size": 0, "wavefront_size": 32, "max_flat_workgroup_size": 256,
    }]
    k_arm = [{**k_base[0], "vgpr_count": 72}]

    # Pre-create an older .so.json without "kernels" and verify ensure_kernels backfills it.
    old_lib = tmp_path / "old.so"
    old_lib.write_bytes(b"")
    old_lib.with_suffix(".so.json").write_text(json.dumps({"namespace": "strix_hot_1", "op": DECODE}))
    monkeypatch.setattr(hb, "extract_kernels", lambda lib, arch, llvm_bin=None: k_base)
    got = hb.ensure_kernels(old_lib, "gfx1151")
    assert got == k_base
    assert json.loads(old_lib.with_suffix(".so.json").read_text())["kernels"] == k_base

    # reference_kernels prefers arm_refs over _C.so.
    spec = hb.plan(DECODE, edited)
    ref_k, ref_label, scoped = hb.reference_kernels(
        spec, tmp_path, root=ROOT, arm_refs={DECODE: ("base_hip", k_base)}, allow_c_so=False
    )
    assert ref_k == k_base and "arm:base_hip" in ref_label and scoped is False

    # resolve_hip_arms attaches per-kernel diff and logs HOTAB hip_res.
    out_dir = tmp_path / "hip"
    out_dir.mkdir()
    logs: list[str] = []

    def fake_build(s, o):
        lib = s.library(o)
        lib.write_bytes(b"")
        ks = k_base if s.src.resolve() == src.resolve() else k_arm
        lib.with_suffix(".so.json").write_text(json.dumps({
            "namespace": s.namespace, "op": s.op, "kernels": ks,
        }))
        return {"lib": lib, "built": True, "pch": "off", "kernels": ks}

    # Put the edited copy inside ROOT-relative tmpdir mock by passing fake root with csrc symlink.
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    (fake_root / "csrc").symlink_to(ROOT / "csrc")
    (fake_root / "profiles/hot-ab/hip").mkdir(parents=True)
    job = util.Job(
        out="x.json",
        arms=["baseline", f"base_hip={src}", f"fast={edited}:op={DECODE}"],
    )
    monkeypatch.setattr(hb, "toolchain", lambda: (_ for _ in ()).throw(hb.ToolchainError("none")))
    resolved = util.resolve_hip_arms(
        job, fake_root, "build", out=fake_root / "profiles/hot-ab/hip",
        build=fake_build, log=logs.append,
    )
    res = resolved.hip["fast"]["resources"]
    assert "arm:base_hip" in res["reference"]
    assert res["diff"]["changed"][0]["delta"] == {"vgpr_count": -8}
    assert any("HOTAB hip_res arm=fast" in line and "vgpr=80->72(-8)" in line for line in logs)
    assert hip_notes.format_diff_lines(res["diff"], res["reference"])


def test_unedited_side_lib_matches_c_so_notes(tmp_path):
    """Host-only: an unedited op compiled as a side library produces the same
    raw AMDHSA notes as the matching kernels in python/strix/_C.so."""
    import hip_notes

    c_so = ROOT / "python" / "strix" / "_C.so"
    if not c_so.is_file():
        pytest.skip("python/strix/_C.so not present")
    try:
        clang, _ = hb.toolchain()
    except hb.ToolchainError as e:
        pytest.skip(str(e))
    llvm_bin = Path(clang).parent
    op = "gdn_gated_rmsnorm_g64_bf16"
    spec = hb.plan(op)
    res = hb.build(spec, out=tmp_path / "hip", pch=True, pch_dir=ROOT / "profiles/hot-ab/hip/.pch",
                   log=lambda s: None)
    side_k = res["kernels"]
    assert side_k, f"expected kernels in side library for {op}"
    c_k = hb._cached_so_kernels(c_so, spec.arch, llvm_bin=llvm_bin)
    assert c_k, "expected kernels in python/strix/_C.so"
    diff = hip_notes.diff_kernels(c_k, side_k, scope_to_arm=True)
    assert diff["added"] == [], f"side kernels missing from _C.so: {diff['added']}"
    assert diff["changed"] == [], f"unedited side lib notes differed from _C.so: {diff['changed']}"
    assert diff["unchanged_count"] == len(side_k)
