# SPDX-License-Identifier: GPL-3.0-only
"""csrc/dispatch/buildid.py (the build id of _C.so) and its use in
strix_vllm._cache_factor (plan D8). CPU only, no _C.so needed."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "csrc" / "dispatch" / "buildid.py"


def _buildid():
    spec = importlib.util.spec_from_file_location("strix_buildid", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _tree(root: Path) -> Path:
    (root / "csrc" / "gemm").mkdir(parents=True)
    (root / "csrc" / "gemm" / "a.hip").write_text("kernel a\n")
    (root / "csrc" / "torch_ops.cpp").write_text("ops\n")
    (root / "CMakeLists.txt").write_text("project(x)\n")
    return root


def test_inputs_order_and_skips(tmp_path):
    b = _buildid()
    root = _tree(tmp_path)
    (root / "csrc" / "gemm" / "__pycache__").mkdir()
    (root / "csrc" / "gemm" / "__pycache__" / "k.cpython-314.pyc").write_bytes(b"x")
    (root / "csrc" / "gemm" / "k.pyc").write_bytes(b"x")
    (root / "csrc" / "gemm" / ".a.hip.swp").write_bytes(b"x")
    (root / "csrc" / "x.o").write_bytes(b"x")
    assert b.inputs(root) == ["csrc/gemm/a.hip", "csrc/torch_ops.cpp", "CMakeLists.txt"]


def test_id_follows_sources_and_extras(tmp_path):
    b = _buildid()
    root = _tree(tmp_path)
    base = b.build_id(root, ["arch=gfx1151"])
    assert base == b.build_id(root, ["arch=gfx1151"]) and len(base) == 64
    assert b.build_id(root, ["arch=gfx1201"]) != base
    (root / "csrc" / "gemm" / "__pycache__").mkdir()
    (root / "csrc" / "gemm" / "__pycache__" / "a.pyc").write_bytes(b"generated")
    assert b.build_id(root, ["arch=gfx1151"]) == base  # build artefacts do not count
    (root / "csrc" / "gemm" / "a.hip").write_text("kernel a, edited\n")
    assert b.build_id(root, ["arch=gfx1151"]) != base
    (root / "csrc" / "gemm" / "a.hip").write_text("kernel a\n")
    (root / "CMakeLists.txt").write_text("project(x) # flags\n")
    assert b.build_id(root, ["arch=gfx1151"]) != base


def test_cli_writes_matching_outputs(tmp_path):
    root = _tree(tmp_path / "repo")
    out_id, out_cpp = tmp_path / "strix" / "_C.buildid", tmp_path / "gen" / "strix_buildid.cpp"
    args = [sys.executable, str(SCRIPT), "--root", str(root), "--extra", "arch=gfx1151"]
    subprocess.run(args + ["--out-id", str(out_id), "--out-cpp", str(out_cpp)], check=True)
    printed = subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()
    assert out_id.read_text() == printed + "\n"
    assert f'return "{printed}";' in out_cpp.read_text()
    assert "namespace strix" in out_cpp.read_text()


def test_this_checkout_has_an_id():
    assert len(_buildid().build_id(ROOT, ["arch=gfx1151", "dispatch_only=0"])) == 64


# -- strix_vllm._cache_factor ----------------------------------------------------


@pytest.fixture
def fake_strix(monkeypatch, tmp_path):
    """A `strix` package that only has _C.buildid, first on sys.path."""
    import strix_vllm

    pkg = tmp_path / "strix"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise ImportError('must not be imported')\n")
    monkeypatch.delitem(sys.modules, "strix", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    return strix_vllm, pkg


def test_cache_factor_hashes_the_build_id(fake_strix, monkeypatch):
    strix_vllm, pkg = fake_strix
    for k in [k for k in os.environ if k.startswith("STRIX_")]:
        monkeypatch.delenv(k)
    assert strix_vllm._strix_build_id() == b"no strix/_C.buildid"
    none = strix_vllm._cache_factor(True)
    (pkg / "_C.buildid").write_text("a" * 64 + "\n")
    assert strix_vllm._strix_build_id() == b"a" * 64 + b"\n"
    a = strix_vllm._cache_factor(True)
    (pkg / "_C.buildid").write_text("b" * 64 + "\n")
    b = strix_vllm._cache_factor(True)
    assert len({none, a, b}) == 3
    assert strix_vllm._cache_factor(True) == b and strix_vllm._cache_factor(False) != b
    assert "strix" not in sys.modules  # found without importing it


def test_cache_factor_skips_non_graph_env_vars(fake_strix, monkeypatch):
    strix_vllm, _ = fake_strix
    for k in [k for k in os.environ if k.startswith("STRIX_")]:
        monkeypatch.delenv(k)
    base = strix_vllm._cache_factor(True)
    for var, val in (
        ("STRIX_PREFETCH", "1"),
        ("STRIX_MIN_AVAIL_GB", "12"),
        ("STRIX_MIN_GPU_FREE_GB", "8"),
        ("STRIX_NPU_DIAG", "1"),
        ("STRIX_DENSE_W8_CHECK", "all"),
        ("STRIX_TRIM_CUDAGRAPHS", "0"),
        ("STRIX_TEST_FOO", "bar"),
    ):
        monkeypatch.setenv(var, val)
        assert strix_vllm._cache_factor(True) == base, var
    monkeypatch.setenv("STRIX_DISABLE", "norm")
    disabled_key = strix_vllm._cache_factor(True)
    assert disabled_key != base
    monkeypatch.delenv("STRIX_DISABLE")
    monkeypatch.setenv("STRIX_ENABLE", "dense_w8")
    enabled_key = strix_vllm._cache_factor(True)
    assert enabled_key != base and enabled_key != disabled_key
    assert "strix" not in sys.modules
