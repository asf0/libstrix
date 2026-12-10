# SPDX-License-Identifier: GPL-3.0-only
"""strix_vllm.moe is split into the shared helpers (moe.py) and one module per
expert family (moe_bf16, moe_wna16, moe_int8, moe_fp8). The family code reaches
every former moe.py global through `moe.<name>` at call time, so a test that
rebinds `moe.<name>` still takes effect. The shared policies and checks are
C++ ops (csrc/dispatch/moe_common.h) the families call directly: an override
at the dispatcher (bench/model/hot_candidates/_override.py) takes effect
there. CPU only."""

import dis
import importlib
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from strix_vllm import moe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "model" / "hot_candidates"))
from _override import Override  # noqa: E402

# The policy ops take no tensor: their kernels (and overrides) sit here.
COMPOSITE = "CompositeExplicitAutograd"

FAMILIES = ("moe_bf16", "moe_wna16", "moe_int8", "moe_fp8")


def _family(name):
    return importlib.import_module(f"strix_vllm.{name}")


def _defined(mod):
    """Names a module defines at its top level (not imports)."""
    return {
        k
        for k, v in vars(mod).items()
        if not k.startswith("__")
        and k != "_moe"
        and not isinstance(v, types.ModuleType)
        and getattr(v, "__module__", mod.__name__) in (mod.__name__, "builtins")
        and k not in ("disabled", "model_gate", "fp16_activations_ok", "fp16_intermediate_unsafe")
    }


def _code_objects(code):
    yield code
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from _code_objects(const)


def _global_loads(code):
    return {
        ins.argval
        for c in _code_objects(code)
        for ins in dis.get_instructions(c)
        if ins.opname in ("LOAD_GLOBAL", "STORE_GLOBAL")
    }


def test_family_names_are_reexported_by_moe():
    for fam in FAMILIES:
        mod = _family(fam)
        for name in _defined(mod):
            assert getattr(moe, name) is getattr(mod, name), f"moe.{name} is not {fam}.{name}"
    assert moe._make_experts_cls is _family("moe_bf16")._make_experts_cls
    assert moe._w4_decode_ok is _family("moe_wna16")._w4_decode_ok


def test_family_code_never_binds_a_moe_global_directly():
    # Every global a family function loads must be a builtin, one of its own
    # imports, or `_moe`: never a name moe.py defines or re-exports.
    shared = _defined(moe) | {n for fam in FAMILIES for n in _defined(_family(fam))}
    shared -= {"register"}
    for fam in FAMILIES:
        mod = _family(fam)
        for name in _defined(mod):
            obj = getattr(mod, name)
            if callable(obj) and hasattr(obj, "__code__"):
                bad = _global_loads(obj.__code__) & shared
                assert not bad, f"{fam}.{name} binds {sorted(bad)} directly"


def test_w4a8_gate_sees_patched_constant(monkeypatch):
    # The gate is C++ (moe_w4a8_ok): the floor comes from moe_init()'s
    # snapshot of STRIX_MOE_W4A8_MIN_TOKENS.
    wna16 = _family("moe_wna16")
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    try:
        monkeypatch.setenv("STRIX_MOE_W4A8_MIN_TOKENS", "5")
        torch.ops.strix.moe_init()
        assert wna16._w4a8_ok(5, 128, 128, 128)
        assert not wna16._w4a8_ok(4, 128, 128, 128)
        monkeypatch.setenv("STRIX_MOE_W4A8_MIN_TOKENS", "2048")
        torch.ops.strix.moe_init()
        assert not wna16._w4a8_ok(5, 128, 128, 128)
    finally:
        monkeypatch.undo()
        torch.ops.strix.moe_init()


def test_w4_decode_gate_sees_overridden_checks(monkeypatch):
    pytest.importorskip("strix")  # loads _C.so (CPU is enough: only the gate runs)
    if not hasattr(torch.ops.strix, "moe_decode"):
        pytest.skip("_C.so has no moe_decode")
    wna16 = _family("moe_wna16")
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    e, n1, k1, n2, k2, group = 2, 256, 256, 256, 128, 128
    w1 = torch.empty(e, n1, k1 // 2, dtype=torch.uint8)
    w2 = torch.empty(e, n2, k2 // 2, dtype=torch.uint8)
    s1 = torch.empty(e, n1, k1 // group, dtype=torch.bfloat16)
    s2 = torch.empty(e, n2, k2 // group, dtype=torch.bfloat16)
    x = torch.empty(1, k1, dtype=torch.bfloat16)
    seen = []
    aligned = [True]
    ov = Override("strix", COMPOSITE)
    ov.replace("moe_w4_decode_geometry", lambda *a: seen.append(a) or True)
    ov.replace("moe_decode_aligned", lambda *a: aligned[0])
    try:
        monkeypatch.setenv("STRIX_MOE_W4_DECODE_MAX_TOKENS", "4")  # read by moe_init()
        torch.ops.strix.moe_init()
        assert wna16._w4_decode_ok(4, group, "silu", x, w1, w2, s1, s2)
        assert len(seen) == 2  # the family gate called the overridden geometry op
        assert not wna16._w4_decode_ok(5, group, "silu", x, w1, w2, s1, s2)  # patched cap
        aligned[0] = False
        assert not wna16._w4_decode_ok(4, group, "silu", x, w1, w2, s1, s2)
    finally:
        ov.undo()
        monkeypatch.undo()
        torch.ops.strix.moe_init()


def test_bf16_experts_apply_sees_overridden_min_rows_ok(monkeypatch):
    pytest.importorskip("vllm.model_executor.layers.fused_moe.experts.triton_moe")
    cls = moe._make_experts_cls()
    inst = object.__new__(cls)
    monkeypatch.setattr(cls, "_strix_ok", lambda self, *a: True)

    class Seen(Exception):
        pass

    calls = []

    def patched(rows, n, k):
        calls.append((rows, n, k))
        raise Seen

    hidden = torch.empty(3, 64, dtype=torch.bfloat16)
    w1 = torch.empty(4, 128, 64, dtype=torch.bfloat16)
    # Shapes moe_bf16_plan's tensor checks pass (no longer in _strix_ok).
    w2 = torch.empty(4, 128, 64, dtype=torch.bfloat16)
    ids = torch.zeros(3, 2, dtype=torch.int32)
    ov = Override("strix", COMPOSITE)
    ov.replace("moe_min_rows_ok", patched)
    try:
        with pytest.raises(Seen):
            cls.apply(inst, None, hidden, w1, w2, None, ids, None, None, None, None, None, None, None, None, False)
    finally:
        ov.undo()
    assert calls == [(3, 128, 64)]


@pytest.mark.parametrize("first", ("moe", "moe_bf16", "moe_wna16", "moe_int8", "moe_fp8"))
def test_import_order_does_not_matter(first):
    code = (
        f"import strix_vllm.{first}\n"
        "from strix_vllm import moe, moe_bf16, moe_wna16, moe_int8, moe_fp8\n"
        "assert moe._make_fp8_experts_cls is moe_fp8._make_fp8_experts_cls\n"
        "assert moe_wna16._moe is moe and callable(moe.register)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
