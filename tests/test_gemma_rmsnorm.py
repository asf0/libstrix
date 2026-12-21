# SPDX-License-Identifier: GPL-3.0-only
"""The Qwen3.5 RMSNorm rebind (strix_vllm.models.qwen3_5.norm): the registry row,
which rows the HIP kernel takes, the rebinding of the model module's two
names, and the wrappers' calls and fallbacks. CPU only; the bitwise parity
with the fork's Triton kernels is tests/test_gemma_rmsnorm_gpu.py."""

import types

import pytest
import torch

import strix
from strix_vllm.models.qwen3_5 import norm as qn

BF16 = torch.bfloat16


def test_registry_row():
    sel = lambda n, **kw: strix.select(  # noqa: E731
        "gemma_rmsnorm", hidden=n, **{"dtype": BF16, "weight_dtype": BF16, **kw})
    for n in (2048, 5120, 1032, 4096, 8192):
        assert sel(n) is not None, n
    for n in (1024, 5121, 8200, 16384, 256):
        assert sel(n) is None, n
    assert sel(5120, weight_dtype=torch.float32) is None
    assert sel(5120, dtype=torch.float16) is None


@pytest.mark.parametrize("n", [2048, 5120])
def test_takes_served_rows(n):
    assert qn.takes(torch.zeros(8, n, dtype=BF16), torch.zeros(n, dtype=BF16))


def test_refuses():
    w = torch.zeros(5120, dtype=BF16)
    x = torch.zeros(8, 5120, dtype=BF16)
    assert not qn.takes(x.float(), w)
    assert not qn.takes(x, w.float())
    assert not qn.takes(torch.zeros(8, 1024, dtype=BF16), torch.zeros(1024, dtype=BF16))
    assert not qn.takes(x, torch.zeros(2048, dtype=BF16))
    assert not qn.takes(torch.zeros(8, 5124, dtype=BF16)[:, :5120], w)  # row stride % 8
    assert not qn.takes(torch.zeros(8 * 5120 + 1, dtype=BF16)[1:].view(8, 5120), w)
    assert not qn.takes(torch.zeros(5120, 8, dtype=BF16).t(), w)
    assert not qn.takes(x, torch.zeros(5121, dtype=BF16)[1:])
    assert qn.takes(torch.zeros(8, 5128, dtype=BF16)[:, :5120], w)  # padded rows


@pytest.fixture
def fake_op(monkeypatch):
    """A recording torch.ops.strix.gemma_rmsnorm_bf16 that fills out (and
    residual_out) with marks the test can tell apart."""
    calls = []

    def op(out, x, weight, eps, residual=None, residual_out=None):
        calls.append((out, x, weight, eps, residual, residual_out))
        out.fill_(1)
        if residual_out is not None:
            residual_out.fill_(2)

    monkeypatch.setattr(torch.ops.strix, "gemma_rmsnorm_bf16", op, raising=False)
    monkeypatch.setattr(qn, "_logged", {0})  # no logger needed
    monkeypatch.setattr(qn, "_log", lambda n, hip: None)
    return calls


def fake_module():
    calls = []

    def gemma_rmsnorm(x, w, eps):
        calls.append(("rms", x.shape))
        return torch.full_like(x, 7)

    def gemma_fused_add_rmsnorm(x, r, w, eps):
        calls.append(("add", x.shape))
        return torch.full_like(x, 7), torch.full_like(x, 8)

    return types.SimpleNamespace(
        gemma_rmsnorm=gemma_rmsnorm, gemma_fused_add_rmsnorm=gemma_fused_add_rmsnorm
    ), calls


def test_install_rebinds_once():
    mod, _ = fake_module()
    orig = mod.gemma_fused_add_rmsnorm
    assert qn.install(mod)
    assert mod.gemma_fused_add_rmsnorm._strix_orig is orig
    assert mod.gemma_rmsnorm._strix
    assert not qn.install(mod)
    assert not qn.install(types.SimpleNamespace(gemma_rmsnorm=lambda *a: None))


def test_fused_add_on_hip(fake_op):
    mod, triton_calls = fake_module()
    qn.install(mod)
    x = torch.zeros(2, 4, 5120, dtype=BF16)
    r = torch.zeros_like(x)
    w = torch.zeros(5120, dtype=BF16)
    out, res = mod.gemma_fused_add_rmsnorm(x, r, w, 1e-6)
    assert triton_calls == []
    (got,) = fake_op
    assert got[1].shape == (8, 5120) and got[4].shape == (8, 5120) and got[3] == 1e-6
    assert out.shape == x.shape and res.shape == x.shape  # both match x's shape
    assert bool((out == 1).all()) and bool((res == 2).all())
    assert out.is_contiguous() and res.is_contiguous()


def test_rmsnorm_on_hip(fake_op):
    mod, triton_calls = fake_module()
    qn.install(mod)
    x = torch.zeros(3, 2048, dtype=BF16)
    out = mod.gemma_rmsnorm(x, torch.zeros(2048, dtype=BF16), 1e-6)
    assert triton_calls == [] and fake_op[0][4] is None and fake_op[0][5] is None
    assert out.shape == x.shape and bool((out == 1).all())


def test_fallbacks(fake_op):
    mod, triton_calls = fake_module()
    qn.install(mod)
    w = torch.zeros(1024, dtype=BF16)
    x = torch.zeros(4, 1024, dtype=BF16)
    mod.gemma_rmsnorm(x, w, 1e-6)
    mod.gemma_fused_add_rmsnorm(x, x, w, 1e-6)
    # A residual the kernel cannot read (unaligned rows) sends the call to Triton.
    w5 = torch.zeros(5120, dtype=BF16)
    x5 = torch.zeros(4, 5120, dtype=BF16)
    r5 = torch.zeros(4 * 5120 + 1, dtype=BF16)[1:].view(4, 5120)
    mod.gemma_fused_add_rmsnorm(x5, r5, w5, 1e-6)
    assert [c[0] for c in triton_calls] == ["rms", "add", "add"]
    assert fake_op == []


def test_register_honors_strix_disable(monkeypatch):
    seen = []
    monkeypatch.setenv("STRIX_DISABLE", "gemma_rmsnorm")
    monkeypatch.setattr(qn, "install", lambda m: seen.append(m))
    qn.register()
    assert seen == []
