# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini NPU prefill (strix_vllm.models.raon1.npu), host side: the opt-in, the
row-split choice, the assembly of a split projection and of the overlapped
shared expert (torch.classes.strix.NpuRaon on strix_testing's C++ fake, which
computes the chain's columns exactly as the NPU's int8 arithmetic), and the
deferred shared expert in raon1_mini.moe_forward. No NPU or GPU needed;
tests/test_raon1_npu_cpp.py compares the steps with the frozen Python copy."""

from __future__ import annotations

import contextlib
import types

import pytest
import torch
from npu_fake_cpp import CppFake, cpp_fake_device
from strix_vllm import npu
from strix_vllm.models.raon1 import mini as raon1_mini
from strix_vllm.models.raon1 import npu as raon1_npu

K = npu.K


@contextlib.contextmanager
def raon_on_fake(weights: dict[int, torch.Tensor], banks: int = 1, ratio: float = 1.0, lat: float = 0.0):
    """An NpuRaon on a runtime of the C++ fake holding `weights` (GdnIn)."""
    fake = CppFake()
    with cpp_fake_device(fake):
        rt = npu.NpuRuntime.open(48, list((lid, npu.GDN_IN, w) for lid, w in weights.items()), "p", banks=banks)
        x0 = torch.zeros(16, K, dtype=torch.bfloat16)
        raon = torch.classes.strix.NpuRaon(rt.c_rt, [16, 32, 48], ratio, lat, 140.0, float("inf"), True, True,
                                           next(iter(weights)), x0, False)
        yield raon, rt, fake


def _ops(fake, start=0):
    return [e[0] for e in fake.log[start:] if e[0] in ("kick", "wait", "epilogue", "retire")]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setattr(raon1_npu._State, "failed", False)


def test_auto_enabled_and_overrides(monkeypatch):
    monkeypatch.setattr(raon1_npu.npu, "unavailable", lambda: None)
    assert raon1_npu.enabled()
    monkeypatch.setattr(raon1_npu.npu, "unavailable", lambda: "no device")
    assert not raon1_npu.enabled()
    monkeypatch.setenv("STRIX_ENABLE", "npu")
    assert raon1_npu.enabled()
    monkeypatch.setenv("STRIX_DISABLE", "npu")
    assert not raon1_npu.enabled()
    monkeypatch.setenv("STRIX_DISABLE", "all")
    assert not raon1_npu.enabled()


def test_targets():
    assert raon1_npu.targets("") == {"in_proj", "shared"}
    assert raon1_npu.targets("in_proj") == {"in_proj"}
    assert raon1_npu.targets("in_proj, mlp") == {"in_proj", "mlp"}
    with pytest.raises(ValueError):
        raon1_npu.targets("in_proj,o_proj")


# Raon's RDA in_proj: 20,688 columns, the GdnIn chain's 16,800 on the NPU.
IN_PROJ = {"npu_cols": 16800, "total_cols": 20688, "pitch": 16800}
SIZES = (832, 1184, 1664, 2496, 5120)


@pytest.mark.parametrize("n, want", [(2048, 1184), (4096, 2496), (8192, 5120), (900, 0), (500, 0)])
def test_split_rows_cost(n, want):
    assert raon1_npu.split_rows(n, SIZES, ratio=0.95, lat=300, **IN_PROJ) == want


@pytest.mark.parametrize("n, want", [(2048, 896), (3000, 1664), (8192, 4672), (1024, 0)])
def test_split_rows_defaults(n, want):
    # Defaults (round-11 in-model fit): 896 NPU rows at 2k, 4,672 at 8k.
    assert raon1_npu.split_rows(n, raon1_npu._SIZES_IN, **IN_PROJ) == want


def test_split_rows_follows_the_npu_speed():
    # A slower NPU moves rows back to the GPU; a much slower one gives none.
    fast = raon1_npu.split_rows(2048, SIZES, ratio=0.6, lat=0, **IN_PROJ)
    slow = raon1_npu.split_rows(2048, SIZES, ratio=1.4, lat=300, **IN_PROJ)
    assert fast > slow > 0
    assert raon1_npu.split_rows(2048, SIZES, ratio=20.0, lat=300, **IN_PROJ) == 0


def test_full_rows():
    assert raon1_npu.full_rows(2100, (1024, 2048, 4096)) == 2048
    assert raon1_npu.full_rows(1000, (1024, 2048)) == 0


def _bf16(*shape, scale=1.0):
    return (torch.randn(*shape) * scale).to(torch.bfloat16)


@pytest.mark.parametrize("total", [100, 64, 48])
def test_split_project_matches_one_gemm(total):
    """The NPU rows' columns from the chain, the rest on the 'GPU', into one
    [n, total] tensor close to x @ w.T; the GPU rows are the bf16 GEMM itself."""
    torch.manual_seed(0)
    n = 80
    x = _bf16(n, K)
    w = _bf16(total, K, scale=0.02)
    # The fake's chain is 16,800 columns wide: a ratio of 0.003 makes its
    # per-row cost about half the GPU's for these narrow projections.
    with raon_on_fake({3: w}, ratio=0.003) as (raon, rt, fake):
        start = len(fake.log)
        out = raon.split_project(npu.GDN_IN, 3, x, w, [16, 32, 48], "in", None)
        ops = _ops(fake, start)
    assert out is not None and out.shape == (n, total)
    s = next(e for e in fake.log[start:] if e[0] == "pack_a")[1][0]
    assert s in (16, 32, 48)
    assert ops == ["kick", "wait", "epilogue", "retire"]
    ref = x.float() @ w.float().t()  # the NPU rows carry int8 W8A8 error (values ~1)
    torch.testing.assert_close(out.float(), ref, rtol=5e-2, atol=8e-2)
    r = n - s
    torch.testing.assert_close(out[:r], x[:r] @ w.t(), rtol=0, atol=0)


def test_split_project_declines_when_the_npu_cannot_help():
    x, w = _bf16(64, K), _bf16(100, K)
    with raon_on_fake({0: w}, lat=10_000.0) as (raon, rt, fake):
        start = len(fake.log)
        assert raon.split_project(npu.GDN_IN, 0, x, w, [16, 32], "in", None) is None
        assert fake.log[start:] == []


class _Linear(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return x @ self.weight.t(), None


class _Mlp(torch.nn.Module):
    """SiTU-GLU shape of Raon1MiniMLP (silu-and-mul stands in for SiTU)."""

    def __init__(self, inter):
        super().__init__()
        self.gate_up_proj = _Linear(_bf16(2 * inter, K, scale=0.02))
        self.down_proj = _Linear(_bf16(K, inter, scale=0.02))
        self.inter = inter

    def act_fn(self, gu):
        return torch.nn.functional.silu(gu[:, : self.inter]) * gu[:, self.inter:]

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        return self.down_proj(self.act_fn(gate_up))[0]


@pytest.mark.parametrize("n, kicks, want", [
    (100, 2, [(48, 48), (48, 48)]),  # 96 rows on the NPU, 4 on the GPU
    (90, 2, [(48, 48), (42, 48)]),  # the last kick zero-padded to the program
    (40, 2, [(40, 48)]),
    (100, 1, [(48, 48)]),
])
def test_shared_start_matches_the_mlp(n, kicks, want):
    torch.manual_seed(1)
    mlp = _Mlp(32)
    x = _bf16(n, K)
    with raon_on_fake({5: mlp.gate_up_proj.weight.data}, banks=kicks) as (raon, rt, fake):
        start = len(fake.log)
        finish = raon1_npu.shared_start(raon, 5, mlp, x, 48, kicks)
        assert [(e[1][0], e[2]) for e in fake.log[start:] if e[0] == "pack_a"] == want  # kicked now
        assert "wait" not in _ops(fake, start)
        mid = len(fake.log)
        out = finish()
        ops = _ops(fake, mid)
    assert ops == ["wait", "epilogue"] * len(want) + ["retire"] * len(want)
    torch.testing.assert_close(out.float(), mlp(x).float(), rtol=3e-2, atol=3e-2)


def test_moe_forward_defers_the_shared_expert(monkeypatch):
    """With raon1_mini.shared_late set, a prefill batch starts the shared
    expert before the routed experts and finishes it after them; without it
    (the default) the shared expert runs first, as before."""
    order: list[str] = []
    tokens, hidden = 128, 16

    class Shared(torch.nn.Module):
        def forward(self, x):
            order.append("shared")
            return torch.ones_like(x)

    moe = types.SimpleNamespace(
        experts=types.SimpleNamespace(topk=2),
        gate=types.SimpleNamespace(renormalize=True, weight=torch.zeros(4, hidden, dtype=torch.bfloat16)),
        shared_experts=Shared(),
        reasoning_effort_steering=None,
    )

    def routed(self, x):
        order.append("routed")
        return torch.zeros_like(x), None, torch.zeros(x.shape[0], 2)

    def combine(down, sel, weights, topk, identity, shared=None, steer=None, alpha=0.0):
        order.append("combine")
        return shared

    monkeypatch.setattr(raon1_mini, "_routed_layout", routed)
    monkeypatch.setattr(raon1_mini, "_combine", combine)
    x = torch.zeros(tokens, hidden, dtype=torch.bfloat16)

    out = raon1_mini.moe_forward(moe, x)
    assert order == ["shared", "routed", "combine"] and out is not None

    def late(m, xx):
        order.append("start")

        def finish():
            order.append("finish")
            return torch.full_like(xx, 2.0)

        return finish

    monkeypatch.setattr(raon1_mini, "shared_late", late)
    order.clear()
    out = raon1_mini.moe_forward(moe, x)
    assert order == ["start", "routed", "finish", "combine"]
    assert float(out[0, 0]) == 2.0

    # A late hook that declines keeps the shared expert first.
    monkeypatch.setattr(raon1_mini, "shared_late", lambda m, xx: None)
    order.clear()
    raon1_mini.moe_forward(moe, x)
    assert order == ["shared", "routed", "combine"]


def test_inactive_hooks_keep_the_gpu_path(monkeypatch):
    monkeypatch.setattr(raon1_npu._State, "active", False)
    assert raon1_npu.shared_late(object(), torch.zeros(2048, K, dtype=torch.bfloat16)) is None
