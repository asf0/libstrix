# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini NPU prefill (strix_vllm.raon1_npu), host side: the opt-in, the
row-split choice, the assembly of a split projection and of the overlapped
shared expert, and the deferred shared expert in raon1_mini.moe_forward. No
NPU or GPU needed: the runtime is a CPU stand-in that computes the chain's
columns exactly."""

from __future__ import annotations

import types

import pytest
import torch
from strix_vllm import npu, raon1_mini, raon1_npu

K = npu.K


class FakeRuntime:
    """NpuRuntime's kick / wait / result_into / retire on the CPU: the chain
    is x @ w[:pitch].T in fp32, the epilogue writes it into the destinations."""

    def __init__(self, weights: dict[int, torch.Tensor], pitch: int, banks: int = 1):
        self.w = weights
        self._pitch = pitch
        self.banks = banks
        self.pending: dict[int, torch.Tensor] = {}
        self.log: list[tuple] = []

    def pitch(self, shape):
        return self._pitch

    def kick(self, lid, shape, x, bank, rows=None):
        assert bank not in self.pending, "bank kicked twice without a retire"
        assert 0 <= bank < self.banks
        assert x.shape[1] == K and x.stride(1) == 1
        assert rows is None or rows >= x.shape[0]
        self.pending[bank] = x.float() @ self.w[lid][: self._pitch].float().t()
        self.log.append(("kick", lid, x.shape[0]) if rows is None else ("kick", lid, x.shape[0], rows))
        return len(self.log)

    def wait(self, seq, bank):
        self.log.append(("wait",))

    def result_into(self, seq, dests, bank, accumulate=False, wait=True):
        c = self.pending[bank]
        for out, c_col, n in dests:
            assert out.stride(1) == 1 and out.shape[0] >= c.shape[0]
            out[: c.shape[0], :n] = c[:, c_col: c_col + n].to(out.dtype)
        self.log.append(("result",))

    def retire(self, seq, bank):
        del self.pending[bank]
        self.log.append(("retire",))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setattr(raon1_npu._State, "stats", None)
    monkeypatch.setattr(raon1_npu._State, "failed", False)


def test_opt_in_only(monkeypatch):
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
def test_split_project_matches_one_gemm(monkeypatch, total):
    """NPU rows' first `pitch` columns from the chain, the rest on the 'GPU',
    into one [n, total] tensor equal to x @ w.T."""
    torch.manual_seed(0)
    monkeypatch.setattr(raon1_npu, "_LAT", 0.0)
    monkeypatch.setattr(raon1_npu, "_RATIO", 0.5)
    n, pitch = 80, 64
    x = _bf16(n, K)
    w = _bf16(total, K, scale=0.02)
    rt = FakeRuntime({3: w}, pitch)
    sizes = (16, 32, 48)
    out = raon1_npu.split_project(rt, npu.GDN_IN, 3, x, w, sizes)
    assert out is not None and out.shape == (n, total)
    s = rt.log[0][2]
    assert s in sizes
    assert [e[0] for e in rt.log] == ["kick", "wait", "result", "retire"]
    ref = (x.float() @ w.float().t())
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
    # The GPU rows are the bf16 GEMM itself.
    r = n - s
    torch.testing.assert_close(out[:r], x[:r] @ w.t(), rtol=0, atol=0)


def test_split_project_declines_when_the_npu_cannot_help(monkeypatch):
    monkeypatch.setattr(raon1_npu, "_LAT", 10_000.0)
    x, w = _bf16(64, K), _bf16(100, K)
    rt = FakeRuntime({0: w}, 64)
    assert raon1_npu.split_project(rt, npu.GDN_IN, 0, x, w, (16, 32)) is None
    assert rt.log == []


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
    (100, 2, [("kick", 5, 48, 48), ("kick", 5, 48, 48)]),  # 96 rows on the NPU, 4 on the GPU
    (90, 2, [("kick", 5, 48, 48), ("kick", 5, 42, 48)]),  # the last kick zero-padded to the program
    (40, 2, [("kick", 5, 40, 48)]),
    (100, 1, [("kick", 5, 48, 48)]),
])
def test_shared_start_matches_the_mlp(monkeypatch, n, kicks, want):
    torch.manual_seed(1)
    monkeypatch.setattr(raon1_npu._State, "bank", {})
    mlp = _Mlp(32)
    x = _bf16(n, K)
    rt = FakeRuntime({5: mlp.gate_up_proj.weight.data}, 128, banks=kicks)
    finish = raon1_npu.shared_start(rt, 5, mlp, x, 48, kicks)
    assert rt.log == want  # kicked now, finished later
    out = finish()
    ops = [e[0] for e in rt.log[len(want):]]
    assert ops == ["wait", "result"] * len(want) + ["retire"] * len(want)
    assert not rt.pending
    torch.testing.assert_close(out.float(), mlp(x).float(), rtol=3e-2, atol=3e-2)


def test_moe_forward_defers_the_shared_expert(monkeypatch):
    """With raon1_mini.shared_late set, a prefill batch starts the shared
    expert before the routed experts and finishes it after them; without it
    (the default) the shared expert runs first, as before."""
    from strix_vllm import raon1_mini_kernels as Kn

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
    monkeypatch.setattr(Kn, "combine", combine)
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
