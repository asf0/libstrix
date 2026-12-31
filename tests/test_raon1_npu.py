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
    monkeypatch.delenv("STRIX_NPU_RAON_FREE_PANELS", raising=False)
    monkeypatch.delenv("STRIX_NPU_RAON_OPROJ", raising=False)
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


# ---- Phase 3C: panel freeing, L0 dense mlp panel_tee, opt-in 2-chunk o_proj ----


def _reset_state(monkeypatch):
    s = raon1_npu._State
    for k, v in (
        ("opened", False),
        ("failed", False),
        ("rt_in", None),
        ("raon", None),
        ("side_stream", None),
        ("fused_ok", False),
        ("py_bank", 0),
        ("active", False),
    ):
        monkeypatch.setattr(s, k, v)
    for k in ("in_ids", "mlp_ids", "sh_ids", "in_meta", "mlp_meta", "sh_cols", "oproj_info"):
        monkeypatch.setattr(s, k, {})
    monkeypatch.setattr(s, "py_sites", [])


class _CTW8Linear(torch.nn.Module):
    """Minimal CT W8A16 (excess-128 uint8) linear recognized by npu.w8_packed_params."""

    def __init__(self, w_q: torch.Tensor, w_s: torch.Tensor, group_size: int):
        super().__init__()
        self.register_buffer("weight_packed", w_q.contiguous())
        self.register_buffer("weight_scale", w_s.contiguous())
        self.bias = None
        self.group_size = group_size

    def dequant(self) -> torch.Tensor:
        return npu.dequant_w8_rows(self.weight_packed, self.weight_scale, self.group_size)

    def forward(self, x: torch.Tensor):
        return x @ self.dequant().t(), None


def _make_ct_w8(n_out: int, k_in: int, group_size: int = 128, seed: int = 0) -> _CTW8Linear:
    g = torch.Generator().manual_seed(seed)
    w_q = torch.randint(96, 160, (n_out, k_in), dtype=torch.uint8, generator=g)
    if group_size == 0:
        w_s = (torch.rand((n_out,), generator=g) * 0.001 + 0.0005).to(torch.bfloat16)
    else:
        w_s = (torch.rand((n_out, k_in // group_size), generator=g) * 0.001 + 0.0005).to(torch.bfloat16)
    return _CTW8Linear(w_q, w_s, group_size)


class _CTInProjShim(torch.nn.Module):
    """7-child RaonCTInProj stand-in with no permanent .weight (only optional .npu_panel)."""

    def __init__(self, dims: tuple[int, ...], seed: int = 0):
        super().__init__()
        self.pad = 0
        self.bias = None
        names = raon1_npu._PANEL_PROJS
        assert len(dims) == len(names)
        for i, (name, d) in enumerate(zip(names, dims)):
            if i < 4:
                setattr(self, name, _make_ct_w8(d, K, group_size=128, seed=seed + i))
            else:
                g = torch.Generator().manual_seed(seed + i)
                setattr(self, name, _Linear((torch.randn(d, K, generator=g) * 0.02).to(torch.bfloat16)))

    def full_weight(self) -> torch.Tensor:
        rows = []
        for name in raon1_npu._PANEL_PROJS:
            child = getattr(self, name)
            rows.append(child.dequant() if isinstance(child, _CTW8Linear) else child.weight.data)
        return torch.cat(rows, dim=0).contiguous()

    def forward(self, x: torch.Tensor):
        outs = [getattr(self, name)(x)[0] for name in raon1_npu._PANEL_PROJS]
        return torch.cat(outs, dim=-1), None


def test_env_switches_free_panels_and_oproj(monkeypatch):
    monkeypatch.delenv("STRIX_NPU_RAON_FREE_PANELS", raising=False)
    monkeypatch.delenv("STRIX_NPU_RAON_OPROJ", raising=False)
    assert raon1_npu.free_panels_enabled() is True
    assert raon1_npu.oproj_enabled() is False

    monkeypatch.setenv("STRIX_NPU_RAON_FREE_PANELS", "0")
    assert raon1_npu.free_panels_enabled() is False
    monkeypatch.setenv("STRIX_NPU_RAON_FREE_PANELS", "false")
    assert raon1_npu.free_panels_enabled() is False
    monkeypatch.setenv("STRIX_NPU_RAON_FREE_PANELS", "1")
    assert raon1_npu.free_panels_enabled() is True

    monkeypatch.setenv("STRIX_NPU_RAON_OPROJ", "1")
    assert raon1_npu.oproj_enabled() is True
    # targets() stays C++ compatible and still rejects o_proj in STRIX_NPU_RAON.
    with pytest.raises(ValueError):
        raon1_npu.targets("in_proj,o_proj")
    monkeypatch.setenv("STRIX_NPU_RAON_OPROJ", "0")
    assert raon1_npu.oproj_enabled() is False


def test_free_panels_after_open_policy():
    in_proj = types.SimpleNamespace(npu_panel=torch.zeros(64, K, dtype=torch.bfloat16))
    mlp_gu = types.SimpleNamespace(npu_panel=torch.zeros(80, K, dtype=torch.bfloat16))
    sh_gu = types.SimpleNamespace(npu_panel=torch.zeros(48, K, dtype=torch.bfloat16))
    model = types.SimpleNamespace(
        layers=[
            types.SimpleNamespace(
                self_attn=types.SimpleNamespace(in_proj=in_proj),
                mlp=types.SimpleNamespace(gate_up_proj=mlp_gu),
            ),
            types.SimpleNamespace(
                self_attn=types.SimpleNamespace(),
                moe=types.SimpleNamespace(shared_experts=types.SimpleNamespace(gate_up_proj=sh_gu)),
            ),
        ]
    )

    # free_split=False: shared panel is still always freed; in_proj and mlp stay.
    freed, nbytes = raon1_npu._free_panels_after_open(model, free_split=False)
    assert freed == 1
    assert nbytes == 48 * K * 2
    assert not hasattr(sh_gu, "npu_panel")
    assert hasattr(in_proj, "npu_panel") and hasattr(mlp_gu, "npu_panel")

    # free_split=True: in_proj and mlp panels are freed as well.
    freed2, nbytes2 = raon1_npu._free_panels_after_open(model, free_split=True)
    assert freed2 == 2
    assert nbytes2 == (64 + 80) * K * 2
    assert not hasattr(in_proj, "npu_panel") and not hasattr(mlp_gu, "npu_panel")


@pytest.mark.parametrize("n", [80, 100])
def test_shared_start_panel_free_and_overflow(monkeypatch, n):
    """Panel-free shared_start (no .weight, no .npu_panel) uses a 0-byte dummy
    tensor inside NpuRaon and falls back to mlp.gate_up_proj for overflow rows."""
    _reset_state(monkeypatch)
    torch.manual_seed(3)
    inter = 32
    gu = _make_ct_w8(2 * inter, K, group_size=128, seed=11)
    dn = _Linear(_bf16(K, inter, scale=0.02))

    class _CTMlp(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = gu
            self.down_proj = dn

        def act_fn(self, z):
            return torch.nn.functional.silu(z[:, :inter]) * z[:, inter:]

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_up_proj(x)[0]))[0]

    mlp = _CTMlp()
    assert raon1_npu._panel(mlp.gate_up_proj) is None
    x = _bf16(n, K)
    with raon_on_fake({5: gu.dequant()}, banks=2) as (raon, rt, fake):
        monkeypatch.setattr(raon1_npu._State, "rt_in", rt)
        monkeypatch.setattr(raon1_npu._State, "sh_cols", {5: 2 * inter})
        start = len(fake.log)
        finish = raon1_npu.shared_start(raon, 5, mlp, x, 48, 2)
        assert finish is not None
        assert "wait" not in _ops(fake, start)
        out = finish()
    ref = mlp(x)
    torch.testing.assert_close(out.float(), ref.float(), rtol=4e-2, atol=4e-2)
    if n > 96:
        # Overflow rows [96:n] ran directly through mlp.gate_up_proj on GPU.
        torch.testing.assert_close(out[96:], ref[96:], rtol=0, atol=0)


@pytest.mark.parametrize("free_env", ["1", "0"])
def test_open_frees_ct_panels_and_panel_free_split_project(monkeypatch, free_env):
    """STRIX_NPU_RAON_FREE_PANELS=1 frees all CT .npu_panel tensors right after
    _open() and runs panel-free split_project for in_proj + L0 dense mlp;
    =0 keeps in_proj/mlp .npu_panel while still freeing shared_experts."""
    _reset_state(monkeypatch)
    monkeypatch.setenv("STRIX_NPU_PCI", "0000:c5:00.0")
    monkeypatch.setenv("STRIX_NPU_RAON", "in_proj,shared,mlp")
    monkeypatch.setenv("STRIX_NPU_RAON_FREE_PANELS", free_env)
    monkeypatch.setenv("STRIX_NPU_RAON_OPROJ", "0")
    monkeypatch.setitem(raon1_mini._FORK, "moe", object())
    monkeypatch.setattr(raon1_npu.npu, "unavailable", lambda: None)
    monkeypatch.setattr(raon1_npu.npu, "util_blocks", lambda: None)
    monkeypatch.setattr(raon1_npu, "_SIZES_IN", (16, 32, 48))
    monkeypatch.setattr(raon1_npu, "_RATIO", 1.0)
    monkeypatch.setattr(raon1_npu, "_LAT", 0.0)
    monkeypatch.setattr(raon1_npu, "_COLD_AFTER", float("inf"))
    monkeypatch.setattr(raon1_npu, "_KEEPALIVE_MS", 0)
    monkeypatch.setattr(raon1_npu, "_rows_ok", lambda x: x.dim() == 2 and x.shape[1] == K and x.stride(1) == 1)
    monkeypatch.setitem(raon1_npu._ORIG, "rda", lambda self, h, pos: self.in_proj(h)[0])
    monkeypatch.setitem(raon1_npu._ORIG, "mlp", lambda self, z: self.forward(z))

    # 7-child CT in_proj whose total width (112) fits <= pitch, plus a wider
    # trailing-col check via monkeypatched pitch or direct _split_project_ct.
    in_proj = _CTInProjShim((16, 16, 16, 32, 16, 8, 8), seed=20)
    in_proj.npu_panel = in_proj.full_weight()
    mlp_gu = _make_ct_w8(96, K, group_size=128, seed=40)
    mlp_gu.npu_panel = mlp_gu.dequant()
    mlp_dn = _Linear(_bf16(K, 48, scale=0.02))
    sh_gu = _make_ct_w8(64, K, group_size=128, seed=50)
    sh_gu.npu_panel = sh_gu.dequant()
    sh_dn = _Linear(_bf16(K, 32, scale=0.02))

    class _MlpMod(torch.nn.Module):
        def __init__(self, gu_m, dn_m, inter):
            super().__init__()
            self.gate_up_proj = gu_m
            self.down_proj = dn_m
            self.inter = inter

        def act_fn(self, z):
            return torch.nn.functional.silu(z[:, : self.inter]) * z[:, self.inter:]

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_up_proj(x)[0]))[0]

    l0_attn = types.SimpleNamespace(in_proj=in_proj)
    l0_mlp = _MlpMod(mlp_gu, mlp_dn, 48)
    l1_moe = types.SimpleNamespace(shared_experts=_MlpMod(sh_gu, sh_dn, 32))
    model = types.SimpleNamespace(
        layers=[
            types.SimpleNamespace(is_rda=True, is_moe=False, self_attn=l0_attn, mlp=l0_mlp),
            types.SimpleNamespace(is_rda=False, is_moe=True, self_attn=types.SimpleNamespace(), moe=l1_moe),
        ]
    )

    fake = CppFake()
    with cpp_fake_device(fake):
        raon1_npu._open(model)
        assert not raon1_npu._failed()
        # Shared panel is ALWAYS freed.
        assert not hasattr(sh_gu, "npu_panel")
        if free_env == "1":
            assert not hasattr(in_proj, "npu_panel")
            assert not hasattr(mlp_gu, "npu_panel")
        else:
            assert hasattr(in_proj, "npu_panel")
            assert hasattr(mlp_gu, "npu_panel")

        # Exercise panel-free in_proj (including straddling child c_npu < total)
        # and dense mlp split_project on a step.
        torch.manual_seed(9)
        x = _bf16(64, K)
        raon = raon1_npu._State.raon
        assert raon.step_begin(64)
        raon1_npu._State.active = True
        try:
            # Test straddling column split (c_npu = 64 cuts inside g_proj [48:80],
            # leaving [64:80] of g_proj + f_a/b/rda_w [80:112] on GPU).
            children, pad = raon1_npu._ct_in_proj_children(in_proj, 112)
            assert children is not None and pad == 0
            out_in = raon1_npu._split_project_ct(
                raon, 0, in_proj, x, 112, 64, 32, "in", children=children, pad=pad,
            )
            ref_in = in_proj(x)[0]
            assert out_in is not None and out_in.shape == ref_in.shape
            torch.testing.assert_close(out_in[:32], ref_in[:32], rtol=0, atol=0)
            torch.testing.assert_close(out_in[32:, 64:], ref_in[32:, 64:], rtol=0, atol=0)
            torch.testing.assert_close(out_in.float(), ref_in.float(), rtol=5e-2, atol=8e-2)

            # Test single-linear L0 dense mlp panel-free split with trailing cols (c_npu=64 < 96).
            out_mlp = raon1_npu._split_project_ct(
                raon, raon1_npu._MLP_ID, mlp_gu, x, 96, 64, 32, "mlp", lin_kind="ct_w8g128",
            )
            ref_mlp = mlp_gu(x)[0]
            assert out_mlp is not None and out_mlp.shape == ref_mlp.shape
            torch.testing.assert_close(out_mlp[:32], ref_mlp[:32], rtol=0, atol=0)
            torch.testing.assert_close(out_mlp[32:, 64:], ref_mlp[32:, 64:], rtol=0, atol=0)
            torch.testing.assert_close(out_mlp.float(), ref_mlp.float(), rtol=5e-2, atol=8e-2)

            # Test actual rda_forward and mlp_forward hooks (panel-free when free_env=="1",
            # legacy NpuRaon.split_project when free_env=="0").
            out_rda_hook = raon1_npu.rda_forward(l0_attn, x, None)
            torch.testing.assert_close(out_rda_hook[:32], ref_in[:32], rtol=0, atol=0)
            torch.testing.assert_close(out_rda_hook.float(), ref_in.float(), rtol=5e-2, atol=8e-2)

            out_mlp_hook = raon1_npu.mlp_forward(l0_mlp, x)
            ref_mlp_full = l0_mlp(x)
            torch.testing.assert_close(out_mlp_hook[:32], ref_mlp_full[:32], rtol=0, atol=0)
            torch.testing.assert_close(out_mlp_hook.float(), ref_mlp_full.float(), rtol=5e-2, atol=5e-2)

            # Test shared_late panel-free.
            finish = raon1_npu.shared_late(l1_moe, x)
            assert finish is not None
            out_sh = finish()
            ref_sh = l1_moe.shared_experts(x)
            torch.testing.assert_close(out_sh.float(), ref_sh.float(), rtol=5e-2, atol=5e-2)
        finally:
            raon1_npu._State.active = False
        raon.step_end()


def test_oproj_spec_and_2chunk_weight_slicing():
    # BF16 [64, 2*K]
    w_bf16 = _bf16(64, 2 * K, scale=0.02)
    mod_bf16 = _Linear(w_bf16)
    mod_bf16.bias = None
    assert raon1_npu._oproj_spec(mod_bf16) == (64, 2 * K, "bf16")
    c0, c1 = raon1_npu._oproj_weight_chunks(mod_bf16, "bf16")
    assert c0.shape == (64, K) and c1.shape == (64, K)
    assert torch.equal(c0, w_bf16[:, :K]) and torch.equal(c1, w_bf16[:, K:])

    # CT W8A16 group-128 and channelwise (gs=0)
    for gs in (128, 0):
        mod_w8 = _make_ct_w8(64, 2 * K, group_size=gs, seed=70 + gs)
        assert raon1_npu._oproj_spec(mod_w8) == (64, 2 * K, f"ct_w8g{gs}")
        w0, w1 = raon1_npu._oproj_weight_chunks(mod_w8, f"ct_w8g{gs}")
        full = mod_w8.dequant()
        assert w0.shape == (64, K) and w1.shape == (64, K)
        assert torch.equal(w0, full[:, :K]) and torch.equal(w1, full[:, K:])

    # Ineligible shapes / bias / dtype
    mod_short = _Linear(_bf16(64, K))
    mod_short.bias = None
    assert raon1_npu._oproj_spec(mod_short) is None
    mod_biased = _Linear(_bf16(64, 2 * K))
    mod_biased.bias = torch.zeros(64, dtype=torch.bfloat16)
    assert raon1_npu._oproj_spec(mod_biased) is None
    mod_fp32 = _Linear(torch.zeros(64, 2 * K, dtype=torch.float32))
    mod_fp32.bias = None
    assert raon1_npu._oproj_spec(mod_fp32) is None


@pytest.mark.parametrize("fused, banks", [(True, 2), (False, 2), (False, 1)])
def test_oproj_2chunk_row_split_fused_and_unfused(monkeypatch, fused, banks):
    """STRIX_NPU_RAON_OPROJ=1 opens 2-chunk o_proj entries for BF16 and CT
    W8A16 layers, wraps o_proj.forward, and computes exact GPU rows + W8A8
    2-chunk NPU rows (fused 2-chunk epilogue, unfused, and 1-bank fallback)."""
    _reset_state(monkeypatch)
    monkeypatch.setenv("STRIX_NPU_PCI", "0000:c5:00.0")
    monkeypatch.setenv("STRIX_NPU_RAON", "in_proj")
    monkeypatch.setenv("STRIX_NPU_RAON_OPROJ", "1")
    monkeypatch.setenv("STRIX_NPU_RAON_BANKS", str(banks))
    if not fused:
        monkeypatch.setenv("STRIX_DISABLE", "npu_epilogue_fused")
    monkeypatch.setattr(raon1_npu.npu, "unavailable", lambda: None)
    monkeypatch.setattr(raon1_npu.npu, "util_blocks", lambda: None)
    monkeypatch.setattr(raon1_npu, "_SIZES_IN", (16, 32, 48))
    monkeypatch.setattr(raon1_npu, "_RATIO", 1.0)
    monkeypatch.setattr(raon1_npu, "_LAT", 0.0)
    monkeypatch.setattr(raon1_npu, "_COLD_AFTER", float("inf"))
    monkeypatch.setattr(raon1_npu, "_KEEPALIVE_MS", 0)
    monkeypatch.setattr(
        raon1_npu, "_oproj_rows_ok", lambda x: x.dim() == 2 and x.shape[1] == 2 * K and x.stride(1) == 1
    )

    op_bf16 = _Linear(_bf16(64, 2 * K, scale=0.02))
    op_bf16.bias = None
    op_w8 = _make_ct_w8(64, 2 * K, group_size=128, seed=91)
    model = types.SimpleNamespace(
        layers=[
            types.SimpleNamespace(is_rda=False, is_moe=False, self_attn=types.SimpleNamespace(o_proj=op_bf16)),
            types.SimpleNamespace(is_rda=False, is_moe=True, self_attn=types.SimpleNamespace(o_proj=op_w8)),
        ]
    )

    torch.manual_seed(17)
    x = _bf16(64, 2 * K)
    ref_bf16 = op_bf16(x)[0].clone()
    ref_w8 = op_w8(x)[0].clone()

    fake = CppFake()
    with cpp_fake_device(fake):
        raon1_npu._open(model)
        assert not raon1_npu._failed()
        assert len(raon1_npu._State.oproj_info) == 2
        assert (raon1_npu._OPROJ_ID, npu.GDN_IN) in raon1_npu._State.rt_in.live
        assert (raon1_npu._OPROJ_ID + 1, npu.GDN_IN) in raon1_npu._State.rt_in.live
        assert (raon1_npu._OPROJ_ID + 2, npu.GDN_IN) in raon1_npu._State.rt_in.live
        assert (raon1_npu._OPROJ_ID + 3, npu.GDN_IN) in raon1_npu._State.rt_in.live
        if fused:
            assert raon1_npu._State.fused_ok is True
        else:
            assert raon1_npu._State.fused_ok is False

        # Inactive step keeps exact GPU path with zero NPU kicks.
        start_inactive = len(fake.log)
        torch.testing.assert_close(op_bf16(x)[0], ref_bf16, rtol=0, atol=0)
        assert _ops(fake, start_inactive) == []

        # Active step uses 2-chunk row-split (prog = full_rows(64, (16,32,48)) = 48 -> r=16, s=48).
        raon = raon1_npu._State.raon
        assert raon.step_begin(64)
        s = raon.prog()
        assert s == 48
        r = 64 - s
        raon1_npu._State.active = True
        try:
            start = len(fake.log)
            out_bf16, _ = op_bf16(x)
            out_w8, _ = op_w8(x)
            ops = _ops(fake, start)
        finally:
            raon1_npu._State.active = False
        raon.step_end()

        assert ops.count("kick") == 4
        assert ops.count("wait") == 4
        assert ops.count("retire") == 4
        # GPU rows [0:r] are bit-exact; NPU rows [r:n] match within W8A8 error.
        torch.testing.assert_close(out_bf16[:r], ref_bf16[:r], rtol=0, atol=0)
        torch.testing.assert_close(out_bf16.float(), ref_bf16.float(), rtol=6e-2, atol=1e-1)
        torch.testing.assert_close(out_w8[:r], ref_w8[:r], rtol=0, atol=0)
        torch.testing.assert_close(out_w8.float(), ref_w8.float(), rtol=6e-2, atol=1e-1)


def test_panel_tee_l0_dense_mlp(monkeypatch):
    """panel_tee + finalize_panels builds L0 dense mlp.gate_up_proj.npu_panel
    from raw CT W4/W8 packed tensors when STRIX_NPU_RAON includes mlp, and
    skips it under default STRIX_NPU_RAON=in_proj,shared."""
    monkeypatch.setattr(raon1_npu.npu, "util_blocks", lambda: None)

    n_half = 32
    g = torch.Generator().manual_seed(123)
    # Gate: W4 packed int32 [n_half, K/8] + bf16 scale [n_half, K/32]
    gate_packed = torch.randint(-2**31, 2**31 - 1, (n_half, K // 8), dtype=torch.int32, generator=g)
    gate_scale = (torch.rand((n_half, K // 32), generator=g) * 0.02 + 0.005).to(torch.bfloat16)
    gate_shape = torch.tensor([n_half, K], dtype=torch.int64)
    # Up: W8 packed int32 [n_half, K/4] + bf16 scale [n_half, K/128]
    up_packed = torch.randint(-2**31, 2**31 - 1, (n_half, K // 4), dtype=torch.int32, generator=g)
    up_scale = (torch.rand((n_half, K // 128), generator=g) * 0.01 + 0.005).to(torch.bfloat16)
    up_shape = torch.tensor([n_half, K], dtype=torch.int64)

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._p = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16), requires_grad=False)
            gu = types.SimpleNamespace(bias=None)  # no .weight -> CT module
            self.model = types.SimpleNamespace(
                layers=[
                    types.SimpleNamespace(
                        is_rda=False,
                        is_moe=False,
                        self_attn=types.SimpleNamespace(),
                        mlp=types.SimpleNamespace(gate_up_proj=gu),
                    )
                ]
            )

    stream = [
        ("model.layers.0.mlp.gate_proj.weight_packed", gate_packed),
        ("model.layers.0.mlp.gate_proj.weight_scale", gate_scale),
        ("model.layers.0.mlp.gate_proj.weight_shape", gate_shape),
        ("model.layers.0.mlp.up_proj.weight_packed", up_packed),
        ("model.layers.0.mlp.up_proj.weight_scale", up_scale),
        ("model.layers.0.mlp.up_proj.weight_shape", up_shape),
    ]

    # Default targets (in_proj,shared): L0 mlp is not teed.
    monkeypatch.setenv("STRIX_NPU_RAON", "in_proj,shared")
    m0 = _DummyModel()
    assert raon1_npu.panel_tee(m0, iter(stream)) is None

    # With mlp enabled: panel_tee + finalize_panels attaches fused bf16 .npu_panel.
    monkeypatch.setenv("STRIX_NPU_RAON", "in_proj,shared,mlp")
    m1 = _DummyModel()
    tee = raon1_npu.panel_tee(m1, iter(stream))
    assert tee is not None
    consumed = list(tee)
    assert len(consumed) == len(stream)
    built = raon1_npu.finalize_panels(m1, tee)
    assert built == 1
    panel = m1.model.layers[0].mlp.gate_up_proj.npu_panel
    expected = torch.cat(
        [
            raon1_npu._dequant_packed(gate_packed, gate_scale, gate_shape),
            raon1_npu._dequant_packed(up_packed, up_scale, up_shape),
        ],
        dim=0,
    )
    assert panel.shape == (2 * n_half, K) and panel.dtype == torch.bfloat16
    assert torch.equal(panel, expected)
