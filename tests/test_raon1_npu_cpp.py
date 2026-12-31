# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini's NPU prefill (strix_vllm.models.raon1.npu on
torch.classes.strix.NpuRaon) against the frozen Python version
(tests/legacy_npu/raon1_npu.py): the same steps through the copy on
fakelib.FakeLib and through the live module on strix_testing's C++ fake give
the same library call log, the same pack / epilogue calls, the same outputs,
the same log records and the same speed factor. CPU only.

The model is a stand-in with Raon's hook points: RDA layers (in_proj, row
split), a dense layer (mlp gate_up, row split, STRIX_NPU_RAON=...,mlp) and MoE
layers (shared-expert gate_up, overlapped); its forward calls the module's
rda_forward / mlp_forward / shared_late as the real layers do."""

from __future__ import annotations

import contextlib
import logging
import types

import pytest
import torch

import legacy_npu
from npu_fake_cpp import CppFake, cpp_fake_device
from strix_vllm import npu as live_npu
from strix_vllm.models.raon1 import mini as raon1_mini
from strix_vllm.models.raon1 import npu as live

K = 2560
SIZES = (16, 32, 48)


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for var in ("STRIX_NPU_SHIFT", "STRIX_NPU_DIAG", "STRIX_NPU_WATCHDOG_MS", "STRIX_NPU_RAON_BANKS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("STRIX_NPU_PCI", "0000:c5:00.0")
    monkeypatch.setenv("STRIX_NPU_RAON", "in_proj,shared,mlp")
    monkeypatch.setenv("STRIX_NPU_RAON_HADAMARD", "0")
    monkeypatch.setitem(raon1_mini._FORK, "moe", object())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())


class Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.got: list[tuple[int, str]] = []

    def emit(self, r):
        self.got.append((r.levelno, r.getMessage()))


def _bf16(g, *shape, scale=1.0):
    return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)


class Lin(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)
        self.bias = None

    def forward(self, x):
        return x @ self.weight.t(), None


class Mlp(torch.nn.Module):
    """SiTU-GLU shape of Raon1MiniMLP (silu-and-mul stands in for SiTU)."""

    def __init__(self, g, inter):
        super().__init__()
        self.gate_up_proj = Lin(_bf16(g, 2 * inter, K, scale=0.02))
        self.down_proj = Lin(_bf16(g, K, inter, scale=0.02))
        self.inter = inter

    def act_fn(self, gu):
        return torch.nn.functional.silu(gu[:, : self.inter]) * gu[:, self.inter:]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)[0]))[0]


def make_model(seed=0):
    """Layers 0 (RDA + dense MLP), 1 (RDA + MoE), 2 (MLA + MoE), 3 (RDA + MoE)."""
    g = torch.Generator().manual_seed(seed)
    layers = []
    for i, (rda, moe) in enumerate(((True, False), (True, True), (False, True), (True, True))):
        layer = types.SimpleNamespace(is_rda=rda, is_moe=moe, idx=i)
        layer.self_attn = types.SimpleNamespace(in_proj=Lin(_bf16(g, 72, K, scale=0.02)))
        if moe:
            layer.moe = types.SimpleNamespace(shared_experts=Mlp(g, 24))
        else:
            layer.mlp = Mlp(g, 40)
        layers.append(layer)
    return types.SimpleNamespace(layers=layers)


def install(mod, monkeypatch, keepalive=True, wake_ms=0.5):
    """Raon's module constants for small CPU programs, and the stand-in
    model's original forwards."""
    monkeypatch.setattr(mod, "_SIZES_IN", SIZES)
    monkeypatch.setattr(mod, "_RATIO", 1.0)
    monkeypatch.setattr(mod, "_LAT", 0.0)
    monkeypatch.setattr(mod, "_MIN_TOKENS", 16)
    monkeypatch.setattr(mod, "_WAKE_MS", wake_ms)
    monkeypatch.setattr(mod, "_COLD_AFTER", 0.0)
    monkeypatch.setattr(mod, "_KEEPALIVE_MS", 2000 if keepalive else 0)
    monkeypatch.setattr(mod, "_STATS", "")
    monkeypatch.setattr(mod, "_rows_ok", lambda x: x.dim() == 2 and x.shape[1] == K and x.stride(1) == 1)
    outs: list[torch.Tensor] = []

    def rda(self, h, positions):
        outs.append(self.in_proj(h)[0].clone())
        return h

    def mlp(self, x):
        return Mlp.forward(self, x)

    def model(self, input_ids, positions, inputs_embeds=None):
        h = inputs_embeds
        for layer in self.layers:
            if layer.is_rda:
                h = mod.rda_forward(layer.self_attn, h, positions)
            if layer.is_moe:
                finish = mod.shared_late(layer.moe, h)
                y = finish() if finish is not None else layer.moe.shared_experts(h)
            else:
                y = mod.mlp_forward(layer.mlp, h)
            outs.append(y.clone())
            h = (h.float() + 0.1 * y.float()).to(torch.bfloat16)
        return h

    monkeypatch.setitem(mod._ORIG, "rda", rda)
    monkeypatch.setitem(mod._ORIG, "mlp", mlp)
    monkeypatch.setitem(mod._ORIG, "model", model)
    return outs


def reset_live(monkeypatch):
    s = live._State
    for k, v in (("opened", False), ("failed", False), ("rt_in", None), ("raon", None), ("active", False)):
        monkeypatch.setattr(s, k, v)
    for k in ("in_ids", "mlp_ids", "sh_ids"):
        monkeypatch.setattr(s, k, {})


def slow_of(mod) -> float | None:
    """The speed factor while the NPU is on."""
    if failed_of(mod):
        return None
    return mod._State.slow if hasattr(mod._State, "slow") else mod._State.raon.slow()


def failed_of(mod) -> bool:
    return mod._State.failed if not hasattr(mod, "_failed") else mod._failed()


def run_steps(mod, model, outs, steps, fake, faults=None):
    """steps: row counts; faults: {step index: fail key}. Returns per step
    the output, or (error type, text), and the state after it."""
    got = []
    g = torch.Generator().manual_seed(7)
    for i, n in enumerate(steps):
        if faults and i in faults:
            fake.fail[faults[i]] = f"injected {faults[i]} failure"
        h = _bf16(g, n, K)
        pos = torch.arange(n)
        outs.clear()
        try:
            r = mod.model_forward(model, None, pos, h)
            got.append(("ok", r.clone(), [o for o in outs]))
        except Exception as e:  # noqa: BLE001
            got.append((type(e).__name__, str(e)))
        slow = slow_of(mod)
        got.append(("state", None if slow is None else round(slow, 12), failed_of(mod)))
    return got


def both(monkeypatch, steps, faults=None, **kw):
    lg = [
        logging.getLogger("vllm.strix_vllm.raon1_npu"),
        logging.getLogger("vllm.strix_vllm.models.raon1.npu"),
        logging.getLogger("vllm.strix_vllm.npu"),
    ]
    res = []
    old_npu = legacy_npu.load("npu")
    old = legacy_npu.load("raon1_npu", fresh=True)
    reset_live(monkeypatch)
    for mod, fake, ctx in ((old, legacy_npu.FakeLib(), lambda f: legacy_npu.fake_device(f, old_npu)),
                           (live, CppFake(), cpp_fake_device)):
        outs = install(mod, monkeypatch, **kw)
        rec = Records()
        levels = [logger.level for logger in lg]
        for logger in lg:
            logger.addHandler(rec)
            logger.setLevel(logging.DEBUG)
        try:
            with ctx(fake):
                got = run_steps(mod, make_model(), outs, steps, fake, faults)
        finally:
            for logger, level in zip(lg, levels):
                logger.removeHandler(rec)
                logger.setLevel(level)
        res.append((fake.log, got, rec.got))
    (lo, go, ro), (ln, gn, rn) = res
    if faults and any(v == "chain" for v in faults.values()):
        # Live raon1/npu.py explicitly closes the runtime on chain failure.
        assert ln == lo + [("close",)]
    else:
        assert lo == ln
    # Live raon1/npu.py logs the active Hadamard rotation mode in its banner.
    assert ro == [(lvl, msg.replace(", hadamard=0", "")) for lvl, msg in rn]
    assert len(go) == len(gn)
    for a, b in zip(go, gn):
        assert a[0] == b[0], (a[:2], b[:2])
        if a[0] == "ok":
            assert torch.equal(a[1], b[1])
            assert len(a[2]) == len(b[2]) and all(torch.equal(x, y) for x, y in zip(a[2], b[2]))
        else:
            assert a == b
    return lo, go, ro


def test_steps_with_keepalive(monkeypatch):
    log, got, rec = both(monkeypatch, [64, 40, 48, 16, 8, 100])
    kinds = [e[0] for e in log]
    assert kinds.count("open") == 1 and "kick" in kinds and "epilogue" in kinds
    assert ("keepalive", 2000) in log
    assert any("npu prefill on (Raon-1-mini): 3 RDA in_proj, 1 dense MLP gate_up" in m for _, m in rec)
    assert [g[0] for g in got[::2]] == ["ok"] * 6
    assert {g[1] for g in got[1::2]} != {1.0}  # the speed factor adapted


def test_cold_steps_wake_and_keep_the_first_layer_on_the_gpu(monkeypatch):
    log, got, _ = both(monkeypatch, [64, 64, 40], keepalive=False)
    assert ("keepalive", 2000) not in log
    assert sum(e[0] == "wait" for e in log) >= 3


def test_refused_kick_turns_the_npu_off(monkeypatch):
    _, got, rec = both(monkeypatch, [64, 64, 64], faults={1: "kick"})
    assert any(lvl == logging.ERROR and m == "libstrix: npu prefill off after a refused kick: strix-npu kick: injected kick failure"
               for lvl, m in rec)
    assert got[3] == ("state", got[3][1], True)


def test_failed_chain_raises_after_the_step(monkeypatch):
    _, got, rec = both(monkeypatch, [64, 64, 64], faults={1: "chain"})
    assert got[2] == ("RuntimeError", "strix-npu chain: injected chain failure")
    assert any(m == "libstrix: npu prefill off after a failed NPU chain: strix-npu chain: injected chain failure"
               for _, m in rec)


def test_chain_failing_in_a_cold_step(monkeypatch):
    _, got, rec = both(monkeypatch, [64, 64, 64], faults={1: "chain"}, keepalive=False)
    assert any(lvl == logging.ERROR and "npu prefill off after" in m for lvl, m in rec)


def test_failed_open(monkeypatch):
    _, got, rec = both(monkeypatch, [64, 64], faults={0: "open"})
    assert any(lvl == logging.WARNING and m.startswith("libstrix: npu prefill off: strix-npu open: injected")
               for lvl, m in rec)
    assert [g[0] for g in got[::2]] == ["ok", "ok"]


# ---- the policies -----------------------------------------------------------------


def test_split_rows_and_targets_match_the_copy():
    old = legacy_npu.load("raon1_npu")
    for n in range(0, 9000, 37):
        for ratio, lat in ((0.95, 300), (0.6, 0), (1.4, 300), (1.0, 760), (20.0, 300)):
            for cols in ((16800, 20688, 16800), (64, 100, 64), (2176, 2176, 16800)):
                kw = dict(npu_cols=cols[0], total_cols=cols[1], pitch=cols[2], ratio=ratio, lat=lat)
                assert old.split_rows(n, old._SIZES_IN, **kw) == live.split_rows(n, live._SIZES_IN, **kw)
                assert old.split_rows(n, SIZES, **kw) == live.split_rows(n, SIZES, **kw)
        assert old.full_rows(n, old._SIZES_IN) == live.full_rows(n, live._SIZES_IN)
    for raw in ("", "in_proj", " in_proj , mlp ", "shared,,", "in_proj,o_proj", "x,y", ",", None):
        a = b = None
        try:
            a = ("ok", old.targets(raw))
        except ValueError as e:
            a = ("ValueError", str(e))
        try:
            b = ("ok", live.targets(raw))
        except ValueError as e:
            b = ("ValueError", str(e))
        assert a == b, raw


def test_split_rows_defaults_follow_the_module(monkeypatch):
    kw = dict(npu_cols=16800, total_cols=20688, pitch=16800)
    assert live.split_rows(2048, live._SIZES_IN, **kw) == 896
    monkeypatch.setattr(live, "_LAT", 10_000.0)
    assert live.split_rows(2048, live._SIZES_IN, **kw) == 0


def test_raon_class_is_registered():
    assert hasattr(torch.classes.strix, "NpuRaon")
    assert live_npu.NpuRuntime is not None
