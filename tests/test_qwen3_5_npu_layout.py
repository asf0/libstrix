# SPDX-License-Identifier: GPL-3.0-only
"""Qwen3.8-27B NPU prefill (strix_vllm.models.qwen3_5.npu): one runtime holding both K
halves (four banks) against one runtime per half (STRIX_NPU_HALF_RUNTIMES=1).

No NPU or GPU: the runtimes are strix_testing's C++ fake (tests/npu_fake_cpp.py),
which does the chain's arithmetic exactly (int8 codes per row and per column,
exact integer sums, the shift with rounding and int16 saturation), with
fakelib's fp32 epilogue and its accumulate, and "cuda" tensors on the CPU.
With the same shift on both halves the two layouts give the same bytes.
tests/test_npu_qwen_cpp.py compares both layouts call for call with the
frozen Python copy."""

from __future__ import annotations

import json
import math

import pytest
import torch

import strix
from npu_fake_cpp import CppFake, cpp_fake_device
from strix_vllm import npu
from strix_vllm.models.qwen3_5 import npu as q35

K = npu.K
N_LIVE = 40  # output columns of a fake layer (16,480 in the model)
SIZES = (16, 32, 48)


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    """The small CPU GEMMs here run 400x slower with a thread per core while
    other test containers share the cores."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(q35, "_SIZES", SIZES)
    monkeypatch.setattr(q35, "_ROWS_MAX", SIZES[-1])
    monkeypatch.setattr(q35, "_GPU_ONLY", False)
    monkeypatch.setattr(q35._State, "runtimes", None)
    monkeypatch.setattr(q35._State, "layers", set())
    monkeypatch.setattr(q35._State, "groups", {})
    monkeypatch.delenv("STRIX_NPU_SHIFT", raising=False)
    strix._C.npu_qwen_reset_switches(0, True)
    f = CppFake()
    with cpp_fake_device(f):
        yield f


def _weights(seed=0, scale1=1.0):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for idx in (1, 2, 5):
        w = torch.randn(N_LIVE, 2 * K, generator=g)
        w[:, K:] *= scale1
        out[idx] = w.to(torch.bfloat16)
    return out


def _run(fake, weights, half_runtimes):
    """Open (with the warm-up), then per layer and bank a step's kick and
    assemble at k < m and k == m; returns the outputs, log and runtimes."""
    del fake.log[:]
    rts = q35.open_runtimes({i: (lambda w=w: w) for i, w in weights.items()}, pci="0000:00:00.0",
                            half_runtimes=half_runtimes)
    q35._State.runtimes = rts
    ws_cols = (N_LIVE - 8, 8)  # [qkvz | ba] split of the fused weight
    outs = []
    g = torch.Generator().manual_seed(7)
    for idx, w in weights.items():
        ws = (w[: ws_cols[0]], w[ws_cols[0]:])
        for m, k in ((48, 48), (40, 32), (20, 16)):
            for bank in (0, 1):
                x = (torch.randn(m, 2 * K, generator=g) * 0.5).to(torch.bfloat16)
                seqs = q35._kick(x[:k], idx, bank)
                outs.append(q35._assemble(ws, x, k, seqs, bank))
    return outs, list(fake.log), rts


def test_one_runtime_layout(fake):
    rts = q35.open_runtimes({1: _weights()[1]}, pci="p", half_runtimes=False)
    assert len(rts) == 1 and rts[0].banks == 4
    assert sorted(layer for layer, _ in rts[0].live) == [1, 1 + q35._HALF1]
    assert q35._halves(rts) == ((rts[0], 0, 2, 0), (rts[0], q35._HALF1, 2, 1))
    two = q35.open_runtimes({1: _weights()[1]}, pci="p", half_runtimes=True)
    assert [rt.banks for rt in two] == [2, 2]
    assert q35._halves(two) == ((two[0], 0, 1, 0), (two[1], 0, 1, 0))
    assert q35._group(rts).size() == 2 and q35._group(two).size() == 2


def test_default_follows_the_env_switch(fake, monkeypatch):
    monkeypatch.setattr(q35, "_HALF_RUNTIMES", False)
    assert len(q35.open_runtimes({1: _weights()[1]}, pci="p")) == 1
    monkeypatch.setattr(q35, "_HALF_RUNTIMES", True)
    assert len(q35.open_runtimes({1: _weights()[1]}, pci="p")) == 2


def test_each_fused_weight_built_once(fake):
    calls = []

    def lazy(w):
        def get():
            calls.append(1)
            return w
        return get

    ws = _weights()
    q35.open_runtimes({i: lazy(w) for i, w in ws.items()}, pci="p", half_runtimes=False)
    assert len(calls) == len(ws)
    calls.clear()
    q35.open_runtimes({i: lazy(w) for i, w in ws.items()}, pci="p", half_runtimes=True)
    assert len(calls) == 2 * len(ws)


@pytest.mark.parametrize("shift", ["9", "11"])
def test_same_bytes_with_the_same_shift(fake, monkeypatch, shift):
    monkeypatch.setenv("STRIX_NPU_SHIFT", shift)
    weights = _weights()
    out2, log2, rts2 = _run(fake, weights, True)
    out1, log1, rts1 = _run(fake, weights, False)
    assert [rt.shift for rt in rts2] == [{npu.GDN_IN: int(shift)}] * 2
    assert rts1[0].shift == {npu.GDN_IN: int(shift)}
    # the same chains, half for half: as many kicks, epilogues and retires
    for op in ("kick", "epilogue", "retire", "pack_a"):
        assert sum(e[0] == op for e in log1) == sum(e[0] == op for e in log2), op
    assert len(out1) == len(out2)
    for a, b in zip(out1, out2):
        for p, q in zip(a, b):
            assert torch.equal(p, q)


def test_automatic_shift_is_the_larger_half(fake):
    """Unset STRIX_NPU_SHIFT: each runtime takes the smallest shift that cannot
    saturate over its layers, so one runtime gets the larger of the halves'."""
    weights = _weights()
    for w in weights.values():
        w[:, : K - 64] = 0  # half 0: 64 non-zero codes per output column, a small L1
    _, _, rts2 = _run(fake, weights, True)
    _, _, rts1 = _run(fake, weights, False)
    s0, s1 = (rt.shift[npu.GDN_IN] for rt in rts2)
    assert s0 < s1
    assert rts1[0].shift[npu.GDN_IN] == max(s0, s1)


def test_runtime_switches(fake):
    weights = _weights()
    strix._C.npu_qwen_reset_switches(0, True)
    _run(fake, weights, True)
    two = q35._runtime_switches()
    strix._C.npu_qwen_reset_switches(0, True)
    _run(fake, weights, False)
    assert two > 0
    assert q35._runtime_switches() == 0


def test_stats_line(fake, monkeypatch, tmp_path):
    path = tmp_path / "stats.jsonl"
    monkeypatch.setattr(q35, "_STATS", str(path))
    weights = _weights()
    for half_runtimes in (True, False):
        strix._C.npu_qwen_reset_switches(0, True)
        rts = q35.open_runtimes(weights, pci="p", half_runtimes=half_runtimes)
        q35._State.runtimes = rts
        q35._group().set_last_chunk(0)  # as after a step's wake kick on half 0's runtime
        st = q35._stats_begin()
        x = torch.zeros(48, 2 * K, dtype=torch.bfloat16)
        for bank in (0, 1):
            seqs = q35._kick(x[: SIZES[bank]], 1, bank)
            q35._assemble((weights[1],), x, SIZES[bank], seqs, bank)
        q35._stats_end(st, 48, 16)
    two, one = (json.loads(s) for s in path.read_text().splitlines())
    assert two["runtimes"] == 2 and one["runtimes"] == 1
    # The warm-up left every runtime on its 48-row program. Two runtimes:
    # kicks A16 B16 A32 B32 -> 3 switches between runtimes, and each runtime
    # changes row count twice (48 -> 16 -> 32). One runtime: h0 16, h1 16,
    # h0 32, h1 32 -> two changes of program, none between runtimes.
    assert (two["runtime_switches"], two["context_switches"], two["switches"]) == (3, 4, 7)
    assert (one["runtime_switches"], one["context_switches"], one["switches"]) == (0, 2, 2)
    assert math.isfinite(one["wall_ms"]) and one["tokens"] == 48 and one["bank_a"] == 16
