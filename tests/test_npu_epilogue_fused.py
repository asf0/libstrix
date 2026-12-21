# SPDX-License-Identifier: GPL-3.0-only
"""NPU-7, the fused chain epilogue (strix::npu_chain_epilogue_fused,
csrc/dispatch/npu_epilogue.{h,cpp}): CPU only.

- The op's CPU reference against the sequence of npu_chain_apply_epilogue_ptr
  calls it replaces (fakelib's CPU epilogue at the dispatcher, Tensor.copy_'s
  rounding): bit for bit on random C16, scales from subnormal to overflow,
  every shift, accumulate, K chunks folded, several tiles, strided outputs.
- The argument checks.
- NpuGroup (Flash-Next and both 27B layouts) and NpuRaon (shared expert in
  three chunks) with set_fused(True, allow_cpu=True) on the C++ fake give the
  tensors and log records of the unfused path, with fewer epilogue calls;
  STRIX_NPU_DIAG reads the same chains.
- The switch: STRIX_DISABLE=npu_epilogue_fused, and no fused path on a CPU
  runtime unless allowed.

The GPU kernel (csrc/npu_gpu/chain_epilogue_fused.hip) against the unfused
GPU kernel: tests/test_npu_epilogue_fused_gpu.py."""

from __future__ import annotations

import logging
import re

import pytest
import torch

import legacy_npu
import strix
import test_npu_qwen_cpp as tq
from npu_fake_cpp import CppFake, cpp_fake_device
from strix_vllm import npu
from strix_vllm.models.qwen3_5 import npu as live35
from strix_vllm.models.qwen4 import npu as live4

OPS = torch.ops.strix
TILE = 7


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture
def unfused():
    """npu_chain_apply_epilogue_ptr on the CPU (fakelib's kernel), over host tensors."""
    fake = CppFake()
    with legacy_npu.fakelib.chain_ops(fake):
        yield fake


def _src(g, rows, pitch, scale_lo=-30, scale_hi=30):
    c = torch.randint(-32768, 32768, (rows, pitch), generator=g, dtype=torch.int32).to(torch.int16)
    c[0, :4] = torch.tensor([32767, -32768, 0, 1], dtype=torch.int16)
    a = torch.exp2(torch.randint(scale_lo, scale_hi, (rows,), generator=g).float()) * \
        (torch.rand(rows, generator=g) + 0.5)
    b = torch.exp2(torch.randint(scale_lo, scale_hi, (pitch,), generator=g).float()) * \
        (torch.rand(pitch, generator=g) + 0.5)
    return c, a, b


def _unfused(c, shift, a, b, out, rows, n, c_col, accumulate):
    OPS.npu_chain_apply_epilogue_ptr(c.data_ptr(), c.numel() * 2, c.shape[1], shift, a, b, rows, n, c_col=c_col,
                                     out=out, accumulate=accumulate)


def _fused(srcs, outs, tiles, clamp_scale=0.0):
    OPS.npu_chain_epilogue_fused([c.data_ptr() for c, *_ in srcs], [c.numel() * 2 for c, *_ in srcs],
                                 [c.shape[1] for c, *_ in srcs], [s for _, s, _, _ in srcs],
                                 [a for *_, a, _ in srcs], [b for *_, b in srcs], outs, tiles,
                                 clamp_scale=clamp_scale)


def _same(x, y):
    nx, ny = torch.isnan(x.float()), torch.isnan(y.float())
    assert torch.equal(nx, ny)
    assert torch.equal(x.view(torch.int16)[~nx], y.view(torch.int16)[~ny])


@pytest.mark.parametrize("shift", [0, 7, 15, 31])
@pytest.mark.parametrize("chunks", [1, 2, 3])
def test_folded_chunks_equal_the_unfused_sequence(unfused, shift, chunks):
    g = torch.Generator().manual_seed(shift * 10 + chunks)
    rows, pitch = 37, 96
    srcs = [(*_src(g, rows, pitch),) for _ in range(chunks)]
    srcs = [(c, shift, a, b) for c, a, b in srcs]
    widths = [(0, 40), (40, 13), (53, 43)]  # (c_col, n): odd widths and offsets
    base = [torch.randn(rows + 3, n + 5, generator=g).to(torch.bfloat16) for _, n in widths]
    for accumulate in (False, True):
        want = [t.clone() for t in base]
        for j, (c_col, n) in enumerate(widths):
            dst = want[j][1:1 + rows, 2:2 + n]  # strided rows, offset columns
            for k, (c, s, a, b) in enumerate(srcs):
                _unfused(c, s, a, b, dst, rows, n, c_col, accumulate or k > 0)
        got = [t.clone() for t in base]
        outs = [got[j][1:1 + rows, 2:2 + n] for j, (_, n) in enumerate(widths)]
        tiles = []
        for j, (c_col, n) in enumerate(widths):
            tiles += [j, rows, n, c_col, int(accumulate), 0, chunks]
        _fused(srcs, outs, tiles)
        for x, y in zip(want, got):
            _same(x, y)


def test_tiles_with_their_own_sources(unfused):
    """The shared-expert form: one source per tile, rows stacked."""
    g = torch.Generator().manual_seed(5)
    rows = [16, 16, 9]
    srcs = [(c, 11, a, b) for c, a, b in (_src(g, r, 64) for r in rows)]
    want = torch.zeros(sum(rows), 64, dtype=torch.bfloat16)
    got = want.clone()
    lo = 0
    tiles, outs = [], []
    for i, ((c, s, a, b), r) in enumerate(zip(srcs, rows)):
        _unfused(c, s, a, b, want[lo:lo + r], r, 64, 0, False)
        outs.append(got[lo:lo + r])
        tiles += [i, r, 64, 0, 0, i, 1]
        lo += r
    _fused(srcs, outs, tiles)
    _same(want, got)


def test_extremes(unfused):
    """Subnormal products, overflow to Inf, and NaN scales (a poisoned row)."""
    g = torch.Generator().manual_seed(9)
    c, a, b = _src(g, 8, 32, scale_lo=-140, scale_hi=120)
    a[3] = float("nan")
    b[5] = 0.0
    srcs = [(c, 31, a, b), (c.flip(0).contiguous(), 0, a.flip(0).contiguous(), b)]
    want = torch.zeros(8, 32, dtype=torch.bfloat16)
    got = want.clone()
    for k, (cc, s, aa, bb) in enumerate(srcs):
        _unfused(cc, s, aa, bb, want, 8, 32, 0, k > 0)
    _fused(srcs, [got], [0, 8, 32, 0, 0, 0, 2])
    _same(want, got)
    assert torch.isinf(want.float()).any() and torch.isnan(want.float()).any()


def test_empty_tiles_are_skipped(unfused):
    g = torch.Generator().manual_seed(1)
    c, a, b = _src(g, 4, 16)
    out = torch.full((4, 16), 3.0, dtype=torch.bfloat16)
    _fused([(c, 0, a, b)], [out], [0, 0, 16, 0, 0, 0, 1, 0, 4, 0, 0, 0, 0, 1])
    assert torch.equal(out, torch.full((4, 16), 3.0, dtype=torch.bfloat16))


@pytest.mark.parametrize("change, msg", [
    (lambda a: a.update(shifts=[32]), "shift 32 outside 0..31"),
    (lambda a: a.update(pitches=[0]), "pitch 0 must be positive"),
    (lambda a: a.update(tiles=[0, 4, 16, 1, 0, 0, 1]), "c_col + n = 17 past pitch 16"),
    (lambda a: a.update(tiles=[0, 4, 16, 0, 0, 0, 2]), "folds sources 0..1 of 1"),
    (lambda a: a.update(tiles=[1, 4, 16, 0, 0, 0, 1]), "tile 0 names out 1"),
    (lambda a: a.update(tiles=[0, 4, 16, 0, 0, 0]), "7 ints per tile"),
    (lambda a: a.update(tiles=[0, 5, 16, 0, 0, 0, 1]), "outside out"),
    (lambda a: a.update(c_lens=[10]), "smaller than rows x pitch"),
    (lambda a: a.update(tiles=[0, 1, 1, 0, 0, 0, 1] * 17), "at most 16 tiles"),
    (lambda a: a.update(outs=[torch.zeros(4, 16)]), "bf16 2-D tensor"),
    (lambda a: a.update(b_scales=[torch.ones(16, dtype=torch.float64)]), "b_scale must be"),
    (lambda a: a.update(c_ptrs=[1]), "2-byte aligned"),
    (lambda a: a.update(clamp_scale=-1.0), "clamp_scale must be finite and >= 0"),
])
def test_argument_checks(change, msg):
    c = torch.zeros(4, 16, dtype=torch.int16)
    args = dict(c_ptrs=[c.data_ptr()], c_lens=[c.numel() * 2], pitches=[16], shifts=[0],
                a_scales=[torch.ones(4)], b_scales=[torch.ones(16)],
                outs=[torch.zeros(4, 16, dtype=torch.bfloat16)], tiles=[0, 4, 16, 0, 0, 0, 1])
    change(args)
    with pytest.raises(RuntimeError, match=re.escape(msg)):
        OPS.npu_chain_epilogue_fused(**args)


def test_fused_clamped_relu2_cpu(unfused):
    g = torch.Generator().manual_seed(123)
    rows, pitch = 19, 43
    c, a, b = _src(g, rows, pitch, scale_lo=-4, scale_hi=4)
    # Force negative, zero, moderate positive, and saturated outputs.
    c[0, :4] = torch.tensor([-5000, 0, 300, 32767], dtype=torch.int16)
    a[0] = 1.0
    b[:4] = torch.tensor([1.0 / 1024.0, 1.0, 10.0 / 1024.0, 200.0 / 1024.0])
    srcs = [(c, 10, a, b)]
    want = torch.zeros(rows, pitch, dtype=torch.bfloat16)
    got = torch.zeros(rows, pitch, dtype=torch.bfloat16)
    clamp_scale = 16.0
    _unfused(c, 10, a, b, want, rows, pitch, 0, False)
    _fused(srcs, [got], [0, rows, pitch, 0, 0, 0, 1], clamp_scale=clamp_scale)
    ref = (clamp_scale * torch.tanh(want.float() / clamp_scale).clamp_min(0.0)).square().to(torch.bfloat16)
    _same(got, ref)
    assert torch.equal(got[want.float() <= 0], torch.zeros_like(got[want.float() <= 0]))


def test_meta_kernel_is_a_noop():
    m = torch.empty(4, 16, dtype=torch.bfloat16, device="meta")
    OPS.npu_chain_epilogue_fused([2], [128], [16], [0], [torch.empty(4, device="meta")],
                                 [torch.empty(16, device="meta")], [m], [0, 4, 16, 0, 0, 0, 1])


def test_kernel_presence():
    assert strix._C.npu_epilogue_fused_ok("cpu")
    assert strix._C.npu_epilogue_fused_ok("cuda") == strix.is_supported_device()


def test_switch(monkeypatch):
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    assert npu.fused_epilogue()
    monkeypatch.setenv("STRIX_DISABLE", "npu_epilogue_fused")
    assert not npu.fused_epilogue()
    monkeypatch.setenv("STRIX_DISABLE", "all")
    assert not npu.fused_epilogue()


# ---- the classes, fused against unfused on the C++ fake ---------------------------


def _without_epilogues(log):
    return [e for e in log if e[0] != "epilogue"]


def _run_live(monkeypatch, mod, scenario, fused, loggers=()):
    fake = CppFake()
    rec = tq.Records()
    lg = [logging.getLogger(n) for n in loggers]
    levels = [x.level for x in lg]
    for x in lg:
        x.addHandler(rec)
        x.setLevel(logging.DEBUG)
    orig = mod._group

    def group(*a, **k):
        gr = orig(*a, **k)
        assert gr.set_fused(fused, True) == fused
        return gr

    try:
        with monkeypatch.context() as m:
            m.setattr(mod, "_group", group)
            with cpp_fake_device(fake):
                got = scenario(mod, fake)
    finally:
        for x, level in zip(lg, levels):
            x.removeHandler(rec)
            x.setLevel(level)
    return fake.log, got, rec.got


def _compare(off, on):
    (lo, go, ro), (ln, gn, rn) = off, on
    assert _without_epilogues(lo) == _without_epilogues(ln)
    assert sum(e[0] == "epilogue" for e in ln) == 0 < sum(e[0] == "epilogue" for e in lo)
    assert ro == rn
    assert len(go) == len(gn)
    for a, b in zip(go, gn):
        if isinstance(a, torch.Tensor):
            assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
        else:
            assert a == b


@pytest.mark.parametrize("half_runtimes", [False, True])
def test_27b_fused_equals_unfused(monkeypatch, tmp_path, half_runtimes):
    for fused in (False, True):
        (tmp_path / str(fused)).mkdir()
    monkeypatch.setenv("STRIX_NPU_PCI", "p")
    monkeypatch.setenv("STRIX_NPU_DIAG", "6")
    runs = [_run_live(monkeypatch, live35, tq.scenario35(monkeypatch, half_runtimes, tmp_path / str(fused)), fused,
                      loggers=("vllm.strix_vllm.npu",)) for fused in (False, True)]
    _compare(*runs)
    assert any("npu diag over 6 chains" in m for _, m in runs[0][2])


@pytest.mark.parametrize("indexer", [True, False])
def test_flash_next_fused_equals_unfused(monkeypatch, indexer):
    monkeypatch.setenv("STRIX_NPU_PCI", "p")
    runs = [_run_live(monkeypatch, live4, tq.scenario4(monkeypatch, indexer=indexer), fused,
                      loggers=("vllm.strix_vllm.models.qwen4.npu",)) for fused in (False, True)]
    lo, ln = runs[0][0], runs[1][0]
    if indexer:
        _compare(*runs)
    else:  # one destination per GDN chain... both shapes have two: QKVZ / BA and qkv alone
        assert _without_epilogues(lo) == _without_epilogues(ln)
        for a, b in zip(runs[0][1], runs[1][1]):
            assert not isinstance(a, torch.Tensor) or torch.equal(a, b)


def _raon_shared(fused: bool, n_rows=(16, 32), banks=3):
    """Shared-expert gate_up kicks in up to `banks` chunks through NpuRaon."""
    g = torch.Generator().manual_seed(4)
    w = (torch.randn(80, npu.K, generator=g) * 0.02).to(torch.bfloat16)
    fake = CppFake()
    out = []
    with cpp_fake_device(fake):
        rt = npu.NpuRuntime.open(max(n_rows), iter([(9, npu.GDN_IN, w)]), "p", banks=banks)
        try:
            x0 = torch.zeros((n_rows[0], npu.K), dtype=torch.bfloat16)
            raon = torch.classes.strix.NpuRaon(rt.c_rt, list(n_rows), 1.0, 760.0, 140.0, float("inf"), True,
                                               False, 9, x0, False)
            assert not raon.fused()
            assert raon.set_fused(fused, True) == fused
            for rows in n_rows:
                for n in (rows // 2, rows, 2 * rows + 3, 3 * rows, 4 * rows):
                    x = (torch.randn(n, npu.K, generator=g) * 0.5).to(torch.bfloat16)
                    h = raon.shared_start(9, x, w, rows, banks)
                    out.append(h >= 0)
                    if h >= 0:
                        out.append(raon.shared_gate_up(h, x, w))
            rt.check()
        finally:
            rt.close()
    return fake.log, out


def test_raon_shared_fused_equals_unfused(monkeypatch):
    monkeypatch.delenv("STRIX_NPU_DIAG", raising=False)
    (lo, go), (ln, gn) = _raon_shared(False), _raon_shared(True)
    assert _without_epilogues(lo) == _without_epilogues(ln)
    # one-chunk kicks keep their epilogue; two- and three-chunk ones fuse
    assert 0 < sum(e[0] == "epilogue" for e in ln) < sum(e[0] == "epilogue" for e in lo)
    assert len(go) == len(gn)
    for a, b in zip(go, gn):
        assert torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b


def test_cpu_runtime_needs_allow_cpu():
    fake = CppFake()
    g = torch.Generator().manual_seed(0)
    w = (torch.randn(40, npu.K, generator=g) * 0.02).to(torch.bfloat16)
    with cpp_fake_device(fake):
        rt = npu.NpuRuntime.open(16, iter([(0, npu.GDN_IN, w)]), "p", banks=2)
        try:
            gr = torch.classes.strix.NpuGroup([rt.c_rt], [0], [1], [0], [0], "x", False, False)
            assert not gr.set_fused(True, False) and not gr.fused()
            assert gr.set_fused(True, True) and gr.fused()
            assert not gr.set_fused(False, True)
        finally:
            rt.close()


def test_hot_ab_candidate_patches_and_undoes(monkeypatch, capsys):
    """bench/model/hot_candidates/npu_epilogue_fused.py: the switch, the counted
    hooks and the live objects, and everything back at undo. On a CPU runtime
    set_fused (without allow_cpu) stays off, which the HOTNPUEPI line reports."""
    import importlib
    import json
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "bench/model"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(root / "hot_candidates"))
    cand = importlib.import_module("npu_epilogue_fused")
    fake = CppFake()
    g = torch.Generator().manual_seed(0)
    w = (torch.randn(40, npu.K, generator=g) * 0.02).to(torch.bfloat16)
    saved = (npu.fused_epilogue, live4._assemble, live35._assemble)
    with cpp_fake_device(fake):
        rt = npu.NpuRuntime.open(16, iter([(0, npu.GDN_IN, w)]), "p", banks=2)
        try:
            monkeypatch.setattr(live4._State, "group", live4._group(rt))
            undo = cand.patch(fused="0")
            assert npu.fused_epilogue() is False
            assert live4._assemble is not saved[1] and live4._assemble.__wrapped__ is saved[1]
            undo()
            assert (npu.fused_epilogue, live4._assemble, live35._assemble) == saved
        finally:
            rt.close()
    lines = [json.loads(x.split(" ", 1)[1]) for x in capsys.readouterr().out.splitlines()
             if x.startswith("HOTNPUEPI ")]
    assert [x["when"] for x in lines] == ["patch", "undo"]
    assert lines[0]["objects"] == [["qwen4_exp_npu", False]] and lines[1]["want"] is True
    sys.modules.pop("npu_epilogue_fused", None)
