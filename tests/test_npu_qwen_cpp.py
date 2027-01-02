# SPDX-License-Identifier: GPL-3.0-only
"""The Qwen bank loops' NPU calls (strix_vllm.models.qwen4.npu and qwen3_5_npu on
torch.classes.strix.NpuGroup) against the frozen Python versions
(tests/legacy_npu/qwen4_exp_npu.py, qwen3_5_npu.py): the same opens, warm-ups,
kicks and assemblies through the copies on fakelib.FakeLib and through the live
modules on strix_testing's C++ fake give the same library call log, the same
pack / epilogue calls, the same tensors, the same log records and the same
runtime-switch counts. Both 27B layouts (one runtime with both K halves, one
runtime per half) and Flash-Next's (QSA with the indexer as a second
destination). CPU only."""

from __future__ import annotations

import json
import logging
import types

import pytest
import torch

import legacy_npu
import strix
from npu_fake_cpp import CppFake, cpp_fake_device
from strix_vllm.models.qwen3_5 import npu as live35
from strix_vllm.models.qwen4 import npu as live4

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
    for var in ("STRIX_NPU_SHIFT", "STRIX_NPU_DIAG", "STRIX_NPU_WATCHDOG_MS", "STRIX_NPU_GPU_ONLY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("STRIX_NPU_PCI", "0000:c5:00.0")


class Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.got: list[tuple[int, str]] = []

    def emit(self, r):
        self.got.append((r.levelno, r.getMessage()))


def both(monkeypatch, name, scenario, loggers=()):
    """scenario(mod, fake) on the frozen copy `name` + FakeLib and on the live
    module + the C++ fake; asserts equal logs, results and log records."""
    lg = [logging.getLogger(n) for n in loggers]
    old_npu = legacy_npu.load("npu")
    old = legacy_npu.load(name, fresh=True)
    res = []
    for mod, fake, ctx in ((old, legacy_npu.FakeLib(), lambda f: legacy_npu.fake_device(f, old_npu)),
                           ({"qwen3_5_npu": live35, "qwen4_exp_npu": live4}[name], CppFake(), cpp_fake_device)):
        rec = Records()
        levels = [logger.level for logger in lg]
        for logger in lg:
            logger.addHandler(rec)
            logger.setLevel(logging.DEBUG)
        try:
            with ctx(fake):
                got = scenario(mod, fake)
        finally:
            for logger, level in zip(lg, levels):
                logger.removeHandler(rec)
                logger.setLevel(level)
        res.append((fake.log, got, rec.got))
    (lo, go, ro), (ln, gn, rn) = res
    assert lo == ln
    assert ro == rn
    assert len(go) == len(gn)
    for a, b in zip(go, gn):
        if isinstance(a, torch.Tensor):
            assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
        else:
            assert a == b
    return lo, go, ro


# ---- Qwen3.8-27B ------------------------------------------------------------------


def _weights35(seed=0, n_live=40):
    g = torch.Generator().manual_seed(seed)
    return {idx: (torch.randn(n_live, 2 * K, generator=g) * 0.02).to(torch.bfloat16) for idx in (1, 2, 5)}


def setup35(mod, monkeypatch):
    monkeypatch.setattr(mod, "_SIZES", SIZES)
    monkeypatch.setattr(mod, "_ROWS_MAX", SIZES[-1])
    monkeypatch.setattr(mod, "_GPU_ONLY", False)
    if hasattr(mod, "_KEEPALIVE_MS"):
        monkeypatch.setattr(mod, "_KEEPALIVE_MS", 0)
    monkeypatch.setattr(mod._State, "runtimes", None)
    monkeypatch.setattr(mod._State, "layers", set())
    if hasattr(mod._State, "groups"):
        monkeypatch.setattr(mod._State, "groups", {})
        strix._C.npu_qwen_reset_switches(0, True)
    else:
        monkeypatch.setattr(mod._State, "last_rt", None)
        monkeypatch.setattr(mod._State, "runtime_switches", 0)


def switches35(mod) -> int:
    return mod._runtime_switches() if hasattr(mod, "_runtime_switches") else mod._State.runtime_switches


def scenario35(monkeypatch, half_runtimes, tmp_path):
    def run(mod, fake):
        setup35(mod, monkeypatch)
        path = tmp_path / f"{mod.__name__}.jsonl"
        monkeypatch.setattr(mod, "_STATS", str(path))
        weights = _weights35()
        rts = mod.open_runtimes({i: (lambda w=w: w) for i, w in weights.items()}, pci="p",
                                half_runtimes=half_runtimes)
        mod._State.runtimes = rts
        out = [len(rts), [rt.banks for rt in rts], [dict(rt.shift) for rt in rts], switches35(mod)]
        st = mod._stats_begin()
        g = torch.Generator().manual_seed(7)
        for idx, w in weights.items():
            ws = (w[:32], w[32:])
            for m, k in ((48, 48), (40, 32), (20, 16)):
                for bank in (0, 1):
                    x = (torch.randn(m, 2 * K, generator=g) * 0.5).to(torch.bfloat16)
                    seqs = mod._kick(x[:k], idx, bank)
                    out += list(mod._assemble(ws, x, k, seqs, bank))
        # the wake kick of a step (half 0's runtime, layer ids as given)
        seq = mod._kick_on(rts[0], min(weights), torch.zeros(16, K, dtype=torch.bfloat16), 0)
        rts[0].wait(seq, 0)
        rts[0].retire(seq, 0)
        mod._stats_end(st, 48, 16)
        line = json.loads(path.read_text())
        line.pop("wall_ms")
        for extra in ("busy_pct", "busy_ms", "chains", "hadamard", "shared_h128"):
            line.pop(extra, None)
        out += [line, switches35(mod)]
        for rt in rts:
            rt.check()
        return out

    return run


@pytest.mark.parametrize("half_runtimes", [False, True])
def test_27b_parity(monkeypatch, tmp_path, half_runtimes):
    log, got, _ = both(monkeypatch, "qwen3_5_npu", scenario35(monkeypatch, half_runtimes, tmp_path))
    assert got[0] == (2 if half_runtimes else 1)
    kinds = [e[0] for e in log]
    assert kinds.count("open") == got[0] and "epilogue" in kinds
    assert any(e[0] == "epilogue" and e[-1] is True for e in log)  # half 1 accumulates
    line = got[-2]
    assert line["runtimes"] == got[0] and (line["runtime_switches"] > 0) == half_runtimes


def test_27b_policies_match_the_copy(monkeypatch):
    old = legacy_npu.load("qwen3_5_npu", fresh=True)
    for gpu_only in (False, True):
        for mod in (old, live35):
            monkeypatch.setattr(mod, "_GPU_ONLY", gpu_only)
        for sizes in (live35._SIZES, SIZES, (2048, 4096)):
            for mod in (old, live35):
                monkeypatch.setattr(mod, "_SIZES", sizes)
            for n in list(range(0, 70000, 997)) + [8080, 8192, 4096, 6143]:
                assert old._split(n) == live35._split(n), (n, sizes)
                assert old._rows(n) == live35._rows(n)


def test_27b_failed_open_closes(monkeypatch, tmp_path):
    def run(mod, fake):
        setup35(mod, monkeypatch)
        fake.fail["chain"] = "chain broke in the warm-up"
        try:
            mod.open_runtimes(_weights35(), pci="p", half_runtimes=False)
        except RuntimeError as e:
            return [str(e)]
        return ["opened"]

    log, got, _ = both(monkeypatch, "qwen3_5_npu", run)
    assert got == ["strix-npu kick: chain broke in the warm-up"] and ("close",) in log


# ---- Qwen3.8-Flash-Next / Qwen4 --------------------------------------------------


class Lin(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)


def model4(seed=0):
    """Layers 0-1 (left on the GPU), GDN layers 2, 3, 5 and QSA layers 4, 6
    (with an indexer)."""
    g = torch.Generator().manual_seed(seed)

    def w(n):
        return (torch.randn(n, K, generator=g) * 0.02).to(torch.bfloat16)

    layers = []
    for i in range(7):
        if i in (4, 6):
            att = types.SimpleNamespace(qkv_proj=Lin(w(96)),
                                        indexer=types.SimpleNamespace(index_qk_proj=Lin(w(24))))
            layer = types.SimpleNamespace(layer_type="full_attention", self_attn=att)
        else:
            lin = types.SimpleNamespace(in_proj_qkvz=Lin(w(64)), in_proj_ba=Lin(w(8)))
            layer = types.SimpleNamespace(layer_type="linear_attention", linear_attn=lin)
        layer.layer_idx = i
        layer.ple = None
        layers.append(layer)
    return types.SimpleNamespace(layers=layers)


def setup4(mod, monkeypatch, debug=False, indexer=True):
    monkeypatch.setattr(mod, "_SIZES", SIZES)
    monkeypatch.setattr(mod, "_ROWS_MAX", SIZES[-1])
    monkeypatch.setattr(mod, "_WAKE_ROWS", SIZES[0])
    monkeypatch.setattr(mod, "_DEBUG", debug)
    monkeypatch.setattr(mod, "_INDEXER", indexer)
    monkeypatch.setattr(mod._State, "rt", None)
    monkeypatch.setattr(mod._State, "failed", False)
    monkeypatch.setattr(mod._State, "layers", {})
    if hasattr(mod._State, "group"):
        monkeypatch.setattr(mod._State, "group", None)


def scenario4(monkeypatch, debug=False, indexer=True):
    def run(mod, fake):
        setup4(mod, monkeypatch, debug, indexer)
        model = model4()
        rt = mod._runtime(model)
        out = [None if rt is None else dict(rt.shift), dict(mod._State.layers)]
        if rt is None:
            return out
        g = torch.Generator().manual_seed(3)
        for idx, shape in mod._State.layers.items():
            layer = model.layers[idx]
            for m in (48, 40, 20, 12):
                for b in (0, 1):
                    x = (torch.randn(m, K, generator=g) * 0.5).to(torch.bfloat16)
                    k = mod._npu_rows(m)
                    if not k:
                        out.append(("gpu", m))
                        continue
                    seq = mod._kick(idx, shape, x[:k], b) if hasattr(mod, "_kick") else rt.kick(idx, shape, x[:k], b)
                    out += list(mod._assemble(layer, rt, shape, seq, b, k, x))
                    rt.retire(seq, b)
        rt.check()
        return out

    return run


@pytest.mark.parametrize("indexer", [True, False])
def test_flash_next_parity(monkeypatch, indexer):
    log, got, rec = both(monkeypatch, "qwen4_exp_npu", scenario4(monkeypatch, indexer=indexer),
                         loggers=("vllm.strix_vllm.qwen4_exp_npu", "vllm.strix_vllm.models.qwen4.npu"))
    assert got[1] == {2: 0, 3: 0, 4: 1, 5: 0, 6: 1}
    assert ("gpu", 12) in got
    assert any("npu prefill on: 5 layers resident" in m for _, m in rec)
    epis = [e for e in log if e[0] == "epilogue"]
    assert any(e[5] == 96 for e in epis) == indexer  # the indexer's destination at column 96


def test_flash_next_debug_log(monkeypatch):
    _, _, rec = both(monkeypatch, "qwen4_exp_npu", scenario4(monkeypatch, debug=True),
                     loggers=("vllm.strix_vllm.qwen4_exp_npu", "vllm.strix_vllm.models.qwen4.npu"))
    assert any(m.startswith("libstrix: npu layer 2 bank 0 rows 48: NPU ") for _, m in rec)


def test_flash_next_failed_open(monkeypatch):
    def run(mod, fake):
        fake.fail["open"] = "no such device"
        return scenario4(monkeypatch)(mod, fake)

    _, got, rec = both(
        monkeypatch,
        "qwen4_exp_npu",
        run,
        loggers=("vllm.strix_vllm.qwen4_exp_npu", "vllm.strix_vllm.models.qwen4.npu"),
    )
    assert got[0] is None
    assert (logging.WARNING, "libstrix: npu prefill off: strix-npu open: no such device") in rec


def test_flash_next_policies_match_the_copy(monkeypatch):
    old = legacy_npu.load("qwen4_exp_npu", fresh=True)
    for gpu_only in (None, "0", "1"):
        if gpu_only is None:
            monkeypatch.delenv("STRIX_NPU_GPU_ONLY", raising=False)
        else:
            monkeypatch.setenv("STRIX_NPU_GPU_ONLY", gpu_only)
        for n in list(range(0, 70000, 331)) + [1023, 1024, 2047, 2048]:
            assert old._split(n) == live4._split(n)
            assert old._npu_rows(n) == live4._npu_rows(n)


def test_group_class_is_registered():
    assert hasattr(torch.classes.strix, "NpuGroup")
