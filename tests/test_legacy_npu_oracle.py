# SPDX-License-Identifier: GPL-3.0-only
"""The frozen NPU copies (tests/legacy_npu) load next to the live modules, and
the fake device (legacy_npu.fakelib) runs them on the CPU: the ctypes calls,
the arenas behind raw addresses, the pack and epilogue ops at the dispatcher.
The same calls through the copy and through the live strix_vllm.npu give the
same log and the same bytes; NPU-2's parity tests build on this. No NPU, no
GPU."""

from __future__ import annotations

import hashlib
import json
import math

import pytest
import torch

import legacy_npu

SHA256 = json.loads((legacy_npu.DIR / "SHA256SUMS.json").read_text())
K = 2560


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


@pytest.mark.parametrize("name", sorted(legacy_npu.FILES.values()))
def test_copies_unchanged(name):
    got = hashlib.sha256((legacy_npu.DIR / name).read_bytes()).hexdigest()
    assert got == SHA256[name], f"tests/legacy_npu/{name} was edited; it must stay frozen"


def test_hash_file_covers_the_copies():
    assert set(SHA256) == set(legacy_npu.FILES.values())
    assert "qwen3_5_npu.py" in SHA256  # frozen with the one-runtime layout (D7)


def test_copies_load_next_to_the_live_modules():
    import strix_vllm
    from strix_vllm import npu as live_npu

    npu = legacy_npu.load("npu")
    q4 = legacy_npu.load("qwen4_exp_npu")
    raon = legacy_npu.load("raon1_npu")
    assert npu.__name__ == "legacy_npu.npu" and npu is not live_npu
    assert q4.npu is npu and raon.npu is npu and raon.shared is q4
    assert q4.disabled is strix_vllm.disabled  # live helpers stay shared
    assert isinstance(npu._LIB, legacy_npu.FakeLib)
    assert not hasattr(live_npu, "_LIB")  # the live module drives torch.classes.strix
    assert npu.lib() is npu._LIB and npu.lib().strix_abi == 3


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {1: (torch.randn(40, K, generator=g) * 0.02).to(torch.bfloat16),
            3: (torch.randn(1300, K, generator=g) * 0.02).to(torch.bfloat16)}


def _scenario(npu, fake, device=None):
    """Open two layers on two banks, kick both banks at two row counts, read
    both into column-offset destinations (the second accumulating), retire.
    `device`: the fake device context (legacy_npu.fake_device by default)."""
    ws = _weights()
    out = {}
    with (legacy_npu.fake_device(fake, npu) if device is None else device(fake)):
        rt = npu.NpuRuntime.open(64, [(i, npu.GDN_IN, w) for i, w in ws.items()], "0000:c5:00.0",
                                 banks=2, keepalive_ms=500)
        out["pinned"] = rt.pinned_bytes
        out["panels"] = dict(rt.panels)
        out["shift"] = dict(rt.shift)
        g = torch.Generator().manual_seed(1)
        for bank, (layer, m) in enumerate(((1, 20), (3, 48))):
            x = (torch.randn(m, K, generator=g)).to(torch.bfloat16)
            n = ws[layer].shape[0]
            y = torch.zeros(m, n, dtype=torch.bfloat16)
            seq = rt.kick(layer, npu.GDN_IN, x, bank)
            rt.result_into(seq, [(y[:, :8], 0, 8), (y[:, 8:], 8, n - 8)], bank)
            rt.result_into(seq, [(y[:, 8:], 8, n - 8)], bank, accumulate=True, wait=False)
            out[f"c16_{bank}"] = rt.c16(seq, bank).clone()
            out[f"a_scale_{bank}"] = rt.a_scale[bank][:m].clone()
            rt.retire(seq, bank)
            out[f"y_{bank}"] = y
            out[f"x_{bank}"] = x
        out["info20"] = rt.info(npu.GDN_IN, 20).rows
        out["stats"] = rt.take_stats()
        out["counters"] = rt.counters()
        rt.check()
        rt.close()
    return out


def test_runtime_on_the_fake_device():
    npu = legacy_npu.load("npu")
    fake = legacy_npu.FakeLib()
    got = _scenario(npu, fake)
    assert got["panels"] == {(1, npu.GDN_IN): 1, (3, npu.GDN_IN): 2}
    spec = fake.spec
    a, c = spec[(0, 64)]["a_bytes"], spec[(0, 64)]["c_bytes"]
    # two A arenas, two GdnIn C arenas, the weight panels (1 + 2)
    assert got["pinned"] == 2 * a + 2 * max(c, 4096) + spec[(0, 64)]["b_bytes"] * 3
    assert got["info20"] == 32  # a row-variant program
    assert got["stats"][:3] == [2, 2_000_000, 2_200_000] and got["counters"]["context_switches"] == 1
    ws = _weights()
    for bank, layer in ((0, 1), (1, 3)):
        x, y = got[f"x_{bank}"], got[f"y_{bank}"]
        ref = x.float() @ ws[layer].float().t()
        first = y[:, :8].float()
        rest = y[:, 8:].float() / 2  # written, then accumulated once more
        approx = torch.cat([first, rest], dim=1)
        rel = float((approx - ref).norm() / ref.norm())
        assert rel < 0.03, rel
    # the program's C rows: padded to 32 for 20 rows, the full 64 for 48
    assert got["c16_0"].shape == (20, 16800) and got["c16_1"].shape == (48, 16800)
    kinds = [e[0] for e in fake.log]
    assert kinds[:6] == ["builder_new", "add_layer", "add_layer", "set_shift", "open", "keepalive"]
    assert kinds.count("kick") == 2 and kinds.count("retire") == 2 and kinds[-1] == "close"
    assert ("kick", 3, 0, 1, 48) in fake.log and ("pack_a", (20, K), 32) in fake.log


def test_copy_and_live_module_agree():
    """The harness the port's parity tests use: the same calls through the
    frozen copy on FakeLib and the live module on the C++ fake
    (tests/npu_fake_cpp.py) give equal logs and equal tensors."""
    from strix_vllm import npu as live

    from npu_fake_cpp import CppFake, cpp_fake_device

    fl, fv = legacy_npu.FakeLib(), CppFake()
    old = _scenario(legacy_npu.load("npu"), fl)
    new = _scenario(live, fv, cpp_fake_device)
    assert fl.log == fv.log
    assert old.keys() == new.keys()
    for k in old:
        if isinstance(old[k], torch.Tensor):
            assert torch.equal(old[k], new[k]), k
        else:
            assert old[k] == new[k], k


def test_error_texts():
    npu = legacy_npu.load("npu")
    fake = legacy_npu.FakeLib()
    w = _weights()[1]
    with legacy_npu.fake_device(fake, npu):
        with pytest.raises(ValueError, match=r"^layer 2: weight \(40, 2559\), expected \[n, 2560\]$"):
            npu.NpuRuntime.open(64, [(2, npu.GDN_IN, w[:, :-1])], "p")
        assert fake.log[-1] == ("builder_free",)
        fake.fail["open"] = "open /dev/accel/accel0: No such file or directory (errno 2)"
        with pytest.raises(RuntimeError) as e:
            npu.NpuRuntime.open(64, [(1, npu.GDN_IN, w)], "p")
        assert str(e.value) == "strix-npu open: open /dev/accel/accel0: No such file or directory (errno 2)"
        rt = npu.NpuRuntime.open(64, [(1, npu.GDN_IN, w)], "p", banks=1)
        x = torch.zeros(16, K, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match=r"^kick of 16 rows as 8, the runtime holds 1\.\.64$"):
            rt.kick(1, npu.GDN_IN, x, 0, rows=8)
        with pytest.raises(RuntimeError, match=r"^strix-npu: bank 0 has no pending kick 99$"):
            rt.wait(99, 0)
        fake.fail["chain"] = "chain 1 on bank 0: the NPU reported an error"
        seq = rt.kick(1, npu.GDN_IN, x, 0)
        with pytest.raises(RuntimeError, match=r"^strix-npu chain: chain 1 on bank 0: the NPU"):
            rt.check()
        rt.clear_error()
        rt.check()
        rt.retire(seq, 0)


def test_watchdog_and_shift_env(monkeypatch):
    npu = legacy_npu.load("npu")
    fake = legacy_npu.FakeLib()
    monkeypatch.setenv("STRIX_NPU_WATCHDOG_MS", "750")
    monkeypatch.setenv("STRIX_NPU_SHIFT", "gdn_in=11")
    with legacy_npu.fake_device(fake, npu):
        rt = npu.NpuRuntime.open(64, [(1, npu.GDN_IN, _weights()[1])], "p")
    assert ("open", "p", 1, 750) in fake.log and ("set_shift", 0, 11) in fake.log
    assert rt.shift == {npu.GDN_IN: 11}


@pytest.mark.parametrize("gpu_only", [None, "", "0", "1"])
def test_flash_next_row_rule_matches_live(monkeypatch, gpu_only):
    from strix_vllm import qwen4_exp_npu as live

    if gpu_only is not None:
        monkeypatch.setenv("STRIX_NPU_GPU_ONLY", gpu_only)
    old = legacy_npu.load("qwen4_exp_npu")
    for m in (0, 100, 2048, 4095, 4096, 8191, 8192, 9000, 65536):
        assert old._npu_rows(m) == live._npu_rows(m)
        assert old._split(m) == live._split(m)


def test_raon_policy_matches_live():
    from strix_vllm import raon1_npu as live

    old = legacy_npu.load("raon1_npu")
    assert old._SIZES_IN == live._SIZES_IN
    for n in range(0, 9000, 97):
        for ratio, lat in ((0.95, 300), (0.6, 0), (1.4, 300)):
            kw = dict(npu_cols=16800, total_cols=20688, pitch=16800, ratio=ratio, lat=lat)
            assert old.split_rows(n, old._SIZES_IN, **kw) == live.split_rows(n, live._SIZES_IN, **kw)
    assert old.targets("in_proj, mlp") == live.targets("in_proj, mlp")
    assert math.isclose(old._RATIO, live._RATIO)


def test_frozen_27b_hook_loads_on_the_frozen_runtime():
    q35 = legacy_npu.load("qwen3_5_npu")
    npu = legacy_npu.load("npu")
    assert q35.__name__ == "legacy_npu.qwen3_5_npu"
    assert q35.npu is npu
    assert q35._HALF1 == 1024 and q35._HALF_RUNTIMES is False  # one runtime by default
