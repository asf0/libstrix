# SPDX-License-Identifier: GPL-3.0-only
"""When the NPU path turns on: detection, GPU_UTIL, STRIX_ENABLE / STRIX_DISABLE,
and the host-side choices of strix_vllm.npu (shift, row counts, the runtime classes).
No NPU needed: the device path and the vLLM config are faked."""

import os
import resource
import types

import pytest

from strix_vllm import npu
from strix_vllm.models.mistral5 import npu as mistral5_npu
from strix_vllm.models.muse_glimmer import npu as muse_glimmer_npu
from strix_vllm.models.qwen3_5 import npu as qwen3_5_npu
from strix_vllm.models.qwen4 import npu as qwen4_exp_npu
from strix_vllm.models.raon1 import npu as raon1_npu

_AUTO_NPU_MODS = [qwen4_exp_npu, qwen3_5_npu, mistral5_npu, muse_glimmer_npu, raon1_npu]


@pytest.fixture
def device(tmp_path, monkeypatch):
    """A readable, writable stand-in for /dev/accel/accel0."""
    dev = tmp_path / "accel0"
    dev.write_bytes(b"")
    monkeypatch.setattr(npu, "DEVICE", str(dev))
    monkeypatch.setattr(resource, "getrlimit", lambda _: (resource.RLIM_INFINITY,) * 2)
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    return dev


def _util(monkeypatch, util):
    import vllm.config

    cfg = types.SimpleNamespace(cache_config=types.SimpleNamespace(gpu_memory_utilization=util))
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: cfg)


@pytest.mark.parametrize("mod", _AUTO_NPU_MODS)
def test_on_when_the_device_is_there(device, mod):
    assert npu.unavailable() is None
    assert mod.enabled()


@pytest.mark.parametrize("mod", _AUTO_NPU_MODS)
def test_off_without_the_device_unless_forced(device, monkeypatch, mod):
    monkeypatch.setattr(npu, "DEVICE", str(device) + ".missing")
    assert "no " in npu.unavailable()
    assert not mod.enabled()
    monkeypatch.setenv("STRIX_ENABLE", "npu")
    assert mod.enabled()


@pytest.mark.parametrize("mod", _AUTO_NPU_MODS)
def test_disable_wins(device, monkeypatch, mod):
    monkeypatch.setenv("STRIX_ENABLE", "npu")
    monkeypatch.setenv("STRIX_DISABLE", "npu")
    assert not mod.enabled()
    monkeypatch.setenv("STRIX_DISABLE", "all")
    assert not mod.enabled()


def test_needs_no_library(device, monkeypatch):
    """The runtime is linked into strix._C: no libstrix_npu.so to find, and
    STRIX_NPU_LIB no longer matters."""
    monkeypatch.setenv("STRIX_NPU_LIB", "/nonexistent/libstrix_npu.so")
    assert npu.unavailable() is None


def test_runtime_classes_are_in_strix_c():
    """The NPU runtime classes ship in strix._C (ABI 6); a failed open reports
    `strix-npu <what>: ...`, which the hooks log as `npu prefill off: ...`."""
    import torch

    assert hasattr(torch.classes.strix, "NpuBuilder") and hasattr(torch.classes.strix, "NpuRuntime")
    with pytest.raises(RuntimeError, match=r"^strix-npu builder: rows_max 0 is not in 1\.\.65536$"):
        npu.NpuRuntime.open(0, [], "0000:c6:00.0")


def test_needs_unlimited_memlock(device, monkeypatch):
    monkeypatch.setattr(resource, "getrlimit", lambda _: (8 << 20, 8 << 20))
    assert "memlock" in npu.unavailable()


def test_needs_read_write_access(device):
    os.chmod(device, 0o400)
    try:
        if os.access(device, os.W_OK):  # root ignores the mode
            pytest.skip("running as root")
        assert "readable and writable" in npu.unavailable()
    finally:
        os.chmod(device, 0o600)


@pytest.mark.parametrize(("util", "blocked"), [(0.80, False), (0.82, False), (0.85, True)])
def test_gpu_util_limit(device, monkeypatch, util, blocked):
    _util(monkeypatch, util)
    why = npu.util_blocks()
    assert (why is not None) == blocked
    if blocked:
        assert "0.85" in why and "STRIX_ENABLE=npu" in why


def test_forced_skips_the_util_limit(device, monkeypatch):
    _util(monkeypatch, 0.9)
    monkeypatch.setenv("STRIX_ENABLE", "npu")
    assert npu.util_blocks() is None


def test_no_config_no_limit(device, monkeypatch):
    import vllm.config

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    assert npu.util_blocks() is None


def test_hooks_the_class_the_registry_loads(device):
    """The NPU forward must wrap the Qwen3.5 class vLLM actually runs: the
    registry's entry, not a module the upstream code moved away from."""
    import importlib

    from vllm.model_executor.models.registry import ModelRegistry

    qwen3_5_npu.register()
    entry = ModelRegistry.models["Qwen3_5ForConditionalGeneration"]
    module, name = entry.module_name, entry.class_name
    cls = getattr(importlib.import_module(module), name)
    assert getattr(cls, "_strix_npu", False), f"{module}.{name} is not hooked"


def test_shift_request():
    assert npu.shift_request("") == {npu.GDN_IN: -1, npu.QSA_IN: -1}
    assert npu.shift_request("auto") == {npu.GDN_IN: -1, npu.QSA_IN: -1}
    assert npu.shift_request("6") == {npu.GDN_IN: 6, npu.QSA_IN: 6}
    assert npu.shift_request("qsa_in=4") == {npu.GDN_IN: -1, npu.QSA_IN: 4}
    assert npu.shift_request("rms:8") == {npu.GDN_IN: ("rms", 8.0), npu.QSA_IN: ("rms", 8.0)}
    for bad in ("32", "-2", "gdn_x=1", "rms:0", "rms:200", "x"):
        with pytest.raises(ValueError):
            npu.shift_request(bad)


def test_shift_for_is_the_saturation_bound():
    """shift_for(m) is the smallest shift at which |S| <= m cannot saturate
    int16: (m + 2^(s-1)) >> s <= 32767 (csrc/npu/runtime.cpp shift_for)."""
    for m in (0, 1, 32767, 32768, 65534, 65535, 1 << 20, 127 * 127 * 2560):
        s = npu.shift_for(m)
        assert (m + ((1 << s) >> 1)) >> s <= 32767
        if s:
            assert (m + ((1 << (s - 1)) >> 1)) >> (s - 1) > 32767


def test_code_norms_bound_the_library_codes():
    """The weight-code norms bound the library's codes, which are those of
    w / (absmax / 127) (csrc/npu/pack.h); a scale a little larger gives codes
    no larger."""
    import torch

    torch.manual_seed(0)
    w = (torch.randn(64, npu.K) * 0.02).to(torch.bfloat16)
    w[3] = 0
    l1, l2 = npu.code_norms(w)
    f = w.float()
    am = f.abs().amax(dim=1, keepdim=True)
    up = am / 127 * (1 + 2.0**-14)  # a slightly larger scale: codes no larger
    c = torch.where(am > 0, (f / torch.where(am > 0, up, 1.0)).round().clamp(-127, 127), 0.0)
    assert l1 >= float(c.abs().sum(1).max()) and l2 ** 2 >= float(c.square().sum(1).max()) - 1e-3
    assert npu.rms_shift(l1, l2, 127.0) == npu.shift_for(127 * l1)
    assert npu.rms_shift(l1, l2, 4.0) <= npu.shift_for(127 * l1)


def test_sizes(monkeypatch):
    monkeypatch.delenv("STRIX_NPU_SIZES", raising=False)
    assert npu.sizes("4096,2048,4096") == (2048, 4096)
    monkeypatch.setenv("STRIX_NPU_SIZES", "1040,8192")
    assert npu.sizes("2048") == (1040, 8192)
    monkeypatch.setenv("STRIX_NPU_SIZES", "0")
    with pytest.raises(ValueError):
        npu.sizes("2048")


def test_kv_reserve_held_through_the_step(monkeypatch):
    """The reservation stands in for the pinned memory in vLLM's profile run:
    it must stay allocated until the wrapped forward returns (freed at once,
    the step's activations reuse it and it barely reaches the peak), and be
    freed then, also when the step raises."""
    import torch

    monkeypatch.setattr(npu.torch, "empty", lambda n, dtype, device: torch.zeros(n, dtype=dtype))
    seen = []

    @npu.releases_kv_reserve
    def forward(fail=False):
        npu.reserve_for_kv_sizing(64)
        seen.append(None if npu._kv_reserve is None else npu._kv_reserve.numel())
        if fail:
            raise RuntimeError("step failed")
        return "out"

    assert forward() == "out"
    assert seen == [64] and npu._kv_reserve is None
    with pytest.raises(RuntimeError):
        forward(fail=True)
    assert npu._kv_reserve is None
    npu.reserve_for_kv_sizing(0)
    assert npu._kv_reserve is None
