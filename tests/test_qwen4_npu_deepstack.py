# SPDX-License-Identifier: GPL-3.0-only
"""Regression tests for Qwen4 NPU prefill deepstack hooks.

In upstream vLLM (strix-vllm v0.3.5 / 895ce66e29),
Qwen3VLForConditionalGeneration._clear_deepstack_input_embeds(self) no longer
accepts a `num_tokens` positional argument. Both Qwen4 NPU dispatch entries
(banks3_npu.maybe_forward for Qwen4-35B-A3B and npu.py's banks mode for
Qwen3.8-Flash-Next) run when served multimodal models pass non-None
inputs_embeds on long prompts (>= 2048 / 4096 tokens), including text-only
requests.
"""

from __future__ import annotations

import inspect
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from strix_vllm.models.qwen4 import banks3_npu, npu as qwen4_npu


def _fake_forward_context(monkeypatch, attn_metadata=object()):
    """Provide a stub vllm.forward_context with non-None attn_metadata."""
    ctx = SimpleNamespace(attn_metadata=attn_metadata)
    fc_mod = types.ModuleType("vllm.forward_context")
    fc_mod.is_forward_context_available = lambda: True
    fc_mod.get_forward_context = lambda: ctx
    if "vllm" not in sys.modules:
        monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", fc_mod)


def _fake_inner(hidden_size: int = 2048):
    return SimpleNamespace(
        config=SimpleNamespace(hidden_size=hidden_size),
        use_hc_sequence_parallel=False,
        hyper_connection_mixer=object(),
        start_layer=0,
        end_layer=4,
        layers=[object()] * 4,
    )


def _fake_step(n: int):
    return {
        "input_batch": SimpleNamespace(
            num_tokens=n,
            num_draft_tokens_per_req=None,
            query_start_loc_np=[0, n],
        )
    }


class _VLMOwner:
    """Mimics Qwen4ExpForConditionalGeneration's v0.3.5 deepstack API."""

    def __init__(self, inner):
        self.language_model = SimpleNamespace(model=inner)
        self.get_calls: list[int] = []
        self.clear_calls: int = 0
        self.payload = {"deepstack_input_embeds_0": torch.zeros(1, 4)}

    def _get_deepstack_input_embeds(self, num_tokens: int):
        self.get_calls.append(num_tokens)
        return self.payload

    def _clear_deepstack_input_embeds(self) -> None:
        self.clear_calls += 1


class _CausalOwner:
    """Mimics Qwen4ExpForCausalLM (no deepstack methods)."""

    def __init__(self, inner):
        self.model = inner


def test_vllm_clear_deepstack_signature_if_installed():
    q3 = pytest.importorskip("vllm.model_executor.models.qwen3_vl")
    cls = q3.Qwen3VLForConditionalGeneration
    get_params = list(inspect.signature(cls._get_deepstack_input_embeds).parameters)
    clear_params = list(inspect.signature(cls._clear_deepstack_input_embeds).parameters)
    assert get_params == ["self", "num_tokens"]
    assert clear_params == ["self"]


@pytest.mark.parametrize("n, want_path", [(4096, "banks3"), (2048, "unsplit")])
def test_banks3_maybe_forward_clears_deepstack_zero_args(monkeypatch, n, want_path):
    _fake_forward_context(monkeypatch)
    inner = _fake_inner(hidden_size=2048)
    owner = _VLMOwner(inner)

    monkeypatch.setattr(banks3_npu._State, "failed", False)
    monkeypatch.setattr(banks3_npu._State, "sizes", (1024, 2048))
    monkeypatch.setattr(banks3_npu, "_runtime", lambda _inner: object())
    monkeypatch.setattr(banks3_npu, "_checkpoints_bank_compatible", lambda _ib, _s: True)
    monkeypatch.setattr(banks3_npu.u4, "pick_step_rows", lambda *_a, **_kw: (1024, 1024))
    monkeypatch.setattr(qwen4_npu._State, "step", _fake_step(n))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    seen = {}

    def fake_banks3_forward(*args, **kwargs):
        seen["path"] = "banks3"
        seen["deepstack"] = args[6]
        return "banks3_out"

    def fake_unsplit_forward(*args, **kwargs):
        seen["path"] = "unsplit"
        seen["deepstack"] = args[6]
        return "unsplit_out"

    monkeypatch.setattr(banks3_npu, "forward", fake_banks3_forward)
    monkeypatch.setattr(banks3_npu, "forward_unsplit", fake_unsplit_forward)

    input_ids = torch.zeros(n, dtype=torch.long)
    positions = torch.arange(n, dtype=torch.long)
    inputs_embeds = torch.zeros(n, 4)

    out = banks3_npu.maybe_forward(
        owner,
        inner,
        lambda *a, **kw: pytest.fail("should not fall back to orig"),
        input_ids,
        positions,
        inputs_embeds=inputs_embeds,
    )
    assert out == f"{want_path}_out"
    assert seen == {"path": want_path, "deepstack": owner.payload}
    assert owner.get_calls == [n]
    assert owner.clear_calls == 1


def test_banks3_maybe_forward_clears_deepstack_on_exception(monkeypatch):
    _fake_forward_context(monkeypatch)
    inner = _fake_inner(hidden_size=2048)
    owner = _VLMOwner(inner)

    monkeypatch.setattr(banks3_npu._State, "failed", False)
    monkeypatch.setattr(banks3_npu._State, "sizes", (1024, 2048))
    monkeypatch.setattr(banks3_npu, "_runtime", lambda _inner: object())
    monkeypatch.setattr(banks3_npu, "_checkpoints_bank_compatible", lambda _ib, _s: True)
    monkeypatch.setattr(qwen4_npu._State, "step", _fake_step(4096))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(banks3_npu, "forward", boom)

    with pytest.raises(RuntimeError, match="boom"):
        banks3_npu.maybe_forward(
            owner,
            inner,
            lambda *a, **kw: None,
            torch.zeros(4096, dtype=torch.long),
            torch.arange(4096, dtype=torch.long),
            inputs_embeds=torch.zeros(4096, 4),
        )
    assert owner.get_calls == [4096]
    assert owner.clear_calls == 1


def test_banks3_maybe_forward_causal_owner_without_deepstack(monkeypatch):
    _fake_forward_context(monkeypatch)
    inner = _fake_inner(hidden_size=2048)
    owner = _CausalOwner(inner)

    monkeypatch.setattr(banks3_npu._State, "failed", False)
    monkeypatch.setattr(banks3_npu._State, "sizes", (1024, 2048))
    monkeypatch.setattr(banks3_npu, "_runtime", lambda _inner: object())
    monkeypatch.setattr(banks3_npu, "_checkpoints_bank_compatible", lambda _ib, _s: True)
    monkeypatch.setattr(qwen4_npu._State, "step", _fake_step(4096))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    seen = {}

    def fake_banks3_forward(*args, **kwargs):
        seen["deepstack"] = args[6]
        return "ok"

    monkeypatch.setattr(banks3_npu, "forward", fake_banks3_forward)

    out = banks3_npu.maybe_forward(
        owner,
        inner,
        lambda *a, **kw: pytest.fail("should not fall back to orig"),
        torch.zeros(4096, dtype=torch.long),
        torch.arange(4096, dtype=torch.long),
        inputs_embeds=torch.zeros(4096, 4),
    )
    assert out == "ok"
    assert seen["deepstack"] is None


def test_qwen4_npu_banks_mode_clears_deepstack_zero_args(monkeypatch):
    """Exercise qwen4/npu.py's banks2 patched forward (e.g. Qwen3.8-Flash-Next)."""
    _fake_forward_context(monkeypatch)

    class FakeCG(_VLMOwner):
        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
            return "orig_cg"

    class FakeCausal(_CausalOwner):
        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
            return "orig_causal"

    class FakeModelState:
        def prepare_attn(self, *args, **kwargs):
            return None

    qm_mod = types.ModuleType("vllm.models.qwen4_exp.amd.model")
    qm_mod.Qwen4ExpForConditionalGeneration = FakeCG
    qm_mod.Qwen4ExpForCausalLM = FakeCausal
    ms_mod = types.ModuleType("vllm.v1.worker.gpu.model_states.mamba_hybrid")
    ms_mod.MambaHybridModelState = FakeModelState
    cfg_mod = types.ModuleType("vllm.config")
    cfg_mod.CUDAGraphMode = SimpleNamespace(NONE=0)
    log_mod = types.ModuleType("vllm.logger")
    log_mod.init_logger = lambda _name: SimpleNamespace(info=lambda *a, **kw: None)

    for name, mod in [
        ("vllm.models", types.ModuleType("vllm.models")),
        ("vllm.models.qwen4_exp", types.ModuleType("vllm.models.qwen4_exp")),
        ("vllm.models.qwen4_exp.amd", types.ModuleType("vllm.models.qwen4_exp.amd")),
        ("vllm.models.qwen4_exp.amd.model", qm_mod),
        ("vllm.v1", types.ModuleType("vllm.v1")),
        ("vllm.v1.worker", types.ModuleType("vllm.v1.worker")),
        ("vllm.v1.worker.gpu", types.ModuleType("vllm.v1.worker.gpu")),
        ("vllm.v1.worker.gpu.model_states", types.ModuleType("vllm.v1.worker.gpu.model_states")),
        ("vllm.v1.worker.gpu.model_states.mamba_hybrid", ms_mod),
        ("vllm.config", cfg_mod),
        ("vllm.logger", log_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(qwen4_npu, "enabled", lambda: True)
    monkeypatch.setattr(qwen4_npu, "install_step_capture", lambda _cls: None)
    monkeypatch.setattr(qwen4_npu, "_runtime", lambda _inner: object())
    monkeypatch.setattr(qwen4_npu._State, "rt", object())
    monkeypatch.setattr(qwen4_npu._State, "step", _fake_step(4096))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    seen = {}

    def fake_forward(*args, **kwargs):
        seen["deepstack"] = args[6]
        return "banks2_out"

    monkeypatch.setattr(qwen4_npu, "forward", fake_forward)

    qwen4_npu.register()

    inner = _fake_inner(hidden_size=2560)  # auto -> banks mode (Flash-Next)
    owner = FakeCG(inner)
    out = owner.forward(
        torch.zeros(4096, dtype=torch.long),
        torch.arange(4096, dtype=torch.long),
        inputs_embeds=torch.zeros(4096, 4),
    )
    assert out == "banks2_out"
    assert seen["deepstack"] is owner.payload
    assert owner.get_calls == [4096]
    assert owner.clear_calls == 1
