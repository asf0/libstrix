# SPDX-License-Identifier: GPL-3.0-only
"""Regression tests for Qwen4 NPU prefill deepstack & Qwen4ExpModel.forward hook.

Qwen4 NPU patches `Qwen4ExpModel.forward` directly instead of the outer
`Qwen4ExpForConditionalGeneration` / `Qwen4ExpForCausalLM` wrappers, so vLLM
owns `_get_deepstack_input_embeds` / `_clear_deepstack_input_embeds` and passes
the resolved `deepstack_input_embeds` straight into `Qwen4ExpModel.forward`.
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


def test_qwen4_npu_does_not_touch_vlm_deepstack_lifecycle():
    """vLLM owns _get/_clear_deepstack_input_embeds; libstrix must not call them."""
    for mod in (banks3_npu, qwen4_npu):
        src = inspect.getsource(mod)
        assert "_get_deepstack_input_embeds" not in src
        assert "_clear_deepstack_input_embeds" not in src


@pytest.mark.parametrize("n, want_path", [(4096, "banks3"), (2048, "unsplit")])
def test_banks3_maybe_forward_passes_deepstack_and_aux_args(monkeypatch, n, want_path):
    _fake_forward_context(monkeypatch)
    inner = _fake_inner(hidden_size=2048)

    monkeypatch.setattr(banks3_npu._State, "failed", False)
    monkeypatch.setattr(banks3_npu._State, "sizes", (1024, 2048))
    monkeypatch.setattr(banks3_npu, "_runtime", lambda _inner: object())
    monkeypatch.setattr(banks3_npu, "_checkpoints_bank_compatible", lambda _ib, _s: True)
    monkeypatch.setattr(banks3_npu.u4, "pick_step_rows", lambda *_a, **_kw: (1024, 1024))
    monkeypatch.setattr(qwen4_npu._State, "step", _fake_step(n))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    seen = {}

    def fake_banks3_forward(*args, **kwargs):
        seen.update(path="banks3", qsl=args[3], ngram=args[4], embeds=args[5], deepstack=args[6])
        return "banks3_out"

    def fake_unsplit_forward(*args, **kwargs):
        seen.update(path="unsplit", qsl=args[3], ngram=args[4], embeds=args[5], deepstack=args[6])
        return "unsplit_out"

    monkeypatch.setattr(banks3_npu, "forward", fake_banks3_forward)
    monkeypatch.setattr(banks3_npu, "forward_unsplit", fake_unsplit_forward)

    qsl = torch.tensor([0, n], dtype=torch.int32)
    ngram = object()
    embeds = torch.zeros(n, 4)
    deepstack = {"deepstack_input_embeds_0": torch.zeros(n, 4)}

    out = banks3_npu.maybe_forward(
        inner,
        lambda *a, **kw: pytest.fail("should not fall back to orig"),
        torch.zeros(n, dtype=torch.long),
        torch.arange(n, dtype=torch.long),
        None,
        embeds,
        qsl,
        ngram,
        deepstack,
    )
    assert out == f"{want_path}_out"
    assert seen["path"] == want_path
    assert seen["qsl"] is qsl
    assert seen["ngram"] is ngram
    assert seen["embeds"] is embeds
    assert seen["deepstack"] is deepstack


def test_banks3_maybe_forward_fallback_forwards_all_args(monkeypatch):
    _fake_forward_context(monkeypatch)
    inner = _fake_inner(hidden_size=2048)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    got = {}

    def orig(*args):
        got["args"] = args
        return "orig_out"

    n = 128  # below _MIN_TOKENS
    input_ids = torch.zeros(n, dtype=torch.long)
    positions = torch.arange(n, dtype=torch.long)
    embeds = torch.zeros(n, 4)
    qsl = torch.tensor([0, n], dtype=torch.int32)
    ngram = object()
    deepstack = {"deepstack_input_embeds_0": torch.zeros(n, 4)}

    out = banks3_npu.maybe_forward(
        inner, orig, input_ids, positions, None, embeds, qsl, ngram, deepstack
    )
    assert out == "orig_out"
    assert got["args"] == (inner, input_ids, positions, None, embeds, qsl, ngram, deepstack)


@pytest.mark.parametrize(
    "hidden_size, env_mode, want_path",
    [(2560, "auto", "banks3"), (2048, "auto", "banks3"), (2560, "banks", "banks2")],
)
def test_qwen4_npu_register_hooks_qwen4_exp_model_and_is_idempotent(
    monkeypatch, hidden_size, env_mode, want_path
):
    """register() patches only Qwen4ExpModel.forward and passes deepstack_input_embeds."""
    _fake_forward_context(monkeypatch)
    monkeypatch.setenv("STRIX_NPU_QWEN4_MODE", env_mode)

    class FakeModel:
        def __init__(self, hs: int):
            self.config = SimpleNamespace(hidden_size=hs)
            self.use_hc_sequence_parallel = False
            self.hyper_connection_mixer = object()
            self.start_layer = 0
            self.end_layer = 4
            self.layers = [object()] * 4

        def forward(
            self,
            input_ids,
            positions,
            intermediate_tensors=None,
            inputs_embeds=None,
            query_start_loc=None,
            ngram_context=None,
            deepstack_input_embeds=None,
        ):
            return ("orig", deepstack_input_embeds)

    class FakeModelState:
        def prepare_attn(self, *args, **kwargs):
            return None

    qm_mod = types.ModuleType("vllm.models.qwen4_exp.amd.model")
    qm_mod.Qwen4ExpModel = FakeModel
    ms_mod = types.ModuleType("vllm.v1.worker.gpu.model_states.mamba_hybrid")
    ms_mod.MambaHybridModelState = FakeModelState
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
        ("vllm.logger", log_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(qwen4_npu, "enabled", lambda: True)
    monkeypatch.setattr(qwen4_npu, "install_step_capture", lambda _cls: None)
    monkeypatch.setattr(qwen4_npu, "_runtime", lambda _inner: object())
    monkeypatch.setattr(qwen4_npu._State, "rt", object())
    monkeypatch.setattr(qwen4_npu._State, "step", _fake_step(4096))
    monkeypatch.setattr(banks3_npu._State, "failed", False)
    monkeypatch.setattr(banks3_npu._State, "sizes", (1024, 2048))
    monkeypatch.setattr(banks3_npu, "_runtime", lambda _inner: object())
    monkeypatch.setattr(banks3_npu, "_checkpoints_bank_compatible", lambda _ib, _s: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    seen = {}

    def fake_banks2_forward(*args, **kwargs):
        seen.update(path="banks2", deepstack=args[6])
        return "banks2_out"

    def fake_banks3_forward(*args, **kwargs):
        seen.update(path="banks3", deepstack=args[6])
        return "banks3_out"

    monkeypatch.setattr(qwen4_npu, "forward", fake_banks2_forward)
    monkeypatch.setattr(banks3_npu, "forward", fake_banks3_forward)

    qwen4_npu.register()
    first_patched = FakeModel.forward
    qwen4_npu.register()  # idempotent
    assert FakeModel.forward is first_patched

    model = FakeModel(hidden_size)
    deepstack = {"deepstack_input_embeds_0": torch.zeros(4096, 4)}
    out = model.forward(
        input_ids=torch.zeros(4096, dtype=torch.long),
        positions=torch.arange(4096, dtype=torch.long),
        intermediate_tensors=None,
        inputs_embeds=torch.zeros(4096, 4),
        query_start_loc=torch.tensor([0, 4096], dtype=torch.int32),
        ngram_context=None,
        deepstack_input_embeds=deepstack,
    )
    assert out == f"{want_path}_out"
    assert seen == {"path": want_path, "deepstack": deepstack}
