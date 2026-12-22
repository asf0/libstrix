# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for Mistral 5 load-time abliteration binding and hook ordering."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from strix_vllm import abliteration_runtime as runtime
from strix_vllm.abliteration import AbliterationSpec
from strix_vllm.abliteration_runtime import has_bound_projection
from strix_vllm.models.mistral5 import abliteration as m5ab
from strix_vllm.models.mistral5 import ops as m5ops


def _spec(*indices: int, d: int = 4) -> AbliterationSpec:
    directions = {}
    for index in indices:
        r = torch.zeros(d, dtype=torch.float32)
        r[0] = 1.0
        directions[index] = r
    return AbliterationSpec(
        path=Path("test-abliteration.safetensors"),
        layers={index: 0.5 for index in indices},
        directions=directions,
        hidden_size=d,
        norm_preserving=False,
        positive_only=False,
    )


def _binding_root(count: int = 3) -> torch.nn.Module:
    root = torch.nn.Module()
    root.start_layer = 0
    root.end_layer = count
    root.layers = torch.nn.ModuleList(
        [torch.nn.LayerNorm(4) for _ in range(count)]
    )
    return root


def _assert_projection_cleared(layer: torch.nn.Module) -> None:
    assert not has_bound_projection(layer)
    for name in (
        runtime._R_BUF,
        runtime._ALPHA,
        runtime._NORM,
        runtime._POSITIVE,
        runtime._OWNED,
    ):
        assert name not in layer._buffers
        assert name not in layer.__dict__


def _fake_ml5_model(monkeypatch, model_cls, layer_cls):
    """Install just enough of the AMD model module for hook-order tests."""

    modules = {}
    parent = None
    for name in (
        "vllm",
        "vllm.models",
        "vllm.models.mistral",
        "vllm.models.mistral.mistral5",
        "vllm.models.mistral.mistral5.amd",
        "vllm.models.mistral.mistral5.amd.model",
    ):
        module = ModuleType(name)
        module.__path__ = []
        modules[name] = module
        monkeypatch.setitem(sys.modules, name, module)
        if parent is not None:
            setattr(parent, name.rsplit(".", 1)[-1], module)
        parent = module
    model_module = modules["vllm.models.mistral.mistral5.amd.model"]
    model_module.Mistral5Model = model_cls
    model_module.Mistral5DecoderLayer = layer_cls


def test_register_unset_and_disabled_are_noop(monkeypatch):
    monkeypatch.setattr(m5ab, "_SPEC", None)
    monkeypatch.delenv("STRIX_ABLITERATION_OVERLAY", raising=False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    assert m5ab.register() is None
    assert not m5ab.active()

    monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", "/does/not/exist")
    monkeypatch.setenv("STRIX_DISABLE", "abliteration")
    monkeypatch.setattr(
        m5ab,
        "get_spec",
        lambda: pytest.fail("disabled registration must not load the overlay"),
    )
    assert m5ab.register() is None
    assert not m5ab.active()


def test_register_active_resolves_once_and_installs_hooks_once(monkeypatch):
    spec = _spec(0)
    installed = []
    monkeypatch.setattr(m5ab, "_SPEC", None)
    monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", "test-overlay")
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setattr(m5ab, "get_spec", lambda: spec)
    monkeypatch.setattr(m5ab, "_install_hooks", installed.append)

    assert m5ab.register() is spec
    assert m5ab.register() is spec
    assert installed == [spec]
    assert m5ab.active()


def test_post_load_finalization_rebinds_model(monkeypatch):
    spec = _spec(0)
    calls = []
    monkeypatch.setattr(m5ab, "bind_model", lambda root, value: calls.append((root, value)))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

    class Layer(torch.nn.Module):
        pass

    _fake_ml5_model(monkeypatch, Model, Layer)
    assert m5ab._install_hooks(spec) is True
    model = Model()
    model.process_weights_after_loading()
    assert calls == [(model, spec), (model, spec)]
    assert Model.process_weights_after_loading._strix_abliteration_process


def test_bind_model_uses_global_indices_and_submodule_device():
    root = _binding_root(4)
    root.start_layer = 2
    root.end_layer = 4
    spec = _spec(2)

    m5ab.bind_model(root, spec)

    assert not has_bound_projection(root.layers[0])
    assert not has_bound_projection(root.layers[1])
    assert has_bound_projection(root.layers[2])
    assert not has_bound_projection(root.layers[3])
    direction = root.layers[2]._strix_ablate_r
    assert direction.device == next(root.layers[2].parameters()).device
    assert direction.dtype == torch.float32
    assert "_strix_ablate_r" in root.layers[2]._non_persistent_buffers_set


def test_bind_model_skips_pp_placeholders_and_uses_nested_wrapper(monkeypatch):
    inner = _binding_root(4)
    inner.start_layer = 1
    inner.end_layer = 3
    inner.layers[0] = torch.nn.Module()
    inner.layers[3] = torch.nn.Module()
    causal = torch.nn.Module()
    causal.model = inner
    conditional = torch.nn.Module()
    conditional.language_model = causal
    # A vision wrapper may also have a generic ``model`` attribute.  The text
    # language model must win over that unrelated stack.
    conditional.model = _binding_root(2)

    m5ab.bind_model(conditional, _spec(0, 1, 2, 3))

    assert not has_bound_projection(inner.layers[0])
    assert has_bound_projection(inner.layers[1])
    assert has_bound_projection(inner.layers[2])
    assert not has_bound_projection(inner.layers[3])
    assert not has_bound_projection(conditional.model.layers[0])


def test_incomplete_pp_metadata_is_not_guessed():
    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList(
        [torch.nn.LayerNorm(4), torch.nn.LayerNorm(4)]
    )
    inner.layers[0].layer_idx = 2
    inner.layers[1].layer_idx = 3
    root = torch.nn.Module()
    root.model = inner

    # Explicit indices alone are insufficient without a trusted PP range.
    m5ab.bind_model(root, _spec(2, 3))
    assert not has_bound_projection(inner.layers[0])
    assert not has_bound_projection(inner.layers[1])
    with pytest.raises(ValueError, match="start_layer and end_layer"):
        m5ab.layer_at(inner, 2)

    # A missing end_layer must not default to the full list length.
    inner.start_layer = 2
    m5ab.bind_model(inner, _spec(2, 3))
    assert not has_bound_projection(inner.layers[0])
    assert not has_bound_projection(inner.layers[1])


def test_bind_model_supports_local_stack_and_explicit_layer_idx():
    local = torch.nn.Module()
    local.start_layer = 2
    local.end_layer = 4
    local.layers = torch.nn.ModuleList(
        [torch.nn.LayerNorm(4), torch.nn.LayerNorm(4)]
    )
    local.layers[0].layer_idx = 2
    local.layers[1].layer_idx = 3

    m5ab.bind_model(local, _spec(2, 3))

    assert has_bound_projection(local.layers[0])
    assert has_bound_projection(local.layers[1])
    assert local.layers[0]._strix_ablate_alpha == 0.5


def test_bind_model_none_clears_local_pp_layers_with_global_indices(monkeypatch):
    local = torch.nn.Module()
    local.start_layer = 2
    local.end_layer = 4
    local.layers = torch.nn.ModuleList(
        [torch.nn.LayerNorm(4), torch.nn.LayerNorm(4)]
    )
    local.layers[0].register_buffer(
        "user_buffer", torch.tensor([7]), persistent=False
    )
    local.layers[0].user_scalar = "keep"
    m5ab.bind_model(local, _spec(2, 3))
    assert getattr(local, m5ab._BOUND_OWNER)
    assert all(getattr(layer, m5ab._BOUND_OWNER) for layer in local.layers)

    real_bind_layer = m5ab.bind_layer
    clear_calls = []

    def record_clear(layer, spec, index):
        clear_calls.append((layer, spec, index))
        real_bind_layer(layer, spec, index)

    monkeypatch.setattr(m5ab, "bind_layer", record_clear)
    wrapper = torch.nn.Module()
    wrapper.model = local
    m5ab.bind_model(wrapper, None)

    assert clear_calls == [
        (local.layers[0], None, 2),
        (local.layers[1], None, 3),
    ]
    for layer in local.layers:
        _assert_projection_cleared(layer)
        assert m5ab._BOUND_OWNER not in layer.__dict__
    assert m5ab._BOUND_OWNER not in local.__dict__
    assert local.layers[0].user_buffer.item() == 7
    assert local.layers[0].user_scalar == "keep"


def test_bind_model_rebind_clears_newly_inactive_layers_and_pp_placeholders():
    root = _binding_root(4)
    root.start_layer = 1
    root.end_layer = 3
    root.layers[0] = torch.nn.Module()
    root.layers[3] = torch.nn.Module()
    m5ab.bind_model(root, _spec(1, 2))
    assert has_bound_projection(root.layers[1])
    assert has_bound_projection(root.layers[2])

    m5ab.bind_model(root, _spec(2))

    _assert_projection_cleared(root.layers[1])
    assert has_bound_projection(root.layers[2])
    assert m5ab._BOUND_OWNER not in root.layers[1].__dict__
    assert getattr(root.layers[2], m5ab._BOUND_OWNER)
    assert getattr(root, m5ab._BOUND_OWNER)
    assert not has_bound_projection(root.layers[0])
    assert not has_bound_projection(root.layers[3])

    m5ab.bind_model(root, _spec())
    _assert_projection_cleared(root.layers[2])
    assert m5ab._BOUND_OWNER not in root.__dict__


def test_bind_model_clear_preserves_unowned_reserved_name_state():
    root = _binding_root(1)
    layer = root.layers[0]
    user_direction = torch.tensor([0.0, 1.0])
    layer.register_buffer(runtime._R_BUF, user_direction, persistent=False)
    setattr(layer, runtime._ALPHA, 0.75)

    m5ab.bind_model(root, None)

    assert layer._strix_ablate_r is user_direction
    assert layer._strix_ablate_alpha == 0.75
    assert not has_bound_projection(layer)
    assert m5ab._BOUND_OWNER not in layer.__dict__
    assert m5ab._BOUND_OWNER not in root.__dict__


def test_full_pp_stack_ignores_misleading_local_layer_idx():
    root = _binding_root(4)
    root.start_layer = 1
    root.end_layer = 3
    root.layers[1].layer_idx = 0
    root.layers[2].layer_idx = 1

    m5ab.bind_model(root, _spec(1, 2))

    assert has_bound_projection(root.layers[1])
    assert has_bound_projection(root.layers[2])
    assert m5ab.layer_at(root, 1) is root.layers[1]
    assert m5ab.layer_at(root, 2) is root.layers[2]


def test_local_stack_rejects_mismatched_layer_idx():
    local = torch.nn.Module()
    local.start_layer = 2
    local.end_layer = 4
    local.layers = torch.nn.ModuleList(
        [torch.nn.LayerNorm(4), torch.nn.LayerNorm(4)]
    )
    local.layers[0].layer_idx = 0

    with pytest.raises(ValueError, match="does not match global"):
        m5ab.bind_model(local, _spec(2))
    assert m5ab.layer_at(local, 2) is local.layers[0]
    assert m5ab.layer_at(local, 3) is local.layers[1]


def test_register_retries_when_hook_installation_is_incomplete(monkeypatch):
    spec = _spec(0)
    attempts = []
    monkeypatch.setattr(m5ab, "_SPEC", None)
    monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", "test-overlay")
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setattr(m5ab, "get_spec", lambda: spec)

    def incomplete(_spec):
        attempts.append(_spec)
        return len(attempts) > 1

    monkeypatch.setattr(m5ab, "_install_hooks", incomplete)

    assert m5ab.register() is None
    assert not m5ab.active()
    assert m5ab.register() is spec
    assert len(attempts) == 2
    assert all(attempt is spec for attempt in attempts)


def test_stock_fallback_is_idempotent_and_never_double_wraps(monkeypatch):
    def stock_model_forward(self):
        return None

    def stock_layer_forward(self, positions, residual_streams):
        return residual_streams

    model_cls = type("Mistral5Model", (), {"forward": stock_model_forward})
    layer_cls = type(
        "Mistral5DecoderLayer", (), {"forward": stock_layer_forward}
    )
    _fake_ml5_model(monkeypatch, model_cls, layer_cls)
    monkeypatch.setattr(m5ab, "active", lambda: True)

    m5ab.install_stock_layer_hook()
    fallback = layer_cls.forward
    assert getattr(fallback, "_strix_abliteration", False)
    m5ab.install_stock_layer_hook()
    assert layer_cls.forward is fallback

    def optimized_forward(self, positions, residual_streams):
        return residual_streams

    optimized_forward._strix = True
    layer_cls.forward = optimized_forward
    m5ab.install_stock_layer_hook()
    assert layer_cls.forward is optimized_forward

    layer_cls.forward = stock_layer_forward
    cross_layer_forward = stock_model_forward
    cross_layer_forward._strix = True
    model_cls.forward = cross_layer_forward
    m5ab.install_stock_layer_hook()
    assert layer_cls.forward is stock_layer_forward


def test_project_post_layer_is_noop_for_unbound_layer(monkeypatch):
    root = _binding_root(1)
    layer = root.layers[0]
    m5ab.bind_model(root, _spec(0))
    calls = []

    def fake_project(x, bound_layer):
        calls.append((x, bound_layer))
        return x + 1

    monkeypatch.setattr(m5ab, "project_bound", fake_project)
    streams = torch.zeros((2, 2, 4), dtype=torch.bfloat16)
    out = m5ab.project_post_layer(streams, layer)
    assert out.shape == streams.shape
    assert len(calls) == 1 and calls[0][1] is layer
    torch.testing.assert_close(out, torch.ones_like(streams))

    unbound = torch.nn.LayerNorm(4)
    assert m5ab.project_post_layer(streams, unbound) is streams
    fp32 = torch.zeros((2, 2, 4), dtype=torch.float32)
    assert m5ab.project_post_layer(fp32, unbound) is fp32
    assert len(calls) == 1


def test_fp32_residual_is_rejected_before_native_projection(monkeypatch):
    root = _binding_root(1)
    m5ab.bind_model(root, _spec(0))
    monkeypatch.setattr(
        m5ab,
        "project_bound",
        lambda *args: pytest.fail("FP32 must not reach the native projection"),
    )

    with pytest.raises(TypeError, match="residual_in_fp32"):
        m5ab.project_post_layer(
            torch.zeros((2, 2, 4), dtype=torch.float32), root.layers[0]
        )

    fp32_root = _binding_root(1)
    fp32_root.residual_in_fp32 = True
    with pytest.raises(ValueError, match="residual_in_fp32"):
        m5ab.bind_model(fp32_root, _spec(0))
    assert not has_bound_projection(fp32_root.layers[0])


class _Conn:
    def __init__(self, streams: int):
        self.num_residuals = streams
        self.write_calls = 0
        self.last_update = None
        self.last_read_input = None

    def read_normed(self, hidden_states, norm):
        self.last_read_input = hidden_states
        return hidden_states.view(
            hidden_states.shape[0], self.num_residuals, -1
        ).mean(dim=1)

    def write(self, hidden_states, update):
        self.write_calls += 1
        self.last_update = update
        return (
            hidden_states.view(
                hidden_states.shape[0], self.num_residuals, -1
            )
            + update.unsqueeze(1)
        ).flatten(1)


class _GDP:
    def __call__(self, positions, normed):
        return normed * 0.1


class _MLP:
    def __call__(self, x):
        return x * 0.2


class _MoE:
    def __init__(self, streams: int, d: int):
        self.shortcut_wide_residual = _Conn(streams)
        self.shortcut_norm = SimpleNamespace(
            weight=torch.ones(d, dtype=torch.bfloat16),
            variance_epsilon=1e-5,
        )

    def __call__(self, x, shortcut1, shortcut2):
        self.last_routed = x * 0.3
        self.last_shared = x * 0.4
        return self.last_routed, self.last_shared


class _Decoder(torch.nn.Module):
    def __init__(self, streams: int, d: int, mlp):
        super().__init__()
        self.attention_wide_residual = _Conn(streams)
        self.ffn_wide_residual = _Conn(streams) if mlp is not None else None
        self.input_layernorm = torch.nn.LayerNorm(d)
        self.post_attention_layernorm = (
            torch.nn.LayerNorm(d) if mlp is not None else None
        )
        self.self_attn = _GDP()
        self.mlp = mlp


class _Model:
    def __init__(self, layers, streams: int, d: int):
        self.layers = layers
        self.start_layer = 0
        self.end_layer = len(layers)
        self.num_residual_streams = streams
        self.residual_in_fp32 = False
        self.wide_residual_readout = _Conn(streams)
        self.norm = SimpleNamespace(
            weight=torch.ones(d, dtype=torch.bfloat16),
            variance_epsilon=1e-5,
        )

    def embed_input_ids(self, input_ids):
        return input_ids


def test_model_dtype_guard_runs_before_layer_writes():
    streams, d = 2, 4
    layer = _Decoder(streams, d, _MLP())
    model = _Model([layer], streams, d)
    m5ab.bind_model(model, _spec(0, d=d))
    wrapped = m5ops._wrap_model_forward(
        _GDP,
        _MoE,
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
        dict,
    )
    hidden = torch.randn((3, d), dtype=torch.bfloat16)

    model.residual_in_fp32 = True
    with pytest.raises(TypeError, match="residual_in_fp32"):
        wrapped(model, None, torch.arange(3), inputs_embeds=hidden)
    assert layer.attention_wide_residual.write_calls == 0

    model.residual_in_fp32 = False
    with pytest.raises(TypeError, match="requires BF16"):
        wrapped(model, None, torch.arange(3), inputs_embeds=hidden.float())
    assert layer.attention_wide_residual.write_calls == 0


def test_optimized_layer_owns_projection_in_partial_registration(monkeypatch):
    streams, d = 2, 4
    no_mlp = _Decoder(streams, d, None)
    dense = _Decoder(streams, d, _MLP())
    moe = _MoE(streams, d)
    moe_layer = _Decoder(streams, d, moe)
    layers = [no_mlp, dense, moe_layer]
    model = _Model(layers, streams, d)
    m5ab.bind_model(model, _spec(0, 1, 2, d=d))
    projected = []

    def fake_project(x, layer):
        projected.append(layer)
        return x

    monkeypatch.setattr(m5ab, "project_bound", fake_project)
    optimized = m5ops._wrap_decoder_layer_forward(_GDP, _MoE)

    def stock_model_forward(self):
        return None

    model_cls = type("Mistral5Model", (), {"forward": stock_model_forward})
    layer_cls = type(
        "Mistral5DecoderLayer", (), {"forward": optimized}
    )
    _fake_ml5_model(monkeypatch, model_cls, layer_cls)
    monkeypatch.setattr(m5ab, "active", lambda: True)

    # A previous optimized-layer patch with no model wrapper is a partial
    # registration.  The fallback must leave the optimized wrapper in place;
    # that wrapper itself owns the post-write projection.
    m5ab.install_stock_layer_hook()
    assert layer_cls.forward is optimized

    hidden = torch.randn((3, d), dtype=torch.bfloat16)
    residual = hidden.repeat(1, streams)
    for layer in layers:
        optimized(layer, torch.arange(3), residual)

    assert projected == layers
    assert no_mlp.attention_wide_residual.write_calls == 1
    assert dense.attention_wide_residual.write_calls == 1
    assert dense.ffn_wide_residual.write_calls == 1
    assert moe_layer.attention_wide_residual.write_calls == 1
    assert moe_layer.ffn_wide_residual.write_calls == 1
    torch.testing.assert_close(
        moe_layer.ffn_wide_residual.last_update,
        moe.last_routed + moe.last_shared,
    )


def test_cross_layer_active_dense_preserves_deferred_inactive_writes(monkeypatch):
    streams, d = 2, 4
    active_dense = _Decoder(streams, d, _MLP())
    inactive_no_mlp = _Decoder(streams, d, None)
    inactive_dense = _Decoder(streams, d, _MLP())
    model = _Model([active_dense, inactive_no_mlp, inactive_dense], streams, d)
    m5ab.bind_model(model, _spec(0, d=d))
    projected = []

    def fake_project(x, layer):
        projected.append(layer)
        return x + 1

    monkeypatch.setattr(m5ab, "project_bound", fake_project)
    wrapped = m5ops._wrap_model_forward(
        _GDP,
        _MoE,
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
        dict,
    )
    hidden = torch.randn((3, d), dtype=torch.bfloat16)
    wrapped(model, None, torch.arange(3), inputs_embeds=hidden)

    assert projected == [active_dense]
    assert active_dense.attention_wide_residual.write_calls == 1
    assert active_dense.ffn_wide_residual.write_calls == 1
    # The inactive no-MLP update is deferred, then materialized exactly once
    # before the next layer's attention read.
    assert inactive_no_mlp.attention_wide_residual.write_calls == 1
    assert inactive_dense.attention_wide_residual.write_calls == 1
    assert inactive_dense.ffn_wide_residual.write_calls == 1


def test_eager_active_boundaries_clear_pending_and_handle_moe_and_pp(monkeypatch):
    streams, d = 2, 4
    no_mlp = _Decoder(streams, d, None)
    dense = _Decoder(streams, d, _MLP())
    moe = _MoE(streams, d)
    moe_layer = _Decoder(streams, d, moe)
    layers = [no_mlp, dense, moe_layer]
    model = _Model(layers, streams, d)
    spec = _spec(0, 2, d=d)
    m5ab.bind_model(model, spec)

    projected = []

    def fake_project(x, layer):
        r = layer._strix_ablate_r
        alpha = layer._strix_ablate_alpha
        out = (x.view(-1, r.numel()) - alpha * r).to(x.dtype).view_as(x)
        projected.append((layer, x, out))
        return out

    monkeypatch.setattr(m5ab, "project_bound", fake_project)
    wrapped = m5ops._wrap_model_forward(
        _GDP,
        _MoE,
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
        dict,
    )
    h = torch.randn((3, d), dtype=torch.bfloat16)
    out = wrapped(model, None, torch.arange(3), inputs_embeds=h)

    assert out.shape == (3, d)
    assert [entry[0] for entry in projected] == [no_mlp, moe_layer]
    # The active no-MLP update is written once, not again at the next layer.
    assert no_mlp.attention_wide_residual.write_calls == 1
    # The inactive dense layer still uses the normal deferred final write.
    assert dense.ffn_wide_residual.write_calls == 1
    # Active MoE writes routed+shared once, then projects; final readout sees it.
    assert moe_layer.ffn_wide_residual.write_calls == 1
    torch.testing.assert_close(
        moe_layer.ffn_wide_residual.last_update,
        moe.last_routed + moe.last_shared,
    )
    torch.testing.assert_close(
        model.wide_residual_readout.last_read_input, projected[-1][2]
    )
    torch.testing.assert_close(
        dense.attention_wide_residual.last_read_input, projected[0][2]
    )

    # A non-last PP rank returns the projected fully written intermediate state.
    projected.clear()
    no_mlp.attention_wide_residual.write_calls = 0
    moe_layer.ffn_wide_residual.write_calls = 0
    pp_wrapped = m5ops._wrap_model_forward(
        _GDP,
        _MoE,
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=False),
        dict,
    )
    intermediate = pp_wrapped(model, None, torch.arange(3), inputs_embeds=h)
    assert set(intermediate) == {"hidden_states"}
    torch.testing.assert_close(
        intermediate["hidden_states"], projected[-1][2]
    )
    assert no_mlp.attention_wide_residual.write_calls == 1
    assert moe_layer.ffn_wide_residual.write_calls == 1


def test_bind_rejects_mismatched_hidden_size():
    streams, d = 2, 4
    layer = _Decoder(streams, d, _MLP())
    model = _Model([layer], streams, d)
    model.config = SimpleNamespace(hidden_size=8)
    # Direction width D=4 divides hidden_size=8; must still fail at bind time.
    with pytest.raises(ValueError, match="hidden size"):
        m5ab.bind_model(model, _spec(0, d=4))
    assert not m5ab.has_bound_projection(layer)
