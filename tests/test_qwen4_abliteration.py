# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for Qwen4 post-layer abliteration hooks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from strix_vllm.abliteration import AbliterationSpec
from strix_vllm.models.qwen4 import abliteration as q4_abliteration


class _HC(torch.nn.Module):
    def __init__(self, hidden_size: int = 2):
        super().__init__()
        self.hc_norm = torch.nn.Module()
        self.hc_norm.weight = torch.nn.Parameter(
            torch.ones(hidden_size), requires_grad=False
        )

    def combine(self, hidden, block_output, injection):
        # Four HC branches, each with hidden_size columns.
        return (
            hidden
            + block_output.repeat(1, 4)
            + injection.float().repeat(1, 2).to(hidden.dtype)
        )


class _Layer(torch.nn.Module):
    def __init__(self, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.mlp_hyper_connection = _HC()


def _spec(layer: int = 7) -> AbliterationSpec:
    return AbliterationSpec(
        path=Path("overlay.safetensors"),
        layers={layer: 0.5},
        directions={layer: torch.tensor([1.0, 0.0], dtype=torch.float32)},
        hidden_size=2,
        norm_preserving=True,
        positive_only=False,
    )


def _bind_one(monkeypatch, layer: _Layer) -> None:
    model = SimpleNamespace(layers=torch.nn.ModuleList([layer]))
    monkeypatch.setattr(q4_abliteration, "get_spec", lambda: _spec(layer.layer_idx))
    assert q4_abliteration.bind_model(model) == 1


def test_register_unset_and_disabled_are_noop(monkeypatch):
    def unexpected_load():
        raise AssertionError("registration must not resolve an overlay")

    monkeypatch.setattr(q4_abliteration, "get_spec", unexpected_load)
    monkeypatch.setattr(q4_abliteration, "_registered", False)
    monkeypatch.setattr(q4_abliteration, "_active", False)
    monkeypatch.delenv("STRIX_ABLITERATION_OVERLAY", raising=False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    q4_abliteration.register()
    assert not q4_abliteration._registered

    monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", "missing.safetensors")
    monkeypatch.setenv("STRIX_DISABLE", "abliteration")
    q4_abliteration.register()
    assert not q4_abliteration._registered
    assert not q4_abliteration._active


def test_bind_model_uses_global_layer_idx_and_marks_cleared(monkeypatch):
    active = _Layer(7)
    inactive = _Layer(8)
    model = SimpleNamespace(layers=torch.nn.ModuleList([active, inactive]))
    monkeypatch.setattr(q4_abliteration, "get_spec", lambda: _spec(7))

    assert q4_abliteration.bind_model(model) == 1
    assert q4_abliteration.has_bound_projection(active)
    assert not q4_abliteration.has_bound_projection(inactive)
    assert getattr(active.mlp_hyper_connection, q4_abliteration._CLEARED)


def test_bind_model_skips_pp_missing_placeholders(monkeypatch):
    active = _Layer(1)
    model = SimpleNamespace(
        start_layer=1,
        end_layer=2,
        layers=torch.nn.ModuleList([torch.nn.Identity(), active]),
    )
    monkeypatch.setattr(q4_abliteration, "get_spec", lambda: _spec(1))

    assert q4_abliteration.bind_model(model) == 1
    assert not q4_abliteration.has_bound_projection(model.layers[0])
    assert q4_abliteration.has_bound_projection(active)


def _assert_q4_projection_cleared(layer: _Layer) -> None:
    assert not q4_abliteration.has_bound_projection(layer)
    assert q4_abliteration._DIRECTION_BUF not in layer._buffers
    assert q4_abliteration._BOUND_OWNER not in layer.__dict__
    hc = layer.mlp_hyper_connection
    assert q4_abliteration._CLEARED not in hc.__dict__
    assert q4_abliteration._CLEARED_OWNER not in hc.__dict__
    assert not getattr(hc.combine, q4_abliteration._COMBINE_HOOK, False)


def test_bind_model_none_clears_real_layers_and_preserves_placeholders(monkeypatch):
    placeholder = torch.nn.Identity()
    active = _Layer(1)
    active.register_buffer("user_buffer", torch.tensor([7]), persistent=False)
    active.user_scalar = "keep"
    model = SimpleNamespace(
        start_layer=1,
        end_layer=2,
        layers=torch.nn.ModuleList([placeholder, active]),
    )
    monkeypatch.setattr(q4_abliteration, "get_spec", lambda: _spec(1))
    assert q4_abliteration.bind_model(model) == 1

    real_bind_layer = q4_abliteration.bind_layer
    clear_calls = []

    def record_bind(layer, spec, index):
        clear_calls.append((layer, spec, index))
        real_bind_layer(layer, spec, index)

    monkeypatch.setattr(q4_abliteration, "bind_layer", record_bind)

    def unexpected_lookup():
        raise AssertionError("explicit None must not perform a spec lookup")

    monkeypatch.setattr(q4_abliteration, "get_spec", unexpected_lookup)
    assert q4_abliteration.bind_model(model, None) == 0

    assert clear_calls == [(active, None, 1)]
    _assert_q4_projection_cleared(active)
    assert active.user_buffer.item() == 7
    assert active.user_scalar == "keep"
    assert not hasattr(placeholder, q4_abliteration._DIRECTION_BUF)
    assert q4_abliteration._BOUND_OWNER not in model.__dict__

    def lifecycle_error():
        raise RuntimeError("lifecycle lookup failed")

    monkeypatch.setattr(q4_abliteration, "get_spec", lifecycle_error)
    with pytest.raises(RuntimeError, match="lifecycle lookup failed"):
        q4_abliteration.bind_model(model)


def test_bind_model_rebind_clears_newly_inactive_layers(monkeypatch):
    first = _Layer(7)
    second = _Layer(8)
    model = SimpleNamespace(layers=torch.nn.ModuleList([first, second]))
    both = AbliterationSpec(
        path=Path("overlay.safetensors"),
        layers={7: 0.5, 8: 0.5},
        directions={
            7: torch.tensor([1.0, 0.0], dtype=torch.float32),
            8: torch.tensor([1.0, 0.0], dtype=torch.float32),
        },
        hidden_size=2,
        norm_preserving=True,
        positive_only=False,
    )
    assert q4_abliteration.bind_model(model, both) == 2
    assert q4_abliteration.bind_model(model, _spec(8)) == 1

    _assert_q4_projection_cleared(first)
    assert q4_abliteration.has_bound_projection(second)
    assert getattr(model, q4_abliteration._BOUND_OWNER)

    assert q4_abliteration.bind_model(model, None) == 0
    _assert_q4_projection_cleared(second)
    assert q4_abliteration._BOUND_OWNER not in model.__dict__


def test_layer_hook_projects_four_branches_and_preserves_hc_mix_tap(monkeypatch):
    layer = _Layer(7)
    _bind_one(monkeypatch, layer)
    hidden = torch.zeros(3, 8, dtype=torch.bfloat16)
    block_output = torch.ones(3, 2, dtype=torch.bfloat16)
    injection = torch.zeros(3, 4, dtype=torch.bfloat16)
    aux = torch.tensor([9.0])
    seen = []

    def fake_op(x, r, alpha, norm_preserving, positive_only):
        seen.append((x.shape, alpha))
        return x + 1

    monkeypatch.setattr(
        torch.ops,
        "strix",
        SimpleNamespace(proj_ablate_bf16=fake_op),
        raising=False,
    )

    def original(self, *args, **kwargs):
        return hidden, block_output, injection, aux

    out = q4_abliteration._wrap_layer_forward(original)(layer)
    assert len(out) == 4
    assert out[0].shape == hidden.shape
    assert out[1] is None and out[2] is None
    assert out[3] is aux
    assert seen == [(torch.Size([12, 2]), 0.5)]
    assert q4_abliteration.combine_pending(layer, out[0], out[1], out[2]) is out[0]


def test_inactive_layer_is_not_projected(monkeypatch):
    layer = _Layer(8)
    hidden = torch.zeros(2, 8, dtype=torch.bfloat16)
    block_output = torch.ones(2, 2, dtype=torch.bfloat16)
    injection = torch.zeros(2, 4, dtype=torch.bfloat16)

    def unexpected_op(*args):
        raise AssertionError("inactive layer called the native projection")

    monkeypatch.setattr(
        torch.ops,
        "strix",
        SimpleNamespace(proj_ablate_bf16=unexpected_op),
        raising=False,
    )
    out = q4_abliteration.project_post_layer(layer, hidden, block_output, injection)
    assert out[0] is hidden
    assert out[1] is block_output and out[2] is injection


def test_mono_forward_falls_back_only_for_active_overlay(monkeypatch):
    sentinel = object()
    wrapped = q4_abliteration._wrap_mono_forward(lambda self, *args, **kwargs: sentinel)
    monkeypatch.setattr(q4_abliteration, "_active", True)
    assert wrapped(object()) is None
    monkeypatch.setattr(q4_abliteration, "_active", False)
    assert wrapped(object()) is sentinel


def test_specialized_decode_build_is_disabled_with_overlay(monkeypatch):
    sentinel = object()
    wrapped = q4_abliteration._wrap_build_specialized_decode(
        lambda model, config: sentinel
    )
    monkeypatch.setattr(q4_abliteration, "_registration_spec", _spec())
    assert wrapped(object(), object()) is None
    monkeypatch.setattr(q4_abliteration, "_registration_spec", None)
    assert wrapped(object(), object()) is sentinel


def test_cleared_combine_is_identity_only_for_marked_layer():
    layer = _Layer(7)
    hidden = torch.zeros(2, 8, dtype=torch.bfloat16)
    block_output = torch.ones(2, 2, dtype=torch.bfloat16)
    injection = torch.zeros(2, 4, dtype=torch.bfloat16)
    hc = layer.mlp_hyper_connection

    q4_abliteration._mark_cleared(layer)
    combined = hc.combine(hidden, block_output, injection)
    assert combined.shape == hidden.shape
    assert hc.combine(hidden, None, None) is hidden


def test_bind_model_local_pp_stack_uses_global_indices(monkeypatch):
    first = _Layer(3)
    second = _Layer(4)
    # Local stacks do not carry layer_idx; start_layer supplies the global base.
    del first.layer_idx
    del second.layer_idx
    model = SimpleNamespace(
        start_layer=3,
        end_layer=5,
        layers=torch.nn.ModuleList([first, second]),
    )
    monkeypatch.setattr(q4_abliteration, "get_spec", lambda: _spec(4))

    assert q4_abliteration.bind_model(model) == 1
    assert not q4_abliteration.has_bound_projection(first)
    assert q4_abliteration.has_bound_projection(second)


def test_bind_model_mtp_predictor_uses_global_indices(monkeypatch):
    first = _Layer(40)
    second = _Layer(41)
    model = SimpleNamespace(
        mtp_start_layer_idx=40,
        layers=torch.nn.ModuleList([first, second]),
    )
    monkeypatch.setattr(q4_abliteration, "get_spec", lambda: _spec(41))

    assert q4_abliteration.bind_model(model) == 1
    assert not q4_abliteration.has_bound_projection(first)
    assert q4_abliteration.has_bound_projection(second)


def test_model_init_and_process_hooks_bind_global_layer(monkeypatch):
    layer = _Layer(41)
    model = SimpleNamespace(
        layers=torch.nn.ModuleList([layer]), hyper_connection_mixer=None
    )

    def unexpected_load():
        raise AssertionError("load-time hook resolved the overlay again")

    monkeypatch.setattr(q4_abliteration, "get_spec", unexpected_load)
    monkeypatch.setattr(q4_abliteration, "_registration_spec", _spec(41))
    monkeypatch.setattr(q4_abliteration, "_registered", True)

    q4_abliteration._wrap_model_init(lambda self: None)(model)
    assert q4_abliteration.has_bound_projection(layer)

    # A second post-load pass is intentionally idempotent about the HC guard.
    q4_abliteration._wrap_process_weights(None)(model)
    assert q4_abliteration.has_bound_projection(layer)


def test_active_overlay_skips_unused_mono_build(monkeypatch):
    model = SimpleNamespace(
        layers=torch.nn.ModuleList(),
        hyper_connection_mixer=None,
        mono=object(),
        mono_forward=lambda: None,
    )
    seen = []
    monkeypatch.setattr(q4_abliteration, "_active", True)
    monkeypatch.setattr(q4_abliteration, "get_spec", lambda: None)

    def original(self):
        seen.append(self.mono is None)

    q4_abliteration._wrap_process_weights(original)(model)
    assert seen == [True]
    assert model.mono is None


def test_unbound_active_layer_is_an_explicit_error(monkeypatch):
    layer = _Layer(7)
    monkeypatch.setattr(q4_abliteration, "_active_indices", frozenset({7}))
    hidden = torch.zeros(2, 8, dtype=torch.bfloat16)
    block_output = torch.ones(2, 2, dtype=torch.bfloat16)
    injection = torch.zeros(2, 4, dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="no bound projection"):
        q4_abliteration.project_post_layer(layer, hidden, block_output, injection)


def test_partial_pending_state_is_rejected(monkeypatch):
    layer = _Layer(7)
    _bind_one(monkeypatch, layer)
    hidden = torch.zeros(2, 8, dtype=torch.bfloat16)
    block_output = torch.ones(2, 2, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="must be paired"):
        q4_abliteration.project_post_layer(layer, hidden, block_output, None)
    with pytest.raises(ValueError, match="must be paired"):
        q4_abliteration.combine_pending(layer, hidden, None, torch.zeros(2, 4))


def test_forward_projection_does_not_resolve_overlay(monkeypatch):
    layer = _Layer(7)
    _bind_one(monkeypatch, layer)
    hidden = torch.zeros(3, 8, dtype=torch.bfloat16)
    block_output = torch.ones(3, 2, dtype=torch.bfloat16)
    injection = torch.zeros(3, 4, dtype=torch.bfloat16)

    def unexpected_load():
        raise AssertionError("forward called get_spec")

    monkeypatch.setattr(q4_abliteration, "get_spec", unexpected_load)
    combine_guard = layer.mlp_hyper_connection.combine
    monkeypatch.setattr(
        torch.ops,
        "strix",
        SimpleNamespace(proj_ablate_bf16=lambda x, r, alpha, norm, positive: x.clone()),
        raising=False,
    )
    projected, block, injection_out = q4_abliteration.project_post_layer(
        layer, hidden, block_output, injection
    )
    assert projected.shape == hidden.shape
    assert block is None and injection_out is None
    assert layer.mlp_hyper_connection.combine is combine_guard


def test_mtp_specialized_call_falls_back_to_stock_forward(monkeypatch):
    class Dummy:
        def forward(self, *args, **kwargs):
            return ("stock", args, kwargs)

    wrapped = q4_abliteration._wrap_mtp_call(
        lambda self, *args, **kwargs: ("mono", args, kwargs)
    )
    dummy = Dummy()
    monkeypatch.setattr(q4_abliteration, "_active", True)
    assert wrapped(dummy, 1, key=2) == ("stock", (1,), {"key": 2})
    monkeypatch.setattr(q4_abliteration, "_active", False)
    assert wrapped(dummy, 1, key=2) == ("mono", (1,), {"key": 2})


def test_final_mixer_handles_cleared_pending_state():
    class Mixer:
        def mix(self, hidden):
            return ("mix", hidden)

        def combine_and_mix(self, hidden, block, injection):
            return ("combine", hidden, block, injection)

    mixer = Mixer()
    q4_abliteration._wrap_final_mixer(mixer)
    hidden = torch.zeros(2, 8, dtype=torch.bfloat16)
    block = torch.ones(2, 2, dtype=torch.bfloat16)
    injection = torch.zeros(2, 4, dtype=torch.bfloat16)

    mixed = mixer.combine_and_mix(hidden, None, None)
    assert mixed[0] == "mix" and mixed[1] is hidden
    combined = mixer.combine_and_mix(hidden, block, injection)
    assert combined[0] == "combine"
    assert combined[1] is hidden and combined[2] is block and combined[3] is injection
