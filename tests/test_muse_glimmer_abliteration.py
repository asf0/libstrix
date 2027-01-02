# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for Muse-Glimmer post-layer abliteration hooks."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch
from strix_vllm import abliteration_runtime as runtime
from strix_vllm.abliteration import AbliterationSpec
from strix_vllm.models.muse_glimmer import abliteration as muse_abliteration


def _spec(
    alpha: float = 0.5,
    direction_device: str | torch.device = "cpu",
    indices: tuple[int, ...] = (0,),
) -> AbliterationSpec:
    return AbliterationSpec(
        path=Path("unused-overlay.safetensors"),
        layers={index: alpha for index in indices},
        directions={
            index: torch.tensor(
                [1.0, 0.0, 0.0, 0.0], device=direction_device
            )
            for index in indices
        },
        hidden_size=4,
        norm_preserving=False,
        positive_only=False,
    )


class _Decoder(torch.nn.Module):
    def __init__(self, device: str | torch.device = "cpu"):
        super().__init__()
        # Muse decoder weights are nested; this exercises the recursive device
        # probe used by the Muse binding helper.
        self.child = torch.nn.Module()
        self.child.weight = torch.nn.Parameter(
            torch.zeros(4, device=device), requires_grad=False
        )
        self.h_post = torch.full((2, 4), 2.0, dtype=torch.bfloat16)
        self.res_mid = torch.full((2, 4), 3.0, dtype=torch.bfloat16)

    def forward(self, positions, hidden_states, residual):
        return self.h_post, self.res_mid


class _Model(torch.nn.Module):
    def __init__(self, device: str | torch.device = "cpu"):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Decoder(device), _Decoder(device)])


def _assert_projection_cleared(layer: torch.nn.Module) -> None:
    assert not runtime.has_bound_projection(layer)
    for name in (
        runtime._R_BUF,
        runtime._ALPHA,
        runtime._NORM,
        runtime._POSITIVE,
        runtime._OWNED,
    ):
        assert name not in layer._buffers
        assert name not in layer.__dict__


def _fake_muse_module(monkeypatch):
    """Install a minimal vllm model module for registration tests."""

    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    model_executor = types.ModuleType("vllm.model_executor")
    model_executor.__path__ = []
    models = types.ModuleType("vllm.model_executor.models")
    models.__path__ = []
    mg = types.ModuleType("vllm.model_executor.models.muse_glimmer")

    class Decoder(_Decoder):
        pass

    class Model(_Model):
        pass

    class Causal(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def load_weights(self, weights):
            return set(weights)

    mg.MuseGlimmerDecoderLayer = Decoder
    mg.MuseGlimmerModel = Model
    mg.MuseGlimmerForCausalLM = Causal
    mg.MuseGlimmerForConditionalGeneration = Causal
    models.muse_glimmer = mg
    model_executor.models = models
    vllm.model_executor = model_executor
    for name, module in (
        ("vllm", vllm),
        ("vllm.models.muse_glimmer.common.model", None),
        ("vllm.model_executor", model_executor),
        ("vllm.model_executor.models", models),
        ("vllm.model_executor.models.muse_glimmer", mg),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return mg


@pytest.mark.parametrize("disable", [None, "abliteration", "all"])
def test_registration_is_noop_when_unset_or_disabled(monkeypatch, disable):
    monkeypatch.setattr(muse_abliteration, "_installed", False)
    monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", "must-not-be-read")
    if disable is None:
        monkeypatch.delenv("STRIX_DISABLE", raising=False)
        monkeypatch.delenv("STRIX_ABLITERATION_OVERLAY", raising=False)
    else:
        monkeypatch.setenv("STRIX_DISABLE", disable)

    def unexpected_load():
        raise AssertionError("overlay loading must not happen for a no-op")

    monkeypatch.setattr(muse_abliteration._runtime, "get_spec", unexpected_load)
    muse_abliteration.register()
    assert not muse_abliteration._installed


def test_registration_binds_at_load_time(monkeypatch):
    monkeypatch.setattr(muse_abliteration, "_installed", False)
    monkeypatch.setenv("STRIX_ABLITERATION_OVERLAY", "unused")
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setattr(muse_abliteration._runtime, "get_spec", lambda: _spec())
    mg = _fake_muse_module(monkeypatch)

    muse_abliteration.register()
    assert mg.MuseGlimmerDecoderLayer.forward._strix_muse_abliteration
    model = mg.MuseGlimmerModel()
    assert runtime.has_bound_projection(model.layers[0])
    assert not runtime.has_bound_projection(model.layers[1])
    assert model.process_weights_after_loading._strix_muse_abliteration_process
    model.process_weights_after_loading()

    causal = mg.MuseGlimmerForCausalLM(model)
    assert causal.load_weights(weights=[]) == set()
    # Loading is also a binding boundary; it must not require a forward pass.
    assert runtime.has_bound_projection(model.layers[0])


def test_eager_wrapper_projects_only_first_post_layer_tensor(monkeypatch):
    layer = _Decoder()
    runtime.bind_layer(layer, _spec(), 0)
    wrapped = muse_abliteration._make_layer_forward(_Decoder.forward)
    seen = []

    def fake_project(x, bound_layer):
        seen.append((x, bound_layer))
        return x + 10

    monkeypatch.setattr(muse_abliteration._runtime, "project_bound", fake_project)
    monkeypatch.setattr(
        muse_abliteration._runtime,
        "get_spec",
        lambda: (_ for _ in ()).throw(AssertionError("forward overlay lookup")),
    )
    output = wrapped(
        layer,
        positions=None,
        hidden_states=torch.zeros((2, 4), dtype=torch.bfloat16),
        residual=None,
    )

    assert output[1] is layer.res_mid
    assert len(seen) == 1
    assert seen[0][1] is layer
    # Eager h_post is already the full state; do not add res_mid a second time.
    assert seen[0][0] is layer.h_post
    torch.testing.assert_close(output[0], layer.h_post + 10)


def test_inactive_eager_layer_is_unchanged(monkeypatch):
    layer = _Decoder()
    wrapped = muse_abliteration._make_layer_forward(_Decoder.forward)

    def unexpected_project(x, bound_layer):
        raise AssertionError("inactive layer must not be projected")

    monkeypatch.setattr(muse_abliteration._runtime, "project_bound", unexpected_project)
    output = wrapped(layer, None, torch.zeros((2, 4), dtype=torch.bfloat16), None)
    assert output[0] is layer.h_post
    assert output[1] is layer.res_mid


def test_binding_uses_nested_layer_device(monkeypatch):
    model = _Model(device="cpu")

    class _MetaDirectionSpec:
        def __init__(self):
            self.active_alphas = {0: 0.5}
            self.directions = {0: torch.tensor([1.0, 0.0, 0.0, 0.0], device="meta")}
            self.norm_preserving = False
            self.positive_only = False

        def to(self, device):
            # Do not try to copy data out of meta; just materialize the spec
            # double on the requested real device.
            return _spec(direction_device=device)

    # The recursive probe must select the nested CPU parameter and request a
    # spec placed there, rather than relying on the runtime's direct probe.
    monkeypatch.setattr(
        muse_abliteration._runtime, "get_spec", lambda: _MetaDirectionSpec()
    )
    muse_abliteration._bind_model(model)
    assert model.layers[0]._strix_ablate_r.device.type == "cpu"


def test_explicit_none_clears_all_owned_projections_without_runtime_lookup(
    monkeypatch,
):
    model = _Model()
    model.layers[0].register_buffer(
        "user_buffer", torch.tensor([7]), persistent=False
    )
    model.layers[0].user_scalar = "keep"
    muse_abliteration._bind_model(model, _spec(indices=(0, 1)))
    assert all(runtime.has_bound_projection(layer) for layer in model.layers)
    monkeypatch.setattr(
        muse_abliteration._runtime,
        "get_spec",
        lambda: pytest.fail("explicit clear must not resolve the lifecycle spec"),
    )

    muse_abliteration._bind_model(model, None)

    for layer in model.layers:
        _assert_projection_cleared(layer)
    assert model.layers[0].user_buffer.item() == 7
    assert model.layers[0].user_scalar == "keep"


def test_explicit_rebind_clears_newly_inactive_layers(monkeypatch):
    model = _Model()
    muse_abliteration._bind_model(model, _spec(indices=(0, 1)))
    monkeypatch.setattr(
        muse_abliteration._runtime,
        "get_spec",
        lambda: pytest.fail("explicit rebind must not resolve the lifecycle spec"),
    )

    muse_abliteration._bind_model(model, _spec(indices=(1,)))

    _assert_projection_cleared(model.layers[0])
    assert runtime.has_bound_projection(model.layers[1])


def test_normal_none_lookup_remains_noop(monkeypatch):
    model = _Model()
    runtime.bind_layer(model.layers[0], _spec(), 0)
    monkeypatch.setattr(muse_abliteration._runtime, "get_spec", lambda: None)

    muse_abliteration._bind_model(model)

    assert runtime.has_bound_projection(model.layers[0])


def test_normal_lookup_propagates_lifecycle_error_and_clear_preserves_user_state(
    monkeypatch,
):
    model = _Model()
    user_layer = model.layers[0]
    user_direction = torch.tensor([0.0, 1.0, 0.0, 0.0])
    user_layer.register_buffer(runtime._R_BUF, user_direction, persistent=False)
    setattr(user_layer, runtime._ALPHA, 0.75)
    runtime.bind_layer(model.layers[1], _spec(indices=(1,)), 1)
    monkeypatch.setattr(
        muse_abliteration._runtime,
        "get_spec",
        lambda: (_ for _ in ()).throw(RuntimeError("lifecycle changed")),
    )

    with pytest.raises(RuntimeError, match="lifecycle changed"):
        muse_abliteration._bind_model(model)
    assert runtime.has_bound_projection(model.layers[1])

    muse_abliteration._bind_model(model, None)
    _assert_projection_cleared(model.layers[1])
    assert user_layer._strix_ablate_r is user_direction
    assert user_layer._strix_ablate_alpha == 0.75
    assert not runtime.has_bound_projection(user_layer)


def test_npu_active_boundary_materializes_full_state(monkeypatch):
    pytest.importorskip("strix", exc_type=ImportError)
    from strix_vllm.models.muse_glimmer import npu as mg_npu

    layer = _Decoder()
    h_post = layer.h_post
    res_mid = layer.res_mid

    # Inactive layers retain the exact deferred pair.
    hidden, previous = mg_npu._materialize_npu_post_layer(layer, h_post, res_mid)
    assert hidden is h_post
    assert previous is res_mid

    runtime.bind_layer(layer, _spec(), 0)
    monkeypatch.setattr(
        mg_npu._abliteration_runtime,
        "get_spec",
        lambda: (_ for _ in ()).throw(AssertionError("forward overlay lookup")),
    )
    seen = []

    def fake_project(x, bound_layer):
        seen.append(x)
        return x + 10

    monkeypatch.setattr(mg_npu._abliteration_runtime, "project_bound", fake_project)
    hidden, previous = mg_npu._materialize_npu_post_layer(layer, h_post, res_mid)
    assert previous is None
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], res_mid + h_post)
    torch.testing.assert_close(hidden, res_mid + h_post + 10)


def test_npu_pipeline_residual_is_always_a_tensor():
    pytest.importorskip("strix", exc_type=ImportError)
    from strix_vllm.models.muse_glimmer import npu as mg_npu

    hidden = torch.ones((2, 4), dtype=torch.bfloat16)
    previous = torch.full((2, 4), 3.0, dtype=torch.bfloat16)
    assert mg_npu._npu_pipeline_residual(hidden, previous) is previous
    cleared = mg_npu._npu_pipeline_residual(hidden, None)
    assert cleared.shape == hidden.shape
    assert cleared.dtype == hidden.dtype
    assert not cleared.any()


def test_bind_rejects_mismatched_hidden_size():
    from types import SimpleNamespace

    model = _Model()
    model.config = SimpleNamespace(hidden_size=8)
    # Direction width D=4 divides hidden_size=8; must still fail at bind time.
    with pytest.raises(ValueError, match="hidden size"):
        muse_abliteration._bind_model(model, _spec(indices=(0,)))
    assert not runtime.has_bound_projection(model.layers[0])
