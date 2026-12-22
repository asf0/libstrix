# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for load-time abliteration binding and overlay identity."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
from strix_vllm import abliteration_runtime as runtime
from strix_vllm.abliteration import AbliterationSpec


def _spec(*, direction: torch.Tensor | None = None, layer: int = 0) -> AbliterationSpec:
    r = (
        torch.tensor([1.0, 0.0], dtype=torch.float32)
        if direction is None
        else direction
    )
    return AbliterationSpec(
        path=Path("overlay.safetensors"),
        layers={layer: 0.5},
        directions={layer: r.contiguous()},
        hidden_size=2,
        norm_preserving=True,
        positive_only=False,
    )


def test_bind_layer_uses_layer_device_and_ignores_inactive_layers():
    layer = torch.nn.Linear(2, 2, bias=False)
    spec = _spec()
    runtime.bind_layer(layer, spec, 0)

    bound = layer._strix_ablate_r
    assert bound.device == layer.weight.device
    assert bound.dtype == torch.float32
    assert bound.is_contiguous()
    assert layer._strix_ablate_alpha == 0.5
    assert runtime.has_bound_projection(layer)

    inactive = torch.nn.Linear(2, 2, bias=False)
    runtime.bind_layer(inactive, spec, 1)
    assert not runtime.has_bound_projection(inactive)


def test_fingerprint_covers_contents_and_large_layer_mask():
    first = _spec()
    second = _spec(direction=torch.tensor([0.0, 1.0]))
    assert runtime.fingerprint(first) != runtime.fingerprint(second)
    assert runtime.fingerprint(first) == runtime.fingerprint(_spec())

    high = _spec(layer=70)
    assert high.active_layer_mask == 1 << 70
    assert runtime.fingerprint(high)


def test_projection_helper_flattens_all_branches(monkeypatch):
    seen = []

    def fake_op(x, r, alpha, norm_preserving, positive_only):
        seen.append((x.shape, r, alpha, norm_preserving, positive_only))
        return x.clone()

    monkeypatch.setattr(
        torch.ops,
        "strix",
        SimpleNamespace(proj_ablate_bf16=fake_op),
        raising=False,
    )
    x = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4).to(torch.bfloat16)
    r = torch.tensor([1.0, 0.0], dtype=torch.float32)
    out = runtime._project_with_params(x, r, 0.25, True, False)

    assert out.shape == x.shape
    assert out.dtype == torch.bfloat16
    assert seen[0][0] == (8, 2)
    assert seen[0][2:] == (0.25, True, False)


def _assert_projection_cleared(layer: torch.nn.Module) -> None:
    x = torch.zeros(2, 2, dtype=torch.bfloat16)
    assert not runtime.has_bound_projection(layer)
    assert runtime.project_bound(x, layer) is x
    assert runtime._R_BUF not in layer._buffers
    for name in (
        runtime._R_BUF,
        runtime._ALPHA,
        runtime._NORM,
        runtime._POSITIVE,
        runtime._OWNED,
    ):
        assert name not in layer.__dict__


def test_bind_layer_disable_and_inactive_rebind_clear_owned_projection():
    layer = torch.nn.Linear(2, 2, bias=False)
    layer.register_buffer("user_buffer", torch.tensor([7]), persistent=False)
    layer.user_scalar = "keep"
    spec = _spec()

    runtime.bind_layer(layer, spec, 0)
    runtime.bind_layer(layer, None, 0)
    _assert_projection_cleared(layer)
    assert layer.user_buffer.item() == 7
    assert layer.user_scalar == "keep"

    runtime.bind_layer(layer, spec, 0)
    runtime.bind_layer(layer, spec, 1)
    _assert_projection_cleared(layer)
    assert layer.user_buffer.item() == 7
    assert layer.user_scalar == "keep"


def test_bind_layers_none_clears_every_owned_projection():
    stack = torch.nn.ModuleList(
        [torch.nn.Linear(2, 2, bias=False) for _ in range(2)]
    )
    for index, layer in enumerate(stack):
        runtime.bind_layer(layer, _spec(layer=index), index)

    runtime.bind_layers(stack, None)

    for layer in stack:
        _assert_projection_cleared(layer)


def test_clear_preserves_unowned_reserved_name_state():
    layer = torch.nn.Linear(2, 2, bias=False)
    user_direction = torch.tensor([0.0, 1.0])
    layer.register_buffer(runtime._R_BUF, user_direction, persistent=False)
    setattr(layer, runtime._ALPHA, 0.75)

    runtime.bind_layer(layer, None, 0)

    assert layer._strix_ablate_r is user_direction
    assert layer._strix_ablate_alpha == 0.75
    x = torch.zeros(2, 2, dtype=torch.bfloat16)
    assert runtime.project_bound(x, layer) is x
