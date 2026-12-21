# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini DFlash 2 taps through the plugin's `model_forward` (CPU).

The draft (KRAFTON/Raon-1-mini-dflash2) reads the 4-stream mHC carriers at
fixed layer boundaries. `raon1_mini.model_forward` replaces the fork's layer
loop with fused residual sites (mix of site i + route of site i + 1 in one
launch), so the carriers it taps must be the fork's: same boundaries, same
order, stream-major [T, 4 * C]. The `strix::mhc_*` ops are swapped for the
fork's own torch math here, so both forwards must agree bit for bit and only
the loop structure is under test (the kernels have their own tests in
test_raon1_mini.py).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("vllm.models.raon1_mini.amd.model")

from strix_vllm.models.raon1 import mini as raon1_mini
from vllm.models.raon1_mini.amd import model as fork
from vllm.models.raon1_mini.amd.mhc import RaonMHC, mhc_aggregate, mhc_mix

STREAMS = 4
HIDDEN = 32


def _site(gen: torch.Generator) -> RaonMHC:
    config = SimpleNamespace(
        raon_mhc_streams=STREAMS,
        hidden_size=HIDDEN,
        raon_mhc_selector_eps=1e-6,
        raon_mhc_post_factor=2.0,
    )
    site = RaonMHC(config)
    with torch.no_grad():
        site.phi.copy_(torch.randn(site.phi.shape, generator=gen) * 0.05)
        site.alpha.copy_(torch.rand(3, generator=gen) + 0.5)
        site.bias.copy_(torch.randn(site.bias.shape, generator=gen) * 0.1)
        site.eta.fill_(0.3)
    site.process_weights_after_loading()
    return site


class _Branch(nn.Module):
    """A deterministic stand-in for an attention or MLP branch."""

    def __init__(self, gen: torch.Generator) -> None:
        super().__init__()
        self.w = torch.randn(HIDDEN, HIDDEN, generator=gen) / HIDDEN**0.5

    def forward(self, hidden_states, positions=None):
        return torch.tanh(hidden_states.float() @ self.w).to(hidden_states.dtype)


def _layer(gen: torch.Generator) -> fork.Raon1MiniDecoderLayer:
    layer = fork.Raon1MiniDecoderLayer.__new__(fork.Raon1MiniDecoderLayer)
    nn.Module.__init__(layer)
    layer.num_streams = STREAMS
    layer.is_moe = False
    layer.effort_alpha = 0.0
    layer.self_attn = _Branch(gen)
    layer.mlp = _Branch(gen)
    layer.self_attn_raon_mhc = _site(gen)
    layer.mlp_raon_mhc = _site(gen)
    layer.input_layernorm = fork.RaonParamNorm(HIDDEN, 1e-6)
    layer.post_attention_layernorm = fork.RaonParamNorm(HIDDEN, 1e-6)
    return layer


def _model(num_layers: int) -> fork.Raon1MiniModel:
    gen = torch.Generator().manual_seed(11)
    model = fork.Raon1MiniModel.__new__(fork.Raon1MiniModel)
    nn.Module.__init__(model)
    model.num_streams = STREAMS
    model.layers = nn.ModuleList(_layer(gen) for _ in range(num_layers))
    model.norm = fork.RaonParamNorm(HIDDEN, 1e-6)
    model.aux_hidden_state_layers = ()
    return model


def _pre(stream, site, norm):
    tokens, n, c = stream.shape
    h_pre, h_post, h_res = site.route(stream.view(tokens, n * c))
    branch_in = norm(mhc_aggregate(stream.float(), h_pre, stream.dtype))
    return (h_post, h_res), branch_in


def _post(stream, branch_out, coef):
    h_post, h_res = coef
    return mhc_mix(stream.float(), branch_out, h_post, h_res, stream.dtype)


def _post_pre(stream, branch_out, coef, site, norm):
    stream = _post(stream, branch_out, coef)
    coef, branch_in = _pre(stream, site, norm)
    return stream, coef, branch_in


@pytest.fixture
def torch_sites(monkeypatch):
    monkeypatch.setattr(raon1_mini, "mhc_ok", lambda model, stream: True)
    monkeypatch.setattr(raon1_mini, "mhc_pre", _pre)
    monkeypatch.setattr(raon1_mini, "mhc_post_pre", _post_pre)
    monkeypatch.setattr(raon1_mini, "mhc_post", _post)
    monkeypatch.setitem(raon1_mini._FORK, "model", fork.Raon1MiniModel.forward)


@pytest.mark.parametrize("tokens", [1, 8, 24])
@pytest.mark.parametrize(
    "taps",
    [
        (),
        (2, 4),  # the draft's pattern: carriers after interior layers
        (0, 1, 3, 5),  # the embedding carrier and the final carrier
    ],
)
def test_taps_match_the_fork(torch_sites, tokens, taps):
    num_layers = 5
    model = _model(num_layers)
    model.aux_hidden_state_layers = taps
    embeds = torch.randn(
        tokens, HIDDEN, generator=torch.Generator().manual_seed(tokens)
    ).to(torch.bfloat16)
    positions = torch.arange(tokens)

    want = fork.Raon1MiniModel.forward(model, None, positions, embeds)
    got = raon1_mini.model_forward(model, None, positions, embeds)
    if not taps:
        assert isinstance(got, torch.Tensor)
        assert torch.equal(got, want)
        return
    (hidden, aux), (want_hidden, want_aux) = got, want
    assert torch.equal(hidden, want_hidden)
    assert len(aux) == len(want_aux) == len(taps)
    for a, b in zip(aux, want_aux):
        assert a.shape == (tokens, STREAMS * HIDDEN)
        assert torch.equal(a, b)


def test_tap_is_the_carrier_after_the_layer(torch_sites):
    """Aux id L is the carrier after layer L - 1 (the draft's
    target_layer_ids + 1), flattened stream-major."""
    model = _model(3)
    embeds = torch.randn(4, HIDDEN).to(torch.bfloat16)
    positions = torch.arange(4)
    carrier = embeds.unsqueeze(1).expand(-1, STREAMS, -1).contiguous()
    carriers = [carrier]
    for layer in model.layers:
        carrier = layer(positions, carrier)
        carriers.append(carrier)
    model.aux_hidden_state_layers = (1, 2, 3)
    _, aux = raon1_mini.model_forward(model, None, positions, embeds)
    for tap, layer_id in zip(aux, (1, 2, 3)):
        assert torch.equal(tap.view(4, STREAMS, HIDDEN), carriers[layer_id])
