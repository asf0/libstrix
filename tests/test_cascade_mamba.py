# SPDX-License-Identifier: GPL-3.0-only
"""Cascade Mamba2 convolution layout and native-kernel parity tests."""

import pytest
import torch

import strix


pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")
OPS = torch.ops.strix


def test_conv_update_unaligned_and_2d_indices():
    torch.manual_seed(40)
    batch, dim, width = 2, 16, 4
    x_store = torch.randn((batch * dim + 1,), device="cuda", dtype=torch.bfloat16)
    x = x_store[1:].view(batch, dim)  # two-byte misaligned base
    out_store = torch.full((batch * dim + 1,), float("nan"), device="cuda", dtype=torch.bfloat16)
    out = out_store[1:].view(batch, dim)
    weight = torch.randn((dim, width), device="cuda", dtype=torch.bfloat16)
    states = torch.randn((batch, dim, width - 1), device="cuda", dtype=torch.bfloat16)
    indices = torch.tensor([[0], [1]], device="cuda", dtype=torch.int32)
    x_ref, states_ref = x.clone(), states.clone()

    OPS.causal_conv1d_update_bf16(
        out, x, weight, None, states, indices, None, None, -1, False, True
    )

    expected = torch.empty_like(x_ref)
    for b in range(batch):
        for f in range(dim):
            acc = sum(
                weight[f, j].float() * states_ref[b, f, j].float()
                for j in range(width - 1)
            ) + weight[f, width - 1].float() * x_ref[b, f].float()
            expected[b, f] = acc / (1 + torch.exp(-acc))
    torch.testing.assert_close(out.float(), expected.float(), rtol=3e-2, atol=3e-2)
    expected_states = torch.cat((states_ref[:, :, 1:], x_ref.unsqueeze(-1)), dim=2)
    torch.testing.assert_close(states.float(), expected_states.float(), rtol=3e-2, atol=3e-2)


def test_conv_update_spec_2d_single_col_indices():
    """2D [batch, 1] conv_state_indices with num_accepted_tokens > 1 must index
    column 0 per sequence (matching vLLM Triton), never reading adjacent rows."""
    torch.manual_seed(41)
    batch, dim, width, npos = 2, 16, 4, 5
    x = torch.randn((batch, 2, dim), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    out = torch.full((batch, 2, dim), float("nan"), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    weight = torch.randn((dim, width), device="cuda", dtype=torch.bfloat16)
    states = torch.randn((batch, dim, npos), device="cuda", dtype=torch.bfloat16)
    indices_2d = torch.tensor([[0], [1]], device="cuda", dtype=torch.int32)
    nacc = torch.tensor([2, 2], device="cuda", dtype=torch.int32)

    states_1d = states.clone()
    out_1d = torch.full_like(x, float("nan"))
    OPS.causal_conv1d_update_bf16(
        out_1d, x, weight, None, states_1d, indices_2d.squeeze(1), nacc, None, -1, False, True
    )
    OPS.causal_conv1d_update_bf16(
        out, x, weight, None, states, indices_2d, nacc, None, -1, False, True
    )
    assert torch.equal(out.view(torch.int16), out_1d.view(torch.int16))
    assert torch.equal(states.view(torch.int16), states_1d.view(torch.int16))


def test_cascade_sigmoid_routing_parity():
    """Score-space sigmoid-bias top-6 routing matches NemotronHMoE's grouped_topk."""
    torch.manual_seed(42)
    tokens, experts, topk, scale = 8, 128, 6, 2.5
    logits = torch.randn((tokens, experts), device="cuda", dtype=torch.float32)
    bias = torch.randn((experts,), device="cuda", dtype=torch.float32) * 0.25
    weights = torch.empty((tokens, topk), device="cuda", dtype=torch.float32)
    ids = torch.empty((tokens, topk), device="cuda", dtype=torch.int32)
    OPS.mistral5_sigmoid_routing(weights, ids, logits, bias, None, scale, 1)

    orig_scores = logits.sigmoid()
    biased = orig_scores + bias.unsqueeze(0)
    want_ids = torch.topk(biased, k=topk, dim=-1, sorted=True).indices.to(torch.int32)
    want_w = orig_scores.gather(1, want_ids.long())
    want_w = (want_w / want_w.sum(dim=-1, keepdim=True)) * scale
    assert torch.equal(ids, want_ids)
    torch.testing.assert_close(weights, want_w, rtol=1e-5, atol=1e-5)
