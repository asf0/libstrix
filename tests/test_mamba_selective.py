# SPDX-License-Identifier: GPL-3.0-only
"""Parity and CUDA-graph tests for Cascade's single-token SSM HIP update."""

import pytest
import torch

import strix


pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")
OPS = torch.ops.strix


def _inputs(x_dtype, v_dtype, seed=50):
    torch.manual_seed(seed)
    slots, heads, dim, dstate, groups, tokens = 4, 2, 3, 4, 1, 2
    state = torch.randn((slots, heads, dim, dstate), device="cuda", dtype=torch.float32)
    x = torch.randn((tokens, heads, dim), device="cuda", dtype=x_dtype)
    dt = torch.randn((tokens, heads), device="cuda", dtype=x_dtype).view(
        tokens, heads, 1
    ).expand(tokens, heads, dim)
    out = torch.zeros_like(x)
    A = torch.randn(heads, device="cuda", dtype=torch.float32).view(heads, 1, 1).expand(
        heads, dim, dstate
    )
    B = torch.randn((tokens, groups, dstate), device="cuda", dtype=x_dtype)
    C = torch.randn((tokens, groups, dstate), device="cuda", dtype=x_dtype)
    D = torch.randn(heads, device="cuda", dtype=v_dtype).view(heads, 1).expand(heads, dim)
    bias = torch.randn(heads, device="cuda", dtype=v_dtype).view(heads, 1).expand(heads, dim)
    indices = torch.tensor([[1], [2]], device="cuda", dtype=torch.int32)
    return state, x, dt, A, B, C, D, bias, indices, out


def _reference(state, x, dt, A, B, C, D, bias, indices):
    state = state.clone()
    out = torch.zeros_like(x, dtype=torch.float32)
    slots, heads, dim, dstate = state.shape
    tokens, groups = B.shape[0], B.shape[1]
    for b in range(tokens):
        state_idx = int(indices[b, 0])
        dst_idx = state_idx
        for h in range(heads):
            dt_value = dt[b, h, 0].float() + bias[h, 0].float()
            dt_value = torch.log1p(torch.exp(dt_value)) if dt_value <= 20 else dt_value
            dA = torch.exp(A[h, 0, 0].float() * dt_value)
            group = h // (heads // groups)
            for i in range(dim):
                x_value = x[b, h, i].float()
                dot = 0.0
                for n in range(dstate):
                    old = state[state_idx, h, i, n]
                    updated = old * dA + (B[b, group, n].float() * dt_value) * x_value
                    state[dst_idx, h, i, n] = updated
                    dot += updated * C[b, group, n].float()
                out[b, h, i] = dot + x_value * D[h, 0].float()
    return out, state


@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("v_dtype", [torch.bfloat16, torch.float32])
def test_selective_update_parity(x_dtype, v_dtype):
    state, x, dt, A, B, C, D, bias, indices, out = _inputs(x_dtype, v_dtype)
    state_ref = state.clone()
    OPS.mamba_selective_scan_update(out, state, x, dt, A, B, C, D, bias, indices, indices, 0, True)
    want_out, want_state = _reference(state_ref, x, dt, A, B, C, D, bias, indices)
    torch.testing.assert_close(out.float(), want_out.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(state, want_state, rtol=3e-2, atol=3e-2)


def test_selective_update_cuda_graph_replay():
    state, x, dt, A, B, C, D, bias, indices, out = _inputs(torch.bfloat16, torch.bfloat16, 60)

    def step():
        OPS.mamba_selective_scan_update(out, state, x, dt, A, B, C, D, bias, indices, indices, 0, True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for seed in (61, 62):
        fresh = _inputs(torch.bfloat16, torch.bfloat16, seed)
        for current, new in zip((state, x, B, C), (fresh[0], fresh[1], fresh[4], fresh[5])):
            current.copy_(new)
        graph.replay()
        torch.cuda.synchronize()
        want_out, want_state = _reference(fresh[0], fresh[1], dt, A, fresh[4], fresh[5], D, bias, indices)
        torch.testing.assert_close(out.float(), want_out.float(), rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(state, want_state, rtol=3e-2, atol=3e-2)


def test_selective_update_rejects_unsupported_dstate_and_2d_multi_token():
    slots, heads, dim, dstate, groups, tokens = 2, 2, 4, 132, 1, 1
    state = torch.zeros((slots, heads, dim, dstate), device="cuda", dtype=torch.float32)
    x = torch.zeros((tokens, heads, dim), device="cuda", dtype=torch.bfloat16)
    dt = torch.zeros((tokens, heads, 1), device="cuda", dtype=torch.bfloat16).expand(tokens, heads, dim)
    out = torch.zeros_like(x)
    A = torch.zeros((heads, 1, 1), device="cuda", dtype=torch.float32).expand(heads, dim, dstate)
    B = torch.zeros((tokens, groups, dstate), device="cuda", dtype=torch.bfloat16)
    C = torch.zeros((tokens, groups, dstate), device="cuda", dtype=torch.bfloat16)
    D = torch.zeros((heads, 1), device="cuda", dtype=torch.float32).expand(heads, dim)
    indices = torch.tensor([[1]], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="dstate <= 128"):
        OPS.mamba_selective_scan_update(out, state, x, dt, A, B, C, D, None, indices, indices, 0, True)

    state_ok, x_ok, dt_ok, A_ok, B_ok, C_ok, D_ok, bias_ok, _, out_ok = _inputs(
        torch.bfloat16, torch.bfloat16, 63
    )
    bad_indices = torch.tensor([[1, 2], [2, 3]], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="bad state indices"):
        OPS.mamba_selective_scan_update(
            out_ok, state_ok, x_ok, dt_ok, A_ok, B_ok, C_ok, D_ok, bias_ok,
            bad_indices, bad_indices, 0, True,
        )
