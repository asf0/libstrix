# SPDX-License-Identifier: GPL-3.0-only
"""Parity and CUDA-graph tests for Cascade's native SSD HIP kernels."""

import pytest
import torch

import strix


pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")
OPS = torch.ops.strix


def _cumsum_ref(dt, A, bias, cu, chunk_size, softplus, dt_min, dt_max):
    S, H = dt.shape
    K = cu.numel() - 1
    dt_ref = torch.zeros((H, K, chunk_size), device=dt.device, dtype=torch.float32)
    dA_ref = torch.zeros_like(dt_ref)
    for c in range(K):
        begin, end = int(cu[c]), int(cu[c + 1])
        for h in range(H):
            total = 0.0
            for i in range(chunk_size):
                d = dt[begin + i, h].float() if i < end - begin else 0.0
                if bias is not None:
                    d = d + bias[h].float()
                if softplus and d <= 20:
                    d = torch.log1p(torch.exp(d))
                d = torch.clamp(d, dt_min, dt_max)
                if i >= end - begin:
                    d = 0.0
                dt_ref[h, c, i] = d
                total += d * A[h]
                dA_ref[h, c, i] = total
    return dA_ref, dt_ref


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])
def test_chunk_cumsum_parity(dtype, bias_dtype):
    torch.manual_seed(10)
    S, H, C = 5, 3, 4
    dt = torch.randn((S, H), device="cuda", dtype=dtype)
    A = torch.randn(H, device="cuda", dtype=torch.float32)
    bias = torch.randn(H, device="cuda", dtype=bias_dtype)
    cu = torch.tensor([0, 2, 5], device="cuda", dtype=torch.int32)
    dA, dt_out = OPS.mamba_chunk_cumsum(dt, A, bias, cu, C, True, -0.1, 0.2)
    want_dA, want_dt = _cumsum_ref(dt, A, bias, cu, C, True, -0.1, 0.2)
    torch.testing.assert_close(dt_out, want_dt, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(dA, want_dA, rtol=2e-4, atol=2e-4)


def _state_ref(states, dA, last, initial, final_indices):
    K, H, dim = states.shape
    C = dA.shape[-1]
    B = last.numel()
    out = torch.zeros_like(states)
    final = torch.zeros((3, H, dim), device=states.device, dtype=torch.float32)
    for b in range(B):
        start = 0 if b == 0 else int(last[b - 1]) + 1
        end = int(last[b]) + 1
        for h in range(H):
            for i in range(dim):
                state = initial[b, h, i] if initial is not None else 0.0
                for c in range(start, end):
                    state = torch.exp(dA[h, c, C - 1]) * state + states[c, h, i]
                    out[c, h, i] = state
                if final_indices is not None:
                    final[int(final_indices[b]), h, i] = state
    return out, final


def test_state_passing_parity():
    torch.manual_seed(20)
    K, H, dim, C = 3, 2, 5, 4
    states = torch.randn((K, H, dim), device="cuda", dtype=torch.float32)
    dA = -torch.rand((H, K, C), device="cuda", dtype=torch.float32)
    last = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    initial = torch.randn((2, H, dim), device="cuda", dtype=torch.float32)
    final_indices = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    out = OPS.mamba_state_passing(states, dA, last, initial, None, None)
    # The op has no final-state output in this call; check the main recurrence.
    want, _ = _state_ref(states, dA, last, initial, None)
    torch.testing.assert_close(out, want, rtol=2e-4, atol=2e-4)


def test_state_passing_final_slots():
    torch.manual_seed(21)
    K, H, dim, C = 3, 2, 5, 4
    states = torch.randn((K, H, dim), device="cuda", dtype=torch.float32)
    dA = -torch.rand((H, K, C), device="cuda", dtype=torch.float32)
    last = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    initial = torch.randn((2, H, dim), device="cuda", dtype=torch.float32)
    final_indices = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    final = torch.zeros((3, H, dim), device="cuda", dtype=torch.float32)
    out = OPS.mamba_state_passing(states, dA, last, initial, final, final_indices)
    want, want_final = _state_ref(states, dA, last, initial, final_indices)
    torch.testing.assert_close(out, want, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(final, want_final, rtol=2e-4, atol=2e-4)


def test_ssd_cuda_graph_replay():
    torch.manual_seed(30)
    S, H, C = 5, 3, 4
    dt = torch.randn((S, H), device="cuda", dtype=torch.bfloat16)
    A = torch.randn(H, device="cuda", dtype=torch.float32)
    bias = torch.randn(H, device="cuda", dtype=torch.float32)
    cu = torch.tensor([0, 2, 5], device="cuda", dtype=torch.int32)

    def cumsum_step():
        return OPS.mamba_chunk_cumsum(dt, A, bias, cu, C, True, -0.1, 0.2)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        cumsum_step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = cumsum_step()
    for seed in (31, 32):
        dt.copy_(torch.randn((S, H), device="cuda", dtype=torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        want_dA, want_dt = cumsum_step()
        assert torch.equal(captured[0], want_dA)
        assert torch.equal(captured[1], want_dt)

    K, H, dim = 3, 2, 5
    states = torch.randn((K, H, dim), device="cuda", dtype=torch.float32)
    dA = -torch.rand((H, K, C), device="cuda", dtype=torch.float32)
    last = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    initial = torch.randn((2, H, dim), device="cuda", dtype=torch.float32)

    def passing_step():
        return OPS.mamba_state_passing(states, dA, last, initial, None, None)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        passing_step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_out = passing_step()
    for seed in (33, 34):
        states.copy_(torch.randn((K, H, dim), device="cuda", dtype=torch.float32))
        graph.replay()
        torch.cuda.synchronize()
        want = passing_step()
        assert torch.equal(captured_out, want)
