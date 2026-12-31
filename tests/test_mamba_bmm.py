# SPDX-License-Identifier: GPL-3.0-only
"""Parity and CUDA-graph tests for Cascade's batched BMM HIP kernel."""

import pytest
import torch

import strix


pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")
OPS = torch.ops.strix


def _reference(a, b, cu, chunk_size):
    S, G, K = a.shape
    nchunks = cu.numel() - 1
    out = torch.zeros((nchunks, G, chunk_size, chunk_size), device=a.device, dtype=torch.float32)
    for c in range(nchunks):
        start, end = int(cu[c]), int(cu[c + 1])
        length = end - start
        for g in range(G):
            for i in range(chunk_size):
                for j in range(chunk_size):
                    total = 0.0
                    for k in range(K):
                        av = a[start + i, g, k].float() if i < length and k < K else 0.0
                        bv = b[start + j, g, k].float() if j < length and k < K else 0.0
                        total += av * bv
                    out[c, g, i, j] = total
    return out


def test_bmm_parity():
    torch.manual_seed(70)
    S, G, K, C = 5, 2, 4, 4
    a = torch.randn((S, G, K), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((S, G, K), device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 2, 5], device="cuda", dtype=torch.int32)
    out = OPS.mamba_bmm(a, b, cu, C)
    want = _reference(a, b, cu, C)
    torch.testing.assert_close(out, want, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("offset", (0, 1))
def test_bmm_split_view_parity(offset):
    torch.manual_seed(72 + offset)
    S, G, K, C = 5, 2, 8, 4
    # Match Cascade's last-dimension split views: sequence stride is larger
    # than G*K, and offset=1 also exercises unaligned vector loads.
    a_storage = torch.randn(
        (S, 2 * G * K + offset), device="cuda", dtype=torch.bfloat16
    )
    b_storage = torch.randn(
        (S, 2 * G * K + offset), device="cuda", dtype=torch.bfloat16
    )
    a = a_storage[:, offset : offset + G * K].view(S, G, K)
    b = b_storage[:, offset : offset + G * K].view(S, G, K)
    assert not a.is_contiguous() and not b.is_contiguous()
    cu = torch.tensor([0, 2, 5], device="cuda", dtype=torch.int32)
    out = OPS.mamba_bmm(a, b, cu, C)
    want = _reference(a, b, cu, C)
    torch.testing.assert_close(out, want, rtol=3e-2, atol=3e-2)


def test_bmm_cuda_graph_replay():
    torch.manual_seed(71)
    S, G, K, C = 5, 2, 4, 4
    a = torch.randn((S, G, K), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((S, G, K), device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 2, 5], device="cuda", dtype=torch.int32)

    def step():
        return OPS.mamba_bmm(a, b, cu, C)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step()
    for seed in (72, 73):
        a.copy_(torch.randn((S, G, K), device="cuda", dtype=torch.bfloat16))
        b.copy_(torch.randn((S, G, K), device="cuda", dtype=torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        want = step()
        assert torch.equal(captured, want)
