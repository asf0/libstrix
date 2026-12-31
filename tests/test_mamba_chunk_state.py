# SPDX-License-Identifier: GPL-3.0-only
"""Parity and CUDA-graph tests for Cascade's intra-chunk state HIP kernel."""

import pytest
import torch

import strix


pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")
OPS = torch.ops.strix


def _reference(x, b, dt, da, cu, chunk_size):
    seqlen, nheads, hdim = x.shape
    ngroups, dstate = b.shape[1:]
    nchunks = cu.numel() - 1
    out = torch.zeros((nchunks, nheads, hdim, dstate), device=x.device, dtype=torch.float32)
    ratio = nheads // ngroups
    for c in range(nchunks):
        start, end = int(cu[c]), int(cu[c + 1])
        length = end - start
        for h in range(nheads):
            group = h // ratio
            last = da[h, c, chunk_size - 1]
            scale = torch.exp(torch.clamp(last - da[h, c, :length], max=0)) * dt[h, c, :length]
            scaled_b = (b[start:end, group].float() * scale[:, None]).to(torch.bfloat16).float()
            out[c, h] = x[start:end, h].float().transpose(0, 1) @ scaled_b
    return out


@pytest.mark.parametrize("offset", (0, 1))
def test_chunk_state_split_view_parity(offset):
    torch.manual_seed(80 + offset)
    S, H, HD, G, D, C = 5, 4, 64, 2, 128, 32
    # These are the same last-dimension split-view layouts produced by
    # mamba_mixer2: the sequence stride is larger than the visible row width.
    x_storage = torch.randn((S, 2 * H * HD + offset), device="cuda", dtype=torch.bfloat16)
    b_storage = torch.randn((S, 2 * G * D + offset), device="cuda", dtype=torch.bfloat16)
    x = x_storage[:, offset : offset + H * HD].view(S, H, HD)
    b = b_storage[:, offset : offset + G * D].view(S, G, D)
    assert not x.is_contiguous() and not b.is_contiguous()
    dt = torch.rand((H, 2, C), device="cuda", dtype=torch.float32) * 0.1
    da = -torch.rand((H, 2, C), device="cuda", dtype=torch.float32) * 0.2
    cu = torch.tensor([0, 3, 5], device="cuda", dtype=torch.int32)
    states = torch.empty((2, H, HD, D), device="cuda", dtype=torch.float32)

    OPS.mamba_chunk_state(x, b, dt, da, cu, states)

    want = _reference(x, b, dt, da, cu, C)
    torch.testing.assert_close(states, want, rtol=5e-2, atol=5e-2)


def test_chunk_state_cuda_graph_replay():
    torch.manual_seed(90)
    S, H, HD, G, D, C = 5, 4, 64, 2, 128, 32
    x = torch.randn((S, H, HD), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((S, G, D), device="cuda", dtype=torch.bfloat16)
    dt = torch.rand((H, 2, C), device="cuda", dtype=torch.float32) * 0.1
    da = -torch.rand((H, 2, C), device="cuda", dtype=torch.float32) * 0.2
    cu = torch.tensor([0, 3, 5], device="cuda", dtype=torch.int32)
    states = torch.empty((2, H, HD, D), device="cuda", dtype=torch.float32)

    def step():
        OPS.mamba_chunk_state(x, b, dt, da, cu, states)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for seed in (91, 92):
        x.copy_(torch.randn((S, H, HD), device="cuda", dtype=torch.bfloat16))
        b.copy_(torch.randn((S, G, D), device="cuda", dtype=torch.bfloat16))
        dt.copy_(torch.rand((H, 2, C), device="cuda", dtype=torch.float32) * 0.1)
        da.copy_(-torch.rand((H, 2, C), device="cuda", dtype=torch.float32) * 0.2)
        graph.replay()
        torch.cuda.synchronize()
        captured = states.clone()
        step()
        assert torch.equal(captured, states)
