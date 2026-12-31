# SPDX-License-Identifier: GPL-3.0-only
"""Parity and CUDA-graph tests for Cascade's causal chunk-scan HIP kernel."""

import pytest
import torch

import strix


pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")
OPS = torch.ops.strix


def _reference(cb, x, dt, da, C, states, cu, seq_idx, D=None, initial_states=None):
    nchunks, ngroups, chunk_size, _ = cb.shape
    _, nheads, hdim = x.shape
    dstate = C.shape[2]
    out = torch.empty_like(x)
    ratio = nheads // ngroups
    for c in range(nchunks):
        start, end = int(cu[c]), int(cu[c + 1])
        length = end - start
        seq = int(seq_idx[c])
        seq_prev = int(seq_idx[c - 1]) if c > 0 else -1
        same_seq = seq == seq_prev
        for h in range(nheads):
            group = h // ratio
            prev = None
            if initial_states is not None and not same_seq and seq >= 0:
                prev = initial_states[seq, h]
            elif c > 0 and same_seq:
                prev = states[c - 1, h]
            acc = torch.zeros((chunk_size, hdim), device=x.device, dtype=torch.float32)
            if prev is not None:
                prev_bf16 = prev.float().to(torch.bfloat16).float()
                acc[:length] = C[start:end, group].float() @ prev_bf16.transpose(0, 1)
                acc *= torch.exp(da[h, c]).unsqueeze(1)
            for m0 in range(0, chunk_size, 64):
                m1 = min(m0 + 64, chunk_size)
                k_max = min(m0 + 64, length)
                if k_max == 0:
                    continue
                ms = torch.arange(m0, m1, device=x.device)
                ks = torch.arange(k_max, device=x.device)
                scale = torch.exp(
                    torch.clamp(da[h, c, m0:m1, None] - da[h, c, None, :k_max], max=0)
                ) * dt[h, c, None, :k_max]
                values = cb[c, group, m0:m1, :k_max].float() * scale
                values = torch.where(ms[:, None] >= ks[None, :], values, 0.0)
                values = values.to(torch.bfloat16).float()
                acc[m0:m1] += values @ x[start : start + k_max, h].float()
            if D is not None:
                dv = D[h].float()
                acc[:length] += x[start:end, h].float() * dv
            out[start:end, h] = acc[:length].to(torch.bfloat16)
    return out


def _inputs(S, H, HD, G, dstate, chunk_size, cu_values, seq_values, d_dtype=torch.bfloat16):
    nchunks = len(cu_values) - 1
    x = torch.randn((S, H, HD), device="cuda", dtype=torch.bfloat16)
    c_proj = torch.randn((S, G, dstate), device="cuda", dtype=torch.bfloat16)
    cb = torch.randn((nchunks, G, chunk_size, chunk_size), device="cuda", dtype=torch.float32) * 0.1
    dt = torch.rand((H, nchunks, chunk_size), device="cuda", dtype=torch.float32) * 0.1
    da = -torch.rand((H, nchunks, chunk_size), device="cuda", dtype=torch.float32) * 0.2
    states = torch.randn((nchunks, H, HD, dstate), device="cuda", dtype=torch.float32) * 0.1
    seq_idx = torch.tensor(seq_values, device="cuda", dtype=torch.int32)
    cu = torch.tensor(cu_values, device="cuda", dtype=torch.int32)
    D = torch.randn((H,), device="cuda", dtype=d_dtype)
    out = torch.empty_like(x)
    return cb, x, dt, da, c_proj, states, seq_idx, cu, D, out


@pytest.mark.parametrize("offset", (0, 1))
def test_chunk_scan_split_view_parity(offset):
    torch.manual_seed(100 + offset)
    S, H, HD, G, D, C = 5, 2, 64, 1, 128, 32
    dstate, chunk_size = D, C
    cb, x, dt, da, C, states, seq_idx, cu, D, out = _inputs(
        S, H, HD, G, D, C, [0, 3, 5], [0, 1]
    )
    # Reproduce last-dimension split views and, for offset=1, unaligned bases.
    x_storage = torch.randn((S, 2 * H * HD + offset), device="cuda", dtype=torch.bfloat16)
    c_storage = torch.randn((S, 2 * G * dstate + offset), device="cuda", dtype=torch.bfloat16)
    x = x_storage[:, offset : offset + H * HD].view(S, H, HD)
    C = c_storage[:, offset : offset + G * dstate].view(S, G, dstate)
    cb_storage = torch.randn((2, G, chunk_size, chunk_size + offset), device="cuda", dtype=torch.float32) * 0.1
    cb = cb_storage[..., offset : offset + chunk_size]
    assert not x.is_contiguous() and not C.is_contiguous()

    OPS.mamba_chunk_scan(cb, x, dt, da, C, states, seq_idx, cu, out, D, None)

    want = _reference(cb, x, dt, da, C, states, cu, seq_idx, D=D)
    torch.testing.assert_close(out, want, rtol=8e-2, atol=8e-2)


def test_chunk_scan_initial_and_previous_state_multi_tile():
    torch.manual_seed(110)
    S, H, HD, G, D, C = 130, 2, 64, 1, 128, 128
    dstate = D
    cb, x, dt, da, C, states, seq_idx, cu, D, out = _inputs(
        S, H, HD, G, D, C, [0, 65, 130], [0, 0], d_dtype=torch.float32
    )
    initial = torch.randn((1, H, HD, dstate), device="cuda", dtype=torch.float32) * 0.1

    OPS.mamba_chunk_scan(cb, x, dt, da, C, states, seq_idx, cu, out, D, initial)

    want = _reference(cb, x, dt, da, C, states, cu, seq_idx, D=D, initial_states=initial)
    torch.testing.assert_close(out, want, rtol=8e-2, atol=8e-2)


def test_chunk_scan_cuda_graph_replay():
    torch.manual_seed(120)
    S, H, HD, G, D, C = 5, 2, 64, 1, 128, 32
    cb, x, dt, da, C, states, seq_idx, cu, D, out = _inputs(
        S, H, HD, G, D, C, [0, 3, 5], [0, 1]
    )

    def step():
        OPS.mamba_chunk_scan(cb, x, dt, da, C, states, seq_idx, cu, out, D, None)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for seed in (121, 122):
        cb.copy_(torch.randn(cb.shape, device="cuda", dtype=torch.float32) * 0.1)
        x.copy_(torch.randn(x.shape, device="cuda", dtype=torch.bfloat16))
        C.copy_(torch.randn(C.shape, device="cuda", dtype=torch.bfloat16))
        dt.copy_(torch.rand(dt.shape, device="cuda", dtype=torch.float32) * 0.1)
        da.copy_(-torch.rand(da.shape, device="cuda", dtype=torch.float32) * 0.2)
        states.copy_(torch.randn(states.shape, device="cuda", dtype=torch.float32) * 0.1)
        D.copy_(torch.randn(D.shape, device="cuda", dtype=D.dtype))
        graph.replay()
        torch.cuda.synchronize()
        captured = out.clone()
        step()
        assert torch.equal(captured, out)


def test_chunk_scan_padding_chunks_and_alias_guard():
    torch.manual_seed(130)
    S, H, HD, G, D, C = 4, 2, 64, 1, 128, 32
    cb, x, dt, da, C_t, states, seq_idx, cu, D_t, out = _inputs(
        S, H, HD, G, D, C, [0, 2, 4], [-1, -1]
    )
    # Adjacent -1 padding chunks must not propagate states[chunk - 1].
    states.fill_(10.0)
    OPS.mamba_chunk_scan(cb, x, dt, da, C_t, states, seq_idx, cu, out, D_t, None)
    # Zeroed states should produce identical output for [-1, -1].
    out_zero = torch.empty_like(out)
    OPS.mamba_chunk_scan(cb, x, dt, da, C_t, torch.zeros_like(states), seq_idx, cu, out_zero, D_t, None)
    assert torch.equal(out, out_zero)
    with pytest.raises(RuntimeError, match="must not alias"):
        OPS.mamba_chunk_scan(cb, x, dt, da, C_t, states, seq_idx, cu, x, D_t, None)
