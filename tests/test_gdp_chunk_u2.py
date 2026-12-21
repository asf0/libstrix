# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for native U=2 GDP chunked prefill (gdp_chunk_u2_k128_v64_c64_bf16.hip)."""

import pytest
import torch

import strix  # noqa: F401

DEV = "cuda"


def _expand_u2(q, k, v, g, beta):
    """Reference U=2 expansion matching mistral_large5._expand_householder_updates."""
    t, hk, d = q.shape
    hv = v.shape[1]
    dv = v.shape[3]
    q_e = torch.zeros((t, 2, hk, d), dtype=q.dtype, device=q.device)
    q_e[:, 1] = q
    k_e = k.permute(0, 2, 1, 3).contiguous()
    v_e = v.permute(0, 2, 1, 3).contiguous()
    g_e = torch.zeros((t, 2, hv), dtype=g.dtype, device=g.device)
    g_e[:, 0] = g
    beta_e = beta.permute(0, 2, 1).contiguous()
    return (
        q_e.view(2 * t, hk, d),
        k_e.view(2 * t, hk, d),
        v_e.view(2 * t, hv, dv),
        g_e.view(2 * t, hv),
        beta_e.view(2 * t, hv),
    )


def _run_expanded(q, k, v, g, beta, init_state, cu_seqlens, l2norm=True):
    hv = v.shape[1]
    t = q.shape[0]
    q_e, k_e, v_e, g_e, beta_e = _expand_u2(q, k, v, g, beta)
    step_starts = (cu_seqlens * 2).to(torch.int32).contiguous()
    lens = step_starts[1:] - step_starts[:-1]
    chunks = (lens + 63) // 64
    chunk_offsets = torch.empty_like(step_starts)
    chunk_offsets[0] = 0
    chunk_offsets[1:] = chunks.cumsum(0)
    nseq = step_starts.numel() - 1
    t_exp = t * 2
    max_chunks = int(chunks.sum().item())
    o_e = torch.empty((t_exp, hv, 64), dtype=torch.bfloat16, device=q.device)
    fs = torch.empty_like(init_state)
    a = torch.empty((max_chunks, hv, 64, 64), dtype=torch.bfloat16, device=q.device)
    p = torch.empty_like(a)
    gc = torch.empty((max_chunks, hv, 64), dtype=torch.float32, device=q.device)
    torch.ops.strix.gdn_chunk_fwd_k128_v64_c64_bf16(
        o_e, fs, a, p, gc, q_e, k_e, v_e, g_e, beta_e,
        init_state.contiguous(), step_starts, chunk_offsets,
        max_chunks, 128.0**-0.5, l2norm,
    )
    return o_e[1::2], fs


def _run_native_u2(q, k, v, g, beta, init_state, cu_seqlens, l2norm=True):
    hv = v.shape[1]
    cu = cu_seqlens.to(torch.int32).contiguous()
    lens = cu[1:] - cu[:-1]
    chunks = (lens + 31) // 32
    chunk_offsets = torch.empty_like(cu)
    chunk_offsets[0] = 0
    chunk_offsets[1:] = chunks.cumsum(0)
    nseq = cu.numel() - 1
    max_chunks = int(chunks.sum().item())
    o = torch.empty((q.shape[0], hv, 64), dtype=torch.bfloat16, device=q.device)
    fs = torch.empty_like(init_state)
    a = torch.empty((max_chunks, hv, 64, 64), dtype=torch.bfloat16, device=q.device)
    p = torch.empty((max_chunks, hv, 32, 64), dtype=torch.bfloat16, device=q.device)
    gc = torch.empty((max_chunks, hv, 32), dtype=torch.float32, device=q.device)
    torch.ops.strix.gdp_chunk_fwd_u2_k128_v64_c64_bf16(
        o, fs, a, p, gc, q, k, v, g, beta,
        init_state.contiguous(), cu, chunk_offsets,
        max_chunks, 128.0**-0.5, l2norm,
    )
    return o, fs


@pytest.mark.parametrize(
    "lengths",
    [[1], [17], [32], [33], [64], [128], [256], [1, 31, 32, 33, 65], [2048]],
)
@pytest.mark.parametrize("hk,hv", [(12, 24), (24, 24)])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_gdp_chunk_u2_parity(lengths, hk, hv, state_dtype):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    g_gen = torch.Generator(device=DEV).manual_seed(
        sum(lengths) * 13 + hk * 7 + (1 if state_dtype == torch.float32 else 2)
    )
    total = sum(lengths)
    cu = torch.tensor([0], dtype=torch.int32, device=DEV)
    acc = 0
    vals = [0]
    for ln in lengths:
        acc += ln
        vals.append(acc)
    cu = torch.tensor(vals, dtype=torch.int32, device=DEV)

    q = torch.randn((total, hk, 128), dtype=torch.bfloat16, device=DEV, generator=g_gen)
    k = torch.randn((total, hk, 2, 128), dtype=torch.bfloat16, device=DEV, generator=g_gen)
    v = torch.randn((total, hv, 2, 64), dtype=torch.bfloat16, device=DEV, generator=g_gen)
    g = -torch.rand((total, hv), dtype=torch.float32, device=DEV, generator=g_gen) * 0.2
    beta = torch.rand((total, hv, 2), dtype=torch.float32, device=DEV, generator=g_gen)
    init_state = (
        torch.randn((len(lengths), hv, 64, 128), dtype=state_dtype, device=DEV, generator=g_gen)
        * 0.1
    )

    ref_o, ref_fs = _run_expanded(q, k, v, g, beta, init_state, cu, l2norm=True)
    got_o, got_fs = _run_native_u2(q, k, v, g, beta, init_state, cu, l2norm=True)

    torch.testing.assert_close(got_o, ref_o, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(got_fs, ref_fs, atol=1e-2, rtol=1e-2)


def test_gdp_chunk_u2_no_l2norm_and_meta():
    if torch.cuda.is_available():
        g_gen = torch.Generator(device=DEV).manual_seed(99)
        t, hk, hv = 96, 12, 24
        cu = torch.tensor([0, 96], dtype=torch.int32, device=DEV)
        q = torch.randn((t, hk, 128), dtype=torch.bfloat16, device=DEV, generator=g_gen) * 0.2
        k = torch.randn((t, hk, 2, 128), dtype=torch.bfloat16, device=DEV, generator=g_gen) * 0.2
        v = torch.randn((t, hv, 2, 64), dtype=torch.bfloat16, device=DEV, generator=g_gen) * 0.2
        g = -torch.rand((t, hv), dtype=torch.float32, device=DEV, generator=g_gen) * 0.1
        beta = torch.rand((t, hv, 2), dtype=torch.float32, device=DEV, generator=g_gen) * 0.5
        init_state = torch.randn((1, hv, 64, 128), dtype=torch.float32, device=DEV, generator=g_gen) * 0.05
        ref_o, ref_fs = _run_expanded(q, k, v, g, beta, init_state, cu, l2norm=False)
        got_o, got_fs = _run_native_u2(q, k, v, g, beta, init_state, cu, l2norm=False)
        torch.testing.assert_close(got_o, ref_o, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(got_fs, ref_fs, atol=1e-2, rtol=1e-2)

    # Meta check
    t, hk, hv, mc = 64, 12, 24, 2
    o = torch.empty((t, hv, 64), dtype=torch.bfloat16, device="meta")
    fs = torch.empty((1, hv, 64, 128), dtype=torch.float32, device="meta")
    a = torch.empty((mc, hv, 64, 64), dtype=torch.bfloat16, device="meta")
    p = torch.empty((mc, hv, 32, 64), dtype=torch.bfloat16, device="meta")
    gc = torch.empty((mc, hv, 32), dtype=torch.float32, device="meta")
    q = torch.empty((t, hk, 128), dtype=torch.bfloat16, device="meta")
    k = torch.empty((t, hk, 2, 128), dtype=torch.bfloat16, device="meta")
    v = torch.empty((t, hv, 2, 64), dtype=torch.bfloat16, device="meta")
    g = torch.empty((t, hv), dtype=torch.float32, device="meta")
    beta = torch.empty((t, hv, 2), dtype=torch.float32, device="meta")
    st = torch.empty((1, hv, 64, 128), dtype=torch.float32, device="meta")
    cu = torch.empty((2,), dtype=torch.int32, device="meta")
    co = torch.empty((2,), dtype=torch.int32, device="meta")
    torch.ops.strix.gdp_chunk_fwd_u2_k128_v64_c64_bf16(
        o, fs, a, p, gc, q, k, v, g, beta, st, cu, co, mc, 128.0**-0.5, True
    )
