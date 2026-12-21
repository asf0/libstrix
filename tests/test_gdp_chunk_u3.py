# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for native U=3 GDP chunked prefill (gdp_chunk_u3_k128_v64_c48_bf16.hip)."""

import pytest
import torch

import strix  # noqa: F401

DEV = "cuda"


def _expand_u3(q, k, v, g, beta):
    """Reference U=3 expansion matching mistral_large5._expand_householder_updates."""
    t, hk, d = q.shape
    hv = v.shape[1]
    dv = v.shape[3]
    q_e = torch.zeros((t, 3, hk, d), dtype=q.dtype, device=q.device)
    q_e[:, 2] = q
    k_e = k.permute(0, 2, 1, 3).contiguous()
    v_e = v.permute(0, 2, 1, 3).contiguous()
    g_e = torch.zeros((t, 3, hv), dtype=g.dtype, device=g.device)
    g_e[:, 0] = g
    beta_e = beta.permute(0, 2, 1).contiguous()
    return (
        q_e.view(3 * t, hk, d),
        k_e.view(3 * t, hk, d),
        v_e.view(3 * t, hv, dv),
        g_e.view(3 * t, hv),
        beta_e.view(3 * t, hv),
    )


def _run_expanded(q, k, v, g, beta, init_state, cu_seqlens, l2norm=True):
    hv = v.shape[1]
    t = q.shape[0]
    q_e, k_e, v_e, g_e, beta_e = _expand_u3(q, k, v, g, beta)
    step_starts = (cu_seqlens * 3).to(torch.int32).contiguous()
    lens = step_starts[1:] - step_starts[:-1]
    chunks = (lens + 63) // 64
    chunk_offsets = torch.empty_like(step_starts)
    chunk_offsets[0] = 0
    chunk_offsets[1:] = chunks.cumsum(0)
    t_exp = t * 3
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
    return o_e[2::3], fs


def _run_native_u3(q, k, v, g, beta, init_state, cu_seqlens, l2norm=True):
    hv = v.shape[1]
    cu = cu_seqlens.to(torch.int32).contiguous()
    lens = cu[1:] - cu[:-1]
    chunks = (lens + 15) // 16
    chunk_offsets = torch.empty_like(cu)
    chunk_offsets[0] = 0
    chunk_offsets[1:] = chunks.cumsum(0)
    max_chunks = int(chunks.sum().item())
    o = torch.empty((q.shape[0], hv, 64), dtype=torch.bfloat16, device=q.device)
    fs = torch.empty_like(init_state)
    a = torch.empty((max_chunks, hv, 48, 48), dtype=torch.bfloat16, device=q.device)
    p = torch.empty((max_chunks, hv, 16, 48), dtype=torch.bfloat16, device=q.device)
    gc = torch.empty((max_chunks, hv, 16), dtype=torch.float32, device=q.device)
    torch.ops.strix.gdp_chunk_fwd_u3_k128_v64_c48_bf16(
        o, fs, a, p, gc, q, k, v, g, beta,
        init_state.contiguous(), cu, chunk_offsets,
        max_chunks, 128.0**-0.5, l2norm,
    )
    return o, fs


@pytest.mark.parametrize(
    "lengths",
    [[1], [15], [16], [17], [32], [48], [64], [1, 15, 16, 17, 33], [2048]],
)
@pytest.mark.parametrize("hk,hv", [(12, 24), (24, 24)])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_gdp_chunk_u3_parity(lengths, hk, hv, state_dtype):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    g_gen = torch.Generator(device=DEV).manual_seed(
        sum(lengths) * 19 + hk * 11 + (1 if state_dtype == torch.float32 else 2)
    )
    total = sum(lengths)
    vals = [0]
    for ln in lengths:
        vals.append(vals[-1] + ln)
    cu = torch.tensor(vals, dtype=torch.int32, device=DEV)

    q = torch.randn((total, hk, 128), dtype=torch.bfloat16, device=DEV, generator=g_gen)
    k = torch.randn((total, hk, 3, 128), dtype=torch.bfloat16, device=DEV, generator=g_gen)
    v = torch.randn((total, hv, 3, 64), dtype=torch.bfloat16, device=DEV, generator=g_gen)
    g = -torch.rand((total, hv), dtype=torch.float32, device=DEV, generator=g_gen) * 0.2
    beta = torch.rand((total, hv, 3), dtype=torch.float32, device=DEV, generator=g_gen)
    init_state = (
        torch.randn((len(lengths), hv, 64, 128), dtype=state_dtype, device=DEV, generator=g_gen)
        * 0.1
    )

    ref_o, ref_fs = _run_expanded(q, k, v, g, beta, init_state, cu, l2norm=True)
    got_o, got_fs = _run_native_u3(q, k, v, g, beta, init_state, cu, l2norm=True)

    torch.testing.assert_close(got_o, ref_o, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(got_fs, ref_fs, atol=1e-2, rtol=1e-2)


def test_gdp_chunk_u3_mixed_conv_views_no_l2norm_and_meta():
    if torch.cuda.is_available():
        g_gen = torch.Generator(device=DEV).manual_seed(123)
        t, hk, hv = 96, 24, 24
        q_dim = hk * 128
        k_dim = q_dim * 3
        v_dim = hv * 64 * 3
        mixed = torch.randn((t, q_dim + k_dim + v_dim), dtype=torch.bfloat16, device=DEV, generator=g_gen) * 0.2
        q_s, k_s, v_s = mixed.split([q_dim, k_dim, v_dim], dim=-1)
        q = q_s.unflatten(-1, (hk, 128))
        k = k_s.unflatten(-1, (hk, 3, 128))
        v = v_s.unflatten(-1, (hv, 3, 64))
        assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()
        g = -torch.rand((t, hv), dtype=torch.float32, device=DEV, generator=g_gen) * 0.1
        beta = torch.rand((t, hv, 3), dtype=torch.float32, device=DEV, generator=g_gen) * 0.5
        init_state = torch.randn((1, hv, 64, 128), dtype=torch.float32, device=DEV, generator=g_gen) * 0.05
        cu = torch.tensor([0, t], dtype=torch.int32, device=DEV)

        for l2 in (True, False):
            ref_o, ref_fs = _run_expanded(q, k, v, g, beta, init_state, cu, l2norm=l2)
            got_o, got_fs = _run_native_u3(q, k, v, g, beta, init_state, cu, l2norm=l2)
            torch.testing.assert_close(got_o, ref_o, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(got_fs, ref_fs, atol=1e-2, rtol=1e-2)

    # Meta check
    t, hk, hv, mc = 48, 24, 24, 3
    o = torch.empty((t, hv, 64), dtype=torch.bfloat16, device="meta")
    fs = torch.empty((1, hv, 64, 128), dtype=torch.float32, device="meta")
    a = torch.empty((mc, hv, 48, 48), dtype=torch.bfloat16, device="meta")
    p = torch.empty((mc, hv, 16, 48), dtype=torch.bfloat16, device="meta")
    gc = torch.empty((mc, hv, 16), dtype=torch.float32, device="meta")
    q = torch.empty((t, hk, 128), dtype=torch.bfloat16, device="meta")
    k = torch.empty((t, hk, 3, 128), dtype=torch.bfloat16, device="meta")
    v = torch.empty((t, hv, 3, 64), dtype=torch.bfloat16, device="meta")
    g = torch.empty((t, hv), dtype=torch.float32, device="meta")
    beta = torch.empty((t, hv, 3), dtype=torch.float32, device="meta")
    st = torch.empty((1, hv, 64, 128), dtype=torch.float32, device="meta")
    cu = torch.empty((2,), dtype=torch.int32, device="meta")
    co = torch.empty((2,), dtype=torch.int32, device="meta")
    torch.ops.strix.gdp_chunk_fwd_u3_k128_v64_c48_bf16(
        o, fs, a, p, gc, q, k, v, g, beta, st, cu, co, mc, 128.0**-0.5, True
    )
