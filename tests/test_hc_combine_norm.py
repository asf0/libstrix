# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4Exp hc_combine_norm: CPU gate checks, HIP strix::hc_combine_norm_bf16
parity against the PyTorch reference, qwen4_exp_triton.hc_combine_norm_rows,
and vLLM's per-stream kernel, plus hook routing and CUDA-graph capture."""

import pytest
import torch

from strix_vllm.models.qwen4 import exp as qwen4_exp

try:
    import strix

    _GPU = strix.is_supported_device()
except Exception:
    _GPU = False

gpu = pytest.mark.skipif(not _GPU, reason="needs gfx1151")
EPS = 1e-6


def _ref_hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 math with vLLM's bf16 rounding point on `out`."""
    n, dim = residual.shape
    hc_dim = dim // hc_count
    inj = 2.0 * torch.sigmoid(injection_logits.float() / hc_count)
    res_f = residual.float().view(n, hc_count, hc_dim)
    blk_f = block_output.float().unsqueeze(1)
    out = (res_f + blk_f * inj.unsqueeze(-1)).to(torch.bfloat16)
    out_f = out.float()
    rrms = torch.rsqrt((out_f * out_f).sum(dim=-1, keepdim=True) / hc_dim + eps)
    if norm_weight.numel() == hc_dim:
        w = norm_weight.float().view(1, 1, hc_dim)
    else:
        w = norm_weight.float().view(1, hc_count, hc_dim)
    y = out_f * rrms
    y = (y + y * w).to(torch.bfloat16)
    return out.view(n, dim), y.view(n, dim)


def _inputs(n, hc_dim, hc_count, shared, *, device="cuda", pad_block=64, slice_inj=False, seed=None):
    gen = torch.Generator(device=device).manual_seed(n if seed is None else seed)
    dim = hc_dim * hc_count
    residual = (torch.randn(n, dim, generator=gen, device=device) * 2.0).bfloat16()
    if pad_block:
        block = torch.randn(n, hc_dim + pad_block, generator=gen, device=device).bfloat16()[:, :hc_dim]
    else:
        block = torch.randn(n, hc_dim, generator=gen, device=device).bfloat16()
    if slice_inj:
        full_inj = torch.randn(n, 256 + hc_count + 8, generator=gen, device=device).bfloat16()
        inj = full_inj[:, 256 : 256 + hc_count]
    else:
        inj = torch.randn(n, hc_count, generator=gen, device=device).bfloat16()
    w = (torch.randn(hc_dim if shared else dim, generator=gen, device=device) * 0.2).bfloat16()
    return residual, block, inj, w


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    )


# ---- CPU gate tests ---------------------------------------------------------


@pytest.mark.parametrize("hc_dim", [2048, 2560, 512, 4096, 8192])
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("hc_count", [1, 4, 8])
def test_hip_gate_accepts(monkeypatch, hc_dim, shared, hc_count):
    monkeypatch.setattr(qwen4_exp, "_HC_CN_HIP_OP", object())
    res, blk, inj, w = _inputs(16, hc_dim, hc_count, shared, device="cpu", slice_inj=True)
    assert qwen4_exp._hc_combine_norm_hip_ok(res, blk, inj, w, hc_count)


def test_hip_gate_refuses(monkeypatch):
    monkeypatch.setattr(qwen4_exp, "_HC_CN_HIP_OP", object())
    res, blk, inj, w = _inputs(16, 2048, 4, False, device="cpu")
    # Disabled op.
    monkeypatch.setattr(qwen4_exp, "_HC_CN_HIP_OP", None)
    assert not qwen4_exp._hc_combine_norm_hip_ok(res, blk, inj, w, 4)
    monkeypatch.setattr(qwen4_exp, "_HC_CN_HIP_OP", object())
    # Bad hc_count / hc_dim.
    assert not qwen4_exp._hc_combine_norm_hip_ok(res, blk, inj, w, 0)
    assert not qwen4_exp._hc_combine_norm_hip_ok(
        torch.zeros(4, 9 * 64, dtype=torch.bfloat16),
        torch.zeros(4, 64, dtype=torch.bfloat16),
        torch.zeros(4, 9, dtype=torch.bfloat16),
        torch.zeros(64, dtype=torch.bfloat16),
        9,
    )
    assert not qwen4_exp._hc_combine_norm_hip_ok(
        torch.zeros(4, 4 * 12, dtype=torch.bfloat16),
        torch.zeros(4, 12, dtype=torch.bfloat16),
        torch.zeros(4, 4, dtype=torch.bfloat16),
        torch.zeros(12, dtype=torch.bfloat16),
        4,
    )
    assert not qwen4_exp._hc_combine_norm_hip_ok(
        torch.zeros(2, 4 * 8200, dtype=torch.bfloat16),
        torch.zeros(2, 8200, dtype=torch.bfloat16),
        torch.zeros(2, 4, dtype=torch.bfloat16),
        torch.zeros(8200, dtype=torch.bfloat16),
        4,
    )
    # Wrong dtypes.
    assert not qwen4_exp._hc_combine_norm_hip_ok(res.float(), blk, inj, w, 4)
    assert not qwen4_exp._hc_combine_norm_hip_ok(res, blk, inj.float(), w, 4)
    assert not qwen4_exp._hc_combine_norm_hip_ok(res, blk, inj, w.float(), 4)
    # Misaligned stride / pointer.
    bad_blk = torch.zeros(16, 2048 + 4, dtype=torch.bfloat16)[:, :2048]
    assert not qwen4_exp._hc_combine_norm_hip_ok(res, bad_blk, inj, w, 4)
    bad_w = torch.zeros(2048 + 1, dtype=torch.bfloat16)[1:]
    assert not qwen4_exp._hc_combine_norm_hip_ok(res, blk, inj, bad_w, 4)


# ---- GPU parity tests -------------------------------------------------------


@gpu
@pytest.mark.parametrize("hc_dim", [2048, 2560])
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("m", [1, 16, 128, 512, 2048])
def test_hip_matches_reference(hc_dim, shared, m):
    res, blk, inj, w = _inputs(m, hc_dim, 4, shared, slice_inj=(m >= 128))
    out = torch.empty_like(res)
    y = torch.empty_like(res)
    torch.ops.strix.hc_combine_norm_bf16(out, y, res, blk, inj, w, EPS, 4)
    out_ref, y_ref = _ref_hc_combine_norm(res, blk, inj, w, EPS, 4)
    # One FMA step at a bf16 rounding boundary at most.
    torch.testing.assert_close(out.float(), out_ref.float(), atol=1e-6, rtol=8e-3)
    torch.testing.assert_close(y.float(), y_ref.float(), atol=2e-2, rtol=2e-2)


@gpu
@pytest.mark.parametrize("hc_count", [1, 2, 6, 8])
@pytest.mark.parametrize("hc_dim", [512, 2048, 2560, 5120])
@pytest.mark.parametrize("shared", [True, False])
def test_hip_general_hc_count_and_dims(hc_count, hc_dim, shared):
    res, blk, inj, w = _inputs(32, hc_dim, hc_count, shared, seed=hc_count * 10000 + hc_dim)
    out = torch.empty_like(res)
    y = torch.empty_like(res)
    torch.ops.strix.hc_combine_norm_bf16(out, y, res, blk, inj, w, EPS, hc_count)
    out_ref, y_ref = _ref_hc_combine_norm(res, blk, inj, w, EPS, hc_count)
    torch.testing.assert_close(out.float(), out_ref.float(), atol=1e-6, rtol=8e-3)
    torch.testing.assert_close(y.float(), y_ref.float(), atol=2e-2, rtol=2e-2)


@gpu
def test_hip_empty_and_extreme_values():
    # Empty rows: no-op.
    res0, blk0, inj0, w0 = _inputs(0, 2048, 4, False, pad_block=0)
    out0, y0 = torch.empty_like(res0), torch.empty_like(res0)
    torch.ops.strix.hc_combine_norm_bf16(out0, y0, res0, blk0, inj0, w0, EPS, 4)

    # Near-zero (eps dominates) and large values.
    res, blk, inj, w = _inputs(16, 2560, 4, False, seed=42)
    res[:4], blk[:4] = res[:4] * 1e-4, blk[:4] * 1e-4
    res[4:8], blk[4:8] = res[4:8] * 1e3, blk[4:8] * 1e3
    out, y = torch.empty_like(res), torch.empty_like(res)
    torch.ops.strix.hc_combine_norm_bf16(out, y, res, blk, inj, w, EPS, 4)
    out_ref, y_ref = _ref_hc_combine_norm(res, blk, inj, w, EPS, 4)
    assert torch.isfinite(out).all() and torch.isfinite(y).all()
    torch.testing.assert_close(out.float(), out_ref.float(), atol=1e-6, rtol=8e-3)
    torch.testing.assert_close(y.float(), y_ref.float(), atol=2e-2, rtol=2e-2)


@gpu
def test_hip_cuda_graph():
    res, blk, inj, w = _inputs(128, 2560, 4, False, seed=7)
    out, y = torch.empty_like(res), torch.empty_like(res)
    out_ref, y_ref = torch.empty_like(res), torch.empty_like(res)
    torch.ops.strix.hc_combine_norm_bf16(out_ref, y_ref, res, blk, inj, w, EPS, 4)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.ops.strix.hc_combine_norm_bf16(out, y, res, blk, inj, w, EPS, 4)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.hc_combine_norm_bf16(out, y, res, blk, inj, w, EPS, 4)
    out.zero_()
    y.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert _bits_equal(out, out_ref) and _bits_equal(y, y_ref)


@gpu
def test_hip_rejects_bad_inputs():
    res, blk, inj, w = _inputs(16, 2048, 4, False, pad_block=0)
    out, y = torch.empty_like(res), torch.empty_like(res)
    with pytest.raises(RuntimeError):
        torch.ops.strix.hc_combine_norm_bf16(out, y, res, blk, inj, w, EPS, 0)
    with pytest.raises(RuntimeError):
        torch.ops.strix.hc_combine_norm_bf16(out, y, res, blk, inj, w[:-8].contiguous(), EPS, 4)
    with pytest.raises(RuntimeError):
        torch.ops.strix.hc_combine_norm_bf16(out, y, res, blk, inj.float(), w, EPS, 4)


@gpu
def test_hook_routes_by_rows(monkeypatch):
    """Small batches take vLLM's kernel, 512+ rows HIP (or vLLM when disabled)."""
    hc = pytest.importorskip("vllm.models.qwen4_exp.amd.ops.hc")

    qwen4_exp._register_hc_combine_norm()
    for n in (8, 512):
        args = _inputs(n, 2048, 4, True)
        out, y = torch.ops.vllm.strix_hc_combine_norm(*args, EPS, 4)
        out_ref, y_ref = hc.hc_combine_norm(*args, EPS, 4)
        torch.testing.assert_close(out, out_ref, atol=0, rtol=0)
        torch.testing.assert_close(y.float(), y_ref.float(), atol=2e-2, rtol=2e-2)

    # STRIX_DISABLE=hc_combine_norm_hip falls back to vLLM's hc kernel.
    monkeypatch.setattr(qwen4_exp, "_HC_CN_HIP_OP", None)
    args = _inputs(512, 2560, 4, False)
    out, y = torch.ops.vllm.strix_hc_combine_norm(*args, EPS, 4)
    out_ref, y_ref = hc.hc_combine_norm(*args, EPS, 4)
    torch.testing.assert_close(out, out_ref, atol=0, rtol=0)
    torch.testing.assert_close(y.float(), y_ref.float(), atol=2e-2, rtol=2e-2)


@gpu
@pytest.mark.parametrize("n", [1, 17, 512, 1031])
@pytest.mark.parametrize("shared", [True, False])
def test_hc_combine_norm_inj_matches_ref(n, shared):
    """Fused hc_combine_norm_inj_bf16 matches hc_combine_norm_bf16 + xn @ w_inj.T."""
    res, blk, inj, w = _inputs(n, 2048, 4, shared, seed=11 + n)
    dim = res.shape[1]
    w_inj = (torch.randn(4, dim, device="cuda") * 0.05).bfloat16()
    out_ref, y_ref = torch.empty_like(res), torch.empty_like(res)
    torch.ops.strix.hc_combine_norm_bf16(out_ref, y_ref, res, blk, inj, w, EPS, 4)
    inj_ref = torch.mm(y_ref, w_inj.t())

    out, y = torch.empty_like(res), torch.empty_like(res)
    next_inj = torch.empty(n, 260, device="cuda", dtype=torch.bfloat16)[:, 256:260]
    torch.ops.strix.hc_combine_norm_inj_bf16(out, y, next_inj, res, blk, inj, w, w_inj, EPS, 4)
    assert _bits_equal(out, out_ref)
    assert _bits_equal(y, y_ref)
    torch.testing.assert_close(next_inj.float(), inj_ref.float(), atol=2e-2, rtol=2e-2)
