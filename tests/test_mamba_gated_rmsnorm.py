# SPDX-License-Identifier: GPL-3.0-only
"""Parity, strided-gate, Meta, and CUDA-graph tests for `strix::mamba_gated_rmsnorm_bf16`."""

import pytest
import strix  # noqa: F401
import torch
import torch.nn.functional as F

HAS_GPU = torch.cuda.is_available() and hasattr(torch.ops.strix, "mamba_gated_rmsnorm_bf16")


def _ref_gated_rmsnorm(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    y = x.float() * F.silu(gate.float())
    t, d = y.shape
    yg = y.view(t, d // group_size, group_size)
    var = yg.pow(2).mean(-1, keepdim=True)
    yg = yg * torch.rsqrt(var + eps)
    return (yg.view(t, d) * weight.float()).to(x.dtype)


@pytest.mark.skipif(not HAS_GPU, reason="requires CUDA + strix.mamba_gated_rmsnorm_bf16")
@pytest.mark.parametrize("group_size", [256, 512, 1024])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows", [0, 1, 7, 128, 2048])
def test_mamba_gated_rmsnorm_parity(group_size, w_dtype, rows):
    torch.manual_seed(42 + group_size + rows)
    d = 4096
    x = torch.randn(rows, d, dtype=torch.bfloat16, device="cuda")
    # Strided gate view matching Cascade's in_proj[..., :4096] (stride0=10304).
    proj = torch.randn(rows, 10304, dtype=torch.bfloat16, device="cuda")
    gate = proj[:, :d]
    w = torch.randn(d, dtype=w_dtype, device="cuda")

    got = torch.ops.strix.mamba_gated_rmsnorm_bf16(x, gate, w, group_size, 1e-5)
    ref = _ref_gated_rmsnorm(x, gate, w, group_size, 1e-5)

    assert got.shape == (rows, d)
    assert got.dtype == torch.bfloat16
    assert got.is_contiguous()
    if rows > 0:
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
        cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9999, f"cos={cos}"


@pytest.mark.skipif(not HAS_GPU, reason="requires CUDA + strix.mamba_gated_rmsnorm_bf16")
def test_mamba_gated_rmsnorm_cudagraph():
    torch.manual_seed(7)
    x = torch.randn(64, 4096, dtype=torch.bfloat16, device="cuda")
    proj = torch.randn(64, 10304, dtype=torch.bfloat16, device="cuda")
    gate = proj[:, :4096]
    w = torch.randn(4096, dtype=torch.bfloat16, device="cuda")

    ref = torch.ops.strix.mamba_gated_rmsnorm_bf16(x, gate, w, 512, 1e-5)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = torch.ops.strix.mamba_gated_rmsnorm_bf16(x, gate, w, 512, 1e-5)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


def test_mamba_gated_rmsnorm_meta():
    if not hasattr(torch.ops.strix, "mamba_gated_rmsnorm_bf16"):
        pytest.skip("mamba_gated_rmsnorm_bf16 not compiled")
    mx = torch.empty((17, 4096), dtype=torch.bfloat16, device="meta")
    mg = torch.empty((17, 10304), dtype=torch.bfloat16, device="meta")[:, :4096]
    mw = torch.empty((4096,), dtype=torch.bfloat16, device="meta")
    mo = torch.ops.strix.mamba_gated_rmsnorm_bf16(mx, mg, mw, 512, 1e-5)
    assert mo.device.type == "meta"
    assert mo.shape == (17, 4096)
    assert mo.dtype == torch.bfloat16
