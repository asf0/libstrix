# SPDX-License-Identifier: GPL-3.0-only
"""Orthogonality, outlier-crushing, Meta, and CUDA-graph tests for `strix::rht2_bf16`."""

import pytest
import strix  # noqa: F401
import torch
import torch.nn.functional as F

HAS_GPU = torch.cuda.is_available() and hasattr(torch.ops.strix, "rht2_bf16")


@pytest.mark.skipif(not HAS_GPU, reason="requires CUDA + strix.rht2_bf16")
@pytest.mark.parametrize("d", [128, 256, 2048, 2688, 3072, 4096])
@pytest.mark.parametrize("rows", [0, 1, 17, 512])
def test_rht2_orthogonality(d, rows):
    torch.manual_seed(100 + d + rows)
    x = torch.randn((rows, d), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((64, d), dtype=torch.bfloat16, device="cuda")
    xo = torch.empty_like(x)
    wo = torch.empty_like(w)
    torch.ops.strix.rht2_bf16(x, xo)
    torch.ops.strix.rht2_bf16(w, wo)
    if rows == 0:
        assert xo.shape == (0, d)
        return
    # Orthogonal invariance: (x @ Q) @ (w @ Q)^T == x @ w^T
    ref = x.float() @ w.float().t()
    got = xo.float() @ wo.float().t()
    rel = (got - ref).norm().item() / ref.norm().clamp(min=1e-12).item()
    assert rel < 0.01, f"d={d} rows={rows} rel={rel:.5f}"


@pytest.mark.skipif(not HAS_GPU, reason="requires CUDA + strix.rht2_bf16")
def test_rht2_crushes_outliers_and_relu2_dc():
    torch.manual_seed(7)
    d = 2688
    rows = 256
    # 50x single-channel outlier + non-negative ReLU^2 test
    x = (torch.randn((rows, d), dtype=torch.bfloat16, device="cuda") * 0.5).contiguous()
    x[:, 17] = 25.0
    xo = torch.empty_like(x)
    torch.ops.strix.rht2_bf16(x, xo)
    cf_before = (x.float().abs().amax(1) / x.float().pow(2).mean(1).sqrt()).median().item()
    cf_after = (xo.float().abs().amax(1) / xo.float().pow(2).mean(1).sqrt()).median().item()
    assert cf_before > 30.0
    assert cf_after < 4.5, f"cf_after={cf_after:.2f}"

    # Pure all-ones DC vector (catches periodic/Walsh-correlated sign hashes!)
    ones = torch.ones((4, d), dtype=torch.bfloat16, device="cuda")
    ones_o = torch.empty_like(ones)
    torch.ops.strix.rht2_bf16(ones, ones_o)
    cf_ones = (ones_o.float().abs().amax(1) / ones_o.float().pow(2).mean(1).sqrt()).max().item()
    assert cf_ones < 4.0, f"all-ones DC cf_after={cf_ones:.2f} (sign hash correlated with Walsh!)"

    # Non-negative ReLU^2 input (no giant DC spike after RHT2!)
    r2 = torch.relu(torch.randn((rows, d), dtype=torch.bfloat16, device="cuda")).square().contiguous()
    r2_o = torch.empty_like(r2)
    torch.ops.strix.rht2_bf16(r2, r2_o)
    cf_r2 = (r2_o.float().abs().amax(1) / r2_o.float().pow(2).mean(1).sqrt()).median().item()
    assert cf_r2 < 4.5, f"relu2 cf_after={cf_r2:.2f}"


@pytest.mark.skipif(not HAS_GPU, reason="requires CUDA + strix.rht2_bf16")
def test_rht2_cudagraph():
    torch.manual_seed(3)
    x = torch.randn((64, 2688), dtype=torch.bfloat16, device="cuda")
    ref = torch.empty_like(x)
    torch.ops.strix.rht2_bf16(x, ref)
    out = torch.empty_like(x)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.rht2_bf16(x, out)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


def test_rht2_meta():
    if not hasattr(torch.ops.strix, "rht2_bf16"):
        pytest.skip("rht2_bf16 not compiled")
    mx = torch.empty((19, 2688), dtype=torch.bfloat16, device="meta")
    mo = torch.empty_like(mx)
    torch.ops.strix.rht2_bf16(mx, mo)
    assert mo.shape == (19, 2688)
