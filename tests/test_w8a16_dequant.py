# SPDX-License-Identifier: GPL-3.0-only
"""Unit & regression tests for w8a16_dequant and lossless W8A16 linear dispatch.

Regression context (2026-12-23 Qwen3.6-35B-A3B-GSQ-W4A16 & Qwen3.8-27B-GSQ-W4A16):
Routing compressed-tensors W8A16-g128 dense layers to w8a8_wmma_gemm silently
quantized activations to int8 per 128-element group. On outlier-heavy late
layers (shared_expert.down_proj, linear_attn.out_proj, self_attn.o_proj,
mlp.down_proj), a single 100x-500x channel outlier crushed the other 127
channels in its group toward zero, causing -0.85 pts top-1 loss on Qwen3.6 and
a 6.4 max-KLD spike on dense Qwen3.8. Keeping W8A16 on lossless 16-bit
activations via w8a16_dequant + hipBLASLt (and skinny/stream for small M)
eliminates that error while matching or beating w8a8_wmma_gemm at prefill M.
"""

from __future__ import annotations

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


def _ref_dequant(w_q: torch.Tensor, w_s: torch.Tensor, group_size: int) -> torch.Tensor:
    n, k = w_q.shape
    wf = w_q.contiguous().to(torch.int16).sub(128).float()
    sf = w_s.float()
    if group_size == 0:
        out = wf * sf.reshape(n, 1)
    else:
        out = (wf.view(n, k // group_size, group_size) * sf.reshape(n, k // group_size, 1)).view(n, k)
    return out.to(w_s.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group_size", [0, 32, 64, 128])
@pytest.mark.parametrize("n,k", [(17, 128), (257, 512), (256, 2048), (128, 4096)])
def test_w8a16_dequant_exact_parity(dtype, group_size, n, k):
    torch.manual_seed(0)
    w_i32 = torch.randint(0, 256, (n, k), device="cuda", dtype=torch.int32)
    # pack_w8_rows pads row stride by 128 B whenever K % 1024 == 0 (K=2048, 4096).
    w_q = torch.ops.strix.pack_w8_rows(w_i32)
    if group_size == 0:
        w_s = (torch.rand((n,), device="cuda") * 0.02 + 1e-4).to(dtype)
    else:
        w_s = (torch.rand((n, k // group_size), device="cuda") * 0.02 + 1e-4).to(dtype)

    got = torch.ops.strix.w8a16_dequant(w_q, w_s, group_size)
    ref = _ref_dequant(w_q, w_s, group_size)
    assert got.dtype == dtype
    assert got.is_contiguous()
    assert torch.equal(got, ref), f"max diff={(got.float() - ref.float()).abs().max().item()}"


def test_w8a16_dequant_2d_channel_scales_and_row_slice():
    torch.manual_seed(1)
    n, k = 300, 2048
    w_q = torch.ops.strix.pack_w8_rows(torch.randint(0, 256, (n, k), device="cuda", dtype=torch.int32))
    w_s_2d = (torch.rand((n, 1), device="cuda") * 0.02 + 1e-4).to(torch.bfloat16)
    got_full = torch.ops.strix.w8a16_dequant(w_q, w_s_2d, 0)
    assert torch.equal(got_full, _ref_dequant(w_q, w_s_2d, 0))

    # Row-sliced view keeps stride(0) % 16 == 0 and 16-byte alignment.
    w_s_g = (torch.rand((n, k // 128), device="cuda") * 0.02 + 1e-4).to(torch.bfloat16)
    got_slice = torch.ops.strix.w8a16_dequant(w_q[64:192], w_s_g[64:192], 128)
    assert torch.equal(got_slice, _ref_dequant(w_q[64:192], w_s_g[64:192], 128))


def test_w8a16_dequant_cudagraph_replay():
    torch.manual_seed(2)
    n, k = 256, 2048
    w_q = torch.ops.strix.pack_w8_rows(torch.randint(0, 256, (n, k), device="cuda", dtype=torch.int32))
    w_s = (torch.rand((n, k // 128), device="cuda") * 0.02 + 1e-4).to(torch.bfloat16)
    eager = torch.ops.strix.w8a16_dequant(w_q, w_s, 128)
    # Warmup on side stream before capture.
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = torch.ops.strix.w8a16_dequant(w_q, w_s, 128)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


@pytest.mark.parametrize("m", [8, 32, 64, 128, 513, 2560])
def test_linear_w8a16_outlier_lossless_and_w8a8_negative_control(monkeypatch, m):
    """Default linear_w8a16 preserves 16-bit activations under 200x channel
    outliers (Qwen3.6/3.8 group_1 regression); opt-in STRIX_ENABLE=w8a16_w8a8
    reproduces the >5x higher quantization error (1-mutant negative control)."""
    torch.manual_seed(3)
    n, k, gs = 256, 2048, 128
    w_q = torch.ops.strix.pack_w8_rows(torch.randint(0, 256, (n, k), device="cuda", dtype=torch.int32))
    w_s = (torch.rand((n, k // gs), device="cuda") * 0.01 + 1e-3).to(torch.bfloat16)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    x[:, 17] *= 200.0
    x[:, 145] *= 100.0

    w_ref = _ref_dequant(w_q, w_s, gs)
    y_ref = x.float() @ w_ref.float().t()

    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    torch.ops.strix.dispatch_init("linear")
    try:
        kern, _ = torch.ops.strix.linear_w8a16_choose(x, w_q, w_s, None, 20, gs)
        assert kern != "w8a8_wmma_gemm", f"unexpected lossy W8A8 route at M={m}"
        y_lossless = torch.ops.strix.linear_w8a16(x, w_q, w_s, None, 20, gs)
        rel_lossless = float((y_lossless.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6))
        assert rel_lossless < 5e-3, f"M={m} kern={kern} rel={rel_lossless:.5f}"

        # 1-mutant negative control: legacy W8A8 route suffers severe outlier error.
        if m >= 64:
            monkeypatch.setenv("STRIX_ENABLE", "w8a16_w8a8")
            torch.ops.strix.dispatch_init("linear")
            kern_mut, _ = torch.ops.strix.linear_w8a16_choose(x, w_q, w_s, None, 20, gs)
            assert kern_mut == "w8a8_wmma_gemm"
            y_mut = torch.ops.strix.linear_w8a16(x, w_q, w_s, None, 20, gs)
            rel_mut = float((y_mut.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6))
            assert rel_mut > 5.0 * rel_lossless, (rel_mut, rel_lossless)
    finally:
        monkeypatch.undo()
        torch.ops.strix.dispatch_init("linear")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_w8a16_dequant_meta(dtype):
    w = torch.empty((256, 1024), dtype=torch.uint8, device="meta")
    s = torch.empty((256, 8), dtype=dtype, device="meta")
    out = torch.ops.strix.w8a16_dequant(w, s, 128)
    assert out.device.type == "meta"
    assert out.shape == (256, 1024)
    assert out.dtype == dtype
    assert out.is_contiguous()
