# SPDX-License-Identifier: GPL-3.0-only
"""Correctness & CUDA-graph unit tests for gfx1151 fractional_q4 HIP kernels."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import strix  # noqa: F401
from strix_vllm.fractional_q4 import unpack_fractional_q4

MODEL_DIR = Path("/models/Muse-Glimmer-1.5-30B-INT4")


def _pack_fq4(w: torch.Tensor, gs: int = 256):
    n, k = w.shape
    wg = w.float().view(n, k // gs, gs)
    low = wg.amin(dim=-1)
    high = wg.amax(dim=-1)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = (span / 15.0).clamp_min(2.0**-24).to(torch.float16)
    offset = (low / scale.float()).to(torch.float16)
    q = torch.round(wg / scale.float()[..., None] - offset.float()[..., None]).clamp(
        0, 15
    ).to(torch.uint8)
    q = q.view(n, k // 2, 2)
    packed = q[..., 0] | (q[..., 1] << 4)
    so_row = torch.stack((scale, offset), dim=-1).contiguous().view(torch.int32).squeeze(-1)
    so_col = so_row.t().contiguous()
    return packed, scale, offset, so_row, so_col


def _rel_err(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-6))


@pytest.mark.parametrize("m", [1, 2, 3, 4, 7, 8, 12, 14, 15, 16])
@pytest.mark.parametrize("n,k", [(256, 256), (4096, 6656), (6656, 4096), (300, 1024)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fq4_skinny_parity(m: int, n: int, k: int, with_bias: bool):
    torch.manual_seed(10 + m + n)
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.05
    p, s, o, so_row, _ = _pack_fq4(w)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1 if with_bias else None

    got = torch.ops.strix.fq4_w4a16_skinny_gemm(x, p, so_row, bias, -1)
    want = F.linear(x, unpack_fractional_q4(p, s, o, 256, torch.bfloat16), bias)
    err = _rel_err(got, want)
    assert err < 3e-3, f"skinny m={m} n={n} k={k} bias={with_bias} rel_err={err:.4e}"


@pytest.mark.parametrize("m", [1, 15, 16, 17, 31, 32, 48, 63, 64])
@pytest.mark.parametrize("n,k", [(256, 512), (4608, 6656), (6656, 4096), (300, 1024)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fq4_stream_parity(m: int, n: int, k: int, with_bias: bool):
    torch.manual_seed(20 + m + n)
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.05
    p, s, o, so_row, _ = _pack_fq4(w)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1 if with_bias else None

    got = torch.ops.strix.fq4_w4a16_stream_gemm(x, p, so_row, bias, -1)
    want = F.linear(x, unpack_fractional_q4(p, s, o, 256, torch.bfloat16), bias)
    err = _rel_err(got, want)
    assert err < 3e-3, f"stream m={m} n={n} k={k} bias={with_bias} rel_err={err:.4e}"


@pytest.mark.parametrize("m", [65, 128, 192, 256, 257, 300, 512, 513, 576])
@pytest.mark.parametrize("n,k", [(256, 512), (4608, 6656), (6656, 4096), (300, 1024)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fq4_w4a8_wmma_parity(m: int, n: int, k: int, with_bias: bool):
    torch.manual_seed(30 + m + n)
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.05
    p, s, o, _, so_col = _pack_fq4(w)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1 if with_bias else None

    got = torch.ops.strix.fq4_w4a8_wmma_gemm(x, p, so_col, bias)
    want = F.linear(x, unpack_fractional_q4(p, s, o, 256, torch.bfloat16), bias)
    err = _rel_err(got, want)
    # Per-group int8 activation quant introduces ~0.5-1.5% relative L2 error.
    assert err < 2.5e-2, f"w4a8 m={m} n={n} k={k} bias={with_bias} rel_err={err:.4e}"


@pytest.mark.parametrize("m", [1, 8, 16, 48, 64, 128])
def test_linear_fq4_dispatch_and_cudagraph(m: int):
    torch.manual_seed(40 + m)
    n, k = 1024, 1024
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.05
    p, s, o, so_row, so_col = _pack_fq4(w)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    want = F.linear(x, unpack_fractional_q4(p, s, o, 256, torch.bfloat16), None)

    # Warmup
    out_w = torch.ops.strix.linear_fq4(x, p, so_row, so_col, None, 20)
    torch.cuda.synchronize()
    tol = 2.5e-2 if m > 48 else 3e-3
    assert _rel_err(out_w, want) < tol

    # Capture & replay
    g = torch.cuda.CUDAGraph()
    x_buf = x.clone()
    with torch.cuda.graph(g):
        y_buf = torch.ops.strix.linear_fq4(x_buf, p, so_row, so_col, None, 20)
    x_buf.copy_(x)
    g.replay()
    torch.cuda.synchronize()
    assert _rel_err(y_buf, want) < tol


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="Muse-Glimmer-1.5-30B-INT4 not mounted")
def test_real_weights_all_three_kernels():
    from safetensors import safe_open

    wm = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    def load(key):
        with safe_open(str(MODEL_DIR / wm[key]), framework="pt", device="cuda") as f:
            return f.get_tensor(key)

    prefix = "model.language_model.layers.0.self_attn.q_proj"
    p = load(f"{prefix}.weight_packed")
    s = load(f"{prefix}.weight_scale")
    o = load(f"{prefix}.weight_offset")
    so_row = torch.stack((s, o), dim=-1).contiguous().view(torch.int32).squeeze(-1)
    so_col = so_row.t().contiguous()
    w_ref = unpack_fractional_q4(p, s, o, 256, torch.bfloat16)

    for m, tol in ((1, 3e-3), (14, 3e-3), (16, 3e-3), (48, 3e-3), (64, 2.5e-2), (256, 2.5e-2)):
        torch.manual_seed(100 + m)
        x = torch.randn(m, p.size(1) * 2, dtype=torch.bfloat16, device="cuda")
        got = torch.ops.strix.linear_fq4(x, p, so_row, so_col, None, 20)
        want = F.linear(x, w_ref)
        err = _rel_err(got, want)
        assert err < tol, f"real m={m} rel_err={err:.4e}"


@pytest.mark.parametrize("n,k,pad", [(256, 512, 0), (6656, 4096, 128), (4608, 6656, 0)])
def test_fq4_dequant_parity(n: int, k: int, pad: int):
    torch.manual_seed(77 + n + pad)
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.05
    p, s, o, so_row, _ = _pack_fq4(w)
    if pad:
        buf = torch.empty((n, k // 2 + pad), dtype=torch.uint8, device="cuda")
        buf[:, : k // 2].copy_(p)
        p_in = buf[:, : k // 2]
    else:
        p_in = p
    got = torch.ops.strix.fq4_dequant(p_in, so_row)
    want = unpack_fractional_q4(p, s, o, 256, torch.bfloat16)
    assert torch.equal(got, want), f"max_abs={(got - want).abs().max().item()}"


def test_linear_fq4_choose_crossovers():
    def pick(m: int, n: int, k: int) -> str:
        x = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
        w = torch.empty((n, k // 2), dtype=torch.uint8, device="cuda")
        so_r = torch.empty((n, k // 256), dtype=torch.int32, device="cuda")
        so_c = torch.empty((k // 256, n), dtype=torch.int32, device="cuda")
        return torch.ops.strix.linear_fq4_choose(x, w, so_r, so_c, None, 20)[0]

    assert pick(4, 39936, 6656) == "fq4_w4a16_skinny_gemm"
    assert pick(16, 39936, 6656) == "fq4_w4a16_stream_gemm"
    assert pick(48, 39936, 6656) == "fq4_w4a16_stream_gemm"
    assert pick(64, 39936, 6656) == "fq4_w4a8_wmma_gemm"
    assert pick(1024, 39936, 6656) == "fq4_w4a8_wmma_gemm"
    assert pick(2048, 39936, 6656) == "fq4_dequant_hipblaslt"
    assert pick(2048, 6656, 4096) == "fq4_w4a8_wmma_gemm"
    assert pick(8192, 6656, 4096) == "fq4_w4a8_wmma_gemm"
    assert pick(2048, 202048, 6656) == "fq4_w4a8_wmma_gemm"
