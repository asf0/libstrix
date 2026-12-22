# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for LUT16-G32 dense W4A16 HIP kernels and C++ dispatch."""

import pytest
import torch

import strix  # noqa: F401

LUT16_MAG_F32 = (
    0.04345703125,  # 0x3D32
    0.1328125,      # 0x3E08
    0.2314453125,   # 0x3E6D
    0.3359375,      # 0x3EAC
    0.453125,       # 0x3EE8
    0.58984375,     # 0x3F17
    0.7578125,      # 0x3F42
    1.0,            # 0x3F80
)
LUT16_TABLE = torch.tensor(
    list(LUT16_MAG_F32) + [-v for v in LUT16_MAG_F32], dtype=torch.float32
)


def ref_dequant_lut16(w_q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact reference matching lut16_dequant / lut16_wmma_gemm."""
    n, k2 = w_q.shape
    lo = (w_q & 0x0F).to(torch.long)
    hi = ((w_q >> 4) & 0x0F).to(torch.long)
    codes = torch.empty((n, k2 * 2), dtype=torch.long, device=w_q.device)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    vals = LUT16_TABLE.to(w_q.device)[codes]
    s = scales.float().repeat_interleave(32, dim=1)
    return (vals * s).to(torch.bfloat16)


def make_lut16(n: int, k: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=g)
    scales = (
        torch.randn((n, k // 32), dtype=torch.float32, device="cuda", generator=g) * 0.05
    ).to(torch.bfloat16)
    return w_q, scales


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm GPU")
@pytest.mark.parametrize(
    "n,k",
    [
        (17, 64),
        (33, 128),
        (768, 3072),
        (3072, 768),
        (3072, 1536),
        (4096, 3072),
        (3072, 4096),
        (12288, 3072),
    ],
)
def test_lut16_dequant_exact(n: int, k: int):
    w_q, scales = make_lut16(n, k, seed=n + k)
    got = torch.ops.strix.lut16_dequant(w_q, scales)
    ref = ref_dequant_lut16(w_q, scales)
    assert got.dtype == torch.bfloat16
    assert got.shape == (n, k)
    torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm GPU")
def test_lut16_dequant_all_nibbles():
    # Cover all 16 nibble values in both low and high nibble positions.
    codes = torch.arange(16, dtype=torch.uint8, device="cuda")
    w_row = torch.cat([codes | (codes.flip(0) << 4)], dim=0)  # 16 bytes = 32 elems
    w_q = w_row.unsqueeze(0).repeat(4, 2).contiguous()  # [4, 32] bytes -> K=64
    scales = torch.tensor(
        [[1.0, 0.5], [0.0, -0.25], [2.0, 0.125], [-1.0, 3.5]],
        dtype=torch.bfloat16,
        device="cuda",
    )
    got = torch.ops.strix.lut16_dequant(w_q, scales)
    ref = ref_dequant_lut16(w_q, scales)
    torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm GPU")
@pytest.mark.parametrize("m", [1, 2, 4, 8])
@pytest.mark.parametrize("n,k", [(768, 3072), (3072, 1536), (4096, 3072), (33, 64)])
def test_lut16_gemv(m: int, n: int, k: int):
    w_q, scales = make_lut16(n, k, seed=m * 100 + n)
    g = torch.Generator(device="cuda").manual_seed(42 + m)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=g)
    got = torch.ops.strix.lut16_gemv(x, w_q, scales)
    ref = torch.nn.functional.linear(x, ref_dequant_lut16(w_q, scales))
    assert got.shape == (m, n) and got.dtype == torch.bfloat16
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm GPU")
@pytest.mark.parametrize("m", [1, 9, 16, 32, 64, 128])
@pytest.mark.parametrize("with_bias", [False, True])
def test_lut16_wmma_gemm(m: int, with_bias: bool):
    n, k = 768, 3072
    w_q, scales = make_lut16(n, k, seed=m + int(with_bias))
    g = torch.Generator(device="cuda").manual_seed(7 + m)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=g)
    bias = (
        torch.randn((n,), dtype=torch.bfloat16, device="cuda", generator=g)
        if with_bias
        else None
    )
    got = torch.ops.strix.lut16_wmma_gemm(w_q, x, scales, bias)
    ref = torch.nn.functional.linear(x, ref_dequant_lut16(w_q, scales), bias)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm GPU")
@pytest.mark.parametrize("m", [1, 6, 8, 16, 24, 32, 48, 64])
@pytest.mark.parametrize("n,k", [(768, 3072), (137, 256), (4096, 6656)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_lut16_stream_gemm(m: int, n: int, k: int, with_bias: bool):
    w_q, scales = make_lut16(n, k, seed=m + n + int(with_bias))
    g = torch.Generator(device="cuda").manual_seed(17 + m)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=g)
    bias = (
        torch.randn((n,), dtype=torch.bfloat16, device="cuda", generator=g)
        if with_bias
        else None
    )
    got = torch.ops.strix.lut16_stream_gemm(x, w_q, scales, bias, -1)
    ref = torch.nn.functional.linear(x, ref_dequant_lut16(w_q, scales), bias)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm GPU")
@pytest.mark.parametrize(
    "m,expected",
    [
        (1, "lut16_gemv"),
        (3, "lut16_gemv"),
        (4, "lut16_stream_gemm"),
        (8, "lut16_stream_gemm"),
        (64, "lut16_stream_gemm"),
        (65, "lut16_wmma_gemm"),
        (512, "lut16_wmma_gemm"),
    ],
)
def test_linear_lut16_dispatch_and_cudagraph(m: int, expected: str):
    n, k = 1024, 3072
    w_q, scales = make_lut16(n, k, seed=m)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    name, cfg = torch.ops.strix.linear_lut16_choose(x, w_q, scales, None)
    assert name == expected and cfg == 0
    got = torch.ops.strix.linear_lut16(x, w_q, scales, None)
    ref = torch.nn.functional.linear(x, ref_dequant_lut16(w_q, scales))
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

    if m <= 16:
        x_buf = x.clone()
        out_buf = torch.empty_like(got)
        # Warmup before capture
        out_buf.copy_(torch.ops.strix.linear_lut16(x_buf, w_q, scales, None))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_buf.copy_(torch.ops.strix.linear_lut16(x_buf, w_q, scales, None))
        x_buf.copy_(x * 0.5)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_buf, ref * 0.5, rtol=2e-2, atol=2e-2)


def test_linear_lut16_meta():
    x = torch.empty((5, 3072), dtype=torch.bfloat16, device="meta")
    w_q = torch.empty((768, 1536), dtype=torch.uint8, device="meta")
    w_s = torch.empty((768, 96), dtype=torch.bfloat16, device="meta")
    assert tuple(torch.ops.strix.linear_lut16(x, w_q, w_s, None).shape) == (5, 768)
    assert tuple(torch.ops.strix.lut16_gemv(x, w_q, w_s).shape) == (5, 768)
    assert tuple(torch.ops.strix.lut16_stream_gemm(x, w_q, w_s, None, -1).shape) == (5, 768)
    assert tuple(torch.ops.strix.lut16_wmma_gemm(w_q, x, w_s, None).shape) == (5, 768)
    assert tuple(torch.ops.strix.lut16_dequant(w_q, w_s).shape) == (768, 3072)
