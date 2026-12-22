# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for Option 4 W5A16-G32 HIP kernels and C++ dispatch."""

from __future__ import annotations

import pytest
import torch

try:
    import strix  # noqa: F401
except Exception:
    strix = None

pytestmark = pytest.mark.skipif(
    strix is None or not torch.cuda.is_available(),
    reason="requires compiled strix._C and ROCm GPU",
)


def _pack_w5g32(q_signed: torch.Tensor) -> torch.Tensor:
    n, k = q_signed.shape
    u = (q_signed.clamp(-16, 15).to(torch.int16) + 16).to(torch.uint8).reshape(n, k // 8, 8)
    lo = (u[..., 0::2] & 0x0F) | ((u[..., 1::2] & 0x0F) << 4)
    hi = torch.zeros((n, k // 8, 1), dtype=torch.uint8, device=u.device)
    for j in range(8):
        hi[..., 0] |= ((u[..., j] >> 4) & 1) << j
    return torch.cat([lo, hi], dim=-1).reshape(n, (k // 8) * 5).contiguous()


def _make_w5(n: int, k: int, device: torch.device):
    torch.manual_seed(7)
    q = torch.randint(-15, 16, (n, k), dtype=torch.int16, device=device)
    # Realistic group-32 W5 scale (~0.002 -> dequant weight std ~ 0.02).
    s = (torch.randn((n, k // 32), dtype=torch.float32, device=device) * 0.002).to(torch.bfloat16)
    w_packed = _pack_w5g32(q)
    w_ref = (q.float().view(n, k // 32, 32) * s.float().unsqueeze(-1)).view(n, k).to(torch.bfloat16)
    return w_packed, s, w_ref


@pytest.mark.parametrize("n,k", [(64, 128), (256, 3072), (512, 6656), (137, 256)])
def test_w5_dequant_exact(n: int, k: int):
    dev = torch.device("cuda")
    w_q, w_s, w_ref = _make_w5(n, k, dev)
    got = torch.ops.strix.w5_dequant(w_q, w_s)
    torch.testing.assert_close(got, w_ref, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("n,k", [(256, 1024), (512, 3072), (137, 256)])
def test_w5_gemv_matches_ref(m: int, n: int, k: int):
    dev = torch.device("cuda")
    w_q, w_s, w_ref = _make_w5(n, k, dev)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
    got = torch.ops.strix.w5_gemv(x, w_q, w_s)
    ref = torch.nn.functional.linear(x, w_ref)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("m", [1, 6, 8, 16, 24, 32, 48, 64])
@pytest.mark.parametrize("n,k", [(256, 1024), (512, 3072), (137, 256), (4096, 6656)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_w5_stream_gemm_matches_ref(m: int, n: int, k: int, with_bias: bool):
    dev = torch.device("cuda")
    w_q, w_s, w_ref = _make_w5(n, k, dev)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
    bias = torch.randn((n,), dtype=torch.bfloat16, device=dev) if with_bias else None
    got = torch.ops.strix.w5_stream_gemm(x, w_q, w_s, bias, -1)
    ref = torch.nn.functional.linear(x, w_ref, bias)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("m", [9, 16, 32, 64, 140])
@pytest.mark.parametrize("n,k", [(256, 1024), (512, 3072), (137, 256)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_w5_wmma_gemm_and_dispatch(m: int, n: int, k: int, with_bias: bool):
    dev = torch.device("cuda")
    w_q, w_s, w_ref = _make_w5(n, k, dev)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
    bias = torch.randn((n,), dtype=torch.bfloat16, device=dev) if with_bias else None
    got_wmma = torch.ops.strix.w5_wmma_gemm(w_q, x, w_s, bias)
    got_disp = torch.ops.strix.linear_w5(x, w_q, w_s, bias)
    ref = torch.nn.functional.linear(x, w_ref, bias)
    torch.testing.assert_close(got_wmma, ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(got_disp, ref, rtol=2e-2, atol=2e-2)


def test_w5_dispatch_non_128_k_and_cudagraph():
    dev = torch.device("cuda")
    # K=96 (divisible by 32, not 128) must fall back to w5_dequant cleanly at M=16
    w_q, w_s, w_ref = _make_w5(64, 96, dev)
    x = torch.randn((16, 96), dtype=torch.bfloat16, device=dev)
    kern, _ = torch.ops.strix.linear_w5_choose(x, w_q, w_s, None)
    assert kern == "w5_dequant"
    torch.testing.assert_close(
        torch.ops.strix.linear_w5(x, w_q, w_s, None),
        torch.nn.functional.linear(x, w_ref),
        rtol=2e-2,
        atol=2e-2,
    )

    # CUDA graph capture & replay at decode M=4
    w_q2, w_s2, w_ref2 = _make_w5(256, 1024, dev)
    x_buf = torch.randn((4, 1024), dtype=torch.bfloat16, device=dev)
    # Warmup
    _ = torch.ops.strix.linear_w5(x_buf, w_q2, w_s2, None)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_buf = torch.ops.strix.linear_w5(x_buf, w_q2, w_s2, None)
    x_new = torch.randn((4, 1024), dtype=torch.bfloat16, device=dev)
    x_buf.copy_(x_new)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        y_buf, torch.nn.functional.linear(x_new, w_ref2), rtol=2e-2, atol=2e-2
    )
