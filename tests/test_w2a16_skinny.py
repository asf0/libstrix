# SPDX-License-Identifier: GPL-3.0-only
"""Tests for `strix::w2a16_skinny_gemm` and `lm_head_w8` `w2rescore` mode."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

try:
    import strix  # noqa: F401

    torch.ops.strix.w2a16_skinny_gemm  # noqa: B018
    HAS_OP = True
except (ImportError, AttributeError, RuntimeError):
    HAS_OP = False

DEV = "cuda"


def _needs_gpu():
    if not torch.cuda.is_available() or not HAS_OP:
        pytest.skip("needs CUDA and w2a16_skinny_gemm op")


@pytest.mark.parametrize("M", [1, 3, 4, 8, 12, 16])
@pytest.mark.parametrize("shape", [(64, 64), (256, 256), (3072, 3072)])
@pytest.mark.parametrize("group", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_w2a16_skinny_parity(M, shape, group, dtype):
    _needs_gpu()
    N, K = shape
    if K % group != 0:
        pytest.skip("K not divisible by group")
    from strix_vllm import draft_head as dh

    g = torch.Generator(device=DEV).manual_seed(17 + M + N + group)
    w = torch.randn((N, K), dtype=dtype, device=DEV, generator=g) * 0.25
    x = torch.randn((M, K), dtype=dtype, device=DEV, generator=g)
    bias = torch.randn((N,), dtype=dtype, device=DEV, generator=g) * 0.1

    q, s, m = dh.quantize_w2(w, group)
    w_ref = dh.dequantize_w2(q, s, m, group)
    w_q2, w_sm2 = dh.pack_w2(w, group)

    got = torch.ops.strix.w2a16_skinny_gemm(x, w_q2, w_sm2, bias, group)
    want = (x.float() @ w_ref.t() + bias.float()).to(dtype)
    assert got.shape == (M, N) and got.dtype == dtype
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    err = float((got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-6))
    assert err < tol, f"rel err {err:.5f} >= {tol}"


def test_w2a16_skinny_cudagraph_and_meta():
    _needs_gpu()
    from strix_vllm import draft_head as dh

    M, N, K, group = 3, 1024, 3072, 64
    w = torch.randn((N, K), dtype=torch.bfloat16, device=DEV) * 0.2
    x = torch.randn((M, K), dtype=torch.bfloat16, device=DEV)
    q, s, m = dh.quantize_w2(w, group)
    w_ref = dh.dequantize_w2(q, s, m, group)
    w_q2, w_sm2 = dh.pack_w2(w, group)

    _ = torch.ops.strix.w2a16_skinny_gemm(x, w_q2, w_sm2, None, group)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = torch.ops.strix.w2a16_skinny_gemm(x, w_q2, w_sm2, None, group)
    x.mul_(0.7).add_(0.15)
    graph.replay()
    torch.cuda.synchronize()
    want = (x.float() @ w_ref.t()).to(torch.bfloat16)
    err = float((out.float() - want.float()).norm() / want.float().norm().clamp_min(1e-6))
    assert err < 2e-2

    with FakeTensorMode():
        mx = torch.empty((3, 3072), dtype=torch.bfloat16, device="meta")
        mw = torch.empty((1024, 3072 // 4), dtype=torch.uint8, device="meta")
        ms = torch.empty((1024, 3072 // 64), dtype=torch.int32, device="meta")
        mr = torch.ops.strix.w2a16_skinny_gemm(mx, mw, ms, None, 64)
        assert tuple(mr.shape) == (3, 1024) and mr.dtype == torch.bfloat16


def test_lm_head_w2rescore_convert_and_forward():
    _needs_gpu()
    from strix_vllm import lm_head_w8

    class _Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator(device=DEV).manual_seed(77)
            self.weight = torch.nn.Parameter(
                torch.randn((2048, 3072), dtype=torch.bfloat16, device=DEV, generator=g) * 0.1
            )

    layer = _Head()
    res = lm_head_w8.convert(layer, "w2rescore", 40, k=64)
    assert not isinstance(res, str), f"w2rescore convert failed: {res}"
    added, freed = res
    assert added > 0 and freed == 0

    g = torch.Generator(device=DEV).manual_seed(99)
    x = torch.randn((4, 3072), dtype=torch.bfloat16, device=DEV, generator=g)
    out = lm_head_w8.forward(layer, x, None, out_dtype=torch.float32)
    ref = torch.nn.functional.linear(x, layer.weight).float()
    assert out.shape == (4, 2048) and out.dtype == torch.float32
    top = ref.amax(-1)
    picked = ref.gather(1, out.argmax(-1, keepdim=True)).squeeze(1)
    assert bool(((top - picked) <= top.abs() * 2**-7).all())

    out_skip = lm_head_w8.forward(layer, x, None, skip_rescore=True)
    assert out_skip.shape == (4, 2048) and out_skip.dtype == torch.bfloat16
