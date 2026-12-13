# SPDX-License-Identifier: GPL-3.0-only
"""hadamard128 (csrc/moe/hadamard128.hip): the orthogonal 128-point
Walsh-Hadamard transform along the last dimension of a contiguous 2-D bf16
[R, D] (D % 128 == 0) -- one wave32 per 128-element chunk, four values per
lane, seven butterfly stages, normalized by 1 / sqrt(128). A
strix_expert_hadamard=128 checkpoint applies it to the expert activations
and to the fused silu(gate) * up intermediate (the W4A16 and W8A8 MoE
routes; tests/test_w4_lut16.py).

The transform is exact for bf16 inputs up to one fp32 multiply by
1 / sqrt(128) and one round to bf16 (the butterfly sums of bf16 values need
at most 15 mantissa bits), so the reference is the normalized Sylvester
matrix H (H @ H.T == I, entries +-1 / sqrt(128)) applied in fp64 to the
bf16-cast input and cast back; every check below is that comparison.

- [1, 2048], [8, 512] (a short D) and [257, 2048] (an odd row count),
  out-of-place and in-place: close to the fp64 Sylvester reference, cosine
  similarity, and the two modes bit-identical;
- H applied twice recovers x within bf16 rounding;
- R = 0 is a no-op;
- CUDA graph capture, replayed on new input: bit-identical to the eager
  launch.
"""

import gc
import math

import pytest
import strix
import torch
from test_moe_decode import randn

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

SHAPES = [(1, 2048), (8, 512), (257, 2048)]


def _sylvester(n: int) -> torch.Tensor:
    """The normalized Sylvester Hadamard matrix [n, n] in fp64."""
    h = torch.tensor([[1.0]], dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


H128 = _sylvester(128)


def had_ref(x: torch.Tensor) -> torch.Tensor:
    """hadamard128's transform in fp64: every 128-element chunk of the last
    dimension of the bf16-cast input multiplied by H128, cast back to bf16."""
    shape = x.shape
    out = x.to(torch.float64).reshape(-1, 128) @ H128.to(x.device).T
    return out.reshape(shape).to(torch.bfloat16)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    return float(af @ bf / (af.norm() * bf.norm()))


@pytest.fixture(autouse=True)
def _free_gpu_memory():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def test_sylvester_is_orthogonal():
    eye = torch.eye(128, dtype=torch.float64)
    assert torch.allclose(H128 @ H128.T, eye, atol=1e-12)
    unit = torch.full((128, 128), 1.0 / math.sqrt(128.0), dtype=torch.float64)
    assert torch.equal(H128.abs(), unit)


@pytest.mark.parametrize("shape", SHAPES)
def test_matches_sylvester_reference(shape):
    x = randn(shape, seed=11 + shape[0])
    ref = had_ref(x)
    out = torch.empty_like(x)
    torch.ops.strix.hadamard128(x, out)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    assert _cosine(out, ref) > 0.9999
    inplace = x.clone()
    torch.ops.strix.hadamard128(inplace, inplace)
    assert torch.equal(inplace, out)
    torch.testing.assert_close(inplace.float(), ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("shape", SHAPES)
def test_twice_recovers_x(shape):
    """H is an involution: the two bf16 roundings (after H(x) and after
    H(H(x))) leave x within bf16 rounding."""
    x = randn(shape, seed=23 + shape[0])
    y = torch.empty_like(x)
    z = torch.empty_like(x)
    torch.ops.strix.hadamard128(x, y)
    torch.ops.strix.hadamard128(y, z)
    torch.testing.assert_close(z.float(), x.float(), atol=2e-2, rtol=2e-2)


def test_empty_is_a_noop():
    x = torch.empty(0, 2048, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(x)
    torch.ops.strix.hadamard128(x, out)  # must not raise
    assert out.shape == (0, 2048)


def test_cuda_graph_capture_replay():
    """The launch is capture safe (no syncs, no allocations): a replay on new
    input is bit-identical to the eager launch on that input."""
    shape = (8, 2048)
    x_buf = randn(shape, seed=31)
    out_buf = torch.empty_like(x_buf)
    ref_out = torch.empty_like(x_buf)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.ops.strix.hadamard128(x_buf, out_buf)  # warm-up outside capture
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.hadamard128(x_buf, out_buf)
    for seed in (32, 33, 34):
        x_buf.copy_(randn(shape, seed=seed))
        g.replay()
        torch.cuda.synchronize()
        torch.ops.strix.hadamard128(x_buf, ref_out)
        assert torch.equal(out_buf, ref_out), seed