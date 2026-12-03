# SPDX-License-Identifier: GPL-3.0-only
"""w4a16_skinny_gemm: W4A16 for 1-16 rows on vLLM's skinny int4 layout
(RDNAHybridW4A16: ExLlama-shuffled int32 words as int8 [N, K/2], rows padded
when K/2 is a whole number of KiB), against a dequantized-weight reference."""

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

# Qwen3.8-27B (amd/Qwen3.8-27B-Quark-AWQ-INT4-W4A16, group 128) as vLLM merges
# it: GDN in_proj_qkv / in_proj_z / merged in_proj_qkvz / in_proj_ba, attention
# qkv_proj (gated q), out_proj and o_proj, gate_up_proj, down_proj.
SHAPES_27B = [
    (10240, 5120),
    (6144, 5120),
    (16384, 5120),
    (96, 5120),
    (14336, 5120),
    (5120, 6144),
    (34816, 5120),
    (5120, 17408),
]


def _pack(w_u4):
    from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import (
        pack_skinny_int4,
    )

    return pack_skinny_int4(w_u4)


def _weights(n, k, group_size, dtype=torch.bfloat16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_u4 = torch.randint(0, 16, (n, k), device="cuda", dtype=torch.int32, generator=g)
    groups = k // group_size if group_size else 1
    s = (torch.rand(n, groups, device="cuda", generator=g) * 0.05 + 0.01).to(dtype)
    if group_size == 0:
        s = s.reshape(n)
    return w_u4, s


def _dequant(w_u4, s, group_size):
    if group_size:
        return (w_u4.float() - 8.0) * s.float().repeat_interleave(group_size, 1)
    return (w_u4.float() - 8.0) * s.float().reshape(-1, 1)


def _check(out, ref, atol):
    scale = ref.abs().amax().clamp_min(1e-6)
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=atol)


# Exact (q - 8) decode and fp32 accumulation: the only error is the summation
# order and the final rounding to bf16 (2^-9 relative), so the tolerance is
# well under the W4A8 op's 6e-2.
@pytest.mark.parametrize("n,k", SHAPES_27B)
def test_27b_shapes_rows_1_to_16(n, k):
    w_u4, s = _weights(n, k, 128)
    w_q = _pack(w_u4)
    w = _dequant(w_u4, s, 128)
    del w_u4
    torch.manual_seed(1)
    for m in range(1, 17):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        out = torch.ops.strix.w4a16_skinny_gemm(x, w_q, s, None, 128, -1)
        assert out.shape == (m, n) and out.dtype == torch.bfloat16
        _check(out, x.float() @ w.t(), 8e-3)


EDGE_SHAPES = [(37, 1152), (1, 3200), (4097, 2080), (129, 2048), (33, 6144), (70, 160)]


# K not a multiple of the 1024-k wave pass (or of the K chunk), odd and tiny N,
# every group size, per-channel scales, bias, fp16, and padded weight rows
# (K = 2048 and 6144: K/2 a whole number of KiB).
@pytest.mark.parametrize("n,k", EDGE_SHAPES)
@pytest.mark.parametrize("m", [1, 3, 5, 8, 9, 13, 16])
@pytest.mark.parametrize("group_size", [0, 32, 64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_edge_shapes(n, k, m, group_size, dtype):
    if group_size and k % group_size:
        pytest.skip("K not a multiple of the group")
    w_u4, s = _weights(n, k, group_size, dtype)
    torch.manual_seed(2)
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    bias = torch.randn(n, device="cuda", dtype=dtype)
    out = torch.ops.strix.w4a16_skinny_gemm(x, _pack(w_u4), s, bias, group_size, -1)
    ref = x.float() @ _dequant(w_u4, s, group_size).t() + bias.float()
    _check(out, ref, 8e-3)


# Every tile / chunk cfg the bench sweeps (bit 0: one row per wave, bit 1:
# 64 KiB chunks), including the 27B in_proj_qkv shape.
@pytest.mark.parametrize("n,k", EDGE_SHAPES[:4] + [(10240, 5120)])
@pytest.mark.parametrize("m", [1, 8, 16])
@pytest.mark.parametrize("cfg", [0, 1, 2, 3])
def test_cfgs(n, k, m, cfg):
    group_size = 32 if k % 128 else 128
    w_u4, s = _weights(n, k, group_size)
    torch.manual_seed(4)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.strix.w4a16_skinny_gemm(x, _pack(w_u4), s, None, group_size, cfg)
    _check(out, x.float() @ _dequant(w_u4, s, group_size).t(), 8e-3)


def test_strided_activation_rows():
    # A row stride past K (a slice of a wider buffer), 16-byte aligned.
    n, k, m = 300, 2048, 6
    w_u4, s = _weights(n, k, 128)
    buf = torch.randn(m, k + 64, device="cuda", dtype=torch.bfloat16)
    x = buf[:, :k]
    out = torch.ops.strix.w4a16_skinny_gemm(x, _pack(w_u4), s, None, 128, -1)
    _check(out, x.float() @ _dequant(w_u4, s, 128).t(), 8e-3)


def test_rejects_more_than_16_rows():
    w_u4, s = _weights(64, 1024, 128)
    x = torch.randn(17, 1024, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="1..16 rows"):
        torch.ops.strix.w4a16_skinny_gemm(x, _pack(w_u4), s, None, 128, -1)


# Served decode runs under CUDA graphs: capture once, replay on new inputs.
@pytest.mark.parametrize("n,k", [(10240, 5120), (5120, 17408)])
@pytest.mark.parametrize("m", [1, 8, 16])
def test_cuda_graph_replay(n, k, m):
    w_u4, s = _weights(n, k, 128)
    w_q = _pack(w_u4)
    w = _dequant(w_u4, s, 128)
    x = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.ops.strix.w4a16_skinny_gemm(x, w_q, s, None, 128, -1)  # warm-up
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = torch.ops.strix.w4a16_skinny_gemm(x, w_q, s, None, 128, -1)
    for seed in range(3):
        torch.manual_seed(10 + seed)
        x.copy_(torch.randn(m, k, device="cuda", dtype=torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        eager = torch.ops.strix.w4a16_skinny_gemm(x, w_q, s, None, 128, -1)
        assert torch.equal(out, eager)
        _check(out, x.float() @ w.t(), 8e-3)


# The plugin's dispatcher (strix_vllm.linear._w4_apply_impl) across the
# crossover: the skinny op, the W4A16 stream op for N >= W4_STREAM_MIN_N from
# W4_STREAM_MIN_ROWS to W4_STREAM_MAX_ROWS (tests/test_w4a16_stream.py), the
# W4A8 WMMA op (int8 activations per 128-group, looser tolerance) past
# W4_SKINNY_MAX_ROWS on the other shapes.
@pytest.mark.parametrize("n,k", [(640, 1152), (5120, 6144)])
@pytest.mark.parametrize("m", [1, 4, 5, 6, 8, 12, 16, 17, 64])
def test_w4_apply_dispatch(n, k, m):
    from strix_vllm import linear

    w_u4, s = _weights(n, k, 128)
    torch.manual_seed(3)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    out = linear._w4_apply_impl(x, _pack(w_u4), s, bias, 40, 128)
    assert out.shape == (m, n) and out.dtype == x.dtype
    ref = x.float() @ _dequant(w_u4, s, 128).t() + bias.float()
    w4a16 = m <= linear.W4_SKINNY_MAX_ROWS or (
        m <= linear.W4_STREAM_MAX_ROWS and n >= linear.W4_STREAM_MIN_N
    )
    _check(out, ref, 8e-3 if w4a16 else 6e-2)
