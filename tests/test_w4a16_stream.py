# SPDX-License-Identifier: GPL-3.0-only
"""w4a16_stream_gemm: W4A16 for 1-64 rows (served from 8 / 9 rows to 64,
speculative verify with several requests) on vLLM's skinny int4 layout (RDNAHybridW4A16:
ExLlama-shuffled int32 words as int8 [N, K/2], rows padded when K/2 is a whole
number of KiB), against a dequantized-weight reference."""

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

# Qwen3.8-27B AWQ INT4 (group 128) as vLLM merges it: GDN in_proj_qkvz,
# out_proj / o_proj, attention qkv_proj (gated q), gate_up_proj, down_proj.
SHAPES_27B = [(16384, 5120), (5120, 6144), (14336, 5120), (34816, 5120), (5120, 17408)]
# gemma-4-31B QAT W4A16 (group 32): sliding / full qkv_proj, sliding / full
# o_proj, gate_up_proj, down_proj.
SHAPES_31B = [
    (16384, 5376),
    (18432, 5376),
    (5376, 8192),
    (5376, 16384),
    (43008, 5376),
    (5376, 21504),
]
ROWS = [8, 9, 12, 14, 15, 16, 17, 24, 31, 32, 33, 40, 48, 49, 56, 64]


def _pack(w_u4):
    from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import (
        pack_skinny_int4,
    )

    return pack_skinny_int4(w_u4)


def _weights(n, k, group_size, dtype=torch.bfloat16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_u4 = torch.randint(0, 16, (n, k), device="cuda", dtype=torch.int32, generator=g)
    s = torch.rand(n, k // group_size, device="cuda", generator=g) * 0.05 + 0.01
    s = s.to(dtype)
    return w_u4, s


def _dequant(w_u4, s, group_size):
    return (w_u4.float() - 8.0) * s.float().repeat_interleave(group_size, 1)


def _check(out, ref, atol):
    scale = ref.abs().amax().clamp_min(1e-6)
    torch.testing.assert_close(out.float() / scale, ref / scale, rtol=0, atol=atol)


def _run_shapes(n, k, group_size):
    w_u4, s = _weights(n, k, group_size)
    w_q = _pack(w_u4)
    w = _dequant(w_u4, s, group_size)
    del w_u4
    torch.manual_seed(1)
    for m in ROWS:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        out = torch.ops.strix.w4a16_stream_gemm(x, w_q, s, None, group_size, -1)
        assert out.shape == (m, n) and out.dtype == torch.bfloat16
        _check(out, x.float() @ w.t(), 8e-3)


# The dequantized-weight GEMM with fp32 sums (bf16: a * (128 + q) on the WMMA
# from a -136 * row-sum start, folded by the group scale; only the summation
# order and the final rounding to bf16 differ), so the skinny op's tolerance,
# well under the W4A8 op's 6e-2.
@pytest.mark.parametrize("n,k", SHAPES_27B)
def test_27b_shapes(n, k):
    _run_shapes(n, k, 128)


@pytest.mark.parametrize("n,k", SHAPES_31B)
def test_31b_shapes(n, k):
    _run_shapes(n, k, 32)


# N not a multiple of the 128-column workgroup or of 16 (idle waves, clamped
# rows), K of one, two and three 256-k stages (the odd tail stage) and a long
# one, every group size, bias, fp16, padded weight rows (K = 2048, 6144: K/2 a
# whole number of KiB), both K-stagger settings, split-K into 1-4 parts
# (clamped to the stage count: K = 256 is one stage) and both weight-load
# variants at 33-64 rows.
EDGE_SHAPES = [
    (2064, 768),
    (100, 256),
    (2048, 512),
    (4097, 2048),
    (96, 5120),
    (300, 6144),
]


@pytest.mark.parametrize("n,k", EDGE_SHAPES)
@pytest.mark.parametrize("m", [1, 7, 15, 16, 17, 33, 48, 64])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_edge_shapes(n, k, m, group_size, dtype):
    w_u4, s = _weights(n, k, group_size, dtype)
    torch.manual_seed(2)
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    bias = torch.randn(n, device="cuda", dtype=dtype)
    ref = x.float() @ _dequant(w_u4, s, group_size).t() + bias.float()
    w_q = _pack(w_u4)
    # cfg bit 0: no stagger; bits 1-3: split-K count; bit 4: weight exchange
    # instead of duplicate loads (33-64 rows).
    for cfg in (-1, 1, 1 << 1, 2 << 1, (3 << 1) | 1, 4 << 1, 16, (2 << 1) | 16):
        out = torch.ops.strix.w4a16_stream_gemm(x, w_q, s, bias, group_size, cfg)
        assert out.shape == (m, n) and out.dtype == dtype
        _check(out, ref, 8e-3)


# Split-K: every split count gives the same answer as one pass up to fp32
# summation order, and a given count is bitwise repeatable (the last split
# adds the partials in split order, whichever finishes last). N = 5376 picks
# a split on its own (42 column blocks on 20 WGPs).
@pytest.mark.parametrize("n,k,group_size", [(5376, 8192, 32), (5120, 6144, 128)])
@pytest.mark.parametrize("m", [9, 32, 64])
def test_split_k(n, k, group_size, m):
    w_u4, s = _weights(n, k, group_size)
    w_q = _pack(w_u4)
    torch.manual_seed(6)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    ref = x.float() @ _dequant(w_u4, s, group_size).t()
    for cfg in (-1, 1 << 1, 2 << 1, 3 << 1, 4 << 1, (3 << 1) | 16):
        outs = [torch.ops.strix.w4a16_stream_gemm(x, w_q, s, None, group_size, cfg)
                for _ in range(3)]
        _check(outs[0], ref, 8e-3)
        assert all(torch.equal(outs[0], o) for o in outs[1:])


def test_activation_offset_and_outliers():
    # A large common offset on the activations (sum(a) >> sum(a * (q - 8)))
    # and one outlier column: the bf16 path cancels 136 * sum(a) per group.
    n, k = 2048, 5120
    w_u4, s = _weights(n, k, 128)
    torch.manual_seed(5)
    x = torch.randn(32, k, device="cuda") * 0.5 + 4.0
    x[:, 77] = 300.0
    x = x.bfloat16()
    out = torch.ops.strix.w4a16_stream_gemm(x, _pack(w_u4), s, None, 128, -1)
    _check(out, x.float() @ _dequant(w_u4, s, 128).t(), 8e-3)


def test_strided_activation_rows():
    # A row stride past K (a slice of a wider buffer), 16-byte aligned.
    n, k, m = 2048, 2048, 40
    w_u4, s = _weights(n, k, 128)
    buf = torch.randn(m, k + 64, device="cuda", dtype=torch.bfloat16)
    x = buf[:, :k]
    out = torch.ops.strix.w4a16_stream_gemm(x, _pack(w_u4), s, None, 128, -1)
    _check(out, x.float() @ _dequant(w_u4, s, 128).t(), 8e-3)


def test_rejects_unsupported_calls():
    w_u4, s = _weights(2048, 1024, 128)
    w_q = _pack(w_u4)
    x = torch.randn(65, 1024, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="1..64 rows"):
        torch.ops.strix.w4a16_stream_gemm(x, w_q, s, None, 128, -1)
    w_u4, s = _weights(2048, 1152, 128)
    x = torch.randn(32, 1152, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="K % 256"):
        torch.ops.strix.w4a16_stream_gemm(x, _pack(w_u4), s, None, 128, -1)


# Served verify steps run under CUDA graphs: capture once, replay on new inputs.
@pytest.mark.parametrize("n,k,group_size", [(16384, 5120, 128), (5376, 21504, 32)])
@pytest.mark.parametrize("m", [15, 32, 64])
def test_cuda_graph_replay(n, k, group_size, m):
    w_u4, s = _weights(n, k, group_size)
    w_q = _pack(w_u4)
    w = _dequant(w_u4, s, group_size)
    x = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.ops.strix.w4a16_stream_gemm(x, w_q, s, None, group_size, -1)  # warm-up
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = torch.ops.strix.w4a16_stream_gemm(x, w_q, s, None, group_size, -1)
    for seed in range(3):
        torch.manual_seed(10 + seed)
        x.copy_(torch.randn(m, k, device="cuda", dtype=torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        eager = torch.ops.strix.w4a16_stream_gemm(x, w_q, s, None, group_size, -1)
        assert torch.equal(out, eager)
        _check(out, x.float() @ w.t(), 8e-3)


# The plugin's dispatcher (strix_vllm.linear._w4_apply_impl) across both
# crossovers: the skinny op, the stream op from W4_STREAM_MIN_ROWS[group] to
# W4_STREAM_MAX_ROWS (N >= W4_STREAM_MIN_N), then the W4A8 WMMA op (int8
# activations per 128-group, looser tolerance); N below the minimum stays on
# the skinny op to W4_SKINNY_MAX_ROWS and W4A8 past it.
@pytest.mark.parametrize("n,k,group_size", [(5120, 6144, 128), (5376, 5376, 32),
                                            (1024, 5120, 128)])
@pytest.mark.parametrize("m", [7, 8, 9, 10, 12, 14, 15, 16, 32, 48, 64, 65])
def test_w4_apply_dispatch(n, k, group_size, m):
    from strix_vllm import linear

    w_u4, s = _weights(n, k, group_size)
    torch.manual_seed(3)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    out = linear._w4_apply_impl(x, _pack(w_u4), s, bias, 40, group_size)
    assert out.shape == (m, n) and out.dtype == x.dtype
    ref = x.float() @ _dequant(w_u4, s, group_size).t() + bias.float()
    w4a16 = m <= linear.W4_SKINNY_MAX_ROWS or (
        m <= linear.W4_STREAM_MAX_ROWS and n >= linear.W4_STREAM_MIN_N
    )
    _check(out, ref, 8e-3 if w4a16 else 6e-2)
