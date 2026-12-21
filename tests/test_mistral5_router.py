# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for Sprint 3 Mistral 5 router optimizations:
- csrc/gemm/bf16_gemv_f32.hip (torch.ops.strix.bf16_gemv_f32)
- csrc/moe/mistral5_routing.hip (torch.ops.strix.mistral5_sigmoid_routing)
- python/strix_vllm/models/mistral5/ops.py (_StrixBf16GateMethod & _wrap_sigmoid_routing)
"""

import types

import pytest
import strix
import torch
from strix_vllm.models.mistral5 import ops as ml5_ops
from torch._subclasses.fake_tensor import FakeTensorMode

OPS = torch.ops.strix
gpu = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


def _ref_routing(gating_output, topk, router_biases, routed_scale, bias_space, is_padding=None):
    logits = gating_output.float()
    scores = logits.sigmoid()
    if router_biases is None:
        keys = scores
    elif bias_space == 0:
        keys = logits + router_biases.float()
    else:
        keys = scores + router_biases.float()
    keys = torch.where(torch.isnan(keys), torch.full_like(keys, float("-inf")), keys)
    ids = torch.argsort(keys, dim=-1, descending=True, stable=True)[:, :topk]
    weights = scores.gather(-1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * routed_scale
    ids = ids.to(torch.int32)
    if is_padding is not None:
        mask = is_padding.bool()
        weights = weights.masked_fill(mask[:, None], 0.0)
        ids = ids.masked_fill(mask[:, None], -1)
    return weights.contiguous(), ids.contiguous()


# ---- bf16_gemv_f32 ----------------------------------------------------------------


@gpu
@pytest.mark.parametrize("m", [0, 1, 2, 3, 4, 7, 8, 9, 12, 16, 17, 64])
@pytest.mark.parametrize("n,k", [(512, 3072), (512, 768), (512, 4096), (73, 520)])
def test_bf16_gemv_f32_matches_mm(m, n, k):
    g = torch.Generator(device="cuda").manual_seed(m * 100 + n + k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
    w = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g) * (k**-0.5))
    got = OPS.bf16_gemv_f32(x, w)
    assert got.dtype == torch.float32 and got.shape == (m, n)
    if m > 0:
        want = torch.mm(x, w.t(), out_dtype=torch.float32)
        torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)


@gpu
def test_bf16_gemv_f32_non_contiguous_x():
    n, k, m = 512, 3072, 4
    g = torch.Generator(device="cuda").manual_seed(5)
    buf = torch.randn(m, k + 1, device="cuda", dtype=torch.bfloat16, generator=g)
    x = buf[:, 1:]
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g) * 0.02
    got = OPS.bf16_gemv_f32(x, w)
    want = torch.mm(x.contiguous(), w.t(), out_dtype=torch.float32)
    torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)


@gpu
@pytest.mark.parametrize("m", [1, 3, 12, 16])
def test_bf16_gemv_f32_cuda_graph(m):
    n, k = 512, 3072
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16).clone()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        OPS.bf16_gemv_f32(x, w)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = OPS.bf16_gemv_f32(x, w)
    for seed in (1, 2):
        g = torch.Generator(device="cuda").manual_seed(seed)
        x.copy_(torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, OPS.bf16_gemv_f32(x.clone(), w))


@gpu
@pytest.mark.parametrize("m", [17, 64, 256, 512, 1024, 2048])
@pytest.mark.parametrize("n,k", [(128, 64), (512, 3072), (520, 3072)])
def test_bf16_wmma_f32_prefill_matches_mm(m, n, k):
    g = torch.Generator(device="cuda").manual_seed(m * 13 + n + k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g) * (k**-0.5)
    got = OPS.bf16_gemv_f32(x, w)
    assert got.dtype == torch.float32 and got.shape == (m, n)
    want = torch.mm(x, w.t(), out_dtype=torch.float32)
    torch.testing.assert_close(got, want, rtol=1e-3, atol=2e-2)


@gpu
def test_bf16_wmma_f32_k96_fallback():
    g = torch.Generator(device="cuda").manual_seed(99)
    x = torch.randn(128, 96, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(512, 96, device="cuda", dtype=torch.bfloat16, generator=g) * 0.1
    got = OPS.bf16_gemv_f32(x, w)
    want = torch.mm(x, w.t(), out_dtype=torch.float32)
    assert got.dtype == torch.float32 and torch.equal(got, want)


@gpu
def test_bf16_wmma_f32_cuda_graph_m256():
    n, k, m = 512, 3072, 256
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16).clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        OPS.bf16_gemv_f32(x, w)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = OPS.bf16_gemv_f32(x, w)
    g = torch.Generator(device="cuda").manual_seed(17)
    x.copy_(torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, OPS.bf16_gemv_f32(x.clone(), w))


@gpu
def test_bf16_gemv_f32_compile_dynamic_single_graph():
    torch._dynamo.reset()
    n, k = 512, 3072
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02

    def fn(x):
        return OPS.bf16_gemv_f32(x, w)

    cf = torch.compile(fn, fullgraph=True, dynamic=True)
    for m in (1, 3, 12, 16, 32):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        torch.testing.assert_close(cf(x), fn(x), rtol=1e-4, atol=1e-4)


# ---- mistral5_sigmoid_routing -----------------------------------------------------


@gpu
@pytest.mark.parametrize("e,topk", [(16, 1), (32, 8), (64, 10), (128, 10), (256, 16), (512, 10)])
@pytest.mark.parametrize("t", [0, 1, 3, 12, 160, 200])
def test_routing_shapes_match_ref(e, topk, t):
    g = torch.Generator(device="cuda").manual_seed(e * 10 + topk + t)
    gate = torch.randn(t, e, device="cuda", dtype=torch.float32, generator=g)
    bias = torch.randn(e, device="cuda", dtype=torch.float32, generator=g) * 0.1
    got_w = torch.empty((t, topk), device="cuda", dtype=torch.float32)
    got_i = torch.empty((t, topk), device="cuda", dtype=torch.int32)
    OPS.mistral5_sigmoid_routing(got_w, got_i, gate, bias, None, 3.16, 1)
    if t > 0:
        want_w, want_i = _ref_routing(gate, topk, bias, 3.16, 1)
        assert torch.equal(got_i, want_i)
        torch.testing.assert_close(got_w, want_w, rtol=1e-5, atol=1e-5)


@gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bias_space", [None, 0, 1])
def test_routing_dtypes_and_bias_modes(dtype, bias_space):
    t, e, topk = 12, 512, 10
    g = torch.Generator(device="cuda").manual_seed(42 + (bias_space or 9))
    gate = torch.randn(t, e, device="cuda", generator=g).to(dtype)
    bias = None if bias_space is None else (torch.randn(e, device="cuda", generator=g) * 0.2).to(dtype)
    got_w = torch.empty((t, topk), device="cuda", dtype=torch.float32)
    got_i = torch.empty((t, topk), device="cuda", dtype=torch.int32)
    bs = 1 if bias_space is None else bias_space
    OPS.mistral5_sigmoid_routing(got_w, got_i, gate, bias, None, 3.16, bs)
    want_w, want_i = _ref_routing(gate, topk, bias, 3.16, bs)
    assert torch.equal(got_i, want_i)
    torch.testing.assert_close(got_w, want_w, rtol=1e-5, atol=1e-5)


@gpu
def test_routing_ties_to_lower_index():
    t, e, topk = 3, 512, 10
    # Row 0: all zeros with alternating -0.0 / +0.0.
    # Row 1: coarse-rounded ties everywhere.
    # Row 2: NaN entries must not win over finite values.
    gate = torch.zeros(t, e, device="cuda", dtype=torch.float32)
    gate[0, ::2] = -0.0
    g = torch.Generator(device="cuda").manual_seed(7)
    gate[1] = torch.round(torch.randn(e, device="cuda", generator=g) * 2.0) / 4.0
    gate[2] = -1.0
    gate[2, 5] = float("nan")
    gate[2, 200] = 2.0
    bias = torch.zeros(e, device="cuda", dtype=torch.float32)
    got_w = torch.empty((t, topk), device="cuda", dtype=torch.float32)
    got_i = torch.empty((t, topk), device="cuda", dtype=torch.int32)
    OPS.mistral5_sigmoid_routing(got_w, got_i, gate, bias, None, 3.16, 1)
    want_w, want_i = _ref_routing(gate, topk, bias, 3.16, 1)
    assert torch.equal(got_i[0], torch.arange(topk, device="cuda", dtype=torch.int32))
    assert torch.equal(got_i, want_i)
    torch.testing.assert_close(got_w, want_w, rtol=1e-5, atol=1e-5)


@gpu
@pytest.mark.parametrize("pad_dtype", [torch.bool, torch.int32])
def test_routing_padding_mask(pad_dtype):
    t, e, topk = 12, 512, 10
    g = torch.Generator(device="cuda").manual_seed(19)
    gate = torch.randn(t, e, device="cuda", dtype=torch.float32, generator=g)
    bias = torch.randn(e, device="cuda", dtype=torch.float32, generator=g) * 0.1
    pad = torch.zeros(t, device="cuda", dtype=pad_dtype)
    pad[[1, 4, 11]] = 1 if pad_dtype != torch.bool else True
    got_w = torch.empty((t, topk), device="cuda", dtype=torch.float32)
    got_i = torch.empty((t, topk), device="cuda", dtype=torch.int32)
    OPS.mistral5_sigmoid_routing(got_w, got_i, gate, bias, pad, 3.16, 1)
    want_w, want_i = _ref_routing(gate, topk, bias, 3.16, 1, pad)
    assert torch.equal(got_i, want_i)
    torch.testing.assert_close(got_w, want_w, rtol=1e-5, atol=1e-5)


@gpu
@pytest.mark.parametrize("t", [1, 3, 12])
def test_routing_cuda_graph_replay(t):
    e, topk = 512, 10
    gate = torch.randn(t, e, device="cuda", dtype=torch.float32).clone()
    bias = torch.randn(e, device="cuda", dtype=torch.float32) * 0.1
    pad = torch.zeros(t, device="cuda", dtype=torch.bool)
    out_w = torch.empty((t, topk), device="cuda", dtype=torch.float32)
    out_i = torch.empty((t, topk), device="cuda", dtype=torch.int32)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        OPS.mistral5_sigmoid_routing(out_w, out_i, gate, bias, pad, 3.16, 1)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        OPS.mistral5_sigmoid_routing(out_w, out_i, gate, bias, pad, 3.16, 1)

    for seed in (3, 4):
        g = torch.Generator(device="cuda").manual_seed(seed)
        gate.copy_(torch.randn(t, e, device="cuda", dtype=torch.float32, generator=g))
        pad.zero_()
        if t > 1:
            pad[-1] = True
        graph.replay()
        torch.cuda.synchronize()
        want_w, want_i = _ref_routing(gate, topk, bias, 3.16, 1, pad)
        assert torch.equal(out_i, want_i)
        torch.testing.assert_close(out_w, want_w, rtol=1e-5, atol=1e-5)


def test_meta_shapes():
    with FakeTensorMode():
        x = torch.empty(3, 3072, device="cuda", dtype=torch.bfloat16)
        w = torch.empty(512, 3072, device="cuda", dtype=torch.bfloat16)
        out = OPS.bf16_gemv_f32(x, w)
        assert out.shape == (3, 512) and out.dtype == torch.float32
        tw = torch.empty(3, 10, device="cuda", dtype=torch.float32)
        ids = torch.empty(3, 10, device="cuda", dtype=torch.int32)
        OPS.mistral5_sigmoid_routing(tw, ids, out, None, None, 3.16, 1)


# ---- Python hook tests ------------------------------------------------------------


@gpu
def test_bf16_gate_method_lossless_guard():
    method = ml5_ops._make_bf16_gate_method()
    # Exact BF16 values stored in FP32 -> downcast cleanly.
    layer_ok = torch.nn.Module()
    w_exact = torch.randn(512, 3072, device="cuda", dtype=torch.bfloat16).float()
    layer_ok.weight = torch.nn.Parameter(w_exact, requires_grad=False)
    method.process_weights_after_loading(layer_ok)
    assert layer_ok.weight.dtype == torch.bfloat16
    assert getattr(layer_ok, "_strix_bf16_gate", False) is True

    # Non-exact FP32 values -> left untouched in FP32.
    layer_fp32 = torch.nn.Module()
    w_inexact = torch.randn(512, 3072, device="cuda", dtype=torch.float32)
    layer_fp32.weight = torch.nn.Parameter(w_inexact, requires_grad=False)
    method.process_weights_after_loading(layer_fp32)
    assert layer_fp32.weight.dtype == torch.float32
    assert not getattr(layer_fp32, "_strix_bf16_gate", False)


@gpu
def test_wrap_sigmoid_routing_routes_and_falls_back(monkeypatch):
    calls = []

    def fake_orig(*args, **kwargs):
        calls.append("orig")
        return torch.empty(0), torch.empty(0)

    wrapped = ml5_ops._wrap_sigmoid_routing(fake_orig)
    gate = torch.randn(4, 512, device="cuda", dtype=torch.float32)
    bias = torch.zeros(512, device="cuda", dtype=torch.float32)
    w, i = wrapped(None, gate, 10, True, router_biases=bias, routed_scale=3.16, bias_space="score", is_padding=None)
    assert calls == [] and w.shape == (4, 10) and i.shape == (4, 10) and i.dtype == torch.int32

    # Fallback: E > 512 or not renormalize
    wrapped(None, torch.randn(4, 520, device="cuda"), 10, True, router_biases=None, routed_scale=3.16, bias_space="score", is_padding=None)
    wrapped(None, gate, 10, False, router_biases=bias, routed_scale=3.16, bias_space="score", is_padding=None)
    assert calls == ["orig", "orig"]
