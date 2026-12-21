# SPDX-License-Identifier: GPL-3.0-only
"""Tests for `strix::wide_residual_{read_norm,write,write_read_norm}_bf16`."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

try:
    import strix  # noqa: F401

    torch.ops.strix.wide_residual_read_norm_bf16  # noqa: B018
    torch.ops.strix.wide_residual_write_bf16  # noqa: B018
    torch.ops.strix.wide_residual_write_read_norm_bf16  # noqa: B018
    HAS_OPS = True
except (ImportError, AttributeError, RuntimeError):
    HAS_OPS = False

DEV = "cuda"


def _needs_gpu():
    if not torch.cuda.is_available() or not HAS_OPS:
        pytest.skip("needs CUDA and wide_residual ops")


def _ref_read_norm(streams, read_logit, norm_w, eps):
    s = read_logit.shape[0]
    res = streams.view(streams.shape[0], s, norm_w.shape[0])
    factors = torch.sigmoid(read_logit.float()).to(torch.bfloat16)
    mixed = torch.matmul(factors, res).float()
    inv = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (mixed * inv * norm_w.float()).to(torch.bfloat16)


def _ref_write(streams, update, write_logit, retention_logit, max_forget):
    s = write_logit.shape[0]
    res = streams.view(streams.shape[0], s, update.shape[1])
    w = (2.0 * torch.sigmoid(write_logit.float())).to(torch.bfloat16).view(1, s, 1)
    r = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).to(
        torch.bfloat16
    ).view(1, s, 1)
    return torch.addcmul(res * r, update.unsqueeze(1), w).flatten(-2)


@pytest.mark.parametrize("T", [0, 1, 3, 12, 64])
@pytest.mark.parametrize("S", [1, 3, 4, 8])
@pytest.mark.parametrize("D", [64, 3072])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
def test_wide_residual_parity(T, S, D, w_dtype):
    _needs_gpu()
    g = torch.Generator(device=DEV).manual_seed(101)
    streams = torch.randn((T, S * D), dtype=torch.bfloat16, device=DEV, generator=g)
    update = torch.randn((T, D), dtype=torch.bfloat16, device=DEV, generator=g)
    read_logit = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    write_logit = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    ret_logit = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    norm_w = torch.randn((D,), dtype=w_dtype, device=DEV, generator=g)
    eps = 1e-5
    mf = 0.1

    got_rn = torch.ops.strix.wide_residual_read_norm_bf16(
        streams, read_logit, norm_w, eps
    )
    want_rn = _ref_read_norm(streams, read_logit, norm_w, eps)
    torch.testing.assert_close(got_rn, want_rn, atol=2e-2, rtol=2e-2)

    got_w = torch.ops.strix.wide_residual_write_bf16(
        streams, update, write_logit, ret_logit, mf
    )
    want_w = _ref_write(streams, update, write_logit, ret_logit, mf)
    torch.testing.assert_close(got_w, want_w, atol=1e-2, rtol=1e-2)

    got_f_s, got_f_n = torch.ops.strix.wide_residual_write_read_norm_bf16(
        streams, update, write_logit, ret_logit, mf, read_logit, norm_w, eps
    )
    want_f_n = _ref_read_norm(want_w, read_logit, norm_w, eps)
    torch.testing.assert_close(got_f_s, want_w, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(got_f_n, want_f_n, atol=2e-2, rtol=2e-2)


def test_wide_residual_cudagraph_and_meta():
    _needs_gpu()
    T, S, D = 12, 3, 3072
    g = torch.Generator(device=DEV).manual_seed(202)
    streams = torch.randn((T, S * D), dtype=torch.bfloat16, device=DEV, generator=g)
    update = torch.randn((T, D), dtype=torch.bfloat16, device=DEV, generator=g)
    rl = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    wl = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    ret = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    nw = torch.randn((D,), dtype=torch.bfloat16, device=DEV, generator=g)

    _ = torch.ops.strix.wide_residual_write_read_norm_bf16(
        streams, update, wl, ret, 0.1, rl, nw, 1e-5
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_s, out_n = torch.ops.strix.wide_residual_write_read_norm_bf16(
            streams, update, wl, ret, 0.1, rl, nw, 1e-5
        )
    streams.mul_(0.5)
    update.add_(0.25)
    graph.replay()
    torch.cuda.synchronize()
    want_s = _ref_write(streams, update, wl, ret, 0.1)
    want_n = _ref_read_norm(want_s, rl, nw, 1e-5)
    torch.testing.assert_close(out_s, want_s, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_n, want_n, atol=2e-2, rtol=2e-2)

    with FakeTensorMode():
        ms = torch.empty((12, 9216), dtype=torch.bfloat16, device="meta")
        mu = torch.empty((12, 3072), dtype=torch.bfloat16, device="meta")
        ml = torch.empty((3,), dtype=torch.float32, device="meta")
        mw = torch.empty((3072,), dtype=torch.bfloat16, device="meta")
        r1 = torch.ops.strix.wide_residual_read_norm_bf16(ms, ml, mw, 1e-5)
        r2 = torch.ops.strix.wide_residual_write_bf16(ms, mu, ml, ml, 0.1)
        r3, r4 = torch.ops.strix.wide_residual_write_read_norm_bf16(
            ms, mu, ml, ml, 0.1, ml, mw, 1e-5
        )
        assert tuple(r1.shape) == (12, 3072)
        assert tuple(r2.shape) == (12, 9216)
        assert tuple(r3.shape) == (12, 9216)
        assert tuple(r4.shape) == (12, 3072)
        r5, r6 = torch.ops.strix.wide_residual_write_read_norm_bf16(
            ms, mu, ml, ml, 0.1, ml, mw, 1e-5, mu
        )
        r7, r8, r9 = torch.ops.strix.wide_residual_write_read2_norm_bf16(
            ms, mu, None, ml, ml, 0.1, ml, mw, 1e-5, ml, mw, 1e-5
        )
        r10, r11, r12 = torch.ops.strix.wide_residual_write_read2_norm_bf16(
            ms, mu, mu, ml, ml, 0.1, ml, mw, 1e-5, ml, mw, 1e-5
        )
        assert tuple(r5.shape) == (12, 9216)
        assert tuple(r6.shape) == (12, 3072)
        assert tuple(r7.shape) == (12, 9216)
        assert tuple(r8.shape) == (12, 3072)
        assert tuple(r9.shape) == (12, 3072)
        assert tuple(r10.shape) == (12, 9216)
        assert tuple(r11.shape) == (12, 3072)
        assert tuple(r12.shape) == (12, 3072)


@pytest.mark.parametrize("T", [0, 1, 12, 64])
@pytest.mark.parametrize("S", [1, 3, 8])
@pytest.mark.parametrize("D", [64, 3072, 4608])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("has_u2", [False, True])
def test_wide_residual_wrn_u2_and_read2_parity(T, S, D, w_dtype, has_u2):
    _needs_gpu()
    g = torch.Generator(device=DEV).manual_seed(303)
    streams = torch.randn((T, S * D), dtype=torch.bfloat16, device=DEV, generator=g)
    u1 = torch.randn((T, D), dtype=torch.bfloat16, device=DEV, generator=g)
    u2 = (
        torch.randn((T, D), dtype=torch.bfloat16, device=DEV, generator=g)
        if has_u2
        else None
    )
    wl = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    ret = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    rl1 = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    rl2 = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    nw1 = torch.randn((D,), dtype=w_dtype, device=DEV, generator=g)
    nw2 = torch.randn((D,), dtype=w_dtype, device=DEV, generator=g)
    eps1, eps2, mf = 1e-5, 1e-6, 0.1

    merged = u1 if u2 is None else (u1 + u2)
    want_s = _ref_write(streams, merged, wl, ret, mf)
    want_n1 = _ref_read_norm(want_s, rl1, nw1, eps1)
    want_n2 = _ref_read_norm(want_s, rl2, nw2, eps2)

    if has_u2:
        got_s, got_n1 = torch.ops.strix.wide_residual_write_read_norm_bf16(
            streams, u1, wl, ret, mf, rl1, nw1, eps1, u2
        )
        torch.testing.assert_close(got_s, want_s, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(got_n1, want_n1, atol=2e-2, rtol=2e-2)

    got_s2, got_r1, got_r2 = torch.ops.strix.wide_residual_write_read2_norm_bf16(
        streams, u1, u2, wl, ret, mf, rl1, nw1, eps1, rl2, nw2, eps2
    )
    torch.testing.assert_close(got_s2, want_s, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(got_r1, want_n1, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(got_r2, want_n2, atol=2e-2, rtol=2e-2)


def test_wide_residual_wrn_u2_and_read2_cudagraph():
    _needs_gpu()
    T, S, D = 12, 3, 3072
    g = torch.Generator(device=DEV).manual_seed(304)
    streams = torch.randn((T, S * D), dtype=torch.bfloat16, device=DEV, generator=g)
    u1 = torch.randn((T, D), dtype=torch.bfloat16, device=DEV, generator=g)
    u2 = torch.randn((T, D), dtype=torch.bfloat16, device=DEV, generator=g)
    wl = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    ret = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    rl1 = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    rl2 = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    nw1 = torch.randn((D,), dtype=torch.bfloat16, device=DEV, generator=g)
    nw2 = torch.randn((D,), dtype=torch.float32, device=DEV, generator=g)

    _ = torch.ops.strix.wide_residual_write_read_norm_bf16(
        streams, u1, wl, ret, 0.1, rl1, nw1, 1e-5, u2
    )
    _ = torch.ops.strix.wide_residual_write_read2_norm_bf16(
        streams, u1, u2, wl, ret, 0.1, rl1, nw1, 1e-5, rl2, nw2, 1e-6
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        os1, on1 = torch.ops.strix.wide_residual_write_read_norm_bf16(
            streams, u1, wl, ret, 0.1, rl1, nw1, 1e-5, u2
        )
        os2, or1, or2 = torch.ops.strix.wide_residual_write_read2_norm_bf16(
            streams, u1, u2, wl, ret, 0.1, rl1, nw1, 1e-5, rl2, nw2, 1e-6
        )
    streams.mul_(0.5)
    u1.add_(0.25)
    u2.sub_(0.125)
    graph.replay()
    torch.cuda.synchronize()
    want_s = _ref_write(streams, u1 + u2, wl, ret, 0.1)
    want_n1 = _ref_read_norm(want_s, rl1, nw1, 1e-5)
    want_n2 = _ref_read_norm(want_s, rl2, nw2, 1e-6)
    torch.testing.assert_close(os1, want_s, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(on1, want_n1, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(os2, want_s, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(or1, want_n1, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(or2, want_n2, atol=2e-2, rtol=2e-2)


def test_wide_residual_read_norm_wrapper_parity_and_compile():
    _needs_gpu()
    from strix_vllm.models.mistral5 import ops as ml5_ops

    class _Norm:
        def __init__(self, w, eps):
            self.weight = w
            self.variance_epsilon = eps

    class _RO:
        def __init__(self, rl):
            self.num_residuals = rl.shape[0]
            self.read_logit = rl

    def orig_rn(self, h, norm):
        return _ref_read_norm(h, self.read_logit, norm.weight, norm.variance_epsilon)

    wrapped = ml5_ops._wrap_wide_residual_read_norm(orig_rn)
    rl = torch.randn((4,), dtype=torch.float32, device=DEV)
    nw = torch.randn((3072,), dtype=torch.bfloat16, device=DEV)
    ro = _RO(rl)
    norm = _Norm(nw, 1e-5)

    for T in (1, 12, 256):
        h = torch.randn((T, 4 * 3072), dtype=torch.bfloat16, device=DEV)
        got = wrapped(ro, h, norm)
        want = orig_rn(ro, h, norm)
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)

    torch._dynamo.reset()

    def fn(h):
        return wrapped(ro, h, norm)

    cf = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=True)
    for T in (1, 12, 256):
        h = torch.randn((T, 4 * 3072), dtype=torch.bfloat16, device=DEV)
        torch.testing.assert_close(cf(h), fn(h), atol=0, rtol=0)
    torch._dynamo.reset()


@pytest.mark.parametrize("shape", [(0, 64), (1, 1), (1, 7), (1, 8), (1, 13), (32, 4096), (64, 12288)])
@pytest.mark.parametrize("round_clamp", [False, True])
def test_clamped_relu2_bf16_parity(shape, round_clamp):
    _needs_gpu()
    clamp_scale = 8.0
    g = torch.Generator(device=DEV).manual_seed(303)
    x = torch.randn(shape, dtype=torch.bfloat16, device=DEV, generator=g) * 6.0
    if x.numel() > 0:
        x.view(-1)[0] = 0.0
        if x.numel() > 1:
            x.view(-1)[1] = -25.0
        if x.numel() > 2:
            x.view(-1)[2] = 50.0
    got = torch.ops.strix.clamped_relu2_bf16(x, clamp_scale, round_clamp)
    c = clamp_scale * torch.tanh(x.float() / clamp_scale)
    if round_clamp:
        c = c.to(torch.bfloat16).float()
    want = c.relu().square().to(torch.bfloat16)
    torch.testing.assert_close(got, want, atol=1e-2, rtol=1e-2)


def test_clamped_relu2_bf16_cudagraph_and_meta():
    _needs_gpu()
    x = torch.randn((64, 4096), dtype=torch.bfloat16, device=DEV) * 5.0
    _ = torch.ops.strix.clamped_relu2_bf16(x, 8.0, False)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = torch.ops.strix.clamped_relu2_bf16(x, 8.0, False)
    x.mul_(0.5).add_(1.0)
    graph.replay()
    torch.cuda.synchronize()
    want = (8.0 * torch.tanh(x.float() / 8.0)).relu().square().to(torch.bfloat16)
    torch.testing.assert_close(out, want, atol=1e-2, rtol=1e-2)

    with FakeTensorMode():
        mx = torch.empty((17, 4096), dtype=torch.bfloat16, device="meta")
        mr = torch.ops.strix.clamped_relu2_bf16(mx, 8.0, True)
        assert tuple(mr.shape) == (17, 4096) and mr.dtype == torch.bfloat16


def test_decoder_layer_forward_wrn_wrapper_parity_and_compile():
    _needs_gpu()
    from strix_vllm.models.mistral5 import ops as ml5_ops

    class _Norm:
        def __init__(self, w, eps):
            self.weight = w
            self.variance_epsilon = eps

    class _Conn:
        def __init__(self, rl, wl, ret, mf=0.1):
            self.num_residuals = rl.shape[0]
            self.read_logit = rl
            self.write_logit = wl
            self.retention_logit = ret
            self.max_forget = mf

        def read_normed(self, h, norm):
            return _ref_read_norm(h, self.read_logit, norm.weight, norm.variance_epsilon)

        def write(self, h, u):
            return _ref_write(h, u, self.write_logit, self.retention_logit, self.max_forget)

    class _DummyGDP:
        def __call__(self, pos, x):
            return x * 0.5

    class _DummyMoE:
        pass

    class _DummyMLP:
        def __call__(self, x):
            return x * 0.25

    class _DummyLayer:
        def __init__(self):
            g = torch.Generator(device=DEV).manual_seed(404)
            rl = torch.randn((3,), dtype=torch.float32, device=DEV, generator=g)
            wl = torch.randn((3,), dtype=torch.float32, device=DEV, generator=g)
            ret = torch.randn((3,), dtype=torch.float32, device=DEV, generator=g)
            nw = torch.randn((3072,), dtype=torch.bfloat16, device=DEV, generator=g)
            self.attention_wide_residual = _Conn(rl, wl, ret)
            self.ffn_wide_residual = _Conn(rl.clone(), wl.clone(), ret.clone())
            self.input_layernorm = _Norm(nw, 1e-5)
            self.post_attention_layernorm = _Norm(nw.clone(), 1e-5)
            self.self_attn = _DummyGDP()
            self.mlp = _DummyMLP()

    layer = _DummyLayer()
    wrapped = ml5_ops._wrap_decoder_layer_forward(_DummyGDP, _DummyMoE)

    def ref_fwd(pos, h):
        normed = layer.attention_wide_residual.read_normed(h, layer.input_layernorm)
        u = layer.self_attn(pos, normed)
        h = layer.attention_wide_residual.write(h, u)
        fi = layer.ffn_wide_residual.read_normed(h, layer.post_attention_layernorm)
        u2 = layer.mlp(fi)
        return layer.ffn_wide_residual.write(h, u2)

    g_in = torch.Generator(device=DEV).manual_seed(405)
    for T in (1, 12, 256):
        pos = torch.arange(T, device=DEV)
        h = torch.randn((T, 3 * 3072), dtype=torch.bfloat16, device=DEV, generator=g_in)
        got = wrapped(layer, pos, h)
        want = ref_fwd(pos, h)
        torch.testing.assert_close(got, want, atol=4e-2, rtol=4e-2)

    torch._dynamo.reset()

    def fn(pos, h):
        return wrapped(layer, pos, h)

    cf = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=True)
    for T in (1, 12, 256):
        pos = torch.arange(T, device=DEV)
        h = torch.randn((T, 3 * 3072), dtype=torch.bfloat16, device=DEV)
        torch.testing.assert_close(cf(pos, h), fn(pos, h), atol=0, rtol=0)
    torch._dynamo.reset()


def test_model_forward_cross_layer_wrn_parity_and_compile():
    _needs_gpu()
    import types
    from strix_vllm.models.mistral5 import ops as ml5_ops

    class _Norm:
        def __init__(self, w, eps):
            self.weight = w
            self.variance_epsilon = eps

    class _Conn:
        def __init__(self, rl, wl, ret, mf=0.1):
            self.num_residuals = rl.shape[0]
            self.read_logit = rl
            self.write_logit = wl
            self.retention_logit = ret
            self.max_forget = mf

        def read_normed(self, h, norm):
            return _ref_read_norm(h, self.read_logit, norm.weight, norm.variance_epsilon)

        def write(self, h, u):
            return _ref_write(h, u, self.write_logit, self.retention_logit, self.max_forget)

    class _DummyGDP:
        def __call__(self, pos, x):
            return x * 0.5

    class _DummyAttn:
        def __call__(self, x, normed_hidden_states=None):
            return x * 0.4

    class _DummyMLP:
        def __call__(self, x):
            return x * 0.25

    class _DummyMoE:
        def __init__(self, g, S, D):
            rl = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
            nw = torch.randn((D,), dtype=torch.bfloat16, device=DEV, generator=g)
            self.shortcut_wide_residual = _Conn(rl, rl.clone(), rl.clone())
            self.shortcut_norm = _Norm(nw, 1e-5)

        def __call__(self, x, s1, s2):
            return x * 0.2, s1 * 0.1

    class _DummyLayer:
        def __init__(self, g, S, D, attn, mlp, with_ffn=True):
            rl = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
            wl = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
            ret = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
            nw = torch.randn((D,), dtype=torch.bfloat16, device=DEV, generator=g)
            self.attention_wide_residual = _Conn(rl, wl, ret)
            self.input_layernorm = _Norm(nw, 1e-5)
            self.self_attn = attn
            self.mlp = mlp
            if with_ffn:
                rl2 = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
                wl2 = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
                ret2 = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
                nw2 = torch.randn((D,), dtype=torch.bfloat16, device=DEV, generator=g)
                self.ffn_wide_residual = _Conn(rl2, wl2, ret2)
                self.post_attention_layernorm = _Norm(nw2, 1e-5)
            else:
                self.ffn_wide_residual = None
                self.post_attention_layernorm = None

    S, D = 3, 256
    g = torch.Generator(device=DEV).manual_seed(505)
    layers = [
        _DummyLayer(g, S, D, _DummyGDP(), _DummyMLP()),
        _DummyLayer(g, S, D, _DummyAttn(), None, with_ffn=False),
        _DummyLayer(g, S, D, _DummyGDP(), _DummyMoE(g, S, D)),
        _DummyLayer(g, S, D, _DummyAttn(), _DummyMLP()),
    ]
    ro_rl = torch.randn((S,), dtype=torch.float32, device=DEV, generator=g)
    ro_nw = torch.randn((D,), dtype=torch.bfloat16, device=DEV, generator=g)

    class _DummyModel:
        def __init__(self):
            self.start_layer = 0
            self.end_layer = len(layers)
            self.layers = layers
            self.num_residual_streams = S
            self.residual_in_fp32 = False
            self.wide_residual_readout = _Conn(ro_rl, ro_rl.clone(), ro_rl.clone())
            self.norm = _Norm(ro_nw, 1e-5)

        def embed_input_ids(self, ids):
            return ids

    model = _DummyModel()
    pp = types.SimpleNamespace(is_first_rank=True, is_last_rank=True)
    wrapped = ml5_ops._wrap_model_forward(
        _DummyGDP, _DummyMoE, lambda: pp, lambda d: d
    )

    def ref_fwd(pos, h):
        rs = h.repeat(1, S)
        for layer in layers:
            normed = layer.attention_wide_residual.read_normed(rs, layer.input_layernorm)
            shortcut = None
            if isinstance(layer.mlp, _DummyMoE):
                shortcut = layer.mlp.shortcut_wide_residual.read_normed(
                    rs, layer.mlp.shortcut_norm
                )
            if isinstance(layer.self_attn, _DummyGDP):
                u = layer.self_attn(pos, normed)
            else:
                u = layer.self_attn(normed, normed_hidden_states=normed)
            rs = layer.attention_wide_residual.write(rs, u)
            if layer.mlp is None:
                continue
            fi = layer.ffn_wide_residual.read_normed(rs, layer.post_attention_layernorm)
            if isinstance(layer.mlp, _DummyMoE):
                r, s = layer.mlp(fi, shortcut, shortcut)
                u2 = r + s
            else:
                u2 = layer.mlp(fi)
            rs = layer.ffn_wide_residual.write(rs, u2)
        return model.wide_residual_readout.read_normed(rs, model.norm)

    g_in = torch.Generator(device=DEV).manual_seed(506)
    for T in (1, 12, 256):
        pos = torch.arange(T, device=DEV)
        h = torch.randn((T, D), dtype=torch.bfloat16, device=DEV, generator=g_in)
        got = wrapped(model, None, pos, inputs_embeds=h)
        want = ref_fwd(pos, h)
        torch.testing.assert_close(got, want, atol=5e-2, rtol=5e-2)

    torch._dynamo.reset()

    def fn(pos, h):
        return wrapped(model, None, pos, inputs_embeds=h)

    cf = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=True)
    for T in (1, 12, 256):
        pos = torch.arange(T, device=DEV)
        h = torch.randn((T, D), dtype=torch.bfloat16, device=DEV, generator=g_in)
        torch.testing.assert_close(cf(pos, h), fn(pos, h), atol=0, rtol=0)
    torch._dynamo.reset()
