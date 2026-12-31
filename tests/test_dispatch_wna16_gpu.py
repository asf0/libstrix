# SPDX-License-Identifier: GPL-3.0-only
"""The C++ W8A16 / W4A16 linears (csrc/dispatch/linear_wna16.cpp) with the
real kernels, against the frozen Python (tests/legacy/linear.py) on a gfx1151.

- bitwise: legacy `_apply_impl` / `_w4_apply_impl` and torch.ops.strix.linear_*
  on the same tensors give equal outputs (torch.equal), over a sub-grid of the
  choice grid in tests/test_dispatch_wna16.py (every kernel, every copy);
- compile: torch.compile(fullgraph=True, dynamic=True) equals eager bit for
  bit, with no recompile across M;
- CUDA graphs: capture and replay at M = 1, 4, 8, 16 (plus the stream and WMMA
  row counts) equals eager;
- the W8A8 scale cache: repeated compiled calls hit it (one miss per weight).

Run: python -m pytest tests/test_dispatch_wna16_gpu.py -q  (inside the image,
one GPU job at a time, MODELS not needed).
"""

import itertools

import pytest
import torch

import legacy
import strix

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

OPS = torch.ops.strix
BF16, FP16 = torch.bfloat16, torch.float16
ENV_VARS = ("STRIX_DISABLE", "STRIX_ENABLE", "STRIX_W8A16_STREAM_MIN")


def _sync_w8_stream(L):
    """Post-freeze update: w8a16_stream is default-on (disable with
    STRIX_DISABLE=w8a16_stream) and caps at 32 rows instead of 64."""
    L.W8_STREAM_MAX_ROWS = 32
    on = not L.disabled("w8a16_stream")
    if on:
        try:
            torch.ops.strix.w8a16_stream_gemm  # noqa: B018
        except (AttributeError, RuntimeError):
            on = False
    L._W8_STREAM["on"] = on
    return L


def set_env(monkeypatch, env):
    for v in ENV_VARS:
        monkeypatch.delenv(v, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    OPS.dispatch_init("linear")
    return _sync_w8_stream(legacy.load("linear", fresh=True))


@pytest.fixture
def clean_env(monkeypatch):
    yield lambda env=None: set_env(monkeypatch, env)
    monkeypatch.undo()
    OPS.dispatch_init("linear")
    legacy.load("linear", fresh=True)


def _pack4(w_u4):
    from strix_vllm.linear import pack_skinny_int4

    return pack_skinny_int4(w_u4)


def w8_weights(n, k, group, sdtype=BF16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_i32 = torch.randint(0, 256, (n, k), device="cuda", dtype=torch.int32, generator=g)
    w_q = OPS.pack_w8_rows(w_i32)
    shape = (n,) if group == 0 else (n, k // group)
    s = (torch.rand(shape, device="cuda", generator=g) * 0.01 + 1e-4).to(sdtype)
    return w_q, s


def w4_weights(n, k, group, sdtype=BF16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_u4 = torch.randint(0, 16, (n, k), device="cuda", dtype=torch.int32, generator=g)
    s = (torch.rand(n, k // group, device="cuda", generator=g) * 0.05 + 0.01).to(sdtype)
    return _pack4(w_u4), s


def act(m, k, dtype=BF16, layout="c", seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if layout == "c":
        return torch.randn(m, k, device="cuda", generator=g).to(dtype)
    if layout == "col1":  # misaligned column slice
        return torch.randn(m, k + 1, device="cuda", generator=g).to(dtype)[:, 1:]
    if layout == "col8":  # strided rows, aligned
        return torch.randn(m, k + 8, device="cuda", generator=g).to(dtype)[:, :k]
    raise AssertionError(layout)


def bias_of(n, dtype=BF16):
    return torch.randn(n, device="cuda", dtype=dtype)


# --------------------------------------------------------------------- bitwise

W8_ENVS = [
    {"STRIX_ENABLE": "w8a16_w8a8"},
    {"STRIX_ENABLE": "w8a16_w8a8", "STRIX_DISABLE": "w8a16_stream"},
    {"STRIX_ENABLE": "w8a16_w8a8", "STRIX_W8A16_STREAM_MIN": "4"},
]
W8_MS = [1, 3, 5, 6, 8, 9, 16, 32, 33, 64, 65, 200, 2048]


@pytest.mark.parametrize("env", W8_ENVS, ids=["w8a8", "no_stream", "stream_min4"])
@pytest.mark.parametrize("n,k", [(256, 1024), (5120, 2048), (640, 1152)])
def test_w8a16_bitwise(clean_env, env, n, k):
    L = clean_env(env)
    for group, m, layout, with_bias in itertools.product(
        [0, 32, 128], W8_MS, ["c", "col1", "col8"], [False, True]
    ):
        if layout != "c" and m > 16:
            continue
        w_q, s = w8_weights(n, k, group)
        x = act(m, k, layout=layout)
        b = bias_of(n) if with_bias else None
        want = L._apply_impl(x, w_q, s, b, 40, group)
        got = OPS.linear_w8a16(x, w_q, s, b, 40, group)
        assert got.shape == want.shape and got.dtype == want.dtype
        assert torch.equal(got, want), (group, m, layout, with_bias)


W4_MS = [1, 2, 3, 5, 6, 8, 9, 14, 15, 33, 64, 65, 128, 129, 600, 1024, 2048]


@pytest.mark.parametrize("env", [None, {"STRIX_DISABLE": "w4a16_stream"}],
                         ids=["default", "no_stream"])
@pytest.mark.parametrize("n,k", [(2048, 2048), (5120, 5120), (640, 1152)])
def test_w4a16_bitwise(clean_env, env, n, k):
    L = clean_env(env)
    for group, m, (xdtype, sdtype), layout, with_bias in itertools.product(
        [32, 128], W4_MS, [(BF16, BF16), (FP16, FP16), (BF16, FP16)], ["c", "col1"], [False, True]
    ):
        if k % group or (layout != "c" and m > 16):
            continue
        w_q, s = w4_weights(n, k, group, sdtype)
        x = act(m, k, xdtype, layout)
        b = bias_of(n, xdtype) if with_bias else None
        case = (group, m, xdtype, sdtype, layout, with_bias)
        # Scales that differ from the activation dtype leave the skinny / stream
        # ops (rows <= 5: vLLM's wvSplitK_int4_g, whatever it does with them):
        # both sides must then do the same, error or output.
        try:
            want = L._w4_apply_impl(x, w_q, s, b, 40, group)
        except RuntimeError:
            with pytest.raises(RuntimeError):
                OPS.linear_w4a16(x, w_q, s, b, 40, group)
            continue
        got = OPS.linear_w4a16(x, w_q, s, b, 40, group)
        assert got.shape == want.shape and got.dtype == want.dtype
        assert torch.equal(got, want), case


def test_scale_prep_is_the_legacy_one():
    L = legacy.load("linear")
    for n, k, group, groups in [(256, 1024, 128, (128,)), (256, 1024, 0, (128,)),
                                (512, 2048, 32, (128, 32)), (512, 2048, 128, (128, 32))]:
        w_q = torch.empty(n, k, dtype=torch.uint8, device="cuda")
        shape = (n,) if group == 0 else (n, k // group)
        s = torch.rand(shape, device="cuda").to(BF16)
        want = L._w8a8_scales(w_q, s, group, k, groups)
        got = OPS.w8a8_scales(w_q, s, group, k, list(groups))
        assert torch.equal(got, want) and got.stride() == want.stride()


# ------------------------------------------------------------ the layer classes


class W8Stack(torch.nn.Module):
    """Three W8A16 linears like three layers of a model: the parameters are
    Parameters (what the compiled graph is handed) and apply is the op."""

    def __init__(self, n, k, group, w4=False):
        super().__init__()
        self.group, self.w4 = group, w4
        mk = w4_weights if w4 else w8_weights
        self.w = torch.nn.ParameterList()
        self.s = torch.nn.ParameterList()
        for seed in range(3):
            w, s = mk(n, k, group, seed=seed)
            self.w.append(torch.nn.Parameter(w, requires_grad=False))
            self.s.append(torch.nn.Parameter(s, requires_grad=False))

    def forward(self, x):
        op = OPS.linear_w4a16 if self.w4 else OPS.linear_w8a16
        for w, s in zip(self.w, self.s):
            x = op(x, w, s, None, 40, self.group)
        return x


def stack_inputs(m, k):
    return act(m, k)


@pytest.mark.parametrize("w4", [False, True], ids=["w8a16", "w4a16"])
@pytest.mark.parametrize("group", [128, 32])
def test_compile_equals_eager_no_recompile(w4, group):
    n = k = 2048
    stack = W8Stack(n, k, group, w4=w4)
    torch._dynamo.reset()
    compiled = torch.compile(stack, fullgraph=True, dynamic=True)
    ms = [1, 4, 8, 16, 33, 70, 130] if w4 else [1, 4, 8, 16, 33, 70]
    first = stack_inputs(ms[0], k)
    torch._dynamo.decorators.mark_unbacked(first, 0)  # M = 1 must not specialize
    assert torch.equal(compiled(first), stack(first))
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in ms[1:]:
            x = stack_inputs(m, k)
            torch._dynamo.decorators.mark_unbacked(x, 0)
            assert torch.equal(compiled(x), stack(x)), m
    torch._dynamo.reset()


@pytest.mark.parametrize("w4", [False, True], ids=["w8a16", "w4a16"])
def test_scale_cache_hits_on_repeated_compiled_calls(clean_env, w4):
    # W8A16 (under STRIX_ENABLE=w8a16_w8a8): 40 rows (past kW8StreamMaxRows=32)
    # take the W8A8 WMMA op, W4A16: 100 rows the W4A8 op; both read the cached
    # fp32 scales.
    clean_env(None if w4 else {"STRIX_ENABLE": "w8a16_w8a8"})
    n = k = 2048
    group, m = 128, (100 if w4 else 40)
    stack = W8Stack(n, k, group, w4=w4)
    OPS.w8a8_scales_cache(True)
    torch._dynamo.reset()
    compiled = torch.compile(stack, fullgraph=True, dynamic=True)
    x = stack_inputs(m, k)
    want = stack(x)
    hits0, misses0, entries0 = OPS.w8a8_scales_cache(False)
    assert (misses0, entries0) == (3, 3) and hits0 == 0, "eager built one entry per weight"
    for _ in range(4):
        assert torch.equal(compiled(x), want)
    hits, misses, entries = OPS.w8a8_scales_cache(False)
    assert misses == 3 and entries == 3, "a compiled call rebuilt the scales"
    assert hits >= 4 * 3, f"compiled calls did not hit the cache (hits {hits})"
    OPS.w8a8_scales_cache(True)
    torch._dynamo.reset()


# ----------------------------------------------------------------- CUDA graphs


def capture(fn, x_static):
    """Graph of fn(x_static) after a warmup on a side stream; returns (graph, out)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn(x_static)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn(x_static)
    return g, out


@pytest.mark.parametrize("w4", [False, True], ids=["w8a16", "w4a16"])
@pytest.mark.parametrize("group", [128, 32])
@pytest.mark.parametrize("m", [1, 4, 8, 16, 40, 100])
def test_cuda_graph_replay_equals_eager(clean_env, w4, group, m):
    clean_env()
    n = k = 2048
    w, s = (w4_weights if w4 else w8_weights)(n, k, group)
    b = bias_of(n)
    op = OPS.linear_w4a16 if w4 else OPS.linear_w8a16
    static = act(m, k)

    def fn(x):
        return op(x, w, s, b, 40, group)

    graph, out = capture(fn, static)
    for seed in (5, 6):
        static.copy_(act(m, k, seed=seed))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, fn(static)), (w4, group, m, seed)
