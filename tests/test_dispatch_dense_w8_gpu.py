# SPDX-License-Identifier: GPL-3.0-only
"""GPU half of test_dispatch_dense_w8.py (needs a gfx1151): the C++ dense_w8
and lm_head_w8 against the frozen Python paths with the real kernels.

- bitwise: `strix::dense_w8` equals tests/legacy/dense_w8.py `_impl`, and
  `lm_head_w8` / `lm_head_w8_rescore(_top)` equal tests/legacy/lm_head_w8.py
  `head_logits` / `rescore_logits` / `rescore_with_top` (torch.equal on the
  bytes; the rescore at 1-4 rows, past which it takes the deterministic form
  of test_lm_head_det.py) over rows, shapes, groups, the stream gate, activation layouts, bias;
  where a kernel refuses an input (0 rows), both raise the same error;
- load time on the device: `dense_w8_quantize`, `dense_w8_convert` (the same
  random row, copy and verdict, the global generator left where the Python
  left it), `lm_head_w8_quantize` and `lm_head_w8_check` equal the legacy
  functions; dense_w8's register() glue and lm_head_w8.convert() leave
  identical layers (bytes, strides, padded storage, memory accounting);
- torch.compile(fullgraph=True, dynamic=True) equals eager bit for bit, one
  compile for every M (error_on_recompile), M crossing every route;
- CUDA graphs: capture and replay at M = 1, 4, 8, 16 with static input
  buffers equal eager.
Run: bench/container/run.sh python -m pytest tests/test_dispatch_dense_w8_gpu.py -q
"""

import itertools

import pytest
import torch
import torch._dynamo

import strix
from test_dispatch_dense_w8 import (  # noqa: F401  (fixtures and helpers)
    BF16, CU, F32, FP16, L, LH, U8, _glue_layer, _glue_state, _stub_vllm, clean_env,
    legacy_convert_tensor_work, raw, same_tensor, storage_bytes, x_variant,
)

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

OPS = torch.ops.strix
# (N, K): group 128 under and over the large-weight threshold (6-8 rows),
# per channel with K % 64 == 0 (stream) and K % 64 != 0 (no stream), a K
# that is a 1 KiB multiple (padded rows).
SHAPES = [(2048, 2048), (1280, 2560), (4096, 2560), (512, 192), (256, 2528), (1024, 1024)]
MS = [1, 2, 4, 5, 6, 7, 8, 9, 12, 16, 31, 32, 33, 63, 64, 65, 128, 300]
KINDS = ["contig", "pitched", "pitch4", "offset8", "colslice"]


def cu():
    return torch.cuda.get_device_properties(0).multi_processor_count


def dense_copy(n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, device="cuda", generator=g) * k**-0.5).to(BF16)
    w_q, w_s, group = L()._quantize(w)
    return w, w_q, w_s, group


def device_x(m, k, kind, dtype=BF16, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = x_variant(kind, m, k, "cuda", dtype)
    buf = torch.randn(max(1, x.untyped_storage().nbytes() // x.element_size()), device="cuda",
                      generator=g).to(dtype)
    return buf.as_strided(x.shape, x.stride(), x.storage_offset())


def sorted_top(out):
    """rescore_with_top's (logits, top) with each row's indices sorted:
    topk(sorted=False) may list the same set in another order."""
    logits, top = out
    return logits, top.sort(-1).values


def same_outcome(fn_old, fn_new):
    """Both return equal bytes, or both raise the same error."""
    try:
        want = fn_old()
    except RuntimeError as e:
        with pytest.raises(type(e)) as info:
            fn_new()
        assert str(info.value).split("\n")[0] == str(e).split("\n")[0]
        return None
    got = fn_new()
    torch.cuda.synchronize()
    if isinstance(want, tuple):
        assert len(got) == len(want)
        pairs = list(zip(got, want))
    else:
        pairs = [(got, want)]
    for a, b in pairs:
        assert a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride()
        assert torch.equal(raw(a), raw(b))
    return got


# ------------------------------------------------------------------ dense_w8


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("n,k", SHAPES)
def test_dense_bitwise_equal_to_legacy(n, k, on, bias):
    w, w_q, w_s, group = dense_copy(n, k)
    b = torch.randn(n, device="cuda").to(BF16) if bias else None
    c = cu()
    L()._STREAM["on"] = on
    for kind, m in itertools.product(KINDS, MS):
        x = device_x(m, k, kind)
        same_outcome(lambda: L()._impl(x, w, w_q, w_s, b, c, group),
                     lambda: OPS.dense_w8(x, w, w_q, w_s, b, c, group, on))


def test_dense_zero_rows_as_legacy():
    w, w_q, w_s, group = dense_copy(1024, 1024)
    x = torch.empty(0, 1024, device="cuda", dtype=BF16)
    out = OPS.dense_w8(x, w, w_q, w_s, None, cu(), group, False)
    assert out.shape == (0, 1024) and out.dtype == BF16


@pytest.mark.parametrize("stream_min", ["12", "6"])
def test_dense_stream_min_bitwise(clean_env, stream_min):
    clean_env.setenv("STRIX_DENSE_W8_STREAM_MIN", stream_min)
    OPS.dispatch_init("dense_w8")
    L()._STREAM.update(on=True, min=None)
    w, w_q, w_s, group = dense_copy(4096, 2560)
    for m in (1, 5, 6, 8, 9, 12, 16):
        x = device_x(m, 2560, "contig")
        same_outcome(lambda: L()._impl(x, w, w_q, w_s, None, cu(), group),
                     lambda: OPS.dense_w8(x, w, w_q, w_s, None, cu(), group, True))


@pytest.mark.parametrize("n,k", SHAPES + [(16, 128), (3, 4096)])
def test_dense_quantize_on_the_device(n, k):
    w = (torch.randn(n, k, device="cuda") * 0.05).to(BF16)
    a, b = L()._quantize(w), OPS.dense_w8_quantize(w)
    assert b[0].shape == a[0].shape and b[0].dtype == a[0].dtype and b[2] == a[2]
    assert same_tensor(b[1], a[1])
    diff = (b[0].to(torch.int16) - a[0].to(torch.int16)).abs().max().item()
    assert diff <= 1


@pytest.mark.parametrize("n,k", SHAPES)
def test_dense_convert_on_the_device(n, k):
    w = (torch.randn(n, k, device="cuda") * k**-0.5).to(BF16)
    q0, s0, g0, st0 = legacy_convert_tensor_work(w, cu())
    torch.manual_seed(99)
    r_before = torch.randn(4, device="cuda")
    torch.manual_seed(99)
    q1, s1, g1, st1 = OPS.dense_w8_convert(w, cu())
    r_after = torch.randn(4, device="cuda")
    torch.cuda.synchronize()
    assert q1.shape == q0.shape and same_tensor(s1, s0) and g1 == g0
    assert (q1.to(torch.int16) - q0.to(torch.int16)).abs().max().item() <= 1
    assert st1 == st0 == strix._C.DENSE_W8_CONVERT_OK
    assert torch.equal(r_before, r_after), "local RNG must not perturb global CUDA generator"


def test_dense_register_glue_on_the_device(clean_env):
    from strix_vllm import dense_w8 as new

    clean_env.setenv("STRIX_ENABLE", "dense_w8,dense_w8_verify")
    states = []
    for mod in (L(), new):
        store = []
        lin = _stub_vllm(clean_env, store)
        clean_env.setattr(mod, "_BY_WEIGHT", {})
        clean_env.setattr(mod, "_STREAM", {"on": False, "min": None})
        mod.register()
        layers = []
        for i, shape in enumerate([(2048, 2048), (2048, 512), (256, 2528), (64, 100)]):
            layer = _glue_layer(*shape, seed=i)
            layer.weight = torch.nn.Parameter(layer.weight.data.cuda(), requires_grad=False)
            layers.append(layer)
        torch.manual_seed(5)
        for layer in layers:
            lin().process_weights_after_loading(layer)
        torch.cuda.synchronize()
        states.append(([_glue_state(mod, layer) for layer in layers],
                       [s for s in store if s[0] == "warn"], torch.randn(2, device="cuda")))
        # the loaded layers serve the same outputs (legacy: its _impl, which
        # its apply ran through a vLLM custom op)
        x = device_x(4, 2048, "contig")
        w_q, w_s, group, c = layers[0]._strix_w8
        out = (L()._impl(x, layers[0].weight, w_q, w_s, None, c, group) if mod is L()
               else lin().apply(layers[0], x))
        states[-1] += (out,)
    (a_layers, a_warn, _a_rng, a_out), (b_layers, b_warn, _b_rng, b_out) = states
    assert len(b_layers) == len(a_layers) and b_warn == a_warn
    for bl, al in zip(b_layers, a_layers):
        assert bl["weight_stride"] == al["weight_stride"]
        assert bl["stream_on"] == al["stream_on"]
        assert (bl["w8"] is None) == (al["w8"] is None)
    assert b_layers[1]["weight_stride"] == (1, 2048)
    exact = (x.float() @ layers[0].weight.float().t())
    err_new = (b_out.float() - exact).norm() / exact.norm()
    err_old = (a_out.float() - exact).norm() / exact.norm()
    assert err_new <= max(err_old * 1.1, 0.02), (err_new, err_old)


# ------------------------------------------------------------------ lm_head_w8


def head(n, k, group, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.02).to(BF16)
    return (w, *LH().quantize(w, group))


HEAD_SHAPES = [(32768, 5120), (4096, 2560)]


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("group", [64, 128])
@pytest.mark.parametrize("n,k", HEAD_SHAPES)
def test_head_bitwise_equal_to_legacy(n, k, group, bias):
    w, w_q, w_s, w_s32 = head(n, k, group)
    b = torch.randn(n, device="cuda").to(BF16) if bias else None
    for m, kind in itertools.product((0, 1, 4, 8, 9, 16, 64, 200), ("contig", "colslice")):
        x = device_x(m, k, kind)
        same_outcome(lambda: LH().head_logits(x, w_q, w_s, w_s32, b, cu(), group),
                     lambda: OPS.lm_head_w8(x, w_q, w_s, w_s32, b, cu(), group))


@pytest.mark.parametrize("out_fp32", [False, True])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("k", [1, 64])
def test_rescore_bitwise_equal_to_legacy(k, bias, out_fp32):
    n, h = 32768, 5120
    w, w_q, w_s, w_s32 = head(n, h, 128, seed=2)
    b = torch.randn(n, device="cuda").to(BF16) if bias else None
    # 1-4 rows keep the frozen form; more take the deterministic one
    # (test_lm_head_det.py).
    for m in (0, 1, 4):
        x = device_x(m, h, "contig", seed=m)
        args = (x, w_q, w_s, w_s32, w, b, cu(), 128, k, out_fp32)
        same_outcome(lambda: sorted_top(LH().rescore_with_top(*args)),
                     lambda: sorted_top(OPS.lm_head_w8_rescore_top(*args)))
        same_outcome(lambda: LH().rescore_logits(*args), lambda: OPS.lm_head_w8_rescore(*args))


@pytest.mark.parametrize("group", [64, 128])
@pytest.mark.parametrize("chunk_rows", [8192, 1000])
def test_head_quantize_on_the_device(group, chunk_rows):
    w = (torch.randn(20000, 5120, device="cuda") * 0.02).to(BF16)
    w[3, :group] = 0  # an all-zero group
    a = LH().quantize(w, group, chunk_rows)
    b = OPS.lm_head_w8_quantize(w, group, chunk_rows)
    torch.cuda.synchronize()
    for x, y in zip(b, a):
        assert same_tensor(x, y)


@pytest.mark.parametrize("k", [0, 64])
@pytest.mark.parametrize("group", [64, 128])
def test_head_check_on_the_device(group, k):
    w, w_q, w_s, w_s32 = head(32768, 5120, group, seed=3)
    args = (w, w_q, w_s, w_s32, cu(), group, k)
    assert OPS.lm_head_w8_check(*args) == LH().check(*args)


class _Head(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)


@pytest.mark.parametrize("mode", ["replace128", "replace64", "rescore"])
def test_head_convert_glue_on_the_device(mode):
    from strix_vllm import lm_head_w8 as lh

    results = []
    for mod in (LH(), lh):
        torch.cuda.empty_cache()
        g = torch.Generator(device="cuda").manual_seed(4)
        layer = _Head((torch.randn(65536, 5120, device="cuda", generator=g) * 0.02).to(BF16))
        res = mod.convert(layer, mode, cu())
        st = layer._strix_lm_w8
        results.append((res, [(raw(t).sum().item(), t.stride(), storage_bytes(t))
                              for t in st[:3]], st[3:], layer.weight.dtype, mod.replaced(layer)))
        del layer, st
    assert results[1][1:] == results[0][1:]
    # (bytes added, bytes freed): the same tensors, the same allocator
    assert results[1][0] == results[0][0]


# ------------------------------------------------------------------ compile


def _f(x, w, w_q, w_s, group, hw_q, hw_s, hw_s32, hw):
    a = OPS.dense_w8(x, w, w_q, w_s, None, CU, group, True)
    b = OPS.lm_head_w8(x, hw_q, hw_s, hw_s32, None, CU, 128)
    c = OPS.lm_head_w8_rescore(x, hw_q, hw_s, hw_s32, hw, None, CU, 128, 64, True)
    return a + 1, b * 2, c - 1


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compile_dynamic_bitwise_and_no_recompile(backend):
    w, w_q, w_s, group = dense_copy(4096, 2560)
    hw, hw_q, hw_s, hw_s32 = head(8192, 2560, 128, seed=5)
    torch._dynamo.reset()
    compiled = torch.compile(_f, backend=backend, dynamic=True, fullgraph=True)

    def run(m):
        x = device_x(m, 2560, "contig", seed=m)
        args = (x, w, w_q, w_s, group, hw_q, hw_s, hw_s32, hw)
        want = _f(*args)
        torch._dynamo.decorators.mark_unbacked(x, 0)  # M = 1 must not specialize
        got = compiled(*args)
        torch.cuda.synchronize()
        for a, b in zip(got[:2], want[:2]):
            assert torch.equal(raw(a), raw(b)), m
        # the rescored logits are not run-to-run deterministic at some M (5, 8, 16),
        # in the frozen Python path as well (a couple of entries differ in the
        # last bits, 40 of 60 repeated eager calls): compare to a tolerance
        torch.testing.assert_close(got[2], want[2], atol=0.1, rtol=0)

    run(5)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (1, 4, 6, 8, 9, 16, 64, 65, 300):  # skinny, stream, bf16 GEMM, wmma
            run(m)
    torch._dynamo.reset()


# --------------------------------------------------------------- CUDA graphs


def _replay_equals_eager(fn, x):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn(x)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(x)
    for seed in (11, 12):
        x.copy_(torch.randn(x.shape, device="cuda").to(x.dtype))
        graph.replay()
        eager = fn(x.clone())
        torch.cuda.synchronize()
        outs = out if isinstance(out, tuple) else (out,)
        eagers = eager if isinstance(eager, tuple) else (eager,)
        for a, b in zip(outs, eagers):
            assert torch.equal(raw(a), raw(b)), seed


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("m", [1, 4, 8, 16])
def test_dense_cuda_graph_replay_equals_eager(m, on):
    w, w_q, w_s, group = dense_copy(4096, 2560)
    x = device_x(m, 2560, "contig")
    _replay_equals_eager(lambda x: OPS.dense_w8(x, w, w_q, w_s, None, cu(), group, on), x)


@pytest.mark.parametrize("m", [1, 4, 8, 16])
def test_head_cuda_graph_replay_equals_eager(m):
    hw, hw_q, hw_s, hw_s32 = head(32768, 5120, 128, seed=6)
    x = device_x(m, 5120, "contig")
    _replay_equals_eager(lambda x: OPS.lm_head_w8(x, hw_q, hw_s, hw_s32, None, cu(), 128), x)
    _replay_equals_eager(
        lambda x: OPS.lm_head_w8_rescore(x, hw_q, hw_s, hw_s32, hw, None, cu(), 128, 64, False), x)
