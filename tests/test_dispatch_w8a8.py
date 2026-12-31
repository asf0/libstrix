# SPDX-License-Identifier: GPL-3.0-only
"""The W8A8 int8 linear in C++ (csrc/dispatch/linear_w8a8.cpp) against the
frozen Python it replaces (tests/legacy/int8.py). CPU only.

- choice parity on meta tensors: `linear_w8a8_choose` names the kernel and
  config the legacy `_apply_impl` calls (recorded by tests/legacy/recorder.py)
  over M, K, activation layouts (strides, alignment), scale copies, bias;
- full-call parity on CPU tensors: the kernels replaced at the dispatcher by
  the recorder (as tests/test_strix_api.py), every kernel call compared by
  schema name, shape, strides, dtype, storage offset, input-or-new and bytes;
- `w8a8_row_bounds`, `w8a8_pad_rows` and `w8a8_prep` against the legacy
  constants, `_pad_rows` and the legacy `process_weights_after_loading` (the
  vLLM base class stubbed), weight bytes, strides and padded storage size
  included;
- the Meta kernel under FakeTensorMode with a symbolic M and in
  torch.compile(dynamic=True) without a recompile;
- hot-A/B overrides of the policy op and of the kernels reaching the C++ op
  (bench/model/hot_candidates/w8a8_decode_toggle.py).
The GPU tests (bitwise, compile, CUDA graphs) are in test_dispatch_w8a8_gpu.py.
"""

import itertools
import sys
import types
from pathlib import Path

import pytest
import torch
import torch._dynamo
from torch.nn.parameter import Parameter

import legacy
import strix
from test_meta_ops import Sym, _same
from test_strix_api import Describe, SnapList, deterministic_empty, flat, same_value  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model" / "hot_candidates"))
sys.path.insert(0, str(ROOT / "bench" / "model"))
from _override import Override  # noqa: E402

OPS = torch.ops.strix
BF16, FP16, F32, U8, I8 = torch.bfloat16, torch.float16, torch.float32, torch.uint8, torch.int8
KERNELS = ["w8a8_wmma_gemm", "w8a16_skinny_gemm", "w8a16_stream_gemm"]


def leg():
    return legacy.load("int8")


# ------------------------------------------------------------------- inputs

MS = sorted({*range(21), 24, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512,
             767, 768, 769, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 8192, 16384})
KS = [64, 128, 256, 384, 511, 512, 513, 640, 1024, 2048, 4096]
N = 96
CU = 40


def x_variant(kind, m, k, device, dtype=BF16):
    """x [m, k] in one of the layouts the routing looks at."""
    def empty(*shape):
        return torch.empty(*shape, dtype=dtype, device=device)

    if kind == "contig":
        return empty(m, k)
    if kind == "pitched":  # row pitch k + 8: unit stride, stride(0) % 8 == 0
        return empty(m, k + 8)[:, :k]
    if kind == "pitch4":  # stride(0) % 8 != 0
        return empty(m, k + 4)[:, :k]
    if kind == "offset1":  # 2 bytes into the buffer: data_ptr % 16 != 0
        return empty(m * k + 1).as_strided((m, k), (k, 1), 1)
    if kind == "offset8":  # 16 bytes in: aligned
        return empty(m * k + 8).as_strided((m, k), (k, 1), 8)
    if kind == "colslice":  # stride(1) == 2
        return empty(m, 2 * k)[:, ::2]
    if kind == "transposed":
        return empty(k, m).t()
    raise AssertionError(kind)


XKINDS = ["contig", "pitched", "pitch4", "offset1", "offset8", "colslice", "transposed"]


def scales16(kind, device, x_dtype=BF16):
    if kind == "none":
        return None
    if kind == "match":
        return torch.empty(N, dtype=x_dtype, device=device)
    # a copy in the other half dtype: the route needs the activation's dtype
    return torch.empty(N, dtype=FP16 if x_dtype == BF16 else BF16, device=device)


S16 = ["none", "match", "other"]


def weights(k, device):
    return (torch.empty(N, k, dtype=U8, device=device), torch.empty(N, dtype=F32, device=device))


# ------------------------------------------------------------ choice parity


def legacy_choice(x, w_q, w_s, bias, w_s16):
    with legacy.recording() as rec:
        leg()._apply_impl(x, w_q, w_s, bias, w_s16, CU)
    assert len(rec.calls) == 1, rec.ops
    c = rec.calls[0]
    return c.op, c.args.get("cfg", c.args.get("group_size", 0))


def test_choice_parity_over_the_grid():
    n = 0
    for k in KS:
        w_q, w_s = weights(k, "meta")
        bias = torch.empty(N, dtype=BF16, device="meta")
        for kind, s16_kind in itertools.product(XKINDS, S16):
            s16 = scales16(s16_kind, "meta")
            for m in MS:
                x = x_variant(kind, m, k, "meta")
                for b in (None, bias):
                    got = OPS.linear_w8a8_choose(x, w_q, w_s, b, s16, CU)
                    assert tuple(got) == legacy_choice(x, w_q, w_s, b, s16), (m, k, kind, s16_kind)
                    n += 1
    assert n > 10000


def test_choice_parity_fp16_activations():
    for k, kind, s16_kind in itertools.product([256, 512, 1024], XKINDS, S16):
        w_q, w_s = weights(k, "meta")
        s16 = scales16(s16_kind, "meta", FP16)
        for m in (1, 8, 9, 32, 33, 64, 65):
            x = x_variant(kind, m, k, "meta", FP16)
            got = tuple(OPS.linear_w8a8_choose(x, w_q, w_s, None, s16, CU))
            want = legacy_choice(x, w_q, w_s, None, s16)
            if want[0] == "w8a16_stream_gemm":
                # w8a16_stream_gemm is bf16-only; fp16 falls back to w8a8_wmma_gemm instead of crashing.
                assert got == ("w8a8_wmma_gemm", 0), (m, k, kind, s16_kind)
            else:
                assert got == want, (m, k, kind, s16_kind)


def test_choice_names_and_defaults():
    w_q, w_s = weights(1024, "meta")
    s16 = scales16("match", "meta")
    x = lambda m: x_variant("contig", m, 1024, "meta")  # noqa: E731
    assert tuple(OPS.linear_w8a8_choose(x(1), w_q, w_s, None, s16, CU)) == ("w8a16_skinny_gemm", 0)
    assert tuple(OPS.linear_w8a8_choose(x(9), w_q, w_s, None, s16, CU)) == ("w8a16_stream_gemm", -1)
    assert tuple(OPS.linear_w8a8_choose(x(33), w_q, w_s, None, s16, CU)) == ("w8a8_wmma_gemm", 0)
    # w_s16 and cu_count default to None and 0
    assert tuple(OPS.linear_w8a8_choose(x(1), w_q, w_s, None)) == ("w8a8_wmma_gemm", 0)
    short_k = weights(512, "meta")
    assert tuple(OPS.linear_w8a8_choose(x_variant("contig", 64, 512, "meta"), short_k[0],
                                        short_k[1], None, s16)) == ("w8a16_stream_gemm", -1)


def test_constants_and_aliases_match_legacy():
    L = leg()
    from strix_vllm import int8

    for name in ("_GROUP_K", "_STREAM_MAX_ROWS", "_SHORT_K", "_STREAM_MAX_ROWS_SHORT_K"):
        assert getattr(int8, name) == getattr(L, name), name
    assert strix._C.W8A8_SKINNY_MAX_ROWS == L._SKINNY_MAX_ROWS
    assert int8._apply_impl is OPS.linear_w8a8
    assert int8._pad_rows is OPS.w8a8_pad_rows
    assert not hasattr(int8, "_apply_fake")


def test_row_bounds_as_legacy():
    L = leg()
    for k in [*range(0, 9), 63, 64, 127, 128, 255, 256, 511, 512, 513, 514, 1024, 2048, 1 << 20]:
        stream = L._STREAM_MAX_ROWS_SHORT_K if k <= L._SHORT_K else L._STREAM_MAX_ROWS
        assert list(OPS.w8a8_row_bounds(k)) == [L._SKINNY_MAX_ROWS, stream], k


# -------------------------------------------------------------- full calls


def recorder(inputs):
    rec = legacy.recorder.Recorder()
    rec.calls = SnapList(Describe(inputs))
    return rec


def run_legacy(args):
    rec = recorder(args)
    with legacy.recording(rec):
        ret = leg()._apply_impl(*args)
    return list(rec.calls), ret


def run_new(args, fn=None):
    rec = recorder(args)
    ov = Override("strix", "CPU")
    for name in KERNELS:
        ov.replace(name, getattr(rec, name))
    try:
        ret = (fn or OPS.linear_w8a8)(*args)
    finally:
        ov.undo()
    return list(rec.calls), ret


def check_call(args):
    if args[0].shape[0] == 0:
        got_calls, got = run_new(args)
        assert got_calls == [] and got.shape == (0, args[1].shape[0]) and got.dtype == args[0].dtype
        return []
    want_calls, want = run_legacy(args)
    got_calls, got = run_new(args)
    assert [c[0] for c in got_calls] == [c[0] for c in want_calls], "kernel call sequence"
    for g, w in zip(got_calls, want_calls):
        if g[0] == "w8a16_stream_gemm" and args[0].data_ptr() % 16 != 0:
            gd, wd = dict(g[1]), dict(w[1])
            assert gd["x"][0] == "new" and gd["x"][2] == wd["x"][2]
            assert {k: v for k, v in gd.items() if k != "x"} == {k: v for k, v in wd.items() if k != "x"}
            continue
        assert g == w, f"arguments of {g[0]}"
    assert same_value(Describe(args), got, want), "return value"
    return [c[0] for c in want_calls]


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("s16_kind", S16)
def test_kernel_calls_equal_legacy(bias, s16_kind):
    seen = set()
    for k in (256, 512, 1024):
        w_q, w_s = weights(k, "cpu")
        s16 = scales16(s16_kind, "cpu")
        b = torch.randn(N).to(BF16) if bias else None
        for kind, m in itertools.product(XKINDS, (0, 1, 4, 8, 9, 16, 32, 33, 64, 65, 200)):
            x = x_variant(kind, m, k, "cpu")
            seen.update(check_call((x, w_q, w_s, b, s16, CU)))
    want = {"w8a8_wmma_gemm"} | ({"w8a16_skinny_gemm", "w8a16_stream_gemm"} if s16_kind == "match"
                                 else set())
    assert seen == want


def test_stream_keeps_x_when_aligned_and_repacks_otherwise():
    w_q, w_s = weights(1024, "cpu")
    s16 = scales16("match", "cpu")
    # Misaligned views (offset1, pitch4, colslice) are cloned to 16-byte alignment.
    for kind, same in [("contig", True), ("pitched", True), ("offset8", True), ("offset1", False),
                       ("pitch4", False), ("colslice", False)]:
        x = x_variant(kind, 16, 1024, "cpu")
        calls, _ = run_new((x, w_q, w_s, None, s16, CU))
        assert [c[0] for c in calls] == ["w8a16_stream_gemm"]
        got = dict(calls[0][1])["x"]
        assert (got[0] == "input") == same, kind


def test_call_defaults_and_keywords():
    w_q, w_s = weights(256, "cpu")
    x = x_variant("contig", 4, 256, "cpu")
    # w_s16 and cu_count may be left out
    assert [c[0] for c in run_new((x, w_q, w_s, None))[0]] == ["w8a8_wmma_gemm"]
    s16 = scales16("match", "cpu")
    calls, _ = run_new((x, w_q, w_s, s16), fn=lambda x, w, s, s16: OPS.linear_w8a8(
        x, w, s, bias=None, w_s16=s16, cu_count=CU))
    assert [c[0] for c in calls] == ["w8a16_skinny_gemm"]
    assert dict(calls[0][1])["CuCount"] == CU


# ------------------------------------------------------ pad rows and prep


def pad_cases(device):
    out = []
    for n, k in [(8, 1024), (8, 2048), (8, 4096), (8, 512), (8, 1000), (1, 1024), (0, 1024)]:
        out.append(torch.randint(0, 256, (n, k), dtype=U8, device=device))
    # a column slice (stride(0) != K), a padded view already, a non-uint8 dtype
    base = torch.randint(0, 256, (8, 2048), dtype=U8, device=device)
    out.append(base[:, :1024])
    out.append(torch.randint(0, 256, (8, 1152), dtype=U8, device=device)[:, :1024])
    out.append(torch.randint(-128, 128, (8, 1024), dtype=I8, device=device))
    return out


def storage_bytes(t):
    return t.untyped_storage().nbytes()


def raw(t):
    return t.detach().contiguous().reshape(-1).view(U8)


def same_tensor(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride()
            and a.storage_offset() == b.storage_offset() and storage_bytes(a) == storage_bytes(b)
            and torch.equal(raw(a), raw(b)))


def test_pad_rows_as_legacy():
    for w in pad_cases("cpu"):
        want, got = leg()._pad_rows(w), OPS.w8a8_pad_rows(w)
        assert (want is w) == same_view(got, w)  # legacy hands w back, the op an alias
        assert same_tensor(got, want)
        if want is not w:
            # a view of a fresh [N, K + 128] buffer
            assert got.stride() == (w.shape[1] + 128, 1) and storage_bytes(got) == w.shape[0] * (
                w.shape[1] + 128)
            assert not w.numel() or got.data_ptr() != w.data_ptr()
    # meta tensors answer with the same geometry
    for w in pad_cases("meta"):
        want, got = leg()._pad_rows(w), OPS.w8a8_pad_rows(w)
        assert (want is w) == same_view(got, w) and got.stride() == want.stride()
        assert storage_bytes(got) == storage_bytes(want)


def same_view(a, w):
    """a is a view of w with w's layout, not w itself: what an op below
    autograd hands back where the legacy code returned its input."""
    return (a is not w and a.shape == w.shape and a.stride() == w.stride()
            and a.storage_offset() == w.storage_offset()
            and a.untyped_storage().nbytes() == w.untyped_storage().nbytes()
            and (a.device.type == "meta" or a.data_ptr() == w.data_ptr()))


def test_pad_rows_rejects_non_matrices():
    with pytest.raises(ValueError, match="2-D"):
        OPS.w8a8_pad_rows(torch.zeros(4, dtype=U8))


# -- process_weights_after_loading with the vLLM base class stubbed


class _Parent:
    """TritonInt8LinearKernel stand-in: records what reaches it."""

    def __init__(self, *args, **kwargs):
        pass

    def process_weights_after_loading(self, layer):
        layer._parent_pwal = True

    def apply_weights(self, layer, x, bias=None):
        raise AssertionError("not under test")


@pytest.fixture
def vllm_stub(monkeypatch):
    for name, attrs in [
        ("vllm.config", {"get_current_vllm_config_or_none": lambda: None}),
        ("vllm.model_executor.kernels.linear.int8.triton",
         {"TritonInt8LinearKernel": _Parent}),
        # tests/legacy/int8.py (frozen at 0.2.0) imports the pre-#68505 name.
        ("vllm.model_executor.kernels.linear.scaled_mm.triton",
         {"TritonInt8ScaledMMLinearKernel": _Parent}),
        ("vllm.utils.platform_utils", {"num_compute_units": lambda: 40}),
    ]:
        mod = types.ModuleType(name)
        for attr, value in attrs.items():
            setattr(mod, attr, value)
        monkeypatch.setitem(sys.modules, name, mod)
    for var in ("STRIX_ENABLE", "STRIX_DISABLE"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def make_layer(n, k, dtype, scale_shape, params_dtype, stride_pad=0, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    base = torch.randint(0, 256, (n, k + stride_pad), generator=g, dtype=torch.int32).to(U8)
    base = base.to(device)
    if dtype == I8:
        base = base.view(I8)
    layer = torch.nn.Module()
    layer.weight = Parameter(base[:, :k] if stride_pad else base, requires_grad=False)
    layer.weight_scale = Parameter((torch.rand(*scale_shape, generator=g) * 0.01 + 1e-4).to(device),
                                   requires_grad=False)
    if params_dtype is not None:
        layer.params_dtype = params_dtype
    return layer


def kernel(module):
    cls = module._kernel_class()
    return cls(None, ["weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj"])


def desc(x):
    if x is None:
        return None
    return (type(x).__name__, x.requires_grad, x.dtype, tuple(x.shape), x.stride(),
            x.storage_offset(), storage_bytes(x), raw(x).tolist())


def layer_state(layer):
    return {"weight": desc(layer.weight), "scale": desc(layer.weight_scale),
            "has_s16": hasattr(layer, "_strix_w_s16"),
            "s16": desc(getattr(layer, "_strix_w_s16", None)),
            "parent": getattr(layer, "_parent_pwal", False)}


LAYERS = [(8, 128, 0), (8, 256, 0), (16, 1024, 0), (8, 2048, 0), (8, 1024, 128), (8, 192, 0),
          (8, 100, 0)]


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("dtype", [I8, U8])
@pytest.mark.parametrize("n,k,stride_pad", LAYERS)
@pytest.mark.parametrize("scale_kind", ["column", "flat"])
@pytest.mark.parametrize("params_dtype", [None, BF16, FP16, F32])
def test_prep_equals_process_weights_after_loading(vllm_stub, decode, dtype, n, k, stride_pad,
                                                   scale_kind, params_dtype):
    from strix_vllm import int8 as new

    vllm_stub.setenv("STRIX_ENABLE" if decode else "STRIX_DISABLE", "w8a8_decode")
    scale_shape = (n, 1) if scale_kind == "column" else (n,)
    old_layer = make_layer(n, k, dtype, scale_shape, params_dtype, stride_pad)
    new_layer = make_layer(n, k, dtype, scale_shape, params_dtype, stride_pad)
    old_weight, new_weight = old_layer.weight, new_layer.weight
    old, nw = kernel(leg()), kernel(new)
    old.process_weights_after_loading(old_layer)
    nw.process_weights_after_loading(new_layer)
    assert layer_state(new_layer) == layer_state(old_layer)
    assert (nw._strix, nw._decode_on, nw._cu_count) == (old._strix, old._decode_on, old._cu_count)
    # the same Parameter objects survive where the legacy code kept them
    assert (new_layer.weight is new_weight) == (old_layer.weight is old_weight)
    if k % 128:
        assert new_layer._parent_pwal and not nw._strix
        return
    # the flip is in place: the input's storage holds the new bytes
    assert torch.equal(raw(new_weight.data), raw(old_weight.data))
    if decode:
        assert new_layer._strix_w_s16.dtype == (FP16 if params_dtype == FP16 else BF16)
        assert nw._cu_count == 40
        if k % 1024 == 0 and not stride_pad:
            assert new_layer.weight.stride() == (k + 128, 1)
    else:
        assert new_layer._strix_w_s16 is None
        assert dtype == I8 or new_layer.weight is new_weight


def test_prep_op_directly_and_in_place():
    w = torch.randint(-128, 128, (4, 1024), dtype=I8)
    want = (w.to(torch.int16) + 128).to(U8)
    s = torch.rand(4, 1)
    w_q, scales, s16 = OPS.w8a8_prep(w, s, False, BF16)
    assert s16 is None and w_q.dtype == U8 and torch.equal(w_q, want)
    assert w_q.untyped_storage().data_ptr() == w.untyped_storage().data_ptr()  # shared
    assert scales.dtype == F32 and scales.shape == (4,) and scales.is_contiguous()
    w2 = torch.randint(0, 256, (4, 1024), dtype=U8)
    w_q2, _, s16_2 = OPS.w8a8_prep(w2, s.reshape(-1), True, torch.float32)
    assert w_q2.stride() == (1152, 1) and torch.equal(w_q2, w2) and s16_2.dtype == BF16
    # a uint8 weight is taken as it is: no second flip
    w3 = w_q.clone()
    w_q3, _, _ = OPS.w8a8_prep(w3, s, False, BF16)
    assert torch.equal(w_q3, w3) and torch.equal(w_q3, want)


@pytest.mark.parametrize("dtype", [I8, U8])
@pytest.mark.parametrize("k", [1024, 1000, 960])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("scale", ["n1", "n", "bf16"])
def test_prep_and_pad_schemas_declare_their_aliases(dtype, k, decode, scale):
    """Every branch of w8a8_prep and w8a8_pad_rows under SchemaCheckMode:
    an output that shares storage with an input (w itself, a view of w, s
    itself or a view of it) must be declared in the schema, as for
    aten::contiguous."""
    from torch._subclasses.schema_check_mode import SchemaCheckMode

    w = torch.randint(-128, 128, (4, k), dtype=torch.int16).to(dtype)
    s = {"n1": torch.rand(4, 1), "n": torch.rand(4), "bf16": torch.rand(4, 1).to(BF16)}[scale]
    with SchemaCheckMode():
        w_q, scales, s16 = OPS.w8a8_prep(w, s, decode, BF16)
        OPS.w8a8_pad_rows(w_q)
        OPS.w8a8_pad_rows(w_q.clone())
    assert (s16 is not None) == (decode and k % 64 == 0)


# ----------------------------------------------------------- the Meta kernel


def test_meta_kernel_registered_without_python_fake():
    from torch._library import simple_registry

    for op in ("linear_w8a8",):
        qualname = f"strix::{op}"
        assert torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Meta")
        assert simple_registry.singleton.find(qualname).fake_impl.kernel is None
        assert not torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Python")


@pytest.mark.parametrize("s16_kind", S16)
@pytest.mark.parametrize("bias", [False, True])
def test_symbolic_m_as_legacy_fake(s16_kind, bias):
    sym = Sym()
    k = 256
    x = sym.T((sym.m, k), BF16)
    w_q, w_s = sym.T((N, k), U8), sym.T((N,), F32)
    s16 = None if s16_kind == "none" else sym.T((N,), BF16 if s16_kind == "match" else FP16)
    b = sym.T((N,), BF16) if bias else None
    before = sym.state()
    with sym.mode:
        out = OPS.linear_w8a8(x, w_q, w_s, b, s16, CU)
        want = leg()._apply_fake(x, w_q, w_s, b, s16, CU)
    assert sym.state() == before, "the Meta kernel guarded on the token dimension"
    assert out.dtype == want.dtype and out.device == want.device
    assert _same(out.shape, want.shape) and _same(out.stride(), want.stride())
    assert isinstance(out.shape[0], torch.SymInt) and out.storage_offset() == 0


def _meta(shape, dtype):
    return torch.empty(shape, dtype=dtype, device="meta")


def _f_linear(x, w, s, s16):
    return OPS.linear_w8a8(x, w, s, None, s16, CU) + 1


@pytest.mark.parametrize("backend", ["aot_eager", "peek"])
def test_compile_dynamic_no_recompile(backend):
    seen = []

    def peek(gm, example_inputs):
        for node in gm.graph.nodes:
            if node.op == "call_function" and "strix.linear_w8a8" in str(node.target):
                seen.append(node.meta.get("val", node.meta.get("example_value")))
        return gm.forward

    def make(m):
        return (_meta((m, 256), BF16), _meta((N, 256), U8), _meta((N,), F32), _meta((N,), BF16))

    torch._dynamo.reset()
    compiled = torch.compile(_f_linear, backend=peek if backend == "peek" else backend,
                             dynamic=True, fullgraph=True)
    out = compiled(*make(5))
    assert out.shape == (5, N)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (9, 33, 1024):
            out = compiled(*make(m))
            assert out.shape == (m, N) and out.device.type == "meta"
    if backend == "peek" and seen and isinstance(seen[0], torch.Tensor):
        assert isinstance(seen[0].shape[0], torch.SymInt)
    torch._dynamo.reset()


# ------------------------------------------------- dispatcher-level overrides


def test_row_bounds_override_reaches_the_op():
    w_q, w_s = weights(1024, "cpu")
    s16 = scales16("match", "cpu")
    x = x_variant("contig", 4, 1024, "cpu")
    args = (x, w_q, w_s, None, s16, CU)
    assert [c[0] for c in run_new(args)[0]] == ["w8a16_skinny_gemm"]
    policy = Override("strix", "CompositeExplicitAutograd")
    policy.replace("w8a8_row_bounds", lambda k: [0, 0])
    try:
        assert list(OPS.w8a8_row_bounds(1024)) == [0, 0]
        assert [c[0] for c in run_new(args)[0]] == ["w8a8_wmma_gemm"]
        assert tuple(OPS.linear_w8a8_choose(*args)) == ("w8a8_wmma_gemm", 0)
        policy.undo()
        policy.replace("w8a8_row_bounds", lambda k: [2, 40])
        assert [c[0] for c in run_new(args)[0]] == ["w8a16_stream_gemm"]
    finally:
        policy.undo()
    assert [c[0] for c in run_new(args)[0]] == ["w8a16_skinny_gemm"]


def test_row_bounds_override_with_wrong_length_raises():
    w_q, w_s = weights(256, "meta")
    args = (x_variant("contig", 4, 256, "meta"), w_q, w_s, None, scales16("match", "meta"), CU)
    policy = Override("strix", "CompositeExplicitAutograd")
    policy.replace("w8a8_row_bounds", lambda k: [1])
    try:
        with pytest.raises(RuntimeError, match="want 2"):
            OPS.linear_w8a8_choose(*args)
    finally:
        policy.undo()


def test_kernel_override_reaches_the_op():
    w_q, w_s = weights(256, "cpu")
    x = x_variant("contig", 40, 256, "cpu")
    sentinel = torch.full((40, N), 3.0, dtype=BF16)
    seen = []
    ov = Override("strix", "CPU")
    ov.replace("w8a8_wmma_gemm", lambda w, a, s: (seen.append(tuple(a.shape)), sentinel)[1])
    try:
        out = OPS.linear_w8a8(x, w_q, w_s, None, None, CU)
        assert out.data_ptr() == sentinel.data_ptr() and seen == [(40, 256)]
    finally:
        ov.undo()


@pytest.mark.parametrize("mode,rows,want", [
    ("off", 1, "w8a8_wmma_gemm"), ("off", 20, "w8a8_wmma_gemm"),
    ("skinny", 1, "w8a16_skinny_gemm"), ("skinny", 9, "w8a8_wmma_gemm"),
    ("on", 1, "w8a16_skinny_gemm"), ("on", 9, "w8a16_stream_gemm"),
    ("on", 33, "w8a8_wmma_gemm"),
])
def test_decode_toggle_candidate(mode, rows, want):
    import w8a8_decode_toggle

    w_q, w_s = weights(1024, "meta")
    args = (x_variant("contig", rows, 1024, "meta"), w_q, w_s, None, scales16("match", "meta"), CU)
    undo = w8a8_decode_toggle.patch(mode)
    try:
        assert OPS.linear_w8a8_choose(*args)[0] == want
        stream_short = OPS.linear_w8a8_choose(x_variant("contig", 64, 512, "meta"),
                                              weights(512, "meta")[0], w_s, None,
                                              scales16("match", "meta"), CU)[0]
        assert stream_short == ("w8a16_stream_gemm" if mode == "on" else "w8a8_wmma_gemm")
    finally:
        undo()
    assert OPS.linear_w8a8_choose(*args)[0] == ("w8a16_skinny_gemm" if rows <= 8 else
                                                "w8a16_stream_gemm" if rows <= 32 else
                                                "w8a8_wmma_gemm")
    assert list(OPS.w8a8_row_bounds(1024)) == [8, 32]
