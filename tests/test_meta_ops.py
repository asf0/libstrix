# SPDX-License-Identifier: GPL-3.0-only
"""The C++ Meta kernels of csrc/dispatch/meta_ops.cpp (plan D1, P1-C).

Every strix op has a Meta kernel and no Python fake. Under FakeTensorMode with
a ShapeEnv and a symbolic token dimension the kernel returns what the frozen
Python fake returned (tests/legacy, 47 ops) or what the real op allocates (the
other 21, read from csrc/*/*.hip), keeps the dimension a SymInt and adds no
guard. torch.compile(dynamic=True, fullgraph=True) then compiles an op once
for every M. CPU only; the parts that run the HIP kernels need a GPU."""

import pytest
import torch
import torch._dynamo
from torch._library import simple_registry
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, StatelessSymbolicContext

import legacy
import strix  # noqa: F401  (loads _C.so: the Meta kernels)

BF16, FP16, F32 = torch.bfloat16, torch.float16, torch.float32
I8, U8, FP8 = torch.int8, torch.uint8, torch.float8_e4m3fn
K, N = 256, 128

SCHEMAS = legacy.op_schemas()
OPS = sorted(SCHEMAS)
FAKES = legacy.fakes()


def _schema(op):
    return getattr(torch.ops.strix, op).default._schema


def _returns_tensor(op):
    rets = _schema(op).returns
    return len(rets) == 1 and str(rets[0].type) == "Tensor"


# ---- argument specs -------------------------------------------------------------
# Returning ops: arguments in schema order, built by T(shape, dtype) with a
# symbolic or concrete token count m. `real` marks the specs that satisfy the
# HIP kernel's own checks, for the GPU comparison at the end.
# expected (ops without a legacy fake): (shape, dtype), shape in terms of m.


def _spec(args, real=False, expect=None):
    return {"args": args, "real": real, "expect": expect}


def _x(T, m, dtype=BF16):
    return T((m, K), dtype)


RET = {
    "mxfp4_wmma_gemm": _spec(
        lambda T, m: (T((N, K // 2), U8), _x(T, m), T((N, K // 32), U8), None), real=True),
    "mxfp4_wmma_gemm_cfg": _spec(
        lambda T, m: (T((N, K // 2), U8), _x(T, m), T((N, K // 32), U8), None, 0)),
    "mxfp4_gemv": _spec(
        lambda T, m: (_x(T, m), T((N, K // 2), U8), T((N, K // 32), U8)), real=True),
    "mxfp4_dequant": _spec(
        lambda T, m: (T((N, K // 2), U8), T((N, K // 32), U8)), real=True),
    "fp8_skinny_gemm": _spec(
        lambda T, m: (T((N, K), FP8), _x(T, m), T((N,), F32), None, 40, -1)),
    "fp8_wmma_gemm": _spec(
        lambda T, m: (T((N, K), FP8), _x(T, m), T((N,), F32)), real=True),
    "fp8_wmma_gemm_cfg": _spec(
        lambda T, m: (T((N, K), FP8), _x(T, m), T((N,), F32), 0)),
    "fp8_wmma_gemm_raw": _spec(
        lambda T, m: (T((N, K), FP8), _x(T, m, FP16), T((N,), F32)), real=True),
    "fp8_wmma_gemm_raw_cfg": _spec(
        lambda T, m: (T((N, K), FP8), _x(T, m, FP16), T((N,), F32), 0)),
    "fp8_dequant": _spec(lambda T, m: (T((N, K), FP8), T((N,), F32)), real=True),
    "w8a16_stream_gemm": _spec(
        lambda T, m: (_x(T, m), T((N, K), U8), T((N,), BF16), None, 0, -1)),
    "w4a16_dequant": _spec(
        lambda T, m: (T((N, K // 2), I8), T((N, K // 64), BF16), 64), real=True),
    "gdn_gated_rmsnorm_h128_bf16": _spec(
        lambda T, m: (T((m, 4, 128), BF16), T((m, 4, 128), BF16), T((128,), BF16), 1e-6, 0),
        real=True),
    # No legacy fake: the real op's output (m, N) in the activation's dtype, ...
    "w8a16_skinny_gemm": _spec(
        lambda T, m: (T((N, K), U8), _x(T, m), T((N,), BF16), None, 40, 0),
        expect=lambda m: ((m, N), BF16)),
    "w8a8_wmma_gemm": _spec(
        lambda T, m: (T((N, K), U8), _x(T, m), T((N,), F32)),
        expect=lambda m: ((m, N), BF16)),
    "w8a8_wmma_gemm_cfg": _spec(
        lambda T, m: (T((N, K), U8), _x(T, m), T((N,), F32), 0),
        expect=lambda m: ((m, N), BF16)),
    "w4a8_wmma_gemm": _spec(
        lambda T, m: (T((N, K // 2), I8), _x(T, m), T((N,), F32)),
        expect=lambda m: ((m, N), BF16)),
    "w4a16_wmma_gemm": _spec(
        lambda T, m: (_x(T, m), T((N, K // 2), I8), T((N, K // 64), BF16), None, 64),
        real=True, expect=lambda m: ((m, N), BF16)),
    "w4a16_skinny_gemm": _spec(
        lambda T, m: (_x(T, m), T((N, K // 2), I8), T((N, K // 64), BF16), None, 64, -1),
        expect=lambda m: ((m, N), BF16)),
    "w4a16_stream_gemm": _spec(
        lambda T, m: (_x(T, m), T((N, K // 2), I8), T((N, K // 64), BF16), None, 64, -1),
        expect=lambda m: ((m, N), BF16)),
    # ... and a fixed 16 x 16 fp32 tile.
    "_wmma_bf16_tile": _spec(
        lambda T, m: (T((16, 32), BF16), T((16, 32), BF16)), real=True,
        expect=lambda m: ((16, 16), F32)),
}
# raon_moe_ktile() -> int has no tensor to dispatch on.
NO_TENSOR = {"raon_moe_ktile"}
# returning ops whose output does not depend on the token count
NO_M = {"_wmma_bf16_tile", "fp8_dequant", "mxfp4_dequant", "w4a16_dequant"}
VOID = [op for op in OPS if not _returns_tensor(op) and op not in NO_TENSOR]


class Sym:
    """A FakeTensorMode with a ShapeEnv and one symbolic dimension m."""

    def __init__(self):
        self.env = ShapeEnv()
        self.mode = FakeTensorMode(shape_env=self.env)
        probe = self.mode.from_tensor(
            torch.empty(37, 1, device="meta"),
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC]),
        )
        self.m = probe.shape[0]
        assert isinstance(self.m, torch.SymInt)

    def T(self, shape, dtype):
        with self.mode:
            return torch.empty(shape, dtype=dtype)

    def state(self):
        return len(self.env.guards), dict(self.env.replacements)


def _generic_args(sym, op):
    """Arguments for a void op from its schema (the Meta kernel reads none)."""
    args = []
    for a in _schema(op).arguments:
        if a.has_default_value():
            break
        t = str(a.type)
        if t == "Tensor":
            args.append(sym.T((sym.m, 16), BF16))
        elif t in ("Tensor?", "Optional[Tensor]"):
            args.append(None)
        elif t == "int":
            args.append(1)
        elif t == "float":
            args.append(1.0)
        elif t == "bool":
            args.append(False)
        elif t == "str":
            args.append("silu")
        else:
            raise AssertionError(f"{op}: unhandled argument type {t} ({a.name})")
    return args


def _same(got, want):
    """Equal as expressions: str() of a SymInt does not guard."""
    return [str(s) for s in got] == [str(s) for s in want]


# ---- registration ----------------------------------------------------------------


def test_sixty_eight_ops_and_specs_cover_them():
    assert len(OPS) == 68
    assert len(FAKES) == 47
    assert set(RET) | set(VOID) | NO_TENSOR == set(OPS)
    assert not set(RET) & set(VOID)
    assert len(VOID) == 46 and len(RET) == 21
    # the 21 returning ops without a legacy fake are exactly those with `expect`
    assert {op for op, s in RET.items() if s["expect"]} == set(RET) - set(FAKES)


@pytest.mark.parametrize("op", OPS)
def test_meta_kernel_and_no_python_fake(op):
    qualname = f"strix::{op}"
    assert torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Meta")
    entry = simple_registry.singleton.find(qualname)
    assert entry.fake_impl.kernel is None, f"{qualname} still has a Python fake"
    assert not torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Python")


def test_no_register_fake_left_in_the_package():
    import inspect

    import strix

    src = inspect.getsource(strix)
    assert "register_fake" not in src and "_fake_if_built" not in src


# ---- FakeTensorMode, symbolic M ---------------------------------------------------


@pytest.mark.parametrize("op", sorted(RET))
def test_returning_op_symbolic(op):
    sym = Sym()
    spec = RET[op]
    args = spec["args"](sym.T, sym.m)
    before = sym.state()
    with sym.mode:
        out = getattr(torch.ops.strix, op)(*args)
        legacy_out = FAKES[op](*args) if op in FAKES else None
    assert sym.state() == before, f"{op} guarded on the token dimension"

    if legacy_out is not None:
        assert out.dtype == legacy_out.dtype
        assert _same(out.shape, legacy_out.shape), (out.shape, legacy_out.shape)
        assert _same(out.stride(), legacy_out.stride()), (out.stride(), legacy_out.stride())
        assert out.device == legacy_out.device
    else:
        shape, dtype = spec["expect"](sym.m)
        assert out.dtype == dtype
        assert _same(out.shape, shape), (out.shape, shape)
    # fresh and contiguous, like every real output
    n = out.dim()
    want_strides = [1] * n
    for i in range(n - 2, -1, -1):
        want_strides[i] = want_strides[i + 1] * out.shape[i + 1]
    assert _same(out.stride(), want_strides)
    # the token dimension stays symbolic (the dequantizers and the 16 x 16
    # test tile have none)
    if op not in NO_M:
        assert isinstance(out.shape[0], torch.SymInt)
    assert out.storage_offset() == 0


def test_rmsnorm_keeps_x_shape_and_ignores_x_strides():
    sym = Sym()
    base = sym.T((sym.m, 4, 256), BF16)
    x = base[:, :, :128]  # strided view
    z = sym.T((sym.m, 4, 128), BF16)
    w = sym.T((128,), BF16)
    before = sym.state()
    with sym.mode:
        out = torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(x, z, w, 1e-6, 0)
        legacy_out = FAKES["gdn_gated_rmsnorm_h128_bf16"](x, z, w, 1e-6, 0)
    assert sym.state() == before
    assert _same(out.shape, x.shape) and _same(out.stride(), legacy_out.stride())
    assert _same(out.stride(), (512, 128, 1))


@pytest.mark.parametrize("op", VOID)
def test_void_op_symbolic(op):
    sym = Sym()
    args = _generic_args(sym, op)
    before = sym.state()
    with sym.mode:
        out = getattr(torch.ops.strix, op)(*args)
    assert out is None
    assert sym.state() == before, f"{op} guarded on the token dimension"


def test_every_legacy_fake_is_covered():
    # each frozen fake belongs to a returning op (checked against it above) or
    # a void op (checked to return None above; the legacy fakes returned None)
    assert set(FAKES) <= set(RET) | set(VOID)


def test_raon_moe_ktile_is_a_plain_constant():
    # nothing to dispatch on: the catch-all of torch_ops.cpp answers, and the
    # Meta kernel (for completeness) says the same
    assert torch.ops.strix.raon_moe_ktile() == 1
    with FakeTensorMode(shape_env=ShapeEnv()):
        assert torch.ops.strix.raon_moe_ktile() == 1


# ---- torch.compile, dynamic M, no recompile ---------------------------------------


def _meta(shape, dtype):
    return torch.empty(shape, dtype=dtype, device="meta")


def _f_rmsnorm(x, z, w):
    return torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(x, z, w, 1e-6, 0) + 1


def _f_fp8(x, w, s):
    return torch.ops.strix.fp8_wmma_gemm(w, x, s) + 1


def _f_w8a16_skinny(x, w, s):
    return torch.ops.strix.w8a16_skinny_gemm(w, x, s, None, 40, 0) + 1


def _f_mxfp4(x, w, s):
    return torch.ops.strix.mxfp4_wmma_gemm(w, x, s, None) + 1


def _f_moe(x, w, ids):
    # mutating: c is written by the op
    c = torch.empty((x.shape[0], 8, N), dtype=BF16, device=x.device)
    torch.ops.strix.moe_gemm_bf16(c, x, w, ids, ids, ids, None, 8, 64, 64)
    return c + 1


def _f_hc(x, a, w):
    y = torch.empty((x.shape[0], 64), dtype=BF16, device=x.device)
    torch.ops.strix.hc_up_gate_mix_bf16(y, x, a, w)
    return y + 1


def _compile_cases():
    return {
        "gdn_gated_rmsnorm_h128_bf16": (
            _f_rmsnorm, lambda m: (_meta((m, 4, 128), BF16), _meta((m, 4, 128), BF16),
                                   _meta((128,), BF16))),
        "fp8_wmma_gemm": (
            _f_fp8, lambda m: (_meta((m, K), BF16), _meta((N, K), FP8), _meta((N,), F32))),
        "w8a16_skinny_gemm": (
            _f_w8a16_skinny, lambda m: (_meta((m, K), BF16), _meta((N, K), U8),
                                        _meta((N,), BF16))),
        "mxfp4_wmma_gemm": (
            _f_mxfp4, lambda m: (_meta((m, K), BF16), _meta((N, K // 2), U8),
                                 _meta((N, K // 32), U8))),
        "moe_gemm_bf16": (
            _f_moe, lambda m: (_meta((m, K), BF16), _meta((4, N, K), BF16),
                               _meta((m * 8,), torch.int32))),
        "hc_up_gate_mix_bf16": (
            _f_hc, lambda m: (_meta((m, 64), BF16), _meta((m, 8), BF16), _meta((64, 64), BF16))),
    }


CASES = _compile_cases()


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("backend", ["aot_eager", "peek"])
def test_compile_dynamic_no_recompile(name, backend):
    fn, make = CASES[name]
    seen = []

    def peek(gm, example_inputs):
        for node in gm.graph.nodes:
            if node.op == "call_function" and f"strix.{name}" in str(node.target):
                seen.append(node.meta.get("val", node.meta.get("example_value")))
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(fn, backend=peek if backend == "peek" else backend,
                             dynamic=True, fullgraph=True)
    out = compiled(*make(5))  # traced with a symbolic M
    assert isinstance(out.shape[0], int) and out.shape[0] == 5
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (9, 33, 1024):
            out = compiled(*make(m))
            assert out.shape[0] == m and out.device.type == "meta"
    if backend == "peek" and seen and isinstance(seen[0], torch.Tensor):
        # the traced op's output kept the symbolic token dimension (void ops
        # have none: their value is None)
        assert isinstance(seen[0].shape[0], torch.SymInt)
    torch._dynamo.reset()


# ---- GPU: the Meta kernel against the real kernel ---------------------------------

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the HIP kernels")


@gpu
@pytest.mark.parametrize("op", sorted(op for op, s in RET.items() if s["real"]))
def test_meta_matches_the_real_op(op):
    m = 4

    def real(shape, dtype):
        return torch.zeros(shape, dtype=dtype, device="cuda")

    def meta(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

    spec = RET[op]["args"]
    got = getattr(torch.ops.strix, op)(*spec(real, m))
    want = getattr(torch.ops.strix, op)(*spec(meta, m))
    assert (got.shape, got.dtype, got.stride()) == (want.shape, want.dtype, want.stride())


@gpu
def test_compile_real_kernel_across_m():
    fn, make = CASES["gdn_gated_rmsnorm_h128_bf16"]
    torch._dynamo.reset()
    compiled = torch.compile(fn, backend="aot_eager", dynamic=True, fullgraph=True)

    def real(m):
        return tuple(torch.randn(t.shape, device="cuda").to(t.dtype) for t in make(m))

    compiled(*real(5))
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (9, 33, 1024):
            args = real(m)
            torch.testing.assert_close(compiled(*args), fn(*args))
    torch._dynamo.reset()
