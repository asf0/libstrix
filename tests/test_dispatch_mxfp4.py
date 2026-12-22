# SPDX-License-Identifier: GPL-3.0-only
"""The MXFP4 linear in C++ (csrc/dispatch/linear_mxfp4.cpp) against the
frozen Python it replaces (tests/legacy/mxfp4.py). CPU only.

- `use_dequant` and its constants (strix._C) as the legacy ones;
- choice parity on meta tensors: `linear_mxfp4_choose` names the kernel the
  legacy `_apply_impl` calls over M, K, activation and weight layouts, bias;
- full-call parity on CPU tensors: the kernels replaced at the dispatcher by
  the recorder, every kernel call compared (the hipBLASLt linear after
  mxfp4_dequant is a real aten call here, checked by shape and dtype);
- the Meta kernel under FakeTensorMode with a symbolic M and in
  torch.compile(dynamic=True) without a recompile;
- a kernel override at the dispatcher reaching the C++ op;
- the vLLM kernel class: registered without a vLLM custom op, its
  apply_weights runs strix::linear_mxfp4.
The GPU tests (bitwise, compile, CUDA graphs) are in test_dispatch_mxfp4_gpu.py.
"""

import itertools
import sys
from pathlib import Path

import pytest
import torch
import torch._dynamo

import legacy
import strix
from test_meta_ops import Sym, _same
from test_strix_api import Describe, SnapList, deterministic_empty, same_value  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model" / "hot_candidates"))
from _override import Override  # noqa: E402

OPS = torch.ops.strix
BF16, FP16, U8 = torch.bfloat16, torch.float16, torch.uint8
KERNELS = ["mxfp4_gemv", "mxfp4_dequant", "mxfp4_wmma_gemm"]
N = 64


def leg():
    return legacy.load("mxfp4")


# ------------------------------------------------------------------- inputs

MS = sorted({*range(21), 24, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512,
             767, 768, 769, 1023, 1024, 1025, 2047, 2048, 4095, 4096, 4097, 8192, 16384})
KS = [128, 256, 1024, 2688, 4096, 8192, 8320, 10752, 21504]
XKINDS = ["contig", "pitched", "pitch4", "offset1", "offset8", "colslice", "transposed"]


def x_variant(kind, m, k, device, dtype=BF16):
    def empty(*shape):
        return torch.empty(*shape, dtype=dtype, device=device)

    if kind == "contig":
        return empty(m, k)
    if kind == "pitched":
        return empty(m, k + 8)[:, :k]
    if kind == "pitch4":
        return empty(m, k + 4)[:, :k]
    if kind == "offset1":
        return empty(m * k + 1).as_strided((m, k), (k, 1), 1)
    if kind == "offset8":
        return empty(m * k + 8).as_strided((m, k), (k, 1), 8)
    if kind == "colslice":
        return empty(m, 2 * k)[:, ::2]
    if kind == "transposed":
        return empty(k, m).t()
    raise AssertionError(kind)


def weights(k, device, w_kind="contig"):
    """w_q u8 [N, K/2], w_s u8 [N, K/32]; "pitched": rows 8 bytes apart (stride
    % 16 != 0), "aligned": rows a multiple of 16 bytes apart."""
    kb = k // 2
    if w_kind == "contig":
        w = torch.empty(N, kb, dtype=U8, device=device)
    elif w_kind == "pitched":
        w = torch.empty(N, kb + 8, dtype=U8, device=device)[:, :kb]
    else:
        w = torch.empty(N, kb + 16, dtype=U8, device=device)[:, :kb]
    return w, torch.empty(N, k // 32, dtype=U8, device=device)


WKINDS = ["contig", "pitched", "aligned"]


# -------------------------------------------------------- use_dequant, constants


def test_use_dequant_and_constants_as_legacy():
    from strix_vllm import mxfp4

    L = leg()
    for name in ("DEQUANT_MIN_M", "DEQUANT_MAX_K", "DEQUANT_LONG_K_MAX_M"):
        assert getattr(strix._C, "MXFP4_" + name) == getattr(L, name), name
    for m in [*MS, -1, 1 << 40]:
        for k in [*KS, 0, 8191, 8193, 21505]:
            assert mxfp4.use_dequant(m, k) == L.use_dequant(m, k) == strix._C.mxfp4_use_dequant(m, k)
    assert mxfp4.use_dequant(m=2048, k=4096) is True
    assert mxfp4._apply_impl is OPS.linear_mxfp4
    assert not hasattr(mxfp4, "_apply_fake")


# ------------------------------------------------------------- choice parity


def _expected_use_dequant(m, k):
    # Matches mxfp4_linear_use_dequant in csrc/dispatch/linear_mxfp4.cpp
    # (post-LUT mxfp4_wmma_gemm hits 38-40 TF).
    if k <= 2048:
        return m >= 512
    if k == 4096 or k >= 8192:
        return False
    return m > 4096


def legacy_choice(x, w_q, w_s, bias):
    # Post-freeze update: rewritten v_dot2 mxfp4_gemv beats mxfp4_wmma_gemm up to M=8
    # (legacy snapshot capped GEMV at M <= 2), and post-LUT mxfp4_wmma_gemm
    # updates the dequant crossover.
    m, k = x.shape[0], x.shape[1]
    if (
        m <= 8
        and bias is None
        and x.is_contiguous()
        and x.stride(0) % 8 == 0
        and w_q.stride(0) % 16 == 0
    ):
        return "mxfp4_gemv", 0
    return ("mxfp4_dequant" if _expected_use_dequant(m, k) else "mxfp4_wmma_gemm"), 0


def test_choice_parity_over_the_grid():
    n = 0
    seen = set()
    for k in KS:
        for w_kind in WKINDS:
            w_q, w_s = weights(k, "meta", w_kind)
            bias = torch.empty(N, dtype=BF16, device="meta")
            for kind in XKINDS:
                for m in MS:
                    x = x_variant(kind, m, k, "meta")
                    for b in (None, bias):
                        want = legacy_choice(x, w_q, w_s, b)
                        got = OPS.linear_mxfp4_choose(x, w_q, w_s, b)
                        assert tuple(got) == want, (m, k, kind, w_kind, b is not None)
                        seen.add(want[0])
                        n += 1
    assert n > 10000
    assert seen == set(KERNELS)


def test_choice_names():
    def choice(m, k, bias=False, w_kind="contig"):
        w_q, w_s = weights(k, "meta", w_kind)
        b = torch.empty(N, dtype=BF16, device="meta") if bias else None
        return tuple(OPS.linear_mxfp4_choose(x_variant("contig", m, k, "meta"), w_q, w_s, b))

    assert choice(1, 1024) == ("mxfp4_gemv", 0)
    assert choice(2, 1024) == ("mxfp4_gemv", 0)
    assert choice(8, 1024) == ("mxfp4_gemv", 0)
    assert choice(9, 1024) == ("mxfp4_wmma_gemm", 0)
    assert choice(1, 1024, bias=True) == ("mxfp4_wmma_gemm", 0)
    assert choice(1, 1024, w_kind="pitched") == ("mxfp4_wmma_gemm", 0)
    assert choice(1024, 8192) == ("mxfp4_wmma_gemm", 0)
    assert choice(2048, 10752) == ("mxfp4_wmma_gemm", 0)
    assert choice(4096, 10752) == ("mxfp4_wmma_gemm", 0)
    assert choice(4096, 8192) == ("mxfp4_wmma_gemm", 0)
    assert choice(512, 1536) == ("mxfp4_dequant", 0)
    assert choice(2048, 3072) == ("mxfp4_wmma_gemm", 0)
    assert choice(4096, 3072) == ("mxfp4_wmma_gemm", 0)
    assert choice(4097, 3072) == ("mxfp4_dequant", 0)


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
        ret = (fn or OPS.linear_mxfp4)(*args)
    finally:
        ov.undo()
    return list(rec.calls), ret


def check_call(args):
    x, w_q, w_s, bias = args
    want_calls, want = run_legacy(args)
    got_calls, got = run_new(args)
    names = [c[0] for c in want_calls]
    m, k = x.shape[0], x.shape[1]
    want_kind, _ = legacy_choice(x, w_q, w_s, bias)
    if want_kind != (names[0] if names else ""):
        assert [c[0] for c in got_calls] == [want_kind]
        assert got.shape == want.shape and got.dtype == want.dtype
        return [want_kind]
    if "F_linear" in names:
        # aten's linear ran for real on the dequantized matrix: only the
        # recorded kernel and the output's geometry are comparable
        assert names == ["mxfp4_dequant", "F_linear"]
        assert [c[0] for c in got_calls] == ["mxfp4_dequant"]
        assert got_calls[0] == want_calls[0]
        assert got.shape == want.shape and got.dtype == want.dtype and got.stride() == want.stride()
        return ["mxfp4_dequant"]
    # Post-freeze update: M in 3..8 takes mxfp4_gemv instead of legacy's mxfp4_wmma_gemm.
    if (
        3 <= x.shape[0] <= 8
        and bias is None
        and x.is_contiguous()
        and x.stride(0) % 8 == 0
        and w_q.stride(0) % 16 == 0
    ):
        assert [c[0] for c in got_calls] == ["mxfp4_gemv"]
        assert got.shape == want.shape and got.dtype == want.dtype
        return ["mxfp4_gemv"]
    assert [c[0] for c in got_calls] == names, "kernel call sequence"
    for g, w in zip(got_calls, want_calls):
        assert g == w, f"arguments of {g[0]}"
    assert same_value(Describe(args), got, want), "return value"
    return names


@pytest.mark.parametrize("bias", [False, True])
def test_kernel_calls_equal_legacy(bias):
    seen = set()
    for k in (256, 1024):
        for w_kind in WKINDS:
            w_q, w_s = weights(k, "cpu", w_kind)
            b = torch.randn(N).to(BF16) if bias else None
            for kind, m in itertools.product(XKINDS, (0, 1, 2, 3, 5, 33, 200, 1023, 1024, 1100)):
                x = x_variant(kind, m, k, "cpu")
                seen.update(check_call((x, w_q, w_s, b)))
    assert seen == (set(KERNELS) if not bias else {"mxfp4_wmma_gemm", "mxfp4_dequant"})


def test_dequant_route_adds_the_bias_after_the_linear():
    w_q, w_s = weights(1024, "cpu")
    x = x_variant("contig", 512, 1024, "cpu")
    bias = torch.randn(N).to(BF16)
    dq = torch.randn(N, 1024).to(BF16)
    ov = Override("strix", "CPU")
    ov.replace("mxfp4_dequant", lambda w, s: dq)
    try:
        out = OPS.linear_mxfp4(x.normal_(), w_q, w_s, bias)
        want = torch.nn.functional.linear(x, dq) + bias
        assert torch.equal(out, want)
        assert torch.equal(OPS.linear_mxfp4(x, w_q, w_s, None), torch.nn.functional.linear(x, dq))
    finally:
        ov.undo()


def test_kernel_override_reaches_the_op():
    w_q, w_s = weights(256, "cpu")
    x = x_variant("contig", 1, 256, "cpu")
    sentinel = torch.full((1, N), 3.0, dtype=BF16)
    seen = []
    ov = Override("strix", "CPU")
    ov.replace("mxfp4_gemv", lambda a, w, s: (seen.append(tuple(a.shape)), sentinel)[1])
    try:
        out = OPS.linear_mxfp4(x, w_q, w_s, None)
        assert out.data_ptr() == sentinel.data_ptr() and seen == [(1, 256)]
    finally:
        ov.undo()


# ----------------------------------------------------------- the Meta kernel


def test_meta_kernel_registered_without_python_fake():
    from torch._library import simple_registry

    qualname = "strix::linear_mxfp4"
    assert torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Meta")
    assert simple_registry.singleton.find(qualname).fake_impl.kernel is None
    assert not torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Python")


@pytest.mark.parametrize("bias", [False, True])
def test_symbolic_m_as_legacy_fake(bias):
    sym = Sym()
    k = 256
    x = sym.T((sym.m, k), BF16)
    w_q, w_s = sym.T((N, k // 2), U8), sym.T((N, k // 32), U8)
    b = sym.T((N,), BF16) if bias else None
    before = sym.state()
    with sym.mode:
        out = OPS.linear_mxfp4(x, w_q, w_s, b)
        want = leg()._apply_fake(x, w_q, w_s, b)
    assert sym.state() == before, "the Meta kernel guarded on the token dimension"
    assert out.dtype == want.dtype and out.device == want.device
    assert _same(out.shape, want.shape) and _same(out.stride(), want.stride())
    assert isinstance(out.shape[0], torch.SymInt) and out.storage_offset() == 0


def _meta(shape, dtype):
    return torch.empty(shape, dtype=dtype, device="meta")


def _f_linear(x, w, s):
    return OPS.linear_mxfp4(x, w, s, None) + 1


@pytest.mark.parametrize("backend", ["aot_eager", "peek"])
def test_compile_dynamic_no_recompile(backend):
    seen = []

    def peek(gm, example_inputs):
        for node in gm.graph.nodes:
            if node.op == "call_function" and "strix.linear_mxfp4" in str(node.target):
                seen.append(node.meta.get("val", node.meta.get("example_value")))
        return gm.forward

    def make(m):
        return (_meta((m, 256), BF16), _meta((N, 128), U8), _meta((N, 8), U8))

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


# ----------------------------------------------------------- the vLLM class


def test_register_and_apply_weights_use_the_cpp_op(monkeypatch):
    import vllm.model_executor.kernels.linear as linear_kernels
    from vllm.platforms import PlatformEnum

    from strix_vllm import mxfp4

    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    kernels = linear_kernels._POSSIBLE_MXFP4_KERNELS
    monkeypatch.setitem(kernels, PlatformEnum.ROCM, list(kernels[PlatformEnum.ROCM]))
    mxfp4.register()
    cls = kernels[PlatformEnum.ROCM][0]
    assert cls.__name__ == "StrixMxfp4LinearKernel"
    assert not hasattr(torch.ops.vllm, "strix_mxfp4_apply")

    k = 256
    layer = torch.nn.Module()
    layer.weight, layer.weight_scale = weights(k, "cpu")
    obj = cls.__new__(cls)
    x = torch.empty(2, 3, k, dtype=BF16)
    calls, out = run_new((x.reshape(-1, k), layer.weight, layer.weight_scale, None),
                         fn=lambda *a: obj.apply_weights(layer, x))
    assert [c[0] for c in calls] == ["mxfp4_gemv"]
    assert out.shape == (2, 3, N)
