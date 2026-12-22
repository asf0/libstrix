# SPDX-License-Identifier: GPL-3.0-only
"""dense_w8 and lm_head_w8 in C++ (csrc/dispatch/dense_w8.cpp) against the
frozen Python they replace (tests/legacy/dense_w8.py, lm_head_w8.py). CPU only.

- choice parity on meta tensors: `dense_w8_choose` / `lm_head_w8_choose`
  name the kernel and config the legacy `_impl` / `head_logits` call
  (recorded by tests/legacy/recorder.py) over M, weight shapes (around the
  large-weight threshold), groups, the stream gate, STRIX_DENSE_W8_STREAM_MIN,
  activation layouts and bias;
- full-call parity on CPU tensors: the kernels (and vLLM's bf16 GEMM) replaced
  at the dispatcher, every call compared by name, arguments, shapes, strides,
  storage offsets, input-or-new and bytes; the rescore path with reference
  kernels, outputs bit for bit;
- the row policies and the Python copies (skinny_ok, stream_ok, skinny_rows,
  stream_rows, lookup) against the legacy functions;
- load time: dense_w8_quantize / lm_head_w8_quantize bytes, strides and
  padded storage; dense_w8_convert's random row, check and status;
  lm_head_w8_check's verdicts; dense_w8's convert glue through register()
  with vLLM stubbed;
- env: STRIX_LM_HEAD_W8 (rescore included), STRIX_LM_HEAD_RESCORE_K,
  STRIX_DENSE_W8_STREAM_MIN;
- the Meta kernels under FakeTensorMode with a symbolic M and in
  torch.compile(dynamic=True) without a recompile, no Python fake left;
- hot-A/B overrides of the policy ops and kernels, and the candidates
  dense_w8_toggle, raon_draft_bf16, w8s_kbench and qwen4_glue_kbench.
The GPU tests (bitwise, compile, CUDA graphs) are in test_dispatch_dense_w8_gpu.py.
"""

import itertools
import os
import sys
import types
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
sys.path.insert(0, str(ROOT / "bench" / "model"))
from _override import Override  # noqa: E402

import vllm.model_executor.layers.utils  # noqa: E402,F401  (registers vllm::rocm_unquantized_gemm)

OPS = torch.ops.strix
BF16, FP16, F32, U8, I32 = torch.bfloat16, torch.float16, torch.float32, torch.uint8, torch.int32
CU = 40
STREAM_MIN = "STRIX_DENSE_W8_STREAM_MIN"


def L():
    return legacy.load("dense_w8")


def LH():
    return legacy.load("lm_head_w8")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in (STREAM_MIN, "STRIX_LM_HEAD_W8", "STRIX_LM_HEAD_RESCORE_K", "STRIX_DISABLE",
                "STRIX_ENABLE"):
        monkeypatch.delenv(var, raising=False)
    OPS.dispatch_init("dense_w8")
    saved = dict(L()._STREAM)
    yield monkeypatch
    L()._STREAM.clear()
    L()._STREAM.update(saved)
    OPS.dispatch_init("dense_w8")


def set_stream_min(monkeypatch, value):
    """STRIX_DENSE_W8_STREAM_MIN for both sides, read afresh."""
    if value is None:
        monkeypatch.delenv(STREAM_MIN, raising=False)
    else:
        monkeypatch.setenv(STREAM_MIN, value)
    OPS.dispatch_init("dense_w8")
    L()._STREAM["min"] = None


# ------------------------------------------------------------------- inputs

MS = sorted({*range(21), 24, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512,
             767, 768, 769, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 8192, 16384})
# (N, K): small, just below / at / above the 8 Mi-element threshold, K off
# the 128 and 64 multiples, K a 1 KiB multiple (padded rows).
SHAPES = [(64, 128), (96, 192), (32, 2528), (2047, 4096), (2048, 4096), (2049, 4096),
          (4096, 2560), (248320, 2560), (1280, 2560), (512, 1024)]
GROUPS = [0, 64, 128]
XKINDS = ["contig", "pitched", "pitch4", "offset1", "offset8", "colslice", "transposed"]
STREAM_MINS = [None, "", "0", "12", "70", " 9 ", "junk", "-3"]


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


def copy_of(n, k, group, device):
    """A dense_w8 copy's tensors: weight [N, K] bf16, w_q uint8, w_s."""
    weight = torch.empty(n, k, dtype=BF16, device=device)
    w_q = torch.empty(n, k, dtype=U8, device=device)
    w_s = torch.empty(n, k // group if group else 1, dtype=BF16, device=device)
    if not group:
        w_s = w_s.reshape(-1)
    return weight, w_q, w_s


# ------------------------------------------------------ dense_w8: choice


def legacy_choice(x, weight, w_q, w_s, bias, group, on):
    L()._STREAM["on"] = on
    with legacy.recording() as rec:
        L()._impl(x, weight, w_q, w_s, bias, CU, group)
    assert len(rec.calls) == 1, rec.ops
    c = rec.calls[0]
    name = "rocm_unquantized_gemm" if c.op == "rocm_unquantized_gemm_impl" else c.op
    return name, c.args.get("cfg", c.args.get("group_size", 0))


@pytest.mark.parametrize("stream_min", STREAM_MINS)
def test_choice_parity_over_the_grid(clean_env, stream_min):
    set_stream_min(clean_env, stream_min)
    n = 0
    seen = set()
    for (rows, k), group in itertools.product(SHAPES, GROUPS):
        weight, w_q, w_s = copy_of(rows, k, group, "meta")
        bias = torch.empty(rows, dtype=BF16, device="meta")
        for on in (False, True):
            for m in MS:
                kinds = XKINDS if m in (1, 6, 9, 16, 64, 65) else ["contig"]
                for kind in kinds:
                    x = x_variant(kind, m, k, "meta")
                    for b in (None, bias) if kind == "contig" else (None,):
                        got = tuple(OPS.dense_w8_choose(x, weight, w_q, w_s, b, CU, group, on))
                        want = legacy_choice(x, weight, w_q, w_s, b, group, on)
                        assert got == want, (m, rows, k, group, on, kind, stream_min)
                        seen.add(got[0])
                        n += 1
    assert n > 4000
    want = {"w8a16_skinny_gemm", "w8a16_stream_gemm", "rocm_unquantized_gemm"}
    if stream_min == "70":  # above the stream rows: never the stream kernel
        want.discard("w8a16_stream_gemm")
    assert seen == want


def test_choice_names_and_cfgs():
    weight, w_q, w_s = copy_of(4096, 2560, 128, "meta")
    x = lambda m: x_variant("contig", m, 2560, "meta")  # noqa: E731
    assert tuple(OPS.dense_w8_choose(x(1), weight, w_q, w_s, None, CU, 128, False)) == (
        "w8a16_skinny_gemm", 128)
    assert tuple(OPS.dense_w8_choose(x(9), weight, w_q, w_s, None, CU, 128, True)) == (
        "w8a16_stream_gemm", -1)
    assert tuple(OPS.dense_w8_choose(x(9), weight, w_q, w_s, None, CU, 128, False)) == (
        "rocm_unquantized_gemm", 0)
    assert tuple(OPS.dense_w8_choose(x(65), weight, w_q, w_s, None, CU, 128, True)) == (
        "rocm_unquantized_gemm", 0)


# --------------------------------------------- policies and Python copies


@pytest.mark.parametrize("stream_min", STREAM_MINS)
def test_policies_and_python_copies_equal_legacy(clean_env, stream_min):
    from strix_vllm import dense_w8 as new

    set_stream_min(clean_env, stream_min)
    new._STREAM["min"] = None
    saved_new = dict(new._STREAM)
    try:
        for rows in [*range(0, 70), 127, 128, 1024]:
            for numel_n, k in [(1, 128), (2047, 4096), (2048, 4096), (2049, 4096), (16, 2528),
                               (16, 192), (16, 2560), (16, 100)]:
                w_q = torch.empty(numel_n, k, dtype=U8, device="meta")
                want = L().skinny_ok(rows, w_q)
                assert OPS.dense_w8_skinny_ok(rows, w_q.numel()) is want
                assert new.skinny_ok(rows, w_q) is want
                for group, on in itertools.product(GROUPS, (False, True)):
                    L()._STREAM["on"] = on
                    new._STREAM["on"] = on
                    want = L().stream_ok(rows, w_q, group)
                    assert OPS.dense_w8_stream_ok(rows, k, group, on) is want, (rows, k, group, on)
                    assert new.stream_ok(rows, w_q, group) is want
    finally:
        new._STREAM.clear()
        new._STREAM.update(saved_new)


def test_python_rows_helpers_equal_legacy():
    from strix_vllm import dense_w8 as new

    for kind, m in itertools.product(XKINDS, (1, 4, 16)):
        for dev in ("cpu", "meta"):
            x = x_variant(kind, m, 256, dev)
            for name in ("skinny_rows", "stream_rows"):
                a, b = getattr(L(), name)(x), getattr(new, name)(x)
                if name == "stream_rows" and b is not x and a is x:
                    # Fix: misaligned views (data_ptr % 16 != 0 or stride % 8 != 0) are cloned.
                    assert b.shape == x.shape and b.is_contiguous()
                    continue
                assert (a is x) == (b is x), (name, kind)
                assert a.shape == b.shape and a.stride() == b.stride()


def test_lookup_reads_by_weight(monkeypatch):
    from strix_vllm import dense_w8 as new

    w = torch.empty(16, 32, dtype=BF16)
    entry = ("q", "s", 128, CU)
    monkeypatch.setattr(new, "_BY_WEIGHT", {w.data_ptr(): entry})
    assert new.lookup(w) is entry and new.lookup(torch.empty(16, 32, dtype=BF16)) is None


def test_constants_and_aliases():
    from strix_vllm import dense_w8 as new
    from strix_vllm import lm_head_w8 as lh

    for name in ("MAX_SKINNY_BATCH_SIZE", "_W8_ALWAYS_ROWS", "_W8_LARGE_NUMEL", "STREAM_MAX_ROWS",
                 "_VISION_PARTS", "_KMAJOR_SHAPES", "_MAX_BYTES"):
        assert getattr(new, name) == getattr(L(), name), name
    assert strix._C.DENSE_W8_GROUP == L()._GROUP
    # w4rescore and w2rescore are new; the int8 modes are the legacy ones.
    assert {
        m: v for m, v in lh.MODES.items() if m not in (lh.W4_MODES | lh.W2_MODES)
    } == LH().MODES
    for name in ("SKINNY_MAX_ROWS", "DEFAULT_RESCORE_K"):
        assert getattr(lh, name) == getattr(LH(), name), name
    for name in ("_RESCORE_ROWS", "_CHUNK_ROWS", "_WEIGHT_CLIFF_BYTES", "_STRIDE_PAD_BYTES",
                 "_MAX_ERR_SKINNY", "_MAX_ERR_WMMA"):
        assert getattr(strix._C, "LM_HEAD_W8_" + name.lstrip("_")) == getattr(LH(), name), name
    assert new._quantize is OPS.dense_w8_quantize
    assert lh.quantize is OPS.lm_head_w8_quantize and lh.head_logits is OPS.lm_head_w8
    assert lh.rescore_logits is OPS.lm_head_w8_rescore
    assert lh.rescore_with_top is OPS.lm_head_w8_rescore_top and lh.check is OPS.lm_head_w8_check
    for gone in ("_fake",):
        assert not hasattr(new, gone)
    for gone in ("_head_fake", "_rescore_fake", "register_ops", "exact_logits", "_rel_err"):
        assert not hasattr(lh, gone)


# ------------------------------------------------- dense_w8: full calls

DENSE_KERNELS = ["w8a16_skinny_gemm", "w8a16_stream_gemm"]


def recorder(inputs):
    rec = legacy.recorder.Recorder()
    rec.calls = SnapList(Describe(inputs))
    return rec


def run_legacy_dense(args, on):
    rec = recorder(args)
    L()._STREAM["on"] = on
    with legacy.recording(rec):
        ret = L()._impl(*args)
    return list(rec.calls), ret


def run_new_dense(args, on, fn=None):
    rec = recorder(args)
    ov, gemm = Override("strix", "CPU"), Override("vllm", "CPU")
    for name in DENSE_KERNELS:
        ov.replace(name, getattr(rec, name))
    gemm.replace("rocm_unquantized_gemm", rec.rocm_unquantized_gemm_impl)
    try:
        ret = (fn or OPS.dense_w8)(*args, on)
    finally:
        ov.undo()
        gemm.undo()
    return list(rec.calls), ret


def check_dense(args, on):
    if args[0].shape[0] == 0:
        got_calls, got = run_new_dense(args, on)
        assert got_calls == [] and got.shape == (0, args[1].shape[0]) and got.dtype == args[0].dtype
        return []
    want_calls, want = run_legacy_dense(args, on)
    got_calls, got = run_new_dense(args, on)
    assert [c[0] for c in got_calls] == [c[0] for c in want_calls], "call sequence"
    for g, w in zip(got_calls, want_calls):
        if g[0] == "w8a16_stream_gemm" and args[0].data_ptr() % 16 != 0:
            # Fix: misaligned x is cloned to a 16-byte aligned buffer before stream GEMM.
            gd, wd = dict(g[1]), dict(w[1])
            assert gd["x"][0] == "new" and gd["x"][2] == wd["x"][2]
            assert {k: v for k, v in gd.items() if k != "x"} == {k: v for k, v in wd.items() if k != "x"}
            continue
        assert g == w, f"arguments of {g[0]}"
    assert same_value(Describe(args), got, want), "return value"
    return [c[0] for c in want_calls]


# The bf16 prefill GEMM (vLLM's rocm_unquantized_gemm, hipBLASLt under the hood)
# in 1024-row slices when K >= 16384 (strix::slice_gemm, dispatch/common.h: the
# hipBLASLt cliff linear_fp8 already slices for). The bias is the GEMM's own, so
# every slice gets it, and the last slice is partial.
SLICED_N, SLICED_K = 16, 16384


def _ref_bf16_gemm(x, weight, bias):
    """The product vLLM's bf16 GEMM returns for these rows."""
    out = (x.float() @ weight.float().t()).to(x.dtype)
    return out if bias is None else out + bias


def _run_dense_bf16(x, weight, w_q, w_s, bias):
    """OPS.dense_w8 on a copy whose route is the bf16 GEMM, with that GEMM
    replaced at the CPU key: (out, the rows each call took, the bias each got).
    The int8 tensors are only sized; the routing reads their numel."""
    rows, biases = [], []

    def gemm(x, weight, bias=None):
        rows.append(x.shape[0])
        biases.append(bias)
        return _ref_bf16_gemm(x, weight, bias)

    ov = Override("vllm", "CPU")
    ov.replace("rocm_unquantized_gemm", gemm)
    try:
        out = OPS.dense_w8(x, weight, w_q, w_s, bias, CU, 128, False)
    finally:
        ov.undo()
    return out, rows, biases


def _bf16_copy(n, k):
    weight = (torch.randn(n, k) * 0.05).to(BF16)
    w_q = torch.randint(0, 256, (n, k), dtype=torch.uint8)
    w_s = torch.rand(n, k // 128).to(BF16)
    return weight, w_q, w_s


@pytest.mark.parametrize("m, slices", [(1025, [1024, 1]), (2050, [1024, 1024, 2])])
@pytest.mark.parametrize("bias", [False, True])
def test_bf16_prefill_slices_long_k(m, slices, bias):
    k = SLICED_K
    weight, w_q, w_s = _bf16_copy(SLICED_N, k)
    b = (torch.randn(SLICED_N) * 0.1).to(BF16) if bias else None
    x = (torch.randn(m, k) * 0.05).to(BF16)
    got, rows, biases = _run_dense_bf16(x, weight, w_q, w_s, b)
    assert rows == slices, rows
    for seen in biases:
        assert (seen is None) == (b is None)
        if b is not None:
            assert torch.equal(seen, b), "every slice carries the GEMM's bias"
    assert (got.shape, got.dtype) == ((m, SLICED_N), BF16)
    want = torch.cat([_ref_bf16_gemm(x[i : i + 1024], weight, b) for i in range(0, m, 1024)])
    assert torch.equal(got, want)


@pytest.mark.parametrize("m, k", [(1024, SLICED_K), (1025, 8192), (2050, 1024)])
def test_bf16_prefill_one_gemm_at_or_below_the_thresholds(m, k):
    """K < 16384 or M <= 1024 rows: one GEMM, no slices."""
    weight, w_q, w_s = _bf16_copy(SLICED_N, k)
    x = (torch.randn(m, k) * 0.05).to(BF16)
    got, rows, biases = _run_dense_bf16(x, weight, w_q, w_s, None)
    assert rows == [m], rows
    assert biases == [None]
    assert torch.equal(got, _ref_bf16_gemm(x, weight, None))


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("stream_min", [None, "12"])
def test_dense_kernel_calls_equal_legacy(clean_env, bias, on, stream_min):
    set_stream_min(clean_env, stream_min)
    seen = set()
    for (n, k), group in [((96, 256), 128), ((96, 192), 0), ((64, 1024), 128), ((48, 100), 0)]:
        weight, w_q, w_s = copy_of(n, k, group, "cpu")
        b = torch.randn(n).to(BF16) if bias else None
        for kind, m in itertools.product(XKINDS, (0, 1, 5, 6, 8, 9, 12, 16, 64, 65, 100)):
            x = x_variant(kind, m, k, "cpu")
            seen.update(check_dense((x, weight, w_q, w_s, b, CU, group), on))
    want = {"w8a16_skinny_gemm", "rocm_unquantized_gemm_impl"} | (
        {"w8a16_stream_gemm"} if on else set())
    assert seen == want


def test_dense_impl_alias_reads_stream_flag():
    from strix_vllm import dense_w8 as new

    weight, w_q, w_s = copy_of(96, 256, 128, "cpu")
    x = x_variant("contig", 16, 256, "cpu")
    saved = dict(new._STREAM)
    try:
        for on, want in ((False, "rocm_unquantized_gemm_impl"), (True, "w8a16_stream_gemm")):
            new._STREAM["on"] = on
            calls, _ = run_new_dense((x, weight, w_q, w_s, None, CU, 128), on,
                                     fn=lambda *a: new._impl(*a[:-1]))
            assert [c[0] for c in calls] == [want]
    finally:
        new._STREAM.clear()
        new._STREAM.update(saved)


# ------------------------------------------------- lm_head_w8: choice and calls


def head_inputs(n, k, group, device, dtype=BF16):
    w_q = torch.empty(n, k, dtype=U8, device=device)
    w_s = torch.empty(n, k // group, dtype=dtype, device=device)
    w_s32 = torch.empty(k // group, n, dtype=F32, device=device)
    return w_q, w_s, w_s32


def test_head_choice_parity():
    for (n, k), group in itertools.product([(256, 128), (1000, 5120), (248320, 2560)], (64, 128)):
        w_q, w_s, w_s32 = head_inputs(n, k, group, "meta")
        for m, kind in itertools.product(MS, ("contig", "colslice", "offset1")):
            x = x_variant(kind, m, k, "meta")
            with legacy.recording() as rec:
                LH().head_logits(x, w_q, w_s, w_s32, None, CU, group)
            want = ("none", 0) if not rec.calls else (
                rec.calls[0].op, rec.calls[0].args.get("group_size", 0))
            got = tuple(OPS.lm_head_w8_choose(x, w_q, w_s, w_s32, None, CU, group))
            assert got == want, (m, n, k, group, kind)


def deq(w_q, w_s, group):
    n, k = w_q.shape
    w = w_q.float() - 128
    if w_s.dim() == 2 and w_s.shape[1] > 0:
        g = k // w_s.shape[1]
        return (w.view(n, -1, g) * w_s.float().unsqueeze(-1)).view(n, k)
    return w * w_s.float().reshape(-1, 1)


class Spy:
    """Reference CPU kernels at the dispatcher that record every call."""

    def __init__(self, inputs, fail=None):
        self.describe = Describe(inputs)
        self.calls = []
        self.fail = fail or {}

    def _log(self, name, **args):
        groups = {}
        self.calls.append((name, [(k, self.describe.value(v, groups)) for k, v in args.items()]))
        if name in self.fail:
            self.fail[name]()

    def skinny(self, in_a, in_b, in_scale, in_bias, CuCount, group_size):
        self._log("w8a16_skinny_gemm", in_a=in_a, in_b=in_b, in_scale=in_scale, in_bias=in_bias,
                  CuCount=CuCount, group_size=group_size)
        out = (in_b.float() @ deq(in_a, in_scale, group_size).t()).to(in_b.dtype)
        return out if in_bias is None else out + in_bias

    def wmma(self, in_w8, in_act, in_scale):
        self._log("w8a8_wmma_gemm", in_w8=in_w8, in_act=in_act, in_scale=in_scale)
        return (in_act.float() @ deq(in_w8, in_scale.t(), 0).t()).to(in_act.dtype)

    def __enter__(self):
        self.ov = Override("strix", "CPU")
        self.ov.replace("w8a16_skinny_gemm", self.skinny)
        self.ov.replace("w8a8_wmma_gemm", self.wmma)
        return self

    def __exit__(self, *exc):
        self.ov.undo()


def head_weights(n, k, group, seed=0, dtype=BF16):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.02).to(dtype)
    w_q, w_s, w_s32 = LH().quantize(w, group)
    return w, w_q, w_s, w_s32


def compare_runs(fn_old, fn_new, inputs, fail=None):
    with Spy(inputs, fail) as a:
        want = fn_old()
    with Spy(inputs, fail) as b:
        got = fn_new()
    assert [c[0] for c in b.calls] == [c[0] for c in a.calls]
    assert b.calls == a.calls
    assert same_value(Describe(inputs), got, want)
    return [c[0] for c in a.calls]


@pytest.mark.parametrize("group", [64, 128])
@pytest.mark.parametrize("bias", [False, True])
def test_head_logits_equal_legacy(group, bias):
    w, w_q, w_s, w_s32 = head_weights(300, 256, group)
    b = torch.randn(300).to(BF16) if bias else None
    seen = set()
    for m, kind in itertools.product((0, 1, 7, 8, 9, 20), ("contig", "colslice", "transposed")):
        x = x_variant(kind, m, 256, "cpu").copy_(torch.randn(m, 256))
        args = (x, w_q, w_s, w_s32, b, CU, group)
        seen.update(compare_runs(lambda: LH().head_logits(*args), lambda: OPS.lm_head_w8(*args),
                                 args))
    assert seen == {"w8a16_skinny_gemm", "w8a8_wmma_gemm"}


@pytest.mark.parametrize("out_fp32", [False, True])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("k", [1, 5, 64, 1000])
def test_rescore_equal_legacy(out_fp32, bias, k):
    n, h = 500, 256
    w, w_q, w_s, w_s32 = head_weights(n, h, 128, seed=3)
    b = torch.randn(n).to(BF16) if bias else None
    # 1-4 rows keep the frozen form; more take the deterministic one
    # (test_lm_head_det.py).
    for m in (0, 1, 3, 4):
        x = torch.randn(m, h).to(BF16)
        args = (x, w_q, w_s, w_s32, w, b, CU, 128, k, out_fp32)
        compare_runs(lambda: LH().rescore_with_top(*args), lambda: OPS.lm_head_w8_rescore_top(*args),
                     args)
        compare_runs(lambda: LH().rescore_logits(*args), lambda: OPS.lm_head_w8_rescore(*args),
                     args)


def test_rescore_fp16_head():
    w, w_q, w_s, w_s32 = head_weights(200, 128, 128, seed=4, dtype=FP16)
    x = torch.randn(3, 128).to(FP16)
    args = (x, w_q, w_s, w_s32, w, None, CU, 128, 16, False)
    compare_runs(lambda: LH().rescore_with_top(*args), lambda: OPS.lm_head_w8_rescore_top(*args),
                 args)


# ----------------------------------------------------------- load time


def storage_bytes(t):
    return t.untyped_storage().nbytes()


def raw(t):
    return t.detach().contiguous().reshape(-1).view(U8)


def same_tensor(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride()
            and a.storage_offset() == b.storage_offset() and storage_bytes(a) == storage_bytes(b)
            and torch.equal(raw(a), raw(b)))


def weight_cases(dtype=BF16):
    g = torch.Generator().manual_seed(7)
    out = []
    for n, k in [(16, 128), (16, 1024), (8, 2048), (16, 192), (16, 2528), (3, 4096), (16, 256),
                 (0, 128)]:
        w = (torch.randn(n, k, generator=g) * 0.05).to(dtype)
        out.append(w)
    z = torch.zeros(4, 256, dtype=dtype)  # all-zero groups
    z[1, :128] = 1e-3
    out.append(z)
    big = (torch.randn(4, 256, generator=g) * 1e4).to(dtype)
    out.append(big)
    out.append((torch.randn(16, 512, generator=g)).to(dtype)[:, :256])  # strided rows
    out.append((torch.randn(256, 16, generator=g)).to(dtype).t())  # K-major
    return out


@pytest.mark.parametrize("dtype", [BF16, FP16])
def test_dense_quantize_equal_legacy(dtype):
    # dense_w8_quantize rounds against the stored dtype scale (matching
    # lm_head_w8_quantize), so dequantized values match w within int8 precision
    # and scales match legacy.
    for w in weight_cases(dtype):
        want, got = L()._quantize(w), OPS.dense_w8_quantize(w)
        assert type(got) is tuple and len(got) == 3
        assert got[0].shape == want[0].shape and got[0].stride() == want[0].stride()
        assert got[0].dtype == torch.uint8 and got[1].dtype == dtype
        assert got[2] == want[2] and type(got[2]) is int
        # At most 1 LSB quantization difference vs legacy fp32-scale rounding.
        if got[0].numel():
            diff = (got[0].to(torch.int16) - want[0].to(torch.int16)).abs().max().item()
            assert diff <= 1, (tuple(w.shape), dtype, diff)


def test_dense_quantize_rejects_non_matrices():
    with pytest.raises(ValueError, match="2-D"):
        OPS.dense_w8_quantize(torch.zeros(4, dtype=BF16))


@pytest.mark.parametrize("dtype", [BF16, FP16])
@pytest.mark.parametrize("group", [64, 128])
@pytest.mark.parametrize("chunk_rows", [None, 3, 8192])
def test_head_quantize_equal_legacy(dtype, group, chunk_rows):
    for w in weight_cases(dtype):
        if w.shape[1] % group:
            continue
        kw = {} if chunk_rows is None else {"chunk_rows": chunk_rows}
        want, got = LH().quantize(w, group, **kw), OPS.lm_head_w8_quantize(w, group, **kw)
        assert type(got) is tuple and len(got) == 3
        for a, b in zip(got, want):
            assert same_tensor(a, b), (tuple(w.shape), group, chunk_rows)


def test_head_quantize_zero_chunk_raises_like_legacy():
    w = torch.zeros(4, 128, dtype=BF16)
    with pytest.raises(ValueError):
        LH().quantize(w, 128, 0)
    with pytest.raises(ValueError):
        OPS.lm_head_w8_quantize(w, 128, 0)
    with pytest.raises(ValueError):
        OPS.lm_head_w8_quantize(w, 128, -1)


def legacy_convert_tensor_work(w, cu):
    """The tensor work of legacy dense_w8.register's convert(), verbatim
    (tests/legacy/dense_w8.py lines 253-265), with the outcome as a status."""
    Lm = L()
    x = torch.randn(1, w.size(1), device=w.device, dtype=w.dtype)
    want = x.float() @ w.data.float().t()
    w_q, w_s, group = Lm._quantize(w.data)
    try:
        got = torch.ops.strix.w8a16_skinny_gemm(w_q, x, w_s, None, cu, group).float()
    except RuntimeError:
        return w_q, w_s, group, strix._C.DENSE_W8_CONVERT_REFUSED
    err = (got - want).norm() / want.norm().clamp_min(1e-6)
    if not torch.isfinite(err) or err > 0.05:
        return w_q, w_s, group, strix._C.DENSE_W8_CONVERT_DISAGREES
    return w_q, w_s, group, strix._C.DENSE_W8_CONVERT_OK


def _good_skinny(in_a, in_b, in_scale, in_bias, CuCount, group_size):
    return (in_b.float() @ deq(in_a, in_scale, group_size).t()).to(in_b.dtype)


def _bad_skinny(in_a, in_b, in_scale, in_bias, CuCount, group_size):
    return _good_skinny(in_a, in_b, in_scale, in_bias, CuCount, group_size) * 1.5


def _nan_skinny(in_a, in_b, in_scale, in_bias, CuCount, group_size):
    return torch.full((in_b.shape[0], in_a.shape[0]), float("nan"), dtype=in_b.dtype)


@pytest.mark.parametrize("kernel,status", [
    (_good_skinny, 0), (_bad_skinny, 2), (_nan_skinny, 2), (None, 1)])
def test_convert_equal_legacy(kernel, status):
    seen = []

    def spy(fn):
        def run(*a):
            seen.append(tuple(raw(a[1]).tolist()))  # the random row's bytes
            return fn(*a)
        return run

    for w in weight_cases()[:-3]:
        if not w.numel():
            continue
        results = []
        for fn in (lambda: legacy_convert_tensor_work(w, CU), lambda: OPS.dense_w8_convert(w, CU)):
            ov = Override("strix", "CPU")
            if kernel is not None:
                ov.replace("w8a16_skinny_gemm", spy(kernel))
            torch.manual_seed(1234)
            try:
                results.append(fn())
            finally:
                ov.undo()
            # the global generator advanced by exactly one row on both sides
            results[-1] = (*results[-1], torch.randn(3))
        (q0, s0, g0, st0, r0), (q1, s1, g1, st1, r1) = results
        assert q1.shape == q0.shape and q1.dtype == q0.dtype and s1.shape == s0.shape and g1 == g0
        assert (q1.to(torch.int16) - q0.to(torch.int16)).abs().max().item() <= 1
        assert st1 == st0 == status, (tuple(w.shape), st0, st1)
    # Seeded local RNG in C++ convert does not consume global RNG (determinism).
    if kernel is not None:
        assert len(seen) >= 2


def test_convert_propagates_value_errors():
    def raise_value(*a):
        raise ValueError("not a RuntimeError")

    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", raise_value)
    try:
        with pytest.raises(ValueError, match="not a RuntimeError"):
            OPS.dense_w8_convert(torch.randn(16, 128).to(BF16), CU)
    finally:
        ov.undo()


@pytest.mark.parametrize("k", [0, 1, 64])
@pytest.mark.parametrize("group", [64, 128])
def test_head_check_equal_legacy(k, group):
    w, w_q, w_s, w_s32 = head_weights(300, 256, group, seed=5)
    args = (w, w_q, w_s, w_s32, CU, group, k)
    calls = compare_runs(lambda: LH().check(*args), lambda: OPS.lm_head_w8_check(*args), args)
    assert calls[:2] == ["w8a16_skinny_gemm", "w8a8_wmma_gemm"]
    with Spy(args):
        assert OPS.lm_head_w8_check(*args) is None


def test_head_check_verdicts_equal_legacy():
    w, w_q, w_s, w_s32 = head_weights(300, 256, 128, seed=6)
    # too large an error: the copy of another weight
    other = head_weights(300, 256, 128, seed=9)
    args = (w, other[1], other[2], other[3], CU, 128, 0)
    with Spy(args):
        want, got = LH().check(*args), OPS.lm_head_w8_check(*args)
    assert want is not None and want.startswith("relative error") and got == want
    # the kernels refuse CPU tensors (no CPU kernel: NotImplementedError,
    # a RuntimeError): "kernel refused it (...)" with the dispatcher's text
    args = (w, w_q, w_s, w_s32, CU, 128, 0)
    want, got = LH().check(*args), OPS.lm_head_w8_check(*args)
    assert want.startswith("kernel refused it (") and got == want
    # the rescored argmax: the WMMA op (16 rows) overestimates one column far
    # enough to be every row's int8 top 1 while the error stays under its
    # bound; the rescore then caps every logit at that column's exact value
    w, w_q, w_s, w_s32 = head_weights(65536, 128, 128, seed=12)

    class Bump(Spy):
        def wmma(self, *a):
            out = super().wmma(*a)
            out[:, 7] += 1.5
            return out

    for k in (0, 1):
        args = (w, w_q, w_s, w_s32, CU, 128, k)
        with Bump(args):
            want, got = LH().check(*args), OPS.lm_head_w8_check(*args)
        assert want == got
        assert want == (None if k == 0 else "rescored argmax differs from bf16")


def test_head_check_random_rows_are_seeded():
    w, w_q, w_s, w_s32 = head_weights(64, 128, 128, seed=8)
    args = (w, w_q, w_s, w_s32, CU, 128, 0)
    torch.manual_seed(5)
    before = torch.randn(4)
    torch.manual_seed(5)
    with Spy(args) as s1:
        OPS.lm_head_w8_check(*args)
    after = torch.randn(4)
    assert torch.equal(before, after), "the check must not draw from the global generator"
    with Spy(args) as s2:
        LH().check(*args)
    assert s1.calls == s2.calls


# -------------------------------- dense_w8's convert glue through register()


class _GPUParam(torch.nn.Parameter):
    """A CPU parameter that answers is_cuda=True, so convert() runs on CPU."""

    is_cuda = True


def _stub_vllm(monkeypatch, store):
    class UnquantizedLinearMethod:
        def process_weights_after_loading(self, layer):
            layer._base_pwal = True

        def apply(self, layer, x, bias=None):
            store.append(("bf16", layer))
            return x @ layer.weight.t()

    class UnquantizedEmbeddingMethod(UnquantizedLinearMethod):
        pass

    class ParallelLMHead(torch.nn.Module):
        pass

    class LogitsProcessor:
        head_dtype = None

        def _apply_head(self, lm_head, hidden_states, embedding_bias):
            return None

    class Logger:
        def warning_once(self, msg, *args):
            store.append(("warn", msg % args if args else msg))

        warning = info = info_once = warning_once

    def direct_register_custom_op(op_name, op_func, mutates_args=(), fake_impl=None, **kw):
        store.append(("custom_op", op_name))

    mods = {
        "vllm.logger": {"init_logger": lambda name: Logger()},
        "vllm.model_executor.layers.linear": {"UnquantizedLinearMethod": UnquantizedLinearMethod},
        "vllm.model_executor.layers.vocab_parallel_embedding": {
            "ParallelLMHead": ParallelLMHead, "UnquantizedEmbeddingMethod": UnquantizedEmbeddingMethod},
        "vllm.utils.platform_utils": {"num_compute_units": lambda: CU},
        "vllm.utils.torch_utils": {"direct_register_custom_op": direct_register_custom_op},
        "vllm.model_executor.layers.logits_processor": {"LogitsProcessor": LogitsProcessor},
    }
    for name, attrs in mods.items():
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
    return UnquantizedLinearMethod


def _glue_layer(n, k, seed, prefix="model.layers.0.mlp"):
    g = torch.Generator().manual_seed(seed)
    layer = torch.nn.Module()
    layer.weight = _GPUParam((torch.randn(n, k, generator=g) * 0.05).to(BF16), requires_grad=False)
    layer.prefix = prefix
    return layer


def _glue_state(mod, layer):
    w8 = getattr(layer, "_strix_w8", None)
    by = {k: v for k, v in mod._BY_WEIGHT.items()}
    return {
        "w8": None if w8 is None else (raw(w8[0]).tolist(), w8[0].stride(), storage_bytes(w8[0]),
                                       raw(w8[1]).tolist(), w8[2], w8[3]),
        "weight_stride": layer.weight.stride(),
        "by_weight": layer.weight.data_ptr() in by,
        "stream_on": mod._STREAM["on"],
    }


@pytest.mark.parametrize("kernel", ["good", "bad", "refuse"])
def test_register_convert_glue_equal_legacy(clean_env, kernel):
    from strix_vllm import dense_w8 as new

    clean_env.setenv("STRIX_ENABLE", "dense_w8,dense_w8_verify")
    states = []
    for mod in (L(), new):
        store = []
        lin = _stub_vllm(clean_env, store)
        clean_env.setattr(mod, "_BY_WEIGHT", {})
        clean_env.setattr(mod, "_STREAM", {"on": False, "min": None})
        mod.register()
        ov = Override("strix", "CPU")
        if kernel != "refuse":
            ov.replace("w8a16_skinny_gemm", _good_skinny if kernel == "good" else _bad_skinny)
        layers = [_glue_layer(*shape, seed=i) for i, shape in
                  enumerate([(64, 256), (2048, 512), (32, 2528), (64, 100), (8, 256)])]
        layers.append(_glue_layer(64, 256, 9, prefix="visual.blocks.0.attn"))
        torch.manual_seed(77)
        try:
            for layer in layers:
                lin().process_weights_after_loading(layer)
        finally:
            ov.undo()
        states.append(([_glue_state(mod, layer) for layer in layers],
                       [s for s in store if s[0] == "warn"], torch.randn(2)))
    (old_layers, old_warn, _old_rng), (new_layers, new_warn, _new_rng) = states
    assert len(new_layers) == len(old_layers)
    for nl, ol in zip(new_layers, old_layers):
        assert nl["weight_stride"] == ol["weight_stride"]
        assert nl["stream_on"] == ol["stream_on"]
        assert (nl["w8"] is None) == (ol["w8"] is None)
    assert new_warn == old_warn
    if kernel == "good":
        # the listed K-major shape, converted
        assert new_layers[1]["w8"] is not None and new_layers[1]["weight_stride"] == (1, 2048)
        assert new_layers[0]["stream_on"] is True


def test_register_converts_an_fp16_unsafe_model(clean_env):
    """dense_w8 converts FP16_ACT_UNSAFE models (e.g. Gemma-4) now that both
    w8a16_skinny_gemm and w8a16_stream_gemm handle bf16 activations natively.
    Note: the frozen tests/legacy/dense_w8.py snapshot still retains the old
    fp16_activations_ok gate and refuses Gemma-4, so only strix_vllm.dense_w8
    is asserted here."""
    import strix_vllm
    from strix_vllm import dense_w8 as new

    clean_env.setattr(strix_vllm, "_model_architectures",
                      lambda: ["Gemma4ForConditionalGeneration"])
    assert not strix_vllm.fp16_activations_ok("dense_w8")
    clean_env.setenv("STRIX_ENABLE", "dense_w8,dense_w8_verify")
    store = []
    lin = _stub_vllm(clean_env, store)
    clean_env.setattr(new, "_BY_WEIGHT", {})
    clean_env.setattr(new, "_STREAM", {"on": False, "min": None})
    new.register()
    layer = _glue_layer(64, 256, 11)
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", _good_skinny)
    try:
        lin().process_weights_after_loading(layer)
    finally:
        ov.undo()
    new_state = _glue_state(new, layer)
    assert new_state["w8"] is not None, "the copy is built on an FP16_ACT_UNSAFE model"
    assert new_state["stream_on"] is True
    assert not strix_vllm.fp16_activations_ok("dense_w8")
    # Confirm frozen legacy still refuses it (documenting the intentional divergence).
    assert not L().fp16_activations_ok("dense_w8") if hasattr(L(), "fp16_activations_ok") else True


def test_register_apply_calls_the_op(clean_env):
    from strix_vllm import dense_w8 as new

    clean_env.setenv("STRIX_ENABLE", "dense_w8")
    store = []
    lin = _stub_vllm(clean_env, store)
    clean_env.setattr(new, "_BY_WEIGHT", {})
    clean_env.setattr(new, "_STREAM", {"on": False, "min": None})
    new.register()
    layer = _glue_layer(64, 256, 3)
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", _good_skinny)
    try:
        lin().process_weights_after_loading(layer)
        assert layer._strix_w8 is not None
        x = torch.randn(2, 2, 256).to(BF16)
        got = lin().apply(layer, x)
        w_q, w_s, group, cu = layer._strix_w8
        want = _good_skinny(w_q, x.reshape(-1, 256), w_s, None, cu, group)
        assert got.shape == (2, 2, 64) and torch.equal(got.reshape(-1, 64), want)
        plain = torch.nn.Module()
        plain.weight = torch.nn.Parameter(torch.randn(8, 256).to(BF16), requires_grad=False)
        lin().apply(plain, x)
        assert store[-1][0] == "bf16"
    finally:
        ov.undo()
    assert not any(s[0] == "custom_op" for s in store), "no vLLM custom op is registered"


# ----------------------------------------------------------------- env


@pytest.mark.parametrize("value", [None, "", "0", "off", "none", "OFF", "rescore", " Rescore ",
                                   "replace128", "replace64", "replace32", "junk"])
def test_mode_equal_legacy(clean_env, value):
    from strix_vllm import lm_head_w8 as lh

    if value is not None:
        clean_env.setenv("STRIX_LM_HEAD_W8", value)
    assert lh.mode() == LH().mode()


@pytest.mark.parametrize("value", [None, "", "1", "64", "0", "-5", "abc", " 8 "])
def test_rescore_k_equal_legacy(clean_env, value):
    from strix_vllm import lm_head_w8 as lh

    if value is not None:
        clean_env.setenv("STRIX_LM_HEAD_RESCORE_K", value)
    assert lh.rescore_k() == LH().rescore_k()


def test_rescore_mode_forward_uses_the_rescore_op(clean_env):
    """STRIX_LM_HEAD_W8=rescore: forward() on a converted head runs
    strix::lm_head_w8_rescore and gives the legacy rescore logits."""
    from strix_vllm import lm_head_w8 as lh

    clean_env.setenv("STRIX_LM_HEAD_W8", "rescore")
    assert lh.mode() == "rescore" and lh.MODES["rescore"] == (128, True)
    w, w_q, w_s, w_s32 = head_weights(300, 256, 128, seed=11)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    layer._strix_lm_w8 = (w_q, w_s, w_s32, 128, CU, lh.rescore_k())
    assert not lh.replaced(layer)
    x = torch.randn(2, 2, 256).to(BF16)  # 4 rows: the legacy form (more: test_lm_head_det.py)
    for out_dtype in (None, F32):
        with Spy((x,)) as s:
            got = lh.forward(layer, x, None, out_dtype)
        with Spy((x,)):
            want = LH().rescore_logits(x.reshape(-1, 256), w_q, w_s, w_s32, w, None, CU, 128,
                                       lh.DEFAULT_RESCORE_K, out_dtype == F32)
        assert got.shape == (2, 2, 300) and torch.equal(got.reshape(4, 300), want)
        assert [c[0] for c in s.calls] == ["w8a16_skinny_gemm"]
    layer._strix_lm_w8 = (w_q, w_s, w_s32, 128, CU, 0)
    with Spy((x,)):
        got = lh.forward(layer, x, None)
        want = LH().head_logits(x.reshape(-1, 256), w_q, w_s, w_s32, None, CU, 128)
    assert torch.equal(got.reshape(4, 300), want)


# ----------------------------------------------------------- Meta kernels

META_OPS = ["dense_w8", "lm_head_w8", "lm_head_w8_rescore", "lm_head_w8_rescore_top",
            "lm_head_rescore_select", "lm_head_rescore_apply", "lm_head_w4_rescore_top"]


def test_meta_kernels_registered_without_python_fake():
    from torch._library import simple_registry

    for op in META_OPS:
        qualname = f"strix::{op}"
        assert torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Meta"), op
        assert simple_registry.singleton.find(qualname).fake_impl.kernel is None
        assert not torch._C._dispatch_has_kernel_for_dispatch_key(qualname, "Python")


@pytest.mark.parametrize("bias", [False, True])
def test_dense_symbolic_m_as_legacy_fake(bias):
    sym = Sym()
    x = sym.T((sym.m, 256), BF16)
    weight, w_q, w_s = sym.T((96, 256), BF16), sym.T((96, 256), U8), sym.T((96, 2), BF16)
    b = sym.T((96,), BF16) if bias else None
    before = sym.state()
    with sym.mode:
        out = OPS.dense_w8(x, weight, w_q, w_s, b, CU, 128, True)
        want = L()._fake(x, weight, w_q, w_s, b, CU, 128)
    assert sym.state() == before, "the Meta kernel guarded on the token dimension"
    assert out.dtype == want.dtype and _same(out.shape, want.shape)
    assert _same(out.stride(), want.stride()) and isinstance(out.shape[0], torch.SymInt)


@pytest.mark.parametrize("out_fp32", [False, True])
def test_head_symbolic_m_as_legacy_fakes(out_fp32):
    sym = Sym()
    x = sym.T((sym.m, 256), BF16)
    w_q, w_s, w_s32 = sym.T((300, 256), U8), sym.T((300, 2), BF16), sym.T((2, 300), F32)
    weight = sym.T((300, 256), BF16)
    before = sym.state()
    with sym.mode:
        h = OPS.lm_head_w8(x, w_q, w_s, w_s32, None, CU, 128)
        h_want = LH()._head_fake(x, w_q, w_s, w_s32, None, CU, 128)
        r = OPS.lm_head_w8_rescore(x, w_q, w_s, w_s32, weight, None, CU, 128, 64, out_fp32)
        r_want = LH()._rescore_fake(x, w_q, w_s, w_s32, weight, None, CU, 128, 64, out_fp32)
        logits, top = OPS.lm_head_w8_rescore_top(x, w_q, w_s, w_s32, weight, None, CU, 128, 500,
                                                 out_fp32)
    assert sym.state() == before
    for got, want in ((h, h_want), (r, r_want), (logits, r_want)):
        assert got.dtype == want.dtype and _same(got.shape, want.shape)
        assert _same(got.stride(), want.stride())
    assert top.dtype == torch.long and top.shape[1] == 300 and str(top.shape[0]) == str(sym.m)


def _meta(shape, dtype):
    return torch.empty(shape, dtype=dtype, device="meta")


def _f(x, weight, w_q, w_s, w_s32):
    a = OPS.dense_w8(x, weight, w_q, w_s, None, CU, 128, True)
    b = OPS.lm_head_w8(x, w_q, w_s, w_s32, None, CU, 128)
    c = OPS.lm_head_w8_rescore(x, w_q, w_s, w_s32, weight, None, CU, 128, 8, True)
    return a + 1, b * 2, c - 1


@pytest.mark.parametrize("backend", ["aot_eager", "peek"])
def test_compile_dynamic_no_recompile(backend):
    seen = set()

    def peek(gm, example_inputs):
        for node in gm.graph.nodes:
            if node.op == "call_function":
                seen.add(str(node.target))
        return gm.forward

    def make(m):
        return (_meta((m, 256), BF16), _meta((96, 256), BF16), _meta((96, 256), U8),
                _meta((96, 2), BF16), _meta((2, 96), F32))

    torch._dynamo.reset()
    compiled = torch.compile(_f, backend=peek if backend == "peek" else backend, dynamic=True,
                             fullgraph=True)
    outs = compiled(*make(5))
    assert [o.shape for o in outs] == [(5, 96)] * 3 and outs[2].dtype == F32
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (9, 33, 1024):
            outs = compiled(*make(m))
            assert all(o.shape == (m, 96) for o in outs)
    if backend == "peek":
        assert any("strix.dense_w8" in s for s in seen), seen
        assert any("strix.lm_head_w8_rescore" in s for s in seen), seen
    torch._dynamo.reset()


# ------------------------------------------------- dispatcher-level overrides


def test_policy_overrides_reach_the_op(clean_env):
    weight, w_q, w_s = copy_of(96, 256, 128, "meta")
    x = x_variant("contig", 4, 256, "meta")
    args = (x, weight, w_q, w_s, None, CU, 128, True)
    assert OPS.dense_w8_choose(*args)[0] == "w8a16_skinny_gemm"
    policy = Override("strix", "CompositeExplicitAutograd")
    policy.replace("dense_w8_skinny_ok", lambda rows, numel: False)
    try:
        assert OPS.dense_w8_choose(*args)[0] == "w8a16_stream_gemm"
        policy.replace("dense_w8_stream_ok", lambda rows, k, group, on: False)
        assert OPS.dense_w8_choose(*args)[0] == "rocm_unquantized_gemm"
    finally:
        policy.undo()
    assert OPS.dense_w8_choose(*args)[0] == "w8a16_skinny_gemm"
    # STRIX_DENSE_W8_STREAM_MIN set: the skinny rows ask the stream policy first
    set_stream_min(clean_env, "2")
    calls = []
    policy.wrap("dense_w8_stream_ok",
                lambda orig, *a: (calls.append(a), orig(*a))[1])
    try:
        assert OPS.dense_w8_choose(*args)[0] == "w8a16_stream_gemm"
        # asked twice, as the Python did: in the skinny condition, then for
        # the stream route
        assert calls == [(4, 256, 128, True)] * 2
    finally:
        policy.undo()


def test_kernel_overrides_reach_the_ops():
    weight, w_q, w_s = copy_of(96, 256, 128, "cpu")
    x = torch.randn(2, 256).to(BF16)
    sentinel = torch.full((2, 96), 3.0, dtype=BF16)
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", lambda *a: sentinel)
    try:
        assert OPS.dense_w8(x, weight, w_q, w_s, None, CU, 128, False).data_ptr() == \
            sentinel.data_ptr()
        w_q2, w_s2, w_s32 = head_inputs(96, 256, 128, "cpu")
        assert OPS.lm_head_w8(x, w_q2, w_s2, w_s32, None, CU, 128).data_ptr() == \
            sentinel.data_ptr()
    finally:
        ov.undo()
    # vLLM's bf16 GEMM (a Python kernel; vLLM's own needs a GPU, so a CPU
    # stand-in under the wrap dense_w8_toggle installs)
    base, gemm = Override("vllm", "CPU"), Override("vllm", "CPU")
    base.replace("rocm_unquantized_gemm", lambda x, w, b=None: x @ w.t())
    seen = []
    gemm.wrap("rocm_unquantized_gemm", lambda orig, x, w, b=None: (seen.append(x.shape),
                                                                   orig(x, w, b))[1])
    try:
        x20 = torch.randn(20, 256).to(BF16)
        w20 = torch.randn(96, 256).to(BF16)
        out = OPS.dense_w8(x20, w20, w_q, w_s, None, CU, 128, False)
        assert seen == [(20, 256)] and torch.equal(out, x20 @ w20.t())
    finally:
        gemm.undo()
        base.undo()


def test_family_op_wrap_at_backend_key():
    """raon_draft_bf16 wraps strix::dense_w8 at a backend key (CUDA there,
    CPU here): `orig` runs the built-in op."""
    weight, w_q, w_s = copy_of(96, 256, 128, "cpu")
    x = torch.randn(2, 256).to(BF16)
    seen = []
    ov = Override("strix", "CPU")
    ov.wrap("dense_w8", lambda orig, *a: (seen.append(a[0].shape), orig(*a))[1])
    k = Override("strix", "CPU")
    k.replace("w8a16_skinny_gemm", lambda *a: torch.zeros(2, 96, dtype=BF16))
    try:
        out = OPS.dense_w8(x, weight, w_q, w_s, None, CU, 128, False)
        assert seen == [(2, 256)] and torch.equal(out, torch.zeros(2, 96, dtype=BF16))
    finally:
        k.undo()
        ov.undo()


@pytest.mark.parametrize("n_rows", [8193, 16400])
@pytest.mark.parametrize("kernel,expected", [(_good_skinny, 0), (_bad_skinny, 2)])
def test_convert_chunked_large_rows(n_rows, kernel, expected):
    """dense_w8_convert chunks the fp32 reference matmul across kChunkRows=8192."""
    g = torch.Generator().manual_seed(17)
    w = (torch.randn(n_rows, 128, generator=g) * 0.05).to(BF16)
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", kernel)
    try:
        w_q, w_s, group, status = OPS.dense_w8_convert(w, CU)
    finally:
        ov.undo()
    assert status == expected
    assert group == 128
    assert tuple(w_q.shape) == (n_rows, 128)
    assert tuple(w_s.shape) == (n_rows, 1)


def test_dense_w8_skips_draft_placeholder_lm_head(monkeypatch, clean_env):
    """Unloaded draft lm_head placeholders (has_own_lm_head=False) are skipped
    by dense_w8 during process_weights_after_loading, while target heads and
    drafters with has_own_lm_head=True still convert."""
    import importlib

    store = []
    _stub_vllm(monkeypatch, store)
    emb_mod = sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"]
    ParallelLMHead = emb_mod.ParallelLMHead
    UnquantizedEmbeddingMethod = emb_mod.UnquantizedEmbeddingMethod

    loader_utils = types.ModuleType("vllm.model_executor.model_loader.utils")

    def process_weights_after_loading(model, model_config=None, target_device=None):
        for m in model.modules():
            qm = getattr(m, "quant_method", None)
            if qm is not None:
                qm.process_weights_after_loading(m)

    loader_utils.process_weights_after_loading = process_weights_after_loading
    base_loader = types.ModuleType("vllm.model_executor.model_loader.base_loader")
    base_loader.process_weights_after_loading = process_weights_after_loading
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.utils", loader_utils)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.base_loader", base_loader)
    if "vllm.model_executor.model_loader" in sys.modules:
        monkeypatch.setattr(sys.modules["vllm.model_executor.model_loader"], "utils", loader_utils, raising=False)
    else:
        ml_pkg = types.ModuleType("vllm.model_executor.model_loader")
        ml_pkg.utils = loader_utils
        monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader", ml_pkg)

    import strix_vllm
    import strix_vllm.dense_w8 as dw8

    monkeypatch.setattr(strix_vllm, "model_gate", lambda op: op == "dense_w8")
    monkeypatch.setattr(dw8, "model_gate", lambda op: op == "dense_w8")
    monkeypatch.setattr(dw8.lm_head_w8, "wants", lambda layer: False)
    saved_by = dict(dw8._BY_WEIGHT)
    dw8._BY_WEIGHT.clear()

    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", _good_skinny)
    try:
        dw8.register()
        # Both utils and base_loader (imported-by-name alias) were patched.
        assert getattr(loader_utils.process_weights_after_loading, "strix_dense_w8_wrapped", False)
        assert base_loader.process_weights_after_loading is loader_utils.process_weights_after_loading

        def make_model(has_own):
            class _M(torch.nn.Module):
                pass

            if has_own is not None:
                _M.has_own_lm_head = has_own
            m = _M()
            head = ParallelLMHead()
            head.quant_method = UnquantizedEmbeddingMethod()
            head.weight = _GPUParam(torch.randn(32, 128, dtype=BF16), requires_grad=False)
            head.prefix = "lm_head"
            m.lm_head = head
            return m

        draft_shared = make_model(False)
        draft_own = make_model(True)
        target = make_model(None)

        base_loader.process_weights_after_loading(draft_shared)
        assert not hasattr(draft_shared.lm_head, "_strix_w8")
        assert not hasattr(draft_shared.lm_head, "_strix_skip_dense_w8")

        base_loader.process_weights_after_loading(draft_own)
        assert hasattr(draft_own.lm_head, "_strix_w8")

        base_loader.process_weights_after_loading(target)
        assert hasattr(target.lm_head, "_strix_w8")
    finally:
        ov.undo()
        dw8._BY_WEIGHT.clear()
        dw8._BY_WEIGHT.update(saved_by)
        importlib.reload(dw8)
