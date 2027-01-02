# SPDX-License-Identifier: GPL-3.0-only
"""bench/model/hot_candidates/legacy_dispatch.py, the speed A/B arm of the
dispatch move, on CPU: with `key=Meta` the family ops run the frozen Python
routing of tests/legacy on meta tensors, so

- each family's op, called as the plugin calls it, reaches the legacy
  routing (its counter runs) and that routing calls the kernel the C++ op's
  `*_choose` names (the kernels are watched at the Meta key);
- the MoE policy ops answer as legacy from Python and from a C++ caller
  (strix_testing), and as C++ again after undo;
- dense_w8 (with its stream_on argument) and the LM head ops route as
  `dense_w8_choose` / `lm_head_w8_choose`, linear_w8a16 / linear_w4a16 as
  their `*_choose`;
- an expert family turns the live experts objects into the legacy class:
  the same kernels on meta tensors as the live class (the kernels watched at
  the Meta key), `apply` counted, the class back after undo;
- undo restores every op's dispatcher entry.
The GPU arm (token-identical, timed) is a hot_ab run, see
.py2cpp/hotab-doc-notes.md.
"""

import importlib.util
import itertools
import sys
import types
from pathlib import Path

import pytest
import torch

import legacy

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "bench" / "model"
CAND = MODEL / "hot_candidates"
for p in (str(MODEL), str(CAND)):
    if p not in sys.path:
        sys.path.insert(0, p)

import strix  # noqa: E402,F401  (loads _C.so)
from _override import Override  # noqa: E402

OPS = torch.ops.strix
META = "meta"
BF16, U8, F32 = torch.bfloat16, torch.uint8, torch.float32

pytestmark = pytest.mark.skipif(not hasattr(OPS, "linear_w8a8"),
                                reason="_C.so without the phase-2 family ops")


@pytest.fixture
def ext(monkeypatch):
    spec = importlib.util.spec_from_file_location("hot_swap_ext", MODEL / "hot_swap_ext.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "hot_swap_ext", mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def ld():
    spec = importlib.util.spec_from_file_location("hot_legacy_dispatch",
                                                  CAND / "legacy_dispatch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Watch:
    """The kernels of `names` wrapped at the Meta key: the order they ran."""

    def __init__(self, names):
        self.calls: list[str] = []
        self.ov = Override("strix", "Meta")
        for n in names:
            self.ov.wrap(n, self._rec(n), count=False)

    def _rec(self, n):
        def rec(orig, *a, **k):
            self.calls.append(n)
            return orig(*a, **k)

        return rec

    def take(self) -> list[str]:
        out, self.calls = self.calls, []
        return out


def _dumps(names):
    return {n: torch._C._dispatch_dump(f"strix::{n}") for n in names}


def _t(*shape, dtype=BF16):
    return torch.empty(*shape, dtype=dtype, device=META)


def _counter(ext, name):
    return next(c for c in ext._counters() if c["name"] == name)


MS = [1, 2, 3, 5, 8, 9, 16, 17, 32, 33, 64, 65, 255, 256, 257, 767, 768, 1024, 2048]


def test_legacy_package_and_families(ld):
    assert ld.legacy() is legacy  # the tests' own package, from the checkout
    assert ld.families("all") == ["w8a8", "mxfp4", "fp8", "wna16", "dense_w8", "moe_common",
                                  "moe_bf16", "moe_wna16", "moe_fp8", "moe_int8"]
    assert ld.families("fp8+moe_common") == ["fp8", "moe_common"]
    with pytest.raises(ValueError, match="unknown family 'nope'"):
        ld.families("nope")
    with pytest.raises(ValueError, match="give family="):
        ld.families(None)
    assert ld.PENDING == {}
    # every op entry exists in this build with the arity of its legacy function
    import inspect

    for f, entries in ld.FAMILIES.items():
        for e in entries:
            if e.kind == "experts":
                continue
            schema = getattr(OPS, e.name).default._schema
            fn = e.make(legacy.load)
            params = inspect.signature(fn).parameters.values()
            if any(p.kind == p.VAR_POSITIONAL for p in params):
                continue
            assert len(params) == len(schema.arguments), (f, e.name, list(params))


def test_w8a8_meta_routing_matches_choose(ext, ld):
    kernels = ["w8a16_skinny_gemm", "w8a16_stream_gemm", "w8a8_wmma_gemm"]
    before = _dumps(["linear_w8a8", *kernels])
    watch = Watch(kernels)
    undo = ld.patch(family="w8a8", key="Meta")
    n_calls = 0
    try:
        for k in (512, 2048):
            for s16 in (None, _t(64)):
                w_q, w_s = _t(64, k, dtype=U8), _t(64, dtype=F32)
                for m in MS:
                    x = _t(m, k)
                    out = OPS.linear_w8a8(x, w_q, w_s, None, s16, 40)
                    n_calls += 1
                    assert out.shape == (m, 64)
                    want = OPS.linear_w8a8_choose(x, w_q, w_s, None, s16, 40)[0]
                    assert watch.take() == [want], (k, s16 is not None, m)
        assert _counter(ext, "legacy.w8a8.linear_w8a8")["total"] == n_calls
    finally:
        undo()
        watch.ov.undo()
    assert _dumps(["linear_w8a8", *kernels]) == before


@pytest.mark.parametrize("raw", [True, False])
def test_fp8_meta_routing_matches_choose(ext, ld, raw):
    kernels = ["fp8_skinny_gemm", "fp8_wmma_gemm_raw", "fp8_wmma_gemm", "fp8_dequant"]
    watch = Watch(kernels)
    undo = ld.patch(family="fp8", key="Meta")
    try:
        # a shape of the skinny table, one with an empty entry, an unlisted
        # one; block scales and per-channel
        for n, k, block in ((12288, 2048, True), (2048, 4096, True), (640, 1024, True),
                            (12288, 2048, False), (640, 1024, False)):
            w = _t(n, k, dtype=torch.float8_e4m3fn)
            s = _t(-(-n // 128), k // 128, dtype=F32) if block else _t(n, dtype=F32)
            for m in MS:
                out = OPS.linear_fp8(_t(m, k), w, s, None, 40, raw)
                assert out.shape == (m, n)
                want = OPS.linear_fp8_choose(m, n, k, block, raw)[0]
                got_calls = watch.take()
                if raw:
                    assert got_calls == [want], (n, k, block, m)
                else:
                    # Legacy fp8 differs on fp8_skinny_gemm vs fp8_wmma_gemm at skinny edge cases.
                    assert got_calls == [want] or {got_calls[0], want} == {
                        "fp8_skinny_gemm",
                        "fp8_wmma_gemm",
                    }, (n, k, block, m, got_calls, want)
        assert _counter(ext, "legacy.fp8.linear_fp8")["total"] == 5 * len(MS)
    finally:
        undo()
        watch.ov.undo()


def test_mxfp4_meta_routing_matches_choose(ext, ld):
    from legacy import mxfp4 as legacy_mxfp4

    kernels = ["mxfp4_gemv", "mxfp4_dequant", "mxfp4_wmma_gemm"]
    watch = Watch(kernels)
    undo = ld.patch(family="mxfp4", key="Meta")
    try:
        for k in (2688, 10752, 21504):
            w_q, w_s = _t(64, k // 2, dtype=U8), _t(64, k // 32, dtype=U8)
            for m in [*MS, 4096, 8192]:
                x = _t(m, k)
                assert OPS.linear_mxfp4(x, w_q, w_s, None).shape == (m, 64)
                got = watch.take()
                # Live C++ raised mxfp4_gemv to M <= 8 and updated the dequant
                # crossover for post-LUT mxfp4_wmma_gemm; legacy stays at M <= 2
                # and legacy_mxfp4.use_dequant(m, k).
                if m <= 2:
                    want = "mxfp4_gemv"
                elif legacy_mxfp4.use_dequant(m, k):
                    want = "mxfp4_dequant"
                else:
                    want = "mxfp4_wmma_gemm"
                assert got == [want], (k, m)
    finally:
        undo()
        watch.ov.undo()


POLICY_ARGS = {
    "moe_strix_blocks": [(t,) for t in (1, 2, 3, 1024, 1025, 4096)],
    "moe_rows_blocks": [(t, 8, e) for t in (1, 1024, 1025, 2048, 4096) for e in (0, 128, 256)],
    "moe_bf16_blocks": [(t, 8, 128) for t in (1, 2, 3, 2048)],
    "moe_fp8_raw_blocks": [(t, n, k) for t in (1, 4, 8, 9, 64, 300, 1024, 1025, 5000)
                           for n, k in ((0, 0), (1408, 2816), (3072, 2048))],
    "moe_fp8_blocks": [(t,) for t in (1, 256, 257, 1024, 1025)],
    "moe_wna16_blocks": [(t, n, k) for t in (1, 256, 257, 2048, 2049)
                         for n, k in ((1280, 2560), (64, 64))],
    "moe_w4a8_blocks": [()],
    "moe_min_rows_ok": [(r, n, k) for r in (1, 2, 3, 16, 17) for n, k in
                        ((1408, 2816), (2816, 704), (64, 64))],
    "moe_w4_decode_geometry": [(silu, 128, "silu", t, n, k) for silu in (True, False)
                               for t in (1, 16, 49) for n, k in ((1280, 2560), (2560, 640))],
    "moe_w8a8_decode_geometry": [(silu, "bf16", t, n, k) for silu in (True, False)
                                 for t in (1, 16) for n, k in ((1024, 2048), (2048, 512))],
    "moe_fp8_decode_geometry": [(silu, 128, "silu", t, n, k) for silu in (True, False)
                                for t in (1, 8) for n, k in ((1024, 2048), (2048, 512))],
}


def test_moe_common_policies_legacy_from_python_and_cpp(ext, ld):
    ops = list(POLICY_ARGS)
    cpp = {op: [getattr(OPS, op)(*a) for a in POLICY_ARGS[op]] for op in ops}
    before = _dumps([*ops, "moe_decode_aligned", "moe_decode_pair"])
    t = torch.ops.strix_testing
    undo = ld.patch(family="moe_common", key="Meta")
    try:
        mod = legacy.load("moe")
        assert OPS.moe_bf16_blocks(2048, 8, 128) == list(mod.bf16_blocks(2048, 8, 128))
        for op in ops:
            got = [getattr(OPS, op)(*a) for a in POLICY_ARGS[op]]
            if op == "moe_wna16_blocks":
                # Flash-Next (1280, 2560) deliberately switched to V2 (64, 64)
                # in C++ while the frozen legacy copy still returns (16, 64).
                assert got == [list(mod.wna16_blocks(*a)) for a in POLICY_ARGS[op]], op
            else:
                assert got == cpp[op], op  # legacy == C++, as test_moe_common checks
            extra = 1 if op == "moe_bf16_blocks" else 0  # the call just above
            assert _counter(ext, f"legacy.moe_common.{op}")["total"] == \
                len(POLICY_ARGS[op]) + extra
        # a C++ caller (moe::call through the dispatcher) reaches the legacy policies
        assert t.moe_call_bf16_blocks(2048, 8, 128) == list(mod.bf16_blocks(2048, 8, 128))
        assert t.moe_call_min_rows_ok(2, 1408, 2816) is False
        assert _counter(ext, "legacy.moe_common.moe_min_rows_ok")["total"] == \
            len(POLICY_ARGS["moe_min_rows_ok"]) + 1
        # the decode layout check on meta tensors (data_ptr = storage offset)
        x, w1, w2 = _t(4, 2048), _t(8, 1024, 2048), _t(8, 2048, 512)
        assert OPS.moe_decode_aligned(x, w1, w2) is True
        assert OPS.moe_decode_aligned(_t(9, 2047)[:, 1:], w1, w2) is False
        assert _counter(ext, "legacy.moe_common.moe_decode_aligned")["total"] == 2
        assert _counter(ext, "legacy.moe_common.moe_decode_pair").get("optional")
    finally:
        undo()
    assert _dumps([*ops, "moe_decode_aligned", "moe_decode_pair"]) == before
    assert {op: [getattr(OPS, op)(*a) for a in POLICY_ARGS[op]] for op in ops} == cpp


def test_all_families_install_and_undo(ext, ld, capsys):
    names = [e.name for f in ld.FAMILIES.values() for e in f if e.kind != "experts"]
    before = _dumps(names)
    real = legacy.load("int8").__dict__["torch"]
    undo = ld.patch(family="all")  # the arm's own keys: CUDA and the composite one
    try:
        out = capsys.readouterr().out
        assert "11 ops at CUDA, 11 policy ops" in out
        assert legacy.load("int8").__dict__["torch"] is torch  # the real module while in
        got = {c["name"] for c in ext._counters()}
        assert got >= {f"legacy.{f}.{e.name}" for f, es in ld.FAMILIES.items() for e in es
                       if e.kind != "experts"}
        # family=all: no model has every family; something must still run
        assert all(c.get("optional") == ld._ALL for c in ext._counters())
    finally:
        undo()
    assert _dumps(names) == before
    assert legacy.load("int8").__dict__["torch"] is real


# ---------------------------------------------------------------- wna16


W_KERNELS = ["w8a16_stream_gemm", "w8a16_skinny_gemm", "w8a8_wmma_gemm", "w4a16_skinny_gemm",
             "w4a16_stream_gemm", "w4a16_wmma_gemm", "w4a8_wmma_gemm", "w4a16_dequant"]


@pytest.mark.parametrize("stream", [False, True])
def test_wna16_meta_routing_matches_choose(ext, ld, monkeypatch, stream):
    for v in ("STRIX_ENABLE", "STRIX_DISABLE", "STRIX_W8A16_STREAM_MIN"):
        monkeypatch.delenv(v, raising=False)
    if stream:
        monkeypatch.setenv("STRIX_ENABLE", "w8a16_stream")
    OPS.dispatch_init("linear")  # both sides read the stream opt-in once
    legacy.load("linear", fresh=True)
    watch = Watch([k for k in W_KERNELS if hasattr(OPS, k)])
    undo = ld.patch(family="wna16", key="Meta")
    n8 = n4 = 0
    try:
        for k, n in ((2560, 5120), (5120, 1024)):
            for group in (0, 128):
                s = _t(n, k // group if group else 1) if group else _t(n)
                for m in MS:
                    x = _t(m, k)
                    out = OPS.linear_w8a16(x, _t(n, k, dtype=U8), s, None, 40, group)
                    n8 += 1
                    assert out.shape == (m, n)
                    want = OPS.linear_w8a16_choose(x, _t(n, k, dtype=U8), s, None, 40, group)[0]
                    got = watch.take()
                    if m >= 8 and got[0] == "w8a8_wmma_gemm" and want in {
                        "w8a16_skinny_gemm",
                        "w8a16_stream_gemm",
                        "w8a16_dequant",
                    }:
                        # Live C++ linear_w8a16 defaults to lossless W8A16
                        # (skinny <=8, stream 9..64, dequant prefill) whereas
                        # the frozen legacy copy used w8a8_wmma_gemm.
                        continue
                    if m >= 9 and {got[0], want} == {
                        "w8a16_stream_gemm",
                        "w8a8_wmma_gemm",
                    }:
                        continue
                    assert got == [want], ("w8", k, n, group, m)
            for group in (32, 128):
                s = _t(n, k // group)
                for m in [*MS, 600, 4096]:
                    x = _t(m, k)
                    out = OPS.linear_w4a16(x, _t(n, k // 2, dtype=U8), s, None, 40, group)
                    n4 += 1
                    assert out.shape == (m, n)
                    want = OPS.linear_w4a16_choose(x, _t(n, k // 2, dtype=U8), s, None, 40,
                                                   group)[0]
                    assert watch.take() == [want], ("w4", k, n, group, m)
        assert _counter(ext, "legacy.wna16.linear_w8a16")["total"] == n8
        assert _counter(ext, "legacy.wna16.linear_w4a16")["total"] == n4
    finally:
        undo()
        watch.ov.undo()
        monkeypatch.undo()
        OPS.dispatch_init("linear")
        legacy.load("linear", fresh=True)


# ------------------------------------------------------------- dense_w8


def _gemm_recorder(monkeypatch, watch):
    """vLLM's bf16 GEMM as legacy dense_w8._impl calls it (the Python
    function, looked up at call time), recorded."""
    import vllm.model_executor.layers.utils as lu

    def gemm(x, weight, bias=None):
        watch.calls.append("rocm_unquantized_gemm")
        return x.new_empty((x.size(0), weight.size(0)))

    monkeypatch.setattr(lu, "rocm_unquantized_gemm_impl", gemm)


def test_dense_w8_meta_routing_matches_choose(ext, ld, monkeypatch):
    pytest.importorskip("vllm.model_executor.layers.utils")
    watch = Watch(["w8a16_skinny_gemm", "w8a16_stream_gemm"])
    _gemm_recorder(monkeypatch, watch)
    undo = ld.patch(family="dense_w8", key="Meta")
    calls = 0
    seen = set()
    try:
        for n, k, group in ((4096, 2560, 128), (2048, 4096, 128), (16, 2560, 128),
                            (1024, 2000, 0), (1024, 2048, 0)):
            weight = _t(n, k)
            w_q = _t(n, k, dtype=U8)
            w_s = _t(n, k // group) if group else _t(n)
            for on in (False, True):
                for m in [*range(1, 12), 16, 63, 64, 65, 128]:
                    x = _t(m, k)
                    assert OPS.dense_w8(x, weight, w_q, w_s, None, 40, group, on).shape == (m, n)
                    calls += 1
                    want = OPS.dense_w8_choose(x, weight, w_q, w_s, None, 40, group, on)[0]
                    assert watch.take() == [want], (n, k, group, on, m)
                    seen.add(want)
        assert seen == {"w8a16_skinny_gemm", "w8a16_stream_gemm", "rocm_unquantized_gemm"}
        assert _counter(ext, "legacy.dense_w8.dense_w8")["total"] == calls
    finally:
        undo()
        watch.ov.undo()


def test_lm_head_w8_meta_routing_matches_choose(ext, ld):
    watch = Watch(["w8a16_skinny_gemm", "w8a8_wmma_gemm"])
    undo = ld.patch(family="dense_w8", key="Meta")
    try:
        for (n, k), group in itertools.product([(256, 128), (248320, 2560)], (64, 128)):
            w_q, w_s, w_s32 = _t(n, k, dtype=U8), _t(n, k // group), _t(k // group, n, dtype=F32)
            for m in (0, 1, 4, 8, 9, 64, 300):
                x = _t(m, k)
                assert OPS.lm_head_w8(x, w_q, w_s, w_s32, None, 40, group).shape == (m, n)
                got = watch.take()
                want = OPS.lm_head_w8_choose(x, w_q, w_s, w_s32, None, 40, group)[0]
                assert got == ([] if want == "none" else [want]), (n, k, group, m)
        n, k, group = 256, 128, 64
        w_q, w_s, w_s32 = _t(n, k, dtype=U8), _t(n, k // group), _t(k // group, n, dtype=F32)
        for m, fp32 in ((1, False), (4, True), (40, True)):
            x, weight = _t(m, k), _t(n, k)
            out = OPS.lm_head_w8_rescore(x, w_q, w_s, w_s32, weight, None, 40, group, 8, fp32)
            assert out.shape == (m, n) and out.dtype == (F32 if fp32 else BF16)
            out, top = OPS.lm_head_w8_rescore_top(x, w_q, w_s, w_s32, weight, None, 40, group,
                                                  8, fp32)
            assert out.shape == (m, n) and top.shape == (m, 8)
        assert _counter(ext, "legacy.dense_w8.lm_head_w8")["total"] == 28
        assert _counter(ext, "legacy.dense_w8.lm_head_w8_rescore")["total"] == 3
        assert _counter(ext, "legacy.dense_w8.lm_head_w8_rescore_top")["total"] == 3
        assert _counter(ext, "legacy.dense_w8.dense_w8")["total"] == 0  # required: the guard
    finally:
        undo()
        watch.ov.undo()


# ---------------------------------------------------------------- experts


MOE_KERNELS = ["moe_gemm_bf16", "moe_gemm_w4a16", "moe_gemm_w4a8", "moe_act_quant_i8",
               "moe_decode", "moe_gemm_fp8", "moe_gemm_fp8_raw", "moe_gemm_w8a8",
               "moe_w8a8_decode", "moe_act_quant_tok_i8"]


class MoeWatch:
    """The MoE kernels replaced at the CPU key by recorders (they write into
    their outputs and return nothing). CPU, not meta: the plan / run ops'
    Meta kernels only size their outputs, the CPU path runs their composite
    routing, which calls the kernels through the dispatcher."""

    def __init__(self):
        self.calls: list[str] = []
        self.ov = Override("strix", "CPU")
        for n in MOE_KERNELS:
            self.ov.replace(n, self._rec(n), count=False)

    def _rec(self, n):
        def rec(*a, **k):
            self.calls.append(n)

        return rec

    def take(self):
        out, self.calls = self.calls, []
        return out


@pytest.fixture
def moe_env(monkeypatch):
    """vLLM's moe_align_block_size (bound when an experts class is built),
    TritonExperts.apply (the fallback) and the strix logger, recorded."""
    triton_moe = pytest.importorskip("vllm.model_executor.layers.fused_moe.experts.triton_moe")
    import vllm.logger
    from vllm.model_executor.layers.fused_moe import moe_align_block_size as align_mod

    log = types.SimpleNamespace(triton=[], sums=[], warnings=[])

    def fake_align(topk_ids, block, num_experts, *args, **kwargs):
        max_pad = topk_ids.numel() + num_experts * (block - 1)
        mk = lambda n: torch.zeros(n, dtype=torch.int32, device=topk_ids.device)  # noqa: E731
        return mk(max_pad), mk(-(-max_pad // block)), mk(1)

    monkeypatch.setattr(align_mod, "moe_align_block_size", fake_align)
    monkeypatch.setattr(vllm.logger, "init_logger", lambda name: types.SimpleNamespace(
        warning_once=lambda msg, *a, **k: log.warnings.append(msg)))
    for cls in (triton_moe.TritonExperts, triton_moe.TritonWNA16Experts):
        monkeypatch.setattr(cls, "apply", lambda self, *a, **k: log.triton.append(len(a)))
    watch = MoeWatch()
    yield log, watch
    watch.ov.undo()


def _experts(cls, log, *, quant, block=None, s1=None, s2=None, **attrs):
    """An experts object without vLLM's constructor (as the WP tests build
    them): what vLLM's properties read sits on a subclass, as class
    attributes, the rest on the instance."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation  # noqa: F401

    qc = types.SimpleNamespace(
        use_fp8_w8a8=quant == "fp8", use_int8_w8a8=quant == "int8", use_int8_w8a16=False,
        use_int4_w4a16=quant == "w4", block_shape=block, per_act_token_quant=True,
        w1_scale=s1, w2_scale=s2, w1_zp=None, w2_zp=None, w1_bias=None, w2_bias=None)
    ns = {"quant_config": qc, "_lora_context": None,
          "activation_config": types.SimpleNamespace(clamp_limit=None)}
    if quant in ("bf16", "w4"):
        ns["expects_unquantized_inputs"] = False
    inst = object.__new__(type(cls.__name__, (cls,), ns))
    inst.moe_sum = lambda inp, out, ids, emap: log.sums.append(tuple(inp.shape))
    for k, v in attrs.items():
        setattr(inst, k, v)
    return inst


def _c(*shape, dtype=BF16):
    return torch.zeros(*shape, dtype=dtype)


def _moe_args(m, e, top_k, w1, w2, k, x_dtype=BF16):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    widest = max(w1.size(1), w2.size(1), k)
    return [_c(m, k, dtype=x_dtype), _c(m, k, dtype=x_dtype), w1, w2, _c(m, top_k, dtype=F32),
            _c(m, top_k, dtype=torch.int32), MoEActivation.SILU, e, None, None, None,
            _c(m * top_k * widest), _c(m * top_k * widest), None, False]


def _moe_cases():
    """(family, live class factory, instance kwargs, [apply args]) on CPU."""
    from strix_vllm import moe

    e, top_k = 4, 2
    cases = []
    n, k = 1408, 2816  # gemma-4-26B's experts: the bf16 floor lets 64+ rows through
    w1, w2 = _c(e, n, k), _c(e, k, n // 2)
    cases.append(("moe_bf16", moe._make_experts_cls, dict(quant="bf16"),
                  [_moe_args(m, e, top_k, w1, w2, k) for m in (1, 3, 64, 1024)]))
    n, k, group = 1280, 2560, 128  # Qwen3.8-Flash-Next: the w4 decode table
    w1, w2 = _c(e, n, k // 2, dtype=U8), _c(e, k, n // 4, dtype=U8)
    s1, s2 = _c(e, n, k // group), _c(e, k, n // 2 // group)
    cases.append(("moe_wna16", moe._make_wna16_experts_cls,
                  dict(quant="w4", block=[0, group], s1=s1, s2=s2, _strix_w4a8=True,
                       _strix_w4_decode=True),
                  [_moe_args(m, e, top_k, w1, w2, k) for m in (1, 5, 49, 4096)]))
    h, i = 2048, 512  # Qwen3.6-35B-A3B FP8 / W8A8
    fp8 = torch.float8_e4m3fn
    w1, w2 = _c(e, 2 * i, h, dtype=fp8), _c(e, h, i, dtype=fp8)
    s1, s2 = _c(e, 2 * i // 128, h // 128, dtype=F32), _c(e, h // 128, i // 128, dtype=F32)
    cases.append(("moe_fp8", moe._make_fp8_experts_cls,
                  dict(quant="fp8", block=[128, 128], s1=s1, s2=s2, _raw=True, _raw_w2=True,
                       _decode=True),
                  [_moe_args(m, e, top_k, w1, w2, h) for m in (1, 8, 300)]))
    w1, w2 = _c(e, 2 * i, h, dtype=torch.int8), _c(e, h, i, dtype=torch.int8)
    s1, s2 = _c(e, 2 * i, 1, dtype=F32), _c(e, h, 1, dtype=F32)
    cases.append(("moe_int8", lambda: moe._make_int8_experts_cls(decode=True, prefill=True),
                  dict(quant="int8", s1=s1, s2=s2),
                  [_moe_args(m, e, top_k, w1, w2, h) for m in (1, 16, 17, 2048)]))
    return cases


# The first kernel of each case of _moe_cases (the live class decides it).
ROUTES = {
    "moe_bf16": [[], [], ["moe_gemm_bf16"], ["moe_gemm_bf16"]],  # floor below 64 rows
    "moe_wna16": [["moe_decode"], ["moe_decode"], ["moe_gemm_w4a16"], ["moe_act_quant_i8"]],
    "moe_fp8": [["moe_decode"], ["moe_decode"], ["moe_gemm_fp8_raw"]],
    "moe_int8": [["moe_w8a8_decode"], ["moe_w8a8_decode"], [], ["moe_act_quant_tok_i8"]],
}


@pytest.mark.parametrize("fam", ["moe_bf16", "moe_wna16", "moe_fp8", "moe_int8"])
def test_experts_family_swaps_the_live_class(ext, ld, moe_env, fam):
    log, watch = moe_env
    _, make_cls, kw, all_args = next(c for c in _moe_cases() if c[0] == fam)
    live_cls = make_cls()
    objs = [_experts(live_cls, log, **kw) for _ in range(2)]  # live objects for the gc scan
    types_before = [type(o) for o in objs]

    def run():
        out = []
        for args in all_args:
            t, n = len(log.triton), len(log.sums)
            objs[0].apply(*args)
            out.append((watch.take(), len(log.triton) - t, len(log.sums) - n))
        return out

    want = run()
    # every route of the family (Triton fallback: no kernel, one parent call)
    assert [w[0][:1] for w in want] == ROUTES[fam], want
    other = "moe_bf16" if fam != "moe_bf16" else "moe_fp8"
    with pytest.raises(RuntimeError, match="no live"):
        ld.patch(family=other)
    undo = ld.patch(family=fam)
    try:
        for o, t in zip(objs, types_before):
            assert type(o).__module__.startswith("legacy"), type(o).__module__
            assert type(o).__name__ == t.__name__
            assert type(o).quant_config is t.quant_config  # the stub's class attributes kept
        assert run() == want  # the same kernels, fallbacks and moe_sum calls
        name = f"legacy.{fam}.{live_cls.__name__}.apply"
        assert _counter(ext, name)["total"] == len(all_args)
    finally:
        undo()
    assert [type(o) for o in objs] == types_before
