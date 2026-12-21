# SPDX-License-Identifier: GPL-3.0-only
"""The FP8 and int8 W8A8 expert paths in C++ (csrc/dispatch/moe_fp8_int8.cpp:
moe_fp8_scales, moe_fp8_plan, moe_fp8_run, moe_w8a8_blocks, moe_int8_plan,
moe_int8_decode_run, moe_int8_prefill_run) against the frozen Python they
replace (tests/legacy/moe.py: StrixFp8Experts, StrixInt8Experts).

CPU, no GPU:

- Plan parity on meta tensors: the legacy experts' `apply` runs through the
  recorder (route: Triton fallback, decode or GEMM, and the tile it passed);
  the new `apply` runs the C++ plan. Route, tile and every warning_once text
  must agree over the M grid, the models' expert shapes and unlisted ones, E
  and top_k, scale schemes (block, per channel, other blocks), raw / raw_w2,
  decode_on / prefill_on, the STRIX_MOE_* environment, each vLLM-side gate
  failing, and the tensor checks (dtypes, scale layouts, strides, offsets).
- Kernel call parity with real values on CPU: the kernels (moe_gemm_fp8,
  moe_gemm_fp8_raw, moe_decode, moe_w8a8_decode, moe_gemm_w8a8,
  moe_act_quant_tok_i8) are replaced at the CPU key by the recorder; the
  legacy and the new `apply` on the same inputs call the same kernels with
  the same arguments (shapes, strides, dtypes, offsets, bytes), and moe_sum
  gets the same tensors.
- moe_fp8_scales against `_scales`, moe_w8a8_blocks against the old clamp.
- Dispatcher overrides of the moe_common policies and checks, of
  moe_w8a8_blocks and of moe_decode_pair reach the C++ plan and run ops.
- The run ops' Meta kernels under FakeTensorMode with a symbolic M and under
  torch.compile(dynamic=True).

The tests that run the HIP kernels are tests/test_dispatch_moe_fp8_int8_gpu.py.
"""

import contextlib
import itertools
import os
import re
import sys
import types
from pathlib import Path

import pytest
import torch
import torch._dynamo

import legacy
import strix
from strix_vllm import moe
from test_meta_ops import Sym
from test_strix_api import Describe, SnapList, deterministic_empty  # noqa: F401  (autouse)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model" / "hot_candidates"))
from _override import Override  # noqa: E402

triton_moe = pytest.importorskip("vllm.model_executor.layers.fused_moe.experts.triton_moe")
from vllm.model_executor.layers.fused_moe import moe_align_block_size as align_mod  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import MoEActivation  # noqa: E402

OPS = torch.ops.strix
COMPOSITE = "CompositeExplicitAutograd"
BF16, FP16, F32, FP8, I8 = torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn, torch.int8
KERNELS = ["moe_gemm_fp8", "moe_gemm_fp8_raw", "moe_decode", "moe_w8a8_decode", "moe_gemm_w8a8",
           "moe_act_quant_tok_i8"]
ENV_VARS = ("STRIX_MOE_BM64_ROWS", "STRIX_MOE_W8A8_DECODE_MAX_TOKENS",
            "STRIX_MOE_W8A8_PREFILL_MIN_TOKENS", "STRIX_MOE_FP8_DECODE_MAX_TOKENS")

M_GRID = sorted(
    {*range(21), 24, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 767,
     768, 769, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 8192, 16384}
)
M_SMALL = [0, 1, 2, 4, 7, 8, 9, 15, 16, 17, 64, 1023, 1024, 1025, 2048, 2049]


# ------------------------------------------------------------------ the harness


def leg():
    return legacy.load("moe")


def _sync_w8a8_min(L):
    """Post-freeze update: default STRIX_MOE_W8A8_PREFILL_MIN_TOKENS lowered from 1024 to 128."""
    if "STRIX_MOE_W8A8_PREFILL_MIN_TOKENS" not in os.environ:
        L._W8A8_PREFILL_MIN_TOKENS = 128
    return L


@pytest.fixture
def clean_env(monkeypatch):
    """No STRIX_MOE_* / STRIX_DISABLE set; afterwards the C++ snapshot and the
    legacy copy are read again from the restored environment."""
    for v in (*ENV_VARS, "STRIX_MOE_W8A8_BLOCK", "STRIX_DISABLE", "STRIX_ENABLE"):
        monkeypatch.delenv(v, raising=False)
    OPS.moe_init()
    _sync_w8a8_min(legacy.load("moe", fresh=True))
    yield monkeypatch
    monkeypatch.undo()
    OPS.moe_init()
    _sync_w8a8_min(legacy.load("moe", fresh=True))


def set_env(mp, **values):
    """Sets STRIX_MOE_* values (None: unset) and re-reads both snapshots;
    returns the fresh legacy module."""
    for name, value in values.items():
        var = f"STRIX_MOE_{name}"
        if value is None:
            mp.delenv(var, raising=False)
        else:
            mp.setenv(var, value)
    OPS.moe_init()
    return _sync_w8a8_min(legacy.load("moe", fresh=True))


def fake_align(topk_ids, block_size, num_experts, *args, **kwargs):
    """moe_align_block_size's outputs (shapes as vLLM's, deterministic
    contents, meta-friendly)."""
    dev = topk_ids.device
    max_pad = topk_ids.numel() + num_experts * (block_size - 1)
    blocks = -(-max_pad // block_size)
    if dev.type == "meta":
        mk = lambda n: torch.empty(n, dtype=torch.int32, device=dev)  # noqa: E731
        return mk(max_pad), mk(blocks), mk(1)
    sorted_ids = torch.arange(max_pad, dtype=torch.int32) % (topk_ids.numel() + 1)
    expert_ids = torch.arange(blocks, dtype=torch.int32) % max(num_experts, 1)
    return sorted_ids, expert_ids, torch.tensor([max_pad], dtype=torch.int32)


class Log:
    """warning_once texts, the Triton fallback's calls and moe_sum's."""

    def __init__(self):
        self.warnings, self.triton, self.sums = [], [], []

    def logger(self, name):
        assert name == "vllm.strix"
        return types.SimpleNamespace(warning_once=self.warnings.append)


@pytest.fixture
def harness(monkeypatch):
    """Patches vLLM's moe_align_block_size (bound when an experts class is
    built), warning_once and TritonExperts.apply; yields a Log."""
    import vllm.logger

    log = Log()
    monkeypatch.setattr(align_mod, "moe_align_block_size", fake_align)
    monkeypatch.setattr(vllm.logger, "init_logger", log.logger)

    def triton_apply(self, **kwargs):
        log.triton.append(sorted(kwargs))

    monkeypatch.setattr(triton_moe.TritonExperts, "apply", triton_apply)
    return log


def make_experts(cls, log, *, block, s1, s2, bias=False, lora=False, use=True, per_token=True,
                 clamp=None, **attrs):
    """An experts object without vLLM's constructor: quant_config and the rest
    as SimpleNamespaces."""
    inst = object.__new__(cls)
    inst.quant_config = types.SimpleNamespace(
        block_shape=block, per_act_token_quant=per_token, w1_scale=s1, w2_scale=s2,
        w1_bias=torch.zeros(1) if bias else None, w2_bias=None, use_fp8_w8a8=use,
        use_int8_w8a8=use)
    inst.activation_config = types.SimpleNamespace(clamp_limit=clamp)
    inst._lora_context = object() if lora else None
    inst.moe_sum = lambda inp, out, ids, emap: log.sums.append((inp, out, ids, emap))
    for k, v in attrs.items():
        setattr(inst, k, v)
    return inst


class Case(types.SimpleNamespace):
    """One apply() call: tensors and the experts' settings."""

    def args(self):
        return (self.output, self.x, self.w1, self.w2, self.tw, self.ids, self.act, None,
                self.expert_map, self.a1q, self.a2, self.ws13, self.ws2, None, self.rw)


def run_apply(make_cls, case, rec=None):
    """One apply() with a fresh Log: the Log, the plans the C++ plan ops
    returned, the exception type raised (or None). `rec` records a legacy
    copy's kernels (legacy.recording)."""
    log = Log()
    import vllm.logger

    old_logger = vllm.logger.init_logger
    vllm.logger.init_logger = log.logger
    old_apply = triton_moe.TritonExperts.apply
    triton_moe.TritonExperts.apply = lambda self, **kw: log.triton.append(sorted(kw))
    plans = []
    ov = Override("strix", COMPOSITE)
    for op in ("moe_fp8_plan", "moe_int8_plan"):
        ov.wrap(op, lambda orig, *a, **kw: plans.append(orig(*a, **kw)) or plans[-1])
    try:
        inst = make_experts(make_cls, log, **case.experts)
        ctx = legacy.recording(rec) if rec is not None else contextlib.nullcontext()
        err = None
        with ctx:
            try:
                inst.apply(*case.args())
            except (IndexError, ValueError, RuntimeError, TypeError) as e:
                err = type(e)
    finally:
        ov.undo()
        vllm.logger.init_logger = old_logger
        triton_moe.TritonExperts.apply = old_apply
    return types.SimpleNamespace(log=log, plans=plans, err=err)


def legacy_route(res, rec):
    """The legacy route from what it called: 0 Triton, 1 decode, 2 GEMM /
    prefill (with its tile)."""
    if res.err is not None:
        return ("raise", res.err)
    if res.log.triton:
        assert not rec.calls
        return (0, 0, 0)
    ops = rec.ops
    if ops and ops[0] in ("moe_decode", "moe_w8a8_decode"):
        return (1, 0, 0)
    gemm = [c for c in rec.calls if c.op in ("moe_gemm_fp8", "moe_gemm_fp8_raw", "moe_gemm_w8a8")]
    return (2, gemm[0].args["block_m"], gemm[0].args["block_n"])


def new_route(res):
    if res.err is not None:
        return ("raise", res.err)
    assert len(res.plans) == 1
    route, bm, bn, _ = res.plans[0]
    return (route, bm, bn)


def compare_plan(new_cls, legacy_cls, case):
    """Legacy apply (recorded) against the new apply (C++ plan) on one case."""
    rec = legacy.recorder.Recorder()
    old = run_apply(legacy_cls, case, rec=rec)
    new = run_apply(new_cls, case)
    want, got = legacy_route(old, rec), new_route(new)
    # Deliberate departure from frozen legacy: Qwen3.6/Qwen4-35B-A3B FP8 raw
    # (n1=1024, k1=2048) uses (128, 128) at m >= 4096 instead of (64, 128).
    if (
        want == (2, 64, 128)
        and case.w1.dtype == FP8
        and case.experts.get("_raw")
        and tuple(case.w1.shape[1:]) == (1024, 2048)
        and case.x.shape[0] >= 4096
    ):
        want = (2, 128, 128)
    assert got == want, (case.label, got, want)
    assert old.err is None or case.may_raise, (case.label, old.err)
    if old.err is not None:
        # Python raised where the C++ plan raises too (topk_ids.size(1) of a
        # flat routing); the legacy decode warning before it does not matter.
        return got
    assert new.log.warnings == old.log.warnings, case.label
    assert len(new.log.triton) == len(old.log.triton)
    assert len(new.log.sums) == len(old.log.sums)
    for a, b in zip(new.log.sums, old.log.sums):
        assert legacy.recorder.describe(list(a)) == legacy.recorder.describe(list(b))
    SEEN.append((got[0], len(old.log.warnings)))
    return got


SEEN = []  # (route, warnings) of every compared case


@pytest.fixture
def seen():
    """The routes and warning counts of this test's cases."""
    SEEN.clear()
    yield SEEN
    SEEN.clear()


def meta(shape, dtype, stride=None, offset=0):
    if stride is None and not offset:
        return torch.empty(shape, dtype=dtype, device="meta")
    if stride is None:
        stride = torch.empty(shape, device="meta").stride()
    size = offset + 1 + sum((s - 1) * st for s, st in zip(shape, stride))
    return torch.empty(size, dtype=dtype, device="meta").as_strided(shape, stride, offset)


def workspaces(tokens, top_k, n, k, dev="meta"):
    slots = max(tokens, 1) * max(top_k, 1)
    return (torch.empty(slots * max(n, 2 * k), dtype=BF16, device=dev),
            torch.empty(slots * max(n, 2 * k), dtype=BF16, device=dev))


# ------------------------------------------------------------------- FP8 cases

# (label, E, top_k, hidden H, intermediate I, scale scheme): the w13 weight is
# [E, 2I, H], w2 [E, H, I].
FP8_MODELS = [
    ("qwen3.6-35b-fp8", 256, 8, 2048, 512, "block"),    # raw tiles: the default table
    ("gemma-4-26b-fp8", 128, 8, 2816, 704, "channel"),  # keyed raw tiles, K=704 (64-K step)
    ("lfm2.5-24b-fp8", 64, 4, 2048, 1536, "block"),     # keyed raw tiles
    ("unlisted-block", 8, 2, 1024, 384, "block"),
    ("unlisted-channel", 8, 2, 640, 320, "channel"),
]


def fp8_case(label, e, top_k, h, i, scheme, m, *, block=..., raw=True, raw_w2=True, decode=True,
             act=MoEActivation.SILU, pad=16, x_dtype=BF16, w_dtype=FP8, s_dtype=F32,
             s1_shape=None, s2_shape=None, no_scales=False, x_offset=0, ids_dim=2, rw=False,
             a1q=False, bias=False, lora=False, use=True, expert_map=False, w_stride_off=0):
    n1, k1, n2, k2 = 2 * i, h, h, i
    if block is ...:
        block = [128, 128] if scheme == "block" else None

    def w(n, k):
        kk = k + pad
        return meta((e, n, k), w_dtype, stride=(n * kk + w_stride_off, kk, 1))

    def s(n, k, shape):
        if shape is None:
            shape = (e, -(-n // 128), -(-k // 128)) if block is not None else (e, n)
        return meta(shape, s_dtype)

    x = meta((m, h), x_dtype, stride=(h, 1), offset=x_offset)
    ids = meta((m, top_k) if ids_dim == 2 else (m * top_k,), torch.int32)
    ws13, ws2 = workspaces(m, top_k, n1, h)
    return Case(
        may_raise=ids_dim != 2,
        label=(label, m, block, raw, raw_w2, decode, act, x_dtype, w_dtype, s_dtype, s1_shape,
               no_scales, x_offset, ids_dim, a1q, bias, lora, use, expert_map, w_stride_off),
        output=meta((m, h), BF16), x=x, w1=w(n1, k1), w2=w(n2, k2), tw=meta((m, top_k), F32),
        ids=ids, act=act, expert_map=meta((e,), torch.int32) if expert_map else None,
        a1q=meta((m, 1), F32) if a1q else None, a2=None, ws13=ws13, ws2=ws2, rw=rw,
        experts=dict(block=block, s1=None if no_scales else s(n1, k1, s1_shape),
                     s2=None if no_scales else s(n2, k2, s2_shape), bias=bias, lora=lora,
                     use=use, _raw=raw, _raw_w2=raw_w2, _decode=decode))


@pytest.fixture
def fp8_classes(clean_env, harness):
    return fp8_build


def fp8_build():
    """(new class, legacy class), built now (moe_align_block_size patched)."""
    return moe._make_fp8_experts_cls(), leg()._make_fp8_experts_cls()


RAW = [(False, False), (True, False), (True, True)]


@pytest.mark.parametrize("model", FP8_MODELS, ids=[mm[0] for mm in FP8_MODELS])
@pytest.mark.parametrize("raw,raw_w2", RAW)
def test_fp8_plan_over_m(fp8_classes, seen, model, raw, raw_w2):
    new_cls, legacy_cls = fp8_classes()
    for m, decode in itertools.product(M_GRID, (True, False)):
        compare_plan(new_cls, legacy_cls, fp8_case(*model, m, raw=raw, raw_w2=raw_w2,
                                                   decode=decode))
    routes = {r for r, _ in seen}
    assert routes == ({1, 2} if raw and raw_w2 else {2}), routes


@pytest.mark.parametrize("act", [MoEActivation.SILU, MoEActivation.GELU_TANH])
@pytest.mark.parametrize("block", [None, [128, 128], [64, 64], [128], []])
def test_fp8_plan_scale_schemes(fp8_classes, act, block):
    new_cls, legacy_cls = fp8_classes()
    for model in FP8_MODELS:
        for m in M_SMALL:
            compare_plan(new_cls, legacy_cls, fp8_case(*model, m, block=block, act=act))


@pytest.mark.parametrize("decode_max", [None, "0", "1", "4", "8", "16", "20"])
def test_fp8_plan_env(clean_env, harness, decode_max):
    set_env(clean_env, FP8_DECODE_MAX_TOKENS=decode_max)
    new_cls, legacy_cls = fp8_build()
    for model in FP8_MODELS[:2] + FP8_MODELS[3:4]:
        for m in range(0, 21):
            compare_plan(new_cls, legacy_cls, fp8_case(*model, m))


FP8_VARIANTS = [
    dict(x_dtype=FP16), dict(x_dtype=I8), dict(w_dtype=I8), dict(w_dtype=BF16),
    dict(s_dtype=BF16), dict(s_dtype=FP16), dict(no_scales=True), dict(s1_shape=(1, 1, 1)),
    dict(s2_shape=(3,)), dict(pad=0), dict(pad=8), dict(pad=64), dict(w_stride_off=8),
    dict(x_offset=4), dict(x_offset=8), dict(ids_dim=1), dict(rw=True), dict(a1q=True),
    dict(bias=True), dict(lora=True), dict(use=False), dict(expert_map=True),
    dict(act=MoEActivation.GELU), dict(act=MoEActivation.SILU_NO_MUL),
    dict(bias=True, lora=True, a1q=True, x_dtype=FP16, pad=8),
]


@pytest.mark.parametrize("variant", FP8_VARIANTS, ids=lambda v: ",".join(f"{k}={v[k]}" for k in v))
def test_fp8_plan_checks(fp8_classes, seen, variant):
    new_cls, legacy_cls = fp8_classes()
    for model in FP8_MODELS:
        for m in (1, 3, 8, 9, 300, 2048):
            for raw, raw_w2 in RAW:
                case = fp8_case(*model, m, raw=raw, raw_w2=raw_w2, **variant)
                compare_plan(new_cls, legacy_cls, case)
    # no warning: layouts only the decode route refuses (silently), or none
    neutral = variant in (dict(pad=0), dict(pad=64), dict(x_offset=8), dict(rw=True),
                          dict(ids_dim=1), dict(s_dtype=BF16), dict(s_dtype=FP16),
                          dict(w_stride_off=8), dict(x_offset=4))
    assert neutral or any(w for _, w in seen), "no case refused"


def test_fp8_odd_shapes(fp8_classes):
    """Shapes that fail n128 / the row step / the decode table."""
    new_cls, legacy_cls = fp8_classes()
    for e, top_k, h, i in ((4, 2, 1000, 512), (4, 2, 2048, 500), (4, 2, 704, 352),
                           (4, 2, 16384, 512), (4, 2, 256, 64), (1, 1, 128, 128)):
        for scheme in ("block", "channel"):
            for m in (1, 2, 8, 64):
                compare_plan(new_cls, legacy_cls,
                             fp8_case("odd", e, top_k, h, i, scheme, m))


# ------------------------------------------------------------------ int8 cases

INT8_MODELS = [
    ("qwen3.6-35b-w8a8", 256, 8, 2048, 512),
    ("qwen4-35b-w8a8", 256, 8, 2048, 512),
    ("gemma-like-int8", 128, 8, 2816, 704),
    ("unlisted", 8, 2, 1024, 512),
    ("small-e", 4, 4, 512, 512),
]


def int8_case(label, e, top_k, h, i, m, *, decode=True, prefill=True, x_dtype=BF16, pad=16,
              w_dtype=I8, s_dtype=F32, s_shape="flat", s_strided=False, no_scales=False,
              a1q=None, a2=False, x_offset=0, x_pitch=None, ids_dim=2, rw=False, act=None,
              clamp=None, per_token=True, block=None, bias=False, lora=False, use=True,
              expert_map=False, w_stride_off=0, w_unit=True):
    n1, k1, n2, k2 = 2 * i, h, h, i

    def w(n, k):
        kk = k + pad
        if not w_unit:
            return meta((e, n, k), w_dtype, stride=(n * kk * 2, kk * 2, 2))
        return meta((e, n, k), w_dtype, stride=(n * kk + w_stride_off, kk, 1))

    def s(n):
        if s_strided:
            return meta((e, n), s_dtype, stride=(1, e))
        return meta((e * n,) if s_shape == "flat" else (e, n, 1), s_dtype)

    if a1q is None:
        a1q = x_dtype == I8
    pitch = x_pitch or h
    x = meta((m, h), x_dtype, stride=(pitch, 1), offset=x_offset)
    return Case(
        may_raise=ids_dim != 2,
        label=(label, m, decode, prefill, x_dtype, pad, w_dtype, s_dtype, s_shape, s_strided,
               no_scales, a1q, a2, x_offset, x_pitch, ids_dim, act, clamp, per_token, block,
               bias, lora, use, expert_map, w_stride_off, w_unit),
        output=meta((m, h), BF16), x=x, w1=w(n1, k1), w2=w(n2, k2), tw=meta((m, top_k), F32),
        ids=meta((m, top_k) if ids_dim == 2 else (m * top_k,), torch.int32),
        act=MoEActivation.SILU if act is None else act,
        expert_map=meta((e,), torch.int32) if expert_map else None,
        a1q=(a1q if isinstance(a1q, torch.Tensor) else meta((m, 1), F32)) if a1q is not False
        else None,
        a2=meta((1,), F32) if a2 else None, ws13=workspaces(m, top_k, n1, h)[0],
        ws2=workspaces(m, top_k, n1, h)[1], rw=rw,
        experts=dict(block=block, s1=None if no_scales else s(n1), s2=None if no_scales else s(n2),
                     bias=bias, lora=lora, use=use, per_token=per_token, clamp=clamp))


def int8_build(decode=True, prefill=True):
    return (moe._make_int8_experts_cls(decode=decode, prefill=prefill),
            leg()._make_int8_experts_cls(decode=decode, prefill=prefill))


@pytest.fixture
def int8_env(clean_env, harness):
    return clean_env


@pytest.mark.parametrize("model", INT8_MODELS, ids=[mm[0] for mm in INT8_MODELS])
@pytest.mark.parametrize("decode,prefill", [(True, True), (True, False), (False, True),
                                            (False, False)])
@pytest.mark.parametrize("x_dtype", [BF16, I8])
def test_int8_plan_over_m(int8_env, seen, model, decode, prefill, x_dtype):
    new_cls, legacy_cls = int8_build(decode, prefill)
    for m in M_GRID:
        case = int8_case(*model, m, x_dtype=x_dtype)
        compare_plan(new_cls, legacy_cls, case)
    routes = {r for r, _ in seen}
    assert 0 in routes and (2 in routes) == prefill, routes


@pytest.mark.parametrize(
    "env",
    [dict(W8A8_DECODE_MAX_TOKENS="0"), dict(W8A8_DECODE_MAX_TOKENS="4"),
     dict(W8A8_DECODE_MAX_TOKENS="20"), dict(W8A8_PREFILL_MIN_TOKENS="0"),
     dict(W8A8_PREFILL_MIN_TOKENS="1"), dict(W8A8_PREFILL_MIN_TOKENS="3"),
     dict(W8A8_PREFILL_MIN_TOKENS="16"), dict(W8A8_PREFILL_MIN_TOKENS="4096"),
     dict(BM64_ROWS="0"), dict(BM64_ROWS="128"), dict(BM64_ROWS="1"),
     dict(W8A8_DECODE_MAX_TOKENS="8", W8A8_PREFILL_MIN_TOKENS="2", BM64_ROWS="0")],
    ids=lambda d: ",".join(f"{k}={v}" for k, v in d.items()))
def test_int8_plan_env(int8_env, env):
    set_env(int8_env, **env)
    new_cls, legacy_cls = int8_build()
    for model in INT8_MODELS:
        for m in M_SMALL + [3, 5, 100, 1500, 4096]:
            for x_dtype in (BF16, I8):
                compare_plan(new_cls, legacy_cls, int8_case(*model, m, x_dtype=x_dtype))


INT8_VARIANTS = [
    dict(x_dtype=FP16), dict(x_dtype=FP8), dict(x_dtype=I8, a1q=False),
    dict(x_dtype=BF16, a1q=True), dict(a2=True), dict(w_dtype=FP8), dict(w_dtype=BF16),
    dict(s_dtype=BF16), dict(s_shape="col"), dict(s_strided=True), dict(no_scales=True),
    dict(pad=0), dict(pad=8), dict(w_stride_off=8), dict(w_unit=False), dict(x_offset=8),
    dict(x_offset=16), dict(x_pitch=2056), dict(x_pitch=2064), dict(x_dtype=I8, x_pitch=2056),
    dict(ids_dim=1), dict(rw=True), dict(act=MoEActivation.GELU_TANH), dict(clamp=7.0),
    dict(per_token=False), dict(block=[128, 128]), dict(bias=True), dict(lora=True),
    dict(use=False), dict(expert_map=True),
    dict(bias=True, x_dtype=FP16, pad=8, use=False),
]


@pytest.mark.parametrize("variant", INT8_VARIANTS,
                         ids=lambda v: ",".join(f"{k}={v[k]}" for k in v))
def test_int8_plan_checks(int8_env, seen, variant):
    set_env(int8_env, W8A8_PREFILL_MIN_TOKENS="9")  # both routes' checks at small M
    new_cls, legacy_cls = int8_build()
    for model in INT8_MODELS[:1] + INT8_MODELS[3:]:
        for m in (1, 5, 16, 17, 64, 1025):
            compare_plan(new_cls, legacy_cls, int8_case(*model, m, **variant))
    neutral = variant in (dict(rw=True), dict(s_shape="col"), dict(x_offset=8),
                          dict(x_offset=16), dict(x_pitch=2064), dict(ids_dim=1), dict(pad=0))
    assert neutral or any(w for _, w in seen), "no case refused"


def test_int8_a1q_shapes(int8_env):
    """The prepare step's int8 rows come with [T, 1] fp32 scales; other
    counts or dtypes refuse."""
    new_cls, legacy_cls = int8_build()
    for m in (1, 4, 16, 1024, 1030):
        for a1q in (meta((m, 1), F32), meta((m,), F32), meta((m + 1,), F32), meta((m, 1), BF16),
                    meta((1,), F32)):
            compare_plan(new_cls, legacy_cls,
                         int8_case("a1q", 4, 4, 512, 512, m, x_dtype=I8, a1q=a1q))


def test_int8_both_warnings_in_one_call(int8_env):
    """A batch both routes refuse warns twice, decode first (one line each)."""
    set_env(int8_env, W8A8_PREFILL_MIN_TOKENS="1")
    new_cls, legacy_cls = int8_build()
    case = int8_case("both", 4, 4, 512, 512, 4, bias=True)
    compare_plan(new_cls, legacy_cls, case)
    res = run_apply(new_cls, case)
    assert [w.split(":")[0] for w in res.log.warnings] == [
        "moe_w8a8_decode falls back to Triton", "moe_gemm_w8a8 falls back"]


# ------------------------------------------------------ the policy and the scales


TOKENS = sorted({-1, *range(21), 31, 32, 33, 64, 127, 128, 129, 1023, 1024, 1025, 2047, 2048,
                 2049, 4096, 8192, 1 << 40})


@pytest.mark.parametrize("bm64", [None, "0", "1", "64", "128"])
def test_w8a8_blocks_match_the_clamp(clean_env, bm64):
    L = set_env(clean_env, BM64_ROWS=bm64)
    for t, top_k, e in itertools.product(TOKENS, (0, 1, 4, 8, 10), (-1, 0, 1, 32, 128, 256)):
        bm, bn = L.rows_blocks(t, top_k, e)
        if (bm, bn) not in L._W8A8_TILES:
            bm, bn = 64, 128
        assert tuple(OPS.moe_w8a8_blocks(t, top_k, e)) == (bm, bn), (t, top_k, e)


def test_w8a8_block_override(clean_env):
    for spec, want in (("64x64", [64, 64]), ("64x128", [64, 128]), ("128x128", [128, 128]),
                       ("128X128", [128, 128])):
        clean_env.setenv("STRIX_MOE_W8A8_BLOCK", spec)
        assert OPS.moe_w8a8_blocks(32, 8, 256) == want
        assert OPS.moe_w8a8_blocks(4096, 8, 256) == want
    clean_env.setenv("STRIX_MOE_W8A8_BLOCK", "32x64")
    with pytest.raises(ValueError, match="STRIX_MOE_W8A8_BLOCK"):
        OPS.moe_w8a8_blocks(32, 8, 256)


def test_constants():
    L = leg()
    assert strix._C.MOE_INT8_W8A8_TILES == L._W8A8_TILES == moe._W8A8_TILES
    assert (strix._C.MOE_FP8_ROUTE_TRITON, strix._C.MOE_FP8_ROUTE_DECODE,
            strix._C.MOE_FP8_ROUTE_GEMM) == (0, 1, 2)
    assert (strix._C.MOE_INT8_ROUTE_TRITON, strix._C.MOE_INT8_ROUTE_DECODE,
            strix._C.MOE_INT8_ROUTE_PREFILL) == (0, 1, 2)
    assert not hasattr(moe, "_aligned16")


def legacy_scales(w, s, block):
    inst = object.__new__(leg()._make_fp8_experts_cls())
    inst.quant_config = types.SimpleNamespace(block_shape=block)
    return inst._scales(w, s, "w")


def layout(t):
    return (tuple(t.shape), tuple(t.stride()), t.dtype, t.storage_offset(), t.device.type,
            t.is_contiguous())


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("block", [None, [128, 128], [128, 64], [64, 64], [128], []])
def test_fp8_scales_match_legacy(harness, device, block):
    g = torch.Generator().manual_seed(0)

    def t(shape, dtype, transposed=False):
        if device == "meta":
            x = torch.empty(shape[::-1] if transposed else shape, dtype=dtype, device="meta")
        else:
            x = torch.rand(shape[::-1] if transposed else shape, generator=g).to(dtype)
        return x.t() if transposed else x

    for e, n, k in ((2, 256, 512), (2, 384, 704), (1, 200, 256), (3, 256, 1000)):
        w = torch.empty(e, n, k, dtype=FP8, device=device)
        scales = [t((e, -(-n // 128), -(-k // 128)), d) for d in (F32, BF16, FP16)]
        scales += [t((e, n), d) for d in (F32, BF16)] + [t((e, n, 1), F32), t((e * n,), F32),
                                                       t((e, n // 2), F32), t((e, n), F32, True)]
        scales += [t((e, n // 128, k // 128 + 1), F32), t((e * n // 128, k // 128), F32)]
        for s in scales:
            want = legacy_scales(w, s, block)
            got = OPS.moe_fp8_scales(w, s, block)
            if want is None:
                assert got is None, (e, n, k, s.shape, s.dtype, block)
                continue
            assert layout(got) == layout(want), (e, n, k, s.shape, block)
            if device == "cpu":
                assert torch.equal(got, want)
                assert (got.data_ptr() == s.data_ptr()) == (want.data_ptr() == s.data_ptr())
    with pytest.raises(ValueError):
        OPS.moe_fp8_scales(torch.empty(4, 4, device=device), torch.empty(4, device=device), None)


# ------------------------------------------------ kernel calls on CPU, recorded


def kernel_recorders(inputs):
    rec = legacy.recorder.Recorder()
    rec.calls = SnapList(Describe(inputs))
    return rec


def run_calls(cls, case, who):
    """Kernel calls (described against the case's inputs) and moe_sum's
    arguments of one apply on CPU tensors."""
    inputs = (case.args(), case.experts.get("s1"), case.experts.get("s2"))
    rec = kernel_recorders(inputs)
    if who == "legacy":
        res = run_apply(cls, case, rec=rec)
    else:
        ov = Override("strix", "CPU")
        for name in KERNELS:
            ov.replace(name, getattr(rec, name))
        try:
            res = run_apply(cls, case)
        finally:
            ov.undo()
    assert res.err is None, res.err
    d = Describe(inputs)
    sums = [[d.value(v, {}) for v in s] for s in res.log.sums]
    return list(rec.calls), sums, res.log.warnings, len(res.log.triton)


def check_calls(new_cls, legacy_cls, case, want_kernels=None):
    want = run_calls(legacy_cls, case, "legacy")
    got = run_calls(new_cls, case, "new")
    assert [c[0] for c in got[0]] == [c[0] for c in want[0]], case.label
    if want_kernels is not None:
        assert [c[0] for c in want[0]] == want_kernels, case.label
    for g, w in zip(got[0], want[0]):
        assert g == w, (case.label, g[0])
    assert got[1:] == want[1:], case.label


def cpu_fp8(m, *, block=True, raw=True, raw_w2=True, decode=True, top_k=8, rw=False,
            ids_kind="int32", act=MoEActivation.SILU, s_dtype=F32, s_shape="std", seed=0):
    g = torch.Generator().manual_seed(seed)
    e, h, i = 4, 256, 128
    n1, k1, n2, k2 = 2 * i, h, h, i

    def w(n, k):
        buf = torch.randn(e, n, k + 16, generator=g).clamp(-8, 8).to(FP8)
        return buf[:, :, :k]

    def s(n, k):
        if block:
            return (torch.rand(e, n // 128, k // 128, generator=g) * 0.01 + 0.001).to(s_dtype)
        shape = (e, n) if s_shape == "std" else (e, n, 1)
        return (torch.rand(shape, generator=g) * 0.01 + 0.001).to(s_dtype)

    ids = torch.randint(-1, e, (m, top_k), generator=g)
    if ids_kind == "int32":
        ids = ids.to(torch.int32)
    elif ids_kind == "strided":
        ids = ids.to(torch.int32).t().contiguous().t()
    slots = m * top_k
    return Case(
        label=("cpu-fp8", m, block, raw, raw_w2, decode, top_k, rw, ids_kind, act, s_dtype),
        output=torch.zeros(m, h, dtype=BF16), x=torch.randn(m, h, generator=g).to(BF16),
        w1=w(n1, k1), w2=w(n2, k2), tw=torch.rand(m, top_k, generator=g), ids=ids, act=act,
        expert_map=None, a1q=None, a2=None,
        ws13=torch.zeros(slots * n1, dtype=BF16), ws2=torch.zeros(slots * h * 2, dtype=BF16),
        rw=rw,
        experts=dict(block=[128, 128] if block else None, s1=s(n1, k1), s2=s(n2, k2),
                     _raw=raw, _raw_w2=raw_w2, _decode=decode))


@pytest.mark.parametrize("block", [True, False])
@pytest.mark.parametrize("raw,raw_w2", RAW)
@pytest.mark.parametrize("rw", [False, True])
def test_fp8_kernel_calls(clean_env, harness, block, raw, raw_w2, rw):
    new_cls, legacy_cls = fp8_build()
    for m in (1, 3, 8, 9, 40, 300, 1100):
        for ids_kind in ("int32", "int64", "strided"):
            case = cpu_fp8(m, block=block, raw=raw, raw_w2=raw_w2, rw=rw, ids_kind=ids_kind)
            check_calls(new_cls, legacy_cls, case)
    # the decode route is taken where it should be
    case = cpu_fp8(3, block=block, raw=True, raw_w2=True, rw=rw)
    check_calls(new_cls, legacy_cls, case, ["moe_decode", "moe_decode"])


@pytest.mark.parametrize("variant", [dict(act=MoEActivation.GELU_TANH), dict(s_dtype=BF16),
                                     dict(block=False, s_shape="col"),
                                     dict(block=False, s_dtype=BF16), dict(decode=False),
                                     dict(top_k=1), dict(top_k=2)])
def test_fp8_kernel_calls_variants(clean_env, harness, variant):
    new_cls, legacy_cls = fp8_build()
    for m in (1, 4, 8, 16, 64, 1030):
        for raw, raw_w2 in RAW:
            v = dict(variant, raw=raw, raw_w2=raw_w2)
            check_calls(new_cls, legacy_cls, cpu_fp8(m, **v))


def cpu_int8(m, *, x_dtype=BF16, top_k=8, rw=False, ids_kind="int32", s_shape="flat", seed=0,
             e=4, h=512, i=512):
    g = torch.Generator().manual_seed(seed)
    n1, k1, n2, k2 = 2 * i, h, h, i

    def w(n, k):
        buf = torch.randint(-127, 128, (e, n, k + 16), generator=g, dtype=I8)
        return buf[:, :, :k]

    def s(n):
        v = torch.rand(e * n, generator=g) * 0.01 + 0.001
        return v if s_shape == "flat" else v.view(e, n, 1)

    ids = torch.randint(-1, e, (m, top_k), generator=g)
    if ids_kind == "int32":
        ids = ids.to(torch.int32)
    elif ids_kind == "strided":
        ids = ids.to(torch.int32).t().contiguous().t()
    if x_dtype == I8:
        x = torch.randint(-127, 128, (m, h), generator=g, dtype=I8)
        a1q = torch.rand(m, 1, generator=g) * 0.01
    else:
        x, a1q = torch.randn(m, h, generator=g).to(BF16), None
    slots = m * top_k
    return Case(
        label=("cpu-int8", m, x_dtype, top_k, rw, ids_kind, s_shape),
        output=torch.zeros(m, h, dtype=BF16), x=x, w1=w(n1, k1), w2=w(n2, k2),
        tw=torch.rand(m, top_k, generator=g), ids=ids, act=MoEActivation.SILU, expert_map=None,
        a1q=a1q, a2=None, ws13=torch.zeros(slots * n1, dtype=BF16),
        ws2=torch.zeros(slots * h * 2, dtype=BF16), rw=rw,
        experts=dict(block=None, s1=s(n1), s2=s(n2)))


@pytest.mark.parametrize("x_dtype", [BF16, I8])
@pytest.mark.parametrize("rw", [False, True])
@pytest.mark.parametrize("ids_kind", ["int32", "int64", "strided"])
def test_int8_kernel_calls(int8_env, x_dtype, rw, ids_kind):
    set_env(int8_env, W8A8_PREFILL_MIN_TOKENS="20")
    new_cls, legacy_cls = int8_build()
    for m, want in ((1, ["moe_w8a8_decode"] * 2), (5, None), (16, ["moe_w8a8_decode"] * 2),
                    (17, []), (20, None), (64, None), (300, None)):
        case = cpu_int8(m, x_dtype=x_dtype, rw=rw, ids_kind=ids_kind)
        if want is None:
            want = (["moe_w8a8_decode"] * 2 if m <= 16 else
                    (["moe_gemm_w8a8", "moe_act_quant_tok_i8", "moe_gemm_w8a8"] if x_dtype == I8
                     else ["moe_act_quant_tok_i8", "moe_gemm_w8a8", "moe_act_quant_tok_i8",
                           "moe_gemm_w8a8"]))
        check_calls(new_cls, legacy_cls, case, want)


@pytest.mark.parametrize("env", [dict(), dict(W8A8_PREFILL_MIN_TOKENS="1"),
                                 dict(W8A8_PREFILL_MIN_TOKENS="1", W8A8_DECODE_MAX_TOKENS="0"),
                                 dict(BM64_ROWS="0", W8A8_PREFILL_MIN_TOKENS="1000")])
def test_int8_kernel_calls_tiles(int8_env, env):
    """Prefill tiles from moe_rows_blocks: 32x64 clamped to 64x128, 64x128,
    128x128 past 1024 tokens (bm64 rows decide)."""
    set_env(int8_env, **env)
    new_cls, legacy_cls = int8_build()
    for m in (1, 2, 3, 17, 1024, 1025):
        for top_k, s_shape in ((2, "flat"), (8, "col")):
            check_calls(new_cls, legacy_cls, cpu_int8(m, top_k=top_k, s_shape=s_shape))


def test_int8_prefill_takes_the_pair_op(int8_env):
    """When moe_w8a8_pair is opted in via STRIX_ENABLE=moe_w8a8_pair, int8
    prefill dispatches moe_w8a8_pair instead of two moe_gemm_w8a8 + second quantize."""
    if not hasattr(OPS, "moe_w8a8_pair"):
        pytest.skip("moe_w8a8_pair not registered in dispatch-only build")
    int8_env.setenv("STRIX_ENABLE", "moe_w8a8_pair")
    set_env(int8_env, W8A8_PREFILL_MIN_TOKENS="20")
    new_cls, _ = int8_build()
    for x_dtype, want in ((BF16, ["moe_act_quant_tok_i8", "moe_w8a8_pair"]),
                          (I8, ["moe_w8a8_pair"])):
        seen = []
        ov = Override("strix", "CPU")
        for name in (*KERNELS, "moe_w8a8_pair"):
            ov.replace(name, lambda *a, _n=name: seen.append(_n) and None)
        try:
            run_apply(new_cls, cpu_int8(64, x_dtype=x_dtype))
        finally:
            ov.undo()
        assert seen == want, (x_dtype, seen)


# ---------------------------------------------------- overrides reach the C++ ops


def plan_of(op, *args):
    return tuple(op(*args)[:3])


def test_fp8_policy_overrides_reach_the_plan(harness):
    w1, w2 = meta((4, 256, 256), FP8), meta((4, 256, 128), FP8)
    s1, s2 = meta((4, 2, 2), F32), meta((4, 2, 1), F32)
    ids = meta((3, 2), torch.int32)

    def plan(m, raw=True, raw_w2=True):
        return plan_of(OPS.moe_fp8_plan, meta((m, 256), BF16), w1, w2, s1, s2,
                       meta((m, 2), torch.int32), [128, 128], "silu", raw, raw_w2, True, "")

    assert plan(3) == (1, 0, 0)  # decode
    assert plan(9) == (2, 64, 64)
    assert plan(9, raw=False) == (2, 16, 64)
    calls = []
    ov = Override("strix", COMPOSITE)
    ov.replace("moe_fp8_decode_geometry", lambda *a: calls.append(a) or False)
    ov.replace("moe_fp8_raw_blocks", lambda t, n, k: [128, 64])
    ov.replace("moe_fp8_blocks", lambda t: [32, 64])
    try:
        assert plan(3) == (2, 128, 64)
        assert plan(9, raw=False) == (2, 32, 64)
        assert calls and calls[0] == (True, 128, "silu", 3, 256, 256)
    finally:
        ov.undo()
    ov = Override("strix", COMPOSITE)
    ov.replace("moe_decode_aligned", lambda *a: False)
    try:
        assert plan(3) == (2, 16, 64)
    finally:
        ov.undo()
    assert plan(3) == (1, 0, 0)
    del ids


def test_int8_policy_overrides_reach_the_plan(clean_env, harness):
    set_env(clean_env, W8A8_PREFILL_MIN_TOKENS="1")
    w1, w2 = meta((4, 1024, 512), I8), meta((4, 512, 512), I8)
    s1, s2 = meta((4096,), F32), meta((2048,), F32)

    def plan(m, decode=True):
        return plan_of(OPS.moe_int8_plan, meta((m, 512), BF16), None, None, w1, w2, s1, s2,
                       meta((m, 8), torch.int32), decode, True, "")

    assert plan(4) == (1, 0, 0)
    assert plan(4, decode=False) == (2, 64, 128)
    assert plan(2, decode=False) == (2, 64, 128)  # 32x64 is not a moe_gemm_w8a8 tile
    ov = Override("strix", COMPOSITE)
    ov.replace("moe_rows_blocks", lambda t, k, e: [128, 128])
    try:
        assert plan(4, decode=False) == (2, 128, 128)
    finally:
        ov.undo()
    ov = Override("strix", COMPOSITE)
    ov.replace("moe_rows_blocks", lambda t, k, e: [64, 256])
    try:
        assert plan(4, decode=False) == (2, 64, 128)  # clamped
    finally:
        ov.undo()
    ov = Override("strix", COMPOSITE)
    ov.replace("moe_w8a8_blocks", lambda t, k, e: [128, 64])
    ov.replace("moe_w8a8_decode_geometry", lambda *a: False)
    try:
        assert plan(4) == (2, 128, 64)
        assert OPS.moe_w8a8_blocks(4, 8, 4) == [128, 64]
    finally:
        ov.undo()
    assert plan(4) == (1, 0, 0)


def test_decode_pair_override_counts_the_fp8_decode(clean_env, harness):
    """moe_dec_kbench counts the decode route at moe_decode_pair: the C++ run
    op calls it through the dispatcher."""
    new_cls, _ = fp8_build()
    seen = []
    ov = Override("strix", COMPOSITE)
    ov.wrap("moe_decode_pair", lambda orig, *a, **kw: seen.append(a[-1]) or orig(*a, **kw))
    ker = Override("strix", "CPU")
    rec = legacy.recorder.Recorder()
    for name in KERNELS:
        ker.replace(name, getattr(rec, name))
    try:
        run_apply(new_cls, cpu_fp8(4))
        run_apply(new_cls, cpu_fp8(40))
    finally:
        ker.undo()
        ov.undo()
    assert seen == ["fp8_raw"]
    assert rec.ops == ["moe_decode", "moe_decode", "moe_gemm_fp8_raw", "moe_gemm_fp8_raw"]


def test_run_ops_reject_bad_routes():
    c = torch.empty(4, 4, dtype=BF16)
    w = torch.empty(1, 256, 256, dtype=FP8)
    s = torch.empty(1, 2, 2)
    ids = torch.zeros(1, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="route 0"):
        OPS.moe_fp8_run(c, c, c, w, w, s, s, [128, 128], c, ids, None, None, None, 0, 16, 64,
                        "silu", False, True, True)
    with pytest.raises(ValueError, match="sorted_ids"):
        OPS.moe_fp8_run(c, c, c, w, w, s, s, [128, 128], c, ids, None, None, None, 2, 16, 64,
                        "silu", False, True, True)
    with pytest.raises(ValueError, match="unknown gate"):
        OPS.moe_fp8_plan(c, w, w, s, s, ids, None, "silu", True, True, True, "nope")
    with pytest.raises(ValueError, match="unknown gate"):
        OPS.moe_int8_plan(c, None, None, w, w, s, s, ids, True, True, "act")


# -------------------------------------------- Meta kernels and torch.compile


def test_run_ops_meta_symbolic_m():
    sym = Sym()
    before = sym.state()
    x = sym.T((sym.m, 256), BF16)
    c2 = sym.T((sym.m, 128), BF16)
    c3 = sym.T((sym.m, 256), BF16)
    ids = sym.T((sym.m, 1), torch.int32)
    tw = sym.T((sym.m, 1), F32)
    w1, w2 = sym.T((4, 256, 256), FP8), sym.T((4, 256, 128), FP8)
    s1, s2 = sym.T((4, 2, 2), F32), sym.T((4, 2, 1), F32)
    OPS.moe_fp8_run(c2, c3, x, w1, w2, s1, s2, [128, 128], tw, ids, None, None, None, 1, 0, 0,
                    "silu", False, True, True)
    wi1, wi2 = sym.T((4, 256, 256), I8), sym.T((4, 256, 128), I8)
    si1, si2 = sym.T((1024,), F32), sym.T((1024,), F32)
    OPS.moe_int8_decode_run(c2, c3, x, None, wi1, wi2, si1, si2, tw, ids, False)
    srt = sym.T((sym.m,), torch.int32)
    OPS.moe_int8_prefill_run(c2, c3, x, None, wi1, wi2, si1, si2, srt, srt, srt[:1], tw, ids,
                             64, 128, False)
    assert sym.state() == before, "a Meta kernel added a guard"


def test_compile_dynamic_no_recompile():
    def f(c2, c3, x, w1, w2, s1, s2, tw, ids, srt, eid, npost):
        OPS.moe_int8_prefill_run(c2, c3, x, None, w1, w2, s1, s2, srt, eid, npost, tw, ids, 64,
                                 128, False)
        OPS.moe_fp8_run(c2, c3, x, w1, w2, s1, s2, None, tw, ids, srt, eid, npost, 2, 64, 64,
                        "silu", False, True, True)
        return c3 + 1

    def make(m):
        mk = lambda shape, dtype: torch.empty(shape, dtype=dtype, device="meta")  # noqa: E731
        return (mk((m * 2, 128), BF16), mk((m * 2, 256), BF16), mk((m, 256), BF16),
                mk((4, 256, 256), I8), mk((4, 256, 128), I8), mk((1024,), F32), mk((1024,), F32),
                mk((m, 2), F32), mk((m, 2), torch.int32), mk((m * 2 + 300,), torch.int32),
                mk((7,), torch.int32), mk((1,), torch.int32))

    torch._dynamo.reset()
    compiled = torch.compile(f, backend="aot_eager", dynamic=True, fullgraph=True)
    assert compiled(*make(5)).shape == (10, 256)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (9, 33, 1024):
            assert compiled(*make(m)).shape == (2 * m, 256)
    torch._dynamo.reset()


def test_no_python_fakes():
    for op in ("moe_fp8_run", "moe_int8_decode_run", "moe_int8_prefill_run", "moe_fp8_plan",
               "moe_int8_plan", "moe_fp8_scales", "moe_w8a8_blocks"):
        found = torch._library.simple_registry.singleton.find(f"strix::{op}")
        assert found.fake_impl.kernel is None, op


# --------------------------------------------------------------- the module


def test_schemas():
    sch = {op: getattr(OPS, op).default._schema for op in
           ("moe_fp8_plan", "moe_int8_plan", "moe_fp8_run", "moe_int8_decode_run",
            "moe_int8_prefill_run", "moe_fp8_scales", "moe_w8a8_blocks")}
    assert [a.name for a in sch["moe_fp8_scales"].arguments] == ["w", "s", "block"]
    assert [a.name for a in sch["moe_w8a8_blocks"].arguments] == ["tokens", "top_k",
                                                                 "num_experts"]
    assert len(sch["moe_fp8_plan"].returns) == 4 and len(sch["moe_int8_plan"].returns) == 4
    for op in ("moe_fp8_run", "moe_int8_decode_run", "moe_int8_prefill_run"):
        args = sch[op].arguments
        assert args[0].alias_info.is_write and args[1].alias_info.is_write, op


def test_classes_keep_their_vllm_side():
    from strix_vllm import moe_fp8, moe_int8

    for name in ("_strix_ok", "_decode_ok", "_scales"):
        assert not hasattr(moe._make_fp8_experts_cls(), name), name
    for name in ("_decode_ok", "_apply_decode", "_w8a8_prefill_ok", "_apply_w8a8_prefill"):
        assert not hasattr(moe._make_int8_experts_cls(), name), name
    assert moe._make_fp8_experts_cls().__name__ == "StrixFp8Experts"
    assert moe._make_int8_experts_cls().__name__ == "StrixInt8Experts"
    assert moe_fp8._make_fp8_experts_cls is moe._make_fp8_experts_cls
    assert moe_int8._make_int8_experts_cls is moe._make_int8_experts_cls
