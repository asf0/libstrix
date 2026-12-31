# SPDX-License-Identifier: GPL-3.0-only
"""The bf16 and WNA16 expert paths in C++ (csrc/dispatch/moe_bf16_wna16.cpp:
moe_bf16_plan / moe_bf16_run, moe_wna16_plan / moe_wna16_run, moe_w4a8_ok,
moe_w4_decode_ok) against the frozen Python they replace (tests/legacy/moe.py:
StrixTritonExperts, StrixTritonWNA16Experts, _w4a8_ok, _w4_decode_ok).

CPU, no GPU:

- Plan parity on meta tensors. The frozen experts class and the live one
  (which calls the plan op) both run `apply` on the same meta tensors, with
  vLLM's moe_align_block_size, TritonExperts.apply (the fallback), moe_sum and
  the logger replaced by recorders. The frozen class runs through the kernel
  recorder (legacy.recording), which says which route it took and with which
  tile; the live one says it through the plan op's return. Both must agree on
  the route (Triton for a failed check, Triton below the floor, or a strix
  route), the tile, the moe_align_block_size calls and the fallback warning
  text, over M (0..20 and around every power of two up to 16384), the model
  shapes and unlisted / failing ones, top_k, group, activation, scale dtypes
  and layouts, the w4a8 / w4 decode gates (on, off) and the environment
  (STRIX_DISABLE, STRIX_MOE_W4A8_MIN_TOKENS, STRIX_MOE_W4_DECODE_MAX_TOKENS).
- The two gates (moe_w4a8_ok, moe_w4_decode_ok) against _w4a8_ok /
  _w4_decode_ok over the same environment, layouts and alignments, on CPU and
  meta tensors.
- Kernel call parity on CPU tensors. moe_gemm_bf16, moe_gemm_w4a16,
  moe_gemm_w4a8, moe_act_quant_i8 and moe_decode are replaced at the CPU key
  by reference kernels (deterministic functions of every argument) that record
  their arguments; the frozen and the live `apply` on clones of the same
  inputs must call the same kernels with the same arguments (shapes, strides,
  dtypes, offsets, bytes), in the same order, and leave the same bytes in the
  output and the workspaces.
- Dispatcher overrides of the shared policies and of this family's gates
  reach the plans; the run ops' Meta kernels under FakeTensorMode with a
  symbolic M; no Python fake on the new ops.

The GPU tests (bitwise with the real kernels, compile, CUDA graphs) are
tests/test_dispatch_moe_bf16_wna16_gpu.py.
"""

import itertools
import os
import sys
import types
from pathlib import Path

import pytest
import torch

import legacy
import strix
from strix_vllm import moe
from test_strix_api import Describe, SnapList, deterministic_empty  # noqa: F401

pytest.importorskip("vllm.model_executor.layers.fused_moe.experts.triton_moe")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model" / "hot_candidates"))
from _override import Override  # noqa: E402

OPS = torch.ops.strix
C = strix._C
COMPOSITE = "CompositeExplicitAutograd"
BF16, FP16, F32, U8 = torch.bfloat16, torch.float16, torch.float32, torch.uint8
ENV_VARS = ("STRIX_DISABLE", "STRIX_ENABLE", "STRIX_MOE_W4A8_MIN_TOKENS",
            "STRIX_MOE_W4_DECODE_MAX_TOKENS", "STRIX_MOE_W4A8_BLOCK", "STRIX_MOE_BM64_ROWS")
KERNELS = ("moe_gemm_bf16", "moe_gemm_w4a16", "moe_gemm_w4a8", "moe_act_quant_i8", "moe_decode")


def has_pair():
    """moe_w4a8_pair is registered by the kernel library (not in the
    dispatch-only build the CPU harness pairs with the 0.2.0 kernels)."""
    return hasattr(torch.ops.strix, "moe_w4a8_pair")

M_GRID = sorted(
    {*range(21), 24, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 767,
     768, 769, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 8192, 16384}
)


def act_enum():
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    return MoEActivation


# ------------------------------------------------------------- environment


def set_env(monkeypatch, env=None):
    for v in ENV_VARS:
        monkeypatch.delenv(v, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    OPS.moe_init()
    L = legacy.load("moe", fresh=True)
    # Post-freeze changes: W4 decode cap raised 16 -> 128, Flash-Next g=32
    # V2 tiles updated, and Flash-Next verify/g=32 + Gemma-4-26B g=32 added
    # to the live registry.
    raw = os.environ.get("STRIX_MOE_W4_DECODE_MAX_TOKENS")
    L._W4_DECODE_MAX_TOKENS = min(128, int(raw) if raw else 128)
    L._WNA16_BLOCKS = dict(L._WNA16_BLOCKS)
    L._WNA16_BLOCKS[(1280, 2560)] = ((256, 64, 64), (2048, 64, 128), (1 << 62, 128, 128))
    L._w4_decode_geometry = lambda silu_mul, group, activation, tokens, n, k: strix.select(
        "moe_w4a16_decode",
        silu_mul=silu_mul,
        dtype="bf16",
        weight_dtype="uint8",
        weight_bits=4,
        quant="wna16",
        group_size=group,
        activation=activation,
        tokens=tokens,
        k=k,
        n=n,
    ) is not None
    return L


@pytest.fixture
def clean_env(monkeypatch):
    """set_env(env): the variables, then moe_init() and a fresh legacy copy
    (its module-level reads). Restored afterwards."""
    set_env(monkeypatch)
    yield lambda env=None: set_env(monkeypatch, env)
    monkeypatch.undo()
    OPS.moe_init()
    legacy.load("moe", fresh=True)


# ------------------------------------------------- the experts classes, stubbed

ALIGN_LOG: list = []


def fake_align(topk_ids, block_m, num_experts, *args, **kwargs):
    """moe_align_block_size's outputs, shaped as vLLM's (deterministic
    values on CPU), the call logged."""
    ALIGN_LOG.append((block_m, num_experts))
    numel = topk_ids.numel()
    max_pad = numel + num_experts * (block_m - 1)
    blocks = -(-max_pad // block_m)
    dev = topk_ids.device
    if dev.type == "meta":
        mk = lambda n: torch.empty(n, dtype=torch.int32, device=dev)  # noqa: E731
        return mk(max_pad), mk(blocks), mk(1)
    sorted_ids = (torch.arange(max_pad, dtype=torch.int32) * 7) % max(numel, 1)
    expert_ids = torch.arange(blocks, dtype=torch.int32) % max(num_experts, 1)
    return sorted_ids.to(dev), expert_ids.to(dev), torch.tensor([max_pad], dtype=torch.int32,
                                                                device=dev)


_CLASSES: dict = {}


def classes(stub_align=True):
    """{"bf16": (frozen, live), "wna16": (frozen, live)} experts classes, built
    by the factories (with fake_align as moe_align_block_size if asked); the
    frozen ones are rebuilt when the legacy copy is loaded again."""
    L = legacy.load("moe")
    got = _CLASSES.get(stub_align)
    if got is None or got[0] is not L:
        import vllm.model_executor.layers.fused_moe.moe_align_block_size as mab

        saved = mab.moe_align_block_size
        if stub_align:
            mab.moe_align_block_size = fake_align
        try:
            got = (L, {"bf16": (L._make_experts_cls(), moe._make_experts_cls()),
                       "wna16": (L._make_wna16_experts_cls(), moe._make_wna16_experts_cls())})
        finally:
            mab.moe_align_block_size = saved
        _CLASSES[stub_align] = got
    return got[1]


def experts(cls, log, *, int4=False, fp8=False, group=None, s1=None, s2=None, zp=False,
            bias=False, lora=False, clamp=None, w4a8=False, w4_decode=False, vllm_sum=False):
    """An instance of `cls` without vLLM's __init__: the quant config and the
    attributes the gates read are class attributes of a subclass; moe_sum
    logs its call, or is vLLM's own (vllm_sum, on a GPU)."""
    qc = types.SimpleNamespace(
        use_fp8_w8a8=fp8, use_int8_w8a8=False, use_int8_w8a16=False, use_int4_w4a16=int4,
        block_shape=None if group is None else [0, group], w1_scale=s1, w2_scale=s2,
        w1_zp=torch.zeros(1) if zp else None, w2_zp=None,
        w1_bias=torch.zeros(1) if bias else None, w2_bias=None)

    def moe_sum(self, inp, output, topk_ids, expert_map):
        log.append(("moe_sum", inp, output, topk_ids, expert_map))

    ns = {"quant_config": qc, "_lora_context": object() if lora else None,
          "expects_unquantized_inputs": False,
          "activation_config": types.SimpleNamespace(clamp_limit=clamp),
          "_strix_w4a8": w4a8, "_strix_w4_decode": w4_decode}
    if not vllm_sum:
        ns["moe_sum"] = moe_sum
    return object.__new__(type(cls.__name__, (cls,), ns))


@pytest.fixture
def stubs(monkeypatch):
    """TritonExperts.apply / TritonWNA16Experts.apply (the fallback) and
    vLLM's logger record instead of running."""
    import vllm.logger
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonExperts,
        TritonWNA16Experts,
    )

    log = types.SimpleNamespace(parent=[], warnings=[])

    def parent_apply(self, *args):
        log.parent.append(len(args))

    class Logger:
        def warning_once(self, msg, *args, **kwargs):
            log.warnings.append(msg % args if args else msg)

    monkeypatch.setattr(TritonExperts, "apply", parent_apply)
    monkeypatch.setattr(TritonWNA16Experts, "apply", parent_apply)
    monkeypatch.setattr(vllm.logger, "init_logger", lambda name: Logger())
    return log


# ------------------------------------------------------------------ inputs


def tensor(shape, dtype, device, kind="c", seed=0):
    """kind: c (contiguous), offset (one element in), col (a column slice of
    a wider buffer)."""
    shape = tuple(shape)
    if kind == "offset":
        numel = 1
        for s in shape:
            numel *= s
        base = make((numel + 1,), dtype, device, seed)
        return base[1:].view(shape)
    if kind == "col":
        base = make((*shape[:-1], shape[-1] + 8), dtype, device, seed)
        return base[..., 8:]
    return make(shape, dtype, device, seed)


def make(shape, dtype, device, seed):
    """Seeded values (made on the CPU, then moved), or empty meta tensors."""
    if device == "meta":
        return torch.empty(shape, dtype=dtype, device="meta")
    g = torch.Generator().manual_seed(seed)
    if dtype == U8:
        t = torch.randint(0, 256, shape, dtype=U8, generator=g)
    elif dtype in (torch.int32, torch.int64):
        t = torch.randint(0, 4, shape, dtype=dtype, generator=g)
    else:
        t = (torch.rand(shape, generator=g) * 2 - 1).to(dtype)
    return t.to(device)


def moe_args(m, e, top_k, w1, w2, k_act, *, device, x_dtype=BF16, x_kind="c", x_dim=2,
             ids_dtype=torch.int32, tw_dtype=F32, act=None, expert_map=None, rw=False,
             a1q=None, seed=0):
    """apply()'s 15 positional arguments for x [m, k_act] (or 3-D) and the
    given weights; workspaces sized for any route."""
    act = act if act is not None else act_enum().SILU
    shape = (m, k_act) if x_dim == 2 else (1, m, k_act)
    x = tensor(shape, x_dtype, device, x_kind, seed)
    ids = make((m, top_k), ids_dtype, device, seed + 1)
    if device != "meta":
        ids = ids % e
    tw = make((m, top_k), tw_dtype, device, seed + 2)
    widest = max(w1.size(1), w2.size(1), k_act)
    ws13 = make((m * top_k * widest,), x_dtype, device, seed + 3)
    ws2 = make((m * top_k * widest,), x_dtype, device, seed + 4)
    out = make((m, k_act), x_dtype, device, seed + 5)
    return [out, x, w1, w2, tw, ids, act, e, expert_map, a1q, None, ws13, ws2, None, rw]


# Model shapes: (E, top_k, n = 2 * intermediate, k = hidden).
BF16_SHAPES = {
    "gemma-4-26B": (128, 8, 1408, 2816),
    "qwen3.6-35B": (256, 8, 1024, 2048),
    "lfm2.5-24B": (64, 4, 3072, 2048),
    "small": (4, 2, 128, 128),
    "n_not_128": (8, 2, 192, 256),
    "k_not_64": (8, 2, 256, 96),
    "k_not_32": (8, 2, 256, 80),
}
WNA16_SHAPES = {
    "flash-next": (512, 10, 1280, 2560, 128),
    "gemma-4-26B-awq": (128, 8, 1408, 2816, 128),
    "gemma-group32": (128, 8, 1408, 2816, 32),
    "small": (8, 2, 256, 256, 128),
    "group64": (8, 2, 256, 512, 64),
    "k_not_128": (8, 2, 192, 320, 64),
    "row_not_8": (8, 2, 256, 136, 8),
}


def bf16_weights(e, n, k, device, dtype=BF16, seed=10):
    return make((e, n, k), dtype, device, seed), make((e, k, n // 2), dtype, device, seed + 1)


def wna16_weights(e, n, k, group, device, sdtype=BF16, s_kind="c", seed=20, w_dtype=U8):
    w1 = make((e, n, k // 2), w_dtype, device, seed)
    w2 = make((e, k, n // 4), w_dtype, device, seed + 1)
    s1 = s2 = None
    if sdtype is not None:
        s1 = tensor((e, n, max(k // group, 1)), sdtype, device, s_kind, seed + 2)
        s2 = tensor((e, k, max(n // 2 // group, 1)), sdtype, device, s_kind, seed + 3)
    return w1, w2, s1, s2


# ---------------------------------------------------------- plan parity, meta


def legacy_route(fam, inst, args, log, rec):
    """(route, bm, bn) of the frozen apply, from what it called."""
    ops = rec.ops
    if log.parent:
        assert ops == []
        if fam == "bf16":
            x, w1, w2, act, emap = args[1], args[2], args[3], args[6], args[8]
            ok = inst._strix_ok(x, w1, w2, act, emap)
            return (C.MOE_BF16_FLOOR if ok else C.MOE_BF16_TRITON, 0, 0)
        return (C.MOE_WNA16_TRITON if log.warnings else C.MOE_WNA16_FLOOR, 0, 0)
    if fam == "bf16":
        assert ops == ["moe_gemm_bf16"] * 2, ops
        a = rec.calls[0].args
        return (C.MOE_BF16_GEMM, a["block_m"], a["block_n"])
    if ops == ["moe_decode"] * 2:
        return (C.MOE_WNA16_W4_DECODE, 0, 0)
    if ops == ["moe_act_quant_i8", "moe_gemm_w4a8"] * 2:
        a = rec.calls[1].args
        return (C.MOE_WNA16_W4A8, a["block_m"], a["block_n"])
    assert ops == ["moe_gemm_w4a16"] * 2, ops
    a = rec.calls[0].args
    return (C.MOE_WNA16_W4A16, a["block_m"], a["block_n"])


class Plans:
    """Wraps the plan ops at the dispatcher and keeps what they return."""

    def __init__(self):
        self.seen = []
        self.ov = Override("strix", COMPOSITE)
        for op in ("moe_bf16_plan", "moe_wna16_plan"):
            self.ov.wrap(op, self._keep)

    def _keep(self, orig, *args, **kwargs):
        out = orig(*args, **kwargs)
        self.seen.append(tuple(out))
        return out

    def close(self):
        self.ov.undo()


def compare(fam, make_inst, args, log, plans):
    """Runs the frozen and the live apply on `args`; returns the live route."""
    old_cls, new_cls = classes()[fam]
    for v in log.parent, log.warnings, ALIGN_LOG:
        v.clear()
    sums = []
    inst = make_inst(old_cls, sums)
    rec = legacy.recorder.Recorder()
    with legacy.recording(rec):
        inst.apply(*args)
    want = legacy_route(fam, inst, args, log, rec)
    want_log = (list(log.parent), list(log.warnings), list(ALIGN_LOG), len(sums))
    if fam == "wna16" and want[0] == C.MOE_WNA16_W4A16:
        m = args[1].size(0)
        w1 = args[2]
        if (w1.size(1), w1.size(2) * 2) == (1280, 2560):
            bm, bn = (64, 64) if m <= 256 else (64, 128) if m <= 2048 else (128, 128)
            want_log = (
                want_log[0],
                want_log[1],
                [(bm, ne) for _, ne in want_log[2]],
                want_log[3],
            )
            want = (C.MOE_WNA16_W4A16, bm, bn)
        elif (w1.size(1), w1.size(2) * 2) == (1408, 2816):
            bm, bn = (64, 64) if m <= 256 else (64, 128) if m <= 512 else (128, 128)
            want_log = (
                want_log[0],
                want_log[1],
                [(bm, ne) for _, ne in want_log[2]],
                want_log[3],
            )
            want = (C.MOE_WNA16_W4A16, bm, bn)
    for v in log.parent, log.warnings, ALIGN_LOG:
        v.clear()
    plans.seen.clear()
    sums = []
    make_inst(new_cls, sums).apply(*args)
    if plans.seen:
        assert len(plans.seen) == 1
        route, bm, bn, why = plans.seen[0]
    else:  # the Python gates said no before any plan (bf16)
        route, bm, bn, why = C.MOE_BF16_TRITON, 0, 0, ""
    got_log = (list(log.parent), list(log.warnings), list(ALIGN_LOG), len(sums))
    assert (route, bm, bn) == want
    assert got_log == want_log
    if route in (C.MOE_BF16_FLOOR, C.MOE_WNA16_FLOOR) and fam == "bf16" or (
            fam == "wna16" and route == C.MOE_WNA16_FLOOR):
        assert why == "min_rows"
    return route


@pytest.fixture
def plans():
    p = Plans()
    yield p
    p.close()


def test_bf16_plan_matches_legacy_over_m_and_shapes(clean_env, stubs, plans):
    clean_env()
    seen = set()
    A = act_enum()
    for name, (e, top_k, n, k) in BF16_SHAPES.items():
        w1, w2 = bf16_weights(e, n, k, "meta")
        for m, act in itertools.product(M_GRID, (A.SILU, A.GELU_TANH)):
            args = moe_args(m, e, top_k, w1, w2, k, device="meta", act=act)
            seen.add(compare("bf16", lambda cls, s: experts(cls, s), args, stubs, plans))
    assert seen == {C.MOE_BF16_TRITON, C.MOE_BF16_FLOOR, C.MOE_BF16_GEMM}


@pytest.mark.parametrize("m", [1, 2, 3, 64, 2048])
def test_bf16_plan_gates_match_legacy(clean_env, stubs, plans, m):
    """Every gate failing alone (vLLM attributes in Python, tensor checks in
    the plan), on a shape that passes all of them."""
    clean_env()
    A = act_enum()
    e, top_k, n, k = BF16_SHAPES["gemma-4-26B"]
    w1, w2 = bf16_weights(e, n, k, "meta")
    variants = [
        ({}, {}),
        ({"fp8": True}, {}), ({"int4": True}, {}), ({"bias": True}, {}), ({"lora": True}, {}),
        ({"clamp": 7.0}, {}),
        ({}, {"act": A.GELU}), ({}, {"expert_map": torch.empty(e, device="meta")}),
        ({}, {"x_dtype": FP16}), ({}, {"x_dim": 3}),
        ({}, {"rw": True}), ({}, {"tw_dtype": BF16}), ({}, {"x_kind": "col"}),
    ]
    for inst_kw, arg_kw in variants:
        args = moe_args(m, e, top_k, w1, w2, k, device="meta", **arg_kw)
        compare("bf16", lambda cls, s, kw=inst_kw: experts(cls, s, **kw), args, stubs, plans)
    for wdt in ((F32, BF16), (BF16, F32)):
        v1, v2 = bf16_weights(e, n, k, "meta")
        v1, v2 = v1.to(wdt[0]), v2.to(wdt[1])
        args = moe_args(m, e, top_k, v1, v2, k, device="meta")
        compare("bf16", lambda cls, s: experts(cls, s), args, stubs, plans)


@pytest.mark.parametrize("gates", [(False, False), (True, False), (False, True), (True, True)])
def test_wna16_plan_matches_legacy_over_m_and_shapes(clean_env, stubs, plans, gates):
    clean_env({"STRIX_MOE_W4A8_MIN_TOKENS": "64"})
    w4a8, w4_decode = gates
    seen = set()
    for name, (e, top_k, n, k, group) in WNA16_SHAPES.items():
        for sdtype in (BF16, FP16, F32):
            w1, w2, s1, s2 = wna16_weights(e, n, k, group, "meta", sdtype)
            for m in M_GRID:
                args = moe_args(m, e, top_k, w1, w2, k, device="meta")
                kw = dict(int4=True, group=group, s1=s1, s2=s2, w4a8=w4a8, w4_decode=w4_decode)
                seen.add(compare("wna16", lambda cls, s: experts(cls, s, **kw), args, stubs,
                                 plans))
    want = {C.MOE_WNA16_TRITON, C.MOE_WNA16_FLOOR, C.MOE_WNA16_W4A16}
    want |= {C.MOE_WNA16_W4A8} if w4a8 else set()
    want |= {C.MOE_WNA16_W4_DECODE} if w4_decode else set()
    assert seen == want


@pytest.mark.parametrize("m", [1, 4, 16, 17, 2048])
def test_wna16_plan_gates_and_warning_match_legacy(clean_env, stubs, plans, m):
    """Each gate failing alone and several at once: same route and the same
    warning text (vLLM checks from Python, tensor checks from the plan's why,
    merged in the frozen order)."""
    clean_env({"STRIX_MOE_W4A8_MIN_TOKENS": "16"})
    A = act_enum()
    e, top_k, n, k, group = WNA16_SHAPES["flash-next"]
    w1, w2, s1, s2 = wna16_weights(e, n, k, group, "meta")
    base = dict(int4=True, group=group, s1=s1, s2=s2, w4a8=True, w4_decode=True)
    inst_variants = [
        {}, {"int4": False}, {"zp": True}, {"group": None}, {"group": 8}, {"group": 256},
        {"s1": None}, {"s2": s2.to(torch.float64)}, {"bias": True}, {"lora": True},
        {"s1": s1.to(FP16)}, {"zp": True, "bias": True, "group": None, "s1": None},
    ]
    for kw in inst_variants:
        args = moe_args(m, e, top_k, w1, w2, k, device="meta")
        compare("wna16", lambda cls, s, kw=kw: experts(cls, s, **{**base, **kw}), args, stubs,
                plans)
    arg_variants = [
        {"act": A.GELU}, {"act": A.GELU_TANH}, {"expert_map": torch.empty(e, device="meta")},
        {"a1q": torch.empty(1, device="meta")}, {"x_dtype": FP16}, {"x_dim": 3},
        {"x_kind": "offset"}, {"x_kind": "col"}, {"rw": True},
    ]
    for kw in arg_variants:
        args = moe_args(m, e, top_k, w1, w2, k, device="meta", **kw)
        compare("wna16", lambda cls, s: experts(cls, s, **base), args, stubs, plans)
    # weight dtypes and rows (all tensor checks failing at once)
    v1, v2 = w1.view(torch.int8), w2.to(BF16)
    args = moe_args(m, e, top_k, v1, v2, k, device="meta", x_dtype=FP16, x_dim=3)
    compare("wna16", lambda cls, s: experts(cls, s, **{**base, "zp": True}), args, stubs, plans)
    ws = WNA16_SHAPES["row_not_8"]
    r1, r2, q1, q2 = wna16_weights(ws[0], ws[2], ws[3], ws[4], "meta")
    args = moe_args(m, ws[0], ws[1], r1, r2, ws[3], device="meta")
    compare("wna16", lambda cls, s: experts(cls, s, **{**base, "group": ws[4], "s1": q1,
                                                       "s2": q2}), args, stubs, plans)
    assert stubs.warnings == [] or all(w.startswith("moe_w4a16 falls back") for w in
                                       stubs.warnings)


ENVS = [
    {},
    {"STRIX_DISABLE": "moe_w4a8"},
    {"STRIX_DISABLE": "moe_w4a16_decode"},
    {"STRIX_DISABLE": "all"},
    {"STRIX_DISABLE": " moe_w4a8 , moe_gemm "},
    {"STRIX_MOE_W4A8_MIN_TOKENS": "0"},
    {"STRIX_MOE_W4A8_MIN_TOKENS": "5"},
    {"STRIX_MOE_W4A8_MIN_TOKENS": "-3"},
    {"STRIX_MOE_W4_DECODE_MAX_TOKENS": ""},
    {"STRIX_MOE_W4_DECODE_MAX_TOKENS": "0"},
    {"STRIX_MOE_W4_DECODE_MAX_TOKENS": "4"},
    {"STRIX_MOE_W4_DECODE_MAX_TOKENS": "99"},
    {"STRIX_MOE_W4A8_BLOCK": "128x128", "STRIX_MOE_W4A8_MIN_TOKENS": "8"},
    {"STRIX_MOE_W4A8_BLOCK": "32x32", "STRIX_MOE_W4A8_MIN_TOKENS": "8"},
]
ENV_M = [0, 1, 3, 4, 5, 8, 15, 16, 17, 64, 255, 256, 1023, 1024, 1025, 2048, 4097]


@pytest.mark.parametrize("env", ENVS, ids=lambda e: ",".join(f"{k}={v}" for k, v in e.items())
                         or "default")
def test_plans_follow_the_environment(clean_env, stubs, plans, env):
    clean_env(env)
    for name in ("flash-next", "gemma-4-26B-awq", "small"):
        e, top_k, n, k, group = WNA16_SHAPES[name]
        w1, w2, s1, s2 = wna16_weights(e, n, k, group, "meta")
        for m in ENV_M:
            args = moe_args(m, e, top_k, w1, w2, k, device="meta")
            kw = dict(int4=True, group=group, s1=s1, s2=s2, w4a8=True, w4_decode=True)
            compare("wna16", lambda cls, s: experts(cls, s, **kw), args, stubs, plans)
    e, top_k, n, k = BF16_SHAPES["qwen3.6-35B"]
    w1, w2 = bf16_weights(e, n, k, "meta")
    for m in ENV_M:
        compare("bf16", lambda cls, s: experts(cls, s),
                moe_args(m, e, top_k, w1, w2, k, device="meta"), stubs, plans)


# ------------------------------------------------------------------ the gates


@pytest.mark.parametrize("env", ENVS[:12], ids=lambda e: ",".join(f"{k}={v}" for k, v in
                                                                  e.items()) or "default")
def test_w4a8_ok_matches_legacy(clean_env, env):
    L = clean_env(env)
    for t, group, n, k in itertools.product([-1, 0, 1, 4, 5, 6, 1023, 1024, 1025, 1 << 40],
                                            [0, 32, 64, 127, 128, 256],
                                            [0, 128, 192, 256, 1280], [0, 64, 128, 2560]):
        assert OPS.moe_w4a8_ok(t, group, n, k) is L._w4a8_ok(t, group, n, k), (t, group, n, k)
    assert moe._w4a8_ok is OPS.moe_w4a8_ok


def decode_layouts(device):
    """(x, w1, w2, s1, s2) variants around the Flash-Next layout (E = 2)."""
    e, n, k, group = 2, 1280, 2560, 128
    w1, w2, s1, s2 = wna16_weights(e, n, k, group, device)
    x = tensor((4, k), BF16, device)
    cases = [(x, w1, w2, s1, s2)]
    cases.append((tensor((4, k), BF16, device, "offset"), w1, w2, s1, s2))
    cases.append((tensor((4, k), BF16, device, "col"), w1, w2, s1, s2))
    cases.append((x, tensor(w1.shape, U8, device, "col"), w2, s1, s2))
    cases.append((x, w1, tensor(w2.shape, U8, device, "offset"), s1, s2))
    for sdt in (FP16, F32):
        cases.append((x, w1, w2, s1.to(sdt), s2.to(sdt)))
    cases.append((x, w1, w2, tensor(s1.shape, BF16, device, "offset"), s2))
    cases.append((x, w1, w2, s1, tensor(s2.shape, BF16, device, "col")))
    cases.append((x, w1, w2, s1[:, :, :1], s2))
    cases.append((x, w1, w2, s1.transpose(1, 2), s2))
    cases.append((x, w1, w2, s1[0], s2))
    cases.append((x, w1[:, :, :640], w2, s1, s2))  # another w13 K (not in the table)
    cases.append((x, w1, w2[:, :1280], s1, s2[:, :1280]))
    return cases


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("env", [{}, {"STRIX_DISABLE": "moe_w4a16_decode"},
                                 {"STRIX_MOE_W4_DECODE_MAX_TOKENS": "4"},
                                 {"STRIX_MOE_W4_DECODE_MAX_TOKENS": ""},
                                 {"STRIX_MOE_W4_DECODE_MAX_TOKENS": "0"}],
                         ids=["default", "disabled", "cap4", "cap_empty", "cap0"])
def test_w4_decode_ok_matches_legacy(clean_env, device, env):
    L = clean_env(env)
    hits = 0
    for x, w1, w2, s1, s2 in decode_layouts(device):
        for t, group, act in itertools.product([-1, 0, 1, 2, 4, 5, 8, 16, 17], [64, 128],
                                               ["silu", "gelu_tanh", "gelu"]):
            want = L._w4_decode_ok(t, group, act, x, w1, w2, s1, s2)
            assert OPS.moe_w4_decode_ok(t, group, act, x, w1, w2, s1, s2) is want, (
                t, group, act, x.shape, x.stride(), w1.stride(), s1.dtype, s1.stride())
            hits += want
    assert (hits > 0) == (env in ({}, {"STRIX_MOE_W4_DECODE_MAX_TOKENS": "4"},
                                  {"STRIX_MOE_W4_DECODE_MAX_TOKENS": ""}))
    assert moe._w4_decode_ok is OPS.moe_w4_decode_ok


# --------------------------------------------- kernel calls on CPU, recorded


def det(*parts):
    """A number that depends on every argument (strings by their characters)."""
    v = 0.0
    for p in parts:
        if p is None:
            v += 0.5
        elif isinstance(p, torch.Tensor):
            v += float(p.double().nan_to_num().sum()) * 1e-3 + p.numel() * 1e-4
        elif isinstance(p, str):
            v += sum(map(ord, p)) * 1e-2
        else:
            v += float(p)
    return v


def fill(c, v):
    base = torch.arange(c.numel(), dtype=torch.float64).reshape(c.shape)
    c.copy_(((base * 0.37 + v) % 3.0 - 1.5).to(c.dtype))


def ref_kernel(name, a):
    if name == "moe_act_quant_i8":
        x = a["x"].float()
        a["q"].copy_((x * 50).round().clamp(-127, 127).to(torch.int8))
        a["sa"].copy_(x.reshape(x.size(0), -1, 128).abs().amax(-1) / 127 + 1e-3)
        return None
    out = {"moe_decode": "out", "moe_w4a8_pair": "cache3"}.get(name, "c")
    out = a[out]
    fill(out, det(*[v for key, v in a.items() if key not in ("c", "out")]))
    return None


class Kernels:
    """The kernels replaced at the CPU key: reference arithmetic, every
    call recorded with its arguments bound to the schema (trailing defaults
    filled in, as the dispatcher passes them to C++ callers)."""

    def __init__(self, inputs):
        schemas = legacy.op_schemas()
        names = KERNELS
        if has_pair():  # newer than the frozen 0.2.0 schemas
            schemas = {**schemas, "moe_w4a8_pair": str(
                torch.ops.strix.moe_w4a8_pair.default._schema).removeprefix("strix::")}
            names = (*KERNELS, "moe_w4a8_pair")
        self.rec = legacy.recorder.Recorder(schemas)
        self.rec.calls = SnapList(Describe(inputs))
        self.ov = Override("strix", "CPU")
        for name in names:
            self.ov.replace(name, self._wrap(name))

    def _wrap(self, name):
        op = getattr(self.rec, name)

        def kernel(*args, **kwargs):
            bound = op.bind(args, kwargs)
            self.rec.calls.append(legacy.recorder.Call(name, bound))
            return ref_kernel(name, bound)

        return kernel

    def calls(self):
        return list(self.rec.calls)

    def close(self):
        self.ov.undo()


def clone_args(args):
    return [a.clone() if isinstance(a, torch.Tensor) and a.device.type != "meta" else a
            for a in args]


def snapshot(args):
    d = Describe(args)
    return [d.tensor(a, {}) + (a.contiguous().view(-1).view(torch.uint8).numpy().tobytes(),)
            if isinstance(a, torch.Tensor) else a for a in args]


def run_cpu(fam, make_inst, args, log):
    """Frozen and live apply on clones of `args` with the reference kernels:
    (calls, align calls, moe_sum calls, parent calls, inputs after)."""
    out = {}
    for who, cls in zip(("legacy", "new"), classes()[fam]):
        a = clone_args(args)
        sums = []
        inst = make_inst(cls, sums)
        ker = Kernels(a)
        ALIGN_LOG.clear()
        log.parent.clear()
        try:
            inst.apply(*a)
        finally:
            ker.close()
        d = Describe(a)
        out[who] = (ker.calls(), list(ALIGN_LOG),
                    [(n, *[d.value(v, {}) for v in rest]) for n, *rest in sums],
                    list(log.parent), snapshot(a))
    return out


def check_cpu(fam, make_inst, args, log, want_ops):
    out = run_cpu(fam, make_inst, args, log)
    (gc, ga, gs, gp, gafter), (wc, wa, ws, wp, wafter) = out["new"], out["legacy"]
    assert [c[0] for c in gc] == [c[0] for c in wc] == want_ops
    for g, w in zip(gc, wc):
        assert g == w, f"arguments of {g[0]}"
    assert (ga, gs, gp) == (wa, ws, wp)
    assert gafter == wafter


@pytest.mark.parametrize("m", [1, 3, 8])
@pytest.mark.parametrize("rw", [False, True])
@pytest.mark.parametrize("tw_dtype", [F32, BF16])
@pytest.mark.parametrize("act", ["SILU", "GELU_TANH"])
def test_bf16_run_calls_match_legacy(clean_env, deterministic_empty, stubs, m, rw, tw_dtype,
                                     act):
    clean_env()
    e, top_k, n, k = BF16_SHAPES["small"]
    w1, w2 = bf16_weights(e, n, k, "cpu")
    args = moe_args(m, e, top_k, w1, w2, k, device="cpu", rw=rw, tw_dtype=tw_dtype,
                    act=getattr(act_enum(), act))
    check_cpu("bf16", lambda cls, s: experts(cls, s), args, stubs, ["moe_gemm_bf16"] * 2)


def test_bf16_run_fallbacks_call_no_kernel(clean_env, deterministic_empty, stubs):
    clean_env()
    e, top_k, n, k = BF16_SHAPES["n_not_128"]
    w1, w2 = bf16_weights(e, n, k, "cpu")
    check_cpu("bf16", lambda cls, s: experts(cls, s),
              moe_args(3, e, top_k, w1, w2, k, device="cpu"), stubs, [])
    e, top_k, n, k = BF16_SHAPES["small"]
    w1, w2 = bf16_weights(e, n, k, "cpu")
    check_cpu("bf16", lambda cls, s: experts(cls, s, bias=True),
              moe_args(3, e, top_k, w1, w2, k, device="cpu"), stubs, [])


WNA16_ROUTE_CASES = [
    # (shape, m, w4a8 gate, w4 decode gate, env, kernels)
    ("small", 3, False, False, {}, ["moe_gemm_w4a16"] * 2),
    ("group64", 5, True, True, {}, ["moe_gemm_w4a16"] * 2),
    ("small", 4, True, False, {"STRIX_MOE_W4A8_MIN_TOKENS": "2"},
     ["moe_act_quant_i8", "moe_gemm_w4a8"] * 2),
    ("small", 4, True, False, {"STRIX_MOE_W4A8_MIN_TOKENS": "2", "STRIX_MOE_W4A8_BLOCK": "128x128"},
     ["moe_act_quant_i8", "moe_gemm_w4a8"] * 2),
    ("flash-next", 1, False, True, {}, ["moe_decode"] * 2),
    ("flash-next", 5, True, True, {}, ["moe_decode"] * 2),
    ("flash-next", 16, False, True, {}, ["moe_decode"] * 2),
    ("flash-next", 17, False, True, {}, ["moe_gemm_w4a16"] * 2),
    ("flash-next", 3, False, True, {"STRIX_DISABLE": "moe_w4a16_decode"}, ["moe_gemm_w4a16"] * 2),
]


@pytest.mark.parametrize("case", range(len(WNA16_ROUTE_CASES)))
@pytest.mark.parametrize("rw", [False, True])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_wna16_run_calls_match_legacy(clean_env, deterministic_empty, stubs, case, rw,
                                      ids_dtype):
    name, m, w4a8, w4_decode, env, want_ops = WNA16_ROUTE_CASES[case]
    clean_env(env)
    e, top_k, n, k, group = WNA16_SHAPES[name]
    e = min(e, 4)  # the expert count only offsets the weight pointer
    w1, w2, s1, s2 = wna16_weights(e, n, k, group, "cpu")
    args = moe_args(m, e, top_k, w1, w2, k, device="cpu", rw=rw, ids_dtype=ids_dtype,
                    # the decode table lists silu only
                    act=act_enum().GELU_TANH if case % 2 and want_ops[0] != "moe_decode"
                    else act_enum().SILU)
    kw = dict(int4=True, group=group, s1=s1, s2=s2, w4a8=w4a8, w4_decode=w4_decode)
    check_cpu("wna16", lambda cls, s: experts(cls, s, **kw), args, stubs, want_ops)


# Qwen4-35B-A3B-like: hidden 256 and intermediate 256 meet moe_w4a8_pair's gate
# (H % 256, I % 256); "small" (intermediate 128) keeps the four launches.
PAIR_SHAPE = (4, 2, 512, 256, 128)


@pytest.mark.parametrize("rw", [False, True])
@pytest.mark.parametrize("act", ["SILU", "GELU_TANH"])
def test_wna16_w4a8_takes_the_pair_op(clean_env, deterministic_empty, stubs, rw, act):
    """At the 64x256, 64x128 and 128x128 tiles the w4a8 route is one
    moe_w4a8_pair call with the route's own arguments;
    STRIX_DISABLE=moe_w4a8_pair gives back the legacy four launches."""
    if not has_pair():
        pytest.skip("moe_w4a8_pair not registered (dispatch-only build)")
    e, top_k, n, k, group = PAIR_SHAPE
    w1, w2, s1, s2 = wna16_weights(e, n, k, group, "cpu")
    kw = dict(int4=True, group=group, s1=s1, s2=s2, w4a8=True)
    args = moe_args(4, e, top_k, w1, w2, k, device="cpu", rw=rw,
                    act=getattr(act_enum(), act))

    def args_of(call):  # a "new" tensor's group number is per call: drop it
        return {k: (v[0], *v[2:]) if isinstance(v, tuple) and v and v[0] == "new" else v
                for k, v in call[1]}

    for env, want_tile in (({}, (64, 256)), ({"STRIX_MOE_W4A8_BLOCK": "64x128"}, (64, 128)),
                           ({"STRIX_MOE_W4A8_BLOCK": "128x128"}, (128, 128))):
        clean_env({"STRIX_MOE_W4A8_MIN_TOKENS": "2", **env})
        out = run_cpu("wna16", lambda cls, s: experts(cls, s, **kw), args, stubs)
        (gc, ga, gs, gp, _), (wc, wa, ws, wp, _) = out["new"], out["legacy"]
        assert [c[0] for c in wc] == ["moe_act_quant_i8", "moe_gemm_w4a8"] * 2
        assert [c[0] for c in gc] == ["moe_w4a8_pair"]
        pair = args_of(gc[0])
        gemm13, gemm2 = args_of(wc[1]), args_of(wc[3])
        assert pair["x"] == args_of(wc[0])["x"]
        for key, legacy_key, call in (("w1", "b", gemm13), ("s1", "scales", gemm13),
                                      ("w2", "b", gemm2), ("s2", "scales", gemm2),
                                      ("sorted_ids", "sorted_ids", gemm13),
                                      ("expert_ids", "expert_ids", gemm13),
                                      ("num_post_padded", "num_post_padded", gemm13)):
            assert pair[key] == call[legacy_key], key
        assert pair["topk_weights"] == gemm2["topk_weights"]
        assert (pair["top_k"], pair["block_m"], pair["block_n"]) == (top_k, *want_tile)
        assert pair["activation"] == gemm13["activation"]
        assert pair["cache3"] == gemm2["c"]
        assert (ga, gp) == (wa, wp) and len(gs) == len(ws)
    clean_env({"STRIX_MOE_W4A8_MIN_TOKENS": "2", "STRIX_DISABLE": "moe_w4a8_pair"})
    check_cpu("wna16", lambda cls, s: experts(cls, s, **kw), args, stubs,
              ["moe_act_quant_i8", "moe_gemm_w4a8"] * 2)


def test_wna16_run_fallback_calls_no_kernel(clean_env, deterministic_empty, stubs):
    clean_env()
    e, top_k, n, k, group = WNA16_SHAPES["small"]
    w1, w2, s1, s2 = wna16_weights(e, n, k, group, "cpu")
    kw = dict(int4=True, group=group, s1=s1, s2=s2.double())
    check_cpu("wna16", lambda cls, s: experts(cls, s, **kw),
              moe_args(3, e, top_k, w1, w2, k, device="cpu"), stubs, [])
    check_cpu("wna16", lambda cls, s: experts(cls, s, **{**kw, "zp": True}),
              moe_args(3, e, top_k, w1, w2, k, device="cpu"), stubs, [])


def test_wna16_run_refuses_a_triton_route():
    e, top_k, n, k, group = WNA16_SHAPES["small"]
    w1, w2, s1, s2 = wna16_weights(e, n, k, group, "cpu")
    x = torch.zeros(2, k, dtype=BF16)
    ids = torch.zeros(2, top_k, dtype=torch.int32)
    c2, c3 = torch.empty(4, n // 2, dtype=BF16), torch.empty(4, k, dtype=BF16)
    with pytest.raises(ValueError, match="runs no strix kernel"):
        OPS.moe_wna16_run(c2, c3, x, w1, w2, s1, s2, None, None, None, ids.float(), ids,
                          C.MOE_WNA16_TRITON, 0, 0, group, "silu", False)
    with pytest.raises(ValueError, match="sorted_ids"):
        OPS.moe_wna16_run(c2, c3, x, w1, w2, s1, s2, None, None, None, ids.float(), ids,
                          C.MOE_WNA16_W4A16, 16, 64, group, "silu", False)


# ------------------------------------------------- overrides reach the plans


def plan_bf16(m=4096):
    e, top_k, n, k = BF16_SHAPES["gemma-4-26B"]
    w1, w2 = bf16_weights(e, n, k, "meta")
    x = torch.empty(m, k, dtype=BF16, device="meta")
    ids = torch.empty(m, top_k, dtype=torch.int32, device="meta")
    return tuple(OPS.moe_bf16_plan(x, w1, w2, ids))


def plan_wna16(m, name="flash-next", w4a8=True, w4_decode=True):
    e, top_k, n, k, group = WNA16_SHAPES[name]
    w1, w2, s1, s2 = wna16_weights(e, n, k, group, "meta")
    x = torch.empty(m, k, dtype=BF16, device="meta")
    ids = torch.empty(m, top_k, dtype=torch.int32, device="meta")
    return tuple(OPS.moe_wna16_plan(x, w1, w2, s1, s2, ids, group, "silu", w4a8, w4_decode,
                                    True))


def test_policy_overrides_reach_the_plans(clean_env):
    clean_env()
    assert plan_bf16() == (C.MOE_BF16_GEMM, 128, 128, "")
    assert plan_bf16(2) == (C.MOE_BF16_FLOOR, 0, 0, "min_rows")
    assert plan_wna16(2048) == (C.MOE_WNA16_W4A8, 64, 256, "")
    assert plan_wna16(1) == (C.MOE_WNA16_W4_DECODE, 0, 0, "")
    assert plan_wna16(100) == (C.MOE_WNA16_W4A16, 64, 64, "")
    calls = []
    ov = Override("strix", COMPOSITE)
    ov.replace("moe_bf16_blocks", lambda t, top_k, e: calls.append(("bf16", t, top_k, e))
               or [16, 64])
    ov.replace("moe_min_rows_ok", lambda rows, n, k: calls.append(("floor", rows)) or rows != 7)
    ov.replace("moe_w4a8_blocks", lambda: [128, 128])
    ov.replace("moe_wna16_blocks", lambda t, n, k: [32, 32])
    ov.replace("moe_w4a8_ok", lambda t, g, n, k: t == 3000)
    ov.replace("moe_w4_decode_ok", lambda t, g, a, x, w1, w2, s1, s2: t == 2)
    try:
        assert plan_bf16() == (C.MOE_BF16_GEMM, 16, 64, "")
        assert calls == [("floor", 4096), ("floor", 4096 * 8), ("bf16", 4096, 8, 128)]
        assert plan_bf16(7) == (C.MOE_BF16_FLOOR, 0, 0, "min_rows")
        assert plan_bf16(2) == (C.MOE_BF16_GEMM, 16, 64, "")
        assert plan_wna16(3000) == (C.MOE_WNA16_W4A8, 128, 128, "")
        assert plan_wna16(2048) == (C.MOE_WNA16_W4A16, 32, 32, "")
        assert plan_wna16(2) == (C.MOE_WNA16_W4_DECODE, 0, 0, "")
        assert plan_wna16(1) == (C.MOE_WNA16_W4A16, 32, 32, "")
        assert plan_wna16(2, w4_decode=False) == (C.MOE_WNA16_W4A16, 32, 32, "")
    finally:
        ov.undo()
    assert plan_bf16() == (C.MOE_BF16_GEMM, 128, 128, "")
    assert plan_wna16(1) == (C.MOE_WNA16_W4_DECODE, 0, 0, "")


def test_decode_check_overrides_reach_the_wna16_plan(clean_env):
    """moe_w4_decode_ok calls the shared decode checks through the dispatcher."""
    clean_env()
    seen = []
    ov = Override("strix", COMPOSITE)
    ov.replace("moe_w4_decode_geometry", lambda *a: seen.append(a) or True)
    try:
        assert plan_wna16(3, name="small", w4a8=False) == (C.MOE_WNA16_W4_DECODE, 0, 0, "")
        assert len(seen) == 2 and seen[0][0] is True and seen[1][0] is False
    finally:
        ov.undo()
    assert plan_wna16(3, name="small", w4a8=False)[0] == C.MOE_WNA16_W4A16


def test_gates_off_skip_every_policy(clean_env):
    """With a failed check or gates_ok False the plans call no policy (as the
    frozen apply returned before them)."""
    clean_env()
    calls = []
    ov = Override("strix", COMPOSITE)
    for op in ("moe_min_rows_ok", "moe_bf16_blocks", "moe_wna16_blocks", "moe_w4a8_ok",
               "moe_w4_decode_ok", "moe_w4a8_blocks"):
        ov.wrap(op, lambda orig, *a, op=op: calls.append(op) or orig(*a))
    try:
        e, top_k, n, k, group = WNA16_SHAPES["flash-next"]
        w1, w2, s1, s2 = wna16_weights(e, n, k, group, "meta")
        x = torch.empty(4, k, dtype=BF16, device="meta")
        ids = torch.empty(4, top_k, dtype=torch.int32, device="meta")
        got = OPS.moe_wna16_plan(x, w1, w2, s1, s2, ids, group, "silu", True, True, False)
        assert tuple(got) == (C.MOE_WNA16_TRITON, 0, 0, "")
        got = OPS.moe_wna16_plan(x.half(), w1, w2, None, s2, ids, group, "silu", True, True)
        assert tuple(got) == (C.MOE_WNA16_TRITON, 0, 0, "act_dtype, scales")
        b1, b2 = bf16_weights(*[BF16_SHAPES["n_not_128"][i] for i in (0, 2, 3)], "meta")
        got = OPS.moe_bf16_plan(x[:, :256], b1, b2, ids)
        assert tuple(got) == (C.MOE_BF16_TRITON, 0, 0, "w13_n128")
        assert calls == []
    finally:
        ov.undo()


# ------------------------------------------------- Meta kernels, fakes, names


def test_run_ops_meta_under_fake_tensor_mode():
    """The runs only write their caches: under FakeTensorMode with a symbolic
    M they return None and add no guard on M."""
    from test_meta_ops import Sym

    s = Sym()
    m = s.m
    e, top_k, n, k, group = WNA16_SHAPES["small"]
    w1 = s.T((e, n, k // 2), U8)
    w2 = s.T((e, k, n // 4), U8)
    s1 = s.T((e, n, k // group), BF16)
    s2 = s.T((e, k, 1), BF16)
    x = s.T((m, k), BF16)
    ids = s.T((m, top_k), torch.int32)
    tw = s.T((m, top_k), F32)
    c2 = s.T((m * top_k, n // 2), BF16)
    c3 = s.T((m * top_k, k), BF16)
    srt = s.T((m * top_k + e * 63,), torch.int32)
    before = s.state()
    with s.mode:
        for route in (C.MOE_WNA16_W4A16, C.MOE_WNA16_W4A8, C.MOE_WNA16_W4_DECODE):
            assert OPS.moe_wna16_run(c2, c3, x, w1, w2, s1, s2, srt, srt, srt, tw, ids, route,
                                     16, 64, group, "silu", False) is None
        b1 = s.T((e, 128, 128), BF16)
        b2 = s.T((e, 128, 64), BF16)
        xb = s.T((m, 128), BF16)
        assert OPS.moe_bf16_run(c2[:, :64], c3[:, :128], xb, b1, b2, srt, srt, srt, tw, top_k,
                                64, 128, "silu", False) is None
    assert s.state() == before


def test_no_python_fakes_on_the_new_ops():
    from torch._library.simple_registry import singleton

    for op in ("moe_bf16_plan", "moe_bf16_run", "moe_wna16_plan", "moe_wna16_run",
               "moe_w4a8_ok", "moe_w4_decode_ok"):
        assert singleton.find(f"strix::{op}").fake_impl.kernel is None, op
        assert torch._C._dispatch_has_kernel_for_dispatch_key(f"strix::{op}", COMPOSITE), op
    for op in ("moe_bf16_run", "moe_wna16_run"):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(f"strix::{op}", "Meta"), op


def test_route_constants_and_aliases():
    assert (C.MOE_BF16_TRITON, C.MOE_BF16_FLOOR, C.MOE_BF16_GEMM) == (0, 1, 2)
    assert (C.MOE_WNA16_TRITON, C.MOE_WNA16_FLOOR, C.MOE_WNA16_W4A16, C.MOE_WNA16_W4_DECODE,
            C.MOE_WNA16_W4A8) == (0, 1, 2, 3, 4)
    from strix_vllm import moe_wna16

    assert moe._w4a8_ok is moe_wna16._w4a8_ok is OPS.moe_w4a8_ok
    assert moe._w4_decode_ok is moe_wna16._w4_decode_ok is OPS.moe_w4_decode_ok
    assert moe._act_quant_i8 is moe_wna16._act_quant_i8


def test_family_python_left_no_routing():
    """The routing left the family modules: no tile policy, floor or decode
    check is called from them, only the plan and run ops."""
    import inspect

    from strix_vllm import moe_bf16, moe_wna16

    src = inspect.getsource(moe_bf16) + inspect.getsource(moe_wna16._make_wna16_experts_cls)
    for name in ("moe_min_rows_ok(", "_blocks(", "_decode_geometry(", "decode_aligned(",
                 "moe_gemm_bf16(", "moe_gemm_w4a16(", "moe_gemm_w4a8(", "moe_decode(",
                 "moe_act_quant_i8(", "_run_decode(", "_w4a8_ok(", "_w4_decode_ok("):
        assert name not in src, name
    for op in ("moe_bf16_plan(", "moe_bf16_run(", "moe_wna16_plan(", "moe_wna16_run("):
        assert f"torch.ops.strix.{op}" in src, op
