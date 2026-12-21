# SPDX-License-Identifier: GPL-3.0-only
"""The FP8 and int8 W8A8 expert paths in C++ (moe_fp8_plan / moe_fp8_run,
moe_int8_plan / moe_int8_decode_run / moe_int8_prefill_run) against the
frozen Python (tests/legacy/moe.py), with the real HIP kernels, vLLM's
moe_align_block_size and moe_sum. GPU only (gfx1151); the CPU half is
tests/test_dispatch_moe_fp8_int8.py.

- bitwise: the legacy experts' `apply` and the new one on the same inputs,
  every strix route (FP8 decode, moe_gemm_fp8_raw, moe_gemm_fp8 and the mixed
  raw w13 / bf16 w2; int8 decode with bf16 and int8 activations, int8
  prefill at each tile), block and per-channel scales, padded rows, routing
  weights on the input or the output: output and both workspaces
  `torch.equal` (bytes).
- torch.compile(fullgraph=True, dynamic=True), inductor and aot_eager: the
  run ops equal eager bit for bit, no recompile across M.
- CUDA graphs: the whole new `apply` (plan included) captured at M = 1, 4, 8,
  16 and replayed on new activations and routings equals the legacy eager
  `apply`.

Run (one GPU job at a time; see AGENTS.md):
    bench/container/run.sh python -m pytest tests/test_dispatch_moe_fp8_int8_gpu.py -q
"""

import os
import types

import pytest
import torch
import torch._dynamo

import legacy
import strix
from strix_vllm import moe
from test_strix_api import deterministic_empty  # noqa: F401  (autouse)

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

OPS = torch.ops.strix
BF16, F32, FP8, I8 = torch.bfloat16, torch.float32, torch.float8_e4m3fn, torch.int8


def leg():
    return legacy.load("moe")


def _sync_w8a8_min(L):
    if "STRIX_MOE_W8A8_PREFILL_MIN_TOKENS" not in os.environ:
        L._W8A8_PREFILL_MIN_TOKENS = 128
    return L


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for v in ("STRIX_MOE_BM64_ROWS", "STRIX_MOE_W8A8_DECODE_MAX_TOKENS",
              "STRIX_MOE_W8A8_PREFILL_MIN_TOKENS", "STRIX_MOE_FP8_DECODE_MAX_TOKENS",
              "STRIX_MOE_W8A8_BLOCK", "STRIX_DISABLE", "STRIX_ENABLE"):
        monkeypatch.delenv(v, raising=False)
    OPS.moe_init()
    _sync_w8a8_min(legacy.load("moe", fresh=True))
    yield monkeypatch
    monkeypatch.undo()
    OPS.moe_init()
    _sync_w8a8_min(legacy.load("moe", fresh=True))


def act_enum(name):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    return MoEActivation(name)


def experts(cls, *, block, s1, s2, **attrs):
    """An experts object without vLLM's constructor (vLLM's moe_sum)."""
    inst = object.__new__(cls)
    inst.quant_config = types.SimpleNamespace(
        block_shape=block, per_act_token_quant=True, w1_scale=s1, w2_scale=s2, w1_bias=None,
        w2_bias=None, use_fp8_w8a8=True, use_int8_w8a8=True)
    inst.activation_config = types.SimpleNamespace(clamp_limit=None)
    inst._lora_context = None
    for k, v in attrs.items():
        setattr(inst, k, v)
    return inst


def gen(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


# (label, E, top_k, H, I, scheme): Qwen3.6-35B-A3B-FP8 and gemma-4-26B-A4B FP8
# shapes with fewer experts, and LFM2.5's block shape (keyed raw tiles).
FP8_MODELS = [
    ("qwen3.6-fp8", 32, 8, 2048, 512, "block"),
    ("gemma-4-26b-fp8", 16, 8, 2816, 704, "channel"),
    ("lfm2.5-fp8", 16, 4, 2048, 1536, "block"),
]


def fp8_weights(e, h, i, scheme, seed=0):
    g = gen(seed)

    def w(n, k):
        q = (torch.randn((e, n, k), device="cuda", generator=g) * 40).clamp(-448, 448).to(FP8)
        return OPS.moe_pad_fp8_rows(q)  # as prepare_fp8_weights lays them out

    def s(n, k):
        if scheme == "block":
            return torch.rand((e, n // 128, k // 128), device="cuda", generator=g) * 2e-4 + 2e-5
        return torch.rand((e, n), device="cuda", generator=g) * 2e-4 + 2e-5

    return w(2 * i, h), w(h, i), s(2 * i, h), s(h, i)


def call_inputs(m, e, top_k, h, n1, seed, x=None):
    g = gen(seed)
    x = torch.randn((m, h), device="cuda", generator=g).to(BF16) if x is None else x
    ids = torch.stack([torch.randperm(e, device="cuda", generator=g)[:top_k] for _ in range(m)])
    ids = ids.to(torch.int32)
    tw = torch.rand((m, top_k), device="cuda", generator=g)
    slots = m * top_k
    ws13 = torch.full((slots * max(n1, 2 * h),), float("nan"), device="cuda", dtype=BF16)
    ws2 = torch.full((slots * max(n1, 2 * h),), float("nan"), device="cuda", dtype=BF16)
    out = torch.zeros((m, h), device="cuda", dtype=BF16)
    return out, x, ids, tw, ws13, ws2


def apply_args(out, x, w1, w2, tw, ids, act, ws13, ws2, rw, a1q=None):
    return (out, x, w1, w2, tw, ids, act, None, None, a1q, None, ws13, ws2, None, rw)


def same_bytes(a, b):
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def run_both(make, args):
    """Legacy and new apply on clones of the same inputs: all outputs."""
    clone = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
    make("legacy").apply(*args)
    make("new").apply(*clone)
    torch.cuda.synchronize()
    return args, clone


@pytest.mark.parametrize("model", FP8_MODELS, ids=[m[0] for m in FP8_MODELS])
@pytest.mark.parametrize("raw,raw_w2", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("rw", [False, True])
def test_fp8_bitwise_against_legacy(model, raw, raw_w2, rw):
    label, e, top_k, h, i, scheme = model
    w1, w2, s1, s2 = fp8_weights(e, h, i, scheme)
    block = [128, 128] if scheme == "block" else None
    act = act_enum("gelu_tanh" if label.startswith("gemma") else "silu")
    classes = {"legacy": leg()._make_fp8_experts_cls(), "new": moe._make_fp8_experts_cls()}

    def make(who):
        return experts(classes[who], block=block, s1=s1, s2=s2, _raw=raw, _raw_w2=raw_w2,
                       _decode=True)

    for m in (1, 2, 4, 8, 9, 16, 64, 300, 1025, 2048):
        out, x, ids, tw, ws13, ws2 = call_inputs(m, e, top_k, h, 2 * i, seed=m)
        route = OPS.moe_fp8_plan(x, w1, w2, s1, s2, ids, block, act.value, raw, raw_w2, True,
                                 "")[0]
        assert route in (1, 2), (label, m)
        a, b = run_both(make, apply_args(out, x, w1, w2, tw, ids, act, ws13, ws2, rw))
        for ta, tb in zip(a, b):
            if isinstance(ta, torch.Tensor):
                assert same_bytes(ta, tb), (label, m, raw, raw_w2, rw)


INT8_MODELS = [("qwen3.6-w8a8", 32, 8, 2048, 512), ("small", 8, 4, 1024, 512)]


def int8_weights(e, h, i, seed=0):
    g = gen(seed)

    def w(n, k):
        q = torch.randint(-127, 128, (e, n, k), device="cuda", generator=g, dtype=I8)
        return OPS.moe_pad_int8_rows(q)

    def s(n):
        return torch.rand((e * n, 1), device="cuda", generator=g) * 2e-3 + 1e-4

    return w(2 * i, h), w(h, i), s(2 * i), s(h)


@pytest.mark.parametrize("model", INT8_MODELS, ids=[m[0] for m in INT8_MODELS])
@pytest.mark.parametrize("x_dtype", [BF16, I8])
@pytest.mark.parametrize("rw", [False, True])
@pytest.mark.parametrize("prefill_min", [None, "16"])
def test_int8_bitwise_against_legacy(clean_env, model, x_dtype, rw, prefill_min):
    if prefill_min is not None:
        clean_env.setenv("STRIX_MOE_W8A8_PREFILL_MIN_TOKENS", prefill_min)
        OPS.moe_init()
        _sync_w8a8_min(legacy.load("moe", fresh=True))
    label, e, top_k, h, i = model
    w1, w2, s1, s2 = int8_weights(e, h, i)
    classes = {"legacy": leg()._make_int8_experts_cls(True, True),
               "new": moe._make_int8_experts_cls(True, True)}
    act = act_enum("silu")

    def make(who):
        return experts(classes[who], block=None, s1=s1, s2=s2)

    for m in (1, 4, 16, 17, 64, 1024, 1030, 2048, 2049):
        g = gen(100 + m)
        x = a1q = None
        if x_dtype == I8:
            x = torch.randint(-127, 128, (m, h), device="cuda", generator=g, dtype=I8)
            a1q = torch.rand((m, 1), device="cuda", generator=g) * 1e-2 + 1e-4
        out, x, ids, tw, ws13, ws2 = call_inputs(m, e, top_k, h, 2 * i, seed=m, x=x)
        route = OPS.moe_int8_plan(x, a1q, None, w1, w2, s1, s2, ids, True, True, "")[0]
        if route == 0:
            continue  # vLLM's Triton path: not ours
        a, b = run_both(make, apply_args(out, x, w1, w2, tw, ids, act, ws13, ws2, rw, a1q))
        for ta, tb in zip(a, b):
            if isinstance(ta, torch.Tensor):
                assert same_bytes(ta, tb), (label, m, x_dtype, rw, prefill_min)


@pytest.mark.parametrize("bm,bn", [(64, 64), (64, 128), (128, 128)])
@pytest.mark.parametrize("use_tw", [False, True])
def test_w8a8_out_epilogue_matches_ref(bm, bn, use_tw):
    """Coalesced uint4 epilogue of moe_gemm_w8a8 (silu_mul=False) across all
    three tiles, with partial/empty fragments and optional topk_weights."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    e, top_k, k, n = 8, 4, 256, 512
    g = gen(bm * 10 + bn + int(use_tw))
    w = OPS.moe_pad_int8_rows(torch.randint(-127, 128, (e, n, k), device="cuda", generator=g,
                                            dtype=I8))
    ws = torch.rand((e, n), device="cuda", generator=g) * 2e-3 + 1e-4
    for m in (17, 130):
        qa = torch.randint(-127, 128, (m, k), device="cuda", generator=g, dtype=I8)
        sa = torch.rand((m,), device="cuda", generator=g) * 1e-2 + 1e-4
        _, _, ids, tw, _, _ = call_inputs(m, e, top_k, k, n, seed=m)
        srt, eid, npost = moe_align_block_size(ids, bm, e)
        c = torch.full((m * top_k, n), float("nan"), device="cuda", dtype=BF16)
        tw_arg = tw.reshape(-1) if use_tw else None
        OPS.moe_gemm_w8a8(c, qa, sa, w, ws, srt, eid, npost, tw_arg, top_k, bm, bn, False)
        torch.cuda.synchronize()
        qa_h, sa_h, w_h, ws_h = qa.cpu(), sa.cpu(), w.cpu(), ws.cpu()
        ids_h, tw_h = ids.cpu(), tw.cpu()
        ref = torch.empty_like(c, device="cpu")
        for sid in range(m * top_k):
            tok, slot = sid // top_k, sid % top_k
            exp = int(ids_h[tok, slot])
            acc = qa_h[tok].to(torch.float64) @ w_h[exp].to(torch.float64).t()
            val = (acc.float() * sa_h[tok]) * ws_h[exp]
            if use_tw:
                val = val * tw_h[tok, slot]
            ref[sid] = val.to(BF16)
        assert same_bytes(c.cpu(), ref), (bm, bn, use_tw, m)


@pytest.mark.parametrize("model", INT8_MODELS, ids=[m[0] for m in INT8_MODELS])
@pytest.mark.parametrize("x_dtype", [BF16, I8])
@pytest.mark.parametrize("rw", [False, True])
def test_int8_pair_matches_legacy_within_quant_noise(clean_env, model, x_dtype, rw):
    """moe_w8a8_pair uses per-64-group int8 quant on cache2 instead of
    per-token; verify close agreement across both 64x128 and 128x128 tiles."""
    if not hasattr(OPS, "moe_w8a8_pair"):
        pytest.skip("moe_w8a8_pair not registered")
    clean_env.setenv("STRIX_ENABLE", "moe_w8a8_pair")
    label, e, top_k, h, i = model
    w1, w2, s1, s2 = int8_weights(e, h, i)
    classes = {"legacy": leg()._make_int8_experts_cls(True, True),
               "new": moe._make_int8_experts_cls(True, True)}
    act = act_enum("silu")

    def make(who):
        return experts(classes[who], block=None, s1=s1, s2=s2)

    for m in (1024, 2049):
        g = gen(200 + m)
        x = a1q = None
        if x_dtype == I8:
            x = torch.randint(-127, 128, (m, h), device="cuda", generator=g, dtype=I8)
            a1q = torch.rand((m, 1), device="cuda", generator=g) * 1e-2 + 1e-4
        out, x, ids, tw, ws13, ws2 = call_inputs(m, e, top_k, h, 2 * i, seed=m, x=x)
        a, b = run_both(make, apply_args(out, x, w1, w2, tw, ids, act, ws13, ws2, rw, a1q))
        ta, tb = a[0], b[0]
        diff = (ta.float() - tb.float()).abs()
        rel = diff.mean().item() / (tb.float().abs().mean().item() + 1e-6)
        assert rel < 0.03, (label, m, x_dtype, rw, rel, diff.max().item())


# --------------------------------------------------------------------- compile


def static_routing(m, e, top_k, bm, seed):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    _, _, ids, tw, _, _ = call_inputs(m, e, top_k, 64, 64, seed)
    return ids, tw, moe_align_block_size(ids, bm, e)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compile_dynamic_equals_eager(backend):
    e, top_k, h, i = 32, 8, 2048, 512
    fw1, fw2, fs1, fs2 = fp8_weights(e, h, i, "block")
    iw1, iw2, is1, is2 = int8_weights(e, h, i)

    def f(x, ids, tw, srt, eid, npost):
        m = x.size(0)
        c2 = x.new_zeros((m * top_k, i))
        c3 = x.new_zeros((m * top_k, h))
        OPS.moe_fp8_run(c2, c3, x, fw1, fw2, fs1, fs2, [128, 128], tw, ids, srt, eid, npost, 2,
                        64, 64, "silu", False, True, True)
        d2 = x.new_zeros((m * top_k, i))
        d3 = x.new_zeros((m * top_k, h))
        OPS.moe_int8_prefill_run(d2, d3, x, None, iw1, iw2, is1, is2, srt, eid, npost, tw, ids,
                                 64, 128, False)
        return c3 * 1, d3 * 1

    torch._dynamo.reset()
    compiled = torch.compile(f, backend=backend, dynamic=True, fullgraph=True)
    first = True
    for m in (5, 2, 9, 33, 300, 1025):
        x = torch.randn((m, h), device="cuda", generator=gen(m)).to(BF16)
        ids, tw, (srt, eid, npost) = static_routing(m, e, top_k, 64, m)
        with torch._dynamo.config.patch(error_on_recompile=not first):
            got = compiled(x, ids, tw, srt, eid, npost)
        first = False
        want = f(x, ids, tw, srt, eid, npost)
        assert all(torch.equal(a, b) for a, b in zip(got, want)), m
    torch._dynamo.reset()


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compile_decode_runs(backend):
    e, top_k, h, i = 32, 8, 2048, 512
    fw1, fw2, fs1, fs2 = fp8_weights(e, h, i, "block")
    iw1, iw2, is1, is2 = int8_weights(e, h, i)

    def f(x, ids, tw):
        m = x.size(0)
        c2 = x.new_zeros((m * top_k, i))
        c3 = x.new_zeros((m * top_k, h))
        OPS.moe_fp8_run(c2, c3, x, fw1, fw2, fs1, fs2, [128, 128], tw, ids, None, None, None, 1,
                        0, 0, "silu", False, True, True)
        d2 = x.new_zeros((m * top_k, i))
        d3 = x.new_zeros((m * top_k, h))
        OPS.moe_int8_decode_run(d2, d3, x, None, iw1, iw2, is1, is2, tw, ids, False)
        return c3 * 1, d3 * 1

    torch._dynamo.reset()
    compiled = torch.compile(f, backend=backend, dynamic=True, fullgraph=True)
    first = True
    for m in (5, 2, 3, 8, 16):
        x = torch.randn((m, h), device="cuda", generator=gen(m)).to(BF16)
        _, _, ids, tw, _, _ = call_inputs(m, e, top_k, h, 2 * i, seed=m)
        with torch._dynamo.config.patch(error_on_recompile=not first):
            got = compiled(x, ids, tw)
        first = False
        want = f(x, ids, tw)
        assert all(torch.equal(a, b) for a, b in zip(got, want)), m
    torch._dynamo.reset()


# ----------------------------------------------------------------- CUDA graphs


def graph_case(family, m):
    e, top_k, h, i = 32, 8, 2048, 512
    if family == "fp8":
        w1, w2, s1, s2 = fp8_weights(e, h, i, "block")
        classes = (leg()._make_fp8_experts_cls(), moe._make_fp8_experts_cls())
        attrs = dict(block=[128, 128], s1=s1, s2=s2, _raw=True, _raw_w2=True, _decode=True)
    else:
        w1, w2, s1, s2 = int8_weights(e, h, i)
        classes = (leg()._make_int8_experts_cls(True, True),
                   moe._make_int8_experts_cls(True, True))
        attrs = dict(block=None, s1=s1, s2=s2)
    return e, top_k, h, i, w1, w2, classes, attrs


@pytest.mark.parametrize("family", ["fp8", "int8"])
@pytest.mark.parametrize("m", [1, 4, 8, 16])
def test_cuda_graph_capture_replay(family, m):
    e, top_k, h, i, w1, w2, (legacy_cls, new_cls), attrs = graph_case(family, m)
    if family == "fp8" and m > 8:
        pytest.skip("past STRIX_MOE_FP8_DECODE_MAX_TOKENS: the GEMM route (eager prefill)")
    act = act_enum("silu")
    out, x, ids, tw, ws13, ws2 = call_inputs(m, e, top_k, h, 2 * i, seed=1)
    new = experts(new_cls, **attrs)
    args = apply_args(out, x, w1, w2, tw, ids, act, ws13, ws2, False)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        new.apply(*args)  # warm-up
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        new.apply(*args)
    for seed in range(3):
        _, x2, ids2, tw2, _, _ = call_inputs(m, e, top_k, h, 2 * i, seed=50 + seed)
        x.copy_(x2)
        ids.copy_(ids2)
        tw.copy_(tw2)
        graph.replay()
        torch.cuda.synchronize()
        ref_out = torch.zeros_like(out)
        ref = apply_args(ref_out, x2, w1, w2, tw2, ids2, act, torch.full_like(ws13, float("nan")),
                         torch.full_like(ws2, float("nan")), False)
        experts(legacy_cls, **attrs).apply(*ref)
        torch.cuda.synchronize()
        assert torch.equal(out, ref_out), (family, m, seed)
