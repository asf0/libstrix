# SPDX-License-Identifier: GPL-3.0-only
"""The C++ bf16 / WNA16 expert paths (csrc/dispatch/moe_bf16_wna16.cpp) with
the real kernels, against the frozen Python (tests/legacy/moe.py) on a gfx1151.

- bitwise: the frozen experts class and the live one (plan + run ops) run
  `apply` on clones of the same inputs with vLLM's own moe_align_block_size
  and moe_sum, and leave equal bytes in the output and both workspaces
  (torch.equal), over every route: bf16 GEMM (gemma-4-26B and Qwen3.6-35B
  expert shapes, SiLU and GELU-tanh), WNA16 w4a16 (gemma-4-26B AWQ,
  Qwen3.8-Flash-Next), the w4 decode route and the w4a8 route
  (Flash-Next), routing weights on the output or the input;
- compile: torch.compile(fullgraph=True, dynamic=True) of the run ops equals
  the eager op bit for bit, with no recompile across M;
- CUDA graphs: the live `apply` captured at M = 1, 4, 8, 16 and replayed on
  new inputs equals the frozen `apply` in eager mode.

The expert count is cut to 16 (it only offsets the weight pointer; the tile
tables and the floor key on (n, k)).

Run: python -m pytest tests/test_dispatch_moe_bf16_wna16_gpu.py -q  (inside the
image, one GPU job at a time, MODELS not needed).
"""

import pytest
import torch

import strix
from test_dispatch_moe_bf16_wna16 import (  # noqa: F401
    BF16,
    BF16_SHAPES,
    F32,
    WNA16_SHAPES,
    act_enum,
    bf16_weights,
    classes,
    clean_env,
    experts,
    wna16_weights,
)

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

OPS = torch.ops.strix
C = strix._C
E = 16


def routing(m, top_k, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E, generator=g)[:top_k] for _ in range(m)])
    tw = torch.rand(m, top_k, generator=g)
    return ids.to(torch.int32).cuda(), tw.cuda()


def inputs(m, top_k, k_act, w1, w2, seed, rw=False, act="SILU"):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(m, k_act, generator=g) * 0.5).to(BF16).cuda()
    ids, tw = routing(m, top_k, seed + 1)
    widest = max(w1.size(1), w2.size(1), k_act)
    ws13 = torch.full((m * top_k * widest,), float("nan"), dtype=BF16, device="cuda")
    ws2 = torch.full((m * top_k * widest,), float("nan"), dtype=BF16, device="cuda")
    out = torch.zeros(m, k_act, dtype=BF16, device="cuda")
    return [out, x, w1, w2, tw, ids, getattr(act_enum(), act), E, None, None, None, ws13, ws2,
            None, rw]


def clone(args):
    return [a.clone() if isinstance(a, torch.Tensor) and a.dim() < 3 else a for a in args]


def same_bytes(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def check_bitwise(fam, kw, args):
    old_cls, new_cls = classes(stub_align=False)[fam]
    a, b = clone(args), clone(args)
    experts(old_cls, [], vllm_sum=True, **kw).apply(*a)
    experts(new_cls, [], vllm_sum=True, **kw).apply(*b)
    torch.cuda.synchronize()
    for i in (0, 11, 12):  # output, workspace13, workspace2
        assert same_bytes(a[i], b[i]), (fam, i)


def bf16_case(name, seed=1):
    e, top_k, n, k = BF16_SHAPES[name]
    w1, w2 = bf16_weights(E, n, k, "cuda", seed=seed)
    return top_k, k, w1 * 0.05, w2 * 0.05


def wna16_case(name, sdtype=BF16, seed=2):
    e, top_k, n, k, group = WNA16_SHAPES[name]
    w1, w2, s1, s2 = wna16_weights(E, n, k, group, "cuda", sdtype, seed=seed)
    s1, s2 = (s1.abs() * 0.01 + 1e-3).to(sdtype), (s2.abs() * 0.01 + 1e-3).to(sdtype)
    return top_k, k, group, w1, w2, s1, s2


@pytest.mark.parametrize("name", ["gemma-4-26B", "qwen3.6-35B"])
@pytest.mark.parametrize("m", [1, 3, 4, 8, 16, 64, 300, 1025, 2048])
@pytest.mark.parametrize("act", ["SILU", "GELU_TANH"])
def test_bf16_bitwise(clean_env, name, m, act):
    clean_env()
    top_k, k, w1, w2 = bf16_case(name)
    args = inputs(m, top_k, k, w1, w2, seed=m, act=act)
    route = OPS.moe_bf16_plan(args[1], w1, w2, args[5])[0]
    if name == "gemma-4-26B" and m < 3:
        assert route == C.MOE_BF16_FLOOR
        return
    assert route == C.MOE_BF16_GEMM
    check_bitwise("bf16", {}, args)
    check_bitwise("bf16", {}, inputs(m, top_k, k, w1, w2, seed=m, act=act, rw=True))


WNA16_GPU = [
    # (shape, m, w4a8 gate, w4 decode gate, env, route)
    ("gemma-group32", 3, False, False, {}, "W4A16"),
    ("gemma-group32", 64, False, False, {}, "W4A16"),
    ("gemma-group32", 2048, False, False, {}, "W4A16"),
    ("flash-next", 1, False, False, {}, "W4A16"),
    ("flash-next", 300, False, False, {}, "W4A16"),
    ("flash-next", 1, False, True, {}, "W4_DECODE"),
    ("flash-next", 4, False, True, {}, "W4_DECODE"),
    ("flash-next", 16, False, True, {}, "W4_DECODE"),
    ("flash-next", 48, False, True, {}, "W4_DECODE"),
    ("flash-next", 49, False, True, {}, "W4A16"),
    ("flash-next", 128, True, True, {"STRIX_MOE_W4A8_MIN_TOKENS": "64"}, "W4A8"),
    ("flash-next", 1024, True, False, {}, "W4A8"),
    ("flash-next", 2048, True, False, {"STRIX_MOE_W4A8_BLOCK": "128x128"}, "W4A8"),
]


@pytest.mark.parametrize("case", WNA16_GPU, ids=lambda c: f"{c[0]}-m{c[1]}-{c[5]}")
@pytest.mark.parametrize("rw", [False, True])
def test_wna16_bitwise(clean_env, case, rw):
    name, m, w4a8, w4_decode, env, route = case
    clean_env(env)
    top_k, k, group, w1, w2, s1, s2 = wna16_case(name)
    args = inputs(m, top_k, k, w1, w2, seed=m, rw=rw)
    plan = OPS.moe_wna16_plan(args[1], w1, w2, s1, s2, args[5], group, "silu", w4a8, w4_decode)
    assert plan[0] == getattr(C, f"MOE_WNA16_{route}")
    kw = dict(int4=True, group=group, s1=s1, s2=s2, w4a8=w4a8, w4_decode=w4_decode)
    check_bitwise("wna16", kw, args)


def test_wna16_fp16_scales_bitwise(clean_env):
    clean_env()
    top_k, k, group, w1, w2, s1, s2 = wna16_case("flash-next", torch.float16)
    for m, w4_decode in ((2, True), (2, False), (200, False)):
        kw = dict(int4=True, group=group, s1=s1, s2=s2, w4_decode=w4_decode)
        check_bitwise("wna16", kw, inputs(m, top_k, k, w1, w2, seed=m))


# ----------------------------------------------------------------- compile


def aligned(ids, bm):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    return moe_align_block_size(ids, bm, E)


def caches(m, top_k, n, k):
    c2 = torch.zeros(m * top_k, n // 2, dtype=BF16, device="cuda")
    c3 = torch.zeros(m * top_k, k, dtype=BF16, device="cuda")
    return c2, c3


@pytest.mark.parametrize("fam", ["bf16", "wna16_w4a16", "wna16_w4a8", "wna16_decode"])
def test_run_ops_compile_bitwise_no_recompile(clean_env, fam):
    import torch._dynamo

    clean_env()
    torch._dynamo.reset()
    if fam == "bf16":
        top_k, k, w1, w2 = bf16_case("qwen3.6-35B")
        n, bm, bn = w1.size(1), 64, 128

        def run(c2, c3, x, srt, eid, npost, tw, ids):
            OPS.moe_bf16_run(c2, c3, x, w1, w2, srt, eid, npost, tw, top_k, bm, bn, "silu",
                             False)
    else:
        top_k, k, group, w1, w2, s1, s2 = wna16_case("flash-next")
        n = w1.size(1)
        route = {"wna16_w4a16": C.MOE_WNA16_W4A16, "wna16_w4a8": C.MOE_WNA16_W4A8,
                 "wna16_decode": C.MOE_WNA16_W4_DECODE}[fam]
        bm, bn = {"wna16_w4a16": (16, 64), "wna16_w4a8": (64, 256), "wna16_decode": (16, 64)}[fam]

        def run(c2, c3, x, srt, eid, npost, tw, ids):
            OPS.moe_wna16_run(c2, c3, x, w1, w2, s1, s2, srt, eid, npost, tw, ids, route, bm,
                              bn, group, "silu", False)

    compiled = torch.compile(run, fullgraph=True, dynamic=True)
    ms = (4, 8, 13, 16) if fam == "wna16_decode" else (4, 8, 33, 300)
    for i, m in enumerate(ms):
        g = torch.Generator().manual_seed(m)
        x = (torch.randn(m, k, generator=g) * 0.5).to(BF16).cuda()
        ids, tw = routing(m, top_k, m)
        srt, eid, npost = aligned(ids, bm)
        want = caches(m, top_k, n, k)
        run(*want, x, srt, eid, npost, tw, ids)
        got = caches(m, top_k, n, k)
        with torch._dynamo.config.patch(error_on_recompile=i >= 2):
            compiled(*got, x, srt, eid, npost, tw, ids)
        torch.cuda.synchronize()
        assert same_bytes(got[0], want[0]) and same_bytes(got[1], want[1]), (fam, m)


# -------------------------------------------------------------- CUDA graphs


@pytest.mark.parametrize("fam", ["bf16", "wna16_w4a16", "wna16_decode"])
@pytest.mark.parametrize("m", [1, 4, 8, 16])
def test_apply_cuda_graph_replay_matches_eager(clean_env, fam, m):
    """The live apply captured once on static buffers, replayed on new values,
    equals the frozen apply run eagerly on those values."""
    clean_env()
    if fam == "bf16":
        top_k, k, w1, w2 = bf16_case("qwen3.6-35B")
        kw = {}
        key = "bf16"
    else:
        top_k, k, group, w1, w2, s1, s2 = wna16_case("flash-next")
        kw = dict(int4=True, group=group, s1=s1, s2=s2, w4_decode=fam == "wna16_decode")
        key = "wna16"
    old_cls, new_cls = classes(stub_align=False)[key]
    static = inputs(m, top_k, k, w1, w2, seed=100)
    new = experts(new_cls, [], vllm_sum=True, **kw)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        new.apply(*static)  # warm-up outside capture
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        new.apply(*static)
    for seed in (101, 102):
        fresh = inputs(m, top_k, k, w1, w2, seed=seed)
        for i in (1, 4, 5):  # x, topk_weights, topk_ids
            static[i].copy_(fresh[i])
        static[0].zero_()
        graph.replay()
        want = clone(fresh)
        experts(old_cls, [], vllm_sum=True, **kw).apply(*want)
        torch.cuda.synchronize()
        assert same_bytes(static[0], want[0]), (fam, m, seed)
