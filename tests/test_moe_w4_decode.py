# SPDX-License-Identifier: GPL-3.0-only
"""moe_decode mode "w4" (the moe_w4a16_decode route): int4 experts in vLLM's
Triton WNA16 layout at decode and verify sizes (up to 64 tokens here; the
op takes 128), the shapes the streaming
kernel is built for: Qwen3.8-Flash-Next (top-10, w13 N=1280 K=2560, w2
N=2560 K=640) and Qwen4-35B-A3B (top-8, w13 N=1024 K=2048, w2 N=2048 K=512),
group 128, 16-bit scales; 64 experts (the expert count only offsets the
weight pointer).

The kernel's arithmetic is the dequantized-weight GEMM with fp32 sums: exact
(q - 8) bf16 weights, fp32 dot2 sums per 32-k slice, the group scale on each
slice sum, the strix act(g) * u epilogue (one rounding). Checks:

- against a float64 GEMM on the exact dequantized weights, then the
  epilogue's rounding (tight tolerance plus a bit-identical fraction);
- against moe_gemm_w4a16 (what the route replaces): close, not bitwise (that
  kernel sums a * (128 + q) and a on the WMMA and folds s * (sum - 136 *
  rowsum) per group: another order);
- every token's output is the same bits whatever else is in the batch and
  whatever token width the block runs (STRIX_MOE_W4_DECODE_TB): a decode step
  and a speculative verify step agree on a shared token;
- slots routed nowhere (ids -1 / >= E) are zero rows;
- the plugin's gate (strix_vllm.moe._w4_decode_ok) takes the Flash-Next
  shapes up to 16 tokens and the Qwen4-35B-A3B ones up to 128 (the kernel
  table's rows), and the op refuses other shapes.
"""

import gc

import pytest
import strix
import torch
from test_moe_decode import (
    DEGENERATE,
    act_mul_strix,
    assert_dead_zero,
    assert_matches,
    degenerate_routes,
    gemm_ref,
    gen,
    randn,
    routes,
)
from test_moe_wna16 import align, pack

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

QFN = {"e": 64, "top_k": 10, "h": 2560, "i": 640, "group": 128, "act": "silu"}
QFN_G64 = {"e": 64, "top_k": 10, "h": 2560, "i": 640, "group": 64, "act": "silu"}
QFN_G32 = {"e": 64, "top_k": 10, "h": 2560, "i": 640, "group": 32, "act": "silu"}
Q4 = {"e": 64, "top_k": 8, "h": 2048, "i": 512, "group": 128, "act": "silu"}
Q4_G64 = {"e": 64, "top_k": 8, "h": 2048, "i": 512, "group": 64, "act": "silu"}
Q4_G32 = {"e": 64, "top_k": 8, "h": 2048, "i": 512, "group": 32, "act": "silu"}
GEMMA = {"e": 32, "top_k": 8, "h": 2816, "i": 704, "group": 32, "act": "gelu_tanh"}
LFM25 = {"e": 64, "top_k": 4, "h": 2048, "i": 1536, "group": 32, "act": "silu"}
MODELS = pytest.mark.parametrize(
    "m",
    [QFN, QFN_G64, QFN_G32, Q4, Q4_G64, Q4_G32, GEMMA, LFM25],
    ids=[
        "flash-next",
        "flash-next-g64",
        "flash-next-g32",
        "qwen4",
        "qwen4-g64",
        "qwen4-g32",
        "gemma4-26b",
        "lfm25",
    ],
)
TOKENS = [1, 2, 3, 4, 5, 8, 11, 16, 24, 32, 64]
# The kernel table's token range per shape (csrc/registry/kernels.py).
GATE_TOKENS = {
    "flash-next": 48,
    "flash-next-g64": 64,
    "flash-next-g32": 64,
    "qwen4": 128,
    "gemma4-26b": 1,
    "lfm25": 48,
}


@pytest.fixture(autouse=True)
def _free_gpu_memory():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def w4_experts(e, n, k, group, seed, scale_dtype=torch.bfloat16):
    """uint8 [E, N, K/2] (Triton WNA16 layout), scales [E, N, K/group], and
    expert -> its exact dequantized float64 matrix (per expert)."""
    g = gen(seed)
    q = torch.randint(0, 16, (e, n, k), device="cuda", dtype=torch.uint8, generator=g)
    w = pack(q)
    s = (torch.rand((e, n, k // group), device="cuda", generator=g) * 4e-3 + 1e-3).to(scale_dtype)

    def deq(i):
        return (q[i].double() - 8) * s[i].double().repeat_interleave(group, dim=-1)

    return w, s, deq


def run_w4(act, x, w, s, ids, tw, a_top_k):
    n = w.size(1)
    cols = n // 2 if act != "none" else n
    out = torch.full((ids.numel(), cols), float("nan"), device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.moe_decode(out, x, w, s, ids, tw, a_top_k, "w4", act)
    return out


@MODELS
@pytest.mark.parametrize("tokens", TOKENS)
def test_w13_matches_reference(tokens, m):
    w, s, deq = w4_experts(m["e"], 2 * m["i"], m["h"], m["group"], seed=tokens)
    ids = routes(tokens, m["e"], m["top_k"], seed=tokens)
    x = randn((tokens, m["h"]), seed=100 + tokens)
    out = run_w4(m["act"], x, w, s, ids, None, m["top_k"])
    assert not out.isnan().any(), "rows left unwritten"
    ref = act_mul_strix(gemm_ref(x, deq, m["e"], ids, m["top_k"]), m["act"], torch.bfloat16)
    assert_matches(out, ref, same_min=0.95)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float16])
@MODELS
def test_w2_matches_reference(tokens, weighted, scale_dtype, m):
    w, s, deq = w4_experts(m["e"], m["h"], m["i"], m["group"], seed=200 + tokens,
                           scale_dtype=scale_dtype)
    ids = routes(tokens, m["e"], m["top_k"], seed=200 + tokens)
    c = randn((tokens * m["top_k"], m["i"]), seed=300 + tokens)
    tw = (torch.rand(tokens * m["top_k"], device="cuda", generator=gen(tokens))
          if weighted else None)
    out = run_w4("none", c, w, s, ids, tw, 1)
    assert not out.isnan().any()
    assert_matches(out, gemm_ref(c, deq, m["e"], ids, 1, tw).to(torch.bfloat16), same_min=0.95)


@MODELS
@pytest.mark.parametrize("tokens", [1, 3, 4, 8, 16])
def test_block_close_to_moe_gemm_w4a16(tokens, m):
    """The whole expert pass (w13 + silu-and-mul, w2 with routing weights, the
    per-slot outputs) against moe_gemm_w4a16 on its 16x64 decode tile: the
    two agree to a bf16 ulp or two, and the decode kernel is no further from
    the exact reference than moe_gemm_w4a16."""
    e, top_k, h, i, group, act = m["e"], m["top_k"], m["h"], m["i"], m["group"], m["act"]
    w1, s1, d1 = w4_experts(e, 2 * i, h, group, seed=51)
    w2, s2, d2 = w4_experts(e, h, i, group, seed=52)
    ids = routes(tokens, e, top_k, seed=53 + tokens)
    twf = torch.rand(tokens * top_k, device="cuda", generator=gen(54))
    x = randn((tokens, h), seed=55 + tokens)

    c2 = run_w4(act, x, w1, s1, ids, None, top_k)
    c3 = run_w4("none", c2, w2, s2, ids, twf, 1)

    sid, eid, npost = align(ids, 16, e)
    g2 = torch.empty(tokens * top_k, i, device="cuda", dtype=torch.bfloat16)
    g3 = torch.empty(tokens * top_k, h, device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.moe_gemm_w4a16(g2, x, w1, s1, sid, eid, npost, None, top_k, 16, 64, True,
                                   act, group)
    torch.ops.strix.moe_gemm_w4a16(g3, g2, w2, s2, sid, eid, npost, twf, 1, 16, 64, False,
                                   act, group)

    r2 = act_mul_strix(gemm_ref(x, d1, e, ids, top_k), act, torch.bfloat16)
    peak2 = r2.float().abs().amax()
    torch.testing.assert_close(c2.float() / peak2, g2.float() / peak2, rtol=0, atol=1e-2)
    err_new = (c2.float() - r2.float()).abs().mean()
    err_old = (g2.float() - r2.float()).abs().mean()
    assert err_new <= 1.1 * err_old + 1e-7, (err_new.item(), err_old.item())

    # w2 on the same (decode) intermediate for both, so only w2 differs.
    torch.ops.strix.moe_gemm_w4a16(g3, c2, w2, s2, sid, eid, npost, twf, 1, 16, 64, False,
                                   act, group)
    r3 = gemm_ref(c2, d2, e, ids, 1, twf)
    peak3 = r3.abs().amax()
    torch.testing.assert_close(c3.float() / peak3, g3.float() / peak3, rtol=0, atol=1e-2)
    err_new = (c3.float() - r3).abs().mean()
    err_old = (g3.float() - r3).abs().mean()
    assert err_new <= 1.1 * err_old + 1e-7, (err_new.item(), err_old.item())


@MODELS
@pytest.mark.parametrize("gemm", ["w13", "w2"])
def test_batch_invariant(gemm, monkeypatch, m):
    """A token's rows are the same bits alone, in a batch of 8, 16, 24 or 32,
    and at every token width the kernel may run (the speculative verify step
    and the plain decode step must agree; the streaming kernel runs 1, 2 or
    4, a cap of 8 runs 4)."""
    e, top_k, h, i, group = m["e"], m["top_k"], m["h"], m["i"], m["group"]
    n, k = (2 * i, h) if gemm == "w13" else (h, i)
    w, s, _ = w4_experts(e, n, k, group, seed=61)
    tokens = 32
    ids = routes(tokens, e, top_k, pool=24, seed=62)  # shared experts across tokens
    act = m["act"] if gemm == "w13" else "none"
    if gemm == "w13":
        x = randn((tokens, k), seed=63)
        a_top_k, tw = top_k, None
    else:
        x = randn((tokens * top_k, k), seed=63)
        a_top_k, tw = 1, torch.rand(tokens * top_k, device="cuda", generator=gen(64))
    monkeypatch.delenv("STRIX_MOE_W4_DECODE_TB", raising=False)
    full = run_w4(act, x, w, s, ids, tw, a_top_k)
    for cap in ("1", "2", "4", "8"):
        monkeypatch.setenv("STRIX_MOE_W4_DECODE_TB", cap)
        assert torch.equal(run_w4(act, x, w, s, ids, tw, a_top_k), full), f"TB cap {cap}"
    monkeypatch.delenv("STRIX_MOE_W4_DECODE_TB")
    for lo, hi in ((0, 1), (3, 4), (0, 8), (8, 16), (0, 24), (8, 32)):
        sl = slice(lo * top_k, hi * top_k)
        xs = x[lo:hi] if gemm == "w13" else x[sl]
        part = run_w4(act, xs.contiguous(), w, s, ids[lo:hi].contiguous(),
                      None if tw is None else tw[sl].contiguous(), a_top_k)
        assert torch.equal(part, full[sl]), f"tokens {lo}..{hi}"


@pytest.mark.parametrize("case", DEGENERATE)
def test_degenerate_routing(case):
    m = QFN
    tokens = 8
    w, s, deq = w4_experts(m["e"], 2 * m["i"], m["h"], m["group"], seed=71)
    ids = degenerate_routes(case, tokens, m["e"], m["top_k"], seed=72)
    x = randn((tokens, m["h"]), seed=73)
    out = run_w4("silu", x, w, s, ids, None, m["top_k"])
    assert not out.isnan().any()
    assert_dead_zero(out, ids, m["e"])
    ref = act_mul_strix(gemm_ref(x, deq, m["e"], ids, m["top_k"]), "silu", torch.bfloat16)
    assert_matches(out, ref, same_min=0.95)


def test_rejects_other_shapes():
    """The streaming kernel is the only w4 kernel: unsupported (K, group) pairs
    or fp32 scales are refused (the plugin's gate never sends them)."""
    m = QFN
    ids = routes(1, 4, m["top_k"], seed=94)
    x = randn((1, m["h"]), seed=95)
    for group, sdt in ((16, torch.bfloat16), (128, torch.float32)):
        w, s, _ = w4_experts(4, 2 * m["i"], m["h"], group, seed=96, scale_dtype=sdt)
        with pytest.raises(RuntimeError, match="w4: w13 K = 2560"):
            run_w4("silu", x, w, s, ids, None, m["top_k"])
    w, s, _ = w4_experts(4, 2 * m["i"], 1024, 128, seed=97)
    with pytest.raises(RuntimeError, match="w4: w13 K = 2560"):
        run_w4("silu", randn((1, 1024), seed=98), w, s, ids, None, m["top_k"])


@MODELS
def test_plugin_gate_token_range(monkeypatch, m):
    """strix_vllm.moe._w4_decode_ok: each model's layout up to its kernel-table
    token range (Flash-Next 16, Qwen4-35B-A3B 128) under the default cap (128),
    nothing past it, past a lower cap or with STRIX_DISABLE=moe_w4a16_decode."""
    import os

    from strix_vllm import moe as pm

    name = (
        "flash-next"
        if m is QFN
        else "flash-next-g64"
        if m is QFN_G64
        else "flash-next-g32"
        if m is QFN_G32
        else "gemma4-26b"
        if m is GEMMA
        else "lfm25"
        if m is LFM25
        else "qwen4"
    )
    group, act = m["group"], m["act"]
    top = GATE_TOKENS[name]
    w1, s1, _ = w4_experts(4, 2 * m["i"], m["h"], group, seed=81)
    w2, s2, _ = w4_experts(4, m["h"], m["i"], group, seed=82)
    x = randn((1, m["h"]), seed=83)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    if not os.environ.get("STRIX_MOE_W4_DECODE_MAX_TOKENS"):
        assert pm._W4_DECODE_MAX_TOKENS == 128
    # The gate is C++ (moe_w4_decode_ok): the cap is moe_init()'s snapshot.
    monkeypatch.setenv("STRIX_MOE_W4_DECODE_MAX_TOKENS", "")
    try:
        assert torch.ops.strix.moe_init()[2] == 128
        for t in sorted({1, min(16, top), top}):
            assert pm._w4_decode_ok(t, group, act, x, w1, w2, s1, s2), t
        assert not pm._w4_decode_ok(top + 1, group, act, x, w1, w2, s1, s2)
        assert not pm._w4_decode_ok(1, group, act, x, w1, w2, s1.float(), s2.float())
        cap = min(8, top)
        monkeypatch.setenv("STRIX_MOE_W4_DECODE_MAX_TOKENS", str(cap))
        assert torch.ops.strix.moe_init()[2] == cap
        assert pm._w4_decode_ok(cap, group, act, x, w1, w2, s1, s2)
        assert not pm._w4_decode_ok(cap + 1, group, act, x, w1, w2, s1, s2)
        monkeypatch.setenv("STRIX_DISABLE", "moe_w4a16_decode")
        assert not pm._w4_decode_ok(1, group, act, x, w1, w2, s1, s2)
    finally:
        monkeypatch.undo()
        torch.ops.strix.moe_init()
