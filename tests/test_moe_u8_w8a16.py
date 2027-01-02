# SPDX-License-Identifier: GPL-3.0-only
"""Compressed-tensors W8A16 (excess-128 uint8 [E, N, K], per-group scales
[E, N, K / group], group in {16, 32, 64, 128}) MoE kernels and C++ dispatch:

- `moe_decode` mode `"u8_w8a16"` (<= 16 tokens, direct topk_ids routing):
  LFM2.5-24B (`K=2048/1536, g=128`), Agent-Venus / Flash-Next (`K=2560/640,
  g=128`, exercising partial 512-byte chunk zero-padding with `0x80808080u`),
  and Gemma-4-26B (`K=2816/704, g=64, gelu_tanh`); scale dtypes bf16/fp16/fp32;
  degenerate routing (`-1` / `>= E`); CUDA-graph capture + replay;
- `moe_gemm_u8_w8a16` (V2 default and V1 `STRIX_MOE_STAGE_V2=0` bitwise parity,
  all V2 tiles, `silu` / `gelu_tanh` / `none` with optional `topk_weights`);
- `moe_u8_w8a16_plan` & `moe_u8_w8a16_run` C++ dispatch routes and disable
  switches (`STRIX_DISABLE=moe_u8_w8a16`, `STRIX_DISABLE=moe_u8_w8a16_decode`).
"""

import gc

import pytest
import strix
import torch
import torch.nn.functional as F

from test_moe_wna16 import align

NEEDS_GPU = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

# (experts, top_k, group, w13 (N, K), w2 (N, K), act)
MODELS = {
    "lfm25": (16, 4, 128, (3072, 2048), (2048, 1536), "silu"),
    "venus": (16, 10, 128, (1280, 2560), (2560, 640), "silu"),
    "gemma4": (16, 8, 64, (1408, 2816), (2816, 704), "gelu_tanh"),
}


@pytest.fixture(autouse=True)
def _free_gpu_memory():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _make_u8_experts(e, n, k, group, seed, scale_dtype=torch.bfloat16, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    w = torch.randint(0, 256, (e, n, k), device=device, dtype=torch.uint8, generator=g)
    s = (torch.rand((e, n, k // group), device=device, generator=g) * 4e-3 + 1e-3).to(
        scale_dtype
    )

    def deq(idx):
        return (w[idx].double() - 128.0) * s[idx].double().repeat_interleave(group, dim=-1)

    return w, s, deq


def _gemm_ref(x, deq, e, topk_ids, a_top_k, topk_w=None):
    flat = topk_ids.flatten()
    slots = flat.numel()
    n = deq(0).size(0)
    out = torch.zeros(slots, n, device=x.device, dtype=torch.float64)
    for idx in range(e):
        m = (flat == idx).nonzero().flatten()
        if m.numel():
            out[m] = x[m // a_top_k].double() @ deq(idx).t()
    if topk_w is not None:
        out = out * topk_w.double()[:, None]
    return out


def _act_mul_ref(c_f64, act):
    half = c_f64.size(1) // 2
    g = c_f64[:, :half].float()
    u = c_f64[:, half:].float()
    if act == "silu":
        y = F.silu(g) * u
    else:
        y = F.gelu(g, approximate="tanh") * u
    return y.to(torch.bfloat16)


def _routes(tokens, e, top_k, seed, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.stack([torch.randperm(e, device=device, generator=g)[:top_k] for _ in range(tokens)]).to(
        torch.int32
    )


# ---------------------------------------------------------------------------
# CPU dispatch tests (moe_u8_w8a16_plan)
# ---------------------------------------------------------------------------


def test_u8_w8a16_plan_cpu(monkeypatch):
    if not hasattr(torch.ops.strix, "moe_u8_w8a16_plan"):
        pytest.skip("moe_u8_w8a16_plan requires rebuilt _C.so")

    C = strix._C
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    e, top_k, group, (n1, k1), (n2, k2), act = MODELS["lfm25"]
    w1 = torch.randint(0, 256, (e, n1, k1), dtype=torch.uint8)
    w2 = torch.randint(0, 256, (e, n2, k2), dtype=torch.uint8)
    s1 = torch.ones((e, n1, k1 // group), dtype=torch.bfloat16)
    s2 = torch.ones((e, n2, k2 // group), dtype=torch.bfloat16)

    # Decode route (<= 16 tokens)
    for t in (1, 4, 16):
        x = torch.zeros((t, k1), dtype=torch.bfloat16)
        ids = torch.zeros((t, top_k), dtype=torch.int32)
        route, bm, bn, why = torch.ops.strix.moe_u8_w8a16_plan(
            x, w1, w2, s1, s2, ids, group, act, True
        )
        assert route == C.MOE_U8_W8A16_DECODE, (t, route, why)
        assert (bm, bn, why) == (0, 0, "")

    # GEMM route (> 16 tokens)
    for t in (17, 64, 2048):
        x = torch.zeros((t, k1), dtype=torch.bfloat16)
        ids = torch.zeros((t, top_k), dtype=torch.int32)
        route, bm, bn, why = torch.ops.strix.moe_u8_w8a16_plan(
            x, w1, w2, s1, s2, ids, group, act, True
        )
        assert route == C.MOE_U8_W8A16_GEMM, (t, route, why)
        assert bm in (32, 64, 128) and bn in (64, 128) and why == ""

    # STRIX_DISABLE=moe_u8_w8a16_decode forces GEMM at <= 16 tokens
    monkeypatch.setenv("STRIX_DISABLE", "moe_u8_w8a16_decode")
    x1 = torch.zeros((4, k1), dtype=torch.bfloat16)
    ids1 = torch.zeros((4, top_k), dtype=torch.int32)
    route, bm, bn, why = torch.ops.strix.moe_u8_w8a16_plan(
        x1, w1, w2, s1, s2, ids1, group, act, True
    )
    assert route == C.MOE_U8_W8A16_GEMM and bm > 0 and bn > 0

    # STRIX_DISABLE=moe_u8_w8a16 disables both routes
    monkeypatch.setenv("STRIX_DISABLE", "moe_u8_w8a16")
    route, bm, bn, why = torch.ops.strix.moe_u8_w8a16_plan(
        x1, w1, w2, s1, s2, ids1, group, act, True
    )
    assert route == C.MOE_U8_W8A16_TRITON and why == "disabled"

    # Bad group / caller gates_ok=False falls back to Triton
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    route, _, _, why = torch.ops.strix.moe_u8_w8a16_plan(
        x1, w1, w2, s1, s2, ids1, group, act, False
    )
    assert route == C.MOE_U8_W8A16_TRITON and why == ""
    route, _, _, why = torch.ops.strix.moe_u8_w8a16_plan(
        x1, w1, w2, s1, s2, ids1, 48, act, True
    )
    assert route == C.MOE_U8_W8A16_TRITON and "group" in why


# ---------------------------------------------------------------------------
# GPU tests: moe_decode mode "u8_w8a16"
# ---------------------------------------------------------------------------


@NEEDS_GPU
@pytest.mark.parametrize("model", ["lfm25", "venus", "gemma4"])
@pytest.mark.parametrize("tokens", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_moe_decode_u8_w8a16(model, tokens, scale_dtype):
    e, top_k, group, (n1, k1), (n2, k2), act = MODELS[model]
    w1, s1, d1 = _make_u8_experts(e, n1, k1, group, seed=10 + tokens, scale_dtype=scale_dtype)
    w2, s2, d2 = _make_u8_experts(e, n2, k2, group, seed=20 + tokens, scale_dtype=scale_dtype)
    ids = _routes(tokens, e, top_k, seed=30 + tokens)
    g = torch.Generator(device="cuda").manual_seed(40 + tokens)
    x = (torch.randn((tokens, k1), device="cuda", generator=g) * 0.25).to(torch.bfloat16)
    tw = torch.rand(tokens * top_k, device="cuda", generator=g)

    c2 = torch.full((tokens * top_k, n1 // 2), float("nan"), device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.moe_decode(c2, x, w1, s1, ids, None, top_k, "u8_w8a16", act)
    assert not c2.isnan().any()
    r2 = _act_mul_ref(_gemm_ref(x, d1, e, ids, top_k), act)
    torch.testing.assert_close(c2.float(), r2.float(), rtol=2e-2, atol=2e-2)

    c3 = torch.full((tokens * top_k, n2), float("nan"), device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.moe_decode(c3, c2, w2, s2, ids, tw, 1, "u8_w8a16", "none")
    assert not c3.isnan().any()
    r3 = _gemm_ref(c2, d2, e, ids, 1, tw).to(torch.bfloat16)
    torch.testing.assert_close(c3.float(), r3.float(), rtol=2e-2, atol=2e-2)


@NEEDS_GPU
def test_moe_decode_u8_w8a16_degenerate_and_cuda_graph():
    e, top_k, group, (n1, k1), (n2, k2), act = MODELS["venus"]
    tokens = 4
    w1, s1, d1 = _make_u8_experts(e, n1, k1, group, seed=101)
    w2, s2, d2 = _make_u8_experts(e, n2, k2, group, seed=102)
    ids = _routes(tokens, e, top_k, seed=103)
    ids[0, 0] = -1
    ids[2, -1] = e + 3
    g = torch.Generator(device="cuda").manual_seed(104)
    x = (torch.randn((tokens, k1), device="cuda", generator=g) * 0.25).to(torch.bfloat16)
    tw = torch.rand(tokens * top_k, device="cuda", generator=g)

    c2 = torch.full((tokens * top_k, n1 // 2), float("nan"), device="cuda", dtype=torch.bfloat16)
    c3 = torch.full((tokens * top_k, n2), float("nan"), device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.moe_u8_w8a16_run(
        c2, c3, x, w1, w2, s1, s2, None, None, None, tw, ids,
        strix._C.MOE_U8_W8A16_DECODE, 0, 0, group, act, False,
    )
    dead = (ids.flatten() < 0) | (ids.flatten() >= e)
    assert (c2[dead] == 0).all() and (c3[dead] == 0).all()
    r2 = _act_mul_ref(_gemm_ref(x, d1, e, ids, top_k), act)
    torch.testing.assert_close(c2.float(), r2.float(), rtol=2e-2, atol=2e-2)

    # CUDA-graph capture + replay bitwise match
    cg_c2 = torch.empty_like(c2)
    cg_c3 = torch.empty_like(c3)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.strix.moe_u8_w8a16_run(
            cg_c2, cg_c3, x, w1, w2, s1, s2, None, None, None, tw, ids,
            strix._C.MOE_U8_W8A16_DECODE, 0, 0, group, act, False,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cg_c2, c2) and torch.equal(cg_c3, c3)


# ---------------------------------------------------------------------------
# GPU tests: moe_gemm_u8_w8a16 (V2 == V1 bitwise + reference parity)
# ---------------------------------------------------------------------------


@NEEDS_GPU
@pytest.mark.parametrize("model", ["lfm25", "venus", "gemma4"])
@pytest.mark.parametrize("block_m,block_n", [(16, 64), (32, 64), (64, 64), (64, 128), (128, 128)])
@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_moe_gemm_u8_w8a16_v1_v2_and_ref(model, block_m, block_n, scale_dtype, monkeypatch):
    e, top_k, group, (n1, k1), (n2, k2), act = MODELS[model]
    tokens = 24
    w1, s1, d1 = _make_u8_experts(e, n1, k1, group, seed=201, scale_dtype=scale_dtype)
    w2, s2, d2 = _make_u8_experts(e, n2, k2, group, seed=202, scale_dtype=scale_dtype)
    ids = _routes(tokens, e, top_k, seed=203)
    g = torch.Generator(device="cuda").manual_seed(204)
    x = (torch.randn((tokens, k1), device="cuda", generator=g) * 0.25).to(torch.bfloat16)
    tw = torch.rand(tokens * top_k, device="cuda", generator=g)
    srt, eid, npost = align(ids, block_m, e)

    c2_v2 = torch.full((tokens * top_k, n1 // 2), float("nan"), device="cuda", dtype=torch.bfloat16)
    c3_v2 = torch.full((tokens * top_k, n2), float("nan"), device="cuda", dtype=torch.bfloat16)
    monkeypatch.delenv("STRIX_MOE_STAGE_V2", raising=False)
    torch.ops.strix.moe_u8_w8a16_run(
        c2_v2, c3_v2, x, w1, w2, s1, s2, srt, eid, npost, tw, ids,
        strix._C.MOE_U8_W8A16_GEMM, block_m, block_n, group, act, False,
    )

    c2_v1 = torch.empty_like(c2_v2)
    c3_v1 = torch.empty_like(c3_v2)
    monkeypatch.setenv("STRIX_MOE_STAGE_V2", "0")
    torch.ops.strix.moe_u8_w8a16_run(
        c2_v1, c3_v1, x, w1, w2, s1, s2, srt, eid, npost, tw, ids,
        strix._C.MOE_U8_W8A16_GEMM, block_m, block_n, group, act, False,
    )

    assert not c2_v2.isnan().any() and not c3_v2.isnan().any()
    assert torch.equal(c2_v2, c2_v1), "V2 must be bitwise V1 on w13"
    assert torch.equal(c3_v2, c3_v1), "V2 must be bitwise V1 on w2"

    # moe_gemm_u8_w8a16 stages dequantized weights into LDS as bf16 for WMMA
    # (matching test_moe_wna16.py's per-weight staging reference); verify tight
    # elementwise match vs bf16-staged weights and >0.9999 cosine vs exact fp64.
    d1_bf16 = lambda idx: d1(idx).to(torch.bfloat16).double()
    d2_bf16 = lambda idx: d2(idx).to(torch.bfloat16).double()
    r2_bf16 = _act_mul_ref(_gemm_ref(x, d1_bf16, e, ids, top_k), act)
    torch.testing.assert_close(c2_v2.float(), r2_bf16.float(), rtol=2e-2, atol=2e-2)
    r2_f64 = _act_mul_ref(_gemm_ref(x, d1, e, ids, top_k), act)
    assert F.cosine_similarity(c2_v2.float().flatten(), r2_f64.float().flatten(), dim=0) > 0.9999

    r3_bf16 = _gemm_ref(c2_v2, d2_bf16, e, ids, 1, tw).to(torch.bfloat16)
    torch.testing.assert_close(c3_v2.float(), r3_bf16.float(), rtol=2e-2, atol=2e-2)
    r3_f64 = _gemm_ref(c2_v2, d2, e, ids, 1, tw).to(torch.bfloat16)
    assert F.cosine_similarity(c3_v2.float().flatten(), r3_f64.float().flatten(), dim=0) > 0.9999
