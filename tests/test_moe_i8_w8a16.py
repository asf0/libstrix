# SPDX-License-Identifier: GPL-3.0-only
"""Tests for the BF16-activation int8 MoE (W8A16) kernels and routing:

- moe_decode in mode "i8_w8a16" (csrc/moe/moe_decode.hip): signed int8 [E, N, K]
  experts decoded to exact bf16 pairs with bf16 activations, per-channel scales
  (fp32 / bf16), and fused SiLU * up or weighted w2 reduction;
- moe_gemm_i8_w8a16 (csrc/moe/moe_gemm_w8a16.hip): prefill grouped GEMM over
  moe_align_block_size with bf16 activations and channel scales after the K loop;
- moe_int8_plan / moe_int8_decode_run / moe_int8_prefill_run with hadamard128
  and w8a16=True (csrc/dispatch/moe_fp8_int8.cpp).
"""

import gc

import pytest
import strix
import torch
from test_moe_decode import act_mul_strix, gemm_ref, gen, randn, routes
from test_moe_wna16 import align
from test_w4_lut16 import I8Q4, had_ref

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

OPS = torch.ops.strix
C = strix._C


@pytest.fixture(autouse=True)
def _free_gpu_memory():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@pytest.fixture(autouse=True)
def _clean_moe_env(monkeypatch):
    for v in (
        "STRIX_DISABLE",
        "STRIX_ENABLE",
        "STRIX_MOE_W8A8_DECODE_MAX_TOKENS",
        "STRIX_MOE_W8A8_PREFILL_MIN_TOKENS",
        "STRIX_MOE_W8A8_BLOCK",
        "STRIX_MOE_INT8_W8A16",
    ):
        monkeypatch.delenv(v, raising=False)
    OPS.moe_init()
    yield
    monkeypatch.undo()
    OPS.moe_init()


def i8_experts(e, n, k, seed=0, scale_dtype=torch.float32, pad_cols=0):
    g = gen(seed)
    w_full = torch.randint(-127, 128, (e, n, k + pad_cols), device="cuda", generator=g, dtype=torch.int8)
    w = w_full[:, :, :k]
    s = (torch.rand((e, n, 1), device="cuda", generator=g) * 2e-3 + 1e-4).to(scale_dtype)

    def deq(i):
        return w[i].double() * s[i].double()

    return w, s, deq


@pytest.mark.parametrize("tokens", [1, 4, 16])
@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pad_cols", [0, 16])
def test_w13_i8_w8a16_decode(tokens, scale_dtype, pad_cols):
    e, top_k, h, i = I8Q4["e"], I8Q4["top_k"], I8Q4["h"], I8Q4["i"]
    w, s, deq = i8_experts(e, 2 * i, h, seed=10 + tokens, scale_dtype=scale_dtype, pad_cols=pad_cols)
    ids = routes(tokens, e, top_k, seed=11 + tokens)
    x = randn((tokens, h), seed=110 + tokens)
    out = torch.full((tokens * top_k, i), float("nan"), device="cuda", dtype=torch.bfloat16)
    OPS.moe_decode(out, x, w, s.reshape(e, 2 * i), ids, None, top_k, "i8_w8a16", "silu")
    assert not out.isnan().any(), "rows left unwritten"
    ref = act_mul_strix(gemm_ref(x, deq, e, ids, top_k), "silu", torch.bfloat16)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("tokens", [1, 4, 16])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.bfloat16])
def test_w2_i8_w8a16_decode(tokens, weighted, scale_dtype):
    e, top_k, h, i = I8Q4["e"], I8Q4["top_k"], I8Q4["h"], I8Q4["i"]
    w, s, deq = i8_experts(e, h, i, seed=210 + tokens, scale_dtype=scale_dtype)
    ids = routes(tokens, e, top_k, seed=211 + tokens)
    c = randn((tokens * top_k, i), seed=310 + tokens)
    tw = torch.rand(tokens * top_k, device="cuda", generator=gen(tokens)) if weighted else None
    out = torch.full((tokens * top_k, h), float("nan"), device="cuda", dtype=torch.bfloat16)
    OPS.moe_decode(out, c, w, s.reshape(e, h), ids, tw, 1, "i8_w8a16", "none")
    assert not out.isnan().any(), "rows left unwritten"
    ref = gemm_ref(c, deq, e, ids, 1, tw).to(torch.bfloat16)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("tokens", [1, 25])
@pytest.mark.parametrize("block_m,block_n", [(16, 64), (64, 128), (128, 128)])
@pytest.mark.parametrize("gemm", ["w13", "w2"])
def test_gemm_i8_w8a16(tokens, block_m, block_n, gemm):
    e, top_k, h, i = I8Q4["e"], I8Q4["top_k"], I8Q4["h"], I8Q4["i"]
    n, k = (2 * i, h) if gemm == "w13" else (h, i)
    w, s, deq = i8_experts(e, n, k, seed=40 + tokens + block_m)
    ids = routes(tokens, e, top_k, seed=50 + tokens)
    tw = torch.rand((tokens, top_k), device="cuda", generator=gen(60 + tokens))
    if gemm == "w13":
        a = randn((tokens, k), seed=70 + tokens)
        a_top_k = top_k
    else:
        a = randn((tokens * top_k, k), seed=70 + tokens)
        a_top_k = 1
    srt, eid, npost = align(ids, block_m, e)
    out = torch.full(
        (tokens * top_k, n // 2 if gemm == "w13" else n),
        float("nan"),
        device="cuda",
        dtype=torch.bfloat16,
    )
    OPS.moe_gemm_i8_w8a16(
        out,
        a,
        w,
        s,
        srt,
        eid,
        npost,
        None if gemm == "w13" else tw.flatten(),
        a_top_k,
        block_m,
        block_n,
        gemm == "w13",
        "silu",
    )
    assert not out.isnan().any(), "rows left unwritten"
    if gemm == "w13":
        ref = act_mul_strix(gemm_ref(a, deq, e, ids, top_k), "silu", torch.bfloat16)
    else:
        ref = gemm_ref(a, deq, e, ids, 1, tw).to(torch.bfloat16)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("tokens,route_name", [(4, "MOE_INT8_ROUTE_DECODE"), (20, "MOE_INT8_ROUTE_PREFILL")])
def test_int8_w8a16_hadamard_end_to_end(tokens, route_name):
    e, top_k, h, i = I8Q4["e"], I8Q4["top_k"], I8Q4["h"], I8Q4["i"]
    w1, s1, d1 = i8_experts(e, 2 * i, h, seed=91)
    w2, s2, d2 = i8_experts(e, h, i, seed=92)
    ids = routes(tokens, e, top_k, seed=93 + tokens)
    tw = torch.rand((tokens, top_k), device="cuda", generator=gen(94))
    x = randn((tokens, h), seed=95 + tokens, scale=2.0)
    route, bm, bn, why = OPS.moe_int8_plan(x, None, None, w1, w2, s1, s2, ids, True, True, "", True, True)
    assert route == getattr(C, route_name), why
    slots = tokens * top_k
    c2 = torch.full((slots, i), float("nan"), device="cuda", dtype=torch.bfloat16)
    c3 = torch.full((slots, h), float("nan"), device="cuda", dtype=torch.bfloat16)
    if route_name == "MOE_INT8_ROUTE_DECODE":
        OPS.moe_int8_decode_run(c2, c3, x, None, w1, w2, s1, s2, tw, ids, False, True, True)
    else:
        srt, eid, npost = align(ids, bm, e)
        OPS.moe_int8_prefill_run(c2, c3, x, None, w1, w2, s1, s2, srt, eid, npost, tw, ids, bm, bn, False, True, True)
    assert not c3.isnan().any(), "rows left unwritten"
    gu = gemm_ref(had_ref(x), d1, e, ids, top_k)
    c2_ref = act_mul_strix(gu, "silu", torch.bfloat16)
    ref = gemm_ref(had_ref(c2_ref), d2, e, ids, 1, tw).to(torch.bfloat16)
    torch.testing.assert_close(c3.float(), ref.float(), rtol=3e-2, atol=0.2)
    cos = torch.nn.functional.cosine_similarity(c3.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.9999, f"cosine similarity {cos:.6f} too low"
