# SPDX-License-Identifier: GPL-3.0-only
"""The 16-level LUT int4 expert kernels and the Hadamard-rotated MoE routes
on Qwen4-35B-A3B shapes (top-8, w13 N=1024 K=2048, w2 N=2048 K=512, group
32):

- moe_decode mode "w4_lut16" (csrc/moe/moe_decode.hip): the streaming
  kernel's weights are the exact bf16 LUT values (kLut16Bf16) and each 32-k
  slice's fp32 sum is scaled by its group's fp32 scale -- the exact
  dequantized GEMM to within fp32 rounding, so the fp64 reference agrees
  nearly bit for bit (a tight tolerance and a bit-identical fraction);
- moe_gemm_w4a16_lut16 (csrc/moe/moe_gemm_w4a16.hip): the same LUT decode
  staged per weight as bf16(lut * scale) (group 32 does not take the
  deferred-scale path), on the 16x64 and 64x128 tiles, w13 with the fused
  silu-and-mul and w2 with the topk weights: ~0.1 % weight-rounding noise
  against the fp64 reference;
- moe_wna16_plan / moe_wna16_run with hadamard128 and lut16 end to end
  (csrc/dispatch/moe_bf16_wna16.cpp): H128 on the input, both GEMMs, H128
  on the intermediate -- the decode route at 4 tokens and the w4a16 route
  at 130, against the fp64 rotated-weight pipeline (x @ H -> w13 ->
  silu*up -> H -> w2, the topk weights per slot);
- moe_int8_plan / moe_int8_decode_run / moe_int8_prefill_run with
  hadamard128 (csrc/dispatch/moe_fp8_int8.cpp): the exact W8A8 pipeline --
  per-token int8 activations (vLLM's rule), exact int32 sums, * sa * sw,
  vLLM's silu_and_mul roundings -- with the prefill route taken at 20
  tokens because hadamard128 bypasses the 1024-token floor.
"""

import gc
import math

import pytest
import strix
import torch
from test_moe_decode import act_mul_strix, assert_matches, gemm_ref, gen, randn, routes
from test_moe_w8a8_decode import (
    gemm_ref as w8a8_gemm_ref,
    quant_rows as w8a8_quant_rows,
    silu_mul_ref as w8a8_silu_mul_ref,
)
from test_moe_wna16 import align, pack

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

OPS = torch.ops.strix
C = strix._C

# Qwen4-35B-A3B expert shapes (rows of the w4 decode kernel table).
Q4 = {"e": 32, "top_k": 8, "h": 2048, "i": 512, "group": 32}

# csrc/moe/w4_lut16.h kLut16F32: the 16-level symmetric Lloyd-Max quantizer
# for N(0, 1), normalized so max(|lut|) == 1.0; every value is exact in bf16
# (kLut16Bf16). A packed nibble is its index.
LUT16 = (
    -1.0, -0.7578125, -0.58984375, -0.453125,
    -0.3359375, -0.2314453125, -0.1328125, -0.04345703125,
    0.04345703125, 0.1328125, 0.2314453125, 0.3359375,
    0.453125, 0.58984375, 0.7578125, 1.0,
)

# The W8A8 shapes (e = 16: the expert count only offsets the weight pointer).
I8Q4 = {"e": 16, "top_k": 8, "h": 2048, "i": 512}


@pytest.fixture(autouse=True)
def _free_gpu_memory():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@pytest.fixture(autouse=True)
def _clean_moe_env(monkeypatch):
    """The plans read the moe environment at moe_init(); the route assertions
    assume the default token caps (w4 decode 128, w8a8 decode 16, w8a8 prefill
    floor 1024) and no STRIX_DISABLE / STRIX_ENABLE."""
    for v in ("STRIX_DISABLE", "STRIX_ENABLE", "STRIX_MOE_BM64_ROWS",
              "STRIX_MOE_W4_DECODE_MAX_TOKENS", "STRIX_MOE_W4_DECODE_TB",
              "STRIX_MOE_STAGE_V2", "STRIX_MOE_W8A8_DECODE_MAX_TOKENS",
              "STRIX_MOE_W8A8_PREFILL_MIN_TOKENS", "STRIX_MOE_W8A8_BLOCK"):
        monkeypatch.delenv(v, raising=False)
    OPS.moe_init()
    yield
    monkeypatch.undo()
    OPS.moe_init()


def _sylvester_hadamard(n: int) -> torch.Tensor:
    """The normalized Sylvester Hadamard matrix in fp64 (H @ H.T == I); the
    same construction as test_hadamard128's reference and
    bench/model/gptq_experts.make_hadamard."""
    h = torch.tensor([[1.0]], dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


H128 = _sylvester_hadamard(128)


def had_ref(t: torch.Tensor) -> torch.Tensor:
    """hadamard128's transform in fp64: every 128-element chunk of the last
    dimension multiplied by H128; bf16 in (cast up), bf16 out."""
    shape = t.shape
    out = t.to(torch.float64).reshape(-1, 128) @ H128.to(t.device).T
    return out.reshape(shape).to(torch.bfloat16)


def w4_experts(e, n, k, group=32, seed=0, scale_dtype=torch.bfloat16, lut16=True):
    """uint8 [E, N, K/2] (Triton WNA16 layout) with LUT16 or uniform (q - 8)
    values, scales [E, N, K/group], and expert -> exact dequantized float64."""
    g = gen(seed)
    q = torch.randint(0, 16, (e, n, k), device="cuda", dtype=torch.uint8, generator=g)
    w = pack(q)
    s = (torch.rand((e, n, k // group), device="cuda", generator=g)
         * 0.04 + 0.01).to(scale_dtype)
    if lut16:
        lut = torch.tensor(LUT16, device="cuda")

        def deq(i):
            sc = s[i].double().repeat_interleave(group, dim=-1)
            return lut[q[i].long()].double() * sc
    else:

        def deq(i):
            sc = s[i].double().repeat_interleave(group, dim=-1)
            return (q[i].double() - 8.0) * sc

    return w, s, deq


def w4_lut16_experts(e, n, k, group=32, seed=0, scale_dtype=torch.bfloat16):
    return w4_experts(e, n, k, group=group, seed=seed, scale_dtype=scale_dtype, lut16=True)


def run_w4_decode(mode, act, x, w, s, ids, tw, a_top_k):
    n = w.size(1)
    cols = n // 2 if act != "none" else n
    out = torch.full((ids.numel(), cols), float("nan"), device="cuda",
                     dtype=torch.bfloat16)
    torch.ops.strix.moe_decode(out, x, w, s, ids, tw, a_top_k, mode, act)
    return out


def run_w4_lut16(act, x, w, s, ids, tw, a_top_k):
    return run_w4_decode("w4_lut16", act, x, w, s, ids, tw, a_top_k)


@pytest.mark.parametrize("tokens", [1, 4, 24])
@pytest.mark.parametrize("h,i", [(2048, 512), (2560, 640)])
def test_w13_lut16_decode(tokens, h, i):
    e, top_k, group = Q4["e"], Q4["top_k"], Q4["group"]
    w, s, deq = w4_lut16_experts(e, 2 * i, h, group, seed=tokens + h)
    ids = routes(tokens, e, top_k, seed=tokens)
    x = randn((tokens, h), seed=100 + tokens)
    out = run_w4_lut16("silu", x, w, s, ids, None, top_k)
    assert not out.isnan().any(), "rows left unwritten"
    ref = act_mul_strix(gemm_ref(x, deq, e, ids, top_k), "silu", torch.bfloat16)
    assert_matches(out, ref, same_min=0.90)


@pytest.mark.parametrize("tokens", [1, 4, 24])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("h,i", [(2048, 512), (2560, 640)])
def test_w2_lut16_decode(tokens, weighted, h, i):
    e, top_k, group = Q4["e"], Q4["top_k"], Q4["group"]
    w, s, deq = w4_lut16_experts(e, h, i, group, seed=200 + tokens + h)
    ids = routes(tokens, e, top_k, seed=200 + tokens)
    c = randn((tokens * top_k, i), seed=300 + tokens)
    tw = (torch.rand(tokens * top_k, device="cuda", generator=gen(tokens))
          if weighted else None)
    out = run_w4_lut16("none", c, w, s, ids, tw, 1)
    assert not out.isnan().any(), "rows left unwritten"
    ref = gemm_ref(c, deq, e, ids, 1, tw).to(torch.bfloat16)
    assert_matches(out, ref, same_min=0.90)


@pytest.mark.parametrize("tokens", [1, 5])
@pytest.mark.parametrize("block_m,block_n", [(16, 64), (64, 128)])
@pytest.mark.parametrize("gemm", ["w13", "w2"])
def test_gemm_w4a16_lut16(tokens, block_m, block_n, gemm):
    e, top_k, h, i, group = Q4["e"], Q4["top_k"], Q4["h"], Q4["i"], Q4["group"]
    n, k = (2 * i, h) if gemm == "w13" else (h, i)
    w, s, deq = w4_lut16_experts(e, n, k, group, seed=40 + tokens + block_m)
    ids = routes(tokens, e, top_k, seed=50 + tokens)
    tw = torch.rand((tokens, top_k), device="cuda", generator=gen(60 + tokens))
    if gemm == "w13":
        a = randn((tokens, k), seed=70 + tokens)
        a_top_k = top_k
    else:
        a = randn((tokens * top_k, k), seed=70 + tokens)
        a_top_k = 1
    srt, eid, npost = align(ids, block_m, e)
    out = torch.full((tokens * top_k, n // 2 if gemm == "w13" else n), float("nan"),
                     device="cuda", dtype=torch.bfloat16)
    OPS.moe_gemm_w4a16_lut16(out, a, w, s, srt, eid, npost,
                             None if gemm == "w13" else tw.flatten(),
                             a_top_k, block_m, block_n, gemm == "w13", "silu", group)
    assert not out.isnan().any(), "rows left unwritten"
    if gemm == "w13":
        ref = act_mul_strix(gemm_ref(a, deq, e, ids, top_k), "silu", torch.bfloat16)
    else:
        ref = gemm_ref(a, deq, e, ids, 1, tw).to(torch.bfloat16)
    torch.testing.assert_close(out.float(), ref.float(), rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("tokens,route_name",
                         [(4, "MOE_WNA16_W4_DECODE"), (130, "MOE_WNA16_W4A16")])
def test_wna16_hadamard_lut16_end_to_end(tokens, route_name):
    """plan + run with hadamard128 and lut16 on both WNA16 routes: H128 on
    the input, the two LUT16 GEMMs, H128 on the intermediate, the topk
    weights per slot."""
    e, top_k, h, i, group = Q4["e"], Q4["top_k"], Q4["h"], Q4["i"], Q4["group"]
    w1, s1, d1 = w4_lut16_experts(e, 2 * i, h, group, seed=81)
    w2, s2, d2 = w4_lut16_experts(e, h, i, group, seed=82)
    ids = routes(tokens, e, top_k, seed=83 + tokens)
    tw = torch.rand((tokens, top_k), device="cuda", generator=gen(84))
    # A larger input so the outputs sit well above the tolerance's atol.
    x = randn((tokens, h), seed=85 + tokens, scale=2.0)
    route, bm, bn, why = OPS.moe_wna16_plan(x, w1, w2, s1, s2, ids, group, "silu",
                                            False, True, True, True, True)
    assert route == getattr(C, route_name), why
    slots = tokens * top_k
    c2 = torch.full((slots, i), float("nan"), device="cuda", dtype=torch.bfloat16)
    c3 = torch.full((slots, h), float("nan"), device="cuda", dtype=torch.bfloat16)
    if route_name == "MOE_WNA16_W4_DECODE":
        OPS.moe_wna16_run(c2, c3, x, w1, w2, s1, s2, None, None, None, tw, ids, route,
                          0, 0, group, "silu", False, False, True, True)
    else:
        srt, eid, npost = align(ids, bm, e)
        OPS.moe_wna16_run(c2, c3, x, w1, w2, s1, s2, srt, eid, npost, tw, ids, route,
                          bm, bn, group, "silu", False, False, True, True)
    assert not c3.isnan().any(), "rows left unwritten"
    # x @ H -> w13 -> silu*up -> H -> w2 with the topk weights per slot, in
    # fp64 on the exact dequantized (rotated) weights.
    gu = gemm_ref(had_ref(x), d1, e, ids, top_k)
    c2_ref = act_mul_strix(gu, "silu", torch.bfloat16)
    ref = gemm_ref(had_ref(c2_ref), d2, e, ids, 1, tw).to(torch.bfloat16)
    torch.testing.assert_close(c3.float(), ref.float(), rtol=3e-2, atol=3e-2)


def int8_experts(e, h, i, seed=0):
    """int8 [E, N, K] expert weights and their per-output-channel fp32 scales
    ([E * N, 1], as the checkpoint loads them)."""
    g = gen(seed)

    def w(n, k):
        return torch.randint(-127, 128, (e, n, k), device="cuda", generator=g,
                             dtype=torch.int8)

    def s(n):
        return torch.rand((e * n, 1), device="cuda", generator=g) * 2e-3 + 1e-4

    return w(2 * i, h), w(h, i), s(2 * i), s(h)


def w8a8_hadamard_ref(x, w1, w2, s1, s2, ids, tw, top_k, e):
    """The exact fp32 pipeline of moe_int8_decode_run / moe_int8_prefill_run
    with hadamard128: H128 on x, vLLM's per-token int8 activations, exact
    int32 sums * sa * sw, vLLM's silu_and_mul roundings, H128 on the
    intermediate, per-token int8 again, the w2 GEMM and the topk weights per
    slot."""
    w1s, w2s = s1.reshape(e, -1), s2.reshape(e, -1)
    qa, sa = w8a8_quant_rows(had_ref(x))
    v13 = w8a8_gemm_ref(qa, sa, w1, w1s, ids, top_k)
    c2 = w8a8_silu_mul_ref(v13)
    q2, sq2 = w8a8_quant_rows(had_ref(c2))
    return w8a8_gemm_ref(q2, sq2, w2, w2s, ids, 1, tw).to(torch.bfloat16)


def test_int8_decode_hadamard():
    e, top_k, h, i = I8Q4["e"], I8Q4["top_k"], I8Q4["h"], I8Q4["i"]
    w1, w2, s1, s2 = int8_experts(e, h, i, seed=91)
    tokens = 4
    ids = routes(tokens, e, top_k, seed=92)
    tw = torch.rand((tokens, top_k), device="cuda", generator=gen(93))
    x = randn((tokens, h), seed=94)
    route, _, _, why = OPS.moe_int8_plan(x, None, None, w1, w2, s1, s2, ids,
                                         True, True, "", True)
    assert route == C.MOE_INT8_ROUTE_DECODE, why
    c2 = torch.full((tokens * top_k, i), float("nan"), device="cuda",
                    dtype=torch.bfloat16)
    c3 = torch.full((tokens * top_k, h), float("nan"), device="cuda",
                    dtype=torch.bfloat16)
    OPS.moe_int8_decode_run(c2, c3, x, None, w1, w2, s1, s2, tw, ids, False, True)
    assert not c3.isnan().any(), "rows left unwritten"
    ref = w8a8_hadamard_ref(x, w1, w2, s1, s2, ids, tw, top_k, e)
    torch.testing.assert_close(c3.float(), ref.float(), rtol=2e-2, atol=0.1)
    same = (c3.view(torch.int16) == ref.view(torch.int16)).float().mean().item()
    assert same > 0.95, f"only {same:.4f} of the outputs are bit-identical"


def test_int8_prefill_hadamard():
    e, top_k, h, i = I8Q4["e"], I8Q4["top_k"], I8Q4["h"], I8Q4["i"]
    w1, w2, s1, s2 = int8_experts(e, h, i, seed=95)
    tokens = 20
    ids = routes(tokens, e, top_k, seed=96)
    tw = torch.rand((tokens, top_k), device="cuda", generator=gen(97))
    x = randn((tokens, h), seed=98)
    # hadamard128 takes the prefill route below STRIX_MOE_W8A8_PREFILL_MIN_TOKENS
    # (1024): the rotation is what the checkpoint is quantized for, so the
    # route's token floor does not apply to it.
    route, bm, bn, why = OPS.moe_int8_plan(x, None, None, w1, w2, s1, s2, ids,
                                           True, True, "", True)
    assert route == C.MOE_INT8_ROUTE_PREFILL, why
    srt, eid, npost = align(ids, bm, e)
    slots = tokens * top_k
    c2 = torch.full((slots, i), float("nan"), device="cuda", dtype=torch.bfloat16)
    c3 = torch.full((slots, h), float("nan"), device="cuda", dtype=torch.bfloat16)
    OPS.moe_int8_prefill_run(c2, c3, x, None, w1, w2, s1, s2, srt, eid, npost,
                             tw, ids, bm, bn, False, True)
    assert not c3.isnan().any(), "rows left unwritten"
    ref = w8a8_hadamard_ref(x, w1, w2, s1, s2, ids, tw, top_k, e)
    torch.testing.assert_close(c3.float(), ref.float(), rtol=2e-2, atol=2e-2)
    same = (c3.view(torch.int16) == ref.view(torch.int16)).float().mean().item()
    assert same > 0.98, f"only {same:.4f} of the outputs are bit-identical"


@pytest.mark.parametrize("mode", ["w4_lut16", "w4"])
@pytest.mark.parametrize("tokens", [1, 4, 24])
@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float16])
def test_w13_g16_decode(mode, tokens, scale_dtype):
    e, top_k, h, i, group = Q4["e"], Q4["top_k"], Q4["h"], Q4["i"], 16
    w, s, deq = w4_experts(e, 2 * i, h, group, seed=10 + tokens,
                           scale_dtype=scale_dtype, lut16=(mode == "w4_lut16"))
    ids = routes(tokens, e, top_k, seed=10 + tokens)
    x = randn((tokens, h), seed=110 + tokens)
    out = run_w4_decode(mode, "silu", x, w, s, ids, None, top_k)
    assert not out.isnan().any(), "rows left unwritten"
    ref = act_mul_strix(gemm_ref(x, deq, e, ids, top_k), "silu", torch.bfloat16)
    assert_matches(out, ref, same_min=0.90)


@pytest.mark.parametrize("mode", ["w4_lut16", "w4"])
@pytest.mark.parametrize("tokens", [1, 4, 24])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float16])
def test_w2_g16_decode(mode, tokens, weighted, scale_dtype):
    e, top_k, h, i, group = Q4["e"], Q4["top_k"], Q4["h"], Q4["i"], 16
    w, s, deq = w4_experts(e, h, i, group, seed=210 + tokens,
                           scale_dtype=scale_dtype, lut16=(mode == "w4_lut16"))
    ids = routes(tokens, e, top_k, seed=210 + tokens)
    c = randn((tokens * top_k, i), seed=310 + tokens)
    tw = (torch.rand(tokens * top_k, device="cuda", generator=gen(tokens))
          if weighted else None)
    out = run_w4_decode(mode, "none", c, w, s, ids, tw, 1)
    assert not out.isnan().any(), "rows left unwritten"
    ref = gemm_ref(c, deq, e, ids, 1, tw).to(torch.bfloat16)
    assert_matches(out, ref, same_min=0.90)


@pytest.mark.parametrize("tokens", [1, 5])
@pytest.mark.parametrize("block_m,block_n", [(16, 64), (64, 128)])
@pytest.mark.parametrize("gemm", ["w13", "w2"])
def test_gemm_w4a16_lut16_g16(tokens, block_m, block_n, gemm):
    e, top_k, h, i, group = Q4["e"], Q4["top_k"], Q4["h"], Q4["i"], 16
    n, k = (2 * i, h) if gemm == "w13" else (h, i)
    w, s, deq = w4_lut16_experts(e, n, k, group, seed=140 + tokens + block_m)
    ids = routes(tokens, e, top_k, seed=150 + tokens)
    tw = torch.rand((tokens, top_k), device="cuda", generator=gen(160 + tokens))
    if gemm == "w13":
        a = randn((tokens, k), seed=170 + tokens)
        a_top_k = top_k
    else:
        a = randn((tokens * top_k, k), seed=170 + tokens)
        a_top_k = 1
    srt, eid, npost = align(ids, block_m, e)
    out = torch.full((tokens * top_k, n // 2 if gemm == "w13" else n), float("nan"),
                     device="cuda", dtype=torch.bfloat16)
    OPS.moe_gemm_w4a16_lut16(out, a, w, s, srt, eid, npost,
                             None if gemm == "w13" else tw.flatten(),
                             a_top_k, block_m, block_n, gemm == "w13", "silu", group)
    assert not out.isnan().any(), "rows left unwritten"
    if gemm == "w13":
        ref = act_mul_strix(gemm_ref(a, deq, e, ids, top_k), "silu", torch.bfloat16)
    else:
        ref = gemm_ref(a, deq, e, ids, 1, tw).to(torch.bfloat16)
    torch.testing.assert_close(out.float(), ref.float(), rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("tokens,route_name",
                         [(4, "MOE_WNA16_W4_DECODE"), (130, "MOE_WNA16_W4A16")])
def test_wna16_hadamard_lut16_g16_end_to_end(tokens, route_name):
    e, top_k, h, i, group = Q4["e"], Q4["top_k"], Q4["h"], Q4["i"], 16
    w1, s1, d1 = w4_lut16_experts(e, 2 * i, h, group, seed=181)
    w2, s2, d2 = w4_lut16_experts(e, h, i, group, seed=182)
    ids = routes(tokens, e, top_k, seed=183 + tokens)
    tw = torch.rand((tokens, top_k), device="cuda", generator=gen(184))
    x = randn((tokens, h), seed=185 + tokens, scale=2.0)
    route, bm, bn, why = OPS.moe_wna16_plan(x, w1, w2, s1, s2, ids, group, "silu",
                                            False, True, True, True, True)
    assert route == getattr(C, route_name), why
    slots = tokens * top_k
    c2 = torch.full((slots, i), float("nan"), device="cuda", dtype=torch.bfloat16)
    c3 = torch.full((slots, h), float("nan"), device="cuda", dtype=torch.bfloat16)
    if route_name == "MOE_WNA16_W4_DECODE":
        OPS.moe_wna16_run(c2, c3, x, w1, w2, s1, s2, None, None, None, tw, ids, route,
                          0, 0, group, "silu", False, False, True, True)
    else:
        srt, eid, npost = align(ids, bm, e)
        OPS.moe_wna16_run(c2, c3, x, w1, w2, s1, s2, srt, eid, npost, tw, ids, route,
                          bm, bn, group, "silu", False, False, True, True)
    assert not c3.isnan().any(), "rows left unwritten"
    gu = gemm_ref(had_ref(x), d1, e, ids, top_k)
    c2_ref = act_mul_strix(gu, "silu", torch.bfloat16)
    ref = gemm_ref(had_ref(c2_ref), d2, e, ids, 1, tw).to(torch.bfloat16)
    torch.testing.assert_close(c3.float(), ref.float(), rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("tokens", [1, 4, 24])
@pytest.mark.parametrize("h,i,group", [(2048, 512, 16), (2048, 512, 32), (2560, 640, 32)])
@pytest.mark.parametrize("gemm", ["w13", "w2"])
def test_w4_lut16_h128_bitwise_vs_unfused(tokens, h, i, group, gemm):
    """Fused moe_decode mode 'w4_lut16_h128' must match unfused hadamard128 +
    moe_decode mode 'w4_lut16' bit-for-bit across all Strix-Mix shapes."""
    e, top_k = Q4["e"], Q4["top_k"]
    n, k = (2 * i, h) if gemm == "w13" else (h, i)
    w, s, _ = w4_lut16_experts(e, n, k, group, seed=400 + tokens + h + group)
    ids = routes(tokens, e, top_k, seed=401 + tokens)
    if gemm == "w13":
        x = randn((tokens, k), seed=402 + tokens)
        a_top_k, tw, act = top_k, None, "silu"
    else:
        x = randn((tokens * top_k, k), seed=402 + tokens)
        a_top_k = 1
        tw = torch.rand(tokens * top_k, device="cuda", generator=gen(403 + tokens))
        act = "none"
    x_rot = torch.empty_like(x)
    OPS.hadamard128(x, x_rot)
    ref = run_w4_decode("w4_lut16", act, x_rot, w, s, ids, tw, a_top_k)
    got = run_w4_decode("w4_lut16_h128", act, x, w, s, ids, tw, a_top_k)
    assert torch.equal(got, ref), (
        f"w4_lut16_h128 != hadamard128+w4_lut16 ({gemm} K={k} g={group} T={tokens}): "
        f"max_abs={(got.float() - ref.float()).abs().max().item()}"
    )
