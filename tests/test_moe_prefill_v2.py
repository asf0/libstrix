# SPDX-License-Identifier: GPL-3.0-only
"""MoE prefill kernels of the second round (csrc/moe):

- moe_gemm_bf16 for every tile, activation and fill (full, partial, empty
  fragments): against the fp32 reference, the same bits on a second launch,
  and the same bits when the valid rows are not a prefix of their block (a
  WMMA output row depends only on its own A row) and with a block of padding
  only;
- moe_act_quant_tok_i8 + moe_gemm_w8a8 (the W8A8 prefill route): vLLM's
  per_token_quant_int8 bit for bit, and the checkpoint's arithmetic (exact
  int32 sums * sa * sw, Triton's roundings around silu_and_mul, routing
  weights on the w2 output) against the reference of test_moe_w8a8_decode and
  against moe_w8a8_decode itself on the same inputs;
- the plugin's tile choice by rows per expert (bf16_blocks / rows_blocks).

The weight-staging V2 kernels' bitwise tests (now also covering the hoisted
A / W offsets of the moe_gemm_fp8 V2 kernels) are tests/test_moe_stage_v2.py.
"""

import re
from pathlib import Path

import pytest
import strix
import torch
from test_moe_stage_v2 import align, counts_for, make_weights, reference, shuffle_rows
from test_moe_w8a8_decode import (
    assert_matches,
    experts,
    gemm_ref,
    quant_rows,
    randn,
    routes,
    silu_mul_ref,
)

gpu = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

SHAPES = {"w13": (256, 256), "w2": (256, 128)}
BF16_TILES = [(16, 64), (32, 64), (64, 64), (64, 128), (128, 64), (128, 128), (64, 256)]


def _inputs(fmt, case, bm, gemm, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    counts = counts_for(case, bm)
    if sum(counts) % 2:
        counts = counts + [1]
    e = len(counts)
    flat = torch.cat([torch.full((c,), i, dtype=torch.int64) for i, c in enumerate(counts)])
    flat = flat[torch.randperm(flat.numel(), generator=torch.Generator().manual_seed(seed))]
    n, k = SHAPES[gemm]
    w, s, ref_w = make_weights(fmt, e, n, k, g)
    slots = flat.numel()
    if gemm == "w13":
        top_k, weights, out_cols = 2, None, n // 2
        a = torch.randn((slots // 2, k), device="cuda", generator=g).to(torch.bfloat16)
    else:
        top_k, out_cols = 1, n
        a = torch.randn((slots, k), device="cuda", generator=g).to(torch.bfloat16)
        weights = torch.rand(slots, device="cuda", generator=g)
    return flat.cuda(), e, w, s, ref_w, a, top_k, weights, out_cols


def _bf16_out(flat, w, a, top_k, weights, out_cols, routing, bm, bn, gemm, act):
    sid, eid, npost = routing
    c = torch.full((flat.numel(), out_cols), float("nan"), device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.moe_gemm_bf16(c, a, w, sid, eid, npost, weights, top_k, bm, bn,
                                  gemm == "w13", act)
    torch.cuda.synchronize()
    return c


# ---------------------------------------------------------------- bf16


@gpu
@pytest.mark.parametrize("gemm,act", [("w13", "silu"), ("w13", "gelu_tanh"), ("w2", "silu")])
@pytest.mark.parametrize("case", ["full", "partial", "mixed"])
@pytest.mark.parametrize("bm,bn", BF16_TILES)
def test_bf16_matches_reference(bm, bn, case, gemm, act):
    if act == "gelu_tanh" and case != "mixed":
        pytest.skip("gelu epilogue: one case suffices")
    flat, e, w, _s, ref_w, a, top_k, weights, out_cols = _inputs("bf16", case, bm, gemm)
    routing = align(flat, bm, e)
    args = (flat, w, a, top_k, weights, out_cols, routing, bm, bn, gemm, act)
    out = _bf16_out(*args)
    assert not out.isnan().any(), "rows left unwritten"
    assert torch.equal(out, _bf16_out(*args)), "not deterministic"
    ref = reference(a, ref_w, flat, top_k, weights, gemm, act)
    peak = ref.abs().amax()
    torch.testing.assert_close(out.float() / peak, ref / peak, rtol=0, atol=1.5e-2)


@gpu
@pytest.mark.parametrize("gemm", ["w13", "w2"])
@pytest.mark.parametrize("bm,bn", [(32, 64), (64, 128), (128, 128)])
def test_bf16_unordered_rows_and_empty_block(bm, bn, gemm):
    """Valid rows at the back of their blocks in reverse order, one block of
    padding only, and a strided A (padding rows read token 0's row): the
    bits of the moe_align layout."""
    flat, e, w, _s, ref_w, a, top_k, weights, out_cols = _inputs("bf16", "mixed", bm, gemm)
    store = torch.randn((a.size(0), a.size(1) + 64), device="cuda").to(torch.bfloat16)
    store[:, : a.size(1)] = a
    a = store[:, : a.size(1)]
    aligned = align(flat, bm, e)
    args = (flat, w, a, top_k, weights, out_cols)
    base = _bf16_out(*args, aligned, bm, bn, gemm, "silu")
    out = _bf16_out(*args, shuffle_rows(aligned, bm, flat.numel()), bm, bn, gemm, "silu")
    assert not out.isnan().any()
    assert torch.equal(out, base)
    ref = reference(a, ref_w, flat, top_k, weights, gemm, "silu")
    peak = ref.abs().amax()
    torch.testing.assert_close(out.float() / peak, ref / peak, rtol=0, atol=1.5e-2)


# ---------------------------------------------------------------- W8A8 prefill


@gpu
@pytest.mark.parametrize("rows,k", [(1, 512), (37, 2048), (300, 512), (2048, 2048), (5, 1024)])
def test_act_quant_tok_matches_reference(rows, k):
    x = randn((rows, k), seed=rows + k, scale=3.0)
    x[0, : k // 2] = 0  # a partly zero row
    q = torch.empty(rows, k, device="cuda", dtype=torch.int8)
    s = torch.empty(rows, device="cuda")
    torch.ops.strix.moe_act_quant_tok_i8(x, q, s)
    qr, sr = quant_rows(x)
    assert torch.equal(q, qr)
    assert torch.equal(s, sr)


@gpu
def test_act_quant_tok_matches_vllm():
    int8_utils = pytest.importorskip(
        "vllm.model_executor.layers.quantization.utils.int8_utils"
    )
    for seed in range(8):
        g = torch.Generator(device="cuda").manual_seed(seed)
        mag = 10.0 ** (torch.rand(64, 1, device="cuda", generator=g) * 6 - 3)
        x = (randn((64, 512), seed=100 + seed).float() * mag).to(torch.bfloat16)
        q = torch.empty(64, 512, device="cuda", dtype=torch.int8)
        s = torch.empty(64, device="cuda")
        torch.ops.strix.moe_act_quant_tok_i8(x, q, s)
        qv, sv = int8_utils.per_token_quant_int8(x)
        assert torch.equal(q, qv), f"seed {seed}"
        assert torch.equal(s, sv.reshape(-1)), f"seed {seed}"


def _w8a8(c, qa, sa, w, sw, routing, weights, top_k, bm, bn, silu):
    sid, eid, npost = routing
    torch.ops.strix.moe_gemm_w8a8(c, qa, sa, w, sw, sid, eid, npost, weights, top_k, bm, bn,
                                  silu)
    torch.cuda.synchronize()
    return c


W8A8_TILES = [(64, 64), (64, 128), (128, 128)]


@gpu
@pytest.mark.parametrize("tokens", [7, 300, 1024])
@pytest.mark.parametrize("bm,bn", W8A8_TILES)
def test_w8a8_w13(tokens, bm, bn):
    """Qwen3.6-35B-A3B w13 shape (E 256 top-8, N 1024, K 2048), bf16 input
    quantized by moe_act_quant_tok_i8, against the W8A8 reference."""
    e, top_k, n, k = 256, 8, 1024, 2048
    w, sw = experts(e, n, k, pitch_pad=16, seed=tokens)
    ids = routes(tokens, num_experts=e, top_k=top_k, seed=tokens)
    x = randn((tokens, k), seed=1000 + tokens, scale=3.0)
    qa = torch.empty(tokens, k, device="cuda", dtype=torch.int8)
    sa = torch.empty(tokens, device="cuda")
    torch.ops.strix.moe_act_quant_tok_i8(x, qa, sa)
    routing = align(ids.flatten().long(), bm, e)
    c = torch.full((tokens * top_k, n // 2), float("nan"), device="cuda", dtype=torch.bfloat16)
    out = _w8a8(c, qa, sa, w, sw, routing, None, top_k, bm, bn, True)
    assert not out.isnan().any()
    qr, sr = quant_rows(x)
    assert_matches(out, silu_mul_ref(gemm_ref(qr, sr, w, sw, ids, top_k)))


@gpu
@pytest.mark.parametrize("tokens", [7, 300])
@pytest.mark.parametrize("bm,bn", W8A8_TILES)
@pytest.mark.parametrize("weighted", [True, False])
def test_w8a8_w2(tokens, bm, bn, weighted):
    """w2 shape (N 2048, K 512): no transcendental in the epilogue, so every
    output is the reference's bits."""
    e, top_k, n, k = 256, 8, 2048, 512
    w, sw = experts(e, n, k, seed=50 + tokens)
    ids = routes(tokens, num_experts=e, top_k=top_k, seed=50 + tokens)
    slots = tokens * top_k
    cin = randn((slots, k), seed=2000 + tokens)
    q2, s2 = quant_rows(cin)
    tw = torch.rand(tokens, top_k, device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(3)) if weighted else None
    routing = align(ids.flatten().long(), bm, e)
    c = torch.full((slots, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    out = _w8a8(c, q2, s2, w, sw.unsqueeze(-1), routing,
                None if tw is None else tw.flatten().contiguous(), 1, bm, bn, False)
    ref = gemm_ref(q2, s2, w, sw, ids, 1, tw).to(torch.bfloat16)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@gpu
@pytest.mark.parametrize("bm,bn", [(64, 128), (128, 128)])
@pytest.mark.parametrize("silu", [True, False])
def test_w8a8_unordered_rows_and_empty_block(bm, bn, silu):
    """Valid rows not a prefix of their block, and a block of padding only:
    the same bits as the moe_align layout, nothing written for padding."""
    flat = torch.tensor(counts_for("mixed", bm))
    e = flat.numel()
    flat = torch.cat([torch.full((int(c),), i, dtype=torch.int64) for i, c in enumerate(flat)])
    flat = flat[torch.randperm(flat.numel(), generator=torch.Generator().manual_seed(0))]
    if flat.numel() % 2:
        flat = torch.cat([flat, torch.tensor([0])])
    flat = flat.cuda()
    top_k = 2 if silu else 1
    n, k = (256, 256) if silu else (256, 128)
    w, sw = experts(e, n, k, seed=9)
    rows = flat.numel() // top_k
    x = randn((rows, k), seed=10, scale=2.0)
    qa, sa = quant_rows(x)
    tw = None if silu else torch.rand(flat.numel(), device="cuda")
    cols = n // 2 if silu else n

    def run(routing):
        c = torch.full((flat.numel(), cols), float("nan"), device="cuda", dtype=torch.bfloat16)
        return _w8a8(c, qa, sa, w, sw, routing, tw, top_k, bm, bn, silu)

    plain = run(align(flat, bm, e))
    shuffled = run(shuffle_rows(align(flat, bm, e), bm, flat.numel()))
    assert not plain.isnan().any()
    assert torch.equal(plain.view(torch.int16), shuffled.view(torch.int16))


@gpu
@pytest.mark.parametrize("tokens", [4, 16])
def test_w8a8_matches_decode_kernel(tokens):
    """The prefill and decode W8A8 kernels implement the same arithmetic:
    both GEMMs on identical inputs agree (bit for bit except where the silu
    exp differs by an ulp before the bf16 rounding)."""
    e, top_k = 256, 8
    w1, s1 = experts(e, 1024, 2048, seed=21)
    w2, s2 = experts(e, 2048, 512, seed=22)
    ids = routes(tokens, num_experts=e, top_k=top_k, seed=23 + tokens)
    x = randn((tokens, 2048), seed=24 + tokens, scale=3.0)
    tw = torch.rand(tokens * top_k, device="cuda")
    slots = tokens * top_k
    d13 = torch.empty(slots, 512, device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.moe_w8a8_decode(d13, x, None, w1, s1, ids, None, top_k, True)
    d2 = torch.empty(slots, 2048, device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.moe_w8a8_decode(d2, d13, None, w2, s2, ids, tw, 1, False)

    qa = torch.empty(tokens, 2048, device="cuda", dtype=torch.int8)
    sa = torch.empty(tokens, device="cuda")
    torch.ops.strix.moe_act_quant_tok_i8(x, qa, sa)
    routing = align(ids.flatten().long(), 64, e)
    p13 = _w8a8(torch.empty_like(d13), qa, sa, w1, s1, routing, None, top_k, 64, 128, True)
    assert_matches(p13, d13)
    # w2 from the decode kernel's intermediate, so both quantize the same rows.
    q2 = torch.empty(slots, 512, device="cuda", dtype=torch.int8)
    sq2 = torch.empty(slots, device="cuda")
    torch.ops.strix.moe_act_quant_tok_i8(d13, q2, sq2)
    p2 = _w8a8(torch.empty_like(d2), q2, sq2, w2, s2, routing, tw, 1, 64, 128, False)
    assert torch.equal(p2.view(torch.int16), d2.view(torch.int16))


@gpu
def test_w8a8_rejects_what_it_cannot_take():
    w, sw = experts(4, 256, 96)
    qa = torch.zeros(4, 96, device="cuda", dtype=torch.int8)
    sa = torch.ones(4, device="cuda")
    flat = torch.zeros(8, dtype=torch.int64).cuda()
    routing = align(flat, 64, 4)
    c = torch.empty(8, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="K % 64"):
        _w8a8(c, qa, sa, w, sw, routing, None, 2, 64, 128, True)
    w, sw = experts(4, 256, 128)
    qa = torch.zeros(4, 128, device="cuda", dtype=torch.int8)
    with pytest.raises(RuntimeError, match="unsupported block_m/block_n"):
        _w8a8(c, qa, sa, w, sw, routing, None, 2, 256, 128, True)


# ---------------------------------------------------------------- plugin tiles


def test_tile_choice_is_instantiated():
    from strix_vllm import moe

    root = Path(__file__).parents[1] / "csrc" / "moe"
    bf16 = set(re.findall(r"STRIX_MOE\((\d+), (\d+),",
                          (root / "moe_gemm_bf16.hip").read_text()))
    w8 = set(re.findall(r"dispatch_w8<(\d+), (\d+),", (root / "moe_gemm_w8a16.hip").read_text()))
    w8a8 = set(re.findall(r"STRIX_W8A8\((\d+), (\d+),", (root / "moe_gemm_w8a8.hip").read_text()))
    assert {(str(a), str(b)) for a, b in moe._W8A8_TILES} == w8a8
    for e, top_k in ((256, 8), (128, 8), (64, 4), (512, 10)):
        for tokens in (1, 2, 16, 1024, 1025, 2048, 2049, 4096, 8192):
            bm, bn = moe.bf16_blocks(tokens, top_k, e)
            assert (str(bm), str(bn)) in bf16, f"bf16_blocks -> {bm}x{bn}"
            bm, bn = moe.rows_blocks(tokens, top_k, e)
            assert (str(bm), str(bn)) in w8, f"rows_blocks -> {bm}x{bn}"


def test_rows_per_expert_picks_64_rows():
    from strix_vllm import moe

    if moe._BM64_ROWS != 64:
        pytest.skip("STRIX_MOE_BM64_ROWS set in the environment")
    # Qwen3.6-35B-A3B (E 256, top-8): 64 rows per expert up to 2048 tokens.
    assert moe.rows_blocks(2048, 8, 256) == (64, 128)
    assert moe.rows_blocks(2049, 8, 256) == (128, 128)
    # gemma-4-26B-A4B / LFM2.5: 128 rows per expert at 2048 -> unchanged.
    assert moe.rows_blocks(2048, 8, 128) == (128, 128)
    assert moe.rows_blocks(2048, 4, 64) == (128, 128)
    # bf16 keeps the token-count tiles (64x128 measured slower there).
    for tokens in (1, 2, 3, 1024, 2048, 8192):
        assert moe.bf16_blocks(tokens, 8, 256) == moe.strix_blocks(tokens)
