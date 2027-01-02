# SPDX-License-Identifier: GPL-3.0-only
"""V2 of the weight-staging expert GEMMs (the default; STRIX_MOE_STAGE_V2=0
runs V1): moe_gemm_fp8 / fp8_raw and moe_gemm_w4a16 (csrc/moe/moe_v2.h).

V2 changes where the scales are loaded and converted, the e4m3 decode, the
16-row fragment to wave assignment and skips fragments past a wave row's last
valid row, but runs the same WMMAs in the same K order on the same operands:

- every format and tile, at row counts that leave full, partial and empty
  fragments, is bitwise the V1 output (STRIX_MOE_STAGE_V2=0) and matches the
  dequantized reference;
- valid rows that are not a prefix of their block (not a moe_align layout, but
  the kernel must not assume it), and blocks holding no valid row at all.
"""

import pytest
import strix
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


def align(flat: torch.Tensor, block_m: int, num_experts: int):
    """moe_align_block_size's layout (rows of an expert first, then padding to
    block_m with topk_ids.numel(); a spare partial block past the end)."""
    flat = flat.cpu()
    pad = flat.numel()
    sorted_ids, expert_ids = [], []
    for e in range(num_experts):
        ids = (flat == e).nonzero().flatten().tolist()
        if not ids:
            continue
        ids += [pad] * (-len(ids) % block_m)
        sorted_ids += ids
        expert_ids += [e] * (len(ids) // block_m)
    total = len(sorted_ids)
    sorted_ids += [pad] * (block_m // 2 + 3)
    expert_ids += [0]
    return (
        torch.tensor(sorted_ids, dtype=torch.int32, device="cuda"),
        torch.tensor(expert_ids, dtype=torch.int32, device="cuda"),
        torch.tensor([total], dtype=torch.int32, device="cuda"),
    )


def make_weights(fmt: str, e: int, n: int, k: int, g: torch.Generator):
    """(kernel weights, scales or None, dequantized reference [E, N, K] fp32)
    with the reference rounded the way the kernel stages the weights."""
    if fmt == "bf16":
        b = (torch.randn((e, n, k), device="cuda", generator=g) / k**0.5).to(torch.bfloat16)
        return b, None, b.float()
    if fmt.startswith(("fp8", "raw")):
        w = (torch.randn((e, n, k), device="cuda", generator=g) * 40).clamp(-448, 448)
        w = w.to(torch.float8_e4m3fn)
        if fmt.endswith("block"):
            s = torch.rand((e, n // 128, k // 128), device="cuda", generator=g) * 0.02 + 0.001
            full = s.repeat_interleave(128, 1).repeat_interleave(128, 2)
        else:
            s = torch.rand((e, n), device="cuda", generator=g) * 0.02 + 0.001
            full = s[..., None]
        ref = w.float() * full
        return w, s, ref if fmt.startswith("raw") else ref.to(torch.bfloat16).float()
    group = int(fmt.split("_g")[1])
    q = torch.randint(0, 16, (e, n, k), device="cuda", dtype=torch.uint8, generator=g)
    w = (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous()
    s = (torch.rand((e, n, k // group), device="cuda", generator=g) * 0.02 + 0.001).to(
        torch.bfloat16
    )
    ref = (q.float() - 8.0) * s.float().repeat_interleave(group, dim=-1)
    # All power-of-two groups (16 / 32 / 64 / 128) take V2 per-weight bf16
    # staging (V1 DEFER retired to eliminate the 3 pre-existing 128x64 spills).
    return w, s, ref.to(torch.bfloat16).float()


def reference(a, ref_w, flat, top_k, weights, gemm, activation):
    """The expert GEMM in fp32 on the dequantized weights, with the fused
    act(gate) * up for w13 and the routing weights for w2."""
    out = torch.empty(flat.numel(), ref_w.size(1), device="cuda")
    for e in flat.unique().tolist():
        slots = (flat == e).nonzero().flatten()
        out[slots] = a[slots // top_k].float() @ ref_w[e].t()
    if weights is not None:
        out = out * weights[:, None]
    if gemm == "w13":
        n = ref_w.size(1)
        gate, up = out[:, : n // 2], out[:, n // 2 :]
        act = F.silu(gate) if activation == "silu" else F.gelu(gate, approximate="tanh")
        out = act * up
    return out

# w13: N (gate; up) x K, w2: N x K. N % 256 for every tile, K % 128 for block
# scales; K = 192 (a multiple of 64, not 128) for the per-channel formats.
SHAPES = {"w13": (256, 256), "w2": (256, 128)}
FORMATS = ["fp8_block", "fp8_channel", "raw_block", "raw_channel", "w4_g32",
           "w4_g64", "w4_g128"]
TILES = [(16, 64), (32, 64), (64, 64), (64, 128), (128, 64), (128, 128), (64, 256)]


def counts_for(case: str, bm: int) -> list[int]:
    """Rows per expert."""
    if case == "full":
        return [bm, bm, 2 * bm]
    if case == "partial":
        # 1 row, a single fragment, 16 + 1, half, all but one, and a remainder
        # of each of those after a full block.
        rs = [1, 15, 16, 17, bm // 2, bm - 1]
        return rs + [bm + r for r in rs]
    assert case == "mixed"
    return [0, 1, 3, bm // 4, bm - 1, bm, bm + 1, bm + bm // 2 + 1, 2 * bm + 11,
            bm + 7, 3 * bm + 5, 33]


def shuffle_rows(routing, block_m: int, num_slots: int):
    """Moves each block's valid rows to the back of the block in reverse order,
    and appends one block of padding only (for the first expert): valid rows
    that are not a prefix, and a block in which every fragment is empty."""
    sorted_ids, expert_ids, num_post = (t.cpu() for t in routing)
    total = int(num_post[0])
    ids = sorted_ids[:total].view(-1, block_m).clone()
    for b in range(ids.size(0)):
        row = ids[b]
        valid = row[row < num_slots].flip(0)
        row[:] = num_slots
        if valid.numel():
            row[block_m - valid.numel():] = valid
    ids = torch.cat([ids.flatten(), torch.full((block_m,), num_slots, dtype=torch.int32)])
    eids = torch.cat([expert_ids[: total // block_m], expert_ids[:1], torch.zeros(1, dtype=torch.int32)])
    spare = torch.full((block_m // 2 + 3,), num_slots, dtype=torch.int32)
    return (
        torch.cat([ids, spare]).cuda(),
        eids.cuda(),
        torch.tensor([total + block_m], dtype=torch.int32, device="cuda"),
    )


def inputs(fmt, case, bm, gemm, k=None, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    counts = counts_for(case, bm)
    if sum(counts) % 2:
        counts = counts + [1]  # a spare one-row expert keeps top-2 slots whole
    e = len(counts)
    flat = torch.cat([torch.full((c,), i, dtype=torch.int64) for i, c in enumerate(counts)])
    flat = flat[torch.randperm(flat.numel(), generator=torch.Generator().manual_seed(seed))]
    n, kk = SHAPES[gemm]
    k = k or kk
    w, s, ref_w = make_weights(fmt, e, n, k, g)
    raw = fmt.startswith("raw")
    a_dtype = torch.float16 if raw else torch.bfloat16
    slots = flat.numel()
    if gemm == "w13":
        top_k, weights, out_cols = 2, None, n // 2
        a = torch.randn((slots // 2, k), device="cuda", generator=g).to(a_dtype)
    else:
        top_k, out_cols = 1, n
        a = torch.randn((slots, k), device="cuda", generator=g).to(a_dtype)
        weights = torch.rand(slots, device="cuda", generator=g)
    return flat.cuda(), e, w, s, ref_w, a, top_k, weights, out_cols


def gemm_out(fmt, flat, w, s, a, top_k, weights, out_cols, out_dtype, routing, bm, bn,
             gemm, activation):
    sorted_ids, expert_ids, num_post = routing
    c = torch.full((flat.numel(), out_cols), float("nan"), device="cuda", dtype=out_dtype)
    common = (sorted_ids, expert_ids, num_post, weights, top_k, bm, bn, gemm == "w13",
              activation)
    if fmt.startswith("fp8"):
        torch.ops.strix.moe_gemm_fp8(c, a, w, s, *common)
    elif fmt.startswith("raw"):
        torch.ops.strix.moe_gemm_fp8_raw(c, a, w, s, *common)
    else:
        torch.ops.strix.moe_gemm_w4a16(c, a, w, s, *common, int(fmt.split("_g")[1]))
    torch.cuda.synchronize()
    return c


def out_dtype_for(fmt, gemm, c_bf16=False):
    return torch.float16 if fmt.startswith("raw") and gemm == "w13" and not c_bf16 else torch.bfloat16


@pytest.mark.parametrize("gemm,activation", [("w13", "silu"), ("w13", "gelu_tanh"), ("w2", "silu")])
@pytest.mark.parametrize("case", ["full", "partial", "mixed"])
@pytest.mark.parametrize("bm,bn", TILES)
@pytest.mark.parametrize("fmt", FORMATS)
def test_v2_bitwise_v1(fmt, bm, bn, case, gemm, activation, monkeypatch):
    if activation == "gelu_tanh" and case != "mixed":
        pytest.skip("gelu epilogue: one case suffices")
    flat, e, w, s, ref_w, a, top_k, weights, out_cols = inputs(fmt, case, bm, gemm)
    odt = out_dtype_for(fmt, gemm)
    routing = align(flat, bm, e)
    args = (fmt, flat, w, s, a, top_k, weights, out_cols, odt, routing, bm, bn, gemm, activation)
    monkeypatch.setenv("STRIX_MOE_STAGE_V2", "0")
    v1 = gemm_out(*args)
    monkeypatch.setenv("STRIX_MOE_STAGE_V2", "1")
    v2 = gemm_out(*args)
    assert not v2.isnan().any(), "rows left unwritten"
    assert torch.equal(v1, v2), f"V2 != V1, max |d| {(v1.float() - v2.float()).abs().max()}"
    ref = reference(a, ref_w, flat, top_k, weights, gemm, activation)
    peak = ref.abs().amax()
    tol = 4e-3 if odt == torch.float16 else 1.5e-2
    torch.testing.assert_close(v2.float() / peak, ref / peak, rtol=0, atol=tol)


@pytest.mark.parametrize("gemm", ["w13", "w2"])
@pytest.mark.parametrize("bm,bn", [(16, 64), (64, 128), (128, 128)])
@pytest.mark.parametrize("fmt", FORMATS)
def test_v2_unordered_rows_and_empty_block(fmt, bm, bn, gemm, monkeypatch):
    """Valid rows at the back of their blocks in reverse order, and one block of
    padding only: V2 runs a wave row's fragments up to its last valid one, so
    the output is still V1's, and the empty block writes nothing."""
    flat, e, w, s, ref_w, a, top_k, weights, out_cols = inputs(fmt, "mixed", bm, gemm)
    odt = out_dtype_for(fmt, gemm)
    routing = shuffle_rows(align(flat, bm, e), bm, flat.numel())
    args = (fmt, flat, w, s, a, top_k, weights, out_cols, odt, routing, bm, bn, gemm, "silu")
    monkeypatch.setenv("STRIX_MOE_STAGE_V2", "0")
    v1 = gemm_out(*args)
    monkeypatch.setenv("STRIX_MOE_STAGE_V2", "1")
    v2 = gemm_out(*args)
    assert not v2.isnan().any()
    assert torch.equal(v1, v2)
    ref = reference(a, ref_w, flat, top_k, weights, gemm, "silu")
    peak = ref.abs().amax()
    tol = 4e-3 if odt == torch.float16 else 1.5e-2
    torch.testing.assert_close(v2.float() / peak, ref / peak, rtol=0, atol=tol)


@pytest.mark.parametrize("sdt", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bm,bn", [(16, 64), (64, 128), (128, 128)])
@pytest.mark.parametrize("gemm", ["w13", "w2"])
@pytest.mark.parametrize("fmt", ["fp8_channel", "raw_channel"])
def test_v2_gemma_k(fmt, gemm, bm, bn, sdt, monkeypatch):
    """K a multiple of 64 but not 128 (gemma-4's w2 has K = 704), per-channel
    scales in each dtype the kernels take: bitwise V1."""
    flat, e, w, s, _ref_w, a, top_k, weights, out_cols = inputs(fmt, "mixed", bm, gemm, k=192)
    s = s.to(sdt)
    odt = out_dtype_for(fmt, gemm)
    routing = align(flat, bm, e)
    args = (fmt, flat, w, s, a, top_k, weights, out_cols, odt, routing, bm, bn, gemm,
            "gelu_tanh")
    monkeypatch.setenv("STRIX_MOE_STAGE_V2", "0")
    v1 = gemm_out(*args)
    monkeypatch.setenv("STRIX_MOE_STAGE_V2", "1")
    assert torch.equal(v1, gemm_out(*args))


@pytest.mark.parametrize("bm,bn", [(64, 128), (128, 128)])
def test_v2_raw_bf16_intermediate(bm, bn, monkeypatch):
    """Raw w13 writing a bf16 intermediate (Flint, FP16_INTER_UNSAFE)."""
    for fmt in ("raw_block", "raw_channel"):
        flat, e, w, s, _ref_w, a, top_k, weights, out_cols = inputs(fmt, "mixed", bm, "w13")
        routing = align(flat, bm, e)
        args = (fmt, flat, w, s, a, top_k, weights, out_cols, torch.bfloat16, routing, bm, bn,
                "w13", "silu")
        monkeypatch.setenv("STRIX_MOE_STAGE_V2", "0")
        v1 = gemm_out(*args)
        monkeypatch.setenv("STRIX_MOE_STAGE_V2", "1")
        assert torch.equal(v1, gemm_out(*args)), fmt


def test_v2_all_e4m3_codes(monkeypatch):
    """Every finite e4m3 code through the V2 decode (bf16 staging and raw),
    against V1 and the exact values."""
    n, k = 128, 128
    codes = torch.arange(256, dtype=torch.uint8)
    codes = codes[(codes & 0x7F) != 0x7F]  # no NaN
    flat = codes.repeat((n * k) // codes.numel() + 1)[: n * k].reshape(n, k)
    w = flat.view(torch.float8_e4m3fn).reshape(1, n, k).cuda()
    s = torch.full((1, n), 0.5, device="cuda")
    exact = w[0].float() * 0.5
    sorted_ids = torch.tensor(list(range(16)) + [16] * 16, dtype=torch.int32, device="cuda")
    expert_ids = torch.zeros(2, dtype=torch.int32, device="cuda")
    num_post = torch.tensor([16], dtype=torch.int32, device="cuda")
    # A = 16 one-hot rows: C[r, :] = W[:, r] * s (one product per output).
    eye = torch.zeros(16, k, device="cuda")
    eye[torch.arange(16), torch.arange(16) * 7] = 1.0
    want = exact[:, torch.arange(16) * 7].t()
    for fmt, op, adt in (("fp8", torch.ops.strix.moe_gemm_fp8, torch.bfloat16),
                         ("raw", torch.ops.strix.moe_gemm_fp8_raw, torch.float16)):
        outs = {}
        for stage in ("v1", "v2"):
            monkeypatch.setenv("STRIX_MOE_STAGE_V2", "0" if stage == "v1" else "1")
            c = torch.empty(16, n, device="cuda", dtype=torch.bfloat16)
            op(c, eye.to(adt), w, s, sorted_ids, expert_ids, num_post, None, 1, 16, 64,
               False, "silu")
            torch.cuda.synchronize()
            outs[stage] = c
        assert torch.equal(outs["v1"], outs["v2"]), fmt
        # One product per output, written as bf16: every staging path gives
        # bf16(w * s) here (w * 0.5 is exact in bf16 for every e4m3 value).
        torch.testing.assert_close(outs["v2"].float(), want.to(torch.bfloat16).float(),
                                   rtol=0, atol=0)
