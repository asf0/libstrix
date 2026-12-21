# SPDX-License-Identifier: GPL-3.0-only
"""`strix::sparse_mqa_fp8` vs an exact FP32 PyTorch reference.

Mistral 5 / NemoChonk's sparse MQA decode attends every query row over its
own top-k selected rows of the flat fp8_ds_mla KV cache — uint8 rows
[K e4m3 (256) | V e4m3 (256) | k_s0, k_s1, v_s0, v_s1] with one fp32 scale
per 128-d group — with all query heads over the single MQA KV head. The
per-group scales fold into the score (K) and into P (V), the softmax runs
over the live selection only, and `out` comes back bf16 with `max_logits` /
`lse` base-e fp32; a row that saw no key leaves `out` zero, `max_logits`
-inf and `lse` +inf. num_splits in {1, 2, 4, 8, 16} splits a token's
selection over blocks in whole 16-key steps, the merge kernel recombining
the partial softmaxes.

Covered: every head count (including the 16-head block boundary and
NemoChonk's 32) over every split count, token counts across the grid's z
axis, topk from one 16-key step to the ~2k decode window, -1 / out-of-range
/ past-count invalid indices, all-invalid rows, topk_length, non-contiguous
outer strides on q / kv / indices / out, sm_scales from 2^-20 to 2^+10, an
empty batch, and CUDA-graph capture with in-place input updates between
replays at one and eight splits.
"""

import math

import pytest
import torch

try:
    import strix  # noqa: F401  (registers torch.ops.strix.*)

    torch.ops.strix.sparse_mqa_fp8  # noqa: B018
    HAS_OP = True
except (ImportError, AttributeError, RuntimeError):
    HAS_OP = False

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(not HAS_OP, reason="needs strix::sparse_mqa_fp8"),
]

DEV = "cuda"
HEADS = (1, 7, 16, 24, 32)
TOKENS = (1, 4, 17, 64)
TOPK = (16, 64, 512, 2048)
SPLITS = (1, 2, 4, 8, 16)
ROW = 528  # [K e4m3 256 | V e4m3 256 | k_s0, k_s1, v_s0, v_s1 fp32]


def _q(tokens, heads, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, heads, 256, dtype=torch.bfloat16, generator=g).to(DEV)


def _kv_cache(rows, seed=1, floor=2.0**-10):
    """fp8_ds_mla rows as the fork's writer leaves them: e4m3 K/V halves,
    each 128-d group with its power-of-two fp32 scale."""
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(rows, 256, generator=g)
    v = torch.randn(rows, 256, generator=g)
    kv = torch.zeros(rows, 1, ROW, dtype=torch.uint8)
    for half, src in enumerate((k, v)):
        for grp in range(2):
            x = src[:, grp * 128 : (grp + 1) * 128]
            amax = x.abs().amax(dim=1).clamp_min(floor)
            scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
            q = (x * scale.reciprocal()[:, None]).clamp(-448.0, 448.0)
            kv[:, 0, half * 256 + grp * 128 : half * 256 + (grp + 1) * 128] = (
                q.to(torch.float8_e4m3fn).view(torch.uint8)
            )
            off = 512 + half * 8 + grp * 4
            kv[:, 0, off : off + 4] = scale[:, None].view(torch.uint8)
    return kv.to(DEV)


def _indices(tokens, topk, rows, seed=2):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, rows, (tokens, 1, topk), dtype=torch.int32, generator=g
    ).to(DEV)


def run_sparse_mqa_fp8(q, kv, indices, sm_scale, topk_length=None, num_splits=1):
    """The op call the wrapper makes for a window the kernel takes."""
    tokens, heads, _ = q.shape
    out = torch.empty_like(q)
    max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(max_logits)
    ws_o = ws_ml = None
    if num_splits > 1:
        ws_o = torch.empty(
            (tokens, heads, num_splits, 256), dtype=torch.float32, device=q.device
        )
        ws_ml = torch.empty(
            (tokens, heads, num_splits, 2), dtype=torch.float32, device=q.device
        )
    torch.ops.strix.sparse_mqa_fp8(
        out,
        max_logits,
        lse,
        q,
        kv,
        indices,
        topk_length,
        float(sm_scale),
        int(num_splits),
        ws_o,
        ws_ml,
    )
    return out, max_logits, lse


def sparse_mqa_fp8_ref(q, kv, indices, sm_scale, topk_length=None):
    """Exact fp32 reference: every row attends its own live selection."""
    qf = q.cpu().to(torch.float32)
    kvc = kv.cpu()
    idx = indices.cpu()
    cnt = topk_length.cpu() if topk_length is not None else None
    tokens, heads, _ = qf.shape
    topk = idx.shape[-1]
    rows = kvc.shape[0]
    k = kvc[:, 0, :256].view(torch.float8_e4m3fn).to(torch.float32)
    v = kvc[:, 0, 256:512].view(torch.float8_e4m3fn).to(torch.float32)
    sc = kvc[:, 0, 512:].view(torch.float32)  # [rows, 4]: k_s0, k_s1, v_s0, v_s1
    out = torch.zeros(tokens, heads, 256)
    max_logits = torch.full((tokens, heads), -math.inf)
    lse = torch.full((tokens, heads), math.inf)
    for t in range(tokens):
        sel = idx[t, 0]
        live = (sel >= 0) & (sel < rows)
        eff = int(cnt[t]) if cnt is not None else topk
        live[eff:] = False
        if not bool(live.any()):
            continue  # out 0, max_logits -inf, lse +inf
        r = sel.clamp(0, rows - 1)
        kr, vr, scr = k[r], v[r], sc[r]
        score = (
            torch.einsum("hd,jd->hj", qf[t, :, :128], kr[:, :128]) * scr[:, 0]
            + torch.einsum("hd,jd->hj", qf[t, :, 128:], kr[:, 128:]) * scr[:, 1]
        ) * sm_scale
        score[:, ~live] = -math.inf
        m = score.max(dim=1).values
        p = torch.exp(score - m[:, None])
        l = p.sum(dim=1)
        vscale = torch.cat(
            [scr[:, 2:3].expand(topk, 128), scr[:, 3:4].expand(topk, 128)], dim=1
        )
        out[t] = (p / l[:, None]) @ (vr * vscale)
        max_logits[t] = m
        lse[t] = m + l.log()
    return out, max_logits, lse


def _check(out, max_logits, lse, ref_out, ref_ml, ref_lse):
    """Parity: out within P's bf16 rounding, max_logits / lse within fp32
    accumulation; a token with no live key exactly out 0 / -inf / +inf."""
    assert out.dtype == torch.bfloat16 and out.shape == ref_out.shape
    assert max_logits.dtype == torch.float32 and lse.dtype == torch.float32
    got_out, got_ml, got_lse = out.cpu(), max_logits.cpu(), lse.cpu()
    empty = torch.isneginf(ref_ml[:, 0])
    if empty.any():
        assert (got_out[empty] == 0).all()
        assert torch.isneginf(got_ml[empty]).all()
        assert torch.isposinf(got_lse[empty]).all()
    live = ~empty
    if live.any():
        torch.testing.assert_close(
            got_out[live].float(), ref_out[live], atol=1.2e-2, rtol=1.2e-2
        )
        torch.testing.assert_close(got_ml[live], ref_ml[live], atol=2e-3, rtol=1e-3)
        torch.testing.assert_close(got_lse[live], ref_lse[live], atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize("num_splits", SPLITS)
@pytest.mark.parametrize("heads", HEADS)
def test_parity(heads, num_splits):
    """Every head count (the 16-head block boundary, NemoChonk's 32) over
    every split count: 80 keys is whole and partial 16-key steps, and 16
    splits leave eleven of them empty for the merge to drop."""
    tokens, topk, rows = 5, 80, 128
    q = _q(tokens, heads)
    kv = _kv_cache(rows)
    indices = _indices(tokens, topk, rows)
    got = run_sparse_mqa_fp8(q, kv, indices, 0.0625, num_splits=num_splits)
    _check(*got, *sparse_mqa_fp8_ref(q, kv, indices, 0.0625))


@pytest.mark.parametrize("tokens", TOKENS)
def test_token_counts(tokens):
    """1 to 64 tokens across the grid's z axis (one block per token)."""
    heads, topk, rows, num_splits = 16, 512, 1024, 4
    q = _q(tokens, heads, seed=10)
    kv = _kv_cache(rows, seed=11)
    indices = _indices(tokens, topk, rows, seed=12)
    got = run_sparse_mqa_fp8(q, kv, indices, 0.0625, num_splits=num_splits)
    _check(*got, *sparse_mqa_fp8_ref(q, kv, indices, 0.0625))


@pytest.mark.parametrize("topk", TOPK)
def test_topk_counts(topk):
    """16 to 2048 keys: one 16-key step, partial steps and the ~2k decode
    window the sparse indexer hands the kernel."""
    tokens, heads, rows, num_splits = 3, 24, 4096, 8
    q = _q(tokens, heads, seed=20)
    kv = _kv_cache(rows, seed=21)
    indices = _indices(tokens, topk, rows, seed=22)
    got = run_sparse_mqa_fp8(q, kv, indices, 0.0625, num_splits=num_splits)
    _check(*got, *sparse_mqa_fp8_ref(q, kv, indices, 0.0625))


def test_invalid_indices():
    """-1 and out-of-range rows drop out per 16-key tile; a row whose
    selection is all invalid returns out 0 / -inf / +inf exactly, with the
    merge over all-empty splits too."""
    tokens, heads, topk, rows = 6, 7, 80, 128
    g = torch.Generator().manual_seed(30)
    indices = torch.randint(0, rows, (tokens, 1, topk), dtype=torch.int32, generator=g)
    indices[1, 0, ::3] = -1  # the indexer's padding hole
    indices[2, 0, 1::4] = rows + 5
    indices[3, 0, :] = -1  # an all-invalid row
    indices[4, 0, ::5] = -1
    indices[4, 0, 2::7] = rows  # the same row, out of range
    indices[5, 0, :] = rows + 1  # all out of range
    indices = indices.to(DEV)
    for num_splits in (1, 2, 16):
        q = _q(tokens, heads, seed=31)
        kv = _kv_cache(rows, seed=32)
        got = run_sparse_mqa_fp8(q, kv, indices, 0.0625, num_splits=num_splits)
        _check(*got, *sparse_mqa_fp8_ref(q, kv, indices, 0.0625))


def test_topk_length():
    """Per-token counts: a full window, a partial one, a zero one (out 0 /
    -inf / +inf) and one past topk (clamped); the tail past a count is
    -1 padded as the indexer leaves it."""
    tokens, heads, topk, rows = 4, 16, 64, 256
    q = _q(tokens, heads, seed=40)
    kv = _kv_cache(rows, seed=41)
    indices = _indices(tokens, topk, rows, seed=42)
    counts = torch.tensor([64, 17, 0, 999], dtype=torch.int32, device=DEV)
    for t, c in enumerate(counts.tolist()):
        indices[t, 0, min(c, topk) :] = -1
    for num_splits in (1, 4):
        got = run_sparse_mqa_fp8(
            q, kv, indices, 0.0625, topk_length=counts, num_splits=num_splits
        )
        _check(
            *got, *sparse_mqa_fp8_ref(q, kv, indices, 0.0625, topk_length=counts)
        )


def test_noncontiguous_outer_strides():
    """Padded outer strides on q / kv / indices / out run straight through
    the strides the kernel takes (innermost still unit)."""
    tokens, heads, topk, rows = 3, 24, 64, 128
    g = torch.Generator().manual_seed(50)
    q = torch.randn(tokens, heads, 512, dtype=torch.bfloat16, generator=g).to(DEV)[
        :, :, :256
    ]
    padded = torch.zeros(rows, 1, 1024, dtype=torch.uint8, device=DEV)
    padded[:, :, :ROW] = _kv_cache(rows, seed=51)
    kv = padded[:, :, :ROW]
    indices = torch.randint(
        0, rows, (tokens, 1, 2 * topk), dtype=torch.int32, generator=g
    ).to(DEV)[:, :, :topk]
    assert not q.is_contiguous() and not kv.is_contiguous()
    assert not indices.is_contiguous()
    for num_splits in (1, 8):
        out = torch.zeros(tokens, heads, 512, dtype=torch.bfloat16, device=DEV)[
            :, :, :256
        ]
        assert not out.is_contiguous()
        max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=DEV)
        lse = torch.empty_like(max_logits)
        ws_o = ws_ml = None
        if num_splits > 1:
            ws_o = torch.empty(
                (tokens, heads, num_splits, 256),
                dtype=torch.float32,
                device=DEV,
            )
            ws_ml = torch.empty(
                (tokens, heads, num_splits, 2), dtype=torch.float32, device=DEV
            )
        torch.ops.strix.sparse_mqa_fp8(
            out, max_logits, lse, q, kv, indices, None, 0.0625, num_splits, ws_o, ws_ml
        )
        _check(out, max_logits, lse, *sparse_mqa_fp8_ref(q, kv, indices, 0.0625))


@pytest.mark.parametrize("sm_scale", (2.0**-20, 2.0**10))
def test_extreme_scales(sm_scale):
    """A sm_scale that flattens the softmax to uniform and one that leaves
    all mass on the top key, both still base-e exact."""
    tokens, heads, topk, rows = 3, 16, 512, 256
    for num_splits in (1, 16):
        q = _q(tokens, heads, seed=60)
        kv = _kv_cache(rows, seed=61)
        indices = _indices(tokens, topk, rows, seed=62)
        got = run_sparse_mqa_fp8(q, kv, indices, sm_scale, num_splits=num_splits)
        _check(*got, *sparse_mqa_fp8_ref(q, kv, indices, sm_scale))


def test_zero_tokens():
    """tokens == 0 returns the empty outs untouched (the kernel never
    launches), with or without the split workspaces."""
    heads, topk, rows = 16, 64, 32
    q = _q(0, heads)
    kv = _kv_cache(rows, seed=70)
    indices = _indices(0, topk, rows, seed=71)
    for num_splits in (1, 4):
        out, max_logits, lse = run_sparse_mqa_fp8(
            q, kv, indices, 0.0625, num_splits=num_splits
        )
        assert out.shape == (0, heads, 256) and out.dtype == torch.bfloat16
        assert max_logits.shape == (0, heads) and lse.shape == (0, heads)


@pytest.mark.parametrize("num_splits", (1, 8))
def test_cuda_graph_capture_and_replay(num_splits):
    """Fixed launches, no allocation inside: capture replays follow in-place
    updates of every input buffer, merge included."""
    tokens, heads, topk, rows = 5, 16, 512, 128
    q = _q(tokens, heads, seed=80)
    kv = _kv_cache(rows, seed=81)
    indices = _indices(tokens, topk, rows, seed=82)
    out = torch.empty_like(q)
    max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=DEV)
    lse = torch.empty_like(max_logits)
    ws_o = ws_ml = None
    if num_splits > 1:
        ws_o = torch.empty(
            (tokens, heads, num_splits, 256), dtype=torch.float32, device=DEV
        )
        ws_ml = torch.empty(
            (tokens, heads, num_splits, 2), dtype=torch.float32, device=DEV
        )
    torch.ops.strix.sparse_mqa_fp8(
        out, max_logits, lse, q, kv, indices, None, 0.0625, num_splits, ws_o, ws_ml
    )
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.strix.sparse_mqa_fp8(
            out, max_logits, lse, q, kv, indices, None, 0.0625, num_splits, ws_o, ws_ml
        )

    for shift in (1, 2):
        q.copy_(_q(tokens, heads, seed=80 + shift))
        kv.copy_(_kv_cache(rows, seed=81 + shift))
        indices.copy_(_indices(tokens, topk, rows, seed=82 + shift))
        graph.replay()
        torch.cuda.synchronize()
        _check(out, max_logits, lse, *sparse_mqa_fp8_ref(q, kv, indices, 0.0625))
