# SPDX-License-Identifier: GPL-3.0-only
"""Verify launches sized by strix_vllm.attn.verify_fill: a split-KV grid of up
to 64 segments of which each tile uses one per `split_keys` of its keys (the
rest leave empty partials the reduce skips), and the packed tiles of fewer row
tiles per block (`pack_tiles`). Against the dense reference, on the served
cache layout with planted keys (test_attn_prefill.served), bf16 and
int8_per_token_head KV, 1-16 queries per sequence.
"""

import pytest
import strix
import torch
from strix_vllm import attn
from test_attn_prefill import DEV, assert_matches, expected, mismatch, served


@pytest.fixture(autouse=True)
def needs_gfx1151():
    if DEV == "cpu":
        pytest.skip("needs gfx1151")


# (query heads, KV heads, head dim): every geometry with packed verify tiles,
# on two KV heads, and the served head counts of the 27B and gemma-4-31B.
GEOMETRIES = [
    (12, 2, 256),  # 27B: GQA 6
    (16, 2, 256),  # 35B: GQA 8
    (16, 2, 512),  # gemma-4 full layers: GQA 8
    (32, 2, 128),  # Muse-Glimmer: GQA 16
    (16, 2, 128),  # Flint: GQA 8
    (8, 2, 64),  # LFM2.5: GQA 4
    (24, 4, 256),
    (32, 4, 512),
]


# The smaller packed tiles attn_prefill_bf16.hip builds besides the default.
BUILT_TILES = {(256, 6): (2,), (256, 8): (2,), (512, 8): (2,), (128, 16): (4, 8)}


def tiles_of(hq, hkv, hd):
    """0 (the default) and every smaller packed tile built for the geometry."""
    return [0, *BUILT_TILES.get((hd, hq // hkv), ())]


def poison_allocator(c, splits):
    """Leaves NaN in the memory the op's split-KV partials get next, so a
    partial that is read without being written shows."""
    rows = c.q.size(0) * c.q.size(1) * splits * (c.q.size(2) + 2)
    junk = torch.full((2 * rows,), float("nan"), device=DEV)
    del junk


def verify(c, splits, split_keys=0, pack_tiles=0, poison=True):
    if poison:
        poison_allocator(c, splits)
    out = torch.full_like(c.q, float("nan"))
    strix.attn_prefill(
        out, c.q, c.kc, c.vc, c.cu, c.seq_lens, c.table, c.scale, splits, c.window,
        c.ks, c.vs, None, split_keys=split_keys, pack_tiles=pack_tiles,
    )  # fmt: skip
    return out


# Uniform verify batches of 1-16 queries (the packed launch up to 12, the
# unpacked one past it) and a ragged one. Contexts end mid-step and mid-page,
# one is shorter than a segment of 256 keys, one gives 2111 / 64 = 32.98.
Q_LENS = [[1] * 3, [2] * 3, [3] * 3, [4] * 3, [5] * 3, [8] * 3, [12] * 3, [13] * 3, [16] * 3,
          [3, 8, 16]]  # fmt: skip
CTX = [2111, 77, 1300]


@pytest.mark.parametrize("hq,hkv,hd", GEOMETRIES)
@pytest.mark.parametrize("q_lens", Q_LENS)
@pytest.mark.parametrize("int8", [False, True])
def test_fill_matches_reference(hq, hkv, hd, q_lens, int8):
    c = served(q_lens, CTX, hq, hkv, hd, 64, int8)
    ref = expected(c)
    for tiles in tiles_of(hq, hkv, hd):
        for splits, split_keys in ((5, 0), (64, 0), (64, 64), (64, 256), (13, 700), (64, 1 << 20)):
            got = verify(c, splits, split_keys, tiles)
            problem = mismatch(got, ref)
            assert problem is None, (tiles, splits, split_keys, problem)


# Pages whose edges fall inside a 16-key step (24) and a large hybrid page
# (1223), and contexts on and next to multiples of split_keys, so a tile's
# segment count and segment edges move by one between sequences.
@pytest.mark.parametrize("hq,hkv,hd", [(12, 2, 256), (16, 2, 512), (32, 2, 128)])
@pytest.mark.parametrize("page", [24, 1223])
@pytest.mark.parametrize("int8", [False, True])
def test_fill_segment_edges(hq, hkv, hd, page, int8):
    ctx = [4096 - 8, 4096 - 7, 3839, 255]  # keys = ctx + 8: 4096, 4097, 3847, 263
    c = served([8] * 4, ctx, hq, hkv, hd, page, int8)
    ref = expected(c)
    for tiles in tiles_of(hq, hkv, hd):
        for splits, split_keys in ((64, 256), (16, 256), (64, 4096), (7, 1000)):
            got = verify(c, splits, split_keys, tiles)
            problem = mismatch(got, ref)
            assert problem is None, (tiles, splits, split_keys, problem)


# One graph for every depth, as served: captured at the deepest context, then
# replayed after the sequence got shorter and longer again, with the launch
# VERIFY_TABLE gives one sequence of these models (27B, gemma-4-31B, Muse).
@pytest.mark.parametrize("hq,hkv,hd", [(24, 4, 256), (32, 4, 512), (32, 2, 128)])
@pytest.mark.parametrize("queries", [3, 4, 8, 16])
@pytest.mark.parametrize("int8", [False, True])
def test_fill_graph_replay(hq, hkv, hd, queries, int8, monkeypatch):
    # strix.attn_rows takes some of these int8 batches (gemma head 512 at 1-8
    # queries, GQA 6 at 2-5); with it off they reach the verify launch tested
    # here.
    monkeypatch.setenv("STRIX_DISABLE", "attn_rows")
    c = served([queries], [9000], hq, hkv, hd, 64, int8)
    kernels = attn.layer_kernels(hd, hq // hkv, sinks=False, window=False)
    kv = "int8" if int8 else "bf16"
    kernel, splits = attn.route(kernels, queries, 1, kv, 131072, -1, hkv)
    assert kernel == "verify"
    args = attn.verify_args(kernels, kernel, kv, queries, 1, hkv, -1)
    if not args:
        args = {"split_keys": 256}  # a case the table leaves on the route
        splits = 40
    out = torch.full_like(c.q, float("nan"))

    def run():
        strix.attn_prefill(
            out, c.q, c.kc, c.vc, c.cu, c.seq_lens, c.table, c.scale, splits, -1,
            c.ks, c.vs, None, **args,
        )  # fmt: skip

    run()  # warm up outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    full = c.seq_lens.clone()
    for lens in (full, torch.tensor([300]), torch.tensor([20]), torch.tensor([5000]), full):
        c.seq_lens.copy_(lens.to(c.seq_lens))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert_matches(out, expected(c))


def test_unbuilt_tiles_refused():
    c = served([4] * 2, [500, 300], 12, 2, 256, 64, False, planted=False)
    with pytest.raises(RuntimeError, match="no packed tile"):
        verify(c, 8, 0, 5)
    # pack_tiles packs a launch of 13-16 queries per sequence too.
    c = served([16] * 2, [500, 300], 12, 2, 256, 64, False, planted=False)
    with pytest.raises(RuntimeError, match="no packed tile"):
        verify(c, 8, 0, 5)
    for tiles in (2, 3):
        assert_matches(verify(c, 8, 256, tiles), expected(c))
