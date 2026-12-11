# SPDX-License-Identifier: GPL-3.0-only
"""strix.attn_rows: decode and causal verify (1-8 queries per sequence) on an
int8_per_token_head cache, every (row, head) pair of a KV head in one block.
Against the dense reference on the served layout with planted keys
(test_attn_prefill.served): uniform and ragged query counts, split-KV grids
with and without split_keys, pages that end inside a step, and one CUDA graph
replayed over shorter and longer sequences.
"""

import pytest
import strix
import torch
from test_attn_prefill import DEV, assert_matches, expected, mismatch, served
from test_attn_verify_fill import poison_allocator


@pytest.fixture(autouse=True)
def needs_gfx1151():
    if DEV == "cpu":
        pytest.skip("needs gfx1151")


# (query heads, KV heads, head dim): the built (head dim, GQA) pairs on two KV
# heads and at the served head counts (27B, gemma-4-31B, gemma-4-26B).
GEOMETRIES = [(12, 2, 256), (24, 4, 256), (16, 2, 256), (32, 2, 128), (16, 2, 512), (32, 4, 512)]


def rows(c, max_rows, splits, split_keys=0, poison=True):
    if poison:
        poison_allocator(c, splits)
    out = torch.full_like(c.q, float("nan"))
    got = strix.attn_rows(
        out, c.q, c.kc, c.vc, c.ks, c.vs, c.cu, c.seq_lens, c.table, c.scale,
        max_rows, splits, split_keys, c.window,
    )  # fmt: skip
    assert got.data_ptr() == out.data_ptr()
    return out


# Uniform batches of every row count of each tile configuration and a ragged
# one (sequences of one query next to sequences of eight). Contexts end
# mid-step and mid-page; one is shorter than a 256-key segment.
Q_LENS = [[1] * 3, [2] * 3, [3] * 3, [4] * 3, [5] * 3, [6] * 3, [8] * 3, [1, 8, 3]]
CTX = [2111, 77, 1300]
SPLITS = ((1, 0), (5, 0), (40, 0), (40, 256), (13, 700), (40, 1 << 20))


@pytest.mark.parametrize("hq,hkv,hd", GEOMETRIES)
@pytest.mark.parametrize("q_lens", Q_LENS)
def test_rows_match_reference(hq, hkv, hd, q_lens):
    c = served(q_lens, CTX, hq, hkv, hd, 64, int8=True)
    ref = expected(c)
    for splits, split_keys in SPLITS:
        got = rows(c, max(q_lens), splits, split_keys)
        problem = mismatch(got, ref)
        assert problem is None, (splits, split_keys, problem)


# Pages whose edges fall inside a 16- or 32-key step (24) and a hybrid model's
# page (1223); contexts on and next to multiples of split_keys.
@pytest.mark.parametrize("hq,hkv,hd", [(12, 2, 256), (16, 2, 512)])
@pytest.mark.parametrize("page", [24, 1223])
@pytest.mark.parametrize("queries", [1, 4, 8])
def test_rows_segment_edges(hq, hkv, hd, page, queries):
    ctx = [4096 - queries, 4097 - queries, 3839, 255]
    c = served([queries] * 4, ctx, hq, hkv, hd, page, int8=True)
    ref = expected(c)
    for splits, split_keys in ((40, 256), (16, 256), (40, 4096), (7, 1000)):
        got = rows(c, queries, splits, split_keys)
        problem = mismatch(got, ref)
        assert problem is None, (splits, split_keys, problem)


# As served: captured at the deepest context, replayed after the sequence got
# shorter and longer again.
@pytest.mark.parametrize("hq,hkv,hd", [(24, 4, 256), (16, 2, 256), (32, 2, 128), (32, 4, 512)])
@pytest.mark.parametrize("queries", [1, 4, 8])
def test_rows_graph_replay(hq, hkv, hd, queries):
    c = served([queries], [9000], hq, hkv, hd, 64, int8=True)
    out = torch.full_like(c.q, float("nan"))

    def run():
        strix.attn_rows(
            out, c.q, c.kc, c.vc, c.ks, c.vs, c.cu, c.seq_lens, c.table, c.scale,
            queries, 10, 256, -1,
        )  # fmt: skip

    run()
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


def test_rows_rejects_unbuilt():
    c = served([1], [100], 16, 2, 128, 64, int8=True)
    with pytest.raises(RuntimeError, match="not built"):
        rows(c, 1, 1, poison=False)
