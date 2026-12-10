# SPDX-License-Identifier: GPL-3.0-only
"""strix.attn_prefill on the batches between verify and prefill
(strix_vllm/attn.py STRIX_ATTN_MID): 17-63 causal queries per sequence (a
short turn on a cached prefix, a prompt's last chunk, a chunk next to decode
sequences) and non-causal draft blocks of more than 16 queries, unsplit and
split-KV, the packed and the per-head split launches, int8 and bf16 KV, at
every built (head dim, GQA), against the dense reference on the served layout
with planted keys (test_attn_prefill.served).

Then the launches route() picks for those batches in each STRIX_ATTN_MID mode,
called the way StrixTritonAttentionImpl.forward calls them.

    bench/container/run.sh python -m pytest tests/test_attn_mid.py -q
"""

import pytest
from strix_vllm import attn
from test_attn_prefill import DEV, PREFILL_GEOMETRIES, assert_matches, expected, prefill, served


@pytest.fixture(autouse=True)
def needs_gfx1151():
    if DEV == "cpu":
        pytest.skip("needs gfx1151")


# One sequence in the band; several; one band chunk next to decode
# sequences (the mixed batch of chunked prefill); tiles that end mid-way.
Q_LENS = [[17], [33], [63], [40, 17, 63], [24, 1, 1, 1, 1, 1], [1, 1, 47, 1], [20, 20, 20, 20]]
CTX = [2111, 77, 1300, 20, 4096, 513]


@pytest.mark.parametrize("hq,hkv,hd", PREFILL_GEOMETRIES)
@pytest.mark.parametrize("q_lens", Q_LENS)
@pytest.mark.parametrize("window", [-1, 1003])
@pytest.mark.parametrize("int8", [False, True])
def test_band_causal(hq, hkv, hd, q_lens, window, int8):
    c = served(q_lens, CTX[: len(q_lens)], hq, hkv, hd, 64, int8, window)
    ref = expected(c)
    for splits in (1, 3, 7, 20, 40):
        assert_matches(prefill(c, splits), ref)


# Non-causal draft blocks of more than 16 queries (two or more 16-query tiles
# per sequence); every query sees every key of its sequence.
@pytest.mark.parametrize("hq,hkv,hd", PREFILL_GEOMETRIES)
@pytest.mark.parametrize("q_lens", [[17], [32, 17, 24], [33, 1, 63]])
@pytest.mark.parametrize("ctx_lens", [[2111, 77, 1300], [3, 0, 15]])
@pytest.mark.parametrize("window", [-1, 2047])
@pytest.mark.parametrize("int8", [False, True])
def test_band_non_causal(hq, hkv, hd, q_lens, ctx_lens, window, int8):
    c = served(q_lens, ctx_lens[: len(q_lens)], hq, hkv, hd, 64, int8, window)
    ref = expected(c, ahead=1 << 20)
    c.window = attn.non_causal_window(window)
    for splits in (1, 3, 7):
        assert_matches(prefill(c, splits), ref)


# Pages that end inside a 16- or 32-key step and a hybrid model's page.
@pytest.mark.parametrize("hq,hkv,hd", [(12, 2, 256), (16, 2, 512), (8, 2, 64)])
@pytest.mark.parametrize("page", [24, 1056])
@pytest.mark.parametrize("int8", [False, True])
def test_band_pages(hq, hkv, hd, page, int8):
    c = served([31, 1, 50], [4000, 300, 1090], hq, hkv, hd, page, int8)
    ref = expected(c)
    for splits in (1, 5, 30):
        assert_matches(prefill(c, splits), ref)


# The launch route() picks in each mode, as forward() calls it.
@pytest.mark.parametrize("mode", ["prefill", "split"])
@pytest.mark.parametrize("hq,hkv,hd", PREFILL_GEOMETRIES)
@pytest.mark.parametrize("int8", [False, True])
def test_routed_band(monkeypatch, mode, hq, hkv, hd, int8):
    monkeypatch.setattr(attn, "MID_MODE", mode)
    q_lens, ctx = [40, 1, 1, 17], [3000, 800, 9, 140]
    c = served(q_lens, ctx, hq, hkv, hd, 64, int8)
    kernels = attn.layer_kernels(hd, hq // hkv, sinks=False, window=False)
    kernel, splits = attn.route(kernels, max(q_lens), len(q_lens), "int8" if int8 else "bf16",
                                max(q + x for q, x in zip(q_lens, ctx)), -1, hkv)
    if kernel == "triton":
        pytest.skip(f"{mode}: no strix launch for head {hd} GQA {hq // hkv} on this KV")
    assert kernel == "prefill"
    assert_matches(prefill(c, splits), expected(c))
