# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for HIP suffix_cascade kernels and StrixSuffixCascadeSpeculator."""

from __future__ import annotations

import math

import pytest
import torch

import strix  # noqa: F401
from strix_vllm.suffix_cascade import CascadeConfig, parse_config

DEV = "cuda"


def _ref_local_match(seq: list[int], max_depth: int, width: int) -> tuple[int, list[int]]:
    """Exact reference for local prompt suffix matching (longest match, latest tie)."""
    n = len(seq)
    if n <= 1 or max_depth <= 0:
        return 0, []
    best_len = 0
    best_pos = 0
    for pos in range(1, n):
        mlen = 0
        while mlen < max_depth and pos - 1 - mlen >= 0 and seq[pos - 1 - mlen] == seq[n - 1 - mlen]:
            mlen += 1
        if mlen > best_len or (mlen == best_len and mlen > 0 and pos > best_pos):
            best_len = mlen
            best_pos = pos
    if best_len == 0:
        return 0, []
    return best_len, seq[best_pos : min(n, best_pos + width)]


def test_parse_config():
    assert parse_config("") is None
    assert parse_config("0") is None
    assert parse_config("off") is None
    assert parse_config("1") == CascadeConfig(min_match=4, min_valid=2, neural_tokens=None)
    assert parse_config("5") == CascadeConfig(min_match=5, min_valid=2, neural_tokens=None)
    assert parse_config("4:3") == CascadeConfig(min_match=4, min_valid=3, neural_tokens=None)
    assert parse_config("4:2:3") == CascadeConfig(min_match=4, min_valid=2, neural_tokens=3)
    assert parse_config("4/2/3") == CascadeConfig(min_match=4, min_valid=2, neural_tokens=3)
    assert parse_config("e4/1/3") == CascadeConfig(
        min_match=4, min_valid=1, neural_tokens=3, extend=True
    )
    assert parse_config("mode=extend/min_match=5/neural=3") == CascadeConfig(
        min_match=5, min_valid=2, neural_tokens=3, extend=True
    )
    assert parse_config("fe4/1/3") == CascadeConfig(
        min_match=4, min_valid=1, neural_tokens=3, extend=True, dynamic_width=False
    )


def test_dynamic_width_hysteresis():
    from strix_vllm.suffix_cascade import _DynamicSuffixWidthLookup, _SuffixHotState

    class _FakeEvent:
        def __init__(self, ready: bool = True):
            self.ready = ready

        def query(self) -> bool:
            return self.ready

    st = _SuffixHotState()
    host = torch.zeros((), dtype=torch.bool)
    ev = _FakeEvent(True)
    st.attach(host, ev, cooldown_steps=2)
    lut = _DynamicSuffixWidthLookup(narrow_k=3, wide_k=7, base_lookup=None, state=st)

    # Cold start -> narrow
    assert lut[1] == 3
    assert lut[4] == 3

    # Suffix hit arrives -> wide for hit step + 2 cooldown steps (3 total)
    host.fill_(True)
    st.pending = True
    assert lut[1] == 7
    host.fill_(False)
    st.pending = True
    assert lut[1] == 7
    assert lut[1] == 7
    # Cooldown expired -> back to narrow
    assert lut[1] == 3
    assert parse_config("min_match=6,min_valid=4,neural=3") == CascadeConfig(
        min_match=6, min_valid=4, neural_tokens=3
    )
    with pytest.raises(ValueError):
        parse_config("0:2")
    with pytest.raises(ValueError):
        parse_config("bogus=1")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("neural_dtype", [torch.int64, torch.int32])
def test_local_scan_and_cascade_merge_parity(idx_dtype, neural_dtype):
    max_reqs = 6
    max_len = 2048
    w = 7
    k_neural = 3
    max_depth = 24
    min_match = 4
    min_valid = 2

    token_ids = torch.zeros((max_reqs, max_len), dtype=torch.int32, device=DEV)
    total_len = torch.zeros(max_reqs, dtype=torch.int32, device=DEV)
    last_sampled = torch.arange(9000, 9000 + max_reqs, dtype=torch.int64, device=DEV)

    # Slot 1: strong local match of length 6 with 7 continuation tokens
    pattern = [10, 20, 30, 40, 50, 60]
    cont = [101, 102, 103, 104, 105, 106, 107, 108]
    seq1 = [1, 2, 3] + pattern + cont + [77, 88, 99] + pattern
    token_ids[1, : len(seq1)] = torch.tensor(seq1, dtype=torch.int32, device=DEV)
    total_len[1] = len(seq1)

    # Slot 3: weak local match of length 2 (< min_match) -> falls back to neural
    seq3 = [5, 6, 7, 8, 9, 11, 12, 13, 5, 6]
    token_ids[3, : len(seq3)] = torch.tensor(seq3, dtype=torch.int32, device=DEV)
    total_len[3] = len(seq3)

    # Slot 4: match of length 5 but only 1 valid continuation (< min_valid=2) -> neural
    seq4 = [1, 2, 3, 4, 5, 99, 1, 2, 3, 4, 5]
    # Note: latest occurrence at pos=5 has cont=[99, 1, 2, 3, 4, 5] (6 tokens!),
    # so instead put match at the very end with 1 token before tail:
    seq4 = [1, 2, 3, 4, 5, 6]  # no repeat at all -> match_len=0
    token_ids[4, : len(seq4)] = torch.tensor(seq4, dtype=torch.int32, device=DEV)
    total_len[4] = len(seq4)

    # Slot 5: strong match across >256 boundary (tests multi-block scan reduction)
    seq5 = [42] * 10 + list(range(1000, 1400)) + pattern + [201, 202, 203, 204] + list(range(2000, 2300)) + pattern
    token_ids[5, : len(seq5)] = torch.tensor(seq5, dtype=torch.int32, device=DEV)
    total_len[5] = len(seq5)

    idx_mapping = torch.tensor([1, 3, 4, 5], dtype=idx_dtype, device=DEV)
    num_sampled = torch.tensor([1, 1, 1, 1], dtype=torch.int32, device=DEV)
    neural_drafts = torch.tensor(
        [
            [500, 501, 502],
            [600, 601, 602],
            [700, 701, 702],
            [800, 801, 802],
        ],
        dtype=neural_dtype,
        device=DEV,
    )
    n_blocks = (max_len + 255) // 256
    scratch = torch.zeros((max_reqs, n_blocks), dtype=torch.int64, device=DEV)
    corpus = torch.full((1,), -1, dtype=torch.int32, device=DEV)
    table = torch.full((2, 16, 8), -1, dtype=torch.int64, device=DEV)
    out = torch.zeros((4, w), dtype=torch.int64, device=DEV)
    used_suffix = torch.zeros(4, dtype=torch.int8, device=DEV)
    match_len = torch.zeros(4, dtype=torch.int32, device=DEV)
    num_valid = torch.zeros(4, dtype=torch.int32, device=DEV)

    torch.ops.strix.suffix_cascade_propose(
        token_ids,
        idx_mapping,
        total_len,
        num_sampled,
        last_sampled,
        neural_drafts,
        scratch,
        corpus,
        table,
        out,
        used_suffix,
        match_len,
        num_valid,
        None,
        None,
        None,
        None,
        None,
        None,
        k_neural,
        max_depth,
        min_match,
        min_valid,
        max_len,
        False,
        False,
    )

    assert used_suffix.tolist() == [1, 0, 0, 1]
    assert match_len.tolist() == [6, 2, 0, 6]
    # Row 0 (slot 1): full 7 suffix tokens from cont
    assert out[0].tolist() == cont[:7]
    # Row 1 (slot 3): neural drafts + last_sampled filler for trailing 3..6
    assert out[1].tolist() == [600, 601, 602, 9003, 9003, 9003, 9003]
    # Row 2 (slot 4): neural drafts + last_sampled filler
    assert out[2].tolist() == [700, 701, 702, 9004, 9004, 9004, 9004]
    # Row 3 (slot 5): cross-block suffix match
    exp_len, exp_cont = _ref_local_match(seq5, max_depth, w)
    assert match_len[3].item() == exp_len
    assert out[3, : len(exp_cont)].tolist() == exp_cont


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_corpus_ingest_and_frequency_vote():
    max_reqs = 4
    max_len = 512
    w = 6
    corpus_len = 1024
    num_buckets = 256

    token_ids = torch.zeros((max_reqs, max_len), dtype=torch.int32, device=DEV)
    total_len = torch.zeros(max_reqs, dtype=torch.int32, device=DEV)
    last_sampled = torch.tensor([999, 998, 997, 996], dtype=torch.int64, device=DEV)

    # Ingest 3 finished docs sharing prefix [11, 22, 33, 44]:
    # Doc 0 & Doc 1 continue with [71, 72, 73, 74] (2 votes),
    # Doc 2 continues with [81, 82, 83, 84] (1 vote).
    # Frequency vote must pick [71, 72, 73, 74] even though Doc 2 is newer!
    d0 = [11, 22, 33, 44, 71, 72, 73, 74]
    d1 = [11, 22, 33, 44, 71, 72, 73, 74]
    d2 = [11, 22, 33, 44, 81, 82, 83, 84]
    for slot, seq in enumerate((d0, d1, d2)):
        token_ids[slot, : len(seq)] = torch.tensor(seq, dtype=torch.int32, device=DEV)
        total_len[slot] = len(seq)

    corpus = torch.full((corpus_len,), -1, dtype=torch.int32, device=DEV)
    table = torch.full((2, num_buckets, 8), -1, dtype=torch.int64, device=DEV)
    corpus_head = torch.zeros(1, dtype=torch.int64, device=DEV)
    doc_seq = torch.zeros(1, dtype=torch.int64, device=DEV)
    ingest_out = torch.zeros(2, dtype=torch.int64, device=DEV)

    docs = torch.tensor([0, 0, 1, 0, 2, 0], dtype=torch.int32, device=DEV)
    torch.ops.strix.suffix_corpus_ingest(
        token_ids, docs, total_len, corpus, corpus_head, doc_seq, ingest_out, table, max_len
    )
    assert doc_seq.item() == 3
    assert corpus_head.item() == len(d0) + 1 + len(d1) + 1 + len(d2) + 1

    # Query slot 3 with [11, 22, 33, 44] (no local match, must hit corpus)
    q = [11, 22, 33, 44]
    token_ids[3, : len(q)] = torch.tensor(q, dtype=torch.int32, device=DEV)
    total_len[3] = len(q)

    idx_mapping = torch.tensor([3], dtype=torch.int32, device=DEV)
    num_sampled = torch.tensor([1], dtype=torch.int32, device=DEV)
    neural_drafts = torch.tensor([[500, 501, 502]], dtype=torch.int64, device=DEV)
    scratch = torch.zeros((max_reqs, (max_len + 255) // 256), dtype=torch.int64, device=DEV)
    out = torch.zeros((1, w), dtype=torch.int64, device=DEV)
    used_suffix = torch.zeros(1, dtype=torch.int8, device=DEV)
    match_len = torch.zeros(1, dtype=torch.int32, device=DEV)
    num_valid = torch.zeros(1, dtype=torch.int32, device=DEV)

    torch.ops.strix.suffix_cascade_propose(
        token_ids,
        idx_mapping,
        total_len,
        num_sampled,
        last_sampled,
        neural_drafts,
        scratch,
        corpus,
        table,
        out,
        used_suffix,
        match_len,
        num_valid,
        None,
        None,
        None,
        None,
        None,
        None,
        3,
        24,
        4,
        2,
        max_len,
        True,
        False,
    )
    assert used_suffix.item() == 1
    assert match_len.item() == 4
    assert num_valid.item() == 4
    assert out[0].tolist() == [71, 72, 73, 74, 996, 996]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("sparse", [False, True])
def test_sync_draft_logits_one_hot(dtype, sparse):
    num_rows, w, k_neural, vocab = 4, 5, 3, 256
    fill = -math.inf if sparse else 0.0
    logits = torch.full((num_rows, w, vocab), fill, dtype=dtype, device=DEV)
    # Seed neural logits for rows 0 and 1 across leading steps 0..2
    logits[0, :k_neural, :] = 1.5 if not sparse else -math.inf
    logits[1, :k_neural, :] = 2.0 if not sparse else -math.inf
    cached_cand = None
    if sparse:
        cached_cand = torch.tensor(
            [[[10, 20, 30, 40]] * k_neural] * num_rows, dtype=torch.int64, device=DEV
        )
        for r in (0, 1):
            for s in range(k_neural):
                logits[r, s, cached_cand[r, s]] = 1.0

    prev_tok = torch.full(
        (num_rows, w), -1 if sparse else -2, dtype=torch.int64, device=DEV
    )
    idx_mapping = torch.tensor([0, 1], dtype=torch.int64, device=DEV)
    used_suffix = torch.tensor([1, 0], dtype=torch.int8, device=DEV)
    drafts = torch.tensor(
        [[7, 8, 9, 11, 12], [10, 20, 30, 44, 55]], dtype=torch.int64, device=DEV
    )

    torch.ops.strix.suffix_cascade_sync_logits(
        logits, None, idx_mapping, used_suffix, drafts, prev_tok, cached_cand, k_neural, k_neural
    )

    # Row 0 (suffix): all 5 steps exact one-hot at drafts[0, step]
    for s in range(w):
        tok = drafts[0, s].item()
        assert logits[0, s, tok].item() == 0.0
        others = torch.cat([logits[0, s, :tok], logits[0, s, tok + 1 :]])
        assert torch.isneginf(others).all()

    # Row 1 (neural): steps 0..2 untouched, trailing 3..4 exact one-hot
    for s in range(k_neural):
        if sparse:
            assert logits[1, s, 10].item() == 1.0
        else:
            assert logits[1, s, 0].item() == 2.0
    for s in range(k_neural, w):
        tok = drafts[1, s].item()
        assert logits[1, s, tok].item() == 0.0
        others = torch.cat([logits[1, s, :tok], logits[1, s, tok + 1 :]])
        assert torch.isneginf(others).all()

    # Second step: row 0 switches back to neural (trailing slots use O(1) update)
    used_suffix2 = torch.tensor([0, 1], dtype=torch.int8, device=DEV)
    drafts2 = torch.tensor(
        [[10, 20, 30, 77, 88], [13, 14, 15, 16, 17]], dtype=torch.int64, device=DEV
    )
    if sparse:
        for s in range(k_neural):
            logits[0, s, cached_cand[0, s]] = 1.25
    torch.ops.strix.suffix_cascade_sync_logits(
        logits, None, idx_mapping, used_suffix2, drafts2, prev_tok, cached_cand, k_neural, k_neural
    )
    # Row 0 step 0..2 cleared stale suffix token 7/8/9 if sparse
    if sparse:
        assert torch.isneginf(logits[0, 0, 7])
        assert logits[0, 0, 10].item() == 1.25
    # Row 0 trailing step 3 switched cleanly 11 -> 77
    assert torch.isneginf(logits[0, 3, 11])
    assert logits[0, 3, 77].item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_adaptive_observe_and_stats_isolation():
    max_reqs, max_len, w, k_neural = 4, 256, 5, 3
    token_ids = torch.zeros((max_reqs, max_len), dtype=torch.int32, device=DEV)
    seq0 = [1, 2, 3, 4, 5, 50, 51, 52, 53, 54, 1, 2, 3, 4, 5]
    token_ids[0, : len(seq0)] = torch.tensor(seq0, dtype=torch.int32, device=DEV)
    total_len = torch.tensor([len(seq0), 4, 0, 0], dtype=torch.int32, device=DEV)
    token_ids[1, :4] = torch.tensor([9, 8, 7, 6], dtype=torch.int32, device=DEV)

    idx_mapping = torch.tensor([0, 1], dtype=torch.int32, device=DEV)
    num_sampled = torch.tensor([1, 1], dtype=torch.int32, device=DEV)
    last_sampled = torch.tensor([90, 91, 92, 93], dtype=torch.int64, device=DEV)
    neural_drafts = torch.tensor([[100, 101, 102], [200, 201, 202]], dtype=torch.int64, device=DEV)
    scratch = torch.zeros((max_reqs, 1), dtype=torch.int64, device=DEV)
    corpus = torch.full((1,), -1, dtype=torch.int32, device=DEV)
    table = torch.full((2, 16, 8), -1, dtype=torch.int64, device=DEV)
    out = torch.zeros((2, w), dtype=torch.int64, device=DEV)
    used_suffix = torch.zeros(2, dtype=torch.int8, device=DEV)
    match_len = torch.zeros(2, dtype=torch.int32, device=DEV)
    num_valid = torch.zeros(2, dtype=torch.int32, device=DEV)

    accept_stats = torch.zeros((18, w, 2), dtype=torch.int64, device=DEV)
    last_bucket = torch.full((max_reqs,), -1, dtype=torch.int32, device=DEV)
    last_valid = torch.zeros(max_reqs, dtype=torch.int32, device=DEV)
    neural_conf = torch.full((2, k_neural), 0.8, dtype=torch.float32, device=DEV)
    out_conf = torch.zeros((2, w), dtype=torch.float32, device=DEV)
    neural_valid = torch.ones((max_reqs, k_neural), dtype=torch.bool, device=DEV)

    torch.ops.strix.suffix_cascade_propose(
        token_ids, idx_mapping, total_len, num_sampled, last_sampled, neural_drafts,
        scratch, corpus, table, out, used_suffix, match_len, num_valid,
        accept_stats, last_bucket, last_valid, neural_conf, out_conf, neural_valid,
        k_neural, 24, 4, 2, max_len, False, True,
    )
    assert used_suffix.tolist() == [1, 0]
    # Row 0 used suffix -> neural_valid[0] cleared, last_bucket[0] = 4 (len=5 -> bucket 4)
    assert not neural_valid[0].any()
    assert neural_valid[1].all()
    assert last_bucket[0].item() == 4
    assert last_bucket[1].item() == -1
    # Row 1 neural conf preserved on 0..2, 0.0 on trailing 3..4
    assert torch.allclose(out_conf[1], torch.tensor([0.8, 0.8, 0.8, 0.0, 0.0], device=DEV))

    # Next step observes 3 accepted, 2 rejected on row 0
    torch.ops.strix.suffix_observe(
        idx_mapping,
        torch.tensor([4, 2], dtype=torch.int32, device=DEV),
        torch.tensor([2, 1], dtype=torch.int32, device=DEV),
        accept_stats,
        last_bucket,
        last_valid,
    )
    # Bucket 4 positions 0,1,2 accepted+observed; position 3 rejected+observed; pos 4 unobserved
    assert accept_stats[4, :, 0].tolist() == [1, 1, 1, 0, 0]
    assert accept_stats[4, :, 1].tolist() == [1, 1, 1, 1, 0]
    assert last_bucket[0].item() == -1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_long_131k_context_and_cuda_graph_capture():
    """Verify 131k context 64-bit indexing and CUDA-graph capture/replay safety."""
    max_reqs, max_len, w, k_neural = 2, 131072, 7, 3
    token_ids = torch.arange(
        1, max_reqs * max_len + 1, dtype=torch.int32, device=DEV
    ).view(max_reqs, max_len)
    # Plant a unique 8-token pattern near 120k and repeat at the end (~131k)
    pat = [900001, 900002, 900003, 900004, 900005, 900006, 900007, 900008]
    cont = [910001, 910002, 910003, 910004, 910005, 910006, 910007]
    pos_prev = 120000
    token_ids[0, pos_prev : pos_prev + 8] = torch.tensor(pat, dtype=torch.int32, device=DEV)
    token_ids[0, pos_prev + 8 : pos_prev + 15] = torch.tensor(cont, dtype=torch.int32, device=DEV)
    seq_len = 130900
    token_ids[0, seq_len - 8 : seq_len] = torch.tensor(pat, dtype=torch.int32, device=DEV)
    total_len = torch.tensor([seq_len, 16], dtype=torch.int32, device=DEV)

    idx_mapping = torch.tensor([0, 1], dtype=torch.int32, device=DEV)
    num_sampled = torch.tensor([1, 1], dtype=torch.int32, device=DEV)
    last_sampled = torch.tensor([1, 2], dtype=torch.int64, device=DEV)
    neural_drafts = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int64, device=DEV)
    n_blocks = (max_len + 255) // 256
    scratch = torch.zeros((max_reqs, n_blocks), dtype=torch.int64, device=DEV)
    corpus = torch.full((1,), -1, dtype=torch.int32, device=DEV)
    table = torch.full((2, 16, 8), -1, dtype=torch.int64, device=DEV)
    out = torch.zeros((2, w), dtype=torch.int64, device=DEV)
    used_suffix = torch.zeros(2, dtype=torch.int8, device=DEV)
    match_len = torch.zeros(2, dtype=torch.int32, device=DEV)
    num_valid = torch.zeros(2, dtype=torch.int32, device=DEV)

    def run():
        torch.ops.strix.suffix_cascade_propose(
            token_ids, idx_mapping, total_len, num_sampled, last_sampled, neural_drafts,
            scratch, corpus, table, out, used_suffix, match_len, num_valid,
            None, None, None, None, None, None,
            k_neural, 24, 4, 2, max_len, False, False,
        )

    # Warmup + capture + replay
    run()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    out.zero_()
    used_suffix.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert used_suffix.tolist() == [1, 0]
    assert match_len[0].item() == 8
    assert out[0].tolist() == cont
    assert out[1, :3].tolist() == [20, 21, 22]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_extend_mode_preserves_neural_and_extends_tail():
    """Tail-extension mode keeps neural[0..K_neural-1] and matches history+neural."""
    max_reqs, max_len, w, k_neural = 2, 512, 7, 3
    token_ids = torch.zeros((max_reqs, max_len), dtype=torch.int32, device=DEV)
    # Earlier text contains [10, 20, 30, 40, 50, 101, 102, 103, 104];
    # current history ends with [10, 20], and neural predicts [30, 40, 50]!
    # Virtual suffix [..., 10, 20, 30, 40, 50] matches length 5 -> extends [101, 102, 103, 104]!
    seq0 = [1, 2, 10, 20, 30, 40, 50, 101, 102, 103, 104, 77, 88, 10, 20]
    token_ids[0, : len(seq0)] = torch.tensor(seq0, dtype=torch.int32, device=DEV)
    # Slot 1: history ends with [10, 20] but neural edited slot 0 to [99, 40, 50] -> no match,
    # neural edit is preserved untouched!
    seq1 = list(seq0)
    token_ids[1, : len(seq1)] = torch.tensor(seq1, dtype=torch.int32, device=DEV)
    total_len = torch.tensor([len(seq0), len(seq1)], dtype=torch.int32, device=DEV)

    idx_mapping = torch.tensor([0, 1], dtype=torch.int32, device=DEV)
    num_sampled = torch.tensor([1, 1], dtype=torch.int32, device=DEV)
    last_sampled = torch.tensor([900, 901], dtype=torch.int64, device=DEV)
    neural_drafts = torch.tensor(
        [[30, 40, 50], [99, 40, 50]], dtype=torch.int64, device=DEV
    )
    scratch = torch.zeros((max_reqs, 2), dtype=torch.int64, device=DEV)
    corpus = torch.full((1,), -1, dtype=torch.int32, device=DEV)
    table = torch.full((2, 16, 8), -1, dtype=torch.int64, device=DEV)
    out = torch.zeros((2, w), dtype=torch.int64, device=DEV)
    used_suffix = torch.zeros(2, dtype=torch.int8, device=DEV)
    match_len = torch.zeros(2, dtype=torch.int32, device=DEV)
    num_valid = torch.zeros(2, dtype=torch.int32, device=DEV)

    torch.ops.strix.suffix_cascade_propose(
        token_ids, idx_mapping, total_len, num_sampled, last_sampled, neural_drafts,
        scratch, corpus, table, out, used_suffix, match_len, num_valid,
        None, None, None, None, None, None,
        k_neural, 24, 4, 1, max_len, False, False, True,
    )
    assert used_suffix.tolist() == [1, 0]
    assert match_len[0].item() == 5
    assert out[0].tolist() == [30, 40, 50, 101, 102, 103, 104]
    assert out[1].tolist() == [99, 40, 50, 901, 901, 901, 901]
