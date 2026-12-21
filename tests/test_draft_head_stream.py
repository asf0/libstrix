# SPDX-License-Identifier: GPL-3.0-only
"""Tests for draft_head.install_w4_head w4a16_stream_gemm routing up to M=64."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from strix_vllm import draft_head as dh


@pytest.mark.parametrize("rows", [1, 8, 12, 17, 32, 64, 65])
def test_install_w4_head_stream_parity(rows: int):
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")
    import strix  # noqa: F401

    torch.manual_seed(0)
    vocab, k, top_k, k_short = 1024, 512, 16, 64
    head = SimpleNamespace(
        weight=torch.randn(vocab, k, dtype=torch.bfloat16, device="cuda") * 0.02,
        tp_size=1,
        bias=None,
    )
    fallback_calls = []

    def orig_compute(h):
        fallback_calls.append(h.shape[0])
        return (
            torch.zeros((h.shape[0], top_k), dtype=torch.int64, device=h.device),
            torch.zeros((h.shape[0], top_k), dtype=torch.float32, device=h.device),
        )

    draft = SimpleNamespace(
        compute_candidates=orig_compute,
        candidate_logits_processor=SimpleNamespace(
            org_vocab_size=vocab, scale=1.0, soft_cap=None
        ),
        model=SimpleNamespace(candidate_selector=SimpleNamespace(top_k=top_k)),
    )
    undo = dh.install_w4_head(draft, head, group=128, k_short=k_short, rescore=True)
    assert undo is not None
    try:
        x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
        ids, vals = draft.compute_candidates(x)
        assert ids.shape == (rows, top_k)
        assert vals.shape == (rows, top_k)
        if rows > dh.W4_STREAM_MAX_ROWS:
            assert fallback_calls == [rows]
        else:
            assert fallback_calls == []
            exact = torch.einsum("rk,vk->rv", x.float(), head.weight.float())
            top1_exact = exact.argmax(-1)
            # Rescored top-1 should match BF16 head top-1 on nearly all rows.
            hits = (ids[:, 0] == top1_exact).float().mean().item()
            assert hits >= 0.90, f"rows={rows} top1 hits={hits}"
    finally:
        undo()
