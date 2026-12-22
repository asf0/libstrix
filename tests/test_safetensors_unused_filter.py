# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for per-tensor safetensors unused-weight skipping and draft_head
orphan cleanup (issue #3)."""

from __future__ import annotations

import pytest
import torch


def test_safetensors_iterator_skips_unused_before_get_tensor(monkeypatch, tmp_path):
    """safetensors_weights_iterator must skip keys matching is_unused_weight
    before calling f.get_tensor(name) so unused trunk tensors are never copied."""
    weight_utils = pytest.importorskip("vllm.model_executor.model_loader.weight_utils")

    shard = tmp_path / "consolidated-00001-of-00004.safetensors"
    shard.write_bytes(b"placeholder")

    tensors = {
        "layers.0.experts.0.w1.weight": torch.zeros(2, 2),
        "layers.0.experts.1.w1.weight": torch.ones(2, 2),
        "mtp_linear.weight": torch.full((2, 2), 3.0),
        "mtp_layers.0.attention_norm.weight": torch.full((2,), 4.0),
    }
    fetched: list[str] = []

    class _FakeSafeOpen:
        def __init__(self, path, framework="pt"):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def keys(self):
            return list(tensors.keys())

        def get_tensor(self, name):
            fetched.append(name)
            return tensors[name]

    monkeypatch.setattr(weight_utils, "safe_open", _FakeSafeOpen)

    got = dict(
        weight_utils.safetensors_weights_iterator(
            [str(shard)],
            use_tqdm_on_load=False,
            safetensors_load_strategy="lazy",
            is_unused_weight=lambda name: not name.startswith("mtp_"),
        )
    )

    assert sorted(got) == ["mtp_layers.0.attention_norm.weight", "mtp_linear.weight"]
    assert fetched == ["mtp_linear.weight", "mtp_layers.0.attention_norm.weight"]


def test_drop_orphan_w8_empties_cuda_cache_when_freeing(monkeypatch):
    """drop_orphan_w8 drops dead dense_w8 entries and triggers empty_cache()."""
    from strix_vllm import dense_w8, draft_head

    saved = dict(dense_w8._BY_WEIGHT)
    dense_w8._BY_WEIGHT.clear()
    empty_calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(1))
    monkeypatch.setattr(
        draft_head,
        "_log",
        lambda: type("_L", (), {"info": lambda self, *a, **kw: None})(),
    )

    try:
        kept_w = torch.nn.Parameter(torch.zeros(4, 4), requires_grad=False)
        orphan_w = torch.zeros(8, 8)
        m = torch.nn.Module()
        m.kept = kept_w

        dense_w8._BY_WEIGHT[kept_w.data_ptr()] = (
            torch.zeros(4, 4, dtype=torch.uint8),
            torch.zeros(4, 1, dtype=torch.bfloat16),
            128,
            40,
        )
        before = draft_head._w8_keys()

        # No orphans added -> no empty_cache() call.
        assert draft_head.drop_orphan_w8(m, before) == 0
        assert empty_calls == []

        # Orphan added -> popped and empty_cache() called.
        dense_w8._BY_WEIGHT[orphan_w.data_ptr()] = (
            torch.zeros(8, 8, dtype=torch.uint8),
            torch.zeros(8, 1, dtype=torch.bfloat16),
            128,
            40,
        )
        freed = draft_head.drop_orphan_w8(m, before)
        assert freed == 8 * 8 * 1 + 8 * 1 * 2
        assert orphan_w.data_ptr() not in dense_w8._BY_WEIGHT
        assert kept_w.data_ptr() in dense_w8._BY_WEIGHT
        assert empty_calls == [1]
    finally:
        dense_w8._BY_WEIGHT.clear()
        dense_w8._BY_WEIGHT.update(saved)
