# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for Qwen4 Depth-5 MTP overlay loading (`STRIX_QWEN4_MTP_OVERLAY`)."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from strix_vllm.models.qwen4.overlay import (
    _apply_mtp_overlay_stream,
    _load_overlay_tensors,
)


def test_apply_mtp_overlay_stream_replaces_and_preserves_unmatched(tmp_path):
    ov_path = tmp_path / "qwen4-mtp-d5.safetensors"
    new_fc = torch.full((4, 4), 2.5, dtype=torch.bfloat16)
    new_q = torch.full((8, 4), -1.25, dtype=torch.bfloat16)
    save_file(
        {
            "mtp.fc_embedding.weight": new_fc,
            "mtp.layers.0.self_attn.q_proj.weight": new_q,
        },
        str(ov_path),
    )

    overlay = _load_overlay_tensors(str(ov_path))
    ckpt_stream = [
        ("mtp.fc_embedding.weight", torch.zeros((4, 4), dtype=torch.bfloat16)),
        ("model.mtp.layers.0.self_attn.q_proj.weight", torch.zeros((8, 4), dtype=torch.bfloat16)),
        ("mtp.layers.0.mlp.experts.0.gate_proj.weight", torch.ones((4, 4), dtype=torch.bfloat16)),
    ]

    patched, n_rep = _apply_mtp_overlay_stream(ckpt_stream, overlay)
    assert n_rep == 2
    by_name = dict(patched)
    assert torch.equal(by_name["mtp.fc_embedding.weight"], new_fc)
    assert torch.equal(by_name["model.mtp.layers.0.self_attn.q_proj.weight"], new_q)
    assert torch.equal(
        by_name["mtp.layers.0.mlp.experts.0.gate_proj.weight"],
        torch.ones((4, 4), dtype=torch.bfloat16),
    )


def test_apply_mtp_overlay_shape_mismatch_raises():
    overlay = {"mtp.fc_embedding.weight": torch.zeros((4, 8), dtype=torch.bfloat16)}
    ckpt_stream = [("mtp.fc_embedding.weight", torch.zeros((4, 4), dtype=torch.bfloat16))]
    with pytest.raises(ValueError, match="shape mismatch"):
        _apply_mtp_overlay_stream(ckpt_stream, overlay)


def test_load_missing_overlay_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        _load_overlay_tensors(str(tmp_path / "does-not-exist.safetensors"))
