# SPDX-License-Identifier: GPL-3.0-only
"""Lightweight CPU tests for the Muse-Glimmer-1.5 model plugin & NPU config."""

from __future__ import annotations

import pytest

from strix_vllm.models import all_plugins, plugins_for_architectures
from strix_vllm.models.muse_glimmer import npu as mg_npu


def test_plugin_registered():
    names = [p.name for p in all_plugins()]
    assert "muse_glimmer" in names
    matched = plugins_for_architectures(["MuseGlimmerForConditionalGeneration"])
    assert [p.name for p in matched] == ["muse_glimmer"]
    matched_lm = plugins_for_architectures(["MuseGlimmerForCausalLM"])
    assert [p.name for p in matched_lm] == ["muse_glimmer"]
    assert matched[0].register_npu is not None
    # Do not globally flip dense_w8 for existing FP8 Muse-Glimmer 1.0 recipes.
    assert "dense_w8" not in matched[0].arch_gates


def test_npu_targets_parsing():
    assert mg_npu.targets("") == frozenset({"gate_up", "out_gate"})
    assert mg_npu.targets("gate_up") == frozenset({"gate_up"})
    assert mg_npu.targets("out_gate, gate_up") == frozenset({"gate_up", "out_gate"})
    assert mg_npu.targets("gate_up,out_gate,down") == frozenset(
        {"gate_up", "out_gate", "down"}
    )
    with pytest.raises(ValueError, match="unknown"):
        mg_npu.targets("bad_target")


def test_fused_qk_norm_parity():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")
    torch.manual_seed(0)
    rows, q_size, kv_size, hd = 64, 4096, 256, 128
    eps, scale = 1e-5, 3.87
    qkv = torch.randn(rows, q_size + 2 * kv_size, dtype=torch.bfloat16, device="cuda")
    q, k, _ = qkv.split([q_size, kv_size, kv_size], dim=-1)

    def ref(x):
        xf = x.reshape(-1, hd).float()
        return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)

    eq = (ref(q).reshape(rows, q_size) * scale).to(torch.bfloat16)
    ek = ref(k).reshape(rows, kv_size).to(torch.bfloat16)
    gq, gk = mg_npu._fused_qk_norm(q, k, hd, eps, scale)
    rel_q = float((eq.float() - gq.float()).norm() / eq.float().norm().clamp_min(1e-6))
    rel_k = float((ek.float() - gk.float()).norm() / ek.float().norm().clamp_min(1e-6))
    assert rel_q < 5e-3
    assert rel_k < 1e-3
