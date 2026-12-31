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


def test_npu_compressed_tensors_w4_w8_and_fp8_reject():
    import torch
    from test_qwen4_npu_quant import _make_ct_w4, _make_ct_w8

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    mod_w4, ref_w4 = _make_ct_w4(64, 256, 32, dev)
    assert mg_npu._linear_kind(mod_w4, 64, 256) == "ct_w4g32"
    assert torch.equal(mg_npu._extract_bf16_rows(mod_w4, "ct_w4g32", 32), ref_w4[:32])
    assert torch.equal(
        mg_npu._dequant_quant_rows("ct_w4g32", mod_w4.weight_packed[32:], mod_w4.weight_scale[32:]),
        ref_w4[32:],
    )

    mod_w8, ref_w8 = _make_ct_w8(64, 1024, 128, dev, pad_stride=True)
    assert mg_npu._linear_kind(mod_w8, 64, 1024) == "ct_w8g128"
    assert torch.equal(mg_npu._extract_bf16_rows(mod_w8, "ct_w8g128", 32), ref_w8[:32])
    assert torch.equal(
        mg_npu._dequant_quant_rows("ct_w8g128", mod_w8.weight_packed[32:], mod_w8.weight_scale[32:]),
        ref_w8[32:],
    )

    # Muse-Glimmer 1.0 FP8 and asymmetric W4 must still be skipped (None).
    mod_fp8 = torch.nn.Module()
    mod_fp8.weight = torch.nn.Parameter(torch.zeros((64, 256), dtype=torch.float8_e4m3fn, device=dev), requires_grad=False)
    mod_fp8.weight_scale_inv = torch.nn.Parameter(torch.ones((1, 2), dtype=torch.float32, device=dev), requires_grad=False)
    assert mg_npu._linear_kind(mod_fp8, 64, 256) is None

    mod_zp, _ = _make_ct_w4(64, 256, 32, dev, with_zp=True)
    assert mg_npu._linear_kind(mod_zp, 64, 256) is None
