# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for Strix-exclusive Hadamard-128 overlays, baker, and calibrators."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_MODEL = REPO_ROOT / "bench" / "model"
if str(BENCH_MODEL) not in sys.path:
    sys.path.insert(0, str(BENCH_MODEL))


def test_hadamard128_orthogonality_and_involution() -> None:
    from colab_strix_h128_gsq_rco import hadamard128_pt

    torch.manual_seed(0)
    x = torch.randn(7, 256, dtype=torch.bfloat16)
    w = torch.randn(32, 256, dtype=torch.bfloat16)
    xx = hadamard128_pt(hadamard128_pt(x))
    assert (xx.float() - x.float()).abs().max().item() < 2e-2

    y_ref = F.linear(x.float(), w.float())
    y_rot = F.linear(hadamard128_pt(x.float()), hadamard128_pt(w.float()))
    assert (y_ref - y_rot).abs().max().item() < 1e-4


def test_3tier_rco_solver_mix_w5_lut16() -> None:
    from colab_strix_h128_gsq_rco import solve_dense_rco_allocation

    stats = {
        "u0": {
            "rel_err_lut16": 0.100,
            "rel_err_w5": 0.020,
            "rel_err_w8": 0.001,
            "bytes_lut16": 1000,
            "bytes_w5": 1200,
            "bytes_w8": 1800,
        },
        "u1": {
            "rel_err_lut16": 0.050,
            "rel_err_w5": 0.005,
            "rel_err_w8": 0.001,
            "bytes_lut16": 1000,
            "bytes_w5": 1200,
            "bytes_w8": 1800,
        },
        "u2": {
            "rel_err_lut16": 0.004,
            "rel_err_w5": 0.002,
            "rel_err_w8": 0.001,
            "bytes_lut16": 1000,
            "bytes_w5": 1200,
            "bytes_w8": 1800,
        },
        "u3": {
            "rel_err_lut16": 0.003,
            "rel_err_w5": 0.002,
            "rel_err_w8": 0.001,
            "bytes_lut16": 1000,
            "bytes_w5": 1200,
            "bytes_w8": 1800,
        },
    }
    alloc_mix = solve_dense_rco_allocation(stats, mode="mix", w5_budget_frac=0.5, w8_budget_frac=0.25)
    # u0 has highest gain/byte for lut16->w5 and w5->w8; u2/u3 stay lut16g32
    assert alloc_mix["u0"] in ("w5g32", "w8g32")
    assert alloc_mix["u1"] in ("w5g32", "w8g32")
    assert alloc_mix["u3"] == "lut16g32"

    alloc_w5 = solve_dense_rco_allocation(stats, mode="w5", w8_budget_frac=0.25)
    assert alloc_w5["u0"] == "w8g32"
    assert alloc_w5["u3"] == "w5g32"

    alloc_l16 = solve_dense_rco_allocation(stats, mode="lut16", w8_budget_frac=0.25)
    assert alloc_l16["u0"] == "w8g32"
    assert alloc_l16["u3"] == "lut16g32"


def test_dense_gsq_and_frozen_scale_h128_roundtrip() -> None:
    from colab_strix_h128_gsq_rco import (
        DenseGSQLinear,
        FrozenOverlayScaleLinear,
        quantize_w8g32_rtn,
    )

    torch.manual_seed(42)
    w = torch.randn(32, 256, dtype=torch.bfloat16) * 0.1
    x = torch.randn(4, 256, dtype=torch.bfloat16)
    y_ref = F.linear(x, w)

    for mode, fmt in (("lut16", "lut16g32"), ("w5", "w5g32")):
        gsq = DenseGSQLinear(w, mode=mode, hadamard128=True)
        gsq.hard = True
        y_gsq = gsq(x)
        wq, sq = gsq.export_packed()
        fl = FrozenOverlayScaleLinear(fmt, wq, sq, hadamard128=True)
        y_fl = fl(x)
        assert torch.allclose(y_gsq.float(), y_fl.float(), atol=1e-2, rtol=1e-2)
        cos = F.cosine_similarity(y_fl.float().flatten(), y_ref.float().flatten(), dim=0).item()
        assert cos > 0.99

        # Verify autograd reaches s_delta cleanly
        loss = y_fl.float().pow(2).mean()
        loss.backward()
        assert fl.s_delta.grad is not None
        assert torch.isfinite(fl.s_delta.grad).all()

    w8, s8 = quantize_w8g32_rtn(w, hadamard128=True)
    fl8 = FrozenOverlayScaleLinear("w8g32", w8, s8, hadamard128=True)
    y8 = fl8(x)
    cos8 = F.cosine_similarity(y8.float().flatten(), y_ref.float().flatten(), dim=0).item()
    assert cos8 > 0.999


def test_fuse_unit_packed_gemma4_k_eq_v_and_qwen35() -> None:
    from colab_strix_h128_gsq_rco import _fuse_unit_packed

    wq = torch.full((8, 64), 1, dtype=torch.uint8)
    sq = torch.full((8, 4), 1.0, dtype=torch.bfloat16)
    wk = torch.full((4, 64), 2, dtype=torch.uint8)
    sk = torch.full((4, 4), 2.0, dtype=torch.bfloat16)

    wf, sf = _fuse_unit_packed(
        "gemma4_text",
        "qkv",
        ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        {"self_attn.q_proj": (wq, sq), "self_attn.k_proj": (wk, sk)},
        is_gemma4_k_eq_v=True,
    )
    assert tuple(wf.shape) == (16, 64)
    assert tuple(sf.shape) == (16, 4)
    assert torch.equal(wf[8:12], wk)
    assert torch.equal(wf[12:16], wk)

    wz = torch.full((6, 64), 3, dtype=torch.uint8)
    sz = torch.full((6, 4), 3.0, dtype=torch.bfloat16)
    wf2, sf2 = _fuse_unit_packed(
        "qwen3_5_text",
        "in_proj_qkvz",
        ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"],
        {"linear_attn.in_proj_qkv": (wq, sq), "linear_attn.in_proj_z": (wz, sz)},
    )
    assert tuple(wf2.shape) == (14, 64)
    assert torch.equal(wf2[:8], wq)
    assert torch.equal(wf2[8:], wz)


def test_moe_lut16_h128_gptq_and_backward_parity() -> None:
    from colab_strix_h128_gsq_rco import (
        FrozenStrixH128MoEExperts,
        MOE_LUT16_F32,
        _unpack_moe_lut16_bf16,
        hadamard128_pt,
        quantize_moe_experts_lut16_h128,
        quantize_moe_experts_w8_channel_h128,
    )

    torch.manual_seed(7)
    E, H, I, T, K = 4, 128, 128, 16, 2
    w13 = torch.randn(E, 2 * I, H, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn(E, H, I, dtype=torch.bfloat16) * 0.05
    x = torch.randn(T, H, dtype=torch.bfloat16)
    topk_ids = torch.randint(0, E, (T, K), dtype=torch.int32)
    topk_w = F.softmax(torch.randn(T, K), dim=-1).to(torch.bfloat16)

    gu_p, gu_s, dn_p, dn_s, _ = quantize_moe_experts_lut16_h128(
        w13, w2, F.silu, x, topk_ids, group_size=32, dev=torch.device("cpu")
    )
    mod_w4 = FrozenStrixH128MoEExperts(gu_p, gu_s, dn_p, dn_s, F.silu, group_size=32, is_w8=False)

    # Forward + backward vs direct eager reference
    x_a = x.clone().requires_grad_(True)
    tw_a = topk_w.clone().requires_grad_(True)
    y_a = mod_w4(x_a, topk_ids, tw_a)
    (y_a.float() ** 2).sum().backward()

    # Eager reference in float
    lut = torch.tensor(MOE_LUT16_F32, dtype=torch.float32)
    x_b = x.clone().requires_grad_(True)
    tw_b = topk_w.clone().requires_grad_(True)
    x_rot = hadamard128_pt(x_b)
    y_b = torch.zeros_like(x_b)
    for t in range(T):
        for k_i in range(K):
            ex = int(topk_ids[t, k_i].item())
            w13_d = _unpack_moe_lut16_bf16(gu_p[ex], gu_s[ex], 32, lut)
            w2_d = _unpack_moe_lut16_bf16(dn_p[ex], dn_s[ex], 32, lut)
            gu = F.linear(x_rot[t : t + 1], w13_d)
            act = F.silu(gu[:, :I]) * gu[:, I:]
            ye = F.linear(hadamard128_pt(act), w2_d)
            y_b[t] = y_b[t] + (ye.squeeze(0) * tw_b[t, k_i]).to(torch.bfloat16)
    (y_b.float() ** 2).sum().backward()

    assert (y_a.float() - y_b.float()).abs().max().item() < 1e-3
    cos_gx = F.cosine_similarity(x_a.grad.float().flatten(), x_b.grad.float().flatten(), dim=0).item()
    cos_gw = F.cosine_similarity(tw_a.grad.float().flatten(), tw_b.grad.float().flatten(), dim=0).item()
    assert cos_gx > 0.9999
    assert cos_gw > 0.9999
    assert torch.isfinite(mod_w4.d_row13.grad).all()
    assert torch.isfinite(mod_w4.d_col13.grad).all()
    assert torch.isfinite(mod_w4.d_row2.grad).all()
    assert torch.isfinite(mod_w4.d_col2.grad).all()

    # Verify W8 channel H128 path too
    q13, s13, q2, s2 = quantize_moe_experts_w8_channel_h128(w13, w2, torch.device("cpu"))
    mod_w8 = FrozenStrixH128MoEExperts(q13, s13, q2, s2, F.silu, group_size=32, is_w8=True)
    x_c = x.clone().requires_grad_(True)
    y_c = mod_w8(x_c, topk_ids, topk_w)
    (y_c.float() ** 2).sum().backward()
    assert torch.isfinite(y_c).all()
    assert torch.isfinite(x_c.grad).all()
    assert torch.isfinite(mod_w8.d_row13.grad).all()


def test_bake_dense_checkpoint_gemma4_and_qwen35(tmp_path: Path) -> None:
    from bake_strix_overlays import bake_dense_checkpoint

    # Synthetic Gemma-4 checkpoint with k_eq_v (no v_proj)
    src = tmp_path / "src_gemma4"
    src.mkdir()
    tensors = {
        "model.language_model.embed_tokens.weight": torch.zeros(16, 128, dtype=torch.bfloat16),
        "model.language_model.layers.0.input_layernorm.weight": torch.ones(128, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.zeros(128, 128, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.k_proj.weight": torch.zeros(64, 128, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.o_proj.weight": torch.zeros(128, 128, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.zeros(128, 128, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.up_proj.weight": torch.zeros(128, 128, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.down_proj.weight": torch.zeros(128, 128, dtype=torch.bfloat16),
        "model.language_model.norm.weight": torch.ones(128, dtype=torch.bfloat16),
    }
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(src / shard_name))
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": {k: shard_name for k in tensors}})
    )
    (src / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}}))

    ov = tmp_path / "gemma4_overlay.safetensors"
    manifest = {
        "model.layers.0.self_attn.qkv_proj": {"format": "w5g32", "group_size": 32, "shape": [256, 128], "hadamard128": True},
        "model.layers.0.self_attn.o_proj": {"format": "lut16g32", "group_size": 32, "shape": [128, 128], "hadamard128": True},
        "model.layers.0.mlp.gate_up_proj": {"format": "w5g32", "group_size": 32, "shape": [256, 128], "hadamard128": True},
        "model.layers.0.mlp.down_proj": {"format": "w8g32", "group_size": 32, "shape": [128, 128], "hadamard128": True},
        "model.layers.0.input_layernorm": {"format": "norm"},
        "model.norm": {"format": "norm"},
    }
    ov_t = {
        "model.layers.0.self_attn.qkv_proj.weight": torch.zeros(256, 80, dtype=torch.uint8),
        "model.layers.0.self_attn.qkv_proj.weight_scale": torch.ones(256, 4, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.zeros(128, 64, dtype=torch.uint8),
        "model.layers.0.self_attn.o_proj.weight_scale": torch.ones(128, 4, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate_up_proj.weight": torch.zeros(256, 80, dtype=torch.uint8),
        "model.layers.0.mlp.gate_up_proj.weight_scale": torch.ones(256, 4, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.full((128, 128), 128, dtype=torch.uint8),
        "model.layers.0.mlp.down_proj.weight_scale": torch.ones(128, 4, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.full((128,), 2.0, dtype=torch.bfloat16),
        "model.norm.weight": torch.full((128,), 3.0, dtype=torch.bfloat16),
    }
    save_file(ov_t, str(ov), metadata={"strix_overlay_version": "1", "manifest": json.dumps(manifest)})

    dst = tmp_path / "dst_gemma4"
    bake_dense_checkpoint(src, dst, ov)

    cfg = json.loads((dst / "config.json").read_text())
    assert cfg["strix_overlay"] == "strix_overlay.safetensors"
    assert cfg["strix_baked"]["hadamard128"] is True
    assert (dst / "strix_overlay.safetensors").is_file()

    idx = json.loads((dst / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    # Dense linear weights stripped, embeddings + polished norms kept
    assert "model.language_model.embed_tokens.weight" in wm
    assert "model.language_model.layers.0.self_attn.q_proj.weight" not in wm
    assert "model.language_model.layers.0.mlp.gate_proj.weight" not in wm
    baked_shard = load_file(str(dst / wm["model.language_model.norm.weight"]))
    assert torch.equal(baked_shard["model.language_model.norm.weight"], torch.full((128,), 3.0, dtype=torch.bfloat16))
    assert torch.equal(
        baked_shard["model.language_model.layers.0.input_layernorm.weight"],
        torch.full((128,), 2.0, dtype=torch.bfloat16),
    )


def test_install_dense_overlay_hooks_once_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from strix_vllm.models.mistral5 import overlay as m5_ov

    # Minimal fake model tree matching ConditionalGeneration -> language_model.model.layers.0
    class _FakeLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(16, 128, dtype=torch.bfloat16), requires_grad=False)
            self.quant_method = None

    class _FakeCausal(nn.Module):
        def __init__(self, vllm_config=None) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Module()])
            self.model.layers[0].mlp = nn.Module()
            self.model.layers[0].mlp.down_proj = _FakeLinear()

        def load_weights(self, weights):
            return set()

    class _FakeCG(nn.Module):
        def __init__(self, vllm_config=None) -> None:
            super().__init__()
            self.language_model = _FakeCausal(vllm_config=vllm_config)

        def load_weights(self, weights):
            # Simulate AutoWeightsLoader invoking child.load_weights per shard
            out = set(self.language_model.load_weights(weights))
            assert len(calls) == 0, "child hook must defer overlay until parent finishes all shards"
            out |= set(self.language_model.load_weights(weights))
            return out

    ov_path = tmp_path / "strix_overlay.safetensors"
    manifest = {
        "model.layers.0.mlp.down_proj": {
            "format": "w5g32",
            "group_size": 32,
            "shape": [16, 128],
            "hadamard128": True,
        }
    }
    save_file(
        {
            "model.layers.0.mlp.down_proj.weight": torch.zeros(16, 80, dtype=torch.uint8),
            "model.layers.0.mlp.down_proj.weight_scale": torch.ones(16, 4, dtype=torch.bfloat16),
        },
        str(ov_path),
        metadata={"strix_overlay_version": "1", "manifest": json.dumps(manifest)},
    )
    (tmp_path / "config.json").write_text(json.dumps({"strix_overlay": "strix_overlay.safetensors"}))

    calls: list[str] = []

    def _fake_apply(root, path, loaded_weights=None):
        calls.append(str(path))
        mod = root.language_model.model.layers[0].mlp.down_proj if hasattr(root, "language_model") else root.model.layers[0].mlp.down_proj
        mod._strix_hadamard128 = True
        mod._strix_overlay_kind = "w5g32"
        if loaded_weights is not None:
            loaded_weights.add("language_model.model.layers.0.mlp.down_proj.weight")
        return {"w5g32": 1}

    monkeypatch.setattr(m5_ov, "apply_dense_overlay", _fake_apply)
    monkeypatch.delenv("STRIX_TEST_OV", raising=False)

    hooked = m5_ov.install_dense_overlay_hooks(
        [_FakeCausal, _FakeCG],
        env_var="STRIX_TEST_OV",
        baked_env_name="test_baked",
        log_label="test",
    )
    assert hooked == 2

    class _MCfg:
        model = str(tmp_path)
        revision = None

    class _VCfg:
        model_config = _MCfg()

    cg = _FakeCG(vllm_config=_VCfg())
    loaded = cg.load_weights([])
    assert len(calls) == 1
    assert cg.language_model.model.layers[0].mlp.down_proj._strix_hadamard128 is True
    assert "language_model.model.layers.0.mlp.down_proj.weight" in loaded


def test_mistral5_gsq_h128_roundtrip() -> None:
    from colab_mistral5_gsq_rco import FrozenW5ScaleLinear, GSQW5Linear

    torch.manual_seed(3)
    w = torch.randn(32, 256, dtype=torch.bfloat16) * 0.1
    x = torch.randn(4, 256, dtype=torch.bfloat16)
    y_ref = F.linear(x, w)

    m = GSQW5Linear(w, hadamard128=True)
    m.hard = True
    y_gsq = m(x)
    wq, sq = m.export_packed()
    fl = FrozenW5ScaleLinear(wq, sq, hadamard128=True)
    y_fl = fl(x)
    assert torch.allclose(y_gsq.float(), y_fl.float(), atol=1e-2, rtol=1e-2)
    cos = F.cosine_similarity(y_fl.float().flatten(), y_ref.float().flatten(), dim=0).item()
    assert cos > 0.995


def test_qwen4_strix_h128_quant_config_and_export_schema() -> None:
    import colab_qwen4_strix_h128 as q4h

    qc = q4h.build_qwen4_strix_h128_quant_config({1, 15, 37}, expert_group_size=16)
    assert qc["format"] == "mixed-precision"
    assert qc["config_groups"]["group_0"]["format"] == "int-quantized"
    assert qc["config_groups"]["group_0"]["targets"] == ["re:.*\\.layers\\.(1|15|37)\\.mlp\\.experts\\..*"]
    assert qc["config_groups"]["group_1"]["format"] == "pack-quantized"
    assert qc["config_groups"]["group_1"]["weights"]["group_size"] == 16
    assert qc["config_groups"]["group_1"]["weights"]["num_bits"] == 4
    assert "lm_head" in qc["ignore"]
    assert set(q4h.QWEN4_VLLM_UNIT_NAMES.keys()) == set(q4h.FUSED_UNITS.keys())
