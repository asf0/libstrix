# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for Muse-Glimmer dense overlay loading and XDNA2 NPU slice extraction."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import strix  # noqa: F401
from strix_vllm.models.mistral5.overlay import apply_dense_overlay
from strix_vllm.models.muse_glimmer import npu as mg_npu


class _DummyLinear(torch.nn.Module):
    def __init__(self, n: int, k: int, device: torch.device):
        super().__init__()
        self.tp_size = 1
        self.bias = None
        self.weight = torch.nn.Parameter(
            torch.zeros((n, k), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.quant_method = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.quant_method.apply(self, x, self.bias), None


class _DummyNorm(torch.nn.Module):
    def __init__(self, d: int, device: torch.device):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.ones((d,), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )


class _DummyMuseModel(torch.nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        self.model = torch.nn.Module()
        layer0 = torch.nn.Module()
        layer0.self_attn = torch.nn.Module()
        layer0.self_attn.output_gate_proj = _DummyLinear(128, 512, device)
        layer0.mlp = torch.nn.Module()
        layer0.mlp.gate_up_proj = _DummyLinear(256, 512, device)
        layer0.mlp.down_proj = _DummyLinear(128, 1024, device)
        layer0.input_layernorm = _DummyNorm(512, device)
        self.model.layers = torch.nn.ModuleList([layer0])
        self.model.norm = _DummyNorm(512, device)


def _dummy_methods():
    class _Lut16:
        def apply(self, layer, x, bias=None):
            return torch.ops.strix.linear_lut16(x, layer.weight, layer.weight_scale, bias)

    class _W5:
        def apply(self, layer, x, bias=None):
            return torch.ops.strix.linear_w5(x, layer.weight, layer.weight_scale, bias)

    class _W4:
        def __init__(self, group_size=32):
            self.group_size = group_size

        def apply(self, layer, x, bias=None):
            return x

    class _W8:
        def __init__(self, group_size=32):
            self.group_size = group_size

        def apply(self, layer, x, bias=None):
            cu = int(torch.cuda.get_device_properties(x.device).multi_processor_count)
            return torch.ops.strix.linear_w8a16(
                x, layer.weight, layer.weight_scale, bias, cu, self.group_size
            )

    return _Lut16, _W4, _W8, _W5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm GPU")
def test_muse_overlay_w5_lut16_w8_and_npu_extract(tmp_path: Path):
    dev = torch.device("cuda")
    model = _DummyMuseModel(dev)

    # output_gate_proj: lut16g32 [128, 512]
    og_q = torch.randint(0, 256, (128, 256), dtype=torch.uint8)
    og_s = (torch.randn((128, 16), dtype=torch.float32) * 0.02).to(torch.bfloat16)

    # gate_up_proj: w5g32 [256, 512] -> packed [256, 320]
    gu_q = torch.randint(0, 256, (256, 320), dtype=torch.uint8)
    gu_s = (torch.randn((256, 16), dtype=torch.float32) * 0.002).to(torch.bfloat16)

    # down_proj: w8g32 [128, 1024] -> auto-repacked to w8g128 at load time
    dn_q = torch.randint(0, 256, (128, 1024), dtype=torch.uint8)
    dn_s = (torch.randn((128, 32), dtype=torch.float32) * 4e-4).to(torch.bfloat16)

    in_norm = torch.full((512,), 0.25, dtype=torch.bfloat16)
    final_norm = torch.full((512,), 1.5, dtype=torch.bfloat16)

    manifest = {
        "model.layers.0.self_attn.output_gate_proj": {
            "format": "lut16g32",
            "group_size": 32,
            "shape": [128, 512],
        },
        "model.layers.0.mlp.gate_up_proj": {
            "format": "w5g32",
            "group_size": 32,
            "shape": [256, 512],
        },
        "model.layers.0.mlp.down_proj": {
            "format": "w8g32",
            "group_size": 32,
            "shape": [128, 1024],
        },
        "model.layers.0.input_layernorm": {"format": "norm"},
        "model.norm": {"format": "norm"},
    }
    ov_path = tmp_path / "muse_overlay.safetensors"
    save_file(
        {
            "model.layers.0.self_attn.output_gate_proj.weight": og_q,
            "model.layers.0.self_attn.output_gate_proj.weight_scale": og_s,
            "model.layers.0.mlp.gate_up_proj.weight": gu_q,
            "model.layers.0.mlp.gate_up_proj.weight_scale": gu_s,
            "model.layers.0.mlp.down_proj.weight": dn_q,
            "model.layers.0.mlp.down_proj.weight_scale": dn_s,
            "model.layers.0.input_layernorm.weight": in_norm,
            "model.norm.weight": final_norm,
        },
        str(ov_path),
        metadata={"strix_overlay_version": "1", "manifest": json.dumps(manifest)},
    )

    counts = apply_dense_overlay(model, ov_path, method_factory=_dummy_methods)
    assert counts["lut16g32"] == 1
    assert counts["w5g32"] == 1
    assert counts["w8g32"] == 1
    assert counts["norm"] == 2

    og = model.model.layers[0].self_attn.output_gate_proj
    gu = model.model.layers[0].mlp.gate_up_proj
    dn = model.model.layers[0].mlp.down_proj

    assert mg_npu._linear_kind(og, 128, 512) == "lut16"
    assert mg_npu._linear_kind(gu, 256, 512) == "w5"
    assert mg_npu._linear_kind(dn, 128, 1024) == "w8g128"

    # Verify NPU row extraction matches full dequantization exactly.
    og_full = torch.ops.strix.lut16_dequant(og.weight, og.weight_scale)
    torch.testing.assert_close(
        mg_npu._extract_bf16_rows(og, "lut16", 64), og_full[:64], rtol=0.0, atol=0.0
    )

    gu_full = torch.ops.strix.w5_dequant(gu.weight, gu.weight_scale)
    torch.testing.assert_close(
        mg_npu._extract_bf16_rows(gu, "w5", 128), gu_full[:128], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        mg_npu._dequant_quant_rows("w5", gu.weight[128:], gu.weight_scale[128:]),
        gu_full[128:],
        rtol=0.0,
        atol=0.0,
    )

    dn_ref = (
        (dn_q.to(dev, dtype=torch.bfloat16).view(128, 32, 32) - 128.0)
        * dn_s.to(dev).view(128, 32, 1)
    ).reshape(128, 1024)
    torch.testing.assert_close(
        mg_npu._extract_bf16_rows(dn, "w8g128", 64), dn_ref[:64], rtol=3e-2, atol=2e-3
    )

    # Verify forward passes through the overlay quant_method match dequantized reference.
    x512 = torch.randn((4, 512), dtype=torch.bfloat16, device=dev)
    y_og, _ = og(x512)
    torch.testing.assert_close(
        y_og, torch.nn.functional.linear(x512, og_full), rtol=2e-2, atol=2e-2
    )
    y_gu, _ = gu(x512)
    torch.testing.assert_close(
        y_gu, torch.nn.functional.linear(x512, gu_full), rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(model.model.layers[0].input_layernorm.weight, in_norm.to(dev))
    torch.testing.assert_close(model.model.norm.weight, final_norm.to(dev))
