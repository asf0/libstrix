# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for Mistral 5 dense & MTP overlay loading and NPU spec detection."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import strix  # noqa: F401
from strix_vllm.models.mistral5 import npu as m5_npu
from strix_vllm.models.mistral5.overlay import apply_dense_overlay, wrap_mtp_weights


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


class _DummyModel(torch.nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        self.model = torch.nn.Module()
        layer0 = torch.nn.Module()
        layer0.mlp = torch.nn.Module()
        layer0.mlp.w1 = _DummyLinear(256, 512, device)
        layer0.input_layernorm = _DummyNorm(512, device)
        self.model.layers = torch.nn.ModuleList([layer0])


def _dummy_methods():
    class _Lut16:
        def apply(self, layer, x, bias=None):
            return torch.ops.strix.linear_lut16(x, layer.weight, layer.weight_scale, bias)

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

    return _Lut16, _W4, _W8


def test_wrap_mtp_weights_replaces_and_scales(tmp_path: Path):
    ov = {
        "mtp_linear.weight": torch.full((4, 8), 2.0, dtype=torch.bfloat16),
        "mtp_norm.weight": torch.full((4,), 1.0, dtype=torch.bfloat16),
        "mtp_layers.0.router_biases": torch.full((4,), 0.25, dtype=torch.float32),
    }
    ov_path = tmp_path / "mtp.safetensors"
    save_file(ov, str(ov_path))

    base = [
        ("mtp_linear.weight", torch.zeros((4, 8), dtype=torch.float8_e4m3fn)),
        ("mtp_linear.qscale_weight", torch.ones((4, 1), dtype=torch.float32)),
        ("mtp_norm.weight", torch.zeros((4,), dtype=torch.bfloat16)),
        ("mtp_norm_e.weight", torch.ones((4,), dtype=torch.bfloat16)),
    ]
    out = dict(wrap_mtp_weights(base, ov_path, norm_scale=1.25))
    assert "mtp_linear.qscale_weight" in out
    assert out["mtp_linear.qscale_weight"].shape == (4, 1)
    torch.testing.assert_close(
        out["mtp_linear.qscale_weight"], torch.full((4, 1), 2.0**-7, dtype=torch.float32)
    )
    torch.testing.assert_close(out["mtp_linear.weight"], ov["mtp_linear.weight"])
    torch.testing.assert_close(
        out["mtp_norm.weight"], torch.full((4,), 1.25, dtype=torch.bfloat16)
    )
    torch.testing.assert_close(
        out["mtp_layers.0.router_biases"], ov["mtp_layers.0.router_biases"]
    )
    assert "mtp_norm_e.weight" in out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm GPU")
def test_apply_dense_overlay_lut16_and_npu_slice(tmp_path: Path):
    dev = torch.device("cuda")
    model = _DummyModel(dev)
    w_q = torch.randint(0, 256, (256, 256), dtype=torch.uint8)
    w_s = (torch.randn((256, 16), dtype=torch.float32) * 0.05).to(torch.bfloat16)
    norm_w = torch.full((512,), 1.5, dtype=torch.bfloat16)
    manifest = {
        "model.layers.0.mlp.w1": {"format": "lut16g32", "group_size": 32, "shape": [256, 512]},
        "model.layers.0.input_layernorm": {"format": "norm"},
    }
    ov_path = tmp_path / "dense.safetensors"
    save_file(
        {
            "model.layers.0.mlp.w1.weight": w_q,
            "model.layers.0.mlp.w1.weight_scale": w_s,
            "model.layers.0.input_layernorm.weight": norm_w,
        },
        str(ov_path),
        metadata={"strix_overlay_version": "1", "manifest": json.dumps(manifest)},
    )
    counts = apply_dense_overlay(model, ov_path, method_factory=_dummy_methods)
    assert counts["lut16g32"] == 1 and counts["norm"] == 1

    lin = model.model.layers[0].mlp.w1
    assert m5_npu._linear_spec(lin, 512) == (256, 512, "lut16")
    w_slice = m5_npu._extract_bf16_slice(lin, "lut16", 128)
    w_full = torch.ops.strix.lut16_dequant(lin.weight, lin.weight_scale)
    torch.testing.assert_close(w_slice, w_full[:128], rtol=0.0, atol=0.0)

    x = torch.randn((4, 512), dtype=torch.bfloat16, device=dev)
    got, _ = lin(x)
    ref = torch.nn.functional.linear(x, w_full)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(
        model.model.layers[0].input_layernorm.weight, norm_w.to(dev)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm GPU")
def test_apply_dense_overlay_w8g32_cliff_stride_and_npu(tmp_path: Path):
    # K=1024 triggers pack_w8_rows 1 KiB cliff padding (stride != K).
    dev = torch.device("cuda")
    model = _DummyModel(dev)
    model.model.layers[0].mlp.w1 = _DummyLinear(128, 1024, dev)
    w_q = torch.randint(0, 256, (128, 1024), dtype=torch.uint8)
    # Realistic W8 scale (~0.05 / 127) so dequantized weight std ~ 0.03.
    w_s = (torch.randn((128, 32), dtype=torch.float32) * 4e-4).to(torch.bfloat16)
    manifest = {
        "model.layers.0.mlp.w1": {"format": "w8g32", "group_size": 32, "shape": [128, 1024]},
    }
    ov_path = tmp_path / "dense_w8.safetensors"
    save_file(
        {"model.layers.0.mlp.w1.weight": w_q, "model.layers.0.mlp.w1.weight_scale": w_s},
        str(ov_path),
        metadata={"strix_overlay_version": "1", "manifest": json.dumps(manifest)},
    )
    counts = apply_dense_overlay(model, ov_path, method_factory=_dummy_methods)
    assert counts["w8g32"] == 1
    lin = model.model.layers[0].mlp.w1
    assert m5_npu._linear_spec(lin, 1024) == (128, 1024, "w8g128")
    w_ref = (
        (w_q.to(dev, dtype=torch.bfloat16).view(128, 32, 32) - 128.0)
        * w_s.to(dev).view(128, 32, 1)
    ).reshape(128, 1024)
    torch.testing.assert_close(
        m5_npu._extract_bf16_slice(lin, "w8g128", 64), w_ref[:64], rtol=3e-2, atol=2e-3
    )
    for m in (1, 4, 16):
        x = torch.randn((m, 1024), dtype=torch.bfloat16, device=dev)
        got, _ = lin(x)
        ref = torch.nn.functional.linear(x, w_ref)
        torch.testing.assert_close(got, ref, rtol=3e-2, atol=3e-2)
