# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for Qwen3.5 dense overlay loading, H128 decode fusions, and NPU extraction."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import strix  # noqa: F401
from strix_vllm import npu as strix_npu
from strix_vllm.models.mistral5.overlay import apply_dense_overlay
from strix_vllm.models.qwen3_5 import banks3_npu as q35_b3
from strix_vllm.models.qwen3_5 import npu as q35_npu
from strix_vllm.models.qwen3_5 import overlay as q35_ov


class _DummyLinear(torch.nn.Module):
    def __init__(self, n: int, k: int, device: torch.device):
        super().__init__()
        self.tp_size = 1
        self.bias = None
        self.weight = torch.nn.Parameter(
            (torch.randn((n, k), dtype=torch.bfloat16, device=device) * 0.04).contiguous(),
            requires_grad=False,
        )
        self.quant_method = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        if self.quant_method is not None:
            return self.quant_method.apply(self, x, self.bias), None
        return torch.nn.functional.linear(x, self.weight, self.bias), None


class _DummyGemmaRMSNorm(torch.nn.Module):
    def __init__(self, d: int, device: torch.device, eps: float = 1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.randn(d, device=device) * 0.05).to(torch.bfloat16),
            requires_grad=False,
        )
        self.variance_epsilon = eps
        self.reduce_inputs = False

    def forward_reduced(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is not None:
            residual = x + residual
            xf = residual.float()
        else:
            residual = x
            xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (xf * inv * (self.weight.float() + 1.0)).to(x.dtype), residual

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            return self.forward_reduced(x, None)[0]
        return self.forward_reduced(x, residual)


class _FakeGDN(torch.nn.Module):
    def __init__(self, h_dim: int, qkvz_dim: int, ba_dim: int, dev):
        super().__init__()
        self.in_proj_qkvz = _DummyLinear(qkvz_dim, h_dim, dev)
        self.in_proj_ba = _DummyLinear(ba_dim, h_dim, dev)
        self.out_proj = _DummyLinear(h_dim, qkvz_dim // 2, dev)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)
        core = qkvz[:, : self.out_proj.weight.shape[1] * (2 if getattr(self.out_proj, "_strix_overlay_kind", None) == "lut16g32" else 1)]
        # Use fixed core width = qkvz_dim // 2
        core = qkvz[:, : qkvz.shape[1] // 2] + ba[:, :1]
        out, _ = self.out_proj(core)
        return out


class _FakeAttn(torch.nn.Module):
    def __init__(self, h_dim: int, q_size: int, kv_size: int, dev):
        super().__init__()
        self.q_size = q_size
        self.kv_size = kv_size
        self.attn_output_gate = True
        self.use_fused_output_gate = True
        self.qkv_proj = _DummyLinear(2 * q_size + 2 * kv_size, h_dim, dev)
        self.o_proj = _DummyLinear(h_dim, q_size, dev)

    def _project_qkv_gate(self, qkv: torch.Tensor, positions: torch.Tensor):
        q_gate, k, v = qkv.split([2 * self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, gate = q_gate.chunk(2, dim=-1)
        return q.contiguous(), k.contiguous(), v.contiguous(), gate.contiguous()

    def attn(self, q, k, v):
        return q

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        ao = self.attn(q, k, v)
        ao = (ao.float() * torch.sigmoid(gate.float())).to(ao.dtype)
        out, _ = self.o_proj(ao)
        return out


class _FakeMLP(torch.nn.Module):
    def __init__(self, h_dim: int, inter_dim: int, dev):
        super().__init__()
        self.gate_up_proj = _DummyLinear(2 * inter_dim, h_dim, dev)
        self.down_proj = _DummyLinear(h_dim, inter_dim, dev)

    def act_fn(self, x: torch.Tensor) -> torch.Tensor:
        g, u = x.chunk(2, dim=-1)
        return (torch.nn.functional.silu(g.float()) * u.float()).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(self.act_fn(gu))
        return out


class _FakeQwen35DecoderLayer(torch.nn.Module):
    def __init__(self, layer_type: str, h_dim: int, inter_dim: int, dev):
        super().__init__()
        self.layer_type = layer_type
        self.layer_scale = False
        self.use_attn_reduce_scatter_for_moe = False
        self.input_layernorm = _DummyGemmaRMSNorm(h_dim, dev)
        self.post_attention_layernorm = _DummyGemmaRMSNorm(h_dim, dev)
        if layer_type == "linear_attention":
            self.linear_attn = _FakeGDN(h_dim, qkvz_dim=1024, ba_dim=64, dev=dev)
        else:
            self.self_attn = _FakeAttn(h_dim, q_size=512, kv_size=128, dev=dev)
        self.mlp = _FakeMLP(h_dim, inter_dim, dev)

    def forward(self, hidden_states, residual, positions, **kwargs):
        hidden_states, residual = self.input_layernorm.forward_reduced(hidden_states, residual)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states)
        else:
            hidden_states = self.self_attn(hidden_states=hidden_states, positions=positions)
        hidden_states, residual = self.post_attention_layernorm.forward_reduced(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class _FakeQwen35Root(torch.nn.Module):
    def __init__(self, h_dim: int, inter_dim: int, dev):
        super().__init__()
        self.language_model = torch.nn.Module()
        self.language_model.model = torch.nn.Module()
        self.language_model.model.layers = torch.nn.ModuleList([
            _FakeQwen35DecoderLayer("linear_attention", h_dim, inter_dim, dev),
            _FakeQwen35DecoderLayer("full_attention", h_dim, inter_dim, dev),
        ])


def _quant_w5(w: torch.Tensor):
    n, k = w.shape
    wg = w.float().view(n, k // 32, 32)
    s = (wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 15.0).to(torch.bfloat16)
    q = (torch.round(wg / s.float()).clamp(-15.0, 15.0).to(torch.int32) + 16).to(torch.uint8)
    u = q.view(n, k // 8, 8)
    lo = (u[..., 0::2] & 0x0F) | ((u[..., 1::2] & 0x0F) << 4)
    hi = torch.zeros((n, k // 8, 1), dtype=torch.uint8, device=w.device)
    for j in range(8):
        hi[..., 0] |= ((u[..., j] >> 4) & 1) << j
    return torch.cat([lo, hi], dim=-1).reshape(n, (k * 5) // 8).contiguous().cpu(), s.squeeze(-1).cpu()


def _quant_w8(w: torch.Tensor):
    n, k = w.shape
    wg = w.float().view(n, k // 32, 32)
    s = (wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0).to(torch.bfloat16)
    q = (torch.round(wg / s.float()).clamp(-127.0, 127.0).to(torch.int32) + 128).to(torch.uint8)
    return q.view(n, k).contiguous().cpu(), s.squeeze(-1).cpu()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm GPU")
def test_qwen35_overlay_h128_npu_extract_and_decode_fusion(tmp_path: Path):
    """Verify Qwen3.5 overlay loading (lut16/w5/w8 + H128), NPU extraction
    (keep_h128=True/False + mixed H128 in_proj_qkvz & BF16 in_proj_ba),
    banks3 weight packing, and CUDA-graph-safe fused decode forward parity."""
    dev = torch.device("cuda")
    torch.manual_seed(99)
    h_dim, inter_dim = 1024, 1024  # gemma_rmsnorm_bf16 requires N >= 1024
    root = _FakeQwen35Root(h_dim, inter_dim, dev)

    def _rot(w: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(w)
        torch.ops.strix.hadamard128(w, out)
        return out

    specs = [
        ("language_model.model.layers.0.linear_attn.in_proj_qkvz", 1024, h_dim, "w5g32"),
        ("language_model.model.layers.0.linear_attn.out_proj", h_dim, 512, "w8g32"),
        ("language_model.model.layers.0.mlp.gate_up_proj", 2 * inter_dim, h_dim, "w5g32"),
        ("language_model.model.layers.0.mlp.down_proj", h_dim, inter_dim, "w8g32"),
        ("language_model.model.layers.1.self_attn.qkv_proj", 1280, h_dim, "w8g32"),
        ("language_model.model.layers.1.self_attn.o_proj", h_dim, 512, "w5g32"),
        ("language_model.model.layers.1.mlp.gate_up_proj", 2 * inter_dim, h_dim, "w5g32"),
        ("language_model.model.layers.1.mlp.down_proj", h_dim, inter_dim, "w8g32"),
    ]
    tensors = {}
    manifest = {}
    for name, n, k, fmt in specs:
        w = (torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.04).contiguous()
        q, s = _quant_w5(_rot(w)) if fmt == "w5g32" else _quant_w8(_rot(w))
        tensors[f"{name}.weight"] = q
        tensors[f"{name}.weight_scale"] = s
        manifest[name] = {"format": fmt, "group_size": 32, "shape": [n, k], "hadamard128": True}

    ov_path = tmp_path / "qwen35_h128_overlay.safetensors"
    save_file(tensors, str(ov_path), metadata={"strix_overlay_version": "1", "manifest": json.dumps(manifest)})

    counts = apply_dense_overlay(root, ov_path)
    assert counts["w5g32"] == 4 and counts["w8g32"] == 4

    l0, l1 = root.language_model.model.layers[0], root.language_model.model.layers[1]

    # 1. _module_spec & NPU extraction (overlay kinds + H128 keep vs unrotate + mixed in_proj_ba).
    assert q35_npu._module_spec(l0.mlp.gate_up_proj) == (2 * inter_dim, h_dim, "w5")
    assert q35_npu._module_spec(l0.mlp.down_proj) == (h_dim, inter_dim, "w8g128")
    lut_q = torch.randint(0, 256, (128, h_dim // 2), dtype=torch.uint8, device=dev)
    lut_s = (torch.randn((128, h_dim // 32), dtype=torch.float32, device=dev) * 0.02).to(torch.bfloat16)
    dummy_lut = types.SimpleNamespace(weight=lut_q, weight_scale=lut_s, _strix_overlay_kind="lut16g32")
    assert q35_npu._module_spec(dummy_lut) == (128, h_dim, "lut16")
    torch.testing.assert_close(
        q35_npu._module_npu_weight(dummy_lut, keep_h128=False),
        torch.ops.strix.lut16_dequant(lut_q, lut_s),
        rtol=0.0,
        atol=0.0,
    )

    # Verify mixed [in_proj_qkvz (baked H128) | in_proj_ba (unrotated BF16)] alignment!
    x = (torch.randn((8, h_dim), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
    x_rot = _rot(x)
    w_mixed_h128 = q35_b3._pack_mods_weight(
        (l0.linear_attn.in_proj_qkvz, l0.linear_attn.in_proj_ba), had_mode=1
    )
    w_mixed_unrot = q35_b3._pack_mods_weight(
        (l0.linear_attn.in_proj_qkvz, l0.linear_attn.in_proj_ba), had_mode=0
    )
    y_h128 = torch.nn.functional.linear(x_rot, w_mixed_h128)
    y_unrot = torch.nn.functional.linear(x, w_mixed_unrot)
    torch.testing.assert_close(y_h128, y_unrot, rtol=2e-2, atol=2e-2)

    # And check GPU reference matches BOTH qkvz and ba slices!
    ref_qkvz, _ = l0.linear_attn.in_proj_qkvz(x)
    ref_ba, _ = l0.linear_attn.in_proj_ba(x)
    torch.testing.assert_close(y_h128[:, :1024], ref_qkvz, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(y_h128[:, 1024:], ref_ba, rtol=2e-2, atol=2e-2)

    # 2. Install Qwen3.5 decode H128 fusion hooks and verify parity on BOTH GDN (l0) and full-attn (l1).
    pos = torch.arange(8, device=dev)
    ref_la = l0.linear_attn(x)
    ref_sa = l1.self_attn(positions=pos, hidden_states=x)
    ref_mlp = l0.mlp(x)

    fake_mod = types.SimpleNamespace(Qwen3_5DecoderLayer=_FakeQwen35DecoderLayer)
    q35_ov._install_h128_forward_hooks(fake_mod)
    q35_ov._configure_h128_decode_fusions(root)
    assert l0._strix_h128_gdn_in is True and l0._strix_h128_mlp_in is True and l0._strix_h128_down is True
    assert l1._strix_h128_attn_in is True and l1._strix_h128_oproj is True and l1._strix_h128_mlp_in is True and l1._strix_h128_down is True

    for m in (1, 8, 32):
        xm = (torch.randn((m, h_dim), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
        pm = torch.arange(m, device=dev)
        l0._strix_h128_fused = False
        l1._strix_h128_fused = False
        rh0, rr0 = l0(xm, None, pm)
        rh1, rr1 = l1(rh0, rr0, pm)

        l0._strix_h128_fused = True
        l1._strix_h128_fused = True
        fh0, fr0 = l0(xm, None, pm)
        fh1, fr1 = l1(fh0, fr0, pm)

        cos0 = torch.nn.functional.cosine_similarity(fh0.float().flatten(), rh0.float().flatten(), dim=0).item()
        cos1 = torch.nn.functional.cosine_similarity(fh1.float().flatten(), rh1.float().flatten(), dim=0).item()
        assert cos0 > 0.9999, f"M={m} GDN fused layer cosine too low: {cos0:.6f}"
        assert cos1 > 0.9999, f"M={m} Attn fused layer cosine too low: {cos1:.6f}"
        torch.testing.assert_close(fh0, rh0, rtol=5e-2, atol=8e-2)
        torch.testing.assert_close(fh1, rh1, rtol=5e-2, atol=8e-2)

    # Direct module calls remain bitwise identical.
    torch.testing.assert_close(l0.linear_attn(x), ref_la, rtol=0.0, atol=0.0)
    torch.testing.assert_close(l1.self_attn(positions=pos, hidden_states=x), ref_sa, rtol=0.0, atol=0.0)
    torch.testing.assert_close(l0.mlp(x), ref_mlp, rtol=0.0, atol=0.0)
