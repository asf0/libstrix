# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for Gemma-4 dense overlay loading, H128 decode fusions, and NPU extraction."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import strix  # noqa: F401
from strix_vllm.models.gemma4 import npu as g4_npu
from strix_vllm.models.gemma4 import overlay as g4_ov
from strix_vllm.models.mistral5.overlay import apply_dense_overlay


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


class _DummyRMSNorm(torch.nn.Module):
    def __init__(self, d: int, device: torch.device, eps: float = 1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.randn(d, device=device) * 0.2 + 1.0).to(torch.bfloat16),
            requires_grad=False,
        )
        self.variance_epsilon = eps
        self.variance_size_override = None

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ):
        if residual is not None:
            residual = x + residual
            xf = residual.float()
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
            return (xf * inv * self.weight.float()).to(x.dtype), residual
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (xf * inv * self.weight.float()).to(x.dtype)


class _DummyWeightlessNorm(torch.nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (xf * inv).to(x.dtype)


class _DummyGeluAndMul(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.approximate = "tanh"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = x.chunk(2, dim=-1)
        return (torch.nn.functional.gelu(g.float(), approximate="tanh") * u.float()).to(x.dtype)


class _FakeGemma4Attn(torch.nn.Module):
    def __init__(self, h_dim: int, num_heads: int, num_kv_heads: int, head_dim: int, dev):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_size = num_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.is_kv_shared_layer = False
        self.fast_prefill_reader_layer_name = None
        self.qkv_proj = _DummyLinear(self.q_size + 2 * self.kv_size, h_dim, dev)
        self.o_proj = _DummyLinear(h_dim, self.q_size, dev)
        self.q_norm = _DummyRMSNorm(head_dim, dev)
        self.k_norm = _DummyRMSNorm(head_dim, dev)
        self.v_norm = _DummyWeightlessNorm()
        self.rotary_emb = lambda positions, q, k: (q, k)
        self.attn = lambda q, k, v: q

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = self.q_norm(q.unflatten(-1, (self.num_heads, self.head_dim))).flatten(-2, -1)
        k = self.k_norm(k.unflatten(-1, (self.num_kv_heads, self.head_dim))).flatten(-2, -1)
        q, k = self.rotary_emb(positions, q, k)
        v = self.v_norm(v.unflatten(-1, (self.num_kv_heads, self.head_dim))).flatten(-2, -1)
        attn_output = self.attn(q, k, v)
        out, _ = self.o_proj(attn_output)
        return out


class _FakeGemma4MLP(torch.nn.Module):
    def __init__(self, h_dim: int, inter_dim: int, dev):
        super().__init__()
        self.gate_up_proj = _DummyLinear(2 * inter_dim, h_dim, dev)
        self.down_proj = _DummyLinear(h_dim, inter_dim, dev)
        self.act_fn = _DummyGeluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(self.act_fn(gu))
        return out


class _FakeGemma4DecoderLayer(torch.nn.Module):
    def __init__(self, h_dim: int, inter_dim: int, dev):
        super().__init__()
        self.enable_moe_block = False
        self.hidden_size_per_layer_input = 0
        self.input_layernorm = _DummyRMSNorm(h_dim, dev)
        self.self_attn = _FakeGemma4Attn(h_dim, num_heads=4, num_kv_heads=2, head_dim=128, dev=dev)
        self.post_attention_layernorm = _DummyRMSNorm(h_dim, dev)
        self.pre_feedforward_layernorm = _DummyRMSNorm(h_dim, dev)
        self.mlp = _FakeGemma4MLP(h_dim, inter_dim, dev)
        self.post_feedforward_layernorm = _DummyRMSNorm(h_dim, dev)
        self.layer_scalar = torch.nn.Parameter(torch.tensor(0.95, dtype=torch.bfloat16, device=dev), requires_grad=False)

    def forward(self, positions, hidden_states, residual, per_layer_input=None):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, residual = self.pre_feedforward_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = hidden_states + residual
        hidden_states = hidden_states * self.layer_scalar
        return hidden_states, None


class _FakeGemma4Root(torch.nn.Module):
    def __init__(self, h_dim: int, inter_dim: int, dev):
        super().__init__()
        self.language_model = torch.nn.Module()
        self.language_model.model = torch.nn.Module()
        self.language_model.model.layers = torch.nn.ModuleList(
            [_FakeGemma4DecoderLayer(h_dim, inter_dim, dev)]
        )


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
def test_gemma4_overlay_h128_npu_extract_and_decode_fusion(tmp_path: Path):
    """Verify Gemma-4 overlay loading (lut16/w5/w8 + H128), NPU extraction
    (rotated & unrotated), and CUDA-graph-safe fused H128 decode forward parity."""
    dev = torch.device("cuda")
    torch.manual_seed(77)
    h_dim, inter_dim = 512, 1024
    root = _FakeGemma4Root(h_dim, inter_dim, dev)

    def _rot(w: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(w)
        torch.ops.strix.hadamard128(w, out)
        return out

    w_qkv = (torch.randn((1024, h_dim), dtype=torch.bfloat16, device=dev) * 0.04).contiguous()
    w_o = (torch.randn((h_dim, 512), dtype=torch.bfloat16, device=dev) * 0.04).contiguous()
    w_gu = (torch.randn((2 * inter_dim, h_dim), dtype=torch.bfloat16, device=dev) * 0.04).contiguous()
    w_dn = (torch.randn((h_dim, inter_dim), dtype=torch.bfloat16, device=dev) * 0.04).contiguous()

    qkv_q, qkv_s = _quant_w8(_rot(w_qkv))
    o_q, o_s = _quant_w5(_rot(w_o))
    gu_q, gu_s = _quant_w5(_rot(w_gu))
    dn_q, dn_s = _quant_w8(_rot(w_dn))
    # Also pack a lut16g32 tensor for direct NPU extract coverage.
    lut_q = torch.randint(0, 256, (128, h_dim // 2), dtype=torch.uint8, device=dev)
    lut_s = (torch.randn((128, h_dim // 32), dtype=torch.float32, device=dev) * 0.02).to(torch.bfloat16)

    prefix = "language_model.model.layers.0"
    manifest = {
        f"{prefix}.self_attn.qkv_proj": {"format": "w8g32", "group_size": 32, "shape": [1024, h_dim], "hadamard128": True},
        f"{prefix}.self_attn.o_proj": {"format": "w5g32", "group_size": 32, "shape": [h_dim, 512], "hadamard128": True},
        f"{prefix}.mlp.gate_up_proj": {"format": "w5g32", "group_size": 32, "shape": [2 * inter_dim, h_dim], "hadamard128": True},
        f"{prefix}.mlp.down_proj": {"format": "w8g32", "group_size": 32, "shape": [h_dim, inter_dim], "hadamard128": True},
    }
    ov_path = tmp_path / "gemma4_h128_overlay.safetensors"
    save_file(
        {
            f"{prefix}.self_attn.qkv_proj.weight": qkv_q,
            f"{prefix}.self_attn.qkv_proj.weight_scale": qkv_s,
            f"{prefix}.self_attn.o_proj.weight": o_q,
            f"{prefix}.self_attn.o_proj.weight_scale": o_s,
            f"{prefix}.mlp.gate_up_proj.weight": gu_q,
            f"{prefix}.mlp.gate_up_proj.weight_scale": gu_s,
            f"{prefix}.mlp.down_proj.weight": dn_q,
            f"{prefix}.mlp.down_proj.weight_scale": dn_s,
        },
        str(ov_path),
        metadata={"strix_overlay_version": "1", "manifest": json.dumps(manifest)},
    )

    counts = apply_dense_overlay(root, ov_path)
    assert counts["w5g32"] == 2 and counts["w8g32"] == 2
    layer = root.language_model.model.layers[0]

    # 1. Gemma-4 NPU linear_spec & extraction (unrotate=False keeps H128 space;
    #    unrotate=True restores original space).
    assert g4_npu._linear_spec(layer.mlp.gate_up_proj, 2 * inter_dim, h_dim) == (2 * inter_dim, h_dim, "w5")
    assert g4_npu._linear_spec(layer.mlp.down_proj, h_dim, inter_dim) == (h_dim, inter_dim, "w8g128")
    dummy_lut = types.SimpleNamespace(
        weight=lut_q, weight_scale=lut_s, bias=None, _strix_overlay_kind="lut16g32"
    )
    assert g4_npu._linear_spec(dummy_lut, 128, h_dim) == (128, h_dim, "lut16")
    lut_ref = torch.ops.strix.lut16_dequant(lut_q, lut_s)
    torch.testing.assert_close(
        g4_npu._extract_bf16_rows(dummy_lut, "lut16", 0, 64, npu_hadamard=1),
        lut_ref[:64],
        rtol=0.0,
        atol=0.0,
    )

    gu_rot = g4_npu._extract_bf16_rows(layer.mlp.gate_up_proj, "w5", 0, 256, npu_hadamard=1)
    gu_unrot = g4_npu._extract_bf16_rows(layer.mlp.gate_up_proj, "w5", 0, 256, npu_hadamard=0)
    x = (torch.randn((8, h_dim), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
    x_rot = _rot(x)
    torch.testing.assert_close(
        torch.nn.functional.linear(x_rot, gu_rot),
        torch.nn.functional.linear(x, gu_unrot),
        rtol=2e-2,
        atol=2e-2,
    )

    # 2. Install Gemma-4 decode H128 fusion hooks and check parity + direct-call invariance.
    pos = torch.arange(8, device=dev)
    ref_attn = layer.self_attn(positions=pos, hidden_states=x)
    ref_mlp = layer.mlp(x)

    fake_mod = types.SimpleNamespace(Gemma4DecoderLayer=_FakeGemma4DecoderLayer)
    g4_ov._install_h128_forward_hooks(fake_mod)
    g4_ov._configure_h128_decode_fusions(root)
    assert getattr(layer, "_strix_h128_fused", False) is True
    assert layer._strix_h128_attn_in is True
    assert layer._strix_h128_mlp_in is True
    assert layer._strix_h128_down is True

    for m in (1, 8, 32):
        xm = (torch.randn((m, h_dim), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
        pm = torch.arange(m, device=dev)
        layer._strix_h128_fused = False
        rh, rr = layer(pm, xm, None)
        layer._strix_h128_fused = True
        fh, fr = layer(pm, xm, None)
        assert rr is None and fr is None
        cos_h = torch.nn.functional.cosine_similarity(fh.float().flatten(), rh.float().flatten(), dim=0).item()
        assert cos_h > 0.9999, f"M={m} fused Gemma-4 layer cosine too low: {cos_h:.6f}"
        torch.testing.assert_close(fh, rh, rtol=5e-2, atol=8e-2)

    # Direct self_attn / mlp calls stay untouched (bitwise identical).
    torch.testing.assert_close(layer.self_attn(positions=pos, hidden_states=x), ref_attn, rtol=0.0, atol=0.0)
    torch.testing.assert_close(layer.mlp(x), ref_mlp, rtol=0.0, atol=0.0)
