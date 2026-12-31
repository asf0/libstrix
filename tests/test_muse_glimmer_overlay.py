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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm GPU")
def test_muse_overlay_hadamard128_and_npu_unrot(tmp_path: Path):
    """Verify `hadamard128: True` overlay forward and NPU load-time un-rotation match F.linear(x, w)."""
    dev = torch.device("cuda")
    model = _DummyMuseModel(dev)

    # Generate original unrotated BF16 weights, rotate via strix.hadamard128, then quantize to W5/W8.
    torch.manual_seed(42)
    w_gu_orig = (torch.randn((256, 512), dtype=torch.bfloat16, device=dev) * 0.05).contiguous()
    w_gu_rot = torch.empty_like(w_gu_orig)
    torch.ops.strix.hadamard128(w_gu_orig, w_gu_rot)

    # Quantize w_gu_rot -> w5g32 (split 4+1 packing matching linear_w5)
    wg = w_gu_rot.float().view(256, 512 // 32, 32)
    gu_s = (wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 15.0).to(torch.bfloat16)
    q = (torch.round(wg / gu_s.float()).clamp(-15.0, 15.0).to(torch.int32) + 16).to(torch.uint8)
    u = q.view(256, 512 // 8, 8)
    lo = (u[..., 0::2] & 0x0F) | ((u[..., 1::2] & 0x0F) << 4)
    hi = torch.zeros((256, 512 // 8, 1), dtype=torch.uint8, device=dev)
    for j in range(8):
        hi[..., 0] |= ((u[..., j] >> 4) & 1) << j
    gu_q = torch.cat([lo, hi], dim=-1).reshape(256, 320).contiguous().cpu()
    gu_s = gu_s.squeeze(-1).contiguous().cpu()

    w_dn_orig = (torch.randn((128, 1024), dtype=torch.bfloat16, device=dev) * 0.05).contiguous()
    w_dn_rot = torch.empty_like(w_dn_orig)
    torch.ops.strix.hadamard128(w_dn_orig, w_dn_rot)
    wg8 = w_dn_rot.float().view(128, 1024 // 32, 32)
    dn_s = (wg8.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0).to(torch.bfloat16)
    dn_q = (
        torch.round(wg8 / dn_s.float()).clamp(-127.0, 127.0).to(torch.int32) + 128
    ).to(torch.uint8).view(128, 1024).contiguous().cpu()
    dn_s = dn_s.squeeze(-1).contiguous().cpu()

    manifest = {
        "model.layers.0.mlp.gate_up_proj": {
            "format": "w5g32",
            "group_size": 32,
            "shape": [256, 512],
            "hadamard128": True,
        },
        "model.layers.0.mlp.down_proj": {
            "format": "w8g32",
            "group_size": 32,
            "shape": [128, 1024],
            "hadamard128": True,
        },
    }
    ov_path = tmp_path / "muse_h128_overlay.safetensors"
    save_file(
        {
            "model.layers.0.mlp.gate_up_proj.weight": gu_q,
            "model.layers.0.mlp.gate_up_proj.weight_scale": gu_s,
            "model.layers.0.mlp.down_proj.weight": dn_q,
            "model.layers.0.mlp.down_proj.weight_scale": dn_s,
        },
        str(ov_path),
        metadata={"strix_overlay_version": "1", "manifest": json.dumps(manifest)},
    )

    # Use real production _make_linear_methods so _maybe_h128 is exercised end-to-end.
    counts = apply_dense_overlay(model, ov_path)
    assert counts["w5g32"] == 1
    assert counts["w8g32"] == 1

    gu = model.model.layers[0].mlp.gate_up_proj
    dn = model.model.layers[0].mlp.down_proj
    assert getattr(gu, "_strix_hadamard128", False) is True
    assert getattr(dn, "_strix_hadamard128", False) is True

    # 1. Forward pass with unrotated input must match exact quantized matmul in rotated space
    #    and closely match F.linear(x, w_orig) up to 5-bit/8-bit quantization noise.
    w_gu_deq_rot = ((q.float() - 16.0) * gu_s.to(dev).float().unsqueeze(-1)).reshape(256, 512).to(torch.bfloat16)
    x512 = torch.randn((4, 512), dtype=torch.bfloat16, device=dev)
    x512_rot = torch.empty_like(x512)
    torch.ops.strix.hadamard128(x512, x512_rot)
    y_gu, _ = gu(x512)
    y_gu_qref = torch.nn.functional.linear(x512_rot, w_gu_deq_rot)
    torch.testing.assert_close(y_gu, y_gu_qref, rtol=2e-2, atol=2e-2)
    y_gu_ref = torch.nn.functional.linear(x512, w_gu_orig)
    cos_gu = torch.nn.functional.cosine_similarity(y_gu.float().flatten(), y_gu_ref.float().flatten(), dim=0)
    assert float(cos_gu) > 0.998, f"W5+H128 cosine too low: {float(cos_gu):.6f}"
    torch.testing.assert_close(y_gu, y_gu_ref, rtol=1e-1, atol=2.5e-1)

    x1024 = torch.randn((4, 1024), dtype=torch.bfloat16, device=dev)
    y_dn, _ = dn(x1024)
    y_dn_ref = torch.nn.functional.linear(x1024, w_dn_orig)
    cos_dn = torch.nn.functional.cosine_similarity(y_dn.float().flatten(), y_dn_ref.float().flatten(), dim=0)
    assert float(cos_dn) > 0.9995, f"W8+H128 cosine too low: {float(cos_dn):.6f}"
    torch.testing.assert_close(y_dn, y_dn_ref, rtol=5e-2, atol=5e-2)

    # 2. NPU load-time extraction must un-rotate rows back to original space (matching w_orig[:n]).
    gu_npu = mg_npu._extract_bf16_rows(gu, "w5", 128)
    torch.testing.assert_close(gu_npu, w_gu_orig[:128], rtol=8e-2, atol=2e-2)
    # And NPU matmul on unrotated x must closely match GPU forward on unrotated x!
    torch.testing.assert_close(
        torch.nn.functional.linear(x512, gu_npu), y_gu[:, :128], rtol=2e-2, atol=2e-2
    )

    dn_npu = mg_npu._extract_bf16_rows(dn, "w8g128", 64)
    torch.testing.assert_close(dn_npu, w_dn_orig[:64], rtol=3e-2, atol=5e-3)
    torch.testing.assert_close(
        torch.nn.functional.linear(x1024, dn_npu), y_dn[:, :64], rtol=2e-2, atol=2e-2
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs ROCm GPU")
def test_muse_decode_h128_fusion_parity(tmp_path: Path):
    """Verify fused decode H128 decoder hook matches unfused forward and leaves
    direct self_attn/mlp calls rotating unrotated inputs (NPU fallback safety)."""
    import types

    from strix_vllm.models.muse_glimmer import overlay as mg_ov

    dev = torch.device("cuda")
    torch.manual_seed(123)
    h_dim, q_dim, kv_dim, inter_dim = 1152, 512, 128, 1024

    class _GemmaLN(torch.nn.Module):
        def __init__(self, d: int, eps: float = 1e-6):
            super().__init__()
            self.weight = torch.nn.Parameter(
                (torch.randn(d, device=dev) * 0.05).to(torch.bfloat16),
                requires_grad=False,
            )
            self.variance_epsilon = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
            return (xf * inv * (self.weight.float() + 1.0)).to(x.dtype)

    class _WeightlessLN(torch.nn.Module):
        def __init__(self, eps: float = 1e-6):
            super().__init__()
            self.variance_epsilon = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
            return (xf * inv).to(x.dtype)

    class _FakeAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = 128
            self.q_size = q_dim
            self.kv_size = kv_dim
            self.scale_query_by = 1.15
            self.qk_norm = _WeightlessLN(1e-6)
            self.rotary_emb = None
            self.qkv_proj = _DummyLinear(q_dim + 2 * kv_dim, h_dim, dev)
            self.output_gate_proj = _DummyLinear(q_dim, h_dim, dev)
            self.o_proj = _DummyLinear(h_dim, q_dim, dev)
            self.attn = lambda q, k, v: q

        def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = self.qk_norm(q.reshape(-1, self.head_dim)).reshape(-1, self.q_size) * self.scale_query_by
            k = self.qk_norm(k.reshape(-1, self.head_dim)).reshape(-1, self.kv_size)
            attn_output = self.attn(q.to(v.dtype), k.to(v.dtype), v)
            gate, _ = self.output_gate_proj(hidden_states)
            attn_output = torch.sigmoid(gate) * attn_output
            out, _ = self.o_proj(attn_output)
            return out

    class _FakeMLP(torch.nn.Module):
        def __init__(self):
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

    class _FakeDecLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = _GemmaLN(h_dim)
            self.self_attn = _FakeAttn()
            self.post_attention_layernorm = _GemmaLN(h_dim)
            self.pre_feedforward_layernorm = _GemmaLN(h_dim)
            self.mlp = _FakeMLP()
            self.post_feedforward_layernorm = _GemmaLN(h_dim)

        def forward(self, positions, hidden_states, residual):
            residual = hidden_states
            h = self.input_layernorm(hidden_states)
            h = self.self_attn(positions=positions, hidden_states=h)
            h = self.post_attention_layernorm(h)
            residual = residual + h
            h = self.pre_feedforward_layernorm(residual)
            h = self.mlp(h)
            h = self.post_feedforward_layernorm(h)
            return residual + h, residual

    class _FakeRoot(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([_FakeDecLayer()])

    def _quant_w8(n: int, k: int):
        w = (torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.04).contiguous()
        wg = w.float().view(n, k // 32, 32)
        s = (wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0).to(torch.bfloat16)
        q = (torch.round(wg / s.float()).clamp(-127.0, 127.0).to(torch.int32) + 128).to(torch.uint8)
        return q.view(n, k).cpu(), s.squeeze(-1).cpu()

    tensors = {}
    manifest = {}
    for name, n, k in (
        ("model.layers.0.self_attn.qkv_proj", q_dim + 2 * kv_dim, h_dim),
        ("model.layers.0.self_attn.output_gate_proj", q_dim, h_dim),
        ("model.layers.0.self_attn.o_proj", h_dim, q_dim),
        ("model.layers.0.mlp.gate_up_proj", 2 * inter_dim, h_dim),
        ("model.layers.0.mlp.down_proj", h_dim, inter_dim),
    ):
        q, s = _quant_w8(n, k)
        tensors[f"{name}.weight"] = q
        tensors[f"{name}.weight_scale"] = s
        manifest[name] = {"format": "w8g32", "group_size": 32, "shape": [n, k], "hadamard128": True}

    ov_path = tmp_path / "muse_decode_h128.safetensors"
    save_file(tensors, str(ov_path), metadata={"strix_overlay_version": "1", "manifest": json.dumps(manifest)})

    root = _FakeRoot()
    apply_dense_overlay(root, ov_path)
    layer = root.model.layers[0]

    # Reference outputs BEFORE enabling fused decode hook.
    pos = torch.arange(8, device=dev)
    x = (torch.randn((8, h_dim), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
    ref_h, ref_res = layer(pos, x, None)
    ref_attn_direct = layer.self_attn(positions=pos, hidden_states=x)
    ref_mlp_direct = layer.mlp(x)

    # Install hook and configure fusions.
    fake_mod = types.SimpleNamespace(MuseGlimmerDecoderLayer=_FakeDecLayer)
    mg_ov._install_h128_forward_hooks(fake_mod)
    mg_ov._configure_h128_decode_fusions(root)
    assert getattr(layer, "_strix_h128_fused", False) is True
    assert layer._strix_h128_attn_in is True
    assert layer._strix_h128_oproj is True
    assert layer._strix_h128_mlp_in is True
    assert layer._strix_h128_down is True

    # 1. Fused decoder layer must match unfused reference tightly across M=1, 8, 32.
    for m in (1, 8, 32):
        xm = (torch.randn((m, h_dim), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
        pm = torch.arange(m, device=dev)
        layer._strix_h128_fused = False
        rh, rr = layer(pm, xm, None)
        layer._strix_h128_fused = True
        fh, fr = layer(pm, xm, None)
        cos_h = torch.nn.functional.cosine_similarity(fh.float().flatten(), rh.float().flatten(), dim=0).item()
        cos_r = torch.nn.functional.cosine_similarity(fr.float().flatten(), rr.float().flatten(), dim=0).item()
        assert cos_h > 0.9999, f"M={m} fused h_post cosine too low: {cos_h:.6f}"
        assert cos_r > 0.9999, f"M={m} fused res_mid cosine too low: {cos_r:.6f}"
        torch.testing.assert_close(fh, rh, rtol=5e-2, atol=8e-2)
        torch.testing.assert_close(fr, rr, rtol=5e-2, atol=8e-2)

    # 2. Direct self_attn / mlp calls (used by NPU fallback) must remain bitwise identical!
    torch.testing.assert_close(
        layer.self_attn(positions=pos, hidden_states=x), ref_attn_direct, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(layer.mlp(x), ref_mlp_direct, rtol=0.0, atol=0.0)

    # 3. apply_prerotated(x_rot) must match apply(x) bitwise.
    x_rot = torch.empty_like(x)
    torch.ops.strix.hadamard128(x, x_rot)
    gu = layer.mlp.gate_up_proj
    torch.testing.assert_close(
        gu.quant_method.apply_prerotated(gu, x_rot, None),
        gu.quant_method.apply(gu, x, None),
        rtol=0.0,
        atol=0.0,
    )
