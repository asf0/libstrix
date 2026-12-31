# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for compressed-tensors W4A16/W8A16 NPU weight extraction in
qwen4/{npu,unsplit_npu,banks3_npu}.py and strix_vllm.npu helpers."""

from __future__ import annotations

import types

import pytest
import torch

from strix_vllm import npu
from strix_vllm.models.qwen4 import banks3_npu as b3
from strix_vllm.models.qwen4 import npu as q4
from strix_vllm.models.qwen4 import unsplit_npu as u4


def _pack_exllama_w4(q_u4: torch.Tensor) -> torch.Tensor:
    """Packs uint8 [N, K] values in 0..15 into ExLlama-shuffled int8 [N, K//2]."""
    n, k = q_u4.shape
    assert k % 8 == 0
    g = q_u4.to(torch.int32).view(n, k // 8, 8)
    # Output index 0..7 <- shifts [0, 16, 4, 20, 8, 24, 12, 28]
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=q_u4.device)
    packed_i32 = (g << shifts).sum(dim=-1, dtype=torch.int32)
    return packed_i32.view(torch.int8).reshape(n, k // 2).contiguous()


def _make_ct_w4(n: int, k: int, gs: int, device: str, *, with_zp: bool = False):
    gen = torch.Generator(device="cpu").manual_seed(11 + gs)
    q = torch.randint(0, 16, (n, k), dtype=torch.uint8, generator=gen).to(device)
    s_shape = (n,) if gs == 0 else (n, k // gs)
    s = (torch.rand(s_shape, generator=gen) * 0.02 + 1e-3).to(torch.bfloat16).to(device)
    mod = torch.nn.Module()
    mod.weight_packed = torch.nn.Parameter(_pack_exllama_w4(q), requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(s, requires_grad=False)
    if with_zp:
        mod.weight_zero_point = torch.nn.Parameter(torch.zeros((n, max(1, (k // max(gs, 1)) // 8)), dtype=torch.int32, device=device), requires_grad=False)
    if gs == 0:
        ref = ((q.float() - 8.0) * s.float().reshape(n, 1)).to(torch.bfloat16)
    else:
        ref = ((q.float().view(n, k // gs, gs) - 8.0) * s.float().reshape(n, k // gs, 1)).reshape(n, k).to(torch.bfloat16)
    return mod, ref


def _make_ct_w8(n: int, k: int, gs: int, device: str, *, pad_stride: bool = True):
    gen = torch.Generator(device="cpu").manual_seed(23 + gs)
    raw = torch.randint(0, 256, (n, k), dtype=torch.int32, generator=gen).to(device)
    w_q = torch.ops.strix.pack_w8_rows(raw) if pad_stride else raw.to(torch.uint8)
    s_shape = (n,) if gs == 0 else (n, k // gs)
    s = (torch.rand(s_shape, generator=gen) * 0.01 + 1e-4).to(torch.bfloat16).to(device)
    mod = torch.nn.Module()
    mod.weight_packed = torch.nn.Parameter(w_q, requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(s, requires_grad=False)
    if gs == 0:
        ref = ((raw.to(device).float() - 128.0) * s.float().reshape(n, 1)).to(torch.bfloat16)
    else:
        ref = ((raw.to(device).float().view(n, k // gs, gs) - 128.0) * s.float().reshape(n, k // gs, 1)).reshape(n, k).to(torch.bfloat16)
    return mod, ref


def _devices():
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("gs", [32, 64, 128])
def test_qwen4_w4a16_spec_and_dequant(device, gs):
    mod, ref = _make_ct_w4(64, 2048, gs, device)
    assert not hasattr(mod, "weight")
    assert q4._linear_spec(mod) == (64, 2048, "w4a16")
    assert q4._linear_n_out(mod) == 64
    assert not q4._is_bf16_linear(mod)
    got = q4._module_bf16_weight(mod)
    assert got.dtype == torch.bfloat16 and got.is_contiguous()
    assert torch.equal(got, ref)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("gs", [0, 32, 128])
def test_qwen4_w8a16_spec_and_dequant_padded(device, gs):
    mod, ref = _make_ct_w8(64, 2048, gs, device, pad_stride=True)
    assert not hasattr(mod, "weight")
    assert mod.weight_packed.stride(0) > 2048  # pack_w8_rows padded off 1 KiB cliff
    assert q4._linear_spec(mod) == (64, 2048, "w8a16")
    assert q4._linear_n_out(mod) == 64
    assert not q4._is_bf16_linear(mod)
    got = q4._module_bf16_weight(mod)
    assert got.dtype == torch.bfloat16 and got.is_contiguous()
    assert torch.equal(got, ref)


def test_qwen4_rejects_asymmetric_w4_and_fp8():
    mod_zp, _ = _make_ct_w4(32, 256, 32, "cpu", with_zp=True)
    assert q4._linear_spec(mod_zp) is None

    mod_fp8 = torch.nn.Module()
    mod_fp8.weight = torch.nn.Parameter(torch.zeros((32, 256), dtype=torch.float8_e4m3fn), requires_grad=False)
    mod_fp8.weight_scale_inv = torch.nn.Parameter(torch.ones((1, 2), dtype=torch.float32), requires_grad=False)
    assert q4._linear_spec(mod_fp8) is None


@pytest.mark.parametrize("device", _devices())
def test_qwen4_mixed_in_proj_and_half_out_proj(device):
    qkvz, ref_qkvz = _make_ct_w4(128, 2048, 32, device)
    ba = torch.nn.Module()
    ba.weight = torch.nn.Parameter(torch.randn((32, 2048), dtype=torch.bfloat16, device=device), requires_grad=False)

    layer = types.SimpleNamespace(
        layer_type="linear_attention",
        linear_attn=types.SimpleNamespace(in_proj_qkvz=qkvz, in_proj_ba=ba),
    )
    assert q4._projection_spec(layer) == (npu.GDN_IN, 160, 2048)
    shape, packed = q4._projection_weight(layer)
    assert shape == npu.GDN_IN and isinstance(packed, torch.Tensor) and packed.dtype == torch.bfloat16
    assert torch.equal(packed, torch.cat([ref_qkvz, ba.weight], dim=0))

    # Unsplit helpers: _pack_mods_weight + 2-half _half_weight on K=4096 out_proj
    assert torch.equal(u4._pack_mods_weight((qkvz, ba)), packed)

    out_w4, ref_out4 = _make_ct_w4(64, 4096, 32, device)
    assert torch.equal(u4._half_weight(out_w4, 0, 2048), ref_out4[:, :2048])
    assert torch.equal(u4._half_weight(out_w4, 1, 2048), ref_out4[:, 2048:])

    out_w8, ref_out8 = _make_ct_w8(64, 4096, 128, device, pad_stride=True)
    assert torch.equal(u4._half_weight(out_w8, 0, 2048), ref_out8[:, :2048])
    assert torch.equal(u4._half_weight(out_w8, 1, 2048), ref_out8[:, 2048:])


@pytest.mark.parametrize("device", _devices())
def test_qwen4_3chunk_k6144_out_proj_and_chunk_x(device):
    """Flash-Next K=6144 out_proj/o_proj on rt_k=2560 splits into 3 chunks (2560+2560+1024 zero-padded)."""
    out_w8, ref_out8 = _make_ct_w8(64, 6144, 128, device, pad_stride=True)
    layer = types.SimpleNamespace(
        layer_type="linear_attention",
        linear_attn=types.SimpleNamespace(out_proj=out_w8),
    )
    assert u4._out_proj_mod(layer, 2560, 14080) == (out_w8, 3)

    c0 = u4._half_weight(out_w8, 0, 2560)
    c1 = u4._half_weight(out_w8, 1, 2560)
    c2 = u4._half_weight(out_w8, 2, 2560)
    assert c0.shape == (64, 2560) and torch.equal(c0, ref_out8[:, :2560])
    assert c1.shape == (64, 2560) and torch.equal(c1, ref_out8[:, 2560:5120])
    # Tail remainder 1024 is a native NPU K width -> zero-pad eliminated.
    assert c2.shape == (64, 1024) and torch.equal(c2, ref_out8[:, 5120:6144])

    # Activation chunking: native tail chunk 2 returns [32, 1024] without padding
    x = torch.randn((32, 6144), dtype=torch.bfloat16, device=device)
    pad_buf = torch.zeros((64, 2560), dtype=torch.bfloat16, device=device)
    x2_buf = u4._chunk_x(x, 32, 2, 2560, pad_buf, 1024)
    x2_pad = u4._chunk_x(x, 32, 2, 2560)
    assert x2_buf.shape == (32, 1024)
    assert torch.equal(x2_buf, x2_pad)
    assert torch.equal(x2_buf, x[:, 5120:6144])

    # Non-native remainder (< 512, e.g. 256) still uses zero-padded scratch buffer
    x_small = torch.randn((32, 5376), dtype=torch.bfloat16, device=device)
    xs_buf = u4._chunk_x(x_small, 32, 2, 2560, pad_buf, 256)
    xs_pad = u4._chunk_x(x_small, 32, 2, 2560)
    assert xs_buf.shape == (32, 2560)
    assert torch.equal(xs_buf, xs_pad)
    assert torch.equal(xs_buf[:, :256], x_small[:, 5120:5376])
    assert torch.all(xs_buf[:, 256:] == 0)

    # Sum of 3 chunks (2560 + 2560 + native 1024) matches full matmul
    full = torch.mm(x.float(), ref_out8.float().t())
    parts = (
        torch.mm(u4._chunk_x(x, 32, 0, 2560).float(), c0.float().t())
        + torch.mm(u4._chunk_x(x, 32, 1, 2560).float(), c1.float().t())
        + torch.mm(x2_buf.float(), c2.float().t())
    )
    assert torch.allclose(parts, full, atol=1e-3, rtol=1e-3)


def test_unsplit_run_linear_tail_on_quant_module():
    class DummyQuant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight_packed = torch.nn.Parameter(torch.zeros((16, 128), dtype=torch.uint8), requires_grad=False)
            self.weight_scale = torch.nn.Parameter(torch.ones((16, 1), dtype=torch.bfloat16), requires_grad=False)

        def forward(self, x):
            return torch.full((x.shape[0], 16), 3.0, dtype=x.dtype, device=x.device), None

    mod = DummyQuant()
    out_tail = torch.empty((4, 16), dtype=torch.bfloat16)
    u4._run_linear_tail(mod, torch.zeros((4, 128), dtype=torch.bfloat16), out_tail)
    assert torch.all(out_tail == 3.0)


def _make_overlay_w8(
    n: int, k: int, gs: int, device: str, *, h128: bool = True, pad_stride: bool = True
):
    gen = torch.Generator(device="cpu").manual_seed(71 + gs + (100 if h128 else 0))
    raw = torch.randint(0, 256, (n, k), dtype=torch.int32, generator=gen).to(device)
    w_q = torch.ops.strix.pack_w8_rows(raw) if pad_stride else raw.to(torch.uint8)
    s = (torch.rand((n, k // gs), generator=gen) * 0.01 + 1e-4).to(torch.bfloat16).to(device)
    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(w_q, requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(s, requires_grad=False)
    mod._strix_overlay_kind = "w8g128" if gs == 128 else "w8g32"
    mod._strix_hadamard128 = h128
    ref_stored = (
        (raw.to(device).float().view(n, k // gs, gs) - 128.0)
        * s.float().reshape(n, k // gs, 1)
    ).reshape(n, k).to(torch.bfloat16)
    return mod, ref_stored


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("gs", [32, 128])
def test_qwen4_overlay_w8_h128_pack_and_half_weights(device, gs):
    """Baked `_strix_overlay_kind` + `_strix_hadamard128=True` mixed with un-rotated
    BF16 `in_proj_ba` aligns cleanly in both H128 (`keep_h128=True`) and un-rotated
    (`keep_h128=False`) spaces, plus 2-chunk and 3-chunk `out_proj` slicing."""
    qkvz, ref_stored = _make_overlay_w8(128, 2048, gs, device, h128=True, pad_stride=True)
    ba = torch.nn.Module()
    ba.weight = torch.nn.Parameter(
        (torch.randn((32, 2048), dtype=torch.bfloat16, device=device) * 0.05),
        requires_grad=False,
    )
    want_kind = "w8g128" if gs == 128 else "w8g32"
    assert q4._linear_spec(qkvz) == (128, 2048, want_kind)
    assert not q4._is_bf16_linear(qkvz)

    # keep_h128=True: baked H128 qkvz is NOT rotated; un-rotated BF16 ba IS rotated once.
    packed_h = u4._pack_mods_weight((qkvz, ba), keep_h128=True)
    assert torch.equal(packed_h[:128], ref_stored)
    assert torch.equal(packed_h[128:], npu.rotate_bf16(ba.weight, 1))

    # keep_h128=False: baked H128 qkvz IS un-rotated (H^2 = I); ba stays untouched.
    packed_u = u4._pack_mods_weight((qkvz, ba), keep_h128=False)
    assert torch.equal(packed_u[:128], npu.rotate_bf16(ref_stored, 1))
    assert torch.equal(packed_u[128:], ba.weight)

    # End-to-end linear equivalence: H128(x) @ packed_h.T == x @ packed_u.T.
    x = (torch.randn((16, 2048), dtype=torch.bfloat16, device=device) * 0.2).contiguous()
    y_h = npu.rotate_bf16(x, 1).float() @ packed_h.float().t()
    y_u = x.float() @ packed_u.float().t()
    torch.testing.assert_close(y_h, y_u, atol=5e-2, rtol=2e-2)

    # 2-chunk K=4096 (Qwen4-35B) and 3-chunk K=6144 (Flash-Next) out_proj slicing
    out2, ref2 = _make_overlay_w8(64, 4096, gs, device, h128=True, pad_stride=True)
    assert torch.equal(u4._half_weight(out2, 0, 2048, keep_h128=True), ref2[:, :2048])
    assert torch.equal(u4._half_weight(out2, 1, 2048, keep_h128=True), ref2[:, 2048:])
    assert torch.equal(
        u4._half_weight(out2, 0, 2048, keep_h128=False),
        npu.rotate_bf16(ref2[:, :2048], 1),
    )

    out3, ref3 = _make_overlay_w8(64, 6144, gs, device, h128=True, pad_stride=True)
    c2_h = u4._half_weight(out3, 2, 2560, keep_h128=True)
    assert c2_h.shape == (64, 1024)
    assert torch.equal(c2_h, ref3[:, 5120:6144])
    c2_u = u4._half_weight(out3, 2, 2560, keep_h128=False)
    assert c2_u.shape == (64, 1024)
    assert torch.equal(c2_u, npu.rotate_bf16(ref3[:, 5120:6144], 1))

    # Native K=512 shared_expert.down_proj spec detection
    sh_dn, _ = _make_overlay_w8(2048, 512, gs, device, h128=True, pad_stride=True)
    sh_dummy = types.SimpleNamespace(down_proj=sh_dn)
    assert u4._shared_down_spec(sh_dummy, 16800) == (2048, 512)
    sh_small = types.SimpleNamespace(down_proj=_make_overlay_w8(2048, 256, gs, device)[0])
    assert u4._shared_down_spec(sh_small, 16800) is None


def test_qwen4_banks3_hadamard_default_mode(monkeypatch):
    monkeypatch.delenv("STRIX_NPU_QWEN4_HADAMARD", raising=False)
    assert b3.hadamard_mode() == 2
    assert b3.hadamard_mode(default_mode=1) == 1
    monkeypatch.setenv("STRIX_NPU_QWEN4_HADAMARD", "2")
    assert b3.hadamard_mode(default_mode=1) == 2
    monkeypatch.setenv("STRIX_NPU_QWEN4_HADAMARD", "0")
    assert b3.hadamard_mode(default_mode=1) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen4_overlay_lut16_w5_spec_and_dequant():
    # Minimal CUDA check for lut16g32 and w5g32 baked overlay extraction in qwen4/npu.py
    n, k = 32, 256
    w_lut = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
    s_lut = (torch.rand((n, k // 32), dtype=torch.bfloat16, device="cuda") * 0.05 + 1e-3)
    m_lut = torch.nn.Module()
    m_lut.weight = torch.nn.Parameter(w_lut, requires_grad=False)
    m_lut.weight_scale = torch.nn.Parameter(s_lut, requires_grad=False)
    m_lut._strix_overlay_kind = "lut16g32"
    m_lut._strix_hadamard128 = True
    assert q4._linear_spec(m_lut) == (n, k, "lut16")
    got_lut = q4._module_bf16_weight(m_lut, keep_h128=True)
    ref_lut = torch.ops.strix.lut16_dequant(w_lut, s_lut)
    assert torch.equal(got_lut, ref_lut)

    w_w5 = torch.randint(0, 256, (n, (k // 8) * 5), dtype=torch.uint8, device="cuda")
    s_w5 = (torch.rand((n, k // 32), dtype=torch.bfloat16, device="cuda") * 0.05 + 1e-3)
    m_w5 = torch.nn.Module()
    m_w5.weight = torch.nn.Parameter(w_w5, requires_grad=False)
    m_w5.weight_scale = torch.nn.Parameter(s_w5, requires_grad=False)
    m_w5._strix_overlay_kind = "w5g32"
    m_w5._strix_hadamard128 = True
    assert q4._linear_spec(m_w5) == (n, k, "w5")
    got_w5 = q4._module_bf16_weight(m_w5, keep_h128=True)
    ref_w5 = torch.ops.strix.w5_dequant(w_w5, s_w5)
    assert torch.equal(got_w5, ref_w5)
