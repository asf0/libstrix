# SPDX-License-Identifier: GPL-3.0-only
"""CPU unit tests for Gemma-4 XDNA2 NPU prefill helpers, mode detection, and gating."""

from __future__ import annotations

import types

import pytest
import torch

from strix_vllm import npu as strix_npu
from strix_vllm.models.gemma4 import npu as gemma4_npu


def _cfg(**kwargs):
    return types.SimpleNamespace(**kwargs)


# ---------------------------------------------------------------------------
# Gating & target parsing
# ---------------------------------------------------------------------------


def test_enabled_gating(monkeypatch):
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    # Auto-enabled when /dev/accel/accel0 is usable; off when unavailable unless forced.
    monkeypatch.setattr(strix_npu, "unavailable", lambda: "no /dev/accel/accel0")
    assert not gemma4_npu.enabled()

    monkeypatch.setattr(strix_npu, "unavailable", lambda: None)
    assert gemma4_npu.enabled()

    monkeypatch.setattr(strix_npu, "unavailable", lambda: "no /dev/accel/accel0")
    monkeypatch.setenv("STRIX_ENABLE", "npu")
    assert gemma4_npu.enabled()

    monkeypatch.setenv("STRIX_ENABLE", "dense_w8,npu")
    assert gemma4_npu.enabled()

    # STRIX_DISABLE=npu or all always overrides STRIX_ENABLE=npu.
    monkeypatch.setenv("STRIX_DISABLE", "npu")
    assert not gemma4_npu.enabled()

    monkeypatch.setenv("STRIX_DISABLE", "all")
    assert not gemma4_npu.enabled()


def test_targets_parsing():
    assert gemma4_npu.targets("") == frozenset(("gate_up",))
    assert gemma4_npu.targets("gate_up") == frozenset(("gate_up",))
    assert gemma4_npu.targets("gate_up, down") == frozenset(("gate_up", "down"))
    assert gemma4_npu.targets("gate_up,down,qkv,o_proj") == frozenset(
        ("gate_up", "down", "qkv", "o_proj")
    )
    assert gemma4_npu.targets("down") == frozenset(("down",))
    with pytest.raises(ValueError, match="STRIX_NPU_GEMMA4"):
        gemma4_npu.targets("gate_up,bogus")


def test_hadamard_and_gu_chunk_defaults(monkeypatch):
    monkeypatch.delenv("STRIX_NPU_GEMMA4_HADAMARD", raising=False)
    monkeypatch.delenv("STRIX_NPU_GEMMA4_GU_CHUNK", raising=False)
    # Default rht2_bf16 (2) to crush Gemma-4 activation outliers; explicit 0 turns off.
    assert gemma4_npu.hadamard_mode() == 2
    assert gemma4_npu.hadamard_mode("", default_mode=1) == 1
    assert gemma4_npu.hadamard_mode("") == 2
    assert gemma4_npu.hadamard_mode("0") == 0
    assert gemma4_npu.hadamard_mode("1") == 1
    assert gemma4_npu.hadamard_mode("2") == 2
    monkeypatch.setenv("STRIX_NPU_GEMMA4_HADAMARD", "0")
    assert gemma4_npu.hadamard_mode(default_mode=1) == 0

    # Default unchunked GPU gate_up (0); 1 enables K-chunked mm+addmm A/B.
    assert not gemma4_npu.gu_chunk_enabled()
    assert not gemma4_npu.gu_chunk_enabled("")
    assert not gemma4_npu.gu_chunk_enabled("0")
    assert gemma4_npu.gu_chunk_enabled("1")
    monkeypatch.setenv("STRIX_NPU_GEMMA4_GU_CHUNK", "1")
    assert gemma4_npu.gu_chunk_enabled()


# ---------------------------------------------------------------------------
# Mode detection & chunk math
# ---------------------------------------------------------------------------


def test_detect_mode_31b_26b_e4b():
    # Mode A: Dense 31B (nested text_config like Gemma4ForConditionalGeneration).
    cfg_31b = _cfg(
        text_config=_cfg(
            hidden_size=5376,
            intermediate_size=21504,
            num_hidden_layers=60,
            num_kv_shared_layers=0,
            num_experts=None,
        )
    )
    m_a = gemma4_npu.detect_mode(cfg_31b)
    assert m_a is not None
    assert m_a.name == "dense_31b"
    assert m_a.k_chunk == 2688
    assert strix_npu.valid_k(m_a.k_chunk)
    assert m_a.banks == 2
    assert m_a.gu_chunks == 2 and m_a.gu_pad_k == 0
    assert m_a.dn_chunks == 8 and m_a.dn_waves == 4 and m_a.dn_pad_k == 0
    assert m_a.dn_gpu_chunks == 4
    assert m_a.default_gu_cols == 16800
    assert m_a.default_dn_cols == 2400
    assert not m_a.is_moe

    # Mode B: MoE 26B-A4B (flat text config).
    cfg_26b = _cfg(
        hidden_size=2816,
        intermediate_size=2112,
        num_hidden_layers=30,
        num_experts=128,
        top_k_experts=8,
        moe_intermediate_size=704,
    )
    m_b = gemma4_npu.detect_mode(cfg_26b)
    assert m_b is not None
    assert m_b.name == "moe_26b"
    assert m_b.k_chunk == 2816
    assert strix_npu.valid_k(m_b.k_chunk)
    assert m_b.banks == 3
    assert m_b.gu_chunks == 1 and m_b.gu_pad_k == 0
    assert m_b.default_gu_cols == 4224
    assert m_b.default_dn_cols == 2816
    assert m_b.dn_chunks == 1 and m_b.dn_waves == 1 and m_b.dn_pad_k == 704
    assert m_b.is_moe

    # Mode C: Dense Bolt-E4B (KV-shared + PLE).
    cfg_e4b = _cfg(
        text_config=_cfg(
            hidden_size=2560,
            intermediate_size=10240,
            num_hidden_layers=42,
            num_kv_shared_layers=18,
            hidden_size_per_layer_input=256,
            num_experts=None,
        )
    )
    m_c = gemma4_npu.detect_mode(cfg_e4b)
    assert m_c is not None
    assert m_c.name == "dense_e4b"
    assert m_c.k_chunk == 2560
    assert strix_npu.valid_k(m_c.k_chunk)
    assert m_c.banks == 2
    assert m_c.gu_chunks == 1 and m_c.gu_pad_k == 0
    assert m_c.dn_chunks == 4 and m_c.dn_waves == 2 and m_c.dn_pad_k == 0
    assert m_c.dn_gpu_chunks == 2
    assert m_c.default_gu_cols == 9600
    assert m_c.default_dn_cols == 1200
    assert not m_c.is_moe

    # Unknown geometry returns None.
    assert gemma4_npu.detect_mode(_cfg(hidden_size=1536, intermediate_size=6144)) is None
    assert gemma4_npu.detect_mode(None) is None


def test_native_chunk_k():
    # Exact multiples stay at k_chunk.
    assert gemma4_npu.native_chunk_k(5376, 2688) == 2688
    assert gemma4_npu.native_chunk_k(21504, 2688) == 2688
    assert gemma4_npu.native_chunk_k(10240, 2560) == 2560
    # Narrower K rounds up to nearest native multiple of 128 (>= 512).
    assert gemma4_npu.native_chunk_k(2112, 2816) == 2176
    assert gemma4_npu.native_chunk_k(768, 2816) == 768
    assert gemma4_npu.native_chunk_k(512, 2048) == 512
    assert gemma4_npu.native_chunk_k(384, 2048) == 512
    # Wider K not divisible by k_chunk selects largest native divisor <= k_chunk.
    assert gemma4_npu.native_chunk_k(4096, 2816) == 2048
    assert gemma4_npu.native_chunk_k(8192, 2816) == 2048
    assert gemma4_npu.native_chunk_k(8192, 2688) == 2048
    assert gemma4_npu.native_chunk_k(16384, 2688) == 2048


def test_chunk_math_and_col_resolution():
    # Exact zero-pad fits for all three Gemma-4 modes (+ double-wide E4B).
    assert gemma4_npu.gu_chunk_plan(5376, 2688) == (2, 0)
    assert gemma4_npu.gu_chunk_plan(2816, 2816) == (1, 0)
    assert gemma4_npu.gu_chunk_plan(2560, 2560) == (1, 0)

    assert gemma4_npu.down_chunk_plan(21504, 2688, 2) == (8, 4, 0, 4)
    assert gemma4_npu.down_chunk_plan(10240, 2560, 2) == (4, 2, 0, 2)
    assert gemma4_npu.down_chunk_plan(20480, 2560, 2) == (8, 4, 0, 4)

    # Padded case sanity check (skips empty trailing chunks).
    assert gemma4_npu.gu_chunk_plan(3000, 2560) == (2, 2120)
    assert gemma4_npu.down_chunk_plan(6000, 2560, 2) == (3, 2, 1680, 2)

    m_a = gemma4_npu.detect_mode(_cfg(hidden_size=5376, intermediate_size=21504))
    m_b = gemma4_npu.detect_mode(
        _cfg(hidden_size=2816, intermediate_size=2112, num_experts=128)
    )
    m_c = gemma4_npu.detect_mode(_cfg(hidden_size=2560, intermediate_size=10240))
    assert m_a is not None and m_b is not None and m_c is not None

    assert gemma4_npu.resolve_npu_cols(m_a, "", "") == (16800, 2400)
    assert gemma4_npu.resolve_npu_cols(m_a, "", "", quantized=True) == (16800, 2400)
    assert gemma4_npu.resolve_npu_cols(m_a, "14400", "1200") == (14400, 1200)
    assert gemma4_npu.resolve_npu_cols(m_a, "22800", "2400") == (22800, 2400)
    assert gemma4_npu.resolve_npu_cols(m_b, "9600", "1200") == (4224, 1200)
    assert gemma4_npu.resolve_npu_cols(m_b, "", "0") == (4224, 0)
    assert gemma4_npu.resolve_npu_cols(m_b, "", "") == (4224, 2816)
    assert gemma4_npu.resolve_npu_cols(m_c, "", "") == (9600, 1200)

    assert gemma4_npu.resolve_attn_npu_cols(m_a, "", "", quantized=False) == (0, 0)
    assert gemma4_npu.resolve_attn_npu_cols(m_a, "", "", quantized=True) == (6000, 2400)
    assert gemma4_npu.resolve_attn_npu_cols(m_b, "", "", quantized=False) == (3600, 0)
    assert gemma4_npu.resolve_attn_npu_cols(m_b, "4800", "1200") == (4800, 1200)
    assert gemma4_npu.resolve_attn_npu_cols(m_c, "", "", quantized=False) == (0, 0)
    assert gemma4_npu.resolve_attn_npu_cols(m_c, "", "", quantized=True) == (0, 0)
    assert gemma4_npu.resolve_attn_npu_cols(m_c, "1200", "1200", quantized=True) == (1200, 1200)

    with pytest.raises(ValueError, match="STRIX_NPU_GEMMA4_GU_COLS"):
        gemma4_npu.resolve_npu_cols(m_a, "1000", "")
    with pytest.raises(ValueError, match="STRIX_NPU_GEMMA4_GU_COLS"):
        gemma4_npu.resolve_npu_cols(m_a, "34800", "")
    with pytest.raises(ValueError, match="STRIX_NPU_GEMMA4_DOWN_COLS"):
        gemma4_npu.resolve_npu_cols(m_c, "", "3600")  # >= H=2560
    with pytest.raises(ValueError, match="STRIX_NPU_GEMMA4_QKV_COLS"):
        gemma4_npu.resolve_attn_npu_cols(m_a, "1000", "")
    with pytest.raises(ValueError, match="STRIX_NPU_GEMMA4_OPROJ_COLS"):
        gemma4_npu.resolve_attn_npu_cols(m_a, "", "6000")


def test_pick_prog():
    sizes = (1024, 2048, 4096, 8192)
    assert gemma4_npu._pick_prog(1024, sizes) == 1024
    assert gemma4_npu._pick_prog(1500, sizes) == 2048
    assert gemma4_npu._pick_prog(4096, sizes) == 4096
    assert gemma4_npu._pick_prog(12000, sizes) == 8192
    assert gemma4_npu._pick_prog(0, sizes) is None
    assert gemma4_npu._pick_prog(1024, ()) is None


# ---------------------------------------------------------------------------
# Weight spec & CPU extraction (bf16, fp8, ct_w4g32, ct_w8g128)
# ---------------------------------------------------------------------------


def _pack_ct_w4_exllama(q_int4: torch.Tensor) -> torch.Tensor:
    """Pack uint4b8 nibbles [N, K] (values 0..15) into ExLlama-shuffled int8 [N, K//2]."""
    n, k = q_int4.shape
    assert k % 8 == 0
    g8 = q_int4.to(torch.int32).view(n, k // 8, 8)
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32)
    packed_i32 = (g8 << shifts).sum(dim=-1, dtype=torch.int32)
    return packed_i32.contiguous().view(torch.int8).reshape(n, k // 2)


def test_weight_spec_and_extract_bf16():
    torch.manual_seed(1)
    n, k = 32, 64
    w = torch.randn((n, k), dtype=torch.bfloat16)
    mod = _cfg(weight=w, bias=None)
    assert gemma4_npu._linear_spec(mod, expected_n=n, expected_k=k) == (n, k, "bf16")
    assert gemma4_npu._linear_spec(mod, expected_n=n, expected_k=k + 1) is None

    head = gemma4_npu._extract_bf16_rows(mod, "bf16", 0, 12)
    tail = gemma4_npu._extract_bf16_rows(mod, "bf16", 12, n)
    assert head.shape == (12, k) and head.dtype == torch.bfloat16
    torch.testing.assert_close(head, w[:12], atol=0, rtol=0)
    torch.testing.assert_close(tail, w[12:], atol=0, rtol=0)


@pytest.mark.parametrize("scale_kind", ["per_tensor", "per_channel", "block_128"])
def test_weight_spec_and_extract_fp8(scale_kind):
    torch.manual_seed(2)
    n, k = 300, 256
    w_fp8 = (torch.randn((n, k)) * 0.5).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
    if scale_kind == "per_tensor":
        s = torch.tensor([0.25], dtype=torch.float32)
        ref = (w_fp8.float() * s).to(torch.bfloat16)
        mod = _cfg(weight=w_fp8, weight_scale=s, bias=None)
    elif scale_kind == "per_channel":
        s = torch.linspace(0.1, 0.9, n, dtype=torch.float32)
        ref = (w_fp8.float() * s.reshape(n, 1)).to(torch.bfloat16)
        mod = _cfg(weight=w_fp8, weight_scale=s, bias=None)
    else:
        bn, bk = (n + 127) // 128, k // 128  # (3, 2)
        s = torch.linspace(0.1, 0.6, bn * bk, dtype=torch.float32).reshape(bn, bk)
        s_full = s.repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)
        ref = (w_fp8.float() * s_full).to(torch.bfloat16)
        mod = _cfg(weight=w_fp8, weight_scale_inv=s, bias=None)

    assert gemma4_npu._linear_spec(mod, expected_n=n, expected_k=k) == (n, k, "fp8")

    # Non-128-aligned split boundary (like 16800 / 2400 on Gemma-4 31B).
    split = 160
    head = gemma4_npu._extract_bf16_rows(mod, "fp8", 0, split)
    tail = gemma4_npu._extract_bf16_rows(mod, "fp8", split, n)
    assert head.shape == (split, k) and head.dtype == torch.bfloat16
    assert tail.shape == (n - split, k) and tail.dtype == torch.bfloat16
    torch.testing.assert_close(head, ref[:split], atol=0, rtol=0)
    torch.testing.assert_close(tail, ref[split:], atol=0, rtol=0)


def test_weight_spec_and_extract_ct_w4g32():
    torch.manual_seed(3)
    n, k, gs = 48, 128, 32
    q_nib = torch.randint(0, 16, (n, k), dtype=torch.int32)
    w_q = _pack_ct_w4_exllama(q_nib)
    w_s = (torch.rand((n, k // gs), dtype=torch.float32) * 0.2 + 0.05).to(torch.bfloat16)
    mod = _cfg(weight_packed=w_q, weight_scale=w_s, bias=None)

    assert gemma4_npu._linear_spec(mod, expected_n=n, expected_k=k) == (
        n,
        k,
        "ct_w4g32",
    )

    ref = (
        (q_nib.float() - 8.0).view(n, k // gs, gs)
        * w_s.float().view(n, k // gs, 1)
    ).reshape(n, k).to(torch.bfloat16)

    head = gemma4_npu._extract_bf16_rows(mod, "ct_w4g32", 0, 20)
    tail = gemma4_npu._extract_bf16_rows(mod, "ct_w4g32", 20, n)
    assert head.shape == (20, k) and head.dtype == torch.bfloat16
    torch.testing.assert_close(head, ref[:20], atol=0, rtol=0)
    torch.testing.assert_close(tail, ref[20:], atol=0, rtol=0)


def test_weight_spec_and_extract_ct_w8g128():
    torch.manual_seed(4)
    n, k, gs = 40, 256, 128
    w_q = torch.randint(0, 256, (n, k), dtype=torch.uint8)
    w_s = (torch.rand((n, k // gs), dtype=torch.float32) * 0.05 + 0.01).to(
        torch.bfloat16
    )
    mod = _cfg(weight_packed=w_q, weight_scale=w_s, bias=None)

    assert gemma4_npu._linear_spec(mod, expected_n=n, expected_k=k) == (
        n,
        k,
        "ct_w8g128",
    )

    ref = (
        (w_q.float() - 128.0).view(n, k // gs, gs)
        * w_s.float().view(n, k // gs, 1)
    ).reshape(n, k).to(torch.bfloat16)

    head = gemma4_npu._extract_bf16_rows(mod, "ct_w8g128", 0, 16)
    tail = gemma4_npu._extract_bf16_rows(mod, "ct_w8g128", 16, n)
    assert head.shape == (16, k) and head.dtype == torch.bfloat16
    torch.testing.assert_close(head, ref[:16], atol=0, rtol=0)
    torch.testing.assert_close(tail, ref[16:], atol=0, rtol=0)


def test_gemma4_plugin_registers_npu():
    from strix_vllm.models.gemma4 import PLUGIN

    assert PLUGIN.name == "gemma4"
    assert PLUGIN.register_npu is not None
