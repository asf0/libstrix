# SPDX-License-Identifier: GPL-3.0-only
"""CPU unit tests for Muse-Glimmer-1.5 XDNA2 NPU prefill helpers and validation."""

from __future__ import annotations

import json
import types

import pytest
import torch

from strix_vllm import npu as strix_npu
from strix_vllm.models.muse_glimmer import npu as mg_npu


def _make_bf16(n: int, k: int) -> torch.nn.Module:
    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(
        torch.zeros((n, k), dtype=torch.bfloat16), requires_grad=False
    )
    return mod


def _make_fq4(n: int, k: int) -> torch.nn.Module:
    mod = torch.nn.Module()
    mod._strix_fq4_hip = True
    mod.weight_packed = torch.nn.Parameter(
        torch.zeros((n, k // 2), dtype=torch.uint8), requires_grad=False
    )
    mod._strix_so_row = torch.zeros((n, 1), dtype=torch.bfloat16)
    return mod


def _make_ct_w4(n: int, k: int, gs: int, *, with_zp: bool = False) -> torch.nn.Module:
    mod = torch.nn.Module()
    mod.weight_packed = torch.nn.Parameter(
        torch.zeros((n, k // 2), dtype=torch.int8), requires_grad=False
    )
    mod.weight_scale = torch.nn.Parameter(
        torch.ones((n, k // gs), dtype=torch.bfloat16), requires_grad=False
    )
    if with_zp:
        mod.weight_zero_point = torch.nn.Parameter(
            torch.zeros((n, max(1, (k // gs) // 8)), dtype=torch.int32),
            requires_grad=False,
        )
    return mod


def _make_ct_w8(n: int, k: int, gs: int) -> torch.nn.Module:
    mod = torch.nn.Module()
    mod.weight_packed = torch.nn.Parameter(
        torch.zeros((n, k), dtype=torch.uint8), requires_grad=False
    )
    mod.weight_scale = torch.nn.Parameter(
        torch.ones((n, k // gs), dtype=torch.bfloat16), requires_grad=False
    )
    return mod


def _make_overlay(n: int, k: int, overlay_kind: str) -> torch.nn.Module:
    mod = torch.nn.Module()
    mod._strix_overlay_kind = overlay_kind
    if overlay_kind == "lut16g32":
        w_cols, s_cols = k // 2, k // 32
    elif overlay_kind == "w5g32":
        w_cols, s_cols = (k // 8) * 5, k // 32
    elif overlay_kind == "w8g32":
        w_cols, s_cols = k, k // 32
    elif overlay_kind == "w8g128":
        w_cols, s_cols = k, k // 128
    else:
        raise ValueError(overlay_kind)
    mod.weight = torch.nn.Parameter(
        torch.zeros((n, w_cols), dtype=torch.uint8), requires_grad=False
    )
    mod.weight_scale = torch.nn.Parameter(
        torch.ones((n, s_cols), dtype=torch.bfloat16), requires_grad=False
    )
    return mod


def test_linear_kind_supported_formats():
    n, k = 128, 6656
    assert mg_npu._linear_kind(_make_bf16(n, k), n, k) == "bf16"
    assert mg_npu._linear_kind(_make_fq4(n, k), n, k) == "fq4"
    assert mg_npu._linear_kind(_make_ct_w4(n, k, 32), n, k) == "ct_w4g32"
    assert mg_npu._linear_kind(_make_ct_w8(n, k, 128), n, k) == "ct_w8g128"
    assert mg_npu._linear_kind(_make_overlay(n, k, "w5g32"), n, k) == "w5"
    assert mg_npu._linear_kind(_make_overlay(n, k, "lut16g32"), n, k) == "lut16"
    assert mg_npu._linear_kind(_make_overlay(n, k, "w8g32"), n, k) == "w8g32"
    assert mg_npu._linear_kind(_make_overlay(n, k, "w8g128"), n, k) == "w8g128"


def test_linear_kind_rejects_mismatched_and_unsupported():
    n, k = 128, 6656
    assert mg_npu._linear_kind(None, n, k) is None
    assert mg_npu._linear_kind(_make_bf16(n + 16, k), n, k) is None
    assert mg_npu._linear_kind(_make_fq4(n, k - 64), n, k) is None
    assert mg_npu._linear_kind(_make_ct_w4(n, k, 32, with_zp=True), n, k) is None

    fp8_mod = torch.nn.Module()
    fp8_mod.weight = torch.nn.Parameter(
        torch.zeros((n, k), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    assert mg_npu._linear_kind(fp8_mod, n, k) is None


def test_chunked_gate_up_mm_parity():
    gen = torch.Generator(device="cpu").manual_seed(42)
    rows, n_npu, n_gpu, k = 16, 24, 64, mg_npu._K_FULL  # K = 6656
    x = (torch.randn((rows, k), generator=gen) * 0.05).to(torch.bfloat16)
    w = (torch.randn((n_gpu, k), generator=gen) * 0.05).to(torch.bfloat16)

    ref = torch.mm(x, w.t())

    # Default 2-chunk split (chunk_k=3328 -> 0:3328 mm + 3328:6656 addmm) into a
    # strided destination slice matching gate_up[:, n_npu:].
    buf = torch.full((rows, n_npu + n_gpu), -7.0, dtype=torch.bfloat16)
    out_2 = mg_npu._chunked_mm_t(x, w, buf[:, n_npu:], chunk_k=3328)
    assert out_2.data_ptr() == buf[:, n_npu:].data_ptr()
    assert torch.all(buf[:, :n_npu] == -7.0)
    assert torch.allclose(out_2.float(), ref.float(), atol=5e-2, rtol=1e-2)

    # Exact float32 parity across 2-chunk and uneven 4-chunk splits.
    xf = x.float()
    wf = w.float()
    ref_f = torch.mm(xf, wf.t())
    out_f2 = torch.empty_like(ref_f)
    mg_npu._chunked_mm_t(xf, wf, out_f2, chunk_k=3328)
    assert torch.allclose(out_f2, ref_f, atol=1e-4, rtol=1e-4)

    out_f4 = torch.empty_like(ref_f)
    mg_npu._chunked_mm_t(xf, wf, out_f4, chunk_k=2000)
    assert torch.allclose(out_f4, ref_f, atol=1e-4, rtol=1e-4)

    # chunk_k=0 disables chunking and matches monolithic torch.mm bitwise.
    out_unchunked = torch.empty_like(ref)
    mg_npu._chunked_mm_t(x, w, out_unchunked, chunk_k=0)
    assert torch.equal(out_unchunked, ref)


def test_down_and_gateup_col_validation_bounds(monkeypatch):
    # down_proj total N = 6656 -> valid multiples of 1200 are 1200..6000 only.
    assert mg_npu._MAX_DOWN_NPU == 6000
    for ok in (1200, 2400, 3600):
        assert mg_npu._valid_qkv_cols(ok)
    for bad in (-1200, 0, 600, 1800, 4800):
        assert not mg_npu._valid_qkv_cols(bad)
    for ok in (1200, 2400, 3600, 4800, 6000):
        assert mg_npu._valid_down_cols(ok)
        assert mg_npu._valid_oproj_cols(ok)
    for bad in (-1200, 0, 600, 1800, 6656, 7200, 12000, 16800):
        assert not mg_npu._valid_down_cols(bad)
        assert not mg_npu._valid_oproj_cols(bad)

    for ok in (1200, 2400, 12000, 16800):
        assert mg_npu._valid_gateup_cols(ok)
    for bad in (-1200, 0, 600, 1800, 18000):
        assert not mg_npu._valid_gateup_cols(bad)

    # Verify _open() rejects _N_DOWN_NPU > 6000 (e.g. 7200) cleanly on CPU.
    monkeypatch.setattr(strix_npu, "util_blocks", lambda: None)
    monkeypatch.setattr(strix_npu, "unavailable", lambda: None)
    monkeypatch.setattr(mg_npu, "_N_GATE_UP_NPU", 16800)
    monkeypatch.setattr(mg_npu, "_N_DOWN_NPU", 7200)
    monkeypatch.setattr(mg_npu._State, "tried", False)
    monkeypatch.setattr(mg_npu._State, "failed", False)
    monkeypatch.setattr(mg_npu._State, "rt", None)

    dummy_model = types.SimpleNamespace(layers=[], start_layer=0, end_layer=0)
    mg_npu._open(dummy_model)
    assert mg_npu._State.tried is True
    assert mg_npu._State.failed is True
    assert mg_npu._State.rt is None


def test_targets_parsing_and_validation(monkeypatch):
    assert mg_npu.targets("") == frozenset(("gate_up", "out_gate"))
    assert mg_npu.targets("   ") == frozenset(("gate_up", "out_gate"))
    assert mg_npu.targets("gate_up, out_gate, down, o_proj, qkv") == frozenset(
        ("gate_up", "out_gate", "down", "o_proj", "qkv")
    )
    assert mg_npu.targets("down") == frozenset(("down",))
    assert mg_npu.targets("o_proj") == frozenset(("o_proj",))
    assert mg_npu.targets("qkv") == frozenset(("qkv",))

    monkeypatch.setenv("STRIX_NPU_MUSE", "gate_up,down")
    assert mg_npu.targets() == frozenset(("gate_up", "down"))

    monkeypatch.delenv("STRIX_NPU_MUSE", raising=False)
    assert mg_npu.targets() == frozenset(("gate_up", "out_gate"))

    with pytest.raises(ValueError, match="STRIX_NPU_MUSE"):
        mg_npu.targets("gate_up,bogus")


def test_write_stats_jsonl_and_noop(tmp_path):
    calls = []

    class _FakeRt:
        def take_stats(self):
            calls.append("take_stats")
            return [312, 123_450_000, 150_000_000]

        def counters(self):
            return {"kicks": 312}

    rt = _FakeRt()
    # Empty path is a no-op (does not query take_stats or write anything).
    assert mg_npu._write_stats(rt, 2048, 2048, 42.5, stats_path="") is None
    assert calls == []

    out_file = tmp_path / "npu" / "muse.jsonl"
    rec = mg_npu._write_stats(rt, 2048, 2048, 42.567, stats_path=str(out_file))
    assert calls == ["take_stats"]
    assert rec is not None
    lines = out_file.read_text().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["n"] == 2048
    assert parsed["prog"] == 2048
    assert parsed["wall_ms"] == 42.57
    assert parsed["gdn_in"] == {"chains": 312, "busy_ms": 123.45, "k2d_ms": 150.0}
    assert parsed["chains"][0]["rows"] == 2048
    assert parsed["chains"][0]["chains"] == 312
    assert parsed["banks"] == []
    assert parsed["counters"] == {"kicks": 312}


def test_hadamard_mode_parsing_and_validation(monkeypatch):
    assert mg_npu.hadamard_mode("") == 1
    assert mg_npu.hadamard_mode("   ") == 1
    assert mg_npu.hadamard_mode("0") == 0
    assert mg_npu.hadamard_mode("1") == 1
    assert mg_npu.hadamard_mode("2") == 2

    monkeypatch.setenv("STRIX_NPU_MUSE_HADAMARD", "0")
    assert mg_npu.hadamard_mode() == 0
    monkeypatch.setenv("STRIX_NPU_MUSE_HADAMARD", "2")
    assert mg_npu.hadamard_mode() == 2
    monkeypatch.delenv("STRIX_NPU_MUSE_HADAMARD", raising=False)
    assert mg_npu.hadamard_mode() == 1

    for bad in ("-1", "3", "abc"):
        with pytest.raises(ValueError, match="STRIX_NPU_MUSE_HADAMARD"):
            mg_npu.hadamard_mode(bad)


def test_extract_bf16_rows_hadamard_modes_and_chunk_commutativity(monkeypatch):
    # Pure-PyTorch H128 surrogate matching torch.ops.strix.hadamard128.
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / (128.0 ** 0.5)

    def _fake_h128(x: torch.Tensor) -> torch.Tensor:
        y = x.float().reshape(-1, 128) @ h
        return y.to(x.dtype).reshape(x.shape)

    monkeypatch.setattr(mg_npu, "_hadamard128", _fake_h128)

    gen = torch.Generator(device="cpu").manual_seed(7)
    rows, n_out, k_full = 4, 16, mg_npu._K_FULL  # 6656 = 52 * 128
    x = (torch.randn((rows, k_full), generator=gen) * 0.1).to(torch.bfloat16)
    w_orig = (torch.randn((n_out, k_full), generator=gen) * 0.1).to(torch.bfloat16)
    w_rot = _fake_h128(w_orig)

    # Case 1: un-rotated checkpoint weight.
    mod_plain = _make_bf16(n_out, k_full)
    mod_plain.weight.copy_(w_orig)
    assert torch.equal(
        mg_npu._extract_bf16_rows(mod_plain, "bf16", n_out, npu_hadamard=0), w_orig
    )
    assert torch.equal(
        mg_npu._extract_bf16_rows(mod_plain, "bf16", n_out, npu_hadamard=2), w_orig
    )
    w_plain_h1 = mg_npu._extract_bf16_rows(mod_plain, "bf16", n_out, npu_hadamard=1)
    assert torch.equal(w_plain_h1, w_rot)

    # Case 2: _strix_hadamard128 checkpoint weight.
    mod_h128 = _make_bf16(n_out, k_full)
    mod_h128.weight.copy_(w_rot)
    mod_h128._strix_hadamard128 = True
    # npu_hadamard=1 keeps weight rotated (zero load-time transform).
    w_kept = mg_npu._extract_bf16_rows(mod_h128, "bf16", n_out, npu_hadamard=1)
    assert torch.equal(w_kept, w_rot)
    # npu_hadamard=0 or 2 un-rotates back to original space.
    w_unrot0 = mg_npu._extract_bf16_rows(mod_h128, "bf16", n_out, npu_hadamard=0)
    w_unrot2 = mg_npu._extract_bf16_rows(mod_h128, "bf16", n_out, npu_hadamard=2)
    assert torch.allclose(w_unrot0.float(), w_orig.float(), atol=5e-3, rtol=1e-2)
    assert torch.equal(w_unrot0, w_unrot2)

    # Verify chunking + zero-padding commutes with H128 for both K=6656 (3x2304, pad=256)
    # and K=19968 (9x2304, pad=768).
    ref = torch.mm(x.float(), w_orig.float().t())
    x_h = _fake_h128(x)
    w_h_pad = torch.nn.functional.pad(w_kept, (0, mg_npu._PAD_K))
    x_h_pad = torch.nn.functional.pad(x_h, (0, mg_npu._PAD_K))
    acc = torch.zeros_like(ref)
    for c in range(mg_npu._N_CHUNKS):
        xc = x_h_pad[:, c * mg_npu._K_CHUNK : (c + 1) * mg_npu._K_CHUNK].float()
        wc = w_h_pad[:, c * mg_npu._K_CHUNK : (c + 1) * mg_npu._K_CHUNK].float()
        acc += torch.mm(xc, wc.t())
    assert torch.allclose(acc, ref, atol=2e-2, rtol=1e-2)

    assert mg_npu._K_FULL % 128 == 0
    assert mg_npu._K_DOWN_FULL % 128 == 0
    assert mg_npu._K_CHUNK % 128 == 0
    assert mg_npu._PAD_K % 128 == 0
    assert mg_npu._PAD_DOWN_K % 128 == 0
