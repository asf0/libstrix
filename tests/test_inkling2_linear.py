# SPDX-License-Identifier: GPL-3.0-only
"""CPU routing tests for Inkling 2's int4 attention projections
(python/strix_vllm/models/inkling2/model.py): `_w4_stream_ok`, `inkling2_linear` over
1..16 (skinny), 17..64 (`w4a16_stream_gemm`), and >64 (bf16 fallback), and
`_register_qkv_rows` (`Inkling2Attention._project`) up to 3*t <= 64."""

from __future__ import annotations

import sys
import types

import pytest
import strix  # noqa: F401
import torch

from strix_vllm import dense_w8
from strix_vllm.models.inkling2 import model as inkling2

BF16 = torch.bfloat16
D = 2304
SPLIT_SIZES = [3072, 384, 3072, 24, 1024, 1024]
Q_SIDE = sum(SPLIT_SIZES[:4])  # 6552
TOTAL_N = sum(SPLIT_SIZES)  # 8600


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.setattr(inkling2, "_W4", True)
    monkeypatch.setattr(inkling2, "_W4_COPIES", {})
    monkeypatch.setattr(dense_w8, "_BY_WEIGHT", {})
    return monkeypatch


def _fake_w4_copy(n: int, k: int, dtype: torch.dtype = BF16):
    w_q = torch.empty((n, k // 2), dtype=torch.int8)
    w_s = torch.empty((n, k // inkling2._W4_GROUP), dtype=dtype)
    return w_q, w_s, 40


def _install_linear(monkeypatch, *, w4_present: bool = True):
    """Stub vllm.models.inkling2.amd.attention and record linear + kernel calls."""
    bf16_calls = []
    skinny_calls = []
    stream_calls = []

    def bf16_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        bf16_calls.append((x.shape, weight.shape))
        return torch.full((*x.shape[:-1], weight.size(0)), 9.0, dtype=x.dtype)

    class Inkling2Attention:
        pass

    attn_mod = types.SimpleNamespace(
        inkling2_linear=bf16_linear,
        Inkling2Attention=Inkling2Attention,
    )
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.amd", types.SimpleNamespace(attention=attn_mod))
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.amd.attention", attn_mod)

    def fake_w4_copy(base: torch.Tensor):
        key = base.data_ptr()
        entry = inkling2._W4_COPIES.get(key)
        if entry is None:
            entry = _fake_w4_copy(base.size(0), base.size(1), base.dtype)
            inkling2._W4_COPIES[key] = entry
        return entry

    def fake_skinny(x_2d, w_q, w_s, cu):
        skinny_calls.append((x_2d.shape, w_q.shape, w_s.shape, cu))
        return torch.full((x_2d.size(0), w_q.size(0)), 2.0, dtype=x_2d.dtype)

    def fake_stream(x_2d, w_q, w_s, bias, group, cfg):
        assert x_2d.stride(1) == 1
        assert x_2d.stride(0) % 8 == 0
        assert x_2d.data_ptr() % 16 == 0
        assert group == inkling2._W4_GROUP and bias is None and cfg == -1
        stream_calls.append((x_2d.shape, w_q.shape, w_s.shape, w_q.data_ptr(), w_s.data_ptr()))
        return torch.full((x_2d.size(0), w_q.size(0)), 4.0, dtype=x_2d.dtype)

    monkeypatch.setattr(inkling2, "_w4_copy", fake_w4_copy)
    monkeypatch.setattr(inkling2, "_w4_gemm", fake_skinny)
    monkeypatch.setattr(inkling2, "_w4_skinny_ok", lambda: True)
    if w4_present:
        monkeypatch.setattr(torch.ops.strix, "w4a16_stream_gemm", fake_stream, raising=False)

    inkling2._register_linear()
    return attn_mod, bf16_calls, skinny_calls, stream_calls


def test_w4_stream_ok_preconditions(env, monkeypatch):
    x = torch.empty((24, D), dtype=BF16)
    w_q, w_s, _ = _fake_w4_copy(1024, D)
    monkeypatch.setattr(torch.ops.strix, "w4a16_stream_gemm", lambda *a: None, raising=False)
    assert inkling2._w4_stream_ok(x, w_q, w_s)

    for off in ("w4a16_stream", "all"):
        env.setenv("STRIX_DISABLE", off)
        assert not inkling2._w4_stream_ok(x, w_q, w_s)
    env.delenv("STRIX_DISABLE")

    # K not a multiple of 256.
    x_128 = torch.empty((24, 128), dtype=BF16)
    wq_128, ws_128, _ = _fake_w4_copy(1024, 128)
    assert not inkling2._w4_stream_ok(x_128, wq_128, ws_128)

    # Mismatched activation / scale dtypes.
    assert not inkling2._w4_stream_ok(x.float(), w_q, w_s)
    assert not inkling2._w4_stream_ok(x, w_q, w_s.half())

    # Misaligned w_q stride or pointer.
    bad_wq_stride = torch.empty((16, D // 2 + 4), dtype=torch.int8)[:, : D // 2]
    assert not inkling2._w4_stream_ok(x, bad_wq_stride, w_s[:16])
    bad_wq_ptr = torch.empty(16 * (D // 2) + 1, dtype=torch.int8)[1:].view(16, D // 2)
    assert not inkling2._w4_stream_ok(x, bad_wq_ptr, w_s[:16])

    # Misaligned w_s stride or pointer (gps = 256 // 32 = 8, 16-byte aligned).
    bad_ws_stride = torch.empty((16, D // 32 + 2), dtype=BF16)[:, : D // 32]
    assert not inkling2._w4_stream_ok(x, w_q[:16], bad_ws_stride)
    bad_ws_ptr = torch.empty(16 * (D // 32) + 1, dtype=BF16)[1:].view(16, D // 32)
    assert not inkling2._w4_stream_ok(x, w_q[:16], bad_ws_ptr)

    # Missing C++ op.
    monkeypatch.setattr(inkling2.torch.ops, "strix", types.SimpleNamespace())
    assert not inkling2._w4_stream_ok(x, w_q, w_s)


@pytest.mark.parametrize("rows", [1, 8, 16])
def test_inkling2_linear_skinny_rows(env, monkeypatch, rows):
    attn_mod, bf16_calls, skinny_calls, stream_calls = _install_linear(monkeypatch)
    base = torch.empty((TOTAL_N, D), dtype=BF16)
    x = torch.empty((rows, D), dtype=BF16)
    out = attn_mod.inkling2_linear(x, base)
    assert out.shape == (rows, TOTAL_N) and (out == 2.0).all()
    assert len(skinny_calls) == 1
    assert stream_calls == [] and bf16_calls == []


@pytest.mark.parametrize("rows", [17, 24, 48, 64])
def test_inkling2_linear_stream_rows_and_slices(env, monkeypatch, rows):
    attn_mod, bf16_calls, skinny_calls, stream_calls = _install_linear(monkeypatch)
    base = torch.empty((TOTAL_N, D), dtype=BF16)
    # Full weight (wo_ud / local qkvr) and k/v row slices.
    for weight in (base, base[Q_SIDE : Q_SIDE + 1024], base[Q_SIDE + 1024 :]):
        x = torch.empty((rows, D), dtype=BF16)
        out = attn_mod.inkling2_linear(x, weight)
        assert out.shape == (rows, weight.size(0)) and (out == 4.0).all()
    assert len(stream_calls) == 3
    assert skinny_calls == [] and bf16_calls == []


def test_inkling2_linear_stream_aligns_x(env, monkeypatch):
    attn_mod, _, _, stream_calls = _install_linear(monkeypatch)
    base = torch.empty((D, 3072), dtype=BF16)
    unaligned_x = torch.empty(24 * 3072 + 1, dtype=BF16)[1:].view(24, 3072)
    assert unaligned_x.data_ptr() % 16 != 0
    out = attn_mod.inkling2_linear(unaligned_x, base)
    assert out.shape == (24, D) and len(stream_calls) == 1
    noncontig_x = torch.empty((3072, 24), dtype=BF16).t()
    assert noncontig_x.stride(1) != 1
    out2 = attn_mod.inkling2_linear(noncontig_x, base)
    assert out2.shape == (24, D) and len(stream_calls) == 2


def test_inkling2_linear_fallbacks(env, monkeypatch):
    attn_mod, bf16_calls, skinny_calls, stream_calls = _install_linear(monkeypatch)
    base = torch.empty((D, D), dtype=BF16)

    # > 64 rows fall back to bf16_linear.
    for rows in (65, 128):
        out = attn_mod.inkling2_linear(torch.empty((rows, D), dtype=BF16), base)
        assert out.shape == (rows, D) and (out == 9.0).all()
    assert len(bf16_calls) == 2 and stream_calls == [] and skinny_calls == []

    # 17..64 rows fall back cleanly when w4a16_stream is disabled.
    env.setenv("STRIX_DISABLE", "w4a16_stream")
    out = attn_mod.inkling2_linear(torch.empty((24, D), dtype=BF16), base)
    assert (out == 9.0).all() and len(bf16_calls) == 3
    env.delenv("STRIX_DISABLE")

    # 17..64 rows with K % 256 != 0 fall back cleanly to bf16_linear.
    k128 = torch.empty((D, 128), dtype=BF16)
    out = attn_mod.inkling2_linear(torch.empty((24, 128), dtype=BF16), k128)
    assert (out == 9.0).all() and len(bf16_calls) == 4

    # STRIX_INKLING2_W4=0 path skips W4 completely.
    monkeypatch.setattr(inkling2, "_W4", False)
    out = attn_mod.inkling2_linear(torch.empty((4, D), dtype=BF16), base)
    assert (out == 9.0).all() and len(bf16_calls) == 5
    assert stream_calls == [] and skinny_calls == []


def _make_attention_cls(weight: torch.Tensor, port_calls: list):
    q_side_splits = [*SPLIT_SIZES[:4], -Q_SIDE % 8]

    class Inkling2Attention:
        def __init__(self):
            self.qkvr = types.SimpleNamespace(weight=weight)
            self.split_sizes = SPLIT_SIZES
            self.q_side_splits = q_side_splits

        def _project(self, x_q, x_k, x_v):
            port_calls.append((x_q.shape, x_k.shape, x_v.shape))
            t = x_q.shape[0]
            return [torch.full((t, s), 7.0, dtype=x_q.dtype) for s in SPLIT_SIZES]

    return Inkling2Attention


def test_qkv_rows_stream_and_skinny(env, monkeypatch):
    weight = torch.empty((TOTAL_N, D), dtype=BF16)
    port_calls = []
    skinny_calls = []
    stream_calls = []
    attn_cls = _make_attention_cls(weight, port_calls)
    attn_mod = types.SimpleNamespace(Inkling2Attention=attn_cls)

    def fake_w4_copy(base: torch.Tensor):
        return _fake_w4_copy(base.size(0), base.size(1), base.dtype)

    def fake_skinny(x_2d, w_q, w_s, cu):
        skinny_calls.append((x_2d.shape, w_q.shape))
        return torch.full((x_2d.size(0), w_q.size(0)), 3.0, dtype=x_2d.dtype)

    def fake_stream(x_2d, w_q, w_s, bias, group, cfg):
        assert group == inkling2._W4_GROUP and bias is None and cfg == -1
        stream_calls.append((x_2d.shape, w_q.shape))
        t3 = x_2d.size(0)
        t = t3 // 3
        out = torch.zeros((t3, w_q.size(0)), dtype=x_2d.dtype)
        out[:t, :Q_SIDE] = 1.0
        out[t : 2 * t, Q_SIDE : Q_SIDE + 1024] = 2.0
        out[2 * t :, Q_SIDE + 1024 :] = 3.0
        return out

    monkeypatch.setattr(inkling2, "_w4_copy", fake_w4_copy)
    monkeypatch.setattr(inkling2, "_w4_gemm", fake_skinny)
    monkeypatch.setattr(inkling2, "_w4_skinny_ok", lambda: True)
    monkeypatch.setattr(torch.ops.strix, "w4a16_stream_gemm", fake_stream, raising=False)

    inkling2._register_qkv_rows(attn_mod)
    layer = attn_cls()

    # 3*t <= 16 -> skinny kernel.
    for t in (1, 5):
        inputs = torch.empty((3, t, D), dtype=BF16)
        outs = layer._project(*inputs)
        assert [o.shape for o in outs] == [(t, s) for s in SPLIT_SIZES]
        assert all((o == 3.0).all() for o in outs)
    assert len(skinny_calls) == 2 and stream_calls == [] and port_calls == []

    # 17 <= 3*t <= 64 (t = 6, 8 -> 3*t = 24 for 1-req DFlash2, t = 16 -> 48, t = 21 -> 63).
    for t in (6, 8, 16, 21):
        inputs = torch.empty((3, t, D), dtype=BF16)
        outs = layer._project(*inputs)
        assert [o.shape for o in outs] == [(t, s) for s in SPLIT_SIZES]
        assert all((o == 1.0).all() for o in outs[:4])
        assert (outs[4] == 2.0).all()
        assert (outs[5] == 3.0).all()
    assert [c[0] for c in stream_calls] == [(18, D), (24, D), (48, D), (63, D)]
    assert port_calls == []

    # 3*t > 64 -> port_project fallback.
    outs_66 = layer._project(*torch.empty((3, 22, D), dtype=BF16))
    assert all((o == 7.0).all() for o in outs_66)
    assert len(port_calls) == 1

    # Disabled w4a16_stream at 3*t = 24 -> port_project fallback.
    env.setenv("STRIX_DISABLE", "w4a16_stream")
    outs_dis = layer._project(*torch.empty((3, 8, D), dtype=BF16))
    assert all((o == 7.0).all() for o in outs_dis)
    assert len(port_calls) == 2
    env.delenv("STRIX_DISABLE")

    # Shared x_q/x_k/x_v or non-stacked inputs -> port_project fallback.
    x = torch.empty((8, D), dtype=BF16)
    layer._project(x, x, x)
    layer._project(x, x.clone(), x.clone())
    assert len(port_calls) == 4
