# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for LFM2.5-24B-A2B XDNA2 NPU prefill overlap (`lfm2/npu.py`)."""

from __future__ import annotations

import types

import numpy as np
import pytest
import torch
import torch.nn as nn

from strix_vllm import npu
from strix_vllm.models.lfm2 import npu as lfm2_npu


class _FakeLinear(nn.Module):
    def __init__(self, n_out: int, k_in: int, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, k_in, dtype=dtype) * 0.02)
        self.bias = None
        self.tp_size = 1

    def forward(self, x: torch.Tensor):
        return x @ self.weight.t(), None


class _FakeShortConv(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.in_proj = _FakeLinear(3 * h, h)
        self.out_proj = _FakeLinear(h, h)

    def forward(self, x: torch.Tensor, output: torch.Tensor):
        bcx, _ = self.in_proj(x)
        b, c, xv = bcx.chunk(3, dim=-1)
        y = c * (b * xv)
        out, _ = self.out_proj(y)
        output.copy_(out)


class _FakeAttn(nn.Module):
    def __init__(self, h: int, kv_dim: int):
        super().__init__()
        self.qkv_proj = _FakeLinear(h + 2 * kv_dim, h)
        self.out_proj = _FakeLinear(h, h)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor):
        qkv, _ = self.qkv_proj(hidden_states)
        y = qkv[:, : hidden_states.shape[-1]]
        out, _ = self.out_proj(y)
        return out


class _FakeMlp(nn.Module):
    def __init__(self, h: int, inter: int):
        super().__init__()
        self.w13 = _FakeLinear(2 * inter, h)
        self.w2 = _FakeLinear(h, inter)
        self.act_fn = lambda t: torch.nn.functional.silu(t[:, : t.shape[-1] // 2]) * t[:, t.shape[-1] // 2 :]


class _FakeMoe(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * 0.5


def test_pick_split_and_checkpoints():
    sizes = (1024, 2048, 4096, 8192)
    assert lfm2_npu.pick_split(2048, sizes) == (1024, 1024)
    assert lfm2_npu.pick_split(8192, sizes) == (4096, 4096)
    assert lfm2_npu.pick_split(5000, sizes) == (2512, 4096)

    ib_ok = types.SimpleNamespace(
        mamba_prefill_checkpoints={0: {0: (1024, 1)}},
        query_start_loc_np=np.array([0, 4096]),
    )
    assert lfm2_npu._checkpoints_bank_compatible(ib_ok, 2048) is True

    ib_bad = types.SimpleNamespace(
        mamba_prefill_checkpoints={0: {0: (2048, 1)}},
        query_start_loc_np=np.array([0, 4096]),
    )
    assert lfm2_npu._checkpoints_bank_compatible(ib_bad, 2048) is False


def test_plan_layers_counts_conv_attn_and_dense_mlp(monkeypatch):
    h = 2048
    pitch = 16800
    layers = [
        types.SimpleNamespace(short_conv=_FakeShortConv(h), feed_forward=_FakeMlp(h, 11776)),
        types.SimpleNamespace(short_conv=_FakeShortConv(h), feed_forward=_FakeMlp(h, 11776)),
        types.SimpleNamespace(self_attn=_FakeAttn(h, 512), feed_forward=_FakeMoe()),
        types.SimpleNamespace(short_conv=_FakeShortConv(h), feed_forward=_FakeMoe()),
    ]
    model = types.SimpleNamespace(layers=layers)
    monkeypatch.setattr(lfm2_npu, "_SC_SWAP", True)
    in_plan, out_plan, mlp_plan = lfm2_npu.plan_layers(model, h, pitch)
    assert [(i, n) for i, _, n in in_plan] == [(0, 6144), (1, 6144), (2, 3072), (3, 6144)]
    assert [(i, n) for i, _, n in out_plan] == [(2, 2048)]
    assert [(i, c) for i, _, c, _ in mlp_plan] == [(0, lfm2_npu._GU_COLS), (1, lfm2_npu._GU_COLS)]

    monkeypatch.setattr(lfm2_npu, "_SC_SWAP", False)
    _, out_plan_all, _ = lfm2_npu.plan_layers(model, h, pitch)
    assert [(i, n) for i, _, n in out_plan_all] == [(0, 2048), (1, 2048), (2, 2048), (3, 2048)]


def test_run_linear_col_tail_slices_exact_range():
    mod = _FakeLinear(64, 32, dtype=torch.bfloat16)
    x = torch.randn(8, 32, dtype=torch.bfloat16)
    full, _ = mod(x)
    out_lo = torch.empty((8, 24), dtype=torch.bfloat16)
    out_hi = torch.empty((8, 40), dtype=torch.bfloat16)
    lfm2_npu._run_linear_col_tail(mod, "bf16", x, 0, 24, out_lo)
    lfm2_npu._run_linear_col_tail(mod, "bf16", x, 24, 64, out_hi)
    assert out_lo.shape == (8, 24)
    assert out_hi.shape == (8, 40)
    assert torch.allclose(out_lo, full[:, :24], atol=1e-2, rtol=1e-2)
    assert torch.allclose(out_hi, full[:, 24:], atol=1e-2, rtol=1e-2)


def test_hadamard_mode_env(monkeypatch):
    monkeypatch.delenv("STRIX_NPU_LFM2_HADAMARD", raising=False)
    assert lfm2_npu.hadamard_mode() == 2
    monkeypatch.setenv("STRIX_NPU_LFM2_HADAMARD", "1")
    assert lfm2_npu.hadamard_mode() == 1
    monkeypatch.setenv("STRIX_NPU_LFM2_HADAMARD", "0")
    assert lfm2_npu.hadamard_mode() == 0


def test_capture_out_proj_returns_input_and_records():
    cap = lfm2_npu._CaptureOutProj()
    x = torch.randn(16, 2048, dtype=torch.bfloat16)
    y, bias = cap(x)
    assert y is x and bias is None and cap.captured is x


def test_lfm2_plugin_wires_npu():
    from strix_vllm.models.lfm2 import PLUGIN

    assert PLUGIN.register_npu is not None
    assert "Lfm2MoeForCausalLM" in PLUGIN.architectures
