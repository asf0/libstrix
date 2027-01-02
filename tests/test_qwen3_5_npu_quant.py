# SPDX-License-Identifier: GPL-3.0-only
"""Tests for Qwen3.5 / Qwen3.5-MoE / MiniCPM-V-4.7 NPU prefill extensions:
1-chunk K=2048 layout, quantized weight extraction (FP8, W8A8, W8A16, W4A16
symmetric & AWQ), assemble_q35_into GPU tail, and MoE _layer_body dispatch."""

from __future__ import annotations

import types

import pytest
import torch

import strix
from npu_fake_cpp import CppFake, cpp_fake_device
from strix_vllm import npu
from strix_vllm.models.qwen3_5 import npu as q35


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setattr(q35._State, "runtimes", None)
    monkeypatch.setattr(q35._State, "failed", False)
    monkeypatch.setattr(q35._State, "layers", set())
    monkeypatch.setattr(q35._State, "wake_x", None)
    monkeypatch.setattr(q35._State, "wake_layer", 0)
    monkeypatch.setattr(q35._State, "k", npu.K)
    monkeypatch.setattr(q35._State, "groups", {})
    monkeypatch.setattr(q35, "_SIZES", (16, 32, 48))
    monkeypatch.setattr(q35, "_ROWS_MAX", 48)
    monkeypatch.setattr(q35, "_GPU_ONLY", False)
    strix._C.npu_qwen_reset_switches(0, True)


class _DummyLin(torch.nn.Module):
    def __init__(self, out_features: int, ref_w: torch.Tensor | None = None):
        super().__init__()
        self.out_features = out_features
        self.ref_w = ref_w

    def forward(self, x: torch.Tensor):
        assert self.ref_w is not None
        return x @ self.ref_w.t(), None


def test_k2048_single_chunk_layout_and_tail(monkeypatch):
    fake = CppFake()
    weights = {
        1: torch.randn(48, 2048, dtype=torch.bfloat16) * 0.02,
        2: torch.randn(48, 2048, dtype=torch.bfloat16) * 0.02,
    }
    with cpp_fake_device(fake):
        rts = q35.open_runtimes({i: (lambda w=w: w) for i, w in weights.items()}, pci="p")
        q35._State.runtimes = rts
        assert len(rts) == 1
        assert rts[0].banks == 2
        assert rts[0].k == 2048
        assert q35._State.k == 2048
        assert len(q35._halves(rts)) == 1
        assert q35._halves(rts) == ((rts[0], 0, 1, 0),)

        qkvz_w = weights[1][:32]
        ba_w = weights[1][32:]
        m_qkvz = _DummyLin(32, qkvz_w)
        m_qkvz.weight_packed = torch.randint(0, 256, (32, 2048), dtype=torch.uint8)
        m_qkvz.weight_scale = torch.ones(32, dtype=torch.bfloat16)
        m_ba = _DummyLin(16, ba_w)
        m_ba.weight = torch.nn.Parameter(ba_w, requires_grad=False)
        layer = types.SimpleNamespace(
            layer_type="linear_attention",
            layer_idx=1,
            linear_attn=types.SimpleNamespace(in_proj_qkvz=m_qkvz, in_proj_ba=m_ba),
        )
        assert q35._weight_supported(layer)

        x = torch.randn(20, 2048, dtype=torch.bfloat16)
        k = 16
        seqs = q35._kick(x[:k], 1, 0)
        assert len(seqs) == 1
        out_qkvz, out_ba = q35._assemble_layer(layer, x, k, seqs, 0)
        assert out_qkvz.shape == (20, 32)
        assert out_ba.shape == (20, 16)
        torch.testing.assert_close(out_qkvz[k:], x[k:] @ qkvz_w.t())
        torch.testing.assert_close(out_ba[k:], x[k:] @ ba_w.t())
        assert q35._runtime_switches() == 0


def test_weight_extraction_fp8_w8_cpu():
    n, k = 128, 256
    # FP8 block-scaled
    mod_blk = torch.nn.Module()
    w_f8 = torch.randn(n, k).clamp(-2, 2).to(torch.float8_e4m3fn)
    bs = torch.rand(1, 2, dtype=torch.float32) * 0.1 + 0.01
    mod_blk.weight = torch.nn.Parameter(w_f8, requires_grad=False)
    mod_blk.weight_scale_inv = torch.nn.Parameter(bs, requires_grad=False)
    ref_blk = (w_f8.float().view(1, 128, 2, 128) * bs[:, None, :, None]).reshape(n, k).to(torch.bfloat16)
    got_blk = q35._module_npu_weight(mod_blk)
    assert isinstance(got_blk, torch.Tensor) and got_blk.dtype == torch.bfloat16
    assert torch.equal(got_blk, ref_blk)

    # FP8 per-channel
    mod_ch = torch.nn.Module()
    sc = torch.rand(n, dtype=torch.float32) * 0.1 + 0.01
    mod_ch.weight = torch.nn.Parameter(w_f8, requires_grad=False)
    mod_ch.weight_scale = torch.nn.Parameter(sc, requires_grad=False)
    got_ch = q35._module_npu_weight(mod_ch)
    assert torch.equal(got_ch, (w_f8.float() * sc.reshape(-1, 1)).to(torch.bfloat16))

    # W8A8 per-channel -> zero-loss tuple
    mod_w8a8 = torch.nn.Module()
    u8 = torch.randint(0, 256, (n, k), dtype=torch.uint8)
    mod_w8a8.weight = torch.nn.Parameter(u8, requires_grad=False)
    mod_w8a8.weight_scale = torch.nn.Parameter(sc, requires_grad=False)
    got_w8a8 = q35._module_npu_weight(mod_w8a8)
    assert isinstance(got_w8a8, tuple) and got_w8a8[0] is mod_w8a8.weight and torch.equal(got_w8a8[1], sc)

    # W8A16 grouped 128
    mod_w8a16 = torch.nn.Module()
    mod_w8a16.weight_packed = u8
    sc_g = (torch.rand(n, k // 128) * 0.05 + 0.01).to(torch.bfloat16)
    mod_w8a16.weight_scale = sc_g
    got_w8a16 = q35._module_npu_weight(mod_w8a16)
    ref_w8a16 = ((u8.to(torch.int16) - 128).float().view(n, 2, 128) * sc_g.float().unsqueeze(-1)).reshape(n, k).to(torch.bfloat16)
    assert torch.equal(got_w8a16, ref_w8a16)


def test_mixed_tuple_bf16_layer_weight():
    qkvz = torch.nn.Module()
    qkvz.weight = torch.nn.Parameter(torch.randint(0, 256, (128, 2560), dtype=torch.uint8), requires_grad=False)
    qkvz.weight_scale = torch.nn.Parameter(torch.ones(128, dtype=torch.float32), requires_grad=False)
    ba = torch.nn.Module()
    ba.weight = torch.nn.Parameter(torch.randn(16, 2560, dtype=torch.bfloat16), requires_grad=False)
    layer = types.SimpleNamespace(
        layer_type="linear_attention",
        linear_attn=types.SimpleNamespace(in_proj_qkvz=qkvz, in_proj_ba=ba),
    )
    with cpp_fake_device(CppFake()):
        w = q35._weight(layer)
    assert isinstance(w, tuple)
    assert w[0].shape == (144, 2560) and w[0].dtype == torch.int8
    assert w[1].shape == (144,) and w[1].dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("zp_mode", ["none", "scheme_unused_zp", "row_packed", "col_packed"])
def test_weight_extraction_w4a16_gpu(zp_mode):
    from strix_vllm.linear import pack_skinny_int4

    torch.manual_seed(0)
    n, k, gs = 128, 256, 32
    g = k // gs
    w_u4 = torch.randint(0, 16, (n, k), device="cuda", dtype=torch.int32)
    w_q = pack_skinny_int4(w_u4)
    w_s = (torch.rand(n, g, device="cuda") * 0.05 + 0.01).to(torch.bfloat16)
    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(w_q, requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(w_s, requires_grad=False)

    if zp_mode == "none":
        zp_vals = 8
        got = q35._module_npu_weight(mod)
    elif zp_mode == "scheme_unused_zp":
        zp_vals = 8
        mod.weight_zero_point = torch.nn.Parameter(torch.zeros((g, n // 8), device="cuda", dtype=torch.int32), requires_grad=False)
        mod.scheme = types.SimpleNamespace(
            kernel=types.SimpleNamespace(
                w_q_name="weight",
                w_s_name="weight_scale",
                w_zp_name=None,
                config=types.SimpleNamespace(group_size=gs),
            )
        )
        got = q35._module_npu_weight(mod)
    elif zp_mode == "row_packed":
        zp_vals = torch.randint(0, 16, (n, g), device="cuda", dtype=torch.int32)
        zp_packed = torch.zeros(n // 8, g, device="cuda", dtype=torch.int32)
        for bit in range(8):
            zp_packed |= zp_vals[bit::8] << (4 * bit)
        mod.weight_zero_point = torch.nn.Parameter(zp_packed, requires_grad=False)
        got = q35._module_npu_weight(mod)
    else:
        zp_vals = torch.randint(0, 16, (n, g), device="cuda", dtype=torch.int32)
        zp_packed = torch.zeros(n, g // 8, device="cuda", dtype=torch.int32)
        for bit in range(8):
            zp_packed |= zp_vals[:, bit::8] << (4 * bit)
        mod.weight_zero_point = torch.nn.Parameter(zp_packed, requires_grad=False)
        got = q35._module_npu_weight(mod)

    zp_f = zp_vals if isinstance(zp_vals, int) else zp_vals.float().repeat_interleave(gs, 1)
    ref = ((w_u4.float() - zp_f) * w_s.float().repeat_interleave(gs, 1)).to(torch.bfloat16)
    assert torch.equal(got, ref)


def test_layer_body_moe_skips_compiled_tail(monkeypatch):
    called = []
    monkeypatch.setattr(q35, "_COMPILE", True)
    monkeypatch.setattr(q35, "_tail", lambda *a: (_ for _ in ()).throw(AssertionError("should not compile MoE tail")))
    monkeypatch.setattr(q35, "_mixer", lambda layer, normed, pos, given: normed + 1)

    class _SparseMoe(torch.nn.Module):
        def forward(self, x):
            called.append("moe")
            return x * 2

    layer = types.SimpleNamespace(
        layer_type="full_attention",
        post_attention_layernorm=lambda h, r: (h, r),
        mlp=_SparseMoe(),
        layer_scale=False,
    )
    h, r = q35._layer_body(layer, torch.ones(2, 4), torch.zeros(2, 4), None, None)
    assert called == ["moe"]
    assert torch.equal(h, torch.full((2, 4), 4.0))


def test_dense_gpu_and_gateup_fp8_w8_slicing_cpu(monkeypatch):
    """_dense_gpu_weight and _gateup_npu_weight must slice FP8/W8A16 weights
    before dequantization (including non-128-multiple splits like 14400 / 2400
    on Qwen3.8-27B FP8) instead of materializing the full matrix."""
    n, k = 384, 256
    w_f8 = torch.randn(n, k).clamp(-2, 2).to(torch.float8_e4m3fn)
    bs = torch.rand(3, 2, dtype=torch.float32) * 0.1 + 0.01
    mod_blk = torch.nn.Module()
    mod_blk.weight = torch.nn.Parameter(w_f8, requires_grad=False)
    mod_blk.weight_scale_inv = torch.nn.Parameter(bs, requires_grad=False)
    ref_blk = (
        w_f8.float().view(3, 128, 2, 128) * bs[:, None, :, None]
    ).reshape(n, k).to(torch.bfloat16)

    # Guard: neither helper may call _module_npu_weight on FP8 or grouped W8A16.
    monkeypatch.setattr(
        q35,
        "_module_npu_weight",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("must slice before dequant, not call _module_npu_weight")
        ),
    )

    for split in (128, 192, 224):
        got_npu = q35._gateup_npu_weight(mod_blk, split)
        got_gpu = q35._dense_gpu_weight(mod_blk, "fp8", split, None)
        assert got_npu.shape == (split, k) and got_npu.is_contiguous()
        assert got_gpu.shape == (n - split, k) and got_gpu.is_contiguous()
        assert torch.equal(got_npu, ref_blk[:split])
        assert torch.equal(got_gpu, ref_blk[split:])

    # FP8 per-channel
    sc = torch.rand(n, dtype=torch.float32) * 0.1 + 0.01
    mod_ch = torch.nn.Module()
    mod_ch.weight = torch.nn.Parameter(w_f8, requires_grad=False)
    mod_ch.weight_scale = torch.nn.Parameter(sc, requires_grad=False)
    ref_ch = (w_f8.float() * sc.reshape(-1, 1)).to(torch.bfloat16)
    assert torch.equal(q35._gateup_npu_weight(mod_ch, 192), ref_ch[:192])
    assert torch.equal(q35._dense_gpu_weight(mod_ch, "fp8", 192, None), ref_ch[192:])

    # W8A16 grouped 128
    u8 = torch.randint(0, 256, (n, k), dtype=torch.uint8)
    sc_g = (torch.rand(n, k // 128) * 0.05 + 0.01).to(torch.bfloat16)
    mod_w8 = torch.nn.Module()
    mod_w8.weight_packed = u8
    mod_w8.weight_scale = sc_g
    ref_w8 = (
        (u8.to(torch.int16) - 128).float().view(n, 2, 128) * sc_g.float().unsqueeze(-1)
    ).reshape(n, k).to(torch.bfloat16)
    assert torch.equal(q35._gateup_npu_weight(mod_w8, 192), ref_w8[:192])
    assert torch.equal(q35._dense_gpu_weight(mod_w8, "w8a16", 192, None), ref_w8[192:])


def test_dequant_fp8_rows_cuda_fast_path_dispatch(monkeypatch):
    """Verify npu.dequant_fp8_rows invokes torch.ops.strix.fp8_dequant on ONLY
    the 128-aligned row slice for block-scaled FP8 (never the full matrix)."""
    calls = []

    class _FakeCudaTensor:
        def __init__(self, t: torch.Tensor):
            self._t = t

        @property
        def is_cuda(self):
            return True

        @property
        def dtype(self):
            return self._t.dtype

        @property
        def shape(self):
            return self._t.shape

        @property
        def device(self):
            return self._t.device

        def dim(self):
            return self._t.dim()

        def stride(self, dim):
            return self._t.stride(dim)

        def detach(self):
            return self

        def __getitem__(self, item):
            return _FakeCudaTensor(self._t[item])

    def _fake_fp8_dequant(w_arg, s_arg):
        wt = w_arg._t if isinstance(w_arg, _FakeCudaTensor) else w_arg
        calls.append((tuple(wt.shape), tuple(s_arg.shape)))
        bh, bw = 128, 128
        nb, kb = s_arg.shape
        return (
            wt.float().view(nb, bh, kb, bw) * s_arg.float()[:, None, :, None]
        ).reshape(wt.shape).to(torch.bfloat16)

    monkeypatch.setattr(torch.ops.strix, "fp8_dequant", _fake_fp8_dequant, raising=False)

    n, k = 512, 256
    w_f8 = torch.randn(n, k).clamp(-2, 2).to(torch.float8_e4m3fn)
    bs = torch.rand(4, 2, dtype=torch.float32) * 0.1 + 0.01
    ref = (
        w_f8.float().view(4, 128, 2, 128) * bs[:, None, :, None]
    ).reshape(n, k).to(torch.bfloat16)

    # Split at row 192 (non-128-multiple, like Qwen3.8-27B gate_up=14400 / down=2400):
    # should align down to 128 and dequantize only rows [128:512] = 384 rows, not 512.
    got = npu.dequant_fp8_rows(_FakeCudaTensor(w_f8), bs, start=192)
    assert calls == [((384, 256), (3, 2))]
    assert got.shape == (320, 256) and got.is_contiguous()
    assert torch.equal(got, ref[192:])
