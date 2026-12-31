# SPDX-License-Identifier: GPL-3.0-only
"""CPU unit tests for Phase 0 shared NPU linear/dequant/chunked-MM helpers in
`strix_vllm.npu`."""

from __future__ import annotations

import types

import pytest
import torch

from strix_vllm import npu


def _pack_exllama_w4(q_u4: torch.Tensor) -> torch.Tensor:
    """Packs uint8 [N, K] values in 0..15 into ExLlama-shuffled int8 [N, K//2]."""
    n, k = q_u4.shape
    assert k % 8 == 0
    g = q_u4.to(torch.int32).view(n, k // 8, 8)
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=q_u4.device)
    packed_i32 = (g << shifts).sum(dim=-1, dtype=torch.int32)
    return packed_i32.view(torch.int8).reshape(n, k // 2).contiguous()


def test_bf16_spec_and_extract_rows():
    torch.manual_seed(0)
    w = torch.randn(32, 64, dtype=torch.bfloat16)
    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(w, requires_grad=False)

    assert npu.linear_spec(mod) == (32, 64, "bf16")

    full = npu.extract_bf16_rows(mod, "bf16")
    assert full.dtype == torch.bfloat16 and full.is_contiguous()
    assert torch.equal(full, w)

    sub = npu.extract_bf16_rows(mod, "bf16", 5, 19)
    assert sub.shape == (14, 64) and sub.is_contiguous()
    assert torch.equal(sub, w[5:19])

    empty = npu.extract_bf16_rows(mod, "bf16", 10, 10)
    assert empty.shape == (0, 64) and empty.dtype == torch.bfloat16

    # Non-contiguous transpose-like view still returns contiguous BF16.
    mod_nc = torch.nn.Module()
    mod_nc.weight = torch.nn.Parameter(w.t(), requires_grad=False)
    assert npu.linear_spec(mod_nc) == (64, 32, "bf16")
    got_nc = npu.extract_bf16_rows(mod_nc, "bf16", 4, 12)
    assert got_nc.is_contiguous()
    assert torch.equal(got_nc, w.t()[4:12])


@pytest.mark.parametrize("scale_attr", ["weight_scale_inv", "weight_scale"])
def test_fp8_block_params_spec_and_dequant_slices(scale_attr):
    torch.manual_seed(1)
    n, k = 384, 256  # 3x2 blocks of 128x128
    bh, bw = 128, 128
    w_f8 = torch.randn(n, k).clamp(-2.0, 2.0).to(torch.float8_e4m3fn)
    bs = torch.rand(n // bh, k // bw, dtype=torch.float32) * 0.1 + 0.01

    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(w_f8, requires_grad=False)
    setattr(mod, scale_attr, torch.nn.Parameter(bs, requires_grad=False))

    params = npu.fp8_params(mod)
    assert params is not None and params[0] is mod.weight and params[1] is getattr(mod, scale_attr)
    assert npu.linear_spec(mod) == (n, k, "fp8")

    ref = (
        w_f8.float().view(n // bh, bh, k // bw, bw) * bs[:, None, :, None]
    ).reshape(n, k).to(torch.bfloat16)

    # Full matrix
    got_full = npu.extract_bf16_rows(mod, "fp8")
    assert got_full.dtype == torch.bfloat16 and got_full.is_contiguous()
    assert torch.equal(got_full, ref)

    # Block-aligned slices
    for start, end in [(0, 128), (128, 256), (128, 384), (256, None)]:
        got = npu.dequant_fp8_rows(w_f8, bs, start, end)
        assert got.dtype == torch.bfloat16 and got.is_contiguous()
        assert torch.equal(got, ref[start:end])

    # Misaligned slices (within one block and crossing multiple block boundaries)
    for start, end in [(10, 50), (100, 150), (13, 300), (-40, None), (200, 200)]:
        got = npu.extract_bf16_rows(mod, "fp8", start, end)
        assert got.dtype == torch.bfloat16 and got.is_contiguous()
        assert torch.equal(got, ref[start:end])


@pytest.mark.parametrize("shape", ["1d", "2d_col", "scalar_0d", "scalar_1d", "scalar_2d"])
def test_fp8_per_channel_and_per_tensor_dequant(shape):
    torch.manual_seed(2)
    n, k = 64, 128
    w_f8 = torch.randn(n, k).clamp(-2.0, 2.0).to(torch.float8_e4m3fn)
    if shape == "1d":
        s = torch.rand(n, dtype=torch.float32) * 0.05 + 0.01
        ref = (w_f8.float() * s.reshape(n, 1)).to(torch.bfloat16)
    elif shape == "2d_col":
        s = (torch.rand(n, 1, dtype=torch.float32) * 0.05 + 0.01).to(torch.bfloat16)
        ref = (w_f8.float() * s.float()).to(torch.bfloat16)
    elif shape == "scalar_0d":
        s = torch.tensor(0.03, dtype=torch.float32)
        ref = (w_f8.float() * s.float()).to(torch.bfloat16)
    elif shape == "scalar_1d":
        s = torch.tensor([0.03], dtype=torch.float32)
        ref = (w_f8.float() * s.float()).to(torch.bfloat16)
    else:
        s = torch.tensor([[0.03]], dtype=torch.float32)
        ref = (w_f8.float() * s.float()).to(torch.bfloat16)

    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(w_f8, requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(s, requires_grad=False)

    assert npu.fp8_params(mod) is not None
    assert npu.linear_spec(mod) == (n, k, "fp8")

    got_full = npu.extract_bf16_rows(mod, "fp8")
    assert got_full.is_contiguous() and torch.equal(got_full, ref)

    got_sub = npu.extract_bf16_rows(mod, "fp8", 7, 41)
    assert got_sub.is_contiguous() and torch.equal(got_sub, ref[7:41])


def test_fp8_params_rejects_mxfp8_and_invalid_shapes():
    n, k = 64, 128
    # MXFP8 uses uint8 E8M0 exponent scales -> must not be treated as FP8.
    mod_mx = torch.nn.Module()
    mod_mx.weight = torch.nn.Parameter(torch.zeros((n, k), dtype=torch.float8_e4m3fn), requires_grad=False)
    mod_mx.weight_scale = torch.nn.Parameter(torch.full((n, k // 32), 127, dtype=torch.uint8), requires_grad=False)
    assert npu.fp8_params(mod_mx) is None
    assert npu.linear_spec(mod_mx) is None

    # Non-divisible 2D block scale shape
    mod_bad = torch.nn.Module()
    mod_bad.weight = torch.nn.Parameter(torch.zeros((n, k), dtype=torch.float8_e4m3fn), requires_grad=False)
    mod_bad.weight_scale_inv = torch.nn.Parameter(torch.ones((3, 2), dtype=torch.float32), requires_grad=False)
    assert npu.fp8_params(mod_bad) is None
    with pytest.raises(ValueError, match="unsupported FP8 block scale shape"):
        npu.dequant_fp8_rows(mod_bad.weight, mod_bad.weight_scale_inv)

    assert npu.fp8_params(None) is None


@pytest.mark.parametrize("w_dtype", [torch.int8, torch.uint8])
@pytest.mark.parametrize("scale_2d", [False, True])
def test_w8a8_spec_and_extract_rows(w_dtype, scale_2d):
    torch.manual_seed(3)
    n, k = 48, 128
    if w_dtype == torch.int8:
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8)
        wf = w.float()
    else:
        w = torch.randint(0, 256, (n, k), dtype=torch.uint8)
        wf = w.float() - 128.0
    s = torch.rand(n, dtype=torch.float32) * 0.02 + 1e-3
    ref = (wf * s.reshape(n, 1)).to(torch.bfloat16)

    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(w, requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(s.unsqueeze(1) if scale_2d else s, requires_grad=False)

    assert npu.linear_spec(mod) == (n, k, "w8a8")
    assert torch.equal(npu.extract_bf16_rows(mod, "w8a8"), ref)

    sub = npu.extract_bf16_rows(mod, "w8a8", 9, 31)
    assert sub.dtype == torch.bfloat16 and sub.is_contiguous()
    assert torch.equal(sub, ref[9:31])

    empty = npu.extract_bf16_rows(mod, "w8a8", 5, 5)
    assert empty.shape == (0, k) and empty.dtype == torch.bfloat16

    # Adding a zero point disqualifies W8A8.
    mod.weight_zero_point = torch.nn.Parameter(torch.zeros(n, dtype=torch.int8), requires_grad=False)
    assert npu.linear_spec(mod) is None


@pytest.mark.parametrize("gs", [0, 32, 64, 128])
def test_ct_w4_spec_and_extract_rows(gs):
    gen = torch.Generator(device="cpu").manual_seed(10 + gs)
    n, k = 48, 256
    q = torch.randint(0, 16, (n, k), dtype=torch.uint8, generator=gen)
    s_shape = (n,) if gs == 0 else (n, k // gs)
    s = (torch.rand(s_shape, generator=gen) * 0.02 + 1e-3).to(torch.bfloat16)

    mod = torch.nn.Module()
    mod.weight_packed = torch.nn.Parameter(_pack_exllama_w4(q), requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(s, requires_grad=False)

    if gs == 0:
        ref = ((q.float() - 8.0) * s.float().reshape(n, 1)).to(torch.bfloat16)
    else:
        ref = ((q.float().view(n, k // gs, gs) - 8.0) * s.float().reshape(n, k // gs, 1)).reshape(n, k).to(torch.bfloat16)

    kind = f"ct_w4g{gs}"
    assert npu.linear_spec(mod) == (n, k, kind)

    got = npu.extract_bf16_rows(mod, kind)
    assert got.dtype == torch.bfloat16 and got.is_contiguous()
    assert torch.equal(got, ref)

    sub = npu.extract_bf16_rows(mod, kind, 7, 29)
    assert sub.is_contiguous() and torch.equal(sub, ref[7:29])

    empty = npu.extract_bf16_rows(mod, kind, 4, 4)
    assert empty.shape == (0, k) and empty.dtype == torch.bfloat16


@pytest.mark.parametrize("gs", [0, 32, 128])
def test_ct_w8_spec_and_extract_rows_with_padded_stride(gs):
    gen = torch.Generator(device="cpu").manual_seed(20 + gs)
    n, k = 48, 256
    raw = torch.randint(0, 256, (n, k), dtype=torch.uint8, generator=gen)
    # Simulate padded row stride (as produced by pack_w8_rows).
    padded = torch.zeros((n, k + 64), dtype=torch.uint8)
    padded[:, :k] = raw
    w_q = padded[:, :k]
    s_shape = (n,) if gs == 0 else (n, k // gs)
    s = (torch.rand(s_shape, generator=gen) * 0.01 + 1e-4).to(torch.bfloat16)

    mod = torch.nn.Module()
    mod.weight_packed = torch.nn.Parameter(w_q, requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(s, requires_grad=False)

    if gs == 0:
        ref = ((raw.float() - 128.0) * s.float().reshape(n, 1)).to(torch.bfloat16)
    else:
        ref = ((raw.float().view(n, k // gs, gs) - 128.0) * s.float().reshape(n, k // gs, 1)).reshape(n, k).to(torch.bfloat16)

    kind = f"ct_w8g{gs}"
    assert npu.linear_spec(mod) == (n, k, kind)

    got = npu.extract_bf16_rows(mod, kind)
    assert got.dtype == torch.bfloat16 and got.is_contiguous()
    assert torch.equal(got, ref)

    sub = npu.extract_bf16_rows(mod, kind, 11, 37)
    assert sub.is_contiguous() and torch.equal(sub, ref[11:37])

    empty = npu.extract_bf16_rows(mod, kind, 0, 0)
    assert empty.shape == (0, k) and empty.dtype == torch.bfloat16


@pytest.mark.parametrize(("overlay_kind", "g", "k"), [("w8g32", 32, 128), ("w8g32", 32, 32), ("w8g128", 128, 256)])
def test_overlay_w8_spec_and_extract_rows(overlay_kind, g, k):
    gen = torch.Generator(device="cpu").manual_seed(30 + g + k)
    n = 40
    raw = torch.randint(0, 256, (n, k), dtype=torch.uint8, generator=gen)
    s = (torch.rand((n, k // g), generator=gen) * 0.02 + 1e-3).to(torch.bfloat16)

    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(raw, requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(s, requires_grad=False)
    mod._strix_overlay_kind = overlay_kind

    ref = (
        (raw.float().view(n, k // g, g) - 128.0) * s.float().reshape(n, k // g, 1)
    ).reshape(n, k).to(torch.bfloat16)

    # Even when k == g (weight_scale shape (n, 1)), overlay kind must win over w8a8.
    assert npu.linear_spec(mod) == (n, k, overlay_kind)

    got = npu.extract_bf16_rows(mod, overlay_kind)
    assert got.dtype == torch.bfloat16 and got.is_contiguous()
    assert torch.equal(got, ref)

    sub = npu.extract_bf16_rows(mod, overlay_kind, 6, 27)
    assert sub.is_contiguous() and torch.equal(sub, ref[6:27])


def test_fq4_lut16_w5_spec_and_extract_dispatch(monkeypatch):
    n, k = 32, 256

    # fq4
    mod_fq4 = torch.nn.Module()
    mod_fq4._strix_fq4_hip = True
    mod_fq4.weight_packed = torch.nn.Parameter(torch.zeros((n, k // 2), dtype=torch.uint8), requires_grad=False)
    mod_fq4._strix_so_row = torch.zeros((n, k // 256), dtype=torch.int32)
    assert npu.linear_spec(mod_fq4) == (n, k, "fq4")

    # lut16g32 -> "lut16"
    mod_lut = torch.nn.Module()
    mod_lut._strix_overlay_kind = "lut16g32"
    mod_lut.weight = torch.nn.Parameter(torch.zeros((n, k // 2), dtype=torch.uint8), requires_grad=False)
    mod_lut.weight_scale = torch.nn.Parameter(torch.ones((n, k // 32), dtype=torch.bfloat16), requires_grad=False)
    assert npu.linear_spec(mod_lut) == (n, k, "lut16")

    # w5g32 -> "w5"
    mod_w5 = torch.nn.Module()
    mod_w5._strix_overlay_kind = "w5g32"
    mod_w5.weight = torch.nn.Parameter(torch.zeros((n, (k // 8) * 5), dtype=torch.uint8), requires_grad=False)
    mod_w5.weight_scale = torch.nn.Parameter(torch.ones((n, k // 32), dtype=torch.bfloat16), requires_grad=False)
    assert npu.linear_spec(mod_w5) == (n, k, "w5")

    # Unsupported overlay kind returns None rather than falling through.
    mod_w4ov = torch.nn.Module()
    mod_w4ov._strix_overlay_kind = "w4g32"
    mod_w4ov.weight = torch.nn.Parameter(torch.zeros((n, k // 2), dtype=torch.int8), requires_grad=False)
    mod_w4ov.weight_scale = torch.nn.Parameter(torch.ones((n, k // 32), dtype=torch.bfloat16), requires_grad=False)
    assert npu.linear_spec(mod_w4ov) is None

    # Verify extract_bf16_rows dispatches sliced contiguous tensors to strix ops.
    seen = []

    def _fake_op(name, w_cols_to_k):
        def _fn(w, s):
            assert w.is_contiguous() and s.is_contiguous()
            seen.append((name, tuple(w.shape), tuple(s.shape)))
            return torch.full((w.shape[0], w_cols_to_k(w.shape[1])), 1.5, dtype=torch.bfloat16)

        return _fn

    fake_ops = types.SimpleNamespace(
        fq4_dequant=_fake_op("fq4", lambda c: c * 2),
        lut16_dequant=_fake_op("lut16", lambda c: c * 2),
        w5_dequant=_fake_op("w5", lambda c: (c // 5) * 8),
    )
    monkeypatch.setattr(npu.torch.ops, "strix", fake_ops)

    out_fq4 = npu.extract_bf16_rows(mod_fq4, "fq4", 4, 20)
    out_lut = npu.extract_bf16_rows(mod_lut, "lut16", 8, 16)
    out_w5 = npu.extract_bf16_rows(mod_w5, "w5", 0, 12)
    assert out_fq4.shape == (16, k)
    assert out_lut.shape == (8, k)
    assert out_w5.shape == (12, k)
    assert seen == [
        ("fq4", (16, k // 2), (16, k // 256)),
        ("lut16", (8, k // 2), (8, k // 32)),
        ("w5", (12, (k // 8) * 5), (12, k // 32)),
    ]

    # Empty slices return empty (0, k) without calling dequant ops.
    assert npu.extract_bf16_rows(mod_fq4, "fq4", 3, 3).shape == (0, k)
    assert npu.extract_bf16_rows(mod_lut, "lut16", 3, 3).shape == (0, k)
    assert npu.extract_bf16_rows(mod_w5, "w5", 3, 3).shape == (0, k)

    with pytest.raises(ValueError, match="unsupported linear kind"):
        npu.extract_bf16_rows(mod_fq4, "bogus")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("k", "k_chunk"), [(64, 128), (128, 128), (256, 64), (200, 64)])
def test_chunked_mm_parity_with_full_mm(dtype, k, k_chunk, monkeypatch):
    torch.manual_seed(42 + k)
    m, n = 17, 23
    x = (torch.randn(m, k) * 0.1).to(dtype)
    w = (torch.randn(n, k) * 0.1).to(dtype)
    ref = torch.mm(x, w.t())

    calls: list[str] = []
    real_mm = torch.mm
    real_addmm = torch.addmm

    def _spy_mm(*args, **kwargs):
        calls.append("mm")
        return real_mm(*args, **kwargs)

    def _spy_addmm(*args, **kwargs):
        calls.append("addmm")
        return real_addmm(*args, **kwargs)

    monkeypatch.setattr(npu.torch, "mm", _spy_mm)
    monkeypatch.setattr(npu.torch, "addmm", _spy_addmm)

    out = torch.full((m, n), float("nan"), dtype=dtype)
    npu.chunked_mm(x, w, out, k_chunk=k_chunk)

    expected_chunks = max(1, (k + k_chunk - 1) // k_chunk)
    assert calls == ["mm"] + ["addmm"] * (expected_chunks - 1)

    if dtype == torch.float32:
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    elif k <= k_chunk:
        assert torch.equal(out, ref)
    else:
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def test_chunked_mm_default_k_chunk_and_validation():
    torch.manual_seed(99)
    # K > default k_chunk=6656 (2 chunks: 6656 + 1024)
    x = (torch.randn(4, 7680) * 0.05).to(torch.bfloat16)
    w = (torch.randn(8, 7680) * 0.05).to(torch.bfloat16)
    out = torch.empty((4, 8), dtype=torch.bfloat16)
    npu.chunked_mm(x, w, out)
    ref = torch.mm(x, w.t())
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    with pytest.raises(ValueError, match="k_chunk must be positive"):
        npu.chunked_mm(x, w, out, k_chunk=0)


def test_hadamard_helpers_and_model_parsers(monkeypatch):
    from strix_vllm.models.qwen3_5 import banks3_npu as q35_b3
    from strix_vllm.models.qwen4 import banks3_npu as q4_b3
    from strix_vllm.models.raon1 import npu as raon_npu

    assert npu.parse_hadamard_mode("STRIX_TEST_HAD", "", default=0) == 0
    assert npu.parse_hadamard_mode("STRIX_TEST_HAD", "", default=2) == 2
    assert npu.parse_hadamard_mode("STRIX_TEST_HAD", "1", default=0) == 1
    assert npu.parse_hadamard_mode("STRIX_TEST_HAD", "2", default=0) == 2
    for bad in ("-1", "3", "foo"):
        with pytest.raises(ValueError, match="STRIX_TEST_HAD"):
            npu.parse_hadamard_mode("STRIX_TEST_HAD", bad)

    for fn, env_name, expected_default in (
        (q4_b3.hadamard_mode, "STRIX_NPU_QWEN4_HADAMARD", 2),
        (q35_b3.hadamard_mode, "STRIX_NPU_QWEN35_HADAMARD", 1),
        (raon_npu.hadamard_mode, "STRIX_NPU_RAON_HADAMARD", 1),
    ):
        monkeypatch.delenv(env_name, raising=False)
        assert fn() == expected_default
        monkeypatch.setenv(env_name, "0")
        assert fn() == 0
        monkeypatch.setenv(env_name, "2")
        assert fn() == 2
        with pytest.raises(ValueError, match=env_name):
            fn("9")

    # resolve_hadamard respects K % 128 == 0 and bounds
    assert npu.resolve_hadamard(0, 2048) == 0
    assert npu.resolve_hadamard(2, 100) == 0
    assert npu.resolve_hadamard(2, 0) == 0

    # rotate_weight handles BF16 and (i8/u8 codes, f32 scales) tuples cleanly
    seen = []

    def _fake_rotate(t: torch.Tensor, mode: int) -> torch.Tensor:
        seen.append((tuple(t.shape), t.dtype, mode))
        return t * 2.0

    monkeypatch.setattr(npu, "rotate_bf16", _fake_rotate)
    w_bf16 = torch.ones((4, 128), dtype=torch.bfloat16)
    assert torch.equal(npu.rotate_weight(w_bf16, 0), w_bf16)
    assert torch.equal(npu.rotate_weight(w_bf16, 1), w_bf16 * 2.0)

    codes_i8 = torch.full((4, 128), 10, dtype=torch.int8)
    scales = torch.full((4,), 0.25, dtype=torch.float32)
    out_i8 = npu.rotate_weight((codes_i8, scales), 2)
    assert out_i8.dtype == torch.bfloat16
    torch.testing.assert_close(out_i8.float(), torch.full((4, 128), 5.0))

    codes_u8 = torch.full((4, 128), 138, dtype=torch.uint8)  # 138 - 128 = +10
    out_u8 = npu.rotate_weight((codes_u8, scales), 2)
    assert out_u8.dtype == torch.bfloat16
    torch.testing.assert_close(out_u8.float(), torch.full((4, 128), 5.0))
    assert seen == [((4, 128), torch.bfloat16, 1), ((4, 128), torch.bfloat16, 2), ((4, 128), torch.bfloat16, 2)]
