# SPDX-License-Identifier: GPL-3.0-only
"""The fork's Qwen3.5 GDN fused gated norm (`_fused_gdn_gated_rms_norm`, the
Triton kernel in vllm.models.qwen3_5.common.fused_gdn_gated_norm) against the
plugin's rebind onto strix::gdn_gated_rmsnorm_h128_bf16 (strix_vllm.norm), at
the GDN shapes of the shipped Qwen3.6 / Qwen3.8 recipes: 16 key heads, 32
(Qwen3.6-35B-A3B and its family) or 48 (Qwen3.8-27B) value heads of 128, z read
in place from the packed qkvz projection, x aliasing out as the layer calls it.

Not bitwise by construction (the 128-channel sum of squares in another order,
`__expf` in the gate): the outputs agree within a bf16 rounding. The test prints
the share of equal elements and the largest difference for the report.
STRIX_P6_TIMING=1 also times both under CUDA graphs (printed, not asserted)."""

import os

import pytest
import strix
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

KEY_HEADS, D = 16, 128
EPS = 1e-6


def _fork():
    mod = pytest.importorskip("vllm.models.qwen3_5.common.fused_gdn_gated_norm")
    return mod.fused_gdn_gated_rms_norm


def _triton_wrapper():
    fused = _fork()

    def _fused_gdn_gated_rms_norm(*, out, out_proj, **kwargs):  # the fork's amd/model.py
        fused(out=out, **kwargs)
        return out

    return _fused_gdn_gated_rms_norm


def _inputs(tokens, heads, weight_dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qkv = (2 * KEY_HEADS + heads) * D
    qkvz = torch.randn(tokens, qkv + heads * D, device="cuda", generator=g).bfloat16()
    z = qkvz[:, qkv:]  # [T, HV * 128], row stride of the packed projection
    x = torch.randn(tokens, heads * D, device="cuda", generator=g).bfloat16()
    w = (torch.rand(D, device="cuda", generator=g) + 0.5).to(weight_dtype)
    return x, z, w


def _call(fn, x, z, w, heads, activation, **extra):
    out = x.clone()  # x aliases out, as in forward_cuda
    return fn(out=out, out_proj=None, x=out, z=z, weight=w, eps=EPS, num_v_heads=heads,
              head_v_dim=D, norm_before_gate=True, activation=activation, **extra)


def _reference(x, z, w, heads, activation):
    xf = x.float().view(-1, heads, D)
    zf = z.float().reshape(-1, heads, D)
    act = torch.sigmoid(zf) if activation == "sigmoid" else F.silu(zf)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w.float() * act
    return y.reshape(x.shape)


@pytest.mark.parametrize("tokens", [1, 4, 8, 33, 517, 1023, 2048])
@pytest.mark.parametrize("heads", [32, 48])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_hip_matches_fork_triton(tokens, heads, weight_dtype, activation):
    from strix_vllm import norm

    triton = _triton_wrapper()
    fallback_calls = 0

    def spy_triton(*args, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        return triton(*args, **kwargs)

    hip = norm._wrap_fused_norm(spy_triton)
    x, z, w = _inputs(tokens, heads, weight_dtype, seed=tokens * 7 + heads)
    want = _call(triton, x, z, w, heads, activation)
    got = _call(hip, x, z, w, heads, activation)
    assert fallback_calls == 0, "wrapped fused norm silently fell back to Triton"
    assert got.shape == want.shape and got.dtype == torch.bfloat16 and got.is_contiguous()
    equal = float((got == want).float().mean())
    diff = float((got.float() - want.float()).abs().max())
    print(f"T={tokens} HV={heads} w={weight_dtype} {activation}: "
          f"{100 * equal:.2f} % bitwise equal, max |diff| {diff:.3g}")
    torch.testing.assert_close(got, want, rtol=1.6e-2, atol=1e-2)
    # Both within a bf16 rounding of the fp32 reference.
    ref = _reference(x, z, w, heads, activation)
    torch.testing.assert_close(got.float(), ref, rtol=1.6e-2, atol=1e-2)
    torch.testing.assert_close(want.float(), ref, rtol=1.6e-2, atol=1e-2)


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_two_rows_per_group_same_bits(weight_dtype, monkeypatch):
    """STRIX_GATED_NORM_TWO_ROWS_FROM=16384 (opt-in) gives each 16-lane group
    two rows from 16,384 rows: a row's bits do not depend on that (the head
    rows of a 1023-token call against the same rows alone, under the
    threshold, and against the default kernel), tail block included."""
    monkeypatch.delenv("STRIX_GATED_NORM_TWO_ROWS_FROM", raising=False)
    g = torch.Generator(device="cuda").manual_seed(4)
    hv, tokens = 48, 1023  # 49,104 rows: a half-full last block
    qkvz = torch.randn(tokens, 2 * hv * D, device="cuda", generator=g).bfloat16()
    x = torch.randn(tokens, hv, D, device="cuda", generator=g).bfloat16()
    z = qkvz[:, hv * D:].reshape(tokens, hv, D)
    w = (torch.rand(D, device="cuda", generator=g) + 0.5).to(weight_dtype)
    one = torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(x, z, w, EPS, 0)
    monkeypatch.setenv("STRIX_GATED_NORM_TWO_ROWS_FROM", "16384")
    full = torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(x, z, w, EPS, 0)
    assert torch.equal(full, one)
    for lo, hi in ((0, 300), (tokens - 300, tokens)):  # 14,400 rows each
        part = torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(x[lo:hi], z[lo:hi], w, EPS, 0)
        assert torch.equal(part, full[lo:hi])


def test_fp8_output_and_odd_layouts_keep_triton():
    """Calls the strix kernel does not take go to the fork's kernel, bit for
    bit (the same Triton kernel)."""
    from strix_vllm import norm

    triton = _triton_wrapper()
    hip = norm._wrap_fused_norm(triton)
    heads = 32
    x, z, w = _inputs(16, heads, torch.bfloat16)
    scale = torch.tensor([0.05], device="cuda")
    out_t = torch.empty(16, heads * D, dtype=torch.float8_e4m3fn, device="cuda")
    out_h = torch.empty_like(out_t)
    triton(out=out_t, out_proj=None, x=x, z=z, weight=w, eps=EPS, num_v_heads=heads,
           head_v_dim=D, norm_before_gate=True, activation="silu", scale=scale)
    got = hip(out=out_h, out_proj=None, x=x, z=z, weight=w, eps=EPS, num_v_heads=heads,
              head_v_dim=D, norm_before_gate=True, activation="silu", scale=scale)
    assert got.data_ptr() == out_h.data_ptr()
    assert torch.equal(out_h.view(torch.uint8), out_t.view(torch.uint8))
    # z misaligned by one element: 16-byte check fails -> Triton.
    qkvz = torch.randn(16, heads * D + 1, device="cuda").bfloat16()
    zm = qkvz[:, 1:]
    want = _call(triton, x, zm, w, heads, "silu")
    got = _call(hip, x, zm, w, heads, "silu")
    assert torch.equal(got, want)


def test_rebind_on_the_fork_module():
    """norm._register_qwen3_5_fused_norm rebinds the global the Qwen3.5
    decoder layers hand to QwenGatedDeltaNetAttention, once."""
    from strix_vllm import norm

    model = pytest.importorskip(norm.QWEN3_5_AMD)
    saved = getattr(model, norm._FUSED_NORM)
    try:
        norm._register_qwen3_5_fused_norm()
        fn = getattr(model, norm._FUSED_NORM)
        assert getattr(fn, "_strix", False)
        norm._register_qwen3_5_fused_norm()
        assert getattr(model, norm._FUSED_NORM) is fn
        orig = getattr(saved, "_strix_orig", saved)
        assert fn._strix_orig is orig
    finally:
        setattr(model, norm._FUSED_NORM, saved)


def _graph_us(fn, reps=200):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / (reps * 20)


@pytest.mark.skipif(not os.environ.get("STRIX_P6_TIMING"), reason="STRIX_P6_TIMING=1")
@pytest.mark.parametrize("tokens", [1, 4, 8, 64, 2048, 8192])
@pytest.mark.parametrize("heads", [32, 48])
def test_timing_under_graphs(tokens, heads, monkeypatch):
    """Triton against the strix kernel as shipped (one row per 16 lanes)
    and, from 16,384 rows, with STRIX_GATED_NORM_TWO_ROWS_FROM=16384."""
    from strix_vllm import norm

    monkeypatch.delenv("STRIX_GATED_NORM_TWO_ROWS_FROM", raising=False)
    triton = _triton_wrapper()
    hip = norm._wrap_fused_norm(triton)
    x, z, w = _inputs(tokens, heads, torch.bfloat16)
    out = x.clone()
    args = dict(out_proj=None, z=z, weight=w, eps=EPS, num_v_heads=heads, head_v_dim=D,
                norm_before_gate=True, activation="silu")
    t_tri = _graph_us(lambda: triton(out=out, x=out, **args))
    t_hip = _graph_us(lambda: hip(out=out, x=out, **args))
    line = f"T={tokens} HV={heads}: Triton {t_tri:.2f} us, strix {t_hip:.2f} us"
    if tokens * heads >= 16384:
        monkeypatch.setenv("STRIX_GATED_NORM_TWO_ROWS_FROM", "16384")  # read at capture
        t_two = _graph_us(lambda: hip(out=out, x=out, **args))
        line += f", strix two rows per group {t_two:.2f} us"
    print(line)
