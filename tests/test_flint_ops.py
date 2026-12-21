# SPDX-License-Identifier: GPL-3.0-only
"""CPU gate / rebind tests and GPU parity tests for Flint HIP ops (C13):
  - strix::flint_rms_norm_bf16 (rms_norm & in-place fused_add_rms_norm)
  - strix::flint_silu_and_mul_bf16
  - strix::flint_qk_norm_rope_bf16
  - python/strix_vllm/models/flint/ops.py plugin wrappers and STRIX_DISABLE gates

CPU tests run anywhere:
    python -m pytest tests/test_flint_ops.py -q -k "not gpu"

Full suite on gfx1151 (inside the test container):
    bench/container/run.sh python -m pytest tests/test_flint_ops.py -q
"""

import importlib
import types

import pytest
import torch

import strix_vllm.models.flint.ops as fo

EPS = 1e-6


def _gpu_available() -> bool:
    try:
        import strix

        return bool(strix.is_supported_device())
    except Exception:
        return False


needs_gpu = pytest.mark.skipif(not _gpu_available(), reason="needs gfx1151")


# ---------------------------------------------------------------------------
# Reference implementations (exact Flint fp32 math from vllm/models/flint/ops)
# ---------------------------------------------------------------------------


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    wf = weight.float()
    rs = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return (xf * rs * wf).to(torch.bfloat16)


def _ref_fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    # Unrounded fp32 sum s = x + residual feeds the norm; bf16(s) is stored to residual.
    s = x.float() + residual.float()
    res_out = s.to(torch.bfloat16)
    rs = torch.rsqrt((s * s).mean(dim=-1, keepdim=True) + eps)
    out = (s * rs * weight.float()).to(torch.bfloat16)
    return out, res_out


def _ref_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    g, u = x.float().chunk(2, dim=-1)
    silu = g / (1.0 + torch.exp(-g))
    return (silu * u).to(torch.bfloat16)


def _ref_qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    t = qkv.shape[0]
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    q_raw, k_raw, v_raw = qkv.split([q_size, kv_size, kv_size], dim=-1)

    def _norm_rope(h: torch.Tensor, num_heads: int, w: torch.Tensor) -> torch.Tensor:
        x = h.view(t, num_heads, head_dim).float()
        rs = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
        # Round-trip to bf16 before RoPE, matching qk_norm_rope.py.
        n = (x * rs * w.float()).to(torch.bfloat16).float()
        if cos_sin_cache is not None:
            cs = cos_sin_cache[positions.long()].float()
            half = head_dim // 2
            cos = cs[:, None, :half]
            sin = cs[:, None, half:]
            n1, n2 = n[..., :half], n[..., half:]
            r1 = n1 * cos - n2 * sin
            r2 = n2 * cos + n1 * sin
            n = torch.cat([r1, r2], dim=-1)
        return n.to(torch.bfloat16).reshape(t, num_heads * head_dim)

    q_out = _norm_rope(q_raw, num_q_heads, q_weight)
    k_out = _norm_rope(k_raw, num_kv_heads, k_weight)
    qkv_out = torch.cat([q_raw, k_out, v_raw], dim=-1)
    return q_out, qkv_out


def _try_flint_triton():
    """Return (norm_mod, qk_mod) with unwrapped Triton functions if vLLM's
    Flint ops are importable, else (None, None)."""
    try:
        norm_mod = importlib.import_module("vllm.models.flint.ops.norm")
        qk_mod = importlib.import_module("vllm.models.flint.ops.qk_norm_rope")
    except Exception:
        return None, None

    def _unwrap(fn):
        while getattr(fn, "_strix_orig", None) is not None:
            fn = fn._strix_orig
        return fn

    return (
        types.SimpleNamespace(
            rms_norm=_unwrap(norm_mod.rms_norm),
            fused_add_rms_norm=_unwrap(norm_mod.fused_add_rms_norm),
            silu_and_mul=_unwrap(norm_mod.silu_and_mul),
        ),
        types.SimpleNamespace(
            qk_norm_rope_cache=_unwrap(qk_mod.qk_norm_rope_cache),
        ),
    )


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    )


def _bf16_ulps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    def _ordered(t: torch.Tensor) -> torch.Tensor:
        u = t.contiguous().view(torch.uint16).to(torch.int32)
        return torch.where((u & 0x8000) != 0, 0x8000 - u, u)

    return (_ordered(a) - _ordered(b)).abs()


def _assert_bf16_close(
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    max_ulp: int = 1,
    allow_cancellation: bool = False,
) -> None:
    assert got.shape == ref.shape and got.dtype == torch.bfloat16
    assert torch.isnan(got).sum() == 0 and torch.isnan(ref).sum() == 0
    if allow_cancellation:
        # An intermediate bf16 round-trip before RoPE can flip a boundary element
        # by 1 bf16 ULP (~0.0078 at |x| ~ 1), which rotates into up to ~0.008 abs
        # even when cos*x1 - sin*x2 cancels near 0.
        torch.testing.assert_close(got.float(), ref.float(), rtol=1.6e-2, atol=1e-2)
        frac = (_bf16_ulps(got, ref) <= max_ulp).float().mean().item()
        assert frac >= 0.999, f"only {frac:.4%} within {max_ulp} bf16 ULP"
    else:
        ulps = _bf16_ulps(got, ref)
        worst = int(ulps.max().item()) if ulps.numel() else 0
        assert worst <= max_ulp, f"max bf16 ULP diff {worst} > {max_ulp}"


def _make_cos_sin(max_pos: int, head_dim: int, device: str = "cuda") -> torch.Tensor:
    half = head_dim // 2
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
    )
    t = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


# ---------------------------------------------------------------------------
# CPU gate & rebind tests (no GPU or vLLM required)
# ---------------------------------------------------------------------------


def _fake_flint_modules():
    def rms_norm(x, w, eps):
        return ("orig_rms", x, w, eps)

    def fused_add_rms_norm(x, r, w, eps):
        return ("orig_fused", x, r, w, eps)

    def silu_and_mul(x):
        return ("orig_silu", x)

    def qk_norm_rope_cache(*args, **kwargs):
        return ("orig_qk", args, kwargs)

    norm_mod = types.SimpleNamespace(
        rms_norm=rms_norm,
        fused_add_rms_norm=fused_add_rms_norm,
        silu_and_mul=silu_and_mul,
    )
    qk_mod = types.SimpleNamespace(qk_norm_rope_cache=qk_norm_rope_cache)
    model_mod = types.SimpleNamespace(
        silu_and_mul=silu_and_mul,
        qk_norm_rope_cache=qk_norm_rope_cache,
    )
    return norm_mod, qk_mod, model_mod


def test_install_norm_rebinds_and_is_idempotent():
    norm_mod, _, _ = _fake_flint_modules()
    orig_rms = norm_mod.rms_norm
    orig_fused = norm_mod.fused_add_rms_norm

    assert fo.install_norm(norm_mod) is True
    assert getattr(norm_mod.rms_norm, "_strix", False)
    assert getattr(norm_mod.fused_add_rms_norm, "_strix", False)
    assert norm_mod.rms_norm._strix_orig is orig_rms
    assert norm_mod.fused_add_rms_norm._strix_orig is orig_fused
    # Second call is a no-op (no double-wrapping).
    assert fo.install_norm(norm_mod) is False
    assert norm_mod.rms_norm._strix_orig is orig_rms


def test_install_silu_mul_rebinds_both_modules_without_double_wrap():
    norm_mod, _, model_mod = _fake_flint_modules()
    orig_silu = norm_mod.silu_and_mul

    assert fo.install_silu_mul(norm_mod, model_mod) is True
    assert getattr(norm_mod.silu_and_mul, "_strix", False)
    assert model_mod.silu_and_mul is norm_mod.silu_and_mul
    assert norm_mod.silu_and_mul._strix_orig is orig_silu
    assert fo.install_silu_mul(norm_mod, model_mod) is False

    # Case where model imported silu_and_mul AFTER ops.norm was already patched.
    norm2, _, _ = _fake_flint_modules()
    assert fo.install_silu_mul(norm2) is True
    model2 = types.SimpleNamespace(silu_and_mul=norm2.silu_and_mul)
    assert fo.install_silu_mul(norm2, model2) is False
    assert model2.silu_and_mul is norm2.silu_and_mul


def test_install_qk_norm_rope_rebinds_both_modules():
    _, qk_mod, model_mod = _fake_flint_modules()
    orig_qk = qk_mod.qk_norm_rope_cache

    assert fo.install_qk_norm_rope(qk_mod, model_mod) is True
    assert getattr(qk_mod.qk_norm_rope_cache, "_strix", False)
    assert model_mod.qk_norm_rope_cache is qk_mod.qk_norm_rope_cache
    assert qk_mod.qk_norm_rope_cache._strix_orig is orig_qk
    assert fo.install_qk_norm_rope(qk_mod, model_mod) is False


@pytest.mark.parametrize(
    "disable_val, expect_norm, expect_silu, expect_qk",
    [
        ("", True, True, True),
        ("all", False, False, False),
        ("flint_norm", False, True, True),
        ("flint_silu_mul", True, False, True),
        ("flint_qk_norm_rope", True, True, False),
        ("flint_norm,flint_qk_norm_rope", False, True, False),
    ],
)
def test_register_disable_gates(
    monkeypatch, disable_val, expect_norm, expect_silu, expect_qk
):
    norm_mod, qk_mod, model_mod = _fake_flint_modules()
    fake_modules = {
        fo.NORM_MODULE: norm_mod,
        fo.QK_MODULE: qk_mod,
        fo.MODEL_MODULE: model_mod,
    }
    if disable_val:
        monkeypatch.setenv("STRIX_DISABLE", disable_val)
    else:
        monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setattr(fo, "_has_op", lambda _name: True)
    monkeypatch.setattr(fo, "_try_import", lambda name: fake_modules.get(name))

    fo.register()

    assert getattr(norm_mod.rms_norm, "_strix", False) is expect_norm
    assert getattr(norm_mod.fused_add_rms_norm, "_strix", False) is expect_norm
    assert getattr(norm_mod.silu_and_mul, "_strix", False) is expect_silu
    assert getattr(model_mod.silu_and_mul, "_strix", False) is expect_silu
    assert getattr(qk_mod.qk_norm_rope_cache, "_strix", False) is expect_qk
    assert getattr(model_mod.qk_norm_rope_cache, "_strix", False) is expect_qk


def test_cpu_fallback_and_off_geometry_gates():
    norm_mod, qk_mod, model_mod = _fake_flint_modules()
    fo.install_norm(norm_mod)
    fo.install_silu_mul(norm_mod, model_mod)
    fo.install_qk_norm_rope(qk_mod, model_mod)

    # CPU tensors must cleanly fall back to the original functions.
    x = torch.randn(4, 2048, dtype=torch.bfloat16)
    r = torch.randn(4, 2048, dtype=torch.bfloat16)
    w = torch.ones(2048, dtype=torch.bfloat16)
    assert not fo.takes_norm(x, w)
    assert not fo.takes_norm(x, w, r)
    assert norm_mod.rms_norm(x, w, EPS)[0] == "orig_rms"
    assert norm_mod.fused_add_rms_norm(x, r, w, EPS)[0] == "orig_fused"

    gu = torch.randn(4, 2048, dtype=torch.bfloat16)
    assert not fo.takes_silu_mul(gu)
    assert norm_mod.silu_and_mul(gu)[0] == "orig_silu"
    assert model_mod.silu_and_mul(gu)[0] == "orig_silu"

    qkv = torch.randn(4, (32 + 8) * 128, dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int64)
    qw = torch.ones(128, dtype=torch.bfloat16)
    kw = torch.ones(128, dtype=torch.bfloat16)
    cs = torch.ones(16, 128, dtype=torch.float32)
    assert not fo.takes_qk_norm_rope(
        qkv, pos, qw, kw, cs, None, None, None, 32, 4, 128
    )
    # Also rejects fused cache and launch_dependents regardless of device.
    dummy_cache = torch.empty(1, 16, 4, 128, dtype=torch.bfloat16)
    assert not fo.takes_qk_norm_rope(
        qkv, pos, qw, kw, cs, dummy_cache, dummy_cache, pos, 32, 4, 128
    )
    assert not fo.takes_qk_norm_rope(
        qkv, pos, qw, kw, cs, None, None, None, 32, 4, 128, launch_dependents=True
    )
    res = model_mod.qk_norm_rope_cache(
        qkv, pos, qw, kw, EPS, cs, dummy_cache, dummy_cache, pos, 32, 4, 128
    )
    assert res[0] == "orig_qk"


# ---------------------------------------------------------------------------
# GPU parity tests
# ---------------------------------------------------------------------------


@needs_gpu
@pytest.mark.parametrize("h", [128, 2048, 4096, 6144, 8192])
@pytest.mark.parametrize("t", [1, 16, 128, 2048])
def test_gpu_rms_norm(h, t):
    g = torch.Generator(device="cuda").manual_seed(h * 31 + t)
    x = torch.randn(t, h, generator=g, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(h, generator=g, device="cuda") * 0.25 + 1.0).bfloat16()
    out = torch.empty_like(x)
    torch.ops.strix.flint_rms_norm_bf16(out, x, w, None, EPS)

    ref = _ref_rms_norm(x, w, EPS)
    _assert_bf16_close(out, ref)

    norm_triton, _ = _try_flint_triton()
    if norm_triton is not None and (h & (h - 1)) == 0:
        t_ref = norm_triton.rms_norm(x, w, EPS)
        _assert_bf16_close(out, t_ref)


@needs_gpu
@pytest.mark.parametrize("h", [2048, 4096, 8192])
@pytest.mark.parametrize("t", [1, 16, 128, 2048])
def test_gpu_fused_add_rms_norm_inplace(h, t):
    g = torch.Generator(device="cuda").manual_seed(100 + h + t)
    x_orig = torch.randn(t, h, generator=g, device="cuda", dtype=torch.bfloat16)
    r_orig = (torch.randn(t, h, generator=g, device="cuda") * 4.0).bfloat16()
    w = (torch.randn(h, generator=g, device="cuda") * 0.25 + 1.0).bfloat16()

    ref_out, ref_res = _ref_fused_add_rms_norm(x_orig, r_orig, w, EPS)

    # In-place (out aliases x), matching vllm/models/flint/ops/norm.py.
    x = x_orig.clone()
    r = r_orig.clone()
    torch.ops.strix.flint_rms_norm_bf16(x, x, w, r, EPS)
    assert _bits_equal(r, ref_res)
    _assert_bf16_close(x, ref_out)

    # Out-of-place also works.
    out = torch.empty_like(x_orig)
    r2 = r_orig.clone()
    torch.ops.strix.flint_rms_norm_bf16(out, x_orig, w, r2, EPS)
    assert _bits_equal(r2, ref_res)
    assert _bits_equal(out, x)

    norm_triton, _ = _try_flint_triton()
    if norm_triton is not None and (h & (h - 1)) == 0:
        xt, rt = x_orig.clone(), r_orig.clone()
        t_out, t_res = norm_triton.fused_add_rms_norm(xt, rt, w, EPS)
        assert _bits_equal(r, t_res)
        _assert_bf16_close(x, t_out)


@needs_gpu
def test_gpu_fused_add_rms_norm_unrounded_sum():
    """Verify fused_add_rms_norm normalizes unrounded fp32 (x + residual), not bf16(x + residual)."""
    h = 2048
    # 1.0 + 0.003891 rounds to 1.0 in bf16, so bf16(x + residual) is 1.0 everywhere,
    # while unrounded fp32 (x + residual) shifts rs enough that 1/4 of columns change
    # by 1 bf16 ULP under w = 0.99609375.
    r_orig = torch.ones(4, h, device="cuda", dtype=torch.bfloat16)
    x_orig = torch.full((4, h), 0.0038909912, device="cuda", dtype=torch.bfloat16)
    x_orig[:, 0::4] = 0.0
    w = torch.full((h,), 0.99609375, device="cuda", dtype=torch.bfloat16)
    ref_out, ref_res = _ref_fused_add_rms_norm(x_orig, r_orig, w, EPS)
    wrong_rounded_out = _ref_rms_norm(ref_res, w, EPS)
    assert not _bits_equal(ref_out, wrong_rounded_out)

    x, r = x_orig.clone(), r_orig.clone()
    torch.ops.strix.flint_rms_norm_bf16(x, x, w, r, EPS)
    assert _bits_equal(r, ref_res)
    assert _bits_equal(x, ref_out)


@needs_gpu
def test_gpu_rms_norm_strided_and_empty():
    h = 2048
    w = torch.ones(h, device="cuda", dtype=torch.bfloat16)
    # Strided x view (padded row stride).
    wide = torch.randn(32, h + 64, device="cuda", dtype=torch.bfloat16)
    xs = wide[:, :h]
    out = torch.empty(32, h, device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.flint_rms_norm_bf16(out, xs, w, None, EPS)
    _assert_bf16_close(out, _ref_rms_norm(xs, w, EPS))

    # Empty batch (T = 0).
    empty = torch.empty(0, h, device="cuda", dtype=torch.bfloat16)
    empty_out = torch.empty_like(empty)
    torch.ops.strix.flint_rms_norm_bf16(empty_out, empty, w, None, EPS)


@needs_gpu
@pytest.mark.parametrize("d", [128, 1024, 1536, 2048, 6144])
@pytest.mark.parametrize("t", [1, 16, 128, 2048])
def test_gpu_silu_and_mul(d, t):
    g = torch.Generator(device="cuda").manual_seed(200 + d + t)
    x = (torch.randn(t, 2 * d, generator=g, device="cuda") * 3.0).bfloat16()
    out = torch.empty(t, d, device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.flint_silu_and_mul_bf16(out, x)

    ref = _ref_silu_and_mul(x)
    _assert_bf16_close(out, ref)

    norm_triton, _ = _try_flint_triton()
    if norm_triton is not None and d % min(d, 1024) == 0:
        t_ref = norm_triton.silu_and_mul(x)
        _assert_bf16_close(out, t_ref)


@needs_gpu
def test_gpu_silu_and_mul_strided_extremes_and_empty():
    d = 1024
    wide = torch.randn(32, 2 * d + 64, device="cuda", dtype=torch.bfloat16)
    xs = wide[:, : 2 * d]
    # Extreme gate values (overflow/underflow/zero).
    xs[0, :d] = 200.0
    xs[1, :d] = -200.0
    xs[2, :d] = 0.0
    out = torch.empty(32, d, device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.flint_silu_and_mul_bf16(out, xs)
    _assert_bf16_close(out, _ref_silu_and_mul(xs))

    # Empty batch (T = 0).
    empty = torch.empty(0, 2 * d, device="cuda", dtype=torch.bfloat16)
    empty_out = torch.empty(0, d, device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.flint_silu_and_mul_bf16(empty_out, empty)


@needs_gpu
@pytest.mark.parametrize("t", [1, 16, 128, 2048])
@pytest.mark.parametrize("use_rope", [True, False])
def test_gpu_qk_norm_rope_flint(t, use_rope):
    hq, hkv, d = 32, 4, 128
    g = torch.Generator(device="cuda").manual_seed(300 + t + int(use_rope))
    qkv_orig = torch.randn(
        t, (hq + 2 * hkv) * d, generator=g, device="cuda", dtype=torch.bfloat16
    )
    qw = (torch.randn(d, generator=g, device="cuda") * 0.25 + 1.0).bfloat16()
    kw = (torch.randn(d, generator=g, device="cuda") * 0.25 + 1.0).bfloat16()
    positions = torch.randint(0, 4096, (t,), generator=g, device="cuda", dtype=torch.int64)
    cos_sin = _make_cos_sin(4096, d) if use_rope else None

    ref_q, ref_qkv = _ref_qk_norm_rope(
        qkv_orig, positions, qw, kw, cos_sin, EPS, hq, hkv, d
    )

    qkv = qkv_orig.clone()
    q_out = torch.empty(t, hq * d, device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.flint_qk_norm_rope_bf16(
        q_out, qkv, positions, qw, kw, cos_sin, EPS, hq, hkv, d
    )

    q_size = hq * d
    kv_size = hkv * d
    # V slice must be bitwise untouched.
    assert _bits_equal(qkv[:, q_size + kv_size :], qkv_orig[:, q_size + kv_size :])
    _assert_bf16_close(q_out, ref_q, allow_cancellation=use_rope)
    _assert_bf16_close(
        qkv[:, q_size : q_size + kv_size],
        ref_qkv[:, q_size : q_size + kv_size],
        allow_cancellation=use_rope,
    )

    _, qk_triton = _try_flint_triton()
    if qk_triton is not None:
        qkv_t = qkv_orig.clone()
        q_t = qk_triton.qk_norm_rope_cache(
            qkv_t, positions, qw, kw, EPS, cos_sin, None, None, None, hq, hkv, d
        )
        _assert_bf16_close(q_out, q_t, allow_cancellation=use_rope)
        _assert_bf16_close(
            qkv[:, q_size : q_size + kv_size],
            qkv_t[:, q_size : q_size + kv_size],
            allow_cancellation=use_rope,
        )


@needs_gpu
@pytest.mark.parametrize(
    "hq,hkv,d,pos_dtype",
    [
        (5, 2, 128, torch.int32),  # odd Hq (mixed Q/K wave + unused half-wave), int32 pos
        (16, 4, 64, torch.int64),
        (16, 2, 256, torch.int64),
    ],
)
def test_gpu_qk_norm_rope_variants_and_strided(hq, hkv, d, pos_dtype):
    t = 140
    qkv_cols = (hq + 2 * hkv) * d
    wide = torch.randn(t, qkv_cols + 64, device="cuda", dtype=torch.bfloat16)
    qkv = wide[:, :qkv_cols]
    qkv_orig = qkv.clone()
    qw = (torch.randn(d, device="cuda") * 0.25 + 1.0).bfloat16()
    kw = (torch.randn(d, device="cuda") * 0.25 + 1.0).bfloat16()
    positions = torch.arange(t, device="cuda", dtype=pos_dtype)
    cos_sin = _make_cos_sin(256, d)

    ref_q, ref_qkv = _ref_qk_norm_rope(
        qkv_orig, positions, qw, kw, cos_sin, EPS, hq, hkv, d
    )
    q_out = torch.empty(t, hq * d, device="cuda", dtype=torch.bfloat16)
    torch.ops.strix.flint_qk_norm_rope_bf16(
        q_out, qkv, positions, qw, kw, cos_sin, EPS, hq, hkv, d
    )

    q_size, kv_size = hq * d, hkv * d
    assert _bits_equal(qkv[:, q_size + kv_size :], qkv_orig[:, q_size + kv_size :])
    _assert_bf16_close(q_out, ref_q, allow_cancellation=True)
    _assert_bf16_close(
        qkv[:, q_size : q_size + kv_size],
        ref_qkv[:, q_size : q_size + kv_size],
        allow_cancellation=True,
    )

    # Empty batch (T = 0).
    empty_qkv = torch.empty(0, qkv_cols, device="cuda", dtype=torch.bfloat16)
    empty_q = torch.empty(0, q_size, device="cuda", dtype=torch.bfloat16)
    empty_pos = torch.empty(0, device="cuda", dtype=pos_dtype)
    torch.ops.strix.flint_qk_norm_rope_bf16(
        empty_q, empty_qkv, empty_pos, qw, kw, cos_sin, EPS, hq, hkv, d
    )


@needs_gpu
def test_gpu_wrappers():
    fallback_calls = 0

    def spy_rms(x, w, eps):
        nonlocal fallback_calls
        fallback_calls += 1
        return _ref_rms_norm(x, w, eps)

    def spy_fused(x, r, w, eps):
        nonlocal fallback_calls
        fallback_calls += 1
        o, ro = _ref_fused_add_rms_norm(x, r, w, eps)
        x.copy_(o)
        r.copy_(ro)
        return x, r

    def spy_silu(x):
        nonlocal fallback_calls
        fallback_calls += 1
        return _ref_silu_and_mul(x)

    def spy_qk(*args, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        return torch.empty(
            (args[0].shape[0], args[9] * args[11]),
            dtype=args[0].dtype,
            device=args[0].device,
        )

    norm_mod = types.SimpleNamespace(
        rms_norm=spy_rms, fused_add_rms_norm=spy_fused, silu_and_mul=spy_silu
    )
    qk_mod = types.SimpleNamespace(qk_norm_rope_cache=spy_qk)
    model_mod = types.SimpleNamespace(
        silu_and_mul=spy_silu, qk_norm_rope_cache=spy_qk
    )
    assert fo.install_norm(norm_mod)
    assert fo.install_silu_mul(norm_mod, model_mod)
    assert fo.install_qk_norm_rope(qk_mod, model_mod)

    x = torch.randn(16, 2048, device="cuda", dtype=torch.bfloat16)
    r = torch.randn(16, 2048, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(2048, device="cuda", dtype=torch.bfloat16)
    _assert_bf16_close(norm_mod.rms_norm(x, w, EPS), _ref_rms_norm(x, w, EPS))

    ref_o, ref_r = _ref_fused_add_rms_norm(x, r, w, EPS)
    x_in, r_in = x.clone(), r.clone()
    out_x, out_r = norm_mod.fused_add_rms_norm(x_in, r_in, w, EPS)
    assert out_x is x_in and out_r is r_in
    assert _bits_equal(out_r, ref_r)
    _assert_bf16_close(out_x, ref_o)

    gu = torch.randn(16, 2048, device="cuda", dtype=torch.bfloat16)
    _assert_bf16_close(model_mod.silu_and_mul(gu), _ref_silu_and_mul(gu))

    hq, hkv, d = 32, 4, 128
    qkv = torch.randn(16, (hq + 2 * hkv) * d, device="cuda", dtype=torch.bfloat16)
    qkv_orig = qkv.clone()
    pos = torch.arange(16, device="cuda", dtype=torch.int64)
    qw = torch.ones(d, device="cuda", dtype=torch.bfloat16)
    kw = torch.ones(d, device="cuda", dtype=torch.bfloat16)
    cs = _make_cos_sin(64, d)
    ref_q, _ = _ref_qk_norm_rope(qkv_orig, pos, qw, kw, cs, EPS, hq, hkv, d)
    got_q = model_mod.qk_norm_rope_cache(
        qkv, pos, qw, kw, EPS, cs, None, None, None, hq, hkv, d
    )
    _assert_bf16_close(got_q, ref_q, allow_cancellation=True)
    assert fallback_calls == 0

    # Passing k_cache triggers the fallback cleanly.
    k_cache = torch.empty(1, 16, hkv, d, device="cuda", dtype=torch.bfloat16)
    model_mod.qk_norm_rope_cache(
        qkv, pos, qw, kw, EPS, cs, k_cache, k_cache, pos, hq, hkv, d
    )
    assert fallback_calls == 1


@needs_gpu
def test_gpu_cuda_graph():
    """Capture and replay all 3 Flint ops under a single CUDA graph."""
    t, h, d_mlp, hq, hkv, d = 16, 2048, 1024, 32, 4, 128
    x = torch.randn(t, h, device="cuda", dtype=torch.bfloat16)
    x_add_init = torch.randn(t, h, device="cuda", dtype=torch.bfloat16)
    r_init = torch.randn(t, h, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(h, device="cuda") * 0.25 + 1.0).bfloat16()
    gu = torch.randn(t, 2 * d_mlp, device="cuda", dtype=torch.bfloat16)
    qkv_init = torch.randn(t, (hq + 2 * hkv) * d, device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(t, device="cuda", dtype=torch.int64)
    qw = (torch.randn(d, device="cuda") * 0.25 + 1.0).bfloat16()
    kw = (torch.randn(d, device="cuda") * 0.25 + 1.0).bfloat16()
    cs = _make_cos_sin(64, d)

    ref_norm = _ref_rms_norm(x, w, EPS)
    ref_add_out, ref_add_res = _ref_fused_add_rms_norm(x_add_init, r_init, w, EPS)
    ref_silu = _ref_silu_and_mul(gu)
    ref_q_rope, ref_qkv_rope = _ref_qk_norm_rope(
        qkv_init, pos, qw, kw, cs, EPS, hq, hkv, d
    )
    ref_q_norope, _ = _ref_qk_norm_rope(
        qkv_init, pos, qw, kw, None, EPS, hq, hkv, d
    )

    out_norm = torch.empty_like(x)
    x_add = x_add_init.clone()
    r_add = r_init.clone()
    out_silu = torch.empty(t, d_mlp, device="cuda", dtype=torch.bfloat16)
    qkv_rope = qkv_init.clone()
    q_rope = torch.empty(t, hq * d, device="cuda", dtype=torch.bfloat16)
    qkv_norope = qkv_init.clone()
    q_norope = torch.empty(t, hq * d, device="cuda", dtype=torch.bfloat16)

    def _run():
        torch.ops.strix.flint_rms_norm_bf16(out_norm, x, w, None, EPS)
        torch.ops.strix.flint_rms_norm_bf16(x_add, x_add, w, r_add, EPS)
        torch.ops.strix.flint_silu_and_mul_bf16(out_silu, gu)
        torch.ops.strix.flint_qk_norm_rope_bf16(
            q_rope, qkv_rope, pos, qw, kw, cs, EPS, hq, hkv, d
        )
        torch.ops.strix.flint_qk_norm_rope_bf16(
            q_norope, qkv_norope, pos, qw, kw, None, EPS, hq, hkv, d
        )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _run()
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run()

    out_norm.zero_()
    x_add.copy_(x_add_init)
    r_add.copy_(r_init)
    out_silu.zero_()
    qkv_rope.copy_(qkv_init)
    q_rope.zero_()
    qkv_norope.copy_(qkv_init)
    q_norope.zero_()

    graph.replay()
    torch.cuda.synchronize()

    q_size, kv_size = hq * d, hkv * d
    _assert_bf16_close(out_norm, ref_norm)
    assert _bits_equal(r_add, ref_add_res)
    _assert_bf16_close(x_add, ref_add_out)
    _assert_bf16_close(out_silu, ref_silu)
    _assert_bf16_close(q_rope, ref_q_rope, allow_cancellation=True)
    _assert_bf16_close(
        qkv_rope[:, q_size : q_size + kv_size],
        ref_qkv_rope[:, q_size : q_size + kv_size],
        allow_cancellation=True,
    )
    _assert_bf16_close(q_norope, ref_q_norope)
