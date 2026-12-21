# SPDX-License-Identifier: GPL-3.0-only
"""Qwen3.5 / 3.6 / 3.8 fused QK-RMSNorm + partial RoPE + gate copy and
post-attention sigmoid-gate multiply: CPU gate/rebind tests, GPU parity against
PyTorch reference and vLLM Triton kernels, and CUDA-graph capture."""

import importlib
import types

import pytest
import torch

from strix_vllm.models.qwen3_5 import qk_norm as qk_mod

try:
    import strix

    _GPU = strix.is_supported_device()
except Exception:
    _GPU = False

gpu = pytest.mark.skipif(not _GPU, reason="needs gfx1151")
EPS = 1e-6


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    )


def _ref_qk_rmsnorm_rope_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    mrope_section=None,
    norm_beta: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_tokens = q_gate.shape[0]
    half = rotary_dim // 2

    qg = q_gate.contiguous().view(n_tokens, num_q_heads, 2, head_dim)
    q_raw = qg[:, :, 0, :]
    gate_out = qg[:, :, 1, :].contiguous().view(n_tokens, num_q_heads * head_dim)
    k_raw = k.contiguous().view(n_tokens, num_kv_heads, head_dim)

    def _norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = (xf * xf).mean(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(var + eps)
        return (xf * inv_rms * (w.float() + norm_beta)).to(x.dtype).float()

    q_norm = _norm(q_raw, q_weight)
    k_norm = _norm(k_raw, k_weight)

    if positions.ndim == 2:
        sec_h, sec_w = mrope_section[1], mrope_section[2]
        j = torch.arange(half, device=positions.device)
        is_h = (j % 3 == 1) & (j < 3 * sec_h)
        is_w = (j % 3 == 2) & (j < 3 * sec_w)
        pos_t = positions[0].long().unsqueeze(-1)
        pos_h = positions[1].long().unsqueeze(-1)
        pos_w = positions[2].long().unsqueeze(-1)
        pos = torch.where(is_h, pos_h, torch.where(is_w, pos_w, pos_t))
        cos = cos_sin_cache[pos, j].float()
        sin = cos_sin_cache[pos, j + half].float()
    else:
        cs = cos_sin_cache[positions.long()].float()
        cos = cs[:, :half]
        sin = cs[:, half:rotary_dim]

    def _rope(x: torch.Tensor) -> torch.Tensor:
        x1 = x[:, :, :half]
        x2 = x[:, :, half:rotary_dim]
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        out = x.clone()
        out[:, :, :half] = x1 * c - x2 * s
        out[:, :, half:rotary_dim] = x2 * c + x1 * s
        return out.to(q_gate.dtype)

    q_out = _rope(q_norm).contiguous().view(n_tokens, num_q_heads * head_dim)
    k_out = _rope(k_norm).contiguous().view(n_tokens, num_kv_heads * head_dim)
    return q_out, k_out, gate_out


def _ref_sigmoid_gate_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (x.float() * torch.sigmoid(gate.float())).to(x.dtype)


def _make_qk_inputs(
    n_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    *,
    device: str = "cuda",
    packed_qkv: bool = True,
    mrope: bool = False,
    pos_transposed: bool = False,
    pos_dtype: torch.dtype = torch.int64,
    weight_dtype: torch.dtype = torch.bfloat16,
    cache_dtype: torch.dtype = torch.bfloat16,
    max_pos: int = 4096,
    seed: int = 0,
):
    g = torch.Generator(device=device).manual_seed(seed)
    q_gate_w = num_q_heads * 2 * head_dim
    kv_w = num_kv_heads * head_dim
    if packed_qkv:
        qkv = torch.randn(n_tokens, q_gate_w + 2 * kv_w, generator=g, device=device).bfloat16()
        q_gate, k, _ = qkv.split([q_gate_w, kv_w, kv_w], dim=-1)
    else:
        q_gate = torch.randn(n_tokens, q_gate_w, generator=g, device=device).bfloat16()
        k = torch.randn(n_tokens, kv_w, generator=g, device=device).bfloat16()
    q_weight = (torch.randn(head_dim, generator=g, device=device) * 0.25).to(weight_dtype)
    k_weight = (torch.randn(head_dim, generator=g, device=device) * 0.25).to(weight_dtype)

    half = rotary_dim // 2
    angles = torch.randn(max_pos, half, generator=g, device=device)
    cos_sin_cache = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).to(cache_dtype)

    if mrope:
        if pos_transposed:
            positions = torch.randint(
                0, max_pos, (n_tokens, 3), generator=g, device=device, dtype=pos_dtype
            ).transpose(0, 1)
        else:
            positions = torch.randint(
                0, max_pos, (3, n_tokens), generator=g, device=device, dtype=pos_dtype
            )
        sec_t = half - 2 * (half // 3)
        sec_h = half // 3
        sec_w = half // 3
        mrope_section = [sec_t, sec_h, sec_w]
    else:
        positions = torch.randint(
            0, max_pos, (n_tokens,), generator=g, device=device, dtype=pos_dtype
        )
        mrope_section = None
    return q_gate, k, q_weight, k_weight, cos_sin_cache, positions, mrope_section


def _call_hip_qk(
    q_gate,
    k,
    q_weight,
    k_weight,
    cos_sin_cache,
    positions,
    eps,
    num_q_heads,
    num_kv_heads,
    head_dim,
    rotary_dim,
    mrope_section=None,
    norm_beta=0.0,
):
    n_tokens = q_gate.shape[0]
    q_out = torch.empty((n_tokens, num_q_heads * head_dim), dtype=q_gate.dtype, device=q_gate.device)
    k_out = torch.empty((n_tokens, num_kv_heads * head_dim), dtype=k.dtype, device=k.device)
    gate_out = torch.empty_like(q_out)
    if positions.ndim == 2:
        sec_t, sec_h, sec_w = mrope_section
    else:
        sec_t, sec_h, sec_w = -1, 0, 0
    torch.ops.strix.fused_qk_rmsnorm_rope_gate_bf16(
        q_out,
        k_out,
        gate_out,
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        float(eps),
        num_q_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        sec_t,
        sec_h,
        sec_w,
        float(norm_beta),
    )
    return q_out, k_out, gate_out


# ---- CPU gate & rebind tests ------------------------------------------------


@pytest.mark.parametrize(
    "hq,hkv,d,rot",
    [(24, 4, 256, 64), (16, 2, 256, 64), (8, 2, 128, 128), (4, 2, 64, 32), (4, 2, 256, 60)],
)
@pytest.mark.parametrize("mrope", [False, True])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
def test_takes_qk_norm_accepts(hq, hkv, d, rot, mrope, w_dtype):
    q_gate, k, qw, kw, cache, pos, sec = _make_qk_inputs(
        16, hq, hkv, d, rot, device="cpu", mrope=mrope, weight_dtype=w_dtype, cache_dtype=w_dtype
    )
    assert qk_mod.takes_qk_norm(q_gate, k, qw, kw, cache, pos, hq, hkv, d, rot, sec)


def test_takes_qk_norm_accepts_empty_and_single_token():
    for t in (0, 1):
        q_gate, k, qw, kw, cache, pos, sec = _make_qk_inputs(
            t, 24, 4, 256, 64, device="cpu", pos_dtype=torch.int32
        )
        assert qk_mod.takes_qk_norm(q_gate, k, qw, kw, cache, pos, 24, 4, 256, 64, sec)


def test_takes_qk_norm_refuses():
    hq, hkv, d, rot = 16, 2, 256, 64
    q_gate, k, qw, kw, cache, pos, sec = _make_qk_inputs(16, hq, hkv, d, rot, device="cpu")
    # Bad head_dim / rotary_dim.
    assert not qk_mod.takes_qk_norm(q_gate, k, qw, kw, cache, pos, hq, hkv, 96, 64, None)
    assert not qk_mod.takes_qk_norm(q_gate, k, qw, kw, cache, pos, hq, hkv, d, 63, None)
    assert not qk_mod.takes_qk_norm(q_gate, k, qw, kw, cache, pos, hq, hkv, d, 0, None)
    assert not qk_mod.takes_qk_norm(q_gate, k, qw, kw, cache, pos, hq, hkv, d, d + 2, None)
    # Wrong dtypes.
    assert not qk_mod.takes_qk_norm(q_gate.half(), k.half(), qw, kw, cache, pos, hq, hkv, d, rot)
    assert not qk_mod.takes_qk_norm(q_gate, k, qw.half(), kw, cache, pos, hq, hkv, d, rot)
    assert not qk_mod.takes_qk_norm(q_gate, k, qw, kw, cache.half(), pos, hq, hkv, d, rot)
    assert not qk_mod.takes_qk_norm(q_gate, k, qw, kw, cache, pos.short(), hq, hkv, d, rot)
    # Misaligned stride / pointer.
    bad_qg = torch.zeros(16, hq * 2 * d + 4, dtype=torch.bfloat16)[:, : hq * 2 * d]
    assert not qk_mod.takes_qk_norm(bad_qg, k, qw, kw, cache, pos, hq, hkv, d, rot)
    bad_w = torch.zeros(d + 1, dtype=torch.bfloat16)[1:]
    assert not qk_mod.takes_qk_norm(q_gate, k, bad_w, kw, cache, pos, hq, hkv, d, rot)
    # Bad mrope_section / positions mismatch.
    assert not qk_mod.takes_qk_norm(q_gate, k, qw, kw, cache, pos, hq, hkv, d, rot, [11, 11, 10])
    pos2 = torch.zeros((3, 16), dtype=torch.int64)
    assert not qk_mod.takes_qk_norm(q_gate, k, qw, kw, cache, pos2, hq, hkv, d, rot, None)
    assert not qk_mod.takes_qk_norm(q_gate, k, qw, kw, cache, pos2, hq, hkv, d, rot, [10, 10, 10])
    assert not qk_mod.takes_qk_norm(q_gate, k, qw, kw, cache, pos2, hq, hkv, d, rot, [-1, 17, 16])


def test_takes_gate_mul():
    x = torch.randn(16, 6144, dtype=torch.bfloat16)
    g = torch.randn(16, 6144, dtype=torch.bfloat16)
    assert qk_mod.takes_gate_mul(x, g)
    assert qk_mod.takes_gate_mul(x, g, None)
    assert not qk_mod.takes_gate_mul(x, g, torch.tensor(1.0))
    assert not qk_mod.takes_gate_mul(x.half(), g.half())
    assert not qk_mod.takes_gate_mul(x.float(), g.float())
    assert not qk_mod.takes_gate_mul(x[:, ::2], g[:, ::2])
    assert not qk_mod.takes_gate_mul(x.view(4, 4, 6144), g.view(4, 4, 6144))
    assert not qk_mod.takes_gate_mul(x, g[:8])


def test_install_rebind_and_disable_gates(monkeypatch):
    qk_calls = []
    gm_calls = []

    def orig_qk(*args, **kwargs):
        qk_calls.append((args, kwargs))
        return ("orig_qk",)

    def orig_gm(*args, **kwargs):
        gm_calls.append((args, kwargs))
        return "orig_gm"

    mod_qk = types.SimpleNamespace(fused_qk_rmsnorm_rope_gate=orig_qk)
    mod_gm = types.SimpleNamespace(fused_sigmoid_gate_mul=orig_gm)
    mod_q3n = types.SimpleNamespace(
        fused_qk_rmsnorm_rope_gate=orig_qk, fused_sigmoid_gate_mul=orig_gm
    )

    assert qk_mod.install_qk_norm(mod_qk)
    assert not qk_mod.install_qk_norm(mod_qk)  # idempotent
    assert qk_mod.install_qk_norm(mod_q3n, mod_qk.fused_qk_rmsnorm_rope_gate)
    assert mod_q3n.fused_qk_rmsnorm_rope_gate is mod_qk.fused_qk_rmsnorm_rope_gate
    assert mod_qk.fused_qk_rmsnorm_rope_gate._strix is True
    assert mod_qk.fused_qk_rmsnorm_rope_gate._strix_orig is orig_qk

    assert qk_mod.install_gate_mul(mod_gm)
    assert not qk_mod.install_gate_mul(mod_gm)  # idempotent
    assert qk_mod.install_gate_mul(mod_q3n, mod_gm.fused_sigmoid_gate_mul)
    assert mod_q3n.fused_sigmoid_gate_mul is mod_gm.fused_sigmoid_gate_mul
    assert mod_gm.fused_sigmoid_gate_mul._strix is True
    assert mod_gm.fused_sigmoid_gate_mul._strix_orig is orig_gm

    # CPU tensors must cleanly fall back to orig without touching HIP ops.
    q_gate, k, qw, kw, cache, pos, sec = _make_qk_inputs(4, 4, 2, 64, 32, device="cpu")
    assert mod_q3n.fused_qk_rmsnorm_rope_gate(
        q_gate, k, qw, kw, cache, pos, EPS, 4, 2, 64, 32, mrope_section=sec, norm_beta=1.0
    ) == ("orig_qk",)
    assert len(qk_calls) == 1

    x = torch.randn(4, 64, dtype=torch.bfloat16)
    g = torch.randn(4, 64, dtype=torch.bfloat16)
    assert mod_q3n.fused_sigmoid_gate_mul(x, g) == "orig_gm"
    assert mod_q3n.fused_sigmoid_gate_mul(x, g, scale=torch.tensor(1.0)) == "orig_gm"
    assert len(gm_calls) == 2
    assert mod_q3n.fused_sigmoid_gate_mul(x, g, key="fp8_group128") == "orig_gm"
    assert len(gm_calls) == 3

    # Verify STRIX_DISABLE gates independently via register().
    fresh_qk = types.SimpleNamespace(fused_qk_rmsnorm_rope_gate=orig_qk)
    fresh_gm = types.SimpleNamespace(fused_sigmoid_gate_mul=orig_gm)
    fresh_q3n = types.SimpleNamespace(
        fused_qk_rmsnorm_rope_gate=orig_qk, fused_sigmoid_gate_mul=orig_gm
    )
    fake_mods = {
        qk_mod.QK_NORM_MODULE: fresh_qk,
        qk_mod.GATE_MUL_MODULE: fresh_gm,
        qk_mod.QWEN3_NEXT_MODULE: fresh_q3n,
    }
    monkeypatch.setattr(importlib, "import_module", lambda name: fake_mods[name])
    fake_ops = types.SimpleNamespace(
        fused_qk_rmsnorm_rope_gate_bf16=object(),
        fused_sigmoid_gate_mul_bf16=object(),
    )
    monkeypatch.setattr(torch.ops, "strix", fake_ops, raising=False)

    monkeypatch.setenv("STRIX_DISABLE", "qwen3_5_qk_norm")
    qk_mod.register()
    assert fresh_qk.fused_qk_rmsnorm_rope_gate is orig_qk
    assert fresh_q3n.fused_qk_rmsnorm_rope_gate is orig_qk
    assert getattr(fresh_gm.fused_sigmoid_gate_mul, "_strix", False)
    assert fresh_q3n.fused_sigmoid_gate_mul is fresh_gm.fused_sigmoid_gate_mul

    # Now disable gate_mul on a fresh set and enable qk_norm.
    fresh_qk2 = types.SimpleNamespace(fused_qk_rmsnorm_rope_gate=orig_qk)
    fresh_gm2 = types.SimpleNamespace(fused_sigmoid_gate_mul=orig_gm)
    fresh_q3n2 = types.SimpleNamespace(
        fused_qk_rmsnorm_rope_gate=orig_qk, fused_sigmoid_gate_mul=orig_gm
    )
    fake_mods.update(
        {
            qk_mod.QK_NORM_MODULE: fresh_qk2,
            qk_mod.GATE_MUL_MODULE: fresh_gm2,
            qk_mod.QWEN3_NEXT_MODULE: fresh_q3n2,
        }
    )
    monkeypatch.setenv("STRIX_DISABLE", "qwen3_5_gate_mul")
    qk_mod.register()
    assert getattr(fresh_qk2.fused_qk_rmsnorm_rope_gate, "_strix", False)
    assert fresh_q3n2.fused_qk_rmsnorm_rope_gate is fresh_qk2.fused_qk_rmsnorm_rope_gate
    assert fresh_gm2.fused_sigmoid_gate_mul is orig_gm
    assert fresh_q3n2.fused_sigmoid_gate_mul is orig_gm


# ---- GPU parity tests: fused_qk_rmsnorm_rope_gate_bf16 ----------------------


@gpu
@pytest.mark.parametrize("n_tokens", [1, 16, 128, 2048])
@pytest.mark.parametrize("hq,hkv", [(24, 4), (16, 2)])
@pytest.mark.parametrize("mrope", [False, True])
@pytest.mark.parametrize("norm_beta", [0.0, 1.0])
def test_qk_norm_rope_gate_matches_reference(n_tokens, hq, hkv, mrope, norm_beta):
    d, rot = 256, 64
    q_gate, k, qw, kw, cache, pos, sec = _make_qk_inputs(
        n_tokens, hq, hkv, d, rot, packed_qkv=True, mrope=mrope, seed=n_tokens + hq * 7
    )
    q_ref, k_ref, g_ref = _ref_qk_rmsnorm_rope_gate(
        q_gate, k, qw, kw, cache, pos, EPS, hq, hkv, d, rot, mrope_section=sec, norm_beta=norm_beta
    )
    q_hip, k_hip, g_hip = _call_hip_qk(
        q_gate, k, qw, kw, cache, pos, EPS, hq, hkv, d, rot, mrope_section=sec, norm_beta=norm_beta
    )
    assert _bits_equal(g_hip, g_ref), "gate_out must be verbatim bitwise identical"
    torch.testing.assert_close(q_hip.float(), q_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_hip.float(), k_ref.float(), atol=2e-2, rtol=2e-2)


@gpu
@pytest.mark.parametrize("n_tokens", [1, 16, 128, 2048])
@pytest.mark.parametrize("hq,hkv", [(24, 4), (16, 2)])
@pytest.mark.parametrize("mrope", [False, True])
def test_qk_norm_rope_gate_matches_triton(n_tokens, hq, hkv, mrope):
    triton_mod = pytest.importorskip("vllm.model_executor.layers.fused_qk_norm_rope")
    d, rot = 256, 64
    q_gate, k, qw, kw, cache, pos, sec = _make_qk_inputs(
        n_tokens, hq, hkv, d, rot, packed_qkv=True, mrope=mrope, seed=100 + n_tokens + hq
    )
    q_ref, k_ref, g_ref = triton_mod.fused_qk_rmsnorm_rope_gate(
        q_gate, k, qw, kw, cache, pos, EPS, hq, hkv, d, rot, mrope_section=sec, norm_beta=1.0
    )
    q_hip, k_hip, g_hip = _call_hip_qk(
        q_gate, k, qw, kw, cache, pos, EPS, hq, hkv, d, rot, mrope_section=sec, norm_beta=1.0
    )
    assert _bits_equal(g_hip, g_ref), "gate_out must match Triton bitwise"
    torch.testing.assert_close(q_hip.float(), q_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_hip.float(), k_ref.float(), atol=2e-2, rtol=2e-2)


@gpu
@pytest.mark.parametrize(
    "d,rot,w_dtype,c_dtype,pos_dtype,pos_t",
    [
        (64, 64, torch.bfloat16, torch.bfloat16, torch.int32, False),
        (128, 64, torch.float32, torch.float32, torch.int32, False),
        (128, 128, torch.bfloat16, torch.float32, torch.int64, True),
        (256, 256, torch.float32, torch.bfloat16, torch.int64, False),
        (256, 60, torch.bfloat16, torch.bfloat16, torch.int32, True),  # rotary_dim % 8 != 0
    ],
)
def test_qk_norm_rope_gate_dims_dtypes_and_strided_mrope(d, rot, w_dtype, c_dtype, pos_dtype, pos_t):
    hq, hkv = 8, 2
    q_gate, k, qw, kw, cache, pos, sec = _make_qk_inputs(
        32,
        hq,
        hkv,
        d,
        rot,
        packed_qkv=True,
        mrope=pos_t,
        pos_transposed=pos_t,
        pos_dtype=pos_dtype,
        weight_dtype=w_dtype,
        cache_dtype=c_dtype,
        seed=d * 10 + rot,
    )
    q_ref, k_ref, g_ref = _ref_qk_rmsnorm_rope_gate(
        q_gate, k, qw, kw, cache, pos, EPS, hq, hkv, d, rot, mrope_section=sec, norm_beta=1.0
    )
    q_hip, k_hip, g_hip = _call_hip_qk(
        q_gate, k, qw, kw, cache, pos, EPS, hq, hkv, d, rot, mrope_section=sec, norm_beta=1.0
    )
    assert _bits_equal(g_hip, g_ref)
    torch.testing.assert_close(q_hip.float(), q_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_hip.float(), k_ref.float(), atol=2e-2, rtol=2e-2)


@gpu
def test_qk_norm_empty_and_extreme_values():
    q_gate0, k0, qw0, kw0, cache0, pos0, sec0 = _make_qk_inputs(0, 24, 4, 256, 64)
    q0, ko0, g0 = _call_hip_qk(q_gate0, k0, qw0, kw0, cache0, pos0, EPS, 24, 4, 256, 64, sec0, 1.0)
    assert q0.shape == (0, 24 * 256) and ko0.shape == (0, 4 * 256) and g0.shape == (0, 24 * 256)

    q_gate, k, qw, kw, cache, pos, sec = _make_qk_inputs(16, 16, 2, 256, 64, packed_qkv=False)
    q_gate[:4] *= 1e-4
    k[:4] *= 1e-4
    q_gate[4:8] *= 1e3
    k[4:8] *= 1e3
    q_ref, k_ref, g_ref = _ref_qk_rmsnorm_rope_gate(
        q_gate, k, qw, kw, cache, pos, EPS, 16, 2, 256, 64, sec, 1.0
    )
    q_hip, k_hip, g_hip = _call_hip_qk(
        q_gate, k, qw, kw, cache, pos, EPS, 16, 2, 256, 64, sec, 1.0
    )
    assert torch.isfinite(q_hip).all() and torch.isfinite(k_hip).all()
    assert _bits_equal(g_hip, g_ref)
    torch.testing.assert_close(q_hip.float(), q_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_hip.float(), k_ref.float(), atol=2e-2, rtol=2e-2)


@gpu
@pytest.mark.parametrize("mrope", [False, True])
def test_qk_norm_cuda_graph(mrope):
    hq, hkv, d, rot = 24, 4, 256, 64
    q_gate, k, qw, kw, cache, pos, sec = _make_qk_inputs(
        8, hq, hkv, d, rot, packed_qkv=True, mrope=mrope, seed=77
    )
    q_ref, k_ref, g_ref = _call_hip_qk(
        q_gate, k, qw, kw, cache, pos, EPS, hq, hkv, d, rot, sec, 1.0
    )
    q_out = torch.empty_like(q_ref)
    k_out = torch.empty_like(k_ref)
    g_out = torch.empty_like(g_ref)
    sec_t, sec_h, sec_w = sec if mrope else (-1, 0, 0)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.ops.strix.fused_qk_rmsnorm_rope_gate_bf16(
            q_out, k_out, g_out, q_gate, k, qw, kw, cache, pos, EPS,
            hq, hkv, d, rot, sec_t, sec_h, sec_w, 1.0,
        )
    torch.cuda.current_stream().wait_stream(s)

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        torch.ops.strix.fused_qk_rmsnorm_rope_gate_bf16(
            q_out, k_out, g_out, q_gate, k, qw, kw, cache, pos, EPS,
            hq, hkv, d, rot, sec_t, sec_h, sec_w, 1.0,
        )
    q_out.zero_()
    k_out.zero_()
    g_out.zero_()
    cg.replay()
    torch.cuda.synchronize()
    assert _bits_equal(q_out, q_ref) and _bits_equal(k_out, k_ref) and _bits_equal(g_out, g_ref)


@gpu
def test_qk_norm_wrapper_gpu():
    hq, hkv, d, rot = 24, 4, 256, 64
    fallback_calls = 0

    def spy_orig(*args, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        return _ref_qk_rmsnorm_rope_gate(*args, **kwargs)

    mod = types.SimpleNamespace(fused_qk_rmsnorm_rope_gate=spy_orig)
    assert qk_mod.install_qk_norm(mod)
    for mrope in (False, True):
        q_gate, k, qw, kw, cache, pos, sec = _make_qk_inputs(
            32, hq, hkv, d, rot, packed_qkv=True, mrope=mrope, seed=19
        )
        q_ref, k_ref, g_ref = _ref_qk_rmsnorm_rope_gate(
            q_gate, k, qw, kw, cache, pos, EPS, hq, hkv, d, rot, mrope_section=sec, norm_beta=1.0
        )
        q_hip, k_hip, g_hip = mod.fused_qk_rmsnorm_rope_gate(
            q_gate, k, qw, kw, cache, pos, EPS, hq, hkv, d, rot, mrope_section=sec, norm_beta=1.0
        )
        assert _bits_equal(g_hip, g_ref)
        torch.testing.assert_close(q_hip.float(), q_ref.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(k_hip.float(), k_ref.float(), atol=2e-2, rtol=2e-2)
    assert fallback_calls == 0, "qk_norm wrapper unexpectedly fell back"


# ---- GPU parity tests: fused_sigmoid_gate_mul_bf16 --------------------------


@gpu
@pytest.mark.parametrize("n_tokens", [1, 16, 128, 2048])
@pytest.mark.parametrize("hidden", [4096, 6144, 7, 13, 259])
def test_sigmoid_gate_mul_matches_reference(n_tokens, hidden):
    g = torch.Generator(device="cuda").manual_seed(n_tokens * 31 + hidden)
    x = (torch.randn(n_tokens, hidden, generator=g, device="cuda") * 2.0).bfloat16()
    gate = (torch.randn(n_tokens, hidden, generator=g, device="cuda") * 4.0).bfloat16()
    out = torch.empty_like(x)
    torch.ops.strix.fused_sigmoid_gate_mul_bf16(out, x, gate)
    ref = _ref_sigmoid_gate_mul(x, gate)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-6, rtol=8e-3)


@gpu
@pytest.mark.parametrize("n_tokens", [1, 16, 128, 2048])
@pytest.mark.parametrize("hidden", [4096, 6144, 259])
def test_sigmoid_gate_mul_matches_triton_bitwise(n_tokens, hidden):
    triton_mod = pytest.importorskip("vllm.kernels.triton.fused_sigmoid_gate_mul")
    g = torch.Generator(device="cuda").manual_seed(n_tokens * 17 + hidden)
    x = (torch.randn(n_tokens, hidden, generator=g, device="cuda") * 2.0).bfloat16()
    gate = (torch.randn(n_tokens, hidden, generator=g, device="cuda") * 4.0).bfloat16()
    ref = triton_mod.fused_sigmoid_gate_mul(x, gate)
    ref = ref[0] if isinstance(ref, tuple) else ref
    out = torch.empty_like(x)
    torch.ops.strix.fused_sigmoid_gate_mul_bf16(out, x, gate)
    assert _bits_equal(out, ref), "fused_sigmoid_gate_mul_bf16 must match Triton bitwise"


@gpu
def test_sigmoid_gate_mul_unaligned_empty_and_extremes():
    # Empty.
    x0 = torch.empty((0, 6144), dtype=torch.bfloat16, device="cuda")
    out0 = torch.empty_like(x0)
    torch.ops.strix.fused_sigmoid_gate_mul_bf16(out0, x0, x0)

    # Unaligned pointers (offset by 1 bf16 = 2 bytes, contiguous).
    buf_x = torch.randn(1025, dtype=torch.bfloat16, device="cuda")
    buf_g = torch.randn(1025, dtype=torch.bfloat16, device="cuda")
    buf_o = torch.empty(1025, dtype=torch.bfloat16, device="cuda")
    xu, gu, ou = buf_x[1:].view(16, 64), buf_g[1:].view(16, 64), buf_o[1:].view(16, 64)
    torch.ops.strix.fused_sigmoid_gate_mul_bf16(ou, xu, gu)
    torch.testing.assert_close(ou.float(), _ref_sigmoid_gate_mul(xu, gu).float(), atol=1e-6, rtol=8e-3)

    # Extreme gate values (-100, 0, +100).
    xe = torch.tensor([[3.5, -2.25, 1.0, 0.0] * 4], dtype=torch.bfloat16, device="cuda")
    ge = torch.tensor([[-100.0, 0.0, 100.0, -200.0] * 4], dtype=torch.bfloat16, device="cuda")
    oe = torch.empty_like(xe)
    torch.ops.strix.fused_sigmoid_gate_mul_bf16(oe, xe, ge)
    assert torch.isfinite(oe).all()
    torch.testing.assert_close(oe.float(), _ref_sigmoid_gate_mul(xe, ge).float(), atol=1e-6, rtol=8e-3)


@gpu
def test_sigmoid_gate_mul_wrapper_and_cuda_graph():
    fallback_calls = 0

    def spy_orig(x, gate, scale=None, key=None):
        nonlocal fallback_calls
        fallback_calls += 1
        return (_ref_sigmoid_gate_mul(x, gate), None)

    mod = types.SimpleNamespace(fused_sigmoid_gate_mul=spy_orig)
    assert qk_mod.install_gate_mul(mod)

    x = torch.randn(16, 6144, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn(16, 6144, dtype=torch.bfloat16, device="cuda")
    out_w, scale_w = mod.fused_sigmoid_gate_mul(x, gate)
    assert fallback_calls == 0
    assert scale_w is None
    torch.testing.assert_close(out_w.float(), _ref_sigmoid_gate_mul(x, gate).float(), atol=1e-6, rtol=8e-3)

    # Non-None scale falls back.
    mod.fused_sigmoid_gate_mul(x, gate, scale=torch.tensor(1.0, device="cuda"))
    assert fallback_calls == 1

    # Non-None key falls back.
    mod.fused_sigmoid_gate_mul(x, gate, key="fp8_group128")
    assert fallback_calls == 2

    # CUDA graph capture & replay.
    out = torch.empty_like(x)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.ops.strix.fused_sigmoid_gate_mul_bf16(out, x, gate)
    torch.cuda.current_stream().wait_stream(s)

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        torch.ops.strix.fused_sigmoid_gate_mul_bf16(out, x, gate)
    out.zero_()
    cg.replay()
    torch.cuda.synchronize()
    assert _bits_equal(out, out_w)
