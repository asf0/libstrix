# SPDX-License-Identifier: GPL-3.0-only
"""CPU gate / rebind tests and GPU parity tests for Qwen4Exp HC HIP ops (C8):
  - strix::hc_silu_bf16
  - strix::hc_gate_mix_bf16
  - strix::hc_combine_bf16
  - strix::grouped_gemma_rmsnorm_bf16
  - python/strix_vllm/models/qwen4/hc_ops.py plugin wrappers, STRIX_DISABLE gates, and
    torch.compile(fullgraph=True) safety.

CPU tests run anywhere:
    python -m pytest tests/test_hc_ops.py -q -k "not gpu"

Full suite on gfx1151 (inside the test container):
    bench/container/run.sh python -m pytest tests/test_hc_ops.py -q
"""

import importlib
import types

import pytest
import torch

import strix_vllm.models.qwen4.hc_ops as ho

EPS = 1e-6


def _gpu_available() -> bool:
    try:
        import strix

        return bool(strix.is_supported_device())
    except Exception:
        return False


needs_gpu = pytest.mark.skipif(not _gpu_available(), reason="needs gfx1151")


# ---------------------------------------------------------------------------
# PyTorch fp32 references & Triton unwrapping helpers
# ---------------------------------------------------------------------------


def _ref_hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    v = x.float() / hc_count
    return (v * torch.sigmoid(v)).to(torch.bfloat16)


def _ref_hc_gate_mix(
    x: torch.Tensor, gate: torch.Tensor, hc_count: int
) -> torch.Tensor:
    n, dim = x.shape
    hc_dim = dim // hc_count
    xf = x.float().view(n, hc_count, hc_dim)
    gf = gate.float().view(n, hc_count, hc_dim)
    return (torch.sigmoid(gf) * xf).sum(dim=1).div(hc_count).to(torch.bfloat16)


def _ref_hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    n, dim = residual.shape
    hc_dim = dim // hc_count
    inj = 2.0 * torch.sigmoid(injection_logits.float() / hc_count)
    res_f = residual.float().view(n, hc_count, hc_dim)
    blk_f = block_output.float().unsqueeze(1)
    return (res_f + blk_f * inj.unsqueeze(-1)).to(torch.bfloat16).view(n, dim)


def _ref_grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    n, dim = x.shape
    group_dim = dim // num_groups
    xf = x.float().view(n, num_groups, group_dim)
    rrms = torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) / group_dim + eps)
    if weight.numel() == group_dim:
        wf = weight.float().view(1, 1, group_dim)
    else:
        wf = weight.float().view(1, num_groups, group_dim)
    y = xf * rrms
    y = y + y * wf
    return y.to(torch.bfloat16).view(n, dim)


def _try_hc_triton():
    """Return a namespace of unwrapped Triton functions from
    `vllm.models.qwen4_exp.amd.ops.hc` if importable, else None. The fork
    exposes the public wrappers (the private `_hc_*` aliases were removed
    upstream); `_unwrap` peels a strix rebind when the plugin is installed."""
    try:
        mod = importlib.import_module(ho.HC_MODULE)
    except Exception:
        return None

    def _unwrap(fn):
        while getattr(fn, "_strix_orig", None) is not None:
            fn = fn._strix_orig
        return fn

    return types.SimpleNamespace(
        hc_silu=_unwrap(mod.hc_silu),
        hc_gate_mix=_unwrap(mod.hc_gate_mix),
        hc_combine=_unwrap(mod.hc_combine),
        grouped_gemma_rmsnorm=_unwrap(mod.grouped_gemma_rmsnorm),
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
    near_zero_atol: float = 1e-4,
) -> None:
    assert got.shape == ref.shape and got.dtype == torch.bfloat16
    assert torch.isnan(got).sum() == 0 and torch.isnan(ref).sum() == 0
    ulps = _bf16_ulps(got, ref)
    abs_err = (got.float() - ref.float()).abs()
    bad = (ulps > max_ulp) & (abs_err > near_zero_atol)
    if bad.any():
        worst_ulp = int(ulps[bad].max().item())
        worst_abs = float(abs_err[bad].max().item())
        raise AssertionError(
            f"{int(bad.sum().item())} elements exceed {max_ulp} ULP and atol={near_zero_atol}: "
            f"worst_ulp={worst_ulp}, worst_abs={worst_abs:.6g}"
        )


# ---------------------------------------------------------------------------
# CPU gate, rebind, and disable-flag tests (no GPU or vLLM required)
# ---------------------------------------------------------------------------


def _fake_hc_modules():
    def _hc_silu(x, hc_count):
        return ("orig_priv_silu", x, hc_count)

    def hc_silu(x, hc_count):
        return ("orig_pub_silu", x, hc_count)

    def _hc_gate_mix(x, gate, hc_count):
        return ("orig_priv_gate_mix", x, gate, hc_count)

    def hc_gate_mix(x, gate, hc_count):
        return ("orig_pub_gate_mix", x, gate, hc_count)

    def _hc_combine(res, blk, inj, hc_count):
        return ("orig_priv_combine", res, blk, inj, hc_count)

    def hc_combine(res, blk, inj, hc_count):
        return ("orig_pub_combine", res, blk, inj, hc_count)

    def _grouped_gemma_rmsnorm(x, w, eps, num_groups):
        return ("orig_priv_norm", x, w, eps, num_groups)

    def grouped_gemma_rmsnorm(x, w, eps, num_groups):
        return ("orig_pub_norm", x, w, eps, num_groups)

    hc_mod = types.SimpleNamespace(
        _hc_silu=_hc_silu,
        hc_silu=hc_silu,
        _hc_gate_mix=_hc_gate_mix,
        hc_gate_mix=hc_gate_mix,
        _hc_combine=_hc_combine,
        hc_combine=hc_combine,
        _grouped_gemma_rmsnorm=_grouped_gemma_rmsnorm,
        grouped_gemma_rmsnorm=grouped_gemma_rmsnorm,
    )
    hcm_mod = types.SimpleNamespace(
        _hc_silu=_hc_silu,
        hc_silu=hc_silu,
        _hc_gate_mix=_hc_gate_mix,
        hc_gate_mix=hc_gate_mix,
        hc_combine=hc_combine,
        grouped_gemma_rmsnorm=grouped_gemma_rmsnorm,
    )
    return hc_mod, hcm_mod


class _FakeCudaTensor:
    """Minimal tensor stand-in for CPU testing of CUDA geometry / alignment gates."""

    def __init__(
        self,
        shape,
        *,
        strides=None,
        dtype=torch.bfloat16,
        is_cuda=True,
        device="cuda:0",
        ptr=0x1000,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = device
        self._ptr = ptr
        if strides is None:
            s = []
            acc = 1
            for d in reversed(self.shape):
                s.append(acc)
                acc *= d
            strides = tuple(reversed(s))
        self._strides = tuple(strides)

    def dim(self):
        return len(self.shape)

    def stride(self, i):
        return self._strides[i]

    def data_ptr(self):
        return self._ptr

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def is_contiguous(self):
        acc = 1
        for d, s in zip(reversed(self.shape), reversed(self._strides)):
            if d > 1 and s != acc:
                return False
            acc *= d
        return True


def test_installers_rebind_both_modules_and_are_idempotent(monkeypatch):
    monkeypatch.setattr(ho, "_impls", dict(ho._impls))
    hc_mod, hcm_mod = _fake_hc_modules()
    orig_priv_silu = hc_mod._hc_silu
    orig_pub_silu = hc_mod.hc_silu
    orig_priv_gm = hc_mod._hc_gate_mix
    orig_pub_gm = hc_mod.hc_gate_mix
    orig_priv_comb = hc_mod._hc_combine
    orig_pub_comb = hc_mod.hc_combine
    orig_priv_norm = hc_mod._grouped_gemma_rmsnorm
    orig_pub_norm = hc_mod.grouped_gemma_rmsnorm

    assert ho.install_hc_silu(hc_mod, hcm_mod) is True
    assert ho.install_hc_gate_mix(hc_mod, hcm_mod) is True
    assert ho.install_hc_combine(hc_mod, hcm_mod) is True
    assert ho.install_grouped_gemma_rmsnorm(hc_mod, hcm_mod) is True

    assert hc_mod._hc_silu._strix and hc_mod._hc_silu._strix_orig is orig_priv_silu
    assert hcm_mod._hc_silu is hc_mod._hc_silu
    assert hc_mod.hc_silu._strix and hc_mod.hc_silu._strix_orig is orig_pub_silu
    assert hcm_mod.hc_silu is hc_mod.hc_silu

    assert hc_mod._hc_gate_mix._strix and hc_mod._hc_gate_mix._strix_orig is orig_priv_gm
    assert hcm_mod._hc_gate_mix is hc_mod._hc_gate_mix
    assert hc_mod.hc_gate_mix._strix and hc_mod.hc_gate_mix._strix_orig is orig_pub_gm
    assert hcm_mod.hc_gate_mix is hc_mod.hc_gate_mix

    assert hc_mod._hc_combine._strix and hc_mod._hc_combine._strix_orig is orig_priv_comb
    assert hc_mod.hc_combine._strix and hc_mod.hc_combine._strix_orig is orig_pub_comb
    assert hcm_mod.hc_combine is hc_mod.hc_combine

    assert hc_mod._grouped_gemma_rmsnorm._strix
    assert hc_mod._grouped_gemma_rmsnorm._strix_orig is orig_priv_norm
    assert hc_mod.grouped_gemma_rmsnorm._strix
    assert hc_mod.grouped_gemma_rmsnorm._strix_orig is orig_pub_norm
    assert hcm_mod.grouped_gemma_rmsnorm is hc_mod.grouped_gemma_rmsnorm

    # Second call is a no-op (no double-wrapping).
    assert ho.install_hc_silu(hc_mod, hcm_mod) is False
    assert ho.install_hc_gate_mix(hc_mod, hcm_mod) is False
    assert ho.install_hc_combine(hc_mod, hcm_mod) is False
    assert ho.install_grouped_gemma_rmsnorm(hc_mod, hcm_mod) is False


def test_hc_gate_mix_preserves_qwen4_exp_tuple_handoff(monkeypatch):
    """If qwen4_exp registered its (lowrank, weight) tuple hook first, hc_ops
    must still pass tuple gates through to it without clobbering."""
    monkeypatch.setattr(ho, "_impls", dict(ho._impls))
    hc_mod, hcm_mod = _fake_hc_modules()

    orig_hcm_gm = hcm_mod.hc_gate_mix

    def qwen4_exp_gate_mix(x, gate, hc_count):
        if isinstance(gate, tuple):
            return ("up_gate_mix", x, gate, hc_count)
        return orig_hcm_gm(x, gate, hc_count)

    hcm_mod.hc_gate_mix = qwen4_exp_gate_mix
    assert ho.install_hc_gate_mix(hc_mod, hcm_mod) is True
    assert hcm_mod.hc_gate_mix is not hc_mod.hc_gate_mix

    x = torch.zeros(4, 1024, dtype=torch.bfloat16)
    lr = torch.zeros(4, 256, dtype=torch.bfloat16)
    w = torch.zeros(1024, 256, dtype=torch.bfloat16)
    assert hcm_mod.hc_gate_mix(x, (lr, w), 4)[0] == "up_gate_mix"
    # Non-tuple CPU tensor falls back cleanly to _hc_gate_mix orig.
    assert hcm_mod.hc_gate_mix(x, x, 4)[0] == "orig_priv_gate_mix"


@pytest.mark.parametrize(
    "disable_val, expect_silu, expect_gm, expect_comb, expect_norm",
    [
        ("", True, True, True, True),
        ("all", False, False, False, False),
        ("hc_ops", False, False, False, False),
        ("hc_silu", False, True, True, True),
        ("hc_gate_mix", True, False, True, True),
        ("hc_combine", True, True, False, True),
        ("grouped_gemma_rmsnorm", True, True, True, False),
        ("hc_silu,hc_combine", False, True, False, True),
    ],
)
def test_register_disable_gates(
    monkeypatch, disable_val, expect_silu, expect_gm, expect_comb, expect_norm
):
    monkeypatch.setattr(ho, "_impls", dict(ho._impls))
    hc_mod, hcm_mod = _fake_hc_modules()
    fake_modules = {ho.HC_MODULE: hc_mod, ho.HCM_MODULE: hcm_mod}

    if disable_val:
        monkeypatch.setenv("STRIX_DISABLE", disable_val)
    else:
        monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setattr(ho, "_has_op", lambda _name: True)
    monkeypatch.setattr(ho, "_try_import", lambda name: fake_modules.get(name))

    ho.register()

    assert getattr(hc_mod._hc_silu, "_strix", False) is expect_silu
    assert getattr(hcm_mod._hc_silu, "_strix", False) is expect_silu
    assert getattr(hc_mod.hc_silu, "_strix", False) is expect_silu
    assert getattr(hcm_mod.hc_silu, "_strix", False) is expect_silu

    assert getattr(hc_mod._hc_gate_mix, "_strix", False) is expect_gm
    assert getattr(hcm_mod._hc_gate_mix, "_strix", False) is expect_gm
    assert getattr(hc_mod.hc_gate_mix, "_strix", False) is expect_gm
    assert getattr(hcm_mod.hc_gate_mix, "_strix", False) is expect_gm

    assert getattr(hc_mod._hc_combine, "_strix", False) is expect_comb
    assert getattr(hc_mod.hc_combine, "_strix", False) is expect_comb
    assert getattr(hcm_mod.hc_combine, "_strix", False) is expect_comb

    assert getattr(hc_mod._grouped_gemma_rmsnorm, "_strix", False) is expect_norm
    assert getattr(hc_mod.grouped_gemma_rmsnorm, "_strix", False) is expect_norm
    assert getattr(hcm_mod.grouped_gemma_rmsnorm, "_strix", False) is expect_norm


def test_cpu_gates_accept_and_reject():
    # hc_silu: accepts any D (even non-multiple of 8 / unaligned) on CUDA bf16.
    assert ho.takes_hc_silu(_FakeCudaTensor((8, 320), strides=(336, 1)), 4)
    assert ho.takes_hc_silu(_FakeCudaTensor((8, 259), strides=(261, 1), ptr=0x1002), 4)
    assert ho.takes_hc_silu(_FakeCudaTensor((0, 256)), 4)
    assert not ho.takes_hc_silu(_FakeCudaTensor((8, 256), is_cuda=False), 4)
    assert not ho.takes_hc_silu(_FakeCudaTensor((8, 256), dtype=torch.float32), 4)
    assert not ho.takes_hc_silu(_FakeCudaTensor((8, 256), strides=(1, 8)), 4)
    assert not ho.takes_hc_silu(_FakeCudaTensor((8, 256)), 0)

    # hc_gate_mix: hc_count in 1..8, hc_dim % 8 == 0, 16B aligned rows.
    x_fn = _FakeCudaTensor((16, 4 * 2560))
    g_fn = _FakeCudaTensor((16, 4 * 2560))
    assert ho.takes_hc_gate_mix(x_fn, g_fn, 4)
    assert ho.takes_hc_gate_mix(_FakeCudaTensor((0, 4 * 2048)), _FakeCudaTensor((0, 4 * 2048)), 4)
    assert not ho.takes_hc_gate_mix(x_fn, g_fn, 0)
    assert not ho.takes_hc_gate_mix(_FakeCudaTensor((4, 9 * 64)), _FakeCudaTensor((4, 9 * 64)), 9)
    assert not ho.takes_hc_gate_mix(_FakeCudaTensor((4, 4 * 12)), _FakeCudaTensor((4, 4 * 12)), 4)
    assert not ho.takes_hc_gate_mix(_FakeCudaTensor((4, 4 * 64), ptr=0x1002), _FakeCudaTensor((4, 4 * 64)), 4)
    assert not ho.takes_hc_gate_mix(_FakeCudaTensor((4, 4 * 64), strides=(4 * 64 + 4, 1)), _FakeCudaTensor((4, 4 * 64)), 4)

    # hc_combine: allows sliced / unaligned injection_logits!
    res = _FakeCudaTensor((16, 4 * 2560))
    blk = _FakeCudaTensor((16, 2560), strides=(2560 + 64, 1))
    inj_sliced = _FakeCudaTensor((16, 4), strides=(336, 1), ptr=0x1002)
    assert ho.takes_hc_combine(res, blk, inj_sliced, 4)
    assert not ho.takes_hc_combine(res, _FakeCudaTensor((16, 2048)), inj_sliced, 4)
    assert not ho.takes_hc_combine(res, blk, _FakeCudaTensor((16, 4), strides=(1, 16)), 4)
    assert not ho.takes_hc_combine(res, blk, _FakeCudaTensor((16, 4), dtype=torch.float32), 4)

    # grouped_gemma_rmsnorm: shared or per-group weight, group_dim in 8..8192 mult 8.
    w_shared = _FakeCudaTensor((2560,))
    w_full = _FakeCudaTensor((4 * 2560,))
    assert ho.takes_grouped_gemma_rmsnorm(res, w_shared, 4)
    assert ho.takes_grouped_gemma_rmsnorm(res, w_full, 4)
    assert not ho.takes_grouped_gemma_rmsnorm(res, _FakeCudaTensor((2560,), ptr=0x1002), 4)
    assert not ho.takes_grouped_gemma_rmsnorm(res, _FakeCudaTensor((2048,)), 4)
    assert not ho.takes_grouped_gemma_rmsnorm(_FakeCudaTensor((4, 4 * 8200)), _FakeCudaTensor((8200,)), 4)
    assert not ho.takes_grouped_gemma_rmsnorm(res, w_shared, 0)


def test_cpu_fallback_calls_orig(monkeypatch):
    monkeypatch.setattr(ho, "_impls", dict(ho._impls))
    hc_mod, hcm_mod = _fake_hc_modules()
    ho.install_hc_silu(hc_mod, hcm_mod)
    ho.install_hc_gate_mix(hc_mod, hcm_mod)
    ho.install_hc_combine(hc_mod, hcm_mod)
    ho.install_grouped_gemma_rmsnorm(hc_mod, hcm_mod)

    x = torch.randn(4, 4 * 64, dtype=torch.bfloat16)
    blk = torch.randn(4, 64, dtype=torch.bfloat16)
    inj = torch.randn(4, 4, dtype=torch.bfloat16)
    w = torch.ones(64, dtype=torch.bfloat16)

    assert hc_mod.hc_silu(blk, 4)[0] == "orig_priv_silu"
    assert hcm_mod.hc_silu(blk, 4)[0] == "orig_priv_silu"
    assert hc_mod.hc_gate_mix(x, x, 4)[0] == "orig_priv_gate_mix"
    assert hcm_mod.hc_combine(x, blk, inj, 4)[0] == "orig_priv_combine"
    assert hcm_mod.grouped_gemma_rmsnorm(x, w, EPS, 4)[0] == "orig_priv_norm"


# ---------------------------------------------------------------------------
# GPU parity tests against PyTorch references and Triton ops/hc.py
# ---------------------------------------------------------------------------


@needs_gpu
@pytest.mark.parametrize("low,nd", [(256, 272), (320, 336), (272, 272), (336, 336)])
@pytest.mark.parametrize("m", [0, 1, 8, 40, 128, 2048])
def test_gpu_hc_silu_vectorized(low, nd, m):
    g = torch.Generator(device="cuda").manual_seed(low * 31 + nd * 7 + m)
    down = (torch.randn(m, nd, generator=g, device="cuda") * 4.0).bfloat16()
    x = down[:, :low]
    out = x.new_empty(x.shape)
    torch.ops.strix.hc_silu_bf16(out, x, 4)

    _assert_bf16_close(out, _ref_hc_silu(x, 4))

    triton_hc = _try_hc_triton()
    if triton_hc is not None and m > 0:
        t_ref = triton_hc.hc_silu(x, 4)
        assert _bits_equal(out, t_ref), "hc_silu_bf16 must match Triton _hc_silu bitwise"


@needs_gpu
@pytest.mark.parametrize("dim", [1, 7, 13, 259, 323])
@pytest.mark.parametrize("hc_count", [1, 3, 4, 8])
def test_gpu_hc_silu_scalar_unaligned_and_extremes(dim, hc_count):
    m = 37
    g = torch.Generator(device="cuda").manual_seed(dim * 17 + hc_count)
    # Odd row stride AND odd start pointer -> exercises scalar/unaligned path.
    buf = (torch.randn(m, dim + 5, generator=g, device="cuda") * 4.0).bfloat16()
    x = buf[:, 1 : 1 + dim]
    if m >= 4 and dim >= 1:
        x[0, :] = 200.0
        x[1, :] = -200.0
        x[2, :] = 90.0 * hc_count  # subnormal-exp threshold in triton_sigmoid
        x[3, :] = 0.0

    out = x.new_empty(x.shape)
    torch.ops.strix.hc_silu_bf16(out, x, hc_count)
    _assert_bf16_close(out, _ref_hc_silu(x, hc_count))

    triton_hc = _try_hc_triton()
    if triton_hc is not None:
        t_ref = triton_hc.hc_silu(x, hc_count)
        assert _bits_equal(out, t_ref), "unaligned hc_silu_bf16 must match Triton bitwise"


@needs_gpu
@pytest.mark.parametrize("hc_dim", [2048, 2560])
@pytest.mark.parametrize("m", [0, 1, 8, 40, 128, 2048])
def test_gpu_hc_gate_mix(hc_dim, m):
    hc_count = 4
    dim = hc_count * hc_dim
    g = torch.Generator(device="cuda").manual_seed(hc_dim * 13 + m)
    x = (torch.randn(m, dim + 64, generator=g, device="cuda") * 2.0).bfloat16()[:, :dim]
    gate = (torch.randn(m, dim, generator=g, device="cuda") * 3.0).bfloat16()

    out = x.new_empty((m, hc_dim))
    torch.ops.strix.hc_gate_mix_bf16(out, x, gate, hc_count)
    _assert_bf16_close(out, _ref_hc_gate_mix(x, gate, hc_count))

    triton_hc = _try_hc_triton()
    if triton_hc is not None and m > 0:
        t_ref = triton_hc.hc_gate_mix(x, gate, hc_count)
        assert _bits_equal(out, t_ref), "hc_gate_mix_bf16 must match Triton bitwise"


@needs_gpu
@pytest.mark.parametrize("hc_count", [1, 2, 3, 6, 8])
@pytest.mark.parametrize("hc_dim", [64, 512, 4096])
def test_gpu_hc_gate_mix_general_counts(hc_count, hc_dim):
    m = 40
    dim = hc_count * hc_dim
    g = torch.Generator(device="cuda").manual_seed(hc_count * 1000 + hc_dim)
    x = (torch.randn(m, dim, generator=g, device="cuda") * 2.0).bfloat16()
    gate = (torch.randn(m, dim, generator=g, device="cuda") * 3.0).bfloat16()

    out = x.new_empty((m, hc_dim))
    torch.ops.strix.hc_gate_mix_bf16(out, x, gate, hc_count)
    _assert_bf16_close(out, _ref_hc_gate_mix(x, gate, hc_count))

    triton_hc = _try_hc_triton()
    if triton_hc is not None:
        t_ref = triton_hc.hc_gate_mix(x, gate, hc_count)
        assert _bits_equal(out, t_ref), "hc_gate_mix_bf16 general hc_count must match Triton bitwise"


@needs_gpu
@pytest.mark.parametrize("hc_dim,low,nd", [(2048, 256, 272), (2560, 320, 336)])
@pytest.mark.parametrize("m", [0, 1, 8, 40, 128, 2048])
def test_gpu_hc_combine(hc_dim, low, nd, m):
    hc_count = 4
    dim = hc_count * hc_dim
    g = torch.Generator(device="cuda").manual_seed(hc_dim * 29 + m)
    res = (torch.randn(m, dim, generator=g, device="cuda") * 2.0).bfloat16()
    blk = torch.randn(m, hc_dim + 64, generator=g, device="cuda").bfloat16()[:, :hc_dim]
    # Realistic sliced injection_logits from down[:, low : low + hc_count].
    down = (torch.randn(m, nd, generator=g, device="cuda") * 3.0).bfloat16()
    inj = down[:, low : low + hc_count]

    out = res.new_empty(res.shape)
    torch.ops.strix.hc_combine_bf16(out, res, blk, inj, hc_count)
    _assert_bf16_close(out, _ref_hc_combine(res, blk, inj, hc_count))

    triton_hc = _try_hc_triton()
    if triton_hc is not None and m > 0:
        t_ref = triton_hc.hc_combine(res, blk, inj, hc_count)
        assert _bits_equal(out, t_ref), "hc_combine_bf16 must match Triton bitwise"


@needs_gpu
@pytest.mark.parametrize("hc_count", [1, 2, 3, 6, 8])
@pytest.mark.parametrize("hc_dim", [64, 512, 4096])
def test_gpu_hc_combine_general_counts_and_odd_inj_slice(hc_count, hc_dim):
    m = 40
    dim = hc_count * hc_dim
    g = torch.Generator(device="cuda").manual_seed(hc_count * 2000 + hc_dim)
    res = (torch.randn(m, dim, generator=g, device="cuda") * 2.0).bfloat16()
    blk = torch.randn(m, hc_dim, generator=g, device="cuda").bfloat16()
    # Odd offset and odd row stride on injection_logits.
    inj_buf = (torch.randn(m, hc_count + 7, generator=g, device="cuda") * 3.0).bfloat16()
    inj = inj_buf[:, 1 : 1 + hc_count]

    out = res.new_empty(res.shape)
    torch.ops.strix.hc_combine_bf16(out, res, blk, inj, hc_count)
    _assert_bf16_close(out, _ref_hc_combine(res, blk, inj, hc_count))

    triton_hc = _try_hc_triton()
    if triton_hc is not None:
        t_ref = triton_hc.hc_combine(res, blk, inj, hc_count)
        assert _bits_equal(out, t_ref), "hc_combine_bf16 odd-slice must match Triton bitwise"


@needs_gpu
@pytest.mark.parametrize("group_dim", [2048, 2560])
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("m", [0, 1, 8, 40, 128, 2048])
def test_gpu_grouped_gemma_rmsnorm(group_dim, shared, m):
    num_groups = 4
    dim = num_groups * group_dim
    g = torch.Generator(device="cuda").manual_seed(group_dim * 41 + m + int(shared))
    x = (torch.randn(m, dim + 64, generator=g, device="cuda") * 2.0).bfloat16()[:, :dim]
    w = (torch.randn(group_dim if shared else dim, generator=g, device="cuda") * 0.25).bfloat16()

    out = x.new_empty(x.shape)
    torch.ops.strix.grouped_gemma_rmsnorm_bf16(out, x, w, EPS, num_groups)
    _assert_bf16_close(out, _ref_grouped_gemma_rmsnorm(x, w, EPS, num_groups), max_ulp=1)

    triton_hc = _try_hc_triton()
    if triton_hc is not None and m > 0:
        t_ref = triton_hc.grouped_gemma_rmsnorm(x, w, EPS, num_groups)
        _assert_bf16_close(out, t_ref, max_ulp=1)


@needs_gpu
@pytest.mark.parametrize("group_dim", [64, 512, 4096, 5120, 8192])
@pytest.mark.parametrize("num_groups", [1, 2, 4])
@pytest.mark.parametrize("shared", [True, False])
def test_gpu_grouped_gemma_rmsnorm_wave_tiers_and_extremes(group_dim, num_groups, shared):
    m = 16
    dim = num_groups * group_dim
    g = torch.Generator(device="cuda").manual_seed(group_dim + num_groups * 97 + int(shared))
    x = (torch.randn(m, dim, generator=g, device="cuda") * 2.0).bfloat16()
    x[:2] *= 1e-4  # eps dominates
    x[2:4] *= 1e3  # large values
    w = (torch.randn(group_dim if shared else dim, generator=g, device="cuda") * 0.25).bfloat16()

    out = x.new_empty(x.shape)
    torch.ops.strix.grouped_gemma_rmsnorm_bf16(out, x, w, EPS, num_groups)
    assert torch.isfinite(out).all()
    _assert_bf16_close(out, _ref_grouped_gemma_rmsnorm(x, w, EPS, num_groups), max_ulp=1)

    triton_hc = _try_hc_triton()
    if triton_hc is not None:
        t_ref = triton_hc.grouped_gemma_rmsnorm(x, w, EPS, num_groups)
        _assert_bf16_close(out, t_ref, max_ulp=1)


@needs_gpu
def test_gpu_rejects_bad_inputs():
    x = torch.randn(8, 4 * 256, device="cuda", dtype=torch.bfloat16)
    out_x = torch.empty_like(x)
    blk = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
    out_blk = torch.empty_like(blk)
    inj = torch.randn(8, 4, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(256, device="cuda", dtype=torch.bfloat16)

    with pytest.raises(RuntimeError):
        torch.ops.strix.hc_silu_bf16(out_x, x, 0)
    with pytest.raises(RuntimeError):
        torch.ops.strix.hc_silu_bf16(out_x, x.float(), 4)
    with pytest.raises(RuntimeError):
        torch.ops.strix.hc_gate_mix_bf16(out_blk, x, x, 0)
    with pytest.raises(RuntimeError):
        torch.ops.strix.hc_gate_mix_bf16(out_blk, x, x, 9)
    with pytest.raises(RuntimeError):
        torch.ops.strix.hc_combine_bf16(out_x, x, blk, inj.float(), 4)
    with pytest.raises(RuntimeError):
        torch.ops.strix.grouped_gemma_rmsnorm_bf16(out_x, x, w[:-8].contiguous(), EPS, 4)
    with pytest.raises(RuntimeError):
        torch.ops.strix.grouped_gemma_rmsnorm_bf16(out_x, x, w, EPS, 0)


@needs_gpu
def test_gpu_wrappers_and_cuda_graph(monkeypatch):
    monkeypatch.setattr(ho, "_impls", dict(ho._impls))
    fallback_calls = 0

    def spy_silu(x, hc_count):
        nonlocal fallback_calls
        fallback_calls += 1
        return _ref_hc_silu(x, hc_count)

    def spy_gm(x, gate, hc_count):
        nonlocal fallback_calls
        fallback_calls += 1
        return _ref_hc_gate_mix(x, gate, hc_count)

    def spy_comb(res, blk, inj, hc_count):
        nonlocal fallback_calls
        fallback_calls += 1
        return _ref_hc_combine(res, blk, inj, hc_count)

    def spy_norm(x, w, eps, num_groups):
        nonlocal fallback_calls
        fallback_calls += 1
        return _ref_grouped_gemma_rmsnorm(x, w, eps, num_groups)

    hc_mod = types.SimpleNamespace(
        _hc_silu=spy_silu,
        hc_silu=spy_silu,
        _hc_gate_mix=spy_gm,
        hc_gate_mix=spy_gm,
        _hc_combine=spy_comb,
        hc_combine=spy_comb,
        _grouped_gemma_rmsnorm=spy_norm,
        grouped_gemma_rmsnorm=spy_norm,
    )
    hcm_mod = types.SimpleNamespace(
        _hc_silu=spy_silu,
        hc_silu=spy_silu,
        _hc_gate_mix=spy_gm,
        hc_gate_mix=spy_gm,
        hc_combine=spy_comb,
        grouped_gemma_rmsnorm=spy_norm,
    )
    assert ho.install_hc_silu(hc_mod, hcm_mod)
    assert ho.install_hc_gate_mix(hc_mod, hcm_mod)
    assert ho.install_hc_combine(hc_mod, hcm_mod)
    assert ho.install_grouped_gemma_rmsnorm(hc_mod, hcm_mod)

    m, hc_dim, hc_count, low, nd = 40, 2560, 4, 320, 336
    dim = hc_count * hc_dim
    x = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
    blk = torch.randn(m, hc_dim, device="cuda", dtype=torch.bfloat16)
    down = torch.randn(m, nd, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(dim, device="cuda") * 0.2).bfloat16()

    y_norm = hcm_mod.grouped_gemma_rmsnorm(x, w, EPS, hc_count)
    y_silu = hcm_mod.hc_silu(down[:, :low], hc_count)
    y_gm = hcm_mod.hc_gate_mix(y_norm, gate, hc_count)
    y_comb = hcm_mod.hc_combine(x, blk, down[:, low : low + hc_count], hc_count)
    assert fallback_calls == 0

    _assert_bf16_close(y_norm, _ref_grouped_gemma_rmsnorm(x, w, EPS, hc_count))
    _assert_bf16_close(y_silu, _ref_hc_silu(down[:, :low], hc_count))
    _assert_bf16_close(y_gm, _ref_hc_gate_mix(y_norm, gate, hc_count))
    _assert_bf16_close(y_comb, _ref_hc_combine(x, blk, down[:, low : low + hc_count], hc_count))

    # Unsupported dtype triggers fallback cleanly.
    hcm_mod.hc_silu(down[:, :low].float(), hc_count)
    assert fallback_calls == 1

    # Capture & replay all 4 HIP ops in a single CUDA graph.
    o_norm = torch.empty_like(x)
    o_silu = torch.empty(m, low, device="cuda", dtype=torch.bfloat16)
    o_gm = torch.empty(m, hc_dim, device="cuda", dtype=torch.bfloat16)
    o_comb = torch.empty_like(x)
    low_in = down[:, :low]
    inj_in = down[:, low : low + hc_count]

    def _run():
        torch.ops.strix.grouped_gemma_rmsnorm_bf16(o_norm, x, w, EPS, hc_count)
        torch.ops.strix.hc_silu_bf16(o_silu, low_in, hc_count)
        torch.ops.strix.hc_gate_mix_bf16(o_gm, o_norm, gate, hc_count)
        torch.ops.strix.hc_combine_bf16(o_comb, x, blk, inj_in, hc_count)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _run()
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run()

    o_norm.zero_()
    o_silu.zero_()
    o_gm.zero_()
    o_comb.zero_()
    graph.replay()
    torch.cuda.synchronize()

    assert _bits_equal(o_norm, y_norm)
    assert _bits_equal(o_silu, y_silu)
    assert _bits_equal(o_gm, y_gm)
    assert _bits_equal(o_comb, y_comb)


@needs_gpu
def test_gpu_torch_compile_fullgraph(monkeypatch):
    """All 4 public wrappers compile with torch.compile(fullgraph=True) and
    dynamic token count M, with zero graph breaks and zero Triton fallbacks."""
    monkeypatch.setattr(ho, "_impls", dict(ho._impls))
    fallback_calls = 0

    def spy(*args, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        raise AssertionError("Unexpected fallback during compiled HIP test")

    hc_mod = types.SimpleNamespace(
        _hc_silu=spy,
        hc_silu=spy,
        _hc_gate_mix=spy,
        hc_gate_mix=spy,
        _hc_combine=spy,
        hc_combine=spy,
        _grouped_gemma_rmsnorm=spy,
        grouped_gemma_rmsnorm=spy,
    )
    hcm_mod = types.SimpleNamespace(
        _hc_silu=spy,
        hc_silu=spy,
        _hc_gate_mix=spy,
        hc_gate_mix=spy,
        hc_combine=spy,
        grouped_gemma_rmsnorm=spy,
    )
    ho.install_hc_silu(hc_mod, hcm_mod)
    ho.install_hc_gate_mix(hc_mod, hcm_mod)
    ho.install_hc_combine(hc_mod, hcm_mod)
    ho.install_grouped_gemma_rmsnorm(hc_mod, hcm_mod)

    hc_count, hc_dim, low, nd = 4, 2048, 256, 272
    dim = hc_count * hc_dim

    def step(x, w, gate, blk, down):
        xn = hcm_mod.grouped_gemma_rmsnorm(x, w, EPS, hc_count)
        lr = hcm_mod.hc_silu(down[:, :low], hc_count)
        mixed = hcm_mod.hc_gate_mix(xn, gate, hc_count)
        combined = hcm_mod.hc_combine(x, blk, down[:, low : low + hc_count], hc_count)
        return xn, lr, mixed, combined

    torch._dynamo.reset()
    compiled = torch.compile(step, fullgraph=True, dynamic=True)
    w = (torch.randn(dim, device="cuda") * 0.2).bfloat16()

    for m in (8, 40, 1, 128):
        x = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
        blk = torch.randn(m, hc_dim, device="cuda", dtype=torch.bfloat16)
        down = torch.randn(m, nd, device="cuda", dtype=torch.bfloat16)

        xn, lr, mixed, combined = compiled(x, w, gate, blk, down)
        xn_e, lr_e, mixed_e, combined_e = step(x, w, gate, blk, down)
        assert _bits_equal(xn, xn_e)
        assert _bits_equal(lr, lr_e)
        assert _bits_equal(mixed, mixed_e)
        assert _bits_equal(combined, combined_e)

    assert fallback_calls == 0
