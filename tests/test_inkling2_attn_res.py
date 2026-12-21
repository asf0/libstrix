# SPDX-License-Identifier: GPL-3.0-only
"""Inkling 2 AttnRes (strix::inkling2_attn_res_bf16 and strix_vllm.models.inkling2.attn_res):
CPU gate, registry, and three-module rebind tests plus GPU parity tests against
the fp32 reference and the fork's Triton kernel, including CUDA graph capture."""

import importlib
import types

import pytest
import torch

import strix
from strix_vllm.models.inkling2 import attn_res as iar

try:
    _GPU = strix.is_supported_device()
except Exception:
    _GPU = False

gpu = pytest.mark.skipif(not _GPU, reason="needs gfx1151")

BF16 = torch.bfloat16
FP32 = torch.float32
EPS = 1e-6
NORM_EPS = 1e-6


def _ref_attn_res(
    stack: torch.Tensor,
    last: torch.Tensor,
    addend: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    normalize_values: bool,
    eps: float = EPS,
) -> torch.Tensor:
    """Exact fp32 reference matching vllm/models/inkling2/amd/ops/attn_res.py."""
    last_f = last.float() if addend is None else (last.float() + addend.float())
    if stack.shape[0] > 0:
        srcs = torch.cat([stack.float(), last_f.unsqueeze(0)], dim=0)
    else:
        srcs = last_f.unsqueeze(0)
    rstd = torch.rsqrt((srcs * srcs).mean(dim=-1) + eps)
    dots = torch.einsum("qd,ntd->qnt", queries.float(), srcs)
    logits = dots * rstd.unsqueeze(0)
    probs = torch.softmax(logits, dim=1)
    weights = probs * rstd.unsqueeze(0) if normalize_values else probs
    mix = torch.einsum("qnt,ntd->qtd", weights, srcs)
    if norm_weight is None:
        return mix
    out_rstd = torch.rsqrt((mix * mix).mean(dim=-1, keepdim=True) + norm_eps)
    out = mix * out_rstd * norm_weight.float().unsqueeze(1)
    return out.to(last.dtype)


def _make_inputs(
    t: int,
    d: int,
    q: int,
    n_stack: int,
    *,
    has_addend: bool = False,
    norm_dtype: torch.dtype | None = BF16,
    device: str = "cuda",
    seed: int = 0,
    scale: float = 1.0,
    strided_stack: bool = False,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    if strided_stack and n_stack > 0:
        full_stack = (
            torch.randn(n_stack * 2, t + 4, d, generator=gen, device=device) * scale
        ).to(BF16)
        stack = full_stack[::2, :t, :]
    else:
        stack = (
            torch.randn(n_stack, t, d, generator=gen, device=device) * scale
        ).to(BF16)
    last = (torch.randn(t, d, generator=gen, device=device) * scale).to(BF16)
    addend = (
        (torch.randn(t, d, generator=gen, device=device) * scale).to(BF16)
        if has_addend
        else None
    )
    queries = torch.randn(q, d, generator=gen, device=device, dtype=FP32) * (d**-0.5)
    norm_weight = (
        (torch.randn(q, d, generator=gen, device=device) * 0.25 + 1.0).to(norm_dtype)
        if norm_dtype is not None
        else None
    )
    return stack, last, addend, queries, norm_weight


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    view_dtype = torch.int16 if a.dtype == BF16 else torch.int32
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.contiguous().view(view_dtype), b.contiguous().view(view_dtype)
    )


def _assert_close(got: torch.Tensor, ref: torch.Tensor, *, has_norm: bool) -> None:
    assert got.shape == ref.shape and got.dtype == ref.dtype
    if has_norm:
        torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)
    else:
        torch.testing.assert_close(got, ref, atol=2e-4, rtol=2e-4)


# ---- CPU registry, gate & rebind tests --------------------------------------


def test_registry_row():
    sel = lambda **kw: strix.select(  # noqa: E731
        "inkling2_attn_res",
        **{
            "hidden": 2304,
            "queries": 3,
            "n_stack": 8,
            "dtype": BF16,
            "query_dtype": FP32,
            "norm_weight_dtype": BF16,
            **kw,
        },
    )
    for d in (8, 1024, 2048, 2304, 4096, 8192):
        assert sel(hidden=d) == "inkling2_attn_res_bf16", d
    for d in (0, 4, 2300, 8200):
        assert sel(hidden=d) is None, d
    for q in (1, 2, 3, 4):
        assert sel(queries=q) == "inkling2_attn_res_bf16", q
    for q in (0, 5):
        assert sel(queries=q) is None, q
    for n in (0, 1, 16, 32):
        assert sel(n_stack=n) == "inkling2_attn_res_bf16", n
    assert sel(n_stack=-1) is None and sel(n_stack=33) is None
    for wd in (None, BF16, FP32):
        assert sel(norm_weight_dtype=wd) == "inkling2_attn_res_bf16", wd
    assert sel(norm_weight_dtype=torch.float16) is None
    assert sel(dtype=torch.float16) is None
    assert sel(query_dtype=BF16) is None


@pytest.mark.parametrize("d", [2304, 1024, 8, 4096, 8192])
@pytest.mark.parametrize("q", [1, 3, 4])
@pytest.mark.parametrize("n_stack", [0, 1, 16, 32])
@pytest.mark.parametrize("norm_dtype", [None, BF16, FP32])
def test_takes_accepts(d, q, n_stack, norm_dtype):
    stack, last, addend, queries, nw = _make_inputs(
        4, d, q, n_stack, has_addend=True, norm_dtype=norm_dtype, device="cpu"
    )
    assert iar.takes(stack, last, addend, queries, nw)
    assert iar.takes(stack, last, None, queries, nw)


def test_takes_accepts_strided_stack_and_empty_tokens():
    stack, last, _, queries, nw = _make_inputs(
        8, 2304, 3, 4, norm_dtype=BF16, device="cpu", strided_stack=True
    )
    assert iar.takes(stack, last, None, queries, nw)
    stack0, last0, add0, q0, nw0 = _make_inputs(
        0, 2304, 1, 4, has_addend=True, norm_dtype=BF16, device="cpu"
    )
    assert iar.takes(stack0, last0, add0, q0, nw0)


def test_takes_refuses():
    stack, last, addend, queries, nw = _make_inputs(
        8, 2304, 3, 4, has_addend=True, norm_dtype=BF16, device="cpu"
    )
    # Q > 4 or Q == 0
    assert not iar.takes(stack, last, None, torch.zeros(5, 2304, dtype=FP32), None)
    assert not iar.takes(stack, last, None, torch.zeros(0, 2304, dtype=FP32), None)
    # N_STACK > MAX_STACK
    big_stack = torch.zeros(iar.MAX_STACK + 1, 8, 2304, dtype=BF16)
    assert not iar.takes(big_stack, last, None, queries, nw)
    # Unsupported D (not multiple of 8, > MAX_HIDDEN)
    for bad_d in (2300, 8200):
        assert not iar.takes(
            torch.zeros(2, 4, bad_d, dtype=BF16),
            torch.zeros(4, bad_d, dtype=BF16),
            None,
            torch.zeros(1, bad_d, dtype=FP32),
            None,
        )
    # Wrong dtypes
    assert not iar.takes(stack.float(), last, None, queries, nw)
    assert not iar.takes(stack, last.float(), None, queries, nw)
    assert not iar.takes(stack, last, addend.float(), queries, nw)
    assert not iar.takes(stack, last, None, queries.to(BF16), nw)
    assert not iar.takes(stack, last, None, queries, nw.half())
    # Bad strides / non-contiguous
    assert not iar.takes(
        torch.zeros(4, 8, 2304 + 8, dtype=BF16)[:, :, :2304], last, None, queries, nw
    )
    assert not iar.takes(
        stack, torch.zeros(8, 2304 + 8, dtype=BF16)[:, :2304], None, queries, nw
    )
    # Misaligned stride(0) when N_STACK > 1
    buf = torch.zeros(4 * (8 * 2304 + 4), dtype=BF16)
    bad_stride0 = buf.as_strided((4, 8, 2304), (8 * 2304 + 4, 2304, 1))
    assert not iar.takes(bad_stride0, last, None, queries, nw)
    # Misaligned data_ptr (not 16-byte aligned)
    unaligned_last = torch.zeros(8 * 2304 + 1, dtype=BF16)[1:].view(8, 2304)
    assert not iar.takes(stack, unaligned_last, None, queries, nw)
    unaligned_stack = torch.zeros(4 * 8 * 2304 + 1, dtype=BF16)[1:].view(4, 8, 2304)
    assert not iar.takes(unaligned_stack, last, None, queries, nw)
    unaligned_q = torch.zeros(3 * 2304 + 1, dtype=FP32)[1:].view(3, 2304)
    assert not iar.takes(stack, last, None, unaligned_q, nw)
    unaligned_nw = torch.zeros(3 * 2304 + 1, dtype=BF16)[1:].view(3, 2304)
    assert not iar.takes(stack, last, None, queries, unaligned_nw)
    # Shape mismatches
    assert not iar.takes(stack[:, :4, :], last, None, queries, nw)
    assert not iar.takes(stack, last, addend[:4], queries, nw)
    assert not iar.takes(stack, last, None, queries, nw[:2])


def test_takes_skips_data_ptr_checks_when_compiling(monkeypatch):
    stack, last, addend, queries, nw = _make_inputs(
        8, 2304, 3, 4, has_addend=True, norm_dtype=BF16, device="cpu"
    )
    unaligned_last = torch.zeros(8 * 2304 + 1, dtype=BF16)[1:].view(8, 2304)
    unaligned_stack = torch.zeros(4 * 8 * 2304 + 1, dtype=BF16)[1:].view(4, 8, 2304)
    unaligned_addend = torch.zeros(8 * 2304 + 1, dtype=BF16)[1:].view(8, 2304)
    unaligned_q = torch.zeros(3 * 2304 + 1, dtype=FP32)[1:].view(3, 2304)
    unaligned_nw = torch.zeros(3 * 2304 + 1, dtype=BF16)[1:].view(3, 2304)
    assert not iar.takes(unaligned_stack, unaligned_last, unaligned_addend, unaligned_q, unaligned_nw)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert iar.takes(unaligned_stack, unaligned_last, unaligned_addend, unaligned_q, unaligned_nw)


@pytest.fixture
def fake_op(monkeypatch):
    """Recording stand-in for torch.ops.strix.inkling2_attn_res_bf16."""
    calls = []

    def op(out, stack, last, addend, queries, norm_weight, norm_eps, normalize_values, eps=EPS):
        calls.append(
            (out, stack, last, addend, queries, norm_weight, norm_eps, normalize_values, eps)
        )
        out.fill_(3.0)

    monkeypatch.setattr(torch.ops.strix, "inkling2_attn_res_bf16", op, raising=False)
    monkeypatch.setattr(iar, "_log", lambda d, q, hip: None)
    return calls


def _fake_three_modules():
    orig_calls = []

    def orig_attn_res(
        stack, last, addend, queries, norm_weight, norm_eps, normalize_values, eps=EPS
    ):
        orig_calls.append((stack.shape, last.shape, queries.shape, norm_weight is not None))
        out_dtype = last.dtype if norm_weight is not None else FP32
        return torch.full(
            (queries.shape[0], last.shape[0], last.shape[1]),
            7.0,
            dtype=out_dtype,
            device=last.device,
        )

    ops_mod = types.SimpleNamespace(attn_res=orig_attn_res)
    model_mod = types.SimpleNamespace(attn_res=orig_attn_res)
    loop_mod = types.SimpleNamespace(attn_res=orig_attn_res)
    return ops_mod, model_mod, loop_mod, orig_attn_res, orig_calls


def test_install_rebinds_all_three_modules():
    ops_mod, model_mod, loop_mod, orig, _ = _fake_three_modules()
    assert iar.install(ops_mod, model_mod, loop_mod)
    assert ops_mod.attn_res._strix is True
    assert ops_mod.attn_res._strix_orig is orig
    assert model_mod.attn_res is ops_mod.attn_res
    assert loop_mod.attn_res is ops_mod.attn_res
    # Idempotent on second call.
    assert not iar.install(ops_mod, model_mod, loop_mod)
    # Late-imported module with original binding gets the same wrapper, not double-wrapped.
    late_mod = types.SimpleNamespace(attn_res=orig)
    assert iar.install(ops_mod, late_mod)
    assert late_mod.attn_res is ops_mod.attn_res
    assert late_mod.attn_res._strix_orig is orig
    assert not iar.install(types.SimpleNamespace())


def test_wrapper_dispatch_and_fallbacks(fake_op):
    ops_mod, model_mod, loop_mod, _, orig_calls = _fake_three_modules()
    iar.install(ops_mod, model_mod, loop_mod)

    # All three rebound modules route supported shapes to the HIP op.
    for mod, norm_dtype, has_add in (
        (ops_mod, BF16, False),
        (model_mod, BF16, True),
        (loop_mod, None, False),
    ):
        stack, last, addend, queries, nw = _make_inputs(
            4, 2304, 3, 4, has_addend=has_add, norm_dtype=norm_dtype, device="cpu"
        )
        out = mod.attn_res(stack, last, addend, queries, nw, NORM_EPS, True)
        assert out.shape == (3, 4, 2304)
        assert out.dtype == (BF16 if norm_dtype is not None else FP32)
        assert bool((out == 3.0).all())

    assert len(fake_op) == 3
    assert orig_calls == []

    # Off-geometry calls fall back cleanly to Triton orig.
    stack, last, _, _, _ = _make_inputs(4, 2304, 1, 4, norm_dtype=None, device="cpu")
    out_q5 = ops_mod.attn_res(stack, last, None, torch.zeros(5, 2304, dtype=FP32), None, 0.0, True)
    assert out_q5.shape == (5, 4, 2304) and bool((out_q5 == 7.0).all())

    big_stack = torch.zeros(iar.MAX_STACK + 1, 4, 2304, dtype=BF16)
    out_n33 = model_mod.attn_res(
        big_stack, last, None, torch.zeros(1, 2304, dtype=FP32), None, 0.0, False
    )
    assert out_n33.shape == (1, 4, 2304) and bool((out_n33 == 7.0).all())

    out_bad_d = loop_mod.attn_res(
        torch.zeros(2, 4, 2300, dtype=BF16),
        torch.zeros(4, 2300, dtype=BF16),
        None,
        torch.zeros(1, 2300, dtype=FP32),
        None,
        0.0,
        False,
    )
    assert out_bad_d.shape == (1, 4, 2300) and bool((out_bad_d == 7.0).all())
    assert len(orig_calls) == 3
    assert len(fake_op) == 3


@pytest.mark.parametrize("disable_val", ["inkling2_attn_res", "all"])
def test_register_honors_strix_disable(monkeypatch, disable_val):
    seen = []
    monkeypatch.setenv("STRIX_DISABLE", disable_val)
    monkeypatch.setattr(iar, "install", lambda *mods: seen.extend(mods))
    iar.register()
    assert seen == []


# ---- GPU parity tests -------------------------------------------------------


@gpu
@pytest.mark.parametrize("q", [1, 3, 4])
@pytest.mark.parametrize("n_stack", [0, 1, 4, 8, 16])
@pytest.mark.parametrize("has_addend", [False, True])
@pytest.mark.parametrize("has_norm", [False, True])
@pytest.mark.parametrize("normalize_values", [False, True])
def test_gpu_parity_d2304_sweep(q, n_stack, has_addend, has_norm, normalize_values):
    d, t = 2304, 16
    seed = q * 1000 + n_stack * 20 + int(has_addend) * 4 + int(has_norm) * 2 + int(normalize_values)
    norm_dtype = BF16 if has_norm else None
    stack, last, addend, queries, nw = _make_inputs(
        t, d, q, n_stack, has_addend=has_addend, norm_dtype=norm_dtype, seed=seed
    )
    out = torch.empty((q, t, d), dtype=BF16 if has_norm else FP32, device="cuda")
    torch.ops.strix.inkling2_attn_res_bf16(
        out, stack, last, addend, queries, nw, NORM_EPS, normalize_values, EPS
    )
    ref = _ref_attn_res(stack, last, addend, queries, nw, NORM_EPS, normalize_values, EPS)
    _assert_close(out, ref, has_norm=has_norm)


@gpu
@pytest.mark.parametrize("d", [2304, 1024])
@pytest.mark.parametrize("t", [1, 16, 512, 2048])
@pytest.mark.parametrize("q", [1, 3, 4])
@pytest.mark.parametrize("has_norm", [False, True])
def test_gpu_parity_token_counts(d, t, q, has_norm):
    n_stack = 8
    has_addend = q == 1
    normalize_values = q == 4
    norm_dtype = BF16 if has_norm else None
    stack, last, addend, queries, nw = _make_inputs(
        t, d, q, n_stack, has_addend=has_addend, norm_dtype=norm_dtype, seed=d + t + q
    )
    out = torch.empty((q, t, d), dtype=BF16 if has_norm else FP32, device="cuda")
    torch.ops.strix.inkling2_attn_res_bf16(
        out, stack, last, addend, queries, nw, NORM_EPS, normalize_values, EPS
    )
    ref = _ref_attn_res(stack, last, addend, queries, nw, NORM_EPS, normalize_values, EPS)
    _assert_close(out, ref, has_norm=has_norm)


@gpu
@pytest.mark.parametrize("d", [8, 1024, 2048, 2304, 3072, 4096, 6144, 8192])
@pytest.mark.parametrize("q", [2, 4])
@pytest.mark.parametrize("norm_dtype", [None, BF16, FP32])
def test_gpu_parity_general_dims_and_max_stack(d, q, norm_dtype):
    """Covers all thread layouts (8/9/16 warps, 1/2 reps), fp32 norm_weight,
    non-contiguous stack.stride(0), and the N_STACK=32 (33 sources) boundary."""
    t, n_stack = 8, 32
    stack, last, addend, queries, nw = _make_inputs(
        t,
        d,
        q,
        n_stack,
        has_addend=True,
        norm_dtype=norm_dtype,
        seed=d * 10 + q,
        strided_stack=True,
    )
    has_norm = norm_dtype is not None
    out = torch.empty((q, t, d), dtype=BF16 if has_norm else FP32, device="cuda")
    torch.ops.strix.inkling2_attn_res_bf16(
        out, stack, last, addend, queries, nw, NORM_EPS, True, EPS
    )
    ref = _ref_attn_res(stack, last, addend, queries, nw, NORM_EPS, True, EPS)
    _assert_close(out, ref, has_norm=has_norm)


@gpu
def test_gpu_empty_and_extreme_values():
    # T = 0: no-op.
    stack0, last0, add0, q0, nw0 = _make_inputs(0, 2304, 3, 4, has_addend=True, norm_dtype=BF16)
    out0 = torch.empty((3, 0, 2304), dtype=BF16, device="cuda")
    torch.ops.strix.inkling2_attn_res_bf16(out0, stack0, last0, add0, q0, nw0, NORM_EPS, True, EPS)

    # Near-zero (eps dominates) and large values (softmax stability).
    stack, last, addend, queries, nw = _make_inputs(
        16, 2304, 3, 8, has_addend=True, norm_dtype=BF16, seed=42
    )
    stack[:, :4] *= 1e-4
    last[:4] *= 1e-4
    addend[:4] *= 1e-4
    stack[:, 4:8] *= 1e3
    last[4:8] *= 1e3
    addend[4:8] *= 1e3
    out = torch.empty((3, 16, 2304), dtype=BF16, device="cuda")
    torch.ops.strix.inkling2_attn_res_bf16(out, stack, last, addend, queries, nw, NORM_EPS, True, EPS)
    ref = _ref_attn_res(stack, last, addend, queries, nw, NORM_EPS, True, EPS)
    assert torch.isfinite(out).all()
    _assert_close(out, ref, has_norm=True)


@gpu
@pytest.mark.parametrize("t", [1, 16, 512, 2048])
@pytest.mark.parametrize("q", [1, 3, 4])
@pytest.mark.parametrize("has_norm", [False, True])
@pytest.mark.parametrize("normalize_values", [False, True])
def test_gpu_matches_fork_triton(t, q, has_norm, normalize_values):
    """Parity against the fork's Triton attn_res across both row and tiled paths."""
    pytest.importorskip("vllm.models.inkling2.amd.ops.attn_res")
    triton_mod = importlib.import_module("vllm.models.inkling2.amd.ops.attn_res")
    triton_fn = getattr(triton_mod.attn_res, "_strix_orig", triton_mod.attn_res)

    d, n_stack = 2304, 8
    norm_dtype = BF16 if has_norm else None
    stack, last, addend, queries, nw = _make_inputs(
        t, d, q, n_stack, has_addend=(q == 1), norm_dtype=norm_dtype, seed=t * 10 + q
    )
    ref = triton_fn(stack, last, addend, queries, nw, NORM_EPS, normalize_values, EPS)
    out = torch.empty((q, t, d), dtype=BF16 if has_norm else FP32, device="cuda")
    torch.ops.strix.inkling2_attn_res_bf16(
        out, stack, last, addend, queries, nw, NORM_EPS, normalize_values, EPS
    )
    _assert_close(out, ref, has_norm=has_norm)


@gpu
@pytest.mark.parametrize("has_norm", [True, False])
def test_gpu_cuda_graph(has_norm):
    d, t, q, n_stack = 2304, 16, 3, 8
    norm_dtype = BF16 if has_norm else None
    stack, last, addend, queries, nw = _make_inputs(
        t, d, q, n_stack, has_addend=True, norm_dtype=norm_dtype, seed=99
    )
    out_dtype = BF16 if has_norm else FP32
    ref = torch.empty((q, t, d), dtype=out_dtype, device="cuda")
    out = torch.empty((q, t, d), dtype=out_dtype, device="cuda")
    torch.ops.strix.inkling2_attn_res_bf16(
        ref, stack, last, addend, queries, nw, NORM_EPS, True, EPS
    )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.ops.strix.inkling2_attn_res_bf16(
            out, stack, last, addend, queries, nw, NORM_EPS, True, EPS
        )
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.inkling2_attn_res_bf16(
            out, stack, last, addend, queries, nw, NORM_EPS, True, EPS
        )
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert _bits_equal(out, ref)


@gpu
def test_gpu_rejects_bad_inputs():
    stack, last, _, queries, nw = _make_inputs(4, 2304, 3, 4, norm_dtype=BF16)
    out_bf16 = torch.empty((3, 4, 2304), dtype=BF16, device="cuda")
    out_fp32 = torch.empty((3, 4, 2304), dtype=FP32, device="cuda")
    # Wrong out dtype (fp32 when norm_weight provided, bf16 when None).
    with pytest.raises(RuntimeError):
        torch.ops.strix.inkling2_attn_res_bf16(
            out_fp32, stack, last, None, queries, nw, NORM_EPS, False, EPS
        )
    with pytest.raises(RuntimeError):
        torch.ops.strix.inkling2_attn_res_bf16(
            out_bf16, stack, last, None, queries, None, 0.0, False, EPS
        )
    # Q > 4
    with pytest.raises(RuntimeError):
        torch.ops.strix.inkling2_attn_res_bf16(
            torch.empty((5, 4, 2304), dtype=FP32, device="cuda"),
            stack,
            last,
            None,
            torch.zeros(5, 2304, dtype=FP32, device="cuda"),
            None,
            0.0,
            False,
            EPS,
        )
    # N_STACK > 32
    with pytest.raises(RuntimeError):
        torch.ops.strix.inkling2_attn_res_bf16(
            out_fp32,
            torch.zeros(33, 4, 2304, dtype=BF16, device="cuda"),
            last,
            None,
            queries,
            None,
            0.0,
            False,
            EPS,
        )
