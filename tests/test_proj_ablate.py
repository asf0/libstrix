# SPDX-License-Identifier: GPL-3.0-only
"""Native v1 single-direction projection (strix::proj_ablate_bf16).

The GPU tests compare against the FP32 equations in the operator contract and
cover both the aligned uint4 path and the arbitrary-width scalar path.  They
are skipped on machines without gfx1151; registry and Meta-kernel checks do not
require a GPU.
"""

from __future__ import annotations

import pytest
import strix
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    StatelessSymbolicContext,
)

BF16 = torch.bfloat16
OPS = torch.ops.strix


def _supported_device() -> bool:
    try:
        return torch.cuda.is_available() and strix.is_supported_device()
    except Exception:  # noqa: BLE001 - a missing optional ROCm runtime is a skip
        return False


gpu = pytest.mark.skipif(not _supported_device(), reason="needs gfx1151")


def _inputs(rows: int, d: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, d, generator=g, device="cuda", dtype=torch.float32).bfloat16()
    r = torch.randn(d, generator=g, device="cuda", dtype=torch.float32)
    r = r / torch.linalg.vector_norm(r).clamp_min(1.0e-12)
    return x, r


def _reference(x, r, alpha, norm_preserving, positive_only):
    """The contract's FP32 reference, rounded to BF16 only at the end."""
    if alpha == 0.0:
        # Clone the original BF16 words before any FP32 arithmetic.  This
        # preserves NaN payloads, infinities, and both signed zeros exactly.
        return x.clone()

    xf = x.float()
    rf = r.float()
    s = (xf * rf).sum(dim=1, keepdim=True)
    norm_before = xf.square().sum(dim=1, keepdim=True)
    y = xf - alpha * s * rf

    if norm_preserving:
        # For y = x - alpha * (x @ r) * r, q = ||r||^2 gives
        # ||y||^2 = ||x||^2 - (2*alpha - alpha^2*q) * (x @ r)^2.
        # The cross term has no extra q factor.
        direction_sq = rf.square().sum()
        factor = 2.0 * alpha - alpha * alpha * direction_sq
        norm_after = norm_before - factor * s.square()
        valid = (
            (norm_before > 0)
            & (norm_after > 0)
            & (norm_after >= 1.0e-6 * norm_before)
            & torch.isfinite(norm_before)
            & torch.isfinite(norm_after)
        )
        safe_before = torch.where(valid, norm_before, torch.ones_like(norm_before))
        safe_after = torch.where(valid, norm_after, torch.ones_like(norm_after))
        ratio = safe_before / safe_after.clamp_min(1.0e-12)
        scale = torch.where(
            valid & (ratio > 0) & torch.isfinite(ratio),
            torch.sqrt(ratio),
            torch.ones_like(ratio),
        )
        y = y * scale

    out = y.bfloat16()
    if positive_only:
        # Keep the input BF16 values for skipped rows, rather than rounding a
        # second FP32 copy; this also checks the raw-copy requirement.
        out = torch.where(s <= 0, x, out)
    return out


def _assert_close(got, want):
    assert got.dtype == BF16
    assert got.is_contiguous()
    torch.testing.assert_close(got.float(), want.float(), rtol=2.0e-2, atol=2.0e-2)


def _bits_equal(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_registry_row():
    rows = {
        k["name"]: k
        for k in strix.kernels()
        if k["name"] in ("proj_ablate_bf16", "proj_ablate_multi_bf16")
        or k["op"] == "abliteration"
    }
    assert set(rows) == {"proj_ablate_bf16", "proj_ablate_multi_bf16"}
    assert rows["proj_ablate_bf16"]["op"] == "abliteration"
    assert rows["proj_ablate_multi_bf16"]["op"] == "abliteration"
    assert (
        strix.select("abliteration", dtype=BF16, r_dtype=torch.float32)
        == "proj_ablate_bf16"
    )
    for k in (1, 2, 3, 4):
        assert (
            strix.select("abliteration", dtype=BF16, r_dtype=torch.float32, K=k)
            == "proj_ablate_multi_bf16"
        )
    assert (
        strix.select("abliteration", dtype=torch.float16, r_dtype=torch.float32)
        is None
    )
    assert strix.select("abliteration", dtype=BF16, r_dtype=BF16) is None


@gpu
def test_fp32_reference_parity_all_widths_and_flags():
    # D=8/32/256 exercise uint4; the other widths exercise scalar tails and
    # loops with more than one wave iteration.
    for d in (1, 3, 7, 8, 9, 31, 32, 33, 255, 256, 257, 1024):
        x, r = _inputs(5, d, seed=100 + d)
        for norm_preserving, positive_only in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            got = OPS.proj_ablate_bf16(x, r, 0.4, norm_preserving, positive_only)
            want = _reference(x, r, 0.4, norm_preserving, positive_only)
            _assert_close(got, want)
            assert got.shape == x.shape
            assert got.data_ptr() != x.data_ptr()


@gpu
def test_positive_only_copies_nonpositive_rows_bitwise():
    d = 8
    r = torch.zeros(d, device="cuda", dtype=torch.float32)
    r[0] = 1.0
    x = torch.zeros(3, d, device="cuda", dtype=BF16)
    x[0, 0] = 2.0
    x[0, 1] = 1.0
    x[1, 0] = -2.0
    x[2, 1] = 3.0  # s == 0: this row must also be copied unchanged.

    got = OPS.proj_ablate_bf16(x, r, 0.75, True, True)
    want = _reference(x, r, 0.75, True, True)
    _assert_close(got, want)
    assert _bits_equal(got[1], x[1])
    assert _bits_equal(got[2], x[2])
    assert not _bits_equal(got[0], x[0])


@gpu
def test_norm_preserving_restores_row_norm():
    x, r = _inputs(16, 257, seed=211)
    got = OPS.proj_ablate_bf16(x, r, 0.65, True, False)
    want = _reference(x, r, 0.65, True, False)
    _assert_close(got, want)
    before = x.float().square().sum(dim=1)
    after = got.float().square().sum(dim=1)
    # BF16 output rounding prevents an exact norm, but the rescaling must keep
    # it at the original scale rather than collapsing or amplifying the row.
    torch.testing.assert_close(after, before, rtol=8.0e-2, atol=8.0e-2)


@gpu
@pytest.mark.parametrize("d", [8, 17])
@pytest.mark.parametrize("norm_preserving", [False, True])
@pytest.mark.parametrize("positive_only", [False, True])
def test_alpha_zero_is_an_exact_raw_identity(d, norm_preserving, positive_only):
    # Include infinities, a NaN payload, both signed zeros, and large finite
    # values.  The non-finite direction makes any attempted dot/projection
    # arithmetic produce NaNs or infinities instead of an identity.
    special = [0x7F80, 0xFF80, 0x8000, 0x0000, 0x7FC1, 0x7F7F, 0xFF7F, 0x0001]
    words = special + [
        (i * 0x9E37) & 0xFFFF for i in range(2 * d - len(special))
    ]
    x = (
        torch.tensor(words, dtype=torch.int32, device="cuda")
        .to(torch.int16)
        .view(BF16)
        .reshape(2, d)
    )
    directions = (
        torch.full((d,), float("inf"), device="cuda", dtype=torch.float32),
        torch.full(
            (d,), torch.finfo(torch.float32).max, device="cuda", dtype=torch.float32
        ),
    )
    for r in directions:
        # The second direction overflows finite dot products; the first also
        # covers non-finite direction inputs directly.
        got = OPS.proj_ablate_bf16(x, r, 0.0, norm_preserving, positive_only)
        want = _reference(x, r, 0.0, norm_preserving, positive_only)
        assert _bits_equal(got, x)
        assert _bits_equal(want, x)
        assert got.is_contiguous()
        assert got.data_ptr() != x.data_ptr()


@gpu
@pytest.mark.parametrize("d", [8, 17])
def test_near_unit_direction_alpha_half_uses_squared_norm(d):
    # Keep the direction just inside the loader's unit-norm tolerance, but do
    # not normalize it in the operator.  alpha=0.5 avoids the intentional
    # alpha=1 parallel-row degenerate guard.
    scale = 1.00005
    r = torch.zeros(d, device="cuda", dtype=torch.float32)
    r[0] = 0.6 * scale
    r[1] = 0.8 * scale
    assert abs(torch.linalg.vector_norm(r).item() - 1.0) <= 1.0e-4

    # A small perpendicular component makes these rows nearly, but not exactly,
    # parallel to r.  Both d=8 (uint4) and d=17 (scalar) exercise the reduction.
    perpendicular = torch.zeros_like(r)
    perpendicular[0] = -0.8
    perpendicular[1] = 0.6
    coefficients = torch.tensor([2.0, -2.0, 0.5, 1.0], device="cuda")
    offsets = torch.tensor([1.0e-3, -2.0e-3, 3.0e-3, -1.0e-3], device="cuda")
    x = (
        coefficients[:, None] * r[None, :]
        + offsets[:, None] * perpendicular[None, :]
    ).bfloat16()

    alpha = 0.5
    got = OPS.proj_ablate_bf16(x, r, alpha, True, False)
    want = _reference(x, r, alpha, True, False)
    _assert_close(got, want)

    # The corrected factor is 2*alpha - alpha^2*q, where q=||r||^2.  Check the
    # resulting norm behavior as well as elementwise FP32-reference parity.
    q = r.square().sum()
    assert not torch.isclose(q, torch.ones_like(q))
    before = x.float().square().sum(dim=1)
    after = got.float().square().sum(dim=1)
    torch.testing.assert_close(after, before, rtol=8.0e-2, atol=8.0e-2)


@gpu
def test_alpha_one_parallel_rows_are_degenerate_not_amplified():
    # These directions and coefficients are exactly representable in BF16, so
    # alpha=1 makes each nonzero row parallel and the projected row zero.
    r = torch.tensor([0.5, 0.5, 0.5, 0.5, 0, 0, 0, 0], device="cuda")
    coefficients = torch.tensor([1.0, -2.0, 0.5, 0.0], device="cuda")
    x = (coefficients[:, None] * r[None, :]).bfloat16()
    got = OPS.proj_ablate_bf16(x, r, 1.0, True, False)
    want = _reference(x, r, 1.0, True, False)
    _assert_close(got, want)
    assert bool(torch.isfinite(got.float()).all())
    torch.testing.assert_close(got.float(), torch.zeros_like(got.float()), atol=1.0e-2, rtol=0)


@gpu
def test_aligned_parallel_rows_apply_non_degenerate_norm_scale():
    # D=8 exercises the uint4 path. With x = c*r and alpha=0.5, the
    # projection is 0.5*x and norm preservation scales it by 2, restoring x.
    r = torch.tensor([0.5, 0.5, 0.5, 0.5, 0, 0, 0, 0], device="cuda")
    coefficients = torch.tensor([2.0, -2.0, 0.5, 0.0], device="cuda")
    x = (coefficients[:, None] * r[None, :]).bfloat16()
    got = OPS.proj_ablate_bf16(x, r, 0.5, True, False)
    # Signed zero may change during the projection arithmetic; the dedicated
    # raw-identity tests cover bitwise preservation where it is required.
    torch.testing.assert_close(got.float(), x.float(), rtol=0, atol=0)
    before = x.float().square().sum(dim=1)
    after = got.float().square().sum(dim=1)
    torch.testing.assert_close(after, before, rtol=0, atol=0)


@gpu
def test_zero_rows_and_zero_vectors():
    x, r = _inputs(0, 33, seed=300)
    got = OPS.proj_ablate_bf16(x, r, 0.5, True, False)
    assert got.shape == (0, 33) and got.dtype == BF16 and got.is_contiguous()

    x = torch.zeros(3, 33, device="cuda", dtype=BF16)
    got = OPS.proj_ablate_bf16(x, r, 0.5, True, False)
    assert _bits_equal(got, x)

    x = torch.empty(3, 0, device="cuda", dtype=BF16)
    r = torch.empty(0, device="cuda", dtype=torch.float32)
    got = OPS.proj_ablate_bf16(x, r, 0.5, True, False)
    assert got.shape == x.shape and got.dtype == BF16 and got.is_contiguous()
    assert got is not x


@gpu
@pytest.mark.parametrize("rows,d", [(0, 8), (3, 0)])
def test_empty_strided_input_returns_contiguous_layout(rows, d):
    base = torch.empty((rows, 2 * d), device="cuda", dtype=BF16)
    x = base.as_strided((rows, d), (2 * d, 2), 0)
    r = torch.empty(d, device="cuda", dtype=torch.float32)
    expected = torch.empty((rows, d), device="cuda", dtype=BF16)
    assert x.numel() == 0
    assert x.stride() != expected.stride()

    got = OPS.proj_ablate_bf16(x, r, 0.5, True, False)
    assert got.shape == expected.shape
    assert got.stride() == expected.stride()
    assert got.is_contiguous()
    assert got is not x
    assert got.storage_offset() == 0


@gpu
def test_aligned_width_with_unaligned_storage_uses_scalar_fallback():
    d = 32
    g = torch.Generator(device="cuda").manual_seed(401)
    # Both are contiguous views, but their base pointers are not 16-byte
    # aligned.  The operator must not issue uint4/float4 loads for them.
    x = torch.randn(4 * d + 1, generator=g, device="cuda").bfloat16()[1:].view(4, d)
    r = torch.randn(d + 1, generator=g, device="cuda")[1:]
    r.div_(torch.linalg.vector_norm(r))
    assert x.is_contiguous() and r.is_contiguous()
    assert x.data_ptr() % 16 != 0 and r.data_ptr() % 16 != 0
    got = OPS.proj_ablate_bf16(x, r, 0.4, True, False)
    want = _reference(x, r, 0.4, True, False)
    _assert_close(got, want)


@gpu
@pytest.mark.parametrize("alpha", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")])
def test_invalid_alpha(alpha):
    x, r = _inputs(2, 8, seed=501)
    with pytest.raises(RuntimeError, match="alpha"):
        OPS.proj_ablate_bf16(x, r, alpha, True, False)


@gpu
def test_invalid_tensor_contracts():
    x, r = _inputs(2, 8, seed=601)
    with pytest.raises(RuntimeError, match="x must"):
        OPS.proj_ablate_bf16(x.float(), r, 0.5, True, False)
    with pytest.raises(RuntimeError, match="r must"):
        OPS.proj_ablate_bf16(x, r.bfloat16(), 0.5, True, False)
    with pytest.raises(RuntimeError, match="r must"):
        OPS.proj_ablate_bf16(x, r[:-1], 0.5, True, False)
    with pytest.raises(RuntimeError, match="r must"):
        OPS.proj_ablate_bf16(x, r.view(1, 8), 0.5, True, False)
    with pytest.raises(RuntimeError, match="r must"):
        OPS.proj_ablate_bf16(x, r.cpu(), 0.5, True, False)

    wide = torch.randn(2, 16, device="cuda", dtype=BF16)
    with pytest.raises(RuntimeError, match="x must"):
        OPS.proj_ablate_bf16(wide[:, ::2], r, 0.5, True, False)
    r_wide = torch.randn(16, device="cuda")[::2]
    with pytest.raises(RuntimeError, match="r must"):
        OPS.proj_ablate_bf16(x, r_wide, 0.5, True, False)


@gpu
@pytest.mark.parametrize("d", [32, 33])
def test_cuda_graph_capture_and_replay(d):
    x, r = _inputs(6, d, seed=700 + d)
    args = (0.6, True, True)
    OPS.proj_ablate_bf16(x, r, *args)  # warm up module/allocator outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = OPS.proj_ablate_bf16(x, r, *args)

    for seed in (701 + d, 702 + d):
        new_x, new_r = _inputs(6, d, seed=seed)
        x.copy_(new_x)
        r.copy_(new_r)
        graph.replay()
        torch.cuda.synchronize()
        want = _reference(x, r, *args)
        _assert_close(captured, want)


def test_fake_tensor_meta_kernel():
    with FakeTensorMode():
        x = torch.empty((7, 33), dtype=BF16, device="meta")
        r = torch.empty((33,), dtype=torch.float32, device="meta")
        out = OPS.proj_ablate_bf16(x, r, 0.5, True, False)
        assert out.shape == x.shape
        assert out.dtype == BF16
        assert out.is_contiguous()
        assert out.device.type == "meta"


@pytest.mark.parametrize("rows,d", [(0, 8), (3, 0)])
def test_fake_tensor_meta_empty_strided_layout(rows, d):
    with FakeTensorMode():
        base = torch.empty((rows, 2 * d), dtype=BF16, device="meta")
        x = base.as_strided((rows, d), (2 * d, 2), 0)
        r = torch.empty(d, dtype=torch.float32, device="meta")
        expected = torch.empty((rows, d), dtype=BF16, device="meta")
        assert x.numel() == 0
        assert x.stride() != expected.stride()

        out = OPS.proj_ablate_bf16(x, r, 0.5, True, False)
        assert out.shape == expected.shape
        assert out.stride() == expected.stride()
        assert out.is_contiguous()
        assert out.storage_offset() == 0
        assert out is not x


def test_fake_tensor_meta_symbolic_rows():
    env = ShapeEnv()
    mode = FakeTensorMode(shape_env=env)
    probe = mode.from_tensor(
        torch.empty(37, 1, device="meta"),
        symbolic_context=StatelessSymbolicContext(
            dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC]
        ),
    )
    rows = probe.shape[0]
    assert isinstance(rows, torch.SymInt)

    with mode:
        x = torch.empty((rows, 33), dtype=BF16, device="meta")
        r = torch.empty((33,), dtype=torch.float32, device="meta")
        before = (len(env.guards), dict(env.replacements))
        out = OPS.proj_ablate_bf16(x, r, 0.5, True, False)

    assert (len(env.guards), dict(env.replacements)) == before
    assert isinstance(out.shape[0], torch.SymInt)
    assert str(out.shape[0]) == str(rows)
    assert out.stride(0) == 33
    assert out.stride(1) == 1
    assert out.storage_offset() == 0
    assert out.device.type == "meta"


@gpu
def test_torch_compile_fullgraph_dynamic():
    torch._dynamo.reset()

    def fn(x, r, alpha, norm_preserving, positive_only):
        return OPS.proj_ablate_bf16(x, r, alpha, norm_preserving, positive_only)

    compiled = torch.compile(fn, backend="aot_eager", fullgraph=True, dynamic=True)
    try:
        for rows, d in ((3, 33), (11, 35)):
            x, r = _inputs(rows, d, seed=800 + rows + d)
            got = compiled(x, r, 0.5, True, False)
            want = _reference(x, r, 0.5, True, False)
            _assert_close(got, want)
    finally:
        torch._dynamo.reset()


def _orthonormal_basis(k: int, d: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((k, d), generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw.T, mode="reduced")
    return q.T.contiguous().to("cuda")


def _reference_multi(
    x: torch.Tensor,
    r_basis: torch.Tensor,
    alphas: torch.Tensor,
    norm_preserving: bool,
    positive_only: bool,
) -> torch.Tensor:
    xf = x.float()
    rf = r_basis.float()
    af = alphas.float()
    dots = xf @ rf.T
    if positive_only:
        dots = dots.clamp(min=0.0)
    y = xf - (dots * af) @ rf
    if norm_preserving:
        nb = (xf * xf).sum(dim=-1, keepdim=True)
        factor = 2.0 * af - af * af
        delta_sq = (dots * dots * factor).sum(dim=-1, keepdim=True)
        na = nb - delta_sq
        valid = (nb > 0.0) & torch.isfinite(nb) & torch.isfinite(na) & (na > 0.0) & (na >= 1e-6 * nb)
        scale = torch.where(valid, torch.sqrt(nb / na.clamp_min(1e-12)), torch.ones_like(nb))
        y = y * scale
    return y.to(BF16)


@gpu
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("d", [37, 2048])
@pytest.mark.parametrize("norm_preserving", [True, False])
@pytest.mark.parametrize("positive_only", [True, False])
def test_proj_ablate_multi_parity(k, d, norm_preserving, positive_only):
    g = torch.Generator(device="cpu").manual_seed(900 + k * 31 + d)
    x = torch.randn((17, d), generator=g, dtype=BF16).to("cuda")
    r_basis = _orthonormal_basis(k, d, seed=1000 + k * 17 + d)
    alphas = torch.tensor([1.35, 0.85, 0.45, 0.20][:k], dtype=torch.float32, device="cuda")
    got = OPS.proj_ablate_multi_bf16(x, r_basis, alphas, norm_preserving, positive_only)
    want = _reference_multi(x, r_basis, alphas, norm_preserving, positive_only)
    _assert_close(got, want)


def test_proj_ablate_multi_meta_shape():
    with FakeTensorMode():
        x = torch.empty((13, 2048), dtype=BF16, device="meta")
        r_basis = torch.empty((3, 2048), dtype=torch.float32, device="meta")
        alphas = torch.empty((3,), dtype=torch.float32, device="meta")
        out = OPS.proj_ablate_multi_bf16(x, r_basis, alphas, True, False)
        assert out.shape == x.shape
        assert out.dtype == BF16
        assert out.is_contiguous()


@gpu
@pytest.mark.parametrize("d", [32, 33])
def test_proj_ablate_multi_cuda_graph_capture_and_replay(d):
    k = 3
    g = torch.Generator(device="cpu").manual_seed(1200 + d)
    x = torch.randn((8, d), generator=g, dtype=BF16).to("cuda")
    r_basis = _orthonormal_basis(k, d, seed=1300 + d)
    alphas = torch.tensor([1.15, 0.75, 0.40], dtype=torch.float32, device="cuda")
    OPS.proj_ablate_multi_bf16(x, r_basis, alphas, True, True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = OPS.proj_ablate_multi_bf16(x, r_basis, alphas, True, True)

    for seed in (1400 + d, 1410 + d):
        g2 = torch.Generator(device="cpu").manual_seed(seed)
        x.copy_(torch.randn((8, d), generator=g2, dtype=BF16).to("cuda"))
        r_basis.copy_(_orthonormal_basis(k, d, seed=seed + 1))
        graph.replay()
        torch.cuda.synchronize()
        want = _reference_multi(x, r_basis, alphas, True, True)
        _assert_close(captured, want)
