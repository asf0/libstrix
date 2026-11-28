# SPDX-License-Identifier: GPL-3.0-only
"""GPU side of the NPU chain programs (csrc/npu_gpu) against the CPU references
of libstrix_npu.so (csrc/npu/c_api.cpp, ABI v2): npu_chain_pack_a byte for byte
against strix_npu_ref_pack_a of the codes quantized on the CPU with the same
rule, npu_chain_epilogue bit for bit against strix_npu_ref_epilogue.

Needs gfx1151 and STRIX_NPU_LIB pointing at a built libstrix_npu.so; no NPU.
The library calls are CPU only (no device is opened).

Defined behaviour checked here (chain_pack_a.hip, chain_epilogue.hip):
  - a_scale[r] = max|x[r]| / 127 in fp32; 0 (and zero codes) for an all-zero
    row; NaN (0x7fc00000, and zero codes) for a row holding a NaN or an Inf.
  - codes = clamp(rint(x / a_scale), -127, 127), fp32 division, ties to even.
  - live rows < padded rows: the dead rows are zero codes, a_scale untouched.
  - every byte an element maps to is written (stale arena contents from an
    earlier, larger call never survive there); nothing past a_bytes is written.
  - epilogue NaN outputs match the reference's NaN-ness (the payload of a NaN
    made on the GPU, e.g. Inf * 0, may differ); everything else bit-equal.
"""

import ctypes
import os

import numpy as np
import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

K = 2560
PITCH_GDN, PITCH_QSA = 16800, 14400  # chain C pitches (14 / 12 panels of 1200)


@pytest.fixture(scope="module")
def lib() -> ctypes.CDLL:
    path = os.environ.get("STRIX_NPU_LIB")
    if not path or not os.path.exists(path):
        pytest.skip("STRIX_NPU_LIB does not name a built libstrix_npu.so")
    L = ctypes.CDLL(path)
    if not hasattr(L, "strix_npu_ref_pack_a") or not hasattr(L, "strix_npu_ref_epilogue"):
        pytest.skip("libstrix_npu.so without ABI v2 (strix_npu_ref_pack_a)")
    vp, sz, i, u32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_uint32
    L.strix_npu_ref_pack_a.argtypes, L.strix_npu_ref_pack_a.restype = [i, sz, vp, vp, sz], i
    L.strix_npu_ref_epilogue.argtypes = [vp, sz, sz, sz, u32, vp, vp, vp]
    L.strix_npu_ref_epilogue.restype = i
    L.strix_npu_last_error.argtypes, L.strix_npu_last_error.restype = [], ctypes.c_char_p
    return L


# ---- CPU models ----------------------------------------------------------------


def a_bytes(padded: int) -> int:
    return strix.npu_chain_a_bytes(padded)


def ref_quant(x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """The scale rule of chain_pack_a.hip in NumPy fp32: (codes int8 [rows, K],
    a_scale fp32 [rows])."""
    bits = x.cpu().contiguous().view(torch.int16).numpy().view(np.uint16)
    xf = (bits.astype(np.uint32) << 16).view(np.float32)
    amax_bits = (bits & 0x7FFF).max(axis=1) if bits.shape[0] else np.zeros(0, np.uint16)
    poisoned = amax_bits >= 0x7F80
    zero = amax_bits == 0
    amax = (amax_bits.astype(np.uint32) << 16).view(np.float32)
    scale = (amax / np.float32(127.0)).astype(np.float32)
    scale[zero] = np.float32(0.0)
    scale[poisoned] = np.uint32(0x7FC00000).view(np.float32)
    ok = ~(poisoned | zero)
    codes = np.zeros(xf.shape, dtype=np.int8)
    if ok.any():
        q = np.rint((xf[ok] / scale[ok, None]).astype(np.float32))
        codes[ok] = np.clip(q, -127, 127).astype(np.int8)
    return codes, scale


def ref_pack(L, codes: np.ndarray, padded: int) -> np.ndarray:
    """strix_npu_ref_pack_a of `codes` padded with zero rows to `padded`."""
    full = np.zeros((padded, K), dtype=np.int8)
    full[: codes.shape[0]] = codes
    out = np.empty(a_bytes(padded), dtype=np.uint8)
    rc = L.strix_npu_ref_pack_a(1, padded, full.ctypes.data, out.ctypes.data, out.size)
    assert rc == 0, L.strix_npu_last_error()
    return out


def valid_mask(L, padded: int) -> np.ndarray:
    """Bytes of the A argument some element maps to."""
    return ref_pack(L, np.ones((padded, K), dtype=np.int8), padded) != 0


def ref_epilogue(L, c16: np.ndarray, pitch: int, n: int, shift: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rows = a.size
    out = np.empty((rows, n), dtype=np.uint16)
    c16 = np.ascontiguousarray(c16, dtype=np.int16)
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    rc = L.strix_npu_ref_epilogue(c16.ctypes.data, rows, pitch, n, shift, a.ctypes.data, b.ctypes.data,
                                  out.ctypes.data)
    assert rc == 0, L.strix_npu_last_error()
    return out


def f32_to_bf16(f: np.ndarray) -> np.ndarray:
    """pack.h f32_to_bf16_rne on arrays."""
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32).astype(np.uint64)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    r = np.where(nan, ((u >> 16) | 0x40) & 0xFFFF, r)
    return r.astype(np.uint16)


def bf16_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def assert_bf16_equal(got: np.ndarray, want: np.ndarray) -> None:
    got, want = np.asarray(got, np.uint16), np.asarray(want, np.uint16)
    assert got.shape == want.shape
    gnan, wnan = (got & 0x7FFF) > 0x7F80, (want & 0x7FFF) > 0x7F80
    assert np.array_equal(gnan, wnan), f"NaN pattern differs at {np.argwhere(gnan != wnan)[:5].tolist()}"
    bad = (got != want) & ~wnan
    assert not bad.any(), (
        f"{int(bad.sum())} elements differ, first at {np.argwhere(bad)[:5].tolist()}: "
        f"got {got[bad][:5]}, want {want[bad][:5]}"
    )


def bits_u16(t: torch.Tensor) -> np.ndarray:
    return t.cpu().contiguous().view(torch.int16).numpy().view(np.uint16)


def activations(rows: int, seed: int, width: int = K) -> torch.Tensor:
    """bf16 rows of normal values with per-row magnitudes over ~12 octaves and
    a few outliers, like hidden states."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, width, generator=g)
    x *= torch.exp2(torch.randint(-8, 5, (rows, 1), generator=g).float())
    hot = torch.randint(0, width, (rows, 3), generator=g)
    x.scatter_(1, hot, torch.randn(rows, 3, generator=g) * 40)
    return x.to(torch.bfloat16)


def extreme_rows() -> torch.Tensor:
    """16 rows of edge cases (one row group)."""
    f = torch.zeros(16, K)
    f[1, 7] = 1.0  # one nonzero value: its code is 127, the rest 0
    f[2] = torch.linspace(-127, 127, K).round()  # amax 127 -> scale exactly 1
    f[2, :8] = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 126.5, -126.5])  # ties to even
    f[3] = 3.3895e38  # bf16 max: scale finite
    f[3, ::2] *= -1
    f[4, 100] = float("inf")
    f[5, 200] = float("nan")
    f[6, 300] = float("-inf")
    f[6, 301] = 5.0
    f[7] = 1e-40  # bf16 subnormals: subnormal fp32 scale
    f[7, 5] = -2e-40
    f[8] = -1.0  # all equal
    f[9, :] = torch.arange(K) % 3 - 1.0
    f[10, 0], f[10, K - 1] = 1e-30, -1e30  # 60 decades: small values round to 0
    f[11] = torch.full((K,), -0.0)  # negative zeros: a zero row
    f[12:] = torch.randn(4, K)
    return f.to(torch.bfloat16)


# ---- pack_a --------------------------------------------------------------------


def run_pack(x: torch.Tensor, padded: int, arena: torch.Tensor, via_ptr: bool = False) -> torch.Tensor:
    a_scale = torch.full((max(x.shape[0], 1),), -1.0, dtype=torch.float32, device="cuda")
    if via_ptr:
        torch.ops.strix.npu_chain_pack_a_ptr(x, arena.data_ptr(), arena.numel(), padded, a_scale)
    else:
        torch.ops.strix.npu_chain_pack_a(x, arena, padded, a_scale)
    torch.cuda.synchronize()
    return a_scale


def check_pack(L, x: torch.Tensor, padded: int, arena: torch.Tensor | None = None, via_ptr: bool = False,
               fill: int = 0) -> None:
    rows = x.shape[0]
    size = a_bytes(padded)
    if arena is None:
        arena = torch.full((size + 4096,), fill, dtype=torch.uint8, device="cuda")
    tail_before = arena[size:].cpu().numpy().copy()
    a_scale = run_pack(x, padded, arena, via_ptr)
    codes, scale = ref_quant(x)
    want = ref_pack(L, codes, padded)
    got = arena[:size].cpu().numpy()
    mask = valid_mask(L, padded)
    bad = (got != want) & mask
    if bad.any():
        where = np.flatnonzero(bad)[:5]
        raise AssertionError(f"{int(bad.sum())} A bytes differ, first offsets {where.tolist()}: "
                             f"got {got[where].tolist()}, want {want[where].tolist()}")
    if fill == 0:
        assert np.array_equal(got, want), "a byte no element maps to was written"
    assert np.array_equal(arena[size:].cpu().numpy(), tail_before), "wrote past the A size"
    got_scale = a_scale[:rows].cpu().numpy().view(np.uint32)
    assert np.array_equal(got_scale, scale.view(np.uint32)), (
        f"a_scale differs at rows {np.flatnonzero(got_scale != scale.view(np.uint32))[:5].tolist()}"
    )
    if a_scale.numel() > rows:
        assert (a_scale[rows:] == -1).all(), "a_scale written past the live rows"


@pytest.mark.parametrize(
    "rows,padded",
    [(16, 16), (5, 16), (17, 32), (192, 192), (200, 208), (208, 208), (1000, 1024), (2048, 2048),
     (4096, 4096), (8000, 8192), (16384, 16384)],
)
def test_pack_matches_reference(lib, rows, padded):
    x = activations(rows, seed=rows * 7 + padded).cuda()
    check_pack(lib, x, padded)


def test_pack_zero_live_rows(lib):
    x = torch.empty((0, K), dtype=torch.bfloat16, device="cuda")
    check_pack(lib, x, 32, fill=0x5A)


def test_pack_extreme_values(lib):
    x = extreme_rows().cuda()
    check_pack(lib, x, 16)
    codes, scale = ref_quant(x)
    assert np.isnan(scale[4]) and np.isnan(scale[5]) and np.isnan(scale[6])
    assert scale[0] == 0 and scale[11] == 0 and (codes[0] == 0).all() and (codes[11] == 0).all()
    assert scale[2] == 1.0 and codes[2, :8].tolist() == [0, 2, 2, 0, -2, -2, 126, -126]
    assert codes[1, 7] == 127 and np.isfinite(scale[3])
    # The same rows inside a larger call, past the 12-slot generation boundary.
    big = activations(400, seed=3)
    big[200:216] = extreme_rows()
    check_pack(lib, big.cuda(), 400)


def test_pack_stale_arena(lib):
    """A smaller call after a larger one into the same arena: every byte the
    smaller program reads holds its own value."""
    arena = torch.empty(a_bytes(4096) + 4096, dtype=torch.uint8, device="cuda")
    arena.random_(0, 256)
    run_pack(activations(4096, seed=11).cuda(), 4096, arena)
    check_pack(lib, activations(1000, seed=12).cuda(), 1024, arena=arena, fill=1)
    # Dead rows of the smaller call over live rows of the larger one.
    run_pack(activations(4096, seed=13).cuda(), 4096, arena)
    check_pack(lib, activations(3, seed=14).cuda(), 208, arena=arena, fill=1)


def test_pack_strided_and_unaligned(lib):
    # The 27B's K halves: views of a [rows, 5120] tensor (row stride 5120).
    wide = activations(300, seed=21, width=2 * K).cuda()
    check_pack(lib, wide[:, :K], 304)
    check_pack(lib, wide[:, K:], 304)
    # Row stride not a multiple of 8 and a base off 16 bytes: the scalar loads.
    odd = activations(100, seed=22, width=K + 3).cuda()
    check_pack(lib, odd[:, 1: K + 1], 112)
    flat = activations(1, seed=23, width=50 * K + 1).cuda().view(-1)
    check_pack(lib, flat[1:].view(50, K), 64)


def test_pack_via_pointer(lib):
    check_pack(lib, activations(777, seed=31).cuda(), 784, via_ptr=True, fill=0xEE)


def test_pack_rejects_bad_arguments(lib):
    x = activations(32, seed=41).cuda()
    small = torch.empty(a_bytes(32) - 1, dtype=torch.uint8, device="cuda")
    a_scale = torch.empty(32, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="A arena"):
        torch.ops.strix.npu_chain_pack_a(x, small, 32, a_scale)
    arena = torch.empty(a_bytes(64), dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match="multiple of 16"):
        torch.ops.strix.npu_chain_pack_a(x, arena, 40, a_scale)
    with pytest.raises(RuntimeError, match="exceed padded_rows"):
        torch.ops.strix.npu_chain_pack_a(x, arena, 16, a_scale)
    with pytest.raises(RuntimeError, match="a_scale"):
        torch.ops.strix.npu_chain_pack_a(x, arena, 32, a_scale[:31])


# ---- epilogue ------------------------------------------------------------------


def c16_values(rows: int, pitch: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = rng.integers(-32768, 32768, size=(rows, pitch), dtype=np.int64)
    c[:, ::97] = rng.integers(-40, 40, size=c[:, ::97].shape)  # small sums
    c[::13, ::5] = 32767  # saturated
    c[::17, 3::5] = -32768
    c[:, 1::11] = 0
    return c.astype(np.int16)


def scales(rows: int, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = np.exp2(rng.uniform(-30, 0, rows)).astype(np.float32)
    b = np.exp2(rng.uniform(-22, -8, n)).astype(np.float32)
    if rows > 8:
        a[1] = 0.0  # zero row
        a[2] = np.float32(np.nan)  # poisoned row
        a[3] = np.float32(3e36)  # overflows to Inf
        a[4] = np.float32(1e-37)  # products in the denormal range
        a[5] = np.float32(2.0 ** -140)  # a denormal scale
    if n > 8:
        b[0] = 0.0  # all-zero weight column (Inf * 0 = NaN on row 3)
        b[7] = np.float32(2.0 ** -149)
    return a, b


def run_epilogue(c16: torch.Tensor, pitch: int, shift: int, a: np.ndarray, b: np.ndarray, rows: int, n: int,
                 via_ptr: bool = False, **kw) -> torch.Tensor:
    at, bt = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()
    out = kw.pop("out", None)
    if out is None:
        out = torch.empty((rows, n), dtype=torch.bfloat16, device="cuda")
    args = {"c_col": kw.get("c_col", 0), "row_off": kw.get("row_off", 0), "col_off": kw.get("col_off", 0),
            "accumulate": kw.get("accumulate", False)}
    if via_ptr:
        torch.ops.strix.npu_chain_epilogue_ptr(c16.data_ptr(), c16.numel() * 2, pitch, shift, at, bt, out, rows,
                                               n, **args)
    else:
        torch.ops.strix.npu_chain_epilogue(c16, pitch, shift, at, bt, out, rows, n, **args)
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize(
    "rows,pitch,n,shift",
    [(1, 16800, 16800, 0), (16, 16800, 16480, 9), (100, 14400, 13952, 7), (208, 14400, 13312, 31),
     (1000, 16800, 16480, 1), (2048, 16800, 16480, 12), (8192, 16800, 16480, 9), (33, 40, 37, 3)],
)
def test_epilogue_matches_reference(lib, rows, pitch, n, shift):
    c = c16_values(rows, pitch, seed=rows + shift)
    a, b = scales(rows, pitch, seed=rows * 3 + shift)
    want = ref_epilogue(lib, c, pitch, n, shift, a, b)
    got = run_epilogue(torch.from_numpy(c).cuda().view(-1), pitch, shift, a, b, rows, n)
    assert_bf16_equal(bits_u16(got), want)


@pytest.mark.parametrize("shift", [0, 1, 5, 9, 15, 16, 23, 31])
def test_epilogue_shifts(lib, shift):
    rows, pitch = 64, 1200
    c = c16_values(rows, pitch, seed=shift)
    a, b = scales(rows, pitch, seed=100 + shift)
    want = ref_epilogue(lib, c, pitch, pitch, shift, a, b)
    got = run_epilogue(torch.from_numpy(c).cuda(), pitch, shift, a, b, rows, pitch, via_ptr=shift % 2 == 1)
    assert_bf16_equal(bits_u16(got), want)


@pytest.mark.parametrize(
    "c_col,n,row_off,col_off",
    [(0, 16384, 0, 0), (16384, 96, 0, 0), (16384, 96, 5, 3), (8, 1000, 1, 8), (3, 77, 2, 1), (1200, 1201, 0, 0)],
)
def test_epilogue_into_offset(lib, c_col, n, row_off, col_off):
    """A column range of C into a slice of a larger tensor (the GDN [qkvz | ba]
    split), aligned and unaligned; the rest of the tensor stays as it was."""
    rows, pitch, shift = 48, 16800, 9
    c = c16_values(rows, pitch, seed=c_col + n)
    a, b = scales(rows, pitch, seed=7)
    full = ref_epilogue(lib, c, pitch, c_col + n, shift, a, b)[:, c_col:]
    out = torch.full((rows + row_off + 3, n + col_off + 5), 1.25, dtype=torch.bfloat16, device="cuda")
    before = bits_u16(out)
    run_epilogue(torch.from_numpy(c).cuda().view(-1), pitch, shift, a, b, rows, n, out=out, c_col=c_col,
                 row_off=row_off, col_off=col_off, via_ptr=c_col % 2 == 1)
    got = bits_u16(out)
    assert_bf16_equal(got[row_off: row_off + rows, col_off: col_off + n], full)
    keep = np.ones(got.shape, dtype=bool)
    keep[row_off: row_off + rows, col_off: col_off + n] = False
    assert np.array_equal(got[keep], before[keep]), "wrote outside the destination slice"


@pytest.mark.parametrize("col_off", [0, 1])
def test_epilogue_accumulate(lib, col_off):
    """out = bf16(float(out) + y_f32): the second K half of the 27B."""
    rows, pitch, n, shift = 300, 16800, 16480, 9
    c = c16_values(rows, pitch, seed=5)
    a, b = scales(rows, pitch, seed=6)
    # The fp32 value the reference rounds, left to right (Inf * 0 on row 3).
    with np.errstate(all="ignore"):
        y = (c[:, :n].astype(np.float32) * np.float32(2.0 ** shift)) * a[:, None]
        y = (y * b[None, :n]).astype(np.float32)
    assert_bf16_equal(f32_to_bf16(y), ref_epilogue(lib, c, pitch, n, shift, a, b))  # the model is the reference
    g = torch.Generator().manual_seed(9)
    d = (torch.randn(rows, n + col_off, generator=g) * 1e-3).to(torch.bfloat16)
    out = d.clone().cuda()
    run_epilogue(torch.from_numpy(c).cuda().view(-1), pitch, shift, a, b, rows, n, out=out, col_off=col_off,
                 accumulate=True)
    with np.errstate(all="ignore"):
        dsum = (bf16_f32(bits_u16(d)[:, col_off:]) + y).astype(np.float32)
    assert_bf16_equal(bits_u16(out)[:, col_off:], f32_to_bf16(dsum))


def test_epilogue_rejects_bad_arguments(lib):
    c = torch.zeros(16 * 1200, dtype=torch.int16, device="cuda")
    a = torch.ones(16, dtype=torch.float32, device="cuda")
    b = torch.ones(1200, dtype=torch.float32, device="cuda")
    out = torch.empty((16, 1200), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="shift"):
        torch.ops.strix.npu_chain_epilogue(c, 1200, 32, a, b, out, 16, 1200)
    with pytest.raises(RuntimeError, match="pitch"):
        torch.ops.strix.npu_chain_epilogue(c, 1200, 0, a, b, out, 16, 1200, c_col=1)
    with pytest.raises(RuntimeError, match="outside out"):
        torch.ops.strix.npu_chain_epilogue(c, 1200, 0, a, b, out, 16, 1200, row_off=1)
    with pytest.raises(RuntimeError, match="smaller"):
        torch.ops.strix.npu_chain_epilogue(c[:-1], 1200, 0, a, b, out, 16, 1200)


# ---- both ----------------------------------------------------------------------


def test_round_trip_through_cpu_gemm(lib):
    """pack -> (the NPU's int32 sum and int16 rounding, emulated) -> epilogue
    stays within the contract's error of the exact product."""
    rows, n, shift = 64, 1200, 9
    x = activations(rows, seed=51).cuda()
    g = torch.Generator().manual_seed(52)
    wcode = torch.randint(-127, 128, (n, K), generator=g, dtype=torch.int64)
    b = np.exp2(np.random.default_rng(53).uniform(-14, -10, n)).astype(np.float32)
    arena = torch.zeros(a_bytes(rows), dtype=torch.uint8, device="cuda")
    a_scale = run_pack(x, rows, arena)
    codes, scale = ref_quant(x)
    assert np.array_equal(a_scale.cpu().numpy().view(np.uint32), scale.view(np.uint32))
    s = torch.from_numpy(codes.astype(np.int64)) @ wcode.t()  # exact int32 sums
    c16 = torch.clamp((s + (1 << (shift - 1))) >> shift, -32768, 32767).to(torch.int16)
    got = strix.npu_chain_epilogue(c16.cuda().view(-1), n, shift, a_scale, torch.from_numpy(b).cuda(), rows, n)
    want = ref_epilogue(lib, c16.numpy(), n, n, shift, scale, b)
    assert_bf16_equal(bits_u16(got), want)
    exact = s.double().numpy() * scale[:, None].astype(np.float64) * b[None, :].astype(np.float64)
    err = np.abs(bf16_f32(bits_u16(got)).astype(np.float64) - exact)
    # int16 rounding step, then bf16 rounding of the rounded value (half an ulp of |exact| + step)
    step = 2.0 ** (shift - 1) * scale[:, None] * b[None, :]
    bound = step * (1 + 2.0 ** -8) + np.abs(exact) * 2.0 ** -8
    assert (err <= bound * 1.0001).all()
