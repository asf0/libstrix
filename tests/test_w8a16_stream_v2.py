# SPDX-License-Identifier: GPL-3.0-only
"""strix::w8a16_stream_gemm's v2 weight stream (csrc/gemm/w8a16_stream_gemm.hip):
the same sums as the v1 kernel it replaces, bit for bit, at every knob and
launch config.

The op under test is the built-in one, or with STRIX_W8ST_LIB=<side library
from bench/model/hot_hip_build.py --op w8a16_stream_gemm> that library's (an
image whose _C.so has v1 only). Its output is compared with
  - an fp32 reference on the dequantized weight (tolerance),
  - the v1 kernel, bit for bit (int16 views, so -0 and +0 differ): the
    built-in op when testing a side library (an image without v2 runs v1
    there), else the built-in op with cfg bit 4 (a build that keeps v1),
  - itself with cfg bit 5 (v2 forced) and bit 4 (v1, when the build has it),
    and under every forced split-K count.
The cfg bits go to the op under test only: an image's built-in op without v2
reads bits 1-3 (split-K) and ignores the rest, so the reference sees the
same split.

Shapes are the ones the int8 copies serve at 9-64 rows (Raon-1-mini and its
DFlash 2 draft, Flint, Qwen3.8-Flash-Next, Qwen3.8-27B INT8 group 128) plus
edge cases: per-channel K % 128 == 64 tails, K = 128 (one stage), ragged N
(not a multiple of 16 or 128), padded and sliced weight rows (a row slice of a
merged copy, as Inkling 2's projections take), strided activation rows,
bias. Rows 1-64 (the op takes them all; 9-64 are served).

    bench/container/run.sh python -m pytest tests/test_w8a16_stream_v2.py -q
    STRIX_W8ST_LIB=/work/profiles/hot-ab/hip/w8a16_stream_gemm_<tag>.so \\
        bench/container/run.sh python -m pytest tests/test_w8a16_stream_v2.py -q
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

_LIB = os.environ.get("STRIX_W8ST_LIB", "")
CFG_V1, CFG_V2 = 16, 32


def _has_builtin() -> bool:
    try:
        torch.ops.strix.w8a16_stream_gemm  # noqa: B018
    except (AttributeError, RuntimeError):
        return False
    return True


needs_op = pytest.mark.skipif(not _has_builtin(), reason="_C.so without w8a16_stream_gemm")
_SIDE = {}


def _op():
    if not _LIB:
        return torch.ops.strix.w8a16_stream_gemm
    if "op" not in _SIDE:
        p = Path(_LIB).resolve()
        meta = json.loads(p.with_suffix(".so.json").read_text())
        assert meta["op"] == "w8a16_stream_gemm", meta
        torch.ops.load_library(str(p))
        _SIDE["op"] = getattr(getattr(torch.ops, meta["namespace"]), meta["op"])
    return _SIDE["op"]


def _v1(x, w, s, bias, group, split=0):
    """The v1 kernel's output: the image's built-in op (side library under
    test), else the built-in op with cfg bit 4."""
    cfg = split << 1
    if _LIB:
        return torch.ops.strix.w8a16_stream_gemm(x, w, s, bias, group, cfg if split else -1)
    return torch.ops.strix.w8a16_stream_gemm(x, w, s, bias, group, cfg | CFG_V1)


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def _case(n, k, m, group, *, pad=0, bias=False, seed=0, row_off=0):
    """uint8b128 weights [n, k] (rows padded by `pad` bytes, starting `row_off`
    rows into a larger buffer), bf16 scales, activations [m, k]."""
    g = torch.Generator(device="cuda")
    g.manual_seed(seed * 7919 + n + k + m)
    buf = torch.randint(0, 256, (n + row_off, k + pad), dtype=torch.uint8, device="cuda",
                        generator=g)
    w = buf[row_off:, :k]
    if group:
        sbuf = (torch.rand(n + row_off, k // group, device="cuda", generator=g) * 2e-3
                + 1e-4).bfloat16()
        s = sbuf[row_off:]
    else:
        s = (torch.rand(n, device="cuda", generator=g) * 2e-3 + 1e-4).bfloat16()
    x = torch.randn(m, k, device="cuda", generator=g).bfloat16()
    b = (torch.randn(n, device="cuda", generator=g) * 0.1).bfloat16() if bias else None
    return x, w, s, b


def _reference(x, w, s, group, bias):
    """fp32 on the dequantized weight (the largest served shape, 34,816 x
    5,120, stays under 1 GiB)."""
    q = w.float() - 128.0
    n, k = q.shape
    if group:
        q = (q.view(n, k // group, group) * s.float()[..., None]).view(n, k)
    else:
        q = q * s.float()[:, None]
    out = (x.float() @ q.t()).double()
    return out if bias is None else out + bias.double()


def _check(x, w, s, b, group, *, splits=(0,)):
    op = _op()
    for split in splits:
        cfg = (split << 1) if split else -1
        out = op(x, w, s, b, group, cfg)
        ref = _reference(x, w, s, group, b)
        rel = float((out.double() - ref).norm() / ref.norm().clamp_min(1e-30))
        assert rel < 1e-2, (split, rel)
        base = _v1(x, w, s, b, group, split)
        assert _bits_equal(out, base), f"v2 differs from v1 (split {split})"
        if _LIB or os.environ.get("STRIX_W8ST_BUILTIN_V2") == "1":
            forced = op(x, w, s, b, group, (split << 1) | CFG_V2)
            assert _bits_equal(forced, base), f"forced v2 differs (split {split})"
            v1_in = op(x, w, s, b, group, (split << 1) | CFG_V1)
            assert _bits_equal(v1_in, base), f"the library's v1 differs (split {split})"


# (N, K, group): served shapes; group -1 = dense_w8's rule (128 when K % 128
# == 0, else per channel).
SERVED = {
    # Raon-1-mini dense_w8 copies (merged RDA in_proj, MLA q_a | kv_a | g).
    "raon": [(20688, 2560), (5120, 128), (2560, 5120), (6272, 2560), (7680, 576),
             (10240, 512), (2176, 2560), (2560, 1088), (24064, 2560), (2560, 12032)],
    # Raon-1-mini DFlash 2 draft (bf16 linears, dense_w8 copies).
    "raon-draft": [(3840, 2560), (2560, 2560), (16384, 2560), (2560, 8192), (640, 2560),
                   (256, 2560), (2560, 51200)],
    "flint": [(5120, 2048), (2048, 4096), (12288, 2048), (2048, 6144), (2048, 2048),
              (2048, 1024), (256, 2048)],
    "qfn": [(16384, 2560), (2560, 6144), (13312, 2560), (1280, 2560), (2560, 640)],
    "q27-int8": [(16384, 5120), (5120, 6144), (14336, 5120), (34816, 5120),
                 (5120, 17408)],
}
_SERVED = [(model, n, k) for model, shapes in SERVED.items() for n, k in shapes]


def _group(k: int) -> int:
    return 128 if k % 128 == 0 else 0


@needs_op
@pytest.mark.parametrize("model,n,k", _SERVED, ids=[f"{m}-{n}x{k}" for m, n, k in _SERVED])
@pytest.mark.parametrize("m", [9, 16, 32, 64])
def test_served_shapes_bitwise(model, n, k, m):
    pad = 128 if k % 1024 == 0 else 0
    x, w, s, b = _case(n, k, m, _group(k), pad=pad, seed=m)
    _check(x, w, s, b, _group(k))


# Every row count on shapes that cover each kernel path: group 128 with one
# stage (K 128), per channel with a 64-k tail (K 576 / 1088), split-K picked
# (N 2,560 / 2,176 / 576), many column blocks (N 20,688).
EDGE = [(5120, 128, 128), (7680, 576, 0), (2560, 1088, 0), (2176, 2560, 128),
        (576, 2560, 128), (2560, 5120, 128), (20688, 2560, 128), (2560, 640, 0)]


@needs_op
@pytest.mark.parametrize("n,k,group", EDGE, ids=[f"{n}x{k}g{g}" for n, k, g in EDGE])
@pytest.mark.parametrize("m", [1, 5, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 40, 47, 48,
                               49, 56, 63, 64])
def test_rows_bitwise(n, k, group, m):
    x, w, s, b = _case(n, k, m, group, pad=128 if k % 1024 == 0 else 0, seed=1)
    _check(x, w, s, b, group)


@needs_op
@pytest.mark.parametrize("n,k,group", [(2560, 5120, 128), (2560, 1088, 0), (2048, 4096, 128),
                                       (6272, 2560, 128), (1000, 3072, 128)])
@pytest.mark.parametrize("m", [9, 16, 33, 64])
def test_forced_splits_bitwise(n, k, group, m):
    x, w, s, b = _case(n, k, m, group, pad=128 if k % 1024 == 0 else 0, seed=2)
    nst = -(-k // 128)
    _check(x, w, s, b, group, splits=[sp for sp in (1, 2, 3, 4) if sp <= nst])


@needs_op
@pytest.mark.parametrize("n", [16, 40, 100, 129, 999, 1000])
@pytest.mark.parametrize("group,k", [(128, 2560), (0, 1088), (128, 128)])
@pytest.mark.parametrize("m", [9, 20, 64])
def test_ragged_n_bitwise(n, group, k, m):
    x, w, s, b = _case(n, k, m, group, seed=3)
    _check(x, w, s, b, group)


@needs_op
@pytest.mark.parametrize("m", [12, 16, 33])
@pytest.mark.parametrize("bias", [False, True])
def test_sliced_rows_strided_x_bias_bitwise(m, bias):
    """A row slice of a merged copy (the slice's first row 520 rows in, as
    Inkling 2's q / k / v projections slice their qkvr copy), weight rows
    padded off the 1 KiB cliff, and activations that are a column slice of a
    wider tensor (row stride 20,688, Raon-1-mini's RDA f_a)."""
    n, k = 1024, 2048
    x0, w, s, b = _case(n, k, m, 128, pad=128, bias=bias, seed=4, row_off=520)
    wide = torch.randn(m, 20688, device="cuda").bfloat16()
    wide[:, 4096 : 4096 + k] = x0
    x = wide[:, 4096 : 4096 + k]
    assert x.stride(0) == 20688
    _check(x, w, s, b, 128)
    out = _op()(x, w, s, b, 128, -1)
    assert _bits_equal(out, _op()(x.contiguous(), w, s, b, 128, -1))


@needs_op
def test_repeatable():
    x, w, s, b = _case(6272, 2560, 16, 128, seed=5)
    op = _op()
    first = op(x, w, s, b, 128, -1)
    for _ in range(3):
        assert _bits_equal(op(x, w, s, b, 128, -1), first)
