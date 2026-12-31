# SPDX-License-Identifier: GPL-3.0-only
"""strix::w8a16_skinny_gemm's v2 schedule (the gfx115x default): the same
sums as the wvSplitK kernel it replaces, bit for bit, at every launch config.

The op under test is the built-in one, or with STRIX_W8S_LIB=<side library
from bench/model/hot_hip_build.py --op w8a16_skinny_gemm> that library's
(an image whose _C.so predates v2). Its output is compared with
  - an fp32 dequantized reference (tolerance),
  - the wvSplitK kernel, bit for bit: the built-in op when testing a side
    library (an older image runs wvSplitK there), else the built-in op with
    CuCount bit 16 set (a build that keeps wvSplitK, STRIX_W8S_LEGACY=1),
  - itself under every bench config (rows per wave 1 / 2 / 4, workgroups per
    CU unit, wvSplitK for chunked calls), bit for bit. Configs go to the op under test only when it has
    the v2 kernel (a side library, or STRIX_W8S_BUILTIN_V2=1): an older op
    takes CuCount as its grid size.

Shapes cover K not a multiple of 512 (lanes past K), deep K with up to 8 rows
(v2 staging activation chunks per tile, 4 rows per wave), ragged weight rows, padded and sliced
row strides, all group sizes, fp16 and bf16, with and without bias.

    bench/container/run.sh python -m pytest tests/test_w8a16_skinny_v2.py -q
    STRIX_W8S_LIB=/work/profiles/hot-ab/hip/w8a16_skinny_gemm_<tag>.so \\
        bench/container/run.sh python -m pytest tests/test_w8a16_skinny_v2.py -q
"""

import json
import os
from pathlib import Path

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

_LIB = os.environ.get("STRIX_W8S_LIB", "")
_CFG_LEGACY = 1 << 16


def _op():
    if not _LIB:
        return torch.ops.strix.w8a16_skinny_gemm
    p = Path(_LIB).resolve()
    meta = json.loads(p.with_suffix(".so.json").read_text())
    torch.ops.load_library(str(p))
    return getattr(getattr(torch.ops, meta["namespace"]), meta["op"])


def _has_v2() -> bool:
    return bool(_LIB) or os.environ.get("STRIX_W8S_BUILTIN_V2") == "1"


def _cu() -> int:
    return torch.cuda.get_device_properties(0).multi_processor_count


def _base(w, x, s, bias, group):
    """The wvSplitK kernel's output, or None when no build at hand has it."""
    if _LIB:
        return torch.ops.strix.w8a16_skinny_gemm(w, x, s, bias, _cu(), group)
    try:
        return torch.ops.strix.w8a16_skinny_gemm(w, x, s, bias, _cu() | _CFG_LEGACY, group)
    except RuntimeError as e:  # STRIX_W8S_LEGACY=0 build
        if "leaves out" in str(e):
            return None
        raise


def _reference(x, w, s, group, bias):
    wf = w.float() - 128.0
    k = wf.size(1)
    sf = s.float()
    sf = sf.repeat_interleave(group, dim=1)[:, :k] if group else sf.reshape(-1, 1)
    out = x.float() @ (wf * sf).t()
    if bias is not None:
        out = out + bias.float()
    return out


def _case(n, k, m, group, dtype, *, pad=0, bias=False, seed=0):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    buf = torch.randint(0, 256, (n, k + pad), dtype=torch.uint8, device="cuda", generator=g)
    w = buf[:, :k]
    shape = (n, k // group) if group else (n,)
    s = (torch.rand(shape, device="cuda", generator=g) * 0.01 + 1e-4).to(dtype)
    x = torch.randn(m, k, device="cuda", generator=g).to(dtype)
    b = (torch.randn(n, device="cuda", generator=g) * 0.1).to(dtype) if bias else None
    return w, x, s, b


# (n, k): K % 512 != 0 (128, 576, 1088), the 2,560-wide decode shapes, the
# padded 1 KiB-multiple K, deep K (12,032 / 17,408: chunked at several rows),
# ragged n (1,000 = 8 x 125, 999 odd, 40).
SHAPES = [
    (5120, 128), (7680, 576), (2560, 1088), (576, 2560), (2176, 2560),
    (20688, 2560), (2560, 5120), (2560, 12032), (5120, 17408),
    (1000, 2560), (999, 1024), (40, 4096),
]


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("group", [0, 128])
def test_v2_matches_reference(n, k, m, group):
    if group and k % group:
        pytest.skip("K not a multiple of the group")
    op = _op()
    pad = 128 if k % 1024 == 0 else 0
    w, x, s, _ = _case(n, k, m, group, torch.bfloat16, pad=pad)
    out = op(w, x, s, None, _cu(), group)
    ref = _reference(x, w, s, group, None)
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=3e-2
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group", [0, 32, 64, 128])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("m", [1, 4, 7])
def test_v2_dtypes_groups_bias(dtype, group, bias, m):
    op = _op()
    n, k = 1288, 3072  # ragged for 4-row tiles of 8 waves; K % 1024 == 0
    w, x, s, b = _case(n, k, m, group, dtype, pad=128, bias=bias, seed=m)
    out = op(w, x, s, b, _cu(), group)
    ref = _reference(x, w, s, group, b)
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=3e-2
    )


# Chunk-staged activations (rows x K x 2 bytes over 64 KiB): Qwen3.8-27B INT8
# verify rows (K 5,120 / 6,144, the group-64 LM head) and its down_proj.
@pytest.mark.parametrize("n,k", [(1544, 5120), (1000, 6144), (777, 17408)])
@pytest.mark.parametrize("m", [2, 5, 7, 8])
@pytest.mark.parametrize("group", [0, 64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_v2_chunked(n, k, m, group, dtype):
    op = _op()
    w, x, s, b = _case(n, k, m, group, dtype, pad=128 if k % 1024 == 0 else 0,
                       bias=(m == 5), seed=n + m)
    out = op(w, x, s, b, _cu(), group)
    ref = _reference(x, w, s, group, b)
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=3e-2
    )


def _require_base(w, x, s, bias, group):
    base = _base(w, x, s, bias, group)
    if base is None:
        pytest.skip("built without STRIX_W8S_LEGACY (wvSplitK oracle omitted)")
    return base


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("group", [0, 128])
def test_v2_matches_wvsplitk_bitwise(n, k, m, group):
    if group and k % group:
        pytest.skip("K not a multiple of the group")
    op = _op()
    pad = 128 if k % 1024 == 0 else 0
    w, x, s, _ = _case(n, k, m, group, torch.bfloat16, pad=pad)
    base = _require_base(w, x, s, None, group)
    out = op(w, x, s, None, _cu(), group)
    assert torch.equal(out, base), "v2 differs from the wvSplitK kernel"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group", [0, 32, 64, 128])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("m", [1, 4, 7])
def test_v2_dtypes_groups_bias_wvsplitk_bitwise(dtype, group, bias, m):
    op = _op()
    n, k = 1288, 3072
    w, x, s, b = _case(n, k, m, group, dtype, pad=128, bias=bias, seed=m)
    base = _require_base(w, x, s, b, group)
    out = op(w, x, s, b, _cu(), group)
    assert torch.equal(out, base)


@pytest.mark.parametrize("n,k", [(1544, 5120), (1000, 6144), (777, 17408)])
@pytest.mark.parametrize("m", [2, 5, 7, 8])
@pytest.mark.parametrize("group", [0, 64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_v2_chunked_wvsplitk_bitwise(n, k, m, group, dtype):
    op = _op()
    w, x, s, b = _case(n, k, m, group, dtype, pad=128 if k % 1024 == 0 else 0,
                       bias=(m == 5), seed=n + m)
    base = _require_base(w, x, s, b, group)
    out = op(w, x, s, b, _cu(), group)
    assert torch.equal(out, base)


@pytest.mark.skipif(not _has_v2(), reason="op without the v2 kernel's configs")
@pytest.mark.parametrize("n,k", [(576, 2560), (2560, 1088), (5120, 17408), (999, 1024)])
@pytest.mark.parametrize("m", [1, 3, 8])
def test_v2_configs_bitwise(n, k, m):
    op = _op()
    group = 128 if k % 128 == 0 else 0
    w, x, s, _ = _case(n, k, m, group, torch.bfloat16, pad=128 if k % 1024 == 0 else 0)
    auto = op(w, x, s, None, _cu(), group)
    # rows per wave (bits 1-2) x workgroups per CU unit (bits 3-5), and bit 6:
    # wvSplitK for the calls v2 would stage in chunks
    for force in (0, 64):
        for yt in (0, 1, 2, 3):
            for occ in (0, 1, 3, 7):
                cfg = force | (yt << 1) | (occ << 3)
                got = op(w, x, s, None, _cu() | (cfg << 16), group)
                assert torch.equal(got, auto), f"cfg {cfg} differs"
    # The CU count only sizes the grid.
    assert torch.equal(op(w, x, s, None, 1, group), auto)
    assert torch.equal(op(w, x, s, None, 3 * _cu(), group), auto)


def test_v2_sliced_weight_rows():
    """A row slice of a padded buffer (inkling2's w_q[:n]) and a column-sliced
    activation made contiguous (dense_w8.skinny_rows)."""
    op = _op()
    w, x, s, _ = _case(3000, 2048, 6, 128, torch.bfloat16, pad=128)
    out = op(w[:1500], x, s[:1500], None, _cu(), 128)
    full = op(w, x, s, None, _cu(), 128)
    assert torch.equal(out, full[:, :1500])
    wide = torch.randn(6, 4096, device="cuda", dtype=torch.bfloat16)
    xs = wide[:, 1024:3072].contiguous()
    assert torch.equal(op(w, xs, s, None, _cu(), 128),
                       op(w, xs.clone(), s, None, _cu(), 128))


def test_v2_repeatable():
    op = _op()
    w, x, s, _ = _case(20688, 2560, 4, 128, torch.bfloat16)
    a = op(w, x, s, None, _cu(), 128)
    for _ in range(3):
        assert torch.equal(op(w, x, s, None, _cu(), 128), a)


def test_v2_rejects_more_than_8_rows():
    op = _op()
    w, x, s, _ = _case(128, 256, 9, 0, torch.bfloat16)
    with pytest.raises(RuntimeError, match="1-8 rows"):
        op(w, x, s, None, _cu(), 0)
