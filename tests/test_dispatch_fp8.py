# SPDX-License-Identifier: GPL-3.0-only
"""The FP8 linear in C++ (csrc/dispatch/linear_fp8.cpp: linear_fp8,
fp8_skinny_cfg, linear_fp8_choose, fp8_prep_block, fp8_prep_channel) against
the frozen Python it replaces (tests/legacy/fp8.py).

CPU, no GPU:

- Choice parity on meta tensors: the legacy `_apply_impl` runs through the
  recorder and says which kernel and cfg it calls; `linear_fp8_choose` and
  `fp8_skinny_cfg` must say the same over M (0..20, around every power of two
  up to 16384), every shape of the table and unlisted ones, block and channel
  scales, raw on and off. No environment variable is read by this family: the
  `raw` flag (STRIX_DISABLE=fp8_raw, fp16-unsafe models) reaches the op as an
  argument, so it is a grid axis here.
- Kernel call parity with real values: the kernels (fp8_skinny_gemm,
  fp8_wmma_gemm, fp8_wmma_gemm_raw, fp8_dequant) are replaced at the
  dispatcher by torch reference kernels that record their arguments; the
  legacy function and the C++ op run on the same inputs (bias on and off,
  contiguous and strided activations, padded weight rows) and must call the
  same kernels with the same arguments (shapes, strides, dtypes, offsets,
  bytes) and return the same bits, slicing branch included.
- The load-time prep: weight and scale bytes, shapes, strides, storage offset
  and the padded storage size equal the frozen class bodies', on CPU tensors
  and on meta tensors.
- The Meta kernel under FakeTensorMode with a symbolic M and under
  torch.compile(dynamic=True) (no recompile across M).
- A dispatcher override of fp8_skinny_cfg reaches the C++ caller.

The tests that run the HIP kernels are tests/test_dispatch_fp8_gpu.py.
"""

import itertools
import re
import sys
from pathlib import Path

import pytest
import torch
import torch._dynamo

import legacy
import strix  # noqa: F401  (loads _C.so)
from strix_vllm import fp8 as plugin
from test_meta_ops import Sym
from test_strix_api import Describe, SnapList, deterministic_empty, same_value  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model" / "hot_candidates"))
from _override import Override  # noqa: E402

OPS = torch.ops.strix
BF16, FP16, F32, FP8 = torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn
KERNELS = ["fp8_skinny_gemm", "fp8_wmma_gemm", "fp8_wmma_gemm_raw", "fp8_dequant"]
COMPOSITE = "CompositeExplicitAutograd"


def leg():
    return legacy.load("fp8")


# ------------------------------------------------------------------- the grid

M_GRID = sorted(
    {*range(21), 24, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 767,
     768, 769, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 8192, 16384}
)


def shapes():
    """(n, k, block): every key of the frozen table, with the other scale
    kind and swapped, plus unlisted shapes (odd N, K multiples of 64 only)."""
    keys = set(leg().SKINNY_TABLE)
    out = set(keys)
    for n, k, block in keys:
        out |= {(n, k, not block), (k, n, block), (n + 1, k, block), (n, k + 128, block)}
    out |= {(640, 2048, True), (640, 2048, False), (300, 2048, True), (128, 128, False),
            (1, 64, False), (4608, 6656, False), (1234, 4096, True)}
    return sorted(out)


def meta(shape, dtype):
    return torch.empty(shape, dtype=dtype, device="meta")


def scale_shape(n, k, block):
    return (-(-n // 128), k // 128) if block else (n,)


# --------------------------------------------------------------- table parity


def test_constants_match_legacy():
    L = leg()
    for name, c in (("MAX_SKINNY_ROWS", "FP8_MAX_SKINNY_ROWS"),
                    ("MAX_SKINNY_ROWS_RAW", "FP8_MAX_SKINNY_ROWS_RAW"),
                    ("DEQUANT_MIN_M", "FP8_DEQUANT_MIN_M"), ("SLICE_MIN_K", "FP8_SLICE_MIN_K"),
                    ("SLICE_ROWS", "FP8_SLICE_ROWS"), ("RAW_MAX_M", "FP8_RAW_MAX_M"),
                    ("_BLOCK", "FP8_BLOCK"), ("_CH_K", "FP8_CH_K"),
                    ("_WEIGHT_CLIFF_BYTES", "FP8_WEIGHT_CLIFF_BYTES"),
                    ("_STRIDE_PAD_BYTES", "FP8_STRIDE_PAD_BYTES")):
        assert getattr(strix._C, c) == getattr(L, name), name
    assert (plugin._BLOCK, plugin._CH_K) == (L._BLOCK, L._CH_K)


def test_the_table_left_python():
    assert not hasattr(plugin, "SKINNY_TABLE")


@pytest.mark.parametrize("k", [1024, 1000])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("sdtype", [torch.float32, torch.bfloat16])
def test_prep_schemas_declare_their_aliases(k, transposed, sdtype):
    """fp8_prep_block and fp8_prep_channel under SchemaCheckMode: the weight
    or scale they return as it came in must be declared in the schema. The
    weight is uint8 of the same bytes: SchemaCheckMode's mutation check has
    no fp8 kernel on CPU, and the ops look only at the layout."""
    from torch._subclasses.schema_check_mode import SchemaCheckMode

    n = 256
    w = torch.randint(0, 256, (n, k), dtype=torch.uint8)
    w = w.t().contiguous().t() if transposed else w
    with SchemaCheckMode():
        torch.ops.strix.fp8_prep_block(w, torch.rand(n // 128, -(-k // 128)).to(sdtype))
        torch.ops.strix.fp8_prep_channel(w, torch.rand(n).to(sdtype), n)
        torch.ops.strix.fp8_prep_channel(w, torch.rand(n, 1).to(sdtype), n)


def run_cfg(fn, m, n, k, block, raw):
    try:
        return ("ok", fn(m, n, k, block, raw))
    except IndexError:
        return ("IndexError", None)


@pytest.mark.parametrize("raw", [False, True])
def test_skinny_cfg_matches_legacy(raw):
    """fp8_skinny_cfg over the grid. Departures from frozen legacy:
    - raw=False (STRIX_DISABLE=fp8_raw, FP16_ACT_UNSAFE) gates the op, returning
      None for all shapes; linear_fp8 opens the gate itself for a bf16
      activation (skinny_gate), which the kernel stages and dots as bf16.
    - m <= 0 returns None cleanly instead of wrapping tuple[-1] or raising IndexError."""
    L = leg()
    for (n, k, block), m in itertools.product(shapes(), [-1, -2, *M_GRID]):
        if not raw or m <= 0:
            assert OPS.fp8_skinny_cfg(m, n, k, block, raw) is None, (m, n, k, block, raw)
            assert plugin.skinny_cfg(m, n, k, block, raw) is None
            continue
        want = run_cfg(L.skinny_cfg, m, n, k, block, raw)
        assert run_cfg(OPS.fp8_skinny_cfg, m, n, k, block, raw) == want, (m, n, k, block, raw)
        assert run_cfg(plugin.skinny_cfg, m, n, k, block, raw) == want
    for (n, k, block) in shapes():
        want_max = L.skinny_max_rows(n, k, block, raw) if raw else 0
        assert plugin.skinny_max_rows(n, k, block, raw) == want_max


def test_table_entries_are_the_frozen_ones():
    """Every table entry is read back one row at a time (raw: the table's own
    length, up to 16 rows)."""
    L = leg()
    for (n, k, block), cfgs in L.SKINNY_TABLE.items():
        got = tuple(c for c in (OPS.fp8_skinny_cfg(m, n, k, block, True) for m in range(1, 17))
                    if c is not None)
        assert got == tuple(cfgs[:16]), (n, k, block)
        assert OPS.fp8_skinny_cfg(len(cfgs) + 1, n, k, block, True) is None


# ------------------------------------------------------------- choice parity


def legacy_choice(m, n, k, block, raw):
    """(kernel, cfg, slices) the frozen _apply_impl calls, from the recorder."""
    L = leg()
    x = meta((m, k), BF16)
    w = meta((n, k), FP8)
    s = meta(scale_shape(n, k, block), F32)
    with legacy.recording() as rec:
        L._apply_impl(x, w, s, None, 40, raw)
    ops = rec.ops
    first = ops[0]
    if first == "fp8_skinny_gemm":
        assert ops == ["fp8_skinny_gemm"]
        return (first, rec.calls[0].args["cfg"], 0)
    if first == "fp8_dequant":
        assert set(ops[1:]) == {"F_linear"}
        return (first, 0, len(ops) - 1)
    assert ops == [first]
    return (first, 0, 0)


def new_choice(m, n, k, block, raw):
    kernel, cfg = OPS.linear_fp8_choose(m, n, k, block, raw)
    slices = 0
    if kernel == "fp8_dequant":
        slices = -(-m // 1024) if k >= 16384 and m > 1024 else 1
    return (kernel, cfg, slices)


@pytest.mark.parametrize("raw", [False, True])
def test_choose_matches_legacy_apply(raw):
    for (n, k, block), m in itertools.product(shapes(), M_GRID):
        if k % 128 or m == 0:
            continue
        if not raw:
            # Post-freeze update: legacy skipped the skinny kernel with raw=False
            # (it staged activations in fp16); fp8_skinny_gemm now stages and
            # dots bf16, so only fp8_wmma_gemm_raw - which converts to fp16
            # inside the op - stays behind raw. The raw=True answer is the
            # legacy-parity one checked below.
            got = new_choice(m, n, k, block, False)
            want = new_choice(m, n, k, block, True)
            if want[0] == "fp8_wmma_gemm_raw":
                assert got == ("fp8_wmma_gemm", 0, 0), (m, n, k, block, got)
            else:
                assert got == want, (m, n, k, block, got, want)
            continue
        want = legacy_choice(m, n, k, block, raw)
        assert new_choice(m, n, k, block, raw) == want, (m, n, k, block, raw)


def test_choose_rows_zero():
    """m = 0 never routes to fp8_skinny_gemm (linear_fp8 short-circuits empty rows)."""
    L = leg()
    for (n, k, block) in L.SKINNY_TABLE:
        assert OPS.linear_fp8_choose(0, n, k, block, True) == ("fp8_wmma_gemm_raw", 0)
        assert OPS.linear_fp8_choose(0, n, k, block, False) == ("fp8_wmma_gemm", 0)
    assert OPS.linear_fp8_choose(0, 640, 2048, True, True) == ("fp8_wmma_gemm_raw", 0)


def test_choose_names_and_cfg_of_the_other_kernels():
    # raw to 256 rows, the bf16 WMMA op above and for fp16-unsafe models,
    # dequantize + hipBLASLt from 768
    assert OPS.linear_fp8_choose(200, 640, 2048, True, True) == ("fp8_wmma_gemm_raw", 0)
    assert OPS.linear_fp8_choose(256, 640, 2048, True, True) == ("fp8_wmma_gemm_raw", 0)
    assert OPS.linear_fp8_choose(257, 640, 2048, True, True) == ("fp8_wmma_gemm", 0)
    assert OPS.linear_fp8_choose(200, 640, 2048, True, False) == ("fp8_wmma_gemm", 0)
    assert OPS.linear_fp8_choose(767, 640, 2048, True, True) == ("fp8_wmma_gemm", 0)
    assert OPS.linear_fp8_choose(768, 640, 2048, True, True) == ("fp8_dequant", 0)
    assert OPS.linear_fp8_choose(1, 2048, 4096, True, True) == ("fp8_wmma_gemm_raw", 0)


# -------------------------------------------- kernel calls and values on CPU


def dequant(w, s):
    n, k = w.shape
    wf = w.float()
    if s.dim() == 2:
        sf = s.float().repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    else:
        sf = s.float().reshape(-1, 1)
    return wf * sf


def gemm(w, x, s, dtype):
    return (x.float() @ dequant(w, s).t()).to(dtype)


# Reference kernels with the arithmetic of nothing in particular, but a
# deterministic function of every argument: a wrong argument changes the bits.
def ref_skinny(in_a, in_b, in_scale, in_bias, cu, cfg):
    out = gemm(in_a, in_b, in_scale, in_b.dtype)
    if in_bias is not None:
        out = (out.float() + in_bias.float()).to(out.dtype)
    return (out.float() * (1.0 + cu * 0.0 + 0.001 * (cfg % 5))).to(out.dtype)


def ref_wmma(w, x, s):
    return gemm(w, x, s, BF16)


def ref_dequant(w, s):
    return dequant(w, s).to(BF16)


REF = {
    "fp8_skinny_gemm": ref_skinny,
    "fp8_wmma_gemm": ref_wmma,
    "fp8_wmma_gemm_raw": ref_wmma,
    "fp8_dequant": ref_dequant,
}


class Kernels:
    """The four kernels replaced at the CPU key: reference arithmetic, every
    call recorded (names, arguments by schema name)."""

    def __init__(self, inputs):
        self.rec = legacy.recorder.Recorder()
        self.rec.calls = SnapList(Describe(inputs))
        self.ov = Override("strix", "CPU")
        for name in KERNELS:
            self.ov.replace(name, self._wrap(name))

    def _wrap(self, name):
        op = getattr(self.rec, name)

        def kernel(*args, **kwargs):
            bound = op.bind(args, kwargs)
            self.rec.calls.append(legacy.recorder.Call(name, bound))
            return REF[name](*bound.values())  # trailing defaults filled in

        return kernel

    def calls(self):
        return list(self.rec.calls)

    def close(self):
        self.ov.undo()


def make_inputs(m, n, k, block, bias, x_kind, pad, seed=0):
    g = torch.Generator().manual_seed(seed)
    w_full = torch.randn(n, k, generator=g).clamp(-8, 8).to(FP8)
    if pad:
        buf = torch.empty(n, k + 128, dtype=FP8)
        buf.view(torch.uint8).fill_(0x38)
        buf[:, :k] = w_full
        w = buf[:, :k]
    else:
        w = w_full
    s = torch.rand(scale_shape(n, k, block), generator=g) * 0.02 + 0.005
    if x_kind == "contig":
        x = torch.randn(m, k, generator=g).to(BF16)
    elif x_kind == "slice":  # a column slice of a wider activation
        x = torch.randn(m, k + 64, generator=g).to(BF16)[:, 32 : 32 + k]
    elif x_kind == "offset":  # a view at a misaligned storage offset
        x = torch.randn(m * k + 3, generator=g).to(BF16)[3:].view(m, k)
    elif x_kind == "fp16":
        x = torch.randn(m, k, generator=g).to(FP16)
    else:
        raise ValueError(x_kind)
    b = (torch.randn(n, generator=g) * 0.1).to(BF16) if bias else None
    return x, w, s, b


def run_both(m, n, k, block, raw, bias, x_kind, pad):
    x, w, s, b = make_inputs(m, n, k, block, bias, x_kind, pad)
    inputs = (x, w, s, b)
    out = {}
    for who in ("legacy", "new"):
        ker = Kernels(inputs)
        try:
            if who == "legacy":
                out[who] = leg()._apply_impl(x, w, s, b, 40, raw)
            else:
                out[who] = OPS.linear_fp8(x, w, s, b, 40, raw)
        finally:
            ker.close()
        out[who + "_calls"] = ker.calls()
    return out


def check_case(m, n, k, block, raw, bias, x_kind, pad):
    if m == 0:
        x, w, s, b = make_inputs(0, n, k, block, bias, x_kind, pad)
        ker = Kernels((x, w, s, b))
        try:
            out = OPS.linear_fp8(x, w, s, b, 40, raw)
        finally:
            ker.close()
        assert out.shape == (0, n) and out.dtype == x.dtype and ker.calls() == []
        return
    if not raw and m < 768:
        # C1 fix, since kept for the fp16-activation tile only: with raw=False
        # (STRIX_DISABLE=fp8_raw / FP16_ACT_UNSAFE) fp8_wmma_gemm_raw never runs.
        # Post-freeze update: a bf16 activation keeps fp8_skinny_gemm (its LDS
        # staging and its dot2 are bf16 now), where legacy fell back to
        # fp8_wmma_gemm; an fp16 activation still takes fp8_wmma_gemm.
        x, w, s, b = make_inputs(m, n, k, block, bias, x_kind, pad)
        ker = Kernels((x, w, s, b))
        try:
            out = OPS.linear_fp8(x, w, s, b, 40, False)
        finally:
            ker.close()
        calls = [c[0] for c in ker.calls()]
        assert "fp8_wmma_gemm_raw" not in calls
        # A bf16 activation keeps the skinny kernel on the shapes that have one,
        # as linear_fp8_choose reports for the same sizes; an fp16 activation
        # (and every other shape) takes the bf16-staging WMMA tile.
        kernel, cfg = OPS.linear_fp8_choose(m, n, k, block, False)
        if x.dtype != BF16 or kernel != "fp8_skinny_gemm":
            kernel = "fp8_wmma_gemm"
        assert calls == [kernel], (calls, kernel)
        if kernel == "fp8_skinny_gemm":
            want = ref_skinny(w, x, s, b, 40, cfg)
        else:
            want = gemm(w, x, s, BF16)
            if b is not None:
                want = want + b
        assert out.shape == (m, n) and torch.equal(out, want)
        return
    got = run_both(m, n, k, block, raw, bias, x_kind, pad)
    case = (m, n, k, block, raw, bias, x_kind, pad)
    assert got["new_calls"] == got["legacy_calls"], case
    a, b = got["legacy"], got["new"]
    assert (a.shape, a.stride(), a.dtype) == (b.shape, b.stride(), b.dtype), case
    assert torch.equal(a, b), case


# route-covering rows per shape: skinny, WMMA raw / bf16, dequantize, sliced
ROWS = [0, 1, 2, 5, 6, 8, 12, 16, 17, 255, 256, 257, 767, 768, 1025, 2050]


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_unlisted_shape_calls_and_values(raw, block, bias):
    for m in ROWS:
        check_case(m, 64, 1024, block, raw, bias, "contig", pad=True)
        check_case(m, 200, 512, block, raw, bias, "contig", pad=False)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("x_kind", ["slice", "offset", "fp16"])
def test_strided_activations(raw, x_kind):
    # (fp16 activations never reach the dequantize path: hipBLASLt would
    # refuse a half x with a bf16 weight, in the legacy code as in the new)
    for m in (1, 5, 6, 40, 300) + (() if x_kind == "fp16" else (800,)):
        check_case(m, 96, 640, True, raw, True, x_kind, pad=False)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_sliced_hipblaslt_branch(raw, bias):
    """K >= 16384 and M > 1024: the hipBLASLt GEMM in 1024-row slices, the last
    slice partial."""
    for m in (1024, 1025, 2047, 2050):
        check_case(m, 24, 16384, True, raw, bias, "contig", pad=True)
        check_case(m, 24, 16384, False, raw, bias, "slice", pad=False)


@pytest.mark.parametrize("n,k,block", [(2048, 4096, True), (9216, 2048, True),
                                         (5376, 16384, False)])
def test_listed_shape_calls_and_values(n, k, block):
    for m in (1, 3, 5, 6, 7, 16, 300, 800):
        for raw in (False, True):
            check_case(m, n, k, block, raw, m % 2 == 1, "contig", pad=True)


# ------------------------------------------------------ overrides reach C++


def test_override_of_the_policy_reaches_the_cpp_caller():
    """The C++ op and the choose op call fp8_skinny_cfg through the dispatcher:
    a hot-A/B candidate overriding it changes both."""
    n, k, m = 640, 2048, 3
    assert OPS.linear_fp8_choose(m, n, k, True, True) == ("fp8_skinny_gemm", -1)
    seen = []
    ov = Override("strix", COMPOSITE)
    ov.replace("fp8_skinny_cfg", lambda *a: seen.append(a) or None)
    try:
        assert OPS.linear_fp8_choose(m, n, k, True, True) == ("fp8_wmma_gemm_raw", 0)
        x, w, s, b = make_inputs(m, n, k, True, False, "contig", False)
        ker = Kernels((x, w, s, b))
        try:
            OPS.linear_fp8(x, w, s, None, 40, True)
        finally:
            ker.close()
        assert [c[0] for c in ker.calls()] == ["fp8_wmma_gemm_raw"]
        assert seen[-1] == (m, n, k, True, True)
    finally:
        ov.undo()
    assert OPS.linear_fp8_choose(m, n, k, True, True) == ("fp8_skinny_gemm", -1)


def test_override_of_a_kernel_reaches_the_cpp_caller():
    x, w, s, _ = make_inputs(4, 64, 1024, True, False, "contig", False)
    marker = torch.full((4, 64), 7.0, dtype=BF16)
    ov = Override("strix", "CPU")
    ov.replace("fp8_skinny_gemm", lambda *a: marker)
    try:
        assert OPS.linear_fp8(x, w, s, None, 40, True) is marker or torch.equal(
            OPS.linear_fp8(x, w, s, None, 40, True), marker)
    finally:
        ov.undo()


# ----------------------------------------------------------- the load-time prep

# The class bodies of tests/legacy/fp8.py, copied here because the classes
# are built inside register() from vLLM's base classes. test_prep_snippets_are_legacy
# checks every line against the frozen file.
BLOCK_PREP_LINES = [
    "n, k = w.shape",
    "w = w.contiguous()",
    "if k % _WEIGHT_CLIFF_BYTES == 0:",
    "buf = torch.empty(",
    "(n, k + _STRIDE_PAD_BYTES), dtype=w.dtype, device=w.device",
    "buf[:, :k].copy_(w)",
    "w = buf[:, :k]",
    "bs = bs.float().contiguous()",
]
CHANNEL_PREP_LINES = [
    "square = w.size(0) == w.size(1) == self.config.weight_shape[0]",
    "if w.size(0) != self.config.weight_shape[0] or (square and w.stride(0) == 1):",
    "w = w.t()",
    "n, k = w.shape",
    "buf_k = k + _STRIDE_PAD_BYTES if k % _WEIGHT_CLIFF_BYTES == 0 else k",
    "buf = torch.empty((n, buf_k), dtype=w.dtype, device=w.device)",
    "buf[:, :k].copy_(w)",
    "s = s.float().reshape(-1).contiguous()",
    "if s.numel() != n:",
    'raise RuntimeError(f"per-channel scale has {s.numel()} values for N={n}")',
]


def test_prep_snippets_are_legacy():
    text = (Path(legacy.__file__).parent / "fp8.py").read_text()
    stripped = {line.strip() for line in text.splitlines()}
    for line in BLOCK_PREP_LINES + CHANNEL_PREP_LINES:
        assert line in stripped, line


def legacy_prep_block(w, bs):
    _WEIGHT_CLIFF_BYTES, _STRIDE_PAD_BYTES = 1024, 128
    n, k = w.shape
    w = w.contiguous()
    if k % _WEIGHT_CLIFF_BYTES == 0:
        buf = torch.empty((n, k + _STRIDE_PAD_BYTES), dtype=w.dtype, device=w.device)
        buf[:, :k].copy_(w)
        w = buf[:, :k]
    bs = bs.float().contiguous()
    return w, bs


def legacy_prep_channel(w, s, weight_shape0):
    _WEIGHT_CLIFF_BYTES, _STRIDE_PAD_BYTES = 1024, 128
    square = w.size(0) == w.size(1) == weight_shape0
    if w.size(0) != weight_shape0 or (square and w.stride(0) == 1):
        w = w.t()
    n, k = w.shape
    buf_k = k + _STRIDE_PAD_BYTES if k % _WEIGHT_CLIFF_BYTES == 0 else k
    buf = torch.empty((n, buf_k), dtype=w.dtype, device=w.device)
    buf[:, :k].copy_(w)
    w = buf[:, :k]
    s = s.float().reshape(-1).contiguous()
    if s.numel() != n:
        raise RuntimeError(f"per-channel scale has {s.numel()} values for N={n}")
    return w, s


def layout(t):
    """Everything the kernels can see of a tensor but its bytes."""
    return (tuple(t.shape), tuple(t.stride()), t.dtype, t.storage_offset(),
            t.untyped_storage().nbytes(), t.device.type, t.is_contiguous())


def raw_bytes(t):
    """The whole storage as bytes, padding included (CPU tensors)."""
    return bytes(t.untyped_storage())


def same_tensor(a, b):
    assert layout(a) == layout(b), (layout(a), layout(b))
    if a.device.type != "meta":
        assert raw_bytes(a) == raw_bytes(b)


def fp8_weight(n, k, device, kind="contig", seed=0):
    g = torch.Generator().manual_seed(seed)
    if device == "meta":
        base = meta((k, n) if kind == "t" else (n, k + 64 if kind == "slice" else k), FP8)
    else:
        raw = torch.randint(0, 127, (k, n) if kind == "t" else (n, k + 64 if kind == "slice" else k),
                            generator=g, dtype=torch.uint8)
        base = raw.view(FP8)
    if kind == "t":
        return base.t()
    if kind == "slice":
        return base[:, 16 : 16 + k]
    return base


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("kind", ["contig", "slice", "t"])
@pytest.mark.parametrize("n,k", [(300, 1024), (256, 2048), (256, 2176), (130, 384), (128, 4096)])
@pytest.mark.parametrize("scale_dtype", [F32, BF16])
def test_prep_block_matches_legacy(device, kind, n, k, scale_dtype):
    w = fp8_weight(n, k, device, kind)
    sshape = (-(-n // 128), k // 128)
    bs = (meta(sshape, scale_dtype) if device == "meta"
          else (torch.rand(sshape) + 0.5).to(scale_dtype))
    want_w, want_s = legacy_prep_block(w, bs)
    got_w, got_s = OPS.fp8_prep_block(w, bs)
    same_tensor(got_w, want_w)
    same_tensor(got_s, want_s)
    # an unpadded, contiguous weight comes back as itself
    if k % 1024 and kind == "contig":
        assert got_w.data_ptr() == w.data_ptr() or device == "meta"


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("n,k", [(256, 256), (512, 256), (256, 512), (300, 1024), (128, 2048),
                                 (2048, 2048), (1024, 1024)])
@pytest.mark.parametrize("handed", ["t", "plain", "t-slice"])
@pytest.mark.parametrize("scale_shape_kind", ["col", "flat"])
def test_prep_channel_matches_legacy(device, n, k, handed, scale_shape_kind):
    """The channel helper hands (N, K) storage over as its (K, N) view; a
    square weight is told by its first stride."""
    if handed == "plain":
        w = fp8_weight(n, k, device, "contig")
    elif handed == "t":
        w = fp8_weight(n, k, device, "t")
    else:
        w = fp8_weight(n, k, device, "slice")
    sshape = (n, 1) if scale_shape_kind == "col" else (n,)
    s = meta(sshape, F32) if device == "meta" else torch.rand(sshape) + 0.5
    try:
        want_w, want_s = legacy_prep_channel(w, s, n)
    except (RuntimeError, ValueError) as e:
        with pytest.raises(type(e)):
            OPS.fp8_prep_channel(w, s, n)
        return
    got_w, got_s = OPS.fp8_prep_channel(w, s, n)
    same_tensor(got_w, want_w)
    same_tensor(got_s, want_s)


def test_prep_channel_scale_mismatch_message():
    w = fp8_weight(128, 256, "cpu", "contig")
    s = torch.rand(100)
    with pytest.raises(RuntimeError) as legacy_err:
        legacy_prep_channel(w, s, 128)
    with pytest.raises(RuntimeError, match=re.escape(str(legacy_err.value))):
        OPS.fp8_prep_channel(w, s, 128)


def test_prep_block_values_survive():
    w = fp8_weight(256, 1024, "cpu", "contig")
    bs = torch.rand(2, 8)
    got_w, got_s = OPS.fp8_prep_block(w, bs)
    assert got_w.stride() == (1024 + 128, 1)
    assert torch.equal(got_w.view(torch.uint8), w.view(torch.uint8))
    assert got_s.dtype == F32 and torch.equal(got_s, bs)


# -------------------------------------------------- Meta kernel and torch.compile


def test_meta_kernel_symbolic_m():
    sym = Sym()
    n, k = 640, 2048
    for raw, dtype in itertools.product((False, True), (BF16, FP16)):
        before = sym.state()
        x = sym.T((sym.m, k), dtype)
        out = OPS.linear_fp8(x, sym.T((n, k), FP8), sym.T((n // 128, k // 128), F32), None, 40,
                             raw)
        assert isinstance(out.shape[0], torch.SymInt) and out.shape[0] is x.shape[0] or (
            str(out.shape[0]) == str(x.shape[0]))
        assert out.shape[1] == n and out.stride()[1] == 1 and out.dtype == dtype
        assert sym.state() == before, "the Meta kernel added a guard"
        # with bias
        out = OPS.linear_fp8(x, sym.T((n, k), FP8), sym.T((n,), F32), sym.T((n,), dtype), 40, raw)
        assert sym.state() == before and out.dtype == dtype


def test_meta_kernel_concrete_matches_legacy_fake():
    L = leg()
    for m in (1, 5, 300, 4096):
        x = meta((m, 1024), BF16)
        w = meta((256, 1024), FP8)
        s = meta((2, 8), F32)
        got = OPS.linear_fp8(x, w, s, None, 40, True)
        want = L._apply_fake(x, w, s, None, 40, True)
        assert (got.shape, got.stride(), got.dtype, got.device) == (
            want.shape, want.stride(), want.dtype, want.device)


def test_compile_dynamic_no_recompile():
    n, k = 896, 2048  # 7 scale rows: no duck-sized equality with M

    def f(x, w, s):
        return OPS.linear_fp8(x, w, s, None, 40, True) + 1

    def make(m):
        return meta((m, k), BF16), meta((n, k), FP8), meta((n // 128, k // 128), F32)

    torch._dynamo.reset()
    compiled = torch.compile(f, backend="aot_eager", dynamic=True, fullgraph=True)
    out = compiled(*make(5))
    assert out.shape == (5, n)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (9, 33, 1024):
            assert compiled(*make(m)).shape == (m, n)
    torch._dynamo.reset()


# ---------------------------------------------------- the schemas and the module


def test_schemas():
    sch = {op: getattr(OPS, op).default._schema for op in
           ("linear_fp8", "fp8_skinny_cfg", "linear_fp8_choose", "fp8_prep_block",
            "fp8_prep_channel")}
    assert [a.name for a in sch["linear_fp8"].arguments] == [
        "x_2d", "w", "block_scale", "bias", "cu_count", "raw"]
    assert [a.name for a in sch["fp8_skinny_cfg"].arguments] == ["m", "n", "k", "block", "raw"]
    assert [a.name for a in sch["fp8_prep_channel"].arguments] == ["w", "s", "n"]


def test_the_module_keeps_its_names():
    for name in ("_apply_impl", "skinny_cfg", "skinny_max_rows", "register", "_RAW"):
        assert hasattr(plugin, name), name
    assert plugin._RAW == [True]
