# SPDX-License-Identifier: GPL-3.0-only
"""The shared MoE layer in C++ (csrc/dispatch/moe_common.{h,cpp}) against the
frozen Python it replaces (tests/legacy/moe.py).

CPU: every tile policy, the floor, the environment snapshot and
STRIX_MOE_W4A8_BLOCK over a generated grid; the pads bit for bit (values,
strides, storage offset, storage size and bytes); the decode routes' kernel
table checks and layout check; moe_decode_pair's kernel calls against
`_run_decode`'s, with moe_decode replaced at the dispatcher by the recorder
of tests/test_strix_api.py; dispatcher overrides of the policy ops reaching
Python and C++ callers. The `gpu` tests at the end run the real kernels and
compare outputs bit for bit (they need a gfx1151).
"""

import itertools
import os
import sys
import types
from pathlib import Path

import pytest
import torch

import legacy
import strix
from strix_vllm import moe
from test_strix_api import SnapList, Describe, deterministic_empty  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model" / "hot_candidates"))
from _override import Override  # noqa: E402

OPS = torch.ops.strix
COMPOSITE = "CompositeExplicitAutograd"
ENV_VARS = (
    "STRIX_MOE_BM64_ROWS",
    "STRIX_MOE_W4A8_MIN_TOKENS",
    "STRIX_MOE_W4_DECODE_MAX_TOKENS",
    "STRIX_MOE_W8A8_DECODE_MAX_TOKENS",
    "STRIX_MOE_W8A8_PREFILL_MIN_TOKENS",
    "STRIX_MOE_FP8_DECODE_MAX_TOKENS",
)
SNAPSHOT = (
    "_BM64_ROWS",
    "_W4A8_MIN_TOKENS",
    "_W4_DECODE_MAX_TOKENS",
    "_W8A8_DECODE_MAX_TOKENS",
    "_W8A8_PREFILL_MIN_TOKENS",
    "_FP8_DECODE_MAX_TOKENS",
)

needs_gpu = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


@pytest.fixture
def clean_env(monkeypatch):
    """No STRIX_MOE_* / STRIX_DISABLE set; afterwards the C++ snapshot and the
    legacy copy are read again from the restored environment."""
    for v in (*ENV_VARS, "STRIX_MOE_W4A8_BLOCK", "STRIX_DISABLE"):
        monkeypatch.delenv(v, raising=False)
    yield monkeypatch
    monkeypatch.undo()
    OPS.moe_init()
    legacy.load("moe", fresh=True)


def leg():
    return legacy.load("moe")


# Deliberate departures from the frozen copy (which stays as taken):
# moe_w4a16_decode takes up to 128 tokens (a2e4f80, MTP / DFlash verify
# batches) where the copy stopped at 16, so its token cap is
# min(128, int(STRIX_MOE_W4_DECODE_MAX_TOKENS or 128)), and the kernel table
# has a row per model shape: 1-16 tokens at the Flash-Next ones (as before),
# 1-128 at the Qwen4-35B-A3B ones (w13 K = 2048, w2 K = 512). The frozen table
# has only the Flash-Next rows; a Qwen4 row is its Flash-Next row at another K.
W4_DECODE_KERNEL_MAX = 128
W4_DECODE_Q4_K = {2048: 2560, 512: 640}  # Qwen4-35B-A3B K -> Flash-Next K


def snapshot_of(L):
    """The copy's environment snapshot with the live w4 decode cap and w8a8 prefill min."""
    vals = [getattr(L, name) for name in SNAPSHOT]
    raw = os.environ.get("STRIX_MOE_W4_DECODE_MAX_TOKENS")
    vals[SNAPSHOT.index("_W4_DECODE_MAX_TOKENS")] = min(W4_DECODE_KERNEL_MAX,
                                                        int(raw or W4_DECODE_KERNEL_MAX))
    vals[SNAPSHOT.index("_W8A8_PREFILL_MIN_TOKENS")] = int(
        os.environ.get("STRIX_MOE_W8A8_PREFILL_MIN_TOKENS", "128")
    )
    return vals


def w4_geometry_want(L, silu, group, act, t, n, k):
    """The copy's moe_w4a16_decode table answer, with Qwen4, Gemma-4, and Flash-Next."""
    if group == 32 and act == "gelu_tanh":
        return t == 1 and n >= 128 and n % 128 == 0 and (
            (k == 2816 and silu) or (k == 704 and not silu)
        )
    if group == 32 and act == "silu" and k == 1536 and not silu:
        return 1 <= t <= 48 and n >= 128 and n % 128 == 0
    if k in W4_DECODE_Q4_K:
        k = W4_DECODE_Q4_K[k]
        if group in (16, 32, 64):
            group = 128
        if 16 < t <= W4_DECODE_KERNEL_MAX:
            t = 16
    elif k in (2560, 640):
        if group in (32, 64):
            group = 128
            if 16 < t <= 64:
                t = 16
        elif 16 < t <= 48:
            t = 16
    return L._w4_decode_geometry(silu, group, act, t, n, k)


# ------------------------------------------------------------------- the grid

TOKENS = sorted(
    {-1, *range(21), 24, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512,
     767, 768, 769, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097, 8192, 16384,
     1 << 40}
)
TOP_K = [0, 1, 2, 4, 6, 8, 10]
EXPERTS = [-1, 0, 1, 32, 64, 128, 256, 512]


def shapes():
    """Every (n, k) key of the frozen tables, swapped, plus or minus a little,
    and unlisted shapes."""
    L = leg()
    keys = set(L._FP8_RAW_BLOCKS) | set(L._WNA16_BLOCKS) | set(L._MIN_ROWS)
    out = {(0, 0), (1024, 2048), (2048, 512), (1234, 5678), (640, 2560)}
    for n, k in keys:
        out |= {(n, k), (k, n), (n + 1, k), (n, k - 1)}
    return sorted(out)


def test_snapshot_defaults_match_legacy(clean_env):
    L = legacy.load("moe", fresh=True)
    want = snapshot_of(L)
    assert OPS.moe_init() == want
    # what strix_vllm.moe read at import (clean in the test image)
    assert [getattr(moe, name) for name in SNAPSHOT] == want
    assert moe.ROW_PAD == L.ROW_PAD and moe.FP8_ROW_PAD == L.FP8_ROW_PAD
    assert moe._W8A8_TILES == L._W8A8_TILES


def test_strix_and_fp8_blocks():
    L = leg()
    for t in TOKENS:
        assert tuple(OPS.moe_strix_blocks(t)) == L.strix_blocks(t), t
        assert tuple(OPS.moe_fp8_blocks(t)) == L.fp8_blocks(t), t
        assert tuple(OPS.moe_fp8_raw_blocks(t)) == L.fp8_raw_blocks(t), t
        assert moe.strix_blocks(t) == L.strix_blocks(t)
        assert moe.fp8_blocks(t) == L.fp8_blocks(t)


def test_rows_and_bf16_blocks(clean_env):
    L = legacy.load("moe", fresh=True)
    OPS.moe_init()
    for t, top_k, e in itertools.product(TOKENS, TOP_K, EXPERTS):
        want = L.rows_blocks(t, top_k, e)
        assert tuple(OPS.moe_rows_blocks(t, top_k, e)) == want, (t, top_k, e)
        assert tuple(OPS.moe_bf16_blocks(t, top_k, e)) == L.bf16_blocks(t, top_k, e)
    assert moe.rows_blocks(2048, 8, 256) == L.rows_blocks(2048, 8, 256) == (64, 128)
    assert moe.bf16_blocks(2048, 8, 256) == (128, 128)


@pytest.mark.parametrize("bm64", ["0", "1", "32", "63", "128", "-5", " 96 ", "1_0"])
def test_rows_blocks_follow_bm64_rows(clean_env, bm64):
    clean_env.setenv("STRIX_MOE_BM64_ROWS", bm64)
    L = legacy.load("moe", fresh=True)
    assert OPS.moe_init()[0] == L._BM64_ROWS
    for t, top_k, e in itertools.product(TOKENS, TOP_K, EXPERTS):
        assert tuple(OPS.moe_rows_blocks(t, top_k, e)) == L.rows_blocks(t, top_k, e)


def fp8_raw_blocks_want(L, t, n, k):
    """Frozen legacy fp8_raw_blocks plus the deliberate Qwen3.6/Qwen4-35B-A3B
    128x128 tile at t >= 4096 for (1024, 2048) and (2048, 512)."""
    if (n, k) in ((1024, 2048), (2048, 512)) and t >= 4096:
        return (128, 128)
    return L.fp8_raw_blocks(t, n, k)


def wna16_blocks_want(L, t, n, k):
    """Frozen legacy wna16_blocks plus the Gemma-4-26B-A4B and Flash-Next g=32 V2 tiles."""
    if (n, k) == (1280, 2560):
        if t <= 256:
            return (64, 64)
        if t <= 2048:
            return (64, 128)
        return (128, 128)
    if (n, k) == (1408, 2816):
        if t <= 256:
            return (64, 64)
        if t <= 512:
            return (64, 128)
        return (128, 128)
    return L.wna16_blocks(t, n, k)


def test_fp8_raw_and_wna16_blocks():
    L = leg()
    for t, (n, k) in itertools.product(TOKENS, shapes()):
        assert tuple(OPS.moe_fp8_raw_blocks(t, n, k)) == fp8_raw_blocks_want(L, t, n, k), (t, n, k)
        assert tuple(OPS.moe_wna16_blocks(t, n, k)) == wna16_blocks_want(L, t, n, k), (t, n, k)
    assert moe.fp8_raw_blocks(4096, 1408, 2816) == (128, 128)
    assert moe.fp8_raw_blocks(4096, 1024, 2048) == (128, 128)
    assert moe.fp8_raw_blocks(4096, 2048, 512) == (128, 128)
    assert moe.wna16_blocks(100, 1280, 2560) == (64, 64)
    assert moe.wna16_blocks(2048, 1280, 2560) == (64, 128)
    assert moe.wna16_blocks(4096, 1280, 2560) == (128, 128)
    assert moe.wna16_blocks(4, 1408, 2816) == (64, 64)
    assert moe.wna16_blocks(512, 1408, 2816) == (64, 128)
    assert moe.wna16_blocks(1024, 1408, 2816) == (128, 128)


def test_min_rows_ok():
    L = leg()
    rows = set(TOKENS)
    for floor in L._MIN_ROWS.values():
        rows |= {floor - 1, floor, floor + 1}
    for r, (n, k) in itertools.product(sorted(rows), shapes()):
        assert OPS.moe_min_rows_ok(r, n, k) is L.strix_moe_ok(r, n, k), (r, n, k)
    assert moe.strix_moe_ok is OPS.moe_min_rows_ok


@pytest.mark.parametrize(
    "spec",
    [None, "", "64x256", "64x128", "128x128", "64X128", " 64 x 128 ", "+64x1_28", "32x64",
     "128x64", "64", "64x128x1", "axb", "64x", "x", " ", "64x128 junk"],
)
def test_w4a8_blocks_env(clean_env, spec):
    if spec is not None:
        clean_env.setenv("STRIX_MOE_W4A8_BLOCK", spec)
    try:
        want = leg().w4a8_blocks()
    except ValueError:
        with pytest.raises(ValueError):
            OPS.moe_w4a8_blocks()
        return
    assert tuple(OPS.moe_w4a8_blocks()) == want
    assert moe.w4a8_blocks() == want


ENV_VALUES = [None, "", "0", "1", "7", "8", "16", "17", "64", "1024", "-3", " 12 ", "1_000",
              "+5", "junk", "1.5", "0x10", "99999999999"]


@pytest.mark.parametrize("var", ENV_VARS)
@pytest.mark.parametrize("value", ENV_VALUES)
def test_env_snapshot(clean_env, var, value):
    if value is not None:
        clean_env.setenv(var, value)
    try:
        L = legacy.load("moe", fresh=True)
    except ValueError:
        with pytest.raises(ValueError, match=var):
            OPS.moe_init()
        return
    assert OPS.moe_init() == snapshot_of(L)
    # dispatch_init("moe") re-reads the same group
    assert OPS.dispatch_init("moe") == len(ENV_VARS)


def test_snapshot_is_read_at_init_only(clean_env):
    OPS.moe_init()
    clean_env.setenv("STRIX_MOE_BM64_ROWS", "0")
    assert tuple(OPS.moe_rows_blocks(2048, 8, 256)) == (64, 128)  # still 64
    OPS.moe_init()
    assert tuple(OPS.moe_rows_blocks(2048, 8, 256)) == (128, 128)


# ----------------------------------------------------------------------- pads


def storage(t):
    """Everything about a tensor that a pad decides, bytes of the whole storage
    included (the pad columns come from torch.empty, filled by the
    deterministic fixture)."""
    s = t.untyped_storage()
    raw = torch.empty(0, dtype=torch.uint8, device=t.device).set_(s)
    return (tuple(t.shape), tuple(t.stride()), t.storage_offset(), t.dtype, t.device.type,
            s.nbytes(), raw.cpu().numpy().tobytes())


def pad_inputs():
    torch.manual_seed(0)

    def fp8(*shape):
        return (torch.randn(*shape) * 40).clamp(-448, 448).to(torch.float8_e4m3fn)

    def i8(*shape):
        return torch.randint(-128, 128, shape, dtype=torch.int8)

    out = []
    for make in (fp8, i8):
        out += [
            make(2, 3, 512),
            make(2, 3, 1024),
            make(1, 4, 2048),
            make(2, 3, 704),  # K % 512 != 0: unchanged
            make(3, 512),  # 2-D: unchanged
            make(2, 3, 1024)[:, :, :512],  # rows not packed: unchanged
            make(2, 3, 1024)[:, 1:, :],  # offset view, packed rows
            make(0, 3, 512),
            make(2, 3, 512).transpose(0, 1),
        ]
    out += [torch.randn(2, 3, 512).to(torch.bfloat16), torch.randn(2, 3, 512)]
    return out


def same_view(a, w):
    """a is a view of w with w's layout, not w itself: what an op below
    autograd hands back where the legacy code returned its input."""
    return (a is not w and a.shape == w.shape and a.stride() == w.stride()
            and a.storage_offset() == w.storage_offset()
            and a.untyped_storage().nbytes() == w.untyped_storage().nbytes()
            and (a.device.type == "meta" or a.data_ptr() == w.data_ptr()))


@pytest.mark.parametrize("which", ["_pad_fp8_rows", "_pad_int8_rows"])
def test_fp8_int8_pads_bit_identical(which):
    op = OPS.moe_pad_fp8_rows if which == "_pad_fp8_rows" else OPS.moe_pad_int8_rows
    for w in pad_inputs():
        want = getattr(leg(), which)(w)
        got = op(w)
        assert same_view(got, w) == (want is w), (which, w.shape, w.dtype)
        assert storage(got) == storage(want), (which, w.shape, w.dtype)
    assert not hasattr(moe, which)


@pytest.mark.parametrize("op", ["moe_pad_rows", "moe_pad_fp8_rows", "moe_pad_int8_rows"])
def test_pad_schemas_declare_their_aliases(op):
    """The pads under SchemaCheckMode: returning w itself (no pad needed)
    must be declared in the schema, as for aten::contiguous. int8 inputs
    only (moe_pad_fp8_rows returns them as they are): SchemaCheckMode's
    mutation check has no fp8 kernel on CPU."""
    from torch._subclasses.schema_check_mode import SchemaCheckMode

    for w in (w for w in pad_inputs() if w.dtype == torch.int8):
        with SchemaCheckMode():
            getattr(OPS, op)(w)


def _layer(shape, dtype, seed):
    torch.manual_seed(seed)
    m = torch.nn.Module()
    p = torch.nn.Parameter(torch.randn(*shape).to(dtype), requires_grad=False)
    p.weight_loader = "loader"  # attributes vLLM hangs on the parameter
    p.tag = seed
    m.register_parameter("w13_weight", p)
    return m


@pytest.mark.parametrize("shape", [(2, 8, 64), (3, 16, 2048), (4, 5), (7,), (0, 4, 512)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.uint8])
def test_pad_rows_bit_identical(shape, dtype):
    a, b = _layer(shape, dtype, 1), _layer(shape, dtype, 1)
    leg()._pad_rows(a, "w13_weight")
    moe._pad_rows(b, "w13_weight")
    pa, pb = a.w13_weight, b.w13_weight
    assert type(pa) is type(pb) and pa.requires_grad == pb.requires_grad is False
    assert storage(pa) == storage(pb)
    assert vars(pa) == vars(pb) and pb.weight_loader == "loader"


def test_pad_rows_rejects_0d():
    with pytest.raises(ValueError):
        OPS.moe_pad_rows(torch.tensor(1.0))


# ------------------------------------------------- decode: table and layout

DECODE_SHAPES = [(1280, 2560), (2560, 640), (1024, 2048), (2048, 512), (1408, 2816),
                 (2816, 704), (512, 2048), (2048, 256), (1234, 5678), (0, 0), (128, 128)]


def decode_points():
    pts = set(DECODE_SHAPES)
    for op in ("moe_w4a16_decode", "moe_w8a8_decode", "moe_fp8_decode"):
        pts |= {p for p in strix.geometries(op, "n", "k") if all(isinstance(v, int) for v in p)}
    return sorted(pts)


DECODE_TOKENS = [-1, 0, 1, 2, 4, 7, 8, 9, 15, 16, 17, 32]


def test_w4_and_fp8_decode_geometry():
    L = leg()
    grid = itertools.product([True, False], [0, 32, 64, 128, 256], ["silu", "gelu_tanh", "gelu"],
                             DECODE_TOKENS, decode_points())
    hits = 0
    for silu, group, act, t, (n, k) in grid:
        w4 = w4_geometry_want(L, silu, group, act, t, n, k)
        assert OPS.moe_w4_decode_geometry(silu, group, act, t, n, k) is w4, (silu, group, act, t, n, k)
        fp8 = L._decode_geometry(silu, group, act, t, n, k)
        assert OPS.moe_fp8_decode_geometry(silu, group, act, t, n, k) is fp8, (silu, group, act, t, n, k)
        hits += w4 + fp8
    assert hits > 0, "the grid never reaches a decode row"


def test_w8a8_decode_geometry():
    L = leg()
    hits = 0
    grid = itertools.product([True, False], ["bf16", "int8", "fp16"], DECODE_TOKENS, decode_points())
    for silu, act_dtype, t, (n, k) in grid:
        want = L._w8a8_decode_geometry(silu, act_dtype, t, n, k)
        assert OPS.moe_w8a8_decode_geometry(silu, act_dtype, t, n, k) is want, (silu, act_dtype, t, n, k)
        hits += want
    assert hits > 0
    assert moe._w8a8_decode_geometry is OPS.moe_w8a8_decode_geometry


def _records(sel, op, n):
    return [s for s in sel() if s["op"] == op and s["query"].get("n") == n]


@pytest.mark.parametrize(
    "op, legacy_name, args",
    [
        ("moe_w4a16_decode", "_w4_decode_geometry", (True, 128, "silu", 3, 98765, 2560)),
        ("moe_fp8_decode", "_decode_geometry", (False, 0, "gelu_tanh", 5, 98766, 704)),
        ("moe_w8a8_decode", "_w8a8_decode_geometry", (True, "int8", 2, 98767, 2048)),
    ],
)
def test_geometry_first_query_recorded_once(op, legacy_name, args):
    """functools.cache sent each distinct query to strix.select once; the C++
    cache does the same, so the selection log has one record with count 1
    (the frozen registry's log, through the frozen copy, has the same)."""
    py_op = {"moe_w4a16_decode": OPS.moe_w4_decode_geometry,
             "moe_fp8_decode": OPS.moe_fp8_decode_geometry,
             "moe_w8a8_decode": OPS.moe_w8a8_decode_geometry}[op]
    n = args[-2]
    assert _records(strix.selections, op, n) == []
    for _ in range(3):
        py_op(*args)
    mine = _records(strix.selections, op, n)
    assert len(mine) == 1 and mine[0]["count"] == 1
    L = legacy.load("moe", fresh=True)  # a fresh functools.cache
    for _ in range(3):
        getattr(L, legacy_name)(*args)
    theirs = _records(legacy.load("registry").selections, op, n)
    assert len(theirs) == 1
    # moe_w4a16_decode's refusal reason names its rows, which now differ from
    # the frozen table's (one per model shape, see W4_DECODE_Q4_K).
    keys = ("query", "kernel", "count") if op == "moe_w4a16_decode" else (
        "query", "kernel", "reason", "count")
    assert {k: mine[0][k] for k in keys} == {k: theirs[0][k] for k in keys}
    # another query is a second record
    other = (*args[:-3], args[-3] + 1, n, args[-1])
    py_op(*other)
    assert len(_records(strix.selections, op, n)) == 2


def layout_cases(device):
    def t(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, dtype=dtype, device=device)

    xs = [t(4, 64), t(4, 72)[:, :64], t(4, 68)[:, :64], t(4, 64)[:, 1:], t(65)[1:].view(1, 64),
          t(4, 64).t(), t(2, 4, 64), t(64), t(4, 64, dtype=torch.float32), t(0, 64),
          t(128)[8:].view(1, 1, 120)[0][:, :64]]
    ws = [t(2, 8, 64), t(2, 8, 72)[:, :, :64], t(2, 8, 68)[:, :, :64], t(2, 8, 64)[:, :, 1:],
          t(2, 8, 64).transpose(1, 2), t(8, 64), t(2, 8, 64, dtype=torch.float8_e4m3fn),
          t(2, 8, 80, dtype=torch.float8_e4m3fn)[:, :, :64],
          t(2, 8, 72, dtype=torch.float8_e4m3fn)[:, :, :64], t(2, 8, 32, dtype=torch.uint8),
          t(1 + 2 * 8 * 64, dtype=torch.uint8)[1:].view(2, 8, 64)]
    return xs, ws


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_decode_aligned(device):
    L = leg()
    xs, ws = layout_cases(device)
    seen = set()
    for x in xs:
        for w1, w2 in itertools.product(ws, ws[:4]):
            want = L._decode_aligned(x, w1, w2)
            assert OPS.moe_decode_aligned(x, w1, w2) is want
            seen.add(want)
    assert seen == {True, False}
    assert moe._decode_aligned is OPS.moe_decode_aligned


# ---------------------------------------------- moe_decode_pair, recorded


class Experts:
    """Stand-in for the experts object _run_decode reads moe_sum from."""

    def __init__(self, log):
        self.log = log

    def moe_sum(self, inp, output, topk_ids, expert_map):
        self.log.append(("moe_sum", inp, output, topk_ids, expert_map))


def decode_case(mode, tokens, top_k, ids_kind, scales, seed=0):
    torch.manual_seed(seed)
    e, n, k = 4, 256, 128
    x = torch.randn(tokens, k).to(torch.bfloat16)
    if mode == "fp8_raw":
        w1 = torch.randn(e, n, k).to(torch.float8_e4m3fn)
        w2 = torch.randn(e, k, n // 2).to(torch.float8_e4m3fn)
        s1 = torch.rand(e, n // 128, k // 128) if scales else None
        s2 = torch.rand(e, k // 128, n // 2 // 128 or 1) if scales else None
    else:
        w1 = torch.randint(0, 255, (e, n, k // 2), dtype=torch.uint8)
        w2 = torch.randint(0, 255, (e, k, n // 4), dtype=torch.uint8)
        s1 = torch.rand(e, n, k // 128).to(torch.bfloat16) if scales else None
        s2 = torch.rand(e, k, 1).to(torch.bfloat16) if scales else None
    ids = torch.randint(-1, e, (tokens, top_k), dtype=torch.int64)
    if ids_kind == "int32":
        ids = ids.to(torch.int32)
    elif ids_kind == "int32_strided":
        ids = ids.to(torch.int32).t().contiguous().t()
    tw = torch.rand(tokens, top_k)
    ws13 = torch.empty(tokens * top_k * n, dtype=torch.bfloat16)  # vLLM's workspaces
    ws2 = torch.empty(tokens * top_k * k * 2, dtype=torch.bfloat16)
    output = torch.empty(tokens, k, dtype=torch.bfloat16)
    act = types.SimpleNamespace(value="silu" if mode == "fp8_raw" else "gelu_tanh")
    return output, x, w1, w2, s1, s2, tw, ids, act, ws13, ws2


def record(fn, args, use_override):
    rec = legacy.recorder.Recorder()
    rec.calls = SnapList(Describe(args))
    log = []
    experts = Experts(log)
    if use_override:
        ov = Override("strix", "CPU")
        ov.replace("moe_decode", rec.moe_decode)
        try:
            fn(experts, *args)
        finally:
            ov.undo()
    else:
        with legacy.recording(rec):
            fn(experts, *args)
    d = Describe(args)
    sums = [(name, *[d.value(v, {}) for v in rest]) for name, *rest in log]
    return list(rec.calls), sums


CASES = list(itertools.product(
    ["fp8_raw", "w4"], [1, 3, 16], [1, 8], ["int32", "int64", "int32_strided"], [True, False],
    [True, False]))


@pytest.mark.parametrize("mode, tokens, top_k, ids_kind, scales, rw_on_input", CASES)
def test_decode_pair_calls_match_run_decode(mode, tokens, top_k, ids_kind, scales, rw_on_input):
    output, x, w1, w2, s1, s2, tw, ids, act, ws13, ws2 = decode_case(
        mode, tokens, top_k, ids_kind, scales)
    args = (output, x, w1, w2, s1, s2, tw, ids, act, ws13, ws2, rw_on_input, mode)
    want, want_sum = record(leg()._run_decode, args, use_override=False)
    got, got_sum = record(moe._run_decode, args, use_override=True)
    assert [c[0] for c in got] == [c[0] for c in want] == ["moe_decode", "moe_decode"]
    for g, w in zip(got, want):
        assert g == w, f"arguments of {g[0]}"
    assert got_sum == want_sum


def test_decode_pair_from_cpp_caller():
    """strix::moe::call::decode_pair (what a phase-2 family op calls) reaches
    the same kernels through the dispatcher, and an override of
    moe_decode_pair itself."""
    output, x, w1, w2, s1, s2, tw, ids, act, ws13, ws2 = decode_case("fp8_raw", 2, 8, "int64", True)
    slots, n, k = 16, w1.size(1), w2.size(1)
    c2 = ws13[: slots * n // 2].view(slots, n // 2)
    c3 = ws2[: slots * k].view(slots, k)
    pair = (c2, c3, x, w1, w2, s1, s2, tw, ids, "silu", False, "fp8_raw")

    def run(fn):
        rec = legacy.recorder.Recorder()
        rec.calls = SnapList(Describe(pair))
        ov = Override("strix", "CPU")
        ov.replace("moe_decode", rec.moe_decode)
        try:
            fn(*pair)
        finally:
            ov.undo()
        return list(rec.calls)

    direct = run(OPS.moe_decode_pair)
    assert [c[0] for c in direct] == ["moe_decode", "moe_decode"]
    assert run(torch.ops.strix_testing.moe_call_decode_pair) == direct
    seen = []
    ov = Override("strix", COMPOSITE)
    ov.wrap("moe_decode_pair", lambda orig, *a, **kw: seen.append(len(a)) or orig(*a, **kw))
    try:
        assert run(torch.ops.strix_testing.moe_call_decode_pair) == direct
    finally:
        ov.undo()
    assert seen == [12]


def test_decode_pair_and_pads_run_on_meta():
    """Composite ops: on meta tensors they run as written and reach the
    kernels' Meta kernels (FakeTensorMode works the same way)."""
    case = decode_case("fp8_raw", 2, 8, "int64", True)
    output, x, w1, w2, s1, s2, tw, ids, act, ws13, ws2 = [
        c.to("meta") if isinstance(c, torch.Tensor) else c for c in case]
    OPS.moe_decode_pair(ws13[: 16 * 128].view(16, 128), ws2[: 16 * 128].view(16, 128), x, w1, w2,
                        s1, s2, tw, ids, "silu", False, "fp8_raw")
    w = torch.empty(2, 4, 512, dtype=torch.float8_e4m3fn, device="meta")
    p = OPS.moe_pad_fp8_rows(w)
    assert p.device.type == "meta" and p.stride() == (4 * 528, 528, 1)
    assert OPS.moe_pad_rows(w.view(torch.uint8)).stride() == (4 * 576, 576, 1)


def test_decode_pair_rejects_flat_ids():
    output, x, w1, w2, s1, s2, tw, ids, act, ws13, ws2 = decode_case("w4", 2, 8, "int32", True)
    with pytest.raises(ValueError):
        OPS.moe_decode_pair(ws13[:8], ws2[:8], x, w1, w2, s1, s2, tw, ids.reshape(-1), "silu",
                            False, "w4")


# ------------------------------------------------- overrides of policy ops


def test_policy_override_reaches_python_and_cpp():
    want = OPS.moe_bf16_blocks(2048, 8, 256)
    ov = Override("strix", COMPOSITE)
    ov.replace("moe_bf16_blocks", lambda t, top_k, e: [16, 64])
    try:
        assert OPS.moe_bf16_blocks(2048, 8, 256) == [16, 64]
        assert moe.bf16_blocks(2048, 8, 256) == (16, 64)
        assert torch.ops.strix_testing.moe_call_bf16_blocks(2048, 8, 256) == [16, 64]
    finally:
        ov.undo()
    assert OPS.moe_bf16_blocks(2048, 8, 256) == want
    assert torch.ops.strix_testing.moe_call_bf16_blocks(2048, 8, 256) == want


def test_policy_wrap_runs_the_builtin():
    calls = []

    def counted(orig, rows, n, k):
        calls.append((rows, n, k))
        return orig(rows, n, k)

    ov = Override("strix", COMPOSITE)
    ov.wrap("moe_min_rows_ok", counted)
    try:
        assert OPS.moe_min_rows_ok(2, 1408, 2816) is False
        assert torch.ops.strix_testing.moe_call_min_rows_ok(3, 1408, 2816) is True
    finally:
        ov.undo()
    assert calls == [(2, 1408, 2816), (3, 1408, 2816)]


def test_family_code_calls_the_ops():
    """The family modules call the C++ ops, never the Python aliases (so an
    override at the dispatcher is what they see, as in phase 2)."""
    import inspect

    from strix_vllm import moe_bf16, moe_fp8, moe_int8, moe_wna16

    src = "".join(inspect.getsource(m) for m in (moe_bf16, moe_fp8, moe_int8, moe_wna16))
    for alias in ("strix_moe_ok", "bf16_blocks(", "rows_blocks(", "fp8_raw_blocks(",
                  "fp8_blocks(", "wna16_blocks(", "w4a8_blocks(", "_pad_fp8_rows",
                  "_decode_geometry", "_decode_aligned"):
        assert f"_moe.{alias}" not in src, alias
    # Every family's routing is C++ (moe_bf16_wna16.cpp, moe_fp8_int8.cpp),
    # which calls the shared ops through strix::moe::call (the dispatcher).
    cpp = "".join(
        (ROOT / "csrc" / "dispatch" / f).read_text()
        for f in ("moe_bf16_wna16.cpp", "moe_fp8_int8.cpp")
    )
    for op in ("moe_min_rows_ok", "moe_bf16_blocks", "moe_rows_blocks", "moe_fp8_raw_blocks",
               "moe_fp8_blocks", "moe_wna16_blocks", "moe_w4a8_blocks", "moe_pad_fp8_rows",
               "moe_w4_decode_geometry", "moe_w8a8_decode_geometry", "moe_fp8_decode_geometry",
               "moe_decode_aligned"):
        assert f"torch.ops.strix.{op}(" in src or f"moe::call::{op[4:]}(" in cpp, op
    for op in ("moe_bf16_plan", "moe_bf16_run", "moe_wna16_plan", "moe_wna16_run",
               "moe_fp8_plan", "moe_fp8_run", "moe_int8_plan", "moe_int8_decode_run",
               "moe_int8_prefill_run"):
        assert f"torch.ops.strix.{op}(" in src, op


# ------------------------------------------------------------------- GPU


def gpu_decode_case(mode, tokens, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if mode == "fp8_raw":
        e, top_k, h, i = 16, 6, 2048, 512
        w1 = (torch.randn((e, 2 * i, h + 16), device="cuda", generator=g) * 40).clamp(-448, 448)
        w1 = w1.to(torch.float8_e4m3fn)[:, :, :h]
        w2 = (torch.randn((e, h, i + 16), device="cuda", generator=g) * 40).clamp(-448, 448)
        w2 = w2.to(torch.float8_e4m3fn)[:, :, :i]
        s1 = torch.rand((e, 2 * i // 128, h // 128), device="cuda", generator=g) * 2e-4 + 2e-5
        s2 = torch.rand((e, h // 128, i // 128), device="cuda", generator=g) * 2e-4 + 2e-5
        act = "silu"
    else:
        e, top_k, h, i, group = 16, 10, 2560, 640, 128

        def w4(n, k):
            q = torch.randint(0, 256, (e, n, k // 2), device="cuda", dtype=torch.uint8, generator=g)
            s = (torch.rand((e, n, k // group), device="cuda", generator=g) * 4e-3 + 1e-3)
            return q, s.to(torch.bfloat16)

        w1, s1 = w4(2 * i, h)
        w2, s2 = w4(h, i)
        act = "silu"
    x = torch.randn((tokens, h), device="cuda", generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(e, device="cuda", generator=g)[:top_k]
                       for _ in range(tokens)])
    tw = torch.rand((tokens, top_k), device="cuda", generator=g)
    slots = tokens * top_k
    ws13 = torch.full((slots * 2 * i,), float("nan"), device="cuda", dtype=torch.bfloat16)
    ws2 = torch.full((slots * h * 2,), float("nan"), device="cuda", dtype=torch.bfloat16)
    out = torch.zeros((tokens, h), device="cuda", dtype=torch.bfloat16)
    return out, x, w1, w2, s1, s2, tw, ids, types.SimpleNamespace(value=act), ws13, ws2


class SumExperts:
    def moe_sum(self, inp, output, topk_ids, expert_map):
        output.copy_(inp.float().sum(1).to(output.dtype))


@needs_gpu
@pytest.mark.parametrize("mode", ["fp8_raw", "w4"])
@pytest.mark.parametrize("tokens", [1, 4, 8, 16])
@pytest.mark.parametrize("rw_on_input", [False, True])
def test_gpu_decode_pair_bit_identical(mode, tokens, rw_on_input):
    case = gpu_decode_case(mode, tokens, seed=tokens)
    clone = [c.clone() if isinstance(c, torch.Tensor) else c for c in case]
    leg()._run_decode(SumExperts(), *case, rw_on_input, mode)
    moe._run_decode(SumExperts(), *clone, rw_on_input, mode)
    torch.cuda.synchronize()
    for a, b in zip(case, clone):
        if isinstance(a, torch.Tensor):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@needs_gpu
def test_gpu_pads_bit_identical():
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    try:
        for dtype, which in ((torch.float8_e4m3fn, "_pad_fp8_rows"), (torch.int8, "_pad_int8_rows")):
            w = torch.randint(-100, 100, (4, 256, 1024), device="cuda").to(dtype)
            a = getattr(leg(), which)(w)
            b = (OPS.moe_pad_fp8_rows if which == "_pad_fp8_rows" else OPS.moe_pad_int8_rows)(w)
            assert storage(a) == storage(b)
        a, b = _layer((4, 256, 2048), torch.bfloat16, 3), _layer((4, 256, 2048), torch.bfloat16, 3)
        a.cuda(), b.cuda()
        leg()._pad_rows(a, "w13_weight")
        moe._pad_rows(b, "w13_weight")
        assert storage(a.w13_weight) == storage(b.w13_weight)
    finally:
        torch.use_deterministic_algorithms(False)
