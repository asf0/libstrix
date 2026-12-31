# SPDX-License-Identifier: GPL-3.0-only
"""The W8A16 / W4A16 linears in C++ (csrc/dispatch/linear_wna16.cpp) against
the frozen Python they replace (tests/legacy/linear.py).

CPU, no GPU:

- choice parity on meta tensors: the legacy routing runs through the
  recorder (which kernel, with which cfg), the C++ `linear_*_choose` ops on
  the same tensors, over the plan's grid: M 0-20 and around every boundary up
  to 16384, groups, N and K, activation / scale dtypes, scale and activation
  layouts (column slices, misaligned offsets, transposes), the environment
  (STRIX_DISABLE / STRIX_ENABLE names, STRIX_W8A16_STREAM_MIN values);
- the apply ops on real CPU tensors with the kernels replaced at the
  dispatcher by the recorder (tests/test_strix_api.py's way): the kernel call
  sequence, every argument's shape, strides, dtype, storage offset, copy or
  not and bytes, and the output bytes, legacy against C++, so the activation
  copies and the decoded-weight paths are compared too;
- the policy ops, the Python aliases and constants, the Meta kernels under
  symbolic M, dispatcher overrides reaching the C++ callers, the vLLM kernel
  classes' load-time path.

tests/test_dispatch_wna16_gpu.py runs the real kernels (bitwise, compile,
CUDA graphs, the scale cache).
"""

import itertools
import sys
from pathlib import Path

import pytest
import torch

import legacy
import strix
from strix_vllm import linear
from test_strix_api import Describe, SnapList, deterministic_empty  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "model" / "hot_candidates"))
from _override import Override  # noqa: E402

OPS = torch.ops.strix
META = "meta"
BF16, FP16, F32, U8 = torch.bfloat16, torch.float16, torch.float32, torch.uint8
COMPOSITE = "CompositeExplicitAutograd"

pytestmark = pytest.mark.skipif(
    not hasattr(OPS, "linear_w8a16"), reason="_C.so from before linear_wna16"
)

ENV_VARS = ("STRIX_DISABLE", "STRIX_ENABLE", "STRIX_W8A16_STREAM_MIN")

# vLLM's ROCm library defines _rocm_C::wvSplitK_int4_g when it loads (it loads
# on a CPU image too, with CUDA-only kernels). Load it before anything else
# defines the schema: a second definition aborts the process. Without the
# library, a stand-in with the same schema (kept for the process: the C++ handle
# caches it).
_KEEP = []


def ensure_rocm_op():
    for mod in ("vllm._C_stable_libtorch", "vllm._rocm_C"):
        try:
            __import__(mod)
        except Exception:  # noqa: BLE001
            pass
    if not hasattr(torch.ops._rocm_C, "wvSplitK_int4_g"):
        lib = torch.library.Library("_rocm_C", "FRAGMENT")
        lib.define(
            "wvSplitK_int4_g(Tensor in_a, Tensor in_b, Tensor in_scale, Tensor? in_zero_points, "
            "Tensor? in_bias, int CuCount, int group_size) -> Tensor"
        )
        _KEEP.append(lib)


ensure_rocm_op()


def _sync_w8_stream(L):
    """Post-freeze update: w8a16_stream is default-on (disable with
    STRIX_DISABLE=w8a16_stream) and caps at 32 rows instead of 64."""
    L.W8_STREAM_MAX_ROWS = 32
    on = not L.disabled("w8a16_stream")
    if on:
        try:
            torch.ops.strix.w8a16_stream_gemm  # noqa: B018
        except (AttributeError, RuntimeError):
            on = False
    L._W8_STREAM["on"] = on
    return L


def set_env(monkeypatch, env):
    for v in ENV_VARS:
        monkeypatch.delenv(v, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    OPS.dispatch_init("linear")
    return _sync_w8_stream(legacy.load("linear", fresh=True))


@pytest.fixture
def clean_env(monkeypatch):
    """No STRIX_* switches set; the C++ cached flags and the legacy copy start
    over, and again from the restored environment afterwards."""
    L = set_env(monkeypatch, None)
    yield lambda env=None: set_env(monkeypatch, env)
    monkeypatch.undo()
    OPS.dispatch_init("linear")
    legacy.load("linear", fresh=True)


# ------------------------------------------------------------------- the grid

MS = sorted(
    {*range(21), 24, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 767,
     768, 769, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 8192, 16384}
)
MS_SHORT = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 16, 33, 63, 64, 65, 100, 128, 129, 1023,
            1024, 2048, 4096, 8192]


def mt(shape, dtype):
    return torch.empty(shape, dtype=dtype, device=META)


def x_layout(kind, m, k, dtype):
    if kind == "c":
        return mt((m, k), dtype)
    if kind == "col1":  # one element in: misaligned, row stride k + 1
        return mt((m, k + 1), dtype)[:, 1:]
    if kind == "col4":  # row stride k + 4 (not a multiple of 8)
        return mt((m, k + 4), dtype)[:, :k]
    if kind == "col8":  # row stride k + 8: not contiguous, still a multiple of 8
        return mt((m, k + 8), dtype)[:, :k]
    if kind == "off":  # one row in: aligned offset
        return mt((m + 1, k), dtype)[1:]
    if kind == "t":  # column major
        return mt((k, m), dtype).t()
    raise AssertionError(kind)


X_LAYOUTS = ["c", "col1", "col4", "col8", "off", "t"]


def s_layout(kind, n, g, dtype):
    if kind == "c":
        return mt((n, g), dtype)
    if kind == "pad":  # row stride g + 1
        return mt((n, g + 1), dtype)[:, :g]
    if kind == "off1":  # one element in
        return mt((n, g + 1), dtype)[:, 1:]
    if kind == "t":  # stride(1) != 1
        return mt((g, n), dtype).t()
    if kind == "pad8":  # row stride g + 8: a multiple of scales per stage
        return mt((n, g + 8), dtype)[:, :g]
    raise AssertionError(kind)


S_LAYOUTS = ["c", "pad", "off1", "t", "pad8"]


# ------------------------------------------------- legacy choices, as (kernel, cfg)


def _choice(L, fn, args):
    with legacy.recording() as rec:
        try:
            getattr(L, fn)(*args)
        except RuntimeError:
            return ("error", 0)
    ops = rec.ops
    first = rec.calls[0].args if rec.calls else {}
    table = {
        ("w8a16_stream_gemm",): ("w8a16_stream_gemm", first.get("cfg")),
        ("w8a16_skinny_gemm",): ("w8a16_skinny_gemm", 0),
        ("F_linear",): ("w8a16_dequant", 0),
        ("w8a8_wmma_gemm",): ("w8a8_wmma_gemm", 0),
        ("w4a16_skinny_gemm",): ("w4a16_skinny_gemm", first.get("cfg")),
        ("w4a16_stream_gemm",): ("w4a16_stream_gemm", first.get("cfg")),
        ("wvSplitK_int4_g",): ("wvSplitK_int4_g", 0),
        ("w4a16_dequant", "F_linear"): ("w4a16_dequant", 0),
        ("w4a16_wmma_gemm",): ("w4a16_wmma_gemm", 0),
        ("w4a8_wmma_gemm",): ("w4a8_wmma_gemm", 0),
    }
    return table[tuple(ops)]


def legacy_w8(L, x, w_q, w_s, group):
    return _choice(L, "_apply_impl", (x, w_q, w_s, None, 40, group))


def legacy_w4(L, x, w_q, w_s, group):
    return _choice(L, "_w4_apply_impl", (x, w_q, w_s, None, 40, group))


def new_w8(x, w_q, w_s, group):
    return OPS.linear_w8a16_choose(x, w_q, w_s, None, 40, group)


def new_w4(x, w_q, w_s, group):
    return OPS.linear_w4a16_choose(x, w_q, w_s, None, 40, group)


def compare(cases, legacy_fn, new_fn, L):
    """Every case through both; the mismatches (first 5 reported)."""
    bad = []
    n = 0
    for desc, args in cases:
        n += 1
        want, got = legacy_fn(L, *args), new_fn(*args)
        if tuple(got) != want:
            bad.append((desc, want, tuple(got)))
    assert not bad, f"{len(bad)} of {n} differ, first: {bad[:5]}"
    return n


def w8_cases(ms, groups, ks, ns, dtypes, ws_variants):
    for m, group, k, n, (xd, sd), var in itertools.product(
        ms, groups, ks, ns, dtypes, ws_variants
    ):
        if group and k % group:
            continue
        if var == "col" and group:
            continue
        if var == "bad" and group == 32:
            continue  # the decoded-weight path fails in reshape (both), not a choice
        gk = k // group if group > 0 else 1
        if group == 0:
            shape = {"ok": (n,), "col": (n, 1), "bad": (n + 1,)}[var]
        else:
            shape = {"ok": (n, gk), "bad": (n, gk + 1)}[var]
        yield (m, group, k, n, xd, sd, var), (
            mt((m, k), xd), mt((n, k), U8), mt(shape, sd), group)


def w4_cases(ms, groups, ks, ns, dtypes, layouts):
    for m, group, k, n, (xd, sd), sl in itertools.product(ms, groups, ks, ns, dtypes, layouts):
        g = k // group if group > 0 else 1
        if group > 0 and k % group:
            continue
        yield (m, group, k, n, xd, sd, sl), (
            mt((m, k), xd), mt((n, k // 2), U8), s_layout(sl, n, g, sd), group)


DT_ALL = [(BF16, BF16), (FP16, FP16), (BF16, FP16), (BF16, F32)]
DT_W8 = [(BF16, BF16), (FP16, FP16), (BF16, FP16), (BF16, F32), (FP16, BF16)]

# ------------------------------------------------------------ choice parity, W8A16


def test_w8_choice_parity(clean_env):
    L = clean_env({"STRIX_ENABLE": "w8a16_w8a8"})
    n = compare(
        w8_cases(MS, [0, 32, 64, 128, 16, -1], [128, 192, 1024, 5120], [4096, 1000], DT_W8,
                 ["ok", "col", "bad"]),
        legacy_w8, new_w8, L)
    assert n > 20000


W8_ENVS = [
    {"STRIX_ENABLE": "w8a16_stream"},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_W8A16_STREAM_MIN": "12"},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_W8A16_STREAM_MIN": ""},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_W8A16_STREAM_MIN": "abc"},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_W8A16_STREAM_MIN": "0"},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_W8A16_STREAM_MIN": "64"},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_W8A16_STREAM_MIN": "65"},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_W8A16_STREAM_MIN": " 10 "},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_W8A16_STREAM_MIN": "-3"},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_W8A16_STREAM_MIN": "1_0"},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_W8A16_STREAM_MIN": "1.5"},
    {"STRIX_ENABLE": "x, w8a16_stream ,y"},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_DISABLE": "w8a16_stream"},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_DISABLE": "all"},
    {"STRIX_ENABLE": "w8a16_stream", "STRIX_DISABLE": "w4a16_stream,w8a16"},
    {"STRIX_ENABLE": "all"},
    {"STRIX_ENABLE": "w8a16_streams"},
    {"STRIX_ENABLE": ""},
    {"STRIX_DISABLE": "w8a16_stream"},
    {"STRIX_W8A16_STREAM_MIN": "4"},
    {"STRIX_DISABLE": "all"},
    {"STRIX_DISABLE": "w8a16"},
]


@pytest.mark.parametrize("env", W8_ENVS, ids=lambda e: ";".join(f"{k}={v!r}" for k, v in e.items()))
def test_w8_choice_parity_env(clean_env, env):
    if env.get("STRIX_DISABLE") == "all":
        # STRIX_DISABLE=all also disables opt-in w8a16_w8a8 and w8a16_stream.
        clean_env({**env, "STRIX_ENABLE": "w8a16_w8a8"})
        w, s = mt((128, 4096), U8), mt((128, 32), BF16)
        assert new_w8(mt((16, 4096), BF16), w, s, 128) == ("w8a16_dequant", 0)
        assert new_w8(mt((6, 4096), BF16), w, s, 128) == ("w8a16_skinny_gemm", 0)
        return
    merged = dict(env)
    en = merged.get("STRIX_ENABLE", "")
    merged["STRIX_ENABLE"] = f"{en},w8a16_w8a8" if en else "w8a16_w8a8"
    L = clean_env(merged)
    compare(
        w8_cases(MS_SHORT, [0, 32, 64, 128], [128, 5120], [4096], DT_W8, ["ok"]),
        legacy_w8, new_w8, L)


def test_w8_stream_and_lossless_dequant_defaults(clean_env):
    L = clean_env()
    w, s = mt((4096, 5120), U8), mt((4096, 40), BF16)
    assert new_w8(mt((8, 5120), BF16), w, s, 128) == ("w8a16_skinny_gemm", 0)
    assert new_w8(mt((16, 5120), BF16), w, s, 128) == ("w8a16_stream_gemm", -1) == legacy_w8(L, mt((16, 5120), BF16), w, s, 128)
    assert new_w8(mt((64, 5120), BF16), w, s, 128) == ("w8a16_stream_gemm", -1)
    assert new_w8(mt((65, 5120), BF16), w, s, 128) == ("w8a16_dequant", 0)
    L = clean_env({"STRIX_DISABLE": "w8a16_stream"})
    assert new_w8(mt((16, 5120), BF16), w, s, 128) == ("w8a16_dequant", 0)
    L = clean_env({"STRIX_ENABLE": "w8a16_w8a8"})
    assert new_w8(mt((8, 5120), BF16), w, s, 128) == ("w8a8_wmma_gemm", 0)
    assert new_w8(mt((32, 5120), BF16), w, s, 128) == ("w8a16_stream_gemm", -1)
    assert new_w8(mt((33, 5120), BF16), w, s, 128) == ("w8a8_wmma_gemm", 0)
    L = clean_env({"STRIX_ENABLE": "w8a16_w8a8", "STRIX_DISABLE": "w8a16_stream"})
    assert new_w8(mt((16, 5120), BF16), w, s, 128) == ("w8a8_wmma_gemm", 0) == legacy_w8(L, mt((16, 5120), BF16), w, s, 128)


# ------------------------------------------------------------ choice parity, W4A16


def test_w4_choice_parity(clean_env):
    L = clean_env()
    n = compare(
        w4_cases(MS, [-1, 32, 64, 128, 16], [384, 5120, 17408], [2048, 2047, 4096, 6144],
                 DT_ALL, ["c"]),
        legacy_w4, new_w4, L)
    assert n > 10000


def test_w4_choice_parity_layouts(clean_env):
    L = clean_env()
    compare(
        w4_cases(MS_SHORT, [32, 128, -1], [5120, 384], [2048, 4096], DT_ALL, S_LAYOUTS),
        legacy_w4, new_w4, L)


W4_ENVS = [
    {"STRIX_DISABLE": "w4a16_stream"},
    {"STRIX_DISABLE": "all"},
    {"STRIX_DISABLE": "w4a16"},
    {"STRIX_DISABLE": "x , w4a16_stream"},
    {"STRIX_DISABLE": "w4a16_streams"},
    {"STRIX_ENABLE": "w4a16_stream"},
]


@pytest.mark.parametrize("env", W4_ENVS, ids=lambda e: ";".join(f"{k}={v!r}" for k, v in e.items()))
def test_w4_choice_parity_env(clean_env, env):
    L = clean_env(env)
    compare(
        w4_cases(MS_SHORT, [32, 128], [5120], [2048, 4096], DT_ALL, ["c", "off1"]),
        legacy_w4, new_w4, L)


def test_w4_known_choices(clean_env):
    L = clean_env()
    x, w, s = mt((1, 5120), BF16), mt((5120, 2560), U8), mt((5120, 40), BF16)
    assert new_w4(x, w, s, 128) == ("w4a16_skinny_gemm", 3)
    assert new_w4(mt((3, 5120), BF16), w, s, 128) == ("w4a16_skinny_gemm", 1)
    assert new_w4(mt((5, 5120), BF16), w, s, 128) == ("w4a16_skinny_gemm", 2)
    assert new_w4(mt((8, 5120), BF16), w, s, 128) == ("w4a16_stream_gemm", -1)
    assert new_w4(mt((64, 5120), BF16), w, s, 128) == ("w4a16_stream_gemm", -1)
    assert new_w4(mt((65, 5120), BF16), w, s, 128) == ("w4a8_wmma_gemm", 0)
    # group 32 streams from 9 rows, takes the skinny op below
    s32 = mt((5120, 160), BF16)
    assert new_w4(mt((8, 5120), BF16), w, s32, 32) == ("w4a16_skinny_gemm", -1)
    assert new_w4(mt((9, 5120), BF16), w, s32, 32) == ("w4a16_stream_gemm", -1)
    assert new_w4(mt((600, 5120), BF16), w, s32, 32) == ("w4a16_wmma_gemm", 0)
    assert new_w4(mt((2048, 5120), BF16), w, s32, 32) == ("w4a16_dequant", 0)
    # fp16 scales on bf16 activations skip the skinny op: M <= 5 goes to vLLM
    assert new_w4(mt((4, 5120), BF16), w, mt((5120, 40), FP16), 128) == ("wvSplitK_int4_g", 0)
    assert new_w4(mt((4, 5120), BF16), w, s, 128) == ("w4a16_skinny_gemm", 2)


# ---------------------------------------------------------------- policy ops


def test_w4_skinny_cfg_parity():
    L = legacy.load("linear")
    ns = [-1, 0, 1, 2048, 4095, 4096, 4097, 17408, 1 << 30]
    for m, n in itertools.product(range(-3, 80), ns):
        want = L._w4_skinny_cfg(m, n)
        assert OPS.w4_skinny_cfg(m, n) == want == linear._w4_skinny_cfg(m, n), (m, n)


def test_w8a16_stream_ok_parity(clean_env):
    for env in [None, *W8_ENVS[:8], W8_ENVS[12]]:
        merged = dict(env or {})
        en = merged.get("STRIX_ENABLE", "")
        merged["STRIX_ENABLE"] = f"{en},w8a16_w8a8" if en else "w8a16_w8a8"
        L = clean_env(merged)
        for m, group, xd, sd in itertools.product(
            range(0, 70, 1), [0, 32, 128, 64], [BF16, FP16], [BF16, FP16]
        ):
            x, s = mt((m, 128), xd), mt((8,), sd)
            want = L._w8_stream_ok(x, s, group)
            got = OPS.w8a16_stream_ok(m, group, xd == BF16, sd == BF16)
            assert got is want, (env, m, group, xd, sd)


def test_w4a16_stream_ok_parity(clean_env):
    L = clean_env()
    for sl, group, xd, sd, n, k in itertools.product(
        S_LAYOUTS, [32, 64, 128, -1, 16], [BF16, FP16], [BF16, FP16, F32], [2047, 2048, 4096],
        [128, 384, 5120]
    ):
        g = k // group if group > 0 else 1
        x, w, s = mt((16, k), xd), mt((n, k // 2), U8), s_layout(sl, n, g, sd)
        want = L._w4_stream_ok(x, w, s, group)
        assert OPS.w4a16_stream_ok(x, w, s, group) is want


# ----------------------------------------------- the apply ops, kernels recorded

W8_KERNELS = ["w8a16_skinny_gemm", "w8a16_stream_gemm", "w8a8_wmma_gemm"]
W4_KERNELS = ["w4a16_skinny_gemm", "w4a16_stream_gemm", "w4a16_wmma_gemm", "w4a16_dequant",
              "w4a8_wmma_gemm"]


def make_recorder(inputs):
    """A recorder whose F.linear computes the real product (the legacy copy's
    decoded-weight paths then produce real output) and the dequant ops return
    their frozen fakes."""
    rec = legacy.recorder.Recorder()
    rec.calls = SnapList(Describe(inputs))
    rec._ops["F_linear"] = legacy.recorder._Op(
        rec, "F_linear", [("input", False, None), ("weight", False, None), ("bias", True, None)],
        lambda a: torch.nn.functional.linear(a["input"], a["weight"]))
    return rec


def run_legacy(L, fn, args):
    rec = make_recorder(args)
    with legacy.recording(rec):
        try:
            out = getattr(L, fn)(*args)
        except RuntimeError as e:
            return list(rec.calls), e
    return list(rec.calls), out


def run_new(op, args):
    rec = make_recorder(args)
    ov = Override("strix", "CPU")
    for name in W8_KERNELS + W4_KERNELS:
        ov.replace(name, getattr(rec, name))
    ov2 = Override("_rocm_C", "CPU")

    def wv(in_a, in_b, in_scale, zp, bias, cu, group):
        return rec.wvSplitK_int4_g(in_a, in_b, in_scale, cu, group, zp, bias)

    ov2.replace("wvSplitK_int4_g", wv)
    try:
        try:
            out = getattr(OPS, op)(*args)
        except RuntimeError as e:
            return list(rec.calls), e
    finally:
        ov2.undo()
        ov.undo()
    return list(rec.calls), out


def check(fn, op, args):
    if args[0].shape[0] == 0:
        got_calls, got = run_new(op, args)
        assert got_calls == [] and not isinstance(got, Exception)
        assert got.shape == (0, args[1].shape[0]) and got.dtype == args[0].dtype
        return
    L = legacy.load("linear")
    want_calls, want = run_legacy(L, fn, args)
    got_calls, got = run_new(op, args)
    # the legacy copy records F.linear (the C++ runs ATen's); the product is
    # compared through the output
    want_calls = [c for c in want_calls if c[0] != "F_linear"]
    assert [c[0] for c in got_calls] == [c[0] for c in want_calls], "kernel call sequence"
    for g, w in zip(got_calls, want_calls):
        assert g == w, f"arguments of {g[0]}"
    if isinstance(want, Exception):
        assert isinstance(got, Exception) and str(got).splitlines()[0] == str(want), (got, want)
        return
    assert not isinstance(got, Exception), got
    d = Describe(args)
    assert d.tensor(got, {}) == d.tensor(want, {}), "output"


def real_w8(m, n, k, group, xd=BF16, sd=BF16, xl="c", bias=True, pad=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, k), dtype=torch.int32, generator=g)
    w_q = torch.ops.strix.pack_w8_rows(w) if pad is None else w.to(U8)
    shape = (n,) if group == 0 else (n, k // group)
    w_s = (torch.rand(shape, generator=g) * 0.01 + 1e-4).to(sd)
    x = real_x(m, k, xd, xl, g)
    b = torch.randn(n, generator=g).to(xd) if bias else None
    return x, w_q, w_s, b


def real_x(m, k, dtype, layout, g):
    base = {
        "c": (m, k), "col1": (m, k + 1), "col4": (m, k + 4), "col8": (m, k + 8),
        "off": (m + 1, k), "t": (k, m),
    }[layout]
    t = torch.randn(base, generator=g).to(dtype)
    return {"c": t, "col1": t[:, 1:], "col4": t[:, :k], "col8": t[:, :k], "off": t[1:],
            "t": t.t()}[layout]


W8_REAL_M = [0, 1, 4, 5, 6, 8, 9, 16, 33, 64, 65, 200]


@pytest.mark.parametrize("env", [{"STRIX_ENABLE": "w8a16_w8a8"},
                                 {"STRIX_ENABLE": "w8a16_w8a8", "STRIX_DISABLE": "w8a16_stream"},
                                 {"STRIX_ENABLE": "w8a16_w8a8", "STRIX_W8A16_STREAM_MIN": "4"}],
                         ids=["w8a8", "no_stream", "stream_min4"])
@pytest.mark.parametrize("n,k", [(256, 1024), (192, 384)])
def test_w8a16_apply_matches_legacy(clean_env, env, n, k):
    clean_env(env)
    for m, group, xl in itertools.product(W8_REAL_M, [0, 32, 128], ["c", "col1", "col8", "t"]):
        x, w_q, w_s, b = real_w8(m, n, k, group, xl=xl, bias=(m % 2 == 0))
        check("_apply_impl", "linear_w8a16", (x, w_q, w_s, b, 40, group))


def test_w8a16_apply_dtypes_and_errors(clean_env):
    clean_env({"STRIX_ENABLE": "w8a16_stream,w8a16_w8a8"})
    for (xd, sd), m, group in itertools.product(DT_W8, [3, 12, 70], [0, 128, 32]):
        x, w_q, w_s, b = real_w8(m, 256, 1024, group, xd, sd)
        check("_apply_impl", "linear_w8a16", (x, w_q, w_s, b, 40, group))
    # layouts the W8A8 op cannot take: the same RuntimeError text
    for m, group, k in [(8, 64, 1024), (8, 16, 1024), (8, 128, 192), (70, 128, 192), (7, -1, 1024)]:
        x, w_q, w_s, b = real_w8(m, 192, k, group if group > 0 else 0)
        L = legacy.load("linear")
        _, want = run_legacy(L, "_apply_impl", (x, w_q, w_s, b, 40, group))
        _, got = run_new("linear_w8a16", (x, w_q, w_s, b, 40, group))
        assert isinstance(want, RuntimeError) and isinstance(got, RuntimeError), (m, group, k)
        assert str(got).splitlines()[0] == str(want) == (
            f"strix W8A16: W8A8 path cannot run N=192 K={k} group_size={group}")


def real_w4(m, n, k, group, xd=BF16, sd=BF16, xl="c", sl="c", bias=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    w_q = torch.randint(0, 256, (n, k // 2), dtype=torch.int32, generator=g).to(U8)
    gs = k // group if group > 0 else 1
    base = {"c": (n, gs), "pad": (n, gs + 1), "off1": (n, gs + 1), "t": (gs, n),
            "pad8": (n, gs + 8)}[sl]
    t = (torch.rand(base, generator=g) * 0.01 + 1e-4).to(sd)
    w_s = {"c": t, "pad": t[:, :gs], "off1": t[:, 1:], "t": t.t(), "pad8": t[:, :gs]}[sl]
    x = real_x(m, k, xd, xl, g)
    b = torch.randn(n, generator=g).to(xd) if bias else None
    return x, w_q, w_s, b


W4_REAL_M = [0, 1, 2, 3, 5, 6, 8, 9, 14, 15, 64, 65, 128, 129, 300]


@pytest.mark.parametrize("env", [None, {"STRIX_DISABLE": "w4a16_stream"}],
                         ids=["default", "no_stream"])
def test_w4a16_apply_matches_legacy(clean_env, env):
    clean_env(env)
    for m, group, xl in itertools.product(W4_REAL_M, [32, 128, -1], ["c", "col1", "col4", "t"]):
        x, w_q, w_s, b = real_w4(m, 2048, 512, group, xl=xl, bias=(m % 2 == 0))
        check("_w4_apply_impl", "linear_w4a16", (x, w_q, w_s, b, 40, group))


def test_w4a16_apply_layouts_dtypes_and_dequant(clean_env):
    clean_env()
    for sl, (xd, sd), m, group in itertools.product(
        S_LAYOUTS, DT_ALL, [1, 4, 8, 20, 70], [32, 128]
    ):
        x, w_q, w_s, b = real_w4(m, 2048, 512, group, xd, sd, sl=sl)
        check("_w4_apply_impl", "linear_w4a16", (x, w_q, w_s, b, 40, group))
    # group 32 at prefill sizes: the WMMA op, then the decoded weight and
    # hipBLASLt (use_dequant from 1024 rows), with and without bias
    for m, bias in itertools.product([129, 600, 1023, 1024, 1100, 4100], [False, True]):
        x, w_q, w_s, b = real_w4(m, 128, 256, 32, bias=bias)
        check("_w4_apply_impl", "linear_w4a16", (x, w_q, w_s, b, 40, 32))
    # layouts the W4A8 op cannot take
    x, w_q, w_s, b = real_w4(100, 256, 512, 64)
    L = legacy.load("linear")
    _, want = run_legacy(L, "_w4_apply_impl", (x, w_q, w_s, b, 40, 64))
    _, got = run_new("linear_w4a16", (x, w_q, w_s, b, 40, 64))
    assert isinstance(want, RuntimeError) and isinstance(got, RuntimeError)
    assert str(got).splitlines()[0] == str(want) == (
        "strix W4A16: W4A8 path cannot run N=256 K=512 group_size=64")


# --------------------------------------------- overrides reach the C++ callers


def test_policy_overrides_reach_the_apply_ops(clean_env):
    clean_env()
    x, w_q, w_s, b = real_w4(3, 2048, 512, 128)
    ov = Override("strix", COMPOSITE)
    ov.replace("w4_skinny_cfg", lambda m, n: 99)
    try:
        assert OPS.linear_w4a16_choose(x, w_q, w_s, b, 40, 128) == ("w4a16_skinny_gemm", 99)
        calls, _ = run_new("linear_w4a16", (x, w_q, w_s, b, 40, 128))
    finally:
        ov.undo()
    assert [c[0] for c in calls] == ["w4a16_skinny_gemm"]
    assert dict(calls[0][1])["cfg"] == 99
    assert OPS.linear_w4a16_choose(x, w_q, w_s, b, 40, 128) == ("w4a16_skinny_gemm", 1)

    # the W8 stream gate: 12 rows take the stream op with the built-in default
    # environment, and an override at COMPOSITE forces w8a16_dequant instead
    x, w_q, w_s, b = real_w8(12, 256, 1024, 128)
    assert OPS.linear_w8a16_choose(x, w_q, w_s, b, 40, 128) == ("w8a16_stream_gemm", -1)
    ov = Override("strix", COMPOSITE)
    ov.wrap("w8a16_stream_ok", lambda orig, m, g, xb, sb: False)
    try:
        assert OPS.linear_w8a16_choose(x, w_q, w_s, b, 40, 128)[0] == "w8a16_dequant"
    finally:
        ov.undo()
    assert OPS.linear_w8a16_choose(x, w_q, w_s, b, 40, 128) == ("w8a16_stream_gemm", -1)

    # the W4 stream gate, which takes tensors: an override at the backend key
    x, w_q, w_s, b = real_w4(9, 2048, 512, 128)
    assert OPS.linear_w4a16_choose(x, w_q, w_s, b, 40, 128)[0] == "w4a16_stream_gemm"
    ov = Override("strix", "CPU")
    ov.replace("w4a16_stream_ok", lambda *a: False)
    try:
        assert OPS.linear_w4a16_choose(x, w_q, w_s, b, 40, 128)[0] == "w4a16_skinny_gemm"
    finally:
        ov.undo()


def test_kernel_overrides_reach_the_apply_ops():
    # the C++ calls kernels through the dispatcher: a replaced kernel is what
    # runs, and undo() brings the previous one back (test_w8a16_apply_* above
    # run every kernel through this)
    x, w_q, w_s, b = real_w8(2, 256, 1024, 128)
    seen = []
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm", lambda *a: (seen.append(a), a[1].new_empty((2, 256)))[1])
    try:
        out = OPS.linear_w8a16(x, w_q, w_s, b, 40, 128)
    finally:
        ov.undo()
    assert len(seen) == 1 and seen[0][4:] == (40, 128) and out.shape == (2, 256)
    with pytest.raises(NotImplementedError):  # no CPU kernel again
        OPS.linear_w8a16(x, w_q, w_s, b, 40, 128)


# ------------------------------------------------------------------- the scale cache


def test_scales_cache(clean_env):
    OPS.w8a8_scales_cache(True)
    n, k = 256, 1024
    w_q = mt((n, k), U8)
    w_s = mt((n, k // 128), BF16)
    a = OPS.w8a8_scales(w_q, w_s, 128, None, [128])
    OPS.w8a8_scales(w_q, w_s, 128, None, [128])
    assert a is not None and a.shape == (k // 128, n) and a.dtype == F32
    hits, misses, entries = OPS.w8a8_scales_cache(False)
    assert (hits, misses, entries) == (1, 1, 1)
    assert OPS.w8a8_scales(w_q, w_s, 64, None, [128]) is None
    assert OPS.w8a8_scales(w_q, mt((n,), BF16), 0, None, [128]) is not None
    for gone in ("_w8a8_scales", "_w4_stream_ok", "_W8A8_PREP"):
        assert not hasattr(linear, gone), gone
    OPS.w8a8_scales_cache(True)


def test_pack_alias_is_the_op():
    g = torch.Generator().manual_seed(0)
    for n, k in [(8, 1024), (8, 1000), (3, 2048)]:
        w = torch.randint(0, 256, (n, k), dtype=torch.int32, generator=g)
        got, want = linear._pack_w8_rows(w), legacy.load("linear")._pack_w8_rows(w)
        assert got.shape == want.shape and got.stride() == want.stride()
        assert got.untyped_storage().nbytes() == want.untyped_storage().nbytes()
        assert torch.equal(got, want)


def test_constants_match_legacy():
    L = legacy.load("linear")
    for name in ("MAX_SKINNY_BATCH_SIZE", "W4_SKINNY_MAX_ROWS", "W4_STREAM_MAX_ROWS",
                 "W4_STREAM_MIN_N"):
        assert getattr(linear, name) == getattr(L, name), name


def test_aliases_run_the_ops(clean_env):
    x, w_q, w_s, b = real_w4(3, 2048, 512, 128)
    calls, _ = run_new("linear_w4a16", (x, w_q, w_s, b, 40, 128))
    ov = Override("strix", "CPU")
    rec = make_recorder(())
    for name in W4_KERNELS:
        ov.replace(name, getattr(rec, name))
    try:
        out = linear._w4_apply_impl(x, w_q, w_s, b, 40, 128)
    finally:
        ov.undo()
    assert out.shape == (3, 2048) and [c[0] for c in rec.calls] == ["w4a16_skinny_gemm"]
    assert [c[0] for c in calls] == ["w4a16_skinny_gemm"]


# ------------------------------------------------------------------------- Meta


@pytest.mark.parametrize("op", ["linear_w8a16", "linear_w4a16"])
def test_meta_kernel_and_no_python_fake(op):
    q = f"strix::{op}"
    assert torch._C._dispatch_has_kernel_for_dispatch_key(q, "Meta")
    entry = torch._library.simple_registry.singleton.find(q)
    assert entry.fake_impl.kernel is None, f"{q} has a Python fake"
    assert not hasattr(torch.ops.vllm, "strix_w8a16_apply")
    assert not hasattr(torch.ops.vllm, "strix_w4a16_apply")


@pytest.mark.parametrize("dtype", [BF16, FP16])
def test_meta_symbolic_m(dtype):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import (
        DimDynamic, ShapeEnv, StatelessSymbolicContext)

    env = ShapeEnv()
    mode = FakeTensorMode(shape_env=env)
    probe = mode.from_tensor(
        torch.empty(37, 1, device=META),
        symbolic_context=StatelessSymbolicContext(
            dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC]))
    m = probe.shape[0]
    assert isinstance(m, torch.SymInt)
    L = legacy.load("linear")
    with mode:
        x = torch.empty((m, 512), dtype=dtype)
        w8, s8 = torch.empty((256, 512), dtype=U8), torch.empty((256,), dtype=dtype)
        w4, s4 = torch.empty((256, 256), dtype=U8), torch.empty((256, 4), dtype=dtype)
        guards = len(env.guards)
        for got in (OPS.linear_w8a16(x, w8, s8, None, 40, 0),
                    OPS.linear_w4a16(x, w4, s4, None, 40, 128),
                    OPS.linear_w8a16(x, w8, s8, torch.empty(256, dtype=dtype), 40, 0)):
            want = L._apply_fake(x, w8, s8, None, 40, 0)
            assert [str(s) for s in got.shape] == [str(s) for s in want.shape] == [str(m), "256"]
            assert got.dtype == want.dtype == dtype and got.stride()[1] == 1
            assert str(got.stride()[0]) == "256"
        assert len(env.guards) == guards, "a Meta kernel guarded on M"


@pytest.mark.parametrize("op", ["linear_w8a16", "linear_w4a16"])
def test_compile_dynamic_no_recompile(op):
    def fn_w8(x, w, s):
        return OPS.linear_w8a16(x, w, s, None, 40, 128) + 1

    def fn_w4(x, w, s):
        return OPS.linear_w4a16(x, w, s, None, 40, 128) + 1

    fn = fn_w8 if op == "linear_w8a16" else fn_w4

    torch._dynamo.reset()
    k = 512
    wshape = (256, k) if op == "linear_w8a16" else (256, k // 2)
    compiled = torch.compile(fn, backend="aot_eager", dynamic=True, fullgraph=True)

    def make(m):
        return mt((m, k), BF16), mt(wshape, U8), mt((256, k // 128), BF16)

    out = compiled(*make(5))
    assert out.shape == (5, 256)
    with torch._dynamo.config.patch(error_on_recompile=True):
        for m in (9, 33, 1024):
            assert compiled(*make(m)).shape == (m, 256)
    torch._dynamo.reset()


# ----------------------------------------------- the vLLM kernel classes, at load


def _cu(monkeypatch):
    import vllm.utils.platform_utils as pu

    monkeypatch.setattr(pu, "num_compute_units", lambda: 40)


def test_register_adds_no_vllm_ops_and_classes_take_the_ops(clean_env, monkeypatch):
    pytest.importorskip("vllm")
    import vllm.model_executor.kernels.linear as linear_kernels
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
        MPLinearLayerConfig)
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        pack_quantized_values_into_int32)
    from vllm.platforms import PlatformEnum
    from vllm.scalar_type import scalar_types

    _cu(monkeypatch)
    linear.register()
    classes = {c.__name__: c for c in linear_kernels._POSSIBLE_KERNELS[PlatformEnum.ROCM]}
    assert {"StrixW8A16LinearKernel", "StrixW4A16LinearKernel"} <= set(classes)
    assert not hasattr(torch.ops.vllm, "strix_w8a16_apply")
    assert not hasattr(torch.ops.vllm, "strix_w4a16_apply")
    rocm = linear_kernels._POSSIBLE_KERNELS[PlatformEnum.ROCM]
    assert {c.__name__ for c in rocm[:2]} == {"StrixW4A16LinearKernel", "StrixW8A16LinearKernel"}

    # W8A16 layer as compressed-tensors hands it over (packed int32 along K)
    n, k, m = 256, 1024, 3
    cls = classes["StrixW8A16LinearKernel"]
    c = MPLinearLayerConfig(full_weight_shape=(k, n), partition_weight_shape=(k, n),
                            weight_type=scalar_types.uint8b128, act_type=BF16, group_size=128,
                            zero_points=False)
    assert cls.can_implement(c)[0]
    kernel = cls(c, "weight_packed", "weight_scale")
    g = torch.Generator().manual_seed(0)
    w_i32 = torch.randint(0, 256, (n, k), dtype=torch.int32, generator=g)
    layer = torch.nn.Module()
    layer.weight_packed = torch.nn.Parameter(
        pack_quantized_values_into_int32(w_i32, scalar_types.uint8b128, packed_dim=1),
        requires_grad=False)
    layer.weight_packed.input_dim, layer.weight_packed.output_dim = 1, 0
    layer.weight_packed.packed_dim = 1
    layer.weight_scale = torch.nn.Parameter(
        (torch.rand(n, k // 128, generator=g) * 0.01 + 1e-4).to(BF16), requires_grad=False)
    layer.weight_scale.input_dim, layer.weight_scale.output_dim = 1, 0
    kernel.process_weights_after_loading(layer)
    want = torch.ops.strix.pack_w8_rows(w_i32)
    assert torch.equal(layer.weight_packed, want) and layer.weight_packed.stride() == want.stride()
    assert kernel._cu_count == 40

    x = torch.randn(2, m - 1, k, generator=g).to(BF16)
    seen = []
    ov = Override("strix", "CPU")
    ov.replace("w8a16_skinny_gemm",
               lambda *a: (seen.append(a), a[1].new_empty((a[1].size(0), a[0].size(0))))[1])
    try:
        out = kernel.apply_weights(layer, x)
    finally:
        ov.undo()
    assert out.shape == (2, m - 1, n) and len(seen) == 1
    in_a, in_b, in_scale, bias, cu, group = seen[0]
    assert in_a is not None and in_b.shape == (2 * (m - 1), k) and bias is None and (cu, group) == (40, 128)
