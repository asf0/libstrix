# SPDX-License-Identifier: GPL-3.0-only
"""The Inkling 2 Mini HIP MoE family op (csrc/dispatch/inkling2_moe.cpp) on
the CPU: the path policy (inkling2_moe_choose) over batch sizes, formats and
the STRIX_DISABLE / STRIX_INKLING2_* switches; the kernels each path calls
and with what (the kernels replaced at the CPU key by a recorder); the Meta
kernel under a symbolic token count; the schemas and registry rows of the
kernel ops. The kernels themselves: tests/test_inkling_moe_gpu.py."""

from __future__ import annotations

import pytest
import strix  # noqa: F401  (loads _C.so)
import torch

from test_meta_ops import Sym

OPS = torch.ops.strix
H, I, E, TOPK = 2304, 1152, 128, 8
KERNELS = ["inkling_moe_route", "inkling_moe_combine", "inkling_moe_gemv", "inkling_moe_gemm",
           "inkling_moe_decode"]
CIRU = ["nvfp4_moe_wmma", "mxfp8_moe_wmma"]
# The kernel schemas live in the kernel library (csrc/torch_ops.cpp). The CPU
# harness (.py2cpp/run_tests_cpu.sh) pairs the dispatch-only build with the
# 0.2.0 image's kernel library, which predates them: the recorder tests run
# with a full build (any machine; they never launch a kernel).
needs_kernel_ops = pytest.mark.skipif(
    not all(torch._C._dispatch_has_kernel_for_dispatch_key(f"strix::{k}", "Meta") and
            hasattr(OPS, k) for k in KERNELS),
    reason="kernel library without the inkling_moe_* schemas (CPU harness: 0.2.0 image)")


def _tile(tokens):
    """vllm.models.inkling2.amd.ops.triton_bmm's tile per token count."""
    for max_tokens, tile in ((128, 16), (384, 32), (768, 64), (4096, 128)):
        if tokens <= max_tokens:
            return tile
    return 256


def _max_ctas(tokens, tile):
    rows = tokens * TOPK
    return min(E, rows) + (rows - min(E, rows)) // tile


@pytest.fixture
def env(monkeypatch):
    for v in ("STRIX_DISABLE", "STRIX_ENABLE", "STRIX_INKLING2_GEMV_MAX_TOKENS",
              "STRIX_INKLING2_GEMM_CFG"):
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


def same(a, b):
    """The same tensor (the recorder gets fresh Python wrappers)."""
    return a is not None and b is not None and a.data_ptr() == b.data_ptr() and (
        a.shape == b.shape)


def choose(tokens, mxfp8=False, scales_ok=True, tile=None):
    return tuple(OPS.inkling2_moe_choose(tokens, tile or _tile(tokens), mxfp8, scales_ok))


# ---- policy -------------------------------------------------------------------------


@pytest.mark.parametrize("mxfp8", [False, True])
def test_default_paths(env, mxfp8):
    for t in (1, 2, 8, 16, 33, 64):  # the pieces: the decode kernel is opt-in
        assert choose(t, mxfp8) == ("inkling_moe_gemv", 0)
    # cfg by tile: NVFP4 1 up to 64-row tiles (768 tokens), 2 for 128-row tiles,
    # 3 from 256 (4097 tokens); MXFP8 always 2.
    for t, cfg in ((65, 1), (128, 1), (129, 1), (384, 1), (385, 1), (768, 1), (769, 2),
                   (2048, 2), (4096, 2), (4097, 3), (8192, 3)):
        assert choose(t, mxfp8) == ("inkling_moe_gemm", 2 if mxfp8 else cfg), t


def test_switches(env):
    env.setenv("STRIX_ENABLE", "inkling2_moe_decode")
    assert choose(1) == ("inkling_moe_decode", 0)
    assert choose(64) == ("inkling_moe_decode", 0)
    assert choose(65) == ("inkling_moe_gemm", 1)
    env.setenv("STRIX_DISABLE", "inkling2_moe_decode")  # off wins
    assert choose(1) == ("inkling_moe_gemv", 0)
    assert choose(64) == ("inkling_moe_gemv", 0)
    env.setenv("STRIX_DISABLE", "inkling2_moe_gemm_v2")
    assert choose(8) == ("inkling_moe_decode", 0)
    assert choose(100) == ("inkling_moe_gemv", 0)  # 16-row tiles: the GEMV
    assert choose(200) == ("triton", 0)  # 32-row tiles: no CIRU kernel
    assert choose(500) == ("nvfp4_moe_wmma", 0)
    assert choose(500, mxfp8=True) == ("mxfp8_moe_wmma", 0)
    for off in ("inkling2_moe_hip", "all", "x,inkling2_moe_hip"):
        env.setenv("STRIX_DISABLE", off)
        assert choose(1) == ("triton", 0) and choose(5000) == ("triton", 0)
    env.setenv("STRIX_DISABLE", "")
    env.setenv("STRIX_INKLING2_GEMV_MAX_TOKENS", "128")
    assert choose(100) == ("inkling_moe_gemv", 0)
    assert choose(129) == ("inkling_moe_gemm", 1)
    env.setenv("STRIX_INKLING2_GEMV_MAX_TOKENS", "8")  # never below the decode bound
    env.setenv("STRIX_DISABLE", "inkling2_moe_decode")
    assert choose(64) == ("inkling_moe_gemv", 0)
    env.setenv("STRIX_DISABLE", "")
    env.setenv("STRIX_ENABLE", "")
    env.setenv("STRIX_INKLING2_GEMM_CFG", "2")
    assert choose(2048) == ("inkling_moe_gemm", 2) and choose(200) == ("inkling_moe_gemm", 2)
    env.setenv("STRIX_INKLING2_GEMM_CFG", "")
    assert choose(2048) == ("inkling_moe_gemm", 2) and choose(200) == ("inkling_moe_gemm", 1)


def test_mxfp8_scales_outside_the_wmma_range(env):
    assert choose(8, mxfp8=True, scales_ok=False) == ("inkling_moe_gemv", 0)
    assert choose(100, mxfp8=True, scales_ok=False) == ("inkling_moe_gemv", 0)
    assert choose(300, mxfp8=True, scales_ok=False) == ("triton", 0)
    assert choose(3000, mxfp8=True, scales_ok=False) == ("triton", 0)
    assert choose(3000, mxfp8=False, scales_ok=False) == ("inkling_moe_gemm", 2)
    assert choose(0) == ("triton", 0)


# ---- the kernels each path calls ----------------------------------------------------


class Recorder:
    """The HIP kernels replaced at the CPU key: each call's op and arguments."""

    def __init__(self):
        self.calls = []
        self.lib = torch.library.Library("strix", "IMPL")
        for op in KERNELS + CIRU:
            self.lib.impl(op, self._fn(op), "CPU")

    def _fn(self, op):
        schema = getattr(OPS, op).default._schema

        def fn(*args, **kwargs):
            # Python kernels get trailing defaulted arguments dropped: put
            # the schema defaults back so positions are stable.
            full = list(args)
            for a in schema.arguments[len(args):]:
                full.append(kwargs.get(a.name, a.default_value))
            self.calls.append((op, tuple(full), kwargs))

        return fn

    def ops(self):
        return [c[0] for c in self.calls]

    def close(self):
        self.lib._destroy()


@pytest.fixture
def rec():
    r = Recorder()
    yield r
    r.close()


def _layer(fmt):
    if fmt == "nvfp4":
        w = dict(
            w13=torch.zeros(E, 2 * I, H // 2, dtype=torch.uint8),
            w13_s=torch.zeros(E, 2 * I, H // 16, dtype=torch.uint8).view(torch.float8_e4m3fn),
            w2=torch.zeros(E, H, I // 2, dtype=torch.uint8),
            w2_s=torch.zeros(E, H, I // 16, dtype=torch.uint8).view(torch.float8_e4m3fn),
            w13_amax=torch.ones(E), w13_den=torch.ones(1), w2_amax=torch.ones(E),
            w2_den=torch.ones(1),
        )
    else:
        w = dict(
            w13=torch.zeros(E, 2 * I, H, dtype=torch.uint8).view(torch.float8_e4m3fn),
            w13_s=torch.zeros(E, 2 * I, H // 32, dtype=torch.uint8),
            w2=torch.zeros(E, H, I, dtype=torch.uint8).view(torch.float8_e4m3fn),
            w2_s=torch.zeros(E, H, I // 32, dtype=torch.uint8),
            w13_amax=None, w13_den=None, w2_amax=None, w2_den=None,
        )
    return w


def _call(tokens, fmt="nvfp4", scales_ok=True):
    w = _layer(fmt)
    tile = _tile(tokens)
    x = torch.zeros(tokens, H, dtype=torch.bfloat16)
    out = OPS.inkling2_moe(
        x, torch.zeros(E, H, dtype=torch.bfloat16), torch.zeros(E),
        torch.tensor([0, E], dtype=torch.int32), torch.zeros(E, dtype=torch.int32),
        torch.zeros(1024, dtype=torch.int32), None, w["w13"], w["w13_s"], w["w13_amax"],
        w["w13_den"], w["w2"], w["w2_s"], w["w2_amax"], w["w2_den"], TOPK, 8.0, 4.0, 25.0, tile,
        _max_ctas(tokens, tile), scales_ok,
    )
    assert out.shape == (tokens, H) and out.dtype == torch.bfloat16
    return tile


@needs_kernel_ops
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_decode_is_one_launch(env, rec, fmt):
    env.setenv("STRIX_ENABLE", "inkling2_moe_decode")
    tile = _call(8, fmt)
    assert rec.ops() == ["inkling_moe_decode"]
    args = rec.calls[0][1]
    assert args[16:] == (TOPK, 8.0, 4.0, 25.0, tile, _max_ctas(8, tile), 0)


@needs_kernel_ops
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_gemv_pieces(env, rec, fmt):
    env.setenv("STRIX_DISABLE", "inkling2_moe_decode")
    tile = _call(8, fmt)
    assert rec.ops() == ["inkling_moe_route", "inkling_moe_gemv", "inkling_moe_gemv"]
    route, w13, w2 = (c[1] for c in rec.calls)
    assert route[12] is None  # no fp16 copy for the GEMV
    src2dst, gammas, row_token = route[0], route[1], route[4]
    assert same(w13[9], gammas) and same(w13[12], row_token) and w13[13] is None  # SwiGLU, gather
    assert w2[9] is None and same(w2[13], src2dst) and w2[14] is not None  # combine epilogue
    assert same(w2[1], w13[0]) and w13[0].dtype == torch.bfloat16
    assert w13[7:9] == (_max_ctas(8, tile), tile)


@needs_kernel_ops
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [100, 2048])
def test_gemm_path(env, rec, fmt, tokens):
    tile = _call(tokens, fmt)
    assert rec.ops() == ["inkling_moe_route", "inkling_moe_gemm", "inkling_moe_gemm"]
    route, w13, w2 = (c[1] for c in rec.calls)
    x16 = route[12]
    assert x16 is not None and x16.dtype == torch.float16 and x16.shape == (tokens, H)
    assert same(w13[1], x16) and same(w13[12], route[4])  # fp16 token rows through row_token
    assert w13[0].dtype == torch.float16 and same(w2[1], w13[0])  # fp16 SwiGLU rows into w2
    cfg = 2 if fmt == "mxfp8" or 64 < tile < 256 else 1 if tile <= 64 else 3
    assert w13[13] == cfg and w2[13] == cfg
    assert w2[14] is not None and w2[15] is not None and w2[16] is not None  # fused combine

    rec.calls.clear()
    env.setenv("STRIX_DISABLE", "inkling2_moe_combine")
    _call(tokens, fmt)
    assert rec.ops() == ["inkling_moe_route", "inkling_moe_gemm", "inkling_moe_gemm",
                         "inkling_moe_combine"]
    route, w13, w2, comb = (c[1] for c in rec.calls)
    assert same(comb[1], w2[0]) and same(comb[2], route[0]) and comb[3] == TOPK


@needs_kernel_ops
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_ciru_path(env, rec, fmt):
    env.setenv("STRIX_DISABLE", "inkling2_moe_gemm_v2")
    _call(2048, fmt)
    k = f"{fmt}_moe_wmma"
    assert rec.ops() == ["inkling_moe_route", k, k, "inkling_moe_combine"]
    route, w13 = rec.calls[0][1], rec.calls[1][1]
    assert route[12] is None and w13[0].dtype == torch.bfloat16


@needs_kernel_ops
def test_triton_batch_raises(env, rec):
    env.setenv("STRIX_DISABLE", "inkling2_moe_hip")
    with pytest.raises(RuntimeError, match="no HIP path"):
        _call(8)
    assert rec.ops() == []


# ---- Meta and schemas ---------------------------------------------------------------


def test_meta_keeps_tokens_symbolic():
    sym = Sym()
    T = sym.T
    w = dict(
        w13=T((E, 2 * I, H // 2), torch.uint8), w13_s=T((E, 2 * I, H // 16), torch.float8_e4m3fn),
        w2=T((E, H, I // 2), torch.uint8), w2_s=T((E, H, I // 16), torch.float8_e4m3fn),
    )
    before = sym.state()
    with sym.mode:
        out = OPS.inkling2_moe(
            T((sym.m, H), torch.bfloat16), T((E, H), torch.bfloat16), T((E,), torch.float32),
            T((2,), torch.int32), T((E,), torch.int32), T((1024,), torch.int32), None, w["w13"],
            w["w13_s"], T((E,), torch.float32), T((1,), torch.float32), w["w2"], w["w2_s"],
            T((E,), torch.float32), T((1,), torch.float32), TOPK, 8.0, 4.0, 25.0, 16, 152, True,
        )
    assert str(out.shape[0]) == str(sym.m) and out.shape[1] == H and out.dtype == torch.bfloat16
    assert sym.state() == before, "the Meta kernel added a guard"


@needs_kernel_ops
@pytest.mark.parametrize("op", KERNELS + ["inkling2_moe"])
def test_meta_kernel_registered(op):
    assert torch._C._dispatch_has_kernel_for_dispatch_key(f"strix::{op}", "Meta")


@needs_kernel_ops
def test_kernel_ops_in_registry():
    names = {k["name"] for k in strix.kernels()}
    assert set(KERNELS) <= names
    ops = {k["name"]: k["op"] for k in strix.kernels() if k["name"] in KERNELS}
    # The registry op of each kernel is its STRIX_DISABLE switch.
    assert ops == {
        "inkling_moe_route": "inkling2_moe_hip",
        "inkling_moe_combine": "inkling2_moe_hip",
        "inkling_moe_gemv": "inkling2_moe_hip",
        "inkling_moe_gemm": "inkling2_moe_gemm_v2",
        "inkling_moe_decode": "inkling2_moe_decode",
    }
