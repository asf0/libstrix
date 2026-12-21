# SPDX-License-Identifier: GPL-3.0-only
"""The Inkling 2 Mini HIP loop-blend family op (csrc/dispatch/inkling2_loop.cpp)
on the CPU: the path policy (inkling2_loop_choose) over batch sizes and the
STRIX_DISABLE / STRIX_INKLING2_LOOP_{SPLIT,HIP,BIG}_{MIN,MAX}_TOKENS switches,
the kernel calls (the kernels replaced at the CPU key by recorders), the
Python dispatcher's choice, the Meta kernels under a symbolic token count and
the registry rows. The kernels themselves: tests/test_inkling_loop_gpu.py."""

from __future__ import annotations

import pytest
import strix  # noqa: F401  (loads _C.so)
import torch

from test_meta_ops import Sym

OPS = torch.ops.strix
D, R = 2304, 64
SPLIT = "inkling_loop_split"
KERNEL = "inkling_loop_blend"
BIG = "inkling_loop_big"
PAIR_NORM = "inkling_pair_rms_norm"
BLEND_NORM = "inkling_blend_rms_norm"
needs_kernel_ops = pytest.mark.skipif(
    not (hasattr(OPS, KERNEL) and hasattr(OPS, SPLIT) and
         torch._C._dispatch_has_kernel_for_dispatch_key(f"strix::{KERNEL}", "Meta") and
         torch._C._dispatch_has_kernel_for_dispatch_key(f"strix::{SPLIT}", "Meta")),
    reason="kernel library without the inkling_loop_blend / inkling_loop_split schemas")
needs_big_ops = pytest.mark.skipif(
    not (hasattr(OPS, BIG) and
         torch._C._dispatch_has_kernel_for_dispatch_key(f"strix::{BIG}", "Meta")),
    reason="kernel library without the inkling_loop_big schema")


@pytest.fixture
def env(monkeypatch):
    for v in ("STRIX_DISABLE", "STRIX_ENABLE",
              "STRIX_INKLING2_LOOP_SPLIT_MIN_TOKENS", "STRIX_INKLING2_LOOP_SPLIT_MAX_TOKENS",
              "STRIX_INKLING2_LOOP_HIP_MIN_TOKENS", "STRIX_INKLING2_LOOP_HIP_MAX_TOKENS",
              "STRIX_INKLING2_LOOP_BIG_MIN_TOKENS", "STRIX_INKLING2_LOOP_BIG_MAX_TOKENS"):
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


def test_default_paths(env):
    assert OPS.inkling2_loop_choose(0) == "unfused"
    for t in (1, 2, 3, 4):
        assert OPS.inkling2_loop_choose(t) == SPLIT
    for t in (5, 8, 16, 32, 64):
        assert OPS.inkling2_loop_choose(t) == KERNEL
    for t in (65, 96, 128, 160, 192):
        assert OPS.inkling2_loop_choose(t) == "unfused"
    for t in (193, 256, 384, 2048, 8192):
        assert OPS.inkling2_loop_choose(t) == BIG


def test_switches(env):
    env.setenv("STRIX_DISABLE", "inkling2_loop_hip")
    for t in (1, 4, 8, 64, 256):
        assert OPS.inkling2_loop_choose(t) == "unfused"
    env.setenv("STRIX_DISABLE", "all")
    for t in (1, 4, 8, 64, 256):
        assert OPS.inkling2_loop_choose(t) == "unfused"

    env.setenv("STRIX_DISABLE", "inkling2_loop_split")
    assert OPS.inkling2_loop_choose(2) == "unfused"
    assert OPS.inkling2_loop_choose(8) == KERNEL
    assert OPS.inkling2_loop_choose(256) == BIG

    env.setenv("STRIX_DISABLE", "inkling2_loop_blend")
    assert OPS.inkling2_loop_choose(2) == SPLIT
    assert OPS.inkling2_loop_choose(8) == "unfused"
    assert OPS.inkling2_loop_choose(256) == BIG

    env.setenv("STRIX_DISABLE", "inkling2_loop_big")
    assert OPS.inkling2_loop_choose(2) == SPLIT
    assert OPS.inkling2_loop_choose(8) == KERNEL
    assert OPS.inkling2_loop_choose(256) == "unfused"

    env.delenv("STRIX_DISABLE")
    # Split cap is 16, blend cap is 64, split takes priority over blend where they overlap.
    env.setenv("STRIX_INKLING2_LOOP_SPLIT_MAX_TOKENS", "32")
    assert OPS.inkling2_loop_choose(16) == SPLIT
    assert OPS.inkling2_loop_choose(17) == KERNEL
    env.setenv("STRIX_INKLING2_LOOP_SPLIT_MAX_TOKENS", "2")
    assert OPS.inkling2_loop_choose(3) == "unfused"
    env.setenv("STRIX_INKLING2_LOOP_HIP_MIN_TOKENS", "1")
    assert OPS.inkling2_loop_choose(2) == SPLIT
    assert OPS.inkling2_loop_choose(3) == KERNEL
    env.setenv("STRIX_INKLING2_LOOP_HIP_MAX_TOKENS", "128")
    assert OPS.inkling2_loop_choose(64) == KERNEL
    assert OPS.inkling2_loop_choose(65) == "unfused"
    env.setenv("STRIX_INKLING2_LOOP_BIG_MIN_TOKENS", "65")
    assert OPS.inkling2_loop_choose(64) == KERNEL
    assert OPS.inkling2_loop_choose(65) == BIG
    env.setenv("STRIX_INKLING2_LOOP_BIG_MAX_TOKENS", "384")
    assert OPS.inkling2_loop_choose(384) == BIG
    assert OPS.inkling2_loop_choose(385) == "unfused"
    env.setenv("STRIX_INKLING2_LOOP_BIG_MIN_TOKENS", "0")
    assert OPS.inkling2_loop_choose(0) == "unfused"
    assert OPS.inkling2_loop_choose(1) == SPLIT
    env.setenv("STRIX_INKLING2_LOOP_BIG_MAX_TOKENS", "0")
    assert OPS.inkling2_loop_choose(256) == "unfused"


def _inputs(streams, tokens, broadcast=False):
    if broadcast:
        dest = torch.zeros((1, tokens, D)).expand(streams, -1, -1)
        norm = torch.zeros((1, D), dtype=torch.bfloat16).expand(streams, -1)
    else:
        dest = torch.zeros((streams, tokens, D))
        norm = torch.zeros((streams, D), dtype=torch.bfloat16)
    return dict(
        dest=dest, message=torch.zeros((streams, tokens, D)),
        down=torch.zeros((streams, R, 2 * D), dtype=torch.bfloat16),
        up=torch.zeros((streams, 2 * D, R), dtype=torch.bfloat16), norm=norm,
        ws=torch.zeros(512, dtype=torch.int32),
    )


class Recorder:
    def __init__(self, kernel=KERNEL):
        self.calls = []
        self.lib = torch.library.Library("strix", "IMPL")
        schema = getattr(OPS, kernel).default._schema

        def fn(*args, **kwargs):
            full = list(args)
            for a in schema.arguments[len(args):]:
                full.append(kwargs.get(a.name, a.default_value))
            self.calls.append(tuple(full))

        self.lib.impl(kernel, fn, "CPU")

    def close(self):
        self.lib._destroy()


@pytest.fixture
def rec_split():
    r = Recorder(SPLIT)
    yield r
    r.close()


@pytest.fixture
def rec():
    r = Recorder()
    yield r
    r.close()


@pytest.fixture
def rec_big():
    r = Recorder(BIG)
    yield r
    r.close()


@needs_kernel_ops
@pytest.mark.parametrize("streams,broadcast", [(3, True), (1, False)])
def test_split_kernel_call(env, rec_split, rec, streams, broadcast):
    i = _inputs(streams, 2, broadcast)
    out = OPS.inkling2_loop_blend(i["dest"], i["message"], i["down"], i["up"], i["norm"], i["ws"],
                                  1e-5)
    assert out.shape == (streams, 2, D) and out.dtype == torch.bfloat16 and out.is_contiguous()
    assert rec.calls == [] and len(rec_split.calls) == 1
    o, ws, dest, message, down, up, norm, pair_eps, norm_eps = rec_split.calls[0]
    assert o.data_ptr() == out.data_ptr() and ws.data_ptr() == i["ws"].data_ptr()
    assert dest.data_ptr() == i["dest"].data_ptr() and dest.stride(0) == i["dest"].stride(0)
    assert message.data_ptr() == i["message"].data_ptr()
    assert norm.stride(0) == i["norm"].stride(0)
    assert pair_eps == pytest.approx(1e-6) and norm_eps == pytest.approx(1e-5)


@needs_kernel_ops
@pytest.mark.parametrize("streams,broadcast", [(3, True), (1, False)])
def test_one_kernel_call(env, rec_split, rec, streams, broadcast):
    i = _inputs(streams, 8, broadcast)
    out = OPS.inkling2_loop_blend(i["dest"], i["message"], i["down"], i["up"], i["norm"], i["ws"],
                                  1e-5)
    assert out.shape == (streams, 8, D) and out.dtype == torch.bfloat16 and out.is_contiguous()
    assert rec_split.calls == [] and len(rec.calls) == 1
    o, ws, dest, message, down, up, norm, pair_eps, norm_eps, grid = rec.calls[0]
    assert o.data_ptr() == out.data_ptr() and ws.data_ptr() == i["ws"].data_ptr()
    assert dest.data_ptr() == i["dest"].data_ptr() and dest.stride(0) == i["dest"].stride(0)
    assert message.data_ptr() == i["message"].data_ptr()
    assert norm.stride(0) == i["norm"].stride(0)
    assert pair_eps == pytest.approx(1e-6) and norm_eps == pytest.approx(1e-5) and grid == 0


@needs_kernel_ops
@needs_big_ops
@pytest.mark.parametrize("streams,broadcast", [(3, True), (1, False)])
def test_big_kernel_call(env, rec_split, rec, rec_big, streams, broadcast):
    i = _inputs(streams, 200, broadcast)
    out = OPS.inkling2_loop_blend(i["dest"], i["message"], i["down"], i["up"], i["norm"], i["ws"],
                                  1e-5)
    assert out.shape == (streams, 200, D) and out.dtype == torch.bfloat16 and out.is_contiguous()
    assert rec_split.calls == [] and rec.calls == [] and len(rec_big.calls) == 1
    o, dest, message, down, up, norm, pair_eps, norm_eps = rec_big.calls[0]
    assert o.data_ptr() == out.data_ptr()
    assert dest.data_ptr() == i["dest"].data_ptr() and dest.stride(0) == i["dest"].stride(0)
    assert message.data_ptr() == i["message"].data_ptr()
    assert down.data_ptr() == i["down"].data_ptr() and up.data_ptr() == i["up"].data_ptr()
    assert norm.stride(0) == i["norm"].stride(0)
    assert pair_eps == pytest.approx(1e-6) and norm_eps == pytest.approx(1e-5)


@needs_kernel_ops
def test_unfused_batch_raises(env, rec_split, rec, rec_big):
    i = _inputs(1, 65)
    with pytest.raises(RuntimeError, match="no HIP path"):
        OPS.inkling2_loop_blend(i["dest"], i["message"], i["down"], i["up"], i["norm"], i["ws"],
                                1e-5)
    env.setenv("STRIX_DISABLE", "inkling2_loop_big")
    i = _inputs(1, 256)
    with pytest.raises(RuntimeError, match="no HIP path"):
        OPS.inkling2_loop_blend(i["dest"], i["message"], i["down"], i["up"], i["norm"], i["ws"],
                                1e-5)
    env.setenv("STRIX_DISABLE", "inkling2_loop_hip")
    for t in (2, 10, 256):
        j = _inputs(1, t)
        with pytest.raises(RuntimeError, match="no HIP path"):
            OPS.inkling2_loop_blend(j["dest"], j["message"], j["down"], j["up"], j["norm"], j["ws"],
                                    1e-5)
    assert rec_split.calls == [] and rec.calls == [] and rec_big.calls == []


# ---- the Python dispatcher -------------------------------------------------------------


class _Layer:
    def __init__(self, streams):
        self.controller_down = torch.zeros((streams, R, 2 * D), dtype=torch.bfloat16)
        self.controller_gain_forget = torch.zeros((streams, 2 * D, R), dtype=torch.bfloat16)


@needs_kernel_ops
def test_python_blend_takes_hip(env, rec, monkeypatch):
    from strix_vllm.models.inkling2 import loop as L

    monkeypatch.setattr(L, "_HIP_WS", {})
    i = _inputs(3, 8, broadcast=True)
    layer = _Layer(4)
    out = L.blend(layer, slice(0, 3), i["dest"], i["message"], i["norm"], 1e-5)
    assert len(rec.calls) == 1 and out.shape == (3, 8, D)
    ws = rec.calls[0][1]
    assert ws.dtype == torch.int32 and ws.numel() == 512 and not ws.any()
    # The workspace is made once per device.
    L.blend(layer, slice(0, 3), i["dest"], i["message"], i["norm"], 1e-5)
    assert rec.calls[1][1].data_ptr() == ws.data_ptr()


def test_python_hip_usable_shapes(env):
    from strix_vllm.models.inkling2 import loop as L

    i = _inputs(1, 4)
    args = (i["dest"], i["message"], i["down"], i["up"], i["norm"])
    assert L.hip_usable(*args)
    env.setenv("STRIX_DISABLE", "inkling2_loop_hip")
    assert not L.hip_usable(*args)
    env.delenv("STRIX_DISABLE")
    mid = _inputs(1, 65)
    mid_args = tuple(mid[k] for k in ("dest", "message", "down", "up", "norm"))
    assert not L.hip_usable(*mid_args)
    big = _inputs(1, 200)
    big_args = tuple(big[k] for k in ("dest", "message", "down", "up", "norm"))
    assert L.hip_usable(*big_args)
    env.setenv("STRIX_DISABLE", "inkling2_loop_big")
    assert not L.hip_usable(*big_args)
    env.delenv("STRIX_DISABLE")
    # Hidden size past the fused kernels' 2304: HIP unfused.
    wide = 2560
    w = dict(dest=torch.zeros((1, 4, wide)), message=torch.zeros((1, 4, wide)),
             down=torch.zeros((1, R, 2 * wide), dtype=torch.bfloat16),
             up=torch.zeros((1, 2 * wide, R), dtype=torch.bfloat16),
             norm=torch.zeros((1, wide), dtype=torch.bfloat16))
    assert not L.hip_usable(*(w[k] for k in ("dest", "message", "down", "up", "norm")))
    # rank 32, an fp32 norm weight: HIP unfused.
    j = _inputs(1, 4)
    assert not L.hip_usable(j["dest"], j["message"], j["down"][:, :32], j["up"][..., :32],
                            j["norm"])
    assert not L.hip_usable(j["dest"], j["message"], j["down"], j["up"], j["norm"].float())


# ---- Meta and registry -----------------------------------------------------------------


def test_meta_keeps_tokens_symbolic():
    sym = Sym()
    T = sym.T
    before = sym.state()
    with sym.mode:
        out = OPS.inkling2_loop_blend(
            T((3, sym.m, D), torch.float32), T((3, sym.m, D), torch.float32),
            T((3, R, 2 * D), torch.bfloat16), T((3, 2 * D, R), torch.bfloat16),
            T((3, D), torch.bfloat16), T((512,), torch.int32), 1e-5,
        )
    assert out.shape[0] == 3 and str(out.shape[1]) == str(sym.m) and out.shape[2] == D
    assert out.dtype == torch.bfloat16
    assert sym.state() == before, "the Meta kernel added a guard"


@needs_kernel_ops
@pytest.mark.parametrize("op", [SPLIT, KERNEL, "inkling2_loop_blend", PAIR_NORM, BLEND_NORM])
def test_meta_kernel_registered(op):
    assert torch._C._dispatch_has_kernel_for_dispatch_key(f"strix::{op}", "Meta")


@needs_big_ops
def test_big_meta_kernel_registered():
    assert torch._C._dispatch_has_kernel_for_dispatch_key(f"strix::{BIG}", "Meta")


@needs_kernel_ops
def test_kernel_op_in_registry():
    rows = {k["name"]: k["op"] for k in strix.kernels()}
    assert rows.get(KERNEL) == "inkling2_loop_hip"
    assert rows.get(SPLIT) == "inkling2_loop_hip"
    assert rows.get(PAIR_NORM) == "inkling2_loop"
    assert rows.get(BLEND_NORM) == "inkling2_loop"


def test_big_kernel_op_in_registry():
    rows = {k["name"]: k for k in strix.kernels()}
    assert rows[BIG]["op"] == "inkling2_loop_big"
