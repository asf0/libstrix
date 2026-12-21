# SPDX-License-Identifier: GPL-3.0-only
"""The HIP Inkling 2 Mini loop blend family (csrc/loop/inkling_loop_blend.hip,
inkling_loop_split.hip, inkling_loop_norm.hip, the family op
csrc/dispatch/inkling2_loop.cpp) at Inkling 2 Mini's shapes (hidden 2304, rank
64, 3 broadcast streams or 1).

Tolerance (p4_parity.BF16_REORDER: rtol 2^-6 + 1e-2 rms): against the HIP
unfused path and an fp64 reference with the same bf16 roundings. The workspace
is left zeroed after every launch."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import p4_parity as P  # noqa: E402

D, R = 2304, 64
DEV = "cuda"
PAIR_EPS, NORM_EPS = 1e-6, 1e-5
TOKENS = (1, 2, 3, 4, 5, 8, 9, 15, 16, 17, 31, 33, 48, 49, 63, 64)


@pytest.fixture(scope="module")
def mods():
    from strix_vllm.models.inkling2 import loop as live

    return types.SimpleNamespace(live=live)


def _inputs(streams, tokens, seed=0):
    g = torch.Generator().manual_seed(seed)
    if streams == 3:  # local layers: one dest and norm weight for the three streams
        dest = torch.randn((1, tokens, D), generator=g).to(DEV).expand(3, -1, -1)
        norm = (torch.randn((1, D), generator=g) * 0.5 + 1).bfloat16().to(DEV).expand(3, -1)
    else:
        dest = torch.randn((streams, tokens, D), generator=g).to(DEV)
        norm = (torch.randn((streams, D), generator=g) * 0.5 + 1).bfloat16().to(DEV)
    return dict(
        dest=dest, norm=norm,
        message=(torch.randn((streams, tokens, D), generator=g) * 3).to(DEV),
        down=(torch.randn((streams, R, 2 * D), generator=g) * 0.02).bfloat16().to(DEV),
        up=(torch.randn((streams, 2 * D, R), generator=g) * 0.05).bfloat16().to(DEV),
    )


def _hip(i, grid=0, ws=None):
    m = i["message"]
    out = torch.empty(m.shape, dtype=torch.bfloat16, device=DEV)
    ws = torch.zeros(512, dtype=torch.int32, device=DEV) if ws is None else ws
    torch.ops.strix.inkling_loop_blend(out, ws, i["dest"], m, i["down"], i["up"], i["norm"],
                                       PAIR_EPS, NORM_EPS, grid)
    return out, ws


def _hip_split(i, ws=None):
    m = i["message"]
    out = torch.empty(m.shape, dtype=torch.bfloat16, device=DEV)
    ws = torch.zeros(512, dtype=torch.int32, device=DEV) if ws is None else ws
    torch.ops.strix.inkling_loop_split(out, ws, i["dest"], m, i["down"], i["up"], i["norm"],
                                       PAIR_EPS, NORM_EPS)
    return out, ws


def _reference(i):
    """fp64 with the kernels' bf16 roundings (pair, hidden, output)."""
    dest, msg = i["dest"].double(), i["message"].double()

    def rms(v, eps):
        return v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)

    pair = torch.cat([rms(dest, PAIR_EPS), rms(msg, PAIR_EPS)], -1).float().bfloat16().double()
    hidden = (pair @ i["down"].double().transpose(1, 2)).float().bfloat16().double()
    gf = hidden @ i["up"].double().transpose(1, 2)
    gain, forget = torch.tanh(gf[..., :D]), torch.tanh(gf[..., D:])
    x = (1 - forget) * dest + gain * msg
    return (rms(x, NORM_EPS) * i["norm"].double()[:, None, :]).float().bfloat16()


def _close(ref, got, what, tol=P.BF16_REORDER):
    rep = P.compare(ref, got, tol, name=what)
    assert rep.ok, str(rep)


@pytest.mark.parametrize("streams", [3, 1])
@pytest.mark.parametrize("tokens", TOKENS)
def test_against_reference(mods, streams, tokens):
    i = _inputs(streams, tokens, seed=tokens)
    got, ws = _hip(i)
    assert not ws.any(), "workspace left dirty"
    _close(_reference(i), got, f"blend vs fp64 s{streams} t{tokens}")
    sl = slice(0, streams)
    unfused = mods.live.blend_unfused(_Layer(i, sl), sl,
                                      i["dest"], i["message"], i["norm"], NORM_EPS)
    _close(unfused, got, f"blend vs hip unfused s{streams} t{tokens}", P.LOOP_BF16_HIDDEN)


@pytest.mark.parametrize("streams", [3, 1])
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 8, 16])
def test_split_against_reference(mods, streams, tokens):
    i = _inputs(streams, tokens, seed=10 + tokens)
    got, ws = _hip_split(i)
    assert not ws.any(), "workspace left dirty"
    _close(_reference(i), got, f"split vs fp64 s{streams} t{tokens}")
    sl = slice(0, streams)
    unfused = mods.live.blend_unfused(_Layer(i, sl), sl,
                                      i["dest"], i["message"], i["norm"], NORM_EPS)
    _close(unfused, got, f"split vs hip unfused s{streams} t{tokens}", P.LOOP_BF16_HIDDEN)


@pytest.mark.parametrize("tokens", [1, 7, 12, 64])
def test_same_bits_for_any_grid(tokens):
    i = _inputs(3, tokens, seed=100 + tokens)
    ref, ws = _hip(i, grid=0)
    for grid in (1, 2, 5, 37):
        got, _ = _hip(i, grid=grid, ws=ws)
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), grid
        assert not ws.any()


def test_batch_invariant():
    full = _inputs(3, 64, seed=21)
    ref, _ = _hip(full)
    for t in (1, 4, 5, 8, 9, 15, 16, 17, 31, 40, 48, 49, 63):  # path and WMMA M-tile boundaries
        part = dict(full, dest=full["dest"][:, :t], message=full["message"][:, :t].contiguous())
        got, _ = _hip(part)
        assert torch.equal(got.view(torch.int16), ref[:, :t].contiguous().view(torch.int16)), t


def test_streams_up_to_64():
    i = _inputs(64, 2, seed=7)
    got, ws = _hip(i)
    assert not ws.any()
    _close(_reference(i), got, "64 streams")


def test_cuda_graph_replay():
    i = _inputs(3, 2, seed=3)
    eager, ws = _hip(i)
    out = torch.empty_like(eager)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.ops.strix.inkling_loop_blend(out, ws, i["dest"], i["message"], i["down"], i["up"],
                                           i["norm"], PAIR_EPS, NORM_EPS, 0)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.strix.inkling_loop_blend(out, ws, i["dest"], i["message"], i["down"], i["up"],
                                           i["norm"], PAIR_EPS, NORM_EPS, 0)
    for _ in range(3):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), eager.view(torch.int16))
        assert not ws.any()


class _Layer:
    def __init__(self, i, streams):
        self.controller_down = torch.zeros((4, R, 2 * D), dtype=torch.bfloat16, device=DEV)
        self.controller_gain_forget = torch.zeros((4, 2 * D, R), dtype=torch.bfloat16, device=DEV)
        self.controller_down[streams] = i["down"]
        self.controller_gain_forget[streams] = i["up"]


@pytest.mark.parametrize("tokens,fn", [(2, _hip_split), (8, _hip), (40, _hip)])
def test_family_op_and_python_blend(mods, monkeypatch, tokens, fn):
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    for v in ("STRIX_INKLING2_LOOP_SPLIT_MIN_TOKENS", "STRIX_INKLING2_LOOP_SPLIT_MAX_TOKENS",
              "STRIX_INKLING2_LOOP_HIP_MIN_TOKENS", "STRIX_INKLING2_LOOP_HIP_MAX_TOKENS"):
        monkeypatch.delenv(v, raising=False)
    i = _inputs(3, tokens, seed=11)
    ref, _ = fn(i)
    ws = torch.zeros(512, dtype=torch.int32, device=DEV)
    fam = torch.ops.strix.inkling2_loop_blend(i["dest"], i["message"], i["down"], i["up"],
                                              i["norm"], ws, NORM_EPS)
    assert torch.equal(fam.view(torch.int16), ref.view(torch.int16))
    layer = _Layer(i, slice(0, 3))
    out = mods.live.blend(layer, slice(0, 3), i["dest"], i["message"], i["norm"], NORM_EPS)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    # Off: HIP unfused path (different summation order, same tolerance).
    monkeypatch.setenv("STRIX_DISABLE", "inkling2_loop_hip")
    off = mods.live.blend(layer, slice(0, 3), i["dest"], i["message"], i["norm"], NORM_EPS)
    _close(off, ref, "HIP vs HIP unfused")
