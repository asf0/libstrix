# SPDX-License-Identifier: GPL-3.0-only
"""The HIP Inkling 2 Mini loop blend for prefill-sized batches
(csrc/loop/inkling_loop_big.hip, default on for >= 193 tokens through
csrc/dispatch/inkling2_loop.cpp), at Inkling 2 Mini's shapes (hidden 2304,
rank 64; 3 broadcast streams, 1, or 4)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import p4_parity as P  # noqa: E402
from test_inkling_loop_gpu import (  # noqa: E402,F401  (mods: the shared fixture)
    D,
    DEV,
    NORM_EPS,
    PAIR_EPS,
    R,
    _close,
    _hip,
    _inputs,
    _Layer,
    _reference,
    mods,
)


def _big(i):
    m = i["message"]
    out = torch.empty(m.shape, dtype=torch.bfloat16, device=DEV)
    torch.ops.strix.inkling_loop_big(out, i["dest"], m, i["down"], i["up"], i["norm"], PAIR_EPS,
                                     NORM_EPS)
    return out


def _bits(t):
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("streams", [3, 1, 4])
@pytest.mark.parametrize("tokens", [63, 64, 65, 100, 127, 129, 191, 383, 384, 512, 1000, 2048])
def test_against_reference(mods, streams, tokens):
    i = _inputs(streams, tokens, seed=tokens + streams)
    got = _big(i)
    ref = _reference(i)
    sl = slice(0, streams)
    layer = _Layer(i, sl)
    unfused = mods.live.blend_unfused(layer, sl, i["dest"], i["message"], i["norm"], NORM_EPS)
    for name, want in (("fp64", ref), ("HIP unfused", unfused)):
        rep = P.compare(want, got, P.LOOP_BF16_HIDDEN, name=f"vs {name} s{streams} t{tokens}")
        assert rep.ok, str(rep)
    r, g = ref.double(), got.double()
    err = ((g - r).square().mean().sqrt() / r.square().mean().sqrt()).item()
    assert err < 3e-4, f"error rms {err:.2e} of rms(out) vs fp64"


@pytest.mark.parametrize("tokens", [1, 5, 16, 17, 64])
def test_small_batches_against_the_1_64_kernel(tokens):
    # The kernel takes any batch; the dispatch gives it >= 193 by default.
    i = _inputs(3, tokens, seed=50 + tokens)
    got = _big(i)
    ref, _ = _hip(i)
    _close(ref, got, f"vs inkling_loop_blend t{tokens}")
    _close(_reference(i), got, f"vs fp64 t{tokens}")


def test_deterministic():
    i = _inputs(3, 777, seed=5)
    a, b = _big(i), _big(i)
    assert torch.equal(_bits(a), _bits(b))


def test_batch_invariant():
    full = _inputs(3, 300, seed=21)
    ref = _big(full)
    for t in (1, 15, 16, 17, 32, 33, 63, 64, 65, 100, 127, 129, 255, 299):
        part = dict(full, dest=full["dest"][:, :t], message=full["message"][:, :t].contiguous())
        assert torch.equal(_bits(_big(part)), _bits(ref[:, :t])), t
    # A block starting elsewhere: rows 7.. of the call as their own batch.
    part = dict(full, dest=full["dest"][:, 7:], message=full["message"][:, 7:].contiguous())
    assert torch.equal(_bits(_big(part)), _bits(ref[:, 7:]))


@pytest.mark.parametrize("tokens", [63, 129])
def test_bm_variants_bitwise(monkeypatch, tokens):
    i = _inputs(3, tokens, seed=70 + tokens)
    monkeypatch.setenv("STRIX_INKLING2_LOOP_BIG_BM", "16")
    ref = _big(i)
    for bm in ("32", "64"):
        monkeypatch.setenv("STRIX_INKLING2_LOOP_BIG_BM", bm)
        assert torch.equal(_bits(_big(i)), _bits(ref)), bm


@pytest.mark.parametrize("d", [256, 1024])
def test_other_hidden_sizes(d, monkeypatch):
    import test_inkling_loop_gpu as base

    monkeypatch.setattr(base, "D", d)
    g = torch.Generator().manual_seed(d)
    i = dict(
        dest=torch.randn((2, 130, d), generator=g).to(DEV),
        message=(torch.randn((2, 130, d), generator=g) * 3).to(DEV),
        norm=(torch.randn((2, d), generator=g) * 0.5 + 1).bfloat16().to(DEV),
        down=(torch.randn((2, R, 2 * d), generator=g) * 0.02).bfloat16().to(DEV),
        up=(torch.randn((2, 2 * d, R), generator=g) * 0.05).bfloat16().to(DEV),
    )
    rep = P.compare(base._reference(i), _big(i), P.LOOP_BF16_HIDDEN, name=f"fp64 d{d}")
    assert rep.ok, str(rep)


def test_streams_up_to_64():
    i = _inputs(64, 70, seed=7)
    rep = P.compare(_reference(i), _big(i), P.LOOP_BF16_HIDDEN, name="64 streams")
    assert rep.ok, str(rep)


def test_cuda_graph_replay():
    i = _inputs(3, 500, seed=3)
    eager = _big(i)
    out = torch.empty_like(eager)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.ops.strix.inkling_loop_big(out, i["dest"], i["message"], i["down"], i["up"],
                                         i["norm"], PAIR_EPS, NORM_EPS)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.strix.inkling_loop_big(out, i["dest"], i["message"], i["down"], i["up"],
                                         i["norm"], PAIR_EPS, NORM_EPS)
    for _ in range(3):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(out), _bits(eager))


@pytest.mark.parametrize("tokens", [200, 384])
def test_family_op_and_python_blend(mods, monkeypatch, tokens):
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    monkeypatch.delenv("STRIX_INKLING2_LOOP_BIG_MIN_TOKENS", raising=False)
    monkeypatch.delenv("STRIX_INKLING2_LOOP_BIG_MAX_TOKENS", raising=False)
    i = _inputs(3, tokens, seed=11)
    ref = _big(i)
    ws = torch.zeros(512, dtype=torch.int32, device=DEV)
    fam = torch.ops.strix.inkling2_loop_blend(i["dest"], i["message"], i["down"], i["up"],
                                              i["norm"], ws, NORM_EPS)
    assert torch.equal(_bits(fam), _bits(ref))
    layer = _Layer(i, slice(0, 3))
    out = mods.live.blend(layer, slice(0, 3), i["dest"], i["message"], i["norm"], NORM_EPS)
    assert torch.equal(_bits(out), _bits(ref))
    # Off: HIP unfused path.
    monkeypatch.setenv("STRIX_DISABLE", "inkling2_loop_big")
    off = mods.live.blend(layer, slice(0, 3), i["dest"], i["message"], i["norm"], NORM_EPS)
    rep = P.compare(off, ref, P.LOOP_BF16_HIDDEN, name="HIP big vs HIP unfused")
    assert rep.ok, str(rep)
