# SPDX-License-Identifier: GPL-3.0-only
"""The HIP Inkling 2 Mini MoE (csrc/moe/inkling_moe_*.hip, the family op
csrc/dispatch/inkling2_moe.cpp) against the fork/HIP pieces and a pure
PyTorch fp32/bf16 reference, at Inkling 2 Mini's shapes (hidden 2304,
intermediate 1152, 128 experts, top 8)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

sys.path.insert(0, str(Path(__file__).resolve().parent))

H, I, E, TOPK = 2304, 1152, 128, 8
ROUTE_SCALE, GATE_CAP, UP_CAP = 8.0, 4.0, 25.0
DEV = "cuda"


def _bits(t):
    return t.contiguous().view(torch.int16) if t.element_size() == 2 else t.contiguous().view(
        torch.int32
    )


def _eq(a, b, what=""):
    assert a.shape == b.shape, (what, a.shape, b.shape)
    same = _bits(a) == _bits(b)
    if not bool(same.all()):
        bad = (~same).nonzero()
        pytest.fail(f"{what}: {bad.shape[0]} of {a.numel()} differ, first at {bad[0].tolist()}: "
                    f"{a[tuple(bad[0])].item()} vs {b[tuple(bad[0])].item()}")


@pytest.fixture(scope="module")
def mods():
    from strix_vllm.models.inkling2 import moe as live

    return types.SimpleNamespace(live=live, legacy=None)


def _plan(tokens, tile=None):
    from vllm.models.inkling2.amd.ops import triton_bmm

    return triton_bmm.expert_plan(tokens, TOPK, E, tile)


# ---- weights ---------------------------------------------------------------------


def _e4m3_codes(shape, g):
    """Random e4m3 bytes, no NaN (0x7F / 0xFF)."""
    b = torch.randint(0, 256, shape, dtype=torch.uint8, device=DEV, generator=g)
    return torch.where((b & 0x7F) == 0x7F, b ^ 1, b)


@pytest.fixture(scope="module")
def nvfp4():
    from strix_vllm.models.inkling2.moe import pretile_nvfp4

    g = torch.Generator(device=DEV).manual_seed(11)
    w = {}
    for name, n, k in (("w13", 2 * I, H), ("w2", H, I)):
        q = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device=DEV, generator=g)
        s = (torch.rand(E, n, k // 16, device=DEV, generator=g) * 0.5 + 0.25).to(
            torch.float8_e4m3fn
        )
        qt, st = pretile_nvfp4(q, s)
        w[name] = (qt.contiguous(), st.contiguous())
        w[name + "_amax"] = torch.rand(E, device=DEV, generator=g) * 0.02 + 0.01
        w[name + "_den"] = torch.tensor([1.0], device=DEV)
    return w


@pytest.fixture(scope="module")
def mxfp8():
    g = torch.Generator(device=DEV).manual_seed(12)
    w = {}
    for name, n, k in (("w13", 2 * I, H), ("w2", H, I)):
        q = _e4m3_codes((E, n, k), g).view(torch.float8_e4m3fn)
        # e8m0 in 112..122 (the WMMA kernels' exact range is 105..134).
        s = torch.randint(112, 123, (E, n, k // 32), dtype=torch.uint8, device=DEV, generator=g)
        w[name] = (q, s)
    return w


@pytest.fixture(scope="module")
def gate():
    g = torch.Generator(device=DEV).manual_seed(13)
    return types.SimpleNamespace(
        weight=(torch.randn(E, H, device=DEV, generator=g) * 0.02).bfloat16(),
        bias=torch.randn(E, device=DEV, generator=g) * 0.01,
        counters=torch.zeros(64, dtype=torch.int32, device=DEV),
        topk=TOPK,
        route_scale=ROUTE_SCALE,
    )


def _x(tokens, seed=0):
    g = torch.Generator(device=DEV).manual_seed(100 + seed)
    return torch.randn(tokens, H, device=DEV, generator=g).bfloat16()


def _ws():
    from strix_vllm.models.inkling2.moe import hip_workspace

    return hip_workspace(torch.device(DEV, torch.cuda.current_device()))


BOUNDS = None


def _bounds():
    global BOUNDS
    if BOUNDS is None:
        BOUNDS = torch.tensor([0, E], dtype=torch.int32, device=DEV)
    return BOUNDS


def _max_ctas(tokens, tile):
    rows = tokens * TOPK
    first = min(E, rows)
    return first + (rows - first) // tile


# ---- routing ---------------------------------------------------------------------


def route_hip(x, gate, tile, max_ctas, padding=None, x16=False, partials=None):
    t = x.shape[0]
    rows_n = tile * max_ctas
    i32 = dict(dtype=torch.int32, device=DEV)
    out = types.SimpleNamespace(
        src2dst=torch.full((t * TOPK,), -7, **i32),
        gammas=torch.zeros(rows_n, dtype=torch.float32, device=DEV),
        rows=torch.full((t * TOPK,), -7, **i32),
        tiles=torch.full((2 * max_ctas + 3,), -7, **i32),
        row_token=torch.zeros(rows_n, **i32),
        x16=torch.empty(t, H, dtype=torch.float16, device=DEV) if x16 else None,
    )
    counts = torch.zeros(E, **i32)
    torch.ops.strix.inkling_moe_route(
        out.src2dst, out.gammas, out.rows, out.tiles, out.row_token, _ws(), counts, x,
        gate.weight, gate.bias, _bounds(), padding, out.x16, partials, TOPK, ROUTE_SCALE, tile,
        max_ctas,
    )
    assert int(counts.abs().sum()) == 0, "counts left non-zero"
    assert int(_ws().abs().sum()) == 0, "workspace left non-zero"
    return out


def _slot_view(src2dst, gammas, tiles, row_token, tile, max_ctas):
    """Per (token, slot): local expert (-1 absent) and weight bits, and the
    tile layout's counts; row_token checked against the slot's token."""
    s = src2dst.long()
    ok = s >= 0
    expert = torch.full_like(s, -1)
    expert[ok] = tiles[(s[ok] // tile)].long()
    w = torch.zeros_like(gammas[: s.numel()])
    w[ok] = gammas[s[ok]]
    if row_token is not None:
        tok = torch.arange(s.numel(), device=DEV) // TOPK
        assert torch.equal(row_token.long()[s[ok]], tok[ok])
    nt = int(tiles[2 * max_ctas])
    layout = (tiles[:nt].clone(), tiles[max_ctas : max_ctas + nt].clone(),
              tiles[2 * max_ctas : 2 * max_ctas + 3].clone())
    return expert, w, layout


@pytest.mark.parametrize("tokens", [1, 2, 3, 8, 16, 33, 64, 65, 128, 300, 777, 2048])
def test_route_matches_pytorch(tokens, gate):
    import p4_parity as P

    plan = _plan(tokens)
    x = _x(tokens, tokens)
    logits = (x.float() @ gate.weight.float().t())
    keys = torch.sigmoid(logits) + gate.bias.float()
    idx = keys.topk(TOPK, dim=-1).indices
    scores = torch.sigmoid(logits.gather(-1, idx))
    weights_pt = scores / scores.sum(dim=-1, keepdim=True) * ROUTE_SCALE
    # Tie-break order may flip near-ties; assert agreement up to near-ties.
    sorted_keys = keys.sort(dim=-1, descending=True).values
    gap = (sorted_keys[:, TOPK - 1] - sorted_keys[:, TOPK]).abs()
    hip = route_hip(x, gate, plan.tile, plan.max_ctas, x16=tokens > 64)
    e_got, w_got, l_got = _slot_view(hip.src2dst, hip.gammas, hip.tiles, hip.row_token,
                                     plan.tile, plan.max_ctas)
    e_got = e_got.view(tokens, TOPK)
    w_got = w_got.view(tokens, TOPK)
    same = (e_got.long() == idx).all(dim=1)
    assert bool((same | (gap < 1e-4)).all()), "routing differs outside near-ties"
    torch.testing.assert_close(w_got[same], weights_pt[same], rtol=1e-4, atol=1e-5)
    lay_ref = P.tile_layout(e_got.cpu(), E, plan, w_got.cpu())
    assert torch.equal(l_got[0].cpu(), lay_ref.tiles[: l_got[0].numel()])
    assert torch.equal(l_got[1].cpu(), lay_ref.tiles[plan.max_ctas : plan.max_ctas + l_got[1].numel()])
    assert torch.equal(l_got[2].cpu(), lay_ref.tiles[2 * plan.max_ctas : 2 * plan.max_ctas + 3])
    n = int(hip.tiles[2 * plan.max_ctas + 2])
    assert torch.equal(hip.rows[:n].sort().values, hip.src2dst[hip.src2dst >= 0].sort().values)
    if hip.x16 is not None:
        normal = x.float().abs() >= 2.0**-14
        assert torch.equal(hip.x16[normal], x[normal].half())


def test_route_padding_and_local_bounds(gate):
    tokens = 40
    x = _x(tokens, 3)
    pad = torch.zeros(tokens, dtype=torch.bool, device=DEV)
    pad[::5] = True
    plan = _plan(tokens)
    hip = route_hip(x, gate, plan.tile, plan.max_ctas, padding=pad)
    s = hip.src2dst.view(tokens, TOPK)
    assert bool((s[pad] == -1).all()) and bool((s[~pad] >= 0).all())


# ---- combine ---------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [1, 9, 300])
def test_combine_matches_port(tokens):
    from vllm.models.inkling2.amd.ops.moe import combine

    g = torch.Generator(device=DEV).manual_seed(tokens)
    rows = tokens * TOPK + 5
    down = torch.randn(rows, H, device=DEV, generator=g).bfloat16()
    src2dst = torch.randperm(rows, device=DEV, generator=g)[: tokens * TOPK].int()
    src2dst[::7] = -1
    ref = combine(down, src2dst, TOPK, torch.bfloat16)
    got = torch.empty_like(ref)
    torch.ops.strix.inkling_moe_combine(got, down, src2dst, TOPK)
    _eq(got, ref, "combine")


# ---- NVFP4 / MXFP8 GEMV ----------------------------------------------------------


def _w(w, name):
    q, s = w[name]
    return q, s, w.get(name + "_amax"), w.get(name + "_den")


@pytest.mark.parametrize("tokens", [1, 4, 16, 64, 100])
def test_nvfp4_gemv_matches_nvfp4_moe_gemv(tokens, gate, nvfp4):
    tile = 16
    max_ctas = _max_ctas(tokens, tile)
    x = _x(tokens, tokens)
    r = route_hip(x, gate, tile, max_ctas)
    rows_n = tile * max_ctas
    q, s, amax, den = _w(nvfp4, "w13")
    for gam in (None, r.gammas):
        n_out = 2 * I // 2 if gam is not None else 2 * I
        ref = torch.zeros(rows_n, n_out, dtype=torch.bfloat16, device=DEV)
        got = torch.zeros_like(ref)
        args = (q, s, amax, den, r.tiles, max_ctas, tile, gam, GATE_CAP, UP_CAP, r.row_token)
        torch.ops.strix.nvfp4_moe_gemv(ref, x, *args)
        torch.ops.strix.inkling_moe_gemv(got, x, *args, None, None, None, TOPK)
        _eq(got, ref, f"w13 gammas={gam is not None}")
    # w2 with the combine epilogue = w2 GEMV + the port's combine.
    from vllm.models.inkling2.amd.ops.moe import combine

    g = torch.Generator(device=DEV).manual_seed(5)
    act = torch.randn(rows_n, I, device=DEV, generator=g).bfloat16()
    q, s, amax, den = _w(nvfp4, "w2")
    down_ref = torch.zeros(rows_n, H, dtype=torch.bfloat16, device=DEV)
    torch.ops.strix.nvfp4_moe_gemv(down_ref, act, q, s, amax, den, r.tiles, max_ctas, tile,
                                   None, 0.0, 0.0, None)
    ref = combine(down_ref, r.src2dst, TOPK, torch.bfloat16)
    down = torch.zeros_like(down_ref)
    got = torch.empty_like(ref)
    torch.ops.strix.inkling_moe_gemv(down, act, q, s, amax, den, r.tiles, max_ctas, tile, None,
                                     0.0, 0.0, None, r.src2dst, got, _ws(), TOPK)
    _eq(down, down_ref, "w2 rows")
    _eq(got, ref, "w2 + combine")
    assert int(_ws().abs().sum()) == 0


# ---- GEMM v2 ---------------------------------------------------------------------


def _ciru(fmt, out, act, w, name, tiles, max_ctas, tile, gam=None, row_token=None):
    q, s, amax, den = _w(w, name)
    caps = (GATE_CAP, UP_CAP) if gam is not None else (0.0, 0.0)
    if fmt == "nvfp4":
        torch.ops.strix.nvfp4_moe_wmma(out, act, q, s, amax, den, tiles, max_ctas, tile, gam,
                                       *caps, row_token)
    else:
        torch.ops.strix.mxfp8_moe_wmma(out, act, q, s, tiles, max_ctas, tile, gam, *caps,
                                       row_token)


def _v2(fmt, out, act, w, name, tiles, max_ctas, tile, cfg, gam=None, row_token=None,
        comb_acc=None, comb_row_token=None, ws=None):
    q, s, amax, den = _w(w, name)
    caps = (GATE_CAP, UP_CAP) if gam is not None else (0.0, 0.0)
    torch.ops.strix.inkling_moe_gemm(out, act, q, s, amax, den, tiles, max_ctas, tile, gam,
                                     *caps, row_token, cfg, comb_acc, comb_row_token, ws)


def _close(got, ref, what=""):
    from p4_parity import Tol, compare

    rep = compare(ref, got, Tol(rtol=2.0**-6, atol_rms=2e-2), name=what)
    assert rep.ok, str(rep)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [400, 2048, 5000])
def test_gemm_v2_matches_ciru(fmt, tokens, gate, nvfp4, mxfp8):
    w = nvfp4 if fmt == "nvfp4" else mxfp8
    plan = _plan(tokens)
    assert plan.tile >= 64
    x = _x(tokens, tokens)
    r = route_hip(x, gate, plan.tile, plan.max_ctas, x16=True)
    rows_n = plan.tile * plan.max_ctas
    z = lambda n, dt=torch.bfloat16: torch.zeros(rows_n, n, dtype=dt, device=DEV)  # noqa: E731
    # w13 + SwiGLU, token rows through row_token.
    act_ref = z(I)
    _ciru(fmt, act_ref, x, w, "w13", r.tiles, plan.max_ctas, plan.tile, r.gammas, r.row_token)
    down_ref = z(H)
    _ciru(fmt, down_ref, act_ref, w, "w2", r.tiles, plan.max_ctas, plan.tile)
    for cfg in (0, 1, 2, 3):
        act = z(I)
        _v2(fmt, act, x, w, "w13", r.tiles, plan.max_ctas, plan.tile, cfg, r.gammas, r.row_token)
        _eq(act, act_ref, f"w13 bf16 act cfg {cfg}")
        act16 = z(I, torch.float16)
        _v2(fmt, act16, r.x16, w, "w13", r.tiles, plan.max_ctas, plan.tile, cfg, r.gammas,
            r.row_token)
        down = z(H)
        _v2(fmt, down, act16, w, "w2", r.tiles, plan.max_ctas, plan.tile, cfg)
        _eq(down, down_ref, f"w2 from fp16 SwiGLU rows cfg {cfg}")


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens,tile", [(100, 16), (200, 32), (300, 32)])
def test_gemm_v2_small_tiles_per_slot(fmt, tokens, tile, gate, nvfp4, mxfp8):
    """16 / 32-row tiles (no CIRU kernel): per (token, slot), the same bits
    as nvfp4_moe_wmma / mxfp8_moe_wmma on a 64-row layout of the tokens."""
    w = nvfp4 if fmt == "nvfp4" else mxfp8
    x = _x(tokens, tokens)
    m_small, m_ref = _max_ctas(tokens, tile), _max_ctas(tokens, 64)
    rs = route_hip(x, gate, tile, m_small, x16=True)
    rr = route_hip(x, gate, 64, m_ref)
    ref = torch.zeros(64 * m_ref, I, dtype=torch.bfloat16, device=DEV)
    _ciru(fmt, ref, x, w, "w13", rr.tiles, m_ref, 64, rr.gammas, rr.row_token)
    ok = rs.src2dst >= 0
    assert torch.equal(ok, rr.src2dst >= 0)
    for cfg in (0, 1, 2, 3):
        got = torch.zeros(tile * m_small, I, dtype=torch.bfloat16, device=DEV)
        _v2(fmt, got, rs.x16, w, "w13", rs.tiles, m_small, tile, cfg, rs.gammas, rs.row_token)
        _eq(got[rs.src2dst[ok].long()], ref[rr.src2dst[ok].long()], f"tile {tile} cfg {cfg}")


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens,tile", [(100, 16), (200, 32), (400, 64), (2048, 128)])
def test_gemm_v2_fused_combine(fmt, tokens, tile, gate, nvfp4, mxfp8):
    w = nvfp4 if fmt == "nvfp4" else mxfp8
    x = _x(tokens, tokens)
    max_ctas = _max_ctas(tokens, tile)
    r = route_hip(x, gate, tile, max_ctas, x16=True)
    rows_n = tile * max_ctas
    act16 = torch.zeros(rows_n, I, dtype=torch.float16, device=DEV)
    _v2(fmt, act16, r.x16, w, "w13", r.tiles, max_ctas, tile, 0, r.gammas, r.row_token)
    down = torch.zeros(rows_n, H, dtype=torch.bfloat16, device=DEV)
    _v2(fmt, down, act16, w, "w2", r.tiles, max_ctas, tile, 0)
    ref = torch.empty(tokens, H, dtype=torch.bfloat16, device=DEV)
    torch.ops.strix.inkling_moe_combine(ref, down, r.src2dst, TOPK)
    for cfg in (0, 1, 2, 3):
        comb_acc = torch.zeros(tokens, H, dtype=torch.float32, device=DEV)
        got = torch.empty_like(ref)
        _v2(fmt, got, act16, w, "w2", r.tiles, max_ctas, tile, cfg, comb_acc=comb_acc,
            comb_row_token=r.row_token, ws=_ws())
        _close(got, ref, f"w2 fused combine {fmt} T={tokens} tile={tile} cfg={cfg}")
        err = (got.float() - ref.float()).norm() / ref.float().norm()
        assert err < 5e-3, f"relative error {err:.3e}"
        assert int(_ws().abs().sum()) == 0, "workspace left non-zero"


@pytest.mark.parametrize("all_pad", [False, True])
def test_gemm_v2_fused_combine_padding(all_pad, gate, nvfp4):
    tokens, tile = 200, 32
    x = _x(tokens, 7)
    pad = torch.ones(tokens, dtype=torch.bool, device=DEV) if all_pad else (
        torch.arange(tokens, device=DEV) % 4 == 0
    )
    max_ctas = _max_ctas(tokens, tile)
    r = route_hip(x, gate, tile, max_ctas, padding=pad, x16=True)
    rows_n = tile * max_ctas
    act16 = torch.zeros(rows_n, I, dtype=torch.float16, device=DEV)
    _v2("nvfp4", act16, r.x16, nvfp4, "w13", r.tiles, max_ctas, tile, 0, r.gammas, r.row_token)
    down = torch.zeros(rows_n, H, dtype=torch.bfloat16, device=DEV)
    _v2("nvfp4", down, act16, nvfp4, "w2", r.tiles, max_ctas, tile, 0)
    ref = torch.empty(tokens, H, dtype=torch.bfloat16, device=DEV)
    torch.ops.strix.inkling_moe_combine(ref, down, r.src2dst, TOPK)
    comb_acc = torch.zeros(tokens, H, dtype=torch.float32, device=DEV)
    got = torch.full_like(ref, 1.0)
    _v2("nvfp4", got, act16, nvfp4, "w2", r.tiles, max_ctas, tile, 0, comb_acc=comb_acc,
        comb_row_token=r.row_token, ws=_ws())
    _eq(got[pad], torch.zeros_like(got[pad]), "padded tokens zero")
    if not all_pad:
        _close(got[~pad], ref[~pad], "unpadded tokens")
    assert int(_ws().abs().sum()) == 0, "workspace left non-zero"


# ---- the layer -------------------------------------------------------------------


def _layer(fmt, gate, w):
    experts = types.SimpleNamespace(
        nvfp4=fmt == "nvfp4",
        topk=TOPK,
        gate_cap=GATE_CAP,
        up_cap=UP_CAP,
        ep_size=1,
        num_experts=E,
        expert_bounds=_bounds(),
        counts=torch.zeros(E, dtype=torch.int32, device=DEV),
        plan=lambda t, tile=None: _plan(t, tile),
        _strix_pretiled_nvfp4=True,  # the fixture's weights are pre-tiled
    )
    for name in ("w13", "w2"):
        q, s = w[name]
        setattr(experts, f"{name}_weight", q)
        setattr(experts, f"{name}_weight_scale", s)
        if fmt == "nvfp4":
            setattr(experts, f"{name}_weight_amax", w[name + "_amax"])
            setattr(experts, f"{name}_weight_outer_scale_denominator", w[name + "_den"])
    return types.SimpleNamespace(gate=gate, experts=experts)


def _hip_layer(layer, x, monkeypatch, disable=""):
    from strix_vllm.models.inkling2 import moe as inkling2_moe

    # The decode megakernel is opt-in; `disable="inkling2_moe_decode"` gives the pieces.
    monkeypatch.setenv("STRIX_ENABLE", "inkling2_moe_decode")
    monkeypatch.setenv("STRIX_DISABLE", disable)
    plan = layer.experts.plan(x.shape[0])
    assert inkling2_moe.hip_path(layer.experts, plan, x.shape[0]) != "triton"
    return inkling2_moe.moe_forward(layer, x)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [1, 2, 7, 16, 40, 64])
def test_decode_megakernel_matches_pieces(fmt, tokens, gate, nvfp4, mxfp8, monkeypatch):
    layer = _layer(fmt, gate, nvfp4 if fmt == "nvfp4" else mxfp8)
    x = _x(tokens, tokens)
    one = _hip_layer(layer, x, monkeypatch)
    pieces = _hip_layer(layer, x, monkeypatch, "inkling2_moe_decode")
    _eq(one, pieces, "decode megakernel vs pieces")
    assert int(_ws().abs().sum()) == 0
    # Repeated launches (graph replays reuse the workspace) give the same bits.
    for grid in (1, 3, 1000):
        out = torch.empty_like(one)
        ex = layer.experts
        torch.ops.strix.inkling_moe_decode(
            out, _ws(), ex.counts, x, gate.weight, gate.bias, _bounds(), None, ex.w13_weight,
            ex.w13_weight_scale, getattr(ex, "w13_weight_amax", None),
            getattr(ex, "w13_weight_outer_scale_denominator", None), ex.w2_weight,
            ex.w2_weight_scale, getattr(ex, "w2_weight_amax", None),
            getattr(ex, "w2_weight_outer_scale_denominator", None), TOPK, ROUTE_SCALE, GATE_CAP,
            UP_CAP, 16, _max_ctas(tokens, 16), grid,
        )
        _eq(out, one, f"grid {grid}")


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=DEV)


def _untile_dequant_one(fmt, w, name, e):
    if fmt == "nvfp4":
        q, s, amax, den = _w(w, name)
        n = q.shape[1]
        kh = q.shape[2]
        uq = q[e].view(n // 128, kh // 32, 128, 32).transpose(-3, -2).reshape(n, kh)
        us = s[e].view(torch.uint8).view(n // 128, kh // 32, 128, 4).transpose(-3, -2).reshape(
            n, kh // 8
        ).view(torch.float8_e4m3fn)
        codes = torch.stack((uq & 15, uq >> 4), dim=-1).flatten(-2).long()
        vals = _E2M1[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
        return vals * us.float().repeat_interleave(16, dim=-1) * (amax[e] / den)
    q, s = w[name]
    return q[e].float() * torch.exp2(s[e].float() - 127.0).repeat_interleave(32, dim=-1)


def _pytorch_layer(fmt, gate, w, x):
    logits = x.float() @ gate.weight.float().t()
    keys = torch.sigmoid(logits) + gate.bias.float()
    idx = keys.topk(TOPK, dim=-1).indices
    scores = torch.sigmoid(logits.gather(-1, idx))
    gammas = scores / scores.sum(dim=-1, keepdim=True) * ROUTE_SCALE
    out = torch.zeros_like(x, dtype=torch.float32)
    xf = x.float()
    for e in idx.unique().tolist():
        w13e = _untile_dequant_one(fmt, w, "w13", e)
        w2e = _untile_dequant_one(fmt, w, "w2", e)
        tok, slot = (idx == e).nonzero(as_tuple=True)
        gu = xf[tok] @ w13e.t()
        g, u = gu[:, 0::2], gu[:, 1::2]
        act = GATE_CAP * torch.tanh(g / GATE_CAP) * torch.sigmoid(g) * UP_CAP * torch.tanh(u / UP_CAP)
        act = act * gammas[tok, slot, None]
        down = act @ w2e.t()
        out.index_add_(0, tok, down)
    return out


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [1, 8, 100, 300, 400])
def test_layer_close_to_pytorch_ref(fmt, tokens, gate, nvfp4, mxfp8, monkeypatch):
    """Every HIP path against a fp32 dequantized PyTorch reference."""
    w = nvfp4 if fmt == "nvfp4" else mxfp8
    layer = _layer(fmt, gate, w)
    x = _x(tokens, tokens)
    ref = _pytorch_layer(fmt, gate, w, x)
    got = _hip_layer(layer, x, monkeypatch).float()
    err = (got - ref).norm() / ref.norm()
    assert err < 1.5e-2, f"relative error {err:.3e}"


def test_cuda_graph_replay(gate, nvfp4, monkeypatch):
    """The decode megakernel and the GEMV / GEMM combine counters reset
    themselves: replays give the eager outputs."""
    layer = _layer("nvfp4", gate, nvfp4)
    cases = (
        (4, "", True),
        (4, "inkling2_moe_decode", True),
        (300, "inkling2_moe_combine", True),
        (300, "", False),
        (2048, "", False),
    )
    for tokens, disable, bitwise in cases:
        x = _x(tokens, 50 + tokens)
        eager = _hip_layer(layer, x, monkeypatch, disable)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _hip_layer(layer, x, monkeypatch, disable)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _hip_layer(layer, x, monkeypatch, disable)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        if bitwise:
            _eq(out, eager, f"graph tokens {tokens} disable={disable!r}")
        else:
            _close(out, eager, f"graph tokens {tokens} disable={disable!r}")
        assert int(_ws().abs().sum()) == 0
