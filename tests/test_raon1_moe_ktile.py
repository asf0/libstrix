# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini routed experts in the ktile layout (strix_vllm/
raon1_moe_layout.py) and the round-9 expert kernels.

CPU (always):
- the in-place repack: the 5-D view addresses exactly the checkpoint's
  values, unpack restores the bytes, chunking does not matter;
- `wanted`: repacked only when every expert path reads ktile (STRIX_DISABLE
  of raon1_moe / raon1_moe_prefill / raon1_moe_ktile, swaps missing);
- the plugin's `load_weights` wrapper: rows back before the fork's loader,
  ktile after it;
- the ktile token tile (>= 64 rows) of `raon1_prefill.routed_layout`, the
  ktile gate thresholds and the expert-pass widths (host shapes only).

gfx1151 (skipped elsewhere), on random MXFP8 experts in Raon's scale range:
- `raon_moe_mxfp8_wmma` on the ktile view: bitwise the row-layout result
  (w13 + SiTU into fp16, w2 with its 17 K tiles), tiles 64 / 128 / 256;
- `raon_moe_mxfp8_decode` on the ktile view: against an fp32 reference and
  the row-layout kernel; every token width gives the same bits, a token alone
  the same bits as inside a batch; padding slots give zero rows;
- the Triton GEMVs on the ktile view: bitwise the row layout;
- `raon1_prefill.routed_layout` on ktile experts: bitwise the row layout.

STRIX_MOE_PREFILL_LIB / STRIX_MOE_DECODE_LIB = <side library from
bench/model/hot_hip_build.py> run the GPU tests on that library's
raon_moe_mxfp8_wmma / raon_moe_mxfp8_decode (an image whose _C.so predates
the ktile kernels):

    HIP_VISIBLE_DEVICES=99 python -m pytest tests/test_raon1_moe_ktile.py -q
    STRIX_MOE_PREFILL_LIB=/work/.../raon_moe_mxfp8_wmma_<tag>.so \\
    STRIX_MOE_DECODE_LIB=/work/.../raon_moe_mxfp8_decode_<tag>.so \\
      bench/container/run.sh python -m pytest tests/test_raon1_moe_ktile.py -q -s
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from strix_vllm import raon1_moe_layout as layout

GATE_CAP, UP_CAP = 4.0, 25.0
HIDDEN, INTER, TOPK = 2560, 1088, 6


def _rows_bytes(e, n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (e, n, k), generator=g, dtype=torch.uint8)


# ------------------------------------------------------------------ CPU


@pytest.mark.parametrize("e,n,k,chunk", [(3, 256, 128, 16), (5, 128, 192, 2), (2, 384, 64, 1)])
def test_pack_addresses_rows(e, n, k, chunk):
    rows = _rows_bytes(e, n, k, seed=e + n)
    w = rows.clone()
    layout.pack_(w, chunk)
    v = layout.ktile_view(w)
    assert v.shape == (e, n // 128, k // 64, 128, 64)
    ee, nn, kk = torch.meshgrid(torch.arange(e), torch.arange(n), torch.arange(k), indexing="ij")
    assert torch.equal(v[ee, nn // 128, kk // 64, nn % 128, kk % 64], rows)
    # Each 128 x 64 tile is contiguous in memory: tile (0, 0) of expert 0 is
    # the first 8 KiB, rows of 64 bytes.
    assert torch.equal(w.view(-1)[: 128 * 64].view(128, 64), rows[0, :128, :64])
    layout.unpack_(w, chunk)
    assert torch.equal(w, rows)


def test_pack_float8_in_place():
    rows = _rows_bytes(2, 128, 128, seed=3)
    rows[(rows & 0x7F) == 0x7F] = 0  # no NaN codes
    w = rows.clone().view(torch.float8_e4m3fn)
    ptr = w.data_ptr()
    layout.pack_(w)
    assert w.data_ptr() == ptr and w.dtype == torch.float8_e4m3fn and w.shape == rows.shape
    assert not torch.equal(w.view(torch.uint8), rows)
    layout.unpack_(w)
    assert torch.equal(w.view(torch.uint8), rows)


def _experts(e=4, inter=64, hidden=128, dtype=torch.float8_e4m3fn):
    w13 = _rows_bytes(e, 2 * inter, hidden, seed=1).view(dtype)
    w2 = _rows_bytes(e, hidden, inter, seed=2).view(dtype)
    return SimpleNamespace(
        nvfp4=False, topk=TOPK, num_experts=e, gate_cap=GATE_CAP, up_cap=UP_CAP,
        w13_weight=w13, w2_weight=w2,
        w13_weight_scale=torch.full((e, 2 * inter, hidden // 32), 120, dtype=torch.uint8),
        w2_weight_scale=torch.full((e, hidden, inter // 32), 120, dtype=torch.uint8),
    )


def test_repack_restore_and_weight_views():
    ex = _experts()
    r13, r2 = ex.w13_weight.clone(), ex.w2_weight.clone()
    assert not layout.is_ktile(ex) and layout.weight(ex, "w13_weight") is ex.w13_weight
    layout.repack(ex)
    assert layout.is_ktile(ex)
    assert layout.weight(ex, "w13_weight").shape == (4, 1, 2, 128, 64)
    assert layout.weight(ex, "w2_weight").shape == (4, 1, 1, 128, 64)
    layout.repack(ex)  # no-op when already ktile
    layout.restore(ex)
    assert not layout.is_ktile(ex)
    assert torch.equal(ex.w13_weight.view(torch.uint8), r13.view(torch.uint8))
    assert torch.equal(ex.w2_weight.view(torch.uint8), r2.view(torch.uint8))
    layout.restore(ex)  # no-op when rows


def test_experts_ok_shapes():
    assert layout.experts_ok(_experts())
    assert not layout.experts_ok(_experts(inter=48))  # N 96: not whole 128-row tiles
    assert not layout.experts_ok(_experts(dtype=torch.uint8))
    nv = _experts()
    nv.nvfp4 = True
    assert not layout.experts_ok(nv)


@pytest.fixture
def swaps(monkeypatch):
    """The raon1_moe and raon1_moe_prefill swaps as registered, the WMMA's
    weight check passing."""
    from strix_vllm import raon1_mini, raon1_prefill

    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.setitem(raon1_mini._FORK, "moe", object())
    monkeypatch.setitem(raon1_prefill._FORK, "routed_layout", object())
    monkeypatch.setattr(raon1_prefill, "moe_prefill_static_ok", lambda experts: True)
    monkeypatch.setattr(layout, "ops_take_ktile", lambda: True)
    return raon1_mini, raon1_prefill


def test_wanted_needs_every_path_on_ktile(swaps, monkeypatch):
    raon1_mini, raon1_prefill = swaps
    ex = _experts()
    assert layout.wanted(ex)
    for name in ("raon1_moe", "raon1_moe_prefill", "raon1_moe_ktile", "all"):
        monkeypatch.setenv("STRIX_DISABLE", name)
        assert not layout.wanted(ex), name
    monkeypatch.delenv("STRIX_DISABLE")
    monkeypatch.setenv("STRIX_DISABLE", "raon1_moe_hip,raon1_route")  # paths that read ktile
    assert layout.wanted(ex)
    monkeypatch.delenv("STRIX_DISABLE")
    monkeypatch.delitem(raon1_prefill._FORK, "routed_layout")  # op missing: Inkling path
    assert not layout.wanted(ex)
    monkeypatch.setitem(raon1_prefill._FORK, "routed_layout", object())
    monkeypatch.delitem(raon1_mini._FORK, "moe")  # fork forward
    assert not layout.wanted(ex)
    monkeypatch.setitem(raon1_mini._FORK, "moe", object())
    monkeypatch.setattr(raon1_prefill, "moe_prefill_static_ok", lambda experts: False)
    assert not layout.wanted(ex)
    monkeypatch.setattr(raon1_prefill, "moe_prefill_static_ok", lambda experts: True)
    monkeypatch.setattr(layout, "ops_take_ktile", lambda: False)  # older _C.so
    assert not layout.wanted(ex)


def test_load_weights_restores_then_repacks(swaps, monkeypatch):
    raon1_mini, _ = swaps
    ex = _experts()
    rows13 = ex.w13_weight.view(torch.uint8).clone()
    seen = []

    def fork_load(self, weights):
        # The fork's loader writes checkpoint rows: it must see rows.
        seen.append(layout.is_ktile(ex))
        ex.w13_weight.view(torch.uint8)[0, 0, :4] = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
        return {"loaded"}

    monkeypatch.setitem(raon1_mini._FORK, "load_weights", fork_load)
    monkeypatch.setattr(layout, "find_experts", lambda root=None: [ex])
    model = object()
    assert raon1_mini.load_weights(model, iter(())) == {"loaded"}
    assert seen == [False] and layout.is_ktile(ex)
    rows13[0, 0, :4] = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
    v = layout.ktile_view(ex.w13_weight.view(torch.uint8))
    assert torch.equal(v[0, 0, 0, 0, :8], rows13[0, 0, :8])
    raon1_mini.load_weights(model, iter(()))  # a reload: back to rows first
    assert seen == [False, False] and layout.is_ktile(ex)
    monkeypatch.setenv("STRIX_DISABLE", "raon1_moe_prefill")
    raon1_mini.load_weights(model, iter(()))
    assert not layout.is_ktile(ex)
    assert torch.equal(ex.w13_weight.view(torch.uint8), rows13)


def test_ktile_plan_tiles_at_least_64(monkeypatch):
    from strix_vllm import raon1_prefill

    def expert_plan(tokens, topk, experts, tile=None):
        tile = tile if tile is not None else (16 if tokens <= 128 else 128)
        return SimpleNamespace(tile=tile, max_ctas=-1, tokens=tokens)

    bmm = types.ModuleType("vllm.models.inkling2.amd.ops.triton_bmm")
    bmm.expert_plan = expert_plan
    monkeypatch.setitem(sys.modules, "vllm.models.inkling2.amd.ops.triton_bmm", bmm)
    ops = sys.modules.get("vllm.models.inkling2.amd.ops")
    if ops is not None:
        monkeypatch.setattr(ops, "triton_bmm", bmm, raising=False)
    ex = SimpleNamespace(topk=6, num_experts=128, plan=lambda t: expert_plan(t, 6, 128))
    assert raon1_prefill._plan(ex, 100, ktile=False).tile == 16
    assert raon1_prefill._plan(ex, 100, ktile=True).tile == raon1_prefill.KTILE_MIN_TILE
    assert raon1_prefill._plan(ex, 2048, ktile=True).tile == 128


@pytest.fixture
def forward_context(monkeypatch):
    state = {"ctx": None}
    mod = types.ModuleType("vllm.forward_context")
    mod.is_forward_context_available = lambda: state["ctx"] is not None
    mod.get_forward_context = lambda: state["ctx"]
    monkeypatch.setitem(sys.modules, "vllm.forward_context", mod)

    def set_batch(reqs, qlen):
        md = SimpleNamespace(num_decodes=reqs, num_decode_tokens=reqs * qlen,
                             num_prefills=0, decode=object())
        state["ctx"] = SimpleNamespace(attn_metadata={"layers.3.self_attn.attn": md},
                                       additional_kwargs={})

    return set_batch


@pytest.mark.parametrize(
    "reqs,qlen,rows_gemv,ktile_gemv",
    [
        (1, 1, True, True), (2, 1, False, False), (8, 1, False, False),
        (1, 4, False, False), (2, 4, True, False), (4, 2, True, False), (4, 4, False, False),
    ],
)
def test_ktile_gate(forward_context, reqs, qlen, rows_gemv, ktile_gemv):
    from strix_vllm import raon1_mini

    forward_context(reqs, qlen)
    assert raon1_mini.moe_prefer_gemv(reqs * qlen) is rows_gemv
    assert raon1_mini.moe_prefer_gemv(reqs * qlen, ktile=True) is ktile_gemv


def test_hip_tb_plain_and_verify(forward_context, monkeypatch):
    from strix_vllm import raon1_mini

    monkeypatch.delenv("STRIX_RAON_MOE_TB", raising=False)
    monkeypatch.setattr(raon1_mini, "HIP_DECODE_TB_CAP", 2)
    monkeypatch.setattr(raon1_mini, "HIP_VERIFY_TB_CAP", 8)
    forward_context(8, 1)
    assert raon1_mini.hip_tb(8) == 2
    forward_context(2, 4)
    assert raon1_mini.hip_tb(8) == 8
    forward_context(1, 3)
    assert raon1_mini.hip_tb(3) == 4


def test_candidate_params_match_gate():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/model/hot_candidates"))
    import importlib

    cand = importlib.import_module("raon_moe_ktile")
    from strix_vllm import raon1_mini

    assert cand.PARAMS["decode_max"] == raon1_mini.GEMV_DECODE_MAX_TOKENS_KTILE
    assert cand.PARAMS["verify_max"] == raon1_mini.GEMV_VERIFY_MAX_TOKENS_KTILE
    assert cand.PARAMS["decode_tb"] == raon1_mini.HIP_DECODE_TB_CAP
    assert cand.PARAMS["verify_tb"] == raon1_mini.HIP_VERIFY_TB_CAP


# ------------------------------------------------------------------ GPU


def _gpu() -> bool:
    try:
        import strix

        return strix.is_supported_device()
    except Exception:  # noqa: BLE001
        return False


gpu = pytest.mark.skipif(not _gpu(), reason="needs gfx1151")
SIDE_LIBS = {"raon_moe_mxfp8_wmma": "STRIX_MOE_PREFILL_LIB",
             "raon_moe_mxfp8_decode": "STRIX_MOE_DECODE_LIB"}
_SIDE: dict[str, object] = {}


@pytest.fixture
def side_libs():
    """torch.ops.strix.<op> pointed at the side libraries named in the
    environment, for the test."""
    swapped = []
    for op, var in SIDE_LIBS.items():
        lib = os.environ.get(var)
        if not lib:
            continue
        if op not in _SIDE:
            p = Path(lib).resolve()
            meta = json.loads(p.with_suffix(".so.json").read_text())
            assert meta["op"] == op, f"{lib} holds {meta['op']}, not {op}"
            torch.ops.load_library(str(p))
            _SIDE[op] = getattr(getattr(torch.ops, meta["namespace"]), op)
        swapped.append((op, getattr(torch.ops.strix, op)))
        setattr(torch.ops.strix, op, _SIDE[op])
    yield
    for op, builtin in swapped:
        setattr(torch.ops.strix, op, builtin)


def _mxfp8(e, n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    scale = torch.randint(113, 122, (e, n, k // 32), device="cuda", generator=g, dtype=torch.int32)
    w = (torch.randn(e, n, k, device="cuda", generator=g) * 0.5).clamp(-448, 448)
    return w.to(torch.float8_e4m3fn), scale.to(torch.uint8)


def _ktile_copy(w):
    c = w.clone()
    layout.pack_(c)
    return layout.ktile_view(c)


def _dequant(w8, s8):
    return w8.float() * torch.exp2(s8.float() - 127.0).repeat_interleave(32, dim=-1)


@gpu
@pytest.mark.parametrize(
    "tokens,experts,tile",
    [(256, 16, 128), (2048, 32, 128), (600, 16, 64), (100, 8, 64), (3000, 16, 256), (100, 8, 128)],
)
def test_wmma_ktile_bitwise(side_libs, tokens, experts, tile):
    from vllm.models.inkling2.amd.ops.triton_bmm import expert_plan
    from vllm.models.raon1_mini.amd.ops.moe import expert_layout, select_experts

    w13, s13 = _mxfp8(experts, 2 * INTER, HIDDEN, seed=tokens)
    w2, s2 = _mxfp8(experts, HIDDEN, INTER, seed=tokens + 1)
    g = torch.Generator(device="cuda").manual_seed(tokens + 2)
    x = (torch.randn(tokens, HIDDEN, device="cuda", generator=g) * 0.3).bfloat16()
    router = torch.randn(experts, HIDDEN, device="cuda", generator=g) * 0.05
    bias = torch.randn(experts, device="cuda", generator=g) * 0.1
    plan = expert_plan(tokens, TOPK, experts, tile)
    top, weights = select_experts(x, router, bias, TOPK, True, 1.0)
    r = expert_layout(top, weights, experts, 0, plan.tile, plan.max_ctas)
    ones = torch.ones(plan.rows, device="cuda")
    rows = r.src2dst.long()
    op = torch.ops.strix.raon_moe_mxfp8_wmma
    outs = {}
    for name, a13, a2 in (("rows", w13, w2), ("ktile", _ktile_copy(w13), _ktile_copy(w2))):
        act = torch.empty(plan.rows, INTER, dtype=torch.float16, device="cuda")
        op(act, x, a13, s13, r.tiles, plan.max_ctas, plan.tile, ones, GATE_CAP, UP_CAP, r.row_token)
        down = torch.empty(plan.rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
        op(down, act, a2, s2, r.tiles, plan.max_ctas, plan.tile)
        outs[name] = (act[rows], down[rows])
    assert torch.equal(outs["ktile"][0], outs["rows"][0]), "w13 + SiTU differs"
    assert torch.equal(outs["ktile"][1], outs["rows"][1]), "w2 differs"


def _decode_case(tokens, per, seed, experts=128):
    from strix_vllm import raon1_mini_kernels as K

    w13, s13 = _mxfp8(experts, 2 * INTER, HIDDEN, seed=seed)
    w2, s2 = _mxfp8(experts, HIDDEN, INTER, seed=seed + 1)
    g = torch.Generator(device="cuda").manual_seed(seed + 2)
    router = (torch.randn(experts, HIDDEN, device="cuda", generator=g) * 0.02).bfloat16()
    bias = torch.zeros(experts, device="cuda")
    reqs = tokens // per
    base = torch.randn(reqs, 1, HIDDEN, device="cuda", generator=g) * 3
    x = (base + torch.randn(reqs, per, HIDDEN, device="cuda", generator=g)).reshape(-1, HIDDEN)
    x = x.bfloat16().contiguous()
    ids, w = K.route_decode(x, router, bias, TOPK, 1.0)
    return x, ids, w, (w13, s13, w2, s2)


def _hip(x, ids, w13, s13, w2, s2, tb):
    from strix_vllm import raon1_mini_kernels as K

    act = K.expert_mxfp8(x, ids, w13, s13, TOPK, tb, (GATE_CAP, UP_CAP))
    return act, K.expert_mxfp8(act, ids, w2, s2, 1, tb)


def _fp32_slots(x, ids, w13, s13, w2, s2):
    """fp32 per routed slot, the SiTU output rounded to bf16 as the kernel's."""
    out = torch.zeros(ids.numel(), HIDDEN, device="cuda")
    xt = x.float().repeat_interleave(TOPK, 0)
    for e in ids[ids >= 0].unique().tolist():
        sel = (ids == e).nonzero().flatten()
        gu = xt[sel] @ _dequant(w13[e], s13[e]).t()
        g, u = gu[:, 0::2], gu[:, 1::2]
        act = GATE_CAP * torch.tanh(g / GATE_CAP) * torch.sigmoid(g) * UP_CAP * torch.tanh(u / UP_CAP)
        out[sel] = act.bfloat16().float() @ _dequant(w2[e], s2[e]).t()
    return out


@gpu
@pytest.mark.parametrize("shape", [(1, 1), (2, 1), (8, 1), (1, 4), (2, 4), (4, 4), (1, 8), (8, 8)])
def test_decode_ktile_against_fp32_and_rows(side_libs, shape):
    from strix_vllm import raon1_mini_kernels as K

    reqs, per = shape
    tokens = reqs * per
    x, ids, _, (w13, s13, w2, s2) = _decode_case(tokens, per, seed=900 + tokens * 7 + per)
    tb = K.expert_tb(tokens)
    _, down_r = _hip(x, ids, w13, s13, w2, s2, tb)
    _, down_k = _hip(x, ids, _ktile_copy(w13), s13, _ktile_copy(w2), s2, tb)
    ref = _fp32_slots(x, ids, w13, s13, w2, s2)
    err_r = float((down_r.float() - ref).norm() / ref.norm())
    err_k = float((down_k.float() - ref).norm() / ref.norm())
    print(f"\nktile decode {reqs}x{per}: rel err rows {err_r:.3e} ktile {err_k:.3e}")
    assert err_k <= err_r * 1.10 + 1e-6
    # Another sum order than the row kernel: bf16 outputs within a few ulps.
    torch.testing.assert_close(down_k.float(), down_r.float(), rtol=2e-2, atol=2e-3)


@gpu
@pytest.mark.parametrize("shape", [(1, 8), (8, 4), (4, 16)])
def test_decode_ktile_width_and_batch_invariant(side_libs, shape):
    reqs, per = shape
    tokens = reqs * per
    x, ids, _, (w13, s13, w2, s2) = _decode_case(tokens, per, seed=1300 + tokens)
    k13, k2 = _ktile_copy(w13), _ktile_copy(w2)
    outs = {tb: _hip(x, ids, k13, s13, k2, s2, tb) for tb in (1, 2, 4, 8)}
    for tb in (2, 4, 8):
        assert torch.equal(outs[tb][0], outs[1][0]), f"w13 tb {tb}"
        assert torch.equal(outs[tb][1], outs[1][1]), f"w2 tb {tb}"
    w2_16 = _hip(x, ids, k13, s13, k2, s2, 8)[0]
    from strix_vllm import raon1_mini_kernels as K

    down16 = K.expert_mxfp8(w2_16, ids, k2, s2, 1, 16)
    assert torch.equal(down16, outs[1][1]), "w2 tb 16"
    for t in (0, per - 1):
        one = ids[t * TOPK : (t + 1) * TOPK].contiguous()
        a, d = _hip(x[t : t + 1].contiguous(), one, k13, s13, k2, s2, 1)
        assert torch.equal(a, outs[8][0][t * TOPK : (t + 1) * TOPK]), f"token {t} alone (w13)"
        assert torch.equal(d, outs[8][1][t * TOPK : (t + 1) * TOPK]), f"token {t} alone (w2)"


@gpu
def test_decode_ktile_padding_slots(side_libs):
    x, ids, _, (w13, s13, w2, s2) = _decode_case(8, 4, seed=17)
    k13, k2 = _ktile_copy(w13), _ktile_copy(w2)
    act, down = _hip(x, ids, k13, s13, k2, s2, 8)
    pad = ids.clone()
    pad[2 * TOPK : 3 * TOPK] = -1
    act_p, down_p = _hip(x, pad, k13, s13, k2, s2, 8)
    assert bool((act_p[2 * TOPK : 3 * TOPK] == 0).all())
    assert bool((down_p[2 * TOPK : 3 * TOPK] == 0).all())
    keep = pad >= 0
    assert torch.equal(act_p[keep], act[keep]) and torch.equal(down_p[keep], down[keep])


@gpu
@pytest.mark.parametrize("tokens", [1, 3, 16])
def test_gemv_ktile_bitwise(tokens):
    from strix_vllm import raon1_mini_kernels as K

    x, ids, _, (w13, s13, w2, s2) = _decode_case(tokens, 1, seed=2100 + tokens)
    outs = {}
    for name, a13, a2 in (("rows", w13, w2), ("ktile", _ktile_copy(w13), _ktile_copy(w2))):
        act = K.expert_gemv(x, ids, a13, s13, TOPK, True, (GATE_CAP, UP_CAP))
        outs[name] = (act, K.expert_gemv(act, ids, a2, s2, TOPK, False))
    assert torch.equal(outs["ktile"][0], outs["rows"][0])
    assert torch.equal(outs["ktile"][1], outs["rows"][1])


@gpu
@pytest.mark.parametrize("tokens", [100, 2048])
def test_routed_layout_ktile_bitwise(side_libs, monkeypatch, tokens):
    """raon1_prefill.routed_layout on ktile experts (tile >= 64) against the
    same experts in rows on the same tile."""
    from strix_vllm import raon1_prefill
    from vllm.models.inkling2.amd.ops import triton_bmm
    from vllm.models.raon1_mini.amd.moe import Raon1MiniMoE

    experts = 128
    w13, s13 = _mxfp8(experts, 2 * INTER, HIDDEN, seed=tokens)
    w2, s2 = _mxfp8(experts, HIDDEN, INTER, seed=tokens + 1)
    g = torch.Generator(device="cuda").manual_seed(tokens + 2)
    router = (torch.randn(experts, HIDDEN, device="cuda", generator=g) * 0.02).bfloat16()
    x = (torch.randn(tokens, HIDDEN, device="cuda", generator=g) * 0.3).bfloat16()
    tile = raon1_prefill._plan(SimpleNamespace(topk=TOPK, num_experts=experts,
                                               plan=lambda t: triton_bmm.expert_plan(t, TOPK, experts)),
                               tokens, True).tile

    def moe(wa, wb):
        ex = SimpleNamespace(
            num_experts=experts, topk=TOPK, gate_cap=GATE_CAP, up_cap=UP_CAP, nvfp4=False,
            w13_weight=wa, w13_weight_scale=s13, w2_weight=wb, w2_weight_scale=s2,
        )
        ex.plan = lambda t: triton_bmm.expert_plan(t, TOPK, experts, tile)
        gate = SimpleNamespace(weight=router, weight_f32=router.float(),
                               e_score_correction_bias=torch.zeros(experts, device="cuda"),
                               topk=TOPK, renormalize=True, route_scale=1.0)
        m = SimpleNamespace(experts=ex, gate=gate, shared_experts=None)
        m.route = types.MethodType(Raon1MiniMoE.route, m)
        return m

    rows_moe = moe(w13, w2)
    kt_moe = moe(w13.clone(), w2.clone())
    layout.repack(kt_moe.experts)
    def no_fallback(self, x):
        raise AssertionError("fell back to the Inkling path")

    monkeypatch.setitem(raon1_prefill._FORK, "routed_layout", no_fallback)
    d_r, s_r, w_r = raon1_prefill.routed_layout(rows_moe, x)
    d_k, s_k, w_k = raon1_prefill.routed_layout(kt_moe, x)
    assert torch.equal(s_k, s_r) and torch.equal(w_k, w_r)
    rows = s_r.long()
    assert torch.equal(d_k[rows], d_r[rows])
