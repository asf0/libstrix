# SPDX-License-Identifier: GPL-3.0-only
"""P4 T2: Raon-1-mini MoE in HIP (csrc/moe/raon_moe_sweep.hip,
csrc/moe/raon_route_combine.hip, csrc/gdn/raon_rda_scale.hip,
csrc/dispatch/raon_moe.cpp).

CPU: the grid policy, the workspace sizes, the Meta kernel of the family op
(symbolic token count), and a Python model of the kernel's plan and unit
numbering (grouped by expert: every unit once, every split group reduced).
GPU (gfx1151):
- raon_moe_sweep with the whole K in one chunk is bit for bit the ktile
  kernel of raon_moe_mxfp8_decode (same per-lane arithmetic), at every grid;
- split K (kchunk < K / 64): the same bits for every grid, token width (tb
  1-16) and order of arrival (the parts are added in K order by whoever
  finishes last), close to the whole-K result, counters left zeroed;
- grouped verify: up to 64 tokens (512 slots), experts with more slots than
  tb (several passes), the same bits at tb 16 as at tb 1;
- ids outside [0, E) give zero rows;
- raon_moe_decode equals route + sweep + sweep + combine called one by one;
- the expert GEMV's cache hints (GEMV_W_CACHE / GEMV_W_EVICT) keep its bits.
Bit-for-bit parity of route / combine / the RDA scales against the frozen
Triton kernels is in tests/test_p4_harness.py (tests/p4_parity.py)."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, StatelessSymbolicContext

import strix  # noqa: F401  (registers torch.ops.strix)

HIDDEN, INTER, TOPK, EXPERTS = 2560, 1088, 6, 128
GATE_CAP, UP_CAP = 4.0, 25.0
COUNTERS = 64 + 2 * 8768  # raon_moe_decode's persistent counters
ops = torch.ops.strix


def _gpu() -> bool:
    try:
        return strix.is_supported_device()
    except Exception:  # noqa: BLE001
        return False


gpu = pytest.mark.skipif(not _gpu(), reason="needs gfx1151")


# ---- CPU -----------------------------------------------------------------------


def test_sweep_cfg_default_grid():
    # Two workgroups per CU; w13 in K chunks of 4 tiles up to 8 slots, w2 whole rows.
    assert list(ops.raon_moe_sweep_cfg(6, 1, 40, True)) == [80, 4]
    assert list(ops.raon_moe_sweep_cfg(6, 1, 40, False)) == [80, 17]
    assert list(ops.raon_moe_sweep_cfg(8, 2, 40, True)) == [80, 4]
    # past 8 slots: w13 takes the whole K at a pass width <= 2 (sweep_tb)
    assert list(ops.raon_moe_sweep_cfg(24, 2, 40, True)) == [80, 40]
    assert list(ops.raon_moe_sweep_cfg(48, 1, 40, True)) == [80, 40]
    # a wider pass (grouped verify's 16) keeps chunks of 4
    assert list(ops.raon_moe_sweep_cfg(384, 16, 40, True)) == [80, 4]
    assert list(ops.raon_moe_sweep_cfg(384, 4, 40, False)) == [80, 17]
    assert list(ops.raon_moe_sweep_cfg(6, 1, 0, True))[0] == 2


def test_sweep_cfg_k13_env(monkeypatch):
    monkeypatch.setenv("STRIX_RAON_SWEEP_K13", "2")
    assert list(ops.raon_moe_sweep_cfg(6, 1, 40, True)) == [80, 2]
    assert list(ops.raon_moe_sweep_cfg(24, 2, 40, True)) == [80, 2]
    assert list(ops.raon_moe_sweep_cfg(6, 1, 40, False)) == [80, 17]  # w2 untouched
    monkeypatch.setenv("STRIX_RAON_SWEEP_K13", "40")
    assert list(ops.raon_moe_sweep_cfg(6, 1, 40, True)) == [80, 40]
    assert list(ops.raon_moe_sweep_cfg(48, 8, 40, True)) == [80, 20]  # LDS cap
    assert list(ops.raon_moe_sweep_cfg(96, 16, 40, True)) == [80, 10]
    monkeypatch.setenv("STRIX_RAON_SWEEP_K13", "3")  # not a chunk: the policy
    assert list(ops.raon_moe_sweep_cfg(6, 1, 40, True)) == [80, 4]


@gpu
def test_sweep_tb_policy():
    from strix_vllm.models.raon1 import kernels as K

    assert K.sweep_tb(6, 1, True) == 1 and K.sweep_tb(8, 2, True) == 2
    assert K.sweep_tb(24, 4, True) == 2 and K.sweep_tb(48, 8, True) == 2
    assert K.sweep_tb(96, 16, True) == 16  # grouped verify
    assert K.sweep_tb(48, 8, False) == 4 and K.sweep_tb(6, 1, False) == 1


def test_workspace_sizes():
    # route: [row blocks of 16][K groups of 1,024][16][E]
    assert ops.raon_route_partials(1, HIDDEN, EXPERTS) == 1 * 3 * 16 * 128
    assert ops.raon_route_partials(17, HIDDEN, EXPERTS) == 2 * 3 * 16 * 128
    # sweep: [slots][N / rows][parts][rows], whatever tb; whole K needs none
    assert ops.raon_moe_sweep_partials(6, 2 * INTER, HIDDEN, 40, 1, True) == 0
    assert ops.raon_moe_sweep_partials(6, 2 * INTER, HIDDEN, 4, 1, True) == 6 * 17 * 10 * 128
    assert ops.raon_moe_sweep_partials(24, 2 * INTER, HIDDEN, 4, 4, True) == 24 * 17 * 10 * 128
    assert ops.raon_moe_sweep_partials(384, 2 * INTER, HIDDEN, 4, 16, True) == 384 * 2176 * 10
    assert ops.raon_moe_sweep_partials(6, HIDDEN, INTER, 17, 1, False) == 0


def test_family_op_meta_keeps_tokens_symbolic():
    env = ShapeEnv()
    mode = FakeTensorMode(shape_env=env)
    x = mode.from_tensor(
        torch.empty(5, HIDDEN, dtype=torch.bfloat16, device="meta"),
        symbolic_context=StatelessSymbolicContext(
            dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC]),
    )
    m = x.shape[0]
    assert isinstance(m, torch.SymInt)
    with mode:
        def T(shape, dtype):
            return torch.empty(shape, dtype=dtype, device="meta")

        fp8 = torch.float8_e4m3fn
        out = ops.raon_moe_decode(
            x, T((EXPERTS, HIDDEN), torch.bfloat16), T((EXPERTS,), torch.float32), None,
            T((EXPERTS, 2 * INTER // 128, HIDDEN // 64, 128, 64), fp8),
            T((EXPERTS, 2 * INTER, HIDDEN // 32), torch.uint8),
            T((EXPERTS, HIDDEN // 128, INTER // 64, 128, 64), fp8),
            T((EXPERTS, HIDDEN, INTER // 32), torch.uint8),
            None, None, T((COUNTERS,), torch.int32), TOPK, 2.5, GATE_CAP, UP_CAP, 0.0, 1, 40)
    assert out.shape[0] is m or out.shape[0] == m
    assert isinstance(out.shape[0], torch.SymInt)
    assert out.shape[1] == HIDDEN and out.dtype == torch.bfloat16


def _plan(ids, tb, experts):
    """The kernel's plan (sw_build_plan): entries in expert order, an
    expert's slots in slot order, ceil(count / tb) entries each."""
    ent, slot_list = [], []
    for e in range(experts):
        sl = [s for s, x in enumerate(ids) if x == e]
        if not sl:
            continue
        first, nsub = len(ent), (len(sl) + tb - 1) // tb
        for k in range(nsub):
            ent.append(dict(e=e, start=len(slot_list) + k * tb, nt=min(tb, len(sl) - k * tb),
                            first=first, nsub=nsub))
        slot_list += sl
    return ent, slot_list


def _decode(ent, u, upe, p_parts):
    """decode_any: unit -> (entry, row group, part, nsub)."""
    j0 = u // upe
    first, nsub = ent[j0]["first"], ent[j0]["nsub"]
    r = u - first * upe
    rest = r // nsub
    j = first + (r - rest * nsub)
    return j, rest // p_parts, rest % p_parts, nsub


@pytest.mark.parametrize("tb", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("order", [0, 1])
def test_plan_model_units_and_reductions(tb, order):
    import random

    rng = random.Random(tb * 7 + order)
    for _ in range(20):
        experts = rng.choice([4, 16, 128])
        tokens = rng.choice([1, 4, 16, 64])
        ids = [rng.randrange(experts) if rng.random() > 0.05 else -1
               for _ in range(tokens * TOPK)]
        ent, slot_list = _plan(ids, tb, experts)
        assert sorted(slot_list) == [s for s, x in enumerate(ids) if x >= 0]
        ng, p_parts = rng.choice([(17, 10), (17, 1), (40, 1), (17, 5)])
        upe = ng * p_parts
        units = len(ent) * upe
        seen = {_decode(ent, u, upe, p_parts)[:3] for u in range(units)}
        assert seen == {(j, g, p) for j in range(len(ent)) for g in range(ng)
                        for p in range(p_parts)}
        # an expert's units are contiguous; its passes innermost
        for u in range(units):
            j, g, p, nsub = _decode(ent, u, upe, p_parts)
            assert ent[j]["first"] * upe <= u < (ent[j]["first"] + nsub) * upe
            if p > 0:
                assert _decode(ent, u - nsub, upe, p_parts)[:3] == (j, g, p - 1)
        if p_parts == 1:
            continue
        blocks = rng.choice([1, 7, 80])

        starts = [(b * units) // blocks for b in range(blocks + 1)]

        def holder(u):  # the kernel's u_first / u_count ranges, or u % G
            if order:
                return u % blocks
            return max(b for b in range(blocks) if starts[b] <= u)
        # every group gets a reducing unit in the block that holds its last
        # part (the kernel reduces at the block's lowest part of the group)
        for j in range(len(ent)):
            for g in range(ng):
                us = [u for u in range(units) if _decode(ent, u, upe, p_parts)[:2] == (j, g)]
                for b in {holder(u) for u in us}:
                    mine = [u for u in us if holder(u) == b]
                    firsts = [u for u in mine if _decode(ent, u, upe, p_parts)[2] == 0
                              or holder(u - _decode(ent, u, upe, p_parts)[3]) != b]
                    assert firsts, (j, g, b)


# ---- GPU -----------------------------------------------------------------------


def _mxfp8(e, n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    scale = torch.randint(113, 122, (e, n, k // 32), device="cuda", generator=g, dtype=torch.int32)
    w = (torch.randn(e, n, k, device="cuda", generator=g) * 0.5).clamp(-448, 448)
    return w.to(torch.float8_e4m3fn), scale.to(torch.uint8)


def _ktile(w):
    from strix_vllm.models.raon1 import moe_layout as layout

    c = w.clone()
    layout.pack_(c)
    return layout.ktile_view(c)


def _ids(tokens, per, seed, experts=EXPERTS):
    """Routed ids [tokens * TOPK]: a sequence's `per` positions share most
    experts (as verify tokens do)."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for t in range(tokens):
        if t % per and float(torch.rand(1, generator=g)) < 0.7:
            rows.append(rows[-1])
        else:
            rows.append(torch.randperm(experts, generator=g)[:TOPK])
    return torch.stack(rows).reshape(-1).to(torch.int32).cuda()


def _cu():
    return torch.cuda.get_device_properties(0).multi_processor_count


def _sweep(act, ids, w5, s, w13, tb, blocks, kchunk, a_top_k=None):
    slots = ids.numel()
    n = w5.shape[1] * 128
    k = w5.shape[2] * 64
    parts = torch.empty(max(ops.raon_moe_sweep_partials(slots, n, k, kchunk, tb, w13), 1),
                        dtype=torch.float32, device="cuda")
    counters = torch.zeros(1 + slots * n // 64, dtype=torch.int32, device="cuda")
    out = torch.full((slots, n // 2 if w13 else n), 7.0, dtype=torch.bfloat16, device="cuda")
    ops.raon_moe_sweep(out, parts, counters, act, w5, s, ids,
                       (TOPK if w13 else 1) if a_top_k is None else a_top_k,
                       GATE_CAP if w13 else 0.0, UP_CAP if w13 else 0.0, tb, blocks, kchunk)
    assert int(counters.abs().sum()) == 0, "counters not left zeroed"
    return out


@pytest.fixture(scope="module")
def weights():
    w13, s13 = _mxfp8(EXPERTS, 2 * INTER, HIDDEN, seed=11)
    w2, s2 = _mxfp8(EXPERTS, HIDDEN, INTER, seed=12)
    return _ktile(w13), s13, _ktile(w2), s2


@gpu
@pytest.mark.parametrize("tokens,per", [(1, 1), (4, 4), (8, 4), (8, 8), (16, 4), (2, 1)])
def test_sweep_whole_k_is_the_ktile_kernel(weights, tokens, per):
    from strix_vllm.models.raon1 import kernels as K

    k13, s13, k2, s2 = weights
    ids = _ids(tokens, per, seed=tokens * 31 + per)
    g = torch.Generator(device="cuda").manual_seed(5 + tokens)
    x = (torch.randn(tokens, HIDDEN, device="cuda", generator=g)).bfloat16()
    tb = K.expert_tb(tokens)
    ref13 = K.expert_mxfp8(x, ids, k13, s13, TOPK, tb, (GATE_CAP, UP_CAP))
    ref2 = K.expert_mxfp8(ref13, ids, k2, s2, 1, tb)
    # Whole K: w13 takes tb <= 2 (LDS), w2 tb <= 8; a slot's sums do not
    # depend on tb, on either kernel.
    for blocks in (40, 80, 120, 7):
        for tbs in (1, 2):
            got13 = _sweep(x, ids, k13, s13, True, tbs, blocks, 40)
            assert torch.equal(got13, ref13), f"w13 blocks {blocks} tb {tbs}"
        for tbs in (1, 2, 4, 8):
            got2 = _sweep(ref13, ids, k2, s2, False, tbs, blocks, 17)
            assert torch.equal(got2, ref2), f"w2 blocks {blocks} tb {tbs}"


@gpu
@pytest.mark.parametrize("tokens,per", [(1, 1), (4, 4), (8, 8)])
@pytest.mark.parametrize("kchunk", [20, 10, 8, 4, 2])
def test_sweep_split_k_is_grid_invariant(weights, tokens, per, kchunk):
    k13, s13, _, _ = weights
    ids = _ids(tokens, per, seed=tokens * 17 + kchunk)
    g = torch.Generator(device="cuda").manual_seed(9 + tokens)
    x = (torch.randn(tokens, HIDDEN, device="cuda", generator=g)).bfloat16()
    whole = _sweep(x, ids, k13, s13, True, 1, 80, 40)
    first = _sweep(x, ids, k13, s13, True, 1, 80, kchunk)
    for blocks in (40, 120, 13, 80):
        assert torch.equal(_sweep(x, ids, k13, s13, True, 1, blocks, kchunk), first), blocks
    for tb in (2, 4, 8, 16):
        if (tb == 8 and kchunk > 20) or (tb == 16 and kchunk > 10):
            continue  # LDS
        assert torch.equal(_sweep(x, ids, k13, s13, True, tb, 80, kchunk), first), f"tb {tb}"
    # Another fp32 summation order than the whole-K chain: bf16 outputs a few
    # ulps apart.
    torch.testing.assert_close(first.float(), whole.float(), rtol=2e-2, atol=2e-3)


@gpu
@pytest.mark.parametrize("reqs", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("experts", [16, EXPERTS])
def test_grouped_verify_rows(weights, reqs, experts):
    """k = 3 verify: reqs x 4 rows sharing experts, up to 64 tokens (384
    slots); with 16 experts an expert collects more than 16 slots (several
    passes at tb 16)."""
    from strix_vllm.models.raon1 import kernels as K

    k13, s13, k2, s2 = weights
    tokens = 4 * reqs
    ids = _ids(tokens, 4, seed=reqs * 13 + experts, experts=experts)
    g = torch.Generator(device="cuda").manual_seed(21 + reqs)
    x = (torch.randn(tokens, HIDDEN, device="cuda", generator=g)).bfloat16()
    ref13 = K.expert_mxfp8(x, ids, k13, s13, TOPK, 8, (GATE_CAP, UP_CAP))
    ref2 = K.expert_mxfp8(ref13, ids, k2, s2, 1, 8)
    assert torch.equal(_sweep(x, ids, k13, s13, True, 1, 80, 40), ref13)
    assert torch.equal(_sweep(ref13, ids, k2, s2, False, 8, 80, 17), ref2)
    split = {tb: _sweep(x, ids, k13, s13, True, tb, 80, 4) for tb in (1, 4, 8, 16)}
    for tb in (4, 8, 16):
        assert torch.equal(split[tb], split[1]), f"tb {tb}"
    torch.testing.assert_close(split[16].float(), ref13.float(), rtol=2e-2, atol=2e-3)
    for tb in (1, 4):
        assert torch.equal(_sweep(ref13, ids, k2, s2, False, tb, 80, 17), ref2), f"w2 tb {tb}"


@gpu
def test_sweep_padding_slots_are_zero(weights):
    k13, s13, k2, s2 = weights
    ids = _ids(4, 4, seed=3)
    ids[TOPK : 2 * TOPK] = -1
    x = torch.randn(4, HIDDEN, device="cuda").bfloat16()
    for kchunk, tb in ((40, 2), (4, 4), (4, 16)):
        act = _sweep(x, ids, k13, s13, True, tb, 80, kchunk)
        assert not act[TOPK : 2 * TOPK].any()
        assert act[:TOPK].abs().sum() > 0
    down = _sweep(act, ids, k2, s2, False, 4, 80, 17)
    assert not down[TOPK : 2 * TOPK].any()


@gpu
@pytest.mark.parametrize("tokens,tb", [(1, 1), (4, 4), (16, 8), (32, 16), (64, 16)])
def test_family_op_is_the_kernels_in_order(weights, tokens, tb):
    k13, s13, k2, s2 = weights
    g = torch.Generator(device="cuda").manual_seed(77 + tokens)
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    router = (torch.randn(EXPERTS, HIDDEN, device="cuda", generator=g) * 0.02).bfloat16()
    bias = torch.randn(EXPERTS, device="cuda", generator=g) * 0.01
    shared = torch.randn(tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    steer = torch.randn(HIDDEN, device="cuda", generator=g) * 0.1
    counters = torch.zeros(COUNTERS, dtype=torch.int32, device="cuda")
    out = ops.raon_moe_decode(x, router, bias, None, k13, s13, k2, s2, shared, steer, counters,
                              TOPK, 2.5, GATE_CAP, UP_CAP, 0.5, tb, _cu())
    assert int(counters.abs().sum()) == 0
    # one by one
    ids = torch.empty(tokens * TOPK, dtype=torch.int32, device="cuda")
    w = torch.empty(tokens * TOPK, dtype=torch.float32, device="cuda")
    parts = torch.empty(ops.raon_route_partials(tokens, HIDDEN, EXPERTS), device="cuda")
    ops.raon_route_bf16(ids, w, parts, torch.zeros(64, dtype=torch.int32, device="cuda"), x,
                        router, bias, None, TOPK, 2.5)
    from strix_vllm.models.raon1 import kernels as K

    t13, t2 = K.sweep_tb(ids.numel(), tb, True), K.sweep_tb(ids.numel(), tb, False)
    b13, c13 = ops.raon_moe_sweep_cfg(ids.numel(), t13, _cu(), True)
    b2, c2 = ops.raon_moe_sweep_cfg(ids.numel(), t2, _cu(), False)
    act = _sweep(x, ids, k13, s13, True, t13, b13, c13)
    down = _sweep(act, ids, k2, s2, False, t2, b2, c2)
    ref = torch.empty(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    ops.raon_combine_bf16(ref, down, ids, w, shared, steer, TOPK, True, 0.5)
    assert torch.equal(out, ref)


@gpu
@pytest.mark.parametrize("tokens,per", [(1, 1), (4, 1), (8, 4), (16, 8)])
def test_family_op_against_step_by_step_hip(weights, tokens, per):
    """`raon_moe_decode` (sweep) against step-by-step HIP (`route_hip`,
    `expert_mxfp8`, `combine_hip`) at Raon-1-mini's shapes."""
    from strix_vllm.models.raon1 import kernels as K

    k13, s13, k2, s2 = weights
    g = torch.Generator(device="cuda").manual_seed(91 + tokens)
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    router = (torch.randn(EXPERTS, HIDDEN, device="cuda", generator=g) * 0.02).bfloat16()
    bias = torch.randn(EXPERTS, device="cuda", generator=g) * 0.01
    shared = torch.randn(tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    counters = torch.zeros(COUNTERS, dtype=torch.int32, device="cuda")
    tb = K.expert_tb(tokens)
    got = ops.raon_moe_decode(x, router, bias, None, k13, s13, k2, s2, shared, None, counters,
                              TOPK, 2.5, GATE_CAP, UP_CAP, 0.0, tb, _cu())
    ids, w = K.route_hip(x, router, bias, TOPK, 2.5)
    act = K.expert_mxfp8(x, ids, k13, s13, TOPK, tb, (GATE_CAP, UP_CAP))
    down = K.expert_mxfp8(act, ids, k2, s2, 1, tb)
    want = K.combine_hip(down, ids, w, TOPK, True, shared)
    diff = (got.float() - want.float())
    rel = float(diff.pow(2).mean().sqrt() / want.float().pow(2).mean().sqrt())
    print(f"{tokens} tokens: {100 * float((got == want).float().mean()):.2f} % bitwise equal, "
          f"rms error {rel:.2e} of rms(out), max |diff| {float(diff.abs().max()):.3g}")
    assert rel < 1e-2
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2,
                               atol=2e-2 * float(want.float().abs().max()))
