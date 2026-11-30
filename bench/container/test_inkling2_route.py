"""libstrix's one-launch Inkling 2 MoE routing for up to 16 tokens
(`inkling2_moe.route_bf16_fused`, `STRIX_DISABLE=inkling2_route` turns it
off) against the port's unfused kernels (`route_bf16_unfused`: router
`k_group_partials`, `_route_tokens_kernel`, bf16 scatter) on Inkling 2 Mini's
shapes (hidden 2304, 128 experts, top-8):

- the router's K-group partials, bitwise;
- each (token, slot)'s expert and routing weight, bitwise, on random,
  tie-heavy (duplicate router rows, saturated sigmoids, all-zero rows) and
  padded batches; the tile layout (experts per tile, tile ends, counts, the
  routed-row list per expert) and the gathered token / copied bf16 rows;
- the same under CUDA graph replay (the kernel resets its count and masks);
- the whole `moe_forward` (NVFP4 and MXFP8 experts) with the fused routing
  on and off, bitwise.

The unfused kernels order a tile's rows by atomics, the fused one by token:
rows are compared through `src2dst`, not by position. Run inside the image:

    python -m pytest -q bench/container/test_inkling2_route.py
"""

from types import SimpleNamespace

import pytest
import torch
from strix_vllm import inkling2_moe as p
from vllm.models.inkling2.amd.ops.linear import k_group_partials
from vllm.models.inkling2.amd.ops.moe import NUM_COUNTERS
from vllm.models.inkling2.amd.ops.triton_bmm import expert_plan

H, E, TOPK, ROUTE_SCALE = 2304, 128, 8, 8.0
TOKENS = list(range(1, 17))
KINDS = ["random", "dup_rows", "saturated", "zeros", "padding"]


def make_gate(kind, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(E, H, device="cuda", generator=g) * 0.02
    bias = torch.randn(E, device="cuda", generator=g) * 0.01
    if kind == "dup_rows":
        # Experts 4i..4i+3 share a router row and a bias: their logits tie
        # exactly, so the lower index must win.
        w = w[::4].repeat_interleave(4, 0)
        bias = bias[::4].repeat_interleave(4, 0)
    if kind in ("saturated", "zeros"):
        bias = torch.zeros(E, device="cuda")
    return SimpleNamespace(
        weight=w.to(torch.bfloat16).contiguous(),
        bias=bias.float().contiguous(),
        topk=TOPK,
        route_scale=ROUTE_SCALE,
        counters=torch.zeros(NUM_COUNTERS, dtype=torch.int32, device="cuda"),
    )


def make_x(kind, tokens, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, H, device="cuda", generator=g)
    if kind == "saturated":
        # sigmoid(logit) rounds to 1.0 for most experts: selection ties.
        x = x * 200.0
    if kind == "zeros":
        x[::2] = 0.0  # every logit 0: the lowest indices win
    return x.to(torch.bfloat16).contiguous()


def make_padding(kind, tokens):
    if kind != "padding":
        return None
    pad = torch.zeros(tokens, dtype=torch.bool, device="cuda")
    pad[1::3] = True
    return pad


def counts():
    return torch.zeros(E, dtype=torch.int32, device="cuda")


_BOUNDS = []


def bounds():
    """The local expert range [0, E), made once (not inside a capture)."""
    if not _BOUNDS:
        _BOUNDS.append(torch.tensor([0, E], dtype=torch.int32, device="cuda"))
    return _BOUNDS[0]


def route(fused, gate, x, cnt, plan, padding=None, gather=True, partials=None):
    args = (x, gate.weight, gate.bias, gate.counters, cnt, TOPK, ROUTE_SCALE, bounds(), plan, padding, gather)
    if fused:
        return p.route_bf16_fused(*args, partials=partials)
    return p.route_bf16_unfused(*args)


def layout(out, x, plan, gather):
    """The routing as data that does not depend on the order of a tile's
    rows: per (token, slot) (expert, weight bits) or None, the tile table,
    the routed-row list as (expert, sorted tokens) per expert, and whether
    every layout row holds its token."""
    (src2dst, gammas, rows, tiles), values = out
    tokens = x.shape[0]
    tile, m = plan.tile, plan.max_ctas
    tiles = tiles.cpu()
    num_tiles, padded, routed = tiles[2 * m : 2 * m + 3].tolist()
    s2d = src2dst.cpu().view(tokens, TOPK)
    gam = gammas.cpu().view(torch.int32)
    slots, row_token = {}, {}
    for t in range(tokens):
        for s in range(TOPK):
            d = int(s2d[t, s])
            if d < 0:
                slots[(t, s)] = None
                continue
            assert d not in row_token, f"layout row {d} taken twice"
            row_token[d] = t
            slots[(t, s)] = (int(tiles[d // tile]), int(gam[d]))
    assert len(row_token) == routed
    # The routed rows, expert after expert.
    per_expert = []
    for d in rows.cpu()[:routed].tolist():
        e = int(tiles[d // tile])
        if not per_expert or per_expert[-1][0] != e:
            per_expert.append((e, []))
        per_expert[-1][1].append(row_token[d])
    per_expert = [(e, sorted(ts)) for e, ts in per_expert]
    if gather:
        v = values.cpu()
        holds = all(int(v[d]) == t for d, t in row_token.items())
    else:
        holds = all(torch.equal(values[d], x[t]) for d, t in row_token.items())
    return {
        "slots": slots,
        "tiles": (num_tiles, padded, routed, tiles[:num_tiles].tolist(), tiles[m : m + num_tiles].tolist()),
        "rows": per_expert,
        "holds": holds,
    }, row_token


def assert_same_routing(got, ref, x, plan, gather):
    lg, row_token = layout(got, x, plan, gather)
    lr, _ = layout(ref, x, plan, gather)
    assert lg["holds"] and lr["holds"]
    for key in ("tiles", "rows"):
        assert lg[key] == lr[key], key
    bad = [k for k in lr["slots"] if lg["slots"][k] != lr["slots"][k]]
    assert not bad, f"{len(bad)} (token, slot)s differ, first {bad[0]}: {lg['slots'][bad[0]]} vs {lr['slots'][bad[0]]}"
    # The fused layout puts a tile's rows in token order.
    for d, t in row_token.items():
        if d % plan.tile:
            assert row_token[d - 1] < t


@pytest.mark.parametrize("bn", [16, 32])
@pytest.mark.parametrize("tokens", [1, 3, 8, 13, 16])
def test_partials_bitwise(tokens, bn, monkeypatch):
    monkeypatch.setattr(p, "FUSED_ROUTE_BN", bn)
    gate = make_gate("random")
    x = make_x("random", tokens)
    plan = expert_plan(tokens, TOPK, E)
    tp = 1 << (tokens - 1).bit_length()
    part = torch.full((3, tp, E), float("nan"), device="cuda")
    route(True, gate, x, counts(), plan, partials=part)
    ref = k_group_partials(x, gate.weight)
    assert ref.shape == (3, tokens, E)
    assert torch.equal(part[:, :tokens], ref)
    assert torch.equal(part[:, tokens:], torch.zeros_like(part[:, tokens:]))


@pytest.mark.parametrize("gather", [True, False])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tokens", TOKENS)
def test_routing_matches_unfused(tokens, kind, gather):
    gate = make_gate(kind)
    x = make_x(kind, tokens)
    pad = make_padding(kind, tokens)
    plan = expert_plan(tokens, TOPK, E)
    assert p.fused_route_ok(tokens, TOPK, E, plan)
    c_ref, c_new = counts(), counts()
    ref = route(False, gate, x, c_ref, plan, pad, gather)
    got = route(True, gate, x, c_new, plan, pad, gather)
    torch.cuda.synchronize()
    assert_same_routing(got, ref, x, plan, gather)
    # Both leave their counters and counts zeroed for the next launch.
    assert not gate.counters.any() and not c_ref.any() and not c_new.any()
    if pad is not None:
        s2d = got[0][0].view(tokens, TOPK)
        assert (s2d[pad] == -1).all()


@pytest.mark.parametrize("gather", [True, False])
@pytest.mark.parametrize("tokens", [1, 2, 5, 8, 16])
def test_routing_under_cuda_graph(tokens, gather):
    gate = make_gate("random")
    plan = expert_plan(tokens, TOPK, E)
    cnt = counts()
    x = make_x("random", tokens, seed=100)
    route(True, gate, x, cnt, plan, gather=gather)  # compile outside capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        route(True, gate, x, cnt, plan, gather=gather)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = route(True, gate, x, cnt, plan, gather=gather)
    for i, kind in enumerate(["random", "dup_rows", "saturated", "zeros", "random"]):
        if kind != "random":
            g2 = make_gate(kind, seed=i)
            gate.weight.copy_(g2.weight)
            gate.bias.copy_(g2.bias)
        x.copy_(make_x(kind, tokens, seed=200 + i))
        for _ in range(2):  # twice in a row: the count and masks reset
            graph.replay()
        torch.cuda.synchronize()
        ref = route(False, gate, x, counts(), plan, gather=gather)
        torch.cuda.synchronize()
        assert_same_routing(out, ref, x, plan, gather)
        assert not gate.counters.any() and not cnt.any()


def make_experts(nvfp4, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    inter = 1152
    ex = SimpleNamespace(
        nvfp4=nvfp4, topk=TOPK, num_experts=E, ep_size=1, gate_cap=4.0, up_cap=25.0,
        hidden_size=H, intermediate_size=inter, expert_bounds=bounds(), counts=counts(),
    )
    ex.plan = lambda tokens: expert_plan(tokens, TOPK, E)
    for name, (n, k) in (("w13", (2 * inter, H)), ("w2", (H, inter))):
        if nvfp4:
            w = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device="cuda", generator=g)
            sc = (torch.rand(E, n, k // 16, device="cuda", generator=g) * 0.5 + 0.25).to(torch.float8_e4m3fn)
            setattr(ex, f"{name}_weight_amax", torch.rand(E, device="cuda", generator=g) + 0.5)
            setattr(ex, f"{name}_weight_outer_scale_denominator", torch.tensor([2688.0], device="cuda"))
        else:
            w = (torch.randn(E, n, k, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
            sc = torch.randint(115, 125, (E, n, k // 32), dtype=torch.uint8, device="cuda", generator=g)
        setattr(ex, f"{name}_weight", w)
        setattr(ex, f"{name}_weight_scale", sc)
    return ex


@pytest.fixture(scope="module", params=[True, False], ids=["nvfp4", "mxfp8"])
def moe_module(request):
    return SimpleNamespace(gate=make_gate("random"), experts=make_experts(request.param))


@pytest.mark.parametrize("tokens", TOKENS)
def test_moe_forward_matches_unfused_routing(moe_module, tokens, monkeypatch):
    x = make_x("random", tokens, seed=7)
    monkeypatch.setattr(p, "FUSED_ROUTE", False)
    ref = p.moe_forward(moe_module, x)
    monkeypatch.setattr(p, "FUSED_ROUTE", True)
    got = p.moe_forward(moe_module, x)
    torch.cuda.synchronize()
    assert torch.isfinite(ref).all()
    # A row's GEMV / SwiGLU / combine arithmetic does not depend on its
    # place in the tile: bitwise.
    assert torch.equal(got, ref), f"max diff {(got - ref).abs().max().item():.3g}"
    assert not moe_module.gate.counters.any() and not moe_module.experts.counts.any()


def test_disable_name_turns_it_off(monkeypatch):
    plan = expert_plan(4, TOPK, E)
    assert p.fused_route_ok(4, TOPK, E, plan) == p.FUSED_ROUTE
    monkeypatch.setattr(p, "FUSED_ROUTE", False)
    assert not p.fused_route_ok(4, TOPK, E, plan)
    monkeypatch.setattr(p, "FUSED_ROUTE", True)
    assert not p.fused_route_ok(17, TOPK, E, expert_plan(17, TOPK, E))
