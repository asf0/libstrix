"""libstrix's Inkling 2 expert GEMMs (NVFP4 and MXFP8) against a torch
reference that decodes the same bytes, and the MXFP8 port's bmm. Run inside the image:

    python -m pytest -q bench/container/test_inkling2_nvfp4_bmm.py
"""

import pytest
import strix  # noqa: F401
import torch
from strix_vllm.models.inkling2.moe import pretile_nvfp4
from vllm.models.inkling2.amd.ops.triton_bmm import ExpertPlan, bmm


def _run_nvfp4(act, w, s, amax, den, tiles, plan, gammas=None, caps=(0.0, 0.0), row_token=None):
    out = torch.empty(
        (plan.rows, w.shape[1] // 2 if gammas is not None else w.shape[1]),
        dtype=torch.bfloat16,
        device=act.device,
    )
    if plan.tile == 16 and plan.max_ctas <= 152:
        torch.ops.strix.nvfp4_moe_gemv(
            out, act, w, s, amax, den, tiles, plan.max_ctas, plan.tile,
            gammas, *caps, row_token,
        )
    elif plan.tile >= 64:
        torch.ops.strix.nvfp4_moe_wmma(
            out, act, w, s, amax, den, tiles, plan.max_ctas, plan.tile,
            gammas, *caps, row_token,
        )
    else:
        torch.ops.strix.inkling_moe_gemm(
            out, act, w, s, amax, den, tiles, plan.max_ctas, plan.tile,
            gammas, *caps, row_token, 0,
        )
    return out


def _run_mxfp8(act, w, s, tiles, plan, gammas=None, caps=(0.0, 0.0), row_token=None):
    out = torch.empty(
        (plan.rows, w.shape[1] // 2 if gammas is not None else w.shape[1]),
        dtype=torch.bfloat16,
        device=act.device,
    )
    torch.ops.strix.inkling_moe_gemm(
        out, act, w, s, None, None, tiles, plan.max_ctas, plan.tile,
        gammas, *caps, row_token, 0,
    )
    return out


def _situ_ref(gate_up, gammas, gate_cap, up_cap):
    v = gate_up.float()
    g, u = v[:, 0::2], v[:, 1::2]
    sg = torch.sigmoid(g)
    g_soft = gate_cap * torch.tanh(g / gate_cap)
    u_soft = up_cap * torch.tanh(u / up_cap)
    return ((g_soft * sg) * u_soft * gammas[:, None]).to(torch.bfloat16)

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def decode(weight, scale, amax, denominator):
    """[E, N, K // 2] uint8, [E, N, K // 16] e4m3 -> fp32 [E, N, K]."""
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2).long()
    values = E2M1[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    blocks = scale.float().repeat_interleave(16, dim=-1)
    return values * blocks * (amax / denominator)[:, None, None]


@pytest.mark.parametrize(
    "tile,rows",
    [
        (16, 5),
        (16, 16),
        (32, 23),
        (64, 40),
        (128, 50),
        (128, 100),
        (256, 150),
        (256, 200),
        (256, 250),
        (512, 400),
    ],
)
def test_gemm_nvfp4_matches_reference(tile, rows):
    torch.manual_seed(0)
    num_experts, n, k = 3, 256, 384
    weight = torch.randint(0, 256, (num_experts, n, k // 2), dtype=torch.uint8)
    scale = (torch.rand(num_experts, n, k // 16) * 2 + 0.1).to(torch.float8_e4m3fn)
    amax = torch.rand(num_experts) + 0.5
    denominator = torch.tensor([6.0 * 448.0])
    # Two tiles: expert 2 then expert 0, each with `rows` routed rows.
    experts = [2, 0]
    max_ctas = len(experts)
    plan = ExpertPlan(tile=tile, max_ctas=max_ctas)
    tiles = torch.zeros(2 * max_ctas + 1, dtype=torch.int32)
    for t, e in enumerate(experts):
        tiles[t] = e
        tiles[max_ctas + t] = t * tile + rows
    tiles[2 * max_ctas] = max_ctas
    act = (torch.randn(plan.rows, k) * 2).to(torch.float8_e4m3fn)

    dev = torch.device("cuda")
    gpu = [t.to(dev) for t in (weight, scale, amax, denominator, tiles)]
    gpu[0], gpu[1] = pretile_nvfp4(gpu[0], gpu[1])
    out = _run_nvfp4(act.to(torch.bfloat16).to(dev), *gpu, plan).float().cpu()

    w = decode(weight, scale, amax, denominator)
    for t, e in enumerate(experts):
        sl = slice(t * tile, t * tile + rows)
        ref = act[sl].float() @ w[e].T
        torch.testing.assert_close(out[sl], ref, rtol=2e-2, atol=2e-2 * ref.abs().max())


@pytest.mark.parametrize("scale_lo", [120, 100])  # 100: outside mxfp8_moe_wmma's range
@pytest.mark.parametrize("bf16_act", [False, True])
@pytest.mark.parametrize(
    "tile,rows",
    [
        (16, 1), (16, 7), (64, 40), (128, 20), (128, 50), (128, 100), (256, 150), (256, 200),
        (512, 400),
    ],
)
def test_bmm_mxfp8_decode_matches_reference(tile, rows, bf16_act, scale_lo):
    torch.manual_seed(0)
    num_experts, n, k = 3, 256, 384
    weight = (torch.randn(num_experts, n, k) * 0.5).to(torch.float8_e4m3fn)
    scale = torch.randint(scale_lo, 130, (num_experts, n, k // 32), dtype=torch.uint8)
    experts = [2, 0]
    max_ctas = len(experts)
    plan = ExpertPlan(tile=tile, max_ctas=max_ctas)
    tiles = torch.zeros(2 * max_ctas + 1, dtype=torch.int32)
    for t, e in enumerate(experts):
        tiles[t] = e
        tiles[max_ctas + t] = t * tile + rows
    tiles[2 * max_ctas] = max_ctas
    act = (torch.randn(plan.rows, k) * 2).to(torch.float8_e4m3fn)
    act_scale = torch.full((plan.rows, k // 32), 127, dtype=torch.uint8)
    dev = torch.device("cuda")
    gpu = [t.to(dev) for t in (weight, scale, tiles)]
    if bf16_act:
        out = _run_mxfp8(act.to(torch.bfloat16).to(dev), *gpu, plan)
    else:
        out = bmm(act.to(dev), act_scale.to(dev), *gpu, plan)
    out = out.float().cpu()
    w = weight.float() * torch.exp2(scale.float() - 127).repeat_interleave(32, -1)
    for t, e in enumerate(experts):
        sl = slice(t * tile, t * tile + rows)
        ref = act[sl].float() @ w[e].T
        torch.testing.assert_close(out[sl], ref, rtol=2e-2, atol=2e-2 * ref.abs().max())


@pytest.mark.parametrize("tokens", [17, 300])
@pytest.mark.parametrize("streams,broadcast", [(1, False), (3, True), (3, False)])
def test_hip_loop_unfused_matches_pytorch(tokens, streams, broadcast):
    from strix_vllm.models.inkling2.loop import blend_rms_norm, pair_rms_norm

    torch.manual_seed(0)
    dev = torch.device("cuda")
    d, rank = 2304, 64
    if broadcast:  # local layers: one dest and norm weight for all streams
        dest = torch.randn(1, tokens, d, device=dev).expand(streams, -1, -1)
        norm_weight = (torch.rand(1, d, device=dev) + 0.5).expand(streams, -1)
    else:
        dest = torch.randn(streams, tokens, d, device=dev)
        norm_weight = torch.rand(streams, d, device=dev) + 0.5
    message = torch.randn(streams, tokens, d, device=dev)
    down = (torch.randn(streams, rank, 2 * d, device=dev) * 0.02).to(torch.bfloat16)
    up = (torch.randn(streams, 2 * d, rank, device=dev) * 0.1).to(torch.bfloat16)
    pair = pair_rms_norm(dest, message)
    hidden = torch.bmm(pair, down.transpose(1, 2))
    gain_forget = torch.bmm(hidden, up.transpose(1, 2), out_dtype=torch.float32)
    got = blend_rms_norm(dest, message, gain_forget, norm_weight, 1e-6)
    gain = torch.tanh(gain_forget[..., :d])
    forget = torch.tanh(gain_forget[..., d:])
    x = (1.0 - forget) * dest + gain * message
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    ref = (x * rstd * norm_weight.float()[:, None, :]).to(torch.bfloat16)
    torch.testing.assert_close(got.float(), ref.float(), rtol=1.6e-2, atol=1e-2)


@pytest.mark.parametrize("rows", [1, 7, 16])
def test_nvfp4_tile_gemv_matches_reference(rows):
    torch.manual_seed(0)
    num_experts, n, k, tile = 3, 256, 384, 16
    weight = torch.randint(0, 256, (num_experts, n, k // 2), dtype=torch.uint8)
    scale = (torch.rand(num_experts, n, k // 16) * 2 + 0.1).to(torch.float8_e4m3fn)
    amax = torch.rand(num_experts) + 0.5
    denominator = torch.tensor([6.0 * 448.0])
    experts = [2, 0, 1]
    max_ctas = len(experts)
    plan = ExpertPlan(tile=tile, max_ctas=max_ctas)
    tiles = torch.zeros(2 * max_ctas + 1, dtype=torch.int32)
    for t, e in enumerate(experts):
        tiles[t] = e
        tiles[max_ctas + t] = t * tile + max(rows - t, 1)
    tiles[2 * max_ctas] = max_ctas
    act = torch.randn(plan.rows, k).to(torch.bfloat16)
    dev = torch.device("cuda")
    gpu = [t.to(dev) for t in (weight, scale, amax, denominator, tiles)]
    gpu[0], gpu[1] = pretile_nvfp4(gpu[0], gpu[1])
    out = _run_nvfp4(act.to(dev), *gpu, plan).float().cpu()
    w = decode(weight, scale, amax, denominator)
    for t, e in enumerate(experts):
        sl = slice(t * tile, t * tile + max(rows - t, 1))
        ref = act[sl].float() @ w[e].T
        torch.testing.assert_close(out[sl], ref, rtol=2e-2, atol=2e-2 * ref.abs().max())


@pytest.mark.parametrize("gather", [False, True])
# Tile 16: the HIP GEMV's epilogue; tile 32: GEMM v2; larger tiles: WMMA.
@pytest.mark.parametrize(
    "tile,rows",
    [(16, 5), (16, 16), (64, 40), (128, 20), (128, 80), (128, 100), (256, 150), (256, 250),
     (512, 400)],
)
def test_wmma_swiglu_matches_gemm_then_swiglu(tile, rows, gather):
    from types import SimpleNamespace

    torch.manual_seed(0)
    dev = torch.device("cuda")
    num_experts, n, k = 3, 512, 384
    weight = torch.randint(0, 256, (num_experts, n, k // 2), dtype=torch.uint8)
    scale = (torch.rand(num_experts, n, k // 16) * 2 + 0.1).to(torch.float8_e4m3fn)
    weight, scale = pretile_nvfp4(weight.to(dev), scale.to(dev))
    experts = SimpleNamespace(
        nvfp4=True,
        w13_weight=weight,
        w13_weight_scale=scale,
        w13_weight_amax=(torch.rand(num_experts) * 4 + 1).to(dev),
        w13_weight_outer_scale_denominator=torch.tensor([6.0 * 448.0], device=dev),
        gate_cap=4.0,  # Inkling 2 Mini's softcaps
        up_cap=25.0,
    )
    experts_order = [2, 0]
    max_ctas = len(experts_order)
    plan = ExpertPlan(tile=tile, max_ctas=max_ctas)
    tiles = torch.zeros(2 * max_ctas + 3, dtype=torch.int32)
    routed = []
    for t, e in enumerate(experts_order):
        tiles[t] = e
        tiles[max_ctas + t] = t * tile + rows
        routed += range(t * tile, t * tile + rows)
    tiles[2 * max_ctas] = max_ctas
    tiles = tiles.to(dev)
    act = torch.randn(plan.rows, k, device=dev).to(torch.bfloat16)
    gammas = torch.rand(plan.rows, device=dev) + 0.1
    routed = torch.tensor(routed, dtype=torch.int32, device=dev)

    if gather:  # layout rows read token rows of a smaller x
        tokens = torch.randn(37, k, device=dev).to(torch.bfloat16)
        row_token = torch.randint(0, 37, (plan.rows,), dtype=torch.int32, device=dev)
        act.copy_(tokens[row_token.long()])
        gate_up = _run_nvfp4(
            act, experts.w13_weight, experts.w13_weight_scale,
            experts.w13_weight_amax, experts.w13_weight_outer_scale_denominator,
            tiles, plan,
        )
        ref = _situ_ref(gate_up, gammas, 4.0, 25.0)
        got = _run_nvfp4(
            tokens, experts.w13_weight, experts.w13_weight_scale,
            experts.w13_weight_amax, experts.w13_weight_outer_scale_denominator,
            tiles, plan, gammas, (4.0, 25.0), row_token,
        )
    else:
        gate_up = _run_nvfp4(
            act, experts.w13_weight, experts.w13_weight_scale,
            experts.w13_weight_amax, experts.w13_weight_outer_scale_denominator,
            tiles, plan,
        )
        ref = _situ_ref(gate_up, gammas, 4.0, 25.0)
        got = _run_nvfp4(
            act, experts.w13_weight, experts.w13_weight_scale,
            experts.w13_weight_amax, experts.w13_weight_outer_scale_denominator,
            tiles, plan, gammas, (4.0, 25.0),
        )
    ref, got = ref[routed.long()].float(), got[routed.long()].float()
    torch.testing.assert_close(got, ref, rtol=1.6e-2, atol=1e-3 * ref.abs().max())


# Rows per expert that leave remainders past a 128-row boundary. At TILE >= 128
# an expert of 129-192 rows runs as one M128+64 block (the 1-64 rows after its
# full block, in its own tile or its next tile, ride on the weight tiles it
# decoded); a remainder after two or more full blocks (267, 520) runs as M64,
# a larger one as M128, an expert of at most 64 rows as M64.
SPILL_COUNTS = {
    "mixed": [139, 64, 100, 128, 150, 160, 192, 200, 267],
    "all139": [139, 139, 139, 139],
    "edges": [11, 0, 65, 129, 193, 256, 320, 449, 1, 520],
}


def _spill_layout(counts, tile, spare=2):
    """The port's `_place_experts` layout of experts 0..len(counts)-1 with
    `counts` rows, plus `spare` launched tiles past the last holding stale
    entries. Returns (tiles, max_ctas, {expert: first layout row})."""
    used = sum(-(-c // tile) for c in counts)
    max_ctas = used + spare
    tiles = torch.zeros(2 * max_ctas + 3, dtype=torch.int32)
    starts, t = {}, 0
    for e, c in enumerate(counts):
        starts[e] = t * tile
        for _ in range(-(-c // tile)):
            tiles[t] = e
            tiles[max_ctas + t] = min((t + 1) * tile, starts[e] + c)
            t += 1
    for t in range(used, max_ctas):  # stale: must be ignored
        tiles[t] = 0
        tiles[max_ctas + t] = (t + 1) * tile
    tiles[2 * max_ctas] = used
    tiles[2 * max_ctas + 1] = used * tile
    tiles[2 * max_ctas + 2] = sum(counts)
    return tiles, max_ctas, starts


def _spill_weights(fmt, num_experts, n, k):
    """(gpu args for the op, fp32 [E, N, K] reference weights)."""
    dev = torch.device("cuda")
    if fmt == "nvfp4":
        weight = torch.randint(0, 256, (num_experts, n, k // 2), dtype=torch.uint8)
        scale = (torch.rand(num_experts, n, k // 16) * 2 + 0.1).to(torch.float8_e4m3fn)
        amax = torch.rand(num_experts) + 0.5
        denominator = torch.tensor([6.0 * 448.0])
        w = decode(weight, scale, amax, denominator)
        wt, st = pretile_nvfp4(weight.to(dev), scale.to(dev))
        return (wt, st, amax.to(dev), denominator.to(dev)), w
    weight = (torch.randn(num_experts, n, k) * 0.5).to(torch.float8_e4m3fn)
    scale = torch.randint(120, 130, (num_experts, n, k // 32), dtype=torch.uint8)
    w = weight.float() * torch.exp2(scale.float() - 127).repeat_interleave(32, -1)
    return (weight.to(dev), scale.to(dev)), w


def _spill_run(fmt, wargs, counts, tile, act, row_token, n):
    """Runs the op on the layout; returns (out cpu, starts, routed mask)."""
    tiles, max_ctas, starts = _spill_layout(counts, tile)
    rows = max_ctas * tile
    dev = torch.device("cuda")
    out = torch.full((rows, n), 7.0, dtype=torch.bfloat16, device=dev)
    token = row_token[:rows].contiguous() if row_token is not None else None
    a = act if row_token is not None else act[:rows].contiguous()
    op = torch.ops.strix.nvfp4_moe_wmma if fmt == "nvfp4" else torch.ops.strix.mxfp8_moe_wmma
    op(out, a, *wargs, tiles.to(dev), max_ctas, tile, None, 0.0, 0.0, token)
    routed = torch.zeros(rows, dtype=torch.bool)
    for e, c in enumerate(counts):
        routed[starts[e] : starts[e] + c] = True
    return out.float().cpu(), starts, routed


@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.parametrize("counts", list(SPILL_COUNTS))
@pytest.mark.parametrize("tile", [64, 128, 256])
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_wmma_spill_rows_match_reference(fmt, tile, counts, gather):
    torch.manual_seed(0)
    counts = SPILL_COUNTS[counts]
    n, k = 256, 384
    dev = torch.device("cuda")
    wargs, w = _spill_weights(fmt, len(counts), n, k)
    # Rows of the largest layout (spare tiles included) among the tiles used.
    max_rows = max(_spill_layout(counts, t)[1] * t for t in (64, tile))
    if gather:  # layout rows read token rows of a smaller x
        act = torch.randn(37, k).to(torch.bfloat16)
        row_token = torch.randint(0, 37, (max_rows,), dtype=torch.int32)
        layout_act = act[row_token.long()]
        act_dev, token_dev = act.to(dev), row_token.to(dev)
    else:
        act = torch.randn(max_rows, k).to(torch.bfloat16)
        layout_act = act
        act_dev, token_dev = act.to(dev), None

    out, starts, routed = _spill_run(fmt, wargs, counts, tile, act_dev, token_dev, n)
    # Padding rows are never written.
    assert (out[~routed] == 7.0).all()
    for e, c in enumerate(counts):
        if c == 0:
            continue
        sl = slice(starts[e], starts[e] + c)
        ref = layout_act[sl].float() @ w[e].T
        torch.testing.assert_close(out[sl], ref, rtol=2e-2, atol=2e-2 * ref.abs().max())

    if tile > 64 and not gather:
        # A row's sums do not depend on which block computes it: tile 64 runs
        # every row in M64 blocks, with the same K order.
        _, _, starts64 = _spill_layout(counts, 64)
        act64 = torch.zeros(max_rows, k, dtype=torch.bfloat16)
        for e, c in enumerate(counts):  # the same rows in the tile-64 layout
            act64[starts64[e] : starts64[e] + c] = act[starts[e] : starts[e] + c]
        out64, _, _ = _spill_run(fmt, wargs, counts, 64, act64.to(dev), None, n)
        for e, c in enumerate(counts):
            assert torch.equal(
                out[starts[e] : starts[e] + c], out64[starts64[e] : starts64[e] + c]
            ), f"expert {e} ({c} rows)"


@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.parametrize("counts", ["mixed", "edges"])
@pytest.mark.parametrize("tile", [64, 128, 256])
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_wmma_spill_swiglu_matches_gemm_then_swiglu(fmt, tile, counts, gather):
    from types import SimpleNamespace

    torch.manual_seed(0)
    dev = torch.device("cuda")
    counts = SPILL_COUNTS[counts]
    n, k = 512, 384
    wargs, _ = _spill_weights(fmt, len(counts), n, k)
    if fmt == "nvfp4":
        experts = SimpleNamespace(
            nvfp4=True,
            w13_weight=wargs[0],
            w13_weight_scale=wargs[1],
            w13_weight_amax=(torch.rand(len(counts)) * 4 + 1).to(dev),
            w13_weight_outer_scale_denominator=wargs[3],
            gate_cap=4.0,
            up_cap=25.0,
        )
    else:
        experts = SimpleNamespace(
            nvfp4=False,
            w13_weight=wargs[0],
            w13_weight_scale=wargs[1],
            gate_cap=4.0,
            up_cap=25.0,
        )
    tiles, max_ctas, starts = _spill_layout(counts, tile)
    plan = ExpertPlan(tile=tile, max_ctas=max_ctas)
    tiles = tiles.to(dev)
    routed = []
    for e, c in enumerate(counts):
        routed += range(starts[e], starts[e] + c)
    routed = torch.tensor(routed, dtype=torch.int32, device=dev)
    gammas = torch.rand(plan.rows, device=dev) + 0.1

    def gate_up(act):
        if fmt == "nvfp4":
            return _run_nvfp4(
                act, experts.w13_weight, experts.w13_weight_scale,
                experts.w13_weight_amax, experts.w13_weight_outer_scale_denominator,
                tiles, plan,
            )
        return _run_mxfp8(act, experts.w13_weight, experts.w13_weight_scale, tiles, plan)

    act = torch.randn(plan.rows, k, device=dev).to(torch.bfloat16)
    if gather:
        tokens = torch.randn(37, k, device=dev).to(torch.bfloat16)
        row_token = torch.randint(0, 37, (plan.rows,), dtype=torch.int32, device=dev)
        act.copy_(tokens[row_token.long()])
        a_in = tokens
    else:
        row_token = None
        a_in = act
    if fmt == "nvfp4":
        got = _run_nvfp4(
            a_in, experts.w13_weight, experts.w13_weight_scale,
            experts.w13_weight_amax, experts.w13_weight_outer_scale_denominator,
            tiles, plan, gammas, (4.0, 25.0), row_token,
        )
    else:
        got = _run_mxfp8(
            a_in, experts.w13_weight, experts.w13_weight_scale,
            tiles, plan, gammas, (4.0, 25.0), row_token,
        )
    ref = _situ_ref(gate_up(act), gammas, 4.0, 25.0)
    ref, got = ref[routed.long()].float(), got[routed.long()].float()
    torch.testing.assert_close(got, ref, rtol=1.6e-2, atol=1e-3 * ref.abs().max())
