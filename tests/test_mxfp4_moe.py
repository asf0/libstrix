# SPDX-License-Identifier: GPL-3.0-only
"""The MXFP4 routed-expert kernels (csrc/moe/mxfp4_moe_gemm.hip and
csrc/moe/mxfp4_moe_gemv.hip) on NemoChonk-Nano-95B-A7B-Preview's shapes.

The reference is exact rather than another quantized path: an e2m1 nibble
times 2^(s - 127) is representable in bf16, and a zero UE8M0 byte is the zero
block, so each call is compared against plain fp32 matmuls per used expert plus
vLLM PR #75400's clamped_relu2 as mlp.py writes it. What is left is the order of
the dot products inside one bf16 accumulation, covered by the tolerance below
(2**-7 of the largest output, the normalization tests/test_mxfp4.py uses).

NemoChonk-Nano's w1 is E=512, top_k=10, K=768, N=4096, non-gated, act_type 1
with round_clamp; w2 is K=4096, N=768 with the routing weights. Each matrix is
805 MB of packed nibbles, so the fixtures hand one out at a time and free it:
gfx1151 shares host RAM with the GPU, and tests/conftest.py caps the process at
a tenth of it.
"""

import contextlib
import gc

import pytest
import strix
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

OPS = torch.ops.strix
MX_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

# Small shapes: K = 128 (two BK steps, four block-32 scales), N = 80 = 5 x 16,
# i.e. N % 16 == 0 without being a 64- or 128-column tile multiple.
SMALL = (16, 4, 128, 80)  # E, top_k, K, N
# NemoChonk-Nano-95B-A7B-Preview: E, top_k and the expert hidden size H, which
# is w1's K and w2's N.
NEMO = (512, 10, 768)
# (act_type, clamp_scale, round_clamp, mul_routed_weight) per calling convention.
MODES = {
    # w1: the non-gated expert GEMM with PR #75400's clamped_relu2 fused in,
    # rounded through bf16 (round_clamp) as mlp.py does.
    "w1": (1, 16.0, True, False),
    "w1_unrounded": (1, 16.0, False, False),
    "w1_plain": (0, 0.0, False, False),
    # w2: no activation, the routing weights applied instead of it.
    "w2": (0, 0.0, False, True),
}


# -------------------------------------------------------------------- weights


def weights(e, n, k, seed=0, zero_rows=0):
    """Packed e2m1 nibbles [E, N, K/2] (low nibble = even k) and the UE8M0
    scale bytes [E, N, K/32].

    The scale bytes sit in 122..130 (2^-5 .. 2^3), a range bf16 holds at
    K = 4096; `zero_rows` rows of expert 0 get a zero first-block byte, i.e. the
    s == 0 zero block.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randint(
        0, 256, (e, n, k // 2), dtype=torch.uint8, device="cuda", generator=g
    )
    s = torch.randint(
        122, 131, (e, n, k // 32), dtype=torch.uint8, device="cuda", generator=g
    )
    if zero_rows:
        s[0, :zero_rows, 0] = 0
    return w, s


@contextlib.contextmanager
def expert_weights(e, n, k, seed=0, zero_rows=0):
    """Weights for one expert matrix, freed on exit: NemoChonk-Nano's w1 and w2
    are 805 MB each, and gfx1151 allocates GPU memory out of host RAM."""
    w, s = weights(e, n, k, seed, zero_rows)
    try:
        yield w, s
    finally:
        del w, s
        gc.collect()
        torch.cuda.empty_cache()


def dequant(w_u8, s_u8):
    """One expert's [N, K/2] nibbles and [N, K/32] scale bytes as exact fp32.

    e2m1 times 2^(s - 127) is representable in bf16 and s == 0 masks the block,
    which is exactly how both kernels decode.
    """
    lut = torch.tensor(MX_VALUES, dtype=torch.float32, device=w_u8.device)
    b = w_u8.to(torch.int32)

    def value(nib):
        v = lut[(nib & 7).long()]
        return torch.where((nib & 8) != 0, -v, v)

    out = torch.empty(
        (*w_u8.shape[:-1], w_u8.shape[-1] * 2),
        dtype=torch.float32,
        device=w_u8.device,
    )
    out[..., 0::2] = value(b & 15)  # low nibble = even k
    out[..., 1::2] = value(b >> 4)
    scale = torch.exp2(s_u8.float() - 127.0) * (s_u8 != 0)
    return out * scale.repeat_interleave(32, dim=-1)


# ------------------------------------------------------------------ reference


def clamped_relu2(v, clamp_scale, round_clamp):
    """vLLM PR #75400's mlp.py activation, as both epilogues compute it:
    clamp_scale * tanh(v / clamp_scale), optionally rounded through bf16, then
    relu().square()."""
    c = clamp_scale * torch.tanh(v.float() / clamp_scale)
    if round_clamp:
        c = c.to(torch.bfloat16).float()
    return c.relu().square().to(torch.bfloat16)


def moe_expect(a, w, s, routes, num_experts, act_type=0, clamp_scale=0.0,
               round_clamp=False, topk_w=None):
    """The exact expectation for one routing.

    `routes` is the list of (output row, expert id, a row) the call is asked
    for: what topk_ids say for the GEMV, what moe_align_block_size's sorted ids
    and expert_ids say for the GEMM. An expert id outside [0, num_experts) is a
    zero row, the GEMV's -1 padding as Triton's fused_moe writes it.
    """
    cache = {}
    out = torch.empty(len(routes), w.size(1), dtype=torch.bfloat16, device=a.device)
    for i, (slot, e, arow) in enumerate(routes):
        if e < 0 or e >= num_experts:
            out[i] = 0.0
            continue
        if e not in cache:
            cache[e] = dequant(w[e], s[e])
        v = a[arow].float() @ cache[e].t()
        if act_type == 1:
            out[i] = clamped_relu2(v, clamp_scale, round_clamp)
        elif topk_w is not None:
            out[i] = (v * topk_w[slot]).to(torch.bfloat16)
        else:
            out[i] = v.to(torch.bfloat16)
    return out


def assert_rows(out, routes, want, atol=2**-7):
    """`out`'s routed rows against `want`, normalized by the largest value."""
    rows = torch.tensor(
        [slot for slot, _, _ in routes], dtype=torch.long, device=out.device
    )
    got = out.index_select(0, rows).float()
    want = want.float()
    scale = float(want.abs().amax())
    if scale == 0.0:
        assert torch.count_nonzero(got) == 0
        return
    torch.testing.assert_close(got / scale, want / scale, rtol=0, atol=atol)


# -------------------------------------------------------------------- routing


def rand_routing(m, top_k, e, seed=0):
    """topk_ids [m, top_k]: each token's own choice of top_k distinct experts."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.stack(
        [torch.randperm(e, device="cuda", generator=g)[:top_k] for _ in range(m)]
    )
    return ids.to(torch.int32)


def distinct_routing(m, top_k, e, seed=0):
    """topk_ids whose slots all pick different experts.

    Every expert then holds one slot, so moe_align_block_size emits one block
    per expert whatever the ids are: the routing tensors keep their shape, which
    is what a captured CUDA graph replays into.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randperm(e, device="cuda", generator=g)[: m * top_k]
    return ids.to(torch.int32).view(m, top_k)


def align(topk_ids, block_m, num_experts):
    """moe_align_block_size's contract, as tests/test_moe_gemm.py builds it: ids
    grouped by expert, each expert's run padded to block_m with the invalid id
    numel(), and a spare, partly sized block past num_post_padded.

    An id outside [0, num_experts) - vLLM's -1 - belongs to no expert, so it
    lands in no block at all: the GEMM never sees that slot.
    """
    flat = topk_ids.flatten().cpu()
    pad = flat.numel()
    sorted_ids, expert_ids = [], []
    for e in range(num_experts):
        ids = (flat == e).nonzero().flatten().tolist()
        if not ids:
            continue
        ids += [pad] * (-len(ids) % block_m)
        sorted_ids += ids
        expert_ids += [e] * (len(ids) // block_m)
    total = len(sorted_ids)
    sorted_ids += [pad] * (block_m // 2 + 3)
    expert_ids += [0]
    dev = topk_ids.device
    return (
        torch.tensor(sorted_ids, dtype=torch.int32, device=dev),
        torch.tensor(expert_ids, dtype=torch.int32, device=dev),
        torch.tensor([total], dtype=torch.int32, device=dev),
    )


def gemv_routes(topk_ids, top_k, mul_routed_weight):
    """(slot, expert, a row) per routed slot: a row is slot / a_top_k."""
    a_top_k = 1 if mul_routed_weight else top_k
    flat = topk_ids.flatten().tolist()
    return [(slot, e, slot // a_top_k) for slot, e in enumerate(flat)]


def gemm_routes(sorted_ids, expert_ids, num_valid, block_m, a_top_k):
    """(output row, expert, a row) the GEMM writes.

    `num_valid` is the op's own bound, a.size(0) * (mul_routed_weight ? 1 :
    top_k) - moe_align_block_size pads with exactly that id - and the kernel
    skips every id at or past it, as well as every -1.
    """
    experts = expert_ids.tolist()
    routes = []
    for i, sid in enumerate(sorted_ids.tolist()):
        if not 0 <= sid < num_valid:
            continue
        routes.append((sid, experts[i // block_m], sid // a_top_k))
    return routes


def negative_pads(sorted_ids, pad, num_post, block_m, count=2):
    """Turn some of the routing's pad slots into vLLM's -1 instead of `pad`.

    Both are >= num_valid, and the kernel skips both; only -1 exercises the
    `sid >= 0` half of its check. Slots in the spare block past num_post are
    left alone (the kernel returns before reading them), and a block can have no
    pad at all (an expert whose run already fills its blocks).
    """
    live = -(-int(num_post) // block_m) * block_m
    slots = (sorted_ids == pad).nonzero().flatten()
    sorted_ids[slots[slots < live][:count]] = -1


# --------------------------------------------------------------- GEMV parity


@pytest.mark.parametrize("m", [1, 4, 8, 12, 16])
@pytest.mark.parametrize("mode", sorted(MODES))
def test_gemv_matches_reference(mode, m):
    torch.manual_seed(0)
    e, top_k, k, n = SMALL
    w, s = weights(e, n, k, zero_rows=3)
    act_type, clamp_scale, round_clamp, mul = MODES[mode]
    slots = m * top_k
    a = torch.randn(slots if mul else m, k, device="cuda", dtype=torch.bfloat16)
    topk_ids = rand_routing(m, top_k, e, seed=m)
    topk_ids[0, :2] = -1  # vLLM's CUDA-graph / DP padding holes
    if m > 1:
        topk_ids[1, 0] = topk_ids[0, 2]  # one expert on two tokens
        topk_ids[-1, -1] = topk_ids[0, 2]
    tw = torch.rand(slots, device="cuda") if mul else None

    out = OPS.mxfp4_moe_gemv(
        a, w, s, tw, topk_ids, n, k, mul, act_type, clamp_scale, round_clamp
    )
    assert out.shape == (slots, n) and out.dtype == torch.bfloat16

    routes = gemv_routes(topk_ids, top_k, mul)
    assert_rows(
        out,
        routes,
        moe_expect(
            a, w, s, routes, e, act_type, clamp_scale, round_clamp, tw
        ),
    )
    zeros = [slot for slot, eid, _ in routes if eid < 0]
    assert zeros and torch.count_nonzero(out[zeros]) == 0


@pytest.mark.parametrize("mode", ["w1", "w2"])
def test_gemv_padding_ids_write_zero_rows(mode):
    """A whole call routed nowhere (vLLM's -1 for CUDA-graph and DP padding
    tokens) writes zero rows, as Triton's fused_moe does - and a single live
    slot among them changes only its own row."""
    torch.manual_seed(0)
    e, top_k, k, n = SMALL
    w, s = weights(e, n, k, zero_rows=2)
    act_type, clamp_scale, round_clamp, mul = MODES[mode]
    slots = 2 * top_k
    a = torch.randn(slots if mul else 2, k, device="cuda", dtype=torch.bfloat16)
    tw = torch.rand(slots, device="cuda") if mul else None
    ids = torch.full((2, top_k), -1, dtype=torch.int32, device="cuda")

    out = OPS.mxfp4_moe_gemv(
        a, w, s, tw, ids, n, k, mul, act_type, clamp_scale, round_clamp
    )
    assert out.shape == (slots, n) and torch.count_nonzero(out) == 0

    ids[1, -1] = 3
    out = OPS.mxfp4_moe_gemv(
        a, w, s, tw, ids, n, k, mul, act_type, clamp_scale, round_clamp
    )
    assert torch.count_nonzero(out[: 2 * top_k - 1]) == 0
    assert torch.count_nonzero(out[-1]) > 0


@pytest.mark.parametrize("mode", ["w1", "w2"])
@pytest.mark.parametrize("m", [6, 12])
def test_gemv_heavy_dedup_matches_reference(mode, m):
    """Heavy duplicate routing (cnt=1..6 across tokens, plus -1 holes) hits
    every chunk-split branch (cnt=1,2,3,4 and overflow chunk) of dedup GEMV."""
    torch.manual_seed(42)
    e, top_k, k, n = SMALL
    w, s = weights(e, n, k, zero_rows=2)
    act_type, clamp_scale, round_clamp, mul = MODES[mode]
    slots = m * top_k
    a = torch.randn(slots if mul else m, k, device="cuda", dtype=torch.bfloat16)
    tw = torch.rand(slots, device="cuda") if mul else None
    ids = rand_routing(m, top_k, e, seed=100 + m)
    # Force 6 occurrences of expert 5, 4 of expert 7, 3 of expert 8, 2 of expert 9, and -1 holes.
    flat = ids.view(-1)
    for idx in (0, 2, 7, 10, 15, 21):
        flat[idx] = 5
    for idx in (1, 5, 11, 22):
        flat[idx] = 7
    for idx in (3, 12, 23):
        flat[idx] = 8
    for idx in (4, 13):
        flat[idx] = 9
    flat[6] = -1
    flat[14] = -1

    out = OPS.mxfp4_moe_gemv(
        a, w, s, tw, ids, n, k, mul, act_type, clamp_scale, round_clamp
    )
    assert out.shape == (slots, n) and out.dtype == torch.bfloat16
    routes = gemv_routes(ids, top_k, mul)
    assert_rows(
        out,
        routes,
        moe_expect(a, w, s, routes, e, act_type, clamp_scale, round_clamp, tw),
    )
    zeros = [slot for slot, eid, _ in routes if eid < 0]
    assert zeros and torch.count_nonzero(out[zeros]) == 0


# --------------------------------------------------------------- GEMM parity


@pytest.mark.parametrize("tokens", [1, 8, 16, 64])
@pytest.mark.parametrize("block_m", [16, 32, 64, 128])
@pytest.mark.parametrize("mode", ["w1", "w2"])
def test_gemm_matches_reference(mode, tokens, block_m):
    torch.manual_seed(0)
    e, top_k, k, n = SMALL
    w, s = weights(e, n, k, zero_rows=3)
    act_type, clamp_scale, round_clamp, mul = MODES[mode]
    slots = tokens * top_k
    a = torch.randn(slots if mul else tokens, k, device="cuda", dtype=torch.bfloat16)
    topk_ids = rand_routing(tokens, top_k, e, seed=tokens)
    topk_ids[0, -1] = -1  # a hole: no expert's block holds that slot
    if tokens > 1:
        topk_ids[1] = topk_ids[0]  # the same experts on two tokens
    tw = torch.rand(slots, device="cuda") if mul else None

    sorted_ids, expert_ids, num_post = align(topk_ids, block_m, e)
    negative_pads(sorted_ids, slots, int(num_post.item()), block_m)

    out = OPS.mxfp4_moe_gemm(
        a,
        w,
        s,
        tw,
        sorted_ids,
        expert_ids,
        num_post,
        n,
        k,
        top_k,
        mul,
        block_m,
        act_type,
        clamp_scale,
        round_clamp,
    )
    assert out.shape == (slots, n) and out.dtype == torch.bfloat16

    a_top_k = 1 if mul else top_k
    routes = gemm_routes(sorted_ids, expert_ids, slots, block_m, a_top_k)
    # every slot but the -1 holes is routed exactly once: nothing dropped, and
    # moe_align_block_size's pad ids (>= num_valid) and -1s add no row
    holes = {slot for slot, eid in enumerate(topk_ids.flatten().tolist()) if eid < 0}
    assert {slot for slot, _, _ in routes} == set(range(slots)) - holes
    assert_rows(
        out,
        routes,
        moe_expect(a, w, s, routes, e, act_type, clamp_scale, round_clamp, tw),
    )


# ------------------------------------------------------------- zero blocks


@pytest.mark.parametrize("round_clamp", [True, False])
def test_zero_scale_block_ignores_its_payload(round_clamp):
    """An e8m0 byte of 0 is the zero block on both kernels: whatever nibbles sit
    under it change nothing, and all-zero scales give all-zero rows."""
    torch.manual_seed(0)
    e, top_k, k, n = 4, 2, 64, 32
    w, s = weights(e, n, k, seed=1)
    s = s.clone()
    s[:, :, 0] = 0  # every expert's first 32-k block (16 bytes) is a zero block
    alt = w.clone()
    g = torch.Generator(device="cuda").manual_seed(2)
    alt[:, :, :16] = torch.randint(
        0, 256, (e, n, 16), dtype=torch.uint8, device="cuda", generator=g
    )  # different nibbles under the same zero scale bytes
    a = torch.randn(2, k, device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device="cuda")
    arg = (1, 16.0, round_clamp)  # act_type 1: clamped_relu2, both roundings

    got = OPS.mxfp4_moe_gemv(a, w, s, None, ids, n, k, False, *arg)
    other = OPS.mxfp4_moe_gemv(a, alt, s, None, ids, n, k, False, *arg)
    assert torch.equal(got, other)

    sorted_ids, expert_ids, num_post = align(ids, 16, e)
    gemm = OPS.mxfp4_moe_gemm(
        a, w, s, None, sorted_ids, expert_ids, num_post, n, k, top_k, False, 16, *arg
    )
    gemm_other = OPS.mxfp4_moe_gemm(
        a, alt, s, None, sorted_ids, expert_ids, num_post, n, k, top_k, False, 16, *arg
    )
    assert torch.equal(gemm, gemm_other)

    routes = gemv_routes(ids, top_k, False)
    want = moe_expect(a, w, s, routes, e, *arg)
    assert_rows(got, routes, want)
    groutes = gemm_routes(sorted_ids, expert_ids, ids.numel(), 16, top_k)
    assert_rows(gemm, groutes, moe_expect(a, w, s, groutes, e, *arg))

    zero = torch.zeros_like(s)
    exact = OPS.mxfp4_moe_gemv(a, w, zero, None, ids, n, k, False, *arg)
    assert torch.count_nonzero(exact) == 0
    assert torch.count_nonzero(want) > 0


# ------------------------------------------------------- NemoChonk-Nano w1/w2


def test_nemo_w1_matches_reference():
    """w1: E=512, top_k=10, K=768, N=4096, non-gated, act_type 1 with
    round_clamp - the GEMV at decode sizes and the GEMM over
    moe_align_block_size's mostly padded blocks."""
    e, top_k, k = NEMO
    n = 4096
    torch.manual_seed(0)
    slots = 2 * top_k
    with expert_weights(e, n, k, seed=4, zero_rows=8) as (w, s):
        a = torch.randn(2, k, device="cuda", dtype=torch.bfloat16)
        ids = rand_routing(2, top_k, e, seed=4)
        ids[1] = ids[0]  # both tokens to the same ten experts

        out = OPS.mxfp4_moe_gemv(a, w, s, None, ids, n, k, False, 1, 16.0, True)
        assert out.shape == (slots, n)
        routes = gemv_routes(ids, top_k, False)
        assert_rows(out, routes, moe_expect(a, w, s, routes, e, 1, 16.0, True))

        sorted_ids, expert_ids, num_post = align(ids, 64, e)
        gemm = OPS.mxfp4_moe_gemm(
            a, w, s, None, sorted_ids, expert_ids, num_post, n, k, top_k, False, 64,
            1, 16.0, True
        )
        assert gemm.shape == (slots, n)
        routes = gemm_routes(sorted_ids, expert_ids, slots, 64, top_k)
        assert_rows(gemm, routes, moe_expect(a, w, s, routes, e, 1, 16.0, True))
        # the context manager cannot free what these names hold
        del w, s


def test_nemo_w2_matches_reference():
    """w2: E=512, top_k=10, K=4096, N=768, mul_routed_weight - a is the
    [M * top_k, K] slot rows and topk_weights scale the output."""
    e, top_k, h = NEMO
    k, n = 4096, h
    torch.manual_seed(0)
    with expert_weights(e, n, k, seed=5, zero_rows=8) as (w, s):
        slots = 2 * top_k
        a = torch.randn(slots, k, device="cuda", dtype=torch.bfloat16)
        tw = torch.rand(slots, device="cuda")
        ids = rand_routing(2, top_k, e, seed=5)
        ids[1, 0] = ids[0, -1]  # a duplicate expert across tokens

        out = OPS.mxfp4_moe_gemv(a, w, s, tw, ids, n, k, True, 0, 0.0, False)
        assert out.shape == (slots, n)
        routes = gemv_routes(ids, top_k, True)
        assert_rows(out, routes, moe_expect(a, w, s, routes, e, 0, 0.0, False, tw))

        sorted_ids, expert_ids, num_post = align(ids, 32, e)
        gemm = OPS.mxfp4_moe_gemm(
            a, w, s, tw, sorted_ids, expert_ids, num_post, n, k, top_k, True, 32,
            0, 0.0, False
        )
        assert gemm.shape == (slots, n)
        routes = gemm_routes(sorted_ids, expert_ids, slots, 32, 1)
        assert_rows(gemm, routes, moe_expect(a, w, s, routes, e, 0, 0.0, False, tw))
        # the context manager cannot free what these names hold
        del w, s


# ---------------------------------------------------------------- CUDA graphs


def capture(call):
    """`call` under a CUDA graph: a side-stream warm-up, then the capture.

    The ops allocate their output inside the capture, which lands in the graph's
    memory pool as in the plugin's decode path."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = call()
    return graph, out


def test_gemv_cuda_graph_replay():
    """The GEMV's grid comes from shapes only: captured once, then replayed with
    new activations and new routing (padding holes included) it matches eager."""
    torch.manual_seed(0)
    e, top_k, k, n = SMALL
    w, s = weights(e, n, k, zero_rows=1)
    tokens = 3
    a = torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16)
    topk_ids = rand_routing(tokens, top_k, e, seed=0)

    def call():
        return OPS.mxfp4_moe_gemv(a, w, s, None, topk_ids, n, k, False, 1, 16.0, False)

    graph, out = capture(call)
    for seed in range(3):
        g = torch.Generator(device="cuda").manual_seed(10 + seed)
        fresh = torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16, generator=g)
        a.copy_(fresh)
        new = rand_routing(tokens, top_k, e, seed=10 + seed)
        new[1] = new[0]  # duplicate experts across tokens
        new[-1, -1] = -1  # a padding hole: a zero row
        topk_ids.copy_(new)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, call())
        routes = gemv_routes(topk_ids, top_k, False)
        assert_rows(out, routes, moe_expect(a, w, s, routes, e, 1, 16.0, False))


def test_gemm_cuda_graph_replay():
    """The GEMM's grid comes from shapes and expert_ids only: captured once,
    then replayed with new routing into the same tensors.

    Every replay routes to all 16 experts, so moe_align_block_size's routing
    tensors keep their shape (a hole would drop an expert and shrink them); the
    -1 and padding slots inside those blocks are covered above."""
    torch.manual_seed(0)
    e, top_k, k, n = SMALL
    block_m, tokens = 32, 4
    w, s = weights(e, n, k, zero_rows=1)
    a = torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16)
    topk_ids = distinct_routing(tokens, top_k, e, seed=0)
    sorted_ids, expert_ids, num_post = align(topk_ids, block_m, e)

    def call():
        return OPS.mxfp4_moe_gemm(
            a, w, s, None, sorted_ids, expert_ids, num_post, n, k, top_k, False,
            block_m, 1, 16.0, True
        )

    graph, out = capture(call)
    for seed in range(3):
        g = torch.Generator(device="cuda").manual_seed(20 + seed)
        fresh = torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16, generator=g)
        a.copy_(fresh)
        new = distinct_routing(tokens, top_k, e, seed=20 + seed)
        new_sorted, new_expert, new_post = align(new, block_m, e)
        assert new_sorted.numel() == sorted_ids.numel()
        assert new_expert.numel() == expert_ids.numel()
        topk_ids.copy_(new)
        sorted_ids.copy_(new_sorted)
        expert_ids.copy_(new_expert)
        num_post.copy_(new_post)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, call())
        routes = gemm_routes(sorted_ids, expert_ids, tokens * top_k, block_m, top_k)
        assert_rows(out, routes, moe_expect(a, w, s, routes, e, 1, 16.0, True))


# --------------------------------------------------------------- Meta kernel


def test_fake_tensor_output_shapes():
    """The Meta kernels (csrc/dispatch/meta_ops.cpp): bf16 [M * top_k, N], with
    the GEMV's rows counted from topk_ids and the GEMM's from a.

    Every call here is one the real op accepts, so the shapes are the ones
    torch.compile would allocate: the GEMM's `a` is given five tokens' worth of
    slots where topk_ids says three, which is the difference the two ops make.
    """
    e, top_k, k, n = SMALL
    tokens = 3
    with FakeTensorMode():
        a = torch.empty(tokens, k, dtype=torch.bfloat16, device="cuda")
        slots = torch.empty(tokens * top_k, k, dtype=torch.bfloat16, device="cuda")
        more = torch.empty(5 * top_k, k, dtype=torch.bfloat16, device="cuda")
        w = torch.empty(e, n, k // 2, dtype=torch.uint8, device="cuda")
        s = torch.empty(e, n, k // 32, dtype=torch.uint8, device="cuda")
        ids = torch.empty(tokens, top_k, dtype=torch.int32, device="cuda")
        tw = torch.empty(tokens * top_k, dtype=torch.float32, device="cuda")
        tw_more = torch.empty(5 * top_k, dtype=torch.float32, device="cuda")
        sorted_ids = torch.empty(8 * 16, dtype=torch.int32, device="cuda")
        expert_ids = torch.empty(8, dtype=torch.int32, device="cuda")
        num_post = torch.empty(1, dtype=torch.int32, device="cuda")

        gemv = OPS.mxfp4_moe_gemv(a, w, s, None, ids, n, k, False, 1, 16.0, True)
        assert gemv.shape == (tokens * top_k, n)
        assert gemv.dtype == torch.bfloat16
        routed = OPS.mxfp4_moe_gemv(slots, w, s, tw, ids, n, k, True, 0, 0.0, False)
        assert routed.shape == (tokens * top_k, n)  # rows from topk_ids
        assert routed.dtype == torch.bfloat16

        gemm = OPS.mxfp4_moe_gemm(
            a, w, s, None, sorted_ids, expert_ids, num_post, n, k, top_k, False, 16,
            1, 16.0, True
        )
        assert gemm.shape == (tokens * top_k, n)
        assert gemm.dtype == torch.bfloat16
        weighted = OPS.mxfp4_moe_gemm(
            more, w, s, tw_more, sorted_ids, expert_ids, num_post, n, k, top_k, True,
            16, 0, 0.0, False
        )
        assert weighted.shape == (5 * top_k, n)  # rows from a
        assert weighted.dtype == torch.bfloat16


@pytest.mark.parametrize("mode", sorted(MODES))
def test_gemv_sub8_k768_matches_reference(mode):
    """Explicitly exercises mxfp4_moe_gemv_sub8_kernel (K=768, 8 lanes/row)."""
    torch.manual_seed(7)
    e, top_k, k, n = 16, 4, 768, 256
    m = 12
    w, s = weights(e, n, k, seed=7, zero_rows=2)
    act_type, clamp_scale, round_clamp, mul = MODES[mode]
    slots = m * top_k
    a = torch.randn(slots if mul else m, k, device="cuda", dtype=torch.bfloat16)
    topk_ids = rand_routing(m, top_k, e, seed=12)
    topk_ids[0, 0] = -1
    topk_ids[1, :] = -1
    topk_ids[2, 0] = topk_ids[0, 1]
    tw = torch.rand(slots, device="cuda") if mul else None

    out = OPS.mxfp4_moe_gemv(
        a, w, s, tw, topk_ids, n, k, mul, act_type, clamp_scale, round_clamp
    )
    assert out.shape == (slots, n) and out.dtype == torch.bfloat16
    routes = gemv_routes(topk_ids, top_k, mul)
    assert_rows(out, routes, moe_expect(a, w, s, routes, e, act_type, clamp_scale, round_clamp, tw))
    zeros = [slot for slot, eid, _ in routes if eid < 0]
    assert zeros and torch.count_nonzero(out[zeros]) == 0


def test_gemv_sub8_cuda_graph_replay():
    torch.manual_seed(9)
    e, top_k, k, n = 16, 4, 768, 256
    tokens = 4
    w, s = weights(e, n, k, seed=9, zero_rows=1)
    a = torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16)
    topk_ids = rand_routing(tokens, top_k, e, seed=3)

    def call():
        return OPS.mxfp4_moe_gemv(a, w, s, None, topk_ids, n, k, False, 1, 16.0, True)

    graph, out = capture(call)
    for seed in (1, 2):
        g = torch.Generator(device="cuda").manual_seed(seed)
        a.copy_(torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16, generator=g))
        new = rand_routing(tokens, top_k, e, seed=50 + seed)
        new[-1, -1] = -1
        topk_ids.copy_(new)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, call())


@pytest.mark.parametrize("block_m", [16, 32])
def test_gemm_bk128_pow2_k4096_matches_reference(block_m):
    """Explicitly exercises BK=128 in mxfp4_moe_gemm (power-of-2 ldw=2048 B)."""
    torch.manual_seed(11)
    e, top_k, k, n = 8, 4, 4096, 128
    tokens = 12
    w, s = weights(e, n, k, seed=11, zero_rows=1)
    slots = tokens * top_k
    a = torch.randn(slots, k, device="cuda", dtype=torch.bfloat16)
    topk_ids = rand_routing(tokens, top_k, e, seed=11)
    tw = torch.rand(slots, device="cuda")
    sorted_ids, expert_ids, num_post = align(topk_ids, block_m, e)
    negative_pads(sorted_ids, slots, int(num_post.item()), block_m)
    out = OPS.mxfp4_moe_gemm(
        a, w, s, tw, sorted_ids, expert_ids, num_post, n, k, top_k, True,
        block_m, 0, 0.0, False
    )
    assert out.shape == (slots, n) and out.dtype == torch.bfloat16
    routes = gemm_routes(sorted_ids, expert_ids, slots, block_m, 1)
    assert_rows(out, routes, moe_expect(a, w, s, routes, e, 0, 0.0, False, tw))


@pytest.mark.parametrize("block_m", [32, 64, 128])
@pytest.mark.parametrize("tokens", [64, 256])
def test_gemm_sorted_io_matches_unsorted_bitwise(block_m, tokens):
    """Chained w1 -> w2 with sorted_io=True matches sorted_io=False bit-for-bit."""
    torch.manual_seed(23 + block_m + tokens)
    e, top_k, h, inter = 32, 4, 128, 256
    w1, s1 = weights(e, inter, h, seed=31, zero_rows=1)
    w2, s2 = weights(e, h, inter, seed=37, zero_rows=1)
    x = torch.randn(tokens, h, device="cuda", dtype=torch.bfloat16)
    topk_ids = rand_routing(tokens, top_k, e, seed=43)
    slots = tokens * top_k
    tw = torch.rand(slots, device="cuda", dtype=torch.float32)
    sorted_ids, expert_ids, num_post = align(topk_ids, block_m, e)
    negative_pads(sorted_ids, slots, int(num_post.item()), block_m)

    act_u = OPS.mxfp4_moe_gemm(
        x, w1, s1, None, sorted_ids, expert_ids, num_post,
        inter, h, top_k, False, block_m, 1, 16.0, True, False,
    )
    out_u = OPS.mxfp4_moe_gemm(
        act_u, w2, s2, tw, sorted_ids, expert_ids, num_post,
        h, inter, 1, True, block_m, 0, 0.0, False, False,
    )
    act_s = OPS.mxfp4_moe_gemm(
        x, w1, s1, None, sorted_ids, expert_ids, num_post,
        inter, h, top_k, False, block_m, 1, 16.0, True, True,
    )
    assert act_s.shape == (sorted_ids.numel(), inter)
    out_s = OPS.mxfp4_moe_gemm(
        act_s, w2, s2, tw, sorted_ids, expert_ids, num_post,
        h, inter, 1, True, block_m, 0, 0.0, False, True,
    )
    assert out_s.shape == (slots, h)
    assert torch.equal(out_s, out_u)


def test_gemm_sorted_io_meta_shapes():
    with FakeTensorMode():
        e, top_k, h, inter, tokens, padded = 32, 4, 128, 256, 64, 512
        x = torch.empty(tokens, h, device="cuda", dtype=torch.bfloat16)
        w1 = torch.empty(e, inter, h // 2, device="cuda", dtype=torch.uint8)
        s1 = torch.empty(e, inter, h // 32, device="cuda", dtype=torch.uint8)
        w2 = torch.empty(e, h, inter // 2, device="cuda", dtype=torch.uint8)
        s2 = torch.empty(e, h, inter // 32, device="cuda", dtype=torch.uint8)
        sids = torch.empty(padded, device="cuda", dtype=torch.int32)
        eids = torch.empty(padded // 64, device="cuda", dtype=torch.int32)
        npad = torch.empty(1, device="cuda", dtype=torch.int32)
        tw = torch.empty(tokens * top_k, device="cuda", dtype=torch.float32)

        act = OPS.mxfp4_moe_gemm(
            x, w1, s1, None, sids, eids, npad,
            inter, h, top_k, False, 64, 1, 16.0, True, True,
        )
        assert act.shape == (padded, inter) and act.dtype == torch.bfloat16
        out = OPS.mxfp4_moe_gemm(
            act, w2, s2, tw, sids, eids, npad,
            h, inter, 1, True, 64, 0, 0.0, False, True,
        )
        assert out.shape == (tokens * top_k, h) and out.dtype == torch.bfloat16


# -- moe_topk_sum_rmsnorm_bf16 ------------------------------------------------


def _ref_topk_sum_rmsnorm(down, norm_w, tokens, topk, eps):
    if tokens == 0:
        return torch.empty((0, norm_w.shape[0]), dtype=down.dtype, device=down.device)
    s = down.view(tokens, topk, norm_w.shape[0]).sum(dim=1, dtype=torch.float32)
    inv = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (s * inv * norm_w.float()).to(down.dtype)


@pytest.mark.parametrize("tokens", [0, 1, 12, 64])
@pytest.mark.parametrize("top_k", [1, 10])
@pytest.mark.parametrize("hidden", [64, 768, 1536])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
def test_moe_topk_sum_rmsnorm_parity(tokens, top_k, hidden, w_dtype):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    op = OPS.moe_topk_sum_rmsnorm_bf16
    g = torch.Generator(device="cuda").manual_seed(707)
    down = torch.randn(
        (tokens * top_k, hidden), dtype=torch.bfloat16, device="cuda", generator=g
    )
    norm_w = torch.randn((hidden,), dtype=w_dtype, device="cuda", generator=g)
    eps = 1e-5
    got = op(down, tokens, top_k, norm_w, eps)
    want = _ref_topk_sum_rmsnorm(down, norm_w, tokens, top_k, eps)
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


def test_moe_topk_sum_rmsnorm_cudagraph_and_meta():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    op = OPS.moe_topk_sum_rmsnorm_bf16
    tokens, top_k, hidden, eps = 12, 10, 768, 1e-5
    g = torch.Generator(device="cuda").manual_seed(708)
    down = torch.randn(
        (tokens * top_k, hidden), dtype=torch.bfloat16, device="cuda", generator=g
    )
    norm_w = torch.randn((hidden,), dtype=torch.bfloat16, device="cuda", generator=g)
    _ = op(down, tokens, top_k, norm_w, eps)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(down, tokens, top_k, norm_w, eps)
    down.mul_(0.5).add_(0.25)
    graph.replay()
    torch.cuda.synchronize()
    want = _ref_topk_sum_rmsnorm(down, norm_w, tokens, top_k, eps)
    torch.testing.assert_close(out, want, atol=2e-2, rtol=2e-2)

    with FakeTensorMode():
        md = torch.empty((tokens * top_k, hidden), dtype=torch.bfloat16, device="meta")
        mw = torch.empty((hidden,), dtype=torch.bfloat16, device="meta")
        mr = op(md, tokens, top_k, mw, eps)
        assert tuple(mr.shape) == (tokens, hidden)
        assert mr.dtype == torch.bfloat16
