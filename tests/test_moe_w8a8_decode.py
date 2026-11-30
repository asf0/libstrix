# SPDX-License-Identifier: GPL-3.0-only
"""moe_w8a8_decode: int8 experts with per-channel scales at decode sizes, in
W8A8 (int8 activations per token, exact int32 sums), routed from topk_ids.

The reference is the arithmetic of vLLM's Triton int8 W8A8 MoE: per_token_quant_int8
as Triton 3.8 compiles it for gfx1151 (see quant_rows), the exact integer dot
product (float64 here) * sa * sw in fp32, bf16 gate / up, silu_and_mul as
bf16(bf16(silu(g)) * u), the routing weight on the w2 output.
Qwen3.6-35B-A3B-INT8-W8A8 shapes: E = 256, top-8, w13 N=1024 K=2048, w2 N=2048
K=512.

The reference quantizer must be exact, not just close: one int8 value off by
one moves a w13 gate by ~0.1 %, enough to flip bf16 roundings of the gate and
of silu(g) * u. torch's `127.0 / t` is `t.reciprocal() * 127` and `t / 127.0`
multiplies by a rounded 1/127, so the helpers divide tensor by tensor (correctly
rounded, as Triton's fdiv). Inputs come from seeded generators, so a failure
reproduces whatever ran before."""

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

E, TOP_K = 256, 8


def gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def randn(shape, seed, scale=1.0, dtype=torch.bfloat16):
    return (torch.randn(shape, device="cuda", generator=gen(seed)) * scale).to(dtype)


def quant_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM's per_token_quant_int8 bit for bit, as its Triton kernel runs on
    gfx1151 (read from the compiled kernel in the image's Triton cache):
    inv = 127 / amax and s = amax / 127 correctly rounded; round(x * inv) is
    llvm.round with the product fused into it: t = trunc(fl(x * inv)), then
    t + copysign(1, x * inv) when |fl(exact x * inv - t)| >= 0.5. The exact
    product of an fp32 inv and a bf16 x fits in float64. Rounding the product
    first (x * inv in fp32, then half away from zero) differs on ~1 value in
    1,000: products that round onto k + 0.5."""
    xf = x.float()
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    c127 = torch.full_like(amax, 127.0)
    inv = c127 / amax
    p = xf * inv
    t = torch.trunc(p)
    frac = (xf.double() * inv.double() - t.double()).float()
    q = t + torch.sign(p) * (frac.abs() >= 0.5).float()
    return q.clamp(-127, 127).to(torch.int8), (amax / c127).reshape(-1)


def gemm_ref(qa, sa, w, sw, topk_ids, a_top_k, weights=None):
    """fp32 [slots, N]: float(exact int sum) * sa[row] * sw[e, n] (* weight);
    zero rows for ids outside [0, E) (vLLM's padding tokens carry -1)."""
    flat = topk_ids.flatten().long()
    rows = torch.arange(flat.numel(), device=qa.device) // a_top_k
    out = torch.zeros(flat.numel(), w.size(1), device=qa.device)
    valid = (flat >= 0) & (flat < w.size(0))
    for e in flat[valid].unique().tolist():
        sl = (flat == e).nonzero().flatten()
        acc = qa[rows[sl]].double() @ w[e].double().t()
        out[sl] = acc.float() * sa[rows[sl]][:, None] * sw[e][None, :]
    if weights is not None:
        out = out * weights.flatten()[:, None]
    return out


def silu_mul_ref(gate_up: torch.Tensor) -> torch.Tensor:
    half = gate_up.size(1) // 2
    g = gate_up[:, :half].to(torch.bfloat16).float()
    u = gate_up[:, half:].to(torch.bfloat16).float()
    s = (g / (1.0 + torch.exp(-g))).to(torch.bfloat16).float()
    return (s * u).to(torch.bfloat16)


def routes(tokens, num_experts=E, top_k=TOP_K, pool=None, seed=0):
    """topk_ids [tokens, top_k], distinct experts per token. `pool` draws them
    from the first `pool` experts, so one expert gets many of the tokens."""
    g = gen(seed)
    span = pool or num_experts
    ids = torch.stack(
        [torch.randperm(span, device="cuda", generator=g)[:top_k] for _ in range(tokens)]
    )
    return ids.to(torch.int32).contiguous()


def experts(e, n, k, pitch_pad=0, seed=0):
    g = gen(seed)
    w = torch.randint(-127, 128, (e, n, k + pitch_pad), device="cuda", dtype=torch.int8,
                      generator=g)[:, :, :k]
    sw = torch.rand((e, n), device="cuda", generator=g) * 0.004 + 0.0005
    return w, sw


def assert_matches(out, ref):
    # Same arithmetic: identical bits except where the silu exp differs by an
    # ulp before the bf16 rounding.
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-3)
    same = (out.view(torch.int16) == ref.view(torch.int16)).float().mean().item()
    assert same > 0.99, f"only {same:.4f} of the outputs are bit-identical"


def run_w13(x, sx, w, sw, ids, top_k):
    out = torch.full((ids.numel(), w.size(1) // 2), float("nan"), device="cuda",
                     dtype=torch.bfloat16)
    torch.ops.strix.moe_w8a8_decode(out, x, sx, w, sw, ids, None, top_k, True)
    return out


def run_w2(c, w, sw, ids, tw):
    out = torch.full((ids.numel(), w.size(1)), float("nan"), device="cuda",
                     dtype=torch.bfloat16)
    torch.ops.strix.moe_w8a8_decode(out, c, None, w, sw, ids, tw, 1, False)
    return out


def test_reference_quantizer_is_exact():
    """quant_rows against a float64 evaluation of the same rule (checks that
    torch's GPU divisions are the correctly rounded ones it relies on)."""
    x = randn((64, 2048), seed=11, scale=3.0)
    q, s = quant_rows(x)
    xd = x.double()
    amax = xd.abs().amax(-1, keepdim=True).clamp_min(1e-10)
    inv = (127.0 / amax).float().double()  # one correctly rounded fp32 division
    exact = xd * inv                       # exact in float64
    p = exact.float().double()             # the rounded fp32 product
    t = torch.trunc(p)
    frac = (exact - t).float().double()    # the fused fma, rounded once
    qd = t + torch.sign(p) * (frac.abs() >= 0.5)
    assert torch.equal(q, qd.to(torch.int8))
    assert torch.equal(s, (amax / 127.0).float().reshape(-1))


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 8, 11, 16])
@pytest.mark.parametrize("act_dtype", [torch.int8, torch.bfloat16])
def test_w13_silu(tokens, act_dtype):
    n, k = 1024, 2048
    w, sw = experts(E, n, k, seed=tokens)
    ids = routes(tokens, seed=tokens)
    x = randn((tokens, k), seed=1000 + tokens, scale=3.0)
    qx, sx = quant_rows(x)
    if act_dtype == torch.int8:
        out = run_w13(qx, sx.view(tokens, 1), w, sw.unsqueeze(-1), ids, TOP_K)
    else:
        out = run_w13(x, None, w, sw, ids, TOP_K)
    assert_matches(out, silu_mul_ref(gemm_ref(qx, sx, w, sw, ids, TOP_K)))


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 8, 11, 16])
@pytest.mark.parametrize("weighted", [True, False])
def test_w2(tokens, weighted):
    n, k = 2048, 512
    w, sw = experts(E, n, k, seed=100 + tokens)
    ids = routes(tokens, seed=100 + tokens)
    slots = tokens * TOP_K
    c = randn((slots, k), seed=2000 + tokens)
    tw = torch.rand(tokens, TOP_K, device="cuda", generator=gen(3000 + tokens))
    tw = tw if weighted else None
    out = run_w2(c, w, sw, ids, None if tw is None else tw.flatten())
    qc, sc = quant_rows(c)
    assert_matches(out, gemm_ref(qc, sc, w, sw, ids, 1, tw).to(torch.bfloat16))


@pytest.mark.parametrize("tokens", [3, 9, 16])
@pytest.mark.parametrize("silu", [True, False])
def test_shared_experts_and_other_geometry(tokens, silu):
    """Many tokens on one expert (tiles of up to `tokens` rows), K = 1024
    (two loads per row), N = 256, padded weight rows and a strided out."""
    e, top_k, n, k = 16, 4, 256, 1024
    w, sw = experts(e, n, k, pitch_pad=16, seed=7)
    ids = routes(tokens, num_experts=e, top_k=top_k, pool=6, seed=tokens)
    slots = tokens * top_k
    out_cols = n // 2 if silu else n
    store = torch.full((slots + 3, out_cols + 8), float("nan"), device="cuda",
                       dtype=torch.bfloat16)
    out = store[:, :out_cols]
    if silu:
        x = randn((tokens, k), seed=4000 + tokens)
        qx, sx = quant_rows(x)
        torch.ops.strix.moe_w8a8_decode(out, qx, sx, w, sw, ids, None, top_k, True)
        ref = silu_mul_ref(gemm_ref(qx, sx, w, sw, ids, top_k))
    else:
        c = randn((slots, k), seed=5000 + tokens)
        tw = torch.rand(slots, device="cuda", generator=gen(6000 + tokens))
        torch.ops.strix.moe_w8a8_decode(out, c, None, w, sw, ids, tw, 1, False)
        qc, sc = quant_rows(c)
        ref = gemm_ref(qc, sc, w, sw, ids, 1, tw).to(torch.bfloat16)
    assert_matches(out[:slots], ref)
    assert store[slots:].isnan().all() and store[:, out_cols:].isnan().all()


@pytest.mark.parametrize("tokens", [1, 5, 16])
def test_bitwise_deterministic(tokens):
    """Same inputs 20 times: every run bit-identical to the first (both GEMMs,
    bf16 inputs, i.e. the in-kernel quantization)."""
    w1, s1 = experts(E, 1024, 2048, seed=21)
    w2, s2 = experts(E, 2048, 512, seed=22)
    ids = routes(tokens, seed=23 + tokens)
    x = randn((tokens, 2048), seed=24 + tokens, scale=3.0)
    tw = torch.rand(tokens * TOP_K, device="cuda", generator=gen(25 + tokens))
    first13 = run_w13(x, None, w1, s1, ids, TOP_K)
    first2 = run_w2(first13, w2, s2, ids, tw)
    for i in range(20):
        o13 = run_w13(x, None, w1, s1, ids, TOP_K)
        o2 = run_w2(o13, w2, s2, ids, tw)
        assert torch.equal(o13.view(torch.int16), first13.view(torch.int16)), f"w13 run {i}"
        assert torch.equal(o2.view(torch.int16), first2.view(torch.int16)), f"w2 run {i}"


def test_quantization_matches_vllm():
    """The in-kernel quantizer against vLLM's own per_token_quant_int8 (the
    stock path's), read back through an identity expert: out[s, n] =
    bf16(q[s, n] * sa[s]), and q -> q + 1 always changes that bf16 value."""
    int8_utils = pytest.importorskip(
        "vllm.model_executor.layers.quantization.utils.int8_utils"
    )
    tokens, n = 16, 512
    w = torch.eye(n, device="cuda", dtype=torch.int8).reshape(1, n, n).repeat(2, 1, 1)
    sw = torch.ones(2, n, device="cuda")
    ids = torch.zeros(tokens, 1, device="cuda", dtype=torch.int32)
    for seed in range(8):
        mag = 10.0 ** (torch.rand(tokens, 1, device="cuda", generator=gen(seed)) * 6 - 3)
        c = (randn((tokens, n), seed=100 + seed).float() * mag).to(torch.bfloat16)
        out = run_w2(c, w, sw, ids, None)
        q, s = int8_utils.per_token_quant_int8(c)
        ref = (q.float() * s.reshape(-1, 1)).to(torch.bfloat16)
        bad = (out.view(torch.int16) != ref.view(torch.int16)).sum().item()
        assert bad == 0, f"seed {seed}: {bad} of {out.numel()} values quantized differently"


def degenerate_routes(case, tokens, seed):
    """Routings no real router produces but vLLM's padding and dummy runs can:
    every slot on one expert, a token naming one expert top_k times, ids -1
    and >= E mixed in, the padding pattern (trailing tokens all -1)."""
    if case == "all_zero":
        return torch.zeros(tokens, TOP_K, device="cuda", dtype=torch.int32)
    if case == "repeat_per_token":
        ids = (torch.arange(tokens, device="cuda") * 7 % E).to(torch.int32)
        return ids[:, None].repeat(1, TOP_K).contiguous()
    ids = routes(tokens, seed=seed)
    if case == "invalid_mixed":
        g = gen(seed + 1)
        bad = torch.rand(ids.shape, device="cuda", generator=g) < 0.3
        junk = torch.tensor([-1, E, E + 5, 1 << 20, -(1 << 20)], device="cuda",
                            dtype=torch.int32)
        pick = torch.randint(0, junk.numel(), ids.shape, device="cuda", generator=g)
        return torch.where(bad, junk[pick], ids).contiguous()
    if case == "padding":
        ids[tokens // 2:] = -1
        return ids
    raise ValueError(case)


DEGENERATE = ["all_zero", "repeat_per_token", "invalid_mixed", "padding"]


@pytest.mark.parametrize("tokens", [1, 8, 16])
@pytest.mark.parametrize("case", DEGENERATE)
def test_degenerate_routes_w13(tokens, case):
    w, sw = experts(E, 1024, 2048, seed=31)
    ids = degenerate_routes(case, tokens, seed=32 + tokens)
    x = randn((tokens, 2048), seed=33 + tokens, scale=3.0)
    qx, sx = quant_rows(x)
    out = run_w13(x, None, w, sw, ids, TOP_K)
    ref = silu_mul_ref(gemm_ref(qx, sx, w, sw, ids, TOP_K))
    assert_matches(out, ref)
    dead = ((ids < 0) | (ids >= E)).flatten()
    assert (out[dead].view(torch.int16) == 0).all(), "slots without an expert must be zero"


@pytest.mark.parametrize("tokens", [1, 8, 16])
@pytest.mark.parametrize("case", DEGENERATE)
def test_degenerate_routes_w2(tokens, case):
    w, sw = experts(E, 2048, 512, seed=41)
    ids = degenerate_routes(case, tokens, seed=42 + tokens)
    c = randn((tokens * TOP_K, 512), seed=43 + tokens)
    tw = torch.rand(tokens * TOP_K, device="cuda", generator=gen(44 + tokens))
    out = run_w2(c, w, sw, ids, tw)
    qc, sc = quant_rows(c)
    assert_matches(out, gemm_ref(qc, sc, w, sw, ids, 1, tw).to(torch.bfloat16))
    dead = ((ids < 0) | (ids >= E)).flatten()
    assert (out[dead].view(torch.int16) == 0).all(), "slots without an expert must be zero"


def test_cuda_graph_replays_new_routes():
    """The grid comes from shapes only: a captured launch follows new routes."""
    tokens, n, k = 4, 1024, 2048
    w, sw = experts(E, n, k, seed=3)
    ids = routes(tokens, seed=1)
    x = randn((tokens, k), seed=7000)
    qx, sx = quant_rows(x)
    out = torch.empty(tokens * TOP_K, n // 2, device="cuda", dtype=torch.bfloat16)

    def run():
        torch.ops.strix.moe_w8a8_decode(out, qx, sx, w, sw, ids, None, TOP_K, True)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    for seed in (2, 3):
        new = routes(tokens, seed=seed)
        new[1] = new[0]  # two tokens on the same experts
        ids.copy_(new)
        out.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert_matches(out, silu_mul_ref(gemm_ref(qx, sx, w, sw, ids, TOP_K)))


def test_rejects_what_it_cannot_take():
    w, sw = experts(4, 256, 768)
    ids = routes(1, num_experts=4, top_k=2)
    x = torch.zeros(1, 768, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(2, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="K must be"):
        torch.ops.strix.moe_w8a8_decode(out, x, None, w, sw, ids, None, 2, True)
    w, sw = experts(4, 256, 512)
    ids = routes(17, num_experts=4, top_k=2)
    x = torch.zeros(17, 512, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(34, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="at most 16 tokens"):
        torch.ops.strix.moe_w8a8_decode(out, x, None, w, sw, ids, None, 2, True)
