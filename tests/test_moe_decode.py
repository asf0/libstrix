# SPDX-License-Identifier: GPL-3.0-only
"""moe_decode mode fp8_raw: float8_e4m3fn experts at decode sizes (<= 16
tokens), routed from topk_ids, in moe_gemm_fp8_raw's arithmetic. (Mode w4 is
tests/test_moe_w4_decode.py.)

The references do the GEMM exactly (float64) on the operands the kernel
multiplies, then the epilogue's roundings in fp32: a = fp16(x), w = e4m3
value * scale (block or channel), exact; bf16 / fp16(act(g) * u) from the fp32
sums.

The kernel sums in fp32 in its own order, so a few outputs land one ulp from
the exact reference: the checks are a tight tolerance plus a bit-identical
fraction. Shapes: gemma-4-26B-A4B (w13 N=1408 K=2816, w2 N=2816 K=704, top-8,
GELU-tanh, per-channel FP8) and Flint / Qwen3.6-35B-A3B FP8 (w13 N=1024
K=2048, w2 N=2048 K=512, 128x128 block scales, SiLU), with fewer experts."""

import gc

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


@pytest.fixture(autouse=True)
def _free_gpu_memory():
    """Give the experts (up to ~0.4 GB a test) back after each test: the
    caching allocator otherwise keeps them reserved, and later files
    (test_moe_fp8_raw's channel cases peak at ~8.5 GiB) need that headroom
    under the per-process memory limit."""
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


GEMMA = {"e": 32, "top_k": 8, "h": 2816, "i": 704, "act": "gelu_tanh"}
FLINT = {"e": 64, "top_k": 6, "h": 2048, "i": 512, "act": "silu"}


def gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def randn(shape, seed, scale=1.0, dtype=torch.bfloat16):
    return (torch.randn(shape, device="cuda", generator=gen(seed)) * scale).to(dtype)


def routes(tokens, num_experts, top_k, pool=None, seed=0):
    g = gen(seed)
    span = pool or num_experts
    ids = torch.stack(
        [
            torch.randperm(span, device="cuda", generator=g)[:top_k]
            for _ in range(tokens)
        ]
    )
    return ids.to(torch.int32).contiguous()


def degenerate_routes(case, tokens, num_experts, top_k, seed):
    """Routings vLLM's padding and dummy runs produce: every slot on one
    expert, a token naming one expert top_k times, ids -1 and >= E mixed in,
    the CUDA-graph padding pattern (trailing tokens all -1)."""
    if case == "all_zero":
        return torch.zeros(tokens, top_k, device="cuda", dtype=torch.int32)
    if case == "repeat_per_token":
        ids = (torch.arange(tokens, device="cuda") * 7 % num_experts).to(torch.int32)
        return ids[:, None].repeat(1, top_k).contiguous()
    ids = routes(tokens, num_experts, top_k, seed=seed)
    if case == "invalid_mixed":
        g = gen(seed + 1)
        bad = torch.rand(ids.shape, device="cuda", generator=g) < 0.3
        junk = torch.tensor(
            [-1, num_experts, num_experts + 5, 1 << 20, -(1 << 20)],
            device="cuda",
            dtype=torch.int32,
        )
        pick = torch.randint(0, junk.numel(), ids.shape, device="cuda", generator=g)
        return torch.where(bad, junk[pick], ids).contiguous()
    if case == "padding":
        ids[tokens // 2 :] = -1
        return ids
    raise ValueError(case)


DEGENERATE = ["all_zero", "repeat_per_token", "invalid_mixed", "padding"]


def fp8_experts(e, n, k, scheme, seed, pad=16):
    """e4m3 [E, N, K] with FP8_ROW_PAD's pitch, its scales, and expert ->
    the exact dequantized matrix (float64)."""
    g = gen(seed)
    w = (torch.randn((e, n, k + pad), device="cuda", generator=g) * 40).clamp(-448, 448)
    w = w.to(torch.float8_e4m3fn)[:, :, :k]
    if scheme == "block":
        s = (
            torch.rand((e, n // 128, k // 128), device="cuda", generator=g) * 2e-4
            + 2e-5
        )
    else:
        s = torch.rand((e, n), device="cuda", generator=g) * 2e-4 + 2e-5
    return (w, s) + deq_fns(w, s, scheme)


def deq_fns(w, s, scheme):
    def full(i):
        if scheme == "block":
            return s[i].float().repeat_interleave(128, 0).repeat_interleave(128, 1)
        return s[i].float().reshape(-1, 1)

    return (lambda i: w[i].double() * full(i).double(),)


def gemm_ref(a, wfn, num_experts, ids, a_top_k, tw=None):
    """fp32 [slots, N] = exact a[slot / a_top_k] @ wfn(id).T; zero rows for ids
    outside [0, E)."""
    flat = ids.flatten().long()
    rows = torch.arange(flat.numel(), device=a.device) // a_top_k
    valid = (flat >= 0) & (flat < num_experts)
    out = None
    for e in flat[valid].unique().tolist():
        sl = (flat == e).nonzero().flatten()
        y = (a[rows[sl]].double() @ wfn(e).t()).float()
        if out is None:
            out = torch.zeros(flat.numel(), y.size(1), device=a.device)
        out[sl] = y
    if out is None:  # every slot padding
        out = torch.zeros(flat.numel(), wfn(0).size(0), device=a.device)
    if tw is not None:
        out = out * tw.flatten()[:, None]
    return out


def vllm_gate(g, act):
    if act == "silu":
        return g / (1.0 + torch.exp(-g))
    beta, kappa = 0.7978845608028654, 0.044715
    return 0.5 * g * (1.0 + torch.tanh(beta * (g + kappa * g * g * g)))


def act_mul_strix(gu, act, dtype):
    half = gu.size(1) // 2
    g, u = gu[:, :half], gu[:, half:]
    return (vllm_gate(g, act) * u).to(dtype)


def run(mode, act, x, w, s, ids, tw, a_top_k, out_dtype=torch.bfloat16):
    n = w.size(1)
    cols = n // 2 if act != "none" else n
    out = torch.full((ids.numel(), cols), float("nan"), device="cuda", dtype=out_dtype)
    torch.ops.strix.moe_decode(out, x, w, s, ids, tw, a_top_k, mode, act)
    return out


def assert_matches(out, ref, same_min=0.98):
    torch.testing.assert_close(out.float(), ref.float(), rtol=1.6e-2, atol=2e-3)
    bits = torch.int16
    same = (out.view(bits) == ref.to(out.dtype).view(bits)).float().mean().item()
    assert same > same_min, f"only {same:.4f} of the outputs are bit-identical"


def assert_dead_zero(out, ids, e):
    dead = ((ids < 0) | (ids >= e)).flatten()
    assert (out[dead].view(torch.int16) == 0).all(), (
        "slots without an expert must be zero"
    )


TOKENS = [1, 2, 3, 4, 5, 8, 11, 16]


# -------------------------------------------------------------------- fp8


def fp8_case(model, scheme, gemm, seed):
    m = model
    n, k = (2 * m["i"], m["h"]) if gemm == "w13" else (m["h"], m["i"])
    return fp8_experts(m["e"], n, k, scheme, seed)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize(
    "model,scheme", [(FLINT, "block"), (GEMMA, "channel"), (FLINT, "channel")]
)
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_fp8_raw_w13(tokens, model, scheme, out_dtype):
    m = model
    w, s, exact = fp8_case(m, scheme, "w13", seed=tokens)
    ids = routes(tokens, m["e"], m["top_k"], seed=tokens)
    x = randn((tokens, m["h"]), seed=500 + tokens, scale=2.0)
    out = run("fp8_raw", m["act"], x, w, s, ids, None, m["top_k"], out_dtype)
    a = x.to(torch.float16)  # rounded as it is staged
    ref = act_mul_strix(
        gemm_ref(a, exact, m["e"], ids, m["top_k"]), m["act"], out_dtype
    )
    assert_matches(out, ref)
    # fp16 activations given directly: the same result.
    out16 = run("fp8_raw", m["act"], a, w, s, ids, None, m["top_k"], out_dtype)
    assert torch.equal(out16.view(torch.int16), out.view(torch.int16))


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize(
    "model,scheme", [(FLINT, "block"), (GEMMA, "channel"), (FLINT, "channel")]
)
@pytest.mark.parametrize("act_dtype", [torch.bfloat16, torch.float16])
def test_fp8_raw_w2(tokens, model, scheme, act_dtype):
    m = model
    w, s, exact = fp8_case(m, scheme, "w2", seed=600 + tokens)
    ids = routes(tokens, m["e"], m["top_k"], seed=600 + tokens)
    c = randn((tokens * m["top_k"], m["i"]), seed=700 + tokens, dtype=act_dtype)
    tw = torch.rand(tokens * m["top_k"], device="cuda", generator=gen(tokens))
    out = run("fp8_raw", "none", c, w, s, ids, tw, 1)
    ref = gemm_ref(c.to(torch.float16), exact, m["e"], ids, 1, tw).to(torch.bfloat16)
    assert_matches(out, ref)


@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("model,gemm", [(GEMMA, "w2"), (FLINT, "w13"), (FLINT, "w2")])
def test_fp8_channel_scale_dtypes(scale_dtype, model, gemm):
    m, tokens = model, 2 if gemm == "w13" else 4
    w, s, _ = fp8_case(m, "channel", gemm, seed=11)
    s = s.to(scale_dtype)
    (exact,) = deq_fns(w, s, "channel")
    ids = routes(tokens, m["e"], m["top_k"], seed=12)
    if gemm == "w13":
        x = randn((tokens, m["h"]), seed=13, scale=2.0)
        out = run("fp8_raw", m["act"], x, w, s, ids, None, m["top_k"])
        ref = act_mul_strix(gemm_ref(x.to(torch.float16), exact, m["e"], ids, m["top_k"]), m["act"], torch.bfloat16)
    else:
        c = randn((tokens * m["top_k"], m["i"]), seed=13)
        out = run("fp8_raw", "none", c, w, s, ids, None, 1)
        ref = gemm_ref(c.to(torch.float16), exact, m["e"], ids, 1).to(torch.bfloat16)
    assert_matches(out, ref)


@pytest.mark.parametrize("tokens", [1, 4, 16])
@pytest.mark.parametrize("scheme", ["block", "channel"])
def test_fp8_matches_current_gemm(tokens, scheme):
    """Against the GEMM path it replaces (moe_gemm_fp8_raw over
    moe_align_block_size), both GEMMs: same arithmetic, other summation order."""
    align = pytest.importorskip(
        "vllm.model_executor.layers.fused_moe.moe_align_block_size"
    ).moe_align_block_size
    m = FLINT if scheme == "block" else GEMMA
    w1, s1, _ = fp8_case(m, scheme, "w13", seed=21)
    w2, s2, _ = fp8_case(m, scheme, "w2", seed=22)
    ids = routes(tokens, m["e"], m["top_k"], seed=23 + tokens)
    tw = torch.rand(tokens * m["top_k"], device="cuda", generator=gen(24))
    x = randn((tokens, m["h"]), seed=25 + tokens, scale=2.0)
    slots, i = tokens * m["top_k"], m["i"]
    c2 = run("fp8_raw", m["act"], x, w1, s1, ids, None, m["top_k"], torch.float16)
    c3 = run("fp8_raw", "none", c2, w2, s2, ids, tw, 1)

    gemm = torch.ops.strix.moe_gemm_fp8_raw
    bm, bn = 16, 64
    sorted_ids, expert_ids, num_post = align(ids, bm, m["e"])
    r2 = torch.empty(slots, i, device="cuda", dtype=torch.float16)
    xin = x.to(torch.float16)
    gemm(
        r2,
        xin,
        w1,
        s1,
        sorted_ids,
        expert_ids,
        num_post,
        None,
        m["top_k"],
        bm,
        bn,
        True,
        m["act"],
    )
    r3 = torch.empty(slots, m["h"], device="cuda", dtype=torch.bfloat16)
    gemm(r3, r2, w2, s2, sorted_ids, expert_ids, num_post, tw, 1, bm, bn, False, "silu")
    assert_matches(c2, r2, same_min=0.97)
    torch.testing.assert_close(c3.float(), r3.float(), rtol=2e-2, atol=4e-3)


# ---------------------------------------------------------- routing, graphs


@pytest.mark.parametrize("tokens", [1, 8, 16])
@pytest.mark.parametrize("case", DEGENERATE)
def test_degenerate_routes(tokens, case):
    """Padding ids (-1), ids >= E, every slot on one expert (more slots than a
    block's token width: the expert runs once per group), repeated ids."""
    m = FLINT
    ids = degenerate_routes(case, tokens, m["e"], m["top_k"], seed=31 + tokens)
    x = randn((tokens, m["h"]), seed=32 + tokens, scale=2.0)
    c = randn((tokens * m["top_k"], m["i"]), seed=33 + tokens)
    tw = torch.rand(tokens * m["top_k"], device="cuda", generator=gen(34))
    w1, s1, d1 = fp8_experts(m["e"], 2 * m["i"], m["h"], "block", seed=35)
    w2, s2, d2 = fp8_experts(m["e"], m["h"], m["i"], "block", seed=36)
    ref13 = act_mul_strix(
        gemm_ref(x.to(torch.float16), d1, m["e"], ids, m["top_k"]), m["act"], torch.bfloat16
    )
    out13 = run("fp8_raw", m["act"], x, w1, s1, ids, None, m["top_k"])
    assert_matches(out13, ref13)
    assert_dead_zero(out13, ids, m["e"])
    out2 = run("fp8_raw", "none", c, w2, s2, ids, tw, 1)
    a2 = c.to(torch.float16)
    assert_matches(out2, gemm_ref(a2, d2, m["e"], ids, 1, tw).to(torch.bfloat16))
    assert_dead_zero(out2, ids, m["e"])


def test_strided_out_and_shared_experts():
    """Out rows with a pitch and spare rows / columns left untouched; 16
    tokens over 6 experts (several groups per expert)."""
    m, tokens = GEMMA, 16
    n, k = m["h"], m["i"]
    w, s, d = fp8_experts(m["e"], n, k, "channel", seed=51)
    ids = routes(tokens, m["e"], m["top_k"], pool=8, seed=52)
    slots = tokens * m["top_k"]
    c = randn((slots, k), seed=53)
    tw = torch.rand(slots, device="cuda", generator=gen(54))
    store = torch.full(
        (slots + 3, n + 8), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    out = store[:, :n]
    torch.ops.strix.moe_decode(out, c, w, s, ids, tw, 1, "fp8_raw", "none")
    a = c.to(torch.float16)
    assert_matches(out[:slots], gemm_ref(a, d, m["e"], ids, 1, tw).to(torch.bfloat16))
    assert store[slots:].isnan().all() and store[:, n:].isnan().all()


@pytest.mark.parametrize("tokens", [1, 5, 16])
def test_bitwise_deterministic(tokens):
    m, mode = FLINT, "fp8_raw"
    w1, s1, _ = fp8_experts(m["e"], 2 * m["i"], m["h"], "block", seed=61)
    w2, s2, _ = fp8_experts(m["e"], m["h"], m["i"], "block", seed=62)
    ids = routes(tokens, m["e"], m["top_k"], seed=63 + tokens)
    x = randn((tokens, m["h"]), seed=64 + tokens, scale=2.0)
    tw = torch.rand(tokens * m["top_k"], device="cuda", generator=gen(65))
    first13 = run(mode, m["act"], x, w1, s1, ids, None, m["top_k"])
    first2 = run(mode, "none", first13, w2, s2, ids, tw, 1)
    for i in range(10):
        o13 = run(mode, m["act"], x, w1, s1, ids, None, m["top_k"])
        o2 = run(mode, "none", o13, w2, s2, ids, tw, 1)
        assert torch.equal(o13.view(torch.int16), first13.view(torch.int16)), (
            f"w13 run {i}"
        )
        assert torch.equal(o2.view(torch.int16), first2.view(torch.int16)), (
            f"w2 run {i}"
        )


@pytest.mark.parametrize("model,scheme", [(FLINT, "block"), (GEMMA, "channel")])
@pytest.mark.parametrize("tokens", [1, 4, 16])
def test_cuda_graph_replays_new_routes(model, scheme, tokens):
    """The grid comes from shapes only: captured launches of both GEMMs follow
    new routes, including padding tokens (-1) and two tokens on the same
    experts, bit-identical to eager launches."""
    m, mode = model, "fp8_raw"
    w1, s1, _ = fp8_experts(m["e"], 2 * m["i"], m["h"], scheme, seed=71)
    w2, s2, _ = fp8_experts(m["e"], m["h"], m["i"], scheme, seed=72)
    slots = tokens * m["top_k"]
    ids = routes(tokens, m["e"], m["top_k"], seed=73)
    x = randn((tokens, m["h"]), seed=74, scale=2.0)
    tw = torch.rand(slots, device="cuda", generator=gen(75))
    c2 = torch.empty(slots, m["i"], device="cuda", dtype=torch.bfloat16)
    c3 = torch.empty(slots, m["h"], device="cuda", dtype=torch.bfloat16)

    def step():
        torch.ops.strix.moe_decode(c2, x, w1, s1, ids, None, m["top_k"], mode, m["act"])
        torch.ops.strix.moe_decode(c3, c2, w2, s2, ids, tw, 1, mode, "none")

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    for seed in (2, 3, 4):
        new = routes(tokens, m["e"], m["top_k"], seed=seed)
        if tokens > 1:
            new[1] = new[0]
            new[-1] = -1  # a padding token
        ids.copy_(new)
        c2.fill_(float("nan"))
        c3.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        e13 = run(mode, m["act"], x, w1, s1, ids, None, m["top_k"])
        e2 = run(mode, "none", e13, w2, s2, ids, tw, 1)
        assert torch.equal(c2.view(torch.int16), e13.view(torch.int16))
        assert torch.equal(c3.view(torch.int16), e2.view(torch.int16))
        assert_dead_zero(c3, ids, m["e"])


def test_rejects_what_it_cannot_take():
    ids = routes(1, 4, 2)
    w = torch.zeros(4, 256, 512, device="cuda").to(torch.float8_e4m3fn)
    s = torch.ones(4, 2, 4, device="cuda")
    x = torch.zeros(1, 512, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(2, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="mode must be"):
        torch.ops.strix.moe_decode(out, x, w, s, ids, None, 2, "not-a-mode", "silu")
    with pytest.raises(RuntimeError, match="needs w_scale"):
        torch.ops.strix.moe_decode(out, x, w, None, ids, None, 2, "fp8_raw", "silu")
    ids17 = routes(17, 4, 2)
    x17 = torch.zeros(17, 512, device="cuda", dtype=torch.bfloat16)
    out17 = torch.empty(34, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="at most 16 tokens"):
        torch.ops.strix.moe_decode(out17, x17, w, s, ids17, None, 2, "fp8_raw", "silu")
    w8 = torch.zeros(4, 256, 520, device="cuda").to(torch.float8_e4m3fn)
    x8 = torch.zeros(1, 520, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="16-byte aligned rows|multiple of 16"):
        torch.ops.strix.moe_decode(out, x8, w8, s, ids, None, 2, "fp8_raw", "silu")
