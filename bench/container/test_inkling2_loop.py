"""libstrix's Inkling 2 loop controller blend (`strix_vllm.inkling2_loop`)
against the port's unfused blend (pair_rms_norm, two bmm, blend_rms_norm) on
Inkling 2 Mini's shapes (D 2304, rank 64): the dispatch, the decode kernels
(`blend_split`, up to 16 tokens, each power-of-2 row tile), the prefill
kernel (`blend_fused`) and its configs, the per-stream counts and CUDA graph
replay. Run inside the image:

    python -m pytest -q bench/container/test_inkling2_loop.py
"""

from types import SimpleNamespace

import pytest
import torch
from strix_vllm import inkling2_loop as p

D, RANK = 2304, 64
EPS = 1e-5


def make_layer(tokens, streams, broadcast, seed=0):
    """(owner with the four streams' stacked controllers, the `streams`
    slice the model passes, dest, message, norm_weight)."""
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    owner = SimpleNamespace(
        controller_down=(torch.randn(4, RANK, 2 * D, device=dev) * 0.02).to(
            torch.bfloat16
        ),
        controller_gain_forget=(torch.randn(4, 2 * D, RANK, device=dev) * 0.05).to(
            torch.bfloat16
        ),
    )
    # The model: attention streams 0-3, the MLP stream 3.
    sl = slice(0, 3) if streams == 3 else slice(3, 4)
    if broadcast:  # local layers: one dest and norm weight for all streams
        dest = torch.randn(1, tokens, D, device=dev).expand(streams, -1, -1)
        nw = (torch.rand(1, D, device=dev) + 0.5).to(torch.bfloat16)
        nw = nw.expand(streams, -1)
    else:
        dest = torch.randn(streams, tokens, D, device=dev)
        nw = (torch.rand(streams, D, device=dev) + 0.5).to(torch.bfloat16)
    message = torch.randn(streams, tokens, D, device=dev)
    return owner, sl, dest, message, nw


def assert_blend_close(got, ref):
    """bf16 outputs that went through two bf16 roundings (pair, hidden) by
    different reductions: a rounding flip moves a few elements by more than
    the output's own rounding, so the bar is on the mean and the tail."""
    got, ref = got.float(), ref.float()
    assert got.shape == ref.shape
    assert torch.isfinite(got).all()
    err = (got - ref).abs()
    assert err.max() <= 2e-2 * ref.abs().max(), f"max err {err.max():.4g}"
    assert err.mean() <= 4e-3, f"mean err {err.mean():.4g}"
    close = (err <= 1e-2 + 1.6e-2 * ref.abs()).float().mean()
    assert close >= 0.995, f"{close:.4f} of elements within tolerance"


LAYOUTS = [(1, False), (3, True), (3, False)]


@pytest.mark.parametrize("streams,broadcast", LAYOUTS)
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 8, 16, 64, 300, 2048])
def test_blend_matches_unfused(tokens, streams, broadcast):
    owner, sl, dest, message, nw = make_layer(tokens, streams, broadcast)
    down, up = owner.controller_down[sl], owner.controller_gain_forget[sl]
    # The new kernels take these shapes, not the fallback.
    assert p.fused_usable(dest, message, down, up, nw)
    assert p.split_usable(message) == (tokens <= p.MAX_TOKENS)
    ref = p.blend_unfused(owner, sl, dest, message, nw, EPS)
    got = p.blend(owner, sl, dest, message, nw, EPS)
    assert_blend_close(got, ref)


@pytest.mark.parametrize("streams,broadcast", LAYOUTS)
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 8, 16])
def test_split_matches_fused(tokens, streams, broadcast):
    owner, sl, dest, message, nw = make_layer(tokens, streams, broadcast)
    down, up = owner.controller_down[sl], owner.controller_gain_forget[sl]
    counts = p._counts(dest.device)
    split = p.blend_split(dest, message, down, up, nw, EPS, counts)
    fused = p.blend_fused(dest, message, down, up, nw, EPS)
    assert_blend_close(split, fused)


@pytest.mark.parametrize(
    "config", [(16, 128, 4, 1), (16, 64, 4, 1), (32, 128, 8, 1), (64, 64, 8, 1)]
)
@pytest.mark.parametrize("tokens", [17, 64, 300])
def test_fused_configs(tokens, config):
    owner, sl, dest, message, nw = make_layer(tokens, 3, True)
    down, up = owner.controller_down[sl], owner.controller_gain_forget[sl]
    ref = p.blend_unfused(owner, sl, dest, message, nw, EPS)
    got = p.blend_fused(dest, message, down, up, nw, EPS, config)
    assert_blend_close(got, ref)


@pytest.mark.parametrize("tokens", [1, 3, 16])
def test_split_counts_and_graph(tokens):
    """The counts are back at 0 after every launch, the result does not
    depend on which program finished last, and a CUDA graph replay of both
    blends of a visit gives the eager bytes."""
    attn = make_layer(tokens, 3, True, seed=1)
    mlp = make_layer(tokens, 1, False, seed=2)

    def visit():
        return [p.blend(o, sl, d, m, nw, EPS) for o, sl, d, m, nw in (attn, mlp)]

    eager = visit()
    counts = p._counts(attn[2].device)
    for _ in range(5):
        again = visit()
        for a, b in zip(eager, again):
            assert torch.equal(a, b)
    torch.cuda.synchronize()
    assert int(counts.abs().sum()) == 0

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        visit()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graphed = visit()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    for a, b in zip(eager, graphed):
        assert torch.equal(a, b)
    assert int(counts.abs().sum()) == 0
    # New inputs in the captured buffers.
    for o, sl, d, m, nw in (attn, mlp):
        m.copy_(torch.randn_like(m))
    g.replay()
    torch.cuda.synchronize()
    for got, (o, sl, d, m, nw) in zip(graphed, (attn, mlp)):
        assert_blend_close(got, p.blend_unfused(o, sl, d, m, nw, EPS))
