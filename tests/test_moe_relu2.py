# SPDX-License-Identifier: GPL-3.0-only
"""Native non-gated ReLU² BF16 MoE kernels and their dispatch path."""

import pytest
import torch

import strix


pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")
OPS = torch.ops.strix
BF16 = torch.bfloat16


def align(topk_ids: torch.Tensor, block_m: int, num_experts: int):
    flat = topk_ids.flatten().cpu()
    pad = flat.numel()
    sorted_ids, expert_ids = [], []
    for expert in range(num_experts):
        ids = (flat == expert).nonzero().flatten().tolist()
        if not ids:
            continue
        ids += [pad] * (-len(ids) % block_m)
        sorted_ids += ids
        expert_ids += [expert] * (len(ids) // block_m)
    total = len(sorted_ids)
    sorted_ids += [pad] * (block_m // 2 + 3)
    expert_ids += [0]
    device = topk_ids.device
    return (
        torch.tensor(sorted_ids, dtype=torch.int32, device=device),
        torch.tensor(expert_ids, dtype=torch.int32, device=device),
        torch.tensor([total], dtype=torch.int32, device=device),
    )


def weights(e: int, n: int, k: int, seed: int) -> torch.Tensor:
    # A 64-element row pad exercises the checkpoint's padded-weight layout.
    g = torch.Generator(device="cuda").manual_seed(seed)
    storage = torch.randn((e, n, k + 64), device="cuda", generator=g, dtype=BF16)
    return (storage / k**0.5)[:, :, :k]


def routes(tokens: int, e: int, top_k: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.stack(
        [torch.randperm(e, device="cuda", generator=g)[:top_k] for _ in range(tokens)]
    )
    return ids.to(torch.int32).contiguous()


def inputs(tokens: int, seed: int):
    e, top_k, h, i = 4, 2, 128, 192
    w1, w2 = weights(e, i, h, seed), weights(e, h, i, seed + 1)
    g = torch.Generator(device="cuda").manual_seed(seed + 2)
    x = (torch.randn((tokens, h), device="cuda", generator=g, dtype=BF16) * 0.5)
    ids = routes(tokens, e, top_k, seed + 3)
    tw = torch.rand((tokens, top_k), device="cuda", generator=g, dtype=torch.float32)
    return e, top_k, h, i, w1, w2, x, ids, tw


def reference(a: torch.Tensor, b: torch.Tensor, ids: torch.Tensor, a_top_k: int,
              weights_: torch.Tensor | None = None, relu2: bool = False) -> torch.Tensor:
    flat = ids.flatten().long()
    out = torch.zeros((flat.numel(), b.size(1)), device=a.device, dtype=torch.float32)
    valid = (flat >= 0) & (flat < b.size(0))
    for expert in flat[valid].unique().tolist():
        slots = (flat == expert).nonzero().flatten()
        h = a[slots // a_top_k].float() @ b[expert].float().t()
        if relu2:
            h = torch.relu(h).square()
        if weights_ is not None:
            h = h * weights_.reshape(-1)[slots, None]
        out[slots] = h
    return out


def assert_close(got: torch.Tensor, want: torch.Tensor) -> None:
    torch.testing.assert_close(got.float(), want.float(), rtol=3e-2, atol=3e-2)


def test_relu2_plan_meta() -> None:
    x = torch.empty((4, 128), device="meta", dtype=BF16)
    w1 = torch.empty((4, 192, 128), device="meta", dtype=BF16)
    w2 = torch.empty((4, 128, 192), device="meta", dtype=BF16)
    ids = torch.empty((4, 2), device="meta", dtype=torch.int32)
    route, bm, bn, _ = OPS.moe_bf16_plan(x, w1, w2, ids, "relu2_no_mul")
    assert route == strix._C.MOE_BF16_GEMM
    assert (bm, bn) == (64, 64)
    bad = torch.empty((4, 190, 128), device="meta", dtype=BF16)
    route, _, _, _ = OPS.moe_bf16_plan(x, bad, w2, ids, "relu2_no_mul")
    assert route == strix._C.MOE_BF16_TRITON


@pytest.mark.parametrize("tokens", [1, 3, 16, 65])
def test_relu2_grouped_dispatch(tokens: int) -> None:
    e, top_k, h, i, w1, w2, x, ids, tw = inputs(tokens, 100 + tokens)
    route, bm, bn, _ = OPS.moe_bf16_plan(x, w1, w2, ids, "relu2_no_mul")
    assert route == strix._C.MOE_BF16_GEMM and bn == 64
    sorted_ids, expert_ids, num_post = align(ids, bm, e)
    slots = tokens * top_k
    c2 = torch.full((slots, i), float("nan"), device="cuda", dtype=BF16)
    c3 = torch.full((slots, h), float("nan"), device="cuda", dtype=BF16)
    OPS.moe_bf16_run(c2, c3, x, w1, w2, sorted_ids, expert_ids, num_post, tw,
                     top_k, bm, bn, "relu2_no_mul", False)
    want2 = reference(x, w1, ids, top_k, relu2=True)
    want3 = reference(want2.to(BF16), w2, ids, 1, tw)
    assert_close(c2, want2)
    assert_close(c3, want3)


@pytest.mark.parametrize("tokens", [1, 2, 4, 8, 16])
def test_relu2_decode_pair(tokens: int) -> None:
    e, top_k, h, i, w1, w2, x, ids, tw = inputs(tokens, 200 + tokens)
    slots = tokens * top_k
    c2 = torch.full((slots, i), float("nan"), device="cuda", dtype=BF16)
    c3 = torch.full((slots, h), float("nan"), device="cuda", dtype=BF16)
    OPS.moe_decode_pair(c2, c3, x, w1, w2, None, None, tw, ids,
                        "relu2_no_mul", False, "bf16")
    want2 = reference(x, w1, ids, top_k, relu2=True)
    want3 = reference(want2.to(BF16), w2, ids, 1, tw)
    assert_close(c2, want2)
    assert_close(c3, want3)


@pytest.mark.parametrize("case", ["repeat", "invalid", "padding"])
def test_relu2_decode_degenerate_routes(case: str) -> None:
    tokens, e, top_k = 4, 4, 2
    _, _, h, i, w1, w2, x, ids, tw = inputs(tokens, 300)
    if case == "repeat":
        ids[:] = 1
    elif case == "invalid":
        ids[0, 0] = -1
        ids[1, 1] = e + 7
    else:
        ids[tokens // 2:] = -1
    slots = tokens * top_k
    c2 = torch.full((slots, i), float("nan"), device="cuda", dtype=BF16)
    c3 = torch.full((slots, h), float("nan"), device="cuda", dtype=BF16)
    OPS.moe_decode_pair(c2, c3, x, w1, w2, None, None, tw, ids,
                        "relu2_no_mul", False, "bf16")
    want2 = reference(x, w1, ids, top_k, relu2=True)
    want3 = reference(want2.to(BF16), w2, ids, 1, tw)
    assert_close(c2, want2)
    assert_close(c3, want3)
    dead = ((ids < 0) | (ids >= e)).flatten()
    assert (c2[dead] == 0).all() and (c3[dead] == 0).all()


def test_relu2_decode_cuda_graph_replay() -> None:
    tokens = 4
    e, top_k, h, i, w1, w2, x, ids, tw = inputs(tokens, 400)
    slots = tokens * top_k
    c2 = torch.full((slots, i), float("nan"), device="cuda", dtype=BF16)
    c3 = torch.full((slots, h), float("nan"), device="cuda", dtype=BF16)

    def step():
        OPS.moe_decode_pair(c2, c3, x, w1, w2, None, None, tw, ids,
                            "relu2_no_mul", False, "bf16")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for seed in (401, 402):
        _, _, _, _, _, _, new_x, new_ids, new_tw = inputs(tokens, seed)
        x.copy_(new_x)
        ids.copy_(new_ids)
        tw.copy_(new_tw)
        c2.fill_(float("nan"))
        c3.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        e2 = torch.empty_like(c2)
        e3 = torch.empty_like(c3)
        OPS.moe_decode_pair(e2, e3, x, w1, w2, None, None, tw, ids,
                            "relu2_no_mul", False, "bf16")
        assert torch.equal(c2.view(torch.int16), e2.view(torch.int16))
        assert torch.equal(c3.view(torch.int16), e3.view(torch.int16))


def test_relu2_grouped_cuda_graph_replay() -> None:
    tokens = 4
    e, top_k, h, i, w1, w2, x, ids, tw = inputs(tokens, 500)
    route, bm, bn, _ = OPS.moe_bf16_plan(x, w1, w2, ids, "relu2_no_mul")
    assert route == strix._C.MOE_BF16_GEMM
    sorted_ids, expert_ids, num_post = align(ids, bm, e)
    slots = tokens * top_k
    c2 = torch.empty((slots, i), device="cuda", dtype=BF16)
    c3 = torch.empty((slots, h), device="cuda", dtype=BF16)

    def step():
        OPS.moe_bf16_run(c2, c3, x, w1, w2, sorted_ids, expert_ids, num_post, tw,
                         top_k, bm, bn, "relu2_no_mul", False)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for seed in (501, 502):
        _, _, _, _, _, _, new_x, _, new_tw = inputs(tokens, seed)
        x.copy_(new_x)
        tw.copy_(new_tw)
        graph.replay()
        torch.cuda.synchronize()
        e2 = torch.empty_like(c2)
        e3 = torch.empty_like(c3)
        OPS.moe_bf16_run(e2, e3, x, w1, w2, sorted_ids, expert_ids, num_post, tw,
                         top_k, bm, bn, "relu2_no_mul", False)
        assert torch.equal(c2.view(torch.int16), e2.view(torch.int16))
        assert torch.equal(c3.view(torch.int16), e3.view(torch.int16))
