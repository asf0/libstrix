# SPDX-License-Identifier: GPL-3.0-only
"""libstrix moe_w8a8_decode against vLLM's Triton int8 W8A8 fused_moe at
decode sizes, Qwen3.6-35B-A3B-INT8-W8A8 shapes (E = 256, top-8, w13 N=1024
K=2048, w2 N=2048 K=512, per-channel scales). Each token picks 8 random
distinct experts; 16 routings per graph, so consecutive calls touch different
experts and the weights stream from DRAM (768 MiB of experts, 32 MB cache).
Timed under CUDA graphs. GB/s counts the int8 weight bytes of the experts a
call touches; floor = those bytes at 243 GB/s.

Columns: the whole block (both GEMMs, activation quantization and moe_sum;
Triton: fused_experts_impl on bf16 input, which quantizes per token itself),
then strix's two GEMMs alone. The first routing's outputs are compared.

    bench/container/run.sh python bench/kernels/moe_w8a8_decode.py
"""

import strix  # noqa: F401  (loads torch.ops.strix)
import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

dev = torch.device("cuda")
E, TOP_K, H, I = 256, 8, 2048, 512
READ_GBPS = 243.0
SETS = 16

torch.manual_seed(0)
w1 = torch.randint(-127, 128, (E, 2 * I, H), dtype=torch.int8, device=dev)
w2 = torch.randint(-127, 128, (E, H, I), dtype=torch.int8, device=dev)
s1 = torch.rand(E, 2 * I, 1, device=dev) * 0.004 + 0.0005
s2 = torch.rand(E, H, 1, device=dev) * 0.004 + 0.0005


def graph_us(calls) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for c in calls:
            c()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c in calls:
            c()
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(10):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / (10 * len(calls)) * 1e3


def run(tokens: int) -> None:
    slots = tokens * TOP_K
    routes = []
    for _ in range(SETS):
        ids = torch.stack([torch.randperm(E, device=dev)[:TOP_K] for _ in range(tokens)])
        tw = torch.rand(tokens, TOP_K, device=dev)
        tw = tw / tw.sum(-1, keepdim=True)
        routes.append((ids.to(torch.int32).contiguous(), tw, tw.reshape(-1).contiguous()))
    experts = sum(r[0].unique().numel() for r in routes) / SETS
    gb = experts * (2 * I * H + H * I) / 1e9
    floor = gb / READ_GBPS * 1e6

    x = torch.randn(tokens, H, device=dev, dtype=torch.bfloat16)
    out = torch.empty(tokens, H, device=dev, dtype=torch.bfloat16)
    cache2 = torch.empty(slots, I, device=dev, dtype=torch.bfloat16)
    cache3 = torch.empty(slots, H, device=dev, dtype=torch.bfloat16)
    s1f, s2f = s1.reshape(E, 2 * I), s2.reshape(E, H)

    def w13(ids):
        torch.ops.strix.moe_w8a8_decode(cache2, x, None, w1, s1f, ids, None, TOP_K, True)

    def w2_(ids, twf):
        torch.ops.strix.moe_w8a8_decode(cache3, cache2, None, w2, s2f, ids, twf, 1, False)

    def strix_block(ids, twf):
        w13(ids)
        w2_(ids, twf)
        ops.moe_sum(cache3.view(tokens, TOP_K, H), out)

    def triton_block(ids, tw):
        return fused_experts_impl(x, w1, w2, tw, ids, activation="silu", use_int8_w8a8=True,
                                  per_channel_quant=True, w1_scale=s1, w2_scale=s2)

    ids0, tw0, twf0 = routes[0]
    ref = triton_block(ids0, tw0).float()
    strix_block(ids0, twf0)
    torch.cuda.synchronize()
    diff = (out.float() - ref).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), 0).item()

    t_triton = graph_us([lambda r=r: triton_block(r[0], r[1]) for r in routes])
    t_strix = graph_us([lambda r=r: strix_block(r[0], r[2]) for r in routes])
    t_w13 = graph_us([lambda r=r: w13(r[0]) for r in routes])
    t_w2 = graph_us([lambda r=r: w2_(r[0], r[2]) for r in routes])
    print(f"{tokens:>6} {experts:>7.1f} {floor:>7.1f} {t_triton:>8.1f} {t_strix:>8.1f} "
          f"{gb / t_strix * 1e6:>6.1f} {t_w13:>7.1f} {t_w2:>7.1f}  "
          f"max|d| {diff:.3g} cos {cos:.6f}", flush=True)


print(f"{'tokens':>6} {'experts':>7} {'floor':>7} {'triton':>8} {'strix':>8} "
      f"{'GB/s':>6} {'w13':>7} {'w2':>7}  check", flush=True)
for tokens in (1, 3, 4, 8, 16):
    run(tokens)
