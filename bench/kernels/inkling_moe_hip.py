# SPDX-License-Identifier: GPL-3.0-only
"""Inkling 2 Mini MoE layer, HIP path (torch.ops.strix.inkling2_moe) against
the Triton path (STRIX_DISABLE=inkling2_moe_hip), under CUDA graphs, at the
model's shapes (hidden 2304, intermediate 1152, 128 experts, top 8), with
the memory / WMMA floors next to each time.

Per batch size: a graph of --reps layer calls (one MoE layer each) is
replayed --iters times; the time per layer is the mean. Routing is random-ish
(a random router), so decode touches ~8 experts per token as in the model.
The calls cycle through --rotate inputs with different routing, so each call
reads other experts than the one before, from DRAM as in the model (one
input every call keeps a decode call's ~36 MB of experts in the 32 MB
Infinity Cache: --rotate 1 measures that warm case). The memory floor is the
mean over the inputs.

    bench/container/run.sh python bench/kernels/inkling_moe_hip.py
    bench/container/run.sh python bench/kernels/inkling_moe_hip.py --fmt mxfp8 --tokens 1,8,32
    bench/container/run.sh python bench/kernels/inkling_moe_hip.py --arms hip,env:STRIX_ENABLE=inkling2_moe_decode,triton
    bench/container/run.sh python bench/kernels/inkling_moe_hip.py --gemm   # GEMM v2 configs vs CIRU
    bench/container/run.sh python bench/kernels/inkling_moe_hip.py --gemm --cfgs 2 \
        --lib /work/profiles/hot-ab/hip/inkling_moe_gemm_<tag>.so --skew 1.5

`--gemm --lib a.so;b.so` also runs side libraries of inkling_moe_gemm
(bench/model/hot_hip_build.py) at `--lib-cfg` (0 = auto) and says whether
their routed rows are bitwise the built-in auto config's. `--skew S` scales
the router logits by S (1: the random router; larger: fewer, busier experts,
closer to a real prefill's routing).

Arms: `hip` (default policy: the pieces up to 64 tokens), `hip:<STRIX_DISABLE
names>` (the HIP path with those switches off), `triton` (the whole Triton
path), `env:VAR=VAL[,VAR=VAL]` (the HIP path with STRIX_INKLING2_* or
STRIX_ENABLE set, e.g. env:STRIX_ENABLE=inkling2_moe_decode = the decode
megakernel).
"""

from __future__ import annotations

import argparse
import os
import types

import torch

H, I, E, TOPK = 2304, 1152, 128, 8
BW = 243e9  # B/s, measured stream bandwidth (docs/kernels.md hardware notes)
WMMA_PEAK = 59.4e12  # fp16 WMMA at 2.9 GHz
NVFP4_EXPERT = 2 * I * (H // 2 + H // 16) + H * (I // 2 + I // 16)  # 4,478,976 B
MXFP8_EXPERT = 2 * I * (H + H // 32) + H * (I + I // 32)  # 8,211,456 B
ROUTER = E * H * 2


def build(fmt, dev):
    from strix_vllm.models.inkling2.moe import pretile_nvfp4
    from vllm.models.inkling2.amd.ops import triton_bmm

    g = torch.Generator(device=dev).manual_seed(0)
    gate = types.SimpleNamespace(
        weight=(torch.randn(E, H, device=dev, generator=g) * 0.02).bfloat16(),
        bias=torch.randn(E, device=dev, generator=g) * 0.01,
        counters=torch.zeros(64, dtype=torch.int32, device=dev),
        topk=TOPK,
        route_scale=8.0,
    )
    experts = types.SimpleNamespace(
        nvfp4=fmt == "nvfp4", topk=TOPK, gate_cap=4.0, up_cap=25.0, ep_size=1, num_experts=E,
        expert_bounds=torch.tensor([0, E], dtype=torch.int32, device=dev),
        counts=torch.zeros(E, dtype=torch.int32, device=dev),
        plan=lambda t: triton_bmm.expert_plan(t, TOPK, E), _strix_pretiled_nvfp4=True,
    )
    for name, n, k in (("w13", 2 * I, H), ("w2", H, I)):
        if fmt == "nvfp4":
            q = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device=dev, generator=g)
            s = (torch.rand(E, n, k // 16, device=dev, generator=g) * 0.5 + 0.25).to(
                torch.float8_e4m3fn)
            q, s = pretile_nvfp4(q, s)
            setattr(experts, f"{name}_weight_amax", torch.full((E,), 0.02, device=dev))
            setattr(experts, f"{name}_weight_outer_scale_denominator",
                    torch.ones(1, device=dev))
        else:
            b = torch.randint(0, 256, (E, n, k), dtype=torch.uint8, device=dev, generator=g)
            q = torch.where((b & 0x7F) == 0x7F, b ^ 1, b).view(torch.float8_e4m3fn)
            s = torch.randint(112, 123, (E, n, k // 32), dtype=torch.uint8, device=dev,
                              generator=g)
        setattr(experts, f"{name}_weight", q.contiguous())
        setattr(experts, f"{name}_weight_scale", s.contiguous())
    return types.SimpleNamespace(gate=gate, experts=experts)


def set_arm(arm):
    for v in ("STRIX_DISABLE", "STRIX_ENABLE", "STRIX_INKLING2_GEMV_MAX_TOKENS",
              "STRIX_INKLING2_GEMM_CFG"):
        os.environ.pop(v, None)
    if arm.startswith("hip:"):
        os.environ["STRIX_DISABLE"] = arm[4:]
    elif arm.startswith("env:"):
        for kv in arm[4:].split(","):
            k, v = kv.split("=", 1)
            os.environ[k] = v


def graph_time(fn, reps, iters):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / (iters * reps)  # us per call


def floor_us(fmt, tokens, ids):
    touched = ids.unique().numel()
    per = NVFP4_EXPERT if fmt == "nvfp4" else MXFP8_EXPERT
    mem = (touched * per + ROUTER) / BW * 1e6
    flops = tokens * TOPK * 2 * (2 * I * H + H * I)
    return touched, mem, flops / WMMA_PEAK * 1e6, flops


def layer_bench(a, dev):
    from strix_vllm.models.inkling2 import moe as inkling2_moe

    layer = build(a.fmt, dev)
    arms = a.arms.split(",")
    print(f"{a.fmt}: us per layer (CUDA graph of {a.reps} calls x {a.iters} replays)")
    print(f"{'tokens':>6} {'path':>20} {'experts':>7} {'mem floor':>9} {'wmma floor':>10} "
          + " ".join(f"{arm:>24}" for arm in arms))
    for tokens in [int(t) for t in a.tokens.split(",")]:
        g = torch.Generator(device=dev).manual_seed(tokens)
        xs, floors = [], []
        for _ in range(max(1, a.rotate)):
            x = torch.randn(tokens, H, device=dev, generator=g).bfloat16()
            logits = x.float() @ layer.gate.weight.float().t() + layer.gate.bias
            xs.append(x)
            floors.append(floor_us(a.fmt, tokens, logits.topk(TOPK, -1).indices))
        touched = round(sum(f[0] for f in floors) / len(floors))
        mem = sum(f[1] for f in floors) / len(floors)
        _, _, wmma, flops = floors[0]
        set_arm("hip")
        path = inkling2_moe.hip_path(layer.experts, layer.experts.plan(tokens), tokens)
        times = []
        for arm in arms:
            set_arm(arm)
            calls = iter(range(1 << 62))

            def call():
                inkling2_moe.moe_forward(layer, xs[next(calls) % len(xs)])

            us = graph_time(call, a.reps, a.iters)
            tf = flops / us / 1e6
            times.append(f"{us:9.1f} ({tf:5.1f} TF)")
        print(f"{tokens:6d} {path:>20} {touched:7d} {mem:9.1f} {wmma:10.1f} " + " ".join(
            f"{t:>24}" for t in times), flush=True)
    set_arm("hip")


def gemm_bench(a, dev):
    """GEMM v2 (each config) against nvfp4_moe_wmma / mxfp8_moe_wmma on the
    w13 (+ SwiGLU) and w2 GEMMs of a routed batch."""
    from strix_vllm.models.inkling2 import moe as inkling2_moe

    layer = build(a.fmt, dev)
    ex = layer.experts
    if a.skew != 1.0:
        layer.gate.weight.mul_(a.skew)
    nv = a.fmt == "nvfp4"
    libs = []
    for path in [p for p in a.lib.split(";") if p]:
        torch.ops.load_library(path)
        tag = path.rsplit("_", 1)[-1].split(".")[0]
        libs.append((f"lib {tag}", getattr(getattr(torch.ops, f"strix_hot_{tag}"),
                                          "inkling_moe_gemm")))
    cfgs = [int(c) for c in a.cfgs.split(",") if c]
    for tokens in [int(t) for t in a.tokens.split(",")]:
        plan = ex.plan(tokens)
        g = torch.Generator(device=dev).manual_seed(tokens)
        x = torch.randn(tokens, H, device=dev, generator=g).bfloat16()
        rows_n = plan.tile * plan.max_ctas
        i32 = dict(dtype=torch.int32, device=dev)
        src2dst, rows = torch.empty(tokens * TOPK, **i32), torch.empty(tokens * TOPK, **i32)
        tiles, row_token = torch.empty(2 * plan.max_ctas + 3, **i32), torch.empty(rows_n, **i32)
        gam = torch.empty(rows_n, dtype=torch.float32, device=dev)
        x16 = torch.empty(tokens, H, dtype=torch.float16, device=dev) if tokens > 64 else None
        torch.ops.strix.inkling_moe_route(
            src2dst, gam, rows, tiles, row_token, inkling2_moe.hip_workspace(x.device), ex.counts,
            x, layer.gate.weight, layer.gate.bias, ex.expert_bounds, None, x16, None, TOPK, 8.0,
            plan.tile, plan.max_ctas)
        flops13 = tokens * TOPK * 2 * 2 * I * H
        flops2 = tokens * TOPK * 2 * H * I
        a13 = torch.empty(rows_n, I, dtype=torch.bfloat16, device=dev)
        a13h = torch.empty(rows_n, I, dtype=torch.float16, device=dev)
        down = torch.empty(rows_n, H, dtype=torch.bfloat16, device=dev)
        nvx = lambda n: ((getattr(ex, f"{n}_weight_amax"),  # noqa: E731
                          getattr(ex, f"{n}_weight_outer_scale_denominator")) if nv else ())
        res = {}
        if plan.tile >= 64 and a.ciru:
            ciru = torch.ops.strix.nvfp4_moe_wmma if nv else torch.ops.strix.mxfp8_moe_wmma
            res["ciru w13"] = (graph_time(lambda: ciru(
                a13, x, ex.w13_weight, ex.w13_weight_scale, *nvx("w13"), tiles, plan.max_ctas,
                plan.tile, gam, 4.0, 25.0, row_token), a.reps, a.iters), flops13)
            res["ciru w2"] = (graph_time(lambda: ciru(
                down, a13, ex.w2_weight, ex.w2_weight_scale, *nvx("w2"), tiles, plan.max_ctas,
                plan.tile, None, 0.0, 0.0, None), a.reps, a.iters), flops2)
        amax = lambda n: nvx(n) if nv else (None, None)  # noqa: E731
        act = x16 if x16 is not None else x
        # Routed rows of the layout and the reference outputs (built-in, auto config).
        t_cpu = tiles.cpu()
        nt = min(int(t_cpu[2 * plan.max_ctas]), plan.max_ctas)
        mask = torch.zeros(rows_n, dtype=torch.bool)
        sizes = {}
        for i in range(nt):
            end = int(t_cpu[plan.max_ctas + i])
            mask[i * plan.tile:end] = True
            sizes[int(t_cpu[i])] = sizes.get(int(t_cpu[i]), 0) + max(0, end - i * plan.tile)
        mask = mask.to(dev)
        routed = int(mask.sum())
        flops13 = routed * 2 * 2 * I * H
        flops2 = routed * 2 * H * I
        top = sorted(sizes.values(), reverse=True)
        print(f"{a.fmt} tokens {tokens} tile {plan.tile}: {len(sizes)} experts, rows per expert "
              f"max {top[0]} median {top[len(top) // 2]} min {top[-1]}, {nt} tiles", flush=True)
        ref13 = torch.zeros_like(a13h)
        torch.ops.strix.inkling_moe_gemm(ref13, act, ex.w13_weight, ex.w13_weight_scale,
                                         *amax("w13"), tiles, plan.max_ctas, plan.tile, gam, 4.0,
                                         25.0, row_token, 0)
        ref2 = torch.zeros_like(down)
        torch.ops.strix.inkling_moe_gemm(ref2, ref13, ex.w2_weight, ex.w2_weight_scale,
                                         *amax("w2"), tiles, plan.max_ctas, plan.tile, None, 0.0,
                                         0.0, None, 0)
        variants = [(f"v2 cfg{c}", torch.ops.strix.inkling_moe_gemm, c) for c in cfgs]
        variants += [(name, op, a.lib_cfg) for name, op in libs]
        bits = {}
        for name, op, cfg in variants:
            o13, o2 = torch.zeros_like(a13h), torch.zeros_like(down)
            res[f"{name} w13"] = (graph_time(lambda: op(
                o13, act, ex.w13_weight, ex.w13_weight_scale, *amax("w13"), tiles,
                plan.max_ctas, plan.tile, gam, 4.0, 25.0, row_token, cfg), a.reps, a.iters),
                flops13)
            res[f"{name} w2"] = (graph_time(lambda: op(
                o2, ref13, ex.w2_weight, ex.w2_weight_scale, *amax("w2"), tiles,
                plan.max_ctas, plan.tile, None, 0.0, 0.0, None, cfg), a.reps, a.iters), flops2)
            bits[name] = (torch.equal(o13[mask], ref13[mask]), torch.equal(o2[mask], ref2[mask]))
        for k, (us, fl) in res.items():
            name, which = k.rsplit(" ", 1)
            b = bits.get(name)
            same = "" if b is None else ("  bitwise" if b[which == "w2"] else "  DIFFERS")
            print(f"  {k:>24} {us:9.1f} us {fl / us / 1e6:5.1f} TF  floor@41TF "
                  f"{fl / 41e6:8.1f} us{same}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fmt", default="nvfp4", choices=["nvfp4", "mxfp8"])
    p.add_argument("--tokens", default="1,2,8,16,32,64,128,384,2048,8192")
    p.add_argument("--arms", default="hip,env:STRIX_ENABLE=inkling2_moe_decode")
    p.add_argument("--reps", type=int, default=16)
    p.add_argument("--rotate", type=int, default=16,
                   help="inputs cycled through the calls (1: the same experts every call)")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--gemm", action="store_true", help="GEMM v2 configs against the CIRU kernels")
    p.add_argument("--cfgs", default="1,2,3", help="--gemm: built-in configs to run")
    p.add_argument("--ciru", type=int, default=1, help="--gemm: also run the CIRU kernels")
    p.add_argument("--lib", default="", help="--gemm: ;-separated inkling_moe_gemm side libraries")
    p.add_argument("--lib-cfg", type=int, default=0, help="--gemm: config passed to --lib")
    p.add_argument("--skew", type=float, default=1.0, help="--gemm: router logit scale")
    a = p.parse_args()
    import strix  # noqa: F401

    dev = "cuda"
    if a.gemm:
        if a.tokens == p.get_default("tokens"):
            a.tokens = "200,400,2048,8192"
        gemm_bench(a, dev)
    else:
        layer_bench(a, dev)


if __name__ == "__main__":
    main()
