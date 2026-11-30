"""Inkling 2 Mini MoE routing at decode / verify sizes: the port's unfused
kernels (`inkling2_moe.route_bf16_unfused`: router `k_group_partials`,
`_route_tokens_kernel`, scatter) against the one-launch
`route_bf16_fused`, for the NVFP4 blocks (w13 gathers token rows: no copy)
and the MXFP8 blocks (bf16 rows copied into the layout: a second launch).

Each case runs under a CUDA graph over --copies routers (576 KiB of bf16
router weight each; 64 copies are 37 MB, past the 32 MB Infinity Cache), so
every call reads its router from DRAM. The floor is one launch (an empty
Triton kernel, timed the same way) plus the router read at 243 GB/s. Every
fused routing is checked against the unfused one first (experts, weights,
layout); a mismatch exits 1.

--breakdown also times `k_group_partials` alone (the old router GEMV): the
rest of the old column is `_route_tokens_kernel` + scatter.

    MODELS=... bench/container/run.sh python bench/kernels/inkling2_route.py
"""

import argparse
import sys
from types import SimpleNamespace

import torch
from strix_vllm import inkling2_moe as p
from vllm.models.inkling2.amd.ops.linear import k_group_partials
from vllm.models.inkling2.amd.ops.moe import NUM_COUNTERS
from vllm.models.inkling2.amd.ops.triton_bmm import expert_plan
from vllm.triton_utils import tl, triton

H, E, TOPK, ROUTE_SCALE = 2304, 128, 8, 8.0
READ_GBPS = 243.0  # gfx1151 read benchmark (bench/arch/timing.py)

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="1,2,4,8,16")
ap.add_argument("--copies", type=int, default=64)
ap.add_argument("--reps", type=int, default=50)
ap.add_argument("--breakdown", action="store_true")
a = ap.parse_args()


def make_gate(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return SimpleNamespace(
        weight=(torch.randn(E, H, device="cuda", generator=g) * 0.02).to(torch.bfloat16),
        bias=torch.randn(E, device="cuda", generator=g) * 0.01,
        counters=torch.zeros(NUM_COUNTERS, dtype=torch.int32, device="cuda"),
        counts=torch.zeros(E, dtype=torch.int32, device="cuda"),
    )


BOUNDS = torch.tensor([0, E], dtype=torch.int32, device="cuda")


def call(fused, gate, x, plan, gather):
    fn = p.route_bf16_fused if fused else p.route_bf16_unfused
    return fn(x, gate.weight, gate.bias, gate.counters, gate.counts, TOPK, ROUTE_SCALE,
              BOUNDS, plan, None, gather)


def graph_us(fn, per):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()  # warm up outside the capture (compiles)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    t0.record()
    for _ in range(a.reps):
        g.replay()
    t1.record()
    torch.cuda.synchronize()
    del g
    return t0.elapsed_time(t1) / a.reps * 1e3 / per


@triton.jit
def _empty_kernel(Out):
    tl.store(Out, 0)


def sweep(fused, gates, xs, plan, gather):
    """One routing per router copy (its own input rows)."""
    return lambda: [call(fused, g, x, plan, gather) for g, x in zip(gates, xs)]


def routing(out, plan):
    """(token, slot) -> (expert, weight bits), independent of the order of a
    tile's rows."""
    (src2dst, gammas, _, tiles), _ = out
    s2d, tiles, gam = src2dst.cpu(), tiles.cpu(), gammas.cpu().view(torch.int32)
    return [None if d < 0 else (int(tiles[d // plan.tile]), int(gam[d])) for d in s2d.tolist()], \
        tiles[2 * plan.max_ctas : 2 * plan.max_ctas + 3].tolist()


def main():
    flag = torch.zeros(1, device="cuda")
    launch = graph_us(lambda: [_empty_kernel[(1,)](flag) for _ in range(a.copies)], a.copies)
    wbytes = E * H * 2
    floor = launch + wbytes / (READ_GBPS * 1e9) * 1e6
    print(f"router {E} x {H} bf16 = {wbytes / 1024:.0f} KiB; empty launch {launch:.1f} us; "
          f"floor (1 launch + read) {floor:.1f} us; {a.copies} routers rotated")
    gates = [make_gate(100 + i) for i in range(a.copies)]
    failed = False
    print(f"{'tokens':>6} {'mode':>6} {'old us':>8} {'fused us':>9} {'speedup':>8} {'floor':>6}  check")
    for tokens in (int(t) for t in a.tokens.split(",")):
        plan = expert_plan(tokens, TOPK, E)
        xs = [torch.randn(tokens, H, device="cuda").to(torch.bfloat16) for _ in range(a.copies)]
        for gather, label in ((True, "gather"), (False, "copy")):
            ok = True
            for i in range(4):
                ref = call(False, gates[i], xs[i], plan, gather)
                got = call(True, gates[i], xs[i], plan, gather)
                ok &= routing(ref, plan) == routing(got, plan)
            failed |= not ok
            old = graph_us(sweep(False, gates, xs, plan, gather), a.copies)
            new = graph_us(sweep(True, gates, xs, plan, gather), a.copies)
            print(f"{tokens:>6} {label:>6} {old:8.1f} {new:9.1f} {old / new:7.2f}x {floor:6.1f}  "
                  f"{'ok' if ok else 'MISMATCH'}", flush=True)
        if a.breakdown:
            pairs = list(zip(gates, xs))
            gemv = graph_us(lambda: [k_group_partials(x, g.weight) for g, x in pairs], a.copies)  # noqa: B023
            print(f"{'':>6} old k_group_partials alone {gemv:.1f} us (launch {launch:.1f})", flush=True)
        del xs
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
