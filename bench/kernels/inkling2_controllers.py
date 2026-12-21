"""Inkling 2 Mini loop controllers: one layer visit (the blend of the 3
attention streams, dest broadcast, then the MLP stream) per HIP variant:

- strix: `inkling2_loop.blend`, the dispatch by batch size
- split: `inkling_loop_split` (1-16 tokens)
- hip: `inkling_loop_blend` (1-64 tokens)
- big: `inkling_loop_big` (any token count)
- unfused: `inkling2_loop.blend_unfused` (HIP norms + two hipBLAS bmm)

    MODELS=... bench/container/run.sh python bench/kernels/inkling2_controllers.py
"""

import argparse
import sys
from types import SimpleNamespace

import strix  # noqa: F401  (registers torch.ops.strix)
import torch
from strix_vllm.models.inkling2 import loop as p

D, RANK, EPS = 2304, 64, 1e-5
READ_GBPS = 243.0  # gfx1151 read benchmark (bench/arch/timing.py)

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="1,2,3,4,5,8,16,32,64,128,192,256,512,1024,2048,8192")
ap.add_argument("--copies", type=int, default=16)
ap.add_argument("--graph-max", type=int, default=64)
ap.add_argument("--reps", type=int, default=50)
ap.add_argument("--hip-grids", default="", help="e.g. 40,80,160: inkling_loop_blend at these grids")
a = ap.parse_args()


def layer_set(tokens, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=g)

    owner = SimpleNamespace(
        controller_down=(randn(4, RANK, 2 * D) * 0.02).to(torch.bfloat16),
        controller_gain_forget=(randn(4, 2 * D, RANK) * 0.05).to(torch.bfloat16),
    )
    dest3 = randn(1, tokens, D).expand(3, -1, -1)
    msg3 = randn(3, tokens, D)
    dest1 = randn(1, tokens, D)
    msg1 = randn(1, tokens, D)
    return owner, dest3, msg3, dest1, msg1


def make_visit(blend, sets, nw3, nw1):
    def visit():
        outs = []
        for owner, dest3, msg3, dest1, msg1 in sets:
            outs.append(blend(owner, slice(0, 3), dest3, msg3, nw3, EPS))
            outs.append(blend(owner, slice(3, 4), dest1, msg1, nw1, EPS))
        return outs

    return visit


def graph_us(fn, per):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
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


def event_us(fn, per):
    for _ in range(2):
        fn()
    reps = max(3, a.reps // 5)
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    t0.record()
    for _ in range(reps):
        fn()
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) / reps * 1e3 / per


def split_blend(owner, sl, dest, message, nw, eps):
    down, up = owner.controller_down[sl], owner.controller_gain_forget[sl]
    out = torch.empty(message.shape, dtype=torch.bfloat16, device=message.device)
    torch.ops.strix.inkling_loop_split(
        out, p._hip_ws(message.device), dest, message, down, up, nw, p._PAIR_EPS, eps
    )
    return out


def hip_blend(grid=0):
    def blend(owner, sl, dest, message, nw, eps):
        down, up = owner.controller_down[sl], owner.controller_gain_forget[sl]
        out = torch.empty(message.shape, dtype=torch.bfloat16, device=message.device)
        torch.ops.strix.inkling_loop_blend(
            out, p._hip_ws(message.device), dest, message, down, up, nw, p._PAIR_EPS, eps, grid
        )
        return out

    return blend


def big_blend(owner, sl, dest, message, nw, eps):
    down, up = owner.controller_down[sl], owner.controller_gain_forget[sl]
    out = torch.empty(message.shape, dtype=torch.bfloat16, device=message.device)
    torch.ops.strix.inkling_loop_big(out, dest, message, down, up, nw, p._PAIR_EPS, eps)
    return out


def check(got, ref):
    got, ref = got.float(), ref.float()
    err = (got - ref).abs()
    close = (err <= 1e-2 + 1.6e-2 * ref.abs()).float().mean().item()
    ok = (
        bool(torch.isfinite(got).all())
        and err.max().item() <= 2e-2 * ref.abs().max().item()
        and err.mean().item() <= 4e-3
        and close >= 0.995
    )
    return ok, f"err mean {err.mean().item():.2e} max {err.max().item():.3f}"


def main():
    failed = False
    nw3 = (torch.rand(1, D, device="cuda") + 0.5).to(torch.bfloat16).expand(3, -1)
    nw1 = (torch.rand(1, D, device="cuda") + 0.5).to(torch.bfloat16)
    wbytes = 4 * 2 * RANK * 2 * D * 2
    print(f"one visit = blend(3 streams) + blend(1 stream); D {D}, rank {RANK}")
    print(f"{'tokens':>6} {'mode':>5} {'copies':>6} {'strix':>9} {'split':>9} {'hip':>9} {'big':>9} "
          f"{'unfused':>9} {'floor':>8}  check (us per visit)")
    for tokens in (int(t) for t in a.tokens.split(",")):
        graphed = tokens <= a.graph_max
        copies = a.copies if graphed else 1
        sets = [layer_set(tokens, 100 + i) for i in range(copies)]
        timer = graph_us if graphed else event_us
        nbytes = wbytes + tokens * D * (4 * (4 + 4) + 2 * 4)
        floor = nbytes / (READ_GBPS * 1e9) * 1e6
        variants = {"strix": p.blend, "unfused": p.blend_unfused}
        if tokens <= 16:
            variants["split"] = split_blend
        if tokens <= 64:
            variants["hip"] = hip_blend()
        if hasattr(torch.ops.strix, "inkling_loop_big"):
            variants["big"] = big_blend
        ref = make_visit(p.blend_unfused, sets[:1], nw3, nw1)()
        results = []
        for k in ("strix", "split", "hip", "big"):
            if k in variants:
                got = make_visit(variants[k], sets[:1], nw3, nw1)()
                results += [check(g_, r_) for g_, r_ in zip(got, ref)]
        ok = all(r[0] for r in results)
        failed |= not ok
        us = {k: timer(make_visit(v, sets, nw3, nw1), copies) for k, v in variants.items()}
        split = f"{us['split']:>9.1f}" if "split" in us else f"{'-':>9}"
        hip = f"{us['hip']:>9.1f}" if "hip" in us else f"{'-':>9}"
        big = f"{us['big']:>9.1f}" if "big" in us else f"{'-':>9}"
        print(f"{tokens:>6} {'graph' if graphed else 'eager':>5} {copies:>6} "
              f"{us['strix']:>9.1f} {split} {hip} {big} {us['unfused']:>9.1f} "
              f"{floor:>8.1f}  {'PASS' if ok else 'FAIL'} ({'; '.join(r[1] for r in results)})",
              flush=True)
        if tokens <= 64 and a.hip_grids:
            for grid in (int(g_) for g_ in a.hip_grids.split(",")):
                t = timer(make_visit(hip_blend(grid), sets, nw3, nw1), copies)
                print(f"{'':>6} inkling_loop_blend grid {grid}: {t:9.1f} us", flush=True)
        del sets
        torch.cuda.empty_cache()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
