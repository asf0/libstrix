"""Inkling 2 Mini loop controllers: one layer visit (the blend of the 3
attention streams, dest broadcast, then the MLP stream) per variant:

- strix: `inkling2_loop.blend`, the dispatch by batch size (see its module
  docstring)
- pieces: `inkling2_loop.blend_pieces`, the separate kernels (pair_rms_norm,
  split-K controllers + blend_rms_norm, or bmm + blend_up)
- unfused: `inkling2_loop.blend_unfused`, the port's math (pair_rms_norm,
  two bmm, blend_rms_norm)

Past 16 tokens it also prints `blend_fused` at its default config (the
column the FUSED_MIN_TOKENS crossover is read from). Up to --graph-max
tokens run under a CUDA graph, larger batches eagerly between events. Decode cases rotate over --copies sets of weights and
inputs (4.7 MB of weights per visit; 16 copies are 75 MB, past the 32 MB
Infinity Cache), so each replay reads its weights from DRAM. Prefill sizes
also time `blend_fused` over its configs (tokens per program, columns per
step, warps, stages). Every strix output is checked against unfused; a
failure exits 1.

--breakdown splits a decode visit (graphed): an empty Triton launch (the
launch floor, 4 per visit), `_down_rms_kernel` alone and `_up_blend_kernel`
alone, each over --copies weight sets (DRAM) and over one (cache-resident):
cached minus launches is latency, DRAM minus cached is the weight read.

    MODELS=... bench/container/run.sh python bench/kernels/inkling2_controllers.py
"""

import argparse
import sys
from types import SimpleNamespace

import torch
from strix_vllm import inkling2_loop as p
from vllm.triton_utils import tl, triton

D, RANK, EPS = 2304, 64, 1e-5
READ_GBPS = 243.0  # gfx1151 read benchmark (bench/arch/timing.py)
# (tokens per program, columns per step, warps, stages); all compile for
# gfx1151 without VGPR spills except (16, 128, 8, 1).
CONFIGS = [
    (16, 64, 4, 1),
    (16, 128, 4, 1),
    (16, 128, 8, 1),
    (32, 64, 8, 1),
    (32, 128, 8, 1),
    (64, 64, 8, 1),
]

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="1,3,16,32,64,128,256,512,1024,2048,8192")
ap.add_argument("--copies", type=int, default=16)
ap.add_argument("--graph-max", type=int, default=64)
ap.add_argument("--reps", type=int, default=50)
ap.add_argument("--no-sweep", action="store_true")
ap.add_argument("--sweep-tokens", default="64,2048,8192")
ap.add_argument("--breakdown", action="store_true")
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


def fused_blend(config):
    def blend(owner, sl, dest, message, nw, eps):
        down, up = owner.controller_down[sl], owner.controller_gain_forget[sl]
        return p.blend_fused(dest, message, down, up, nw, eps, config)

    return blend


def graph_us(fn, per):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()  # warm up outside the capture (compiles, allocates the counts)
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


@triton.jit
def _empty_kernel(Out):
    tl.store(Out, 0)


def breakdown(tokens, nw3, nw1):
    """us per visit: launch floor, then each split kernel over DRAM / cache."""
    flag = torch.zeros(1, device="cuda")
    print(f"{tokens:>6} breakdown: 4 empty launches "
          f"{graph_us(lambda: [_empty_kernel[(1,)](flag) for _ in range(4)], 1):.1f} us",
          flush=True)
    for copies in (a.copies, 1):
        sets = [layer_set(tokens, 100 + i) for i in range(copies)]
        counts = p._counts(torch.device("cuda"))
        launches = []
        for owner, dest3, msg3, dest1, msg1 in sets:
            for sl, d_, m_, nw in ((slice(0, 3), dest3, msg3, nw3), (slice(3, 4), dest1, msg1, nw1)):
                down = owner.controller_down[sl]
                up = owner.controller_gain_forget[sl]
                launches.append(p.split_launches(d_, m_, down, up, nw, EPS, counts))
        for k1, k2, _ in launches:  # fill the partials once
            k1()
        k1_us = graph_us(lambda: [k1() for k1, _, _ in launches], copies)
        k2_us = graph_us(lambda: [k2() for _, k2, _ in launches], copies)
        both = graph_us(lambda: [(k1(), k2()) for k1, k2, _ in launches], copies)
        where = "DRAM" if copies > 1 else "cache"
        print(f"{'':>6} {where:>5} ({copies} copies): down {k1_us:.1f}, up+blend {k2_us:.1f}, "
              f"both {both:.1f} us per visit", flush=True)
        del sets, launches
        torch.cuda.empty_cache()


def check(got, ref):
    """Mean / max abs error, and whether it passes the test's bar."""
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
    print(f"{'tokens':>6} {'mode':>5} {'copies':>6} {'strix':>9} {'pieces':>9} "
          f"{'unfused':>9} {'fused':>9} {'floor':>8}  check (us per visit)")
    for tokens in (int(t) for t in a.tokens.split(",")):
        graphed = tokens <= a.graph_max
        copies = a.copies if graphed else 1
        sets = [layer_set(tokens, 100 + i) for i in range(copies)]
        timer = graph_us if graphed else event_us
        # Dest (4 streams, as the profiler counts it) + message fp32 in, bf16 out.
        nbytes = wbytes + tokens * D * (4 * (4 + 4) + 2 * 4)
        floor = nbytes / (READ_GBPS * 1e9) * 1e6
        variants = {"strix": p.blend, "pieces": p.blend_pieces, "unfused": p.blend_unfused}
        ref = make_visit(p.blend_unfused, sets[:1], nw3, nw1)()
        got = make_visit(p.blend, sets[:1], nw3, nw1)()
        results = [check(g_, r_) for g_, r_ in zip(got, ref)]
        ok = all(r[0] for r in results)
        failed |= not ok
        if tokens > p.MAX_TOKENS:
            variants["fused"] = fused_blend(None)
        us = {k: timer(make_visit(v, sets, nw3, nw1), copies) for k, v in variants.items()}
        fused = f"{us['fused']:>9.1f}" if "fused" in us else f"{'-':>9}"
        print(f"{tokens:>6} {'graph' if graphed else 'eager':>5} {copies:>6} "
              f"{us['strix']:>9.1f} {us['pieces']:>9.1f} {us['unfused']:>9.1f} {fused} "
              f"{floor:>8.1f}  {'PASS' if ok else 'FAIL'} ({'; '.join(r[1] for r in results)})",
              flush=True)
        if a.breakdown and tokens <= p.MAX_TOKENS:
            breakdown(tokens, nw3, nw1)
        sweep = {int(t) for t in a.sweep_tokens.split(",")}
        if tokens > p.MAX_TOKENS and tokens in sweep and not a.no_sweep:
            best = None
            for config in CONFIGS:
                blend = fused_blend(config)
                got = make_visit(blend, sets[:1], nw3, nw1)()
                results = [check(g_, r_) for g_, r_ in zip(got, ref)]
                ok = all(r[0] for r in results)
                failed |= not ok
                t = timer(make_visit(blend, sets, nw3, nw1), copies)
                if ok and (best is None or t < best[0]):
                    best = (t, config)
                default = " (default)" if config == p.fused_config(tokens) else ""
                print(f"{'':>6} blend_fused bt/bc/warps/stages {config}: {t:9.1f} us"
                      f"  {'PASS' if ok else 'FAIL'}{default}", flush=True)
            if best:
                print(f"{'':>6} best blend_fused config at {tokens} tokens: {best[1]} "
                      f"({best[0]:.1f} us)", flush=True)
        del sets
        torch.cuda.empty_cache()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
