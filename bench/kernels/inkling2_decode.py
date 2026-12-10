# SPDX-License-Identifier: GPL-3.0-only
"""Inkling 2 Mini's int4-g32 attention projections at decode sizes, under
CUDA graphs with cold weights, against the bytes each call must read at
243 GB/s: vLLM's wvSplitK_int4_g (STRIX_DISABLE=inkling2_w4_skinny) against
strix::w4a16_skinny_gemm (the default, each cfg), and q / k / v from three
inputs as three calls against one call on the stacked rows (inkling2_w4_qkv).

A graph holds one call per weight copy, enough of them that no call reads its
bytes from the 32 MB MALL; the time per call includes the ~2 us between
kernels a graph replay has, as in the model. It checks that the stacked call
agrees with separate calls bitwise and ends with the per-step total at the
decode step's call counts (2k step: 20 + 28 x 3 + 48 projections).

    bench/container/run.sh python bench/kernels/inkling2_decode.py
"""

import argparse
import statistics

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

FLOOR_GBS = 243.0
HIDDEN = 2304
# Per-step call counts of single-request decode (2k trace).
QKVR_CALLS, QKV_SETS, WO_CALLS = 20, 28, 48
COLD_BYTES = 192 << 20

p = argparse.ArgumentParser()
p.add_argument("--only", default="w4")
p.add_argument("--reps", type=int, default=9)
a = p.parse_args()


def ints(s):
    return [int(x) for x in s.split(",") if x]


def graph_us(calls, reps=None):
    """Median time per call of `calls` captured in one graph."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for c in calls:
            c()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for c in calls:
            c()
    g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps or a.reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1) * 1e3 / len(calls))
    del g
    return statistics.median(times)


def floor_us(nbytes):
    return nbytes / FLOOR_GBS / 1e3


def row(name, us, nbytes, extra=""):
    f = floor_us(nbytes)
    print(f"  {name:34s} {us:8.1f} us  floor {f:7.1f} us  x{us / f:5.2f}  {extra}", flush=True)


def bits(t):
    return t.view(torch.int16)


# ------------------------------------------------------------------- w4
def bench_w4():
    import vllm._custom_ops as ops
    _w4_skinny_cfg = torch.ops.strix.w4_skinny_cfg  # the skinny op's cfg policy
    from vllm.utils.platform_utils import num_compute_units

    print("== int4-g32 attention projections (1 token)", flush=True)
    cu = num_compute_units()
    g = torch.Generator(device="cuda").manual_seed(0)

    def copies(n, k):
        nbytes = n * k * 9 // 16
        count = max(2, -(-COLD_BYTES // nbytes))
        return [
            (torch.randint(-128, 128, (n, k // 2), dtype=torch.int8, device="cuda", generator=g),
             (torch.rand(n, k // 32, device="cuda", generator=g) * 0.01).bfloat16())
            for _ in range(count)
        ], nbytes

    def vllm_call(x, w, s):
        return lambda: ops.wvSplitK_int4_g(w, x, s, cu, 32, None, None)

    def strix_call(x, w, s, cfg):
        return lambda: torch.ops.strix.w4a16_skinny_gemm(x, w, s, None, 32, cfg)

    shapes = {"qkvr 8600x2304": (8600, HIDDEN), "q side 6552x2304": (6552, HIDDEN),
              "k / v 1024x2304": (1024, HIDDEN), "wo 2304x3072": (HIDDEN, 3072)}
    best = {}
    for label, (n, k) in shapes.items():
        ws, nbytes = copies(n, k)
        x = torch.randn(1, k, device="cuda", generator=g).bfloat16()
        ref = vllm_call(x, *ws[0])().float()
        got = strix_call(x, *ws[0], _w4_skinny_cfg(1, n))().float()
        err = ((got - ref).norm() / ref.norm()).item()
        print(f" {label}: strix vs vLLM rel. difference {err:.1e}", flush=True)
        us_v = graph_us([vllm_call(x, w, s) for w, s in ws])
        row("vLLM wvSplitK_int4_g", us_v, nbytes)
        default = _w4_skinny_cfg(1, n)
        res = {}
        for cfg in sorted({-1, 0, 1, 2, 3, default}):
            res[cfg] = graph_us([strix_call(x, w, s, cfg) for w, s in ws])
            row(f"strix w4a16_skinny cfg {cfg}{' (plugin)' if cfg == default else ''}", res[cfg], nbytes)
        best[label] = (us_v, res[default])
        del ws
    # q / k / v from three inputs: three calls against the stacked rows.
    ws, nbytes = copies(8600, HIDDEN)
    xs = torch.randn(3, 1, HIDDEN, device="cuda", generator=g).bfloat16()
    stacked = xs.view(3, HIDDEN)
    sl = ((0, 6552), (6552, 7576), (7576, 8600))

    def three(w, s, call):
        fns = [call(xs[i], w[a_:b_], s[a_:b_]) for i, (a_, b_) in enumerate(sl)]
        return lambda: [f() for f in fns]

    # (time per graph entry: one set of three calls)
    us_3v = graph_us([three(w, s, vllm_call) for w, s in ws])
    us_3s = graph_us([three(w, s, lambda x, w_, s_: strix_call(x, w_, s_, _w4_skinny_cfg(1, w_.size(0))))
                      for w, s in ws])
    us_st = graph_us([strix_call(stacked, w, s, _w4_skinny_cfg(3, 8600)) for w, s in ws])
    w, s = ws[0]
    fused = torch.ops.strix.w4a16_skinny_gemm(stacked, w, s, None, 32, _w4_skinny_cfg(3, 8600))
    sep = [torch.ops.strix.w4a16_skinny_gemm(xs[i], w[a_:b_], s[a_:b_], None, 32,
                                             _w4_skinny_cfg(1, b_ - a_)) for i, (a_, b_) in enumerate(sl)]
    same = all(torch.equal(bits(fused[i : i + 1, a_:b_]), bits(sep[i])) for i, (a_, b_) in enumerate(sl))
    print(f" q / k / v from three inputs (8600 rows), stacked = separate strix calls bitwise: "
          f"{'yes' if same else 'NO'}", flush=True)
    row("3 calls, vLLM", us_3v, nbytes)
    row("3 calls, strix", us_3s, nbytes)
    row("1 call on 3 stacked rows, strix", us_st, nbytes)
    old = (QKVR_CALLS * best["qkvr 8600x2304"][0] + QKV_SETS * us_3v
           + WO_CALLS * best["wo 2304x3072"][0])
    new = (QKVR_CALLS * best["qkvr 8600x2304"][1] + QKV_SETS * us_st
           + WO_CALLS * best["wo 2304x3072"][1])
    print(f" per step: {QKVR_CALLS} qkvr + {QKV_SETS} q/k/v sets + {WO_CALLS} wo: "
          f"{old / 1e3:.3f} -> {new / 1e3:.3f} ms", flush=True)
    del ws
    torch.cuda.empty_cache()


for section in a.only.split(","):
    {"w4": bench_w4}[section]()
