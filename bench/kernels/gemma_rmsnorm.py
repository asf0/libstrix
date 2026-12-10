# SPDX-License-Identifier: GPL-3.0-only
"""Qwen3.5 RMSNorm: strix gemma_rmsnorm_bf16 against the fork's Triton
gemma_fused_add_rmsnorm / gemma_rmsnorm (models/minimax_m3/amd/ops), under
CUDA graphs, at the served hidden sizes (Qwen3.6-35B-A3B 2048, Qwen3.8-27B
5120) and the row counts of decode (1), speculative verify (8 a request: 8,
32, 64) and prefill (512, 2048).

    bench/container/run.sh python bench/kernels/gemma_rmsnorm.py

Each graph runs `--calls` norms on separate buffers (a decode step runs two
a decoder layer). Per call it
prints the Triton and HIP times, and two floors: the bytes (x, residual and
weight read, out and residual_out written) at the copy bandwidth measured in
the same run, and the launch floor, a graph of as many 1-element fill_
kernels (what one dependent launch costs under a graph here).
"""

import argparse

import torch


def graph_us(fns, iters=50):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fns:
            f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns:
            f()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / iters / len(fns)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calls", type=int, default=128)
    p.add_argument("--rows", default="1,8,32,64,512,2048")
    a = p.parse_args()
    import strix  # noqa: F401
    import importlib

    fork = importlib.import_module("vllm.models.minimax_m3.amd.ops.gemma_rmsnorm")

    n_copy = 512 << 20
    src = torch.empty(n_copy, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    bw = 2 * n_copy / graph_us([lambda: dst.copy_(src)], 20) / 1e3
    one = [torch.zeros(1, device="cuda") for _ in range(a.calls)]
    launch = graph_us([lambda t=t: t.fill_(1.0) for t in one])
    print(f"copy bandwidth {bw:.0f} GB/s; launch floor {launch:.2f} us a kernel", flush=True)
    op = torch.ops.strix.gemma_rmsnorm_bf16
    for n in (2048, 5120):
        for rows in map(int, a.rows.split(",")):
            calls = a.calls if rows <= 64 else max(8, a.calls * 64 // rows)
            xs = [torch.randn(rows, n, device="cuda").bfloat16() for _ in range(calls)]
            rs = [torch.randn(rows, n, device="cuda").bfloat16() * 4 for _ in range(calls)]
            ws = [(torch.randn(n, device="cuda") * 0.2).bfloat16() for _ in range(calls)]
            outs = [torch.empty_like(x) for x in xs]
            res = [torch.empty_like(x) for x in xs]
            for residual in (True, False):
                args = list(zip(xs, rs, ws, outs, res))
                if residual:
                    tri = [lambda a=a: fork.gemma_fused_add_rmsnorm(a[0], a[1], a[2], 1e-6)
                           for a in args]
                    hip = [lambda a=a: op(a[3], a[0], a[2], 1e-6, a[1], a[4]) for a in args]
                    moved = rows * n * 2 * 4 + n * 2
                else:
                    tri = [lambda a=a: fork.gemma_rmsnorm(a[0], a[2], 1e-6) for a in args]
                    hip = [lambda a=a: op(a[3], a[0], a[2], 1e-6) for a in args]
                    moved = rows * n * 2 * 2 + n * 2
                ut, uh = graph_us(tri), graph_us(hip)
                floor = max(moved / bw / 1e3, launch)
                kind = "add+norm" if residual else "norm    "
                print(f"n {n} rows {rows:5d} {kind}: triton {ut:7.2f} us  strix {uh:7.2f} us "
                      f"x{ut / uh:4.2f}  floor {floor:6.2f} us (bytes {moved / bw / 1e3:6.2f}, "
                      f"launch {launch:5.2f})", flush=True)


if __name__ == "__main__":
    main()
