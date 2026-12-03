# SPDX-License-Identifier: GPL-3.0-only
# ruff: noqa: B023  (the timed closures run inside their loop iteration)
"""Raon-1-mini's bf16 dense linears at prefill sizes on hipBLASLt: the
default algorithm torch picks against PyTorch TunableOp's tuned one, per shape
and summed per prefill chunk (shapes x the layers that run them).

Shapes (N x K, layers per step): the RDA merged input projection
20688 x 2560 (q | k | v | g | f_a | b | w, 18), f_b 5120 x 128 (18), the
attention output 2560 x 5120 (25), MLA q_a + kv_a 1152 x 2560, q_b 7680 x
576, kv_b 10240 x 512, g 5120 x 2560 (7), the shared expert 2176 x 2560 and
2560 x 1088 (24), the layer-0 MLP 24064 x 2560 and 2560 x 12032 (1).

    bench/container/run.sh python bench/kernels/raon_linears.py --rows 2048,8192
    bench/container/run.sh python bench/kernels/raon_linears.py --rows 2048 --tunable

--tunable tunes every shape with TunableOp first (PYTORCH_TUNABLEOP_*; the
results land in --tunable-file) and prints default and tuned side by side; a
clear gap means a shipped TunableOp file (or a hipBLASLt solution index per
shape) pays. Times are CUDA-graph replays, median of --iters.
"""

import argparse
import os

import torch

PEAK_TFLOPS = 59.4

SHAPES = [
    # name, N, K, layers per step
    ("rda in_proj", 20688, 2560, 18),
    ("rda f_b", 5120, 128, 18),
    ("o_proj", 2560, 5120, 25),
    ("mla q_a+kv_a", 1152, 2560, 7),
    ("mla q_b", 7680, 576, 7),
    ("mla kv_b", 10240, 512, 7),
    ("mla g", 5120, 2560, 7),
    ("shared gate_up", 2176, 2560, 24),
    ("shared down", 2560, 1088, 24),
    ("mlp gate_up", 24064, 2560, 1),
    ("mlp down", 2560, 12032, 1),
]


def _time(fn, iters: int) -> float:
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    times.sort()
    return times[len(times) // 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="2048,8192")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--tunable", action="store_true")
    ap.add_argument("--tunable-file", default="/work/raon_tunableop.csv")
    args = ap.parse_args()
    rows_list = [int(r) for r in args.rows.split(",") if r]
    weights = {
        (n, k): torch.randn(n, k, device="cuda").bfloat16() * 0.02 for _, n, k, _ in SHAPES
    }
    for rows in rows_list:
        print(f"\nbf16 linears, M = {rows}")
        hdr = f"{'shape':<16} {'N':>6} {'K':>6} {'x':>3} {'default us':>11} {'TFLOPS':>7}"
        if args.tunable:
            hdr += f" {'tuned us':>10} {'TFLOPS':>7} {'gain':>6}"
        print(hdr)
        total_d = total_t = 0.0
        for name, n, k, count in SHAPES:
            x = torch.randn(rows, k, device="cuda").bfloat16()
            w = weights[(n, k)]
            out = torch.empty(rows, n, device="cuda", dtype=torch.bfloat16)
            flops = 2 * rows * n * k
            torch.cuda.tunable.enable(False)
            t_d = _time(lambda: torch.matmul(x, w.t(), out=out), args.iters)
            total_d += t_d * count
            line = f"{name:<16} {n:6d} {k:6d} {count:3d} {t_d:11.1f} {flops / t_d / 1e6:7.1f}"
            if args.tunable:
                torch.cuda.tunable.enable(True)
                torch.cuda.tunable.tuning_enable(True)
                torch.cuda.tunable.set_filename(args.tunable_file)
                torch.matmul(x, w.t(), out=out)  # tunes this shape (eager)
                torch.cuda.synchronize()
                torch.cuda.tunable.tuning_enable(False)
                t_t = _time(lambda: torch.matmul(x, w.t(), out=out), args.iters)
                torch.cuda.tunable.enable(False)
                total_t += t_t * count
                line += f" {t_t:10.1f} {flops / t_t / 1e6:7.1f} {t_d / t_t:6.2f}"
            print(line)
        flops_step = sum(2 * rows * n * k * c for _, n, k, c in SHAPES)
        floor = flops_step / (PEAK_TFLOPS * 1e6)
        msg = f"per step: default {total_d / 1e3:.1f} ms"
        if args.tunable:
            msg += f", tuned {total_t / 1e3:.1f} ms"
        print(msg + f", floor {floor / 1e3:.1f} ms at {PEAK_TFLOPS} TFLOPS")
    if args.tunable:
        # TunableOp writes the file at exit; the solutions also print here.
        for row in torch.cuda.tunable.get_results():
            print("  ", row)
        print(f"TunableOp results file: {torch.cuda.tunable.get_filename()} "
              f"(PYTORCH_TUNABLEOP_FILENAME={os.environ.get('PYTORCH_TUNABLEOP_FILENAME', '')})")


if __name__ == "__main__":
    main()
