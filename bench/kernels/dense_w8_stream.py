# SPDX-License-Identifier: GPL-3.0-only
"""dense_w8 at verify rows: strix::w8a16_stream_gemm (int8 copy, 1-64 rows)
against the paths it competes with: the bf16 GEMM dense_w8 falls back to past
the skinny kernel's rows (vLLM's ROCm unquantized GEMM, twice the bytes), the
skinny int8 kernel (<= 8 rows) and the floor (the int8 weight and its scales
at 243 GB/s). Raon-1-mini's dense shapes; times are CUDA-graph replays,
median of --iters. "split" is the split-K count the op picks; --sweep-split
also times every forced count.

A verify step of DFlash 2 with k draft tokens runs every dense linear on
(1 + k) x requests rows: 4 (k 3, 1 request) to 64 (k 7, 8 requests).

    bench/container/run.sh python bench/kernels/dense_w8_stream.py
    bench/container/run.sh python bench/kernels/dense_w8_stream.py --rows 6,9,16 --sweep-split
"""

import argparse

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

FLOOR_GBS = 243.0
# Raon-1-mini bf16 linears (name: N, K, layers per step).
SHAPES = {
    "rda_in_proj": (20688, 2560, 18),
    "rda_f_b": (5120, 128, 18),
    "o_proj": (2560, 5120, 25),
    "mla_g_proj": (5120, 2560, 7),
    "mla_q_a": (576, 2560, 7),
    "mla_q_b": (7680, 576, 7),
    "mla_kv_a": (576, 2560, 7),
    "shared_gate_up": (2176, 2560, 24),
    "shared_down": (2560, 1088, 24),
    "dense_gate_up": (24064, 2560, 1),
    "dense_down": (2560, 12032, 1),
    "lm_head": (259840, 2560, 1),
}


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


def _split(n: int, k: int) -> int:
    """The split-K count the op picks (w8_pick_split)."""
    wgps = torch.cuda.get_device_properties(0).multi_processor_count
    blocks, nst = -(-n // 128), -(-k // 128)
    best, best_fill = 1, -1.0
    for sp in range(1, 5):
        if sp > 1 and nst < 4 * sp:
            break
        work = blocks * sp
        den = -(-work // wgps) * wgps
        if work / den >= 0.9:
            return sp
        if work / den >= best_fill:
            best, best_fill = sp, work / den
    return best


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", default="4,6,8,9,12,16,24,32,40,48,64")
    p.add_argument("--layers", default="", help="comma list of SHAPES keys (default all)")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--sweep-split", action="store_true")
    args = p.parse_args()
    from strix_vllm.dense_w8 import _quantize
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    cu = torch.cuda.get_device_properties(0).multi_processor_count
    torch.manual_seed(0)
    names = [s for s in args.layers.split(",") if s] or list(SHAPES)
    print(
        f"{'layer':15} {'rows':>4} {'stream us':>10} {'split':>5} {'bf16 us':>9} "
        f"{'skinny us':>10} {'floor us':>9} {'x bf16':>7}"
    )
    total = {}
    for name in names:
        n, k, per_step = SHAPES[name]
        w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
        w_q, w_s, group = _quantize(w)
        floor = (n * k + w_s.numel() * 2) / FLOOR_GBS / 1e3
        for m in (int(r) for r in args.rows.split(",")):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            t_s = _time(
                lambda: torch.ops.strix.w8a16_stream_gemm(x, w_q, w_s, None, group, -1),
                args.iters,
            )
            t_b = _time(lambda: rocm_unquantized_gemm_impl(x, w, None), args.iters)
            t_k = (
                _time(
                    lambda: torch.ops.strix.w8a16_skinny_gemm(w_q, x, w_s, None, cu, group),
                    args.iters,
                )
                if m <= 8
                else None
            )
            sk = f"{t_k:10.1f}" if t_k is not None else f"{'-':>10}"
            print(
                f"{name:15} {m:4d} {t_s:10.1f} {_split(n, k):5d} {t_b:9.1f} {sk} "
                f"{floor:9.1f} {t_b / t_s:7.2f}"
            )
            acc = total.setdefault(m, [0.0, 0.0])
            acc[0] += t_s * per_step
            acc[1] += min(t_b, t_k if t_k is not None else t_b) * per_step
            if args.sweep_split:
                for sp in (1, 2, 3, 4):
                    t = _time(
                        lambda: torch.ops.strix.w8a16_stream_gemm(
                            x, w_q, w_s, None, group, sp << 1
                        ),
                        args.iters,
                    )
                    print(f"{'':15} {'':4} {t:10.1f} {sp:5d}  (forced)")
        del w, w_q, w_s
    if len(names) == len(SHAPES):
        print("\nper step (layers x calls), ms: rows, stream, current (min of bf16 / skinny)")
        for m, (s, c) in sorted(total.items()):
            print(f"  {m:3d} {s / 1e3:8.2f} {c / 1e3:8.2f}")


if __name__ == "__main__":
    main()
