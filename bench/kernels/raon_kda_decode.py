# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini RDA recurrence at decode and verify, per layer:
strix::kda_decode_bf16 (v scale folded in, output written in place) against
the fork's path it replaces (rda.kda_decode / kda_verify: `_scale_v` in
place, Kimi's Triton fused_recurrent_kda(_packed_decode), the output copy),
and the floor (the fp32 state read once and written per position, 64 KiB
per head each, at 243 GB/s). Times are CUDA-graph replays, median of
--iters. 40 heads x 128, fp32 state.

    bench/container/run.sh python bench/kernels/raon_kda_decode.py
"""

import argparse

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

FLOOR_GBS = 243.0
H, D = 40, 128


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
    from vllm.models.raon1_mini.amd import rda

    ap = argparse.ArgumentParser()
    ap.add_argument("--decode", default="1,2,4,8", help="requests, one token each")
    ap.add_argument("--verify", default="1x4,1x6,1x8,2x4,4x4,8x4,8x8")
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    dev = "cuda"
    P = H * D
    a_log = torch.rand(H, device=dev) * 2.7
    dt_bias = torch.randn(P, device=dev) * 0.5
    slots = 160
    state = torch.randn(slots, H, D, D, device=dev) * 0.3
    print(f"{'case':>8} {'tokens':>6} {'fork us':>9} {'strix us':>9} {'floor us':>9}")

    def inputs(tokens):
        qkv = torch.nn.functional.silu(torch.randn(tokens, 3 * P, device=dev)).bfloat16()
        g = (torch.randn(1, tokens, H, D, device=dev) * 1.5).bfloat16()
        proj = (torch.randn(tokens, 3 * H, device=dev) * 2).bfloat16()
        beta = proj[:, :H].unsqueeze(0)
        vs = rda.rda_value_scale(proj[:, :H], proj[:, 2 * H :])
        return qkv, g, beta, vs

    for b in (int(v) for v in args.decode.split(",") if v):
        qkv, g, beta, vs = inputs(b)
        idx = torch.arange(1, b + 1, device=dev, dtype=torch.int32)
        out = torch.empty(1, b, H, D, device=dev, dtype=torch.bfloat16)

        def fork():
            rda.kda_decode(qkv, vs, g, beta, a_log, dt_bias, -5.0, state, idx, D, out=out)

        def strix_path():
            torch.ops.strix.kda_decode_bf16(
                out[0], qkv, g[0].reshape(b, -1), beta[0], vs, a_log, dt_bias, state, idx,
                None, None, D**-0.5, -5.0,
            )

        floor = b * H * D * D * 4 * 2 / FLOOR_GBS / 1e3
        print(
            f"{'decode':>8} {b:6d} {_time(fork, args.iters):9.1f} "
            f"{_time(strix_path, args.iters):9.1f} {floor:9.1f}"
        )

    for case in (c for c in args.verify.split(",") if c):
        n, s = (int(v) for v in case.split("x"))
        tokens = n * s
        qkv, g, beta, vs = inputs(tokens)
        idx = torch.arange(1, tokens + 1, device=dev, dtype=torch.int32).view(n, s)
        cu = torch.arange(0, tokens + 1, s, device=dev, dtype=torch.int32)
        acc = torch.ones(n, device=dev, dtype=torch.int32)
        out = torch.empty(1, tokens, H, D, device=dev, dtype=torch.bfloat16)

        def fork():
            rda.kda_verify(
                qkv, vs, g, beta, a_log, dt_bias, -5.0, state, cu, idx, acc, D, out=out
            )

        def strix_path():
            torch.ops.strix.kda_decode_bf16(
                out[0], qkv, g[0].reshape(tokens, -1), beta[0], vs, a_log, dt_bias, state,
                idx, cu, acc, D**-0.5, -5.0,
            )

        floor = n * H * D * D * 4 * (1 + s) / FLOOR_GBS / 1e3
        print(
            f"{case:>8} {tokens:6d} {_time(fork, args.iters):9.1f} "
            f"{_time(strix_path, args.iters):9.1f} {floor:9.1f}"
        )


if __name__ == "__main__":
    main()
