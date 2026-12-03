# SPDX-License-Identifier: GPL-3.0-only
# ruff: noqa: B023  (the timed closures run inside their loop iteration)
"""Raon-1-mini routed experts at decode / verify sizes: the plugin's decode
paths (strix_vllm.raon1_mini_kernels: route, experts, combine) with the HIP
experts (strix::raon_moe_mxfp8_decode, "hip") and with the Triton
per-(token, slot) GEMVs ("triton", <= 16 tokens), against the round-1 path
(the fork's torch routing and layout on the Inkling2 expert kernels) and the
fork's own path, plus the floor (the distinct routed experts' MXFP8 bytes at
243 GB/s). Random MXFP8 weights in the checkpoint's scale range; times are
CUDA-graph replays, median of --iters.

Batches are "requests x tokens per request": a request's tokens are one
random hidden state plus noise (--noise), so they share part of their
experts as one sequence's verify positions do; 8x1 is decode at 8 requests,
1x4 a verify step with 3 draft tokens. "hip us" also lists the HIP experts
alone ("experts us", route and combine excluded).

    bench/container/run.sh python bench/kernels/raon1_moe.py
    bench/container/run.sh python bench/kernels/raon1_moe.py --shapes 1x1,1x4,8x4
"""

import argparse
import os
import types

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

FLOOR_GBS = 243.0
H, I, E, K = 2560, 1088, 128, 6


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
    from strix_vllm import raon1_mini
    from strix_vllm import raon1_mini_kernels as RK
    from vllm.models.inkling2.amd.ops import triton_bmm
    from vllm.models.raon1_mini.amd.moe import Raon1MiniMoE

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--shapes", default="1x1,2x1,4x1,8x1,1x4,1x6,1x8,2x4,4x4,8x4,8x6,8x8,16x4"
    )
    ap.add_argument("--noise", type=float, default=1.0, help="per-token noise vs request state")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--skip-fork", action="store_true", help="skip the fork / round-1 paths")
    args = ap.parse_args()
    dev = "cuda"

    def codes(*shape):
        c = torch.randint(0, 256, shape, device=dev, dtype=torch.uint8)
        return torch.where((c & 0x7F) == 0x7F, c ^ 1, c).view(torch.float8_e4m3fn)

    experts = types.SimpleNamespace(
        num_experts=E,
        topk=K,
        gate_cap=4.0,
        up_cap=25.0,
        nvfp4=False,
        w13_weight=codes(E, 2 * I, H),
        w13_weight_scale=torch.randint(
            113, 121, (E, 2 * I, H // 32), device=dev
        ).byte(),
        w2_weight=codes(E, H, I),
        w2_weight_scale=torch.randint(113, 121, (E, H, I // 32), device=dev).byte(),
    )
    experts.plan = lambda t: triton_bmm.expert_plan(t, K, E)
    router = (torch.randn(E, H, device=dev) * 0.02).bfloat16()
    gate = types.SimpleNamespace(
        weight=router,
        weight_f32=router.float(),
        e_score_correction_bias=torch.zeros(E, device=dev),
        topk=K,
        renormalize=True,
        route_scale=1.0,
    )
    moe = types.SimpleNamespace(experts=experts, gate=gate, shared_experts=None)
    moe.route = types.MethodType(Raon1MiniMoE.route, moe)
    hip = RK.hip_experts_ok(experts)
    print(f"hip experts: {hip}, tb cap {os.environ.get('STRIX_RAON_MOE_TB') or 8}")
    print(
        f"{'shape':>6} {'tokens':>6} {'experts':>7} {'fork us':>9} {'round1 us':>10} "
        f"{'triton us':>10} {'hip us':>9} {'experts us':>10} {'floor us':>9}"
    )
    for shape in args.shapes.split(","):
        requests, per = (int(v) for v in shape.split("x"))
        tokens = requests * per
        base = torch.randn(requests, 1, H, device=dev)
        x = (base + args.noise * torch.randn(requests, per, H, device=dev)).reshape(-1, H)
        x = x.bfloat16().contiguous()
        ids, _ = RK.route_decode(x, router, gate.e_score_correction_bias, K, 1.0)
        distinct = int(ids.unique().numel())
        floor = distinct * (2 * I * H + H * I) * (1 + 1 / 32) / FLOOR_GBS / 1e3

        def fork():
            Raon1MiniMoE.forward_routed(moe, x)

        def round1():
            down, src2dst, w = raon1_mini._routed_layout(moe, x)
            RK.combine(down, src2dst, w.reshape(-1), K, False)

        def triton_path():
            i, w = RK.route_decode(x, router, gate.e_score_correction_bias, K, 1.0)
            act = RK.expert_gemv(
                x, i, experts.w13_weight, experts.w13_weight_scale, K, True, (4.0, 25.0)
            )
            down = RK.expert_gemv(
                act, i, experts.w2_weight, experts.w2_weight_scale, K, False
            )
            RK.combine(down, i, w, K, True)

        tb = RK.expert_tb(tokens)

        def hip_experts():
            act = RK.expert_mxfp8(
                x, ids, experts.w13_weight, experts.w13_weight_scale, K, tb, (4.0, 25.0)
            )
            RK.expert_mxfp8(act, ids, experts.w2_weight, experts.w2_weight_scale, 1, tb)

        def hip_path():
            i, w = RK.route_decode(x, router, gate.e_score_correction_bias, K, 1.0)
            act = RK.expert_mxfp8(
                x, i, experts.w13_weight, experts.w13_weight_scale, K, tb, (4.0, 25.0)
            )
            down = RK.expert_mxfp8(
                act, i, experts.w2_weight, experts.w2_weight_scale, 1, tb
            )
            RK.combine(down, i, w, K, True)

        def t(fn, ok=True):
            return f"{_time(fn, args.iters):.1f}" if ok else "-"

        print(
            f"{shape:>6} {tokens:6d} {distinct:7d} {t(fork, not args.skip_fork):>9} "
            f"{t(round1, not args.skip_fork):>10} {t(triton_path, tokens <= RK.GEMV_MAX_TOKENS):>10} "
            f"{t(hip_path, hip):>9} {t(hip_experts, hip):>10} {floor:9.1f}"
        )


if __name__ == "__main__":
    main()
