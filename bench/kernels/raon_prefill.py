# SPDX-License-Identifier: GPL-3.0-only
# ruff: noqa: B023  (the timed closures run inside their loop iteration)
"""Raon-1-mini prefill kernels against the strix-vllm fork's Triton kernels
and a floor:

- MLA prefill attention (40 heads, q / k 192, v 128): `strix::mla_prefill_bf16`
  against the fork's Triton MLA prefill backend (`triton_prefill.
  mla_prefill_attention`), for the new tokens of a chunk (causal, --mla
  lengths) and a context chunk (non-causal, --ctx Tq:Tk pairs). Floor: the
  WMMA FLOPs at the bf16 peak (40 CUs x 512 FLOP/clk x 2.9 GHz = 59.4 TFLOPS)
  or the q / k / v / out bytes at 243 GB/s, whichever is larger.
- RDA chunk scan (Kimi Delta Attention, 40 heads x 128, chunk 64):
  `strix::kda_chunk_fwd_k128_v128_c64_bf16` against the fork's
  `chunk_kda_with_fused_gate` (given its chunk indices / offsets, so neither
  side syncs the host), one sequence of --kda tokens with an initial state.
  "lds us" is the same op with the previous scan (STRIX_KDA_SCAN=1). The fork
  scales v first (`_scale_v`, timed in "vs us" with torch's formula); the
  strix rows take the fp32 v scale in the prep kernel. Floor: q / k / v / raw
  gate / beta read, out written, the state read and written, at 243 GB/s.
- Routed experts (128 MXFP8 experts, top-6, w13 2176 x 2560 with the SiTU
  epilogue, w2 2560 x 1088) on the fork's routing and layout for --moe
  tokens: `strix::raon_moe_mxfp8_wmma` (w13 into fp16, w2) against the path
  it replaces (`mxfp8_moe_wmma` twice); "route us" is the fork's torch
  routing + layout (`select_experts`, `expert_layout`). Floor: the larger of
  the routed FLOPs at the fp16 WMMA peak and the touched experts' bytes at
  243 GB/s.

    bench/container/run.sh python bench/kernels/raon_prefill.py
    bench/container/run.sh python bench/kernels/raon_prefill.py --mla 2048,8192 \\
        --ctx 2048:8192,8192:24576 --kda 2048,8192 --moe 2048,8192

--moe-lib (repeatable) times a side library of `raon_moe_mxfp8_wmma` built by
bench/model/hot_hip_build.py (an edited kernel or other -D knobs) in the
same table, one "lib" row per library, and checks its w13 and w2 outputs are
bitwise the built-in op's on every routed row:

    python bench/model/hot_hip_build.py --op raon_moe_mxfp8_wmma -D RAON_MOE_PF=3
    bench/container/run.sh python bench/kernels/raon_prefill.py --mla '' --ctx '' \\
        --kda '' --moe 2048,8192 --moe-lib /work/profiles/hot-ab/hip/<lib>.so

--kda-lib (repeatable) does the same for a side library of
`kda_chunk_fwd_k128_v128_c64_bf16` (one "lib" row per library: o and the
final state bitwise against the built-in op, or their max abs difference;
with --kda-split its time per kernel too):

    python bench/model/hot_hip_build.py --op kda_chunk_fwd_k128_v128_c64_bf16
    bench/container/run.sh python bench/kernels/raon_prefill.py --mla '' --ctx '' \\
        --moe '' --kda 2048,8192 --kda-split --kda-lib /work/profiles/hot-ab/hip/<lib>.so

Times are CUDA-graph replays, median of --iters (eager event timing when a
graph cannot be captured, marked *). A 2k-token prefill chunk runs 7 MLA
layers, 18 RDA layers and 24 MoE layers.
"""

import argparse
import os
from pathlib import Path

import strix
import torch

HEADS = 40
PEAK_TFLOPS = 59.4
FLOOR_GBS = 243.0


def _time(fn, iters: int) -> tuple[float, bool]:
    fn()
    torch.cuda.synchronize()
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        run, graphed = graph.replay, True
    except Exception:  # noqa: BLE001 - a kernel that syncs or allocates outside the pool
        torch.cuda.synchronize()
        run, graphed = fn, False
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    times.sort()
    return times[len(times) // 2], graphed


def _fmt(us: float, graphed: bool) -> str:
    return f"{us:10.1f}" + ("" if graphed else "*")


def bench_mla(cases: list[tuple[int, int, bool]], iters: int) -> None:
    from vllm.v1.attention.backends.mla.prefill import triton_prefill

    stock_fn = triton_prefill.mla_prefill_attention
    print(
        f"\nMLA prefill (H {HEADS}, qk 192, v 128)\n"
        f"{'Tq':>6} {'Tk':>6} {'causal':>6} {'stock us':>11} {'strix us':>11} "
        f"{'floor us':>9} {'x':>6} {'TFLOPS st/sx':>14}"
    )
    scale = 192**-0.5
    for tq, tk, causal in cases:
        q = (torch.randn(tq, HEADS, 192, device="cuda") * 1.5).bfloat16()
        kv = torch.randn(tk, HEADS, 256, device="cuda").bfloat16()
        k = torch.empty(tk, HEADS, 192, device="cuda", dtype=torch.bfloat16)
        k[..., :128] = kv[..., :128]
        k[..., 128:] = torch.randn(tk, 1, 64, device="cuda").bfloat16()
        v = kv[..., 128:]
        cu_q = torch.tensor([0, tq], device="cuda", dtype=torch.int32)
        cu_k = torch.tensor([0, tk], device="cuda", dtype=torch.int32)
        lse = not causal
        t_stock, g1 = _time(
            lambda: stock_fn(q, k, v, cu_q, cu_k, tq, scale, causal, lse), iters
        )
        t_strix, g2 = _time(
            lambda: strix.mla_prefill(q, k, v, cu_q, cu_k, scale, causal, lse), iters
        )
        pairs = tq * (tq + 1) / 2 if causal else tq * tk
        flops = 2 * HEADS * (192 + 128) * pairs
        nbytes = (q.numel() + k.numel() + tk * HEADS * 128 + tq * HEADS * 128) * 2
        floor = max(flops / (PEAK_TFLOPS * 1e6), nbytes / (FLOOR_GBS * 1e3))
        print(
            f"{tq:6d} {tk:6d} {causal!s:>6} {_fmt(t_stock, g1)} {_fmt(t_strix, g2)} "
            f"{floor:9.1f} {t_stock / t_strix:6.2f} "
            f"{flops / t_stock / 1e6:6.1f}/{flops / t_strix / 1e6:5.1f}"
        )


def _kernel_split(fn, iters: int) -> str:
    """Device time per kernel of fn (torch.profiler, mean over iters), e.g.
    the KDA prep / scan split."""
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    rows = []
    for ev in prof.key_averages():
        us = getattr(ev, "device_time_total", None) or getattr(ev, "cuda_time_total", 0)
        if us and ev.count:
            rows.append((us / iters, ev.key))
    rows.sort(reverse=True)
    return "; ".join(f"{name[:60]} {us:.1f} us" for us, name in rows[:6])


KDA_OP = "kda_chunk_fwd_k128_v128_c64_bf16"


def _with_op(name: str, op, fn):
    """fn() with torch.ops.strix.<name> pointing at op (strix.* wrappers look
    the op up at call time), restored afterwards."""
    ns = torch.ops.strix
    builtin = getattr(ns, name)
    setattr(ns, name, op)
    try:
        return fn()
    finally:
        setattr(ns, name, builtin)


def bench_kda(lengths: list[int], iters: int, split: bool = False,
              libs: list[str] | None = None) -> None:
    side = [(Path(lib).name, _side_op(lib)) for lib in libs or []]
    from vllm.models.kimi_k3.amd.ops.third_party.kda import chunk_kda_with_fused_gate
    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )

    print(
        f"\nRDA chunk KDA (H {HEADS}, 128 x 128, chunk 64, fp32 state)\n"
        f"{'tokens':>7} {'stock us':>11} {'strix us':>11} {'lds us':>11} {'vs us':>11} "
        f"{'floor us':>9} {'x':>6} {'vs floor':>8}"
    )
    p = HEADS * 128
    a_log = torch.rand(HEADS, device="cuda") * 1.3 - 0.8
    dt_bias = torch.randn(p, device="cuda") * 3 - 5
    for tokens in lengths:
        conv = torch.nn.functional.silu(torch.randn(tokens, 3 * p, device="cuda")).bfloat16()
        q, k, v = (conv[:, i * p : (i + 1) * p].view(tokens, HEADS, 128) for i in range(3))
        v = v.contiguous()  # the fork scales v into a new tensor first
        raw_g = torch.randn(tokens, HEADS, 128, device="cuda").bfloat16()
        raw_beta = torch.randn(tokens, HEADS + 8, device="cuda").bfloat16()[:, :HEADS]
        init = torch.randn(1, HEADS, 128, 128, device="cuda") * 0.05
        cu = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
        ci = prepare_chunk_indices(cu, 64)
        co = prepare_chunk_offsets(cu, 64)

        def stock():
            return chunk_kda_with_fused_gate(
                q[None], k[None], v[None], raw_g[None], raw_beta[None], a_log, dt_bias,
                initial_state=init, output_final_state=True, lower_bound=-5.0,
                use_qk_l2norm_in_kernel=True, cu_seqlens=cu, chunk_indices=ci,
                chunk_offsets=co,
            )

        def fused():
            return strix.kda_chunk_fwd(
                q, k, v, raw_g, raw_beta, a_log, dt_bias, -5.0, init, cu
            )

        vs = torch.rand(tokens, HEADS, device="cuda") * 2

        def fused_vs():
            return strix.kda_chunk_fwd(
                q, k, v, raw_g, raw_beta, a_log, dt_bias, -5.0, init, cu, v_scale=vs
            )

        def scale_v():
            return (v.float() * vs[..., None]).to(v.dtype)

        t_stock, g1 = _time(stock, iters)
        t_strix, g2 = _time(fused_vs, iters)
        os.environ["STRIX_KDA_SCAN"] = "1"
        try:
            t_lds, g3 = _time(fused_vs, iters)
        finally:
            os.environ.pop("STRIX_KDA_SCAN")
        t_vs, g4 = _time(scale_v, iters)
        nbytes = tokens * p * 2 * 5 + tokens * HEADS * 2 + 2 * init.numel() * 4
        floor = nbytes / (FLOOR_GBS * 1e3)
        print(
            f"{tokens:7d} {_fmt(t_stock, g1)} {_fmt(t_strix, g2)} {_fmt(t_lds, g3)} "
            f"{_fmt(t_vs, g4)} {floor:9.1f} {t_stock / t_strix:6.2f} {t_strix / floor:8.2f}"
        )
        if split:
            print(f"        kernels: {_kernel_split(fused_vs, iters)}")
        if not side:
            continue
        ref_o, ref_f = (x.clone() for x in fused_vs())
        for name, op in side:
            o_l, f_l = _with_op(KDA_OP, op, fused_vs)
            if torch.equal(o_l, ref_o) and torch.equal(f_l, ref_f):
                same = "bitwise"
            else:
                d_o = float((o_l.float() - ref_o.float()).abs().max())
                d_f = float((f_l - ref_f).abs().max())
                same = f"DIFFERS (max abs o {d_o:.3e}, state {d_f:.3e})"
            t_lib, g5 = _with_op(KDA_OP, op, lambda: _time(fused_vs, iters))
            print(
                f"{'lib':>7} {'':11} {_fmt(t_lib, g5)} {'':11} {'':11} {floor:9.1f} "
                f"{t_strix / t_lib:6.2f} {t_lib / floor:8.2f}  {name} {same} (x = built-in / lib)"
            )
            if split:
                print(f"        kernels: {_with_op(KDA_OP, op, lambda: _kernel_split(fused_vs, iters))}")


def _e4m3_bytes(shape, gen) -> torch.Tensor:
    """Random e4m3 bit patterns without the NaN codes (0x7f, 0xff)."""
    b = torch.randint(0, 256, shape, device="cuda", dtype=torch.uint8, generator=gen)
    b[(b & 0x7F) == 0x7F] = 0
    return b.view(torch.float8_e4m3fn)


def _side_op(lib: str):
    """The op of a hot_hip_build.py side library (loaded once)."""
    import json
    from pathlib import Path

    meta = json.loads(Path(lib).with_suffix(".so.json").read_text())
    torch.ops.load_library(lib)
    return getattr(getattr(torch.ops, meta["namespace"]), meta["op"])


def bench_moe(lengths: list[int], iters: int, libs: list[str] | None = None) -> None:
    side = [(Path(lib).name, _side_op(lib)) for lib in libs or []]
    from vllm.models.inkling2.amd.ops.triton_bmm import expert_plan
    from vllm.models.raon1_mini.amd.ops.moe import expert_layout, select_experts

    experts, hidden, inter, topk = 128, 2560, 1088, 6
    gen = torch.Generator(device="cuda").manual_seed(0)
    w13 = _e4m3_bytes((experts, 2 * inter, hidden), gen)
    w2 = _e4m3_bytes((experts, hidden, inter), gen)
    s13 = torch.randint(113, 121, (experts, 2 * inter, hidden // 32), device="cuda",
                        dtype=torch.uint8, generator=gen)
    s2 = torch.randint(113, 121, (experts, hidden, inter // 32), device="cuda",
                       dtype=torch.uint8, generator=gen)
    router = torch.randn(experts, hidden, device="cuda", generator=gen) * 0.02
    bias = torch.randn(experts, device="cuda", generator=gen) * 0.05
    print(
        f"\nRouted experts (E {experts}, top-{topk}, w13 {2 * inter}x{hidden} + SiTU, "
        f"w2 {hidden}x{inter}, MXFP8)\n"
        f"{'tokens':>7} {'tile':>5} {'route us':>11} {'inkling us':>11} {'strix us':>11} "
        f"{'floor us':>9} {'x':>6} {'vs floor':>8}"
    )
    for tokens in lengths:
        x = (torch.randn(tokens, hidden, device="cuda", generator=gen) * 0.3).bfloat16()
        plan = expert_plan(tokens, topk, experts)

        def route():
            top, weights = select_experts(x, router, bias, topk, True, 1.0)
            return expert_layout(top, weights, experts, 0, plan.tile, plan.max_ctas)

        r = route()
        ones = torch.ones(plan.rows, device="cuda")
        a_bf = torch.empty(plan.rows, inter, dtype=torch.bfloat16, device="cuda")
        a_h = torch.empty(plan.rows, inter, dtype=torch.float16, device="cuda")
        down = torch.empty(plan.rows, hidden, dtype=torch.bfloat16, device="cuda")
        args = (r.tiles, plan.max_ctas, plan.tile)

        def inkling():
            torch.ops.strix.mxfp8_moe_wmma(a_bf, x, w13, s13, *args, ones, 4.0, 25.0, r.row_token)
            torch.ops.strix.mxfp8_moe_wmma(down, a_bf, w2, s2, *args)

        def raon():
            torch.ops.strix.raon_moe_mxfp8_wmma(a_h, x, w13, s13, *args, ones, 4.0, 25.0, r.row_token)
            torch.ops.strix.raon_moe_mxfp8_wmma(down, a_h, w2, s2, *args)

        t_route, g0 = _time(route, iters)
        t_ink, g1 = _time(inkling, iters)
        t_raon, g2 = _time(raon, iters)
        flops = 2 * tokens * topk * (2 * inter * hidden + hidden * inter)
        touched = int((torch.bincount(r.tiles[: plan.max_ctas][: int(r.tiles[2 * plan.max_ctas])],
                                      minlength=experts) > 0).sum())
        nbytes = touched * (2 * inter * hidden + hidden * inter) * (1 + 1 / 32)
        floor = max(flops / (PEAK_TFLOPS * 1e6), nbytes / (FLOOR_GBS * 1e3))
        print(
            f"{tokens:7d} {plan.tile:5d} {_fmt(t_route, g0)} {_fmt(t_ink, g1)} {_fmt(t_raon, g2)} "
            f"{floor:9.1f} {t_ink / t_raon:6.2f} {t_raon / floor:8.2f}"
        )
        if not side:
            continue
        rows = r.src2dst.long()
        raon()
        ref_h, ref_d = a_h[rows].clone(), down[rows].clone()
        for name, op in side:
            def lib_run():
                op(a_h, x, w13, s13, *args, ones, 4.0, 25.0, r.row_token)
                op(down, a_h, w2, s2, *args)

            lib_run()
            same = torch.equal(a_h[rows], ref_h) and torch.equal(down[rows], ref_d)
            t_lib, g3 = _time(lib_run, iters)
            print(
                f"{'lib':>7} {'':5} {'':11} {'':11} {_fmt(t_lib, g3)} {floor:9.1f} "
                f"{t_raon / t_lib:6.2f} {t_lib / floor:8.2f}  {name} "
                f"{'bitwise' if same else 'DIFFERS'} (x = built-in / lib)"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mla", default="2048,8192", help="causal new-token lengths")
    ap.add_argument(
        "--ctx", default="2048:8192,2048:32768,8192:8192,8192:24576", help="context chunks Tq:Tk"
    )
    ap.add_argument("--kda", default="2048,8192", help="RDA chunk lengths")
    ap.add_argument("--moe", default="2048,8192", help="routed-expert token counts")
    ap.add_argument("--moe-lib", action="append", default=[],
                    help="raon_moe_mxfp8_wmma side library (hot_hip_build.py) to time too")
    ap.add_argument("--kda-lib", action="append", default=[],
                    help="kda_chunk_fwd_k128_v128_c64_bf16 side library (hot_hip_build.py) to time too")
    ap.add_argument("--kda-split", action="store_true",
                    help="also print the strix KDA op's time per kernel (prep / scan)")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    cases = [(int(t), int(t), True) for t in args.mla.split(",") if t]
    cases += [
        (int(a), int(b), False) for a, b in (c.split(":") for c in args.ctx.split(",") if c)
    ]
    if cases:
        bench_mla(cases, args.iters)
    if args.kda:
        bench_kda([int(t) for t in args.kda.split(",")], args.iters, args.kda_split, args.kda_lib)
    if args.moe:
        bench_moe([int(t) for t in args.moe.split(",")], args.iters, args.moe_lib)


if __name__ == "__main__":
    main()
