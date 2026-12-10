# SPDX-License-Identifier: GPL-3.0-only
"""The int4 expert prefill pass (moe_w4a8 route) at one model's shapes, timed
under CUDA graphs, piece by piece, against its floors.

One case is one MoE layer at one token count, run as moe_wna16_run's w4a8
route runs it: vLLM's moe_align_block_size at the tile's block_m,
moe_act_quant_i8 of x, the w13 moe_gemm_w4a8 (gate-and-mul fused), the
quantization of its output, the w2 moe_gemm_w4a8 (routing weights). Each piece
is captured R times into one CUDA graph and replayed; times are per call.

    bench/container/run.sh python bench/kernels/moe_w4a8_prefill.py \
        --tokens 2048,8192 --routing random,skew

Default shapes are Qwen4-35B-A3B's (256 experts, top-8, hidden 2048,
intermediate 512, group 128). Synthetic weights (uint4b8 in vLLM's Triton WNA16
layout, bf16 scales), synthetic routing:

  random    top_k distinct experts per token, uniform
  skew      expert popularity ~ lognormal(0, --skew), drawn without replacement
  balanced  exactly tokens * top_k / E rows per expert

Per case: rows per expert (mean, min, max), the padded share at the tile, then
per piece the time, TOPS on the useful rows and on the padded rows, and the
floors (weights read once at --bw GB/s, useful ops at --peak TOPS).

--lib X.so (a side library from bench/model/hot_hip_build.py whose op has
moe_gemm_w4a8's schema) times that kernel beside the built-in one at every
tile and checks its outputs against the built-in's (`eq` = bitwise).
--lib-op NAME with --lib for a library whose op has another name (same schema).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import strix  # noqa: F401  loads torch.ops.strix
import torch

GROUP = 128


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--experts", type=int, default=256)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--inter", type=int, default=512)
    p.add_argument("--tokens", default="2048,8192")
    p.add_argument("--routing", default="random")
    p.add_argument("--skew", type=float, default=0.6)
    p.add_argument("--blocks", default="64x256", help="BMxBN tiles of the built-in kernel")
    p.add_argument("--lib", action="append", default=[], help="side library .so (repeatable)")
    p.add_argument("--lib-blocks", default=None, help="tiles for the libraries (default --blocks)")
    p.add_argument("--pair", action="append", default=[],
                   help="side library of moe_w4a8_pair (whole pass; repeatable)")
    p.add_argument("--pair-bm", type=int, default=64)
    p.add_argument("--pair-bn", default="256", help="w2 block_n values for --pair")
    p.add_argument("--reps", type=int, default=10, help="calls per graph")
    p.add_argument("--replays", type=int, default=7)
    p.add_argument("--bw", type=float, default=220.0, help="GB/s for the weight floor")
    p.add_argument("--peak", type=float, default=59.0, help="iu8 TOPS for the compute floor")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default=None)
    return p.parse_args()


def routing(tokens, e, top_k, mode, skew, gen, dev):
    if mode == "random":
        return torch.rand(tokens, e, device=dev, generator=gen).topk(top_k, dim=1).indices
    if mode == "skew":
        pop = torch.randn(e, device=dev, generator=gen).mul_(skew).exp_()
        return torch.multinomial(pop.expand(tokens, e), top_k, replacement=False, generator=gen)
    if mode == "balanced":
        t = torch.arange(tokens, device=dev)[:, None] * top_k
        ids = (t + torch.arange(top_k, device=dev)[None, :]) % e
        return ids[torch.randperm(tokens, device=dev, generator=gen)]
    raise SystemExit(f"unknown routing {mode}")


def graph_time(fn, reps, replays):
    """Median ms per call of fn, captured reps times in one CUDA graph."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(replays):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / reps)
    del g
    return statistics.median(ts)


def load_lib(path, op_name=None):
    meta = json.loads(Path(path).with_suffix(".so.json").read_text())
    torch.ops.load_library(path)
    ns = getattr(torch.ops, meta["namespace"])
    return getattr(ns, op_name or meta["op"]), Path(path).stem


def main():
    args = parse()
    dev = "cuda"
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    e, top_k, hidden, inter = args.experts, args.topk, args.hidden, args.inter
    n13, k13, n2, k2 = 2 * inter, hidden, hidden, inter
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed)
    w1 = torch.randint(0, 256, (e, n13, k13 // 2), device=dev, dtype=torch.uint8, generator=gen)
    w2 = torch.randint(0, 256, (e, n2, k2 // 2), device=dev, dtype=torch.uint8, generator=gen)
    s1 = (torch.rand(e, n13, k13 // GROUP, device=dev, generator=gen) * 4e-3 + 1e-3).bfloat16()
    s2 = (torch.rand(e, n2, k2 // GROUP, device=dev, generator=gen) * 4e-3 + 1e-3).bfloat16()
    wbytes13 = e * n13 * (k13 // 2 + 2 * k13 // GROUP)
    wbytes2 = e * n2 * (k2 // 2 + 2 * k2 // GROUP)
    ops = torch.ops.strix
    builtin = ops.moe_gemm_w4a8
    libs = [load_lib(p) for p in args.lib]
    pairs = [load_lib(p) for p in args.pair]
    tiles = [tuple(int(v) for v in b.split("x")) for b in args.blocks.split(",")]
    lib_tiles = (
        [tuple(int(v) for v in b.split("x")) for b in args.lib_blocks.split(",")]
        if args.lib_blocks
        else tiles
    )
    results = []
    for tokens in [int(t) for t in args.tokens.split(",")]:
        for mode in args.routing.split(","):
            ids = routing(tokens, e, top_k, mode, args.skew, gen, dev).to(torch.int32)
            slots = tokens * top_k
            counts = torch.bincount(ids.flatten().long(), minlength=e)
            x = torch.randn(tokens, hidden, device=dev, generator=gen).bfloat16()
            tw = torch.rand(tokens, top_k, device=dev, generator=gen)
            twf = tw.flatten().float()
            qa = torch.empty(tokens, hidden, device=dev, dtype=torch.int8)
            sa = torch.empty(tokens, hidden // GROUP, device=dev)
            q2 = torch.empty(slots, inter, device=dev, dtype=torch.int8)
            sq2 = torch.empty(slots, inter // GROUP, device=dev)
            ops.moe_act_quant_i8(x, qa, sa)
            useful13 = 2.0 * slots * n13 * k13
            useful2 = 2.0 * slots * n2 * k2
            print(
                f"\n== tokens {tokens} routing {mode}: rows/expert mean {slots / e:.1f} "
                f"min {int(counts.min())} max {int(counts.max())} "
                f"(floors: w13 {wbytes13 / args.bw / 1e6:.3f} ms bw, "
                f"{useful13 / args.peak / 1e9:.3f} ms ops; w2 {wbytes2 / args.bw / 1e6:.3f} ms bw, "
                f"{useful2 / args.peak / 1e9:.3f} ms ops)"
            )
            t_q1 = graph_time(lambda: ops.moe_act_quant_i8(x, qa, sa), args.reps, args.replays)
            arms = [("builtin", builtin, t) for t in tiles]
            arms += [(name, op, t) for op, name in libs for t in lib_tiles]
            ref_out = {}
            for name, op, (bm, bn) in arms:
                sid, eid, npost = moe_align_block_size(ids, bm, e)
                padded = int(npost.item())
                c2 = torch.empty(slots, inter, device=dev, dtype=torch.bfloat16)
                c3 = torch.empty(slots, hidden, device=dev, dtype=torch.bfloat16)

                def f13():
                    op(c2, qa, sa, w1, s1, sid, eid, npost, None, top_k, bm, bn, True, "silu")

                def fq2():
                    ops.moe_act_quant_i8(c2, q2, sq2)

                def f2():
                    op(c3, q2, sq2, w2, s2, sid, eid, npost, twf, 1, bm, bn, False, "silu")

                f13()
                fq2()
                f2()
                torch.cuda.synchronize()
                key = (bm, bn)
                if name == "builtin":
                    ref_out[key] = (c2.clone(), c3.clone())
                    chk = ""
                else:
                    r = ref_out.get(key)
                    if r is None:
                        chk = " (no built-in at this tile)"
                    else:
                        ok2 = torch.equal(c2, r[0])
                        ok3 = torch.equal(c3, r[1])
                        d2 = (c2.float() - r[0].float()).abs().max().item()
                        d3 = (c3.float() - r[1].float()).abs().max().item()
                        chk = (
                            f" w13 {'eq' if ok2 else f'max|d| {d2:.3g}'}"
                            f" w2 {'eq' if ok3 else f'max|d| {d3:.3g}'}"
                        )
                t13 = graph_time(f13, args.reps, args.replays)
                tq2 = graph_time(fq2, args.reps, args.replays)
                t2 = graph_time(f2, args.reps, args.replays)
                tot = t_q1 + t13 + tq2 + t2
                pad_share = padded / slots
                rec = {
                    "tokens": tokens, "routing": mode, "arm": name, "bm": bm, "bn": bn,
                    "padded_rows": padded, "slots": slots, "ms_q1": t_q1, "ms_w13": t13,
                    "ms_q2": tq2, "ms_w2": t2, "ms_total": tot,
                }
                results.append(rec)
                print(
                    f"  {name:<28} {bm:>3}x{bn:<3} padded {pad_share:.3f}x | "
                    f"q1 {t_q1:.3f}  w13 {t13:.3f} ms ({useful13 / t13 / 1e9:.1f} / "
                    f"{useful13 * pad_share / t13 / 1e9:.1f} TOPS)  q2 {tq2:.3f}  "
                    f"w2 {t2:.3f} ms ({useful2 / t2 / 1e9:.1f} / "
                    f"{useful2 * pad_share / t2 / 1e9:.1f} TOPS) | total {tot:.3f} ms{chk}"
                )
            for op, name in pairs:
                for bn in [int(v) for v in args.pair_bn.split(",")]:
                    bm = args.pair_bm
                    sid, eid, npost = moe_align_block_size(ids, bm, e)
                    c2 = torch.empty(slots, inter, device=dev, dtype=torch.bfloat16)
                    c3 = torch.empty(slots, hidden, device=dev, dtype=torch.bfloat16)

                    def fp():
                        op(c2, c3, x, w1, w2, s1, s2, sid, eid, npost, twf, top_k, bm, bn, "silu")

                    fp()
                    torch.cuda.synchronize()
                    r = ref_out.get((64, 256))
                    chk = ""
                    if r is not None:
                        ok3 = torch.equal(c3, r[1])
                        d3 = (c3.float() - r[1].float()).abs().max().item()
                        chk = f" out {'eq' if ok3 else f'max|d| {d3:.3g}'} vs builtin 64x256"
                    tp = graph_time(fp, args.reps, args.replays)
                    results.append({"tokens": tokens, "routing": mode, "arm": name, "bm": bm,
                                    "bn": bn, "ms_total": tp})
                    print(f"  {name:<28} pair {bm}x{bn} | total {tp:.3f} ms{chk}")
            del ids
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
