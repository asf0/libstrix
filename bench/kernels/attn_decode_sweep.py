# SPDX-License-Identifier: GPL-3.0-only
"""Decode attention (one query per sequence) on full-attention layers: the
served split count against fixed ones, by depth and batch, against the
KV-read floor, every launch as a captured CUDA graph.

    bench/container/run.sh python bench/kernels/attn_decode_sweep.py \\
        --cases gemma31 --kv int8 --batch 1,4 --ctx 2048,32768,131072 \\
        --splits 5,10,20,30,40

Arms: `route` (the split count strix_vllm.attn.route picks at
--capture-len, as a captured decode graph does) and one per --splits value.
The cache, the copies that keep the keys in DRAM and the floor are those of
bench/kernels/attn_verify_fill.py. Every arm's output is compared with the
route arm's (RMS of the difference over the RMS of its output).
"""

import argparse
import os
import sys

import strix
import torch
from strix_vllm import attn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attn_verify_fill import CASES, GIB, PAGE, Pool, capture, ints, rel_err, slot_bytes, time_graphs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="27b,gemma31")
    ap.add_argument("--ctx", default="2048,32768,131072")
    ap.add_argument("--kv", default="bf16,int8")
    ap.add_argument("--batch", default="1,4")
    ap.add_argument("--capture-len", type=int, default=131072)
    ap.add_argument("--splits", default="", help="fixed split counts to time next to the route's")
    ap.add_argument("--gbps", type=float, default=243.0)
    ap.add_argument("--cold-mib", type=int, default=128)
    ap.add_argument("--max-copies", type=int, default=16)
    ap.add_argument("--max-pool-gib", type=float, default=6.0)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()

    print(f"strix {strix.__file__}; floor at {args.gbps:g} GB/s; capture length {args.capture_len}")
    gen = torch.Generator("cuda").manual_seed(0)
    for name in args.cases.split(","):
        c = CASES[name]
        kernels = attn.layer_kernels(c.hd, c.hq // c.hkv, sinks=False, window=False)
        for kv in args.kv.split(","):
            for ctx in ints(args.ctx):
                for batch in ints(args.batch):
                    pages = -(-(ctx + 1) // PAGE)
                    kv_bytes = batch * ctx * slot_bytes(c, kv)
                    copies = max(1, min(args.max_copies, -(-(args.cold_mib << 20) // kv_bytes)))
                    per_copy = batch * pages * PAGE * slot_bytes(c, kv)
                    copies = max(1, min(copies, int(args.max_pool_gib * GIB // per_copy)))
                    blocks = 1 + copies * batch * pages
                    if blocks * PAGE * slot_bytes(c, kv) > args.max_pool_gib * GIB:
                        print(f"== {name} {kv} ctx {ctx} b{batch}: skipped, pool over --max-pool-gib")
                        continue
                    pool = Pool(c, kv, blocks, gen)
                    perm = (torch.randperm(blocks - 1, generator=gen, device="cuda") + 1).int()
                    tables = list(perm[: copies * batch * pages].view(copies, batch, pages))
                    q = torch.randn(batch, c.hq, c.hd, generator=gen, device="cuda").bfloat16()
                    lens = torch.full((batch,), ctx + 1, dtype=torch.int32, device="cuda")
                    floor = batch * (ctx + 1) * slot_bytes(c, kv) / (args.gbps * 1e3)
                    _, rsplits = attn.route(kernels, 1, batch, kv, args.capture_len, -1, c.hkv)
                    arms = [("route", rsplits)] + [(f"s{s}", s) for s in ints(args.splits)]
                    graphs, outs_all = [], []
                    for _, splits in arms:
                        outs = [torch.empty_like(q) for _ in tables]

                        def run(outs=outs, splits=splits):
                            for out, table in zip(outs, tables):
                                strix.attn_decode(out, q, pool.k, pool.v, lens, table, c.hd**-0.5,
                                                  splits, -1, pool.ks, pool.vs)  # fmt: skip

                        graphs.append(capture(run))
                        outs_all.append(outs[0])
                    timed = time_graphs(graphs, copies, args.iters, args.reps)
                    print(f"\n== {name} {kv} ctx {ctx} b{batch}: floor {floor:.1f} us, {copies} copies")
                    for (label, splits), (us, us_min), out in zip(arms, timed, outs_all):
                        err = rel_err(outs_all[0], out)
                        print(f"   {label:>7} splits {splits:3d} {us:9.1f} us  min {us_min:9.1f}  "
                              f"x floor {us / floor:5.2f}  err {err:.4f}")  # fmt: skip
                    del pool, tables, perm, graphs, outs_all
                    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
