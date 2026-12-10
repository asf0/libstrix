# SPDX-License-Identifier: GPL-3.0-only
"""Attention batches between verify and prefill (17-63 queries per sequence):
strix.attn_prefill unsplit and split-KV against the served Triton launch, to
pick STRIX_ATTN_MID's default (strix_vllm/attn.py; off = Triton today).

    bench/container/run.sh python bench/kernels/attn_mid.py
    bench/container/run.sh python bench/kernels/attn_mid.py --cases 27b,gemma31-full \\
        --queries 17,40,63 --ctx 2048,8192,32768 --decodes 0,7 --json /work/profiles/mid.json

The harness is bench/kernels/attn_verify.py's (its served page layout, pool,
cold-cache layer rotation, CUDA-graph replays, interleaved reps, error check
against Triton and summary); this script only sets the points:

- every case's queries replaced by --queries (the band);
- --decodes N: one band sequence and N one-query sequences after it (the
  mixed batch of chunked prefill: one short chunk next to decodes), each at
  the same context; such points print as batch N + 1 (--batch is not used);
- the strix arms: every --splits count plus the two launches STRIX_ATTN_MID
  routes, "prefill" (unsplit, splits 1) and "split" (verify_splits' count at
  the 131072-key capture length).

The Triton arm is the launch TritonAttentionImpl.forward makes: with more
than 8 queries per sequence its launcher picks the 2D kernel. The summary per
(case, KV dtype, queries, batch) gives the speedup at each context of the
best-worst-case split, the best geometric-mean split and the routed ones.
Read "routed" rows: a mode is worth defaulting on where it is no slower than
Triton at any point.
"""

import argparse
import dataclasses
import sys
from pathlib import Path

import attn_verify as av
import torch
from strix_vllm import attn

DEFAULT_CASES = "27b,35b,gemma31-full,gemma26-full,gemma26-sliding,flint-full,flint-sliding,muse-full,muse-sliding,lfm"


def routed_band(case, kv, q, batch):
    """The launches each STRIX_ATTN_MID mode routes this batch to."""
    layer = attn.layer_kernels(case.hd, case.hq // case.hkv, case.sinks, case.window >= 0)
    keys = attn.visible_keys(av.CAPTURE_LEN, case.window, q)
    out = {}
    for mode in ("prefill", "split"):
        saved = attn.MID_MODE
        attn.MID_MODE = mode
        try:
            got = attn.mid_route(layer, kv, keys, batch * case.hkv, av.CAPTURE_LEN)
        finally:
            attn.MID_MODE = saved
        if got is not None:
            out[mode] = got[1]
    return out


DECODES = 0


class MixedPoint(av.Point):
    """attn_verify.Point; with DECODES, its `batch` sequences are one of q
    queries and batch - 1 of one query (the harness sizes the pool and the
    tables for `batch` sequences)."""

    def __init__(self, case, kv, page, pool, q, ctx, batch, layers, seed, sinks):
        super().__init__(case, kv, page, pool, q, ctx, batch, layers, seed, sinks)
        if not DECODES:
            return
        assert batch == 1 + DECODES
        gen = torch.Generator("cuda").manual_seed(seed + 1)
        self.queries = torch.randn(
            q + DECODES, case.hq, case.hd, generator=gen, device="cuda"
        ).bfloat16()
        lens = [0, q, *range(q + 1, q + DECODES + 1)]
        self.cu = torch.tensor(lens, dtype=torch.int32, device="cuda")

    def strix(self, splits: int):
        """(run, outputs) of the attn_prefill call forward() makes for a band
        batch: no verify_args (those are for routed verify launches)."""
        outs = self.outputs()

        def run():
            for out, table in zip(outs, self.tables):
                av.strix.attn_prefill(
                    out, self.queries, self.k, self.v, self.cu, self.lens, table,
                    self.scale, splits, self.case.window, self.ks, self.vs, self.sinks,
                )  # fmt: skip

        return run, outs


def main() -> None:
    global DECODES
    p = argparse.ArgumentParser()
    p.add_argument("--cases", default=DEFAULT_CASES)
    p.add_argument("--queries", type=av.ints, default=[17, 24, 32, 40, 48, 63])
    p.add_argument("--ctx", type=av.ints, default=[2048, 8192, 32768])
    p.add_argument("--batch", type=av.ints, default=[1, 4])
    p.add_argument("--decodes", type=av.ints, default=[0, 7],
                   help="one-query sequences next to one band sequence (0: --batch "
                   "band sequences)")
    p.add_argument("--kv", default="int8")
    p.add_argument("--splits", type=av.ints, default=[1, 3, 5, 7, 10, 15, 20, 30, 40])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--sample-ms", type=float, default=20)
    p.add_argument("--no-sinks", action="store_true")
    p.add_argument("--allow-skips", action="store_true")
    p.add_argument("--page", type=int)
    p.add_argument("--view-gib", type=float)
    p.add_argument("--max-pool-gib", type=float, default=8.2)
    p.add_argument("--tol", type=float, default=0.02)
    p.add_argument("--json")
    args = p.parse_args()
    args.prefill_len = 0
    unknown = set(args.cases.split(",")) - set(av.CASES)
    if unknown:
        p.error(f"cases: {', '.join(av.CASES)}")
    if any(not attn.VERIFY_MAX_QUERY < q < attn.PREFILL_MIN_QUERY for q in args.queries):
        p.error(f"queries in {attn.VERIFY_MAX_QUERY + 1}..{attn.PREFILL_MIN_QUERY - 1}")
    if not av.strix.is_supported_device():
        p.error("needs gfx1151")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)

    av.routed_splits = routed_band
    av.Point = MixedPoint
    for name in args.cases.split(","):
        av.CASES[name] = dataclasses.replace(av.CASES[name], queries=tuple(args.queries))
    args.queries = None  # every case query is a band query now

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 2 * args.max_pool_gib * av.GIB / total))
    spy = av.tua.kernel_unified_attention = av.LaunchSpy(av.tua.kernel_unified_attention)
    runs = []
    for decodes in args.decodes:
        DECODES = decodes
        run = {"build": av.build_info(), "args": vars(args), "decodes": decodes,
               "points": [], "skipped": [], "summary": []}
        batches = args.batch
        if decodes:
            args.batch = [1 + decodes]
        for name in args.cases.split(","):
            for kv in args.kv.split(","):
                av.run_case(name, kv, args, spy, run)
        args.batch = batches
        print(f"\n######## {'band sequences alone' if not decodes else f'one band sequence + {decodes} decodes'}")
        av.print_summary(run)
        runs.append(run)
    if args.json:
        import json

        Path(args.json).write_text(json.dumps(runs, indent=1))
    rows = [r for run in runs for pt in run["points"] for r in pt["rows"]]
    if not all(r["ok"] for r in rows):
        print("\nMISMATCH: at least one strix arm disagrees with Triton")
        sys.exit(1)
    if any(run["skipped"] for run in runs) and not args.allow_skips:
        print("\nSKIPPED arms or points (--allow-skips accepts them)")
        sys.exit(3)


if __name__ == "__main__":
    main()
