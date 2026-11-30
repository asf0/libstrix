# SPDX-License-Identifier: GPL-3.0-only
"""Verify attention on full-attention layers: the measured split table against
`verify_fill` (strix_vllm/attn.py), by depth, against the KV-read floor.

    bench/container/run.sh python bench/kernels/attn_verify_fill.py \\
        --cases 27b,gemma31,gemma26,muse --rows 1,3,4,8,16 \\
        --ctx 8192,32768,131072 --kv bf16,int8 --json /work/profiles/fill.json

Arms, one sequence (--batch for more):

    old    route() with STRIX_DISABLE=attn_verify_fill: VERIFY_SPLITS or
           num_splits(max_seq_len), the default packed tiles, every segment
           used at every depth
    new    route() as served: VERIFY_TABLE's launch where it has one (more
           splits, smaller packed tiles, segments per tile by split_keys),
           the old route elsewhere
    sweep  `new` with any of --splits (fixed segment count), --split-keys,
           --tiles (packed row tiles per block, 0 = default) changed, on any
           full-attention case (listed in VERIFY_TABLE or not); every
           combination is one arm

Both route at --capture-len (max_seq_len of a captured graph: the split count
does not see the depth), and every arm runs as a captured CUDA graph (eager
launches overstate small kernels). Arms that make the same launch (kernel,
splits and op arguments: `new` on a case VERIFY_TABLE leaves on the route) share
one graph and one timing, marked "(old's launch)"; the distinct launches of a
point take turns within every rep, so drift does not favour any of them. One query per sequence is decode (the same
launch in old and new; it is there for its floor ratio).

The cache is one pool in the served layout ([block][slot][head][K | V], int8:
[K | K scale | V | V scale]) with blocks at random. A context whose KV is
under --cold-mib is copied over disjoint blocks and each timed replay walks
every copy (one launch per copy), so the keys come from DRAM and not the 32 MB
Infinity Cache. floor = K and V bytes the launch must read (int8 with its
fp32 scales) at --gbps (243: what the GPU reads at best).

Every arm's output is compared with `old`'s (RMS of the difference over the
RMS of old's output); a difference over --tol is a MISMATCH and the exit
status is 1.

The summary gives per (case, KV, rows) old's and new's ratio to the floor at
each context, the time new saves per decode step at the deepest one (over the
model's full-attention layers), and the best sweep arm: a graph serves every
depth with one setting, so it is the arm whose worst slowdown against the
fastest arm of each context is least.
"""

import argparse
import itertools
import json
import sys
from dataclasses import dataclass

import strix
import torch
from strix_vllm import attn

GIB = 1 << 30
PAGE = 64


@dataclass(frozen=True)
class Case:
    hq: int
    hkv: int
    hd: int
    layers: int  # full-attention layers of the model (for the per-step sum)


# Full-attention layers of the served models (config.json layer_types).
CASES = {
    "27b": Case(24, 4, 256, 16),  # Qwen3.8-27B: 16 of 64 layers
    "35b": Case(16, 2, 256, 10),  # Qwen3.6-35B-A3B: 10 of 40
    "gemma31": Case(32, 4, 512, 10),  # gemma-4-31B: 10 of 60 (global heads)
    "gemma26": Case(16, 2, 512, 5),  # gemma-4-26B-A4B: 5 of 30 (global heads)
    "muse": Case(32, 2, 128, 13),  # Muse-Glimmer-30B: 13 of 52
    "flint": Case(32, 4, 128, 14),  # Flint: 14 of 49 (its sinks are not modelled)
    "lfm": Case(32, 8, 64, 10),  # LFM2.5-24B-A2B: 10 of 40 (the rest conv)
}


def ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def slot_bytes(c: Case, kv: str) -> int:
    """Cache bytes of one token of one layer (int8 carries two fp32 scales)."""
    return 2 * c.hkv * (c.hd + 4 if kv == "int8" else 2 * c.hd)


class Pool:
    """A served-layout cache of `blocks` pages and its K, V (and scale) views."""

    def __init__(self, c: Case, kv: str, blocks: int, gen: torch.Generator):
        int8 = kv == "int8"
        content = 2 * (c.hd + 4) if int8 else 2 * c.hd  # elements per (slot, head)
        slot = c.hkv * content
        stride = PAGE * slot
        if int8:
            raw = torch.empty(blocks * stride, dtype=torch.int8, device="cuda")
            raw.random_(-127, 128, generator=gen)
        else:
            raw = torch.empty(blocks * stride, dtype=torch.bfloat16, device="cuda")
            raw.normal_(generator=gen)
        cache = raw.as_strided((blocks, c.hkv, PAGE, content), (stride, content, slot, 1))
        self.k, self.v = cache.transpose(1, 2).split(content // 2, dim=-1)
        self.ks = self.vs = None
        if int8:
            words = raw.view(torch.float32)
            shape, strides = (blocks, PAGE, c.hkv), (stride // 4, slot // 4, content // 4)
            self.ks = words.as_strided(shape, strides, c.hd // 4)
            self.vs = words.as_strided(shape, strides, (content // 2 + c.hd) // 4)
            # Random bytes times 1/73 have about unit variance.
            self.ks.fill_(1 / 73)
            self.vs.fill_(1 / 73)
        self.raw = raw


@dataclass
class Point:
    case: str
    kv: str
    rows: int
    ctx: int
    batch: int
    copies: int
    floor_us: float


def arm_launch(kernels, c: Case, kv: str, rows: int, batch: int, capture_len: int,
               fill: bool, overrides: dict):  # fmt: skip
    """(kernel, splits, extra op arguments) route() and verify_args() give."""
    saved = {k: getattr(attn, k) for k in overrides}
    try:
        for k, v in overrides.items():
            setattr(attn, k, v)
        ks = kernels._replace(fill=fill and kernels.fill)
        kernel, splits = attn.route(ks, rows, batch, kv, capture_len, -1, c.hkv)
        return kernel, splits, attn.verify_args(ks, kernel, kv, rows, batch, c.hkv, -1)
    finally:
        for k, v in saved.items():
            setattr(attn, k, v)


def runner(c: Case, pool: Pool, tables, q, cu, lens, kernel, splits, extra):
    outs = [torch.empty_like(q) for _ in tables]

    def run():
        for out, table in zip(outs, tables):
            if kernel == "decode":
                strix.attn_decode(
                    out, q, pool.k, pool.v, lens, table, c.hd**-0.5, splits, -1,
                    pool.ks, pool.vs,
                )  # fmt: skip
            else:
                strix.attn_prefill(
                    out, q, pool.k, pool.v, cu, lens, table, c.hd**-0.5, splits, -1,
                    pool.ks, pool.vs, None, **extra,
                )  # fmt: skip

    return run, outs


def capture(run) -> torch.cuda.CUDAGraph:
    """`run` as a CUDA graph, after one eager run and one replay."""
    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    torch.cuda.synchronize()
    return graph


def time_graphs(graphs: list, copies: int, iters: int, reps: int) -> list[tuple[float, float]]:
    """(median, min) per launch of each graph. The graphs take turns within
    every rep, in an order rotated from rep to rep, so drift (clocks, DRAM
    state) lands on all of them alike instead of on whichever runs last."""
    times = [[] for _ in graphs]
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    for r in range(reps):
        for i in range(len(graphs)):
            j = (i + r) % len(graphs)
            a.record()
            for _ in range(iters):
                graphs[j].replay()
            b.record()
            b.synchronize()
            times[j].append(a.elapsed_time(b) * 1e3 / iters / copies)
    out = []
    for t in times:
        t.sort()
        out.append((t[len(t) // 2], t[0]))
    return out


def rel_err(ref: torch.Tensor, got: torch.Tensor) -> float:
    a, b = ref.float(), got.float()
    if not b.isfinite().all():
        return float("inf")
    return float((a - b).square().mean().sqrt() / a.square().mean().sqrt().clamp_min(1e-12))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="27b,gemma31,gemma26,muse")
    ap.add_argument("--rows", default="1,3,4,8,16", help="queries per sequence")
    ap.add_argument("--ctx", default="8192,32768,131072")
    ap.add_argument("--kv", default="bf16,int8")
    ap.add_argument("--batch", default="1", help="sequences")
    ap.add_argument("--capture-len", type=int, default=131072)
    ap.add_argument("--splits", default="", help="sweep: fixed segment counts")
    ap.add_argument("--split-keys", default="", help="sweep: split_keys values")
    ap.add_argument("--tiles", default="", help="sweep: packed row tiles (0 = default)")
    ap.add_argument("--gbps", type=float, default=243.0)
    ap.add_argument("--cold-mib", type=int, default=128)
    ap.add_argument("--max-copies", type=int, default=16)
    ap.add_argument("--max-pool-gib", type=float, default=6.0)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    sweep_axes = []
    if args.splits:
        sweep_axes.append([("VERIFY_FIXED_SPLITS", v) for v in ints(args.splits)])
    if args.split_keys:
        sweep_axes.append([("VERIFY_FILL_SPLIT_KEYS", v) for v in ints(args.split_keys)])
    if args.tiles:
        sweep_axes.append([("VERIFY_FIXED_TILES", v) for v in ints(args.tiles)])
    short = {"VERIFY_FIXED_SPLITS": "s", "VERIFY_FILL_SPLIT_KEYS": "k",
             "VERIFY_FIXED_TILES": "t"}  # fmt: skip
    arms = [("old", False, {}), ("new", True, {})]
    for combo in itertools.product(*sweep_axes) if sweep_axes else ():
        label = " ".join(f"{short[k]}{v}" for k, v in combo)
        arms.append((label, True, dict(combo)))

    print(f"strix {strix.__file__}; floor at {args.gbps:g} GB/s; capture length {args.capture_len}")
    print(
        f"VERIFY_FILL_SPLIT_KEYS {attn.VERIFY_FILL_SPLIT_KEYS}; "
        f"VERIFY_TABLE {attn.VERIFY_TABLE}"
    )
    gen = torch.Generator("cuda").manual_seed(0)
    results, bad = [], 0
    for name in args.cases.split(","):
        c = CASES[name]
        kernels = attn.layer_kernels(c.hd, c.hq // c.hkv, sinks=False, window=False)
        for kv in args.kv.split(","):
            for ctx in ints(args.ctx):
                for batch in ints(args.batch):
                    rows_list = ints(args.rows)
                    seq_len = ctx + max(rows_list)
                    pages = -(-seq_len // PAGE)
                    kv_bytes = batch * ctx * slot_bytes(c, kv)
                    copies = max(1, min(args.max_copies, -(-(args.cold_mib << 20) // kv_bytes)))
                    blocks = 1 + copies * batch * pages
                    if blocks * PAGE * slot_bytes(c, kv) > args.max_pool_gib * GIB:
                        copies = max(1, int(args.max_pool_gib * GIB // (batch * pages * PAGE * slot_bytes(c, kv))))
                        blocks = 1 + copies * batch * pages
                        if blocks * PAGE * slot_bytes(c, kv) > args.max_pool_gib * GIB:
                            print(f"== {name} {kv} ctx {ctx} b{batch}: skipped, pool over --max-pool-gib")
                            continue
                    pool = Pool(c, kv, blocks, gen)
                    perm = (torch.randperm(blocks - 1, generator=gen, device="cuda") + 1).int()
                    tables = list(perm[: copies * batch * pages].view(copies, batch, pages))
                    for rows in rows_list:
                        q = torch.randn(batch * rows, c.hq, c.hd, generator=gen, device="cuda").bfloat16()
                        cu = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * rows
                        lens = torch.full((batch,), ctx + rows, dtype=torch.int32, device="cuda")
                        floor = batch * (ctx + rows) * slot_bytes(c, kv) / (args.gbps * 1e3)
                        print(f"\n== {name} {kv} rows {rows} ctx {ctx} b{batch}: floor {floor:.1f} us, "
                              f"{copies} copies")  # fmt: skip
                        print(f"   {'arm':>18} {'kernel':>7} {'splits':>6} {'extra':>24} {'us':>9} {'min':>9} {'x floor':>8} {'err':>7}")
                        # Arms with the same launch (kernel, splits, extra
                        # arguments) share one graph and one timing: the
                        # same launch cannot differ but by noise.
                        launches, plans = {}, []
                        for label, fill, over in arms:
                            kernel, splits, extra = arm_launch(
                                kernels, c, kv, rows, batch, args.capture_len, fill, over
                            )
                            if kernel not in ("decode", "verify"):
                                print(f"   {label:>18} {kernel:>7}: not a strix launch")
                                continue
                            key = (kernel, splits, tuple(sorted(extra.items())))
                            if key not in launches:
                                try:
                                    run, outs = runner(c, pool, tables, q, cu, lens, kernel, splits, extra)
                                    launches[key] = (capture(run), outs)
                                except RuntimeError as e:
                                    print(f"   {label:>18} failed: {str(e).splitlines()[0][:100]}")
                                    continue
                            plans.append((label, kernel, splits, extra, key))
                        keys_in_order = list(launches)
                        timed = dict(zip(keys_in_order, time_graphs(
                            [launches[k][0] for k in keys_in_order], copies, args.iters, args.reps
                        )))  # fmt: skip
                        ref = launches[plans[0][4]][1][0] if plans else None
                        old_key = next((p[4] for p in plans if p[0] == "old"), None)
                        for label, kernel, splits, extra, key in plans:
                            us, us_min = timed[key]
                            err = rel_err(ref, launches[key][1][0])
                            flag = ""
                            if err > args.tol:
                                flag, bad = " MISMATCH", bad + 1
                            if label != "old" and key == old_key:
                                flag += " (old's launch)"
                            ex = ",".join(f"{k}={v}" for k, v in extra.items()) or "-"
                            print(f"   {label:>18} {kernel:>7} {splits:>6} {ex:>24} {us:9.1f} {us_min:9.1f} "
                                  f"{us / floor:8.2f} {err:7.4f}{flag}")  # fmt: skip
                            results.append({
                                "case": name, "kv": kv, "rows": rows, "ctx": ctx, "batch": batch,
                                "arm": label, "kernel": kernel, "splits": splits, "extra": extra,
                                "us": us, "us_min": us_min, "floor_us": floor, "err": err,
                                "layers": c.layers,
                            })  # fmt: skip
                        del q, launches, timed, ref
                    del pool, tables, perm
                    torch.cuda.empty_cache()

    # Summary: x floor per context, per arm; a graph serves every context with
    # one setting, so a sweep arm is ranked by its slowdown against the best
    # arm of each context, worst over the contexts.
    print("\n== summary: x floor at each context (one graph serves them all)")
    keys = sorted({(r["case"], r["kv"], r["rows"], r["batch"]) for r in results})
    for key in keys:
        rs = [r for r in results if (r["case"], r["kv"], r["rows"], r["batch"]) == key]
        ctxs = sorted({r["ctx"] for r in rs})
        by_arm = {}
        for r in rs:
            by_arm.setdefault(r["arm"], {})[r["ctx"]] = r
        full = {a: v for a, v in by_arm.items() if len(v) == len(ctxs)}
        best_at = {x: min(v[x]["us"] for v in full.values()) for x in ctxs}
        slow = {a: max(v[x]["us"] / best_at[x] for x in ctxs) for a, v in full.items()}

        def ratios(a, full=full, ctxs=ctxs):
            return "/".join(f"{full[a][x]['us'] / full[a][x]['floor_us']:.2f}" for x in ctxs)

        head = f"{key[0]} {key[1]} rows {key[2]} b{key[3]} (ctx {'/'.join(map(str, ctxs))})"
        parts = [f"{a} {ratios(a)}" for a in ("old", "new") if a in full]
        sweep = [a for a in full if a not in ("old", "new")]
        if sweep:
            best = min(sweep, key=slow.get)
            parts.append(f"best sweep [{best}] {ratios(best)} (worst {slow[best]:.3f}x the best)")
        if "old" in full and "new" in full:
            deep = ctxs[-1]
            o, n = full["old"][deep], full["new"][deep]
            parts.append(f"new saves {(o['us'] - n['us']) * o['layers'] / 1e3:+.2f} ms/step at {deep}")
        print(head + ": " + "; ".join(parts))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=1)
    if bad:
        print(f"{bad} MISMATCH")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
