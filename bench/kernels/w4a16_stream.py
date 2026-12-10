# SPDX-License-Identifier: GPL-3.0-only
"""W4A16 at 7-64 rows (speculative verify with several requests) on the
Qwen3.8-27B AWQ INT4 (group 128) and gemma-4-31B QAT W4A16 (group 32) shapes:
strix w4a16_stream_gemm (default, no K stagger, and each forced split-K
count) against the ops it replaces (w4a16_skinny_gemm up to 16 rows,
w4a8_wmma_gemm with its int8 activation pass) and the read floor.

    bench/container/run.sh python bench/kernels/w4a16_stream.py
    bench/container/run.sh python bench/kernels/w4a16_stream.py --model 31b --rows 16,32,64
    bench/container/run.sh python bench/kernels/w4a16_stream.py --shapes 5376x21504 --group 32

Times are CUDA-graph replays per call with cold weights: each graph cycles
through enough weight copies (>= 128 MB) that nothing replays out of the 32 MB
infinity cache. The floor is the bytes one call must read (int4 weights, bf16
scales, activations, output) at 243 GB/s. "stream" is the op's own choice
(cfg -1: stagger, pick_split), "nostag" without the stagger, "exch" the
permlanex16 weight exchange instead of duplicate loads (rows > 32 only),
"sp1".."sp4" the split-K count forced (--splits). "route" is what the plugin ran before
the stream op (skinny <= 14 rows, else W4A8), "new" what it runs now
(the kernel torch.ops.strix.linear_w4a16_choose names for the call:
csrc/dispatch/linear_wna16.cpp, the stream op from 8 or 9 rows to 64 where
w4a16_stream_ok takes the shape, else skinny up to 14 rows, else W4A8). The last table weights each shape by its
calls per step and prints the per-step linear time (lm_head excluded) per
row count; "skn/st" is skinny over stream (> 1: stream ahead).
"""

import argparse
import math
from functools import partial

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

FLOOR_GBS = 243.0
# (N, K, calls per step) as vLLM merges the layers.
MODELS = {
    # Qwen3.8-27B: GDN in_proj_qkvz, in_proj_ba, out_proj (48) + o_proj (16),
    # attention qkv_proj (gated q), gate_up_proj, down_proj.
    "27b": (
        128,
        {
            (16384, 5120): 48,
            (96, 5120): 48,
            (5120, 6144): 64,
            (14336, 5120): 16,
            (34816, 5120): 64,
            (5120, 17408): 64,
        },
    ),
    # gemma-4-31B: sliding (50) / full (10, k = v) qkv_proj and o_proj,
    # gate_up_proj, down_proj.
    "31b": (
        32,
        {
            (16384, 5376): 50,
            (18432, 5376): 10,
            (5376, 8192): 50,
            (5376, 16384): 10,
            (43008, 5376): 60,
            (5376, 21504): 60,
        },
    ),
}
DEFAULT_ROWS = "7,8,9,10,11,12,13,14,15,16,24,32,48,64"


def graph_us(calls, reps: int) -> float:
    """Per-call time of `calls` (one per weight copy) replayed in one graph."""

    def run():
        for c in calls:
            c()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    g.replay()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps * 1e3 / len(calls)


def pack_fn():
    try:
        from strix_vllm.linear import pack_skinny_int4
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"needs vLLM in the image (pack_skinny_int4): {e}")
    return pack_skinny_int4


def bench_model(name, group, shapes, rows, args, pack):
    ops = torch.ops.strix
    step = {}  # kernel -> rows -> per-step us
    for (n, k), calls_per_step in shapes.items():
        wbytes = n * k // 2 + n * (k // group) * 2
        copies = min(256, max(2, math.ceil(args.cold_mb * 2**20 / wbytes)))
        sets = []
        for _ in range(copies):
            w_u4 = torch.randint(0, 16, (n, k), dtype=torch.int32, device="cuda")
            s = (torch.rand(n, k // group, device="cuda") * 0.05 + 0.01).bfloat16()
            # W4A8 takes fp32 scales [G, N] (strix::w8a8_scales).
            sets.append((pack(w_u4), s, s.float().t().contiguous()))
        ref_w = (w_u4.float() - 8.0) * s.float().repeat_interleave(group, 1)
        del w_u4
        q0, s0, _ = sets[0]
        stream_ok = bool(ops.w4a16_stream_ok(
            torch.empty(1, k, dtype=torch.bfloat16, device=q0.device), q0, s0, group))
        print(f"\n=== {name} {n}x{k} g{group}  int4 {wbytes / 1e6:.1f} MB, "
              f"{copies} copies, {calls_per_step} calls/step")
        head = ["rows", "floor", "stream", "%floor", "nostag", "exch"]
        head += [f"sp{sp}" for sp in args.split_list]
        head += ["skinny", "w4a8", "route", "new", "new/rt"]
        print(" ".join(f"{h:>8s}" for h in head))
        for m in rows:
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            floor = (wbytes + m * k * 2 + m * n * 2) / (FLOOR_GBS * 1e3)
            t = {}
            if stream_ok:
                q, s16, _ = sets[-1]
                out = torch.ops.strix.w4a16_stream_gemm(x, q, s16, None, group, -1)
                ref = x.float() @ ref_w.t()
                err = ((out.float() - ref).abs().max() / ref.abs().amax()).item()
                assert err < 8e-3, f"stream disagrees with the dequant reference: {err:.2e}"
                cfgs = [("stream", -1), ("nostag", 1)] + ([("exch", 16)] if m > 32 else [])
                cfgs += [(f"sp{sp}", sp << 1) for sp in args.split_list]
                for key, cfg in cfgs:
                    t[key] = graph_us(
                        [partial(torch.ops.strix.w4a16_stream_gemm, x, q, s16, None,
                                 group, cfg) for q, s16, _ in sets], args.reps)
            else:
                for key in ["stream", "nostag"] + [f"sp{sp}" for sp in args.split_list]:
                    t[key] = float("nan")
            if "exch" not in t:
                t["exch"] = t["stream"]
            t["skinny"] = (
                graph_us([partial(torch.ops.strix.w4a16_skinny_gemm, x, q, s16, None,
                                  group, ops.w4_skinny_cfg(m, n))
                          for q, s16, _ in sets], args.reps)
                if m <= 16 else float("nan")
            )
            t["w4a8"] = graph_us(
                [partial(torch.ops.strix.w4a8_wmma_gemm, q, x, s32) for q, _, s32 in sets],
                args.reps)
            t["route"] = t["skinny"] if m <= 14 else t["w4a8"]
            # What strix::linear_w4a16 runs at m rows (the serving op's choice).
            chosen = ops.linear_w4a16_choose(x, q0, s0, None, 40, group)[0]
            t["new"] = {"w4a16_stream_gemm": t["stream"],
                        "w4a16_skinny_gemm": t["skinny"]}.get(chosen, t["w4a8"])
            line = [f"{m:8d}", f"{floor:8.1f}", f"{t['stream']:8.1f}",
                    f"{100 * floor / t['stream']:7.0f}%", f"{t['nostag']:8.1f}",
                    f"{t['exch']:8.1f}"]
            line += [f"{t[f'sp{sp}']:8.1f}" for sp in args.split_list]
            line += [f"{t['skinny']:8.1f}", f"{t['w4a8']:8.1f}", f"{t['route']:8.1f}",
                     f"{t['new']:8.1f}", f"{t['new'] / t['route']:8.2f}"]
            print(" ".join(line))
            t["floor"] = floor
            for kern, us in t.items():
                if not stream_ok and (kern in ("stream", "nostag", "exch")
                                      or kern.startswith("sp")):
                    us = t["route"]  # small N: the step total keeps the route
                step.setdefault(kern, {}).setdefault(m, 0.0)
                step[kern][m] += us * calls_per_step
            del x
        del sets, ref_w
        torch.cuda.empty_cache()
    return step


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="27b,31b", help="27b, 31b or both")
    p.add_argument("--rows", default=DEFAULT_ROWS)
    p.add_argument("--shapes", default="", help="NxK,... instead of a model's set")
    p.add_argument("--group", type=int, default=128, help="group size for --shapes")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--cold-mb", type=int, default=128)
    p.add_argument("--splits", default="1,2,3,4",
                   help="forced split-K counts to time ('' for none)")
    args = p.parse_args()
    args.split_list = [int(v) for v in args.splits.split(",") if v]
    rows = [int(r) for r in args.rows.split(",")]
    pack = pack_fn()
    if args.shapes:
        shapes = {tuple(int(v) for v in s.split("x")): 0 for s in args.shapes.split(",")}
        bench_model("custom", args.group, shapes, rows, args, pack)
        return
    for name in args.model.split(","):
        group, shapes = MODELS[name]
        step = bench_model(name, group, shapes, rows, args, pack)
        print(f"\n=== {name} per step: sum of W4 linear time (us), calls/step "
              "weighted (lm_head excluded)")
        cols = ["floor", "stream", "nostag", "exch"] + [f"sp{sp}" for sp in args.split_list]
        cols += ["skinny", "w4a8", "route", "new"]
        print(" ".join(f"{h:>8s}" for h in ["rows"] + cols + ["new/rt", "skn/st"]))
        for m in rows:
            vals = [step[c][m] for c in cols]
            print(f"{m:8d} " + " ".join(f"{v:8.0f}" for v in vals)
                  + f" {step['new'][m] / step['route'][m]:8.2f}"
                  + f" {step['skinny'][m] / step['stream'][m]:8.2f}")


if __name__ == "__main__":
    main()
