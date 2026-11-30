# SPDX-License-Identifier: GPL-3.0-only
"""W4A16 at 1-16 rows (decode and DFlash verify) on the 27B AWQ INT4 shapes:
strix w4a16_skinny_gemm against what the plugin ran before (vLLM's
wvSplitK_int4_g up to 5 rows, w4a8_wmma_gemm above) and vLLM's skinny kernel
at every row count it takes (<= 8 on gfx1151).

    bench/container/run.sh python bench/kernels/w4a16_skinny.py
    bench/container/run.sh python bench/kernels/w4a16_skinny.py --cfgs 0,1,2,3
    bench/container/run.sh python bench/kernels/w4a16_skinny.py --shapes 16384x5120 --rows 1,4,8,16

Times are CUDA-graph replays per call with cold weights: each graph cycles
through enough weight copies (>= 128 MB) that nothing replays out of the 32 MB
infinity cache. The floor is the bytes one call must read (int4 weights, bf16
scales, activations) at 243 GB/s. The last table weights each shape by its
calls per 27B step (48 GDN, 16 attention, 64 MLP layers) and prints the
per-step linear time per row count for each kernel, and the row count up to
which the skinny op wins (strix_vllm/linear.py W4_SKINNY_MAX_ROWS).
"""

import argparse
import math
from functools import partial

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

FLOOR_GBS = 243.0
GROUP = 128
# (N, K, calls per step) as vLLM merges Qwen3.8-27B: GDN in_proj_qkvz, in_proj_ba,
# out_proj; attention qkv_proj (gated q), o_proj; MLP gate_up_proj, down_proj.
# 10240x5120 is the checkpoint's own in_proj_qkv (the architecture profiler's
# shape), not a served call.
SHAPES = {
    (16384, 5120): 48,
    (96, 5120): 48,
    (5120, 6144): 64,  # GDN out_proj (48) + attention o_proj (16)
    (14336, 5120): 16,
    (34816, 5120): 64,
    (5120, 17408): 64,
    (10240, 5120): 0,
}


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


def vllm_ops():
    try:
        import vllm._custom_ops as ops
        from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import (
            pack_skinny_int4,
        )
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"needs vLLM in the image (pack_skinny_int4): {e}")
    return ops, pack_skinny_int4


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--rows", default=",".join(str(r) for r in range(1, 17)))
    p.add_argument("--shapes", default="", help="NxK,... (default: the 27B set)")
    p.add_argument("--cfgs", default="", help="also time w4a16_skinny_gemm cfgs, e.g. 0,1,2,3")
    p.add_argument("--cold-mb", type=int, default=128)
    args = p.parse_args()
    rows = [int(r) for r in args.rows.split(",")]
    cfgs = [int(c) for c in args.cfgs.split(",") if c]
    shapes = (
        {tuple(int(v) for v in s.split("x")): 0 for s in args.shapes.split(",")}
        if args.shapes
        else SHAPES
    )
    ops, pack = vllm_ops()
    cu = torch.cuda.get_device_properties(0).multi_processor_count

    step = {}  # kernel -> rows -> per-step us
    for (n, k), calls_per_step in shapes.items():
        wbytes = n * k // 2 + n * (k // GROUP) * 2
        copies = min(256, max(2, math.ceil(args.cold_mb * 2**20 / wbytes)))
        sets = []
        for _ in range(copies):
            w_u4 = torch.randint(0, 16, (n, k), dtype=torch.int32, device="cuda")
            s = (torch.rand(n, k // GROUP, device="cuda") * 0.05 + 0.01).bfloat16()
            sets.append((pack(w_u4), s, s.float().t().contiguous()))
        ref_w = (w_u4.float() - 8.0) * s.float().repeat_interleave(GROUP, 1)
        del w_u4
        print(f"\n=== {n}x{k}  int4 {wbytes / 1e6:.1f} MB, {copies} copies, "
              f"{calls_per_step} calls/step")
        head = ["rows", "floor", "skinny", "%floor", "w4a8", "vllm", "old", "new/old"]
        head += [f"cfg{c}" for c in cfgs]
        print(" ".join(f"{h:>8s}" for h in head))
        for m in rows:
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            floor = (wbytes + m * k * 2 + m * n * 2) / (FLOOR_GBS * 1e3)
            out = torch.ops.strix.w4a16_skinny_gemm(x, sets[-1][0], sets[-1][1], None, GROUP, -1)
            ref = x.float() @ ref_w.t()
            err = ((out.float() - ref).abs().max() / ref.abs().amax()).item()
            assert err < 8e-3, f"skinny disagrees with the dequant reference: {err:.2e}"
            t = {
                "skinny": graph_us(
                    [partial(torch.ops.strix.w4a16_skinny_gemm, x, q, s16, None, GROUP, -1)
                     for q, s16, _ in sets], args.reps),
                "w4a8": graph_us(
                    [partial(torch.ops.strix.w4a8_wmma_gemm, q, x, s32) for q, _, s32 in sets],
                    args.reps),
            }
            t["vllm"] = (
                graph_us([partial(ops.wvSplitK_int4_g, q, x, s16, cu, GROUP, None, None)
                          for q, s16, _ in sets], args.reps)
                if m <= 8 else float("nan")
            )
            t["old"] = t["vllm"] if m <= 5 else t["w4a8"]
            line = [f"{m:8d}", f"{floor:8.1f}", f"{t['skinny']:8.1f}",
                    f"{100 * floor / t['skinny']:7.0f}%", f"{t['w4a8']:8.1f}",
                    f"{t['vllm']:8.1f}", f"{t['old']:8.1f}", f"{t['skinny'] / t['old']:8.2f}"]
            for c in cfgs:
                tc = graph_us(
                    [partial(torch.ops.strix.w4a16_skinny_gemm, x, q, s16, None, GROUP, c)
                     for q, s16, _ in sets], args.reps)
                line.append(f"{tc:8.1f}")
            print(" ".join(line))
            for kern, us in t.items():
                step.setdefault(kern, {}).setdefault(m, 0.0)
                step[kern][m] += us * calls_per_step
            del x, out, ref
        del sets, ref_w
        torch.cuda.empty_cache()

    if args.shapes:
        return
    print("\n=== per 27B step: sum of linear time (us), calls/step weighted")
    print(" ".join(f"{h:>8s}" for h in ["rows", "skinny", "w4a8", "vllm", "old"]))
    for m in rows:
        print(f"{m:8d} " + " ".join(f"{step[kk][m]:8.0f}" for kk in ["skinny", "w4a8", "vllm", "old"]))
    wins = [m for m in rows if step["skinny"][m] <= step["w4a8"][m]]
    best = 0
    for m in sorted(rows):
        if m in wins:
            best = m
        else:
            break
    print(f"\nskinny <= w4a8 per step up to {best} rows (W4_SKINNY_MAX_ROWS)")
    slower_vllm = [m for m in rows if m <= 8 and step["skinny"][m] > step["vllm"][m]]
    if slower_vllm:
        print(f"vLLM's wvSplitK_int4_g is faster per step at rows {slower_vllm}")


if __name__ == "__main__":
    main()
