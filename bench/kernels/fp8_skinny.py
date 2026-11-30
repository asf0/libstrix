# SPDX-License-Identifier: GPL-3.0-only
"""fp8_skinny_gemm tiles x rows 1-16 on the served FP8 shapes, against the
WMMA tiles the plugin runs above the skinny row limit (fp8_wmma_gemm_raw on
fp16 activations, fp8_wmma_gemm on bf16), so a runner can pick the per-shape
tiles and crossover of strix_vllm/fp8.py SKINNY_TABLE.

    bench/container/run.sh python bench/kernels/fp8_skinny.py
    bench/container/run.sh python bench/kernels/fp8_skinny.py --models muse --rows 1,8
    bench/container/run.sh python bench/kernels/fp8_skinny.py --cfgs -1,1,4 --rows 1-16

Times are CUDA-graph replays per call with cold weights: each graph cycles
through enough weight copies (>= 128 MB) that nothing replays from the 32 MB
infinity cache. The floor is the bytes a call must read (e4m3 weight, the
block-scale table or per-channel scales, activations) at 243 GB/s. Per row
count it prints the auto tile (cfg -1), the best fixed tile and the WMMA
tile; per model, the calls-per-step weighted sums and the row count up to
which the skinny kernel beats the WMMA tile.
"""

import argparse
import math
from functools import partial

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

FLOOR_GBS = 243.0
# model -> (scale mode, fp16 activations allowed (raw path), {(N, K): calls/step}).
# Block-scaled: 128 x 128 fp32 tables; channel: one fp32 scale per row.
MODELS = {
    # Muse-Glimmer-30B-FP8-block: 52 layers, hidden 6656, 32 x 128 q, 2 x 128 kv.
    "muse": ("block", True, {
        (4608, 6656): 52, (6656, 4096): 52, (39936, 6656): 52, (6656, 19968): 52,
    }),
    # Qwen3.8-27B-FP8: 48 GDN (qkvz, out_proj) + 16 attention (gated qkv, o_proj);
    # 17408x5120 is the checkpoint's own up/gate (the profiler's row), not a call.
    "qwen27b": ("block", True, {
        (16384, 5120): 48, (5120, 6144): 64, (14336, 5120): 16,
        (34816, 5120): 64, (5120, 17408): 64, (17408, 5120): 0,
    }),
    # Qwen3.6-35B-A3B-FP8 dense linears (experts run moe_gemm): 30 GDN + 10 attention.
    "qwen36": ("block", True, {(12288, 2048): 30, (2048, 4096): 40, (9216, 2048): 10}),
    # Sage-A1.5 / MiniCPM-V-4.7 FP8 (per channel, Qwen3.6-35B-A3B base).
    "sage": ("channel", True, {(12288, 2048): 30, (2048, 4096): 40, (9216, 2048): 10}),
    # gemma-4-31B FP8-dynamic (per channel, FP16_ACT_UNSAFE): 50 sliding + 10
    # global attention layers (k = v on global), MLP 21504.
    "gemma31b": ("channel", False, {
        (16384, 5376): 50, (5376, 8192): 50, (18432, 5376): 10, (5376, 16384): 10,
        (43008, 5376): 60, (5376, 21504): 60,
    }),
    # gemma-4-26B-A4B FP8-dynamic dense parts (per channel, FP16_ACT_UNSAFE).
    "gemma26b": ("channel", False, {
        (8192, 2816): 30, (2816, 4096): 30, (4224, 2816): 30, (2816, 2112): 30,
    }),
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


def parse_rows(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += range(int(lo), int(hi) + 1)
        elif part:
            out.append(int(part))
    return out


def weights(n: int, k: int, mode: str):
    w = (torch.randn(n, k, device="cuda") * 40).clamp(-448, 448).to(torch.float8_e4m3fn)
    pad = 128 if k % 1024 == 0 else 0  # the plugin's row pad
    buf = torch.empty(n, k + pad, dtype=torch.float8_e4m3fn, device="cuda")
    buf[:, :k] = w
    w = buf[:, :k]
    if mode == "channel":
        return w, torch.rand(n, device="cuda") * 0.02 + 0.005
    return w, torch.rand((n + 127) // 128, k // 128, device="cuda") * 0.02 + 0.005


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--rows", default="1-16")
    p.add_argument("--cfgs", default="-1," + ",".join(str(c) for c in range(1, 13)))
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--cold-mb", type=int, default=128)
    args = p.parse_args()
    rows = parse_rows(args.rows)
    cfgs = [int(c) for c in args.cfgs.split(",")]
    fixed = [c for c in cfgs if c > 0]

    for model in args.models.split(","):
        mode, raw_ok, shapes = MODELS[model]
        step = {}  # kernel -> rows -> per-step us
        print(f"\n##### {model} ({mode} scales, fp16 activations {'allowed' if raw_ok else 'unsafe'})")
        for (n, k), calls_per_step in shapes.items():
            sbytes = n * 4 if mode == "channel" else ((n + 127) // 128) * (k // 128) * 4
            wbytes = n * k + sbytes
            copies = min(256, max(2, math.ceil(args.cold_mb * 2**20 / wbytes)))
            sets = [weights(n, k, mode) for _ in range(copies)]
            print(f"\n=== {n}x{k}  e4m3 {n * k / 1e6:.1f} MB, {copies} copies, {calls_per_step} calls/step")
            head = ["rows", "floor", "auto", "%floor", "best", "cfg", "wmma", "auto/wmma"]
            print(" ".join(f"{h:>8s}" for h in head) + "  " + " ".join(f"c{c:<6d}" for c in fixed))
            for m in rows:
                x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                x16 = x.to(torch.float16)
                floor = (wbytes + m * k * 2 + m * n * 2) / (FLOOR_GBS * 1e3)
                t = {}
                for c in cfgs:
                    t[c] = graph_us(
                        [partial(torch.ops.strix.fp8_skinny_gemm, w, x, bs, None, 40, c)
                         for w, bs in sets], args.reps)
                if raw_ok:
                    t_w = graph_us([partial(torch.ops.strix.fp8_wmma_gemm_raw, w, x16, bs)
                                    for w, bs in sets], args.reps)
                else:
                    t_w = graph_us([partial(torch.ops.strix.fp8_wmma_gemm, w, x, bs)
                                    for w, bs in sets], args.reps)
                best_c = min(fixed, key=lambda c: t[c]) if fixed else -1
                auto = t.get(-1, float("nan"))
                line = [f"{m:8d}", f"{floor:8.1f}", f"{auto:8.1f}", f"{100 * floor / auto:7.0f}%",
                        f"{t.get(best_c, float('nan')):8.1f}", f"{best_c:8d}",
                        f"{t_w:8.1f}", f"{auto / t_w:8.2f}"]
                print(" ".join(line) + "  " + " ".join(f"{t[c]:<7.1f}" for c in fixed))
                for kern, us in (("auto", auto), ("best", t.get(best_c, auto)), ("wmma", t_w)):
                    step.setdefault(kern, {}).setdefault(m, 0.0)
                    step[kern][m] += us * calls_per_step
                del x, x16
            del sets
            torch.cuda.empty_cache()

        print(f"\n=== {model}: per step, sum of linear time (us), calls/step weighted")
        print(" ".join(f"{h:>8s}" for h in ["rows", "auto", "best", "wmma"]))
        for m in rows:
            print(f"{m:8d} " + " ".join(f"{step[kk][m]:8.0f}" for kk in ["auto", "best", "wmma"]))
        cross = 0
        for m in sorted(rows):
            if step["auto"][m] <= step["wmma"][m]:
                cross = m
            else:
                break
        note = "" if raw_ok else " (fp16-unsafe model: the plugin keeps 5)"
        print(f"skinny (auto) <= WMMA per step up to {cross} rows{note}")


if __name__ == "__main__":
    main()
