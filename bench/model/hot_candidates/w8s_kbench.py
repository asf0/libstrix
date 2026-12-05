# SPDX-License-Identifier: GPL-3.0-only
"""Kernel bench of strix::w8a16_skinny_gemm on the engine's own dense_w8
copies (the engine's output is unchanged).

At patch time the copies (strix_vllm.dense_w8._BY_WEIGHT) are grouped by
shape (N, K, group). For each shape and row count, one CUDA graph calls the
op once on every copy of that shape in turn (cycling until `min_mb` of weight
bytes, so the weights stream from DRAM as in a decode step rather than from
the memory-side cache), and the median of 5 replays gives us per call and
GB/s against the copy's bytes. `cfgs` (`;`-separated) adds bench configs of
the op (CuCount | cfg << 16: bit 0 wvSplitK, bits 1-2 rows per wave
0/1/2/4 as 0-3, bits 3-5 workgroups per CU unit), and `lib` the same op from
a side library. One `HOTW8S {json}` line per shape and row count; the
results are also checked against config 0 (max abs difference).

    --arm kb=bench/model/hot_candidates/w8s_kbench.py:rows=1;4,cfgs=0;2;4;6
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"rows": None, "cfgs": None, "lib": None, "min_mb": None, "reps": None}
RECAPTURE_ONLY = True


def _graph_us(torch, fn, calls):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        fn()
    times = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000.0 / calls)
    del g
    return sorted(times)[2]


def _ints(v, default):
    return [int(x) for x in str(v if v is not None else default).replace("|", ";").split(";") if x != ""]


def patch(rows=None, cfgs=None, lib=None, min_mb=None, reps=None):
    import torch
    from hot_swap_ext import counted
    from strix_vllm import dense_w8

    if not dense_w8._BY_WEIGHT:
        raise RuntimeError("w8s_kbench: the engine made no int8 copies (STRIX_ENABLE=dense_w8)")
    row_counts = _ints(rows, "1;2;4;8")
    cfg_list = _ints(cfgs, "0")
    floor_bytes = float(min_mb or 256) * 2**20
    ops = [(f"cfg{c}", torch.ops.strix.w8a16_skinny_gemm, c) for c in cfg_list]
    if lib:
        from _hip import load

        meta, packet, _ = load(lib)
        ops.append((Path(lib).stem, packet, 0))
    shapes = defaultdict(list)
    for w_q, w_s, group, cu in dense_w8._BY_WEIGHT.values():
        shapes[(w_s.size(0), w_q.size(1), group)].append((w_q, w_s, cu))
    torch.cuda.synchronize()
    for (n, k, group), copies in sorted(shapes.items(), key=lambda kv: -kv[0][0] * kv[0][1]):
        nbytes = copies[0][0].numel() + copies[0][1].numel() * copies[0][1].element_size()
        calls = max(len(copies), int(-(-floor_bytes // nbytes)))
        seq = [copies[i % len(copies)] for i in range(calls)]
        for r in row_counts:
            x = torch.randn(r, k, device="cuda", dtype=torch.bfloat16)
            rec = {"n": n, "k": k, "group": group, "copies": len(copies), "rows": r,
                   "mb": round(nbytes / 2**20, 2), "calls": calls, "kernels": {}}
            ref = None
            for name, op, cfg in ops:
                def run(op=op, cfg=cfg):
                    for w_q, w_s, cu in seq:
                        op(w_q, x, w_s, None, int(cu) | (cfg << 16), group)

                try:
                    us = _graph_us(torch, run, calls)
                    w_q, w_s, cu = copies[0]
                    out = op(w_q, x, w_s, None, int(cu) | (cfg << 16), group).float()
                    if ref is None:
                        ref = out
                    rec["kernels"][name] = {"us": round(us, 2), "gbs": round(nbytes / us / 1e3, 1),
                                            "maxdiff": float((out - ref).abs().max())}
                except Exception as e:
                    torch.cuda.synchronize()
                    rec["kernels"][name] = {"error": repr(e)[:160]}
            print("HOTW8S " + json.dumps(rec), flush=True)
    torch.cuda.synchronize()

    orig = dense_w8.skinny_ok
    dense_w8.skinny_ok = counted(orig, name="dense_w8.skinny_ok")

    def undo() -> None:
        dense_w8.skinny_ok = orig

    return undo
