# SPDX-License-Identifier: GPL-3.0-only
# ruff: noqa: B023  (the timed closures run inside their loop iteration)
"""Decode-time int8 weight GEMMs against the read floor: strix::w8a16_skinny_gemm
at 1-8 rows and strix::w8a16_stream_gemm past them (9-64), on the shapes the
int8 models serve. Prints us per call, the floor (weight bytes plus scales at
243 GB/s), x floor, and whether a side library's output is bit-identical to
the built-in op's.

    bench/container/run.sh python bench/kernels/w8a16_skinny.py --models raon
    bench/container/run.sh python bench/kernels/w8a16_skinny.py \\
        --lib /work/profiles/hot-ab/hip/w8a16_skinny_gemm_<tag>.so --rows 1,2,4,8
    ... --lib <so> --cfg 0,2,4,6,10,12,14   # side library launch configs

--lib is a side library from bench/model/hot_hip_build.py (--op
w8a16_skinny_gemm); its rows are timed next to the built-in op's and compared
with them bit for bit. --stream-lib does the same for w8a16_stream_gemm.
--cfg passes `CuCount | cfg << 16` to the side library (bench config,
csrc/gemm/w8a16_skinny_plan.h: 1 the wvSplitK kernel, bits 1-2 v2 rows per
wave 0 auto / 1 / 2 / 4 as 0 / 2 / 4 / 6, bits 3-5 workgroups per CU unit as
8 * n, 64 wvSplitK for the calls v2 stages in chunks); --builtin-cfg does it for a built-in op
that has the v2 kernel (never for an older one: it takes CuCount as its grid).

Shapes (N x K, group, calls per step), weights as the plugin stores them
(uint8b128, rows whose K is a multiple of 1 KiB padded by 128 bytes):
  raon      Raon-1-mini dense_w8 copies as served (merged RDA in_proj, merged
            MLA q_a | kv_a | g); raon-report: the per-projection shapes of the
            architecture profile's report
  q27-int8  Qwen3.8-27B INT8 W8A16 linears (group 128; the plugin runs the
            skinny op at <= 5 rows) and its int8 LM head (replace64: group 64)
  flint     Flint dense_w8 copies (attention, layer 0-1 MLP, shared expert,
            router, LM head)
  qfn       Qwen3.8-Flash-Next dense_w8 copies (GDN, QSA, shared expert, LM head)

Times are CUDA-graph replays of one launch per weight copy; weights under
64 MB rotate over copies totalling 4x the 32 MB Infinity Cache, as the
architecture profiler does, so every call reads DRAM.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import strix  # noqa: F401  (registers torch.ops.strix)
import torch

READ_GBPS = 243.0
CACHE_BYTES = 32 << 20
_CLIFF, _PAD = 1024, 128  # strix_vllm.linear._pack_w8_rows

# model -> [(name, N, K, group (-1: dense_w8's rule), calls per step)]
SHAPES: dict[str, list[tuple[str, int, int, int, int]]] = {
    "raon": [
        ("rda_in_proj", 20688, 2560, -1, 18),
        ("rda_f_b", 5120, 128, -1, 18),
        ("o_proj", 2560, 5120, -1, 25),
        ("mla_qkv_a_g", 6272, 2560, -1, 7),
        ("mla_q_b", 7680, 576, -1, 7),
        ("mla_kv_b", 10240, 512, -1, 7),
        ("shared_gate_up", 2176, 2560, -1, 24),
        ("shared_down", 2560, 1088, -1, 24),
        ("dense_gate_up", 24064, 2560, -1, 1),
        ("dense_down", 2560, 12032, -1, 1),
        ("lm_head", 259840, 2560, -1, 1),
    ],
    "raon-report": [
        ("q|k|v|g_proj", 5120, 2560, -1, 79),
        ("q_a|kv_a_proj", 576, 2560, -1, 14),
        ("shared_gate|up", 1088, 2560, -1, 48),
        ("shared_down", 2560, 1088, -1, 24),
        ("mlp_gate|up", 12032, 2560, -1, 2),
    ],
    "q27-int8": [
        ("gdn_in_proj_qkvz", 16384, 5120, 128, 48),
        ("gdn_out_proj", 5120, 6144, 128, 48),
        ("attn_qkv", 14336, 5120, 128, 16),
        ("attn_o_proj", 5120, 6144, 128, 16),
        ("mlp_gate_up", 34816, 5120, 128, 64),
        ("mlp_down", 5120, 17408, 128, 64),
        ("lm_head_g64", 248320, 5120, 64, 1),
    ],
    "flint": [
        ("attn_qkv", 5120, 2048, -1, 49),
        ("attn_o_proj", 2048, 4096, -1, 49),
        ("mlp_gate_up", 12288, 2048, -1, 2),
        ("mlp_down", 2048, 6144, -1, 2),
        ("shared_gate_up", 2048, 2048, -1, 47),
        ("shared_down", 2048, 1024, -1, 47),
        ("router", 256, 2048, -1, 47),
        ("lm_head", 150144, 2048, -1, 1),
    ],
    "qfn": [
        ("gdn_in_proj_qkvz", 16384, 2560, -1, 36),
        ("gdn_out_proj", 2560, 6144, -1, 36),
        ("qsa_qkv", 13312, 2560, -1, 12),
        ("qsa_o_proj", 2560, 6144, -1, 12),
        ("shared_gate_up", 1280, 2560, -1, 48),
        ("shared_down", 2560, 640, -1, 48),
        ("lm_head", 248320, 2560, -1, 1),
    ],
}


def load_side(lib: str):
    """The op packet of a hot_hip_build.py side library."""
    p = Path(lib).resolve()
    meta = json.loads(p.with_suffix(".so.json").read_text())
    torch.ops.load_library(str(p))
    return getattr(getattr(torch.ops, meta["namespace"]), meta["op"]), meta


def make_weights(n: int, k: int, group: int, copies: int, gen: torch.Generator):
    """`copies` (w_q, w_s) pairs: uint8b128 rows padded like _pack_w8_rows,
    bf16 scales [N, K / group] or [N]."""
    out = []
    for _ in range(copies):
        stride = k + _PAD if k % _CLIFF == 0 else k
        buf = torch.randint(0, 256, (n, stride), dtype=torch.uint8, device="cuda", generator=gen)
        w_q = buf[:, :k]
        shape = (n, k // group) if group else (n,)
        w_s = (torch.rand(shape, device="cuda", generator=gen) * 2e-3 + 1e-4).to(torch.bfloat16)
        out.append((w_q, w_s))
    return out


def copies_for(nbytes: int, limit: int = 64) -> int:
    if nbytes >= 2 * CACHE_BYTES:
        return 1
    return max(2, min(limit, -(-4 * CACHE_BYTES // max(nbytes, 1))))


def graph_us(launches, reps: int) -> float:
    """us per launch: a graph of all `launches` (one per weight copy),
    replayed `reps` times."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in launches:
            f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in launches:
            f()
    g.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    us = a.elapsed_time(b) / reps * 1e3 / len(launches)
    del g
    return us


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", default="raon,q27-int8,flint,qfn",
                    help=f"comma list of {', '.join(SHAPES)}")
    ap.add_argument("--layers", default="", help="comma list of shape names (default all)")
    ap.add_argument("--rows", default="1,2,4,8,16,32,64")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--lib", help="side library of w8a16_skinny_gemm (hot_hip_build.py)")
    ap.add_argument("--stream-lib", help="side library of w8a16_stream_gemm")
    ap.add_argument("--cfg", default="0", help="comma list of side-library configs (CuCount >> 16)")
    ap.add_argument("--builtin-cfg", default="0",
                    help="configs for the built-in skinny op; only for a build with the v2 kernel")
    ap.add_argument("--json", help="write every row here")
    a = ap.parse_args()

    cu = torch.cuda.get_device_properties(0).multi_processor_count
    rows_list = [int(r) for r in a.rows.split(",") if r]
    cfgs = [int(c) for c in a.cfg.split(",") if c]
    bcfgs = [int(c) for c in a.builtin_cfg.split(",") if c]
    side = load_side(a.lib)[0] if a.lib else None
    side_st = load_side(a.stream_lib)[0] if a.stream_lib else None
    layers = {s for s in a.layers.split(",") if s}
    builtin = torch.ops.strix.w8a16_skinny_gemm
    builtin_st = torch.ops.strix.w8a16_stream_gemm
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    records = []

    print(f"CuCount {cu}; floor = (weight + scale bytes) / {READ_GBPS:.0f} GB/s; "
          "'same' = side library bit-identical to the built-in op")
    hdr = (f"{'model':11} {'layer':18} {'N':>6} {'K':>6} {'g':>3} {'rows':>4} {'op':8} "
           f"{'cfg':>4} {'us':>9} {'floor':>8} {'x floor':>7} {'vs base':>7} {'same':>5}")
    for model in [m for m in a.models.split(",") if m]:
        totals: dict[tuple[int, str], float] = {}
        print(f"\n{model}\n{hdr}")
        for name, n, k, group, per_step in SHAPES[model]:
            if layers and name not in layers:
                continue
            if group < 0:  # strix_vllm.dense_w8._quantize
                group = 128 if k % 128 == 0 else 0
            nbytes = n * k + (n * (k // group) if group else n) * 2
            floor = nbytes / (READ_GBPS * 1e3)
            ws = make_weights(n, k, group, copies_for(nbytes), gen)
            for m in rows_list:
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
                arms = []  # (op label, cfg, launch(w_q, w_s), is side)
                if m <= 8:
                    for c in bcfgs:
                        arms.append(("skinny", c, lambda q, s, c=c: builtin(
                            q, x, s, None, cu | (c << 16), group), False))
                    if side is not None:
                        for c in cfgs:
                            arms.append(("side", c, lambda q, s, c=c: side(
                                q, x, s, None, cu | (c << 16), group), True))
                elif m <= 64 and (group == 128 or (group == 0 and k % 64 == 0)):
                    arms.append(("stream", 0, lambda q, s: builtin_st(x, q, s, None, group, -1), False))
                    if side_st is not None:
                        arms.append(("side-st", 0, lambda q, s: side_st(x, q, s, None, group, -1), True))
                if not arms:
                    continue
                totals[(m, "floor")] = totals.get((m, "floor"), 0.0) + floor * per_step
                q0, s0 = ws[0]
                ref = arms[0][2](q0, s0)
                base_us = None
                for label, c, fn, is_side in arms:
                    same = "-"
                    if is_side:
                        same = "yes" if torch.equal(fn(q0, s0), ref) else "NO"
                    us = graph_us([lambda q=q, s=s: fn(q, s) for q, s in ws], a.reps)
                    if base_us is None:
                        base_us = us
                    print(f"{model:11} {name:18} {n:6d} {k:6d} {group:3d} {m:4d} {label:8} "
                          f"{c:4d} {us:9.1f} {floor:8.1f} {us / floor:7.2f} "
                          f"{base_us / us:7.2f} {same:>5}")
                    key = (m, f"{label}:{c}")
                    totals[key] = totals.get(key, 0.0) + us * per_step
                    records.append({"model": model, "layer": name, "n": n, "k": k,
                                    "group": group, "rows": m, "op": label, "cfg": c,
                                    "us": us, "floor_us": floor, "same": same})
            del ws
            torch.cuda.empty_cache()
        if not layers:
            print(f"\n{model}: per step (us x calls per step), ms")
            for m in rows_list:
                parts = [(lab, v) for (r, lab), v in totals.items() if r == m]
                if parts:
                    print(f"  rows {m:2d}: " + ", ".join(f"{lab} {v / 1e3:.3f}" for lab, v in parts))
    if a.json:
        Path(a.json).write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
