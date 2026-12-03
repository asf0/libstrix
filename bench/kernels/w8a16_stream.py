# SPDX-License-Identifier: GPL-3.0-only
# ruff: noqa: B023  (the timed closures run inside their loop iteration)
"""strix::w8a16_stream_gemm at 9-64 rows (batched decode from 9 sequences,
speculative verify from 4 requests) on the shapes the int8 copies serve,
against the read floor and, optionally, the paths those rows take today
where the stream op is not on: the bf16 GEMM dense_w8 falls back to
(--bf16) and the W8A8 WMMA op of the W8A16 checkpoint linears (--w8a8).

Prints us per call, the floor (weight bytes plus scales at 243 GB/s), x floor,
the speed against the first arm, and whether each side-library arm's output
is bit-identical to the built-in op's; then per-step totals (us x calls per
step) per row count and arm.

    bench/container/run.sh python bench/kernels/w8a16_stream.py
    bench/container/run.sh python bench/kernels/w8a16_stream.py \\
        --lib /work/profiles/hot-ab/hip/w8a16_stream_gemm_<tag>.so --cfg -1,16
    ... --models raon,raon-draft --rows 16 --lib a.so --lib b.so   # knob builds

Arms per shape and row count: "base" = the built-in op (cfg -1); then for
each --lib and each --cfg value one "lib<i>:<cfg>" arm (cfg -1 the library's
default plan, 16 its v1 kernel, 32 its v2 kernel, plus bits 1-3 to force the
split-K count; csrc/gemm/w8a16_stream_plan.h). The built-in op of an image
without v2 reads only bits 1-3. Bit identity is checked against "base" at
the same split-K count (cfg bits 1-3 passed to it too).

Model sets (N x K, calls per step, as served at 9-64 rows):
  raon        Raon-1-mini dense_w8 copies (merged RDA in_proj, merged MLA
              q_a | kv_a | g, LM head): dense_w8_verify serves these today
  raon-draft  its DFlash 2 draft's dense_w8 copies (5 layers, fc 51,200 -> 2,560)
  flint, qfn  dense_w8 copies (dense_w8_verify off: bf16 GEMM at 9-64 rows)
  q27-int8    Qwen3.8-27B INT8 W8A16 linears, group 128 (the W8A8 WMMA op at
              6-64 rows), uint8b128 as the checkpoint stores them
  inkling     Inkling 2 Mini dense_w8 copies (qkvr 8,600 x 2,304, its q side and
              k / v row slices, wo_ud, the fp32 head) and its DFlash 2 draft
Weights under 64 MB rotate over copies totalling 4x the 32 MB Infinity Cache
(bench/kernels/w8a16_skinny.py), so every call reads DRAM.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strix  # noqa: F401  (registers torch.ops.strix)
import torch
import w8a16_skinny as sk

# model -> [(name, N, K, calls per step)]; group: 128 when K % 128 == 0, else
# per channel (dense_w8._quantize; the W8A16 checkpoints are group 128).
SHAPES: dict[str, list[tuple[str, int, int, int]]] = {
    "raon": [(name, n, k, c) for name, n, k, _g, c in sk.SHAPES["raon"]],
    "raon-draft": [
        ("qkv", 3840, 2560, 5),
        ("o_proj", 2560, 2560, 5),
        ("gate_up", 16384, 2560, 5),
        ("down", 2560, 8192, 5),
        ("conv_kernel_proj", 640, 2560, 5),
        ("selector_proj", 256, 2560, 1),
        ("fc", 2560, 51200, 1),
    ],
    "flint": [(name, n, k, c) for name, n, k, _g, c in sk.SHAPES["flint"]],
    "qfn": [(name, n, k, c) for name, n, k, _g, c in sk.SHAPES["qfn"]],
    "q27-int8": [(name, n, k, c) for name, n, k, _g, c in sk.SHAPES["q27-int8"]
                 if not name.startswith("lm_head")],
    "inkling": [
        ("qkvr", 8600, 2304, 24),
        ("q_side", 6552, 2304, 24),
        ("k_or_v", 1024, 2304, 48),
        ("wo_ud", 2304, 3072, 24),
        ("lm_head", 201024, 2304, 1),
        ("draft_qkv", 6144, 2304, 5),
        ("draft_o", 2304, 4096, 5),
        ("draft_gate_up", 13824, 2304, 5),
        ("draft_down", 2304, 6912, 5),
    ],
}


def _group(k: int) -> int:
    return 128 if k % 128 == 0 else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", default="raon,raon-draft,flint,qfn,q27-int8",
                    help=f"comma list of {', '.join(SHAPES)}")
    ap.add_argument("--layers", default="", help="comma list of shape names (default all)")
    ap.add_argument("--rows", default="9,12,16,24,32,48,64")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--lib", action="append", default=[],
                    help="side library of w8a16_stream_gemm (repeatable)")
    ap.add_argument("--cfg", default="-1", help="comma list of cfg values for each --lib")
    ap.add_argument("--base-cfg", type=int, default=-1,
                    help="cfg of the built-in op (an image with v2: 16 = its v1)")
    ap.add_argument("--bf16", action="store_true",
                    help="also time the bf16 GEMM on the dequantized weight")
    ap.add_argument("--w8a8", action="store_true",
                    help="also time strix::w8a8_wmma_gemm (group-128 shapes)")
    ap.add_argument("--json", help="write every row here")
    a = ap.parse_args()

    rows_list = [int(r) for r in a.rows.split(",") if r]
    cfgs = [int(c) for c in a.cfg.split(",") if c]
    sides = [(i, sk.load_side(lib)[0]) for i, lib in enumerate(a.lib)]
    layers = {s for s in a.layers.split(",") if s}
    builtin = torch.ops.strix.w8a16_stream_gemm
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    records = []
    if a.bf16:
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    print(f"floor = (weight + scale bytes) / {sk.READ_GBPS:.0f} GB/s; 'same' = bit-identical "
          f"to base (built-in, cfg {a.base_cfg}) at the same split-K")
    hdr = (f"{'model':10} {'layer':16} {'N':>6} {'K':>6} {'g':>3} {'rows':>4} "
           f"{'arm':12} {'us':>9} {'floor':>8} {'x floor':>7} {'vs base':>7} {'same':>5}")
    for model in [m for m in a.models.split(",") if m]:
        totals: dict[tuple[int, str], float] = {}
        print(f"\n{model}\n{hdr}")
        for name, n, k, per_step in SHAPES[model]:
            if layers and name not in layers:
                continue
            group = _group(k)
            if group == 0 and k % 64:
                continue
            nbytes = n * k + (n * (k // group) if group else n) * 2
            floor = nbytes / (sk.READ_GBPS * 1e3)
            ws = sk.make_weights(n, k, group, sk.copies_for(nbytes), gen)
            extra = []  # (label, per-copy prepared operand)
            if a.bf16:
                nb = sk.copies_for(2 * n * k)
                extra.append(("bf16", [_dequant_bf16(*ws[i % len(ws)], group)
                                       for i in range(nb)]))
            if a.w8a8 and group == 128:
                extra.append(("w8a8", [s.float().t().contiguous() for _q, s in ws]))
            for m in rows_list:
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
                arms = [("base", lambda q, s: builtin(x, q, s, None, group, a.base_cfg), None)]
                for i, op in sides:
                    for c in cfgs:
                        arms.append((f"lib{i}:{c}", lambda q, s, op=op, c=c: op(
                            x, q, s, None, group, c), c))
                totals[(m, "floor")] = totals.get((m, "floor"), 0.0) + floor * per_step
                q0, s0 = ws[0]
                base_us = None
                for label, fn, c in arms:
                    same = "-"
                    if c is not None:
                        split_bits = (c & 14) if c >= 0 else 0
                        ref_cfg = (split_bits | max(a.base_cfg, 0)) if split_bits else a.base_cfg
                        ref = builtin(x, q0, s0, None, group, ref_cfg)
                        out = fn(q0, s0)
                        same = "yes" if torch.equal(out.view(torch.int16),
                                                    ref.view(torch.int16)) else "NO"
                    us = sk.graph_us([lambda q=q, s=s: fn(q, s) for q, s in ws], a.reps)
                    base_us = us if base_us is None else base_us
                    _row(records, totals, model, name, n, k, group, m, label, us, floor,
                         base_us, same, per_step)
                for label, prepared in extra:
                    if label == "bf16":
                        us = sk.graph_us([lambda wb=wb: rocm_unquantized_gemm_impl(x, wb, None)
                                          for wb in prepared], a.reps)
                    else:
                        us = sk.graph_us(
                            [lambda q=q, sf=sf: torch.ops.strix.w8a8_wmma_gemm(q, x, sf)
                             for (q, _s), sf in zip(ws, prepared)], a.reps)
                    _row(records, totals, model, name, n, k, group, m, label, us, floor,
                         base_us, "-", per_step)
            del ws, extra
            torch.cuda.empty_cache()
        if not layers:
            print(f"\n{model}: per step (us x calls per step), ms")
            for m in rows_list:
                parts = [(lab, v) for (r, lab), v in totals.items() if r == m]
                if parts:
                    fl = dict(parts).get("floor", 0.0)
                    print(f"  rows {m:2d}: " + ", ".join(
                        f"{lab} {v / 1e3:.3f}" + (f" ({v / fl:.2f}x)" if fl and lab != "floor"
                                                  else "")
                        for lab, v in parts))
    if a.json:
        Path(a.json).write_text(json.dumps(records, indent=1) + "\n")


def _dequant_bf16(q: torch.Tensor, s: torch.Tensor, group: int) -> torch.Tensor:
    n, k = q.shape
    w = q.float() - 128.0
    if group:
        w = (w.view(n, k // group, group) * s.float()[..., None]).view(n, k)
    else:
        w = w * s.float()[:, None]
    return w.bfloat16()


def _row(records, totals, model, name, n, k, group, m, label, us, floor, base_us, same,
         per_step):
    print(f"{model:10} {name:16} {n:6d} {k:6d} {group:3d} {m:4d} {label:12} "
          f"{us:9.1f} {floor:8.1f} {us / floor:7.2f} {base_us / us:7.2f} {same:>5}")
    totals[(m, label)] = totals.get((m, label), 0.0) + us * per_step
    records.append({"model": model, "layer": name, "n": n, "k": k, "group": group,
                    "rows": m, "arm": label, "us": us, "floor_us": floor, "same": same})


if __name__ == "__main__":
    main()
