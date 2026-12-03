# SPDX-License-Identifier: GPL-3.0-only
# ruff: noqa: B023  (the timed closures run inside their loop iteration)
"""Raon-1-mini routed experts, checkpoint rows against the ktile layout
(strix_vllm/raon1_moe_layout.py), one MoE layer of random MXFP8 experts
(128, w13 2176 x 2560 with the SiTU epilogue, w2 2560 x 1088, scale bytes in
the checkpoint's range):

- prefill (--prefill tokens): `raon_moe_mxfp8_wmma` w13 + w2 on the fork's
  routing and layout. Rows: the built-in op and, with --moe-lib, the side
  library on rows; ktile: the side library (or the built-in op when its
  _C.so takes the 5-D view). Each output checked bitwise against the
  built-in op on rows. Floor: the larger of the routed FLOPs at the fp16
  WMMA peak and the touched experts' bytes at 243 GB/s.
- decode (--shapes requests x tokens per request, a request's tokens one
  hidden state plus noise): the experts alone, route excluded (w13 + w2):
  Triton GEMVs on rows and on ktile (bitwise checked), `raon_moe_mxfp8_decode`
  on rows (built-in) and on ktile (--dec-lib or the built-in op), the ktile
  kernel against the row kernel (max abs difference: another sum order).
  Floor: the distinct routed experts' bytes at 243 GB/s.

Times are CUDA-graph replays, median of --iters.

    python bench/model/hot_hip_build.py --op raon_moe_mxfp8_wmma
    python bench/model/hot_hip_build.py --op raon_moe_mxfp8_decode
    bench/container/run.sh python bench/kernels/raon_moe_ktile.py \\
        --moe-lib /work/profiles/hot-ab/hip/raon_moe_mxfp8_wmma_<tag>.so \\
        --dec-lib /work/profiles/hot-ab/hip/raon_moe_mxfp8_decode_<tag>.so
"""

import argparse
import json
from pathlib import Path

import strix  # noqa: F401  (registers torch.ops.strix)
import torch
from strix_vllm import raon1_moe_layout as layout

PEAK_TFLOPS = 59.4
FLOOR_GBS = 243.0
E, H, INTER, TOPK = 128, 2560, 1088, 6
EXPERT_BYTES = (2 * INTER * H + H * INTER) * (1 + 1 / 32)


def _time(fn, iters: int) -> float:
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    times.sort()
    return times[len(times) // 2]


def _side_op(lib: str | None, want: str):
    if not lib:
        return None
    p = Path(lib).resolve()
    meta = json.loads(p.with_suffix(".so.json").read_text())
    if meta["op"] != want:
        raise SystemExit(f"{lib} holds {meta['op']}, not {want}")
    torch.ops.load_library(str(p))
    return getattr(getattr(torch.ops, meta["namespace"]), want)


def _weights(gen):
    def codes(*shape):
        b = torch.randint(0, 256, shape, device="cuda", dtype=torch.uint8, generator=gen)
        b[(b & 0x7F) == 0x7F] = 0
        return b.view(torch.float8_e4m3fn)

    w13, w2 = codes(E, 2 * INTER, H), codes(E, H, INTER)
    s13 = torch.randint(113, 121, (E, 2 * INTER, H // 32), device="cuda", dtype=torch.uint8,
                        generator=gen)
    s2 = torch.randint(113, 121, (E, H, INTER // 32), device="cuda", dtype=torch.uint8,
                       generator=gen)
    k13, k2 = w13.clone(), w2.clone()
    layout.pack_(k13)
    layout.pack_(k2)
    return (w13, w2), (layout.ktile_view(k13), layout.ktile_view(k2)), (s13, s2)


def _takes_ktile(op, args_fn) -> bool:
    try:
        args_fn(op)
    except RuntimeError:
        return False
    torch.cuda.synchronize()
    return True


def bench_prefill(lengths, iters, rows_w, kt_w, scales, moe_lib) -> None:
    from vllm.models.inkling2.amd.ops.triton_bmm import expert_plan
    from vllm.models.raon1_mini.amd.ops.moe import expert_layout, select_experts

    builtin = torch.ops.strix.raon_moe_mxfp8_wmma
    side = _side_op(moe_lib, "raon_moe_mxfp8_wmma")
    (w13, w2), (k13, k2), (s13, s2) = rows_w, kt_w, scales
    gen = torch.Generator(device="cuda").manual_seed(1)
    router = torch.randn(E, H, device="cuda", generator=gen) * 0.02
    bias = torch.randn(E, device="cuda", generator=gen) * 0.05
    print(f"\nPrefill experts (w13 + SiTU, w2), us; x = built-in rows / that column"
          f"\n{'tokens':>7} {'tile':>5} {'rows':>10} {'rows lib':>10} {'ktile':>10} "
          f"{'floor':>9} {'x lib':>6} {'x ktile':>7} {'ktile/floor':>11}  check")
    for tokens in lengths:
        x = (torch.randn(tokens, H, device="cuda", generator=gen) * 0.3).bfloat16()
        plan = expert_plan(tokens, TOPK, E)
        top, weights = select_experts(x, router, bias, TOPK, True, 1.0)
        r = expert_layout(top, weights, E, 0, plan.tile, plan.max_ctas)
        ones = torch.ones(plan.rows, device="cuda")
        act = torch.empty(plan.rows, INTER, dtype=torch.float16, device="cuda")
        down = torch.empty(plan.rows, H, dtype=torch.bfloat16, device="cuda")
        args = (r.tiles, plan.max_ctas, plan.tile)
        rows = r.src2dst.long()

        def run(op, a13, a2):
            def fn():
                op(act, x, a13, s13, *args, ones, 4.0, 25.0, r.row_token)
                op(down, act, a2, s2, *args)
            return fn

        run(builtin, w13, w2)()
        ref = (act[rows].clone(), down[rows].clone())

        def same():
            return torch.equal(act[rows], ref[0]) and torch.equal(down[rows], ref[1])

        t_rows = _time(run(builtin, w13, w2), iters)
        kt_op = side if side is not None else builtin
        if not _takes_ktile(kt_op, lambda op: run(op, k13, k2)()):
            kt_op = None
        t_lib = t_kt = float("nan")
        check = []
        if side is not None:
            run(side, w13, w2)()
            check.append(f"lib rows {'bitwise' if same() else 'DIFFERS'}")
            t_lib = _time(run(side, w13, w2), iters)
        if kt_op is not None:
            run(kt_op, k13, k2)()
            check.append(f"ktile {'bitwise' if same() else 'DIFFERS'}")
            t_kt = _time(run(kt_op, k13, k2), iters)
        else:
            check.append("ktile: op takes rows only (pass --moe-lib)")
        flops = 2 * tokens * TOPK * (2 * INTER * H + H * INTER)
        n_tiles = int(r.tiles[2 * plan.max_ctas])
        touched = int((torch.bincount(r.tiles[: plan.max_ctas][:n_tiles], minlength=E) > 0).sum())
        floor = max(flops / (PEAK_TFLOPS * 1e6), touched * EXPERT_BYTES / (FLOOR_GBS * 1e3))
        print(f"{tokens:7d} {plan.tile:5d} {t_rows:10.1f} {t_lib:10.1f} {t_kt:10.1f} {floor:9.1f} "
              f"{t_rows / t_lib:6.2f} {t_rows / t_kt:7.2f} {t_kt / floor:11.2f}  {'; '.join(check)}")


def bench_decode(shapes, iters, rows_w, kt_w, scales, dec_lib, noise) -> None:
    from strix_vllm import raon1_mini_kernels as K

    builtin = torch.ops.strix.raon_moe_mxfp8_decode
    side = _side_op(dec_lib, "raon_moe_mxfp8_decode")
    (w13, w2), (k13, k2), (s13, s2) = rows_w, kt_w, scales
    gen = torch.Generator(device="cuda").manual_seed(2)
    router = (torch.randn(E, H, device="cuda", generator=gen) * 0.02).bfloat16()
    bias = torch.zeros(E, device="cuda")
    print(f"\nDecode experts (w13 + SiTU, w2; route excluded), us\n"
          f"{'shape':>6} {'tok':>4} {'exp':>4} {'tb':>3} {'gemv rows':>10} {'gemv kt':>9} "
          f"{'hip rows':>9} {'hip kt':>8} {'floor':>8} {'kt/floor':>8} {'best':>9}  check")
    for shape in shapes:
        reqs, per = (int(v) for v in shape.split("x"))
        tokens = reqs * per
        base = torch.randn(reqs, 1, H, device="cuda", generator=gen)
        x = (base + noise * torch.randn(reqs, per, H, device="cuda", generator=gen)).reshape(-1, H)
        x = x.bfloat16().contiguous()
        ids, _ = K.route_decode(x, router, bias, TOPK, 1.0)
        distinct = int(ids.unique().numel())
        floor = distinct * EXPERT_BYTES / FLOOR_GBS / 1e3
        tb = K.expert_tb(tokens)

        def gemv(a13, a2):
            def fn():
                act = K.expert_gemv(x, ids, a13, s13, TOPK, True, (4.0, 25.0))
                return act, K.expert_gemv(act, ids, a2, s2, TOPK, False)
            return fn

        def hip(op, a13, a2):
            def fn():
                act = torch.empty(ids.numel(), INTER, dtype=torch.bfloat16, device="cuda")
                op(act, x, a13, s13, ids, TOPK, 4.0, 25.0, tb)
                down = torch.empty(ids.numel(), H, dtype=torch.bfloat16, device="cuda")
                op(down, act, a2, s2, ids, 1, 0.0, 0.0, tb)
                return act, down
            return fn

        check = []
        cols = {}
        if tokens <= K.GEMV_MAX_TOKENS:
            g_r, g_k = gemv(w13, w2)(), gemv(k13, k2)()
            check.append(f"gemv kt {'bitwise' if torch.equal(g_r[1], g_k[1]) else 'DIFFERS'}")
            cols["gemv rows"] = _time(gemv(w13, w2), iters)
            cols["gemv kt"] = _time(gemv(k13, k2), iters)
        h_r = hip(builtin, w13, w2)()
        cols["hip rows"] = _time(hip(builtin, w13, w2), iters)
        kt_op = side if side is not None else builtin
        if _takes_ktile(kt_op, lambda op: hip(op, k13, k2)()):
            h_k = hip(kt_op, k13, k2)()
            d = float((h_k[1].float() - h_r[1].float()).abs().max())
            check.append(f"hip kt vs rows max abs {d:.2e}")
            cols["hip kt"] = _time(hip(kt_op, k13, k2), iters)
        else:
            check.append("hip kt: op takes rows only (pass --dec-lib)")

        def c(name, w):
            return f"{cols[name]:{w}.1f}" if name in cols else f"{'-':>{w}}"

        best = min(cols, key=cols.get)
        kt_floor = f"{cols['hip kt'] / floor:8.2f}" if "hip kt" in cols else f"{'-':>8}"
        print(f"{shape:>6} {tokens:4d} {distinct:4d} {tb:3d} {c('gemv rows', 10)} {c('gemv kt', 9)} "
              f"{c('hip rows', 9)} {c('hip kt', 8)} {floor:8.1f} {kt_floor} {best:>9}  "
              f"{'; '.join(check)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", default="2048,8192", help="token counts ('' to skip)")
    ap.add_argument("--shapes", default="1x1,2x1,4x1,8x1,16x1,1x4,1x8,2x4,4x4,8x4",
                    help="decode batches ('' to skip)")
    ap.add_argument("--moe-lib", help="raon_moe_mxfp8_wmma side library (hot_hip_build.py)")
    ap.add_argument("--dec-lib", help="raon_moe_mxfp8_decode side library (hot_hip_build.py)")
    ap.add_argument("--noise", type=float, default=1.0, help="per-token noise vs request state")
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()
    gen = torch.Generator(device="cuda").manual_seed(0)
    rows_w, kt_w, scales = _weights(gen)
    if args.prefill:
        bench_prefill([int(t) for t in args.prefill.split(",")], args.iters, rows_w, kt_w, scales,
                      args.moe_lib)
    if args.shapes:
        bench_decode(args.shapes.split(","), args.iters, rows_w, kt_w, scales, args.dec_lib,
                     args.noise)


if __name__ == "__main__":
    main()
