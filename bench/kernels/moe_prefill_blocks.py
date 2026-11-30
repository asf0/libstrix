# SPDX-License-Identifier: GPL-3.0-only
"""Strix MoE expert pass at prefill sizes: tile sweep, padding, component times.

One case is one MoE block at one token count, run the way the plugin's experts
classes run it (python/strix_vllm/moe.py): vLLM's moe_align_block_size, the
w13 GEMM with the gate-and-mul fused, the w2 GEMM with the routing weights,
vLLM's moe_sum. Synthetic weights in the plugin's layout (bf16 rows padded by
ROW_PAD, FP8 rows by FP8_ROW_PAD when K % 512 == 0, int4 as vLLM's Triton
WNA16 uint8 [E, N, K/2]). Every (block_m, block_n) the kernels accept for the
shapes is timed; the plugin's own pick is marked `*` and timed first.

Per tile it prints the padding moe_align_block_size leaves (blocks launched,
padded-row share, partial blocks and their fill, how many partial blocks an
Inkling-style remainder merge would fold away), then eager CUDA-event times of
each piece (align, w13, w2, moe_sum), TFLOPS on the useful rows (whole pass)
and on the computed rows (both GEMMs, padding included: the kernel's own
efficiency). The hipBLASLt bf16 floor (the routed rows as two dense GEMMs, as
bench/arch_profile.py computes it) and the weight read floor close each case.

Routings:
  random    each token picks top_k distinct experts uniformly (the profiler's)
  balanced  exactly tokens * top_k / E rows per expert (no routing variance:
            what is left is kernel efficiency plus whatever padding the
            per-expert row count itself leaves)
  --rows R  balanced at R rows per expert (tokens = R * E / top_k): e.g. 128
            against 129-192 on a 128-row tile prices one remainder block.

w13 and w2 index the intermediate by sorted id, so they can take different
tiles (each with its own moe_align_block_size); the per-GEMM best tiles are
printed after each case.

    python bench/kernels/moe_prefill_blocks.py --experts 128 --topk 8 \
      --hidden 2816 --inter 704 --fmt bf16 --act gelu_tanh --tokens 2048,8192
    python bench/kernels/moe_prefill_blocks.py ... --plan-only   # CPU, no GPU

--stage v1,v2 times each tile once per kernel version of the weight-staging
kernels, in the same process (the C++ side reads the switch per call): v1 is
STRIX_MOE_STAGE_V2=0, v2 STRIX_MOE_STAGE_V2=1 (bitwise v1, the default). With
several stages each tile's later stages are checked against its first one
(`eq` = bitwise; else the max relative difference) and a w13 / w2 TFLOPS line
closes the case. Model shapes:

    # gemma-4-26B-A4B FP8 (per channel, bf16 staging) and AWQ (int4 g32)
    python bench/kernels/moe_prefill_blocks.py --experts 128 --topk 8 --hidden 2816 \
      --inter 704 --fmt fp8 --scheme channel --act gelu_tanh --tokens 2048,8192 \
      --blocks 128x128 --stage v1,v2 --check
    python bench/kernels/moe_prefill_blocks.py --experts 128 --topk 8 --hidden 2816 \
      --inter 704 --fmt w4a16 --group 32 --act gelu_tanh --tokens 2048,8192 \
      --blocks 128x128 --stage v1,v2 --check
    # Qwen3.6-35B-A3B FP8 (block, raw), LFM2.5-24B-A2B FP8 (block, raw),
    # Flint FP8 (block; raw w13 + bf16-staging w2)
    python bench/kernels/moe_prefill_blocks.py --experts 256 --topk 8 --hidden 2048 \
      --inter 512 --fmt fp8_raw --scheme block --tokens 2048,8192 \
      --blocks 64x128,128x128 --stage v1,v2 --check
    python bench/kernels/moe_prefill_blocks.py --experts 64 --topk 4 --hidden 2048 \
      --inter 1536 --fmt fp8_raw --scheme block --tokens 2048,8192 \
      --blocks 64x128,128x128 --stage v1,v2 --check
    python bench/kernels/moe_prefill_blocks.py --experts 256 --topk 6 --hidden 2048 \
      --inter 512 --fmt fp8_mixed --scheme block --tokens 2048,8192 \
      --blocks 64x128,128x128 --stage v1,v2 --check

bf16 (moe_gemm_bf16, one stage) for Qwen3.6-35B-A3B, gemma-4-26B-A4B and
LFM2.5-24B-A2B:

    python bench/kernels/moe_prefill_blocks.py --experts 256 --topk 8 --hidden 2048 \
      --inter 512 --fmt bf16 --tokens 2048,8192 --blocks 64x128,128x128 --check
    python bench/kernels/moe_prefill_blocks.py --experts 128 --topk 8 --hidden 2816 \
      --inter 704 --fmt bf16 --act gelu_tanh --tokens 2048,8192 --blocks 64x128,128x128 \
      --check
    python bench/kernels/moe_prefill_blocks.py --experts 64 --topk 4 --hidden 2048 \
      --inter 1536 --fmt bf16 --tokens 2048,8192 --blocks 64x128,128x128 --check

W8A8 int8 experts (Qwen3.6-35B-A3B-INT8-W8A8: per-channel fp32 weight
scales, rows padded by 16 B as the plugin pads them): --fmt w8a8 the prefill
route (moe_act_quant_tok_i8 + moe_gemm_w8a8; the per-token quantization is
timed inside each GEMM's column; tiles 64x64, 64x128, 128x128; one stage).
Compare against Triton with bench/arch_profile.py or in the model.

    python bench/kernels/moe_prefill_blocks.py --experts 256 --topk 8 --hidden 2048 \
      --inter 512 --fmt w8a8 --tokens 2048,8192 --blocks 64x64,64x128,128x128

W4A8 (Qwen3.8-Flash-Next AWQ prefill, the moe_w4a8 route: int4 weights,
group 128, int8 activations per (row, 128-group)): --fmt w4a8 times
moe_act_quant_i8 + moe_gemm_w4a8 (the quantization of each GEMM's input in its
column; one stage). Tiles 64x256, 64x128 and 128x128.

    python bench/kernels/moe_prefill_blocks.py --experts 512 --topk 10 --hidden 2560 \
      --inter 640 --fmt w4a8 --group 128 --tokens 2048,8192 \
      --blocks 64x256,64x128,128x128
"""

from __future__ import annotations

import argparse
import os
import statistics

# Every (block_m, block_n) the kernels dispatch (moe_gemm_bf16,
# moe_gemm_fp8 / fp8_raw, moe_gemm_w4a16).
KERNEL_TILES = [(16, 64), (32, 64), (64, 64), (64, 128), (128, 64), (128, 128), (64, 256)]
FMTS = ("bf16", "fp8", "fp8_raw", "fp8_mixed", "w4a16", "w8a8", "w4a8")
W8A8_TILES = [(64, 64), (64, 128), (128, 128)]
W4A8_TILES = [(64, 256), (64, 128), (128, 128)]
# --stage name -> STRIX_MOE_STAGE_V2 (the weight-staging kernels)
STAGES = {"v1": "0", "v2": "1"}


def set_stage(stage: str) -> None:
    os.environ["STRIX_MOE_STAGE_V2"] = STAGES[stage]


def parse_tiles(spec: str | None) -> list[tuple[int, int]]:
    if not spec:
        return list(KERNEL_TILES)
    return [tuple(int(v) for v in t.split("x")) for t in spec.split(",")]


def tile_ok(args, bm: int, bn: int) -> str | None:
    """None when both GEMMs take (bm, bn), else why not."""
    n13, k13, n2, k2 = 2 * args.inter, args.hidden, args.hidden, args.inter
    tiles = {"w8a8": W8A8_TILES, "w4a8": W4A8_TILES}.get(args.fmt, KERNEL_TILES)
    if (bm, bn) not in tiles:
        return "not a kernel tile"
    if args.fmt == "w4a8" and (k13 % 128 or k2 % 128 or args.group != 128):
        return "w4a8 needs K % 128 and group 128"
    if n13 % bn or n2 % bn:
        return f"N % {bn}"
    kstep = 64 if args.fmt != "bf16" or (bm, bn) in ((64, 128), (128, 128)) else 32
    if k13 % kstep or k2 % kstep:
        return f"K % {kstep}"
    return None


def plugin_tile(args, tokens: int) -> tuple[int, int] | None:
    """The plugin's own (block_m, block_n) for this format and token count."""
    try:
        from strix_vllm import moe as pm
    except Exception:  # noqa: BLE001 - plan-only on a host without the plugin
        return None
    n13, k13 = 2 * args.inter, args.hidden
    if args.fmt == "bf16":
        if hasattr(pm, "bf16_blocks"):
            return pm.bf16_blocks(tokens, args.topk, args.experts)
        return pm.strix_blocks(tokens)
    if args.fmt == "w8a8":
        bm, bn = pm.rows_blocks(tokens, args.topk, args.experts)
        return (bm, bn) if (bm, bn) in W8A8_TILES else (64, 128)
    if args.fmt == "w4a8":
        return pm.w4a8_blocks() if hasattr(pm, "w4a8_blocks") else (64, 256)
    if args.fmt == "fp8":
        return pm.fp8_blocks(tokens)
    if args.fmt in ("fp8_raw", "fp8_mixed"):
        return pm.fp8_raw_blocks(tokens, n13, k13)
    return pm.wna16_blocks(tokens, n13, k13)


# ---------------------------------------------------------------- padding


def block_stats(counts, bm: int) -> dict[str, float]:
    """What moe_align_block_size leaves at block_m = bm for these per-expert
    row counts (a list of ints)."""
    slots = sum(counts)
    blocks = sum(-(-c // bm) for c in counts)
    rems = [c % bm for c in counts if c % bm]
    # Inkling's M128+64: an expert with one full block and a remainder of at
    # most bm/2 rows computes those rows in its full block (no second panel
    # decode). `merge_any` lets experts with several full blocks do it too.
    merge_one = sum(1 for c in counts if c // bm == 1 and 0 < c % bm <= bm // 2)
    merge_any = sum(1 for c in counts if c // bm >= 1 and 0 < c % bm <= bm // 2)
    rows16 = sum(-(-c // 16) * 16 for c in counts)
    return {
        "blocks": blocks,
        "ideal": slots / bm,
        "pad": 1 - slots / max(blocks * bm, 1),
        "partial": len(rems),
        "fill": (sum(rems) / len(rems) / bm) if rems else 1.0,
        "merge_one": merge_one,
        "merge_any": merge_any,
        "x_computed": blocks * bm / max(slots, 1),
        "x_skip16": rows16 / max(slots, 1),
    }


def mean_stats(count_sets, bm: int) -> dict[str, float]:
    rows = [block_stats(c, bm) for c in count_sets]
    return {k: statistics.fmean(r[k] for r in rows) for k in rows[0]}


def numpy_counts(e: int, k: int, tokens: int, mode: str, routings: int, seed: int):
    import numpy as np

    rng = np.random.default_rng(seed)
    out = []
    for _ in range(routings):
        if mode == "random":
            ids = np.argpartition(rng.random((tokens, e), dtype=np.float32), k, axis=1)[:, :k]
        else:
            ids = (np.arange(tokens)[:, None] * k + np.arange(k)[None, :]) % e
        out.append(np.bincount(ids.ravel(), minlength=e).tolist())
    return out


def stats_line(st: dict[str, float]) -> str:
    return (
        f"{st['blocks']:6.0f} blk (x{st['blocks'] / max(st['ideal'], 1e-9):.2f})"
        f" pad {st['pad'] * 100:4.1f}% partial {st['partial']:4.0f}"
        f" fill {st['fill']:.2f} merge1 {st['merge_one']:4.0f}"
    )


# ---------------------------------------------------------------- cases


def cases(args) -> list[tuple[str, int]]:
    """(routing mode, tokens) pairs; --rows adds balanced cases."""
    out = []
    for t in (int(v) for v in args.tokens.split(",") if v):
        for mode in args.routing.split(","):
            out.append((mode, t))
    for r in (int(v) for v in (args.rows or "").split(",") if v):
        tokens = r * args.experts / args.topk
        if tokens != int(tokens):
            raise SystemExit(f"--rows {r}: {r} * E / top_k is not a whole token count")
        out.append(("balanced", int(tokens)))
    return out


def plan_only(args) -> None:
    tiles = parse_tiles(args.blocks)
    bms = sorted({bm for bm, bn in tiles if tile_ok(args, bm, bn) is None})
    for mode, tokens in cases(args):
        cs = numpy_counts(args.experts, args.topk, tokens, mode, max(args.routings, 4), args.seed)
        flat = [c for s in cs for c in s]
        pick = plugin_tile(args, tokens)
        print(f"\n== {mode} routing, {tokens} tokens: rows/expert mean "
              f"{tokens * args.topk / args.experts:.0f}, min {min(flat)}, max {max(flat)}"
              + (f"; plugin tile {pick[0]}x{pick[1]}" if pick else ""))
        for bm in bms:
            st = mean_stats(cs, bm)
            mark = "*" if pick and pick[0] == bm else " "
            print(f" {mark}bm {bm:3d}: {stats_line(st)} merge-any {st['merge_any']:4.0f}"
                  f" | computed x{st['x_computed']:.3f}, 16-row skip x{st['x_skip16']:.3f}")


# ---------------------------------------------------------------- GPU


def run(args) -> None:
    import strix  # noqa: F401  (registers torch.ops.strix)
    import torch
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    try:
        from vllm import _custom_ops as vops

        def moe_sum(c3, out):
            vops.moe_sum(c3, out)
    except Exception:  # noqa: BLE001
        def moe_sum(c3, out):
            torch.sum(c3, dim=1, out=out)

    try:
        from strix_vllm import moe as pm

        row_pad, fp8_pad = pm.ROW_PAD, pm.FP8_ROW_PAD
    except Exception:  # noqa: BLE001
        row_pad, fp8_pad = 64, 16
        print("strix_vllm not importable: plugin tile unknown, pads 64 el / 16 B")

    torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    torch.manual_seed(args.seed)
    dev = "cuda"
    e, top_k, hidden, inter = args.experts, args.topk, args.hidden, args.inter
    n13, k13, n2, k2 = 2 * inter, hidden, hidden, inter
    fmt = args.fmt
    scheme = args.scheme
    if scheme == "auto":
        scheme = "block" if all(v % 128 == 0 for v in (n13, k13, n2, k2)) else "channel"

    # ---- weights, as the plugin stores them
    def bf16_w(n, k):
        pad = 0 if args.no_pad else row_pad
        store = torch.empty(e, n, k + pad, device=dev, dtype=torch.bfloat16)
        w = store[:, :, :k]
        for i in range(e):
            w[i].normal_(0.0, 0.02)
        return w

    def fp8_w(n, k):
        pad = 0 if args.no_pad or k % 512 else fp8_pad
        store = torch.empty(e, n, k + pad, device=dev, dtype=torch.float8_e4m3fn)
        w = store[:, :, :k]
        for i in range(e):
            w[i].copy_((torch.randn(n, k, device=dev) * 40).clamp_(-448, 448))
        return w

    def fp8_s(n, k):
        if scheme == "block":
            return torch.rand(e, n // 128, k // 128, device=dev).mul_(5e-4).add_(2e-4)
        return torch.rand(e, n, device=dev).mul_(5e-4).add_(2e-4)

    def int8_w(n, k):
        pad = 0 if args.no_pad or k % 512 else fp8_pad
        store = torch.randint(-127, 128, (e, n, k + pad), device=dev, dtype=torch.int8)
        return store[:, :, :k]

    def int8_s(n):
        return torch.rand(e, n, device=dev).mul_(4e-3).add_(5e-4)

    def int4_w(n, k):
        return torch.randint(0, 256, (e, n, k // 2), device=dev, dtype=torch.uint8)

    def int4_s(n, k):
        s = torch.rand(e, n, k // args.group, device=dev).mul_(4e-3).add_(1e-3)
        return s.to(torch.bfloat16)

    if fmt == "bf16":
        w1, w2, s1, s2 = bf16_w(n13, k13), bf16_w(n2, k2), None, None
        bpw = 2.0
    elif fmt == "w8a8":
        w1, w2, s1, s2 = int8_w(n13, k13), int8_w(n2, k2), int8_s(n13), int8_s(n2)
        bpw = 1.0
    elif fmt in ("w4a16", "w4a8"):
        w1, w2 = int4_w(n13, k13), int4_w(n2, k2)
        s1, s2 = int4_s(n13, k13), int4_s(n2, k2)
        bpw = 0.5 + 2.0 / args.group
    else:
        w1, w2, s1, s2 = fp8_w(n13, k13), fp8_w(n2, k2), fp8_s(n13, k13), fp8_s(n2, k2)
        bpw = 1.0
    weight_bytes = e * (n13 * k13 + n2 * k2) * bpw
    flop_per_row = 2 * (n13 * k13 + n2 * k2)

    ops = torch.ops.strix

    def gemms(tokens, x, c2, c3, sid, eid, npost, twf, bm, bn):
        """(w13 launch, w2 launch) exactly as StrixTritonExperts /
        StrixTritonWNA16Experts / StrixFp8Experts call them."""
        if fmt == "bf16":
            return (
                lambda: ops.moe_gemm_bf16(c2, x, w1, sid, eid, npost, None, top_k, bm, bn,
                                          True, args.act),
                lambda: ops.moe_gemm_bf16(c3, c2, w2, sid, eid, npost, twf, 1, bm, bn),
            )
        if fmt == "w4a16":
            return (
                lambda: ops.moe_gemm_w4a16(c2, x, w1, s1, sid, eid, npost, None, top_k, bm, bn,
                                           True, args.act, args.group),
                lambda: ops.moe_gemm_w4a16(c3, c2, w2, s2, sid, eid, npost, twf, 1, bm, bn,
                                           False, "silu", args.group),
            )
        if fmt == "w4a8":
            # strix_vllm/moe.py StrixTritonWNA16Experts._apply_w4a8: each
            # GEMM's input quantization in its column.
            slots = tokens * top_k
            qa = torch.empty(tokens, hidden, device=dev, dtype=torch.int8)
            sa = torch.empty(tokens, hidden // 128, device=dev)
            q2 = torch.empty(slots, inter, device=dev, dtype=torch.int8)
            sq2 = torch.empty(slots, inter // 128, device=dev)

            def w13():
                ops.moe_act_quant_i8(x, qa, sa)
                ops.moe_gemm_w4a8(c2, qa, sa, w1, s1, sid, eid, npost, None, top_k, bm,
                                  bn, True, args.act)

            def w2g():
                ops.moe_act_quant_i8(c2, q2, sq2)
                ops.moe_gemm_w4a8(c3, q2, sq2, w2, s2, sid, eid, npost, twf, 1, bm, bn,
                                  False, "silu")

            return w13, w2g
        if fmt == "w8a8":
            # strix_vllm/moe.py StrixInt8Experts._apply_w8a8_prefill: the
            # per-token quantization of each GEMM's input is in its column.
            slots = tokens * top_k
            qa = torch.empty(tokens, hidden, device=dev, dtype=torch.int8)
            sa = torch.empty(tokens, device=dev)
            q2 = torch.empty(slots, inter, device=dev, dtype=torch.int8)
            sq2 = torch.empty(slots, device=dev)

            def w13():
                ops.moe_act_quant_tok_i8(x, qa, sa)
                ops.moe_gemm_w8a8(c2, qa, sa, w1, s1, sid, eid, npost, None, top_k, bm, bn,
                                  True)

            def w2g():
                ops.moe_act_quant_tok_i8(c2, q2, sq2)
                ops.moe_gemm_w8a8(c3, q2, sq2, w2, s2, sid, eid, npost, twf, 1, bm, bn, False)

            return w13, w2g
        if fmt == "fp8":
            return (
                lambda: ops.moe_gemm_fp8(c2, x, w1, s1, sid, eid, npost, None, top_k, bm, bn,
                                         True, args.act),
                lambda: ops.moe_gemm_fp8(c3, c2, w2, s2, sid, eid, npost, twf, 1, bm, bn,
                                         False, "silu"),
            )
        # Raw: fp16 activations in (the conversion is part of the plugin's
        # w13 call); fp8_raw writes the fused intermediate as fp16 for a raw
        # w2, fp8_mixed (Flint) keeps it bf16 for the bf16-staging w2.
        c2r = c2.view(torch.float16) if fmt == "fp8_raw" else c2
        w2op = ops.moe_gemm_fp8_raw if fmt == "fp8_raw" else ops.moe_gemm_fp8
        return (
            lambda: ops.moe_gemm_fp8_raw(c2r, x.to(torch.float16), w1, s1, sid, eid, npost,
                                         None, top_k, bm, bn, True, args.act),
            lambda: w2op(c3, c2r, w2, s2, sid, eid, npost, twf, 1, bm, bn, False, "silu"),
        )

    def routings(tokens, mode):
        gen = torch.Generator(device=dev)
        gen.manual_seed(args.seed * 1_000_003 + tokens)
        out = []
        for _ in range(args.routings):
            if mode == "random":
                scores = torch.rand(tokens, e, device=dev, generator=gen)
                ids = scores.topk(top_k, dim=1).indices
                del scores
            else:
                t = torch.arange(tokens, device=dev)[:, None] * top_k
                ids = (t + torch.arange(top_k, device=dev)[None, :]) % e
                ids = ids[torch.randperm(tokens, device=dev, generator=gen)]
            ids = ids.to(torch.int32).contiguous()
            tw = torch.rand(tokens, top_k, device=dev, generator=gen).add_(0.01)
            tw = (tw / tw.sum(-1, keepdim=True)).contiguous()
            out.append((ids, tw.reshape(-1).to(torch.float32)))
        return out

    def ev():
        return torch.cuda.Event(enable_timing=True)

    def dense_floor_ms(tokens):
        slots = tokens * top_k
        xd = torch.randn(slots, hidden, device=dev, dtype=torch.bfloat16)
        ad = torch.randn(slots, inter, device=dev, dtype=torch.bfloat16)
        d1 = torch.randn(n13, k13, device=dev, dtype=torch.bfloat16)
        d2 = torch.randn(n2, k2, device=dev, dtype=torch.bfloat16)
        times = []
        for r in range(args.warmup + args.reps):
            a, b = ev(), ev()
            a.record()
            torch.nn.functional.linear(xd, d1)
            torch.nn.functional.linear(ad, d2)
            b.record()
            torch.cuda.synchronize()
            if r >= args.warmup:
                times.append(a.elapsed_time(b))
        del xd, ad, d1, d2
        torch.cuda.empty_cache()
        return statistics.median(times)

    print(f"E={e} top_k={top_k} hidden={hidden} inter={inter} fmt={fmt}"
          + (f" scheme={scheme}" if fmt.startswith("fp8") else "")
          + (f" group={args.group}" if fmt in ("w4a16", "w4a8") else "")
          + f" act={args.act}; weights {weight_bytes / 1e9:.2f} GB"
          f" (read floor {weight_bytes / args.gbps / 1e6:.2f} ms at {args.gbps:.0f} GB/s)")
    print("times: median ms over --reps eager passes; TF use = useful flops / whole pass,"
          " TF comp = computed rows (padding included) / (w13 + w2)")

    tiles = parse_tiles(args.blocks)
    for mode, tokens in cases(args):
        slots = tokens * top_k
        routes = routings(tokens, mode)
        count_sets = [torch.bincount(ids.flatten().long(), minlength=e).tolist()
                      for ids, _ in routes]
        flat = [c for s in count_sets for c in s]
        pick = plugin_tile(args, tokens)
        order = ([pick] if pick and pick in tiles else []) + [t for t in tiles if t != pick]
        x = torch.randn(tokens, hidden, device=dev, dtype=torch.bfloat16)
        out = torch.empty(tokens, hidden, device=dev, dtype=torch.bfloat16)
        c2 = torch.empty(slots, inter, device=dev, dtype=torch.bfloat16)
        c3 = torch.empty(slots, hidden, device=dev, dtype=torch.bfloat16)
        print(f"\n== {mode} routing, {tokens} tokens ({slots} rows): rows/expert mean "
              f"{slots / e:.0f}, min {min(flat)}, max {max(flat)}"
              + (f"; plugin tile {pick[0]}x{pick[1]}" if pick else ""))
        print(f"  {'tile':>8} {'blocks / padding':<62} {'align':>6} {'w13':>7} {'w2':>7}"
              f" {'sum':>6} {'total':>7} {'TF use':>6} {'TF comp':>7}")
        results = {}
        ref = None
        stages = args.stage.split(",")
        by_stage = {}  # (bm, bn) -> {stage: (t13, t2)}
        for (bm, bn), stage in ((t, sg) for t in order for sg in stages):
            why = tile_ok(args, bm, bn)
            if why:
                if stage == stages[0]:
                    print(f"  {bm:>4}x{bn:<4} skipped: {why}")
                continue
            set_stage(stage)
            st = mean_stats(count_sets, bm)
            parts = [[], [], [], []]
            try:
                for r in range(args.warmup + args.reps):
                    ids, twf = routes[r % len(routes)]
                    evs = [ev() for _ in range(5)]
                    evs[0].record()
                    sid, eid, npost = moe_align_block_size(ids, bm, e)
                    evs[1].record()
                    g13, g2 = gemms(tokens, x, c2, c3, sid, eid, npost, twf, bm, bn)
                    g13()
                    evs[2].record()
                    g2()
                    evs[3].record()
                    moe_sum(c3.view(tokens, top_k, hidden), out)
                    evs[4].record()
                    torch.cuda.synchronize()
                    if r >= args.warmup:
                        for i in range(4):
                            parts[i].append(evs[i].elapsed_time(evs[i + 1]))
            except Exception as ex:  # noqa: BLE001 - a tile the kernel rejects
                print(f"  {bm:>4}x{bn:<4} failed: {str(ex).splitlines()[0][:100]}")
                continue
            al, t13, t2, tsum = (statistics.median(p) for p in parts)
            total = al + t13 + t2 + tsum
            tf_use = slots * flop_per_row / (total * 1e-3) / 1e12
            tf_comp = st["blocks"] * bm * flop_per_row / ((t13 + t2) * 1e-3) / 1e12
            mark = "*" if (bm, bn) == pick else " "
            err = ""
            if args.check:
                base = by_stage.get((bm, bn), {}).get("out")
                if stage != stages[0] and base is None:
                    err = f" ({stages[0]} failed: no check)"
                elif stage != stages[0]:
                    # Against this tile's first stage, same routing (same rep count).
                    if torch.equal(out, base):
                        err = " eq"
                    else:
                        d = (out.float() - base.float()).abs().max().item()
                        err = f" vs {stages[0]} rel {d / max(base.float().abs().max().item(), 1e-9):.1e}"
                elif ref is None:
                    ref = out.float().clone()
                else:
                    d = (out.float() - ref).abs().max().item() / max(ref.abs().max().item(), 1e-9)
                    err = f" rel {d:.1e}"
            label = f"{bm}x{bn}" + (f" {stage}" if len(stages) > 1 else "")
            print(f" {mark}{label:<13} {stats_line(st):<62} {al:6.3f} {t13:7.3f} {t2:7.3f}"
                  f" {tsum:6.3f} {total:7.3f} {tf_use:6.1f} {tf_comp:7.1f}{err}")
            entry = by_stage.setdefault((bm, bn), {})
            entry[stage] = (t13, t2)
            if stage == stages[0]:
                entry["out"] = out.clone()
                results[(bm, bn)] = (al, t13, t2, tsum, total)
        if len(stages) > 1:
            f13 = 2 * slots * n13 * k13
            f2 = 2 * slots * n2 * k2
            for (bm, bn), entry in by_stage.items():
                line = [f"  {bm}x{bn} useful TFLOPS w13 / w2:"]
                for sg in stages:
                    if sg in entry:
                        t13, t2 = entry[sg]
                        line.append(f"{sg} {f13 / (t13 * 1e-3) / 1e12:.1f} / "
                                    f"{f2 / (t2 * 1e-3) / 1e12:.1f}")
                if stages[0] in entry:
                    b13, b2 = entry[stages[0]]
                    for sg in stages[1:]:
                        if sg in entry:
                            line.append(f"{sg}/{stages[0]} time x{entry[sg][0] / b13:.3f} / "
                                        f"x{entry[sg][1] / b2:.3f}")
                print(", ".join([line[0] + " " + line[1]] + line[2:]))
        set_stage(stages[0])
        if results:
            best = min(results, key=lambda t: results[t][4])
            b13 = min(results, key=lambda t: results[t][1])
            b2 = min(results, key=lambda t: results[t][2])
            combo = results[b13][0] + results[b13][1] + (results[b2][0] if b2 != b13 else 0)
            combo += results[b2][2] + results[best][3]
            line = f"  best whole pass {best[0]}x{best[1]} {results[best][4]:.3f} ms"
            if pick in results:
                line += (f" (plugin {pick[0]}x{pick[1]} {results[pick][4]:.3f} ms,"
                         f" {results[pick][4] / results[best][4]:.2f}x)")
            print(line)
            print(f"  best per GEMM: w13 {b13[0]}x{b13[1]} {results[b13][1]:.3f} ms,"
                  f" w2 {b2[0]}x{b2[1]} {results[b2][2]:.3f} ms -> {combo:.3f} ms"
                  " with separate aligns")
        del x, out, c2, c3, routes
        torch.cuda.empty_cache()
        if not args.no_floor:
            fl = dense_floor_ms(tokens)
            print(f"  floor: hipBLASLt bf16 dense {fl:.3f} ms"
                  f" ({slots * flop_per_row / (fl * 1e-3) / 1e12:.1f} TF),"
                  f" weight read {weight_bytes / args.gbps / 1e6:.3f} ms")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--experts", type=int, required=True)
    p.add_argument("--topk", type=int, required=True)
    p.add_argument("--hidden", type=int, required=True)
    p.add_argument("--inter", type=int, required=True, help="expert intermediate size")
    p.add_argument("--fmt", choices=FMTS, required=True,
                   help="fp8: bf16-staging kernel (gemma); fp8_raw: fp16 activations "
                   "(Qwen3.6 / LFM2.5); fp8_mixed: raw w13 + bf16-staging w2 (Flint); "
                   "w8a8: moe_act_quant_tok_i8 + moe_gemm_w8a8 (iu8 WMMA)")
    p.add_argument("--act", choices=("silu", "gelu_tanh"), default="silu")
    p.add_argument("--scheme", choices=("auto", "block", "channel"), default="auto",
                   help="FP8 scales: 128x128 block or per channel (auto: block when "
                   "every N and K is a multiple of 128)")
    p.add_argument("--group", type=int, default=32, help="w4a16 scale group")
    p.add_argument("--tokens", default="2048,8192")
    p.add_argument("--routing", default="random,balanced",
                   help="comma list of random, balanced")
    p.add_argument("--rows", default=None,
                   help="extra balanced cases at these rows per expert, e.g. 128,129,160")
    p.add_argument("--blocks", default=None, help="tiles, e.g. 64x128,128x128 (default all)")
    p.add_argument("--routings", type=int, default=1,
                   help="routings cycled over the passes (padding stats average them)")
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gbps", type=float, default=243.0, help="read floor bandwidth")
    p.add_argument("--no-pad", action="store_true", help="skip the plugin's row padding")
    p.add_argument("--no-floor", action="store_true", help="skip the hipBLASLt floor")
    p.add_argument("--check", action="store_true",
                   help="max |out - out(first tile)| / max |out(first tile)| per tile")
    p.add_argument("--stage", default="v1",
                   help="comma list of v1, v2: weight-staging kernel versions "
                   "timed per tile (see the module docstring)")
    p.add_argument("--mem-fraction", type=float, default=0.5)
    p.add_argument("--plan-only", action="store_true",
                   help="padding table only, numpy on the CPU (no GPU, no torch)")
    args = p.parse_args()
    for mode in args.routing.split(","):
        if mode not in ("random", "balanced"):
            raise SystemExit(f"--routing: unknown mode {mode}")
    for sg in args.stage.split(","):
        if sg not in STAGES:
            raise SystemExit(f"--stage: unknown stage {sg}")
    if args.plan_only:
        plan_only(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
