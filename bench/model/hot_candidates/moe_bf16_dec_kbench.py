# SPDX-License-Identifier: GPL-3.0-only
"""Kernel bench of the bf16 routed-expert decode on the engine's own expert
weights (Qwen4-35B-A3B bf16 and other unquantized MoE models); the engine's
output is unchanged.

At patch time, for each token count in `tokens` (default 1;4): every MoE
layer gets top-k routings of distinct random experts per token (seeded), and
CUDA graphs run, over every layer, what StrixTritonExperts.apply runs at
decode: moe_align_block_size at strix_vllm.moe.bf16_blocks' tile, the w13
strix::moe_gemm_bf16 (silu fused) and the w2 one (routing weight applied).
Median of 5 replays: us per layer per piece, and GB/s against the bytes of
the experts touched (N x K bf16 per expert; the padded pitch is not read).

`lib=/work/.../moe_decode_<tag>.so` adds strix::moe_decode from a side
library built with a bf16 mode (`mode`, default "bf16"; the built-in op has
none), routed from the ids as strix_vllm.moe._run_decode does (no align);
its outputs are compared with the GEMM path's (max abs diff). A streaming
bf16 mode on moe_fp8_stream_kernel's schedule measured 158.4 / 87.4 us per
layer (w13 / w2) at 1 token against the GEMMs' 158.4 / 83.2 + 5.4 us align,
and 3 % slower at 4 tokens: the GEMM path already reads at 212-226 GB/s. `ref=1` compares layer 0's outputs of every
path with an fp32 reference (fp32 products of the bf16 weights; w2 fed the
GEMM path's w13 output): relative error ||out - ref|| / ||ref||.
One `HOTMOEB {json}` line per token count and path.

    --arm kb=bench/model/hot_candidates/moe_bf16_dec_kbench.py:tokens=1;4;8,ref=1
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"tokens": None, "lib": None, "mode": None, "top_k": None, "ref": None}
RECAPTURE_ONLY = True


def _layers(torch):
    from _runner import model_runner

    out = []
    for mod in model_runner().get_model().modules():
        w13 = getattr(mod, "w13_weight", None)
        w2 = getattr(mod, "w2_weight", None)
        if (
            isinstance(w13, torch.Tensor)
            and isinstance(w2, torch.Tensor)
            and w13.dtype == torch.bfloat16
            and w13.dim() == 3
        ):
            out.append((w13, w2))
    return out


def _graph_us(torch, fn, per):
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
        times.append(a.elapsed_time(b) * 1000.0 / per)
    del g
    return sorted(times)[2]


def _reference(torch, w13, w2, ids, x, tw, a2):
    flat = ids.flatten().tolist()
    top_k = ids.size(1)
    r13, r2 = [], []
    for slot, e in enumerate(flat):
        h = w13[e].float() @ x[slot // top_k].float()
        g, u = h.chunk(2)
        r13.append(torch.nn.functional.silu(g) * u)
        r2.append((w2[e].float() @ a2[slot].float()) * tw[slot])
    return torch.stack(r13), torch.stack(r2)


def patch(tokens=None, lib=None, mode=None, top_k=None, ref=None):
    import torch
    from hot_swap_ext import counted
    from strix_vllm import moe
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    layers = _layers(torch)
    if not layers:
        raise RuntimeError("moe_bf16_dec_kbench: no bf16 expert layers")
    top_k = int(top_k or 8)
    mode = mode or "bf16"
    dec_op = None
    if lib:
        from _hip import load

        _, dec_op, _ = load(lib)
    gen = torch.Generator(device="cpu").manual_seed(0)
    nl = len(layers)
    e, n13, k13 = layers[0][0].shape
    n2, k2 = layers[0][1].shape[1:]
    for t in [int(x) for x in str(tokens or "1;4").replace("|", ";").split(";") if x]:
        ids = [
            torch.stack([torch.randperm(e, generator=gen)[:top_k] for _ in range(t)])
            .to(torch.int32).cuda().contiguous()
            for _ in range(nl)
        ]
        x = torch.randn(t, k13, device="cuda", dtype=torch.bfloat16)
        tw = torch.rand(t * top_k, device="cuda", dtype=torch.float32)
        slots = t * top_k
        touched = sum(int(i.unique().numel()) for i in ids) / nl
        b13 = touched * n13 * k13 * 2
        b2 = touched * n2 * k2 * 2
        bm, bn = moe.bf16_blocks(t, top_k, e)
        aligned = [moe_align_block_size(i, bm, e) for i in ids]
        c2 = [torch.empty(slots, n13 // 2, device="cuda", dtype=torch.bfloat16) for _ in range(nl)]
        c3 = [torch.empty(slots, n2, device="cuda", dtype=torch.bfloat16) for _ in range(nl)]

        def align_all():
            for i in ids:
                moe_align_block_size(i, bm, e)

        def w13_all():
            for (w13, _), (s, eid, npost), c in zip(layers, aligned, c2):
                torch.ops.strix.moe_gemm_bf16(
                    c, x, w13, s, eid, npost, None, top_k, bm, bn, True, "silu"
                )

        def w2_all():
            for (_, w2), (s, eid, npost), a, c in zip(layers, aligned, c2, c3):
                torch.ops.strix.moe_gemm_bf16(c, a, w2, s, eid, npost, tw, 1, bm, bn)

        paths = [("gemm", w13_all, w2_all, align_all)]
        if dec_op is not None:
            d2 = [torch.empty_like(c) for c in c2]
            d3 = [torch.empty_like(c) for c in c3]

            def d13_all():
                for (w13, _), i, c in zip(layers, ids, d2):
                    dec_op(c, x, w13, None, i, None, top_k, mode, "silu")

            def d2_all():
                # Fed the GEMM path's w13 output, so the w2 outputs compare.
                for (_, w2), i, a, c in zip(layers, ids, c2, d3):
                    dec_op(c, a, w2, None, i, tw, 1, mode, "none")

            paths.append((Path(lib).stem, d13_all, d2_all, None))
        outs = {}
        for name, f13, f2, fal in paths:
            try:
                u13 = _graph_us(torch, f13, nl)
                u2 = _graph_us(torch, f2, nl)
                ual = _graph_us(torch, fal, nl) if fal else 0.0
                torch.cuda.synchronize()
                o13 = (c2 if name == "gemm" else d2)[0].float()
                o2 = (c3 if name == "gemm" else d3)[0].float()
                outs[name] = (o13, o2)
                rec = {"kernel": name, "tokens": t, "layers": nl, "bm": bm, "bn": bn,
                       "experts_touched": touched,
                       "align_us": round(ual, 2),
                       "w13_us": round(u13, 2), "w13_gbs": round(b13 / u13 / 1e3, 1),
                       "w2_us": round(u2, 2), "w2_gbs": round(b2 / u2 / 1e3, 1),
                       "sum_us_per_step": round((u13 + u2 + ual) * nl, 1)}
                if ref:
                    w13, w2 = layers[0]
                    r13, r2 = _reference(torch, w13, w2, ids[0], x, tw, c2[0])
                    rec["w13_rel_fp32"] = float((o13 - r13).norm() / r13.norm())
                    rec["w2_rel_fp32"] = float((o2 - r2).norm() / r2.norm())
                if name != "gemm":
                    g13, g2 = outs["gemm"]
                    rec["w13_maxdiff"] = float((o13 - g13).abs().max())
                    rec["w2_maxdiff"] = float((o2 - g2).abs().max())
            except Exception as ex:
                torch.cuda.synchronize()
                rec = {"kernel": name, "tokens": t, "error": repr(ex)[:300]}
            print("HOTMOEB " + json.dumps(rec), flush=True)
    torch.cuda.synchronize()

    orig = moe.bf16_blocks
    moe.bf16_blocks = counted(orig, name="moe.bf16_blocks")

    def undo() -> None:
        moe.bf16_blocks = orig

    return undo
