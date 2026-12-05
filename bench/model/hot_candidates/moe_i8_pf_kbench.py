# SPDX-License-Identifier: GPL-3.0-only
"""Kernel bench of the int8 W8A8 expert GEMMs at prefill sizes
(strix::moe_gemm_w8a8, StrixInt8Experts._apply_w8a8_prefill) on live routings
and activations; the engine's output is unchanged.

The arm's eager calls (scheduled batches, not warmup dummies) of
moe_gemm_w8a8 with at least `min_rows` (default 1024) token rows are recorded
for the first `layers` (default 2) MoE layers of the first such prefill:
int8 activations and their per-row scales, routing and output, both GEMMs
(w13 with the fused silu, w2 with the routing weights). At undo each recorded
call is re-run under a CUDA graph (median of 5 replays) at every tile in
`tiles` (default 64x64;64x128;128x128), the routing re-aligned to the tile's
block_m, and from each side library in `lib` (`;`-separated builds of
moe_gemm_w8a8, at the plugin's tile). Also timed: moe_act_quant_tok_i8 on the
recorded bf16 inputs of each GEMM's quantize pass (the w13 input rows and
the w2 input slots). One `HOTMOEI {json}` line per call and kernel: ms,
TOPS (2 x valid rows x N x K), max abs difference from the recorded output.

    --arm kb=bench/model/hot_candidates/moe_i8_pf_kbench.py --workload prefill
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"tiles": None, "lib": None, "layers": None, "min_rows": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True


def _graph_ms(torch, fn):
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
        times.append(a.elapsed_time(b))
    del g
    return sorted(times)[2]


def _tiles(v, default):
    out = []
    for t in str(v or default).replace("|", ";").split(";"):
        if t:
            bm, bn = t.lower().split("x")
            out.append((int(bm), int(bn)))
    return out


def _topk_ids(torch, sorted_ids, expert_ids, num_post, num_valid, bm, top_k):
    sid = sorted_ids[: int(num_post.item())].view(-1, bm)
    exp = expert_ids[: sid.size(0)].view(-1, 1).expand_as(sid)
    ok = sid < num_valid
    flat = torch.full((num_valid,), -1, dtype=torch.int32, device=sorted_ids.device)
    flat[sid[ok].long()] = exp[ok].to(torch.int32)
    return flat.view(-1, top_k)


def patch(tiles=None, lib=None, layers=None, min_rows=None):
    import torch
    from hot_swap_ext import counted
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    ns = torch.ops.strix
    orig = ns.moe_gemm_w8a8
    orig_q = ns.moe_act_quant_tok_i8
    floor = int(min_rows or 1024)
    max_layers = int(layers or 2)
    tile_list = _tiles(tiles, "64x64;64x128;128x128")
    libs = []
    for p in [p for p in str(lib or "").split(";") if p]:
        from _hip import load

        _, packet, _ = load(p)
        libs.append((Path(p).stem, packet))
    rec, qrec = [], []
    state = {"rows": None, "w13": 0}

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    orig_dummy = GPUModelRunner._dummy_run
    dummy = {"depth": 0}

    def _dummy_run(self, *args, **kw):
        dummy["depth"] += 1
        try:
            return orig_dummy(self, *args, **kw)
        finally:
            dummy["depth"] -= 1

    GPUModelRunner._dummy_run = _dummy_run

    def skip():
        return dummy["depth"] or torch.cuda.is_current_stream_capturing()

    def quant(x, q, s):
        res = orig_q(x, q, s)
        if not skip() and len(qrec) < 2 * max_layers and x.size(0) >= floor:
            qrec.append(x.clone())
        return res

    def wrapped(c, qa, sa, w, ws, sorted_ids, expert_ids, num_post, tw, top_k, bm, bn, silu):
        res = orig(c, qa, sa, w, ws, sorted_ids, expert_ids, num_post, tw, top_k, bm, bn, silu)
        if skip():
            return res
        tokens = qa.size(0) if top_k > 1 else qa.size(0) // 8
        if tokens < floor:
            return res
        if state["rows"] is None:
            state["rows"] = tokens
        if tokens != state["rows"]:
            return res
        if top_k > 1:
            if state["w13"] >= max_layers:
                return res
            state["w13"] += 1
        elif len([r for r in rec if r["top_k"] == 1]) >= state["w13"]:
            return res
        rec.append({"c": c.clone(), "qa": qa.clone(), "sa": sa.clone(), "w": w, "ws": ws,
                    "sorted": sorted_ids.clone(), "experts": expert_ids.clone(),
                    "num_post": num_post.clone(), "tw": None if tw is None else tw.clone(),
                    "top_k": int(top_k), "bm": int(bm), "bn": int(bn), "silu": bool(silu)})
        return res

    ns.moe_gemm_w8a8 = counted(wrapped, name="moe_gemm_w8a8[kbench]")
    ns.moe_act_quant_tok_i8 = quant

    def bench_one(r, idx):
        e, n, k = r["w"].shape
        num_valid = r["c"].size(0)
        topk = _topk_ids(torch, r["sorted"], r["experts"], r["num_post"], num_valid, r["bm"], 8)
        flops = 2.0 * num_valid * n * k
        kind = "w13" if r["silu"] else "w2"
        variants = [(f"builtin_{bm}x{bn}", orig, bm, bn) for bm, bn in tile_list]
        variants += [(f"{name}_{r['bm']}x{r['bn']}", p, r["bm"], r["bn"]) for name, p in libs]
        for name, op, bm, bn in variants:
            out = torch.empty_like(r["c"])
            try:
                srt, exp, npost = moe_align_block_size(topk, bm, e)

                def run(op=op, out=out, srt=srt, exp=exp, npost=npost, bm=bm, bn=bn):
                    op(out, r["qa"], r["sa"], r["w"], r["ws"], srt, exp, npost, r["tw"],
                       r["top_k"], bm, bn, r["silu"])

                ms = _graph_ms(torch, run)
                line = {"call": idx, "gemm": kind, "rows": num_valid, "n": n, "k": k,
                        "kernel": name, "plugin_tile": f"{r['bm']}x{r['bn']}",
                        "ms": round(ms, 4), "tops": round(flops / ms / 1e9, 2),
                        "maxdiff": float((out.float() - r["c"].float()).abs().max()),
                        "w_pitch": r["w"].stride(1)}
            except Exception as ex:
                torch.cuda.synchronize()
                line = {"call": idx, "gemm": kind, "kernel": name, "error": repr(ex)[:300]}
            print("HOTMOEI " + json.dumps(line), flush=True)

    def undo() -> None:
        ns.moe_gemm_w8a8 = orig
        ns.moe_act_quant_tok_i8 = orig_q
        GPUModelRunner._dummy_run = orig_dummy
        torch.cuda.synchronize()
        for i, r in enumerate(rec):
            try:
                bench_one(r, i)
            except Exception as ex:
                torch.cuda.synchronize()
                print("HOTMOEI error " + repr(ex)[:300], flush=True)
        for i, x in enumerate(qrec):
            q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
            s = torch.empty(x.size(0), dtype=torch.float32, device=x.device)
            ms = _graph_ms(torch, lambda: orig_q(x, q, s))
            print("HOTMOEI " + json.dumps({"quant": i, "rows": x.size(0), "k": x.size(1),
                                           "ms": round(ms, 4),
                                           "gbs": round(x.numel() * 3 / ms / 1e6, 1)}), flush=True)
        rec.clear()
        qrec.clear()
        torch.cuda.empty_cache()

    return undo
