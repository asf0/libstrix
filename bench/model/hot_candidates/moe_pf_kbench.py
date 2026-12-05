# SPDX-License-Identifier: GPL-3.0-only
"""Kernel bench of the FP8 expert GEMMs at prefill sizes
(strix::moe_gemm_fp8_raw, StrixFp8Experts above the decode sizes) on live
routings and activations; the engine's output is unchanged.

The arm's eager calls (scheduled batches, not warmup dummies) of moe_gemm_fp8_raw with at least `min_rows` (default
1024) activation rows are recorded for the first `layers` (default 3) MoE
layers of the first such prefill: activations, routing (sorted ids, expert
ids) and output, both GEMMs (w13 with the fused silu, w2 with the routing
weights). At undo, each recorded call is re-run under a CUDA graph (median of
5 replays) at every tile in `tiles` (`;`-separated `BMxBN`, default
64x128;128x128), the routing re-aligned to the tile's block_m from the
recorded one, and from each side library in `lib` (`;`-separated builds of
moe_gemm_fp8_raw, at the plugin's tile unless `lib_tiles`). `bf16=1` also
times strix::moe_gemm_bf16 on a bf16 copy of the layer's experts (the
dequantized weights; 1.5 GB per layer, freed after) as a reference for what
the bf16 WMMA path reaches on these shapes. One `HOTMOEP {json}` line per
call and kernel: ms, TFLOPS (2 x valid rows x N x K), max abs difference from
the recorded output.

    --arm kb=bench/model/hot_candidates/moe_pf_kbench.py:tiles=64x128;128x128,bf16=1 --workload prefill
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"tiles": None, "lib": None, "lib_tiles": None, "layers": None,
          "min_rows": None, "bf16": None}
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
    """The flat [num_valid] expert of each routed slot, from an aligned routing."""
    sid = sorted_ids[: int(num_post.item())].view(-1, bm)
    exp = expert_ids[: sid.size(0)].view(-1, 1).expand_as(sid)
    ok = sid < num_valid
    flat = torch.full((num_valid,), -1, dtype=torch.int32, device=sorted_ids.device)
    flat[sid[ok].long()] = exp[ok].to(torch.int32)
    return flat.view(-1, top_k)


def patch(tiles=None, lib=None, lib_tiles=None, layers=None, min_rows=None, bf16=None):
    import torch
    from hot_swap_ext import counted
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    ns = torch.ops.strix
    orig = ns.moe_gemm_fp8_raw
    floor = int(min_rows or 1024)
    max_layers = int(layers or 3)
    tile_list = _tiles(tiles, "64x128;128x128")
    libs = []
    for p in [p for p in str(lib or "").split(";") if p]:
        from _hip import load

        meta, packet, _ = load(p)
        libs.append((Path(p).stem, packet))
    lib_tile_list = _tiles(lib_tiles, "") if lib_tiles else None
    rec = []  # dicts of recorded calls
    state = {"rows": None, "w13": []}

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

    def wrapped(c, a, w, s, sorted_ids, expert_ids, num_post, tw, top_k, bm, bn, silu, act):
        res = orig(c, a, w, s, sorted_ids, expert_ids, num_post, tw, top_k, bm, bn, silu, act)
        if (dummy["depth"] or torch.cuda.is_current_stream_capturing()
                or (a.size(0) < floor and top_k > 1)):
            return res
        rows = a.size(0) if top_k > 1 else a.size(0) // 8
        if state["rows"] is None and top_k > 1:
            state["rows"] = rows
        if rows != state["rows"]:
            return res
        if top_k > 1 and len(state["w13"]) >= max_layers:
            return res
        if top_k == 1 and not any(r["w"] is w for r in rec) and len(
                [r for r in rec if r["top_k"] == 1]) >= len(state["w13"]):
            return res
        if top_k > 1:
            state["w13"].append(w.data_ptr())
        rec.append({"c": c.clone(), "a": a.clone(), "w": w, "s": s,
                    "sorted": sorted_ids.clone(), "experts": expert_ids.clone(),
                    "num_post": num_post.clone(), "tw": None if tw is None else tw.clone(),
                    "top_k": int(top_k), "bm": int(bm), "bn": int(bn), "silu": bool(silu),
                    "act": str(act)})
        return res

    ns.moe_gemm_fp8_raw = counted(wrapped, name="moe_gemm_fp8_raw[kbench]")

    def bench_one(r, idx):
        e, n, k = r["w"].shape
        top_k_route = 8
        num_valid = r["c"].size(0)
        topk = _topk_ids(torch, r["sorted"], r["experts"], r["num_post"], num_valid,
                         r["bm"], top_k_route)
        flops = 2.0 * num_valid * n * k
        kind = "w13" if r["silu"] else "w2"
        variants = []
        for bm, bn in tile_list:
            variants.append((f"builtin_{bm}x{bn}", orig, bm, bn))
        for name, packet in libs:
            for bm, bn in (lib_tile_list or [(r["bm"], r["bn"])]):
                variants.append((f"{name}_{bm}x{bn}", packet, bm, bn))
        for name, op, bm, bn in variants:
            out = torch.empty_like(r["c"])
            try:
                srt, exp, npost = moe_align_block_size(topk, bm, e)

                def run(op=op, out=out, srt=srt, exp=exp, npost=npost, bm=bm, bn=bn):
                    op(out, r["a"], r["w"], r["s"], srt, exp, npost, r["tw"], r["top_k"],
                       bm, bn, r["silu"], r["act"])

                ms = _graph_ms(torch, run)
                d = float((out.float() - r["c"].float()).abs().max())
                line = {"call": idx, "gemm": kind, "rows": num_valid, "n": n, "k": k,
                        "kernel": name, "ms": round(ms, 4),
                        "tflops": round(flops / ms / 1e9, 2), "maxdiff": d,
                        "ref_absmax": float(r["c"].float().abs().max())}
            except Exception as ex:
                torch.cuda.synchronize()
                line = {"call": idx, "gemm": kind, "kernel": name, "error": repr(ex)[:300]}
            print("HOTMOEP " + json.dumps(line), flush=True)
        if bf16:
            s = r["s"].float()
            deq = (r["w"].float().view(e, n // 128, 128, k // 128, 128)
                   * s.view(e, n // 128, 1, k // 128, 1)).view(e, n, k).to(torch.bfloat16)
            # The plugin's padded row pitch (moe_pad: K + 64 elements).
            wb = torch.empty((e, n, k + 64), dtype=torch.bfloat16, device=deq.device)[:, :, :k]
            wb.copy_(deq)
            del deq
            a = r["a"].to(torch.bfloat16)
            out = torch.empty(r["c"].shape, dtype=torch.bfloat16, device=a.device)
            for bm, bn in tile_list:
                try:
                    srt, exp, npost = moe_align_block_size(topk, bm, e)

                    def runb(bm=bm, bn=bn, srt=srt, exp=exp, npost=npost):
                        if r["silu"]:
                            ns.moe_gemm_bf16(out, a, wb, srt, exp, npost, None, r["top_k"],
                                             bm, bn, True, r["act"])
                        else:
                            ns.moe_gemm_bf16(out, a, wb, srt, exp, npost, r["tw"], 1, bm, bn)

                    ms = _graph_ms(torch, runb)
                    line = {"call": idx, "gemm": kind, "rows": num_valid, "kernel": f"bf16_{bm}x{bn}",
                            "ms": round(ms, 4), "tflops": round(flops / ms / 1e9, 2),
                            "maxdiff": float((out.float() - r["c"].float()).abs().max())}
                except Exception as ex:
                    torch.cuda.synchronize()
                    line = {"call": idx, "gemm": kind, "kernel": f"bf16_{bm}x{bn}",
                            "error": repr(ex)[:300]}
                print("HOTMOEP " + json.dumps(line), flush=True)
            del wb, a, out
            torch.cuda.empty_cache()

    def undo() -> None:
        ns.moe_gemm_fp8_raw = orig
        GPUModelRunner._dummy_run = orig_dummy
        torch.cuda.synchronize()
        for i, r in enumerate(rec):
            try:
                bench_one(r, i)
            except Exception as ex:
                torch.cuda.synchronize()
                print("HOTMOEP error " + repr(ex)[:300], flush=True)
        rec.clear()
        torch.cuda.empty_cache()

    return undo
