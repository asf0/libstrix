# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4-35B-A3B decode glue under CUDA graphs (the engine's output is
unchanged): the small kernels around the GEMVs and experts, per call, on
inputs of the decode shapes (rows = batch).

Timed, each as a graph of `reps` back-to-back calls (median of 5 replays,
us per call):

- `empty`: an empty HIP kernel (torch.ops.strix has none: a 1-element add),
  the floor of one launch inside a graph;
- `hc_combine_norm`, `hc_silu`, `hc_gate_mix`: the fork's decode HC Triton
  kernels at [rows, 8192] / [rows, 272];
- `moe_sum`: vLLM's moe_sum of [rows, 8, 2048];
- `moe_align`: vllm moe_align_block_size(topk_ids [rows, 8], block_m, 256) at
  the bf16 expert path's block_m (strix_vllm.moe.bf16_blocks): the bf16
  checkpoint runs it per MoE layer, FP8 and W8A8 do not;
- `topk_cast`: topk_weights.reshape(-1).to(float32) as the expert paths do.

One `HOTGLUE {json}` line per row count.

    --arm g=bench/model/hot_candidates/qwen4_glue_kbench.py:rows=1;4 --workload decode
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"rows": None, "reps": None}
RECAPTURE_ONLY = True


def _us(torch, fn, reps):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        for _ in range(reps):
            fn()
    times = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000.0 / reps)
    del g
    return round(sorted(times)[2], 2)


def patch(rows=None, reps=None):
    import torch
    from hot_swap_ext import counted
    from strix_vllm import dense_w8
    from strix_vllm.moe import bf16_blocks
    from vllm import _custom_ops as cops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.models.qwen4_exp.amd.ops import hc

    reps = int(reps or 50)
    dev = "cuda"
    for r in [int(x) for x in str(rows or "1;4").replace("|", ";").split(";") if x]:
        rec = {"rows": r}
        try:
            one = torch.zeros(1, device=dev)
            rec["empty"] = _us(torch, lambda: one.add_(1.0), reps)
            res = torch.randn(r, 8192, device=dev, dtype=torch.bfloat16)
            blk = torch.randn(r, 2048, device=dev, dtype=torch.bfloat16)
            down = torch.randn(r, 272, device=dev, dtype=torch.bfloat16)
            inj = down[:, 256:260]
            nw = torch.randn(8192, device=dev, dtype=torch.bfloat16) * 0.1
            rec["hc_combine_norm"] = _us(
                torch, lambda: hc._hc_combine_norm(res, blk, inj, nw, 1e-6, 4), reps)
            low = down[:, :256]
            rec["hc_silu"] = _us(torch, lambda: hc._hc_silu(low, 4), reps)
            gate = torch.randn(r, 8192, device=dev, dtype=torch.bfloat16)
            rec["hc_gate_mix"] = _us(torch, lambda: hc._hc_gate_mix(res, gate, 4), reps)
            src = torch.randn(r, 8, 2048, device=dev, dtype=torch.bfloat16)
            dst = torch.empty(r, 2048, device=dev, dtype=torch.bfloat16)
            rec["moe_sum"] = _us(torch, lambda: cops.moe_sum(src, dst), reps)
            ids = torch.stack([torch.randperm(256, device=dev)[:8] for _ in range(r)]).to(torch.int32)
            bm = bf16_blocks(r, 8, 256)[0]
            rec["moe_align_bm"] = bm
            rec["moe_align"] = _us(torch, lambda: moe_align_block_size(ids, bm, 256), reps)
            tw = torch.rand(r, 8, device=dev, dtype=torch.float32)
            rec["topk_cast"] = _us(torch, lambda: tw.reshape(-1).to(torch.float32).contiguous(), reps)
            twb = torch.rand(r, 8, device=dev, dtype=torch.bfloat16)
            rec["topk_cast_bf16"] = _us(torch, lambda: twb.reshape(-1).to(torch.float32), reps)
        except Exception as e:
            torch.cuda.synchronize()
            rec["error"] = repr(e)[:300]
        print("HOTGLUE " + json.dumps(rec), flush=True)
    torch.cuda.synchronize()

    orig = dense_w8.skinny_ok
    dense_w8.skinny_ok = counted(orig, name="dense_w8.skinny_ok")

    def undo() -> None:
        dense_w8.skinny_ok = orig

    return undo
