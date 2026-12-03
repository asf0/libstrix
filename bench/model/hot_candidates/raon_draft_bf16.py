# SPDX-License-Identifier: GPL-3.0-only
"""Control: the DFlash 2 draft's own linears without their dense_w8 copies.

dense_w8 decides once per process, so on Raon-1-mini (ARCH_GATED) the
draft's linears (5 layers' qkv / o / gate_up / down / conv kernel
projections, fc, selector projection) read int8 copies too. This arm sends
the calls on those copies to the bf16 GEMM instead, to measure what int8
gives the draft (speed and acceptance; the target and the shared LM head
keep int8). It patches the module globals dense_w8's registered op looks up
at call time (skinny_ok, stream_ok), so the compiled draft needs no
recompile, only the recapture hot_ab does for every arm.

    --arm draft_bf16=bench/model/hot_candidates/raon_draft_bf16.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _runner import draft_model, model_runner

PARAMS = {"fc": True, "layers": True}


def patch(fc=True, layers=True):
    from hot_swap_ext import counted
    from strix_vllm import dense_w8

    model = draft_model()
    target_ptrs = {p.data_ptr() for p in model_runner().model.parameters()}
    hide: set[int] = set()
    for name, mod in model.named_modules():
        w8 = getattr(mod, "_strix_w8", None)
        if w8 is None or mod.weight.data_ptr() in target_ptrs:
            continue  # no copy, or shared with the target (the LM head)
        is_fc = name.endswith("fc")
        if (is_fc and fc) or (not is_fc and layers):
            hide.add(w8[0].data_ptr())
    if not hide:
        raise RuntimeError("raon_draft_bf16: no draft layer has a dense_w8 copy")
    old = dense_w8.skinny_ok, dense_w8.stream_ok

    def skinny_ok(rows, w_q):
        if w_q.data_ptr() in hide:
            return False
        return old[0](rows, w_q)

    def stream_ok(rows, w_q, group):
        if w_q.data_ptr() in hide:
            return False
        return old[1](rows, w_q, group)

    dense_w8.skinny_ok = counted(skinny_ok, name="dense_w8.skinny_ok(draft bf16)")
    dense_w8.stream_ok = stream_ok

    def undo():
        dense_w8.skinny_ok, dense_w8.stream_ok = old

    return undo
