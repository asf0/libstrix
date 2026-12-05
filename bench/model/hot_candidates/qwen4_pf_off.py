# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4-35B-A3B prefill: the plugin's hc_prefill_mix and dense_kmajor turned
off in a running engine, the control for measuring both on one image.

- hc_prefill_mix: `strix_vllm.qwen4_exp._HC_PF_OP` set to None, so the
  strix_hc_combine_and_mix op runs the chain for prefill rows again;
- dense_kmajor: every K-major dense_w8 weight (dense_w8._KMAJOR_SHAPES,
  strides (1, N)) copied back to row-major in place (`.data`), and back to
  K-major at undo.

`hc=0` / `kmajor=0` keeps that one on.

    --arm off=bench/model/hot_candidates/qwen4_pf_off.py --workload prefill
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"hc": None, "kmajor": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True


def patch(hc=None, kmajor=None):
    import torch
    from hot_swap_ext import counted
    import strix_vllm.qwen4_exp as qe
    from strix_vllm import dense_w8

    from _runner import model_runner

    undo_steps = []
    if str(hc if hc is not None else 1) != "0":
        op = qe._HC_PF_OP
        qe._HC_PF_OP = None
        undo_steps.append(lambda: setattr(qe, "_HC_PF_OP", op))
        # The counted hook: the chain now runs for prefill rows.
        orig = qe._hc_cam_chain
        qe._hc_cam_chain = counted(orig, "qwen4_exp._hc_cam_chain")
        undo_steps.append(lambda: setattr(qe, "_hc_cam_chain", orig))
    if str(kmajor if kmajor is not None else 1) != "0":
        moved = []
        for m in model_runner().model.modules():
            w = getattr(m, "weight", None)
            if (isinstance(w, torch.Tensor) and getattr(m, "_strix_w8", None) is not None
                    and tuple(w.shape) in dense_w8._KMAJOR_SHAPES
                    and w.stride() == (1, w.shape[0])):
                old = w.data
                w.data = old.contiguous()
                dense_w8._BY_WEIGHT[w.data_ptr()] = m._strix_w8
                moved.append((w, old))

        def back():
            for w, old in moved:
                dense_w8._BY_WEIGHT.pop(w.data_ptr(), None)
                old.copy_(w.data)
                w.data = old

        undo_steps.append(back)
        print(f"HOTPFOFF row-major weights: {len(moved)}", flush=True)

    def undo():
        for f in reversed(undo_steps):
            f()

    return undo
