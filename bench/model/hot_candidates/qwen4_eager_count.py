# SPDX-License-Identifier: GPL-3.0-only
"""Which layer bodies run outside the captured graphs, per batch size, and
their host time; the engine's output is unchanged.

Counts the calls of Qwen4ExpQSAAttention._run_qsa,
QwenGatedDeltaNetAttention._forward_core and MoERunner._forward_impl made
while no graph is captured (eager: prefill, or decode batches the graphs do
not cover), by row count, with the host seconds spent in them, and the
model runner's _dummy_run calls separately (warmups). At undo one
`HOTEAGER {json}` line per (body, rows): calls, host ms per call. Run with
--workload decode.
"""
import json
import time
from collections import defaultdict

PARAMS = {}
RECAPTURE_ONLY = True


def _rows(args):
    import torch

    for a in args:
        if isinstance(a, torch.Tensor) and a.dim() >= 1:
            return int(a.shape[0])
    return -1


def patch():
    import torch
    from hot_swap_ext import counted
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    stats = defaultdict(lambda: [0, 0.0])
    dummy = {"d": 0}
    targets = [(Qwen4ExpQSAAttention, "_run_qsa"), (QwenGatedDeltaNetAttention, "_forward_core"),
               (MoERunner, "_forward_impl")]
    saved = []
    for cls, m in targets:
        orig = getattr(cls, m)

        def w(self, *a, _o=orig, _n=f"{cls.__name__}.{m}", **kw):
            if torch.cuda.is_current_stream_capturing():
                return _o(self, *a, **kw)
            t = time.perf_counter()
            r = _o(self, *a, **kw)
            s = stats[(_n, _rows(a), bool(dummy["d"]))]
            s[0] += 1
            s[1] += time.perf_counter() - t
            return r

        saved.append((cls, m, vars(cls).get(m)))
        setattr(cls, m, counted(w, name=f"eager.{cls.__name__}.{m}"))
    orig_dummy = GPUModelRunner._dummy_run

    def _dummy_run(self, *a, **kw):
        dummy["d"] += 1
        try:
            return orig_dummy(self, *a, **kw)
        finally:
            dummy["d"] -= 1

    GPUModelRunner._dummy_run = _dummy_run

    def undo() -> None:
        GPUModelRunner._dummy_run = orig_dummy
        for cls, m, o in saved:
            if o is None:
                delattr(cls, m)
            else:
                setattr(cls, m, o)
        for (name, rows, dm), (n, sec) in sorted(stats.items()):
            print("HOTEAGER " + json.dumps({"body": name, "rows": rows, "dummy": dm, "calls": n,
                                            "host_ms_per_call": round(sec * 1e3 / n, 3)}),
                  flush=True)

    return undo
