# SPDX-License-Identifier: GPL-3.0-only
"""GPU time of every torch.ops.strix op in eager calls (prefill), from CUDA
events around each call; the engine's output is unchanged.

Every op of the torch.ops.strix namespace that its callers look up at call
time is wrapped (a caller holding a reference taken at import is not seen).
Calls inside graph capture, in the model runner's warmup _dummy_run, or whose
first tensor argument has fewer than `min_rows` (default 512) rows are not
timed. At undo, one `HOTOPT {json}` line per (op, first-argument rows):
calls and total ms (divide by the prefills timed: the correctness pass and
each round's). The arm counts w8a8_wmma_gemm, moe_gemm_bf16 and
moe_gemm_fp8_raw for the EAGER_ONLY check, so it runs on int8, bf16 and FP8
checkpoints.

    --arm t=bench/model/hot_candidates/strix_optime.py --workload prefill
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"min_rows": None}
_COUNTED = ("w8a8_wmma_gemm", "moe_gemm_bf16", "moe_gemm_fp8_raw")
RECAPTURE_ONLY = True
EAGER_ONLY = True


def patch(min_rows=None):
    import torch
    from hot_swap_ext import counted
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    floor = int(min_rows or 512)
    ns = torch.ops.strix
    names = [n for n in dir(ns) if not n.startswith("_")]
    events = []
    dummy = {"depth": 0}
    orig_dummy = GPUModelRunner._dummy_run

    def _dummy_run(self, *a, **kw):
        dummy["depth"] += 1
        try:
            return orig_dummy(self, *a, **kw)
        finally:
            dummy["depth"] -= 1

    GPUModelRunner._dummy_run = _dummy_run
    saved = {}

    def rows_of(args):
        for a in args:
            if isinstance(a, torch.Tensor) and a.dim() >= 1:
                return int(a.shape[0]), tuple(a.shape)
        return 0, ()

    for n in names:
        try:
            op = getattr(ns, n)
        except Exception:
            continue
        if not isinstance(op, torch._ops.OpOverloadPacket):
            continue
        saved[n] = op

        def timed(*args, _op=op, _n=n, **kw):
            if dummy["depth"] or torch.cuda.is_current_stream_capturing():
                return _op(*args, **kw)
            # The largest leading dim among the first three tensors (the
            # output buffer comes first for some ops).
            r, shape = 0, ()
            for a in args[:3]:
                if isinstance(a, torch.Tensor) and a.dim() >= 1 and a.shape[0] > r:
                    r, shape = int(a.shape[0]), tuple(a.shape)
            if r < floor:
                return _op(*args, **kw)
            a_ev = torch.cuda.Event(enable_timing=True)
            b_ev = torch.cuda.Event(enable_timing=True)
            a_ev.record()
            res = _op(*args, **kw)
            b_ev.record()
            if len(events) < 400_000:
                events.append((_n, r, a_ev, b_ev))
            return res

        # Counted (the EAGER_ONLY check) on the GEMMs some prefill always runs.
        w = counted(timed, name=f"strix.{n}") if n in _COUNTED else timed
        # Callers that take an overload (`torch.ops.strix.op.default`).
        w.default = w
        setattr(ns, n, w)

    def undo():
        for n, op in saved.items():
            setattr(ns, n, op)
        GPUModelRunner._dummy_run = orig_dummy
        torch.cuda.synchronize()
        acc = defaultdict(lambda: [0, 0.0])
        for n, r, a_ev, b_ev in events:
            x = acc[(n, r)]
            x[0] += 1
            x[1] += a_ev.elapsed_time(b_ev)
        for (n, r), (calls, ms) in sorted(acc.items(), key=lambda kv: (kv[0][1], -kv[1][1])):
            print("HOTOPT " + json.dumps({"op": n, "rows": r, "calls": calls,
                                          "ms": round(ms, 3)}), flush=True)
        events.clear()

    return undo
