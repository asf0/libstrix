# SPDX-License-Identifier: GPL-3.0-only
"""GPU time of every torch.ops.strix op in eager calls (prefill), from CUDA
events around each call; the engine's output is unchanged.

Every op of the torch.ops.strix namespace with a CUDA kernel is wrapped at
the dispatcher (_override.py: the wrapper runs the built-in kernel it
replaces), so every caller is seen: Python, the C++ dispatch layer in
_C.so, Inductor's generated code. Calls inside graph capture, in the model runner's warmup _dummy_run, or whose
first tensor argument has fewer than `min_rows` (default 512) rows are not
timed. At undo, one `HOTOPT {json}` line per (op, first-argument rows):
calls and total ms (divide by the prefills timed: the correctness pass and
each round's). Every `strix::*` CUDA op is counted (REACH_OPTIONAL: any one
op running is enough), so the guard works on every model and dtype; extra
`ns=` namespaces stay uncounted.

`ns=_moe_C;_C` times the CUDA ops of more namespaces the same way
(vLLM's top-k, moe_align_block_size, moe_sum, ...), uncounted.

    --arm t=bench/model/hot_candidates/strix_optime.py --workload prefill
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"min_rows": None, "ns": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True
REACH_OPTIONAL = ("a checkpoint runs some strix op; "
                  "the guard asks that at least one ran")


def patch(min_rows=None, ns=None):
    import torch
    from _override import Override
    from hot_swap_ext import counted
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    floor = int(min_rows or 512)
    ov = Override("strix", "CUDA")
    names = sorted(n.split("::", 1)[1] for n in torch._C._dispatch_get_all_op_names()
                   if n.startswith("strix::") and "." not in n)
    # More namespaces (`ns=_moe_C;_C`): their CUDA ops timed too, uncounted.
    extra = []
    for space in [x for x in (ns or "").split(";") if x]:
        o = Override(space, "CUDA")
        for q in sorted(n for n in torch._C._dispatch_get_all_op_names()
                        if n.startswith(space + "::") and "." not in n):
            op = q.split("::", 1)[1]
            if o.has_kernel(op):
                extra.append((o, op))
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

    for n in names:
        if not ov.has_kernel(n):
            continue

        def timed(_op, *args, _n=n, **kw):
            if dummy["depth"] or torch.cuda.is_current_stream_capturing():
                return _op(*args, **kw)
            # The largest leading dim among the first three tensors (the
            # output buffer comes first for some ops).
            r = 0
            for a in args[:3]:
                if isinstance(a, torch.Tensor) and a.dim() >= 1 and a.shape[0] > r:
                    r = int(a.shape[0])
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

        ov.wrap(n, counted(timed, name=f"strix.{n}"))

    for o, op in extra:
        def timed_x(_op, *args, _n=f"{o.namespace}.{op}", **kw):
            if dummy["depth"] or torch.cuda.is_current_stream_capturing():
                return _op(*args, **kw)
            r = 0
            for a in args[:3]:
                if isinstance(a, torch.Tensor) and a.dim() >= 1 and a.shape[0] > r:
                    r = int(a.shape[0])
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

        o.wrap(op, timed_x, count=False)

    def undo():
        for o in {id(o): o for o, _ in extra}.values():
            o.undo()
        ov.undo()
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
