# SPDX-License-Identifier: GPL-3.0-only
"""Prefill GPU time outside torch.ops.strix (the engine's output is
unchanged): CUDA events around

- vllm.model_executor.layers.utils.rocm_unquantized_gemm_impl, the bf16
  GEMM of unquantized linears at prefill (dense_w8's op hands rows past its
  int8 range to it): key ("gemm", M, N, K), with TFLOPS;
- every Triton kernel launch (triton JITFunction.run): key ("triton",
  kernel name, first tensor's rows).

Calls inside graph capture, in the model runner's warmup _dummy_run, or with
fewer than `min_rows` rows (default 512) are not timed. At undo one
`HOTPF {json}` line per key: calls, total ms (divide by the prefills timed).

    --arm p=bench/model/hot_candidates/prefill_gemm_time.py --workload prefill
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"min_rows": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True


def patch(min_rows=None):
    import torch
    from hot_swap_ext import counted
    from triton.runtime.jit import JITFunction
    from vllm.model_executor.layers import utils as lu
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    floor = int(min_rows or 512)
    events = []
    dummy = {"depth": 0}
    orig_dummy = GPUModelRunner._dummy_run

    def _dummy_run(self, *a, **kw):
        dummy["depth"] += 1
        try:
            return orig_dummy(self, *a, **kw)
        finally:
            dummy["depth"] -= 1

    def skip(rows):
        return dummy["depth"] or rows < floor or torch.cuda.is_current_stream_capturing()

    orig_gemm = lu.rocm_unquantized_gemm_impl

    def gemm(x, weight, bias=None, *a, **kw):
        m = x.numel() // x.shape[-1]
        if skip(m):
            return orig_gemm(x, weight, bias, *a, **kw)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        out = orig_gemm(x, weight, bias, *a, **kw)
        e1.record()
        events.append((("gemm", m, weight.shape[0], weight.shape[1]), e0, e1))
        return out

    orig_run = JITFunction.run

    def run(self, *args, **kw):
        rows = 0
        for a in args:
            if isinstance(a, torch.Tensor) and a.dim() >= 1:
                rows = int(a.shape[0])
                break
        if skip(rows):
            return orig_run(self, *args, **kw)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        out = orig_run(self, *args, **kw)
        e1.record()
        name = getattr(getattr(self, "fn", None), "__name__", None) or str(self)
        events.append((("triton", name, rows), e0, e1))
        return out

    GPUModelRunner._dummy_run = _dummy_run
    lu.rocm_unquantized_gemm_impl = counted(gemm, name="rocm_unquantized_gemm_impl")
    JITFunction.run = run

    def undo():
        lu.rocm_unquantized_gemm_impl = orig_gemm
        JITFunction.run = orig_run
        GPUModelRunner._dummy_run = orig_dummy
        torch.cuda.synchronize()
        acc = defaultdict(lambda: [0, 0.0])
        for k, e0, e1 in events:
            a = acc[k]
            a[0] += 1
            a[1] += e0.elapsed_time(e1)
        for k, (calls, ms) in sorted(acc.items(), key=lambda kv: -kv[1][1]):
            rec = {"key": list(k), "calls": calls, "ms": round(ms, 3)}
            if k[0] == "gemm":
                rec["tflops"] = round(2.0 * k[1] * k[2] * k[3] * calls / (ms * 1e-3) / 1e12, 1)
            print("HOTPF " + json.dumps(rec), flush=True)
        events.clear()

    return undo
