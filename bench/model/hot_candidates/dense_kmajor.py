# SPDX-License-Identifier: GPL-3.0-only
"""bf16 prefill GEMMs of unquantized linears on a K-major copy of the weight
(torch.mm(x, wT), wT = w.t().contiguous()) for the (N, K) shapes where
hipBLASLt's pick for that layout beats F.linear's (qwen4_pf_gemm_kbench `nn`).
dense_w8's op hands rows past its int8 range to
vllm.model_executor.layers.utils.rocm_unquantized_gemm_impl, looked up at
call time, so the swap is a module attribute (eager calls only). The copies
are made at the first call of each weight (extra memory until undo).

- `shapes`: `;`-separated NxK (default 2048x512;12288x2048;9216x2048;640x2048).
- `min_rows`: rows from which the copy is used (default 1).
- `check=N`: the first N calls with at least 512 rows also compare against F.linear: one
  `HOTKMJ {json}` line each at undo (max |diff| / max |ref|).

    --arm km=bench/model/hot_candidates/dense_kmajor.py --workload prefill
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"shapes": None, "min_rows": None, "check": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True


def patch(shapes=None, min_rows=None, check=None):
    import torch
    import torch.nn.functional as F
    from hot_swap_ext import counted
    import vllm.model_executor.layers.utils as u

    want = {tuple(int(v) for v in s.split("x"))
            for s in str(shapes or "2048x512;12288x2048;9216x2048;640x2048").split(";") if s}
    lo = int(min_rows or 1)
    left = [int(check or 0)]
    copies, recs = {}, []
    orig = u.rocm_unquantized_gemm_impl

    def gemm(x, weight, bias=None):
        if (bias is not None or tuple(weight.shape) not in want or x.dim() != 2
                or x.size(0) < lo or torch.cuda.is_current_stream_capturing()):
            return orig(x, weight, bias)
        key = (weight.data_ptr(), tuple(weight.shape), weight.stride())
        wT = copies.get(key)
        if wT is None:
            wT = copies[key] = weight.t().contiguous()
        out = torch.mm(x, wT)
        if left[0] > 0 and x.size(0) >= 512:
            left[0] -= 1
            ref = F.linear(x.float(), weight.float())
            cur = orig(x, weight, bias).float()
            s = float(ref.abs().max()) or 1.0
            recs.append({"n": weight.shape[0], "k": weight.shape[1], "rows": x.size(0),
                         "x_stride": list(x.stride()), "w_stride": list(weight.stride()),
                         "new_vs_cur": round(float((out.float() - cur).abs().max()) / s, 6),
                         "new_rel": round(float((out.float() - ref).abs().max()) / s, 6),
                         "cur_rel": round(float((cur - ref).abs().max()) / s, 6)})
        return out

    u.rocm_unquantized_gemm_impl = counted(gemm, "rocm_unquantized_gemm_impl")

    def undo():
        u.rocm_unquantized_gemm_impl = orig
        print("HOTKMJ " + json.dumps({"copies": len(copies),
                                      "gb": round(sum(c.numel() * 2 for c in copies.values())
                                                  / 2**30, 3)}), flush=True)
        for r in recs:
            print("HOTKMJ " + json.dumps(r), flush=True)
        copies.clear()

    return undo
