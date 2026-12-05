# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4-35B-A3B prefill bf16 GEMMs that hipBLASLt runs far below peak
(HOTPF: HC down 272 x 8192 at 14-19 TFLOPS, shared expert down 2048 x 512 and
the router 256 x 2048 at 9-11), against cheap reformulations, under CUDA
graphs (median of 5 replays of `reps` calls, ms per call; the engine's output
is unchanged):

- `linear`: F.linear(x, w) as rocm_unquantized_gemm_impl runs it;
- `padN`: w padded with zero rows to N rounded up to `pad` (64, 128, 256);
- `wt`: torch.mm(w, x.t()).t() (the transposed problem), and `wtc` the same
  made contiguous; `wt_diff`: max |wt - linear| relative to max |linear|;
- `nn`: torch.mm(x, wT) with wT = w.t().contiguous() made once (the weight
  stored K-major), `nn_diff` likewise;
- `linp` / `nnp`: the same with the weight's rows padded by 64 elements (the
  live checkpoints' bf16 copies have a K + 64 pitch).

One `HOTPFK {json}` line per (shape, rows) with TFLOPS.

    --arm k=bench/model/hot_candidates/qwen4_pf_gemm_kbench.py:rows=2048;8192
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"rows": None, "reps": None}
RECAPTURE_ONLY = True
SHAPES = [(272, 8192), (2048, 512), (256, 2048), (2048, 4096), (1024, 2048), (64, 2048),
          (12288, 2048), (9216, 2048), (640, 2048)]


def _ms(torch, fn, reps):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode="thread_local"):
        for _ in range(reps):
            fn()
    t = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        t.append(a.elapsed_time(b) / reps)
    del g
    return sorted(t)[2]


def patch(rows=None, reps=None):
    import torch
    import torch.nn.functional as F

    reps = int(reps or 10)
    for m in [int(x) for x in str(rows or "2048;8192").replace("|", ";").split(";") if x]:
        for n, k in SHAPES:
            rec = {"m": m, "n": n, "k": k}
            try:
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
                fl = 2.0 * m * n * k / 1e9
                t = _ms(torch, lambda: F.linear(x, w), reps)
                rec["linear"] = [round(t, 4), round(fl / t, 1)]
                for pad in (64, 128, 256):
                    np_ = (n + pad - 1) // pad * pad
                    if np_ == n:
                        continue
                    wp = torch.zeros(np_, k, device="cuda", dtype=torch.bfloat16)
                    wp[:n] = w
                    t = _ms(torch, lambda: F.linear(x, wp)[:, :n], reps)
                    rec[f"pad{pad}"] = [round(t, 4), round(fl / t, 1)]
                t = _ms(torch, lambda: torch.mm(w, x.t()).t(), reps)
                rec["wt"] = [round(t, 4), round(fl / t, 1)]
                t = _ms(torch, lambda: torch.mm(w, x.t()).t().contiguous(), reps)
                rec["wtc"] = [round(t, 4), round(fl / t, 1)]
                ref = F.linear(x, w).float()
                wT = w.t().contiguous()
                t = _ms(torch, lambda: torch.mm(x, wT), reps)
                rec["nn"] = [round(t, 4), round(fl / t, 1)]
                wp = torch.empty(n, k + 64, device="cuda", dtype=torch.bfloat16)[:, :k]
                wp.copy_(w)
                t = _ms(torch, lambda: F.linear(x, wp), reps)
                rec["linp"] = [round(t, 4), round(fl / t, 1)]
                wTp = torch.empty(k, n + 64, device="cuda", dtype=torch.bfloat16)[:, :n]
                wTp.copy_(wT)
                t = _ms(torch, lambda: torch.mm(x, wTp), reps)
                rec["nnp"] = [round(t, 4), round(fl / t, 1)]
                rec["nn_diff"] = round(float((torch.mm(x, wT).float() - ref).abs().max()
                                             / ref.abs().max()), 6)
                rec["wt_diff"] = round(float((torch.mm(w, x.t()).t().float() - ref).abs().max()
                                             / ref.abs().max()), 6)
            except Exception as e:
                torch.cuda.synchronize()
                rec["error"] = repr(e)[:300]
            print("HOTPFK " + json.dumps(rec), flush=True)
    torch.cuda.synchronize()

    def undo() -> None:
        pass

    return undo
