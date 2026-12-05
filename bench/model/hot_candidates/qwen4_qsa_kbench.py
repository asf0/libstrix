# SPDX-License-Identifier: GPL-3.0-only
"""Kernel bench of QSA decode variants on live Qwen4 / Flash-Next inputs, in the
engine (no second GPU job). The engine's output stays the baseline's: the
wrapper returns what the plugin's qsa_sparse_paged_attention returns.

On the first fp8 call below _MIN_ROWS rows of each (rows, context) bucket
(context: the largest selected position, rounded up to a power of two), the
call's own q, caches, selection and block table are taken, tiled to `rows`
query rows (default 1,4,5,8,16; a tiled row keeps its request), and each of

- vLLM's Triton kernel (the `orig` the plugin's wrapper closes over),
- every side library in `libs` (`;`-separated paths of qsa_decode_fp8 builds),

is timed under a CUDA graph of `reps` back-to-back calls (median of 5
replays, us per call) and compared with an fp32 torch reference of the same
e4m3 values (max / mean abs error). One `HOTQSA {json}` line per bucket and
row count. `splits=8,16,...`: every library also at each forced split count
(`<lib>@<n>`; needs a build with -DQSA_DEC8_SPLITS_ENV, which reads
STRIX_QSA_DEC8_SPLITS on the host side of each launch). Run it as an arm with --workload decode and the depths / batches
to bench; its own speed numbers mean nothing (it stalls the step it benches).

Under FULL graphs decode QSA runs only while a graph is captured. The wrapper
then keeps the captured call's static inputs, and if no eager decode call was
benched by the time the arm is undone, `undo` benches row 0 of the widest one:
those buffers hold the last replayed decode step (`"source": "captured"`).

    --arm kb=bench/model/hot_candidates/qwen4_qsa_kbench.py:libs=/work/.../a.so;/work/.../b.so
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"libs": None, "rows": None, "reps": None, "buckets": None, "splits": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True


def _bench(torch, fn, reps):
    """us per call of fn() under a CUDA graph of `reps` calls (median of 5)."""
    fn()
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
    return sorted(times)[2]


def patch(libs=None, rows=None, reps=None, buckets=None, splits=None):
    import os

    import torch
    from _hip import load
    from hot_swap_ext import counted
    from qwen4_qsa import reference, triton_kernel
    from strix_vllm import qwen4_exp as qe
    from vllm.models.qwen4_exp.amd.ops import qsa

    paths = [p for p in (libs or "").split(";") if p]
    packets = []
    for p in paths:
        meta, packet, _ = load(p)
        packets.append((Path(p).stem, meta.get("defines"), packet))
    row_counts = [int(r) for r in str(rows or "1,4,5,8,16").replace("|", ",").split(",")]
    reps = int(reps or 20)
    max_buckets = int(buckets or 16)
    split_counts = [int(x) for x in str(splits or "").replace("|", ",").split(",") if x]
    triton = triton_kernel()
    wrapper = qsa.qsa_sparse_paged_attention
    seen = set()
    captured = {}  # rows -> the static inputs of a call made during capture

    def tile(x, n):
        r = x.shape[0]
        return x.repeat((n + r - 1) // r, *([1] * (x.dim() - 1)))[:n].contiguous()

    def bench_call(q, k, v, idx, bt, t2r, from_capture=False):
        live = q.shape[0]
        ctx = int(idx.max()) + 1
        if ctx < 64:  # profiling and warmup calls
            return
        bucket = 1 << max(0, (ctx - 1).bit_length())
        key = (live, bucket)
        if key in seen or len(seen) >= max_buckets:
            return
        seen.add(key)
        t2r = t2r.to(torch.int32)
        source = "captured" if from_capture else "eager"
        for n in row_counts:
            qn, idxn, t2rn = tile(q, n), tile(idx, n), tile(t2r, n)
            multi = bt.shape[0] > 1
            ref = reference(qn, k, v, idxn, bt, t2rn if multi else None)
            rec = {"source": source, "live_rows": live, "ctx": ctx, "rows": n,
                   "heads": q.shape[1],
                   "sel_max": int((idxn >= 0).sum(1).max()), "reps": reps, "kernels": {}}
            out_t = torch.empty_like(qn)

            def run_t(qn=qn, idxn=idxn, t2rn=t2rn, out_t=out_t):
                triton(qn, k, v, idxn, bt, t2rn, out_t)

            variants = [("triton", None, run_t, out_t, None)]
            for name, defines, packet in packets:
                for sc in [None, *split_counts]:
                    out_s = torch.empty_like(qn)

                    def run_s(packet=packet, out_s=out_s, qn=qn, idxn=idxn, t2rn=t2rn,
                              multi=multi):
                        packet(out_s, qn, k, v, idxn, bt, t2rn if multi else None)

                    label = name if sc is None else f"{name}@{sc}"
                    variants.append((label, defines, run_s, out_s, sc))
            for name, defines, fn, out, sc in variants:
                r = {"defines": defines, "splits": sc}
                if sc is None:
                    os.environ.pop("STRIX_QSA_DEC8_SPLITS", None)
                else:
                    os.environ["STRIX_QSA_DEC8_SPLITS"] = str(sc)
                try:
                    r["us"] = round(_bench(torch, fn, reps), 2)
                except Exception as e:  # capture refused: eager events instead
                    torch.cuda.synchronize()
                    r["graph_error"] = repr(e)[:200]
                    a = torch.cuda.Event(enable_timing=True)
                    b = torch.cuda.Event(enable_timing=True)
                    a.record()
                    for _ in range(reps):
                        fn()
                    b.record()
                    b.synchronize()
                    r["us_eager"] = round(a.elapsed_time(b) * 1000.0 / reps, 2)
                fn()
                os.environ.pop("STRIX_QSA_DEC8_SPLITS", None)
                err = (out.float() - ref).abs()
                r["max_err"] = float(err.max())
                r["mean_err"] = float(err.mean())
                rec["kernels"][name] = r
            rec["ref_absmax"] = float(ref.abs().max())
            print("HOTQSA " + json.dumps(rec), flush=True)
        torch.cuda.synchronize()

    def qsa_sparse_paged_attention(q, k_cache, v_cache, logical_indices, block_table,
                                   token_to_req, out=None, **kw):
        res = wrapper(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                      out, **kw)
        small = k_cache.dtype in qe._FP8 and q.shape[0] < qe._MIN_ROWS
        if small and torch.cuda.is_current_stream_capturing():
            captured[q.shape[0]] = (q, k_cache, v_cache, logical_indices, block_table,
                                    token_to_req)
        elif small:
            try:
                bench_call(q, k_cache, v_cache, logical_indices, block_table, token_to_req)
            except Exception as e:  # never fail the engine's step
                torch.cuda.synchronize()
                print("HOTQSA error " + repr(e)[:500], flush=True)
        return res

    qsa.qsa_sparse_paged_attention = counted(qsa_sparse_paged_attention,
                                             "qsa_sparse_paged_attention")

    def undo() -> None:
        qsa.qsa_sparse_paged_attention = wrapper
        if seen or not captured:
            return
        q, k, v, idx, bt, t2r = captured[max(captured)]
        try:
            bench_call(q[:1], k, v, idx[:1], bt, t2r[:1], from_capture=True)
        except Exception as e:
            torch.cuda.synchronize()
            print("HOTQSA error " + repr(e)[:500], flush=True)

    return undo
