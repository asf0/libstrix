# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4-35B-A3B (qwen4_exp, GQA 8): QSA sparse attention on the strix kernels
instead of vLLM's Triton kernel, from side libraries that take GQA 8.

The plugin's qsa_rows wrapper (strix_vllm.qwen4_exp) takes a strix kernel only
when `_rows_shape_ok` passes, which in the image asks for GQA 12
(Flash-Next). This candidate points the strix ops it is given at side
libraries (bench/model/hot_hip_build.py) and lets `_rows_shape_ok` pass GQA 8
on the paths those ops serve:

- `decode`: qsa_decode_fp8 (fp8 batches below _MIN_ROWS: decode, verify);
- `rows`: qsa_rows_attn_bf16 and `union`: qsa_union_attn_bf16 (prefill of
  _MIN_ROWS rows and more; give both, the hook picks per chunk).

A path without its library keeps vLLM's kernel. Everything runs inside the
opaque `vllm::qwen4_exp_qsa_with_output` op, outside the torch.compile trace
(RECAPTURE_ONLY), and under the engine's PIECEWISE graphs between the captured
pieces (0 calls during capture), so the arm is checked on its eager calls
(EAGER_ONLY). Time decode arms with --workload decode, prefill arms with
--workload prefill.

`check=N`: the first N eager calls of each swapped op (calls made while a
graph is captured are skipped) also run vLLM's Triton kernel
and an fp32 torch reference (the same e4m3 values, every selected token; at
most 64 sampled rows), and print one `HOTQSA` line each with the max / mean
abs error of both against the reference; the strix output is returned.

    python bench/model/hot_hip_build.py --op qsa_decode_fp8
    python bench/model/hot_hip_build.py --op qsa_rows_attn_bf16
    python bench/model/hot_hip_build.py --op qsa_union_attn_bf16 --extra-src csrc/attn/qsa_kv_to_f16.hip
    --arm g8=bench/model/hot_candidates/qwen4_qsa.py:decode=/work/profiles/hot-ab/hip/<lib>.so
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"decode": None, "rows": None, "union": None, "check": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True
OPS = {"decode": "qsa_decode_fp8", "rows": "qsa_rows_attn_bf16", "union": "qsa_union_attn_bf16"}


def reference(q, k_cache, v_cache, idx, bt, t2r, rows=None):
    """fp32 QSA attention of query rows `rows` (default all), [len(rows), Hq, D]."""
    import torch

    hq, d = q.shape[1], q.shape[2]
    hkv, block = k_cache.shape[2], k_cache.shape[1]
    rows = range(q.shape[0]) if rows is None else rows
    out = torch.zeros((len(rows), hq, d), dtype=torch.float32, device=q.device)
    for i, r in enumerate(rows):
        sel = idx[r][idx[r] >= 0].long()
        if sel.numel() == 0:
            continue
        b = bt[int(t2r[r])] if t2r is not None and bt.dim() == 2 else bt.view(-1, bt.shape[-1])[0]
        pages, offs = b[sel // block].long(), sel % block
        k = k_cache[pages, offs].float()  # [n, hkv, d]
        v = v_cache[pages, offs].float()
        qr = q[r].float().view(hkv, hq // hkv, d)
        p = torch.softmax(torch.einsum("hgd,nhd->hgn", qr, k) / d**0.5, dim=-1)
        out[i] = torch.einsum("hgn,nhd->hgd", p, v).reshape(hq, d)
    return out


def triton_kernel():
    """vLLM's kernel: the `orig` the plugin's qsa wrapper closes over."""
    import inspect

    from vllm.models.qwen4_exp.amd.ops import qsa

    fn = qsa.qsa_sparse_paged_attention
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return inspect.getclosurevars(fn).nonlocals["orig"]


def patch(decode=None, rows=None, union=None, check=None):
    import torch
    from _hip import load
    from hot_swap_ext import counted
    from strix_vllm import qwen4_exp as qe

    libs = {k: v for k, v in (("decode", decode), ("rows", rows), ("union", union)) if v}
    if not libs:
        raise ValueError("qwen4_qsa: give decode=, rows= and / or union= side libraries")
    if "decode" in libs and not qe._decode_ok:
        raise RuntimeError("qwen4_qsa: the plugin's qsa_decode path is off")
    if ("rows" in libs) != ("union" in libs):
        raise ValueError("qwen4_qsa: prefill takes both rows= and union=")
    ns = torch.ops.strix
    orig_ok = qe._rows_shape_ok
    left = {k: int(check or 0) for k in libs}
    triton = triton_kernel() if check else None
    saved = {}

    def check_call(kind, args):
        """args: the op's arguments; the bf16 caches of a prefill are the hook's
        copies of the fp8 pages (same values), so Triton runs on them too."""
        if kind == "union":
            out, q, k, v, idx, table = args[:6]
            bt, t2r = table.view(1, -1), None
        else:
            out, q, k, v, idx, bt, t2r = args
        n = q.shape[0]
        sample = list(range(n)) if n <= 64 else [i * (n - 1) // 63 for i in range(64)]
        t2r_full = t2r if t2r is not None else torch.zeros(n, dtype=torch.int32, device=q.device)
        tri = triton(q, k, v, idx, bt, t2r_full, None)[sample].float()
        ref = reference(q, k, v, idx, bt, t2r, sample)
        mine = out[sample].float()
        rec = {"op": OPS[kind], "rows": n, "heads": q.shape[1], "kv": str(k.dtype),
               "sel_max": int((idx[sample] >= 0).sum(1).max()),
               "strix_max": float((mine - ref).abs().max()),
               "strix_mean": float((mine - ref).abs().mean()),
               "triton_max": float((tri - ref).abs().max()),
               "triton_mean": float((tri - ref).abs().mean()),
               "ref_absmax": float(ref.abs().max())}
        print("HOTQSA " + json.dumps(rec), flush=True)

    for kind, lib in libs.items():
        meta, packet, _ = load(lib)
        if meta["op"] != OPS[kind]:
            raise ValueError(f"qwen4_qsa: {lib} defines {meta['op']}, not {OPS[kind]}")
        saved[kind] = getattr(ns, OPS[kind])

        def side_op(*args, packet=packet, kind=kind):
            res = packet(*args)
            if left[kind] > 0 and not torch.cuda.is_current_stream_capturing():
                left[kind] -= 1
                try:
                    check_call(kind, args)
                except Exception as e:  # never fail the engine's step
                    print(f"HOTQSA error {kind} {e!r}"[:500], flush=True)
            return res

        setattr(ns, OPS[kind], counted(side_op, name=f"{meta['namespace']}::{OPS[kind]}"))

    def rows_shape_ok(q, k_cache, v_cache, logical_indices, block_table, *groups):
        if orig_ok(q, k_cache, v_cache, logical_indices, block_table):
            return True
        if q.dim() != 3 or k_cache.dim() != 4 or q.shape[1] != 8 * k_cache.shape[2]:
            return False
        fp8_small = k_cache.dtype in qe._FP8 and q.shape[0] < qe._MIN_ROWS
        if not (libs.get("decode") if fp8_small else libs.get("rows")):
            return False
        return (
            block_table.dim() == 2
            and block_table.stride(1) == 1
            and block_table.dtype == torch.int32
            and q.dtype == torch.bfloat16
            and k_cache.dtype == v_cache.dtype
            and k_cache.dtype in (torch.bfloat16, torch.int8, *qe._FP8)
            and q.shape[2] == 256
            and q.stride(2) == 1
            and k_cache.stride(3) == 1
            and v_cache.stride(3) == 1
            and logical_indices.dtype == torch.int32
            and logical_indices.stride(1) == 1
        )

    qe._rows_shape_ok = counted(rows_shape_ok, name="qwen4_exp._rows_shape_ok")

    def undo() -> None:
        for kind, op in saved.items():
            setattr(ns, OPS[kind], op)
        qe._rows_shape_ok = orig_ok

    return undo
