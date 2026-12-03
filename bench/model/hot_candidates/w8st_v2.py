# SPDX-License-Identifier: GPL-3.0-only
"""strix::w8a16_stream_gemm (the int8 GEMM of 9-64 rows) from a side library
with the v2 weight stream, optionally at a forced cfg, and optionally routing
more calls to it for the arm:

    python bench/model/hot_hip_build.py --op w8a16_stream_gemm [-D STRIX_W8ST_KU=4 ...]
    --arm v2=bench/model/hot_candidates/w8st_v2.py:lib=/work/profiles/hot-ab/hip/<lib>.so
    --arm v1ctl=bench/model/hot_candidates/w8st_v2.py:lib=<so>,cfg=16   # the library's v1
    --arm route=bench/model/hot_candidates/w8st_v2.py:w8a16=1           # built-in op, rerouted

lib: side library (none: the built-in op, for routing-only arms).
cfg: -1 passes the caller's cfg through (the library's default plan); else
  this value replaces it: 16 the library's v1 kernel, 32 its v2, plus bits
  1-3 to force the split-K count (csrc/gemm/w8a16_stream_plan.h). Neither
  kernel nor any cfg changes the arithmetic at a given split-K count.
dense: 1 turns on dense_w8's 9-64-row path (dense_w8_verify) for this arm on
  a model where it is off (Flint, Qwen3.8-Flash-Next, Inkling 2: the bf16 GEMM
  there today; needs dense_w8 copies, i.e. dense_w8 on). Changes the
  arithmetic (int8 copy instead of bf16): run with --allow-divergence.
w8a16: 1 routes W8A16 checkpoint linears (Qwen3.8-27B INT8) at 9-64 rows to
  the stream op instead of the W8A8 WMMA op (strix_vllm.linear, the same as
  STRIX_ENABLE=w8a16_stream). Changes the arithmetic (bf16 activations instead
  of int8): run with --allow-divergence.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"lib": None, "cfg": -1, "dense": 0, "w8a16": 0}


def patch(lib=None, cfg=-1, dense=0, w8a16=0):
    import torch
    from hot_swap_ext import counted

    cfg, dense, w8a16 = int(cfg), int(dense), int(w8a16)
    ns = torch.ops.strix
    builtin = ns.w8a16_stream_gemm
    if lib:
        from _hip import load

        meta, packet, _ = load(lib)
        if meta["op"] != "w8a16_stream_gemm":
            raise ValueError(f"w8st_v2: {lib} holds {meta['op']}, not w8a16_stream_gemm")
        target, label = packet, meta["namespace"]
    else:
        target, label = builtin, "strix"

    if cfg >= 0:
        def side_op(x, w, s, bias, group_size, _cfg=-1):
            return target(x, w, s, bias, group_size, cfg)
    else:
        def side_op(x, w, s, bias, group_size, cfg_in=-1):
            return target(x, w, s, bias, group_size, cfg_in)

    ns.w8a16_stream_gemm = counted(side_op, name=f"{label}::w8a16_stream_gemm[cfg={cfg}]")

    from strix_vllm import dense_w8, linear

    saved_dense = dict(dense_w8._STREAM)
    saved_w8 = dict(linear._W8_STREAM)
    if dense:
        dense_w8._STREAM["on"] = True
    if w8a16:
        linear._W8_STREAM["on"] = True

    def undo() -> None:
        ns.w8a16_stream_gemm = builtin
        dense_w8._STREAM.clear()
        dense_w8._STREAM.update(saved_dense)
        linear._W8_STREAM.clear()
        linear._W8_STREAM.update(saved_w8)

    return undo
