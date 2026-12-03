# SPDX-License-Identifier: GPL-3.0-only
"""strix::w8a16_skinny_gemm from a side library with the v2 schedule (every
int8 decode GEMM of 1-8 rows: dense_w8 copies, W8A16 checkpoint linears at
<= 5 rows, the int8 LM head), optionally at a forced launch config. Without
yt / occ this is hip_op.py on that library.

    python bench/model/hot_hip_build.py --op w8a16_skinny_gemm -D STRIX_W8S_LEGACY=0
    --arm v2=bench/model/hot_candidates/w8s_v2.py:lib=/work/profiles/hot-ab/hip/<lib>.so
    --sweep 'bench/model/hot_candidates/w8s_v2.py:lib=<so>,yt=0|1|4,occ=0|3'

yt: weight rows per wave, 0 (the library's per-shape choice), 1, 2 or 4;
occ: workgroups per CU unit of the persistent grid, 0 (the library's
STRIX_W8S_OCC) or 1-7; chunk_legacy=1: the wvSplitK kernel for the calls
whose activations v2 stages in chunks (deep K at several rows), as the
library before chunk staging routed them. They go to the op as CuCount | cfg << 16 and only to
the side library (the built-in op of an older image takes CuCount as its grid
size). Neither changes the arithmetic: every config gives the built-in
wvSplitK kernel's bits.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _hip import load, make_patch

PARAMS = {"lib": None, "yt": 0, "occ": 0, "chunk_legacy": 0}
_YT_CODE = {0: 0, 1: 1, 2: 2, 4: 3}


def patch(lib=None, yt=0, occ=0, chunk_legacy=0):
    if not lib:
        raise ValueError("w8s_v2: pass lib=<side library of w8a16_skinny_gemm>")
    yt, occ = int(yt), int(occ)
    if yt not in _YT_CODE or not 0 <= occ <= 7:
        raise ValueError(f"w8s_v2: yt must be 0, 1, 2 or 4 and occ 0-7, got {yt}, {occ}")
    cfg = (_YT_CODE[yt] << 1) | (occ << 3) | (64 if int(chunk_legacy) else 0)
    if cfg == 0:
        return make_patch(lib)()

    import torch
    from hot_swap_ext import counted

    meta, packet, _ = load(lib)
    if meta["op"] != "w8a16_skinny_gemm":
        raise ValueError(f"w8s_v2: {lib} holds {meta['op']}, not w8a16_skinny_gemm")
    ns = torch.ops.strix
    builtin = ns.w8a16_skinny_gemm

    def side_op(w, x, s, bias, cu, group):
        return packet(w, x, s, bias, int(cu) | (cfg << 16), group)

    ns.w8a16_skinny_gemm = counted(side_op, name=f"{meta['namespace']}::w8a16_skinny_gemm[cfg={cfg}]")

    def undo() -> None:
        ns.w8a16_skinny_gemm = builtin

    return undo
