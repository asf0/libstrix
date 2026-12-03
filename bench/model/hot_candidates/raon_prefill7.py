# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini round-7 prefill kernels together: the raon_moe_mxfp8_wmma
side library (raon_moe_wmma.py) and the kda_chunk_fwd_k128_v128_c64_bf16
one (raon_kda_chunk.py) in one arm, for the combined TTFT change. Either may
be left out. Prefill runs eagerly: EAGER_ONLY (hot_swap_ext).

    --arm r7=bench/model/hot_candidates/raon_prefill7.py:moe=<lib>,kda=<lib>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raon_kda_chunk  # noqa: E402
import raon_moe_wmma  # noqa: E402

PARAMS = {"moe": None, "kda": None}
EAGER_ONLY = True


def patch(moe=None, kda=None):
    if not moe and not kda:
        raise ValueError("raon_prefill7: pass moe=<lib> and / or kda=<lib>")
    undos = []
    try:
        if moe:
            undos.append(raon_moe_wmma.patch(lib=moe))
        if kda:
            undos.append(raon_kda_chunk.patch(lib=kda))
    except Exception:
        for u in reversed(undos):
            u()
        raise

    def undo() -> None:
        for u in reversed(undos):
            u()

    return undo
