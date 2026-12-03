# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini round-6 prefill kernels together: the raon_moe_mxfp8_wmma
side library (raon_moe_wmma.py) and the mhc_post_pre_bf16 / mhc_pre_bf16
ones (raon_mhc.py) in one arm, for the combined TTFT change.

    --arm all=bench/model/hot_candidates/raon_prefill_all.py:moe=<lib>,post_pre=<lib>,pre=<lib>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raon_mhc  # noqa: E402
import raon_moe_wmma  # noqa: E402

PARAMS = {"moe": None, "post_pre": None, "pre": None}


def patch(moe=None, post_pre=None, pre=None):
    undo_moe = raon_moe_wmma.patch(lib=moe)
    try:
        undo_mhc = raon_mhc.patch(post_pre=post_pre, pre=pre)
    except Exception:
        undo_moe()
        raise

    def undo() -> None:
        undo_mhc()
        undo_moe()

    return undo
