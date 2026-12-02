# SPDX-License-Identifier: GPL-3.0-only
"""Parametrized decode launch of the Inkling 2 port's split-KV attention:
`block_n` (keys per block, `_RDNA_DECODE_BLOCK_N`), `warps`
(`_RDNA_DECODE_WARPS`) and `per_cu` (split programs per compute unit,
`_RDNA_SPLIT_PROGRAMS_PER_CU`); None leaves the shipped value (16, 2, 8).
Through the globals only, so the split count of `plan_decode_attention`
matches `_launch` and `_combine`. The Triton decode paths of the Inkling 2
Mini recipes (DSpark draft block attention, relative-attention fallbacks):

    --sweep bench/model/hot_candidates/launch_params.py:block_n=16|64,per_cu=1|8
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _launch import make_patch  # noqa: E402

PARAMS = {"block_n": None, "warps": None, "per_cu": None}


def patch(block_n=None, warps=None, per_cu=None):
    values = {
        "_RDNA_DECODE_BLOCK_N": block_n,
        "_RDNA_DECODE_WARPS": warps,
        "_RDNA_SPLIT_PROGRAMS_PER_CU": per_cu,
    }
    return make_patch(**{k: v for k, v in values.items() if v is not None})()
