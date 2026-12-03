# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini routed experts at prefill: a side library of
`raon_moe_mxfp8_wmma` (csrc/moe/raon_moe_mxfp8_wmma.hip, its RAON_MOE_* knobs
as -D defines) in place of the built-in op, for every w13 / w2 call of
raon1_prefill.routed_layout. Same signature, so hip_op's swap; this file
only checks the library holds that op.

    python bench/model/hot_hip_build.py --op raon_moe_mxfp8_wmma [-D RAON_MOE_PF=3]
    --arm moe=bench/model/hot_candidates/raon_moe_wmma.py:lib=/work/profiles/hot-ab/hip/<lib>.so

Prefill runs eagerly (the op is never in a captured graph): EAGER_ONLY lets
hot_swap_ext skip its capture check; hot_ab.py checks the eager calls.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _hip import make_patch  # noqa: E402

PARAMS = {"lib": None}
EAGER_ONLY = True
OP = "raon_moe_mxfp8_wmma"


def patch(lib=None):
    if not lib:
        raise ValueError(f"raon_moe_wmma: pass lib=<{OP} side library from hot_hip_build.py>")
    op = json.loads(Path(lib).with_suffix(".so.json").read_text())["op"]
    if op != OP:
        raise ValueError(f"raon_moe_wmma: {lib} holds {op}, not {OP}")
    return make_patch(lib)()
