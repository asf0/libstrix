# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini RDA chunk prefill: a side library of
`kda_chunk_fwd_k128_v128_c64_bf16` (csrc/gdn/kda_chunk_k128_v128_c64_bf16.hip,
possibly an edited copy) in place of the built-in op, for every
strix.kda_chunk_fwd call of raon1_prefill (chunk_kda_with_fused_gate and
chunk_rda). Same signature, so hip_op's swap; this file only checks the
library holds that op. Prefill runs eagerly: EAGER_ONLY (hot_swap_ext).

    python bench/model/hot_hip_build.py --op kda_chunk_fwd_k128_v128_c64_bf16
    --arm kda=bench/model/hot_candidates/raon_kda_chunk.py:lib=/work/profiles/hot-ab/hip/<lib>.so
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _hip import make_patch  # noqa: E402

PARAMS = {"lib": None}
EAGER_ONLY = True
OP = "kda_chunk_fwd_k128_v128_c64_bf16"


def patch(lib=None):
    if not lib:
        raise ValueError(f"raon_kda_chunk: pass lib=<{OP} side library from hot_hip_build.py>")
    op = json.loads(Path(lib).with_suffix(".so.json").read_text())["op"]
    if op != OP:
        raise ValueError(f"raon_kda_chunk: {lib} holds {op}, not {OP}")
    return make_patch(lib)()
