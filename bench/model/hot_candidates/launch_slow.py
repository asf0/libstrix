# SPDX-License-Identifier: GPL-3.0-only
"""Deliberately slow decode launch: 1 split program per compute unit and
64-key blocks (warps unchanged), through the globals only, so the split count
of `plan_decode_attention` still matches `_launch` and `_combine`. Positive
control for the A/B; the Triton decode paths of the Inkling 2 Mini recipes
with the DSpark draft.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _launch import make_patch  # noqa: E402

patch = make_patch(
    _RDNA_DECODE_BLOCK_N=64,
    _RDNA_SPLIT_PROGRAMS_PER_CU=1,
)
