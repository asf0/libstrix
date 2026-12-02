# SPDX-License-Identifier: GPL-3.0-only
"""The gfx1151 decode launch before the sweep: the non-RDNA defaults of the
Inkling 2 port's split-KV attention, 64-key blocks, 4 warps and 2 split
programs per compute unit (now 16, 2 and 8). Changes the Triton launch used
by the DSpark draft block attention and the Triton relative-attention
fallbacks; any Inkling 2 Mini recipe with the DSpark draft.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _launch import make_patch  # noqa: E402

patch = make_patch(
    _RDNA_DECODE_BLOCK_N=64,
    _RDNA_DECODE_WARPS=4,
    _RDNA_SPLIT_PROGRAMS_PER_CU=2,
)
