# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini MLA verify (DFlash 2: 1 + k query tokens per request) on a
mla_decode_bf16 side library built with compile-time variants of the
verify path for batches of fewer than 4 requests, on top of
raon_mla_decode.py (same routing and parameters):

- `-D RAON_MLA_SMALL_VERIFY_TILES=4`: 64-row workgroups for those batches
  (one request's 4 x 40 rows in 3 workgroups instead of 4, the fourth 1/3
  full; 2 x 4 in 5 instead of 7) with fewer, longer key segments. Pass
  small_verify_block_rows=64 so the split count matches the kernel's tile.
- `-D RAON_MLA_Q_OFF32=1`, `-D RAON_MLA_PART_BATCH=4`: 32-bit query row
  offsets and half the partial-score loads in flight (fewer VGPRs; the
  64-row tile still spills 12 bytes per lane with both). Same arithmetic.

A row's arithmetic does not depend on the tile, but the split count does
(segment boundaries), so the 64-row arm can differ at near-ties.

    python bench/model/hot_hip_build.py --op mla_decode_bf16                      # base
    python bench/model/hot_hip_build.py --op mla_decode_bf16 -D RAON_MLA_Q_OFF32=1 -D RAON_MLA_PART_BATCH=4
    python bench/model/hot_hip_build.py --op mla_decode_bf16 -D RAON_MLA_SMALL_VERIFY_TILES=4 \\
        -D RAON_MLA_Q_OFF32=1 -D RAON_MLA_PART_BATCH=4
    --arm mt4=bench/model/hot_candidates/raon_mla_verify.py:lib=<mt4 so>,small_verify_block_rows=64
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raon_mla_decode

# raon_mla_decode.PARAMS plus the small-verify tile (a literal: hot_ab reads
# it without importing the file).
PARAMS = {"lib": None, "min_chunk": 128, "blocks_per_cu": 2, "max_splits": 128,
          "verify_block_rows": 32, "verify_blocks_per_cu": 3,
          "small_verify_block_rows": 48, "small_verify_blocks_per_cu": 2}


def patch(small_verify_block_rows=48, small_verify_blocks_per_cu=2, **kw):
    undo_base = raon_mla_decode.patch(**kw)
    mod = sys.modules["strix_hot_raon1_decode"]
    if not hasattr(mod, "SMALL_VERIFY_BLOCK_ROWS"):
        undo_base()
        raise RuntimeError("raon_mla_verify: this checkout's raon1_decode.py has no "
                           "SMALL_VERIFY_BLOCK_ROWS")
    saved = mod.SMALL_VERIFY_BLOCK_ROWS, mod.SMALL_VERIFY_BLOCKS_PER_CU
    mod.SMALL_VERIFY_BLOCK_ROWS = int(small_verify_block_rows)
    mod.SMALL_VERIFY_BLOCKS_PER_CU = int(small_verify_blocks_per_cu)

    def undo():
        mod.SMALL_VERIFY_BLOCK_ROWS, mod.SMALL_VERIFY_BLOCKS_PER_CU = saved
        undo_base()

    return undo
