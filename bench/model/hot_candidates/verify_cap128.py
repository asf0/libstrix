# SPDX-License-Identifier: GPL-3.0-only
"""`_verify_plan` with a segment cap of 128 instead of 64 and waves 192
(int8 KV), 96 (local) and 160 (full) per block as shipped. Inkling 2 Mini
recipes with the DSpark draft; matters at few blocks per batch.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _verify import make_patch  # noqa: E402

patch = make_patch(192, 96, 160, 128)
