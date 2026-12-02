# SPDX-License-Identifier: GPL-3.0-only
"""Half the waves of `_verify_plan`: 96 (int8 KV), 48 (local) and 80 (full),
at most 64 segments per block. Fewer, longer segments in the HIP verify
attention of the Inkling 2 Mini recipes with the DSpark draft.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _verify import make_patch  # noqa: E402

patch = make_patch(96, 48, 80, 64)
