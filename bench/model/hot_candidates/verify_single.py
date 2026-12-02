# SPDX-License-Identifier: GPL-3.0-only
"""Deliberately slow: one key segment per block in the HIP verify attention
(query rows per block as shipped). Positive control for the A/B; Inkling 2
Mini recipes with the DSpark draft.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _verify import make_patch  # noqa: E402

patch = make_patch(192, 96, 160, 64, splits=1)
