# SPDX-License-Identifier: GPL-3.0-only
"""Control: the plugin's `_verify_plan` (192/96/160 waves for int8 KV, local
and full layers, at most 64 segments) wrapped in a call counter, unchanged.
Inkling 2 Mini recipes with the DSpark draft, whose verify step runs the
HIP relative-attention kernel.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _verify import make_patch  # noqa: E402

patch = make_patch()
