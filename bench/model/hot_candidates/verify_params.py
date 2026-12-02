# SPDX-License-Identifier: GPL-3.0-only
"""Parametrized `_verify_plan` of the HIP verify attention: waves per block
for int8 KV (`waves_int8`), bf16 local (`waves_local`) and bf16 full layers
(`waves_full`), and the segment cap (`cap`). None keeps the shipped value
(192, 96, 160, 64); all None wraps the plugin's own function unchanged.
Inkling 2 Mini recipes with the DSpark draft:

    --sweep bench/model/hot_candidates/verify_params.py:waves_int8=96|192|384,cap=64|128
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _verify import make_patch  # noqa: E402

PARAMS = {"waves_int8": None, "waves_local": None, "waves_full": None, "cap": None}
SHIPPED = {"waves_int8": 192, "waves_local": 96, "waves_full": 160, "cap": 64}


def patch(waves_int8=None, waves_local=None, waves_full=None, cap=None):
    given = {"waves_int8": waves_int8, "waves_local": waves_local,
             "waves_full": waves_full, "cap": cap}
    if all(v is None for v in given.values()):
        return make_patch()()
    return make_patch(**{k: SHIPPED[k] if v is None else v for k, v in given.items()})()
