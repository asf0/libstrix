# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini Raon_mHC sites: side libraries of `mhc_post_pre_bf16` (49 of
a step's 50 site boundaries) and, optionally, `mhc_pre_bf16` (the first
site) from csrc/mhc/mhc_bf16.hip (RAON_MHC_TB / RAON_MHC_TOKEN as -D
defines) in place of the built-in ops. `split=true` sets STRIX_MHC_SPLIT=1
for the arm (the libraries' split path: the same bits, the old speed), a
control for the token kernel inside the same libraries.

    python bench/model/hot_hip_build.py --op mhc_post_pre_bf16 [-D RAON_MHC_TB=8]
    python bench/model/hot_hip_build.py --op mhc_pre_bf16 [-D RAON_MHC_TB=8]
    --arm mhc=bench/model/hot_candidates/raon_mhc.py:post_pre=/work/.../mhc_post_pre_bf16_<tag>.so,pre=/work/.../mhc_pre_bf16_<tag>.so
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _hip import make_patch  # noqa: E402

PARAMS = {"post_pre": None, "pre": None, "split": False}


def _check(lib: str, op: str) -> None:
    got = json.loads(Path(lib).with_suffix(".so.json").read_text())["op"]
    if got != op:
        raise ValueError(f"raon_mhc: {lib} holds {got}, not {op}")


def patch(post_pre=None, pre=None, split=False):
    if not post_pre:
        raise ValueError("raon_mhc: pass post_pre=<mhc_post_pre_bf16 side library>")
    _check(post_pre, "mhc_post_pre_bf16")
    undos = [make_patch(post_pre)()]
    if pre:
        _check(pre, "mhc_pre_bf16")
        undos.append(make_patch(pre)())
    saved = os.environ.get("STRIX_MHC_SPLIT")
    if split:
        os.environ["STRIX_MHC_SPLIT"] = "1"

    def undo() -> None:
        for u in reversed(undos):
            u()
        if saved is None:
            os.environ.pop("STRIX_MHC_SPLIT", None)
        else:
            os.environ["STRIX_MHC_SPLIT"] = saved

    return undo
