# SPDX-License-Identifier: GPL-3.0-only
"""A rebuilt HIP kernel in the live engine: `lib` is a side library from
bench/model/hot_hip_build.py (one strix op's .hip source, possibly edited,
registered as torch.ops.strix_hot_<tag>.<op>); every call of
torch.ops.strix.<op> goes to it until undone. Build on the host, then pass
the path as the container sees it (the checkout is /work):

    python bench/model/hot_hip_build.py --op inkling_rel_attn_decode --src my.hip
    --arm mine=bench/model/hot_candidates/hip_op.py:lib=/work/profiles/hot-ab/hip/<lib>.so
    --sweep bench/model/hot_candidates/hip_op.py:lib=/work/.../a.so|/work/.../b.so
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _hip import make_patch  # noqa: E402

PARAMS = {"lib": None}
RECAPTURE_ONLY = True


def patch(lib=None):
    if not lib:
        raise ValueError("hip_op: pass lib=<side library from hot_hip_build.py>")
    return make_patch(lib)()
