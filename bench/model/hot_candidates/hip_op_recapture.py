# SPDX-License-Identifier: GPL-3.0-only
"""hip_op.py for an op that is only called from inside an opaque custom op or
a layer body torch.compile does not trace (the MoE runner's strix::moe_decode,
dense_w8's skinny GEMM): the same swap of torch.ops.strix.<op> to a side
library, with RECAPTURE_ONLY, so a compiled model takes it with a recapture of
the decode graphs instead of being refused.

    --arm mine=bench/model/hot_candidates/hip_op_recapture.py:lib=/work/profiles/hot-ab/hip/<lib>.so
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _hip import make_patch  # noqa: E402

PARAMS = {"lib": None}
RECAPTURE_ONLY = True


def patch(lib=None):
    if not lib:
        raise ValueError("hip_op_recapture: pass lib=<side library from hot_hip_build.py>")
    return make_patch(lib)()
