# SPDX-License-Identifier: GPL-3.0-only
"""hip_op.py for an op that only runs eagerly (prefill kernels, outside the
captured decode graphs): the same swap of torch.ops.strix.<op> to a side
library, with EAGER_ONLY (hot_swap_ext): no capture check, the arm is refused
instead when the op never ran in its correctness pass. A .hip arm with
`eager=1` comes here:

    --arm kda=my_kda_chunk.hip:op=kda_chunk_fwd_k128_v128_c64_bf16,eager=1
    --arm kda=bench/model/hot_candidates/hip_op_eager.py:lib=/work/profiles/hot-ab/hip/<lib>.so
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _hip import make_patch  # noqa: E402

PARAMS = {"lib": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True


def patch(lib=None):
    if not lib:
        raise ValueError("hip_op_eager: pass lib=<side library from hot_hip_build.py>")
    return make_patch(lib)()
