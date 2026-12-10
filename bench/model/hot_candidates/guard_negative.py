# SPDX-License-Identifier: GPL-3.0-only
"""Self-check of the no-op guard on a W8A8 checkpoint (any model whose
dense linears run strix::linear_w8a8 and pick w8a16_skinny_gemm at decode).
Both modes pass the decode rows through unchanged, so the tokens are the
baseline's.

    --arm neg=bench/model/hot_candidates/guard_negative.py              # mode=setattr
    --arm pos=bench/model/hot_candidates/guard_negative.py:mode=override

- `mode=setattr` (the default; must be REJECTED): counts linear_w8a8 at the
  dispatcher (reached) and rebinds the Python name
  `torch.ops.strix.w8a16_skinny_gemm` to a counted wrapper. linear_w8a8 calls
  the skinny kernel from C++ through the dispatcher, so the wrapper never
  runs: hot_ab rejects the arm with "python:strix.w8a16_skinny_gemm never
  ran".
- `mode=override`: the same wrapper registered with _override.Override at
  CUDA reaches the C++ caller; the arm qualifies, token-identical.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"mode": "setattr"}
RECAPTURE_ONLY = True


def patch(mode="setattr"):
    import torch

    from _override import Override
    from hot_swap_ext import counted

    if mode not in ("setattr", "override"):
        raise ValueError(f"guard_negative: mode={mode!r}, not setattr / override")
    ov = Override("strix", "CUDA")
    ov.wrap("linear_w8a8", lambda orig, *a, **k: orig(*a, **k))
    if mode == "override":
        ov.wrap("w8a16_skinny_gemm", lambda orig, *a, **k: orig(*a, **k))
        return ov.undo

    ns = torch.ops.strix
    orig = ns.w8a16_skinny_gemm
    ns.w8a16_skinny_gemm = counted(lambda *a, **k: orig(*a, **k),
                                   name="python:strix.w8a16_skinny_gemm")

    def undo():
        ns.w8a16_skinny_gemm = orig
        ov.undo()

    return undo
