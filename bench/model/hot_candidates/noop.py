# SPDX-License-Identifier: GPL-3.0-only
"""Universal no-op A/A control across any model (compiled or eager).

Wraps `torch.ops.strix.<op>` at the dispatcher (`_override.Override`) with a
pass-through wrapper so the arm executes the exact built-in kernels while
proving the hot-swap and recapture loop is active.

- Default (`op=None`): wraps every registered `strix::*` CUDA op with
  `REACH_OPTIONAL`, passing qualification as soon as any `strix` op executes.
- `op=<name>`: wraps only `strix::<name>` (required to execute).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PARAMS = {"op": None}
RECAPTURE_ONLY = True
REACH_OPTIONAL = "noop: any strix op proves the swap reached the model"


def _through(orig, *args, **kwargs):
    return orig(*args, **kwargs)


def patch(op=None):
    import torch
    from _override import Override

    if op is not None:
        ov = Override("strix", "CUDA")
        if not ov.has_kernel(op):
            ov = Override("strix", "CompositeExplicitAutograd")
            if not ov.has_kernel(op) and not hasattr(getattr(torch.ops, "strix", None), op):
                raise ValueError(f"noop: strix::{op} has no CUDA or composite kernel")
        ov.wrap(op, _through)
        return ov.undo

    ov = Override("strix", "CUDA", optional="noop")
    strix_ops = sorted(
        n.split("::", 1)[1]
        for n in torch._C._dispatch_get_all_op_names()
        if n.startswith("strix::") and "." not in n
    )
    for name in strix_ops:
        if ov.has_kernel(name):
            ov.wrap(name, _through)
    if not ov.ops:
        raise RuntimeError("noop: no strix::* CUDA ops registered")
    return ov.undo
