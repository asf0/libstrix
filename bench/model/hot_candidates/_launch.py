# SPDX-License-Identifier: GPL-3.0-only
"""Shared by the launch_*.py candidates: set decode-launch globals of
`vllm.models.inkling2.amd.ops.attention` and count `_launch`.

The globals are read at call time by `plan_decode_attention` (key block and
programs per compute unit) and `_launch` (key block and warps), so the split
count both return to their callers and `_combine` stays consistent.
"""


def make_patch(**values):
    def patch():
        from hot_swap_ext import counted
        from vllm.models.inkling2.amd.ops import attention as attn_ops

        saved = {name: getattr(attn_ops, name) for name in values}
        orig = attn_ops._launch
        for name, value in values.items():
            setattr(attn_ops, name, value)
        attn_ops._launch = counted(orig)

        def undo() -> None:
            for name, value in saved.items():
                setattr(attn_ops, name, value)
            attn_ops._launch = orig

        return undo

    return patch
