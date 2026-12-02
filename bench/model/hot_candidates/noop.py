# SPDX-License-Identifier: GPL-3.0-only
"""Control: counts the calls of the Inkling 2 port's Triton attention launch
(`vllm.models.inkling2.amd.ops.attention._launch`) and changes nothing else.
Every recipe that serves Inkling 2 Mini; the launch runs for the DSpark draft
block attention and for the Triton fallbacks of relative attention.
"""


def patch():
    from hot_swap_ext import counted
    from vllm.models.inkling2.amd.ops import attention as attn_ops

    orig = attn_ops._launch
    attn_ops._launch = counted(orig)

    def undo() -> None:
        attn_ops._launch = orig

    return undo
