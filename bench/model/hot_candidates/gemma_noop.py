# SPDX-License-Identifier: GPL-3.0-only
"""Control for gemma-4-26B-A4B (bf16 experts, torch.compile): counts the two
module-level helpers `StrixTritonExperts.apply` (strix_vllm.moe) looks up at
call time, `strix_moe_ok` (the gate) and `bf16_blocks` (the tile table), and
changes nothing else. Both run inside the opaque custom op vllm.moe_forward,
outside torch.compile's trace, so a recapture is enough (RECAPTURE_ONLY).
"""
RECAPTURE_ONLY = True


def patch():
    from hot_swap_ext import counted
    from strix_vllm import moe

    old = moe.strix_moe_ok, moe.bf16_blocks
    moe.strix_moe_ok = counted(old[0], "strix_moe_ok")
    moe.bf16_blocks = counted(old[1], "bf16_blocks")

    def undo() -> None:
        moe.strix_moe_ok, moe.bf16_blocks = old

    return undo
