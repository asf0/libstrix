# SPDX-License-Identifier: GPL-3.0-only
"""Positive control for gemma-4-26B-A4B: `strix_vllm.moe.strix_moe_ok` (the
gate in `StrixTritonExperts.apply`) says no, so every MoE layer runs vLLM's
Triton experts instead of moe_gemm_bf16. Slower; the reduction order differs,
so run with --allow-divergence. The gate is counted (`bf16_blocks` would
never be called). It runs inside the opaque custom op vllm.moe_forward,
outside torch.compile's trace, so a recapture is enough (RECAPTURE_ONLY).
"""
RECAPTURE_ONLY = True


def patch():
    from hot_swap_ext import counted
    from strix_vllm import moe

    old = moe.strix_moe_ok
    moe.strix_moe_ok = counted(lambda rows, n, k: False, "strix_moe_ok_false")

    def undo() -> None:
        moe.strix_moe_ok = old

    return undo
