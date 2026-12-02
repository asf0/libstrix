# SPDX-License-Identifier: GPL-3.0-only
"""Shared by the verify_*.py candidates: replace
`strix_vllm.inkling2._verify_plan` (query rows per block and key segments per
block of strix::inkling_rel_attn_decode) by the same function with other
wave counts. `rel_decode_attention` looks it up as a module global per call.
"""


def make_patch(
    waves_int8: int | None = None,
    waves_local: int | None = None,
    waves_full: int | None = None,
    cap: int = 64,
    splits: int | None = None,
):
    """Patch function installing a counted `_verify_plan`; with no waves it
    wraps the original. `splits` forces the segment count for rows > 1."""

    def patch():
        import torch
        import strix_vllm.inkling2 as mod
        from hot_swap_ext import counted

        orig = mod._verify_plan
        if waves_int8 is None:
            new = orig
        else:

            def new(rows, reqs, key_cache, is_local):
                if rows <= 1:
                    return 1, 1
                q_rows = 3 if rows <= 3 else 5
                waves = (
                    waves_int8
                    if key_cache.dtype == torch.int8
                    else waves_local if is_local else waves_full
                )
                blocks = key_cache.shape[2] * reqs * -(-rows // q_rows)
                if splits is not None:
                    return q_rows, splits
                return q_rows, min(cap, max(1, waves // blocks))

        mod._verify_plan = counted(new)

        def undo() -> None:
            mod._verify_plan = orig

        return undo

    return patch
