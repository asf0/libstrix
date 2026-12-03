# SPDX-License-Identifier: GPL-3.0-only
"""Probe: does a patch inside gemma-4's torch.compile region reach the
recompiled graphs? `strix_vllm.moe.strix_moe_ok` is counted (it runs at graph
capture, so the swap is accepted), and `Gemma4Router.forward`
(vllm.model_executor.models.gemma4, traced by Dynamo into the compiled
graph) returns logits scaled by `scale` (default 0.5), which changes the
expert weights. Verdict `identical` after a recompile means the patched router
never reached the compiled graph; `diverged` means it did. Run with
--recompile --allow-divergence.
"""
PARAMS = {"scale": None}


def patch(scale=None):
    from hot_swap_ext import counted
    from strix_vllm import moe
    from vllm.model_executor.models import gemma4

    scale = 0.5 if scale is None else float(scale)
    old_ok = moe.strix_moe_ok
    moe.strix_moe_ok = counted(old_ok, "strix_moe_ok")
    cls = gemma4.Gemma4Router
    old_fwd = cls.forward

    def forward(self, x):
        return old_fwd(self, x) * scale

    cls.forward = forward

    def undo() -> None:
        moe.strix_moe_ok = old_ok
        cls.forward = old_fwd

    return undo
