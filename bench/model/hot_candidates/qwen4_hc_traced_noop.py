# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4-35B-A3B under torch.compile: counts GatedResidual.combine_and_mix
(vllm.models.qwen4_exp.amd.hyperconnection), which runs in Python only while
Dynamo traces the model, and changes nothing else. Accepted with --recompile;
shows that a recompile of this model gives the baseline back."""


def patch():
    from hot_swap_ext import counted
    from vllm.models.qwen4_exp.amd import hyperconnection as hcm

    cls = hcm.GatedResidual
    orig = cls.combine_and_mix
    cls.combine_and_mix = counted(orig, "GatedResidual.combine_and_mix")

    def undo() -> None:
        cls.combine_and_mix = orig

    return undo
