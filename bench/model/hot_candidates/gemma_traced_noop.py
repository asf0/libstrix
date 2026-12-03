# SPDX-License-Identifier: GPL-3.0-only
"""Probe for gemma-4 under torch.compile: counts `Gemma4Router.forward`
(vllm.model_executor.models.gemma4), which runs in Python only while Dynamo
traces the compiled model (the compiled graph replays no Python afterwards),
and changes nothing else. Shows what the counters say for a function inside
the traced region: `compiling` > 0 on a trace, `capture` 0. Accepted with
--recompile (traced during the recompile); refused without it.
"""


def patch():
    from hot_swap_ext import counted
    from vllm.model_executor.models import gemma4

    cls = gemma4.Gemma4Router
    orig = cls.forward
    cls.forward = counted(orig, "Gemma4Router.forward")

    def undo() -> None:
        cls.forward = orig

    return undo
