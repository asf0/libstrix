# SPDX-License-Identifier: GPL-3.0-only
"""LFM2-MoE: short conv (short_conv)."""

from .. import ModelPlugin


def _register_pre_dense() -> None:
    from . import short_conv

    short_conv.register()


PLUGIN = ModelPlugin(
    name="lfm2",
    architectures=("Lfm2MoeForCausalLM", "Lfm2ForCausalLM"),
    arch_gates={
        "dense_w8": ("Lfm2MoeForCausalLM",),
        "dense_w8_verify": ("Lfm2MoeForCausalLM",),
    },
    register_pre_dense=_register_pre_dense,
)
