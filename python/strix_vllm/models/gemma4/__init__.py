# SPDX-License-Identifier: GPL-3.0-only
"""Gemma-4: router/expert routing hooks (routing)."""

from .. import ModelPlugin


def _register_pre_dense() -> None:
    from . import routing

    routing.register()


PLUGIN = ModelPlugin(
    name="gemma4",
    architectures=(
        "Gemma4ForConditionalGeneration",
        "Gemma4ForCausalLM",
        "Gemma4UnifiedForConditionalGeneration",
    ),
    arch_gates={
        "dense_w8": (
            "Gemma4ForConditionalGeneration",
            "Gemma4ForCausalLM",
            "Gemma4UnifiedForConditionalGeneration",
        ),
        "dense_w8_verify": (
            "Gemma4ForConditionalGeneration",
            "Gemma4ForCausalLM",
            "Gemma4UnifiedForConditionalGeneration",
        ),
        "moe_w4a16_decode": ("Gemma4ForConditionalGeneration",),
    },
    # On gemma-4-26B-A4B FP8 the raw expert kernel moved KLD against the same
    # weights in bf16 from 0.000 to 0.23 (2k prefill).
    fp16_act_unsafe=(
        "Gemma4ForConditionalGeneration",
        "Gemma4ForCausalLM",
        "Gemma4UnifiedForConditionalGeneration",
    ),
    register_pre_dense=_register_pre_dense,
)
