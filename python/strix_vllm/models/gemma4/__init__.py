# SPDX-License-Identifier: GPL-3.0-only
"""Gemma-4: router/expert routing hooks (routing) and XDNA2 NPU prefill (npu)."""

from .. import ModelPlugin


def _register_pre_dense() -> None:
    from . import overlay, routing

    overlay.register()
    routing.register()


def _register_npu() -> None:
    from . import npu

    npu.register()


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
    register_npu=_register_npu,
)
