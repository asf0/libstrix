# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4: QSA/HC ops and the NPU prefill path."""

from .. import ModelPlugin

EXP = "Qwen4ExpForConditionalGeneration"
CAUSAL = "Qwen4ExpForCausalLM"
MOE = "Qwen4MoeForConditionalGeneration"
MOE_CAUSAL = "Qwen4MoeForCausalLM"


def _register_pre_dense() -> None:
    from . import abliteration as ablate
    from . import exp, hc_ops, overlay

    overlay.register()
    hc_ops.register()
    exp.register()
    ablate.register()


def _register_npu() -> None:
    from . import npu

    npu.register()


PLUGIN = ModelPlugin(
    name="qwen4",
    architectures=(EXP, CAUSAL, MOE, MOE_CAUSAL),
    arch_gates={
        "dense_w8": (EXP, CAUSAL, MOE),
        # Every variant runs the same dense linears at speculative verify sizes.
        "dense_w8_verify": (EXP, CAUSAL, MOE),
        "w8a8_decode": (EXP, CAUSAL, MOE),
        "moe_w4a8": (EXP, CAUSAL, MOE),
        "moe_w4a16_decode": (EXP, CAUSAL, MOE),
    },
    register_pre_dense=_register_pre_dense,
    register_npu=_register_npu,
)
