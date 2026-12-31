# SPDX-License-Identifier: GPL-3.0-only
"""Qwen3.5 / MiniCPM-V 4.7: fused RMSNorm, QK-norm and the NPU prefill path."""

from .. import ModelPlugin

DENSE = "Qwen3_5ForConditionalGeneration"
CAUSAL = "Qwen3_5ForCausalLM"
QWEN35 = "Qwen3_5MoeForConditionalGeneration"
MOE_CAUSAL = "Qwen3_5MoeForCausalLM"
MINICPM = "MiniCPMV4_7ForConditionalGeneration"
# The next-generation checkpoints on the same layers (a GDN + attention body
# with the same norms and QK-norm): Qwen3-Next and MiniCPM-V 4.6.
QWEN3_NEXT = "Qwen3NextForCausalLM"
MINICPM_46 = "MiniCPMV4_6ForConditionalGeneration"


def _register_pre_dense() -> None:
    from . import norm, overlay, qk_norm

    overlay.register()
    norm.register()
    qk_norm.register()


def _register_npu() -> None:
    from . import npu

    npu.register()


PLUGIN = ModelPlugin(
    name="qwen3_5",
    architectures=(DENSE, CAUSAL, QWEN35, MOE_CAUSAL, QWEN3_NEXT, MINICPM, MINICPM_46),
    arch_gates={
        "dense_w8": (QWEN35, MINICPM),
        "dense_w8_verify": (QWEN35, MINICPM),
        "moe_w4a16_decode": (QWEN35, MOE_CAUSAL, MINICPM),
    },
    register_pre_dense=_register_pre_dense,
    register_npu=_register_npu,
)
