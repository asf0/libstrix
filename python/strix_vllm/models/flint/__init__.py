# SPDX-License-Identifier: GPL-3.0-only
"""Flint: fused QK-norm/RoPE, silu-and-mul, gated RMSNorm (ops), and XDNA2 NPU prefill."""

from .. import ModelPlugin


def _register_pre_dense() -> None:
    from . import ops

    ops.register()


def _register_npu() -> None:
    from . import npu

    npu.register()


PLUGIN = ModelPlugin(
    name="flint",
    architectures=("FlintForCausalLM",),
    arch_gates={
        "dense_w8": ("FlintForCausalLM",),
        "dense_w8_verify": ("FlintForCausalLM",),
    },
    # Expert input |x| <= 3,104 but the fused silu(gate) * up reaches 90,112
    # (one layer call in 3,008): as fp16 it gave NaN logits.
    fp16_inter_unsafe=("FlintForCausalLM",),
    register_pre_dense=_register_pre_dense,
    register_npu=_register_npu,
)
