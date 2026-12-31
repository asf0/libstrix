# SPDX-License-Identifier: GPL-3.0-only
"""Cascade model-family gates for libstrix."""

from .. import ModelPlugin


def _register_pre_dense() -> None:
    from . import overlay

    overlay.register()


def _register_post_dense() -> None:
    from . import mamba, routing

    mamba.register()
    routing.register()


def _register_npu() -> None:
    from . import npu

    npu.register()


PLUGIN = ModelPlugin(
    name="cascade",
    architectures=("NemotronHForCausalLM",),
    arch_gates={
        "dense_w8": ("NemotronHForCausalLM",),
        "dense_w8_verify": ("NemotronHForCausalLM",),
        "moe_gemm_relu2": ("NemotronHForCausalLM",),
    },
    register_pre_dense=_register_pre_dense,
    register_post_dense=_register_post_dense,
    register_npu=_register_npu,
)
