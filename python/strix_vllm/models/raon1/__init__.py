# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini: fused-mHC forward, prefill and decode kernels, NPU prefill."""

from .. import ModelPlugin


def _register_post_dense() -> None:
    from . import decode, mini, prefill

    mini.register()
    prefill.register()
    decode.register()


def _register_npu() -> None:
    # Auto-enabled where the NPU is usable (GPU_UTIL <= 0.82), and after mini:
    # it wraps the fused-mHC forward and fills mini.shared_late.
    from . import npu

    npu.register()


PLUGIN = ModelPlugin(
    name="raon1",
    architectures=("Raon1MiniForCausalLM",),
    arch_gates={
        "dense_w8": ("Raon1MiniForCausalLM",),
        "dense_w8_verify": ("Raon1MiniForCausalLM",),
    },
    register_post_dense=_register_post_dense,
    register_npu=_register_npu,
)
