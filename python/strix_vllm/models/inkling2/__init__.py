# SPDX-License-Identifier: GPL-3.0-only
"""Inkling-2: looped attention, relative attention and short conv forwards."""

from .. import ModelPlugin


def _register_post_dense() -> None:
    from . import attn_res, model, qr_rel, sconv

    model.register()
    attn_res.register()
    sconv.register()
    qr_rel.register()


def _register_npu() -> None:
    from . import npu

    npu.register()


PLUGIN = ModelPlugin(
    name="inkling2",
    architectures=(
        "Inkling2LoopForConditionalGeneration",
        "Inkling2ForConditionalGeneration",
        "Inkling2DSparkModel",
    ),
    arch_gates={
        "dense_w8": (
            "Inkling2LoopForConditionalGeneration",
            "Inkling2ForConditionalGeneration",
        ),
        # Only the looped model was measured at speculative verify sizes.
        "dense_w8_verify": ("Inkling2LoopForConditionalGeneration",),
    },
    register_post_dense=_register_post_dense,
    register_npu=_register_npu,
)
