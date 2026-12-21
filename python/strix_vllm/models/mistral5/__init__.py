# SPDX-License-Identifier: GPL-3.0-only
"""Mistral Large 5 (NemoChonk): the gfx1151 device gates and routed MXFP4
experts.

The fork's `vllm.models.mistral.mistral5.amd` is written for gfx950
(CDNA4 microscaling MFMA) and gates the whole family on it; the hooks in
`models/mistral5/ops.py` relax those gates on gfx1151 and put the routed MXFP4
experts on the strix kernels.
"""

from .. import ModelPlugin


def _register_pre_dense() -> None:
    from . import ops

    ops.register()


def _register_npu() -> None:
    from . import npu

    npu.register()


PLUGIN = ModelPlugin(
    name="mistral5",
    architectures=(
        "Mistral5ForCausalLM",
        "Mistral5ForConditionalGeneration",
        "Mistral5MTP",
    ),
    arch_gates={
        "dense_w8": (
            "Mistral5ForCausalLM",
            "Mistral5ForConditionalGeneration",
        ),
        "dense_w8_verify": (
            "Mistral5ForCausalLM",
            "Mistral5ForConditionalGeneration",
        ),
    },
    register_pre_dense=_register_pre_dense,
    register_npu=_register_npu,
)
