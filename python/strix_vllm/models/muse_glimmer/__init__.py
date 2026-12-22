# SPDX-License-Identifier: GPL-3.0-only
"""Meta Muse-Glimmer-1.5 (30B BF16 & INT4 fractional_q4) plugin.

Registers XDNA2 NPU prefill overlap (auto-enabled where usable and
GPU_UTIL <= 0.82; STRIX_DISABLE=npu wins). Muse-Glimmer 1.0 FP8 is skipped
automatically because `_linear_kind` matches only BF16 / `fq4`. BF16
dense_w8 / dense_w8_verify stay controlled by
recipe env (STRIX_ENABLE=dense_w8,dense_w8_verify and STRIX_DENSE_W8_MAX_GB=28)
so existing FP8 Muse-Glimmer 1.0 recipes are unaffected.
"""

from .. import ModelPlugin


def _register_pre_dense() -> None:
    from . import abliteration, overlay

    overlay.register()
    abliteration.register()


def _register_npu() -> None:
    from . import npu

    npu.register()


PLUGIN = ModelPlugin(
    name="muse_glimmer",
    architectures=(
        "MuseGlimmerForCausalLM",
        "MuseGlimmerForConditionalGeneration",
    ),
    register_pre_dense=_register_pre_dense,
    register_npu=_register_npu,
)
