# SPDX-License-Identifier: GPL-3.0-only
"""Load-time GSQ-RCO dense overlay for Nemotron-H / Cascade-3 (`STRIX_CASCADE_OVERLAY`).

Reuses `apply_dense_overlay` from `mistral5.overlay` so `lut16g32`, `w5g32`,
`w4g32`, `w8g32` (re-packed to `w8g128` at load time), `hadamard128`, and `norm`
tensors apply cleanly onto `NemotronHForCausalLM` dense/shared projections.
"""

from __future__ import annotations

import importlib
import logging

from strix_vllm import disabled

_installed = False


def _log(msg: str) -> None:
    try:
        from vllm.logger import init_logger

        init_logger("vllm.strix_vllm.models.cascade.overlay").info(
            "libstrix: %s", msg
        )
    except Exception:
        logging.getLogger(__name__).info("libstrix: %s", msg)


def register() -> None:
    """Hook NemotronH `load_weights` for explicit or baked dense overlays."""
    global _installed
    if _installed or disabled("cascade_overlay"):
        return

    from strix_vllm.models.mistral5.overlay import install_dense_overlay_hooks

    classes: list[type] = []
    seen: set[type] = set()
    for mod_name in (
        "vllm.models.nemotron_h.common.model",
        "vllm.model_executor.models.nemotron_h",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        cls = getattr(mod, "NemotronHForCausalLM", None)
        if cls is not None and cls not in seen:
            seen.add(cls)
            classes.append(cls)

    if install_dense_overlay_hooks(
        classes,
        env_var="STRIX_CASCADE_OVERLAY",
        baked_env_name="cascade_baked_overlay",
        log_label="cascade",
        logger_fn=_log,
    ):
        _installed = True
