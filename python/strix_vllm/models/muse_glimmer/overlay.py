# SPDX-License-Identifier: GPL-3.0-only
"""Load-time GSQ-RCO dense overlay for Muse-Glimmer-1.5-30B (`STRIX_MUSE_OVERLAY`).

Reuses `apply_dense_overlay` from `mistral5.overlay` so `lut16g32`, `w5g32`,
`w4g32`, `w8g32` (re-packed to `w8g128` at load time), and `norm` tensors apply
identically onto `MuseGlimmerForCausalLM` / `MuseGlimmerForConditionalGeneration`
without modifying the stock BF16 checkpoint or its vision encoder / DFlash2 draft.
"""

from __future__ import annotations

import logging
import os

from strix_vllm import disabled

_installed = False


def _log(msg: str) -> None:
    try:
        from vllm.logger import init_logger

        init_logger("vllm.strix_vllm.models.muse_glimmer.overlay").info(
            "libstrix: %s", msg
        )
    except Exception:
        logging.getLogger(__name__).info("libstrix: %s", msg)


def register() -> None:
    """Hook MuseGlimmer `load_weights` when `STRIX_MUSE_OVERLAY` is set."""
    global _installed
    if _installed or disabled("muse_overlay"):
        return
    ov_path = os.environ.get("STRIX_MUSE_OVERLAY", "").strip()
    if not ov_path:
        return

    try:
        from vllm.model_executor.models import muse_glimmer as mg_mod
    except ImportError:
        return

    from strix_vllm.models.mistral5.overlay import apply_dense_overlay

    hooked = 0
    for cls_name in ("MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration"):
        cls = getattr(mg_mod, cls_name, None)
        if cls is None:
            continue
        orig = cls.load_weights
        if getattr(orig, "_strix_overlay", False):
            continue

        def _make_loader(orig_fn, path_str):
            def _load_weights(self, weights):
                loaded = orig_fn(self, weights)
                if not getattr(self, "_strix_dense_overlay_applied", False):
                    counts = apply_dense_overlay(self, path_str)
                    self._strix_dense_overlay_applied = True
                    _log(
                        f"muse_glimmer dense overlay {os.path.basename(path_str)}: "
                        + ", ".join(f"{k}={v}" for k, v in counts.items() if v)
                    )
                return loaded

            _load_weights._strix_overlay = True  # type: ignore[attr-defined]
            return _load_weights

        cls.load_weights = _make_loader(orig, ov_path)
        hooked += 1

    if hooked:
        _installed = True
