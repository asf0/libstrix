# SPDX-License-Identifier: GPL-3.0-only
"""Load-time Depth-5 MTP overlay for Qwen4-35B-A3B (`Qwen4ExpMTP`).

Controlled by `STRIX_QWEN4_MTP_OVERLAY=/path/to/qwen4-mtp-d5.safetensors`.
Intercepts `Qwen4ExpMTP.load_weights` before stacked-weight remapping,
`dense_w8` packing, and `hc_ops` norm folding, so the overlaid BF16 tensors
flow cleanly through every downstream optimization across all 5 Qwen4
checkpoints (`bf16`, `fp8`, `Strix-W8`, `Strix-Mixed16`, `Strix-W4-G16`).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable

import torch

from strix_vllm import disabled
from strix_vllm.overlay_io import resolve_overlay_path

_installed = False


def _log(msg: str) -> None:
    try:
        from vllm.logger import init_logger

        init_logger("vllm.strix_vllm.models.qwen4.overlay").info("libstrix: %s", msg)
    except Exception:
        logging.getLogger(__name__).info("libstrix: %s", msg)


def _load_overlay_tensors(path: str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    resolved = resolve_overlay_path(path, env_name="STRIX_QWEN4_MTP_OVERLAY")
    tensors = load_file(str(resolved), device="cpu")
    if not tensors:
        raise ValueError(f"STRIX_QWEN4_MTP_OVERLAY is empty: {resolved}")
    return tensors


def _apply_mtp_overlay_stream(
    weights: Iterable[tuple[str, torch.Tensor]],
    overlay: dict[str, torch.Tensor],
) -> tuple[list[tuple[str, torch.Tensor]], int]:
    """Replace matching checkpoint weights by name (normalizing optional `model.` prefix)."""
    # Build lookup by canonical `mtp.*` name
    by_canon: dict[str, torch.Tensor] = {}
    for k, v in overlay.items():
        ck = k[len("model.") :] if k.startswith("model.mtp.") else k
        by_canon[ck] = v

    replaced = 0
    out: list[tuple[str, torch.Tensor]] = []
    seen_canon: set[str] = set()
    for name, w in weights:
        ck = name
        for pfx in ("model.language_model.", "language_model.", "model."):
            if ck.startswith(pfx):
                ck = ck[len(pfx) :]
                break
        if ck in by_canon:
            ov = by_canon[ck]
            if ov.shape != w.shape:
                raise ValueError(
                    f"Qwen4 MTP overlay shape mismatch for {name}: "
                    f"overlay {tuple(ov.shape)} vs checkpoint {tuple(w.shape)}"
                )
            out.append((name, ov.to(dtype=w.dtype)))
            seen_canon.add(ck)
            replaced += 1
        else:
            out.append((name, w))

    # Any overlay key missing from checkpoint stream gets appended verbatim
    for ck, ov in by_canon.items():
        if ck not in seen_canon:
            out.append((ck, ov))
            replaced += 1

    return out, replaced


def register() -> None:
    """Hook `Qwen4ExpMTP.load_weights` when `STRIX_QWEN4_MTP_OVERLAY` is set."""
    global _installed
    if _installed or disabled("qwen4_mtp_overlay"):
        return
    path = os.environ.get("STRIX_QWEN4_MTP_OVERLAY", "").strip()
    if not path:
        return

    try:
        from vllm.models.qwen4_exp.amd.mtp import Qwen4ExpMTP
    except ImportError:
        try:
            from vllm.models.qwen4_exp import Qwen4ExpMTP
        except ImportError:
            return

    orig_load = Qwen4ExpMTP.load_weights

    def _wrapped_load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        ov_path = os.environ.get("STRIX_QWEN4_MTP_OVERLAY", "").strip()
        if not ov_path:
            return orig_load(self, weights)
        overlay = _load_overlay_tensors(ov_path)
        patched, n_rep = _apply_mtp_overlay_stream(weights, overlay)
        _log(f"qwen4 MTP overlay: applied {n_rep} tensors from {ov_path}")
        return orig_load(self, patched)

    Qwen4ExpMTP.load_weights = _wrapped_load_weights  # type: ignore[method-assign]
    _installed = True
