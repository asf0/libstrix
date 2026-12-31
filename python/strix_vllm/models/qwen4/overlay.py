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
_dense_installed = False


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


def _ensure_silu_mul_h128_op() -> bool:
    """Register `torch.ops.vllm.strix_qwen4_silu_mul_h128` for CUDA-graph /
    torch.compile-safe fused SiLU*mul + Hadamard-128 on `shared_expert.down_proj`."""
    if disabled("flint_silu_mul") or not hasattr(
        torch.ops.strix, "flint_silu_and_mul_bf16"
    ):
        return False
    if hasattr(torch.ops.vllm, "strix_qwen4_silu_mul_h128"):
        return True
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        return False

    hip_op = torch.ops.strix.flint_silu_and_mul_bf16

    def _silu_mul_h128(gate_up: torch.Tensor) -> torch.Tensor:
        d = gate_up.shape[-1] // 2
        if (
            gate_up.is_cuda
            and gate_up.dtype == torch.bfloat16
            and gate_up.dim() == 2
            and gate_up.stride(1) == 1
            and d % 128 == 0
            and (gate_up.shape[0] <= 1 or gate_up.stride(0) % 8 == 0)
            and (gate_up.shape[0] == 0 or (gate_up.data_ptr() & 15) == 0)
        ):
            out = torch.empty(
                (gate_up.shape[0], d), dtype=gate_up.dtype, device=gate_up.device
            )
            if gate_up.shape[0] > 0:
                hip_op(out, gate_up, True)
            return out
        import torch.nn.functional as F
        from strix_vllm import npu as _npu

        g, u = gate_up.chunk(2, dim=-1)
        y = F.silu(g) * u
        return _npu.rotate_bf16(y.reshape(-1, d), 1).reshape(*gate_up.shape[:-1], d)

    def _silu_mul_h128_fake(gate_up: torch.Tensor) -> torch.Tensor:
        d = gate_up.shape[-1] // 2
        return torch.empty(
            (*gate_up.shape[:-1], d), dtype=gate_up.dtype, device=gate_up.device
        )

    direct_register_custom_op(
        op_name="strix_qwen4_silu_mul_h128",
        op_func=_silu_mul_h128,
        fake_impl=_silu_mul_h128_fake,
    )
    return True


def _configure_h128_decode_fusions(root: torch.nn.Module) -> None:
    """Enable `torch.compile` / CUDA-graph-safe fused `silu_and_mul + hadamard128`
    on Qwen4 `shared_expert` (`Qwen3MoeMLP`) when `down_proj` has `_strix_hadamard128=True`."""
    if not _ensure_silu_mul_h128_op():
        return
    lm = getattr(root, "language_model", root)
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return
    patched_classes: set[type] = set()
    n_shared = 0
    for layer in layers:
        sh = getattr(getattr(layer, "mlp", None), "shared_expert", None)
        dp = getattr(sh, "down_proj", None)
        if (
            sh is None
            or dp is None
            or not getattr(dp, "_strix_hadamard128", False)
            or getattr(dp, "tp_size", 1) != 1
            or getattr(dp, "bias", None) is not None
            or not hasattr(getattr(dp, "quant_method", None), "apply_prerotated")
        ):
            continue
        sh._strix_h128_silu_down = True
        n_shared += 1
        cls = type(sh)
        if cls not in patched_classes and not getattr(cls.forward, "_strix_q4_h128", False):
            orig_fwd = cls.forward

            def _make_fwd(orig):
                def _fwd(self, x):
                    if not getattr(self, "_strix_h128_silu_down", False):
                        return orig(self, x)
                    gate_up, _ = self.gate_up_proj(x)
                    out = torch.ops.vllm.strix_qwen4_silu_mul_h128(gate_up)
                    out = self.down_proj.quant_method.apply_prerotated(
                        self.down_proj, out
                    )
                    if self.expert_gate is not None:
                        out = torch.nn.functional.sigmoid(self.expert_gate(x)[0]) * out
                    return out

                _fwd._strix_q4_h128 = True
                return _fwd

            cls.forward = _make_fwd(orig_fwd)  # type: ignore[method-assign]
            patched_classes.add(cls)
    if n_shared > 0:
        _log(
            f"qwen4 H128 decode fusions active: {n_shared} shared_expert silu+H128 -> down_proj"
        )


def _register_dense_overlay() -> None:
    """Install generic `strix_overlay_v1` dense overlay hooks for Qwen4 checkpoints.

    Auto-activates when `STRIX_QWEN4_OVERLAY` is set or when the checkpoint
    directory contains a baked `strix_overlay.safetensors`; zero-overhead no-op
    otherwise.
    """
    global _dense_installed
    if _dense_installed or disabled("qwen4_overlay"):
        return
    try:
        from vllm.models.qwen4_exp.amd import model as qm
    except ImportError:
        try:
            from vllm.models import qwen4_exp as qm
        except ImportError:
            return

    from strix_vllm.models.mistral5.overlay import install_dense_overlay_hooks

    classes = [
        getattr(qm, n, None)
        for n in (
            "Qwen4ExpForConditionalGeneration",
            "Qwen4ExpForCausalLM",
            "Qwen4MoeForConditionalGeneration",
            "Qwen4MoeForCausalLM",
        )
    ]
    classes = [c for c in classes if c is not None]
    if not classes:
        return
    install_dense_overlay_hooks(
        classes,
        env_var="STRIX_QWEN4_OVERLAY",
        baked_env_name="qwen4_baked_overlay",
        log_label="qwen4",
        post_apply_fn=_configure_h128_decode_fusions,
    )
    _dense_installed = True


def register() -> None:
    """Hook `Qwen4ExpMTP.load_weights` (MTP overlay) and dense `strix_overlay_v1`."""
    _register_dense_overlay()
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
