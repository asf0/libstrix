# SPDX-License-Identifier: GPL-3.0-only
"""Gemma-4 MoE routing on strix::gemma4_routing_bf16.

`vllm.model_executor.models.gemma4` implements Gemma-4's MoE router in
`Gemma4Router.routing_function`, which looks up the module global
`gemma4_fused_routing_kernel_triton` (launching Triton `_gemma4_routing_kernel`)
on ROCm/CUDA. This module rebinds `gemma4_fused_routing_kernel_triton` on
`vllm.model_executor.models.gemma4` to a `torch.compile`-safe wrapper that
dispatches supported geometries to `strix::gemma4_routing_bf16` and falls back
cleanly to Triton otherwise.

`STRIX_DISABLE=gemma4_routing` keeps Triton.
"""

from __future__ import annotations

import importlib

import torch

NAME = "gemma4_routing"
MODULE = "vllm.model_executor.models.gemma4"

MAX_EXPERTS = 512
MAX_TOP_K = 16

_geom_ok: dict[tuple[int, int, str, str | None], bool] = {}
_logged: set[tuple[int, int, bool]] = set()


def _dtype_name(dtype: torch.dtype) -> str | None:
    if dtype == torch.float32:
        return "fp32"
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    return None


def _is_pad_dtype(dtype: torch.dtype) -> bool:
    return dtype in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    )


@torch.compiler.assume_constant_result
def _select_geometry(
    num_experts: int,
    topk: int,
    dtype_name: str,
    scale_dtype_name: str | None,
) -> bool:
    key = (num_experts, topk, dtype_name, scale_dtype_name)
    ok = _geom_ok.get(key)
    if ok is None:
        import strix

        ok = _geom_ok[key] = (
            strix.select(
                NAME,
                num_experts=num_experts,
                top_k=topk,
                dtype=dtype_name,
                scale_dtype=scale_dtype_name,
            )
            is not None
        )
    return ok


@torch.compiler.assume_constant_result
def _log_once(num_experts: int, topk: int, hip: bool) -> None:
    key = (num_experts, topk, hip)
    if key in _logged:
        return
    _logged.add(key)
    try:
        from vllm.logger import init_logger
    except ImportError:
        return
    init_logger(f"vllm.{__name__}").info(
        "libstrix: Gemma-4 MoE routing(E=%d, top_k=%d) -> %s",
        num_experts,
        topk,
        "strix gemma4_routing_bf16" if hip else "Triton _gemma4_routing_kernel",
    )


def takes(
    gating_output: torch.Tensor,
    topk: int,
    per_expert_scale: torch.Tensor | None,
    is_padding: torch.Tensor | None = None,
) -> bool:
    """Whether `strix::gemma4_routing_bf16` accepts this call's geometry and dtypes."""
    if not (
        gating_output.dim() == 2
        and isinstance(topk, int)
        and not isinstance(topk, bool)
    ):
        return False
    dtype_name = _dtype_name(gating_output.dtype)
    if dtype_name is None:
        return False
    num_experts = gating_output.shape[1]
    if not (
        1 <= num_experts <= MAX_EXPERTS
        and 1 <= topk <= MAX_TOP_K
        and topk <= num_experts
    ):
        return False

    scale_dtype_name: str | None = None
    if per_expert_scale is not None:
        if not (
            per_expert_scale.device == gating_output.device
            and per_expert_scale.dim() == 1
            and per_expert_scale.shape[0] == num_experts
        ):
            return False
        scale_dtype_name = _dtype_name(per_expert_scale.dtype)
        if scale_dtype_name is None:
            return False

    if is_padding is not None:
        if not (
            is_padding.device == gating_output.device
            and is_padding.dim() == 1
            and _is_pad_dtype(is_padding.dtype)
            and is_padding.shape[0] >= gating_output.shape[0]
        ):
            return False

    return _select_geometry(num_experts, topk, dtype_name, scale_dtype_name)


def wrap_gemma4_routing(orig):
    def gemma4_fused_routing_kernel_triton(
        gating_output: torch.Tensor,
        topk: int,
        per_expert_scale: torch.Tensor | None,
        num_warps: int = 1,
        *,
        is_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hip = gating_output.is_cuda and takes(
            gating_output, topk, per_expert_scale, is_padding
        )
        num_experts = gating_output.shape[1] if gating_output.dim() == 2 else 0
        log_k = int(topk) if isinstance(topk, int) and not isinstance(topk, bool) else 0
        _log_once(num_experts, log_k, hip)
        if not hip:
            return orig(
                gating_output,
                topk,
                per_expert_scale,
                num_warps=num_warps,
                is_padding=is_padding,
            )
        if num_experts > 1 and gating_output.stride(1) != 1:
            gating_output = gating_output.contiguous()
        if per_expert_scale is not None and not per_expert_scale.is_contiguous():
            per_expert_scale = per_expert_scale.contiguous()
        if is_padding is not None and not is_padding.is_contiguous():
            is_padding = is_padding.contiguous()
        t = gating_output.shape[0]
        weights = torch.empty(
            (t, topk), dtype=torch.float32, device=gating_output.device
        )
        ids = torch.empty(
            (t, topk), dtype=torch.int32, device=gating_output.device
        )
        torch.ops.strix.gemma4_routing_bf16(
            weights, ids, gating_output, int(topk), per_expert_scale, is_padding
        )
        return weights, ids

    gemma4_fused_routing_kernel_triton._strix = True
    gemma4_fused_routing_kernel_triton._strix_orig = orig
    return gemma4_fused_routing_kernel_triton


def install(module) -> bool:
    """Rebind `module.gemma4_fused_routing_kernel_triton`; False if absent or already ours."""
    if module is None:
        return False
    fn = getattr(module, "gemma4_fused_routing_kernel_triton", None)
    if fn is None or getattr(fn, "_strix", False):
        return False
    module.gemma4_fused_routing_kernel_triton = wrap_gemma4_routing(fn)
    return True


def _has_op() -> bool:
    try:
        torch.ops.strix.gemma4_routing_bf16  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


def _try_import(name: str):
    try:
        return importlib.import_module(name)
    except (ImportError, RuntimeError):
        return None


def register() -> None:
    from strix_vllm import disabled

    if disabled(NAME) or not _has_op():
        return
    mod = _try_import(MODULE)
    if mod is not None:
        install(mod)
