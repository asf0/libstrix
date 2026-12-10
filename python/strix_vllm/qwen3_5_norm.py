# SPDX-License-Identifier: GPL-3.0-only
"""Qwen3.5 / 3.6 / 3.8 RMSNorm on strix::gemma_rmsnorm_bf16.

On ROCm the fork's Qwen3.5 model (vllm/models/qwen3_5/amd/model.py) does not
use vLLM's GemmaRMSNorm custom op: its own Qwen3_5RMSNorm calls the Triton
gemma_rmsnorm / gemma_fused_add_rmsnorm of models/minimax_m3/amd/ops,
imported into the model module by name: two per decoder layer and the final
norm (the MTP head imports the same class). The plugin rebinds the two names
in the model module (not in the ops module, which MiniMax also imports) to
wrappers that run the HIP kernel for the rows it takes and the Triton
functions otherwise.

The HIP kernel reproduces the Triton kernel's thread layout and summation
order (see csrc/norm/gemma_rmsnorm_bf16.hip) to give the same bits
(tests/test_gemma_rmsnorm_gpu.py compares them).
`STRIX_DISABLE=gemma_rmsnorm` keeps Triton.
"""

import importlib

import torch

NAME = "gemma_rmsnorm"
MODULE = "vllm.models.qwen3_5.amd.model"

_hidden_ok: dict[int, bool] = {}
_logged: set[tuple[int, bool]] = set()


def takes(x2: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether the HIP kernel takes rows x2 [M, N] with weight [N]."""
    n = x2.shape[-1]
    if not (
        x2.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x2.dim() == 2
        and weight.dim() == 1
        and weight.shape[0] == n
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and x2.stride(1) == 1
        and x2.stride(0) % 8 == 0
        and x2.data_ptr() % 16 == 0
    ):
        return False
    ok = _hidden_ok.get(n)
    if ok is None:
        import strix

        ok = _hidden_ok[n] = (
            strix.select(NAME, hidden=n, dtype=torch.bfloat16, weight_dtype=torch.bfloat16)
            is not None
        )
    return ok


def _log(n: int, hip: bool) -> None:
    key = (n, hip)
    if key in _logged:
        return
    _logged.add(key)
    from vllm.logger import init_logger

    init_logger(f"vllm.{__name__}").info(
        "libstrix: Qwen3.5 RMSNorm(%d) -> %s", n,
        "strix gemma_rmsnorm_bf16" if hip else "Triton gemma_rmsnorm",
    )


def wrap_rmsnorm(orig):
    def gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        n = x.shape[-1]
        x2 = x.reshape(-1, n)
        hip = takes(x2, weight)
        _log(n, hip)
        if not hip:
            return orig(x, weight, eps)
        out = torch.empty(x2.shape, dtype=x.dtype, device=x.device)
        torch.ops.strix.gemma_rmsnorm_bf16(out, x2, weight, eps)
        return out.reshape(x.shape)

    gemma_rmsnorm._strix = True
    gemma_rmsnorm._strix_orig = orig
    return gemma_rmsnorm


def wrap_fused_add_rmsnorm(orig):
    def gemma_fused_add_rmsnorm(
        x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = x.shape[-1]
        x2 = x.reshape(-1, n)
        r2 = residual.reshape(-1, n)
        hip = (
            takes(x2, weight)
            and r2.shape == x2.shape
            and r2.dtype == x2.dtype
            and r2.stride(1) == 1
            and r2.stride(0) % 8 == 0
            and r2.data_ptr() % 16 == 0
        )
        _log(n, hip)
        if not hip:
            return orig(x, residual, weight, eps)
        out = torch.empty(x2.shape, dtype=x.dtype, device=x.device)
        res_out = torch.empty(x2.shape, dtype=x.dtype, device=x.device)
        torch.ops.strix.gemma_rmsnorm_bf16(out, x2, weight, eps, r2, res_out)
        # As the fork's: both outputs take the input's shape.
        return out.reshape(x.shape), res_out.reshape(x.shape)

    gemma_fused_add_rmsnorm._strix = True
    gemma_fused_add_rmsnorm._strix_orig = orig
    return gemma_fused_add_rmsnorm


def install(module) -> bool:
    """Rebind the module's gemma_rmsnorm / gemma_fused_add_rmsnorm; False when
    it has neither or they are already the plugin's."""
    rms = getattr(module, "gemma_rmsnorm", None)
    add = getattr(module, "gemma_fused_add_rmsnorm", None)
    if rms is None or add is None or getattr(add, "_strix", False):
        return False
    module.gemma_rmsnorm = wrap_rmsnorm(rms)
    module.gemma_fused_add_rmsnorm = wrap_fused_add_rmsnorm(add)
    return True


def register() -> None:
    from strix_vllm import disabled

    if disabled(NAME):
        return
    try:
        torch.ops.strix.gemma_rmsnorm_bf16  # noqa: B018
        module = importlib.import_module(MODULE)
    except (AttributeError, ImportError, RuntimeError):
        return
    install(module)
