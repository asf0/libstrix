# SPDX-License-Identifier: GPL-3.0-only
"""Flint elementwise / norm / QK-norm+RoPE ops on libstrix HIP kernels.

Replaces the three Triton kernels Flint calls on ROCm:
- `vllm.models.flint.ops.norm.rms_norm` and `fused_add_rms_norm` on
  `strix::flint_rms_norm_bf16` (gated by `STRIX_DISABLE=flint_norm`).
  `RMSNorm.forward` lives in `vllm.models.flint.ops.norm` and resolves both
  through that module's globals.
- `vllm.models.flint.ops.norm.silu_and_mul` and its by-value import
  `vllm.models.flint.model.silu_and_mul` on `strix::flint_silu_and_mul_bf16`
  (gated by `STRIX_DISABLE=flint_silu_mul`).
- `vllm.models.flint.ops.qk_norm_rope.qk_norm_rope_cache` and its by-value
  import `vllm.models.flint.model.qk_norm_rope_cache` on
  `strix::flint_qk_norm_rope_bf16` (gated by `STRIX_DISABLE=flint_qk_norm_rope`),
  covering the ROCm (`k_cache is None`, `v_cache is None`) path and falling
  back cleanly whenever a fused cache write is requested or geometry does not
  match.
"""

import importlib
import logging

import torch

NORM_NAME = "flint_norm"
SILU_NAME = "flint_silu_mul"
QK_NAME = "flint_qk_norm_rope"

NORM_MODULE = "vllm.models.flint.ops.norm"
QK_MODULE = "vllm.models.flint.ops.qk_norm_rope"
MODEL_MODULE = "vllm.models.flint.model"

_norm_ok: dict[int, bool] = {}
_silu_ok: dict[int, bool] = {}
_qk_ok: dict[int, bool] = {}
_logged: set[tuple] = set()


def _log(key: tuple, msg: str, *args) -> None:
    if key in _logged:
        return
    _logged.add(key)
    try:
        from vllm.logger import init_logger

        init_logger(f"vllm.{__name__}").info(msg, *args)
    except ImportError:
        logging.getLogger(__name__).info(msg, *args)


def _bf16_rows_ok(t: torch.Tensor) -> bool:
    return (
        t.is_cuda
        and t.dtype == torch.bfloat16
        and t.dim() == 2
        and t.stride(1) == 1
        and t.stride(0) % 8 == 0
        and t.data_ptr() % 16 == 0
    )


def _bf16_weight_ok(w: torch.Tensor, n: int, device: torch.device) -> bool:
    return (
        w.is_cuda
        and w.device == device
        and w.dtype == torch.bfloat16
        and w.dim() == 1
        and w.shape[0] == n
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
    )


def takes_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> bool:
    """Whether `strix::flint_rms_norm_bf16` takes `x` (and optional `residual`)."""
    if not _bf16_rows_ok(x):
        return False
    n = x.shape[1]
    if not _bf16_weight_ok(weight, n, x.device):
        return False
    if residual is not None and not (
        _bf16_rows_ok(residual)
        and residual.device == x.device
        and residual.shape == x.shape
    ):
        return False
    ok = _norm_ok.get(n)
    if ok is None:
        import strix

        ok = _norm_ok[n] = (
            strix.select(
                NORM_NAME,
                hidden=n,
                dtype=torch.bfloat16,
                weight_dtype=torch.bfloat16,
            )
            is not None
        )
    return ok


def takes_silu_mul(x: torch.Tensor) -> bool:
    """Whether `strix::flint_silu_and_mul_bf16` takes `x` [M, 2D]."""
    if not _bf16_rows_ok(x) or x.shape[1] % 2 != 0:
        return False
    d = x.shape[1] // 2
    ok = _silu_ok.get(d)
    if ok is None:
        import strix

        ok = _silu_ok[d] = (
            strix.select(SILU_NAME, dim=d, dtype=torch.bfloat16) is not None
        )
    return ok


def takes_qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    k_cache: torch.Tensor | None,
    v_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    launch_dependents: bool = False,
) -> bool:
    """Whether `strix::flint_qk_norm_rope_bf16` takes this call."""
    if (
        k_cache is not None
        or v_cache is not None
        or launch_dependents
        or num_q_heads <= 0
        or num_kv_heads <= 0
    ):
        return False
    if not _bf16_rows_ok(qkv):
        return False
    if qkv.shape[1] != (num_q_heads + 2 * num_kv_heads) * head_dim:
        return False
    if not (
        _bf16_weight_ok(q_weight, head_dim, qkv.device)
        and _bf16_weight_ok(k_weight, head_dim, qkv.device)
    ):
        return False
    if cos_sin_cache is not None:
        if not (
            cos_sin_cache.is_cuda
            and cos_sin_cache.device == qkv.device
            and cos_sin_cache.dtype == torch.float32
            and cos_sin_cache.dim() == 2
            and cos_sin_cache.shape[1] == head_dim
            and cos_sin_cache.stride(1) == 1
            and cos_sin_cache.stride(0) % 4 == 0
            and cos_sin_cache.data_ptr() % 16 == 0
        ):
            return False
        if not (
            positions.is_cuda
            and positions.device == qkv.device
            and positions.dim() == 1
            and positions.shape[0] == qkv.shape[0]
            and positions.dtype in (torch.int64, torch.int32)
        ):
            return False
    ok = _qk_ok.get(head_dim)
    if ok is None:
        import strix

        ok = _qk_ok[head_dim] = (
            strix.select(
                QK_NAME,
                head_dim=head_dim,
                dtype=torch.bfloat16,
                weight_dtype=torch.bfloat16,
                fused_cache=False,
            )
            is not None
        )
    return ok


def wrap_rms_norm(orig):
    def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        hip = takes_norm(x, weight)
        n = x.shape[-1] if x.dim() >= 1 else 0
        _log(
            (NORM_NAME, n, hip),
            "libstrix: Flint RMSNorm(%d) -> %s",
            n,
            "strix flint_rms_norm_bf16" if hip else "Triton rms_norm",
        )
        if not hip:
            return orig(x, weight, eps)
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        torch.ops.strix.flint_rms_norm_bf16(out, x, weight, None, float(eps))
        return out

    rms_norm._strix = True
    rms_norm._strix_orig = orig
    return rms_norm


def wrap_fused_add_rms_norm(orig):
    def fused_add_rms_norm(
        x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hip = takes_norm(x, weight, residual)
        n = x.shape[-1] if x.dim() >= 1 else 0
        _log(
            (NORM_NAME, n, hip),
            "libstrix: Flint RMSNorm(%d) -> %s",
            n,
            "strix flint_rms_norm_bf16" if hip else "Triton rms_norm",
        )
        if not hip:
            return orig(x, residual, weight, eps)
        torch.ops.strix.flint_rms_norm_bf16(x, x, weight, residual, float(eps))
        return x, residual

    fused_add_rms_norm._strix = True
    fused_add_rms_norm._strix_orig = orig
    return fused_add_rms_norm


def wrap_silu_and_mul(orig):
    def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
        hip = takes_silu_mul(x)
        d = x.shape[-1] // 2 if x.dim() >= 1 else 0
        _log(
            (SILU_NAME, d, hip),
            "libstrix: Flint silu_and_mul(%d) -> %s",
            d,
            "strix flint_silu_and_mul_bf16" if hip else "Triton silu_and_mul",
        )
        if not hip:
            return orig(x)
        out = torch.empty((x.shape[0], d), dtype=x.dtype, device=x.device)
        torch.ops.strix.flint_silu_and_mul_bf16(out, x)
        return out

    silu_and_mul._strix = True
    silu_and_mul._strix_orig = orig
    return silu_and_mul


def wrap_qk_norm_rope(orig):
    def qk_norm_rope_cache(
        qkv: torch.Tensor,
        positions: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        eps: float,
        cos_sin_cache: torch.Tensor | None,
        k_cache: torch.Tensor | None,
        v_cache: torch.Tensor | None,
        slot_mapping: torch.Tensor | None,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        launch_dependents: bool = False,
    ) -> torch.Tensor:
        hip = takes_qk_norm_rope(
            qkv,
            positions,
            q_weight,
            k_weight,
            cos_sin_cache,
            k_cache,
            v_cache,
            slot_mapping,
            num_q_heads,
            num_kv_heads,
            head_dim,
            launch_dependents,
        )
        _log(
            (QK_NAME, head_dim, cos_sin_cache is not None, hip),
            "libstrix: Flint qk_norm_rope(D=%d, rope=%s) -> %s",
            head_dim,
            cos_sin_cache is not None,
            "strix flint_qk_norm_rope_bf16" if hip else "Triton qk_norm_rope_cache",
        )
        if not hip:
            return orig(
                qkv,
                positions,
                q_weight,
                k_weight,
                eps,
                cos_sin_cache,
                k_cache,
                v_cache,
                slot_mapping,
                num_q_heads,
                num_kv_heads,
                head_dim,
                launch_dependents=launch_dependents,
            )
        q = torch.empty(
            (qkv.shape[0], num_q_heads * head_dim), dtype=qkv.dtype, device=qkv.device
        )
        if qkv.shape[0] > 0:
            torch.ops.strix.flint_qk_norm_rope_bf16(
                q,
                qkv,
                positions,
                q_weight,
                k_weight,
                cos_sin_cache,
                float(eps),
                num_q_heads,
                num_kv_heads,
                head_dim,
            )
        return q

    qk_norm_rope_cache._strix = True
    qk_norm_rope_cache._strix_orig = orig
    return qk_norm_rope_cache


def install_norm(norm_module) -> bool:
    """Rebind `rms_norm` and `fused_add_rms_norm` on `vllm.models.flint.ops.norm`."""
    if norm_module is None:
        return False
    changed = False
    rms = getattr(norm_module, "rms_norm", None)
    if rms is not None and not getattr(rms, "_strix", False):
        norm_module.rms_norm = wrap_rms_norm(rms)
        changed = True
    fused = getattr(norm_module, "fused_add_rms_norm", None)
    if fused is not None and not getattr(fused, "_strix", False):
        norm_module.fused_add_rms_norm = wrap_fused_add_rms_norm(fused)
        changed = True
    return changed


def _install_pair(ops_module, model_module, attr: str, wrap) -> bool:
    changed = False
    wrapped = None
    if ops_module is not None:
        orig = getattr(ops_module, attr, None)
        if orig is not None:
            if getattr(orig, "_strix", False):
                wrapped = orig
            else:
                wrapped = wrap(orig)
                setattr(ops_module, attr, wrapped)
                changed = True
    if model_module is not None:
        orig = getattr(model_module, attr, None)
        if orig is not None and not getattr(orig, "_strix", False):
            if wrapped is not None and getattr(wrapped, "_strix_orig", None) is orig:
                setattr(model_module, attr, wrapped)
            else:
                setattr(model_module, attr, wrap(orig))
            changed = True
    return changed


def install_silu_mul(norm_module, model_module=None) -> bool:
    """Rebind `silu_and_mul` on `ops.norm` and (when given) `flint.model`."""
    return _install_pair(norm_module, model_module, "silu_and_mul", wrap_silu_and_mul)


def install_qk_norm_rope(qk_module, model_module=None) -> bool:
    """Rebind `qk_norm_rope_cache` on `ops.qk_norm_rope` and (when given) `flint.model`."""
    return _install_pair(
        qk_module, model_module, "qk_norm_rope_cache", wrap_qk_norm_rope
    )


def _has_op(name: str) -> bool:
    try:
        getattr(torch.ops.strix, name)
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

    want_norm = not disabled(NORM_NAME) and _has_op("flint_rms_norm_bf16")
    want_silu = not disabled(SILU_NAME) and _has_op("flint_silu_and_mul_bf16")
    want_qk = not disabled(QK_NAME) and _has_op("flint_qk_norm_rope_bf16")
    if not (want_norm or want_silu or want_qk):
        return

    norm_mod = _try_import(NORM_MODULE) if (want_norm or want_silu) else None
    qk_mod = _try_import(QK_MODULE) if want_qk else None

    if want_norm:
        install_norm(norm_mod)
    if want_silu:
        install_silu_mul(norm_mod)
    if want_qk:
        install_qk_norm_rope(qk_mod)

    # Also rebind by-value imports in vllm.models.flint.model (if already
    # imported before register(), or importable now).
    if want_silu or want_qk:
        model_mod = _try_import(MODEL_MODULE)
        if want_silu:
            install_silu_mul(norm_mod, model_mod)
        if want_qk:
            install_qk_norm_rope(qk_mod, model_mod)
