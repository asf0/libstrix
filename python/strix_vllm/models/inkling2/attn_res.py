# SPDX-License-Identifier: GPL-3.0-only
"""Inkling 2 block attention residual (AttnRes) on strix::inkling2_attn_res_bf16.

The ROCm Inkling2 port defines `attn_res` in `vllm/models/inkling2/amd/ops/attn_res.py`
and imports it by name into `vllm/models/inkling2/amd/model.py` (`Inkling2Model._mix`)
and `vllm/models/inkling2/amd/loop.py` (`Inkling2LoopModel`). This module rebinds all
three references to a wrapper that runs `strix::inkling2_attn_res_bf16` for supported
geometries and falls back cleanly to the Triton kernel otherwise.

`STRIX_DISABLE=inkling2_attn_res` keeps Triton.
"""

from __future__ import annotations

import importlib

import torch

NAME = "inkling2_attn_res"
MODULES = (
    "vllm.models.inkling2.amd.ops.attn_res",
    "vllm.models.inkling2.amd.model",
    "vllm.models.inkling2.amd.loop",
)

MAX_STACK = 32
MAX_QUERIES = 4
MAX_HIDDEN = 8192

_geom_ok: dict[tuple[int, int, int, torch.dtype | None], bool] = {}
_logged: set[tuple[int, int, bool]] = set()


def takes(
    stack: torch.Tensor,
    last: torch.Tensor,
    addend: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
) -> bool:
    """Whether `strix::inkling2_attn_res_bf16` accepts this call."""
    compiling = torch.compiler.is_compiling()
    if not (
        last.dim() == 2
        and last.dtype == torch.bfloat16
        and last.is_contiguous()
        and stack.dim() == 3
        and stack.dtype == torch.bfloat16
        and stack.device == last.device
        and queries.dim() == 2
        and queries.dtype == torch.float32
        and queries.is_contiguous()
        and queries.device == last.device
    ):
        return False
    t, d = last.shape
    n_stack = stack.shape[0]
    q = queries.shape[0]
    if not (
        8 <= d <= MAX_HIDDEN
        and d % 8 == 0
        and 1 <= q <= MAX_QUERIES
        and queries.shape[1] == d
        and 0 <= n_stack <= MAX_STACK
        and stack.shape[1] == t
        and stack.shape[2] == d
        and stack.stride(1) == d
        and stack.stride(2) == 1
        and (compiling or queries.data_ptr() % 16 == 0)
    ):
        return False
    if t > 0:
        if not compiling and last.data_ptr() % 16 != 0:
            return False
        if n_stack > 0:
            if not compiling and stack.data_ptr() % 16 != 0:
                return False
            if n_stack > 1 and stack.stride(0) % 8 != 0:
                return False
    if addend is not None:
        if not (
            addend.dim() == 2
            and addend.dtype == torch.bfloat16
            and addend.shape == last.shape
            and addend.is_contiguous()
            and addend.device == last.device
            and (compiling or t == 0 or addend.data_ptr() % 16 == 0)
        ):
            return False
    w_dtype: torch.dtype | None = None
    if norm_weight is not None:
        if not (
            norm_weight.dim() == 2
            and norm_weight.dtype in (torch.bfloat16, torch.float32)
            and norm_weight.shape == queries.shape
            and norm_weight.is_contiguous()
            and norm_weight.device == last.device
            and (compiling or norm_weight.data_ptr() % 16 == 0)
        ):
            return False
        w_dtype = norm_weight.dtype

    key = (d, q, n_stack, w_dtype)
    ok = _geom_ok.get(key)
    if ok is None:
        import strix

        ok = _geom_ok[key] = (
            strix.select(
                NAME,
                hidden=d,
                queries=q,
                n_stack=n_stack,
                dtype=torch.bfloat16,
                query_dtype=torch.float32,
                norm_weight_dtype=w_dtype,
            )
            is not None
        )
    return ok


def _log(d: int, q: int, hip: bool) -> None:
    key = (d, q, hip)
    if key in _logged:
        return
    _logged.add(key)
    try:
        from vllm.logger import init_logger
    except ImportError:
        return
    init_logger(f"vllm.{__name__}").info(
        "libstrix: Inkling2 attn_res(D=%d, Q=%d) -> %s",
        d,
        q,
        "strix inkling2_attn_res_bf16" if hip else "Triton attn_res",
    )


def wrap_attn_res(orig):
    def attn_res(
        stack: torch.Tensor,
        last: torch.Tensor,
        addend: torch.Tensor | None,
        queries: torch.Tensor,
        norm_weight: torch.Tensor | None,
        norm_eps: float,
        normalize_values: bool,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        hip = takes(stack, last, addend, queries, norm_weight)
        d = last.shape[-1] if last.dim() >= 1 else 0
        q = queries.shape[0] if queries.dim() >= 1 else 0
        _log(d, q, hip)
        if not hip:
            return orig(
                stack,
                last,
                addend,
                queries,
                norm_weight,
                norm_eps,
                normalize_values,
                eps,
            )
        out_dtype = last.dtype if norm_weight is not None else torch.float32
        out = torch.empty(
            (queries.shape[0], last.shape[0], last.shape[1]),
            dtype=out_dtype,
            device=last.device,
        )
        torch.ops.strix.inkling2_attn_res_bf16(
            out,
            stack,
            last,
            addend,
            queries,
            norm_weight,
            norm_eps,
            normalize_values,
            eps,
        )
        return out

    attn_res._strix = True
    attn_res._strix_orig = orig
    return attn_res


def install(*modules) -> bool:
    """Rebind `attn_res` on each module that defines it; False if none changed."""
    changed = False
    wrapped = None
    for mod in modules:
        cur = getattr(mod, "attn_res", None)
        if cur is None:
            continue
        if getattr(cur, "_strix", False):
            if wrapped is None:
                wrapped = cur
            continue
        if wrapped is None:
            wrapped = wrap_attn_res(cur)
        mod.attn_res = wrapped
        changed = True
    return changed


def register() -> None:
    from strix_vllm import disabled

    if disabled(NAME):
        return
    try:
        torch.ops.strix.inkling2_attn_res_bf16  # noqa: B018
    except (AttributeError, RuntimeError):
        return
    modules = []
    for mod_name in MODULES:
        try:
            modules.append(importlib.import_module(mod_name))
        except ImportError:
            continue
    if modules:
        install(*modules)
