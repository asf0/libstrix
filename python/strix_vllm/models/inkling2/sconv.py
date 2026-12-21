# SPDX-License-Identifier: GPL-3.0-only
"""Inkling 2 hidden-stream short conv (`short_conv`) on strix::inkling2_sconv_bf16.

The ROCm Inkling2 port defines `short_conv` in `vllm/models/inkling2/amd/ops/sconv.py`
and imports it by name into `vllm/models/inkling2/amd/sconv.py` (`Inkling2ShortConv.forward`,
which `model.py` and `loop.py` call via `layer.attn_sconv` / `layer.mlp_sconv`;
`vllm/models/inkling2/__init__.py` resolves `short_conv` lazily from `ops.sconv`).
This module rebinds both bindings to a wrapper that runs `strix::inkling2_sconv_bf16`
for supported geometries and falls back cleanly to the Triton kernel otherwise.

`STRIX_DISABLE=inkling2_sconv` keeps Triton.
"""

from __future__ import annotations

import importlib

import torch

NAME = "inkling2_sconv"
MODULES = (
    "vllm.models.inkling2.amd.ops.sconv",
    "vllm.models.inkling2.amd.sconv",
)

MAX_WIDTH = 8

_geom_ok: dict[tuple[int, int, int, int, torch.dtype], bool] = {}
_logged: set[tuple[int, int, bool]] = set()


def _aux_ok(
    tensor: torch.Tensor | None,
    shape: tuple[int, int],
    device: torch.device,
    compiling: bool = False,
) -> bool:
    if tensor is None:
        return True
    t = shape[0]
    return (
        tensor.dim() == 2
        and tensor.device == device
        and tensor.dtype == torch.bfloat16
        and tensor.shape == shape
        and tensor.is_contiguous()
        and (compiling or t == 0 or tensor.data_ptr() % 16 == 0)
    )


def takes(
    x: torch.Tensor,
    weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    stream_offset: int,
    stream_width: int,
    addend: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> bool:
    """Whether `strix::inkling2_sconv_bf16` accepts this call."""
    compiling = torch.compiler.is_compiling()

    if not (
        x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and weight.dim() == 2
        and weight.device == x.device
        and weight.dtype in (torch.bfloat16, torch.float32)
        and weight.is_contiguous()
        and cache.dim() == 4
        and cache.device == x.device
        and cache.dtype == torch.bfloat16
        and cache.stride(3) == 1
    ):
        return False

    t, c = x.shape
    w = weight.shape[1]
    h, n, d = cache.shape[1], cache.shape[2], cache.shape[3]
    if not (
        c >= 8
        and c % 8 == 0
        and (t <= 1 or x.stride(0) % 8 == 0)
        and (compiling or t == 0 or x.data_ptr() % 16 == 0)
        and weight.shape[0] == c
        and 1 <= w <= MAX_WIDTH
        and (compiling or w != 4 or weight.data_ptr() % 16 == 0)
        and cache.stride(0) % 8 == 0
        and cache.stride(1) % 8 == 0
        and cache.stride(2) % 8 == 0
        and n > 0
        and (n & (n - 1)) == 0
        and stream_width >= 8
        and stream_width % 8 == 0
        and stream_offset >= 0
        and stream_offset % 8 == 0
        and stream_offset + stream_width <= d
        and h * stream_width == c
        and (compiling or t == 0 or cache.numel() == 0 or cache.data_ptr() % 16 == 0)
    ):
        return False

    if residual is not None and addend is None:
        return False
    shape = (t, c)
    if not (
        _aux_ok(addend, shape, x.device, compiling)
        and _aux_ok(residual, shape, x.device, compiling)
        and _aux_ok(out, shape, x.device, compiling)
    ):
        return False

    if not (
        positions.dim() == 1
        and positions.device == x.device
        and positions.dtype == torch.int64
        and positions.is_contiguous()
        and positions.shape[0] >= t
        and slot_mapping.dim() == 1
        and slot_mapping.device == x.device
        and slot_mapping.dtype == torch.int64
        and slot_mapping.is_contiguous()
        and slot_mapping.shape[0] >= t
        and seq_idx.dim() == 1
        and seq_idx.device == x.device
        and seq_idx.dtype == torch.int32
        and seq_idx.is_contiguous()
        and seq_idx.shape[0] >= t
        and query_start.dim() == 1
        and query_start.device == x.device
        and query_start.dtype == torch.int32
        and query_start.is_contiguous()
        and query_start.shape[0] >= t
        and block_table.dim() == 2
        and block_table.device == x.device
        and block_table.dtype == torch.int32
        and block_table.stride(1) == 1
        and (t == 0 or block_table.shape[1] >= 1)
    ):
        return False

    key = (c, stream_width, stream_offset, w, weight.dtype)
    ok = _geom_ok.get(key)
    if ok is None:
        import strix

        ok = _geom_ok[key] = (
            strix.select(
                NAME,
                channels=c,
                stream_width=stream_width,
                stream_offset=stream_offset,
                width=w,
                dtype=torch.bfloat16,
                weight_dtype=weight.dtype,
                cache_dtype=torch.bfloat16,
            )
            is not None
        )
    return ok


def _log(c: int, w: int, hip: bool) -> None:
    key = (c, w, hip)
    if key in _logged:
        return
    _logged.add(key)
    try:
        from vllm.logger import init_logger
    except ImportError:
        return
    init_logger(f"vllm.{__name__}").info(
        "libstrix: Inkling2 short_conv(C=%d, W=%d) -> %s",
        c,
        w,
        "strix inkling2_sconv_bf16" if hip else "Triton short_conv",
    )


def wrap_short_conv(orig):
    def short_conv(
        x: torch.Tensor,
        weight: torch.Tensor,
        cache: torch.Tensor,
        positions: torch.Tensor,
        block_table: torch.Tensor,
        seq_idx: torch.Tensor,
        slot_mapping: torch.Tensor,
        query_start: torch.Tensor,
        stream_offset: int,
        stream_width: int,
        addend: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hip = takes(
            x,
            weight,
            cache,
            positions,
            block_table,
            seq_idx,
            slot_mapping,
            query_start,
            stream_offset,
            stream_width,
            addend,
            residual,
            out,
        )
        c = x.shape[1] if x.dim() >= 2 else 0
        w = weight.shape[1] if weight.dim() >= 2 else 0
        _log(c, w, hip)
        if not hip:
            return orig(
                x,
                weight,
                cache,
                positions,
                block_table,
                seq_idx,
                slot_mapping,
                query_start,
                stream_offset,
                stream_width,
                addend,
                residual,
                out,
            )
        if out is None:
            out = torch.empty(x.shape, dtype=cache.dtype, device=x.device)
        torch.ops.strix.inkling2_sconv_bf16(
            out,
            x,
            weight,
            cache,
            positions,
            block_table,
            seq_idx,
            slot_mapping,
            query_start,
            stream_offset,
            stream_width,
            (w + 1) ** -0.5,
            addend,
            residual,
        )
        return out

    short_conv._strix = True
    short_conv._strix_orig = orig
    return short_conv


def install(*modules) -> bool:
    """Rebind `short_conv` on each module that defines it; False if none changed."""
    changed = False
    wrapped = None
    for mod in modules:
        cur = getattr(mod, "short_conv", None)
        if cur is None:
            continue
        if getattr(cur, "_strix", False):
            if wrapped is None:
                wrapped = cur
            continue
        if wrapped is None:
            wrapped = wrap_short_conv(cur)
        mod.short_conv = wrapped
        changed = True
    return changed


def register() -> None:
    from strix_vllm import disabled

    if disabled(NAME):
        return
    try:
        torch.ops.strix.inkling2_sconv_bf16  # noqa: B018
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
