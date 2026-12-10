# SPDX-License-Identifier: GPL-3.0-only
"""Inkling 2 attention-prologue Q/R clipping and sheared relative logits
(`_qr_rel_kernel` / `qr_clip_rel_tokens`) on strix::inkling2_qr_rel_bf16.

The ROCm Inkling2 port defines `attention_prologue` and `_qr_rel_kernel` in
`vllm/models/inkling2/amd/ops/sconv.py` (with `qr_clip_rel_tokens` in
`ops/norm.py`). Whenever `qr_tokens > 0` (always on an int8 KV cache, and for
prefill >= 2048 tokens on bf16 KV), `attention_prologue` runs the K/V convs
(via `sconv.kv_conv_prefill` -> `strix::inkling2_kv_conv`) and then launches
`_qr_rel_kernel[grid](...)` by module-global lookup.

This module replaces `sconv._qr_rel_kernel` with a subscriptable proxy that
routes supported calls to `strix::inkling2_qr_rel_bf16` without touching
`attention_prologue`, `sconv.kv_conv_prefill`, or `sconv.short_conv`, and
falls back cleanly to the Triton kernel for unsupported geometries.

`STRIX_DISABLE=inkling2_qr_rel` keeps Triton.
"""

from __future__ import annotations

import importlib

import torch

NAME = "inkling2_qr_rel"
MODULES = ("vllm.models.inkling2.amd.ops.sconv",)

SHIFT_PAD = 512
REL_PAD = 256
MAX_D_REL = 64

_geom_ok: dict[tuple[int, int, int | None, torch.dtype, torch.dtype, bool], bool] = {}
_logged: set[tuple[int, int, int, int | None, bool, bool]] = set()


def takes(
    q: torch.Tensor,
    r: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    tau: torch.Tensor | None,
    rel_proj: torch.Tensor | None,
    q_out: torch.Tensor,
    rel_out: torch.Tensor,
    seq_idx: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    *,
    r_only: bool = False,
) -> bool:
    """Whether `strix::inkling2_qr_rel_bf16` accepts this call."""
    compiling = torch.compiler.is_compiling()

    if not (
        q.dim() == 3
        and q.dtype == torch.bfloat16
        and q.stride(2) == 1
        and r.dim() == 3
        and r.device == q.device
        and r.dtype == torch.bfloat16
        and r.stride(2) == 1
        and q_scale.dim() == 2
        and q_scale.device == q.device
        and q_scale.dtype in (torch.bfloat16, torch.float32)
        and q_scale.is_contiguous()
        and r_scale.dim() == 2
        and r_scale.device == q.device
        and r_scale.dtype in (torch.bfloat16, torch.float32)
        and r_scale.is_contiguous()
        and q_out.dim() == 3
        and q_out.device == q.device
        and q_out.dtype == torch.bfloat16
        and q_out.is_contiguous()
        and rel_out.dim() == 3
        and rel_out.device == q.device
        and rel_out.dtype == torch.bfloat16
        and rel_out.is_contiguous()
    ):
        return False

    t, hq, d = q.shape
    d_rel = r.shape[2]
    if not (
        hq >= 1
        and d >= 8
        and d % 8 == 0
        and (hq == 1 or q.stride(1) == d)
        and (t <= 1 or q.stride(0) % 8 == 0)
        and r.shape[0] == t
        and r.shape[1] == hq
        and 16 <= d_rel <= MAX_D_REL
        and d_rel % 16 == 0
        and (hq == 1 or r.stride(1) == d_rel)
        and (t <= 1 or r.stride(0) % 8 == 0)
        and q_scale.shape == (hq, d)
        and r_scale.shape == (hq, d_rel)
        and q_out.shape == (t, hq, d)
    ):
        return False

    if not compiling:
        if q_scale.data_ptr() % 16 != 0 or r_scale.data_ptr() % 16 != 0:
            return False
        if t > 0 and (
            q.data_ptr() % 16 != 0
            or r.data_ptr() % 16 != 0
            or q_out.data_ptr() % 16 != 0
            or rel_out.data_ptr() % 16 != 0
        ):
            return False

    if tau is not None and not (
        tau.dim() == 1
        and tau.device == q.device
        and tau.dtype == torch.float32
        and tau.is_contiguous()
        and tau.shape[0] >= t
    ):
        return False

    extent: int | None
    if r_only:
        if rel_out.shape[0] < t or rel_out.shape[1] != hq or rel_out.shape[2] != d_rel:
            return False
        extent = None
    else:
        if (
            rel_proj is None
            or seq_idx is None
            or cu_seqlens_q is None
            or seq_lens is None
        ):
            return False
        if not (
            rel_proj.dim() == 3
            and rel_proj.device == q.device
            and rel_proj.dtype == torch.bfloat16
            and rel_proj.is_contiguous()
            and rel_proj.shape[0] == 8
            and rel_proj.shape[1] == d_rel + 1
            and rel_proj.shape[2] > SHIFT_PAD
        ):
            return False
        extent = rel_proj.shape[2] - SHIFT_PAD
        if not (
            extent >= 8
            and extent % 8 == 0
            and rel_out.shape[0] >= t
            and rel_out.shape[1] == hq
            and rel_out.shape[2] == extent + REL_PAD
            and (compiling or t == 0 or rel_proj.data_ptr() % 16 == 0)
            and seq_idx.dim() == 1
            and seq_idx.device == q.device
            and seq_idx.dtype == torch.int32
            and seq_idx.is_contiguous()
            and seq_idx.shape[0] >= t
            and cu_seqlens_q.dim() == 1
            and cu_seqlens_q.device == q.device
            and cu_seqlens_q.dtype == torch.int32
            and cu_seqlens_q.is_contiguous()
            and (t == 0 or cu_seqlens_q.shape[0] >= 2)
            and seq_lens.dim() == 1
            and seq_lens.device == q.device
            and seq_lens.dtype == torch.int32
            and seq_lens.is_contiguous()
            and (t == 0 or seq_lens.shape[0] >= 1)
        ):
            return False

    if compiling:
        return True

    key = (d, d_rel, extent, q_scale.dtype, r_scale.dtype, r_only)
    ok = _geom_ok.get(key)
    if ok is None:
        import strix

        ok = _geom_ok[key] = (
            strix.select(
                NAME,
                head_dim=d,
                d_rel=d_rel,
                extent=extent,
                dtype=torch.bfloat16,
                q_scale_dtype=q_scale.dtype,
                r_scale_dtype=r_scale.dtype,
                r_only=r_only,
            )
            is not None
        )
    return ok


def _log(
    hq: int,
    d: int,
    d_rel: int,
    extent: int | None,
    r_only: bool,
    hip: bool,
) -> None:
    key = (hq, d, d_rel, extent, r_only, hip)
    if key in _logged:
        return
    _logged.add(key)
    try:
        from vllm.logger import init_logger
    except ImportError:
        return
    init_logger(f"vllm.{__name__}").info(
        "libstrix: Inkling2 qr_rel(HQ=%d, D=%d, D_REL=%d, E=%s, r_only=%s) -> %s",
        hq,
        d,
        d_rel,
        "-" if extent is None else str(extent),
        r_only,
        "strix inkling2_qr_rel_bf16" if hip else "Triton _qr_rel_kernel",
    )


def qr_clip_rel(
    q: torch.Tensor,
    r: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    tau: torch.Tensor | None,
    rel_proj: torch.Tensor | None,
    q_out: torch.Tensor,
    rel_out: torch.Tensor,
    seq_idx: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    *,
    clip_threshold: float,
    rel_threshold: float,
    clip_eps: float = 1e-6,
    r_only: bool = False,
) -> None:
    """Direct `torch.compile`- and CUDA-graph-safe entry point for
    `strix::inkling2_qr_rel_bf16`."""
    torch.ops.strix.inkling2_qr_rel_bf16(
        q_out,
        rel_out,
        q,
        r,
        q_scale,
        r_scale,
        tau,
        None if r_only else rel_proj,
        None if r_only else seq_idx,
        None if r_only else cu_seqlens_q,
        None if r_only else seq_lens,
        float(clip_threshold),
        float(rel_threshold),
        float(clip_eps),
        r_only,
    )


class _QrRelProxy:
    """Drop-in replacement for `sconv._qr_rel_kernel` supporting Triton's
    `kernel[grid](...)` call syntax."""

    _strix = True

    def __init__(self, orig) -> None:
        self._strix_orig = orig

    def __getattr__(self, name: str):
        return getattr(self._strix_orig, name)

    def __getitem__(self, grid):
        orig = self._strix_orig

        def launch(
            q: torch.Tensor,
            r: torch.Tensor,
            q_scale: torch.Tensor,
            r_scale: torch.Tensor,
            tau: torch.Tensor | None,
            rel_proj: torch.Tensor | None,
            q_out: torch.Tensor,
            rel_out: torch.Tensor,
            seq_idx: torch.Tensor | None,
            cu_seqlens_q: torch.Tensor | None,
            seq_lens: torch.Tensor | None,
            num_tokens: int,
            stride_q: int,
            stride_r: int,
            clip_threshold: float,
            rel_threshold: float,
            clip_eps: float,
            **kwargs,
        ):
            r_only = bool(kwargs.get("R_ONLY", False))
            has_tau = bool(kwargs.get("HAS_TAU", tau is not None))
            tau_arg = tau if has_tau else None

            strides_match = (
                q.dim() == 3
                and r.dim() == 3
                and 0 <= num_tokens <= q.shape[0]
                and num_tokens <= r.shape[0]
                and num_tokens <= q_out.shape[0]
                and stride_q == q.stride(0)
                and stride_r == r.stride(0)
            )
            if strides_match:
                if num_tokens != q.shape[0]:
                    q_in = q[:num_tokens]
                    r_in = r[:num_tokens]
                    q_o = q_out[:num_tokens]
                    rel_o = rel_out[:num_tokens] if r_only else rel_out
                    tau_in = None if tau_arg is None else tau_arg[:num_tokens]
                else:
                    q_in, r_in, q_o, rel_o, tau_in = q, r, q_out, rel_out, tau_arg
                hip = takes(
                    q_in,
                    r_in,
                    q_scale,
                    r_scale,
                    tau_in,
                    rel_proj,
                    q_o,
                    rel_o,
                    seq_idx,
                    cu_seqlens_q,
                    seq_lens,
                    r_only=r_only,
                )
            else:
                q_in = r_in = q_o = rel_o = tau_in = None
                hip = False

            if not torch.compiler.is_compiling():
                hq = q.shape[1] if q.dim() >= 2 else 0
                d = q.shape[2] if q.dim() >= 3 else 0
                d_rel = r.shape[2] if r.dim() >= 3 else 0
                ext = (
                    None
                    if r_only or rel_proj is None or rel_proj.dim() < 3
                    else rel_proj.shape[2] - SHIFT_PAD
                )
                _log(hq, d, d_rel, ext, r_only, hip)

            if not hip:
                return orig[grid](
                    q,
                    r,
                    q_scale,
                    r_scale,
                    tau,
                    rel_proj,
                    q_out,
                    rel_out,
                    seq_idx,
                    cu_seqlens_q,
                    seq_lens,
                    num_tokens,
                    stride_q,
                    stride_r,
                    clip_threshold,
                    rel_threshold,
                    clip_eps,
                    **kwargs,
                )

            assert q_in is not None and r_in is not None
            assert q_o is not None and rel_o is not None
            qr_clip_rel(
                q_in,
                r_in,
                q_scale,
                r_scale,
                tau_in,
                rel_proj,
                q_o,
                rel_o,
                seq_idx,
                cu_seqlens_q,
                seq_lens,
                clip_threshold=clip_threshold,
                rel_threshold=rel_threshold,
                clip_eps=clip_eps,
                r_only=r_only,
            )

        return launch


def wrap_qr_rel_kernel(orig):
    return _QrRelProxy(orig)


def install(*modules) -> bool:
    """Rebind `_qr_rel_kernel` on each module that defines it; False if none changed."""
    changed = False
    wrapped = None
    for mod in modules:
        cur = getattr(mod, "_qr_rel_kernel", None)
        if cur is None:
            continue
        if getattr(cur, "_strix", False):
            if wrapped is None:
                wrapped = cur
            continue
        if wrapped is None:
            wrapped = wrap_qr_rel_kernel(cur)
        mod._qr_rel_kernel = wrapped
        changed = True
    return changed


def register() -> None:
    from strix_vllm import disabled

    if disabled(NAME):
        return
    try:
        torch.ops.strix.inkling2_qr_rel_bf16  # noqa: B018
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
