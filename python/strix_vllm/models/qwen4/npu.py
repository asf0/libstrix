# SPDX-License-Identifier: GPL-3.0-only
"""Qwen3.8-Flash-Next prefill with the layers' input projections on the NPU.

On where the NPU is usable (enabled()). A prefill step of N >=
STRIX_NPU_MIN_TOKENS tokens -- one
request or several -- is split into two banks, A (the first ~N/2 tokens) and
B, each with its own attention / GDN / QSA metadata. The banks are token
ranges, like DBO microbatches: a request straddling the boundary appears in
both, its query truncated to the tokens each bank owns (bank B's suffix reads
the GDN state bank A wrote), and whole requests inside a bank are independent.
Steps that carry draft rows, or whose scheduled tokens do not line up with the
token layout, stay on the GPU path. Layers 0 and 1 run on all rows (layer 1 applies PLE, a
convolution across tokens). From layer 2 on every layer runs bank A, then bank
B, and the NPU computes each bank's input projection (GDN in_proj_qkvz +
in_proj_ba, QSA qkv_proj) while the GPU runs the other bank:

    GPU:  L[A] mixer, MoE -> pre-mix L+1[A], kick NPU   L[B] ... kick NPU   L+1[A] ...
    NPU:  in_proj L[B]                                    in_proj L+1[A]      in_proj L+1[B]

so the GPU runs no input projection from layer 3 on (layer 2's bank A projection
stays on the GPU: there is no earlier bank to hide it behind). The mixers get the
projections through stand-in modules and otherwise run vLLM's code.

The banks' metadata comes from the model state's own prepare_attn on sliced
input batches (vllm.v1.worker.gpu.ubatch_utils), cloned so the two do not share
persistent buffers; after the step the step's own metadata is rebuilt in place
for the drafter. The step runs eagerly, outside torch.compile.

Numerics: the NPU part is W8A8 with an int16 C and a bf16 epilogue on the GPU
(strix_vllm.npu): the GDN in_proj_qkvz + in_proj_ba, the QSA qkv_proj and,
with STRIX_NPU_INDEXER=1, the QSA indexer's index_qk_proj riding the QSA
panels. The epilogue writes each projection straight into the tensor its
mixer reads; the rows of a bank past the NPU's program sizes are computed by
the GPU into the same tensor. Splitting the MoE into two banks
costs 4.4 ms per layer, measured on a 16,384-token step (W4A8 experts: 48.2 ms
as one 16,384-token call, 52.6 ms as two of 8,192).

The NPU calls of the loop (kicks, the assembly of a bank's projection, the
warm-up, the per-chain stats) are torch.classes.strix.NpuGroup
(csrc/dispatch/npu_qwen.cpp) with one chunk; the loop, the metadata and the
mixers stay here.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time

import strix
import torch

from strix_vllm import disabled, npu
from strix_vllm.models.qwen4.abliteration import combine_pending, project_post_layer

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "4096")
# NPU row counts (npu.sizes): the largest is the full program, the others the
# four row-adaptive programs the runtime keeps besides it. A bank's rows past
# the largest size that fits are projected on the GPU.
_SIZES = npu.sizes("2048,4096,6144,7168,8192")
_ROWS_MAX = _SIZES[-1]
_WAKE_ROWS = _SIZES[0]
_DEBUG = os.environ.get("STRIX_NPU_DEBUG", "") not in ("", "0")
# Diagnostics: a JSONL path. Every NPU step appends one line with per-chain
# relay stats (take_stats deltas: NPU busy and kick-to-done) and the GPU
# window each chain had (events from the kick to the wait), plus per-bank GPU
# times, all read after the step's closing synchronize so nothing blocks.
_STATS = os.environ.get("STRIX_NPU_STATS") or ""
# STRIX_NPU_INDEXER=1: the QSA indexer's projection rides the QsaIn panels
# after qkv_proj (13,312 + 640 = 13,952 live columns of the 14,400 pitch: the
# last panel already runs, so the chain is not longer for it) and gets its own
# epilogue at its column offset. Unset or 0 keeps it on the GPU.
_INDEXER = os.environ.get("STRIX_NPU_INDEXER", "") not in ("", "0")


def enabled() -> bool:
    """On where the NPU is usable (npu.unavailable() is None) or forced with
    STRIX_ENABLE=npu; STRIX_DISABLE=npu turns it off."""
    return not disabled("npu") and (npu.forced() or npu.unavailable() is None)


# One copy of the stand-in and the helpers in npu.py; the names stay for the
# hooks that import them from here.
_Given = npu.Given
_pci = npu.pci
_close_quietly = npu.close_quietly


class _State:
    rt = None
    group = None  # torch.classes.strix.NpuGroup on rt (one chunk)
    k = npu.K     # native GEMM input width of the open runtime (2048 or 2560)
    failed = False
    layers: dict[int, int] = {}  # layer index -> npu shape
    wake_x: torch.Tensor | None = None
    wake_layer = 0
    step: dict | None = None  # the current step's prepare_attn arguments
    bufs: list | None = None  # per-bank query_start_loc / seq_lens buffers


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.strix_vllm.models.qwen4.npu")


def _linear_spec(mod) -> tuple[int, int, str] | None:
    """(n_out, k_in, kind) for a projection module the NPU can load, else None.
    `kind` is 'bf16' (plain bf16 weight), 'i8' (W8A8 per-channel symmetric
    int8 or excess-128 uint8 weight + weight_scale, no zero point), 'w8a16'
    (compressed-tensors W8A16 weight_packed), 'w4a16' (compressed-tensors
    symmetric W4A16 weight_packed), or a baked strix overlay ('lut16', 'w5',
    'w8g32', 'w8g128')."""
    overlay_kind = getattr(mod, "_strix_overlay_kind", None)
    if overlay_kind is not None:
        w = getattr(mod, "weight", None)
        s = getattr(mod, "weight_scale", None)
        if (
            isinstance(w, torch.Tensor)
            and w.dim() == 2
            and w.dtype == torch.uint8
            and isinstance(s, torch.Tensor)
            and s.dim() == 2
            and s.dtype == torch.bfloat16
        ):
            n_out = int(w.shape[0])
            if overlay_kind == "lut16g32":
                k_in = int(w.shape[1]) * 2
                if k_in % 32 == 0 and tuple(s.shape) == (n_out, k_in // 32):
                    return n_out, k_in, "lut16"
            elif overlay_kind == "w5g32":
                w_cols = int(w.shape[1])
                if w_cols % 5 == 0:
                    k_in = (w_cols // 5) * 8
                    if k_in % 32 == 0 and tuple(s.shape) == (n_out, k_in // 32):
                        return n_out, k_in, "w5"
            elif overlay_kind in ("w8g32", "w8g128"):
                k_in = int(w.shape[1])
                g = 128 if overlay_kind == "w8g128" else 32
                if k_in % g == 0 and tuple(s.shape) == (n_out, k_in // g):
                    return n_out, k_in, overlay_kind
        return None
    p8 = npu.w8_packed_params(mod)
    if p8 is not None:
        return int(p8[0].shape[0]), int(p8[0].shape[1]), "w8a16"
    p4 = npu.w4_packed_params(mod)
    if p4 is not None:
        return int(p4[0].shape[0]), int(p4[0].shape[1] * 2), "w4a16"
    w = getattr(mod, "weight", None)
    if w is not None and w.dim() == 2 and w.shape[0] > 0 and w.shape[1] > 0:
        if w.dtype == torch.bfloat16:
            return int(w.shape[0]), int(w.shape[1]), "bf16"
        if w.dtype in (torch.uint8, torch.int8):
            s = getattr(mod, "weight_scale", None)
            if s is None or s.numel() != w.shape[0] or s.dim() > 2 or (s.dim() == 2 and s.shape[1] != 1):
                return None
            if getattr(mod, "weight_zero_point", None) is not None or getattr(mod, "qzeros", None) is not None:
                return None
            return int(w.shape[0]), int(w.shape[1]), "i8"
    return None


def _linear_n_out(mod) -> int:
    spec = _linear_spec(mod)
    if spec is not None:
        return spec[0]
    return int(mod.weight.shape[0])


def _is_bf16_linear(mod) -> bool:
    w = getattr(mod, "weight", None)
    return (
        w is not None
        and w.dim() == 2
        and w.numel() > 0
        and w.dtype == torch.bfloat16
        and not getattr(mod, "_strix_w8_dropped", False)
        and not getattr(mod, "_strix_hadamard128", False)
    )


def _align_h128_weight(
    w: torch.Tensor, *, baked_h128: bool, keep_h128: bool
) -> torch.Tensor:
    """Align a BF16 weight matrix to target H128 space (`H128^2 = I`):
    - baked_h128 == keep_h128: no-op (already in target space).
    - baked_h128 != keep_h128: apply orthogonal H128 once along K."""
    if baked_h128 == keep_h128:
        return w
    if w.shape[1] % 128 != 0:
        raise ValueError(
            f"cannot apply H128 alignment to K={w.shape[1]} (not multiple of 128)"
        )
    return npu.rotate_bf16(w, 1)


def _module_bf16_weight(
    mod, col_slice: tuple[int, int] | None = None, *, keep_h128: bool = False
) -> torch.Tensor:
    """Contiguous bf16 [N, K] (or [N, hi-lo] for col_slice) for a bf16,
    w4a16, w8a16, or baked strix overlay projection module, aligned to H128
    space when `keep_h128=True` (or un-rotated when `keep_h128=False`)."""
    spec = _linear_spec(mod)
    if spec is None:
        raise TypeError(f"unsupported projection module {type(mod).__name__}")
    _n, _k, kind = spec
    baked_h128 = bool(getattr(mod, "_strix_hadamard128", False))
    if col_slice is not None and baked_h128 != keep_h128:
        lo, hi = col_slice
        if lo % 128 != 0 or hi % 128 != 0:
            raise ValueError(
                f"H128 alignment requires 128-aligned col_slice, got {(lo, hi)}"
            )
    if kind == "bf16":
        w = mod.weight.detach()
        if col_slice is not None:
            lo, hi = col_slice
            w = w[:, lo:hi].contiguous()
    elif kind in ("w8g32", "w8g128"):
        g = 128 if kind == "w8g128" else 32
        w_q = mod.weight
        w_s = mod.weight_scale
        if col_slice is not None:
            lo, hi = col_slice
            lo_g = (lo // g) * g
            hi_g = ((hi + g - 1) // g) * g
            w = npu.dequant_w8_rows(w_q[:, lo_g:hi_g], w_s[:, lo_g // g : hi_g // g], g)
            if lo_g != lo or hi_g != hi:
                w = w[:, lo - lo_g : hi - lo_g].contiguous()
        else:
            w = npu.dequant_w8_rows(w_q, w_s, g)
    elif kind in ("lut16", "w5"):
        w = npu.extract_bf16_rows(mod, kind)
        if col_slice is not None:
            lo, hi = col_slice
            w = w[:, lo:hi].contiguous()
    elif kind == "w8a16":
        w_q, w_s, gs = npu.w8_packed_params(mod)
        if col_slice is not None:
            lo, hi = col_slice
            if gs > 0:
                lo_g = (lo // gs) * gs
                hi_g = ((hi + gs - 1) // gs) * gs
                w = npu.dequant_w8_rows(w_q[:, lo_g:hi_g], w_s[:, lo_g // gs : hi_g // gs], gs)
                if lo_g != lo or hi_g != hi:
                    w = w[:, lo - lo_g : hi - lo_g].contiguous()
            else:
                w = npu.dequant_w8_rows(w_q[:, lo:hi], w_s, 0)
        else:
            w = npu.dequant_w8_rows(w_q, w_s, gs)
    elif kind == "w4a16":
        w_q, w_s, gs = npu.w4_packed_params(mod)
        if col_slice is not None:
            lo, hi = col_slice
            if gs > 0:
                lo_g = (lo // gs) * gs
                hi_g = ((hi + gs - 1) // gs) * gs
                w = npu.dequant_w4_rows(
                    w_q[:, lo_g // 2 : hi_g // 2], w_s[:, lo_g // gs : hi_g // gs], gs
                )
                if lo_g != lo or hi_g != hi:
                    w = w[:, lo - lo_g : hi - lo_g].contiguous()
            else:
                w = npu.dequant_w4_rows(w_q[:, lo // 2 : hi // 2], w_s, 0)
        else:
            w = npu.dequant_w4_rows(w_q, w_s, gs)
    else:
        raise TypeError(f"unsupported bf16 extraction kind {kind!r}")
    return _align_h128_weight(w, baked_h128=baked_h128, keep_h128=keep_h128)


def _quantize_bf16_i8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel symmetric int8 (csrc/npu/pack.cpp rule): scale = absmax / 127,
    codes = clamp(round_half_even(w / scale), -127, 127)."""
    f = w.detach().float()
    amax = f.abs().amax(dim=1)
    scale = amax / 127.0
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.where(scale[:, None] > 0, (f / safe[:, None]).round().clamp(-127, 127), 0.0)
    return q.to(torch.int8).contiguous(), scale.to(torch.float32).contiguous()


def _module_i8(mod, *, keep_h128: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes [N, K] int8, scales [N] fp32) for a bf16, W8A8, W8A16, W4A16, or overlay module."""
    spec = _linear_spec(mod)
    if spec is None:
        raise TypeError(f"unsupported projection module {type(mod).__name__}")
    kind = spec[2]
    if kind != "i8":
        return _quantize_bf16_i8(_module_bf16_weight(mod, keep_h128=keep_h128))
    w = mod.weight.detach()
    if w.dtype == torch.uint8:
        # strix::w8a8_prep stores excess-128 bytes (possibly row-padded).
        codes = w.contiguous().bitwise_xor(0x80).view(torch.int8)
    elif w.dtype == torch.int8:
        codes = w.contiguous()
    else:
        raise TypeError(f"unsupported projection weight dtype {w.dtype}")
    scales = mod.weight_scale.detach().to(torch.float32).reshape(-1).contiguous()
    baked_h128 = bool(getattr(mod, "_strix_hadamard128", False))
    if baked_h128 != keep_h128:
        return _quantize_bf16_i8(npu.rotate_weight((codes, scales), 1))
    return codes, scales


def _indexer_mod(layer):
    """The QSA indexer's index_qk_proj module, or None when it cannot ride the
    QSA panels (off, missing, or the fused width would pass the pitch)."""
    if not _INDEXER:
        return None
    a = getattr(layer, "self_attn", None)
    idx = getattr(getattr(a, "indexer", None), "index_qk_proj", None)
    if idx is None:
        return None
    qkv_spec = _linear_spec(getattr(a, "qkv_proj", None))
    idx_spec = _linear_spec(idx)
    if qkv_spec is None or idx_spec is None or idx_spec[2] == "i8":
        return None
    if idx_spec[1] != qkv_spec[1]:
        return None
    if qkv_spec[0] + idx_spec[0] > npu.pitch(npu.QSA_IN):
        return None
    return idx


def _indexer_weight(layer) -> torch.Tensor | None:
    idx = _indexer_mod(layer)
    if idx is None or not _is_bf16_linear(idx):
        return None
    return idx.weight


def _projection_modules(layer) -> tuple[int, tuple] | None:
    if layer.layer_type == "linear_attention":
        m = layer.linear_attn
        qkvz = getattr(m, "in_proj_qkvz", None)
        ba = getattr(m, "in_proj_ba", None)
        if qkvz is None or ba is None:
            return None
        return npu.GDN_IN, (qkvz, ba)
    if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "qkv_proj"):
        a = layer.self_attn
        idx = _indexer_mod(layer)
        if idx is not None:
            return npu.QSA_IN, (a.qkv_proj, idx)
        return npu.QSA_IN, (a.qkv_proj,)
    return None


def _projection_spec(layer) -> tuple[int, int, int] | None:
    """(shape, n_live, k_in) without allocating fused copies, or None if unsupported."""
    got = _projection_modules(layer)
    if got is None:
        return None
    shape, mods = got
    specs = [_linear_spec(m) for m in mods]
    if any(s is None for s in specs):
        return None
    k = specs[0][1]
    if any(s[1] != k for s in specs):
        return None
    n_live = sum(s[0] for s in specs)
    if n_live == 0 or n_live > npu.pitch(shape):
        return None
    return shape, n_live, k


def _projection_weight(
    layer, *, keep_h128: bool = False
) -> tuple[int, torch.Tensor | tuple[torch.Tensor, torch.Tensor]] | None:
    """(shape, weight) for the layer's fused input projection. Returns a plain
    bf16 tensor when all constituent linears are bf16 / W4A16 / W8A16 / overlay,
    or a pre-quantized (codes_i8, scales_f32) pair when any linear is W8A8
    (zero-loss loading onto the NPU)."""
    got = _projection_modules(layer)
    if got is None:
        return None
    shape, mods = got
    specs = [_linear_spec(m) for m in mods]
    if any(s is None for s in specs):
        return None
    if all(s[2] != "i8" for s in specs):
        if len(mods) == 1:
            return shape, _module_bf16_weight(mods[0], keep_h128=keep_h128)
        return shape, torch.cat(
            [_module_bf16_weight(m, keep_h128=keep_h128) for m in mods], dim=0
        )
    parts = [_module_i8(m, keep_h128=keep_h128) for m in mods]
    if len(parts) == 1:
        return shape, parts[0]
    codes = torch.cat([c for c, _ in parts], dim=0)
    scales = torch.cat([s for _, s in parts], dim=0)
    return shape, (codes, scales)


def _projection_weights(layer) -> tuple[torch.Tensor, ...]:
    if layer.layer_type == "linear_attention":
        m = layer.linear_attn
        return m.in_proj_qkvz.weight, m.in_proj_ba.weight
    idx = _indexer_weight(layer)
    if idx is not None:
        return layer.self_attn.qkv_proj.weight, idx
    return (layer.self_attn.qkv_proj.weight,)


def _runtime(model):
    """Opens the NPU runtime on first use, with layers 2.. resident, two banks.
    Any failure (no /dev/accel/accel0, no amdxdna driver, no programs, no
    memlock) logs once and leaves every step on the GPU."""
    if _State.rt is not None or _State.failed:
        return _State.rt
    log = _logger()
    rt = None
    try:
        why = npu.util_blocks()
        if why:
            raise RuntimeError(why)
        resident = []
        resident_meta: list[tuple[int, int, int, int, object]] = []
        model_k = None
        for idx, layer in enumerate(model.layers):
            if idx < 2 or layer.ple is not None:
                continue
            spec = _projection_spec(layer)
            if spec is None:
                continue
            shape, n_live, k_in = spec
            if k_in % 64 or (k_in > npu.K and not npu.valid_k(k_in)):
                continue
            if model_k is None:
                model_k = k_in
            elif k_in != model_k:
                continue
            resident_meta.append((idx, shape, n_live, k_in, layer))

        rt_k = model_k if (model_k is not None and npu.valid_k(model_k)) else npu.K
        budget = npu.budget_bytes()
        if budget is not None and resident_meta:
            shapes_all = tuple(sorted({s for _, s, _, _, _ in resident_meta}))
            cands = [
                npu.NpuSiteCandidate(
                    site_id=f"L{idx}",
                    group="in_proj" if shape == npu.GDN_IN else "qkv",
                    layer_idx=idx,
                    pinned_bytes=npu.estimate_panel_bytes(n_live, rt_k),
                    flops=2.0 * float(n_live) * float(k_in),
                    priority=npu.SITE_PRIORITY["in_proj" if shape == npu.GDN_IN else "qkv"],
                )
                for idx, shape, n_live, k_in, _ in resident_meta
            ]
            arena_all = npu.estimate_arena_bytes(_ROWS_MAX, rt_k, 2, shapes_all)
            kept, est_bytes = npu.select_sites_under_budget(cands, budget, arena_bytes=arena_all)
            # If pruning dropped an entire shape (e.g. QSA_IN), its C arena is
            # not allocated; re-run with the smaller arena so freed bytes can
            # hold more highest-ROI layers strictly under budget.
            kept_ids_0 = {c.site_id for c in kept}
            kept_shapes = tuple(
                sorted({s for idx, s, _, _, _ in resident_meta if f"L{idx}" in kept_ids_0})
            )
            if kept_shapes and len(kept_shapes) < len(shapes_all):
                arena_slim = npu.estimate_arena_bytes(_ROWS_MAX, rt_k, 2, kept_shapes)
                kept_slim, est_slim = npu.select_sites_under_budget(
                    [c for c in cands if (npu.GDN_IN if c.group == "in_proj" else npu.QSA_IN) in kept_shapes],
                    budget,
                    arena_bytes=arena_slim,
                )
                if len(kept_slim) > len(kept) and est_slim <= budget:
                    kept, est_bytes = kept_slim, est_slim
            kept_ids = {c.site_id for c in kept}
            before_n = len(resident_meta)
            resident_meta = [m for m in resident_meta if f"L{m[0]}" in kept_ids]
            if not resident_meta:
                raise RuntimeError(
                    f"STRIX_NPU_BUDGET_GB={budget / 2**30:.2f} too small for NPU arenas + 1 layer"
                )
            log.info(
                "libstrix: npu budget %.2f GiB (Qwen4): kept %d/%d layers (~%.2f GiB est pinned)",
                budget / 2**30, len(resident_meta), before_n, est_bytes / 2**30,
            )

        _State.layers.clear()
        for idx, shape, _n_live, _k_in, layer in resident_meta:
            resident.append((idx, shape, layer))
            _State.layers[idx] = shape

        def entries():
            # One fused weight at a time: the runtime opens in vLLM's profile
            # run, whose peak memory sizes the KV cache; holding every layer's
            # fused copy at once would take that much KV.
            for idx, shape, layer in resident:
                _, w = _projection_weight(layer)
                if isinstance(w, tuple):
                    codes, scales = w
                    yield idx, shape, (_pad_k(codes, rt_k), scales)
                else:
                    yield idx, shape, _pad_k(w, rt_k)

        rt = npu.NpuRuntime.open(_ROWS_MAX, entries(), npu.pci(), banks=2, k=rt_k)
        _State.k = rt.k
        _State.group = _group(rt)
        _warm(rt)
        npu.reserve_for_kv_sizing(rt.pinned_bytes)
        _State.wake_layer = min(_State.layers)
        _State.wake_x = torch.zeros((_WAKE_ROWS, _State.k), dtype=torch.bfloat16, device="cuda")
        _State.rt = rt
        if _State.k == npu.K:
            log.info(
                "libstrix: npu prefill on: %d layers resident, two banks of <= %d rows, from %d tokens, "
                "%.2f GiB pinned", len(resident), _ROWS_MAX, _MIN_TOKENS, rt.pinned_bytes / 2**30,
            )
        else:
            log.info(
                "libstrix: npu prefill on: %d layers resident (K=%d), two banks of <= %d rows, from %d tokens, "
                "%.2f GiB pinned", len(resident), _State.k, _ROWS_MAX, _MIN_TOKENS, rt.pinned_bytes / 2**30,
            )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        _State.group = None
        _State.k = npu.K
        log.warning("libstrix: npu prefill off: %s", e)
        npu.close_quietly(rt)
    return _State.rt


def _group(rt):
    """The one-chunk NpuGroup of the runtime (the fused epilogue per npu.fused_epilogue)."""
    group = torch.classes.strix.NpuGroup([rt.c_rt], [0], [1], [0], [0], "vllm.strix_vllm.models.qwen4.npu", False,
                                         _DEBUG)
    group.set_fused(npu.fused_epilogue(), False)
    return group


def _warm(rt) -> None:  # noqa: ARG001 - the group holds rt
    """Runs every row-count program once per shape and bank, so their hardware
    contexts exist before a request (a variant's first chain takes ~180 ms)."""
    first = {}
    for idx, shape in _State.layers.items():
        first.setdefault(shape, idx)
    _State.group.warm_rows_shape_bank(list(_SIZES), list(first), list(first.values()), 2)


def _npu_rows(m: int) -> int:
    """Rows of an m-row bank the NPU projects (the rest go to the GPU)."""
    # STRIX_NPU_GPU_ONLY (debug): banks without NPU rows
    return strix._C.npu_qwen_rows(m, list(_SIZES), os.environ.get("STRIX_NPU_GPU_ONLY", "0") != "0")


def _split(n: int) -> int:
    """Bank A's token count: about half the step, a multiple of 1024."""
    return strix._C.npu_qwen_split4(n)


def _pad_k(t: torch.Tensor, target_k: int | None = None) -> torch.Tensor:
    """t [rows, K] with zero columns up to target_k (default _State.k).
    Zero-copy when K already matches the runtime's native K (e.g. 2048 on
    Qwen4-35B-A3B or 2560 on Flash-Next)."""
    want = _State.k if target_k is None else target_k
    k = t.shape[1]
    return t if k == want else torch.nn.functional.pad(t, (0, want - k))


def _kick(layer_idx: int, shape: int, x: torch.Tensor, bank: int) -> int:
    """The chain of layer `layer_idx` over x on `bank` (a CUDA event with the stats);
    zero-copy when x matches the runtime's native K."""
    return _State.group.kick(layer_idx, shape, _pad_k(x), bank)[0]


def _run_mixer(layer, block_input, positions, given: tuple[torch.Tensor, ...] | None):
    """The layer's mixer; `given` replaces its input projection."""
    if layer.layer_type == "linear_attention":
        m = layer.linear_attn
        if given is None:
            return m(hidden_states=block_input)
        saved = (m.in_proj_qkvz, m.in_proj_ba)
        m.in_proj_qkvz, m.in_proj_ba = _Given(), _Given()
        m.in_proj_qkvz.out, m.in_proj_ba.out = given
        try:
            return m(hidden_states=block_input)
        finally:
            m.in_proj_qkvz, m.in_proj_ba = saved
    a = layer.self_attn
    if given is None:
        return a(hidden_states=block_input, positions=positions)
    idx = getattr(getattr(a, "indexer", None), "index_qk_proj", None)
    saved = (a.qkv_proj, idx)
    a.qkv_proj = _Given()
    a.qkv_proj.out = given[0]
    if idx is not None and len(given) > 1:
        a.indexer.index_qk_proj = _Given()
        a.indexer.index_qk_proj.out = given[1]
    try:
        return a(hidden_states=block_input, positions=positions)
    finally:
        a.qkv_proj = saved[0]
        if saved[1] is not None:
            a.indexer.index_qk_proj = saved[1]


def _assemble(layer, rt, shape, seq, bank, k, x, ev=None, stats=None):  # noqa: ARG001
    """The projection of a bank's rows x, as new tensors (one per projection
    weight): the first k from the NPU chain of `bank` (the epilogue writes them
    in place, the QSA indexer as a second destination at its column offset),
    the rest computed by the GPU straight into the same tensors, enqueued before
    the wait so it overlaps the chain's end. With the stats on (NpuGroup
    set_stats), the group records the chain's relay stats and the events
    around the wait. The caller retires the bank after the mixer is enqueued."""
    _, mods = _projection_modules(layer)
    if all(_is_bf16_linear(mod) for mod in mods):
        ws = [mod.weight for mod in mods]
        return tuple(_State.group.assemble_qwen4(layer.layer_idx, shape, seq, bank, k, x, ws))
    # Quantized projections (W8A8 / W8A16 / W4A16): run GPU tail rows through
    # the linear modules themselves (not raw bf16 at::mm_out) before waiting on
    # the NPU chain, then write the NPU epilogue into rows [:k] in place.
    m = x.shape[0]
    outs = [torch.empty((m, _linear_n_out(mod)), dtype=x.dtype, device=x.device) for mod in mods]
    if k < m:
        tail_x = x[k:]
        for out, mod in zip(outs, mods):
            r = mod(tail_x)
            out[k:].copy_(r[0] if isinstance(r, tuple) else r)
    return tuple(_State.group.assemble_qwen4_into(layer.layer_idx, shape, seq, bank, k, outs))


def _clone(obj, seen=None):
    """Deep copy of attention metadata with every tensor cloned, so a bank's
    metadata stops sharing the model state's persistent buffers."""
    if seen is None:
        seen = {}
    if id(obj) in seen:
        return seen[id(obj)]
    if isinstance(obj, torch.Tensor):
        out = obj.clone()
    elif isinstance(obj, dict):
        out = {k: _clone(v, seen) for k, v in obj.items()}
    elif isinstance(obj, list):
        out = [_clone(v, seen) for v in obj]
    elif isinstance(obj, tuple) and not hasattr(obj, "_fields"):
        out = tuple(_clone(v, seen) for v in obj)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        out = obj.__class__.__new__(obj.__class__)
        for f in dataclasses.fields(obj):
            object.__setattr__(out, f.name, _clone(getattr(obj, f.name), seen))
        for k, v in getattr(obj, "__dict__", {}).items():
            if not hasattr(out, k):
                object.__setattr__(out, k, _clone(v, seen))
    else:
        out = obj
    seen[id(obj)] = out
    return out


def _bank_contexts(a: int, n: int):
    """Forward contexts of the two banks, tokens [0, a) and [a, n).

    The banks are token ranges, like DBO microbatches: a request straddling
    the boundary appears in both, its query truncated to the tokens each bank
    owns (bank B's suffix reads the GDN state bank A wrote). The request
    slices come from the scheduler's own slicer, so a step holding several
    requests runs here too; whole requests inside a bank are independent."""
    from vllm.forward_context import create_forward_context
    from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
    from vllm.v1.worker.gpu.ubatch_utils import _slice_input_batch
    from vllm.v1.worker.ubatch_utils import maybe_create_ubatch_slices

    st = _State.step
    ms = st["model_state"]
    ib = st["input_batch"]
    r = ib.num_reqs
    if _State.bufs is None or _State.bufs[0][0].numel() < r + 1:
        _State.bufs = [
            (torch.zeros(r + 1, dtype=torch.int32, device="cuda"), torch.zeros(r, dtype=torch.int32, device="cuda"))
            for _ in range(2)
        ]
    slices, _ = maybe_create_ubatch_slices(
        True, ib.num_scheduled_tokens, n, r, 2, split_point=[a],
    )
    # With prefix caching the GDN state slot of a request is the cache block of
    # its last token (MambaHybridModelState.prepare_attn ->
    # compute_aligned_state_indices(seq_lens)). A bank's truncated seq_lens would
    # give bank A the block of token a-1 and bank B the block of token n-1, so
    # bank B would start from a state bank A never wrote. Both banks take the
    # whole step's slots instead: bank A writes where bank B reads, as the
    # unsplit step does (prefix caching keeps only a step's last block anyway).
    # The builders without aligned slots (ReplaySSM) pick the same block from
    # seq_lens in mamba_get_block_table_tensor: they get the step's seq_lens too.
    prefix_caching = getattr(ms, "prefix_caching", False)
    mamba_ctx = getattr(ms, "_mamba_ctx", None) if prefix_caching else None
    full_slots = None
    if mamba_ctx is not None and getattr(mamba_ctx, "aligned_state_indices", None) is not None:
        full_slots = mamba_ctx.compute_aligned_state_indices(ib.seq_lens, r).clone()
    full_seq_lens = ib.seq_lens[:r].clone() if prefix_caching else None
    full_ckpts = getattr(ib, "mamba_prefill_checkpoints", None) if prefix_caching else None
    slot_modules = _slot_modules() if prefix_caching else ()
    ctxs = []
    for b, sl in enumerate(slices):
        sub = _slice_input_batch(ib, sl, *_State.bufs[b])
        if getattr(sub, "max_query_len", None) is not None:
            # The slicer keeps the whole step's promised max_query_len; the
            # metadata builders take it as this bank's own query bound.
            import dataclasses

            sub = dataclasses.replace(sub, max_query_len=int(sub.num_scheduled_tokens.max()))
        if full_ckpts is not None:
            import dataclasses

            tok0 = sl.token_slice.start or 0
            tok1 = sl.token_slice.stop
            r0 = sl.request_slice.start or 0
            r1 = sl.request_slice.stop
            bank_ckpts = {}
            for gid, row_map in full_ckpts.items():
                sub_map = {}
                for req_row, (ckpt_off, state_idx) in row_map.items():
                    if r0 <= req_row < r1:
                        rt0 = int(ib.query_start_loc_np[req_row])
                        rt1 = int(ib.query_start_loc_np[req_row + 1])
                        b_start = max(rt0, tok0)
                        b_stop = min(rt1, tok1)
                        local_off = ckpt_off - (b_start - rt0)
                        if 0 < local_off <= (b_stop - b_start):
                            sub_map[req_row - r0] = (local_off, state_idx)
                if sub_map:
                    bank_ckpts[gid] = sub_map
            sub = dataclasses.replace(sub, mamba_prefill_checkpoints=bank_ckpts or None)
        slots = st["slot_mappings"][:, sl.token_slice]
        if full_slots is not None:
            # The context class has __slots__: swap the method on the class for
            # this one build (the engine core is single-threaded).
            ctx_cls = type(mamba_ctx)
            orig_slots_fn = ctx_cls.compute_aligned_state_indices
            bank_slots = full_slots[:, sl.request_slice]
            ctx_cls.compute_aligned_state_indices = lambda _self, _seq_lens, n_req, _s=bank_slots: _s[:, :n_req]
        swapped = []
        if full_seq_lens is not None:
            step_lens = full_seq_lens[sl.request_slice]
            for mod in slot_modules:
                orig_fn = mod.mamba_get_block_table_tensor

                def by_step_lens(block_table, _seq_lens, *args, _orig=orig_fn, _lens=step_lens, **kw):
                    return _orig(block_table, _lens[: block_table.shape[0]], *args, **kw)

                mod.mamba_get_block_table_tensor = by_step_lens
                swapped.append((mod, orig_fn))
        try:
            md = st["prepare"](
                ms, sub, st["cg_mode"],
                tuple(t[sl.request_slice] for t in st["block_tables"]), slots,
                st["attn_groups"], st["kv_cache_config"],
            )
        finally:
            if full_slots is not None:
                ctx_cls.compute_aligned_state_indices = orig_slots_fn
            for mod, orig_fn in swapped:
                mod.mamba_get_block_table_tensor = orig_fn
        md = _clone(md)
        ctxs.append(create_forward_context(
            md, ms.vllm_config, slot_mapping=build_slot_mappings_by_layer(slots, st["kv_cache_config"]),
        ))
    return ctxs


def _slot_modules() -> tuple:
    """The attention backends that pick a mamba state block from seq_lens."""
    import importlib

    mods = []
    for name in ("gdn_attn", "mamba_attn", "linear_attn", "short_conv_attn"):
        try:
            mod = importlib.import_module(f"vllm.v1.attention.backends.{name}")
        except ImportError:
            continue
        if hasattr(mod, "mamba_get_block_table_tensor"):
            mods.append(mod)
    return tuple(mods)


def _restore_step_metadata() -> None:
    """Rebuilds the step's own metadata in place (the banks' builds overwrote the
    model state's persistent buffers; the drafter reads them after the forward)."""
    st = _State.step
    st["prepare"](
        st["model_state"], st["input_batch"], st["cg_mode"], st["block_tables"],
        st["slot_mappings"], st["attn_groups"], st["kv_cache_config"],
    )


def forward(model, input_ids, positions, query_start_loc, ngram_context, inputs_embeds=None,
            deepstack=None, profile=False):
    """Qwen4ExpModel.forward for one single-request prefill step, two banks.
    `profile`: a metadata-free dummy run (vLLM's memory profile) through the same
    eager path, so the profiled activation peak is this path's."""
    from contextlib import nullcontext

    from vllm.forward_context import override_forward_context

    rt = _State.rt
    cfg = model.config
    n = positions.shape[-1]
    a = _split(n)
    rows = (slice(0, a), slice(a, n))
    layers = model.layers
    stats = None
    if _STATS:
        stats = {"chains": [], "banks": [], "marks": [], "wake": None, "t0": time.perf_counter()}
        _State.group.set_stats(True)
        m = torch.cuda.Event(enable_timing=True)
        m.record()
        stats["marks"].append((-2, -1, m))

    # Per bank: the pre-mixed next-layer input, its NPU kick and its NPU
    # rows, filled by premix(); declared before the try so the failure path
    # below can retire what is still in flight.
    pre = [None, None]  # (block_input, npu_seq or None, npu_rows)
    wake_pending = False
    try:
        wake = rt.kick(_State.wake_layer, _State.layers[_State.wake_layer], _State.wake_x, 0)
        if inputs_embeds is None:
            inputs_embeds = model.embed_input_ids(input_ids)
        hidden = inputs_embeds.repeat(1, cfg.hc_count)
        ds = [] if deepstack is None else [deepstack[f"deepstack_input_embeds_{i}"] for i in range(len(deepstack))]
        aux_out: list[list[torch.Tensor]] = []

        # Layers 0 and 1 (PLE) on all rows, the step's own context.
        bo = inj = None
        first_bank_layer = 2
        for idx in range(first_bank_layer):
            layer = layers[idx]
            hidden, bo, inj = layer(
                hidden_states=hidden, prev_block_output=bo, prev_injection=inj, positions=positions,
                input_ids=input_ids, query_start_loc=query_start_loc, ngram_context=ngram_context,
            )
            if idx < len(ds):
                e = ds[idx].unsqueeze(-2).expand(-1, cfg.hc_count, cfg.hidden_size).flatten(-2)
                hidden = combine_pending(layer, hidden, bo, inj) + e
                bo = inj = None
            if idx + 1 in model.aux_hidden_state_layers:
                if bo is not None:
                    hidden = combine_pending(layer, hidden, bo, inj)
                    bo = inj = None
                aux_out.append([hidden.unflatten(-1, (cfg.hc_count, cfg.hidden_size)).mean(dim=-2)])
        if stats is not None:
            m = torch.cuda.Event(enable_timing=True)
            m.record()
            stats["marks"].append((-4, -1, m))  # embed + PLE on the GPU timeline
            stats["host_ple_ms"] = (time.perf_counter() - stats["t0"]) * 1e3

        ctx = [None, None] if profile else _bank_contexts(a, n)
        if stats is not None:
            m = torch.cuda.Event(enable_timing=True)
            m.record()
            stats["marks"].append((-3, -1, m))  # + the two banks' metadata builds
            stats["host_ctx_ms"] = (time.perf_counter() - stats["t0"]) * 1e3 - stats["host_ple_ms"]
        pos = [positions[..., r] for r in rows]
        # Per bank: multi-stream state, pending (block output, injection), and the
        # pre-mixed next-layer input with its NPU kick when there is one.
        hs = [hidden[r] for r in rows]
        bo = [None if bo is None else bo[r] for r in rows]
        inj = [None if inj is None else inj[r] for r in rows]

        def premix(b, layer, kick):
            hc = layer.attn_hyper_connection
            if bo[b] is not None:
                hs[b], bi, inj[b] = hc.combine_and_mix(hs[b], bo[b], inj[b])
            else:
                hs[b], bi, inj[b] = hc.mix(hs[b])
            bo[b] = None
            seq, k = None, 0
            if kick and layer.layer_idx in _State.layers:
                k = _npu_rows(bi.shape[0])
                if k:
                    seq = _kick(layer.layer_idx, _State.layers[layer.layer_idx], bi[:k], b)
            pre[b] = (bi, seq, k)

        # The wake chain ran during layers 0-1; retire it before bank 0 is reused.
        rt.wait(wake, 0)
        rt.retire(wake, 0)
        wake_pending = False
        if stats is not None:
            # Reset the relay counters: the wake's own delta (if it has completed)
            # and a mark the bank times start from.
            st = rt.take_stats()
            stats["wake"] = {
                "chains": st[0] + st[3],
                "busy_ms": (st[1] + st[4]) / 1e6,
                "k2d_ms": (st[2] + st[5]) / 1e6,
            }
            m0 = torch.cuda.Event(enable_timing=True)
            m0.record()
            stats["marks"].append((-1, -1, m0))
        # Layer 2's inputs: bank B to the NPU now, bank A projected on the GPU.
        for b in (0, 1):
            premix(b, layers[first_bank_layer], kick=(b == 1))

        for idx in range(first_bank_layer, len(layers)):
            layer = layers[idx]
            nxt = layers[idx + 1] if idx + 1 < len(layers) else None
            stack = ds[idx] if idx < len(ds) else None
            for b in (0, 1):
                bi, seq, k = pre[b]
                pre[b] = None
                given = None
                if seq is not None:
                    given = _assemble(layer, rt, _State.layers[idx], seq, b, k, bi)
                try:
                    with nullcontext() if ctx[b] is None else override_forward_context(ctx[b]):
                        attn_out = _run_mixer(layer, bi, pos[b], given)
                        hs[b], b_in, inj[b] = layer.mlp_hyper_connection.combine_and_mix(hs[b], attn_out, inj[b])
                        bo[b] = layer.mlp(b_in)
                        hs[b], bo[b], inj[b] = project_post_layer(
                            layer, hs[b], bo[b], inj[b]
                        )
                finally:
                    # The epilogues read the bank's C arena and a_scale; retire
                    # after the mixer is enqueued, so the next kick of this bank
                    # can reuse them.
                    if seq is not None:
                        rt.retire(seq, b)
                if stack is not None:
                    e = stack[rows[b]].unsqueeze(-2).expand(-1, cfg.hc_count, cfg.hidden_size).flatten(-2)
                    hs[b] = combine_pending(layer, hs[b], bo[b], inj[b]) + e
                    bo[b] = inj[b] = None
                if idx + 1 in model.aux_hidden_state_layers and bo[b] is not None:
                    hs[b] = combine_pending(layer, hs[b], bo[b], inj[b])
                    bo[b] = inj[b] = None
                if nxt is not None:
                    premix(b, nxt, kick=True)
                if stats is not None:
                    m = torch.cuda.Event(enable_timing=True)
                    m.record()
                    stats["marks"].append((idx, b, m))
            if idx + 1 in model.aux_hidden_state_layers:
                # The pre-mix keeps the combined state as hs, so this is the layer's output.
                aux_out.append([x.unflatten(-1, (cfg.hc_count, cfg.hidden_size)).mean(dim=-2) for x in hs])

        final = model.hyper_connection_mixer
        multi, sample = [], []
        for b in (0, 1):
            if bo[b] is not None:
                m_h, s_h, _ = final.combine_and_mix(hs[b], bo[b], inj[b])
            else:
                m_h, s_h, _ = final.mix(hs[b])
            multi.append(m_h)
            sample.append(s_h)
        if model._mtp_hidden_buffer is not None:
            model._mtp_hidden_buffer[:a].copy_(multi[0])
            model._mtp_hidden_buffer[a:n].copy_(multi[1])
        if not profile:
            _restore_step_metadata()
    except BaseException:
        # The step raised with chains possibly still in flight: retire them
        # (the next step's kicks reuse the banks), rebuild the step's own
        # metadata for the drafter, and close the runtime: this step's GDN
        # state has already moved, so a later step cannot reuse it.
        if wake_pending:
            try:
                rt.wait(wake, 0)
                rt.retire(wake, 0)
            except RuntimeError:
                pass
        for b in (0, 1):
            pending = pre[b]
            if pending is not None and pending[1] is not None:
                try:
                    rt.wait(pending[1], b)
                    rt.retire(pending[1], b)
                except RuntimeError:
                    pass
        if not profile:
            _restore_step_metadata()
        _State.failed = True
        _State.rt = _State.group = None
        npu.close_quietly(rt)
        raise
    # A failed NPU chain still releases the GPU's wait, so its C rows may be
    # garbage. Check once the step's work is done; on a failure never return
    # these outputs, and keep later steps on the GPU (the GDN state of this step
    # has already moved, so it cannot simply be recomputed here).
    torch.cuda.current_stream().synchronize()
    try:
        rt.check()
    except RuntimeError as e:
        _State.failed = True
        _State.rt = _State.group = None
        _logger().error("libstrix: npu prefill off after a failed NPU chain: %s", e)
        raise
    if stats is not None:
        # All events are complete now (the synchronize above); read them.
        for layer_idx, b, k, chains, busy, k2d, window, wait in _State.group.take_chains():
            c = {"layer": layer_idx, "bank": b, "rows": k, "chains": chains, "busy_ms": busy, "k2d_ms": k2d}
            if not math.isnan(window):
                c["window_ms"] = window  # GPU work between the kick and the wait
                c["wait_ms"] = wait
            stats["chains"].append(c)
        marks = stats.pop("marks")
        prev = None
        for idx, b, m in marks:
            if prev is not None:
                stats["banks"].append({"layer": idx, "bank": b, "ms": prev.elapsed_time(m)})
            prev = m
        stats["wall_ms"] = (time.perf_counter() - stats.pop("t0")) * 1e3
        with open(_STATS, "a") as f:
            f.write(json.dumps({
                "n": int(n), "a": int(a), "profile": bool(profile),
                "wake": stats["wake"], "chains": stats["chains"],
                "banks": stats["banks"], "wall_ms": stats["wall_ms"],
                "host_ple_ms": stats.get("host_ple_ms"), "host_ctx_ms": stats.get("host_ctx_ms"),
            }) + "\n")
    sample_hidden = torch.cat(sample)
    if aux_out:
        return sample_hidden, [torch.cat(x) for x in aux_out]
    return sample_hidden


_CAPTURED: dict = {}  # model-state class -> its own prepare_attn


def install_step_capture(cls) -> None:
    """Wraps `cls.prepare_attn` so the step's inputs are kept for the bank
    contexts (`_State.step`, with the original method as "prepare"). Only the
    most derived wrapped class of a model state records the step: a subclass
    that calls its base's prepare_attn does not overwrite it."""
    if cls in _CAPTURED:
        return
    from vllm.config import CUDAGraphMode

    orig = cls.prepare_attn
    _CAPTURED[cls] = orig

    def prepare_attn(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                     attn_groups, kv_cache_config, for_capture=False, ubatch_idx=0, **kw):
        if type(self).prepare_attn is prepare_attn:
            _State.step = None
            if not for_capture and cudagraph_mode != CUDAGraphMode.FULL:
                _State.step = dict(
                    model_state=self, input_batch=input_batch, cg_mode=cudagraph_mode,
                    block_tables=block_tables, slot_mappings=slot_mappings,
                    attn_groups=attn_groups, kv_cache_config=kv_cache_config, prepare=orig,
                )
        return orig(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                    attn_groups, kv_cache_config, for_capture=for_capture,
                    ubatch_idx=ubatch_idx, **kw)

    cls.prepare_attn = prepare_attn


_VALID_MODES = ("auto", "banks", "banks3")


def mode(hidden_size: int | None = None) -> str:
    """STRIX_NPU_QWEN4_MODE parsed: 'banks', 'banks3', or 'auto'
    (default: 'banks3' for hidden_size in (2048, 2560) such as Qwen4-35B-A3B
    and Qwen3.8-Flash-Next, 'banks' otherwise)."""
    raw = os.environ.get("STRIX_NPU_QWEN4_MODE", "auto").strip().lower() or "auto"
    if raw not in _VALID_MODES:
        raise ValueError(f"STRIX_NPU_QWEN4_MODE: unknown {raw!r}; use auto, banks, or banks3")
    if raw == "auto" and hidden_size is not None:
        return "banks3" if hidden_size in (2048, 2560) else "banks"
    return raw


def register() -> None:
    if not enabled():
        return
    try:
        from vllm.models.qwen4_exp.amd import model as qm
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
    except ImportError:
        return

    req_mode = mode()  # validate STRIX_NPU_QWEN4_MODE at startup
    install_step_capture(MambaHybridModelState)

    cls = qm.Qwen4ExpModel
    if getattr(cls, "_strix_npu", False):
        return
    orig = cls.forward

    def patched(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        query_start_loc=None,
        ngram_context=None,
        deepstack_input_embeds=None,
    ):
        m = mode(int(self.config.hidden_size))
        if m == "banks3":
            from strix_vllm.models.qwen4 import banks3_npu as qwen4_banks3_npu

            return qwen4_banks3_npu.maybe_forward(
                self,
                orig,
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )
        n = positions.shape[-1]
        st = _State.step
        from vllm.forward_context import get_forward_context, is_forward_context_available

        long_step = (
            n >= _MIN_TOKENS
            and intermediate_tensors is None
            and input_ids is not None
            and not torch.cuda.is_current_stream_capturing()
            and not self.use_hc_sequence_parallel
        )
        if long_step:
            # Open on the first long step, which is vLLM's startup profile run:
            # the NPU's pinned memory is then counted before the KV cache is sized.
            _runtime(self)
        profile = (
            long_step
            and _State.rt is not None
            and is_forward_context_available()
            and get_forward_context().attn_metadata is None
        )
        if profile:
            return forward(
                self,
                input_ids,
                positions,
                query_start_loc,
                ngram_context,
                inputs_embeds,
                None,
                profile=True,
            )
        if (
            long_step
            and st is not None
            and st["input_batch"].num_tokens == n
            # The banks slice the step's own token layout; a step whose
            # scheduled tokens do not line up with it (adaptive verification)
            # or that carries draft rows (the slicer does not slice
            # num_draft_tokens_per_req) stays on the GPU path.
            and st["input_batch"].num_draft_tokens_per_req is None
            and int(st["input_batch"].query_start_loc_np[-1]) == n
            and intermediate_tensors is None
            and input_ids is not None
            and not torch.cuda.is_current_stream_capturing()
            and not self.use_hc_sequence_parallel
            and _runtime(self) is not None
        ):
            return forward(
                self,
                input_ids,
                positions,
                query_start_loc,
                ngram_context,
                inputs_embeds,
                deepstack_input_embeds,
            )
        return orig(
            self,
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
        )

    cls.forward = npu.releases_kv_reserve(patched)
    cls._strix_npu = True
    _logger().info(
        "libstrix: npu prefill patch installed (%s, mode=%s)",
        "STRIX_ENABLE=npu" if npu.forced() else f"{npu.DEVICE} found",
        req_mode,
    )
