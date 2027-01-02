# SPDX-License-Identifier: GPL-3.0-only
"""draft_head: the LM head a speculative draft reads, and its dense_w8 leftovers.

A drafter that shares the target's LM head reads its bf16 weight (1.0-2.8 GB)
once per step, on top of the pass that verifies the step. With
`"quantization": "fp8_per_channel"` in the speculative config the draft's own
layers are FP8 already; this hook also gives the draft a private FP8 copy of
the shared head (vLLM's `quantized_lm_head_copy`, whose kernel is the strix FP8
one). DFlash drafts get no such copy from vLLM, DSpark ones only through
`draft_lm_head_quantization`, which it allows for DeepSeek-V4 drafts alone. The
target keeps its bf16 head, so every verified token is checked as before; only
which tokens the draft proposes can differ. Costs one byte per head weight.
STRIX_DISABLE=draft_head keeps the draft on the target's bf16 head.

Where dense_w8 is on (strix_vllm.ARCH_GATED, e.g. Raon-1-mini), the shared
head already has an int8 copy and the draft reads it (3 rows of a DFlash 2
step at k = 3: 665 MB on Raon-1-mini's 259,840 x 2,560 head, ~2.8 ms). The
draft's own linears get int8 copies too: dense_w8 decides once per process.

STRIX_DRAFT_HEAD_W4=<group> (32, 64 or 128; 1 = 128; off by default) gives a
DFlash 2 draft that shares the target's head an int4 shortlist instead: the
int4 logits of every token (strix::w4a16_skinny_gemm, a quarter of the bf16
bytes), their top STRIX_DRAFT_HEAD_W4_K (default 64) recomputed from the bf16
head rows (bf16 x bf16 summed in fp32, rounded once, as the bf16 head's GEMM
does), and the selector's top-k (16) taken among those. The candidates and
their unary logits are the bf16 head's whenever its top-k is inside the int4
top-K, so the draft proposes what a bf16 head would; the target is
untouched. Costs half a byte per head weight (Raon-1-mini: 333 MB + scales),
nothing when the target's head is STRIX_LM_HEAD_W8=w4rescore with the same
group (the draft reuses that copy).

dense_w8 also converts a draft's own LM head before the loader replaces it
by the target's (vLLM allocates one, unloaded, for every DFlash draft): that
int8 copy of an unused head (665 MB on Raon-1-mini) is dropped after the
load, whatever STRIX_DISABLE says about draft_head.
"""

from __future__ import annotations

import os

import torch

from strix_vllm import _env_names, disabled

W4_GROUPS = (32, 64, 128)
DEFAULT_W4_K = 64
# Rows w4a16_skinny_gemm takes (k draft tokens x requests); when K % 256 == 0,
# rows in (W4_STREAM_MIN_ROWS - 1, W4_STREAM_MAX_ROWS] route to
# w4a16_stream_gemm (measured faster from M=12 onward: 3.05 vs 3.42-4.43 ms
# on [202752, 6656], and 7.65 vs 12.09 ms BF16 shortlist at M=64).
W4_MAX_ROWS = 16
W4_STREAM_MIN_ROWS = 10
W4_STREAM_MAX_ROWS = 64
# Head rows quantized per pass (fp32 temporaries of a 260k-row head would
# take ~2.7 GB at once).
_CHUNK_ROWS = 8192
# Load-time check of the int4 product against its dequantized weights on one
# random row: only the summation order and the bf16 output rounding differ.
_MAX_ERR_W4 = 0.02


def _log():
    from vllm.logger import init_logger

    return init_logger(f"vllm.{__name__}")


def w4_group() -> int:
    """The STRIX_DRAFT_HEAD_W4 group (0: off)."""
    v = os.environ.get("STRIX_DRAFT_HEAD_W4", "").strip().lower()
    if v in ("", "0", "off", "none", "false"):
        return 0
    if v in ("1", "on", "true"):
        return 128
    try:
        g = int(v)
    except ValueError:
        return 0
    return g if g in W4_GROUPS else 0


def w4_k() -> int:
    v = os.environ.get("STRIX_DRAFT_HEAD_W4_K", "").strip()
    try:
        return max(1, int(v)) if v else DEFAULT_W4_K
    except ValueError:
        return DEFAULT_W4_K


def draft_head_vocab() -> int:
    """Target prefix size from STRIX_DRAFT_HEAD_VOCAB (0: off)."""
    v = os.environ.get("STRIX_DRAFT_HEAD_VOCAB", "").strip().lower()
    if v in ("", "0", "off", "none", "false"):
        return 0
    try:
        n = int(v)
    except ValueError:
        return 0
    return n if n > 0 else 0


_DRAFT_HEAD_QUANT_MODES = frozenset({"w4", "w4rescore", "w8", "w2", "w2rescore", "bf16"})
_DEFAULT_DRAFT_RESCORE_K = 32


def draft_head_quant() -> tuple[str | None, int]:
    """Parse STRIX_DRAFT_HEAD_QUANT (`w4`, `w4rescore[:K]`, `w8`, `w2`,
    `w2rescore[:K]`, `bf16`). Returns `(mode, rescore_k)`."""
    raw = os.environ.get("STRIX_DRAFT_HEAD_QUANT", "").strip().lower()
    if raw in ("", "0", "off", "none", "false"):
        return None, _DEFAULT_DRAFT_RESCORE_K
    k = _DEFAULT_DRAFT_RESCORE_K
    if ":" in raw:
        mode, k_str = raw.split(":", 1)
        try:
            k = max(1, int(k_str))
        except ValueError:
            k = _DEFAULT_DRAFT_RESCORE_K
    else:
        mode = raw
    if mode not in _DRAFT_HEAD_QUANT_MODES:
        return None, k
    return mode, k


def draft_moe_quant() -> str | None:
    """Parse STRIX_DRAFT_MOE_QUANT (`w4` or `w8`, else None)."""
    raw = os.environ.get("STRIX_DRAFT_MOE_QUANT", "").strip().lower()
    if raw in ("w4", "w8"):
        return raw
    if raw in ("1", "on", "true"):
        return "w4"
    return None


def _target_head(target_model):
    inner = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head

    return get_target_lm_head(target_model, inner)


def _fp8_head_copy(model, target_model, vllm_config):
    """`model` with an FP8 copy of the target's LM head, if it shares that head
    and the draft is asked for in FP8."""
    spec = vllm_config.speculative_config
    if not str(spec.quantization or "").startswith("fp8"):
        return model
    head = _target_head(target_model)
    if head is None or getattr(model, "lm_head", None) is not head:
        return model
    from strix_vllm import lm_head_w8

    if lm_head_w8.replaced(head):
        # STRIX_LM_HEAD_W8=replace*: the shared head is int8 already and its
        # bf16 weight is gone; the draft reads the int8 head.
        return model
    from vllm.model_executor.layers.quantization.online.lm_head import (
        quantized_lm_head_copy,
    )

    try:
        from vllm.config.quantization import QuantizationConfigArgs

        quant = QuantizationConfigArgs(lm_head="fp8_per_channel").lm_head
    except ImportError:
        quant = "fp8"
    model.lm_head = quantized_lm_head_copy(head, quant)
    return model


# --- dense_w8 copies of modules the loader dropped ------------------------


def _w8_keys() -> set[int]:
    try:
        from strix_vllm import dense_w8
    except ImportError:
        return set()
    return set(dense_w8._BY_WEIGHT)


def drop_orphan_w8(model: torch.nn.Module, before: set[int]) -> int:
    """Drops the dense_w8 copies made while loading `model` whose bf16 weight
    no module of `model` holds any more (its own LM head, replaced by the
    target's). Returns the bytes freed."""
    try:
        from strix_vllm import dense_w8
    except ImportError:
        return 0
    live = {p.data_ptr() for p in model.parameters()}
    freed = 0
    for ptr in set(dense_w8._BY_WEIGHT) - before - live:
        w_q, w_s = dense_w8._BY_WEIGHT.pop(ptr)[:2]
        freed += w_q.numel() * w_q.element_size() + w_s.numel() * w_s.element_size()
        del w_q, w_s
    if freed:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _log().info(
            "libstrix: dropped dense_w8 copies of draft modules the loader "
            "replaced (%.0f MB)",
            freed / 2**20,
        )
    return freed


# --- int4 shortlist head ----------------------------------------------------


@torch.no_grad()
def quantize_w4(w: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16/fp16 [N, K] -> (uint4 values [N, K] int32 in 1..15, i.e. q + 8 with
    q in [-7, 7], scales [N, K / group] in w's dtype). Symmetric absmax per
    group; the weight is rounded against the stored (rounded) scale."""
    n, k = w.shape
    if k % group:
        raise ValueError(f"K={k} is not a multiple of the group {group}")
    wf = w.float().view(n, k // group, group)
    s = (wf.abs().amax(-1) / 7.0).to(w.dtype)
    # Guard after casting to w.dtype (1e-12 underflows to 0.0 in fp16).
    s = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.round(wf / s.float()[..., None]).clamp_(-7, 7).add_(8)
    return q.to(torch.int32).view(n, k), s.contiguous()


def dequantize_w4(q: torch.Tensor, s: torch.Tensor, group: int) -> torch.Tensor:
    """fp32 [N, K] weights of quantize_w4's output."""
    n, k = q.shape
    return ((q.float() - 8.0).view(n, k // group, group) * s.float()[..., None]).view(n, k)


@torch.no_grad()
def pack_w4(w: torch.Tensor, group: int, chunk_rows: int = _CHUNK_ROWS):
    """(packed int8 [N, K / 2] in w4a16_skinny_gemm's layout, scales) of `w`,
    quantized `chunk_rows` rows at a time."""
    from strix_vllm.linear import pack_skinny_int4

    n = w.shape[0]
    out_p = None
    out_s = None
    for r0 in range(0, n, chunk_rows):
        q, s = quantize_w4(w[r0 : r0 + chunk_rows], group)
        p = pack_skinny_int4(q)
        if out_p is None:
            stride0 = p.stride(0)
            p_buf = torch.empty((n, stride0), dtype=p.dtype, device=p.device)
            out_p = p_buf[:, : p.size(1)]
            out_s = torch.empty((n, s.size(1)), dtype=s.dtype, device=s.device)
        r1 = r0 + q.size(0)
        out_p[r0:r1].copy_(p)
        out_s[r0:r1].copy_(s)
    return out_p, out_s


@torch.no_grad()
def quantize_w2(w: torch.Tensor, group: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """bf16/fp16 [N, K] -> (uint2 values [N, K] uint8 in 0..3, scale [N, K/group],
    min_val [N, K/group]) in w's dtype. Asymmetric per-group quantization."""
    n, k = w.shape
    if group not in (64, 128) or k % group:
        raise ValueError(f"K={k} must be a multiple of group={group} (64 or 128)")
    wf = w.float().view(n, k // group, group)
    wmin = wf.amin(-1)
    wmax = wf.amax(-1)
    m = wmin.to(w.dtype)
    s = ((wmax - wmin) / 3.0).to(w.dtype)
    s_safe = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.round((wf - m.float()[..., None]) / s_safe.float()[..., None]).clamp_(0, 3)
    return q.to(torch.uint8).view(n, k), s.contiguous(), m.contiguous()


def dequantize_w2(
    q: torch.Tensor, s: torch.Tensor, m: torch.Tensor, group: int = 64
) -> torch.Tensor:
    """fp32 [N, K] weights matching quantize_w2's output."""
    n, k = q.shape
    return (
        q.float().view(n, k // group, group) * s.float()[..., None]
        + m.float()[..., None]
    ).view(n, k)


@torch.no_grad()
def pack_w2(w: torch.Tensor, group: int = 64, chunk_rows: int = _CHUNK_ROWS):
    """(packed uint8 [N, K/4], packed int32 scales_mins [N, K/group]) for
    strix::w2a16_skinny_gemm, quantized `chunk_rows` rows at a time."""
    n, k = w.shape
    if k % 64 != 0 or group not in (64, 128) or k % group != 0:
        raise ValueError(f"K={k} must be a multiple of 64 and group={group} (64 or 128)")
    out_p = torch.empty((n, k // 4), dtype=torch.uint8, device=w.device)
    out_sm = torch.empty((n, k // group), dtype=torch.int32, device=w.device)
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        q, s, m = quantize_w2(w[r0:r1], group)
        qv = q.view(r1 - r0, k // 16, 16)
        b = [
            qv[..., 2 * i]
            | (qv[..., 2 * i + 1] << 2)
            | (qv[..., 8 + 2 * i] << 4)
            | (qv[..., 9 + 2 * i] << 6)
            for i in range(4)
        ]
        out_p[r0:r1].copy_(torch.stack(b, dim=-1).view(r1 - r0, k // 4))
        s_u = s.view(torch.uint16).to(torch.int32)
        m_u = m.view(torch.uint16).to(torch.int32)
        out_sm[r0:r1].copy_(s_u | (m_u << 16))
    return out_p, out_sm


def _dequant_w8_chunk(
    w_q8: torch.Tensor,
    w_s8: torch.Tensor,
    group8: int,
    r0: int,
    r1: int,
    token_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize rows `[r0, r1)` of an excess-128 uint8 weight `(w_q8, w_s8)`
    back to `w_s8.dtype` without materializing the full vocab matrix."""
    if token_ids is None:
        q = w_q8[r0:r1]
        s = w_s8[r0:r1]
    else:
        idx = token_ids[r0:r1]
        q = w_q8.index_select(0, idx)
        s = w_s8.index_select(0, idx)
    rows, k = int(q.size(0)), int(q.size(1))
    g = k // group8
    return (
        ((q.to(torch.float32) - 128.0).view(rows, g, group8) * s.to(torch.float32).unsqueeze(-1))
        .view(rows, k)
        .to(w_s8.dtype)
    )


@torch.no_grad()
def pack_w4_from_w8(
    w_q8: torch.Tensor,
    w_s8: torch.Tensor,
    group8: int,
    group: int = 128,
    token_ids: torch.Tensor | None = None,
    n_valid: int | None = None,
    pad64: bool = False,
    chunk_rows: int = _CHUNK_ROWS,
):
    """Pack `(w_q8, w_s8)` into `w4a16_skinny_gemm` layout in `chunk_rows`
    strips (optional `token_ids` subset and 64-row zero padding)."""
    from strix_vllm.linear import pack_skinny_int4

    n_src = len(token_ids) if token_ids is not None else (
        int(n_valid) if n_valid is not None else int(w_q8.size(0))
    )
    n_out = ((n_src + 63) // 64) * 64 if pad64 else n_src
    out_p = None
    out_s = None
    for r0 in range(0, n_src, chunk_rows):
        r1 = min(n_src, r0 + chunk_rows)
        w_chunk = _dequant_w8_chunk(w_q8, w_s8, group8, r0, r1, token_ids)
        q, s = quantize_w4(w_chunk, group)
        p = pack_skinny_int4(q)
        if out_p is None:
            stride0 = p.stride(0)
            p_buf = torch.zeros((n_out, stride0), dtype=p.dtype, device=p.device)
            out_p = p_buf[:, : p.size(1)]
            out_s = torch.ones((n_out, s.size(1)), dtype=s.dtype, device=s.device)
        out_p[r0:r1].copy_(p)
        out_s[r0:r1].copy_(s)
    if out_p is not None and n_out > n_src:
        # Zero-pad rows as q=8 (value 0) with unit scale.
        pad_w = torch.zeros((n_out - n_src, w_q8.size(1)), dtype=w_s8.dtype, device=w_q8.device)
        qp, sp = quantize_w4(pad_w, group)
        out_p[n_src:n_out].copy_(pack_skinny_int4(qp))
        out_s[n_src:n_out].copy_(sp)
    return out_p, out_s


@torch.no_grad()
def pack_w2_from_w8(
    w_q8: torch.Tensor,
    w_s8: torch.Tensor,
    group8: int,
    group: int = 64,
    token_ids: torch.Tensor | None = None,
    n_valid: int | None = None,
    pad64: bool = False,
    chunk_rows: int = _CHUNK_ROWS,
):
    """Pack `(w_q8, w_s8)` into `w2a16_skinny_gemm` layout in `chunk_rows`
    strips (optional `token_ids` subset and 64-row zero padding)."""
    k = int(w_q8.size(1))
    if k % 64 != 0 or group not in (64, 128) or k % group != 0:
        raise ValueError(f"K={k} must be a multiple of 64 and group={group} (64 or 128)")
    n_src = len(token_ids) if token_ids is not None else (
        int(n_valid) if n_valid is not None else int(w_q8.size(0))
    )
    n_out = ((n_src + 63) // 64) * 64 if pad64 else n_src
    out_p = torch.zeros((n_out, k // 4), dtype=torch.uint8, device=w_q8.device)
    out_sm = torch.zeros((n_out, k // group), dtype=torch.int32, device=w_q8.device)
    for r0 in range(0, n_src, chunk_rows):
        r1 = min(n_src, r0 + chunk_rows)
        w_chunk = _dequant_w8_chunk(w_q8, w_s8, group8, r0, r1, token_ids)
        q, s, m = quantize_w2(w_chunk, group)
        qv = q.view(r1 - r0, k // 16, 16)
        b = [
            qv[..., 2 * i]
            | (qv[..., 2 * i + 1] << 2)
            | (qv[..., 8 + 2 * i] << 4)
            | (qv[..., 9 + 2 * i] << 6)
            for i in range(4)
        ]
        out_p[r0:r1].copy_(torch.stack(b, dim=-1).view(r1 - r0, k // 4))
        s_u = s.view(torch.uint16).to(torch.int32)
        m_u = m.view(torch.uint16).to(torch.int32)
        out_sm[r0:r1].copy_(s_u | (m_u << 16))
    return out_p, out_sm


def shortlist_topk_w8(
    x: torch.Tensor,
    approx_logits,
    w_q8: torch.Tensor,
    w_s8: torch.Tensor,
    group8: int,
    vocab: int,
    k_short: int,
    k_out: int,
    scale: float = 1.0,
    soft_cap: float | None = None,
    rescore: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Same contract as `shortlist_topk`, rescoring the top `k_short` candidates
    from an excess-128 uint8 head `(w_q8, w_s8)` instead of BF16 rows.
    CUDA-graph safe: fixed shapes, zero host syncs."""
    approx = approx_logits(x)
    if approx.shape[-1] > vocab:
        approx = approx[..., :vocab]
    if not rescore:
        values, ids = torch.topk(approx, k_out, dim=-1)
        values = values.float()
    else:
        _, cand = torch.topk(approx, k_short, dim=-1)
        r, h = int(x.shape[0]), int(x.shape[1])
        g = h // group8
        flat_cand = cand.reshape(-1)
        q_rows = w_q8.index_select(0, flat_cand).view(r, k_short, g, group8)
        s_rows = w_s8.index_select(0, flat_cand).view(r, k_short, g, 1)
        w_rows = (
            (q_rows.to(torch.float32) - 128.0) * s_rows.to(torch.float32)
        ).view(r, k_short, h)
        exact = (w_rows * x.to(torch.float32).unsqueeze(1)).sum(-1).to(x.dtype)
        values, pos = torch.topk(exact.float(), k_out, dim=-1)
        ids = cand.gather(-1, pos)
    ids = ids.to(torch.int64)
    if scale != 1.0:
        values = values * scale
    if soft_cap is not None:
        values = torch.tanh(values / soft_cap) * soft_cap
    return ids, values


def _rescore_logits_w8(
    logits: torch.Tensor,
    x_2d: torch.Tensor,
    w_q8: torch.Tensor,
    w_s8: torch.Tensor,
    group8: int,
    k: int,
) -> torch.Tensor:
    """Chunked deterministic top-`k` INT8 rescore via `lm_head_w8.rescore_apply_w8`."""
    import strix
    from strix_vllm import lm_head_w8

    m, n = int(x_2d.size(0)), int(logits.size(-1))
    k = min(int(k), n)
    if m == 0 or k == 0:
        return logits
    chunk_rows = int(getattr(strix._C, "LM_HEAD_W8_RESCORE_ROWS", 64))
    if m <= chunk_rows:
        top = lm_head_w8.select_top(logits, k)
        return lm_head_w8.rescore_apply_w8(logits, top, w_q8, w_s8, x_2d, None, group8)
    out = torch.empty_like(logits)
    for r0 in range(0, m, chunk_rows):
        r1 = min(r0 + chunk_rows, m)
        l_sl = logits[r0:r1]
        t_sl = lm_head_w8.select_top(l_sl, k)
        out[r0:r1] = lm_head_w8.rescore_apply_w8(
            l_sl, t_sl, w_q8, w_s8, x_2d[r0:r1], None, group8
        )
    return out


def shortlist_topk(
    x: torch.Tensor,
    approx_logits,
    weight: torch.Tensor,
    vocab: int,
    k_short: int,
    k_out: int,
    scale: float = 1.0,
    soft_cap: float | None = None,
    rescore: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(ids int64 [R, k_out], values fp32 [R, k_out]) as
    LogitsProcessor.get_top_k_tokens returns them for the head `weight` [V, K]:
    `approx_logits(x)` [R, >= vocab] picks the top `k_short` tokens, their
    logits are recomputed from the rows of `weight` (fp32 sums, rounded once to
    x's dtype) unless rescore=False, and the top `k_out` of those come back,
    scaled and soft-capped as vLLM does. Fixed shapes, no host sync."""
    approx = approx_logits(x)
    if approx.shape[-1] > vocab:
        approx = approx[..., :vocab]
    if not rescore:
        values, ids = torch.topk(approx, k_out, dim=-1)
        values = values.float()
    else:
        _, cand = torch.topk(approx, k_short, dim=-1)
        rows = weight[cand]  # [R, k_short, K]
        exact = torch.einsum("rk,rck->rc", x.float(), rows.float()).to(x.dtype)
        values, pos = torch.topk(exact.float(), k_out, dim=-1)
        ids = cand.gather(-1, pos)
    ids = ids.to(torch.int64)
    if scale != 1.0:
        values = values * scale
    if soft_cap is not None:
        values = torch.tanh(values / soft_cap) * soft_cap
    return ids, values


def _aligned_rows(x: torch.Tensor) -> torch.Tensor:
    ok = x.stride(-1) == 1 and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0
    return x if ok else x.clone(memory_format=torch.contiguous_format)


def install_w4_head(model, head, group: int, k_short: int, rescore: bool = True):
    """Points the DFlash 2 draft `model`'s compute_candidates at an int4
    shortlist of `head` (the target's LM head, bf16 or `w4w8rescore` uint8).
    Returns an undo function, or None (logged) when the head or the draft
    does not qualify."""
    log = _log()
    w = getattr(head, "weight", None)
    orig = getattr(model, "compute_candidates", None)
    lp = getattr(model, "candidate_logits_processor", None)
    selector = getattr(getattr(model, "model", None), "candidate_selector", None)
    if orig is None or lp is None or selector is None:
        log.info("libstrix: draft head int4 skipped (not a DFlash 2 draft)")
        return None
    st = getattr(head, "_strix_lm_w8", None)
    is_w4w8 = (
        w is not None
        and w.dtype == torch.uint8
        and st is not None
        and len(st) > 6
        and st[6] == "w4w8"
    )
    if (
        w is None
        or (not is_w4w8 and w.dtype not in (torch.bfloat16, torch.float16))
        or w.dim() != 2
        or not w.is_cuda
        or w.size(1) % group
        or getattr(head, "tp_size", 1) != 1
        or getattr(head, "bias", None) is not None
    ):
        log.info("libstrix: draft head int4 skipped (head weight not plain bf16)")
        return None
    top_k = int(selector.top_k)
    vocab = int(lp.org_vocab_size)
    k_short = min(max(int(k_short), top_k), vocab)
    reused = False
    w_q8 = w_s8 = None
    group8 = 128
    if is_w4w8:
        w_q8, w_s8, _ = st[2]
        group8 = int(st[3])
        in_dtype = w_s8.dtype
        if group8 == group:
            # STRIX_LM_HEAD_W8=w4w8rescore made this copy for the target already.
            packed, scales = st[0], st[1]
            reused = True
        else:
            packed, scales = pack_w4_from_w8(w_q8, w_s8, group8, group)
    else:
        in_dtype = w.dtype
        if st is not None and len(st) > 6 and st[6] == "w4" and st[3] == group:
            # STRIX_LM_HEAD_W8=w4rescore made this copy for the target already.
            packed, scales = st[0], st[1]
            reused = True
        else:
            packed, scales = pack_w4(w.data, group)

    can_stream = (w.size(1) % 256 == 0) and hasattr(
        torch.ops.strix, "w4a16_stream_gemm"
    )
    max_rows = W4_STREAM_MAX_ROWS if can_stream else W4_MAX_ROWS

    def approx(x):
        xa = _aligned_rows(x)
        if not can_stream or xa.shape[0] < W4_STREAM_MIN_ROWS:
            return torch.ops.strix.w4a16_skinny_gemm(
                xa, packed, scales, None, group, -1
            )
        return torch.ops.strix.w4a16_stream_gemm(
            xa, packed, scales, None, group, -1
        )

    # One random row against the dequantized int4 weights.
    g = torch.Generator(device=w.device).manual_seed(0)
    x = torch.randn(1, w.size(1), device=w.device, dtype=in_dtype, generator=g)
    try:
        got = approx(x).float()[0]
    except RuntimeError as e:
        log.warning("libstrix: draft head int4 skipped: %s", e)
        return None
    if is_w4w8 and reused:
        # Target lm_head_w8.check_w4w8 already validated (packed, scales)
        # against the original BF16 weight; verify finite output and use it
        # as the exact reference for the stream-kernel parity check below.
        if not bool(torch.isfinite(got).all()):
            log.warning("libstrix: draft head int4 skipped: non-finite output")
            return None
        want = got
    elif is_w4w8:
        want = torch.empty(w.size(0), device=w.device)
        for r0 in range(0, w.size(0), _CHUNK_ROWS):
            r1 = min(w.size(0), r0 + _CHUNK_ROWS)
            wc = _dequant_w8_chunk(w_q8, w_s8, group8, r0, r1)
            q, s = quantize_w4(wc, group)
            want[r0:r1] = dequantize_w4(q, s, group) @ x.float()[0]
        err = float((got - want).norm() / want.norm().clamp_min(1e-6))
        if not err < _MAX_ERR_W4:
            log.warning("libstrix: draft head int4 skipped: check error %.3g", err)
            return None
    else:
        want = torch.empty(w.size(0), device=w.device)
        for r0 in range(0, w.size(0), _CHUNK_ROWS):
            q, s = quantize_w4(w.data[r0 : r0 + _CHUNK_ROWS], group)
            want[r0 : r0 + q.size(0)] = dequantize_w4(q, s, group) @ x.float()[0]
        err = float((got - want).norm() / want.norm().clamp_min(1e-6))
        if not err < _MAX_ERR_W4:
            log.warning("libstrix: draft head int4 skipped: check error %.3g", err)
            return None
    if can_stream:
        xs = torch.zeros(
            (W4_STREAM_MIN_ROWS + 7, w.size(1)), device=w.device, dtype=in_dtype
        )
        xs[0].copy_(x[0])
        try:
            got_s = approx(xs).float()[0]
        except RuntimeError as e:
            log.warning("libstrix: draft head int4 stream disabled: %s", e)
            can_stream = False
            max_rows = W4_MAX_ROWS
        else:
            err_s = float((got_s - want).norm() / want.norm().clamp_min(1e-6))
            if not err_s < _MAX_ERR_W4:
                log.warning(
                    "libstrix: draft head int4 stream disabled: check error %.3g",
                    err_s,
                )
                can_stream = False
                max_rows = W4_MAX_ROWS

    def compute_candidates(hidden_states):
        if hidden_states.shape[0] == 0 or hidden_states.shape[0] > max_rows:
            return orig(hidden_states)
        if is_w4w8:
            return shortlist_topk_w8(
                hidden_states, approx, w_q8, w_s8, group8, vocab, k_short, top_k,
                lp.scale, lp.soft_cap, rescore=rescore,
            )
        return shortlist_topk(
            hidden_states, approx, w, vocab, k_short, top_k, lp.scale, lp.soft_cap,
            rescore=rescore,
        )

    had_own = "compute_candidates" in vars(model)
    model.compute_candidates = compute_candidates
    model._strix_draft_head_w4 = (packed, scales)
    rescore_lbl = (
        ("int8 rescore of the" if is_w4w8 else "bf16 rescore of the")
        if rescore
        else "no rescore,"
    )
    mem_lbl = (
        "reused target copy"
        if reused
        else f"{(packed.numel() + scales.numel() * scales.element_size()) / 2**20:.0f} MB"
    )
    log.info(
        "libstrix: draft LM head int4 group %d, %s top %d (%s, max %d rows%s)",
        group,
        rescore_lbl,
        k_short,
        mem_lbl,
        max_rows,
        f", stream from {W4_STREAM_MIN_ROWS}" if can_stream else "",
    )

    def undo():
        if had_own:
            model.compute_candidates = orig
        else:
            vars(model).pop("compute_candidates", None)
        vars(model).pop("_strix_draft_head_w4", None)

    return undo


def install_w4_logits(model, group: int, k_short: int):
    """Points an autoregressive draft's compute_logits (the gemma-4 assistant
    drafters, which read their own tied 262,144-row head once per draft token)
    at an int4 shortlist of its LM head: the int4 logits of every token, their
    top `k_short` recomputed from the bf16 rows (fp32 sums, rounded once), and
    every other logit capped at the smallest recomputed one, as
    STRIX_LM_HEAD_W8=rescore does. The greedy draft token is the bf16 head's
    whenever that token is in the int4 top `k_short`; the target verifies every
    token as before. Returns an undo function, or None (logged)."""
    log = _log()
    head = getattr(model, "lm_head", None)
    lp = getattr(model, "logits_processor", None)
    orig = getattr(model, "compute_logits", None)
    w = getattr(head, "weight", None)
    if orig is None or lp is None or w is None:
        log.info("libstrix: draft head int4 skipped (no compute_logits / lm_head)")
        return None
    if getattr(model, "masked_embedding", None) is not None:
        log.info("libstrix: draft head int4 skipped (hierarchical head)")
        return None
    if (
        w.dtype not in (torch.bfloat16, torch.float16)
        or w.dim() != 2
        or not w.is_cuda
        or w.size(1) % group
        or getattr(head, "tp_size", 1) != 1
        or getattr(head, "bias", None) is not None
    ):
        log.info("libstrix: draft head int4 skipped (head weight not plain bf16)")
        return None
    vocab = int(lp.org_vocab_size)
    k_short = min(int(k_short), vocab)
    packed, scales = pack_w4(w.data, group)

    can_stream = (w.size(1) % 256 == 0) and hasattr(
        torch.ops.strix, "w4a16_stream_gemm"
    )
    max_rows = W4_STREAM_MAX_ROWS if can_stream else W4_MAX_ROWS

    def approx(x):
        xa = _aligned_rows(x)
        if not can_stream or xa.shape[0] < W4_STREAM_MIN_ROWS:
            return torch.ops.strix.w4a16_skinny_gemm(
                xa, packed, scales, None, group, -1
            )
        return torch.ops.strix.w4a16_stream_gemm(
            xa, packed, scales, None, group, -1
        )

    g = torch.Generator(device=w.device).manual_seed(0)
    x = torch.randn(1, w.size(1), device=w.device, dtype=w.dtype, generator=g)
    try:
        got = approx(x).float()[0]
    except RuntimeError as e:
        log.warning("libstrix: draft head int4 skipped: %s", e)
        return None
    want = torch.empty(w.size(0), device=w.device)
    for r0 in range(0, w.size(0), _CHUNK_ROWS):
        q, s = quantize_w4(w.data[r0 : r0 + _CHUNK_ROWS], group)
        want[r0 : r0 + q.size(0)] = dequantize_w4(q, s, group) @ x.float()[0]
    err = float((got - want).norm() / want.norm().clamp_min(1e-6))
    if not err < _MAX_ERR_W4:
        log.warning("libstrix: draft head int4 skipped: check error %.3g", err)
        return None
    if can_stream:
        xs = torch.zeros(
            (W4_STREAM_MIN_ROWS + 7, w.size(1)), device=w.device, dtype=w.dtype
        )
        xs[0].copy_(x[0])
        try:
            got_s = approx(xs).float()[0]
        except RuntimeError as e:
            log.warning("libstrix: draft head int4 stream disabled: %s", e)
            can_stream = False
            max_rows = W4_MAX_ROWS
        else:
            err_s = float((got_s - want).norm() / want.norm().clamp_min(1e-6))
            if not err_s < _MAX_ERR_W4:
                log.warning(
                    "libstrix: draft head int4 stream disabled: check error %.3g",
                    err_s,
                )
                can_stream = False
                max_rows = W4_MAX_ROWS
    suppress = getattr(model, "_suppress_idx", None)

    def compute_logits(hidden_states, *args, **kwargs):
        if hidden_states.shape[0] == 0 or hidden_states.shape[0] > max_rows:
            return orig(hidden_states, *args, **kwargs)
        x = hidden_states
        a = approx(x)[..., :vocab]
        _, cand = torch.topk(a, k_short, dim=-1)
        rows = w[cand]  # [R, k_short, K]
        exact = torch.einsum("rk,rck->rc", x.float(), rows.float()).to(a.dtype)
        floor = exact.amin(-1, keepdim=True)
        logits = torch.minimum(a, floor).scatter_(-1, cand, exact)
        if lp.scale != 1.0:
            logits = logits * lp.scale
        if lp.soft_cap is not None:
            logits = torch.tanh(logits / lp.soft_cap) * lp.soft_cap
        sup = getattr(model, "_suppress_idx", suppress)
        if sup is not None:
            logits.index_fill_(1, sup, -float("inf"))
        return logits

    had_own = "compute_logits" in vars(model)
    model.compute_logits = compute_logits
    model._strix_draft_head_w4 = (packed, scales)
    log.info(
        "libstrix: draft LM head int4 group %d, bf16 rescore of the top %d "
        "(%.0f MB, autoregressive draft)",
        group,
        k_short,
        (packed.numel() + scales.numel() * scales.element_size()) / 2**20,
    )

    def undo():
        if had_own:
            model.compute_logits = orig
        else:
            vars(model).pop("compute_logits", None)
        vars(model).pop("_strix_draft_head_w4", None)

    return undo


def _w4_head(model, target_model):
    group = w4_group()
    if not group:
        return model
    head = _target_head(target_model)
    if head is None or getattr(model, "lm_head", None) is not head:
        _log().info("libstrix: draft head int4 skipped (draft has its own head)")
        return model
    install_w4_head(model, head, group, w4_k())
    return model


def _after_load(model, target_model, vllm_config, before: set[int]):
    drop_orphan_w8(model, before)
    if disabled("draft_head"):
        return model
    # The int4 shortlist first: it reads the target's bf16 head, and an FP8
    # copy on top would give the draft a second one-byte copy of it.
    model = _w4_head(model, target_model)
    if getattr(model, "_strix_draft_head_w4", None) is not None:
        return model
    return _fp8_head_copy(model, target_model, vllm_config)


def _register_gemma4_mtp() -> None:
    """STRIX_DRAFT_HEAD_W4 on the gemma-4 assistant (MTP) drafters."""
    try:
        from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator
    except ImportError:
        return
    load = Gemma4Speculator.load_draft_model
    if getattr(load, "strix_wrapped", False):
        return

    def wrapped(self, target_model, target_attn_layer_names, _load=load):
        before = _w8_keys()
        model = _load(self, target_model, target_attn_layer_names)
        # The MTP drafter replaces its own LM head with the target's too.
        drop_orphan_w8(model, before)
        group = w4_group()
        if group and not disabled("draft_head"):
            install_w4_logits(model, group, w4_k())
        return model

    wrapped.strix_wrapped = True
    Gemma4Speculator.load_draft_model = wrapped


# --- MTP draft head (reduced vocab / independent quant) & draft MoE quant ----


@torch.no_grad()
def pack_moe_w4(
    w: torch.Tensor, group: int = 32, chunk_experts: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack 3D bf16/fp16 MoE weight `[E, N, K]` into `moe_wna16` little-endian
    uint8 nibbles `[E, N, K // 2]` (q + 8, q in [-7, 7]) + scales `[E, N, K // group]`."""
    e, n, k = w.shape
    if k % group or k % 64 or n % 64:
        raise ValueError(f"MoE W4 requires N%64==0, K%64==0, K%{group}==0 (got {tuple(w.shape)})")
    out_q = torch.empty((e, n, k // 2), dtype=torch.uint8, device=w.device)
    out_s = torch.empty((e, n, k // group), dtype=w.dtype, device=w.device)
    for e0 in range(0, e, chunk_experts):
        e1 = min(e, e0 + chunk_experts)
        wf = w[e0:e1].float().view(e1 - e0, n, k // group, group)
        s = (wf.abs().amax(-1) / 7.0).to(w.dtype)
        s = torch.where(s == 0, torch.ones_like(s), s)
        q = (
            torch.round(wf / s.float().unsqueeze(-1))
            .clamp_(-7, 7)
            .add_(8)
            .to(torch.uint8)
            .view(e1 - e0, n, k // 2, 2)
        )
        out_q[e0:e1].copy_(q[..., 0] | (q[..., 1] << 4))
        out_s[e0:e1].copy_(s)
    return out_q, out_s


@torch.no_grad()
def pack_moe_w8(
    w: torch.Tensor, chunk_experts: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 3D bf16/fp16 MoE weight `[E, N, K]` into per-channel signed
    int8 `[E, N, K]` + fp32 scales `[E, N, 1]` for `moe_int8_*` (w8a16)."""
    e, n, k = w.shape
    if k % 64 or n % 64:
        raise ValueError(f"MoE W8 requires N%64==0, K%64==0 (got {tuple(w.shape)})")
    out_q = torch.empty((e, n, k), dtype=torch.int8, device=w.device)
    out_s = torch.empty((e, n, 1), dtype=torch.float32, device=w.device)
    for e0 in range(0, e, chunk_experts):
        e1 = min(e, e0 + chunk_experts)
        wf = w[e0:e1].float()
        s = (wf.abs().amax(-1, keepdim=True) / 127.0).clamp_min_(1e-12)
        q = torch.round(wf / s).clamp_(-127, 127).to(torch.int8)
        out_q[e0:e1].copy_(q)
        out_s[e0:e1].copy_(s)
    return out_q, out_s


def _build_draft_token_ids(
    prefix_size: int, vocab_size: int, model_config=None
) -> tuple[int, list[int] | None]:
    """Return `(n_valid, token_ids_or_None)`. `None` means a contiguous prefix
    `0..n_valid-1` requiring no scatter/index gather."""
    if prefix_size <= 0 or prefix_size >= vocab_size:
        return vocab_size, None
    if (
        model_config is not None
        and getattr(model_config, "tokenizer_mode", None) == "mistral"
        and prefix_size >= 1000
    ):
        # Mistral Tekken places all special tokens in 0..999 and bytes in 1000..1255.
        return prefix_size, None
    extra_ids: list[int] = []
    if model_config is not None:
        try:
            from vllm.tokenizers import get_tokenizer

            tok = get_tokenizer(
                model_config.tokenizer,
                trust_remote_code=getattr(model_config, "trust_remote_code", False),
                revision=getattr(model_config, "tokenizer_revision", None),
            )
            extra_ids = [
                *getattr(tok, "all_special_ids", ()),
                *getattr(tok, "get_added_vocab", lambda: {})().values(),
            ]
        except Exception:
            extra_ids = []
    extras = sorted({i for i in extra_ids if prefix_size <= i < vocab_size})
    if not extras:
        return prefix_size, None
    ids = list(range(prefix_size)) + extras
    return len(ids), ids


def _pad_rows_64(w: torch.Tensor) -> torch.Tensor:
    rem = w.size(0) % 64
    if rem == 0:
        return w
    pad = torch.zeros((64 - rem, w.size(1)), dtype=w.dtype, device=w.device)
    return torch.cat((w, pad), dim=0)


def _greedy_argmax(logits: torch.Tensor) -> torch.Tensor:
    try:
        from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

        return greedy_argmax(logits)
    except ImportError:
        return logits.masked_fill(logits.isnan(), float("-inf")).argmax(dim=-1)


@torch.no_grad()
def install_mtp_draft_head(
    speculator,
    model: torch.nn.Module,
    target_model: torch.nn.Module | None = None,
    *,
    prefix_size: int | None = None,
    quant_mode: str | None = None,
    rescore_k: int | None = None,
    token_ids_override: list[int] | None = None,
):
    """Install a quantized and/or reduced-vocabulary LM head on an MTP/Eagle
    draft model (`get_top_tokens` + `compute_logits`), leaving the target head
    untouched. Returns an undo function, or None when inactive/skipped."""
    log = _log()
    spec_cfg = getattr(speculator, "speculative_config", None) if speculator else None
    vllm_cfg = getattr(speculator, "vllm_config", None) if speculator else None
    model_cfg = getattr(vllm_cfg, "model_config", None) if vllm_cfg else None

    if prefix_size is None:
        prefix_size = draft_head_vocab()
        if (
            prefix_size == 0
            and spec_cfg is not None
            and getattr(spec_cfg, "mtp_draft_vocab_size", None) is not None
            and getattr(model, "draft_token_ids", None) is None
        ):
            # Work around Qwen4ExpMTP.__init__ reading target model_config
            # instead of speculative_config.mtp_draft_vocab_size.
            prefix_size = int(spec_cfg.mtp_draft_vocab_size)
    if quant_mode is None:
        quant_mode, env_k = draft_head_quant()
        if rescore_k is None:
            rescore_k = env_k
    if rescore_k is None:
        rescore_k = _DEFAULT_DRAFT_RESCORE_K
    if prefix_size > 0 and quant_mode is None:
        quant_mode = "w4"
    if prefix_size == 0 and quant_mode is None:
        return None

    head = getattr(model, "lm_head", None)
    lp = getattr(model, "logits_processor", None)
    w = getattr(head, "weight", None)
    st = getattr(head, "_strix_lm_w8", None)
    is_w4w8 = (
        w is not None
        and w.dtype == torch.uint8
        and st is not None
        and len(st) > 6
        and st[6] == "w4w8"
    )
    if (
        head is None
        or w is None
        or (not is_w4w8 and w.dtype not in (torch.bfloat16, torch.float16))
        or w.dim() != 2
        or not w.is_cuda
        or getattr(head, "tp_size", 1) != 1
        or getattr(head, "bias", None) is not None
    ):
        log.info("libstrix: MTP draft head override skipped (head not plain bf16/fp16)")
        return None

    full_vocab = int(getattr(lp, "org_vocab_size", w.size(0)))
    full_vocab = min(full_vocab, w.size(0))
    k_dim = w.size(1)
    if quant_mode in ("w4", "w4rescore", "w8") and k_dim % 128 != 0:
        log.info("libstrix: MTP draft head %s skipped (K=%d not divisible by 128)", quant_mode, k_dim)
        return None
    if quant_mode in ("w2", "w2rescore") and k_dim % 64 != 0:
        log.info("libstrix: MTP draft head %s skipped (K=%d not divisible by 64)", quant_mode, k_dim)
        return None

    if token_ids_override is not None:
        token_ids = list(token_ids_override)
        n_valid = len(token_ids)
    else:
        n_valid, token_ids = _build_draft_token_ids(prefix_size, full_vocab, model_cfg)
    n_pad = ((n_valid + 63) // 64) * 64

    draft_token_ids: torch.Tensor | None = None
    if token_ids is not None:
        draft_token_ids = torch.tensor(token_ids, dtype=torch.int64, device=w.device)

    reused = False
    added_bytes = 0
    keep_state: tuple = ()
    w_q8_t = w_s8_t = w_s32_t = None
    group8 = 128
    if is_w4w8:
        w_q8_t, w_s8_t, w_s32_t = st[2]
        group8 = int(st[3])

    def _subset_bf16() -> torch.Tensor:
        if draft_token_ids is None:
            return w[:n_valid]
        return w.index_select(0, draft_token_ids).contiguous()

    def _subset_w8() -> tuple[torch.Tensor, torch.Tensor, int]:
        if draft_token_ids is None:
            return w_q8_t[:n_valid], w_s8_t[:n_valid], 0
        q_sub = w_q8_t.index_select(0, draft_token_ids).contiguous()
        s_sub = w_s8_t.index_select(0, draft_token_ids).contiguous()
        return q_sub, s_sub, q_sub.numel() + s_sub.numel() * s_sub.element_size()

    if quant_mode in ("w4", "w4rescore"):
        if (
            draft_token_ids is None
            and st is not None
            and len(st) > 6
            and st[6] in ("w4", "w4w8")
            and st[3] == 128
            and n_pad <= st[0].size(0)
        ):
            packed, scales = st[0][:n_pad], st[1][:n_pad]
            reused = True
        elif is_w4w8:
            packed, scales = pack_w4_from_w8(
                w_q8_t, w_s8_t, group8, 128, draft_token_ids, n_valid, pad64=True
            )
            added_bytes = packed.numel() + scales.numel() * scales.element_size()
        else:
            w_sub = _subset_bf16()
            packed, scales = pack_w4(_pad_rows_64(w_sub), 128)
            added_bytes = packed.numel() + scales.numel() * scales.element_size()
        if quant_mode == "w4rescore":
            if is_w4w8:
                from strix_vllm import lm_head_w8

                wq8_sub, ws8_sub, extra_b = _subset_w8()
                added_bytes += extra_b
                keep_state = (packed, scales, wq8_sub, ws8_sub)

                def _logits_2d(x_2d: torch.Tensor) -> torch.Tensor:
                    out, _ = lm_head_w8.w4w8_rescore_with_top(
                        x_2d, packed, scales, wq8_sub, ws8_sub, None, 128, group8, rescore_k, False
                    )
                    return out
            else:
                w_ref = _subset_bf16()
                if draft_token_ids is not None:
                    added_bytes += w_ref.numel() * w_ref.element_size()
                keep_state = (packed, scales, w_ref)

                def _logits_2d(x_2d: torch.Tensor) -> torch.Tensor:
                    out, _ = torch.ops.strix.lm_head_w4_rescore_top(
                        x_2d, packed, scales, w_ref, None, 128, rescore_k, False, None
                    )
                    return out
        else:
            keep_state = (packed, scales)

            def _logits_2d(x_2d: torch.Tensor) -> torch.Tensor:
                return torch.ops.strix.lm_head_w4(
                    x_2d, packed, scales, None, 128, n_valid
                )
    elif quant_mode in ("w2", "w2rescore"):
        if (
            draft_token_ids is None
            and st is not None
            and len(st) > 6
            and st[6] == "w2"
            and st[3] == 64
            and n_pad <= st[0].size(0)
        ):
            packed, sm = st[0][:n_pad], st[1][:n_pad]
            reused = True
        elif is_w4w8:
            packed, sm = pack_w2_from_w8(
                w_q8_t, w_s8_t, group8, 64, draft_token_ids, n_valid, pad64=True
            )
            added_bytes = packed.numel() + sm.numel() * sm.element_size()
        else:
            w_sub = _subset_bf16()
            packed, sm = pack_w2(_pad_rows_64(w_sub), 64)
            added_bytes = packed.numel() + sm.numel() * sm.element_size()
        if quant_mode == "w2rescore":
            if is_w4w8:
                wq8_sub, ws8_sub, extra_b = _subset_w8()
                added_bytes += extra_b
                keep_state = (packed, sm, wq8_sub, ws8_sub)

                def _logits_2d(x_2d: torch.Tensor) -> torch.Tensor:
                    logits = torch.ops.strix.lm_head_w2(
                        x_2d, packed, sm, None, 64, n_valid
                    )
                    return _rescore_logits_w8(logits, x_2d, wq8_sub, ws8_sub, group8, rescore_k)
            else:
                w_ref = _subset_bf16()
                if draft_token_ids is not None:
                    added_bytes += w_ref.numel() * w_ref.element_size()
                keep_state = (packed, sm, w_ref)

                def _logits_2d(x_2d: torch.Tensor) -> torch.Tensor:
                    out, _ = torch.ops.strix.lm_head_w2_rescore_top(
                        x_2d, packed, sm, w_ref, None, 64, rescore_k, False, None
                    )
                    return out
        else:
            keep_state = (packed, sm)

            def _logits_2d(x_2d: torch.Tensor) -> torch.Tensor:
                return torch.ops.strix.lm_head_w2(
                    x_2d, packed, sm, None, 64, n_valid
                )
    elif quant_mode == "w8" or is_w4w8:
        from vllm.utils.platform_utils import num_compute_units

        cu = num_compute_units()
        if is_w4w8 and draft_token_ids is None and group8 == 128 and n_valid == w_q8_t.size(0):
            w_q, w_s, w_s32 = w_q8_t, w_s8_t, w_s32_t
            reused = True
        elif is_w4w8:
            w_q, w_s, extra_b = _subset_w8()
            w_s32 = w_s.float().t().contiguous()
            added_bytes = extra_b + w_s32.numel() * w_s32.element_size()
        else:
            w_sub = _subset_bf16()
            w_q, w_s, w_s32 = torch.ops.strix.lm_head_w8_quantize(w_sub, 128)
            added_bytes = (
                w_q.numel()
                + w_s.numel() * w_s.element_size()
                + w_s32.numel() * w_s32.element_size()
            )
        keep_state = (w_q, w_s, w_s32)

        def _logits_2d(x_2d: torch.Tensor) -> torch.Tensor:
            return torch.ops.strix.lm_head_w8(
                x_2d, w_q, w_s, w_s32, None, cu, group8 if is_w4w8 else 128
            )
    else:  # bf16
        w_ref = _subset_bf16()
        if draft_token_ids is not None:
            added_bytes = w_ref.numel() * w_ref.element_size()
        keep_state = (w_ref,)

        def _logits_2d(x_2d: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.linear(x_2d, w_ref)

    scale = float(getattr(lp, "scale", 1.0)) if lp is not None else 1.0
    soft_cap = getattr(lp, "soft_cap", None) if lp is not None else None
    in_dtype = w_s8_t.dtype if is_w4w8 else w.dtype

    def get_top_tokens(hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        if x_2d.dtype != in_dtype:
            x_2d = x_2d.to(in_dtype)
        logits = _logits_2d(x_2d)
        if logits.size(-1) > n_valid:
            logits = logits[..., :n_valid]
        if scale < 0.0:
            logits = logits * scale
        ids = _greedy_argmax(logits)
        if draft_token_ids is not None:
            return draft_token_ids[ids]
        return ids

    def compute_logits(hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        if x_2d.dtype != in_dtype:
            x_2d = x_2d.to(in_dtype)
        logits = _logits_2d(x_2d)
        if logits.size(-1) > n_valid:
            logits = logits[..., :n_valid]
        if soft_cap is not None:
            logits = torch.tanh(logits / soft_cap) * soft_cap
        if scale != 1.0:
            logits = logits * scale
        if n_valid < full_vocab:
            full = logits.new_full((logits.size(0), full_vocab), -float("inf"))
            if draft_token_ids is None:
                full[:, :n_valid].copy_(logits)
            else:
                full.scatter_(1, draft_token_ids.unsqueeze(0).expand_as(logits), logits)
            logits = full
        return logits.reshape(*hidden_states.shape[:-1], logits.size(-1))

    had_top = "get_top_tokens" in vars(model)
    orig_top = getattr(model, "get_top_tokens", None)
    had_logits = "compute_logits" in vars(model)
    orig_logits = getattr(model, "compute_logits", None)
    model.get_top_tokens = get_top_tokens
    model.compute_logits = compute_logits
    model._strix_mtp_draft_head = (quant_mode, n_valid, draft_token_ids, keep_state)

    prev_local_argmax = None
    if (
        speculator is not None
        and getattr(spec_cfg, "use_local_argmax_reduction", None) is None
        and not getattr(speculator, "use_draft_logits", False)
        and not getattr(speculator, "use_acceptance_estimator", False)
    ):
        prev_local_argmax = getattr(speculator, "use_local_argmax_reduction", None)
        speculator.use_local_argmax_reduction = True

    extra_lbl = f", top-{rescore_k} rescore" if quant_mode.endswith("rescore") else ""
    reuse_lbl = ", reused target copy" if reused else f", +{added_bytes / 2**20:.0f} MiB"
    vocab_lbl = (
        f"{n_valid}/{full_vocab} vocab ({'prefix' if draft_token_ids is None else 'prefix+special'})"
        if n_valid < full_vocab
        else f"full {full_vocab} vocab"
    )
    log.info(
        "libstrix: MTP draft LM head %s (%s%s%s, local_argmax=%s)",
        quant_mode,
        vocab_lbl,
        extra_lbl,
        reuse_lbl,
        bool(getattr(speculator, "use_local_argmax_reduction", True)),
    )

    def undo():
        if had_top:
            model.get_top_tokens = orig_top
        else:
            vars(model).pop("get_top_tokens", None)
        if had_logits:
            model.compute_logits = orig_logits
        else:
            vars(model).pop("compute_logits", None)
        vars(model).pop("_strix_mtp_draft_head", None)
        if speculator is not None and prev_local_argmax is not None:
            speculator.use_local_argmax_reduction = prev_local_argmax

    return undo


@torch.no_grad()
def quantize_draft_moe(model: torch.nn.Module, mode: str | None = None) -> int:
    """Online W4A16/W8A16 quantization for unquantized BF16 MoE layers inside
    an MTP draft model (e.g., Qwen4ExpMTP's 1.61 GB `mtp.layers.0` experts).
    Returns number of MoE layers converted."""
    import gc

    if disabled("draft_moe_quant"):
        return 0
    if mode is None:
        mode = draft_moe_quant()
    if mode not in ("w4", "w8"):
        return 0
    log = _log()
    converted = 0
    freed_total = 0
    for name, mod in model.named_modules():
        w1 = getattr(mod, "w13_weight", None)
        w2 = getattr(mod, "w2_weight", None)
        qm = getattr(mod, "quant_method", None)
        mk = getattr(qm, "moe_kernel", None) if qm is not None else None
        fe = getattr(mk, "fused_experts", None) if mk is not None else None
        if (
            not isinstance(w1, torch.nn.Parameter)
            or not isinstance(w2, torch.nn.Parameter)
            or w1.dim() != 3
            or w2.dim() != 3
            or w1.dtype != torch.bfloat16
            or w2.dtype != torch.bfloat16
            or not w1.is_cuda
            or fe is None
            or not hasattr(fe, "_apply_draft_quant")
            or getattr(fe, "w1_bias", None) is not None
            or getattr(fe, "w2_bias", None) is not None
        ):
            continue
        e, n, k = w1.shape
        if n % 64 != 0 or k % 64 != 0 or (n // 2) % 64 != 0:
            continue
        bf16_bytes = (w1.numel() + w2.numel()) * w1.element_size()
        if mode == "w4":
            group = 32
            w1_q, s1 = pack_moe_w4(w1.data, group=group)
            w2_q, s2 = pack_moe_w4(w2.data, group=group)
            # Verify plan selects our HIP decode route on 1 token before swapping.
            dummy_x = torch.empty((1, k), dtype=torch.bfloat16, device=w1.device)
            dummy_ids = torch.zeros((1, 1), dtype=torch.int32, device=w1.device)
            route, _, _, why = torch.ops.strix.moe_wna16_plan(
                dummy_x, w1_q, w2_q, s1, s2, dummy_ids, group, "silu",
                False, True, True, False, False,
            )
            import strix

            if route not in (strix._C.MOE_WNA16_W4_DECODE, strix._C.MOE_WNA16_W4A16):
                log.warning("libstrix: draft MoE w4 skipped on %s (%s)", name, why)
                continue
            dq = ("w4", s1, s2, group)
            new_bytes = (
                w1_q.numel()
                + w2_q.numel()
                + (s1.numel() + s2.numel()) * s1.element_size()
            )
        else:
            w1_q, s1 = pack_moe_w8(w1.data)
            w2_q, s2 = pack_moe_w8(w2.data)
            dummy_x = torch.empty((1, k), dtype=torch.bfloat16, device=w1.device)
            dummy_ids = torch.zeros((1, 1), dtype=torch.int32, device=w1.device)
            route, _, _, why = torch.ops.strix.moe_int8_plan(
                dummy_x, None, None, w1_q, w2_q, s1, s2, dummy_ids,
                True, True, "", False, True,
            )
            import strix

            if route == strix._C.MOE_INT8_ROUTE_TRITON:
                log.warning("libstrix: draft MoE w8 skipped on %s (%s)", name, why)
                continue
            dq = ("w8", s1, s2, 0)
            new_bytes = (
                w1_q.numel()
                + w2_q.numel()
                + (s1.numel() + s2.numel()) * s1.element_size()
            )
        del w1, w2
        del mod._parameters["w13_weight"]
        del mod._parameters["w2_weight"]
        mod.register_parameter("w13_weight", torch.nn.Parameter(w1_q, requires_grad=False))
        mod.register_parameter("w2_weight", torch.nn.Parameter(w2_q, requires_grad=False))
        fe._strix_draft_quant = dq
        converted += 1
        freed_total += max(0, bf16_bytes - new_bytes)
    if converted:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log.info(
            "libstrix: draft MoE %s quantized %d layer(s) (%.0f MiB freed)",
            mode,
            converted,
            freed_total / 2**20,
        )
    return converted


def _wrap_skip_rescore_load(cls) -> None:
    """Wrap `cls.load_draft_model` to apply draft-head overrides and draft MoE
    quantization on shared-head Eagle/MTP drafters."""
    load = getattr(cls, "load_draft_model", None)
    if load is None or getattr(load, "strix_wrapped", False):
        return

    def wrapped(self, target_model, target_attn_layer_names, _load=load):
        before = _w8_keys()
        model = _load(self, target_model, target_attn_layer_names)
        drop_orphan_w8(model, before)
        if not disabled("draft_head"):
            quantize_draft_moe(model)
            installed = install_mtp_draft_head(self, model, target_model)
            if (
                installed is None
                and "draft_head_skip_rescore" in _env_names("STRIX_ENABLE")
                and not disabled("draft_head_skip_rescore")
            ):
                head = getattr(model, "lm_head", None)
                lp = getattr(model, "logits_processor", None)
                st = getattr(head, "_strix_lm_w8", None)
                inner = (
                    target_model.get_language_model()
                    if hasattr(target_model, "get_language_model")
                    else target_model
                )
                target_lps = (
                    getattr(target_model, "logits_processor", None),
                    getattr(inner, "logits_processor", None),
                )
                if (
                    lp is not None
                    and all(lp is not t for t in target_lps)
                    and st is not None
                    and ((len(st) > 6 and st[6] in ("w4", "w4w8")) or st[5] > 0)
                ):
                    lp._strix_skip_rescore = True
                    _log().info("libstrix: draft LM head skips bf16 rescore (target verifies)")
        return model

    wrapped.strix_wrapped = True
    cls.load_draft_model = wrapped


def _register_eagle_mtp() -> None:
    """Skip redundant bf16 rescoring on Eagle/MTP drafts sharing a rescored head."""
    for mod_name, cls_name in (
        ("vllm.v1.worker.gpu.spec_decode.eagle.speculator", "EagleSpeculator"),
        ("vllm.v1.worker.gpu.spec_decode.mtp.speculator", "MTPSpeculator"),
        (
            "vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator",
            "MultiModuleMTPSpeculator",
        ),
    ):
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
        except ImportError:
            continue
        if cls is not None:
            _wrap_skip_rescore_load(cls)


def register() -> None:
    _register_gemma4_mtp()
    _register_eagle_mtp()
    from vllm.v1.worker.gpu.spec_decode.dflash import utils as dflash
    from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark

    for module, name in ((dflash, "load_dflash_model"), (dspark, "load_dspark_model")):
        load = getattr(module, name)
        if getattr(load, "strix_wrapped", False):
            continue

        def wrapped(target_model, vllm_config, _load=load):
            before = _w8_keys()
            return _after_load(
                _load(target_model, vllm_config), target_model, vllm_config, before
            )

        wrapped.strix_wrapped = True
        setattr(module, name, wrapped)
