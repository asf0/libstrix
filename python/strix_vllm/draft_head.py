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
    shortlist of `head` (the target's LM head, bf16 weight). Returns an undo
    function, or None (logged) when the head or the draft does not qualify."""
    log = _log()
    w = getattr(head, "weight", None)
    orig = getattr(model, "compute_candidates", None)
    lp = getattr(model, "candidate_logits_processor", None)
    selector = getattr(getattr(model, "model", None), "candidate_selector", None)
    if orig is None or lp is None or selector is None:
        log.info("libstrix: draft head int4 skipped (not a DFlash 2 draft)")
        return None
    if (
        w is None
        or w.dtype not in (torch.bfloat16, torch.float16)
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
    st = getattr(head, "_strix_lm_w8", None)
    if st is not None and len(st) > 6 and st[6] == "w4" and st[3] == group:
        # STRIX_LM_HEAD_W8=w4rescore made this copy for the target already.
        packed, scales = st[0], st[1]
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

    def compute_candidates(hidden_states):
        if hidden_states.shape[0] == 0 or hidden_states.shape[0] > max_rows:
            return orig(hidden_states)
        return shortlist_topk(
            hidden_states, approx, w, vocab, k_short, top_k, lp.scale, lp.soft_cap,
            rescore=rescore,
        )

    had_own = "compute_candidates" in vars(model)
    model.compute_candidates = compute_candidates
    model._strix_draft_head_w4 = (packed, scales)
    log.info(
        "libstrix: draft LM head int4 group %d, %s top %d (%.0f MB, max %d rows%s)",
        group,
        "bf16 rescore of the" if rescore else "no rescore,",
        k_short,
        (packed.numel() + scales.numel() * scales.element_size()) / 2**20,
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


def _wrap_skip_rescore_load(cls) -> None:
    """Wrap `cls.load_draft_model` to skip bf16 rescoring on shared heads."""
    load = getattr(cls, "load_draft_model", None)
    if load is None or getattr(load, "strix_wrapped", False):
        return

    def wrapped(self, target_model, target_attn_layer_names, _load=load):
        before = _w8_keys()
        model = _load(self, target_model, target_attn_layer_names)
        drop_orphan_w8(model, before)
        if (
            "draft_head_skip_rescore" in _env_names("STRIX_ENABLE")
            and not disabled("draft_head")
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
                and ((len(st) > 6 and st[6] == "w4") or st[5] > 0)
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
