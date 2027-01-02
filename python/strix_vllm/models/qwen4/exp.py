# SPDX-License-Identifier: GPL-3.0-only
"""Qwen3.8-Flash-Next and Qwen4-35B-A3B (qwen4_exp) prefill swaps.

qsa_rows: QSA sparse attention for prefill. Two strix kernels:
- qsa_union_attn_bf16 (csrc/attn/qsa_union_bf16.hip) for a single request of
  at most _UNION_MAX_TOKENS tokens: 16 consecutive rows gather the union of
  their selections once, cheap while neighbouring rows select nearly the same
  tokens (early in a prompt);
- qsa_rows_attn_bf16 (csrc/attn/qsa_rows_bf16.hip) for longer requests and
  every batched prefill: one query row per wave pair, its 12 query heads (GQA
  12) as the WMMA columns over its own selected tokens; 1.5x vLLM's
  RDNA-tuned Triton kernel on real selections from 300 to 15k rows and 45k to
  205k context, and no position limit.
All three QSA kernels take GQA 12 (Flash-Next, 24 query heads) and GQA 8
(Qwen4-35B-A3B, 16 query heads) over head_dim 256 (_GROUPS).
An fp8 or int8 cache goes through qsa_union_attn_bf16's compact fp16 copy
(qsa_kv_to_f16) for single-request prefills up to _UNION_MAX_TOKENS, or is cast
/ dequantized to bf16 pages for longer or batched prefills; that pays off from
_MIN_ROWS rows. Smaller fp8 batches (decode, verify, the last
chunk of a prompt) take qsa_decode_fp8 (csrc/attn/qsa_decode_fp8.hip): the
per-row WMMA form reading the fp8 cache directly, each row's selection split
over blocks (2.3-4.8x vLLM's kernel at 1-16 rows; STRIX_DISABLE=qsa_decode).
Smaller int8 batches keep vLLM's kernel.

vLLM's AMD QSA module imports `qsa_sparse_paged_attention` from
`vllm.models.qwen4_exp.amd.ops.qsa` at call time, so swapping the module
attribute is enough.

qsa_indexer: the QSA indexer's paged scores for a single-request prefill on
strix::qsa_indexer_bf16 (1.1-1.7x vLLM's Triton kernel at 16k rows over 16k
to 128k context);
vLLM's qsa_select_paged_tokens calls `qsa_mqa_paged` from its module globals.

hc_up_gate_mix: the hyper-connection up projection fused with the gated mix
(strix::hc_up_gate_mix_bf16) from 512 rows: 5.2 vs 6.7 ms at 16k rows and no
[M, 4H] gate in memory; decode batches use dense_w8's int8 copy of the up
weight, other batches the unfused path (vLLM's GEMM, then hc_gate_mix).
vLLM's GatedResidual computes `hc_gate_mix(xn, input_mix_weight_up(lowrank))`.
The plugin gives input_mix_weight_up a forward that returns `(lowrank,
weight)` instead of the product (the layer stays a ReplicatedLinear) and
rebinds the module's `hc_gate_mix`, which sends such a pair to one custom op,
vllm.strix_hc_up_gate_mix.

hc_combine_norm: the combine of a block's output into the residual streams
plus their RMSNorm, one workgroup per row from 512 rows on
strix::hc_combine_norm_bf16 (csrc/gemm/hc_combine_norm_bf16.hip), falling back
to vLLM's hc._hc_combine_norm Triton row kernel off-geometry or with
STRIX_DISABLE=hc_combine_norm_hip (9.2 -> 5.2 ms at 16k rows). For 4-stream
prefill sites with injection
rows in w_down, _hc_cam_chain runs strix::hc_combine_norm_inj_bf16 (which
fuses the 4-row w_down[low:low+4] injection dot-product into the combine+norm
pass) so the down GEMM drops those rows (N = low, e.g. 256 instead of 272;
STRIX_DISABLE=hc_combine_norm_inj keeps the full down GEMM).

hc_dec_mix: GatedResidual.combine_and_mix (all 81 of Qwen4-35B-A3B's
combine-and-mix sites per step: 80 layer sites and the final mixer, and the
MTP layer's) as one custom op, vllm.strix_hc_combine_and_mix. Decode batches
(1-8 rows) run strix::hc_dec_mix: the combine, norm, down GEMV, silu, up GEMV
and gate mix in two kernels (three at 7-8 rows) on dense_w8's int8 copies of
the HC weights, instead of five (hc_combine_norm, two skinny GEMVs, hc_silu,
hc_gate_mix). Other batches run that chain inside the op as the traced model
did (strix_hc_combine_norm, the down linear's quant method, hc_silu,
strix_hc_up_gate_mix). Only modules whose shapes the kernel takes (4 streams
of a multiple of 512 columns, low rank a multiple of 16 up to 512, down rows
a multiple of 16: Qwen4-35B-A3B's 256 and Flash-Next's 320) are routed to the
op; the rest keep vLLM's method. A final mixer (use_combine=False) has no
injection rows in its down weight (input_mix_weight_down, L rows) and returns
no injection; the op returns an empty column slice for it.

hc_prefill_mix: opt-in (STRIX_ENABLE=hc_prefill_mix for layer sites with low
rank 256, or STRIX_ENABLE=hc_prefill_mix_all to include Flash-Next's 320 and
the final mixers); inside that op, batches from _HC_PF_MIN_ROWS rows run
strix::hc_prefill_mix_bf16 (csrc/gemm/hc_prefill_mix.hip) instead of the chain.
Default off because the chain with hc_combine_norm_inj_bf16 + N=low down GEMM
+ hc_up_gate_mix_bf16 is faster across prefill row counts.
"""

import math
import os
import types

import torch

from strix_vllm import _env_names, disabled

# Rows from which an fp8 / int8 cache is converted for the strix kernel (the
# conversion reads every page a request uses). A bf16 cache takes the kernel
# from _BF16_MIN_ROWS. STRIX_QSA_MIN_ROWS lowers the floor for accuracy runs.
_MIN_ROWS = int(os.environ.get("STRIX_QSA_MIN_ROWS") or "1024")
_BF16_MIN_ROWS = 128
# A single-request chunk whose request is at most this long takes the union
# kernel: early in a prompt neighbouring rows select nearly the same tokens and
# a 16-row union is cheap (64k-token wikitext prefill, ms per QSA layer, union
# against per-row: 69 / 102 at 0-16k, 105 / 113 at 16-32k, 108 / 114 at
# 32-48k, 121 / 116 at 48-64k; one layer at 135k: 191 / 117).
_UNION_MAX_TOKENS = int(os.environ.get("STRIX_QSA_UNION_MAX_TOKENS") or "49152")
# Opt-in (STRIX_ENABLE=qsa_union_batch): a chunk of several requests runs the
# union kernel per request of at least _UNION_REQ_ROWS rows (each request's
# rows as if it were alone) and the per-row kernel on the runs of smaller
# ones. Qwen4-35B-A3B selections of neighbouring rows overlap more than
# Flash-Next's (16-row union 1.83x one row's tokens against 3.38x): 18.3
# against 25.5 ms per layer at 8k rows in a served prefill.
_UNION_BATCH = "qsa_union_batch" in _env_names("STRIX_ENABLE")
_UNION_REQ_ROWS = int(os.environ.get("STRIX_QSA_UNION_REQ_ROWS") or "64")
# fp8 / int8_per_token_head / k8v4_per_token_head batches below _MIN_ROWS
# (decode, verify) on strix::qsa_decode_{fp8,i8,k8v4}.
_decode_ok = False
_decode_i8_ok = False
_decode_k8v4_ok = False
# Query heads per KV head the QSA kernels take: Flash-Next 12, Qwen4-35B-A3B 8.
_GROUPS = (12, 8)
# vLLM's fp8 QSA cache (--kv-cache-dtype=fp8), viewed in the platform's flavor.
_FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)


def _rows_shape_ok(q, k_cache, v_cache, logical_indices, block_table) -> bool:
    """Shapes the strix QSA kernels take (dtype of the cache aside)."""
    k8v4 = k_cache.dtype == torch.int8 and v_cache.dtype == torch.uint8
    return (
        block_table.dim() == 2
        and block_table.stride(1) == 1
        and block_table.dtype == torch.int32
        and q.dtype == torch.bfloat16
        and (
            k8v4
            or (
                k_cache.dtype == v_cache.dtype
                and k_cache.dtype in (torch.bfloat16, torch.int8, *_FP8)
            )
        )
        and q.dim() == 3
        and q.shape[2] == 256
        and q.stride(2) == 1
        and k_cache.dim() == 4
        and k_cache.stride(3) == 1
        and v_cache.stride(3) == 1
        and q.shape[1] in tuple(g * k_cache.shape[2] for g in _GROUPS)
        and logical_indices.dtype == torch.int32
        and logical_indices.stride(1) == 1
    )


# Cached key into vLLM's attn_metadata dict for a QSAIndexerMetadata entry
# carrying the batch's CPU `max_seq_len`.
_IDX_META_KEY: str | None = None


def _known_seq_len(rows: int, reqs: int, capacity: int) -> int:
    """Return `min(max_seq_len, capacity)` from vLLM's current
    QSAIndexerMetadata on CPU without GPU->CPU sync, or 0 if unavailable."""
    global _IDX_META_KEY
    try:
        from vllm.forward_context import get_forward_context

        meta = get_forward_context().attn_metadata
    except Exception:
        return 0
    if isinstance(meta, list):
        meta = meta[0] if meta else None
    if not isinstance(meta, dict):
        return 0

    def _extract(m) -> int:
        max_seq = getattr(m, "max_seq_len", None)
        if (
            isinstance(max_seq, int)
            and max_seq > 0
            and getattr(m, "num_actual_tokens", None) == rows
            and getattr(m, "compress_ratio", None) is not None
            and getattr(m, "block_table", None) is not None
            and m.block_table.shape[0] == reqs
        ):
            return min(max_seq, capacity)
        return 0

    if _IDX_META_KEY is not None:
        m = meta.get(_IDX_META_KEY)
        if m is not None:
            v = _extract(m)
            if v:
                return v
    for k, m in meta.items():
        v = _extract(m)
        if v:
            _IDX_META_KEY = k
            return v
    return 0


def _bf16_pages(cache, scale, block_table, tokens):
    """Each request's first `tokens` positions as a contiguous bf16 cache
    [reqs * pages, block, Hkv, 256] and its block table [reqs, pages]. fp8:
    vLLM's fp8 QSA cache has unit scales (its layer refuses others), so
    e4m3 -> bf16 is an exact cast; scaled fp8 / int8_per_token_head: scaled
    in fp32; k8v4 uint8 V cache: unpacks group-64 uint4 nibbles with fp16
    (scale, zero) metadata."""
    npages = -(-tokens // cache.shape[1])
    pages = block_table[:, :npages].reshape(-1).long()
    x = cache[pages]
    if cache.dtype == torch.uint8 and scale is not None and scale.ndim == 5:
        lo = (x & 0x0F).to(torch.float16)
        hi = ((x >> 4) & 0x0F).to(torch.float16)
        q = torch.stack((lo, hi), dim=-1).reshape(*x.shape[:3], 4, 64)
        sm = scale[pages]
        x = (q * sm[..., 0:1] + sm[..., 1:2]).reshape(*x.shape[:3], 256).to(torch.bfloat16)
    elif scale is not None:
        if scale.ndim == 3:
            s = scale[pages][..., None]
        elif scale.ndim == 1 and scale.numel() > 1:
            s = scale.view(1, 1, -1, 1)
        else:
            s = scale
        x = (x.float() * s).to(torch.bfloat16)
    else:
        x = x.to(torch.bfloat16)
    table = torch.arange(pages.numel(), device=cache.device, dtype=torch.int32)
    return x, table.view(block_table.shape[0], npages)


_HC_MIN_ROWS = 512
# Rows from which combine_and_mix runs hc_prefill_mix (STRIX_HC_PF_MIN_ROWS:
# bench/kernels/hc_mix.py times the rows below 512 against the chain).
_HC_PF_MIN_ROWS = int(os.environ.get("STRIX_HC_PF_MIN_ROWS", "") or _HC_MIN_ROWS)
# hc_prefill_mix is opt-in (STRIX_ENABLE=hc_prefill_mix, or
# STRIX_ENABLE=hc_prefill_mix_all to also cover Flash-Next's low rank 320 and
# final mixers) because the chain with hc_combine_norm_inj_bf16 + N=low down
# GEMM + hc_up_gate_mix_bf16 is faster across prefill row counts.
_HC_PF_ALL = "hc_prefill_mix_all" in _env_names("STRIX_ENABLE")
# hc_prefill_mix's op, set by _register_hc_dec_mix when opted in.
_HC_PF_OP = None
# hc_combine_norm's HIP ops, set by _register_hc_combine_norm when on.
_HC_CN_HIP_OP = None
_HC_CN_INJ_OP = None


_IDX_MIN_ROWS = 128
# register() ran: each hook below replaces a module global or a class method, so
# a second pass would nest the wrappers around their own predecessors.
_registered = False


def register() -> None:
    global _registered
    if _registered:
        return
    _registered = True
    _register_qsa_rows()
    _register_qsa_indexer()
    _register_qsa_expand_indices()
    _register_qsa_prepare()
    _register_qsa_gate_mul()
    _register_hc_up_gate_mix()
    _register_hc_combine_norm()
    _register_hc_dec_mix()


# Rows hc_dec_mix takes (its kernels are templated on 1-8).
_HC_DEC_MAX_ROWS = 8
_HC_LIN_METHOD = None


def _hc_dec_weights(residual, w_down, w_up, hc_count, lowrank):
    """dense_w8's int8 copies of the two HC weights when hc_dec_mix takes
    this call, else None."""
    from strix_vllm import dense_w8

    n = residual.shape[0]
    if not (
        1 <= n <= _HC_DEC_MAX_ROWS
        and hc_count == 4
        and residual.dtype == torch.bfloat16
        and residual.stride(1) == 1
        and residual.stride(0) % 8 == 0
        and residual.data_ptr() % 16 == 0
    ):
        return None
    wd8, wu8 = dense_w8.lookup(w_down), dense_w8.lookup(w_up)
    # Wu per channel when the low rank is not a multiple of 128 (Flash-Next).
    if wd8 is None or wu8 is None or wd8[2] != 128 or wu8[2] not in (0, 128):
        return None
    return wd8, wu8


def _hc_cam_chain(residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low):
    """combine_and_mix as the traced model runs it."""
    from vllm.models.qwen4_exp.amd.ops import hc as hc_ops

    n = residual.shape[0]
    if (
        _HC_CN_INJ_OP is not None
        and n >= _HC_MIN_ROWS
        and hc == 4
        and w_down.dim() == 2
        and w_down.dtype == torch.bfloat16
        and w_down.shape[0] >= low + hc
        and w_down.shape[1] == residual.shape[1]
        and w_down.stride(1) == 1
        and w_down.stride(0) % 8 == 0
        and _hc_combine_norm_hip_ok(residual, block_output, injection, norm_w, hc)
    ):
        w_inj = w_down[low : low + hc]
        if w_inj.data_ptr() % 16 == 0:
            out = residual.new_empty(residual.shape)
            xn = residual.new_empty(residual.shape)
            # Match _hc_cam_fake's (w_down.shape[0], 1) stride for torch.compile
            # piecewise subgraphs (only the 4 injection columns are written).
            next_inj = residual.new_empty((n, w_down.shape[0]))[:, low : low + hc]
            _HC_CN_INJ_OP(
                out,
                xn,
                next_inj,
                residual,
                block_output,
                injection,
                norm_w,
                w_inj,
                float(eps),
                hc,
            )
            low_down = torch.mm(xn, w_down[:low].t())
            lowrank = hc_ops.hc_silu(low_down, hc)
            y = _hc_up_gate_mix(xn, lowrank, w_up, hc, _hc_unfused)
            return out, y, next_inj

    out, xn = torch.ops.vllm.strix_hc_combine_norm(
        residual, block_output, injection, norm_w, eps, hc
    )
    # The down linear as its UnquantizedLinearMethod (with dense_w8's hook)
    # runs it; the method reads only the weight and its int8 copy.
    global _HC_LIN_METHOD
    if _HC_LIN_METHOD is None:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        _HC_LIN_METHOD = UnquantizedLinearMethod()
    from strix_vllm import dense_w8

    lin = types.SimpleNamespace(weight=w_down, _strix_w8=dense_w8.lookup(w_down))
    down = _HC_LIN_METHOD.apply(lin, xn)
    lowrank = hc_ops.hc_silu(down[:, :low], hc)
    y = _hc_up_gate_mix(xn, lowrank, w_up, hc, _hc_unfused)
    return out, y, down[:, low : low + hc]


def _hc_cam(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc: int,
    low: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w8 = _hc_dec_weights(residual, w_down, w_up, hc, low)
    if w8 is None and _hc_pf_ok(residual, block_output, injection, norm_w, w_down, w_up, hc, low):
        return _hc_prefill_mix(
            residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low
        )
    if w8 is None:
        return _hc_cam_chain(
            residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low
        )
    (wd_q, wd_s, _, _), (wu_q, wu_s, _, _) = w8
    n, d = residual.shape
    nd = w_down.shape[0]
    out = torch.empty_like(residual)
    xn = torch.empty_like(residual)
    down = residual.new_empty((n, nd))
    y = residual.new_empty((n, d // hc))
    part = torch.empty((hc, n, nd), dtype=torch.float32, device=residual.device)
    torch.ops.strix.hc_dec_mix(
        out, xn, down, y, part, residual, block_output.contiguous(), injection,
        norm_w, wd_q, wd_s, wu_q, wu_s, float(eps),
    )
    return out, y, down[:, low : low + hc]


def _hc_pf_ok(residual, block_output, injection, norm_w, w_down, w_up, hc, low) -> bool:
    """Whether strix::hc_prefill_mix_bf16 takes this call (its checks)."""
    if _HC_PF_OP is None:
        return False
    n, d = residual.shape
    return (
        n >= _HC_PF_MIN_ROWS
        and hc == 4
        and low in (256, 320)
        and (_HC_PF_ALL or (low == 256 and w_down.shape[0] >= low + hc))
        and residual.dtype == block_output.dtype == torch.bfloat16
        and w_down.dtype == w_up.dtype == norm_w.dtype == injection.dtype == torch.bfloat16
        and d % (4 * 256) == 0
        # A final mixer's down has the low-rank rows only.
        and (w_down.shape[0] == low or w_down.shape[0] >= low + hc)
        and w_down.shape[0] % 4 == 0
        and w_down.shape[1] == d
        and tuple(w_up.shape) == (d, low)
        and norm_w.numel() == d
        and norm_w.is_contiguous()
        and norm_w.data_ptr() % 16 == 0
        and block_output.shape == (n, d // hc)
        and injection.shape[0] == n
        and injection.shape[1] >= hc
        and injection.stride(1) == 1
        and all(
            t.stride(1) == 1 and t.stride(0) % 8 == 0 and t.data_ptr() % 16 == 0
            for t in (residual, w_down, w_up)
        )
    )


def _hc_prefill_mix(residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low):
    n, d = residual.shape
    if not (
        block_output.stride(1) == 1
        and block_output.stride(0) % 8 == 0
        and block_output.data_ptr() % 16 == 0
    ):
        block_output = block_output.contiguous()
    out = torch.empty_like(residual)
    y = residual.new_empty((n, d // hc))
    down = residual.new_empty((n, w_down.shape[0]))
    lowrank = residual.new_empty((n, low))
    inj = hc if w_down.shape[0] != low else 0
    part = torch.empty((hc, n, low + inj), dtype=torch.float32, device=residual.device)
    rrms = torch.empty((n, hc), dtype=torch.float32, device=residual.device)
    _HC_PF_OP(
        out, y, down, lowrank, part, rrms, residual, block_output, injection, norm_w,
        w_down, w_up, float(eps),
    )
    return out, y, down[:, low : low + hc]


def _hc_cam_fake(residual, block_output, injection, norm_w, w_down, w_up, eps, hc, low):
    n, d = residual.shape
    down = residual.new_empty((n, w_down.shape[0]))
    return (
        residual.new_empty(residual.shape),
        residual.new_empty((n, d // hc)),
        down[:, low : low + hc],
    )


def _hc_down(mod):
    """A GatedResidual's down linear: low-rank and injection rows, or a final
    mixer's (use_combine=False) low-rank rows alone."""
    if mod.use_combine:
        return getattr(mod, "input_mix_weight_down_block_inject", None)
    return getattr(mod, "input_mix_weight_down", None)


def _hc_dec_module_ok(mod) -> bool:
    """A GatedResidual hc_dec_mix can take: per-stream norm, plain bf16
    linears, shapes inside the kernel's checks."""
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )

    down = _hc_down(mod)
    up = getattr(mod, "input_mix_weight_up", None)
    down_type = MergedColumnParallelLinear if mod.use_combine else ReplicatedLinear
    if not (
        getattr(mod.config, "hc_per_branch_norm", False)
        and isinstance(down, down_type)
        and isinstance(up, ReplicatedLinear)
        and isinstance(down.quant_method, UnquantizedLinearMethod)
        and isinstance(up.quant_method, UnquantizedLinearMethod)
        and down.bias is None
        and up.bias is None
    ):
        return False
    hc, low = mod.hc_count, mod.hc_lowrank
    c = mod.hidden_size
    rows = down.weight.shape[0]
    return (
        hc == 4
        and c % 512 == 0
        and c <= 4096
        and low % 16 == 0
        and 0 < low <= 512
        and rows % 16 == 0
        and rows <= 544
        and (rows >= low + hc if mod.use_combine else rows == low)
        and tuple(up.weight.shape) == (hc * c, low)
        and mod.hc_norm.weight.numel() == hc * c
    )


def _register_hc_dec_mix() -> None:
    if disabled("hc_dec_mix") or disabled("hc_combine_norm") or disabled("hc_up_gate_mix"):
        return
    try:
        torch.ops.strix.hc_dec_mix  # noqa: B018
        from vllm.models.qwen4_exp.amd import hyperconnection as hcm
    except (AttributeError, ImportError, RuntimeError):
        return
    gated = getattr(hcm, "GatedResidual", None)
    if gated is None or not hasattr(torch.ops.vllm, "strix_hc_combine_norm"):
        return
    global _HC_PF_OP
    enable = _env_names("STRIX_ENABLE")
    if (
        ("hc_prefill_mix" in enable or "hc_prefill_mix_all" in enable or _HC_PF_ALL)
        and not disabled("hc_prefill_mix")
        and hasattr(torch.ops.strix, "hc_prefill_mix_bf16")
    ):
        _HC_PF_OP = torch.ops.strix.hc_prefill_mix_bf16
    else:
        _HC_PF_OP = None
    if not hasattr(torch.ops.vllm, "strix_hc_combine_and_mix"):
        from vllm.utils.torch_utils import direct_register_custom_op

        direct_register_custom_op(
            op_name="strix_hc_combine_and_mix", op_func=_hc_cam, fake_impl=_hc_cam_fake
        )
    orig = gated.combine_and_mix

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        ok = getattr(self, "_strix_hc_dec", None)
        if ok is None:
            ok = self._strix_hc_dec = _hc_dec_module_ok(self)
        if not ok or prev_block_output is None or prev_injection is None:
            return orig(self, hidden_states, prev_block_output, prev_injection)
        out, y, injection = torch.ops.vllm.strix_hc_combine_and_mix(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            _hc_down(self).weight,
            self.input_mix_weight_up.weight,
            self.config.rms_norm_eps,
            self.hc_count,
            self.hc_lowrank,
        )
        # A final mixer makes no injection (its down has no injection rows).
        return out, y, injection if self.use_combine else None

    gated.combine_and_mix = combine_and_mix


def _hc_combine_norm_hip_ok(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    hc_count: int,
) -> bool:
    """Whether strix::hc_combine_norm_bf16 takes this call (its checks)."""
    if _HC_CN_HIP_OP is None:
        return False
    if residual.dim() != 2 or not (1 <= hc_count <= 8):
        return False
    n, dim = residual.shape
    if dim <= 0 or dim % hc_count != 0:
        return False
    hc_dim = dim // hc_count
    return (
        8 <= hc_dim <= 8192
        and hc_dim % 8 == 0
        and residual.dtype == torch.bfloat16
        and block_output.dtype == torch.bfloat16
        and injection_logits.dtype == torch.bfloat16
        and norm_weight.dtype == torch.bfloat16
        and block_output.dim() == 2
        and block_output.shape == (n, hc_dim)
        and injection_logits.dim() == 2
        and injection_logits.shape == (n, hc_count)
        and residual.stride(1) == 1
        and block_output.stride(1) == 1
        and injection_logits.stride(1) == 1
        and residual.stride(0) % 8 == 0
        and block_output.stride(0) % 8 == 0
        and residual.data_ptr() % 16 == 0
        and block_output.data_ptr() % 16 == 0
        and norm_weight.is_contiguous()
        and norm_weight.numel() in (hc_dim, dim)
        and norm_weight.data_ptr() % 16 == 0
    )


def _register_hc_combine_norm() -> None:
    """hc_combine_norm (residual + gated block output, then the per-stream
    RMSNorm) with one workgroup per row from _HC_MIN_ROWS rows on
    strix::hc_combine_norm_bf16 (falling back to vLLM's hc._hc_combine_norm
    off-geometry or with STRIX_DISABLE=hc_combine_norm_hip); decode keeps
    vLLM's per-stream grid. GatedResidual calls its module's `hc_combine_norm`."""
    if disabled("hc_combine_norm"):
        return
    try:
        from vllm.models.qwen4_exp.amd import hyperconnection as hcm
        from vllm.models.qwen4_exp.amd.ops import hc
    except ImportError:
        return
    orig = getattr(hcm, "hc_combine_norm", None)
    if orig is None:
        return
    global _HC_CN_HIP_OP, _HC_CN_INJ_OP
    if not disabled("hc_combine_norm_hip") and hasattr(torch.ops.strix, "hc_combine_norm_bf16"):
        _HC_CN_HIP_OP = torch.ops.strix.hc_combine_norm_bf16
    else:
        _HC_CN_HIP_OP = None
    if (
        _HC_CN_HIP_OP is not None
        and not disabled("hc_combine_norm_inj")
        and hasattr(torch.ops.strix, "hc_combine_norm_inj_bf16")
    ):
        _HC_CN_INJ_OP = torch.ops.strix.hc_combine_norm_inj_bf16
    else:
        _HC_CN_INJ_OP = None
    if hasattr(torch.ops.vllm, "strix_hc_combine_norm"):
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    def op(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        hc_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _hc_combine_norm_hip_ok(
            residual, block_output, injection_logits, norm_weight, hc_count
        ):
            out = residual.new_empty(residual.shape)
            y = residual.new_empty(residual.shape)
            _HC_CN_HIP_OP(
                out,
                y,
                residual,
                block_output,
                injection_logits,
                norm_weight,
                float(eps),
                hc_count,
            )
            return out, y
        return orig(
            residual, block_output, injection_logits, norm_weight, eps, hc_count
        )

    def op_fake(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection_logits: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        hc_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return residual.new_empty(residual.shape), residual.new_empty(residual.shape)

    direct_register_custom_op(
        op_name="strix_hc_combine_norm", op_func=op, fake_impl=op_fake
    )

    def hc_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count):
        return torch.ops.vllm.strix_hc_combine_norm(
            residual, block_output, injection_logits, norm_weight, eps, hc_count
        )

    hcm.hc_combine_norm = hc_combine_norm


def _register_qsa_indexer() -> None:
    if disabled("qsa_indexer"):
        return
    try:
        from vllm.models.qwen4_exp.amd.ops import qsa as ops
    except ImportError:
        return
    orig = ops.qsa_mqa_paged

    def qsa_mqa_paged(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        compress_ratio,
        num_columns=None,
        score_scale=None,
        **kwargs,
    ):
        columns = (
            page_table.shape[1] * k_cache.shape[1] if num_columns is None else num_columns
        )
        if not (
            q.shape[0] >= _IDX_MIN_ROWS
            and columns > 0
            and page_table.dim() == 2
            and page_table.shape[0] == 1
            and q.dtype == k_cache.dtype == torch.bfloat16
            and q.dim() == 3
            and q.shape[1] == 4
            and q.shape[2] == 128
            and q.stride(2) == 1
            and q.stride(0) % 8 == 0
            and q.stride(1) % 8 == 0
            and k_cache.dim() == 4
            and k_cache.shape[2] == 1
            and k_cache.stride(3) == 1
            and query_positions.dtype == torch.int64
            and sequence_lengths.dtype == torch.int32
            and compress_ratio > 0
        ):
            return orig(
                q,
                k_cache,
                page_table,
                token_to_req,
                query_positions,
                sequence_lengths,
                compress_ratio,
                num_columns,
                score_scale,
                **kwargs,
            )
        divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
        logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
        visible = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
        torch.ops.strix.qsa_indexer_bf16(
            logits,
            visible,
            q,
            k_cache,
            page_table[0],
            query_positions.contiguous(),
            sequence_lengths,
            compress_ratio,
            float(divisor),
        )
        return logits, visible

    ops.qsa_mqa_paged = qsa_mqa_paged


def _register_qsa_expand_indices() -> None:
    if disabled("qsa_expand_indices") or not hasattr(
        torch.ops.strix, "qsa_expand_indices"
    ):
        return
    try:
        from vllm.models.qwen4_exp.amd.ops import qsa as ops
    except ImportError:
        return
    orig = getattr(ops, "expand_qsa_block_indices_cuda", None)
    if orig is None:
        return
    hip_op = torch.ops.strix.qsa_expand_indices

    def expand_qsa_block_indices_cuda(
        block_indices: torch.Tensor,
        query_positions: torch.Tensor,
        sequence_lengths: torch.Tensor,
        token_to_req: torch.Tensor,
        compress_ratio: int,
        token_topk: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            block_indices.is_cuda
            and compress_ratio >= 1
            and token_topk >= 0
            and token_topk % compress_ratio == 0
        ):
            block_topk = token_topk // compress_ratio
            output_width = token_topk + compress_ratio - 1
            rows = block_indices.shape[0] if block_indices.ndim == 2 else -1
            dev = block_indices.device
            if (
                block_indices.ndim == 2
                and block_indices.dtype == torch.int32
                and block_indices.shape == (query_positions.numel(), block_topk)
                and query_positions.ndim == 1
                and query_positions.stride(0) == 1
                and query_positions.dtype in (torch.int64, torch.int32)
                and token_to_req.shape == query_positions.shape
                and token_to_req.stride(0) == 1
                and token_to_req.dtype in (torch.int32, torch.int64)
                and sequence_lengths.ndim == 1
                and sequence_lengths.shape[0] > 0
                and sequence_lengths.stride(0) == 1
                and sequence_lengths.dtype in (torch.int32, torch.int64)
                and query_positions.device == dev
                and sequence_lengths.device == dev
                and token_to_req.device == dev
                and (
                    out is None
                    or (
                        out.is_cuda
                        and out.device == dev
                        and out.dtype == torch.int32
                        and out.shape == (rows, output_width)
                        and out.stride(1) == 1
                    )
                )
            ):
                if out is None:
                    out = torch.empty(
                        (rows, output_width), dtype=torch.int32, device=dev
                    )
                if rows and output_width:
                    hip_op(
                        out,
                        block_indices,
                        query_positions,
                        sequence_lengths,
                        token_to_req,
                        compress_ratio,
                        token_topk,
                    )
                return out
        return orig(
            block_indices,
            query_positions,
            sequence_lengths,
            token_to_req,
            compress_ratio,
            token_topk,
            out,
        )

    ops.expand_qsa_block_indices_cuda = expand_qsa_block_indices_cuda


def _qsa_prepare_hip_ok(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    q_out: torch.Tensor,
    state_cache: torch.Tensor,
    state_slots: torch.Tensor,
    state_block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_cache: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_work_metadata: torch.Tensor,
    compress_ratio: int,
    mrope_section: tuple[int, int, int] | None,
    rope_pos_offset: int | None,
    main_qkv: torch.Tensor,
    main_q_norm_weight: torch.Tensor,
    main_k_norm_weight: torch.Tensor,
    main_kv_cache: torch.Tensor,
    main_slot_mapping: torch.Tensor,
    main_gate_out: torch.Tensor | None,
) -> bool:
    if not q.is_cuda or compress_ratio < 1:
        return False
    if rope_pos_offset is not None and rope_pos_offset != 128:
        return False
    if mrope_section is not None and len(mrope_section) != 3:
        return False
    num_tokens = q.shape[0]
    if main_kv_cache.ndim != 4 or main_kv_cache.stride(3) != 1:
        return False
    if main_kv_cache.shape[3] % 2 != 0:
        return False
    main_is_i8 = main_kv_cache.dtype == torch.int8
    main_is_k8v4 = main_kv_cache.dtype == torch.uint8
    if main_is_i8:
        main_d = main_kv_cache.shape[3] // 2 - 4
    elif main_is_k8v4:
        main_d = {104: 64, 204: 128, 404: 256, 804: 512}.get(main_kv_cache.shape[3], -1)
    else:
        main_d = main_kv_cache.shape[3] // 2
    if main_d not in (64, 128, 256, 512):
        return False
    main_hk = main_kv_cache.shape[2]
    if main_qkv.ndim != 2 or not main_qkv.is_contiguous():
        return False
    if main_qkv.shape[0] != num_tokens or main_qkv.shape[1] % (2 * main_d) != 0:
        return False
    main_hq = main_qkv.shape[1] // (2 * main_d) - main_hk
    if main_hq <= 0:
        return False
    cache_dtypes = (torch.bfloat16, *_FP8)
    main_cache_dtypes = (*cache_dtypes, torch.int8, torch.uint8)
    int_dtypes = (torch.int64, torch.int32)
    if not (
        q.dtype == k.dtype == state_cache.dtype == main_qkv.dtype == torch.bfloat16
        and q_norm_weight.dtype == k_norm_weight.dtype == torch.bfloat16
        and main_q_norm_weight.dtype == main_k_norm_weight.dtype == torch.bfloat16
        and cos_sin_cache.dtype in (torch.float32, torch.bfloat16)
        and q_out.dtype in cache_dtypes
        and compressed_cache.dtype in cache_dtypes
        and main_kv_cache.dtype in main_cache_dtypes
        and positions.dtype in int_dtypes
        and state_slots.dtype in int_dtypes
        and compressed_slots.dtype in int_dtypes
        and main_slot_mapping.dtype in int_dtypes
        and logical_positions.dtype in int_dtypes
        and query_start_loc.dtype in int_dtypes
        and state_block_table.dtype == torch.int32
        and k_work_metadata.dtype == torch.int32
    ):
        return False
    if not (
        q_out.ndim == 3
        and q_out.shape[0] == num_tokens
        and q_out.shape[2] == 128
        and q_out.stride(2) == 1
        and q.ndim == 2
        and q.shape == (num_tokens, q_out.shape[1] * 128)
        and q.stride(1) == 1
        and k.ndim == 2
        and k.shape == (num_tokens, 128)
        and k.stride(1) == 1
        and cos_sin_cache.is_contiguous()
        and cos_sin_cache.shape[-1] == 64
        and q_norm_weight.is_contiguous()
        and q_norm_weight.numel() == 128
        and k_norm_weight.is_contiguous()
        and k_norm_weight.numel() == 128
        and main_q_norm_weight.is_contiguous()
        and main_q_norm_weight.numel() == main_d
        and main_k_norm_weight.is_contiguous()
        and main_k_norm_weight.numel() == main_d
        and state_cache.ndim == 4
        and state_cache.stride(3) == 1
        and state_cache.shape[3] >= (140 if rope_pos_offset is not None else 128)
        and compressed_cache.ndim == 4
        and compressed_cache.shape[3] == 128
        and compressed_cache.stride(3) == 1
        and state_block_table.ndim == 2
        and k_work_metadata.ndim == 2
        and k_work_metadata.shape[1] == 2
        and k_work_metadata.is_contiguous()
        and state_slots.ndim == 1
        and state_slots.stride(0) == 1
        and state_slots.shape[0] >= num_tokens
        and compressed_slots.ndim == 1
        and compressed_slots.stride(0) == 1
        and compressed_slots.shape[0] >= num_tokens
        and main_slot_mapping.ndim == 1
        and main_slot_mapping.stride(0) == 1
        and main_slot_mapping.shape[0] == num_tokens
        and logical_positions.ndim == 1
        and logical_positions.stride(0) == 1
        and logical_positions.shape[0] >= num_tokens
        and query_start_loc.ndim == 1
        and query_start_loc.stride(0) == 1
    ):
        return False
    if positions.ndim == 2:
        if positions.shape != (3, num_tokens) or not bool(mrope_section):
            return False
    elif positions.ndim != 1 or positions.shape != (num_tokens,):
        return False
    main_vec = main_d // 32
    main_packed_pth = main_is_i8 or main_is_k8v4
    main_bf16_align = min(16, main_vec * 2)
    main_cache_align = (
        4
        if main_packed_pth
        else min(16, main_vec * (2 if main_kv_cache.dtype == torch.bfloat16 else 1))
    )
    main_stride_align = 4 if main_packed_pth else main_vec
    q_out_align = 8 if q_out.dtype == torch.bfloat16 else 4
    comp_align = 8 if compressed_cache.dtype == torch.bfloat16 else 4
    if not (
        q.stride(0) % 4 == 0
        and q.data_ptr() % 8 == 0
        and k.stride(0) % 4 == 0
        and k.data_ptr() % 8 == 0
        and q_out.stride(0) % 4 == 0
        and q_out.stride(1) % 4 == 0
        and q_out.data_ptr() % q_out_align == 0
        and state_cache.stride(0) % 4 == 0
        and state_cache.stride(1) % 4 == 0
        and state_cache.data_ptr() % 8 == 0
        and compressed_cache.stride(0) % 4 == 0
        and compressed_cache.stride(1) % 4 == 0
        and compressed_cache.data_ptr() % comp_align == 0
        and q_norm_weight.data_ptr() % 8 == 0
        and k_norm_weight.data_ptr() % 8 == 0
        and main_qkv.data_ptr() % main_bf16_align == 0
        and main_q_norm_weight.data_ptr() % main_bf16_align == 0
        and main_k_norm_weight.data_ptr() % main_bf16_align == 0
        and main_kv_cache.stride(0) % main_stride_align == 0
        and main_kv_cache.stride(1) % main_stride_align == 0
        and main_kv_cache.stride(2) % main_stride_align == 0
        and main_kv_cache.data_ptr() % main_cache_align == 0
    ):
        return False
    if main_gate_out is not None and not (
        main_gate_out.dtype == torch.bfloat16
        and main_gate_out.shape == (num_tokens, main_hq, main_d)
        and main_gate_out.is_contiguous()
        and main_gate_out.data_ptr() % main_bf16_align == 0
    ):
        return False
    return True


def _register_qsa_prepare() -> None:
    if disabled("qsa_prepare") or not hasattr(torch.ops.strix, "qsa_prepare_bf16"):
        return
    try:
        from vllm.models.qwen4_exp.amd.ops import qsa_prepare as qp_mod
    except ImportError:
        return
    orig = getattr(qp_mod, "qsa_prepare", None)
    if orig is None:
        return
    try:
        from vllm.models.qwen4_exp.amd import qsa_indexer as qi_mod
    except ImportError:
        qi_mod = None
    hip_op = torch.ops.strix.qsa_prepare_bf16

    def qsa_prepare(
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        eps: float,
        q_out: torch.Tensor,
        state_cache: torch.Tensor,
        state_slots: torch.Tensor,
        state_block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        logical_positions: torch.Tensor,
        compressed_cache: torch.Tensor,
        compressed_slots: torch.Tensor,
        k_work_metadata: torch.Tensor,
        *,
        compress_ratio: int,
        mrope_section: tuple[int, int, int] | None,
        rope_pos_offset: int | None,
        main_qkv: torch.Tensor,
        main_q_norm_weight: torch.Tensor,
        main_k_norm_weight: torch.Tensor,
        main_eps: float,
        main_kv_cache: torch.Tensor,
        main_slot_mapping: torch.Tensor,
        main_k_scale: float,
        main_v_scale: float,
        main_gate_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not _qsa_prepare_hip_ok(
            q,
            k,
            positions,
            cos_sin_cache,
            q_norm_weight,
            k_norm_weight,
            q_out,
            state_cache,
            state_slots,
            state_block_table,
            query_start_loc,
            logical_positions,
            compressed_cache,
            compressed_slots,
            k_work_metadata,
            compress_ratio,
            mrope_section,
            rope_pos_offset,
            main_qkv,
            main_q_norm_weight,
            main_k_norm_weight,
            main_kv_cache,
            main_slot_mapping,
            main_gate_out,
        ):
            return orig(
                q,
                k,
                positions,
                cos_sin_cache,
                q_norm_weight,
                k_norm_weight,
                eps,
                q_out,
                state_cache,
                state_slots,
                state_block_table,
                query_start_loc,
                logical_positions,
                compressed_cache,
                compressed_slots,
                k_work_metadata,
                compress_ratio=compress_ratio,
                mrope_section=mrope_section,
                rope_pos_offset=rope_pos_offset,
                main_qkv=main_qkv,
                main_q_norm_weight=main_q_norm_weight,
                main_k_norm_weight=main_k_norm_weight,
                main_eps=main_eps,
                main_kv_cache=main_kv_cache,
                main_slot_mapping=main_slot_mapping,
                main_k_scale=main_k_scale,
                main_v_scale=main_v_scale,
                main_gate_out=main_gate_out,
            )
        num_tokens = q.shape[0]
        if main_kv_cache.dtype == torch.int8:
            main_head_dim = main_kv_cache.shape[-1] // 2 - 4
        elif main_kv_cache.dtype == torch.uint8:
            main_head_dim = {104: 64, 204: 128, 404: 256, 804: 512}[main_kv_cache.shape[-1]]
        else:
            main_head_dim = main_kv_cache.shape[-1] // 2
        num_main_kv_heads = main_kv_cache.shape[2]
        num_main_q_heads = main_qkv.shape[1] // (2 * main_head_dim) - num_main_kv_heads
        main_q_out = main_qkv.new_empty(num_tokens, num_main_q_heads, main_head_dim)
        if main_gate_out is None:
            main_gate_out = torch.empty_like(main_q_out)
        if num_tokens == 0:
            return main_q_out, main_gate_out
        section = mrope_section if mrope_section is not None else (0, 0, 0)
        hip_op(
            q_out,
            state_cache,
            compressed_cache,
            main_q_out,
            main_gate_out,
            main_kv_cache,
            q,
            k,
            positions,
            cos_sin_cache,
            q_norm_weight,
            k_norm_weight,
            state_slots,
            state_block_table,
            query_start_loc,
            logical_positions,
            compressed_slots,
            k_work_metadata,
            main_qkv,
            main_q_norm_weight,
            main_k_norm_weight,
            main_slot_mapping,
            float(eps),
            float(main_eps),
            float(main_k_scale),
            float(main_v_scale),
            int(compress_ratio),
            int(section[1]),
            int(section[2]),
            bool(mrope_section),
            rope_pos_offset is not None,
        )
        return main_q_out, main_gate_out

    qp_mod.qsa_prepare = qsa_prepare
    if qi_mod is not None and hasattr(qi_mod, "qsa_prepare"):
        qi_mod.qsa_prepare = qsa_prepare


def _register_qsa_gate_mul() -> None:
    """Replace Qwen4ExpQSAAttention's post-attention `out * torch.sigmoid(gate)`
    with strix::fused_sigmoid_gate_mul_bf16 (one kernel, no sigmoid temp)."""
    if disabled("qsa_gate_mul") or not hasattr(
        torch.ops.strix, "fused_sigmoid_gate_mul_bf16"
    ):
        return
    try:
        from vllm.models.qwen4_exp.amd import model as _q4_model  # noqa: F401
        from vllm.models.qwen4_exp.amd import qsa as qsa_mod
        from vllm.utils.torch_utils import direct_register_custom_op
    except ImportError:
        return
    cls = getattr(qsa_mod, "Qwen4ExpQSAAttention", None)
    if cls is None or getattr(cls.forward, "_strix_gate_mul", False):
        return
    if not hasattr(cls, "_run_qsa"):
        return
    hip_op = torch.ops.strix.fused_sigmoid_gate_mul_bf16
    if not hasattr(torch.ops.vllm, "strix_qsa_sigmoid_gate_mul"):

        def _qsa_gate_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            if (
                x.is_cuda
                and x.dtype == torch.bfloat16
                and gate.dtype == torch.bfloat16
                and x.dim() == 2
                and x.shape == gate.shape
                and x.device == gate.device
                and x.is_contiguous()
                and gate.is_contiguous()
            ):
                out = torch.empty_like(x)
                if x.numel() > 0:
                    hip_op(out, x, gate)
                return out
            return x * torch.sigmoid(gate)

        def _qsa_gate_mul_fake(
            x: torch.Tensor, gate: torch.Tensor
        ) -> torch.Tensor:
            return torch.empty_like(x)

        direct_register_custom_op(
            op_name="strix_qsa_sigmoid_gate_mul",
            op_func=_qsa_gate_mul,
            fake_impl=_qsa_gate_mul_fake,
        )
    if not hasattr(torch.ops.vllm, "strix_qsa_sigmoid_gate_mul_h128"):

        def _qsa_gate_mul_h128(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            if (
                x.is_cuda
                and x.dtype == torch.bfloat16
                and gate.dtype == torch.bfloat16
                and x.dim() == 2
                and x.shape == gate.shape
                and x.device == gate.device
                and x.is_contiguous()
                and gate.is_contiguous()
                and x.shape[1] % 128 == 0
            ):
                out = torch.empty_like(x)
                if x.numel() > 0:
                    hip_op(out, x, gate, True)
                return out
            y = x * torch.sigmoid(gate)
            if y.is_cuda and y.dtype == torch.bfloat16 and y.shape[-1] % 128 == 0:
                yc = y.reshape(-1, y.shape[-1]).contiguous()
                out = torch.empty_like(yc)
                if yc.numel() > 0:
                    torch.ops.strix.hadamard128(yc, out)
                return out.reshape_as(y)
            from strix_vllm import npu as _npu

            return _npu.rotate_bf16(y.reshape(-1, y.shape[-1]), 1).reshape_as(y)

        def _qsa_gate_mul_h128_fake(
            x: torch.Tensor, gate: torch.Tensor
        ) -> torch.Tensor:
            return torch.empty_like(x)

        direct_register_custom_op(
            op_name="strix_qsa_sigmoid_gate_mul_h128",
            op_func=_qsa_gate_mul_h128,
            fake_impl=_qsa_gate_mul_h128_fake,
        )

    def _can_fuse_oproj_h128(o_proj) -> bool:
        return (
            getattr(o_proj, "_strix_hadamard128", False)
            and getattr(o_proj, "tp_size", 1) == 1
            and getattr(o_proj, "bias", None) is None
            and hasattr(getattr(o_proj, "quant_method", None), "apply_prerotated")
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        if self.use_fused_qsa_prepare:
            # Norm/RoPE/gate and the K/V cache write happen inside the op.
            attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
            gate = torch.empty_like(attn_output)
            self._run_qsa(
                hidden_states,
                positions,
                None,
                None,
                None,
                attn_output,
                qkv=qkv,
                gate=gate,
            )
            o_proj = self.o_proj
            if _can_fuse_oproj_h128(o_proj):
                flat_output = torch.ops.vllm.strix_qsa_sigmoid_gate_mul_h128(
                    attn_output.view(num_tokens, -1),
                    gate.view(num_tokens, -1),
                )
                return o_proj.quant_method.apply_prerotated(o_proj, flat_output)
            flat_output = torch.ops.vllm.strix_qsa_sigmoid_gate_mul(
                attn_output.view(num_tokens, -1),
                gate.view(num_tokens, -1),
            )
            output, _ = o_proj(flat_output)
            return output

        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        query = q.view(num_tokens, self.num_heads, self.head_dim)
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        attn_output = torch.empty_like(query)
        self._run_qsa(hidden_states, positions, query, key, value, attn_output)
        flat_output = attn_output.view(num_tokens, -1)
        o_proj = self.o_proj
        if gate is not None:
            if _can_fuse_oproj_h128(o_proj):
                flat_output = torch.ops.vllm.strix_qsa_sigmoid_gate_mul_h128(
                    flat_output, gate
                )
                return o_proj.quant_method.apply_prerotated(o_proj, flat_output)
            flat_output = torch.ops.vllm.strix_qsa_sigmoid_gate_mul(
                flat_output, gate
            )
        output, _ = o_proj(flat_output)
        return output

    forward._strix_gate_mul = True
    cls.forward = forward


def _hc_up_gate_mix(x, lowrank, weight, hc_count, unfused):
    """hc_gate_mix(x, lowrank @ weight.T, hc_count) on the fastest path for
    the batch; `unfused(x, lowrank, weight, hc_count)` otherwise."""
    from strix_vllm import dense_w8
    from vllm.models.qwen4_exp.amd.ops import hc

    if x.shape[0] <= dense_w8.MAX_SKINNY_BATCH_SIZE:
        w8 = dense_w8.lookup(weight)
        if (
            w8 is not None
            and lowrank.is_contiguous()
            and dense_w8.skinny_ok(x.shape[0], w8[0])
        ):
            # Decode: the int8 copy dense_w8 made of input_mix_weight_up.
            w_q, w_s, group, cu = w8
            gate = torch.ops.strix.w8a16_skinny_gemm(w_q, lowrank, w_s, None, cu, group)
            return hc.hc_gate_mix(x, gate, hc_count)
    if not (
        hc_count == 4
        and x.shape[0] >= _HC_MIN_ROWS
        and x.dtype == lowrank.dtype == weight.dtype == torch.bfloat16
        and lowrank.shape[1] % 64 == 0
        and x.stride(1) == lowrank.stride(1) == weight.stride(1) == 1
        and lowrank.stride(0) % 8 == 0
        and weight.stride(0) % 8 == 0
    ):
        return unfused(x, lowrank, weight, hc_count)
    y = x.new_empty((x.shape[0], x.shape[1] // hc_count))
    torch.ops.strix.hc_up_gate_mix_bf16(y, x, lowrank, weight)
    return y


def _hc_unfused(x, lowrank, weight, hc_count):
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
    from vllm.models.qwen4_exp.amd.ops import hc

    gate = dispatch_unquantized_gemm()(None, lowrank, weight)
    return hc.hc_gate_mix(x, gate, hc_count)


def _register_hc_up_gate_mix() -> None:
    if disabled("hc_up_gate_mix"):
        return
    try:
        from vllm.models.qwen4_exp.amd import hyperconnection as hcm
        from vllm.models.qwen4_exp.amd.ops import hc
    except ImportError:
        return
    _install_hc_hook(hcm, hc)


def _install_hc_hook(hcm, hc) -> None:
    """Hook GatedResidual of the hyperconnection module `hcm` (ops module `hc`)."""
    orig_gate_mix = getattr(hcm, "hc_gate_mix", None)
    gated = getattr(hcm, "GatedResidual", None)
    if orig_gate_mix is None or gated is None:
        return

    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )
    from vllm.utils.torch_utils import direct_register_custom_op

    if not hasattr(torch.ops.vllm, "strix_hc_up_gate_mix"):

        def op(
            x: torch.Tensor, lowrank: torch.Tensor, weight: torch.Tensor, hc_count: int
        ) -> torch.Tensor:
            return _hc_up_gate_mix(x, lowrank, weight, hc_count, _hc_unfused)

        def op_fake(
            x: torch.Tensor, lowrank: torch.Tensor, weight: torch.Tensor, hc_count: int
        ) -> torch.Tensor:
            return x.new_empty((x.shape[0], x.shape[1] // hc_count))

        direct_register_custom_op(
            op_name="strix_hc_up_gate_mix", op_func=op, fake_impl=op_fake
        )

    class _UpWeight(ReplicatedLinear):
        """input_mix_weight_up whose forward hands its input and weight to
        hc_gate_mix instead of multiplying them."""

        def forward(self, x):
            return x, self.weight

    orig_init = gated.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        up = getattr(self, "input_mix_weight_up", None)
        if (
            type(up) is ReplicatedLinear
            and isinstance(up.quant_method, UnquantizedLinearMethod)
            and up.bias is None
            and not up.return_bias
        ):
            up.__class__ = _UpWeight

    def hc_gate_mix(x, gate, hc_count):
        if isinstance(gate, tuple):
            lowrank, weight = gate
            return torch.ops.vllm.strix_hc_up_gate_mix(x, lowrank, weight, hc_count)
        return orig_gate_mix(x, gate, hc_count)

    gated.__init__ = __init__
    hcm.hc_gate_mix = hc_gate_mix


def _union_batched(out, q, k_cache, v_cache, indices, block_table, token_to_req) -> bool:
    """A batched prefill chunk per request on bf16 caches: qsa_union_attn_bf16
    for each request of at least _UNION_REQ_ROWS rows, qsa_rows_attn_bf16 for
    each run of smaller ones. False (nothing written) unless every request's
    rows are contiguous and in block-table order, as vLLM lays them out."""
    if torch.cuda.is_current_stream_capturing():
        return False  # the counts below need a host sync
    rows, reqs = q.shape[0], block_table.shape[0]
    t2r = token_to_req[:rows].to(torch.int32)
    counts = torch.bincount(t2r.long(), minlength=reqs)
    order = (t2r[1:] < t2r[:-1]).any().view(1).long()
    info = torch.cat([counts, order]).tolist()  # one host sync
    if info[-1] or len(info) - 1 != reqs:
        return False
    rows_op = torch.ops.strix.qsa_rows_attn_bf16
    union_op = torch.ops.strix.qsa_union_attn_bf16
    start, run = 0, None
    for r, n in enumerate(info[:-1]):
        if n == 0:
            continue
        if n >= _UNION_REQ_ROWS:
            if run is not None:
                rows_op(out[run:start], q[run:start], k_cache, v_cache, indices[run:start],
                        block_table, t2r[run:start])
                run = None
            e = start + n
            union_op(out[start:e], q[start:e], k_cache, v_cache, indices[start:e],
                     block_table[r], 0, None, None)
        elif run is None:
            run = start
        start += n
    if run is not None:
        rows_op(out[run:start], q[run:start], k_cache, v_cache, indices[run:start],
                block_table, t2r[run:start])
    return True


def _register_qsa_rows() -> None:
    if disabled("qsa_rows"):
        return
    global _decode_ok, _decode_i8_ok, _decode_k8v4_ok
    _decode_ok = not disabled("qsa_decode") and hasattr(torch.ops.strix, "qsa_decode_fp8")
    _decode_i8_ok = (
        not disabled("qsa_decode")
        and not disabled("qsa_decode_i8")
        and hasattr(torch.ops.strix, "qsa_decode_i8")
    )
    _decode_k8v4_ok = (
        not disabled("qsa_decode")
        and not disabled("qsa_decode_k8v4")
        and hasattr(torch.ops.strix, "qsa_decode_k8v4")
    )
    try:
        from vllm.models.qwen4_exp.amd.ops import qsa as ops
    except ImportError:
        return
    orig = ops.qsa_sparse_paged_attention

    def qsa_sparse_paged_attention(
        q, k_cache, v_cache, logical_indices, block_table, token_to_req, out=None,
        k_scale=None, v_scale=None,
    ):
        k8v4 = k_cache.dtype == torch.int8 and v_cache.dtype == torch.uint8
        int8 = k_cache.dtype == torch.int8 and v_cache.dtype == torch.int8
        converted = k8v4 or int8 or k_cache.dtype in _FP8
        rows = q.shape[0]
        scales = {} if k_scale is None else {"k_scale": k_scale, "v_scale": v_scale}
        if (
            int8
            and k_cache.ndim == 4
            and v_cache.ndim == 4
            and k_cache.shape[3] > 256
            and v_cache.shape[3] > 256
        ):
            # vLLM's packed int8_per_token_head half-views carry 4 trailing
            # scale bytes (260 bytes for head_dim 256); trim to head_dim 256.
            k_cache = k_cache[..., :256]
            v_cache = v_cache[..., :256]
        if (
            k8v4
            and k_scale is not None
            and v_scale is not None
            and rows < _MIN_ROWS
            and _decode_k8v4_ok
            and _rows_shape_ok(q, k_cache, v_cache, logical_indices, block_table)
            and k_cache.shape[3] == 256
            and v_cache.shape[3] == 128
            and k_scale.dtype == torch.float32
            and k_scale.shape == k_cache.shape[:3]
            and v_scale.dtype == torch.float16
            and v_scale.shape == (*k_cache.shape[:3], 4, 2)
            and v_scale.stride(4) == 1
            and v_scale.stride(3) == 2
            and all(v_scale.stride(i) % 2 == 0 for i in range(3))
            and v_scale.data_ptr() % 4 == 0
            and all(x.stride(i) % 4 == 0 for x in (k_cache, v_cache) for i in range(3))
            and all(x.data_ptr() % 4 == 0 for x in (k_cache, v_cache))
            and q.stride(0) % 8 == 0
            and q.stride(1) % 8 == 0
            and q.data_ptr() % 16 == 0
            and (
                out is None
                or out.untyped_storage().data_ptr() != q.untyped_storage().data_ptr()
            )
        ):
            if out is None:
                out = torch.empty_like(q)
            torch.ops.strix.qsa_decode_k8v4(
                out, q, k_cache, v_cache, k_scale, v_scale, logical_indices, block_table,
                token_to_req.to(torch.int32) if block_table.shape[0] > 1 else None,
            )
            return out
        if (
            k_cache.dtype in _FP8
            and rows < _MIN_ROWS
            and _decode_ok
            and _rows_shape_ok(q, k_cache, v_cache, logical_indices, block_table)
            and k_cache.shape[2] == 2
            and all(x.stride(i) % 16 == 0 for x in (k_cache, v_cache) for i in range(3))
        ):
            # Decode / verify (and small prefill chunks): the WMMA kernel
            # reads the fp8 cache directly, the selection split over blocks.
            if out is None:
                out = torch.empty_like(q)
            torch.ops.strix.qsa_decode_fp8(
                out, q, k_cache, v_cache, logical_indices, block_table,
                token_to_req.to(torch.int32) if block_table.shape[0] > 1 else None,
            )
            return out
        if (
            int8
            and k_scale is not None
            and v_scale is not None
            and rows < _MIN_ROWS
            and _decode_i8_ok
            and _rows_shape_ok(q, k_cache, v_cache, logical_indices, block_table)
            and k_cache.shape[3] == 256
            and v_cache.shape[3] == 256
            and k_scale.dtype == v_scale.dtype == torch.float32
            and k_scale.shape == v_scale.shape == k_cache.shape[:3]
            and all(x.stride(i) % 4 == 0 for x in (k_cache, v_cache) for i in range(3))
            and all(x.data_ptr() % 4 == 0 for x in (k_cache, v_cache))
            and q.stride(0) % 8 == 0
            and q.stride(1) % 8 == 0
            and q.data_ptr() % 16 == 0
            and (
                out is None
                or out.untyped_storage().data_ptr() != q.untyped_storage().data_ptr()
            )
        ):
            # Decode / verify / small chunks on int8_per_token_head: fp16 WMMA
            # reading the packed int8 cache and per-(token, head) fp32 scales
            # directly, split across blocks.
            if out is None:
                out = torch.empty_like(q)
            torch.ops.strix.qsa_decode_i8(
                out, q, k_cache, v_cache, k_scale, v_scale, logical_indices, block_table,
                token_to_req.to(torch.int32) if block_table.shape[0] > 1 else None,
            )
            return out
        if (
            ((int8 or k8v4) and k_scale is None)
            or rows < (_MIN_ROWS if converted else _BF16_MIN_ROWS)
            or not _rows_shape_ok(q, k_cache, v_cache, logical_indices, block_table)
        ):
            return orig(
                q, k_cache, v_cache, logical_indices, block_table, token_to_req, out,
                **scales,
            )
        single = block_table.shape[0] == 1
        capacity = block_table.shape[1] * k_cache.shape[1]
        union_ok = single and rows >= _MIN_ROWS
        tokens = 0
        if converted or (union_ok and capacity > _UNION_MAX_TOKENS):
            # Prefer vLLM's CPU max_seq_len (zero host sync across all QSA
            # layers); fall back to logical_indices.max() outside vLLM, and to
            # vLLM's own QSA path during graph capture, where the fallback's
            # host read would be baked into the graph.
            tokens = _known_seq_len(rows, block_table.shape[0], capacity)
            if not tokens and not torch.cuda.is_current_stream_capturing():
                tokens = int(logical_indices.max()) + 1
            if not tokens:
                return orig(
                    q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                    out, **scales,
                )
        if out is None:
            out = torch.empty_like(q)
        if union_ok and (tokens or capacity) <= _UNION_MAX_TOKENS:
            # bf16 (direct), or int8 / fp8 through qsa_kv_to_f16's compact fp16
            # copy and the kernel's fp16 WMMA path.
            torch.ops.strix.qsa_union_attn_bf16(
                out, q, k_cache, v_cache, logical_indices, block_table[0],
                tokens if converted else 0, k_scale, v_scale,
            )
            return out
        if converted:
            table = block_table
            k_cache, block_table = _bf16_pages(k_cache, k_scale, table, tokens)
            v_cache, _ = _bf16_pages(v_cache, v_scale, table, tokens)
        if (
            _UNION_BATCH
            and not single
            and (tokens or capacity) <= _UNION_MAX_TOKENS
            and _union_batched(out, q, k_cache, v_cache, logical_indices, block_table,
                               token_to_req)
        ):
            return out
        torch.ops.strix.qsa_rows_attn_bf16(
            out, q, k_cache, v_cache, logical_indices, block_table,
            token_to_req.to(torch.int32) if block_table.shape[0] > 1 else None,
        )
        return out

    ops.qsa_sparse_paged_attention = qsa_sparse_paged_attention
