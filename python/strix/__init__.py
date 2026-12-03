# SPDX-License-Identifier: GPL-3.0-only
"""gfx1151 (Strix Halo) HIP kernels, exposed as torch.ops.strix.*."""

from pathlib import Path

import torch

from strix.registry import (
    Range,
    explain,
    geometries,
    kernels,
    ops,
    select,
    selections,
)

torch.ops.load_library(str(Path(__file__).with_name("_C.so")))


@torch.library.register_fake("strix::gdn_recoverssm_verify_bf16")
def _(
    q, k, v, a, b, A_log, dt_bias, state, correction, keys, decays, cu_seqlens,
    state_indices, out, scale, null_block,
):
    return None


@torch.library.register_fake("strix::gdn_gated_rmsnorm_h128_bf16")
def _(x, z, weight, eps, activation):
    return x.new_empty(x.shape)


@torch.library.register_fake("strix::moe_gemm_bf16")
def _(
    c,
    a,
    b,
    sorted_ids,
    expert_ids,
    num_post_padded,
    topk_weights,
    top_k,
    block_m,
    block_n,
    silu_mul=False,
    activation="silu",
):
    return None


@torch.library.register_fake("strix::nvfp4_moe_wmma")
def _(
    out,
    act,
    packed,
    scales,
    amax,
    denominator,
    tiles,
    max_ctas,
    tile_rows,
    gammas=None,
    gate_cap=0.0,
    up_cap=0.0,
    row_token=None,
):
    return None


@torch.library.register_fake("strix::nvfp4_moe_gemv")
def _(
    out,
    act,
    packed,
    scales,
    amax,
    denominator,
    tiles,
    max_ctas,
    tile_rows,
    gammas=None,
    gate_cap=0.0,
    up_cap=0.0,
    row_token=None,
):
    return None


@torch.library.register_fake("strix::mxfp8_moe_wmma")
def _(
    out,
    act,
    weight,
    scales,
    tiles,
    max_ctas,
    tile_rows,
    gammas=None,
    gate_cap=0.0,
    up_cap=0.0,
    row_token=None,
):
    return None


@torch.library.register_fake("strix::moe_gemm_w4a16")
def _(
    c,
    a,
    b,
    scales,
    sorted_ids,
    expert_ids,
    num_post_padded,
    topk_weights,
    top_k,
    block_m,
    block_n,
    silu_mul=False,
    activation="silu",
    group_size=32,
):
    return None


@torch.library.register_fake("strix::moe_gemm_fp8")
def _(
    c,
    a,
    b,
    scales,
    sorted_ids,
    expert_ids,
    num_post_padded,
    topk_weights,
    top_k,
    block_m,
    block_n,
    silu_mul=False,
    activation="silu",
):
    return None


@torch.library.register_fake("strix::moe_gemm_fp8_raw")
def _(
    c,
    a,
    b,
    scales,
    sorted_ids,
    expert_ids,
    num_post_padded,
    topk_weights,
    top_k,
    block_m,
    block_n,
    silu_mul=False,
    activation="silu",
):
    return None


@torch.library.register_fake("strix::moe_act_quant_tok_i8")
def _(x, q, s):
    return None


@torch.library.register_fake("strix::moe_gemm_w8a8")
def _(
    c,
    qa,
    sa,
    b,
    w_scale,
    sorted_ids,
    expert_ids,
    num_post_padded,
    topk_weights,
    top_k,
    block_m,
    block_n,
    silu_mul=False,
):
    return None


@torch.library.register_fake("strix::moe_w8a8_decode")
def _(out, act, act_scale, w, w_scale, topk_ids, topk_weights, a_top_k, silu_mul):
    return None


@torch.library.register_fake("strix::gdn_chunk_fwd_k128_v128_c64_bf16")
def _(
    o,
    final_state,
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    cu_seqlens,
    chunk_offsets,
    max_chunks,
    scale,
):
    return None


def gdn_chunk_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float | None = None,
    out: torch.Tensor | None = None,
    workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked gated delta rule over varlen sequences (no host sync).

    q, k: [T, Hk, 128]; v: [T, Hv, 128] bf16; g (log gate), beta: [T, Hv];
    initial_state: [N, Hv, 128 (V), 128 (K)] fp32 or bf16, whichever
    --mamba-ssm-cache-dtype selects; cu_seqlens: [N + 1].
    Returns (o [T, Hv, 128] bf16, final_state [N, Hv, 128, 128] in the state
    dtype).
    """
    cu = cu_seqlens.to(torch.int32)
    chunks = (cu[1:] - cu[:-1] + 63) // 64
    offsets = torch.zeros_like(cu)
    torch.cumsum(chunks, 0, out=offsets[1:])
    max_chunks = (q.size(0) + 63) // 64 + cu.numel() - 1
    o = torch.empty_like(v) if out is None else out
    final_state = torch.empty(
        initial_state.shape, device=v.device, dtype=initial_state.dtype
    )
    if workspace is None:
        shape = (max_chunks, v.size(1), 64, 64)
        workspace = (
            v.new_empty(shape),
            v.new_empty(shape),
            v.new_empty(shape[:3], dtype=torch.float32),
        )
    torch.ops.strix.gdn_chunk_fwd_k128_v128_c64_bf16(
        o,
        final_state,
        *workspace,
        q,
        k,
        v,
        g.float().contiguous(),
        beta.float().contiguous(),
        initial_state,
        cu,
        offsets,
        max_chunks,
        q.size(-1) ** -0.5 if scale is None else scale,
    )
    return o, final_state


@torch.library.register_fake("strix::inkling_rel_attn_prefill")
def _(
    out, q, key_cache, value_cache, k_scale, v_scale, rel_logits, gate, sinks,
    cu_seqlens_q, seq_lens, block_table, tile_offsets, max_tiles, scale,
    window_left, q_tiles, block_n, rel_proj_t=None,
):
    return None


@torch.library.register_fake("strix::inkling_rel_attn_decode")
def _(
    out, q, key_cache, value_cache, k_scale, v_scale, rel_logits, gate, sinks,
    cu_seqlens_q, seq_lens, block_table, scale, num_splits, window_left=-1,
    q_rows=1,
):
    return None


@torch.library.register_fake("strix::inkling2_kv_conv")
def _(
    k, v, wk, wv, k_dyn, v_dyn, cache, key_cache, value_cache, kv_slot_mapping,
    positions, seq_idx, slot_mapping, block_table, query_start, scale,
    clip_threshold, clip_eps, norm_eps,
):
    return None


@torch.library.register_fake("strix::attn_prefill_bf16")
def _(
    out,
    q,
    key_cache,
    value_cache,
    k_scale,
    v_scale,
    cu_seqlens_q,
    seq_lens,
    block_table,
    tile_offsets,
    max_tiles,
    scale,
    num_splits,
    window_left=-1,
    sinks=None,
    split_keys=0,
    pack_tiles=0,
):
    return None


def attn_prefill(
    out: torch.Tensor,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    num_splits: int = 1,
    window_left: int = -1,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    split_keys: int = 0,
    pack_tiles: int = 0,
) -> torch.Tensor:
    """Causal paged attention for prefill (no host sync).

    window_left >= 0 is vLLM's sliding window (window - 1, 0): the query at
    position p sees keys p - window_left .. p. Below -1 it is non-causal (DFlash
    and DSpark draft blocks), where a query also sees every key after it: -2 has
    no window, -3 - w a window of w keys before the query.

    num_splits > 1 splits each 16-query tile's keys (split-KV), for short
    queries (decode, speculative verify) over long contexts. split_keys > 0
    lets a tile use only as many of the num_splits segments as give each
    split_keys of its keys (the rest stay empty), so one grid serves every
    context depth. pack_tiles picks the row tiles per block of a launch that
    packs (head, query) rows (num_splits > 1, at most 12 queries per sequence);
    0 is the geometry's default, other values must be built (see
    strix_vllm.attn.VERIFY_TABLE).

    sinks: optional fp32 [Hq] attention-sink logits (one extra, unscaled
    logit per query head in every softmax, as in vLLM).

    q, out: [T, Hq, D]; caches: [blocks, block_size, Hkv, D] views, D = 64
    (GQA 4), 128 (GQA 4 / 8 / 16), 256 (GQA 2 / 6 / 8) or 512 (GQA 8); the queries
    of sequence n are the last q_len of its seq_lens[n] positions. The caches are bf16, or int8
    with k_scale/v_scale ([blocks, block_size, Hkv] fp32) as the dequant
    scales, one per (key, head) - vLLM's int8_per_token_head layout.
    """
    cu = cu_seqlens_q.to(torch.int32)
    max_tiles = (q.size(0) + 15) // 16 + cu.numel() - 1
    torch.ops.strix.attn_prefill_bf16(
        out,
        q,
        key_cache,
        value_cache,
        k_scale,
        v_scale,
        cu,
        seq_lens.to(torch.int32),
        block_table.to(torch.int32),
        cu,  # tile_offsets: the kernel derives the tiles from cu
        max_tiles,
        scale,
        num_splits,
        window_left,
        sinks,
        split_keys,
        pack_tiles,
    )
    return out


attn_prefill_h256 = attn_prefill


@torch.library.register_fake("strix::attn_prefill32_bf16")
def _(
    out,
    q,
    key_cache,
    value_cache,
    cu_seqlens_q,
    seq_lens,
    block_table,
    tile_offsets,
    max_tiles,
    scale,
):
    return None


def attn_prefill32(
    out: torch.Tensor,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Experimental D=512 prefill with 32 query columns per K/V stage.

    bf16 KV, causal, no window, single KV segment. Only the first tile of
    each 32-query group runs, so the tile grid is the same as attn_prefill's.
    """
    cu = cu_seqlens_q.to(torch.int32)
    tiles = (cu[1:] - cu[:-1] + 15) // 16
    offsets = torch.zeros_like(cu)
    torch.cumsum(tiles, 0, out=offsets[1:])
    max_tiles = (q.size(0) + 15) // 16 + cu.numel() - 1
    torch.ops.strix.attn_prefill32_bf16(
        out,
        q,
        key_cache,
        value_cache,
        cu,
        seq_lens.to(torch.int32),
        block_table.to(torch.int32),
        offsets,
        max_tiles,
        scale,
    )
    return out


@torch.library.register_fake("strix::attn_decode_bf16")
def _(
    out,
    q,
    key_cache,
    value_cache,
    seq_lens,
    block_table,
    scale,
    num_splits,
    window_left=-1,
    k_scale=None,
    v_scale=None,
    sinks=None,
):
    return None


def attn_decode(
    out: torch.Tensor,
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    num_splits: int = 1,
    window_left: int = -1,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Paged attention for one query token per sequence (decode), split-KV.

    q, out: [N, Hq, D]; caches: [blocks, block_size, Hkv, D] views; the query
    is position seq_lens[n] - 1. Built for (D, GQA) = (64, 4), (128, 8), (128, 16),
    (256, 2), (256, 6), (256, 8), (512, 8). sinks: optional fp32 [Hq] attention-sink
    logits (one unscaled logit per query head, as in vLLM).
    The caches are bf16, or int8 with k_scale/v_scale
    ([blocks, block_size, Hkv] fp32) as the dequant scales, one per (key,
    head) - vLLM's int8_per_token_head layout.
    """
    torch.ops.strix.attn_decode_bf16(
        out,
        q,
        key_cache,
        value_cache,
        seq_lens.to(torch.int32),
        block_table.to(torch.int32),
        scale,
        num_splits,
        window_left,
        k_scale,
        v_scale,
        sinks,
    )
    return out


def gdn_gated_rmsnorm_h128_bf16(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    activation: str = "silu",
) -> torch.Tensor:
    act = 1 if activation == "sigmoid" else 0
    return torch.ops.strix.gdn_gated_rmsnorm_h128_bf16(x, z, weight, eps, act)


@torch.library.register_fake("strix::gdn_causal_conv1d_w4_bf16")
def _(out, x, weight, bias, conv_states, cu_seqlens, cache_indices, has_init, silu):
    return None


@torch.library.register_fake("strix::gdn_post_conv_bf16")
def _(q, k, v, g, beta, conv, a, b, a_log, dt_bias, eps):
    return None


@torch.library.register_fake("strix::short_conv_bf16")
def _(y, bcx, weight, bias, conv_states, nd, idx_d, qsl_d, nacc, qsl_p, idx_p, init_p, tpb=0):
    return None


@torch.library.register_fake("strix::mxfp4_wmma_gemm")
def _(w, x, scales, bias):
    return x.new_empty((x.size(0), w.size(0)))


@torch.library.register_fake("strix::mxfp4_wmma_gemm_cfg")
def _(w, x, scales, bias, cfg):
    return x.new_empty((x.size(0), w.size(0)))


@torch.library.register_fake("strix::mxfp4_gemv")
def _(x, w, scales):
    return x.new_empty((x.size(0), w.size(0)))


@torch.library.register_fake("strix::mxfp4_dequant")
def _(w, scales):
    return w.new_empty((w.size(0), w.size(1) * 2), dtype=torch.bfloat16)


@torch.library.register_fake("strix::fp8_skinny_gemm")
def _(in_a, in_b, in_scale, in_bias, cu_count, cfg=-1):
    return in_b.new_empty((in_b.size(0), in_a.size(0)))


@torch.library.register_fake("strix::fp8_wmma_gemm")
def _(w, x, scales):
    return x.new_empty((x.size(0), w.size(0)))


@torch.library.register_fake("strix::fp8_wmma_gemm_cfg")
def _(w, x, scales, cfg):
    return x.new_empty((x.size(0), w.size(0)))


@torch.library.register_fake("strix::fp8_wmma_gemm_raw")
def _(w, x, scales):
    return x.new_empty((x.size(0), w.size(0)), dtype=torch.bfloat16)


@torch.library.register_fake("strix::fp8_wmma_gemm_raw_cfg")
def _(w, x, scales, cfg):
    return x.new_empty((x.size(0), w.size(0)), dtype=torch.bfloat16)


@torch.library.register_fake("strix::fp8_dequant")
def _(w, scales):
    return w.new_empty((w.size(0), w.size(1)), dtype=torch.bfloat16)


def _fake_if_built(name: str):
    """register_fake for an op that a stale _C.so may lack (the Python-only
    test image layers this package on an older build): skipped there, so the
    import still works and the plugin keeps the op's fallback."""

    def deco(fn):
        try:
            getattr(torch.ops.strix, name)
        except (AttributeError, RuntimeError):
            return fn
        return torch.library.register_fake(f"strix::{name}")(fn)

    return deco


@_fake_if_built("mhc_pre_bf16")
def _(branch_in, coef, stream, phi, params, norm_weight, counters, sel_eps, norm_eps, pf):
    return None


@_fake_if_built("mhc_post_pre_bf16")
def _(
    new_stream, branch_in, coef, stream, branch_out, coef_in, phi, params,
    norm_weight, counters, sel_eps, norm_eps, pf,
):
    return None


@_fake_if_built("mhc_post_bf16")
def _(new_stream, stream, branch_out, coef_in):
    return None


@_fake_if_built("mla_prefill_bf16")
def _(out, lse, q, k, v, cu_seqlens_q, cu_seqlens_k, max_tiles, scale, causal):
    return None


@_fake_if_built("mla_decode_bf16")
def _(out, lse, q_nope, q_pe, kv_cache, seq_lens, block_table, num_splits, min_chunk, scale,
      causal):
    return None


@_fake_if_built("kda_chunk_fwd_k128_v128_c64_bf16")
def _(
    o, final_state, checkpoint_state, checkpoint_offsets, ws, egl, q, k, v, raw_g,
    raw_beta, v_scale, A_log, dt_bias, initial_state, cu_seqlens, chunk_offsets,
    max_chunks, scale, lower_bound,
):
    return None


@_fake_if_built("raon_moe_mxfp8_decode")
def _(out, act, w, w_scale, ids, a_top_k, gate_cap, up_cap, tb):
    return None


@_fake_if_built("w8a16_stream_gemm")
def _(x, w, scales, bias, group_size, cfg=-1):
    return x.new_empty((x.size(0), w.size(0)))


@_fake_if_built("kda_decode_bf16")
def _(
    out, qkv, raw_g, raw_beta, v_scale, A_log, dt_bias, state, state_indices,
    cu_seqlens, num_accepted, scale, lower_bound,
):
    return None


@_fake_if_built("raon_moe_mxfp8_wmma")
def _(
    out, act, weight, scales, tiles, max_ctas, tile_rows, gammas=None, gate_cap=0.0,
    up_cap=0.0, row_token=None,
):
    return None


MLA_PREFILL_QK = 192
MLA_PREFILL_V = 128
MLA_PREFILL_BLOCK_M = 128  # queries per workgroup (csrc/attn/mla_prefill_bf16.hip kBM)


def mla_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    scale: float,
    causal: bool,
    return_lse: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """MLA prefill attention (no host sync): q [Tq, H, 192] over k [Tk, H, 192],
    v [Tk, H, 128] (bf16, ragged by the cu seqlens; causal is bottom-right
    aligned). Returns out [Tq, H, 128] and, with return_lse, the natural-log
    lse [H, Tq] fp32 (-inf for a row with no key)."""
    tq, heads = q.shape[0], q.shape[1]
    if out is None:
        out = q.new_empty((tq, heads, MLA_PREFILL_V))
    lse = (
        torch.empty((heads, tq), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    nseq = cu_seqlens_q.numel() - 1
    cu_q = cu_seqlens_q if cu_seqlens_q.dtype == torch.int32 else cu_seqlens_q.int()
    cu_k = cu_seqlens_k if cu_seqlens_k.dtype == torch.int32 else cu_seqlens_k.int()
    max_tiles = (tq + MLA_PREFILL_BLOCK_M - 1) // MLA_PREFILL_BLOCK_M + nseq
    if tq and nseq:
        torch.ops.strix.mla_prefill_bf16(
            out, lse, q, k, v, cu_q.contiguous(), cu_k.contiguous(), max_tiles,
            float(scale), bool(causal),
        )
    elif lse is not None:
        lse.fill_(float("-inf"))
    return (out, lse) if return_lse else out


KDA_WS_ELEMS = 4 * 64 * 128 + 64 * 64  # bf16 per (chunk, head), kda_chunk kWsElems


def kda_chunk_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float | None = None,
    v_scale: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked Kimi Delta Attention with the gate fused (no host sync), the
    fork's chunk_kda_with_fused_gate with use_qk_l2norm_in_kernel and a lower
    bound. q, k, v: [T, H, 128] bf16 (q / k before the l2 norm); raw_g:
    [T, H, 128] bf16; raw_beta: [T, H] bf16; A_log [H], dt_bias [H * 128]
    fp32; initial_state [N, H, 128 (V), 128 (K)] fp32 or bf16; v_scale:
    optional [T, H] fp32 applied to v (rounded to bf16) first. Returns
    (o [T, H, 128] bf16, final_state [N, H, 128, 128] fp32); checkpoint_state
    (state dtype) receives the state after checkpoint_offsets[n] tokens."""
    tokens, heads = q.shape[0], q.shape[1]
    cu = cu_seqlens if cu_seqlens.dtype == torch.int32 else cu_seqlens.int()
    cu = cu.contiguous()
    nseq = cu.numel() - 1
    chunks = (cu[1:] - cu[:-1] + 63) // 64
    offsets = torch.zeros_like(cu)
    torch.cumsum(chunks, 0, out=offsets[1:])
    max_chunks = (tokens + 63) // 64 + nseq
    o = q.new_empty((tokens, heads, 128)) if out is None else out
    final_state = torch.empty(
        (nseq, heads, 128, 128), dtype=torch.float32, device=q.device
    )
    ws = q.new_empty((max(max_chunks, 1) * heads * KDA_WS_ELEMS,))
    egl = torch.empty(
        (max(max_chunks, 1) * heads * 128,), dtype=torch.float32, device=q.device
    )
    if checkpoint_offsets is not None and checkpoint_offsets.dtype != torch.int32:
        checkpoint_offsets = checkpoint_offsets.int()
    torch.ops.strix.kda_chunk_fwd_k128_v128_c64_bf16(
        o,
        final_state,
        checkpoint_state,
        None if checkpoint_offsets is None else checkpoint_offsets.contiguous(),
        ws,
        egl,
        q,
        k,
        v,
        raw_g,
        raw_beta,
        v_scale,
        A_log.float().contiguous().reshape(-1),
        dt_bias.float().contiguous().reshape(-1),
        initial_state.contiguous(),
        cu,
        offsets,
        max_chunks if tokens else 0,
        q.size(-1) ** -0.5 if scale is None else float(scale),
        float(lower_bound),
    )
    return o, final_state


@torch.library.register_fake("strix::w4a16_dequant")
def _(w, scales, group_size):
    return w.new_empty((w.size(0), w.size(1) * 2), dtype=torch.bfloat16)


def gdn_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
    silu: bool = True,
) -> torch.Tensor:
    """Width-4 causal depthwise conv over varlen x [T, dim]; returns [T, dim]
    and updates conv_states [lines, dim, 3] at cache_indices."""
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    torch.ops.strix.gdn_causal_conv1d_w4_bf16(
        out,
        x,
        weight,
        bias,
        conv_states,
        cu_seqlens,
        cache_indices,
        has_initial_state,
        silu,
    )
    return out


def short_conv(
    bcx: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    num_decode_tokens: int,
    idx_d: torch.Tensor | None = None,
    qsl_d: torch.Tensor | None = None,
    num_accepted: torch.Tensor | None = None,
    qsl_p: torch.Tensor | None = None,
    idx_p: torch.Tensor | None = None,
    has_init_p: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    tok_per_block: int = 0,
) -> torch.Tensor:
    """LFM2 ShortConv between in_proj and out_proj: bcx [T, 3 dim] (B | C | x)
    -> y [T, dim] = C * conv(B * x), updating conv_states [lines, dim, S].
    Rows [0, num_decode_tokens) are decode rows (idx_d, plus qsl_d and
    num_accepted for speculative batches), the rest prefill rows (qsl_p
    relative to the first prefill row, idx_p, has_init_p)."""
    y = out if out is not None else bcx.new_empty((bcx.size(0), weight.size(0)))
    torch.ops.strix.short_conv_bf16(
        y,
        bcx,
        weight,
        bias,
        conv_states,
        num_decode_tokens,
        idx_d,
        qsl_d,
        num_accepted,
        qsl_p,
        idx_p,
        has_init_p,
        tok_per_block,
    )
    return y


def gdn_post_conv(
    conv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    """Splits conv [T, (2 hk + hv) * 128] into L2-normalized q, k and v, and
    computes g = -exp(a_log) softplus(a + dt_bias) and beta = sigmoid(b)."""
    t, hv = conv.size(0), a_log.numel()
    q = conv.new_empty(t, num_k_heads, 128)
    k = conv.new_empty(t, num_k_heads, 128)
    v = conv.new_empty(t, hv, 128)
    g = conv.new_empty(t, hv, dtype=torch.float32)
    beta = conv.new_empty(t, hv, dtype=torch.float32)
    torch.ops.strix.gdn_post_conv_bf16(
        q, k, v, g, beta, conv, a, b, a_log.float(), dt_bias.float(), eps
    )
    return q, k, v, g, beta


@torch.library.register_fake("strix::npu_chain_pack_a")
def _(x, arena, padded_rows, a_scale):
    return None


@torch.library.register_fake("strix::npu_chain_pack_a_ptr")
def _(x, arena_ptr, arena_len, padded_rows, a_scale):
    return None


@torch.library.register_fake("strix::npu_chain_epilogue")
def _(c16, pitch, shift, a_scale, b_scale, out, rows, n, c_col=0, row_off=0, col_off=0, accumulate=False):
    return None


@torch.library.register_fake("strix::npu_chain_epilogue_ptr")
def _(c_ptr, c_len, pitch, shift, a_scale, b_scale, out, rows, n, c_col=0, row_off=0, col_off=0,
      accumulate=False):
    return None


def npu_chain_a_bytes(padded_rows: int) -> int:
    """Bytes of a chain program's A argument for `padded_rows` (a multiple of
    16): steps * 12288 (csrc/npu/c_api.cpp)."""
    last = padded_rows // 16 - 1
    return (40 * (last // 12) + 2 * ((last % 12) * 40 // 24) + 40) * 12288


def npu_chain_pack_a(
    x: torch.Tensor,
    arena: torch.Tensor | tuple[int, int],
    padded_rows: int,
    a_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantizes x [rows, 2560] bf16 per row (a_scale = max|x| / 127) and packs
    the int8 codes into a chain program's A layout for `padded_rows` rows
    (rows past x's zero). `arena` is a CUDA uint8 tensor or the NPU A arena as
    (device address, bytes). Returns a_scale (fp32 [rows], or the given
    tensor), which the epilogue of the same chain needs."""
    if a_scale is None:
        a_scale = torch.empty(x.size(0), dtype=torch.float32, device=x.device)
    if isinstance(arena, torch.Tensor):
        torch.ops.strix.npu_chain_pack_a(x, arena, padded_rows, a_scale)
    else:
        torch.ops.strix.npu_chain_pack_a_ptr(x, int(arena[0]), int(arena[1]), padded_rows, a_scale)
    return a_scale


def npu_chain_epilogue(
    c: torch.Tensor | tuple[int, int],
    pitch: int,
    shift: int,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    rows: int,
    n: int,
    *,
    c_col: int = 0,
    out: torch.Tensor | None = None,
    row_off: int = 0,
    col_off: int = 0,
    accumulate: bool = False,
) -> torch.Tensor:
    """bf16(((C16 * 2^shift) * a_scale[r]) * b_scale[c_col + j]) for C rows
    [0, rows) and columns [c_col, c_col + n) of the int16 C arena (`c`: a CUDA
    int16 tensor or (device address, bytes); row pitch `pitch` elements),
    written to out[row_off + r, col_off + j] (a new [rows, n] tensor when `out`
    is None), or added to it in fp32 with `accumulate`. Returns out."""
    if out is None:
        assert not accumulate, "accumulate needs an out tensor"
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=a_scale.device)
    if isinstance(c, torch.Tensor):
        torch.ops.strix.npu_chain_epilogue(
            c, pitch, shift, a_scale, b_scale, out, rows, n, c_col, row_off, col_off, accumulate
        )
    else:
        torch.ops.strix.npu_chain_epilogue_ptr(
            int(c[0]), int(c[1]), pitch, shift, a_scale, b_scale, out, rows, n, c_col, row_off, col_off,
            accumulate,
        )
    return out


def is_supported_device() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"


__all__ = [
    "Range",
    "attn_decode",
    "attn_prefill",
    "attn_prefill_h256",
    "explain",
    "gdn_causal_conv1d",
    "gdn_chunk_fwd",
    "gdn_gated_rmsnorm_h128_bf16",
    "gdn_post_conv",
    "geometries",
    "is_supported_device",
    "kernels",
    "npu_chain_a_bytes",
    "npu_chain_epilogue",
    "npu_chain_pack_a",
    "ops",
    "select",
    "selections",
    "short_conv",
]
