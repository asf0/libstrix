# SPDX-License-Identifier: GPL-3.0-only
"""Inkling2 (ROCm port) on gfx1151: the MoE on bf16 rows (`inkling2_moe`),
the attention projections on dense_w8's int8 copies, and the attention
itself - prefill (`inkling_rel_attn_prefill`), decode/verify
(`inkling_rel_attn_decode`) and the K/V conv write (`inkling2_kv_conv`) -
on a bf16 or an int8 (`int8_per_token_head`) KV cache. The port's own kernels
write and read bf16 only: with an int8 cache every batch runs here.

The ROCm Inkling2 attention multiplies by its `qkvr` weight, by row slices of
it (the query side, k and v of full layers and of loop passes after the
first) and by `wo_ud`, through `inkling2_linear`. dense_w8 gives each of these
layers an int8 copy at load (per-row groups, so a row slice of the copy is the
copy of the slice); decode-sized batches read it here, the rest keep bf16.
"""

from __future__ import annotations

import os

import torch

from strix_vllm import dense_w8, disabled

# int4 copies (RTN, group 32) of the attention weights for batches of <= 16
# rows, on strix::w4a16_skinny_gemm (vLLM's skinny int4 GEMV with
# STRIX_DISABLE=inkling2_w4_skinny): half the int8 bytes. Inkling 2 Mini
# decode 35.4 -> 40.2 tok/s on vLLM's GEMV; GSM8K 211 / 213 of 250 int8 /
# int4, McNemar p = 0.77. STRIX_INKLING2_W4=0 keeps the int8 copies.
_W4 = os.environ.get("STRIX_INKLING2_W4", "1") == "1"
_W4_GROUP = 32
# A verify step must read the weights its decode steps read: the int4 copy
# is another model than the int8 / bf16 weights (a qkvr output moves by up
# to half its mean magnitude), so verify rows past the int4 limit changed the
# greedy output at confident positions (DFlash 2 with 5-7 drafts, 6-8 rows:
# logprob gaps of 0.7-1.0 flipped). 16 rows: one request's verify with up to
# 15 drafts, two with 7.
_W4_MAX_ROWS = 16
# 17..64 rows (multi-request / DFlash verify) stream the same int4-g32 copy
# through strix::w4a16_stream_gemm instead of falling back to bf16.
_W4_STREAM_MAX_ROWS = 64
# wvSplitK_int4_g takes 1-8 rows; larger batches run in slices of 8.
_W4_VLLM_ROWS = 8
# register() ran: its hooks replace the port's attention and linear entry points,
# so a second pass would wrap them around themselves.
_registered = False


def _log_once(msg: str, *args) -> None:
    if torch.compiler.is_compiling():
        return
    try:
        from vllm.logger import init_logger
    except ImportError:
        return
    init_logger(f"vllm.{__name__}").info_once(msg, *args)


def register() -> None:
    global _registered
    if _registered:
        return
    _registered = True
    _register_attention()
    _register_decode()
    _register_kv_conv()
    _register_moe()
    _register_loop()
    _register_linear()
    _register_draft_head()


def _kv_cache_ok(key_cache: torch.Tensor) -> bool:
    return key_cache.shape[3] == 128 and key_cache.dtype in (torch.bfloat16, torch.int8)


def _attention_ok(q, key_cache, gate, block_table) -> bool:
    """Whether the prefill and decode attention kernels take the batch."""
    return (
        _kv_cache_ok(key_cache)
        and q.dtype == torch.bfloat16
        and q.shape[1] == 3 * key_cache.shape[2]
        and gate.stride(0) % 8 == 0
        and gate.data_ptr() % 16 == 0
        and block_table.dtype == torch.int32
    )


def _check_fallback(key_cache: torch.Tensor, what: str) -> None:
    """Before a batch goes to the port's kernel."""
    if key_cache.dtype == torch.int8:
        raise RuntimeError(
            f"Inkling 2 int8 KV: no {what} kernel takes this batch (key cache "
            f"{tuple(key_cache.shape)}), and the port's kernels are bf16 only"
        )


# Query tiles of 16 per block (GQA 3, 32-key steps): full layers 4, window
# layers 2. Inkling 2 Mini, 8k-token chunk over 16k keys: full 88 -> 37-39 ms,
# window 10.0 -> 5.0 ms (attention + gate/sink, against the Triton kernel).
_REL_Q_TILES_FULL = 4
_REL_Q_TILES_WINDOW = 2
_REL_BLOCK_N = 32


_REL_PROJ_T: dict[int, torch.Tensor] = {}


def _rel_attention(
    q, key_cache, value_cache, rel, gate, sinks, result, block_table, cache_seqlens,
    cu_seqlens_q, num_actual_tokens, softmax_scale, window, rel_proj_t, k_scale,
    v_scale,
) -> None:
    """strix::inkling_rel_attn_prefill over the requests' tokens (later rows
    of `result` are zeroed); `rel` is the sheared logits, or with
    `rel_proj_t` the clipped r; `k_scale` / `v_scale` for an int8 cache."""
    nt = num_actual_tokens
    q_tiles = _REL_Q_TILES_WINDOW if window >= 0 else _REL_Q_TILES_FULL
    tile = 16 * q_tiles
    cu = cu_seqlens_q.to(torch.int32)
    max_tiles = (nt + tile - 1) // tile + cu.numel() - 1
    torch.ops.strix.inkling_rel_attn_prefill(
        result, q, key_cache, value_cache, k_scale, v_scale, rel, gate, sinks, cu,
        cache_seqlens.to(torch.int32), block_table, cu, max_tiles,  # tile_offsets: unread
        softmax_scale, window, q_tiles, _REL_BLOCK_N, rel_proj_t,
    )
    if torch.cuda.is_current_stream_capturing():
        # A full CUDA graph replays this on smaller batches: `nt` is the
        # capture's, and the kernel writes only the requests' rows, so the
        # rows past cu_seqlens_q[-1] are zeroed from the device count.
        rows = torch.arange(result.shape[0], device=result.device)
        pad = (rows >= cu[-1]).view(-1, *[1] * (result.dim() - 1))
        result.masked_fill_(pad, 0)
    else:
        result[nt:].zero_()


def _register_attention() -> None:
    """Prefill (and mixed-batch) relative attention on the HIP kernel, with
    the output gate and sink in its epilogue. Window layers compute their
    relative logits in the kernel (the port's prologue then writes only the
    clipped r, not the 315 MB sheared table of a 5k-token chunk); full layers
    read the table (their logits only cover the last 1024 of many keys, and
    the in-kernel version's registers and LDS slowed every step)."""
    if disabled("inkling2_attention"):
        return
    try:
        from vllm.models.inkling2.amd import attention
    except ImportError:
        return
    if not hasattr(attention, "gated_rel_attention"):
        return
    triton_attention = attention.gated_rel_attention

    def gated_rel_attention(
        q, key_cache, value_cache, sheared_bias, gate, sinks, result, *,
        block_table, cache_seqlens, cu_seqlens_q, max_seqlen_q,
        num_actual_tokens, softmax_scale, window, k_scale=None, v_scale=None,
    ) -> None:
        if not _attention_ok(q, key_cache, gate, block_table) or (
            key_cache.shape[1] % _REL_BLOCK_N
        ):
            _check_fallback(key_cache, "prefill")
            return triton_attention(
                q, key_cache, value_cache, sheared_bias, gate, sinks, result,
                block_table=block_table, cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_seqlen_q,
                num_actual_tokens=num_actual_tokens, softmax_scale=softmax_scale,
                window=window,
            )
        _rel_attention(
            q, key_cache, value_cache, sheared_bias, gate, sinks, result, block_table,
            cache_seqlens, cu_seqlens_q, num_actual_tokens, softmax_scale, window,
            None, k_scale, v_scale,
        )

    attention.gated_rel_attention = gated_rel_attention
    if not hasattr(attention, "rel_attention_prefill"):
        return

    def rel_attention_prefill(
        q, key_cache, value_cache, r, rel_proj, gate, sinks, result, *,
        block_table, cache_seqlens, cu_seqlens_q, max_seqlen_q,
        num_actual_tokens, softmax_scale, window, k_scale=None, v_scale=None,
    ) -> None:
        proj_t = _REL_PROJ_T.get(rel_proj.data_ptr())
        if proj_t is None:
            proj_t = rel_proj.t().contiguous()
            # Never cached while a CUDA graph is captured: the copy would be
            # graph-private memory (and a graph node re-copying it per replay).
            if not torch.cuda.is_current_stream_capturing():
                _REL_PROJ_T[rel_proj.data_ptr()] = proj_t
        _rel_attention(
            q, key_cache, value_cache, r, gate, sinks, result, block_table,
            cache_seqlens, cu_seqlens_q, num_actual_tokens, softmax_scale, window,
            proj_t, k_scale, v_scale,
        )

    def supports(num_heads, num_kv_heads, head_dim, block_size, extent, window) -> bool:
        return (
            window >= 0
            and head_dim == 128
            and num_heads == 3 * num_kv_heads
            and block_size % _REL_BLOCK_N == 0
        )

    rel_attention_prefill.supports = supports
    attention.rel_attention_prefill = rel_attention_prefill


def _verify_plan(rows, reqs, key_cache, is_local) -> tuple[int, int]:
    """Query tokens per block of strix::inkling_rel_attn_decode and key
    segments per block of several (the port's split count is fitted to its own
    program). The op takes any batch, so a CUDA graph may replay both."""
    if rows <= 1:
        return 1, 1
    q_rows = 3 if rows <= 3 else 5
    # One wave per segment: enough of them to stream at DRAM speed (int8 keys
    # come twice as fast), and few enough for all to be resident at once.
    waves = 192 if key_cache.dtype == torch.int8 else 96 if is_local else 160
    blocks = key_cache.shape[2] * reqs * -(-rows // q_rows)
    return q_rows, min(64, max(1, waves // blocks))


def _register_decode() -> None:
    """Decode and verify relative attention on the HIP kernels: the relative
    logits from the sheared table, the output gate and the per-token sink."""
    if disabled("inkling2_rel_decode"):
        return
    try:
        from vllm.models.inkling2.amd import attention
    except ImportError:
        return
    if not hasattr(attention, "rel_decode_attention"):
        return
    triton_decode = attention.rel_decode_attention

    def rel_decode_attention(
        q, key_cache, value_cache, rel_logits, gate, sinks, out, *,
        block_table, cache_seqlens, cu_seqlens_q, max_query_len,
        num_actual_tokens, softmax_scale, is_local, num_splits,
        k_scale=None, v_scale=None,
    ) -> None:
        if not _attention_ok(q, key_cache, gate, block_table) or (
            # More than one 5-token tile re-reads a deep bf16 KV (8 rows,
            # 131k keys: 2.5 ms against the port's 2.3).
            max_query_len > 5 and not is_local and key_cache.dtype == torch.bfloat16
        ):
            _check_fallback(key_cache, "decode")
            return triton_decode(
                q, key_cache, value_cache, rel_logits, gate, sinks, out,
                block_table=block_table, cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q, max_query_len=max_query_len,
                num_actual_tokens=num_actual_tokens, softmax_scale=softmax_scale,
                is_local=is_local, num_splits=num_splits,
            )
        # The sheared table is 256 wider than the window of a local layer.
        window = rel_logits.shape[2] - 257 if is_local else -1
        q_rows, splits = _verify_plan(
            max_query_len, cache_seqlens.shape[0], key_cache, is_local
        )
        torch.ops.strix.inkling_rel_attn_decode(
            out, q, key_cache, value_cache, k_scale, v_scale, rel_logits, gate,
            sinks, cu_seqlens_q.to(torch.int32), cache_seqlens.to(torch.int32),
            block_table, softmax_scale, splits, window, q_rows,
        )

    attention.rel_decode_attention = rel_decode_attention


_KV_CONV_TAPS: dict[tuple, torch.Tensor] = {}


def _kv_conv_taps(weight: torch.Tensor, dynamic: bool) -> torch.Tensor:
    """fp32 `[C, 4]` taps for strix::inkling2_kv_conv, made once per weight:
    static `[C, W]` rounded to bf16 as the port's kernel reads them, dynamic
    `[W, C]` (the static part) transposed."""
    key = (weight.data_ptr(), dynamic)
    taps = _KV_CONV_TAPS.get(key)
    if taps is None:
        taps = weight.t() if dynamic else weight.to(torch.bfloat16)
        taps = taps.float().contiguous()
        _KV_CONV_TAPS[key] = taps
    return taps


def _register_kv_conv() -> None:
    """The attention prologue's K/V convs on the HIP kernel: prefill batches
    (5k tokens: 1.15-1.19 -> 0.78-0.85 ms a layer), every batch of an int8
    cache (the kernel writes the scales inline)."""
    if disabled("inkling2_kv_conv"):
        return
    try:
        from vllm.models.inkling2.amd.ops import sconv
    except ImportError:
        return
    if not hasattr(sconv, "kv_conv_prefill"):
        return

    def aligned(*tensors) -> bool:
        return all(t.data_ptr() % 16 == 0 for t in tensors)

    def kv_conv_prefill(
        k, v, k_weight, v_weight, k_dynamic, v_dynamic, cache, key_cache,
        value_cache, kv_slot_mapping, positions, seq_idx, slot_mapping,
        block_table, query_start, *, scale, clip_threshold, clip_eps, norm_eps,
    ) -> bool:
        dynamic = k_dynamic is not None
        int8 = key_cache.dtype == torch.int8
        page, n = key_cache.shape[1], cache.shape[2]
        if (
            not _kv_cache_ok(key_cache)
            or k.dtype != torch.bfloat16
            or cache.dtype != torch.bfloat16
            or (k_weight.shape[0] if dynamic else k_weight.shape[1]) != 4
            or page & (page - 1)
            or n & (n - 1)
            or k.stride(0) % 8
            or v.stride(0) % 8
            or any(st % 8 for st in cache.stride()[:3])
            or not aligned(k, v, cache)
            or (not int8 and not aligned(key_cache, value_cache))
            or (dynamic and (k_dynamic.dtype != torch.bfloat16
                             or k_dynamic.stride(0) % 4 or v_dynamic.stride(0) % 4
                             or k_dynamic.data_ptr() % 8 or v_dynamic.data_ptr() % 8))
        ):
            _check_fallback(key_cache, "K/V conv")
            return False
        torch.ops.strix.inkling2_kv_conv(
            k, v, _kv_conv_taps(k_weight, dynamic), _kv_conv_taps(v_weight, dynamic),
            k_dynamic, v_dynamic, cache, key_cache, value_cache, kv_slot_mapping,
            positions, seq_idx, slot_mapping, block_table, query_start, scale,
            clip_threshold, clip_eps, norm_eps,
        )
        return True

    sconv.kv_conv_prefill = kv_conv_prefill


def _register_draft_head() -> None:
    """DSpark draft base logits and draft layers from dense_w8's int8 copies
    for skinny batches (drafts are verified, so this only moves acceptance)."""
    if disabled("dense_w8") or disabled("inkling2_draft_head"):
        return
    try:
        from vllm.models.inkling2.amd import dspark
    except ImportError:
        return
    bf16_logits = dspark.Inkling2DSparkModel.compute_base_logits

    def compute_base_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        w8 = getattr(self.lm_head, "_strix_w8", None)
        x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        if w8 is None or not dense_w8.skinny_ok(x_2d.size(0), w8[0]):
            return bf16_logits(self, hidden_states)
        w_q, w_s, group, cu = w8
        return torch.ops.strix.dense_w8(
            x_2d, self.lm_head.weight, w_q, w_s, None, cu, group,
            bool(dense_w8._STREAM["on"]),
        )

    dspark.Inkling2DSparkModel.compute_base_logits = compute_base_logits
    if not hasattr(dspark, "draft_linear"):
        return
    bf16_linear = dspark.draft_linear

    def draft_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        entry = dense_w8.lookup(weight)
        x_2d = x.reshape(-1, x.shape[-1])
        if entry is None or not dense_w8.skinny_ok(x_2d.size(0), entry[0]):
            return bf16_linear(x, weight)
        w_q, w_s, group, cu = entry
        out = torch.ops.strix.w8a16_skinny_gemm(
            w_q, dense_w8.skinny_rows(x_2d), w_s, None, cu, group
        )
        return out.reshape(*x.shape[:-1], weight.size(0))

    dspark.draft_linear = draft_linear


def _register_loop() -> None:
    """The loop controllers' blend. The strix-vllm fork's own blend raises
    (its Triton norms moved here), so with the kernels off the port's unfused
    blend is installed instead."""
    try:
        from vllm.models.inkling2.amd import loop

        from strix_vllm.models.inkling2 import loop as inkling2_loop
    except ImportError:
        return
    loop.Inkling2LoopDecoderLayer.blend = (
        inkling2_loop.blend_unfused if disabled("inkling2_loop") else inkling2_loop.blend
    )


def _register_moe() -> None:
    if disabled("inkling2_moe"):
        return
    try:
        from vllm.models.inkling2.amd import moe

        from strix_vllm.models.inkling2 import moe as inkling2_moe
    except ImportError:
        return
    if moe.Inkling2MoE.forward is not inkling2_moe.moe_forward:
        inkling2_moe._FORK_FORWARD = moe.Inkling2MoE.forward
        moe.Inkling2MoE.forward = inkling2_moe.moe_forward


def _w4_skinny_ok() -> bool:
    """Whether the int4 copies run strix::w4a16_skinny_gemm (else vLLM's
    wvSplitK_int4_g, with STRIX_DISABLE=inkling2_w4_skinny). Its sums do not
    depend on the row count (1-16), so decode and verify projections agree
    bitwise; 3.246 -> 3.162 ms per step with inkling2_w4_qkv."""
    return not disabled("inkling2_w4_skinny") and hasattr(torch.ops.strix, "w4a16_skinny_gemm")


def _w4_gemm(x_2d: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, cu: int) -> torch.Tensor:
    """`x_2d @ W.T` from an int4-g32 copy (`_w4_copy`, or a row slice of
    one): strix::w4a16_skinny_gemm (1-16 rows), or vLLM's wvSplitK_int4_g
    with STRIX_DISABLE=inkling2_w4_skinny. Both dequantize exactly and sum in
    fp32; they differ in summation order (and so in the last bf16 bit of
    some outputs). In the strix kernel an output's sum does not depend on the
    row count or the tile (a lane's K slices, the same reduction tree), so
    rows stacked into one call give the outputs of separate calls bitwise;
    in wvSplitK_int4_g a row's output can change in the last bf16 bit with
    the row count (2-8 rows against 1). Past 8 rows wvSplitK_int4_g runs in
    slices of 8."""
    if _w4_skinny_ok():
        from strix_vllm.linear import _w4_skinny_cfg

        if x_2d.stride(1) != 1 or x_2d.stride(0) % 8 or x_2d.data_ptr() % 16:
            x_2d = x_2d.contiguous()
        return torch.ops.strix.w4a16_skinny_gemm(
            x_2d, w_q, w_s, None, _W4_GROUP, _w4_skinny_cfg(x_2d.size(0), w_q.size(0))
        )
    return _wvsplitk_int4(x_2d, w_q, w_s, cu)


def _w4_stream_ok(x_2d: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> bool:
    """Whether strix::w4a16_stream_gemm takes this 17..64-row call on the
    int4-g32 copy: op enabled and present, K % 256 == 0, x bf16/fp16 matching
    scales, 16-byte aligned int8 w_q, and scales aligned to 2 * (256 // group)."""
    if disabled("w4a16_stream") or not hasattr(torch.ops.strix, "w4a16_stream_gemm"):
        return False
    k = x_2d.size(1)
    gps = 256 // _W4_GROUP
    return (
        x_2d.dtype in (torch.bfloat16, torch.float16)
        and w_s.dtype == x_2d.dtype
        and k % 256 == 0
        and w_q.dtype == torch.int8
        and w_q.dim() == 2
        and w_q.stride(1) == 1
        and w_q.stride(0) % 16 == 0
        and w_q.data_ptr() % 16 == 0
        and w_s.dim() == 2
        and w_s.stride(1) == 1
        and w_s.stride(0) % gps == 0
        and w_s.data_ptr() % (2 * gps) == 0
    )


def _w4_stream_gemm(x_2d: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
    """`x_2d @ W.T` on strix::w4a16_stream_gemm (17..64 rows on the int4-g32
    copy, avoiding the bf16 cliff past `_W4_MAX_ROWS`)."""
    if x_2d.stride(1) != 1 or x_2d.stride(0) % 8 or x_2d.data_ptr() % 16:
        x_2d = x_2d.clone(memory_format=torch.contiguous_format)
    _log_once(
        "libstrix: Inkling2 inkling2_linear 17..64 rows -> strix::w4a16_stream_gemm (group %d)",
        _W4_GROUP,
    )
    return torch.ops.strix.w4a16_stream_gemm(x_2d, w_q, w_s, None, _W4_GROUP, -1)


def _wvsplitk_int4(x_2d: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, cu: int) -> torch.Tensor:
    """vLLM's wvSplitK_int4_g on an int4-g32 copy, in slices of at most
    `_W4_VLLM_ROWS` rows (its limit)."""
    import vllm._custom_ops as ops

    if x_2d.size(0) <= _W4_VLLM_ROWS:
        return ops.wvSplitK_int4_g(w_q, x_2d, w_s, cu, _W4_GROUP, None, None)
    return torch.cat([
        ops.wvSplitK_int4_g(w_q, x_2d[r : r + _W4_VLLM_ROWS], w_s, cu, _W4_GROUP, None, None)
        for r in range(0, x_2d.size(0), _W4_VLLM_ROWS)
    ])


def _w4_slice(base: torch.Tensor, weight: torch.Tensor) -> tuple | None:
    """The int4 copy of `base` (`_w4_copy`) cut to the rows of `weight`, a row
    slice of `base`: (w_q, w_s, cu), or None while a capture has no copy."""
    entry = _w4_copy(base)
    if entry is None:
        return None
    w_q, w_s, cu = entry
    rows = weight.size(0)
    first = (weight.data_ptr() - base.data_ptr()) // (base.stride(0) * base.element_size())
    return w_q[first : first + rows], w_s[first : first + rows], cu


def _stacked_rows(x_q: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor):
    """`[3T, D]` view of q/k/v inputs that are the three rows of one
    contiguous `(3, T, D)` tensor (the AttnRes mixes of a full layer and the
    loop blend's output), or None."""
    if x_q.dim() != 2 or x_q.shape != x_k.shape or x_q.shape != x_v.shape:
        return None
    t, d = x_q.shape
    step = t * d * x_q.element_size()
    for x in (x_q, x_k, x_v):
        if x.dtype != x_q.dtype or x.stride() != (d, 1):
            return None
    if (
        x_k.untyped_storage().data_ptr() != x_q.untyped_storage().data_ptr()
        or x_k.data_ptr() - x_q.data_ptr() != step
        or x_v.data_ptr() - x_k.data_ptr() != step
    ):
        return None
    return x_q.as_strided((3 * t, d), (d, 1))


def _register_linear() -> None:
    if disabled("dense_w8") or disabled("inkling2_linear"):
        return
    try:
        from vllm.models.inkling2.amd import attention
    except ImportError:
        return
    if not hasattr(attention, "inkling2_linear"):
        return
    bf16_linear = attention.inkling2_linear

    def inkling2_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        base = weight if weight._base is None else weight._base
        x_2d = x.reshape(-1, x.shape[-1])
        m = x_2d.size(0)
        if _W4 and base.size(1) % _W4_GROUP == 0:
            # Made at first use (the profile run), whatever the row count.
            w4 = _w4_slice(base, weight)
            if w4 is not None:
                w_q, w_s, cu = w4
                if 1 <= m <= _W4_MAX_ROWS:
                    out = _w4_gemm(x_2d, w_q, w_s, cu)
                    return out.reshape(*x.shape[:-1], weight.size(0))
                if _W4_MAX_ROWS < m <= _W4_STREAM_MAX_ROWS and _w4_stream_ok(x_2d, w_q, w_s):
                    out = _w4_stream_gemm(x_2d, w_q, w_s)
                    return out.reshape(*x.shape[:-1], weight.size(0))
        entry = dense_w8.lookup(base)
        # Past the skinny rows, strix::w8a16_stream_gemm where dense_w8's
        # 9-64-row path is on (dense_w8_verify; off for Inkling2 by default).
        stream = entry is not None and (
            not dense_w8.skinny_ok(x_2d.size(0), entry[0])
            and dense_w8.stream_ok(x_2d.size(0), entry[0], entry[2])
        )
        if entry is None or not (stream or dense_w8.skinny_ok(x_2d.size(0), entry[0])):
            return bf16_linear(x, weight)
        w_q, w_s, group, cu = entry
        rows = weight.size(0)
        first = (weight.data_ptr() - base.data_ptr()) // (
            base.stride(0) * base.element_size()
        )
        if stream:
            out = torch.ops.strix.w8a16_stream_gemm(
                dense_w8.stream_rows(x_2d),
                w_q[first : first + rows],
                w_s[first : first + rows],
                None,
                group,
                -1,
            )
            return out.reshape(*x.shape[:-1], rows)
        out = torch.ops.strix.w8a16_skinny_gemm(
            w_q[first : first + rows],
            dense_w8.skinny_rows(x_2d),
            w_s[first : first + rows],
            None,
            cu,
            group,
        )
        return out.reshape(*x.shape[:-1], rows)

    attention.inkling2_linear = inkling2_linear
    _register_qkv_rows(attention)


def _register_qkv_rows(attention) -> None:
    """Full layers and loop passes after the first project q (with r, gate
    and sink), k and v from three inputs: the port's `_project` makes three
    int4 GEMVs of it (6552 + 1024 + 1024 rows on Inkling 2 Mini, the k and v
    ones 7.5 us for 1.3 MB each). When the inputs are the rows of one
    (3, T, D) tensor (they are: the AttnRes mixes and the loop blend write
    them that way), one int4 GEMM of all 3T rows against the whole `qkvr`
    copy reads the same weight bytes once (`strix::w4a16_skinny_gemm` for
    3T <= 16, `strix::w4a16_stream_gemm` for 17 <= 3T <= 64, covering T <= 21
    including 1- and 2-req DFlash 2 verify), and the q-side columns of rows
    [0, T), k of [T, 2T) and v of [2T, 3T) are kept; the other products are
    discarded. Off with STRIX_DISABLE=inkling2_w4_qkv."""
    if disabled("inkling2_w4_qkv") or not _W4:
        return
    cls = getattr(attention, "Inkling2Attention", None)
    if cls is None or not hasattr(cls, "_project"):
        return
    port_project = cls._project

    def _project(self, x_q, x_k, x_v):
        if x_k is x_q and x_v is x_q:
            return port_project(self, x_q, x_k, x_v)
        weight = self.qkvr.weight
        t = x_q.shape[0]
        stacked = _stacked_rows(x_q, x_k, x_v) if 0 < 3 * t <= _W4_STREAM_MAX_ROWS else None
        if (
            stacked is None
            or weight._base is not None
            or weight.size(1) % _W4_GROUP
        ):
            return port_project(self, x_q, x_k, x_v)
        q_side, kv_size = sum(self.split_sizes[:4]), self.split_sizes[4]
        k_end = q_side + kv_size
        entry = _w4_copy(weight)
        if entry is None:  # a capture without the int4 copy: the port's path
            return port_project(self, x_q, x_k, x_v)
        w_q, w_s, cu = entry
        w_q_s, w_s_s = w_q[: k_end + kv_size], w_s[: k_end + kv_size]
        if 3 * t <= _W4_MAX_ROWS:
            if not _w4_skinny_ok():
                return port_project(self, x_q, x_k, x_v)
            out = _w4_gemm(stacked, w_q_s, w_s_s, cu)
        elif _w4_stream_ok(stacked, w_q_s, w_s_s):
            out = _w4_stream_gemm(stacked, w_q_s, w_s_s)
        else:
            return port_project(self, x_q, x_k, x_v)
        projected = out[:t, : sum(self.q_side_splits)]
        k = out[t : 2 * t, q_side:k_end]
        v = out[2 * t :, k_end : k_end + kv_size]
        return [*projected.split(self.q_side_splits, dim=-1)[:4], k, v]

    cls._project = _project


_W4_COPIES: dict[int, tuple] = {}


def _w4_copy(base: torch.Tensor) -> tuple | None:
    """Group-32 int4 copy of bf16 `base` `[N, K]` (packed for vLLM's skinny
    int4 GEMV), made at its first use (the profile run, so its memory is
    counted) and quantized in row chunks to bound the fp32 temporary.

    None while a CUDA graph is captured without a cached copy: the quantization
    would run inside the graph on every replay, and the copy it builds belongs
    to the capture's private pool, so it must not be cached. The callers fall
    back to the fork's path for that capture."""
    entry = _W4_COPIES.get(base.data_ptr())
    if entry is not None:
        return entry
    if torch.cuda.is_current_stream_capturing():
        return None
    from strix_vllm.linear import pack_skinny_int4
    from vllm.utils.platform_utils import num_compute_units

    n, k = base.shape
    q = torch.empty((n, k), dtype=torch.int32, device=base.device)
    scale = torch.empty((n, k // _W4_GROUP), dtype=base.dtype, device=base.device)
    for r0 in range(0, n, 16384):
        wf = base[r0 : r0 + 16384].float().view(-1, k // _W4_GROUP, _W4_GROUP)
        s = (wf.abs().amax(-1) / 7.0).to(base.dtype)
        s = torch.where(s == 0, torch.ones_like(s), s)
        q[r0 : r0 + 16384] = (
            torch.round(wf / s.float()[..., None]).clamp(-8, 7).view(-1, k) + 8
        ).to(torch.int32)
        scale[r0 : r0 + 16384] = s
    entry = (pack_skinny_int4(q), scale, num_compute_units())
    del q
    _W4_COPIES[base.data_ptr()] = entry
    return entry
