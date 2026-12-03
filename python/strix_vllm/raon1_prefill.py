# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini prefill on gfx1151: the MLA prefill attention, the RDA
(Kimi Delta Attention) chunk scan and the routed experts.

- `mla_prefill`: `mla_prefill_attention`, the module-level function behind the
  strix-vllm fork's Triton MLA prefill backend
  (`vllm/v1/attention/backends/mla/prefill/triton_prefill.py`, the ROCm
  fallback when neither AITER nor flash-attn is there), on
  `strix::mla_prefill_bf16`: the new tokens (causal) and every context chunk
  (non-causal, with the LSE the context merge takes). Other geometries (head
  dims other than 192 / 128, fp16 / fp8, unaligned rows) keep the Triton
  kernel. The backend class stays the fork's, so the context gather, the
  kv_b up-projection and merge_attn_states are unchanged.
- `kda_chunk`: `chunk_kda_with_fused_gate`, a module global of the fork's
  `vllm/models/raon1_mini/amd/rda.py` (Kimi's Triton chunk KDA: gate + cumsum,
  intra-chunk solve, w / u, the state recurrence, the output: eight Triton
  launches, a memset and a host sync for the chunk indices), on
  `strix::kda_chunk_fwd_k128_v128_c64_bf16` (two launches, no host sync):
  same gate, l2 norm, initial / final state and prefix-cache checkpoint.
  Anything else (no lower bound, head dims other than 128, fp16) keeps Kimi's.
  The fork's `chunk_rda` (the RDA prefill call: v scaled by the write gate,
  then the chunk KDA) runs as the same two launches with v read raw and the
  scale applied in the prep kernel, so the separate v-scale launch and its
  copy of v go away (forks without `chunk_rda` scale v first).

- `raon1_moe_prefill`: the routed experts of `raon1_moe` (`raon1_mini.
  _routed_layout`: the fork's routing and layout, then Inkling 2's
  `mxfp8_moe_wmma` from 64-row token tiles) on `strix::raon_moe_mxfp8_wmma`,
  a Raon-only copy of that kernel: 16-row tiles past an expert block's rows
  skipped, the SiTU output handed to w2 as fp16 (the same bf16-rounded
  values). Same routing, layout, gamma 1 and combine; batches on smaller
  token tiles keep the Inkling path. With the experts in the ktile layout
  (`raon1_moe_layout`, repacked only when every expert path is a plugin path
  that reads it) the kernel reads the 5-D view and every batch here is laid
  out on tiles of at least 64 rows (the Inkling path reads rows).

STRIX_DISABLE=mla_prefill / kda_chunk / raon1_moe_prefill (or all) keeps the
fork's kernels (for the experts: the Inkling 2 kernels).
"""

from __future__ import annotations

import torch

from strix_vllm import disabled

_FORK: dict[str, object] = {}


def _log_once(msg: str, *args) -> None:
    from vllm.logger import init_logger

    # info_once keys on the arguments: pass unhashable ones (lists, dicts) as text.
    args = tuple(a if isinstance(a, (str, int, float, bool, tuple, type(None))) else str(a)
                 for a in args)
    init_logger(f"vllm.{__name__}").info_once(msg, *args)


def _rows_ok(t: torch.Tensor, dim: int) -> bool:
    """bf16 [T, H, dim] with a contiguous last dim and 16-byte aligned rows."""
    return (
        t.dtype == torch.bfloat16
        and t.dim() == 3
        and t.size(2) == dim
        and t.stride(2) == 1
        and t.stride(0) % 8 == 0
        and t.stride(1) % 8 == 0
        and t.data_ptr() % 16 == 0
    )


def _has_op(name: str) -> bool:
    try:
        getattr(torch.ops.strix, name)
    except (AttributeError, RuntimeError):
        return False
    return True


# ------------------------------------------------------------- MLA prefill


def mla_ok(q, k, v, out, causal: bool) -> bool:
    import strix

    heads = q.size(1) if q.dim() == 3 else -1
    if not (
        _rows_ok(q, q.size(-1))
        and _rows_ok(k, k.size(-1))
        and _rows_ok(v, v.size(-1))
        and k.size(1) == heads
        and v.size(1) == heads
        and k.size(0) == v.size(0)
        and (out is None or (_rows_ok(out, v.size(-1)) and out.shape == (q.size(0), heads, v.size(-1))))
    ):
        return False
    return (
        strix.select(
            "mla_prefill",
            qk_head_dim=q.size(-1),
            v_head_dim=v.size(-1),
            gqa=1,
            dtype="bf16",
            causal=bool(causal),
            paged=False,
        )
        is not None
    )


def _wrap_mla(tp) -> None:
    fork = tp.mla_prefill_attention
    _FORK["mla"] = fork

    def mla_prefill_attention(
        q, k, v, q_cu_seqlens, k_cu_seqlens, max_q_len, scale, causal, return_lse, out=None
    ):
        if not mla_ok(q, k, v, out, causal):
            _log_once(
                "libstrix: MLA prefill -> fork Triton (q %s %s, k %s, v %s %s)",
                tuple(q.shape),
                q.dtype,
                tuple(k.shape),
                tuple(v.shape),
                v.stride(),
            )
            return fork(
                q, k, v, q_cu_seqlens, k_cu_seqlens, max_q_len, scale, causal, return_lse, out
            )
        import strix

        _log_once("libstrix: MLA prefill -> strix mla_prefill_bf16")
        return strix.mla_prefill(
            q, k, v, q_cu_seqlens, k_cu_seqlens, scale, causal, return_lse, out
        )

    tp.mla_prefill_attention = mla_prefill_attention


# ---------------------------------------------------------------- KDA chunk


def kda_ok(q, k, v, raw_g, raw_beta, A_log, g_bias, initial_state, lower_bound,
           use_l2norm, cu_seqlens, checkpoint_state, checkpoint_offsets, extra) -> bool:
    import strix

    if not (
        use_l2norm
        and lower_bound is not None
        and cu_seqlens is not None
        and initial_state is not None
        and g_bias is not None
        and not extra
        and q.dim() == 4
        and q.size(0) == 1
        and k.shape == q.shape
        and v.shape == q.shape
        and raw_g.shape == q.shape
        and raw_g.dtype == torch.bfloat16
        and raw_g.stride(-1) == 1
        and raw_beta.dim() == 3
        and raw_beta.shape == q.shape[:3]
        and raw_beta.dtype == torch.bfloat16
        and A_log.dtype == torch.float32
        and A_log.numel() == q.size(2)
        and g_bias.numel() == q.size(2) * q.size(3)
        and all(_rows_ok(t[0], 128) for t in (q, k, v))
        and initial_state.dtype in (torch.float32, torch.bfloat16)
        and initial_state.shape == (cu_seqlens.numel() - 1, q.size(2), 128, 128)
        and (checkpoint_state is None) == (checkpoint_offsets is None)
        and (
            checkpoint_state is None
            or (
                checkpoint_state.dtype == initial_state.dtype
                and checkpoint_state.is_contiguous()
                and checkpoint_state.shape == initial_state.shape
            )
        )
    ):
        return False
    state = "fp32" if initial_state.dtype == torch.float32 else "bf16"
    return (
        strix.select(
            "kda_chunk",
            head_k=q.size(-1),
            head_v=v.size(-1),
            chunk=64,
            dtype="bf16",
            l2norm_in_kernel=True,
            lower_bound=True,
            state_dtype=state,
        )
        is not None
    )


def _wrap_kda(rda) -> None:
    fork = rda.chunk_kda_with_fused_gate
    _FORK["kda"] = fork

    def chunk_kda_with_fused_gate(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        g_bias,
        scale=None,
        initial_state=None,
        output_final_state=False,
        lower_bound=None,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_offsets=None,
        checkpoint_state=None,
        checkpoint_offsets=None,
        **kwargs,
    ):
        if not kda_ok(
            q, k, v, raw_g, raw_beta, A_log, g_bias, initial_state, lower_bound,
            use_qk_l2norm_in_kernel, cu_seqlens, checkpoint_state, checkpoint_offsets,
            kwargs,
        ):
            _log_once(
                "libstrix: RDA chunk KDA -> fork Triton (q %s %s, l2norm %s, "
                "lower bound %s, state %s, extra %s)",
                tuple(q.shape),
                q.dtype,
                use_qk_l2norm_in_kernel,
                lower_bound,
                None if initial_state is None else initial_state.dtype,
                sorted(kwargs),
            )
            return fork(
                q, k, v, raw_g, raw_beta, A_log, g_bias, scale=scale,
                initial_state=initial_state, output_final_state=output_final_state,
                lower_bound=lower_bound, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets, checkpoint_state=checkpoint_state,
                checkpoint_offsets=checkpoint_offsets, **kwargs,
            )
        import strix

        _log_once("libstrix: RDA chunk KDA -> strix kda_chunk_fwd_k128_v128_c64_bf16")
        o, final_state = strix.kda_chunk_fwd(
            q[0],
            k[0],
            v[0],
            raw_g[0],
            raw_beta[0],
            A_log,
            g_bias,
            lower_bound,
            initial_state,
            cu_seqlens,
            scale=scale,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
        )
        return o[None], final_state if output_final_state else None

    rda.chunk_kda_with_fused_gate = chunk_kda_with_fused_gate


def _wrap_chunk_rda(rda) -> None:
    fork = rda.chunk_rda
    _FORK["chunk_rda"] = fork

    def chunk_rda(q, k, v, v_scale, **kwargs):
        kw = dict(kwargs)
        raw_g, raw_beta = kw.pop("raw_g"), kw.pop("raw_beta")
        A_log, g_bias = kw.pop("A_log"), kw.pop("g_bias")
        scale = kw.pop("scale", None)
        initial_state = kw.pop("initial_state", None)
        output_final_state = kw.pop("output_final_state", False)
        lower_bound = kw.pop("lower_bound", None)
        l2norm = kw.pop("use_qk_l2norm_in_kernel", False)
        cu_seqlens = kw.pop("cu_seqlens", None)
        checkpoint_state = kw.pop("checkpoint_state", None)
        checkpoint_offsets = kw.pop("checkpoint_offsets", None)
        for unused in ("chunk_indices", "chunk_offsets"):
            if kw.get(unused, 0) is None:
                kw.pop(unused)
        if not (
            v_scale.dtype == torch.float32
            and v_scale.dim() == 2
            and q.dim() == 4
            and v_scale.shape == q.shape[1:3]
            and kda_ok(
                q, k, v, raw_g, raw_beta, A_log, g_bias, initial_state, lower_bound,
                l2norm, cu_seqlens, checkpoint_state, checkpoint_offsets, kw,
            )
        ):
            return fork(q, k, v, v_scale, **kwargs)
        import strix

        _log_once("libstrix: RDA chunk KDA (v scale fused) -> strix kda_chunk_fwd")
        o, final_state = strix.kda_chunk_fwd(
            q[0],
            k[0],
            v[0],
            raw_g[0],
            raw_beta[0],
            A_log,
            g_bias,
            lower_bound,
            initial_state,
            cu_seqlens,
            scale=scale,
            v_scale=v_scale,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
        )
        return o[None], final_state if output_final_state else None

    rda.chunk_rda = chunk_rda


# ------------------------------------------------------- routed experts


def _moe_prefill_select(tile: int) -> bool:
    import strix

    return (
        strix.select(
            "raon1_moe_prefill",
            dtype=torch.bfloat16,
            weight_dtype=torch.float8_e4m3fn,
            weight_bits=8,
            quant="mxfp8",
            group_size=32,
            swiglu=True,
            tile_rows=tile,
        )
        is not None
    )


def moe_prefill_static_ok(experts) -> bool:
    """The weight conditions of `raon_moe_mxfp8_wmma` (any token tile >= 64)."""
    from strix_vllm.inkling2_moe import _mxfp8_scales_ok

    w13, w2 = experts.w13_weight, experts.w2_weight
    if getattr(experts, "nvfp4", False) or w13.element_size() != 1 or w2.element_size() != 1:
        return False
    shapes_ok = all(
        w.dim() == 3 and w.shape[1] % 128 == 0 and w.shape[2] % 64 == 0 for w in (w13, w2)
    )
    return (
        shapes_ok
        and w2.shape[2] * 2 == w13.shape[1]
        and _mxfp8_scales_ok(experts.w13_weight_scale)
        and _mxfp8_scales_ok(experts.w2_weight_scale)
        and _moe_prefill_select(64)
    )


def moe_prefill_ok(experts, plan) -> bool:
    return plan.tile >= 64 and moe_prefill_static_ok(experts) and _moe_prefill_select(plan.tile)


# Token tile of the routing layout for ktile experts (raon1_moe_layout): the
# WMMA kernel is their only consumer past the decode paths, and it takes
# tiles of 64 rows or more; the fork plans 16 / 32 below 385 tokens.
KTILE_MIN_TILE = 64


def _plan(experts, tokens: int, ktile: bool):
    plan = experts.plan(tokens)
    if ktile and plan.tile < KTILE_MIN_TILE:
        from vllm.models.inkling2.amd.ops import triton_bmm

        plan = triton_bmm.expert_plan(tokens, experts.topk, experts.num_experts, KTILE_MIN_TILE)
    return plan


def routed_layout(self, x: torch.Tensor):
    """`raon1_mini._routed_layout` on `strix::raon_moe_mxfp8_wmma`: (down
    [rows, H] bf16, src2dst [T * K], weights [T, K])."""
    from strix_vllm import raon1_moe_layout as layout
    from strix_vllm.raon1_mini import _ones

    experts = self.experts
    ktile = layout.is_ktile(experts)
    plan = _plan(experts, x.shape[0], ktile)
    if not moe_prefill_ok(experts, plan):
        if ktile:  # the Inkling path reads rows
            raise RuntimeError(
                f"Raon-1-mini experts are in the ktile layout but raon_moe_mxfp8_wmma "
                f"refuses them (tile {plan.tile})"
            )
        return _FORK["routed_layout"](self, x)
    _log_once(
        "libstrix: Raon1MiniMoE experts -> strix raon_moe_mxfp8_wmma (%s weights)",
        "ktile" if ktile else "row",
    )
    routing = self.route(x, plan.tile, plan.max_ctas)
    tiles = routing.tiles
    w13, w2 = layout.weight(experts, "w13_weight"), layout.weight(experts, "w2_weight")
    # Weights apply after w2 (the combine): the SiTU's gamma is 1.
    inter, hidden = experts.w2_weight.shape[2], experts.w2_weight.shape[1]
    act = torch.empty((plan.rows, inter), dtype=torch.float16, device=x.device)
    torch.ops.strix.raon_moe_mxfp8_wmma(
        act,
        x,
        w13,
        experts.w13_weight_scale,
        tiles,
        plan.max_ctas,
        plan.tile,
        _ones(plan.rows, x.device),
        float(experts.gate_cap or 0.0),
        float(experts.up_cap or 0.0),
        routing.row_token,
    )
    down = torch.empty((plan.rows, hidden), dtype=torch.bfloat16, device=x.device)
    torch.ops.strix.raon_moe_mxfp8_wmma(
        down, act, w2, experts.w2_weight_scale, tiles, plan.max_ctas, plan.tile
    )
    return down, routing.src2dst, routing.weights


def register() -> None:
    if not disabled("mla_prefill") and _has_op("mla_prefill_bf16"):
        try:
            from vllm.v1.attention.backends.mla.prefill import triton_prefill
        except ImportError:
            triton_prefill = None
        if triton_prefill is not None and hasattr(triton_prefill, "mla_prefill_attention"):
            _wrap_mla(triton_prefill)
    if not disabled("kda_chunk") and _has_op("kda_chunk_fwd_k128_v128_c64_bf16"):
        try:
            from vllm.models.raon1_mini.amd import rda
        except ImportError:
            rda = None
        if rda is not None and hasattr(rda, "chunk_kda_with_fused_gate"):
            _wrap_kda(rda)
        if rda is not None and hasattr(rda, "chunk_rda"):
            _wrap_chunk_rda(rda)
    if not disabled("raon1_moe_prefill") and _has_op("raon_moe_mxfp8_wmma"):
        from strix_vllm import raon1_mini

        if "routed_layout" not in _FORK:
            _FORK["routed_layout"] = raon1_mini._routed_layout
            raon1_mini._routed_layout = routed_layout
