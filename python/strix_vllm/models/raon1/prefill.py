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

- `raon1_moe_prefill`: the routed experts of `raon1_moe` (`raon1_prefill`:
  large-T HIP routing `strix::raon_route_layout` replacing PyTorch/Triton
  `self.route`, then `strix::raon_moe_mxfp8_wmma` with `BM=64/128/256`,
  `64x32` wave tiles, and fp16 `x16` activations; `STRIX_ENABLE=raon1_moe_combine`
  opts into the fused `w2` combine epilogue). With the experts in the ktile
  layout (`raon1_moe_layout`, repacked only when every expert path is a plugin
  path that reads it) the kernel reads the 5-D view and every batch here is
  laid out on tiles of at least 64 rows.

STRIX_DISABLE=mla_prefill / kda_chunk / raon1_moe_prefill /
raon1_prefill_route (or all) keeps the fork's kernels (for the experts: the
Inkling 2 kernels / `self.route`).
"""

from __future__ import annotations

import os

import torch

from strix_vllm import _env_names, disabled

_FORK: dict[str, object] = {}
_HIP_WS: dict[torch.device, torch.Tensor] = {}
_HIP_COUNTS: dict[tuple[int, torch.device], torch.Tensor] = {}
_IDENTITY_SEL: dict[tuple[int, torch.device], torch.Tensor] = {}
_HIP_WS_INTS = 1024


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
        if v_scale.dtype == torch.bfloat16:
            v_scale = rda.rda_value_scale(raw_beta[0], v_scale)
            kwargs["raw_g"] = raw_g
            kwargs["raw_beta"] = raw_beta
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
    from strix_vllm.moe import _mxfp8_scales_ok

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


def _hip_ws(device: torch.device) -> torch.Tensor:
    t = _HIP_WS.get(device)
    if t is None:
        t = torch.zeros(_HIP_WS_INTS, dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _HIP_WS[device] = t
    return t


def _hip_counts(num_local: int, device: torch.device) -> torch.Tensor:
    key = (num_local, device)
    t = _HIP_COUNTS.get(key)
    if t is None:
        t = torch.zeros(num_local, dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _HIP_COUNTS[key] = t
    return t


def _identity_sel(tokens: int, device: torch.device) -> torch.Tensor:
    key = (tokens, device)
    t = _IDENTITY_SEL.get(key)
    if t is None:
        t = torch.zeros(tokens, dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _IDENTITY_SEL[key] = t
    return t


def _wmma_v2_ok() -> bool:
    """Whether `torch.ops.strix.raon_moe_mxfp8_wmma` exposes the v2 arguments
    (cfg, comb_acc, comb_row_token, ws, shared, steer, alpha)."""
    try:
        op = torch.ops.strix.raon_moe_mxfp8_wmma
        overload = getattr(op, "default", None)
        if overload is not None and hasattr(overload, "_schema"):
            return len(overload._schema.arguments) >= 18
        schemas = getattr(op, "_schemas", None)
        if schemas:
            return len(next(iter(schemas.values())).arguments) >= 18
    except Exception:
        pass
    return False


def _wmma_cfg() -> int:
    try:
        v = int(os.environ.get("STRIX_RAON_MOE_CFG", "") or "0")
    except ValueError:
        return 0
    return v if 0 <= v <= 4 else 0


def prefill_route_ok(self, x: torch.Tensor, plan) -> bool:
    """Whether `strix::raon_route_layout` takes this prefill router call."""
    if disabled("raon1_prefill_route") or disabled("raon1_route"):
        return False
    if not _has_op("raon_route_layout"):
        return False
    gate = getattr(self, "gate", None)
    if gate is None:
        return False
    bias = getattr(gate, "e_score_correction_bias", None)
    gw = getattr(gate, "weight", None)
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.dim() != 2
        or x.stride(1) != 1
        or x.stride(0) % 8 != 0
        or x.data_ptr() % 16 != 0
    ):
        return False
    if (
        gw is None
        or not gw.is_cuda
        or gw.dtype != torch.bfloat16
        or not gw.is_contiguous()
        or gw.dim() != 2
        or gw.data_ptr() % 16 != 0
        or gw.size(1) != x.size(1)
    ):
        return False
    tokens, hidden = x.shape
    experts = gw.size(0)
    topk = int(getattr(gate, "topk", 0))
    return (
        tokens >= 1
        and plan.max_ctas >= 1
        and 1 <= topk <= 8
        and topk <= experts
        and (experts <= 256 if tokens <= 64 else experts <= 128)
        and hidden >= 16
        and hidden % 16 == 0
        and (tokens <= 64 or hidden <= 4096)
        and bias is not None
        and bias.dtype == torch.float32
        and bias.is_contiguous()
        and bias.numel() == experts
    )


def _route_prefill(self, x: torch.Tensor, plan, need_x16: bool):
    """`(routing, x16)`: `strix::raon_route_layout` when eligible, else `self.route`."""
    if not prefill_route_ok(self, x, plan):
        return self.route(x, plan.tile, plan.max_ctas), None
    from strix_vllm.models.raon1.mini import _is_padding
    from vllm.models.raon1_mini.amd.ops.moe import RaonRouting

    _log_once("libstrix: Raon1MiniMoE prefill route -> strix::raon_route_layout")
    gate, experts = self.gate, self.experts
    tokens, hidden = x.shape
    topk = int(gate.topk)
    device = x.device
    src2dst = torch.empty(tokens * topk, dtype=torch.int32, device=device)
    gammas = torch.empty(plan.rows, dtype=torch.float32, device=device)
    rows = torch.empty(tokens * topk, dtype=torch.int32, device=device)
    tiles = torch.empty(2 * plan.max_ctas + 3, dtype=torch.int32, device=device)
    row_token = torch.empty(plan.rows, dtype=torch.int32, device=device)
    weights = torch.empty((tokens, topk), dtype=torch.float32, device=device)
    x16 = torch.empty((tokens, hidden), dtype=torch.float16, device=device) if need_x16 else None
    bounds = getattr(experts, "expert_bounds", None)
    counts = getattr(experts, "counts", None)
    if counts is None or counts.numel() < 1:
        counts = _hip_counts(experts.num_experts, device)
    torch.ops.strix.raon_route_layout(
        src2dst,
        gammas,
        rows,
        tiles,
        row_token,
        weights,
        _hip_ws(device),
        counts,
        x,
        gate.weight,
        gate.e_score_correction_bias,
        bounds,
        _is_padding(),
        x16,
        None,
        topk,
        float(gate.route_scale),
        bool(getattr(gate, "renormalize", True)),
        plan.tile,
        plan.max_ctas,
    )
    return RaonRouting(src2dst, gammas, rows, tiles, row_token, weights), x16


def _combine_enabled() -> bool:
    """Fused w2 combine is opt-in (STRIX_ENABLE=raon1_moe_combine)."""
    return "raon1_moe_combine" in _env_names("STRIX_ENABLE") and not disabled("raon1_moe_combine")


def moe_combine_ok(experts, tokens: int) -> bool:
    """Whether `strix::raon_moe_mxfp8_wmma` can fuse w2's combine epilogue."""
    return (
        _combine_enabled()
        and _wmma_v2_ok()
        and 1 <= tokens <= (1 << 26)
        and experts.w2_weight.shape[1] // 128 <= 64
    )


def _run_routed_experts(
    self,
    x: torch.Tensor,
    plan,
    ktile: bool,
    shared: torch.Tensor | None = None,
    steer: torch.Tensor | None = None,
    alpha: float = 0.0,
    combine: bool = False,
):
    from strix_vllm.models.raon1 import moe_layout as layout
    from strix_vllm.models.raon1.mini import _ones

    experts = self.experts
    v2 = _wmma_v2_ok()
    routing, x16 = _route_prefill(
        self, x, plan, need_x16=v2 and not disabled("raon1_prefill_x16")
    )
    act_in = x16 if x16 is not None else x
    tiles = routing.tiles
    w13, w2 = layout.weight(experts, "w13_weight"), layout.weight(experts, "w2_weight")
    # Weights apply after w2 (the combine): the SiTU's gamma is 1.
    inter, hidden = experts.w2_weight.shape[2], experts.w2_weight.shape[1]
    act = torch.empty((plan.rows, inter), dtype=torch.float16, device=x.device)
    cfg = _wmma_cfg()
    if v2:
        torch.ops.strix.raon_moe_mxfp8_wmma(
            act,
            act_in,
            w13,
            experts.w13_weight_scale,
            tiles,
            plan.max_ctas,
            plan.tile,
            _ones(plan.rows, x.device),
            float(experts.gate_cap or 0.0),
            float(experts.up_cap or 0.0),
            routing.row_token,
            cfg,
        )
    else:
        torch.ops.strix.raon_moe_mxfp8_wmma(
            act,
            act_in,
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
    if combine:
        tokens = x.shape[0]
        if shared is not None and (
            shared.stride(1) != 1 or shared.stride(0) % 8 != 0 or shared.data_ptr() % 16 != 0
        ):
            shared = shared.contiguous()
        if steer is not None and alpha and (not steer.is_contiguous() or steer.data_ptr() % 16 != 0):
            steer = steer.contiguous()
        comb_acc = torch.zeros((tokens, hidden), dtype=torch.float32, device=x.device)
        out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=x.device)
        torch.ops.strix.raon_moe_mxfp8_wmma(
            out,
            act,
            w2,
            experts.w2_weight_scale,
            tiles,
            plan.max_ctas,
            plan.tile,
            routing.gammas,
            0.0,
            0.0,
            None,
            cfg,
            comb_acc,
            routing.row_token,
            _hip_ws(x.device),
            shared,
            steer if alpha else None,
            float(alpha),
        )
        return out, routing
    down = torch.empty((plan.rows, hidden), dtype=torch.bfloat16, device=x.device)
    if v2:
        torch.ops.strix.raon_moe_mxfp8_wmma(
            down, act, w2, experts.w2_weight_scale, tiles, plan.max_ctas, plan.tile,
            None, 0.0, 0.0, None, cfg,
        )
    else:
        torch.ops.strix.raon_moe_mxfp8_wmma(
            down, act, w2, experts.w2_weight_scale, tiles, plan.max_ctas, plan.tile
        )
    return down, routing


def routed_layout(self, x: torch.Tensor):
    """`raon1_mini._routed_layout` on `strix::raon_moe_mxfp8_wmma`: (down
    [rows, H] bf16, src2dst [T * K], weights [T, K])."""
    from strix_vllm.models.raon1 import moe_layout as layout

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
    down, routing = _run_routed_experts(self, x, plan, ktile, combine=False)
    return down, routing.src2dst, routing.weights


def moe_forward(self, x: torch.Tensor, alpha: float = 0.0) -> torch.Tensor:
    """`raon1_mini.moe_forward` for prefill batches on `raon_route_layout` +
    `raon_moe_mxfp8_wmma` with fused `w2` combine."""
    from strix_vllm.models.raon1 import kernels as K
    from strix_vllm.models.raon1 import mini as raon1_mini
    from strix_vllm.models.raon1 import moe_layout as layout

    x = x.contiguous()
    tokens = x.shape[0]
    if (
        tokens <= K.HIP_MAX_TOKENS
        or not _combine_enabled()
        or not _wmma_v2_ok()
    ):
        return _FORK["moe_forward"](self, x, alpha)
    experts = self.experts
    ktile = layout.is_ktile(experts)
    plan = _plan(experts, tokens, ktile)
    if not (moe_prefill_ok(experts, plan) and moe_combine_ok(experts, tokens)):
        if ktile and not moe_prefill_ok(experts, plan):
            raise RuntimeError(
                f"Raon-1-mini experts are in the ktile layout but raon_moe_mxfp8_wmma "
                f"refuses them (tile {plan.tile})"
            )
        return _FORK["moe_forward"](self, x, alpha)
    steer = self.reasoning_effort_steering if alpha else None
    if steer is not None and alpha and steer.dtype not in (torch.bfloat16, torch.float32):
        return _FORK["moe_forward"](self, x, alpha)
    late = None
    if (
        raon1_mini.shared_late is not raon1_mini._no_shared_late
        and self.shared_experts is not None
    ):
        late = raon1_mini.shared_late(self, x)
    shared = None
    if self.shared_experts is not None and late is None:
        shared = self.shared_experts(x)
    _log_once(
        "libstrix: Raon1MiniMoE prefill -> strix raon_moe_mxfp8_wmma fused combine (%s weights)",
        "ktile" if ktile else "row",
    )
    if late is None:
        out, _ = _run_routed_experts(
            self, x, plan, ktile, shared=shared, steer=steer, alpha=float(alpha), combine=True
        )
        return out
    out, _ = _run_routed_experts(
        self, x, plan, ktile, shared=None, steer=None, alpha=0.0, combine=True
    )
    shared = late()
    return raon1_mini._combine(
        out,
        _identity_sel(tokens, x.device),
        raon1_mini._ones(tokens, x.device),
        1,
        True,
        shared,
        steer,
        alpha,
    )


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
        from strix_vllm.models.raon1 import mini as raon1_mini

        if "routed_layout" not in _FORK:
            _FORK["routed_layout"] = raon1_mini._routed_layout
            raon1_mini._routed_layout = routed_layout
        if "moe" in raon1_mini._FORK and "moe_forward" not in _FORK and _combine_enabled():
            _FORK["moe_forward"] = raon1_mini.moe_forward
            raon1_mini.moe_forward = moe_forward
            try:
                from vllm.models.raon1_mini.amd import moe

                if moe.Raon1MiniMoE.forward is _FORK["moe_forward"]:
                    moe.Raon1MiniMoE.forward = moe_forward
            except ImportError:
                pass
