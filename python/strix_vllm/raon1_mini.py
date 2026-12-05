# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini (the strix-vllm fork's `vllm.models.raon1_mini`) on gfx1151.

- `raon1_moe`: `Raon1MiniMoE.forward` (routed experts, MXFP8, top-6,
  SiTU-GLU caps 4 / 25, plus the shared expert). Up to 64 tokens
  (`raon1_route`): `raon1_mini_kernels` routes in one launch, runs the
  experts on `strix::raon_moe_mxfp8_decode` (`raon1_moe_hip`: w13 with the
  SiTU in its epilogue, then w2, each touched expert read once for the
  tokens routed to it) and one combine; without that op, up to 16 tokens on
  per-(token, slot) Triton GEMVs. Larger batches: the fork's routing and layout
  (`Raon1MiniMoE.route`) on the Inkling2 expert kernels of `inkling2_moe`
  (`strix::mxfp8_moe_wmma` from 64-row token tiles, else the Triton GEMV /
  grouped kernels). Routing weights apply after w2 in fp32 either way, as in
  the fork and the checkpoint; the combine also adds the shared expert's
  output and, inside the fused residual below, the reasoning-effort steering,
  each rounded to bf16 where the fork's torch ops round them.
  Where both expert paths apply, the batch shape picks (`moe_prefer_gemv`):
  single-request decode (GEMV_DECODE_MAX_TOKENS: 1 token, 23.21 vs
  23.62 ms/step at 2k in the served model) and small verify batches of
  several requests (<= 8 tokens) take the Triton GEMVs; plain decode of
  several requests (the GEMVs lost at 4: 44.15 vs 43.78 ms/step), one
  request's verify tokens (they share experts) and everything else take the
  HIP kernel. The shape comes from the
  forward context's attention metadata (host counts, fixed per captured
  graph), never from routing data.
  `STRIX_DISABLE=raon1_route` keeps the fork's routing and layout at decode;
  `STRIX_DISABLE=raon1_moe_hip` keeps the Triton GEMVs (<= 16 tokens).
- `raon1_moe_ktile`: after loading, the routed experts are repacked in place
  into the K-tile-major layout of `raon1_moe_layout` (each 128-row x 64-byte
  tile contiguous) when every expert path that can run reads it: the WMMA
  prefill, the HIP decode kernel and the Triton GEMVs do, the Inkling 2
  kernels and the fork's path do not (`raon1_moe_layout.wanted`; with
  `raon1_moe_prefill` or `raon1_moe` off the experts stay in rows). The gate
  above has its own thresholds for that layout's HIP kernel.
- `mhc`: the 4-stream Raon_mHC residual on `strix::mhc_*_bf16`: each site's
  route (selector GEMV, RMS, sigmoid, chart), aggregate and RMSNorm in one
  launch at decode (two in prefill), and the mix of a site fused with the
  next site's route, across layer boundaries (`Raon1MiniModel.forward`).
  The carriers the DFlash 2 draft reads (aux hidden states) are tapped at
  the same layer boundaries as the fork's forward. Verify batches (up to
  64 rows) take the one-launch path.
- `raon1_rda_vscale`: the RDA write-gate value scale (the fork's
  `rda_value_scale` and `_scale_v`) as one Triton launch each.
- `raon1_kda_decode`: the RDA recurrence at decode and verify (the fork's
  `kda_decode` / `kda_verify`: `_scale_v` in place, Kimi's Triton
  recurrence, an output copy) as one `strix::kda_decode_bf16` launch with the
  v scale folded in, writing the layer's output buffer directly.
- `gdn_conv`: the RDA prefill conv (one packed q|k|v call, bf16 weights) on
  `strix::gdn_causal_conv1d`, through the same wrapper as Qwen GDN.
- `rms_norm_gated`: the RDA output norm is vLLM's RMSNormGated (sigmoid),
  which `norm.py` swaps for `gdn_gated_rmsnorm_h128_bf16` on every model.

STRIX_DISABLE=all (or the names above) keeps the fork's own code.
"""

from __future__ import annotations

import torch

from strix_vllm import disabled

# Saved before the swaps: the fork's own forwards (fallbacks).
_FORK: dict[str, object] = {}
_ONES: dict[tuple[int, torch.device], torch.Tensor] = {}
_MHC_COUNTERS: dict[torch.device, torch.Tensor] = {}
MHC_STREAMS = 4
MHC_COEF = 2 * MHC_STREAMS + MHC_STREAMS * MHC_STREAMS
# The fused decode site handles up to this many tokens per launch with one
# counter each (csrc/mhc/mhc_bf16.hip kFusedMaxTokens).
_MHC_FUSED_MAX_TOKENS = 64


def _log_once(msg: str, *args) -> None:
    from vllm.logger import init_logger

    init_logger(f"vllm.{__name__}").info_once(msg, *args)


def _ones(rows: int, device: torch.device) -> torch.Tensor:
    """fp32 ones [rows] (the SwiGLU's gamma when weights apply after w2);
    never written, so one per size."""
    t = _ONES.get((rows, device))
    if t is None:
        t = _ONES[(rows, device)] = torch.ones(rows, dtype=torch.float32, device=device)
    return t


def _is_padding():
    from vllm import envs
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        return get_forward_context().is_padding
    return None


def _routed_layout(self, x: torch.Tensor):
    """The fork's routing and layout on the libstrix expert kernels: (down
    [rows, H], src2dst [T * K], weights [T, K])."""
    from strix_vllm.inkling2_moe import (
        FUSED_SWIGLU,
        _copy_rows_kernel,
        _expert_gemm,
        _swiglu_wmma_ok,
        gemm_nvfp4_swiglu,
        swiglu_bf16,
    )

    experts = self.experts
    plan = experts.plan(x.shape[0])
    routing = self.route(x, plan.tile, plan.max_ctas)
    tiles = routing.tiles
    # Weights apply after w2 (the combine): the SwiGLU's gamma is 1.
    ones = _ones(plan.rows, x.device)
    if FUSED_SWIGLU and _swiglu_wmma_ok(experts, plan):
        activated = gemm_nvfp4_swiglu(x, experts, tiles, plan, ones, routing.row_token)
    else:
        tokens, hidden = x.shape
        values = torch.empty((plan.rows, hidden), dtype=x.dtype, device=x.device)
        head = 1 << (hidden.bit_length() - 1)
        _copy_rows_kernel[(tokens, experts.topk)](
            x,
            routing.src2dst,
            values,
            H=hidden,
            TOPK=experts.topk,
            HEAD=head,
            TAIL=hidden - head,
            num_warps=2,
        )
        gate_up = _expert_gemm(experts, values, "w13", tiles, plan)
        del values
        activated = swiglu_bf16(
            gate_up,
            ones,
            experts.gate_cap,
            experts.up_cap,
            (routing.rows, tiles[2 * plan.max_ctas + 2 :]),
            plan.tile,
        )
        del gate_up
    down = _expert_gemm(experts, activated, "w2", tiles, plan)
    return down, routing.src2dst, routing.weights


_routed_layout_inkling = _routed_layout


# Batch shapes on the Triton GEMVs rather than raon_moe_mxfp8_decode: plain
# decode up to this many tokens, and verify batches of two or more requests up
# to GEMV_VERIFY_MAX_TOKENS. In the served model (hot_ab, raon-1-mini) the
# GEMVs win at 1 sequence (23.21 vs 23.62 ms/step at 2k) and lose at 4
# (44.15 vs 43.78 ms), unlike the isolated kernel bench.
GEMV_DECODE_MAX_TOKENS = 1
GEMV_VERIFY_MAX_TOKENS = 8
# The same with the experts in the ktile layout (raon1_moe_layout), whose
# HIP kernel stages and multiplies only an expert pass's own tokens: verify
# batches of several requests take it too (the round-7 kernel lost 2x4 to the
# GEMVs by 2 %, 1598 vs 1562 us per layer). Not yet measured in the served
# model: hot_candidates/raon_moe_ktile.py sweeps decode_max / verify_max.
GEMV_DECODE_MAX_TOKENS_KTILE = 1
GEMV_VERIFY_MAX_TOKENS_KTILE = 0
# Tokens an expert pass of raon_moe_mxfp8_decode reads at most in plain
# decode (one token per request, which share experts only by chance) and in
# verify batches; raon1_mini_kernels.expert_tb caps both at 8.
HIP_DECODE_TB_CAP = 8
HIP_VERIFY_TB_CAP = 8
# Cached per forward pass in the ForwardContext's additional_kwargs.
_SHAPE_KEY = "strix_raon_decode_shape"


def decode_shape() -> tuple[int, int] | None:
    """(requests, query tokens per request) of a decode-only uniform batch,
    from the MLA layers' metadata in the forward context (host counts, the
    same for every replay of a captured graph); None for mixed or unknown
    batches."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    ctx = get_forward_context()
    cache = getattr(ctx, "additional_kwargs", None)
    if isinstance(cache, dict) and _SHAPE_KEY in cache:
        return cache[_SHAPE_KEY]
    metas = ctx.attn_metadata
    shape = None
    # A list is microbatches (no single shape).
    for md in metas.values() if isinstance(metas, dict) else ():
        nd = getattr(md, "num_decodes", None)
        ndt = getattr(md, "num_decode_tokens", None)
        npf = getattr(md, "num_prefills", None)
        if getattr(md, "decode", None) is None or None in (nd, ndt, npf):
            continue
        if npf == 0 and nd > 0 and ndt % nd == 0:
            shape = (int(nd), int(ndt // nd))
        break
    if isinstance(cache, dict):
        cache[_SHAPE_KEY] = shape
    return shape


def moe_prefer_gemv(tokens: int, ktile: bool = False) -> bool:
    """Whether a batch of `tokens` that both expert paths take runs faster on
    the Triton GEMVs (see the module docstring); `ktile`: the experts are in
    the ktile layout (raon1_moe_layout, the other HIP kernel)."""
    shape = decode_shape()
    if shape is None:
        return False
    reqs, qlen = shape
    if reqs * qlen != tokens:  # padded or partial: keep the HIP kernel
        return False
    dmax, vmax = (
        (GEMV_DECODE_MAX_TOKENS_KTILE, GEMV_VERIFY_MAX_TOKENS_KTILE)
        if ktile
        else (GEMV_DECODE_MAX_TOKENS, GEMV_VERIFY_MAX_TOKENS)
    )
    if qlen == 1:
        return tokens <= dmax
    return reqs >= 2 and tokens <= vmax


def hip_tb(tokens: int) -> int:
    """Token width of a raon_moe_mxfp8_decode expert pass for this batch:
    plain decode capped at HIP_DECODE_TB_CAP, other batches at
    HIP_VERIFY_TB_CAP (host shapes only)."""
    from strix_vllm import raon1_mini_kernels as K

    shape = decode_shape()
    plain = shape is not None and shape[1] == 1 and shape[0] == tokens
    return K.expert_tb(tokens, HIP_DECODE_TB_CAP if plain else HIP_VERIFY_TB_CAP)


def _no_shared_late(moe, x):
    return None


# Hook for batches past the decode paths (> HIP_MAX_TOKENS and GEMV_MAX_TOKENS
# rows): `shared_late(moe, x)` may start the shared expert elsewhere and
# return a function that finishes it after the routed experts are enqueued
# (strix_vllm.raon1_npu: its gate_up on the NPU while the GPU runs the routed
# experts), or None to compute it first as usual. Replaced only with
# STRIX_ENABLE=npu.
shared_late = _no_shared_late


def moe_forward(self, x: torch.Tensor, alpha: float = 0.0) -> torch.Tensor:
    """`Raon1MiniMoE.forward` on the libstrix kernels, plus `alpha` times the
    layer's steering vector (0: none, the fork's layer adds it)."""
    from strix_vllm import raon1_mini_kernels as K
    from strix_vllm import raon1_moe_layout as layout

    x = x.contiguous()
    experts, gate = self.experts, self.gate
    ktile = layout.is_ktile(experts)
    topk = experts.topk
    late = None
    if (
        shared_late is not _no_shared_late
        and self.shared_experts is not None
        and x.shape[0] > max(K.HIP_MAX_TOKENS, K.GEMV_MAX_TOKENS)
    ):
        late = shared_late(self, x)
    shared = None
    if self.shared_experts is not None and late is None:
        shared = self.shared_experts(x)
    steer = self.reasoning_effort_steering if alpha else None
    tokens = x.shape[0]
    route = (
        not disabled("raon1_route")
        and gate.renormalize
        and K.route_decode_ok(tokens, topk, gate.weight)
    )
    gemv = route and tokens <= K.GEMV_MAX_TOKENS and K.expert_gemv_ok(experts)
    if (
        route
        and tokens <= K.HIP_MAX_TOKENS
        and x.data_ptr() % 16 == 0
        and K.hip_experts_ok(experts)
        and not (gemv and moe_prefer_gemv(tokens, ktile))
    ):
        _log_once(
            "libstrix: Raon1MiniMoE <= %d tokens -> strix route + "
            "raon_moe_mxfp8_decode (HIP)",
            K.HIP_MAX_TOKENS,
        )
        ids, weights = K.route_decode(
            x,
            gate.weight,
            gate.e_score_correction_bias,
            topk,
            gate.route_scale,
            _is_padding(),
        )
        tb = hip_tb(tokens)
        act = K.expert_mxfp8(
            x,
            ids,
            layout.weight(experts, "w13_weight"),
            experts.w13_weight_scale,
            topk,
            tb,
            caps=(float(experts.gate_cap), float(experts.up_cap)),
        )
        down = K.expert_mxfp8(
            act, ids, layout.weight(experts, "w2_weight"), experts.w2_weight_scale, 1, tb
        )
        return K.combine(down, ids, weights, topk, True, shared, steer, alpha)
    if gemv:
        if K.hip_experts_ok(experts):
            _log_once(
                "libstrix: Raon1MiniMoE plain decode <= %d tokens (verify of >= 2 "
                "requests <= %d) -> strix route + GEMV",
                GEMV_DECODE_MAX_TOKENS_KTILE if ktile else GEMV_DECODE_MAX_TOKENS,
                GEMV_VERIFY_MAX_TOKENS_KTILE if ktile else GEMV_VERIFY_MAX_TOKENS,
            )
        else:
            _log_once(
                "libstrix: Raon1MiniMoE <= %d tokens -> strix route + GEMV",
                K.GEMV_MAX_TOKENS,
            )
        ids, weights = K.route_decode(
            x,
            gate.weight,
            gate.e_score_correction_bias,
            topk,
            gate.route_scale,
            _is_padding(),
        )
        act = K.expert_gemv(
            x,
            ids,
            layout.weight(experts, "w13_weight"),
            experts.w13_weight_scale,
            topk,
            gather=True,
            caps=(float(experts.gate_cap), float(experts.up_cap)),
        )
        down = K.expert_gemv(
            act,
            ids,
            layout.weight(experts, "w2_weight"),
            experts.w2_weight_scale,
            topk,
            gather=False,
        )
        return K.combine(down, ids, weights, topk, True, shared, steer, alpha)
    _log_once("libstrix: Raon1MiniMoE -> fork routing + strix experts")
    # raon1_prefill.routed_layout when swapped in (it reads ktile experts);
    # this module's Inkling path reads rows only.
    if ktile and _routed_layout is _routed_layout_inkling:
        raise RuntimeError("Raon-1-mini experts are ktile but the WMMA routed layout is off")
    down, src2dst, weights = _routed_layout(self, x)
    if late is not None:
        shared = late()
    return K.combine(
        down, src2dst, weights.reshape(-1), topk, False, shared, steer, alpha
    )


# ------------------------------------------------------------------- mHC


def _mhc_counters(device: torch.device) -> torch.Tensor:
    t = _MHC_COUNTERS.get(device)
    if t is None:
        t = _MHC_COUNTERS[device] = torch.zeros(
            _MHC_FUSED_MAX_TOKENS, dtype=torch.int32, device=device
        )
    return t


def mhc_params(site) -> torch.Tensor:
    """fp32 [64]: row_scale, bias, gamma, 1 - gamma, Helmert Q, chart B of a
    `RaonMHC` site (built once, after loading)."""
    p = getattr(site, "_strix_mhc_params", None)
    if p is None:
        gamma = torch.sigmoid(site.eta.float()).reshape(1)
        p = torch.cat(
            [
                site.row_scale.float(),
                site.bias.float(),
                gamma,
                1.0 - gamma,
                site.helmert.float().reshape(-1),
                site.chart_b.float().reshape(-1),
            ]
        ).contiguous()
        site._strix_mhc_params = p
    return p


def _norm_weight(norm) -> torch.Tensor:
    w = getattr(norm, "_strix_w32", None)
    if w is None:
        w = norm._strix_w32 = norm.weight.float().contiguous()
    return w


def mhc_pre(stream: torch.Tensor, site, norm) -> tuple[torch.Tensor, torch.Tensor]:
    """(coef [T, 24], branch_in [T, C]) of `site` on `stream` [T, 4, C]."""
    tokens, _, hidden = stream.shape
    branch_in = stream.new_empty((tokens, hidden))
    coef = torch.empty((tokens, MHC_COEF), dtype=torch.float32, device=stream.device)
    torch.ops.strix.mhc_pre_bf16(
        branch_in,
        coef,
        stream,
        site.phi,
        mhc_params(site),
        _norm_weight(norm),
        _mhc_counters(stream.device),
        site.eps,
        norm.eps,
        site.post_factor,
    )
    return coef, branch_in


def mhc_post_pre(
    stream: torch.Tensor, branch_out: torch.Tensor, coef_in: torch.Tensor, site, norm
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix of the previous site, then `mhc_pre` of `site`: (new stream, coef,
    branch_in)."""
    tokens, _, hidden = stream.shape
    new_stream = torch.empty_like(stream)
    branch_in = stream.new_empty((tokens, hidden))
    coef = torch.empty((tokens, MHC_COEF), dtype=torch.float32, device=stream.device)
    torch.ops.strix.mhc_post_pre_bf16(
        new_stream,
        branch_in,
        coef,
        stream,
        branch_out.contiguous(),
        coef_in,
        site.phi,
        mhc_params(site),
        _norm_weight(norm),
        _mhc_counters(stream.device),
        site.eps,
        norm.eps,
        site.post_factor,
    )
    return new_stream, coef, branch_in


def mhc_post(stream: torch.Tensor, branch_out: torch.Tensor, coef_in: torch.Tensor):
    new_stream = torch.empty_like(stream)
    torch.ops.strix.mhc_post_bf16(new_stream, stream, branch_out.contiguous(), coef_in)
    return new_stream


def mhc_ok(model, stream: torch.Tensor) -> bool:
    """Whether the fused sites take this model and batch."""
    _, n, hidden = stream.shape
    site = model.layers[0].self_attn_raon_mhc
    return (
        n == MHC_STREAMS
        and stream.dtype == torch.bfloat16
        and hidden % 256 == 0
        and hidden <= 4096
        and site.phi.dtype == torch.bfloat16
        and tuple(site.phi.shape) == (2 * n + (n - 1) ** 2, n * hidden)
    )


def _mlp_branch(layer, x: torch.Tensor) -> torch.Tensor:
    """The layer's MLP / MoE output, steering included."""
    if not layer.is_moe:
        return layer.mlp(x)
    moe = layer.moe
    if "moe" in _FORK:  # the raon1_moe swap folds the steering in
        return moe_forward(moe, x, layer.effort_alpha)
    out = moe(x)
    if layer.effort_alpha:
        c = moe.reasoning_effort_steering
        out = (out.float() + layer.effort_alpha * c).to(out.dtype)
    return out


def model_forward(self, input_ids, positions, inputs_embeds=None):
    """`Raon1MiniModel.forward` with the fused residual sites. The DFlash 2
    taps are the fork's: aux id `L` is the bf16 carrier [T, 4, C] after layer
    `L - 1` (0: the embedding), flattened stream-major, in id order."""
    if inputs_embeds is None:
        inputs_embeds = self.embed_input_ids(input_ids)
    n = self.num_streams
    stream = inputs_embeds.unsqueeze(1).expand(-1, n, -1).contiguous()
    if not mhc_ok(self, stream):
        _log_once("libstrix: Raon_mHC -> fork (geometry)")
        return _FORK["model"](self, input_ids, positions, inputs_embeds)
    _log_once("libstrix: Raon_mHC -> strix mhc_bf16")
    layers = self.layers
    aux: list[torch.Tensor] = []
    first = layers[0]
    coef, branch_in = mhc_pre(stream, first.self_attn_raon_mhc, first.input_layernorm)
    for idx, layer in enumerate(layers):
        if idx in self.aux_hidden_state_layers:
            aux.append(stream.flatten(1))
        branch_out = layer.self_attn(hidden_states=branch_in, positions=positions)
        stream, coef, branch_in = mhc_post_pre(
            stream,
            branch_out,
            coef,
            layer.mlp_raon_mhc,
            layer.post_attention_layernorm,
        )
        branch_out = _mlp_branch(layer, branch_in)
        if idx + 1 < len(layers):
            nxt = layers[idx + 1]
            stream, coef, branch_in = mhc_post_pre(
                stream, branch_out, coef, nxt.self_attn_raon_mhc, nxt.input_layernorm
            )
        else:
            stream = mhc_post(stream, branch_out, coef)
    if len(layers) in self.aux_hidden_state_layers:
        aux.append(stream.flatten(1))
    hidden = self.norm(stream.float().mean(1).to(stream.dtype))
    if self.aux_hidden_state_layers:
        return hidden, aux
    return hidden


def _wrap_rda_vscale(rda) -> None:
    """The RDA write-gate value scale (`rda_value_scale`, `_scale_v`, module
    globals of the fork's rda.py) as one Triton launch each."""
    fork_scale, fork_scale_v = rda.rda_value_scale, rda._scale_v

    def rda_value_scale(beta_raw, w_raw):
        from strix_vllm import raon1_mini_kernels as K

        if (
            not (K.rda_ok(beta_raw) and K.rda_ok(w_raw))
            or beta_raw.shape != w_raw.shape
        ):
            return fork_scale(beta_raw, w_raw)
        _log_once("libstrix: RDA value scale -> strix (Triton)")
        return K.rda_value_scale(beta_raw, w_raw)

    def scale_v(v, scale, head_dim):
        from strix_vllm import raon1_mini_kernels as K

        if not (
            K.rda_ok(v)
            and scale.dim() == 2
            and scale.stride(-1) == 1
            and scale.dtype == torch.float32
            and head_dim & (head_dim - 1) == 0
            and v.shape[1] == scale.shape[1] * head_dim
        ):
            return fork_scale_v(v, scale, head_dim)
        return K.rda_scale_v(v, scale, head_dim)

    rda.rda_value_scale = rda_value_scale
    rda._scale_v = scale_v


def _kda_common_ok(mixed_qkv, v_scale, raw_g, raw_beta, A_log, dt_bias, lower_bound,
                   state, head_dim) -> bool:
    """The shapes `strix::kda_decode_bf16` takes (the fork's RDA decode /
    verify arguments, before any copy)."""
    if head_dim != 128 or lower_bound is None or state.dim() != 4:
        return False
    tokens = mixed_qkv.shape[0]
    heads = state.shape[1]
    return (
        tokens >= 1
        and mixed_qkv.dtype == torch.bfloat16
        and mixed_qkv.dim() == 2
        and mixed_qkv.stride(1) == 1
        and mixed_qkv.shape[1] == 3 * heads * 128
        and raw_g.dtype == torch.bfloat16
        and tuple(raw_g.shape) == (1, tokens, heads, 128)
        and raw_g.stride(3) == 1
        and raw_g.stride(2) == 128
        and raw_beta.dtype == torch.bfloat16
        and tuple(raw_beta.shape) == (1, tokens, heads)
        and raw_beta.stride(2) == 1
        and v_scale.dtype == torch.float32
        and tuple(v_scale.shape) == (tokens, heads)
        and v_scale.stride(1) == 1
        and A_log.dtype == torch.float32
        and A_log.numel() == heads
        and A_log.is_contiguous()
        and dt_bias.dtype == torch.float32
        and dt_bias.numel() == heads * 128
        and dt_bias.is_contiguous()
        and state.dtype in (torch.float32, torch.bfloat16)
        and tuple(state.shape[2:]) == (128, 128)
        and state.stride(3) == 1
        and state.stride(2) == 128
        and state.stride(1) == 128 * 128
    )


def _kda_out(out, tokens, heads, like):
    if out is not None and out.is_contiguous() and tuple(out.shape) == (1, tokens, heads, 128):
        return out
    return like.new_empty((1, tokens, heads, 128))


def _wrap_kda_decode(rda) -> None:
    """The RDA recurrence at decode and verify (`kda_decode`, `kda_verify`,
    module globals of the fork's rda.py) on `strix::kda_decode_bf16`, the v
    scale folded in (the fork scales v in place first, then runs Kimi's
    Triton recurrence and copies the output)."""
    fork_decode, fork_verify = rda.kda_decode, rda.kda_verify
    _FORK["kda_decode"], _FORK["kda_verify"] = fork_decode, fork_verify

    def kda_decode(mixed_qkv, v_scale, raw_g, raw_beta, A_log, dt_bias, lower_bound,
                   state, state_indices, head_dim, out=None):
        if not (
            _kda_common_ok(mixed_qkv, v_scale, raw_g, raw_beta, A_log, dt_bias,
                           lower_bound, state, head_dim)
            and state_indices.dim() == 1
            and state_indices.dtype == torch.int32
            and state_indices.stride(0) == 1
            and state_indices.numel() >= mixed_qkv.shape[0]
        ):
            _log_once("libstrix: RDA decode recurrence -> fork Triton (shapes)")
            return fork_decode(mixed_qkv, v_scale, raw_g, raw_beta, A_log, dt_bias,
                               lower_bound, state, state_indices, head_dim, out=out)
        _log_once("libstrix: RDA decode recurrence -> strix kda_decode_bf16")
        tokens, heads = mixed_qkv.shape[0], state.shape[1]
        o = _kda_out(out, tokens, heads, mixed_qkv)
        torch.ops.strix.kda_decode_bf16(
            o[0], mixed_qkv, raw_g[0].reshape(tokens, heads * 128), raw_beta[0],
            v_scale, A_log, dt_bias, state, state_indices, None, None,
            head_dim**-0.5, float(lower_bound),
        )
        if out is not None and o is not out:
            out.copy_(o)
            return out
        return o

    def kda_verify(mixed_qkv, v_scale, raw_g, raw_beta, A_log, dt_bias, lower_bound,
                   state, cu_seqlens, state_indices, num_accepted_tokens, head_dim,
                   out=None):
        if not (
            _kda_common_ok(mixed_qkv, v_scale, raw_g, raw_beta, A_log, dt_bias,
                           lower_bound, state, head_dim)
            and state_indices.dim() == 2
            and state_indices.shape[1] <= 8
            and state_indices.dtype == torch.int32
            and state_indices.stride(1) == 1
            and cu_seqlens.dtype == torch.int32
            and cu_seqlens.is_contiguous()
            and cu_seqlens.numel() == state_indices.shape[0] + 1
            and num_accepted_tokens is not None
            and num_accepted_tokens.dtype == torch.int32
            and num_accepted_tokens.is_contiguous()
            and num_accepted_tokens.numel() >= state_indices.shape[0]
        ):
            _log_once("libstrix: RDA verify recurrence -> fork Triton (shapes)")
            return fork_verify(mixed_qkv, v_scale, raw_g, raw_beta, A_log, dt_bias,
                               lower_bound, state, cu_seqlens, state_indices,
                               num_accepted_tokens, head_dim, out=out)
        _log_once("libstrix: RDA verify recurrence -> strix kda_decode_bf16")
        tokens, heads = mixed_qkv.shape[0], state.shape[1]
        o = _kda_out(out, tokens, heads, mixed_qkv)
        torch.ops.strix.kda_decode_bf16(
            o[0], mixed_qkv, raw_g[0].reshape(tokens, heads * 128), raw_beta[0],
            v_scale, A_log, dt_bias, state, state_indices, cu_seqlens,
            num_accepted_tokens, head_dim**-0.5, float(lower_bound),
        )
        if out is not None and o is not out:
            out.copy_(o)
            return out
        return o

    rda.kda_decode = kda_decode
    rda.kda_verify = kda_verify


def _has_op(name: str) -> bool:
    try:
        getattr(torch.ops.strix, name)
    except (AttributeError, RuntimeError):
        return False
    return True


def _has_mhc_ops() -> bool:
    try:
        torch.ops.strix.mhc_post_pre_bf16  # noqa: B018
    except (AttributeError, RuntimeError):
        return False
    return True


def load_weights(self, weights):
    """`Raon1MiniForCausalLM.load_weights`, then the routed experts repacked
    into the ktile layout where every expert path reads it
    (raon1_moe_layout.wanted). The fork's loader writes checkpoint rows, so
    experts already in ktile (a reload) go back to rows first."""
    from strix_vllm import raon1_moe_layout as layout

    experts = layout.find_experts(self)
    for ex in experts:
        layout.restore(ex)
    loaded = _FORK["load_weights"](self, weights)
    packed = 0
    for ex in experts:
        if layout.wanted(ex):
            layout.repack(ex)
            packed += 1
    if packed:
        torch.cuda.empty_cache()  # the repack's per-chunk scratch
        _log_once(
            "libstrix: Raon-1-mini routed experts -> ktile layout (%d of %d layers)",
            packed,
            len(experts),
        )
    return loaded


def register() -> None:
    try:
        from vllm.models.raon1_mini.amd import model, moe, rda
    except ImportError:
        return
    if not disabled("raon1_moe"):
        _FORK["moe"] = moe.Raon1MiniMoE.forward
        moe.Raon1MiniMoE.forward = moe_forward
        if not disabled("raon1_moe_ktile") and hasattr(model.Raon1MiniForCausalLM, "load_weights"):
            _FORK["load_weights"] = model.Raon1MiniForCausalLM.load_weights
            model.Raon1MiniForCausalLM.load_weights = load_weights
    if not disabled("mhc") and _has_mhc_ops():
        _FORK["model"] = model.Raon1MiniModel.forward
        model.Raon1MiniModel.forward = model_forward
    if not disabled("raon1_rda_vscale"):
        _wrap_rda_vscale(rda)
    if (
        not disabled("raon1_kda_decode")
        and _has_op("kda_decode_bf16")
        and hasattr(rda, "kda_decode")
        and hasattr(rda, "kda_verify")
    ):
        _wrap_kda_decode(rda)
    if not disabled("gdn_conv"):
        from strix_vllm.gdn import _wrap_conv

        rda.causal_conv1d_fn = _wrap_conv(rda.causal_conv1d_fn)
