# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini (the strix-vllm fork's `vllm.models.raon1_mini`) on gfx1151.

- `raon1_moe`: `Raon1MiniMoE.forward` (routed experts, MXFP8, top-6,
  SiTU-GLU caps 4 / 25, plus the shared expert). Up to 64 tokens on ktile
  experts (`raon1_moe_sweep`, on by default): route, routed experts and
  combine in one op, `strix::raon_moe_decode` (`_moe_sweep`). Without it
  (`STRIX_DISABLE=raon1_moe_sweep`), or for experts it does not take, up to
  64 tokens (`raon1_route`): `raon1_mini_kernels` routes in one launch, runs the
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


_routed_layout = None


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


def hip_tb(tokens: int) -> int:
    """Token width of a raon_moe_mxfp8_decode expert pass for this batch:
    plain decode capped at HIP_DECODE_TB_CAP, other batches at
    HIP_VERIFY_TB_CAP (host shapes only)."""
    from strix_vllm.models.raon1 import kernels as K

    shape = decode_shape()
    plain = shape is not None and shape[1] == 1 and shape[0] == tokens
    return K.expert_tb(tokens, HIP_DECODE_TB_CAP if plain else HIP_VERIFY_TB_CAP)


def _no_shared_late(moe, x):
    return None


# Hook for batches past the decode path (> HIP_MAX_TOKENS rows):
# `shared_late(moe, x)` may start the shared expert elsewhere and
# return a function that finishes it after the routed experts are enqueued
# (strix_vllm.models.raon1.npu: its gate_up on the NPU while the GPU runs the routed
# experts), or None to compute it first as usual. Replaced only with
# STRIX_ENABLE=npu.
shared_late = _no_shared_late


def _route_pt(x: torch.Tensor, gate, topk: int, is_padding: torch.Tensor | None):
    logits = x.float() @ gate.weight.float().t()
    keys = torch.sigmoid(logits) + gate.e_score_correction_bias.float()
    _, idx = torch.topk(keys, topk, dim=-1)
    scores = torch.sigmoid(logits.gather(-1, idx))
    weights = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) * float(gate.route_scale)
    ids = idx.to(torch.int32)
    if is_padding is not None:
        ids = torch.where(is_padding[: x.shape[0], None] == 0, ids, -1)
    return ids.reshape(-1), weights.reshape(-1)


def _combine_pt(down, sel, weights, topk, identity, shared, steer, alpha):
    tokens = weights.numel() // topk
    hidden = down.shape[1]
    out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=down.device)
    if tokens == 0:
        return out
    sel_m = sel.view(tokens, topk)
    if identity:
        rows = down[: tokens * topk].view(tokens, topk, hidden)
    else:
        safe = sel_m.clamp_min(0).long()
        rows = down[safe]
    rows = torch.where(sel_m.unsqueeze(-1) >= 0, rows.float(), 0.0)
    out = (rows * weights.view(tokens, topk, 1)).sum(dim=1).to(torch.bfloat16)
    if shared is not None:
        out = (out.float() + shared.float()).to(torch.bfloat16)
    if steer is not None and alpha != 0.0:
        out = (out.float() + float(alpha) * steer.float()).to(torch.bfloat16)
    return out


def _route(x, gate, topk):
    """Expert ids and weights of a <= 64-token batch on `strix::raon_route_bf16`
    (with a PyTorch reference fallback when HIP route is off)."""
    from strix_vllm.models.raon1 import kernels as K

    bias = gate.e_score_correction_bias
    pad = _is_padding()
    if x.is_cuda and K.opt_in("raon1_route_hip") and K.hip_route_ok(x, gate.weight, bias):
        _log_once("libstrix: Raon1MiniMoE route -> strix::raon_route_bf16 (HIP)")
        return K.route_hip(x, gate.weight, bias, topk, gate.route_scale, pad)
    return _route_pt(x, gate, topk, pad)


def _combine(down, sel, weights, topk, identity, shared, steer, alpha):
    """Weighted combine on `strix::raon_combine_bf16` (with a PyTorch
    fallback when HIP combine is off)."""
    from strix_vllm.models.raon1 import kernels as K

    if (
        down.is_cuda
        and K.opt_in("raon1_combine_hip")
        and K._has_op("raon_combine_bf16")
        and down.stride(-1) == 1
        and (steer is None or not alpha or steer.dtype in (torch.bfloat16, torch.float32))
    ):
        _log_once("libstrix: Raon1MiniMoE combine -> strix::raon_combine_bf16 (HIP)")
        return K.combine_hip(down, sel, weights, topk, identity, shared, steer, alpha)
    return _combine_pt(down, sel, weights, topk, identity, shared, steer, alpha)


_CU: list[int] = []


def _cu_count() -> int:
    if not _CU:
        from vllm.utils.platform_utils import num_compute_units

        _CU.append(int(num_compute_units()))
    return _CU[0]


def _moe_sweep(self, x: torch.Tensor, alpha: float):
    """The MoE of a <= 64-token batch on strix::raon_moe_decode (HIP route,
    sweep experts, combine; raon1_moe_sweep, on by default), or None when the
    batch or the experts do not fit (the caller takes its usual path). By
    default (`raon1_shared_stream`, on with `raon1_moe_sweep`) the shared expert
    runs on vLLM's aux stream while the route and the routed experts run on
    this one."""
    from strix_vllm.models.raon1 import kernels as K
    from strix_vllm.models.raon1 import moe_layout as layout

    experts, gate = self.experts, self.gate
    tokens, topk = x.shape[0], experts.topk
    # On by default: every batch passes here first, so the cheap host checks
    # come before anything that reads the layer's tensors.
    if not (
        x.is_cuda
        and 1 <= tokens <= K.HIP_MAX_TOKENS
        and gate.renormalize
        and not disabled("raon1_route")
        and topk <= 8
        and tokens * topk <= K.SWEEP_MAX_SLOTS
        and K.sweep_ok(experts)
    ):
        return None
    bias = gate.e_score_correction_bias
    if not K.hip_route_ok(x, gate.weight, bias):
        return None
    steer = self.reasoning_effort_steering if alpha else None
    if steer is not None and steer.dtype not in (torch.bfloat16, torch.float32):
        return None
    tb = hip_tb(tokens)
    if tokens > 8 and K.opt_in("raon1_verify_grouped"):
        shape = decode_shape()
        if shape is not None and shape[1] > 1:
            tb = 16  # w13; the family op and expert_sweep keep w2 at 8
    w13 = layout.weight(experts, "w13_weight")
    w2 = layout.weight(experts, "w2_weight")
    caps = (float(experts.gate_cap), float(experts.up_cap))
    stream = None
    if self.shared_experts is not None and K.opt_in("raon1_shared_stream"):
        from vllm.utils.torch_utils import aux_stream

        stream = aux_stream()
    if stream is None:
        _log_once(
            "libstrix: Raon1MiniMoE <= %d tokens -> strix::raon_moe_decode (HIP route, "
            "sweep experts, combine)",
            K.HIP_MAX_TOKENS,
        )
        shared = self.shared_experts(x) if self.shared_experts is not None else None
        return torch.ops.strix.raon_moe_decode(
            x, gate.weight, bias, _is_padding(), w13, experts.w13_weight_scale, w2,
            experts.w2_weight_scale, shared, steer, K.hip_counters(x.device), topk,
            float(gate.route_scale), caps[0], caps[1], float(alpha), tb, _cu_count(),
        )
    _log_once(
        "libstrix: Raon1MiniMoE <= %d tokens -> HIP route + sweep experts, shared expert "
        "on the aux stream",
        K.HIP_MAX_TOKENS,
    )
    main = torch.cuda.current_stream()
    ready, done = _stream_events()
    ready.record(main)
    with torch.cuda.stream(stream):
        ready.wait(stream)
        shared = self.shared_experts(x)
        done.record(stream)
    ids, weights = K.route_hip(x, gate.weight, bias, topk, gate.route_scale, _is_padding())
    act = K.expert_sweep(x, ids, w13, experts.w13_weight_scale, topk, tb, _cu_count(), caps)
    down = K.expert_sweep(act, ids, w2, experts.w2_weight_scale, 1, tb, _cu_count())
    done.wait(main)
    # `shared` lives in the aux stream's pool and is read here; the next layer
    # makes the aux stream wait for this stream (`ready`) before it allocates
    # again, so no record_stream (vLLM's shared-expert overlap does the same).
    return K.combine_hip(down, ids, weights, topk, True, shared, steer, alpha)


_EVENTS: list = []


def _stream_events():
    if not _EVENTS:
        _EVENTS.extend((torch.cuda.Event(), torch.cuda.Event()))
    return _EVENTS[0], _EVENTS[1]


def moe_forward(self, x: torch.Tensor, alpha: float = 0.0) -> torch.Tensor:
    """`Raon1MiniMoE.forward` on the libstrix HIP kernels, plus `alpha` times the
    layer's steering vector (0: none, the fork's layer adds it)."""
    from strix_vllm.models.raon1 import kernels as K
    from strix_vllm.models.raon1 import moe_layout as layout

    if getattr(self, "is_ct", False):
        # compressed-tensors (GSQ) experts: the MXFP8 HIP paths would misread
        # the packed int32 weights. Run the W4A16 HIP decode when its shapes
        # fit and it is enabled (on by default; STRIX_DISABLE=raon1_moe_w4_hip
        # keeps the fork path; v1 tb caps), else the fork's Triton W4A16
        # grouped GEMM, with the steering vector applied as usual either way.
        experts, gate = self.experts, self.gate
        tokens, topk = x.shape[0], experts.topk
        xc = x.contiguous()
        use_w4 = (
            K.opt_in("raon1_moe_w4_hip")
            and not disabled("raon1_route")
            and gate.renormalize
            and 1 <= tokens <= K.HIP_MAX_TOKENS
            and topk <= 8
            and gate.weight.shape[0] <= 4096
            and gate.weight.dtype == torch.bfloat16
            and xc.dtype == torch.bfloat16
            and xc.is_cuda
            and xc.data_ptr() % 16 == 0
            and K.w4_experts_ok(experts)
        )
        use_w8 = (
            not use_w4
            and K.opt_in("raon1_moe_w8_hip")
            and not disabled("raon1_route")
            and gate.renormalize
            and 1 <= tokens <= K.HIP_MAX_TOKENS
            and topk <= 8
            and gate.weight.shape[0] <= 4096
            and gate.weight.dtype == torch.bfloat16
            and xc.dtype == torch.bfloat16
            and xc.is_cuda
            and xc.data_ptr() % 16 == 0
            and K.w8_ct_experts_ok(experts)
        )
        if use_w4 or use_w8:
            steer = self.reasoning_effort_steering if alpha else None
            tb = hip_tb(tokens)
            # At <= 4 tokens (b=1 decode / DFlash2 n=1 verify), w13 keeps 2
            # WG/CU occupancy at tb <= 2; from 5 tokens on, tb=4 merges shared
            # experts without TB=8's I-cache/VGPR overhead.
            tb13 = min(tb, 2) if tokens <= 4 else min(tb, 4)
            tb2 = min(tb, 4)
            stream = None
            if self.shared_experts is not None and K.opt_in("raon1_shared_stream"):
                from vllm.utils.torch_utils import aux_stream

                stream = aux_stream()
            tag = "CT W4A16" if use_w4 else "CT W8A16"
            op_name = "raon_moe_w4_decode" if use_w4 else "raon_moe_w8_decode"
            if stream is None:
                _log_once(
                    "libstrix: Raon1MiniMoE (%s) <= %d tokens -> strix route + "
                    "%s (HIP)",
                    tag,
                    K.HIP_MAX_TOKENS,
                    op_name,
                )
                shared = self.shared_experts(xc) if self.shared_experts is not None else None
            else:
                _log_once(
                    "libstrix: Raon1MiniMoE (%s) <= %d tokens -> strix route + "
                    "%s (HIP), shared expert on the aux stream",
                    tag,
                    K.HIP_MAX_TOKENS,
                    op_name,
                )
                main = torch.cuda.current_stream()
                ready, done = _stream_events()
                ready.record(main)
                with torch.cuda.stream(stream):
                    ready.wait(stream)
                    shared = self.shared_experts(xc)
                    done.record(stream)
            ids, weights = _route(xc, gate, topk)
            expert_fn = K.expert_w4 if use_w4 else K.expert_w8_ct
            act = expert_fn(
                xc,
                ids,
                experts.w13_weight,
                experts.w13_weight_scale,
                topk,
                tb13,
                caps=(float(experts.gate_cap), float(experts.up_cap)),
            )
            down = expert_fn(
                act, ids, experts.w2_weight, experts.w2_weight_scale, 1, tb2
            )
            if stream is not None:
                done.wait(main)
            return _combine(down, ids, weights, topk, True, shared, steer, alpha)
        # CT prefill v2 (WMMA GEMMs): fork eager router + vLLM moe_align layout
        # + strix::moe_gemm_w4a16 grouped WMMA GEMMs (w13, w2; the packed int32
        # weights view as the uint8 [E,N,K/2] layout the kernel expects) + the
        # bit-exact HIP SiTU + HIP combine (identity=True: the GEMMs write C at
        # c[sid], the original token-slot order). On by default;
        # STRIX_DISABLE=raon1_ct_prefill_wmma falls back to the Triton-GEMM
        # quick-win path below. Padding tokens (spec verify) get zero router
        # weights, as vLLM does, so they contribute nothing.
        if (
            tokens > K.HIP_MAX_TOKENS
            and K.opt_in("raon1_ct_prefill_wmma")
            and xc.dtype == torch.bfloat16
            and xc.is_cuda
            and xc.data_ptr() % 16 == 0
            and K.w4_experts_shape_ok(experts)
            and K._has_op("moe_gemm_w4a16")
            and K._has_op("moe_wna16_blocks")
            and K._has_op("raon_situ_glu_interleaved")
        ):
            from vllm import envs
            from vllm.forward_context import (
                get_forward_context,
                is_forward_context_available,
            )
            from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
                moe_align_block_size,
            )
            from vllm.models.raon1_mini.amd.ops.moe import select_experts

            _log_once(
                "libstrix: Raon1MiniMoE (CT W4A16) > %d tokens -> moe_align + "
                "moe_gemm_w4a16 WMMA GEMMs + HIP SiTU / combine",
                K.HIP_MAX_TOKENS,
            )
            late = None
            if (
                shared_late is not _no_shared_late
                and self.shared_experts is not None
                and tokens > K.HIP_MAX_TOKENS
            ):
                late = shared_late(self, xc)
            top, weights = select_experts(
                xc,
                gate.weight_f32,
                gate.e_score_correction_bias,
                topk,
                gate.renormalize,
                gate.route_scale,
            )
            is_padding = None
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                is_padding = get_forward_context().is_padding
            if is_padding is not None:
                weights = weights.masked_fill(is_padding[:tokens, None], 0.0)
            e = experts.w13_weight.shape[0]
            n13 = experts.w13_weight.shape[1]
            bm, bn13 = torch.ops.strix.moe_wna16_blocks(tokens, n13, 2560)
            srt, eid, npost = moe_align_block_size(top, bm, e)
            gate_up = torch.empty(
                (tokens * topk, n13), dtype=torch.bfloat16, device=xc.device
            )
            torch.ops.strix.moe_gemm_w4a16(
                gate_up,
                xc,
                experts.w13_weight.view(torch.uint8),
                experts.w13_weight_scale,
                srt,
                eid,
                npost,
                None,
                topk,
                bm,
                bn13,
            )
            act = K.situ_prefill_hip(
                gate_up, float(experts.gate_cap), float(experts.up_cap)
            )
            del gate_up
            _, bn2 = torch.ops.strix.moe_wna16_blocks(tokens, 2560, 1088)
            down = torch.empty(
                (tokens * topk, 2560), dtype=torch.bfloat16, device=xc.device
            )
            torch.ops.strix.moe_gemm_w4a16(
                down,
                act,
                experts.w2_weight.view(torch.uint8),
                experts.w2_weight_scale,
                srt,
                eid,
                npost,
                None,
                1,
                bm,
                bn2,
            )
            shared = None
            if late is not None:
                shared = late()
            elif self.shared_experts is not None:
                shared = self.shared_experts(xc)
            steer = self.reasoning_effort_steering if alpha else None
            return _combine(
                down,
                top.to(torch.int32).reshape(-1).contiguous(),
                weights.reshape(-1).contiguous(),
                topk,
                True,
                shared,
                steer,
                alpha,
            )

        # CT prefill fallback (more than HIP_MAX_TOKENS tokens, when the W4 WMMA
        # path above is disabled or the layer is promoted CT W8A16): the fork's
        # tiled layout, router and Triton W4A16 / CT W8A16 grouped GEMMs, but
        # the SiTU-GLU on strix::raon_situ_glu_interleaved (bit for bit the
        # fork's eager fp32 chain) and the weighted combine on
        # strix::raon_combine_bf16 with identity=False, plus NPU shared_late
        # overlap. On by default; STRIX_DISABLE=raon1_ct_prefill_hip keeps the
        # fork's eager pointwise chain end to end.
        ct_prefill_w4 = K.w4_experts_shape_ok(experts)
        ct_prefill_w8 = not ct_prefill_w4 and K.w8_ct_experts_shape_ok(experts)
        if (
            tokens > K.HIP_MAX_TOKENS
            and K.opt_in("raon1_ct_prefill_hip")
            and xc.dtype == torch.bfloat16
            and xc.is_cuda
            and xc.data_ptr() % 16 == 0
            and (ct_prefill_w4 or ct_prefill_w8)
            and K._has_op("raon_situ_glu_interleaved")
        ):
            from vllm.models.raon1_mini.amd.ops.moe import (
                ct_w8a16_grouped_gemm,
                w4a16_grouped_gemm,
            )

            gemm_fn = w4a16_grouped_gemm if ct_prefill_w4 else ct_w8a16_grouped_gemm
            group_size = getattr(experts, "group_size", 32)
            tag = "CT W4A16" if ct_prefill_w4 else "CT W8A16"
            _log_once(
                "libstrix: Raon1MiniMoE (%s) > %d tokens -> fork layout + "
                "Triton %s GEMMs + HIP SiTU / combine",
                tag,
                K.HIP_MAX_TOKENS,
                "W4A16" if ct_prefill_w4 else "CT W8A16",
            )
            late = None
            if (
                shared_late is not _no_shared_late
                and self.shared_experts is not None
                and tokens > K.HIP_MAX_TOKENS
            ):
                late = shared_late(self, xc)
            plan = experts.plan(tokens)
            routing = self.route(xc, plan.tile, plan.max_ctas)
            gate_up = gemm_fn(
                xc,
                experts.w13_weight,
                experts.w13_weight_scale,
                routing.tiles,
                plan.tile,
                plan.max_ctas,
                row_token=routing.row_token,
                group_size=group_size,
            )
            act = K.situ_prefill_hip(
                gate_up, float(experts.gate_cap), float(experts.up_cap)
            )
            del gate_up
            down = gemm_fn(
                act,
                experts.w2_weight,
                experts.w2_weight_scale,
                routing.tiles,
                plan.tile,
                plan.max_ctas,
                group_size=group_size,
            )
            shared = None
            if late is not None:
                shared = late()
            elif self.shared_experts is not None:
                shared = self.shared_experts(xc)
            steer = self.reasoning_effort_steering if alpha else None
            return _combine(
                down,
                routing.src2dst,
                routing.weights.reshape(-1),
                topk,
                False,
                shared,
                steer,
                alpha,
            )
        out = _FORK["moe"](self, x)
        if alpha:
            c = self.reasoning_effort_steering
            out = (out.float() + float(alpha) * c.float()).to(out.dtype)
        return out

    x = x.contiguous()
    experts, gate = self.experts, self.gate
    ktile = layout.is_ktile(experts)
    topk = experts.topk
    if K.opt_in("raon1_moe_sweep"):
        out = _moe_sweep(self, x, alpha)
        if out is not None:
            return out
    tokens = x.shape[0]
    route = (
        not disabled("raon1_route")
        and gate.renormalize
        and 1 <= tokens <= K.ROUTE_MAX_TOKENS
        and topk <= 8
        and gate.weight.shape[0] <= 4096
        and gate.weight.dtype == torch.bfloat16
    )
    if (
        route
        and tokens <= K.HIP_MAX_TOKENS
        and x.is_cuda
        and x.data_ptr() % 16 == 0
        and K.hip_experts_ok(experts)
    ):
        shared = self.shared_experts(x) if self.shared_experts is not None else None
        steer = self.reasoning_effort_steering if alpha else None
        _log_once(
            "libstrix: Raon1MiniMoE <= %d tokens -> strix route + "
            "raon_moe_mxfp8_decode (HIP)",
            K.HIP_MAX_TOKENS,
        )
        ids, weights = _route(x, gate, topk)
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
        return _combine(down, ids, weights, topk, True, shared, steer, alpha)
    if _routed_layout is None:
        if ktile:
            raise RuntimeError("Raon-1-mini experts are ktile but the WMMA routed layout is off")
        out = _FORK["moe"](self, x)
        if alpha:
            c = self.reasoning_effort_steering
            out = (out.float() + float(alpha) * c.float()).to(out.dtype)
        return out
    late = None
    if (
        shared_late is not _no_shared_late
        and self.shared_experts is not None
        and tokens > K.HIP_MAX_TOKENS
    ):
        late = shared_late(self, x)
    shared = None
    if self.shared_experts is not None and late is None:
        shared = self.shared_experts(x)
    steer = self.reasoning_effort_steering if alpha else None
    _log_once("libstrix: Raon1MiniMoE -> fork routing + strix experts")
    down, src2dst, weights = _routed_layout(self, x)
    if late is not None:
        shared = late()
    return _combine(down, src2dst, weights.reshape(-1), topk, False, shared, steer, alpha)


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
    globals of the fork's rda.py) on HIP (fork fallback when off)."""
    if getattr(rda.rda_value_scale, "strix_wrapped", False):
        return
    fork_scale, fork_scale_v = rda.rda_value_scale, rda._scale_v

    def rda_value_scale(beta_raw, w_raw):
        from strix_vllm.models.raon1 import kernels as K

        if (
            beta_raw.is_cuda
            and w_raw.is_cuda
            and K.rda_ok(beta_raw)
            and K.rda_ok(w_raw)
            and beta_raw.shape == w_raw.shape
            and K.opt_in("raon1_rda_hip")
            and K._has_op("raon_rda_value_scale")
        ):
            _log_once("libstrix: RDA value scale -> strix::raon_rda_value_scale (HIP)")
            return K.rda_value_scale_hip(beta_raw, w_raw)
        return fork_scale(beta_raw, w_raw)

    def scale_v(v, scale, head_dim):
        from strix_vllm.models.raon1 import kernels as K

        if (
            v.is_cuda
            and K.rda_ok(v)
            and scale.dim() == 2
            and scale.stride(-1) == 1
            and scale.dtype == torch.float32
            and head_dim & (head_dim - 1) == 0
            and v.shape[1] == scale.shape[1] * head_dim
            and K.opt_in("raon1_rda_hip")
            and K.rda_hip_ok(v, head_dim)
        ):
            return K.rda_scale_v_hip(v, scale, head_dim)
        return fork_scale_v(v, scale, head_dim)

    rda_value_scale.strix_wrapped = True
    scale_v.strix_wrapped = True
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
        and v_scale.dtype in (torch.float32, torch.bfloat16)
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
    if "kda_decode" in _FORK:  # the fork's recurrences already saved
        return
    fork_decode, fork_verify = rda.kda_decode, rda.kda_verify
    _FORK["kda_decode"], _FORK["kda_verify"] = fork_decode, fork_verify
    has_w_raw = (
        hasattr(torch.ops.strix.kda_decode_bf16, "default")
        and len(torch.ops.strix.kda_decode_bf16.default._schema.arguments) >= 14
    )

    def _ensure_fp32_vscale(v_scale, raw_beta):
        if v_scale.dtype == torch.bfloat16:
            return rda.rda_value_scale(raw_beta[0], v_scale)
        return v_scale

    def kda_decode(mixed_qkv, v_scale, raw_g, raw_beta, A_log, dt_bias, lower_bound,
                   state, state_indices, head_dim, out=None):
        if not (
            _kda_common_ok(mixed_qkv, v_scale, raw_g, raw_beta, A_log, dt_bias,
                           lower_bound, state, head_dim)
            and (v_scale.dtype == torch.float32 or has_w_raw)
            and state_indices.dim() == 1
            and state_indices.dtype == torch.int32
            and state_indices.stride(0) == 1
            and state_indices.numel() >= mixed_qkv.shape[0]
        ):
            _log_once("libstrix: RDA decode recurrence -> fork Triton (shapes)")
            return fork_decode(mixed_qkv, _ensure_fp32_vscale(v_scale, raw_beta), raw_g,
                               raw_beta, A_log, dt_bias, lower_bound, state,
                               state_indices, head_dim, out=out)
        _log_once("libstrix: RDA decode recurrence -> strix kda_decode_bf16")
        tokens, heads = mixed_qkv.shape[0], state.shape[1]
        o = _kda_out(out, tokens, heads, mixed_qkv)
        if v_scale.dtype == torch.bfloat16:
            torch.ops.strix.kda_decode_bf16(
                o[0], mixed_qkv, raw_g[0].reshape(tokens, heads * 128), raw_beta[0],
                None, A_log, dt_bias, state, state_indices, None, None,
                head_dim**-0.5, float(lower_bound), v_scale,
            )
        else:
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
            and (v_scale.dtype == torch.float32 or has_w_raw)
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
            return fork_verify(mixed_qkv, _ensure_fp32_vscale(v_scale, raw_beta), raw_g,
                               raw_beta, A_log, dt_bias, lower_bound, state, cu_seqlens,
                               state_indices, num_accepted_tokens, head_dim, out=out)
        _log_once("libstrix: RDA verify recurrence -> strix kda_decode_bf16")
        tokens, heads = mixed_qkv.shape[0], state.shape[1]
        o = _kda_out(out, tokens, heads, mixed_qkv)
        if v_scale.dtype == torch.bfloat16:
            torch.ops.strix.kda_decode_bf16(
                o[0], mixed_qkv, raw_g[0].reshape(tokens, heads * 128), raw_beta[0],
                None, A_log, dt_bias, state, state_indices, cu_seqlens,
                num_accepted_tokens, head_dim**-0.5, float(lower_bound), v_scale,
            )
        else:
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
    if has_w_raw and hasattr(rda, "Raon1MiniRDA") and hasattr(rda.Raon1MiniRDA, "forward"):
        prev_chunk = getattr(rda, "chunk_rda", None)
        if prev_chunk is not None:
            def chunk_rda_vscale(q, k, v, v_scale, **kwargs):
                if v_scale.dtype == torch.bfloat16:
                    v_scale = rda.rda_value_scale(kwargs["raw_beta"][0], v_scale)
                return prev_chunk(q, k, v, v_scale, **kwargs)
            rda.chunk_rda = chunk_rda_vscale

        def rda_forward(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            from einops import rearrange

            num_tokens = hidden_states.size(0)
            projected = self.in_proj(hidden_states)[0]
            split_sizes = [
                3 * self.local_projection_size,
                self.local_projection_size,
                self.decay_rank,
                self.local_num_heads,
                self.local_num_heads,
            ]
            if self.in_proj_padding:
                split_sizes.append(self.in_proj_padding)
            mixed_qkv, gate, f_a, beta, w = projected.split(split_sizes, dim=-1)[:5]
            g1 = rearrange(self.f_b_proj(f_a)[0], "n (h d) -> 1 n h d", d=self.head_dim)
            core_attn_out = torch.empty(
                (1, num_tokens, self.local_num_heads, self.head_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            self._forward(
                mixed_qkv=mixed_qkv,
                g1=g1,
                beta=beta.unsqueeze(0),
                v_scale=w.unsqueeze(0),
                core_attn_out=core_attn_out,
            )
            normed = self.o_norm(
                core_attn_out.view(-1, self.head_dim),
                gate.reshape(-1, self.head_dim),
            )
            return self.o_proj(normed.view(num_tokens, -1))[0]

        _FORK["rda_forward"] = rda.Raon1MiniRDA.forward
        rda.Raon1MiniRDA.forward = rda_forward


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
    (raon1_moe_layout.wanted), and the NPU bf16 panels built from the raw
    compressed-tensors projection tensors (raon1/npu.py panel_tee). The fork's
    loader writes checkpoint rows, so experts already in ktile (a reload) go
    back to rows first."""
    from strix_vllm.models.raon1 import moe_layout as layout
    from strix_vllm.models.raon1 import npu as raon_npu

    experts = layout.find_experts(self)
    for ex in experts:
        layout.restore(ex)
    tee = raon_npu.panel_tee(self, weights) if raon_npu.enabled() else None
    if tee is not None:
        weights = tee
    loaded = _FORK["load_weights"](self, weights)
    if tee is not None:
        raon_npu.finalize_panels(self, tee)
    packed = 0
    if not disabled("raon1_moe_ktile"):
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


def _wrap_conv_update(orig):
    def causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias=None,
        activation=None,
        conv_state_indices=None,
        num_accepted_tokens=None,
        query_start_loc=None,
        max_query_len=-1,
        null_block_id=0,
        validate_data=False,
        out=None,
        enable_pdl=False,
    ):
        compiling = torch.compiler.is_compiling()
        if isinstance(activation, bool):
            silu = activation
            act_ok = True
        elif activation is None:
            silu = False
            act_ok = True
        else:
            silu = activation in ("silu", "swish")
            act_ok = silu
        width = weight.shape[1] if weight.dim() == 2 else -1
        dim = weight.shape[0] if weight.dim() == 2 else -1
        x_ok = (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() in (2, 3)
            and (x.dim() == 2 or query_start_loc is None)
            and x.size(1) == dim
            and x.stride(1) == 1
            and x.stride(0) % 8 == 0
            and (compiling or x.data_ptr() % 16 == 0)
            and (x.dim() == 2 or x.size(2) == 1 or x.stride(2) % 8 == 0)
        )
        out_ok = out is None or (
            out.is_cuda
            and out.dtype == torch.bfloat16
            and out.shape == x.shape
            and out.stride(1) == 1
            and out.stride(0) % 8 == 0
            and (compiling or out.data_ptr() % 16 == 0)
            and (out.dim() == 2 or out.size(2) == 1 or out.stride(2) % 8 == 0)
        )
        supported = (
            act_ok
            and x_ok
            and out_ok
            and 2 <= width <= 4
            and dim % 8 == 0
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and (compiling or weight.data_ptr() % 16 == 0)
            and (bias is None or (bias.dtype == torch.bfloat16 and bias.is_contiguous() and bias.numel() == dim))
            and conv_state is not None
            and conv_state.dtype == torch.bfloat16
            and conv_state.dim() == 3
            and conv_state.size(1) == dim
            and conv_state.size(2) >= width - 1
            and (conv_state_indices is None or (conv_state_indices.dtype == torch.int32 and conv_state_indices.dim() == 1))
            and (num_accepted_tokens is None or (num_accepted_tokens.dtype == torch.int32 and num_accepted_tokens.dim() == 1))
            and (
                query_start_loc is None
                or (
                    query_start_loc.dtype == torch.int32
                    and query_start_loc.dim() == 1
                    and query_start_loc.is_contiguous()
                    and conv_state_indices is not None
                )
            )
        )
        if not supported:
            _log_once("libstrix: RDA causal_conv1d_update -> vLLM Triton (shapes)")
            return orig(
                x, conv_state, weight, bias=bias, activation=activation,
                conv_state_indices=conv_state_indices,
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=query_start_loc,
                max_query_len=max_query_len,
                null_block_id=null_block_id,
                validate_data=validate_data,
                out=out,
                enable_pdl=enable_pdl,
            )
        _log_once("libstrix: RDA causal_conv1d_update -> strix causal_conv1d_update_bf16")
        dst = x if out is None else out
        has_null = null_block_id is not None
        nbid = 0 if null_block_id is None else int(null_block_id)
        torch.ops.strix.causal_conv1d_update_bf16(
            dst, x, weight, bias, conv_state, conv_state_indices,
            num_accepted_tokens, query_start_loc, nbid, has_null, silu,
        )
        return dst

    return causal_conv1d_update


def register() -> None:
    try:
        from vllm.models.raon1_mini.amd import model, moe, rda
    except ImportError:
        return
    # Every swap below saves the fork's callable in _FORK and replaces it, so a
    # second register() must skip the ones already installed: wrapping a
    # wrapper would save it as the fallback and recurse.
    if not disabled("raon1_moe") and "moe" not in _FORK:
        _FORK["moe"] = moe.Raon1MiniMoE.forward
        moe.Raon1MiniMoE.forward = moe_forward
    if (
        ((not disabled("raon1_moe") and not disabled("raon1_moe_ktile")) or not disabled("npu"))
        and "load_weights" not in _FORK
        and hasattr(model.Raon1MiniForCausalLM, "load_weights")
    ):
        _FORK["load_weights"] = model.Raon1MiniForCausalLM.load_weights
        model.Raon1MiniForCausalLM.load_weights = load_weights
    if not disabled("mhc") and _has_mhc_ops() and "model" not in _FORK:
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

        if not getattr(rda.causal_conv1d_fn, "strix_wrapped", False):
            rda.causal_conv1d_fn = _wrap_conv(rda.causal_conv1d_fn)
        if (
            not disabled("gdn_conv_update")
            and _has_op("causal_conv1d_update_bf16")
            and hasattr(rda, "causal_conv1d_update")
            and "causal_conv1d_update" not in _FORK
        ):
            _FORK["causal_conv1d_update"] = rda.causal_conv1d_update
            rda.causal_conv1d_update = _wrap_conv_update(rda.causal_conv1d_update)
