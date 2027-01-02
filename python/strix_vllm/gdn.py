# SPDX-License-Identifier: GPL-3.0-only
"""GDN prefill on gfx1151: chunk_gated_delta_rule, plus the causal conv and
post-conv prep in front of it.

The conv and post-conv are plain functions that qwen_gdn_linear_attn calls
from inside its custom op (no CustomOp hook), so the plugin rebinds those
module globals to wrappers that fall back to the originals off-geometry. The
same goes for the spec-decode kernel choice (`fused_mtp_decode_impl`, the
Triton port on ROCm): strix::gdn_decode_mtp_bf16 where it takes the batch.
"""

import os

import torch

from strix_vllm import disabled


def _log_once(msg: str, *args) -> None:
    from vllm.logger import init_logger

    init_logger(f"vllm.{__name__}").info_once(msg, *args)


def _aligned_rows(t: torch.Tensor) -> bool:
    return (
        t.dtype == torch.bfloat16
        and t.dim() == 2
        and t.stride(1) == 1
        and t.stride(0) % 8 == 0
        and t.data_ptr() % 16 == 0
    )


def _wrap_conv(orig):
    def causal_conv1d_fn(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices=None,
        has_initial_state=None,
        activation="silu",
        pad_slot_id=-1,
        null_block_id=0,
        metadata=None,
        validate_data=False,
    ):
        silu = activation is True or activation in ("silu", "swish")
        supported = (
            (silu or activation is None)
            and x.dim() == 2
            and _aligned_rows(x.t())
            and x.size(0) % 8 == 0
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and weight.shape == (x.size(0), 4)
            and (
                bias is None or (bias.dtype == torch.bfloat16 and bias.is_contiguous())
            )
            and conv_states is not None
            and conv_states.dtype == torch.bfloat16
            and cache_indices is not None
            and cache_indices.dtype == torch.int32
            and cache_indices.dim() == 1
            and query_start_loc.dtype == torch.int32
            and (has_initial_state is None or has_initial_state.dtype == torch.bool)
            and pad_slot_id == -1
            and null_block_id == 0
        )
        _log_once(
            "libstrix: causal_conv1d_fn -> %s",
            "strix"
            if supported
            else f"vLLM (x {tuple(x.shape)} {x.stride()} {x.dtype} "
            f"ptr%16={x.data_ptr() % 16}, idx {cache_indices.stride() if cache_indices is not None else None}, "
            f"states {conv_states.dtype if conv_states is not None else None}, "
            f"activation {activation})",
        )
        if not supported:
            return orig(
                x,
                weight,
                bias,
                conv_states,
                query_start_loc,
                cache_indices,
                has_initial_state,
                activation,
                pad_slot_id,
                null_block_id,
                metadata,
                validate_data,
            )
        import strix

        cache_indices = cache_indices.contiguous()
        if has_initial_state is not None:
            has_initial_state = has_initial_state.contiguous()
        return strix.gdn_causal_conv1d(
            x.t(),
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            silu,
        ).t()

    causal_conv1d_fn.strix_wrapped = True
    return causal_conv1d_fn


def _wrap_post_conv(orig):
    def fused_post_conv_prep(
        conv_output,
        a,
        b,
        A_log,
        dt_bias,
        num_k_heads,
        head_k_dim,
        head_v_dim,
        apply_l2norm=True,
        output_g_exp=False,
        **extra,
    ):
        # extra: arguments newer vLLM adds (beta_scale, 2.0 for models with
        # linear_allow_neg_eigval); the strix kernel computes beta_scale 1.
        supported = (
            apply_l2norm
            and not output_g_exp
            and set(extra) <= {"beta_scale"}
            and extra.get("beta_scale", 1.0) == 1.0
            and head_k_dim == 128
            and head_v_dim == 128
            and _aligned_rows(conv_output)
            and conv_output.size(1) == (2 * num_k_heads + A_log.numel()) * 128
            and all(
                t.dtype == torch.bfloat16 and t.dim() == 2 and t.stride(1) == 1
                for t in (a, b)
            )
        )
        _log_once(
            "libstrix: fused_post_conv_prep -> %s",
            "strix"
            if supported
            else f"vLLM (conv {tuple(conv_output.shape)} {conv_output.stride()}, "
            f"a {a.dtype} {a.stride()}, l2norm {apply_l2norm}, g_exp {output_g_exp}, "
            f"{extra})",
        )
        if not supported:
            return orig(
                conv_output,
                a,
                b,
                A_log,
                dt_bias,
                num_k_heads,
                head_k_dim,
                head_v_dim,
                apply_l2norm,
                output_g_exp,
                **extra,
            )
        import strix

        return strix.gdn_post_conv(conv_output, a, b, A_log, dt_bias, num_k_heads)

    return fused_post_conv_prep


def _make_prefill_conv_supported():
    def gdn_prefill_conv_supported(
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_states: torch.Tensor,
        head_k_dim: int,
        head_v_dim: int,
    ) -> bool:
        return (
            x.is_cuda
            and _aligned_rows(x)
            and head_k_dim == 128
            and head_v_dim == 128
            and x.size(1) % 128 == 0
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and weight.shape == (x.size(1), 4)
            and conv_states is not None
            and conv_states.dtype == torch.bfloat16
            and conv_states.dim() == 3
            and conv_states.size(1) == x.size(1)
            and conv_states.size(2) >= 3
        )

    return gdn_prefill_conv_supported


def _make_prefill_conv(gdn_layer):
    def gdn_prefill_conv(
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        cache_indices: torch.Tensor,
        has_initial_state: torch.Tensor | None,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        num_k_heads: int,
        head_dim: int,
        output_g_exp: bool = False,
        beta_scale: float = 1.0,
        null_block_id: int | None = 0,
    ):
        num_tokens = x.size(0)
        hk = num_k_heads
        hv = A_log.numel()
        ci = (
            cache_indices[:, 0]
            if cache_indices is not None and cache_indices.dim() == 2
            else cache_indices
        )
        supported = (
            not output_g_exp
            and beta_scale == 1.0
            and head_dim == 128
            and hk >= 0
            and hv > 0
            and _aligned_rows(x)
            and x.size(1) == (2 * hk + hv) * 128
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and weight.shape == (x.size(1), 4)
            and conv_states is not None
            and conv_states.dtype == torch.bfloat16
            and conv_states.dim() == 3
            and conv_states.size(1) == x.size(1)
            and conv_states.size(2) >= 3
            and query_start_loc is not None
            and query_start_loc.dtype == torch.int32
            and query_start_loc.dim() == 1
            and query_start_loc.numel() >= 1
            and ci is not None
            and ci.dtype == torch.int32
            and ci.dim() == 1
            and ci.numel() >= query_start_loc.numel() - 1
            and (
                has_initial_state is None
                or (
                    has_initial_state.dtype == torch.bool
                    and has_initial_state.numel() >= query_start_loc.numel() - 1
                )
            )
            and null_block_id == 0
            and all(
                t.dtype == torch.bfloat16
                and t.dim() == 2
                and t.stride(1) == 1
                and t.shape == (num_tokens, hv)
                for t in (a, b)
            )
            and A_log.dtype == torch.float32
            and dt_bias.numel() == hv
        )
        if not supported:
            _log_once(
                "libstrix: gdn_prefill_conv -> fallback (x %s %s %s, a %s %s, "
                "g_exp %s, beta_scale %s, null_block %s)",
                tuple(x.shape),
                x.stride(),
                x.dtype,
                a.dtype,
                a.stride(),
                output_g_exp,
                beta_scale,
                null_block_id,
            )
            conv_out = gdn_layer.causal_conv1d_fn(
                x.transpose(0, 1),
                weight,
                None,
                conv_states,
                query_start_loc,
                cache_indices=ci,
                has_initial_state=has_initial_state,
                activation="silu",
                null_block_id=-1 if null_block_id is None else null_block_id,
            ).transpose(0, 1)
            extra = {"beta_scale": beta_scale} if beta_scale != 1.0 else {}
            return gdn_layer.fused_post_conv_prep(
                conv_out,
                a,
                b,
                A_log,
                dt_bias,
                num_k_heads,
                head_dim,
                head_dim,
                apply_l2norm=True,
                output_g_exp=output_g_exp,
                **extra,
            )

        _log_once("libstrix: gdn_prefill_conv -> strix (fused conv+post)")
        q = torch.empty((num_tokens, hk, 128), dtype=torch.bfloat16, device=x.device)
        k = torch.empty((num_tokens, hk, 128), dtype=torch.bfloat16, device=x.device)
        v = torch.empty((num_tokens, hv, 128), dtype=torch.bfloat16, device=x.device)
        g = torch.empty((num_tokens, hv), dtype=torch.float32, device=x.device)
        beta = torch.empty((num_tokens, hv), dtype=torch.float32, device=x.device)
        num_seqs = query_start_loc.size(0) - 1
        if num_tokens == 0 or num_seqs == 0:
            return q, k, v, g, beta
        qsl = query_start_loc.contiguous()
        ci_c = ci.contiguous()
        his_c = has_initial_state.contiguous() if has_initial_state is not None else None
        a_log_c = A_log.contiguous()
        dt_bias_c = (
            dt_bias.contiguous()
            if dt_bias.dtype in (torch.float32, torch.bfloat16)
            else dt_bias.to(torch.float32).contiguous()
        )
        torch.ops.strix.gdn_conv_post_fused_bf16(
            q,
            k,
            v,
            g,
            beta,
            x,
            weight,
            None,
            conv_states,
            qsl,
            ci_c,
            his_c,
            a,
            b,
            a_log_c,
            dt_bias_c,
            1e-6,
            True,
        )
        return q, k, v, g, beta

    return gdn_prefill_conv


_MTP_OP = "fused_gdn_decode_post_conv_mtp"
_MTP_SCHEMA = (
    "Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
    "Tensor state_indices, Tensor cu_seqlens, Tensor num_accepted_tokens, "
    "Tensor! state, Tensor output_gate, Tensor norm_weight, Tensor! out, "
    "float scale, float norm_eps=1e-5, str output_gate_activation='silu', "
    "bool enable_pdl=False) -> ()"
)
# Arguments of strix::gdn_decode_mtp_bf16: all but enable_pdl (NVIDIA only).
_MTP_HIP_ARGS = 15
_mtp_lib = None


def _register_mtp_decode() -> None:
    """Expose strix's port of vLLM's fused GDN MTP decode kernel under vLLM's
    CUDA-only op name and schema. QwenGatedDeltaNetAttention on ROCm picks
    its kernel through `fused_mtp_decode_impl` (the Triton port) without
    probing for the op; `_wrap_mtp_decode_impl` points that at the strix
    kernel."""
    global _mtp_lib
    if hasattr(torch.ops._C, _MTP_OP):
        return
    _mtp_lib = torch.library.Library("_C", "FRAGMENT")
    _mtp_lib.define(f"{_MTP_OP}({_MTP_SCHEMA}")

    def impl(*args, **kwargs):
        kwargs.pop("enable_pdl", None)
        torch.ops.strix.gdn_decode_mtp_bf16(*args[:_MTP_HIP_ARGS], **kwargs)

    _mtp_lib.impl(_MTP_OP, impl, "CUDA")
    _mtp_lib._register_fake(_MTP_OP, lambda *args, **kwargs: None)


# Tokens per request strix::gdn_decode_mtp_bf16 takes (kMaxMtpTokens in
# csrc/gdn/gdn_decode_mtp_bf16.hip); matches the fork's Triton port (16).
MTP_HIP_MAX_TOKENS = 16
_MTP_STATE_DTYPES = (torch.float32, torch.bfloat16)


# (request, value head) blocks up to which the HIP kernel beats the Triton
# port; past it the call goes to the port. On Flash-Next DFlash x8 (HV=64,
# 512 head-blocks), HIP with default cached stores (NT=0) beats the Triton
# port on served throughput (122.9 vs 119.5 tok/s, +2.8%; 1-req 54.2 vs 52.7).
# STRIX_GDN_MTP_NT=1 opts into nontemporal stores for cold-state workloads.
#
# STRIX_GDN_MTP_HIP_MAX_HEADS moves it (0: always the port; a large value:
# always HIP) for re-timing after kernel changes.
MTP_HIP_MAX_HEADS = 1024


def mtp_hip_max_heads() -> int:
    raw = os.environ.get("STRIX_GDN_MTP_HIP_MAX_HEADS", "")
    try:
        return int(raw) if raw.strip() else MTP_HIP_MAX_HEADS
    except ValueError:
        return MTP_HIP_MAX_HEADS


def mtp_decode_prefers_triton(num_requests: int, num_value_heads: int) -> str | None:
    """Why the Triton port is the faster choice for a batch the HIP kernel
    can take (None: HIP), from the table above."""
    blocks, limit = num_requests * num_value_heads, mtp_hip_max_heads()
    if blocks > limit:
        # One wording per bound: the line is logged once, not per batch size.
        return f"more than {limit} request x value head blocks, faster on Triton"
    return None


def mtp_decode_choice(state_indices: torch.Tensor, state: torch.Tensor, why: str | None) -> str:
    """"strix" or "triton" for a call (why: mtp_decode_unsupported's answer)."""
    if why is not None:
        return "triton"
    return "triton" if mtp_decode_prefers_triton(state_indices.shape[0], state.shape[1]) else "strix"


def _int32_rows(t: torch.Tensor) -> bool:
    """int32 with contiguous rows: the wrapper passes a contiguous copy (the
    eager path's state indices are a column slice of the block table; under
    CUDA graphs they come from the backend's own contiguous buffer)."""
    return t.dtype == torch.int32 and t.dim() >= 1 and t.stride(-1) == 1


def mtp_decode_unsupported(
    mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
    num_accepted_tokens, state, output_gate, norm_weight, out,
    output_gate_activation,
) -> str | None:
    """Why strix::gdn_decode_mtp_bf16 cannot serve a call of the fork's
    fused GDN MTP decode (None: it can): every TORCH_CHECK of the kernel,
    checked here so that a refused shape falls back instead of raising."""
    if state.dtype not in _MTP_STATE_DTYPES or state.dim() != 4:
        return f"state {state.dtype} {tuple(state.shape)}"
    hv = state.shape[1]
    if state.shape[2:] != (128, 128) or state.stride()[1:] != (128 * 128, 128, 1):
        return f"state {tuple(state.shape)} {state.stride()} (needs K = V = 128)"
    if state.data_ptr() % 16 or state.stride(0) % (4 if state.dtype == torch.float32 else 8):
        return "state slots not 16-byte aligned"
    if state_indices.dim() != 2:
        return f"state_indices rank {state_indices.dim()} (needs 2)"
    if not (1 <= state_indices.shape[1] <= MTP_HIP_MAX_TOKENS):
        return f"{state_indices.shape[1]} tokens per request (> {MTP_HIP_MAX_TOKENS})"
    if not all(_int32_rows(t) for t in (state_indices, cu_seqlens, num_accepted_tokens)):
        return (
            f"metadata {state_indices.dtype} {cu_seqlens.dtype} "
            f"{num_accepted_tokens.dtype} (needs int32)"
        )
    n = state_indices.shape[0]
    if cu_seqlens.numel() < n + 1 or num_accepted_tokens.numel() < n:
        return "request counts differ"
    tokens = mixed_qkv.shape[0] if mixed_qkv.dim() == 2 else 0
    if tokens == 0:
        return "no tokens"
    if not (mixed_qkv.dtype == torch.bfloat16 and mixed_qkv.stride(1) == 1):
        return f"mixed_qkv {mixed_qkv.dtype} {mixed_qkv.stride()}"
    key_width = mixed_qkv.shape[1] - hv * 128
    h = key_width // 256 if key_width > 0 and key_width % 256 == 0 else 0
    if not h or hv % h or not (1 <= hv // h <= 4 or hv // h == 8):
        return f"heads: mixed_qkv width {mixed_qkv.shape[1]}, {hv} value heads"
    if not all(
        t.dtype == torch.bfloat16 and t.dim() == 2 and t.stride(1) == 1
        and tuple(t.shape) == (tokens, hv)
        for t in (a, b)
    ):
        return f"a {a.dtype} {tuple(a.shape)} b {b.dtype} {tuple(b.shape)}"
    if not (A_log.dtype == torch.float32 and A_log.is_contiguous() and A_log.numel() == hv):
        return f"A_log {A_log.dtype}"
    if not (
        dt_bias.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and dt_bias.is_contiguous()
        and dt_bias.numel() == hv
    ):
        return f"dt_bias {dt_bias.dtype}"
    if not (
        output_gate.dtype == torch.bfloat16
        and output_gate.dim() == 3
        and tuple(output_gate.shape) == (tokens, hv, 128)
        and output_gate.stride()[1:] == (128, 1)
    ):
        return f"output_gate {output_gate.dtype} {output_gate.stride()}"
    if not (
        norm_weight.dtype in (torch.float32, torch.bfloat16)
        and norm_weight.is_contiguous()
        and norm_weight.numel() == 128
    ):
        return f"norm_weight {norm_weight.dtype}"
    if not (
        out.dtype == torch.bfloat16
        and out.is_contiguous()
        and tuple(out.shape) == (tokens, hv, 128)
    ):
        return f"out {out.dtype} {tuple(out.shape)}"
    if output_gate_activation not in ("silu", "sigmoid"):
        return f"activation {output_gate_activation}"
    return None


def _wrap_mtp_decode_impl(triton_impl):
    """`fused_mtp_decode_impl()` for ROCm: the fork's fused GDN MTP decode
    (spec decode batches without ReplaySSM) on strix::gdn_decode_mtp_bf16
    where it takes the call, else on `triton_impl` (the fork's Triton port)."""

    def fused_gdn_decode_post_conv_mtp(
        mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
        num_accepted_tokens, state, output_gate, norm_weight, out, scale,
        norm_eps=1e-5, output_gate_activation="silu", enable_pdl=False,
    ):
        why = mtp_decode_unsupported(
            mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
            num_accepted_tokens, state, output_gate, norm_weight, out,
            output_gate_activation,
        )
        if why is None:
            why = mtp_decode_prefers_triton(state_indices.shape[0], state.shape[1])
        if why is not None:
            _log_once("libstrix: GDN spec decode kernel: vLLM Triton port (%s)", why)
            return triton_impl(
                mixed_qkv=mixed_qkv, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
                state_indices=state_indices, cu_seqlens=cu_seqlens,
                num_accepted_tokens=num_accepted_tokens, state=state,
                output_gate=output_gate, norm_weight=norm_weight, out=out,
                scale=scale, norm_eps=norm_eps,
                output_gate_activation=output_gate_activation,
            )
        _log_once(
            "libstrix: GDN spec decode kernel: strix gdn_decode_mtp_bf16 (HIP, up to "
            "%d tokens per request and %d request x value head blocks)",
            MTP_HIP_MAX_TOKENS, mtp_hip_max_heads(),
        )
        torch.ops.strix.gdn_decode_mtp_bf16(
            mixed_qkv, a, b, A_log, dt_bias, state_indices.contiguous(),
            cu_seqlens.contiguous(), num_accepted_tokens.contiguous(), state,
            output_gate, norm_weight, out, scale, norm_eps, output_gate_activation,
        )
        return out

    fused_gdn_decode_post_conv_mtp._strix = True

    def fused_mtp_decode_impl():
        return fused_gdn_decode_post_conv_mtp

    fused_mtp_decode_impl._strix = True
    return fused_mtp_decode_impl


def _register_mtp_decode_impl(gdn_layer) -> None:
    """Point the GDN layer module's `fused_mtp_decode_impl` at the strix
    kernel (with the fork's Triton port as the fallback), once."""
    triton_impl = getattr(gdn_layer, "fused_gdn_decode_post_conv_mtp_triton", None)
    impl = getattr(gdn_layer, "fused_mtp_decode_impl", None)
    if triton_impl is None or impl is None or getattr(impl, "_strix", False):
        return
    gdn_layer.fused_mtp_decode_impl = _wrap_mtp_decode_impl(triton_impl)


def _wrap_recoverssm_verify(verify):
    """ReplaySSM's verify (vLLM's `gdn_recoverssm_verify`, Triton): the HIP
    kernel for the shapes it takes, the Triton one otherwise."""

    def gdn_recoverssm_verify(
        q, k, v, a, b, A_log, dt_bias, checkpoint_state, correction_cache,
        key_cache, decay_cache, query_start_loc, state_indices, spec_query_len,
        scale=None,
    ):
        _, tokens, hk, key_dim = q.shape
        hv, value_dim = v.shape[2:]
        ratio = hv // hk if hk else 0
        if (
            key_dim != 128
            or value_dim != 128
            or spec_query_len > 8
            or hv % hk
            or not (1 <= ratio <= 4 or ratio == 8)
            or q.dtype != torch.bfloat16
            or checkpoint_state.dtype not in (torch.float32, torch.bfloat16)
            or k.dtype != torch.bfloat16
            or v.dtype != torch.bfloat16
            or a.dtype != torch.bfloat16
            or b.dtype != torch.bfloat16
            or A_log.dtype != torch.float32
            or not dt_bias.is_contiguous()
            or state_indices.ndim != 1
            or query_start_loc.ndim != 1
            or query_start_loc.numel() < state_indices.shape[0] + 1
            or any(t.stride()[2:] != (128, 1) for t in (q, k, v))
            or checkpoint_state.stride()[1:] != (128 * 128, 128, 1)
            or checkpoint_state.data_ptr() % 16
            or checkpoint_state.stride(0) % (4 if checkpoint_state.dtype == torch.float32 else 8)
            or correction_cache.shape[2] != spec_query_len
            or any(r.dtype != torch.float32 or r.stride(-1) != 1
                   for r in (correction_cache, key_cache, decay_cache))
        ):
            return verify(
                q, k, v, a, b, A_log, dt_bias, checkpoint_state, correction_cache,
                key_cache, decay_cache, query_start_loc, state_indices,
                spec_query_len, scale,
            )
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

        out = torch.empty_like(v)
        if tokens == 0 or state_indices.shape[0] == 0:
            return out
        qsl = query_start_loc
        if qsl.dtype != torch.int32:
            qsl = qsl.to(torch.int32)
        if not qsl.is_contiguous():
            qsl = qsl.contiguous()
        si = state_indices
        if si.dtype not in (torch.int32, torch.int64):
            si = si.to(torch.int64)
        torch.ops.strix.gdn_recoverssm_verify_bf16(
            q[0], k[0], v[0], a, b, A_log, dt_bias, checkpoint_state,
            correction_cache, key_cache, decay_cache,
            qsl, si, out[0],
            key_dim**-0.5 if scale is None else scale, NULL_BLOCK_ID,
        )
        return out

    return gdn_recoverssm_verify


def _wrap_conv_update(orig):
    """GDN decode / varlen speculative-verify causal_conv1d_update on
    strix::causal_conv1d_update_bf16 (zero-copy CUDA-graph safe for int32
    metadata, supporting per-request variable q_len via query_start_loc)."""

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
            and conv_state is not None
            and conv_state.dtype == x.dtype
            and x.dim() in (2, 3)
            and (x.dim() == 2 or query_start_loc is None)
            and x.size(1) == dim
            and x.stride(1) == 1
            and x.stride(0) % 8 == 0
            and (x.dim() == 2 or x.size(2) == 1 or x.stride(2) % 8 == 0)
        )
        out_ok = out is None or (
            out.is_cuda
            and out.dtype == x.dtype
            and out.shape == x.shape
            and out.stride(1) == 1
            and out.stride(0) % 8 == 0
            and (out.dim() == 2 or out.size(2) == 1 or out.stride(2) % 8 == 0)
        )
        csi_ok = conv_state_indices is None or (
            conv_state_indices.is_cuda
            and conv_state_indices.dtype in (torch.int32, torch.int64)
            and (
                conv_state_indices.dim() == 1
                or (conv_state_indices.dim() == 2 and conv_state_indices.size(1) >= 1)
            )
        )
        nat_ok = num_accepted_tokens is None or (
            num_accepted_tokens.is_cuda
            and num_accepted_tokens.dtype in (torch.int32, torch.int64)
            and num_accepted_tokens.dim() == 1
        )
        qsl_ok = query_start_loc is None or (
            query_start_loc.is_cuda
            and query_start_loc.dtype in (torch.int32, torch.int64)
            and query_start_loc.dim() == 1
            and conv_state_indices is not None
            and query_start_loc.numel() >= conv_state_indices.size(0) + 1
        )
        supported = (
            act_ok
            and x_ok
            and out_ok
            and 2 <= width <= 4
            and dim % 8 == 0
            and weight.is_cuda
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and (compiling or weight.data_ptr() % 16 == 0)
            and (
                bias is None
                or (
                    bias.is_cuda
                    and bias.dtype == torch.bfloat16
                    and bias.is_contiguous()
                    and bias.numel() == dim
                )
            )
            and conv_state is not None
            and conv_state.is_cuda
            and conv_state.dtype == torch.bfloat16
            and conv_state.dim() == 3
            and conv_state.size(1) == dim
            and conv_state.size(2) >= width - 1
            and csi_ok
            and nat_ok
            and qsl_ok
        )
        if not supported:
            _log_once(
                "libstrix: GDN causal_conv1d_update -> vLLM Triton "
                "(x %s %s %s, w %s, qsl %s)",
                tuple(x.shape),
                x.stride(),
                x.dtype,
                tuple(weight.shape),
                None if query_start_loc is None else tuple(query_start_loc.shape),
            )
            return orig(
                x,
                conv_state,
                weight,
                bias=bias,
                activation=activation,
                conv_state_indices=conv_state_indices,
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=query_start_loc,
                max_query_len=max_query_len,
                null_block_id=null_block_id,
                validate_data=validate_data,
                out=out,
                enable_pdl=enable_pdl,
            )
        csi = conv_state_indices
        if csi is not None and csi.dtype != torch.int32:
            csi = csi.to(torch.int32)
        nat = num_accepted_tokens
        if nat is not None and nat.dtype != torch.int32:
            nat = nat.to(torch.int32)
        qsl = query_start_loc
        if qsl is not None:
            if qsl.dtype != torch.int32:
                qsl = qsl.to(torch.int32)
            if not qsl.is_contiguous():
                qsl = qsl.contiguous()
        dst = x if out is None else out
        has_null = null_block_id is not None
        nbid = 0 if null_block_id is None else int(null_block_id)
        _log_once("libstrix: GDN causal_conv1d_update -> strix causal_conv1d_update_bf16")
        torch.ops.strix.causal_conv1d_update_bf16(
            dst, x, weight, bias, conv_state, csi, nat, qsl, nbid, has_null, silu
        )
        return dst

    causal_conv1d_update.strix_wrapped = True
    return causal_conv1d_update


def _wrap_packed_decode(orig):
    def fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        out: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        use_qk_l2norm_in_kernel: bool = False,
    ):
        dev = mixed_qkv.device
        state_shape = initial_state.shape
        hv = state_shape[1] if initial_state.ndim == 4 else 0
        key_width = mixed_qkv.size(1) - hv * 128 if mixed_qkv.ndim == 2 else 0
        h = key_width // 256 if key_width > 0 and key_width % 256 == 0 else 0
        align_bytes = 16 if initial_state.dtype == torch.float32 else 8
        supported = (
            mixed_qkv.is_cuda
            and a.device == dev
            and b.device == dev
            and A_log.device == dev
            and dt_bias.device == dev
            and initial_state.device == dev
            and out.device == dev
            and ssm_state_indices.device == dev
            and mixed_qkv.dtype == torch.bfloat16
            and mixed_qkv.ndim == 2
            and mixed_qkv.stride(1) == 1
            and a.dtype == torch.bfloat16
            and b.dtype == torch.bfloat16
            and a.ndim == 2
            and b.ndim == 2
            and a.stride(1) == 1
            and b.stride(1) == 1
            and A_log.dtype == torch.float32
            and A_log.ndim == 1
            and A_log.is_contiguous()
            and dt_bias.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and dt_bias.ndim == 1
            and dt_bias.is_contiguous()
            and initial_state.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and initial_state.ndim == 4
            and state_shape[2] == 128
            and state_shape[3] == 128
            and initial_state.stride()[1:] == (128 * 128, 128, 1)
            and initial_state.data_ptr() % align_bytes == 0
            and initial_state.stride(0) % 4 == 0
            and out.dtype == torch.bfloat16
            and out.is_contiguous()
            and out.shape == (mixed_qkv.size(0), 1, hv, 128)
            and ssm_state_indices.dtype in (torch.int32, torch.int64)
            and ssm_state_indices.ndim == 1
            and ssm_state_indices.size(0) == mixed_qkv.size(0)
            and a.shape == (mixed_qkv.size(0), hv)
            and b.shape == (mixed_qkv.size(0), hv)
            and A_log.numel() == hv
            and dt_bias.numel() == hv
            and h > 0
            and hv % h == 0
        )
        _log_once(
            "libstrix: gdn_decode -> %s",
            f"strix ({initial_state.dtype}, HV={hv})"
            if supported
            else f"vLLM Triton (mixed={tuple(mixed_qkv.shape)}, "
            f"state={tuple(state_shape)} {initial_state.dtype})",
        )
        if not supported:
            return orig(
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                scale,
                initial_state,
                out,
                ssm_state_indices,
                use_qk_l2norm_in_kernel,
            )
        torch.ops.strix.gdn_decode_bf16(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            initial_state,
            out,
            ssm_state_indices,
            float(scale),
            bool(use_qk_l2norm_in_kernel),
        )
        return out, initial_state

    fused_recurrent_gated_delta_rule_packed_decode.strix_wrapped = True
    return fused_recurrent_gated_delta_rule_packed_decode


def register() -> None:
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn_layer

    if not disabled("gdn_mtp"):
        import vllm._custom_ops  # noqa: F401  (defines torch.ops._C first)

        _register_mtp_decode()
        _register_mtp_decode_impl(gdn_layer)
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        ChunkGatedDeltaRule,
    )

    if not disabled("gdn_recoverssm") and hasattr(gdn_layer, "gdn_recoverssm_verify"):
        gdn_layer.gdn_recoverssm_verify = _wrap_recoverssm_verify(
            gdn_layer.gdn_recoverssm_verify
        )
    if (
        not disabled("gdn_decode")
        and hasattr(torch.ops.strix, "gdn_decode_bf16")
        and hasattr(gdn_layer, "fused_recurrent_gated_delta_rule_packed_decode")
        and not getattr(
            gdn_layer.fused_recurrent_gated_delta_rule_packed_decode,
            "strix_wrapped",
            False,
        )
    ):
        gdn_layer.fused_recurrent_gated_delta_rule_packed_decode = _wrap_packed_decode(
            gdn_layer.fused_recurrent_gated_delta_rule_packed_decode
        )

    if not disabled("gdn_conv"):
        gdn_layer.causal_conv1d_fn = _wrap_conv(gdn_layer.causal_conv1d_fn)
        if (
            not disabled("gdn_conv_update")
            and hasattr(torch.ops.strix, "causal_conv1d_update_bf16")
            and hasattr(gdn_layer, "causal_conv1d_update")
            and not getattr(gdn_layer.causal_conv1d_update, "strix_wrapped", False)
        ):
            gdn_layer.causal_conv1d_update = _wrap_conv_update(
                gdn_layer.causal_conv1d_update
            )
        gdn_layer.fused_post_conv_prep = _wrap_post_conv(gdn_layer.fused_post_conv_prep)
        if (
            not disabled("gdn_conv_post_fused")
            and hasattr(torch.ops.strix, "gdn_conv_post_fused_bf16")
            and hasattr(gdn_layer, "gdn_prefill_conv_supported")
            and hasattr(gdn_layer, "gdn_prefill_conv")
        ):
            supported_fn = _make_prefill_conv_supported()
            fused_fn = _make_prefill_conv(gdn_layer)
            gdn_layer.gdn_prefill_conv_supported = supported_fn
            gdn_layer.gdn_prefill_conv = fused_fn
            try:
                import vllm.model_executor.layers.mamba.ops.gdn_prefill_conv as prefill_conv_mod
            except ImportError:
                prefill_conv_mod = None
            if prefill_conv_mod is not None:
                prefill_conv_mod.gdn_prefill_conv_supported = supported_fn
                prefill_conv_mod.gdn_prefill_conv = fused_fn

    if disabled("gdn_chunk"):
        return

    _gdn_cls = getattr(gdn_layer, "QwenGatedDeltaNetAttention", None)
    if (
        _gdn_cls is not None
        and not disabled("gdn_prefill_ckpt")
        and hasattr(torch.ops.strix, "gdn_chunk_fwd_ckpt_k128_v128_c64_bf16")
        and hasattr(_gdn_cls, "_forward_triton_prefill_with_checkpoints")
        and hasattr(gdn_layer, "MambaPrefillCheckpointExporter")
        and not getattr(_gdn_cls.__init__, "_strix_ckpt_init", False)
    ):
        _orig_init = _gdn_cls.__init__
        _orig_ckpt_fwd = _gdn_cls._forward_triton_prefill_with_checkpoints
        _orig_warmup = getattr(_gdn_cls, "_warmup_prefill_kernels", None)

        def _init_with_ckpt(self, *args, **kwargs):
            _orig_init(self, *args, **kwargs)
            vc = getattr(self, "vllm_config", None)
            cc = getattr(vc, "cache_config", None)
            if (
                getattr(self, "_checkpoint_alignment", None) is None
                and cc is not None
                and cc.enable_prefix_caching
                and getattr(self, "gdn_prefill_backend", None) == "hip"
                and getattr(self, "head_k_dim", 0) == 128
                and getattr(self, "head_v_dim", 0) == 128
                and getattr(self, "beta_scale", 1.0) == 1.0
            ):
                self._checkpoint_alignment = gdn_layer.FLA_CHUNK_SIZE
                self._max_num_batched_tokens = (
                    vc.scheduler_config.max_num_batched_tokens
                )
                self._checkpoint_exporter = gdn_layer.MambaPrefillCheckpointExporter(
                    state_len=self.conv_kernel_size - 1
                )
                self._strix_ckpt_enabled = True
                _log_once(
                    "libstrix: GDN internal prefill checkpoints -> strix HIP (chunk=64)"
                )

        _init_with_ckpt._strix_ckpt_init = True
        _gdn_cls.__init__ = _init_with_ckpt

        def _forward_strix_prefill_with_checkpoints(
            self,
            q,
            k,
            v,
            g,
            beta,
            attn_metadata,
            *,
            ssm_state,
            conv_state,
            conv_input,
        ):
            checkpoint = attn_metadata.checkpoint
            cu_seqlens = attn_metadata.prefill_query_start_loc
            supported = (
                checkpoint is not None
                and cu_seqlens is not None
                and conv_input is not None
                and q.dim() == 4
                and q.size(0) == 1
                and q.size(-1) == 128
                and v.size(-1) == 128
                and q.dtype == torch.bfloat16
                and v.size(2) % q.size(2) == 0
                and all(t.stride(-1) == 1 for t in (q, k, v))
            )
            if not supported:
                return _orig_ckpt_fwd(
                    self,
                    q,
                    k,
                    v,
                    g,
                    beta,
                    attn_metadata,
                    ssm_state=ssm_state,
                    conv_state=conv_state,
                    conv_input=conv_input,
                )
            initial_state = gdn_layer.gather_initial_states(
                ssm_state,
                attn_metadata.prefill_state_indices,
                attn_metadata.prefill_has_initial_state,
            )
            num_rows = checkpoint.checkpoint_offsets.shape[0]
            (checkpoint_state,) = gdn_layer.current_workspace_manager().get_simultaneous(
                self._checkpoint_buffer_spec
            )
            checkpoint_state = checkpoint_state[:num_rows]
            first = num_rows - initial_state.shape[0]
            q0, k0, v0 = q[0], k[0], v[0]
            g32 = g[0].to(torch.float32).contiguous()
            beta32 = beta[0].to(torch.float32).contiguous()
            cu = cu_seqlens.to(torch.int32).contiguous()
            lens = cu[1:] - cu[:-1]
            chunk_offsets = torch.empty_like(cu)
            chunk_offsets[0] = 0
            torch.cumsum((lens + 63) // 64, 0, out=chunk_offsets[1:])
            max_chunks = (q0.size(0) + 63) // 64 + cu.numel() - 1
            hv = v0.size(1)
            o = torch.empty_like(v0)
            final_state = torch.empty_like(initial_state)
            ws_a = v0.new_empty((max_chunks, hv, 64, 64))
            ws_p = v0.new_empty((max_chunks, hv, 64, 64))
            ws_gc = v0.new_empty((max_chunks, hv, 64), dtype=torch.float32)
            ckpt_st = checkpoint_state[first:].contiguous()
            ckpt_offs = (
                checkpoint.checkpoint_offsets[first:].to(torch.int32).contiguous()
            )
            torch.ops.strix.gdn_chunk_fwd_ckpt_k128_v128_c64_bf16(
                o,
                final_state,
                ckpt_st,
                ckpt_offs,
                ws_a,
                ws_p,
                ws_gc,
                q0,
                k0,
                v0,
                g32,
                beta32,
                initial_state,
                cu,
                chunk_offsets,
                max_chunks,
                q0.size(-1) ** -0.5,
            )
            if ckpt_st.data_ptr() != checkpoint_state[first:].data_ptr():
                checkpoint_state[first:].copy_(ckpt_st)
            self._checkpoint_exporter.export(
                checkpoint,
                raw_qkv=conv_input,
                conv_state=conv_state,
                recurrent_checkpoint=checkpoint_state,
                recurrent_state=ssm_state,
                cu_seqlens=attn_metadata.non_spec_query_start_loc,
            )
            return o[None], final_state

        _forward_strix_prefill_with_checkpoints._strix_ckpt_fwd = True
        _gdn_cls._forward_triton_prefill_with_checkpoints = (
            _forward_strix_prefill_with_checkpoints
        )

        if _orig_warmup is not None and not getattr(
            _orig_warmup, "_strix_ckpt_warmup", False
        ):
            _ckpt_exporter_warmed = False

            def _warmup_with_ckpt(self, qkv_or_qkvz, v_dim):
                nonlocal _ckpt_exporter_warmed
                if not getattr(self, "_strix_ckpt_enabled", False):
                    return _orig_warmup(self, qkv_or_qkvz, v_dim)
                # Avoid compiling Triton fla_chunk_gated_delta_rule during
                # startup warmup when Strix HIP handles checkpoint prefill.
                saved_fla = getattr(gdn_layer, "fla_chunk_gated_delta_rule", None)
                if saved_fla is not None:
                    gdn_layer.fla_chunk_gated_delta_rule = lambda *a, **kw: (None, None)
                try:
                    _orig_warmup(self, qkv_or_qkvz, v_dim)
                finally:
                    if saved_fla is not None:
                        gdn_layer.fla_chunk_gated_delta_rule = saved_fla
                if not _ckpt_exporter_warmed and self._exports_checkpoints:
                    _ckpt_exporter_warmed = True
                    try:
                        from vllm.model_executor.layers.mamba.checkpoint import (
                            MambaPrefillCheckpointMetadata,
                        )
                        dev = qkv_or_qkvz.device
                        conv_dim = self.conv1d.weight.shape[0]
                        st_len = self.conv_kernel_size - 1
                        raw = torch.zeros((64, conv_dim), dtype=qkv_or_qkvz.dtype, device=dev)
                        if gdn_layer.is_conv_state_dim_first():
                            cst = torch.zeros((2, conv_dim, st_len), dtype=qkv_or_qkvz.dtype, device=dev)
                        else:
                            cst = torch.zeros((2, st_len, conv_dim), dtype=qkv_or_qkvz.dtype, device=dev).transpose(-1, -2)
                        state_dtype = self.get_state_dtype()[1]
                        hv = self.num_v_heads // self.tp_size
                        rst = torch.zeros((2, hv, self.head_v_dim, self.head_k_dim), dtype=state_dtype, device=dev)
                        rck = torch.zeros((1, hv, self.head_v_dim, self.head_k_dim), dtype=state_dtype, device=dev)
                        meta = MambaPrefillCheckpointMetadata(
                            checkpoint_offsets=torch.tensor([64], dtype=torch.int32, device=dev),
                            state_indices=torch.tensor([1], dtype=torch.int32, device=dev),
                            offsets=[64],
                            query_lens=[64],
                        )
                        cu = torch.tensor([0, 64], dtype=torch.int32, device=dev)
                        self._checkpoint_exporter.export(
                            meta, raw_qkv=raw, conv_state=cst,
                            recurrent_checkpoint=rck, recurrent_state=rst, cu_seqlens=cu,
                        )
                    except Exception:
                        pass

            _warmup_with_ckpt._strix_ckpt_warmup = True
            _gdn_cls._warmup_prefill_kernels = _warmup_with_ckpt

    if not disabled("gdn_inplace_out"):
        _gdn_cls = getattr(gdn_layer, "QwenGatedDeltaNetAttention", None)
        _orig_fc = getattr(_gdn_cls, "_forward_core", None) if _gdn_cls is not None else None
        _aiter_fn = getattr(gdn_layer, "_aiter_gdn_fused_prefill_fn", None)
        if _orig_fc is not None and not getattr(_orig_fc, "_strix_inplace", False):

            def _forward_core_inplace(self, *args, **kwargs):
                # vLLM gates in-place prefill writes into core_attn_out on
                # gdn_prefill_backend == "aiter_flydsl", even though Strix's
                # chunk_gated_delta_rule (and vLLM's hip/triton fallbacks) write
                # straight into core_attn_out when passed. Enable it on gfx1151
                # (where AITER is absent) to eliminate the 33.6 MB/layer copy.
                prev = getattr(self, "gdn_prefill_backend", None)
                if (
                    prev in ("hip", "triton")
                    and getattr(self, "_prefill_kernels_warmed_up", False)
                    and (_aiter_fn is None or _aiter_fn() is None)
                ):
                    self.gdn_prefill_backend = "aiter_flydsl"
                    try:
                        return _orig_fc(self, *args, **kwargs)
                    finally:
                        self.gdn_prefill_backend = prev
                return _orig_fc(self, *args, **kwargs)

            _forward_core_inplace._strix_inplace = True
            _forward_core_inplace._strix_orig = _orig_fc
            _gdn_cls._forward_core = _forward_core_inplace

    @ChunkGatedDeltaRule.register_oot
    class StrixChunkGatedDeltaRule(ChunkGatedDeltaRule):
        # ChunkGatedDeltaRule picks its forward in __init__ rather than through
        # CustomOp dispatch; take over where it chose Triton/FLA or vLLM's
        # gfx1151 HIP kernel (its default there), which is slower: prefill
        # 1,744 vs 1,580 tok/s at 16k on Qwen3.8-Flash-Next (1,553 vs 1,419
        # at 128k), 3,574 vs 3,363 at 2k on Qwen3.6-35B-A3B FP8.
        # Shapes the strix kernel does not take go to the chosen kernel.
        def __init__(self) -> None:
            super().__init__()
            self._fallback = self._forward_method
            if self._forward_method in (
                self.forward_native,
                getattr(self, "forward_hip", None),
            ):
                self._forward_method = self.forward_strix

        def forward_strix(
            self,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            initial_state: torch.Tensor,
            output_final_state: bool,
            cu_seqlens: torch.Tensor | None = None,
            chunk_indices: torch.Tensor | None = None,
            chunk_offsets: torch.Tensor | None = None,
            use_qk_l2norm_in_kernel: bool = True,
            core_attn_out: torch.Tensor | None = None,
            aiter_prefill_metadata: object | None = None,
        ):
            supported = (
                cu_seqlens is not None
                and not use_qk_l2norm_in_kernel
                and q.dim() == 4
                and q.size(0) == 1
                and q.size(-1) == 128
                and v.size(-1) == 128
                and q.dtype == torch.bfloat16
                and v.size(2) % q.size(2) == 0
                and all(t.stride(-1) == 1 for t in (q, k, v))
            )
            if not supported:
                return self._fallback(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    initial_state,
                    output_final_state,
                    cu_seqlens,
                    chunk_indices,
                    chunk_offsets,
                    use_qk_l2norm_in_kernel,
                    core_attn_out,
                    aiter_prefill_metadata,
                )
            import strix

            out = None
            if core_attn_out is not None:
                out = core_attn_out.reshape(-1)[: v.numel()].view(v.shape)[0]
            o, final_state = strix.gdn_chunk_fwd(
                q[0], k[0], v[0], g[0], beta[0], initial_state, cu_seqlens, out=out
            )
            return o[None], final_state
