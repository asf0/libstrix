# SPDX-License-Identifier: GPL-3.0-only
"""LFM2 ShortConv on gfx1151: the stage between in_proj and out_proj in one
launch (strix::short_conv_bf16).

vLLM's ShortConv.forward_cuda runs it as B * x, causal_conv1d_fn (prefill) /
causal_conv1d_update (decode, verify), C * y and a vstack: four or more
launches and three extra passes over [T, dim]. At an 8k prefill chunk the
Triton conv alone took 2.5 ms against a 0.28 ms read floor (LFM2.5-24B-A2B,
dim 2048, width 3). The plugin rebinds ShortConv.forward_cuda (a plain
method, called from the vllm::short_conv custom op) to a wrapper that keeps
vLLM's path for the profile run and anything off-geometry.
"""

import torch

from strix_vllm import disabled


def _log_once(msg: str, *args) -> None:
    from vllm.logger import init_logger

    init_logger(f"vllm.{__name__}").info_once(msg, *args)


def _i32(t: torch.Tensor | None) -> bool:
    return t is None or t.dtype == torch.int32


def metadata_supported(md) -> str | None:
    """Why the batch described by `md` cannot take the strix kernel (None: it
    can). `md` is vLLM's ShortConvAttentionMetadata (or a stand-in with the
    same fields)."""
    if md.num_decode_tokens > 0:
        if md.state_indices_tensor_d is None or not _i32(md.state_indices_tensor_d):
            return "decode state indices missing or not int32"
        if md.num_accepted_tokens is not None:
            if md.query_start_loc_d is None:
                return "speculative decode without query_start_loc_d"
            if not (_i32(md.num_accepted_tokens) and _i32(md.query_start_loc_d)):
                return "speculative decode tensors not int32"
    if md.num_prefills > 0:
        if md.state_indices_tensor_p is None or md.query_start_loc_p is None:
            return "prefill metadata missing"
        if not (_i32(md.state_indices_tensor_p) and _i32(md.query_start_loc_p)):
            return "prefill tensors not int32"
        if md.state_indices_tensor_p.dim() != 1:
            return "prefill state indices not 1-D"
        h = md.has_initial_states_p
        if h is not None and h.dtype != torch.bool:
            return "has_initial_states_p not bool"
    return None


def conv_stage(
    bcx: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    md,
) -> torch.Tensor:
    """y [num_actual_tokens, dim] = C * conv(B * x) for the batch in `md`,
    updating conv_state [lines, dim, S] (what ShortConv.forward_cuda computes
    between in_proj and out_proj, vstack included)."""
    import strix

    nd = md.num_decode_tokens
    nat = nd + md.num_prefill_tokens
    spec = nd > 0 and md.num_accepted_tokens is not None
    has_p = md.num_prefills > 0
    init_p = md.has_initial_states_p if has_p else None
    if init_p is not None and not init_p.is_contiguous():
        init_p = init_p.contiguous()
    qsl_p = md.query_start_loc_p if has_p else None
    if qsl_p is not None and not qsl_p.is_contiguous():
        qsl_p = qsl_p.contiguous()
    return strix.short_conv(
        bcx[:nat],
        weight,
        bias,
        conv_state,
        nd,
        idx_d=md.state_indices_tensor_d if nd > 0 else None,
        qsl_d=md.query_start_loc_d.contiguous() if spec else None,
        num_accepted=md.num_accepted_tokens.contiguous() if spec else None,
        qsl_p=qsl_p,
        idx_p=md.state_indices_tensor_p if has_p else None,
        has_init_p=init_p,
    )


def _layer_supported(
    layer, hidden_states: torch.Tensor, conv_state: torch.Tensor
) -> str | None:
    w = layer.conv.weight
    width = w.size(-1)
    if hidden_states.dtype != torch.bfloat16:
        return f"activations {hidden_states.dtype}"
    if w.dtype != torch.bfloat16 or not 2 <= width <= 4 or w.size(0) % 8 != 0:
        return f"conv weight {w.dtype} {tuple(w.shape)}"
    bias = layer.conv.bias
    if bias is not None and bias.dtype != torch.bfloat16:
        return f"conv bias {bias.dtype}"
    if conv_state.dtype != torch.bfloat16 or conv_state.size(-1) < width - 1:
        return f"conv state {conv_state.dtype} {tuple(conv_state.shape)}"
    return None


def _wrap_forward_cuda(orig):
    def forward_cuda(self, hidden_states: torch.Tensor, output: torch.Tensor):
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
        from vllm.v1.attention.backends.short_conv_attn import (
            ShortConvAttentionMetadata,
        )

        raw = get_forward_context().attn_metadata
        md = raw.get(self.prefix) if isinstance(raw, dict) else None
        # The profile run (no metadata) and subclasses with extra fields keep
        # vLLM's path.
        if type(md) is not ShortConvAttentionMetadata:
            return orig(self, hidden_states, output)
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        why = _layer_supported(self, hidden_states, conv_state) or metadata_supported(
            md
        )
        _log_once(
            "libstrix: ShortConv -> %s", "strix" if why is None else f"vLLM ({why})"
        )
        if why is not None:
            return orig(self, hidden_states, output)

        bcx, _ = self.in_proj(hidden_states)
        if bcx.stride(-1) != 1 or bcx.stride(0) % 8 != 0 or bcx.data_ptr() % 16 != 0:
            bcx = bcx.contiguous()
        w = self.conv.weight
        weight = w.view(w.size(0), w.size(-1))
        y = conv_stage(bcx, weight, self.conv.bias, conv_state, md)

        if md.checkpoint is not None and md.num_prefills > 0:
            # The exporter copies the conv inputs before each checkpoint, so
            # they are materialized here (vLLM's path has them anyway).
            nd, npt = md.num_decode_tokens, md.num_prefill_tokens
            dim = weight.size(0)
            rows = bcx[nd : nd + npt]
            bx_p = rows[:, :dim] * rows[:, 2 * dim : 3 * dim]
            self._checkpoint_exporter.export(
                md.checkpoint,
                raw_qkv=bx_p,
                conv_state=conv_state,
                cu_seqlens=md.query_start_loc_p,
            )

        output[: y.size(0)], _ = self.out_proj(y)

    forward_cuda.__wrapped__ = orig
    return forward_cuda


def register() -> None:
    if disabled("short_conv"):
        return
    from vllm.model_executor.layers.mamba.short_conv import ShortConv

    if getattr(ShortConv.forward_cuda, "__wrapped__", None) is not None:
        return  # already rebound in this process
    ShortConv.forward_cuda = _wrap_forward_cuda(ShortConv.forward_cuda)
