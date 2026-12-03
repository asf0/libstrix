# SPDX-License-Identifier: GPL-3.0-only
"""Control for the Qwen3.5/3.6/3.8 GDN layers: counts one function that
`vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn` looks up as a
module global at call time, and changes nothing else.

`op` (default `causal_conv1d_update`) is a decode-path function: the
single-token conv state update (`_forward_core_decode_non_spec`, and the
non-spec decode and spec branches of `_forward_core`). `causal_conv1d_fn` and
`fused_post_conv_prep` (the plugin's gdn.py wraps both) are only called for
prefill batches (and in `_warmup_prefill_kernels` while no attention metadata
exists, i.e. during graph capture), so a candidate on them says little about
decode.
"""
OPS = ("causal_conv1d_update", "causal_conv1d_fn", "fused_post_conv_prep",
       "fused_recurrent_gated_delta_rule_packed_decode")
PARAMS = {"op": None}


def patch(op=None):
    from hot_swap_ext import counted
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn

    op = op or "causal_conv1d_update"
    if op not in OPS:
        raise ValueError(f"qwen_noop: op must be one of {OPS}, got {op!r}")
    orig = getattr(gdn, op)
    setattr(gdn, op, counted(orig, op))

    def undo() -> None:
        setattr(gdn, op, orig)

    return undo
