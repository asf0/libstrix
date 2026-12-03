# SPDX-License-Identifier: GPL-3.0-only
"""Positive control for the Qwen GDN layers: `causal_conv1d_update` (module
global of qwen_gdn_linear_attn, the decode-path conv state update) runs the
original once, so output and state are exactly the baseline's, then a
fixed-cost bf16 matmul on a scratch tensor made here (outside any capture)
whose result nobody reads. `n` matmuls of size `size` x `size` per call
(default 2 of 2048: about 1 ms per layer call). `op` may name another
function of qwen_noop.OPS.
"""
PARAMS = {"op": None, "size": None, "n": None}


def patch(op=None, size=None, n=None):
    import torch
    from hot_swap_ext import counted
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn

    op = op or "causal_conv1d_update"
    size = int(size or 2048)
    n = int(n or 2)
    orig = getattr(gdn, op)
    a = torch.ones(size, size, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(a)

    def slow(*args, **kwargs):
        res = orig(*args, **kwargs)
        for _ in range(n):
            torch.mm(a, a, out=out)
        return res

    setattr(gdn, op, counted(slow, op))

    def undo() -> None:
        setattr(gdn, op, orig)

    return undo
