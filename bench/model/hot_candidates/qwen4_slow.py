# SPDX-License-Identifier: GPL-3.0-only
"""Positive control for the qwen4_exp QSA layers (Qwen4-35B-A3B,
Qwen3.8-Flash-Next): `qsa_sparse_paged_attention` (module global of
vllm.models.qwen4_exp.amd.ops.qsa, looked up at call time, decode path) runs
the original once, so its output is exactly the baseline's, then a
fixed-cost bf16 matmul on a scratch tensor made here (outside any capture)
whose result nobody reads. `n` matmuls of size `size` x `size` per call
(default 2 of 2048: about 1 ms per layer call). `op` may name another
function of qwen4_noop.OPS. RECAPTURE_ONLY and EAGER_ONLY, as qwen4_noop.
"""
PARAMS = {"op": None, "size": None, "n": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True


def patch(op=None, size=None, n=None):
    import torch
    from hot_swap_ext import counted
    from vllm.models.qwen4_exp.amd.ops import qsa

    op = op or "qsa_sparse_paged_attention"
    size = int(size or 2048)
    n = int(n or 2)
    orig = getattr(qsa, op)
    a = torch.ones(size, size, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(a)

    def slow(*args, **kwargs):
        res = orig(*args, **kwargs)
        for _ in range(n):
            torch.mm(a, a, out=out)
        return res

    setattr(qsa, op, counted(slow, op))

    def undo() -> None:
        setattr(qsa, op, orig)

    return undo
