# SPDX-License-Identifier: GPL-3.0-only
"""Control for Qwen4-35B-A3B and Qwen3.8-Flash-Next (qwen4_exp): counts one
QSA function that `vllm.models.qwen4_exp.amd.qsa` imports from
`vllm.models.qwen4_exp.amd.ops.qsa` at call time, and changes nothing else.

`op` (default `qsa_sparse_paged_attention`) runs on every QSA layer call,
decode and verify included: the sparse attention over the indexer's selected
tokens (the plugin's qsa_rows wrapper, which keeps vLLM's Triton kernel for
small int8 batches). `qsa_select_paged_tokens` is the
indexer's top-k selection on the same path. Both run inside the opaque
`vllm::qwen4_exp_qsa_with_output` / `_prepare_with_output` ops, outside the
torch.compile trace of Qwen4ExpModel, so a recapture is enough
(RECAPTURE_ONLY); under the PIECEWISE graphs of the Qwen4 FP8 recipe they run
between the captured pieces (0 calls during capture), so the arm is checked
on its eager calls (EAGER_ONLY).
"""
OPS = ("qsa_sparse_paged_attention", "qsa_select_paged_tokens")
PARAMS = {"op": None}
RECAPTURE_ONLY = True
EAGER_ONLY = True


def patch(op=None):
    from hot_swap_ext import counted
    from vllm.models.qwen4_exp.amd.ops import qsa

    op = op or "qsa_sparse_paged_attention"
    if op not in OPS:
        raise ValueError(f"qwen4_noop: op must be one of {OPS}, got {op!r}")
    orig = getattr(qsa, op)
    setattr(qsa, op, counted(orig, op))

    def undo() -> None:
        setattr(qsa, op, orig)

    return undo
