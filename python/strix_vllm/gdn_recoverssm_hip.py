# SPDX-License-Identifier: GPL-3.0-only
"""ReplaySSM's commit on strix::gdn_recoverssm_commit.

After every speculative step, GDNRecoverSSMCommitContext.commit
(strix_vllm/gdn_recoverssm.py) folds each request's accepted tokens into the
checkpoint of every GDN layer of a KV cache group (Qwen3.6-35B-A3B: 10 layers
a group, Qwen3.8-27B: 16; three groups a step). Its Triton chain is three
launches: the fork's _prepare_commit_plan_kernel and _compact_conv_state_kernel,
and _commit_gdn_state_kernel, whose masked per-element state loads run below
the memory floor. The HIP op does all three in one launch, bit for bit (the
replay is a copy plus fma(correction, key, h * decay) in the Triton order).

The Triton chain registers whatever STRIX_DISABLE says (a model with
--use-replayssm cannot run without it), so stock runs keep it: the HIP path is
switched on only from the plugin's gated registration (register() below), and
`STRIX_DISABLE=gdn_recoverssm_commit` keeps Triton. A group the op cannot take
(head dims, window, alignment) keeps Triton too; `select` decides once per
context and logs the choice.
"""

import torch

NAME = "gdn_recoverssm_commit"
# State rows per block: 32 (four blocks a value head) or 64 (two).
ROWS = 32

_op = None
_logged: set[str] = set()


def register() -> None:
    """Called by strix_vllm.register once the plugin is active (ROCm gfx1151,
    not STRIX_DISABLE=all)."""
    global _op
    from strix_vllm import disabled

    if disabled(NAME):
        return
    try:
        _op = torch.ops.strix.gdn_recoverssm_commit
    except (AttributeError, RuntimeError):
        _op = None


def enabled() -> bool:
    return _op is not None


def _aligned(t: torch.Tensor, nbytes: int) -> bool:
    return t.data_ptr() % nbytes == 0


def refusal(states, records, conv_states, spec_query_len: int, conv_history_len: int) -> str | None:
    """Why the HIP commit cannot take a group (None: it can). Reads shapes,
    dtypes, strides and addresses only; the context has already checked that
    every layer has the layout of the first apart from its block stride."""
    import strix

    state = states[0]
    corr, keys, decays = (r[0] for r in records)
    conv = conv_states[0]
    if state.dim() != 4 or keys.dim() != 4 or corr.dim() != 4 or decays.dim() != 3:
        return "record ranks"
    _, hv, value_dim, key_dim = state.shape
    if strix.select(
        NAME,
        head_k=key_dim,
        head_v=value_dim,
        state_dtype=state.dtype,
        spec_query_len=spec_query_len,
        conv_history=conv_history_len,
    ) is None:
        return (
            f"head {key_dim}/{value_dim}, {state.dtype} state, window {spec_query_len}, "
            f"conv history {conv_history_len}"
        )
    h = keys.shape[1]
    if (
        corr.shape[1:] != (hv, spec_query_len, value_dim)
        or keys.shape[2:] != (spec_query_len, key_dim)
        or decays.shape[1:] != (hv, spec_query_len)
        or h == 0
        or hv % h
    ):
        return "record shapes"
    if any(r.dtype != torch.float32 or r.stride(-1) != 1 for r in (corr, keys, decays)):
        return "records not float32 rows"
    # State rows load as 16 bytes (fp32) or 8 (bf16), keys as 16.
    es = state.element_size()
    vec = 4 * es
    if (
        state.stride(3) != 1
        or (state.stride(1) * es) % vec
        or (state.stride(2) * es) % vec
        or any((s.stride(0) * es) % vec or not _aligned(s, vec) for s in states)
    ):
        return "state layout or alignment"
    if (
        keys.stride(1) % 4
        or keys.stride(2) % 4
        or any(k.stride(0) % 4 or not _aligned(k, 16) for k in records[1])
    ):
        return "key layout or alignment"
    if conv.dim() != 3 or conv.element_size() not in (2, 4):
        return "conv state"
    return None


def select(ctx) -> bool:
    """Whether a commit context runs on the HIP op; logs the choice once."""
    if not enabled():
        return False
    why = refusal(
        ctx.states, ctx.records, ctx.conv_states, ctx.spec_query_len, ctx.conv_history_len
    )
    msg = (
        "libstrix: ReplaySSM commit -> strix gdn_recoverssm_commit"
        if why is None
        else f"libstrix: ReplaySSM commit -> Triton ({why})"
    )
    if msg not in _logged:
        _logged.add(msg)
        from vllm.logger import init_logger

        init_logger(f"vllm.{__name__}").info(msg)
    return why is None


def commit(
    ctx,
    num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    request_indices: torch.Tensor | None,
    block_table: torch.Tensor | None,
    num_computed_tokens: torch.Tensor | None,
    mamba_block_size: int | None,
) -> bool:
    """The commit on the HIP op. False (nothing launched) when an index
    tensor is not int32, for the caller's Triton path."""
    for t in (num_accepted_tokens, state_indices, query_start_loc, request_indices,
              block_table, num_computed_tokens):
        if t is not None and t.dtype != torch.int32:
            if "dtype" not in _logged:
                _logged.add("dtype")
                from vllm.logger import init_logger

                init_logger(f"vllm.{__name__}").warning(
                    "libstrix: ReplaySSM commit index tensor is %s, not int32: Triton", t.dtype
                )
            return False
    correction, keys, decays = (r[0] for r in ctx.records)
    _op(
        num_accepted_tokens,
        request_indices,
        state_indices,
        query_start_loc,
        block_table,
        num_computed_tokens,
        ctx.commit_lens,
        ctx.final_state_indices,
        ctx.boundary_state_indices,
        ctx.boundary_recovery_lens,
        ctx.states[0],
        ctx.state_base_addrs,
        ctx.state_block_strides,
        correction,
        ctx.record_base_addrs[0],
        ctx.record_block_strides[0],
        keys,
        ctx.record_base_addrs[1],
        ctx.record_block_strides[1],
        decays,
        ctx.record_base_addrs[2],
        ctx.record_block_strides[2],
        ctx.conv_states[0],
        ctx.conv_state_base_addrs,
        ctx.conv_state_block_strides,
        ctx.conv_state_dim_strides,
        ctx.conv_state_token_strides,
        ctx.conv_history_len,
        ctx.spec_query_len,
        mamba_block_size or 1,
        _null_block(),
        ROWS,
    )
    return True


_NULL_BLOCK: int | None = None


def _null_block() -> int:
    global _NULL_BLOCK
    if _NULL_BLOCK is None:
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

        _NULL_BLOCK = NULL_BLOCK_ID
    return _NULL_BLOCK
