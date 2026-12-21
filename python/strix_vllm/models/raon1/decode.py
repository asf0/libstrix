# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini MLA decode attention on gfx1151 (`mla_decode`).

The fork serves Raon's 7 NoPE MLA layers on vLLM's Triton MLA backend
(`TritonMLAImpl.forward_mqa`: the absorbed query [ql_nope 512 | q_pe 64] per
row and head over one latent KV head, bf16 cache rows of 576 or
int8_per_token_head rows of 584 bytes ([kv_c 512 | k_pe 64] int8 and their
fp32 scale pair), split-KV Triton kernels with as many splits as
max_model_len allows, 80 in the served graphs). Plain decode (one row per request) and speculative verify (1 + k
rows per request, causal) both come through it. `mla_decode` runs that call
on `strix::mla_decode_bf16` for the layers of `Raon1MiniMLA` only (their
impl is marked when the module is built); the fork's W_UK absorption before
it and W_UV up-projection after it are unchanged.

The workgroup grid is fixed by (requests, query tokens per request) and a
split count chosen on the host from those and the static max_model_len, never
from a sequence length: the key segment per workgroup is derived from each
request's seq_len on the device, so a captured graph serves every context
length. On the int8 cache the kernel widens each row's latent to bf16
integers and applies its scale to the score and to P (the pe slice is
rescaled to the latent's scale while widening), so it reads half the bytes
per key with bf16 queries and arithmetic. Other geometries (fp8 / fp16
caches, sliding windows, decode context parallel, VLLM_BATCH_INVARIANT,
latent dims other than 512 + 64) keep the fork's Triton kernels.

STRIX_DISABLE=mla_decode (or all) keeps them for Raon too.
"""

from __future__ import annotations

import torch

LATENT = 512
ROPE = 64
# int8_per_token_head cache row: the int8 latent and pe, then two fp32 scales.
INT8_ROW_BYTES = LATENT + ROPE + 8
# Query rows per workgroup (csrc/attn/mla_decode_bf16.hip: 16 x kDecodeMT
# for plain decode, 16 x RAON_MLA_VERIFY_TILES for verify rows).
BLOCK_ROWS = 48
VERIFY_BLOCK_ROWS = 32
# Fewest keys per segment (a multiple of 16): fewer segments at short
# contexts, so the partials stay small next to the KV they summarize.
MIN_CHUNK = 128
# Workgroups to aim for per compute unit: two fit its LDS at 48 rows (52 KiB
# each), three at 32 rows (42 KiB).
BLOCKS_PER_CU = 2
VERIFY_BLOCKS_PER_CU = 3
# Verify batches of fewer requests run the decode tile (48 rows, 2 per CU):
# the kernel's kVerifyMinSeqs.
VERIFY_MIN_SEQS = 4
# ... or, in a library built with -D RAON_MLA_SMALL_VERIFY_TILES=4, 64-row
# workgroups (2 per CU): set SMALL_VERIFY_BLOCK_ROWS = 64 to match it (None:
# the decode tile's values).
SMALL_VERIFY_BLOCK_ROWS: int | None = None
SMALL_VERIFY_BLOCKS_PER_CU: int | None = None
MAX_SPLITS = 128

_OP: list = []
_CUS: dict[int, int] = {}


def _log_once(msg: str, *args) -> None:
    from vllm.logger import init_logger

    init_logger(f"vllm.{__name__}").info_once(msg, *args)


def set_op(fn) -> None:
    """Route the op through `fn` (hot_ab: a side library's packet)."""
    _OP[:] = [fn]


def _op():
    if not _OP:
        _OP.append(torch.ops.strix.mla_decode_bf16)
    return _OP[0]


def has_op() -> bool:
    try:
        _op()
    except (AttributeError, RuntimeError):
        _OP.clear()
        return False
    return True


def _cus(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _CUS.get(idx)
    if n is None:
        n = _CUS[idx] = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    return n


def tile(num_seqs: int, qlen: int) -> tuple[int, int]:
    """(query rows per workgroup, workgroups per CU) the kernel runs for a
    batch of `num_seqs` requests with `qlen` query tokens each."""
    if qlen > 1 and num_seqs >= VERIFY_MIN_SEQS:
        return VERIFY_BLOCK_ROWS, VERIFY_BLOCKS_PER_CU
    if qlen > 1:
        return (
            BLOCK_ROWS if SMALL_VERIFY_BLOCK_ROWS is None else SMALL_VERIFY_BLOCK_ROWS,
            BLOCKS_PER_CU if SMALL_VERIFY_BLOCKS_PER_CU is None else SMALL_VERIFY_BLOCKS_PER_CU,
        )
    return BLOCK_ROWS, BLOCKS_PER_CU


def num_splits(
    num_seqs: int,
    rows_per_seq: int,
    max_len: int,
    cus: int,
    block_rows: int | None = None,
    blocks_per_cu: int | None = None,
) -> int:
    """Key segments per request: about `blocks_per_cu` (BLOCKS_PER_CU)
    workgroups of `block_rows` (BLOCK_ROWS) query rows per CU over the batch,
    no more than max_len / MIN_CHUNK. Host values only (fixed per captured
    batch shape)."""
    block_rows = BLOCK_ROWS if block_rows is None else block_rows
    blocks_per_cu = BLOCKS_PER_CU if blocks_per_cu is None else blocks_per_cu
    groups = -(-rows_per_seq // block_rows)
    want = -(-blocks_per_cu * cus // max(1, num_seqs * groups))
    cap = max(1, -(-max_len // MIN_CHUNK))
    return max(1, min(want, cap, MAX_SPLITS))


def mla_decode(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    causal: bool,
    max_len: int,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    splits: int | None = None,
) -> torch.Tensor:
    """Absorbed MLA attention of B = N * qlen query rows ([B, H, 512] +
    [B, H, 64]) over the paged latent cache [blocks, block_size, 576] bf16
    (or the int8_per_token_head cache [blocks, block_size, 584] int8):
    [B, H, 512] bf16 (lse: optional [B, H] fp32, natural log)."""
    rows, heads = q_nope.shape[0], q_nope.shape[1]
    if out is None:
        out = q_nope.new_empty((rows, heads, LATENT))
    nseq = seq_lens.shape[0]
    if splits is None:
        qlen = rows // max(1, nseq)
        splits = num_splits(nseq, qlen * heads, max_len, _cus(q_nope.device), *tile(nseq, qlen))
    _op()(
        out, lse, q_nope, q_pe, kv_cache, seq_lens, block_table, int(splits),
        int(MIN_CHUNK), float(scale), bool(causal),
    )
    return out


def _rows_ok(t: torch.Tensor, dim: int) -> bool:
    return (
        t.dtype == torch.bfloat16
        and t.dim() == 3
        and t.shape[2] == dim
        and t.stride(2) == 1
        and t.stride(0) % 8 == 0
        and t.stride(1) % 8 == 0
        and t.data_ptr() % 16 == 0
    )


def split_query(q) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(ql_nope [B, H, 512], q_pe [B, H, 64]) of forward_mqa's query (the
    fork passes the pair, or one [B, H, 576] tensor)."""
    if isinstance(q, tuple):
        if len(q) != 2:
            return None
        return q[0], q[1]
    if not isinstance(q, torch.Tensor) or q.dim() != 3 or q.shape[2] != LATENT + ROPE:
        return None
    return q[..., :LATENT], q[..., LATENT:]


def cache_ok(kv_cache: torch.Tensor, kv_cache_dtype: str) -> bool:
    """A paged latent cache the kernel reads: bf16 rows of 576 (16-byte
    aligned), or int8_per_token_head rows of 584 bytes (8-byte aligned)."""
    if kv_cache.dim() != 3 or kv_cache.stride(2) != 1 or kv_cache.shape[1] % 16:
        return False
    if kv_cache.dtype == torch.bfloat16:
        return (
            kv_cache.shape[2] == LATENT + ROPE
            and kv_cache.stride(0) % 8 == 0
            and kv_cache.stride(1) % 8 == 0
            and kv_cache.data_ptr() % 16 == 0
        )
    return (
        kv_cache.dtype == torch.int8
        and kv_cache_dtype == "int8_per_token_head"
        and kv_cache.shape[2] == INT8_ROW_BYTES
        and kv_cache.stride(0) % 8 == 0
        and kv_cache.stride(1) % 8 == 0
        and kv_cache.data_ptr() % 8 == 0
    )


def mla_decode_ok(impl, q_nope, q_pe, kv_cache, attn_metadata) -> bool:
    from vllm import envs

    decode = getattr(attn_metadata, "decode", None)
    if decode is None or envs.VLLM_BATCH_INVARIANT:
        return False
    if (
        getattr(impl, "decode_sliding_window", None) is not None
        or getattr(impl, "dcp_world_size", 1) != 1
        or impl.kv_lora_rank != LATENT
    ):
        return False
    seq_lens, block_table = decode.seq_lens, decode.block_table
    nseq = seq_lens.shape[0]
    rows = q_nope.shape[0] if q_nope.dim() == 3 else -1
    return (
        _rows_ok(q_nope, LATENT)
        and _rows_ok(q_pe, ROPE)
        and tuple(q_pe.shape[:2]) == tuple(q_nope.shape[:2])
        and cache_ok(kv_cache, getattr(impl, "kv_cache_dtype", "auto"))
        and nseq > 0
        and rows % nseq == 0
        and seq_lens.dtype == torch.int32
        and seq_lens.dim() == 1
        and seq_lens.is_contiguous()
        and block_table.dtype == torch.int32
        and block_table.dim() == 2
        and block_table.stride(1) == 1
        and block_table.shape[0] >= nseq
    )


def make_forward_mqa(fork, raon_only: bool = True):
    """`TritonMLAImpl.forward_mqa` on `strix::mla_decode_bf16`, `fork` (the
    fork's unbound method) for everything else. raon_only: only impls marked
    by the Raon1MiniMLA hook (hot_ab candidates pass False: geometry only)."""

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        if raon_only and not getattr(self, "_strix_mla_decode", False):
            return fork(self, q, kv_c_and_k_pe_cache, attn_metadata, layer)
        parts = split_query(q)
        if parts is None or not mla_decode_ok(
            self, parts[0], parts[1], kv_c_and_k_pe_cache, attn_metadata
        ):
            _log_once("libstrix: MLA decode -> fork Triton (geometry)")
            return fork(self, q, kv_c_and_k_pe_cache, attn_metadata, layer)
        _log_once(
            "libstrix: MLA decode -> strix mla_decode_bf16 (%s KV)",
            "int8" if kv_c_and_k_pe_cache.dtype == torch.int8 else "bf16",
        )
        decode = attn_metadata.decode
        max_len = self._vllm_config.model_config.max_model_len
        out = mla_decode(
            parts[0],
            parts[1],
            kv_c_and_k_pe_cache,
            decode.seq_lens,
            decode.block_table,
            self.scale,
            bool(getattr(attn_metadata, "causal", True)),
            max_len,
        )
        # The LSE only feeds the decode-context-parallel merge, which keeps
        # the fork's kernels (mla_decode_ok).
        return out, None

    forward_mqa.__wrapped__ = fork  # type: ignore[attr-defined]
    forward_mqa.strix_wrapped = True  # type: ignore[attr-defined]
    return forward_mqa


def _mark_raon_mla(model_mod) -> None:
    """Marks the MLA impl of every Raon1MiniMLA built from now on."""
    cls = model_mod.Raon1MiniMLA
    if getattr(cls.__init__, "strix_wrapped", False):
        return
    fork_init = cls.__init__

    def __init__(self, *args, **kwargs):
        fork_init(self, *args, **kwargs)
        impl = getattr(getattr(getattr(self, "mla_attn", None), "mla_attn", None), "impl", None)
        if impl is not None:
            impl._strix_mla_decode = True

    __init__.strix_wrapped = True  # type: ignore[attr-defined]
    cls.__init__ = __init__


def register() -> None:
    from strix_vllm import disabled

    if disabled("mla_decode") or not has_op():
        return
    try:
        from vllm.models.raon1_mini.amd import model
        from vllm.v1.attention.backends.mla import triton_mla
    except ImportError:
        return
    impl = triton_mla.TritonMLAImpl
    if not hasattr(impl, "forward_mqa") or not hasattr(model, "Raon1MiniMLA"):
        return
    # Idempotent: a second register() must not wrap the wrapper (its fallback
    # would be itself) nor mark the constructor twice.
    if not getattr(impl.forward_mqa, "strix_wrapped", False):
        impl.forward_mqa = make_forward_mqa(impl.forward_mqa)
    _mark_raon_mla(model)

