# SPDX-License-Identifier: GPL-3.0-only
"""Prefill, decode and verify attention (bf16, int8 or k8v4 KV) inside TRITON_ATTN.

The plugin overrides the TRITON_ATTN backend with a subclass, so no
--attention-backend change is needed. `route` picks the kernel of a batch:

  prefill  strix.attn_prefill, 16-query tiles
  verify   strix.attn_prefill split-KV, for speculative-verify batches
  decode   strix.attn_decode, one query per sequence, split-KV
  rows     strix.attn_rows, int8 / k8v4 KV: decode and causal verify batches
           with the query counts of ROWS_QUERIES (every (row, head) pair of a
           KV head in one block, keys read once)
  triton   the parent's kernel, for every other batch

The (head_dim, GQA, sinks, window, KV dtype) each kernel takes come from the
kernel table (python/strix/registry.py) and are not repeated here, so the gate
cannot drift from the geometries the HIP dispatch accepts.

On int8 KV (vLLM's int8_per_token_head) both ops read the byte cache: the
parent's `_pth_key_value_caches`/`_k_scale_cache` views are handed straight to
the op, which folds the per-key scales into the scores (K) and the softmax
weights (V). The cache write of such a layer (`do_kv_cache_update`, every
layer at every step) runs strix.kv_cache_write_i8, bit for bit the fork's
Triton `_reshape_cache_per_token_head` (STRIX_DISABLE=kv_write keeps it).

On k8v4 KV (`k8v4_per_token_head`), K keeps the identical int8 + fp32 scale
layout while V packs 2 uint4 nibbles/byte (`D // 2` uint8 bytes) with group-64
packed fp16 `(scale, zero)` (`(D // 64) * 4` bytes): `strix.kv_cache_write_k8v4`
writes the packed row and `attn_decode` / `attn_rows` / `attn_prefill` dequant
V inline in registers.

Verify batches on full-attention layers (causal, no window) of one sequence
take the launch measured fastest for their geometry, KV dtype and query count
(VERIFY_TABLE: more splits, smaller packed tiles) where it beat the
VERIFY_SPLITS route at every depth. CUDA graphs fix the grid at capture (for
max_seq_len = max_model_len), so on the device each tile uses only the
segments its own keys fill (`split_keys`). STRIX_DISABLE=attn_verify_fill keeps
the VERIFY_SPLITS route for every batch.
"""

import os
from typing import NamedTuple

import torch

from strix_vllm import disabled


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


# Batches with max_query_len >= PREFILL_MIN_QUERY run the prefill kernel,
# batches with 2..VERIFY_MAX_QUERY queries (speculative verify: one 16-query
# tile per sequence) the split-KV variant where the table has a split_kv row.
PREFILL_MIN_QUERY = 64
VERIFY_MAX_QUERY = 16

# The band between them (causal batches of VERIFY_MAX_QUERY + 1 to
# PREFILL_MIN_QUERY - 1 queries: a short turn on a cached prefix, a prompt's
# last chunk, a chunk next to decodes; non-causal draft blocks of more than
# VERIFY_MAX_QUERY queries) runs, by STRIX_ATTN_MID:
#   split    attn_prefill split-KV (16-query tiles, mid_splits segments, or
#            STRIX_ATTN_MID_SPLITS of them; default, >=1.64x over Triton
#            across all 432 points of bench/kernels/attn_mid.py);
#   prefill  attn_prefill unsplit, as a batch of >= PREFILL_MIN_QUERY;
#   off      the parent's Triton kernel.
# The kernel tiles any query count either way (unsplit prefill already serves
# the short sequences of a batch whose longest has >= PREFILL_MIN_QUERY).
MID_MODES = ("off", "prefill", "split")
MID_MODE = os.environ.get("STRIX_ATTN_MID", "").strip().lower() or "split"
if MID_MODE not in MID_MODES:
    import warnings

    warnings.warn(f"STRIX_ATTN_MID={MID_MODE!r} is not one of {', '.join(MID_MODES)}: off",
                  stacklevel=1)
    MID_MODE = "off"
MID_SPLITS = _env_int("STRIX_ATTN_MID_SPLITS", 0)

# Split-KV grids. Blocks of one launch read equal shares of the keys, so a
# count just past what the GPU holds at once leaves a short tail round: the
# grid (sequences x KV heads x splits) is sized to fit, per geometry.
#
# Decode: the grid's blocks, by (head_dim, GQA, KV dtype); 80 elsewhere.
DECODE_BLOCKS = {
    (256, 8, "bf16"): 40,
    (256, 8, "int8"): 40,
    (256, 6, "int8"): 40,
    (512, 8, "bf16"): 40,
    (512, 8, "int8"): 40,
    (128, 16, "bf16"): 100,
    (64, 4, "int8"): 160,
}
DECODE_MAX_SPLITS = 30
# Fewer than DECODE_MAX_SPLITS where more measured slower (int8 head 64).
DECODE_SPLIT_CAP = {(64, 4, "int8"): 10}
DECODE_SPLIT_KEYS = 96  # keys per split at least

# attn_rows (int8 KV, causal): the query counts per sequence it takes by
# (head_dim, GQA), where it measured faster than attn_decode / the verify
# launch (CUDA graphs, 2k-128k keys); the grid's blocks (sequences x KV heads x
# segments) and at most ROWS_MAX_SPLITS segments, each of at least
# ROWS_SPLIT_KEYS keys of the sequence (sized on the device).
ROWS_QUERIES: dict[tuple[int, int], tuple[int, int]] = {
    (512, 8): (1, 8),
    (256, 6): (2, 5),
    (256, 8): (2, 8),
    (128, 16): (2, 2),
}
ROWS_BLOCKS = 40
ROWS_MAX_SPLITS = 20
ROWS_SPLIT_KEYS = _env_int("STRIX_ROWS_SPLIT_KEYS", 256)

# Verify: the splits at up to so many sequences x KV heads, by (head_dim, GQA,
# window); None is every larger batch. A geometry not listed uses `num_splits`.
VERIFY_SPLITS = {
    (64, 4, False): ((8, 15), (32, 20), (64, 15), (None, 5)),
    (128, 4, True): ((8, 7), (16, 5), (None, 3)),
    (128, 8, False): ((4, 20), (16, 15), (None, 10)),
    (128, 8, True): ((16, 7), (None, 5)),
    (128, 16, False): ((2, 15), (None, 5)),
    (128, 16, True): ((2, 15), (8, 5), (None, 2)),
    (256, 2, True): ((8, 5), (16, 3), (None, 2)),
    # Qwen3.8-27B (24q/4kv, int8 KV 8 q/seq): measured 1.06x-1.53x vs s32 across seqs=2,4,8.
    (256, 6, False): ((8, 20), (32, 10), (None, 5)),
    (256, 8, False): ((2, 30), (8, 15), (None, 7)),
    (512, 8, False): ((4, 10), (16, 5), (None, 3)),
}
VERIFY_SPLIT_KEYS = 64  # keys per split at least

# Verify on full-attention layers (`verify_launch`): the launch measured
# fastest per (head_dim, GQA, KV dtype, KV heads) and queries per sequence, one
# sequence, at 8k, 32k and 128k of context (profiles/arch-runs/fixes5:
# verify-fill.json and the rounds / tiles / splits sweeps of
# bench/kernels/attn_verify_fill.py). An entry is (fewest queries, most
# queries, splits, packed row tiles or 0 for the default), each a query count
# that was measured; it was no slower than the VERIFY_SPLITS route at any of
# the three depths and faster by more than 1 % on average. Every other case (a
# geometry, KV dtype or query count not listed, more than one sequence) keeps
# that route. The splits are the grid at capture; on the GPU a tile uses at
# most one segment per VERIFY_FILL_SPLIT_KEYS (256) of its own keys, so a
# shallow context runs fewer segments in the same graph.
VERIFY_TABLE = {
    # Qwen3.8-27B (24 q / 4 KV heads).
    (256, 6, "bf16", 4): ((3, 4, 50, 2), (8, 8, 30, 0), (16, 16, 20, 0)),
    (256, 6, "int8", 4): ((3, 4, 50, 2), (8, 8, 40, 0), (16, 16, 20, 0)),
    # Flint (32 / 4).
    (128, 8, "bf16", 4): ((3, 4, 50, 0), (8, 8, 50, 0), (16, 16, 30, 0)),
    (128, 8, "int8", 4): ((3, 4, 60, 0), (8, 8, 60, 0), (16, 16, 30, 0)),
    # gemma-4-26B full layers (16 / 2): int8 only.
    (512, 8, "int8", 2): ((3, 3, 40, 2), (4, 4, 60, 2), (8, 8, 30, 2)),
    # gemma-4-31B full layers (32 / 4).
    (512, 8, "bf16", 4): ((3, 4, 20, 2),),
    (512, 8, "int8", 4): ((3, 3, 20, 2), (4, 4, 30, 2), (8, 8, 10, 2)),
    # Muse-Glimmer (32 / 2): int8 only.
    (128, 16, "int8", 2): ((3, 4, 60, 4), (8, 8, 60, 8)),
    # Qwen3.6-35B-A3B and LFM2.5: the VERIFY_SPLITS route measured faster.
}
VERIFY_FILL_SPLIT_KEYS = _env_int("STRIX_VERIFY_SPLIT_KEYS", 256)
# Sweeps: fix the splits and / or the tiles of every fill-eligible verify
# launch, listed in VERIFY_TABLE or not (bench/kernels/attn_verify_fill.py).
VERIFY_FIXED_SPLITS = _env_int("STRIX_VERIFY_SPLITS", 0)
VERIFY_FIXED_TILES = _env_int("STRIX_VERIFY_TILES", -1)
# Row tiles per block of each geometry's default packed launch
# (attn_prefill_bf16.hip packs a split launch of at most 12 queries per
# sequence, or any with pack_tiles); VERIFY_TABLE's other tile counts are the
# smaller packed tiles built there.
PACKED_TILES = {(256, 6): 3, (256, 8): 4, (512, 8): 8, (128, 16): 16, (128, 8): 4, (64, 4): 2}
MAX_SPLITS = 64  # attn_prefill_bf16 takes 1..64


class Kernels(NamedTuple):
    """The strix kernels one attention layer may run."""

    head_dim: int
    gqa: int
    window: bool
    prefill: bool
    verify: frozenset[str]  # KV dtypes ("bf16", "int8")
    decode: frozenset[str]
    # Verify batches size their grid to the GPU (`verify_fill`).
    fill: bool = False
    # strix.attn_rows takes the layer's int8 decode and verify batches.
    rows: bool = False


def layer_kernels(head_dim: int, gqa: int, sinks: bool, window: bool) -> Kernels:
    """The kernel table rows a layer of this geometry matches."""
    import strix

    def built(op: str, **where) -> bool:
        return (head_dim, gqa) in strix.geometries(
            op, "head_dim", "gqa", sinks=sinks, window=window, **where
        )

    # STRIX_DISABLE=attn_decode keeps the vendored Triton kernel out and must
    # keep this one off with it; STRIX_DISABLE=attn_prefill disables prefill
    # and verify while still allowing decode, rows and kv_write to run.
    kvs = ("bf16", "int8", "k8v4")
    prefill_on = not disabled("attn_prefill")
    decode = () if disabled("attn_decode") else kvs
    return Kernels(
        head_dim=head_dim,
        gqa=gqa,
        window=window,
        prefill=prefill_on and built("attn_prefill"),
        verify=frozenset(
            kv for kv in kvs if prefill_on and built("attn_prefill", split_kv=True, kv_dtype=kv)
        ),
        decode=frozenset(kv for kv in decode if built("attn_decode", kv_dtype=kv)),
        fill=not window
        and (head_dim, gqa) in PACKED_TILES
        and not disabled("attn_verify_fill"),
        rows=not disabled("attn_rows")
        and (head_dim, gqa) in strix.geometries("attn_rows", "head_dim", "gqa", sinks=sinks, window=window),
    )


def route(
    kernels: Kernels,
    max_query_len: int,
    num_seqs: int,
    kv_dtype: str,
    max_seq_len: int,
    window_left: int,
    num_kv_heads: int,
    causal: bool = True,
) -> tuple[str, int]:
    """The kernel a batch runs ("decode", "prefill", "verify", "rows" or
    "triton") and its split-KV count (0 for Triton, which picks its own)."""
    blocks = num_seqs * num_kv_heads
    if not causal:
        # Draft blocks (DFlash / DSpark): the verify kernel with the keys after
        # the query visible too; no single-query decode kernel.
        keys = visible_keys(max_seq_len, window_left, max_query_len)
        if 2 <= max_query_len <= VERIFY_MAX_QUERY and kv_dtype in kernels.verify:
            return "verify", verify_splits(kernels, keys, blocks, max_seq_len)
        if VERIFY_MAX_QUERY < max_query_len < PREFILL_MIN_QUERY:
            mid = mid_route(kernels, kv_dtype, keys, blocks, max_seq_len)
            if mid is not None:
                return mid
        return "triton", 0
    keys = visible_keys(max_seq_len, window_left, max(1, max_query_len))
    if kernels.rows and kv_dtype in ("int8", "k8v4") and causal:
        lo, hi = ROWS_QUERIES.get((kernels.head_dim, kernels.gqa), (1, 0))
        if lo <= max_query_len <= hi:
            return "rows", rows_splits(blocks)
    if max_query_len == 1 and kv_dtype in kernels.decode:
        return "decode", decode_splits(kernels, kv_dtype, keys, blocks)
    if max_query_len >= PREFILL_MIN_QUERY and kernels.prefill:
        return "prefill", 1
    if 2 <= max_query_len <= VERIFY_MAX_QUERY and kv_dtype in kernels.verify:
        splits = verify_splits(kernels, keys, blocks, max_seq_len)
        launch = verify_launch(kernels, kv_dtype, max_query_len, num_seqs, num_kv_heads)
        if launch is not None:
            return "verify", verify_fill(launch, keys, splits)
        return "verify", splits
    if VERIFY_MAX_QUERY < max_query_len < PREFILL_MIN_QUERY:
        mid = mid_route(kernels, kv_dtype, keys, blocks, max_seq_len)
        if mid is not None:
            return mid
    return "triton", 0


def mid_splits(kernels: Kernels, keys: int) -> int:
    """Split count of a mid-band (17-63 query) batch.

    Fitted across all 432 points of bench/kernels/attn_mid.py (8 models,
    worst 1.64x, geomean 6.60x vs Triton): 5 splits for head_dim >= 256,
    7 for narrower heads, capped at one split per 512 visible keys.
    """
    base = 5 if kernels.head_dim >= 256 else 7
    return max(1, min(base, keys // 512))


def mid_route(
    kernels: Kernels, kv_dtype: str, keys: int, blocks: int, max_seq_len: int
) -> tuple[str, int] | None:
    """The launch of a batch in the band between verify and prefill (see
    MID_MODE): ("prefill", 1) unsplit, ("prefill", n) split-KV over n segments,
    or None for the parent's Triton kernel."""
    if MID_MODE == "prefill" and kernels.prefill:
        return "prefill", 1
    if MID_MODE == "split" and kv_dtype in kernels.verify:
        n = MID_SPLITS if MID_SPLITS > 0 else mid_splits(kernels, keys)
        return "prefill", max(1, min(MAX_SPLITS, n))
    return None


def rows_splits(blocks: int) -> int:
    """Segments per sequence of an attn_rows launch over `blocks` sequences x
    KV heads. The kernel uses one per ROWS_SPLIT_KEYS of a sequence's keys at
    most, so one count serves every depth (CUDA graphs)."""
    return max(1, min(ROWS_MAX_SPLITS, ROWS_BLOCKS // max(1, blocks)))


def visible_keys(max_seq_len: int, window_left: int, queries: int = 1) -> int:
    """Keys that `queries` consecutive query tokens see between them."""
    if window_left < 0:
        return max_seq_len
    return min(max_seq_len, window_left + queries)


def non_causal_window(window_left: int) -> int:
    """attn_prefill's window argument of a non-causal (draft) batch."""
    return -2 if window_left < 0 else -3 - window_left


def decode_splits(kernels: Kernels, kv_dtype: str, keys: int, blocks: int) -> int:
    """Split count of a decode batch of `blocks` = sequences x KV heads.

    Decode CUDA graphs are captured with max_seq_len = max_model_len, so in
    practice `keys` matters on windowed layers only.
    """
    lookup_kv = "int8" if kv_dtype == "k8v4" else kv_dtype
    key = (kernels.head_dim, kernels.gqa, lookup_kv)
    splits = min(
        DECODE_SPLIT_CAP.get(key, DECODE_MAX_SPLITS),
        DECODE_BLOCKS.get(key, 80) // max(1, blocks),
    )
    if lookup_kv == "int8" and kernels.head_dim >= 128 and not kernels.window and splits < 3:
        # Too many blocks for the grid: many short segments measured faster
        # than one or two long ones.
        splits = 7 if kernels.head_dim >= 256 else 10
    return max(1, min(splits, -(-keys // DECODE_SPLIT_KEYS)))


def num_splits(max_seq_len: int) -> int:
    """About one split-KV segment per 1k keys, at most 32."""
    return max(1, min(32, (max_seq_len + 1023) // 1024))


def verify_splits(kernels: Kernels, keys: int, blocks: int, max_seq_len: int) -> int:
    """Split count of a verify batch of `blocks` = sequences x KV heads."""
    steps = VERIFY_SPLITS.get((kernels.head_dim, kernels.gqa, kernels.window))
    if steps is None:
        return num_splits(max_seq_len)
    splits = next(n for most, n in steps if most is None or blocks <= most)
    return max(1, min(splits, -(-keys // VERIFY_SPLIT_KEYS)))


def verify_launch(
    kernels: Kernels, kv_dtype: str, queries: int, num_seqs: int, num_kv_heads: int
) -> tuple[int, int] | None:
    """(splits, packed tiles) of a verify batch on a full-attention layer from
    VERIFY_TABLE (or the sweep overrides), or None for the VERIFY_SPLITS
    route."""
    if not kernels.fill:
        return None
    entry = None
    if num_seqs == 1:
        lookup_kv = "int8" if kv_dtype == "k8v4" else kv_dtype
        rows = VERIFY_TABLE.get((kernels.head_dim, kernels.gqa, lookup_kv, num_kv_heads), ())
        entry = next(((n, t) for lo, hi, n, t in rows if lo <= queries <= hi), None)
    if VERIFY_FIXED_SPLITS <= 0 and VERIFY_FIXED_TILES < 0:
        return entry
    splits, tiles = entry or (0, 0)
    if VERIFY_FIXED_SPLITS > 0:
        splits = VERIFY_FIXED_SPLITS
    if VERIFY_FIXED_TILES >= 0:
        tiles = VERIFY_FIXED_TILES
    return splits, tiles


def verify_fill(launch: tuple[int, int], keys: int, fallback: int) -> int:
    """Split count of a `verify_launch` launch: its splits (`fallback`, the
    VERIFY_SPLITS count, when a sweep fixes only the tiles), at most one
    segment per VERIFY_FILL_SPLIT_KEYS keys of `keys` (the capture length)."""
    splits = launch[0] or fallback
    if VERIFY_FILL_SPLIT_KEYS > 0:
        splits = min(splits, max(1, keys // VERIFY_FILL_SPLIT_KEYS))
    return max(1, min(MAX_SPLITS, splits))


def verify_args(
    kernels: Kernels,
    kernel: str,
    kv_dtype: str,
    queries: int,
    num_seqs: int,
    num_kv_heads: int,
    window_left: int,
    causal: bool = True,
) -> dict[str, int]:
    """The extra strix.attn_prefill arguments of a verify launch that
    `verify_launch` picked: each tile's segments by its own keys (split_keys)
    and the packed tiles; none for any other launch."""
    if kernel != "verify" or not causal or window_left >= 0:
        return {}
    launch = verify_launch(kernels, kv_dtype, queries, num_seqs, num_kv_heads)
    if launch is None:
        return {}
    args = {"split_keys": max(0, VERIFY_FILL_SPLIT_KEYS)}
    if launch[1]:
        args["pack_tiles"] = launch[1]
    return args


# Head sizes strix.kv_cache_write_i8 / kv_cache_write_k8v4 are built for.
KV_WRITE_HEADS = (64, 128, 256, 512)
K8V4_V_GROUP_SIZE = 64
_kv_write_logged = False
_kv_write_k8v4_logged = False


def k8v4_content_bytes(head_size: int) -> int:
    """Packed byte width of one (slot, head) row for k8v4_per_token_head:
    [K (D B int8) | K_scale (4 B fp32) | V (D/2 B uint8) | V_meta ((D/64)*4 B fp16x2)].
    """
    if head_size not in KV_WRITE_HEADS:
        raise ValueError(f"k8v4_per_token_head unsupported head_size={head_size}")
    return head_size + 4 + (head_size // 2) + (head_size // K8V4_V_GROUP_SIZE) * 4


def k8v4_kv_views(
    kv_cache: torch.Tensor, head_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Carve (key_cache, value_cache, k_scale, v_scale) views from a logical
    [num_blocks, num_kv_heads, block_size, content] byte k8v4 cache tensor
    (either HND or NHD physical strides).
    """
    num_blocks, nkv, block_size, content = kv_cache.shape
    v_bytes = head_size // 2
    gv = head_size // K8V4_V_GROUP_SIZE
    need = k8v4_content_bytes(head_size)
    if content < need or kv_cache.element_size() != 1:
        raise ValueError(
            f"k8v4_kv_views: expected byte cache with content >= {need}, "
            f"got shape={tuple(kv_cache.shape)} dtype={kv_cache.dtype}"
        )
    s_blk, s_head, s_slot, s_c = kv_cache.stride()
    base_off = kv_cache.storage_offset()
    if s_c != 1 or (s_blk | s_head | s_slot | base_off) % 4 != 0:
        raise ValueError(
            f"k8v4_kv_views: cache strides/offset must be 4-byte aligned, "
            f"got stride={(s_blk, s_head, s_slot, s_c)} offset={base_off}"
        )
    raw = kv_cache.untyped_storage()
    dev = kv_cache.device
    base_i8 = torch.tensor([], dtype=torch.int8, device=dev).set_(raw)
    base_u8 = torch.tensor([], dtype=torch.uint8, device=dev).set_(raw)
    base_f32 = torch.tensor([], dtype=torch.float32, device=dev).set_(raw)
    base_f16 = torch.tensor([], dtype=torch.float16, device=dev).set_(raw)

    key_cache = torch.as_strided(
        base_i8, (num_blocks, block_size, nkv, head_size), (s_blk, s_slot, s_head, 1), base_off
    )
    k_scale = torch.as_strided(
        base_f32,
        (num_blocks, block_size, nkv),
        (s_blk // 4, s_slot // 4, s_head // 4),
        (base_off + head_size) // 4,
    )
    value_cache = torch.as_strided(
        base_u8,
        (num_blocks, block_size, nkv, v_bytes),
        (s_blk, s_slot, s_head, 1),
        base_off + head_size + 4,
    )
    v_scale = torch.as_strided(
        base_f16,
        (num_blocks, block_size, nkv, gv, 2),
        (s_blk // 2, s_slot // 2, s_head // 2, 2, 1),
        (base_off + head_size + 4 + v_bytes) // 2,
    )
    return key_cache, value_cache, k_scale, v_scale


def _log_kv_write() -> None:
    global _kv_write_logged
    if _kv_write_logged:
        return
    _kv_write_logged = True
    from vllm.logger import init_logger

    init_logger(f"vllm.{__name__}").info(
        "libstrix: int8 KV cache write -> strix kv_cache_write_i8"
    )


def _log_kv_write_k8v4() -> None:
    global _kv_write_k8v4_logged
    if _kv_write_k8v4_logged:
        return
    _kv_write_k8v4_logged = True
    from vllm.logger import init_logger

    init_logger(f"vllm.{__name__}").info(
        "libstrix: k8v4 KV cache write -> strix kv_cache_write_k8v4"
    )


def kv_write_ok(int8_per_token_head: bool, writes_cache: bool, head_size: int) -> bool:
    """Whether a layer's KV cache writes go to strix.kv_cache_write_i8: an
    int8_per_token_head cache, a layer that writes one (not encoder
    attention), a built head size; STRIX_DISABLE=kv_write keeps the fork's
    Triton _reshape_cache_per_token_head."""
    return (
        int8_per_token_head
        and writes_cache
        and head_size in KV_WRITE_HEADS
        and not disabled("kv_write")
    )


def kv_write_k8v4_ok(k8v4_per_token_head: bool, writes_cache: bool, head_size: int) -> bool:
    """Whether a layer's KV cache writes go to strix.kv_cache_write_k8v4."""
    return (
        k8v4_per_token_head
        and writes_cache
        and head_size in KV_WRITE_HEADS
        and not disabled("kv_write")
    )


def kv_write_call_ok(key, value, kv_cache, slot_mapping) -> bool:
    """The per-call checks of strix.kv_cache_write_i8 (anything else goes to
    the parent's Triton kernel): bf16 K / V of one head size with a
    contiguous last dim, the packed int8 cache, a contiguous int64 / int32
    slot mapping covering every token."""
    return (
        key.dtype == value.dtype == torch.bfloat16
        and kv_cache.dtype == torch.int8
        and key.dim() == 3
        and key.shape == value.shape
        and key.shape[2] in KV_WRITE_HEADS
        and key.stride(2) == value.stride(2) == 1
        and slot_mapping.dtype in (torch.int64, torch.int32)
        and slot_mapping.dim() == 1
        and slot_mapping.stride(0) == 1
        and slot_mapping.shape[0] >= key.shape[0]
    )


def kv_write_k8v4_call_ok(key, value, kv_cache, slot_mapping) -> bool:
    """The per-call checks of strix.kv_cache_write_k8v4."""
    return (
        key.dtype == value.dtype == torch.bfloat16
        and kv_cache.dtype in (torch.uint8, torch.int8)
        and key.dim() == 3
        and key.shape == value.shape
        and key.shape[2] in KV_WRITE_HEADS
        and key.stride(2) == value.stride(2) == 1
        and slot_mapping.dtype in (torch.int64, torch.int32)
        and slot_mapping.dim() == 1
        and slot_mapping.stride(0) == 1
        and slot_mapping.shape[0] >= key.shape[0]
    )


def kv_write(key, value, key_cache, value_cache, k_scale, v_scale, slot_mapping) -> None:
    torch.ops.strix.kv_cache_write_i8(
        key, value, key_cache, value_cache, k_scale, v_scale, slot_mapping
    )


def kv_write_k8v4(key, value, key_cache, value_cache, k_scale, v_scale, slot_mapping) -> None:
    torch.ops.strix.kv_cache_write_k8v4(
        key, value, key_cache, value_cache, k_scale, v_scale, slot_mapping
    )


def _extensible_kv_cache_off() -> None:
    """Default vLLM's extensible KV cache off (an explicit setting stands).

    The gfx1151 Triton kernel splits a KV view past 2 GiB into up to four
    pieces for 32-bit addressing and passes each piece's base pointer. The
    extensible cache maps its pages only after warmup, so during warmup a
    piece's base is unmapped and Triton's launcher refuses it ("Pointer
    argument ... cannot be accessed from Triton"). Sizing the cache the
    classic way plans as much KV here (Qwen3.8-Flash-Next, 0.85: 1,110,621
    tokens against 1,057,882).
    """
    from vllm.config import VllmConfig

    orig = getattr(VllmConfig, "_resolve_extensible_kv_cache", None)
    if orig is None:
        return
    orig = getattr(orig, "strix_orig", orig)  # wrap once

    def _resolve_extensible_kv_cache(self) -> None:
        cache = self.cache_config
        if (
            not cache._extensible_kv_cache_resolved
            and cache.enable_extensible_kv_cache is None
        ):
            cache.enable_extensible_kv_cache = False
        orig(self)

    _resolve_extensible_kv_cache.strix_orig = orig
    VllmConfig._resolve_extensible_kv_cache = _resolve_extensible_kv_cache


def register() -> None:
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )

    if not disabled("attn_decode"):
        # Batches the strix kernels do not take run the fork's gfx1151-tuned
        # Triton kernel; TRITON_ATTN looks the function up in its module at
        # call time.
        from vllm.v1.attention.backends import triton_attn

        from strix_vllm import triton_unified_attention

        triton_attn.unified_attention = triton_unified_attention.unified_attention
        _extensible_kv_cache_off()

    if (
        disabled("attn_prefill")
        and disabled("attn_decode")
        and disabled("attn_rows")
        and disabled("kv_write")
    ):
        return
    register_backend(
        AttentionBackendEnum.TRITON_ATTN,
        "strix_vllm.attn.StrixTritonAttentionBackend",
    )


def _classes():
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends import triton_attn
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionBackend,
        TritonAttentionImpl,
        TritonAttentionMetadataBuilder,
    )
    from vllm.v1.kv_cache_interface import KVQuantMode

    k8v4_mode = getattr(KVQuantMode, "K8V4_PER_TOKEN_HEAD", None)

    class StrixTritonAttentionImpl(TritonAttentionImpl):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._is_k8v4 = k8v4_mode is not None and self._kv_quant_mode == k8v4_mode
            self._k8v4_views_key = None
            self._k8v4_views_val = None
            # Which kernel a batch gets depends on the batch (`route`); what
            # this layer's geometry allows is resolved once.
            self._kernels = layer_kernels(
                self.head_size,
                self.num_heads // self.num_kv_heads,
                sinks=self.sinks is not None,
                window=self.sliding_window[0] >= 0,
            )
            allowed_modes = (
                (KVQuantMode.NONE, KVQuantMode.INT8_PER_TOKEN_HEAD, k8v4_mode)
                if k8v4_mode is not None
                else (KVQuantMode.NONE, KVQuantMode.INT8_PER_TOKEN_HEAD)
            )
            self._strix_ok = (
                self.attn_type == AttentionType.DECODER
                and self._kv_quant_mode in allowed_modes
                and (self._kernels.prefill or bool(self._kernels.decode) or self._kernels.rows)
                and self.alibi_slopes is None
                # No window, or vLLM's decoder window (window - 1, 0).
                and (
                    tuple(self.sliding_window) == (-1, -1)
                    or (self.sliding_window[0] >= 0 and self.sliding_window[1] == 0)
                )
                and not self.logits_soft_cap
                and self.chunk_lookback == -1
            )
            writes_cache = self.attn_type not in (
                AttentionType.ENCODER_ONLY,
                AttentionType.ENCODER,
            )
            self._kv_write_ok = kv_write_ok(
                self._kv_quant_mode == KVQuantMode.INT8_PER_TOKEN_HEAD,
                writes_cache,
                self.head_size,
            )
            self._kv_write_k8v4_ok = kv_write_k8v4_ok(
                self._is_k8v4,
                writes_cache,
                self.head_size,
            )
            if self._kv_write_ok:
                _log_kv_write()
            if self._kv_write_k8v4_ok:
                _log_kv_write_k8v4()

        def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
            # k8v4_per_token_head: strix.kv_cache_write_k8v4 writes int8 K +
            # fp32 k_scale + group-64 packed uint4 V + fp16 (scale, zero).
            if getattr(self, "_kv_write_k8v4_ok", False) and kv_write_k8v4_call_ok(
                key, value, kv_cache, slot_mapping
            ):
                kv_write_k8v4(key, value, *self._k8v4_kv_views(kv_cache), slot_mapping)
                return
            # int8_per_token_head: strix.kv_cache_write_i8 writes the codes
            # and scales the parent's Triton kernel would, bit for bit.
            if self._kv_write_ok and kv_write_call_ok(key, value, kv_cache, slot_mapping):
                kv_write(key, value, *self._int8_kv_views(kv_cache), slot_mapping)
                return
            super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)

        def _k8v4_kv_views(self, kv_cache):
            """Cached (key_cache, value_cache, k_scale, v_scale) views of the
            packed k8v4 cache, invalidated when shape/strides/storage change."""
            key = (
                kv_cache.shape,
                kv_cache.stride(),
                kv_cache.storage_offset(),
                kv_cache.untyped_storage().data_ptr(),
            )
            if getattr(self, "_k8v4_views_key", None) != key:
                self._k8v4_views_val = k8v4_kv_views(kv_cache, self.head_size)
                self._k8v4_views_key = key
            return self._k8v4_views_val

        def _k8v4_triton_fallback(
            self, layer, query, kv_cache, attn_metadata, output, output_scale
        ):
            """Rare fallback for k8v4_per_token_head batches that cannot use
            the HIP kernels (e.g. Gemma-4 multimodal mm_prefix bidirectional
            prefill or RSWA): dequantize only the active blocks referenced by
            this batch's block_table and run Triton unified_attention."""
            n = attn_metadata.num_actual_tokens
            if n == 0:
                return output
            key_cache, value_cache, k_scale, v_scale = self._k8v4_kv_views(kv_cache)
            nseq = attn_metadata.query_start_loc.shape[0] - 1
            bs = key_cache.shape[1]
            hkv = key_cache.shape[2]
            nblk = max(1, (int(attn_metadata.max_seq_len) + bs - 1) // bs)
            bt = attn_metadata.block_table[:nseq, :nblk]
            uniq, inv = torch.unique(bt.clamp_min(0), return_inverse=True)
            new_bt = inv.to(torch.int32).reshape(bt.shape)
            u = uniq.shape[0]

            k_dq = (key_cache[uniq].float() * k_scale[uniq].unsqueeze(-1)).to(query.dtype)
            vc_u = value_cache[uniq]
            vs_u = v_scale[uniq]  # [U, bs, Hkv, gv, 2] fp16
            q_v = torch.stack(
                ((vc_u & 0xF).to(torch.float16), (vc_u >> 4).to(torch.float16)),
                dim=-1,
            ).reshape(u, bs, hkv, -1, K8V4_V_GROUP_SIZE)
            v_dq = (
                (q_v * vs_u[..., 0:1] + vs_u[..., 1:2])
                .reshape(u, bs, hkv, self.head_size)
                .to(query.dtype)
            )

            mm_prefix = attn_metadata.mm_prefix_range_tensor
            if mm_prefix is not None and not getattr(layer, "use_mm_prefix", False):
                mm_prefix = None

            triton_attn.unified_attention(
                q=query[:n],
                k=k_dq,
                v=v_dq,
                out=output[:n],
                cu_seqlens_q=attn_metadata.query_start_loc,
                max_seqlen_q=attn_metadata.max_query_len,
                seqused_k=attn_metadata.seq_lens,
                max_seqlen_k=attn_metadata.max_seq_len,
                softmax_scale=self.scale,
                causal=attn_metadata.causal,
                alibi_slopes=self.alibi_slopes,
                use_alibi_sqrt=self.use_alibi_sqrt,
                window_size=self.sliding_window,
                block_table=new_bt,
                softcap=self.logits_soft_cap,
                q_descale=None,
                k_descale=None,
                v_descale=None,
                seq_threshold_3D=attn_metadata.seq_threshold_3D,
                num_par_softmax_segments=attn_metadata.num_par_softmax_segments,
                softmax_segm_output=attn_metadata.softmax_segm_output,
                softmax_segm_max=attn_metadata.softmax_segm_max,
                softmax_segm_expsum=attn_metadata.softmax_segm_expsum,
                sinks=self.sinks,
                output_scale=output_scale,
                mm_prefix_range=mm_prefix,
                rswa_prefix_lens=attn_metadata.rswa_prefix_lens,
                rswa_window=attn_metadata.rswa_window,
                kv_quant_mode=KVQuantMode.NONE,
                k_scale_cache=None,
                v_scale_cache=None,
                chunk_lookback=self.chunk_lookback,
                use_td=self.use_td,
                mm_prefix_clamp_sliding_window=getattr(
                    layer, "mm_prefix_clamp_sliding_window", False
                ),
            )
            return output

        def _int8_kv_views(self, kv_cache):
            """Byte and fp32 scale views of the packed int8 cache.

            The parent carves the scale views once, on the first call. An
            extensible KV cache backs only part of the cache during warmup
            and rebuilds its views at the final size afterwards. The parent's
            kernel reads only pointers and strides, but ours checks the
            shape, so the views are carved again when the block count or the
            storage changes.
            """
            ks = self._k_scale_cache
            if ks is not None and (
                ks.shape[0] != kv_cache.shape[0]
                or ks.untyped_storage().data_ptr()
                != kv_cache.untyped_storage().data_ptr()
            ):
                self._k_scale_cache = self._v_scale_cache = None
            key_cache, value_cache = self._pth_key_value_caches(kv_cache)
            return key_cache, value_cache, self._k_scale_cache, self._v_scale_cache

        def forward(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale=None,
            output_block_scale=None,
        ):
            kernel, splits = "triton", 0
            window_left = self.sliding_window[0]
            is_k8v4 = getattr(self, "_is_k8v4", False)
            if is_k8v4:
                kv_dtype = "k8v4"
                kv_ok = kv_cache.dtype in (torch.uint8, torch.int8)
            elif kv_cache.dtype == torch.bfloat16:
                kv_dtype = "bf16"
                kv_ok = True
            elif kv_cache.dtype == torch.int8:
                kv_dtype = "int8"
                kv_ok = True
            else:
                kv_dtype = ""
                kv_ok = False
            if (
                self._strix_ok
                and attn_metadata is not None
                and output_scale is None
                and output_block_scale is None
                and isinstance(attn_metadata.causal, bool)
                and attn_metadata.mm_prefix_range_tensor is None
                and attn_metadata.rswa_prefix_lens is None
                and query.dtype == torch.bfloat16
                and kv_ok
            ):
                kernel, splits = route(
                    self._kernels,
                    attn_metadata.max_query_len,
                    attn_metadata.query_start_loc.shape[0] - 1,
                    kv_dtype,
                    attn_metadata.max_seq_len,
                    window_left,
                    self.num_kv_heads,
                    causal=attn_metadata.causal,
                )
            if kernel == "triton":
                if (
                    is_k8v4
                    and self.attn_type == AttentionType.DECODER
                    and attn_metadata is not None
                ):
                    return self._k8v4_triton_fallback(
                        layer, query, kv_cache, attn_metadata, output, output_scale
                    )
                return super().forward(
                    layer,
                    query,
                    key,
                    value,
                    kv_cache,
                    attn_metadata,
                    output,
                    output_scale,
                    output_block_scale,
                )
            import strix

            n = attn_metadata.num_actual_tokens
            if kv_dtype == "bf16":
                # Same cache views as the parent's unquantized path.
                key_cache, value_cache = kv_cache.transpose(1, 2).split(
                    self.head_size, dim=-1
                )
                k_scale = v_scale = None
            elif kv_dtype == "k8v4":
                key_cache, value_cache, k_scale, v_scale = self._k8v4_kv_views(kv_cache)
            else:
                # Packed int8 cache: [K | K_scale | V | V_scale] per slot, and
                # the parent already carves the byte and fp32 scale views for
                # its own kernel (it also writes them on cache update).
                key_cache, value_cache, k_scale, v_scale = self._int8_kv_views(kv_cache)
            out = output[:n].view(n, self.num_heads, self.head_size)
            if kernel == "rows":
                strix.attn_rows(
                    out,
                    query[:n],
                    key_cache,
                    value_cache,
                    k_scale,
                    v_scale,
                    attn_metadata.query_start_loc,
                    attn_metadata.seq_lens,
                    attn_metadata.block_table,
                    self.scale,
                    attn_metadata.max_query_len,
                    splits,
                    ROWS_SPLIT_KEYS,
                    window_left,
                )
            elif kernel == "decode":
                strix.attn_decode(
                    out,
                    query[:n],
                    key_cache,
                    value_cache,
                    attn_metadata.seq_lens[:n],
                    attn_metadata.block_table[:n],
                    self.scale,
                    splits,
                    window_left,
                    k_scale,
                    v_scale,
                    self.sinks,
                )
            else:
                strix.attn_prefill(
                    out,
                    query[:n],
                    key_cache,
                    value_cache,
                    attn_metadata.query_start_loc,
                    attn_metadata.seq_lens,
                    attn_metadata.block_table,
                    self.scale,
                    splits,
                    window_left if attn_metadata.causal else non_causal_window(window_left),
                    k_scale,
                    v_scale,
                    self.sinks,
                    **verify_args(
                        self._kernels,
                        kernel,
                        kv_dtype,
                        attn_metadata.max_query_len,
                        attn_metadata.query_start_loc.shape[0] - 1,
                        self.num_kv_heads,
                        window_left,
                        attn_metadata.causal,
                    ),
                )
            return output

    class StrixTritonAttentionMetadataBuilder(TritonAttentionMetadataBuilder):
        # Past seq_threshold_3D (the CUDA-graph capture size nearest
        # 128 / kv_heads), decode and verify batches fall to the 2D launch,
        # which is ~2x slower per layer on gfx1151 (151 -> 105 tok/s at 33
        # sequences). Keep every schedulable batch on split-KV, as the fork
        # does, and grow the split-KV scratch to match.
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)
            max_seqs = vllm_config.scheduler_config.max_num_seqs
            old = self.seq_threshold_3D
            # old == 0 disables the 3D kernel in the fork: nothing to rescale.
            if (
                disabled("attn_decode")
                or old <= 0
                or old >= max_seqs
                or self.max_seqs_64_segments
            ):
                return
            rows = self.softmax_segm_output.size(0) // min(old, max_seqs) * max_seqs
            self.seq_threshold_3D = max_seqs
            for name in (
                "softmax_segm_output",
                "softmax_segm_max",
                "softmax_segm_expsum",
            ):
                t = getattr(self, name)
                setattr(self, name, t.new_empty((rows, *t.shape[1:])))

    class StrixTritonAttentionBackend(TritonAttentionBackend):
        @staticmethod
        def get_impl_cls() -> type[TritonAttentionImpl]:
            return StrixTritonAttentionImpl

        @staticmethod
        def get_builder_cls() -> type[TritonAttentionMetadataBuilder]:
            return StrixTritonAttentionMetadataBuilder

    return StrixTritonAttentionBackend, StrixTritonAttentionImpl


def __getattr__(name: str):
    # The registry imports the backend class by path, lazily, after vLLM's
    # attention modules are importable.
    if name in ("StrixTritonAttentionBackend", "StrixTritonAttentionImpl"):
        backend, impl = _classes()
        globals().update(
            StrixTritonAttentionBackend=backend, StrixTritonAttentionImpl=impl
        )
        return globals()[name]
    raise AttributeError(name)
