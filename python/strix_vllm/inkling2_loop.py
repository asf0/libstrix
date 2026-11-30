# SPDX-License-Identifier: GPL-3.0-only
"""Inkling2 (ROCm port) loop message controllers.

Each loop pass after the first blends a message into four streams through
rank-64 controllers: `pair = [rms(dest), rms(message)]` (bf16), `hidden =
pair @ down.T` (bf16), `gain_forget = hidden @ up.T` (fp32), then the blend
and the sublayer's RMSNorm. The port runs that as five launches (two norms,
two hipBLAS bmm of a few rows); here:

- Decode (`blend_split`, up to `SPLIT_MAX_TOKENS` tokens), two launches:
  `_down_rms_kernel` is a split-K `down` whose A load normalizes its half
  of the pair (each split lies in the `dest` or the `message` half), and
  `_up_blend_kernel` sums the split partials, rounds `hidden` to bf16 as the
  GEMM does, makes gain / forget for a column block, blends it and keeps the
  row's partial sum of squares; the last program of a stream to finish (an
  atomic count) applies the RMSNorm to the whole stream. Every phase issues
  its loads together (unrolled over the batch's rows rounded up to a power
  of 2), which pays only for 1-2 rows: from 3 rows the separate kernels
  (`blend_pieces`) are as fast, and from 5 rows faster.
- Up to `MAX_TOKENS` tokens and from `UNFUSED_MAX_TOKENS` to
  `FUSED_MIN_TOKENS`: `blend_pieces` (split-K `controllers` +
  `blend_rms_norm`, or bmm + `blend_up`).
- `MAX_TOKENS` to `UNFUSED_MAX_TOKENS` tokens: the port's blend
  (`blend_unfused`), whose hipBLAS bmm use the whole GPU.
- From `FUSED_MIN_TOKENS` (`blend_fused`), one launch: a token block per
  program does the pair norm, `down`, and `_blend_up_kernel`'s blend and
  RMSNorm; `gain_forget` (fp32, 2D wide: 95 MB per stream at 5k tokens) and
  the bf16 pair are never stored.

Crossovers from bench/kernels/inkling2_controllers.py on gfx1151 (us per
layer visit, split / pieces / unfused / fused): 2 tokens 48.5 / 58.0 /
83.7, 5: 100.8 / 59.8 / 84.6, 16: 166.9 / 71.2 / 88.3, 64: - / 192.4 /
142.2 / 378.5, 192: - / 212.5 / 278.8 / 353.1, 320: - / 358.8 / 672.2 /
382.5, 384: - / 434.8 / 776.3 / 417.3.

The older pieces (`controllers`, `blend_up`) stay as the fallback for shapes
the fused kernels do not take.
"""

from __future__ import annotations

import torch
from strix_vllm.inkling2_loop_triton import blend_rms_norm, pair_rms_norm
from vllm.triton_utils import tl, tldevice, triton

# Rows of one `controllers` / `blend_split` dot tile.
MAX_TOKENS = 16
# Batches up to this many tokens take `blend_split`.
SPLIT_MAX_TOKENS = 2
# Above MAX_TOKENS up to this many tokens, `blend_unfused`.
UNFUSED_MAX_TOKENS = 128
# From this many tokens `blend_fused`.
FUSED_MIN_TOKENS = 384
# Split-K count of `controllers`' `down`.
_K_SPLIT = 18
# Pair columns per `_down_rms_kernel` program (36 splits at D 2304).
_SPLIT_CHUNK = 128
# Columns per `_up_blend_kernel` program.
_UP_BC = 64
# `pair_rms_norm`'s eps.
_PAIR_EPS = 1e-6
# `_up_blend_kernel` counts one per stream.
_MAX_STREAMS = 64
_COUNTS: dict[torch.device, torch.Tensor] = {}


@triton.jit
def _down_kernel(
    Pair,
    Down,
    Partials,
    T,
    K: tl.constexpr,
    R: tl.constexpr,
    CHUNK: tl.constexpr,
    BK: tl.constexpr,
):
    """Partial `pair[s, :T, chunk] @ down[s, :, chunk].T` (fp32 `[16, R]`)."""
    s = tl.program_id(0)
    split = tl.program_id(1)
    rows = tl.arange(0, 16)
    ks = tl.arange(0, BK)
    rs = tl.arange(0, R)
    acc = tl.zeros((16, R), tl.float32)
    for k in range(split * CHUNK, (split + 1) * CHUNK, BK):
        p = tl.load(
            Pair + (s * T + rows[:, None]) * K + k + ks[None, :],
            rows[:, None] < T,
            other=0.0,
        )
        w = tl.load(Down + (s * R + rs[:, None]) * K + k + ks[None, :])
        acc = tl.dot(p, tl.trans(w), acc)
    tl.store(
        Partials
        + ((s * tl.num_programs(1) + split) * 16 + rows[:, None]) * R
        + rs[None, :],
        acc,
    )


@triton.jit
def _up_kernel(
    Partials,
    Up,
    Out,
    T,
    N: tl.constexpr,
    R: tl.constexpr,
    SPLITS: tl.constexpr,
    BN: tl.constexpr,
):
    """`round_bf16(sum of partials) @ up[s, cols].T` into fp32 `out[s, :T]`."""
    s = tl.program_id(0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    rows = tl.arange(0, 16)
    rs = tl.arange(0, R)
    hidden = tl.zeros((16, R), tl.float32)
    for split in range(SPLITS):
        hidden += tl.load(
            Partials + ((s * SPLITS + split) * 16 + rows[:, None]) * R + rs[None, :]
        )
    w = tl.load(Up + (s * N + cols[:, None]) * R + rs[None, :])
    out = tl.dot(hidden.to(tl.bfloat16), tl.trans(w))
    tl.store(Out + (s * T + rows[:, None]) * N + cols[None, :], out, rows[:, None] < T)


@triton.jit
def _blend_x(
    Dest,
    Message,
    Up,
    h,
    s,
    t0,
    c,
    stride_dest_s,
    T,
    D: tl.constexpr,
    R: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """fp32 `(1 - tanh(forget)) * dest + tanh(gain) * message` for tokens
    `t0 + [0, BT)` and columns `c + [0, BC)`, gain / forget from bf16 `h`."""
    ts = t0 + tl.arange(0, BT)
    cols = c + tl.arange(0, BC)
    rs = tl.arange(0, R)
    tmask = (ts < T)[:, None]
    up = Up + (s * 2 * D + cols[:, None]) * R + rs[None, :]
    gain = tldevice.tanh(tl.dot(h, tl.trans(tl.load(up))))
    forget = tldevice.tanh(tl.dot(h, tl.trans(tl.load(up + D * R))))
    dest = tl.load(
        Dest + s * stride_dest_s + ts[:, None] * D + cols[None, :], tmask, other=0
    )
    message = tl.load(
        Message + (s * T + ts[:, None]) * D + cols[None, :], tmask, other=0
    )
    return (1.0 - forget) * dest + gain * message


@triton.jit
def _blend_tile(
    Dest,
    Message,
    Up,
    h,
    t0,
    c,
    T,
    D: tl.constexpr,
    R: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """`_blend_x` with `Dest`, `Message` and `Up` at one stream's rows: the
    tile offsets stay 32-bit (fewer VGPRs than 64-bit pointer tiles)."""
    ts = t0 + tl.arange(0, BT)
    cols = c + tl.arange(0, BC)
    rs = tl.arange(0, R)
    tmask = (ts < T)[:, None]
    up = cols[:, None] * R + rs[None, :]
    gain = tldevice.tanh(tl.dot(h, tl.trans(tl.load(Up + up))))
    forget = tldevice.tanh(tl.dot(h, tl.trans(tl.load(Up + D * R + up))))
    rows = ts[:, None] * D + cols[None, :]
    dest = tl.load(Dest + rows, tmask, other=0)
    message = tl.load(Message + rows, tmask, other=0)
    return (1.0 - forget) * dest + gain * message


@triton.jit
def _blend_rows(
    Dest,
    Message,
    Up,
    NormW,
    Out,
    h,
    t0,
    T,
    norm_eps,
    D: tl.constexpr,
    R: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """`blend_rms_norm` of tokens `t0 + [0, BT)` of one stream (pointers at
    its rows) with `gain_forget = h @ up.T` made in place: two passes over
    the row (sum of squares, then normalize and store)."""
    ts = t0 + tl.arange(0, BT)
    tmask = (ts < T)[:, None]
    sumsq = tl.zeros((BT,), tl.float32)
    for c in range(0, D, BC):
        x = _blend_tile(Dest, Message, Up, h, t0, c, T, D, R, BT, BC)
        sumsq += tl.sum(x * x, axis=1)
    rstd = tl.rsqrt(tl.div_rn(sumsq, D) + norm_eps)
    for c in range(0, D, BC):
        x = _blend_tile(Dest, Message, Up, h, t0, c, T, D, R, BT, BC)
        cols = c + tl.arange(0, BC)
        w = tl.load(NormW + cols).to(tl.float32)
        y = x * rstd[:, None] * w[None, :]
        tl.store(
            Out + ts[:, None] * D + cols[None, :],
            y.to(Out.dtype.element_ty),
            tmask,
        )


@triton.jit
def _blend_up_kernel(
    Hidden,
    Up,
    Dest,
    Message,
    NormW,
    Out,
    stride_dest_s,
    stride_w_s,
    T,
    norm_eps,
    D: tl.constexpr,
    R: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """`blend_rms_norm` with `gain_forget = hidden @ up.T` made in place:
    two passes over the row (sum of squares, then normalize and store)."""
    s = tl.program_id(0).to(tl.int64)
    t0 = tl.program_id(1) * BT
    ts = t0 + tl.arange(0, BT)
    tmask = (ts < T)[:, None]
    rs = tl.arange(0, R)
    h = tl.load(Hidden + (s * T + ts[:, None]) * R + rs[None, :], tmask, other=0)
    sumsq = tl.zeros((BT,), tl.float32)
    for c in range(0, D, BC):
        x = _blend_x(Dest, Message, Up, h, s, t0, c, stride_dest_s, T, D, R, BT, BC)
        sumsq += tl.sum(x * x, axis=1)
    rstd = tl.rsqrt(tl.div_rn(sumsq, D) + norm_eps)
    for c in range(0, D, BC):
        x = _blend_x(Dest, Message, Up, h, s, t0, c, stride_dest_s, T, D, R, BT, BC)
        cols = c + tl.arange(0, BC)
        w = tl.load(NormW + s * stride_w_s + cols).to(tl.float32)
        y = x * rstd[:, None] * w[None, :]
        tl.store(
            Out + (s * T + ts[:, None]) * D + cols[None, :],
            y.to(Out.dtype.element_ty),
            tmask,
        )


@triton.jit
def _down_rms_kernel(
    Dest,
    Message,
    Down,
    Partials,
    stride_dest_s,
    T,
    pair_eps,
    D: tl.constexpr,
    R: tl.constexpr,
    SPLITS: tl.constexpr,
    CHUNK: tl.constexpr,
    TP: tl.constexpr,
    BD: tl.constexpr,
):
    """Partial `pair[s, :T, chunk] @ down[s, :, chunk].T` (fp32 `[16, R]`)
    with `pair = [rms(dest), rms(message)]` made in the A load: a split lies
    in one half, whose row norms it takes over the whole row (bf16
    `x * rstd`, as `pair_rms_norm` stores it).

    A decode blend is bound by memory latency, so every load goes out
    before the first wait: the weights, the chunk, then the squares of
    `TP` rows (`T` rounded up to a power of 2) in unrolled steps of `BD`
    columns, summed once. The row tiles are flat (a 2D tile of 1-2 rows
    repeats in every warp), and each load is a scalar base plus one i32
    offset tile, which the AMD backend turns into buffer loads."""
    s = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    half = split // (SPLITS // 2)
    k0 = (split % (SPLITS // 2)) * CHUNK
    if half == 0:
        src = Dest + s * stride_dest_s
    else:
        src = Message + s * T * D
    rows = tl.arange(0, 16)
    ks = tl.arange(0, CHUNK)
    rs = tl.arange(0, R)
    w_off = rs[:, None] * (2 * D) + ks[None, :]
    w = tl.load(Down + s * (R * 2 * D) + half * D + k0 + w_off)
    p_off = rows[:, None] * D + ks[None, :]
    p = tl.load(src + k0 + p_off, rows[:, None] < T, other=0.0)
    flat = tl.arange(0, TP * BD)
    fr = flat // BD
    fc = flat % BD
    f_off = fr * D + fc
    squares = tl.zeros((TP * BD,), tl.float32)
    for c in tl.static_range(0, D, BD):
        x = tl.load(src + c + f_off, (fr < T) & (fc < D - c), other=0.0)
        squares += x * x
    # Keeps the loads above from sinking to their uses (one round trip).
    tl.debug_barrier()
    rt = tl.arange(0, TP)
    sumsq = tl.sum(tl.reshape(squares, (TP, BD)), axis=1)
    rstd_t = tl.rsqrt(tl.div_rn(sumsq, D) + pair_eps)
    rstd = tl.sum(tl.where(rows[:, None] == rt[None, :], rstd_t[None, :], 0.0), axis=1)
    acc = tl.dot((p * rstd[:, None]).to(tl.bfloat16), tl.trans(w))
    # [S, 16, SPLITS, R]: `_up_blend_kernel` reads a row's splits at once.
    o_off = rows[:, None] * (SPLITS * R) + rs[None, :]
    tl.store(
        Partials + s * (16 * SPLITS * R) + split * R + o_off, acc, rows[:, None] < T
    )


@triton.jit
def _up_blend_kernel(
    Partials,
    Up,
    Dest,
    Message,
    NormW,
    X,
    SumSq,
    Count,
    Out,
    stride_dest_s,
    stride_w_s,
    T,
    norm_eps,
    D: tl.constexpr,
    R: tl.constexpr,
    SPLITS: tl.constexpr,
    SP2: tl.constexpr,
    BC: tl.constexpr,
    NC_P2: tl.constexpr,
    TP: tl.constexpr,
    PG: tl.constexpr,
    BN: tl.constexpr,
):
    """Columns `[c, c + BC)` of stream `s`'s blend from `hidden` = bf16 sum
    of the split partials, kept in fp32 `X` with the rows' partial sums of
    squares; the stream's last program to finish normalizes the whole of
    `X` into `out` (`TP` rows in unrolled steps of `BN` columns). `Count[s]`
    is 0 between launches (that program resets it). The partials of the
    first `PG` rows, the weights, dest and message go out before the first
    wait; tiles as in `_down_rms_kernel`."""
    s = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1)
    nc = tl.num_programs(1)
    rows = tl.arange(0, 16)
    rmask = rows[:, None] < T
    rs = tl.arange(0, R)
    gr = tl.arange(0, PG)
    flat = tl.arange(0, PG * SP2 * R)
    fr = flat // (SP2 * R)
    fs = flat // R % SP2
    p_off = (fr * SPLITS + fs) * R + flat % R
    partials = Partials + s * (16 * SPLITS * R)
    part = tl.load(partials + p_off, (fr < T) & (fs < SPLITS), other=0.0)
    u_off = tl.arange(0, BC)[:, None] * R + rs[None, :]
    up = Up + s * (2 * D * R) + cb * (BC * R)
    w_gain = tl.load(up + u_off)
    w_forget = tl.load(up + D * R + u_off)
    offs = rows[:, None] * D + (cb * BC + tl.arange(0, BC))[None, :]
    dest = tl.load(Dest + s * stride_dest_s + offs, rmask, other=0.0)
    message = tl.load(Message + s * T * D + offs, rmask, other=0.0)
    # Keeps the loads above from sinking to their uses (one round trip).
    tl.debug_barrier()
    hidden_g = tl.sum(tl.reshape(part, (PG, SP2, R)), axis=1)
    hidden = tl.sum(
        tl.where(rows[:, None, None] == gr[None, :, None], hidden_g[None, :, :], 0.0),
        axis=1,
    )
    for g in tl.static_range(PG, TP, PG):  # rows past the first group
        part = tl.load(
            partials + g * (SPLITS * R) + p_off,
            (fr < T - g) & (fs < SPLITS),
            other=0.0,
        )
        hidden_g = tl.sum(tl.reshape(part, (PG, SP2, R)), axis=1)
        hidden += tl.sum(
            tl.where(
                rows[:, None, None] == g + gr[None, :, None], hidden_g[None, :, :], 0.0
            ),
            axis=1,
        )
    h = hidden.to(tl.bfloat16)
    gain = tldevice.tanh(tl.dot(h, tl.trans(w_gain)))
    forget = tldevice.tanh(tl.dot(h, tl.trans(w_forget)))
    x = (1.0 - forget) * dest + gain * message
    xs = X + s * (16 * D)
    tl.store(xs + offs, x, rmask)
    tl.store(SumSq + (s * nc + cb) * 16 + rows, tl.sum(x * x, axis=1))
    # Every wave's stores are done before the count (release); the last
    # program's loads come after it (acquire).
    tl.debug_barrier()
    done = tl.atomic_add(Count + s, 1, sem="acq_rel", scope="gpu")
    if done == nc - 1:
        tl.store(Count + s, 0)
        blocks = tl.arange(0, NC_P2)
        b_off = blocks[:, None] * 16 + rows[None, :]
        partial = tl.load(SumSq + s * nc * 16 + b_off, blocks[:, None] < nc, other=0.0)
        rstd16 = tl.rsqrt(tl.div_rn(tl.sum(partial, axis=0), D) + norm_eps)
        nflat = tl.arange(0, TP * BN)
        nr = nflat // BN
        ncol = nflat % BN
        n_off = nr * D + ncol
        rstd = tl.sum(
            tl.where(nr[:, None] == rows[None, :], rstd16[None, :], 0.0), axis=1
        )
        norm_w = NormW + s * stride_w_s
        out = Out + s * T * D
        for c in tl.static_range(0, D, BN):
            m = (nr < T) & (ncol < D - c)
            xn = tl.load(xs + c + n_off, m, other=0.0)
            w = tl.load(norm_w + c + ncol, m, other=0.0).to(tl.float32)
            y = xn * rstd * w
            tl.store(out + c + n_off, y.to(Out.dtype.element_ty), m)


@triton.jit
def _blend_fused_kernel(
    Dest,
    Message,
    Down,
    Up,
    NormW,
    Out,
    stride_dest_s,
    stride_w_s,
    T,
    pair_eps,
    norm_eps,
    D: tl.constexpr,
    R: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """The whole blend of tokens `t0 + [0, BT)` of stream `s`: the pair
    norms, `hidden = bf16(pair @ down.T)` (bf16 `x * rstd` A tiles, as
    `pair_rms_norm` stores them), then `_blend_rows`."""
    s = tl.program_id(0).to(tl.int64)
    t0 = tl.program_id(1) * BT
    ts = t0 + tl.arange(0, BT)
    tmask = (ts < T)[:, None]
    dest = Dest + s * stride_dest_s
    message = Message + s * T * D
    ks = tl.arange(0, BC)
    dest_sq = tl.zeros((BT,), tl.float32)
    message_sq = tl.zeros((BT,), tl.float32)
    for c in range(0, D, BC):
        rows = ts[:, None] * D + c + ks[None, :]
        a = tl.load(dest + rows, tmask, other=0.0)
        dest_sq += tl.sum(a * a, axis=1)
        b = tl.load(message + rows, tmask, other=0.0)
        message_sq += tl.sum(b * b, axis=1)
    dest_rstd = tl.rsqrt(tl.div_rn(dest_sq, D) + pair_eps)
    message_rstd = tl.rsqrt(tl.div_rn(message_sq, D) + pair_eps)
    rs = tl.arange(0, R)
    down = Down + s * (R * 2 * D)
    acc = tl.zeros((BT, R), tl.float32)
    for k in range(0, D, BC):
        rows = ts[:, None] * D + k + ks[None, :]
        w = rs[:, None] * (2 * D) + k + ks[None, :]
        a = tl.load(dest + rows, tmask, other=0.0)
        a = (a * dest_rstd[:, None]).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(tl.load(down + w)), acc)
        b = tl.load(message + rows, tmask, other=0.0)
        b = (b * message_rstd[:, None]).to(tl.bfloat16)
        acc = tl.dot(b, tl.trans(tl.load(down + D + w)), acc)
    h = acc.to(tl.bfloat16)
    _blend_rows(
        dest,
        message,
        Up + s * (2 * D * R),
        NormW + s * stride_w_s,
        Out + s * T * D,
        h,
        t0,
        T,
        norm_eps,
        D,
        R,
        BT,
        BC,
    )


def blend_up(dest, message, hidden, up, norm_weight, norm_eps, bt=16, bc=128):
    """bf16 `(S, T, D)` blend and RMSNorm (as `blend_rms_norm`) of bf16
    `hidden` `(S, T, R)` through `up` `(S, 2D, R)`. 16-token blocks keep the
    second pass over `dest` / `message` in cache: 2.06 / 0.83 ms for 3 / 1
    streams at 5k tokens (3.38 / 1.61 with 32)."""
    num_streams, num_tokens, d = message.shape
    rank = hidden.shape[2]
    out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
    _blend_up_kernel[(num_streams, triton.cdiv(num_tokens, bt))](
        hidden,
        up,
        dest,
        message,
        norm_weight,
        out,
        dest.stride(0),
        norm_weight.stride(0),
        num_tokens,
        norm_eps,
        D=d,
        R=rank,
        BT=bt,
        BC=bc,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return out


def blend_up_usable(dest, message, hidden, up, norm_weight) -> bool:
    d = message.shape[2]
    return (
        d % 128 == 0
        and hidden.shape[2] in (16, 32, 64, 128)
        and message.is_contiguous()
        and hidden.is_contiguous()
        and up.is_contiguous()
        and dest.stride(1) == d
        and dest.stride(2) == 1
        and norm_weight.stride(1) == 1
    )


def controllers(pair: torch.Tensor, down: torch.Tensor, up: torch.Tensor):
    """fp32 `(S, T, 2D)` `[gain, forget]` of bf16 `(S, T, 2D)` `pair` through
    `down` `(S, R, 2D)` and `up` `(S, 2D, R)`."""
    num_streams, num_tokens, k = pair.shape
    rank = down.shape[1]
    n = up.shape[1]
    chunk = k // _K_SPLIT
    partials = pair.new_empty((num_streams, _K_SPLIT, 16, rank), dtype=torch.float32)
    _down_kernel[(num_streams, _K_SPLIT)](
        pair,
        down,
        partials,
        num_tokens,
        K=k,
        R=rank,
        CHUNK=chunk,
        BK=64,
        num_warps=4,
    )
    out = pair.new_empty((num_streams, num_tokens, n), dtype=torch.float32)
    _up_kernel[(num_streams, n // 64)](
        partials,
        up,
        out,
        num_tokens,
        N=n,
        R=rank,
        SPLITS=_K_SPLIT,
        BN=64,
        num_warps=4,
    )
    return out


def usable(pair: torch.Tensor, down: torch.Tensor, up: torch.Tensor) -> bool:
    k, rank, n = pair.shape[2], down.shape[1], up.shape[1]
    return (
        pair.shape[1] <= MAX_TOKENS
        and k % (_K_SPLIT * 64) == 0
        and n % 64 == 0
        and rank in (16, 32, 64, 128)
        and pair.is_contiguous()
        and down.is_contiguous()
        and up.is_contiguous()
    )


def _row_block(d: int, rows: int) -> int:
    """Columns per unrolled step when a phase reads `rows` rows of `d`:
    about 4096 elements a step (32 fp32 per lane at 4 warps)."""
    return max(64, min(triton.next_power_of_2(d), 4096 // rows))


def _counts(device: torch.device) -> torch.Tensor | None:
    """`_up_blend_kernel`'s per-stream counts on `device`, zeroed once: the
    kernel leaves them at 0. None during a CUDA graph capture that would
    allocate them (a captured fill only runs on replay); the first blend of
    a model runs eagerly before any capture."""
    counts = _COUNTS.get(device)
    if counts is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        counts = torch.zeros(_MAX_STREAMS, dtype=torch.int32, device=device)
        _COUNTS[device] = counts
    return counts


def split_launches(dest, message, down, up, norm_weight, norm_eps, counts):
    """`blend_split`'s two launches as closures over their buffers, and the
    output they fill (the bench times them one at a time)."""
    num_streams, num_tokens, d = message.shape
    rank = down.shape[1]
    tp = triton.next_power_of_2(num_tokens)
    step = _row_block(d, tp)
    splits = 2 * d // _SPLIT_CHUNK
    num_blocks = d // _UP_BC
    partials = message.new_empty((num_streams, 16, splits, rank), dtype=torch.float32)
    x = message.new_empty((num_streams, 16, d), dtype=torch.float32)
    sumsq = message.new_empty((num_streams, num_blocks, 16), dtype=torch.float32)
    out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)

    def launch_down():
        _down_rms_kernel[(num_streams, splits)](
            dest,
            message,
            down,
            partials,
            dest.stride(0),
            num_tokens,
            _PAIR_EPS,
            D=d,
            R=rank,
            SPLITS=splits,
            CHUNK=_SPLIT_CHUNK,
            TP=tp,
            BD=step,
            num_warps=4,
        )

    def launch_up():
        _up_blend_kernel[(num_streams, num_blocks)](
            partials,
            up,
            dest,
            message,
            norm_weight,
            x,
            sumsq,
            counts,
            out,
            dest.stride(0),
            norm_weight.stride(0),
            num_tokens,
            norm_eps,
            D=d,
            R=rank,
            SPLITS=splits,
            SP2=triton.next_power_of_2(splits),
            BC=_UP_BC,
            NC_P2=triton.next_power_of_2(num_blocks),
            TP=tp,
            PG=min(tp, 2),
            BN=step,
            num_warps=4,
            enable_fp_fusion=False,
        )

    return launch_down, launch_up, out


def blend_split(dest, message, down, up, norm_weight, norm_eps, counts):
    """bf16 `(S, T, D)` blend and RMSNorm of up to 16 tokens in two launches:
    `_down_rms_kernel` (pair norms + split-K `down`), `_up_blend_kernel` (up,
    blend, RMSNorm). `counts`: `_counts(device)`."""
    launch_down, launch_up, out = split_launches(
        dest, message, down, up, norm_weight, norm_eps, counts
    )
    launch_down()
    launch_up()
    return out


def fused_config(num_tokens: int) -> tuple[int, int, int, int]:
    """`blend_fused`'s (tokens per program, columns per step, warps,
    stages): the fastest of the configs timed by
    bench/kernels/inkling2_controllers.py (4096 tokens: 3981 us per layer
    visit for (16, 128, 4, 1), 4155 for (32, 128, 8, 1); 8192: 7666 and
    7408)."""
    if num_tokens >= 8192:
        return (32, 128, 8, 1)
    return (16, 128, 4, 1)


def blend_fused(dest, message, down, up, norm_weight, norm_eps, config=None):
    """bf16 `(S, T, D)` blend and RMSNorm in one launch, a block of tokens
    per program (`_blend_fused_kernel`); `config` as `fused_config`."""
    num_streams, num_tokens, d = message.shape
    bt, bc, num_warps, num_stages = config or fused_config(num_tokens)
    out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
    _blend_fused_kernel[(num_streams, triton.cdiv(num_tokens, bt))](
        dest,
        message,
        down,
        up,
        norm_weight,
        out,
        dest.stride(0),
        norm_weight.stride(0),
        num_tokens,
        _PAIR_EPS,
        norm_eps,
        D=d,
        R=down.shape[1],
        BT=bt,
        BC=bc,
        num_warps=num_warps,
        num_stages=num_stages,
        enable_fp_fusion=False,
    )
    return out


def fused_usable(dest, message, down, up, norm_weight) -> bool:
    """Shapes `blend_fused` takes (`blend_split` also needs `split_usable`)."""
    if message.dim() != 3 or down.dim() != 3:
        return False
    num_streams, num_tokens, d = message.shape
    rank = down.shape[1]
    return (
        num_tokens > 0
        and num_streams <= _MAX_STREAMS
        and d % 64 == 0
        and rank in (16, 32, 64, 128)
        and down.shape == (num_streams, rank, 2 * d)
        and up.shape == (num_streams, 2 * d, rank)
        and down.dtype == up.dtype == torch.bfloat16
        and down.is_contiguous()
        and up.is_contiguous()
        and message.is_contiguous()
        and dest.shape == message.shape
        and dest.stride(1) == d
        and dest.stride(2) == 1
        and dest.dtype == message.dtype == torch.float32
        and norm_weight.shape == (num_streams, d)
        and norm_weight.stride(1) == 1
    )


def split_usable(message) -> bool:
    d = message.shape[2]
    return message.shape[1] <= MAX_TOKENS and d % _SPLIT_CHUNK == 0


def blend(self, streams, dest, message, norm_weight, norm_eps):
    """`Inkling2LoopDecoderLayer.blend`, by batch size: `blend_split`,
    `blend_pieces`, `blend_unfused`, `blend_pieces`, `blend_fused` (see the
    module docstring for the crossovers)."""
    down = self.controller_down[streams]
    up = self.controller_gain_forget[streams]
    num_tokens = message.shape[1] if message.dim() == 3 else 0
    if fused_usable(dest, message, down, up, norm_weight):
        if num_tokens <= SPLIT_MAX_TOKENS and split_usable(message):
            counts = _counts(message.device)
            if counts is not None:
                return blend_split(
                    dest, message, down, up, norm_weight, norm_eps, counts
                )
        elif num_tokens >= FUSED_MIN_TOKENS:
            return blend_fused(dest, message, down, up, norm_weight, norm_eps)
    if MAX_TOKENS < num_tokens <= UNFUSED_MAX_TOKENS:
        return blend_unfused(self, streams, dest, message, norm_weight, norm_eps)
    return blend_pieces(self, streams, dest, message, norm_weight, norm_eps)


def blend_pieces(self, streams, dest, message, norm_weight, norm_eps):
    """The blend from separate kernels (pair_rms_norm, then split-K
    `controllers` + blend_rms_norm, or bmm + blend_up), for shapes the fused
    kernels do not take."""
    pair = pair_rms_norm(dest, message)
    down = self.controller_down[streams]
    up = self.controller_gain_forget[streams]
    if usable(pair, down, up):
        gain_forget = controllers(pair, down, up)
        return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)
    hidden = torch.bmm(pair, down.transpose(1, 2))
    if blend_up_usable(dest, message, hidden, up, norm_weight):
        return blend_up(dest, message, hidden, up, norm_weight, norm_eps)
    gain_forget = torch.bmm(hidden, up.transpose(1, 2), out_dtype=torch.float32)
    return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)


def blend_unfused(self, streams, dest, message, norm_weight, norm_eps):
    """`Inkling2LoopDecoderLayer.blend` as the ROCm port wrote it (Triton
    norms, two bmm), for STRIX_DISABLE=inkling2_loop: the fork no longer has
    a blend of its own."""
    pair = pair_rms_norm(dest, message)
    down = self.controller_down[streams]
    up = self.controller_gain_forget[streams]
    hidden = torch.bmm(pair, down.transpose(1, 2))
    gain_forget = torch.bmm(hidden, up.transpose(1, 2), out_dtype=torch.float32)
    return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)
