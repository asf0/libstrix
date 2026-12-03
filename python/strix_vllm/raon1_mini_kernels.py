# SPDX-License-Identifier: GPL-3.0-only
"""Triton kernels of the Raon-1-mini MoE (`strix_vllm.raon1_mini`).

Decode and verify batches (<= ROUTE_MAX_TOKENS tokens) take four launches
instead of the fork's ~70 torch ops (router, top-k, the tile layout by
argsort / searchsorted, the combine):

- `route_decode`: the router (bf16 dots, fp32 sums: Inkling 2's split-K
  `_router_partial` programs, 3 K groups x 8 column tiles of 16 experts, per
  16-token row block), the last program of a row block to finish selects its
  tokens' top-6 (sigmoid + selection bias, ties to the lower expert, as
  `tl.topk` of 8 sort keys with the last two lanes dropped) and writes the
  expert ids [T, 6] and the renormalized sigmoid weights [T, 6];
- the experts on `strix::raon_moe_mxfp8_decode` (HIP, `expert_mxfp8`, up to
  64 tokens): w13 with the SiTU-GLU in its epilogue, then w2, each touched
  expert's weights read once for up to `tb` tokens routed to it (one
  sequence's verify tokens often share experts). Without that op (or with
  STRIX_DISABLE=raon1_moe_hip), up to GEMV_MAX_TOKENS tokens:
- `expert_gemv` (w13): a program per (token, slot) and 32 interleaved
  gate / up rows reads the token's bf16 row and the expert's MXFP8 rows,
  rounds the products' fp32 sums to bf16 (the fork's grouped GEMM output) and
  writes the SiTU-GLU of each pair (`4 tanh(g / 4) sigmoid(g) * 25 tanh(u /
  25)` in fp32, rounded once);
- `expert_gemv` (w2): the same for the down projection (K 1,088 in steps of
  64);
- `combine`: per token, the slots' bf16 rows times their weights summed in
  fp32 in slot order and rounded (the fork's `weighted_combine`), then the
  shared expert's output added and the reasoning-effort steering, each
  rounded to bf16 as the fork's separate torch ops round them.

No layout: a (token, slot) program finds its expert in the ids, so nothing
groups rows by expert (at <= 16 tokens of 128 experts the layout's GEMV
programs also read each row's expert weights once per row).

The routing math is the fork's `select_experts` with the router GEMM's
products exact (bf16 x bf16 in fp32) and only the summation order changed:
the same experts except at near-ties of the selection keys, weights equal to
fp32 rounding.
"""

from __future__ import annotations

import os

import torch
from vllm.models.inkling2.amd.ops.activation import _softcap
from vllm.models.inkling2.amd.ops.moe import _key_values, _load_bias, _top_keys
from vllm.triton_utils import tl, tldevice, triton

from strix_vllm.inkling2_moe import _e4m3_f32, _router_partial

# Route kernel: up to 64 tokens (four 16-token row blocks). The Triton
# per-(token, slot) GEMVs below serve up to GEMV_MAX_TOKENS; the HIP experts
# (raon_moe_mxfp8_decode) up to HIP_MAX_TOKENS.
ROUTE_MAX_TOKENS = 64
GEMV_MAX_TOKENS = 16
HIP_MAX_TOKENS = 64
_ROUTE_ROWS = 16
# Router programs: 16 experts per column tile (Inkling 2's split-K router).
_ROUTE_BN = 16
_TOPK_PAD = 8
_SEL = 8
# Expert GEMV tiles: 32 output rows per program; K steps of 128 (w13, K
# 2560) and 64 (w2, K 1088).
_GEMV_BN = 32
_COMBINE_BH = 512

_COUNTERS: dict[torch.device, torch.Tensor] = {}


def _route_counters(device: torch.device) -> torch.Tensor:
    """The route kernel's completion counter (left zeroed by every launch)."""
    t = _COUNTERS.get(device)
    if t is None:
        t = _COUNTERS[device] = torch.zeros(64, dtype=torch.int32, device=device)
    return t


@triton.jit
def _raon_route_kernel(
    X,
    GateWeight,
    Bias,
    Partials,
    Padding,
    Counters,
    Ids,
    Weights,
    T,
    route_scale,
    H: tl.constexpr,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    GROUPS: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    TP: tl.constexpr,
    SEL: tl.constexpr,
    BN: tl.constexpr,
    RB_CHUNKS: tl.constexpr,
):
    # Each program computes one (K group, BN experts) router partial for the
    # 16 tokens of its row block (program_id 1); the last of the block's
    # programs to finish (a count per block, no waiting on the others)
    # selects those tokens' experts.
    pid = tl.program_id(0)
    rb = tl.program_id(1)
    row0 = rb * 16
    N_TILES: tl.constexpr = (E + BN - 1) // BN
    ROUTERS: tl.constexpr = N_TILES * GROUPS
    _router_partial(
        X + row0 * H,
        GateWeight,
        Partials + row0 * E,
        T - row0,
        TP,
        E,
        H,
        BN,
        pid % N_TILES,
        pid // N_TILES,
    )
    tl.debug_barrier()
    done = tl.atomic_add(Counters + rb, 1, sem="acq_rel", scope="gpu")
    if done == ROUTERS - 1:
        tl.store(Counters + rb, 0)
        bias = _load_bias(Bias, E, E_POW2)
        lanes = tl.arange(0, TOPK_PAD)[None, :]
        real = lanes < TOPK
        for c in tl.static_range(RB_CHUNKS):
            tokens = row0 + c * SEL + tl.arange(0, SEL)
            # Keys: sigmoid(logit) + bias, ties to the lower expert; the top
            # TOPK_PAD sorted, the first TOPK kept.
            logits, keys, top = _top_keys(
                Partials, bias, tokens, TP, E, E_POW2, GROUPS, TOPK_PAD
            )
            ids = E - (top & 0xFFFF).to(tl.int32)
            scores = tl.div_rn(1.0, 1.0 + tldevice.exp(-_key_values(logits, keys, top)))
            scores = tl.where(real, scores, 0.0)
            weights = scores / (tl.sum(scores, 1)[:, None] + 1e-20) * route_scale
            live = tokens < T
            if Padding is not None:
                live = live & (tl.load(Padding + tokens, tokens < T, other=1) == 0)
            ids = tl.where(live[:, None], ids, -1)
            slots = tokens[:, None] * TOPK + lanes
            mask = (tokens < T)[:, None] & real
            tl.store(Ids + slots, ids, mask)
            tl.store(Weights + slots, weights, mask)


def route_decode(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    route_scale: float,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expert ids (int32, -1 for padding tokens) and routing weights (fp32),
    both [T * topk], of `x` [T <= 64, H] bf16 against the router `gate_weight`
    [E, H] bf16 and selection bias [E] fp32."""
    tokens, hidden = x.shape
    experts = gate_weight.shape[0]
    assert 1 <= tokens <= ROUTE_MAX_TOKENS and topk <= _TOPK_PAD
    assert x.is_contiguous() and gate_weight.is_contiguous()
    device = x.device
    # Padded token rows: a power of two >= 8; past 8, whole 16-row blocks.
    tp = max(triton.next_power_of_2(tokens), _SEL)
    row_blocks = triton.cdiv(tokens, _ROUTE_ROWS)
    groups = triton.cdiv(hidden, 1024)
    partials = torch.empty((groups, tp, experts), dtype=torch.float32, device=device)
    ids = torch.empty(tokens * topk, dtype=torch.int32, device=device)
    weights = torch.empty(tokens * topk, dtype=torch.float32, device=device)
    _raon_route_kernel[(triton.cdiv(experts, _ROUTE_BN) * groups, row_blocks)](
        x,
        gate_weight,
        bias,
        partials,
        is_padding,
        _route_counters(device),
        ids,
        weights,
        tokens,
        float(route_scale),
        H=hidden,
        E=experts,
        E_POW2=triton.next_power_of_2(experts),
        GROUPS=groups,
        TOPK=topk,
        TOPK_PAD=_TOPK_PAD,
        TP=tp,
        SEL=_SEL,
        BN=_ROUTE_BN,
        RB_CHUNKS=min(tp, _ROUTE_ROWS) // _SEL,
        num_warps=4,
        num_stages=2,
    )
    return ids, weights


def route_decode_ok(tokens: int, topk: int, gate_weight: torch.Tensor) -> bool:
    experts = gate_weight.shape[0]
    return (
        1 <= tokens <= ROUTE_MAX_TOKENS
        and topk <= _TOPK_PAD
        and experts <= 4096
        and gate_weight.dtype == torch.bfloat16
    )


@triton.jit
def _raon_expert_gemv_kernel(
    A,
    Ids,
    W,
    WScale,
    Out,
    N: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GATHER: tl.constexpr,
    SITU: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    KTILE: tl.constexpr = False,
):
    # (token, slot) `slot`, BN weight rows of its expert; A row: the token's
    # (GATHER) or the slot's. MXFP8 weights (e4m3, e8m0 scale per 32), rows
    # [E, N, K] or KTILE (raon1_moe_layout: row n, column k of an expert at
    # ((n // 128) * (K // 64) + k // 64) * 8192 + (n % 128) * 64 + k % 64);
    # the same values either way, summed in the same order.
    slot = tl.program_id(1)
    expert = tl.load(Ids + slot)
    if expert < 0:
        return
    expert = expert.to(tl.int64)
    a_row = (slot // TOPK) if GATHER else slot
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    weight_rows = (expert * N + cols[:, None]).to(tl.int64)
    if KTILE:
        w_row = W + expert * (N * K) + ((cols // 128) * (K * 128) + (cols % 128) * 64)[:, None]
    a_ptr = A + a_row.to(tl.int64) * K
    acc = tl.zeros((BN,), tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + k + ks).to(tl.float32)
        if KTILE:
            kk = k + ks[None, :]
            w_ptr = w_row + (kk // 64) * 8192 + kk % 64
        else:
            w_ptr = W + weight_rows * K + k + ks[None, :]
        codes = tl.load(w_ptr.to(tl.pointer_type(tl.uint8)))
        w = _e4m3_f32(codes.to(tl.int32))
        w_scale = tl.load(WScale + weight_rows * (K // 32) + (k + ks[None, :]) // 32)
        w = w * tl.exp2(w_scale.to(tl.float32) - 127.0)
        acc += tl.sum(w * a[None, :], axis=1)
    if SITU:
        # gate_up rounded to bf16 (the GEMM output), then the SiTU of each
        # interleaved (gate, up) pair in fp32, rounded once.
        v = acc.to(tl.bfloat16).to(tl.float32)
        g, u = tl.split(tl.reshape(v, (BN // 2, 2)))
        sig = tl.div_rn(1.0, 1.0 + tldevice.exp(-g))
        act = (_softcap(g, GATE_CAP) * sig) * _softcap(u, UP_CAP)
        out_cols = tl.program_id(0) * (BN // 2) + tl.arange(0, BN // 2)
        tl.store(Out + slot.to(tl.int64) * (N // 2) + out_cols, act.to(tl.bfloat16))
    else:
        tl.store(Out + slot.to(tl.int64) * N + cols, acc.to(tl.bfloat16))


def expert_gemv(
    act: torch.Tensor,
    ids: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    topk: int,
    gather: bool,
    caps: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Per (token, slot) MXFP8 expert GEMV: `act` [T, K] (gather: token rows)
    or [T * topk, K] (slot rows) x expert `weight` [E, N, K] e4m3 (or the
    ktile view [E, N / 128, K / 64, 128, 64], raon1_moe_layout) with e8m0
    `weight_scale` [E, N, K / 32] -> [T * topk, N] bf16, or with `caps` the
    SiTU-GLU of the interleaved pairs, [T * topk, N / 2]. Rows of slots
    whose id is -1 are left uninitialized."""
    ktile = weight.dim() == 5
    if ktile:
        _, nt, kt, rows, cols = weight.shape
        n, k = nt * rows, kt * cols
        assert (rows, cols) == (128, 64) and weight.is_contiguous()
    else:
        _, n, k = weight.shape
    slots = ids.numel()
    assert act.dtype == torch.bfloat16 and act.is_contiguous() and act.shape[1] == k
    bk = 128 if k % 128 == 0 else 64
    assert k % bk == 0 and n % _GEMV_BN == 0
    situ = caps is not None
    out = torch.empty(
        (slots, n // 2 if situ else n), dtype=torch.bfloat16, device=act.device
    )
    gate_cap, up_cap = caps if situ else (4.0, 25.0)
    _raon_expert_gemv_kernel[(n // _GEMV_BN, slots)](
        act,
        ids,
        weight,
        weight_scale.view(torch.uint8),
        out,
        N=n,
        K=k,
        TOPK=topk,
        BN=_GEMV_BN,
        BK=bk,
        GATHER=gather,
        SITU=situ,
        GATE_CAP=float(gate_cap),
        UP_CAP=float(up_cap),
        KTILE=ktile,
        num_warps=2,
    )
    return out


def expert_gemv_ok(experts) -> bool:
    w13, w2 = experts.w13_weight, experts.w2_weight
    return (
        not getattr(experts, "nvfp4", False)
        and w13.dtype == torch.float8_e4m3fn
        and w2.dtype == torch.float8_e4m3fn
        and w13.shape[2] % 128 == 0
        and w2.shape[2] % 64 == 0
        and w13.shape[1] % _GEMV_BN == 0
        and w2.shape[1] % _GEMV_BN == 0
        and float(experts.gate_cap) in (4.0, 25.0)
        and float(experts.up_cap) in (4.0, 25.0)
    )


# Tokens an expert pass of raon_moe_mxfp8_decode reads at most (its `tb`):
# the batch rounded up to a power of two, capped here (w13 stages tb rows of
# K 2,560 in LDS: 8 is 40 KiB). STRIX_RAON_MOE_TB lowers the cap (bench).
_HIP_TB_CAP = 8


def _hip_tb_cap() -> int:
    try:
        cap = int(os.environ.get("STRIX_RAON_MOE_TB", "") or _HIP_TB_CAP)
    except ValueError:
        cap = _HIP_TB_CAP
    return max(1, min(cap, _HIP_TB_CAP))


def expert_tb(tokens: int, cap: int | None = None) -> int:
    """Token width of an expert pass for a batch of `tokens` (at most `cap`,
    and the STRIX_RAON_MOE_TB / _HIP_TB_CAP cap)."""
    cap = _hip_tb_cap() if cap is None else max(1, min(int(cap), _hip_tb_cap()))
    cap = 1 << (cap.bit_length() - 1)  # a power of two
    tb = 1
    while tb < tokens and tb < cap:
        tb *= 2
    return tb


_HIP_OP: list[bool] = []


def _has_hip_op() -> bool:
    if not _HIP_OP:
        try:
            torch.ops.strix.raon_moe_mxfp8_decode  # noqa: B018
            _HIP_OP.append(True)
        except (AttributeError, RuntimeError):
            _HIP_OP.append(False)
    return _HIP_OP[0]


def _mxfp8_ok(w: torch.Tensor, s: torch.Tensor, n: int, k: int) -> bool:
    return (
        w.dtype == torch.float8_e4m3fn
        and w.dim() == 3
        and tuple(w.shape[1:]) == (n, k)
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
        and s.dim() == 3
        and tuple(s.shape) == (w.shape[0], n, k // 32)
        and s.element_size() == 1
        and s.is_contiguous()
        and s.data_ptr() % 16 == 0
    )


def hip_experts_ok(experts) -> bool:
    """Whether `strix::raon_moe_mxfp8_decode` takes these experts: Raon-1-mini's
    shapes (w13 [E, 2N, 2560] with N % 64 == 0, w2 [E, 2560, 1088])."""
    from strix_vllm import disabled

    if disabled("raon1_moe_hip") or getattr(experts, "nvfp4", False) or not _has_hip_op():
        return False
    w13, w2 = experts.w13_weight, experts.w2_weight
    if w13.dim() != 3 or w2.dim() != 3:
        return False
    inter = w2.shape[2]
    return (
        float(experts.gate_cap) > 0
        and float(experts.up_cap) > 0
        and _mxfp8_ok(w13, experts.w13_weight_scale, w13.shape[1], 2560)
        and w13.shape[1] % 128 == 0
        and _mxfp8_ok(w2, experts.w2_weight_scale, 2560, 1088)
        and w13.shape[1] == 2 * inter
    )


def expert_mxfp8(
    act: torch.Tensor,
    ids: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    a_top_k: int,
    tb: int,
    caps: tuple[float, float] | None = None,
) -> torch.Tensor:
    """`strix::raon_moe_mxfp8_decode`: row `slot` of the result is act[slot //
    a_top_k] times expert ids[slot]'s MXFP8 `weight` [E, N, K] (e4m3, e8m0
    `weight_scale` [E, N, K / 32]; or the ktile view [E, N / 128, K / 64,
    128, 64]): [T * topk, N] bf16, or with `caps` the SiTU-GLU of the
    interleaved (gate, up) pairs, [T * topk, N / 2]. Slots whose id is -1
    give zero rows."""
    n = weight.shape[1] * weight.shape[3] if weight.dim() == 5 else weight.shape[1]
    situ = caps is not None
    out = torch.empty(
        (ids.numel(), n // 2 if situ else n), dtype=torch.bfloat16, device=act.device
    )
    gate_cap, up_cap = (float(caps[0]), float(caps[1])) if situ else (0.0, 0.0)
    torch.ops.strix.raon_moe_mxfp8_decode(
        out,
        act,
        weight,
        weight_scale.view(torch.uint8),
        ids,
        a_top_k,
        gate_cap,
        up_cap,
        tb,
    )
    return out


@triton.jit
def _raon_combine_kernel(
    Down,
    Sel,
    Weights,
    Shared,
    Steer,
    Out,
    alpha,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BH: tl.constexpr,
    IDENTITY: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    HAS_STEER: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BH + tl.arange(0, BH)
    mask = cols < H
    acc = tl.zeros((BH,), tl.float32)
    for s in tl.static_range(TOPK):
        sel = tl.load(Sel + t * TOPK + s)
        w = tl.load(Weights + t * TOPK + s)
        row = t * TOPK + s if IDENTITY else sel.to(tl.int64)
        v = tl.load(Down + row * H + cols, mask & (sel >= 0), other=0.0).to(tl.float32)
        acc = acc + v * w
    out = acc.to(tl.bfloat16)
    if HAS_SHARED:
        shared = tl.load(Shared + t * H + cols, mask, other=0.0).to(tl.float32)
        out = (out.to(tl.float32) + shared).to(tl.bfloat16)
    if HAS_STEER:
        steer = tl.load(Steer + cols, mask, other=0.0)
        out = (out.to(tl.float32) + alpha * steer).to(tl.bfloat16)
    tl.store(Out + t * H + cols, out, mask)


def combine(
    down: torch.Tensor,
    sel: torch.Tensor,
    weights: torch.Tensor,
    topk: int,
    identity: bool,
    shared: torch.Tensor | None = None,
    steer: torch.Tensor | None = None,
    alpha: float = 0.0,
) -> torch.Tensor:
    """[T, H] bf16: sum over slots of bf16 rows of `down` times `weights`
    [T * topk] (fp32, slot order, rows with `sel` -1 count 0), rounded; then
    `+ shared` [T, H] and `+ alpha * steer` [H] (fp32), each rounded to bf16.
    `identity`: slot s of token t is row t * topk + s and `sel` holds its
    expert id; else `sel` holds its layout row (the fork's src2dst)."""
    hidden = down.shape[1]
    tokens = weights.numel() // topk
    out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=down.device)
    if tokens == 0:
        return out
    has_steer = steer is not None and alpha != 0.0
    _raon_combine_kernel[(tokens, triton.cdiv(hidden, _COMBINE_BH))](
        down,
        sel,
        weights,
        shared if shared is not None else down,
        steer if has_steer else weights,
        out,
        float(alpha),
        H=hidden,
        TOPK=topk,
        BH=_COMBINE_BH,
        IDENTITY=identity,
        HAS_SHARED=shared is not None,
        HAS_STEER=has_steer,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


# ----------------------------------------------------------------- RDA
# The RDA write gate as a value scale: the fork's `rda_value_scale` (seven
# torch ops: two upcasts, an add, two logsigmoids, a subtract, an exp) and
# `_scale_v` (upcast, multiply, round) as one launch each, with torch's
# formulas in fp32 (logsigmoid(x) = min(x, 0) - log1p(exp(-|x|))).


@triton.jit
def _log_sigmoid_f32(x):
    return tl.minimum(x, 0.0) - tldevice.log1p(tldevice.exp(-tl.abs(x)))


@triton.jit
def _rda_value_scale_kernel(
    B, W, Out, stride_b, stride_w, H: tl.constexpr, BH: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BH)
    mask = cols < H
    b = tl.load(B + row * stride_b + cols, mask, other=0.0).to(tl.float32)
    w = tl.load(W + row * stride_w + cols, mask, other=0.0).to(tl.float32)
    scale = tldevice.exp(_log_sigmoid_f32(b + w) - _log_sigmoid_f32(b))
    tl.store(Out + row * H + cols, scale, mask)


def rda_value_scale(beta_raw: torch.Tensor, w_raw: torch.Tensor) -> torch.Tensor:
    """fp32 [T, H] `sigmoid(b + w) / sigmoid(b)` of the bf16 [T, H] column
    slices `beta_raw`, `w_raw` (rows strided)."""
    tokens, heads = beta_raw.shape
    out = torch.empty((tokens, heads), dtype=torch.float32, device=beta_raw.device)
    if tokens:
        _rda_value_scale_kernel[(tokens,)](
            beta_raw,
            w_raw,
            out,
            beta_raw.stride(0),
            w_raw.stride(0),
            H=heads,
            BH=triton.next_power_of_2(heads),
            num_warps=1,
        )
    return out


@triton.jit
def _rda_scale_v_kernel(V, S, Out, stride_v, stride_s, D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    cols = head * D + tl.arange(0, D)
    scale = tl.load(S + row * stride_s + head)
    v = tl.load(V + row * stride_v + cols).to(tl.float32)
    tl.store(Out + row * tl.num_programs(1) * D + cols, (v * scale).to(tl.bfloat16))


def rda_scale_v(v: torch.Tensor, scale: torch.Tensor, head_dim: int) -> torch.Tensor:
    """bf16 [T, H * D] `v` (rows strided) times the per-head fp32 `scale`
    [T, H], rounded once; a new contiguous tensor."""
    tokens, width = v.shape
    heads = width // head_dim
    out = torch.empty((tokens, width), dtype=v.dtype, device=v.device)
    if tokens:
        _rda_scale_v_kernel[(tokens, heads)](
            v, scale, out, v.stride(0), scale.stride(0), D=head_dim, num_warps=1
        )
    return out


def rda_ok(t: torch.Tensor) -> bool:
    return t.dim() == 2 and t.stride(-1) == 1 and t.dtype == torch.bfloat16
