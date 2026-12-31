# SPDX-License-Identifier: GPL-3.0-only
"""HIP kernels and gates of the Raon-1-mini MoE and RDA (`strix_vllm.models.raon1.mini`).

Decode and verify batches (<= HIP_MAX_TOKENS tokens) run in HIP:

- `raon1_moe_sweep` (on by default): `strix::raon_moe_decode`
  (csrc/dispatch/raon_moe.cpp) runs route + ktile MXFP8 sweep experts
  (w13 + SiTU-GLU, w2) + combine in one op;
- `route_hip` / `expert_mxfp8` / `combine_hip`: the step-by-step HIP kernels
  (`strix::raon_route_bf16`, `strix::raon_moe_mxfp8_decode`,
  `strix::raon_combine_bf16`);
- `rda_value_scale_hip` / `rda_scale_v_hip`: the RDA write-gate value scale
  and V scaling in HIP (`strix::raon_rda_*`).
"""

from __future__ import annotations

import os

import torch

ROUTE_MAX_TOKENS = 64
HIP_MAX_TOKENS = 64

_COUNTERS: dict[torch.device, torch.Tensor] = {}


def _route_counters(device: torch.device) -> torch.Tensor:
    """The route kernel's completion counter (left zeroed by every launch)."""
    t = _COUNTERS.get(device)
    if t is None:
        t = _COUNTERS[device] = torch.zeros(64, dtype=torch.int32, device=device)
    return t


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
    cap = _hip_tb_cap() if cap is None else max(1, min(int(cap), _HIP_TB_CAP))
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


_W4_OP: list[bool] = []


def _has_w4_op() -> bool:
    if not _W4_OP:
        try:
            torch.ops.strix.raon_moe_w4_decode  # noqa: B018
            _W4_OP.append(True)
        except (AttributeError, RuntimeError):
            _W4_OP.append(False)
    return _W4_OP[0]


def _w4_ok(w: torch.Tensor, s: torch.Tensor, n: int, k: int) -> bool:
    """Packed int32 [E, N, K/8] + bf16 scales [E, N, K/32], contiguous."""
    return (
        w.dtype == torch.int32
        and w.dim() == 3
        and tuple(w.shape[1:]) == (n, k // 8)
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
        and s.dtype == torch.bfloat16
        and s.dim() == 3
        and tuple(s.shape) == (w.shape[0], n, k // 32)
        and s.is_contiguous()
        and s.data_ptr() % 16 == 0
    )


def w4_experts_shape_ok(experts) -> bool:
    """Pure geometry / dtype / alignment check for compressed-tensors W4A16-g32
    Raon-1-mini experts (w13 [E, 2I, 320] int32 + bf16 scales, w2 [E, 2560, 136]).
    Independent of decode/prefill feature switches so disabling one path never
    disables another."""
    if getattr(experts, "num_bits", 4) != 4 or getattr(experts, "group_size", 32) != 32:
        return False
    w13, w2 = experts.w13_weight, experts.w2_weight
    if w13.dim() != 3 or w2.dim() != 3:
        return False
    inter = w2.shape[2] * 8
    return (
        float(experts.gate_cap) > 0
        and float(experts.up_cap) > 0
        and _w4_ok(w13, experts.w13_weight_scale, w13.shape[1], 2560)
        and w13.shape[1] % 128 == 0
        and _w4_ok(w2, experts.w2_weight_scale, 2560, 1088)
        and w13.shape[1] == 2 * inter
    )


def w4_experts_ok(experts) -> bool:
    """Whether `strix::raon_moe_w4_decode` takes these CT experts."""
    from strix_vllm import disabled

    if disabled("raon1_moe_w4_hip") or not _has_w4_op():
        return False
    return w4_experts_shape_ok(experts)


def expert_w4(
    act: torch.Tensor,
    ids: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    a_top_k: int,
    tb: int,
    caps: tuple[float, float] | None = None,
) -> torch.Tensor:
    """`strix::raon_moe_w4_decode`: row `slot` of the result is act[slot //
    a_top_k] times expert ids[slot]'s packed int4 `weight` [E, N, K / 8]
    (int32; bf16 `weight_scale` [E, N, K / 32]): [T * topk, N] bf16, or with
    `caps` the SiTU-GLU of the interleaved (gate, up) pairs, [T * topk, N / 2].
    Slots whose id is -1 give zero rows."""
    n = weight.shape[1]
    situ = caps is not None
    out = torch.empty(
        (ids.numel(), n // 2 if situ else n), dtype=torch.bfloat16, device=act.device
    )
    gate_cap, up_cap = (float(caps[0]), float(caps[1])) if situ else (0.0, 0.0)
    torch.ops.strix.raon_moe_w4_decode(
        out,
        act,
        weight,
        weight_scale,
        ids,
        a_top_k,
        gate_cap,
        up_cap,
        tb,
    )
    return out


_W8_CT_OP: list[bool] = []


def _has_w8_ct_op() -> bool:
    if not _W8_CT_OP:
        try:
            torch.ops.strix.raon_moe_w8_decode  # noqa: B018
            _W8_CT_OP.append(True)
        except (AttributeError, RuntimeError):
            _W8_CT_OP.append(False)
    return _W8_CT_OP[0]


def _w8_ct_ok(w: torch.Tensor, s: torch.Tensor, n: int, k: int, group_size: int) -> bool:
    """Packed uint8b128 int32 [E, N, K/4] + bf16 scales [E, N, K/group_size]."""
    return (
        group_size in (32, 64, 128)
        and k % group_size == 0
        and w.dtype == torch.int32
        and w.dim() == 3
        and tuple(w.shape[1:]) == (n, k // 4)
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
        and s.dtype == torch.bfloat16
        and s.dim() == 3
        and tuple(s.shape) == (w.shape[0], n, k // group_size)
        and s.is_contiguous()
        and s.data_ptr() % 16 == 0
    )


def w8_ct_experts_shape_ok(experts) -> bool:
    """Pure geometry / dtype / alignment check for compressed-tensors W8A16
    (`uint8b128`, `group_size` in {32, 64}) Raon-1-mini experts."""
    if getattr(experts, "num_bits", 4) != 8:
        return False
    group_size = getattr(experts, "group_size", None)
    if group_size not in (32, 64, 128):
        return False
    w13, w2 = experts.w13_weight, experts.w2_weight
    if w13.dim() != 3 or w2.dim() != 3:
        return False
    inter = w2.shape[2] * 4
    return (
        float(experts.gate_cap) > 0
        and float(experts.up_cap) > 0
        and _w8_ct_ok(w13, experts.w13_weight_scale, w13.shape[1], 2560, group_size)
        and w13.shape[1] % 128 == 0
        and _w8_ct_ok(w2, experts.w2_weight_scale, 2560, 1088, group_size)
        and w13.shape[1] == 2 * inter
    )


def w8_ct_experts_ok(experts) -> bool:
    """Whether `strix::raon_moe_w8_decode` takes these CT W8A16 experts."""
    from strix_vllm import disabled

    if disabled("raon1_moe_w8_hip") or not _has_w8_ct_op():
        return False
    return w8_ct_experts_shape_ok(experts)


def expert_w8_ct(
    act: torch.Tensor,
    ids: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    a_top_k: int,
    tb: int,
    caps: tuple[float, float] | None = None,
) -> torch.Tensor:
    """`strix::raon_moe_w8_decode`: row `slot` of the result is act[slot //
    a_top_k] times expert ids[slot]'s packed uint8b128 `weight` [E, N, K / 4]
    (int32; bf16 `weight_scale` [E, N, K / group_size]): [T * topk, N] bf16,
    or with `caps` the SiTU-GLU of interleaved pairs, [T * topk, N / 2]."""
    n = weight.shape[1]
    situ = caps is not None
    out = torch.empty(
        (ids.numel(), n // 2 if situ else n), dtype=torch.bfloat16, device=act.device
    )
    gate_cap, up_cap = (float(caps[0]), float(caps[1])) if situ else (0.0, 0.0)
    torch.ops.strix.raon_moe_w8_decode(
        out,
        act,
        weight,
        weight_scale,
        ids,
        a_top_k,
        gate_cap,
        up_cap,
        tb,
    )
    return out


def situ_prefill_ok(gate_up: torch.Tensor) -> bool:
    """Whether `strix::raon_situ_glu_interleaved` takes this gate_up [R, 2I]."""
    return (
        _has_op("raon_situ_glu_interleaved")
        and gate_up.dtype == torch.bfloat16
        and gate_up.dim() == 2
        and gate_up.is_contiguous()
        and gate_up.is_cuda
        and gate_up.shape[1] > 0
        and gate_up.shape[1] % 2 == 0
        and gate_up.data_ptr() % 4 == 0
    )


def situ_prefill_hip(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """`strix::raon_situ_glu_interleaved`: the SiTU-GLU of the interleaved
    (gate, up) column pairs of `gate_up` [R, 2I] bf16 -> [R, I] bf16, bit for
    bit the fork's eager fp32 `situ_glu_interleaved` (CT prefill path)."""
    out = torch.empty(
        (gate_up.shape[0], gate_up.shape[1] // 2),
        dtype=torch.bfloat16,
        device=gate_up.device,
    )
    if out.numel():
        torch.ops.strix.raon_situ_glu_interleaved(
            out, gate_up, float(gate_cap), float(up_cap)
        )
    return out


def rda_ok(t: torch.Tensor) -> bool:
    return t.dim() == 2 and t.stride(-1) == 1 and t.dtype == torch.bfloat16


_DEFAULT_ON = frozenset(
    {
        "raon1_route_hip",
        "raon1_combine_hip",
        "raon1_rda_hip",
        "raon1_moe_sweep",
        "raon1_shared_stream",
        "raon1_moe_w4_hip",
        "raon1_moe_w8_hip",
        "raon1_ct_prefill_hip",
        "raon1_ct_prefill_wmma",
    }
)
_OPT_IN: dict[str, bool] = {}
# Persistent int32 counters of strix::raon_moe_decode (route [0, 64), w13
# sweep, w2 sweep: 64 + 2 * 8768, csrc/dispatch/raon_moe.cpp); every launch
# leaves them zeroed.
_SWEEP_PART = 8768
_SWEEP_COUNTERS = 64 + 2 * _SWEEP_PART
# Routed slots one sweep takes (64 tokens x top-8).
SWEEP_MAX_SLOTS = 512
_HIP_COUNTERS: dict[torch.device, torch.Tensor] = {}


def opt_in(name: str) -> bool:
    """`name` is on by default (_DEFAULT_ON) or STRIX_ENABLE names it, and
    STRIX_DISABLE does not (read once)."""
    on = _OPT_IN.get(name)
    if on is None:
        from strix_vllm import _env_names, disabled

        on = _OPT_IN[name] = (
            name in _DEFAULT_ON or name in _env_names("STRIX_ENABLE")
        ) and not disabled(name)
    return on


def hip_counters(device: torch.device) -> torch.Tensor:
    t = _HIP_COUNTERS.get(device)
    if t is None:
        t = torch.zeros(_SWEEP_COUNTERS, dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _HIP_COUNTERS[device] = t
    return t


def _has_op(name: str) -> bool:
    try:
        getattr(torch.ops.strix, name)
        return True
    except (AttributeError, RuntimeError):
        return False


def hip_route_ok(x: torch.Tensor, gate_weight: torch.Tensor, bias: torch.Tensor) -> bool:
    """Whether strix::raon_route_bf16 takes this router (Raon: E 128, H 2,560)."""
    e, h = gate_weight.shape
    return (
        _has_op("raon_route_bf16")
        and x.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and x.data_ptr() % 16 == 0
        and x.stride(0) % 8 == 0
        and gate_weight.is_contiguous()
        and gate_weight.data_ptr() % 16 == 0
        and e in (32, 64, 128, 256)
        and h % 16 == 0
        and bias is not None
        and bias.dtype == torch.float32
        and bias.is_contiguous()
    )


def route_hip(x, gate_weight, bias, topk, route_scale, is_padding=None):
    """Expert ids (int32, -1 for padding tokens) and routing weights (fp32),
    both [T * topk], via strix::raon_route_bf16."""
    tokens, hidden = x.shape
    device = x.device
    ids = torch.empty(tokens * topk, dtype=torch.int32, device=device)
    weights = torch.empty(tokens * topk, dtype=torch.float32, device=device)
    partials = torch.empty(
        torch.ops.strix.raon_route_partials(tokens, hidden, gate_weight.shape[0]),
        dtype=torch.float32,
        device=device,
    )
    torch.ops.strix.raon_route_bf16(
        ids, weights, partials, _route_counters(device), x, gate_weight, bias,
        is_padding, topk, float(route_scale),
    )
    return ids, weights


def combine_hip(down, sel, weights, topk, identity, shared=None, steer=None, alpha=0.0):
    """[T, H] bf16 weighted combine (+ optional shared, alpha * steer) via
    strix::raon_combine_bf16."""
    tokens = weights.numel() // topk
    out = torch.empty((tokens, down.shape[1]), dtype=torch.bfloat16, device=down.device)
    if tokens:
        torch.ops.strix.raon_combine_bf16(
            out, down, sel, weights, shared, steer if alpha else None, topk, identity,
            float(alpha),
        )
    return out


def rda_value_scale_hip(beta_raw: torch.Tensor, w_raw: torch.Tensor) -> torch.Tensor:
    out = torch.empty(beta_raw.shape, dtype=torch.float32, device=beta_raw.device)
    torch.ops.strix.raon_rda_value_scale(out, beta_raw, w_raw)
    return out


def rda_scale_v_hip(v: torch.Tensor, scale: torch.Tensor, head_dim: int) -> torch.Tensor:
    out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    torch.ops.strix.raon_rda_scale_v(out, v, scale, head_dim)
    return out


def rda_hip_ok(v: torch.Tensor, head_dim: int) -> bool:
    return (
        _has_op("raon_rda_scale_v")
        and head_dim % 8 == 0
        and v.stride(0) % 8 == 0
        and v.data_ptr() % 16 == 0
    )


def sweep_ok(experts) -> bool:
    """Whether strix::raon_moe_decode takes these experts: the ktile layout
    of Raon-1-mini's MXFP8 experts (hip_experts_ok)."""
    from strix_vllm.models.raon1 import moe_layout as layout

    return (
        _has_op("raon_moe_decode")
        and layout.is_ktile(experts)
        and hip_experts_ok(experts)
    )


def sweep_grid(slots: int, tb: int, cu_count: int, situ: bool) -> tuple[int, int]:
    """(blocks, kchunk) of a raon_moe_sweep call (strix::raon_moe_sweep_cfg)."""
    b, k = torch.ops.strix.raon_moe_sweep_cfg(slots, tb, cu_count, situ)
    return int(b), int(k)


# Slots past which w13 takes the whole K at a pass width <= 2 (sweep_tb).
SWEEP_WHOLE_K_SLOTS = 8


def sweep_tb(slots: int, tb: int, situ: bool) -> int:
    """Pass width of a raon_moe_sweep call, as strix::raon_moe_decode picks it
    (csrc/dispatch/raon_moe.cpp sweep_tb): w2 at most 4; w13 at most 2 past
    SWEEP_WHOLE_K_SLOTS slots (the whole K), except grouped verify's 16."""
    if not situ:
        return min(tb, 4)
    return min(tb, 2) if slots > SWEEP_WHOLE_K_SLOTS and tb <= 8 else tb


def expert_sweep(act, ids, weight5, weight_scale, a_top_k, tb, cu_count, caps=None):
    """One raon_moe_sweep call (w13 with caps, w2 without) on ktile weights."""
    slots = ids.numel()
    n = weight5.shape[1] * weight5.shape[3]
    k = weight5.shape[2] * weight5.shape[4]
    situ = caps is not None
    tb = sweep_tb(slots, tb, situ)
    blocks, kchunk = sweep_grid(slots, tb, cu_count, situ)
    counters = hip_counters(act.device)
    counters = counters[64 : 64 + _SWEEP_PART] if situ else counters[64 + _SWEEP_PART :]
    parts = torch.empty(
        max(torch.ops.strix.raon_moe_sweep_partials(slots, n, k, kchunk, tb, situ), 1),
        dtype=torch.float32,
        device=act.device,
    )
    out = torch.empty((slots, n // 2 if situ else n), dtype=torch.bfloat16, device=act.device)
    gate_cap, up_cap = caps if situ else (0.0, 0.0)
    torch.ops.strix.raon_moe_sweep(
        out, parts, counters, act, weight5, weight_scale.view(torch.uint8), ids, a_top_k,
        float(gate_cap), float(up_cap), tb, blocks, kchunk,
    )
    return out
