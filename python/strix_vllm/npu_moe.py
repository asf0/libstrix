# SPDX-License-Identifier: GPL-3.0-only
"""Grouped-MoE w13 co-execution on XDNA2 NPU (Stage 3B).

Opt-in via ``STRIX_ENABLE=npu_moe`` (``STRIX_DISABLE=npu`` or
``STRIX_DISABLE=npu_moe`` always wins). Splits a layer's routed experts into
``[0, e_npu)`` (w13 on XDNA2, w2 on GPU) and ``[e_npu, E)`` (w13 + w2 on GPU
in parallel with XDNA2) using zero-copy slices of ``moe_align_block_size``'s
sorted blocks.

All grouped-MoE kicks share the model's existing single XDNA2 hardware context
with zero context switches.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import torch

from strix_vllm import _env_names, disabled

_log = logging.getLogger("vllm.strix_vllm.npu_moe")

# Matches csrc/npu/runtime.h (kMaxGroupedCommands = 4 * 36 = 144).
MAX_GROUPED_COMMANDS = 144
_A_STEP_BYTES = 12288

# Exact 16-entry LUT from csrc/moe/w4_lut16.h (symmetric non-uniform 4-bit grid).
_LUT16_VALS = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


def enabled() -> bool:
    """True when ``STRIX_ENABLE=npu_moe`` is set and neither ``npu`` nor
    ``npu_moe`` is disabled."""
    return (
        "npu_moe" in _env_names("STRIX_ENABLE")
        and not disabled("npu")
        and not disabled("npu_moe")
    )


def min_tokens() -> int:
    return int(os.environ.get("STRIX_NPU_MOE_MIN_TOKENS") or "1536")


def num_experts(total_experts: int, default_n: int) -> int:
    raw = os.environ.get("STRIX_NPU_MOE_EXPERTS", "").strip()
    n = int(raw) if raw else int(default_n)
    return max(0, min(int(total_experts), n))


def max_row_frac(default_frac: float = 0.0) -> float:
    """Maximum fraction of total routed token-slots (`num_tokens * top_k`) to
    offload to NPU in a single layer. Capping dynamically on the prefix of
    `counts` eliminates NPU stalls on skewed layers where experts `0..e_npu-1`
    happen to receive 40%+ of tokens."""
    raw = os.environ.get("STRIX_NPU_MOE_MAX_FRAC", "").strip()
    return float(raw) if raw else float(default_frac)


def _chain_steps(rows_pad: int, k: int) -> int:
    kc = k // 64
    last = rows_pad // 16 - 1
    return kc * (last // 12) + 2 * ((last % 12) * kc // 24) + kc


def _rotate_weight(w: torch.Tensor, had_mode: int, is_h128: bool) -> torch.Tensor:
    """Align a [N, K] bf16 weight to the NPU's active rotation space."""
    w = w.contiguous()
    if is_h128 and had_mode == 1:
        return w
    if is_h128:
        out = torch.empty_like(w)
        torch.ops.strix.hadamard128(w, out)
        w = out
    if had_mode == 2:
        out = torch.empty_like(w)
        torch.ops.strix.rht2_bf16(w, out)
        return out
    if had_mode == 1:
        out = torch.empty_like(w)
        torch.ops.strix.hadamard128(w, out)
        return out
    return w


def rotate_activation(
    x: torch.Tensor, had_mode: int, is_h128: bool, *, x_h128: torch.Tensor | None = None
) -> torch.Tensor:
    """Rotate [T, K] bf16 activations ONCE (not per top_k slot) for NPU pack."""
    if is_h128 and had_mode == 1:
        if x_h128 is not None:
            return x_h128
        out = torch.empty_like(x)
        torch.ops.strix.hadamard128(x, out)
        return out
    if had_mode == 2:
        out = torch.empty_like(x)
        torch.ops.strix.rht2_bf16(x, out)
        return out
    if had_mode == 1:
        out = torch.empty_like(x)
        torch.ops.strix.hadamard128(x, out)
        return out
    return x


def find_routed_experts(mod):
    """Locate the RoutedExperts / FusedMoE module owning w13_weight(_packed)."""
    if mod is None:
        return None
    for cand in (
        mod,
        getattr(mod, "routed_experts", None),
        getattr(mod, "experts", None),
    ):
        if cand is not None and (
            getattr(cand, "w13_weight", None) is not None
            or getattr(cand, "w13_weight_packed", None) is not None
        ):
            return cand
    if hasattr(mod, "modules"):
        for sub in mod.modules():
            if (
                getattr(sub, "w13_weight", None) is not None
                or getattr(sub, "w13_weight_packed", None) is not None
            ):
                return sub
    return None


def _find_experts_flags(experts_mod) -> tuple[bool, bool, list[int] | None]:
    """Return (is_h128, is_lut16, block_shape) for a FusedMoE/RoutedExperts module."""
    ex = find_routed_experts(experts_mod) or experts_mod
    qm = getattr(ex, "quant_method", None)
    me = getattr(qm, "moe_quant_config", None)
    mk = getattr(qm, "moe_kernel", None)
    inner = (
        getattr(mk, "fused_experts", None)
        or getattr(qm, "experts", None)
        or getattr(ex, "experts", None)
    )
    is_h128 = bool(
        getattr(ex, "_strix_hadamard128", False)
        or getattr(inner, "_strix_hadamard128", False)
    )
    is_lut16 = bool(
        getattr(ex, "_strix_lut16", False)
        or getattr(inner, "_strix_lut16", False)
    )
    bs = getattr(inner, "block_shape", None) or getattr(me, "block_shape", None)
    if bs is None and qm is not None:
        qc = getattr(qm, "quant_config", None)
        bs = getattr(qc, "weight_block_size", None)
    return is_h128, is_lut16, bs


def extract_expert_w13(
    experts_mod, e: int, k: int, had_mode: int
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Extract expert `e`'s w13 weight [N, K] in the NPU's rotation space.

    Supports BF16, FP8 (per-tensor, per-expert, per-channel, 2D block),
    W4A16/GSQ/LUT16 packed uint8/int32, and INT8.
    """
    ex = find_routed_experts(experts_mod)
    if ex is None:
        raise RuntimeError(f"npu_moe: {type(experts_mod).__name__} has no w13_weight")
    w13 = getattr(ex, "w13_weight", None)
    if w13 is None:
        w13 = getattr(ex, "w13_weight_packed", None)

    is_h128, is_lut16, block_shape = _find_experts_flags(ex)
    we = w13[e]

    # 1. BF16
    if we.dtype == torch.bfloat16:
        w_bf16 = we[:, :k].contiguous()
        return _rotate_weight(w_bf16, had_mode, is_h128)

    # 2. FP8 (e4m3fn / e4m3fnuz)
    if we.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        s = getattr(ex, "w13_weight_scale", None)
        if s is None:
            s = getattr(ex, "w13_weight_scale_inv", None)
        wf = we.to(torch.float32)
        if s is not None:
            se = s if s.ndim <= 1 and s.numel() == 1 else s[e]
            sf = se.to(torch.float32)
            if sf.ndim == 0 or sf.numel() == 1:
                wf = wf * sf.reshape(())
            elif sf.ndim == 1 and sf.shape[0] == wf.shape[0]:
                wf = wf * sf.unsqueeze(1)
            elif sf.ndim == 2 and sf.shape[1] == 1:
                wf = wf * sf
            elif sf.ndim == 2:
                bn = (wf.shape[0] + sf.shape[0] - 1) // sf.shape[0]
                bk = (wf.shape[1] + sf.shape[1] - 1) // sf.shape[1]
                sf_exp = sf.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)
                wf = wf * sf_exp[: wf.shape[0], : wf.shape[1]]
            else:
                raise RuntimeError(
                    f"npu_moe: unsupported FP8 scale shape {tuple(s.shape)} for w13 {tuple(w13.shape)}"
                )
        w_bf16 = wf[:, :k].to(torch.bfloat16).contiguous()
        return _rotate_weight(w_bf16, had_mode, is_h128)

    # 3. Packed W4A16 / GSQ / LUT16 (uint8 [E, N, K//2] or int32 [E, N, K//8])
    if we.dtype in (torch.uint8, torch.int32):
        wb = we.contiguous().view(torch.uint8)
        n_rows, k_half = wb.shape
        if k_half * 2 < k:
            raise RuntimeError(
                f"npu_moe: packed w13 shape {tuple(wb.shape)} too narrow for K={k}"
            )
        lo = (wb & 0x0F).to(torch.int32)
        hi = ((wb >> 4) & 0x0F).to(torch.int32)
        q = torch.stack((lo, hi), dim=-1).reshape(n_rows, k_half * 2)[:, :k]
        if is_lut16:
            lut = torch.tensor(_LUT16_VALS, dtype=torch.float32, device=q.device)
            qf = lut[q]
        else:
            qf = (q - 8).to(torch.float32)
        s = getattr(ex, "w13_weight_scale", None)
        if s is None:
            s = getattr(ex, "w13_scale", None)
        if s is None:
            raise RuntimeError("npu_moe: packed W4A16 w13 missing w13_weight_scale")
        se = s[e].to(torch.float32)
        if se.ndim == 2 and se.shape[0] == n_rows:
            gsize = k // se.shape[1]
            sf = se.repeat_interleave(gsize, dim=1)[:, :k]
        elif se.ndim == 2 and se.shape[1] == n_rows:
            gsize = k // se.shape[0]
            sf = se.t().contiguous().repeat_interleave(gsize, dim=1)[:, :k]
        else:
            raise RuntimeError(
                f"npu_moe: unsupported W4A16 scale shape {tuple(se.shape)} for n={n_rows}, k={k}"
            )
        w_bf16 = (qf * sf).to(torch.bfloat16).contiguous()
        return _rotate_weight(w_bf16, had_mode, is_h128)

    # 4. INT8 (per-channel)
    if we.dtype == torch.int8:
        s = getattr(ex, "w13_weight_scale", None)
        if s is None:
            raise RuntimeError("npu_moe: int8 w13 missing w13_weight_scale")
        se = s[e].to(torch.float32).reshape(-1)
        if (had_mode == 0 and not is_h128) or (had_mode == 1 and is_h128):
            return (we[:, :k].contiguous(), se.contiguous())
        w_bf16 = (we[:, :k].to(torch.float32) * se.unsqueeze(1)).to(torch.bfloat16).contiguous()
        return _rotate_weight(w_bf16, had_mode, is_h128)

    raise RuntimeError(f"npu_moe: unsupported w13_weight dtype {we.dtype}")


@dataclass
class ActiveMoe:
    rt: object
    group_id: int
    bank: int
    side_stream: torch.cuda.Stream | None
    hadamard: int
    is_h128: bool
    e_npu: int
    min_tokens: int
    max_row_frac: float = 0.0


_ACTIVE: ActiveMoe | None = None
_HOST_BUFS: dict[tuple[str, int], torch.Tensor] = {}


def _upload_async(
    rows: list[list[int]],
    cols: int,
    dtype: torch.dtype,
    key: tuple[str, int],
    dev: torch.device,
) -> torch.Tensor:
    """Copy a small int metadata table to `dev` asynchronously on the current
    stream via a reusable pinned host buffer (zero hipHostMalloc and zero
    blocking of `cur_stream`)."""
    n = len(rows)
    buf = _HOST_BUFS.get(key)
    if buf is None or buf.shape[0] < n or buf.shape[1] != cols or buf.dtype != dtype:
        cap = max(n, 256 if cols >= 4 else 4096)
        buf = torch.empty((cap, cols), dtype=dtype, pin_memory=True)
        _HOST_BUFS[key] = buf
    sub = buf[:n]
    sub.copy_(torch.tensor(rows, dtype=dtype))
    return sub.to(dev, non_blocking=True)


def set_active(ctx: ActiveMoe | None) -> ActiveMoe | None:
    global _ACTIVE
    prev = _ACTIVE
    _ACTIVE = ctx
    return prev


def active() -> ActiveMoe | None:
    return _ACTIVE


def _plan_slabs(
    counts: list[int],
    offsets: list[int],
    k: int,
    pitch: int,
    panels: int,
    a_limit: int,
    c_limit: int,
) -> list[tuple[list[list[int]], list[list[int]], list[list[int]], list[int], int]]:
    """Partition active NPU experts into <=MAX_GROUPED_COMMANDS arena-fitting slabs."""
    slabs = []
    meta_pack: list[list[int]] = []
    meta_epi: list[list[int]] = []
    group_map: list[list[int]] = []
    items_flat: list[int] = []
    a_off = 0
    c_off = 0
    row_prefix = 0
    cmds = 0

    for e, c in enumerate(counts):
        if c <= 0:
            continue
        rpad = ((c + 15) // 16) * 16
        groups = rpad // 16
        steps = _chain_steps(rpad, k)
        a_bytes = steps * _A_STEP_BYTES
        c_bytes = rpad * pitch * 2
        if a_bytes > a_limit or c_bytes > c_limit:
            raise RuntimeError(
                f"npu_moe: single expert {e} (rows={rpad}) exceeds bank arena "
                f"(need A={a_bytes}/{a_limit}, C={c_bytes}/{c_limit})"
            )
        if cmds > 0 and (
            cmds + panels > MAX_GROUPED_COMMANDS
            or a_off + a_bytes > a_limit
            or c_off + c_bytes > c_limit
        ):
            slabs.append((meta_pack, meta_epi, group_map, items_flat, row_prefix))
            meta_pack, meta_epi, group_map, items_flat = [], [], [], []
            a_off = c_off = row_prefix = cmds = 0

        a_idx = len(meta_pack)
        meta_pack.append([offsets[e], c, a_off, steps])
        meta_epi.append([e, offsets[e], c, c_off, row_prefix])
        items_flat.extend((e, rpad, a_off, c_off))
        for ge in range(groups):
            group_map.append([a_idx, ge])
        a_off += a_bytes
        c_off += c_bytes
        row_prefix += c
        cmds += panels

    if meta_pack:
        slabs.append((meta_pack, meta_epi, group_map, items_flat, row_prefix))
    return slabs


def run_split(
    ctx: ActiveMoe,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_post: torch.Tensor,
    bm: int,
    act_kind: int,
    cache2: torch.Tensor,
    run_gpu_w13_w2,
    run_gpu_w2_only,
    *,
    x_h128: torch.Tensor | None = None,
) -> bool:
    """Execute routed MoE split across NPU (e < e_npu w13) and GPU (e >= e_npu
    w13+w2 in parallel, then e < e_npu w2). Returns True when handled."""
    num_tokens = int(x.shape[0])
    if num_tokens < ctx.min_tokens or torch.cuda.is_current_stream_capturing():
        return False
    rt = ctx.rt
    if ctx.group_id not in rt.moe_pitch:
        return False

    top_k = int(topk_ids.shape[1])
    k = int(x.shape[1])
    if k != int(rt.k):
        return False

    counts, offsets, slot_ids = torch.ops.strix.npu_moe_bucket(topk_ids, ctx.e_npu)
    cur = torch.cuda.current_stream()

    trace = os.environ.get("STRIX_NPU_MOE_TRACE") == "1"
    t_sync0 = time.perf_counter() if trace else 0.0
    counts_l = counts.tolist()
    t_sync1 = time.perf_counter() if trace else 0.0

    # Dynamic prefix row-budget cap: because `sorted_ids` is ordered by
    # ascending expert ID, truncating `counts_l` to a prefix `0..e_eff-1`
    # keeps `offsets_l[:e_eff]`, `slot_ids[:total_npu_rows]`, and the single
    # zero-copy `sorted_ids[:gpu_off]` / `sorted_ids[gpu_off:]` split exact
    # while eliminating stalls on layers with heavy routing skew.
    if ctx.max_row_frac > 0.0:
        row_budget = max(1, int(ctx.max_row_frac * num_tokens * top_k))
        e_eff = 0
        acc = 0
        for c in counts_l:
            if acc + c > row_budget:
                break
            acc += c
            e_eff += 1
        counts_eff = counts_l[:e_eff]
    else:
        counts_eff = counts_l

    total_npu_rows = sum(counts_eff)
    if total_npu_rows == 0:
        return False

    offsets_l = offsets.tolist()[: len(counts_eff)]
    pitch = int(rt.moe_pitch[ctx.group_id])
    panels = int(rt.moe_panels[ctx.group_id])
    a_limit = int(rt.a[ctx.bank][1])
    c_limit = int(rt.c[ctx.bank][0][1])

    slabs = _plan_slabs(counts_eff, offsets_l, k, pitch, panels, a_limit, c_limit)
    if not slabs:
        return False

    gpu_blk = sum((c + bm - 1) // bm for c in counts_eff)
    gpu_off = gpu_blk * bm
    dev = x.device
    a_scales = torch.empty((total_npu_rows,), dtype=torch.float32, device=dev)

    # Kick slab 0 on cur_stream BEFORE launching GPU Phase 1 so pack_a runs
    # immediately with zero CU starvation against moe_gemm (which otherwise
    # saturates all 40 CUs and delays a side_stream pack_a until Phase 1 ends).
    x_npu = rotate_activation(x, ctx.hadamard, ctx.is_h128, x_h128=x_h128)
    mp0, me0, gm0, ifl0, srows0 = slabs[0]
    mp0_t = _upload_async(mp0, 4, torch.int64, ("mp", 0), dev)
    me0_t = _upload_async(me0, 5, torch.int64, ("me", 0), dev)
    gm0_t = _upload_async(gm0, 2, torch.int32, ("gm", 0), dev)
    seq0 = rt.kick_grouped(
        ctx.group_id, ctx.bank, x_npu, slot_ids, top_k, mp0_t, gm0_t, ifl0, a_scales
    )

    ev_kicked = torch.cuda.Event(enable_timing=True) if trace else None
    if ev_kicked is not None:
        ev_kicked.record(cur)

    # GPU Phase 1 (w13 + w2 for e >= e_npu) runs in parallel with XDNA2 slab 0!
    n_gpu = num_post - gpu_off
    run_gpu_w13_w2(sorted_ids[gpu_off:], expert_ids[gpu_blk:], n_gpu)

    ev_gpu1 = torch.cuda.Event(enable_timing=True) if trace else None
    if ev_gpu1 is not None:
        ev_gpu1.record(cur)

    # Wait (should be ~0 ms when balanced) + scatter slab 0 into cache2, retire bank.
    rt.moe_result_act(
        seq0, ctx.bank, a_scales, slot_ids, me0_t, srows0, cache2, act_kind, True
    )
    rt.retire(seq0, ctx.bank)

    # Extra slabs (rare — only if arena was too small for 1 slab).
    for si in range(1, len(slabs)):
        mp, me, gm, ifl, srows = slabs[si]
        mp_t = _upload_async(mp, 4, torch.int64, ("mp", si), dev)
        me_t = _upload_async(me, 5, torch.int64, ("me", si), dev)
        gm_t = _upload_async(gm, 2, torch.int32, ("gm", si), dev)
        seq_i = rt.kick_grouped(
            ctx.group_id, ctx.bank, x_npu, slot_ids, top_k, mp_t, gm_t, ifl, a_scales
        )
        rt.moe_result_act(
            seq_i, ctx.bank, a_scales, slot_ids, me_t, srows, cache2, act_kind, True
        )
        rt.retire(seq_i, ctx.bank)

    ev_after_wait = torch.cuda.Event(enable_timing=True) if trace else None
    if ev_after_wait is not None:
        ev_after_wait.record(cur)
    if gpu_off > 0:
        n_npu = num_post.new_full((1,), gpu_off)
        run_gpu_w2_only(sorted_ids[:gpu_off], expert_ids[:gpu_blk], n_npu)
    if trace and ev_kicked is not None and ev_gpu1 is not None and ev_after_wait is not None:
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_end.record(cur)
        ev_end.synchronize()
        _log.warning(
            "npu_moe trace L=%d rows=%d/%d slabs=%d sync=%.2fms gpu1=%.2fms wait_epi=%.2fms w2_npu=%.2fms",
            ctx.group_id,
            total_npu_rows,
            num_tokens * top_k,
            len(slabs),
            (t_sync1 - t_sync0) * 1000,
            ev_kicked.elapsed_time(ev_gpu1),
            ev_gpu1.elapsed_time(ev_after_wait),
            ev_after_wait.elapsed_time(ev_end),
        )
    return True
