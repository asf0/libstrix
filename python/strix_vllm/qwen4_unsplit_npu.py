# SPDX-License-Identifier: GPL-3.0-only
"""Pure-unsplit NPU prefill offload (Option 1A, Raon-1-mini pattern) for Qwen4Exp.

Selected by STRIX_NPU_QWEN4_MODE=unsplit. (In 'auto' mode, hidden_size == 2048
uses the hybrid 'banks3' pipeline in qwen4_banks3_npu.py, which reuses this
module's unsplit layer helpers for PLE layers and < 4096 / non-splittable steps;
hidden_size == 2560 keeps 'banks' in qwen4_exp_npu.py.)

Unlike the 2-bank loop in qwen4_exp_npu.py, the step of N >= STRIX_NPU_MIN_TOKENS
tokens (default 2,048) is NEVER split into banks:
  - Routed MoE runs once per layer on all N tokens (zero doubled 256-expert
    weight DRAM reads).
  - Attention / GDN / QSA metadata is untouched (works with MTP draft rows,
    multi-request batches, prefix caching, deepstack multimodal, DFlash 2 aux
    taps, and all 40 layers including layers 0 and 1 with PLE).

Three projection sites per layer share ONE NpuRuntime (shape GDN_IN, native
K = hidden_size = 2048, banks = 2) and ONE program row count `prog` per step,
so every chain in the step runs on the same hardware context (zero ~1.9 ms
context switches) and only one C arena per bank is pinned:

  1. in_proj (STRIX_NPU_IN_PROJ, default 1):
     GDN in_proj_qkvz + in_proj_ba (11 panels) or QSA qkv_proj [+ indexer with
     STRIX_NPU_INDEXER=1] (8 [or 9] panels). Row-split: kick rows [:s] on NPU
     bank 0, run GPU linear on rows [s:] in parallel, wait + epilogue into
     out[:s] (fused epilogue when 2 outputs).
  2. shared_expert.gate_up_proj (STRIX_NPU_SHARED, default 1):
     All 40 layers (1 panel, 1,024 cols). Kicked at MoERunner's
     maybe_forward_async() in chunks of `prog` rows across both banks (covering
     100% of N <= 2 * prog rows) BEFORE routing + routed experts run on GPU
     (~13-16 ms), then waited + finished after routed experts (100% hidden).
  3. out_proj / o_proj (STRIX_NPU_OUT_PROJ, default 1, from
     STRIX_NPU_OUT_PROJ_MIN_TOKENS default 4096):
     All 40 layers (2,048 x 4,096 = two K=2,048 halves, 2 panels each).
     Row-split: kick half 0 (x[:s, :K]) on bank 0 and half 1 (x[:s, K:]) on
     bank 1, run GPU linear on x[s:] in parallel, wait + fused 2-half epilogue
     (or accumulate=True for W8A8) into out[:s].

Works on bf16, FP8 (bf16 dense linears), GPTQ-Int4 (bf16 dense linears), and
W8A8 (excess-128 uint8 / int8 + weight_scale loaded losslessly via add_layer_i8).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import threading
import time
from typing import Callable, ClassVar

import torch
import torch.nn.functional as F

from strix_vllm import disabled, flint_ops, npu
from strix_vllm import qwen4_exp_npu as q4

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "2048")
_ROW_SPLIT = float(os.environ.get("STRIX_NPU_ROW_SPLIT") or "0.46")
_IN_PROJ_ON = os.environ.get("STRIX_NPU_IN_PROJ", "1") not in ("", "0")
_SHARED_ON = os.environ.get("STRIX_NPU_SHARED", "1") not in ("", "0")
_OUT_PROJ_ON = os.environ.get("STRIX_NPU_OUT_PROJ", "1") not in ("", "0")
_OUT_PROJ_MIN_TOKENS = int(os.environ.get("STRIX_NPU_OUT_PROJ_MIN_TOKENS") or "4096")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")
_GPU_ONLY = os.environ.get("STRIX_NPU_GPU_ONLY", "0") != "0"
_DEBUG = os.environ.get("STRIX_NPU_DEBUG", "") not in ("", "0")
_STATS = os.environ.get("STRIX_NPU_STATS") or ""

# Disjoint layer-id spaces inside the single GDN_IN runtime (layer_idx < 1000).
_IN_ID = 0
_SHARED_ID = 1000
_OUT0_ID = 2000
_OUT1_ID = 3000

# NpuRuntime supports rows_max + at most kMaxRowVariants (4) smaller variants = 5 total.
_MAX_SIZES = 5


def _round16(v: float) -> int:
    return max(npu.ROW_GRANULARITY, (int(round(v)) // npu.ROW_GRANULARITY) * npu.ROW_GRANULARITY)


def _default_sizes(ratio: float, min_tokens: int) -> tuple[int, ...]:
    """Up to 5 program row counts (rows_max=8192 + 4 variants) derived from
    STRIX_NPU_ROW_SPLIT so 2k/4k/6k/8k/16k prefills hit their exact split with
    zero padding and 100% shared-expert coverage in <= 2 banks."""
    r = min(max(ratio, 0.10), 0.90)
    rows_max = 8192
    anchors = (min_tokens, 2048, 4096, 8192) if min_tokens < 2048 else (2048, 4096, 6144, 8192)
    vals = {rows_max}
    for a in anchors:
        vals.add(min(rows_max, _round16(a * r)))
    return tuple(sorted(vals))[:_MAX_SIZES]


def _resolve_sizes() -> tuple[int, ...]:
    raw = os.environ.get("STRIX_NPU_UNSPLIT_SIZES", "").strip()
    if raw:
        vals = npu.sizes(raw, var="STRIX_NPU_UNSPLIT_SIZES")
        if any(v % npu.ROW_GRANULARITY for v in vals):
            raise ValueError(
                f"STRIX_NPU_UNSPLIT_SIZES: row counts must be multiples of {npu.ROW_GRANULARITY}, got {vals}"
            )
        if len(vals) > _MAX_SIZES:
            _logger().warning(
                "libstrix: STRIX_NPU_UNSPLIT_SIZES has %d entries (> %d max variants); keeping first %d + max",
                len(vals), _MAX_SIZES, _MAX_SIZES - 1,
            )
            vals = tuple(vals[: _MAX_SIZES - 1]) + (vals[-1],)
        return tuple(vals)
    return _default_sizes(_ROW_SPLIT, _MIN_TOKENS)


_SIZES: tuple[int, ...] = ()
_ROWS_MAX: int = 8192


def min_tokens() -> int:
    return _MIN_TOKENS


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.strix_vllm.qwen4_unsplit_npu")


def _record_event() -> torch.cuda.Event:
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


def _rows_ok(x: torch.Tensor, k: int) -> bool:
    return (
        x.dim() == 2
        and x.shape[1] == k
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.is_cuda
    )


def _unsplit_linear_spec(mod) -> tuple[int, int, str] | None:
    """(n_out, k_in, kind) for a no-bias, TP=1 bf16 or W8A8 linear."""
    if mod is None:
        return None
    if getattr(mod, "bias", None) is not None:
        return None
    if getattr(mod, "tp_size", 1) != 1:
        return None
    return q4._linear_spec(mod)


def _indexer_mod(layer, qkv_spec: tuple[int, int, str], pitch: int, include_indexer: bool | None = None):
    want = q4._INDEXER if include_indexer is None else include_indexer
    if not want:
        return None
    a = getattr(layer, "self_attn", None)
    idx = getattr(getattr(a, "indexer", None), "index_qk_proj", None)
    idx_spec = _unsplit_linear_spec(idx)
    if idx_spec is None or idx_spec[1] != qkv_spec[1]:
        return None
    if qkv_spec[0] + idx_spec[0] > pitch:
        return None
    return idx


def _in_proj_mods(layer, rt_k: int, pitch: int, include_indexer: bool | None = None) -> tuple | None:
    """Constituent linears of the layer's input projection, or None."""
    if layer.layer_type == "linear_attention":
        m = getattr(layer, "linear_attn", None)
        mods = (getattr(m, "in_proj_qkvz", None), getattr(m, "in_proj_ba", None))
    elif hasattr(layer, "self_attn") and hasattr(layer.self_attn, "qkv_proj"):
        a = layer.self_attn
        qkv_spec = _unsplit_linear_spec(a.qkv_proj)
        if qkv_spec is None:
            return None
        idx = _indexer_mod(layer, qkv_spec, pitch, include_indexer=include_indexer)
        mods = (a.qkv_proj, idx) if idx is not None else (a.qkv_proj,)
    else:
        return None
    specs = [_unsplit_linear_spec(m) for m in mods]
    if any(s is None for s in specs):
        return None
    if any(s[1] != rt_k for s in specs):
        return None
    if sum(s[0] for s in specs) > pitch:
        return None
    return mods


def _shared_mod(layer, rt_k: int, pitch: int):
    """layer.mlp.shared_expert when its gate_up_proj fits the NPU, else None."""
    mlp = getattr(layer, "mlp", None)
    if mlp is None or getattr(mlp, "tp_size", 1) != 1 or getattr(mlp, "is_sequence_parallel", False):
        return None
    sh = getattr(mlp, "shared_expert", None)
    if sh is None or getattr(sh, "down_proj", None) is None or getattr(sh, "act_fn", None) is None:
        return None
    gu = getattr(sh, "gate_up_proj", None)
    spec = _unsplit_linear_spec(gu)
    if spec is None or spec[1] != rt_k or spec[0] > pitch:
        return None
    return sh


def _out_proj_mod(layer, rt_k: int, pitch: int) -> tuple[object, int] | None:
    """(linear_mod, n_halves) for GDN out_proj / attention o_proj, or None."""
    if layer.layer_type == "linear_attention":
        mod = getattr(getattr(layer, "linear_attn", None), "out_proj", None)
    else:
        mod = getattr(getattr(layer, "self_attn", None), "o_proj", None)
    spec = _unsplit_linear_spec(mod)
    if spec is None or spec[0] > pitch:
        return None
    if spec[1] == 2 * rt_k:
        return mod, 2
    if spec[1] == rt_k:
        return mod, 1
    return None


def _pack_mods_weight(mods: tuple) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused bf16 weight or (codes_i8, scales_f32) for 1+ modules with K == rt_k."""
    if all(m.weight.dtype == torch.bfloat16 for m in mods):
        return mods[0].weight if len(mods) == 1 else torch.cat([m.weight for m in mods], dim=0)
    parts = [q4._module_i8(m) for m in mods]
    if len(parts) == 1:
        return parts[0]
    return torch.cat([c for c, _ in parts], dim=0), torch.cat([s for _, s in parts], dim=0)


def _half_weight(mod, half: int, rt_k: int) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """K-slice [:, half*rt_k : (half+1)*rt_k] as bf16 or lossless (codes_i8, scales_f32)."""
    lo, hi = half * rt_k, (half + 1) * rt_k
    w = mod.weight.detach()
    if w.dtype == torch.bfloat16:
        return w[:, lo:hi].contiguous()
    codes, scales = q4._module_i8(mod)
    return codes[:, lo:hi].contiguous(), scales


def _weight_max_l1(w: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> float:
    """Largest output-column L1 norm of the int8 weight codes (for shift diagnostics)."""
    if isinstance(w, tuple):
        codes = w[0]
        # Upcast to int16 before abs() so -128 never overflows signed int8.
        return float(codes.to(torch.int16).abs().sum(dim=1, dtype=torch.int64).max().item())
    return float(npu.code_norms(w)[0])


def pick_step_rows(n: int, sizes: tuple[int, ...], ratio: float) -> tuple[int, int]:
    """(n_npu, prog) for a step of `n` rows.

    Every kick in the step uses `prog` (one of `sizes`) so all 3 sites share a
    single hardware context with zero context switches. `n_npu == prog` is
    chosen from `{p in sizes : p <= n}` to minimize estimated parallel time
    `max(GPU(n - p), NPU(p))` under `STRIX_NPU_ROW_SPLIT = ratio`, where the
    balance point is `p / n = ratio` -> `NPU(p) ~ ((1 - ratio) / ratio) * p`.
    Returns (0, 0) when no warmed size fits in `n`."""
    r = min(max(ratio, 0.10), 0.90)
    slope = (1.0 - r) / r
    best_p = 0
    best_cost = float(n)
    for p in sizes:
        if p > n:
            break
        cost = max(float(n - p), slope * float(p))
        if cost < best_cost:
            best_cost = cost
            best_p = p
    return best_p, best_p


class _State:
    rt = None
    group_in = None     # 1-chunk NpuGroup for fused 2-dest in_proj epilogue
    group_out2 = None   # 2-chunk NpuGroup for fused 2-half bf16 out_proj epilogue
    k = 2048
    failed = False
    sizes: ClassVar[tuple[int, ...]] = ()
    in_layers: ClassVar[dict[int, tuple]] = {}             # idx -> tuple of linears
    shared_layers: ClassVar[dict[int, tuple]] = {}         # idx -> (sh_mod, n_out, is_bf16)
    out_layers: ClassVar[dict[int, tuple]] = {}            # idx -> (linear_mod, n_halves, is_bf16)


def _runtime(model):
    """Opens the single GDN_IN NPU runtime on first long step (vLLM's startup
    profile run, so pinned memory is counted before KV cache sizing)."""
    if _State.rt is not None or _State.failed:
        return _State.rt
    log = _logger()
    rt = None
    try:
        why = npu.util_blocks()
        if why:
            raise RuntimeError(why)
        global _SIZES, _ROWS_MAX
        _SIZES = _resolve_sizes()
        _ROWS_MAX = _SIZES[-1]

        rt_k = int(model.config.hidden_size)
        if not npu.valid_k(rt_k):
            raise RuntimeError(f"hidden_size={rt_k} is not a native NPU K width")
        pitch = npu.pitch(npu.GDN_IN)

        in_plan: list[tuple[int, tuple]] = []
        sh_plan: list[tuple[int, object]] = []
        out_plan: list[tuple[int, object, int]] = []
        for idx, layer in enumerate(model.layers):
            if _IN_PROJ_ON:
                mods = _in_proj_mods(layer, rt_k, pitch)
                if mods is not None:
                    in_plan.append((idx, mods))
            if _SHARED_ON:
                sh = _shared_mod(layer, rt_k, pitch)
                if sh is not None:
                    sh_plan.append((idx, sh))
            if _OUT_PROJ_ON:
                got = _out_proj_mod(layer, rt_k, pitch)
                if got is not None:
                    out_plan.append((idx, got[0], got[1]))

        if not in_plan and not sh_plan and not out_plan:
            raise RuntimeError(f"no supported K={rt_k} projections for unsplit NPU offload")

        site_l1 = {"in_proj": 0.0, "shared": 0.0, "out_proj": 0.0}
        first_lid: int | None = None

        def entries():
            nonlocal first_lid
            # Stream one weight at a time so the startup profile run's peak GPU
            # memory does not hold copies of all layers simultaneously.
            for idx, mods in in_plan:
                w = _pack_mods_weight(mods)
                site_l1["in_proj"] = max(site_l1["in_proj"], _weight_max_l1(w))
                lid = _IN_ID + idx
                if first_lid is None:
                    first_lid = lid
                yield lid, npu.GDN_IN, w
            for idx, sh in sh_plan:
                w = _pack_mods_weight((sh.gate_up_proj,))
                site_l1["shared"] = max(site_l1["shared"], _weight_max_l1(w))
                lid = _SHARED_ID + idx
                if first_lid is None:
                    first_lid = lid
                yield lid, npu.GDN_IN, w
            for idx, mod, n_halves in out_plan:
                for h in range(n_halves):
                    w = _half_weight(mod, h, rt_k)
                    site_l1["out_proj"] = max(site_l1["out_proj"], _weight_max_l1(w))
                    lid = (_OUT0_ID if h == 0 else _OUT1_ID) + idx
                    if first_lid is None:
                        first_lid = lid
                    yield lid, npu.GDN_IN, w

        rt = npu.NpuRuntime.open(
            _ROWS_MAX, entries(), npu.pci(), banks=2, keepalive_ms=_KEEPALIVE_MS, k=rt_k,
        )
        group_in = torch.classes.strix.NpuGroup(
            [rt.c_rt], [0], [1], [0], [0], "vllm.strix_vllm.qwen4_unsplit_npu", False, _DEBUG,
        )
        group_in.set_fused(npu.fused_epilogue(), False)

        group_out2 = None
        if any(nh == 2 for _, _, nh in out_plan):
            group_out2 = torch.classes.strix.NpuGroup(
                [rt.c_rt, rt.c_rt], [_OUT0_ID, _OUT1_ID], [2, 2], [0, 1], [0, rt_k],
                "vllm.strix_vllm.qwen4_unsplit_npu", False, _DEBUG,
            )
            group_out2.set_fused(npu.fused_epilogue(), False)

        # Warm every program size on both banks once so all hardware contexts
        # exist before the first request (~180 ms each on first build).
        assert first_lid is not None
        group_in.warm_rows_shape_bank(list(_SIZES), [npu.GDN_IN], [first_lid], 2)
        npu.reserve_for_kv_sizing(rt.pinned_bytes)
        _ensure_moe_output_alias()

        _State.rt = rt
        _State.group_in = group_in
        _State.group_out2 = group_out2
        _State.k = rt.k
        _State.sizes = _SIZES
        _State.in_layers = {idx: mods for idx, mods in in_plan}
        _State.shared_layers = {
            idx: (sh, int(sh.gate_up_proj.weight.shape[0]), sh.gate_up_proj.weight.dtype == torch.bfloat16)
            for idx, sh in sh_plan
        }
        _State.out_layers = {
            idx: (mod, nh, mod.weight.dtype == torch.bfloat16)
            for idx, mod, nh in out_plan
        }

        sh_str = []
        for name, l1 in site_l1.items():
            if l1 > 0:
                sh_str.append(f"{name}={npu.shift_for(127.0 * l1)}")
        actual_shift = rt.shift.get(npu.GDN_IN, -1)
        keepalive = _KEEPALIVE_MS > 0 and rt.counters() != {}
        log.info(
            "libstrix: npu prefill on (unsplit, K=%d): %d in_proj, %d shared, %d out_proj, "
            "sizes %s (ratio %.2f), from %d tokens, shift gdn_in=%d (%s), %.2f GiB pinned, keep-alive %s",
            rt.k, len(_State.in_layers), len(_State.shared_layers), len(_State.out_layers),
            ",".join(map(str, _SIZES)), _ROW_SPLIT, _MIN_TOKENS, actual_shift,
            ", ".join(sh_str) or "none", rt.pinned_bytes / 2**30,
            f"{_KEEPALIVE_MS} ms" if keepalive else "off",
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        _State.rt = _State.group_in = _State.group_out2 = None
        log.warning("libstrix: npu prefill off (unsplit): %s", e)
        npu.close_quietly(rt)
    return _State.rt


@dataclass(slots=True)
class UnsplitCtx:
    """Runtime handles and layer maps for reusable unsplit 3-site NPU execution.

    Shared between `qwen4_unsplit_npu` (banks=2, out_banks=(0, 1)) and
    `qwen4_banks3_npu` (banks=3, out_banks=(0, 2) for PLE layers 0..first_bank-1
    and the hybrid unsplit fast-path)."""

    rt: object
    group_in: object
    group_out2: object | None
    k: int
    in_layers: dict[int, tuple]
    shared_layers: dict[int, tuple]
    out_layers: dict[int, tuple]
    out_banks: tuple[int, int] = (0, 1)
    max_shared_banks: int = 2


def _state_ctx() -> UnsplitCtx:
    return UnsplitCtx(
        rt=_State.rt,
        group_in=_State.group_in,
        group_out2=_State.group_out2,
        k=_State.k,
        in_layers=_State.in_layers,
        shared_layers=_State.shared_layers,
        out_layers=_State.out_layers,
        out_banks=(0, 1),
        max_shared_banks=2,
    )


def _append_stat(
    stats_sites: list,
    kind: str,
    idx: int,
    sub_bank: int | None,
    n: int,
    n_npu: int,
    ev0,
    ev1,
    ev2,
    ev3,
) -> None:
    if sub_bank is None:
        stats_sites.append((kind, idx, n, n_npu, ev0, ev1, ev2, ev3))
    else:
        stats_sites.append((kind, idx, sub_bank, n, n_npu, ev0, ev1, ev2, ev3))


def _abort_bank(rt, seq: int, bank: int, waited: bool = False) -> None:
    if not waited:
        try:
            rt.wait(seq, bank)
        except Exception:  # noqa: BLE001
            pass
    try:
        rt.retire(seq, bank)
    except Exception:  # noqa: BLE001
        pass


def _run_linear_tail(mod, x_tail: torch.Tensor, out_tail: torch.Tensor) -> None:
    """Compute mod(x_tail) into out_tail (in-place mm_out for bf16, else module call)."""
    if mod.weight.dtype == torch.bfloat16:
        torch.mm(x_tail, mod.weight.t(), out=out_tail)
    else:
        r = mod(x_tail)
        out_tail.copy_(r[0] if isinstance(r, tuple) else r)


def _row_split_in_proj(
    ctx: UnsplitCtx,
    idx: int,
    mods: tuple,
    x: torch.Tensor,
    n_npu: int,
    prog: int,
    stats_sites: list | None,
    sub_bank: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Site 1: row-split in_proj (1 or 2 linears fused into one GDN_IN chain).
    Kicks rows [:n_npu] on NPU bank 0 at `prog`, computes rows [n_npu:] on GPU
    in parallel, then waits + runs epilogue into out[:n_npu]."""
    rt = ctx.rt
    n = x.shape[0]
    seq = rt.kick(_IN_ID + idx, npu.GDN_IN, x[:n_npu], 0, prog)
    ev0 = _record_event() if stats_sites is not None else None
    waited = False
    try:
        outs = [torch.empty((n, m.weight.shape[0]), dtype=x.dtype, device=x.device) for m in mods]
        if n_npu < n:
            x_tail = x[n_npu:]
            for out, m in zip(outs, mods):
                _run_linear_tail(m, x_tail, out[n_npu:])
        ev1 = _record_event() if stats_sites is not None else None
        if stats_sites is not None:
            rt.wait(seq, 0)
            waited = True
            ev2 = _record_event()
        else:
            ev2 = None
        if len(mods) >= 2 and ctx.group_in.fused():
            ctx.group_in.assemble_qwen4_into(idx, npu.GDN_IN, seq, 0, n_npu, outs)
            waited = True
        else:
            dests = []
            col = 0
            for out in outs:
                width = out.shape[1]
                dests.append((out[:n_npu], col, width))
                col += width
            rt.result_into(seq, dests, 0, accumulate=False, wait=(stats_sites is None))
            waited = True
        ev3 = _record_event() if stats_sites is not None else None
    except BaseException:
        _abort_bank(rt, seq, 0, waited=waited)
        raise
    rt.retire(seq, 0)
    if stats_sites is not None:
        _append_stat(stats_sites, "in_proj", idx, sub_bank, n, n_npu, ev0, ev1, ev2, ev3)
    return tuple(outs)


class _OutProjStandIn(torch.nn.Module):
    """Site 3 stand-in for GDN out_proj / attention o_proj during one layer call."""

    def __init__(
        self,
        ctx: UnsplitCtx,
        idx: int,
        orig,
        n_halves: int,
        is_bf16: bool,
        n_npu: int,
        prog: int,
        stats_sites: list | None,
        sub_bank: int | None = None,
    ):
        super().__init__()
        object.__setattr__(self, "_ctx", ctx)
        object.__setattr__(self, "_orig", orig)
        self._idx = idx
        self._n_halves = n_halves
        self._is_bf16 = is_bf16
        self._n_npu = n_npu
        self._prog = prog
        self._stats_sites = stats_sites
        self._sub_bank = sub_bank

    def forward(self, x: torch.Tensor):
        ctx = self._ctx
        rt = ctx.rt
        k_need = self._n_halves * rt.k
        if (
            not isinstance(x, torch.Tensor)
            or x.dim() != 2
            or x.shape[1] != k_need
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or x.shape[0] < _OUT_PROJ_MIN_TOKENS
            or self._n_npu <= 0
            or self._n_npu > x.shape[0]
        ):
            return self._orig(x)
        if x.stride(1) != 1:
            x = x.contiguous()
        n = x.shape[0]
        s = self._n_npu
        prog = self._prog
        n_out = int(self._orig.weight.shape[0])

        bank0, bank1 = ctx.out_banks
        if self._n_halves == 1:
            seq = rt.kick(_OUT0_ID + self._idx, npu.GDN_IN, x[:s], bank0, prog)
            ev0 = _record_event() if self._stats_sites is not None else None
            waited = False
            try:
                out = torch.empty((n, n_out), dtype=x.dtype, device=x.device)
                if s < n:
                    _run_linear_tail(self._orig, x[s:], out[s:])
                ev1 = _record_event() if self._stats_sites is not None else None
                if self._stats_sites is not None:
                    rt.wait(seq, bank0)
                    waited = True
                    ev2 = _record_event()
                else:
                    ev2 = None
                rt.result_into(seq, [(out[:s], 0, n_out)], bank0, accumulate=False,
                               wait=(self._stats_sites is None))
                waited = True
                ev3 = _record_event() if self._stats_sites is not None else None
            except BaseException:
                _abort_bank(rt, seq, bank0, waited=waited)
                raise
            rt.retire(seq, bank0)
            if self._stats_sites is not None:
                _append_stat(self._stats_sites, "out_proj", self._idx, self._sub_bank, n, s, ev0, ev1, ev2, ev3)
            return out, None

        # 2 K-halves: half 0 on bank0, half 1 on bank1 at `prog` rows (zero context switch
        # even when s < prog; kick zero-pads s..prog and epi_source reads `s` live rows).
        seq0 = rt.kick(_OUT0_ID + self._idx, npu.GDN_IN, x[:s, :rt.k], bank0, prog)
        try:
            seq1 = rt.kick(_OUT1_ID + self._idx, npu.GDN_IN, x[:s, rt.k:], bank1, prog)
        except BaseException:
            _abort_bank(rt, seq0, bank0, waited=False)
            raise

        # Fast fused 2-half C++ path: computes bf16 GPU tail [s:], waits both
        # banks, folds both halves in FP32 registers in one epilogue launch, and
        # retires both banks. Safe for W8A8 only when s == n (no mm_out tail).
        if (
            (self._is_bf16 or s == n)
            and self._stats_sites is None
            and ctx.group_out2 is not None
            and ctx.group_out2.fused()
        ):
            try:
                out = ctx.group_out2.assemble_q35([self._orig.weight], x, s, [seq0, seq1], 0)[0]
            except BaseException:
                _abort_bank(rt, seq0, bank0, waited=False)
                _abort_bank(rt, seq1, bank1, waited=False)
                raise
            return out, None

        ev0 = _record_event() if self._stats_sites is not None else None
        waited0 = waited1 = False
        try:
            out = torch.empty((n, n_out), dtype=x.dtype, device=x.device)
            if s < n:
                _run_linear_tail(self._orig, x[s:], out[s:])
            ev1 = _record_event() if self._stats_sites is not None else None
            rt.wait(seq0, bank0)
            waited0 = True
            rt.wait(seq1, bank1)
            waited1 = True
            ev2 = _record_event() if self._stats_sites is not None else None
            rt.result_into(seq0, [(out[:s], 0, n_out)], bank0, accumulate=False, wait=False)
            rt.result_into(seq1, [(out[:s], 0, n_out)], bank1, accumulate=True, wait=False)
            ev3 = _record_event() if self._stats_sites is not None else None
        except BaseException:
            _abort_bank(rt, seq0, bank0, waited=waited0)
            _abort_bank(rt, seq1, bank1, waited=waited1)
            raise
        rt.retire(seq0, bank0)
        rt.retire(seq1, bank1)
        if self._stats_sites is not None:
            _append_stat(self._stats_sites, "out_proj", self._idx, self._sub_bank, n, s, ev0, ev1, ev2, ev3)
        return out, None


def _kick_shared_chunks(ctx: UnsplitCtx, idx: int, x: torch.Tensor, prog: int) -> list[tuple[int, int, int, int]]:
    """Kick up to `min(rt.banks, ctx.max_shared_banks)` chunks of `prog` rows of
    layer `idx`'s shared_expert (Bank 0 = [0:prog], Bank 1 = [prog:min(n, 2*prog)])."""
    rt = ctx.rt
    n = x.shape[0]
    want = min(rt.banks, ctx.max_shared_banks, (n + prog - 1) // prog)
    chunks: list[tuple[int, int, int, int]] = []
    try:
        for bank in range(want):
            lo = bank * prog
            hi = min(n, (bank + 1) * prog)
            seq = rt.kick(_SHARED_ID + idx, npu.GDN_IN, x[lo:hi], bank, prog)
            chunks.append((lo, hi, seq, bank))
    except BaseException:
        _abort_chunks(rt, chunks)
        raise
    return chunks


def _abort_chunks(rt, chunks: list[tuple[int, int, int, int]]) -> None:
    if rt is None or not chunks:
        chunks.clear()
        return
    for _lo, _hi, seq, bank in chunks:
        _abort_bank(rt, seq, bank, waited=False)
    chunks.clear()


_ALIAS_TLS = threading.local()
_GATED_ADD_OK: dict[int, bool] = {}
_LOGGED_SHARED_OPS: set[tuple] = set()
_SHARED_ACT_MODS: tuple | None = None


def _log_shared_once(key: tuple, msg: str, *args) -> None:
    if key in _LOGGED_SHARED_OPS:
        return
    _LOGGED_SHARED_OPS.add(key)
    _logger().info(msg, *args)


def _ensure_moe_output_alias() -> None:
    """Enable FusedMoEKernelModularImpl's output_alias on gfx1151 TritonExperts.

    Upstream gates `fused_out = output_alias` on `rocm_aiter_ops.is_fused_moe_enabled()`
    under ROCm, leaving non-AITER ROCm experts writing to workspace13 and copying
    `[M, H]` into `output` in `TopKWeightAndReduceNoOP.apply` (~6.7 ms across
    76 banked calls on 8k Qwen4-35B-A3B). CUDA already enables it unconditionally.
    """
    if disabled("moe_output_alias"):
        return
    try:
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
        from vllm.model_executor.layers.fused_moe.modular_kernel import (
            FusedMoEKernelModularImpl,
        )
    except ImportError:
        return
    if getattr(FusedMoEKernelModularImpl, "_strix_output_alias", False):
        return

    orig_fused_experts = FusedMoEKernelModularImpl._fused_experts
    orig_allocate_buffers = FusedMoEKernelModularImpl._allocate_buffers

    def _fused_experts_aliased(self, *args, **kwargs):
        output_alias = kwargs.get("output_alias")
        if output_alias is None and len(args) >= 14:
            output_alias = args[13]
        if output_alias is None or not isinstance(self.fused_experts, TritonExperts):
            return orig_fused_experts(self, *args, **kwargs)
        prev = getattr(_ALIAS_TLS, "pair", None)
        _ALIAS_TLS.pair = (self, output_alias)
        try:
            return orig_fused_experts(self, *args, **kwargs)
        finally:
            _ALIAS_TLS.pair = prev

    def _allocate_buffers_aliased(self, *args, **kwargs):
        workspace13, workspace2, fused_out, fused_out_is_specialized = (
            orig_allocate_buffers(self, *args, **kwargs)
        )
        pair = getattr(_ALIAS_TLS, "pair", None)
        alias = pair[1] if pair is not None and pair[0] is self else None
        if (
            alias is not None
            and not fused_out_is_specialized
            and alias.shape == fused_out.shape
            and alias.dtype == fused_out.dtype
            and alias.device == fused_out.device
            and alias.is_contiguous()
        ):
            return workspace13, workspace2, alias, True
        return workspace13, workspace2, fused_out, fused_out_is_specialized

    FusedMoEKernelModularImpl._fused_experts = _fused_experts_aliased
    FusedMoEKernelModularImpl._allocate_buffers = _allocate_buffers_aliased
    FusedMoEKernelModularImpl._strix_output_alias = True
    _log_shared_once(
        ("moe_output_alias",),
        "libstrix: MoE modular output_alias enabled on TritonExperts (skips TopKWeightAndReduceNoOP copy)",
    )


def _shared_act(sh, gate_up: torch.Tensor):
    """Apply shared_expert.act_fn, routing unfused bf16 SiluAndMul to
    `strix::flint_silu_and_mul_bf16` instead of vLLM's compiled Triton kernel."""
    global _SHARED_ACT_MODS
    if _SHARED_ACT_MODS is None:
        from vllm.model_executor.layers.activation import SiluAndMul
        from vllm.model_executor.layers.fusion.fused_act_quant import (
            _FUSED_ACT_QUANT,
            maybe_fused_act_quant,
        )
        from vllm.model_executor.layers.fusion.quant_activation import (
            get_input_quant_key,
        )

        _SHARED_ACT_MODS = (
            SiluAndMul,
            _FUSED_ACT_QUANT,
            maybe_fused_act_quant,
            get_input_quant_key,
        )
    SiluAndMul, fused_act_quant, maybe_fused_act_quant, get_input_quant_key = _SHARED_ACT_MODS

    act_fn = sh.act_fn
    key = get_input_quant_key(sh.down_proj)
    if key is not None and (type(act_fn), key) in fused_act_quant:
        return maybe_fused_act_quant(act_fn, gate_up, sh.down_proj)
    if (
        type(act_fn) is SiluAndMul
        and not disabled("flint_silu_mul")
        and hasattr(torch.ops.strix, "flint_silu_and_mul_bf16")
        and flint_ops.takes_silu_mul(gate_up)
    ):
        d = gate_up.shape[1] // 2
        _log_shared_once(
            ("shared_silu_mul", d),
            "libstrix: shared_expert silu_and_mul(%d) -> strix flint_silu_and_mul_bf16",
            d,
        )
        out = torch.empty((gate_up.shape[0], d), dtype=gate_up.dtype, device=gate_up.device)
        if gate_up.shape[0] > 0:
            torch.ops.strix.flint_silu_and_mul_bf16(out, gate_up)
        return out
    return maybe_fused_act_quant(act_fn, gate_up, sh.down_proj)


def _has_moe_gated_add() -> bool:
    if disabled("moe_gated_add"):
        return False
    return hasattr(torch.ops.strix, "moe_gated_add_bf16")


def _takes_moe_gated_add(
    routed: torch.Tensor,
    shared: torch.Tensor,
    gate_logit: torch.Tensor,
) -> bool:
    if not _has_moe_gated_add():
        return False
    if (
        not routed.is_cuda
        or routed.dtype != torch.bfloat16
        or routed.dim() != 2
        or routed.stride(1) != 1
        or shared.device != routed.device
        or shared.dtype != torch.bfloat16
        or shared.shape != routed.shape
        or shared.stride(1) != 1
        or gate_logit.device != routed.device
        or gate_logit.dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    if gate_logit.dim() == 2:
        if gate_logit.shape != (routed.shape[0], 1):
            return False
    elif gate_logit.dim() == 1:
        if gate_logit.shape != (routed.shape[0],):
            return False
    else:
        return False
    h = int(routed.shape[1])
    ok = _GATED_ADD_OK.get(h)
    if ok is None:
        import strix

        ok = _GATED_ADD_OK[h] = (
            strix.select("moe_gated_add", hidden=h, dtype=torch.bfloat16) is not None
        )
    return ok


def _can_detach_shared_epilogue(experts, sh) -> bool:
    """Whether we can bypass MoERunner's unfused `shared_output + fused_output`
    add and fuse `routed += sigmoid(expert_gate(x)) * shared_down` in-place."""
    if not _has_moe_gated_add() or sh.expert_gate is None:
        return False
    mc = getattr(experts, "moe_config", None)
    if mc is None:
        return False
    if (
        mc.tp_size != 1
        or mc.ep_size != 1
        or mc.dp_size != 1
        or mc.pcp_size != 1
        or mc.is_sequence_parallel
    ):
        return False
    if (
        getattr(experts, "routed_input_transform", None) is not None
        or getattr(experts, "routed_output_transform", None) is not None
        or getattr(experts, "routed_scaling_factor", 1.0) != 1.0
        or getattr(experts, "_fse_fuse_gate", False)
    ):
        return False
    if hasattr(getattr(experts, "router", None), "zero_expert_output"):
        return False
    if getattr(experts, "_forward_entry", None) is not torch.ops.vllm.moe_forward_shared:
        return False
    return True


def _apply_shared_epilogue(
    routed: torch.Tensor,
    shared_down: torch.Tensor,
    sh,
    x: torch.Tensor,
) -> torch.Tensor:
    """In-place combine of routed MoE output with shared_expert down_proj output."""
    if sh.expert_gate is None:
        routed.add_(shared_down)
        return routed
    gate_logit = sh.expert_gate(x)[0]
    if _takes_moe_gated_add(routed, shared_down, gate_logit):
        h = int(routed.shape[1])
        _log_shared_once(
            ("moe_gated_add", h),
            "libstrix: MoE shared epilogue(H=%d) -> strix moe_gated_add_bf16",
            h,
        )
        torch.ops.strix.moe_gated_add_bf16(routed, routed, shared_down, gate_logit)
        return routed
    routed.add_(F.sigmoid(gate_logit) * shared_down)
    return routed


def _finish_shared(
    ctx: UnsplitCtx,
    idx: int,
    sh,
    n_out: int,
    is_bf16: bool,
    x: torch.Tensor,
    chunks: list[tuple[int, int, int, int]],
    ev0,
    stats_sites: list | None,
    sub_bank: int | None = None,
    apply_gate: bool = True,
) -> torch.Tensor:
    """Finish shared_expert after routed experts: GPU tail (if any), NPU wait +
    epilogue, retire, act_fn, down_proj, and optional sigmoid(expert_gate)."""
    rt = ctx.rt
    n = x.shape[0]
    done = chunks[-1][1]
    waited_banks: set[int] = set()
    try:
        gate_up = torch.empty((n, n_out), dtype=x.dtype, device=x.device)
        if done < n:
            _run_linear_tail(sh.gate_up_proj, x[done:], gate_up[done:])
        ev1 = _record_event() if stats_sites is not None else None
        for _lo, _hi, seq, bank in chunks:
            rt.wait(seq, bank)
            waited_banks.add(bank)
        ev2 = _record_event() if stats_sites is not None else None
        for lo, hi, seq, bank in chunks:
            rt.result_into(seq, [(gate_up[lo:hi], 0, n_out)], bank, accumulate=False, wait=False)
        ev3 = _record_event() if stats_sites is not None else None
    except BaseException:
        for _lo, _hi, seq, bank in chunks:
            _abort_bank(rt, seq, bank, waited=(bank in waited_banks))
        chunks.clear()
        raise
    try:
        for _lo, _hi, seq, bank in chunks:
            rt.retire(seq, bank)
    finally:
        chunks.clear()
    if stats_sites is not None:
        _append_stat(stats_sites, "shared", idx, sub_bank, n, done, ev0, ev1, ev2, ev3)

    out = _shared_act(sh, gate_up)
    out, _ = sh.down_proj(out)
    if apply_gate and sh.expert_gate is not None:
        out = F.sigmoid(sh.expert_gate(x)[0]) * out
    return out


class _NpuSharedExperts(torch.nn.Module):
    """Site 2 proxy for MoERunner._shared_experts during one MoE call.

    Uses MoERunner's own async-overlap protocol:
      - maybe_forward_async(x): kicks shared_expert.gate_up_proj onto NPU and
        returns True, so MoERunner skips NO_OVERLAP / MK_INTERNAL_OVERLAPPED.
      - GPU runs router gate + top-k + routed experts (~13-16 ms).
      - wait(): waits NPU, runs epilogue + SiluAndMul + down_proj + expert_gate.
      - output: returns the finished shared expert tensor to MoERunner.
    """

    def __init__(
        self,
        ctx: UnsplitCtx,
        orig,
        idx: int,
        sh,
        n_out: int,
        is_bf16: bool,
        prog: int,
        stats_sites: list | None,
        sub_bank: int | None = None,
    ):
        super().__init__()
        # Store module refs outside _modules so swapping on experts does not
        # mutate child-module ownership or traverse parameters.
        object.__setattr__(self, "_ctx", ctx)
        object.__setattr__(self, "_orig", orig)
        object.__setattr__(self, "_sh", sh)
        self._idx = idx
        self._n_out = n_out
        self._is_bf16 = is_bf16
        self._prog = prog
        self._stats_sites = stats_sites
        self._sub_bank = sub_bank
        self._chunks: list[tuple[int, int, int, int]] = []
        self._x: torch.Tensor | None = None
        self._out: torch.Tensor | None = None
        self._ev0 = None
        self._active = False

    def maybe_forward_async(self, shared_experts_input: torch.Tensor | None) -> bool:
        rt = self._ctx.rt
        if (
            shared_experts_input is None
            or shared_experts_input.shape[0] == 0
            or not _rows_ok(shared_experts_input, rt.k)
        ):
            self._active = False
            return self._orig.maybe_forward_async(shared_experts_input)
        self._chunks = _kick_shared_chunks(self._ctx, self._idx, shared_experts_input, self._prog)
        self._x = shared_experts_input
        self._ev0 = _record_event() if self._stats_sites is not None else None
        self._active = True
        return True

    def forward(self, shared_experts_input: torch.Tensor, order) -> None:
        if self._active:
            return None
        return self._orig(shared_experts_input, order)

    def wait(self) -> None:
        if not self._active:
            self._orig.wait()
            return
        x, self._x = self._x, None
        assert x is not None
        self._out = _finish_shared(
            self._ctx, self._idx, self._sh, self._n_out, self._is_bf16, x,
            self._chunks, self._ev0, self._stats_sites, sub_bank=self._sub_bank,
        )

    @property
    def output(self) -> torch.Tensor:
        if self._active:
            out, self._out = self._out, None
            self._active = False
            assert out is not None
            return out
        return self._orig.output

    def abort(self) -> None:
        _abort_chunks(self._ctx.rt, self._chunks)
        self._x = None
        self._out = None
        self._active = False


def run_mixer(
    ctx: UnsplitCtx,
    layer,
    idx: int,
    block_input: torch.Tensor,
    positions: torch.Tensor,
    n_npu: int,
    prog: int,
    stats_sites: list | None,
    sub_bank: int | None = None,
) -> torch.Tensor:
    """Runs GDN or QSA/full attention with Site 1 (in_proj) and Site 3 (out_proj/o_proj)."""
    given = None
    in_mods = ctx.in_layers.get(idx)
    if in_mods is not None and n_npu > 0 and _rows_ok(block_input, ctx.k):
        given = _row_split_in_proj(ctx, idx, in_mods, block_input, n_npu, prog, stats_sites, sub_bank=sub_bank)

    out_info = ctx.out_layers.get(idx)
    use_out = (
        out_info is not None
        and n_npu > 0
        and block_input.shape[0] >= _OUT_PROJ_MIN_TOKENS
    )

    if layer.layer_type == "linear_attention":
        m = layer.linear_attn
        saved_in = (m.in_proj_qkvz, m.in_proj_ba) if given is not None else None
        saved_out = m.out_proj if use_out else None
        if given is not None:
            m.in_proj_qkvz, m.in_proj_ba = q4._Given(), q4._Given()
            m.in_proj_qkvz.out, m.in_proj_ba.out = given
        if use_out:
            orig_mod, nh, is_bf16 = out_info
            m.out_proj = _OutProjStandIn(
                ctx, idx, orig_mod, nh, is_bf16, n_npu, prog, stats_sites, sub_bank=sub_bank,
            )
        try:
            return m(hidden_states=block_input)
        finally:
            if saved_in is not None:
                m.in_proj_qkvz, m.in_proj_ba = saved_in
            if saved_out is not None:
                m.out_proj = saved_out

    a = layer.self_attn
    idx_mod = getattr(getattr(a, "indexer", None), "index_qk_proj", None)
    saved_in = (a.qkv_proj, idx_mod) if given is not None else None
    saved_out = a.o_proj if use_out else None
    if given is not None:
        a.qkv_proj = q4._Given()
        a.qkv_proj.out = given[0]
        if idx_mod is not None and len(given) > 1:
            a.indexer.index_qk_proj = q4._Given()
            a.indexer.index_qk_proj.out = given[1]
    if use_out:
        orig_mod, nh, is_bf16 = out_info
        a.o_proj = _OutProjStandIn(
            ctx, idx, orig_mod, nh, is_bf16, n_npu, prog, stats_sites, sub_bank=sub_bank,
        )
    try:
        return a(hidden_states=block_input, positions=positions)
    finally:
        if saved_in is not None:
            a.qkv_proj = saved_in[0]
            if saved_in[1] is not None:
                a.indexer.index_qk_proj = saved_in[1]
        if saved_out is not None:
            a.o_proj = saved_out


def run_mlp(
    ctx: UnsplitCtx,
    layer,
    idx: int,
    b_in: torch.Tensor,
    prog: int,
    stats_sites: list | None,
    sub_bank: int | None = None,
) -> torch.Tensor:
    """Runs layer.mlp with Site 2 (shared_expert.gate_up_proj overlapped behind routed MoE)."""
    sh_info = ctx.shared_layers.get(idx)
    if sh_info is None or prog <= 0 or b_in.shape[0] == 0 or not _rows_ok(b_in, ctx.k):
        return layer.mlp(b_in)

    sh, n_out, is_bf16 = sh_info
    mlp = layer.mlp
    experts = getattr(mlp, "experts", None)
    orig_se = getattr(experts, "_shared_experts", None)

    # Standard TP=1 path: MoERunner owns SharedExperts.
    if not getattr(mlp, "replicate_shared_expert", False) and orig_se is not None:
        if _can_detach_shared_epilogue(experts, sh):
            orig_shape = b_in.shape
            x = b_in.view(-1, orig_shape[-1])
            chunks = _kick_shared_chunks(ctx, idx, x, prog)
            ev0 = _record_event() if stats_sites is not None else None
            orig_entry = experts._forward_entry
            experts._shared_experts = None
            experts._forward_entry = torch.ops.vllm.moe_forward
            try:
                routed = experts(hidden_states=x, router_logits=x)
            except BaseException:
                _abort_chunks(ctx.rt, chunks)
                raise
            finally:
                experts._shared_experts = orig_se
                experts._forward_entry = orig_entry
            shared_down = _finish_shared(
                ctx, idx, sh, n_out, is_bf16, x, chunks, ev0, stats_sites,
                sub_bank=sub_bank, apply_gate=False,
            )
            _apply_shared_epilogue(routed, shared_down, sh, x)
            return routed.view(orig_shape)

        proxy = _NpuSharedExperts(
            ctx, orig_se, idx, sh, n_out, is_bf16, prog, stats_sites, sub_bank=sub_bank,
        )
        experts._shared_experts = proxy
        try:
            return mlp(b_in)
        finally:
            experts._shared_experts = orig_se
            proxy.abort()

    # Replicated shared-expert path: kick NPU before routed experts, finish after.
    if getattr(mlp, "replicate_shared_expert", False) and experts is not None:
        orig_shape = b_in.shape
        x = b_in.view(-1, orig_shape[-1])
        if x.shape[0] == 0:
            return mlp(b_in)
        chunks = _kick_shared_chunks(ctx, idx, x, prog)
        ev0 = _record_event() if stats_sites is not None else None
        try:
            routed = experts(hidden_states=x, router_logits=x)
        except BaseException:
            _abort_chunks(ctx.rt, chunks)
            raise
        shared_down = _finish_shared(
            ctx, idx, sh, n_out, is_bf16, x, chunks, ev0, stats_sites,
            sub_bank=sub_bank, apply_gate=False,
        )
        _apply_shared_epilogue(routed, shared_down, sh, x)
        return routed.view(orig_shape)

    return mlp(b_in)


def run_unsplit_layer(
    ctx: UnsplitCtx,
    model,
    idx: int,
    layer,
    hidden: torch.Tensor,
    bo: torch.Tensor | None,
    inj: torch.Tensor | None,
    positions: torch.Tensor,
    input_ids,
    query_start_loc,
    ngram_context,
    ds: list[torch.Tensor],
    aux_out: list,
    n_npu: int,
    prog: int,
    stats_sites: list | None,
    sub_bank: int | None = None,
    aux_as_list: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Runs one Qwen4Exp decoder layer (including optional PLE) unsplit with 3-site NPU offload."""
    cfg = model.config
    attn_hc = layer.attn_hyper_connection
    if getattr(layer, "ple", None) is not None:
        if bo is not None and inj is not None:
            hidden = attn_hc.combine(hidden, bo, inj)
            bo = inj = None
        if input_ids is None or query_start_loc is None or ngram_context is None:
            raise RuntimeError("PLE inputs were not prepared")
        hidden = layer.ple(hidden, input_ids, query_start_loc, ngram_context)

    if bo is not None and inj is not None:
        hidden, b_in, inj = attn_hc.combine_and_mix(hidden, bo, inj)
    else:
        hidden, b_in, inj = attn_hc.mix(hidden)
    bo = None

    attn_out = run_mixer(ctx, layer, idx, b_in, positions, n_npu, prog, stats_sites, sub_bank=sub_bank)
    hidden, b_in, inj = layer.mlp_hyper_connection.combine_and_mix(hidden, attn_out, inj)
    bo = run_mlp(ctx, layer, idx, b_in, prog, stats_sites, sub_bank=sub_bank)

    if idx < len(ds):
        e = ds[idx].unsqueeze(-2).expand(-1, cfg.hc_count, cfg.hidden_size).flatten(-2)
        hidden = layer.mlp_hyper_connection.combine(hidden, bo, inj) + e
        bo = inj = None
    if idx + 1 in model.aux_hidden_state_layers:
        if bo is not None:
            hidden = layer.mlp_hyper_connection.combine(hidden, bo, inj)
            bo = inj = None
        t = hidden.unflatten(-1, (cfg.hc_count, cfg.hidden_size)).mean(dim=-2)
        aux_out.append([t] if aux_as_list else t)
    return hidden, bo, inj


def forward_with_ctx(
    ctx: UnsplitCtx,
    model,
    input_ids,
    positions,
    query_start_loc,
    ngram_context,
    sizes: tuple[int, ...],
    inputs_embeds=None,
    deepstack=None,
    *,
    gpu_only: bool = False,
    stats_path: str = "",
    stats_mode: str = "unsplit",
    on_chain_error: Callable[[RuntimeError], None] | None = None,
):
    """Unsplit eager Qwen4ExpModel.forward with 3-site NPU offload on `ctx`."""
    rt = ctx.rt
    cfg = model.config
    n = int(positions.shape[-1])
    n_npu, prog = (0, 0) if gpu_only else pick_step_rows(n, sizes, _ROW_SPLIT)

    t0 = time.perf_counter()
    stats_sites: list | None = [] if stats_path else None
    if stats_sites is not None:
        rt.take_stats()  # reset relay counters for this step

    if inputs_embeds is None:
        if input_ids is None:
            raise ValueError("input_ids or inputs_embeds is required")
        inputs_embeds = model.embed_input_ids(input_ids)
    hidden = inputs_embeds.repeat(1, cfg.hc_count)
    ds = [] if deepstack is None else [deepstack[f"deepstack_input_embeds_{i}"] for i in range(len(deepstack))]
    aux_out: list[torch.Tensor] = []

    bo = inj = None
    for idx, layer in enumerate(model.layers):
        hidden, bo, inj = run_unsplit_layer(
            ctx, model, idx, layer, hidden, bo, inj, positions,
            input_ids, query_start_loc, ngram_context, ds, aux_out,
            n_npu, prog, stats_sites,
        )

    final = model.hyper_connection_mixer
    if bo is not None:
        multi, sample, _ = final.combine_and_mix(hidden, bo, inj)
    else:
        multi, sample, _ = final.mix(hidden)
    if model._mtp_hidden_buffer is not None:
        model._mtp_hidden_buffer[: multi.shape[0]].copy_(multi)

    # Check once the step's GPU work is done: a failed chain releases the GPU
    # wait so its C rows may be garbage; never return corrupted outputs.
    torch.cuda.current_stream().synchronize()
    try:
        rt.check()
    except RuntimeError as e:
        if on_chain_error is not None:
            on_chain_error(e)
        raise

    if stats_sites is not None:
        _write_stats(
            rt, n, n_npu, prog, (time.perf_counter() - t0) * 1e3, stats_sites,
            stats_path=stats_path, mode=stats_mode,
        )

    if aux_out:
        return sample, aux_out
    return sample


def _on_chain_error(e: RuntimeError) -> None:
    _State.failed = True
    _State.rt = _State.group_in = _State.group_out2 = None
    _logger().error("libstrix: npu prefill off (unsplit) after a failed NPU chain: %s", e)


def forward(
    model,
    input_ids,
    positions,
    query_start_loc,
    ngram_context,
    inputs_embeds=None,
    deepstack=None,
):
    """Unsplit eager Qwen4ExpModel.forward with 3-site NPU offload."""
    return forward_with_ctx(
        _state_ctx(),
        model,
        input_ids,
        positions,
        query_start_loc,
        ngram_context,
        _State.sizes,
        inputs_embeds=inputs_embeds,
        deepstack=deepstack,
        gpu_only=_GPU_ONLY,
        stats_path=_STATS,
        stats_mode="unsplit",
        on_chain_error=_on_chain_error,
    )


def _write_stats(
    rt,
    n: int,
    n_npu: int,
    prog: int,
    wall_ms: float,
    stats_sites: list,
    stats_path: str = _STATS,
    mode: str = "unsplit",
) -> None:
    st = rt.take_stats()
    i = 3 * npu.GDN_IN
    sites = []
    for kind, layer, rows, npu_rows, ev0, ev1, ev2, ev3 in stats_sites:
        sites.append({
            "kind": kind,
            "layer": layer,
            "n": rows,
            "npu_rows": npu_rows,
            "window_ms": round(ev0.elapsed_time(ev1), 3),
            "stall_ms": round(ev1.elapsed_time(ev2), 3),
            "epilogue_ms": round(ev2.elapsed_time(ev3), 3),
        })
    rec = {
        "mode": mode,
        "n": n,
        "n_npu": n_npu,
        "prog": prog,
        "wall_ms": round(wall_ms, 2),
        "gdn_in": {"chains": st[i], "busy_ms": round(st[i + 1] / 1e6, 2), "k2d_ms": round(st[i + 2] / 1e6, 2)},
        "counters": rt.counters(),
        "sites": sites,
    }
    with open(stats_path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def maybe_forward(
    owner,
    inner,
    orig,
    input_ids,
    positions,
    intermediate_tensors=None,
    inputs_embeds=None,
    **kwargs,
):
    """Dispatch entry from qwen4_exp_npu's patched forward when mode == 'unsplit'."""
    n = int(positions.shape[-1])
    can_run = (
        n >= _MIN_TOKENS
        and intermediate_tensors is None
        and (input_ids is not None or inputs_embeds is not None)
        and not _State.failed
        and not torch.cuda.is_current_stream_capturing()
        and not inner.use_hc_sequence_parallel
        and inner.hyper_connection_mixer is not None
        and inner.start_layer == 0
        and inner.end_layer == len(inner.layers)
    )
    if can_run and _runtime(inner) is not None:
        if not _GPU_ONLY and pick_step_rows(n, _State.sizes, _ROW_SPLIT)[0] == 0:
            return orig(owner, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        deepstack = None
        if inputs_embeds is not None and hasattr(owner, "_get_deepstack_input_embeds"):
            deepstack = owner._get_deepstack_input_embeds(inputs_embeds.size(0))
        try:
            return forward(
                inner,
                input_ids,
                positions,
                kwargs.get("query_start_loc"),
                kwargs.get("ngram_context"),
                inputs_embeds,
                deepstack,
            )
        finally:
            if inputs_embeds is not None and hasattr(owner, "_clear_deepstack_input_embeds"):
                owner._clear_deepstack_input_embeds(inputs_embeds.size(0))
    return orig(owner, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
