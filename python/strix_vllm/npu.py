# SPDX-License-Identifier: GPL-3.0-only
"""XDNA2 NPU input projections for prefill (Qwen3.8-Flash-Next, Qwen3.8-27B,
Raon-1-mini).

On by default where the NPU is usable (`unavailable()` is None): the device
node passed into the container and an unlimited memlock limit, with
`--gpu-memory-utilization` at most STRIX_NPU_MAX_UTIL (0.82).
STRIX_DISABLE=npu turns it off; STRIX_ENABLE=npu forces it past both checks.

The runtime (csrc/npu) is linked into strix._C; torch.classes.strix.NpuBuilder
and NpuRuntime (csrc/dispatch/npu_runtime.cpp) drive it, with the numerics,
the shift rule (STRIX_NPU_SHIFT) and the diagnostics (STRIX_NPU_DIAG)
described there. This module keeps what touches vLLM (detection, the GPU_UTIL
gate, the KV-sizing reservation) and the names the hooks use:

    rt = NpuRuntime.open(rows_max, layers, pci, banks=2)  # layers: (index, shape, weight)
    seq = rt.kick(layer, shape, x, bank)       # packs x on the current stream
                                               # (rows=R: run the R-row program, x zero-padded)
    rt.result_into(seq, [(out, c_col, n)], bank)  # stream waits, epilogue into out
    rt.retire(seq, bank)                       # after the last reader of the bank
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import functools
import logging
import os
from typing import NamedTuple

import torch
from torch import nn

import strix

GDN_IN, QSA_IN = 0, 1
SHAPES = (GDN_IN, QSA_IN)
SHAPE_NAMES = {GDN_IN: "gdn_in", QSA_IN: "qsa_in"}
K = 2560
K_MIN = 512
K_MAX = 3200
K_STEP = 128
PANEL_N = 1200
_PAGE_BYTES = 4096
ROW_GRANULARITY = 16


# Default overlap-ROI priority multipliers by projection site class for
# STRIX_NPU_BUDGET_GB selection (higher = better prefill speedup per pinned GiB).
SITE_PRIORITY: dict[str, float] = {
    "gate_up": 1.50,
    "in_proj": 1.40,
    "shared": 1.35,
    "qkv": 1.25,
    "shared_down": 1.15,
    "out_proj": 0.90,
    "down": 0.70,
}


@dataclass(frozen=True)
class NpuSiteCandidate:
    """One candidate NPU projection site for STRIX_NPU_BUDGET_GB selection."""

    site_id: str
    group: str
    layer_idx: int
    pinned_bytes: int
    flops: float
    priority: float = 1.0

    @property
    def roi(self) -> float:
        """Weighted compute-per-pinned-byte ROI (higher = selected earlier)."""
        return (float(self.priority) * float(self.flops)) / max(int(self.pinned_bytes), 1)


def _align_page(nbytes: int) -> int:
    n = int(nbytes)
    if n <= 0:
        return 0
    return ((n + _PAGE_BYTES - 1) // _PAGE_BYTES) * _PAGE_BYTES


def budget_bytes(raw: str | None = None) -> int | None:
    """Parse ``STRIX_NPU_BUDGET_GB`` (pinned SHMEM cap in GiB).

    Returns integer bytes when a positive cap is set, or ``None`` when unset /
    empty / ``0`` / ``off`` / ``none`` / ``unlimited``. Raises ``ValueError``
    on negative or non-numeric values."""
    val = os.environ.get("STRIX_NPU_BUDGET_GB", "") if raw is None else raw
    s = str(val).strip().lower()
    if not s or s in ("0", "0.0", "off", "none", "unlimited"):
        return None
    try:
        gb = float(s)
    except ValueError as exc:
        raise ValueError(
            f"STRIX_NPU_BUDGET_GB: expected positive GiB number, got {val!r}"
        ) from exc
    if gb < 0 or gb != gb or gb == float("inf"):
        raise ValueError(
            f"STRIX_NPU_BUDGET_GB: expected finite positive GiB number, got {val!r}"
        )
    if gb == 0.0:
        return None
    return int(gb * (1 << 30))


def estimate_panel_bytes(
    n_live: int, chunk_ks: int | Sequence[int]
) -> int:
    """Estimate pinned B-panel SHMEM bytes for one NPU layer entry."""
    if n_live <= 0:
        return 0
    ks = (int(chunk_ks),) if isinstance(chunk_ks, int) else tuple(int(k) for k in chunk_ks)
    panels = (int(n_live) + PANEL_N - 1) // PANEL_N
    return sum(panels * _align_page(PANEL_N * k) for k in ks if k > 0)


def estimate_arena_bytes(
    rows_max: int,
    max_k: int,
    banks: int,
    shapes: Sequence[int] = (GDN_IN,),
) -> int:
    """Estimate pinned A + C arena SHMEM bytes across ``banks``."""
    if rows_max <= 0 or max_k <= 0 or banks <= 0:
        return 0
    kc = max(1, int(max_k) // 64)
    g = max(1, (int(rows_max) + ROW_GRANULARITY - 1) // ROW_GRANULARITY)
    steps = kc * ((g - 1) // 12) + 2 * (((g - 1) % 12) * kc // 24) + kc
    a_bytes = _align_page(steps * 12288)
    default_pitch = {GDN_IN: 16800, QSA_IN: 14400}
    c_total = 0
    for shape in shapes:
        p = default_pitch.get(int(shape), 16800)
        c_total += _align_page(int(rows_max) * p * 2)
    return int(banks) * (a_bytes + c_total)


def select_sites_under_budget(
    candidates: Sequence[NpuSiteCandidate],
    max_bytes: int | None,
    *,
    arena_bytes: int = 0,
) -> tuple[list[NpuSiteCandidate], int]:
    """Deterministically select highest-ROI NPU sites strictly under ``max_bytes``.

    Ranks candidates by ``(roi = priority * flops / pinned_bytes, priority,
    flops, -pinned_bytes, -layer_idx, -site_id)`` descending and greedily keeps
    sites while ``arena_bytes + sum(pinned_bytes) <= max_bytes``. Returns
    ``(selected_in_original_order, estimated_total_bytes)``."""
    items = list(candidates)
    arena = max(0, int(arena_bytes))
    if max_bytes is None:
        return items, arena + sum(c.pinned_bytes for c in items)
    cap = max(0, int(max_bytes))
    weight_cap = cap - arena
    if weight_cap <= 0 or not items:
        return [], 0
    ranked = sorted(
        items,
        key=lambda c: (
            -c.roi,
            -float(c.priority),
            -float(c.flops),
            int(c.pinned_bytes),
            int(c.layer_idx),
            str(c.site_id),
        ),
    )
    chosen_ids: set[str] = set()
    used_weights = 0
    for cand in ranked:
        cost = int(cand.pinned_bytes)
        if cost <= 0:
            chosen_ids.add(cand.site_id)
            continue
        if used_weights + cost <= weight_cap:
            chosen_ids.add(cand.site_id)
            used_weights += cost
        elif chosen_ids:
            # Stop in strict ROI order once higher-priority sites fill the
            # budget so tiny leftover slack does not activate a stray single
            # layer of a lower-ROI site (or force an extra shape C-arena).
            break
    selected = [c for c in items if c.site_id in chosen_ids]
    return selected, (arena + used_weights) if selected else 0


def valid_k(k: int) -> bool:
    """Whether `k` is a native chain GEMM input width (multiple of 128 in 512..3200)."""
    return K_MIN <= k <= K_MAX and k % K_STEP == 0

_log = logging.getLogger("vllm.strix_vllm.npu")
# C++ log messages (the STRIX_NPU_DIAG report, Raon's failures) reach logging
# with their text; NPU variables of group "npu" are read now, at import.
strix._C.npu_set_logger(lambda name, level, msg: logging.getLogger(name).log(level, msg))
torch.ops.strix.dispatch_init("npu")

DEVICE = "/dev/accel/accel0"
# Above this GPU_UTIL the NPU's pinned memory (weight panels and arenas) leaves
# the host under the memory guard (docs/docker.md#npu-prefill).
MAX_UTIL = float(os.environ.get("STRIX_NPU_MAX_UTIL") or "0.82")


def forced() -> bool:
    """STRIX_ENABLE=npu: on whatever the detection and GPU_UTIL say."""
    names = {s.strip() for s in os.environ.get("STRIX_ENABLE", "").split(",")}
    return "npu" in names


def unavailable() -> str | None:
    """Why the NPU cannot be used in this process, or None when it can: the
    device node and an unlimited memlock limit (the weight panels and arenas
    are pinned). The driver and the programs are checked when the runtime
    opens."""
    if not os.path.exists(DEVICE):
        return f"no {DEVICE}"
    if not os.access(DEVICE, os.R_OK | os.W_OK):
        return f"{DEVICE} is not readable and writable"
    import resource

    soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != resource.RLIM_INFINITY and soft < 16 << 30:
        return f"memlock limit {soft >> 20} MiB (needs unlimited: ulimits memlock -1)"
    return None


def util_blocks() -> str | None:
    """Why this engine's GPU_UTIL leaves no room for the NPU, or None. Skipped
    under STRIX_ENABLE=npu or when no vLLM config is current."""
    if forced():
        return None
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
    except ImportError:
        return None
    util = getattr(getattr(cfg, "cache_config", None), "gpu_memory_utilization", None)
    if util is None or util <= MAX_UTIL:
        return None
    return (
        f"--gpu-memory-utilization {util:g} leaves too little host memory for its "
        f"pinned memory (<= {MAX_UTIL:g}, or STRIX_ENABLE=npu to force it)"
    )


# The NPU row counts of a bank (`var`, else `default`), sorted: sizes(default, var="STRIX_NPU_SIZES").
sizes = strix._C.npu_sizes
# Elements per C row of a chain program of `shape` (16,800 GdnIn, 14,400 QsaIn).
pitch = strix._C.npu_pitch
# The smallest shift (0..31) at which no |S| <= max_abs saturates int16.
shift_for = strix._C.npu_shift_for
# STRIX_NPU_SHIFT parsed: {shape: shift} (-1 automatic) or {shape: ("rms", r)}.
shift_request = strix._C.npu_shift_request
# The calibrated shift for rows of code RMS <= r: rms_shift(l1, l2, r).
rms_shift = strix._C.npu_rms_shift
# (max column L1, max column L2) of a layer's int8 weight codes.
code_norms = torch.classes.strix.NpuBuilder.code_norms


class ProgramInfo(NamedTuple):
    """struct strix_npu_program_info (csrc/npu/c_api.cpp header)."""

    struct_size: int
    kind: int
    rows: int
    row_granularity: int
    k: int
    panel_n: int
    panels: int
    pitch: int
    c_type: int
    shift: int
    a_scaled: int
    lean: int
    a_bytes: int
    b_bytes: int
    c_bytes: int
    c_span: int
    c_panel_stride: int


def geometry(shape: int, rows: int = ROW_GRANULARITY, shift: int = 0) -> ProgramInfo:
    """A chain program's geometry for `shape` at `rows` (a multiple of 16),
    without a runtime."""
    return ProgramInfo(**strix._C.npu_geometry(shape, rows, shift))


_kv_reserve: torch.Tensor | None = None


def reserve_for_kv_sizing(nbytes: int) -> None:
    """Holds `nbytes` of GPU memory until the hook's forward returns
    (`releases_kv_reserve`). The runtimes open in vLLM's startup profile run,
    whose peak memory sizes the KV cache, and their pinned host memory is not
    GPU memory vLLM sees; this puts that much in the peak, so
    `--gpu-memory-utilization` covers the NPU too (both are host RAM here). It
    has to stay allocated through the step: freed at once, the step's
    activations reuse the block and only 0.16 of 0.88 GiB reached the peak
    (Raon-1-mini)."""
    global _kv_reserve
    if nbytes <= 0:
        return
    try:
        _kv_reserve = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    except torch.OutOfMemoryError:
        _log.warning("libstrix: npu: could not reserve %.2f GiB for the pinned memory", nbytes / 2**30)


def releases_kv_reserve(fn):
    """Wraps a hook's patched model forward: frees the reservation of
    `reserve_for_kv_sizing` when the step that opened the runtimes ends."""

    @functools.wraps(fn)
    def run(*args, **kwargs):
        global _kv_reserve
        try:
            return fn(*args, **kwargs)
        finally:
            if _kv_reserve is not None:
                _kv_reserve = None
                torch.cuda.empty_cache()

    return run


class NpuRuntime:
    """One NPU runtime (torch.classes.strix.NpuRuntime, `rt.c_rt`) with every
    layer's projection panels resident and `banks` independent A/C arena
    sets. Every call enqueues on the current stream. This class keeps npu.py's
    attributes and its (out, c_col, n) destinations."""

    def __init__(self, c_rt):
        self.c_rt = c_rt
        self.rows_max = c_rt.rows_max()
        self.banks = c_rt.banks()
        self.pinned_bytes = c_rt.pinned_bytes()
        flat = c_rt.layers()
        keys = list(zip(flat[0::2], flat[1::2]))
        shapes = c_rt.shapes()
        self.k = self.info(shapes[0], self.rows_max).k if shapes else K
        self.live = {k: c_rt.live(*k) for k in keys}  # (layer, shape) -> live output columns
        self.panels = {k: c_rt.panels(*k) for k in keys}
        self.shift = {s: c_rt.shift(s) for s in shapes}
        self.layer_shift = (
            {k: c_rt.layer_shift(*k) for k in keys}
            if hasattr(c_rt, "layer_shift")
            else {k: self.shift[k[1]] for k in keys}
        )
        self.a = [tuple(c_rt.a_arena(b)) for b in range(self.banks)]  # (device address, bytes)
        self.c = [{s: tuple(c_rt.c_arena(b, s)) for s in shapes} for b in range(self.banks)]
        self.a_scale = [c_rt.a_scale(b) for b in range(self.banks)]
        self.b_scale = {k: c_rt.b_scale(*k) for k in keys}
        self.moe_groups = list(c_rt.moe_groups()) if hasattr(c_rt, "moe_groups") else []
        self.moe_shift = c_rt.moe_shift() if self.moe_groups else 0
        self.moe_pitch = {g: c_rt.moe_pitch(g) for g in self.moe_groups}
        self.moe_panels = {g: c_rt.moe_panels(g) for g in self.moe_groups}
        self.moe_experts = {g: c_rt.moe_experts(g) for g in self.moe_groups}
        self.moe_b_scale = {g: c_rt.moe_b_scale(g) for g in self.moe_groups}

    @classmethod
    def open(cls, rows_max: int, layers, pci: str, banks: int = 1, keepalive_ms: int = 0,
             k: int = K, moe_experts=None, moe_arenas: tuple[int, int] | None = None,
             moe_shift: int | None = None) -> NpuRuntime:
        """layers: iterable of (layer_index, shape, weight) streamed into the
        builder one weight at a time. `weight` is either a bf16 tensor
        [n_live, k] or a (codes, scales) pair of pre-quantized int8 (or
        excess-128 uint8) [n_live, k] codes and fp32 [n_live] per-channel
        scales (zero-loss W8A8 loading). `moe_experts`: optional iterable of
        (group_id, expert_idx, weight) for grouped-MoE single-context execution.
        `k` is the native GEMM input width (default 2560; e.g. 2048 for
        Qwen4-35B-A3B). keepalive_ms > 0 keeps the NPU out of runtime suspend
        while the runtime is open."""
        b = (torch.classes.strix.NpuBuilder(rows_max) if k == K
             else torch.classes.strix.NpuBuilder.with_k(rows_max, k))
        try:
            for idx, shape, w in layers:
                if isinstance(w, tuple):
                    codes, scales = w
                    if hasattr(b, "add_layer_i8"):
                        b.add_layer_i8(idx, shape, codes, scales)
                    else:
                        c = (codes.contiguous().bitwise_xor(0x80).view(torch.int8)
                             if codes.dtype == torch.uint8 else codes)
                        b.add_layer(idx, shape, (c.float() * scales.float().reshape(-1, 1)).to(torch.bfloat16))
                else:
                    b.add_layer(idx, shape, w)
            if moe_experts is not None:
                for gid, eidx, w in moe_experts:
                    if isinstance(w, tuple):
                        codes, scales = w
                        b.add_moe_expert_i8(gid, eidx, codes, scales)
                    else:
                        b.add_moe_expert(gid, eidx, w)
            if moe_arenas is not None:
                b.set_moe_arenas(int(moe_arenas[0]), int(moe_arenas[1]))
            if moe_shift is not None:
                b.set_moe_shift(int(moe_shift))
        except BaseException:
            b.free()
            raise
        return cls(b.open(pci, banks, keepalive_ms))

    def info(self, shape: int, rows: int) -> ProgramInfo:
        return ProgramInfo(*self.c_rt.info(shape, rows))

    def pitch(self, shape: int) -> int:
        return self.c_rt.pitch(shape)

    def shift_of(self, layer: int, shape: int) -> int:
        return self.layer_shift.get((layer, shape), self.shift[shape])

    def diag_active(self) -> bool:
        return bool(self.c_rt.diag_active()) if hasattr(self.c_rt, "diag_active") else False

    def kick(self, layer: int, shape: int, x: torch.Tensor, bank: int = 0, rows: int | None = None) -> int:
        return self.c_rt.kick(layer, shape, x, bank, rows)

    def kick_grouped(self, group_id: int, bank: int, x: torch.Tensor, slot_ids: torch.Tensor,
                     top_k: int, expert_meta_pack: torch.Tensor, group_map: torch.Tensor,
                     items_flat: list[int], a_scales: torch.Tensor) -> int:
        return self.c_rt.kick_grouped(
            group_id, bank, x, slot_ids, top_k, expert_meta_pack, group_map, items_flat, a_scales
        )

    def moe_result_act(self, seq: int, bank: int, a_scales: torch.Tensor, slot_ids: torch.Tensor,
                       expert_meta_epi: torch.Tensor, total_rows: int, cache2: torch.Tensor,
                       act_kind: int, wait: bool = True) -> None:
        self.c_rt.moe_result_act(
            seq, bank, a_scales, slot_ids, expert_meta_epi, total_rows, cache2, act_kind, wait
        )

    def wait(self, seq: int, bank: int = 0) -> None:
        self.c_rt.wait(seq, bank)

    def c16(self, seq: int, bank: int = 0) -> torch.Tensor:
        return self.c_rt.c16(seq, bank)

    def result_into(self, seq: int, dests, bank: int = 0, accumulate: bool = False, wait: bool = True) -> None:
        dests = list(dests)
        self.c_rt.result_into(seq, [d[0] for d in dests], [d[1] for d in dests], [d[2] for d in dests],
                              bank, accumulate, wait)

    def retire(self, seq: int, bank: int = 0) -> None:
        self.c_rt.retire(seq, bank)

    def busy_ms(self, seq: int, bank: int = 0) -> float:
        return self.c_rt.busy_ms(seq, bank)

    def take_stats(self) -> list[int]:
        return self.c_rt.take_stats()

    def set_keepalive(self, ms: int) -> bool:
        return self.c_rt.set_keepalive(int(ms))

    def counters(self) -> dict[str, int]:
        return self.c_rt.counters()

    def check(self) -> None:
        self.c_rt.check()

    def clear_error(self) -> None:
        self.c_rt.clear_error()

    def close(self) -> None:
        self.c_rt.close()


class Given(nn.Module):
    """Stand-in for a projection: returns the tensor set for this call."""

    def __init__(self):
        super().__init__()
        self.out: torch.Tensor | None = None

    def forward(self, x):  # noqa: ARG002
        out, self.out = self.out, None
        assert out is not None, "NPU stand-in called without a projection"
        return out, None


def close_quietly(*runtimes) -> None:
    """Closes runtimes that opened but are not used (a failed warm-up)."""
    for rt in runtimes:
        if rt is None:
            continue
        try:
            rt.close()
        except Exception:  # noqa: BLE001, S110 - the runtime is abandoned either way
            pass


def fused_epilogue() -> bool:
    """Whether the model hooks' NpuGroup / NpuRaon fold a bank's epilogues into
    one strix::npu_chain_epilogue_fused launch (NPU-7; bit for bit the unfused
    calls). STRIX_DISABLE=npu_epilogue_fused keeps the unfused ones; the
    classes keep them too where this build has no kernel for the device."""
    from strix_vllm import disabled

    return not disabled("npu_epilogue_fused")


def pci() -> str:
    """The PCI address of the GPU torch runs on (STRIX_NPU_PCI overrides it)."""
    env = os.environ.get("STRIX_NPU_PCI")
    if env:
        return env
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"


def _linear_kernel(mod):
    return getattr(getattr(mod, "quant_method", None), "kernel", None) or getattr(
        getattr(mod, "scheme", None), "kernel", None
    )


def _has_zero_points(mod, kernel=None) -> bool:
    if kernel is not None:
        zp_name = getattr(kernel, "w_zp_name", None)
        if zp_name and getattr(mod, zp_name, None) is not None:
            return True
    return (
        getattr(mod, "weight_zero_point", None) is not None
        or getattr(mod, "qzeros", None) is not None
    )


def _infer_group_size(k: int, n: int, w_s: torch.Tensor) -> int | None:
    if w_s.dtype not in (torch.bfloat16, torch.float16):
        return None
    if w_s.dim() == 1:
        return 0 if w_s.shape[0] == n else None
    if w_s.dim() != 2 or w_s.shape[0] != n or w_s.shape[1] <= 0:
        return None
    if w_s.shape[1] == 1:
        return 0
    if k % w_s.shape[1] != 0:
        return None
    gs = k // w_s.shape[1]
    return gs if gs in (32, 64, 128) else None


def w4_packed_params(mod) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """(w_q int8 [N, K//2], w_s bf16/fp16, group_size) for a symmetric
    compressed-tensors W4A16 module (ExLlama-shuffled uint4b8, no zero points),
    else None."""
    if mod is None:
        return None
    kernel = _linear_kernel(mod)
    if _has_zero_points(mod, kernel):
        return None
    candidates: list[tuple[str, str]] = []
    if kernel is not None and hasattr(kernel, "w_q_name") and hasattr(kernel, "w_s_name"):
        candidates.append((kernel.w_q_name, kernel.w_s_name))
    candidates.extend([("weight_packed", "weight_scale"), ("qweight", "scales")])
    seen: set[tuple[str, str]] = set()
    for qname, sname in candidates:
        if (qname, sname) in seen:
            continue
        seen.add((qname, sname))
        w_q = getattr(mod, qname, None)
        w_s = getattr(mod, sname, None)
        if w_q is None or w_s is None or w_q.dim() != 2 or w_q.dtype != torch.int8:
            continue
        n, k = int(w_q.shape[0]), int(w_q.shape[1]) * 2
        gs = _infer_group_size(k, n, w_s)
        if gs is not None:
            return w_q, w_s, gs
    return None


def dense_w8_dropped_params(mod) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """(w_q uint8 [N, K], w_s bf16/fp16, group_size) when `dense_w8` replaced
    `mod`'s bf16 weight with a 0-byte placeholder (`STRIX_DENSE_W8_DROP_BF16=1`),
    else None."""
    if mod is None or not getattr(mod, "_strix_w8_dropped", False):
        return None
    w8 = getattr(mod, "_strix_w8", None)
    if not isinstance(w8, tuple) or len(w8) < 3:
        return None
    w_q, w_s, group = w8[0], w8[1], int(w8[2])
    if (
        not isinstance(w_q, torch.Tensor)
        or not isinstance(w_s, torch.Tensor)
        or w_q.dim() != 2
        or w_q.dtype != torch.uint8
    ):
        return None
    n, k = int(w_q.shape[0]), int(w_q.shape[1])
    gs = _infer_group_size(k, n, w_s)
    if gs is None or gs != group:
        return None
    return w_q, w_s, gs


def w8_packed_params(mod) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """(w_q uint8 [N, K], w_s bf16/fp16, group_size) for a symmetric
    compressed-tensors W8A16 module (StrixW8A16LinearKernel excess-128 bytes
    stored in weight_packed/qweight, no zero points) or a `dense_w8` layer
    whose bf16 weight was dropped (`STRIX_DENSE_W8_DROP_BF16=1`), else None."""
    if mod is None:
        return None
    dropped_w8 = dense_w8_dropped_params(mod)
    if dropped_w8 is not None:
        return dropped_w8
    kernel = _linear_kernel(mod)
    if _has_zero_points(mod, kernel):
        return None
    candidates: list[tuple[str, str]] = []
    if kernel is not None and hasattr(kernel, "w_q_name") and hasattr(kernel, "w_s_name"):
        if kernel.w_q_name != "weight":
            candidates.append((kernel.w_q_name, kernel.w_s_name))
    candidates.extend([("weight_packed", "weight_scale"), ("qweight", "scales")])
    seen: set[tuple[str, str]] = set()
    for qname, sname in candidates:
        if (qname, sname) in seen:
            continue
        seen.add((qname, sname))
        w_q = getattr(mod, qname, None)
        w_s = getattr(mod, sname, None)
        if w_q is None or w_s is None or w_q.dim() != 2 or w_q.dtype != torch.uint8:
            continue
        n, k = int(w_q.shape[0]), int(w_q.shape[1])
        gs = _infer_group_size(k, n, w_s)
        if gs is not None:
            return w_q, w_s, gs
    return None


def dequant_w4_rows(w_q: torch.Tensor, w_s: torch.Tensor, group_size: int) -> torch.Tensor:
    """Dequantizes symmetric ExLlama-shuffled W4A16 int8 [N, K//2] + scales
    to contiguous bf16 [N, K] (uses HIP w4a16_dequant on CUDA)."""
    n, k = int(w_q.shape[0]), int(w_q.shape[1]) * 2
    if (
        w_q.is_cuda
        and group_size > 0
        and group_size % 16 == 0
        and k % group_size == 0
        and w_q.stride(1) == 1
        and w_q.stride(0) % 8 == 0
        and hasattr(torch.ops.strix, "w4a16_dequant")
    ):
        s_bf16 = w_s if (w_s.dtype == torch.bfloat16 and w_s.stride(1) == 1) else w_s.to(torch.bfloat16).contiguous()
        return torch.ops.strix.w4a16_dequant(w_q, s_bf16, group_size)
    packed_i32 = w_q.detach().contiguous().view(torch.int32)
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=w_q.device)
    nibbles = ((packed_i32.unsqueeze(-1) >> shifts) & 0xF).reshape(n, k).to(torch.float32) - 8.0
    if group_size == 0:
        return (nibbles * w_s.detach().to(torch.float32).reshape(n, 1)).to(torch.bfloat16).contiguous()
    g = k // group_size
    return (
        nibbles.view(n, g, group_size) * w_s.detach().to(torch.float32).reshape(n, g, 1)
    ).reshape(n, k).to(torch.bfloat16).contiguous()


def dequant_w8_rows(w_q: torch.Tensor, w_s: torch.Tensor, group_size: int) -> torch.Tensor:
    """Dequantizes symmetric excess-128 W8A16 uint8 [N, K] (possibly row-padded)
    + scales to contiguous bf16 [N, K] (uses HIP w8a16_dequant on CUDA)."""
    n, k = int(w_q.shape[0]), int(w_q.shape[1])
    if (
        w_q.is_cuda
        and w_q.stride(1) == 1
        and w_q.stride(0) % 16 == 0
        and w_q.data_ptr() % 16 == 0
        and k % 16 == 0
        and (group_size == 0 or (group_size % 16 == 0 and k % group_size == 0))
        and hasattr(torch.ops.strix, "w8a16_dequant")
    ):
        s_bf16 = w_s.detach()
        if s_bf16.dtype != torch.bfloat16:
            s_bf16 = s_bf16.to(torch.bfloat16)
        if group_size == 0:
            s_bf16 = s_bf16.reshape(n).contiguous()
        elif s_bf16.stride(1) != 1:
            s_bf16 = s_bf16.contiguous()
        return torch.ops.strix.w8a16_dequant(w_q, s_bf16, group_size)
    wf = w_q.detach().contiguous().to(torch.float32) - 128.0
    if group_size == 0:
        return (wf * w_s.detach().to(torch.float32).reshape(n, 1)).to(torch.bfloat16).contiguous()
    g = k // group_size
    return (
        wf.view(n, g, group_size) * w_s.detach().to(torch.float32).reshape(n, g, 1)
    ).reshape(n, k).to(torch.bfloat16).contiguous()


@torch.no_grad()
def w8_to_npu_i8(
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    group_size: int,
    *,
    hadamard: int = 0,
    chunk_rows: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert excess-128 uint8 W8A16 `(w_q [N, K], w_s, group_size)` into
    per-channel `(codes_i8 [N, K], scales_f32 [N])` for direct
    `NpuBuilder.add_layer_i8` loading without allocating a full `[N, K]` BF16
    or FP32 intermediate.

    Matches `csrc/npu/pack.cpp:quantize_row` (`scale = absmax / 127.0`,
    round-half-to-even, clamped to `[-127, 127]`). For per-channel weights
    (`group_size == 0`) with `hadamard == 0`, flips the excess-128 sign bit
    directly with zero dequantization."""
    n, k = int(w_q.shape[0]), int(w_q.shape[1])
    if n == 0:
        return (
            torch.empty((0, k), dtype=torch.int8, device=w_q.device),
            torch.empty((0,), dtype=torch.float32, device=w_q.device),
        )
    if group_size == 0 and hadamard == 0:
        codes = w_q.detach().contiguous().bitwise_xor(0x80).view(torch.int8)
        scales = w_s.detach().to(torch.float32).reshape(n).contiguous()
        return codes, scales
    codes_out = torch.empty((n, k), dtype=torch.int8, device=w_q.device)
    scales_out = torch.empty((n,), dtype=torch.float32, device=w_q.device)
    step = max(1, int(chunk_rows))
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        s_sub = w_s[r0:r1] if w_s.dim() == 2 else w_s.reshape(n)[r0:r1]
        w_bf16 = dequant_w8_rows(w_q[r0:r1], s_sub, group_size)
        if hadamard > 0:
            w_bf16 = rotate_bf16(w_bf16, hadamard)
        wf = w_bf16.float()
        amax = wf.abs().amax(dim=1)
        scale = amax / 127.0
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = torch.where(
            scale.unsqueeze(1) > 0,
            (wf / safe.unsqueeze(1)).round().clamp(-127, 127),
            0.0,
        )
        codes_out[r0:r1].copy_(q.to(torch.int8))
        scales_out[r0:r1].copy_(scale)
        del w_bf16, wf, amax, scale, safe, q
    return codes_out, scales_out


def fp8_params(mod) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(weight float8_e4m3fn [N, K], scale) for an FP8 linear module
    (block-wise, per-channel, or per-tensor, using `weight_scale_inv` or
    `weight_scale`), else None."""
    if mod is None:
        return None
    w = getattr(mod, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.dtype != torch.float8_e4m3fn:
        return None
    s = getattr(mod, "weight_scale_inv", None)
    if s is None:
        s = getattr(mod, "weight_scale", None)
    if not isinstance(s, torch.Tensor) or not s.is_floating_point():
        return None
    n, k = int(w.shape[0]), int(w.shape[1])
    if s.numel() == 1:
        return w, s
    if s.dim() == 1 and int(s.shape[0]) == n:
        return w, s
    if s.dim() == 2:
        if tuple(s.shape) == (n, 1):
            return w, s
        if (
            s.shape[0] > 0
            and s.shape[1] > 0
            and n % int(s.shape[0]) == 0
            and k % int(s.shape[1]) == 0
        ):
            return w, s
    return None


def dequant_fp8_rows(
    w: torch.Tensor,
    scale: torch.Tensor,
    start: int = 0,
    end: int | None = None,
) -> torch.Tensor:
    """Dequantizes `[start:end, :]` of a block-wise (e.g. 128x128),
    per-channel (`(N,)` / `(N, 1)`), or per-tensor (scalar) FP8 weight to
    contiguous BF16 without materializing the full matrix.

    Uses the fused HIP `torch.ops.strix.fp8_dequant` kernel on CUDA when the
    sliced view and scale layout satisfy its alignment constraints (zero FP32
    intermediates), falling back to sliced PyTorch math on CPU or unaligned
    shapes."""
    if w.dim() != 2:
        raise ValueError(f"expected 2D FP8 weight, got shape {tuple(w.shape)}")
    n, k = int(w.shape[0]), int(w.shape[1])
    s0, s1, _ = slice(start, end).indices(n)
    rows = s1 - s0
    if rows == 0:
        return torch.empty((0, k), dtype=torch.bfloat16, device=w.device)
    s = scale.detach()
    w_sl = w[s0:s1].detach()
    has_hip_dq = (
        w_sl.is_cuda
        and w_sl.dtype == torch.float8_e4m3fn
        and w_sl.stride(1) == 1
        and w_sl.stride(0) % 16 == 0
        and hasattr(torch.ops.strix, "fp8_dequant")
    )
    if s.numel() == 1:
        if has_hip_dq and k % 16 == 0:
            s_vec = s.to(torch.float32).reshape(1).expand(rows).contiguous()
            return torch.ops.strix.fp8_dequant(w_sl, s_vec)
        return (
            w_sl.to(torch.float32) * s.to(torch.float32).reshape(())
        ).to(torch.bfloat16).contiguous()
    if (s.dim() == 1 and int(s.shape[0]) == n) or (
        s.dim() == 2 and tuple(s.shape) == (n, 1)
    ):
        s_sl = s.reshape(n)[s0:s1]
        if has_hip_dq and k % 16 == 0:
            s_f32 = (
                s_sl
                if (s_sl.dtype == torch.float32 and s_sl.is_contiguous())
                else s_sl.to(torch.float32).contiguous()
            )
            return torch.ops.strix.fp8_dequant(w_sl, s_f32)
        return (
            w_sl.to(torch.float32) * s_sl.to(torch.float32).unsqueeze(1)
        ).to(torch.bfloat16).contiguous()
    if s.dim() == 2:
        nb, kb = int(s.shape[0]), int(s.shape[1])
        if nb <= 0 or kb <= 0 or k % kb != 0:
            raise ValueError(
                f"unsupported FP8 block scale shape {tuple(s.shape)} for weight {(n, k)}"
            )
        bw = k // kb
        if nb == (n + 127) // 128 and bw == 128:
            bh = 128
        elif n % nb == 0:
            bh = n // nb
        else:
            raise ValueError(
                f"unsupported FP8 block scale shape {tuple(s.shape)} for weight {(n, k)}"
            )
        if has_hip_dq and bh == 128 and bw == 128 and k % 128 == 0:
            r0_al = (s0 // 128) * 128
            b0 = r0_al // 128
            b1 = (s1 + 127) // 128
            w_al = w[r0_al:s1].detach()
            s_al = s[b0:b1]
            s_f32 = (
                s_al
                if (s_al.dtype == torch.float32 and s_al.stride(1) == 1)
                else s_al.to(torch.float32).contiguous()
            )
            dq = torch.ops.strix.fp8_dequant(w_al, s_f32)
            if r0_al == s0:
                return dq
            return dq[s0 - r0_al :].contiguous()
        if s0 % bh == 0 and rows % bh == 0:
            b0, b1 = s0 // bh, s1 // bh
            w_sub = w_sl.to(torch.float32).reshape(b1 - b0, bh, kb, bw)
            s_sub = s[b0:b1].to(torch.float32)[:, None, :, None]
            return (w_sub * s_sub).reshape(rows, k).to(torch.bfloat16).contiguous()
        b0 = s0 // bh
        b1 = (s1 + bh - 1) // bh
        lo, hi = b0 * bh, min(b1 * bh, n)
        if hi == b1 * bh:
            w_sub = w[lo:hi].detach().to(torch.float32).reshape(b1 - b0, bh, kb, bw)
            s_sub = s[b0:b1].to(torch.float32)[:, None, :, None]
            return (
                (w_sub * s_sub).reshape(hi - lo, k)[s0 - lo : s1 - lo]
                .to(torch.bfloat16)
                .contiguous()
            )
        s_rows = s[b0:b1].to(torch.float32).repeat_interleave(bh, dim=0)[
            s0 - lo : s1 - lo
        ]
        w_sub = w_sl.to(torch.float32).reshape(rows, kb, bw)
        return (w_sub * s_rows.unsqueeze(-1)).reshape(rows, k).to(torch.bfloat16).contiguous()
    raise ValueError(
        f"unsupported FP8 scale shape {tuple(s.shape)} for weight {(n, k)}"
    )


def linear_spec(mod) -> tuple[int, int, str] | None:
    """(n_out, k_in, kind) for a linear module without materializing BF16.

    Supports `"bf16"`, `"fp8"`, `"w8a8"`, `"fq4"`, `"ct_w8g<gs>"`,
    `"ct_w4g<gs>"`, and dense overlays (`"lut16"`, `"w5"`, `"w8g32"`,
    `"w8g128"`). Returns None if unsupported.
    """
    if mod is None:
        return None
    if getattr(mod, "_strix_fq4_hip", False):
        wp = getattr(mod, "weight_packed", None)
        if isinstance(wp, torch.Tensor) and wp.dim() == 2:
            return int(wp.shape[0]), int(wp.shape[1]) * 2, "fq4"
        return None
    overlay_kind = getattr(mod, "_strix_overlay_kind", None)
    if overlay_kind is not None:
        w = getattr(mod, "weight", None)
        s = getattr(mod, "weight_scale", None)
        if (
            not isinstance(w, torch.Tensor)
            or w.dim() != 2
            or w.dtype != torch.uint8
            or not isinstance(s, torch.Tensor)
            or s.dim() != 2
            or s.dtype != torch.bfloat16
        ):
            return None
        n_out = int(w.shape[0])
        if overlay_kind == "lut16g32":
            k_in = int(w.shape[1]) * 2
            if k_in % 32 == 0 and tuple(s.shape) == (n_out, k_in // 32):
                return n_out, k_in, "lut16"
        elif overlay_kind == "w5g32":
            w_cols = int(w.shape[1])
            if w_cols % 5 == 0:
                k_in = (w_cols // 5) * 8
                if k_in % 32 == 0 and tuple(s.shape) == (n_out, k_in // 32):
                    return n_out, k_in, "w5"
        elif overlay_kind in ("w8g32", "w8g128"):
            k_in = int(w.shape[1])
            g = 128 if overlay_kind == "w8g128" else 32
            if k_in % g == 0 and tuple(s.shape) == (n_out, k_in // g):
                return n_out, k_in, overlay_kind
        return None
    p8 = w8_packed_params(mod)
    if p8 is not None:
        return int(p8[0].shape[0]), int(p8[0].shape[1]), f"ct_w8g{p8[2]}"
    p4 = w4_packed_params(mod)
    if p4 is not None:
        return int(p4[0].shape[0]), int(p4[0].shape[1]) * 2, f"ct_w4g{p4[2]}"
    fp8 = fp8_params(mod)
    if fp8 is not None:
        return int(fp8[0].shape[0]), int(fp8[0].shape[1]), "fp8"
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.dim() == 2:
        n_out, k_in = int(w.shape[0]), int(w.shape[1])
        if n_out == 0 or k_in == 0:
            return None
        if w.dtype == torch.bfloat16:
            return n_out, k_in, "bf16"
        if w.dtype in (torch.int8, torch.uint8):
            s = getattr(mod, "weight_scale", None)
            if (
                isinstance(s, torch.Tensor)
                and s.is_floating_point()
                and not _has_zero_points(mod, _linear_kernel(mod))
                and (
                    (s.dim() == 1 and int(s.shape[0]) == n_out)
                    or (s.dim() == 2 and tuple(s.shape) == (n_out, 1))
                )
            ):
                return n_out, k_in, "w8a8"
    return None


def extract_bf16_rows(
    mod,
    kind: str,
    start: int = 0,
    end: int | None = None,
) -> torch.Tensor:
    """Extracts contiguous BF16 rows `[start:end, :]` for any linear `kind`
    returned by `linear_spec`."""
    if kind == "bf16":
        w = mod.weight
        s0, s1, _ = slice(start, end).indices(int(w.shape[0]))
        return w[s0:s1].detach().contiguous()
    if kind == "fp8":
        p = fp8_params(mod)
        if p is None:
            raise ValueError("module does not have FP8 parameters")
        return dequant_fp8_rows(p[0], p[1], start, end)
    if kind == "w8a8":
        w = mod.weight
        s = mod.weight_scale
        n, k = int(w.shape[0]), int(w.shape[1])
        s0, s1, _ = slice(start, end).indices(n)
        if s0 == s1:
            return torch.empty((0, k), dtype=torch.bfloat16, device=w.device)
        w_sub = w[s0:s1].detach()
        s_vec = s.detach().reshape(n)[s0:s1]
        if w_sub.dtype == torch.uint8:
            return dequant_w8_rows(w_sub, s_vec, 0)
        return (
            w_sub.to(torch.float32) * s_vec.to(torch.float32).unsqueeze(1)
        ).to(torch.bfloat16).contiguous()
    if kind.startswith("ct_w4g"):
        p4 = w4_packed_params(mod)
        if p4 is None:
            raise ValueError("module does not have W4A16 packed parameters")
        w_q, w_s, gs = p4
        s0, s1, _ = slice(start, end).indices(int(w_q.shape[0]))
        if s0 == s1:
            return torch.empty(
                (0, int(w_q.shape[1]) * 2), dtype=torch.bfloat16, device=w_q.device
            )
        return dequant_w4_rows(w_q[s0:s1], w_s[s0:s1], gs)
    if kind.startswith("ct_w8g"):
        p8 = w8_packed_params(mod)
        if p8 is None:
            raise ValueError("module does not have W8A16 packed parameters")
        w_q, w_s, gs = p8
        s0, s1, _ = slice(start, end).indices(int(w_q.shape[0]))
        if s0 == s1:
            return torch.empty(
                (0, int(w_q.shape[1])), dtype=torch.bfloat16, device=w_q.device
            )
        return dequant_w8_rows(w_q[s0:s1], w_s[s0:s1], gs)
    if kind == "fq4":
        w = mod.weight_packed
        s = mod._strix_so_row
        s0, s1, _ = slice(start, end).indices(int(w.shape[0]))
        if s0 == s1:
            return torch.empty(
                (0, int(w.shape[1]) * 2), dtype=torch.bfloat16, device=w.device
            )
        return torch.ops.strix.fq4_dequant(
            w[s0:s1].detach().contiguous(), s[s0:s1].detach().contiguous()
        )
    if kind == "lut16":
        w = mod.weight
        s = mod.weight_scale
        s0, s1, _ = slice(start, end).indices(int(w.shape[0]))
        if s0 == s1:
            return torch.empty(
                (0, int(w.shape[1]) * 2), dtype=torch.bfloat16, device=w.device
            )
        return torch.ops.strix.lut16_dequant(
            w[s0:s1].detach().contiguous(), s[s0:s1].detach().contiguous()
        )
    if kind == "w5":
        w = mod.weight
        s = mod.weight_scale
        s0, s1, _ = slice(start, end).indices(int(w.shape[0]))
        if s0 == s1:
            return torch.empty(
                (0, (int(w.shape[1]) // 5) * 8), dtype=torch.bfloat16, device=w.device
            )
        return torch.ops.strix.w5_dequant(
            w[s0:s1].detach().contiguous(), s[s0:s1].detach().contiguous()
        )
    if kind in ("w8g32", "w8g128"):
        w = mod.weight
        s = mod.weight_scale
        s0, s1, _ = slice(start, end).indices(int(w.shape[0]))
        if s0 == s1:
            return torch.empty(
                (0, int(w.shape[1])), dtype=torch.bfloat16, device=w.device
            )
        g = 128 if kind == "w8g128" else 32
        return dequant_w8_rows(w[s0:s1], s[s0:s1], g)
    raise ValueError(f"unsupported linear kind {kind!r}")


def chunked_mm(
    x: torch.Tensor,
    w_bf16: torch.Tensor,
    out: torch.Tensor,
    k_chunk: int = 6656,
) -> None:
    """Computes `x @ w_bf16.T` into `out` in `K`-slices of `k_chunk` using
    `torch.mm` + `torch.addmm` (or a single `torch.mm` when `K <= k_chunk`),
    so hipBLASLt yields between chunks and does not starve high-priority
    `side_stream` NPU kernels."""
    if k_chunk <= 0:
        raise ValueError(f"k_chunk must be positive, got {k_chunk}")
    k = int(x.shape[1])
    if k <= k_chunk:
        torch.mm(x, w_bf16.t(), out=out)
        return
    torch.mm(x[:, :k_chunk], w_bf16[:, :k_chunk].t(), out=out)
    for lo in range(k_chunk, k, k_chunk):
        hi = min(lo + k_chunk, k)
        torch.addmm(out, x[:, lo:hi], w_bf16[:, lo:hi].t(), out=out)


def parse_hadamard_mode(
    env_var: str, raw: str | None = None, *, default: int = 0
) -> int:
    """Parse an NPU Hadamard rotation env var (`0`=off, `1`=hadamard128, `2`=rht2_bf16)."""
    use = raw if raw is not None else os.environ.get(env_var, "")
    use = use.strip()
    if not use:
        return default
    try:
        val = int(use)
    except ValueError as exc:
        raise ValueError(
            f"{env_var}: expected 0, 1, or 2; got {use!r}"
        ) from exc
    if val not in (0, 1, 2):
        raise ValueError(f"{env_var}: expected 0, 1, or 2; got {val!r}")
    return val


def resolve_hadamard(mode: int, k: int) -> int:
    """Clamp requested Hadamard mode (0/1/2) to what the loaded ops and K width support."""
    if mode <= 0 or k <= 0 or (k % 128) != 0:
        return 0
    if mode >= 2 and 128 <= k <= 8192 and hasattr(torch.ops.strix, "rht2_bf16"):
        return 2
    if hasattr(torch.ops.strix, "hadamard128"):
        return 1
    return 0


_H128_CPU_F32: torch.Tensor | None = None


def _get_h128_cpu() -> torch.Tensor:
    global _H128_CPU_F32
    if _H128_CPU_F32 is None:
        h = torch.tensor([[1.0]], dtype=torch.float32)
        for _ in range(7):
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        _H128_CPU_F32 = (h * (1.0 / (128.0 ** 0.5))).contiguous()
    return _H128_CPU_F32


def _rotate_bf16_cpu(x: torch.Tensor, mode: int, out: torch.Tensor | None) -> torch.Tensor:
    """Exact CPU reference for `hadamard128` (`mode=1`) / `rht2_bf16` (`mode=2`)."""
    h = _get_h128_cpu()
    rows, d = int(x.shape[0]), int(x.shape[1])
    xf = x.float()
    if mode == 1:
        y = (xf.reshape(-1, 128) @ h).reshape(rows, d).to(x.dtype)
    else:
        # Match csrc/norm/rht2_bf16.hip: Q = diag(s1) @ H128 @ P(D/128, 128) @ diag(s2) @ H128
        def _signs(length: int, seed: int) -> torch.Tensor:
            vals = []
            for idx in range(length):
                v = (idx ^ seed) & 0xFFFFFFFF
                v ^= v >> 16
                v = (v * 0x85EBCA6B) & 0xFFFFFFFF
                v ^= v >> 13
                v = (v * 0xC2B2AE35) & 0xFFFFFFFF
                v ^= v >> 16
                vals.append(-1.0 if (v & 1) else 1.0)
            return torch.tensor(vals, dtype=torch.float32)

        b = d // 128
        s1 = _signs(d, 0x9E3779B9)
        s2 = _signs(d, 0x7F4A7C15)
        p1 = ((xf * s1).reshape(rows, b, 128) @ h).transpose(1, 2).reshape(rows, d)
        y = (((p1 * s2).reshape(rows, b, 128) @ h).reshape(rows, d)).to(x.dtype)
    if out is not None:
        buf = out[:rows]
        buf.copy_(y)
        return buf
    return y.contiguous()


def rotate_bf16(
    x: torch.Tensor, mode: int, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Apply orthogonal Walsh-Hadamard rotation (`1`=hadamard128, `2`=rht2_bf16) along K.

    When `out` is supplied (reusable `[>=rows, K]` contiguous 8-byte-aligned
    BF16 scratch on the same device), non-contiguous inputs copy straight into
    `out[:rows]` and rotate in-place (both `hadamard128` and `rht2_bf16` are
    in-place safe), avoiding per-kick allocations."""
    if mode <= 0:
        return x
    rows = int(x.shape[0])
    use_out = (
        out is not None
        and out.device == x.device
        and out.dtype == x.dtype
        and out.dim() == 2
        and out.shape[0] >= rows
        and out.shape[1] == x.shape[1]
        and out.is_contiguous()
        and (out.data_ptr() & 7) == 0
    )
    if not x.is_cuda:
        return _rotate_bf16_cpu(x, mode, out if use_out else None)
    if not x.is_contiguous() or (x.data_ptr() & 7) != 0:
        if use_out:
            buf = out[:rows]
            buf.copy_(x)
            xc = buf
        else:
            xc = x.contiguous()
            if (xc.data_ptr() & 7) != 0:
                xc = xc.clone()
            buf = xc
    else:
        xc = x
        buf = out[:rows] if use_out else torch.empty_like(xc)
    if mode >= 2:
        torch.ops.strix.rht2_bf16(xc, buf)
    else:
        torch.ops.strix.hadamard128(xc, buf)
    return buf


def rotate_weight(
    w: torch.Tensor | tuple[torch.Tensor, torch.Tensor], mode: int
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Rotate a BF16 weight or dequantize+rotate an `(i8_codes, f32_scales)` pair."""
    if mode <= 0:
        return w
    if isinstance(w, tuple):
        codes, scales = w
        if codes.dtype == torch.uint8:
            w_bf16 = dequant_w8_rows(codes, scales, 0)
        else:
            w_bf16 = (
                codes.to(torch.float32) * scales.to(torch.float32).unsqueeze(1)
            ).to(torch.bfloat16)
        return rotate_bf16(w_bf16, mode)
    return rotate_bf16(w, mode)
