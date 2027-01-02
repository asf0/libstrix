# SPDX-License-Identifier: GPL-3.0-only
"""Inkling-2 (`Inkling2LoopForConditionalGeneration`,
`Inkling2ForConditionalGeneration`) prefill on the XDNA2 NPU.

Auto-enabled when ``/dev/accel/accel0`` is usable and ``GPU_UTIL <= 0.82`` (or
forced with ``STRIX_ENABLE=npu``); ``STRIX_DISABLE=npu`` or ``STRIX_DISABLE=all``
always wins. Prefill steps with ``rows >= STRIX_NPU_MIN_TOKENS`` (default
1,024) outside CUDA-graph capture and startup profiling run through the NPU
attention projection hooks while ``Inkling2LoopModel.forward`` /
``Inkling2Model.forward`` continue owning the entire layer loop, loop-pass
restarts, AttnRes stack, short-conv states, and DFlash2
``aux_hidden_state_layers``. Decode and verify steps (``M <= 64``) and CUDA
graphs hit a single ``_State.step is None`` bypass (0% decode overhead).

Inkling-2-Mini's hidden width ``K = 2,304`` (18 * 128) and attention output
input width ``K_o = 3,072`` (24 * 128) are BOTH native widths of the embedded
Multi-``K`` AIE2P chain-GEMM ELFs (``512..3200`` in steps of 128, zero padding,
zero new ELFs). Every target shares ONE ``GDN_IN`` runtime (``pitch = 16,800``,
``k = 2,304``, ``banks = 3``) and ONE exact zero-pad row count ``s == prog``
per step (zero hardware context switches across ``K = 2,304`` and ``K = 3,072``):

  * ``qkvr`` (20 local layers on pass 0, ``attn.qkvr``, ``8,600 x 2,304``,
    8 panels): row-split with the NPU computing the trailing ``split_s`` rows
    on high-priority ``side_stream(priority=-1)`` while the GPU computes the
    leading ``n - split_s`` rows in one hipBLASLt ``torch.mm``.
  * ``qkv_sep`` (4 full layers + 10 looped core local layers on passes 1..2,
    28 visits/step, separate ``(x_q, x_k, x_v)`` inputs): for large prefills
    (``n >= STRIX_NPU_INKLING2_SEP_KV_MIN_TOKENS``, default 4,096) kicks
    3 equal zero-pad chains ``(q_side [6p], k [1p], v [1p])`` into the 3 banks
    up front on ``side_stream(priority=-1)`` (zero bank reuse, zero padding);
    for smaller prefills (``n < 4,096``) offloads ``q_side`` alone (1 chain)
    hidden behind GPU ``q_side[:n - split_s]`` + full GPU ``k`` and ``v``.
  * ``wo_ud`` (all 24 layers, 48 visits/step, ``attn.wo_ud``, ``2,304 x 3,072``,
    2 panels, native ``K = 3,072``): row-split on the same runtime for steps
    with ``n >= STRIX_NPU_INKLING2_WO_MIN_TOKENS`` (default 3,072).

Supports ``bf16``, ``fp8``, ``ct_w8g*``, and ``ct_w4g*`` linear weights via
``npu.linear_spec`` / ``npu.extract_bf16_rows``. Optional Walsh-Hadamard
rotation (``STRIX_NPU_INKLING2_HADAMARD``: ``0`` = off [default; Inkling-2
activations have RMS <= 37.3 and 0 C16 saturations without rotation], ``1`` =
``hadamard128``, ``2`` = ``rht2_bf16``).

Environment variables:
  * ``STRIX_NPU_INKLING2``: comma-separated targets (default
    ``qkvr,qkv_sep,wo_ud``; valid: ``qkvr``, ``qkv_sep``, ``wo_ud``).
  * ``STRIX_NPU_INKLING2_HADAMARD``: ``0`` = off (default), ``1`` =
    ``hadamard128``, ``2`` = ``rht2_bf16``.
  * ``STRIX_NPU_INKLING2_MIN_TOKENS`` / ``STRIX_NPU_MIN_TOKENS`` (default 1024).
  * ``STRIX_NPU_INKLING2_WO_MIN_TOKENS`` (default 3072).
  * ``STRIX_NPU_INKLING2_SEP_KV_MIN_TOKENS`` (default 4096).
  * ``STRIX_NPU_SIZES`` (default ``512,1536,2432,2944,3200``).
  * ``STRIX_NPU_SPLIT_RATIO`` (default 1.15), ``STRIX_NPU_SPLIT_LAT`` (default
    1150.0).
  * ``STRIX_NPU_STATS``: append per-step JSONL telemetry.
  * ``STRIX_NPU_DIAG``: inspect C16 saturation counts and activation code RMS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import math
import os
import time
from typing import ClassVar

import torch

from strix_vllm import disabled, npu

_MIN_TOKENS = int(
    os.environ.get("STRIX_NPU_INKLING2_MIN_TOKENS")
    or os.environ.get("STRIX_NPU_MIN_TOKENS")
    or "1024"
)
_WO_MIN_TOKENS = int(os.environ.get("STRIX_NPU_INKLING2_WO_MIN_TOKENS") or "3072")
_SEP_KV_MIN_TOKENS = int(os.environ.get("STRIX_NPU_INKLING2_SEP_KV_MIN_TOKENS") or "4096")
_DEFAULT_SIZES = "512,1536,2432,2944,3200"
_BANKS = 3
_RATIO = float(os.environ.get("STRIX_NPU_SPLIT_RATIO") or "1.15")
_LAT = float(os.environ.get("STRIX_NPU_SPLIT_LAT") or "1150.0")
_EPI_OVERHEAD = 0.06
_STATS = os.environ.get("STRIX_NPU_STATS") or ""
_WAKE_MS = float(os.environ.get("STRIX_NPU_WAKE_MS") or "140")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")

_DEFAULT_TARGETS = "qkvr,qkv_sep,wo_ud"
_VALID_TARGETS = frozenset(("qkvr", "qkv_sep", "wo_ud"))

# Disjoint layer-id spaces inside the single Multi-K GDN_IN runtime:
_QKVR_ID = 0       # 0..999:    merged local pass-0 qkvr (8600 x 2304, 8p)
_QSIDE_ID = 1000   # 1000..1999: separate q_side (6552 x 2304, 6p)
_K_ID = 2000       # 2000..2999: separate k_proj (1024 x 2304, 1p)
_V_ID = 3000       # 3000..3999: separate v_proj (1024 x 2304, 1p)
_WO_ID = 4000      # 4000..4999: wo_ud (2304 x 3072, 2p, native K=3072)

# NPU busy-time model calibrated to Inkling-2-Mini hardware (normalized to 8p @ K=2304).
_BUSY_FIXED = 0.944
_BUSY_ROW = 0.978e-3
_PANELS_REF = 8
_K_REF = 2304.0
_VISIT_MS_PER_ROW = 0.0075


@dataclass(frozen=True)
class QkvrPlan:
    """Merged pass-0 local ``attn.qkvr`` projection (``[v_end, K]``)."""

    layer_idx: int
    lid: int
    mod: object
    n_out: int
    k_in: int
    kind: str
    split_sizes: tuple[int, ...]


@dataclass(frozen=True)
class SepQkvPlan:
    """Separate ``(x_q, x_k, x_v)`` projections carved from ``attn.qkvr``."""

    layer_idx: int
    q_lid: int
    k_lid: int
    v_lid: int
    mod: object
    kind: str
    q_side: int
    q_side_pad: int
    k_end: int
    v_end: int
    k_in: int
    q_side_splits: tuple[int, ...]

    @property
    def k_size(self) -> int:
        return self.k_end - self.q_side

    @property
    def v_size(self) -> int:
        return self.v_end - self.k_end


@dataclass(frozen=True)
class WoPlan:
    """Attention output projection ``attn.wo_ud`` (native ``K_o = 3072``)."""

    layer_idx: int
    lid: int
    mod: object
    n_out: int
    k_in: int
    kind: str


@dataclass(frozen=True)
class LayerPlan:
    """Complete per-layer NPU projection plan for an Inkling2 model instance."""

    k: int
    qkvr: tuple[QkvrPlan, ...]
    qkv_sep: tuple[SepQkvPlan, ...]
    wo_ud: tuple[WoPlan, ...]

    @property
    def empty(self) -> bool:
        return not (self.qkvr or self.qkv_sep or self.wo_ud)

    @property
    def unique_ks(self) -> tuple[int, ...]:
        ks = {e.k_in for e in self.qkvr}
        ks.update(e.k_in for e in self.qkv_sep)
        ks.update(e.k_in for e in self.wo_ud)
        return tuple(sorted(ks))


@dataclass
class _StepCtx:
    n: int
    prog: int
    split_s: int
    wo_split_s: int
    first_visit: int
    stats_sites: list | None = None
    visit_idx: int = 0
    is_cuda: bool = True
    t0: float = field(default_factory=time.perf_counter)


def targets(raw: str | None = None) -> frozenset[str]:
    """Parse ``STRIX_NPU_INKLING2`` (default ``qkvr,qkv_sep,wo_ud``)."""
    use = raw if raw is not None else os.environ.get("STRIX_NPU_INKLING2", "")
    if not use.strip():
        use = _DEFAULT_TARGETS
    names = {part.strip() for part in use.split(",") if part.strip()}
    bad = sorted(names - _VALID_TARGETS)
    if bad:
        raise ValueError(
            f"STRIX_NPU_INKLING2: unknown {bad}; use qkvr, qkv_sep, wo_ud"
        )
    return frozenset(names)


def hadamard_mode(raw: str | None = None) -> int:
    """Parse ``STRIX_NPU_INKLING2_HADAMARD`` (default ``0`` = off;
    ``1`` = ``hadamard128``; ``2`` = ``rht2_bf16``)."""
    return npu.parse_hadamard_mode("STRIX_NPU_INKLING2_HADAMARD", raw, default=0)


def enabled() -> bool:
    """Auto-enabled where the NPU is usable (``npu.unavailable() is None``) or
    forced with ``STRIX_ENABLE=npu``; ``STRIX_DISABLE=npu`` (or ``all``) always
    wins. ``_open()`` additionally enforces ``GPU_UTIL <= 0.82`` via
    ``npu.util_blocks()``."""
    return not disabled("npu") and (npu.forced() or npu.unavailable() is None)


def _cold_after() -> float:
    dev = "/sys/class/accel/accel0/device/power/"
    try:
        with open(dev + "control") as f:
            if f.read().strip() == "on":
                return float("inf")
        with open(dev + "autosuspend_delay_ms") as f:
            ms = int(f.read().strip())
        return max(0.0, ms / 1000.0 - 0.5)
    except OSError:
        return 4.5


_COLD_AFTER = _cold_after()


def _logger() -> logging.Logger:
    return logging.getLogger(f"vllm.{__name__}")


def _resolve_sizes() -> tuple[int, ...]:
    sizes = tuple(sorted(set(npu.sizes(_DEFAULT_SIZES))))
    if not sizes or sizes[-1] < npu.ROW_GRANULARITY:
        raise ValueError(f"invalid STRIX_NPU_SIZES: {sizes}")
    return sizes


def _supported_kind(kind: str) -> bool:
    return (
        kind == "bf16"
        or kind == "fp8"
        or kind == "w8a8"
        or kind.startswith("ct_w8g")
        or kind.startswith("ct_w4g")
    )


def _eligible_linear(
    mod,
    *,
    expected_k: int | None = None,
    max_n: int,
) -> tuple[int, int, str] | None:
    if (
        mod is None
        or getattr(mod, "bias", None) is not None
        or getattr(mod, "tp_size", 1) != 1
    ):
        return None
    spec = npu.linear_spec(mod)
    if spec is None:
        return None
    n_out, k_in, kind = spec
    if not _supported_kind(kind):
        return None
    if n_out <= 0 or n_out > max_n:
        return None
    if expected_k is not None:
        if k_in != expected_k:
            return None
    elif not npu.valid_k(k_in):
        return None
    return n_out, k_in, kind


def plan_layers(
    model,
    want: frozenset[str] | None = None,
    pitch: int | None = None,
) -> LayerPlan | None:
    """Inspect ``model.layers`` and plan all eligible Inkling-2 attention
    projections for the single Multi-``K`` ``GDN_IN`` runtime without
    materializing weights or touching CUDA."""
    config = getattr(model, "config", None)
    k = int(getattr(config, "hidden_size", 0) or 0)
    if not npu.valid_k(k):
        return None
    layers = getattr(model, "layers", None)
    if layers is None:
        return None

    use = targets() if want is None else want
    max_n = int(npu.pitch(npu.GDN_IN)) if pitch is None else int(pitch)
    loop_core = getattr(model, "loop_core", None)
    local_ids = set(getattr(config, "local_layer_ids", ()) or ())

    qkvrs: list[QkvrPlan] = []
    sep_qkvs: list[SepQkvPlan] = []
    wos: list[WoPlan] = []

    for idx, layer in enumerate(layers):
        attn = getattr(layer, "attn", None)
        if attn is None:
            continue
        is_local = bool(
            getattr(layer, "is_local", getattr(attn, "is_local", idx in local_ids))
        )
        in_loop_core = loop_core is not None and idx in loop_core

        qkvr_mod = getattr(attn, "qkvr", None)
        split_sizes_raw = getattr(attn, "split_sizes", None)
        q_side_splits_raw = getattr(attn, "q_side_splits", None)
        if (
            qkvr_mod is not None
            and split_sizes_raw is not None
            and q_side_splits_raw is not None
            and len(split_sizes_raw) >= 6
            and len(q_side_splits_raw) >= 4
        ):
            spec = _eligible_linear(qkvr_mod, expected_k=k, max_n=max_n)
            if spec is not None:
                n_out, k_in, kind = spec
                split_sizes = tuple(int(x) for x in split_sizes_raw[:6])
                q_side_splits = tuple(int(x) for x in q_side_splits_raw)
                q_side = sum(split_sizes[:4])
                q_side_pad = sum(q_side_splits)
                k_size = split_sizes[4]
                v_size = split_sizes[5]
                k_end = q_side + k_size
                v_end = k_end + v_size
                if (
                    0 < q_side <= q_side_pad <= n_out
                    and 0 < k_size
                    and 0 < v_size
                    and v_end <= n_out
                    and v_end % 8 == 0
                    and q_side_pad % 8 == 0
                    and k_size % 8 == 0
                    and v_size % 8 == 0
                ):
                    if "qkvr" in use and is_local:
                        qkvrs.append(
                            QkvrPlan(
                                layer_idx=idx,
                                lid=_QKVR_ID + idx,
                                mod=qkvr_mod,
                                n_out=v_end,
                                k_in=k_in,
                                kind=kind,
                                split_sizes=split_sizes,
                            )
                        )
                    if "qkv_sep" in use and (not is_local or in_loop_core):
                        sep_qkvs.append(
                            SepQkvPlan(
                                layer_idx=idx,
                                q_lid=_QSIDE_ID + idx,
                                k_lid=_K_ID + idx,
                                v_lid=_V_ID + idx,
                                mod=qkvr_mod,
                                kind=kind,
                                q_side=q_side,
                                q_side_pad=q_side_pad,
                                k_end=k_end,
                                v_end=v_end,
                                k_in=k_in,
                                q_side_splits=q_side_splits,
                            )
                        )

        if "wo_ud" in use:
            wo_mod = getattr(attn, "wo_ud", None)
            wo_spec = _eligible_linear(wo_mod, max_n=max_n)
            if wo_spec is not None and wo_spec[0] % 8 == 0:
                wo_n, wo_k, wo_kind = wo_spec
                wos.append(
                    WoPlan(
                        layer_idx=idx,
                        lid=_WO_ID + idx,
                        mod=wo_mod,
                        n_out=wo_n,
                        k_in=wo_k,
                        kind=wo_kind,
                    )
                )

    return LayerPlan(
        k=k,
        qkvr=tuple(qkvrs),
        qkv_sep=tuple(sep_qkvs),
        wo_ud=tuple(wos),
    )


def estimate_pinned_bytes(
    plan: LayerPlan,
    rows_max: int,
    *,
    banks: int = _BANKS,
    pitch: int = 16800,
    panel_n: int = 1200,
) -> dict[str, int]:
    """Estimate NPU pinned host RAM (weight SHMEM panels + A/C arenas) in bytes."""
    w_bytes = 0
    for e in plan.qkvr:
        panels = (e.n_out + panel_n - 1) // panel_n
        w_bytes += panels * panel_n * e.k_in
    for e in plan.qkv_sep:
        for cols in (e.q_side_pad, e.k_size, e.v_size):
            panels = (cols + panel_n - 1) // panel_n
            w_bytes += panels * panel_n * e.k_in
    for e in plan.wo_ud:
        panels = (e.n_out + panel_n - 1) // panel_n
        w_bytes += panels * panel_n * e.k_in

    max_k = max(plan.unique_ks, default=plan.k)
    a_bytes = banks * rows_max * max_k
    c_bytes = banks * rows_max * pitch * 2
    return {
        "weights": w_bytes,
        "a_arenas": a_bytes,
        "c_arenas": c_bytes,
        "total": w_bytes + a_bytes + c_bytes,
    }


def _round_down_16(x: int) -> int:
    return (x // npu.ROW_GRANULARITY) * npu.ROW_GRANULARITY


def _pick_split_s(n: int, prog: int, ratio: float, lat_rows: float) -> int:
    """Compute NPU row count ``s`` (multiple of 16, ``0 <= s <= min(n, prog)``)."""
    if n <= 0 or prog <= 0:
        return 0
    ideal = int((n - lat_rows) / (1.0 + ratio))
    return min(n, prog, _round_down_16(max(0, ideal)))


def _pick_step_rows(
    n: int,
    sizes: tuple[int, ...],
    ratio: float,
    lat_rows: float,
    *,
    has_split: bool = True,
    banks: int = _BANKS,
) -> tuple[int, int]:
    """Pick exact zero-pad ``(split_s, prog)`` with ``split_s == prog`` from
    ``sizes`` minimizing ``max(n - s, lat_rows + ratio * s) + overhead * s``.

    Uses ONE exact program row count ``prog`` for the entire step across all
    projections and ``K`` widths (zero hardware context switches, zero wasted
    zero-padded NPU rows). Returns ``(0, 0)`` when no bucket beats GPU-only.
    """
    if not sizes or n <= 0:
        return 0, 0
    if not has_split:
        need = (n + banks - 1) // banks
        prog = next((sz for sz in sizes if sz >= need), sizes[-1])
        return 0, prog
    best_s = 0
    best_cost = float(n)
    for sz in sizes:
        if sz <= 0 or sz > n:
            continue
        cost = max(float(n - sz), lat_rows + ratio * float(sz)) + _EPI_OVERHEAD * float(sz)
        if cost < best_cost:
            best_cost = cost
            best_s = sz
    return best_s, best_s


def _rows_ok(x: torch.Tensor, k: int, *, require_cuda: bool = True) -> bool:
    return (
        (not require_cuda or x.is_cuda)
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.shape[1] == k
        and x.is_contiguous()
    )


def _gpu_linear_slice_into(
    mod,
    kind: str,
    x: torch.Tensor,
    row_start: int,
    row_end: int,
    dst: torch.Tensor,
) -> None:
    """Compute ``x @ W[row_start:row_end].T`` on GPU directly into ``dst``."""
    if kind == "bf16":
        torch.mm(x, mod.weight.detach()[row_start:row_end].t(), out=dst)
        return
    w = npu.extract_bf16_rows(mod, kind, row_start, row_end)
    torch.mm(x, w.t(), out=dst)


class _State:
    rt: ClassVar[object | None] = None
    failed: ClassVar[bool] = False
    k: ClassVar[int] = 0
    sizes: ClassVar[tuple[int, ...]] = ()
    qkvr_layers: ClassVar[dict[int, QkvrPlan]] = {}
    sep_layers: ClassVar[dict[int, SepQkvPlan]] = {}
    wo_layers: ClassVar[dict[int, WoPlan]] = {}
    hadamard_by_k: ClassVar[dict[int, int]] = {}
    rot_buf_main: ClassVar[dict[int, torch.Tensor]] = {}
    rot_buf_side: ClassVar[dict[int, torch.Tensor]] = {}
    wake_lid: ClassVar[int] = 0
    wake_x: ClassVar[torch.Tensor | None] = None
    side_stream: ClassVar[torch.cuda.Stream | None] = None
    keepalive: ClassVar[bool] = False
    last_time: ClassVar[float] = 0.0
    bank: ClassVar[int] = 0
    kicks: ClassVar[int] = 0
    want_ms: ClassVar[float] = 0.0
    slow: ClassVar[float] = 1.0
    step: ClassVar[_StepCtx | None] = None


_ORIG_MODEL_FORWARD = None
_ORIG_LOOP_FORWARD = None
_ORIG_ATTN_FORWARD = None


def _reset_state() -> None:
    """Reset module state (used by unit tests)."""
    _State.rt = None
    _State.failed = False
    _State.k = 0
    _State.sizes = ()
    _State.qkvr_layers = {}
    _State.sep_layers = {}
    _State.wo_layers = {}
    _State.hadamard_by_k = {}
    _State.rot_buf_main = {}
    _State.rot_buf_side = {}
    _State.wake_lid = 0
    _State.wake_x = None
    _State.side_stream = None
    _State.keepalive = False
    _State.last_time = 0.0
    _State.bank = 0
    _State.kicks = 0
    _State.want_ms = 0.0
    _State.slow = 1.0
    _State.step = None


def _failed() -> bool:
    return _State.failed


def _warm(rt, sample_by_k: dict[int, int], sizes: tuple[int, ...]) -> None:
    """Warm one representative layer per distinct K width across all row
    buckets so lean stream BOs for every (K, prog) pair are pre-built."""
    for k_in, lid in sorted(sample_by_k.items()):
        xz = torch.zeros((max(sizes), k_in), dtype=torch.bfloat16, device="cuda")
        for r in sizes:
            seq = rt.kick(lid, npu.GDN_IN, xz[:r], bank=0, rows=r)
            rt.wait(seq, 0)
            rt.retire(seq, 0)
        del xz


def _open(model) -> None:
    if _State.rt is not None or _State.failed:
        return
    log = _logger()
    why_util = npu.util_blocks()
    if why_util is not None:
        _State.failed = True
        log.info("libstrix: npu prefill off (Inkling2): %s", why_util)
        return
    why = npu.unavailable()
    if why is not None:
        _State.failed = True
        log.warning("libstrix: npu prefill off (Inkling2): %s", why)
        return
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() != 1:
            _State.failed = True
            log.info("libstrix: npu prefill off (Inkling2): requires TP=1")
            return
    except Exception:  # noqa: BLE001
        pass

    want = targets()
    plan = plan_layers(model, want=want)
    if plan is None or plan.empty:
        _State.failed = True
        k_cfg = int(getattr(getattr(model, "config", None), "hidden_size", 0) or 0)
        log.info(
            "libstrix: npu prefill off (Inkling2): no eligible layers (hidden_size=%d)",
            k_cfg,
        )
        return

    k = plan.k
    sizes = _resolve_sizes()
    rows_max = sizes[-1]
    req_had = hadamard_mode()
    had_by_k = {ki: npu.resolve_hadamard(req_had, ki) for ki in plan.unique_ks}

    pci = npu.pci()
    rt = None
    try:
        sample_by_k: dict[int, int] = {}

        def _stream_layers():
            # Stream one projection slice at a time so startup profile_run never
            # materializes all layers in GPU memory simultaneously.
            for entry in plan.qkvr:
                sample_by_k.setdefault(entry.k_in, entry.lid)
                w = npu.extract_bf16_rows(entry.mod, entry.kind, 0, entry.n_out)
                yield (
                    entry.lid,
                    npu.GDN_IN,
                    npu.rotate_weight(w, had_by_k[entry.k_in]),
                )
            for entry in plan.qkv_sep:
                sample_by_k.setdefault(entry.k_in, entry.q_lid)
                had = had_by_k[entry.k_in]
                wq = npu.extract_bf16_rows(entry.mod, entry.kind, 0, entry.q_side_pad)
                yield (entry.q_lid, npu.GDN_IN, npu.rotate_weight(wq, had))
                wk = npu.extract_bf16_rows(
                    entry.mod, entry.kind, entry.q_side, entry.k_end
                )
                yield (entry.k_lid, npu.GDN_IN, npu.rotate_weight(wk, had))
                wv = npu.extract_bf16_rows(
                    entry.mod, entry.kind, entry.k_end, entry.v_end
                )
                yield (entry.v_lid, npu.GDN_IN, npu.rotate_weight(wv, had))
            for entry in plan.wo_ud:
                sample_by_k.setdefault(entry.k_in, entry.lid)
                w = npu.extract_bf16_rows(entry.mod, entry.kind, 0, entry.n_out)
                yield (
                    entry.lid,
                    npu.GDN_IN,
                    npu.rotate_weight(w, had_by_k[entry.k_in]),
                )

        rt = npu.NpuRuntime.open(
            rows_max,
            _stream_layers(),
            pci,
            banks=_BANKS,
            keepalive_ms=_KEEPALIVE_MS,
            k=k,
        )
        _warm(rt, sample_by_k, sizes)
        keepalive = _KEEPALIVE_MS > 0 and rt.counters() != {}
        pinned = int(rt.pinned_bytes)
        npu.reserve_for_kv_sizing(pinned)

        for idx, layer in enumerate(model.layers):
            attn = getattr(layer, "attn", None)
            if attn is not None:
                attn._strix_npu_layer_idx = idx

        wake_k = k if k in sample_by_k else next(iter(sample_by_k))
        wake_lid = sample_by_k[wake_k]

        _State.rt = rt
        _State.k = k
        _State.sizes = sizes
        _State.qkvr_layers = {e.layer_idx: e for e in plan.qkvr}
        _State.sep_layers = {e.layer_idx: e for e in plan.qkv_sep}
        _State.wo_layers = {e.layer_idx: e for e in plan.wo_ud}
        _State.hadamard_by_k = had_by_k
        _State.rot_buf_main = {
            ki: torch.empty((rows_max, ki), dtype=torch.bfloat16, device="cuda")
            for ki, hm in had_by_k.items()
            if hm > 0
        }
        _State.rot_buf_side = {
            ki: torch.empty((rows_max, ki), dtype=torch.bfloat16, device="cuda")
            for ki, hm in had_by_k.items()
            if hm > 0
        }
        _State.wake_lid = wake_lid
        _State.wake_x = torch.zeros(
            (sizes[0], wake_k), dtype=torch.bfloat16, device="cuda"
        )
        _State.side_stream = torch.cuda.Stream(priority=-1)
        _State.keepalive = keepalive
        _State.last_time = time.monotonic()

        ks_str = ",".join(str(ki) for ki in plan.unique_ks)
        had_str = ",".join(
            f"{ki}:{ {0: 'off', 1: 'h128', 2: 'rht2'}[had_by_k[ki]] }"
            for ki in plan.unique_ks
        )
        log.info(
            "libstrix: npu prefill on (Inkling2, K=%s): %d qkvr, %d qkv_sep, "
            "%d wo_ud (sizes=%s, banks=%d, from %d tokens, wo from %d tokens, "
            "%.2f GiB pinned, keep-alive %s, rot=%s)",
            ks_str,
            len(plan.qkvr),
            len(plan.qkv_sep),
            len(plan.wo_ud),
            ",".join(map(str, sizes)),
            _BANKS,
            _MIN_TOKENS,
            _WO_MIN_TOKENS,
            pinned / 2**30,
            f"{_KEEPALIVE_MS} ms" if keepalive else "off",
            had_str,
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        log.warning("libstrix: npu prefill off (Inkling2): %s", e)
        _State.rt = None
        npu.close_quietly(rt)


def _fail(what: str, err: Exception) -> None:
    _State.failed = True
    _logger().error("libstrix: npu prefill off (Inkling2) after %s: %s", what, err)
    rt = _State.rt
    _State.rt = None
    npu.close_quietly(rt)


def _count_kick(lid: int, rows: int, k_in: int) -> None:
    rt = _State.rt
    panels = rt.panels.get((lid, npu.GDN_IN), _PANELS_REF)
    r_pad = (
        (rows + npu.ROW_GRANULARITY - 1) // npu.ROW_GRANULARITY
    ) * npu.ROW_GRANULARITY
    _State.kicks += 1
    _State.want_ms += (
        (panels / _PANELS_REF) * (k_in / _K_REF) * (_BUSY_FIXED + _BUSY_ROW * r_pad)
    )


def _kick(
    lid: int,
    x: torch.Tensor,
    prog: int,
    *,
    on_side: bool = False,
) -> tuple[int, int] | None:
    rt = _State.rt
    if rt is None:
        return None
    bank = _State.bank
    k_in = int(x.shape[1])
    had = _State.hadamard_by_k.get(k_in, 0)
    if had > 0:
        bufs = _State.rot_buf_side if on_side else _State.rot_buf_main
        x_in = npu.rotate_bf16(x, had, out=bufs.get(k_in))
    else:
        x_in = x
    try:
        seq = rt.kick(lid, npu.GDN_IN, x_in, bank, prog)
    except RuntimeError as e:
        _fail("a refused kick", e)
        return None
    _State.bank = (bank + 1) % rt.banks
    _count_kick(lid, prog, k_in)
    return seq, bank


def _abort_bank(rt, seq: int, bank: int, waited: bool = False) -> None:
    if rt is None:
        return
    if not waited:
        try:
            rt.wait(seq, bank)
        except Exception:  # noqa: BLE001
            pass
    try:
        rt.retire(seq, bank)
    except Exception:  # noqa: BLE001
        pass


def _event(is_cuda: bool = True) -> torch.cuda.Event | None:
    if not is_cuda:
        return None
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


def _maybe_wake(n: int) -> int | None:
    """Kick a wake chain if the NPU autosuspended; returns ``first_visit`` to
    skip until warm, or ``None`` if the wake kick failed."""
    if _State.keepalive or (time.monotonic() - _State.last_time) < _COLD_AFTER:
        return 0
    rt = _State.rt
    if rt is None or _State.wake_x is None:
        return None
    bank = _State.bank
    try:
        seq = rt.kick(_State.wake_lid, npu.GDN_IN, _State.wake_x, bank, None)
    except RuntimeError as e:
        _fail("a failed wake kick", e)
        return None
    _State.bank = (bank + 1) % rt.banks
    if _State.side_stream is not None:
        with torch.cuda.stream(_State.side_stream):
            rt.wait(seq, bank)
            rt.retire(seq, bank)
    else:
        rt.wait(seq, bank)
        rt.retire(seq, bank)
    return int(math.ceil(_WAKE_MS / (_VISIT_MS_PER_ROW * max(n, 1))))


def _split_row_linear(
    lid: int,
    mod,
    kind: str,
    n_out: int,
    x: torch.Tensor,
    s: int,
    prog: int,
    step: _StepCtx,
    site_kind: str,
    layer_idx: int,
    pass_idx: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Single-projection row split: GPU runs ``x[:n-s]`` on main stream while
    NPU runs ``x[n-s:]`` (rotate + pack + chain + epilogue) on high-priority
    ``side_stream(priority=-1)``."""
    n = int(x.shape[0])
    if s <= 0 or s > n or prog <= 0:
        return None
    rt = _State.rt
    if rt is None:
        return None
    r = n - s
    stats = step.stats_sites
    dst = (
        out
        if (out is not None and out.shape == (n, n_out) and out.dtype == x.dtype)
        else torch.empty((n, n_out), dtype=x.dtype, device=x.device)
    )
    side = _State.side_stream if (step.is_cuda and _State.side_stream is not None) else None
    main = torch.cuda.current_stream() if side is not None else None

    if side is not None:
        ev_in = torch.cuda.Event()
        ev_in.record(main)
        x.record_stream(side)
        dst.record_stream(side)
        with torch.cuda.stream(side):
            side.wait_event(ev_in)
            kicked = _kick(lid, x[r:], prog, on_side=True)
        if kicked is None:
            return None
        seq, bank = kicked
        ev0 = _event(step.is_cuda) if stats is not None else None
        try:
            if r > 0:
                _gpu_linear_slice_into(mod, kind, x[:r], 0, n_out, dst[:r])
        except BaseException:
            with torch.cuda.stream(side):
                _abort_bank(rt, seq, bank, waited=False)
            raise
        ev1 = _event(step.is_cuda) if stats is not None else None
        waited = False
        try:
            with torch.cuda.stream(side):
                rt.result_into(
                    seq,
                    [(dst[r:], 0, n_out)],
                    bank,
                    accumulate=False,
                    wait=True,
                )
                waited = True
                rt.retire(seq, bank)
                ev_done = torch.cuda.Event()
                ev_done.record(side)
        except BaseException:
            with torch.cuda.stream(side):
                _abort_bank(rt, seq, bank, waited=waited)
            raise
        main.wait_event(ev_done)
        dst.record_stream(main)
        ev2 = _event(step.is_cuda) if stats is not None else None
        if stats is not None:
            stats.append((site_kind, layer_idx, pass_idx, n, s, ev0, ev1, ev2, ev2))
        return dst

    kicked = _kick(lid, x[r:], prog, on_side=False)
    if kicked is None:
        return None
    seq, bank = kicked
    waited = False
    try:
        ev0 = _event(step.is_cuda) if stats is not None else None
        if r > 0:
            _gpu_linear_slice_into(mod, kind, x[:r], 0, n_out, dst[:r])
        ev1 = _event(step.is_cuda) if stats is not None else None
        rt.result_into(
            seq,
            [(dst[r:], 0, n_out)],
            bank,
            accumulate=False,
            wait=True,
        )
        waited = True
        ev2 = _event(step.is_cuda) if stats is not None else None
    except BaseException:
        _abort_bank(rt, seq, bank, waited=waited)
        raise
    rt.retire(seq, bank)
    if stats is not None:
        stats.append((site_kind, layer_idx, pass_idx, n, s, ev0, ev1, ev2, ev2))
    return dst


def _split_qkv_separate(
    entry: SepQkvPlan,
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    step: _StepCtx,
    pass_idx: int,
) -> list[torch.Tensor] | None:
    """Overlap separate ``(q_side, k, v)`` on NPU via ``side_stream(priority=-1)``.

    For large prefills (``n >= _SEP_KV_MIN_TOKENS`` and ``rt.banks >= 3``), kicks
    all 3 equal zero-pad chains ``(q_side [6p], k [1p], v [1p])`` into distinct
    banks up front (zero bank reuse, zero padding, 8 total panels matching
    ``qkvr``). For smaller prefills (e.g. 2k), kicks ``q_side`` alone (1 chain)
    hidden behind GPU ``q_side[:r]`` + full GPU ``k`` and ``v``.
    """
    n = int(x_q.shape[0])
    prog = step.prog
    s = min(n, prog, step.split_s)
    if s <= 0 or prog <= 0:
        return None
    rt = _State.rt
    if rt is None:
        return None

    offload_kv = n >= _SEP_KV_MIN_TOKENS and rt.banks >= 3
    r = n - s
    k_size = entry.k_size
    v_size = entry.v_size

    q_out = torch.empty((n, entry.q_side_pad), dtype=x_q.dtype, device=x_q.device)
    k_out = torch.empty((n, k_size), dtype=x_k.dtype, device=x_k.device)
    v_out = torch.empty((n, v_size), dtype=x_v.dtype, device=x_v.device)

    jobs: list[tuple[int, torch.Tensor, torch.Tensor, int]] = [
        (entry.q_lid, x_q[r:n], q_out[r:n], entry.q_side_pad),
    ]
    if offload_kv:
        jobs.append((entry.k_lid, x_k[r:n], k_out[r:n], k_size))
        jobs.append((entry.v_lid, x_v[r:n], v_out[r:n], v_size))

    side = _State.side_stream if (step.is_cuda and _State.side_stream is not None) else None
    main = torch.cuda.current_stream() if side is not None else None
    stats = step.stats_sites

    inflight: list[tuple[int, int, torch.Tensor, int]] = []
    if side is not None:
        ev_in = torch.cuda.Event()
        ev_in.record(main)
        x_q.record_stream(side)
        q_out.record_stream(side)
        if offload_kv:
            x_k.record_stream(side)
            x_v.record_stream(side)
            k_out.record_stream(side)
            v_out.record_stream(side)
        with torch.cuda.stream(side):
            side.wait_event(ev_in)
            for lid, x_sl, dst_sl, n_out in jobs:
                kicked = _kick(lid, x_sl, prog, on_side=True)
                if kicked is None:
                    for seq_p, bank_p, _, _ in inflight:
                        _abort_bank(rt, seq_p, bank_p, waited=False)
                    return None
                inflight.append((kicked[0], kicked[1], dst_sl, n_out))
    else:
        for lid, x_sl, dst_sl, n_out in jobs:
            kicked = _kick(lid, x_sl, prog, on_side=False)
            if kicked is None:
                for seq_p, bank_p, _, _ in inflight:
                    _abort_bank(rt, seq_p, bank_p, waited=False)
                return None
            inflight.append((kicked[0], kicked[1], dst_sl, n_out))

    ev0 = _event(step.is_cuda) if stats is not None else None
    try:
        if r > 0:
            _gpu_linear_slice_into(
                entry.mod, entry.kind, x_q[:r], 0, entry.q_side_pad, q_out[:r]
            )
        if offload_kv:
            if r > 0:
                _gpu_linear_slice_into(
                    entry.mod, entry.kind, x_k[:r], entry.q_side, entry.k_end, k_out[:r]
                )
                _gpu_linear_slice_into(
                    entry.mod, entry.kind, x_v[:r], entry.k_end, entry.v_end, v_out[:r]
                )
        else:
            _gpu_linear_slice_into(
                entry.mod, entry.kind, x_k, entry.q_side, entry.k_end, k_out
            )
            _gpu_linear_slice_into(
                entry.mod, entry.kind, x_v, entry.k_end, entry.v_end, v_out
            )
    except BaseException:
        if side is not None:
            with torch.cuda.stream(side):
                for seq_p, bank_p, _, _ in inflight:
                    _abort_bank(rt, seq_p, bank_p, waited=False)
        else:
            for seq_p, bank_p, _, _ in inflight:
                _abort_bank(rt, seq_p, bank_p, waited=False)
        raise
    ev1 = _event(step.is_cuda) if stats is not None else None

    def _finish() -> None:
        for i, (seq, bank, dst_sl, n_out) in enumerate(inflight):
            waited = False
            try:
                rt.result_into(
                    seq, [(dst_sl, 0, n_out)], bank, accumulate=False, wait=True
                )
                waited = True
            except BaseException:
                _abort_bank(rt, seq, bank, waited=waited)
                for seq_p, bank_p, _, _ in inflight[i + 1 :]:
                    _abort_bank(rt, seq_p, bank_p, waited=False)
                raise
            rt.retire(seq, bank)

    if side is not None:
        with torch.cuda.stream(side):
            _finish()
            ev_done = torch.cuda.Event()
            ev_done.record(side)
        main.wait_event(ev_done)
        q_out.record_stream(main)
        if offload_kv:
            k_out.record_stream(main)
            v_out.record_stream(main)
    else:
        _finish()

    ev2 = _event(step.is_cuda) if stats is not None else None
    if stats is not None:
        stats.append(("qkv_sep", entry.layer_idx, pass_idx, n, s, ev0, ev1, ev2, ev2))
    return [*q_out.split(entry.q_side_splits, dim=-1)[:4], k_out, v_out]


def _write_stats(
    rt,
    stats_vec: list[int],
    step: _StepCtx,
    wall_ms: float,
    stats_path: str | None = None,
) -> None:
    path = _STATS if stats_path is None else stats_path
    if not path:
        return
    i = 3 * npu.GDN_IN
    sites_json = []
    for skind, lidx, pidx, rows, npu_rows, ev0, ev1, ev2, ev3 in (
        step.stats_sites or ()
    ):
        sites_json.append(
            {
                "kind": skind,
                "layer": lidx,
                "pass_idx": pidx,
                "n": rows,
                "npu_rows": npu_rows,
                "window_ms": round(ev0.elapsed_time(ev1), 3)
                if (ev0 is not None and ev1 is not None)
                else 0.0,
                "stall_ms": round(ev1.elapsed_time(ev2), 3)
                if (ev1 is not None and ev2 is not None)
                else 0.0,
                "epilogue_ms": round(ev2.elapsed_time(ev3), 3)
                if (ev2 is not None and ev3 is not None)
                else 0.0,
            }
        )
    rec = {
        "model": "inkling2",
        "n": int(step.n),
        "wall_ms": round(wall_ms, 2),
        "prog": int(step.prog),
        "split_s": int(step.split_s),
        "wo_split_s": int(step.wo_split_s),
        "slow": round(_State.slow, 3),
        "want_ms": round(_State.want_ms, 2),
        "chains": int(stats_vec[i]),
        "busy_ms": round(stats_vec[i + 1] / 1e6, 2),
        "k2d_ms": round(stats_vec[i + 2] / 1e6, 2),
        "counters": rt.counters(),
        "sites": sites_json,
    }
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _attn_forward(
    self,
    positions: torch.Tensor,
    x_q: torch.Tensor,
    x_k: torch.Tensor | None = None,
    x_v: torch.Tensor | None = None,
    tau: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    pass_idx: int = 0,
) -> torch.Tensor:
    step = _State.step
    if step is None or _failed():
        return _ORIG_ATTN_FORWARD(self, positions, x_q, x_k, x_v, tau, out, pass_idx)

    visit = step.visit_idx
    step.visit_idx = visit + 1
    layer_idx = getattr(self, "_strix_npu_layer_idx", None)
    if layer_idx is None or visit < step.first_visit:
        return _ORIG_ATTN_FORWARD(self, positions, x_q, x_k, x_v, tau, out, pass_idx)

    if self.is_local and x_k is None:
        x_k = x_v = x_q
    assert x_k is not None and x_v is not None

    merged = x_k is x_q and x_v is x_q
    proj = None
    if merged:
        q_entry = _State.qkvr_layers.get(layer_idx)
        if (
            q_entry is not None
            and step.split_s > 0
            and _rows_ok(x_q, q_entry.k_in, require_cuda=step.is_cuda)
        ):
            raw = _split_row_linear(
                q_entry.lid,
                q_entry.mod,
                q_entry.kind,
                q_entry.n_out,
                x_q,
                step.split_s,
                step.prog,
                step,
                "qkvr",
                layer_idx,
                pass_idx,
            )
            if raw is not None:
                proj = list(raw.split(q_entry.split_sizes, dim=-1))
    else:
        sep_entry = _State.sep_layers.get(layer_idx)
        if (
            sep_entry is not None
            and step.split_s > 0
            and _rows_ok(x_q, sep_entry.k_in, require_cuda=step.is_cuda)
            and _rows_ok(x_k, sep_entry.k_in, require_cuda=step.is_cuda)
            and _rows_ok(x_v, sep_entry.k_in, require_cuda=step.is_cuda)
        ):
            proj = _split_qkv_separate(sep_entry, x_q, x_k, x_v, step, pass_idx)

    if proj is None:
        proj = self._project(x_q, x_k, x_v)
    q, r, gate, sinks, k, v = proj

    output = torch.empty(gate.shape, dtype=q.dtype, device=q.device)
    self._attention(
        positions,
        q,
        r,
        gate,
        sinks,
        k,
        v,
        self.k_sconv.dynamic_taps(x_k),
        self.v_sconv.dynamic_taps(x_v),
        tau,
        output,
        pass_idx,
    )

    wo_entry = _State.wo_layers.get(layer_idx)
    projected = None
    if (
        not _failed()
        and wo_entry is not None
        and step.wo_split_s > 0
        and _rows_ok(output, wo_entry.k_in, require_cuda=step.is_cuda)
    ):
        projected = _split_row_linear(
            wo_entry.lid,
            wo_entry.mod,
            wo_entry.kind,
            wo_entry.n_out,
            output,
            step.wo_split_s,
            step.prog,
            step,
            "wo_ud",
            layer_idx,
            pass_idx,
            out=out,
        )
    if projected is None:
        try:
            from vllm.models.inkling2.amd import attention as ia

            projected = ia.inkling2_linear(output, self.wo_ud.weight)
        except ImportError:
            projected = torch.nn.functional.linear(output, self.wo_ud.weight)
        if out is not None:
            return out.copy_(projected)
        return projected
    if out is not None and projected is not out:
        return out.copy_(projected)
    return projected


def _is_profile_run() -> bool:
    try:
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )
    except ImportError:
        return False
    return (
        is_forward_context_available()
        and get_forward_context().attn_metadata is None
    )


def _run_model_forward(
    orig_forward,
    self,
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor,
):
    if inputs_embeds.dim() != 2:
        return orig_forward(self, positions, inputs_embeds)
    n = int(inputs_embeds.shape[0])
    if (
        n < _MIN_TOKENS
        or _failed()
        or (inputs_embeds.is_cuda and torch.cuda.is_current_stream_capturing())
    ):
        return orig_forward(self, positions, inputs_embeds)

    _open(self)
    rt = _State.rt
    if rt is None or _failed() or _is_profile_run():
        return orig_forward(self, positions, inputs_embeds)

    split_s, prog = _pick_step_rows(
        n,
        _State.sizes,
        _RATIO * _State.slow,
        _LAT * _State.slow,
        has_split=bool(_State.qkvr_layers or _State.sep_layers or _State.wo_layers),
        banks=rt.banks,
    )
    if prog <= 0:
        return orig_forward(self, positions, inputs_embeds)

    first_visit = _maybe_wake(n)
    if first_visit is None:
        return orig_forward(self, positions, inputs_embeds)

    wo_split_s = split_s if (n >= _WO_MIN_TOKENS and _State.wo_layers) else 0

    rt.take_stats()
    _State.kicks = 0
    _State.want_ms = 0.0
    step = _StepCtx(
        n=n,
        prog=prog,
        split_s=split_s,
        wo_split_s=wo_split_s,
        first_visit=first_visit,
        stats_sites=[] if _STATS else None,
        is_cuda=inputs_embeds.is_cuda,
    )
    _State.step = step
    try:
        out = orig_forward(self, positions, inputs_embeds)
    finally:
        _State.step = None

    if _State.rt is not None and not _failed():
        if step.is_cuda:
            torch.cuda.current_stream().synchronize()
        try:
            rt.check()
        except RuntimeError as e:
            _fail("a failed NPU chain", e)
            raise
        _State.last_time = time.monotonic()
        v = rt.take_stats()
        i = 3 * npu.GDN_IN
        if _State.kicks > 0 and step.first_visit == 0:
            chains = v[i]
            busy_ms = v[i + 1] / 1e6
            if chains == _State.kicks and _State.want_ms > 0:
                _State.slow = min(
                    2.0,
                    max(0.7, 0.5 * _State.slow + 0.5 * (busy_ms / _State.want_ms)),
                )
        if step.stats_sites is not None:
            _write_stats(rt, v, step, (time.perf_counter() - step.t0) * 1e3)
    return out


def _model_forward(self, positions: torch.Tensor, inputs_embeds: torch.Tensor):
    return _run_model_forward(_ORIG_MODEL_FORWARD, self, positions, inputs_embeds)


def _loop_forward(self, positions: torch.Tensor, inputs_embeds: torch.Tensor):
    return _run_model_forward(_ORIG_LOOP_FORWARD, self, positions, inputs_embeds)


def register() -> None:
    if not enabled():
        return
    try:
        from vllm.models.inkling2.amd import attention as ia
        from vllm.models.inkling2.amd import model as im
    except ImportError:
        return
    try:
        from vllm.models.inkling2.amd import loop as il
    except ImportError:
        il = None

    global _ORIG_MODEL_FORWARD, _ORIG_LOOP_FORWARD, _ORIG_ATTN_FORWARD

    targets()  # validate STRIX_NPU_INKLING2 at startup
    hadamard_mode()  # validate STRIX_NPU_INKLING2_HADAMARD at startup

    installed = False
    if "_strix_npu" not in ia.Inkling2Attention.__dict__:
        _ORIG_ATTN_FORWARD = ia.Inkling2Attention.forward
        ia.Inkling2Attention.forward = _attn_forward
        ia.Inkling2Attention._strix_npu = True
        installed = True
    if "_strix_npu" not in im.Inkling2Model.__dict__:
        _ORIG_MODEL_FORWARD = im.Inkling2Model.forward
        im.Inkling2Model.forward = npu.releases_kv_reserve(_model_forward)
        im.Inkling2Model._strix_npu = True
        installed = True
    if il is not None and "_strix_npu" not in il.Inkling2LoopModel.__dict__:
        _ORIG_LOOP_FORWARD = il.Inkling2LoopModel.forward
        il.Inkling2LoopModel.forward = npu.releases_kv_reserve(_loop_forward)
        il.Inkling2LoopModel._strix_npu = True
        installed = True

    if installed:
        _logger().info(
            "libstrix: npu prefill patch installed for Inkling2 (%s)",
            "STRIX_ENABLE=npu" if npu.forced() else f"{npu.DEVICE} found",
        )
