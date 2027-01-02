# SPDX-License-Identifier: GPL-3.0-only
"""Flint (`FlintForCausalLM`) prefill on the XDNA2 NPU.

Auto-enabled when ``/dev/accel/accel0`` is usable and ``GPU_UTIL <= 0.82`` (or
forced with ``STRIX_ENABLE=npu``); ``STRIX_DISABLE=npu`` or ``STRIX_DISABLE=all``
always wins. Prefill steps with ``rows >= STRIX_NPU_MIN_TOKENS`` (default 1,024)
outside CUDA-graph capture run eagerly through this module's layer loop, leaving
``forward_ll`` decode and decode/verify CUDA graphs 100% untouched (0% decode
overhead).

Flint-1.1's hidden width ``K = 2,048`` (16 * 128) is a native single-chunk width
of the embedded AIE2P chain-GEMM ELFs (512..3200 in steps of 128, zero padding).
Every target shares ONE ``GDN_IN`` runtime (``pitch = 16,800``, ``k = 2,048``,
``banks = 3``) and ONE program row count ``prog`` per step (zero hardware
context switches):

  * ``qkv`` (all 49 attention layers, ``self_attn.qkv_proj``, ``5,120 x 2,048``,
    5 panels): row-split with the NPU computing the last ``split_s`` rows while
    the GPU computes the first ``n - split_s`` rows.
  * ``mlp`` (dense ``mlp_only_layers``, ``mlp.gate_up_proj``, ``12,288 x 2,048``,
    11 panels): row-split on the same runtime.
  * ``shared`` (MoE layers, ``shared_expert.gate_up_proj``, ``2,048 x 2,048``,
    2 panels): kicked before GPU routed MoE (256E top-6) so the projection
    finishes hidden behind GPU routed experts.
  * ``shared_down`` (MoE layers, ``shared_expert.down_proj``, ``2,048 x 1,024``,
    2 panels, 1 chunk zero-padded to ``k = 2,048``): runs on high-priority
    ``side_stream(priority=-1)`` right after ``shared_up -> flint_silu_and_mul``,
    also hidden behind GPU routed MoE (implies ``shared``).
  * ``o_proj`` (all 49 attention layers, ``self_attn.o_proj``, ``2,048 x 4,096``,
    2 panels x 2 chunks of ``k = 2,048``, exact 0-pad fit): optional 2-chunk
    row-split on the same runtime.

Supports ``bf16``, ``fp8``, ``ct_w8g*`` (compressed-tensors W8A16), and
``ct_w4g*`` (compressed-tensors W4A16 / GSQ-RCO v4) via ``npu.linear_spec`` and
``npu.extract_bf16_rows``. Preserves ``aux_hidden_state_layers`` (for
Flint-DFlash2) and pipeline-parallel ``intermediate_tensors``.

``STRIX_NPU_FLINT`` selects targets (default ``qkv,shared,shared_down,mlp``; valid:
``qkv``, ``shared``, ``shared_down``, ``o_proj``, ``mlp``).
``STRIX_NPU_FLINT_HADAMARD`` selects orthogonal Walsh-Hadamard rotation
(``2`` = ``rht2_bf16`` [default], ``1`` = ``hadamard128``, ``0`` = off).
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import ClassVar

import strix
import torch
import torch.nn.functional as F

from strix_vllm import disabled, npu

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "1024")
_DEFAULT_SIZES = "512,1024,2048,4096"
_SIZES = npu.sizes(_DEFAULT_SIZES)
_BANKS = 3
_RATIO = float(os.environ.get("STRIX_NPU_SPLIT_RATIO") or "1.03")
_LAT = float(os.environ.get("STRIX_NPU_SPLIT_LAT") or "350.0")
_STATS = os.environ.get("STRIX_NPU_STATS") or ""
_DIAG_ON = int(os.environ.get("STRIX_NPU_DIAG") or "0") > 0
_WAKE_MS = float(os.environ.get("STRIX_NPU_WAKE_MS") or "140")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")

_DEFAULT_TARGETS = "qkv,shared,shared_down,mlp"
_VALID_TARGETS = frozenset(("qkv", "shared", "shared_down", "o_proj", "mlp"))

# Disjoint layer-id spaces inside the single GDN_IN runtime (k = 2,048).
_QKV_ID = 0             # lid = _QKV_ID + idx
_MLP_ID = 1000          # lid = _MLP_ID + idx
_SHARED_UP_ID = 2000    # lid = _SHARED_UP_ID + idx
_SHARED_DN_ID = 3000    # lid = _SHARED_DN_ID + idx * _MAX_DN_CHUNKS + chunk
_MAX_DN_CHUNKS = 4
_OPROJ_ID = 5000        # lid = _OPROJ_ID + idx * _MAX_OPROJ_CHUNKS + chunk
_MAX_OPROJ_CHUNKS = 4

# NPU busy-time model for adaptive split sizing (K = 2,048, 14-panel reference).
_BUSY_FIXED = 1.40
_BUSY_ROW = 1.40e-3
_PANELS = 14
_LAYER_MS_PER_ROW = 0.008


@dataclass(frozen=True)
class LinearPlan:
    """One linear projection scheduled onto the single GDN_IN runtime."""

    layer_idx: int
    lid: int
    mod: object
    n_out: int
    k_in: int
    kind: str
    n_chunks: int = 1


@dataclass(frozen=True)
class LayerPlan:
    """Complete per-layer NPU projection plan for a FlintModel instance."""

    k: int
    qkv: tuple[LinearPlan, ...]
    o_proj: tuple[LinearPlan, ...]
    mlp: tuple[LinearPlan, ...]
    shared_up: tuple[LinearPlan, ...]
    shared_dn: tuple[LinearPlan, ...]

    @property
    def empty(self) -> bool:
        return not (
            self.qkv or self.o_proj or self.mlp or self.shared_up or self.shared_dn
        )


def targets(raw: str | None = None) -> frozenset[str]:
    """Parse ``STRIX_NPU_FLINT`` (default ``qkv,shared,mlp``)."""
    use = raw if raw is not None else os.environ.get("STRIX_NPU_FLINT", "")
    if not use.strip():
        use = _DEFAULT_TARGETS
    names = {part.strip() for part in use.split(",") if part.strip()}
    bad = sorted(names - _VALID_TARGETS)
    if bad:
        raise ValueError(
            f"STRIX_NPU_FLINT: unknown {bad}; use qkv, shared, shared_down, o_proj, mlp"
        )
    if "shared_down" in names and "shared" not in names:
        names.add("shared")
    return frozenset(names)


def hadamard_mode(raw: str | None = None) -> int:
    """Parse ``STRIX_NPU_FLINT_HADAMARD`` (default ``2`` = ``rht2_bf16``;
    ``1`` = ``hadamard128``; ``0`` = off)."""
    use = raw if raw is not None else os.environ.get("STRIX_NPU_FLINT_HADAMARD", "")
    use = use.strip()
    if not use:
        return 2
    mode = int(use)
    if mode not in (0, 1, 2):
        raise ValueError(
            f"STRIX_NPU_FLINT_HADAMARD: unknown {mode}; use 0, 1, or 2"
        )
    return mode


def enabled() -> bool:
    """On where the NPU is usable (``npu.unavailable() is None``) or forced
    with ``STRIX_ENABLE=npu``; ``STRIX_DISABLE=npu`` (or ``all``) always wins.
    ``_open()`` additionally enforces ``GPU_UTIL <= 0.82`` via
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


def _supported_kind(kind: str) -> bool:
    return (
        kind == "bf16"
        or kind == "fp8"
        or kind.startswith("ct_w8g")
        or kind.startswith("ct_w4g")
    )


def _eligible_linear(
    mod,
    *,
    expected_k: int | None = None,
    max_k: int | None = None,
    max_n: int,
) -> tuple[int, int, str] | None:
    if mod is None or getattr(mod, "bias", None) is not None:
        return None
    spec = npu.linear_spec(mod)
    if spec is None:
        return None
    n_out, k_in, kind = spec
    if not _supported_kind(kind):
        return None
    if n_out <= 0 or n_out > max_n:
        return None
    if expected_k is not None and k_in != expected_k:
        return None
    if max_k is not None and not (0 < k_in <= max_k):
        return None
    return n_out, k_in, kind


def _is_moe_block(mlp) -> bool:
    return (
        mlp is not None
        and getattr(mlp, "shared_expert", None) is not None
        and getattr(mlp, "experts", None) is not None
        and getattr(mlp, "gate", None) is not None
    )


def _is_dense_mlp(mlp) -> bool:
    return (
        mlp is not None
        and not _is_moe_block(mlp)
        and getattr(mlp, "gate_up_proj", None) is not None
        and getattr(mlp, "down_proj", None) is not None
    )


def _moe_eligible(moe, k: int) -> bool:
    if getattr(moe, "use_flint_kernel", False):
        return False
    if getattr(moe, "bf16_decode", None) is not None:
        return False
    experts = getattr(moe, "experts", None)
    if experts is None:
        return False
    if getattr(experts, "routed_input_transform", None) is not None:
        return False
    if getattr(experts, "routed_output_transform", None) is not None:
        return False
    moe_cfg = getattr(experts, "moe_config", None)
    if moe_cfg is not None:
        if (
            getattr(moe_cfg, "tp_size", 1) != 1
            or getattr(moe_cfg, "ep_size", 1) != 1
            or getattr(moe_cfg, "dp_size", 1) != 1
            or getattr(moe_cfg, "pcp_size", 1) != 1
            or getattr(moe_cfg, "is_sequence_parallel", False)
        ):
            return False
        moe_h = getattr(moe_cfg, "hidden_dim", None)
        if moe_h is not None and int(moe_h) != k:
            return False
    return True


def slice_k_chunks(w: torch.Tensor, k_chunk: int) -> list[torch.Tensor]:
    """Split a 2D tensor ``[rows, k_in]`` along its last dimension into
    contiguous chunks, keeping native NPU K widths (`512..3200` multiple of
    128) unpadded and only zero-padding non-native remainders to ``k_chunk``."""
    if w.dim() != 2:
        raise ValueError(f"expected 2D tensor, got shape {tuple(w.shape)}")
    if k_chunk <= 0:
        raise ValueError(f"k_chunk must be positive, got {k_chunk}")
    k_in = int(w.shape[1])
    if k_in <= 0:
        raise ValueError(f"expected non-empty K dimension, got {k_in}")
    n_chunks = (k_in + k_chunk - 1) // k_chunk
    chunks: list[torch.Tensor] = []
    for c in range(n_chunks):
        lo = c * k_chunk
        hi = min(k_in, lo + k_chunk)
        rem = hi - lo
        sl = w[:, lo:hi]
        if rem < k_chunk and not npu.valid_k(rem):
            sl = F.pad(sl, (0, k_chunk - rem))
        chunks.append(sl.contiguous())
    return chunks


def plan_layers(
    model,
    want: frozenset[str] | None = None,
    pitch: int | None = None,
) -> LayerPlan | None:
    """Inspect ``model.layers`` and plan all eligible Flint projections for the
    single ``GDN_IN`` runtime without materializing weights or touching CUDA."""
    config = getattr(model, "config", None)
    k = int(getattr(config, "hidden_size", 0) or 0)
    if not npu.valid_k(k):
        return None
    layers = getattr(model, "layers", None)
    if layers is None:
        return None

    use = targets() if want is None else want
    max_n = int(npu.pitch(npu.GDN_IN)) if pitch is None else int(pitch)
    start = int(getattr(model, "start_layer", 0))
    end = int(getattr(model, "end_layer", len(layers)))

    qkvs: list[LinearPlan] = []
    oprojs: list[LinearPlan] = []
    mlps: list[LinearPlan] = []
    sh_ups: list[LinearPlan] = []
    sh_dns: list[LinearPlan] = []

    max_oproj_k = min(_BANKS, _MAX_OPROJ_CHUNKS) * k
    max_dn_k = min(_BANKS, _MAX_DN_CHUNKS) * k

    for idx in range(start, end):
        layer = layers[idx]
        attn = getattr(layer, "self_attn", None)
        if attn is not None and not getattr(attn, "fused_cache", False):
            if "qkv" in use:
                spec = _eligible_linear(
                    getattr(attn, "qkv_proj", None), expected_k=k, max_n=max_n
                )
                if spec is not None:
                    n_out, k_in, kind = spec
                    qkvs.append(
                        LinearPlan(
                            layer_idx=idx,
                            lid=_QKV_ID + idx,
                            mod=attn.qkv_proj,
                            n_out=n_out,
                            k_in=k_in,
                            kind=kind,
                            n_chunks=1,
                        )
                    )
            if "o_proj" in use:
                spec = _eligible_linear(
                    getattr(attn, "o_proj", None), max_k=max_oproj_k, max_n=max_n
                )
                if spec is not None:
                    n_out, k_in, kind = spec
                    n_chunks = (k_in + k - 1) // k
                    oprojs.append(
                        LinearPlan(
                            layer_idx=idx,
                            lid=_OPROJ_ID + idx * _MAX_OPROJ_CHUNKS,
                            mod=attn.o_proj,
                            n_out=n_out,
                            k_in=k_in,
                            kind=kind,
                            n_chunks=n_chunks,
                        )
                    )

        mlp = getattr(layer, "mlp", None)
        if _is_dense_mlp(mlp) and "mlp" in use:
            spec = _eligible_linear(
                getattr(mlp, "gate_up_proj", None), expected_k=k, max_n=max_n
            )
            if spec is not None and spec[0] % 2 == 0:
                n_out, k_in, kind = spec
                mlps.append(
                    LinearPlan(
                        layer_idx=idx,
                        lid=_MLP_ID + idx,
                        mod=mlp.gate_up_proj,
                        n_out=n_out,
                        k_in=k_in,
                        kind=kind,
                        n_chunks=1,
                    )
                )
        elif _is_moe_block(mlp) and "shared" in use and _moe_eligible(mlp, k):
            sh = mlp.shared_expert
            up_spec = _eligible_linear(
                getattr(sh, "gate_up_proj", None), expected_k=k, max_n=max_n
            )
            if up_spec is not None and up_spec[0] % 2 == 0:
                up_n, up_k, up_kind = up_spec
                sh_ups.append(
                    LinearPlan(
                        layer_idx=idx,
                        lid=_SHARED_UP_ID + idx,
                        mod=sh.gate_up_proj,
                        n_out=up_n,
                        k_in=up_k,
                        kind=up_kind,
                        n_chunks=1,
                    )
                )
                if "shared_down" in use:
                    inter = up_n // 2
                    if inter <= max_dn_k:
                        dn_spec = _eligible_linear(
                            getattr(sh, "down_proj", None),
                            expected_k=inter,
                            max_n=max_n,
                        )
                        if dn_spec is not None:
                            dn_n, dn_k, dn_kind = dn_spec
                            dn_chunks = (dn_k + k - 1) // k
                            sh_dns.append(
                                LinearPlan(
                                    layer_idx=idx,
                                    lid=_SHARED_DN_ID + idx * _MAX_DN_CHUNKS,
                                    mod=sh.down_proj,
                                    n_out=dn_n,
                                    k_in=dn_k,
                                    kind=dn_kind,
                                    n_chunks=dn_chunks,
                                )
                            )

    return LayerPlan(
        k=k,
        qkv=tuple(qkvs),
        o_proj=tuple(oprojs),
        mlp=tuple(mlps),
        shared_up=tuple(sh_ups),
        shared_dn=tuple(sh_dns),
    )


def _round_down_16(x: int) -> int:
    return (x // npu.ROW_GRANULARITY) * npu.ROW_GRANULARITY


def _pick_step_rows(
    n: int,
    sizes: tuple[int, ...],
    has_split: bool,
    ratio: float,
    lat_rows: float,
    banks: int,
) -> tuple[int, int]:
    """Pick ``(split_s, prog)`` for a prefill step of ``n`` rows.

    Uses ONE program row count ``prog`` for the whole step (zero hardware
    context switches). ``split_s`` is the number of rows handled by the NPU on
    row-split layers (``qkv``, ``o_proj``, ``mlp``); ``prog`` is the smallest
    configured bucket covering ``split_s`` (or ``ceil(n / banks)`` when no
    row-split targets are active).
    """
    if not sizes or n <= 0:
        return 0, 0
    if has_split:
        ideal = int((n - lat_rows) / (1.0 + ratio))
        s = _round_down_16(max(0, min(n, ideal)))
        prog = next((sz for sz in sizes if sz >= max(s, sizes[0])), sizes[-1])
        s = min(s, prog)
        return s, prog
    need = (n + banks - 1) // banks
    prog = next((sz for sz in sizes if sz >= need), sizes[-1])
    return 0, prog


def _rotate(x: torch.Tensor, mode: int) -> torch.Tensor:
    """Apply orthogonal Walsh-Hadamard rotation along K (multiple of 128) before
    per-row INT8 NPU quantization: ``(x @ Q) @ (W @ Q)^T == x @ W^T``."""
    xc = x.contiguous()
    out = torch.empty_like(xc)
    if mode >= 2:
        torch.ops.strix.rht2_bf16(xc, out)
    else:
        torch.ops.strix.hadamard128(xc, out)
    return out


def _bf16_rows_ok(t: torch.Tensor) -> bool:
    return (
        t.is_cuda
        and t.dtype == torch.bfloat16
        and t.dim() == 2
        and t.stride(1) == 1
        and t.stride(0) % 8 == 0
        and t.data_ptr() % 16 == 0
    )


def _fast_rms_norm(
    norm, x: torch.Tensor, residual: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invoke fused HIP RMSNorm directly (preferring ``strix::flint_rms_norm_bf16``
    when active, falling back to ``torch.ops._C`` fused RMSNorm, else ``norm``)."""
    if (
        getattr(norm, "variance_size_override", None) is None
        and getattr(norm, "has_weight", True)
        and x.is_cuda
    ):
        w = norm.weight.data
        eps = float(norm.variance_epsilon)
        use_flint_hip = (
            not disabled("flint_norm")
            and hasattr(torch.ops.strix, "flint_rms_norm_bf16")
            and _bf16_rows_ok(x)
            and w.is_cuda
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            and w.data_ptr() % 16 == 0
            and (residual is None or _bf16_rows_ok(residual))
        )
        if use_flint_hip:
            if residual is None:
                out = torch.empty_like(x)
                torch.ops.strix.flint_rms_norm_bf16(out, x, w, None, eps)
                return out, x
            torch.ops.strix.flint_rms_norm_bf16(x, x, w, residual, eps)
            return x, residual
        if hasattr(torch.ops, "_C"):
            if residual is None and hasattr(torch.ops._C, "rms_norm"):
                out = torch.empty_like(x)
                torch.ops._C.rms_norm(out, x, w, eps)
                return out, x
            if residual is not None and hasattr(torch.ops._C, "fused_add_rms_norm"):
                torch.ops._C.fused_add_rms_norm(x, residual, w, eps)
                return x, residual
    if residual is None:
        return norm(x), x
    return norm(x, residual)


def _fast_silu_and_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """Invoke ``strix::flint_silu_and_mul_bf16`` directly when eligible."""
    if (
        not disabled("flint_silu_mul")
        and _bf16_rows_ok(gate_up)
        and gate_up.shape[1] % 2 == 0
        and hasattr(torch.ops.strix, "flint_silu_and_mul_bf16")
    ):
        out = torch.empty(
            (gate_up.shape[0], gate_up.shape[1] // 2),
            dtype=gate_up.dtype,
            device=gate_up.device,
        )
        torch.ops.strix.flint_silu_and_mul_bf16(out, gate_up)
        return out
    from vllm.models.flint.ops.norm import silu_and_mul

    return silu_and_mul(gate_up)


def _gpu_linear_into(mod, kind: str, x: torch.Tensor, dst: torch.Tensor) -> None:
    """Compute ``mod(x)`` on GPU and store the result into ``dst``."""
    if kind == "bf16":
        torch.mm(x, mod.weight.t(), out=dst)
        return
    y, _ = mod(x)
    dst.copy_(y)


class _State:
    rt: ClassVar[object | None] = None
    failed: ClassVar[bool] = False
    k: ClassVar[int] = 0
    sizes: ClassVar[tuple[int, ...]] = ()
    qkv_layers: ClassVar[dict[int, LinearPlan]] = {}
    o_proj_layers: ClassVar[dict[int, LinearPlan]] = {}
    mlp_layers: ClassVar[dict[int, LinearPlan]] = {}
    shared_up: ClassVar[dict[int, LinearPlan]] = {}
    shared_dn: ClassVar[dict[int, LinearPlan]] = {}
    has_split: ClassVar[bool] = False
    wake_lid: ClassVar[int] = 0
    wake_x: ClassVar[torch.Tensor | None] = None
    side_stream: ClassVar[torch.cuda.Stream | None] = None
    keepalive: ClassVar[bool] = False
    last_time: ClassVar[float] = 0.0
    first_layer: ClassVar[int] = 0
    bank: ClassVar[int] = 0
    kicks: ClassVar[int] = 0
    want_ms: ClassVar[float] = 0.0
    slow: ClassVar[float] = 1.0
    fused_ok: ClassVar[bool] = False
    hadamard: ClassVar[int] = 0


_ORIG_FORWARD = None


def _failed() -> bool:
    return _State.failed


def _warm(rt, lids: list[int], sizes: tuple[int, ...], k: int) -> None:
    if not lids:
        return
    lid = lids[0]
    xz = torch.zeros((max(sizes), k), dtype=torch.bfloat16, device="cuda")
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
        log.info("libstrix: npu prefill off (Flint): %s", why_util)
        return
    why = npu.unavailable()
    if why is not None:
        _State.failed = True
        log.warning("libstrix: npu prefill off (Flint): %s", why)
        return
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() != 1:
            _State.failed = True
            log.info("libstrix: npu prefill off (Flint): requires TP=1")
            return
    except Exception:  # noqa: BLE001
        pass

    want = targets()
    plan = plan_layers(model, want=want)
    if plan is None or plan.empty:
        _State.failed = True
        k_cfg = int(getattr(getattr(model, "config", None), "hidden_size", 0) or 0)
        log.info(
            "libstrix: npu prefill off (Flint): no eligible layers (hidden_size=%d)",
            k_cfg,
        )
        return

    k = plan.k
    sizes = tuple(sorted(set(_SIZES)))
    if not sizes:
        _State.failed = True
        return

    req_had = hadamard_mode()
    if req_had >= 2 and (k % 128 == 0) and hasattr(torch.ops.strix, "rht2_bf16"):
        had_mode = 2
    elif req_had >= 1 and (k % 128 == 0) and hasattr(torch.ops.strix, "hadamard128"):
        had_mode = 1
    else:
        had_mode = 0

    pci = npu.pci()
    rt = None
    try:
        def _rot_w(w: torch.Tensor) -> torch.Tensor:
            wc = w.detach().contiguous()
            if had_mode == 0:
                return wc
            return _rotate(wc, had_mode)

        def _stream_layers():
            # Stream one projection at a time so startup profile_run does not
            # materialize all 49 dequantized BF16 layers in GPU memory at once.
            for entry in plan.qkv:
                w = npu.extract_bf16_rows(entry.mod, entry.kind)
                yield (entry.lid, npu.GDN_IN, _rot_w(w))
            for entry in plan.mlp:
                w = npu.extract_bf16_rows(entry.mod, entry.kind)
                yield (entry.lid, npu.GDN_IN, _rot_w(w))
            for entry in plan.shared_up:
                w = npu.extract_bf16_rows(entry.mod, entry.kind)
                yield (entry.lid, npu.GDN_IN, _rot_w(w))
            for entry in plan.shared_dn:
                w = npu.extract_bf16_rows(entry.mod, entry.kind)
                for c, chunk in enumerate(slice_k_chunks(w, k)):
                    yield (entry.lid + c, npu.GDN_IN, _rot_w(chunk))
            for entry in plan.o_proj:
                w = npu.extract_bf16_rows(entry.mod, entry.kind)
                for c, chunk in enumerate(slice_k_chunks(w, k)):
                    yield (entry.lid + c, npu.GDN_IN, _rot_w(chunk))

        rt = npu.NpuRuntime.open(
            max(sizes),
            _stream_layers(),
            pci,
            banks=_BANKS,
            keepalive_ms=_KEEPALIVE_MS,
            k=k,
        )
        sample_lids = (
            [e.lid for e in plan.qkv]
            or [e.lid for e in plan.shared_up]
            or [e.lid for e in plan.mlp]
            or [e.lid for e in plan.o_proj]
        )
        _warm(rt, sample_lids, sizes, k)
        keepalive = _KEEPALIVE_MS > 0 and rt.counters() != {}
        pinned = int(rt.pinned_bytes)
        npu.reserve_for_kv_sizing(pinned)

        _State.rt = rt
        _State.k = k
        _State.sizes = sizes
        _State.qkv_layers = {e.layer_idx: e for e in plan.qkv}
        _State.o_proj_layers = {e.layer_idx: e for e in plan.o_proj}
        _State.mlp_layers = {e.layer_idx: e for e in plan.mlp}
        _State.shared_up = {e.layer_idx: e for e in plan.shared_up}
        _State.shared_dn = {e.layer_idx: e for e in plan.shared_dn}
        _State.has_split = bool(plan.qkv or plan.o_proj or plan.mlp)
        _State.wake_lid = sample_lids[0]
        _State.wake_x = torch.zeros((sizes[0], k), dtype=torch.bfloat16, device="cuda")
        _State.side_stream = torch.cuda.Stream(priority=-1)
        _State.keepalive = keepalive
        _State.last_time = time.monotonic()
        _State.hadamard = had_mode
        _State.fused_ok = (
            npu.fused_epilogue()
            and hasattr(strix._C, "npu_epilogue_fused_ok")
            and bool(strix._C.npu_epilogue_fused_ok("cuda"))
        )
        had_label = {0: "off", 1: "h128", 2: "rht2"}[had_mode]
        log.info(
            "libstrix: npu prefill on (Flint, K=%d): %d qkv, %d o_proj, %d mlp, "
            "%d shared_up, %d shared_down (sizes=%s, banks=%d, from %d tokens, "
            "%.2f GiB pinned, keep-alive %s, fused_epi=%s, rot=%s)",
            k,
            len(plan.qkv),
            len(plan.o_proj),
            len(plan.mlp),
            len(plan.shared_up),
            len(plan.shared_dn),
            ",".join(map(str, sizes)),
            _BANKS,
            _MIN_TOKENS,
            pinned / 2**30,
            f"{_KEEPALIVE_MS} ms" if keepalive else "off",
            _State.fused_ok,
            had_label,
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        log.warning("libstrix: npu prefill off (Flint): %s", e)
        _State.rt = None
        npu.close_quietly(rt)


def _fail(what: str, err: Exception) -> None:
    _State.failed = True
    _logger().error("libstrix: npu prefill off (Flint) after %s: %s", what, err)
    rt = _State.rt
    _State.rt = None
    npu.close_quietly(rt)


def _count_kick(lid: int, rows: int) -> None:
    rt = _State.rt
    panels = rt.panels.get((lid, npu.GDN_IN), _PANELS)
    r_pad = (
        (rows + npu.ROW_GRANULARITY - 1) // npu.ROW_GRANULARITY
    ) * npu.ROW_GRANULARITY
    _State.kicks += 1
    _State.want_ms += (panels / _PANELS) * (_BUSY_FIXED + _BUSY_ROW * r_pad)


def _kick(lid: int, x: torch.Tensor, rows: int) -> tuple[int, int] | None:
    rt = _State.rt
    if rt is None:
        return None
    bank = _State.bank
    x_in = _rotate(x, _State.hadamard) if _State.hadamard else x
    try:
        seq = rt.kick(lid, npu.GDN_IN, x_in, bank, rows)
    except RuntimeError as e:
        _fail("a refused kick", e)
        return None
    _State.bank = (bank + 1) % rt.banks
    _count_kick(lid, rows)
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


def _event() -> torch.cuda.Event:
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


def _maybe_wake(n: int) -> bool:
    _State.first_layer = 0
    if _State.keepalive or (time.monotonic() - _State.last_time) < _COLD_AFTER:
        return True
    rt = _State.rt
    bank = _State.bank
    try:
        seq = rt.kick(_State.wake_lid, npu.GDN_IN, _State.wake_x, bank, None)
    except RuntimeError as e:
        _fail("a failed wake kick", e)
        return False
    _State.bank = (bank + 1) % rt.banks
    with torch.cuda.stream(_State.side_stream):
        rt.wait(seq, bank)
        rt.retire(seq, bank)
    _State.first_layer = int(math.ceil(_WAKE_MS / (_LAYER_MS_PER_ROW * max(n, 1))))
    return True


def _rows_ok(x: torch.Tensor, k: int) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.shape[1] == k
        and x.is_contiguous()
    )


def _split_project(
    entry: LinearPlan,
    x: torch.Tensor,
    s: int,
    prog: int,
    stats_sites: list | None,
    site_kind: str,
) -> torch.Tensor | None:
    """Single-chunk row-split projection: GPU runs ``x[:n-s]``, NPU runs ``x[n-s:]``."""
    n = int(x.shape[0])
    if s <= 0 or s > n or prog <= 0:
        return None
    rt = _State.rt
    r = n - s
    kicked = _kick(entry.lid, x[r:], prog)
    if kicked is None:
        return None
    seq, bank = kicked
    waited = False
    try:
        out = torch.empty((n, entry.n_out), dtype=x.dtype, device=x.device)
        ev0 = _event() if stats_sites is not None else None
        if r > 0:
            _gpu_linear_into(entry.mod, entry.kind, x[:r], out[:r])
        ev1 = _event() if stats_sites is not None else None
        if stats_sites is not None:
            rt.wait(seq, bank)
            waited = True
            ev2 = _event()
        else:
            ev2 = None
        rt.result_into(
            seq,
            [(out[r:], 0, entry.n_out)],
            bank,
            accumulate=False,
            wait=(stats_sites is None),
        )
        waited = True
        ev3 = _event() if stats_sites is not None else None
    except BaseException:
        _abort_bank(rt, seq, bank, waited=waited)
        raise
    rt.retire(seq, bank)
    if stats_sites is not None:
        stats_sites.append((site_kind, entry.layer_idx, n, s, ev0, ev1, ev2, ev3))
    return out


def _split_project_multi_k(
    entry: LinearPlan,
    x: torch.Tensor,
    s: int,
    prog: int,
    k: int,
    stats_sites: list | None,
    site_kind: str,
) -> torch.Tensor | None:
    """Multi-chunk K row-split projection (e.g. 2-chunk ``o_proj`` ``2048 x 4096``)."""
    n = int(x.shape[0])
    if s <= 0 or s > n or prog <= 0:
        return None
    if entry.n_chunks == 1 and entry.k_in == k:
        return _split_project(entry, x, s, prog, stats_sites, site_kind)
    rt = _State.rt
    r = n - s
    x_chunks = slice_k_chunks(x[r:], k)
    kicked_chunks: list[tuple[int, int]] = []
    for c, x_c in enumerate(x_chunks):
        kicked = _kick(entry.lid + c, x_c, prog)
        if kicked is None:
            for seq_prev, bank_prev in kicked_chunks:
                _abort_bank(rt, seq_prev, bank_prev, waited=False)
            return None
        kicked_chunks.append(kicked)

    waited: set[int] = set()
    try:
        out = torch.empty((n, entry.n_out), dtype=x.dtype, device=x.device)
        ev0 = _event() if stats_sites is not None else None
        if r > 0:
            _gpu_linear_into(entry.mod, entry.kind, x[:r], out[:r])
        ev1 = _event() if stats_sites is not None else None
        for seq, bank in kicked_chunks:
            rt.wait(seq, bank)
            waited.add(bank)
        ev2 = _event() if stats_sites is not None else None
        if _State.fused_ok and len(kicked_chunks) > 1 and not rt.diag_active():
            info = rt.info(npu.GDN_IN, prog)
            c_ptrs, c_lens, pitches, shifts, a_scales, b_scales = (
                [],
                [],
                [],
                [],
                [],
                [],
            )
            for c, (_seq, bank) in enumerate(kicked_chunks):
                c_ptr, c_len = rt.c[bank][npu.GDN_IN]
                c_ptrs.append(c_ptr)
                c_lens.append(c_len)
                pitches.append(info.pitch)
                shifts.append(rt.shift_of(entry.lid + c, npu.GDN_IN))
                a_scales.append(rt.a_scale[bank])
                b_scales.append(rt.b_scale[(entry.lid + c, npu.GDN_IN)])
            torch.ops.strix.npu_chain_epilogue_fused(
                c_ptrs,
                c_lens,
                pitches,
                shifts,
                a_scales,
                b_scales,
                [out[r:]],
                [0, s, entry.n_out, 0, 0, 0, len(kicked_chunks)],
                0.0,
            )
        else:
            for c, (seq, bank) in enumerate(kicked_chunks):
                rt.result_into(
                    seq,
                    [(out[r:], 0, entry.n_out)],
                    bank,
                    accumulate=(c > 0),
                    wait=False,
                )
        ev3 = _event() if stats_sites is not None else None
    except BaseException:
        for seq, bank in kicked_chunks:
            _abort_bank(rt, seq, bank, waited=(bank in waited))
        raise
    for seq, bank in kicked_chunks:
        rt.retire(seq, bank)
    if stats_sites is not None:
        stats_sites.append((site_kind, entry.layer_idx, n, s, ev0, ev1, ev2, ev3))
    return out


def _epilogue_chunks(
    rt,
    lid: int,
    prog: int,
    n_out: int,
    chunks: list[tuple[int, int, int, int]],
    out: torch.Tensor,
    accumulate: bool = False,
) -> None:
    if _State.fused_ok and len(chunks) > 1 and not rt.diag_active():
        info = rt.info(npu.GDN_IN, prog)
        b_scale = rt.b_scale[(lid, npu.GDN_IN)]
        l_shift = rt.shift_of(lid, npu.GDN_IN)
        c_ptrs, c_lens, pitches, shifts, a_scales, b_scales, outs, tiles = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        acc_flag = 1 if accumulate else 0
        for i, (lo, hi, _seq, bank) in enumerate(chunks):
            c_ptr, c_len = rt.c[bank][npu.GDN_IN]
            c_ptrs.append(c_ptr)
            c_lens.append(c_len)
            pitches.append(info.pitch)
            shifts.append(l_shift)
            a_scales.append(rt.a_scale[bank])
            b_scales.append(b_scale)
            outs.append(out[lo:hi])
            tiles.extend([i, hi - lo, n_out, 0, acc_flag, i, 1])
        torch.ops.strix.npu_chain_epilogue_fused(
            c_ptrs,
            c_lens,
            pitches,
            shifts,
            a_scales,
            b_scales,
            outs,
            tiles,
            0.0,
        )
    else:
        for lo, hi, seq, bank in chunks:
            rt.result_into(
                seq,
                [(out[lo:hi], 0, n_out)],
                bank,
                accumulate=accumulate,
                wait=False,
            )


def _kick_chunks(
    lid: int, x: torch.Tensor, prog: int, max_chunks: int
) -> list[tuple[int, int, int, int]]:
    n = int(x.shape[0])
    want = min(max_chunks, (n + prog - 1) // prog)
    chunks: list[tuple[int, int, int, int]] = []
    for c in range(want):
        lo = c * prog
        hi = min(n, (c + 1) * prog)
        kicked = _kick(lid, x[lo:hi], prog)
        if kicked is None:
            for _lo, _hi, seq, bank in chunks:
                _abort_bank(_State.rt, seq, bank, waited=False)
            return []
        seq, bank = kicked
        chunks.append((lo, hi, seq, bank))
    return chunks


def _start_shared_up_on_side(
    up_lid: int,
    x: torch.Tensor,
    prog: int,
) -> tuple[torch.cuda.Event, list[tuple[int, int, int, int]]] | None:
    """Kick the first slab (up to ``rt.banks`` chunks) of ``shared_expert.gate_up_proj``
    on ``side_stream(priority=-1)`` WITHOUT waiting or reusing banks, so the main
    CPU thread immediately queues GPU routed MoE."""
    rt = _State.rt
    side = _State.side_stream
    ev_in = torch.cuda.Event()
    ev_in.record(torch.cuda.current_stream())
    x.record_stream(side)
    with torch.cuda.stream(side):
        side.wait_event(ev_in)
        n = int(x.shape[0])
        slab1 = min(n, prog * rt.banks)
        up_chunks = _kick_chunks(up_lid, x[:slab1], prog, rt.banks)
        if not up_chunks:
            return None
    return ev_in, up_chunks


def _finish_shared_both_on_side(
    up_entry: LinearPlan,
    dn_entry: LinearPlan,
    x: torch.Tensor,
    prog: int,
    k: int,
    first_chunks: list[tuple[int, int, int, int]],
) -> tuple[torch.Tensor | None, torch.cuda.Event | None]:
    """Complete ``shared_expert.gate_up_proj -> silu_and_mul -> shared_expert.down_proj``
    on high-priority ``side_stream`` while the GPU runs routed MoE on the main stream."""
    rt = _State.rt
    side = _State.side_stream
    n = int(x.shape[0])
    out = torch.empty((n, dn_entry.n_out), dtype=x.dtype, device=x.device)
    out.record_stream(side)
    with torch.cuda.stream(side):
        up_out = torch.empty((n, up_entry.n_out), dtype=x.dtype, device=x.device)
        waited: set[int] = set()
        try:
            for _lo, _hi, seq, bank in first_chunks:
                rt.wait(seq, bank)
                waited.add(bank)
            _epilogue_chunks(
                rt,
                up_entry.lid,
                prog,
                up_entry.n_out,
                first_chunks,
                up_out,
                accumulate=False,
            )
        except BaseException:
            for _lo, _hi, seq, bank in first_chunks:
                _abort_bank(rt, seq, bank, waited=(bank in waited))
            raise
        for _lo, _hi, seq, bank in first_chunks:
            rt.retire(seq, bank)

        slab_step = prog * rt.banks
        for slab0 in range(slab_step, n, slab_step):
            slab1 = min(n, slab0 + slab_step)
            up_chunks = _kick_chunks(up_entry.lid, x[slab0:slab1], prog, rt.banks)
            if not up_chunks:
                return None, None
            waited = set()
            try:
                for _lo, _hi, seq, bank in up_chunks:
                    rt.wait(seq, bank)
                    waited.add(bank)
                _epilogue_chunks(
                    rt,
                    up_entry.lid,
                    prog,
                    up_entry.n_out,
                    [
                        (slab0 + lo, slab0 + hi, seq, bank)
                        for lo, hi, seq, bank in up_chunks
                    ],
                    up_out,
                    accumulate=False,
                )
            except BaseException:
                for _lo, _hi, seq, bank in up_chunks:
                    _abort_bank(rt, seq, bank, waited=(bank in waited))
                raise
            for _lo, _hi, seq, bank in up_chunks:
                rt.retire(seq, bank)

        act = _fast_silu_and_mul(up_out)
        act_chunks = slice_k_chunks(act, k)

        if len(act_chunks) == 1:
            # Flint-1.1 shared_expert intermediate = 1024 <= K = 2048: single
            # zero-padded chunk, batched up to rt.banks row slabs at a time.
            a_pad = act_chunks[0]
            for slab0 in range(0, n, slab_step):
                slab1 = min(n, slab0 + slab_step)
                dn_chunks = _kick_chunks(
                    dn_entry.lid, a_pad[slab0:slab1], prog, rt.banks
                )
                if not dn_chunks:
                    return None, None
                waited = set()
                try:
                    for _lo, _hi, seq, bank in dn_chunks:
                        rt.wait(seq, bank)
                        waited.add(bank)
                    _epilogue_chunks(
                        rt,
                        dn_entry.lid,
                        prog,
                        dn_entry.n_out,
                        [
                            (slab0 + lo, slab0 + hi, seq, bank)
                            for lo, hi, seq, bank in dn_chunks
                        ],
                        out,
                        accumulate=False,
                    )
                except BaseException:
                    for _lo, _hi, seq, bank in dn_chunks:
                        _abort_bank(rt, seq, bank, waited=(bank in waited))
                    raise
                for _lo, _hi, seq, bank in dn_chunks:
                    rt.retire(seq, bank)
        else:
            # Multi-chunk shared_down (e.g. if a Flint variant has I_shared > K).
            for slab0 in range(0, n, prog):
                slab1 = min(n, slab0 + prog)
                kicked_dn: list[tuple[int, int]] = []
                for c, a_c in enumerate(act_chunks):
                    kc = _kick(dn_entry.lid + c, a_c[slab0:slab1], prog)
                    if kc is None:
                        for seq_p, bank_p in kicked_dn:
                            _abort_bank(rt, seq_p, bank_p, waited=False)
                        return None, None
                    kicked_dn.append(kc)
                waited = set()
                try:
                    for seq, bank in kicked_dn:
                        rt.wait(seq, bank)
                        waited.add(bank)
                    if _State.fused_ok and not rt.diag_active():
                        info = rt.info(npu.GDN_IN, prog)
                        c_ptrs, c_lens, pitches, shifts, a_scales, b_scales = (
                            [],
                            [],
                            [],
                            [],
                            [],
                            [],
                        )
                        for c, (_seq, bank) in enumerate(kicked_dn):
                            c_ptr, c_len = rt.c[bank][npu.GDN_IN]
                            c_ptrs.append(c_ptr)
                            c_lens.append(c_len)
                            pitches.append(info.pitch)
                            shifts.append(rt.shift_of(dn_entry.lid + c, npu.GDN_IN))
                            a_scales.append(rt.a_scale[bank])
                            b_scales.append(rt.b_scale[(dn_entry.lid + c, npu.GDN_IN)])
                        torch.ops.strix.npu_chain_epilogue_fused(
                            c_ptrs,
                            c_lens,
                            pitches,
                            shifts,
                            a_scales,
                            b_scales,
                            [out[slab0:slab1]],
                            [0, slab1 - slab0, dn_entry.n_out, 0, 0, 0, len(kicked_dn)],
                            0.0,
                        )
                    else:
                        for c, (seq, bank) in enumerate(kicked_dn):
                            rt.result_into(
                                seq,
                                [(out[slab0:slab1], 0, dn_entry.n_out)],
                                bank,
                                accumulate=(c > 0),
                                wait=False,
                            )
                except BaseException:
                    for seq, bank in kicked_dn:
                        _abort_bank(rt, seq, bank, waited=(bank in waited))
                    raise
                for seq, bank in kicked_dn:
                    rt.retire(seq, bank)

        ev_done = torch.cuda.Event()
        ev_done.record(side)
    out.record_stream(torch.cuda.current_stream())
    return out, ev_done


def _finish_shared_up_only(
    up_entry: LinearPlan,
    dn_mod,
    x: torch.Tensor,
    prog: int,
    chunks: list[tuple[int, int, int, int]],
    ev0: torch.cuda.Event | None,
    stats_sites: list | None,
) -> torch.Tensor:
    rt = _State.rt
    n = int(x.shape[0])
    done = chunks[-1][1]
    up_out = torch.empty((n, up_entry.n_out), dtype=x.dtype, device=x.device)
    waited: set[int] = set()
    try:
        if done < n:
            _gpu_linear_into(up_entry.mod, up_entry.kind, x[done:], up_out[done:])
        ev1 = _event() if stats_sites is not None else None
        for _lo, _hi, seq, bank in chunks:
            rt.wait(seq, bank)
            waited.add(bank)
        ev2 = _event() if stats_sites is not None else None
        _epilogue_chunks(
            rt,
            up_entry.lid,
            prog,
            up_entry.n_out,
            chunks,
            up_out,
            accumulate=False,
        )
        ev3 = _event() if stats_sites is not None else None
    except BaseException:
        for _lo, _hi, seq, bank in chunks:
            _abort_bank(rt, seq, bank, waited=(bank in waited))
        raise
    for _lo, _hi, seq, bank in chunks:
        rt.retire(seq, bank)
    if stats_sites is not None:
        stats_sites.append(
            ("shared_up", up_entry.layer_idx, n, done, ev0, ev1, ev2, ev3)
        )
    act = _fast_silu_and_mul(up_out)
    out, _ = dn_mod(act)
    return out


def _run_routed_only(moe, hidden_states: torch.Tensor) -> torch.Tensor:
    """Execute FlintSparseMoeBlock's routed experts without running shared_expert."""
    experts = moe.experts
    router_logits, _ = moe.gate(hidden_states)
    experts.routed_experts._ensure_moe_quant_config_init()
    if experts.routed_experts.quant_method.is_monolithic:
        prepared = experts.router.prepare_monolithic_logits(router_logits)
        routed = experts.routed_experts.forward_monolithic(
            x=hidden_states,
            router_logits=prepared,
            input_ids=None,
            x_scale=None,
        )
    else:
        topk_weights, topk_ids = experts.router.select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            topk_indices_dtype=experts._quant_method.topk_indices_dtype,
        )
        routed = experts.routed_experts.forward_modular(
            x=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )
    _, routed = experts._maybe_apply_routed_scale_to_output(None, routed)
    return routed


def _write_stats(
    rt,
    stats_vec: list[int],
    n: int,
    wall_ms: float,
    prog: int,
    split_s: int,
    stats_sites: list,
    stats_path: str | None = None,
) -> None:
    path = _STATS if stats_path is None else stats_path
    if not path:
        return
    i = 3 * npu.GDN_IN
    sites_json = []
    for skind, lidx, rows, npu_rows, ev0, ev1, ev2, ev3 in stats_sites:
        sites_json.append(
            {
                "kind": skind,
                "layer": lidx,
                "n": rows,
                "npu_rows": npu_rows,
                "window_ms": round(ev0.elapsed_time(ev1), 3),
                "stall_ms": round(ev1.elapsed_time(ev2), 3),
                "epilogue_ms": round(ev2.elapsed_time(ev3), 3),
            }
        )
    rec = {
        "n": int(n),
        "wall_ms": round(wall_ms, 2),
        "prog": int(prog),
        "split_s": int(split_s),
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


def _npu_forward(
    inner,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors=None,
    inputs_embeds: torch.Tensor | None = None,
):
    from vllm.models.flint import model as flint_model_mod

    t0 = time.perf_counter()
    rt = _State.rt
    n = int(positions.shape[-1])
    k = _State.k
    rt.take_stats()
    _State.kicks = 0
    _State.want_ms = 0.0
    stats_sites = [] if _STATS else None

    split_s, prog = _pick_step_rows(
        n,
        _State.sizes,
        _State.has_split,
        _RATIO * _State.slow,
        _LAT,
        rt.banks,
    )
    if prog <= 0 or not _maybe_wake(n):
        return None

    if intermediate_tensors is not None:
        hidden_states = intermediate_tensors["hidden_states"]
        residual = intermediate_tensors["residual"]
    else:
        hidden_states = (
            inputs_embeds
            if inputs_embeds is not None
            else inner.embed_input_ids(input_ids)
        )
        residual = None

    # Speculative drafts (Flint-DFlash2) read the residual stream after layers
    # named in aux_hidden_state_layers.
    aux_hidden_states: list[torch.Tensor] = []
    inner._maybe_add_hidden_state(
        aux_hidden_states, inner.start_layer, hidden_states, residual
    )

    for idx in range(inner.start_layer, inner.end_layer):
        layer = inner.layers[idx]
        hidden_states, residual = _fast_rms_norm(
            layer.input_layernorm, hidden_states, residual
        )

        ready = idx >= _State.first_layer and not _failed()

        # --- Attention (qkv_proj + qk_norm_rope + attn + o_proj) ---
        attn = layer.self_attn
        qkv_entry = _State.qkv_layers.get(idx)
        o_entry = _State.o_proj_layers.get(idx)
        if getattr(attn, "fused_cache", False) or (
            qkv_entry is None and o_entry is None
        ):
            hidden_states = attn(positions, hidden_states)
        else:
            if (
                ready
                and qkv_entry is not None
                and split_s > 0
                and _rows_ok(hidden_states, k)
            ):
                qkv = _split_project(
                    qkv_entry, hidden_states, split_s, prog, stats_sites, "qkv"
                )
            else:
                qkv = None
            if qkv is None:
                qkv, _ = attn.qkv_proj(hidden_states)

            q = flint_model_mod.qk_norm_rope_cache(
                qkv,
                positions,
                attn.q_norm.weight,
                attn.k_norm.weight,
                attn.q_norm.variance_epsilon,
                attn._cos_sin(),
                None,
                None,
                None,
                attn.num_heads,
                attn.num_kv_heads,
                attn.head_dim,
            )
            _, k_t, v_t = qkv.split(
                [attn.q_size, attn.kv_size, attn.kv_size], dim=-1
            )
            attn_out = attn.attn(q, k_t, v_t)

            ready = idx >= _State.first_layer and not _failed()
            if ready and o_entry is not None and split_s > 0:
                attn_2d = attn_out if attn_out.dim() == 2 else attn_out.reshape(n, -1)
                if _rows_ok(attn_2d, o_entry.k_in):
                    o_out = _split_project_multi_k(
                        o_entry, attn_2d, split_s, prog, k, stats_sites, "o_proj"
                    )
                else:
                    o_out = None
            else:
                o_out = None
            if o_out is None:
                o_out, _ = attn.o_proj(attn_out)
            hidden_states = o_out

        # --- Post-attention norm ---
        hidden_states, residual = _fast_rms_norm(
            layer.post_attention_layernorm, hidden_states, residual
        )

        # --- MLP / Sparse MoE ---
        ready = idx >= _State.first_layer and not _failed()
        mlp = layer.mlp
        mlp_entry = _State.mlp_layers.get(idx)
        up_entry = _State.shared_up.get(idx)

        if mlp_entry is not None:
            if ready and split_s > 0 and _rows_ok(hidden_states, k):
                gate_up = _split_project(
                    mlp_entry, hidden_states, split_s, prog, stats_sites, "mlp"
                )
                if gate_up is not None:
                    act = _fast_silu_and_mul(gate_up)
                    hidden_states, _ = mlp.down_proj(act)
                else:
                    hidden_states = mlp(hidden_states)
            else:
                hidden_states = mlp(hidden_states)
        elif up_entry is not None:
            if ready and _rows_ok(hidden_states, k):
                dn_entry = _State.shared_dn.get(idx)
                if dn_entry is not None:
                    started = _start_shared_up_on_side(
                        up_entry.lid, hidden_states, prog
                    )
                    if started is not None:
                        _ev_in, first_chunks = started
                        ev_r0 = _event() if stats_sites is not None else None
                        try:
                            routed = _run_routed_only(mlp, hidden_states)
                        except BaseException:
                            with torch.cuda.stream(_State.side_stream):
                                for _lo, _hi, seq, bank in first_chunks:
                                    _abort_bank(rt, seq, bank, waited=False)
                            raise
                        ev_r1 = _event() if stats_sites is not None else None
                        shared_out, ev_done = _finish_shared_both_on_side(
                            up_entry, dn_entry, hidden_states, prog, k, first_chunks
                        )
                        if ev_done is not None and shared_out is not None:
                            torch.cuda.current_stream().wait_event(ev_done)
                            ev_r2 = _event() if stats_sites is not None else None
                            routed.add_(shared_out)
                            hidden_states = routed
                            if stats_sites is not None:
                                stats_sites.append(
                                    (
                                        "shared_both",
                                        idx,
                                        n,
                                        n,
                                        ev_r0,
                                        ev_r1,
                                        ev_r2,
                                        _event(),
                                    )
                                )
                        else:
                            hidden_states = routed + mlp.shared_expert(hidden_states)
                    else:
                        hidden_states = mlp(hidden_states)
                else:
                    ev0 = _event() if stats_sites is not None else None
                    up_chunks = _kick_chunks(
                        up_entry.lid, hidden_states, prog, rt.banks
                    )
                    if up_chunks:
                        try:
                            routed = _run_routed_only(mlp, hidden_states)
                        except BaseException:
                            for _lo, _hi, seq, bank in up_chunks:
                                _abort_bank(rt, seq, bank, waited=False)
                            raise
                        shared_out = _finish_shared_up_only(
                            up_entry,
                            mlp.shared_expert.down_proj,
                            hidden_states,
                            prog,
                            up_chunks,
                            ev0,
                            stats_sites,
                        )
                        routed.add_(shared_out)
                        hidden_states = routed
                    else:
                        hidden_states = mlp(hidden_states)
            else:
                hidden_states = mlp(hidden_states)
        else:
            hidden_states = mlp(hidden_states)

        inner._maybe_add_hidden_state(
            aux_hidden_states, idx + 1, hidden_states, residual
        )

    is_last_pp = inner.end_layer == len(inner.layers)
    if is_last_pp:
        hidden_states, _ = _fast_rms_norm(inner.norm, hidden_states, residual)

    if _State.rt is not None:
        torch.cuda.current_stream().synchronize()
        try:
            rt.check()
        except RuntimeError as e:
            _fail("a failed NPU chain", e)
            raise
        _State.last_time = time.monotonic()
        v = rt.take_stats()
        i = 3 * npu.GDN_IN
        if _State.kicks > 0 and _State.first_layer == 0:
            chains = v[i]
            busy_ms = v[i + 1] / 1e6
            if chains == _State.kicks and _State.want_ms > 0:
                _State.slow = min(
                    2.0,
                    max(0.7, 0.5 * _State.slow + 0.5 * (busy_ms / _State.want_ms)),
                )
        if stats_sites is not None:
            _write_stats(
                rt,
                v,
                n,
                (time.perf_counter() - t0) * 1e3,
                prog,
                split_s,
                stats_sites,
            )

    if not is_last_pp:
        from vllm.sequence import IntermediateTensors

        return IntermediateTensors(
            {"hidden_states": hidden_states, "residual": residual}
        )
    if aux_hidden_states:
        return hidden_states, aux_hidden_states
    return hidden_states


def forward(
    self,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors=None,
    inputs_embeds: torch.Tensor | None = None,
):
    n = int(positions.shape[-1])
    if (
        n >= _MIN_TOKENS
        and not _failed()
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        _open(self)
        # During startup profile_run (attn_metadata is None), let the original
        # forward run under the KV reservation so memory sizing sees the exact
        # same shapes plus the NPU pinned-RAM reserve.
        profile = (
            is_forward_context_available()
            and get_forward_context().attn_metadata is None
        )
        if _State.rt is not None and not _failed() and not profile:
            out = _npu_forward(
                self, input_ids, positions, intermediate_tensors, inputs_embeds
            )
            if out is not None:
                return out
    return _ORIG_FORWARD(
        self, input_ids, positions, intermediate_tensors, inputs_embeds
    )


def register() -> None:
    if not enabled():
        return
    try:
        from vllm.models.flint import model as fm
    except ImportError:
        return
    global _ORIG_FORWARD
    cls = fm.FlintModel
    if getattr(cls, "_strix_npu", False):
        return
    targets()  # validate STRIX_NPU_FLINT at startup
    hadamard_mode()  # validate STRIX_NPU_FLINT_HADAMARD at startup
    _ORIG_FORWARD = cls.forward
    cls.forward = npu.releases_kv_reserve(forward)
    cls._strix_npu = True
    _logger().info(
        "libstrix: npu prefill patch installed for Flint (%s)",
        "STRIX_ENABLE=npu" if npu.forced() else f"{npu.DEVICE} found",
    )
