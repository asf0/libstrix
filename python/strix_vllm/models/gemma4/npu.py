# SPDX-License-Identifier: GPL-3.0-only
"""Gemma-4 (31B Dense, 26B-A4B MoE, Bolt-E4B Dense) prefill on XDNA2 NPU.

Opt-in via ``STRIX_ENABLE=npu`` during hardware bring-up (``STRIX_DISABLE=npu``
always wins). Prefill steps with ``rows >= STRIX_NPU_MIN_TOKENS`` (default 1024)
outside CUDA-graph capture and without YOCO ``fast_prefill_enabled`` run eagerly
through the decoder layer loop, leaving ``Gemma4Model``'s
``@support_torch_compile`` graph and decode/verify CUDA graphs untouched.

Three Gemma-4 geometries are auto-detected from ``model.config``:

  * **Mode A — Dense 31B** (``H=5376 = 2*2688``, ``I=21504 = 8*2688``, non-MoE,
    no KV sharing): single ``GDN_IN`` runtime at ``k=2688, banks=2`` (exact
    0-pad fit for both ``gate_up_proj`` 2 chunks and ``down_proj`` 8 chunks).
    Column-splits ``mlp.gate_up_proj`` (``N_gu`` default 16800, 14 panels) with
    2 GPU ``K=2688`` chunks (``mm`` + ``addmm``), and column-splits
    ``mlp.down_proj`` (``N_dn`` default 2400, 2 panels; auto-on for quantized
    checkpoints, opt-in on BF16 via ``STRIX_NPU_GEMMA4=gate_up,down``) across 4
    waves of 2 chunks interleaved with 4 GPU ``K=5376`` chunks.
  * **Mode B — MoE 26B-A4B** (``H=2816``, ``I_dense=2112``, MoE): single
    ``GDN_IN`` runtime at ``k=2816, banks=3``. Column-splits ``self_attn.qkv_proj``
    (``N_qkv`` default 3600, 3 panels) on NPU+GPU, and chains 100% of
    ``mlp.gate_up_proj`` (4224 cols) -> ``gelu_tanh_and_mul`` -> 100% of
    ``mlp.down_proj`` (2816 cols, 1 chunk padded 2112->2816) ->
    ``post_feedforward_layernorm_1`` on high-priority ``side_stream`` completely
    hidden behind GPU ``router + experts + post_feedforward_layernorm_2``.
  * **Mode C — Dense Bolt-E4B** (``H=2560``, ``I=10240 = 4*2560``, non-MoE,
    KV-shared + PLE): single ``GDN_IN`` runtime at ``k=2560, banks=2``.
    Column-splits ``mlp.gate_up_proj`` (``N_gu`` default 9600, 1 chunk) and
    ``mlp.down_proj`` (``N_dn`` default 1200, 2 waves of 2 chunks; 4 waves for
    ``use_double_wide_mlp`` layers) while preserving PLE.

Supports ``bf16``, ``fp8`` (per-tensor, per-channel, or block-scaled),
``ct_w8g*`` (compressed-tensors W8A16), and ``ct_w4g*`` (compressed-tensors
W4A16 / GSQ-RCO v4).
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from itertools import islice
from typing import ClassVar

import strix
import torch
import torch.nn.functional as F

from strix_vllm import disabled, npu, npu_moe

_PANEL_COLS = 1200
_MAX_PITCH = 16800

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "1024")
_GU_MIN_TOKENS = int(os.environ.get("STRIX_NPU_GEMMA4_GU_MIN_TOKENS") or "1536")
_DOWN_MIN_TOKENS = int(os.environ.get("STRIX_NPU_GEMMA4_DOWN_MIN_TOKENS") or "1536")
_QKV_MIN_TOKENS = int(os.environ.get("STRIX_NPU_GEMMA4_QKV_MIN_TOKENS") or "1536")
_OPROJ_MIN_TOKENS = int(os.environ.get("STRIX_NPU_GEMMA4_OPROJ_MIN_TOKENS") or "1536")
_SIZES = npu.sizes("1024,2048,4096,8192")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")
_STATS = os.environ.get("STRIX_NPU_STATS") or ""
_DIAG_ON = int(os.environ.get("STRIX_NPU_DIAG") or "0") > 0


def hadamard_mode(
    raw: str | None = None, *, default_mode: int = 2
) -> int:
    """Parse ``STRIX_NPU_GEMMA4_HADAMARD`` (default ``2`` = ``rht2_bf16``, or
    ``1`` = ``hadamard128`` on checkpoints carrying baked ``_strix_hadamard128``
    weights; ``0`` = off)."""
    use = raw if raw is not None else os.environ.get("STRIX_NPU_GEMMA4_HADAMARD", "")
    use = use.strip()
    return int(use) if use else int(default_mode)


def gu_chunk_enabled(raw: str | None = None) -> bool:
    """Parse ``STRIX_NPU_GEMMA4_GU_CHUNK`` (default ``0`` = unchunked ``torch.mm``
    on GPU companion; ``1`` = chunked ``mm`` + ``addmm``)."""
    use = raw if raw is not None else os.environ.get("STRIX_NPU_GEMMA4_GU_CHUNK", "")
    use = use.strip()
    return (int(use) != 0) if use else False


# 2 = 2-pass rht2_bf16 (default), 1 = 1-pass hadamard128, 0 = off.
_HADAMARD_MODE = hadamard_mode()
_GU_CHUNK = gu_chunk_enabled()

_DEFAULT_TARGETS = "gate_up"
_VALID_TARGETS = frozenset(("gate_up", "down", "qkv", "o_proj"))

# Disjoint layer-id spaces inside the single GDN_IN runtime.
_GATEUP_ID = 0
_MAX_GU_CHUNKS = 8
_DOWN_ID = 10000
_MAX_DN_CHUNKS = 16
_QKV_ID = 20000
_MAX_QKV_CHUNKS = 4
_OPROJ_ID = 30000
_MAX_OPROJ_CHUNKS = 16


@dataclass(frozen=True)
class ModeSpec:
    """Detected Gemma-4 NPU geometry and default column-split parameters."""

    name: str
    hidden_size: int
    inter_size: int
    k_chunk: int
    banks: int
    gu_chunks: int
    gu_pad_k: int
    dn_chunks: int
    dn_waves: int
    dn_pad_k: int
    dn_gpu_chunks: int
    default_gu_cols: int
    default_dn_cols: int
    is_moe: bool


def targets(raw: str | None = None) -> frozenset[str]:
    """Parse ``STRIX_NPU_GEMMA4`` (default ``gate_up``; valid: ``gate_up``,
    ``down``, ``qkv``, ``o_proj``)."""
    use = raw if raw is not None else os.environ.get("STRIX_NPU_GEMMA4", "")
    if not use.strip():
        use = _DEFAULT_TARGETS
    names = {part.strip() for part in use.split(",") if part.strip()}
    bad = sorted(names - _VALID_TARGETS)
    if bad:
        raise ValueError(
            f"STRIX_NPU_GEMMA4: unknown {bad}; use gate_up, down, qkv, o_proj"
        )
    return frozenset(names)


def enabled() -> bool:
    """Auto-enabled for verified Gemma-4 modes (``dense_e4b``, ``dense_31b``,
    and ``moe_26b``) where the NPU is usable. ``STRIX_DISABLE=npu`` always wins."""
    return not disabled("npu") and (npu.forced() or npu.unavailable() is None)


def _logger() -> logging.Logger:
    return logging.getLogger(f"vllm.{__name__}")


def _text_config(config):
    return getattr(config, "text_config", config)


def gu_chunk_plan(k_full: int, k_chunk: int) -> tuple[int, int]:
    """Return ``(n_chunks, pad_k)`` for a ``gate_up_proj`` of input width ``k_full``."""
    if k_full <= 0 or k_chunk <= 0:
        raise ValueError(f"invalid gu_chunk_plan: k_full={k_full}, k_chunk={k_chunk}")
    n_chunks = (k_full + k_chunk - 1) // k_chunk
    pad_k = n_chunks * k_chunk - k_full
    return n_chunks, pad_k


def down_chunk_plan(k_full: int, k_chunk: int, banks: int) -> tuple[int, int, int, int]:
    """Return ``(n_chunks, n_waves, pad_k, gpu_chunks)`` for multi-wave K projections."""
    if k_full <= 0 or k_chunk <= 0 or banks <= 0:
        raise ValueError(
            f"invalid down_chunk_plan: k_full={k_full}, k_chunk={k_chunk}, banks={banks}"
        )
    n_chunks = (k_full + k_chunk - 1) // k_chunk
    n_waves = (n_chunks + banks - 1) // banks
    pad_k = n_chunks * k_chunk - k_full
    gpu_chunks = n_waves if k_full % n_waves == 0 else 1
    return n_chunks, n_waves, pad_k, gpu_chunks


def native_chunk_k(k_in: int, k_chunk: int) -> int:
    """Pick the best native NPU K width (multiple of 128 in 512..3200) for a
    projection of width ``k_in`` inside a single-context runtime with default
    width ``k_chunk`` (zero hardware context switches across widths)."""
    if k_in <= 0 or k_in % k_chunk == 0:
        return k_chunk
    if k_in < k_chunk:
        k_nat = max(npu.K_MIN, ((k_in + 127) // 128) * 128)
        if npu.valid_k(k_nat) and k_nat < k_chunk:
            return k_nat
        return k_chunk
    for cand in range(min(k_chunk, npu.K_MAX), npu.K_MIN - 1, -128):
        if npu.valid_k(cand) and k_in % cand == 0:
            return cand
    return k_chunk


def detect_mode(config) -> ModeSpec | None:
    """Auto-detect Gemma-4 NPU execution mode from an HF/vLLM config."""
    if config is None:
        return None
    cfg = _text_config(config)
    h = int(getattr(cfg, "hidden_size", 0) or 0)
    inter = int(getattr(cfg, "intermediate_size", 0) or 0)
    is_moe = (
        getattr(cfg, "num_experts", None) is not None
        or bool(getattr(cfg, "enable_moe_block", False))
    )
    num_kv_shared = int(getattr(cfg, "num_kv_shared_layers", 0) or 0)

    # Mode A: Gemma-4 Dense 31B (H=5376 = 2*2688, I=21504 = 8*2688, non-MoE, no KV sharing).
    if not is_moe and h == 5376 and inter == 21504 and num_kv_shared == 0:
        return ModeSpec(
            name="dense_31b",
            hidden_size=5376,
            inter_size=21504,
            k_chunk=2688,
            banks=2,
            gu_chunks=2,
            gu_pad_k=0,
            dn_chunks=8,
            dn_waves=4,
            dn_pad_k=0,
            dn_gpu_chunks=4,
            default_gu_cols=16800,
            default_dn_cols=2400,
            is_moe=False,
        )

    # Mode B: Gemma-4 MoE 26B-A4B (H=2816, I_dense=2112, MoE).
    if is_moe and h == 2816 and inter == 2112:
        return ModeSpec(
            name="moe_26b",
            hidden_size=2816,
            inter_size=2112,
            k_chunk=2816,
            banks=3,
            gu_chunks=1,
            gu_pad_k=0,
            dn_chunks=1,
            dn_waves=1,
            dn_pad_k=704,
            dn_gpu_chunks=1,
            default_gu_cols=4224,
            default_dn_cols=2816,
            is_moe=True,
        )

    # Mode C: Gemma-4 Dense Bolt-E4B (H=2560, I=10240 = 4*2560, non-MoE).
    if not is_moe and h == 2560 and inter == 10240:
        return ModeSpec(
            name="dense_e4b",
            hidden_size=2560,
            inter_size=10240,
            k_chunk=2560,
            banks=2,
            gu_chunks=1,
            gu_pad_k=0,
            dn_chunks=4,
            dn_waves=2,
            dn_pad_k=0,
            dn_gpu_chunks=2,
            default_gu_cols=9600,
            default_dn_cols=1200,
            is_moe=False,
        )

    return None


def resolve_npu_cols(
    mode: ModeSpec,
    gu_env: str | None = None,
    dn_env: str | None = None,
    *,
    quantized: bool = False,
) -> tuple[int, int]:
    """Resolve and validate ``(n_gu_cols, n_dn_cols)`` for ``mode``."""
    raw_gu = (
        gu_env
        if gu_env is not None
        else os.environ.get("STRIX_NPU_GEMMA4_GU_COLS", "")
    ).strip()
    raw_dn = (
        dn_env
        if dn_env is not None
        else os.environ.get("STRIX_NPU_GEMMA4_DOWN_COLS", "")
    ).strip()
    if mode.is_moe:
        n_dn = int(raw_dn) if raw_dn else mode.default_dn_cols
        if (
            n_dn < 0
            or n_dn > mode.hidden_size
            or (n_dn not in (0, mode.hidden_size) and n_dn % _PANEL_COLS != 0)
        ):
            raise ValueError(
                f"invalid STRIX_NPU_GEMMA4_DOWN_COLS={n_dn} for {mode.name} "
                f"(must be 0, {mode.hidden_size}, or multiple of {_PANEL_COLS} in 1..{mode.hidden_size})"
            )
        return mode.default_gu_cols, n_dn

    n_gu = int(raw_gu) if raw_gu else mode.default_gu_cols
    n_dn = int(raw_dn) if raw_dn else mode.default_dn_cols

    max_gu = min(2 * _MAX_PITCH, 2 * mode.inter_size - 1)
    if (
        n_gu <= 0
        or n_gu > max_gu
        or n_gu % _PANEL_COLS != 0
        or n_gu >= 2 * mode.inter_size
    ):
        raise ValueError(
            f"invalid STRIX_NPU_GEMMA4_GU_COLS={n_gu} for {mode.name} "
            f"(must be multiple of {_PANEL_COLS} in 1..{max_gu})"
        )
    if (
        n_dn <= 0
        or n_dn > _MAX_PITCH
        or n_dn % _PANEL_COLS != 0
        or n_dn >= mode.hidden_size
    ):
        raise ValueError(
            f"invalid STRIX_NPU_GEMMA4_DOWN_COLS={n_dn} for {mode.name} "
            f"(must be multiple of {_PANEL_COLS} in 1..{min(_MAX_PITCH, mode.hidden_size - 1)})"
        )
    return n_gu, n_dn


def resolve_attn_npu_cols(
    mode: ModeSpec,
    qkv_env: str | None = None,
    oproj_env: str | None = None,
    *,
    quantized: bool = False,
) -> tuple[int, int]:
    """Resolve ``(n_qkv_cols, n_oproj_cols)`` for attention NPU column splits."""
    if mode.name not in ("dense_31b", "moe_26b", "dense_e4b"):
        return 0, 0
    raw_qkv = (
        qkv_env
        if qkv_env is not None
        else os.environ.get("STRIX_NPU_GEMMA4_QKV_COLS", "")
    ).strip()
    raw_op = (
        oproj_env
        if oproj_env is not None
        else os.environ.get("STRIX_NPU_GEMMA4_OPROJ_COLS", "")
    ).strip()
    if mode.name == "moe_26b":
        n_qkv = int(raw_qkv) if raw_qkv else 3600
        n_op = int(raw_op) if raw_op else 0
    elif mode.name == "dense_e4b":
        n_qkv = int(raw_qkv) if raw_qkv else 0
        n_op = int(raw_op) if raw_op else 0
    else:
        n_qkv = int(raw_qkv) if raw_qkv else (6000 if quantized else 0)
        n_op = int(raw_op) if raw_op else (2400 if quantized else 0)
    if n_qkv < 0 or n_qkv > _MAX_PITCH or (n_qkv > 0 and n_qkv % _PANEL_COLS != 0):
        raise ValueError(
            f"invalid STRIX_NPU_GEMMA4_QKV_COLS={n_qkv} for {mode.name} "
            f"(must be 0 or multiple of {_PANEL_COLS} in 1..{_MAX_PITCH})"
        )
    if (
        n_op < 0
        or n_op > _MAX_PITCH
        or (n_op > 0 and (n_op % _PANEL_COLS != 0 or n_op >= mode.hidden_size))
    ):
        raise ValueError(
            f"invalid STRIX_NPU_GEMMA4_OPROJ_COLS={n_op} for {mode.name} "
            f"(must be 0 or multiple of {_PANEL_COLS} in 1..{min(_MAX_PITCH, mode.hidden_size - 1)})"
        )
    return n_qkv, n_op


def _fp8_scale(mod) -> torch.Tensor | None:
    s = getattr(mod, "weight_scale_inv", None)
    if s is None:
        s = getattr(mod, "weight_scale", None)
    return s


def _fp8_scale_valid(s: torch.Tensor | None, n: int, k: int) -> bool:
    if s is None or not isinstance(s, torch.Tensor):
        return False
    if s.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    if s.numel() == 1:
        return True
    if s.numel() == n and (s.dim() == 1 or tuple(s.shape) == (n, 1)):
        return True
    if s.dim() == 2 and s.shape[0] > 0 and s.shape[1] > 0 and k % s.shape[1] == 0:
        bn = int(s.shape[0])
        if n % bn == 0 or bn == (n + 127) // 128:
            return True
    return False


def _linear_spec(
    mod,
    expected_n: int | None = None,
    expected_k: int | None = None,
) -> tuple[int, int, str] | None:
    """Return ``(n_out, k_in, kind)`` for a supported Gemma-4 linear module, else None.

    Supported formats: ``bf16``, ``fp8`` (per-tensor / per-channel / block),
    ``ct_w8g*`` (compressed-tensors W8A16), and ``ct_w4g*`` (compressed-tensors W4A16).
    """
    if mod is None or getattr(mod, "bias", None) is not None:
        return None

    p8 = npu.w8_packed_params(mod)
    if p8 is not None:
        w_q, _w_s, gs = p8
        n, k = int(w_q.shape[0]), int(w_q.shape[1])
        if (expected_n is None or n == expected_n) and (
            expected_k is None or k == expected_k
        ):
            return n, k, f"ct_w8g{gs}"
        return None

    p4 = npu.w4_packed_params(mod)
    if p4 is not None:
        w_q, _w_s, gs = p4
        n, k = int(w_q.shape[0]), int(w_q.shape[1]) * 2
        if (expected_n is None or n == expected_n) and (
            expected_k is None or k == expected_k
        ):
            return n, k, f"ct_w4g{gs}"
        return None

    w = getattr(mod, "weight", None)
    if w is None or not isinstance(w, torch.Tensor) or w.dim() != 2:
        return None
    n, k = int(w.shape[0]), int(w.shape[1])

    overlay_kind = getattr(mod, "_strix_overlay_kind", None)
    s = getattr(mod, "weight_scale", None)
    if (
        overlay_kind is not None
        and s is not None
        and isinstance(s, torch.Tensor)
        and s.dim() == 2
        and s.dtype == torch.bfloat16
        and w.dtype == torch.uint8
    ):
        if overlay_kind == "lut16g32":
            k_full = k * 2
            if (
                (expected_n is None or n == expected_n)
                and (expected_k is None or k_full == expected_k)
                and k_full % 32 == 0
                and tuple(s.shape) == (n, k_full // 32)
            ):
                return n, k_full, "lut16"
        elif overlay_kind == "w5g32":
            if k % 5 == 0:
                k_full = (k // 5) * 8
                if (
                    (expected_n is None or n == expected_n)
                    and (expected_k is None or k_full == expected_k)
                    and k_full % 32 == 0
                    and tuple(s.shape) == (n, k_full // 32)
                ):
                    return n, k_full, "w5"
        elif overlay_kind in ("w8g32", "w8g128"):
            g = 128 if overlay_kind == "w8g128" else 32
            if (
                (expected_n is None or n == expected_n)
                and (expected_k is None or k == expected_k)
                and k % g == 0
                and tuple(s.shape) == (n, k // g)
            ):
                return n, k, overlay_kind
        return None

    if (expected_n is not None and n != expected_n) or (
        expected_k is not None and k != expected_k
    ):
        return None

    if w.dtype == torch.bfloat16:
        return n, k, "bf16"

    if w.dtype == torch.float8_e4m3fn and w.stride(1) == 1:
        s = _fp8_scale(mod)
        if _fp8_scale_valid(s, n, k):
            return n, k, "fp8"

    return None


def _dequant_fp8_rows(
    w_full: torch.Tensor,
    scale: torch.Tensor,
    row_start: int,
    row_end: int,
) -> torch.Tensor:
    """Dequantize ``w_full[row_start:row_end]`` (float8_e4m3fn) to contiguous bf16."""
    n_full, k = int(w_full.shape[0]), int(w_full.shape[1])
    rows = row_end - row_start
    w_sl = w_full[row_start:row_end]
    s_det = scale.detach()
    has_hip_dq = (
        w_sl.is_cuda
        and w_sl.stride(1) == 1
        and w_sl.stride(0) % 16 == 0
        and hasattr(torch.ops.strix, "fp8_dequant")
    )

    # Per-tensor scale.
    if s_det.numel() == 1:
        if has_hip_dq and k % 16 == 0:
            s_vec = s_det.to(torch.float32).reshape(1).expand(rows).contiguous()
            return torch.ops.strix.fp8_dequant(w_sl, s_vec)
        return (
            w_sl.detach().to(torch.float32) * s_det.to(torch.float32).reshape(1, 1)
        ).to(torch.bfloat16).contiguous()

    # Per-output-channel scale.
    if s_det.numel() == n_full and (
        s_det.dim() == 1 or tuple(s_det.shape) == (n_full, 1)
    ):
        s_sl = s_det.reshape(n_full)[row_start:row_end]
        if has_hip_dq and k % 16 == 0:
            s_f32 = (
                s_sl
                if (s_sl.dtype == torch.float32 and s_sl.is_contiguous())
                else s_sl.to(torch.float32).contiguous()
            )
            return torch.ops.strix.fp8_dequant(w_sl, s_f32)
        return (
            w_sl.detach().to(torch.float32) * s_sl.to(torch.float32).reshape(-1, 1)
        ).to(torch.bfloat16).contiguous()

    # 2D block-scaled FP8 (e.g. 128x128).
    bn, bk = int(s_det.shape[0]), int(s_det.shape[1])
    bw = k // bk
    if bn == (n_full + 127) // 128 and bw == 128:
        bh = 128
    elif n_full % bn == 0:
        bh = n_full // bn
    else:
        bh = (n_full + bn - 1) // bn

    if has_hip_dq and bh == 128 and bw == 128 and k % 128 == 0:
        r0_al = (row_start // 128) * 128
        b0 = r0_al // 128
        b1 = (row_end + 127) // 128
        w_al = w_full[r0_al:row_end]
        s_al = s_det[b0:b1]
        s_f32 = (
            s_al
            if (s_al.dtype == torch.float32 and s_al.stride(1) == 1)
            else s_al.to(torch.float32).contiguous()
        )
        dq = torch.ops.strix.fp8_dequant(w_al, s_f32)
        if r0_al == row_start:
            return dq
        return dq[row_start - r0_al :].contiguous()

    b0 = row_start // bh
    b1 = (row_end + bh - 1) // bh
    s_blk = s_det[b0:b1].to(torch.float32)
    off = row_start - b0 * bh
    s_rows = s_blk.repeat_interleave(bh, dim=0)[off : off + rows]
    return (
        w_sl.detach().to(torch.float32).view(rows, bk, bw) * s_rows.unsqueeze(-1)
    ).reshape(rows, k).to(torch.bfloat16).contiguous()


def _dequant_overlay_rows(kind: str, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    if not w.is_contiguous():
        w = w.contiguous()
    if not s.is_contiguous():
        s = s.contiguous()
    if kind == "lut16":
        return torch.ops.strix.lut16_dequant(w, s)
    if kind == "w5":
        return torch.ops.strix.w5_dequant(w, s)
    if kind in ("w8g32", "w8g128"):
        g = 128 if kind == "w8g128" else 32
        return npu.dequant_w8_rows(w, s, g)
    raise ValueError(f"unsupported Gemma4 NPU overlay kind {kind!r}")


def _extract_bf16_rows(
    mod,
    kind: str,
    row_start: int,
    row_end: int,
    *,
    npu_hadamard: int = 0,
) -> torch.Tensor:
    """Extract ``[row_start:row_end, :]`` of ``mod`` as contiguous bf16.

    When ``mod._strix_hadamard128`` is True, weights are already stored in
    Hadamard-128 space:
      - ``npu_hadamard == 1``: keep weights as-is (zero load-time rotation;
        NPU and GPU share the same ``hadamard128(x)`` activation tensor).
      - ``npu_hadamard != 1``: un-rotate once via ``hadamard128`` (``H^2 = I``)
        so NPU can apply ``npu_hadamard`` (0 or 2) independently.
    """
    if kind == "bf16":
        w = mod.weight[row_start:row_end].detach().contiguous()
    elif kind == "fp8":
        w = _dequant_fp8_rows(mod.weight, _fp8_scale(mod), row_start, row_end)
    elif kind.startswith("ct_w8g"):
        w_q, w_s, gs = npu.w8_packed_params(mod)
        w = npu.dequant_w8_rows(w_q[row_start:row_end], w_s[row_start:row_end], gs)
    elif kind.startswith("ct_w4g"):
        w_q, w_s, gs = npu.w4_packed_params(mod)
        w = npu.dequant_w4_rows(w_q[row_start:row_end], w_s[row_start:row_end], gs)
    elif kind in ("lut16", "w5", "w8g32", "w8g128"):
        w = _dequant_overlay_rows(
            kind, mod.weight[row_start:row_end], mod.weight_scale[row_start:row_end]
        )
    else:
        raise ValueError(f"unsupported Gemma4 NPU linear kind {kind!r}")

    if getattr(mod, "_strix_hadamard128", False) and npu_hadamard != 1:
        w = w.contiguous()
        w_un = torch.empty_like(w)
        torch.ops.strix.hadamard128(w, w_un)
        return w_un
    return w


def _dequant_gpu_tail(
    kind: str,
    w_ref: torch.Tensor,
    s_ref: torch.Tensor | None,
    row_start: int,
    row_end: int,
) -> torch.Tensor:
    """Materialize the GPU companion slice ``[row_start:row_end, :]`` as bf16."""
    if kind == "bf16":
        return w_ref[row_start:row_end]
    if kind == "fp8":
        assert s_ref is not None
        return _dequant_fp8_rows(w_ref, s_ref, row_start, row_end)
    if kind.startswith("ct_w8g"):
        assert s_ref is not None
        return npu.dequant_w8_rows(
            w_ref[row_start:row_end], s_ref[row_start:row_end], int(kind[6:])
        )
    if kind.startswith("ct_w4g"):
        assert s_ref is not None
        return npu.dequant_w4_rows(
            w_ref[row_start:row_end], s_ref[row_start:row_end], int(kind[6:])
        )
    if kind in ("lut16", "w5", "w8g32", "w8g128"):
        assert s_ref is not None
        return _dequant_overlay_rows(
            kind, w_ref[row_start:row_end], s_ref[row_start:row_end]
        )
    raise ValueError(f"unsupported Gemma4 NPU linear kind {kind!r}")


def _gpu_weight_refs(mod, kind: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    if kind == "bf16":
        return mod.weight, None
    if kind == "fp8":
        return mod.weight, _fp8_scale(mod)
    if kind.startswith("ct_w8g"):
        w_q, w_s, _ = npu.w8_packed_params(mod)
        return w_q, w_s
    if kind.startswith("ct_w4g"):
        w_q, w_s, _ = npu.w4_packed_params(mod)
        return w_q, w_s
    if kind in ("lut16", "w5", "w8g32", "w8g128"):
        return mod.weight, mod.weight_scale
    raise ValueError(f"unsupported Gemma4 NPU linear kind {kind!r}")


def _rotate(x: torch.Tensor, mode: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """Apply optional orthogonal Hadamard rotation along K (must be % 128 == 0)."""
    xc = x.contiguous()
    if mode <= 0:
        return xc
    if out is None or out.shape != xc.shape or out.device != xc.device or out.dtype != xc.dtype:
        out = torch.empty_like(xc)
    if mode >= 2:
        torch.ops.strix.rht2_bf16(xc, out)
    else:
        torch.ops.strix.hadamard128(xc, out)
    return out


class _State:
    rt: ClassVar[npu.NpuRuntime | None] = None
    mode: ClassVar[ModeSpec | None] = None
    failed: ClassVar[bool] = False
    tried: ClassVar[bool] = False
    sizes: ClassVar[tuple[int, ...]] = ()
    # Dense Mode A / Mode C gate_up:
    #   layer_idx -> (lid_base, kind, w_ref, s_ref, n_total, k_full, n_npu, n_chunks, pad_k, is_h128)
    gu_dense_info: ClassVar[
        dict[
            int,
            tuple[
                int, str, torch.Tensor, torch.Tensor | None, int, int, int, int, int, bool
            ],
        ]
    ] = {}
    # Dense Mode A / Mode C down:
    #   layer_idx -> (lid_base, kind, w_ref, s_ref, n_total, k_full, n_npu, n_chunks, n_waves, pad_k, gpu_chunks, is_h128, chunk_k)
    dn_dense_info: ClassVar[
        dict[
            int,
            tuple[
                int,
                str,
                torch.Tensor,
                torch.Tensor | None,
                int,
                int,
                int,
                int,
                int,
                int,
                int,
                bool,
                int,
            ],
        ]
    ] = {}
    # MoE Mode B gate_up: layer_idx -> (lid, n_out, is_h128)
    gu_moe_info: ClassVar[dict[int, tuple[int, int, bool]]] = {}
    # MoE Mode B full down_proj (chained on side_stream behind routed MoE):
    #   layer_idx -> (lid, n_out, k_in, is_h128, chunk_k)
    dn_moe_info: ClassVar[dict[int, tuple[int, int, int, bool, int]]] = {}
    # Dense Mode A qkv_proj (same tuple layout as gu_dense_info):
    qkv_dense_info: ClassVar[
        dict[
            int,
            tuple[
                int, str, torch.Tensor, torch.Tensor | None, int, int, int, int, int, bool
            ],
        ]
    ] = {}
    # Dense Mode A / MoE Mode B o_proj (same tuple layout as dn_dense_info):
    oproj_dense_info: ClassVar[
        dict[
            int,
            tuple[
                int,
                str,
                torch.Tensor,
                torch.Tensor | None,
                int,
                int,
                int,
                int,
                int,
                int,
                int,
                bool,
                int,
            ],
        ]
    ] = {}
    side_stream: ClassVar[torch.cuda.Stream | None] = None
    fused_ok: ClassVar[bool] = False
    hadamard: ClassVar[int] = 0
    oproj_hadamard: ClassVar[int] = 0
    gu_chunk: ClassVar[bool] = False
    moe_e_npu: ClassVar[int] = 0
    moe_is_h128: ClassVar[bool] = False
    last_time: ClassVar[float] = 0.0
    pad_bufs: ClassVar[dict[tuple[int, int, torch.device], torch.Tensor]] = {}
    rot_bufs: ClassVar[dict[tuple[int, int, int, torch.device], torch.Tensor]] = {}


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


def _fail(what: str, err: Exception) -> None:
    _State.failed = True
    _logger().error("libstrix: npu prefill off (Gemma4) after %s: %s", what, err)
    rt = _State.rt
    _State.rt = None
    npu.close_quietly(rt)


def _pick_prog(rows: int, sizes: tuple[int, ...]) -> int | None:
    if not sizes or rows <= 0:
        return None
    for s in sizes:
        if rows <= s:
            return s
    return sizes[-1]


def _open(model) -> None:
    if _State.rt is not None or _State.failed or _State.tried:
        return
    _State.tried = True
    log = _logger()

    why = npu.util_blocks()
    if why is not None:
        _State.failed = True
        log.warning("libstrix: npu prefill off (Gemma4): %s", why)
        return
    why = npu.unavailable()
    if why is not None:
        _State.failed = True
        log.warning("libstrix: npu prefill off (Gemma4): %s", why)
        return
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() != 1:
            _State.failed = True
            log.info("libstrix: npu prefill off (Gemma4): requires TP=1")
            return
    except Exception:  # noqa: BLE001
        pass

    config = getattr(model, "config", None)
    mode = detect_mode(config)
    if mode is None:
        _State.failed = True
        log.info("libstrix: npu prefill off (Gemma4): unsupported Gemma-4 geometry")
        return
    if mode.name not in ("dense_e4b", "dense_31b", "moe_26b") and not npu.forced():
        _State.failed = True
        log.info(
            "libstrix: npu prefill off (Gemma4 %s): opt-in via STRIX_ENABLE=npu",
            mode.name,
        )
        return
    if not npu.valid_k(mode.k_chunk):
        _State.failed = True
        log.warning(
            "libstrix: npu prefill off (Gemma4 %s): k_chunk=%d not native NPU K",
            mode.name,
            mode.k_chunk,
        )
        return

    layers_list = list(islice(model.layers, model.start_layer, model.end_layer))
    is_quantized = False
    for layer in layers_list:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            sp_gu = _linear_spec(getattr(mlp, "gate_up_proj", None), expected_k=mode.hidden_size)
            if sp_gu is not None and sp_gu[2] != "bf16":
                is_quantized = True
                break

    try:
        n_gu_cols, n_dn_cols = resolve_npu_cols(mode, quantized=is_quantized)
        n_qkv_cols, n_oproj_cols = resolve_attn_npu_cols(mode, quantized=is_quantized)
        want = targets()
    except ValueError as e:
        _State.failed = True
        log.warning("libstrix: npu prefill off (Gemma4): %s", e)
        return

    explicit_targets = bool(os.environ.get("STRIX_NPU_GEMMA4", "").strip())
    k_chunk = mode.k_chunk
    banks = mode.banks

    # Plan per-layer projections.
    gu_plan: list[tuple[int, object, str, int, int, int, int, int]] = []
    dn_plan: list[tuple[int, object, str, int, int, int, int, int, int, int, int]] = []
    qkv_plan: list[tuple[int, object, str, int, int, int, int, int]] = []
    oproj_plan: list[tuple[int, object, str, int, int, int, int, int, int, int, int]] = []

    for idx, layer in enumerate(layers_list, start=model.start_layer):
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            is_kv_shared = bool(getattr(attn, "is_kv_shared_layer", False))
            qkv_mod = (
                getattr(attn, "q_proj", None)
                if is_kv_shared
                else getattr(attn, "qkv_proj", None)
            )
            spec = _linear_spec(qkv_mod, expected_k=mode.hidden_size)
            if spec is not None:
                n_out, k_in, kind = spec
                want_qkv = "qkv" in want or (
                    not explicit_targets
                    and n_qkv_cols > 0
                    and (mode.is_moe or kind != "bf16")
                )
                if want_qkv and n_qkv_cols > 0 and n_out > n_qkv_cols:
                    q_chunks, q_pad_k = gu_chunk_plan(k_in, k_chunk)
                    if q_chunks <= banks and q_chunks <= _MAX_QKV_CHUNKS:
                        qkv_plan.append(
                            (idx, qkv_mod, kind, n_out, k_in, n_qkv_cols, q_chunks, q_pad_k)
                        )
            op_mod = getattr(attn, "o_proj", None)
            spec = _linear_spec(op_mod, expected_n=mode.hidden_size)
            if spec is not None:
                n_out, k_in, kind = spec
                want_op = "o_proj" in want or (
                    not explicit_targets
                    and n_oproj_cols > 0
                    and (mode.is_moe or kind != "bf16")
                )
                if want_op and n_oproj_cols > 0 and n_out > n_oproj_cols:
                    op_k_chunk = native_chunk_k(k_in, k_chunk)
                    op_chunks, op_waves, op_pad_k, op_gpu_chunks = down_chunk_plan(
                        k_in, op_k_chunk, banks
                    )
                    if op_chunks <= _MAX_OPROJ_CHUNKS:
                        oproj_plan.append(
                            (
                                idx,
                                op_mod,
                                kind,
                                n_out,
                                k_in,
                                n_oproj_cols,
                                op_chunks,
                                op_waves,
                                op_pad_k,
                                op_gpu_chunks,
                                op_k_chunk,
                            )
                        )

        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        if "gate_up" in want:
            gu_mod = getattr(mlp, "gate_up_proj", None)
            spec = _linear_spec(gu_mod, expected_k=mode.hidden_size)
            if spec is not None:
                n_out, k_in, kind = spec
                gu_chunks, gu_pad_k = gu_chunk_plan(k_in, k_chunk)
                gu_col_waves = 2 if n_gu_cols > _MAX_PITCH else 1
                if mode.is_moe:
                    if n_out == mode.default_gu_cols and gu_chunks == 1:
                        gu_plan.append(
                            (idx, gu_mod, kind, n_out, k_in, n_out, gu_chunks, gu_pad_k)
                        )
                else:
                    if (
                        n_out > n_gu_cols
                        and gu_chunks <= banks
                        and gu_chunks * gu_col_waves <= _MAX_GU_CHUNKS
                    ):
                        gu_plan.append(
                            (idx, gu_mod, kind, n_out, k_in, n_gu_cols, gu_chunks, gu_pad_k)
                        )
        dn_mod = getattr(mlp, "down_proj", None)
        spec = _linear_spec(dn_mod, expected_n=mode.hidden_size)
        if spec is not None:
            n_out, k_in, kind = spec
            # Auto-enable down_proj on moe_26b and quantized dense checkpoints
            # (plenty of KV headroom); keep opt-in on dense BF16 via
            # STRIX_NPU_GEMMA4=gate_up,down.
            want_dn = "down" in want or (
                not explicit_targets and (mode.is_moe or kind != "bf16")
            )
            if want_dn and n_dn_cols > 0 and (
                (mode.is_moe and n_out == n_dn_cols) or n_out > n_dn_cols
            ):
                dn_k_chunk = native_chunk_k(k_in, k_chunk)
                dn_chunks, dn_waves, dn_pad_k, dn_gpu_chunks = down_chunk_plan(
                    k_in, dn_k_chunk, banks
                )
                if dn_chunks <= _MAX_DN_CHUNKS and (not mode.is_moe or dn_chunks == 1):
                    dn_plan.append(
                        (
                            idx,
                            dn_mod,
                            kind,
                            n_out,
                            k_in,
                            n_dn_cols,
                            dn_chunks,
                            dn_waves,
                            dn_pad_k,
                            dn_gpu_chunks,
                            dn_k_chunk,
                        )
                    )

    if not gu_plan and not dn_plan and not qkv_plan and not oproj_plan:
        _State.failed = True
        log.info(
            "libstrix: npu prefill off (Gemma4 %s): no eligible layers", mode.name
        )
        return

    sizes = tuple(sorted(set(_SIZES)))
    if not sizes:
        _State.failed = True
        return

    any_h128 = any(
        getattr(item[1], "_strix_hadamard128", False)
        for plan in (gu_plan, dn_plan, qkv_plan, oproj_plan)
        for item in plan
    )
    req_had = hadamard_mode(default_mode=1 if any_h128 else 2)
    if (
        req_had >= 2
        and (k_chunk % 128 == 0)
        and hasattr(torch.ops.strix, "rht2_bf16")
    ):
        had_mode = 2
    elif (
        req_had >= 1
        and (k_chunk % 128 == 0)
        and hasattr(torch.ops.strix, "hadamard128")
    ):
        had_mode = 1
    else:
        had_mode = 0

    # o_proj input has head_dim 256/512 > 128, so 128-pt H128 cannot mix across
    # attention heads (measured crest 14.75 vs 6.02 under rht2). Use rht2 on
    # o_proj whenever rotation is enabled and rht2_bf16 is available, unless the
    # user explicitly forced STRIX_NPU_GEMMA4_HADAMARD=0 or 1.
    explicit_had = bool(os.environ.get("STRIX_NPU_GEMMA4_HADAMARD", "").strip())
    if (
        not explicit_had
        and had_mode >= 1
        and (k_chunk % 128 == 0)
        and hasattr(torch.ops.strix, "rht2_bf16")
    ):
        oproj_had_mode = 2
    else:
        oproj_had_mode = had_mode

    pci = npu.pci()
    rt = None
    try:
        def _stream_layers():
            for idx, mod, kind, _n_out, _k_in, n_npu, n_chunks, pad_k in gu_plan:
                is_h128 = bool(getattr(mod, "_strix_hadamard128", False))
                w = _extract_bf16_rows(mod, kind, 0, n_npu, npu_hadamard=had_mode)
                if pad_k > 0:
                    w = F.pad(w, (0, pad_k)).contiguous()
                lid_base = _GATEUP_ID + idx * _MAX_GU_CHUNKS
                w_rot_mode = 0 if (is_h128 and had_mode == 1) else had_mode
                if n_npu > _MAX_PITCH:
                    w0_cols = ((n_npu // 2 + _PANEL_COLS - 1) // _PANEL_COLS) * _PANEL_COLS
                    for c in range(n_chunks):
                        wc0 = w[:w0_cols, c * k_chunk : (c + 1) * k_chunk].contiguous()
                        yield (lid_base + c, npu.GDN_IN, _rotate(wc0, w_rot_mode))
                    for c in range(n_chunks):
                        wc1 = w[w0_cols:n_npu, c * k_chunk : (c + 1) * k_chunk].contiguous()
                        yield (
                            lid_base + n_chunks + c,
                            npu.GDN_IN,
                            _rotate(wc1, w_rot_mode),
                        )
                else:
                    for c in range(n_chunks):
                        wc = w[:, c * k_chunk : (c + 1) * k_chunk].contiguous()
                        yield (lid_base + c, npu.GDN_IN, _rotate(wc, w_rot_mode))
                del w
            for (
                idx,
                mod,
                kind,
                _n_out,
                _k_in,
                n_npu,
                n_chunks,
                _n_waves,
                pad_k,
                _gpu_chunks,
                dn_k_chunk,
            ) in dn_plan:
                is_h128 = bool(getattr(mod, "_strix_hadamard128", False))
                w = _extract_bf16_rows(mod, kind, 0, n_npu, npu_hadamard=had_mode)
                if pad_k > 0:
                    w = F.pad(w, (0, pad_k)).contiguous()
                lid_base = _DOWN_ID + idx * _MAX_DN_CHUNKS
                w_rot_mode = 0 if (is_h128 and had_mode == 1) else had_mode
                for c in range(n_chunks):
                    wc = w[:, c * dn_k_chunk : (c + 1) * dn_k_chunk].contiguous()
                    yield (lid_base + c, npu.GDN_IN, _rotate(wc, w_rot_mode))
                del w
            for idx, mod, kind, _n_out, _k_in, n_npu, n_chunks, pad_k in qkv_plan:
                is_h128 = bool(getattr(mod, "_strix_hadamard128", False))
                w = _extract_bf16_rows(mod, kind, 0, n_npu, npu_hadamard=had_mode)
                if pad_k > 0:
                    w = F.pad(w, (0, pad_k)).contiguous()
                lid_base = _QKV_ID + idx * _MAX_QKV_CHUNKS
                w_rot_mode = 0 if (is_h128 and had_mode == 1) else had_mode
                for c in range(n_chunks):
                    wc = w[:, c * k_chunk : (c + 1) * k_chunk].contiguous()
                    yield (lid_base + c, npu.GDN_IN, _rotate(wc, w_rot_mode))
                del w
            for (
                idx,
                mod,
                kind,
                _n_out,
                _k_in,
                n_npu,
                n_chunks,
                _n_waves,
                pad_k,
                _gpu_chunks,
                op_k_chunk,
            ) in oproj_plan:
                is_h128 = bool(getattr(mod, "_strix_hadamard128", False))
                w = _extract_bf16_rows(mod, kind, 0, n_npu, npu_hadamard=oproj_had_mode)
                if pad_k > 0:
                    w = F.pad(w, (0, pad_k)).contiguous()
                lid_base = _OPROJ_ID + idx * _MAX_OPROJ_CHUNKS
                w_rot_mode = 0 if (is_h128 and oproj_had_mode == 1) else oproj_had_mode
                for c in range(n_chunks):
                    wc = w[:, c * op_k_chunk : (c + 1) * op_k_chunk].contiguous()
                    yield (lid_base + c, npu.GDN_IN, _rotate(wc, w_rot_mode))
                del w

        # Optional grouped-MoE w13 co-execution on moe_26b (opt-in via STRIX_ENABLE=npu_moe).
        moe_layers: list[tuple[int, object]] = []
        moe_e_npu = 0
        moe_is_h128 = False
        if mode.name == "moe_26b" and npu_moe.enabled():
            total_e = int(getattr(_text_config(config), "num_experts", 0) or 0)
            moe_e_npu = npu_moe.num_experts(total_e, default_n=48)
            if moe_e_npu > 0:
                for idx, layer in enumerate(layers_list, start=model.start_layer):
                    ex = npu_moe.find_routed_experts(getattr(layer, "experts", None))
                    if ex is not None:
                        moe_layers.append((idx, ex))
                if moe_layers:
                    moe_is_h128 = npu_moe._find_experts_flags(moe_layers[0][1])[0]
                else:
                    moe_e_npu = 0

        def _stream_moe_experts():
            for idx, ex in moe_layers:
                for e in range(moe_e_npu):
                    yield (idx, e, npu_moe.extract_expert_w13(ex, e, k_chunk, had_mode))

        t0 = time.perf_counter()
        rt = npu.NpuRuntime.open(
            max(sizes),
            _stream_layers(),
            pci,
            banks=banks,
            keepalive_ms=_KEEPALIVE_MS,
            k=k_chunk,
            moe_experts=_stream_moe_experts() if moe_layers else None,
            moe_arenas=(128 << 20, 160 << 20) if moe_layers else None,
        )
        _State.moe_e_npu = moe_e_npu if moe_layers else 0
        _State.moe_is_h128 = moe_is_h128 if moe_layers else False

        # Warm NPU programs for all configured row buckets.
        if gu_plan:
            sample_lid, sample_k = _GATEUP_ID + gu_plan[0][0] * _MAX_GU_CHUNKS, k_chunk
        elif dn_plan:
            sample_lid, sample_k = _DOWN_ID + dn_plan[0][0] * _MAX_DN_CHUNKS, dn_plan[0][10]
        elif qkv_plan:
            sample_lid, sample_k = _QKV_ID + qkv_plan[0][0] * _MAX_QKV_CHUNKS, k_chunk
        else:
            sample_lid, sample_k = _OPROJ_ID + oproj_plan[0][0] * _MAX_OPROJ_CHUNKS, oproj_plan[0][10]
        xz = torch.zeros((max(sizes), sample_k), dtype=torch.bfloat16, device="cuda")
        for r in sizes:
            seq = rt.kick(sample_lid, npu.GDN_IN, xz[:r], bank=0, rows=r)
            rt.wait(seq, 0)
            rt.retire(seq, 0)
        del xz

        pinned = int(rt.pinned_bytes)
        npu.reserve_for_kv_sizing(pinned)

        _State.gu_dense_info.clear()
        _State.dn_dense_info.clear()
        _State.gu_moe_info.clear()
        _State.dn_moe_info.clear()
        _State.qkv_dense_info.clear()
        _State.oproj_dense_info.clear()
        for idx, mod, kind, n_out, k_in, n_npu, n_chunks, pad_k in gu_plan:
            lid_base = _GATEUP_ID + idx * _MAX_GU_CHUNKS
            is_h128 = bool(getattr(mod, "_strix_hadamard128", False))
            if mode.is_moe:
                _State.gu_moe_info[idx] = (lid_base, n_out, is_h128)
            else:
                w_ref, s_ref = _gpu_weight_refs(mod, kind)
                _State.gu_dense_info[idx] = (
                    lid_base,
                    kind,
                    w_ref,
                    s_ref,
                    n_out,
                    k_in,
                    n_npu,
                    n_chunks,
                    pad_k,
                    is_h128,
                )

        for (
            idx,
            mod,
            kind,
            n_out,
            k_in,
            n_npu,
            n_chunks,
            n_waves,
            pad_k,
            gpu_chunks,
            dn_k_chunk,
        ) in dn_plan:
            lid_base = _DOWN_ID + idx * _MAX_DN_CHUNKS
            is_h128 = bool(getattr(mod, "_strix_hadamard128", False))
            if mode.is_moe and n_npu == n_out and n_chunks == 1:
                _State.dn_moe_info[idx] = (lid_base, n_out, k_in, is_h128, dn_k_chunk)
            else:
                w_ref, s_ref = _gpu_weight_refs(mod, kind)
                _State.dn_dense_info[idx] = (
                    lid_base,
                    kind,
                    w_ref,
                    s_ref,
                    n_out,
                    k_in,
                    n_npu,
                    n_chunks,
                    n_waves,
                    pad_k,
                    gpu_chunks,
                    is_h128,
                    dn_k_chunk,
                )

        for idx, mod, kind, n_out, k_in, n_npu, n_chunks, pad_k in qkv_plan:
            lid_base = _QKV_ID + idx * _MAX_QKV_CHUNKS
            is_h128 = bool(getattr(mod, "_strix_hadamard128", False))
            w_ref, s_ref = _gpu_weight_refs(mod, kind)
            _State.qkv_dense_info[idx] = (
                lid_base,
                kind,
                w_ref,
                s_ref,
                n_out,
                k_in,
                n_npu,
                n_chunks,
                pad_k,
                is_h128,
            )

        for (
            idx,
            mod,
            kind,
            n_out,
            k_in,
            n_npu,
            n_chunks,
            n_waves,
            pad_k,
            gpu_chunks,
            op_k_chunk,
        ) in oproj_plan:
            lid_base = _OPROJ_ID + idx * _MAX_OPROJ_CHUNKS
            is_h128 = bool(getattr(mod, "_strix_hadamard128", False))
            w_ref, s_ref = _gpu_weight_refs(mod, kind)
            _State.oproj_dense_info[idx] = (
                lid_base,
                kind,
                w_ref,
                s_ref,
                n_out,
                k_in,
                n_npu,
                n_chunks,
                n_waves,
                pad_k,
                gpu_chunks,
                is_h128,
                op_k_chunk,
            )

        _State.rt = rt
        _State.mode = mode
        _State.sizes = sizes
        _State.side_stream = torch.cuda.Stream(priority=-1)
        _State.hadamard = had_mode
        _State.oproj_hadamard = oproj_had_mode
        _State.gu_chunk = gu_chunk_enabled()
        _State.last_time = time.monotonic()
        _State.fused_ok = (
            npu.fused_epilogue()
            and hasattr(strix._C, "npu_epilogue_fused_ok")
            and bool(strix._C.npu_epilogue_fused_ok("cuda"))
        )
        had_label = {0: "off", 1: "h128", 2: "rht2"}[had_mode]
        log.info(
            "libstrix: npu prefill on (Gemma4 %s, k=%d, banks=%d): %d gate_up (%d cols, gu_chunk=%d), "
            "%d down (%d cols), %d qkv (%d cols), %d o_proj (%d cols) "
            "(sizes=%s, from %d tok, %.2f GiB pinned, shifts=%s, "
            "fused_epi=%s, rot=%s, open=%.2fs)",
            mode.name,
            k_chunk,
            banks,
            len(gu_plan),
            n_gu_cols,
            1 if _State.gu_chunk else 0,
            len(dn_plan),
            n_dn_cols,
            len(qkv_plan),
            n_qkv_cols,
            len(oproj_plan),
            n_oproj_cols,
            ",".join(map(str, sizes)),
            _MIN_TOKENS,
            pinned / 2**30,
            rt.shift,
            _State.fused_ok,
            had_label,
            time.perf_counter() - t0,
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        log.warning("libstrix: npu prefill off (Gemma4 %s): %s", mode.name, e)
        _State.rt = None
        npu.close_quietly(rt)


def _slice_k_chunk(
    x: torch.Tensor,
    c: int,
    k_full: int,
    k_chunk: int,
    *,
    need_contiguous: bool = False,
) -> torch.Tensor:
    lo = c * k_chunk
    hi = min(k_full, lo + k_chunk)
    if hi - lo == k_chunk:
        sl = x[:, lo:hi]
        # npu_chain_pack_a reads arbitrary 16-byte aligned row strides natively,
        # avoiding full-slab D2D copies when no side_stream rotation is needed.
        if (
            not need_contiguous
            and sl.stride(1) == 1
            and sl.stride(0) % 8 == 0
            and lo % 8 == 0
        ):
            return sl
        return sl.contiguous()
    rows = int(x.shape[0])
    key = (rows, k_chunk, x.device)
    buf = _State.pad_bufs.get(key)
    if buf is None or buf.shape != (rows, k_chunk):
        if len(_State.pad_bufs) >= 16:
            _State.pad_bufs.clear()
        buf = torch.zeros((rows, k_chunk), dtype=torch.bfloat16, device=x.device)
        _State.pad_bufs[key] = buf
    valid = max(0, hi - lo)
    if valid > 0:
        buf[:, :valid].copy_(x[:, lo:hi])
    if valid < k_chunk:
        buf[:, valid:].zero_()
    return buf


def _get_rot_buf(rows: int, cols: int, bank: int, device: torch.device) -> torch.Tensor:
    key = (rows, cols, bank, device)
    buf = _State.rot_bufs.get(key)
    if buf is None or buf.shape != (rows, cols):
        if len(_State.rot_bufs) >= 32:
            _State.rot_bufs.clear()
        buf = torch.empty((rows, cols), dtype=torch.bfloat16, device=device)
        _State.rot_bufs[key] = buf
    return buf


def _kick_k_wave(
    rt: npu.NpuRuntime,
    lid_base: int,
    xs: list[torch.Tensor],
    prog: int,
    had_mode: int,
) -> list[tuple[int, int]]:
    kicked: list[tuple[int, int]] = []
    try:
        for bank, xc in enumerate(xs):
            if had_mode:
                rb = _get_rot_buf(int(xc.shape[0]), int(xc.shape[1]), bank, xc.device)
                x_in = _rotate(xc, had_mode, out=rb)
            else:
                x_in = xc
            seq = rt.kick(lid_base + bank, npu.GDN_IN, x_in, bank=bank, rows=prog)
            kicked.append((seq, bank))
    except BaseException:
        for seq, bank in kicked:
            _abort_bank(rt, seq, bank, waited=False)
        raise
    return kicked


def _finish_k_wave(
    rt: npu.NpuRuntime,
    lid_base: int,
    kicked: list[tuple[int, int]],
    out_buf: torch.Tensor,
    rows: int,
    n_out: int,
    prog: int,
    accumulate: bool = False,
) -> None:
    waited: set[int] = set()
    try:
        info = rt.info(npu.GDN_IN, prog)
        c_ptrs, c_lens, pitches, shifts, a_scales, b_scales = [], [], [], [], [], []
        for idx_c, (seq, bank) in enumerate(kicked):
            rt.wait(seq, bank)
            waited.add(bank)
            cp, cl = rt.c[bank][npu.GDN_IN]
            c_ptrs.append(cp)
            c_lens.append(cl)
            pitches.append(info.pitch)
            shifts.append(rt.shift_of(lid_base + idx_c, npu.GDN_IN))
            a_scales.append(rt.a_scale[bank])
            b_scales.append(rt.b_scale[(lid_base + idx_c, npu.GDN_IN)])
        if _State.fused_ok and not rt.diag_active() and len(kicked) > 1:
            tiles = [0, rows, n_out, 0, 1 if accumulate else 0, 0, len(kicked)]
            torch.ops.strix.npu_chain_epilogue_fused(
                c_ptrs,
                c_lens,
                pitches,
                shifts,
                a_scales,
                b_scales,
                [out_buf],
                tiles,
                0.0,
            )
        else:
            for idx_c, (seq, bank) in enumerate(kicked):
                rt.result_into(
                    seq,
                    [(out_buf, 0, n_out)],
                    bank,
                    accumulate=(accumulate or idx_c > 0),
                    wait=False,
                )
    except BaseException:
        for seq, bank in kicked:
            _abort_bank(rt, seq, bank, waited=(bank in waited))
        raise
    for seq, bank in kicked:
        rt.retire(seq, bank)


def _kick_row_chunks(
    rt: npu.NpuRuntime,
    lid: int,
    x: torch.Tensor,
    prog: int,
    max_chunks: int,
    had_mode: int,
    bank_offset: int = 0,
) -> list[tuple[int, int, int, int]]:
    rows = int(x.shape[0])
    want = min(max_chunks, (rows + prog - 1) // prog)
    chunks: list[tuple[int, int, int, int]] = []
    try:
        for b in range(want):
            lo = b * prog
            hi = min(rows, (b + 1) * prog)
            bank = bank_offset + b
            if had_mode:
                rb = _get_rot_buf(hi - lo, int(x.shape[1]), bank, x.device)
                x_in = _rotate(x[lo:hi], had_mode, out=rb)
            else:
                x_in = x[lo:hi].contiguous()
            seq = rt.kick(lid, npu.GDN_IN, x_in, bank=bank, rows=prog)
            chunks.append((lo, hi, seq, bank))
    except BaseException:
        for _lo, _hi, seq, bank in chunks:
            _abort_bank(rt, seq, bank, waited=False)
        raise
    return chunks


def _finish_row_chunks(
    rt: npu.NpuRuntime,
    lid: int,
    prog: int,
    n_out: int,
    chunks: list[tuple[int, int, int, int]],
    out: torch.Tensor,
) -> None:
    waited: set[int] = set()
    try:
        for _lo, _hi, seq, bank in chunks:
            rt.wait(seq, bank)
            waited.add(bank)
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
            for i, (lo, hi, _seq, bank) in enumerate(chunks):
                cp, cl = rt.c[bank][npu.GDN_IN]
                c_ptrs.append(cp)
                c_lens.append(cl)
                pitches.append(info.pitch)
                shifts.append(l_shift)
                a_scales.append(rt.a_scale[bank])
                b_scales.append(b_scale)
                outs.append(out[lo:hi])
                tiles.extend([i, hi - lo, n_out, 0, 0, i, 1])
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
                    accumulate=False,
                    wait=False,
                )
    except BaseException:
        for _lo, _hi, seq, bank in chunks:
            _abort_bank(rt, seq, bank, waited=(bank in waited))
        raise
    for _lo, _hi, seq, bank in chunks:
        rt.retire(seq, bank)


def _run_dense_gate_up_slab(
    entry: tuple[
        int, str, torch.Tensor, torch.Tensor | None, int, int, int, int, int, bool
    ],
    x: torch.Tensor,
    out: torch.Tensor,
    prog: int,
    *,
    x_prerotated: bool = False,
) -> None:
    rt = _State.rt
    side = _State.side_stream
    mode = _State.mode
    assert rt is not None and side is not None and mode is not None
    (
        lid_base,
        kind,
        w_ref,
        s_ref,
        n_total,
        k_full,
        n_npu,
        n_chunks,
        _pad_k,
        is_h128,
    ) = entry
    rows = int(x.shape[0])
    k_chunk = mode.k_chunk
    had_mode = _State.hadamard
    shared_h128 = is_h128 and had_mode == 1

    if shared_h128:
        x_npu = x if x_prerotated else _rotate(x, 1)
        x_gpu = x_npu
        side_had = 0
    else:
        x_npu = x
        x_gpu = _rotate(x, 1) if (is_h128 and not x_prerotated) else x
        side_had = had_mode

    cur = torch.cuda.current_stream()
    x_npu.record_stream(side)
    out.record_stream(side)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)

    if n_npu > _MAX_PITCH:
        w0_cols = ((n_npu // 2 + _PANEL_COLS - 1) // _PANEL_COLS) * _PANEL_COLS
        w1_cols = n_npu - w0_cols
        with torch.cuda.stream(side):
            side.wait_event(ev_start)
            xs = [
                _slice_k_chunk(
                    x_npu, c, k_full, k_chunk, need_contiguous=(side_had > 0)
                )
                for c in range(n_chunks)
            ]
            kicked = _kick_k_wave(rt, lid_base, xs, prog, side_had)
        try:
            w_gpu = _dequant_gpu_tail(kind, w_ref, s_ref, n_npu, n_total)
            out_gpu = out[:, n_npu:]
            # Split GPU K-chunks across the 2 NPU column waves so hipBLASLt
            # yields cleanly for Wave 0 epilogue + Wave 1 kick.
            split_k = k_full // 2
            torch.mm(x_gpu[:, :split_k], w_gpu[:, :split_k].t(), out=out_gpu)
            with torch.cuda.stream(side):
                _finish_k_wave(
                    rt,
                    lid_base,
                    kicked,
                    out[:, :w0_cols],
                    rows,
                    w0_cols,
                    prog,
                    accumulate=False,
                )
                kicked = _kick_k_wave(rt, lid_base + n_chunks, xs, prog, side_had)
            torch.addmm(
                out_gpu, x_gpu[:, split_k:], w_gpu[:, split_k:].t(), out=out_gpu
            )
            if kind != "bf16":
                del w_gpu
        except BaseException:
            for seq, bank in kicked:
                _abort_bank(rt, seq, bank, waited=False)
            raise
        with torch.cuda.stream(side):
            _finish_k_wave(
                rt,
                lid_base + n_chunks,
                kicked,
                out[:, w0_cols:n_npu],
                rows,
                w1_cols,
                prog,
                accumulate=False,
            )
            ev_done.record(side)
        cur.wait_event(ev_done)
        return

    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        xs = [
            _slice_k_chunk(x_npu, c, k_full, k_chunk, need_contiguous=(side_had > 0))
            for c in range(n_chunks)
        ]
        kicked = _kick_k_wave(rt, lid_base, xs, prog, side_had)

    try:
        # GPU computes [n_npu, n_total). Unchunked torch.mm is default (faster
        # with side_stream priority=-1); STRIX_NPU_GEMMA4_GU_CHUNK=1 splits into
        # K=k_chunk chunks via mm + addmm for hardware A/B.
        w_gpu = _dequant_gpu_tail(kind, w_ref, s_ref, n_npu, n_total)
        out_gpu = out[:, n_npu:]
        if n_chunks == 1 or not _State.gu_chunk:
            torch.mm(x_gpu, w_gpu.t(), out=out_gpu)
        else:
            torch.mm(x_gpu[:, :k_chunk], w_gpu[:, :k_chunk].t(), out=out_gpu)
            for c in range(1, n_chunks):
                c0 = c * k_chunk
                c1 = min(k_full, (c + 1) * k_chunk)
                torch.addmm(
                    out_gpu, x_gpu[:, c0:c1], w_gpu[:, c0:c1].t(), out=out_gpu
                )
        if kind != "bf16":
            del w_gpu
    except BaseException:
        for seq, bank in kicked:
            _abort_bank(rt, seq, bank, waited=False)
        raise

    with torch.cuda.stream(side):
        _finish_k_wave(
            rt, lid_base, kicked, out[:, :n_npu], rows, n_npu, prog, accumulate=False
        )
        ev_done.record(side)
    cur.wait_event(ev_done)


def _run_dense_down_slab(
    entry: tuple[
        int,
        str,
        torch.Tensor,
        torch.Tensor | None,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        bool,
        int,
    ],
    act: torch.Tensor,
    out: torch.Tensor,
    prog: int,
    *,
    act_prerotated: bool = False,
    had_override: int | None = None,
) -> None:
    rt = _State.rt
    side = _State.side_stream
    mode = _State.mode
    assert rt is not None and side is not None and mode is not None
    (
        lid_base,
        kind,
        w_ref,
        s_ref,
        n_total,
        k_full,
        n_npu,
        n_chunks,
        n_waves,
        _pad_k,
        gpu_chunks,
        is_h128,
        k_chunk,
    ) = entry
    rows = int(act.shape[0])
    banks = mode.banks
    had_mode = _State.hadamard if had_override is None else int(had_override)
    shared_h128 = is_h128 and had_mode == 1
    out_npu = out[:, :n_npu]
    out_gpu = out[:, n_npu:]

    if shared_h128:
        act_npu = act if act_prerotated else _rotate(act, 1)
        act_gpu = act_npu
        side_had = 0
    else:
        act_npu = act
        act_gpu = _rotate(act, 1) if (is_h128 and not act_prerotated) else act
        side_had = had_mode

    cur = torch.cuda.current_stream()
    act_npu.record_stream(side)
    out.record_stream(side)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)
    w0_cnt = min(banks, n_chunks)
    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        xs0 = [
            _slice_k_chunk(
                act_npu, c, k_full, k_chunk, need_contiguous=(side_had > 0)
            )
            for c in range(w0_cnt)
        ]
        kicked: list[tuple[int, int]] | None = _kick_k_wave(
            rt, lid_base, xs0, prog, side_had
        )

    try:
        w_gpu = _dequant_gpu_tail(kind, w_ref, s_ref, n_npu, n_total)
        gpu_step = k_full // gpu_chunks
        for w_idx in range(n_waves):
            if gpu_chunks == n_waves:
                g0 = w_idx * gpu_step
                g1 = g0 + gpu_step
                if w_idx == 0:
                    torch.mm(act_gpu[:, g0:g1], w_gpu[:, g0:g1].t(), out=out_gpu)
                else:
                    torch.addmm(
                        out_gpu, act_gpu[:, g0:g1], w_gpu[:, g0:g1].t(), out=out_gpu
                    )
            elif w_idx == 0:
                torch.mm(act_gpu, w_gpu.t(), out=out_gpu)

            with torch.cuda.stream(side):
                assert kicked is not None
                _finish_k_wave(
                    rt,
                    lid_base + w_idx * banks,
                    kicked,
                    out_npu,
                    rows,
                    n_npu,
                    prog,
                    accumulate=(w_idx > 0),
                )
                kicked = None
                if w_idx + 1 < n_waves:
                    c_base = (w_idx + 1) * banks
                    w_cnt = min(banks, n_chunks - c_base)
                    xs_next = [
                        _slice_k_chunk(
                            act_npu,
                            c_base + b,
                            k_full,
                            k_chunk,
                            need_contiguous=(side_had > 0),
                        )
                        for b in range(w_cnt)
                    ]
                    kicked = _kick_k_wave(
                        rt, lid_base + c_base, xs_next, prog, side_had
                    )
                else:
                    ev_done.record(side)
        if kind != "bf16":
            del w_gpu
    except BaseException:
        if kicked is not None:
            for seq, bank in kicked:
                _abort_bank(rt, seq, bank, waited=False)
        raise

    cur.wait_event(ev_done)


def _fast_rms_norm(
    norm,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
):
    """Invoke vLLM's fused HIP RMSNorm directly, bypassing VLLM_COMPILE's
    eager 'native' IR fallback across 30-60 decoder layers."""
    if (
        getattr(norm, "variance_size_override", None) is None
        and x.is_cuda
        and x.numel() > 0
        and 2 <= x.ndim <= 4
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and hasattr(torch.ops, "_C")
    ):
        has_weight = getattr(norm, "has_weight", True)
        w = norm.weight.data if has_weight else None
        if w is None or (
            w.dtype == x.dtype and w.device == x.device and w.is_contiguous()
        ):
            eps = float(norm.variance_epsilon)
            if residual is None:
                if hasattr(torch.ops._C, "rms_norm"):
                    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
                    torch.ops._C.rms_norm(out, x, w, eps)
                    return out
            elif (
                residual.is_cuda
                and x.ndim == 2
                and residual.ndim == 2
                and x.shape == residual.shape
                and x.dtype == residual.dtype
                and x.stride(-1) == 1
                and residual.stride(-1) == 1
                and hasattr(torch.ops._C, "fused_add_rms_norm")
            ):
                torch.ops._C.fused_add_rms_norm(x, residual, w, eps)
                return x, residual
    if residual is None:
        return norm(x)
    return norm(x, residual)


def _fast_gelu_tanh_and_mul(
    act_fn,
    x: torch.Tensor,
    down_proj=None,
) -> torch.Tensor:
    """Invoke vLLM's fused HIP ``gelu_tanh_and_mul`` directly, bypassing
    VLLM_COMPILE's eager ``forward_native`` fallback."""
    if down_proj is not None:
        from vllm.model_executor.layers.fusion.fused_act_quant import (
            maybe_fused_act_quant,
        )
        from vllm.model_executor.layers.fusion.quant_activation import (
            get_input_quant_key,
        )

        if get_input_quant_key(down_proj) is not None:
            return maybe_fused_act_quant(act_fn, x, down_proj)
    if (
        x.is_cuda
        and x.dim() == 2
        and x.shape[1] > 0
        and x.shape[1] % 2 == 0
        and getattr(act_fn, "approximate", None) == "tanh"
        and hasattr(torch.ops, "_C")
        and hasattr(torch.ops._C, "gelu_tanh_and_mul")
    ):
        xc = x if x.is_contiguous() else x.contiguous()
        out = torch.empty(
            (xc.shape[0], xc.shape[1] // 2), dtype=xc.dtype, device=xc.device
        )
        torch.ops._C.gelu_tanh_and_mul(out, xc)
        return out
    return act_fn(x)


def _fast_rotary_emb(
    rotary_emb,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Invoke vLLM's fused HIP ``rotary_embedding`` directly for Gemma-4 RoPE,
    bypassing VLLM_COMPILE's eager 'native' IR fallback."""
    if (
        q.is_cuda
        and (k is None or k.is_cuda)
        and type(rotary_emb).__name__ in ("RotaryEmbedding", "Gemma4RotaryEmbedding")
        and not getattr(rotary_emb, "use_flashinfer", False)
        and hasattr(rotary_emb, "cos_sin_cache")
        and hasattr(torch.ops, "_C")
        and hasattr(torch.ops._C, "rotary_embedding")
    ):
        cos_sin_cache = rotary_emb.cos_sin_cache
        if cos_sin_cache.device != q.device:
            cos_sin_cache = rotary_emb._match_cos_sin_cache_dtype(q)
        torch.ops._C.rotary_embedding(
            positions,
            q,
            k,
            int(rotary_emb.head_size),
            cos_sin_cache,
            bool(rotary_emb.is_neox_style),
        )
        return q, k
    return rotary_emb(positions, q, k)


def _fast_rms_norm_h128(
    norm,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
):
    """Fused RMSNorm / fused_add_rms_norm + Hadamard-128 via
    ``flint_rms_norm_bf16(..., hadamard128=True)``."""
    if (
        not disabled("flint_norm")
        and getattr(norm, "variance_size_override", None) is None
        and getattr(norm, "has_weight", True)
        and x.is_cuda
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.numel() > 0
        and 128 <= x.shape[1] <= 8192
        and x.shape[1] % 128 == 0
        and hasattr(torch.ops, "strix")
        and hasattr(torch.ops.strix, "flint_rms_norm_bf16")
    ):
        w = norm.weight.data
        if w.dtype == torch.bfloat16 and w.device == x.device and w.is_contiguous():
            eps = float(norm.variance_epsilon)
            if residual is None:
                out = torch.empty_like(x)
                torch.ops.strix.flint_rms_norm_bf16(out, x, w, None, eps, True)
                return out
            if (
                residual.is_cuda
                and residual.ndim == 2
                and residual.shape == x.shape
                and residual.dtype == torch.bfloat16
                and x.stride(1) == 1
                and residual.stride(1) == 1
            ):
                out = torch.empty_like(x)
                torch.ops.strix.flint_rms_norm_bf16(out, x, w, residual, eps, True)
                return out, residual
    if residual is None:
        return _rotate(_fast_rms_norm(norm, x), 1)
    y, r = _fast_rms_norm(norm, x, residual)
    return _rotate(y, 1), r


def _fast_gelu_tanh_and_mul_h128(act_fn, x: torch.Tensor) -> torch.Tensor:
    """Fused ``gelu_pytorch_tanh(g) * u`` + Hadamard-128 in registers."""
    if (
        not disabled("gelu_tanh_mul")
        and x.is_cuda
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.shape[1] > 0
        and (x.shape[1] // 2) % 128 == 0
        and getattr(act_fn, "approximate", None) == "tanh"
        and hasattr(torch.ops, "strix")
        and hasattr(torch.ops.strix, "gelu_tanh_and_mul_bf16")
    ):
        xc = x if x.is_contiguous() else x.contiguous()
        out = torch.empty(
            (xc.shape[0], xc.shape[1] // 2), dtype=xc.dtype, device=xc.device
        )
        torch.ops.strix.gelu_tanh_and_mul_bf16(out, xc, True)
        return out
    return _rotate(_fast_gelu_tanh_and_mul(act_fn, x), 1)


def _fast_gemma4_attn(
    attn,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    *,
    layer_idx: int = -1,
    prog: int = 0,
    in_prerotated: bool = False,
    **kwargs,
) -> torch.Tensor:
    """Fast eager Gemma4Attention using fused HIP QK/V-norm and RoPE, with
    optional XDNA2 NPU column-splits on ``qkv_proj`` and ``o_proj``."""
    rows = int(hidden_states.shape[0])
    if attn.is_kv_shared_layer or attn.fast_prefill_reader_layer_name is not None:
        if attn.is_kv_shared_layer:
            q_entry = _State.qkv_dense_info.get(layer_idx) if layer_idx >= 0 else None
            use_q_npu = (
                q_entry is not None
                and prog > 0
                and rows >= _QKV_MIN_TOKENS
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.dim() == 2
                and int(hidden_states.shape[1]) == q_entry[5]
            )
            if use_q_npu:
                assert q_entry is not None
                q = torch.empty(
                    (rows, q_entry[4]),
                    dtype=torch.bfloat16,
                    device=hidden_states.device,
                )
                for r0 in range(0, rows, prog):
                    r1 = min(rows, r0 + prog)
                    slab_prog = _pick_prog(r1 - r0, _State.sizes)
                    assert slab_prog is not None
                    _run_dense_gate_up_slab(
                        q_entry,
                        hidden_states[r0:r1],
                        q[r0:r1],
                        slab_prog,
                        x_prerotated=in_prerotated,
                    )
            else:
                q, _ = attn.q_proj(hidden_states)
        else:
            qkv, _ = attn.qkv_proj(hidden_states)
            q = qkv[..., : attn.q_size]
        q = _fast_rms_norm(
            attn.q_norm, q.unflatten(-1, (attn.num_heads, attn.head_dim))
        ).flatten(-2, -1)
        q, _ = _fast_rotary_emb(attn.rotary_emb, positions, q, None)
        attn_output = attn.attn(q, None, None)
    else:
        qkv_entry = _State.qkv_dense_info.get(layer_idx) if layer_idx >= 0 else None
        use_qkv_npu = (
            qkv_entry is not None
            and prog > 0
            and rows >= _QKV_MIN_TOKENS
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.dim() == 2
            and int(hidden_states.shape[1]) == qkv_entry[5]
        )
        if use_qkv_npu:
            assert qkv_entry is not None
            qkv = torch.empty(
                (rows, qkv_entry[4]),
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )
            for r0 in range(0, rows, prog):
                r1 = min(rows, r0 + prog)
                slab_prog = _pick_prog(r1 - r0, _State.sizes)
                assert slab_prog is not None
                _run_dense_gate_up_slab(
                    qkv_entry,
                    hidden_states[r0:r1],
                    qkv[r0:r1],
                    slab_prog,
                    x_prerotated=in_prerotated,
                )
        elif in_prerotated:
            qkv = attn.qkv_proj.quant_method.apply_prerotated(
                attn.qkv_proj, hidden_states, None
            )
        else:
            qkv, _ = attn.qkv_proj(hidden_states)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)

        q = _fast_rms_norm(
            attn.q_norm, q.unflatten(-1, (attn.num_heads, attn.head_dim))
        ).flatten(-2, -1)
        k = _fast_rms_norm(
            attn.k_norm, k.unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        ).flatten(-2, -1)
        q, k = _fast_rotary_emb(attn.rotary_emb, positions, q, k)

        v = _fast_rms_norm(
            attn.v_norm, v.unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        ).flatten(-2, -1)
        attn_output = attn.attn(q, k, v)

    op_entry = _State.oproj_dense_info.get(layer_idx) if layer_idx >= 0 else None
    if (
        op_entry is not None
        and prog > 0
        and rows >= _OPROJ_MIN_TOKENS
        and attn_output.is_cuda
        and attn_output.dtype == torch.bfloat16
        and attn_output.dim() == 2
        and int(attn_output.shape[1]) == op_entry[5]
    ):
        output = torch.empty(
            (rows, op_entry[4]), dtype=torch.bfloat16, device=attn_output.device
        )
        for r0 in range(0, rows, prog):
            r1 = min(rows, r0 + prog)
            slab_prog = _pick_prog(r1 - r0, _State.sizes)
            assert slab_prog is not None
            _run_dense_down_slab(
                op_entry,
                attn_output[r0:r1],
                output[r0:r1],
                slab_prog,
                act_prerotated=False,
                had_override=_State.oproj_hadamard,
            )
        return output

    output, _ = attn.o_proj(attn_output)
    return output


def _fast_gemma4_router(router, x: torch.Tensor) -> torch.Tensor:
    """Fast eager Gemma4Router using fused HIP RMSNorm (weightless)."""
    x = _fast_rms_norm(router.norm, x)
    scale = (router.scale * router.root_size).to(x.dtype)
    x.mul_(scale)
    router_logits, _ = router.proj(x)
    return router_logits


def _can_prerotate_mod(mod) -> bool:
    if mod is None or not getattr(mod, "_strix_hadamard128", False):
        return False
    if getattr(mod, "bias", None) is not None or getattr(mod, "tp_size", 1) != 1:
        return False
    qm = getattr(mod, "quant_method", None)
    return qm is not None and hasattr(qm, "apply_prerotated")


def _run_dense_mlp_npu(
    mlp,
    layer_idx: int,
    x: torch.Tensor,
    prog: int,
    *,
    x_prerotated: bool = False,
) -> torch.Tensor:
    rows = int(x.shape[0])
    gu_entry = _State.gu_dense_info.get(layer_idx)
    dn_entry = _State.dn_dense_info.get(layer_idx)
    use_gu = (
        gu_entry is not None
        and rows >= _GU_MIN_TOKENS
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and int(x.shape[1]) == gu_entry[5]
    )
    use_dn = dn_entry is not None and rows >= _DOWN_MIN_TOKENS

    if use_gu:
        assert gu_entry is not None
        n_total = gu_entry[4]
        gate_up = torch.empty((rows, n_total), dtype=torch.bfloat16, device=x.device)
        for r0 in range(0, rows, prog):
            r1 = min(rows, r0 + prog)
            slab_prog = _pick_prog(r1 - r0, _State.sizes)
            assert slab_prog is not None
            _run_dense_gate_up_slab(
                gu_entry,
                x[r0:r1],
                gate_up[r0:r1],
                slab_prog,
                x_prerotated=x_prerotated,
            )
    elif x_prerotated:
        gate_up = mlp.gate_up_proj.quant_method.apply_prerotated(
            mlp.gate_up_proj, x, None
        )
    else:
        gate_up, _ = mlp.gate_up_proj(x)

    if use_dn:
        assert dn_entry is not None
        dn_shared_h128 = bool(dn_entry[11]) and _State.hadamard == 1
        if dn_shared_h128:
            act = _fast_gelu_tanh_and_mul_h128(mlp.act_fn, gate_up)
        else:
            act = _fast_gelu_tanh_and_mul(mlp.act_fn, gate_up)
        if (
            act.is_cuda
            and act.dtype == torch.bfloat16
            and act.dim() == 2
            and int(act.shape[1]) == dn_entry[5]
        ):
            out = torch.empty(
                (rows, dn_entry[4]), dtype=torch.bfloat16, device=act.device
            )
            for r0 in range(0, rows, prog):
                r1 = min(rows, r0 + prog)
                slab_prog = _pick_prog(r1 - r0, _State.sizes)
                assert slab_prog is not None
                _run_dense_down_slab(
                    dn_entry,
                    act[r0:r1],
                    out[r0:r1],
                    slab_prog,
                    act_prerotated=dn_shared_h128,
                )
            return out
        if dn_shared_h128 and _can_prerotate_mod(mlp.down_proj):
            return mlp.down_proj.quant_method.apply_prerotated(mlp.down_proj, act, None)
        out, _ = mlp.down_proj(act)
        return out

    if _can_prerotate_mod(mlp.down_proj):
        act = _fast_gelu_tanh_and_mul_h128(mlp.act_fn, gate_up)
        return mlp.down_proj.quant_method.apply_prerotated(mlp.down_proj, act, None)
    act = _fast_gelu_tanh_and_mul(mlp.act_fn, gate_up, mlp.down_proj)
    out, _ = mlp.down_proj(act)
    return out


def _apply_post_ffn_and_ple(
    layer,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    per_layer_input: torch.Tensor | None,
) -> torch.Tensor:
    hidden_states = _fast_rms_norm(layer.post_feedforward_layernorm, hidden_states)
    hidden_states.add_(residual)

    if per_layer_input is not None and layer.per_layer_input_gate is not None:
        gate = layer.per_layer_input_gate(hidden_states)
        gate = F.gelu(gate, approximate="tanh")
        gated_per_layer = gate * per_layer_input
        per_layer_contribution = layer.per_layer_projection(gated_per_layer)
        per_layer_contribution = _fast_rms_norm(
            layer.post_per_layer_input_norm, per_layer_contribution
        )
        hidden_states.add_(per_layer_contribution)

    hidden_states.mul_(layer.layer_scalar.to(hidden_states.dtype))
    return hidden_states


def _run_layer_dense_npu(
    layer,
    layer_idx: int,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    prog: int,
    per_layer_input: torch.Tensor | None,
    kwargs: dict,
) -> torch.Tensor:
    residual = hidden_states
    attn = layer.self_attn
    qkv_entry = _State.qkv_dense_info.get(layer_idx)
    qkv_use_npu = (
        qkv_entry is not None
        and int(residual.shape[0]) >= _QKV_MIN_TOKENS
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.dim() == 2
        and int(residual.shape[1]) == qkv_entry[5]
    )
    attn_prerot = (
        not attn.is_kv_shared_layer
        and attn.fast_prefill_reader_layer_name is None
        and (
            (bool(qkv_entry[9]) and _State.hadamard == 1)
            if qkv_use_npu
            else _can_prerotate_mod(getattr(attn, "qkv_proj", None))
        )
    )
    if attn_prerot:
        hidden_states = _fast_rms_norm_h128(layer.input_layernorm, residual)
    else:
        hidden_states = _fast_rms_norm(layer.input_layernorm, residual)
    hidden_states = _fast_gemma4_attn(
        attn,
        positions,
        hidden_states,
        layer_idx=layer_idx,
        prog=prog,
        in_prerotated=attn_prerot,
        **kwargs,
    )
    hidden_states = _fast_rms_norm(layer.post_attention_layernorm, hidden_states)

    gu_entry = _State.gu_dense_info.get(layer_idx)
    gu_use_npu = (
        gu_entry is not None
        and int(hidden_states.shape[0]) >= _GU_MIN_TOKENS
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and int(hidden_states.shape[1]) == gu_entry[5]
    )
    mlp_prerot = (
        (bool(gu_entry[9]) and _State.hadamard == 1)
        if gu_use_npu
        else _can_prerotate_mod(getattr(layer.mlp, "gate_up_proj", None))
    )
    if mlp_prerot:
        hidden_states, residual = _fast_rms_norm_h128(
            layer.pre_feedforward_layernorm, hidden_states, residual
        )
    else:
        hidden_states, residual = _fast_rms_norm(
            layer.pre_feedforward_layernorm, hidden_states, residual
        )
    hidden_states = _run_dense_mlp_npu(
        layer.mlp, layer_idx, hidden_states, prog, x_prerotated=mlp_prerot
    )
    return _apply_post_ffn_and_ple(layer, hidden_states, residual, per_layer_input)


def _run_layer_moe_npu(
    layer,
    layer_idx: int,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    prog: int,
    per_layer_input: torch.Tensor | None,
    kwargs: dict,
) -> torch.Tensor:
    rt = _State.rt
    side = _State.side_stream
    mode = _State.mode
    residual = hidden_states
    attn = layer.self_attn
    qkv_entry = _State.qkv_dense_info.get(layer_idx)
    qkv_use_npu = (
        qkv_entry is not None
        and int(residual.shape[0]) >= _QKV_MIN_TOKENS
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.dim() == 2
        and int(residual.shape[1]) == qkv_entry[5]
    )
    attn_prerot = (
        not attn.is_kv_shared_layer
        and attn.fast_prefill_reader_layer_name is None
        and (
            (bool(qkv_entry[9]) and _State.hadamard == 1)
            if qkv_use_npu
            else _can_prerotate_mod(getattr(attn, "qkv_proj", None))
        )
    )
    if attn_prerot:
        hidden_states = _fast_rms_norm_h128(layer.input_layernorm, residual)
    else:
        hidden_states = _fast_rms_norm(layer.input_layernorm, residual)
    hidden_states = _fast_gemma4_attn(
        attn,
        positions,
        hidden_states,
        layer_idx=layer_idx,
        prog=prog,
        in_prerotated=attn_prerot,
        **kwargs,
    )
    hidden_states = _fast_rms_norm(layer.post_attention_layernorm, hidden_states)
    hidden_states, residual = _fast_rms_norm(
        layer.pre_feedforward_layernorm, hidden_states, residual
    )

    gu_entry = _State.gu_moe_info.get(layer_idx)
    dn_moe_entry = _State.dn_moe_info.get(layer_idx)
    dn_entry = _State.dn_dense_info.get(layer_idx)
    rows = int(hidden_states.shape[0])
    if (
        rt is not None
        and side is not None
        and mode is not None
        and gu_entry is not None
        and layer.enable_moe_block
        and rows >= _MIN_TOKENS
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and int(hidden_states.shape[1]) == mode.k_chunk
    ):
        lid, n_gu_out, gu_is_h128 = gu_entry
        had_mode = _State.hadamard
        if gu_is_h128 and had_mode == 1:
            x_moe_npu = _rotate(hidden_states, 1)
            moe_side_had = 0
        else:
            x_moe_npu = hidden_states
            moe_side_had = had_mode
        chain_full_dn = dn_moe_entry is not None and rows >= _DOWN_MIN_TOKENS
        gate_up = torch.empty(
            (rows, n_gu_out), dtype=torch.bfloat16, device=hidden_states.device
        )
        cur = torch.cuda.current_stream()
        x_moe_npu.record_stream(side)
        gate_up.record_stream(side)
        ev_start = torch.cuda.Event()
        ev_done = torch.cuda.Event()
        ev_start.record(cur)

        # When grouped-MoE w13 is active on moe_26b, reserve bank (banks - 1)
        # for routed experts so mlp.gate_up_proj uses banks [0, banks - 1)
        # without bank contention.
        use_moe_npu = (
            _State.moe_e_npu > 0
            and layer_idx in rt.moe_pitch
            and rows >= npu_moe.min_tokens()
            and rt.banks >= 3
        )
        # Disjoint banks when npu_moe is active: bank 0 = gate_up, bank 1 = down,
        # bank 2 = routed MoE w13, so prepare_bank never blocks on the same layer's
        # earlier kick!
        mlp_banks = 1 if use_moe_npu else rt.banks
        dn_bank_off = 1 if use_moe_npu else 0
        moe_bank = rt.banks - 1
        slab_step = prog * mlp_banks
        slab1 = min(rows, slab_step)
        hidden_states_1: torch.Tensor | None = None
        with torch.cuda.stream(side):
            side.wait_event(ev_start)
            first_chunks = _kick_row_chunks(
                rt, lid, x_moe_npu[:slab1], prog, mlp_banks, moe_side_had
            )
            if use_moe_npu:
                # Enqueue the entire dense MLP branch (gate_up finish -> gelu ->
                # down_proj -> post_ffn_norm_1) asynchronously on side_stream
                # BEFORE entering layer.experts so npu_moe's counts sync never
                # delays mlp.down_proj behind GPU routed MoE.
                _finish_row_chunks(rt, lid, prog, n_gu_out, first_chunks, gate_up)
                first_chunks = []
                for slab0 in range(slab_step, rows, slab_step):
                    slab_hi = min(rows, slab0 + slab_step)
                    more = _kick_row_chunks(
                        rt, lid, x_moe_npu[slab0:slab_hi], prog, mlp_banks, moe_side_had
                    )
                    _finish_row_chunks(
                        rt,
                        lid,
                        prog,
                        n_gu_out,
                        [(slab0 + lo, slab0 + hi, seq, bank) for lo, hi, seq, bank in more],
                        gate_up,
                    )
                if chain_full_dn:
                    assert dn_moe_entry is not None
                    dn_lid, dn_n_out, dn_k_in, dn_is_h128, dn_k_chunk = dn_moe_entry
                    act = _fast_gelu_tanh_and_mul(layer.mlp.act_fn, gate_up)
                    if (
                        act.is_cuda
                        and act.dtype == torch.bfloat16
                        and act.dim() == 2
                        and int(act.shape[1]) == dn_k_in
                    ):
                        mlp_out = torch.empty(
                            (rows, dn_n_out), dtype=torch.bfloat16, device=act.device
                        )
                        dn_side_had = 0 if (dn_is_h128 and had_mode == 1) else had_mode
                        for slab0 in range(0, rows, slab_step):
                            slab_hi = min(rows, slab0 + slab_step)
                            act_pad = _slice_k_chunk(
                                act[slab0:slab_hi],
                                0,
                                dn_k_in,
                                dn_k_chunk,
                                need_contiguous=(dn_side_had > 0),
                            )
                            dn_chunks = _kick_row_chunks(
                                rt, dn_lid, act_pad, prog, mlp_banks, dn_side_had,
                                bank_offset=dn_bank_off,
                            )
                            _finish_row_chunks(
                                rt,
                                dn_lid,
                                prog,
                                dn_n_out,
                                [
                                    (slab0 + lo, slab0 + hi, seq, bank)
                                    for lo, hi, seq, bank in dn_chunks
                                ],
                                mlp_out,
                            )
                        hidden_states_1 = _fast_rms_norm(
                            layer.post_feedforward_layernorm_1, mlp_out
                        )
                        hidden_states_1.record_stream(cur)
                ev_done.record(side)

        # GPU executes router + routed experts while NPU computes mlp.gate_up_proj
        # (+ mlp.down_proj, then routed experts [0, moe_e_npu) w13 on moe_bank).
        try:
            hidden_states_2 = _fast_rms_norm(layer.pre_feedforward_layernorm_2, residual)
            router_logits = _fast_gemma4_router(layer.router, residual)
            if use_moe_npu:
                prev_ctx = npu_moe.set_active(
                    npu_moe.ActiveMoe(
                        rt=rt,
                        group_id=layer_idx,
                        bank=moe_bank,
                        side_stream=side,
                        hadamard=had_mode,
                        is_h128=_State.moe_is_h128,
                        e_npu=_State.moe_e_npu,
                        min_tokens=npu_moe.min_tokens(),
                        max_row_frac=npu_moe.max_row_frac(0.24),
                    )
                )
                try:
                    hidden_states_2 = layer.experts(hidden_states_2, router_logits)
                finally:
                    npu_moe.set_active(prev_ctx)
            else:
                hidden_states_2 = layer.experts(hidden_states_2, router_logits)
            hidden_states_2 = _fast_rms_norm(
                layer.post_feedforward_layernorm_2, hidden_states_2
            )
        except BaseException:
            for _lo, _hi, seq, bank in first_chunks:
                _abort_bank(rt, seq, bank, waited=False)
            raise

        if not use_moe_npu:
            with torch.cuda.stream(side):
                _finish_row_chunks(rt, lid, prog, n_gu_out, first_chunks, gate_up)
                for slab0 in range(slab_step, rows, slab_step):
                    slab_hi = min(rows, slab0 + slab_step)
                    more = _kick_row_chunks(
                        rt, lid, x_moe_npu[slab0:slab_hi], prog, mlp_banks, moe_side_had
                    )
                    _finish_row_chunks(
                        rt,
                        lid,
                        prog,
                        n_gu_out,
                        [(slab0 + lo, slab0 + hi, seq, bank) for lo, hi, seq, bank in more],
                        gate_up,
                    )
                if chain_full_dn:
                    assert dn_moe_entry is not None
                    dn_lid, dn_n_out, dn_k_in, dn_is_h128, dn_k_chunk = dn_moe_entry
                    act = _fast_gelu_tanh_and_mul(layer.mlp.act_fn, gate_up)
                    if (
                        act.is_cuda
                        and act.dtype == torch.bfloat16
                        and act.dim() == 2
                        and int(act.shape[1]) == dn_k_in
                    ):
                        mlp_out = torch.empty(
                            (rows, dn_n_out), dtype=torch.bfloat16, device=act.device
                        )
                        dn_side_had = 0 if (dn_is_h128 and had_mode == 1) else had_mode
                        for slab0 in range(0, rows, slab_step):
                            slab_hi = min(rows, slab0 + slab_step)
                            act_pad = _slice_k_chunk(
                                act[slab0:slab_hi],
                                0,
                                dn_k_in,
                                dn_k_chunk,
                                need_contiguous=(dn_side_had > 0),
                            )
                            dn_chunks = _kick_row_chunks(
                                rt, dn_lid, act_pad, prog, mlp_banks, dn_side_had,
                                bank_offset=dn_bank_off,
                            )
                            _finish_row_chunks(
                                rt,
                                dn_lid,
                                prog,
                                dn_n_out,
                                [
                                    (slab0 + lo, slab0 + hi, seq, bank)
                                    for lo, hi, seq, bank in dn_chunks
                                ],
                                mlp_out,
                            )
                        hidden_states_1 = _fast_rms_norm(
                            layer.post_feedforward_layernorm_1, mlp_out
                        )
                        hidden_states_1.record_stream(cur)
                ev_done.record(side)
        cur.wait_event(ev_done)

        if hidden_states_1 is None:
            if dn_entry is not None and rows >= _DOWN_MIN_TOKENS:
                act = _fast_gelu_tanh_and_mul(layer.mlp.act_fn, gate_up)
                if (
                    act.is_cuda
                    and act.dtype == torch.bfloat16
                    and act.dim() == 2
                    and int(act.shape[1]) == dn_entry[5]
                ):
                    mlp_out = torch.empty(
                        (rows, dn_entry[4]), dtype=torch.bfloat16, device=act.device
                    )
                    for r0 in range(0, rows, prog):
                        r1 = min(rows, r0 + prog)
                        slab_prog = _pick_prog(r1 - r0, _State.sizes)
                        assert slab_prog is not None
                        _run_dense_down_slab(
                            dn_entry,
                            act[r0:r1],
                            mlp_out[r0:r1],
                            slab_prog,
                            act_prerotated=False,
                        )
                else:
                    mlp_out, _ = layer.mlp.down_proj(act)
            else:
                act = _fast_gelu_tanh_and_mul(
                    layer.mlp.act_fn, gate_up, layer.mlp.down_proj
                )
                mlp_out, _ = layer.mlp.down_proj(act)
            hidden_states_1 = _fast_rms_norm(layer.post_feedforward_layernorm_1, mlp_out)
        hidden_states_1.add_(hidden_states_2)
        return _apply_post_ffn_and_ple(layer, hidden_states_1, residual, per_layer_input)

    # Fallback: stock Gemma4DecoderLayer MLP + MoE order (with fused HIP norms/act).
    gate_up, _ = layer.mlp.gate_up_proj(hidden_states)
    act = _fast_gelu_tanh_and_mul(layer.mlp.act_fn, gate_up, layer.mlp.down_proj)
    hidden_states, _ = layer.mlp.down_proj(act)
    if layer.enable_moe_block:
        hidden_states_1 = _fast_rms_norm(
            layer.post_feedforward_layernorm_1, hidden_states
        )
        hidden_states_2 = _fast_rms_norm(layer.pre_feedforward_layernorm_2, residual)
        router_logits = _fast_gemma4_router(layer.router, residual)
        hidden_states_2 = layer.experts(hidden_states_2, router_logits)
        hidden_states_2 = _fast_rms_norm(
            layer.post_feedforward_layernorm_2, hidden_states_2
        )
        hidden_states_1.add_(hidden_states_2)
        hidden_states = hidden_states_1
    return _apply_post_ffn_and_ple(layer, hidden_states, residual, per_layer_input)


def _npu_forward(
    inner,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor | None,
    per_layer_inputs: torch.Tensor | None,
    **kwargs,
):
    rt = _State.rt
    mode = _State.mode
    if rt is None or mode is None:
        return None
    if getattr(inner, "fast_prefill_enabled", False):
        return None

    from vllm.distributed import get_pp_group

    pp_group = get_pp_group()
    if not (pp_group.is_first_rank and pp_group.is_last_rank):
        return None

    n = int(positions.shape[-1])
    prog = _pick_prog(n, _State.sizes)
    if prog is None:
        return None

    if inputs_embeds is not None:
        hidden_states = inputs_embeds
        per_layer_inputs = inner.project_per_layer_inputs(
            hidden_states, per_layer_inputs
        )
    else:
        if input_ids is None:
            return None
        hidden_states = inner.embed_input_ids(input_ids)
        per_layer_embeds = inner.get_per_layer_inputs(input_ids)
        per_layer_inputs = inner.project_per_layer_inputs(
            hidden_states, per_layer_embeds
        )

    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.dim() != 2
        or int(hidden_states.shape[-1]) != mode.hidden_size
    ):
        return None

    t0 = time.perf_counter()
    if _STATS:
        rt.take_stats()

    aux_hidden_states = inner._maybe_add_hidden_state([], 0, hidden_states, None)
    for layer_idx, layer in enumerate(
        islice(inner.layers, inner.start_layer, inner.end_layer),
        start=inner.start_layer,
    ):
        layer_per_input = (
            per_layer_inputs[:, layer_idx, :]
            if per_layer_inputs is not None
            else None
        )
        if mode.is_moe:
            hidden_states = _run_layer_moe_npu(
                layer, layer_idx, positions, hidden_states, prog, layer_per_input, kwargs
            )
        else:
            hidden_states = _run_layer_dense_npu(
                layer, layer_idx, positions, hidden_states, prog, layer_per_input, kwargs
            )
        inner._maybe_add_hidden_state(
            aux_hidden_states, layer_idx + 1, hidden_states, None
        )

    hidden_states = _fast_rms_norm(inner.norm, hidden_states)

    if _STATS:
        torch.cuda.current_stream().synchronize()
    try:
        rt.check()
    except RuntimeError as e:
        _fail("a failed NPU chain", e)
        raise

    _State.last_time = time.monotonic()

    if _STATS:
        v = rt.take_stats()
        i = 3 * npu.GDN_IN
        rec = {
            "mode": mode.name,
            "tokens": n,
            "wall_ms": round((time.perf_counter() - t0) * 1e3, 2),
            "prog": prog,
            "chains": v[i] if len(v) > i + 2 else 0,
            "busy_ms": round(v[i + 1] / 1e6, 2) if len(v) > i + 2 else 0.0,
            "k2d_ms": round(v[i + 2] / 1e6, 2) if len(v) > i + 2 else 0.0,
            "counters": rt.counters(),
        }
        with open(_STATS, "a") as f:
            f.write(json.dumps(rec) + "\n")

    if len(aux_hidden_states) > 0:
        return hidden_states, aux_hidden_states
    return hidden_states


def _should_attempt_npu(inner, positions, intermediate_tensors) -> bool:
    if (
        intermediate_tensors is not None
        or _State.failed
        or getattr(inner, "fast_prefill_enabled", False)
    ):
        return False
    n = int(positions.shape[-1])
    if n < _MIN_TOKENS:
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    return True


def _make_causal_forward(orig_forward):
    @npu.releases_kv_reserve
    def causal_forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        inner = self.model
        if _should_attempt_npu(inner, positions, intermediate_tensors):
            from vllm.forward_context import (
                get_forward_context,
                is_forward_context_available,
            )

            if not _State.tried:
                _open(inner)
            # During startup profile_run (attn_metadata is None), let the
            # original forward compile Gemma4Model under the KV reservation.
            profile = (
                is_forward_context_available()
                and get_forward_context().attn_metadata is None
            )
            if _State.rt is not None and not _State.failed and not profile:
                ple = kwargs.pop("per_layer_inputs", None)
                out = _npu_forward(
                    inner, input_ids, positions, inputs_embeds, ple, **kwargs
                )
                if out is not None:
                    return out
                if ple is not None:
                    kwargs["per_layer_inputs"] = ple
        return orig_forward(
            self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )

    causal_forward._strix_gemma4_npu = True  # type: ignore[attr-defined]
    return causal_forward


def _make_cg_forward(orig_forward):
    @npu.releases_kv_reserve
    def cg_forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        inner = self.language_model.model
        if _should_attempt_npu(inner, positions, intermediate_tensors):
            from vllm.forward_context import (
                get_forward_context,
                is_forward_context_available,
            )

            if not _State.tried:
                _open(inner)
            profile = (
                is_forward_context_available()
                and get_forward_context().attn_metadata is None
            )
            if _State.rt is not None and not _State.failed and not profile:
                per_layer_inputs = (
                    self._per_layer_embeddings_on(inputs_embeds.device)[
                        : inputs_embeds.shape[0]
                    ]
                    if getattr(self, "per_layer_embeddings", None) is not None
                    and inputs_embeds is not None
                    else None
                )
                out = _npu_forward(
                    inner,
                    input_ids,
                    positions,
                    inputs_embeds,
                    per_layer_inputs,
                    **kwargs,
                )
                if out is not None:
                    return out
        return orig_forward(
            self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )

    cg_forward._strix_gemma4_npu = True  # type: ignore[attr-defined]
    return cg_forward


def register() -> None:
    if not enabled():
        return
    targets()  # validate STRIX_NPU_GEMMA4 at startup

    patched = 0
    try:
        from vllm.model_executor.models import gemma4 as g4

        cls = getattr(g4, "Gemma4ForCausalLM", None)
        if cls is not None and not getattr(cls.forward, "_strix_gemma4_npu", False):
            cls.forward = _make_causal_forward(cls.forward)
            patched += 1
    except ImportError:
        pass

    try:
        from vllm.model_executor.models import gemma4_mm as g4mm

        cg_cls = getattr(g4mm, "Gemma4ForConditionalGeneration", None)
        if cg_cls is not None and not getattr(
            cg_cls.forward, "_strix_gemma4_npu", False
        ):
            cg_cls.forward = _make_cg_forward(cg_cls.forward)
            patched += 1
    except ImportError:
        pass

    if patched:
        _logger().info(
            "libstrix: npu prefill patch installed for Gemma4 (%s, patched=%d)",
            "STRIX_ENABLE=npu" if npu.forced() else f"{npu.DEVICE} found",
            patched,
        )
