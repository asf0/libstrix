# SPDX-License-Identifier: GPL-3.0-only
"""Mistral Large 5 (NemoChonk-Nano-95B) prefill on the XDNA2 NPU.

Auto-enabled where the NPU is usable (npu.unavailable() is None) and
`--gpu-memory-utilization` is at most STRIX_NPU_MAX_UTIL (0.82);
STRIX_ENABLE=npu forces it past both checks, STRIX_DISABLE=npu wins. Steps of
STRIX_NPU_MIN_TOKENS (default 1,024) rows or
more, outside CUDA-graph capture, run eagerly through this module's layer loop
so `Mistral5Model`'s `@support_torch_compile` graph and decode CUDA graphs
stay untouched.

All three NemoChonk checkpoint formats are supported:
  * BF16 weights (`weight` bf16)
  * MXFP8 weights (`weight` float8_e4m3fn + `weight_scale` uint8 e8m0)
  * MXFP4 weights (`weight` uint8 packed e2m1 + `weight_scale` uint8 e8m0)

During `_open` (run on the first long step, vLLM's startup profile run), each
weight is dequantized one layer at a time into BF16 and handed to
`NpuRuntime.open(..., k=hidden_size)` (`K = 3,072`, native chain width via
existing embedded AIE2P ELFs; `npu.reserve_for_kv_sizing` reserves the pinned
host bytes while vLLM sizes the KV cache).

All sites share ONE `GDN_IN` runtime (`pitch = 16,800`, `K = 3,072`) and ONE
program row count `prog` per step (zero hardware context switches):

  * `in_proj` (32 GDN layers): `wqkv_gate` (`18,432 x 3,072`), row-split with
    the NPU taking columns `[0, 16,800)` of the last `split_s` rows while the
    GPU computes the first `n - split_s` rows and trailing `1,632` columns.
  * `shared` (28 MoE layers): `shared_experts.w1` (`4,096 x 3,072`, 4 of 14
    panels), kicked in chunks of `prog` rows across up to `banks` banks before
    the routed MoE path runs on the GPU (~35-42 ms/layer at 8k), then waited
    and epilogued after routed experts finish.
  * `shared_down` (28 MoE layers, opt-in): `shared_experts.w2` (`3,072 x 4,096`,
    3 of 14 panels, 2 chunks of `K = 3,072` with chunk 1 zero-padded by 2,048
    cols; or 1 chunk zero-padded when `K_in <= K`). Auto-enables `shared` and
    runs `shared_w1 -> clamped_relu2 -> shared_w2` on high-priority
    `side_stream(priority=-1)` hidden behind GPU routed MoE. Optional
    `STRIX_NPU_MISTRAL5_SD_HADAMARD=0|2` (default `0`) applies `rht2_bf16`
    rotation to `shared_down` chunks if non-negative `ClampedReLU2` causes
    C16 saturations.
  * `mlp` (4 dense FFN layers): `w1` (`12,288 x 3,072`, 11 of 14 panels),
    row-split with zero trailing columns.
  * `qkv` (8 Sparse MQA layers): `qkv_proj`, row-split when `n_out <= 16,800`.
  * `o_proj` (8 Sparse MQA layers, `>= 4096` tok): `o_proj` (`3,072 x 4,096`),
    2-chunk `K = 3,072` column-split (`STRIX_NPU_MISTRAL5_OPROJ_COLS=1200`)
    on `side_stream`, hidden behind `down` + GPU tail.
  * `down` (28 MoE layers): `routed_expert_down_proj` (`768 x 3,072`, 1 of 14
    panels), kicked right after `in_proj`/`qkv` retires so it hides behind
    `self_attn` core, `wide_residual_write_read_norm`, and `moe.gate`.

STRIX_NPU_MISTRAL5 picks targets (default `in_proj,shared,shared_down,mlp,mlp_down,qkv,o_proj,down`).
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import ClassVar

import strix
import torch
import torch.nn.functional as F

from strix_vllm import disabled, npu
from strix_vllm.models.mistral5.abliteration import (
    has_bound_attn_projection,
    has_bound_projection,
    layer_at,
    project_post_attn,
    project_post_layer,
    validate_residual_dtype,
)
from strix_vllm.models.mistral5.ops import call_routed_experts_normed

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "1024")
_DEFAULT_SIZES = "544,1024,2048,4096,4608"
_DEFAULT_SIZES_BF16 = "544,896,1792,3584"
_SIZES_IN = npu.sizes(_DEFAULT_SIZES)
_RATIO = float(os.environ.get("STRIX_NPU_SPLIT_RATIO") or "1.05")
_LAT = float(os.environ.get("STRIX_NPU_SPLIT_LAT") or "400.0")
_STATS = os.environ.get("STRIX_NPU_STATS") or ""
_DIAG_ON = int(os.environ.get("STRIX_NPU_DIAG") or "0") > 0
_WAKE_MS = float(os.environ.get("STRIX_NPU_WAKE_MS") or "140")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")

_DEFAULT_TARGETS = "in_proj,shared,shared_down,mlp,mlp_down,qkv,o_proj,down"
_VALID_TARGETS = frozenset(
    ("in_proj", "shared", "shared_down", "mlp", "mlp_down", "qkv", "o_proj", "down")
)

# Disjoint layer-id spaces inside the single GDN_IN runtime.
_IN_ID = 0
_SHARED_ID = 1000
_MLP_ID = 2000
_QKV_ID = 3000
_DOWN_ID = 4000
_SHARED_DN_ID = 5000  # lid = _SHARED_DN_ID + idx * 2 + chunk (0 or 1)
_MLP_DN_ID = 6000     # lid = _MLP_DN_ID + idx * 4 + chunk (0..3)
_OPROJ_ID = 7000      # lid = _OPROJ_ID + idx * 2 + chunk (0 or 1)
_OPROJ_NPU_COLS = int(os.environ.get("STRIX_NPU_MISTRAL5_OPROJ_COLS") or "1200")
_OPROJ_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MISTRAL5_OPROJ_MIN_TOKENS") or "4096")
_MLP_DOWN_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MISTRAL5_MLP_DOWN_MIN_TOKENS") or "4096")

# Calibrated K=3072 NPU time model (so adaptive `slow` stays ~1.00).
_BUSY_FIXED = 2.55
_BUSY_ROW = 3.20e-3
_PANELS = 14
_LAYER_MS_PER_ROW = 0.011
_WQKV_TOTAL_COLS = 18432


def targets(raw: str | None = None) -> frozenset[str]:
    """STRIX_NPU_MISTRAL5 parsed (default `in_proj,shared,shared_down,mlp,mlp_down,qkv,o_proj,down`)."""
    use = raw if raw is not None else os.environ.get("STRIX_NPU_MISTRAL5", "")
    if not use.strip():
        use = _DEFAULT_TARGETS
    names = {part.strip() for part in use.split(",") if part.strip()}
    bad = sorted(names - _VALID_TARGETS)
    if bad:
        raise ValueError(
            f"STRIX_NPU_MISTRAL5: unknown {bad}; "
            "use in_proj, shared, shared_down, mlp, mlp_down, qkv, o_proj, down"
        )
    if "shared_down" in names and "shared" not in names:
        names.add("shared")
    return frozenset(names)


def _parse_sd_hadamard(raw: str | None = None) -> int:
    """Parse STRIX_NPU_MISTRAL5_SD_HADAMARD (0 = off, 2 = rht2_bf16)."""
    use = (
        raw
        if raw is not None
        else os.environ.get("STRIX_NPU_MISTRAL5_SD_HADAMARD", "")
    )
    if not use.strip():
        return 0
    mode = int(use.strip())
    if mode not in (0, 2):
        raise ValueError(
            f"STRIX_NPU_MISTRAL5_SD_HADAMARD: expected 0 or 2, got {mode}"
        )
    return mode


def _split_pad_k_chunks(t: torch.Tensor, k: int) -> tuple[torch.Tensor, ...]:
    """Split a 2D tensor `[rows, K_in]` into 1 or 2 contiguous chunks, keeping
    native NPU K widths (`512..3200` multiple of 128) unpadded and only
    zero-padding non-native remainders to width `k`."""
    if t.dim() != 2:
        raise ValueError(f"expected 2D tensor, got shape {tuple(t.shape)}")
    k_in = int(t.shape[1])
    if k_in <= 0 or k_in > 2 * k:
        raise ValueError(f"K_in={k_in} not in (0, {2 * k}] for k={k}")
    if k_in <= k:
        c0 = t if (k_in == k or npu.valid_k(k_in)) else F.pad(t, (0, k - k_in))
        return (c0.contiguous(),)
    c0 = t[:, :k].contiguous()
    rem = k_in - k
    c1 = t[:, k:]
    if rem < k and not npu.valid_k(rem):
        c1 = F.pad(c1, (0, k - rem))
    return (c0, c1.contiguous())


def _rotate_sd(x: torch.Tensor, mode: int) -> torch.Tensor:
    """Optionally apply orthogonal `rht2_bf16` rotation along `k` for
    `shared_down` chunks: `(a @ Q) @ (W @ Q)^T == a @ W^T`."""
    if mode < 2:
        return x
    xc = x.contiguous()
    out = torch.empty_like(xc)
    torch.ops.strix.rht2_bf16(xc, out)
    return out


def enabled() -> bool:
    """Auto-enabled where the NPU is usable (or forced with STRIX_ENABLE=npu);
    STRIX_DISABLE=npu turns it off."""
    return not disabled("npu") and (npu.forced() or npu.unavailable() is None)


def _cold_after() -> float:
    dev = "/sys/class/accel/accel0/device/power/"
    try:
        with open(dev + "control") as f:
            if f.read().strip() == "on":
                return float("inf")
        with open(dev + "autosuspend_delay_ms") as f:
            ms = int(f.read().strip())
        return float("inf") if ms < 0 else 0.8 * ms / 1e3
    except (OSError, ValueError):
        return 4.0


_COLD_AFTER = _cold_after()


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.strix_vllm.models.mistral5.npu")


def _linear_spec(mod, expected_k: int) -> tuple[int, int, str] | None:
    """(n_out, k_in, kind) for a no-bias TP=1 BF16/MXFP8/MXFP4/LUT16/dense_w8 linear, or None."""
    if mod is None:
        return None
    if getattr(mod, "bias", None) is not None:
        return None
    if getattr(mod, "tp_size", 1) != 1:
        return None
    p8_drop = npu.dense_w8_dropped_params(mod)
    if p8_drop is not None:
        w_q, _w_s, gs = p8_drop
        if int(w_q.shape[1]) == expected_k:
            return int(w_q.shape[0]), expected_k, f"ct_w8g{gs}"
        return None
    w = getattr(mod, "weight", None)
    if w is None or w.dim() != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        return None
    n_out = int(w.shape[0])
    if w.dtype == torch.bfloat16 and int(w.shape[1]) == expected_k:
        return n_out, expected_k, "bf16"
    s = getattr(mod, "weight_scale", None)
    if s is None or s.dim() != 2:
        return None
    overlay_kind = getattr(mod, "_strix_overlay_kind", None)
    if (
        overlay_kind == "lut16g32"
        and w.dtype == torch.uint8
        and int(w.shape[1]) * 2 == expected_k
        and s.dtype == torch.bfloat16
        and tuple(s.shape) == (n_out, expected_k // 32)
    ):
        return n_out, expected_k, "lut16"
    if (
        overlay_kind == "w5g32"
        and w.dtype == torch.uint8
        and expected_k % 32 == 0
        and int(w.shape[1]) == (expected_k // 8) * 5
        and s.dtype == torch.bfloat16
        and tuple(s.shape) == (n_out, expected_k // 32)
    ):
        return n_out, expected_k, "w5"
    if (
        overlay_kind in ("w8g32", "w8g128")
        and w.dtype == torch.uint8
        and int(w.shape[1]) == expected_k
        and s.dtype == torch.bfloat16
    ):
        g = 128 if overlay_kind == "w8g128" else 32
        if tuple(s.shape) == (n_out, expected_k // g):
            return n_out, expected_k, overlay_kind
    if s.dtype != torch.uint8:
        return None
    if tuple(s.shape) != (n_out, expected_k // 32):
        return None
    if w.dtype == torch.float8_e4m3fn and int(w.shape[1]) == expected_k:
        return n_out, expected_k, "mxfp8"
    if w.dtype == torch.uint8 and int(w.shape[1]) * 2 == expected_k:
        return n_out, expected_k, "mxfp4"
    return None


def _extract_bf16_slice(mod, kind: str, n_cols: int) -> torch.Tensor:
    """Dequantize/slice `[0:n_cols, :]` to contiguous BF16 (one layer at a time).

    If the overlaid linear carries `_strix_hadamard128=True`, un-rotate once at
    load time (H128 is symmetric/orthogonal) so the NPU stays in un-rotated
    activation space consistently across all targets."""
    if kind.startswith("ct_w8g"):
        p8 = npu.w8_packed_params(mod)
        if p8 is None:
            raise ValueError(f"module missing W8A16 parameters for kind {kind!r}")
        w_q, w_s, gs = p8
        w_bf16 = npu.dequant_w8_rows(w_q[:n_cols], w_s[:n_cols], gs)
        if getattr(mod, "_strix_hadamard128", False):
            return npu.rotate_bf16(w_bf16, 1)
        return w_bf16
    w = mod.weight[:n_cols].detach()
    if kind == "bf16":
        w_bf16 = w.contiguous()
    elif kind in ("w8g32", "w8g128"):
        g = 128 if kind == "w8g128" else 32
        s = mod.weight_scale[:n_cols].detach()
        w_bf16 = npu.dequant_w8_rows(w, s, g)
    else:
        s = mod.weight_scale[:n_cols].detach()
        if not w.is_contiguous():
            w = w.contiguous()
        if not s.is_contiguous():
            s = s.contiguous()
        if kind == "mxfp8":
            w_bf16 = torch.ops.strix.mxfp8_dequant(w, s)
        elif kind == "mxfp4":
            w_bf16 = torch.ops.strix.mxfp4_dequant(w, s)
        elif kind == "lut16":
            w_bf16 = torch.ops.strix.lut16_dequant(w, s)
        elif kind == "w5":
            w_bf16 = torch.ops.strix.w5_dequant(w, s)
        else:
            raise ValueError(f"unsupported linear kind {kind!r}")
    if getattr(mod, "_strix_hadamard128", False):
        return npu.rotate_bf16(w_bf16, 1)
    return w_bf16


def _can_zero_copy_dequant(
    kind: str, x_slice: torch.Tensor, w: torch.Tensor, s: torch.Tensor
) -> bool:
    if x_slice.dim() != 2 or x_slice.dtype != torch.bfloat16:
        return False
    m, k = int(x_slice.shape[0]), int(x_slice.shape[1])
    if m <= 8 or k >= 16384 or not x_slice.is_contiguous():
        return False
    if kind == "mxfp4":
        name, _ = torch.ops.strix.linear_mxfp4_choose(x_slice, w, s, None)
        return name == "mxfp4_dequant"
    if kind == "mxfp8":
        name, _ = torch.ops.strix.linear_mxfp8_choose(x_slice, w, s, None)
        return name == "mxfp8_dequant"
    if kind == "lut16":
        name, _ = torch.ops.strix.linear_lut16_choose(x_slice, w, s, None)
        return name == "lut16_dequant"
    if kind == "w5":
        # w5_dequant + hipBLASLt torch.mm beats w5_wmma_gemm on K=3072 (M>=1536)
        # and K=4096 (M>=4096, e.g. Sparse MQA o_proj col-slice) and writes
        # zero-copy straight into strided out_slice.
        if (k == 3072 and m >= 1536) or (k == 4096 and m >= 4096):
            return True
        name, _ = torch.ops.strix.linear_w5_choose(x_slice, w, s, None)
        return name == "w5_dequant"
    if kind in ("w8g32", "w8g128"):
        return m >= 2048
    return False


def _linear_n_out(mod, kind: str) -> int:
    if kind.startswith("ct_w8g"):
        p8 = npu.w8_packed_params(mod)
        if p8 is not None:
            return int(p8[0].shape[0])
    return int(mod.weight.shape[0])


def _run_linear(mod, kind: str, x_slice: torch.Tensor, out_slice: torch.Tensor) -> None:
    """Compute `mod(x_slice)` into `out_slice` (zero-copy for bf16/dequant+mm)."""
    if kind == "bf16":
        torch.mm(x_slice, mod.weight.t(), out=out_slice)
        return
    if kind.startswith("ct_w8g"):
        res = mod(x_slice)
        out_slice.copy_(res[0] if isinstance(res, tuple) else res)
        return
    w = mod.weight
    s = mod.weight_scale
    if (
        w.stride(1) == 1
        and s.stride(1) == 1
        and w.stride(0) % 16 == 0
        and _can_zero_copy_dequant(kind, x_slice, w, s)
    ):
        x_in = (
            npu.rotate_bf16(x_slice, 1)
            if getattr(mod, "_strix_hadamard128", False)
            else x_slice
        )
        if kind in ("w8g32", "w8g128"):
            g = 128 if kind == "w8g128" else 32
            w_bf16 = npu.dequant_w8_rows(w, s, g)
        else:
            if kind == "mxfp4":
                dq = torch.ops.strix.mxfp4_dequant
            elif kind == "lut16":
                dq = torch.ops.strix.lut16_dequant
            elif kind == "w5":
                dq = torch.ops.strix.w5_dequant
            else:
                dq = torch.ops.strix.mxfp8_dequant
            w_bf16 = dq(w, s)
        torch.mm(x_in, w_bf16.t(), out=out_slice)
        return
    res = mod(x_slice)
    out_slice.copy_(res[0] if isinstance(res, tuple) else res)


def _run_linear_col_slice(
    mod, kind: str, x_slice: torch.Tensor, col_start: int, out_slice: torch.Tensor
) -> None:
    """Compute `mod(x_slice)[:, col_start:]` into `out_slice` (zero-copy for bf16/dequant+mm)."""
    if kind == "bf16":
        torch.mm(x_slice, mod.weight[col_start:].t(), out=out_slice)
        return
    if kind.startswith("ct_w8g"):
        p8 = npu.w8_packed_params(mod)
        if p8 is not None:
            w_q, w_s, gs = p8
            w_bf16 = npu.dequant_w8_rows(w_q[col_start:], w_s[col_start:], gs)
            torch.mm(x_slice, w_bf16.t(), out=out_slice)
            return
        res = mod(x_slice)
        y = res[0] if isinstance(res, tuple) else res
        out_slice.copy_(y[:, col_start:])
        return
    x_in = (
        npu.rotate_bf16(x_slice, 1)
        if getattr(mod, "_strix_hadamard128", False)
        else x_slice
    )
    w = mod.weight[col_start:]
    s = mod.weight_scale[col_start:]
    if kind not in ("w8g32", "w8g128"):
        if not w.is_contiguous():
            w = w.contiguous()
        if not s.is_contiguous():
            s = s.contiguous()
    if _can_zero_copy_dequant(kind, x_in, w, s):
        if kind in ("w8g32", "w8g128"):
            g = 128 if kind == "w8g128" else 32
            w_bf16 = npu.dequant_w8_rows(w, s, g)
        else:
            if kind == "mxfp4":
                dq = torch.ops.strix.mxfp4_dequant
            elif kind == "lut16":
                dq = torch.ops.strix.lut16_dequant
            elif kind == "w5":
                dq = torch.ops.strix.w5_dequant
            else:
                dq = torch.ops.strix.mxfp8_dequant
            w_bf16 = dq(w, s)
        torch.mm(x_in, w_bf16.t(), out=out_slice)
        return
    if kind == "mxfp8":
        res = torch.ops.strix.linear_mxfp8(x_in, w, s, None)
    elif kind == "mxfp4":
        res = torch.ops.strix.linear_mxfp4(x_in, w, s, None)
    elif kind == "lut16":
        res = torch.ops.strix.linear_lut16(x_in, w, s, None)
    elif kind == "w5":
        res = torch.ops.strix.linear_w5(x_in, w, s, None)
    elif kind in ("w8g32", "w8g128"):
        g = 128 if kind == "w8g128" else 32
        cu = int(torch.cuda.get_device_properties(x_in.device).multi_processor_count)
        res = torch.ops.strix.linear_w8a16(x_in, w, s, None, cu, g)
    else:
        raise ValueError(f"unsupported linear kind {kind!r}")
    out_slice.copy_(res)


def _wide_ok(streams: torch.Tensor, s: int, d: int) -> bool:
    return (
        not disabled("wide_residual")
        and streams.is_cuda
        and streams.dtype == torch.bfloat16
        and streams.dim() == 2
        and streams.is_contiguous()
        and streams.data_ptr() % 16 == 0
        and 1 <= s <= 8
        and d > 0
        and d % 8 == 0
        and streams.shape[1] == s * d
    )


def _wide_read_norm(ro, streams: torch.Tensor, norm) -> torch.Tensor:
    s = ro.num_residuals
    d = norm.weight.shape[0]
    if _wide_ok(streams, s, d) and norm.weight.dtype in (torch.bfloat16, torch.float32):
        return torch.ops.strix.wide_residual_read_norm_bf16(
            streams, ro.read_logit, norm.weight, float(norm.variance_epsilon)
        )
    return ro.read_normed(streams, norm)


def _wide_write(conn, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
    s = conn.num_residuals
    d = update.shape[1]
    if (
        _wide_ok(streams, s, d)
        and update.is_cuda
        and update.dtype == torch.bfloat16
        and update.dim() == 2
        and update.is_contiguous()
        and update.data_ptr() % 16 == 0
    ):
        return torch.ops.strix.wide_residual_write_bf16(
            streams,
            update,
            conn.write_logit,
            conn.retention_logit,
            float(conn.max_forget),
        )
    return conn.write(streams, update)


def _wide_write_read_norm(
    w_conn,
    streams: torch.Tensor,
    update: torch.Tensor,
    r_conn,
    norm,
    update2: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    s = w_conn.num_residuals
    d = norm.weight.shape[0]
    u2_ok = update2 is None or (
        update2.is_cuda
        and update2.dtype == torch.bfloat16
        and update2.dim() == 2
        and update2.is_contiguous()
        and update2.data_ptr() % 16 == 0
        and update2.shape == update.shape
    )
    if (
        _wide_ok(streams, s, d)
        and r_conn.num_residuals == s
        and update.is_cuda
        and update.dtype == torch.bfloat16
        and update.dim() == 2
        and update.is_contiguous()
        and update.data_ptr() % 16 == 0
        and u2_ok
        and norm.weight.dtype in (torch.bfloat16, torch.float32)
    ):
        return torch.ops.strix.wide_residual_write_read_norm_bf16(
            streams,
            update,
            w_conn.write_logit,
            w_conn.retention_logit,
            float(w_conn.max_forget),
            r_conn.read_logit,
            norm.weight,
            float(norm.variance_epsilon),
            update2,
        )
    merged = update if update2 is None else (update + update2)
    new_streams = w_conn.write(streams, merged)
    return new_streams, r_conn.read_normed(new_streams, norm)


def _wide_write_read2_norm(
    w_conn,
    streams: torch.Tensor,
    update: torch.Tensor,
    update2: torch.Tensor | None,
    r_conn1,
    norm1,
    r_conn2,
    norm2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    s = w_conn.num_residuals
    d = norm1.weight.shape[0]
    u2_ok = update2 is None or (
        update2.is_cuda
        and update2.dtype == torch.bfloat16
        and update2.dim() == 2
        and update2.is_contiguous()
        and update2.data_ptr() % 16 == 0
        and update2.shape == update.shape
    )
    if (
        hasattr(torch.ops.strix, "wide_residual_write_read2_norm_bf16")
        and _wide_ok(streams, s, d)
        and r_conn1.num_residuals == s
        and r_conn2.num_residuals == s
        and update.is_cuda
        and update.dtype == torch.bfloat16
        and update.dim() == 2
        and update.is_contiguous()
        and update.data_ptr() % 16 == 0
        and u2_ok
        and norm1.weight.dtype in (torch.bfloat16, torch.float32)
        and norm2.weight.dtype in (torch.bfloat16, torch.float32)
    ):
        return torch.ops.strix.wide_residual_write_read2_norm_bf16(
            streams,
            update,
            update2,
            w_conn.write_logit,
            w_conn.retention_logit,
            float(w_conn.max_forget),
            r_conn1.read_logit,
            norm1.weight,
            float(norm1.variance_epsilon),
            r_conn2.read_logit,
            norm2.weight,
            float(norm2.variance_epsilon),
        )
    new_streams, normed1 = _wide_write_read_norm(
        w_conn, streams, update, r_conn1, norm1, update2=update2
    )
    normed2 = _wide_read_norm(r_conn2, new_streams, norm2)
    return new_streams, normed1, normed2


def _clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    if (
        not disabled("clamped_relu2")
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and hasattr(torch.ops.strix, "clamped_relu2_bf16")
    ):
        return torch.ops.strix.clamped_relu2_bf16(x, float(clamp_scale), False)
    from vllm.models.mistral.mistral5.amd.mlp import clamped_relu2

    return clamped_relu2(x, clamp_scale)


def _rows_ok(x: torch.Tensor, k: int) -> bool:
    return (
        x.dim() == 2
        and x.shape[1] == k
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.is_cuda
    )


def _pick_step_rows(
    n: int,
    sizes: tuple[int, ...],
    has_split: bool,
    total_cols: int,
    c_npu: int,
    pitch: int,
    ratio: float,
    lat: float,
    banks: int,
) -> tuple[int, int]:
    """Return `(split_s, prog)` for a step of `n` rows."""
    if has_split:
        s = strix._C.npu_raon_split_rows(
            n, list(sizes), c_npu, total_cols, pitch, ratio, lat
        )
        prog = s if s > 0 else strix._C.npu_raon_full_rows(n, list(sizes))
        return int(s), int(prog)
    # Shared-only: choose the smallest warmed size that covers `n` across `banks`
    # with the least padded rows (zero-waste at 8k: 2*4096).
    covering = []
    for p in sizes:
        if p <= n and banks * p >= n:
            kicks = (n + p - 1) // p
            covering.append((kicks * p, p))
    if covering:
        covering.sort()
        return 0, int(covering[0][1])
    return 0, int(strix._C.npu_raon_full_rows(n, list(sizes)))


class _State:
    opened = False
    failed = False
    rt = None
    k = 0
    sizes: tuple[int, ...] = ()
    in_layers: ClassVar[dict[int, tuple[int, object, str, int]]] = {}
    shared_layers: ClassVar[dict[int, tuple[int, object, str, int]]] = {}
    shared_dn_layers: ClassVar[dict[int, tuple[int, object, str, int, int, int]]] = {}
    mlp_layers: ClassVar[dict[int, tuple[int, object, str, int]]] = {}
    mlp_dn_layers: ClassVar[dict[int, tuple[int, object, str, int, int, int]]] = {}
    qkv_layers: ClassVar[dict[int, tuple[int, object, str, int]]] = {}
    oproj_layers: ClassVar[dict[int, tuple[int, object, str, int, int, int]]] = {}
    down_layers: ClassVar[dict[int, tuple[int, object, str, int]]] = {}
    has_split = False
    bank = 0
    slow = 1.0
    kicks = 0
    want_ms = 0.0
    first_layer = 0
    last_time = 0.0
    wake_lid = 0
    wake_x: torch.Tensor | None = None
    side_stream: torch.cuda.Stream | None = None
    rot_buf: torch.Tensor | None = None
    pad_buf: torch.Tensor | None = None
    keepalive = False
    fused_ok = False
    sd_hadamard = 0
    split_total_cols = _WQKV_TOTAL_COLS
    split_c_npu = 0
    split_ratio = _RATIO
    split_lat = _LAT


_ORIG_CAUSAL_FORWARD = None
_ORIG_CG_FORWARD = None


def _failed() -> bool:
    return _State.failed


def _plan(model, want: frozenset[str], k: int, pitch: int):
    from vllm.models.mistral.mistral5.amd.gdp import MistralGDPAttention
    from vllm.models.mistral.mistral5.amd.mlp import ClampedReLU2FeedForward
    from vllm.models.mistral.mistral5.amd.moe import MistralLatentMoE
    from vllm.models.mistral.mistral5.amd.sparse_mqa import (
        MistralSparseMQAAttention,
    )

    ins = []
    shs = []
    sh_dns = []
    mlps = []
    mlp_dns = []
    qkvs = []
    oprojs = []
    downs = []
    for idx in range(model.start_layer, model.end_layer):
        layer = layer_at(model, idx)
        if "in_proj" in want and isinstance(layer.self_attn, MistralGDPAttention):
            mod = getattr(layer.self_attn, "wqkv_gate", None)
            spec = _linear_spec(mod, k)
            if spec is not None:
                n_out, _, kind = spec
                c_npu = min(pitch, n_out)
                ins.append((idx, _IN_ID + idx, mod, kind, c_npu, n_out))
        if "qkv" in want and isinstance(layer.self_attn, MistralSparseMQAAttention):
            mod = getattr(layer.self_attn, "qkv_proj", None)
            spec = _linear_spec(mod, k)
            if spec is not None and spec[0] <= pitch:
                n_out, _, kind = spec
                qkvs.append((idx, _QKV_ID + idx, mod, kind, n_out, n_out))
        if "o_proj" in want and isinstance(layer.self_attn, MistralSparseMQAAttention):
            mod = getattr(layer.self_attn, "o_proj", None)
            w = getattr(mod, "weight", None)
            if mod is not None and w is not None and w.dim() == 2:
                # Infer logical K_in (4096 on Sparse MQA) for any supported format.
                k_in = int(w.shape[1])
                okind = getattr(mod, "_strix_overlay_kind", None)
                if okind == "w5g32" and k_in % 5 == 0:
                    k_in = (k_in // 5) * 8
                elif okind == "lut16g32" or (
                    okind is None and w.dtype == torch.uint8 and getattr(mod, "weight_scale", None) is not None
                ):
                    k_in = k_in * 2
                spec = _linear_spec(mod, k_in)
                if spec is not None and k < k_in <= 2 * k and spec[0] <= pitch:
                    n_out, _, kind = spec
                    c_npu = min(n_out, max(1200, (_OPROJ_NPU_COLS // 1200) * 1200))
                    if 0 < c_npu <= n_out:
                        oprojs.append((idx, _OPROJ_ID + idx * 2, mod, kind, c_npu, k_in, 2))
        if "shared" in want and isinstance(layer.mlp, MistralLatentMoE):
            sh = getattr(layer.mlp, "shared_experts", None)
            mod = getattr(sh, "w1", None)
            spec = _linear_spec(mod, k)
            if spec is not None and spec[0] <= pitch:
                n_out, _, kind = spec
                shs.append((idx, _SHARED_ID + idx, mod, kind, n_out, n_out))
                if "shared_down" in want and 0 < n_out <= 2 * k:
                    dn_mod = getattr(sh, "w2", None)
                    dn_spec = _linear_spec(dn_mod, n_out)
                    if dn_spec is not None and dn_spec[0] <= pitch:
                        dn_out, _, dn_kind = dn_spec
                        n_chunks = 1 if n_out <= k else 2
                        sh_dns.append(
                            (
                                idx,
                                _SHARED_DN_ID + idx * 2,
                                dn_mod,
                                dn_kind,
                                dn_out,
                                n_out,
                                n_chunks,
                            )
                        )
        if "down" in want and isinstance(layer.mlp, MistralLatentMoE):
            mod = getattr(layer.mlp, "routed_expert_down_proj", None)
            spec = _linear_spec(mod, k)
            if spec is not None and spec[0] <= pitch:
                n_out, _, kind = spec
                downs.append((idx, _DOWN_ID + idx, mod, kind, n_out, n_out))
        if "mlp" in want and isinstance(layer.mlp, ClampedReLU2FeedForward):
            mod = getattr(layer.mlp, "w1", None)
            spec = _linear_spec(mod, k)
            if spec is not None and spec[0] <= pitch:
                n_out, _, kind = spec
                mlps.append((idx, _MLP_ID + idx, mod, kind, n_out, n_out))
                if "mlp_down" in want and n_out % k == 0 and 1 <= (n_out // k) <= 4:
                    w2_mod = getattr(layer.mlp, "w2", None)
                    w2_spec = _linear_spec(w2_mod, n_out)
                    if w2_spec is not None and w2_spec[0] <= pitch:
                        w2_out, _, w2_kind = w2_spec
                        mlp_dns.append(
                            (
                                idx,
                                _MLP_DN_ID + idx * 4,
                                w2_mod,
                                w2_kind,
                                w2_out,
                                n_out,
                                n_out // k,
                            )
                        )
    return ins, shs, sh_dns, mlps, mlp_dns, qkvs, oprojs, downs


def _warm(rt, ids: list[tuple[int, int]], sizes: tuple[int, ...], k: int) -> None:
    x = torch.zeros((max(sizes), k), dtype=torch.bfloat16, device="cuda")
    for rows in sizes:
        for lid, lk in ids:
            xc = x[:rows] if lk == k else x[:rows, :lk].contiguous()
            seq = rt.kick(lid, npu.GDN_IN, xc, 0)
            rt.wait(seq, 0)
            rt.retire(seq, 0)
    torch.cuda.synchronize()
    rt.check()


def _open(model) -> None:
    if _State.opened:
        return
    _State.opened = True
    log = _logger()
    rt = None
    try:
        why = npu.util_blocks()
        if why is not None:
            raise RuntimeError(why)
        why = npu.unavailable()
        if why is not None:
            raise RuntimeError(why)
        k = int(model.config.hidden_size)
        if not npu.valid_k(k):
            raise RuntimeError(f"hidden_size {k} not supported by NPU chain programs")
        want = targets()
        sd_had_req = _parse_sd_hadamard()
        sd_had_mode = (
            2
            if sd_had_req == 2
            and (k % 128 == 0)
            and hasattr(torch.ops.strix, "rht2_bf16")
            else 0
        )
        pitch = int(npu.pitch(npu.GDN_IN))
        ins, shs, sh_dns, mlps, mlp_dns, qkvs, oprojs, downs = _plan(model, want, k, pitch)
        in_is_bf16 = bool(ins) and ins[0][3] == "bf16"
        sizes = npu.sizes(_DEFAULT_SIZES_BF16 if in_is_bf16 else _DEFAULT_SIZES)
        if len(sizes) > 5:
            raise RuntimeError(
                f"STRIX_NPU_SIZES supports at most 5 row counts, got {sizes}"
            )
        everything = ins + shs + mlps + qkvs + downs
        if not everything and not mlp_dns and not oprojs:
            raise RuntimeError(
                f"no K={k} projections matched STRIX_NPU_MISTRAL5={','.join(sorted(want))}"
            )
        banks = int(
            os.environ.get("STRIX_NPU_MISTRAL5_BANKS")
            or ("3" if (shs or downs or sh_dns or mlp_dns or oprojs) else "1")
        )
        pci = npu.pci()
        mlp_dn_had = sd_had_mode

        def _stream_layers():
            for _idx, lid, mod, kind, c_npu, _n_out in everything:
                yield lid, npu.GDN_IN, _extract_bf16_slice(mod, kind, c_npu)
            for _idx, lid0, mod, kind, dn_out, _inter, _n_chunks in sh_dns:
                w_bf16 = _extract_bf16_slice(mod, kind, dn_out)
                for c_idx, chunk in enumerate(_split_pad_k_chunks(w_bf16, k)):
                    yield lid0 + c_idx, npu.GDN_IN, _rotate_sd(chunk, sd_had_mode)
            for _idx, lid0, mod, kind, w2_out, _inter, n_chunks in mlp_dns:
                w_bf16 = _extract_bf16_slice(mod, kind, w2_out)
                for c_idx in range(n_chunks):
                    chunk = w_bf16[:, c_idx * k : (c_idx + 1) * k].contiguous()
                    yield lid0 + c_idx, npu.GDN_IN, _rotate_sd(chunk, mlp_dn_had)
            for _idx, lid0, mod, kind, c_npu, _k_in, _n_chunks in oprojs:
                w_bf16 = _extract_bf16_slice(mod, kind, c_npu)
                for c_idx, chunk in enumerate(_split_pad_k_chunks(w_bf16, k)):
                    yield lid0 + c_idx, npu.GDN_IN, chunk

        rt = npu.NpuRuntime.open(
            max(sizes),
            _stream_layers(),
            pci,
            banks=banks,
            keepalive_ms=_KEEPALIVE_MS,
            k=k,
        )
        keepalive = _KEEPALIVE_MS > 0 and rt.counters() != {}
        warm_ids: list[tuple[int, int]] = [(e[1], k) for e in everything]
        for _idx, lid0, _mod, _kind, _dn_out, inter, n_chunks in sh_dns:
            if n_chunks == 1:
                lk0 = inter if npu.valid_k(inter) else k
                warm_ids.append((lid0, lk0))
            else:
                rem = inter - k
                warm_ids.append((lid0, k))
                warm_ids.append((lid0 + 1, rem if npu.valid_k(rem) else k))
        for _idx, lid0, _mod, _kind, _w2_out, _inter, n_chunks in mlp_dns:
            for c_idx in range(n_chunks):
                warm_ids.append((lid0 + c_idx, k))
        for _idx, lid0, _mod, _kind, _c_npu, k_in, _n_chunks in oprojs:
            rem = k_in - k
            warm_ids.append((lid0, k))
            warm_ids.append((lid0 + 1, rem if npu.valid_k(rem) else k))
        _warm(rt, warm_ids, tuple(sizes), k)
        pinned = int(rt.pinned_bytes)
        npu.reserve_for_kv_sizing(pinned)

        _State.rt = rt
        _State.k = k
        _State.sizes = tuple(sizes)
        _State.in_layers = {i: (lid, m, kd, c) for i, lid, m, kd, c, _ in ins}
        _State.shared_layers = {i: (lid, m, kd, c) for i, lid, m, kd, c, _ in shs}
        _State.shared_dn_layers = {
            i: (lid0, m, kd, dn_out, inter, n_chunks)
            for i, lid0, m, kd, dn_out, inter, n_chunks in sh_dns
        }
        _State.mlp_layers = {i: (lid, m, kd, c) for i, lid, m, kd, c, _ in mlps}
        _State.mlp_dn_layers = {
            i: (lid0, m, kd, w2_out, inter, n_chunks)
            for i, lid0, m, kd, w2_out, inter, n_chunks in mlp_dns
        }
        _State.qkv_layers = {i: (lid, m, kd, c) for i, lid, m, kd, c, _ in qkvs}
        _State.oproj_layers = {
            i: (lid0, m, kd, c_npu, k_in, n_chunks)
            for i, lid0, m, kd, c_npu, k_in, n_chunks in oprojs
        }
        _State.down_layers = {i: (lid, m, kd, c) for i, lid, m, kd, c, _ in downs}
        _State.has_split = bool(ins or mlps or qkvs)
        if ins:
            _State.split_total_cols = ins[0][5]
            _State.split_c_npu = ins[0][4]
        else:
            _State.split_total_cols = _WQKV_TOTAL_COLS
            _State.split_c_npu = pitch
        _State.wake_lid = warm_ids[0]
        _State.wake_x = torch.zeros((sizes[0], k), dtype=torch.bfloat16, device="cuda")
        _State.side_stream = torch.cuda.Stream(priority=-1)
        _State.rot_buf = None
        _State.pad_buf = None
        _State.keepalive = keepalive
        _State.last_time = time.monotonic()
        _State.split_ratio = _RATIO
        _State.split_lat = _LAT
        _State.sd_hadamard = sd_had_mode
        _State.fused_ok = (
            npu.fused_epilogue()
            and hasattr(strix._C, "npu_epilogue_fused_ok")
            and bool(strix._C.npu_epilogue_fused_ok("cuda"))
        )
        log.info(
            "libstrix: npu prefill on (Mistral5, K=%d): %d in_proj, %d shared, "
            "%d shared_down, %d mlp, %d mlp_down, %d qkv, %d o_proj, %d down "
            "(sizes=%s, banks=%d, from %d tokens, %.2f GiB pinned, keep-alive %s, "
            "fused_epi=%s, sd_rot=%s)",
            k,
            len(ins),
            len(shs),
            len(sh_dns),
            len(mlps),
            len(mlp_dns),
            len(qkvs),
            len(oprojs),
            len(downs),
            ",".join(map(str, sizes)),
            banks,
            _MIN_TOKENS,
            pinned / 2**30,
            f"{_KEEPALIVE_MS} ms" if keepalive else "off",
            _State.fused_ok,
            "rht2" if sd_had_mode >= 2 else "off",
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        log.warning("libstrix: npu prefill off (Mistral5): %s", e)
        _State.rt = None
        npu.close_quietly(rt)


def _fail(what: str, err: Exception) -> None:
    _State.failed = True
    _logger().error("libstrix: npu prefill off after %s: %s", what, err)
    rt = _State.rt
    _State.rt = None
    npu.close_quietly(rt)


def _count_kick(lid: int, rows: int) -> None:
    rt = _State.rt
    panels = rt.panels.get((lid, npu.GDN_IN), _PANELS)
    r_pad = ((rows + npu.ROW_GRANULARITY - 1) // npu.ROW_GRANULARITY) * npu.ROW_GRANULARITY
    _State.kicks += 1
    _State.want_ms += (panels / _PANELS) * (_BUSY_FIXED + _BUSY_ROW * r_pad)


def _kick(lid: int, x: torch.Tensor, rows: int) -> tuple[int, int] | None:
    rt = _State.rt
    bank = _State.bank
    try:
        seq = rt.kick(lid, npu.GDN_IN, x, bank, rows)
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


def _run_split_gpu(
    mod,
    kind: str,
    x: torch.Tensor,
    r: int,
    c_npu: int,
    total: int,
    out: torch.Tensor,
) -> None:
    """Compute GPU portions of a row+column split into `out` (single dequant when eligible)."""
    if kind in ("mxfp4", "mxfp8", "w5", "lut16") and r > 0 and c_npu < total:
        w = mod.weight
        s = mod.weight_scale
        if (
            w.stride(1) == 1
            and s.stride(1) == 1
            and w.stride(0) % 16 == 0
            and _can_zero_copy_dequant(kind, x[:r], w, s)
        ):
            if kind == "mxfp4":
                dq = torch.ops.strix.mxfp4_dequant
            elif kind == "mxfp8":
                dq = torch.ops.strix.mxfp8_dequant
            elif kind == "w5":
                dq = torch.ops.strix.w5_dequant
            else:
                dq = torch.ops.strix.lut16_dequant
            x_in = (
                npu.rotate_bf16(x, 1)
                if getattr(mod, "_strix_hadamard128", False)
                else x
            )
            w_bf16 = dq(w, s)
            torch.mm(x_in[:r], w_bf16.t(), out=out[:r])
            torch.mm(x_in[r:], w_bf16[c_npu:].t(), out=out[r:, c_npu:])
            return
    if r > 0:
        _run_linear(mod, kind, x[:r], out[:r])
    if c_npu < total:
        _run_linear_col_slice(mod, kind, x[r:], c_npu, out[r:, c_npu:])


def _split_project(
    lid: int,
    mod,
    kind: str,
    x: torch.Tensor,
    c_npu: int,
    s: int,
    prog: int,
    stats_sites: list | None,
    site_kind: str,
    layer_idx: int,
    extra_gpu_fn=None,
    clamp_scale: float = 0.0,
) -> torch.Tensor | None:
    n = int(x.shape[0])
    total = _linear_n_out(mod, kind)
    if s <= 0 or s > n or prog <= 0:
        return None
    rt = _State.rt
    r = n - s
    kicked = _kick(lid, x[r:], prog)
    if kicked is None:
        return None
    seq, bank = kicked
    waited = False
    fuse_act = (
        clamp_scale > 0.0
        and c_npu == total
        and _State.fused_ok
        and not rt.diag_active()
        and not disabled("clamped_relu2")
    )
    try:
        out = torch.empty((n, total), dtype=x.dtype, device=x.device)
        ev0 = _event() if stats_sites is not None else None
        _run_split_gpu(mod, kind, x, r, c_npu, total, out)
        if fuse_act and r > 0:
            out[:r].copy_(_clamped_relu2(out[:r], clamp_scale))
        if extra_gpu_fn is not None:
            extra_gpu_fn()
        ev1 = _event() if stats_sites is not None else None
        if stats_sites is not None or fuse_act:
            rt.wait(seq, bank)
            waited = True
            ev2 = _event() if stats_sites is not None else None
        else:
            ev2 = None
        if fuse_act:
            _epilogue_chunks(
                rt,
                lid,
                prog,
                c_npu,
                [(r, n, seq, bank)],
                out,
                accumulate=False,
                clamp_scale=clamp_scale,
            )
        else:
            rt.result_into(
                seq,
                [(out[r:], 0, c_npu)],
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
    if clamp_scale > 0.0 and not fuse_act:
        out = _clamped_relu2(out, clamp_scale)
    if stats_sites is not None:
        stats_sites.append((site_kind, layer_idx, n, s, ev0, ev1, ev2, ev3))
    return out


def _get_rot_buf(rows: int, k: int, device: torch.device) -> torch.Tensor:
    buf = _State.rot_buf
    if buf is None or buf.device != device or buf.shape[0] < rows or buf.shape[1] != k:
        buf = torch.empty((rows, k), dtype=torch.bfloat16, device=device)
        _State.rot_buf = buf
    return buf[:rows]


def _get_pad_buf(rows: int, k: int, device: torch.device) -> torch.Tensor:
    buf = _State.pad_buf
    if buf is None or buf.device != device or buf.shape[0] < rows or buf.shape[1] != k:
        buf = torch.zeros((rows, k), dtype=torch.bfloat16, device=device)
        _State.pad_buf = buf
    return buf[:rows]


def _start_down_on_side(
    lid: int,
    x: torch.Tensor,
    prog: int,
    stats_sites: list | None,
) -> tuple[list[tuple[int, int, int, int]], torch.cuda.Event | None] | None:
    """Kick `routed_expert_down_proj` on high-priority `side_stream` so the
    main GPU stream launches attention immediately without pack/kick delay."""
    rt = _State.rt
    side = _State.side_stream
    if rt is None or side is None:
        return None
    cur = torch.cuda.current_stream()
    ev_in = torch.cuda.Event()
    ev_in.record(cur)
    x.record_stream(side)
    with torch.cuda.stream(side):
        side.wait_event(ev_in)
        chunks = _kick_chunks(lid, x, prog, rt.banks)
    if not chunks:
        return None
    ev0 = _event() if stats_sites is not None else None
    return chunks, ev0


def _finish_down_on_side(
    lid: int,
    layer_idx: int,
    mod,
    kind: str,
    x: torch.Tensor,
    n_out: int,
    prog: int,
    chunks: list[tuple[int, int, int, int]],
    ev0: torch.cuda.Event | None,
    stats_sites: list | None,
) -> torch.Tensor:
    """Complete `down` on `side_stream` and sync back to the main stream."""
    rt = _State.rt
    side = _State.side_stream
    cur = torch.cuda.current_stream()
    n = int(x.shape[0])
    done = chunks[-1][1]
    ev1 = _event() if stats_sites is not None else None
    waited_banks: set[int] = set()
    with torch.cuda.stream(side):
        out = torch.empty((n, n_out), dtype=x.dtype, device=x.device)
        try:
            for _lo, _hi, seq, bank in chunks:
                rt.wait(seq, bank)
                waited_banks.add(bank)
            _epilogue_chunks(
                rt, lid, prog, n_out, chunks, out, accumulate=False, clamp_scale=0.0
            )
        except BaseException:
            for _lo, _hi, seq, bank in chunks:
                _abort_bank(rt, seq, bank, waited=(bank in waited_banks))
            raise
        for _lo, _hi, seq, bank in chunks:
            rt.retire(seq, bank)
        ev_done = torch.cuda.Event()
        ev_done.record(side)
    cur.wait_event(ev_done)
    out.record_stream(cur)
    if done < n:
        _run_linear(mod, kind, x[done:], out[done:])
    ev2 = _event() if stats_sites is not None else None
    if stats_sites is not None:
        stats_sites.append(("down", layer_idx, n, done, ev0, ev1, ev2, ev2))
    return out


def _run_mlp_down_npu(
    layer_idx: int,
    dn_info: tuple[int, object, str, int, int, int],
    act: torch.Tensor,
    s: int,
    prog: int,
    k: int,
    stats_sites: list | None,
) -> torch.Tensor | None:
    """Row-split dense FFN `mlp.w2` (`3072 x 12288`, 4 chunks of `K=3072`):
    GPU computes `act[:n-s]`, NPU computes `act[n-s:]` on `side_stream` with
    `rht2_bf16` rotation to suppress non-negative `ClampedReLU2` DC spikes."""
    rt = _State.rt
    side = _State.side_stream
    n = int(act.shape[0])
    lid0, mod, kind, n_out, _inter, n_chunks = dn_info
    if rt is None or side is None or s <= 0 or s > n or prog <= 0 or rt.banks < 2:
        return None
    r = n - s
    use_rht2 = (
        _State.sd_hadamard >= 2
        and (k % 128 == 0)
        and hasattr(torch.ops.strix, "rht2_bf16")
    )
    out = torch.empty((n, n_out), dtype=act.dtype, device=act.device)
    cur = torch.cuda.current_stream()
    act.record_stream(side)
    out.record_stream(side)
    ev_in = torch.cuda.Event()
    ev_in.record(cur)

    # Wave 1: kick up to `min(rt.banks, n_chunks)` K-chunks on side_stream BEFORE
    # GPU starts `out[:r]` so prepare_bank never blocks the main CPU thread.
    w1_count = min(rt.banks, n_chunks)
    w1_kicks: list[tuple[int, int, int]] = []
    with torch.cuda.stream(side):
        side.wait_event(ev_in)
        rot_buf = _get_rot_buf(s, k, act.device) if use_rht2 else None
        for c_idx in range(w1_count):
            xc = act[r:, c_idx * k : (c_idx + 1) * k]
            if use_rht2:
                rot_buf.copy_(xc)
                torch.ops.strix.rht2_bf16(rot_buf, rot_buf)
                x_in = rot_buf
            else:
                x_in = xc
            kicked = _kick(lid0 + c_idx, x_in, prog)
            if kicked is None:
                for _ci, seq, bank in w1_kicks:
                    _abort_bank(rt, seq, bank, waited=False)
                return None
            seq, bank = kicked
            w1_kicks.append((c_idx, seq, bank))

    ev0 = _event() if stats_sites is not None else None
    try:
        if r > 0:
            _run_linear(mod, kind, act[:r], out[:r])
    except BaseException:
        with torch.cuda.stream(side):
            for _ci, seq, bank in w1_kicks:
                _abort_bank(rt, seq, bank, waited=False)
        raise
    ev1 = _event() if stats_sites is not None else None

    def _finish_wave(kicks: list[tuple[int, int, int]], accumulate: bool) -> None:
        waited: set[int] = set()
        try:
            for _ci, seq, bank in kicks:
                rt.wait(seq, bank)
                waited.add(bank)
            if _State.fused_ok and not rt.diag_active():
                info = rt.info(npu.GDN_IN, prog)
                c_ptrs, c_lens, pitches, shifts, a_scales, b_scales = (
                    [], [], [], [], [], []
                )
                for ci, _seq, bank in kicks:
                    cp, cl = rt.c[bank][npu.GDN_IN]
                    c_ptrs.append(cp)
                    c_lens.append(cl)
                    pitches.append(info.pitch)
                    shifts.append(rt.shift_of(lid0 + ci, npu.GDN_IN))
                    a_scales.append(rt.a_scale[bank])
                    b_scales.append(rt.b_scale[(lid0 + ci, npu.GDN_IN)])
                torch.ops.strix.npu_chain_epilogue_fused(
                    c_ptrs,
                    c_lens,
                    pitches,
                    shifts,
                    a_scales,
                    b_scales,
                    [out[r:]],
                    [0, s, n_out, 0, 1 if accumulate else 0, 0, len(kicks)],
                    0.0,
                )
            else:
                for j, (_ci, seq, bank) in enumerate(kicks):
                    rt.result_into(
                        seq,
                        [(out[r:], 0, n_out)],
                        bank,
                        accumulate=(accumulate or j > 0),
                        wait=False,
                    )
        except BaseException:
            for _ci, seq, bank in kicks:
                _abort_bank(rt, seq, bank, waited=(bank in waited))
            raise
        for _ci, seq, bank in kicks:
            rt.retire(seq, bank)

    with torch.cuda.stream(side):
        _finish_wave(w1_kicks, accumulate=False)
        c_next = w1_count
        while c_next < n_chunks:
            w_end = min(n_chunks, c_next + rt.banks)
            wk: list[tuple[int, int, int]] = []
            for c_idx in range(c_next, w_end):
                xc = act[r:, c_idx * k : (c_idx + 1) * k]
                if use_rht2:
                    rot_buf.copy_(xc)
                    torch.ops.strix.rht2_bf16(rot_buf, rot_buf)
                    x_in = rot_buf
                else:
                    x_in = xc
                kicked = _kick(lid0 + c_idx, x_in, prog)
                if kicked is None:
                    for _ci, seq, bank in wk:
                        _abort_bank(rt, seq, bank, waited=False)
                    return None
                seq, bank = kicked
                wk.append((c_idx, seq, bank))
            _finish_wave(wk, accumulate=True)
            c_next = w_end
        ev_done = torch.cuda.Event()
        ev_done.record(side)

    cur.wait_event(ev_done)
    ev2 = _event() if stats_sites is not None else None
    out.record_stream(cur)
    if stats_sites is not None:
        stats_sites.append(("mlp_down", layer_idx, n, s, ev0, ev1, ev2, ev2))
    return out


def _run_smqa_oproj_npu(
    layer_idx: int,
    op_info: tuple[int, object, str, int, int, int],
    x: torch.Tensor,
    prog: int,
    k: int,
    stats_sites: list | None,
) -> torch.Tensor | None:
    """Column-split Sparse MQA `o_proj` (`3072 x 4096`, 2 chunks of `K=3072`):
    NPU computes columns `[0, c_npu)` on `side_stream`, GPU computes `[c_npu, 3072)`."""
    rt = _State.rt
    side = _State.side_stream
    if rt is None or side is None or prog <= 0 or rt.banks < 2:
        return None
    lid0, mod, kind, c_npu, k_in, _n_chunks = op_info
    n = int(x.shape[0])
    total = _linear_n_out(mod, kind)
    if x.dim() != 2 or int(x.shape[1]) != k_in or x.dtype != torch.bfloat16 or not x.is_cuda:
        return None
    if not x.is_contiguous():
        x = x.contiguous()
    out = torch.empty((n, total), dtype=x.dtype, device=x.device)
    cur = torch.cuda.current_stream()
    x.record_stream(side)
    out.record_stream(side)
    ev_in = torch.cuda.Event()
    ev_in.record(cur)

    # Kick first row slab (2 K-chunks) on side_stream BEFORE GPU launches its half.
    slab1_hi = min(n, prog)
    tail_k = k_in - k
    native_tail = npu.valid_k(tail_k)
    first_kicks: list[tuple[int, int, int]] = []
    with torch.cuda.stream(side):
        side.wait_event(ev_in)
        pad_buf = None if native_tail else _get_pad_buf(prog, k, x.device)
        k0 = _kick(lid0, x[:slab1_hi, :k], prog)
        if k0 is None:
            return None
        first_kicks.append((0, k0[0], k0[1]))
        if native_tail:
            x1 = x[:slab1_hi, k:]
        else:
            p_slice = pad_buf[:slab1_hi]
            p_slice[:, :tail_k].copy_(x[:slab1_hi, k:])
            p_slice[:, tail_k:].zero_()
            x1 = p_slice
        k1 = _kick(lid0 + 1, x1, prog)
        if k1 is None:
            _abort_bank(rt, k0[0], k0[1], waited=False)
            return None
        first_kicks.append((1, k1[0], k1[1]))

    ev0 = _event() if stats_sites is not None else None
    try:
        if c_npu < total:
            _run_linear_col_slice(mod, kind, x, c_npu, out[:, c_npu:])
    except BaseException:
        with torch.cuda.stream(side):
            for _ci, seq, bank in first_kicks:
                _abort_bank(rt, seq, bank, waited=False)
        raise
    ev1 = _event() if stats_sites is not None else None

    def _finish_pair(lo: int, hi: int, kicks: list[tuple[int, int, int]]) -> None:
        waited: set[int] = set()
        try:
            for _ci, seq, bank in kicks:
                rt.wait(seq, bank)
                waited.add(bank)
            if _State.fused_ok and not rt.diag_active():
                info = rt.info(npu.GDN_IN, prog)
                b0, b1 = kicks[0][2], kicks[1][2]
                c0_ptr, c0_len = rt.c[b0][npu.GDN_IN]
                c1_ptr, c1_len = rt.c[b1][npu.GDN_IN]
                torch.ops.strix.npu_chain_epilogue_fused(
                    [c0_ptr, c1_ptr],
                    [c0_len, c1_len],
                    [info.pitch, info.pitch],
                    [rt.shift_of(lid0, npu.GDN_IN), rt.shift_of(lid0 + 1, npu.GDN_IN)],
                    [rt.a_scale[b0], rt.a_scale[b1]],
                    [rt.b_scale[(lid0, npu.GDN_IN)], rt.b_scale[(lid0 + 1, npu.GDN_IN)]],
                    [out[lo:hi, :c_npu]],
                    [0, hi - lo, c_npu, 0, 0, 0, 2],
                    0.0,
                )
            else:
                for j, (_ci, seq, bank) in enumerate(kicks):
                    rt.result_into(
                        seq,
                        [(out[lo:hi], 0, c_npu)],
                        bank,
                        accumulate=(j > 0),
                        wait=False,
                    )
        except BaseException:
            for _ci, seq, bank in kicks:
                _abort_bank(rt, seq, bank, waited=(bank in waited))
            raise
        for _ci, seq, bank in kicks:
            rt.retire(seq, bank)

    with torch.cuda.stream(side):
        _finish_pair(0, slab1_hi, first_kicks)
        for lo in range(slab1_hi, n, prog):
            hi = min(n, lo + prog)
            k0 = _kick(lid0, x[lo:hi, :k], prog)
            if k0 is None:
                return None
            if native_tail:
                x1 = x[lo:hi, k:]
            else:
                p_slice = pad_buf[: hi - lo]
                p_slice[:, :tail_k].copy_(x[lo:hi, k:])
                p_slice[:, tail_k:].zero_()
                x1 = p_slice
            k1 = _kick(lid0 + 1, x1, prog)
            if k1 is None:
                _abort_bank(rt, k0[0], k0[1], waited=False)
                return None
            _finish_pair(lo, hi, [(0, k0[0], k0[1]), (1, k1[0], k1[1])])
        ev_done = torch.cuda.Event()
        ev_done.record(side)

    cur.wait_event(ev_done)
    ev2 = _event() if stats_sites is not None else None
    out.record_stream(cur)
    if stats_sites is not None:
        stats_sites.append(("o_proj", layer_idx, n, n, ev0, ev1, ev2, ev2))
    return out


def _epilogue_chunks(
    rt,
    lid: int,
    prog: int,
    n_out: int,
    chunks: list[tuple[int, int, int, int]],
    out: torch.Tensor,
    accumulate: bool = False,
    clamp_scale: float = 0.0,
) -> None:
    fuse_act = (
        clamp_scale > 0.0
        and _State.fused_ok
        and not rt.diag_active()
        and not disabled("clamped_relu2")
    )
    if _State.fused_ok and (len(chunks) > 1 or fuse_act) and not rt.diag_active():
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
            clamp_scale=float(clamp_scale) if fuse_act else 0.0,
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
    """Kick the first slab (up to `rt.banks` chunks) of `shared_w1` on
    `side_stream` WITHOUT waiting or reusing banks, so the main CPU thread
    immediately queues routed MoE on the GPU before `prepare_bank` can ever
    block."""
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
    up_lid: int,
    inter: int,
    dn_info: tuple[int, object, str, int, int, int],
    x: torch.Tensor,
    prog: int,
    k: int,
    clamp_scale: float,
    first_chunks: list[tuple[int, int, int, int]],
) -> tuple[torch.Tensor | None, torch.cuda.Event | None]:
    """Complete `shared_w1 -> clamped_relu2 -> shared_w2` on `side_stream`
    WHILE the GPU is busy executing routed MoE on the main stream."""
    rt = _State.rt
    dn_lid0, _dn_mod, _dn_kind, dn_out_dim, _dn_inter, n_chunks = dn_info
    side = _State.side_stream
    n = int(x.shape[0])
    fuse_act = (
        clamp_scale > 0.0
        and _State.fused_ok
        and not rt.diag_active()
        and not disabled("clamped_relu2")
    )
    epilogue_clamp = clamp_scale if fuse_act else 0.0
    with torch.cuda.stream(side):
        out = torch.empty((n, dn_out_dim), dtype=x.dtype, device=x.device)
        up_out = torch.empty((n, inter), dtype=x.dtype, device=x.device)
        # Finish first slab (already kicked before routed MoE).
        waited: set[int] = set()
        try:
            for _lo, _hi, seq, bank in first_chunks:
                rt.wait(seq, bank)
                waited.add(bank)
            _epilogue_chunks(
                rt,
                up_lid,
                prog,
                inter,
                first_chunks,
                up_out,
                accumulate=False,
                clamp_scale=epilogue_clamp,
            )
        except BaseException:
            for _lo, _hi, seq, bank in first_chunks:
                _abort_bank(rt, seq, bank, waited=(bank in waited))
            raise
        for _lo, _hi, seq, bank in first_chunks:
            rt.retire(seq, bank)

        # Any remaining rows past `prog * rt.banks` (only if `n > prog * banks`).
        slab_step = prog * rt.banks
        for slab0 in range(slab_step, n, slab_step):
            slab1 = min(n, slab0 + slab_step)
            up_chunks = _kick_chunks(up_lid, x[slab0:slab1], prog, rt.banks)
            if not up_chunks:
                return None, None
            waited = set()
            try:
                for _lo, _hi, seq, bank in up_chunks:
                    rt.wait(seq, bank)
                    waited.add(bank)
                _epilogue_chunks(
                    rt,
                    up_lid,
                    prog,
                    inter,
                    [
                        (slab0 + lo, slab0 + hi, seq, bank)
                        for lo, hi, seq, bank in up_chunks
                    ],
                    up_out,
                    accumulate=False,
                    clamp_scale=epilogue_clamp,
                )
            except BaseException:
                for _lo, _hi, seq, bank in up_chunks:
                    _abort_bank(rt, seq, bank, waited=(bank in waited))
                raise
            for _lo, _hi, seq, bank in up_chunks:
                rt.retire(seq, bank)

        if fuse_act or clamp_scale <= 0.0:
            act = up_out
        else:
            act = _clamped_relu2(up_out, clamp_scale)

        a_chunks = _split_pad_k_chunks(act, k)
        if _State.sd_hadamard >= 2:
            a_chunks = tuple(_rotate_sd(ac, _State.sd_hadamard) for ac in a_chunks)

        for slab0 in range(0, n, prog):
            slab1 = min(n, slab0 + prog)
            if n_chunks == 1:
                k0 = _kick(dn_lid0, a_chunks[0][slab0:slab1], prog)
                if k0 is None:
                    return None, None
                seq0, bank0 = k0
                w0 = False
                try:
                    rt.wait(seq0, bank0)
                    w0 = True
                    rt.result_into(
                        seq0,
                        [(out[slab0:slab1], 0, dn_out_dim)],
                        bank0,
                        accumulate=False,
                        wait=False,
                    )
                except BaseException:
                    _abort_bank(rt, seq0, bank0, waited=w0)
                    raise
                rt.retire(seq0, bank0)
            elif rt.banks >= 2:
                k0 = _kick(dn_lid0, a_chunks[0][slab0:slab1], prog)
                if k0 is None:
                    return None, None
                seq0, bank0 = k0
                k1 = _kick(dn_lid0 + 1, a_chunks[1][slab0:slab1], prog)
                if k1 is None:
                    _abort_bank(_State.rt, seq0, bank0, waited=False)
                    return None, None
                seq1, bank1 = k1
                w0 = w1 = False
                try:
                    rt.wait(seq0, bank0)
                    w0 = True
                    rt.wait(seq1, bank1)
                    w1 = True
                    if _State.fused_ok and not rt.diag_active():
                        info = rt.info(npu.GDN_IN, prog)
                        c0_ptr, c0_len = rt.c[bank0][npu.GDN_IN]
                        c1_ptr, c1_len = rt.c[bank1][npu.GDN_IN]
                        b0 = rt.b_scale[(dn_lid0, npu.GDN_IN)]
                        b1 = rt.b_scale[(dn_lid0 + 1, npu.GDN_IN)]
                        torch.ops.strix.npu_chain_epilogue_fused(
                            [c0_ptr, c1_ptr],
                            [c0_len, c1_len],
                            [info.pitch, info.pitch],
                            [rt.shift_of(dn_lid0, npu.GDN_IN), rt.shift_of(dn_lid0 + 1, npu.GDN_IN)],
                            [rt.a_scale[bank0], rt.a_scale[bank1]],
                            [b0, b1],
                            [out[slab0:slab1]],
                            [0, slab1 - slab0, dn_out_dim, 0, 0, 0, 2],
                            0.0,
                        )
                    else:
                        rt.result_into(
                            seq0,
                            [(out[slab0:slab1], 0, dn_out_dim)],
                            bank0,
                            accumulate=False,
                            wait=False,
                        )
                        rt.result_into(
                            seq1,
                            [(out[slab0:slab1], 0, dn_out_dim)],
                            bank1,
                            accumulate=True,
                            wait=False,
                        )
                except BaseException:
                    _abort_bank(rt, seq0, bank0, waited=w0)
                    _abort_bank(rt, seq1, bank1, waited=w1)
                    raise
                rt.retire(seq0, bank0)
                rt.retire(seq1, bank1)
            else:
                for c_idx in range(2):
                    kc = _kick(dn_lid0 + c_idx, a_chunks[c_idx][slab0:slab1], prog)
                    if kc is None:
                        return None, None
                    seqc, bankc = kc
                    wc = False
                    try:
                        rt.wait(seqc, bankc)
                        wc = True
                        rt.result_into(
                            seqc,
                            [(out[slab0:slab1], 0, dn_out_dim)],
                            bankc,
                            accumulate=(c_idx > 0),
                            wait=False,
                        )
                    except BaseException:
                        _abort_bank(rt, seqc, bankc, waited=wc)
                        raise
                    rt.retire(seqc, bankc)

        ev_done = torch.cuda.Event()
        ev_done.record(side)
    out.record_stream(torch.cuda.current_stream())
    return out, ev_done


def _shared_kick(
    lid: int, x: torch.Tensor, prog: int, stats_sites: list | None
) -> tuple[list[tuple[int, int, int, int]], torch.cuda.Event | None]:
    rt = _State.rt
    n = int(x.shape[0])
    want = min(rt.banks, (n + prog - 1) // prog)
    chunks: list[tuple[int, int, int, int]] = []
    for c in range(want):
        lo = c * prog
        hi = min(n, (c + 1) * prog)
        kicked = _kick(lid, x[lo:hi], prog)
        if kicked is None:
            chunks.clear()
            break
        seq, bank = kicked
        chunks.append((lo, hi, seq, bank))
    ev0 = _event() if (stats_sites is not None and chunks) else None
    return chunks, ev0


def _shared_finish(
    lid: int,
    layer_idx: int,
    mod,
    kind: str,
    x: torch.Tensor,
    n_out: int,
    prog: int,
    chunks: list[tuple[int, int, int, int]],
    ev0: torch.cuda.Event | None,
    stats_sites: list | None,
    site_kind: str = "shared",
    clamp_scale: float = 0.0,
) -> torch.Tensor:
    rt = _State.rt
    n = int(x.shape[0])
    done = chunks[-1][1]
    out = torch.empty((n, n_out), dtype=x.dtype, device=x.device)
    waited_banks: set[int] = set()
    fuse_act = (
        clamp_scale > 0.0
        and _State.fused_ok
        and not rt.diag_active()
        and not disabled("clamped_relu2")
    )
    try:
        if done < n:
            _run_linear(mod, kind, x[done:], out[done:])
        ev1 = _event() if stats_sites is not None else None
        for _lo, _hi, seq, bank in chunks:
            rt.wait(seq, bank)
            waited_banks.add(bank)
        ev2 = _event() if stats_sites is not None else None
        if _State.fused_ok and (len(chunks) > 1 or fuse_act) and not rt.diag_active():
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
                c_ptr, c_len = rt.c[bank][npu.GDN_IN]
                c_ptrs.append(c_ptr)
                c_lens.append(c_len)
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
                clamp_scale=float(clamp_scale) if fuse_act else 0.0,
            )
        else:
            for lo, hi, seq, bank in chunks:
                rt.result_into(
                    seq, [(out[lo:hi], 0, n_out)], bank, accumulate=False, wait=False
                )
        ev3 = _event() if stats_sites is not None else None
    except BaseException:
        for _lo, _hi, seq, bank in chunks:
            _abort_bank(rt, seq, bank, waited=(bank in waited_banks))
        raise
    for _lo, _hi, seq, bank in chunks:
        rt.retire(seq, bank)
    if fuse_act and done < n:
        out[done:].copy_(_clamped_relu2(out[done:].contiguous(), clamp_scale))
    elif clamp_scale > 0.0 and not fuse_act:
        out = _clamped_relu2(out, clamp_scale)
    if stats_sites is not None:
        stats_sites.append((site_kind, layer_idx, n, done, ev0, ev1, ev2, ev3))
    return out


def _npu_forward(inner, input_ids, positions, inputs_embeds):
    from vllm.distributed import get_pp_group

    pp_group = get_pp_group()
    if not (pp_group.is_first_rank and pp_group.is_last_rank):
        # PP intermediate states and PPMissingLayer readouts belong to the
        # original model forward, not this full-trunk NPU loop.
        return None

    from vllm.models.mistral.mistral5.amd.gdp import MistralGDPAttention
    from vllm.models.mistral.mistral5.amd.mlp import ClampedReLU2FeedForward
    from vllm.models.mistral.mistral5.amd.moe import MistralLatentMoE
    from vllm.models.mistral.mistral5.amd.sparse_mqa import (
        MistralSparseMQAAttention,
    )

    validate_residual_dtype(inner)
    if inputs_embeds is not None:
        validate_residual_dtype(inner, inputs_embeds)
    else:
        embed_weight = getattr(
            getattr(inner, "embed_tokens", None), "weight", None
        )
        if embed_weight is not None:
            validate_residual_dtype(inner, embed_weight)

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
        _State.split_total_cols,
        _State.split_c_npu,
        int(rt.pitch(npu.GDN_IN)),
        _State.split_ratio * _State.slow,
        _State.split_lat,
        rt.banks,
    )
    if not _maybe_wake(n):
        return None  # caller falls back to GPU forward

    if inputs_embeds is not None:
        hidden_states = inputs_embeds
    else:
        assert input_ids is not None
        hidden_states = inner.embed_input_ids(input_ids)
    if inner.residual_in_fp32:
        hidden_states = hidden_states.float()
    residual_streams = hidden_states.repeat(1, inner.num_residual_streams)
    validate_residual_dtype(inner, residual_streams)

    normed = None
    shortcut = None
    if inner.start_layer < inner.end_layer:
        first_l = layer_at(inner, inner.start_layer)
        normed = _wide_read_norm(
            first_l.attention_wide_residual,
            residual_streams,
            first_l.input_layernorm,
        )
        if isinstance(first_l.mlp, MistralLatentMoE):
            shortcut = _wide_read_norm(
                first_l.mlp.shortcut_wide_residual,
                residual_streams,
                first_l.mlp.shortcut_norm,
            )

    for idx in range(inner.start_layer, inner.end_layer):
        layer = layer_at(inner, idx)
        if normed is None:
            normed = _wide_read_norm(
                layer.attention_wide_residual,
                residual_streams,
                layer.input_layernorm,
            )
        if shortcut is None and isinstance(layer.mlp, MistralLatentMoE):
            shortcut = _wide_read_norm(
                layer.mlp.shortcut_wide_residual,
                residual_streams,
                layer.mlp.shortcut_norm,
            )

        ready = not _State.failed and idx >= _State.first_layer
        down_info = _State.down_layers.get(idx) if shortcut is not None else None
        down_chunks: list[tuple[int, int, int, int]] = []
        down_ev0 = None
        down_on_side = False
        routed_input = None
        router_logits = None

        def _finish_pending_down() -> None:
            nonlocal down_chunks, routed_input
            if not down_chunks or down_info is None:
                return
            dlid, dmod, dkind, dn_out = down_info
            d_chunks, d_ev0 = down_chunks, down_ev0
            down_chunks = []
            if down_on_side:
                routed_input = _finish_down_on_side(
                    dlid, idx, dmod, dkind, shortcut, dn_out, prog, d_chunks, d_ev0, stats_sites
                )
            else:
                routed_input = _shared_finish(
                    dlid, idx, dmod, dkind, shortcut, dn_out, prog, d_chunks, d_ev0, stats_sites,
                    site_kind="down",
                )

        try:
            if isinstance(layer.self_attn, MistralGDPAttention):
                in_info = _State.in_layers.get(idx)
                gate_logits = None
                if (
                    ready
                    and in_info is not None
                    and split_s > 0
                    and _rows_ok(normed, k)
                ):
                    lid, mod, kind, c_npu = in_info
                    attn = layer.self_attn
                    moe_for_gate = layer.mlp if isinstance(layer.mlp, MistralLatentMoE) else None

                    def _gdp_extra():
                        nonlocal gate_logits, router_logits
                        gate_logits, _ = attn.w_decay_beta(normed)
                        if moe_for_gate is not None and shortcut is not None:
                            router_logits, _ = moe_for_gate.gate(shortcut)

                    qkv_gate = _split_project(
                        lid, mod, kind, normed, c_npu, split_s, prog, stats_sites, "in", idx,
                        extra_gpu_fn=_gdp_extra,
                    )
                else:
                    qkv_gate = None
                if qkv_gate is not None:
                    from vllm.utils.torch_utils import _encode_layer_name

                    if (
                        not _State.failed
                        and down_info is not None
                        and prog > 0
                        and _rows_ok(shortcut, k)
                    ):
                        started_dn = _start_down_on_side(
                            down_info[0], shortcut, prog, stats_sites
                        )
                        if started_dn is not None:
                            down_chunks, down_ev0 = started_dn
                            down_on_side = True
                    attn = layer.self_attn
                    output_dim = attn.output_dim // attn.tp_size
                    mixed_qkv, gate = qkv_gate.split(
                        [
                            (attn.q_dim + attn.k_dim + attn.v_dim) // attn.tp_size,
                            output_dim,
                        ],
                        dim=-1,
                    )
                    if gate_logits is None:
                        gate_logits, _ = attn.w_decay_beta(normed)
                    out = normed.new_empty(normed.size(0), output_dim)
                    torch.ops.vllm.mistral5_amd_gdp_attention(
                        mixed_qkv,
                        gate_logits,
                        out,
                        layer_name=_encode_layer_name(attn.prefix),
                    )
                    update, _ = attn.o_proj(attn.o_norm(out, gate))
                else:
                    update = layer.self_attn(positions, normed)
            elif isinstance(layer.self_attn, MistralSparseMQAAttention):
                qkv_info = _State.qkv_layers.get(idx)
                if (
                    ready
                    and qkv_info is not None
                    and split_s > 0
                    and _rows_ok(normed, k)
                ):
                    lid, mod, kind, c_npu = qkv_info
                    moe_for_gate = layer.mlp if isinstance(layer.mlp, MistralLatentMoE) else None

                    def _qkv_extra():
                        nonlocal router_logits
                        if moe_for_gate is not None and shortcut is not None:
                            router_logits, _ = moe_for_gate.gate(shortcut)

                    proj = _split_project(
                        lid, mod, kind, normed, c_npu, split_s, prog, stats_sites, "qkv", idx,
                        extra_gpu_fn=_qkv_extra,
                    )
                else:
                    proj = None
                if proj is not None:
                    if (
                        not _State.failed
                        and down_info is not None
                        and prog > 0
                        and _rows_ok(shortcut, k)
                    ):
                        started_dn = _start_down_on_side(
                            down_info[0], shortcut, prog, stats_sites
                        )
                        if started_dn is not None:
                            down_chunks, down_ev0 = started_dn
                            down_on_side = True
                    attn = layer.self_attn
                    orig_qkv = attn.qkv_proj
                    orig_oproj = attn.o_proj
                    given = npu.Given()
                    given.out = proj
                    attn.qkv_proj = given
                    op_info = _State.oproj_layers.get(idx)
                    if (
                        ready
                        and not _State.failed
                        and op_info is not None
                        and prog > 0
                        and n >= _OPROJ_MIN_TOKENS
                    ):
                        class _NpuOProj(torch.nn.Module):
                            def forward(self_op, x_in):
                                # Finish pending `down` first (completed during attention)
                                # so all banks are free for o_proj.
                                _finish_pending_down()
                                res = _run_smqa_oproj_npu(
                                    idx, op_info, x_in, prog, k, stats_sites
                                )
                                if res is not None:
                                    return res, None
                                return orig_oproj(x_in)

                        attn.o_proj = _NpuOProj()
                    try:
                        update = attn(normed, normed_hidden_states=normed)
                    finally:
                        attn.qkv_proj = orig_qkv
                        attn.o_proj = orig_oproj
                else:
                    update = layer.self_attn(normed, normed_hidden_states=normed)
            else:
                update = layer.self_attn(normed, normed_hidden_states=normed)

            if layer.mlp is None:
                if down_chunks:
                    with torch.cuda.stream(_State.side_stream if down_on_side else torch.cuda.current_stream()):
                        for _lo, _hi, seq, bank in down_chunks:
                            _abort_bank(rt, seq, bank, waited=False)
                    down_chunks = []
                if has_bound_projection(layer):
                    # Do not fuse this final write into the next layer read or
                    # the final readout: projection belongs after the write.
                    residual_streams = _wide_write(
                        layer.attention_wide_residual, residual_streams, update
                    )
                    residual_streams = project_post_layer(residual_streams, layer)
                    normed = None
                    shortcut = None
                    continue
                if idx + 1 < inner.end_layer:
                    nxt = layer_at(inner, idx + 1)
                    if isinstance(nxt.mlp, MistralLatentMoE):
                        residual_streams, normed, shortcut = _wide_write_read2_norm(
                            layer.attention_wide_residual,
                            residual_streams,
                            update,
                            None,
                            nxt.attention_wide_residual,
                            nxt.input_layernorm,
                            nxt.mlp.shortcut_wide_residual,
                            nxt.mlp.shortcut_norm,
                        )
                    else:
                        residual_streams, normed = _wide_write_read_norm(
                            layer.attention_wide_residual,
                            residual_streams,
                            update,
                            nxt.attention_wide_residual,
                            nxt.input_layernorm,
                        )
                        shortcut = None
                elif pp_group.is_last_rank:
                    residual_streams, normed = _wide_write_read_norm(
                        layer.attention_wide_residual,
                        residual_streams,
                        update,
                        inner.wide_residual_readout,
                        inner.norm,
                    )
                    shortcut = None
                else:
                    residual_streams = _wide_write(
                        layer.attention_wide_residual, residual_streams, update
                    )
                    normed = None
                    shortcut = None
                continue

            if has_bound_attn_projection(layer):
                residual_streams = _wide_write(
                    layer.attention_wide_residual, residual_streams, update
                )
                residual_streams = project_post_attn(residual_streams, layer)
                ffn_input = layer.ffn_wide_residual.read_normed(
                    residual_streams, layer.post_attention_layernorm
                )
            else:
                residual_streams, ffn_input = _wide_write_read_norm(
                    layer.attention_wide_residual,
                    residual_streams,
                    update,
                    layer.ffn_wide_residual,
                    layer.post_attention_layernorm,
                )

            update2 = None
            if isinstance(layer.mlp, MistralLatentMoE):
                moe = layer.mlp
                sh_info = _State.shared_layers.get(idx)
                sh_dn_info = _State.shared_dn_layers.get(idx)
                if down_chunks:
                    if router_logits is None:
                        router_logits, _ = moe.gate(shortcut)
                    _finish_pending_down()
                if (
                    ready
                    and not _State.failed
                    and sh_info is not None
                    and prog > 0
                    and _rows_ok(ffn_input, k)
                ):
                    lid, mod, kind, n_out = sh_info
                    if sh_dn_info is not None:
                        started = _start_shared_up_on_side(lid, ffn_input, prog)
                        if started is not None:
                            _ev_in, first_chunks = started
                            ev_r0 = _event() if stats_sites is not None else None
                            try:
                                if router_logits is None:
                                    router_logits, _ = moe.gate(shortcut)
                                if routed_input is None:
                                    routed_input, _ = moe.routed_expert_down_proj(
                                        shortcut
                                    )
                                routed = call_routed_experts_normed(
                                    moe, routed_input, router_logits
                                )
                                routed, _ = moe.routed_expert_up_proj(routed)
                            except BaseException:
                                with torch.cuda.stream(_State.side_stream):
                                    for _lo, _hi, seq, bank in first_chunks:
                                        _abort_bank(rt, seq, bank, waited=False)
                                raise
                            ev_r1 = _event() if stats_sites is not None else None
                            shared_out, ev_done = _finish_shared_both_on_side(
                                lid,
                                n_out,
                                sh_dn_info,
                                ffn_input,
                                prog,
                                k,
                                float(moe.shared_experts.clamp_scale),
                                first_chunks,
                            )
                            if ev_done is not None and shared_out is not None:
                                torch.cuda.current_stream().wait_event(ev_done)
                                ev_r2 = _event() if stats_sites is not None else None
                                update = routed
                                update2 = shared_out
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
                                update = routed
                                update2 = moe.shared_experts(ffn_input)
                        elif routed_input is not None:
                            routed = call_routed_experts_normed(
                                moe, routed_input, router_logits
                            )
                            routed, _ = moe.routed_expert_up_proj(routed)
                            shared = moe.shared_experts(ffn_input)
                            update = routed
                            update2 = shared
                        else:
                            routed, shared = moe(ffn_input, shortcut, shortcut)
                            update = routed
                            update2 = shared
                    else:
                        chunks, ev0 = _shared_kick(lid, ffn_input, prog, stats_sites)
                        if chunks:
                            try:
                                if router_logits is None:
                                    router_logits, _ = moe.gate(shortcut)
                                if routed_input is None:
                                    routed_input, _ = moe.routed_expert_down_proj(
                                        shortcut
                                    )
                                routed = call_routed_experts_normed(
                                    moe, routed_input, router_logits
                                )
                                routed, _ = moe.routed_expert_up_proj(routed)
                            except BaseException:
                                for _lo, _hi, seq, bank in chunks:
                                    _abort_bank(rt, seq, bank, waited=False)
                                raise
                            sh_act = _shared_finish(
                                lid,
                                idx,
                                mod,
                                kind,
                                ffn_input,
                                n_out,
                                prog,
                                chunks,
                                ev0,
                                stats_sites,
                                clamp_scale=float(moe.shared_experts.clamp_scale),
                            )
                            shared, _ = moe.shared_experts.w2(sh_act)
                            update = routed
                            update2 = shared
                        elif routed_input is not None:
                            routed = call_routed_experts_normed(
                                moe, routed_input, router_logits
                            )
                            routed, _ = moe.routed_expert_up_proj(routed)
                            shared = moe.shared_experts(ffn_input)
                            update = routed
                            update2 = shared
                        else:
                            routed, shared = moe(ffn_input, shortcut, shortcut)
                            update = routed
                            update2 = shared
                elif routed_input is not None:
                    routed = call_routed_experts_normed(
                        moe, routed_input, router_logits
                    )
                    routed, _ = moe.routed_expert_up_proj(routed)
                    shared = moe.shared_experts(ffn_input)
                    update = routed
                    update2 = shared
                else:
                    routed, shared = moe(ffn_input, shortcut, shortcut)
                    update = routed
                    update2 = shared
            elif isinstance(layer.mlp, ClampedReLU2FeedForward):
                mlp_info = _State.mlp_layers.get(idx)
                mlp_dn_info = _State.mlp_dn_layers.get(idx)
                if (
                    ready
                    and mlp_info is not None
                    and split_s > 0
                    and _rows_ok(ffn_input, k)
                ):
                    lid, mod, kind, c_npu = mlp_info
                    act_out = _split_project(
                        lid,
                        mod,
                        kind,
                        ffn_input,
                        c_npu,
                        split_s,
                        prog,
                        stats_sites,
                        "mlp",
                        idx,
                        clamp_scale=float(layer.mlp.clamp_scale),
                    )
                else:
                    act_out = None
                if act_out is not None:
                    update = None
                    if (
                        not _State.failed
                        and mlp_dn_info is not None
                        and split_s > 0
                        and prog > 0
                        and n >= _MLP_DOWN_MIN_TOKENS
                    ):
                        update = _run_mlp_down_npu(
                            idx, mlp_dn_info, act_out, split_s, prog, k, stats_sites
                        )
                    if update is None:
                        update, _ = layer.mlp.w2(act_out)
                else:
                    update = layer.mlp(ffn_input)
            else:
                update = layer.mlp(ffn_input)
        except BaseException:
            if down_chunks:
                with torch.cuda.stream(_State.side_stream if down_on_side else torch.cuda.current_stream()):
                    for _lo, _hi, seq, bank in down_chunks:
                        _abort_bank(rt, seq, bank, waited=False)
            raise

        if has_bound_projection(layer):
            # The attention write + FFN read-norm fusion above is complete.
            # Materialize the FFN update once (including MoE routed+shared),
            # project the fully written streams, and invalidate cached reads.
            merged = update if update2 is None else (update + update2)
            residual_streams = _wide_write(
                layer.ffn_wide_residual, residual_streams, merged
            )
            residual_streams = project_post_layer(residual_streams, layer)
            normed = None
            shortcut = None
        elif idx + 1 < inner.end_layer:
            nxt = layer_at(inner, idx + 1)
            if isinstance(nxt.mlp, MistralLatentMoE):
                residual_streams, normed, shortcut = _wide_write_read2_norm(
                    layer.ffn_wide_residual,
                    residual_streams,
                    update,
                    update2,
                    nxt.attention_wide_residual,
                    nxt.input_layernorm,
                    nxt.mlp.shortcut_wide_residual,
                    nxt.mlp.shortcut_norm,
                )
            else:
                residual_streams, normed = _wide_write_read_norm(
                    layer.ffn_wide_residual,
                    residual_streams,
                    update,
                    nxt.attention_wide_residual,
                    nxt.input_layernorm,
                    update2=update2,
                )
                shortcut = None
        elif pp_group.is_last_rank:
            residual_streams, normed = _wide_write_read_norm(
                layer.ffn_wide_residual,
                residual_streams,
                update,
                inner.wide_residual_readout,
                inner.norm,
                update2=update2,
            )
            shortcut = None
        else:
            merged = update if update2 is None else (update + update2)
            residual_streams = _wide_write(
                layer.ffn_wide_residual, residual_streams, merged
            )
            normed = None
            shortcut = None

    out = (
        normed
        if normed is not None
        else _wide_read_norm(inner.wide_residual_readout, residual_streams, inner.norm)
    )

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
                2.0, max(0.7, 0.5 * _State.slow + 0.5 * (busy_ms / _State.want_ms))
            )
    if stats_sites is not None:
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
            "n": n,
            "wall_ms": round((time.perf_counter() - t0) * 1e3, 2),
            "prog": prog,
            "split_s": split_s,
            "slow": round(_State.slow, 3),
            "want_ms": round(_State.want_ms, 2),
            "chains": v[i],
            "busy_ms": round(v[i + 1] / 1e6, 2),
            "k2d_ms": round(v[i + 2] / 1e6, 2),
            "counters": rt.counters(),
            "sites": sites_json,
        }
        with open(_STATS, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return out


def causal_forward(
    self,
    input_ids,
    positions,
    intermediate_tensors=None,
    inputs_embeds=None,
):
    n = positions.shape[-1]
    if (
        n >= _MIN_TOKENS
        and intermediate_tensors is None
        and not _failed()
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm.distributed import get_pp_group

        pp_group = get_pp_group()
        if not (pp_group.is_first_rank and pp_group.is_last_rank):
            return _ORIG_CAUSAL_FORWARD(
                self, input_ids, positions, intermediate_tensors, inputs_embeds
            )
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        _open(self.model)
        # During startup profile_run (attn_metadata is None), let the original
        # forward compile Mistral5Model under the KV reservation so
        # torch.compile runs with the exact same graph/shapes as GPU-only.
        profile = (
            is_forward_context_available()
            and get_forward_context().attn_metadata is None
        )
        if _State.rt is not None and not _failed() and not profile:
            out = _npu_forward(self.model, input_ids, positions, inputs_embeds)
            if out is not None:
                return out
    return _ORIG_CAUSAL_FORWARD(
        self, input_ids, positions, intermediate_tensors, inputs_embeds
    )


def cg_forward(
    self,
    input_ids,
    positions,
    intermediate_tensors=None,
    inputs_embeds=None,
    **kwargs,
):
    n = positions.shape[-1]
    if (
        n >= _MIN_TOKENS
        and intermediate_tensors is None
        and not _failed()
        and not torch.cuda.is_current_stream_capturing()
    ):
        from vllm.distributed import get_pp_group

        pp_group = get_pp_group()
        if not (pp_group.is_first_rank and pp_group.is_last_rank):
            return _ORIG_CG_FORWARD(
                self,
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                **kwargs,
            )
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        inner = self.language_model.model
        _open(inner)
        profile = (
            is_forward_context_available()
            and get_forward_context().attn_metadata is None
        )
        if _State.rt is not None and not _failed() and not profile:
            out = _npu_forward(inner, input_ids, positions, inputs_embeds)
            if out is not None:
                return out
    return _ORIG_CG_FORWARD(
        self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
    )


def register() -> None:
    if not enabled():
        return
    try:
        from vllm.models.mistral.mistral5.amd import model as m5m
    except ImportError:
        return
    global _ORIG_CAUSAL_FORWARD, _ORIG_CG_FORWARD
    cls = m5m.Mistral5ForCausalLM
    cg_cls = m5m.Mistral5ForConditionalGeneration
    if getattr(cls, "_strix_npu", False) and getattr(cg_cls, "_strix_npu", False):
        return
    targets()  # validate STRIX_NPU_MISTRAL5 at startup
    _parse_sd_hadamard()  # validate STRIX_NPU_MISTRAL5_SD_HADAMARD at startup
    if not getattr(cls, "_strix_npu", False):
        _ORIG_CAUSAL_FORWARD = cls.forward
        cls.forward = npu.releases_kv_reserve(causal_forward)
        cls._strix_npu = True
    if not getattr(cg_cls, "_strix_npu", False):
        _ORIG_CG_FORWARD = cg_cls.forward
        cg_cls.forward = npu.releases_kv_reserve(cg_forward)
        cg_cls._strix_npu = True
    _logger().info(
        "libstrix: npu prefill patch installed for Mistral5 (%s)",
        "STRIX_ENABLE=npu" if npu.forced() else f"{npu.DEVICE} found",
    )
