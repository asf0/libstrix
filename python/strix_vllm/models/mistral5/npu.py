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
  * `mlp` (4 dense FFN layers): `w1` (`12,288 x 3,072`, 11 of 14 panels),
    row-split with zero trailing columns.
  * `qkv` (8 Sparse MQA layers, opt-in): `qkv_proj`, row-split when
    `n_out <= 16,800`.
  * `down` (28 MoE layers): `routed_expert_down_proj` (`768 x 3,072`, 1 of 14
    panels), kicked right after `in_proj`/`qkv` retires so it hides behind
    `self_attn` core, `wide_residual_write_read_norm`, and `moe.gate`.

STRIX_NPU_MISTRAL5 picks targets (default `in_proj,shared,mlp,qkv,down`).
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import ClassVar

import strix
import torch

from strix_vllm import disabled, npu
from strix_vllm.models.mistral5.abliteration import (
    has_bound_projection,
    layer_at,
    project_post_layer,
    validate_residual_dtype,
)
from strix_vllm.models.mistral5.ops import call_routed_experts_normed

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "1024")
_DEFAULT_SIZES = "544,896,1792,3584,3712"
_DEFAULT_SIZES_BF16 = "544,896,1792,3584"
_SIZES_IN = npu.sizes(_DEFAULT_SIZES)
_RATIO = float(os.environ.get("STRIX_NPU_SPLIT_RATIO") or "1.05")
_LAT = float(os.environ.get("STRIX_NPU_SPLIT_LAT") or "400.0")
_STATS = os.environ.get("STRIX_NPU_STATS") or ""
_DIAG_ON = int(os.environ.get("STRIX_NPU_DIAG") or "0") > 0
_WAKE_MS = float(os.environ.get("STRIX_NPU_WAKE_MS") or "140")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")

_DEFAULT_TARGETS = "in_proj,shared,mlp,qkv,down"
_VALID_TARGETS = frozenset(("in_proj", "shared", "mlp", "qkv", "down"))

# Disjoint layer-id spaces inside the single GDN_IN runtime.
_IN_ID = 0
_SHARED_ID = 1000
_MLP_ID = 2000
_QKV_ID = 3000
_DOWN_ID = 4000

# Calibrated K=3072 NPU time model (so adaptive `slow` stays ~1.00).
_BUSY_FIXED = 2.55
_BUSY_ROW = 3.20e-3
_PANELS = 14
_LAYER_MS_PER_ROW = 0.011
_WQKV_TOTAL_COLS = 18432


def targets(raw: str | None = None) -> frozenset[str]:
    """STRIX_NPU_MISTRAL5 parsed (default `in_proj,shared,mlp,qkv,down`)."""
    use = raw if raw is not None else os.environ.get("STRIX_NPU_MISTRAL5", "")
    if not use.strip():
        use = _DEFAULT_TARGETS
    names = {part.strip() for part in use.split(",") if part.strip()}
    bad = sorted(names - _VALID_TARGETS)
    if bad:
        raise ValueError(
            f"STRIX_NPU_MISTRAL5: unknown {bad}; use in_proj, shared, mlp, qkv, down"
        )
    return frozenset(names)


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
    """(n_out, k_in, kind) for a no-bias TP=1 BF16/MXFP8/MXFP4/LUT16 linear, or None."""
    if mod is None:
        return None
    if getattr(mod, "bias", None) is not None:
        return None
    if getattr(mod, "tp_size", 1) != 1:
        return None
    w = getattr(mod, "weight", None)
    if w is None or w.dim() != 2:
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
    """Dequantize/slice `[0:n_cols, :]` to contiguous BF16 (one layer at a time)."""
    w = mod.weight[:n_cols].detach()
    if kind == "bf16":
        return w.contiguous()
    s = mod.weight_scale[:n_cols].detach()
    if not w.is_contiguous():
        w = w.contiguous()
    if not s.is_contiguous():
        s = s.contiguous()
    if kind == "mxfp8":
        return torch.ops.strix.mxfp8_dequant(w, s)
    if kind == "mxfp4":
        return torch.ops.strix.mxfp4_dequant(w, s)
    if kind == "lut16":
        return torch.ops.strix.lut16_dequant(w, s)
    if kind == "w5":
        return torch.ops.strix.w5_dequant(w, s)
    if kind in ("w8g32", "w8g128"):
        g = 128 if kind == "w8g128" else 32
        n, k = int(w.shape[0]), int(w.shape[1])
        return (
            (w.to(torch.bfloat16).contiguous().view(n, k // g, g) - 128.0)
            * s.to(torch.bfloat16).view(n, k // g, 1)
        ).reshape(n, k)
    raise ValueError(f"unsupported linear kind {kind!r}")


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
        name, _ = torch.ops.strix.linear_w5_choose(x_slice, w, s, None)
        return name == "w5_dequant"
    return False


def _run_linear(mod, kind: str, x_slice: torch.Tensor, out_slice: torch.Tensor) -> None:
    """Compute `mod(x_slice)` into `out_slice` (zero-copy for bf16/dequant+mm)."""
    if kind == "bf16":
        torch.mm(x_slice, mod.weight.t(), out=out_slice)
        return
    w = mod.weight
    s = mod.weight_scale
    if (
        w.stride(1) == 1
        and s.stride(1) == 1
        and w.stride(0) % 16 == 0
        and _can_zero_copy_dequant(kind, x_slice, w, s)
    ):
        if kind == "mxfp4":
            dq = torch.ops.strix.mxfp4_dequant
        elif kind == "lut16":
            dq = torch.ops.strix.lut16_dequant
        elif kind == "w5":
            dq = torch.ops.strix.w5_dequant
        else:
            dq = torch.ops.strix.mxfp8_dequant
        w_bf16 = dq(w, s)
        torch.mm(x_slice, w_bf16.t(), out=out_slice)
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
    w = mod.weight[col_start:]
    s = mod.weight_scale[col_start:]
    if not w.is_contiguous():
        w = w.contiguous()
    if not s.is_contiguous():
        s = s.contiguous()
    if _can_zero_copy_dequant(kind, x_slice, w, s):
        if kind == "mxfp4":
            dq = torch.ops.strix.mxfp4_dequant
        elif kind == "lut16":
            dq = torch.ops.strix.lut16_dequant
        elif kind == "w5":
            dq = torch.ops.strix.w5_dequant
        else:
            dq = torch.ops.strix.mxfp8_dequant
        w_bf16 = dq(w, s)
        torch.mm(x_slice, w_bf16.t(), out=out_slice)
        return
    if kind == "mxfp8":
        res = torch.ops.strix.linear_mxfp8(x_slice, w, s, None)
    elif kind == "mxfp4":
        res = torch.ops.strix.linear_mxfp4(x_slice, w, s, None)
    elif kind == "lut16":
        res = torch.ops.strix.linear_lut16(x_slice, w, s, None)
    elif kind == "w5":
        res = torch.ops.strix.linear_w5(x_slice, w, s, None)
    elif kind in ("w8g32", "w8g128"):
        g = 128 if kind == "w8g128" else 32
        cu = int(torch.cuda.get_device_properties(x_slice.device).multi_processor_count)
        res = torch.ops.strix.linear_w8a16(x_slice, w, s, None, cu, g)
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
    mlp_layers: ClassVar[dict[int, tuple[int, object, str, int]]] = {}
    qkv_layers: ClassVar[dict[int, tuple[int, object, str, int]]] = {}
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
    keepalive = False
    fused_ok = False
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
    mlps = []
    qkvs = []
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
        if "shared" in want and isinstance(layer.mlp, MistralLatentMoE):
            mod = getattr(getattr(layer.mlp, "shared_experts", None), "w1", None)
            spec = _linear_spec(mod, k)
            if spec is not None and spec[0] <= pitch:
                n_out, _, kind = spec
                shs.append((idx, _SHARED_ID + idx, mod, kind, n_out, n_out))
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
    return ins, shs, mlps, qkvs, downs


def _warm(rt, ids: list[int], sizes: tuple[int, ...], k: int) -> None:
    x = torch.zeros((max(sizes), k), dtype=torch.bfloat16, device="cuda")
    for rows in sizes:
        for lid in ids:
            seq = rt.kick(lid, npu.GDN_IN, x[:rows], 0)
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
        pitch = int(npu.pitch(npu.GDN_IN))
        ins, shs, mlps, qkvs, downs = _plan(model, want, k, pitch)
        in_is_bf16 = bool(ins) and ins[0][3] == "bf16"
        sizes = npu.sizes(_DEFAULT_SIZES_BF16 if in_is_bf16 else _DEFAULT_SIZES)
        if len(sizes) > 5:
            raise RuntimeError(
                f"STRIX_NPU_SIZES supports at most 5 row counts, got {sizes}"
            )
        everything = ins + shs + mlps + qkvs + downs
        if not everything:
            raise RuntimeError(
                f"no K={k} projections matched STRIX_NPU_MISTRAL5={','.join(sorted(want))}"
            )
        banks = int(
            os.environ.get("STRIX_NPU_MISTRAL5_BANKS")
            or ("3" if (shs or downs) else "1")
        )
        pci = npu.pci()

        def _stream_layers():
            for _idx, lid, mod, kind, c_npu, _n_out in everything:
                yield lid, npu.GDN_IN, _extract_bf16_slice(mod, kind, c_npu)

        rt = npu.NpuRuntime.open(
            max(sizes),
            _stream_layers(),
            pci,
            banks=banks,
            keepalive_ms=_KEEPALIVE_MS,
            k=k,
        )
        keepalive = _KEEPALIVE_MS > 0 and rt.counters() != {}
        _warm(rt, [e[1] for e in everything], tuple(sizes), k)
        pinned = int(rt.pinned_bytes)
        npu.reserve_for_kv_sizing(pinned)

        _State.rt = rt
        _State.k = k
        _State.sizes = tuple(sizes)
        _State.in_layers = {i: (lid, m, kd, c) for i, lid, m, kd, c, _ in ins}
        _State.shared_layers = {i: (lid, m, kd, c) for i, lid, m, kd, c, _ in shs}
        _State.mlp_layers = {i: (lid, m, kd, c) for i, lid, m, kd, c, _ in mlps}
        _State.qkv_layers = {i: (lid, m, kd, c) for i, lid, m, kd, c, _ in qkvs}
        _State.down_layers = {i: (lid, m, kd, c) for i, lid, m, kd, c, _ in downs}
        _State.has_split = bool(ins or mlps or qkvs)
        if ins:
            _State.split_total_cols = ins[0][5]
            _State.split_c_npu = ins[0][4]
        else:
            _State.split_total_cols = _WQKV_TOTAL_COLS
            _State.split_c_npu = pitch
        _State.wake_lid = everything[0][1]
        _State.wake_x = torch.zeros((sizes[0], k), dtype=torch.bfloat16, device="cuda")
        _State.side_stream = torch.cuda.Stream()
        _State.keepalive = keepalive
        _State.last_time = time.monotonic()
        _State.split_ratio = _RATIO
        _State.split_lat = _LAT
        _State.fused_ok = (
            npu.fused_epilogue()
            and hasattr(strix._C, "npu_epilogue_fused_ok")
            and bool(strix._C.npu_epilogue_fused_ok("cuda"))
        )
        log.info(
            "libstrix: npu prefill on (Mistral5, K=%d): %d in_proj, %d shared, "
            "%d mlp, %d qkv, %d down (sizes=%s, banks=%d, from %d tokens, %.2f GiB pinned, "
            "keep-alive %s, fused_epi=%s)",
            k,
            len(ins),
            len(shs),
            len(mlps),
            len(qkvs),
            len(downs),
            ",".join(map(str, sizes)),
            banks,
            _MIN_TOKENS,
            pinned / 2**30,
            f"{_KEEPALIVE_MS} ms" if keepalive else "off",
            _State.fused_ok,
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
    if kind in ("mxfp4", "mxfp8") and r > 0 and c_npu < total:
        w = mod.weight
        s = mod.weight_scale
        if (
            w.stride(1) == 1
            and s.stride(1) == 1
            and w.stride(0) % 16 == 0
            and _can_zero_copy_dequant(kind, x[:r], w, s)
        ):
            dq = (
                torch.ops.strix.mxfp4_dequant
                if kind == "mxfp4"
                else torch.ops.strix.mxfp8_dequant
            )
            w_bf16 = dq(w, s)
            torch.mm(x[:r], w_bf16.t(), out=out[:r])
            torch.mm(x[r:], w_bf16[c_npu:].t(), out=out[r:, c_npu:])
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
) -> torch.Tensor | None:
    n = int(x.shape[0])
    total = int(mod.weight.shape[0])
    if s <= 0 or s > n or prog <= 0:
        return None
    rt = _State.rt
    r = n - s
    kicked = _kick(lid, x[r:], prog)
    if kicked is None:
        return None
    seq, bank = kicked
    waited = False
    try:
        out = torch.empty((n, total), dtype=x.dtype, device=x.device)
        ev0 = _event() if stats_sites is not None else None
        _run_split_gpu(mod, kind, x, r, c_npu, total, out)
        ev1 = _event() if stats_sites is not None else None
        if stats_sites is not None:
            rt.wait(seq, bank)
            waited = True
            ev2 = _event()
        else:
            ev2 = None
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
    if stats_sites is not None:
        stats_sites.append((site_kind, layer_idx, n, s, ev0, ev1, ev2, ev3))
    return out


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
        and not _DIAG_ON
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
        if _State.fused_ok and (len(chunks) > 1 or fuse_act) and not _DIAG_ON:
            info = rt.info(npu.GDN_IN, prog)
            b_scale = rt.b_scale[(lid, npu.GDN_IN)]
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
                shifts.append(info.shift)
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

        try:
            if isinstance(layer.self_attn, MistralGDPAttention):
                in_info = _State.in_layers.get(idx)
                if (
                    ready
                    and in_info is not None
                    and split_s > 0
                    and _rows_ok(normed, k)
                ):
                    lid, mod, kind, c_npu = in_info
                    qkv_gate = _split_project(
                        lid, mod, kind, normed, c_npu, split_s, prog, stats_sites, "in", idx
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
                        down_chunks, down_ev0 = _shared_kick(
                            down_info[0], shortcut, prog, stats_sites
                        )
                    attn = layer.self_attn
                    output_dim = attn.output_dim // attn.tp_size
                    mixed_qkv, gate = qkv_gate.split(
                        [
                            (attn.q_dim + attn.k_dim + attn.v_dim) // attn.tp_size,
                            output_dim,
                        ],
                        dim=-1,
                    )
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
                    proj = _split_project(
                        lid, mod, kind, normed, c_npu, split_s, prog, stats_sites, "qkv", idx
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
                        down_chunks, down_ev0 = _shared_kick(
                            down_info[0], shortcut, prog, stats_sites
                        )
                    attn = layer.self_attn
                    orig_qkv = attn.qkv_proj
                    given = npu.Given()
                    given.out = proj
                    attn.qkv_proj = given
                    try:
                        update = attn(normed, normed_hidden_states=normed)
                    finally:
                        attn.qkv_proj = orig_qkv
                else:
                    update = layer.self_attn(normed, normed_hidden_states=normed)
            else:
                update = layer.self_attn(normed, normed_hidden_states=normed)

            if layer.mlp is None:
                if down_chunks:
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
                routed_input = None
                router_logits = None
                if down_chunks:
                    router_logits, _ = moe.gate(shortcut)
                    dlid, dmod, dkind, dn_out = down_info
                    d_chunks, d_ev0 = down_chunks, down_ev0
                    down_chunks = []
                    routed_input = _shared_finish(
                        dlid,
                        idx,
                        dmod,
                        dkind,
                        shortcut,
                        dn_out,
                        prog,
                        d_chunks,
                        d_ev0,
                        stats_sites,
                        site_kind="down",
                    )
                if (
                    ready
                    and sh_info is not None
                    and prog > 0
                    and _rows_ok(ffn_input, k)
                ):
                    lid, mod, kind, n_out = sh_info
                    chunks, ev0 = _shared_kick(lid, ffn_input, prog, stats_sites)
                else:
                    chunks, ev0 = [], None
                if chunks:
                    try:
                        if router_logits is None:
                            router_logits, _ = moe.gate(shortcut)
                        if routed_input is None:
                            routed_input, _ = moe.routed_expert_down_proj(shortcut)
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
            elif isinstance(layer.mlp, ClampedReLU2FeedForward):
                mlp_info = _State.mlp_layers.get(idx)
                if (
                    ready
                    and mlp_info is not None
                    and split_s > 0
                    and _rows_ok(ffn_input, k)
                ):
                    lid, mod, kind, c_npu = mlp_info
                    w1_out = _split_project(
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
                    )
                else:
                    w1_out = None
                if w1_out is not None:
                    update, _ = layer.mlp.w2(
                        _clamped_relu2(w1_out, layer.mlp.clamp_scale)
                    )
                else:
                    update = layer.mlp(ffn_input)
            else:
                update = layer.mlp(ffn_input)
        except BaseException:
            if down_chunks:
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
