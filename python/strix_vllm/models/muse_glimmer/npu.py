# SPDX-License-Identifier: GPL-3.0-only
"""Muse-Glimmer-1.5 (30B BF16 & fractional_q4 INT4) prefill on XDNA2 NPU.

Auto-enabled where the NPU is usable (npu.unavailable() is None) and
`--gpu-memory-utilization` is at most STRIX_NPU_MAX_UTIL (0.82);
STRIX_ENABLE=npu forces it past both checks, STRIX_DISABLE=npu wins.
Muse-Glimmer 1.0 FP8 is skipped automatically (`_linear_kind` matches only
`bf16` / `fq4`). Prefill steps with rows >= STRIX_NPU_MIN_TOKENS
(default 1024) outside CUDA-graph capture run eagerly through the layer loop,
leaving `MuseGlimmerModel`'s `@support_torch_compile` graph and decode/verify
CUDA graphs completely untouched.

Hidden width K = 6,656 splits across 3 native chain chunks of k = 2,304
(total 6,912; 256 zero-padded columns on chunk 2). All 52 layers share ONE
`GDN_IN` runtime (`pitch = 16,800`, `k = 2,304`, `banks = 3`) so zero hardware
context switches occur and all 3 K-chunks fold in ONE
`strix::npu_chain_epilogue_fused` launch:

  * `output_gate_proj` (`4,096 x 6,656`, 4 panels): kicked before `qkv_proj`,
    retired after `self.attn(q, k, v)` finishes — 100% overlapped with GPU
    QKV projection, QK-norm, RoPE, and attention.
  * `gate_up_proj` (`39,936 x 6,656`): column-split with the NPU computing
    columns `[0, 16,800)` (14 panels) on a side stream while the GPU computes
    columns `[16,800, 39,936)` (23,136 cols) directly into the same output
    tensor. Microbench on gfx1151 (`banks=3`, `k=2304 x 3`):
    `2k: 24.3 -> 17.8 ms (+26.6%)`, `4k: 48.7 -> 31.6 ms (+35.0%)`,
    `8k: 97.3 -> 65.3 ms (+32.8%)`.
  * `down_proj` (`6,656 x 19,968`): column-split with the NPU computing
    columns `[0, 2,400)` (2 panels) across 3 waves of 3 `k=2304` chunks
    (chunk 8 zero-padded by 768 cols) accumulated into the same output buffer
    via `npu_chain_epilogue_fused(..., accumulate=1)`, interleaved with the
    GPU half split into 3 `K=6,656` chunks (`torch.mm` + `2 x torch.addmm`) so
    hipBLASLt never blocks the side stream. Microbench (`N_npu=2,400`):
    `2k: 13.3 -> 11.0 ms (-17.6%)`, `4k: 25.4 -> 20.3 ms (-19.8%)`,
    `8k: 49.2 -> 40.3 ms (-18.2%)` (+~2.41 GiB pinned across 52 layers).
    Auto-enabled for `fq4` (INT4) checkpoints; opt-in on BF16 via
    `STRIX_NPU_MUSE=gate_up,out_gate,down`.

Supports BF16 (`UnquantizedLinearMethod`), INT4 (`fractional_q4` with
`_strix_fq4_hip`), and GSQ-RCO dense overlays (`lut16g32`, `w5g32`, `w8g32`,
`w8g128`). Pinned memory for 52 layers is ~8.05 GiB without `down_proj`
(~10.46 GiB with `down_proj`); `npu.reserve_for_kv_sizing(pinned)` ensures
vLLM's KV sizing accounts for it.
"""

from __future__ import annotations

import json
import logging
import os
import time
from itertools import islice
from typing import ClassVar

import strix
import torch
import torch.nn.functional as F

from strix_vllm import abliteration_runtime as _abliteration_runtime
from strix_vllm import disabled, npu

_K_FULL = 6656
_K_CHUNK = 2304
_N_CHUNKS = 3
_K_TAIL = _K_FULL - 2 * _K_CHUNK  # 2048 (native K, zero padding)
_PAD_K = 0
_PANEL_N = 1200
_N_GATE_UP_TOTAL = 39936
_MAX_GATE_UP_NPU = 16800
_N_GATE_UP_NPU = int(os.environ.get("STRIX_NPU_GATEUP_COLS") or "15600")
_GATEUP_CHUNK_K = int(os.environ.get("STRIX_NPU_GATEUP_CHUNK_K") or "0")
_N_OUT_GATE = 4096
_N_OUT_GATE_SLIDING = 3600  # 3 full panels (avoids 59%-padded 4th panel when paired with qkv)
_N_QKV_TOTAL = 4608
_MAX_QKV_NPU = (_N_QKV_TOTAL // _PANEL_N) * _PANEL_N  # 3600
_N_QKV_NPU = int(os.environ.get("STRIX_NPU_QKV_COLS") or "1200")
_N_OPROJ_TOTAL = 6656
_K_OPROJ_FULL = 4096
_K_OPROJ_CHUNK = 2048  # 4096 = 2 * 2048 (native K, zero padding)
_N_OPROJ_CHUNKS = 2
_PAD_OPROJ_K = 0
_MAX_OPROJ_NPU = (_N_OPROJ_TOTAL // _PANEL_N) * _PANEL_N  # 6000
_N_OPROJ_NPU = int(os.environ.get("STRIX_NPU_OPROJ_COLS") or "2400")
_N_DOWN_TOTAL = 6656
_K_DOWN_FULL = 19968
_N_DOWN_CHUNKS = 9
_K_DOWN_TAIL = _K_DOWN_FULL - 8 * _K_CHUNK  # 1536 (native K, zero padding)
_PAD_DOWN_K = 0
_MAX_DOWN_NPU = (_N_DOWN_TOTAL // _PANEL_N) * _PANEL_N  # 6000
_N_DOWN_NPU = int(os.environ.get("STRIX_NPU_DOWN_COLS") or "2400")
_BANKS = 3

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "1024")
_GATEUP_MIN_TOKENS = int(os.environ.get("STRIX_NPU_GATEUP_MIN_TOKENS") or "1536")
_DOWN_MIN_TOKENS = int(os.environ.get("STRIX_NPU_DOWN_MIN_TOKENS") or "1536")
_OPROJ_MIN_TOKENS = int(os.environ.get("STRIX_NPU_OPROJ_MIN_TOKENS") or "1536")
_QKV_MIN_TOKENS = int(os.environ.get("STRIX_NPU_QKV_MIN_TOKENS") or "4096")
_SIZES = npu.sizes("1024,2048,4096,8192")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")
_STATS = os.environ.get("STRIX_NPU_STATS") or ""
_DIAG_ON = int(os.environ.get("STRIX_NPU_DIAG") or "0") > 0
_DEFAULT_TARGETS = "gate_up,out_gate"
_VALID_TARGETS = frozenset(("gate_up", "out_gate", "down", "o_proj", "qkv"))

_GATEUP_ID = 0       # lid = _GATEUP_ID + layer * 3 + chunk
_OUTGATE_ID = 1000   # lid = _OUTGATE_ID + layer * 3 + chunk
_DOWN_ID = 2000      # lid = _DOWN_ID + layer * 9 + chunk
_OPROJ_ID = 3000     # lid = _OPROJ_ID + layer * 2 + chunk
_QKV_ID = 4000       # lid = _QKV_ID + layer * 3 + chunk


def targets(raw: str | None = None) -> frozenset[str]:
    use = raw if raw is not None else os.environ.get("STRIX_NPU_MUSE", "")
    if not use.strip():
        use = _DEFAULT_TARGETS
    names = {p.strip() for p in use.split(",") if p.strip()}
    bad = sorted(names - _VALID_TARGETS)
    if bad:
        raise ValueError(
            f"STRIX_NPU_MUSE: unknown {bad}; use gate_up, out_gate, down, o_proj, qkv"
        )
    return frozenset(names)


def hadamard_mode(raw: str | None = None) -> int:
    """Parse ``STRIX_NPU_MUSE_HADAMARD``:
    ``1`` = ``hadamard128`` (default), ``2`` = 2-pass ``rht2_bf16`` per
    2304-chunk, ``0`` = off (un-rotated NPU)."""
    return npu.parse_hadamard_mode("STRIX_NPU_MUSE_HADAMARD", raw, default=1)


def _hadamard128(x: torch.Tensor) -> torch.Tensor:
    xc = x.contiguous()
    if (xc.data_ptr() & 7) != 0:
        xc = xc.clone()
    out = torch.empty_like(xc)
    torch.ops.strix.hadamard128(xc, out)
    return out


def _rht2(x: torch.Tensor) -> torch.Tensor:
    xc = x.contiguous()
    if (xc.data_ptr() & 7) != 0:
        xc = xc.clone()
    out = torch.empty_like(xc)
    torch.ops.strix.rht2_bf16(xc, out)
    return out


def enabled() -> bool:
    return not disabled("npu") and (npu.forced() or npu.unavailable() is None)


def _valid_gateup_cols(cols: int) -> bool:
    return _PANEL_N <= cols <= _MAX_GATE_UP_NPU and cols % _PANEL_N == 0


def _valid_down_cols(cols: int) -> bool:
    return _PANEL_N <= cols <= _MAX_DOWN_NPU and cols % _PANEL_N == 0


def _valid_oproj_cols(cols: int) -> bool:
    return _PANEL_N <= cols <= _MAX_OPROJ_NPU and cols % _PANEL_N == 0


def _valid_qkv_cols(cols: int) -> bool:
    return _PANEL_N <= cols <= _MAX_QKV_NPU and cols % _PANEL_N == 0


def _chunked_mm_t(
    x: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
    chunk_k: int | None = None,
) -> torch.Tensor:
    """Compute `out = x @ w.t()` in `chunk_k` slices (`mm` + `addmm`) so
    hipBLASLt yields between chunks instead of starving `side_stream`."""
    ck = _GATEUP_CHUNK_K if chunk_k is None else int(chunk_k)
    k = int(x.size(1))
    if ck <= 0 or ck >= k:
        torch.mm(x, w.t(), out=out)
        return out
    for k0 in range(0, k, ck):
        k1 = min(k, k0 + ck)
        if k0 == 0:
            torch.mm(x[:, 0:k1], w[:, 0:k1].t(), out=out)
        else:
            torch.addmm(out, x[:, k0:k1], w[:, k0:k1].t(), out=out)
    return out


def _write_stats(
    rt,
    n: int,
    prog: int,
    wall_ms: float,
    stats_path: str | None = None,
) -> dict[str, object] | None:
    """Append one lightweight JSONL step record when STRIX_NPU_STATS is set."""
    path = _STATS if stats_path is None else stats_path
    if not path:
        return None
    st = rt.take_stats()
    i = 3 * npu.GDN_IN
    n_chains = int(st[i])
    busy_ms = round(st[i + 1] / 1e6, 2)
    k2d_ms = round(st[i + 2] / 1e6, 2)
    rec: dict[str, object] = {
        "n": int(n),
        "prog": int(prog),
        "wall_ms": round(wall_ms, 2),
        "gate_up_cols": _State.n_npu_cols,
        "down_cols": _State.n_down_cols,
        "gate_up_chunk_k": _GATEUP_CHUNK_K,
        "gdn_in": {
            "chains": n_chains,
            "busy_ms": busy_ms,
            "k2d_ms": k2d_ms,
        },
        "chains": [
            {
                "rows": int(prog),
                "chains": n_chains,
                "busy_ms": busy_ms,
                "k2d_ms": k2d_ms,
            }
        ],
        "banks": [],
    }
    if hasattr(rt, "counters"):
        rec["counters"] = rt.counters()
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def _logger():
    return logging.getLogger("vllm.strix_vllm.npu")


def _linear_kind(mod, expected_n: int, expected_k: int) -> str | None:
    if mod is None:
        return None
    if getattr(mod, "_strix_fq4_hip", False):
        wp = getattr(mod, "weight_packed", None)
        if wp is not None and wp.shape[0] == expected_n and wp.shape[1] * 2 == expected_k:
            return "fq4"
        return None
    p8 = npu.w8_packed_params(mod)
    if p8 is not None and tuple(p8[0].shape) == (expected_n, expected_k):
        return f"ct_w8g{p8[2]}"
    p4 = npu.w4_packed_params(mod)
    if p4 is not None and p4[0].shape[0] == expected_n and p4[0].shape[1] * 2 == expected_k and p4[2] in (32, 64, 128):
        return f"ct_w4g{p4[2]}"
    w = getattr(mod, "weight", None)
    if w is None or w.dim() != 2:
        return None
    if w.dtype == torch.bfloat16 and tuple(w.shape) == (expected_n, expected_k):
        return "bf16"
    overlay_kind = getattr(mod, "_strix_overlay_kind", None)
    s = getattr(mod, "weight_scale", None)
    if overlay_kind is None or s is None or s.dim() != 2 or s.dtype != torch.bfloat16:
        return None
    if (
        overlay_kind == "lut16g32"
        and w.dtype == torch.uint8
        and tuple(w.shape) == (expected_n, expected_k // 2)
        and tuple(s.shape) == (expected_n, expected_k // 32)
    ):
        return "lut16"
    if (
        overlay_kind == "w5g32"
        and w.dtype == torch.uint8
        and expected_k % 32 == 0
        and tuple(w.shape) == (expected_n, (expected_k // 8) * 5)
        and tuple(s.shape) == (expected_n, expected_k // 32)
    ):
        return "w5"
    if (
        overlay_kind in ("w8g32", "w8g128")
        and w.dtype == torch.uint8
        and tuple(w.shape) == (expected_n, expected_k)
    ):
        g = 128 if overlay_kind == "w8g128" else 32
        if expected_k % g == 0 and tuple(s.shape) == (expected_n, expected_k // g):
            return overlay_kind
    return None


def _dequant_quant_rows(kind: str, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    if kind.startswith("ct_w4g"):
        return npu.dequant_w4_rows(w, s, int(kind[6:]))
    if kind.startswith("ct_w8g"):
        return npu.dequant_w8_rows(w, s, int(kind[6:]))
    if not w.is_contiguous():
        w = w.contiguous()
    if not s.is_contiguous():
        s = s.contiguous()
    if kind == "fq4":
        return torch.ops.strix.fq4_dequant(w, s)
    if kind == "lut16":
        return torch.ops.strix.lut16_dequant(w, s)
    if kind == "w5":
        return torch.ops.strix.w5_dequant(w, s)
    if kind in ("w8g32", "w8g128"):
        g = 128 if kind == "w8g128" else 32
        return npu.dequant_w8_rows(w, s, g)
    raise ValueError(f"unsupported MuseGlimmer NPU linear kind {kind!r}")


def _extract_bf16_rows(
    mod,
    kind: str,
    n_rows: int,
    *,
    npu_hadamard: int = 0,
) -> torch.Tensor:
    if kind == "fq4":
        w = _dequant_quant_rows("fq4", mod.weight_packed[:n_rows], mod._strix_so_row[:n_rows])
    elif kind.startswith("ct_w4g"):
        w_q, w_s, gs = npu.w4_packed_params(mod)
        w = npu.dequant_w4_rows(w_q[:n_rows], w_s[:n_rows], gs)
    elif kind.startswith("ct_w8g"):
        w_q, w_s, gs = npu.w8_packed_params(mod)
        w = npu.dequant_w8_rows(w_q[:n_rows], w_s[:n_rows], gs)
    elif kind in ("lut16", "w5", "w8g32", "w8g128"):
        w = _dequant_quant_rows(kind, mod.weight[:n_rows], mod.weight_scale[:n_rows])
    else:
        w = mod.weight[:n_rows]
    # H128 is symmetric/orthogonal (H^2 = I) and block-128 aligned with all
    # Muse-Glimmer K dimensions, chunk boundaries (2304), and zero-pads:
    #   - npu_hadamard == 1: NPU runs in H128 space (keep _strix_hadamard128
    #     weights as-is with zero load-time transform; rotate non-H128 weights).
    #   - npu_hadamard in (0, 2): NPU expects un-rotated weights prior to
    #     optional per-chunk rht2_bf16 (un-rotate _strix_hadamard128 weights).
    mod_h128 = bool(getattr(mod, "_strix_hadamard128", False))
    if npu_hadamard == 1:
        return w if mod_h128 else _hadamard128(w)
    if mod_h128:
        return _hadamard128(w)
    return w


class _State:
    rt: npu.NpuRuntime | None = None
    failed: bool = False
    tried: bool = False
    sizes: tuple[int, ...] = ()
    gate_up_info: ClassVar[dict[int, tuple[int, str, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]]] = {}
    out_gate_info: ClassVar[dict[int, tuple[int, str, int, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]]] = {}
    qkv_info: ClassVar[dict[int, tuple[str, torch.Tensor, torch.Tensor | None]]] = {}
    qkv_npu_info: ClassVar[dict[int, tuple[int, str, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]] = {}
    oproj_info: ClassVar[dict[int, tuple[int, str, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]] = {}
    down_info: ClassVar[dict[int, tuple[int, str, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]] = {}
    side_stream: torch.cuda.Stream | None = None
    fused_ok: bool = False
    diag_on: bool = _DIAG_ON
    hadamard: int = 0
    last_time: float = 0.0
    n_npu_cols: int = _N_GATE_UP_NPU
    n_down_cols: int = _N_DOWN_NPU
    n_oproj_cols: int = _N_OPROJ_NPU
    n_qkv_cols: int = _N_QKV_NPU
    # Reusable per-call scratch for chunk rotation (keyed by (rows, cols, device)).
    rot_bufs: ClassVar[dict[tuple[int, int, torch.device], torch.Tensor]] = {}
    # Cached BF16 Gemma-RMSNorm weights for fused QK-norm: (head_dim, scale_minus_1, device) -> Tensor
    qk_weights: ClassVar[dict[tuple[int, float, torch.device], torch.Tensor]] = {}


def _get_qk_weight(head_dim: int, scale_minus_1: float, device: torch.device) -> torch.Tensor:
    key = (head_dim, scale_minus_1, device)
    w = _State.qk_weights.get(key)
    if w is None:
        w = torch.full((head_dim,), scale_minus_1, dtype=torch.bfloat16, device=device)
        _State.qk_weights[key] = w
    return w


def _open(model) -> None:
    _State.tried = True
    log = _logger()
    why = npu.util_blocks()
    if why is not None:
        _State.failed = True
        log.warning("libstrix: npu prefill off (MuseGlimmer): %s", why)
        return
    why = npu.unavailable()
    if why is not None:
        _State.failed = True
        log.warning("libstrix: npu prefill off (MuseGlimmer): %s", why)
        return
    if not _valid_gateup_cols(_N_GATE_UP_NPU):
        _State.failed = True
        log.warning(
            "libstrix: npu prefill off (MuseGlimmer): invalid STRIX_NPU_GATEUP_COLS=%d "
            "(expected multiple of %d in %d..%d)",
            _N_GATE_UP_NPU,
            _PANEL_N,
            _PANEL_N,
            _MAX_GATE_UP_NPU,
        )
        return
    if not _valid_down_cols(_N_DOWN_NPU):
        _State.failed = True
        log.warning(
            "libstrix: npu prefill off (MuseGlimmer): invalid STRIX_NPU_DOWN_COLS=%d "
            "(expected multiple of %d in %d..%d)",
            _N_DOWN_NPU,
            _PANEL_N,
            _PANEL_N,
            _MAX_DOWN_NPU,
        )
        return
    if not _valid_oproj_cols(_N_OPROJ_NPU):
        _State.failed = True
        log.warning(
            "libstrix: npu prefill off (MuseGlimmer): invalid STRIX_NPU_OPROJ_COLS=%d "
            "(expected multiple of %d in %d..%d)",
            _N_OPROJ_NPU,
            _PANEL_N,
            _PANEL_N,
            _MAX_OPROJ_NPU,
        )
        return
    if not _valid_qkv_cols(_N_QKV_NPU):
        _State.failed = True
        log.warning(
            "libstrix: npu prefill off (MuseGlimmer): invalid STRIX_NPU_QKV_COLS=%d "
            "(expected multiple of %d in %d..%d)",
            _N_QKV_NPU,
            _PANEL_N,
            _PANEL_N,
            _MAX_QKV_NPU,
        )
        return
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() != 1:
            _State.failed = True
            log.info("libstrix: npu prefill off (MuseGlimmer): requires TP=1")
            return
    except Exception:  # noqa: BLE001
        pass

    explicit_targets = bool(os.environ.get("STRIX_NPU_MUSE", "").strip())
    want = targets()
    layers_list = list(islice(model.layers, model.start_layer, model.end_layer))
    gu_plan: list[tuple[int, object, str]] = []
    og_plan: list[tuple[int, object, str, int]] = []
    op_plan: list[tuple[int, object, str]] = []
    dn_plan: list[tuple[int, object, str]] = []
    qkv_plan: list[tuple[int, object, str]] = []
    qkv_npu_plan: list[tuple[int, object, str]] = []
    layer_types = getattr(getattr(model, "config", None), "layer_types", None) or []
    for idx, layer in enumerate(layers_list, start=model.start_layer):
        if "gate_up" in want:
            gu_mod = getattr(layer.mlp, "gate_up_proj", None)
            gk = _linear_kind(gu_mod, _N_GATE_UP_TOTAL, _K_FULL)
            if gk is not None:
                gu_plan.append((idx, gu_mod, gk))
        qkv_mod = getattr(layer.self_attn, "qkv_proj", None)
        qk = _linear_kind(qkv_mod, _N_QKV_TOTAL, _K_FULL)
        use_qkv_here = False
        if qk is not None:
            qkv_plan.append((idx, qkv_mod, qk))
            if "qkv" in want or (not explicit_targets and qk != "bf16"):
                qkv_npu_plan.append((idx, qkv_mod, qk))
                use_qkv_here = True
        if "out_gate" in want:
            og_mod = getattr(layer.self_attn, "output_gate_proj", None)
            ok = _linear_kind(og_mod, _N_OUT_GATE, _K_FULL)
            if ok is not None:
                is_sliding = (
                    idx < len(layer_types) and layer_types[idx] == "sliding_attention"
                )
                og_cols = (
                    _N_OUT_GATE_SLIDING if (use_qkv_here and is_sliding) else _N_OUT_GATE
                )
                og_plan.append((idx, og_mod, ok, og_cols))
        op_mod = getattr(layer.self_attn, "o_proj", None)
        opk = _linear_kind(op_mod, _N_OPROJ_TOTAL, _K_OPROJ_FULL)
        if opk is not None and ("o_proj" in want or (not explicit_targets and opk != "bf16")):
            op_plan.append((idx, op_mod, opk))
        dn_mod = getattr(layer.mlp, "down_proj", None)
        dk = _linear_kind(dn_mod, _N_DOWN_TOTAL, _K_DOWN_FULL)
        # Auto-enable down_proj on quantized checkpoints (fq4 / GSQ overlays,
        # plenty of KV headroom); keep opt-in on BF16.
        if dk is not None and ("down" in want or (not explicit_targets and dk != "bf16")):
            dn_plan.append((idx, dn_mod, dk))

    if not gu_plan and not og_plan and not dn_plan and not op_plan:
        _State.failed = True
        log.info("libstrix: npu prefill off (MuseGlimmer): no eligible BF16/fq4/overlay layers")
        return

    sizes = tuple(sorted(set(_SIZES)))
    if not sizes:
        _State.failed = True
        return
    req_had = hadamard_mode()
    if req_had == 2 and hasattr(torch.ops.strix, "rht2_bf16"):
        had_mode = 2
    elif req_had == 1 and hasattr(torch.ops.strix, "hadamard128"):
        had_mode = 1
    else:
        had_mode = 0
    pci = npu.pci()
    rt = None
    try:
        def _stream_layers():
            for idx, mod, kind in gu_plan:
                w = _extract_bf16_rows(mod, kind, _N_GATE_UP_NPU, npu_hadamard=had_mode)
                for c in range(_N_CHUNKS):
                    lo = c * _K_CHUNK
                    hi = min(_K_FULL, lo + _K_CHUNK)
                    wc = w[:, lo:hi].contiguous()
                    if had_mode == 2:
                        wc = _rht2(wc)
                    yield (_GATEUP_ID + idx * _N_CHUNKS + c, npu.GDN_IN, wc)
                del w
            for idx, mod, kind, og_cols in og_plan:
                w = _extract_bf16_rows(mod, kind, og_cols, npu_hadamard=had_mode)
                for c in range(_N_CHUNKS):
                    lo = c * _K_CHUNK
                    hi = min(_K_FULL, lo + _K_CHUNK)
                    wc = w[:, lo:hi].contiguous()
                    if had_mode == 2:
                        wc = _rht2(wc)
                    yield (_OUTGATE_ID + idx * _N_CHUNKS + c, npu.GDN_IN, wc)
                del w
            for idx, mod, kind in dn_plan:
                w = _extract_bf16_rows(mod, kind, _N_DOWN_NPU, npu_hadamard=had_mode)
                for c in range(_N_DOWN_CHUNKS):
                    lo = c * _K_CHUNK
                    hi = min(_K_DOWN_FULL, lo + _K_CHUNK)
                    wc = w[:, lo:hi].contiguous()
                    if had_mode == 2:
                        wc = _rht2(wc)
                    yield (_DOWN_ID + idx * _N_DOWN_CHUNKS + c, npu.GDN_IN, wc)
                del w
            for idx, mod, kind in op_plan:
                w = _extract_bf16_rows(mod, kind, _N_OPROJ_NPU, npu_hadamard=had_mode)
                for c in range(_N_OPROJ_CHUNKS):
                    lo = c * _K_OPROJ_CHUNK
                    hi = lo + _K_OPROJ_CHUNK
                    wc = w[:, lo:hi].contiguous()
                    if had_mode == 2:
                        wc = _rht2(wc)
                    yield (_OPROJ_ID + idx * _N_OPROJ_CHUNKS + c, npu.GDN_IN, wc)
                del w
            for idx, mod, kind in qkv_npu_plan:
                w = _extract_bf16_rows(mod, kind, _N_QKV_NPU, npu_hadamard=had_mode)
                for c in range(_N_CHUNKS):
                    lo = c * _K_CHUNK
                    hi = min(_K_FULL, lo + _K_CHUNK)
                    wc = w[:, lo:hi].contiguous()
                    if had_mode == 2:
                        wc = _rht2(wc)
                    yield (_QKV_ID + idx * _N_CHUNKS + c, npu.GDN_IN, wc)
                del w

        t0 = time.perf_counter()
        rt = npu.NpuRuntime.open(
            max(sizes),
            _stream_layers(),
            pci,
            banks=_BANKS,
            keepalive_ms=_KEEPALIVE_MS,
            k=_K_CHUNK,
        )
        # Ensure NPU kernels are warmed for the configured row buckets.
        if gu_plan:
            sample_lid, sample_k = _GATEUP_ID + gu_plan[0][0] * _N_CHUNKS, _K_CHUNK
        elif og_plan:
            sample_lid, sample_k = _OUTGATE_ID + og_plan[0][0] * _N_CHUNKS, _K_CHUNK
        elif dn_plan:
            sample_lid, sample_k = _DOWN_ID + dn_plan[0][0] * _N_DOWN_CHUNKS, _K_CHUNK
        else:
            sample_lid, sample_k = _OPROJ_ID + op_plan[0][0] * _N_OPROJ_CHUNKS, _K_OPROJ_CHUNK
        xz = torch.zeros((max(sizes), sample_k), dtype=torch.bfloat16, device="cuda")
        for r in sizes:
            seq = rt.kick(sample_lid, npu.GDN_IN, xz[:r], bank=0, rows=r)
            rt.wait(seq, 0)
            rt.retire(seq, 0)
        del xz

        pinned = int(rt.pinned_bytes)
        npu.reserve_for_kv_sizing(pinned)

        # Pre-slice GPU halves of gate_up_proj and down_proj once (zero copy for BF16/fq4/overlay/ct).
        _State.gate_up_info.clear()
        for idx, mod, kind in gu_plan:
            if kind == "fq4":
                wp_gpu = mod.weight_packed[_N_GATE_UP_NPU:]
                sor_gpu = mod._strix_so_row[_N_GATE_UP_NPU:]
                soc_gpu = mod._strix_so_col[:, _N_GATE_UP_NPU:].contiguous()
                _State.gate_up_info[idx] = (
                    _GATEUP_ID + idx * _N_CHUNKS, kind, wp_gpu, sor_gpu, soc_gpu
                )
            elif kind.startswith("ct_w4g"):
                w_q, w_s, _ = npu.w4_packed_params(mod)
                _State.gate_up_info[idx] = (
                    _GATEUP_ID + idx * _N_CHUNKS,
                    kind,
                    w_q[_N_GATE_UP_NPU:],
                    w_s[_N_GATE_UP_NPU:],
                    None,
                )
            elif kind.startswith("ct_w8g"):
                w_q, w_s, _ = npu.w8_packed_params(mod)
                _State.gate_up_info[idx] = (
                    _GATEUP_ID + idx * _N_CHUNKS,
                    kind,
                    w_q[_N_GATE_UP_NPU:],
                    w_s[_N_GATE_UP_NPU:],
                    None,
                )
            elif kind in ("lut16", "w5", "w8g32", "w8g128"):
                _State.gate_up_info[idx] = (
                    _GATEUP_ID + idx * _N_CHUNKS,
                    kind,
                    mod.weight[_N_GATE_UP_NPU:],
                    mod.weight_scale[_N_GATE_UP_NPU:],
                    None,
                )
            else:
                w_gpu = mod.weight[_N_GATE_UP_NPU:]
                _State.gate_up_info[idx] = (
                    _GATEUP_ID + idx * _N_CHUNKS, kind, w_gpu, None, None
                )

        _State.out_gate_info.clear()
        for idx, mod, kind, og_cols in og_plan:
            if og_cols < _N_OUT_GATE:
                if kind == "fq4":
                    og_w0 = mod.weight_packed[og_cols:]
                    og_w1 = mod._strix_so_row[og_cols:]
                    og_w2 = mod._strix_so_col[:, og_cols:].contiguous()
                elif kind.startswith("ct_w4g"):
                    w_q, w_s, _ = npu.w4_packed_params(mod)
                    og_w0, og_w1, og_w2 = w_q[og_cols:], w_s[og_cols:], None
                elif kind.startswith("ct_w8g"):
                    w_q, w_s, _ = npu.w8_packed_params(mod)
                    og_w0, og_w1, og_w2 = w_q[og_cols:], w_s[og_cols:], None
                elif kind in ("lut16", "w5", "w8g32", "w8g128"):
                    og_w0, og_w1, og_w2 = mod.weight[og_cols:], mod.weight_scale[og_cols:], None
                else:
                    og_w0, og_w1, og_w2 = mod.weight[og_cols:], None, None
            else:
                og_w0 = og_w1 = og_w2 = None
            _State.out_gate_info[idx] = (
                _OUTGATE_ID + idx * _N_CHUNKS, kind, og_cols, og_w0, og_w1, og_w2
            )

        _State.qkv_info.clear()
        for idx, mod, kind in qkv_plan:
            if kind in ("lut16", "w5", "w8g32", "w8g128"):
                _State.qkv_info[idx] = (kind, mod.weight, mod.weight_scale)

        _State.qkv_npu_info.clear()
        for idx, mod, kind in qkv_npu_plan:
            if kind == "fq4":
                wp_gpu = mod.weight_packed[_N_QKV_NPU:]
                sor_gpu = mod._strix_so_row[_N_QKV_NPU:]
                soc_gpu = mod._strix_so_col[:, _N_QKV_NPU:].contiguous()
                _State.qkv_npu_info[idx] = (
                    _QKV_ID + idx * _N_CHUNKS, kind, wp_gpu, sor_gpu, soc_gpu
                )
            elif kind.startswith("ct_w4g"):
                w_q, w_s, _ = npu.w4_packed_params(mod)
                _State.qkv_npu_info[idx] = (
                    _QKV_ID + idx * _N_CHUNKS, kind, w_q[_N_QKV_NPU:], w_s[_N_QKV_NPU:], None
                )
            elif kind.startswith("ct_w8g"):
                w_q, w_s, _ = npu.w8_packed_params(mod)
                _State.qkv_npu_info[idx] = (
                    _QKV_ID + idx * _N_CHUNKS, kind, w_q[_N_QKV_NPU:], w_s[_N_QKV_NPU:], None
                )
            elif kind in ("lut16", "w5", "w8g32", "w8g128"):
                _State.qkv_npu_info[idx] = (
                    _QKV_ID + idx * _N_CHUNKS, kind, mod.weight[_N_QKV_NPU:], mod.weight_scale[_N_QKV_NPU:], None
                )
            else:
                _State.qkv_npu_info[idx] = (
                    _QKV_ID + idx * _N_CHUNKS, kind, mod.weight[_N_QKV_NPU:], None, None
                )

        _State.oproj_info.clear()
        for idx, mod, kind in op_plan:
            if kind == "fq4":
                wp_gpu = mod.weight_packed[_N_OPROJ_NPU:]
                sor_gpu = mod._strix_so_row[_N_OPROJ_NPU:]
                soc_gpu = mod._strix_so_col[:, _N_OPROJ_NPU:].contiguous()
                _State.oproj_info[idx] = (
                    _OPROJ_ID + idx * _N_OPROJ_CHUNKS, kind, wp_gpu, sor_gpu, soc_gpu
                )
            elif kind.startswith("ct_w4g"):
                w_q, w_s, _ = npu.w4_packed_params(mod)
                _State.oproj_info[idx] = (
                    _OPROJ_ID + idx * _N_OPROJ_CHUNKS, kind, w_q[_N_OPROJ_NPU:], w_s[_N_OPROJ_NPU:], None
                )
            elif kind.startswith("ct_w8g"):
                w_q, w_s, _ = npu.w8_packed_params(mod)
                _State.oproj_info[idx] = (
                    _OPROJ_ID + idx * _N_OPROJ_CHUNKS, kind, w_q[_N_OPROJ_NPU:], w_s[_N_OPROJ_NPU:], None
                )
            elif kind in ("lut16", "w5", "w8g32", "w8g128"):
                _State.oproj_info[idx] = (
                    _OPROJ_ID + idx * _N_OPROJ_CHUNKS, kind, mod.weight[_N_OPROJ_NPU:], mod.weight_scale[_N_OPROJ_NPU:], None
                )
            else:
                _State.oproj_info[idx] = (
                    _OPROJ_ID + idx * _N_OPROJ_CHUNKS, kind, mod.weight[_N_OPROJ_NPU:], None, None
                )

        _State.down_info.clear()
        for idx, mod, kind in dn_plan:
            if kind == "fq4":
                wp_gpu = mod.weight_packed[_N_DOWN_NPU:]
                sor_gpu = mod._strix_so_row[_N_DOWN_NPU:]
                soc_gpu = mod._strix_so_col[:, _N_DOWN_NPU:].contiguous()
                _State.down_info[idx] = (
                    _DOWN_ID + idx * _N_DOWN_CHUNKS, kind, wp_gpu, sor_gpu, soc_gpu
                )
            elif kind.startswith("ct_w4g"):
                w_q, w_s, _ = npu.w4_packed_params(mod)
                _State.down_info[idx] = (
                    _DOWN_ID + idx * _N_DOWN_CHUNKS,
                    kind,
                    w_q[_N_DOWN_NPU:],
                    w_s[_N_DOWN_NPU:],
                    None,
                )
            elif kind.startswith("ct_w8g"):
                w_q, w_s, _ = npu.w8_packed_params(mod)
                _State.down_info[idx] = (
                    _DOWN_ID + idx * _N_DOWN_CHUNKS,
                    kind,
                    w_q[_N_DOWN_NPU:],
                    w_s[_N_DOWN_NPU:],
                    None,
                )
            elif kind in ("lut16", "w5", "w8g32", "w8g128"):
                _State.down_info[idx] = (
                    _DOWN_ID + idx * _N_DOWN_CHUNKS,
                    kind,
                    mod.weight[_N_DOWN_NPU:],
                    mod.weight_scale[_N_DOWN_NPU:],
                    None,
                )
            else:
                w_gpu = mod.weight[_N_DOWN_NPU:]
                _State.down_info[idx] = (
                    _DOWN_ID + idx * _N_DOWN_CHUNKS, kind, w_gpu, None, None
                )

        _State.rt = rt
        _State.sizes = sizes
        _State.side_stream = torch.cuda.Stream(priority=-1)
        _State.last_time = time.monotonic()
        _State.n_npu_cols = _N_GATE_UP_NPU
        _State.n_down_cols = _N_DOWN_NPU
        _State.n_oproj_cols = _N_OPROJ_NPU
        _State.n_qkv_cols = _N_QKV_NPU
        _State.hadamard = had_mode
        _State.diag_on = int(os.environ.get("STRIX_NPU_DIAG") or "0") > 0
        _State.fused_ok = (
            npu.fused_epilogue()
            and hasattr(strix._C, "npu_epilogue_fused_ok")
            and bool(strix._C.npu_epilogue_fused_ok("cuda"))
        )
        log.info(
            "libstrix: npu prefill on (MuseGlimmer, K=%d -> %dx%d): %d gate_up (%d cols, chunk_k=%d), "
            "%d qkv (%d cols), %d out_gate, %d o_proj (%d cols), %d down (%d cols, from %d tok) "
            "(sizes=%s, banks=%d, from %d tok, gate_up from %d tok, %.2f GiB pinned, shifts=%s, "
            "hadamard=%d, fused_epi=%s, open=%.2fs)",
            _K_FULL,
            _N_CHUNKS,
            _K_CHUNK,
            len(gu_plan),
            _N_GATE_UP_NPU,
            _GATEUP_CHUNK_K,
            len(qkv_npu_plan),
            _N_QKV_NPU,
            len(og_plan),
            len(op_plan),
            _N_OPROJ_NPU,
            len(dn_plan),
            _N_DOWN_NPU,
            _DOWN_MIN_TOKENS,
            ",".join(map(str, sizes)),
            _BANKS,
            _MIN_TOKENS,
            _GATEUP_MIN_TOKENS,
            pinned / 2**30,
            rt.shift,
            had_mode,
            _State.fused_ok,
            time.perf_counter() - t0,
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        log.warning("libstrix: npu prefill off (MuseGlimmer): %s", e)
        _State.rt = None
        npu.close_quietly(rt)


def _pick_prog(rows: int) -> int | None:
    for s in _State.sizes:
        if rows <= s:
            return s
    return None


def _get_rot_buf(rows: int, cols: int, device: torch.device) -> torch.Tensor:
    key = (rows, cols, device)
    buf = _State.rot_bufs.get(key)
    if buf is None or buf.shape != (rows, cols):
        if len(_State.rot_bufs) >= 16:
            _State.rot_bufs.clear()
        buf = torch.empty((rows, cols), dtype=torch.bfloat16, device=device)
        _State.rot_bufs[key] = buf
    return buf


def _kick_chunk(
    rt: npu.NpuRuntime,
    lid: int,
    xc: torch.Tensor,
    bank: int,
    prog: int,
    chunk_had: int,
) -> int:
    if chunk_had == 0:
        # npu_chain_pack_a supports arbitrary 16-byte aligned row strides natively.
        return rt.kick(lid, npu.GDN_IN, xc, bank=bank, rows=prog)
    rot_buf = _get_rot_buf(int(xc.shape[0]), int(xc.shape[1]), xc.device)
    rot_buf.copy_(xc)
    if chunk_had == 2:
        torch.ops.strix.rht2_bf16(rot_buf, rot_buf)
    else:
        torch.ops.strix.hadamard128(rot_buf, rot_buf)
    return rt.kick(lid, npu.GDN_IN, rot_buf, bank=bank, rows=prog)


def _kick_x_3chunks(
    rt: npu.NpuRuntime,
    lid_base: int,
    x: torch.Tensor,
    prog: int,
    chunk_had: int = 0,
) -> list[int]:
    """Kick K=6656 (`2304 + 2304 + native 2048`, zero padding) on the current
    stream with zero-copy strided slices when `chunk_had == 0`."""
    s0 = _kick_chunk(rt, lid_base + 0, x[:, 0:_K_CHUNK], 0, prog, chunk_had)
    s1 = _kick_chunk(rt, lid_base + 1, x[:, _K_CHUNK : 2 * _K_CHUNK], 1, prog, chunk_had)
    s2 = _kick_chunk(rt, lid_base + 2, x[:, 2 * _K_CHUNK : _K_FULL], 2, prog, chunk_had)
    return [s0, s1, s2]


def _kick_down_wave(
    rt: npu.NpuRuntime,
    lid_base: int,
    act: torch.Tensor,
    wave: int,
    prog: int,
    chunk_had: int = 0,
) -> list[int]:
    """Kick one 3-chunk wave of K=19968 (`8 x 2304 + native 1536`, zero padding)
    with zero-copy strided slices when `chunk_had == 0`."""
    c0 = wave * 3
    return [
        _kick_chunk(
            rt,
            lid_base + c,
            act[:, (c0 + c) * _K_CHUNK : min(_K_DOWN_FULL, (c0 + c + 1) * _K_CHUNK)],
            c,
            prog,
            chunk_had,
        )
        for c in range(_N_CHUNKS)
    ]


def _kick_oproj_2chunks(
    rt: npu.NpuRuntime,
    lid_base: int,
    x: torch.Tensor,
    prog: int,
    chunk_had: int = 0,
) -> list[int]:
    """Kick K=4096 (`2 x native 2048`, zero padding) with zero-copy strided slices."""
    s0 = _kick_chunk(rt, lid_base + 0, x[:, 0:_K_OPROJ_CHUNK], 0, prog, chunk_had)
    s1 = _kick_chunk(rt, lid_base + 1, x[:, _K_OPROJ_CHUNK:_K_OPROJ_FULL], 1, prog, chunk_had)
    return [s0, s1]


def _finish_nchunks(
    rt: npu.NpuRuntime,
    lid_base: int,
    seqs: list[int],
    out_buf: torch.Tensor,
    rows: int,
    n_out: int,
    prog: int,
    accumulate: bool = False,
) -> None:
    n_chunks = len(seqs)
    waited: set[int] = set()
    try:
        info = rt.info(npu.GDN_IN, prog)
        c_ptrs, c_lens, pitches, shifts, a_scales, b_scales = [], [], [], [], [], []
        for c, seq in enumerate(seqs):
            rt.wait(seq, c)
            waited.add(c)
            cp, cl = rt.c[c][npu.GDN_IN]
            c_ptrs.append(cp)
            c_lens.append(cl)
            pitches.append(info.pitch)
            shifts.append(rt.shift_of(lid_base + c, npu.GDN_IN))
            a_scales.append(rt.a_scale[c])
            b_scales.append(rt.b_scale[(lid_base + c, npu.GDN_IN)])
        if _State.fused_ok and not rt.diag_active():
            tiles = [0, rows, n_out, 0, 1 if accumulate else 0, 0, n_chunks]
            torch.ops.strix.npu_chain_epilogue_fused(
                c_ptrs, c_lens, pitches, shifts, a_scales, b_scales, [out_buf], tiles, 0.0
            )
        else:
            for c, seq in enumerate(seqs):
                rt.result_into(
                    seq,
                    [(out_buf, 0, n_out)],
                    c,
                    accumulate=(accumulate or c > 0),
                    wait=False,
                )
    except BaseException:
        for c, seq in enumerate(seqs):
            if c not in waited:
                try:
                    rt.wait(seq, c)
                except Exception:  # noqa: BLE001
                    pass
            try:
                rt.retire(seq, c)
            except Exception:  # noqa: BLE001
                pass
        raise
    for c, seq in enumerate(seqs):
        rt.retire(seq, c)


_finish_3chunks = _finish_nchunks


def _finish_3chunks_staged(
    rt: npu.NpuRuntime,
    lid_base: int,
    seqs: list[int],
    out_buf: torch.Tensor,
    rows: int,
    n_out: int,
    prog: int,
) -> None:
    """Staged 2+1 epilogue for wide 3-chunk projections (`gate_up_proj` at
    `rows >= 4096`): wait+fuse chunks 0 and 1 as soon as chunk 1 finishes
    (while chunk 2 is still running on NPU and GPU GEMM is compute-bound),
    then accumulate only chunk 2 once it finishes (3x smaller tail epilogue)."""
    if not (_State.fused_ok and not rt.diag_active() and len(seqs) == 3 and rows >= 4096):
        _finish_nchunks(rt, lid_base, seqs, out_buf, rows, n_out, prog, accumulate=False)
        return
    waited: set[int] = set()
    retired: set[int] = set()
    try:
        info = rt.info(npu.GDN_IN, prog)
        # Stage 1: chunks 0 & 1 (overlapped with chunk 2 on NPU + GPU torch.mm).
        c_ptrs, c_lens, pitches, shifts, a_scales, b_scales = [], [], [], [], [], []
        for c in (0, 1):
            rt.wait(seqs[c], c)
            waited.add(c)
            cp, cl = rt.c[c][npu.GDN_IN]
            c_ptrs.append(cp)
            c_lens.append(cl)
            pitches.append(info.pitch)
            shifts.append(rt.shift_of(lid_base + c, npu.GDN_IN))
            a_scales.append(rt.a_scale[c])
            b_scales.append(rt.b_scale[(lid_base + c, npu.GDN_IN)])
        torch.ops.strix.npu_chain_epilogue_fused(
            c_ptrs, c_lens, pitches, shifts, a_scales, b_scales, [out_buf],
            [0, rows, n_out, 0, 0, 0, 2], 0.0
        )
        for c in (0, 1):
            rt.retire(seqs[c], c)
            retired.add(c)
        # Stage 2: chunk 2 only (accumulate=1).
        rt.wait(seqs[2], 2)
        waited.add(2)
        cp2, cl2 = rt.c[2][npu.GDN_IN]
        torch.ops.strix.npu_chain_epilogue_fused(
            [cp2], [cl2], [info.pitch], [rt.shift_of(lid_base + 2, npu.GDN_IN)],
            [rt.a_scale[2]], [rt.b_scale[(lid_base + 2, npu.GDN_IN)]],
            [out_buf], [0, rows, n_out, 0, 1, 0, 1], 0.0
        )
        rt.retire(seqs[2], 2)
        retired.add(2)
    except BaseException:
        for c, seq in enumerate(seqs):
            if c not in waited:
                try:
                    rt.wait(seq, c)
                except Exception:  # noqa: BLE001
                    pass
            if c not in retired:
                try:
                    rt.retire(seq, c)
                except Exception:  # noqa: BLE001
                    pass
        raise


def _gemma_norm(
    ln,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    hadamard128: bool = False,
) -> torch.Tensor:
    out = torch.empty_like(x)
    torch.ops.strix.gemma_rmsnorm_bf16(
        out, x, ln.weight, float(ln.variance_epsilon), residual, residual_out, hadamard128
    )
    return out


def _fused_qk_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    head_dim: int,
    eps: float,
    scale_query_by: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = q.size(0)
    q_size = q.size(1)
    kv_size = k.size(1)
    q_out = torch.empty((rows, q_size), dtype=torch.bfloat16, device=q.device)
    k_out = torch.empty((rows, kv_size), dtype=torch.bfloat16, device=k.device)
    w_q = _get_qk_weight(head_dim, scale_query_by - 1.0, q.device)
    w_k = _get_qk_weight(head_dim, 0.0, k.device)
    torch.ops.strix.grouped_gemma_rmsnorm_bf16(
        q_out, q, w_q, eps, q_size // head_dim
    )
    torch.ops.strix.grouped_gemma_rmsnorm_bf16(
        k_out, k, w_k, eps, kv_size // head_dim
    )
    return q_out, k_out


def _run_oproj_npu(
    o_proj,
    op_entry: tuple[int, str, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    gated: torch.Tensor,
    prog: int,
    *,
    prerotated: bool = False,
) -> torch.Tensor:
    rt = _State.rt
    side = _State.side_stream
    rows = gated.size(0)
    if rt is None or side is None or rows < _OPROJ_MIN_TOKENS:
        out, _ = o_proj(gated)
        return out

    lid_base, kind, ow0, ow1, ow2 = op_entry
    n_npu = _State.n_oproj_cols
    had = _State.hadamard
    mod_h128 = bool(getattr(o_proj, "_strix_hadamard128", False))
    out = torch.empty((rows, _N_OPROJ_TOTAL), dtype=torch.bfloat16, device=gated.device)
    out_npu = out[:, :n_npu]
    out_gpu = out[:, n_npu:]

    if prerotated:
        g_npu = gated
        g_gpu = gated
        chunk_had = 0
    elif had == 1 and mod_h128:
        g_h = _hadamard128(gated)
        g_npu = g_h
        g_gpu = g_h
        chunk_had = 0
    else:
        g_npu = gated
        g_gpu = _hadamard128(gated) if mod_h128 else gated
        chunk_had = had

    cur = torch.cuda.current_stream()
    g_npu.record_stream(side)
    out.record_stream(side)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)
    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        seqs = _kick_oproj_2chunks(rt, lid_base, g_npu, prog, chunk_had=chunk_had)

    if (
        (kind == "fq4" and rows >= 2048)
        or kind in ("lut16", "w5", "w8g32", "w8g128")
        or kind.startswith(("ct_w4g", "ct_w8g"))
    ):
        wg = _dequant_quant_rows(kind, ow0, ow1)
        torch.mm(g_gpu, wg.t(), out=out_gpu)
        del wg
    elif kind == "bf16":
        torch.mm(g_gpu, ow0.t(), out=out_gpu)
    else:
        og = torch.ops.strix.linear_fq4(g_gpu, ow0, ow1, ow2, None, 20)
        out_gpu.copy_(og)

    with torch.cuda.stream(side):
        _finish_nchunks(rt, lid_base, seqs, out_npu, rows, n_npu, prog, accumulate=False)
        ev_done.record(side)
    cur.wait_event(ev_done)
    return out


def _run_attn_npu(
    attn,
    layer_idx: int,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    prog: int,
    *,
    h_prerotated: bool = False,
) -> torch.Tensor:
    rt = _State.rt
    side = _State.side_stream
    og_entry = _State.out_gate_info.get(layer_idx)
    if rt is None or side is None or og_entry is None:
        return attn(positions=positions, hidden_states=hidden_states)

    lid_base, og_kind, og_cols, og_w0, og_w1, og_w2 = og_entry
    rows = hidden_states.size(0)
    gate = torch.empty((rows, _N_OUT_GATE), dtype=torch.bfloat16, device=hidden_states.device)
    had = _State.hadamard
    og_h128 = bool(getattr(attn.output_gate_proj, "_strix_hadamard128", False))
    qkv_h128 = bool(getattr(attn.qkv_proj, "_strix_hadamard128", False))
    qkv_entry = _State.qkv_info.get(layer_idx)

    # Share a single hadamard128(hidden_states) across BOTH output_gate (NPU)
    # and qkv_proj (GPU) — or reuse the fused norm+H128 output directly!
    if h_prerotated and qkv_entry is not None:
        h_shared = hidden_states
        h_npu = hidden_states
        chunk_had = 0
    elif had == 1 and og_h128 and qkv_h128 and qkv_entry is not None:
        h_shared = _hadamard128(hidden_states)
        h_npu = h_shared
        chunk_had = 0
    elif had == 1 and og_h128:
        h_npu = _hadamard128(hidden_states)
        h_shared = None
        chunk_had = 0
    else:
        h_npu = hidden_states
        h_shared = None
        chunk_had = had

    cur = torch.cuda.current_stream()
    h_npu.record_stream(side)
    gate.record_stream(side)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)

    qkv_npu_entry = _State.qkv_npu_info.get(layer_idx)
    use_qkv_npu = (
        qkv_npu_entry is not None
        and rows >= _QKV_MIN_TOKENS
        and (h_shared is not None or not qkv_h128)
    )
    if use_qkv_npu:
        qlid_base, qkind, qw0, qw1, qw2 = qkv_npu_entry
        n_qkv_npu = _State.n_qkv_cols
        qkv = torch.empty((rows, _N_QKV_TOTAL), dtype=torch.bfloat16, device=hidden_states.device)
        qkv.record_stream(side)
        ev_qkv_done = torch.cuda.Event()
        with torch.cuda.stream(side):
            side.wait_event(ev_start)
            qseqs = _kick_x_3chunks(rt, qlid_base, h_npu, prog, chunk_had=chunk_had)

        # GPU computes qkv[:, n_qkv_npu:] in parallel with NPU computing qkv[:, :n_qkv_npu].
        q_in = h_shared if h_shared is not None else hidden_states
        q_out_gpu = qkv[:, n_qkv_npu:]
        if (
            (qkind == "fq4" and rows >= 2048)
            or qkind in ("lut16", "w5", "w8g32", "w8g128")
            or qkind.startswith(("ct_w4g", "ct_w8g"))
        ):
            w_bf16 = _dequant_quant_rows(qkind, qw0, qw1)
            torch.mm(q_in, w_bf16.t(), out=q_out_gpu)
            del w_bf16
        elif qkind == "bf16":
            torch.mm(q_in, qw0.t(), out=q_out_gpu)
        else:
            qg = torch.ops.strix.linear_fq4(q_in, qw0, qw1, qw2, None, 20)
            q_out_gpu.copy_(qg)

        # Immediately retire qkv on side_stream and pipeline output_gate_proj
        # behind QK-norm + RoPE + attention without waiting for cur.
        with torch.cuda.stream(side):
            _finish_3chunks(rt, qlid_base, qseqs, qkv[:, :n_qkv_npu], rows, n_qkv_npu, prog)
            ev_qkv_done.record(side)
            seqs = _kick_x_3chunks(rt, lid_base, h_npu, prog, chunk_had=chunk_had)
        cur.wait_event(ev_qkv_done)
    else:
        with torch.cuda.stream(side):
            side.wait_event(ev_start)
            seqs = _kick_x_3chunks(rt, lid_base, h_npu, prog, chunk_had=chunk_had)

        # GPU runs qkv_proj, fused HIP QK-norm, RoPE, and attention while NPU computes output_gate_proj.
        if h_shared is not None and qkv_entry is not None:
            qkind, qw, qs = qkv_entry
            w_bf16 = _dequant_quant_rows(qkind, qw, qs)
            qkv = torch.mm(h_shared, w_bf16.t())
            del w_bf16
        else:
            qkv, _ = attn.qkv_proj(hidden_states)
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q, k = _fused_qk_norm(
        q, k, attn.head_dim, float(attn.qk_norm.variance_epsilon), float(attn.scale_query_by)
    )
    if attn.rotary_emb is not None:
        q, k = attn.rotary_emb(positions, q, k)
    attn_output = attn.attn(q, k, v)

    # Compute trailing output_gate columns on GPU (if split to 3 NPU panels)
    # before waiting on NPU output_gate.
    if og_cols < _N_OUT_GATE and og_w0 is not None:
        og_in = h_npu if (had == 1 and og_h128) else (
            _hadamard128(hidden_states) if og_h128 else hidden_states
        )
        og_tail = gate[:, og_cols:]
        if (
            (og_kind == "fq4" and rows >= 2048)
            or og_kind in ("lut16", "w5", "w8g32", "w8g128")
            or og_kind.startswith(("ct_w4g", "ct_w8g"))
        ):
            w_bf16 = _dequant_quant_rows(og_kind, og_w0, og_w1)
            torch.mm(og_in, w_bf16.t(), out=og_tail)
            del w_bf16
        elif og_kind == "bf16":
            torch.mm(og_in, og_w0.t(), out=og_tail)
        else:
            ogg = torch.ops.strix.linear_fq4(og_in, og_w0, og_w1, og_w2, None, 20)
            og_tail.copy_(ogg)

    with torch.cuda.stream(side):
        _finish_3chunks(rt, lid_base, seqs, gate[:, :og_cols], rows, og_cols, prog)
        ev_done.record(side)
    cur.wait_event(ev_done)

    op_entry = _State.oproj_info.get(layer_idx)
    use_op = op_entry is not None and rows >= _OPROJ_MIN_TOKENS
    fuse_op_h128 = (
        use_op
        and had == 1
        and bool(getattr(attn.o_proj, "_strix_hadamard128", False))
    )
    gated = torch.empty_like(attn_output)
    torch.ops.strix.fused_sigmoid_gate_mul_bf16(
        gated, attn_output.contiguous(), gate, fuse_op_h128
    )
    if use_op:
        return _run_oproj_npu(
            attn.o_proj, op_entry, gated, prog, prerotated=fuse_op_h128
        )
    output, _ = attn.o_proj(gated)
    return output


def _run_down_npu(
    down_proj,
    down_entry: tuple[int, str, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    act: torch.Tensor,
    prog: int,
    *,
    act_prerotated: bool = False,
) -> torch.Tensor:
    rt = _State.rt
    side = _State.side_stream
    rows = act.size(0)
    if rt is None or side is None or rows < _DOWN_MIN_TOKENS:
        out, _ = down_proj(act)
        return out

    lid_base, kind, dw0, dw1, dw2 = down_entry
    n_npu = _State.n_down_cols
    had = _State.hadamard
    mod_h128 = bool(getattr(down_proj, "_strix_hadamard128", False))
    out = torch.empty((rows, _N_DOWN_TOTAL), dtype=torch.bfloat16, device=act.device)
    out_npu = out[:, :n_npu]
    out_gpu = out[:, n_npu:]

    # When fused into silu_and_mul, act is already H128-rotated for both GPU+NPU.
    if act_prerotated:
        act_npu = act
        act_gpu_shared = act
        chunk_had = 0
    elif had == 1 and mod_h128:
        act_h = _hadamard128(act)
        act_npu = act_h
        act_gpu_shared = act_h
        chunk_had = 0
    else:
        act_npu = act
        act_gpu_shared = None
        chunk_had = had

    cur = torch.cuda.current_stream()
    act_npu.record_stream(side)
    out.record_stream(side)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)
    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        seqs0 = _kick_down_wave(rt, lid_base, act_npu, 0, prog, chunk_had=chunk_had)

    # Interleave the GPU half as 3 K=6656 chunks (mm + 2 addmm) so hipBLASLt
    # yields between chunks instead of blocking side's pack/epilogue kernels.
    if (
        (kind == "fq4" and rows >= 2048)
        or kind in ("lut16", "w5", "w8g32", "w8g128")
        or kind.startswith(("ct_w4g", "ct_w8g"))
    ):
        if act_gpu_shared is not None:
            act_gpu = act_gpu_shared
        elif mod_h128:
            act_gpu = _hadamard128(act)
        else:
            act_gpu = act
        wg = _dequant_quant_rows(kind, dw0, dw1)
        torch.mm(act_gpu[:, 0:6656], wg[:, 0:6656].t(), out=out_gpu)
        with torch.cuda.stream(side):
            _finish_3chunks(rt, lid_base, seqs0, out_npu, rows, n_npu, prog, accumulate=False)
            seqs1 = _kick_down_wave(rt, lid_base + 3, act_npu, 1, prog, chunk_had=chunk_had)
        torch.addmm(out_gpu, act_gpu[:, 6656:13312], wg[:, 6656:13312].t(), out=out_gpu)
        with torch.cuda.stream(side):
            _finish_3chunks(rt, lid_base + 3, seqs1, out_npu, rows, n_npu, prog, accumulate=True)
            seqs2 = _kick_down_wave(rt, lid_base + 6, act_npu, 2, prog, chunk_had=chunk_had)
        torch.addmm(out_gpu, act_gpu[:, 13312:19968], wg[:, 13312:19968].t(), out=out_gpu)
        del wg
        with torch.cuda.stream(side):
            _finish_3chunks(rt, lid_base + 6, seqs2, out_npu, rows, n_npu, prog, accumulate=True)
            ev_done.record(side)
    elif kind == "bf16":
        torch.mm(act[:, 0:6656], dw0[:, 0:6656].t(), out=out_gpu)
        with torch.cuda.stream(side):
            _finish_3chunks(rt, lid_base, seqs0, out_npu, rows, n_npu, prog, accumulate=False)
            seqs1 = _kick_down_wave(rt, lid_base + 3, act_npu, 1, prog, chunk_had=chunk_had)
        torch.addmm(out_gpu, act[:, 6656:13312], dw0[:, 6656:13312].t(), out=out_gpu)
        with torch.cuda.stream(side):
            _finish_3chunks(rt, lid_base + 3, seqs1, out_npu, rows, n_npu, prog, accumulate=True)
            seqs2 = _kick_down_wave(rt, lid_base + 6, act_npu, 2, prog, chunk_had=chunk_had)
        torch.addmm(out_gpu, act[:, 13312:19968], dw0[:, 13312:19968].t(), out=out_gpu)
        with torch.cuda.stream(side):
            _finish_3chunks(rt, lid_base + 6, seqs2, out_npu, rows, n_npu, prog, accumulate=True)
            ev_done.record(side)
    else:
        og = torch.ops.strix.linear_fq4(act, dw0, dw1, dw2, None, 20)
        out_gpu.copy_(og)
        with torch.cuda.stream(side):
            _finish_3chunks(rt, lid_base, seqs0, out_npu, rows, n_npu, prog, accumulate=False)
            seqs1 = _kick_down_wave(rt, lid_base + 3, act_npu, 1, prog, chunk_had=chunk_had)
            _finish_3chunks(rt, lid_base + 3, seqs1, out_npu, rows, n_npu, prog, accumulate=True)
            seqs2 = _kick_down_wave(rt, lid_base + 6, act_npu, 2, prog, chunk_had=chunk_had)
            _finish_3chunks(rt, lid_base + 6, seqs2, out_npu, rows, n_npu, prog, accumulate=True)
            ev_done.record(side)

    cur.wait_event(ev_done)
    return out


def _run_mlp_npu(
    mlp,
    layer_idx: int,
    x: torch.Tensor,
    prog: int,
    *,
    x_prerotated: bool = False,
) -> torch.Tensor:
    rt = _State.rt
    side = _State.side_stream
    rows = x.size(0)
    gu_entry = _State.gate_up_info.get(layer_idx)
    if rt is None or side is None or gu_entry is None or rows < _GATEUP_MIN_TOKENS:
        return mlp(x)

    lid_base, kind, w0, w1, w2 = gu_entry
    n_npu = _State.n_npu_cols
    had = _State.hadamard
    mod_h128 = bool(getattr(mlp.gate_up_proj, "_strix_hadamard128", False))
    gate_up = torch.empty((rows, _N_GATE_UP_TOTAL), dtype=torch.bfloat16, device=x.device)
    if x_prerotated:
        x_npu = x
        x_gpu = x
        chunk_had = 0
    elif had == 1 and mod_h128:
        x_h = _hadamard128(x)
        x_npu = x_h
        x_gpu = x_h
        chunk_had = 0
    else:
        x_npu = x
        x_gpu = _hadamard128(x) if mod_h128 else x
        chunk_had = had

    cur = torch.cuda.current_stream()
    x_npu.record_stream(side)
    gate_up.record_stream(side)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)
    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        seqs = _kick_x_3chunks(rt, lid_base, x_npu, prog, chunk_had=chunk_had)

    # GPU computes columns [n_npu, 39936) in parallel with NPU computing [0, n_npu).
    # Split K=6656 into chunks (default 3328 via mm + addmm) so hipBLASLt does
    # not monopolize WGPs and stall side_stream's 3-chunk pack/epilogue.
    out_gpu = gate_up[:, n_npu:]
    if kind == "fq4":
        if rows >= 2048:
            w_bf16 = torch.ops.strix.fq4_dequant(w0, w1)
            _chunked_mm_t(x_gpu, w_bf16, out_gpu)
            del w_bf16
        else:
            out_g = torch.ops.strix.linear_fq4(x_gpu, w0, w1, w2, None, 20)
            out_gpu.copy_(out_g)
    elif kind in ("lut16", "w5", "w8g32", "w8g128") or kind.startswith(("ct_w4g", "ct_w8g")):
        w_bf16 = _dequant_quant_rows(kind, w0, w1)
        _chunked_mm_t(x_gpu, w_bf16, out_gpu)
        del w_bf16
    else:
        _chunked_mm_t(x_gpu, w0, out_gpu)

    with torch.cuda.stream(side):
        _finish_3chunks_staged(rt, lid_base, seqs, gate_up[:, :n_npu], rows, n_npu, prog)
        ev_done.record(side)
    cur.wait_event(ev_done)

    # Sanity keepalive timestamp.
    _State.last_time = time.monotonic()
    down_entry = _State.down_info.get(layer_idx)
    use_down = down_entry is not None and rows >= _DOWN_MIN_TOKENS
    fuse_dn_h128 = (
        use_down
        and had == 1
        and bool(getattr(mlp.down_proj, "_strix_hadamard128", False))
    )
    act = torch.empty(
        (rows, _N_GATE_UP_TOTAL // 2), dtype=torch.bfloat16, device=x.device
    )
    torch.ops.strix.flint_silu_and_mul_bf16(act, gate_up, fuse_dn_h128)
    if use_down:
        return _run_down_npu(
            mlp.down_proj, down_entry, act, prog, act_prerotated=fuse_dn_h128
        )
    out, _ = mlp.down_proj(act)
    return out


def _materialize_npu_post_layer(
    layer,
    h_post: torch.Tensor,
    res_mid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project a complete NPU post-layer state at an active boundary.

    Inactive layers keep the original deferred ``(h_post, res_mid)`` pair.  For
    an active layer, materialize ``res_mid + h_post`` exactly once, project it,
    and clear the deferred residual so the next fused norm cannot add the old
    residual a second time.
    """

    if not _abliteration_runtime.has_bound_projection(layer):
        return h_post, res_mid
    full_post = res_mid + h_post
    return _abliteration_runtime.project_bound(full_post, layer), None


def _npu_pipeline_residual(
    hidden_states: torch.Tensor,
    prev_residual: torch.Tensor | None,
) -> torch.Tensor:
    """Return a tensor residual payload for a pipeline boundary.

    Clearing an active layer's deferred residual leaves no mid-layer residual
    to transport.  The pinned next-stage decoder consumes ``hidden_states`` as
    the full state and ignores its incoming residual argument, so an explicit
    zero tensor represents the cleared state without dropping the payload key.
    """

    if prev_residual is not None:
        return prev_residual
    return torch.zeros_like(hidden_states)


def _run_layer_npu(
    layer,
    layer_idx: int,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    prog: int,
    prev_residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = hidden_states.size(0)
    had = _State.hadamard
    fuse_attn_h128 = (
        had == 1
        and layer_idx in _State.out_gate_info
        and layer_idx in _State.qkv_info
        and bool(getattr(layer.self_attn.output_gate_proj, "_strix_hadamard128", False))
        and bool(getattr(layer.self_attn.qkv_proj, "_strix_hadamard128", False))
    )
    if prev_residual is not None:
        # Fuse previous layer's residual add into this layer's input_layernorm.
        res = torch.empty_like(hidden_states)
        h = _gemma_norm(
            layer.input_layernorm,
            hidden_states,
            prev_residual,
            res,
            hadamard128=fuse_attn_h128,
        )
    else:
        res = hidden_states
        h = _gemma_norm(
            layer.input_layernorm, hidden_states, hadamard128=fuse_attn_h128
        )
    h = _run_attn_npu(
        layer.self_attn, layer_idx, positions, h, prog, h_prerotated=fuse_attn_h128
    )
    h = _gemma_norm(layer.post_attention_layernorm, h)
    # Fuse residual add + pre_feedforward_layernorm (+ H128 when gate_up is rotated).
    fuse_mlp_h128 = (
        had == 1
        and rows >= _GATEUP_MIN_TOKENS
        and layer_idx in _State.gate_up_info
        and bool(getattr(layer.mlp.gate_up_proj, "_strix_hadamard128", False))
    )
    res_mid = torch.empty_like(h)
    h_mlp_in = _gemma_norm(
        layer.pre_feedforward_layernorm,
        h,
        res,
        res_mid,
        hadamard128=fuse_mlp_h128,
    )
    h_mlp = _run_mlp_npu(
        layer.mlp, layer_idx, h_mlp_in, prog, x_prerotated=fuse_mlp_h128
    )
    h_post = _gemma_norm(layer.post_feedforward_layernorm, h_mlp)
    return h_post, res_mid, res


def _npu_forward(
    inner,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor | None,
):
    rt = _State.rt
    if rt is None:
        return None
    n_rows = int(positions.shape[-1])
    prog = _pick_prog(n_rows)
    if prog is None:
        return None

    from vllm.distributed import get_pp_group
    from vllm.sequence import IntermediateTensors

    if get_pp_group().is_first_rank:
        hidden_states = (
            inputs_embeds
            if inputs_embeds is not None
            else inner.embed_input_ids(input_ids)
        )
    else:
        return None

    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.size(-1) != _K_FULL
    ):
        return None

    stats_path = _STATS
    t0 = 0.0
    if stats_path:
        rt.take_stats()
        t0 = time.perf_counter()

    aux_hidden_states: list[torch.Tensor] = []
    prev_residual: torch.Tensor | None = None
    for layer_idx, layer in enumerate(
        islice(inner.layers, inner.start_layer, inner.end_layer),
        start=inner.start_layer,
    ):
        h_post, res_mid, layer_input = _run_layer_npu(
            layer, layer_idx, positions, hidden_states, prog, prev_residual
        )
        # layer_input is the exact fused residual sum entering layer_idx.
        inner._maybe_add_hidden_state(
            aux_hidden_states, layer_idx, layer_input, None
        )
        hidden_states, prev_residual = _materialize_npu_post_layer(
            layer, h_post, res_mid
        )

    hidden_states = hidden_states + prev_residual if prev_residual is not None else hidden_states
    inner._maybe_add_hidden_state(
        aux_hidden_states, inner.end_layer, hidden_states, None
    )

    if not get_pp_group().is_last_rank:
        if stats_path:
            torch.cuda.current_stream().synchronize()
            _write_stats(
                rt, n_rows, prog, (time.perf_counter() - t0) * 1e3, stats_path
            )
        return IntermediateTensors(
            {
                "hidden_states": hidden_states,
                "residual": _npu_pipeline_residual(hidden_states, prev_residual),
            }
        )
    hidden_states = inner.norm(hidden_states)
    if stats_path:
        torch.cuda.current_stream().synchronize()
        _write_stats(
            rt, n_rows, prog, (time.perf_counter() - t0) * 1e3, stats_path
        )
    if len(aux_hidden_states) > 0:
        return hidden_states, aux_hidden_states
    return hidden_states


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
        n = int(positions.shape[-1])
        if (
            n >= _MIN_TOKENS
            and intermediate_tensors is None
            and not _State.failed
            and not torch.cuda.is_current_stream_capturing()
        ):
            from vllm.forward_context import (
                get_forward_context,
                is_forward_context_available,
            )

            inner = self.model
            if not _State.tried:
                _open(inner)
            # During startup profile_run (attn_metadata is None), let the original
            # forward compile MuseGlimmerModel under the KV reservation.
            profile = (
                is_forward_context_available()
                and get_forward_context().attn_metadata is None
            )
            if _State.rt is not None and not _State.failed and not profile:
                out = _npu_forward(inner, input_ids, positions, inputs_embeds)
                if out is not None:
                    return out
        return orig_forward(
            self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )

    causal_forward._strix_muse_npu = True  # type: ignore[attr-defined]
    return causal_forward


def register() -> None:
    if not enabled():
        return
    mg = None
    for _mod in (
        "vllm.models.muse_glimmer.common.model",
        "vllm.models.muse_glimmer",
        "vllm.model_executor.models.muse_glimmer",
    ):
        try:
            mg = __import__(_mod, fromlist=["MuseGlimmerForCausalLM"])
            if hasattr(mg, "MuseGlimmerForCausalLM"):
                break
        except ImportError:
            continue
    if mg is None:
        return
    cls = getattr(mg, "MuseGlimmerForCausalLM", None)
    if cls is None or getattr(cls.forward, "_strix_muse_npu", False):
        return
    targets()  # validate STRIX_NPU_MUSE at startup
    hadamard_mode()  # validate STRIX_NPU_MUSE_HADAMARD at startup
    cls.forward = _make_causal_forward(cls.forward)
    _logger().info(
        "libstrix: npu prefill patch installed for MuseGlimmer (%s)",
        "STRIX_ENABLE=npu" if npu.forced() else f"{npu.DEVICE} found",
    )
