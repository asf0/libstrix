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
_PAD_K = _K_CHUNK * _N_CHUNKS - _K_FULL  # 256
_N_GATE_UP_TOTAL = 39936
_N_GATE_UP_NPU = int(os.environ.get("STRIX_NPU_GATEUP_COLS") or "16800")
_N_OUT_GATE = 4096
_N_DOWN_TOTAL = 6656
_K_DOWN_FULL = 19968
_N_DOWN_CHUNKS = 9
_PAD_DOWN_K = _K_CHUNK * _N_DOWN_CHUNKS - _K_DOWN_FULL  # 768
_N_DOWN_NPU = int(os.environ.get("STRIX_NPU_DOWN_COLS") or "2400")
_BANKS = 3

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "1024")
_GATEUP_MIN_TOKENS = int(os.environ.get("STRIX_NPU_GATEUP_MIN_TOKENS") or "1536")
_DOWN_MIN_TOKENS = int(os.environ.get("STRIX_NPU_DOWN_MIN_TOKENS") or "1536")
_SIZES = npu.sizes("1024,2048,4096,8192")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")
_DEFAULT_TARGETS = "gate_up,out_gate"
_VALID_TARGETS = frozenset(("gate_up", "out_gate", "down"))

_GATEUP_ID = 0       # lid = _GATEUP_ID + layer * 3 + chunk
_OUTGATE_ID = 1000   # lid = _OUTGATE_ID + layer * 3 + chunk
_DOWN_ID = 2000      # lid = _DOWN_ID + layer * 9 + chunk


def targets(raw: str | None = None) -> frozenset[str]:
    use = raw if raw is not None else os.environ.get("STRIX_NPU_MUSE", "")
    if not use.strip():
        use = _DEFAULT_TARGETS
    names = {p.strip() for p in use.split(",") if p.strip()}
    bad = sorted(names - _VALID_TARGETS)
    if bad:
        raise ValueError(f"STRIX_NPU_MUSE: unknown {bad}; use gate_up, out_gate, down")
    return frozenset(names)


def enabled() -> bool:
    return not disabled("npu") and (npu.forced() or npu.unavailable() is None)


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
        n, k = int(w.shape[0]), int(w.shape[1])
        return (
            (w.to(torch.bfloat16).view(n, k // g, g) - 128.0)
            * s.to(torch.bfloat16).view(n, k // g, 1)
        ).reshape(n, k)
    raise ValueError(f"unsupported MuseGlimmer NPU linear kind {kind!r}")


def _extract_bf16_rows(mod, kind: str, n_rows: int) -> torch.Tensor:
    if kind == "fq4":
        return _dequant_quant_rows("fq4", mod.weight_packed[:n_rows], mod._strix_so_row[:n_rows])
    if kind in ("lut16", "w5", "w8g32", "w8g128"):
        return _dequant_quant_rows(kind, mod.weight[:n_rows], mod.weight_scale[:n_rows])
    return mod.weight[:n_rows]


class _State:
    rt: npu.NpuRuntime | None = None
    failed: bool = False
    tried: bool = False
    sizes: tuple[int, ...] = ()
    gate_up_info: ClassVar[dict[int, tuple[int, str, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]]] = {}
    out_gate_info: ClassVar[dict[int, tuple[int, str]]] = {}
    down_info: ClassVar[dict[int, tuple[int, str, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]] = {}
    side_stream: torch.cuda.Stream | None = None
    fused_ok: bool = False
    last_time: float = 0.0
    n_npu_cols: int = _N_GATE_UP_NPU
    n_down_cols: int = _N_DOWN_NPU
    # Reusable per-call scratch for padded tail chunks.
    pad_bufs: ClassVar[dict[tuple[int, torch.device, str], torch.Tensor]] = {}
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
    if _N_GATE_UP_NPU <= 0 or _N_GATE_UP_NPU > 16800 or _N_GATE_UP_NPU % 1200 != 0:
        _State.failed = True
        log.warning("libstrix: npu prefill off (MuseGlimmer): invalid STRIX_NPU_GATEUP_COLS=%d", _N_GATE_UP_NPU)
        return
    if _N_DOWN_NPU <= 0 or _N_DOWN_NPU > 16800 or _N_DOWN_NPU % 1200 != 0:
        _State.failed = True
        log.warning("libstrix: npu prefill off (MuseGlimmer): invalid STRIX_NPU_DOWN_COLS=%d", _N_DOWN_NPU)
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
    og_plan: list[tuple[int, object, str]] = []
    dn_plan: list[tuple[int, object, str]] = []
    for idx, layer in enumerate(layers_list, start=model.start_layer):
        if "gate_up" in want:
            gu_mod = getattr(layer.mlp, "gate_up_proj", None)
            gk = _linear_kind(gu_mod, _N_GATE_UP_TOTAL, _K_FULL)
            if gk is not None:
                gu_plan.append((idx, gu_mod, gk))
        if "out_gate" in want:
            og_mod = getattr(layer.self_attn, "output_gate_proj", None)
            ok = _linear_kind(og_mod, _N_OUT_GATE, _K_FULL)
            if ok is not None:
                og_plan.append((idx, og_mod, ok))
        dn_mod = getattr(layer.mlp, "down_proj", None)
        dk = _linear_kind(dn_mod, _N_DOWN_TOTAL, _K_DOWN_FULL)
        # Auto-enable down_proj on quantized checkpoints (fq4 / GSQ overlays,
        # plenty of KV headroom); keep opt-in on BF16.
        if dk is not None and ("down" in want or (not explicit_targets and dk != "bf16")):
            dn_plan.append((idx, dn_mod, dk))

    if not gu_plan and not og_plan and not dn_plan:
        _State.failed = True
        log.info("libstrix: npu prefill off (MuseGlimmer): no eligible BF16/fq4/overlay layers")
        return

    sizes = tuple(sorted(set(_SIZES)))
    if not sizes:
        _State.failed = True
        return
    pci = npu.pci()
    rt = None
    try:
        def _stream_layers():
            for idx, mod, kind in gu_plan:
                w = _extract_bf16_rows(mod, kind, _N_GATE_UP_NPU)
                w_pad = F.pad(w, (0, _PAD_K)).contiguous()
                del w
                for c in range(_N_CHUNKS):
                    yield (_GATEUP_ID + idx * _N_CHUNKS + c, npu.GDN_IN,
                           w_pad[:, c * _K_CHUNK : (c + 1) * _K_CHUNK].contiguous())
                del w_pad
            for idx, mod, kind in og_plan:
                w = _extract_bf16_rows(mod, kind, _N_OUT_GATE)
                w_pad = F.pad(w, (0, _PAD_K)).contiguous()
                del w
                for c in range(_N_CHUNKS):
                    yield (_OUTGATE_ID + idx * _N_CHUNKS + c, npu.GDN_IN,
                           w_pad[:, c * _K_CHUNK : (c + 1) * _K_CHUNK].contiguous())
                del w_pad
            for idx, mod, kind in dn_plan:
                w = _extract_bf16_rows(mod, kind, _N_DOWN_NPU)
                w_pad = F.pad(w, (0, _PAD_DOWN_K)).contiguous()
                del w
                for c in range(_N_DOWN_CHUNKS):
                    yield (_DOWN_ID + idx * _N_DOWN_CHUNKS + c, npu.GDN_IN,
                           w_pad[:, c * _K_CHUNK : (c + 1) * _K_CHUNK].contiguous())
                del w_pad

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
            sample_lid = _GATEUP_ID + gu_plan[0][0] * _N_CHUNKS
        elif og_plan:
            sample_lid = _OUTGATE_ID + og_plan[0][0] * _N_CHUNKS
        else:
            sample_lid = _DOWN_ID + dn_plan[0][0] * _N_DOWN_CHUNKS
        xz = torch.zeros((max(sizes), _K_CHUNK), dtype=torch.bfloat16, device="cuda")
        for r in sizes:
            seq = rt.kick(sample_lid, npu.GDN_IN, xz[:r], bank=0, rows=r)
            rt.wait(seq, 0)
            rt.retire(seq, 0)
        del xz

        pinned = int(rt.pinned_bytes)
        npu.reserve_for_kv_sizing(pinned)

        # Pre-slice GPU halves of gate_up_proj and down_proj once (zero copy for BF16/fq4/overlay).
        _State.gate_up_info.clear()
        for idx, mod, kind in gu_plan:
            if kind == "fq4":
                wp_gpu = mod.weight_packed[_N_GATE_UP_NPU:]
                sor_gpu = mod._strix_so_row[_N_GATE_UP_NPU:]
                soc_gpu = mod._strix_so_col[:, _N_GATE_UP_NPU:].contiguous()
                _State.gate_up_info[idx] = (
                    _GATEUP_ID + idx * _N_CHUNKS, kind, wp_gpu, sor_gpu, soc_gpu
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
        for idx, _mod, kind in og_plan:
            _State.out_gate_info[idx] = (_OUTGATE_ID + idx * _N_CHUNKS, kind)

        _State.down_info.clear()
        for idx, mod, kind in dn_plan:
            if kind == "fq4":
                wp_gpu = mod.weight_packed[_N_DOWN_NPU:]
                sor_gpu = mod._strix_so_row[_N_DOWN_NPU:]
                soc_gpu = mod._strix_so_col[:, _N_DOWN_NPU:].contiguous()
                _State.down_info[idx] = (
                    _DOWN_ID + idx * _N_DOWN_CHUNKS, kind, wp_gpu, sor_gpu, soc_gpu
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
        _State.side_stream = torch.cuda.Stream()
        _State.last_time = time.monotonic()
        _State.n_npu_cols = _N_GATE_UP_NPU
        _State.n_down_cols = _N_DOWN_NPU
        _State.fused_ok = (
            npu.fused_epilogue()
            and hasattr(strix._C, "npu_epilogue_fused_ok")
            and bool(strix._C.npu_epilogue_fused_ok("cuda"))
        )
        log.info(
            "libstrix: npu prefill on (MuseGlimmer, K=%d -> %dx%d): %d gate_up (%d cols), "
            "%d out_gate, %d down (%d cols, from %d tok) (sizes=%s, banks=%d, from %d tok, "
            "gate_up from %d tok, %.2f GiB pinned, shifts=%s, fused_epi=%s, open=%.2fs)",
            _K_FULL,
            _N_CHUNKS,
            _K_CHUNK,
            len(gu_plan),
            _N_GATE_UP_NPU,
            len(og_plan),
            len(dn_plan),
            _N_DOWN_NPU,
            _DOWN_MIN_TOKENS,
            ",".join(map(str, sizes)),
            _BANKS,
            _MIN_TOKENS,
            _GATEUP_MIN_TOKENS,
            pinned / 2**30,
            rt.shift,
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


def _split_x_chunks(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x.size(0)
    x0 = x[:, 0:_K_CHUNK].contiguous()
    x1 = x[:, _K_CHUNK : 2 * _K_CHUNK].contiguous()
    key = (rows, x.device, "h")
    x2 = _State.pad_bufs.get(key)
    if x2 is None or x2.shape != (rows, _K_CHUNK):
        if len(_State.pad_bufs) >= 16:
            _State.pad_bufs.clear()
        x2 = torch.zeros((rows, _K_CHUNK), dtype=torch.bfloat16, device=x.device)
        _State.pad_bufs[key] = x2
    x2[:, : _K_FULL - 2 * _K_CHUNK].copy_(x[:, 2 * _K_CHUNK : _K_FULL])
    return x0, x1, x2


def _split_down_wave(act: torch.Tensor, wave: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c0 = wave * 3
    if wave < 2:
        return (
            act[:, c0 * _K_CHUNK : (c0 + 1) * _K_CHUNK].contiguous(),
            act[:, (c0 + 1) * _K_CHUNK : (c0 + 2) * _K_CHUNK].contiguous(),
            act[:, (c0 + 2) * _K_CHUNK : (c0 + 3) * _K_CHUNK].contiguous(),
        )
    rows = act.size(0)
    x6 = act[:, 6 * _K_CHUNK : 7 * _K_CHUNK].contiguous()
    x7 = act[:, 7 * _K_CHUNK : 8 * _K_CHUNK].contiguous()
    key = (rows, act.device, "d")
    x8 = _State.pad_bufs.get(key)
    if x8 is None or x8.shape != (rows, _K_CHUNK):
        if len(_State.pad_bufs) >= 16:
            _State.pad_bufs.clear()
        x8 = torch.zeros((rows, _K_CHUNK), dtype=torch.bfloat16, device=act.device)
        _State.pad_bufs[key] = x8
    x8[:, : _K_DOWN_FULL - 8 * _K_CHUNK].copy_(act[:, 8 * _K_CHUNK : _K_DOWN_FULL])
    return x6, x7, x8


def _kick_3chunks(rt: npu.NpuRuntime, lid_base: int, xs: tuple[torch.Tensor, torch.Tensor, torch.Tensor], prog: int) -> list[int]:
    return [rt.kick(lid_base + c, npu.GDN_IN, xs[c], bank=c, rows=prog) for c in range(_N_CHUNKS)]


def _finish_3chunks(
    rt: npu.NpuRuntime,
    lid_base: int,
    seqs: list[int],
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
        for c, seq in enumerate(seqs):
            rt.wait(seq, c)
            waited.add(c)
            cp, cl = rt.c[c][npu.GDN_IN]
            c_ptrs.append(cp)
            c_lens.append(cl)
            pitches.append(info.pitch)
            shifts.append(info.shift)
            a_scales.append(rt.a_scale[c])
            b_scales.append(rt.b_scale[(lid_base + c, npu.GDN_IN)])
        if _State.fused_ok:
            tiles = [0, rows, n_out, 0, 1 if accumulate else 0, 0, _N_CHUNKS]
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


def _gemma_norm(
    ln,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.empty_like(x)
    torch.ops.strix.gemma_rmsnorm_bf16(
        out, x, ln.weight, float(ln.variance_epsilon), residual, residual_out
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


def _run_attn_npu(attn, layer_idx: int, positions: torch.Tensor, hidden_states: torch.Tensor, prog: int) -> torch.Tensor:
    rt = _State.rt
    side = _State.side_stream
    og_entry = _State.out_gate_info.get(layer_idx)
    if rt is None or side is None or og_entry is None:
        return attn(positions=positions, hidden_states=hidden_states)

    lid_base, _kind = og_entry
    rows = hidden_states.size(0)
    gate = torch.empty((rows, _N_OUT_GATE), dtype=torch.bfloat16, device=hidden_states.device)
    xs = _split_x_chunks(hidden_states)

    cur = torch.cuda.current_stream()
    for t in xs:
        t.record_stream(side)
    gate.record_stream(side)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)
    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        seqs = _kick_3chunks(rt, lid_base, xs, prog)

    # GPU runs qkv_proj, fused HIP QK-norm, RoPE, and attention while NPU computes output_gate_proj.
    qkv, _ = attn.qkv_proj(hidden_states)
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q, k = _fused_qk_norm(
        q, k, attn.head_dim, float(attn.qk_norm.variance_epsilon), float(attn.scale_query_by)
    )
    if attn.rotary_emb is not None:
        q, k = attn.rotary_emb(positions, q, k)
    attn_output = attn.attn(q, k, v)

    with torch.cuda.stream(side):
        _finish_3chunks(rt, lid_base, seqs, gate, rows, _N_OUT_GATE, prog)
        ev_done.record(side)
    cur.wait_event(ev_done)

    gated = torch.empty_like(attn_output)
    torch.ops.strix.fused_sigmoid_gate_mul_bf16(
        gated, attn_output.contiguous(), gate
    )
    output, _ = attn.o_proj(gated)
    return output


def _run_down_npu(
    down_proj,
    down_entry: tuple[int, str, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    act: torch.Tensor,
    prog: int,
) -> torch.Tensor:
    rt = _State.rt
    side = _State.side_stream
    rows = act.size(0)
    if rt is None or side is None or rows < _DOWN_MIN_TOKENS:
        out, _ = down_proj(act)
        return out

    lid_base, kind, dw0, dw1, dw2 = down_entry
    n_npu = _State.n_down_cols
    out = torch.empty((rows, _N_DOWN_TOTAL), dtype=torch.bfloat16, device=act.device)
    out_npu = out[:, :n_npu]
    out_gpu = out[:, n_npu:]

    cur = torch.cuda.current_stream()
    act.record_stream(side)
    out.record_stream(side)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)
    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        xs0 = _split_down_wave(act, 0)
        seqs0 = _kick_3chunks(rt, lid_base, xs0, prog)

    # Interleave the GPU half as 3 K=6656 chunks (mm + 2 addmm) so hipBLASLt
    # yields between chunks instead of blocking side's pack/epilogue kernels.
    if (kind == "fq4" and rows >= 2048) or kind in ("lut16", "w5", "w8g32", "w8g128"):
        wg = _dequant_quant_rows(kind, dw0, dw1)
        torch.mm(act[:, 0:6656], wg[:, 0:6656].t(), out=out_gpu)
        with torch.cuda.stream(side):
            xs1 = _split_down_wave(act, 1)
            _finish_3chunks(rt, lid_base, seqs0, out_npu, rows, n_npu, prog, accumulate=False)
            seqs1 = _kick_3chunks(rt, lid_base + 3, xs1, prog)
        torch.addmm(out_gpu, act[:, 6656:13312], wg[:, 6656:13312].t(), out=out_gpu)
        with torch.cuda.stream(side):
            xs2 = _split_down_wave(act, 2)
            _finish_3chunks(rt, lid_base + 3, seqs1, out_npu, rows, n_npu, prog, accumulate=True)
            seqs2 = _kick_3chunks(rt, lid_base + 6, xs2, prog)
        torch.addmm(out_gpu, act[:, 13312:19968], wg[:, 13312:19968].t(), out=out_gpu)
        del wg
        with torch.cuda.stream(side):
            _finish_3chunks(rt, lid_base + 6, seqs2, out_npu, rows, n_npu, prog, accumulate=True)
            ev_done.record(side)
    elif kind == "bf16":
        torch.mm(act[:, 0:6656], dw0[:, 0:6656].t(), out=out_gpu)
        with torch.cuda.stream(side):
            xs1 = _split_down_wave(act, 1)
            _finish_3chunks(rt, lid_base, seqs0, out_npu, rows, n_npu, prog, accumulate=False)
            seqs1 = _kick_3chunks(rt, lid_base + 3, xs1, prog)
        torch.addmm(out_gpu, act[:, 6656:13312], dw0[:, 6656:13312].t(), out=out_gpu)
        with torch.cuda.stream(side):
            xs2 = _split_down_wave(act, 2)
            _finish_3chunks(rt, lid_base + 3, seqs1, out_npu, rows, n_npu, prog, accumulate=True)
            seqs2 = _kick_3chunks(rt, lid_base + 6, xs2, prog)
        torch.addmm(out_gpu, act[:, 13312:19968], dw0[:, 13312:19968].t(), out=out_gpu)
        with torch.cuda.stream(side):
            _finish_3chunks(rt, lid_base + 6, seqs2, out_npu, rows, n_npu, prog, accumulate=True)
            ev_done.record(side)
    else:
        og = torch.ops.strix.linear_fq4(act, dw0, dw1, dw2, None, 20)
        out_gpu.copy_(og)
        with torch.cuda.stream(side):
            xs1 = _split_down_wave(act, 1)
            _finish_3chunks(rt, lid_base, seqs0, out_npu, rows, n_npu, prog, accumulate=False)
            seqs1 = _kick_3chunks(rt, lid_base + 3, xs1, prog)
            xs2 = _split_down_wave(act, 2)
            _finish_3chunks(rt, lid_base + 3, seqs1, out_npu, rows, n_npu, prog, accumulate=True)
            seqs2 = _kick_3chunks(rt, lid_base + 6, xs2, prog)
            _finish_3chunks(rt, lid_base + 6, seqs2, out_npu, rows, n_npu, prog, accumulate=True)
            ev_done.record(side)

    cur.wait_event(ev_done)
    return out


def _run_mlp_npu(mlp, layer_idx: int, x: torch.Tensor, prog: int) -> torch.Tensor:
    rt = _State.rt
    side = _State.side_stream
    rows = x.size(0)
    gu_entry = _State.gate_up_info.get(layer_idx)
    if rt is None or side is None or gu_entry is None or rows < _GATEUP_MIN_TOKENS:
        return mlp(x)

    lid_base, kind, w0, w1, w2 = gu_entry
    n_npu = _State.n_npu_cols
    gate_up = torch.empty((rows, _N_GATE_UP_TOTAL), dtype=torch.bfloat16, device=x.device)
    xs = _split_x_chunks(x)

    cur = torch.cuda.current_stream()
    for t in xs:
        t.record_stream(side)
    gate_up.record_stream(side)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()
    ev_start.record(cur)
    with torch.cuda.stream(side):
        side.wait_event(ev_start)
        seqs = _kick_3chunks(rt, lid_base, xs, prog)

    # GPU computes columns [n_npu, 39936) in parallel with NPU computing [0, n_npu).
    if kind == "fq4":
        if rows >= 2048:
            w_bf16 = torch.ops.strix.fq4_dequant(w0, w1)
            torch.mm(x, w_bf16.t(), out=gate_up[:, n_npu:])
            del w_bf16
        else:
            out_g = torch.ops.strix.linear_fq4(x, w0, w1, w2, None, 20)
            gate_up[:, n_npu:].copy_(out_g)
    elif kind in ("lut16", "w5"):
        w_bf16 = _dequant_quant_rows(kind, w0, w1)
        torch.mm(x, w_bf16.t(), out=gate_up[:, n_npu:])
        del w_bf16
    elif kind in ("w8g32", "w8g128"):
        g = 128 if kind == "w8g128" else 32
        cu = int(torch.cuda.get_device_properties(x.device).multi_processor_count)
        out_g = torch.ops.strix.linear_w8a16(x, w0, w1, None, cu, g)
        gate_up[:, n_npu:].copy_(out_g)
    else:
        torch.mm(x, w0.t(), out=gate_up[:, n_npu:])

    with torch.cuda.stream(side):
        _finish_3chunks(rt, lid_base, seqs, gate_up[:, :n_npu], rows, n_npu, prog)
        ev_done.record(side)
    cur.wait_event(ev_done)

    # Sanity keepalive timestamp.
    _State.last_time = time.monotonic()
    act = torch.empty(
        (rows, _N_GATE_UP_TOTAL // 2), dtype=torch.bfloat16, device=x.device
    )
    torch.ops.strix.flint_silu_and_mul_bf16(act, gate_up)
    down_entry = _State.down_info.get(layer_idx)
    if down_entry is not None and rows >= _DOWN_MIN_TOKENS:
        return _run_down_npu(mlp.down_proj, down_entry, act, prog)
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
    if prev_residual is not None:
        # Fuse previous layer's residual add into this layer's input_layernorm.
        res = torch.empty_like(hidden_states)
        h = _gemma_norm(layer.input_layernorm, hidden_states, prev_residual, res)
    else:
        res = hidden_states
        h = _gemma_norm(layer.input_layernorm, hidden_states)
    h = _run_attn_npu(layer.self_attn, layer_idx, positions, h, prog)
    h = _gemma_norm(layer.post_attention_layernorm, h)
    # Fuse residual add + pre_feedforward_layernorm into one HIP kernel launch.
    res_mid = torch.empty_like(h)
    h_mlp_in = _gemma_norm(layer.pre_feedforward_layernorm, h, res, res_mid)
    h_mlp = _run_mlp_npu(layer.mlp, layer_idx, h_mlp_in, prog)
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
        return IntermediateTensors(
            {
                "hidden_states": hidden_states,
                "residual": _npu_pipeline_residual(hidden_states, prev_residual),
            }
        )
    hidden_states = inner.norm(hidden_states)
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
    try:
        from vllm.model_executor.models import muse_glimmer as mg
    except ImportError:
        return
    cls = getattr(mg, "MuseGlimmerForCausalLM", None)
    if cls is None or getattr(cls.forward, "_strix_muse_npu", False):
        return
    targets()  # validate STRIX_NPU_MUSE at startup
    cls.forward = _make_causal_forward(cls.forward)
    _logger().info(
        "libstrix: npu prefill patch installed for MuseGlimmer (%s)",
        "STRIX_ENABLE=npu" if npu.forced() else f"{npu.DEVICE} found",
    )
