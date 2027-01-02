# SPDX-License-Identifier: GPL-3.0-only
"""Nemotron-Labs-Cascade-3-30B-A3B (NemotronH) prefill on the XDNA2 NPU.

Auto-enabled where the NPU is usable (npu.unavailable() is None) and
`--gpu-memory-utilization` is at most STRIX_NPU_MAX_UTIL (0.82);
STRIX_ENABLE=npu forces it past both checks, STRIX_DISABLE=npu wins.
Prefill steps with rows >= STRIX_NPU_MIN_TOKENS (default 1,024) outside
CUDA-graph capture run eagerly through this module's layer loop so
`NemotronHModel`'s `@support_torch_compile` graph and decode CUDA graphs
stay untouched (0% decode overhead).

Cascade-3's hidden width K = 2,688 (21 * 128) is a native single-chunk width
of the embedded AIE2P chain-GEMM ELFs (512..3200 in steps of 128). Every
target shares ONE `GDN_IN` runtime (`pitch = 16,800`, `k = 2,688`, `banks = 3`)
and ONE program row count `prog` per step (zero hardware context switches):

  * `in_proj` (23 Mamba2 layers, `10,304 x 2,688`, 9 panels): row-split with
    the NPU computing the last `split_s` rows (all 10,304 columns) while the
    GPU computes the first `n - split_s` rows.
  * `shared` (23 MoE layers, `shared_experts.up_proj`, `3,712 x 2,688`, 4
    panels): kicked before GPU routed MoE (~26 ms/layer at 8k) so the NPU
    projection finishes completely hidden behind GPU routed experts.
  * `shared_down` (23 MoE layers, `shared_experts.down_proj`, `2,688 x 3,712`,
    3 panels, 2 chunks of `k = 2,688` with chunk 1 zero-padded by 1,664 cols):
    runs on `side_stream` immediately after `shared_up + relu2`, also hidden
    behind the 26 ms GPU routed MoE window.
  * `qkv` (6 attention layers, `4,608 x 2,688`, 4 panels): row-split on the
    same runtime.

STRIX_NPU_CASCADE selects targets (default `in_proj,shared,shared_down,qkv`).
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from typing import ClassVar

import strix
import torch
import torch.nn.functional as F

from strix_vllm import disabled, npu

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "1024")
_DEFAULT_SIZES = "512,768,1024,2048,4096"
_SIZES = npu.sizes(_DEFAULT_SIZES)
_BANKS = 3
_RATIO = float(os.environ.get("STRIX_NPU_SPLIT_RATIO") or "1.03")
_LAT = float(os.environ.get("STRIX_NPU_SPLIT_LAT") or "940.0")
_STATS = os.environ.get("STRIX_NPU_STATS") or ""
_DIAG_ON = int(os.environ.get("STRIX_NPU_DIAG") or "0") > 0
_WAKE_MS = float(os.environ.get("STRIX_NPU_WAKE_MS") or "140")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")
# 2 = fused 2-pass randomized Hadamard (rht2_bf16, default), 1 = 1-pass hadamard128, 0 = off.
_HADAMARD_MODE = int(os.environ.get("STRIX_NPU_HADAMARD") or "2")

_DEFAULT_TARGETS = "in_proj,shared,shared_down,qkv"
_VALID_TARGETS = frozenset(("in_proj", "shared", "shared_down", "qkv"))

# Disjoint layer-id spaces inside the single GDN_IN runtime (k = 2,688).
_IN_ID = 0           # lid = _IN_ID + idx
_SHARED_UP_ID = 1000 # lid = _SHARED_UP_ID + idx
_SHARED_DN_ID = 2000 # lid = _SHARED_DN_ID + idx * 2 + chunk (0 or 1)
_QKV_ID = 3000       # lid = _QKV_ID + idx

# K = 2,688 NPU busy-time model for adaptive split sizing (calibrated on
# gfx1151+XDNA2: 0.257 ms/panel @ 1024 rows, 0.660 ms/panel @ 4096 rows).
_BUSY_FIXED = 1.72
_BUSY_ROW = 1.836e-3
_PANELS = 14
_LAYER_MS_PER_ROW = 0.008


def targets(raw: str | None = None) -> frozenset[str]:
    """STRIX_NPU_CASCADE parsed (default `in_proj,shared,shared_down,qkv`)."""
    use = raw if raw is not None else os.environ.get("STRIX_NPU_CASCADE", "")
    if not use.strip():
        use = _DEFAULT_TARGETS
    names = {part.strip() for part in use.split(",") if part.strip()}
    bad = sorted(names - _VALID_TARGETS)
    if bad:
        raise ValueError(
            f"STRIX_NPU_CASCADE: unknown {bad}; use in_proj, shared, shared_down, qkv"
        )
    if "shared_down" in names and "shared" not in names:
        names.add("shared")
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
        return max(0.0, ms / 1000.0 - 0.5)
    except OSError:
        return 4.5


_COLD_AFTER = _cold_after()


def _logger() -> logging.Logger:
    return logging.getLogger(f"vllm.{__name__}")


def _linear_ok(
    mod, expected_k: int, max_n: int, *, require_cuda: bool = True
) -> tuple[int, str] | None:
    """Return `(n_out, kind)` when `mod` is an eligible no-bias CUDA linear
    (plain BF16 or `dense_w8`-dropped INT8 copy) matching `expected_k`."""
    if mod is None or getattr(mod, "bias", None) is not None:
        return None
    spec = npu.linear_spec(mod)
    if spec is None:
        return None
    n_out, k_in, kind = spec
    if k_in != expected_k or not (0 < n_out <= max_n):
        return None
    if kind == "bf16":
        if require_cuda and not mod.weight.is_cuda:
            return None
        return n_out, kind
    if kind.startswith("ct_w8g"):
        p8 = npu.w8_packed_params(mod)
        if p8 is None or (require_cuda and not p8[0].is_cuda):
            return None
        return n_out, kind
    return None


def _bf16_linear_ok(mod, expected_k: int, max_n: int) -> bool:
    return _linear_ok(mod, expected_k, max_n) is not None


def _gpu_linear_into(mod, x: torch.Tensor, out: torch.Tensor) -> None:
    """Compute `mod(x)` into `out` (in-place `mm` for plain bf16, else `mod(x)`)."""
    w = getattr(mod, "weight", None)
    if (
        isinstance(w, torch.Tensor)
        and w.dim() == 2
        and w.dtype == torch.bfloat16
        and w.numel() > 0
        and not getattr(mod, "_strix_w8_dropped", False)
    ):
        torch.mm(x, w.t(), out=out)
        return
    r = mod(x)
    out.copy_(r[0] if isinstance(r, tuple) else r)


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
    """Pick `(split_s, prog)` for a step of `n` rows.

    Uses ONE program row count `prog` for the whole step (zero hardware
    context switches). `split_s` is the number of rows handled by the NPU on
    row-split layers (`in_proj`, `qkv`); `prog` is the smallest configured
    bucket covering `split_s` (and large enough for `banks` chunks on `shared`
    layers to cover all `n` rows).
    """
    if not sizes or n <= 0:
        return 0, 0
    if has_split:
        ideal = int((n - lat_rows) / (1.0 + ratio))
        s = _round_down_16(max(0, min(n, ideal)))
        # Match `prog` tightly to `split_s` so row-split chains do not over-pad
        # and stall GPU `in_proj`/`qkv` (shared layers process multiple slabs of
        # `prog * banks` if needed, or at most `banks` chunks for `n <= banks*prog`).
        prog = next((sz for sz in sizes if sz >= max(s, sizes[0])), sizes[-1])
        s = min(s, prog)
        return s, prog
    need = (n + banks - 1) // banks
    prog = next((sz for sz in sizes if sz >= need), sizes[-1])
    return 0, prog


def _relu2_inplace(x: torch.Tensor) -> torch.Tensor:
    return x.relu_().square_()


def _rotate(x: torch.Tensor, mode: int) -> torch.Tensor:
    """Apply orthogonal Walsh-Hadamard rotation along K = 2688 = 21 * 128 to
    crush Cascade-3's ~48x channel outliers and ReLU^2 DC spikes before
    per-row INT8 NPU quantization: (x @ Q) @ (W @ Q)^T == x @ W^T."""
    xc = x.contiguous()
    out = torch.empty_like(xc)
    if mode >= 2:
        torch.ops.strix.rht2_bf16(xc, out)
    else:
        torch.ops.strix.hadamard128(xc, out)
    return out


def _fast_rms_norm(
    norm, x: torch.Tensor, residual: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invoke vLLM's fused HIP RMSNorm directly (bypassing VLLM_COMPILE's
    eager 'native' IR fallback that runs unfused PyTorch across 52 layers)."""
    if (
        getattr(norm, "variance_size_override", None) is None
        and getattr(norm, "has_weight", True)
        and x.is_cuda
    ):
        w = norm.weight.data
        eps = float(norm.variance_epsilon)
        if residual is None:
            out = torch.empty_like(x)
            torch.ops._C.rms_norm(out, x, w, eps)
            return out, x
        torch.ops._C.fused_add_rms_norm(x, residual, w, eps)
        return x, residual
    if residual is None:
        return norm(x), x
    return norm(x, residual)


def _fast_mixer_norm(norm, ssm_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if (
        getattr(norm, "use_rms_norm", False)
        and getattr(norm, "tp_size", 1) == 1
        and int(getattr(norm, "group_size", 0)) in (256, 512, 1024)
        and ssm_output.is_cuda
        and ssm_output.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and gate.stride(1) == 1
        and gate.stride(0) % 8 == 0
        and hasattr(torch.ops.strix, "mamba_gated_rmsnorm_bf16")
    ):
        return torch.ops.strix.mamba_gated_rmsnorm_bf16(
            ssm_output,
            gate,
            norm.weight.data,
            int(norm.group_size),
            float(norm.variance_epsilon),
        )
    return norm(ssm_output, gate)


class _State:
    rt: ClassVar[object | None] = None
    failed: ClassVar[bool] = False
    k: ClassVar[int] = 0
    sizes: ClassVar[tuple[int, ...]] = ()
    in_layers: ClassVar[dict[int, tuple[int, object, int]]] = {}
    qkv_layers: ClassVar[dict[int, tuple[int, object, int]]] = {}
    shared_up: ClassVar[dict[int, tuple[int, object, int]]] = {}
    shared_dn: ClassVar[dict[int, tuple[int, object, int, int]]] = {}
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
        log.info("libstrix: npu prefill off (Cascade): %s", why_util)
        return
    why = npu.unavailable()
    if why is not None:
        _State.failed = True
        log.warning("libstrix: npu prefill off (Cascade): %s", why)
        return
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() != 1:
            _State.failed = True
            log.info("libstrix: npu prefill off (Cascade): requires TP=1")
            return
    except Exception:  # noqa: BLE001
        pass

    config = getattr(model, "config", None)
    k = int(getattr(config, "hidden_size", 0) or 0)
    if not npu.valid_k(k):
        _State.failed = True
        log.info("libstrix: npu prefill off (Cascade): hidden_size=%d not native NPU K", k)
        return

    from vllm.models.nemotron_h.common.model import (
        NemotronHAttentionDecoderLayer,
        NemotronHMambaDecoderLayer,
        NemotronHMoEDecoderLayer,
    )

    want = targets()
    pitch = int(npu.pitch(npu.GDN_IN))
    ins: list[tuple[int, int, object, int, str]] = []
    qkvs: list[tuple[int, int, object, int, str]] = []
    sh_ups: list[tuple[int, int, object, int, str]] = []
    sh_dns: list[tuple[int, int, object, int, int, str]] = []

    for idx in range(model.start_layer, model.end_layer):
        layer = model.layers[idx]
        if isinstance(layer, NemotronHMambaDecoderLayer) and "in_proj" in want:
            mixer = layer.mixer
            if len(getattr(mixer, "in_proj_groups", ())) == 1:
                mod = getattr(mixer, "in_proj", None)
                ok = _linear_ok(mod, k, pitch)
                if ok is not None:
                    ins.append((idx, _IN_ID + idx, mod, ok[0], ok[1]))
        elif isinstance(layer, NemotronHAttentionDecoderLayer) and "qkv" in want:
            mod = getattr(layer.mixer, "qkv_proj", None)
            ok = _linear_ok(mod, k, pitch)
            if ok is not None:
                qkvs.append((idx, _QKV_ID + idx, mod, ok[0], ok[1]))
        elif isinstance(layer, NemotronHMoEDecoderLayer) and "shared" in want:
            moe = layer.mixer
            sh = getattr(moe, "shared_experts", None)
            if (
                sh is not None
                and not getattr(moe, "use_latent_moe", False)
                and not getattr(moe, "is_sequence_parallel", False)
                and getattr(moe, "ep_size", 1) == 1
            ):
                up_mod = getattr(sh, "up_proj", None)
                ok_up = _linear_ok(up_mod, k, pitch)
                if ok_up is not None:
                    inter, up_kind = ok_up
                    sh_ups.append((idx, _SHARED_UP_ID + idx, up_mod, inter, up_kind))
                    if "shared_down" in want and inter <= 2 * k:
                        dn_mod = getattr(sh, "down_proj", None)
                        ok_dn = _linear_ok(dn_mod, inter, pitch)
                        if ok_dn is not None:
                            sh_dns.append(
                                (idx, _SHARED_DN_ID + idx * 2, dn_mod, ok_dn[0], inter, ok_dn[1])
                            )

    if not ins and not qkvs and not sh_ups:
        _State.failed = True
        log.info("libstrix: npu prefill off (Cascade): no eligible BF16/W8 layers")
        return

    sizes = tuple(sorted(set(_SIZES)))
    if not sizes:
        _State.failed = True
        return
    pci = npu.pci()
    rt = None
    if _HADAMARD_MODE >= 2 and (k % 128 == 0) and hasattr(torch.ops.strix, "rht2_bf16"):
        had_mode = 2
    elif _HADAMARD_MODE >= 1 and (k % 128 == 0) and hasattr(torch.ops.strix, "hadamard128"):
        had_mode = 1
    else:
        had_mode = 0
    try:
        def _rot_w(w: torch.Tensor) -> torch.Tensor:
            wc = w.detach().contiguous()
            if had_mode == 0:
                return wc
            return _rotate(wc, had_mode)

        def _stream_layers():
            for _idx, lid, mod, _n_out, kind in ins:
                w = npu.extract_bf16_rows(mod, kind)
                yield (lid, npu.GDN_IN, _rot_w(w))
            for _idx, lid, mod, _n_out, kind in qkvs:
                w = npu.extract_bf16_rows(mod, kind)
                yield (lid, npu.GDN_IN, _rot_w(w))
            for _idx, lid, mod, _n_out, kind in sh_ups:
                w = npu.extract_bf16_rows(mod, kind)
                yield (lid, npu.GDN_IN, _rot_w(w))
            for _idx, lid0, mod, _n_out, inter, kind in sh_dns:
                w = npu.extract_bf16_rows(mod, kind)
                yield (lid0, npu.GDN_IN, _rot_w(w[:, :k]))
                rem = inter - k
                tail = w[:, k:]
                if rem < k and not npu.valid_k(rem):
                    tail = F.pad(tail, (0, k - rem))
                yield (lid0 + 1, npu.GDN_IN, _rot_w(tail))

        rt = npu.NpuRuntime.open(
            max(sizes),
            _stream_layers(),
            pci,
            banks=_BANKS,
            keepalive_ms=_KEEPALIVE_MS,
            k=k,
        )
        sample_lids = (
            [e[1] for e in ins]
            or [e[1] for e in sh_ups]
            or [e[1] for e in qkvs]
        )
        _warm(rt, sample_lids, sizes, k)
        keepalive = _KEEPALIVE_MS > 0 and rt.counters() != {}
        pinned = int(rt.pinned_bytes)
        npu.reserve_for_kv_sizing(pinned)

        _State.rt = rt
        _State.k = k
        _State.sizes = sizes
        _State.in_layers = {i: (lid, mod, n_out) for i, lid, mod, n_out, _kind in ins}
        _State.qkv_layers = {i: (lid, mod, n_out) for i, lid, mod, n_out, _kind in qkvs}
        _State.shared_up = {i: (lid, mod, n_out) for i, lid, mod, n_out, _kind in sh_ups}
        _State.shared_dn = {
            i: (lid0, mod, n_out, inter) for i, lid0, mod, n_out, inter, _kind in sh_dns
        }
        _State.has_split = bool(ins or qkvs)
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
            "libstrix: npu prefill on (Cascade, K=%d): %d in_proj, %d shared_up, "
            "%d shared_down, %d qkv (sizes=%s, banks=%d, from %d tokens, %.2f GiB pinned, "
            "keep-alive %s, fused_epi=%s, rot=%s)",
            k,
            len(ins),
            len(sh_ups),
            len(sh_dns),
            len(qkvs),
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
        log.warning("libstrix: npu prefill off (Cascade): %s", e)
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
    lid: int,
    mod,
    x: torch.Tensor,
    n_out: int,
    s: int,
    prog: int,
    stats_sites: list | None,
    site_kind: str,
    layer_idx: int,
) -> torch.Tensor | None:
    n = int(x.shape[0])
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
        out = torch.empty((n, n_out), dtype=x.dtype, device=x.device)
        ev0 = _event() if stats_sites is not None else None
        if r > 0:
            _gpu_linear_into(mod, x[:r], out[:r])
        ev1 = _event() if stats_sites is not None else None
        if stats_sites is not None:
            rt.wait(seq, bank)
            waited = True
            ev2 = _event()
        else:
            ev2 = None
        rt.result_into(
            seq,
            [(out[r:], 0, n_out)],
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
    """Kick the first slab (up to `rt.banks` chunks) of `shared_up` on
    `side_stream` WITHOUT waiting or reusing banks, so the main CPU thread
    immediately queues `_run_routed_only` on the GPU before `prepare_bank` can
    ever block."""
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
    dn_info: tuple[int, object, int, int],
    x: torch.Tensor,
    prog: int,
    k: int,
    first_chunks: list[tuple[int, int, int, int]],
) -> tuple[torch.Tensor | None, torch.cuda.Event | None]:
    """Complete `shared_up -> relu2 -> shared_down` on `side_stream` WHILE the
    GPU is busy executing `_run_routed_only` on the main stream."""
    rt = _State.rt
    dn_lid0, _dn_mod, dn_out_dim, _ = dn_info
    side = _State.side_stream
    n = int(x.shape[0])
    out = torch.empty((n, dn_out_dim), dtype=x.dtype, device=x.device)
    out.record_stream(side)
    with torch.cuda.stream(side):
        up_out = torch.empty((n, inter), dtype=x.dtype, device=x.device)
        # Finish first slab (already kicked before `_run_routed_only`).
        waited: set[int] = set()
        try:
            for _lo, _hi, seq, bank in first_chunks:
                rt.wait(seq, bank)
                waited.add(bank)
            _epilogue_chunks(rt, up_lid, prog, inter, first_chunks, up_out, accumulate=False)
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
                    [(slab0 + lo, slab0 + hi, seq, bank) for lo, hi, seq, bank in up_chunks],
                    up_out,
                    accumulate=False,
                )
            except BaseException:
                for _lo, _hi, seq, bank in up_chunks:
                    _abort_bank(rt, seq, bank, waited=(bank in waited))
                raise
            for _lo, _hi, seq, bank in up_chunks:
                rt.retire(seq, bank)

        act = _relu2_inplace(up_out)
        # Split `act` [n, inter] into chunk 0 [:, :k] and chunk 1 [:, k:]
        # (native K when valid, e.g. 1024 on Cascade-3; zero-padded otherwise).
        rem = inter - k
        a0 = act[:, :k].contiguous()
        a1 = act[:, k:]
        if rem < k and not npu.valid_k(rem):
            a1 = F.pad(a1, (0, k - rem))
        a1 = a1.contiguous()

        for slab0 in range(0, n, prog):
            slab1 = min(n, slab0 + prog)
            k0 = _kick(dn_lid0, a0[slab0:slab1], prog)
            if k0 is None:
                return None, None
            seq0, bank0 = k0
            k1 = _kick(dn_lid0 + 1, a1[slab0:slab1], prog)
            if k1 is None:
                _abort_bank(rt, seq0, bank0, waited=False)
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

        ev_done = torch.cuda.Event()
        ev_done.record(side)
    out.record_stream(torch.cuda.current_stream())
    return out, ev_done


def _finish_shared_up_only(
    lid: int,
    layer_idx: int,
    up_mod,
    dn_mod,
    x: torch.Tensor,
    inter: int,
    prog: int,
    chunks: list[tuple[int, int, int, int]],
    ev0: torch.cuda.Event | None,
    stats_sites: list | None,
) -> torch.Tensor:
    rt = _State.rt
    n = int(x.shape[0])
    done = chunks[-1][1]
    up_out = torch.empty((n, inter), dtype=x.dtype, device=x.device)
    waited: set[int] = set()
    try:
        if done < n:
            _gpu_linear_into(up_mod, x[done:], up_out[done:])
        ev1 = _event() if stats_sites is not None else None
        for _lo, _hi, seq, bank in chunks:
            rt.wait(seq, bank)
            waited.add(bank)
        ev2 = _event() if stats_sites is not None else None
        _epilogue_chunks(rt, lid, prog, inter, chunks, up_out, accumulate=False)
        ev3 = _event() if stats_sites is not None else None
    except BaseException:
        for _lo, _hi, seq, bank in chunks:
            _abort_bank(rt, seq, bank, waited=(bank in waited))
        raise
    for _lo, _hi, seq, bank in chunks:
        rt.retire(seq, bank)
    if stats_sites is not None:
        stats_sites.append(("shared_up", layer_idx, n, done, ev0, ev1, ev2, ev3))
    out, _ = dn_mod(_relu2_inplace(up_out))
    return out


def _run_routed_only(moe, hidden_states: torch.Tensor) -> torch.Tensor:
    """Execute NemotronHMoE's routed experts without running shared_experts."""
    experts = moe.experts
    router_logits, _ = moe.gate(hidden_states)
    experts.routed_experts._ensure_moe_quant_config_init()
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


def _npu_forward(inner, input_ids, positions, inputs_embeds):
    from vllm.distributed import get_pp_group

    pp_group = get_pp_group()
    if not (pp_group.is_first_rank and pp_group.is_last_rank):
        return None

    from vllm.model_executor.layers.mamba.mamba_mixer2 import _encode_layer_name
    from vllm.models.nemotron_h.common.model import (
        NemotronHAttentionDecoderLayer,
        NemotronHMambaDecoderLayer,
        NemotronHMoEDecoderLayer,
    )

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

    if inputs_embeds is not None:
        hidden_states = inputs_embeds
    else:
        assert input_ids is not None
        hidden_states = inner.embed_input_ids(input_ids)
    residual = None
    aux_hidden_states = inner._maybe_add_hidden_state([], 0, hidden_states, residual)

    for step_i, idx in enumerate(range(inner.start_layer, inner.end_layer)):
        layer = inner.layers[idx]
        hidden_states, residual = _fast_rms_norm(layer.norm, hidden_states, residual)

        ready = idx >= _State.first_layer and not _failed()

        if isinstance(layer, NemotronHMambaDecoderLayer):
            in_info = _State.in_layers.get(idx)
            if (
                ready
                and in_info is not None
                and split_s > 0
                and _rows_ok(hidden_states, k)
            ):
                lid, mod, n_out = in_info
                proj = _split_project(
                    lid, mod, hidden_states, n_out, split_s, prog, stats_sites, "in_proj", idx
                )
            else:
                proj = None
            mixer = layer.mixer
            if proj is None and len(getattr(mixer, "in_proj_groups", ())) == 1:
                proj, _ = mixer.in_proj(hidden_states)
            if proj is not None:
                gate = proj[..., : mixer.tped_intermediate_size]
                ssm_output = torch.empty(
                    (hidden_states.shape[0], (mixer.num_heads // mixer.tp_size) * mixer.head_dim),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                torch.ops.vllm.mamba_mixer2(
                    proj, ssm_output, _encode_layer_name(mixer.prefix)
                )
                hidden_states = _fast_mixer_norm(mixer.norm, ssm_output, gate)
                hidden_states, _ = mixer.out_proj(hidden_states)
            else:
                hidden_states = layer.mixer(hidden_states)

        elif isinstance(layer, NemotronHAttentionDecoderLayer):
            qkv_info = _State.qkv_layers.get(idx)
            if (
                ready
                and qkv_info is not None
                and split_s > 0
                and _rows_ok(hidden_states, k)
            ):
                lid, mod, n_out = qkv_info
                qkv = _split_project(
                    lid, mod, hidden_states, n_out, split_s, prog, stats_sites, "qkv", idx
                )
            else:
                qkv = None
            mixer = layer.mixer
            if qkv is None:
                qkv, _ = mixer.qkv_proj(hidden_states)
            q, kk, v = qkv.split(
                [mixer.q_size, mixer.kv_size, mixer.kv_size], dim=-1
            )
            attn_out = mixer.attn(q, kk, v)
            hidden_states, _ = mixer.o_proj(attn_out)

        elif isinstance(layer, NemotronHMoEDecoderLayer):
            up_info = _State.shared_up.get(idx)
            moe = layer.mixer
            if (
                ready
                and up_info is not None
                and _rows_ok(hidden_states, k)
                and not moe.experts.is_monolithic
            ):
                up_lid, up_mod, inter = up_info
                dn_info = _State.shared_dn.get(idx)
                if dn_info is not None:
                    started = _start_shared_up_on_side(up_lid, hidden_states, prog)
                    if started is not None:
                        _ev_in, first_chunks = started
                        ev_r0 = _event() if stats_sites is not None else None
                        try:
                            routed = _run_routed_only(moe, hidden_states)
                        except BaseException:
                            for _lo, _hi, seq, bank in first_chunks:
                                _abort_bank(rt, seq, bank, waited=False)
                            raise
                        ev_r1 = _event() if stats_sites is not None else None
                        shared_out, ev_done = _finish_shared_both_on_side(
                            up_lid, inter, dn_info, hidden_states, prog, k, first_chunks
                        )
                        if ev_done is not None and shared_out is not None:
                            torch.cuda.current_stream().wait_event(ev_done)
                            ev_r2 = _event() if stats_sites is not None else None
                            routed.add_(shared_out)
                            hidden_states = routed
                            if stats_sites is not None:
                                stats_sites.append(
                                    ("shared_both", idx, n, n, ev_r0, ev_r1, ev_r2, _event())
                                )
                        else:
                            hidden_states = routed + moe.shared_experts(hidden_states)
                    else:
                        hidden_states = moe(hidden_states)
                else:
                    ev0 = _event() if stats_sites is not None else None
                    up_chunks = _kick_chunks(up_lid, hidden_states, prog, rt.banks)
                    if up_chunks:
                        try:
                            routed = _run_routed_only(moe, hidden_states)
                        except BaseException:
                            for _lo, _hi, seq, bank in up_chunks:
                                _abort_bank(rt, seq, bank, waited=False)
                            raise
                        shared_out = _finish_shared_up_only(
                            up_lid,
                            idx,
                            up_mod,
                            moe.shared_experts.down_proj,
                            hidden_states,
                            inter,
                            prog,
                            up_chunks,
                            ev0,
                            stats_sites,
                        )
                        routed.add_(shared_out)
                        hidden_states = routed
                    else:
                        hidden_states = moe(hidden_states)
            else:
                hidden_states = moe(hidden_states)
        else:
            hidden_states = layer.mixer(hidden_states)

        inner._maybe_add_hidden_state(
            aux_hidden_states, step_i + 1, hidden_states, residual
        )

    hidden_states, _ = _fast_rms_norm(inner.norm_f, hidden_states, residual)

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

    if len(aux_hidden_states) > 0:
        return hidden_states, aux_hidden_states
    return hidden_states


def forward(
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
            return _ORIG_FORWARD(
                self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        _open(self.model)
        # During startup profile_run (attn_metadata is None), let the original
        # forward compile NemotronHModel under the KV reservation so
        # torch.compile runs with the exact same graph/shapes as GPU-only.
        profile = (
            is_forward_context_available()
            and get_forward_context().attn_metadata is None
        )
        if _State.rt is not None and not _failed() and not profile:
            out = _npu_forward(self.model, input_ids, positions, inputs_embeds)
            if out is not None:
                return out
    return _ORIG_FORWARD(
        self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
    )


def register() -> None:
    if not enabled():
        return
    try:
        from vllm.models.nemotron_h.common import model as nhm
    except ImportError:
        return
    global _ORIG_FORWARD
    cls = nhm.NemotronHForCausalLM
    if getattr(cls, "_strix_npu", False):
        return
    targets()  # validate STRIX_NPU_CASCADE at startup
    _ORIG_FORWARD = cls.forward
    cls.forward = npu.releases_kv_reserve(forward)
    cls._strix_npu = True
    _logger().info(
        "libstrix: npu prefill patch installed for Cascade (%s)",
        "STRIX_ENABLE=npu" if npu.forced() else f"{npu.DEVICE} found",
    )
