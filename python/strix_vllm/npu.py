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
K_MIN = 1536
K_MAX = 3200
K_STEP = 128
ROW_GRANULARITY = 16


def valid_k(k: int) -> bool:
    """Whether `k` is a native chain GEMM input width (multiple of 128 in 1536..3200)."""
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
            _kv_reserve = None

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
        self.a = [tuple(c_rt.a_arena(b)) for b in range(self.banks)]  # (device address, bytes)
        self.c = [{s: tuple(c_rt.c_arena(b, s)) for s in shapes} for b in range(self.banks)]
        self.a_scale = [c_rt.a_scale(b) for b in range(self.banks)]
        self.b_scale = {k: c_rt.b_scale(*k) for k in keys}

    @classmethod
    def open(cls, rows_max: int, layers, pci: str, banks: int = 1, keepalive_ms: int = 0,
             k: int = K) -> NpuRuntime:
        """layers: iterable of (layer_index, shape, weight) streamed into the
        builder one weight at a time. `weight` is either a bf16 tensor
        [n_live, k] or a (codes, scales) pair of pre-quantized int8 (or
        excess-128 uint8) [n_live, k] codes and fp32 [n_live] per-channel
        scales (zero-loss W8A8 loading). `k` is the native GEMM input width
        (default 2560; e.g. 2048 for Qwen4-35B-A3B). keepalive_ms > 0 keeps
        the NPU out of runtime suspend while the runtime is open."""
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
        except BaseException:
            b.free()
            raise
        return cls(b.open(pci, banks, keepalive_ms))

    def info(self, shape: int, rows: int) -> ProgramInfo:
        return ProgramInfo(*self.c_rt.info(shape, rows))

    def pitch(self, shape: int) -> int:
        return self.c_rt.pitch(shape)

    def kick(self, layer: int, shape: int, x: torch.Tensor, bank: int = 0, rows: int | None = None) -> int:
        return self.c_rt.kick(layer, shape, x, bank, rows)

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
