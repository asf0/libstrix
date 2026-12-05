# SPDX-License-Identifier: GPL-3.0-only
"""XDNA2 NPU input projections for Qwen3.8-Flash-Next and Qwen3.8-27B prefill.

On by default where the NPU is usable (`unavailable()` is None): the device
node passed into the container, libstrix_npu.so and an unlimited memlock limit,
with `--gpu-memory-utilization` at most STRIX_NPU_MAX_UTIL (0.82).
STRIX_DISABLE=npu turns it off; STRIX_ENABLE=npu forces it past both checks.

The NPU runs int8 x int8 GEMMs with K = 2560 (libstrix_npu.so, csrc/npu: its
own runtime and the "chain" programs of csrc/npu/gemm): the GDN in_proj_qkvz +
in_proj_ba (16,480 columns) and the QSA qkv_proj (13,312, plus the indexer's
640) of a block of prompt rows, while the GPU runs the rest of the layer for the
other rows.

    rt = NpuRuntime.open(rows_max, layers, pci, banks=2)  # layers: (index, shape, weight)
    seq = rt.kick(layer, shape, x, bank)       # packs x on the current stream
                                               # (rows=R: run the R-row program, x zero-padded)
    rt.result_into(seq, [(out, c_col, n)], bank)  # stream waits, epilogue into out
    rt.retire(seq, bank)                       # after the last reader of the bank

Numerics (csrc/npu/c_api.cpp, "Chain programs"): weights int8 per output
column with the scale b_scale = absmax / 127 (quantized by the library), activations
int8 per row with a_scale = max|x| / 127 (strix.npu_chain_pack_a, HIP), exact
int32 sums S on the NPU, stored as int16 C16 = sat((S + 2^(shift-1)) >> shift),
and the bf16 result bf16(((C16 * 2^shift) * a_scale) * b_scale) computed by
strix.npu_chain_epilogue (HIP) straight into the tensors the model reads.

The shift: see `choose_shifts`. STRIX_NPU_DIAG=<chains> counts saturated C16
values (see `_Diag`).

A layer's chain runs only the 1200-column panels that hold its live columns
(library ABI 3), so a narrow layer (a 2,176-column shared expert: 2 of 14
panels) costs its own width. Every program of the same shift and row count
shares one hardware context; switching to a program of another row count or
shift (or to another runtime's context) costs ~1.9 ms, the firmware reloading
the array configuration.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch

GDN_IN, QSA_IN = 0, 1
SHAPES = (GDN_IN, QSA_IN)
SHAPE_NAMES = {GDN_IN: "gdn_in", QSA_IN: "qsa_in"}
K = 2560
KIND_CHAIN = 1  # the C ABI's program kind (chain, the only one)
C_INT16 = 1  # program_info.c_type of a chain program
ROW_GRANULARITY = 16
ABI_VERSION = 2  # the oldest library this module drives; 3 adds trimming, keep-alive, counters

_LIB: ctypes.CDLL | None = None
_log = logging.getLogger("vllm.strix_vllm.npu")


def _lib_path() -> str:
    env = os.environ.get("STRIX_NPU_LIB")
    if env:
        return env
    for cand in (
        Path("/opt/strix/lib/libstrix_npu.so"),
        # ./build.sh (CMakeLists.txt: target strix_npu)
        Path(__file__).resolve().parents[2] / "build/npu/libstrix_npu.so",
    ):
        if cand.exists():
            return str(cand)
    raise FileNotFoundError("libstrix_npu.so not found (set STRIX_NPU_LIB)")


DEVICE = "/dev/accel/accel0"
# Above this GPU_UTIL the NPU's pinned memory (weight panels and arenas) leaves
# the host under the memory guard (docs/docker.md#npu-prefill).
MAX_UTIL = float(os.environ.get("STRIX_NPU_MAX_UTIL", "0.82"))


def forced() -> bool:
    """STRIX_ENABLE=npu: on whatever the detection and GPU_UTIL say."""
    names = {s.strip() for s in os.environ.get("STRIX_ENABLE", "").split(",")}
    return "npu" in names


def unavailable() -> str | None:
    """Why the NPU cannot be used in this process, or None when it can: the
    device node, the library and an unlimited memlock limit (the weight panels
    and arenas are pinned). The driver, the library's ABI and its programs are
    checked when the runtime opens."""
    if not os.path.exists(DEVICE):
        return f"no {DEVICE}"
    if not os.access(DEVICE, os.R_OK | os.W_OK):
        return f"{DEVICE} is not readable and writable"
    try:
        _lib_path()
    except FileNotFoundError as e:
        return str(e)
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


def sizes(default: str, var: str = "STRIX_NPU_SIZES") -> tuple[int, ...]:
    """The NPU row counts of a bank (the variable `var`, else `default`),
    sorted: the largest is the full program, the others the row-adaptive
    programs the runtime keeps besides it (at most four; a kick of any other
    row count runs the full program). Chain programs pad a kick to a multiple
    of 16 rows."""
    vals = sorted({int(x) for x in (os.environ.get(var) or default).split(",") if x.strip()})
    if not vals or vals[0] <= 0 or vals[-1] > 65536:
        raise ValueError(f"{var}: row counts must be in 1..65536, got {vals}")
    return tuple(vals)


def igpu_pci() -> str | None:
    """PCI address of the Radeon 8060S (Strix Halo iGPU, 1002:1586) from sysfs,
    or None. For tools that open the runtime outside vLLM; the model hooks use
    the device torch runs on."""
    root = Path("/sys/bus/pci/devices")
    try:
        for d in sorted(root.iterdir()):
            try:
                if (d / "vendor").read_text().strip() == "0x1002" and (d / "device").read_text().strip() == "0x1586":
                    return d.name
            except OSError:
                continue
    except OSError:
        return None
    return None


class ProgramInfo(ctypes.Structure):
    """struct strix_npu_program_info (csrc/npu/c_api.cpp header, 88 bytes)."""

    _fields_ = [(name, ctypes.c_uint32) for name in (
        "struct_size", "kind", "rows", "row_granularity", "k", "panel_n", "panels", "pitch",
        "c_type", "shift", "a_scaled", "lean")] + [(name, ctypes.c_uint64) for name in (
        "a_bytes", "b_bytes", "c_bytes", "c_span", "c_panel_stride")]


def lib() -> ctypes.CDLL:
    """libstrix_npu.so with the ABI version 2 functions bound."""
    global _LIB
    if _LIB is None:
        path = _lib_path()
        L = ctypes.CDLL(path)
        vp, sz, i, u32, u64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64
        pinfo = ctypes.POINTER(ProgramInfo)
        sig = {
            "strix_npu_last_error": ([], ctypes.c_char_p),
            "strix_npu_abi_version": ([], u32),
            "strix_npu_builder_new": ([sz], vp),
            "strix_npu_builder_add_layer": ([vp, sz, i, vp, sz], i),
            "strix_npu_builder_set_shift": ([vp, i, i], i),
            "strix_npu_builder_free": ([vp], None),
            "strix_npu_open": ([vp, ctypes.c_char_p, sz, u64], vp),
            "strix_npu_arena": ([vp, i, sz, i, ctypes.POINTER(u64), ctypes.POINTER(vp), ctypes.POINTER(sz)], i),
            "strix_npu_chain_rows": ([vp, i, sz], sz),
            "strix_npu_geometry": ([i, i, sz, u32, pinfo], i),
            "strix_npu_program_info": ([vp, i, sz, pinfo], i),
            "strix_npu_layer_scales": ([vp, sz, i, ctypes.POINTER(ctypes.c_float), sz], i),
            "strix_npu_prepare_bank": ([vp, sz, vp], i),
            "strix_npu_kick": ([vp, sz, i, sz, sz, vp, ctypes.POINTER(u32)], i),
            "strix_npu_wait_gpu": ([vp, sz, u32, vp], i),
            "strix_npu_retire": ([vp, sz, u32, vp], i),
            "strix_npu_wait_host": ([vp, sz, u32, ctypes.POINTER(u64)], i),
            "strix_npu_check_error": ([vp], i),
            "strix_npu_clear_error": ([vp], i),
            "strix_npu_close": ([vp], i),
            "strix_npu_take_stats": ([vp, ctypes.POINTER(u64)], i),
        }
        # ABI version 3, bound when the library has them.
        sig3 = {
            "strix_npu_layer_panels": ([vp, sz, i], sz),
            "strix_npu_set_keepalive": ([vp, u64], i),
            "strix_npu_counters": ([vp, ctypes.POINTER(u64), sz], i),
        }
        for name, (args, res) in sig.items():
            try:
                f = getattr(L, name)
            except AttributeError:
                raise RuntimeError(
                    f"{path} has no {name}: not the csrc/npu runtime of ABI version {ABI_VERSION} "
                    "(rebuild with ./build.sh or the image)"
                ) from None
            f.argtypes, f.restype = args, res
        v = L.strix_npu_abi_version()
        if v < ABI_VERSION:
            raise RuntimeError(f"{path}: ABI version {v}, needs {ABI_VERSION}")
        if v >= 3:
            for name, (args, res) in sig3.items():
                f = getattr(L, name)
                f.argtypes, f.restype = args, res
        L.strix_abi = v
        _LIB = L
    return _LIB


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"strix-npu {what}: {lib().strix_npu_last_error().decode()}")


def geometry(shape: int, rows: int = ROW_GRANULARITY, shift: int = 0) -> ProgramInfo:
    """A chain program's geometry for `shape` at `rows` (a multiple of 16),
    without a runtime."""
    info = ProgramInfo()
    info.struct_size = ctypes.sizeof(info)
    _check(lib().strix_npu_geometry(KIND_CHAIN, shape, rows, shift, ctypes.byref(info)), "geometry")
    return info


_PITCH: dict[int, int] = {}


def pitch(shape: int) -> int:
    """Elements per C row of a chain program of `shape` (16,800 GdnIn, 14,400
    QsaIn): the most live output columns one layer of the shape can have."""
    if shape not in _PITCH:
        _PITCH[shape] = geometry(shape).pitch
    return _PITCH[shape]


# ---- Shift -----------------------------------------------------------------------
#
# The NPU stores each int32 sum S as int16 C16 = sat((S + 2^(shift-1)) >> shift),
# one shift per shape (it is baked into the shape's programs, which every layer
# of the shape shares; a per-layer shift would need a program per layer). The
# epilogue's error from the shift is at most 2^(shift-1) units of S, so the
# smallest shift that does not saturate is the most precise.
#
# Default (STRIX_NPU_SHIFT unset or "auto"): the library's automatic shift, the
# smallest at which no S can saturate for any activation codes in [-127, 127]:
# |S| <= 127 * max over the shape's layers and columns of sum_k |wcode[n][k]|
# (Builder::shift, csrc/npu/runtime.cpp). This is a worst case: it assumes every
# activation code at +-127 with the signs of the column's weights. Real rows
# are far from it (a row's codes peak at 127 at its largest element only), so
# it gives up precision, by how much is what the GPU+NPU runs must measure.
#
# STRIX_NPU_SHIFT=rms:<r> is the calibrated choice: the smallest shift at which
# no S can saturate for a row whose activation codes have an RMS of at most r
# (Cauchy-Schwarz: |S| <= ||a||_2 * ||w||_2 <= sqrt(2560) * r * max column L2 of
# the weight codes; capped by the automatic bound). A row above r may saturate.
# r comes from data: STRIX_NPU_DIAG reports the largest row RMS it saw and the
# shift rms:<that> gives. STRIX_NPU_SHIFT=<n> or gdn_in=<n>,qsa_in=<m> fixes it.


def shift_for(max_abs: float) -> int:
    """The smallest shift (0..31) at which no |S| <= max_abs saturates int16
    (csrc/npu/runtime.cpp shift_for): max_abs + 2^(shift-1) < 2^(15+shift)."""
    for s in range(31):
        if max_abs + ((1 << s) >> 1) < (1 << (15 + s)):
            return s
    return 31


def shift_request(env: str | None = None) -> dict[int, int | float]:
    """STRIX_NPU_SHIFT parsed: {shape: shift} with -1 = automatic, or {shape:
    ("rms", r)} for the calibrated choice. Raises ValueError on a bad value."""
    raw = (os.environ.get("STRIX_NPU_SHIFT", "") if env is None else env).strip()
    if raw in ("", "auto"):
        return {s: -1 for s in SHAPES}
    if raw.startswith("rms:"):
        r = float(raw[4:])
        if not 0 < r <= 127:
            raise ValueError(f"STRIX_NPU_SHIFT={raw}: the RMS must be in (0, 127]")
        return {s: ("rms", r) for s in SHAPES}
    names = {"gdn_in": GDN_IN, "gdn": GDN_IN, "qsa_in": QSA_IN, "qsa": QSA_IN}
    out = {s: -1 for s in SHAPES}
    if "=" not in raw:
        v = int(raw)
        out = {s: v for s in SHAPES}
    else:
        for part in raw.split(","):
            name, _, val = part.partition("=")
            if name.strip() not in names:
                raise ValueError(f"STRIX_NPU_SHIFT={raw}: unknown shape {name.strip()!r}")
            out[names[name.strip()]] = -1 if val.strip() == "auto" else int(val)
    for s, v in out.items():
        if not -1 <= v <= 31:
            raise ValueError(f"STRIX_NPU_SHIFT={raw}: {SHAPE_NAMES[s]} shift {v} outside 0..31")
    return out


@torch.no_grad()
def code_norms(w: torch.Tensor) -> tuple[float, float]:
    """(max column L1, max column L2) of a layer's int8 weight codes:
    the codes of w / (absmax / 127), the library's rule (csrc/npu/pack.h)."""
    l1 = l2 = 0.0
    for chunk in w.detach().split(2048):
        f = chunk.float()
        s = f.abs().amax(dim=1, keepdim=True) / 127.0
        c = torch.where(s > 0, (f / torch.where(s > 0, s, 1.0)).round().clamp(-127, 127), 0.0)
        l1 = max(l1, float(c.abs().sum(dim=1).max()))
        l2 = max(l2, float(c.square().sum(dim=1).max()))
    return l1, math.sqrt(l2)


def rms_shift(l1: float, l2: float, r: float) -> int:
    """The calibrated shift for rows of code RMS <= r (see above)."""
    return shift_for(min(127.0 * l1, math.sqrt(K) * r * l2))


def choose_shifts(norms: dict[int, tuple[float, float]], request: dict) -> dict[int, int]:
    """The shift asked of the builder per shape (-1: the library's automatic
    one). `norms`: shape -> (max L1, max L2) over its layers, needed only for
    rms:<r>."""
    out = {}
    for shape, want in request.items():
        if isinstance(want, tuple):
            l1, l2 = norms.get(shape, (0.0, 0.0))
            out[shape] = rms_shift(l1, l2, want[1])
        else:
            out[shape] = want
    return out


def _diag_chains() -> int:
    try:
        return max(0, int(os.environ.get("STRIX_NPU_DIAG") or "0"))
    except ValueError:
        return 0


class _Diag:
    """STRIX_NPU_DIAG=<n>: for the first n chains read through result_into /
    result (warm-up and wake chains are not counted), the int16 C values the
    destinations read that sit at +32767 or -32768 (saturated, or a rare exact
    hit of the limit) and the largest activation code RMS of a row, bounded from
    above as ||x_row||_2 / (a_scale * sqrt(2560)) + 0.5 (rounding moves each code
    by at most 0.5). Kept on the GPU (no sync per chain); logged once."""

    def __init__(self, chains: int, shifts: dict[int, int], norms: dict[int, tuple[float, float]]):
        self.left = chains
        self.chains = 0
        self.shifts = shifts
        self.norms = norms
        self.sat = {s: torch.zeros((), dtype=torch.int64, device="cuda") for s in SHAPES}
        self.rms = {s: torch.zeros((), dtype=torch.float32, device="cuda") for s in SHAPES}
        self.values = dict.fromkeys(SHAPES, 0)

    def kicked(self, shape: int, x: torch.Tensor, a_scale: torch.Tensor) -> None:
        if self.left <= 0:
            return
        n = x.float().norm(dim=1)
        s = a_scale[: x.shape[0]]
        r = torch.where(s > 0, n / (torch.where(s > 0, s, 1.0) * math.sqrt(K)), 0.0)
        torch.maximum(self.rms[shape], r.max(), out=self.rms[shape])

    def read(self, shape: int, c16: torch.Tensor, cols: list[tuple[int, int]]) -> None:
        if self.left <= 0:
            return
        for c_col, n in cols:
            v = c16[:, c_col: c_col + n]
            self.sat[shape] += ((v == 32767) | (v == -32768)).sum()
            self.values[shape] += v.numel()
        self.chains += 1
        self.left -= 1
        if self.left == 0:
            self.report()

    def report(self) -> None:
        parts = []
        for s in SHAPES:
            if not self.values[s]:
                continue
            r = float(self.rms[s]) + 0.5
            l1, l2 = self.norms.get(s, (0.0, 0.0))
            parts.append(
                f"{SHAPE_NAMES[s]} shift {self.shifts[s]}: {int(self.sat[s])} of {self.values[s]} C16 values "
                f"at +-32767/-32768, largest row code RMS <= {r:.2f} (rms:{r:.2f} gives shift "
                f"{rms_shift(l1, l2, min(r, 127.0))})"
            )
        _log.warning("libstrix: npu diag over %d chains: %s", self.chains, "; ".join(parts))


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


@dataclass
class _Pending:
    seq: int
    layer: int
    shape: int
    rows: int
    info: ProgramInfo


class _DevView:
    """__cuda_array_interface__ over a raw device address (host-registered arena)."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3,
        }


def _view(ptr: int, nbytes: int) -> torch.Tensor:
    return torch.as_tensor(_DevView(ptr, nbytes), device="cuda")


def _stream() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


class NpuRuntime:
    """One NPU runtime with every layer's projection panels resident, `banks`
    independent A/C arena sets. Every call enqueues on the current stream."""

    def __init__(self, handle: int, rows_max: int, banks: int, live: dict[tuple[int, int], int],
                 shifts: dict[int, int], norms: dict[int, tuple[float, float]]):
        self.h = handle
        self.rows_max = rows_max
        self.banks = banks
        self.live = live  # (layer, shape) -> live output columns
        self._info: dict[tuple[int, int], ProgramInfo] = {}
        self._pending: list[_Pending | None] = [None] * banks
        L = lib()
        used = sorted({shape for _, shape in live})
        full = {s: self.info(s, rows_max) for s in used}
        for s, info in full.items():
            if info.kind != KIND_CHAIN or info.c_type != C_INT16:
                raise RuntimeError(f"{SHAPE_NAMES[s]}: the runtime reports program kind {info.kind}; "
                                   "this module drives chain programs (kind 1) only")
        self.shift = {s: info.shift for s, info in full.items()}
        self.a: list[tuple[int, int]] = []  # per bank: A arena (device address, bytes)
        self.c: list[dict[int, tuple[int, int]]] = []  # per bank, per shape: C arena
        dev, host, n = ctypes.c_uint64(), ctypes.c_void_p(), ctypes.c_size_t()
        for b in range(banks):
            _check(L.strix_npu_arena(self.h, 0, b, 0, ctypes.byref(dev), ctypes.byref(host), ctypes.byref(n)), "A arena")
            self.a.append((dev.value, n.value))
            cs = {}
            for s in used:
                _check(L.strix_npu_arena(self.h, 1, b, s, ctypes.byref(dev), ctypes.byref(host), ctypes.byref(n)), "C arena")
                cs[s] = (dev.value, n.value)
            self.c.append(cs)
        # Panels each layer's chain runs (all of the shape's before ABI 3).
        self.panels = {
            (layer, shape): (L.strix_npu_layer_panels(self.h, layer, shape) if L.strix_abi >= 3
                             else full[shape].panels)
            for layer, shape in live
        }
        if any(n == 0 for n in self.panels.values()):
            _check(-1, "layer panels")
        # Host memory the runtime pinned: the A and C arenas and every resident
        # layer's packed weight panels (see reserve_for_kv_sizing).
        self.pinned_bytes = (
            sum(n for _, n in self.a)
            + sum(n for cs in self.c for _, n in cs.values())
            + sum(full[s].b_bytes * self.panels[(layer, s)] for layer, s in live)
        )
        # The per-row activation scales of a bank's kick: written by the pack,
        # read by the epilogues, valid from prepare_bank to retire like the A arena.
        a_rows = max(info.rows for info in full.values())
        self.a_scale = [torch.zeros(a_rows, dtype=torch.float32, device="cuda") for _ in range(banks)]
        # Each layer's per-column weight scales, once.
        self.b_scale: dict[tuple[int, int], torch.Tensor] = {}
        for layer, shape in live:
            p = full[shape].pitch
            buf = (ctypes.c_float * p)()
            _check(L.strix_npu_layer_scales(self.h, layer, shape, buf, p), f"layer {layer} scales")
            self.b_scale[(layer, shape)] = torch.frombuffer(buf, dtype=torch.float32).clone().to("cuda")
        chains = _diag_chains()
        self._diag = _Diag(chains, self.shift, norms) if chains else None

    @classmethod
    def open(cls, rows_max: int, layers, pci: str, banks: int = 1, keepalive_ms: int = 0) -> NpuRuntime:
        """layers: iterable of (layer_index, shape, weight [n_live, 2560] bf16
        tensor). The shift per shape follows STRIX_NPU_SHIFT (see above).
        keepalive_ms > 0 keeps the NPU out of runtime suspend while the runtime
        is open (`set_keepalive`)."""
        L = lib()
        request = shift_request()
        want_norms = _diag_chains() > 0 or any(isinstance(v, tuple) for v in request.values())
        b = L.strix_npu_builder_new(rows_max)
        if not b:
            _check(-1, "builder")
        live: dict[tuple[int, int], int] = {}
        norms: dict[int, tuple[float, float]] = {}
        try:
            for idx, shape, w in layers:
                if w.dim() != 2 or w.shape[1] != K:
                    raise ValueError(f"layer {idx}: weight {tuple(w.shape)}, expected [n, {K}]")
                if want_norms:
                    l1, l2 = code_norms(w)
                    o1, o2 = norms.get(shape, (0.0, 0.0))
                    norms[shape] = (max(o1, l1), max(o2, l2))
                w = w.detach().to("cpu", torch.bfloat16).contiguous()
                _check(L.strix_npu_builder_add_layer(b, idx, shape, w.data_ptr(), w.shape[0]), f"layer {idx}")
                live[(idx, shape)] = w.shape[0]
            shifts = choose_shifts(norms, request)
            for shape in sorted({s for _, s in live}):
                _check(L.strix_npu_builder_set_shift(b, shape, shifts[shape]), f"{SHAPE_NAMES[shape]} shift")
        except BaseException:
            L.strix_npu_builder_free(b)
            raise
        # A chain's NPU time is bounded by the watchdog; an NPU waking from idle
        # has taken 177 ms.
        watchdog = int(os.environ.get("STRIX_NPU_WATCHDOG_MS", "1000"))
        h = L.strix_npu_open(b, pci.encode(), banks, watchdog)  # consumes the builder
        if not h:
            _check(-1, "open")
        try:
            rt = cls(h, rows_max, banks, live, shifts, norms)
            if keepalive_ms:
                rt.set_keepalive(keepalive_ms)
            return rt
        except BaseException:
            L.strix_npu_close(h)
            raise

    def info(self, shape: int, rows: int) -> ProgramInfo:
        """The program a `rows`-row kick of `shape` runs: padded rows, pitch,
        shift (cached per kick size)."""
        key = (shape, rows)
        info = self._info.get(key)
        if info is None:
            info = ProgramInfo()
            info.struct_size = ctypes.sizeof(info)
            _check(lib().strix_npu_program_info(self.h, shape, rows, ctypes.byref(info)), "program info")
            self._info[key] = info
        return info

    def pitch(self, shape: int) -> int:
        return self.info(shape, self.rows_max).pitch

    def kick(self, layer: int, shape: int, x: torch.Tensor, bank: int = 0, rows: int | None = None) -> int:
        """Packs x ([n, 2560] bf16, unit column stride) into the bank's A
        arena on the current stream and queues the layer's chain. `rows`
        (>= n) runs the program of that many rows instead of n's, the rows past
        n packed as zeros: kicks of different sizes then share one program (and
        hardware context)."""
        import strix

        n = x.shape[0]
        rows = n if rows is None else rows
        if not 0 < n <= rows <= self.rows_max:
            raise ValueError(f"kick of {n} rows as {rows}, the runtime holds 1..{self.rows_max}")
        info = self.info(shape, rows)
        L = lib()
        stream = _stream()
        _check(L.strix_npu_prepare_bank(self.h, bank, stream), "prepare")
        strix.npu_chain_pack_a(x, self.a[bank], info.rows, self.a_scale[bank])
        seq = ctypes.c_uint32()
        _check(L.strix_npu_kick(self.h, layer, shape, bank, rows, stream, ctypes.byref(seq)), "kick")
        rows = n
        self._pending[bank] = _Pending(seq.value, layer, shape, rows, info)
        if self._diag is not None:
            self._diag.kicked(shape, x, self.a_scale[bank])
        return seq.value

    def _of(self, seq: int, bank: int) -> _Pending:
        p = self._pending[bank]
        if p is None or p.seq != seq:
            raise RuntimeError(f"strix-npu: bank {bank} has no pending kick {seq}")
        return p

    def wait(self, seq: int, bank: int = 0) -> None:
        """The current stream waits for the chain (warm-up and wake chains,
        whose C nobody reads); `retire` follows."""
        self._of(seq, bank)
        _check(lib().strix_npu_wait_gpu(self.h, bank, seq, _stream()), "wait")

    def c16(self, seq: int, bank: int = 0) -> torch.Tensor:
        """The bank's int16 C arena as a [rows, pitch] view (diagnostics and
        tests). Read it only after `wait`, and not after `retire`."""
        p = self._of(seq, bank)
        dev, n = self.c[bank][p.shape]
        return _view(dev, n).view(torch.int16)[: p.rows * p.info.pitch].view(p.rows, p.info.pitch)

    def result_into(self, seq: int, dests, bank: int = 0, accumulate: bool = False, wait: bool = True) -> None:
        """Enqueues the wait for the chain (unless `wait` is False: `wait` was
        called) and the epilogue of each destination: dests = [(out, c_col, n)],
        out a bf16 [>= rows, n] tensor with unit column stride, getting C columns
        [c_col, c_col + n) of the kick's rows (`accumulate`: added in fp32). The
        bank stays valid until `retire`, which follows the last epilogue."""
        import strix

        p = self._of(seq, bank)
        if wait:
            _check(lib().strix_npu_wait_gpu(self.h, bank, seq, _stream()), "wait")
        c = self.c[bank][p.shape]
        b_scale = self.b_scale[(p.layer, p.shape)]
        for out, c_col, n in dests:
            strix.npu_chain_epilogue(
                c, p.info.pitch, p.info.shift, self.a_scale[bank], b_scale, p.rows, n,
                c_col=c_col, out=out, accumulate=accumulate,
            )
        if self._diag is not None and self._diag.left > 0:
            self._diag.read(p.shape, self.c16(seq, bank), [(c_col, n) for _, c_col, n in dests])

    def result(self, seq: int, bank: int = 0) -> torch.Tensor:
        """Waits and returns the kick's projection as a new bf16 [rows, live
        columns] tensor."""
        p = self._of(seq, bank)
        n = self.live[(p.layer, p.shape)]
        out = torch.empty((p.rows, n), dtype=torch.bfloat16, device="cuda")
        self.result_into(seq, [(out, 0, n)], bank)
        return out

    def retire(self, seq: int, bank: int = 0) -> None:
        """After the last consumer of the bank (its epilogues) is enqueued on the
        current stream: frees the bank's A arena, C arena and a_scale."""
        self._of(seq, bank)
        _check(lib().strix_npu_retire(self.h, bank, seq, _stream()), "retire")
        self._pending[bank] = None

    def busy_ms(self, seq: int, bank: int = 0) -> float:
        """Blocks until (bank, seq) completes; its NPU time (diagnostics only)."""
        ns = ctypes.c_uint64()
        _check(lib().strix_npu_wait_host(self.h, bank, seq, ctypes.byref(ns)), "wait_host")
        return ns.value / 1e6

    def take_stats(self) -> list[int]:
        """[chains, busy_ns, kick_to_done_ns] of GdnIn then QsaIn since the last call."""
        out = (ctypes.c_uint64 * 6)()
        _check(lib().strix_npu_take_stats(self.h, out), "stats")
        return list(out)

    def set_keepalive(self, ms: int) -> bool:
        """After `ms` without a chain (and every `ms` while idle) the runtime
        sends a firmware query that keeps the NPU out of runtime suspend; 0
        turns it off. False when the library predates it (ABI < 3)."""
        L = lib()
        if L.strix_abi < 3:
            return False
        _check(L.strix_npu_set_keepalive(self.h, int(ms)), "keepalive")
        return True

    def counters(self) -> dict[str, int]:
        """Totals since open: keep-alive queries, chains that switched hardware
        context within this runtime, chains on the recovery streams ({} before
        ABI 3)."""
        L = lib()
        if L.strix_abi < 3:
            return {}
        out = (ctypes.c_uint64 * 3)()
        _check(L.strix_npu_counters(self.h, out, 3), "counters")
        return {"keepalives": out[0], "context_switches": out[1], "full_chains": out[2]}

    def check(self) -> None:
        """Raises if any chain failed: the C rows of that chain are not to be used."""
        _check(lib().strix_npu_check_error(self.h), "chain")

    def clear_error(self) -> None:
        """Forgets a chain error that left the context recoverable (raises when
        it cannot: close and reopen)."""
        _check(lib().strix_npu_clear_error(self.h), "clear_error")

    def close(self) -> None:
        if self.h:
            h, self.h = self.h, 0
            _check(lib().strix_npu_close(h), "close")
