# SPDX-License-Identifier: GPL-3.0-only
"""A CPU stand-in for libstrix_npu.so and the GPU side of a chain, for the NPU
oracle tests. No device, no HIP.

`FakeLib` implements the 24 `strix_npu_*` functions npu.py binds through
ctypes (ABI 3), writing results through the `ctypes.byref` / array arguments
as the library does. Chain program geometry comes from fake_spec.json (the
real library's strix_npu_geometry, frozen by freeze.py). The arithmetic is
the contract of csrc/npu/c_api.cpp ("Chain programs"):

- weights: int8 per output column, b_scale = absmax / 127 in fp32, codes
  nearbyint(w / b_scale) clamped to [-127, 127] (pack.cpp quantize_row);
- the automatic shift: the smallest that cannot saturate for 127 x the
  largest column L1 over the shape's layers (Builder::shift);
- a chain: C16 = sat((S + 2^(shift-1)) >> shift) of the exact int32 sums S of
  the bank's A codes and the layer's weight codes, into the bank's C arena
  ([rows, pitch] int16, row-major), the layer's live columns only;
- row variants: a kick of fewer rows than the full program runs the padded
  row count while at most four variants exist (Runtime::chain_rows).

Arenas are CPU tensors; their "device address" is the tensor's data_ptr().
The GPU side (strix.npu_chain_pack_a / npu_chain_epilogue, i.e. the ops
`npu_chain_pack_ptr` / `npu_chain_apply_epilogue_ptr`) is served by
`chain_ops(fake)`: CPU kernels registered at the dispatcher (Override at the
CPU key) that pack row-major int8 codes with a_scale = max|x| / 127 into the A
arena and run the fp32 epilogue from the C arena, so the copies' calls reach
them unchanged.

Every library call and every op call is appended to `fake.log` as a tuple,
e.g. ("kick", h, layer, shape, bank, rows). Failures are injected with
`fake.fail[...] = "message"` (keys: "builder", "add_layer", "open", "kick",
"chain"): the call returns -1 (or a null handle) and strix_npu_last_error()
gives the message; "chain" makes check_error fail until clear_error.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import math
from pathlib import Path

import torch

SPEC = Path(__file__).resolve().parent / "fake_spec.json"
K = 2560
SHAPE_NAMES = {0: "gdn_in", 1: "qsa_in"}
MAX_ROW_VARIANTS = 4


def load_spec(path: Path = SPEC) -> dict:
    d = json.loads(path.read_text())
    fields = d["fields"]
    return {
        (shape, int(rows)): dict(zip(fields, vals))
        for shape, name in SHAPE_NAMES.items()
        for rows, vals in d["geometry"][name].items()
    }


def shift_for(max_abs: int) -> int:
    s = 0
    while s < 31 and max_abs + ((1 << s) >> 1) >= (1 << (15 + s)):
        s += 1
    return s


def quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes int8 [n, K], scales fp32 [n]) by pack.cpp's rule."""
    f = w.float()
    scale = f.abs().amax(dim=1) / 127.0
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.where(scale[:, None] > 0, (f / safe[:, None]).round().clamp(-127, 127), 0.0)
    return q.to(torch.int8), scale


def _out(ref, value) -> None:
    """Writes through a ctypes.byref() argument."""
    ref._obj.value = value


class _Builder:
    def __init__(self, rows_max: int):
        self.rows_max = rows_max
        self.layers: list[tuple[int, int, torch.Tensor, torch.Tensor, int]] = []
        self.shift = {0: -1, 1: -1}


class _Runtime:
    def __init__(self, fake: FakeLib, b: _Builder, banks: int, pci: str, watchdog: int):
        self.rows_max, self.banks, self.pci, self.watchdog = b.rows_max, banks, pci, watchdog
        self.layers = {(idx, shape): (codes, scale, n) for idx, shape, codes, scale, n in b.layers}
        used = sorted({shape for _, shape in self.layers})
        self.shift = {}
        for s in used:
            want = b.shift[s]
            if want < 0:
                l1 = max(int(c.abs().sum(dim=1, dtype=torch.int64).max()) for (_, sh), (c, _, _) in
                         self.layers.items() if sh == s)
                want = shift_for(127 * l1)
            self.shift[s] = want
        self.full = {s: fake.padded(b.rows_max) for s in (0, 1)}
        self.variants: list[int] = []
        a_bytes = max(fake.geometry(s, self.full[s])["a_bytes"] for s in used)
        self.a = [torch.zeros(a_bytes, dtype=torch.uint8) for _ in range(banks)]
        self.c = [{s: torch.zeros(max(fake.geometry(s, self.full[s])["c_bytes"], 4096), dtype=torch.uint8)
                   for s in (0, 1)} for _ in range(banks)]
        for t in self.a + [t for cs in self.c for t in cs.values()]:
            fake.memory[t.data_ptr()] = t
        self.ticket = [0] * banks
        self.pending: list[int | None] = [None] * banks  # kicked, not retired
        self.chains = {0: 0, 1: 0}
        self.counters = [0, 0, 0]  # keepalives, context switches, full chains
        self.last_program = None
        self.broken: str | None = None
        self.keepalive = 0


class FakeLib:
    """libstrix_npu.so on the CPU (see the module docstring)."""

    strix_abi = 3

    def __init__(self, spec: dict | None = None):
        self.spec = load_spec() if spec is None else spec
        self.log: list[tuple] = []
        self.fail: dict[str, str] = {}
        self.memory: dict[int, torch.Tensor] = {}  # address -> arena tensor
        self._handles: dict[int, object] = {}
        self._next = 0x1000
        self._error = b""

    # ---- helpers ----------------------------------------------------------
    def padded(self, rows: int) -> int:
        return (rows + 15) // 16 * 16

    def geometry(self, shape: int, rows: int) -> dict:
        try:
            return self.spec[(shape, rows)]
        except KeyError:
            raise KeyError(f"fake_spec.json has no {SHAPE_NAMES[shape]} program of {rows} rows "
                           "(add it to freeze.py SPEC_ROWS)") from None

    def _new(self, obj) -> int:
        self._next += 0x10
        self._handles[self._next] = obj
        return self._next

    def _get(self, h):
        return self._handles[int(h.value if isinstance(h, ctypes.c_void_p) else h)]

    def _failed(self, what: str) -> int:
        self._error = self.fail.pop(what).encode()
        return -1

    def _err(self, msg: str) -> int:
        self._error = msg.encode()
        return -1

    def view(self, ptr: int, nbytes: int) -> torch.Tensor:
        """The arena bytes at a fake device address (npu._view's stand-in)."""
        for base, t in self.memory.items():
            if base <= ptr and ptr + nbytes <= base + t.numel():
                return t[ptr - base: ptr - base + nbytes]
        raise KeyError(f"no fake arena at {ptr:#x} (+{nbytes})")

    def chain_rows(self, rt: _Runtime, shape: int, rows: int) -> int:
        full = rt.full[shape]
        if rows == 0 or rows >= full:
            return full
        want = self.padded(rows)
        if want >= full:
            return full
        if want in rt.variants:
            return want
        if len(rt.variants) == MAX_ROW_VARIANTS:
            return full
        rt.variants.append(want)
        return want

    def _info(self, info, shape: int, rows: int, shift: int) -> None:
        g = self.geometry(shape, rows)
        p = info._obj if hasattr(info, "_obj") else info
        for name, v in g.items():
            setattr(p, name, v)
        p.shift = shift

    # ---- the C ABI ----------------------------------------------------------
    def strix_npu_last_error(self) -> bytes:
        return self._error

    def strix_npu_abi_version(self) -> int:
        return 3

    def strix_npu_builder_new(self, rows_max: int) -> int:
        self.log.append(("builder_new", rows_max))
        if "builder" in self.fail:
            self._failed("builder")
            return 0
        if not 0 < rows_max <= 65536:
            self._err(f"rows_max {rows_max} is not in 1..65536")
            return 0
        return self._new(_Builder(rows_max))

    def strix_npu_builder_add_layer(self, b, idx: int, shape: int, ptr: int, n_live: int) -> int:
        self.log.append(("add_layer", idx, shape, n_live))
        if "add_layer" in self.fail:
            return self._failed("add_layer")
        bld = self._get(b)
        if any(i == idx and s == shape for i, s, *_ in bld.layers):
            return self._err(f"layer {idx} {SHAPE_NAMES[shape]} is already in the builder")
        raw = (ctypes.c_int16 * (n_live * K)).from_address(ptr)
        w = torch.frombuffer(bytearray(raw), dtype=torch.int16).view(torch.bfloat16).view(n_live, K)
        codes, scale = quantize(w)
        bld.layers.append((idx, shape, codes, scale, n_live))
        return 0

    def strix_npu_builder_set_shift(self, b, shape: int, shift: int) -> int:
        self.log.append(("set_shift", shape, shift))
        if not -1 <= shift <= 31:
            return self._err(f"shift {shift} is not in -1..31")
        self._get(b).shift[shape] = shift
        return 0

    def strix_npu_builder_free(self, b) -> None:
        self.log.append(("builder_free",))
        self._handles.pop(int(b), None)

    def strix_npu_open(self, b, pci: bytes, banks: int, watchdog: int) -> int:
        bld = self._handles.pop(int(b))
        self.log.append(("open", pci.decode(), banks, watchdog))
        if "open" in self.fail:
            self._failed("open")
            return 0
        if banks == 0:
            self._err("the runtime needs one bank or more")
            return 0
        return self._new(_Runtime(self, bld, banks, pci.decode(), watchdog))

    def strix_npu_arena(self, h, kind: int, bank: int, shape: int, dev, host, n) -> int:
        rt = self._get(h)
        if bank >= rt.banks:
            return self._err(f"no bank {bank}")
        t = rt.a[bank] if kind == 0 else rt.c[bank][shape]
        _out(dev, t.data_ptr())
        _out(host, t.data_ptr())
        _out(n, t.numel())
        return 0

    def strix_npu_chain_rows(self, h, shape: int, rows: int) -> int:
        return self.chain_rows(self._get(h), shape, rows)

    def strix_npu_geometry(self, kind: int, shape: int, rows: int, shift: int, info) -> int:
        if rows == 0 or rows > 65536 or rows % 16:
            return self._err(f"rows {rows} is not a positive multiple of 16")
        self._info(info, shape, rows, shift)
        return 0

    def strix_npu_program_info(self, h, shape: int, rows: int, info) -> int:
        rt = self._get(h)
        self._info(info, shape, self.chain_rows(rt, shape, rows), rt.shift.get(shape, 0))
        return 0

    def strix_npu_layer_scales(self, h, layer: int, shape: int, out, n: int) -> int:
        _, scale, _ = self._get(h).layers[(layer, shape)]
        for i in range(min(n, scale.numel())):
            out[i] = float(scale[i])
        return 0

    def strix_npu_layer_panels(self, h, layer: int, shape: int) -> int:
        _, _, n_live = self._get(h).layers[(layer, shape)]
        return math.ceil(n_live / 1200)

    def strix_npu_prepare_bank(self, h, bank: int, stream) -> int:
        self.log.append(("prepare", bank))
        rt = self._get(h)
        if rt.pending[bank] is not None:
            return self._err(f"bank {bank}: the readers of its last kick were not retired")
        return 0

    def strix_npu_kick(self, h, layer: int, shape: int, bank: int, rows: int, stream, seq) -> int:
        self.log.append(("kick", layer, shape, bank, rows))
        rt = self._get(h)
        if rt.broken:
            return self._err(rt.broken)
        if "kick" in self.fail:
            return self._failed("kick")
        if rows == 0 or rows > rt.rows_max:
            return self._err(f"kick of {rows} rows, the runtime takes 1..{rt.rows_max}")
        if rt.pending[bank] is not None:
            return self._err(f"bank {bank}: the readers of its last kick were not retired")
        prog = self.chain_rows(rt, shape, rows)
        g = self.geometry(shape, prog)
        codes, _, n_live = rt.layers[(layer, shape)]
        a = rt.a[bank][: prog * K].view(torch.int8).view(prog, K).double()
        s = a @ codes.double().t()  # exact: |S| < 2^53
        sh = rt.shift[shape]
        c16 = torch.floor((s + ((1 << sh) >> 1)) / (1 << sh)).clamp(-32768, 32767).to(torch.int16)
        c = rt.c[bank][shape][: prog * g["pitch"] * 2].view(torch.int16).view(prog, g["pitch"])
        c[:, :n_live] = c16
        if rt.last_program is not None and rt.last_program != (shape, prog):
            rt.counters[1] += 1
        rt.last_program = (shape, prog)
        rt.ticket[bank] += 1
        rt.pending[bank] = rt.ticket[bank]
        rt.chains[shape] += 1
        if "chain" in self.fail:
            rt.broken = self.fail.pop("chain")
        _out(seq, rt.ticket[bank])
        return 0

    def strix_npu_wait_gpu(self, h, bank: int, seq: int, stream) -> int:
        self.log.append(("wait", bank, seq))
        return 0

    def strix_npu_retire(self, h, bank: int, seq: int, stream) -> int:
        self.log.append(("retire", bank, seq))
        rt = self._get(h)
        if rt.pending[bank] != seq:
            return self._err(f"bank {bank}: no kick {seq} to retire")
        rt.pending[bank] = None
        return 0

    def strix_npu_wait_host(self, h, bank: int, seq: int, busy) -> int:
        self.log.append(("wait_host", bank, seq))
        _out(busy, 1_000_000)
        return 0

    def strix_npu_check_error(self, h) -> int:
        rt = self._get(h)
        return self._err(rt.broken) if rt.broken else 0

    def strix_npu_clear_error(self, h) -> int:
        self.log.append(("clear_error",))
        self._get(h).broken = None
        return 0

    def strix_npu_close(self, h) -> int:
        self.log.append(("close",))
        self._handles.pop(int(h), None)
        return 0

    def strix_npu_take_stats(self, h, out) -> int:
        rt = self._get(h)
        for i, s in enumerate((0, 1)):
            n = rt.chains[s]
            out[3 * i], out[3 * i + 1], out[3 * i + 2] = n, n * 1_000_000, n * 1_100_000
            rt.chains[s] = 0
        return 0

    def strix_npu_set_keepalive(self, h, ms: int) -> int:
        self.log.append(("keepalive", int(ms)))
        if ms > 3_600_000:
            return self._err(f"keep-alive {ms} ms: at most 3600000")
        self._get(h).keepalive = int(ms)
        return 0

    def strix_npu_counters(self, h, out, n: int) -> int:
        rt = self._get(h)
        for i in range(min(n, 3)):
            out[i] = rt.counters[i]
        return 0


# ---- the GPU side: pack and epilogue as CPU kernels ---------------------------


@contextlib.contextmanager
def chain_ops(fake: FakeLib):
    """npu_chain_pack_ptr / npu_chain_apply_epilogue_ptr for CPU tensors over
    the fake arenas, registered at the dispatcher's CPU key while the block
    runs (callers from Python and from C++ reach them)."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench/model/hot_candidates"))
    from _override import Override

    def pack(x, arena_ptr, arena_len, padded_rows, a_scale=None):
        fake.log.append(("pack_a", tuple(x.shape), padded_rows))
        f = x.float()
        n, k_in = f.shape
        scale = f.abs().amax(dim=1) / 127.0
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        codes = torch.where(scale[:, None] > 0, (f / safe[:, None]).round().clamp(-127, 127), 0.0)
        a = fake.view(arena_ptr, padded_rows * k_in).view(torch.int8).view(padded_rows, k_in)
        a.zero_()
        a[:n] = codes.to(torch.int8)
        if a_scale is None:
            a_scale = torch.empty(n, dtype=torch.float32)
        a_scale[:n] = scale
        return a_scale

    def epilogue(c_ptr, c_len, pitch, shift, a_scale, b_scale, rows, n, *, c_col=0, out=None,
                 row_off=0, col_off=0, accumulate=False):
        fake.log.append(("epilogue", pitch, shift, rows, n, c_col, row_off, col_off, accumulate))
        c = fake.view(c_ptr, rows * pitch * 2).view(torch.int16).view(rows, pitch)
        e = ((c[:, c_col: c_col + n].float() * float(1 << shift)) * a_scale[:rows, None]) * \
            b_scale[None, c_col: c_col + n]
        if out is None:
            out = torch.empty((rows, n), dtype=torch.bfloat16)
        dst = out[row_off: row_off + rows, col_off: col_off + n]
        dst.copy_((dst.float() + e) if accumulate else e)
        return out

    ov = Override("strix", "CPU")
    ov.replace("npu_chain_pack_ptr", pack)
    ov.replace("npu_chain_apply_epilogue_ptr", epilogue)
    try:
        yield fake
    finally:
        ov.undo()
