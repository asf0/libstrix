# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini prefill with part of its K = 2,560 projections on the XDNA2 NPU.

Opt-in: STRIX_ENABLE=npu with a usable NPU (npu.unavailable()); STRIX_DISABLE=npu
wins. Steps of STRIX_NPU_MIN_TOKENS (default 1,024) rows or more, outside graph
capture, take it; every other step and every row count runs the GPU path
unchanged.

Unlike the Qwen hooks (qwen4_exp_npu, qwen3_5_npu) the step is not split into
two banks with their own metadata. Raon's routed experts read every expert's
weights once per call (1.07 GB of MXFP8 per layer), so splitting a 2,048-token
step in two adds about one weight pass per layer (fit of the round-9 profile:
1.57 ms fixed + 3.03 us per row; +38 ms on a 0.49 s step), which eats most of
what the hidden projections give back at 2k. Instead the NPU and the GPU work
on the same projection or on independent halves of the same layer:

* **RDA in_proj, row split** (`in_proj`). The merged [q | k | v | g | f_a | b |
  w] projection (20,688 columns) of the 18 RDA layers: the NPU's GdnIn chain
  takes columns [0, 16,800) (q, k, v and the first 1,440 of g) of the last `s`
  rows, the GPU computes the first n - s rows and the NPU rows' last 3,888
  columns at the same time, then the epilogue writes the NPU's part into the
  same tensor and the layer runs unchanged (`split_rows` picks s from
  STRIX_NPU_SIZES so that both finish together). The KDA recurrence, its
  state and the prefix-cache checkpoints never see a split.
* **Shared expert, overlapped** (`shared`). The MoE layers' shared-expert
  gate_up (2,176 columns) runs on the NPU while the GPU runs routing and the
  routed experts (`raon1_mini.shared_late`); its SiTU and down projection
  follow on the GPU. It is a layer of the in_proj runtime (GdnIn, 2 of 14
  panels: the library runs only the panels holding live columns) and every
  kick runs the step's in_proj program (`_State.prog` rows, the last kick
  zero-padded): one array configuration per step, so no ~1.9 ms context
  switch between the two sites (the shift is 9 for both, see
  profiles/raon-1-mini/round12/shift_norms.log; one shape, one shift). Up to
  one kick per bank; rows past them run on the GPU.
* **Dense MLP gate_up** (`mlp`, off by default): layer 0's 24,064-column
  gate_up, row split like in_proj.

STRIX_NPU_RAON picks them (default `in_proj,shared`). MLA layers, the router,
the output projections and the mHC residual stay on the GPU.

The amdxdna driver suspends an NPU idle for its autosuspend delay (5 s), and
the first chain after that takes ~90-130 ms. The runtime's keep-alive
(STRIX_NPU_KEEPALIVE_MS, default 2000; 0 = off) sends a firmware query after
that long without a chain, which keeps the device awake while the engine runs.
Without it (or with a library older than ABI 3), a step that starts after 80 %
of the delay without NPU work kicks a wake chain (waited for and retired on a
side stream) and keeps the sites of the first layers, about STRIX_NPU_WAKE_MS
(140) of GPU work at the step's row count, on the GPU: 7 layers at 2k, 2 at
8k.

Numerics: the NPU part is W8A8 with an int16 C (strix_vllm.npu): per-column
int8 weights, per-row int8 activations, exact int32 sums, C16 shifted by the
shape's shift, a bf16 epilogue on the GPU. Rows the GPU computes keep bf16.
STRIX_NPU_SHIFT / STRIX_NPU_DIAG work as for the Qwen hooks (gdn_in = in_proj and
dense MLP, qsa_in = shared expert).

Memory: one runtime, rows up to max(STRIX_NPU_SIZES), STRIX_NPU_RAON_BANKS
banks (default 3 with the shared expert: one shared kick per bank, so a 2k
step's 2,048 rows fit three 896-row kicks; else 1; about 170 MB of arenas
each); its pinned memory is reserved in vLLM's profile run
(npu.reserve_for_kv_sizing).

Tuning: STRIX_NPU_SPLIT_RATIO (NPU time per row and output column of the
shape's pitch over the GPU's per row and column, default 1.0) and
STRIX_NPU_SPLIT_LAT (a chain's fixed cost in NPU rows, default 760) feed
`split_rows`; both come from the in-model stats (GdnIn chain 1.6 ms + 2.03 us
per row, GPU ~2.5 us per full in_proj row). Each step scales the ratio by the
measured NPU time of the previous steps' chains against `_BUSY_MS` per panel
(`_adapt`), so a throttled NPU gets fewer rows. STRIX_NPU_STATS=<path> appends one JSON line per NPU step:
per site the rows on each side, the GPU's window before the wait, its stall
at the wait and the epilogue, the runtimes' busy / kick-to-done totals, and
(stats only, extra GPU work) the timed GPU in_proj of the layers a cold step
keeps on the GPU.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import ClassVar

import torch

from strix_vllm import disabled, npu
from strix_vllm import qwen4_exp_npu as shared

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "1024")
# Row-split runtime (in_proj, dense MLP): NPU row counts near the balance point
# of 2k / 3k / 4k / 8k steps (see split_rows). Shared-expert runtime: as many
# rows of the step as fit.
_SIZES_IN = npu.sizes("896,1664,2496,3968,4672")
_RATIO = float(os.environ.get("STRIX_NPU_SPLIT_RATIO") or "1.0")
_LAT = float(os.environ.get("STRIX_NPU_SPLIT_LAT") or "760")
# Epilogue cost on the GPU per NPU row and column, relative to the GEMM's per
# row and column (4 bytes at ~230 GB/s against 5,120 flops at ~38 TFLOPS).
_EPILOGUE = 0.13
_TARGET_NAMES = ("in_proj", "shared", "mlp")
_STATS = os.environ.get("STRIX_NPU_STATS") or ""
# A suspended NPU (runtime PM, after the driver's autosuspend delay of idle)
# takes ~90-130 ms to run its first chain. A step that finds it idle that long
# kicks a wake chain and keeps the first layers (about STRIX_NPU_WAKE_MS of GPU
# work, at _LAYER_MS_PER_ROW per row and layer) on the GPU.
_WAKE_MS = float(os.environ.get("STRIX_NPU_WAKE_MS") or "140")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")
# A warm, unthrottled GdnIn chain's NPU time (submit to done) in ms: fixed +
# per row (in-model fit at 896 and 4,672 rows), for its 14 panels. Each step
# compares the chains' measured time with it (per panel: a chain of p panels
# takes p / 14 of it) and scales the split ratio by the running factor, so an
# NPU slowed by power or memory pressure (deep 32k chunks) gets fewer rows.
_BUSY_MS = (1.62, 2.03e-3)
_PANELS = 14
_LAYER_MS_PER_ROW = 0.0093  # round-9 prefill: 0.49 s / 25 layers at 2,048 rows, 1.91 s at 8,192
# Layer ids inside the runtime: RDA layer L is L, layer L's dense MLP gate_up
# is _MLP_ID + L, its shared expert's gate_up _SHARED_ID + L.
_MLP_ID = 1000
_SHARED_ID = 2000


_DEFAULT_TARGETS = "in_proj,shared"


def targets(raw: str | None = None) -> frozenset[str]:
    """STRIX_NPU_RAON parsed (default in_proj,shared)."""
    raw = os.environ.get("STRIX_NPU_RAON", "") if raw is None else raw
    names = {s.strip() for s in (raw or _DEFAULT_TARGETS).split(",") if s.strip()}
    bad = names - set(_TARGET_NAMES)
    if bad:
        raise ValueError(f"STRIX_NPU_RAON: unknown {sorted(bad)}; use {', '.join(_TARGET_NAMES)}")
    return frozenset(names)


def enabled() -> bool:
    """Opt-in: STRIX_ENABLE=npu, and STRIX_DISABLE=npu (or all) not set."""
    return not disabled("npu") and npu.forced()


def split_rows(n: int, sizes, npu_cols: int, total_cols: int, pitch: int,
               ratio: float | None = None, lat: float | None = None) -> int:
    """NPU rows s (one of `sizes`, or 0 for none) of an n-row projection with
    `total_cols` output columns whose first `npu_cols` the NPU computes, with
    a chain of `pitch` columns.

    In GPU row-times of the whole projection: the GPU computes n - s full rows
    plus the NPU rows' other columns, n - s * f with f = npu_cols / total_cols;
    the NPU chain takes ratio * (pitch / total_cols) * (s + lat); the epilogue
    then adds _EPILOGUE * s * f on the GPU. The s with the least
    max(GPU, NPU) + epilogue wins, if it beats n (all on the GPU). `ratio`
    and `lat` default to STRIX_NPU_SPLIT_RATIO / STRIX_NPU_SPLIT_LAT."""
    ratio = _RATIO if ratio is None else ratio
    lat = _LAT if lat is None else lat
    f = npu_cols / total_cols
    per_row = ratio * pitch / total_cols
    best, best_t = 0, float(n)
    for s in sorted(sizes):
        if s > n:
            break
        t = max(n - s * f, per_row * (s + lat)) + _EPILOGUE * s * f
        if t < best_t:
            best, best_t = s, t
    return best


def full_rows(n: int, sizes) -> int:
    """The largest of `sizes` that is at most n, or 0."""
    return max((s for s in sizes if s <= n), default=0)


class _State:
    opened = False
    failed = False
    rt_in = None  # the GdnIn runtime: RDA in_proj, dense MLP and shared-expert gate_up
    rt_sh = None  # unused (round 11's separate QsaIn runtime); kept None
    in_ids: ClassVar[dict[int, int]] = {}  # id(Raon1MiniRDA) -> layer id in rt_in
    mlp_ids: ClassVar[dict[int, int]] = {}  # id(Raon1MiniMLP, dense) -> layer id in rt_in
    sh_ids: ClassVar[dict[int, int]] = {}  # id(Raon1MiniMoE) -> layer id in rt_in
    wake: ClassVar[dict] = {}  # runtime -> (layer id, shape, x)
    keepalive = False  # the runtime keeps the NPU out of suspend
    prog = 0  # this step's program rows: every kick runs it
    split = 0  # this step's in_proj / dense MLP NPU rows (0: those sites stay on the GPU)
    active = False  # inside an NPU step
    first_layer = 0  # sites of lower layer ids stay on the GPU this step (cold NPU)
    check_rt: ClassVar[set] = set()  # runtimes whose wake chain is not yet checked
    last = 0.0  # time.monotonic() at the end of the last NPU step
    bank: ClassVar[dict] = {}  # runtime -> bank of its next kick
    slow = 1.0  # running NPU time factor against _BUSY_MS (see _adapt)
    rows = 0  # NPU rows of this step's row-split sites
    sites = 0  # this step's row-split sites
    kicks = 0  # this step's chains
    want_ms = 0.0  # their NPU time at the _BUSY_MS model
    side = None  # side stream of the wake waits
    stats: list | None = None


_ORIG: dict[str, object] = {}


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.strix_vllm.raon1_npu")


def _runtimes() -> list:
    return [rt for rt in (_State.rt_in, _State.rt_sh) if rt is not None]


def _bf16_k(lin) -> torch.Tensor | None:
    """A linear's weight when the NPU can take it: bf16 [n, 2560], no bias."""
    w = getattr(lin, "weight", None)
    if w is None or w.dtype != torch.bfloat16 or w.dim() != 2 or w.shape[1] != npu.K:
        return None
    if getattr(lin, "bias", None) is not None:
        return None
    return w


def _plan(model, want: frozenset[str]):
    """(in_proj entries, shared entries) of the model: lists of (layer id,
    module, weight getter) for the GdnIn and QsaIn runtimes."""
    from strix_vllm import raon1_mini

    gdn_pitch = npu.pitch(npu.GDN_IN)
    ins, shs = [], []
    shared_ok = "moe" in raon1_mini._FORK  # the plugin's moe_forward reads shared_late
    for idx, layer in enumerate(model.layers):
        if "in_proj" in want and getattr(layer, "is_rda", False):
            w = _bf16_k(getattr(layer.self_attn, "in_proj", None))
            if w is not None:
                ins.append((idx, layer.self_attn, lambda w=w: w[:gdn_pitch]))
        if "mlp" in want and not getattr(layer, "is_moe", True):
            w = _bf16_k(getattr(getattr(layer, "mlp", None), "gate_up_proj", None))
            if w is not None:
                ins.append((_MLP_ID + idx, layer.mlp, lambda w=w: w[:gdn_pitch]))
        if "shared" in want and shared_ok and getattr(layer, "is_moe", False):
            sh = getattr(layer.moe, "shared_experts", None)
            w = _bf16_k(getattr(sh, "gate_up_proj", None))
            if w is not None and w.shape[0] <= gdn_pitch:
                shs.append((_SHARED_ID + idx, layer.moe, lambda w=w: w))
    return ins, shs


def _open(model) -> None:
    """Opens the runtimes on the first NPU step (vLLM's profile run, so their
    pinned memory is counted before the KV cache is sized). Any failure logs
    once and leaves every step on the GPU."""
    if _State.opened:
        return
    _State.opened = True
    log = _logger()
    opened = []
    try:
        want = targets()
        ins, shs = _plan(model, want)
        if not ins and not shs:
            raise RuntimeError(f"no bf16 K = {npu.K} projections for STRIX_NPU_RAON={','.join(sorted(want))}")
        pci = shared._pci()
        banks = int(os.environ.get("STRIX_NPU_RAON_BANKS") or ("3" if shs else "1"))
        everything = ins + shs
        # One weight at a time (the open runs in the profile run, whose peak
        # sizes the KV cache).
        rt_in = npu.NpuRuntime.open(
            max(_SIZES_IN), ((lid, npu.GDN_IN, get()) for lid, _, get in everything), pci, banks=banks,
            keepalive_ms=_KEEPALIVE_MS,
        )
        opened.append(rt_in)
        _State.keepalive = _KEEPALIVE_MS > 0 and rt_in.counters() != {}
        _warm(rt_in, npu.GDN_IN, [lid for lid, _, _ in everything], _SIZES_IN)
        pinned = rt_in.pinned_bytes
        # Held through the first step, vLLM's profile run (released when
        # model_forward returns).
        npu.reserve_for_kv_sizing(pinned)
        _State.last = time.monotonic()
        _State.in_ids = {id(m): lid for lid, m, _ in ins if lid < _MLP_ID}
        _State.mlp_ids = {id(m): lid for lid, m, _ in ins if lid >= _MLP_ID}
        _State.sh_ids = {id(m): lid for lid, m, _ in shs}
        x = torch.zeros((_SIZES_IN[0], npu.K), dtype=torch.bfloat16, device="cuda")
        _State.wake = {rt_in: (everything[0][0], npu.GDN_IN, x)}
        _State.side = torch.cuda.Stream()
        _State.rt_in, _State.rt_sh = rt_in, None
        log.info(
            "libstrix: npu prefill on (Raon-1-mini): %d RDA in_proj, %d dense MLP gate_up (row split over "
            "%s rows), %d shared experts (at the step's rows, %d banks), from %d tokens, %.2f GiB pinned, "
            "keep-alive %s",
            len(_State.in_ids), len(_State.mlp_ids), ",".join(map(str, _SIZES_IN)), len(_State.sh_ids),
            banks, _MIN_TOKENS, pinned / 2**30, f"{_KEEPALIVE_MS} ms" if _State.keepalive else "off",
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        log.warning("libstrix: npu prefill off: %s", e)
        shared._close_quietly(*opened)


def _warm(rt, shape: int, ids: list[int], sizes) -> None:
    """Runs every layer at every row count once: the row-count programs get
    their hardware contexts (a variant's first chain takes ~180 ms) and every
    (layer, rows) command chain is built before a request needs it."""
    x = torch.zeros((max(sizes), npu.K), dtype=torch.bfloat16, device="cuda")
    for rows in sizes:
        for lid in ids:
            seq = rt.kick(lid, shape, x[:rows], 0)
            rt.wait(seq, 0)
            rt.retire(seq, 0)
    torch.cuda.synchronize()
    rt.check()


def _fail(e: Exception, what: str) -> None:
    _State.failed = True
    _logger().error("libstrix: npu prefill off after %s: %s", what, e)


def _cold_after() -> float:
    """Idle seconds after which the NPU may be suspended: 80 % of the
    driver's runtime-PM autosuspend delay (5 s), never when runtime PM is off
    (power/control = on)."""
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


def _wake(n: int) -> None:
    """When the NPU has been idle long enough to be suspended: kicks each
    runtime's wake chain on the current stream (a side stream waits for it
    and retires it, so the GPU never waits) and keeps the sites of the first
    layers, about _WAKE_MS of GPU work at n rows, on the GPU."""
    _State.first_layer = 0
    _State.check_rt = set()
    if _State.keepalive or time.monotonic() - _State.last < _COLD_AFTER:
        return
    for rt, (lid, shape, x) in _State.wake.items():
        bank = _State.bank.get(rt, 0)
        seq = rt.kick(lid, shape, x, bank)
        _State.bank[rt] = (bank + 1) % rt.banks
        with torch.cuda.stream(_State.side):
            rt.wait(seq, bank)
            rt.retire(seq, bank)
        _State.check_rt.add(rt)
    _State.first_layer = math.ceil(_WAKE_MS / (_LAYER_MS_PER_ROW * n))


def _ready(rt, lid: int) -> bool:
    """Whether a site of layer `lid` may use `rt` this step."""
    return rt is not None and not _State.failed and lid >= _State.first_layer


def _rows_ok(x: torch.Tensor) -> bool:
    return (
        x.dim() == 2 and x.shape[1] == npu.K and x.dtype == torch.bfloat16 and x.stride(1) == 1
        and x.is_cuda
    )


def _event():
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


def _checked(rt, seq: int, bank: int) -> bool:
    """After the first kick on `rt` that follows a wake chain: False, with the
    kick retired and the NPU off, when the wake chain has already failed (a
    later failure is caught by the end-of-step check)."""
    if rt not in _State.check_rt:
        return True
    _State.check_rt.discard(rt)
    try:
        rt.check()
        return True
    except RuntimeError as e:
        _fail(e, "a failed wake chain")
        rt.retire(seq, bank)
        return False


def _kick(rt, lid: int, shape: int, x: torch.Tensor, rows: int | None = None) -> tuple[int, int] | None:
    """rt.kick on the runtime's next bank (round robin: with two banks a kick
    does not wait for the previous site's chain on the host), as a `rows`-row
    program when given: (seq, bank), or None (NPU off from now on) when the
    runtime refuses: a chain failed earlier (the end-of-step check then
    raises) or a bank was left unretired."""
    bank = _State.bank.get(rt, 0)
    try:
        seq = rt.kick(lid, shape, x, bank) if rows is None else rt.kick(lid, shape, x, bank, rows=rows)
    except RuntimeError as e:
        _fail(e, "a refused kick")
        return None
    _State.bank[rt] = (bank + 1) % getattr(rt, "banks", 1)
    if not _checked(rt, seq, bank):
        return None
    _count(rt, lid, shape, rows or x.shape[0])
    return seq, bank


def _count(rt, lid: int, shape: int, rows: int) -> None:
    """Adds a kick's chain to the step's expected NPU time (`_adapt`)."""
    panels = getattr(rt, "panels", {}).get((lid, shape), _PANELS)
    rows = -(-rows // npu.ROW_GRANULARITY) * npu.ROW_GRANULARITY
    _State.kicks += 1
    _State.want_ms += panels / _PANELS * (_BUSY_MS[0] + _BUSY_MS[1] * rows)


def split_project(rt, shape: int, lid: int, x: torch.Tensor, w: torch.Tensor, sizes,
                  kind: str = "in", s: int | None = None) -> torch.Tensor | None:
    """x @ w.T for x [n, 2560], w [total, 2560] bf16, the last s rows' first
    min(pitch, total) columns on the NPU chain of layer `lid` and everything
    else on the GPU at the same time (s from `split_rows` unless given); None
    when the NPU would not help (s = 0)."""
    n, total = x.shape[0], w.shape[0]
    pitch = rt.pitch(shape)
    c_npu = min(pitch, total)
    if s is None:
        s = split_rows(n, sizes, c_npu, total, pitch, ratio=_RATIO * _State.slow)
    if s == 0:
        return None
    r = n - s
    kicked = _kick(rt, lid, shape, x[r:])
    if kicked is None:
        return None
    seq, bank = kicked
    _State.rows += s
    _State.sites += 1
    out = torch.empty((n, total), dtype=x.dtype, device=x.device)
    stats = _State.stats
    try:
        ev0 = _event() if stats is not None else None
        if r:
            torch.mm(x[:r], w.t(), out=out[:r])
        if c_npu < total:
            torch.mm(x[r:], w[c_npu:].t(), out=out[r:, c_npu:])
        ev1 = _event() if stats is not None else None
        rt.wait(seq, bank)
        ev2 = _event() if stats is not None else None
        rt.result_into(seq, [(out[r:], 0, c_npu)], bank, wait=False)
    finally:
        rt.retire(seq, bank)
    if stats is not None:
        stats.append({"kind": kind, "layer": lid, "n": n, "npu_rows": s, "ev": (ev0, ev1, ev2, _event())})
    return out


def shared_late(moe, x: torch.Tensor):
    """raon1_mini.shared_late: kicks the shared expert's gate_up for the first
    rows of x on the NPU and returns the function that finishes the expert
    after the routed experts are enqueued; None keeps the GPU path."""
    if not _State.active:
        return None
    lid = _State.sh_ids.get(id(moe))
    rt = _State.rt_in
    if lid is None or not _rows_ok(x) or not _ready(rt, lid - _SHARED_ID) or _State.prog <= 0:
        return None
    return shared_start(rt, lid, moe.shared_experts, x, _State.prog, getattr(rt, "banks", 1))


def shared_start(rt, lid: int, mlp, x: torch.Tensor, rows: int, kicks: int):
    """Kicks `mlp`'s gate_up for x's rows in chunks of `rows` (each a
    `rows`-row program, the last zero-padded; at most `kicks` of them, one per
    bank) on `rt` (layer `lid`, GdnIn) and returns the function that finishes
    the SiTU-GLU MLP: the rows past the chunks' gate_up on the GPU, the waits,
    the epilogues, act and down_proj. None when nothing was kicked."""
    w = mlp.gate_up_proj.weight
    n = x.shape[0]
    chunks = []
    for c in range(min(kicks, -(-n // rows))):
        lo, hi = c * rows, min(n, (c + 1) * rows)
        kicked = _kick(rt, lid, npu.GDN_IN, x[lo:hi], rows=rows)
        if kicked is None:
            break
        chunks.append((lo, hi, *kicked))
    if not chunks:
        return None
    done = chunks[-1][1]
    stats = _State.stats
    ev0 = _event() if stats is not None else None

    def finish() -> torch.Tensor:
        gate_up = torch.empty((n, w.shape[0]), dtype=x.dtype, device=x.device)
        try:
            if done < n:
                torch.mm(x[done:], w.t(), out=gate_up[done:])
            ev1 = _event() if stats is not None else None
            for lo, hi, seq, bank in chunks:
                rt.wait(seq, bank)
                ev2 = _event() if stats is not None else None
                rt.result_into(seq, [(gate_up[lo:hi], 0, w.shape[0])], bank, wait=False)
        finally:
            for _, _, seq, bank in chunks:
                rt.retire(seq, bank)
        if stats is not None:
            stats.append({"kind": "shared", "layer": lid, "n": n, "npu_rows": done, "ev": (ev0, ev1, ev2, _event())})
        return mlp.down_proj(mlp.act_fn(gate_up))[0]

    return finish


def rda_forward(self, hidden_states, positions):
    """Raon1MiniRDA.forward with the in_proj row split (NPU steps only)."""
    if _State.active:
        lid = _State.in_ids.get(id(self))
        if lid is not None and _State.stats is not None and lid < _State.first_layer:
            # stats only: the GPU projection a site of this step replaces, timed
            ev0 = _event()
            proj = torch.mm(hidden_states, self.in_proj.weight.t())
            ev1 = _event()
            _State.stats.append({"kind": "gpu", "layer": lid, "n": hidden_states.shape[0], "npu_rows": 0,
                                 "ev": (ev0, ev1, ev1, ev1)})
            del proj
        if lid is not None and _rows_ok(hidden_states) and _ready(_State.rt_in, lid):
            lin = self.in_proj
            proj = split_project(_State.rt_in, npu.GDN_IN, lid, hidden_states, lin.weight, _SIZES_IN,
                                 s=_State.split)
            if proj is not None:
                given = shared._Given()
                given.out = proj
                self.in_proj = given
                try:
                    return _ORIG["rda"](self, hidden_states, positions)
                finally:
                    self.in_proj = lin
    return _ORIG["rda"](self, hidden_states, positions)


def mlp_forward(self, x):
    """Raon1MiniMLP.forward with the dense layer's gate_up row split (NPU
    steps only; the shared experts go through shared_late)."""
    if _State.active:
        lid = _State.mlp_ids.get(id(self))
        if lid is not None and _rows_ok(x) and _ready(_State.rt_in, lid - _MLP_ID):
            gate_up = split_project(_State.rt_in, npu.GDN_IN, lid, x, self.gate_up_proj.weight, _SIZES_IN, "mlp",
                                    s=_State.split)
            if gate_up is not None:
                return self.down_proj(self.act_fn(gate_up))[0]
    return _ORIG["mlp"](self, x)


def model_forward(self, input_ids, positions, inputs_embeds=None):
    """Raon1MiniModel.forward (the plugin's fused-mHC one when it is on): an
    NPU step for >= STRIX_NPU_MIN_TOKENS rows outside graph capture."""
    n = positions.shape[-1]
    if (
        n >= _MIN_TOKENS
        and not _State.failed
        and not _State.active
        and not torch.cuda.is_current_stream_capturing()
    ):
        _open(self)
        if _runtimes() and not _State.failed:
            return _npu_step(self, input_ids, positions, inputs_embeds)
    return _ORIG["model"](self, input_ids, positions, inputs_embeds)


def _npu_step(model, input_ids, positions, inputs_embeds):
    t0 = time.perf_counter()
    if _STATS:
        _State.stats = []
    for rt in _runtimes():
        rt.take_stats()  # reset the relay counters
    _State.rows = _State.sites = _State.kicks = 0
    _State.want_ms = 0.0
    n = int(positions.shape[-1])
    _State.split, _State.prog = _program_rows(n)
    try:
        _wake(n)
    except RuntimeError as e:
        _fail(e, "a failed wake kick")
        _State.stats = None
        return _ORIG["model"](model, input_ids, positions, inputs_embeds)
    _State.active = True
    try:
        out = _ORIG["model"](model, input_ids, positions, inputs_embeds)
    except BaseException:
        _State.stats = None
        raise
    finally:
        _State.active = False
    # A failed chain still releases the GPU's wait, so its C rows may be
    # garbage: check once the step's work is done and never return such an
    # output (the RDA states of this step have already moved).
    torch.cuda.synchronize()
    for rt in _runtimes():
        try:
            rt.check()
        except RuntimeError as e:
            _fail(e, "a failed NPU chain")
            _State.rt_in = _State.rt_sh = None
            _State.stats = None
            raise
    _State.last = time.monotonic()
    counters = {rt: rt.take_stats() for rt in _runtimes()}
    _adapt(counters.get(_State.rt_in))
    if _State.stats is not None:
        _write_stats(int(positions.shape[-1]), (time.perf_counter() - t0) * 1e3, counters)
    return out


def _program_rows(n: int) -> tuple[int, int]:
    """(split, program) of an n-row step: the in_proj split rows
    (`split_rows` at the current speed factor; the dense MLP uses them too, so
    the step keeps one program), and the program every kick runs: those rows,
    else the largest size that fits (shared expert alone), else 0."""
    s = 0
    if _State.in_ids or _State.mlp_ids:
        pitch = npu.pitch(npu.GDN_IN)
        s = split_rows(n, _SIZES_IN, pitch, 20688, pitch, ratio=_RATIO * _State.slow)
    return s, s or full_rows(n, _SIZES_IN)


def _adapt(v) -> None:
    """Updates _State.slow from the runtime's counters of a step without a
    wake chain: its chains' NPU time over their _BUSY_MS model time (per panel
    and padded row), averaged with the previous factor, in [0.7, 2]."""
    if v is None or _State.kicks == 0 or _State.first_layer:
        return
    i = 3 * npu.GDN_IN
    chains, busy = v[i], v[i + 1] / 1e6
    if chains != _State.kicks or _State.want_ms <= 0:
        return
    f = busy / _State.want_ms
    _State.slow = min(2.0, max(0.7, 0.5 * _State.slow + 0.5 * f))


def _write_stats(n: int, wall_ms: float, counters: dict) -> None:
    sites = []
    for st in _State.stats:
        ev = st.pop("ev")
        st["window_ms"] = round(ev[0].elapsed_time(ev[1]), 3)  # GPU work between the kick and the wait
        st["stall_ms"] = round(ev[1].elapsed_time(ev[2]), 3)  # GPU waiting for the chain
        if len(ev) > 3:
            st["epilogue_ms"] = round(ev[2].elapsed_time(ev[3]), 3)
        sites.append(st)
    rts = {"first_layer": _State.first_layer, "slow": round(_State.slow, 3), "prog": _State.prog,
           "want_ms": round(_State.want_ms, 2)}
    rt = _State.rt_in
    if rt is not None:
        v = counters[rt]
        i = 3 * npu.GDN_IN
        rts["in"] = {"chains": v[i], "busy_ms": v[i + 1] / 1e6, "k2d_ms": v[i + 2] / 1e6}
        rts["counters"] = rt.counters()
    with open(_STATS, "a") as f:
        f.write(json.dumps({"n": n, "wall_ms": round(wall_ms, 2), "runtimes": rts, "sites": sites}) + "\n")
    _State.stats = None


def register() -> None:
    if not enabled():
        return
    try:
        from vllm.models.raon1_mini.amd import model as rm
        from vllm.models.raon1_mini.amd import moe as rmoe
        from vllm.models.raon1_mini.amd import rda
    except ImportError:
        return
    if getattr(rm.Raon1MiniModel, "_strix_npu", False):
        return
    targets()  # a bad STRIX_NPU_RAON fails here, at startup
    from strix_vllm import raon1_mini

    _ORIG["model"] = rm.Raon1MiniModel.forward
    rm.Raon1MiniModel.forward = npu.releases_kv_reserve(model_forward)
    _ORIG["rda"] = rda.Raon1MiniRDA.forward
    rda.Raon1MiniRDA.forward = rda_forward
    _ORIG["mlp"] = rmoe.Raon1MiniMLP.forward
    rmoe.Raon1MiniMLP.forward = mlp_forward
    raon1_mini.shared_late = shared_late
    rm.Raon1MiniModel._strix_npu = True
    _logger().info("libstrix: npu prefill patch installed for Raon-1-mini (STRIX_ENABLE=npu)")
