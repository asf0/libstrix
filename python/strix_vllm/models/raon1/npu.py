# SPDX-License-Identifier: GPL-3.0-only
"""Raon-1-mini prefill with part of its K = 2,560 projections on the XDNA2 NPU.

Auto-enabled where the NPU is usable (npu.unavailable() is None) and
`--gpu-memory-utilization` is at most STRIX_NPU_MAX_UTIL (0.82);
STRIX_ENABLE=npu forces it past both checks, STRIX_DISABLE=npu wins. Steps of
STRIX_NPU_MIN_TOKENS (default 1,024) rows or more, outside graph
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
  kick runs the step's in_proj program (NpuRaon.prog() rows, the last kick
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

The scheduling (the bank round robin, the split and program rows, the wake
chain, the speed factor, the sites' kicks, waits, epilogues and retires) is
torch.classes.strix.NpuRaon (csrc/dispatch/npu_raon.cpp); this module keeps the
weight lookups, the streamed open, the hooks and the JSON stats line.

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
measured NPU time of the previous steps' chains against a per-panel model
(`_adapt`), so a throttled NPU gets fewer rows. STRIX_NPU_STATS=<path> appends one JSON line per NPU step:
per site the rows on each side, the GPU's window before the wait, its stall
at the wait and the epilogue, the runtimes' busy / kick-to-done totals, and
(stats only, extra GPU work) the timed GPU in_proj of the layers a cold step
keeps on the GPU.
"""

from __future__ import annotations

import json
import os
import time
from typing import ClassVar

import strix
import torch

from strix_vllm import disabled, npu

_MIN_TOKENS = int(os.environ.get("STRIX_NPU_MIN_TOKENS") or "1024")
# Row-split runtime (in_proj, dense MLP): NPU row counts near the balance point
# of 2k / 3k / 4k / 8k steps (see split_rows). Shared-expert runtime: as many
# rows of the step as fit.
_SIZES_IN = npu.sizes("896,1664,2496,3968,4672")
_RATIO = float(os.environ.get("STRIX_NPU_SPLIT_RATIO") or "1.0")
_LAT = float(os.environ.get("STRIX_NPU_SPLIT_LAT") or "760")
_STATS = os.environ.get("STRIX_NPU_STATS") or ""
# A suspended NPU (runtime PM, after the driver's autosuspend delay of idle)
# takes ~90-130 ms to run its first chain. A step that finds it idle that long
# kicks a wake chain and keeps the first layers (about STRIX_NPU_WAKE_MS of GPU
# work) on the GPU (NpuRaon).
_WAKE_MS = float(os.environ.get("STRIX_NPU_WAKE_MS") or "140")
_KEEPALIVE_MS = int(os.environ.get("STRIX_NPU_KEEPALIVE_MS") or "2000")
# Layer ids inside the runtime: RDA layer L is L, layer L's dense MLP gate_up
# is _MLP_ID + L, its shared expert's gate_up _SHARED_ID + L.
_MLP_ID = 1000
_SHARED_ID = 2000


def targets(raw: str | None = None) -> frozenset[str]:
    """STRIX_NPU_RAON parsed (default in_proj,shared)."""
    return frozenset(strix._C.npu_raon_targets(raw))


def enabled() -> bool:
    """Auto-enabled where the NPU is usable (or forced with STRIX_ENABLE=npu);
    STRIX_DISABLE=npu turns it off."""
    return not disabled("npu") and (npu.forced() or npu.unavailable() is None)


def split_rows(n: int, sizes, npu_cols: int, total_cols: int, pitch: int,
               ratio: float | None = None, lat: float | None = None) -> int:
    """NPU rows s (one of `sizes`, or 0 for none) of an n-row projection with
    `total_cols` output columns whose first `npu_cols` the NPU computes, with
    a chain of `pitch` columns: the s with the least max(GPU, NPU) + epilogue
    time, if it beats n rows on the GPU (csrc/dispatch/npu_raon.cpp). `ratio`
    and `lat` default to STRIX_NPU_SPLIT_RATIO / STRIX_NPU_SPLIT_LAT."""
    return strix._C.npu_raon_split_rows(n, list(sizes), npu_cols, total_cols, pitch,
                                       _RATIO if ratio is None else ratio, _LAT if lat is None else lat)


def full_rows(n: int, sizes) -> int:
    """The largest of `sizes` that is at most n, or 0."""
    return strix._C.npu_raon_full_rows(n, list(sizes))


class _State:
    opened = False
    failed = False  # the open failed
    rt_in = None  # the GdnIn runtime: RDA in_proj, dense MLP and shared-expert gate_up
    raon = None  # torch.classes.strix.NpuRaon on rt_in
    in_ids: ClassVar[dict[int, int]] = {}  # id(Raon1MiniRDA) -> layer id in rt_in
    mlp_ids: ClassVar[dict[int, int]] = {}  # id(Raon1MiniMLP, dense) -> layer id in rt_in
    sh_ids: ClassVar[dict[int, int]] = {}  # id(Raon1MiniMoE) -> layer id in rt_in
    active = False  # inside an NPU step


_ORIG: dict[str, object] = {}


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.strix_vllm.models.raon1.npu")


def _failed() -> bool:
    return _State.failed or (_State.raon is not None and _State.raon.failed())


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
    from strix_vllm.models.raon1 import mini as raon1_mini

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
        why = npu.util_blocks()
        if why is not None:
            raise RuntimeError(why)
        why = npu.unavailable()
        if why is not None:
            raise RuntimeError(why)
        want = targets()
        ins, shs = _plan(model, want)
        if not ins and not shs:
            raise RuntimeError(f"no bf16 K = {npu.K} projections for STRIX_NPU_RAON={','.join(sorted(want))}")
        pci = npu.pci()
        banks = int(os.environ.get("STRIX_NPU_RAON_BANKS") or ("3" if shs else "1"))
        everything = ins + shs
        # One weight at a time (the open runs in the profile run, whose peak
        # sizes the KV cache).
        rt_in = npu.NpuRuntime.open(
            max(_SIZES_IN), ((lid, npu.GDN_IN, get()) for lid, _, get in everything), pci, banks=banks,
            keepalive_ms=_KEEPALIVE_MS,
        )
        opened.append(rt_in)
        keepalive = _KEEPALIVE_MS > 0 and rt_in.counters() != {}
        _warm(rt_in, npu.GDN_IN, [lid for lid, _, _ in everything], _SIZES_IN)
        pinned = rt_in.pinned_bytes
        # Held through the first step, vLLM's profile run (released when
        # model_forward returns).
        npu.reserve_for_kv_sizing(pinned)
        _State.in_ids = {id(m): lid for lid, m, _ in ins if lid < _MLP_ID}
        _State.mlp_ids = {id(m): lid for lid, m, _ in ins if lid >= _MLP_ID}
        _State.sh_ids = {id(m): lid for lid, m, _ in shs}
        x = torch.zeros((_SIZES_IN[0], npu.K), dtype=torch.bfloat16, device="cuda")
        _State.raon = torch.classes.strix.NpuRaon(
            rt_in.c_rt, list(_SIZES_IN), _RATIO, _LAT, _WAKE_MS, _COLD_AFTER, keepalive,
            bool(_State.in_ids or _State.mlp_ids), everything[0][0], x, bool(_STATS),
        )
        _State.raon.set_fused(npu.fused_epilogue(), False)
        _State.rt_in = rt_in
        log.info(
            "libstrix: npu prefill on (Raon-1-mini): %d RDA in_proj, %d dense MLP gate_up (row split over "
            "%s rows), %d shared experts (at the step's rows, %d banks), from %d tokens, %.2f GiB pinned, "
            "keep-alive %s",
            len(_State.in_ids), len(_State.mlp_ids), ",".join(map(str, _SIZES_IN)), len(_State.sh_ids),
            banks, _MIN_TOKENS, pinned / 2**30, f"{_KEEPALIVE_MS} ms" if keepalive else "off",
        )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        log.warning("libstrix: npu prefill off: %s", e)
        _State.raon = _State.rt_in = None
        npu.close_quietly(*opened)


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


def _ready(lid: int) -> bool:
    """Whether a site of layer `lid` may use the NPU this step."""
    return _State.raon is not None and _State.raon.ready(lid)


def _rows_ok(x: torch.Tensor) -> bool:
    return (
        x.dim() == 2 and x.shape[1] == npu.K and x.dtype == torch.bfloat16 and x.stride(1) == 1
        and x.is_cuda
    )


def shared_late(moe, x: torch.Tensor):
    """raon1_mini.shared_late: kicks the shared expert's gate_up for the first
    rows of x on the NPU and returns the function that finishes the expert
    after the routed experts are enqueued; None keeps the GPU path."""
    if not _State.active:
        return None
    lid = _State.sh_ids.get(id(moe))
    raon = _State.raon
    if lid is None or not _rows_ok(x) or not _ready(lid - _SHARED_ID) or raon.prog() <= 0:
        return None
    return shared_start(raon, lid, moe.shared_experts, x, raon.prog(), raon.banks())


def shared_start(raon, lid: int, mlp, x: torch.Tensor, rows: int, kicks: int):
    """Kicks `mlp`'s gate_up for x's rows in chunks of `rows` (at most `kicks`
    of them, one per bank) and returns the function that finishes the SiTU-GLU
    MLP (the rest of gate_up, the waits and epilogues, act and down_proj).
    None when nothing was kicked."""
    w = mlp.gate_up_proj.weight
    h = raon.shared_start(lid, x, w, rows, kicks)
    if h < 0:
        return None

    def finish() -> torch.Tensor:
        return mlp.down_proj(mlp.act_fn(raon.shared_gate_up(h, x, w)))[0]

    return finish


def rda_forward(self, hidden_states, positions):
    """Raon1MiniRDA.forward with the in_proj row split (NPU steps only)."""
    if _State.active:
        raon = _State.raon
        lid = _State.in_ids.get(id(self))
        if lid is not None and raon.stats_active() and lid < raon.first_layer():
            # stats only: the GPU projection a site of this step replaces, timed
            raon.time_gpu(lid, hidden_states, self.in_proj.weight)
        if lid is not None and _rows_ok(hidden_states) and _ready(lid):
            lin = self.in_proj
            proj = raon.split_project(npu.GDN_IN, lid, hidden_states, lin.weight, list(_SIZES_IN), "in",
                                      raon.split())
            if proj is not None:
                given = npu.Given()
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
        if lid is not None and _rows_ok(x) and _ready(lid - _MLP_ID):
            raon = _State.raon
            gate_up = raon.split_project(npu.GDN_IN, lid, x, self.gate_up_proj.weight, list(_SIZES_IN), "mlp",
                                         raon.split())
            if gate_up is not None:
                return self.down_proj(self.act_fn(gate_up))[0]
    return _ORIG["mlp"](self, x)


def model_forward(self, input_ids, positions, inputs_embeds=None):
    """Raon1MiniModel.forward (the plugin's fused-mHC one when it is on): an
    NPU step for >= STRIX_NPU_MIN_TOKENS rows outside graph capture."""
    n = positions.shape[-1]
    if (
        n >= _MIN_TOKENS
        and not _failed()
        and not _State.active
        and not torch.cuda.is_current_stream_capturing()
    ):
        _open(self)
        if _State.raon is not None and not _failed():
            return _npu_step(self, input_ids, positions, inputs_embeds)
    return _ORIG["model"](self, input_ids, positions, inputs_embeds)


def _npu_step(model, input_ids, positions, inputs_embeds):
    t0 = time.perf_counter()
    raon = _State.raon
    n = int(positions.shape[-1])
    if not raon.step_begin(n):  # the wake kick failed (logged): this step on the GPU
        return _ORIG["model"](model, input_ids, positions, inputs_embeds)
    _State.active = True
    try:
        out = _ORIG["model"](model, input_ids, positions, inputs_embeds)
    except BaseException:
        raon.drop_stats()
        raise
    finally:
        _State.active = False
    # A failed chain still releases the GPU's wait, so its C rows may be
    # garbage: step_end checks once the step's work is done and raises (never
    # returning such an output; the RDA states of this step have already moved).
    try:
        counters = raon.step_end()
    except RuntimeError:
        _State.failed = True
        rt_in = _State.rt_in
        _State.raon = _State.rt_in = None
        # Close the runtime here: a failed chain leaves its DMA engines busy and
        # this step's RDA states have already moved, so nobody reuses it.
        npu.close_quietly(rt_in)
        raise
    if raon.stats_active():
        _write_stats(raon, n, (time.perf_counter() - t0) * 1e3, counters)
    return out


def _write_stats(raon, n: int, wall_ms: float, v: list[int]) -> None:
    sites = []
    for kind, layer, rows, npu_rows, window, stall, epilogue in raon.take_sites():
        sites.append({"kind": kind, "layer": layer, "n": rows, "npu_rows": npu_rows,
                      "window_ms": round(window, 3),  # GPU work between the kick and the wait
                      "stall_ms": round(stall, 3),  # GPU waiting for the chain
                      "epilogue_ms": round(epilogue, 3)})
    rts = {"first_layer": raon.first_layer(), "slow": round(raon.slow(), 3), "prog": raon.prog(),
           "want_ms": round(raon.want_ms(), 2)}
    i = 3 * npu.GDN_IN
    rts["in"] = {"chains": v[i], "busy_ms": v[i + 1] / 1e6, "k2d_ms": v[i + 2] / 1e6}
    rts["counters"] = _State.rt_in.counters()
    with open(_STATS, "a") as f:
        f.write(json.dumps({"n": n, "wall_ms": round(wall_ms, 2), "runtimes": rts, "sites": sites}) + "\n")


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
    from strix_vllm.models.raon1 import mini as raon1_mini

    _ORIG["model"] = rm.Raon1MiniModel.forward
    rm.Raon1MiniModel.forward = npu.releases_kv_reserve(model_forward)
    _ORIG["rda"] = rda.Raon1MiniRDA.forward
    rda.Raon1MiniRDA.forward = rda_forward
    _ORIG["mlp"] = rmoe.Raon1MiniMLP.forward
    rmoe.Raon1MiniMLP.forward = mlp_forward
    raon1_mini.shared_late = shared_late
    rm.Raon1MiniModel._strix_npu = True
    _logger().info(
        "libstrix: npu prefill patch installed for Raon-1-mini (%s)",
        "STRIX_ENABLE=npu" if npu.forced() else f"{npu.DEVICE} found",
    )
