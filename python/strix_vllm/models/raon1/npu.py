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
  gate_up, row split like in_proj (native bf16 or CT packed via `panel_tee`).
* **Attention o_proj** (`STRIX_NPU_RAON_OPROJ=1`, off by default): all 25
  layers' `self_attn.o_proj` (2,560 x 5,120 = 2 x 2,560, exact 0-pad 2-chunk
  fit) via 2-chunk row split on a high-priority side stream with fused 2-chunk
  epilogue (BF16 or CT W8A16/W4A16, streamed on the fly without permanent
  bf16 panels).

STRIX_NPU_RAON picks `in_proj`, `shared`, and `mlp` (default `in_proj,shared`).
STRIX_NPU_RAON_FREE_PANELS (default `1`) releases temporary CT `.npu_panel`
bf16 tensors right after `NpuRuntime.open()` succeeds (shared-expert panels are
always released), saving ~2 GiB of VRAM on compressed-tensors checkpoints.
MLA projections other than `o_proj`, the router, and the mHC residual stay on
the GPU.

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
# is _MLP_ID + L, its shared expert's gate_up _SHARED_ID + L, and opt-in
# self_attn.o_proj's two K = 2,560 chunks are _OPROJ_ID + 2*L and + 2*L + 1.
_MLP_ID = 1000
_SHARED_ID = 2000
_OPROJ_ID = 3000


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def free_panels_enabled() -> bool:
    """Whether temporary CT `.npu_panel` bf16 tensors for split sites (`in_proj`,
    `mlp`) are freed right after `NpuRuntime.open()` succeeds (default True;
    `STRIX_NPU_RAON_FREE_PANELS=0` keeps legacy `.npu_panel` for A/B). Shared
    expert panels are always freed after open."""
    return _env_flag("STRIX_NPU_RAON_FREE_PANELS", True)


def oproj_enabled() -> bool:
    """Whether opt-in `self_attn.o_proj` 2-chunk NPU offload is enabled
    (`STRIX_NPU_RAON_OPROJ=1`, default False)."""
    return _env_flag("STRIX_NPU_RAON_OPROJ", False)


def hadamard_mode(raw: str | None = None) -> int:
    """Parse ``STRIX_NPU_RAON_HADAMARD`` (`1`=hadamard128 [default], `2`=rht2_bf16, `0`=off)."""
    return npu.parse_hadamard_mode("STRIX_NPU_RAON_HADAMARD", raw, default=1)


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
    rt_in = None  # the GdnIn runtime: RDA in_proj, dense MLP, shared-expert gate_up, opt-in o_proj
    raon = None  # torch.classes.strix.NpuRaon on rt_in
    in_ids: ClassVar[dict[int, int]] = {}  # id(Raon1MiniRDA) -> layer id in rt_in
    mlp_ids: ClassVar[dict[int, int]] = {}  # id(Raon1MiniMLP, dense) -> layer id in rt_in
    sh_ids: ClassVar[dict[int, int]] = {}  # id(Raon1MiniMoE) -> layer id in rt_in
    in_meta: ClassVar[dict[int, tuple]] = {}  # lid -> (total, c_npu, children_or_None, pad, kind_or_None)
    mlp_meta: ClassVar[dict[int, tuple]] = {}  # lid -> (total, c_npu, kind_or_None)
    sh_cols: ClassVar[dict[int, int]] = {}  # lid -> gate_up output columns
    oproj_info: ClassVar[dict[int, tuple[int, int, int, str]]] = {}  # id(o_proj) -> (lid0, layer_idx, n_out, kind)
    side_stream: ClassVar[object] = None  # torch.cuda.Stream(priority=-1) for panel-free split / o_proj
    fused_ok: ClassVar[bool] = False
    hadamard: ClassVar[int] = 0
    py_bank: ClassVar[int] = 0
    py_sites: ClassVar[list] = []
    active = False  # inside an NPU step


_ORIG: dict[str, object] = {}


def _logger():
    from vllm.logger import init_logger

    return init_logger("vllm.strix_vllm.models.raon1.npu")


def _failed() -> bool:
    return _State.failed or (_State.raon is not None and _State.raon.failed())


def _panel(lin) -> torch.Tensor | None:
    """The NPU weight of a projection: its bf16 panel when the module carries
    one (compressed-tensors checkpoints — built at load from the packed
    tensors by panel_tee/finalize_panels), else its plain .weight (the native
    release's fused projections are already bf16 [n, 2560])."""
    p = getattr(lin, "npu_panel", None)
    return p if p is not None else getattr(lin, "weight", None)


def _bf16_k(lin) -> torch.Tensor | None:
    """A linear's weight when the NPU can take it: bf16 [n, 2560], no bias."""
    w = _panel(lin)
    if w is None or w.dtype != torch.bfloat16 or w.dim() != 2 or w.shape[1] != npu.K:
        return None
    if getattr(lin, "bias", None) is not None:
        return None
    return w


def _dequant_packed(packed: torch.Tensor, scale: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """One packed CT projection -> its bf16 [N, K] panel rows.

    Both checkpoint formats are symmetric zero-point, derived from the tensor
    shapes: W4 = packed int32 [N, K/8] (element k in word k//8, byte (k%8)//2,
    low nibble for even k, stored q + 8) with scale bf16 [N, K/32]; W8 = packed
    int32 [N, K/4] (one int8 per byte, stored byte - 128) with scale bf16
    [N, K/128]. Every product is rounded once to bf16 — the same per-product
    rounding the GPU paths apply to these weights.
    """
    n, k = (int(v) for v in shape.tolist())
    bits = 32 * packed.shape[1] // k
    group = k // scale.shape[1]
    w = packed.contiguous().view(torch.uint8).reshape(n, packed.shape[1] * 4)
    if bits == 4:
        lo = (w & 0xF).to(torch.int16)
        hi = (w >> 4).to(torch.int16)
        q = torch.stack([lo, hi], dim=-1).reshape(n, k).to(torch.float32) - 8.0
    elif bits == 8:
        q = w.to(torch.float32) - 128.0
    else:
        raise RuntimeError(f"NPU panel: unsupported packed width {tuple(packed.shape)} for K={k}")
    s = scale.to(torch.float32).repeat_interleave(group, dim=1)
    return (q * s).to(torch.bfloat16)


_PANEL_PROJS = ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj", "rda_w_proj")
_SHARED_PROJS = ("gate_proj", "up_proj")


def _model_layers(model):
    layers = getattr(model, "layers", None)
    if layers is None:
        inner = getattr(model, "model", None)
        layers = getattr(inner, "layers", ()) if inner is not None else ()
    return layers


def _clear_panels(model) -> int:
    """Release any `.npu_panel` bf16 tensors attached to CT modules (e.g. when
    `_open()` fails or NPU is blocked), so panel VRAM is never leaked."""
    cleared = 0
    for layer in _model_layers(model):
        in_proj = getattr(getattr(layer, "self_attn", None), "in_proj", None)
        if in_proj is not None and hasattr(in_proj, "npu_panel"):
            delattr(in_proj, "npu_panel")
            cleared += 1
        sh = getattr(getattr(layer, "moe", None), "shared_experts", None)
        gu = getattr(sh, "gate_up_proj", None) if sh is not None else None
        if gu is not None and hasattr(gu, "npu_panel"):
            delattr(gu, "npu_panel")
            cleared += 1
        mlp_gu = getattr(getattr(layer, "mlp", None), "gate_up_proj", None)
        if mlp_gu is not None and hasattr(mlp_gu, "npu_panel"):
            delattr(mlp_gu, "npu_panel")
            cleared += 1
    if cleared and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cleared


def _free_panels_after_open(model, free_split: bool = True) -> tuple[int, int]:
    """Release temporary CT `.npu_panel` bf16 tensors right after
    `NpuRuntime.open()` has packed them into NPU pinned panels.

    Shared-expert `gate_up_proj.npu_panel` is always freed (the NPU takes all
    rows up to `prog * banks` and any overflow runs on `mlp.gate_up_proj`).
    When `free_split` is True (`STRIX_NPU_RAON_FREE_PANELS=1`, default),
    `in_proj.npu_panel` and dense `mlp.gate_up_proj.npu_panel` are freed as
    well, saving ~2.0 GiB of bf16 VRAM on CT checkpoints.
    """
    freed = 0
    nbytes = 0
    for layer in _model_layers(model):
        sh = getattr(getattr(layer, "moe", None), "shared_experts", None)
        gu = getattr(sh, "gate_up_proj", None) if sh is not None else None
        if gu is not None and hasattr(gu, "npu_panel"):
            p = gu.npu_panel
            if isinstance(p, torch.Tensor):
                nbytes += p.numel() * p.element_size()
            delattr(gu, "npu_panel")
            freed += 1
        if free_split:
            in_proj = getattr(getattr(layer, "self_attn", None), "in_proj", None)
            if in_proj is not None and hasattr(in_proj, "npu_panel"):
                p = in_proj.npu_panel
                if isinstance(p, torch.Tensor):
                    nbytes += p.numel() * p.element_size()
                delattr(in_proj, "npu_panel")
                freed += 1
            mlp_gu = getattr(getattr(layer, "mlp", None), "gate_up_proj", None)
            if mlp_gu is not None and hasattr(mlp_gu, "npu_panel"):
                p = mlp_gu.npu_panel
                if isinstance(p, torch.Tensor):
                    nbytes += p.numel() * p.element_size()
                delattr(mlp_gu, "npu_panel")
                freed += 1
    if freed and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return freed, nbytes


def panel_tee(model, weights):
    """Wrap the load_weights tensor stream, collecting the raw CT projection
    tensors the NPU panels are built from. Returns None when no panel is
    needed (native bf16 projections, NPU disabled, or GPU_UTIL > MAX_UTIL);
    the generator must be fully consumed by the loader, then
    finalize_panels(model, tee) attaches the built panels. Panel memory is
    allocated during model load, inside the profile run that sizes the KV
    cache (and released right after `NpuRuntime.open()` when
    `STRIX_NPU_RAON_FREE_PANELS=1`).
    """
    if npu.util_blocks() is not None:
        return None
    from strix_vllm.models.raon1 import mini as raon1_mini

    layers = model.model.layers
    want = targets()
    shared_ok = "moe" in raon1_mini._FORK

    def want_in(layer) -> bool:
        in_proj = getattr(layer.self_attn, "in_proj", None)
        return (
            "in_proj" in want
            and getattr(layer, "is_rda", False)
            and type(in_proj).__name__ == "RaonCTInProj"
            and _bf16_k(in_proj) is None
        )

    def want_shared(layer) -> bool:
        moe = getattr(layer, "moe", None)
        sh = getattr(moe, "shared_experts", None) if moe is not None else None
        gu = getattr(sh, "gate_up_proj", None) if sh is not None else None
        return (
            "shared" in want
            and shared_ok
            and getattr(layer, "is_moe", False)
            and gu is not None
            and _bf16_k(gu) is None
        )

    def want_mlp(layer) -> bool:
        mlp = getattr(layer, "mlp", None)
        gu = getattr(mlp, "gate_up_proj", None) if mlp is not None else None
        return (
            "mlp" in want
            and not getattr(layer, "is_moe", True)
            and gu is not None
            and _bf16_k(gu) is None
        )

    names: dict[str, tuple] = {}
    for idx, layer in enumerate(layers):
        base = f"model.layers.{idx}"
        if want_in(layer):
            for proj in _PANEL_PROJS:
                for suffix in ("weight", "weight_packed", "weight_scale", "weight_shape"):
                    names[f"{base}.self_attn.{proj}.{suffix}"] = ("in", idx, proj, suffix)
        if want_shared(layer):
            for proj in _SHARED_PROJS:
                for suffix in ("weight", "weight_packed", "weight_scale", "weight_shape"):
                    names[f"{base}.moe.shared_experts.{proj}.{suffix}"] = ("sh", idx, proj, suffix)
        if want_mlp(layer):
            for proj in _SHARED_PROJS:
                for suffix in ("weight", "weight_packed", "weight_scale", "weight_shape"):
                    names[f"{base}.mlp.{proj}.{suffix}"] = ("mlp", idx, proj, suffix)
    if not names:
        return None

    class _Tee:
        def __init__(self):
            self.acc: dict[tuple, dict] = {}
            self.names = names

        def __iter__(self):
            for name, tensor in weights:
                t = names.get(name)
                if t is not None:
                    kind, idx, proj, suffix = t
                    self.acc.setdefault((kind, idx), {}).setdefault(proj, {})[suffix] = tensor
                yield name, tensor

    return _Tee()


def finalize_panels(model, tee) -> int:
    """Cat the collected rows into fused bf16 panels and attach them as
    `.npu_panel` on the in_proj shims / shared and dense MLP gate_up
    projections. Returns the number of panels built."""
    if tee is None:
        return 0
    layers = model.model.layers
    dev = next(model.parameters()).device  # the loader yields CPU tensors
    if dev.type == "meta":
        tee.acc.clear()
        return 0
    built = 0
    gib = 0.0
    try:
        for (kind, idx), projs in tee.acc.items():
            layer = layers[idx]
            order = _PANEL_PROJS if kind == "in" else _SHARED_PROJS
            rows = []
            for proj in order:
                d = projs.get(proj, {})
                w = d.get("weight")
                if w is not None and w.dtype == torch.bfloat16 and w.dim() == 2:
                    rows.append(w)
                elif "weight_packed" in d and "weight_scale" in d and "weight_shape" in d:
                    rows.append(_dequant_packed(d["weight_packed"], d["weight_scale"], d["weight_shape"]))
                else:
                    rows = None
                    break
            if not rows:
                continue
            panel = torch.cat(rows, dim=0).to(dev)
            if kind == "in":
                in_proj = layer.self_attn.in_proj
                pad = getattr(in_proj, "pad", 0)
                if pad:
                    panel = torch.cat([panel, panel.new_zeros(pad, panel.shape[1])], dim=0)
                in_proj.npu_panel = panel.contiguous()
            elif kind == "mlp":
                layer.mlp.gate_up_proj.npu_panel = panel.contiguous()
            else:
                layer.moe.shared_experts.gate_up_proj.npu_panel = panel.contiguous()
            built += 1
            gib += panel.numel() * panel.element_size() / 2**30
    finally:
        tee.acc.clear()
    if built:
        _logger().info(
            "libstrix: npu panels built from packed CT weights: %d panels, %.2f GiB bf16",
            built, gib,
        )
    return built


def _oproj_spec(mod) -> tuple[int, int, str] | None:
    """(n_out, k_in, kind) when `mod` is an eligible 2-chunk `o_proj`
    (`k_in == 2 * npu.K`, `n_out <= pitch(GDN_IN)`, no bias): supports BF16,
    CT W8A16 (`npu.w8_packed_params`), and CT W4A16 (`npu.w4_packed_params`)."""
    if mod is None or getattr(mod, "bias", None) is not None:
        return None
    gdn_pitch = npu.pitch(npu.GDN_IN)
    p8 = npu.w8_packed_params(mod)
    if p8 is not None:
        w_q, _w_s, gs = p8
        n_out, k_in = int(w_q.shape[0]), int(w_q.shape[1])
        if k_in == 2 * npu.K and 0 < n_out <= gdn_pitch:
            return n_out, k_in, f"ct_w8g{gs}"
        return None
    p4 = npu.w4_packed_params(mod)
    if p4 is not None:
        w_q, _w_s, gs = p4
        n_out, k_in = int(w_q.shape[0]), int(w_q.shape[1]) * 2
        if k_in == 2 * npu.K and 0 < n_out <= gdn_pitch:
            return n_out, k_in, f"ct_w4g{gs}"
        return None
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.dim() == 2 and w.dtype == torch.bfloat16:
        n_out, k_in = int(w.shape[0]), int(w.shape[1])
        if k_in == 2 * npu.K and 0 < n_out <= gdn_pitch:
            return n_out, k_in, "bf16"
    return None


def _oproj_weight_chunks(mod, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice `o_proj` (`[n_out, 2*K]`) into two exact 0-pad `[n_out, K]`
    contiguous bf16 K-chunks on the fly without retaining a full bf16 panel."""
    k = npu.K
    if kind == "bf16":
        w = mod.weight.detach()
        return w[:, :k].contiguous(), w[:, k : 2 * k].contiguous()
    if kind.startswith("ct_w8g"):
        p8 = npu.w8_packed_params(mod)
        if p8 is None:
            raise ValueError("o_proj does not carry CT W8A16 packed parameters")
        w_q, w_s, gs = p8
        if gs == 0:
            w0 = npu.dequant_w8_rows(w_q[:, :k].contiguous(), w_s, 0)
            w1 = npu.dequant_w8_rows(w_q[:, k : 2 * k].contiguous(), w_s, 0)
            return w0, w1
        if k % gs == 0:
            gh = k // gs
            w0 = npu.dequant_w8_rows(w_q[:, :k].contiguous(), w_s[:, :gh].contiguous(), gs)
            w1 = npu.dequant_w8_rows(w_q[:, k : 2 * k].contiguous(), w_s[:, gh : 2 * gh].contiguous(), gs)
            return w0, w1
        full = npu.dequant_w8_rows(w_q, w_s, gs)
        return full[:, :k].contiguous(), full[:, k : 2 * k].contiguous()
    if kind.startswith("ct_w4g"):
        p4 = npu.w4_packed_params(mod)
        if p4 is None:
            raise ValueError("o_proj does not carry CT W4A16 packed parameters")
        w_q, w_s, gs = p4
        hq = k // 2
        if gs == 0:
            w0 = npu.dequant_w4_rows(w_q[:, :hq].contiguous(), w_s, 0)
            w1 = npu.dequant_w4_rows(w_q[:, hq : 2 * hq].contiguous(), w_s, 0)
            return w0, w1
        if k % gs == 0:
            gh = k // gs
            w0 = npu.dequant_w4_rows(w_q[:, :hq].contiguous(), w_s[:, :gh].contiguous(), gs)
            w1 = npu.dequant_w4_rows(w_q[:, hq : 2 * hq].contiguous(), w_s[:, gh : 2 * gh].contiguous(), gs)
            return w0, w1
        full = npu.dequant_w4_rows(w_q, w_s, gs)
        return full[:, :k].contiguous(), full[:, k : 2 * k].contiguous()
    raise ValueError(f"unsupported o_proj weight kind {kind!r}")


def _child_out_and_kind(mod) -> tuple[int, str | None] | None:
    spec = npu.linear_spec(mod)
    if spec is not None:
        return spec[0], spec[2]
    for attr in ("output_size_per_partition", "output_size"):
        v = getattr(mod, attr, None)
        if isinstance(v, int) and v > 0:
            return v, None
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.dim() == 2:
        return int(w.shape[0]), ("bf16" if w.dtype == torch.bfloat16 else None)
    return None


def _ct_in_proj_children(lin, total: int) -> tuple[list[tuple[object, int, int, str | None]] | None, int]:
    """Column layout `[(child, c0, c1, kind), ...]` and `pad` for `RaonCTInProj`
    (or any 7-child compatible shim); `(None, 0)` for single-module linears."""
    if not all(hasattr(lin, name) for name in _PANEL_PROJS):
        return None, 0
    pad = int(getattr(lin, "pad", 0) or 0)
    children: list[tuple[object, int, int, str | None]] = []
    col = 0
    for name in _PANEL_PROJS:
        child = getattr(lin, name)
        info = _child_out_and_kind(child)
        if info is None:
            return None, 0
        n_child, kind = info
        children.append((child, col, col + n_child, kind))
        col += n_child
    if col + pad != total:
        return None, 0
    return children, pad


def _plan(model, want: frozenset[str]):
    """(split entries, shared entries, o_proj entries) of the model without
    retaining strong references to `.npu_panel` weights."""
    from strix_vllm.models.raon1 import mini as raon1_mini

    gdn_pitch = npu.pitch(npu.GDN_IN)
    ins, shs, oproj = [], [], []
    shared_ok = "moe" in raon1_mini._FORK  # the plugin's moe_forward reads shared_late
    use_oproj = oproj_enabled()
    for idx, layer in enumerate(model.layers):
        if "in_proj" in want and getattr(layer, "is_rda", False):
            lin = getattr(layer.self_attn, "in_proj", None)
            w = _bf16_k(lin)
            if w is not None:
                total = int(w.shape[0])
                c_npu = min(gdn_pitch, total)
                ins.append((idx, layer.self_attn, lin, total, c_npu, False))
        if "mlp" in want and not getattr(layer, "is_moe", True):
            lin = getattr(getattr(layer, "mlp", None), "gate_up_proj", None)
            w = _bf16_k(lin)
            if w is not None:
                total = int(w.shape[0])
                c_npu = min(gdn_pitch, total)
                ins.append((_MLP_ID + idx, layer.mlp, lin, total, c_npu, True))
        if "shared" in want and shared_ok and getattr(layer, "is_moe", False):
            sh = getattr(layer.moe, "shared_experts", None)
            lin = getattr(sh, "gate_up_proj", None) if sh is not None else None
            w = _bf16_k(lin)
            if w is not None and w.shape[0] <= gdn_pitch:
                shs.append((_SHARED_ID + idx, layer.moe, lin, int(w.shape[0])))
        if use_oproj:
            sa = getattr(layer, "self_attn", None)
            op = getattr(sa, "o_proj", None) if sa is not None else None
            spec = _oproj_spec(op)
            if spec is not None:
                n_out, _k_in, kind = spec
                oproj.append((_OPROJ_ID + 2 * idx, idx, op, n_out, kind))
    return ins, shs, oproj


def _iter_open_weights(ins, shs, oproj, gdn_pitch: int, had_mode: int = 0):
    """Yield `(lid, npu.GDN_IN, bf16_weight)` one tensor at a time so peak
    open memory stays bounded and `.npu_panel` has no retained closure refs."""
    for lid, _mod, lin, _total, _c_npu, _is_mlp in ins:
        w = _panel(lin)[:gdn_pitch]
        yield (lid, npu.GDN_IN, npu.rotate_bf16(w, had_mode) if had_mode else w)
    for lid, _moe, lin, _out_cols in shs:
        w = _panel(lin)
        yield (lid, npu.GDN_IN, npu.rotate_bf16(w, had_mode) if had_mode else w)
    for lid0, _idx, op, _n_out, kind in oproj:
        w0, w1 = _oproj_weight_chunks(op, kind)
        yield (lid0, npu.GDN_IN, npu.rotate_bf16(w0, had_mode) if had_mode else w0)
        del w0
        yield (lid0 + 1, npu.GDN_IN, npu.rotate_bf16(w1, had_mode) if had_mode else w1)
        del w1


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
        ins, shs, oproj = _plan(model, want)
        if not ins and not shs and not oproj:
            raise RuntimeError(f"no bf16 K = {npu.K} projections for STRIX_NPU_RAON={','.join(sorted(want))}")
        pci = npu.pci()
        default_banks = "3" if shs else ("2" if oproj else "1")
        banks = int(os.environ.get("STRIX_NPU_RAON_BANKS") or default_banks)
        gdn_pitch = npu.pitch(npu.GDN_IN)

        # Capture module metadata before freeing `.npu_panel` tensors.
        in_meta: dict[int, tuple] = {}
        mlp_meta: dict[int, tuple] = {}
        for lid, _mod, lin, total, c_npu, is_mlp in ins:
            if is_mlp:
                spec = npu.linear_spec(lin)
                mlp_meta[lid] = (total, c_npu, spec[2] if spec is not None else None)
            else:
                children, pad = _ct_in_proj_children(lin, total)
                spec = npu.linear_spec(lin) if children is None else None
                in_meta[lid] = (total, c_npu, children, pad, spec[2] if spec is not None else None)
        sh_cols = {lid: out_cols for lid, _moe, _lin, out_cols in shs}

        # One weight at a time (the open runs in the profile run, whose peak
        # sizes the KV cache).
        had_mode = npu.resolve_hadamard(hadamard_mode(), npu.K)
        rt_in = npu.NpuRuntime.open(
            max(_SIZES_IN), _iter_open_weights(ins, shs, oproj, gdn_pitch, had_mode), pci, banks=banks,
            keepalive_ms=_KEEPALIVE_MS,
        )
        opened.append(rt_in)
        # Release temporary CT `.npu_panel` bf16 VRAM right after open succeeds
        # (before warm-up and KV reservation so the freed ~2 GiB is returned to
        # vLLM's KV cache budget).
        freed_panels, freed_bytes = _free_panels_after_open(model, free_split=free_panels_enabled())
        keepalive = _KEEPALIVE_MS > 0 and rt_in.counters() != {}
        warm_ids = [lid for lid, *_ in ins] + [lid for lid, *_ in shs]
        for lid0, *_ in oproj:
            warm_ids.append(lid0)
            warm_ids.append(lid0 + 1)
        _warm(rt_in, npu.GDN_IN, warm_ids, _SIZES_IN)
        pinned = rt_in.pinned_bytes
        # Held through the first step, vLLM's profile run (released when
        # model_forward returns).
        npu.reserve_for_kv_sizing(pinned)
        _State.in_ids = {id(m): lid for lid, m, _lin, _t, _c, is_mlp in ins if not is_mlp}
        _State.mlp_ids = {id(m): lid for lid, m, _lin, _t, _c, is_mlp in ins if is_mlp}
        _State.sh_ids = {id(m): lid for lid, m, _lin, _oc in shs}
        _State.in_meta = in_meta
        _State.mlp_meta = mlp_meta
        _State.sh_cols = sh_cols
        _State.oproj_info = {}
        _State.py_bank = 0
        _State.py_sites = []
        x = torch.zeros((_SIZES_IN[0], npu.K), dtype=torch.bfloat16, device="cuda")
        _State.side_stream = torch.cuda.Stream(priority=-1) if x.is_cuda else None
        dev_str = "cuda" if x.is_cuda else "cpu"
        _State.fused_ok = (
            npu.fused_epilogue()
            and hasattr(strix._C, "npu_epilogue_fused_ok")
            and bool(strix._C.npu_epilogue_fused_ok(dev_str))
        )
        _State.hadamard = had_mode
        _State.raon = torch.classes.strix.NpuRaon(
            rt_in.c_rt, list(_SIZES_IN), _RATIO, _LAT, _WAKE_MS, _COLD_AFTER, keepalive,
            bool(_State.in_ids or _State.mlp_ids), warm_ids[0], x, bool(_STATS),
        )
        _State.raon.set_fused(npu.fused_epilogue(), False)
        _State.rt_in = rt_in
        for lid0, idx, op, n_out, kind in oproj:
            _State.oproj_info[id(op)] = (lid0, idx, n_out, kind)
            if getattr(op, "_strix_oproj_orig", None) is None:
                orig = op.forward
                op._strix_oproj_orig = orig
                op.forward = _wrap_oproj(op, orig)
        log.info(
            "libstrix: npu prefill on (Raon-1-mini): %d RDA in_proj, %d dense MLP gate_up (row split over "
            "%s rows), %d shared experts (at the step's rows, %d banks), from %d tokens, hadamard=%d, "
            "%.2f GiB pinned, keep-alive %s",
            len(_State.in_ids), len(_State.mlp_ids), ",".join(map(str, _SIZES_IN)), len(_State.sh_ids),
            banks, _MIN_TOKENS, had_mode, pinned / 2**30, f"{_KEEPALIVE_MS} ms" if keepalive else "off",
        )
        if freed_panels:
            log.info(
                "libstrix: npu freed %d temporary CT bf16 panels (%.2f GiB VRAM)",
                freed_panels, freed_bytes / 2**30,
            )
        if oproj:
            log.info(
                "libstrix: npu o_proj offload on (STRIX_NPU_RAON_OPROJ=1): %d layers (2-chunk K=%d, "
                "fused_epi=%s)",
                len(oproj), npu.K, _State.fused_ok,
            )
    except Exception as e:  # noqa: BLE001
        _State.failed = True
        log.warning("libstrix: npu prefill off: %s", e)
        _State.raon = _State.rt_in = _State.side_stream = None
        _State.in_ids = {}
        _State.mlp_ids = {}
        _State.sh_ids = {}
        _State.in_meta = {}
        _State.mlp_meta = {}
        _State.sh_cols = {}
        _State.oproj_info = {}
        _State.fused_ok = False
        _State.py_sites = []
        npu.close_quietly(*opened)
        _clear_panels(model)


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


def _oproj_rows_ok(x: torch.Tensor) -> bool:
    return (
        x.dim() == 2 and x.shape[1] == 2 * npu.K and x.dtype == torch.bfloat16 and x.stride(1) == 1
        and x.is_cuda
    )


def _next_bank(rt: npu.NpuRuntime) -> int:
    bank = _State.py_bank % rt.banks
    _State.py_bank = (bank + 1) % rt.banks
    return bank


def _abort_bank(rt, seq: int, bank: int, waited: bool = False) -> None:
    if rt is None:
        return
    if not waited:
        try:
            rt.wait(seq, bank)
        except Exception:  # noqa: BLE001, S110
            pass
    try:
        rt.retire(seq, bank)
    except Exception:  # noqa: BLE001, S110
        pass


def _cuda_event() -> torch.cuda.Event:
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


def _shared_out_cols(lin, lid: int) -> int | None:
    out_cols = _State.sh_cols.get(lid)
    if out_cols is not None:
        return out_cols
    rt = _State.rt_in
    if rt is not None and (lid, npu.GDN_IN) in rt.live:
        return int(rt.live[(lid, npu.GDN_IN)])
    spec = npu.linear_spec(lin)
    if spec is not None:
        return spec[0]
    sizes = getattr(lin, "output_sizes", None)
    if sizes:
        return int(sum(sizes))
    w = getattr(lin, "weight", None)
    if isinstance(w, torch.Tensor) and w.dim() == 2:
        return int(w.shape[0])
    return None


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
    lin = mlp.gate_up_proj
    w = _panel(lin)
    had = _State.hadamard
    if w is not None:
        x_kick = npu.rotate_bf16(x, had) if had else x
        h = raon.shared_start(lid, x_kick, w, rows, kicks)
        if h < 0:
            return None

        def finish() -> torch.Tensor:
            return mlp.down_proj(mlp.act_fn(raon.shared_gate_up(h, x, w)))[0]

        return finish

    # Panel-free CT path: `.npu_panel` was freed after `_open()`.
    # NpuRaon::shared_start ignores `w` and NpuRaon::shared_gate_up only reads
    # `w.size(0)` whenever every row of `x_npu` was kicked (`sk.done == sk.n`).
    # Any overflow rows past `rows * kicks` run through `mlp.gate_up_proj`.
    out_cols = _shared_out_cols(lin, lid)
    if out_cols is None or out_cols <= 0:
        return None
    n = int(x.shape[0])
    n_npu = min(n, rows * kicks)
    if n_npu <= 0:
        return None
    x_npu = x[:n_npu]
    x_kick = npu.rotate_bf16(x_npu, had) if had else x_npu
    w_dummy = torch.empty((out_cols, 0), dtype=x.dtype, device=x.device)
    h = raon.shared_start(lid, x_kick, w_dummy, rows, kicks)
    if h < 0:
        return None
    partial_fail = raon.failed()

    def finish_panel_free() -> torch.Tensor:
        if partial_fail:
            w_zero = torch.zeros((out_cols, int(x.shape[1])), dtype=x.dtype, device=x.device)
            raon.shared_gate_up(h, x_npu, w_zero)
            del w_zero
            return mlp(x)
        gu_npu = raon.shared_gate_up(h, x_npu, w_dummy)
        if n_npu < n:
            gu_tail = lin(x[n_npu:])[0]
            gate_up = torch.cat([gu_npu, gu_tail], dim=0)
        else:
            gate_up = gu_npu
        return mlp.down_proj(mlp.act_fn(gate_up))[0]

    return finish_panel_free


def _run_ct_in_proj_gpu(
    children: list[tuple[object, int, int, str | None]],
    pad: int,
    total: int,
    c_npu: int,
    x: torch.Tensor,
    r: int,
    out: torch.Tensor,
) -> None:
    """Compute GPU rows `[0:r]` and trailing columns `[c_npu:total]` for a
    `RaonCTInProj` shim without keeping a permanent bf16 panel."""
    for child, c0, c1, kind in children:
        if c1 <= c_npu:
            if r > 0:
                out[:r, c0:c1].copy_(child(x[:r])[0])
        elif c0 >= c_npu:
            out[:, c0:c1].copy_(child(x)[0])
        else:
            split_off = c_npu - c0
            if kind is not None and getattr(child, "bias", None) is None:
                if r > 0:
                    w_bf16 = child.weight if kind == "bf16" else npu.extract_bf16_rows(child, kind)
                    torch.mm(x[:r], w_bf16.t(), out=out[:r, c0:c1])
                    torch.mm(x[r:], w_bf16[split_off:].t(), out=out[r:, c_npu:c1])
                    if kind != "bf16":
                        del w_bf16
                else:
                    w_tail = (
                        child.weight[split_off:]
                        if kind == "bf16"
                        else npu.extract_bf16_rows(child, kind, split_off)
                    )
                    torch.mm(x[r:], w_tail.t(), out=out[r:, c_npu:c1])
                    if kind != "bf16":
                        del w_tail
            else:
                if r > 0:
                    out[:r, c0:c1].copy_(child(x[:r])[0])
                out[r:, c_npu:c1].copy_(child(x[r:])[0][:, split_off:])
    if pad:
        out[:, total - pad :].zero_()


def _run_single_lin_gpu(
    lin,
    kind: str | None,
    total: int,
    c_npu: int,
    x: torch.Tensor,
    r: int,
    out: torch.Tensor,
) -> None:
    """Compute GPU rows `[0:r]` and trailing columns `[c_npu:total]` for a
    single linear module (e.g. dense `mlp.gate_up_proj`) without a permanent
    bf16 panel."""
    if r > 0:
        out[:r].copy_(lin(x[:r])[0])
    if c_npu < total:
        if kind is not None and getattr(lin, "bias", None) is None:
            w_tail = (
                lin.weight[c_npu:total]
                if kind == "bf16"
                else npu.extract_bf16_rows(lin, kind, c_npu, total)
            )
            torch.mm(x[r:], w_tail.t(), out=out[r:, c_npu:])
            if kind != "bf16":
                del w_tail
        else:
            out[r:, c_npu:].copy_(lin(x[r:])[0][:, c_npu:])


def _split_project_ct(
    raon,
    lid: int,
    lin,
    x: torch.Tensor,
    total: int,
    c_npu: int,
    s: int,
    kind_label: str,
    children=None,
    pad: int = 0,
    lin_kind: str | None = None,
    w_bf16: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Panel-free row+column split for CT `in_proj` and dense `mlp` (and BF16
    when NPU Hadamard rotation is active): kicks the last `s` rows' first
    `c_npu` columns on `side_stream(priority=-1)` while the GPU computes rows
    `[0:n-s]` and trailing columns `[c_npu:total]` on the main stream."""
    rt = _State.rt_in
    n = int(x.shape[0])
    if rt is None or s <= 0 or s > n:
        return None
    r = n - s
    bank = _next_bank(rt)
    side = _State.side_stream
    use_side = side is not None and x.is_cuda
    stats = raon.stats_active() and x.is_cuda
    had = _State.hadamard
    out = torch.empty((n, total), dtype=x.dtype, device=x.device)
    x_npu = x[r:]
    if use_side:
        cur = torch.cuda.current_stream()
        x.record_stream(side)
        out.record_stream(side)
        ev_start = torch.cuda.Event()
        ev_done = torch.cuda.Event()
        ev_start.record(cur)
        with torch.cuda.stream(side):
            side.wait_event(ev_start)
            try:
                x_kick = npu.rotate_bf16(x_npu, had) if had else x_npu
                seq = rt.kick(lid, npu.GDN_IN, x_kick, bank=bank, rows=s)
            except RuntimeError as e:
                raon.fail(str(e), "a refused kick")
                return None
    else:
        try:
            x_kick = npu.rotate_bf16(x_npu, had) if had else x_npu
            seq = rt.kick(lid, npu.GDN_IN, x_kick, bank=bank, rows=s)
        except RuntimeError as e:
            raon.fail(str(e), "a refused kick")
            return None

    waited = False
    ev0 = _cuda_event() if stats else None
    try:
        if w_bf16 is not None:
            if r > 0:
                torch.mm(x[:r], w_bf16.t(), out=out[:r])
            if c_npu < total:
                torch.mm(x[r:], w_bf16[c_npu:].t(), out=out[r:, c_npu:])
        elif children is not None:
            _run_ct_in_proj_gpu(children, pad, total, c_npu, x, r, out)
        else:
            _run_single_lin_gpu(lin, lin_kind, total, c_npu, x, r, out)
        ev1 = _cuda_event() if stats else None
        if use_side:
            with torch.cuda.stream(side):
                rt.wait(seq, bank)
                waited = True
                ev2 = _cuda_event() if stats else None
                rt.result_into(seq, [(out[r:], 0, c_npu)], bank, accumulate=False, wait=False)
                rt.retire(seq, bank)
                ev3 = _cuda_event() if stats else None
                ev_done.record(side)
            cur.wait_event(ev_done)
        else:
            rt.wait(seq, bank)
            waited = True
            ev2 = _cuda_event() if stats else None
            rt.result_into(seq, [(out[r:], 0, c_npu)], bank, accumulate=False, wait=False)
            rt.retire(seq, bank)
            ev3 = _cuda_event() if stats else None
    except BaseException:
        if use_side:
            with torch.cuda.stream(side):
                _abort_bank(rt, seq, bank, waited=waited)
        else:
            _abort_bank(rt, seq, bank, waited=waited)
        raise
    if stats:
        _State.py_sites.append((kind_label, lid, n, s, ev0, ev1, ev2, ev3))
    return out


def _oproj_epilogue_2chunk(
    rt: npu.NpuRuntime,
    kicked: list[tuple[int, int, int]],
    out_npu: torch.Tensor,
    rows: int,
    n_out: int,
    prog: int,
) -> None:
    """Fold both K-chunks of `o_proj` into `out_npu` using one fused epilogue
    launch when available, else two unfused calls (`accumulate=False/True`)."""
    if _State.fused_ok and not rt.diag_active() and len(kicked) == 2:
        info = rt.info(npu.GDN_IN, prog)
        c_ptrs, c_lens, pitches, shifts, a_scales, b_scales = [], [], [], [], [], []
        for lid, _seq, bank in kicked:
            cp, cl = rt.c[bank][npu.GDN_IN]
            c_ptrs.append(cp)
            c_lens.append(cl)
            pitches.append(info.pitch)
            shifts.append(rt.shift_of(lid, npu.GDN_IN))
            a_scales.append(rt.a_scale[bank])
            b_scales.append(rt.b_scale[(lid, npu.GDN_IN)])
        tiles = [0, rows, n_out, 0, 0, 0, 2]
        torch.ops.strix.npu_chain_epilogue_fused(
            c_ptrs,
            c_lens,
            pitches,
            shifts,
            a_scales,
            b_scales,
            [out_npu],
            tiles,
            0.0,
        )
    else:
        for idx, (_lid, seq, bank) in enumerate(kicked):
            rt.result_into(
                seq,
                [(out_npu, 0, n_out)],
                bank,
                accumulate=(idx > 0),
                wait=False,
            )


def _oproj_split(lid0: int, orig, x: torch.Tensor, n_out: int) -> torch.Tensor | None:
    """2-chunk row-split for `self_attn.o_proj` (`2560 x 5120 = 2 * 2560`):
    the last `s = min(n, prog)` rows run on the NPU as two K=2,560 chains on
    `side_stream(priority=-1)` with a fused 2-chunk epilogue while the GPU
    computes rows `[0:n-s]` via `orig(x[:n-s])`."""
    rt = _State.rt_in
    raon = _State.raon
    if rt is None or raon is None:
        return None
    prog = int(raon.prog())
    n = int(x.shape[0])
    if prog <= 0 or n <= 0:
        return None
    s = min(n, prog)
    r = n - s
    side = _State.side_stream
    use_side = side is not None and x.is_cuda
    stats = raon.stats_active() and x.is_cuda
    out = torch.empty((n, n_out), dtype=x.dtype, device=x.device)
    x_npu = x[r:]

    if rt.banks >= 2:
        b0 = _next_bank(rt)
        b1 = _next_bank(rt)
        if b1 == b0:
            b1 = (b0 + 1) % rt.banks
        kicked: list[tuple[int, int, int]] = []
        if use_side:
            cur = torch.cuda.current_stream()
            x.record_stream(side)
            out.record_stream(side)
            ev_start = torch.cuda.Event()
            ev_done = torch.cuda.Event()
            ev_start.record(cur)
            with torch.cuda.stream(side):
                side.wait_event(ev_start)
                try:
                    had = _State.hadamard
                    x0 = x_npu[:, : npu.K].contiguous()
                    if had:
                        x0 = npu.rotate_bf16(x0, had)
                    seq0 = rt.kick(lid0, npu.GDN_IN, x0, bank=b0, rows=prog)
                    kicked.append((lid0, seq0, b0))
                    x1 = x_npu[:, npu.K :].contiguous()
                    if had:
                        x1 = npu.rotate_bf16(x1, had)
                    seq1 = rt.kick(lid0 + 1, npu.GDN_IN, x1, bank=b1, rows=prog)
                    kicked.append((lid0 + 1, seq1, b1))
                except RuntimeError as e:
                    for _l, seq, bank in kicked:
                        _abort_bank(rt, seq, bank, waited=False)
                    raon.fail(str(e), "a refused kick")
                    return None
        else:
            try:
                had = _State.hadamard
                x0 = x_npu[:, : npu.K].contiguous()
                if had:
                    x0 = npu.rotate_bf16(x0, had)
                seq0 = rt.kick(lid0, npu.GDN_IN, x0, bank=b0, rows=prog)
                kicked.append((lid0, seq0, b0))
                x1 = x_npu[:, npu.K :].contiguous()
                if had:
                    x1 = npu.rotate_bf16(x1, had)
                seq1 = rt.kick(lid0 + 1, npu.GDN_IN, x1, bank=b1, rows=prog)
                kicked.append((lid0 + 1, seq1, b1))
            except RuntimeError as e:
                for _l, seq, bank in kicked:
                    _abort_bank(rt, seq, bank, waited=False)
                raon.fail(str(e), "a refused kick")
                return None

        waited: set[int] = set()
        ev0 = _cuda_event() if stats else None
        try:
            if r > 0:
                out[:r].copy_(orig(x[:r])[0])
            ev1 = _cuda_event() if stats else None
            if use_side:
                with torch.cuda.stream(side):
                    for _l, seq, bank in kicked:
                        rt.wait(seq, bank)
                        waited.add(bank)
                    ev2 = _cuda_event() if stats else None
                    _oproj_epilogue_2chunk(rt, kicked, out[r:], s, n_out, prog)
                    for _l, seq, bank in kicked:
                        rt.retire(seq, bank)
                    ev3 = _cuda_event() if stats else None
                    ev_done.record(side)
                cur.wait_event(ev_done)
            else:
                for _l, seq, bank in kicked:
                    rt.wait(seq, bank)
                    waited.add(bank)
                ev2 = _cuda_event() if stats else None
                _oproj_epilogue_2chunk(rt, kicked, out[r:], s, n_out, prog)
                for _l, seq, bank in kicked:
                    rt.retire(seq, bank)
                ev3 = _cuda_event() if stats else None
        except BaseException:
            if use_side:
                with torch.cuda.stream(side):
                    for _l, seq, bank in kicked:
                        _abort_bank(rt, seq, bank, waited=(bank in waited))
            else:
                for _l, seq, bank in kicked:
                    _abort_bank(rt, seq, bank, waited=(bank in waited))
            raise
        if stats:
            _State.py_sites.append(("o_proj", lid0, n, s, ev0, ev1, ev2, ev3))
        return out

    # Single-bank fallback (when STRIX_NPU_RAON_BANKS=1 is forced): chunk 0
    # overlaps GPU rows `[0:r]`, then chunk 1 accumulates into `out[r:]`.
    bank = 0
    had = _State.hadamard
    if use_side:
        cur = torch.cuda.current_stream()
        x.record_stream(side)
        out.record_stream(side)
        ev_start = torch.cuda.Event()
        ev_done = torch.cuda.Event()
        ev_start.record(cur)
        with torch.cuda.stream(side):
            side.wait_event(ev_start)
            try:
                x0 = x_npu[:, : npu.K].contiguous()
                if had:
                    x0 = npu.rotate_bf16(x0, had)
                seq0 = rt.kick(lid0, npu.GDN_IN, x0, bank=bank, rows=prog)
            except RuntimeError as e:
                raon.fail(str(e), "a refused kick")
                return None
    else:
        try:
            x0 = x_npu[:, : npu.K].contiguous()
            if had:
                x0 = npu.rotate_bf16(x0, had)
            seq0 = rt.kick(lid0, npu.GDN_IN, x0, bank=bank, rows=prog)
        except RuntimeError as e:
            raon.fail(str(e), "a refused kick")
            return None

    waited0 = False
    ev0 = _cuda_event() if stats else None
    try:
        if r > 0:
            out[:r].copy_(orig(x[:r])[0])
        ev1 = _cuda_event() if stats else None
        if use_side:
            with torch.cuda.stream(side):
                rt.wait(seq0, bank)
                waited0 = True
                ev2 = _cuda_event() if stats else None
                rt.result_into(seq0, [(out[r:], 0, n_out)], bank, accumulate=False, wait=False)
                rt.retire(seq0, bank)
                x1 = x_npu[:, npu.K :].contiguous()
                if had:
                    x1 = npu.rotate_bf16(x1, had)
                seq1 = rt.kick(lid0 + 1, npu.GDN_IN, x1, bank=bank, rows=prog)
                try:
                    rt.wait(seq1, bank)
                    rt.result_into(seq1, [(out[r:], 0, n_out)], bank, accumulate=True, wait=False)
                except BaseException:
                    _abort_bank(rt, seq1, bank, waited=False)
                    raise
                rt.retire(seq1, bank)
                ev3 = _cuda_event() if stats else None
                ev_done.record(side)
            cur.wait_event(ev_done)
        else:
            rt.wait(seq0, bank)
            waited0 = True
            ev2 = _cuda_event() if stats else None
            rt.result_into(seq0, [(out[r:], 0, n_out)], bank, accumulate=False, wait=False)
            rt.retire(seq0, bank)
            x1 = x_npu[:, npu.K :].contiguous()
            if had:
                x1 = npu.rotate_bf16(x1, had)
            seq1 = rt.kick(lid0 + 1, npu.GDN_IN, x1, bank=bank, rows=prog)
            try:
                rt.wait(seq1, bank)
                rt.result_into(seq1, [(out[r:], 0, n_out)], bank, accumulate=True, wait=False)
            except BaseException:
                _abort_bank(rt, seq1, bank, waited=False)
                raise
            rt.retire(seq1, bank)
            ev3 = _cuda_event() if stats else None
    except BaseException:
        if not waited0:
            if use_side:
                with torch.cuda.stream(side):
                    _abort_bank(rt, seq0, bank, waited=False)
            else:
                _abort_bank(rt, seq0, bank, waited=False)
        raise
    if stats:
        _State.py_sites.append(("o_proj", lid0, n, s, ev0, ev1, ev2, ev3))
    return out


def _wrap_oproj(mod, orig):
    def forward(x, *args, **kwargs):
        if _State.active and not args and not kwargs:
            info = _State.oproj_info.get(id(mod))
            if info is not None and _oproj_rows_ok(x):
                lid0, layer_idx, n_out, _kind = info
                if _ready(layer_idx):
                    out = _oproj_split(lid0, orig, x, n_out)
                    if out is not None:
                        return out, None
        return orig(x, *args, **kwargs)

    return forward


def rda_forward(self, hidden_states, positions):
    """Raon1MiniRDA.forward with the in_proj row split (NPU steps only)."""
    if _State.active:
        raon = _State.raon
        lid = _State.in_ids.get(id(self))
        if lid is not None and raon.stats_active() and lid < raon.first_layer():
            # stats only: the GPU projection a site of this step replaces, timed
            w_p = _panel(self.in_proj)
            if w_p is not None:
                raon.time_gpu(lid, hidden_states, w_p)
        if lid is not None and _rows_ok(hidden_states) and _ready(lid):
            lin = self.in_proj
            w = _panel(lin)
            if w is not None and not _State.hadamard:
                proj = raon.split_project(npu.GDN_IN, lid, hidden_states, w, list(_SIZES_IN), "in",
                                          raon.split())
            else:
                meta = _State.in_meta.get(lid)
                proj = None
                if meta is not None:
                    total, c_npu, children, pad, lin_kind = meta
                    proj = _split_project_ct(
                        raon, lid, lin, hidden_states, total, c_npu, raon.split(), "in",
                        children=children, pad=pad, lin_kind=lin_kind, w_bf16=w,
                    )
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
            lin = self.gate_up_proj
            w = _panel(lin)
            if w is not None and not _State.hadamard:
                gate_up = raon.split_project(npu.GDN_IN, lid, x, w, list(_SIZES_IN), "mlp",
                                             raon.split())
            else:
                meta = _State.mlp_meta.get(lid)
                gate_up = None
                if meta is not None:
                    total, c_npu, lin_kind = meta
                    gate_up = _split_project_ct(
                        raon, lid, lin, x, total, c_npu, raon.split(), "mlp",
                        lin_kind=lin_kind, w_bf16=w,
                    )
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
    _State.py_sites.clear()
    if not raon.step_begin(n):  # the wake kick failed (logged): this step on the GPU
        return _ORIG["model"](model, input_ids, positions, inputs_embeds)
    _State.active = True
    try:
        out = _ORIG["model"](model, input_ids, positions, inputs_embeds)
    except BaseException:
        raon.drop_stats()
        _State.py_sites.clear()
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
        _State.raon = _State.rt_in = _State.side_stream = None
        _State.py_sites.clear()
        # Close the runtime here: a failed chain leaves its DMA engines busy and
        # this step's RDA states have already moved, so nobody reuses it.
        npu.close_quietly(rt_in)
        raise
    if raon.stats_active():
        _write_stats(raon, n, (time.perf_counter() - t0) * 1e3, counters)
    else:
        _State.py_sites.clear()
    return out


def _write_stats(raon, n: int, wall_ms: float, v: list[int]) -> None:
    sites = []
    for kind, layer, rows, npu_rows, window, stall, epilogue in raon.take_sites():
        sites.append({"kind": kind, "layer": layer, "n": rows, "npu_rows": npu_rows,
                      "window_ms": round(window, 3),  # GPU work between the kick and the wait
                      "stall_ms": round(stall, 3),  # GPU waiting for the chain
                      "epilogue_ms": round(epilogue, 3)})
    for kind, layer, rows, npu_rows, ev0, ev1, ev2, ev3 in _State.py_sites:
        sites.append({"kind": kind, "layer": layer, "n": rows, "npu_rows": npu_rows,
                      "window_ms": round(ev0.elapsed_time(ev1), 3),
                      "stall_ms": round(ev1.elapsed_time(ev2), 3),
                      "epilogue_ms": round(ev2.elapsed_time(ev3), 3)})
    _State.py_sites.clear()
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
    hadamard_mode()  # validate STRIX_NPU_RAON_HADAMARD at startup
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
