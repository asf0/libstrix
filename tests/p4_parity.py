# SPDX-License-Identifier: GPL-3.0-only
"""Parity harness for the P4 HIP ports of the plugin's Triton kernels.

A *case* is one Triton launcher at its in-model shapes (*points*, from
.py2cpp/p4-inventory.md). The reference is the live `strix_vllm` module's
Triton fallback (`python/strix_vllm`); the candidate is one of

    live          the same launcher of the live module (python/strix_vllm):
                  once a port lands, the live launcher dispatches to HIP, so
                  this is the in-model parity check of the port
    hip:<name>    a HIP sibling the case knows (e.g. hip:nvfp4_moe_gemv)
    py:<mod>:<fn> any function taking the case's inputs dict and returning
                  the outputs (a prototype op before it is wired in)

Both get inputs built from the same seed (so in-place outputs never alias),
and every output is compared bitwise or within the case's stated tolerance:
max abs and max rel error, the mismatch count, the worst element.

    python tests/p4_parity.py --list
    python tests/p4_parity.py raon_route                     # every point, live
    python tests/p4_parity.py nvfp4_gemv_tile --point w13-b4 --candidate hip:nvfp4_moe_gemv
    python tests/p4_parity.py mxfp8_bmm --candidate py:mykern:run --tol 0,0.01

In pytest: `run_case(name, point, candidate)` returns {output: Report};
`assert_parity(...)` fails with the reports. Everything that launches a
kernel needs a GPU and skips cleanly without one (`requires_gpu`); the
builders, the tile layout, `compare` and the cost model run on the CPU.
Weights default to a few experts per call (`small=True`), enough for parity;
bench/kernels/p4_bench.py builds the full expert count for timing.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

HAVE_GPU = torch.cuda.is_available()

try:
    import pytest

    requires_gpu = pytest.mark.skipif(not HAVE_GPU, reason="needs a GPU (P4 parity runs a kernel)")
except ImportError:  # the CLI without pytest
    pytest = None
    requires_gpu = None

# ------------------------------------------------------------------ compare


@dataclasses.dataclass(frozen=True)
class Tol:
    """|got - ref| <= atol + atol_rms * rms(ref) + rtol * |ref| per element;
    all zero means bitwise (NaN equal to NaN of the same bits)."""

    atol: float = 0.0
    rtol: float = 0.0
    atol_rms: float = 0.0

    @property
    def bitwise(self) -> bool:
        return self.atol == self.rtol == self.atol_rms == 0.0

    def __str__(self) -> str:
        if self.bitwise:
            return "bitwise"
        return f"atol {self.atol:g} + {self.atol_rms:g} rms + rtol {self.rtol:g}"

    @staticmethod
    def parse(text: str) -> Tol:
        """"bitwise" or "atol,rtol[,atol_rms]"."""
        if text == "bitwise":
            return BITWISE
        vals = [float(v) for v in text.split(",")]
        return Tol(*vals)


BITWISE = Tol()
# bf16 outputs of sums whose order differs (HIP vs Triton GEMVs): a few bf16
# ulps relative, plus a floor at 1 % of the output's rms for cancellations.
BF16_REORDER = Tol(rtol=2.0**-6, atol_rms=1e-2)
FP32_REORDER = Tol(rtol=1e-5, atol_rms=1e-5)
# HIP NVFP4 GEMMs against `_nvfp4_bmm_bf16_kernel`: the Triton kernel rounds
# each decoded weight (e2m1 x bf16 scale) to bf16, the HIP kernels do not, so
# Triton is the less accurate side. Against an fp64 product of the same codes
# and scales (gfx1151, every nvfp4_bmm point): Triton error rms 3.0-3.3e-3,
# max 4.0e-2; nvfp4_moe_wmma and inkling_moe_gemm rms 1.66e-3, max 2.7e-2
# (all relative to rms(ref)). The bound covers the sum of the two maxima.
NVFP4_BF16_WEIGHTS = Tol(rtol=2.0**-6, atol_rms=8e-2)
# Inkling loop blend at prefill sizes against the Triton paths: `hidden` is
# rounded to bf16 before the up projection, and a value whose sums land on
# the other side of a rounding boundary moves gain / forget for its whole
# row; at the elements with large up * message weight that is up to 5.6 % of
# rms(out). Against the fp64 reference with the same roundings (gfx1151, 65-8192
# tokens): inkling_loop_big error rms 1.2-2.3e-4, 0-1 elements outside
# BF16_REORDER; blend_fused / the pieces rms 3.3-4.1e-4, 1-22 elements outside
# it; the two Triton paths against each other 0-7. Max 5.6e-2 for all of them.
LOOP_BF16_HIDDEN = Tol(rtol=2.0**-6, atol_rms=6e-2)


@dataclasses.dataclass
class Report:
    name: str
    tol: Tol
    numel: int
    mismatches: int
    max_abs: float
    max_rel: float
    worst: tuple[int, ...] | None
    ref_worst: float | None = None
    got_worst: float | None = None

    @property
    def ok(self) -> bool:
        return self.mismatches == 0

    def __str__(self) -> str:
        head = f"{self.name}: {'OK' if self.ok else 'FAIL'} ({self.tol})"
        body = (
            f"{self.mismatches}/{self.numel} mismatched, max abs {self.max_abs:.3e}, "
            f"max rel {self.max_rel:.3e}"
        )
        if self.worst is not None and not self.ok:
            body += f", worst at {self.worst}: ref {self.ref_worst!r} got {self.got_worst!r}"
        return f"{head} {body}"


def _bits(t: torch.Tensor) -> torch.Tensor:
    view = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return t.contiguous().view(view)


def compare(
    ref: torch.Tensor,
    got: torch.Tensor,
    tol: Tol = BITWISE,
    mask: torch.Tensor | None = None,
    name: str = "out",
) -> Report:
    """Element-wise comparison of `got` against `ref` (same shape and dtype);
    `mask` (broadcastable bool) limits it to the elements a kernel defines
    (rows a tile GEMM writes, slots a route fills)."""
    if ref.shape != got.shape:
        raise ValueError(f"{name}: shape {tuple(got.shape)} != reference {tuple(ref.shape)}")
    if ref.dtype != got.dtype:
        raise ValueError(f"{name}: dtype {got.dtype} != reference {ref.dtype}")
    ref, got = ref.detach().cpu(), got.detach().cpu()
    keep = torch.ones(ref.shape, dtype=torch.bool) if mask is None else (
        mask.detach().cpu().bool().expand(ref.shape)
    )
    numel = int(keep.sum())
    if numel == 0:
        return Report(name, tol, 0, 0, 0.0, 0.0, None)
    fl = ref.is_floating_point()
    r = ref.double() if fl else ref.long().double()
    g = got.double() if fl else got.long().double()
    diff = (g - r).abs()
    both_nan = torch.isnan(r) & torch.isnan(g)
    diff = torch.where(both_nan, torch.zeros_like(diff), diff)
    diff = torch.where(torch.isnan(diff), torch.full_like(diff, math.inf), diff)
    rel = diff / r.abs().clamp_min(torch.finfo(torch.float64).tiny)
    rel = torch.where(diff == 0, torch.zeros_like(rel), rel).nan_to_num(nan=math.inf)
    if tol.bitwise:
        bad = _bits(ref) != _bits(got)
        if fl:
            bad = bad & ~both_nan
    else:
        finite = r[keep & torch.isfinite(r)]
        rms = float(finite.square().mean().sqrt()) if finite.numel() else 0.0
        allowed = (tol.atol + tol.atol_rms * rms + tol.rtol * r.abs()).nan_to_num(nan=0.0)
        bad = diff > allowed
    bad = bad & keep
    diff = torch.where(keep, diff, torch.zeros_like(diff))
    rel = torch.where(keep, rel, torch.zeros_like(rel))
    mism = int(bad.sum())
    if mism:
        flat = int(torch.where(bad, diff, torch.full_like(diff, -1.0)).flatten().argmax())
    else:
        flat = int(diff.flatten().argmax())
    idx = tuple(int(i) for i in torch.unravel_index(torch.tensor(flat), ref.shape))
    return Report(
        name, tol, numel, mism, float(diff.max()), float(rel.max()), idx,
        ref[idx].item(), got[idx].item(),
    )


def compare_outputs(ref: dict, got: dict, tol: Tol, masks: dict | None = None) -> dict[str, Report]:
    """`compare` for every named output; a per-output Tol in `tol` (a dict)
    overrides the case's."""
    masks = masks or {}
    out = {}
    for key, r in ref.items():
        t = tol.get(key, BITWISE) if isinstance(tol, dict) else tol
        out[key] = compare(r, got[key], t, masks.get(key), key)
    return out


# ------------------------------------------------------- in-model shapes
# From the checkpoints' config.json and safetensors headers (inventory).

RAON = dict(hidden=2560, experts=128, topk=6, inter=1088, w13_n=2176, rda_heads=40,
            rda_head_dim=128, rda_in_proj=20688, moe_layers=24, rda_layers=18)
INKLING = dict(hidden=2304, experts=128, topk=8, inter=1152, nvfp4_visits=44, mxfp8_visits=4,
               loop_rank=64, loop_blend_calls=24)
QWEN36 = dict(k_heads=16, v_heads=32, head=128, gdn_layers=30)
QWEN38 = dict(k_heads=16, v_heads=48, head=128, gdn_layers=48)
FLASH_NEXT_HC = dict(hc=4, c=2560, sites=97)
QWEN4_HC = dict(hc=4, c=2048, sites=1)

# The fork's expert plan (vllm/models/inkling2/amd/ops/triton_bmm.py _TILES).
_TILES = ((128, 16), (384, 32), (768, 64), (4096, 128), (1 << 31, 256))


@dataclasses.dataclass(frozen=True)
class Plan:
    tile: int
    max_ctas: int

    @property
    def rows(self) -> int:
        return self.tile * self.max_ctas

    @property
    def ctas_pow2(self) -> int:
        return 1 << max(0, (self.max_ctas - 1).bit_length())


def expert_plan(tokens: int, topk: int, experts: int, tile: int | None = None) -> Plan:
    if tile is None:
        tile = next(t for most, t in _TILES if tokens <= most)
    rows = tokens * topk
    used = min(experts, rows)
    return Plan(tile, used + (rows - used) // tile)


# ------------------------------------------------------- input builders


def route_ids(tokens: int, experts: int, topk: int, gen: torch.Generator, share: float = 0.0):
    """int32 [tokens, topk] distinct experts per token, sampled on the CPU;
    `share` is the chance a token reuses the previous token's experts (one
    sequence's verify positions)."""
    ids = torch.empty((tokens, topk), dtype=torch.int32)
    for t in range(tokens):
        if t and float(torch.rand(1, generator=gen)) < share:
            ids[t] = ids[t - 1]
        else:
            ids[t] = torch.randperm(experts, generator=gen)[:topk].to(torch.int32)
    return ids


@dataclasses.dataclass
class Layout:
    """The routed rows in the fused route's layout (inkling2_moe
    `_route_fused_kernel`): experts in order, an expert's rows in token order,
    split into tiles of `plan.tile` rows."""

    plan: Plan
    tiles: torch.Tensor  # int32 [2 * max_ctas + 3]
    src2dst: torch.Tensor  # int32 [T * topk], layout row of each (token, slot)
    rows: torch.Tensor  # int32 [T * topk], routed layout rows, tile order
    row_token: torch.Tensor  # int32 [plan.rows], token of each layout row (-1 unused)
    gammas: torch.Tensor  # fp32 [plan.rows]
    valid: torch.Tensor  # bool [plan.rows], rows a tile GEMM writes

    def to(self, device) -> Layout:
        return Layout(self.plan, *(getattr(self, f.name).to(device)
                                   for f in dataclasses.fields(self)[1:]))


def tile_layout(ids: torch.Tensor, experts: int, plan: Plan, weights: torch.Tensor | None = None):
    """`Layout` of routed `ids` [T, topk] (CPU); checks the tile count fits
    the plan's bound as the fork's route does."""
    tokens, topk = ids.shape
    tiles = torch.zeros(2 * plan.max_ctas + 3, dtype=torch.int32)
    src2dst = torch.full((tokens * topk,), -1, dtype=torch.int32)
    row_token = torch.full((plan.rows,), -1, dtype=torch.int32)
    gammas = torch.zeros(plan.rows, dtype=torch.float32)
    valid = torch.zeros(plan.rows, dtype=torch.bool)
    routed = []
    w = weights.reshape(-1) if weights is not None else torch.ones(tokens * topk)
    tile = 0
    for e in range(experts):
        slots = (ids.reshape(-1) == e).nonzero().flatten().tolist()  # token order
        for start in range(0, len(slots), plan.tile):
            chunk = slots[start : start + plan.tile]
            if tile >= plan.max_ctas:
                raise ValueError(f"{tile + 1} tiles exceed the plan's {plan.max_ctas}")
            tiles[tile] = e
            tiles[plan.max_ctas + tile] = tile * plan.tile + len(chunk)
            for rank, slot in enumerate(chunk):
                dst = tile * plan.tile + rank
                src2dst[slot] = dst
                row_token[dst] = slot // topk
                gammas[dst] = w[slot]
                valid[dst] = True
                routed.append(dst)
            tile += 1
    tiles[2 * plan.max_ctas] = tile
    tiles[2 * plan.max_ctas + 1] = tile * plan.tile
    tiles[2 * plan.max_ctas + 2] = len(routed)
    return Layout(plan, tiles, src2dst, torch.tensor(routed, dtype=torch.int32), row_token,
                  gammas, valid)


def _randn(shape, gen, dtype=torch.bfloat16, scale=1.0):
    return (torch.randn(shape, generator=gen) * scale).to(dtype)


def e4m3_codes(shape, gen) -> torch.Tensor:
    """uint8 e4m3fn codes of magnitude < 2 (no NaN: exponent field <= 7)."""
    mag = torch.randint(0, 0x40, shape, generator=gen, dtype=torch.int32)
    sign = torch.randint(0, 2, shape, generator=gen, dtype=torch.int32) << 7
    return (mag | sign).to(torch.uint8)


def mxfp8_experts(experts: int, n: int, k: int, gen):
    """MXFP8 expert weights: e4m3 [E, N, K] and e8m0 scales [E, N, K / 32]
    in 120..126 (inside the 105..134 range mxfp8_moe_wmma applies exactly)."""
    w = e4m3_codes((experts, n, k), gen).view(torch.float8_e4m3fn)
    s = torch.randint(120, 127, (experts, n, k // 32), generator=gen, dtype=torch.int32)
    return w, s.to(torch.uint8)


def pretile_nvfp4(weight: torch.Tensor, scale: torch.Tensor):
    """inkling2_moe.pretile_nvfp4 (the same reshape), so CPU builders need
    no Triton module; tests compare it with the copy's on the GPU."""
    *lead, n, k_half = weight.shape
    tiled = weight.reshape(*lead, n // 128, 128, k_half // 32, 32).transpose(-3, -2)
    s8 = scale.view(torch.uint8)
    tiled_s = s8.reshape(*lead, n // 128, 128, k_half // 32, 4).transpose(-3, -2)
    return tiled.reshape(weight.shape).contiguous(), tiled_s.reshape(scale.shape).view(scale.dtype).contiguous()


def nvfp4_experts(experts: int, n: int, k: int, gen):
    """NVFP4 expert weights in the pre-tiled layout: codes uint8 [E, N, K/2],
    e4m3 block scales [E, N, K/16] (0.25..2), amax [E], denominator [1]."""
    w = torch.randint(0, 256, (experts, n, k // 2), generator=gen, dtype=torch.int32).to(torch.uint8)
    s = torch.randint(0x28, 0x41, (experts, n, k // 16), generator=gen, dtype=torch.int32)
    s = s.to(torch.uint8).view(torch.float8_e4m3fn)
    w, s = pretile_nvfp4(w, s)
    amax = torch.rand(experts, generator=gen) * 4 + 1
    den = torch.tensor([6.0 * 448.0])
    return w, s, amax, den


def _dev(inp: dict, device) -> dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else
                v.to(device) if isinstance(v, Layout) else v) for k, v in inp.items()}


# --------------------------------------------------------------- cases


@dataclasses.dataclass(frozen=True)
class Cost:
    """Bytes a call must move and FLOPs it must do (the floors' inputs)."""

    bytes: int
    flops: int = 0


@dataclasses.dataclass
class Case:
    name: str
    module: str  # strix_vllm module path (models/<family>/<module>.py)
    kernels: tuple[str, ...]  # the @triton.jit kernels the reference launches
    points: dict[str, dict]  # point name -> build parameters
    build: Callable[..., dict]  # (gen, small=True, **point) -> inputs (CPU tensors)
    ref: Callable[[Any, dict], dict]  # (frozen module, inputs) -> outputs, Triton path
    live: Callable[[Any, dict], dict] | None = None  # live module; default `ref`
    hip: dict[str, Callable[[dict], dict]] = dataclasses.field(default_factory=dict)
    tol: Any = BITWISE  # Tol or {output: Tol}, for `live` / `py:`
    hip_tol: Any = BF16_REORDER  # for `hip:` candidates
    masks: Callable[[dict], dict] | None = None  # inputs -> {output: mask}
    cost: Callable[[dict], Cost] | None = None
    calls_per_token: str = ""  # how often a step runs it (inventory)
    note: str = ""


CASES: dict[str, Case] = {}


def case(c: Case) -> Case:
    if c.name in CASES:
        raise ValueError(f"duplicate case {c.name}")
    CASES[c.name] = c
    return c


@contextlib.contextmanager
def patched(mod, **attrs):
    """Module globals set for the block (forcing a copy onto its Triton path)."""
    old = {k: getattr(mod, k) for k in attrs}
    for k, v in attrs.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


def _strix_op(name: str):
    import strix  # noqa: F401  (registers torch.ops.strix)

    return getattr(torch.ops.strix, name)


# Raon-1-mini --------------------------------------------------------------


def _raon_route_build(gen, tokens, small=True):
    h, e = RAON["hidden"], RAON["experts"]
    return dict(
        x=_randn((tokens, h), gen),
        gate=_randn((e, h), gen, scale=0.02),
        bias=torch.randn(e, generator=gen) * 0.01,
        topk=RAON["topk"],
    )


def _raon_route_ref(mod, inp):
    ids, w = mod.route_hip(inp["x"], inp["gate"], inp["bias"], inp["topk"], 1.0, None)
    return {"ids": ids, "weights": w}


def _raon_route_hip(inp):
    op = _strix_op("raon_route_bf16")
    x, gate, topk = inp["x"], inp["gate"], inp["topk"]
    t, h = x.shape
    ids = torch.empty(t * topk, dtype=torch.int32, device=x.device)
    w = torch.empty(t * topk, dtype=torch.float32, device=x.device)
    parts = torch.empty(torch.ops.strix.raon_route_partials(t, h, gate.shape[0]),
                        dtype=torch.float32, device=x.device)
    op(ids, w, parts, _t2_counters(x.device, 64), x, gate, inp["bias"].float(), None, topk, 1.0)
    return {"ids": ids, "weights": w}


case(Case(
    "raon_route", "models.raon1.kernels", ("raon_route_bf16",),
    {f"t{t}": {"tokens": t} for t in (1, 2, 4, 8, 16, 32, 64)},
    _raon_route_build, _raon_route_ref, hip={"raon_route_bf16": _raon_route_hip},
    hip_tol=BITWISE,
    cost=lambda i: Cost(i["gate"].numel() * 2 + i["x"].numel() * 2,
                        2 * i["x"].shape[0] * i["gate"].numel()),
    calls_per_token="24 MoE layers per step (decode and verify <= 64 tokens)",
))


def _raon_gemv_build(gen, tokens, which, small=True):
    e = 16 if small else RAON["experts"]
    topk = RAON["topk"]
    ids = route_ids(tokens, e, topk, gen).reshape(-1)
    if which == "w13":
        n, k = RAON["w13_n"], RAON["hidden"]
        act = _randn((tokens, k), gen)
    else:
        n, k = RAON["hidden"], RAON["inter"]
        act = _randn((tokens * topk, k), gen)
    w, s = mxfp8_experts(e, n, k, gen)
    return dict(act=act, ids=ids, w=w, s=s, topk=topk, which=which, tokens=tokens)


def _raon_gemv_ref(mod, inp):
    w13 = inp["which"] == "w13"
    tb = mod.expert_tb(inp["tokens"])
    out = mod.expert_mxfp8(inp["act"], inp["ids"], inp["w"], inp["s"],
                           inp["topk"] if w13 else 1, tb, caps=(4.0, 25.0) if w13 else None)
    return {"out": out}


def _raon_gemv_hip(inp):
    from strix_vllm.models.raon1 import kernels as live

    w13 = inp["which"] == "w13"
    tb = live.expert_tb(inp["tokens"])
    out = live.expert_mxfp8(inp["act"], inp["ids"], inp["w"], inp["s"],
                            inp["topk"] if w13 else 1, tb, caps=(4.0, 25.0) if w13 else None)
    return {"out": out}


# Packed weights and zeroed counters of the T2 candidates, kept across calls:
# p4_bench captures the candidate in a CUDA graph after an eager call, so the
# capture holds the kernel alone (no repack, no memset, no host sync; the
# kernels leave the counters zeroed, tests/test_raon_sweep.py checks it).
_T2_CACHE: dict = {}


def _t2_ktile(w):
    """The ktile copy of the experts `w`, one per live weight tensor (p4_bench
    rotates over several). Keyed on the tensor through a weak reference: a
    data_ptr key matches the next point's weights once a point's are freed
    and their memory reused; entries of freed tensors are dropped."""
    import weakref

    from strix_vllm.models.raon1 import moe_layout as layout

    cache = _T2_CACHE.setdefault("ktile", {})
    for k in [k for k, (ref, _) in cache.items() if ref() is None]:
        del cache[k]
    hit = cache.get(id(w))
    if hit is None or hit[0]() is not w:
        c = w.clone()
        layout.pack_(c)
        hit = cache[id(w)] = (weakref.ref(w), layout.ktile_view(c))
    return hit[1]


def _t2_counters(device, n):
    key = ("counters", str(device))
    t = _T2_CACHE.get(key)
    if t is None or t.numel() < n:
        t = _T2_CACHE[key] = torch.zeros(max(n, 8192), dtype=torch.int32, device=device)
    return t


def _raon_sweep_hip(inp, kchunk=None, blocks=None, tb=None):
    """strix::raon_moe_sweep on a ktile copy of the weights (kchunk None: the
    raon_moe_sweep_cfg default; w13 kchunk 40 is the whole K, no partials, and
    takes tb <= 2; tb None: sweep_tb of expert_tb, as raon_moe_decode picks
    it; an explicit w2 tb at most 8)."""
    from strix_vllm.models.raon1 import kernels as live

    w13 = inp["which"] == "w13"
    w5 = _t2_ktile(inp["w"])
    ids, act = inp["ids"], inp["act"]
    slots = ids.numel()
    n, k = inp["w"].shape[1], inp["w"].shape[2]
    tb = live.sweep_tb(slots, live.expert_tb(inp["tokens"]), w13) if tb is None else tb
    if not w13:
        tb = min(tb, 8)
    cu = _T2_CACHE.setdefault(
        "cu", torch.cuda.get_device_properties(act.device).multi_processor_count)
    cfg = torch.ops.strix.raon_moe_sweep_cfg(slots, tb, cu, w13)
    blocks = cfg[0] if blocks is None else blocks
    kchunk = cfg[1] if kchunk is None else kchunk
    parts = torch.empty(max(torch.ops.strix.raon_moe_sweep_partials(slots, n, k, kchunk, tb, w13),
                            1), dtype=torch.float32, device=act.device)
    counters = _t2_counters(act.device, 1 + slots * n // 64)
    out = torch.empty(slots, n // 2 if w13 else n, dtype=torch.bfloat16, device=act.device)
    _strix_op("raon_moe_sweep")(out, parts, counters, act, w5, inp["s"].view(torch.uint8), ids,
                                inp["topk"] if w13 else 1, 4.0 if w13 else 0.0,
                                25.0 if w13 else 0.0, tb, blocks, kchunk)
    return {"out": out}


def _moe_cost(ids, n, k, bytes_per_weight, scale_group, act_rows):
    touched = int(torch.unique(ids[ids >= 0]).numel())
    per_expert = n * k * bytes_per_weight + n * (k // scale_group)
    return Cost(int(touched * per_expert + act_rows * k * 2 + ids.numel() * n * 2),
                2 * int((ids >= 0).sum()) * n * k)


case(Case(
    "raon_expert_gemv", "models.raon1.kernels", ("raon_moe_mxfp8_decode",),
    {f"{w}-t{t}": {"tokens": t, "which": w} for w in ("w13", "w2") for t in (1, 2, 4, 8, 16)},
    _raon_gemv_build, _raon_gemv_ref,
    hip={"raon_moe_mxfp8_decode": _raon_gemv_hip, "raon_moe_sweep": _raon_sweep_hip,
         "raon_moe_sweep_k40": lambda inp: _raon_sweep_hip(
             inp, kchunk=40 if inp["which"] == "w13" else 17, tb=1)},
    cost=lambda i: _moe_cost(i["ids"], i["w"].shape[1], i["w"].shape[2], 1, 32,
                             i["act"].shape[0]),
    calls_per_token="2 per MoE layer (w13, w2) x 24, single-request decode (rows layout: also "
                    "verify of >= 2 requests <= 8 tokens)",
    note="rows layout; the ktile view takes the same launcher with a 5-D weight",
))


def _raon_verify_build(gen, reqs, which, qlen=4, small=True):
    """Spec verify rows: `reqs` requests x `qlen` rows (k = 3 drafts), a
    request's rows reusing the previous row's experts with chance 0.7. small:
    16 experts, so an expert collects more than 16 slots at 8+ requests (more
    than one pass even at tb 16)."""
    e = 16 if small else RAON["experts"]
    topk = RAON["topk"]
    ids = torch.cat([route_ids(qlen, e, topk, gen, share=0.7) for _ in range(reqs)]).reshape(-1)
    tokens = reqs * qlen
    if which == "w13":
        n, k = RAON["w13_n"], RAON["hidden"]
        act = _randn((tokens, k), gen)
    else:
        n, k = RAON["hidden"], RAON["inter"]
        act = _randn((tokens * topk, k), gen)
    w, s = mxfp8_experts(e, n, k, gen)
    return dict(act=act, ids=ids, w=w, s=s, topk=topk, which=which, tokens=tokens)


case(Case(
    "raon_verify_grouped", "models.raon1.kernels", ("raon_moe_mxfp8_decode",),
    {f"{w}-r{r}x4": {"reqs": r, "which": w} for w in ("w13", "w2") for r in (1, 2, 4, 8, 16)},
    _raon_verify_build, _raon_gemv_ref,
    hip={"raon_moe_mxfp8_decode": _raon_gemv_hip,
         "raon_moe_sweep": _raon_sweep_hip,
         # grouped verify (STRIX_ENABLE=raon1_verify_grouped): w13 16 slots
         # of an expert per pass; w2 stays at 8
         "raon_moe_sweep_grouped": lambda inp: _raon_sweep_hip(inp, tb=16),
         "raon_moe_sweep_k40": lambda inp: _raon_sweep_hip(
             inp, kchunk=40 if inp["which"] == "w13" else 17, tb=1)},
    cost=lambda i: _moe_cost(i["ids"], i["w"].shape[1], i["w"].shape[2], 1, 32,
                             i["act"].shape[0]),
    calls_per_token="2 per MoE layer (w13, w2) x 24 per verify step (k = 3: 4 rows per request)",
    note="verify rows share experts; the sweep reads an expert once per tb of its slots",
))


def _raon_combine_build(gen, tokens, identity=True, small=True):
    h, topk = RAON["hidden"], RAON["topk"]
    ids = route_ids(tokens, RAON["experts"], topk, gen).reshape(-1)
    w = torch.rand(tokens * topk, generator=gen)
    if identity:
        down, sel = _randn((tokens * topk, h), gen), ids
    else:
        plan = expert_plan(tokens, topk, RAON["experts"], 64)
        lay = tile_layout(ids.reshape(tokens, topk), RAON["experts"], plan)
        down, sel = _randn((plan.rows, h), gen), lay.src2dst
    return dict(down=down, sel=sel, weights=w, topk=topk, identity=identity,
                shared=_randn((tokens, h), gen), steer=_randn((h,), gen, scale=0.1), alpha=0.5)


def _raon_combine_ref(mod, inp):
    return {"out": mod.combine_hip(inp["down"], inp["sel"], inp["weights"], inp["topk"],
                                   inp["identity"], inp["shared"], inp["steer"], inp["alpha"])}


def _raon_combine_hip(inp):
    down = inp["down"]
    t = inp["weights"].numel() // inp["topk"]
    out = torch.empty(t, down.shape[1], dtype=torch.bfloat16, device=down.device)
    _strix_op("raon_combine_bf16")(out, down, inp["sel"], inp["weights"], inp["shared"],
                                   inp["steer"], inp["topk"], inp["identity"], inp["alpha"])
    return {"out": out}


case(Case(
    "raon_combine", "models.raon1.kernels", ("raon_combine_bf16",),
    {**{f"t{t}": {"tokens": t} for t in (1, 4, 8, 64)},
     **{f"layout-t{t}": {"tokens": t, "identity": False} for t in (512, 2048, 8192)}},
    _raon_combine_build, _raon_combine_ref, hip={"raon_combine_bf16": _raon_combine_hip},
    hip_tol=BITWISE,
    cost=lambda i: Cost(i["sel"].numel() * RAON["hidden"] * 2 + 2 * i["shared"].numel() * 2),
    calls_per_token="1 per MoE layer x 24, every batch",
))


def _rda_vscale_build(gen, tokens, small=True):
    proj = _randn((tokens, RAON["rda_in_proj"]), gen)
    p = RAON["rda_heads"] * RAON["rda_head_dim"]
    off = 4 * p + 128
    return dict(proj=proj, off=off)


def _rda_vscale_ref(mod, inp):
    proj, off, h = inp["proj"], inp["off"], RAON["rda_heads"]
    return {"out": mod.rda_value_scale_hip(proj[:, off : off + h], proj[:, off + h : off + 2 * h])}


def _rda_vscale_hip(inp):
    proj, off, h = inp["proj"], inp["off"], RAON["rda_heads"]
    out = torch.empty(proj.shape[0], h, dtype=torch.float32, device=proj.device)
    _strix_op("raon_rda_value_scale")(out, proj[:, off : off + h], proj[:, off + h : off + 2 * h])
    return {"out": out}


case(Case(
    "rda_value_scale", "models.raon1.kernels", ("raon_rda_value_scale",),
    {f"t{t}": {"tokens": t} for t in (1, 4, 8, 64, 2048, 8192)},
    _rda_vscale_build, _rda_vscale_ref, hip={"raon_rda_value_scale": _rda_vscale_hip},
    hip_tol=BITWISE,
    cost=lambda i: Cost(i["proj"].shape[0] * RAON["rda_heads"] * (2 * 2 + 4)),
    calls_per_token="18 RDA layers per step, every batch",
))


def _rda_scale_v_build(gen, tokens, small=True):
    p = RAON["rda_heads"] * RAON["rda_head_dim"]
    qkv = _randn((tokens, 3 * p), gen)
    return dict(qkv=qkv, scale=torch.rand((tokens, RAON["rda_heads"]), generator=gen) * 2)


def _rda_scale_v_ref(mod, inp):
    p = RAON["rda_heads"] * RAON["rda_head_dim"]
    return {"out": mod.rda_scale_v_hip(inp["qkv"][:, 2 * p :], inp["scale"], RAON["rda_head_dim"])}


def _rda_scale_v_hip(inp):
    p = RAON["rda_heads"] * RAON["rda_head_dim"]
    v = inp["qkv"][:, 2 * p :]
    out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    _strix_op("raon_rda_scale_v")(out, v, inp["scale"], RAON["rda_head_dim"])
    return {"out": out}


case(Case(
    "rda_scale_v", "models.raon1.kernels", ("raon_rda_scale_v",),
    {f"t{t}": {"tokens": t} for t in (1, 4, 2048)},
    _rda_scale_v_build, _rda_scale_v_ref, hip={"raon_rda_scale_v": _rda_scale_v_hip},
    hip_tol=BITWISE,
    cost=lambda i: Cost(i["qkv"].shape[0] * (RAON["rda_heads"] * RAON["rda_head_dim"] * 4 + 160)),
    calls_per_token="fallback only (kda_chunk / raon1_kda_decode fold the scale)",
))


# Inkling 2 Mini MoE -----------------------------------------------------


def _ink_route_state(gen, tokens):
    h, e = INKLING["hidden"], INKLING["experts"]
    return dict(
        x=_randn((tokens, h), gen),
        gate=_randn((e, h), gen, scale=0.02),
        bias=torch.randn(e, generator=gen) * 0.01,
        counters=torch.zeros(64, dtype=torch.int32),
        counts=torch.zeros(e, dtype=torch.int32),
        bounds=torch.tensor([0, e], dtype=torch.int32),
        topk=INKLING["topk"],
        plan=expert_plan(tokens, INKLING["topk"], e),
    )


def _ink_route_build(gen, tokens, gather=True, small=True):
    return dict(_ink_route_state(gen, tokens), gather=gather)


def _route_outputs(inp, routing, values):
    src2dst, gammas, rows, tiles = routing
    # Entries past the last tile are never written (the port leaves them).
    mc = inp["plan"].max_ctas
    nt = int(tiles[2 * mc])
    tiles = torch.cat([tiles[:nt], tiles[mc : mc + nt], tiles[2 * mc :]])
    out = {"src2dst": src2dst, "tiles": tiles, "gammas": gammas[src2dst.long()]}
    if inp["gather"]:
        out["row_token"] = values[src2dst.long()]
    else:
        out["values"] = values[src2dst.long()]
    return out


def _ink_route_fused_ref(mod, inp):
    return _ink_route_hip(canon=False)(inp)


def _ink_route_hip(canon):
    """strix::inkling_moe_route (P4 T1) in the reference's output form; the
    copy points gather x by row_token (the HIP path reads x in place)."""

    def run(inp):
        x, plan = inp["x"], inp["plan"]
        dev, n = x.device, x.shape[0] * inp["topk"]
        i32 = dict(dtype=torch.int32, device=dev)
        src2dst, rows = torch.empty(n, **i32), torch.empty(n, **i32)
        tiles = torch.empty(2 * plan.max_ctas + 3, **i32)
        row_token = torch.zeros(plan.rows, **i32)
        gammas = torch.zeros(plan.rows, dtype=torch.float32, device=dev)
        _strix_op("inkling_moe_route")(
            src2dst, gammas, rows, tiles, row_token, torch.zeros(1024, **i32), inp["counts"], x,
            inp["gate"], inp["bias"], inp["bounds"], None, None, None, inp["topk"], 8.0,
            plan.tile, plan.max_ctas)
        values = row_token if inp["gather"] else x[row_token.long()]
        return (_canon_route if canon else _route_outputs)(inp, (src2dst, gammas, rows, tiles),
                                                           values)

    return run


case(Case(
    "inkling_route_fused", "models.inkling2.moe", ("inkling_moe_route",),
    {**{f"gather-t{t}": {"tokens": t} for t in (1, 2, 4, 8, 16)},
     **{f"copy-t{t}": {"tokens": t, "gather": False} for t in (1, 2, 8)}},
    _ink_route_build, _ink_route_fused_ref,
    hip={"inkling_moe_route": _ink_route_hip(canon=False)}, hip_tol=BITWISE,
    cost=lambda i: Cost(i["gate"].numel() * 2 + i["x"].numel() * 2 * (1 + i["topk"])),
    calls_per_token="48 layer visits per step (HIP inkling_moe_route)",
))


def _canon_route(inp, routing, values):
    """Unfused route outputs keyed by (token, slot): the row order inside a
    tile is atomic order there, so rows are compared through src2dst."""
    src2dst, gammas, rows, tiles = routing
    mc = inp["plan"].max_ctas
    dst = src2dst.long()
    tile_of = (dst // inp["plan"].tile).clamp_min(0)
    out = {"expert": torch.where(dst >= 0, tiles[tile_of], -1), "gammas": gammas[dst],
           "num_tiles": tiles[2 * mc : 2 * mc + 3]}
    out["values" if not inp["gather"] else "row_token"] = values[dst]
    return out


def _ink_route_unfused_ref(mod, inp):
    return _ink_route_hip(canon=True)(inp)


case(Case(
    "inkling_scatter", "models.inkling2.moe", ("inkling_moe_route",),
    {**{f"gather-t{t}": {"tokens": t} for t in (3, 8, 64)},
     **{f"copy-t{t}": {"tokens": t, "gather": False} for t in (3, 8, 96, 384, 2048)}},
    _ink_route_build, _ink_route_unfused_ref,
    hip={"inkling_moe_route": _ink_route_hip(canon=True)}, hip_tol=BITWISE,
    cost=lambda i: Cost(i["x"].numel() * 2 * (1 + (0 if i["gather"] else i["topk"]))),
    calls_per_token="48 layer visits per step (HIP inkling_moe_route)",
))


def _ink_gemm_build(gen, tokens, fmt, which, tile=None, small=True):
    e_all, topk = INKLING["experts"], INKLING["topk"]
    e = min(16, e_all) if small else e_all
    plan = expert_plan(tokens, topk, e_all, tile)
    ids = route_ids(tokens, e, topk, gen, share=0.3)
    lay = tile_layout(ids, e, plan)
    h, inter = INKLING["hidden"], INKLING["inter"]
    n, k = (2 * inter, h) if which == "w13" else (h, inter)
    inp = dict(act=_randn((plan.rows, k), gen), layout=lay, fmt=fmt, n=n, k=k, ids=ids)
    if fmt == "nvfp4":
        inp["w"], inp["s"], inp["amax"], inp["den"] = nvfp4_experts(e, n, k, gen)
    else:
        inp["w"], inp["s"] = mxfp8_experts(e, n, k, gen)
    return inp


def _ink_gemm_ref(mod, inp):
    lay = inp["layout"]
    if inp["fmt"] == "nvfp4":
        if lay.plan.tile >= 64:
            return _ink_hip("nvfp4_moe_wmma")(inp)
        op = "inkling_moe_gemv" if lay.plan.tile <= 16 else "inkling_moe_gemm"
        return _ink_v2(op)(inp)
    if lay.plan.tile >= 64:
        return _ink_hip("mxfp8_moe_wmma")(inp)
    return _ink_v2("inkling_moe_gemm")(inp)


def _ink_gemm_live(mod, inp):
    return _ink_gemm_ref(mod, inp)


def _ink_hip(op_name):
    def run(inp):
        lay = inp["layout"]
        out = torch.empty((lay.plan.rows, inp["n"]), dtype=torch.bfloat16, device=inp["act"].device)
        op = _strix_op(op_name)
        if inp["fmt"] == "nvfp4":
            op(out, inp["act"], inp["w"], inp["s"], inp["amax"], inp["den"], lay.tiles,
               lay.plan.max_ctas, lay.plan.tile)
        else:
            op(out, inp["act"], inp["w"], inp["s"], lay.tiles, lay.plan.max_ctas, lay.plan.tile)
        return {"out": out}

    return run


def _ink_v2(op_name):
    """strix::inkling_moe_gemv / inkling_moe_gemm (P4 T1): plain bf16 rows,
    NVFP4 or MXFP8, any tile the op takes (GEMV <= 16 rows, GEMM v2 all)."""

    def run(inp):
        lay = inp["layout"]
        out = torch.empty((lay.plan.rows, inp["n"]), dtype=torch.bfloat16, device=inp["act"].device)
        nv = inp["fmt"] == "nvfp4"
        args = (out, inp["act"], inp["w"], inp["s"], inp["amax"] if nv else None,
                inp["den"] if nv else None, lay.tiles, lay.plan.max_ctas, lay.plan.tile, None,
                0.0, 0.0, None)
        if op_name == "inkling_moe_gemv":
            _strix_op(op_name)(*args, None, None, None, 8)
        else:
            _strix_op(op_name)(*args, 0)
        return {"out": out}

    return run


def _gemm_cost(i):
    sg = 16 if i["fmt"] == "nvfp4" else 32
    bpw = 0.5 if i["fmt"] == "nvfp4" else 1
    ids = i["ids"].reshape(-1)
    touched = int(torch.unique(ids).numel())
    per_expert = int(i["n"] * i["k"] * bpw) + i["n"] * (i["k"] // sg)
    rows = int(i["layout"].valid.sum())
    return Cost(touched * per_expert + rows * (i["k"] + i["n"]) * 2, 2 * rows * i["n"] * i["k"])


def _gemm_mask(i):
    return {"out": i["layout"].valid[:, None]}


_GEMM_POINTS_DECODE = {f"{w}-t{t}": {"tokens": t, "which": w}
                       for w in ("w13", "w2") for t in (1, 2, 4, 8)}
case(Case(
    "nvfp4_gemv_tile", "models.inkling2.moe", ("nvfp4_moe_gemv",),
    {**{k: dict(v, fmt="nvfp4") for k, v in _GEMM_POINTS_DECODE.items()},
     **{f"{w}-t{t}": {"tokens": t, "which": w, "fmt": "nvfp4"} for w in ("w13", "w2")
        for t in (16, 32, 64)}},
    _ink_gemm_build, _ink_gemm_ref, live=_ink_gemm_live,
    hip={"nvfp4_moe_gemv": _ink_hip("nvfp4_moe_gemv"),
         "inkling_moe_gemv": _ink_v2("inkling_moe_gemv"),
         "inkling_moe_gemm": _ink_v2("inkling_moe_gemm")}, tol=BF16_REORDER, masks=_gemm_mask,
    cost=_gemm_cost,
    calls_per_token="fallback only (STRIX_INKLING2_HIP_GEMV=0): nvfp4_moe_gemv takes tile 16, "
                    "<= 152 tiles",
))
case(Case(
    "nvfp4_bmm", "models.inkling2.moe", ("nvfp4_moe_wmma", "inkling_moe_gemm"),
    {**{f"{w}-t{t}": {"tokens": t, "which": w, "fmt": "nvfp4"} for w in ("w13", "w2")
        for t in (96, 128, 256, 384)},
     **{f"{w}-t512-tile64": {"tokens": 512, "which": w, "fmt": "nvfp4", "tile": 64}
        for w in ("w13", "w2")}},
    _ink_gemm_build, _ink_gemm_ref, live=_ink_gemm_live,
    hip={"nvfp4_moe_wmma": _ink_hip("nvfp4_moe_wmma"),
         "inkling_moe_gemm": _ink_v2("inkling_moe_gemm")}, tol=BF16_REORDER, masks=_gemm_mask,
    hip_tol=NVFP4_BF16_WEIGHTS, cost=_gemm_cost,
    calls_per_token="2 per NVFP4 visit x 44 for 65-384 token batches (tile 16 past 152 tiles, "
                    "tile 32)",
    note="hip:nvfp4_moe_wmma needs tile >= 64: compare at the tile64 points",
))
case(Case(
    "mxfp8_gemv", "models.inkling2.moe", ("inkling_moe_gemv",),
    {k: dict(v, fmt="mxfp8") for k, v in _GEMM_POINTS_DECODE.items()},
    _ink_gemm_build, _ink_gemm_ref, live=_ink_gemm_live, tol=BF16_REORDER, masks=_gemm_mask,
    hip={"inkling_moe_gemv": _ink_v2("inkling_moe_gemv"),
         "inkling_moe_gemm": _ink_v2("inkling_moe_gemm")},
    cost=_gemm_cost,
    calls_per_token="2 per MXFP8 visit x 4 (layers 20-23) at <= 8 tokens (tile 16, <= 64 tiles)",
    note="hip:inkling_moe_gemv (P4 T1) is the HIP sibling; raon_moe_mxfp8_decode is Raon-only",
))
case(Case(
    "mxfp8_bmm", "models.inkling2.moe", ("mxfp8_moe_wmma", "inkling_moe_gemm"),
    {**{f"{w}-t{t}": {"tokens": t, "which": w, "fmt": "mxfp8"} for w in ("w13", "w2")
        for t in (16, 64, 128, 256, 384)},
     **{f"{w}-t512-tile64": {"tokens": 512, "which": w, "fmt": "mxfp8", "tile": 64}
        for w in ("w13", "w2")}},
    _ink_gemm_build, _ink_gemm_ref, live=_ink_gemm_live,
    hip={"mxfp8_moe_wmma": _ink_hip("mxfp8_moe_wmma"),
         "inkling_moe_gemm": _ink_v2("inkling_moe_gemm")}, tol=BF16_REORDER, masks=_gemm_mask,
    cost=_gemm_cost,
    calls_per_token="2 per MXFP8 visit x 4 for 9-384 token batches",
    note="hip:mxfp8_moe_wmma needs tile >= 64: compare at the tile64 points",
))


def _situ_build(gen, tokens, small=True):
    topk, inter = INKLING["topk"], INKLING["inter"]
    plan = expert_plan(tokens, topk, INKLING["experts"])
    lay = tile_layout(route_ids(tokens, INKLING["experts"], topk, gen), INKLING["experts"], plan,
                      torch.rand(tokens * topk, generator=gen))
    return dict(x=_randn((plan.rows, 2 * inter), gen, scale=3.0), layout=lay)


def _situ_ref(mod, inp):
    lay = inp["layout"]
    v = inp["x"].float()
    g, u = v[:, 0::2], v[:, 1::2]
    sg = torch.sigmoid(g)
    out = ((4.0 * torch.tanh(g / 4.0) * sg) * (25.0 * torch.tanh(u / 25.0)) * lay.gammas[:, None]).to(
        torch.bfloat16
    )
    return {"out": out}


case(Case(
    "situ_bf16", "models.inkling2.moe", ("inkling_moe_gemm",),
    {f"t{t}": {"tokens": t} for t in (3, 64, 128, 384)},
    _situ_build, _situ_ref,
    masks=lambda i: {"out": i["layout"].valid[:, None]},
    cost=lambda i: Cost(int(i["layout"].valid.sum()) * INKLING["inter"] * 6),
    calls_per_token="1 per visit where w13 has no SwiGLU epilogue: NVFP4 65-384 tokens, MXFP8 "
                    "<= 384",
))


# Inkling 2 Mini loop controllers ------------------------------------------


def _loop_build(gen, tokens, streams, small=True):
    d, r = INKLING["hidden"], INKLING["loop_rank"]
    if streams == 3:  # local layers: one dest and norm weight for the three streams
        dest = torch.randn((1, tokens, d), generator=gen).expand(3, -1, -1)
        norm = _randn((1, d), gen).expand(3, -1)
    else:
        dest = torch.randn((streams, tokens, d), generator=gen)
        norm = _randn((streams, d), gen)
    return dict(
        dest=dest, norm=norm, message=torch.randn((streams, tokens, d), generator=gen),
        down=_randn((streams, r, 2 * d), gen, scale=0.02),
        up=_randn((streams, 2 * d, r), gen, scale=0.05), eps=1e-6, tokens=tokens,
    )


def _dev_expand(inp, device):
    """`_dev` keeping stride-0 expansions (to() materializes nothing)."""
    out = _dev(inp, device)
    for k in ("dest", "norm"):
        v = inp[k]
        if v.stride(0) == 0:
            out[k] = v[:1].to(device).expand(v.shape)
    return out


def _loop_unfused_ref(mod, inp):
    pair = mod.pair_rms_norm(inp["dest"], inp["message"])
    hidden = torch.bmm(pair, inp["down"].transpose(1, 2))
    gf = torch.bmm(hidden, inp["up"].transpose(1, 2), out_dtype=torch.float32)
    return {"out": mod.blend_rms_norm(inp["dest"], inp["message"], gf, inp["norm"], inp["eps"])}


def _loop_cost(i):
    s, t, d = i["message"].shape
    r = INKLING["loop_rank"]
    return Cost(s * (2 * 2 * d * r * 2 + t * d * (4 + 4 + 2)), s * t * 2 * (2 * d * r * 2))


def _loop_split(inp):
    """2-launch split-K HIP blend (`inkling_loop_split`, 1-16 tokens)."""
    m = inp["message"]
    out = torch.empty(m.shape, dtype=torch.bfloat16, device=m.device)
    ws = torch.zeros(512, dtype=torch.int32, device=m.device)
    _strix_op("inkling_loop_split")(out, ws, inp["dest"], m, inp["down"], inp["up"], inp["norm"],
                                    1e-6, inp["eps"])
    return {"out": out}


def _loop_hip(inp):
    """P4 T1b: the whole blend in one HIP launch (`inkling_loop_blend`, 1-64 tokens)."""
    m = inp["message"]
    out = torch.empty(m.shape, dtype=torch.bfloat16, device=m.device)
    ws = torch.zeros(512, dtype=torch.int32, device=m.device)
    _strix_op("inkling_loop_blend")(out, ws, inp["dest"], m, inp["down"], inp["up"], inp["norm"],
                                    1e-6, inp["eps"], 0)
    return {"out": out}


def _loop_big(inp):
    """P4 lever C: the blend for prefill-sized batches (`inkling_loop_big`)."""
    m = inp["message"]
    out = torch.empty(m.shape, dtype=torch.bfloat16, device=m.device)
    _strix_op("inkling_loop_big")(out, inp["dest"], m, inp["down"], inp["up"], inp["norm"], 1e-6,
                                  inp["eps"])
    return {"out": out}


_LOOP_HIP = {
    "inkling_loop_split": _loop_split,
    "inkling_loop_blend": _loop_hip,
    "inkling_loop_big": _loop_big,
}
_LOOP_NOTE = "2 blend calls (3 + 1 streams) per core visit of passes 2-3: 24 visits per step"
case(Case(
    "inkling_loop_unfused", "models.inkling2.loop",
    ("inkling_pair_rms_norm", "inkling_blend_rms_norm"),
    {f"s{s}-t{t}": {"tokens": t, "streams": s}
     for s in (3, 1) for t in (1, 2, 3, 8, 16, 64, 192, 320, 384, 2048, 8192)},
    _loop_build, _loop_unfused_ref, cost=_loop_cost,
    calls_per_token=_LOOP_NOTE + " (65-192 tokens unfused; 1-4 split, 5-64 blend, 193+ big)",
    hip=_LOOP_HIP, hip_tol=LOOP_BF16_HIDDEN,
    note="HIP unfused norm + bmm reference against hip:inkling_loop_split, blend, and big",
))


# Qwen4-35B-A3B / Qwen3.8-Flash-Next hyper-connections ---------------------


def _hc_build(gen, rows, model="flash_next", small=True):
    cfg = FLASH_NEXT_HC if model == "flash_next" else QWEN4_HC
    hc, c = cfg["hc"], cfg["c"]
    down = _randn((rows, 512), gen)
    return dict(residual=_randn((rows, hc * c), gen), block=_randn((rows, c), gen),
                inj=down[:, 256 : 256 + hc], norm=_randn((hc * c,), gen), hc=hc)


def _hc_ref(mod, inp):
    res = inp["residual"]
    out = res.new_empty(res.shape)
    y = res.new_empty(res.shape)
    _strix_op("hc_combine_norm_bf16")(out, y, res, inp["block"], inp["inj"], inp["norm"], 1e-6,
                                      inp["hc"])
    return {"out": out, "y": y}


case(Case(
    "hc_combine_norm", "models.qwen4.exp", ("hc_combine_norm_bf16",),
    {f"{m}-r{r}": {"rows": r, "model": m} for m in ("flash_next", "qwen4") for r in (512, 2048, 8192,
                                                                                     16384)},
    _hc_build, _hc_ref,
    cost=lambda i: Cost(i["residual"].numel() * 2 * 3 + i["block"].numel() * 2),
    calls_per_token="prefill >= 512 rows: 97 sites per step on Flash-Next, 1 (the last) on "
                    "Qwen4-35B-A3B (hc_prefill_mix takes the 80 others)",
))


# Qwen GDN RecoverSSM -----------------------------------------------------


def _gdn_build(gen, batch, window, model="qwen3.6", small=True):
    cfg = QWEN36 if model == "qwen3.6" else QWEN38
    h, hv, d = cfg["k_heads"], cfg["v_heads"], cfg["head"]
    t = batch * window
    blocks = batch + 2
    return dict(
        q=_randn((1, t, h, d), gen), k=_randn((1, t, h, d), gen), v=_randn((1, t, hv, d), gen),
        a=_randn((t, hv), gen), b=_randn((t, hv), gen),
        A_log=torch.randn(hv, generator=gen) * 0.5, dt_bias=torch.randn(hv, generator=gen) * 0.5,
        state=torch.randn((blocks, hv, d, d), generator=gen) * 0.1,
        corr=torch.zeros((blocks, hv, window, d)), key=torch.zeros((blocks, h, window, d)),
        decay=torch.zeros((blocks, hv, window)),
        qsl=torch.arange(0, t + 1, window, dtype=torch.int32),
        idx=torch.arange(1, batch + 1, dtype=torch.int32), window=window,
    )


def _gdn_verify_ref(mod, inp):
    out = mod.gdn_recoverssm_verify(
        inp["q"], inp["k"], inp["v"], inp["a"], inp["b"], inp["A_log"], inp["dt_bias"],
        inp["state"], inp["corr"], inp["key"], inp["decay"], inp["qsl"], inp["idx"], inp["window"])
    return {"out": out, "corr": inp["corr"], "key": inp["key"], "decay": inp["decay"]}


def _gdn_verify_hip(inp):
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    out = torch.empty_like(inp["v"])
    _strix_op("gdn_recoverssm_verify_bf16")(
        inp["q"][0], inp["k"][0], inp["v"][0], inp["a"], inp["b"], inp["A_log"], inp["dt_bias"],
        inp["state"], inp["corr"], inp["key"], inp["decay"], inp["qsl"], inp["idx"].long(), out[0],
        inp["q"].shape[-1] ** -0.5, NULL_BLOCK_ID)
    return {"out": out, "corr": inp["corr"], "key": inp["key"], "decay": inp["decay"]}


case(Case(
    "gdn_recoverssm_verify", "gdn_recoverssm", ("_gdn_recoverssm_verify_kernel",),
    {f"{m}-b{b}-w{w}": {"batch": b, "window": w, "model": m} for m in ("qwen3.6", "qwen3.8")
     for b in (1, 4, 8) for w in (4, 8)},
    _gdn_build, _gdn_verify_ref, hip={"gdn_recoverssm_verify_bf16": _gdn_verify_hip},
    # out is bf16 (fp32 reduction order can flip 1 bf16 ULP at rounding midpoints);
    # corr, key and decay are fp32 and stay under FP32_REORDER.
    hip_tol={"out": BF16_REORDER, "corr": FP32_REORDER, "key": FP32_REORDER, "decay": FP32_REORDER},
    cost=lambda i: Cost(i["idx"].numel() * i["state"][0].numel() * 4),
    calls_per_token="fallback only: gdn_recoverssm_verify_bf16 takes K = V = 128",
))


def _gdn_commit_build(gen, batch, window, model="qwen3.6", layers=2, small=True):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    cfg = QWEN36 if model == "qwen3.6" else QWEN38
    h, hv, d = cfg["k_heads"], cfg["v_heads"], cfg["head"]
    layers = layers if small else cfg["gdn_layers"]
    blocks = 2 * batch + 2
    conv_dim = 2 * h * d + hv * d
    conv_shape = (blocks, conv_dim, 3 + window - 1) if is_conv_state_dim_first() else (
        blocks, 3 + window - 1, conv_dim)
    kv = []
    for _ in range(layers):
        kv.append((
            _randn(conv_shape, gen),
            torch.randn((blocks, hv, d, d), generator=gen) * 0.1,
            torch.randn((blocks, hv, window, d), generator=gen),
            torch.randn((blocks, h, window, d), generator=gen) * 0.1,
            torch.rand((blocks, hv, window), generator=gen),
        ))
    accepted = torch.randint(1, window + 1, (batch,), generator=gen, dtype=torch.int32)
    return dict(kv=kv, accepted=accepted, idx=torch.arange(1, batch + 1, dtype=torch.int32),
                qsl=torch.arange(0, batch * window + 1, window, dtype=torch.int32),
                window=window, batch=batch)


def _gdn_commit_dev(inp, device):
    out = dict(inp)
    out["kv"] = [tuple(t.to(device) for t in layer) for layer in inp["kv"]]
    for k in ("accepted", "idx", "qsl"):
        out[k] = inp[k].to(device)
    return out


def _gdn_commit_ref(mod, inp):
    import types

    layers = [types.SimpleNamespace(kv_cache=kv) for kv in inp["kv"]]
    ctx = mod.GDNRecoverSSMCommitContext.create(layers, spec_query_len=inp["window"],
                                                max_num_reqs=inp["batch"])
    ctx.commit(inp["accepted"], inp["idx"], inp["qsl"])
    return {f"state{i}": kv[1] for i, kv in enumerate(inp["kv"])}


case(Case(
    "gdn_recoverssm_commit", "gdn_recoverssm", ("_commit_gdn_state_kernel",),
    {f"{m}-b{b}-w{w}": {"batch": b, "window": w, "model": m} for m in ("qwen3.6", "qwen3.8")
     for b in (1, 4, 8) for w in (4, 8)},
    _gdn_commit_build, _gdn_commit_ref,
    cost=lambda i: Cost(len(i["kv"]) * i["batch"] * 2 * i["kv"][0][1][0].numel()
                        * i["kv"][0][1].element_size()),
    calls_per_token="1 launch per speculative step over all GDN layers (30 / 48), eager after "
                    "sampling (with the fork's plan and conv-compact kernels)",
    note="state blocks of the accepted requests are compared; the fork's two Triton kernels run "
         "in both",
))


# TRITON_ATTN unified attention -------------------------------------------


def _attn_build(gen, seqs, q_len, ctx, head=128, gqa=4, kv_heads=8, block=16, small=True):
    nq = kv_heads * gqa
    blocks_per = -(-ctx // block)
    nblocks = seqs * blocks_per + 1
    t = seqs * q_len
    return dict(
        q=_randn((t, nq, head), gen), out=torch.zeros((t, nq, head), dtype=torch.bfloat16),
        kc=_randn((nblocks, block, kv_heads, head), gen),
        vc=_randn((nblocks, block, kv_heads, head), gen),
        cu=torch.arange(0, t + 1, q_len, dtype=torch.int32),
        seqused=torch.full((seqs,), ctx, dtype=torch.int32),
        bt=(torch.arange(seqs * blocks_per, dtype=torch.int32) + 1).reshape(seqs, blocks_per),
        q_len=q_len, ctx=ctx,
    )


def _attn_ref(mod, inp):
    out = inp["out"]
    mod.unified_attention(
        inp["q"], inp["kc"], inp["vc"], out, inp["cu"], inp["q_len"], inp["seqused"], inp["ctx"],
        inp["q"].shape[-1] ** -0.5, True, (-1, -1), inp["bt"], 0, None, None, None)
    return {"out": out}


case(Case(
    "unified_attention", "triton_unified_attention", ("kernel_unified_attention", "reduce_segments"),
    {"draft-h128g4-s1-q8-c2048": {"seqs": 1, "q_len": 8, "ctx": 2048},
     "mixed-h128g4-s4-q32-c4096": {"seqs": 4, "q_len": 32, "ctx": 4096},
     "flashnext-h256g12-s1-q1-c8192": {"seqs": 1, "q_len": 1, "ctx": 8192, "head": 256, "gqa": 12,
                                       "kv_heads": 2}},
    _attn_build, _attn_ref, tol=Tol(rtol=2.0**-7, atol_rms=2e-3),
    cost=lambda i: Cost(i["seqused"].sum().item() * i["kc"].shape[2] * i["kc"].shape[3] * 2 * 2,
                        4 * i["q"].shape[0] * i["q"].shape[1] * i["q"].shape[2] * i["ctx"]),
    calls_per_token="batches no strix attention kernel takes: fp8 KV, geometries without a HIP "
                    "row (head 256 GQA 12, head 256 GQA 4 draft), 17-63 query mixed batches",
    note="bf16 KV, 2D path (no segment buffers); the backend's split-KV (3D) launch needs "
         "softmax_segm_* buffers: T6 extends this case",
))


# ------------------------------------------------------------------ runner


def _to_device(case_obj: Case, inp: dict, device) -> dict:
    if case_obj.name == "gdn_recoverssm_commit":
        return _gdn_commit_dev(inp, device)
    if case_obj.module == "models.inkling2.loop":
        return _dev_expand(inp, device)
    return _dev(inp, device)


def build_inputs(name: str, point: str, seed: int = 0, small: bool = True, device=None) -> dict:
    """The inputs of `point`, built on the CPU from `seed` (same seed, same
    bytes) and moved to `device` when given."""
    c = CASES[name]
    gen = torch.Generator().manual_seed(seed)
    inp = c.build(gen, small=small, **c.points[point])
    return _to_device(c, inp, device) if device is not None else inp


def _candidate(c: Case, candidate: str) -> tuple[Callable[[dict], dict], Any]:
    """(function of the inputs, its tolerance)."""
    if candidate == "live":
        mod = importlib.import_module(f"strix_vllm.{c.module}")
        fn = c.live or c.ref
        return (lambda inp: fn(mod, inp)), c.tol
    if candidate.startswith("hip:"):
        name = candidate[4:]
        if name not in c.hip:
            raise KeyError(f"{c.name} has no HIP sibling {name!r}; have {sorted(c.hip)}")
        return c.hip[name], c.hip_tol
    if candidate.startswith("py:"):
        modname, fn_name = candidate[3:].rsplit(":", 1)
        return getattr(importlib.import_module(modname), fn_name), c.tol
    raise ValueError(f"candidate {candidate!r}: live, hip:<name> or py:<module>:<fn>")


def run_case(name: str, point: str, candidate: str = "live", seed: int = 0, tol: Any = None,
             small: bool = True) -> dict[str, Report]:
    """Live `strix_vllm.<module>` against `candidate` at one point (GPU)."""
    import strix  # noqa: F401  (registers torch.ops.strix before live refs run)

    c = CASES[name]
    dev = torch.device("cuda")
    ref_mod = importlib.import_module(f"strix_vllm.{c.module}")
    fn, cand_tol = _candidate(c, candidate)
    inp_ref = build_inputs(name, point, seed, small, dev)
    ref = c.ref(ref_mod, inp_ref)
    ref = {k: v.clone() for k, v in ref.items()}
    inp_got = build_inputs(name, point, seed, small, dev)
    got = fn(inp_got)
    torch.cuda.synchronize()
    masks = c.masks(inp_ref) if c.masks else None
    return compare_outputs(ref, got, tol if tol is not None else cand_tol, masks)


def assert_parity(name: str, point: str, candidate: str = "live", **kw) -> None:
    reports = run_case(name, point, candidate, **kw)
    bad = [str(r) for r in reports.values() if not r.ok]
    assert not bad, f"{name}/{point} vs {candidate}:\n" + "\n".join(bad)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("case", nargs="?")
    p.add_argument("--point", action="append", help="point name (repeat); default every point")
    p.add_argument("--candidate", default="live", help="live, hip:<name> or py:<module>:<fn>")
    p.add_argument("--tol", help='"bitwise" or "atol,rtol[,atol_rms]" (default: the case\'s)')
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--full", action="store_true", help="every expert (as many bytes as the model)")
    p.add_argument("--list", action="store_true")
    a = p.parse_args(argv)
    if a.list or not a.case:
        for c in CASES.values():
            hip = f" hip: {', '.join(c.hip)}" if c.hip else ""
            print(f"{c.name:24s} {c.module:26s} {' '.join(c.kernels)}{hip}")
            print(f"{'':24s} points: {' '.join(c.points)}")
        return 0
    if not HAVE_GPU:
        print("p4_parity: no GPU, nothing to run", file=sys.stderr)
        return 2
    tol = Tol.parse(a.tol) if a.tol else None
    failed = 0
    for point in a.point or list(CASES[a.case].points):
        reports = run_case(a.case, point, a.candidate, a.seed, tol, small=not a.full)
        for r in reports.values():
            print(f"{a.case}/{point} vs {a.candidate}: {r}")
            failed += not r.ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
