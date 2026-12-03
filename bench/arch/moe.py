# SPDX-License-Identifier: GPL-3.0-only
"""MoE expert cases for the architecture profiler (GPU).

One case is one MoE block type at one token count: a whole expert pass on
synthetic experts of the checkpoint's E, hidden, intermediate, top-k and
format, with random top-k routing (Options.seed). Three columns:

- strix: what the plugin's experts class runs at that token count
  (python/strix_vllm/moe.py: StrixTritonExperts, StrixTritonWNA16Experts,
  StrixFp8Experts, StrixInt8Experts): moe_align_block_size, the w13 GEMM with
  the gate-and-mul fused, the w2 GEMM with the routing weights, moe_sum; tiles
  from the plugin's own pickers (strix_blocks, wna16_blocks, fp8_blocks,
  fp8_raw_blocks), its strix_moe_ok floors and weight padding (_pad_rows,
  _pad_fp8_rows). Where the plugin hands a batch back to Triton, this column
  is Triton on the plugin's weights, with backend "triton".
- stock: vLLM's Triton fused_moe for the format (fused_experts_impl:
  activation quantize, both fused_moe_kernel launches, the separate
  activation kernel, moe_sum) on unpadded weights.
- floor: up to DECODE_MAX_ROWS tokens, the bytes of the experts the routing
  touches (both GEMMs, distinct experts averaged over the routings) read
  once at READ_GBPS; above, hipBLASLt bf16 on the routed rows as two dense
  GEMMs (tokens x top_k rows through [2I, H] and [H, I]), the compute an
  ideal grouped GEMM does (the read floor stays in extra["read_floor_us"]).

Second numbers go in `extra`: the w4a8 int4 takeover (architecture-gated)
and vLLM's Triton path where the int8 decode / prefill kernels run.

Inkling 2's NVFP4 / MXFP8 experts: the strix column is the plugin's whole
`inkling2_moe.moe_forward` (the port's router and scatter, both expert GEMMs
with the softcapped SwiGLU, combine) on a stand-in Inkling2MoE whose router
picks exactly the routing's experts (one-hot gate rows, a token's chosen
experts set in its row of x). No stock column: no kernel outside the plugin
runs NVFP4 experts on gfx1151 (docs/kernels.md). The same path times other
checkpoints in these formats (Raon-1-mini MXFP8 with SiTU = the softcapped
SwiGLU at caps 4 / 25, Qwen3.8-Flash-Next modelopt NVFP4 with plain SwiGLU).
Where the port's route kernels refuse the block (their `tl.arange(0, TOPK)`
needs a power-of-two top_k: Raon 6, Flash-Next 10), the strix column is the
experts and combine on the port's layout built on the host from the routing
(`_host_layout`), without a route, and `route_us` a torch router; the note
says so.

Decode-sized batches cycle over several routings per timed launch; when all
E experts together fit the cache, over several weight sets as well.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import torch

from . import timing
from .linear import err, fp8_fill, free_bytes
from .schema import (
    BF16,
    DECODE_MAX_ROWS,
    DECODE_SEQS,
    FP8_BLOCK,
    FP8_CHANNEL,
    HIP,
    INT4,
    INT8,
    MOE,
    MXFP4,
    MXFP8,
    NVFP4,
    TRITON,
    Layer,
    Options,
    Timing,
)

FAMILIES = (MOE,)

_KERNEL_BENCHES = Path(__file__).resolve().parents[1] / "kernels"
# Routings per timed launch at decode sizes (each touches a fresh expert set).
_DECODE_ROUTINGS = 4
# strix_vllm/moe.py StrixTritonWNA16Experts._apply_w4a8: w4a8_blocks()
# (64x256 unless STRIX_MOE_W4A8_BLOCK says otherwise).
_W4A8_BLOCK = (64, 256)
# The gated activations the plugin's w13 epilogue fuses (moe.py `_FUSED`).
_FUSED = ("silu", "gelu_tanh")
# Config activation names -> vLLM MoEActivation values.
_ACT_NAMES = {
    None: "silu",
    "silu": "silu",
    "swiglu": "silu",
    "gelu_pytorch_tanh": "gelu_tanh",
    "gelu_tanh": "gelu_tanh",
}
_STOCK_KERNEL = "fused_experts_impl: 2x Triton fused_moe_kernel + activation"


class _NotTaken(Exception):
    """The plugin's experts class does not take this block at any size."""


class _NoStock(Exception):
    """No stock kernel is timed for this block (the message says why)."""


@dataclasses.dataclass(frozen=True)
class _Spec:
    fmt: str
    e: int
    hidden: int
    inter: int
    top_k: int
    act: str
    group: int  # int4 scale group; 0 = none / per channel
    bias: bool
    archs: tuple[str, ...]
    zero_point: bool = False
    act_stated: bool = True  # False: config names no activation, silu assumed
    # Inkling 2 (NVFP4 / MXFP8): SwiGLU softcaps and the router scale
    gate_cap: float = 0.0
    up_cap: float = 0.0
    route_scale: float = 1.0


# One timed run: (extra key or None for the strix / stock column, kernel,
# backend, extra fields, calls: one per routing / weight set).
_Run = tuple[str | None, str, str, dict[str, Any], list[Callable[[], Any]]]


@dataclasses.dataclass
class _Path:
    # (rows, routings) -> the runs at that token count, buffers included.
    plan: Callable[[int, list], list[_Run]]
    note: str | None = None


# ---------------------------------------------------------------- spec


def _act(v: Any) -> str:
    key = v.lower() if isinstance(v, str) else v
    return _ACT_NAMES.get(key, key if isinstance(key, str) else "silu")


def _archs(layer: Layer) -> tuple[str, ...]:
    v = layer.geometry.get("architectures", layer.geometry.get("architecture"))
    if isinstance(v, str):
        return (v,)
    return tuple(str(a) for a in v) if isinstance(v, (list, tuple)) else ()


def _spec(layer: Layer) -> tuple[_Spec | None, str | None]:
    g, shape = layer.geometry, layer.shape
    e = g.get("experts") or (shape[0] if len(shape) == 3 else None)
    hidden = g.get("hidden") or (shape[2] if len(shape) == 3 else None)
    inter = g.get("intermediate") or (shape[1] if len(shape) == 3 else None)
    top_k = g.get("top_k")
    vals = (e, hidden, inter, top_k)
    if not all(isinstance(v, int) and v > 0 for v in vals):
        return None, f"needs experts / hidden / intermediate / top_k, got {vals}"
    if top_k > e:
        return None, f"top_k {top_k} > experts {e}"
    group = g.get("group_size")
    return (
        _Spec(
            fmt=layer.fmt,
            e=e,
            hidden=hidden,
            inter=inter,
            top_k=top_k,
            act=_act(g.get("activation")),
            group=int(group) if isinstance(group, int) and group > 0 else 0,
            bias=bool(g.get("bias")),
            archs=_archs(layer),
            zero_point=bool(g.get("zero_point")),
            act_stated=g.get("activation") is not None or layer.fmt in (NVFP4, MXFP8),
            gate_cap=float(g.get("gate_cap") or 0.0),
            up_cap=float(g.get("up_cap") or 0.0),
            route_scale=float(g.get("route_scale") or 1.0),
        ),
        None,
    )


def _mat_bytes(fmt: str, n: int, k: int, group: int) -> int:
    """Bytes of one expert's [N, K] matrix as the plugin stores it."""
    g = group or k
    if fmt == BF16:
        return 2 * n * k
    if fmt == FP8_BLOCK:
        return n * k + 4 * (-(-n // 128)) * (-(-k // 128))
    if fmt == FP8_CHANNEL:
        return n * k + 4 * n
    if fmt == INT4:
        return n * k // 2 + 2 * n * (k // g)
    if fmt == INT8:
        return n * k + 4 * n
    if fmt == MXFP4:
        return n * k // 2 + n * k // 32
    if fmt == NVFP4:
        return n * k // 2 + n * k // 16
    if fmt == MXFP8:
        return n * k + n * k // 32
    return 0


def _expert_bytes(s: _Spec) -> int:
    """w13 [2I, H] plus w2 [H, I] of one expert."""
    return _mat_bytes(s.fmt, 2 * s.inter, s.hidden, s.group) + _mat_bytes(
        s.fmt, s.hidden, s.inter, s.group
    )


# ---------------------------------------------------------------- plugin gates


def _plugin():
    import strix_vllm
    from strix_vllm import moe as p

    return strix_vllm, p


def _arch_gate(op: str, archs: tuple[str, ...]) -> bool:
    """strix_vllm.model_gate without a vLLM config: STRIX_DISABLE wins, then
    STRIX_ENABLE, then the ARCH_GATED list against the layer's architectures."""
    sv, _ = _plugin()
    if sv.disabled(op):
        return False
    if op in sv._env_names("STRIX_ENABLE"):
        return True
    return any(a in sv.ARCH_GATED[op] for a in archs)


def _common_bad(s: _Spec) -> list[str]:
    bad = []
    if s.act not in _FUSED:
        bad.append(f"activation {s.act} is not fused")
    if s.bias:
        bad.append("bias")
    return bad


def _bf16_bad(s: _Spec) -> list[str]:
    """Shape checks of StrixTritonExperts._strix_ok (strix_vllm/moe.py)."""
    bad = _common_bad(s)
    if s.hidden % 64 or s.inter % 64:
        bad.append("hidden / intermediate % 64")
    if (2 * s.inter) % 128 or s.hidden % 128:
        bad.append("N % 128")
    return bad


def _int4_bad(s: _Spec) -> list[str]:
    """Shape checks of StrixTritonWNA16Experts._strix_ok."""
    bad = _common_bad(s)
    if s.zero_point:
        bad.append("zero points")
    if s.group not in (32, 64, 128):
        bad.append(f"group {s.group or 'none'}")
    if (s.hidden // 2) % 8 or (s.inter // 2) % 8:
        bad.append("packed row % 8")
    return bad


def _fp8_bad(s: _Spec) -> list[str]:
    """Shape checks of StrixFp8Experts._strix_ok / _scales."""
    bad = _common_bad(s)
    step = 128 if s.fmt == FP8_BLOCK else 64
    if s.hidden % step or s.inter % step:
        bad.append(f"K % {step}")
    if (2 * s.inter) % 128 or s.hidden % 128:
        bad.append("N % 128")
    if s.hidden % 16 or s.inter % 16:
        bad.append("row stride % 16")
    return bad


def _int8_bad(s: _Spec) -> list[str]:
    """Shape checks of StrixInt8Experts._strix_ok."""
    bad = _common_bad(s)
    if s.hidden % 64 or s.inter % 64:
        bad.append("K % 64")
    if (2 * s.inter) % 128 or s.hidden % 128:
        bad.append("N % 128")
    return bad


def _rows_ok(s: _Spec, rows: int) -> bool:
    """The plugin's performance floor for both GEMMs (strix_moe_ok)."""
    _, p = _plugin()
    return p.strix_moe_ok(rows, 2 * s.inter, s.hidden) and p.strix_moe_ok(
        rows * s.top_k, s.hidden, s.inter
    )


# ---------------------------------------------------------------- weights


def _bf16_experts(e: int, n: int, k: int, pad: bool) -> torch.Tensor:
    """bf16 [E, N, K]; with moe_pad, through the plugin's own _pad_rows on a
    bare module (the row pitch UnquantizedFusedMoEMethod leaves)."""
    _, p = _plugin()
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(
        torch.randn(e, n, k, device="cuda", dtype=torch.bfloat16).mul_(0.02),
        requires_grad=False,
    )
    if pad:
        p._pad_rows(m, "w")
    return m.w.data


def _fp8_experts(e: int, n: int, k: int) -> torch.Tensor:
    w = torch.empty((e, n, k), dtype=torch.float8_e4m3fn, device="cuda")
    for i in range(e):
        fp8_fill(w[i])
    return w


def _fp8_scales(s: _Spec, n: int, k: int) -> torch.Tensor:
    """fp32 block scales [E, N/128, K/128] or per-channel [E, N]."""
    if s.fmt == FP8_BLOCK:
        shape = (s.e, -(-n // 128), -(-k // 128))
    else:
        shape = (s.e, n)
    return torch.rand(shape, device="cuda").mul_(0.02).add_(0.001)


def _int4_experts(e: int, n: int, k: int) -> torch.Tensor:
    """uint4 values packed into vLLM's Triton WNA16 layout (uint8
    [E, N, K/2]) with bench/kernels/moe_wna16.py's pack."""
    if str(_KERNEL_BENCHES) not in sys.path:
        sys.path.insert(0, str(_KERNEL_BENCHES))
    from moe_wna16 import pack

    return pack(torch.randint(0, 16, (e, n, k), device="cuda", dtype=torch.uint8))


def _int4_scales(s: _Spec, n: int, k: int) -> torch.Tensor:
    g = s.group or k
    return torch.rand(s.e, n, k // g, device="cuda").mul_(0.02).add_(0.001).to(torch.bfloat16)


def _int8_experts(e: int, n: int, k: int) -> torch.Tensor:
    return torch.randint(-127, 128, (e, n, k), device="cuda", dtype=torch.int8)


def _int8_scales(s: _Spec, n: int) -> torch.Tensor:
    return torch.rand(s.e, n, device="cuda").mul_(1e-3).add_(1e-4)


def _biases(s: _Spec):
    if not s.bias:
        return None, None
    b1 = torch.randn(s.e, 2 * s.inter, device="cuda", dtype=torch.bfloat16).mul_(0.02)
    b2 = torch.randn(s.e, s.hidden, device="cuda", dtype=torch.bfloat16).mul_(0.02)
    return b1, b2


# ---------------------------------------------------------------- passes


@dataclasses.dataclass
class _Bufs:
    """The activations and workspaces of one token count (vLLM hands the
    experts preallocated workspaces; they are not part of the pass)."""

    x: torch.Tensor
    out: torch.Tensor
    cache2: torch.Tensor  # [slots, I], the fused gate-and-mul output
    cache3: torch.Tensor  # [slots, H]


def _bufs(s: _Spec, rows: int) -> _Bufs:
    slots = rows * s.top_k
    dev, bf = "cuda", torch.bfloat16
    return _Bufs(
        x=torch.randn(rows, s.hidden, device=dev, dtype=bf),
        out=torch.empty(rows, s.hidden, device=dev, dtype=bf),
        cache2=torch.empty(slots, s.inter, device=dev, dtype=bf),
        cache3=torch.empty(slots, s.hidden, device=dev, dtype=bf),
    )


def _triton_flags(s: _Spec) -> dict[str, Any]:
    """fused_experts_impl arguments for the format, as vLLM's quant configs
    set them (block FP8 128x128; per-channel FP8 and int8 W8A8 with dynamic
    per-token activations; WNA16 int4 with block_shape [0, group])."""
    if s.fmt == FP8_BLOCK:
        return {"use_fp8_w8a8": True, "block_shape": [128, 128]}
    if s.fmt == FP8_CHANNEL:
        return {"use_fp8_w8a8": True, "per_channel_quant": True}
    if s.fmt == INT4:
        return {"use_int4_w4a16": True, "block_shape": [0, s.group] if s.group else None}
    if s.fmt == INT8:
        return {"use_int8_w8a8": True, "per_channel_quant": True}
    return {}


def _triton_calls(s: _Spec, sets: list, routes: list, b: _Bufs) -> list[Callable[[], Any]]:
    """vLLM's Triton expert pass on each (weight set, routing). A weight set
    is (w1, w2, s1, s2, b1, b2); per-channel scales go in as [E, N, 1]."""
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

    flags = _triton_flags(s)

    def scale(sc):
        if sc is not None and sc.dim() == 2:
            return sc.unsqueeze(-1)
        return sc

    calls = []
    for i in range(max(len(sets), len(routes))):
        w1, w2, s1, s2, b1, b2 = sets[i % len(sets)]
        ids, tw = routes[i % len(routes)]
        calls.append(
            lambda w1=w1, w2=w2, s1=scale(s1), s2=scale(s2), b1=b1, b2=b2, ids=ids, tw=tw: (
                fused_experts_impl(
                    b.x,
                    w1,
                    w2,
                    tw,
                    ids,
                    activation=s.act,
                    w1_scale=s1,
                    w2_scale=s2,
                    w1_bias=b1,
                    w2_bias=b2,
                    **flags,
                )
            )
        )
    return calls


def _strix_calls(
    s: _Spec,
    sets: list,
    routes: list,
    b: _Bufs,
    bm: int,
    one_pass: Callable,
) -> list[Callable[[], Any]]:
    """`one_pass(w1, w2, s1, s2, sorted_ids, expert_ids, num_post, weights,
    bufs)` after the plugin's moe_align_block_size, then moe_sum, on each
    (weight set, routing)."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    rows = b.x.size(0)

    def run(w1, w2, s1, s2, ids, twf):
        sid, eid, npost = moe_align_block_size(ids, bm, s.e)
        one_pass(w1, w2, s1, s2, sid, eid, npost, twf, b)
        ops.moe_sum(b.cache3.view(rows, s.top_k, s.hidden), b.out)

    calls = []
    for i in range(max(len(sets), len(routes))):
        w1, w2, s1, s2, _, _ = sets[i % len(sets)]
        ids, tw = routes[i % len(routes)]
        twf = tw.reshape(-1).to(torch.float32)
        calls.append(
            lambda w1=w1, w2=w2, s1=s1, s2=s2, ids=ids, twf=twf: run(w1, w2, s1, s2, ids, twf)
        )
    return calls


def _triton_run(s: _Spec, sets: list, routes: list, b: _Bufs, why: str) -> _Run:
    return (None, "vLLM Triton fused_moe", TRITON, {"triton_because": why},
            _triton_calls(s, sets, routes, b))


def _decode_run(s: _Spec, sets: list, routes: list, b: _Bufs, rows: int,
                group: int) -> _Run | None:
    """strix_vllm/moe.py _run_decode (moe_fp8_decode, both GEMMs raw), when
    its gates take this block: both GEMMs on moe_decode (routed from
    topk_ids), then moe_sum. None when the plugin keeps the GEMM path (size
    cap, geometry, layout, STRIX_DISABLE)."""
    sv, p = _plugin()
    op_name = "moe_fp8_decode"
    cap = getattr(p, "_FP8_DECODE_MAX_TOKENS", 0)
    if (not hasattr(torch.ops.strix, "moe_decode") or sv.disabled(op_name)
            or not 0 < rows <= cap):
        return None
    n1, k1, n2, k2 = 2 * s.inter, s.hidden, s.hidden, s.inter
    w1, w2 = sets[0][0], sets[0][1]
    if not (p._decode_geometry(True, group, s.act, rows, n1, k1)
            and p._decode_geometry(False, group, s.act, rows, n2, k2)
            and p._decode_aligned(b.x, w1, w2)):
        return None
    from vllm import _custom_ops as ops

    op = torch.ops.strix.moe_decode
    modes = ("fp8_raw", "fp8_raw")
    cache2 = b.cache2.view(torch.float16)
    calls = []
    for i in range(max(len(sets), len(routes))):
        w1, w2, s1, s2, _, _ = sets[i % len(sets)]
        ids, tw = routes[i % len(routes)]
        twf = tw.reshape(-1).to(torch.float32).contiguous()

        def one(w1=w1, w2=w2, s1=s1, s2=s2, ids=ids, twf=twf):
            op(cache2, b.x, w1, s1, ids, None, s.top_k, modes[0], s.act)
            op(b.cache3, cache2, w2, s2, ids, twf, 1, modes[1], "none")
            ops.moe_sum(b.cache3.view(rows, s.top_k, s.hidden), b.out)

        calls.append(one)
    return (None, f"moe_decode ({op_name}: {modes[0]} w13, {modes[1]} w2) + sum", HIP, {},
            calls)


# ---------------------------------------------------------------- strix paths


def _strix_bf16(s: _Spec, nsets: int) -> _Path:
    """moe_pad and moe_gemm are separate swaps: a block moe_gemm_bf16 does not
    take still runs Triton on the padded experts."""
    sv, p = _plugin()
    pad = not sv.disabled("moe_pad")
    bad = ["STRIX_DISABLE=moe_gemm"] if sv.disabled("moe_gemm") else _bf16_bad(s)
    if bad and not pad:
        raise _NotTaken("moe_gemm_bf16 does not take: " + ", ".join(bad))
    sets = []
    for _ in range(nsets):
        w1 = _bf16_experts(s.e, 2 * s.inter, s.hidden, pad)
        w2 = _bf16_experts(s.e, s.hidden, s.inter, pad)
        sets.append((w1, w2, None, None, *_biases(s)))
    gemm = torch.ops.strix.moe_gemm_bf16

    def plan(rows: int, routes: list) -> list[_Run]:
        b = _bufs(s, rows)
        if bad:
            why = "moe_gemm_bf16 does not take: " + ", ".join(bad)
            return [_triton_run(s, sets, routes, b, why + " (padded experts)")]
        if not _rows_ok(s, rows):
            return [_triton_run(s, sets, routes, b, "below strix_moe_ok floor")]
        bm, bn = (p.bf16_blocks(rows, s.top_k, s.e) if hasattr(p, "bf16_blocks")
                  else p.strix_blocks(rows))

        def one(w1, w2, s1, s2, sid, eid, npost, twf, b):
            # strix_vllm/moe.py StrixTritonExperts.apply
            gemm(b.cache2, b.x, w1, sid, eid, npost, None, s.top_k, bm, bn, True, s.act)
            gemm(b.cache3, b.cache2, w2, sid, eid, npost, twf, 1, bm, bn)

        calls = _strix_calls(s, sets, routes, b, bm, one)
        return [(None, "moe_gemm_bf16", HIP, {"block": f"{bm}x{bn}"}, calls)]

    return _Path(plan, note=None if pad else "moe_pad off")


def _strix_int4(s: _Spec, nsets: int) -> _Path:
    sv, p = _plugin()
    if sv.disabled("moe_w4a16"):
        raise _NotTaken("STRIX_DISABLE=moe_w4a16")
    bad = _int4_bad(s)
    if bad:
        raise _NotTaken("moe_gemm_w4a16 does not take: " + ", ".join(bad))
    sets = []
    for _ in range(nsets):
        n1, n2 = 2 * s.inter, s.hidden
        sets.append((
            _int4_experts(s.e, n1, s.hidden),
            _int4_experts(s.e, n2, s.inter),
            _int4_scales(s, n1, s.hidden),
            _int4_scales(s, n2, s.inter),
            None,
            None,
        ))
    w4a8_on = _arch_gate("moe_w4a8", s.archs)
    dec_on = _arch_gate("moe_w4a16_decode", s.archs) and hasattr(p, "_w4_decode_ok")
    w4a16 = torch.ops.strix.moe_gemm_w4a16
    w4a8 = torch.ops.strix.moe_gemm_w4a8

    def decode_run(rows: int, routes: list, b) -> _Run | None:
        """strix_vllm/moe.py StrixTritonWNA16Experts.apply's moe_w4a16_decode
        route (_w4_decode_ok, then _run_decode with mode "w4"), or None."""
        w1, w2, s1, s2 = sets[0][:4]
        if not (dec_on and p._w4_decode_ok(rows, s.group, s.act, b.x, w1, w2, s1, s2)):
            return None
        from vllm import _custom_ops as ops

        op = torch.ops.strix.moe_decode
        calls = []
        for i in range(max(len(sets), len(routes))):
            w1, w2, s1, s2, _, _ = sets[i % len(sets)]
            ids, tw = routes[i % len(routes)]
            twf = tw.reshape(-1).to(torch.float32).contiguous()

            def one(w1=w1, w2=w2, s1=s1, s2=s2, ids=ids, twf=twf):
                op(b.cache2, b.x, w1, s1, ids, None, s.top_k, "w4", s.act)
                op(b.cache3, b.cache2, w2, s2, ids, twf, 1, "w4", "none")
                ops.moe_sum(b.cache3.view(rows, s.top_k, s.hidden), b.out)

            calls.append(one)
        return (None, "moe_decode (moe_w4a16_decode: w4 w13 + w2) + sum", HIP, {}, calls)

    def plan(rows: int, routes: list) -> list[_Run]:
        b = _bufs(s, rows)
        if not _rows_ok(s, rows):
            return [_triton_run(s, sets, routes, b, "below strix_moe_ok floor")]
        bm, bn = p.wna16_blocks(rows, 2 * s.inter, s.hidden)

        def one16(w1, w2, s1, s2, sid, eid, npost, twf, b):
            # strix_vllm/moe.py StrixTritonWNA16Experts.apply
            w4a16(b.cache2, b.x, w1, s1, sid, eid, npost, None, s.top_k, bm, bn, True,
                  s.act, s.group)
            w4a16(b.cache3, b.cache2, w2, s2, sid, eid, npost, twf, 1, bm, bn, False,
                  "silu", s.group)

        run16: _Run = (None, "moe_gemm_w4a16", HIP, {"block": f"{bm}x{bn}"},
                       _strix_calls(s, sets, routes, b, bm, one16))
        dec = decode_run(rows, routes, b)
        if dec is not None:
            return [dec, ("moe_w4a16_us", run16[1], HIP, {}, run16[4])]
        if not p._w4a8_ok(rows, s.group, 2 * s.inter, s.hidden):
            return [run16]
        abm, abn = p.w4a8_blocks() if hasattr(p, "w4a8_blocks") else _W4A8_BLOCK

        def one8(w1, w2, s1, s2, sid, eid, npost, twf, b):
            # strix_vllm/moe.py StrixTritonWNA16Experts._apply_w4a8
            qa, sa = p._act_quant_i8(b.x)
            w4a8(b.cache2, qa, sa, w1, s1, sid, eid, npost, None, s.top_k, abm, abn, True,
                 s.act)
            qa, sa = p._act_quant_i8(b.cache2)
            w4a8(b.cache3, qa, sa, w2, s2, sid, eid, npost, twf, 1, abm, abn, False, "silu")

        calls8 = _strix_calls(s, sets, routes, b, abm, one8)
        kernel8 = "moe_act_quant_i8 + moe_gemm_w4a8"
        if w4a8_on:
            return [
                (None, kernel8, HIP, {"block": f"{abm}x{abn}"}, calls8),
                ("moe_w4a16_us", run16[1], HIP, {}, run16[4]),
            ]
        return [run16, ("moe_w4a8_us", kernel8, HIP, {"w4a8_block": f"{abm}x{abn}"}, calls8)]

    note = None
    if not w4a8_on:
        note = "moe_w4a8 is architecture-gated and off for " + (
            ", ".join(s.archs) if s.archs else "an unknown architecture"
        )
    return _Path(plan, note=note)


def _strix_fp8(s: _Spec, nsets: int) -> _Path:
    sv, p = _plugin()
    if sv.disabled("moe_fp8"):
        raise _NotTaken("STRIX_DISABLE=moe_fp8")
    bad = _fp8_bad(s)
    if bad:
        raise _NotTaken("moe_gemm_fp8 does not take: " + ", ".join(bad))
    # StrixFp8Experts.__init__: raw unless STRIX_DISABLE=moe_fp8_raw or the
    # model is FP16_ACT_UNSAFE; w2 raw too unless FP16_INTER_UNSAFE.
    raw = not sv.disabled("moe_fp8_raw") and not any(a in sv.FP16_ACT_UNSAFE for a in s.archs)
    raw_w2 = raw and not any(a in sv.FP16_INTER_UNSAFE for a in s.archs)
    sets = []
    for _ in range(nsets):
        n1, n2 = 2 * s.inter, s.hidden
        # The TRITON backend's weights after register()'s _convert hook.
        w1 = p._pad_fp8_rows(_fp8_experts(s.e, n1, s.hidden))
        w2 = p._pad_fp8_rows(_fp8_experts(s.e, n2, s.inter))
        sets.append((w1, w2, _fp8_scales(s, n1, s.hidden), _fp8_scales(s, n2, s.inter),
                     None, None))
    g_raw, g_bf16 = torch.ops.strix.moe_gemm_fp8_raw, torch.ops.strix.moe_gemm_fp8
    gemm1 = g_raw if raw else g_bf16
    gemm2 = g_raw if raw_w2 else g_bf16

    def plan(rows: int, routes: list) -> list[_Run]:
        b = _bufs(s, rows)
        group = 128 if s.fmt == FP8_BLOCK else 0
        # StrixFp8Experts._decode_ok: a bf16-staged GEMM stays on moe_gemm_fp8.
        dec = _decode_run(s, sets, routes, b, rows, group) if raw_w2 else None
        if dec is not None:
            return [dec]
        bm, bn = p.fp8_raw_blocks(rows, 2 * s.inter, s.hidden) if raw else p.fp8_blocks(rows)

        def one(w1, w2, s1, s2, sid, eid, npost, twf, b):
            # strix_vllm/moe.py StrixFp8Experts.apply
            x = b.x.to(torch.float16) if raw else b.x
            cache2 = b.cache2.view(torch.float16) if raw_w2 else b.cache2
            gemm1(cache2, x, w1, s1, sid, eid, npost, None, s.top_k, bm, bn, True, s.act)
            gemm2(b.cache3, cache2, w2, s2, sid, eid, npost, twf, 1, bm, bn, False, "silu")

        if raw_w2:
            kernel = "moe_gemm_fp8_raw"
        elif raw:
            kernel = "moe_gemm_fp8_raw (w13) + moe_gemm_fp8 (w2)"
        else:
            kernel = "moe_gemm_fp8"
        calls = _strix_calls(s, sets, routes, b, bm, one)
        return [(None, kernel, HIP, {"block": f"{bm}x{bn}"}, calls)]

    return _Path(plan)


def _strix_int8(s: _Spec, nsets: int) -> _Path:
    """int8 experts: moe_w8a8_decode at <= 16 tokens; from
    _W8A8_PREFILL_MIN_TOKENS the W8A8 prefill route (moe_act_quant_tok_i8 +
    moe_gemm_w8a8); otherwise vLLM's Triton W8A8 path (strix_vllm/moe.py
    register). Weights padded by 16 B per row as register() pads
    them (STRIX_DISABLE=moe_pad keeps them packed)."""
    sv, p = _plugin()
    prefill_min = getattr(p, "_W8A8_PREFILL_MIN_TOKENS", 0)
    prefill_on = (prefill_min > 0 and not sv.disabled("moe_w8a8_prefill")
                  and hasattr(torch.ops.strix, "moe_gemm_w8a8"))
    bad = _int8_bad(s)
    pad = hasattr(p, "_pad_int8_rows") and not sv.disabled("moe_pad")
    sets = []
    for _ in range(nsets):
        n1, n2 = 2 * s.inter, s.hidden
        w1, w2 = _int8_experts(s.e, n1, s.hidden), _int8_experts(s.e, n2, s.inter)
        if pad:
            w1, w2 = p._pad_int8_rows(w1), p._pad_int8_rows(w2)
        sets.append((w1, w2, _int8_scales(s, n1), _int8_scales(s, n2), *_biases(s)))

    decode_on = (hasattr(torch.ops.strix, "moe_w8a8_decode") and hasattr(p, "_W8A8_DECODE_MAX_TOKENS")
                 and not sv.disabled("moe_w8a8_decode"))

    def decode_run(rows: int, routes: list, b) -> _Run | None:
        """strix_vllm/moe.py _apply_decode (<= _W8A8_DECODE_MAX_TOKENS):
        moe_w8a8_decode for w13 (+ SiLU-and-mul, bf16 rows quantized per token
        inside) and w2 (+ routing weights), then the per-token sum."""
        if not decode_on or rows > p._W8A8_DECODE_MAX_TOKENS or bad:
            return None
        n1, k1, n2, k2 = 2 * s.inter, s.hidden, s.hidden, s.inter
        if not (p._w8a8_decode_geometry(True, "bf16", rows, n1, k1)
                and p._w8a8_decode_geometry(False, "bf16", rows, n2, k2)):
            return None
        op = torch.ops.strix.moe_w8a8_decode
        calls = []
        for w1, w2, s1, s2, *_ in sets:
            for ids, tw in routes:
                twf = tw.reshape(-1).contiguous()

                def one(w1=w1, w2=w2, s1=s1, s2=s2, ids=ids, twf=twf):
                    op(b.cache2, b.x, None, w1, s1, ids, None, s.top_k, True)
                    op(b.cache3, b.cache2, None, w2, s2, ids, twf, 1, False)
                    torch.sum(b.cache3.view(rows, s.top_k, s.hidden), dim=1, out=b.out)

                calls.append(one)
        return (None, "moe_w8a8_decode (w13 + SiLU, w2) + sum", HIP, {}, calls)

    def w8a8_run(rows: int, routes: list, b) -> _Run:
        """strix_vllm/moe.py StrixInt8Experts._apply_w8a8_prefill."""
        bm, bn = p.rows_blocks(rows, s.top_k, s.e)
        if (bm, bn) not in p._W8A8_TILES:
            bm, bn = 64, 128
        slots = rows * s.top_k
        qa = torch.empty(rows, s.hidden, device="cuda", dtype=torch.int8)
        sa = torch.empty(rows, device="cuda")
        q2 = torch.empty(slots, s.inter, device="cuda", dtype=torch.int8)
        sq2 = torch.empty(slots, device="cuda")
        quant, g8 = torch.ops.strix.moe_act_quant_tok_i8, torch.ops.strix.moe_gemm_w8a8

        def one(w1, w2, s1, s2, sid, eid, npost, twf, b):
            quant(b.x, qa, sa)
            g8(b.cache2, qa, sa, w1, s1, sid, eid, npost, None, s.top_k, bm, bn, True)
            quant(b.cache2, q2, sq2)
            g8(b.cache3, q2, sq2, w2, s2, sid, eid, npost, twf, 1, bm, bn, False)

        return (None, "moe_act_quant_tok_i8 + moe_gemm_w8a8", HIP, {"block": f"{bm}x{bn}"},
                _strix_calls(s, sets, routes, b, bm, one))

    def plan(rows: int, routes: list) -> list[_Run]:
        b = _bufs(s, rows)
        dec = decode_run(rows, routes, b)
        if dec is not None:
            return [dec, ("triton_us", _STOCK_KERNEL, TRITON, {}, _triton_calls(s, sets, routes, b))]
        if not bad and prefill_on and rows >= prefill_min and s.act == "silu":
            return [w8a8_run(rows, routes, b),
                    ("triton_us", _STOCK_KERNEL, TRITON, {}, _triton_calls(s, sets, routes, b))]
        why = ("moe_w8a8 kernels do not take: " + ", ".join(bad)) if bad else (
            "between the decode and prefill routes")
        return [_triton_run(s, sets, routes, b, why)]

    note = f"from {prefill_min} tokens: moe_gemm_w8a8" if prefill_on else None
    return _Path(plan, note=note)


def _strix_path(s: _Spec, nsets: int) -> _Path:
    if s.fmt == BF16:
        return _strix_bf16(s, nsets)
    if s.fmt == INT4:
        return _strix_int4(s, nsets)
    if s.fmt in (FP8_BLOCK, FP8_CHANNEL):
        return _strix_fp8(s, nsets)
    if s.fmt == INT8:
        return _strix_int8(s, nsets)
    if s.fmt == MXFP8 and any("Raon1Mini" in a for a in s.archs):
        return _strix_raon(s, nsets)
    if s.fmt in (NVFP4, MXFP8):
        return _strix_inkling(s, nsets)
    raise _NotTaken(f"no strix op for moe/{s.fmt}")


def _raon_module(s: _Spec):
    """A stand-in Raon1MiniMoE: the fork's gate and experts classes
    (vllm/models/raon1_mini/amd/moe.py) with synthetic MXFP8 weights, its
    `route`, no shared expert or steering. The router is one-hot (expert e
    scores x[:, e]), so a token's chosen experts are the columns set in its
    row of x, as for the Inkling stand-in."""
    import types

    from vllm.models.raon1_mini.amd.moe import (
        Raon1MiniExperts,
        Raon1MiniGate,
        Raon1MiniMoE,
    )

    if s.hidden < s.e:
        raise _NotTaken(f"one-hot router needs hidden >= experts ({s.hidden} < {s.e})")
    cfg = types.SimpleNamespace(
        num_experts=s.e, hidden_size=s.hidden, num_experts_per_token=s.top_k, moe_renormalize=True,
        routed_scaling_factor=s.route_scale, moe_router_activation_func="sigmoid",
        activation_situ_beta=s.gate_cap, activation_situ_linear_beta=s.up_cap,
        moe_intermediate_size=s.inter,
    )
    with torch.device("cuda"):
        gate, ex = Raon1MiniGate(cfg), Raon1MiniExperts(cfg)
    gate.weight.data.zero_()
    gate.weight.data[torch.arange(s.e), torch.arange(s.e)] = 1.0
    gate.e_score_correction_bias.data.zero_()
    gate.process_weights_after_loading()
    for name, (n, k) in (("w13", (2 * s.inter, s.hidden)), ("w2", (s.hidden, s.inter))):
        getattr(ex, f"{name}_weight").data.copy_(_fp8_experts(s.e, n, k))
        # e8m0 bytes inside 105..134, where the plugin's MXFP8 kernels take the layer
        getattr(ex, f"{name}_weight_scale").data.copy_(
            torch.randint(115, 125, (s.e, n, k // 32), dtype=torch.uint8, device="cuda"))
    mod = types.SimpleNamespace(gate=gate, experts=ex, shared_experts=None, reasoning_effort_steering=None)
    mod.route = types.MethodType(Raon1MiniMoE.route, mod)
    return mod


def raon_batch_shape(rows: int) -> tuple[int, int] | None:
    """(requests, tokens per request) the served MoE gates read at `rows`
    (raon1_mini.decode_shape, from the attention metadata in serving): plain
    decode for DECODE_SEQS, one sequence's verify window for the other rows
    up to DECODE_MAX_ROWS, none (a prefill) above."""
    if rows in DECODE_SEQS:
        return rows, 1
    if rows <= DECODE_MAX_ROWS:
        return 1, rows
    return None


def _with_shape(p, shape, fn):
    """fn with raon1_mini.decode_shape answering `shape` while it runs (the
    gates look it up at call time, so a CUDA-graph capture of fn bakes in the
    path serving takes for that batch)."""

    def run(*args):
        saved = p.__dict__.get("decode_shape")
        p.decode_shape = lambda: shape
        try:
            return fn(*args)
        finally:
            if saved is None:
                del p.decode_shape
            else:
                p.decode_shape = saved

    return run


def _strix_raon(s: _Spec, nsets: int) -> _Path:
    """strix_vllm.raon1_mini.moe_forward (the routed experts as serving runs
    them: strix route + raon_moe_mxfp8_decode or the Triton GEMVs at decode
    sizes, the fork's routing + raon_moe_mxfp8_wmma
    above) on a stand-in Raon1MiniMoE. The kernel column is the path
    moe_forward logs, so it follows the plugin's own gates, with the batch
    shape serving would show them (raon_batch_shape: plain decode at 1, 4
    and 16 rows, one sequence's verify window at the other rows <= 16)."""
    from strix_vllm import disabled

    if disabled("raon1_moe"):
        raise _NotTaken("STRIX_DISABLE=raon1_moe: the fork's routed experts")
    from strix_vllm import raon1_mini as p
    from strix_vllm import raon1_prefill as pp

    # raon1_prefill.register()'s expert swap only (its MLA / KDA wraps would
    # change the stock rows of bench/arch/raon.py).
    if (not disabled("raon1_moe_prefill") and pp._has_op("raon_moe_mxfp8_wmma")
            and "routed_layout" not in pp._FORK):
        pp._FORK["routed_layout"] = p._routed_layout
        p._routed_layout = pp.routed_layout
    if nsets == 0:
        return _Path(lambda rows, routes: [])
    mods = [_raon_module(s) for _ in range(nsets)]

    def label(x, forward) -> str:
        """The path moe_forward takes for x (its _log_once messages)."""
        seen: list[str] = []
        saved = (p._log_once, pp._log_once)

        def log(msg, *args):
            seen.append(msg % args if args else msg)

        p._log_once = pp._log_once = log
        try:
            forward(mods[0], x)
            torch.cuda.synchronize()
        finally:
            p._log_once, pp._log_once = saved
        return " + ".join(m.removeprefix("libstrix: Raon1MiniMoE ") for m in seen) or "moe_forward"

    def plan(rows: int, routes: list) -> list[_Run]:
        xs = []
        for ids, _ in routes:
            x = torch.zeros(rows, s.hidden, dtype=torch.bfloat16, device="cuda")
            vals = torch.linspace(2.0, 1.0, s.top_k, device="cuda").to(torch.bfloat16).expand(rows, -1)
            x.scatter_(1, ids.long(), vals.contiguous())
            xs.append(x)
        shape = raon_batch_shape(rows)
        forward = _with_shape(p, shape, p.moe_forward)
        kernel = label(xs[0], forward)
        backend = HIP if ("HIP" in kernel or "raon_moe_mxfp8" in kernel) else TRITON
        calls = [lambda m=m, x=x: forward(m, x) for x in xs for m in mods]
        pl = mods[0].experts.plan(rows)
        extra = {"raon_plan_tile": pl.tile, "batch_shape": list(shape) if shape else None}
        runs = [(None, kernel, backend, extra, calls)]
        if "fork routing" in kernel:
            m0, x0 = mods[0], xs[0]
            runs.append(("route_us", "fork routing + layout (select_experts, expert_layout)", TRITON, {},
                         [lambda: m0.route(x0, pl.tile, pl.max_ctas)]))
        return runs

    return _Path(plan)


def _inkling_experts(s: _Spec):
    """A stand-in for the port's Inkling2Experts (vllm/models/inkling2/amd/
    moe.py) with synthetic weights in its checkpoint layout; the plugin
    pre-tiles the NVFP4 ones in place on the first forward, as in serving."""
    import types

    from vllm.models.inkling2.amd.ops import triton_bmm

    nv = s.fmt == NVFP4
    ex = types.SimpleNamespace(
        nvfp4=nv, topk=s.top_k, num_experts=s.e, ep_size=1,
        gate_cap=s.gate_cap, up_cap=s.up_cap,  # 0.0: no softcap (plain SwiGLU)
        hidden_size=s.hidden, intermediate_size=s.inter,
        expert_bounds=torch.tensor([0, s.e], dtype=torch.int32, device="cuda"),
        counts=torch.zeros(s.e, dtype=torch.int32, device="cuda"),
    )
    ex.plan = lambda tokens: triton_bmm.expert_plan(tokens, s.top_k, s.e)
    for name, (n, k) in (("w13", (2 * s.inter, s.hidden)), ("w2", (s.hidden, s.inter))):
        if nv:
            w = torch.randint(0, 256, (s.e, n, k // 2), dtype=torch.uint8, device="cuda")
            sc = torch.rand(s.e, n, k // 16, device="cuda").add_(0.5).to(torch.float8_e4m3fn)
            setattr(ex, f"{name}_weight_amax", torch.rand(s.e, device="cuda").add_(0.5))
            setattr(ex, f"{name}_weight_outer_scale_denominator", torch.tensor([2688.0], device="cuda"))
        else:
            w = _fp8_experts(s.e, n, k)
            # e8m0 bytes inside 105..134, where mxfp8_moe_wmma takes the layer
            sc = torch.randint(115, 125, (s.e, n, k // 32), dtype=torch.uint8, device="cuda")
        setattr(ex, f"{name}_weight", w)
        setattr(ex, f"{name}_weight_scale", sc)
    return ex


def _inkling_gate(s: _Spec):
    """The router (Inkling2Gate) with one-hot rows: expert e scores x[:, e],
    so a token's chosen experts are the columns set in its row of x."""
    import types

    from vllm.models.inkling2.amd.ops.moe import NUM_COUNTERS

    if s.hidden < s.e:
        raise _NotTaken(f"one-hot router needs hidden >= experts ({s.hidden} < {s.e})")
    w = torch.zeros(s.e, s.hidden, dtype=torch.bfloat16, device="cuda")
    w[torch.arange(s.e), torch.arange(s.e)] = 1.0
    return types.SimpleNamespace(
        weight=w, bias=torch.zeros(s.e, dtype=torch.float32, device="cuda"), topk=s.top_k,
        route_scale=s.route_scale, counters=torch.zeros(NUM_COUNTERS, dtype=torch.int32, device="cuda"),
    )


def _inkling_label(s: _Spec, ex, rows: int) -> tuple[str, str]:
    """The w13 / w2 kernels moe_forward picks at `rows` tokens (the branch
    order of inkling2_moe.gemm_nvfp4 / gemm_mxfp8 / moe_forward)."""
    from strix_vllm import inkling2_moe as p

    plan = ex.plan(rows)

    def one(name: str, k_dim: int) -> tuple[str, str]:
        w = getattr(ex, f"{name}_weight")
        if s.fmt == NVFP4:
            if p._wmma_ok(w, plan):
                return "nvfp4_moe_wmma", HIP
            if p._hip_gemv_ok(plan):
                return "nvfp4_moe_gemv", HIP
            if plan.tile == 16 and plan.max_ctas <= p.NVFP4_TILE_GEMV_MAX_CTAS and k_dim % 128 == 0:
                return "Triton _nvfp4_gemv_tile_kernel", TRITON
            return "Triton _nvfp4_bmm_bf16_kernel", TRITON
        n = w.shape[1]
        if plan.tile >= 64 and n % 128 == 0 and k_dim % 64 == 0 and p._mxfp8_scales_ok(getattr(ex, f"{name}_weight_scale")):
            return "mxfp8_moe_wmma", HIP
        if p._gemv_launch(plan, k_dim):
            return "Triton _mxfp8_gemv_kernel", TRITON
        return "Triton _mxfp8_bmm_bf16_kernel", TRITON

    (k13, b13), (k2, b2) = one("w13", s.hidden), one("w2", s.inter)
    k = k13 if k13 == k2 else f"{k13} (w13) / {k2} (w2)"
    b = HIP if HIP in (b13, b2) and b13 == b2 else (TRITON if TRITON in (b13, b2) and HIP not in (b13, b2) else b13)
    fused = p.FUSED_SWIGLU and p._swiglu_wmma_ok(ex, plan)
    return f"route_bf16 + {k}{' (SwiGLU fused)' if fused else ' + swiglu_bf16'} + combine (tile {plan.tile})", b


def _strix_inkling(s: _Spec, nsets: int) -> _Path:
    """strix_vllm.inkling2_moe.moe_forward on a stand-in Inkling2MoE."""
    import types

    from strix_vllm import disabled

    if disabled("inkling2_moe"):
        raise _NotTaken("STRIX_DISABLE=inkling2_moe: the checkpoint does not load without it")
    from strix_vllm import inkling2_moe as p

    if nsets == 0:
        return _Path(lambda rows, routes: [])
    gate = _inkling_gate(s)
    mods = [types.SimpleNamespace(gate=gate, experts=_inkling_experts(s)) for _ in range(nsets)]

    def plan(rows: int, routes: list) -> list[_Run]:
        xs = []
        for ids, _ in routes:
            x = torch.zeros(rows, s.hidden, dtype=torch.bfloat16, device="cuda")
            # descending scores keep the routing's order; any positive values pick the same set
            vals = torch.linspace(2.0, 1.0, s.top_k, device="cuda").to(torch.bfloat16).expand(rows, -1)
            x.scatter_(1, ids.long(), vals.contiguous())
            xs.append(x)
        try:
            p.moe_forward(mods[0], xs[0])
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001 - the port's route kernels refuse this block
            torch.cuda.synchronize()
            why = err("route_bf16", e)
            if s.top_k & (s.top_k - 1):
                why = (f"route_bf16: the port's route kernels need a power-of-two top_k (tl.arange(0, TOPK)), "
                       f"top_k is {s.top_k}")
            return _host_routed(rows, routes, why)
        calls = [lambda m=m, x=x: p.moe_forward(m, x) for x in xs for m in mods]
        kernel, backend = _inkling_label(s, mods[0].experts, rows)
        runs = [(None, kernel, backend, {"inkling2_plan_tile": mods[0].experts.plan(rows).tile}, calls)]
        return runs + _inkling_parts(mods[0], xs[0])

    def _host_routed(rows: int, routes: list, why: str) -> list[_Run]:
        """The experts and combine on the port's layout built on the host
        (no route); a torch router (sigmoid, top-k, renormalize) timed on
        the side as route_us."""
        from vllm.models.inkling2.amd.ops.moe import combine

        ex0 = mods[0].experts
        pl = ex0.plan(rows)
        fused = p.FUSED_SWIGLU and p._swiglu_wmma_ok(ex0, pl)
        x = torch.randn(rows, s.hidden, device="cuda").mul_(0.5).to(torch.bfloat16)
        lays = [_host_layout(s, ids, tw, pl) for ids, tw in routes]
        router_w = torch.randn(s.e, s.hidden, device="cuda").mul_(0.02).to(torch.bfloat16)
        router_b = torch.zeros(s.e, dtype=torch.float32, device="cuda")

        def route_ref():
            scores = torch.sigmoid(torch.nn.functional.linear(x, router_w).float())
            top = torch.topk(scores + router_b, s.top_k, dim=-1).indices
            w = scores.gather(1, top)
            return top, w / w.sum(-1, keepdim=True)

        def experts(ex, lay):
            src2dst, gammas, routed, tiles, row_token = lay
            if ex.nvfp4:
                p._pretile_experts(ex)
            if fused:
                act = p.gemm_nvfp4_swiglu(x, ex, tiles, pl, gammas, row_token)
            else:
                gate_up = p._expert_gemm(ex, x.index_select(0, row_token), "w13", tiles, pl)
                act = p.swiglu_bf16(gate_up, gammas, ex.gate_cap, ex.up_cap,
                                    (routed, tiles[2 * pl.max_ctas + 2 :]), pl.tile)
            down = p._expert_gemm(ex, act, "w2", tiles, pl)
            return combine(down, src2dst, s.top_k, x.dtype)

        calls = [lambda m=m, lay=lay: experts(m.experts, lay) for lay in lays for m in mods]
        kernel, backend = _inkling_label(s, ex0, rows)
        kernel = "(host layout) " + kernel.removeprefix("route_bf16 + ")
        extra = {"inkling2_plan_tile": pl.tile, "route": "host layout",
                 "note": f"{why}: the strix column is the experts and combine on the port's layout built on the "
                         "host, no route (like the other formats' rows, whose routing comes precomputed); "
                         "route_us is a torch router (sigmoid, top-k, renormalize) for scale"}
        src2dst, gammas, routed, tiles, row_token = lays[0]
        experts(ex0, lays[0])
        torch.cuda.synchronize()

        def w13():
            if fused:
                return p.gemm_nvfp4_swiglu(x, ex0, tiles, pl, gammas, row_token)
            gate_up = p._expert_gemm(ex0, x.index_select(0, row_token), "w13", tiles, pl)
            return p.swiglu_bf16(gate_up, gammas, ex0.gate_cap, ex0.up_cap,
                                 (routed, tiles[2 * pl.max_ctas + 2 :]), pl.tile)

        activated = w13()
        down = p._expert_gemm(ex0, activated, "w2", tiles, pl)
        torch.cuda.synchronize()
        return [
            (None, kernel, backend, extra, calls),
            ("route_us", "torch router (sigmoid + top-k + renormalize), stand-in", TRITON, {}, [route_ref]),
            ("w13_us", "w13" + (" + SwiGLU (fused)" if fused else " + swiglu_bf16"), backend_of(ex0, pl), {}, [w13]),
            ("w2_us", "w2", backend_of(ex0, pl), {}, [lambda: p._expert_gemm(ex0, activated, "w2", tiles, pl)]),
            ("combine_us", "combine", TRITON, {}, [lambda: combine(down, src2dst, s.top_k, x.dtype)]),
        ]

    def _inkling_parts(m, x) -> list[_Run]:
        """moe_forward's steps on one routing, each timed alone: routing and
        scatter, w13 (+ SwiGLU), w2, combine."""
        from vllm.models.inkling2.amd.ops.moe import combine

        g, ex = m.gate, m.experts
        pl = ex.plan(x.shape[0])
        fused = p.FUSED_SWIGLU and p._swiglu_wmma_ok(ex, pl)
        if ex.nvfp4:
            p._pretile_experts(ex)

        def route():
            return p.route_bf16(x, g.weight, g.bias, g.counters, ex.counts, g.topk, g.route_scale,
                                ex.expert_bounds, pl, None, gather=fused)

        (src2dst, gammas, rws, tiles), act = route()
        torch.cuda.synchronize()

        def w13():
            if fused:
                return p.gemm_nvfp4_swiglu(x, ex, tiles, pl, gammas, act, x.shape[0])
            gate_up = p._expert_gemm(ex, act, "w13", tiles, pl, x.shape[0])
            return p.swiglu_bf16(gate_up, gammas, ex.gate_cap, ex.up_cap,
                                 (rws, tiles[2 * pl.max_ctas + 2 :]), pl.tile)

        activated = w13()
        down = p._expert_gemm(ex, activated, "w2", tiles, pl, x.shape[0])
        torch.cuda.synchronize()
        return [
            ("route_us", "route_bf16 (router + scatter)", TRITON, {}, [route]),
            ("w13_us", "w13" + (" + SwiGLU (fused)" if fused else " + swiglu_bf16"), backend_of(ex, pl), {}, [w13]),
            ("w2_us", "w2", backend_of(ex, pl), {}, [lambda: p._expert_gemm(ex, activated, "w2", tiles, pl, x.shape[0])]),
            ("combine_us", "combine", TRITON, {}, [lambda: combine(down, src2dst, ex.topk, x.dtype)]),
        ]

    def backend_of(ex, pl) -> str:
        if ex.nvfp4:
            return HIP if p._wmma_ok(ex.w13_weight, pl) or p._hip_gemv_ok(pl) else TRITON
        return HIP if pl.tile >= 64 and p._mxfp8_scales_ok(ex.w13_weight_scale) else TRITON

    note = None
    if not any("Inkling2" in a for a in s.archs):
        note = ("kernels of the Inkling 2 port and plugin (inkling2_moe.moe_forward); this model's port must "
                "route its MoE through them (stacked w13 with interleaved gate / up rows)")
    return _Path(plan, note)


def _host_layout(s: _Spec, ids: torch.Tensor, tw: torch.Tensor, pl):
    """The port's routing layout for a routing (ids, weights [T, top_k]), as
    `_place_experts` / `_place_rows` lay it out (vllm/models/inkling2/amd/
    ops/moe.py): each expert's rows from the start of its first TILE-row
    tile, the tiles of an expert consecutive; `tiles` = [expert of each tile,
    row end of each tile, tile count, tile rows, routed rows]. Returns
    (src2dst, gammas, routed rows in expert order, tiles, the token of each
    layout row)."""
    dev = ids.device
    flat = ids.reshape(-1).long()
    n = flat.numel()
    counts = torch.bincount(flat, minlength=s.e)
    ntiles = (counts + pl.tile - 1) // pl.tile
    tile_end = torch.cumsum(ntiles, 0)
    starts = (tile_end - ntiles) * pl.tile
    order = torch.argsort(flat, stable=True)
    first = torch.cumsum(counts, 0) - counts
    rank = torch.empty_like(flat)
    rank[order] = torch.arange(n, device=dev) - first[flat[order]]
    dst = starts[flat] + rank
    num_tiles = int(tile_end[-1])
    if num_tiles > pl.max_ctas:
        raise RuntimeError(f"{num_tiles} tiles over the plan's {pl.max_ctas}")
    gammas = torch.zeros(pl.rows, dtype=torch.float32, device=dev)
    gammas[dst] = tw.reshape(-1).float()
    row_token = torch.zeros(pl.rows, dtype=torch.int32, device=dev)
    row_token[dst] = (torch.arange(n, device=dev) // s.top_k).int()
    tiles = torch.zeros(2 * pl.max_ctas + 3, dtype=torch.int32, device=dev)
    t = torch.arange(num_tiles, device=dev)
    expert = torch.searchsorted(tile_end, t, right=True)
    tiles[:num_tiles] = expert.int()
    tiles[pl.max_ctas : pl.max_ctas + num_tiles] = torch.minimum((t + 1) * pl.tile, (starts + counts)[expert]).int()
    tiles[2 * pl.max_ctas] = num_tiles
    tiles[2 * pl.max_ctas + 1] = num_tiles * pl.tile
    tiles[2 * pl.max_ctas + 2] = n
    return dst.int().contiguous(), gammas, dst[order].int().contiguous(), tiles, row_token


# ---------------------------------------------------------------- stock path


def _stock_path(s: _Spec, nsets: int) -> _Path:
    """fused_experts_impl on unpadded weights in vLLM's layouts."""
    if s.fmt in (NVFP4, MXFP8):
        raise _NoStock(
            "not driven here (no NVFP4 / MXFP8 expert kernel outside the plugin runs on gfx1151: "
            "vLLM's are CUDA-only, docs/kernels.md)"
        )
    if s.fmt not in (BF16, FP8_BLOCK, FP8_CHANNEL, INT4, INT8):
        raise _NoStock(f"no stock kernel driven for moe/{s.fmt}")
    n1, n2 = 2 * s.inter, s.hidden
    sets = []
    for _ in range(nsets):
        b1, b2 = _biases(s)
        if s.fmt == BF16:
            w1 = torch.randn(s.e, n1, s.hidden, device="cuda", dtype=torch.bfloat16).mul_(0.02)
            w2 = torch.randn(s.e, n2, s.inter, device="cuda", dtype=torch.bfloat16).mul_(0.02)
            sets.append((w1, w2, None, None, b1, b2))
        elif s.fmt in (FP8_BLOCK, FP8_CHANNEL):
            sets.append((_fp8_experts(s.e, n1, s.hidden), _fp8_experts(s.e, n2, s.inter),
                         _fp8_scales(s, n1, s.hidden), _fp8_scales(s, n2, s.inter), b1, b2))
        elif s.fmt == INT4:
            sets.append((_int4_experts(s.e, n1, s.hidden), _int4_experts(s.e, n2, s.inter),
                         _int4_scales(s, n1, s.hidden), _int4_scales(s, n2, s.inter), b1, b2))
        else:
            sets.append((_int8_experts(s.e, n1, s.hidden), _int8_experts(s.e, n2, s.inter),
                         _int8_scales(s, n1), _int8_scales(s, n2), b1, b2))

    def plan(rows: int, routes: list) -> list[_Run]:
        b = _bufs(s, rows)
        return [(None, _STOCK_KERNEL, TRITON, {}, _triton_calls(s, sets, routes, b))]

    return _Path(plan)


# ---------------------------------------------------------------- running


def _routings(s: _Spec, rows: int, count: int, seed: int) -> list:
    """`count` random top-k routings: (topk_ids int32 [rows, top_k], topk
    weights fp32 [rows, top_k], normalized)."""
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed * 1_000_003 + rows)
    out = []
    for _ in range(count):
        scores = torch.rand(rows, s.e, device="cuda", generator=gen)
        ids = scores.topk(s.top_k, dim=1).indices.to(torch.int32).contiguous()
        tw = torch.rand(rows, s.top_k, device="cuda", generator=gen).add_(0.01)
        out.append((ids, (tw / tw.sum(-1, keepdim=True)).contiguous()))
        del scores
    return out


def _dense_floor(s: _Spec, rows: int, opts: Options) -> float:
    """hipBLASLt bf16 time of the routed rows as two dense GEMMs."""
    slots = rows * s.top_k
    x = torch.randn(slots, s.hidden, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(slots, s.inter, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(2 * s.inter, s.hidden, device="cuda", dtype=torch.bfloat16)
    w2 = torch.randn(s.hidden, s.inter, device="cuda", dtype=torch.bfloat16)

    def launch():
        torch.nn.functional.linear(x, w1)
        torch.nn.functional.linear(a, w2)

    us, _ = timing.time_us(launch, rows, max(3, opts.reps // 2))
    return us


def _row_bytes(s: _Spec, rows: int) -> int:
    """Rough bytes of one token count's activations, workspaces and the
    Triton path's own intermediates."""
    slots = rows * s.top_k
    return slots * (2 * s.inter + s.hidden) * 2 * 3 + rows * s.hidden * 2 * 4


def _build_bytes(s: _Spec, nsets: int) -> int:
    """Weight sets plus the generators' staging (bf16: the unpadded copy
    while _pad_rows copies it; int4: the unpacked values)."""
    per_set = s.e * _expert_bytes(s)
    elems = s.e * 3 * s.inter * s.hidden
    staging = {BF16: 2 * elems, INT4: elems}.get(s.fmt, 0)
    return nsets * per_set + staging


# What a timed run leaves behind (no tensors): (extra key or None, kernel,
# backend, extra fields, calls per launch) or None, then us, timer, note.
_Entry = tuple[tuple[str | None, str, str, dict, int] | None, float | None, str | None, str | None]


def _time_plan(tag: str, path: _Path, rows: int, routes: list, opts: Options) -> list[_Entry]:
    """Run a path's plan at one token count. Its buffers and closures die
    when this returns."""
    try:
        runs = path.plan(rows, routes)
    except Exception as e:  # noqa: BLE001
        return [(None, None, None, err(tag, e))]
    entries: list[_Entry] = []
    for key, kernel, backend, extra, calls in runs:
        meta = (key, kernel, backend, extra, len(calls))

        def launch(calls=calls):
            for c in calls:
                c()

        try:
            us, timer = timing.time_us(launch, rows, opts.reps, per=len(calls))
            entries.append((meta, us, timer, None))
        except Exception as e:  # noqa: BLE001
            where = tag if key is None else key.removesuffix("_us")
            entries.append((meta, None, None, err(where, e)))
    if path.note:
        entries.append((None, None, None, path.note))
    return entries


def _run(
    tag: str,
    s: _Spec,
    routes_by_rows: dict[int, list],
    build: Callable[[int], _Path],
    nsets: int,
    opts: Options,
) -> dict[int, list[_Entry]]:
    """Build one path's experts once, run its plan at each token count, free
    them. A build failure is one entry with no run."""
    need = _build_bytes(s, nsets)
    if need > free_bytes(opts):
        # Builders check before they allocate, so zero sets still raises
        # _NotTaken / _NoStock: that verdict beats "too big".
        try:
            build(0)
        except (_NotTaken, _NoStock):
            timing.free()
            raise
        except Exception:  # noqa: BLE001
            pass
        timing.free()
        note = f"{tag}: skipped, experts need {need / 2**30:.1f} GiB over the memory cap"
        return {r: [(None, None, None, note)] for r in routes_by_rows}
    try:
        path = build(nsets)
    except (_NotTaken, _NoStock):
        timing.free()
        raise
    except Exception as e:  # noqa: BLE001 - one failing path must not end the case
        timing.free()
        return {r: [(None, None, None, err(tag, e))] for r in routes_by_rows}
    res: dict[int, list[_Entry]] = {}
    for rows, routes in routes_by_rows.items():
        if _row_bytes(s, rows) > free_bytes(opts):
            res[rows] = [(None, None, None, f"{tag}: skipped at {rows} tokens, over the memory cap")]
            continue
        res[rows] = _time_plan(tag, path, rows, routes, opts)
        timing.free()
    del path
    timing.free()
    return res


def _fill(t: Timing, entries: list[_Entry], column: str, notes: list[str | None]) -> None:
    """Copy a phase's runs into the Timing: key None to `column`, the rest
    into extra[key]."""
    for meta, us, timer, note in entries:
        notes.append(note)
        if meta is None:
            continue
        key, kernel, backend, extra, calls = meta
        extra = dict(extra)
        if extra.get("note"):
            notes.append(extra.pop("note"))
        if key is None:
            if column == "strix":
                t.strix_us, t.strix_kernel, t.backend = us, kernel, backend
                t.extra["timer"] = timer
            else:
                t.stock_us, t.stock_kernel = us, kernel
                t.extra["stock_timer"] = timer
            t.extra.update(extra)
            t.extra[f"{column}_calls"] = calls
        else:
            t.extra[key] = us
            t.extra[key.removesuffix("_us") + "_kernel"] = kernel
            t.extra.update(extra)


def _join(parts: list[str | None]) -> str | None:
    seen: list[str] = []
    for p in parts:
        if p and p not in seen:
            seen.append(p)
    return "; ".join(seen) or None


def _measure(layer: Layer, opts: Options) -> list[Timing]:
    rows_list = list(opts.rows)
    out = {r: Timing(layer_key=layer.key, family=MOE, rows=r) for r in rows_list}
    s, why = _spec(layer)
    if s is None:
        for t in out.values():
            t.note = why
        return list(out.values())
    torch.manual_seed(opts.seed)
    notes: dict[int, list[str | None]] = {r: [] for r in rows_list}
    if not s.act_stated:
        for r in rows_list:
            notes[r].append("config names no activation: timed as silu")
    per_expert = _expert_bytes(s)
    nsets = timing.copies_for(max(s.e * per_expert, 1))

    routes_by_rows: dict[int, list] = {}
    for r in rows_list:
        count = _DECODE_ROUTINGS if r <= DECODE_MAX_ROWS else 1
        routes_by_rows[r] = _routings(s, r, count, opts.seed)
        t = out[r]
        distinct = sum(int(ids.unique().numel()) for ids, _ in routes_by_rows[r])
        distinct /= len(routes_by_rows[r])
        t.extra.update({
            "fmt": s.fmt, "experts": s.e, "hidden": s.hidden, "intermediate": s.inter,
            "top_k": s.top_k, "activation": s.act, "group": s.group,
            "distinct_experts": distinct, "routings": len(routes_by_rows[r]),
            "weight_sets": nsets,
        })
        if per_expert:
            t.floor_us = timing.read_floor_us(int(distinct * per_expert))
            t.floor_kind = "read"
        if r > DECODE_MAX_ROWS:
            t.extra["read_floor_us"] = t.floor_us
            try:
                t.floor_us, t.floor_kind = _dense_floor(s, r, opts), "hipblaslt"
            except Exception as e:  # noqa: BLE001
                t.floor_us, t.floor_kind = None, None
                notes[r].append(err("floor", e))
            timing.free()

    not_taken: str | None = None
    try:
        strix = _run("strix", s, routes_by_rows, lambda n: _strix_path(s, n), nsets, opts)
        for r in rows_list:
            _fill(out[r], strix[r], "strix", notes[r])
        del strix
    except _NotTaken as e:
        not_taken = str(e)

    if opts.stock or not_taken is not None:
        try:
            stock = _run("stock", s, routes_by_rows, lambda n: _stock_path(s, n), nsets, opts)
            for r in rows_list:
                t = out[r]
                if opts.stock:
                    _fill(t, stock[r], "stock", notes[r])
                if not_taken is not None:
                    # The plugin leaves the block on vLLM's path: strix = stock.
                    _fill(t, stock[r], "strix", notes[r])
                    notes[r].append(f"plugin leaves it on vLLM's path: {not_taken}")
            del stock
        except _NoStock as e:
            for r in rows_list:
                notes[r].append(not_taken)
                notes[r].append(f"stock: {e}")

    for r in rows_list:
        out[r].note = _join(notes[r])
    del routes_by_rows
    return [out[r] for r in rows_list]


def cases(layers: list[Layer], opts: Options) -> Iterator[Timing]:
    """One Timing per (MoE block, token count); blocks with the same spec
    are timed once."""
    mine = [x for x in layers if x.family in FAMILIES]
    groups: dict[tuple, list[Layer]] = {}
    for layer in mine:
        s, _ = _spec(layer)
        key = ("bad", layer.key) if s is None else dataclasses.astuple(s)
        groups.setdefault(key, []).append(layer)

    setup = None
    if not torch.cuda.is_available():
        setup = "no GPU"
    else:
        try:
            import strix  # noqa: F401  (registers torch.ops.strix)
        except Exception as e:  # noqa: BLE001
            setup = err("import strix", e)
    for group in groups.values():
        rep = group[0]
        if setup is not None:
            results = [Timing(rep.key, MOE, r, note=setup) for r in opts.rows]
        else:
            try:
                results = _measure(rep, opts)
            except Exception as e:  # noqa: BLE001 - never raise for one layer
                results = [Timing(rep.key, MOE, r, note=err("case", e)) for r in opts.rows]
            timing.free()
        for t in results:
            for layer in group:
                yield dataclasses.replace(t, layer_key=layer.key, extra=dict(t.extra))
