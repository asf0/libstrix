# SPDX-License-Identifier: GPL-3.0-only
"""Dense linear cases for the architecture profiler (GPU).

One case is one distinct linear (format, N, K, bias, scale group) at one row
count, on synthetic weights of that shape and format. Three columns:

- strix: the plugin's own apply function for the format, on weights laid out
  as its `process_weights_after_loading` leaves them (`_apply_impl` in
  python/strix_vllm/fp8.py, linear.py, int8.py, mxfp4.py; the gemm_rows
  wrapper and vLLM's ROCm GEMM for bf16). The kernel it picks at that row
  count is named from the constants the dispatch itself reads. A layer the
  plugin does not take shows vLLM's path in this column, with a note.
- stock: what vLLM runs for the format with STRIX_DISABLE=all.
- floor: up to DECODE_MAX_ROWS rows, the bytes the plugin's path stores
  (weight plus its scales) read once at READ_GBPS; above, hipBLASLt on a bf16
  weight of the same (N, K) and rows, with both TFLOPS in `extra`.

bf16 linears also carry `extra["dense_w8_us"]`: dense_w8's int8 decode copy
at the row counts it serves. It is architecture-gated (strix_vllm.ARCH_GATED),
so it is a second number, not the strix column.

Weights under the cache size rotate over `timing.copies_for` copies, one call
per copy. Neither vLLM nor the plugin is imported at module load.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from typing import Any

import torch

from . import timing
from .schema import (
    BF16,
    DECODE_MAX_ROWS,
    FP8_BLOCK,
    FP8_CHANNEL,
    HIP,
    HIPBLASLT,
    INT4,
    INT8,
    LINEAR,
    MXFP4,
    MXFP8,
    NVFP4,
    TRITON,
    VLLM,
    Layer,
    Options,
    Timing,
)

FAMILIES = (LINEAR,)

# A case's tensors may use this share of what the process cap still leaves.
_BUDGET_SHARE = 0.8
# Rows per chunk when filling an fp8 weight (keeps the fp32 staging small).
_FILL_ROWS = 4096
# Transient bytes per weight element while one copy is built (staging
# tensors of the generators and of the plugin's own repack functions).
_BUILD_BYTES = {BF16: 4, FP8_BLOCK: 1, FP8_CHANNEL: 1, INT8: 5, INT4: 9, MXFP4: 1}
# dense_w8._quantize stages the weight in fp32 three times over.
_DENSE_W8_BUILD_BYTES = 14
# vllm/model_executor/layers/utils.py rocm_unquantized_gemm_impl: wvSplitK
# takes `0 < n <= 5` activation rows (no named constant there).
_VLLM_SKINNY_MAX_ROWS = 5
# strix_vllm/mxfp4.py _apply_impl: mxfp4_gemv takes `x_2d.size(0) <= 2`
# (no named constant there).
_MXFP4_GEMV_MAX_ROWS = 2


class _NotTaken(Exception):
    """The plugin does not take this layer; vLLM's path runs with it on."""


class _NoStock(Exception):
    """No stock kernel is timed for this layer (the message says why)."""


@dataclasses.dataclass(frozen=True)
class _Spec:
    """What decides a linear's kernels: one timing serves every layer with
    the same spec."""

    fmt: str
    n: int
    k: int
    bias: bool
    group: int  # scale group along K; 0 = one scale per output row
    scheme: str  # int8 only: "w8a16" (weight_packed) or "w8a8"
    zero_point: bool  # int4 only: asymmetric uint4
    fp16_unsafe: bool  # strix_vllm.FP16_ACT_UNSAFE: no fp16-activation FP8 tile


@dataclasses.dataclass
class _Res:
    us: float | None = None
    kernel: str | None = None
    backend: str | None = None
    note: str | None = None
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _Second:
    """A second timed path on the same weights (dense_w8 on bf16)."""

    calls: list[Callable[[torch.Tensor], Any]]
    applies: Callable[[int], bool]
    kernel: str
    nbytes: int


@dataclasses.dataclass
class _Path:
    calls: list[Callable[[torch.Tensor], Any]]  # one per weight copy
    label: Callable[[int], tuple[str, str]]  # rows -> (kernel, backend)
    second: _Second | None = None
    note: str | None = None


# ---------------------------------------------------------------- helpers
# (moe.py imports err, free_bytes and fp8_fill)


def err(where: str, exc: BaseException) -> str:
    """'<where>: <Type>: <first line of the message>'."""
    lines = str(exc).strip().splitlines()
    head = f"{where}: {type(exc).__name__}"
    return f"{head}: {lines[0]}" if lines else head


def free_bytes(opts: Options) -> int:
    """Bytes a case may still allocate under the process memory cap."""
    total = torch.cuda.get_device_properties(0).total_memory
    return int(total * opts.mem_fraction * _BUDGET_SHARE) - torch.cuda.memory_allocated()


def fp8_fill(out: torch.Tensor) -> torch.Tensor:
    """Fill an e4m3 tensor (dim 0 sliced, may be a padded view) with finite
    values: randn * 40 clamped to +-448, as bench/kernels/fp8_gemm.py builds
    them, in chunks of rows so no full fp32 copy is needed."""
    for i in range(0, out.size(0), _FILL_ROWS):
        part = out[i : i + _FILL_ROWS]
        src = torch.randn(part.shape, device=out.device).mul_(40).clamp_(-448, 448)
        part.copy_(src.to(torch.float8_e4m3fn))
    return out


def _cu_count() -> int:
    return torch.cuda.get_device_properties(0).multi_processor_count


def _disabled(op: str) -> bool:
    from strix_vllm import disabled

    return disabled(op)


def _archs(layer: Layer) -> list[str]:
    v = layer.geometry.get("architectures", layer.geometry.get("architecture"))
    if isinstance(v, str):
        return [v]
    return [str(a) for a in v] if isinstance(v, (list, tuple)) else []


def _int8_scheme(layer: Layer) -> str:
    """W8A16 (compressed-tensors `weight_packed` + group or channel scales) or
    W8A8 (signed int8 `weight`, channel scales, dynamic per-token
    activations). Taken from geometry["scheme"] when the inventory sets it,
    else from the tensor names."""
    v = layer.geometry.get("scheme")
    if isinstance(v, str):
        v = v.lower()
        return "w8a8" if "a8" in v and "a16" not in v else "w8a16"
    if layer.geometry.get("group_size") not in (None, 0, -1):
        return "w8a16"  # W8A8 checkpoints are per channel
    if any(t.endswith("weight_packed") for t in layer.tensors):
        return "w8a16"
    return "w8a8" if layer.tensors else "w8a16"


def _spec(layer: Layer) -> tuple[_Spec | None, str | None]:
    g = layer.geometry
    n = g.get("n") or (layer.shape[0] if len(layer.shape) == 2 else None)
    k = g.get("k") or (layer.shape[1] if len(layer.shape) == 2 else None)
    if not isinstance(n, int) or not isinstance(k, int) or n <= 0 or k <= 0:
        return None, f"no (N, K) in geometry {g} / shape {layer.shape}"
    group = g.get("group_size")
    group = int(group) if isinstance(group, int) and group > 0 else 0
    try:
        from strix_vllm import FP16_ACT_UNSAFE

        unsafe = any(a in FP16_ACT_UNSAFE for a in _archs(layer))
    except Exception:  # noqa: BLE001 - the plugin is needed for the strix column only
        unsafe = False
    return (
        _Spec(
            fmt=layer.fmt,
            n=n,
            k=k,
            bias=bool(g.get("bias")),
            group=group,
            scheme=_int8_scheme(layer) if layer.fmt == INT8 else "",
            zero_point=bool(g.get("zero_point")) if layer.fmt == INT4 else False,
            fp16_unsafe=unsafe,
        ),
        None,
    )


def _weight_bytes(s: _Spec) -> int:
    """Bytes the plugin's path stores for this linear: weight plus scales
    (row padding left out, at most 128 B per row)."""
    n, k = s.n, s.k
    g = s.group or k
    if s.fmt == BF16:
        b = 2 * n * k
    elif s.fmt == FP8_BLOCK:
        b = n * k + 4 * n * (k // 128)  # the per-row scales the skinny op reads
    elif s.fmt == FP8_CHANNEL:
        b = n * k + 4 * n
    elif s.fmt == INT8:
        b = n * k + (2 * n * (k // g) if s.scheme == "w8a16" else 4 * n)
    elif s.fmt == INT4:
        b = n * k // 2 + 2 * n * (k // g)
    elif s.fmt == MXFP4:
        b = n * k // 2 + n * k // 32
    elif s.fmt == NVFP4:
        b = n * k // 2 + n * k // 16
    elif s.fmt == MXFP8:
        b = n * k + n * k // 32
    else:
        return 0
    return b + (2 * n if s.bias else 0)


def _bias(s: _Spec) -> torch.Tensor | None:
    if not s.bias:
        return None
    return torch.randn(s.n, device="cuda", dtype=torch.bfloat16).mul_(0.02)


def _bf16_weight(n: int, k: int) -> torch.Tensor:
    """A bf16 [N, K] weight as vLLM's UnquantizedLinearMethod leaves it on
    ROCm (maybe_pad_weight_avoid_cache_aliasing: row stride off the alias)."""
    from vllm.model_executor.layers.utils import maybe_pad_weight_avoid_cache_aliasing

    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16).mul_(0.02)
    return maybe_pad_weight_avoid_cache_aliasing(w)


def _fp8_rows(n: int, k: int, pad: int) -> torch.Tensor:
    """e4m3 [N, K] as a view of [N, K + pad]."""
    buf = torch.empty((n, k + pad), dtype=torch.float8_e4m3fn, device="cuda")
    return fp8_fill(buf[:, :k])


def _vllm_skinny_on() -> bool:
    import vllm.envs as envs

    return bool(envs.VLLM_ROCM_USE_SKINNY_GEMM)


def _bf16_label(k: int, slice_rows: int | None) -> Callable[[int], tuple[str, str]]:
    """slice_rows: strix_vllm.gemm.ROWS when the gemm_rows wrapper takes the
    layer, else None."""
    skinny = _vllm_skinny_on() and k % 8 == 0

    def label(rows: int) -> tuple[str, str]:
        if slice_rows is not None and rows > slice_rows:
            return "hipBLASLt in 1024-row slices (gemm_rows)", HIPBLASLT
        if skinny and rows <= _VLLM_SKINNY_MAX_ROWS:
            return "wvSplitK (vLLM skinny GEMM)", VLLM
        return "hipBLASLt (torch linear)", HIPBLASLT

    return label


# ---------------------------------------------------------------- strix paths


def _strix_bf16(s: _Spec, copies: int, cu: int, opts: Options) -> _Path:
    """vLLM's rocm_unquantized_gemm as the plugin rebinds it
    (strix_vllm/gemm.py register: K >= MIN_K goes to _sliced_impl)."""
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    from strix_vllm import dense_w8 as p_dw8
    from strix_vllm import gemm as p_gemm

    sliced = not _disabled("gemm_rows") and s.k >= p_gemm.MIN_K
    gemm = p_gemm._sliced_impl if sliced else rocm_unquantized_gemm_impl
    bias = _bias(s)
    ws = [_bf16_weight(s.n, s.k) for _ in range(copies)]
    calls = [lambda x, w=w: gemm(x, w, bias) for w in ws]
    path = _Path(calls, _bf16_label(s.k, p_gemm.ROWS if sliced else None))

    # dense_w8's int8 copy, under the checks of dense_w8.register's convert():
    # bf16 2-D, K % 16 == 0, N >= 16 (its STRIX_DENSE_W8_MAX_GB budget is
    # process-wide and not modelled).
    if not ws:
        return path
    if _disabled("dense_w8"):
        path.note = "dense_w8 disabled"
    elif s.k % 16 or s.n < 16:
        path.note = "dense_w8 does not take K % 16 != 0 or N < 16"
    elif s.n * s.k * _DENSE_W8_BUILD_BYTES > free_bytes(opts):
        path.note = "dense_w8 copy not built: over the memory cap"
    else:
        quant = [(w, *p_dw8._quantize(w)) for w in ws]
        w_q0, w_s0 = quant[0][1], quant[0][2]
        dcalls = [
            lambda x, w=w, q=q, sc=sc, gr=gr: p_dw8._impl(x, w, q, sc, bias, cu, gr)
            for w, q, sc, gr in quant
        ]
        path.second = _Second(
            dcalls,
            lambda rows: p_dw8.skinny_ok(rows, w_q0),
            "w8a16_skinny_gemm (dense_w8 copy)",
            s.n * s.k + w_s0.numel() * w_s0.element_size(),
        )
    return path


def _fp8_label(s: _Spec, raw: bool) -> Callable[[int], tuple[str, str]]:
    from strix_vllm import fp8 as p

    def label(rows: int) -> tuple[str, str]:
        # The branch order of strix_vllm/fp8.py _apply_impl.
        if rows <= p.MAX_SKINNY_ROWS:
            return "fp8_skinny_gemm", HIP
        if rows < p.DEQUANT_MIN_M:
            if raw and rows <= p.RAW_MAX_M:
                return "fp8_wmma_gemm_raw", HIP
            return "fp8_wmma_gemm", HIP
        sliced = s.k >= p.SLICE_MIN_K and rows > p.SLICE_ROWS
        return (
            "fp8_dequant + hipBLASLt" + (" in 1024-row slices" if sliced else ""),
            HIPBLASLT,
        )

    return label


def _fp8_block_weights(n: int, k: int):
    """Mirrors StrixFp8BlockScaledMMKernel.process_weights_after_loading
    (strix_vllm/fp8.py), which needs a vLLM layer: the e4m3 rows padded off
    the 1 KiB cliff, fp32 block scales [ceil(N/128), K/128], and the same
    scales expanded to one row per output channel [N, K/128]."""
    from strix_vllm import fp8 as p

    pad = p._STRIDE_PAD_BYTES if k % p._WEIGHT_CLIFF_BYTES == 0 else 0
    w = _fp8_rows(n, k, pad)
    bs = torch.rand(-(-n // p._BLOCK), k // p._BLOCK, device="cuda").mul_(0.02).add_(0.005)
    rs = bs.repeat_interleave(p._BLOCK, dim=0)[:n].contiguous()
    return w, bs, rs


def _strix_fp8_block(s: _Spec, copies: int, cu: int, opts: Options) -> _Path:
    from strix_vllm import fp8 as p

    if _disabled("fp8"):
        raise _NotTaken("STRIX_DISABLE=fp8")
    if s.k % p._BLOCK:
        raise _NotTaken(f"K={s.k} is not a multiple of {p._BLOCK}")
    # StrixFp8BlockScaledMMKernel: _RAW[0] and fp16_activations_ok("fp8_raw").
    raw = not _disabled("fp8_raw") and not s.fp16_unsafe
    bias = _bias(s)
    sets = [_fp8_block_weights(s.n, s.k) for _ in range(copies)]
    calls = [
        lambda x, w=w, bs=bs, rs=rs: p._apply_impl(x, w, bs, rs, bias, cu, raw)
        for w, bs, rs in sets
    ]
    return _Path(calls, _fp8_label(s, raw), note=None if raw else "fp8_raw off")


def _strix_fp8_channel(s: _Spec, copies: int, cu: int, opts: Options) -> _Path:
    """Weights as StrixFp8ChannelMMKernel.process_weights_after_loading
    (strix_vllm/fp8.py) leaves them: rows padded off the 1 KiB cliff, one
    fp32 scale per output row, passed as both scale arguments."""
    from strix_vllm import fp8 as p

    if _disabled("fp8") or _disabled("fp8_channel"):
        raise _NotTaken("STRIX_DISABLE=fp8 / fp8_channel")
    if s.k % p._CH_K:
        raise _NotTaken(f"K={s.k} is not a multiple of {p._CH_K}")
    raw = not _disabled("fp8_raw") and not s.fp16_unsafe
    pad = p._STRIDE_PAD_BYTES if s.k % p._WEIGHT_CLIFF_BYTES == 0 else 0
    bias = _bias(s)
    sets = []
    for _ in range(copies):
        w = _fp8_rows(s.n, s.k, pad)
        sc = torch.rand(s.n, device="cuda").mul_(0.02).add_(0.005)
        sets.append((w, sc))
    calls = [lambda x, w=w, sc=sc: p._apply_impl(x, w, sc, sc, bias, cu, raw) for w, sc in sets]
    return _Path(calls, _fp8_label(s, raw), note=None if raw else "fp8_raw off")


def _strix_w8a16(s: _Spec, copies: int, cu: int, opts: Options) -> _Path:
    """compressed-tensors W8A16: weights through linear._pack_w8_rows as
    StrixW8A16LinearKernel.process_weights_after_loading does, bf16 scales
    [N, K/G] (per channel: [N], the skinny op's per-channel contract)."""
    from strix_vllm import linear as p

    if _disabled("w8a16"):
        raise _NotTaken("STRIX_DISABLE=w8a16")
    if s.group not in (0, 32, 128):
        raise _NotTaken(f"group {s.group} not in (per channel, 32, 128)")
    if s.k % 128:
        raise _NotTaken(f"K={s.k} is not a multiple of 128")
    bias = _bias(s)
    sets = []
    for _ in range(copies):
        w_q = p._pack_w8_rows(torch.randint(0, 256, (s.n, s.k), dtype=torch.int32, device="cuda"))
        shape = (s.n, s.k // s.group) if s.group else (s.n,)
        w_s = torch.rand(shape, device="cuda").mul_(1e-3).add_(1e-4).to(torch.bfloat16)
        sets.append((w_q, w_s))
    calls = [lambda x, q=q, sc=sc: p._apply_impl(x, q, sc, bias, cu, s.group) for q, sc in sets]

    def label(rows: int) -> tuple[str, str]:
        if rows <= p.MAX_SKINNY_BATCH_SIZE:
            return "w8a16_skinny_gemm", HIP
        return "w8a8_wmma_gemm", HIP

    return _Path(calls, label)


def _strix_w8a8(s: _Spec, copies: int, cu: int, opts: Options) -> _Path:
    """W8A8: excess-128 bytes and fp32 [N] scales, as
    StrixW8A8LinearKernel.process_weights_after_loading (strix_vllm/int8.py)
    leaves them (its repack is an in-place XOR of the signed bytes)."""
    from strix_vllm import int8 as p

    if _disabled("w8a8"):
        raise _NotTaken("STRIX_DISABLE=w8a8")
    bias = _bias(s)
    sets = []
    for _ in range(copies):
        w_q = torch.randint(0, 256, (s.n, s.k), dtype=torch.uint8, device="cuda")
        w_s = torch.rand(s.n, device="cuda").mul_(1e-3).add_(1e-4)
        sets.append((w_q, w_s))
    calls = [lambda x, q=q, sc=sc: p._apply_impl(x, q, sc, bias) for q, sc in sets]
    return _Path(calls, lambda rows: ("w8a8_wmma_gemm", HIP))


def _int4_skinny(n: int, k: int) -> torch.Tensor:
    """uint4b8 [N, K] through vLLM's pack_skinny_int4, the layout
    RDNAHybridW4A16LinearKernel (and the plugin's subclass) stores."""
    from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import (
        pack_skinny_int4,
    )

    return pack_skinny_int4(torch.randint(0, 16, (n, k), dtype=torch.int32, device="cuda"))


def _int4_scales(n: int, k: int, group: int) -> torch.Tensor:
    return torch.rand(n, k // group, device="cuda").mul_(0.02).add_(0.001).to(torch.bfloat16)


def _strix_w4a16(s: _Spec, copies: int, cu: int, opts: Options) -> _Path:
    from strix_vllm import linear as p
    from strix_vllm.mxfp4 import use_dequant

    if _disabled("w4a16"):
        raise _NotTaken("STRIX_DISABLE=w4a16")
    if s.zero_point:
        raise _NotTaken("asymmetric uint4: StrixW4A16LinearKernel takes uint4b8 only")
    if s.group not in (32, 128):
        raise _NotTaken(f"group {s.group or 'per channel'} not in (32, 128)")
    if s.k % 128:
        raise _NotTaken(f"K={s.k} is not a multiple of 128")
    bias = _bias(s)
    sets = [(_int4_skinny(s.n, s.k), _int4_scales(s.n, s.k, s.group)) for _ in range(copies)]
    calls = [
        lambda x, q=q, sc=sc: p._w4_apply_impl(x, q, sc, bias, cu, s.group) for q, sc in sets
    ]

    def label(rows: int) -> tuple[str, str]:
        # The branch order of strix_vllm/linear.py _w4_apply_impl (bf16 scales).
        if rows <= p.MAX_SKINNY_BATCH_SIZE:
            return "wvSplitK_int4_g (vLLM skinny int4)", VLLM
        if s.group == 32 and rows > p.W4A16_MIN_M:
            if use_dequant(rows, s.k):
                return "w4a16_dequant + hipBLASLt", HIPBLASLT
            return "w4a16_wmma_gemm", HIP
        return "w4a8_wmma_gemm", HIP

    return _Path(calls, label)


def _mxfp4_weights(n: int, k: int):
    """Quark MXFP4 as loaded (the plugin uses it in place): e2m1 pairs
    u8 [N, K/2] and e8m0 scales u8 [N, K/32] near 2^0 (tests/test_mxfp4.py)."""
    w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
    sc = torch.randint(118, 134, (n, k // 32), dtype=torch.uint8, device="cuda")
    return w, sc


def _strix_mxfp4(s: _Spec, copies: int, cu: int, opts: Options) -> _Path:
    from strix_vllm import mxfp4 as p

    if _disabled("mxfp4"):
        raise _NotTaken("STRIX_DISABLE=mxfp4")
    if s.k % 128:
        raise _NotTaken(f"K={s.k} is not a multiple of 128 (the plugin fails the load)")
    bias = _bias(s)
    sets = [_mxfp4_weights(s.n, s.k) for _ in range(copies)]
    calls = [lambda x, w=w, sc=sc: p._apply_impl(x, w, sc, bias) for w, sc in sets]
    # mxfp4_gemv's other conditions: no bias, x.stride(0) % 8, w.stride(0) % 16.
    gemv_ok = bias is None and s.k % 8 == 0 and (s.k // 2) % 16 == 0

    def label(rows: int) -> tuple[str, str]:
        if rows <= _MXFP4_GEMV_MAX_ROWS and gemv_ok:
            return "mxfp4_gemv", HIP
        if p.use_dequant(rows, s.k):
            return "mxfp4_dequant + hipBLASLt", HIPBLASLT
        return "mxfp4_wmma_gemm", HIP

    return _Path(calls, label)


def _strix_path(s: _Spec, copies: int, cu: int, opts: Options) -> _Path:
    if s.fmt == BF16:
        return _strix_bf16(s, copies, cu, opts)
    if s.fmt == FP8_BLOCK:
        return _strix_fp8_block(s, copies, cu, opts)
    if s.fmt == FP8_CHANNEL:
        return _strix_fp8_channel(s, copies, cu, opts)
    if s.fmt == INT8:
        if s.scheme == "w8a8":
            return _strix_w8a8(s, copies, cu, opts)
        return _strix_w8a16(s, copies, cu, opts)
    if s.fmt == INT4:
        return _strix_w4a16(s, copies, cu, opts)
    if s.fmt == MXFP4:
        return _strix_mxfp4(s, copies, cu, opts)
    raise _NotTaken(f"no strix op for linear/{s.fmt}")


# ---------------------------------------------------------------- stock paths


def _stock_bf16(s: _Spec, copies: int, cu: int) -> _Path:
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    bias = _bias(s)
    ws = [_bf16_weight(s.n, s.k) for _ in range(copies)]
    calls = [lambda x, w=w: rocm_unquantized_gemm_impl(x, w, bias) for w in ws]
    return _Path(calls, _bf16_label(s.k, None))


def _stock_fp8_block(s: _Spec, copies: int, cu: int) -> _Path:
    """TritonFp8BlockScaledMMKernel (vllm/model_executor/kernels/linear/
    scaled_mm/triton.py): QuantFP8's per-token-group fp8 quantize of the
    activations (forward_hip without AITER -> per_token_group_quant_fp8),
    then w8a8_triton_block_scaled_mm, on weights through
    process_fp8_weight_block_strategy."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
        process_fp8_weight_block_strategy,
        w8a8_triton_block_scaled_mm,
    )
    from vllm.platforms import current_platform

    fp8 = current_platform.fp8_dtype()
    bias = _bias(s)
    sets = []
    for _ in range(copies):
        w = _fp8_rows(s.n, s.k, 0)
        bs = torch.rand(-(-s.n // 128), -(-s.k // 128), device="cuda").mul_(0.02).add_(0.005)
        sets.append(process_fp8_weight_block_strategy(w, bs))

    def call(x, w, bs):
        q, xs = per_token_group_quant_fp8(
            x, 128, dtype=fp8, column_major_scales=False, use_ue8m0=False
        )
        out = w8a8_triton_block_scaled_mm(q, w, xs, bs, [128, 128], torch.bfloat16)
        return out if bias is None else out + bias

    calls = [lambda x, w=w, bs=bs: call(x, w, bs) for w, bs in sets]
    return _Path(
        calls, lambda rows: ("per_token_group_quant_fp8 + w8a8_triton_block_scaled_mm", TRITON)
    )


def _stock_w8a16(s: _Spec, copies: int, cu: int) -> _Path:
    """TritonW4A16LinearKernel with 8-bit weights (the first ROCm MP kernel
    that takes uint8b128 on gfx1151): N-packed int32 [K, N/4], scales
    [K/G, N]."""
    from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import (
        TRITON_W4A16_SUPPORTED_GROUP_SIZES,
        triton_w4a16_gemm,
    )

    g = s.group or s.k
    if s.n % 4:
        raise _NoStock(f"TritonW4A16LinearKernel needs N % 4 == 0 (N={s.n})")
    if g not in TRITON_W4A16_SUPPORTED_GROUP_SIZES and g != s.k:
        raise _NoStock(f"TritonW4A16LinearKernel does not take group {g}")
    bias = _bias(s)
    sets = []
    for _ in range(copies):
        b_q = torch.randint(0, 256, (s.k, s.n), dtype=torch.uint8, device="cuda").view(torch.int32)
        sc = torch.rand(s.k // g, s.n, device="cuda").mul_(1e-3).add_(1e-4).to(torch.bfloat16)
        sets.append((b_q, sc))

    def call(x, b_q, sc):
        out = triton_w4a16_gemm(x.contiguous(), b_q, sc, None, g, 128, 8)
        return out if bias is None else out.add_(bias)

    calls = [lambda x, b=b, sc=sc: call(x, b, sc) for b, sc in sets]
    return _Path(calls, lambda rows: ("triton_w4a16_gemm (8-bit)", TRITON))


def _stock_w8a8(s: _Spec, copies: int, cu: int) -> _Path:
    """TritonInt8ScaledMMLinearKernel.apply_weights: dynamic per-token int8
    quantize (scaled_int8_quant), then triton_scaled_mm on the [K, N] view."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
        triton_scaled_mm,
    )

    bias = _bias(s)
    sets = []
    for _ in range(copies):
        w = torch.randint(-128, 128, (s.n, s.k), dtype=torch.int8, device="cuda")
        ws = torch.rand(s.n, 1, device="cuda").mul_(1e-3).add_(1e-4)
        sets.append((w.t(), ws))

    def call(x, w_t, ws):
        xq, xs, _ = ops.scaled_int8_quant(x.contiguous(), None, None, symmetric=True)
        return triton_scaled_mm(
            xq, w_t, scale_a=xs, scale_b=ws, out_dtype=torch.bfloat16, bias=bias
        )

    calls = [lambda x, w=w, ws=ws: call(x, w, ws) for w, ws in sets]
    return _Path(calls, lambda rows: ("scaled_int8_quant + triton_scaled_mm", TRITON))


def _stock_w4a16(s: _Spec, copies: int, cu: int) -> _Path:
    """RDNAHybridW4A16LinearKernel where it applies (group 32/64/128,
    K % 16 == 0): its _rdna_hybrid_w4a16_apply_impl on the same packed
    weights the plugin uses; else TritonW4A16LinearKernel."""
    from vllm.model_executor.kernels.linear.mixed_precision import rdna_hybrid_w4a16 as rh

    bias = _bias(s)
    if s.group in rh.SUPPORTED_GROUP_SIZES and s.k % 16 == 0 and s.k % s.group == 0:
        if s.zero_point and s.n % 8:
            raise _NoStock(f"zero points need N % 8 == 0 (N={s.n})")
        sets = []
        for _ in range(copies):
            zp = None
            if s.zero_point:
                zp = torch.randint(
                    0, 256, (s.n // 8, (s.k // s.group) * 4), dtype=torch.uint8, device="cuda"
                ).view(torch.int32)
            sets.append((_int4_skinny(s.n, s.k), _int4_scales(s.n, s.k, s.group), zp))
        calls = [
            lambda x, q=q, sc=sc, zp=zp: rh._rdna_hybrid_w4a16_apply_impl(
                x, q, sc, zp, bias, cu, s.group, None, None
            )
            for q, sc, zp in sets
        ]
        skinny_max = rh._max_skinny_batch_size()

        def label(rows: int) -> tuple[str, str]:
            if rows <= skinny_max:
                return "wvSplitK_int4_g", VLLM
            return "triton_w4a16_skinny_fmt_gemm", TRITON

        return _Path(calls, label)

    from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import (
        TRITON_W4A16_SUPPORTED_GROUP_SIZES,
        triton_w4a16_gemm,
    )

    g = s.group or s.k
    if s.n % 8:
        raise _NoStock(f"TritonW4A16LinearKernel needs N % 8 == 0 (N={s.n})")
    if g not in TRITON_W4A16_SUPPORTED_GROUP_SIZES and g != s.k:
        raise _NoStock(f"no vLLM int4 kernel takes group {g}")
    sets = []
    for _ in range(copies):
        b_q = torch.randint(0, 256, (s.k, s.n // 2), dtype=torch.uint8, device="cuda").view(
            torch.int32
        )
        sc = torch.rand(s.k // g, s.n, device="cuda").mul_(0.02).add_(0.001).to(torch.bfloat16)
        zp = None
        if s.zero_point:
            zp = torch.randint(0, 256, (s.k // g, s.n // 2), dtype=torch.uint8, device="cuda").view(
                torch.int32
            )
        sets.append((b_q, sc, zp))

    def call(x, b_q, sc, zp):
        out = triton_w4a16_gemm(x.contiguous(), b_q, sc, zp, g, 0 if zp is not None else 8, 4)
        return out if bias is None else out.add_(bias)

    calls = [lambda x, b=b, sc=sc, zp=zp: call(x, b, sc, zp) for b, sc, zp in sets]
    return _Path(calls, lambda rows: ("triton_w4a16_gemm", TRITON))


def _stock_mxfp4(s: _Spec, copies: int, cu: int) -> _Path:
    """EmulationMxfp4LinearKernel.apply_weights for Quark's kMxfp4Dynamic
    checkpoints: activation QDQ, per-call weight dequant, F.linear."""
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        dequant_mxfp4,
        quant_dequant_mxfp4,
    )

    bias = _bias(s)
    sets = [_mxfp4_weights(s.n, s.k) for _ in range(copies)]

    def call(x, w, sc):
        return torch.nn.functional.linear(
            quant_dequant_mxfp4(x), dequant_mxfp4(w, sc, x.dtype), bias
        )

    calls = [lambda x, w=w, sc=sc: call(x, w, sc) for w, sc in sets]
    return _Path(
        calls, lambda rows: ("EmulationMxfp4: qdq_mxfp4 + dq_mxfp4 + hipBLASLt", HIPBLASLT)
    )


def _stock_path(s: _Spec, copies: int, cu: int) -> _Path:
    if s.fmt == BF16:
        return _stock_bf16(s, copies, cu)
    if s.fmt == FP8_BLOCK:
        return _stock_fp8_block(s, copies, cu)
    if s.fmt == FP8_CHANNEL:
        raise _NoStock(
            "vLLM has no per-channel FP8 linear kernel on gfx1151 (stock fails at start-up)"
        )
    if s.fmt == INT8:
        return _stock_w8a8(s, copies, cu) if s.scheme == "w8a8" else _stock_w8a16(s, copies, cu)
    if s.fmt == INT4:
        return _stock_w4a16(s, copies, cu)
    if s.fmt == MXFP4:
        return _stock_mxfp4(s, copies, cu)
    if s.fmt == NVFP4:
        raise _NoStock("EmulationNvFp4LinearKernel is not driven here")
    if s.fmt == MXFP8:
        raise _NoStock("EmulationMxfp8LinearKernel is not driven here")
    raise _NoStock(f"no stock kernel for linear/{s.fmt}")


def _floor_path(s: _Spec, copies: int, cu: int) -> _Path:
    ws = [torch.randn(s.n, s.k, device="cuda", dtype=torch.bfloat16) for _ in range(copies)]
    calls = [lambda x, w=w: torch.nn.functional.linear(x, w) for w in ws]
    return _Path(calls, lambda rows: ("hipBLASLt bf16", HIPBLASLT))


# ---------------------------------------------------------------- running


def _time_calls(calls, x: torch.Tensor, rows: int, reps: int) -> tuple[float, str]:
    def launch():
        for c in calls:
            c(x)

    return timing.time_us(launch, rows, reps, per=len(calls))


def _row_bytes(s: _Spec, rows: int) -> int:
    """Rough bytes one call allocates at `rows`: activation and output with
    their fp16 / quantized copies, plus a bf16 weight for the dequant paths."""
    return rows * (s.k + s.n) * 2 * 4 + (2 * s.n * s.k if rows > DECODE_MAX_ROWS else 0)


def _drop_dead_w8a8_scales() -> None:
    """linear._W8A8_PREP caches fp32 scales by weight id behind a weakref;
    drop the entries whose weight this bench has freed."""
    try:
        from strix_vllm import linear as p
    except Exception:  # noqa: BLE001
        return
    for key in [k for k, (ref, _) in p._W8A8_PREP.items() if ref() is None]:
        p._W8A8_PREP.pop(key, None)


def _run(
    tag: str,
    s: _Spec,
    rows_list: list[int],
    build: Callable[[int], _Path],
    nbytes: int,
    opts: Options,
) -> dict[int, _Res]:
    """Build one path's weights once, time it at each row count, free it.
    _NotTaken / _NoStock from `build` propagate to the caller."""
    copies = timing.copies_for(max(nbytes, 1))
    need = copies * nbytes + s.n * s.k * _BUILD_BYTES.get(s.fmt, 2)
    if need > free_bytes(opts):
        # Builders check before they allocate, so zero copies still raises
        # _NotTaken / _NoStock: that verdict beats "too big".
        try:
            build(0)
        except (_NotTaken, _NoStock):
            timing.free()
            raise
        except Exception:  # noqa: BLE001
            pass
        timing.free()
        note = f"{tag}: skipped, weights need {need / 2**30:.1f} GiB over the memory cap"
        return {r: _Res(note=note) for r in rows_list}
    try:
        path = build(copies)
    except (_NotTaken, _NoStock):
        timing.free()
        raise
    except Exception as e:  # noqa: BLE001 - one failing path must not end the case
        timing.free()
        return {r: _Res(note=err(tag, e)) for r in rows_list}
    res: dict[int, _Res] = {}
    for r in rows_list:
        kernel, backend = path.label(r)
        if _row_bytes(s, r) > free_bytes(opts):
            res[r] = _Res(None, kernel, backend, f"{tag}: skipped at {r} rows, over the memory cap")
            continue
        out = _Res(None, kernel, backend, path.note, {"copies": len(path.calls)})
        x = None
        try:
            x = torch.randn(r, s.k, device="cuda", dtype=torch.bfloat16)
            out.us, out.extra["timer"] = _time_calls(path.calls, x, r, opts.reps)
        except Exception as e:  # noqa: BLE001
            out.note = err(tag, e)
        if path.second is not None and x is not None and path.second.applies(r):
            try:
                us, timer = _time_calls(path.second.calls, x, r, opts.reps)
                out.extra["dense_w8_us"] = us
                out.extra["dense_w8_timer"] = timer
                out.extra["dense_w8_kernel"] = path.second.kernel
                out.extra["dense_w8_floor_us"] = timing.read_floor_us(path.second.nbytes)
            except Exception as e:  # noqa: BLE001
                out.extra["dense_w8_note"] = err("dense_w8", e)
        del x
        res[r] = out
    del path
    _drop_dead_w8a8_scales()
    timing.free()
    return res


def _join(*parts: str | None) -> str | None:
    text = "; ".join(p for p in parts if p)
    return text or None


def _measure(layer: Layer, opts: Options) -> list[Timing]:
    rows_list = list(opts.rows)
    out = {r: Timing(layer_key=layer.key, family=LINEAR, rows=r) for r in rows_list}
    s, why = _spec(layer)
    if s is None:
        for t in out.values():
            t.note = why
        return list(out.values())
    torch.manual_seed(opts.seed)
    cu = _cu_count()
    nbytes = _weight_bytes(s)
    notes: dict[int, list[str | None]] = {r: [] for r in rows_list}

    strix: dict[int, _Res] | None = None
    not_taken: str | None = None
    try:
        strix = _run(
            "strix", s, rows_list, lambda c: _strix_path(s, c, cu, opts), nbytes, opts
        )
    except _NotTaken as e:
        not_taken = str(e)

    stock: dict[int, _Res] | None = None
    no_stock: str | None = None
    if opts.stock or not_taken is not None:
        # Stock weights: the plugin's byte count is close enough for sizing.
        try:
            stock = _run("stock", s, rows_list, lambda c: _stock_path(s, c, cu), nbytes, opts)
        except _NoStock as e:
            no_stock = str(e)

    floor_rows = [r for r in rows_list if r > DECODE_MAX_ROWS]
    floor: dict[int, _Res] = {}
    if floor_rows:
        fs = dataclasses.replace(s, fmt=BF16, bias=False)
        floor = _run("floor", fs, floor_rows, lambda c: _floor_path(fs, c, cu), 2 * s.n * s.k, opts)

    for r in rows_list:
        t = out[r]
        if not_taken is None and strix is not None:
            sr = strix[r]
        elif stock is not None:
            st = stock[r]
            sr = _Res(st.us, st.kernel, st.backend, None, dict(st.extra))
            notes[r].append(f"plugin leaves it on vLLM's path: {not_taken}")
            if st.note:
                notes[r].append(st.note)
        else:
            sr = _Res()
            notes[r].append(_join(not_taken, no_stock))
        t.strix_us, t.strix_kernel, t.backend = sr.us, sr.kernel, sr.backend
        t.extra.update(sr.extra)
        if not_taken is None:
            notes[r].append(sr.note)
        if opts.stock:
            if stock is not None:
                st = stock[r]
                t.stock_us, t.stock_kernel = st.us, st.kernel
                if "timer" in st.extra:
                    t.extra["stock_timer"] = st.extra["timer"]
                if not_taken is None:
                    notes[r].append(st.note)
            elif no_stock is not None and not_taken is None:
                notes[r].append(f"stock: {no_stock}")
        if r <= DECODE_MAX_ROWS:
            t.floor_us = timing.read_floor_us(nbytes) if nbytes else None
            t.floor_kind = "read" if nbytes else None
        else:
            fr = floor.get(r, _Res())
            t.floor_us, t.floor_kind = fr.us, "hipblaslt"
            if fr.note:
                notes[r].append(fr.note)
            for key, us in (("strix", t.strix_us), ("stock", t.stock_us), ("floor", fr.us)):
                if us:
                    t.extra[f"{key}_tflops"] = timing.tflops(r, s.n, s.k, us)
        t.extra.update({"fmt": s.fmt, "n": s.n, "k": s.k, "group": s.group})
        if s.fmt == INT8:
            t.extra["scheme"] = s.scheme
        t.note = _join(*notes[r])
    return [out[r] for r in rows_list]


def _group_key(layer: Layer) -> tuple:
    s, _ = _spec(layer)
    return ("bad", layer.key) if s is None else dataclasses.astuple(s)


def cases(layers: list[Layer], opts: Options) -> Iterator[Timing]:
    """One Timing per (linear layer, row count); layers that share a spec
    are timed once."""
    mine = [x for x in layers if x.family in FAMILIES]
    groups: dict[tuple, list[Layer]] = {}
    for layer in mine:
        groups.setdefault(_group_key(layer), []).append(layer)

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
            results = [Timing(rep.key, LINEAR, r, note=setup) for r in opts.rows]
        else:
            try:
                results = _measure(rep, opts)
            except Exception as e:  # noqa: BLE001 - never raise for one layer
                results = [Timing(rep.key, LINEAR, r, note=err("case", e)) for r in opts.rows]
            timing.free()
        for t in results:
            for layer in group:
                yield dataclasses.replace(t, layer_key=layer.key, extra=dict(t.extra))
