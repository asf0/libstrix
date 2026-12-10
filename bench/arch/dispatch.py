# SPDX-License-Identifier: GPL-3.0-only
"""The plugin's per-call kernel choice for a dense linear, from the C++
dispatch itself (CPU).

The routing of every quantized linear lives in csrc/dispatch/ and runs inside
one op per format (torch.ops.strix.linear_fp8, linear_w8a16, linear_w4a16,
linear_w8a8, linear_mxfp4, dense_w8). Each has a `*_choose` op that returns
the (kernel, cfg) the op would call for the same arguments, from the same C++
function. The functions here build meta tensors laid out as the plugin's
`process_weights_after_loading` leaves the weights, so nothing is allocated
and no GPU is needed, and ask those ops. Policy ops a hot-A/B candidate
overrides (w8a8_row_bounds, fp8_skinny_cfg, dense_w8_skinny_ok, ...) are
called by the choose ops through the dispatcher, so an override shows here.

Loading the ops needs `import strix` (_C.so); `ops()` raises ImportError with
the reason when it does not load.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

_META = "meta"
# Row strides that are a multiple of this alias in the vector caches on gfx11;
# the plugin pads such int8 / fp8 rows by one 128-byte line (pack_w8_rows,
# fp8_prep_block, w8a8_prep).
_CLIFF, _PAD = 1024, 128


def ops() -> Any:
    """torch.ops.strix with _C.so loaded."""
    import strix  # noqa: F401  (loads _C.so: torch.ops.strix and strix._C)

    return torch.ops.strix


def consts() -> Any:
    """strix._C: the C++ constants (FP8_*, W8A8_*, DENSE_W8_*, MXFP4_*, ...)."""
    import strix

    return strix._C


def _mt(shape: tuple[int, ...], dtype: torch.dtype, row_stride: int | None = None) -> torch.Tensor:
    if row_stride is None or len(shape) != 2:
        return torch.empty(shape, dtype=dtype, device=_META)
    return torch.empty_strided(shape, (row_stride, 1), dtype=dtype, device=_META)


def _rows8(k: int) -> int:
    """Row stride of a padded uint8 / fp8 [N, K] weight."""
    return k + _PAD if k % _CLIFF == 0 else k


def _x(rows: int, k: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return _mt((rows, k), dtype)


def fp8(rows: int, n: int, k: int, block: bool, raw: bool) -> tuple[str, int]:
    """linear_fp8_choose: fp8_skinny_gemm, fp8_wmma_gemm_raw, fp8_wmma_gemm or
    fp8_dequant (then hipBLASLt)."""
    kernel, cfg = ops().linear_fp8_choose(rows, n, k, block, raw)
    return str(kernel), int(cfg)


def w8a16(rows: int, n: int, k: int, group: int) -> tuple[str, int]:
    """linear_w8a16_choose on StrixW8A16LinearKernel's layout: uint8 rows
    (pack_w8_rows) and bf16 scales [N, K/G] (group 0: per channel, [N]):
    w8a16_skinny_gemm, w8a16_stream_gemm, dequant_linear (32-element groups,
    then hipBLASLt) or w8a8_wmma_gemm."""
    w_q = _mt((n, k), torch.uint8, _rows8(k))
    w_s = _mt((n, k // group) if group > 0 else (n,), torch.bfloat16)
    kernel, cfg = ops().linear_w8a16_choose(_x(rows, k), w_q, w_s, None, 40, group)
    return str(kernel), int(cfg)


def w4a16(rows: int, n: int, k: int, group: int,
          scale_dtype: torch.dtype = torch.bfloat16) -> tuple[str, int]:
    """linear_w4a16_choose on vLLM's packed int4 buffer [N, K/2] with scales
    [N, K/G] (group 0: per channel, passed as -1 like vLLM's config): w4a16_skinny_gemm, w4a16_stream_gemm, wvSplitK_int4_g (vLLM),
    w4a16_dequant (then hipBLASLt), w4a16_wmma_gemm or w4a8_wmma_gemm."""
    w_q = _mt((n, k // 2), torch.uint8)
    w_s = _mt((n, k // group) if group > 0 else (n, 1), scale_dtype)
    kernel, cfg = ops().linear_w4a16_choose(_x(rows, k), w_q, w_s, None, 40, group or -1)
    return str(kernel), int(cfg)


def w8a8(rows: int, n: int, k: int, decode: bool) -> tuple[str, int]:
    """linear_w8a8_choose: w8a8_wmma_gemm, or with w8a8_decode (bf16 scale copy,
    rows off the 1 KiB stride when K % 64 == 0) w8a16_skinny_gemm and
    w8a16_stream_gemm for small batches."""
    s16 = decode and k % 64 == 0
    w_q = _mt((n, k), torch.uint8, _rows8(k) if s16 else None)
    w_s = _mt((n,), torch.float32)
    w_s16 = _mt((n,), torch.bfloat16) if s16 else None
    kernel, cfg = ops().linear_w8a8_choose(_x(rows, k), w_q, w_s, None, w_s16, 40)
    return str(kernel), int(cfg)


def mxfp4(rows: int, n: int, k: int, bias: bool) -> tuple[str, int]:
    """linear_mxfp4_choose on the Quark layout as loaded: e2m1 pairs u8
    [N, K/2], e8m0 u8 [N, K/32]: mxfp4_gemv, mxfp4_dequant (then hipBLASLt)
    or mxfp4_wmma_gemm."""
    w_q = _mt((n, k // 2), torch.uint8)
    w_s = _mt((n, k // 32), torch.uint8)
    b = _mt((n,), torch.bfloat16) if bias else None
    kernel, cfg = ops().linear_mxfp4_choose(_x(rows, k), w_q, w_s, b)
    return str(kernel), int(cfg)


def dense_w8(rows: int, n: int, k: int, stream_on: bool = False) -> tuple[str, int]:
    """dense_w8_choose on dense_w8's int8 copy of a bf16 [N, K] weight
    (group 128 when K % 128 == 0, else per channel): w8a16_skinny_gemm,
    w8a16_stream_gemm or rocm_unquantized_gemm (the bf16 weight)."""
    group = 128 if k % 128 == 0 else 0
    weight = _mt((n, k), torch.bfloat16)
    w_q = _mt((n, k), torch.uint8, _rows8(k))
    w_s = _mt((n, k // 128) if group else (n,), torch.bfloat16)
    kernel, cfg = ops().dense_w8_choose(_x(rows, k), weight, w_q, w_s, None, 40, group, stream_on)
    return str(kernel), int(cfg)


def dense_w8_rows_ok(rows: int, numel: int) -> bool:
    """dense_w8_skinny_ok: whether `rows` rows read an int8 copy of `numel`
    elements."""
    return bool(ops().dense_w8_skinny_ok(rows, numel))


def max_rows(choose: Callable[[int], tuple[str, int]], kernel: str, limit: int = 64) -> int:
    """The largest r <= limit such that rows 1..r all choose `kernel` (0 when
    one row does not)."""
    r = 0
    while r < limit and choose(r + 1)[0] == kernel:
        r += 1
    return r
