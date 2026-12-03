# SPDX-License-Identifier: GPL-3.0-only
"""strix::w8a16_stream_gemm (dense_w8 int8 copies at 1-64 rows) against an
fp64 reference on the dequantized weight, the skinny int8 kernel (<= 8 rows)
and the bf16 GEMM it replaces (vLLM's ROCm unquantized GEMM on the same
dequantized weight, so only the arithmetic differs), on Raon-1-mini's dense
shapes: group-128 and per-channel scales, K tails (K % 128 == 64), strided
activation rows (a column slice of the RDA in_proj), bias, forced split-K.

Errors are printed side by side; the stream kernel must be no worse than the
bf16 GEMM (10 % margin) and repeat bit for bit.

    bench/container/run.sh python -m pytest tests/test_w8a16_stream.py -q -s
"""

from __future__ import annotations

import pytest
import strix
import torch

pytestmark = [
    pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151"),
]


def _has_op() -> bool:
    try:
        torch.ops.strix.w8a16_stream_gemm  # noqa: B018
    except (AttributeError, RuntimeError):
        return False
    return True


needs_op = pytest.mark.skipif(not _has_op(), reason="_C.so without w8a16_stream_gemm")
MARGIN = 1.10

# Raon-1-mini dense linears (N, K): RDA merged in_proj, o_proj, shared expert
# gate_up / down (K 1,088: per channel, a 64-k tail), MLA q_a, q_b (K 576),
# kv_b, RDA f_b (K 128: one stage).
SHAPES = [
    (20688, 2560),
    (2560, 5120),
    (2176, 2560),
    (2560, 1088),
    (576, 2560),
    (7680, 576),
    (10240, 512),
    (5120, 128),
]


def _dequant(w_q: torch.Tensor, w_s: torch.Tensor, group: int) -> torch.Tensor:
    q = w_q.to(torch.float64) - 128.0
    if group:
        n, k = q.shape
        return (q.view(n, k // group, group) * w_s.double()[..., None]).view(n, k)
    return q * w_s.double()[:, None]


def _errors(out, ref):
    d = (out.double() - ref).abs()
    return float(d.max()), float(d.mean()), float(d.norm() / ref.norm().clamp_min(1e-30))


def _report(name, rows):
    print(f"\n{name}")
    print(f"  {'path':<8} {'max abs':>11} {'mean abs':>11} {'rel':>11}")
    for path, (mx, mean, rel) in rows.items():
        print(f"  {path:<8} {mx:11.4e} {mean:11.4e} {rel:11.4e}")


@needs_op
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("m", [1, 6, 9, 16, 17, 32, 40, 64])
def test_stream_against_reference(shape, m):
    from strix_vllm.dense_w8 import _quantize
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    n, k = shape
    g = torch.Generator(device="cuda").manual_seed(n + k + m)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.02).bfloat16()
    w_q, w_s, group = _quantize(w)
    wd = _dequant(w_q, w_s, group)
    x = torch.randn(m, k, device="cuda", generator=g).bfloat16()
    ref = x.double() @ wd.t()
    out = torch.ops.strix.w8a16_stream_gemm(x, w_q, w_s, None, group, -1)
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    bf16 = rocm_unquantized_gemm_impl(x, wd.bfloat16(), None)
    rows = {"stream": _errors(out, ref), "bf16": _errors(bf16, ref)}
    if m <= 8:
        sk = torch.ops.strix.w8a16_skinny_gemm(w_q, x, w_s, None, 40, group)
        rows["skinny"] = _errors(sk, ref)
    _report(f"w8a16_stream {n}x{k} group {group} M={m}", rows)
    for i in (1, 2):
        assert rows["stream"][i] <= rows["bf16"][i] * MARGIN + 1e-6
    again = torch.ops.strix.w8a16_stream_gemm(x, w_q, w_s, None, group, -1)
    assert torch.equal(out, again)


@needs_op
@pytest.mark.parametrize("m", [12, 33])
def test_stream_strided_rows_bias_split(m):
    """A column slice of a wider projection (row stride 20,688, offset 20,480:
    the RDA f_a slice), a bias, and every forced split-K count."""
    from strix_vllm.dense_w8 import _quantize

    n, k = 5120, 128
    g = torch.Generator(device="cuda").manual_seed(m)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.05).bfloat16()
    w_q, w_s, group = _quantize(w)
    wd = _dequant(w_q, w_s, group)
    wide = torch.randn(m, 20688, device="cuda", generator=g).bfloat16()
    x = wide[:, 20480 : 20480 + k]
    bias = torch.randn(n, device="cuda", generator=g).bfloat16()
    ref = x.double() @ wd.t() + bias.double()
    out = torch.ops.strix.w8a16_stream_gemm(x, w_q, w_s, bias, group, -1)
    contig = torch.ops.strix.w8a16_stream_gemm(x.contiguous(), w_q, w_s, bias, group, -1)
    assert torch.equal(out, contig)
    assert _errors(out, ref)[2] < 1e-2
    n2, k2 = 2560, 5120
    w2 = (torch.randn(n2, k2, device="cuda", generator=g) * 0.02).bfloat16()
    q2, s2, g2 = _quantize(w2)
    x2 = torch.randn(m, k2, device="cuda", generator=g).bfloat16()
    ref2 = x2.double() @ _dequant(q2, s2, g2).t()
    for split in (1, 2, 3, 4):
        o = torch.ops.strix.w8a16_stream_gemm(x2, q2, s2, None, g2, split << 1)
        assert _errors(o, ref2)[2] < 1e-2, split


@needs_op
def test_dense_w8_dispatch_rows():
    """dense_w8's row routing: skinny up to its limit, the stream kernel up to
    64 rows when dense_w8_verify is on, bf16 past that."""
    from strix_vllm import dense_w8

    w_q = torch.empty(4096, 2560, dtype=torch.uint8, device="cuda")
    old = dict(dense_w8._STREAM)
    try:
        dense_w8._STREAM.update(on=True, min=0)
        assert dense_w8.stream_ok(9, w_q, 128) and dense_w8.stream_ok(64, w_q, 128)
        assert not dense_w8.stream_ok(65, w_q, 128)
        assert not dense_w8.stream_ok(9, w_q[:, :2528], 0)  # K % 64 != 0
        dense_w8._STREAM.update(min=12)
        assert not dense_w8.stream_ok(9, w_q, 128) and dense_w8.stream_ok(12, w_q, 128)
        dense_w8._STREAM.update(on=False)
        assert not dense_w8.stream_ok(16, w_q, 128)
    finally:
        dense_w8._STREAM.clear()
        dense_w8._STREAM.update(old)
