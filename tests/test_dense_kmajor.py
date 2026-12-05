# SPDX-License-Identifier: GPL-3.0-only
"""dense_w8's K-major weight layout (dense_kmajor): a weight of a listed
shape keeps its [N, K] shape and values with strides (1, N), the bf16
prefill GEMM (F.linear, as rocm_unquantized_gemm_impl ends) gives the
row-major product within bf16 rounding, and other shapes are left alone.

    bench/container/run.sh python -m pytest tests/test_dense_kmajor.py -q
"""

import pytest
import strix
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


def _layer(n, k):
    layer = torch.nn.Module()
    w = (torch.randn(n, k, device="cuda") * k**-0.5).to(torch.bfloat16)
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    return layer


@pytest.mark.parametrize("rows", [96, 777, 2048, 8192])
def test_listed_shape_is_kmajor_and_equal(rows):
    from strix_vllm import dense_w8

    n, k = next(iter(dense_w8._KMAJOR_SHAPES))
    layer = _layer(n, k)
    ref_w = layer.weight.detach().clone()
    dense_w8._kmajor(layer)
    w = layer.weight
    assert tuple(w.shape) == (n, k) and w.stride() == (1, n)
    assert torch.equal(w, ref_w)
    x = torch.randn(rows, k, device="cuda").to(torch.bfloat16)
    got = F.linear(x, w)
    assert got.is_contiguous()
    ref = x.float() @ ref_w.float().t()
    cur = F.linear(x, ref_w).float()
    scale = ref.abs().max()
    err = (got.float() - ref).abs().max() / scale
    assert err <= (cur - ref).abs().max() / scale + 4e-3, err


def test_other_shapes_untouched():
    from strix_vllm import dense_w8

    layer = _layer(1024, 2048)
    dense_w8._kmajor(layer)
    assert layer.weight.is_contiguous()
