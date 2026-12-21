# SPDX-License-Identifier: GPL-3.0-only
"""Which QSA shapes the qwen4_exp hook hands to the strix kernels. CPU only:
the decode, rows and union kernels take GQA 12 (Qwen3.8-Flash-Next, 24 query
heads) and GQA 8 (Qwen4-35B-A3B, 16 query heads) over head_dim 256."""

import pytest
import torch
from strix_vllm.models.qwen4 import exp as qwen4_exp


def _shapes(hq, hkv=2, rows=5, dtype=torch.float8_e4m3fn, d=256):
    q = torch.empty(rows, hq, d, dtype=torch.bfloat16)
    k = torch.empty(64, 256, hkv, d, dtype=dtype)
    v = torch.empty_like(k)
    idx = torch.empty(rows, 2051, dtype=torch.int32)
    bt = torch.empty(1, 64, dtype=torch.int32)
    return q, k, v, idx, bt


@pytest.mark.parametrize(
    "hq,hkv,ok",
    [(24, 2, True), (16, 2, True), (12, 1, True), (8, 1, True), (32, 2, False), (20, 2, False)],
)
def test_groups(hq, hkv, ok):
    assert qwen4_exp._rows_shape_ok(*_shapes(hq, hkv)) is ok


def test_head_dim_256_only():
    assert not qwen4_exp._rows_shape_ok(*_shapes(16, d=128))
