# SPDX-License-Identifier: GPL-3.0-only
"""CPU unit tests for the Sprint 08 NPU plugin dequantization audit:

- qwen3_5/npu.py: `_gateup_npu_weight` & `_dense_gpu_weight` slice W4A16
  (symmetric and AWQ row-packed / col-packed zero-points) before dequantizing;
- gemma4/npu.py, qwen3_5/npu.py, mistral5/npu.py: row-padded `w8g32`/`w8g128`
  tensors are passed directly to `npu.dequant_w8_rows` without a `.contiguous()`
  copy;
- npu.py: `extract_bf16_rows(..., "w8a8")` and `rotate_weight` route excess-128
  `uint8` weights through `npu.dequant_w8_rows` (HIP `w8a16_dequant` on CUDA);
- qwen4/npu.py: unaligned `col_slice` snaps to group boundaries instead of
  dequantizing the full matrix.
"""

from __future__ import annotations

import torch

from strix_vllm import npu
from strix_vllm.models.gemma4 import npu as g4_npu
from strix_vllm.models.mistral5 import npu as m5_npu
from strix_vllm.models.qwen3_5 import npu as q35_npu
from strix_vllm.models.qwen4 import npu as q4_npu


def _pack_exllama_w4(w_u4: torch.Tensor) -> torch.Tensor:
    """Pack [N, K] int32 values in 0..15 into RDNA/ExLlama skinny int8 [N, K//2]."""
    n, k = w_u4.shape
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32)
    packed = (w_u4.reshape(n, k // 8, 8) << shifts).sum(dim=-1, dtype=torch.int32)
    return packed.contiguous().view(torch.int8)


def test_qwen35_w4a16_sliced_sym_and_awq_cpu(monkeypatch):
    torch.manual_seed(0)
    n, k, gs = 64, 128, 32
    g = k // gs
    w_u4 = torch.randint(0, 16, (n, k), dtype=torch.int32)
    w_q = _pack_exllama_w4(w_u4)
    w_s = (torch.rand(n, g) * 0.05 + 0.01).to(torch.bfloat16)

    monkeypatch.setattr(
        q35_npu,
        "_module_npu_weight",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("must slice W4A16 before dequantizing")
        ),
    )

    # 1) Symmetric W4A16 (no zero points)
    mod_sym = torch.nn.Module()
    mod_sym.weight_packed = w_q
    mod_sym.weight_scale = w_s
    ref_sym = ((w_u4.float() - 8.0).view(n, g, gs) * w_s.float().unsqueeze(-1)).reshape(n, k).to(torch.bfloat16)
    for split in (16, 24, 48):
        assert torch.equal(q35_npu._gateup_npu_weight(mod_sym, split), ref_sym[:split])
        assert torch.equal(q35_npu._dense_gpu_weight(mod_sym, "w4a16", split, None), ref_sym[split:])

    # 2) AWQ W4A16 with row-packed zero points [N//8, G]
    zp_vals = torch.randint(0, 16, (n, g), dtype=torch.int32)
    zp_row = torch.zeros(n // 8, g, dtype=torch.int32)
    for bit in range(8):
        zp_row |= zp_vals[bit::8] << (4 * bit)
    mod_row = torch.nn.Module()
    mod_row.weight_packed = w_q
    mod_row.weight_scale = w_s
    mod_row.weight_zero_point = zp_row
    ref_row = (
        (w_u4.float().view(n, g, gs) - zp_vals.float().unsqueeze(-1))
        * w_s.float().unsqueeze(-1)
    ).reshape(n, k).to(torch.bfloat16)
    for split in (16, 24, 48):
        assert torch.equal(q35_npu._gateup_npu_weight(mod_row, split), ref_row[:split])
        assert torch.equal(q35_npu._dense_gpu_weight(mod_row, "w4a16", split, None), ref_row[split:])

    # 3) AWQ W4A16 with col-packed zero points [N, G//8] (use K=256 so G=8)
    k2 = 256
    g2 = k2 // gs
    w_u4_2 = torch.randint(0, 16, (n, k2), dtype=torch.int32)
    w_q_2 = _pack_exllama_w4(w_u4_2)
    w_s_2 = (torch.rand(n, g2) * 0.05 + 0.01).to(torch.bfloat16)
    zp_vals_2 = torch.randint(0, 16, (n, g2), dtype=torch.int32)
    zp_col = torch.zeros(n, g2 // 8, dtype=torch.int32)
    for bit in range(8):
        zp_col |= zp_vals_2[:, bit::8] << (4 * bit)
    mod_col = torch.nn.Module()
    mod_col.weight_packed = w_q_2
    mod_col.weight_scale = w_s_2
    mod_col.weight_zero_point = zp_col
    ref_col = (
        (w_u4_2.float().view(n, g2, gs) - zp_vals_2.float().unsqueeze(-1))
        * w_s_2.float().unsqueeze(-1)
    ).reshape(n, k2).to(torch.bfloat16)
    for split in (16, 24, 48):
        assert torch.equal(q35_npu._gateup_npu_weight(mod_col, split), ref_col[:split])
        assert torch.equal(q35_npu._dense_gpu_weight(mod_col, "w4a16", split, None), ref_col[split:])


def test_row_padded_w8g128_avoids_contiguous_copy(monkeypatch):
    """Row-padded pack_w8_rows views must reach npu.dequant_w8_rows without
    an intermediate .contiguous() copy across gemma4, qwen3_5, and mistral5."""
    n, k = 32, 256
    buf = torch.randint(0, 256, (n, k + 128), dtype=torch.uint8)
    w_padded = buf[:, :k]
    assert not w_padded.is_contiguous() and w_padded.stride(0) == k + 128
    s = (torch.rand(n, k // 128) * 0.05 + 0.01).to(torch.bfloat16)

    seen_strides = []
    orig_dq = npu.dequant_w8_rows

    def _spy(w_q, w_s, gs):
        seen_strides.append((w_q.stride(), w_q.data_ptr(), gs))
        return orig_dq(w_q, w_s, gs)

    monkeypatch.setattr(npu, "dequant_w8_rows", _spy)

    g4_npu._dequant_overlay_rows("w8g128", w_padded, s)
    q35_npu._dequant_overlay_rows("w8g128", w_padded, s)

    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(w_padded, requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(s, requires_grad=False)
    m5_npu._extract_bf16_slice(mod, "w8g128", 16)

    assert len(seen_strides) == 3
    for stride, ptr, gs in seen_strides:
        assert stride == (k + 128, 1), f"unexpected copy! stride={stride}"
        assert ptr == w_padded.data_ptr()
        assert gs == 128


def test_w8a8_uint8_extract_routes_to_dequant_w8_rows(monkeypatch):
    n, k = 32, 128
    u8 = torch.randint(0, 256, (n, k), dtype=torch.uint8)
    sc = (torch.rand(n) * 0.05 + 0.01).to(torch.float32)
    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(u8, requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(sc, requires_grad=False)

    called = []
    orig_dq = npu.dequant_w8_rows

    def _spy(w_q, w_s, gs):
        called.append((tuple(w_q.shape), gs))
        return orig_dq(w_q, w_s, gs)

    monkeypatch.setattr(npu, "dequant_w8_rows", _spy)
    got = npu.extract_bf16_rows(mod, "w8a8", start=8, end=24)
    ref = ((u8[8:24].float() - 128.0) * sc[8:24].unsqueeze(1)).to(torch.bfloat16)
    assert called == [((16, k), 0)]
    assert torch.equal(got, ref)


def test_qwen4_unaligned_col_slice_snaps_to_group_bounds(monkeypatch):
    n, k, g = 16, 512, 128
    u8 = torch.randint(0, 256, (n, k), dtype=torch.uint8)
    sc = (torch.rand(n, k // g) * 0.05 + 0.01).to(torch.bfloat16)
    mod = torch.nn.Module()
    mod.weight = torch.nn.Parameter(u8, requires_grad=False)
    mod.weight_scale = torch.nn.Parameter(sc, requires_grad=False)
    mod._strix_overlay_kind = "w8g128"

    called = []
    orig_dq = npu.dequant_w8_rows

    def _spy(w_q, w_s, gs):
        called.append((tuple(w_q.shape), tuple(w_s.shape), gs))
        return orig_dq(w_q, w_s, gs)

    monkeypatch.setattr(npu, "dequant_w8_rows", _spy)
    # Request columns [160:240]: lies inside single group [128:256] (only 128 cols, not 512!)
    got = q4_npu._module_bf16_weight(mod, col_slice=(160, 240))
    ref = orig_dq(u8, sc, g)[:, 160:240].contiguous()
    assert called == [((n, 128), (n, 1), 128)]
    assert torch.equal(got, ref)
