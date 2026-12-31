# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for Cascade-3 XDNA2 NPU prefill target parsing, sizing, and K=2688 parity."""

import os
import pytest
import torch

from strix_vllm import npu as strix_npu
from strix_vllm.models.cascade import npu as cascade_npu


def test_targets_parsing_and_validation():
    assert cascade_npu.targets("") == frozenset(
        ("in_proj", "shared", "shared_down", "qkv")
    )
    assert cascade_npu.targets("in_proj,shared") == frozenset(("in_proj", "shared"))
    # shared_down implies shared.
    assert cascade_npu.targets("shared_down") == frozenset(("shared", "shared_down"))
    with pytest.raises(ValueError, match="STRIX_NPU_CASCADE"):
        cascade_npu.targets("in_proj,bogus")


def test_pick_step_rows():
    sizes = (512, 1024, 2048, 4096)
    s, prog = cascade_npu._pick_step_rows(2048, sizes, True, 1.05, 350.0, 3)
    assert 0 < s <= prog <= 2048
    assert s % strix_npu.ROW_GRANULARITY == 0
    s8, prog8 = cascade_npu._pick_step_rows(8192, sizes, True, 1.05, 350.0, 3)
    assert 0 < s8 <= prog8 == 4096
    assert s8 % strix_npu.ROW_GRANULARITY == 0
    s_no, prog_no = cascade_npu._pick_step_rows(8192, sizes, False, 1.05, 350.0, 3)
    assert s_no == 0 and prog_no == 4096


@pytest.mark.skipif(
    not torch.cuda.is_available() or strix_npu.unavailable() is not None,
    reason="requires gfx1151 GPU and accessible /dev/accel/accel0 with unlimited memlock",
)
def test_cascade_npu_k2688_and_2chunk_down_parity():
    """Verify native K=2688 single-chunk and 2-chunk shared_down on XDNA2 hardware."""
    import torch.nn.functional as F

    k, inter, n_in, rows = 2688, 3712, 10304, 512
    assert strix_npu.valid_k(k)
    torch.manual_seed(123)
    w_in = (torch.randn((n_in, k), device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
    w_dn = (torch.randn((k, inter), device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
    pad = 2 * k - inter
    w_dn0 = w_dn[:, :k].contiguous()
    w_dn1 = F.pad(w_dn[:, k:], (0, pad)).contiguous()

    rt = strix_npu.NpuRuntime.open(
        rows,
        [
            (0, strix_npu.GDN_IN, w_in),
            (1, strix_npu.GDN_IN, w_dn0),
            (2, strix_npu.GDN_IN, w_dn1),
        ],
        strix_npu.pci(),
        banks=2,
        k=k,
    )
    try:
        x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16) * 0.5
        seq = rt.kick(0, strix_npu.GDN_IN, x, bank=0, rows=rows)
        got_in = torch.empty((rows, n_in), device="cuda", dtype=torch.bfloat16)
        rt.result_into(seq, [(got_in, 0, n_in)], bank=0, accumulate=False, wait=True)
        rt.retire(seq, 0)
        want_in = x.float() @ w_in.float().t()
        cos_in = F.cosine_similarity(got_in.float().flatten(), want_in.flatten(), dim=0)
        assert cos_in > 0.999, f"K=2688 in_proj cosine={cos_in:.6f}"

        act = torch.randn((rows, inter), device="cuda", dtype=torch.bfloat16) * 0.5
        a0 = act[:, :k].contiguous()
        a1 = F.pad(act[:, k:], (0, pad)).contiguous()
        seq0 = rt.kick(1, strix_npu.GDN_IN, a0, bank=0, rows=rows)
        seq1 = rt.kick(2, strix_npu.GDN_IN, a1, bank=1, rows=rows)
        got_dn = torch.empty((rows, k), device="cuda", dtype=torch.bfloat16)
        rt.result_into(seq0, [(got_dn, 0, k)], bank=0, accumulate=False, wait=True)
        rt.result_into(seq1, [(got_dn, 0, k)], bank=1, accumulate=True, wait=True)
        rt.retire(seq0, 0)
        rt.retire(seq1, 1)
        want_dn = act.float() @ w_dn.float().t()
        cos_dn = F.cosine_similarity(got_dn.float().flatten(), want_dn.flatten(), dim=0)
        assert cos_dn > 0.999, f"2-chunk shared_down cosine={cos_dn:.6f}"
    finally:
        strix_npu.close_quietly(rt)


def test_cascade_npu_hadamard128_outlier_crushing():
    """Regression test: Cascade-3 hidden states have ~45x single-channel outliers
    that degrade unrotated per-row INT8 NPU projections; block-128 Hadamard
    rotation ((x @ H) @ (W @ H)^T) must cut relative error by >3x and achieve
    cosine > 0.999 on real XDNA2 hardware."""
    if not torch.cuda.is_available() or not hasattr(torch.ops.strix, "hadamard128"):
        pytest.skip("requires CUDA + strix.hadamard128")
    why = strix_npu.unavailable()
    if why is not None:
        pytest.skip(f"XDNA2 NPU unavailable: {why}")

    import torch.nn.functional as F

    k = 2688
    n_out = 4608
    rows = 512
    torch.manual_seed(77)
    w = (torch.randn((n_out, k), device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
    wh = torch.empty_like(w)
    torch.ops.strix.hadamard128(w, wh)

    x = (torch.randn((rows, k), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    # Inject a 50x massive activation channel (matches real Cascade-3 crest factor ~48).
    x[:, 17] = 25.0
    xh = torch.empty_like(x)
    torch.ops.strix.hadamard128(x, xh)

    rt = strix_npu.NpuRuntime.open(
        rows,
        [(0, strix_npu.GDN_IN, w), (1, strix_npu.GDN_IN, wh)],
        strix_npu.pci(),
        banks=2,
        k=k,
    )
    try:
        got_plain = torch.empty((rows, n_out), device="cuda", dtype=torch.bfloat16)
        seq0 = rt.kick(0, strix_npu.GDN_IN, x, bank=0, rows=rows)
        rt.result_into(seq0, [(got_plain, 0, n_out)], bank=0, accumulate=False, wait=True)
        rt.retire(seq0, 0)

        got_had = torch.empty((rows, n_out), device="cuda", dtype=torch.bfloat16)
        seq1 = rt.kick(1, strix_npu.GDN_IN, xh, bank=1, rows=rows)
        rt.result_into(seq1, [(got_had, 0, n_out)], bank=1, accumulate=False, wait=True)
        rt.retire(seq1, 1)

        want = x.float() @ w.float().t()
        rel_plain = (got_plain.float() - want).norm().item() / want.norm().item()
        rel_had = (got_had.float() - want).norm().item() / want.norm().item()
        cos_had = F.cosine_similarity(got_had.float().flatten(), want.flatten(), dim=0).item()

        assert rel_plain > 0.03, f"expected outlier degradation without Hadamard, got {rel_plain:.4f}"
        assert rel_had < rel_plain / 3.0, f"Hadamard-128 did not crush error: {rel_plain:.4f} -> {rel_had:.4f}"
        assert cos_had > 0.999, f"Hadamard-128 cosine={cos_had:.6f}"
    finally:
        strix_npu.close_quietly(rt)


def test_cascade_npu_rht2_outlier_and_relu2_crushing():
    """Verify fused 2-pass randomized Hadamard (rht2_bf16) beats 1-pass
    hadamard128 on real XDNA2 hardware for both 50x single-channel outliers
    and non-negative ReLU^2 shared_down activations (no DC spike)."""
    if not torch.cuda.is_available() or not hasattr(torch.ops.strix, "rht2_bf16"):
        pytest.skip("requires CUDA + strix.rht2_bf16")
    why = strix_npu.unavailable()
    if why is not None:
        pytest.skip(f"XDNA2 NPU unavailable: {why}")

    import torch.nn.functional as F

    k, n_out, rows = 2688, 2688, 512
    torch.manual_seed(91)
    w = (torch.randn((n_out, k), device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
    wh1 = torch.empty_like(w)
    wh2 = torch.empty_like(w)
    torch.ops.strix.hadamard128(w, wh1)
    torch.ops.strix.rht2_bf16(w, wh2)

    # Non-negative ReLU^2 activation with outlier (models Cascade shared_down).
    x = torch.relu(torch.randn((rows, k), device="cuda", dtype=torch.bfloat16)).square().contiguous()
    x[:, 17] += 25.0
    xh1 = torch.empty_like(x)
    xh2 = torch.empty_like(x)
    torch.ops.strix.hadamard128(x, xh1)
    torch.ops.strix.rht2_bf16(x, xh2)

    rt = strix_npu.NpuRuntime.open(
        rows,
        [(0, strix_npu.GDN_IN, wh1), (1, strix_npu.GDN_IN, wh2)],
        strix_npu.pci(),
        banks=2,
        k=k,
    )
    try:
        got1 = torch.empty((rows, n_out), device="cuda", dtype=torch.bfloat16)
        s0 = rt.kick(0, strix_npu.GDN_IN, xh1, bank=0, rows=rows)
        rt.result_into(s0, [(got1, 0, n_out)], bank=0, accumulate=False, wait=True)
        rt.retire(s0, 0)

        got2 = torch.empty((rows, n_out), device="cuda", dtype=torch.bfloat16)
        s1 = rt.kick(1, strix_npu.GDN_IN, xh2, bank=1, rows=rows)
        rt.result_into(s1, [(got2, 0, n_out)], bank=1, accumulate=False, wait=True)
        rt.retire(s1, 1)

        want = x.float() @ w.float().t()
        rel1 = (got1.float() - want).norm().item() / want.norm().item()
        rel2 = (got2.float() - want).norm().item() / want.norm().item()
        cos2 = F.cosine_similarity(got2.float().flatten(), want.flatten(), dim=0).item()
        assert rel2 < rel1, f"rht2_bf16 ({rel2:.5f}) should beat h128 ({rel1:.5f}) on ReLU^2+outlier"
        assert cos2 > 0.9995, f"rht2_bf16 cosine={cos2:.6f}"
    finally:
        strix_npu.close_quietly(rt)
