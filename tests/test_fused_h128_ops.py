# SPDX-License-Identifier: GPL-3.0-only
"""GPU parity and CUDA-graph tests for fused hadamard128=True variants of
gemma_rmsnorm_bf16, flint_silu_and_mul_bf16, and fused_sigmoid_gate_mul_bf16."""

from __future__ import annotations

import pytest
import strix  # noqa: F401
import torch

DEV = "cuda"


def _need_cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA/ROCm")


@pytest.mark.parametrize("rows,n", [(1, 2048), (17, 4096), (128, 6656), (64, 8192)])
@pytest.mark.parametrize("with_res", [False, True])
def test_gemma_rmsnorm_fused_h128_parity(rows, n, with_res):
    _need_cuda()
    g = torch.Generator(device=DEV).manual_seed(100 + n + int(with_res))
    x = torch.randn((rows, n), dtype=torch.bfloat16, device=DEV, generator=g)
    w = torch.randn((n,), dtype=torch.bfloat16, device=DEV, generator=g) * 0.1
    res = torch.randn((rows, n), dtype=torch.bfloat16, device=DEV, generator=g) if with_res else None

    o_un = torch.empty_like(x)
    r_un = torch.empty_like(x) if with_res else None
    torch.ops.strix.gemma_rmsnorm_bf16(o_un, x, w, 1e-6, res, r_un, False)
    o_ref = torch.empty_like(x)
    torch.ops.strix.hadamard128(o_un, o_ref)

    o_fu = torch.empty_like(x)
    r_fu = torch.empty_like(x) if with_res else None
    torch.ops.strix.gemma_rmsnorm_bf16(o_fu, x, w, 1e-6, res, r_fu, True)

    if with_res:
        assert torch.equal(r_fu, r_un)
    cos = torch.nn.functional.cosine_similarity(
        o_fu.float().flatten(), o_ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.99999
    torch.testing.assert_close(o_fu.float(), o_ref.float(), atol=5e-2, rtol=2e-2)


@pytest.mark.parametrize("rows,d", [(1, 256), (19, 4096), (128, 19968)])
def test_flint_silu_and_mul_fused_h128_parity(rows, d):
    _need_cuda()
    g = torch.Generator(device=DEV).manual_seed(200 + d)
    x = torch.randn((rows, 2 * d), dtype=torch.bfloat16, device=DEV, generator=g)

    o_un = torch.empty((rows, d), dtype=torch.bfloat16, device=DEV)
    torch.ops.strix.flint_silu_and_mul_bf16(o_un, x, False)
    o_ref = torch.empty_like(o_un)
    torch.ops.strix.hadamard128(o_un, o_ref)

    o_fu = torch.empty_like(o_un)
    torch.ops.strix.flint_silu_and_mul_bf16(o_fu, x, True)

    cos = torch.nn.functional.cosine_similarity(
        o_fu.float().flatten(), o_ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.99999
    torch.testing.assert_close(o_fu.float(), o_ref.float(), atol=5e-2, rtol=2e-2)


@pytest.mark.parametrize("rows,d", [(1, 128), (13, 2048), (128, 4096)])
def test_fused_sigmoid_gate_mul_fused_h128_parity(rows, d):
    _need_cuda()
    g = torch.Generator(device=DEV).manual_seed(300 + d)
    x = torch.randn((rows, d), dtype=torch.bfloat16, device=DEV, generator=g)
    gate = torch.randn((rows, d), dtype=torch.bfloat16, device=DEV, generator=g)

    o_un = torch.empty_like(x)
    torch.ops.strix.fused_sigmoid_gate_mul_bf16(o_un, x, gate, False)
    o_ref = torch.empty_like(x)
    torch.ops.strix.hadamard128(o_un, o_ref)

    o_fu = torch.empty_like(x)
    torch.ops.strix.fused_sigmoid_gate_mul_bf16(o_fu, x, gate, True)

    cos = torch.nn.functional.cosine_similarity(
        o_fu.float().flatten(), o_ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.99999
    torch.testing.assert_close(o_fu.float(), o_ref.float(), atol=5e-2, rtol=2e-2)


@pytest.mark.parametrize("rows,n", [(1, 256), (17, 2560), (64, 5376), (32, 8192)])
@pytest.mark.parametrize("with_res", [False, True])
def test_flint_rms_norm_fused_h128_parity(rows, n, with_res):
    _need_cuda()
    g = torch.Generator(device=DEV).manual_seed(400 + n + int(with_res))
    x = torch.randn((rows, n), dtype=torch.bfloat16, device=DEV, generator=g)
    w = torch.randn((n,), dtype=torch.bfloat16, device=DEV, generator=g) * 0.1 + 1.0
    res_un = (
        torch.randn((rows, n), dtype=torch.bfloat16, device=DEV, generator=g)
        if with_res
        else None
    )
    res_fu = res_un.clone() if res_un is not None else None

    o_un = torch.empty_like(x)
    torch.ops.strix.flint_rms_norm_bf16(o_un, x, w, res_un, 1e-6, False)
    o_ref = torch.empty_like(x)
    torch.ops.strix.hadamard128(o_un, o_ref)

    # Also exercise in-place out==x aliasing on the residual path (Gemma-4 pattern).
    o_fu = x.clone() if with_res else torch.empty_like(x)
    x_fu = o_fu if with_res else x
    torch.ops.strix.flint_rms_norm_bf16(o_fu, x_fu, w, res_fu, 1e-6, True)

    if with_res:
        assert torch.equal(res_fu, res_un)
    cos = torch.nn.functional.cosine_similarity(
        o_fu.float().flatten(), o_ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.99999
    torch.testing.assert_close(o_fu.float(), o_ref.float(), atol=5e-2, rtol=2e-2)


@pytest.mark.parametrize("rows,d", [(1, 256), (19, 4096), (64, 21504)])
def test_gelu_tanh_and_mul_fused_h128_parity(rows, d):
    _need_cuda()
    g = torch.Generator(device=DEV).manual_seed(500 + d)
    x = torch.randn((rows, 2 * d), dtype=torch.bfloat16, device=DEV, generator=g) * 2.0

    # Plain parity vs PyTorch gelu_pytorch_tanh * up.
    o_un = torch.empty((rows, d), dtype=torch.bfloat16, device=DEV)
    torch.ops.strix.gelu_tanh_and_mul_bf16(o_un, x, False)
    g_part, u_part = x[:, :d].float(), x[:, d:].float()
    ref_plain = (
        torch.nn.functional.gelu(g_part, approximate="tanh") * u_part
    ).to(torch.bfloat16)
    torch.testing.assert_close(o_un.float(), ref_plain.float(), atol=2e-2, rtol=1e-2)

    o_ref = torch.empty_like(o_un)
    torch.ops.strix.hadamard128(o_un, o_ref)

    o_fu = torch.empty_like(o_un)
    torch.ops.strix.gelu_tanh_and_mul_bf16(o_fu, x, True)

    cos = torch.nn.functional.cosine_similarity(
        o_fu.float().flatten(), o_ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.99999
    torch.testing.assert_close(o_fu.float(), o_ref.float(), atol=6e-2, rtol=2e-2)


def test_fused_h128_cuda_graph_capture_and_replay():
    _need_cuda()
    x_norm = torch.randn((32, 6656), dtype=torch.bfloat16, device=DEV)
    res_in = torch.randn((32, 6656), dtype=torch.bfloat16, device=DEV)
    w_norm = torch.randn((6656,), dtype=torch.bfloat16, device=DEV) * 0.1
    o_norm = torch.empty_like(x_norm)
    r_out = torch.empty_like(x_norm)

    x_gu = torch.randn((32, 2048), dtype=torch.bfloat16, device=DEV)
    o_silu = torch.empty((32, 1024), dtype=torch.bfloat16, device=DEV)

    x_sig = torch.randn((32, 4096), dtype=torch.bfloat16, device=DEV)
    g_sig = torch.randn((32, 4096), dtype=torch.bfloat16, device=DEV)
    o_sig = torch.empty_like(x_sig)

    x_fl = torch.randn((32, 5376), dtype=torch.bfloat16, device=DEV)
    r_fl = torch.randn((32, 5376), dtype=torch.bfloat16, device=DEV)
    w_fl = torch.randn((5376,), dtype=torch.bfloat16, device=DEV) * 0.1 + 1.0
    o_fl = torch.empty_like(x_fl)
    o_gelu = torch.empty((32, 1024), dtype=torch.bfloat16, device=DEV)

    # Warm-up
    torch.ops.strix.gemma_rmsnorm_bf16(o_norm, x_norm, w_norm, 1e-6, res_in, r_out, True)
    torch.ops.strix.flint_silu_and_mul_bf16(o_silu, x_gu, True)
    torch.ops.strix.fused_sigmoid_gate_mul_bf16(o_sig, x_sig, g_sig, True)
    r_fl_warm = r_fl.clone()
    torch.ops.strix.flint_rms_norm_bf16(o_fl, x_fl, w_fl, r_fl_warm, 1e-6, True)
    torch.ops.strix.gelu_tanh_and_mul_bf16(o_gelu, x_gu, True)
    torch.cuda.synchronize()

    ref_norm, ref_silu, ref_sig = o_norm.clone(), o_silu.clone(), o_sig.clone()
    ref_fl, ref_gelu = o_fl.clone(), o_gelu.clone()
    o_norm.zero_(); o_silu.zero_(); o_sig.zero_(); o_fl.zero_(); o_gelu.zero_()

    r_fl_cg = r_fl.clone()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        torch.ops.strix.gemma_rmsnorm_bf16(o_norm, x_norm, w_norm, 1e-6, res_in, r_out, True)
        torch.ops.strix.flint_silu_and_mul_bf16(o_silu, x_gu, True)
        torch.ops.strix.fused_sigmoid_gate_mul_bf16(o_sig, x_sig, g_sig, True)
        torch.ops.strix.flint_rms_norm_bf16(o_fl, x_fl, w_fl, r_fl_cg, 1e-6, True)
        torch.ops.strix.gelu_tanh_and_mul_bf16(o_gelu, x_gu, True)
    r_fl_cg.copy_(r_fl)
    cg.replay()
    torch.cuda.synchronize()

    assert torch.equal(o_norm, ref_norm)
    assert torch.equal(o_silu, ref_silu)
    assert torch.equal(o_sig, ref_sig)
    assert torch.equal(o_fl, ref_fl)
    assert torch.equal(r_fl_cg, r_fl_warm)
    assert torch.equal(o_gelu, ref_gelu)


def test_fused_h128_rejects_non_multiple_of_128():
    _need_cuda()
    x = torch.zeros((4, 1032), dtype=torch.bfloat16, device=DEV)
    w = torch.zeros((1032,), dtype=torch.bfloat16, device=DEV)
    o = torch.empty_like(x)
    with pytest.raises(RuntimeError, match="hadamard128"):
        torch.ops.strix.gemma_rmsnorm_bf16(o, x, w, 1e-6, None, None, True)
    with pytest.raises(RuntimeError, match="hadamard128"):
        torch.ops.strix.flint_rms_norm_bf16(o, x, w, None, 1e-6, True)
    with pytest.raises(RuntimeError, match="hadamard128"):
        torch.ops.strix.flint_silu_and_mul_bf16(
            torch.empty((4, 136), dtype=torch.bfloat16, device=DEV),
            torch.zeros((4, 272), dtype=torch.bfloat16, device=DEV),
            True,
        )
    with pytest.raises(RuntimeError, match="hadamard128"):
        torch.ops.strix.gelu_tanh_and_mul_bf16(
            torch.empty((4, 136), dtype=torch.bfloat16, device=DEV),
            torch.zeros((4, 272), dtype=torch.bfloat16, device=DEV),
            True,
        )
    with pytest.raises(RuntimeError, match="hadamard128"):
        torch.ops.strix.fused_sigmoid_gate_mul_bf16(o, x, x, True)
