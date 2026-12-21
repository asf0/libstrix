# SPDX-License-Identifier: GPL-3.0-only
import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


def reference(x, w_u8, scales, group_size):
    w = (w_u8.float() - 128.0).view(w_u8.size(0), -1)
    k = w.size(1)
    s = scales.float()
    if group_size:
        s = s.repeat_interleave(group_size, dim=1)[:, :k]
    else:
        s = s.reshape(-1, 1)
    return x.float() @ (w * s).t()


# 27B W8A16 shapes (qkvz 16384x5120, down 5120x17408), decode and prefill M.
@pytest.mark.parametrize("n,k", [(16384, 5120), (5120, 17408), (256, 1024)])
@pytest.mark.parametrize("m", [1, 3, 5, 64, 300])
@pytest.mark.parametrize("group_size", [0, 128])
def test_w8_paths_match_reference(n, k, m, group_size):
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w_u8 = torch.randint(0, 256, (n, k), device="cuda", dtype=torch.uint8)
    g = k // group_size if group_size else 1
    s = (torch.rand(n, g, device="cuda") * 0.01).to(torch.bfloat16)
    if group_size == 0:
        s = s.reshape(n)
    if m <= 5:
        out = torch.ops.strix.w8a16_skinny_gemm(w_u8, x, s, None, 40, group_size)
    else:
        sf = s.float().reshape(n) if group_size == 0 else s.float().t().contiguous()
        out = torch.ops.strix.w8a8_wmma_gemm(w_u8, x, sf)
    ref = reference(x, w_u8, s, group_size)
    # W8A8 quantizes activations to int8 per 128-group: looser tolerance.
    tol = 3e-2 if m <= 5 else 6e-2
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=tol
    )


# The skinny op at 6-8 rows (dense_w8 on a DFlash 2 verify step): the LDS
# path (2560) and the chunked deep-K path (5120, 17408 at 6-8 rows), and the
# N = 6 instantiation that runs at UNRL 2 to avoid a register spill.
@pytest.mark.parametrize("n,k", [(13312, 2560), (16384, 5120), (5120, 17408)])
@pytest.mark.parametrize("m", [6, 7, 8])
@pytest.mark.parametrize("group_size", [0, 128])
def test_w8_skinny_6_to_8_rows(n, k, m, group_size):
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w_u8 = torch.randint(0, 256, (n, k), device="cuda", dtype=torch.uint8)
    g = k // group_size if group_size else 1
    s = (torch.rand(n, g, device="cuda") * 0.01).to(torch.bfloat16)
    if group_size == 0:
        s = s.reshape(n)
    out = torch.ops.strix.w8a16_skinny_gemm(w_u8, x, s, None, 40, group_size)
    ref = reference(x, w_u8, s, group_size)
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=3e-2
    )


# bf16 activations past the fp16 range: the kernel stages them in LDS in their
# own dtype and dots them with v_dot2_f32_bf16, where it used to round every
# activation through fp16 (1e5 -> Inf, every logit garbage). Finite, and the
# fp32 reference on the same bf16 inputs still matches.
@pytest.mark.parametrize("n,k", [(256, 1024), (5120, 17408)])
@pytest.mark.parametrize("m", [1, 2, 5, 8])
@pytest.mark.parametrize("group_size", [0, 128])
def test_w8_skinny_bf16_past_fp16_range(n, k, m, group_size):
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16).mul_(100000.0)
    assert x.abs().amax().item() > 65504.0  # past the fp16 max
    w_u8 = torch.randint(0, 256, (n, k), device="cuda", dtype=torch.uint8)
    g = k // group_size if group_size else 1
    s = (torch.rand(n, g, device="cuda") * 0.01).to(torch.bfloat16)
    if group_size == 0:
        s = s.reshape(n)
    out = torch.ops.strix.w8a16_skinny_gemm(w_u8, x, s, None, 40, group_size)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    ref = reference(x, w_u8, s, group_size)  # fp32, exact weights
    assert torch.isfinite(ref).all()
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=3e-2
    )


def test_w8_skinny_rejects_more_than_8_rows():
    x = torch.randn(9, 256, device="cuda", dtype=torch.bfloat16)
    w_u8 = torch.randint(0, 256, (128, 256), device="cuda", dtype=torch.uint8)
    s = torch.full((128,), 0.01, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="1-8 rows"):
        torch.ops.strix.w8a16_skinny_gemm(w_u8, x, s, None, 40, 0)


# The plugin's dispatcher (strix_vllm.linear._apply_impl) on the weight
# layout process_weights_after_loading builds (rows padded when K % 1024 == 0):
# skinny op up to 5 rows, then W8A8 WMMA for per-channel / 128-element groups
# and a bf16 decode + hipBLASLt for 32-element groups (no W8 WMMA kernel takes
# them).
@pytest.mark.parametrize("n,k", [(256, 1024), (5120, 2048), (640, 1152)])
@pytest.mark.parametrize("m", [1, 5, 6, 8, 16, 2048])
@pytest.mark.parametrize("group_size", [0, 32, 128])
def test_w8a16_apply_dispatch(n, k, m, group_size):
    from strix_vllm.linear import MAX_SKINNY_BATCH_SIZE, _apply_impl, _pack_w8_rows

    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w_i32 = torch.randint(0, 256, (n, k), device="cuda", dtype=torch.int32)
    w_q = _pack_w8_rows(w_i32)
    g = k // group_size if group_size else 1
    s = (torch.rand(n, g, device="cuda") * 0.01 + 1e-4).to(torch.bfloat16)
    if group_size == 0:
        s = s.reshape(n)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    out = _apply_impl(x, w_q, s, bias, 40, group_size)
    assert out.shape == (m, n) and out.dtype == x.dtype
    ref = reference(x, w_q, s, group_size) + bias.float()
    # Only the W8A8 rows quantize activations (per 128-group).
    w8a8 = m > MAX_SKINNY_BATCH_SIZE and group_size != 32
    tol = 6e-2 if w8a8 else 3e-2
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=tol
    )


def _w8a16_kernel_class():
    """strix_vllm's StrixW8A16LinearKernel, registered once."""
    pytest.importorskip("vllm")
    import vllm.model_executor.kernels.linear as linear_kernels
    from vllm.platforms import PlatformEnum

    from strix_vllm import linear as strix_linear

    kernels = linear_kernels._POSSIBLE_KERNELS[PlatformEnum.ROCM]
    found = [c for c in kernels if c.__name__ == "StrixW8A16LinearKernel"]
    if not found:
        strix_linear.register()
        found = [c for c in kernels if c.__name__ == "StrixW8A16LinearKernel"]
    return found[0]


# The whole layer as compressed-tensors hands it over (weight_packed int32
# [N, K/4] packed along K, scales [N, K/group] or channelwise [N, 1]):
# process_weights_after_loading, then apply_weights at decode, DFlash-verify
# and prefill row counts.
@pytest.mark.parametrize("n,k", [(512, 2048), (640, 1152)])
@pytest.mark.parametrize("m", [1, 5, 6, 8, 16, 2048])
@pytest.mark.parametrize("group_size", [-1, 32, 128])
def test_w8a16_layer_matches_reference(n, k, m, group_size):
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
        MPLinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        pack_quantized_values_into_int32,
    )
    from vllm.scalar_type import scalar_types

    from strix_vllm.linear import MAX_SKINNY_BATCH_SIZE

    cls = _w8a16_kernel_class()
    c = MPLinearLayerConfig(
        full_weight_shape=(k, n),
        partition_weight_shape=(k, n),
        weight_type=scalar_types.uint8b128,
        act_type=torch.bfloat16,
        group_size=group_size,
        zero_points=False,
    )
    assert cls.can_implement(c)[0]
    kernel = cls(c, "weight_packed", "weight_scale")

    torch.manual_seed(0)
    w_i32 = torch.randint(0, 256, (n, k), device="cuda", dtype=torch.int32)
    g = 1 if group_size == -1 else k // group_size
    s = (torch.rand(n, g, device="cuda") * 0.01 + 1e-4).to(torch.bfloat16)
    layer = torch.nn.Module()
    layer.weight_packed = torch.nn.Parameter(
        pack_quantized_values_into_int32(w_i32, scalar_types.uint8b128, packed_dim=1),
        requires_grad=False,
    )
    layer.weight_packed.input_dim, layer.weight_packed.output_dim = 1, 0
    layer.weight_packed.packed_dim = 1
    layer.weight_scale = torch.nn.Parameter(s.clone(), requires_grad=False)
    layer.weight_scale.input_dim, layer.weight_scale.output_dim = 1, 0
    kernel.process_weights_after_loading(layer)

    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    out = kernel.apply_weights(layer, x)
    assert out.shape == (m, n)
    gs = 0 if group_size == -1 else group_size
    ref = reference(x, w_i32.to(torch.uint8), s.reshape(n) if gs == 0 else s, gs)
    w8a8 = m > MAX_SKINNY_BATCH_SIZE and group_size != 32
    tol = 6e-2 if w8a8 else 3e-2
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=tol
    )


# W4A8 WMMA op on vLLM's skinny int4 layout (RDNAHybridW4A16: ExLlama-shuffled
# int32 words viewed as int8 [N, K/2], rows padded on gfx1151), uint4b8 g128.
@pytest.mark.parametrize("n,k", [(16384, 5120), (5120, 17408), (256, 1024)])
@pytest.mark.parametrize("m", [6, 64, 300])
@pytest.mark.parametrize("group_size", [0, 128, 32])
def test_w4a8_matches_reference(n, k, m, group_size):
    from strix_vllm.linear import pack_skinny_int4

    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w_u4 = torch.randint(0, 16, (n, k), device="cuda", dtype=torch.int32)
    g = k // group_size if group_size else 1
    s = (torch.rand(n, g, device="cuda") * 0.05 + 0.01).to(torch.bfloat16)
    w_packed = pack_skinny_int4(w_u4)
    w = (w_u4.float() - 8.0) * (
        s.float().repeat_interleave(group_size, 1) if group_size else s.float()
    )
    ref = x.float() @ w.t()
    sf = s.float().reshape(n) if group_size == 0 else s.float().t().contiguous()
    out = torch.ops.strix.w4a8_wmma_gemm(w_packed, x, sf)
    # Activations are quantized to int8 per 128-group inside the op.
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=6e-2
    )


# W4A16 bf16-dequant WMMA GEMM on the same packed layout; bf16 activations.
@pytest.mark.parametrize("n,k", [(16384, 5120), (5376, 21504), (256, 1024)])
@pytest.mark.parametrize("m", [6, 64, 300])
@pytest.mark.parametrize("group_size", [32, 128])
def test_w4a16_matches_reference(n, k, m, group_size):
    from strix_vllm.linear import pack_skinny_int4

    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w_u4 = torch.randint(0, 16, (n, k), device="cuda", dtype=torch.int32)
    s = (torch.rand(n, k // group_size, device="cuda") * 0.05 + 0.01).to(torch.bfloat16)
    w = (w_u4.float() - 8.0) * s.float().repeat_interleave(group_size, 1)
    ref = x.float() @ w.t()
    out = torch.ops.strix.w4a16_wmma_gemm(
        x, pack_skinny_int4(w_u4), s, None, group_size
    )
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=1e-2
    )


# Whole-matrix W4A16 decode (prefill M runs hipBLASLt on it): the exact bf16
# rounding of (u4 - 8) * scale, on the same packed layout as the GEMM.
@pytest.mark.parametrize("n,k", [(256, 1024), (5376, 2048)])
@pytest.mark.parametrize("group_size", [32, 128])
def test_w4a16_dequant_matches_reference(n, k, group_size):
    from strix_vllm.linear import pack_skinny_int4

    torch.manual_seed(0)
    w_u4 = torch.randint(0, 16, (n, k), device="cuda", dtype=torch.int32)
    s = (torch.rand(n, k // group_size, device="cuda") * 0.05 + 0.01).to(torch.bfloat16)
    ref = ((w_u4.float() - 8.0) * s.float().repeat_interleave(group_size, 1)).to(
        torch.bfloat16
    )
    out = torch.ops.strix.w4a16_dequant(pack_skinny_int4(w_u4), s, group_size)
    assert torch.equal(out, ref)


# A linear whose input is a column slice of a wider projection (Raon-1-mini's
# RDA f_b_proj(f_a): f_a is 128 of the merged in_proj's ~20.7k columns, so its
# rows are strided): dense_w8's op and the W8A16 dispatcher take it at decode
# row counts and give the same bits as on a packed copy.
@pytest.mark.parametrize("m", [1, 3, 8])
@pytest.mark.parametrize("group_size", [0, 128])
def test_w8_skinny_takes_strided_rows(m, group_size):
    from strix_vllm import dense_w8
    from strix_vllm.linear import _apply_impl, _pack_w8_rows

    torch.manual_seed(0)
    n, k, width = 5120, 128, 20704
    projected = torch.randn(m, width, device="cuda", dtype=torch.bfloat16)
    x = projected[:, 15360 + 5120 : 15360 + 5120 + k]
    # One row of a column slice counts as contiguous in torch.
    assert m == 1 or not x.is_contiguous()
    w = (torch.randn(n, k, device="cuda") * 0.05).to(torch.bfloat16)
    w_q, w_s, group = dense_w8._quantize(w)
    packed = dense_w8._impl(x.contiguous(), w, w_q, w_s, None, 40, group)
    strided = dense_w8._impl(x, w, w_q, w_s, None, 40, group)
    assert torch.equal(strided, packed)
    ref = x.float() @ w.float().t()
    torch.testing.assert_close(
        strided.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=3e-2
    )

    w_i32 = torch.randint(0, 256, (n, k), device="cuda", dtype=torch.int32)
    q = _pack_w8_rows(w_i32)
    g = k // group_size if group_size else 1
    s = (torch.rand(n, g, device="cuda") * 0.01 + 1e-4).to(torch.bfloat16)
    if group_size == 0:
        s = s.reshape(n)
    assert torch.equal(
        _apply_impl(x, q, s, None, 40, group_size),
        _apply_impl(x.contiguous(), q, s, None, 40, group_size),
    )
