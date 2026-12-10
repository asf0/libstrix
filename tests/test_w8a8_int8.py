# SPDX-License-Identifier: GPL-3.0-only
"""The plugin's int8 dense kernel for compressed-tensors W8A8 checkpoints.

Covers the three silent-failure surfaces: the gate (static input scales or
tensor-wise weight scales must be rejected), the in-place signed-int8 ->
excess-128 flip, and the per-channel scale squeeze, then the GEMM itself
against a torch reference that quantizes activations per 128-element group
the way strix::w8a8_wmma_gemm does.
"""

import pytest
import strix
import torch

pytestmark = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")


def build_kernel():
    from strix_vllm import int8 as strix_int8

    strix_int8.register()
    from vllm.model_executor.kernels.linear.int8.base import Int8LinearLayerConfig

    cfg = Int8LinearLayerConfig(
        is_channelwise=True,
        is_static_input_scheme=False,
        input_symmetric=True,
    )
    return strix_int8._kernel_class()(
        cfg,
        ["weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj"],
    )


def mock_layer(n: int, k: int) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8),
        requires_grad=False,
    )
    layer.weight_scale = torch.nn.Parameter(
        (torch.rand((n, 1), device="cuda") * 0.01 + 1e-4).float(),
        requires_grad=False,
    )
    return layer


def reference(x: torch.Tensor, w_i8: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Per-channel int8 weights, per-128-group symmetric int8 activations."""
    m, k = x.shape
    w = w_i8.float() * s.reshape(-1, 1)
    xg = x.float().reshape(m, k // 128, 128)
    sc = xg.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    xq = (xg / sc).round().clamp(-127, 127) * sc
    return xq.reshape(m, k) @ w.t()


def test_gate_rejects_unsupported_layouts():
    from strix_vllm import int8 as strix_int8
    from vllm.model_executor.kernels.linear.int8.base import Int8LinearLayerConfig

    cls = strix_int8._kernel_class()

    def cfg(**kw):
        base = {
            "is_channelwise": True,
            "is_static_input_scheme": False,
            "input_symmetric": True,
        }
        return Int8LinearLayerConfig(**{**base, **kw})

    assert cls.can_implement(cfg())[0]
    assert not cls.can_implement(cfg(is_static_input_scheme=True))[0]
    assert not cls.can_implement(cfg(is_channelwise=False))[0]
    assert not cls.can_implement(cfg(input_symmetric=False))[0]


@pytest.mark.parametrize("n,k", [(2048, 2048), (1024, 2048), (256, 4096)])
@pytest.mark.parametrize("m", [6, 64, 300])
def test_kernel_matches_torch(n, k, m):
    kernel = build_kernel()
    layer = mock_layer(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w_i8 = layer.weight.data.clone()
    s = layer.weight_scale.data.clone()

    kernel.process_weights_after_loading(layer)
    # The flip is in place: the storage is shared, only the dtype view changed.
    assert layer.weight.dtype == torch.uint8
    assert layer.weight_scale.shape == (n,)

    out = kernel.apply_weights(layer, x)
    ref = reference(x, w_i8, s)
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=6e-2
    )


def test_bias_is_added():
    kernel = build_kernel()
    layer = mock_layer(2048, 2048)
    x = torch.randn(64, 2048, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(2048, device="cuda", dtype=torch.bfloat16)
    kernel.process_weights_after_loading(layer)
    with_bias = kernel.apply_weights(layer, x, bias)
    without = kernel.apply_weights(layer, x, None)
    torch.testing.assert_close(with_bias, without + bias)


def reference_per_token(x: torch.Tensor, w_i8: torch.Tensor, s: torch.Tensor):
    """Per-channel int8 weights, per-token symmetric int8 activations (vLLM's
    Triton int8 kernel)."""
    w = w_i8.float() * s.reshape(-1, 1)
    sc = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    xq = (x.float() / sc).round().clamp(-127, 127) * sc
    return xq @ w.t()


# w8a8_wmma_gemm needs K % 128 == 0 and the int8 config carries no weight
# shape, so such a layer is caught at load: it keeps its signed int8 weights
# and runs on vLLM's Triton int8 kernel (the parent class).
@pytest.mark.parametrize("n,k", [(512, 2112), (256, 960)])
@pytest.mark.parametrize("m", [1, 6, 300])
def test_k_not_multiple_of_128_falls_back(n, k, m):
    kernel = build_kernel()
    layer = mock_layer(n, k)
    layer.logical_widths = [n]
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w_i8 = layer.weight.data.clone()
    s = layer.weight_scale.data.clone()

    kernel.process_weights_after_loading(layer)
    assert not kernel._strix
    # No excess-128 flip: the Triton kernel reads signed int8 ([K, N] view).
    assert layer.weight.dtype == torch.int8
    assert torch.equal(layer.weight.t(), w_i8)

    out = kernel.apply_weights(layer, x)
    assert out.shape == (m, n)
    ref = reference_per_token(x, w_i8, s)
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=6e-2
    )
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        kernel.apply_weights(layer, x, bias).float(),
        out.float() + bias.float(),
        rtol=1e-2,
        atol=1e-2,
    )


def test_k_multiple_of_128_stays_on_strix():
    kernel = build_kernel()
    layer = mock_layer(256, 2048)
    kernel.process_weights_after_loading(layer)
    assert kernel._strix and layer.weight.dtype == torch.uint8


def reference_bf16_act(x: torch.Tensor, w_i8: torch.Tensor, s: torch.Tensor):
    """Per-channel int8 weights, bf16 activations (the W8A16 decode route)."""
    return x.float() @ (w_i8.float() * s.reshape(-1, 1)).t()


# w8a8_decode (STRIX_ENABLE here; ARCH_GATED in a model): <= 8 rows on
# w8a16_skinny_gemm, 9-32 (9-64 at K <= 512) on w8a16_stream_gemm, both on the
# layer's own bytes re-laid off the 1 KiB stride, more rows on w8a8_wmma_gemm.
@pytest.mark.parametrize("n,k", [(2048, 2048), (1024, 2048), (2048, 512), (256, 4096)])
@pytest.mark.parametrize("m", [1, 4, 8, 9, 32, 33, 64, 65])
def test_decode_route_matches_bf16_activations(monkeypatch, n, k, m):
    monkeypatch.setenv("STRIX_ENABLE", "w8a8_decode")
    kernel = build_kernel()
    layer = mock_layer(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w_i8 = layer.weight.data.clone()
    s = layer.weight_scale.data.clone()
    # bf16-exact scales, as the checkpoint stores them.
    s = s.to(torch.bfloat16).float()
    layer.weight_scale.data.copy_(s)

    kernel.process_weights_after_loading(layer)
    assert kernel._decode_on
    w = layer.weight
    assert w.dtype == torch.uint8 and w.shape == (n, k)
    assert w.stride(0) == (k + 128 if k % 1024 == 0 else k)
    assert torch.equal((w.to(torch.int16) - 128).to(torch.int8), w_i8)
    assert layer._strix_w_s16.dtype == torch.bfloat16

    from strix_vllm import int8 as strix_int8

    out = kernel.apply_weights(layer, x)
    bf16_route = m <= (
        strix_int8._STREAM_MAX_ROWS_SHORT_K if k <= strix_int8._SHORT_K
        else strix_int8._STREAM_MAX_ROWS
    )
    if bf16_route:
        ref = reference_bf16_act(x, w_i8, s)
        err = (out.float() - ref).norm() / ref.norm()
        assert err < 5e-3, err
    else:
        ref = reference(x, w_i8, s)
        torch.testing.assert_close(
            out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=6e-2
        )
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    with_bias = kernel.apply_weights(layer, x, bias).float()
    want = out.float() + bias.float()
    assert (with_bias - want).norm() / want.norm() < 1e-2


def test_decode_route_off_without_gate(monkeypatch):
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    kernel = build_kernel()
    layer = mock_layer(256, 2048)
    kernel.process_weights_after_loading(layer)
    assert not kernel._decode_on
    assert layer._strix_w_s16 is None
    assert layer.weight.stride(0) == 2048


# Non-multiple-of-16 M across every BM boundary (16, 32, 64, 128) plus M=0:
# exercises act_quant_kernel's in-place pad-row zeroing on an uninitialized
# sa_pg buffer (poisoned with NaN in the caching allocator beforehand).
@pytest.mark.parametrize("m", [0, 1, 6, 7, 17, 33, 65, 129])
def test_w8a8_wmma_unaligned_m(m):
    torch.manual_seed(m)
    n, k = 256, 2048
    w_i8 = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    w_u8 = (w_i8.to(torch.int16) + 128).to(torch.uint8)
    s = (torch.rand((n,), device="cuda") * 0.01 + 1e-4).float()
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)

    # Seed the caching allocator with NaNs matching sa_pg's allocation class.
    t16 = ((m + 127) // 128) * 8 if m > 64 else (4 if m > 32 else (2 if m > 16 else 1))
    poison = torch.full((k // 128, t16, 16), float("nan"), device="cuda", dtype=torch.float32)
    del poison

    out = torch.ops.strix.w8a8_wmma_gemm(w_u8, x, s)
    assert out.shape == (m, n) and out.dtype == x.dtype
    if m == 0:
        return
    assert out.isfinite().all()
    ref = reference(x, w_i8, s)
    torch.testing.assert_close(
        out.float() / ref.abs().amax(), ref / ref.abs().amax(), rtol=0, atol=6e-2
    )
