# SPDX-License-Identifier: GPL-3.0-only
"""Tests for per-projection mixed MoE: w13 in W4A16-G32-H128-LUT16, w2 in W8A8-H128."""

from types import SimpleNamespace

import pytest
import strix
import torch
from test_moe_decode import act_mul_strix, gemm_ref, gen, randn, routes
from test_moe_w8a8_decode import gemm_ref as w8a8_gemm_ref, quant_rows as w8a8_quant_rows
from test_w4_lut16 import had_ref, w4_lut16_experts

# The guards below are CPU-only; the numeric tests need the kernels on gfx1151.
needs_gfx1151 = pytest.mark.skipif(not strix.is_supported_device(), reason="needs gfx1151")

Q4_TEST = {"e": 8, "top_k": 2, "h": 2048, "i": 512, "group": 32}


def _mixed_ref(x, d1, w2, s2, ids, tw, top_k, e):
    """Reference for x -> H128 -> w13 (LUT16) -> silu*up -> H128 -> w2 (W8A8) -> sum."""
    gu = gemm_ref(had_ref(x), d1, e, ids, top_k)
    c2 = act_mul_strix(gu, "silu", torch.bfloat16)
    q2, sq2 = w8a8_quant_rows(had_ref(c2))
    c3 = w8a8_gemm_ref(q2, sq2, w2, s2.reshape(e, -1), ids, 1, tw).to(torch.bfloat16)
    return c3.view(x.size(0), top_k, x.size(1)).float().sum(dim=1).to(torch.bfloat16)


def _make_method_and_layer(e, h, i, group, seed=0):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    import strix_vllm.moe_mixed as mm

    orig_flags = mm.strix_expert_flags
    orig_gate = mm.model_gate
    mm.strix_expert_flags = lambda: (True, True)
    mm.model_gate = lambda op: op == "moe_w4a16_decode"
    try:
        cls = mm._make_mixed_w4w8_moe_method_cls()
        w13_q = SimpleNamespace(group_size=group, strategy="group", num_bits=4, symmetric=True, type="int")
        w2_q = SimpleNamespace(group_size=None, strategy="channel", num_bits=8, symmetric=True, type="int")
        w2_in = SimpleNamespace(strategy="token", num_bits=8, symmetric=True, dynamic=True, type="int")
        par = FusedMoEParallelConfig.make_no_parallel()
        moe_cfg = FusedMoEConfig(
            num_experts=e,
            experts_per_token=Q4_TEST["top_k"],
            hidden_dim=h,
            intermediate_size=i,
            num_local_experts=e,
            num_logical_experts=e,
            activation=MoEActivation.SILU,
            device="cuda",
            routing_method=RoutingMethodType.Default,
            moe_parallel_config=par,
            in_dtype=torch.bfloat16,
        )
        method = cls(w13_q, w2_q, w2_in, moe_cfg)
    finally:
        mm.strix_expert_flags = orig_flags
        mm.model_gate = orig_gate

    layer = torch.nn.Module()
    layer.activation = MoEActivation.SILU
    layer.expert_map = None
    layer.apply_router_weight_on_input = False
    method.create_weights(layer, e, h, i, torch.bfloat16)

    layer.to("cuda")
    w1_u8, s1, d1 = w4_lut16_experts(e, 2 * i, h, group, seed=seed + 1)
    g = gen(seed + 2)
    w2 = torch.randint(-127, 128, (e, h, i), device="cuda", generator=g, dtype=torch.int8)
    s2 = (torch.rand((e, h, 1), device="cuda", generator=g) * 2e-3 + 1e-4).to(torch.float32)

    with torch.no_grad():
        layer.w13_weight_packed.copy_(w1_u8.view(torch.int32))
        layer.w13_weight_scale.copy_(s1)
        layer.w2_weight.copy_(w2)
        layer.w2_weight_scale.copy_(s2)

    mm.strix_expert_flags = lambda: (True, True)
    try:
        method.process_weights_after_loading(layer)
    finally:
        mm.strix_expert_flags = orig_flags

    return method, layer, d1, w2, s2


@needs_gfx1151
@pytest.mark.parametrize("tokens", [1, 8, 16, 24, 130])
def test_mixed_w4w8_apply_matches_reference(tokens):
    e, top_k, h, i, group = Q4_TEST["e"], Q4_TEST["top_k"], Q4_TEST["h"], Q4_TEST["i"], Q4_TEST["group"]
    method, layer, d1, w2, s2 = _make_method_and_layer(e, h, i, group, seed=10 + tokens)
    ids = routes(tokens, e, top_k, seed=100 + tokens)
    tw = torch.rand((tokens, top_k), device="cuda", generator=gen(200 + tokens))
    x = randn((tokens, h), seed=300 + tokens, scale=2.0)

    out = method.apply(layer, x, tw, ids, None, None)
    assert out.shape == (tokens, h) and out.dtype == torch.bfloat16
    assert not out.isnan().any()

    ref = _mixed_ref(x, d1, w2, s2, ids, tw, top_k, e)
    if tokens <= 128:
        torch.testing.assert_close(out.float(), ref.float(), rtol=3e-2, atol=5e-2)
    else:
        # moe_gemm_w4a16_lut16 stages dequantized weights in bf16 before WMMA,
        # which can cross occasional per-row int8 quantization .5 boundaries in w2.
        d1_bf16 = lambda ex: d1(ex).to(torch.bfloat16).double()
        ref_bf16 = _mixed_ref(x, d1_bf16, w2, s2, ids, tw, top_k, e)
        diff = (out.float() - ref_bf16.float()).abs()
        assert (diff <= 0.1).float().mean().item() > 0.99, f"max diff={diff.max():.4f}"
        assert diff.max().item() < 0.25


def test_maybe_mixed_w4w8_detection():
    import strix_vllm.moe_mixed as mm

    w4_scheme = {
        "format": "pack-quantized",
        "weights": SimpleNamespace(group_size=32, strategy="group", num_bits=4, symmetric=True, type="int"),
        "input_activations": None,
    }
    w8_scheme = {
        "format": "int-quantized",
        "weights": SimpleNamespace(group_size=None, strategy="channel", num_bits=8, symmetric=True, type="int"),
        "input_activations": SimpleNamespace(strategy="token", num_bits=8, symmetric=True, dynamic=True, type="int"),
    }
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    moe_cfg = FusedMoEConfig(
        num_experts=8,
        experts_per_token=2,
        hidden_dim=2048,
        intermediate_size=512,
        num_local_experts=8,
        num_logical_experts=8,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
    )
    layer = SimpleNamespace(
        ckpt_gate_proj_name="gate_proj",
        ckpt_up_proj_name="up_proj",
        ckpt_down_proj_name="down_proj",
        moe_config=moe_cfg,
    )

    class FakeQC:
        def __init__(self, schemes):
            self.schemes = schemes

        def _add_fused_moe_to_target_scheme_map(self):
            pass

        def get_scheme_dict(self, _layer, name):
            return self.schemes.get(name.rsplit(".", 1)[-1])

    m_mixed = mm.maybe_mixed_w4w8_moe_method(
        FakeQC({"gate_proj": w4_scheme, "up_proj": w4_scheme, "down_proj": w8_scheme}),
        layer,
        "model.layers.0.mlp.experts",
    )
    assert m_mixed is not None and m_mixed.__class__.__name__ == "StrixMixedW4W8MoEMethod"

    assert mm.maybe_mixed_w4w8_moe_method(
        FakeQC({"gate_proj": w4_scheme, "up_proj": w4_scheme, "down_proj": w4_scheme}),
        layer,
        "model.layers.0.mlp.experts",
    ) is None
    assert mm.maybe_mixed_w4w8_moe_method(
        FakeQC({"gate_proj": w8_scheme, "up_proj": w8_scheme, "down_proj": w8_scheme}),
        layer,
        "model.layers.0.mlp.experts",
    ) is None


def _cpu_method():
    """The method class, instantiated without weights: the guards it raises
    from run before anything is read off the layer or the device."""
    import strix_vllm.moe_mixed as mm
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    orig_flags = mm.strix_expert_flags
    orig_gate = mm.model_gate
    mm.strix_expert_flags = lambda: (False, False)
    mm.model_gate = lambda op: False
    try:
        cls = mm._make_mixed_w4w8_moe_method_cls()
        w13_q = SimpleNamespace(group_size=32, strategy="group", num_bits=4, symmetric=True, type="int")
        w2_q = SimpleNamespace(group_size=None, strategy="channel", num_bits=8, symmetric=True, type="int")
        w2_in = SimpleNamespace(strategy="token", num_bits=8, symmetric=True, dynamic=True, type="int")
        moe_cfg = FusedMoEConfig(
            num_experts=8,
            experts_per_token=2,
            hidden_dim=256,
            intermediate_size=64,
            num_local_experts=8,
            num_logical_experts=8,
            activation=MoEActivation.SILU,
            device="cpu",
            routing_method=RoutingMethodType.Default,
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            in_dtype=torch.bfloat16,
        )
        method = cls(w13_q, w2_q, w2_in, moe_cfg)
    finally:
        mm.strix_expert_flags = orig_flags
        mm.model_gate = orig_gate
    layer = torch.nn.Module()
    layer.activation = MoEActivation.SILU
    layer.expert_map = None
    return method, layer


def test_mixed_w4w8_refuses_apply_router_weight_on_input():
    """The mixed path weights its slots itself: routing weights folded into the
    activations beforehand would be applied twice."""
    method, layer = _cpu_method()
    layer.apply_router_weight_on_input = True
    x = torch.zeros(2, 256, dtype=torch.bfloat16)
    ids = torch.zeros(2, 2, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="apply_router_weight_on_input"):
        method.apply(layer, x, torch.zeros(2, 2), ids, None, None)


def test_mixed_w4w8_refuses_shared_experts():
    method, layer = _cpu_method()
    layer.apply_router_weight_on_input = False
    x = torch.zeros(2, 256, dtype=torch.bfloat16)
    ids = torch.zeros(2, 2, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="shared_experts"):
        method.apply(layer, x, torch.zeros(2, 2), ids, SimpleNamespace(), None)


@needs_gfx1151
@pytest.mark.parametrize("tokens", [1, 24])
def test_mixed_w4w8_cudagraph(tokens):
    e, top_k, h, i, group = Q4_TEST["e"], Q4_TEST["top_k"], Q4_TEST["h"], Q4_TEST["i"], Q4_TEST["group"]
    method, layer, d1, w2, s2 = _make_method_and_layer(e, h, i, group, seed=500 + tokens)
    ids = routes(tokens, e, top_k, seed=600 + tokens)
    tw = torch.rand((tokens, top_k), device="cuda", generator=gen(700 + tokens))
    x = randn((tokens, h), seed=800 + tokens, scale=2.0)

    # Warm up before capture
    expected = method.apply(layer, x, tw, ids, None, None)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    x_buf = x.clone()
    with torch.cuda.graph(g):
        y_buf = method.apply(layer, x_buf, tw, ids, None, None)

    x2 = randn((tokens, h), seed=900 + tokens, scale=2.0)
    x_buf.copy_(x2)
    g.replay()
    torch.cuda.synchronize()

    ref2 = _mixed_ref(x2, d1, w2, s2, ids, tw, top_k, e)
    torch.testing.assert_close(y_buf.float(), ref2.float(), rtol=3e-2, atol=5e-2)
    assert not expected.isnan().any()
