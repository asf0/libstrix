# SPDX-License-Identifier: GPL-3.0-only
"""raon_moe_w8_decode and mixed W4-g32 + W8-g64 CT MoE dispatch for Raon-1-mini.

Checks:
- strix::raon_moe_w8_decode w13 (group_size 32 / 64 / 128) and w2
  (group_size 32 / 64) against exact fp32 dequantized reference across token
  counts and tb widths;
- ids -1 / >= E produce zero rows;
- batch and tb bit-invariance;
- CUDA-graph capture and replay;
- plugin gates (w4_experts_ok vs w8_ct_experts_ok) cleanly separate W4-g32,
  W8-g64/32, and MXFP8 experts;
- end-to-end mixed W4-g32 (layer 1) + W8-g64 (layer 4) Raon1MiniMoE layers
  match between stock forward_routed (STRIX_DISABLE=all) and libstrix
  moe_forward at both decode (T=1, 4) and prefill (T=128).
"""

from types import SimpleNamespace

import pytest
import strix  # noqa: F401
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

E, I, H = 4, 1088, 2560
GATE_CAP, UP_CAP = 4.0, 25.0


def _pack8(q: torch.Tensor) -> torch.Tensor:
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

    return pack_to_int32(q, 8)


def _pack4(q: torch.Tensor) -> torch.Tensor:
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

    return pack_to_int32(q, 4)


def _rand_q8(shape, dev):
    return torch.randint(-128, 128, shape, device=dev, dtype=torch.int8)


def _rand_scale(shape, dev):
    return (torch.rand(shape, device=dev, dtype=torch.float32) * 0.01 + 0.002).to(
        torch.bfloat16
    )


def _w_fp32(q, s, group_size: int):
    return q.float() * s.float().repeat_interleave(group_size, -1)


def _situ(g, u):
    gb = g.to(torch.bfloat16).float()
    ub = u.to(torch.bfloat16).float()
    y = (GATE_CAP * torch.tanh(gb / GATE_CAP) * torch.sigmoid(gb)) * (
        UP_CAP * torch.tanh(ub / UP_CAP)
    )
    return y.to(torch.bfloat16)


def _run_w13(q13, s13, act, ids, topk, tb):
    w = _pack8(q13)
    out = torch.empty((ids.numel(), I), dtype=torch.bfloat16, device=act.device)
    torch.ops.strix.raon_moe_w8_decode(
        out, act, w, s13, ids, topk, GATE_CAP, UP_CAP, tb
    )
    return out


def _run_w2(q2, s2, act, ids, tb):
    w = _pack8(q2)
    out = torch.empty((ids.numel(), H), dtype=torch.bfloat16, device=act.device)
    torch.ops.strix.raon_moe_w8_decode(out, act, w, s2, ids, 1, 0.0, 0.0, tb)
    return out


@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("tokens", [1, 3, 8])
@pytest.mark.parametrize("tb", [1, 2, 4])
def test_w13_situ_matches_reference(group_size, tokens, tb):
    dev = "cuda"
    topk = 6
    torch.manual_seed(10 + group_size)
    q13 = _rand_q8((E, 2 * I, H), dev)
    s13 = _rand_scale((E, 2 * I, H // group_size), dev)
    act = torch.randn(tokens, H, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (tokens * topk,), device=dev, dtype=torch.int32)
    ids[: topk * min(tokens, 2)] = 1
    out = _run_w13(q13, s13, act, ids, topk, tb)
    w = _w_fp32(q13, s13, group_size)
    for slot in range(ids.numel()):
        e = int(ids[slot])
        g = act[slot // topk].float() @ w[e, 0::2].t()
        u = act[slot // topk].float() @ w[e, 1::2].t()
        ref = _situ(g, u)
        torch.testing.assert_close(
            out[slot].float(),
            ref.float(),
            rtol=2e-2,
            atol=2e-2,
            msg=lambda m: f"g={group_size} slot {slot} expert {e}: {m}",
        )


@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("tokens", [1, 3, 8])
@pytest.mark.parametrize("tb", [1, 2, 4])
def test_w2_matches_reference(group_size, tokens, tb):
    dev = "cuda"
    torch.manual_seed(20 + group_size)
    q2 = _rand_q8((E, H, I), dev)
    s2 = _rand_scale((E, H, I // group_size), dev)
    slots = tokens * 6
    act = torch.randn(slots, I, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (slots,), device=dev, dtype=torch.int32)
    ids[: 2 * min(slots, 6)] = 2
    out = _run_w2(q2, s2, act, ids, tb)
    w = _w_fp32(q2, s2, group_size)
    for slot in range(slots):
        e = int(ids[slot])
        ref = (act[slot].float() @ w[e].t()).to(torch.bfloat16)
        torch.testing.assert_close(
            out[slot].float(),
            ref.float(),
            rtol=2e-2,
            atol=2e-2,
            msg=lambda m: f"g={group_size} slot {slot} expert {e}: {m}",
        )


def test_padding_and_out_of_range_ids_are_zero():
    dev = "cuda"
    torch.manual_seed(30)
    q13 = _rand_q8((E, 2 * I, H), dev)
    s13 = _rand_scale((E, 2 * I, H // 64), dev)
    q2 = _rand_q8((E, H, I), dev)
    s2 = _rand_scale((E, H, I // 64), dev)
    act = torch.randn(2, H, device=dev, dtype=torch.bfloat16)
    ids = torch.tensor([-1, 0, E, 1, -1, 3] + [0] * 6, device=dev, dtype=torch.int32)
    out = _run_w13(q13, s13, act, ids, 6, 1)
    assert torch.count_nonzero(out[0]) == 0
    assert torch.count_nonzero(out[2]) == 0
    assert torch.count_nonzero(out[4]) == 0
    assert torch.count_nonzero(out[1]) > 0
    act2 = torch.randn(ids.numel(), I, device=dev, dtype=torch.bfloat16)
    out2 = _run_w2(q2, s2, act2, ids, 1)
    assert torch.count_nonzero(out2[0]) == 0
    assert torch.count_nonzero(out2[2]) == 0
    assert torch.count_nonzero(out2[1]) > 0


def test_batch_and_tb_invariance():
    dev = "cuda"
    topk = 6
    torch.manual_seed(31)
    q13 = _rand_q8((E, 2 * I, H), dev)
    s13 = _rand_scale((E, 2 * I, H // 64), dev)
    act = torch.randn(3, H, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (3 * topk,), device=dev, dtype=torch.int32)
    solo = _run_w13(q13, s13, act[:1], ids[:topk], topk, 1)
    batch1 = _run_w13(q13, s13, act, ids, topk, 1)
    batch4 = _run_w13(q13, s13, act, ids, topk, 4)
    assert torch.equal(solo[0], batch1[0])
    assert torch.equal(solo[0], batch4[0])
    solo1 = _run_w13(q13, s13, act[1:2], ids[topk : 2 * topk], topk, 2)
    assert torch.equal(solo1[0], batch4[topk])


def test_cuda_graph_replay():
    dev = "cuda"
    topk = 6
    torch.manual_seed(32)
    q13 = _rand_q8((E, 2 * I, H), dev)
    s13 = _rand_scale((E, 2 * I, H // 64), dev)
    q2 = _rand_q8((E, H, I), dev)
    s2 = _rand_scale((E, H, I // 64), dev)
    w13, w2 = _pack8(q13), _pack8(q2)
    act = torch.randn(2, H, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, E, (2 * topk,), device=dev, dtype=torch.int32)
    out13 = torch.empty((ids.numel(), I), dtype=torch.bfloat16, device=dev)
    out2 = torch.empty((ids.numel(), H), dtype=torch.bfloat16, device=dev)
    eager13 = _run_w13(q13, s13, act, ids, topk, 2).clone()
    eager2 = _run_w2(q2, s2, eager13, ids, 2).clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.strix.raon_moe_w8_decode(
            out13, act, w13, s13, ids, topk, GATE_CAP, UP_CAP, 2
        )
        torch.ops.strix.raon_moe_w8_decode(
            out2, out13, w2, s2, ids, 1, 0.0, 0.0, 2
        )
    out13.zero_()
    out2.zero_()
    g.replay()
    assert torch.equal(out13, eager13)
    assert torch.equal(out2, eager2)


def test_plugin_gate_w4_vs_w8():
    from strix_vllm.models.raon1.kernels import w4_experts_ok, w8_ct_experts_ok

    dev = "cuda"
    torch.manual_seed(33)
    q4_13 = torch.randint(-8, 8, (E, 2 * I, H), device=dev, dtype=torch.int8)
    s4_13 = _rand_scale((E, 2 * I, H // 32), dev)
    q4_2 = torch.randint(-8, 8, (E, H, I), device=dev, dtype=torch.int8)
    s4_2 = _rand_scale((E, H, I // 32), dev)

    q8_13 = _rand_q8((E, 2 * I, H), dev)
    s8_13 = _rand_scale((E, 2 * I, H // 64), dev)
    q8_2 = _rand_q8((E, H, I), dev)
    s8_2 = _rand_scale((E, H, I // 64), dev)

    exp_w4 = SimpleNamespace(
        num_bits=4,
        group_size=32,
        w13_weight=_pack4(q4_13),
        w13_weight_scale=s4_13,
        w2_weight=_pack4(q4_2),
        w2_weight_scale=s4_2,
        gate_cap=GATE_CAP,
        up_cap=UP_CAP,
    )
    exp_w8 = SimpleNamespace(
        num_bits=8,
        group_size=64,
        w13_weight=_pack8(q8_13),
        w13_weight_scale=s8_13,
        w2_weight=_pack8(q8_2),
        w2_weight_scale=s8_2,
        gate_cap=GATE_CAP,
        up_cap=UP_CAP,
    )
    exp_mx = SimpleNamespace(
        w13_weight=q8_13.to(torch.float8_e4m3fn),
        w13_weight_scale=s8_13.to(torch.uint8),
        w2_weight=q8_2.to(torch.float8_e4m3fn),
        w2_weight_scale=s8_2.to(torch.uint8),
        gate_cap=GATE_CAP,
        up_cap=UP_CAP,
    )
    assert w4_experts_ok(exp_w4)
    assert not w8_ct_experts_ok(exp_w4)
    assert w8_ct_experts_ok(exp_w8)
    assert not w4_experts_ok(exp_w8)
    assert not w4_experts_ok(exp_mx)
    assert not w8_ct_experts_ok(exp_mx)


@pytest.mark.parametrize("tokens", [1, 4, 128])
def test_mixed_w4_w8_moe_layer_parity(tokens):
    """Mixed W4-g32 (layer 1) + W8-g64 (layer 4) Raon1MiniMoE layers match
    between stock forward_routed and libstrix moe_forward at decode & prefill."""
    from strix_vllm.models.raon1 import mini as raon_mini
    from vllm.models.raon1_mini.amd.moe import Raon1MiniMoE
    from vllm.models.raon1_mini.quant_config import Raon1MiniCompressedTensorsConfig

    dev = "cuda"
    torch.manual_seed(40 + tokens)
    raw_cfg = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "ignore": ["lm_head", "re:.*\\.b_proj$"],
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 32,
                    "dynamic": False,
                },
            },
            "group_2": {
                "targets": [r"re:^model\.layers\.4\.moe\.experts\..*$"],
                "weights": {
                    "num_bits": 8,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 64,
                    "dynamic": False,
                },
            },
        },
    }
    ct = Raon1MiniCompressedTensorsConfig.from_config(raw_cfg)
    model_cfg = SimpleNamespace(
        num_experts=32,
        num_experts_per_token=6,
        moe_renormalize=True,
        routed_scaling_factor=1.0,
        moe_router_activation_func="sigmoid",
        activation_situ_beta=GATE_CAP,
        activation_situ_linear_beta=UP_CAP,
        hidden_size=H,
        moe_intermediate_size=I,
        num_shared_experts=0,
    )

    layer_w4 = Raon1MiniMoE(
        model_cfg, prefix="model.layers.1.moe", quant_config=ct
    ).to(dev)
    layer_w8 = Raon1MiniMoE(
        model_cfg, prefix="model.layers.4.moe", quant_config=ct
    ).to(dev)
    assert (layer_w4.experts.num_bits, layer_w4.experts.group_size) == (4, 32)
    assert (layer_w8.experts.num_bits, layer_w8.experts.group_size) == (8, 64)

    for layer, num_bits, g in ((layer_w4, 4, 32), (layer_w8, 8, 64)):
        layer.gate.weight.copy_(
            (torch.randn_like(layer.gate.weight) * 0.05).to(torch.bfloat16)
        )
        layer.gate.e_score_correction_bias.copy_(
            torch.randn_like(layer.gate.e_score_correction_bias) * 0.02
        )
        layer.gate.process_weights_after_loading()
        lo, hi = (-8, 8) if num_bits == 4 else (-128, 128)
        pack = _pack4 if num_bits == 4 else _pack8
        sc_mul = 0.015 if num_bits == 4 else 0.0008
        for e in range(model_cfg.num_experts):
            for proj, (n, k) in (
                ("gate_proj", (I, H)),
                ("up_proj", (I, H)),
                ("down_proj", (H, I)),
            ):
                q = torch.randint(lo, hi, (n, k), device=dev, dtype=torch.int8)
                s = (
                    torch.rand((n, k // g), device=dev, dtype=torch.float32) * sc_mul
                    + sc_mul * 0.2
                ).to(torch.bfloat16)
                layer.experts.load_expert(pack(q), e, proj, "weight_packed")
                layer.experts.load_expert(s, e, proj, "weight_scale")

    x = torch.randn(tokens, H, device=dev, dtype=torch.bfloat16) * 0.5
    for layer, label in ((layer_w4, "W4-g32"), (layer_w8, "W8-g64")):
        stock = layer.forward_routed(x)
        strix_out = raon_mini.moe_forward(layer, x)
        torch.testing.assert_close(
            strix_out.float(),
            stock.float(),
            rtol=5e-2,
            atol=5e-2,
            msg=lambda m: f"{label} T={tokens}: {m}",
        )
