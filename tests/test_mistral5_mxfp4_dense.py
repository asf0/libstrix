# SPDX-License-Identifier: GPL-3.0-only
"""models/mistral/mistral5/amd/mxfp4_routed_experts.py's dense MXFP4
linear: `MistralMxfp4DenseLinearMethod` and the `strix::linear_mxfp4` op it
calls, against the checkpoint's own dequantizer
(`dequantize_mxfp4_linear_weight`).

- parity: `torch.ops.strix.linear_mxfp4` against `F.linear` on the dequantized
  weight over the ML5 trunk shapes, at M = 1 and 4 (the v_dot2 GEMV) and 16 and
  128 (the WMMA tile / dequant + hipBLASLt);
- the linear method end to end: `create_weights` plus the shard loader for the
  merged wqkv_gate (4 shards, 18432 = 3072 + 9216 + 4608 + 1536 rows over
  K = 3072), `process_weights_after_loading` keeping the parameter objects, and
  `apply()` on a 3D [1, 4, 3072] input;
- CUDA graphs: capture and replay `apply()` at M = 1 and 4, equal to eager;
- the config: `from_config` strips the `language_model.` prefix from
  `mxfp4_dense_modules`, and `get_quant_method` resolves the MXFP4 dense method
  ahead of the config's own exclude_modules rules.

The config test needs only vLLM; tests 1-3 need gfx1151 with the strix kernels
and skip without CUDA or `strix::linear_mxfp4`.
Run: bench/container/run.sh python -m pytest tests/test_mistral5_mxfp4_dense.py -q
"""

import pytest
import torch
from torch.nn import functional as F

experts = pytest.importorskip(
    "vllm.models.mistral.mistral5.amd.mxfp4_routed_experts"
)
dequantize_mxfp4_linear_weight = experts.dequantize_mxfp4_linear_weight
MistralMxfp4DenseLinearMethod = experts.MistralMxfp4DenseLinearMethod
Mxfp4DenseConfig = experts.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig

BF16, U8 = torch.bfloat16, torch.uint8

# ML5 trunk linears as the checkpoint stores them: (N, K).
SHAPES = [(3072, 1536), (12288, 3072), (3072, 12288), (1536, 3072)]
MS = (1, 4, 16, 128)

# The merged wqkv_gate of one layer: q, k, v and the gated attention's gate.
K = 3072
PARTS = [3072, 9216, 4608, 1536]
N = sum(PARTS)  # 18432


def _has_kernel() -> bool:
    try:
        import strix  # noqa: F401  (loads _C.so, which registers the ops)
    except ImportError:
        return False
    return hasattr(torch.ops.strix, "linear_mxfp4")


GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or not _has_kernel(),
    reason="needs CUDA and strix::linear_mxfp4",
)


# ------------------------------------------------------------------- inputs


def _random_weight(n, k, seed=0):
    """Packed OCP MXFP4 bytes `[N, K/2]` and E8M0 scales `[N, K/32]`.

    Exponents stay inside [115, 135], so the dequantized weights span 2^-13 to
    2^11 and the bf16 reference neither overflows nor flushes to zero.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_q = torch.randint(
        0, 256, (n, k // 2), dtype=U8, device="cuda", generator=g
    )
    w_s = torch.randint(
        115, 136, (n, k // 32), dtype=U8, device="cuda", generator=g
    )
    return w_q, w_s


def _dequant(w_q, w_s, dtype=BF16):
    return dequantize_mxfp4_linear_weight(w_q, w_s).to(dtype)


def _close(got, ref, atol=2**-7):
    """Compare at the reference's scale: both sides accumulate in fp32 and round
    once to bf16, so only the summation order differs."""
    assert got.shape == ref.shape and got.dtype == ref.dtype
    scale = ref.abs().amax().clamp_min(1e-6)
    torch.testing.assert_close(
        got.float() / scale, ref.float() / scale, rtol=0, atol=atol
    )


def _fake_linear():
    """A LinearBase the config and the linear method accept, without vLLM's
    parallel groups or a current VllmConfig."""
    linear = pytest.importorskip("vllm.model_executor.layers.linear")

    class FakeLinear(linear.LinearBase):
        def __init__(self):
            torch.nn.Module.__init__(self)

    return FakeLinear()


def _loaded_layer(parts=PARTS, k=K, seed=0):
    """A packed layer built the way vLLM builds it: `create_weights`, then one
    shard loader call per logical matrix (shard id = its position)."""
    method = MistralMxfp4DenseLinearMethod()
    layer = _fake_linear()
    with torch.device("cuda"):
        method.create_weights(layer, k, list(parts), k, sum(parts), BF16)
    w_q, w_s = _random_weight(sum(parts), k, seed)
    offset = 0
    for shard, rows in enumerate(parts):
        layer.weight.weight_loader(
            layer.weight, w_q[offset : offset + rows], shard
        )
        layer.weight_scale.weight_loader(
            layer.weight_scale, w_s[offset : offset + rows], shard
        )
        offset += rows
    # The loader writes each shard at the sum of the sizes before it.
    assert torch.equal(layer.weight, w_q), "weight shards mis-ordered"
    assert torch.equal(layer.weight_scale, w_s), "scale shards mis-ordered"
    method.process_weights_after_loading(layer)
    return method, layer


# ---------------------------------------------------------------- op parity


@GPU
@pytest.mark.parametrize("m", MS)
@pytest.mark.parametrize("n,k", SHAPES)
def test_mxfp4_dense_dequant_matches_strix_kernel(n, k, m):
    w_q, w_s = _random_weight(n, k)
    weight = _dequant(w_q, w_s)
    torch.manual_seed(m)
    x = torch.randn(m, k, dtype=BF16, device="cuda")
    got = torch.ops.strix.linear_mxfp4(x, w_q, w_s, None)
    assert got.dtype == BF16
    _close(got, F.linear(x, weight))


# ------------------------------------------------------- the linear method


@GPU
def test_mxfp4_dense_linear_method_merged_shards():
    method, layer = _loaded_layer()
    assert method._use_strix, "the kernel, not the dequant fallback, must run"
    assert layer.weight.shape == (N, K // 2) and layer.weight.dtype == U8
    assert layer.weight_scale.shape == (N, K // 32)
    assert layer.weight_scale.dtype == U8

    weight, weight_scale = layer.weight, layer.weight_scale
    method.process_weights_after_loading(layer)  # a second time: no copies
    assert layer.weight is weight and layer.weight_scale is weight_scale

    x = torch.randn(1, 4, K, dtype=BF16, device="cuda")
    out = method.apply(layer, x)
    assert out.shape == (1, 4, N) and out.dtype == BF16
    ref = F.linear(
        x.reshape(-1, K), _dequant(weight, weight_scale)
    ).reshape(1, 4, N)
    _close(out, ref)


@GPU
@pytest.mark.parametrize("m", [1, 4])
def test_mxfp4_dense_cudagraph_replay(m):
    method, layer = _loaded_layer()
    assert method._use_strix
    x = torch.randn(m, K, dtype=BF16, device="cuda")  # the static input buffer
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):  # warm the kernels up outside the capture
            method.apply(layer, x)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = method.apply(layer, x)
    for seed in (2, 3):
        g = torch.Generator(device="cuda").manual_seed(seed)
        x.copy_(torch.randn(m, K, dtype=BF16, device="cuda", generator=g))
        graph.replay()
        torch.cuda.synchronize()
        eager = method.apply(layer, x)
        assert torch.equal(out, eager), seed
        _close(out, F.linear(x, _dequant(layer.weight, layer.weight_scale)))


# ------------------------------------------------------------------- config


def test_mxfp4_dense_config_precedence():
    unquantized = pytest.importorskip(
        "vllm.model_executor.layers.linear"
    ).UnquantizedLinearMethod
    prefix = "language_model.model.layers.0.mlp.gate_up_proj"
    normal = prefix.removeprefix("language_model.")
    excluded = "model.layers.0.mlp.o_proj"

    cfg = Mxfp4DenseConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MXFP8",
                "kv_cache_quant_algo": None,
                "exclude_modules": [normal, excluded],
                "mxfp4_dense_modules": [prefix],
            }
        }
    )
    assert cfg.mxfp4_dense_modules == frozenset({normal})
    assert cfg.is_layer_excluded(prefix)  # the trunk would claim this layer
    assert cfg.is_layer_excluded(f"language_model.{excluded}")
    for name in (prefix, normal):
        method = cfg.get_quant_method(_fake_linear(), name)
        assert isinstance(method, MistralMxfp4DenseLinearMethod), name
    # Everything else still follows exclude_modules.
    assert isinstance(
        cfg.get_quant_method(_fake_linear(), f"language_model.{excluded}"),
        unquantized,
    )
