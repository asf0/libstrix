# SPDX-License-Identifier: GPL-3.0-only
"""CPU tests for the Mistral 5 (NemoChonk) quantization math and export plan
(bench/model/quant_mistral5.py). bench/model is not a package, so the module
is imported by path:

- the block-32 e8m0 scales are exact powers of two in [1, 254], and the
  activation-weighted scale search never loses to plain absmax rounding;
- the OCP MXFP4 e2m1 codebook, its round-to-nearest-even tie rule and the
  packed-nibble layout (low nibble = even k) round-trip, and agree bit for
  bit with strix::mxfp4_dequant where that op is available;
- GPTQ (OBS) beats plain RTN on a correlated activation Hessian;
- the capture hook keeps a float32 running mean of `x^T x` on the CPU per
  shared input (warmup forwards ignored, 2-D and 3-D inputs alike), and
  `find_language_model` unwraps the `language_model` wrapper and finds the
  transformer by its `layer_specs` + `layers`;
- `hybrid_layer_pattern` parses into the 40 blocks of NemoChonk-Nano-95B
  (32 GDN, 8 sparse, 4 dense FFN, 28 MoE, block 2 without an FFN), and the
  export plan names, Hessian keys and `mxfp4_dense_modules` of the three
  modes match what `capture` keys the Hessians with.

CPU only and deterministic (fixed seeds); the one HIP comparison skips
without a supported device.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "model"))

import quant_mistral5 as q

try:  # _C.so: absent on a CPU-only host, and only needed by the HIP check
    import strix
except Exception:  # noqa: BLE001 - any import error means "not available"
    strix = None

PATTERN = q.NEMOCHONK_PATTERN
# code -> value: the eight magnitudes, then the same with a sign bit.
MXFP4_CODE_VALUES = q.MXFP4_MAG + tuple(-v for v in q.MXFP4_MAG)


def _hip_dequant() -> bool:
    if strix is None or not torch.cuda.is_available():
        return False
    try:
        return bool(strix.is_supported_device()) and hasattr(
            torch.ops.strix, "mxfp4_dequant"
        )
    except Exception:  # noqa: BLE001 - a probe, not a test
        return False


def _src(name: str, shape: tuple[int, ...], dtype=torch.bfloat16) -> q.SrcTensor:
    """A source tensor descriptor (only the plan reads these fields)."""
    return q.SrcTensor(name, "/nonexistent.safetensors", dtype, shape, 0, 0)


# -- MXFP8 -------------------------------------------------------------------


def test_mxfp8_scale_exact_power_of_two():
    """Every qscale_weight is 2^(e - 127) with e in [1, 254].

    An exact power of two has a zero mantissa and a zero sign bit, which is
    what the loader and the kernels decode; e = 0 (zero block) and e = 255
    (NaN) must never be written.
    """
    torch.manual_seed(0)
    w = torch.randn(24, 256) * 3.0
    w[0, :32] = 1e-7  # a block that only survives on the searched scale
    w[1, :32] *= 1e4  # a block with one outlier
    w[2, :32] = 0.0  # an all-zero block
    w[3, :32] = 448.0  # exactly the e4m3 maximum
    q_w, q_s = q.fp8_e4m3_values_and_quant(w)
    assert q_w.dtype == torch.float8_e4m3fn
    assert q_w.shape == w.shape
    assert q_s.shape == (24, w.shape[1] // q.GROUP)
    bits = q_s.view(torch.int32)
    assert torch.all((bits & 0x807FFFFF) == 0), "not a power of two"
    exponent = (bits >> 23) & 0xFF
    assert int(exponent.min()) >= q.E8M0_MIN
    assert int(exponent.max()) <= q.E8M0_MAX


def test_mxfp8_calibrated_beats_or_ties_naive():
    """The weighted scale search must not lose to plain absmax.

    Each row carries one huge column whose Hessian weight is ~0: absmax
    therefore sets a scale that pushes the 31 columns that matter into
    e4m3's subnormals, while the search can afford to clip the column nobody
    reads. Both errors are the same weighted squared error
    `sum((dequant(w) - w)^2 * h)`.
    """
    torch.manual_seed(3)
    n, k = 6, 64
    w = torch.randn(n, k) * 5e-4
    w[:, 0] = 40.0  # the outlier, in the first block of every row
    h = torch.ones(k)
    h[0] = 1e-12  # ... which nothing downstream reads

    blocks = w.reshape(n, k // q.GROUP, q.GROUP)
    e0 = q.base_exponent(blocks.abs().amax(-1), q.MXFP8_MAX).clamp(
        q.E8M0_MIN, q.E8M0_MAX
    )
    naive = q.round_block_fp8(blocks, q.e8m0_scale(e0).unsqueeze(-1))
    err_naive = ((naive - blocks).pow(2) * h.reshape(1, -1, q.GROUP)).sum()

    q_w, q_s = q.fp8_e4m3_values_and_quant(w, h)
    calibrated = q.dequant_mxfp8(q_w, q_s).reshape(blocks.shape)
    err_calibrated = ((calibrated - blocks).pow(2) * h.reshape(1, -1, q.GROUP)).sum()

    assert float(err_calibrated) <= float(err_naive)
    assert float(err_calibrated) < 0.5 * float(err_naive), (
        f"calibrated {float(err_calibrated):.3e} vs naive {float(err_naive):.3e}"
    )


# -- MXFP4 -------------------------------------------------------------------


def test_mxfp4_pack_unpack_roundtrip():
    """The codebook, its tie rule and the packed nibble layout.

    Row 0 walks codes 0..15, row 1 walks them backwards, so the low nibble
    of every byte is the even k and the high nibble the odd k. Dequantizing
    recovers the exact values scaled by 2^(e - 127); -0.0 is code 8, the
    sign bit of the same magnitude.
    """
    row = torch.arange(16, dtype=torch.uint8).repeat(2)  # codes 0..15, twice
    codes = torch.stack([row, row.flip(0), row, row.flip(0)])  # [4, 32]
    w = torch.tensor(MXFP4_CODE_VALUES, dtype=torch.float32)[codes.to(torch.long)]

    assert torch.equal(q.mxfp4_codes(w), codes), "codebook or tie rule"
    assert torch.equal(q.mxfp4_values(codes), w)
    assert int(q.mxfp4_codes(torch.tensor([0.0]))[0]) == 0
    assert int(q.mxfp4_codes(torch.tensor([-0.0]))[0]) == 8, "-0.0 keeps its sign"

    packed = q.pack_mxfp4_codes(codes)
    assert packed.dtype == torch.uint8
    assert packed.shape == (4, 16)
    assert torch.equal(packed, codes[:, 0::2] | (codes[:, 1::2] << 4))
    assert torch.equal(q.unpack_mxfp4_codes(packed), codes)

    exponent = torch.full((4, 1), 130, dtype=torch.uint8)  # 2^3
    dequantized = q.dequant_mxfp4(packed, exponent)
    assert dequantized.shape == w.shape
    assert torch.equal(dequantized, w * 8.0)

    if _hip_dequant():
        # The HIP decode reads the same bytes: low nibble = even k, e8m0
        # scale, sign bit 0x8.
        w_q = packed.cuda()
        w_s = exponent.cuda()
        reference = torch.ops.strix.mxfp4_dequant(w_q, w_s).float().cpu()
        assert torch.equal(reference, dequantized.to(torch.bfloat16).float())


def test_mxfp4_gptq_beats_rtn():
    """OBS must reduce the output error on a correlated Hessian.

    `X` lives on eight directions, so its Hessian is far from diagonal and
    plain per-block round-to-nearest cannot compensate; GPTQ spreads each
    column's error over the columns to its right.
    """
    torch.manual_seed(11)
    tokens, k, n = 256, 64, 32
    x = torch.randn(tokens, 8) @ torch.randn(8, k) + 0.1 * torch.randn(tokens, k)
    hessian = x.T @ x / tokens
    w = torch.randn(n, k)

    w_q, w_s = q.quantize_mxfp4_rtn(w)
    gptq_q, gptq_s = q.quantize_mxfp4_gptq(w, hessian)
    assert gptq_q.dtype == torch.uint8 and gptq_q.shape == (n, k // 2)
    assert gptq_s.dtype == torch.uint8 and gptq_s.shape == (n, k // q.GROUP)

    def output_error(q_w, q_s):
        delta = q.dequant_mxfp4(q_w, q_s) - w
        return float(((delta @ x.T) ** 2).sum())

    err_rtn = output_error(w_q, w_s)
    err_gptq = output_error(gptq_q, gptq_s)
    assert err_gptq < err_rtn, f"gptq {err_gptq:.4e} vs rtn {err_rtn:.4e}"


def test_mxfp4_gptq_falls_back_without_a_hessian():
    """No Hessian is plain RTN, bit for bit."""
    torch.manual_seed(5)
    w = torch.randn(8, 64)
    assert torch.equal(
        q.quantize_mxfp4_gptq(w)[0], q.quantize_mxfp4_rtn(w)[0]
    )


# -- the capture hooks -------------------------------------------------------


def test_capture_hook_running_mean():
    """One float32 `mean(x^T x)` per shared input, CPU resident."""
    state: dict = {"recording": False, "acc": {}}
    hook = q.make_hook(state, "layers.0.attention.qkv_gate_in")
    warmup = torch.randn(2048, 16)
    hook(None, (warmup,))  # the memory-profile forward: recording is off
    assert state["acc"] == {}

    state["recording"] = True
    first = torch.randn(8, 16)
    second = torch.randn(2, 12, 16)  # 3-D: folded to (-1, K) like a real call
    hook(None, (first,))
    hook(None, (second,))
    hook(None, (torch.empty(0, 16),))  # no tokens: nothing to add
    acc = state["acc"]["layers.0.attention.qkv_gate_in"]
    assert acc["n"] == 8 + 24
    assert acc["H"].dtype == torch.float32
    assert acc["H"].device.type == "cpu"
    assert acc["H"].shape == (16, 16)

    x = torch.cat([first, second.reshape(-1, 16)])
    expected = (x.T @ x) / x.shape[0]
    assert torch.allclose(acc["H"], expected, atol=1e-6)
    assert torch.allclose(acc["H"], acc["H"].T, atol=1e-6)


def test_find_language_model_unwraps():
    """`language_model.model`, or the class found by walking the tree."""
    inner = torch.nn.Module()
    inner.layer_specs = []
    inner.layers = torch.nn.ModuleList([])
    wrapper = torch.nn.Module()
    wrapper.model = inner
    outer = torch.nn.Module()
    outer.language_model = wrapper
    assert q.find_language_model(outer) is inner
    assert q.find_language_model(inner) is inner
    deep = torch.nn.Module()
    deep.blocks = torch.nn.ModuleList([inner])
    assert q.find_language_model(deep) is inner
    with pytest.raises(RuntimeError):
        q.find_language_model(torch.nn.Module())


# -- the hybrid layer pattern and the export plan ----------------------------


def test_hybrid_pattern_block_map():
    """NemoChonk-Nano-95B: 40 blocks, 32 GDN, 8 sparse, 4 dense, 28 MoE."""
    blocks = q.block_map(PATTERN)
    assert len(blocks) == 40
    assert sum(1 for b in blocks if b.kind == q.BLOCK_GDN) == 32
    assert sum(1 for b in blocks if b.kind == q.BLOCK_SPARSE) == 8
    ffn = [PATTERN[b.ffn] for b in blocks if b.ffn is not None]
    assert ffn.count(q.BLOCK_FFN_DENSE) == 4
    assert ffn.count(q.BLOCK_FFN_MOE) == 28
    # Block 2's M (sub-layer 4) is followed by the sparse block's *, so it has
    # no FFN of its own and the next sub-layer 5 is the sparse attention.
    assert blocks[2].attn == 4
    assert blocks[2].ffn is None
    assert blocks[3].attn == 5
    assert blocks[3].ffn == 6
    # Sub-layer indices are the checkpoint's own, contiguously numbered.
    assert [(b.attn, b.ffn) for b in blocks[:3]] == [(0, 1), (2, 3), (4, None)]

    hybrid = q.HybridMap.of(PATTERN, blocks)
    assert len(hybrid.gdn) == 32
    assert len(hybrid.moe) == 28
    assert len(hybrid.dense) == 4
    assert hybrid.block_of[4] == 2 and hybrid.block_of[1] == 0
    with pytest.raises(ValueError):
        q.block_map("E")  # an FFN with no attention block in front of it


def _plan(mode: str) -> q.Plan:
    """A plan over one GDN block, one dense FFN block and one MoE block."""
    tensors = [
        _src("tok_embeddings.weight", (32, 64)),
        _src("layers.0.attention.wq.weight", (96, 64)),
        _src("layers.0.attention.wo.weight", (48, 64)),
        _src("layers.0.attention.w_beta.weight", (72, 96)),
        _src("layers.0.attention.w_decay.weight", (24, 96)),
        _src("layers.1.ffn.ffn.w1.weight", (64, 64)),
        _src("layers.1.ffn.ffn.w2.weight", (64, 32)),
        _src("layers.6.routed_expert_down_proj.weight", (64, 64)),
        _src("layers.6.routed_expert_up_proj.weight", (48, 64)),
        _src("layers.6.shared_experts.w1.weight", (64, 64)),
        _src("layers.6.shared_experts.w2.weight", (64, 64)),
        _src("layers.1.ffn.ffn.w1.qscale_weight", (64, 2), torch.float32),
    ]
    return q.plan_tensors(tensors, q.HybridMap.of(PATTERN, q.block_map(PATTERN)),
                          mode)


def test_export_plan_w8():
    plan = _plan("w8")
    out = {t.name: t for t in plan.out}
    assert out["layers.0.attention.wq.weight"].dtype == torch.float8_e4m3fn
    assert out["layers.0.attention.wq.weight"].shape == (96, 64)
    assert out["layers.0.attention.wq.qscale_weight"].dtype == torch.float32
    assert out["layers.0.attention.wq.qscale_weight"].shape == (96, 2)
    assert out["layers.6.routed_expert_down_proj.weight"].dtype == (
        torch.float8_e4m3fn
    )
    # bf16 attention state weights keep their dtype and get a unit scale.
    assert out["layers.0.attention.w_beta.weight"].dtype == torch.bfloat16
    beta = out["layers.0.attention.w_beta.qscale_weight"]
    assert beta.shape == (72, 3) and beta.dtype == torch.float32
    assert beta.nbytes == 72 * 3 * 4
    # the dense and shared FFN stays bf16, and nothing is MXFP4.
    assert out["layers.1.ffn.ffn.w1.weight"].dtype == torch.bfloat16
    assert out["layers.6.shared_experts.w1.weight"].dtype == torch.bfloat16
    assert plan.modules == []
    assert all(t.dtype != torch.uint8 for t in plan.out)
    # the shared-input Hessians, exactly as capture keys them.
    assert plan.keys["layers.0.attention.wq.weight"] == (
        "layers.0.attention.qkv_gate_in"
    )
    assert plan.keys["layers.0.attention.wo.weight"] == "layers.0.attention.wo_in"
    assert plan.keys["layers.6.routed_expert_up_proj.weight"] == (
        "layers.6.routed_expert_up_proj_in"
    )


def test_export_plan_mixed():
    plan = _plan("mixed")
    out = {t.name: t for t in plan.out}
    # dense FFN and shared experts become packed e2m1 + e8m0 scale bytes ...
    assert out["layers.1.ffn.ffn.w2.weight"].dtype == torch.uint8
    assert out["layers.1.ffn.ffn.w2.weight"].shape == (64, 16)
    assert out["layers.1.ffn.ffn.w2.weight_scale"].dtype == torch.uint8
    assert out["layers.1.ffn.ffn.w2.weight_scale"].shape == (64, 1)
    assert out["layers.6.shared_experts.w1.weight"].dtype == torch.uint8
    assert out["layers.6.shared_experts.w1.weight_scale"].shape == (64, 2)
    # ... their stale scale companions are dropped, not copied ...
    assert "layers.1.ffn.ffn.w1.qscale_weight" not in out
    # ... and the MoE latent projections stay MXFP8.
    assert out["layers.6.routed_expert_up_proj.weight"].dtype == (
        torch.float8_e4m3fn
    )
    assert sorted(plan.modules) == [
        "model.layers.0.mlp.w1",
        "model.layers.0.mlp.w2",
        "model.layers.3.mlp.shared_experts.w1",
        "model.layers.3.mlp.shared_experts.w2",
    ]
    assert plan.keys["layers.1.ffn.ffn.w1.weight"] == "layers.1.ffn.ffn.w1_in"
    assert plan.keys["layers.6.shared_experts.w1.weight"] == (
        "layers.6.shared_experts.w1_in"
    )


def test_export_plan_w4():
    plan = _plan("w4")
    out = {t.name: t for t in plan.out}
    # the GDN block joins MXFP4, reached through the fused projections ...
    assert out["layers.0.attention.wq.weight"].dtype == torch.uint8
    assert out["layers.0.attention.wq.weight"].shape == (96, 32)
    assert out["layers.0.attention.wo.weight"].dtype == torch.uint8
    assert "layers.0.attention.wq.qscale_weight" not in out
    # ... and w_beta / w_decay keep bf16 with no scale of their own.
    assert out["layers.0.attention.w_beta.weight"].dtype == torch.bfloat16
    assert "layers.0.attention.w_beta.qscale_weight" not in out
    assert "model.layers.0.self_attn.wqkv_gate" in plan.modules
    assert "model.layers.0.self_attn.o_proj" in plan.modules
    assert plan.keys["layers.0.attention.wq.weight"] == (
        "layers.0.attention.qkv_gate_in"
    )


def test_export_hessian_keys_match_capture():
    """Every key the export looks up is one the capture writes."""
    captured = {key for _, _, key in q.hook_targets(PATTERN, q.block_map(PATTERN))}
    assert len(captured) == 184  # 32 * 2 GDN + 28 * 4 MoE + 4 * 2 dense
    for mode in ("w8", "mixed", "w4"):
        for key in _plan(mode).keys.values():
            assert key in captured, f"{mode}: {key} is never captured"
    # the eight distinct structures, in capture order.
    assert "layers.0.attention.qkv_gate_in" in captured
    assert "layers.1.ffn.ffn.w2_in" in captured
    assert "layers.6.shared_experts.w2_in" in captured
