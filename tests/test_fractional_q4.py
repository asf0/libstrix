# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for Meta Muse-Glimmer-1.5 fractional_q4 quantization & loaders."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from strix_vllm import fractional_q4

MODEL_DIR = Path("/models/Muse-Glimmer-1.5-30B-INT4")


def _ref_dequant_fq4(
    packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor, gs: int = 256
) -> torch.Tensor:
    """Literal formula from packed_quant_config.json."""
    n, half_k = packed.shape
    k = half_k * 2
    q_even = packed & 0x0F
    q_odd = packed >> 4
    q = torch.stack([q_even, q_odd], dim=-1).reshape(n, k)
    return (
        (q.float().view(n, k // gs, gs) + offset.float()[..., None])
        * scale.float()[..., None]
    ).view(n, k).to(torch.bfloat16)


def _pack_fq4(w: torch.Tensor, gs: int = 256):
    n, k = w.shape
    wg = w.float().view(n, k // gs, gs)
    low = wg.amin(dim=-1)
    high = wg.amax(dim=-1)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = (span / 15.0).clamp_min(2.0**-24).to(torch.float16)
    offset = (low / scale.float()).to(torch.float16)
    q = torch.round(wg / scale.float()[..., None] - offset.float()[..., None]).clamp(
        0, 15
    ).to(torch.uint8)
    q = q.view(n, k // 2, 2)
    packed = q[..., 0] | (q[..., 1] << 4)
    return packed, scale, offset


def test_unpack_matches_spec_synthetic():
    torch.manual_seed(0)
    w = torch.randn(32, 512, dtype=torch.bfloat16)
    packed, scale, offset = _pack_fq4(w, 256)
    got = fractional_q4.unpack_fractional_q4(packed, scale, offset, 256, torch.bfloat16)
    want = _ref_dequant_fq4(packed, scale, offset, 256)
    assert torch.equal(got, want)


def test_reference_linear_matches_exact_including_chunked():
    torch.manual_seed(1)
    n, k = 16500, 512  # crosses _REF_DEQUANT_CHUNK_ROWS (16384)
    w = torch.randn(n, k, dtype=torch.bfloat16)
    packed, scale, offset = _pack_fq4(w, 256)
    x = torch.randn(3, 5, k, dtype=torch.bfloat16)
    bias = torch.randn(n, dtype=torch.bfloat16)
    got = fractional_q4._reference_linear(x, packed, scale, offset, bias, 256)
    w_ref = _ref_dequant_fq4(packed, scale, offset, 256)
    want = F.linear(x, w_ref, bias)
    assert got.shape == (3, 5, n)
    assert torch.equal(got, want)


def test_vision_dequant_int4_affine_and_int8_sym():
    try:
        from vllm.models.muse_glimmer.common.model import MuseGlimmerForCausalLM
    except ImportError:
        from vllm.model_executor.models.muse_glimmer import MuseGlimmerForCausalLM

    torch.manual_seed(2)
    n, k = 16, 128
    # int4_affine gs=32
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    scale = torch.randn(n, k // 32, dtype=torch.float16) * 0.01
    wmin = torch.randn(n, k // 32, dtype=torch.float16) * 0.05
    q = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(n, k)
    want_i4 = (
        q.float().view(n, k // 32, 32) * scale.float()[..., None]
        + wmin.float()[..., None]
    ).view(n, k).to(torch.bfloat16)

    # int8_symmetric gs=32
    wq = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    s8 = torch.randn(n, k // 32, dtype=torch.float16) * 0.01
    want_i8 = (wq.float().view(n, k // 32, 32) * s8.float()[..., None]).view(n, k).to(
        torch.bfloat16
    )

    # Intentionally deliver weight_scale BEFORE weight_packed/weight_min and weight.
    stream = [
        ("model.vision_tower.layers.0.attn.q_proj.weight_scale", scale),
        ("model.vision_tower.layers.0.attn.q_proj.weight_min", wmin),
        ("model.vision_tower.layers.0.attn.q_proj.weight_packed", packed),
        ("model.vision_tower.layers.0.attn.v_proj.weight_scale", s8),
        ("model.vision_tower.layers.0.attn.v_proj.weight", wq),
        ("model.vision_tower.layers.0.attn.q_proj.bias", torch.zeros(n, dtype=torch.bfloat16)),
        ("model.language_model.layers.0.input_layernorm.weight", torch.ones(64, dtype=torch.bfloat16)),
    ]
    out = dict(MuseGlimmerForCausalLM._dequant_fractional_q4_vision(stream))
    assert torch.equal(out["model.vision_tower.layers.0.attn.q_proj.weight"], want_i4)
    assert torch.equal(out["model.vision_tower.layers.0.attn.v_proj.weight"], want_i8)
    assert "model.vision_tower.layers.0.attn.q_proj.bias" in out
    assert "model.language_model.layers.0.input_layernorm.weight" in out


def test_config_registration_and_embedding_and_linear_layers(monkeypatch):
    from types import SimpleNamespace

    from vllm.distributed import parallel_state as ps
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        ReplicatedLinear,
    )
    from vllm.model_executor.layers.quantization import (
        QUANTIZATION_METHODS,
        get_quantization_config,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    monkeypatch.setattr(
        ps,
        "_TP",
        SimpleNamespace(
            rank_in_group=0,
            world_size=1,
            all_reduce=lambda x: x,
            all_gather=lambda x, dim=-1: x,
        ),
    )

    fractional_q4.register()
    assert "fractional_q4" in QUANTIZATION_METHODS
    cfg = get_quantization_config("fractional_q4").from_config(
        {"bits": 4, "group_size": 256}
    )

    torch.manual_seed(3)
    # 1) ReplicatedLinear
    lin = ReplicatedLinear(512, 64, bias=False, quant_config=cfg, params_dtype=torch.bfloat16)
    p, s, o = _pack_fq4(torch.randn(64, 512, dtype=torch.bfloat16), 256)
    lin.weight_packed.weight_loader(lin.weight_packed, p)
    lin.weight_scale.weight_loader(lin.weight_scale, s)
    lin.weight_offset.weight_loader(lin.weight_offset, o)
    x = torch.randn(4, 512, dtype=torch.bfloat16)
    got, _ = lin(x)
    want = F.linear(x, _ref_dequant_fq4(p, s, o, 256))
    assert torch.equal(got, want)

    # 2) VocabParallelEmbedding
    emb = VocabParallelEmbedding(128, 512, quant_config=cfg, params_dtype=torch.bfloat16)
    pe, se, oe = _pack_fq4(torch.randn(128, 512, dtype=torch.bfloat16), 256)
    emb.weight_packed.weight_loader(emb.weight_packed, pe)
    emb.weight_scale.weight_loader(emb.weight_scale, se)
    emb.weight_offset.weight_loader(emb.weight_offset, oe)
    ids = torch.tensor([0, 7, 127], dtype=torch.long)
    assert torch.equal(emb(ids), F.embedding(ids, _ref_dequant_fq4(pe, se, oe, 256)))

    # 3) QKVParallelLinear (stacked q, k, v)
    qkv = QKVParallelLinear(
        hidden_size=512,
        head_size=64,
        total_num_heads=4,
        total_num_kv_heads=2,
        bias=False,
        quant_config=cfg,
        params_dtype=torch.bfloat16,
    )
    parts = {}
    for sid, rows in (("q", 256), ("k", 128), ("v", 128)):
        tp, ts, to = _pack_fq4(torch.randn(rows, 512, dtype=torch.bfloat16), 256)
        qkv.weight_packed.weight_loader(qkv.weight_packed, tp, sid)
        qkv.weight_scale.weight_loader(qkv.weight_scale, ts, sid)
        qkv.weight_offset.weight_loader(qkv.weight_offset, to, sid)
        parts[sid] = _ref_dequant_fq4(tp, ts, to, 256)
    got_qkv, _ = qkv(x)
    want_qkv = F.linear(x, torch.cat([parts["q"], parts["k"], parts["v"]], dim=0))
    assert torch.equal(got_qkv, want_qkv)

    # 4) MergedColumnParallelLinear (stacked gate, up)
    gu = MergedColumnParallelLinear(
        512, [64, 64], bias=False, quant_config=cfg, params_dtype=torch.bfloat16
    )
    mparts = []
    for sid in (0, 1):
        tp, ts, to = _pack_fq4(torch.randn(64, 512, dtype=torch.bfloat16), 256)
        gu.weight_packed.weight_loader(gu.weight_packed, tp, sid)
        gu.weight_scale.weight_loader(gu.weight_scale, ts, sid)
        gu.weight_offset.weight_loader(gu.weight_offset, to, sid)
        mparts.append(_ref_dequant_fq4(tp, ts, to, 256))
    got_gu, _ = gu(x)
    assert torch.equal(got_gu, F.linear(x, torch.cat(mparts, dim=0)))

    # 5) ParallelLMHead
    head = ParallelLMHead(128, 512, quant_config=cfg, params_dtype=torch.bfloat16)
    head.weight_packed.weight_loader(head.weight_packed, pe)
    head.weight_scale.weight_loader(head.weight_scale, se)
    head.weight_offset.weight_loader(head.weight_offset, oe)
    got_h = head.quant_method.apply(head, x, None)
    assert torch.equal(got_h, F.linear(x, _ref_dequant_fq4(pe, se, oe, 256)))


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="Muse-Glimmer-1.5-30B-INT4 not mounted")
def test_real_checkpoint_bit_exact():
    from safetensors import safe_open

    wm = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    def load(key):
        with safe_open(str(MODEL_DIR / wm[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    for prefix in (
        "model.language_model.embed_tokens",
        "lm_head",
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.mlp.down_proj",
    ):
        p = load(f"{prefix}.weight_packed")[:64]
        s = load(f"{prefix}.weight_scale")[:64]
        o = load(f"{prefix}.weight_offset")[:64]
        got = fractional_q4.unpack_fractional_q4(p, s, o, 256, torch.bfloat16)
        want = _ref_dequant_fq4(p, s, o, 256)
        assert torch.equal(got, want), prefix
