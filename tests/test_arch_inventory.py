# SPDX-License-Identifier: GPL-3.0-only
"""Architecture profiler inventory and coverage on header-only fake
checkpoints (CPU): family, format, geometry and the coverage verdict.

The checkpoints are a config.json and a safetensors file holding only the
header (8-byte length + JSON); the inventory never reads past it.
"""

import json
import math
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))

from arch import inventory, schema

BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "I32": 4, "I64": 8, "I8": 1, "U8": 1}


def write_ckpt(root: Path, config: dict, tensors: dict, file: str = "model.safetensors") -> Path:
    """config.json plus a header-only safetensors file at `root`."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config))
    header, off = {}, 0
    for name, (dtype, shape) in tensors.items():
        n = math.prod(shape) * BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header).encode()
    (root / file).write_bytes(struct.pack("<Q", len(raw)) + raw)
    return root


def llama(layers=2, hidden=512, heads=8, kv=2, head_dim=64, inter=1024, vocab=1000, **extra):
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv,
        "head_dim": head_dim,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "hidden_act": "silu",
        "torch_dtype": "bfloat16",
    }
    cfg.update(extra)
    return cfg


def dense_tensors(layers=2, hidden=512, heads=8, kv=2, head_dim=64, inter=1024, vocab=1000, head=True):
    t = {"model.embed_tokens.weight": ("BF16", (vocab, hidden)), "model.norm.weight": ("BF16", (hidden,))}
    if head:
        t["lm_head.weight"] = ("BF16", (vocab, hidden))
    for i in range(layers):
        p = f"model.layers.{i}"
        t.update(
            {
                f"{p}.input_layernorm.weight": ("BF16", (hidden,)),
                f"{p}.post_attention_layernorm.weight": ("BF16", (hidden,)),
                f"{p}.self_attn.q_proj.weight": ("BF16", (heads * head_dim, hidden)),
                f"{p}.self_attn.k_proj.weight": ("BF16", (kv * head_dim, hidden)),
                f"{p}.self_attn.v_proj.weight": ("BF16", (kv * head_dim, hidden)),
                f"{p}.self_attn.o_proj.weight": ("BF16", (hidden, heads * head_dim)),
                f"{p}.self_attn.q_norm.weight": ("BF16", (head_dim,)),
                f"{p}.self_attn.k_norm.weight": ("BF16", (head_dim,)),
                f"{p}.mlp.gate_proj.weight": ("BF16", (inter, hidden)),
                f"{p}.mlp.up_proj.weight": ("BF16", (inter, hidden)),
                f"{p}.mlp.down_proj.weight": ("BF16", (hidden, inter)),
            }
        )
    return t


def row(inv, key):
    hits = [r for r in inv.layers if r.key == key]
    assert len(hits) == 1, (key, [r.key for r in inv.layers])
    return hits[0]


# ------------------------------------------------------------------ headers


def test_read_headers(tmp_path):
    d = write_ckpt(tmp_path / "m", llama(), {"x.weight": ("BF16", (3, 4))})
    h = inventory.read_headers(d)
    assert h["x.weight"]["dtype"] == "BF16"
    assert h["x.weight"]["shape"] == [3, 4]
    assert h["x.weight"]["nbytes"] == 24


def test_keys_unique_and_rows_cover_every_tensor(tmp_path):
    d = write_ckpt(tmp_path / "m", llama(), dense_tensors())
    inv = inventory.load(d)
    keys = [r.key for r in inv.layers]
    assert len(keys) == len(set(keys))
    assert inv.total_bytes == sum(t["nbytes"] for t in inventory.read_headers(d).values())


# --------------------------------------------------------------------- bf16


def test_bf16_dense(tmp_path):
    inv = inventory.load(write_ckpt(tmp_path / "m", llama(), dense_tensors()))
    q = row(inv, "model.layers.N.self_attn.q_proj")
    assert (q.family, q.fmt, q.shape, q.count, q.calls_per_step) == (schema.LINEAR, schema.BF16, (512, 512), 2, 2)
    assert q.geometry["n"] == 512 and q.geometry["k"] == 512 and q.geometry["bias"] is False
    assert q.geometry["architectures"] == ["LlamaForCausalLM"]
    down = row(inv, "model.layers.N.mlp.down_proj")
    assert down.shape == (512, 1024) and down.in_budget
    head = row(inv, "lm_head")
    assert head.role == "lm_head" and head.in_budget and head.shape == (1000, 512)
    norm = row(inv, "model.layers.N.input_layernorm")
    assert norm.family == schema.NORM and not norm.in_budget
    emb = row(inv, "model.embed_tokens")
    assert emb.family == schema.EMBED and not emb.in_budget
    assert not inv.by_family(schema.UNCLASSIFIED)


def test_attention_gqa(tmp_path):
    inv = inventory.load(write_ckpt(tmp_path / "m", llama(), dense_tensors()))
    a = row(inv, "model.layers.N.self_attn")
    assert a.family == schema.ATTN and a.count == 2
    g = a.geometry
    assert (g["head_dim"], g["num_heads"], g["num_kv_heads"], g["gqa"]) == (64, 8, 2, 4)
    assert g["window"] is None and g["sinks"] is False and g["qk_norm"] is True
    assert g["layers"] == 2 and g["causal"] is True


def test_attention_output_gate_in_q_proj(tmp_path):
    cfg = llama(heads=4, kv=2, attn_output_gate=True)
    t = dense_tensors(heads=4, kv=2)
    for i in range(2):
        t[f"model.layers.{i}.self_attn.q_proj.weight"] = ("BF16", (2 * 4 * 64, 512))
    inv = inventory.load(write_ckpt(tmp_path / "m", cfg, t))
    g = row(inv, "model.layers.N.self_attn").geometry
    assert (g["num_heads"], g["gqa"], g["output_gate"]) == (4, 2, True)


def test_sliding_and_full_layers_get_their_own_rows(tmp_path):
    cfg = llama(layer_types=["sliding_attention", "full_attention"], sliding_window=1024)
    t = dense_tensors()
    t["model.layers.1.self_attn.q_proj.weight"] = ("BF16", (8 * 128, 512))
    t["model.layers.1.self_attn.k_proj.weight"] = ("BF16", (2 * 128, 512))
    t["model.layers.1.self_attn.v_proj.weight"] = ("BF16", (2 * 128, 512))
    t["model.layers.1.self_attn.o_proj.weight"] = ("BF16", (512, 8 * 128))
    t["model.layers.1.self_attn.q_norm.weight"] = ("BF16", (128,))
    t["model.layers.1.self_attn.k_norm.weight"] = ("BF16", (128,))
    inv = inventory.load(write_ckpt(tmp_path / "m", cfg, t))
    sliding = row(inv, "model.layers.N.self_attn@sliding_attention")
    full = row(inv, "model.layers.N.self_attn@full_attention")
    assert sliding.geometry["window"] == 1024 and sliding.geometry["head_dim"] == 64
    assert full.geometry["window"] is None and full.geometry["head_dim"] == 128
    assert row(inv, "model.layers.N.self_attn.q_proj@full_attention").shape == (1024, 512)


# ------------------------------------------------------------------ Inkling 2


def inkling_ckpt(tmp_path):
    """Two Inkling 2 layers (sliding, full) with the attention projections,
    an NVFP4 MoE with its router and the dynamic K/V conv taps."""
    hidden, hq, hkv, hd, e, inter = 512, 6, 2, 64, 8, 128
    cfg = {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2",
        "text_config": {
            "hidden_size": hidden, "num_hidden_layers": 2, "num_attention_heads": hq,
            "num_key_value_heads": hkv, "head_dim": hd, "vocab_size": 1000,
            "layer_types": ["sliding_attention", "full_attention"], "sliding_window_size": 1024,
            "rel_extent": 1024, "d_rel": 16, "n_routed_experts": e, "num_experts_per_tok": 2,
            "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0,
            "sconv_kernel_size": 4, "torch_dtype": "bfloat16",
        },
    }
    t = {"model.llm.embed.weight": ("BF16", (1000, hidden)), "model.llm.unembed.weight": ("BF16", (1000, hidden))}
    for i in range(2):
        p = f"model.llm.layers.{i}"
        t.update({
            f"{p}.attn.wq_du.weight": ("BF16", (hq * hd, hidden)),
            f"{p}.attn.wr_du.weight": ("BF16", (hq * 16, hidden)),
            f"{p}.attn.gate_attn.weight": ("BF16", (hq * hd, hidden)),
            f"{p}.attn.attn_sink_proj.weight": ("BF16", (hq, hidden)),
            f"{p}.attn.wk_dv.weight": ("BF16", (hkv * hd, hidden)),
            f"{p}.attn.wv_dv.weight": ("BF16", (hkv * hd, hidden)),
            f"{p}.attn.wo_ud.weight": ("BF16", (hidden, hq * hd)),
            f"{p}.attn.q_l2_clip.scale": ("F32", (hd,)),
            f"{p}.attn.rel_l2_clip.scale": ("F32", (16,)),
            f"{p}.mlp.gate.weight": ("BF16", (e, hidden)),
            f"{p}.mlp.experts.w13_weight": ("U8", (e, 2 * inter, hidden // 2)),
            f"{p}.mlp.experts.w13_weight_scale": ("F8_E4M3", (e, 2 * inter, hidden // 16)),
            f"{p}.mlp.experts.w2_weight": ("U8", (e, hidden, inter // 2)),
            f"{p}.mlp.experts.w2_weight_scale": ("F8_E4M3", (e, hidden, inter // 16)),
            f"{p}.attn_sconv.weight": ("BF16", (hidden, 1, 4)),
        })
    t["model.llm.layers.1.attn.k_sconv.weight_proj"] = ("BF16", (hkv * 4, hidden))
    return inventory.load(write_ckpt(tmp_path / "ink", cfg, t))


def test_inkling_merged_qkvr(tmp_path):
    inv = inkling_ckpt(tmp_path)
    n = 6 * 64 + 6 * 16 + 6 * 64 + 6 + 2 * 64 + 2 * 64  # q r gate sink k v
    merged = n + (-n % 8)
    local = row(inv, "model.llm.layers.N.attn.qkvr")
    assert local.shape == (merged, 512) and local.count == 1 and local.in_budget
    assert local.geometry["inkling_base_n"] == merged
    q_side = 6 * 64 + 6 * 16 + 6 * 64 + 6
    assert row(inv, "model.llm.layers.N.attn.qkvr_q").shape == (q_side + (-q_side % 8), 512)
    kv = row(inv, "model.llm.layers.N.attn.qkvr_kv")
    assert kv.shape == (128, 512) and kv.count == 2
    for part in ("wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv"):
        r = row(inv, f"model.llm.layers.N.attn.{part}")
        assert not r.in_budget and r.geometry["merged_into"].endswith(".attn.qkvr")
    assert row(inv, "model.llm.layers.N.attn.wo_ud").geometry["inkling_linear"]
    assert inv.total_bytes == sum(t["nbytes"] for t in inventory.read_headers(tmp_path / "ink").values())


def test_inkling_router_and_conv_taps(tmp_path):
    inv = inkling_ckpt(tmp_path)
    router = row(inv, "model.llm.layers.N.mlp.gate")
    assert not router.in_budget and "experts" in router.geometry["merged_into"]
    assert row(inv, "model.llm.layers.N.attn.k_sconv.weight_proj").geometry["plain_linear"]
    moe = row(inv, "model.llm.layers.N.mlp.experts")
    assert moe.fmt == schema.NVFP4 and moe.geometry["gate_cap"] == 4.0 and moe.geometry["route_scale"] == 8.0
    conv = row(inv, "model.llm.layers.N.attn_sconv")
    assert conv.geometry["inkling_sconv"] and not conv.geometry["addend"]


# ---------------------------------------------------------------------- FP8


def fp8_cfg_block():
    return llama(quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128], "activation_scheme": "dynamic"})


def test_fp8_block(tmp_path):
    t = dense_tensors(layers=1)
    t["model.layers.0.mlp.gate_proj.weight"] = ("F8_E4M3", (1024, 512))
    t["model.layers.0.mlp.gate_proj.weight_scale_inv"] = ("F32", (8, 4))
    inv = inventory.load(write_ckpt(tmp_path / "m", fp8_cfg_block(), t))
    r = row(inv, "model.layers.N.mlp.gate_proj")
    assert r.fmt == schema.FP8_BLOCK and r.shape == (1024, 512)
    assert r.geometry["group_size"] == 128 and r.geometry["scale_dtype"] == "fp32"
    assert r.nbytes == 1024 * 512 + 8 * 4 * 4


def test_fp8_channel(tmp_path):
    cfg = llama(
        quantization_config={
            "quant_method": "compressed-tensors",
            "config_groups": {"g": {"weights": {"type": "float", "num_bits": 8, "strategy": "channel"}}},
        }
    )
    t = dense_tensors(layers=1)
    t["model.layers.0.mlp.up_proj.weight"] = ("F8_E4M3", (1024, 512))
    t["model.layers.0.mlp.up_proj.weight_scale"] = ("BF16", (1024, 1))
    inv = inventory.load(write_ckpt(tmp_path / "m", cfg, t))
    r = row(inv, "model.layers.N.mlp.up_proj")
    assert r.fmt == schema.FP8_CHANNEL and r.geometry["group_size"] == 0
    assert r.note is None


def test_unknown_companion_layout(tmp_path):
    t = dense_tensors(layers=1)
    t["model.layers.0.mlp.gate_proj.weight"] = ("F8_E4M3", (1024, 512))
    t["model.layers.0.mlp.gate_proj.weight_scale_inv"] = ("F32", (5, 5))
    inv = inventory.load(write_ckpt(tmp_path / "m", fp8_cfg_block(), t))
    r = row(inv, "model.layers.N.mlp.gate_proj")
    assert r.fmt == schema.UNKNOWN_FMT
    assert r.note and "fp8 scale layout" in r.note


# --------------------------------------------------------------------- int4


def test_int4_packed(tmp_path):
    cfg = llama(
        quantization_config={
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "g": {"weights": {"type": "int", "num_bits": 4, "strategy": "group", "group_size": 128, "symmetric": True}}
            },
        }
    )
    t = dense_tensors(layers=1)
    del t["model.layers.0.mlp.down_proj.weight"]
    t["model.layers.0.mlp.down_proj.weight_packed"] = ("I32", (512, 1024 // 8))
    t["model.layers.0.mlp.down_proj.weight_scale"] = ("BF16", (512, 1024 // 128))
    t["model.layers.0.mlp.down_proj.weight_shape"] = ("I64", (2,))
    inv = inventory.load(write_ckpt(tmp_path / "m", cfg, t))
    r = row(inv, "model.layers.N.mlp.down_proj")
    assert r.fmt == schema.INT4 and r.shape == (512, 1024)
    assert r.geometry["group_size"] == 128 and r.geometry["zero_point"] is False


# ---------------------------------------------------------------------- MoE


def moe_cfg(**extra):
    return llama(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, hidden_size=128, **extra)


def test_stacked_moe(tmp_path):
    t = {}
    for i in range(2):
        p = f"model.layers.{i}.mlp"
        t[f"{p}.experts.gate_up_proj"] = ("BF16", (8, 2 * 64, 128))
        t[f"{p}.experts.down_proj"] = ("BF16", (8, 128, 64))
        t[f"{p}.gate.weight"] = ("BF16", (8, 128))
    inv = inventory.load(write_ckpt(tmp_path / "m", moe_cfg(), t))
    m = row(inv, "model.layers.N.mlp.experts")
    assert m.family == schema.MOE and m.fmt == schema.BF16
    assert m.shape == (8, 64, 128) and m.count == 2 and m.calls_per_step == 4
    g = m.geometry
    assert (g["experts"], g["hidden"], g["intermediate"], g["top_k"]) == (8, 128, 64, 2)
    assert g["layout"] == "stacked" and g["fused_w13"] is True and g["activation"] == "silu"
    router = row(inv, "model.layers.N.mlp.gate")
    assert router.family == schema.LINEAR and router.role == "router" and router.shape == (8, 128)


def test_per_expert_moe(tmp_path):
    t = {}
    for i in range(2):
        p = f"model.layers.{i}.feed_forward"
        for e in range(4):
            t[f"{p}.experts.{e}.w1.weight"] = ("BF16", (64, 128))
            t[f"{p}.experts.{e}.w3.weight"] = ("BF16", (64, 128))
            t[f"{p}.experts.{e}.w2.weight"] = ("BF16", (128, 64))
        t[f"{p}.gate.weight"] = ("BF16", (4, 128))
        t[f"{p}.expert_bias"] = ("F32", (4,))
    cfg = llama(num_experts=4, num_experts_per_tok=2, hidden_size=128)
    inv = inventory.load(write_ckpt(tmp_path / "m", cfg, t))
    m = row(inv, "model.layers.N.feed_forward.experts")
    assert m.geometry["layout"] == "per_expert" and m.geometry["experts"] == 4
    assert m.shape == (4, 64, 128) and m.geometry["fused_w13"] is False
    expert_bytes = 2 * 4 * 3 * 64 * 128 * 2
    assert m.nbytes == expert_bytes + 2 * 4 * 4  # the routing bias rides on the MoE row
    assert row(inv, "model.layers.N.feed_forward.gate").role == "router"
    assert not inv.by_family(schema.UNCLASSIFIED)


# ---------------------------------------------- vision, tied head, leftovers


def test_vision_tower_out_of_budget(tmp_path):
    t = dense_tensors(layers=1)
    t["model.visual.blocks.0.attn.qkv.weight"] = ("BF16", (3 * 64, 64))
    t["model.visual.blocks.0.attn.qkv.bias"] = ("BF16", (3 * 64,))
    t["model.visual.blocks.0.norm1.weight"] = ("BF16", (64,))
    inv = inventory.load(write_ckpt(tmp_path / "m", llama(layers=1), t))
    qkv = row(inv, "model.visual.blocks.N.attn.qkv")
    assert qkv.component == schema.VISION and not qkv.in_budget and qkv.geometry["bias"] is True
    assert row(inv, "model.visual.blocks.N.norm1").component == schema.VISION
    assert not [r for r in inv.by_family(schema.ATTN) if r.component == schema.VISION]


def test_tied_lm_head(tmp_path):
    t = dense_tensors(layers=1, head=False)
    inv = inventory.load(write_ckpt(tmp_path / "m", llama(layers=1, tie_word_embeddings=True), t))
    head = row(inv, "lm_head")
    assert head.family == schema.LINEAR and head.role == "lm_head" and head.in_budget
    assert head.shape == (1000, 512) and head.fmt == schema.BF16
    assert "tie_word_embeddings" in head.note


def test_unknown_tensor_is_unclassified(tmp_path):
    t = dense_tensors(layers=2)
    t["model.layers.0.mystery_mixer.thing"] = ("BF16", (7, 9))
    t["model.layers.1.mystery_mixer.thing"] = ("BF16", (7, 9))
    inv = inventory.load(write_ckpt(tmp_path / "m", llama(), t))
    u = row(inv, "model.layers.N.mystery_mixer.thing")
    assert u.family == schema.UNCLASSIFIED and u.count == 2 and u.shape == (7, 9)
    assert not u.in_budget and u.note


def test_draft_file_is_draft_component(tmp_path):
    d = write_ckpt(tmp_path / "m", llama(layers=1), dense_tensors(layers=1))
    write_ckpt(d, llama(layers=1), {"mtp.fc.weight": ("BF16", (512, 1024))}, file="mtp.safetensors")
    fc = row(inventory.load(d), "mtp.fc")
    assert fc.component == schema.DRAFT and not fc.in_budget


# ----------------------------------------------------------------- coverage


@pytest.fixture
def coverage(monkeypatch):
    pytest.importorskip("strix")
    pytest.importorskip("strix_vllm")
    monkeypatch.delenv("STRIX_DISABLE", raising=False)
    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    from arch import coverage as cov

    return cov


def by(verdicts, key, regime):
    hits = [v for v in verdicts if v.layer_key == key and v.regime in (regime, "any")]
    assert hits, (key, regime)
    return hits[0]


def qwen27b_attn(tmp_path):
    cfg = llama(heads=24, kv=4, head_dim=256, hidden=5120, layers=1)
    return inventory.load(write_ckpt(tmp_path / "q", cfg, dense_tensors(layers=1, heads=24, kv=4, head_dim=256, hidden=5120)))


def test_coverage_attention_head256_gqa6(tmp_path, coverage):
    vs = coverage.verdicts(qwen27b_attn(tmp_path))
    dec = by(vs, "model.layers.N.self_attn", "decode")
    pre = by(vs, "model.layers.N.self_attn", "prefill")
    assert dec.kernel == "attn_decode_bf16" and dec.backend == schema.HIP
    assert pre.kernel == "attn_prefill_bf16" and pre.backend == schema.HIP


def test_coverage_attention_without_row(tmp_path, coverage):
    vs = coverage.verdicts(inventory.load(write_ckpt(tmp_path / "m", llama(heads=12, kv=1, head_dim=96), dense_tensors(heads=12, kv=1, head_dim=96))))
    pre = by(vs, "model.layers.N.self_attn", "prefill")
    assert pre.kernel is None and pre.backend != schema.HIP and "head_dim=96" in pre.reason


def test_coverage_bf16_linear_off_dense_w8(tmp_path, coverage):
    vs = coverage.verdicts(inventory.load(write_ckpt(tmp_path / "m", llama(), dense_tensors())))
    dec = by(vs, "model.layers.N.mlp.down_proj", "decode")
    pre = by(vs, "model.layers.N.mlp.down_proj", "prefill")
    assert dec.backend == schema.VLLM and "dense_w8 off" in dec.reason
    assert pre.backend == schema.HIPBLASLT


def test_coverage_fp8_block(tmp_path, coverage):
    t = dense_tensors(layers=1)
    t["model.layers.0.mlp.gate_proj.weight"] = ("F8_E4M3", (1024, 512))
    t["model.layers.0.mlp.gate_proj.weight_scale_inv"] = ("F32", (8, 4))
    t["model.layers.0.mlp.up_proj.weight"] = ("F8_E4M3", (1024, 192))
    t["model.layers.0.mlp.up_proj.weight_scale_inv"] = ("F32", (8, 2))
    vs = coverage.verdicts(inventory.load(write_ckpt(tmp_path / "m", fp8_cfg_block(), t)))
    dec = by(vs, "model.layers.N.mlp.gate_proj", "decode")
    pre = by(vs, "model.layers.N.mlp.gate_proj", "prefill")
    assert (dec.op, dec.kernel, dec.backend) == ("fp8", "fp8_skinny_gemm", schema.HIP)
    assert (pre.kernel, pre.backend) == ("fp8_dequant", schema.HIPBLASLT)
    bad = by(vs, "model.layers.N.mlp.up_proj", "decode")
    assert bad.kernel is None and "K=192" in bad.reason


def test_coverage_unclassified_and_norm(tmp_path, coverage):
    t = dense_tensors(layers=1)
    t["model.layers.0.mystery_mixer.thing"] = ("BF16", (7, 9))
    vs = coverage.verdicts(inventory.load(write_ckpt(tmp_path / "m", llama(layers=1), t)))
    assert by(vs, "model.layers.N.mystery_mixer.thing", "any").backend == schema.NONE
    assert by(vs, "model.norm", "any").backend == schema.VLLM


def test_arch_notes(tmp_path, coverage):
    notes = coverage.arch_notes(qwen27b_attn(tmp_path))
    assert any(n.startswith("dense_w8 off for LlamaForCausalLM") for n in notes)


def test_coverage_inkling_linears(tmp_path, coverage):
    vs = coverage.verdicts(inkling_ckpt(tmp_path))
    dec = by(vs, "model.llm.layers.N.attn.qkvr", "decode")
    assert dec.op == "inkling2_w4_skinny" and "int4" in dec.reason
    assert "timed in" in by(vs, "model.llm.layers.N.attn.gate_attn", "any").reason
    head = by(vs, "model.llm.unembed", "decode")
    assert head.op == "dense_w8" and head.backend == schema.HIP
    assert "bare parameter" in by(vs, "model.llm.layers.N.attn.k_sconv.weight_proj", "any").reason
