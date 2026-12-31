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


# ------------------------------------------------- Raon: KDA, MLA, mHC, MXFP8


def raon_ckpt(tmp_path, hidden=256, heads=2, hd=128, e=4, inter=64):
    """Two layers, Raon-1-mini's tensor names: layer 0 RDA (KDA + write
    gate) with a dense MLP, layer 1 MLA with MXFP8 per-expert MoE."""
    cfg = {
        "architectures": ["Raon1MiniForCausalLM"], "model_type": "raon1_mini", "dtype": "bfloat16",
        "hidden_size": hidden, "num_hidden_layers": 2, "num_attention_heads": heads, "head_dim": hd,
        "vocab_size": 1000, "hidden_act": "situ", "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0, "intermediate_size": 512, "num_experts": e,
        "num_experts_per_token": 2, "moe_intermediate_size": inter, "moe_router_activation_func": "sigmoid",
        "routed_scaling_factor": 1.0, "q_lora_rank": 64, "kv_lora_rank": 64, "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 16, "v_head_dim": 32, "mla_use_nope": True, "mla_use_output_gate": True,
        "raon_mhc_streams": 4,
        "rda_config": {"num_heads": heads, "head_dim": hd, "conv_kernel_size": 4, "gate_lower_bound": -5.0,
                       "rda_layers": [1], "mla_layers": [2]},
        "quantization_config": {"quant_method": "mxfp8", "weight_block_size": [1, 32],
                                "ignored_layers": ["lm_head", "model.layers.*.self_attn*", "model.layers.*.mlp*",
                                                   "model.layers.*.moe.gate*", "model.layers.*.moe.experts$"]},
    }
    proj = heads * hd
    t = {"model.embed_tokens.weight": ("BF16", (1000, hidden)), "lm_head.weight": ("BF16", (1000, hidden)),
         "model.norm.weight": ("BF16", (hidden,))}
    for i in range(2):
        p = f"model.layers.{i}"
        t[f"{p}.input_layernorm.weight"] = ("BF16", (hidden,))
        t[f"{p}.post_attention_layernorm.weight"] = ("BF16", (hidden,))
        for site in ("self_attn", "mlp"):
            m = f"{p}.{site}_raon_mhc"
            t.update({
                f"{m}.phi_pre": ("BF16", (4, 4 * hidden)), f"{m}.phi_post": ("BF16", (4, 4 * hidden)),
                f"{m}.alpha_pre": ("BF16", ()), f"{m}.alpha_post": ("BF16", ()), f"{m}.b_pre": ("BF16", (4,)),
                f"{m}.b_post": ("BF16", (4,)), f"{m}.res.phi_z": ("BF16", (9, 4 * hidden)),
                f"{m}.res.alpha_z": ("BF16", ()), f"{m}.res.b_z": ("BF16", (9,)), f"{m}.res.eta": ("F32", ()),
            })
    a = "model.layers.0.self_attn"
    for x in ("q", "k", "v", "g"):
        t[f"{a}.{x}_proj.weight"] = ("BF16", (proj, hidden))
    for x in ("q", "k", "v"):
        t[f"{a}.{x}_conv1d.weight"] = ("BF16", (proj, 4))
    t.update({
        f"{a}.o_proj.weight": ("BF16", (hidden, proj)), f"{a}.f_a_proj.weight": ("BF16", (hd, hidden)),
        f"{a}.f_b_proj.weight": ("BF16", (proj, hd)), f"{a}.b_proj.weight": ("BF16", (heads, hidden)),
        f"{a}.rda_w_proj.weight": ("BF16", (heads, hidden)), f"{a}.A_log": ("F32", (heads,)),
        f"{a}.dt_bias": ("F32", (proj,)), f"{a}.o_norm.weight": ("BF16", (hd,)),
        "model.layers.0.mlp.gate_proj.weight": ("BF16", (512, hidden)),
        "model.layers.0.mlp.up_proj.weight": ("BF16", (512, hidden)),
        "model.layers.0.mlp.down_proj.weight": ("BF16", (hidden, 512)),
    })
    a = "model.layers.1.self_attn"
    t.update({
        f"{a}.q_a_proj.weight": ("BF16", (64, hidden)), f"{a}.q_a_layernorm.weight": ("BF16", (64,)),
        f"{a}.q_b_proj.weight": ("BF16", (heads * 48, 64)), f"{a}.kv_a_proj_with_mqa.weight": ("BF16", (80, hidden)),
        f"{a}.kv_a_layernorm.weight": ("BF16", (64,)), f"{a}.kv_b_proj.weight": ("BF16", (heads * 64, 64)),
        f"{a}.g_proj.weight": ("BF16", (heads * 32, hidden)), f"{a}.o_proj.weight": ("BF16", (hidden, heads * 32)),
    })
    m = "model.layers.1.moe"
    t[f"{m}.gate.weight"] = ("BF16", (e, hidden))
    t[f"{m}.gate.e_score_correction_bias"] = ("F32", (e,))
    t[f"{m}.reasoning_effort_steering"] = ("F32", (hidden,))
    for x in ("gate", "up", "down"):
        t[f"{m}.shared_experts.{x}_proj.weight"] = ("BF16", (hidden, inter) if x == "down" else (inter, hidden))
    for j in range(e):
        for x in ("gate", "up", "down"):
            n, k = (hidden, inter) if x == "down" else (inter, hidden)
            t[f"{m}.experts.{j}.{x}_proj.weight"] = ("F8_E4M3", (n, k))
            t[f"{m}.experts.{j}.{x}_proj.weight_scale_inv"] = ("U8", (n, k // 32))
    return inventory.load(write_ckpt(tmp_path / "raon", cfg, t))


def test_raon_rows(tmp_path):
    inv = raon_ckpt(tmp_path)
    assert not inv.by_family(schema.UNCLASSIFIED)
    kda = row(inv, "model.layers.N.self_attn@kda")
    g = kda.geometry
    assert (g["num_heads"], g["head_dim"], g["head_v_dim"], g["conv_width"], g["decay_rank"]) == (2, 128, 128, 4, 128)
    assert g["gate_lower_bound"] == -5.0 and g["write_gate"] and g["full_rank_gate"]
    assert kda.shape == (2 * 3 * 128, 4)
    mla = row(inv, "model.layers.N.self_attn@mla").geometry
    assert (mla["latent_dim"], mla["kv_lora_rank"], mla["num_heads"], mla["v_head_dim"]) == (80, 64, 2, 32)
    assert mla["nope"] and mla["output_gate"]
    assert not inv.by_family(schema.ATTN)
    for site in ("self_attn", "mlp"):
        h = row(inv, f"model.layers.N.{site}_raon_mhc")
        assert h.family == schema.MHC and h.count == 2 and h.in_budget and h.shape == (17, 1024)
        assert (h.geometry["streams"], h.geometry["hidden"]) == (4, 256)


def test_raon_mxfp8_moe(tmp_path):
    inv = raon_ckpt(tmp_path)
    moe = row(inv, "model.layers.N.moe.experts")
    g = moe.geometry
    assert moe.fmt == schema.MXFP8 and g["group_size"] == 32 and g["scale_dtype"] == "e8m0"
    assert (g["experts"], g["intermediate"], g["hidden"], g["top_k"]) == (4, 64, 256, 2)
    assert (g["gate_cap"], g["up_cap"], g["route_scale"]) == (4.0, 25.0, 1.0)
    assert g["steering_layers"] == 1 and "steering" in moe.note and "interleaved" in moe.note
    assert "quantization_config" not in (moe.note or "")
    router = row(inv, "model.layers.N.moe.gate")
    assert router.role == "router" and router.fmt == schema.BF16 and not router.note
    assert not row(inv, "model.layers.N.self_attn.q_proj").note  # ignored_layers: bf16 as configured


def test_mxfp8_linear(tmp_path):
    t = dense_tensors(layers=1)
    t["model.layers.0.mlp.gate_proj.weight"] = ("F8_E4M3", (1024, 512))
    t["model.layers.0.mlp.gate_proj.weight_scale_inv"] = ("U8", (1024, 16))
    r = row(inventory.load(write_ckpt(tmp_path / "m", llama(), t)), "model.layers.N.mlp.gate_proj")
    assert r.fmt == schema.MXFP8 and r.geometry["group_size"] == 32


# ------------------------------------------- modelopt MIXED_PRECISION (NVFP4)


def test_modelopt_mixed_nvfp4_and_fp8_ple(tmp_path):
    e, hidden, inter = 4, 128, 64
    qc = {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {"model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
                             "model.layers.0.ple.ple_embedding.ngram_embedding": {"quant_algo": "FP8"}},
        "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16},
                                      "input_activations": {"num_bits": 4, "type": "float", "group_size": 16}}},
    }
    t = dense_tensors(layers=1, hidden=hidden)
    for j in range(e):
        for x in ("gate", "up", "down"):
            n, k = (hidden, inter) if x == "down" else (inter, hidden)
            p = f"model.layers.0.mlp.experts.{j}.{x}_proj"
            t[f"{p}.weight"] = ("U8", (n, k // 2))
            t[f"{p}.weight_scale"] = ("F8_E4M3", (n, k // 16))
            t[f"{p}.weight_scale_2"] = ("F32", ())
            t[f"{p}.input_scale"] = ("F32", ())
    t["model.layers.0.mlp.gate.weight"] = ("BF16", (e, hidden))
    for sh in range(3):
        t[f"model.layers.0.ple.ple_embedding.ngram_embedding.shard_{sh}.weight"] = ("F8_E4M3", (100, 16))
    t["model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale"] = ("BF16", (1,))
    cfg = llama(layers=1, hidden_size=hidden, num_experts=e, num_experts_per_tok=2, moe_intermediate_size=inter,
                quantization_config=qc)
    inv = inventory.load(write_ckpt(tmp_path / "m", cfg, t))
    assert not inv.by_family(schema.UNCLASSIFIED)
    moe = row(inv, "model.layers.N.mlp.experts")
    assert moe.fmt == schema.NVFP4 and moe.geometry["group_size"] == 16
    assert moe.geometry["global_scale"] == "per_projection" and moe.geometry["act_quant"] == "nvfp4"
    assert "quantized_layers" not in (moe.note or "")
    ple = row(inv, "model.layers.N.ple.ple_embedding.ngram_embedding")
    assert ple.family == schema.EMBED and ple.fmt == schema.FP8_TENSOR and ple.shape == (300, 16)
    assert inv.quant["quantized_layers"] == {"NVFP4": 1, "FP8": 1}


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


def test_coverage_raon(tmp_path, coverage):
    vs = coverage.verdicts(raon_ckpt(tmp_path))
    kda = by(vs, "model.layers.N.self_attn@kda", "decode")
    assert (kda.op, kda.kernel, kda.backend) == ("raon1_kda_decode", "kda_decode_bf16", schema.HIP)
    assert "rda_value_scale" in kda.reason
    # The fake checkpoint's latent (64 + 16) is not Raon-1-mini's 512 + 64.
    mla = by(vs, "model.layers.N.self_attn@mla", "decode")
    assert mla.kernel is None and "TRITON_MLA" in mla.reason and "mla_decode: latent_dim=64" in mla.reason
    mhc = by(vs, "model.layers.N.mlp_raon_mhc", "prefill")
    assert mhc.op == "mhc" and mhc.kernel == "mhc_post_pre_bf16" and mhc.backend == schema.HIP
    pre = by(vs, "model.layers.N.moe.experts", "prefill")
    assert pre.op == "raon1_moe_prefill" and pre.kernel == "raon_moe_mxfp8_wmma"
    dec = by(vs, "model.layers.N.moe.experts", "decode")
    assert dec.op == "raon1_moe_sweep" and dec.kernel == "raon_moe_decode" and dec.backend == schema.HIP


def test_coverage_raon_mla_and_disables(tmp_path, coverage, monkeypatch):
    """Raon-1-mini's latent (512 + 64) takes mla_decode_bf16; the decode
    verdicts follow STRIX_DISABLE back to the previous paths."""
    big = raon_ckpt(tmp_path / "big")
    for layer in big.layers:
        if layer.family == schema.MLA:
            layer.geometry.update(kv_lora_rank=512, qk_rope_head_dim=64, latent_dim=576)
    mla = by(coverage.verdicts(big), "model.layers.N.self_attn@mla", "decode")
    assert (mla.op, mla.kernel, mla.backend) == ("mla_decode", "mla_decode_bf16", schema.HIP)
    monkeypatch.setenv("STRIX_DISABLE", "mla_decode,raon1_kda_decode,raon1_route")
    vs = coverage.verdicts(big)
    mla = by(vs, "model.layers.N.self_attn@mla", "decode")
    assert mla.kernel is None and "mla_decode off" in mla.reason
    kda = by(vs, "model.layers.N.self_attn@kda", "decode")
    assert kda.backend == schema.TRITON and "raon1_kda_decode off" in kda.reason
    dec = by(vs, "model.layers.N.moe.experts", "decode")
    assert dec.op == "raon1_moe" and dec.kernel is None and "raon1_route off" in dec.reason


# ------------------------------------------------------- bench helpers (CPU)


def test_host_layout_matches_the_ports_tiles():
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from arch import moe as bench_moe

    s = SimpleNamespace(e=8, top_k=3)
    tile, tokens = 4, 5
    ids = torch.tensor([[0, 1, 2], [0, 1, 7], [0, 3, 2], [0, 1, 4], [0, 5, 6]], dtype=torch.int32)
    tw = torch.rand(tokens, 3)
    rows = tokens * 3
    max_ctas = min(s.e, rows) + (rows - min(s.e, rows)) // tile
    pl = SimpleNamespace(tile=tile, max_ctas=max_ctas, rows=tile * max_ctas)
    src2dst, gammas, routed, tiles, row_token = bench_moe._host_layout(s, ids, tw, pl)
    counts = torch.bincount(ids.flatten().long(), minlength=8)
    nt = int(((counts + tile - 1) // tile).sum())
    assert int(tiles[2 * max_ctas]) == nt and int(tiles[2 * max_ctas + 2]) == rows
    assert len(set(src2dst.tolist())) == rows
    for slot, dst in enumerate(src2dst.tolist()):
        e = int(ids.flatten()[slot])
        t = dst // tile
        assert int(tiles[t]) == e and dst < int(tiles[max_ctas + t])  # the row's tile belongs to its expert
        assert int(row_token[dst]) == slot // 3 and float(gammas[dst]) == pytest.approx(float(tw.flatten()[slot]))
    assert [int(ids.flatten()[(src2dst == r).nonzero()[0, 0]]) for r in routed.tolist()] == sorted(ids.flatten().tolist())


def test_mla_budget_counts_the_bf16_row_once(tmp_path):
    """MLA's latent cache is bf16 whatever --kv-dtypes says: the budget takes
    its bf16 row for every KV dtype line, once (older runs also stored a copy
    per KV dtype)."""
    from arch import report

    inv = raon_ckpt(tmp_path)
    mla = row(inv, "model.layers.N.self_attn@mla")
    rows, depth = 1, 2048
    ts = [
        schema.Timing(mla.key, schema.MLA, rows, depth=depth, kv_dtype="bf16", strix_us=10.0),
        schema.Timing(mla.key, schema.MLA, rows, depth=depth, kv_dtype="int8_per_token_head", strix_us=10.0),
    ]
    idx = report._Index(ts)
    for kv in ("bf16", "int8_per_token_head"):
        got = idx.units(mla, rows, depth, kv)
        assert [t.kv_dtype for t in got] == ["bf16"]


def test_raon_moe_follows_the_served_batch_shape():
    """The Raon MoE rows run raon1_mini.moe_forward with the batch shape
    serving shows its gates: plain decode at 1 / 4 / 16 rows, one sequence's
    verify window at the other decode-sized rows, none above; the shape is
    set only while the call runs."""
    import types

    pytest.importorskip("torch")
    from arch import moe as bench_moe

    assert [bench_moe.raon_batch_shape(r) for r in (1, 2, 4, 8, 16, 24, 2048)] == [
        (1, 1), (1, 2), (4, 1), (1, 8), (16, 1), None, None,
    ]
    p = types.ModuleType("fake_raon1_mini")
    p.decode_shape = lambda: None
    run = bench_moe._with_shape(p, (1, 4), lambda: p.decode_shape())
    assert run() == (1, 4) and p.decode_shape() is None
    del p.decode_shape  # an image whose plugin predates decode_shape
    assert bench_moe._with_shape(p, (2, 1), lambda: p.decode_shape())() == (2, 1)
    assert not hasattr(p, "decode_shape")


def test_raon_served_path_gates(monkeypatch):
    """bench/arch/raon.py times the plugin's served Raon paths (MLA decode,
    RDA decode / verify, the write-gate scale) and names why it does not."""
    pytest.importorskip("torch")
    pytest.importorskip("strix_vllm")
    from arch import raon

    monkeypatch.delenv("STRIX_ENABLE", raising=False)
    kda = raon._Kda(h=2, dk=128, dv=128, width=4, lower_bound=-5.0, write_gate=True)
    mla = raon._Mla(heads=40, kv_lora=64, rope=16, nope=32, vd=32)
    monkeypatch.setenv("STRIX_DISABLE", "raon1_kda_decode,mla_decode,raon1_rda_vscale")
    assert raon._kda_decode_op(kda, 1) == (None, "raon1_kda_decode off")
    assert raon._mla_decode_plugin(mla, 1) == (None, "mla_decode off")
    assert raon._rda_vscale_plugin("decode")[0] is None
    monkeypatch.delenv("STRIX_DISABLE")
    assert "<= 8 positions" in raon._kda_decode_op(kda, 9)[1]
    assert "head 128" in raon._kda_decode_op(raon._Kda(2, 64, 64, 4, -5.0, True), 1)[1]
    got, why = raon._mla_decode_plugin(mla, 4)
    assert got is None and why.startswith("mla_decode: latent_dim=64")


def test_nemotron_h_hybrid_inventory(tmp_path):
    """NemotronH's backbone layout: Mamba2, non-gated MoE and attention."""
    hidden, heads, kv, head_dim = 256, 4, 1, 64
    mamba_heads, mamba_head_dim, n_groups, state = 4, 64, 2, 16
    mamba_intermediate = mamba_heads * mamba_head_dim
    conv_channels = mamba_intermediate + 2 * n_groups * state
    in_proj_n = 2 * 128 + 2 * mamba_intermediate + 2 * n_groups * state + mamba_heads
    experts, moe_intermediate, shared_intermediate = 4, 128, 256
    cfg = {
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "hidden_size": hidden,
        "num_hidden_layers": 3,
        "num_attention_heads": heads,
        "num_key_value_heads": kv,
        "head_dim": head_dim,
        "intermediate_size": 128,
        "moe_intermediate_size": moe_intermediate,
        "moe_shared_expert_intermediate_size": shared_intermediate,
        "n_routed_experts": experts,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "n_groups": n_groups,
        "topk_group": 1,
        "mamba_num_heads": mamba_heads,
        "mamba_head_dim": mamba_head_dim,
        "ssm_state_size": state,
        "conv_kernel": 4,
        "mlp_hidden_act": "relu2",
        "hybrid_override_pattern": "ME*",
        "vocab_size": 1000,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": False,
    }
    t = {
        "backbone.embeddings.weight": ("BF16", (1000, hidden)),
        "backbone.norm_f.weight": ("BF16", (hidden,)),
        "lm_head.weight": ("BF16", (1000, hidden)),
    }
    for i, kind in enumerate("ME*"):
        p = f"backbone.layers.{i}"
        t[f"{p}.norm.weight"] = ("BF16", (hidden,))
        if kind == "M":
            t.update({
                f"{p}.mixer.in_proj.weight": ("BF16", (in_proj_n, hidden)),
                f"{p}.mixer.out_proj.weight": ("BF16", (hidden, mamba_intermediate)),
                f"{p}.mixer.conv1d.weight": ("BF16", (conv_channels, 1, 4)),
                f"{p}.mixer.conv1d.bias": ("BF16", (conv_channels,)),
                f"{p}.mixer.norm.weight": ("BF16", (mamba_intermediate,)),
                f"{p}.mixer.A_log": ("BF16", (mamba_heads,)),
                f"{p}.mixer.D": ("BF16", (mamba_heads,)),
                f"{p}.mixer.dt_bias": ("BF16", (mamba_heads,)),
            })
        elif kind == "E":
            t.update({
                f"{p}.mixer.gate.weight": ("BF16", (experts, hidden)),
                f"{p}.mixer.gate.e_score_correction_bias": ("F32", (experts,)),
                f"{p}.mixer.shared_experts.up_proj.weight": ("BF16", (shared_intermediate, hidden)),
                f"{p}.mixer.shared_experts.down_proj.weight": ("BF16", (hidden, shared_intermediate)),
            })
            for e in range(experts):
                t[f"{p}.mixer.experts.{e}.up_proj.weight"] = ("BF16", (moe_intermediate, hidden))
                t[f"{p}.mixer.experts.{e}.down_proj.weight"] = ("BF16", (hidden, moe_intermediate))
        else:
            t.update({
                f"{p}.mixer.q_proj.weight": ("BF16", (heads * head_dim, hidden)),
                f"{p}.mixer.k_proj.weight": ("BF16", (kv * head_dim, hidden)),
                f"{p}.mixer.v_proj.weight": ("BF16", (kv * head_dim, hidden)),
                f"{p}.mixer.o_proj.weight": ("BF16", (hidden, heads * head_dim)),
            })
    inv = inventory.load(write_ckpt(tmp_path / "nemotron-h", cfg, t))
    assert not inv.by_family(schema.UNCLASSIFIED), [r.key for r in inv.by_family(schema.UNCLASSIFIED)]

    mamba = row(inv, "backbone.layers.N.mixer@mamba")
    assert mamba.family == schema.MAMBA and mamba.count == 1
    g = mamba.geometry
    assert (g["hidden"], g["intermediate"], g["num_heads"], g["head_dim"]) == (256, 256, 4, 64)
    assert (g["num_groups"], g["state_size"], g["conv_width"], g["conv_channels"]) == (2, 16, 4, 320)
    assert g["in_proj"] == in_proj_n and g["skip"] and g["dt_bias"]
    assert row(inv, "backbone.layers.N.mixer.in_proj").role == "mamba.in_proj"
    assert row(inv, "backbone.embeddings").family == schema.EMBED

    moe = row(inv, "backbone.layers.N.mixer.experts")
    assert moe.family == schema.MOE and moe.geometry["experts"] == 4
    assert moe.geometry["top_k"] == 2 and moe.geometry["gated"] is False
    assert moe.geometry["activation"] == "relu2_no_mul"
    assert not any(r.role == "router" for r in inv.layers)

    attn = row(inv, "backbone.layers.N.mixer@full_attention")
    assert attn.family == schema.ATTN and attn.count == 1
    assert (attn.geometry["num_heads"], attn.geometry["num_kv_heads"], attn.geometry["gqa"]) == (4, 1, 4)
    assert attn.geometry["head_dim"] == head_dim and attn.geometry["hybrid_gdn"] is True

    from arch import coverage
    env = coverage._Env(inv)
    assert env.ready
    moe_v = coverage._moe(moe, env)
    assert all(v.backend == schema.HIP and v.kernel == "moe_gemm_bf16" for v in moe_v)
    mamba_v = coverage._mamba(mamba, env)
    assert all(v.backend == schema.HIP for v in mamba_v)
    assert {v.kernel for v in mamba_v} == {"mamba_selective_scan_update", "mamba_chunk_scan"}
