# SPDX-License-Identifier: GPL-3.0-only
"""Checkpoint folder -> Inventory: every layer a model uses, with its shape,
quant format and count (stdlib only, CPU).

Reads `config.json` and the JSON header of every top-level `*.safetensors`
(8-byte little-endian length, then the header); weight data is never read.
Extra files next to the shards are included: `mtp.safetensors` /
`model_mtp.safetensors` hold the MTP or draft head (component "draft").
Subfolders are not searched: none of the checkpoints keeps weights in one.

How a tensor becomes a row:

1. Its name is collapsed (`layers.12.` -> `layers.N.`, `shard_7` ->
   `shard_N`) and matched against RULES, top to bottom; the first match gives
   its kind (linear, moe, a part of an attention / GDN / QSA / Inkling layer,
   conv, norm, embed) and its role. A tensor no rule matches becomes an
   "unclassified" row, grouped by (collapsed name, dtype, shape).
2. Kind builders turn the matched tensors into Layer rows: linears by module
   (format from the weight dtype and its companion tensors), MoE by block,
   attention / GDN / QSA / Inkling per layer instance with geometry from the
   tensor shapes first and config.json second.
3. Instances with the same role, shape and format share one row and are
   counted. Keys that would repeat get the layer type, format or shape
   appended after "@".

Run (prints the rows):

    cd bench && python3 -m arch.inventory /mnt/8tb-usb/models/Qwen3.8-27B-FP8
"""

from __future__ import annotations

import json
import math
import re
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

from .schema import (
    ATTN,
    AUDIO,
    BF16,
    CONV,
    DRAFT,
    EMBED,
    FAMILY_ORDER,
    FP8_BLOCK,
    FP8_CHANNEL,
    FP8_TENSOR,
    FP32,
    GDN,
    INKLING,
    INT4,
    INT8,
    KDA,
    LINEAR,
    MHC,
    MLA,
    MAMBA,
    MOE,
    MXFP4,
    MXFP8,
    NORM,
    NVFP4,
    QSA,
    TEXT,
    UNCLASSIFIED,
    UNKNOWN_FMT,
    VISION,
    Inventory,
    Layer,
)

FP16 = "fp16"  # a weight stored and served as float16 (not a schema constant)

# A safetensors header above this is not a header (corrupt or not safetensors).
MAX_HEADER_BYTES = 256 << 20

# Files whose tensors are an MTP / draft head stored with the target.
DRAFT_FILES = ("mtp.safetensors", "model_mtp.safetensors")
# architectures[0] of a checkpoint that is itself a draft model.
DRAFT_ARCH = re.compile(r"DFlash|DSpark|Draft|Assistant|Eagle|Medusa", re.I)

# Name collapsing: (pattern, replacement), applied in order.
COLLAPSE = (
    (re.compile(r"(?<=\.)\d+(?=\.|$)"), "N"),
    (re.compile(r"(?<=shard_)\d+"), "N"),
)
# The first layer index in a name: "<stack>.layers.<idx>."
LAYER_INDEX = re.compile(r"(?:^|\.)(?:layers|blocks|layer)\.(\d+)\.")

# Component by name, first match wins; everything else is text (or draft by
# file / architecture).
COMPONENT_RULES = (
    (
        re.compile(
            r"(?:^|\.)(?:visual|vision_tower|vision_model|vision_adapter|"
            r"vision_projection|embed_vision|merger|multi_modal_projector|"
            r"mm_projector|resampler|vpm)(?:\.|$)"
        ),
        VISION,
    ),
    (re.compile(r"(?:^|\.)(?:audio_tower|audio_model|embed_audio|apm)(?:\.|$)"), AUDIO),
    (re.compile(r"^(?:model\.)?(?:mtp|nextn)\."), DRAFT),
)

# Parameters a linear module carries next to (or instead of) its weight.
_P = (
    r"(?P<param>weight|weight_packed|weight_scale|weight_scale_inv|weight_shape|"
    r"weight_zero_point|weight_g_idx|input_scale|weight_scale_2|"
    r"weight_global_scale|input_global_scale|bias)"
)

# The pattern table. One row per pattern: (regex over the collapsed tensor
# name, kind, role). `unit` names the module a tensor belongs to (tensors of
# one unit instance are read together); `param` is the tensor's role in it
# (default "weight"). `role` may use the named groups. First match wins.
RULES: list[tuple[str, str, str]] = [
    # ---- MoE experts: per expert (LFM2.5, FP8 / int checkpoints)
    (
        rf"(?P<unit>.+\.experts)\.N\.(?P<proj>gate_proj|up_proj|down_proj|w1|w2|w3)\.{_P}",
        "moe",
        "experts",
    ),
    # stacked HF layout (Qwen3.5-MoE, gemma-4 bf16): gate_up_proj [E, 2I, H]
    (r"(?P<unit>.+\.experts)\.(?P<proj>gate_up_proj|down_proj)(?P<param>_bias|_scale|_scale_inv|)$", "moe", "experts"),
    # fused-MoE layout (Inkling 2): w13_weight [E, 2I, K'] + scales
    (
        r"(?P<unit>.+\.experts)\.(?P<proj>w13|w2|w1|w3)_(?P<param>weight|weight_scale|weight_amax|"
        r"weight_outer_scale_denominator|weight_scale_2|bias)$",
        "moe",
        "experts",
    ),
    # NemotronH's router is a GateLinear inside the MoE block, not a dense
    # projection. Keep its weight and correction bias on the MoE row.
    (rf"(?P<unit>.+\.mixer\.gate)\.{_P}$", "moe_part", "router"),
    # router linears and routing parameters (attached to the layer's MoE row)
    (rf"(?P<unit>.+\.(?:mlp|feed_forward|block_sparse_moe|moe)\.gate)\.{_P}$", "linear", "router"),
    (rf"(?P<unit>.+\.router\.proj)\.{_P}$", "linear", "router"),
    (r".+\.(?:expert_bias|e_score_correction_bias|router\.scale|router\.per_expert_scale)$", "moe_part", "routing"),
    (rf"(?P<unit>.+\.shared_expert_gate)\.{_P}$", "linear", "shared_expert_gate"),
    # Raon: reasoning-effort steering vector added to the MoE output (fp32 [hidden])
    (r".+\.(?:moe|mlp)\.reasoning_effort_steering$", "moe_part", "steering"),
    # ---- multi-stream hyper-connection sites (Raon_mHC): one site per
    # attention / MLP branch, selector rows phi_pre | phi_post | res.phi_z
    (
        r"(?P<unit>.+\.(?P<site>[A-Za-z0-9_]+?)_(?:raon_)?mhc)\.(?P<param>phi_pre|phi_post|alpha_pre|alpha_post|"
        r"b_pre|b_post|res\.phi_z|res\.alpha_z|res\.b_z|res\.eta)$",
        "mhc",
        "{site}",
    ),
    # ---- QSA indexer (Qwen4Exp)
    (rf"(?P<unit>.+\.indexer\.(?P<proj>index_qk_proj|wq_b|wk|weights_proj))\.{_P}$", "linear", "indexer.{proj}"),
    (r".+\.indexer\.(?:k_layernorm|q_layernorm|k_norm|q_norm)\.(?:weight|bias)$", "qsa_part", "indexer_norm"),
    # ---- Inkling 2 attention internals
    (r".+\.attn\.(?:q_l2_clip|rel_l2_clip)\.scale$", "inkling_part", "clip"),
    (r".+\.attn\.rel_logits_proj\.proj$", "inkling_part", "rel_logits_proj"),
    (r"(?P<unit>.+\.attn\.(?P<which>k_sconv|v_sconv)\.weight_proj)$", "linear", "{which}.weight_proj"),
    (r"(?P<unit>.+\.attn\.(?P<which>k_sconv|v_sconv))\.(?P<param>weight|static_w)$", "inkling_kvconv", "{which}"),
    (
        r"(?P<unit>.+\.controllers\.(?P<which>attn|k|v|mlp))\.(?P<param>down_weight|gain_weight|forget_weight)$",
        "inkling_ctrl",
        "loop_controllers",
    ),
    (r"(?:^|.+\.)attn_res\.(?:attn_queries\.N|mlp_queries\.N|output_query)$", "inkling_param", "attn_res"),
    (r"(?:^|.+\.)middle_cycle_cross_pass_(?:kv_)?queries$", "inkling_param", "cross_pass_queries"),
    (r"(?P<unit>.+\.(?P<which>attn_sconv|mlp_sconv))\.(?P<param>weight|bias)$", "conv", "{which}"),
    # ---- Kimi delta attention (KDA; Raon RDA) parameters: q/k/v short convs,
    # per-head A_log, per-channel dt_bias (the projections are linear rows)
    (r".+\.(?:self_attn|attn|attention)\.(?P<which>q_conv1d|k_conv1d|v_conv1d)\.(?:weight|bias)$", "kda_part", "kda.{which}"),
    (r".+\.(?:self_attn|attn|attention)\.(?P<which>A_log|dt_bias)$", "kda_part", "kda.{which}"),
    # ---- NemotronH Mamba2 mixer. Its projections remain ordinary linear
    # rows; the recurrent/state tensors are grouped into a Mamba row below.
    (
        rf"(?P<unit>.+\.mixer\.(?P<proj>in_proj|out_proj))\.{_P}$",
        "linear",
        "mamba.{proj}",
    ),
    (
        r".+\.mixer\.(?P<which>conv1d\.weight|conv1d\.bias|A_log|D|dt_bias|norm\.weight)$",
        "mamba_part",
        "mamba.{which}",
    ),
    # ---- attention projections (linear rows; the attention row reads them)
    (
        rf"(?P<unit>.+\.(?:self_attn|attn|attention|mixer)\.(?P<proj>q_proj|k_proj|v_proj|o_proj|out_proj|"
        rf"qkv_proj|qkv|proj|gate_proj|k_proj_ctx|v_proj_ctx|wq_du|wk_dv|wv_dv|wo_ud|wr_du|gate_attn|"
        rf"attn_sink_proj|query_key_value|dense|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj)(?:\.linear)?)\.{_P}$",
        "linear",
        "{proj}",
    ),
    (
        r".+\.(?:self_attn|attn|attention)\.(?P<which>q_norm|k_norm|q_layernorm|k_layernorm|k_norm_ctx)\.(?:weight|bias)$",
        "attn_part",
        "{which}",
    ),
    (r".+\.(?:self_attn|attn|attention)\.(?:softmax_offset|sinks)$", "attn_part", "sinks"),
    # ---- GDN (Qwen3.5 / Qwen4Exp linear_attn)
    (
        rf"(?P<unit>.+\.linear_attn\.(?P<proj>in_proj_qkvz|in_proj_ba|in_proj_qkv|in_proj_z|"
        rf"in_proj_a|in_proj_b|out_proj))\.{_P}$",
        "linear",
        "linear_attn.{proj}",
    ),
    (r".+\.linear_attn\.(?P<which>conv1d\.weight|conv1d\.bias|A_log|dt_bias|norm\.weight)$", "gdn_part", "{which}"),
    # ---- LFM2.5 short-conv operator
    (rf"(?P<unit>.+\.conv\.(?P<proj>in_proj|out_proj))\.{_P}$", "linear", "conv.{proj}"),
    (r"(?P<unit>.+\.conv\.conv)\.(?P<param>weight|bias)$", "conv", "conv"),
    # ---- Qwen4Exp per-layer embedding (PLE) and hyper-connections
    (rf"(?P<unit>.+\.ple\.(?P<proj>key_proj|value_proj|query_proj))\.{_P}$", "linear", "ple.{proj}"),
    (r"(?P<unit>.+\.ple\.conv1d)\.(?P<param>weight|bias)$", "conv", "ple.conv1d"),
    (
        r"(?P<unit>.+\.ple\.ple_embedding\.ngram_embedding)\.(?:shard_N\.)?(?P<param>weight|weight_scale|input_scale)$",
        "qembed",
        "ple.ngram_embedding",
    ),
    (r".+\.ple\.ple_embedding\.(?:layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes)$", "embed", "ple.ngram_index"),
    (
        rf"(?P<unit>.+\.(?P<mod>hyper_connection_mixer|attn_hyper_connection|mlp_hyper_connection)\."
        rf"(?P<proj>input_mix_weight_down|input_mix_weight_up|block_inject_weight))\.{_P}$",
        "linear",
        "{mod}.{proj}",
    ),
    # ---- draft models: DFlash 2 grouped conv and candidate selector
    (r"(?P<unit>.+\.(?P<which>attention_conv|mlp_conv))\.(?P<param>base_kernel)$", "conv", "{which}"),
    (rf"(?P<unit>.+\.(?P<which>attention_conv|mlp_conv)\.kernel_projection)\.{_P}$", "linear", "{which}.kernel_projection"),
    (rf"(?P<unit>(?:.+\.)?candidate_selector\.hidden_projection)\.{_P}$", "linear", "candidate_selector.hidden_projection"),
    (r"(?:^|.+\.)candidate_selector\.(?P<which>predecessor_codebook|successor_codebook)$", "embed", "{which}"),
    # DSpark Markov head: w1 is an embedding of the last token, w2 an LM head
    (r"(?:^|.+\.)markov_head\.markov_w1\.weight$", "embed", "markov_w1"),
    (rf"(?P<unit>(?:.+\.)?markov_head\.(?P<proj>markov_w2|hidden_out|rnn_proj))\.{_P}$", "linear", "markov_head.{proj}"),
    (rf"(?P<unit>(?:.+\.)?confidence_head\.proj)\.{_P}$", "linear", "confidence_head"),
    (rf"(?P<unit>(?:.+\.)?(?P<proj>fc|fc_embedding|fc_hidden))\.{_P}$", "linear", "{proj}"),
    (r"(?:^|.+\.)mask_embed$", "embed", "mask_embed"),
    (r"(?:^|.+\.)fuse_weight$", "norm", "fuse_weight"),
    # ---- dense MLP
    (
        rf"(?P<unit>.+\.(?P<mod>mlp|feed_forward|ffn|shared_expert|shared_experts)\.(?P<proj>gate_proj|up_proj|"
        rf"down_proj|gate_up_proj|w1|w2|w3|fc1|fc2|linear_fc1|linear_fc2|linear_1|linear_2|c_fc|c_proj)"
        rf"(?:\.linear)?)\.{_P}$",
        "linear",
        "{mod}.{proj}",
    ),
    # ---- embeddings, LM head
    (
        r"(?:^|.+\.)(?P<which>embed_tokens|embeddings|embed|wte|word_embeddings|tok_embeddings|position_embedding|"
        r"pos_embed|position_embedding_table|class_embedding|cls_position_embedding|cls_token)(?:\.weight)?$",
        "embed",
        "{which}",
    ),
    (r"(?:^|.+\.)(?:patch_embed\.proj|patch_embedding)\.(?:weight|bias)$", "embed", "patch_embed"),
    (rf"^(?P<unit>(?:.+\.)?(?:lm_head|unembed))\.{_P}$", "linear", "lm_head"),
    # ---- norms and per-layer scalars
    (r"(?:^|.+\.)(?P<which>[A-Za-z0-9_]*norm[A-Za-z0-9_]*|ln_[A-Za-z0-9_]+|ln\d*)\.(?:weight|bias)$", "norm", "{which}"),
    (r"(?:^|.+\.)(?P<which>layer_scalar|std_bias|std_scale|ls_\d+\.gamma|layer_scale)$", "norm", "{which}"),
    # ---- any other projection-named 2-D module
    (
        rf"(?P<unit>(?:.+\.)?(?P<proj>[A-Za-z0-9_]*(?:proj|projection|fc\d*|linear(?:_\d+)?|dense)(?:_in|_out)?))\.{_P}$",
        "linear",
        "{proj}",
    ),
]
_RULES = [(re.compile(p), kind, role) for p, kind, role in RULES]

# safetensors dtype -> bytes per element (nbytes fallback without offsets).
DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2,
    "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
}
_FLOAT = {"BF16": BF16, "F16": FP16, "F32": FP32}
_SCALE_DTYPE = {
    "BF16": "bf16", "F16": "fp16", "F32": "fp32", "U8": "e8m0",
    "F8_E8M0": "e8m0", "F8_E4M3": "fp8_e4m3",
}
# config hidden_act / hidden_activation -> registry activation name
ACTIVATIONS = {
    "silu": "silu", "swish": "silu", "gelu_pytorch_tanh": "gelu_tanh",
    "gelu_tanh": "gelu_tanh", "gelu": "gelu",
}
# config key aliases resolved into Inventory.text_config
ALIASES = {
    "num_experts": ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"),
    "num_experts_per_tok": ("num_experts_per_tok", "top_k_experts", "moe_top_k", "num_experts_per_token"),
    "sliding_window": ("sliding_window", "sliding_window_size"),
}
SLIDING = ("sliding_attention", "sliding", "local", "local_attention")
# Expert activation of models whose config does not state it:
# model_type -> (activation, where it comes from).
DEFAULT_ACTIVATION = {
    "lfm2_moe": ("silu", "activation not in config; vLLM's Lfm2Moe uses SiluAndMul (SwiGLU)"),
    "nemotron_h": ("relu2_no_mul", "activation not in config; vLLM's NemotronH uses non-gated ReLU²"),
}


# ------------------------------------------------------------------ headers


def _read_header(f: Path) -> dict[str, Any]:
    with f.open("rb") as fh:
        raw = fh.read(8)
        if len(raw) < 8:
            raise ValueError(f"{f}: shorter than a safetensors header")
        (n,) = struct.unpack("<Q", raw)
        if n > MAX_HEADER_BYTES:
            raise ValueError(f"{f}: header length {n} is not a safetensors header")
        return json.loads(fh.read(n))


def _files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = sorted(path.glob("*.safetensors"))
    if not files:
        nested = sorted({p.parent.name for p in path.glob("*/*.safetensors")})
        hint = f"; subfolders with weights: {nested}" if nested else ""
        raise ValueError(f"{path}: no *.safetensors at the top level{hint}")
    return files


def _scan(path: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    tensors: dict[str, dict[str, Any]] = {}
    notes: list[str] = []
    dups = 0
    for f in _files(path):
        for name, info in _read_header(f).items():
            if name == "__metadata__":
                continue
            if name in tensors:
                dups += 1
                continue
            shape = [int(x) for x in info.get("shape", [])]
            off = info.get("data_offsets")
            if off and len(off) == 2:
                nbytes = int(off[1]) - int(off[0])
            else:
                nbytes = math.prod(shape) * DTYPE_BYTES.get(info.get("dtype"), 0)
            tensors[name] = {
                "dtype": info.get("dtype"),
                "shape": shape,
                "nbytes": nbytes,
                "file": f.name,
            }
    if dups:
        notes.append(f"{dups} tensor names appear in more than one file; the first file's copy is used")
    return tensors, notes


def read_headers(path: str | Path) -> dict[str, dict[str, Any]]:
    """Tensor name -> {"dtype", "shape", "nbytes", "file"} for a checkpoint
    folder (every top-level *.safetensors) or one safetensors file."""
    return _scan(Path(path))[0]


def _index_notes(path: Path, tensors: dict[str, Any]) -> list[str]:
    ix = path / "model.safetensors.index.json" if path.is_dir() else None
    if ix is None or not ix.exists():
        return []
    try:
        wmap = json.loads(ix.read_text()).get("weight_map", {})
    except (OSError, ValueError) as e:
        return [f"model.safetensors.index.json unreadable: {e}"]
    missing = [n for n in wmap if n not in tensors]
    if not missing:
        return []
    files = sorted({wmap[n] for n in missing if not (path / wmap[n]).exists()})
    return [
        f"{len(missing)} of {len(wmap)} tensors in model.safetensors.index.json are not on disk"
        + (f" (missing files: {', '.join(files)})" if files else "")
    ]


# ------------------------------------------------------------------- config


def _load_config(path: Path) -> dict[str, Any]:
    f = (path if path.is_dir() else path.parent) / "config.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _text_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """The text model's config: text_config / llm_config when nested."""
    for key in ("text_config", "llm_config", "language_config"):
        if isinstance(cfg.get(key), dict):
            return cfg[key]
    return cfg


def _resolve_text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    t = _text_cfg(cfg)
    out = {
        k: v
        for k, v in t.items()
        if not isinstance(v, dict) or k in ("rope_parameters", "loop_config", "mtp", "dflash_config")
    }
    out.pop("quantization_config", None)
    for key in ("tie_word_embeddings", "dtype", "torch_dtype", "dflash_config", "block_size"):
        if key not in out and key in cfg:
            out[key] = cfg[key]
    for canon, names in ALIASES.items():
        if out.get(canon) is None:
            for n in names:
                if t.get(n) is not None:
                    out[canon] = t[n]
                    break
    act = t.get("hidden_act", t.get("hidden_activation"))
    if act is not None:
        out["activation"] = ACTIVATIONS.get(act, act)
    out["model_dtype"] = (
        t.get("dtype") or t.get("torch_dtype") or cfg.get("dtype") or cfg.get("torch_dtype") or "bfloat16"
    )
    return out


def _reduce_quant(qc: dict[str, Any] | None) -> dict[str, Any]:
    if not qc:
        return {}
    out: dict[str, Any] = {"quant_method": qc.get("quant_method")}
    for k in ("format", "quant_algo", "weight_block_size", "activation_scheme", "fmt", "recipe", "activations"):
        if qc.get(k) is not None:
            out[k] = qc[k]
    groups = qc.get("config_groups") or {}
    keys = ("num_bits", "type", "strategy", "group_size", "symmetric", "block_structure")
    weights = [{k: (g.get("weights") or {}).get(k) for k in keys} for g in groups.values() if g.get("weights")]
    if weights:
        out["weights"] = weights
    acts = [g.get("input_activations") for g in groups.values() if g.get("input_activations")]
    if acts:
        out["input_activations"] = {k: acts[0].get(k) for k in ("num_bits", "type", "strategy", "dynamic", "group_size")}
    gq = qc.get("global_quant_config") or {}
    if gq.get("weight"):
        w = gq["weight"]
        out["weights"] = [
            {"dtype": w.get("dtype"), "group_size": w.get("group_size"), "scale_format": w.get("scale_format"),
             "symmetric": w.get("symmetric"), "qscheme": w.get("qscheme")}
        ]
    if gq.get("input_tensors"):
        out["input_activations"] = {k: gq["input_tensors"].get(k) for k in ("dtype", "group_size", "is_dynamic")}
    for k in ("ignore", "exclude", "modules_to_not_convert", "ignored_layers"):
        if qc.get(k):
            out["unquantized_modules"] = len(qc[k])
    layers = qc.get("quantized_layers")
    if isinstance(layers, dict) and layers:
        # modelopt MIXED_PRECISION: the algorithm per module
        algos: dict[str, int] = defaultdict(int)
        for v in layers.values():
            algos[str((v or {}).get("quant_algo"))] += 1
        out["quantized_layers"] = dict(algos)
    return out


# modelopt quant_algo -> the format its tensors decode to
MODELOPT_ALGOS = {
    "NVFP4": NVFP4,
    "FP8": FP8_TENSOR,
    "FP8_BLOCK_SCALES": FP8_BLOCK,
    "FP8_PB_WO": FP8_BLOCK,
    "MXFP8": MXFP8,
}


def _modelopt_fmt(module: str, qc: dict[str, Any]) -> tuple[bool, str | None]:
    """(listed, format) of `module` in a modelopt MIXED_PRECISION
    `quantized_layers` table: listed False when the table does not cover
    the checkpoint (no table), format None for a module it leaves out."""
    layers = qc.get("quantized_layers")
    if not isinstance(layers, dict) or not layers:
        return False, None
    for key, v in layers.items():
        if module == key or module.startswith(key + "."):
            algo = str((v or {}).get("quant_algo"))
            return True, MODELOPT_ALGOS.get(algo, algo.lower())
    return True, None


def _ct_module_weights(qc: dict[str, Any], module: str | None) -> dict[str, Any] | None:
    """The config_groups weights a compressed-tensors module resolves to.

    Explicit targets (exact names or `re:` regexes) win per module; a module
    no group names explicitly falls back to the class-name default group
    (targets like ["Linear"]) or the first group. None when `module` is None
    or the config has no groups (callers keep their first-group fallback).
    """
    groups = (qc or {}).get("config_groups") or {}
    if not module or not groups:
        return None

    def matches(target: str) -> bool:
        if target.startswith("re:"):
            return re.match(target[3:], module) is not None
        return target == module

    fallback = None
    for g in groups.values():
        targets = g.get("targets") or []
        weights = g.get("weights") or {}
        if not weights:
            continue
        if any(matches(t) for t in targets):
            return weights
        if fallback is None and all("." not in t and not t.startswith("re:") for t in targets):
            fallback = weights  # class-name default group, e.g. targets ["Linear"]
    return fallback or next((g.get("weights") or {} for g in groups.values() if g.get("weights")), None)


def _expected_fmt(qc: dict[str, Any], family: str, module: str | None = None) -> str | None:
    """The format quantization_config gives a quantized linear / MoE weight."""
    method = (qc or {}).get("quant_method")
    if method == "compressed-tensors":
        w = _ct_module_weights(qc, module)
        if w:
            if w.get("type") == "float" and w.get("num_bits") == 8:
                return {"block": FP8_BLOCK, "channel": FP8_CHANNEL}.get(w.get("strategy"))
            if w.get("type") == "int":
                return {4: INT4, 8: INT8}.get(w.get("num_bits"))
        for g in (qc.get("config_groups") or {}).values():
            w = g.get("weights") or {}
            if w.get("type") == "float" and w.get("num_bits") == 8:
                return {"block": FP8_BLOCK, "channel": FP8_CHANNEL}.get(w.get("strategy"))
            if w.get("type") == "int":
                return {4: INT4, 8: INT8}.get(w.get("num_bits"))
    elif method == "fp8":
        return FP8_BLOCK if qc.get("weight_block_size") else None
    elif method == "quark":
        dt = ((qc.get("global_quant_config") or {}).get("weight") or {}).get("dtype")
        return {"fp4": MXFP4, "int4": INT4, "int8": INT8}.get(dt)
    elif method == "modelopt":
        # modelopt NVFP4 checkpoints quantize the experts; which linears it
        # covers is in hf_quant_config.json, not here. MIXED_PRECISION lists
        # its modules in quantized_layers (_modelopt_fmt).
        return NVFP4 if family == MOE and qc.get("quant_algo") == "NVFP4" else None
    elif method == "mxfp8":
        # Raon: e4m3 + e8m0 [1, 32] blocks; ignored_layers lists the bf16 modules
        return MXFP8
    elif method == "dgpp_mixed":
        return FP8_BLOCK if family == MOE and qc.get("recipe") == "fp8" else None
    return None


def _ignored(module: str, qc: dict[str, Any]) -> bool:
    """Whether quantization_config leaves `module` unquantized."""
    for entry in qc.get("ignore") or qc.get("exclude") or qc.get("ignored_layers") or []:
        if entry.startswith("re:"):
            if re.match(entry[3:], module):
                return True
        elif module == entry or module.endswith("." + entry) or re.fullmatch(entry.replace(".", r"\.").replace("*", ".*"), module):
            return True
    return any(
        module == m or module.startswith(m + ".") or module.endswith("." + m)
        for m in qc.get("modules_to_not_convert") or []
    )


def _bits(qc: dict[str, Any]) -> int | None:
    for g in (qc.get("config_groups") or {}).values():
        b = (g.get("weights") or {}).get("num_bits")
        if b:
            return int(b)
    return None


def _cfg_group(qc: dict[str, Any]) -> int | None:
    for g in (qc.get("config_groups") or {}).values():
        w = g.get("weights") or {}
        if w.get("strategy") == "group":
            return w.get("group_size")
        if w.get("strategy") == "channel":
            return 0
    gq = ((qc.get("global_quant_config") or {}).get("weight")) or {}
    return gq.get("group_size")


def _symmetric(qc: dict[str, Any]) -> bool | None:
    """quantization_config's weight `symmetric`, None when it does not say."""
    for g in (qc.get("config_groups") or {}).values():
        sym = (g.get("weights") or {}).get("symmetric")
        if sym is not None:
            return bool(sym)
    sym = ((qc.get("global_quant_config") or {}).get("weight") or {}).get("symmetric")
    return None if sym is None else bool(sym)


def _int8_scheme(qc: dict[str, Any]) -> str | None:
    """"w8a8" when quantization_config quantizes the activations too, "w8a16"
    when it gives weights only, None when it does not say."""
    groups = qc.get("config_groups")
    if groups:
        return "w8a8" if any(g.get("input_activations") for g in groups.values()) else "w8a16"
    gq = qc.get("global_quant_config")
    if gq:
        return "w8a8" if gq.get("input_tensors") else "w8a16"
    return None


# ------------------------------------------------------------------ tensors


class _T:
    """One tensor with the facts the builders need."""

    __slots__ = ("name", "dtype", "shape", "nbytes", "file", "collapsed", "component", "stack", "idx")

    def __init__(self, name: str, info: dict[str, Any], component: str):
        self.name = name
        self.dtype = info["dtype"]
        self.shape = tuple(info["shape"])
        self.nbytes = info["nbytes"]
        self.file = info["file"]
        c = name
        for pat, rep in COLLAPSE:
            c = pat.sub(rep, c)
        self.collapsed = c
        self.component = component
        m = LAYER_INDEX.search(name)
        self.stack = name[: m.start()] if m else None
        self.idx = int(m.group(1)) if m else None


def _component(name: str, file: str, draft_ckpt: bool) -> str:
    for pat, comp in COMPONENT_RULES:
        if pat.search(name):
            return comp
    if file in DRAFT_FILES or draft_ckpt:
        return DRAFT
    return TEXT


def _numel(t: _T | None) -> int:
    return math.prod(t.shape) if t is not None else 0


class _Unit:
    """The tensors of one module instance, by parameter."""

    def __init__(self, full: str, collapsed: str, role: str, inst: tuple):
        self.full = full
        self.collapsed = collapsed
        self.role = role
        self.inst = inst  # (component, stack, idx)
        self.params: dict[str, _T] = {}
        self.extra: dict[str, Any] = {}

    @property
    def tensors(self) -> list[_T]:
        return list(self.params.values())


def _unit_full(name: str, collapsed_unit: str) -> str:
    return ".".join(name.split(".")[: collapsed_unit.count(".") + 1])


# ------------------------------------------------------------ linear format


def decode_weight(
    params: dict[str, _T], qc: dict[str, Any], model_dtype: str, module: str | None = None
) -> dict[str, Any]:
    """Format and logical (N, K) of one linear weight from its tensors.

    Returns {"fmt", "n", "k", "group_size", "scale_dtype", "zero_point",
    "note"}; fmt is UNKNOWN_FMT when the companion layout matches no rule."""
    w = params.get("weight", params.get("weight_packed"))
    s = params.get("weight_scale_inv", params.get("weight_scale"))
    zp = params.get("weight_zero_point")
    out: dict[str, Any] = {"fmt": UNKNOWN_FMT, "n": None, "k": None, "group_size": None,
                           "scale_dtype": None, "zero_point": zp is not None, "note": None}
    layout = ", ".join(f"{p} {t.dtype}{list(t.shape)}" for p, t in sorted(params.items()))
    if w is None:
        out["note"] = f"no weight tensor ({layout})"
        return out
    d, shp = w.dtype, w.shape
    if s is not None:
        out["scale_dtype"] = _SCALE_DTYPE.get(s.dtype, s.dtype)
    if d in _FLOAT and s is None and zp is None:
        if len(shp) != 2:
            out["note"] = f"{len(shp)}-D float weight {list(shp)}"
            return out
        out.update(n=shp[0], k=shp[1], fmt=_FLOAT[d])
        if d == "F16" and str(model_dtype) in ("bfloat16", "bf16"):
            out.update(fmt=BF16, note="stored F16; loaded as bfloat16 (config dtype)")
        return out
    if d == "F8_E4M3" and len(shp) == 2:
        n, k = shp
        out.update(n=n, k=k)
        if s is None:
            out["note"] = f"fp8 weight without a scale tensor ({layout})"
        elif s.dtype in ("U8", "F8_E8M0") and k % 32 == 0 and s.shape == (n, k // 32):
            # MXFP8: one e8m0 exponent per 32 weights along K (weight_block_size [1, 32])
            out.update(fmt=MXFP8, group_size=32, scale_dtype="e8m0")
        elif s.shape == (-(-n // 128), -(-k // 128)) and s.shape != (n, 1):
            out.update(fmt=FP8_BLOCK, group_size=128)
        elif _numel(s) == n and (len(s.shape) == 1 or s.shape[-1] == 1):
            out.update(fmt=FP8_CHANNEL, group_size=0)
        else:
            out["note"] = f"fp8 scale layout {list(s.shape)} is neither 128x128 blocks nor per channel"
        return out
    if d == "I8" and len(shp) == 2 and s is not None:
        n, k = shp
        out.update(n=n, k=k)
        if _numel(s) == n:
            out.update(fmt=INT8, group_size=0)
        elif len(s.shape) == 2 and s.shape[0] == n and k % s.shape[1] == 0:
            out.update(fmt=INT8, group_size=k // s.shape[1])
        else:
            out["note"] = f"int8 scale layout {list(s.shape)} for weight {list(shp)}"
        return out
    if d == "I32" and "weight_packed" in params and s is not None and len(shp) == 2:
        # compressed-tensors pack-quantized: int32 words along K, rows = N.
        # Mixed-precision checkpoints (several config_groups) resolve bits and
        # group size per module, not from the first group.
        cw = _ct_module_weights(qc, module) if (qc or {}).get("quant_method") == "compressed-tensors" else None
        bits = int(cw.get("num_bits")) if cw and cw.get("num_bits") else _bits(qc)
        if bits not in (4, 8):
            out["note"] = f"packed int32 weight, quantization_config gives num_bits={bits}"
            return out
        n, k = shp[0], shp[1] * (32 // bits)
        cols = s.shape[1] if len(s.shape) == 2 else 1
        if s.shape[0] != n or k % cols:
            out["note"] = f"packed weight {list(shp)} and scale {list(s.shape)} disagree"
            return out
        g = 0 if cols == 1 else k // cols
        out.update(n=n, k=k, group_size=g, fmt=INT4 if bits == 4 else INT8)
        cg = int(cw.get("group_size")) if cw and cw.get("group_size") else _cfg_group(qc)
        if cg is not None and cg != g and not (cg in (-1, None) and g == 0):
            out["note"] = f"scale shape implies group {g}, quantization_config says {cg}"
        return out
    if d == "I32" and "weight" in params and s is not None and len(shp) == 2 and len(s.shape) == 2:
        # Quark int4 export: weight [K, N/8], scale [K/g, N], zero point [K/g, N/8].
        if s.shape[1] == shp[1] * 8 and shp[0] % s.shape[0] == 0:
            k, n = shp[0], s.shape[1]
            out.update(n=n, k=k, group_size=k // s.shape[0], fmt=INT4)
            sym = ((qc.get("global_quant_config") or {}).get("weight") or {}).get("symmetric")
            if zp is not None and sym:
                out["note"] = "zero-point tensor stored; quantization_config says symmetric (uint4b8, zero points unused)"
            elif zp is not None:
                out["note"] = "asymmetric int4 (zero points)"
            return out
    if d == "U8" and s is not None and len(shp) == 2 and len(s.shape) == 2 and s.shape[0] == shp[0]:
        n, k = shp[0], shp[1] * 2
        if s.dtype in ("U8", "F8_E8M0") and s.shape[1] * 32 == k:
            out.update(n=n, k=k, fmt=MXFP4, group_size=32, scale_dtype="e8m0")
            return out
        if s.dtype == "F8_E4M3" and s.shape[1] * 16 == k:
            out.update(n=n, k=k, fmt=NVFP4, group_size=16)
            return out
    out["note"] = f"no format rule for {layout}"
    if len(shp) == 2:
        out.update(n=shp[0], k=shp[1])
    return out


def _cross_check(fmt: str, family: str, module: str, qc: dict[str, Any]) -> str | None:
    if not qc or fmt == UNKNOWN_FMT:
        return None
    listed, want = _modelopt_fmt(module, qc)
    if listed:
        if want is None and fmt not in (BF16, FP16, FP32):
            return f"quantized ({fmt}) but not in quantization_config quantized_layers"
        if want is not None and want != fmt:
            return f"quantization_config quantized_layers says {want}"
        return None
    want = _expected_fmt(qc, family, module)
    ignored = _ignored(module, qc)
    if fmt in (BF16, FP16, FP32):
        if want and not ignored:
            return f"quantization_config would make it {want}; tensors are {fmt}"
        return None
    if ignored:
        return f"quantized ({fmt}) but listed as unquantized in quantization_config"
    if want and want != fmt:
        return f"quantization_config says {want}"
    return None


def _join(*notes: str | None) -> str | None:
    seen = []
    for n in notes:
        if n and n not in seen:
            seen.append(n)
    return "; ".join(seen) or None




# ----------------------------------------------------------------- builder

# "<module>.self_attn.<rest>": the mixer module a tensor belongs to.
MIXER = re.compile(r"^(?P<mod>(?:.+?\.)?(?:self_attn|attn|attention|linear_attn|mixer))\.(?P<rest>.+)$")
MAMBA_MIXER = re.compile(r"^(?P<mod>(?:.+?\.)?mixer)\.(?P<rest>.+)$")
COMPONENT_ORDER = (TEXT, DRAFT, VISION, AUDIO)


def _layer_types(cfg: dict[str, Any], n: int) -> list[str] | None:
    lt = cfg.get("layer_types")
    if isinstance(lt, list):
        return [str(x) for x in lt]
    ids = cfg.get("local_layer_ids")
    if isinstance(ids, list) and n:
        return ["sliding_attention" if i in ids else "full_attention" for i in range(n)]
    pattern = cfg.get("hybrid_override_pattern")
    labels = {"M": "mamba", "*": "full_attention", "E": "moe", "-": "mlp"}
    if isinstance(pattern, str) and len(pattern) == n and all(c in labels for c in pattern):
        return [labels[c] for c in pattern]
    return None


def _role(label: str | None, base: str) -> str:
    if label in SLIDING:
        return f"sliding_{base}"
    if label == "full_attention":
        return f"full_{base}"
    return base


class _Builder:
    def __init__(self, cfg: dict[str, Any], tensors: dict[str, dict[str, Any]]):
        self.cfg = cfg
        self.tc = _text_cfg(cfg)
        self.qc = cfg.get("quantization_config") or self.tc.get("quantization_config") or {}
        self.model_dtype = str(
            self.tc.get("dtype") or self.tc.get("torch_dtype") or cfg.get("dtype") or cfg.get("torch_dtype") or "bfloat16"
        )
        archs = cfg.get("architectures") or []
        self.archs = [str(a) for a in archs]
        self.draft_ckpt = bool(archs and DRAFT_ARCH.search(archs[0]))
        self.notes: list[str] = []
        self.ts = [_T(n, info, _component(n, info["file"], self.draft_ckpt)) for n, info in tensors.items()]
        self.rows: list[Layer] = []
        self.label_of: dict[int, str | None] = {}  # id(row) -> layer type label
        self.inst_rows: dict[tuple, dict[str, Layer]] = defaultdict(dict)
        self.labels: dict[tuple, str | None] = {}
        self.passes: dict[tuple, int] = {}
        # checkpoint linear key -> the merged GEMM row that times it (Inkling qkvr)
        self.merged_parts: dict[str, str] = {}
        self._layer_meta()

    # ---- layer types and loop passes per (component, stack, idx)
    def _layer_meta(self) -> None:
        by_stack: dict[tuple, set[int]] = defaultdict(set)
        for t in self.ts:
            if t.idx is not None:
                by_stack[(t.component, t.stack)].add(t.idx)
        texts = [k for k in by_stack if k[0] == (DRAFT if self.draft_ckpt else TEXT)]
        main = max(texts, key=lambda k: len(by_stack[k]), default=None)
        n = int(self.tc.get("num_hidden_layers") or 0)
        types = _layer_types(self.tc, n)
        loop = self.tc.get("loop_config") or {}
        for key, idxs in by_stack.items():
            comp = key[0]
            lt = types if key == main else (self._draft_types() if comp == DRAFT else None)
            for i in idxs:
                inst = (comp, key[1], i)
                self.labels[inst] = lt[i] if lt and i < len(lt) else None
                p = 1
                if key == main and loop.get("num_passes") and loop.get("core_start", 0) <= i < loop.get("core_end", 0):
                    p = int(loop["num_passes"])
                self.passes[inst] = p
        if main is not None and n and len(by_stack[main]) != n:
            self.notes.append(f"config num_hidden_layers is {n}; the tensors hold {len(by_stack[main])} layers")

    def _draft_types(self) -> list[str] | None:
        mtp = self.tc.get("mtp")
        if isinstance(mtp, dict) and isinstance(mtp.get("layer_types"), list):
            return [str(x) for x in mtp["layer_types"]]
        mc = self.cfg.get("mtp_config")
        if isinstance(mc, dict):
            return _layer_types(mc, int(mc.get("num_hidden_layers") or 0))
        return None

    def src_cfg(self, inst: tuple) -> dict[str, Any]:
        """The config block that describes the layers of `inst`."""
        if inst[0] == DRAFT and not self.draft_ckpt and isinstance(self.cfg.get("mtp_config"), dict):
            return self.cfg["mtp_config"]
        return self.tc

    def window(self, inst: tuple, label: str | None) -> int | None:
        if label not in SLIDING:
            return None
        src = self.src_cfg(inst)
        if src.get("use_sliding_window") is False:
            return None
        w = src.get("sliding_window", src.get("sliding_window_size"))
        return int(w) if w else None

    def zero_point(self, stored: bool) -> bool:
        """Whether zero points are used: tensors stored and the scheme is not
        symmetric (a config that does not say counts as asymmetric)."""
        return bool(stored) and _symmetric(self.qc) is not True

    def budget(self, comp: str) -> bool:
        return comp == TEXT or (comp == DRAFT and self.draft_ckpt)

    def calls(self, insts: list[tuple]) -> int:
        return sum(self.passes.get(i, 1) for i in insts)

    # ---- classification
    def classify(self) -> dict[str, list[tuple[_T, re.Match | None, str]]]:
        cache: dict[str, tuple | None] = {}
        out: dict[str, list] = defaultdict(list)
        for t in self.ts:
            if t.collapsed not in cache:
                hit = None
                for pat, kind, role in _RULES:
                    m = pat.fullmatch(t.collapsed)
                    if m:
                        hit = (kind, m, role.format(**{k: v or "" for k, v in m.groupdict().items()}))
                        break
                cache[t.collapsed] = hit
            hit = cache[t.collapsed]
            if hit is None:
                out["unclassified"].append((t, None, t.collapsed.rsplit(".", 1)[-1]))
            else:
                out[hit[0]].append((t, hit[1], hit[2]))
        return out

    def units(self, items) -> dict[str, _Unit]:
        units: dict[str, _Unit] = {}
        for t, m, role in items:
            cu = m.group("unit")
            full = _unit_full(t.name, cu)
            u = units.get(full)
            if u is None:
                u = units[full] = _Unit(full, cu, role, (t.component, t.stack, t.idx))
            u.params[m.groupdict().get("param") or "weight"] = t
        return units

    # ---- rows
    def add(self, row: Layer, insts: list[tuple], label: str | None = None) -> Layer:
        self.rows.append(row)
        self.label_of[id(row)] = label
        for i in insts:
            self.inst_rows[i][row.family] = row
        return row

    def simple_rows(self, items, family: str, note: str | None = None) -> None:
        groups: dict[tuple, list[_T]] = defaultdict(list)
        roles: dict[tuple, str] = {}
        for t, _, role in items:
            # a module's weight and bias of the same shape share the row
            key = re.sub(r"\.(?:weight|bias)$", "", t.collapsed)
            k = (key, t.dtype, t.shape, t.component)
            groups[k].append(t)
            roles[k] = role
        for k, ts in groups.items():
            key, dtype, shape, comp = k
            insts = [(t.component, t.stack, t.idx) for t in ts]
            modules = {re.sub(r"\.(?:weight|bias)$", "", t.name) for t in ts}
            self.add(
                Layer(
                    key=key,
                    family=family,
                    role=roles[k],
                    count=len(modules),
                    calls_per_step=self.calls(list(dict.fromkeys(insts))) if insts[0][2] is not None else len(modules),
                    shape=tuple(shape),
                    fmt=_FLOAT.get(dtype, (dtype or UNKNOWN_FMT).lower()),
                    component=comp,
                    nbytes=sum(t.nbytes for t in ts),
                    in_budget=False,
                    tensors=[t.name for t in ts[:3]],
                    note=note,
                ),
                [],
            )

    # ---- linears
    def linear_rows(self, items) -> dict[str, _Unit]:
        units = self.units(items)
        groups: dict[tuple, list[_Unit]] = defaultdict(list)
        for u in units.values():
            d = decode_weight(u.params, self.qc, self.model_dtype, module=u.full)
            d["bias"] = "bias" in u.params
            d["note"] = _join(d["note"], _cross_check(d["fmt"], LINEAR, u.full, self.qc))
            u.extra = d
            k = (u.collapsed, u.role, d["fmt"], d["n"], d["k"], d["bias"], d["group_size"], u.inst[0], d["note"])
            groups[k].append(u)
        for k, us in groups.items():
            collapsed, role, fmt, n, kk, bias, g, comp, note = k
            insts = [u.inst for u in us]
            labels = {self.labels.get(i) for i in insts}
            geo: dict[str, Any] = {
                "n": n,
                "k": kk,
                "bias": bias,
                "group_size": g,
                "scale_dtype": us[0].extra["scale_dtype"],
                "architectures": list(self.archs),
            }
            if fmt in (INT4, INT8):
                geo["zero_point"] = self.zero_point(us[0].extra["zero_point"])
            if fmt == INT8:
                geo["scheme"] = _int8_scheme(self.qc)
            main = [u.params.get("weight", u.params.get("weight_packed")) for u in us[:3]]
            self.add(
                Layer(
                    key=collapsed,
                    family=LINEAR,
                    role=role,
                    count=len(us),
                    calls_per_step=self.calls(insts),
                    shape=(n, kk) if n is not None else tuple(),
                    fmt=fmt,
                    geometry=geo,
                    component=comp,
                    nbytes=sum(t.nbytes for u in us for t in u.tensors),
                    in_budget=self.budget(comp),
                    tensors=[(t or u.tensors[0]).name for t, u in zip(main, us)],
                    note=note,
                ),
                insts,
                labels.pop() if len(labels) == 1 else None,
            )
        return units

    def tied_head(self, embed_items) -> None:
        tie = self.cfg.get("tie_word_embeddings", self.tc.get("tie_word_embeddings"))
        heads = [r for r in self.rows if r.role == "lm_head"]
        for r in heads:
            if tie:
                r.note = _join(r.note, "tie_word_embeddings is true: the served head is the token embedding (vLLM ties it)")
        if heads:
            return
        emb = [
            t for t, _, role in embed_items
            if t.component == TEXT and role in ("embed_tokens", "embeddings", "embed", "wte", "word_embeddings", "tok_embeddings")
        ]
        if not emb:
            self.notes.append(
                "no LM head and no token embedding: a draft that uses the target's"
                if self.draft_ckpt
                else "no LM head and no token embedding tensor"
            )
            return
        if not tie:
            self.notes.append("no LM head tensor and tie_word_embeddings is not set")
            return
        e = emb[0]
        fmt = _FLOAT.get(e.dtype, UNKNOWN_FMT)
        note = f"tie_word_embeddings: the head is {e.name}; no lm_head tensor"
        if e.dtype == "F16" and self.model_dtype in ("bfloat16", "bf16"):
            fmt, note = BF16, note + "; stored F16, loaded as bfloat16"
        self.add(
            Layer(
                key="lm_head",
                family=LINEAR,
                role="lm_head",
                count=1,
                calls_per_step=1,
                shape=(e.shape[0], e.shape[1]),
                fmt=fmt,
                geometry={
                    "n": e.shape[0],
                    "k": e.shape[1],
                    "bias": False,
                    "group_size": None,
                    "scale_dtype": None,
                    "architectures": list(self.archs),
                },
                component=TEXT,
                nbytes=e.nbytes,
                in_budget=True,
                tensors=[e.name],
                note=note,
            ),
            [],
        )

    # ---- MoE
    def moe_rows(self, items) -> None:
        blocks: dict[str, dict[str, Any]] = {}
        for t, m, _ in items:
            cu = m.group("unit")
            full = _unit_full(t.name, cu)
            b = blocks.setdefault(
                full, {"collapsed": cu, "inst": (t.component, t.stack, t.idx), "tensors": [], "proj": defaultdict(dict)}
            )
            b["tensors"].append(t)
            proj, param = m.group("proj"), m.group("param") or ""
            rest = t.name[len(full) + 1 :].split(".")
            if rest[0].isdigit():
                b["proj"][proj].setdefault(int(rest[0]), {})[param] = t
                b["layout"] = "per_expert"
            else:
                b["proj"][proj].setdefault(None, {})[param or "weight"] = t
                b["layout"] = "stacked"
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for full, b in blocks.items():
            g = self._moe_geometry(full, b)
            k = (b["collapsed"], g["fmt"], g["shape"], b["inst"][0], g["note"], tuple(sorted(g["geo"].items())))
            groups[k].append(b)
        for k, bs in groups.items():
            collapsed, fmt, shape, comp, note, geo = k
            insts = [b["inst"] for b in bs]
            labels = {self.labels.get(i) for i in insts}
            self.add(
                Layer(
                    key=collapsed,
                    family=MOE,
                    role="experts",
                    count=len(bs),
                    calls_per_step=self.calls(insts) * (dict(geo).get("top_k") or 1),
                    shape=shape,
                    fmt=fmt,
                    geometry={**dict(geo), "architectures": list(self.archs)},
                    component=comp,
                    nbytes=sum(t.nbytes for b in bs for t in b["tensors"]),
                    in_budget=self.budget(comp),
                    tensors=[t.name for t in bs[0]["tensors"][:3]],
                    note=note,
                ),
                insts,
                labels.pop() if len(labels) == 1 else None,
            )

    def _moe_geometry(self, full: str, b: dict[str, Any]) -> dict[str, Any]:
        proj = b["proj"]
        src = self.src_cfg(b["inst"])
        notes: list[str] = []
        top_k = next((src[n] for n in ALIASES["num_experts_per_tok"] if src.get(n)), None)
        e_cfg = next((src[n] for n in ALIASES["num_experts"] if src.get(n)), None)
        act = src.get("hidden_act") or src.get("hidden_activation") or src.get("mlp_hidden_act")
        mtype = src.get("model_type") or self.cfg.get("model_type")
        if act is None and mtype in DEFAULT_ACTIVATION:
            act, why = DEFAULT_ACTIVATION[mtype]
            notes.append(why)
        if top_k is None:
            notes.append("top_k not in config")
        fmt, e, inter, hidden, group, fused, bias, sdt = UNKNOWN_FMT, None, None, None, None, False, False, None
        gated = True
        if b["layout"] == "per_expert":
            gate = proj.get("gate_proj") or proj.get("w1")
            up = proj.get("up_proj") or proj.get("w3")
            down = proj.get("down_proj") or proj.get("w2")
            non_gated = not gate and up is not None and down is not None
            if non_gated:
                gated = False
            elif not (gate and up and down):
                notes.append(f"expert projections present: {sorted(proj)}")
            ref = gate or up or down or {}
            e = len(ref)
            d = decode_weight(ref[min(ref)], self.qc, self.model_dtype) if ref else {"fmt": UNKNOWN_FMT, "n": None, "k": None, "group_size": None, "scale_dtype": None, "note": "no expert weights"}
            fmt, group, sdt = d["fmt"], d["group_size"], d["scale_dtype"]
            if d["note"]:
                notes.append(d["note"])
            if gate or up:
                inter, hidden = d["n"], d["k"]
            if down and (gate or up):
                dd = decode_weight(down[min(down)], self.qc, self.model_dtype)
                if (dd["n"], dd["k"]) != (hidden, inter):
                    notes.append(f"down projection is {dd['n']}x{dd['k']}, not hidden x intermediate")
            for p, xs in proj.items():
                if len({tuple((q, t.dtype, t.shape) for q, t in sorted(ps.items())) for ps in xs.values()}) > 1:
                    notes.append(f"{p}: experts differ in shape or dtype; the first expert's is shown")
            bias = any("bias" in ps for xs in proj.values() for ps in xs.values())
            if gate and up and down and not (len(gate) == len(up) == len(down)):
                notes.append(f"expert counts differ: gate {len(gate)}, up {len(up)}, down {len(down)}")
        elif "gate_up_proj" in proj:
            ps = proj["gate_up_proj"][None]
            w = ps.get("weight")
            down = (proj.get("down_proj") or {}).get(None, {}).get("weight")
            fused = True
            if len(ps) == 1 and w is not None and len(w.shape) == 3 and w.dtype in _FLOAT:
                e, inter, hidden = w.shape[0], w.shape[1] // 2, w.shape[2]
                fmt = _FLOAT[w.dtype]
                if down is not None and down.shape != (e, hidden, inter):
                    notes.append(f"down_proj {list(down.shape)} is not [E, hidden, intermediate]")
            else:
                notes.append("no format rule for " + ", ".join(f"{p} {t.dtype}{list(t.shape)}" for p, t in ps.items()))
        elif "w13" in proj:
            ps = proj["w13"][None]
            w, s = ps.get("weight"), ps.get("weight_scale")
            fused = True
            if w is not None and s is not None and len(w.shape) == 3 and len(s.shape) == 3:
                e, inter = w.shape[0], w.shape[1] // 2
                if w.dtype == "U8" and s.dtype == "F8_E4M3" and s.shape[2] * 16 == w.shape[2] * 2:
                    fmt, hidden, group, sdt = NVFP4, w.shape[2] * 2, 16, "fp8_e4m3"
                elif w.dtype == "F8_E4M3" and s.dtype in ("U8", "F8_E8M0") and s.shape[2] * 32 == w.shape[2]:
                    fmt, hidden, group, sdt = MXFP8, w.shape[2], 32, "e8m0"
                else:
                    notes.append(f"no format rule for w13 {w.dtype}{list(w.shape)} + scale {s.dtype}{list(s.shape)}")
            else:
                notes.append("no format rule for " + ", ".join(f"{p} {t.dtype}{list(t.shape)}" for p, t in ps.items()))
            bias = any(p == "bias" for xs in proj.values() for ps2 in xs.values() for p in ps2)
        else:
            notes.append(f"no MoE layout rule for projections {sorted(proj)}")
        if e is not None and e_cfg is not None and e != e_cfg:
            notes.append(f"config says {e_cfg} experts")
        if act is None and ("mlp_gate_softcap" in src or "mlp_up_softcap" in src):
            notes.append("activation not in config: softcapped SwiGLU (mlp_gate_softcap, mlp_up_softcap)")
        elif act is None:
            notes.append("activation not in config")
        module = full + (".0.gate_proj" if b["layout"] == "per_expert" else "")
        has_zp = any(
            "weight_zero_point" in ps or p.endswith("zero_point") for xs in proj.values() for ps in xs.values() for p in ps
        )
        activation = ACTIVATIONS.get(act, act) if act else None
        if not gated:
            if activation == "relu2":
                activation = "relu2_no_mul"
            notes.append("non-gated MoE: up_proj/down_proj only; no gate/up multiply")
        geo = {
            "experts": e,
            "hidden": hidden,
            "intermediate": inter,
            "top_k": top_k,
            "layout": b["layout"],
            "fused_w13": fused,
            "activation": activation,
            "group_size": group,
            "bias": bias,
            "scale_dtype": sdt,
        }
        if not gated:
            geo["gated"] = False
        if fmt in (INT4, INT8):
            geo["zero_point"] = self.zero_point(has_zp)
        if fmt == INT8:
            geo["scheme"] = _int8_scheme(self.qc)
        if fmt in (NVFP4, MXFP8):
            # Inkling 2: the softcapped SwiGLU's caps and the router scale.
            # Raon's SiTU-GLU is the same formula, 4 tanh(g / 4) sigmoid(g) x
            # 25 tanh(u / 25): its betas are the caps.
            situ = str(act).lower() == "situ"
            geo["gate_cap"] = src.get("mlp_gate_softcap") or (src.get("activation_situ_beta") if situ else None)
            geo["up_cap"] = src.get("mlp_up_softcap") or (src.get("activation_situ_linear_beta") if situ else None)
            geo["route_scale"] = src.get("route_scale") or src.get("routed_scaling_factor")
            geo["router"] = src.get("moe_router_activation_func") or src.get("scoring_func")
            if b["layout"] == "per_expert":
                notes.append(
                    "per-expert gate / up / down: the Inkling 2 MoE kernels read stacked w13 [E, 2I, K] "
                    "with interleaved (gate, up) rows, so the port stacks and interleaves them at load"
                )
                params = {p for xs in proj.values() for ps in xs.values() for p in ps}
                if fmt == NVFP4 and "weight_scale_2" in params:
                    geo["global_scale"] = "per_projection"
                    notes.append(
                        "modelopt NVFP4: an fp32 weight_scale_2 per expert projection; the Inkling 2 kernels "
                        "take one amax per expert and matrix (amax / denominator), so gate and up share one "
                        "global scale after the repack"
                    )
                if fmt == NVFP4 and "input_scale" in params:
                    geo["act_quant"] = "nvfp4"
                    notes.append("input_scale stored (W4A4); the Inkling 2 kernels keep bf16 activations (W4A16)")
        return {
            "fmt": fmt,
            "shape": (e, inter, hidden) if e is not None else tuple(),
            "geo": geo,
            "note": _join(*notes, _cross_check(fmt, MOE, module, self.qc)),
        }

    # ---- attention, QSA, GDN, Inkling attention: one instance per layer
    def mixer_rows(self, lin_units: dict[str, _Unit], parts) -> list:
        """Per-layer mixer rows; returns the part tensors no row took."""
        mods: dict[str, dict[str, Any]] = {}

        def mod_of(name: str, inst: tuple) -> tuple[str, str] | None:
            m = MIXER.match(name)
            if not m:
                return None
            mods.setdefault(m.group("mod"), {"inst": inst, "lin": {}, "parts": []})
            return m.group("mod"), m.group("rest")

        def mamba_mod_of(name: str, inst: tuple, role: str) -> tuple[str, str] | None:
            if not role.startswith("mamba."):
                return None
            m = MAMBA_MIXER.match(name)
            if not m:
                return None
            mods.setdefault(
                m.group("mod"), {"inst": inst, "lin": {}, "parts": [], "mamba": True}
            )
            return m.group("mod"), m.group("rest").removeprefix("mamba.")

        for full, u in lin_units.items():
            r = mamba_mod_of(full, u.inst, u.role)
            if r is None:
                r = mod_of(full, u.inst)
            if r:
                mods[r[0]]["lin"][r[1].removesuffix(".linear")] = u
        left = []
        for t, m, role in parts:
            inst = (t.component, t.stack, t.idx)
            r = mamba_mod_of(t.name, inst, role)
            if r is not None:
                mods[r[0]]["parts"].append((t, r[1]))
                continue
            r = mod_of(t.name, inst)
            if r:
                mods[r[0]]["parts"].append((t, role))
            else:
                left.append((t, "attention part outside an attention module", role))
        groups: dict[tuple, list[tuple[str, dict]]] = defaultdict(list)
        for mod, info in mods.items():
            inst = info["inst"]
            lin, prt = info["lin"], info["parts"]
            if inst[0] in (VISION, AUDIO):
                left.extend((t, None, role) for t, role in prt)
                continue
            names = {role for _, role in prt}
            if info.get("mamba"):
                fam, geo, note = MAMBA, *self._mamba(inst, lin, prt)
            elif names & {"kda.q_conv1d", "kda.k_conv1d", "kda.v_conv1d", "kda.A_log"}:
                fam, geo, note = KDA, *self._kda(inst, lin, prt)
            elif any(k.startswith("in_proj") for k in lin) or names & {"conv1d.weight", "A_log", "dt_bias", "norm.weight"}:
                fam, geo, note = GDN, *self._gdn(inst, lin, prt)
            elif "wq_du" in lin:
                fam, geo, note = INKLING, *self._inkling_attn(inst, lin, prt)
            elif "indexer.index_qk_proj" in lin or "indexer_norm" in names:
                fam, geo, note = QSA, *self._attn(inst, lin, prt, qsa=True)
            elif "kv_a_proj_with_mqa" in lin or "kv_b_proj" in lin:
                fam, geo, note = MLA, *self._mla(inst, lin, prt)
            elif any(k in lin for k in ("q_proj", "qkv_proj", "qkv", "query_key_value")):
                fam, geo, note = ATTN, *self._attn(inst, lin, prt)
            else:
                if prt:
                    note = f"attention parts in {mod} without q/k/v projections"
                    left.extend((t, note, role) for t, role in prt)
                continue
            collapsed = _collapse(mod)
            label = self.labels.get(inst)
            k = (fam, collapsed, inst[0], label, note, tuple(sorted(geo.items())))
            groups[k].append((mod, info))
        for k, members in groups.items():
            fam, collapsed, comp, label, note, geo = k
            insts = [info["inst"] for _, info in members]
            first = members[0][1]
            main = first["lin"].get("q_proj") or first["lin"].get("wq_du") or first["lin"].get("in_proj_qkv") or next(iter(first["lin"].values()), None)
            shape = (main.extra["n"], main.extra["k"]) if main is not None and main.extra.get("n") else tuple()
            if fam in (GDN, MAMBA):
                conv = next((t for t, role in first["parts"] if role == "conv1d.weight"), None)
                shape = conv.shape if conv is not None else shape
            elif fam == KDA:
                # the q | k | v conv channels and the conv width
                g0 = dict(geo)
                if g0.get("num_heads") and g0.get("head_dim") and g0.get("head_v_dim") and g0.get("conv_width"):
                    shape = (g0["num_heads"] * (2 * g0["head_dim"] + g0["head_v_dim"]), g0["conv_width"])
            elif fam == MLA:
                # the latent projection: what the KV cache holds per token
                kva = first["lin"].get("kv_a_proj_with_mqa")
                if kva is not None and kva.extra.get("n"):
                    shape = (kva.extra["n"], kva.extra["k"])
            base = {GDN: "linear_attn", MAMBA: "mamba", INKLING: "rel_attn", QSA: "qsa", ATTN: "attn", KDA: "kda", MLA: "mla"}[fam]
            g = dict(geo)
            g["layers"] = len(members)
            names = [t.name for t, _ in first["parts"]][:2]
            self.add(
                Layer(
                    key=collapsed,
                    family=fam,
                    role=_role(label, base) if fam not in (GDN, KDA, MAMBA) else base,
                    count=len(members),
                    calls_per_step=self.calls(insts),
                    shape=tuple(shape),
                    fmt=BF16,
                    geometry=g,
                    component=comp,
                    nbytes=sum(t.nbytes for _, info in members for t, _ in info["parts"]),
                    in_budget=self.budget(comp),
                    tensors=([main.full] if main is not None else []) + names,
                    note=note,
                ),
                insts,
                label,
            )
            if fam == INKLING:
                self._inkling_qkvr(collapsed, comp, label, members, insts)
        return left

    def _inkling_qkvr(self, collapsed: str, comp: str, label: str | None, members, insts) -> None:
        """The GEMMs the Inkling 2 port runs for the attention projections
        (vllm/models/inkling2/amd/attention.py `_project`): q, r, gate, sink,
        k and v are one MergedColumnParallelLinear `qkvr` (N padded to 8).
        Local layers read all of it from one input in one GEMM; full layers
        take separate q / k / v inputs and run the q side (q, r, gate, sink,
        N padded to 8), k and v as three row slices of it. The checkpoint's
        per-tensor rows stay listed, out of the budget, pointing here."""
        lin = members[0][1]["lin"]
        parts = ("wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv")
        if any(p not in lin or not lin[p].extra.get("n") for p in parts):
            return
        fmts = {lin[p].extra["fmt"] for p in parts}
        k = lin["wq_du"].extra["k"]
        if fmts != {BF16} or any(lin[p].extra["k"] != k for p in parts):
            return
        sizes = [lin[p].extra["n"] for p in parts]
        merged = sum(sizes) + (-sum(sizes) % 8)
        q_side = sum(sizes[:4])
        local = self.window(members[0][1]["inst"], label) is not None
        geo = {"n": None, "k": k, "bias": False, "group_size": None, "scale_dtype": None,
               "architectures": list(self.archs), "inkling_linear": True, "inkling_base_n": merged}
        note = f"the port's merged qkvr ({'+'.join(map(str, sizes))}, N {merged}): "
        if local:
            gemms = [("qkvr", merged, 1, note + "local layers project q / r / gate / sink / k / v in one GEMM")]
        else:
            gemms = [
                ("qkvr_q", q_side + (-q_side % 8), 1, note + "full layers: the q side (q / r / gate / sink) alone"),
                ("qkvr_kv", sizes[4], 2, note + "full layers: k and v, each its own row slice"),
            ]
        for role, n, per_layer, why in gemms:
            self.add(
                Layer(
                    key=f"{collapsed}.{role}",
                    family=LINEAR,
                    role=role,
                    count=len(members) * per_layer,
                    calls_per_step=self.calls(insts) * per_layer,
                    shape=(n, k),
                    fmt=BF16,
                    geometry={**geo, "n": n},
                    component=comp,
                    nbytes=0,  # the tensors are counted on their checkpoint rows
                    in_budget=self.budget(comp),
                    tensors=[lin[p].full for p in parts[:3]],
                    note=why,
                ),
                [],
                label,
            )
        self.merged_parts.update({lin[p].collapsed: f"{collapsed}.qkvr" for p in parts})

    def _inkling_linears(self) -> None:
        """Checkpoint rows of the merged qkvr parts leave the budget (their
        GEMM is the qkvr row); wo_ud runs through the same inkling2_linear."""
        if not self.merged_parts:
            return
        attn_mods = {key.rsplit(".", 1)[0] for key in self.merged_parts}
        moe_keys = [r.key for r in self.rows if r.family == MOE and r.fmt in (NVFP4, MXFP8)]
        for r in self.rows:
            if r.family != LINEAR:
                continue
            if r.key in self.merged_parts:
                target = self.merged_parts[r.key]
                r.in_budget = False
                r.geometry["merged_into"] = target
                r.note = _join(r.note, f"timed in the merged GEMM ({target}, {target}_q / _kv on full layers)")
            elif r.role == "wo_ud" and r.key.rsplit(".", 1)[0] in attn_mods and r.fmt == BF16:
                r.geometry["inkling_linear"] = True
                r.geometry["inkling_base_n"] = r.geometry.get("n")
            elif r.role == "router" and moe_keys:
                # Inkling2Gate.weight: a bare parameter the routing kernel
                # (k_group_partials in route_bf16) reads inside moe_forward
                target = next((k for k in moe_keys if k.startswith(r.key.rsplit(".", 1)[0])), moe_keys[0])
                r.in_budget = False
                r.geometry["merged_into"] = target
                r.note = _join(r.note, f"the router's weight, read by the routing kernel: timed in {target}")
            elif r.role.endswith("sconv.weight_proj"):
                # dynamic_taps: F.linear on a bare parameter, no linear layer
                r.geometry["plain_linear"] = True
                r.note = _join(r.note, "the port's F.linear on a bare parameter (dynamic K/V conv taps): dense_w8 does not convert it")

    def _heads(self, inst, lin, prt, notes: list[str]) -> dict[str, Any]:
        """head_dim, heads, KV heads and GQA of a softmax attention layer."""
        src = self.src_cfg(inst)
        label = self.labels.get(inst)
        full = label == "full_attention"
        qn = next((t for t, r in prt if r in ("q_norm", "q_layernorm") and len(t.shape) == 1), None)
        kn = next((t for t, r in prt if r in ("k_norm", "k_layernorm") and len(t.shape) == 1), None)
        cfg_hd = (src.get("global_head_dim") if full else None) or src.get("head_dim")
        cfg_h = src.get("num_attention_heads")
        cfg_kv = (src.get("num_global_key_value_heads") if full else None) or src.get("num_key_value_heads")
        if qn is not None:
            hd = qn.shape[0]
        elif cfg_hd:
            hd = int(cfg_hd)
            notes.append("head_dim from config (no q_norm)")
        elif cfg_h and src.get("hidden_size"):
            hd = int(src["hidden_size"]) // int(cfg_h)
            notes.append("head_dim = hidden_size / num_attention_heads (config)")
        else:
            hd = None
        q, k, v = lin.get("q_proj"), lin.get("k_proj"), lin.get("v_proj")
        qkv = lin.get("qkv_proj") or lin.get("qkv") or lin.get("query_key_value")
        heads = kv = None
        gated = False
        if hd and q is not None and q.extra["n"]:
            heads = q.extra["n"] // hd
            if cfg_h and heads == 2 * int(cfg_h) and (src.get("attn_output_gate") or src.get("output_gate_type")):
                heads, gated = int(cfg_h), True
                notes.append("q_proj carries the output gate (2 x heads x head_dim)")
            elif cfg_h and heads != int(cfg_h):
                notes.append(f"q_proj gives {heads} heads, config says {cfg_h}")
            if k is not None and k.extra["n"]:
                kv = k.extra["n"] // hd
                if cfg_kv and kv != int(cfg_kv):
                    notes.append(f"k_proj gives {kv} KV heads, config says {cfg_kv}")
        elif hd and qkv is not None and cfg_h and cfg_kv:
            heads, kv = int(cfg_h), int(cfg_kv)
            notes.append("fused qkv: heads and KV heads from config")
            if qkv.extra["n"] != (heads + 2 * kv) * hd:
                notes.append(f"qkv N={qkv.extra['n']} is not (heads + 2 kv) x head_dim")
        if k is not None and v is None and qkv is None:
            notes.append("no v_proj: values come from k_proj" + (" (attention_k_eq_v)" if src.get("attention_k_eq_v") else ""))
        gqa = heads // kv if heads and kv and heads % kv == 0 else None
        if heads and kv and gqa is None:
            notes.append(f"{heads} heads do not divide into {kv} KV heads")
        if kn is not None and hd and kn.shape[0] != hd:
            notes.append(f"k_norm has {kn.shape[0]} entries, head_dim is {hd}")
        return {
            "head_dim": hd,
            "num_heads": heads,
            "num_kv_heads": kv,
            "gqa": gqa,
            "qk_norm": qn is not None or kn is not None,
            "output_gate": gated or "gate_proj" in lin,
        }

    def _causal(self, inst, notes: list[str]) -> bool:
        src = self.src_cfg(inst)
        if src.get("is_causal") is not None:
            return bool(src["is_causal"])
        if self.draft_ckpt and (src.get("block_size") or src.get("dflash_config")):
            notes.append("draft block attention: non-causal (block draft: block_size / dflash_config in config)")
            return False
        return True

    def _attn(self, inst, lin, prt, qsa: bool = False) -> tuple[dict[str, Any], str | None]:
        notes: list[str] = []
        label = self.labels.get(inst)
        geo = self._heads(inst, lin, prt, notes)
        geo["window"] = self.window(inst, label)
        geo["sinks"] = any(r == "sinks" for _, r in prt)
        geo["causal"] = self._causal(inst, notes)
        src = self.src_cfg(inst)
        if src.get("softmax_type") == "learnable" and not geo["sinks"]:
            notes.append("config softmax_type learnable, no sinks tensor")
        if label is None and src.get("layer_types") and inst[0] == TEXT:
            notes.append("layer type not in config.layer_types")
        if "k_proj_ctx" in lin or "v_proj_ctx" in lin:
            notes.append("separate context K/V projections (k_proj_ctx, v_proj_ctx)")
        if qsa:
            ihd = next((t.shape[0] for t, r in prt if r == "indexer_norm" and len(t.shape) == 1), None)
            ih, ikv = src.get("indexer_n_heads"), src.get("indexer_kv_heads")
            iq = lin.get("indexer.index_qk_proj")
            geo.update(
                indexer_heads=ih,
                indexer_head_dim=ihd or src.get("indexer_head_dim"),
                indexer_kv_heads=ikv,
                indexer_budget=src.get("indexer_budget"),
                indexer_compress_ratio=src.get("indexer_compress_ratio"),
            )
            if iq is not None and ih and ikv and ihd and iq.extra["n"] != (ih + ikv) * ihd:
                notes.append(f"index_qk_proj N={iq.extra['n']} is not (indexer heads + KV heads) x head_dim")
        return geo, _join(*notes)

    def _mamba(self, inst, lin, prt) -> tuple[dict[str, Any], str | None]:
        """NemotronH's Mamba2 geometry, cross-checked against its tensors."""
        notes: list[str] = []
        src = self.src_cfg(inst)
        get = {role: t for t, role in prt}
        conv = get.get("conv1d.weight")
        norm = get.get("norm.weight")
        a_log = get.get("A_log")
        in_proj = lin.get("in_proj")
        out_proj = lin.get("out_proj")
        heads = a_log.shape[0] if a_log is not None and a_log.shape else src.get("mamba_num_heads")
        head_dim = src.get("mamba_head_dim")
        if head_dim is None and norm is not None and heads:
            head_dim = norm.shape[0] // heads
        intermediate = heads * head_dim if heads and head_dim else None
        if intermediate is None and out_proj is not None:
            intermediate = out_proj.extra.get("k")
        hidden = None
        if in_proj is not None:
            hidden = in_proj.extra.get("k")
        if hidden is None and out_proj is not None:
            hidden = out_proj.extra.get("n")
        if hidden is None:
            hidden = src.get("hidden_size")
        groups = src.get("n_groups", src.get("mamba_n_groups"))
        state = src.get("ssm_state_size")
        width = conv.shape[-1] if conv is not None and len(conv.shape) >= 3 else src.get("conv_kernel")
        if heads is not None and src.get("mamba_num_heads") is not None and heads != src["mamba_num_heads"]:
            notes.append(f"A_log gives {heads} heads, config says {src['mamba_num_heads']}")
        if intermediate is not None and norm is not None and norm.shape[0] != intermediate:
            notes.append(f"Mamba norm has {norm.shape[0]} channels, expected {intermediate}")
        if conv is not None and intermediate is not None and groups and state:
            expected = intermediate + 2 * groups * state
            if conv.shape[0] != expected:
                notes.append(f"conv1d has {conv.shape[0]} channels, expected {expected}")
        if in_proj is None or out_proj is None:
            notes.append("Mamba2 in_proj/out_proj missing")
        return {
            "hidden": hidden,
            "intermediate": intermediate,
            "num_heads": heads,
            "head_dim": head_dim,
            "num_groups": groups,
            "state_size": state,
            "conv_width": width,
            "conv_channels": conv.shape[0] if conv is not None else None,
            "in_proj": in_proj.extra.get("n") if in_proj is not None else None,
            "out_proj": out_proj.extra.get("n") if out_proj is not None else None,
            "skip": "D" in get,
            "dt_bias": "dt_bias" in get,
        }, _join(*notes)

    def _gdn(self, inst, lin, prt) -> tuple[dict[str, Any], str | None]:
        notes: list[str] = []
        src = self.src_cfg(inst)
        get = {r: t for t, r in prt}
        conv, a_log, norm = get.get("conv1d.weight"), get.get("A_log"), get.get("norm.weight")
        nv = a_log.shape[0] if a_log is not None else src.get("linear_num_value_heads")
        dv = norm.shape[0] if norm is not None else src.get("linear_value_head_dim")
        dk = src.get("linear_key_head_dim")
        if dk is None:
            dk = dv
            notes.append("key head dim not in config; taken equal to the value head dim")
        width = conv.shape[-1] if conv is not None and len(conv.shape) == 3 else src.get("linear_conv_kernel_dim")
        nk = None
        if conv is not None and nv and dv and dk:
            rest = conv.shape[0] - nv * dv
            nk = rest // (2 * dk) if rest > 0 and rest % (2 * dk) == 0 else None
            if nk is None:
                notes.append(f"conv channels {conv.shape[0]} do not split into q, k, v heads")
        cfg_nk = src.get("linear_num_key_heads")
        if nk is None:
            nk = cfg_nk
        elif cfg_nk and nk != cfg_nk:
            notes.append(f"conv gives {nk} key heads, config says {cfg_nk}")
        proj = lin.get("in_proj_qkv") or lin.get("in_proj_qkvz") or next(iter(lin.values()), None)
        hidden = proj.extra["k"] if proj is not None and proj.extra.get("k") else src.get("hidden_size")
        return {
            "hidden": hidden,
            "head_dim": dk,
            "head_v_dim": dv,
            "num_k_heads": nk,
            "num_v_heads": nv,
            "conv_width": width,
        }, _join(*notes)

    def _kda(self, inst, lin, prt) -> tuple[dict[str, Any], str | None]:
        """Kimi delta attention (Kimi-Linear / K3 `KimiDeltaAttention`,
        Raon `Raon1MiniRDA`): q / k / v projections and short convs, a
        per-key-channel decay from a low-rank f_a / f_b pair plus dt_bias, a
        per-head beta, a per-head RMSNorm and a sigmoid output gate."""
        notes: list[str] = []
        src = self.src_cfg(inst)
        cfg = src.get("rda_config") or src.get("linear_attn_config") or {}
        get = {r: t for t, r in prt}
        a_log, conv = get.get("kda.A_log"), get.get("kda.q_conv1d")
        heads = a_log.shape[0] if a_log is not None and a_log.shape else cfg.get("num_heads")
        q, v = lin.get("q_proj"), lin.get("v_proj")
        g = lin.get("g_proj") or lin.get("g_b_proj")
        fa = lin.get("f_a_proj")

        def per_head(u):
            return u.extra["n"] // heads if u is not None and heads and u.extra.get("n") else None

        dk = per_head(q) or cfg.get("head_dim")
        dv = per_head(v) or cfg.get("head_dim")
        if cfg.get("head_dim") and dk != cfg.get("head_dim"):
            notes.append(f"q_proj gives head_dim {dk}, config says {cfg.get('head_dim')}")
        width = (conv.shape[-1] if conv is not None and conv.shape else None) or cfg.get("conv_kernel_size") or cfg.get(
            "short_conv_kernel_size")
        lb = cfg.get("gate_lower_bound", src.get("gate_lower_bound"))
        write_gate = "rda_w_proj" in lin
        full_rank = g is not None and heads and dv and g.extra.get("n") == heads * dv
        notes.append(
            "per-key-channel decay (f_b(f_a(x)) + dt_bias"
            + (f", log decay = {lb} sigmoid(exp(A_log) x)" if lb is not None else ", -exp(A_log) softplus")
            + "), short conv + SiLU on q / k / v, l2-normalized q / k, fp32 state [H, V, K]"
        )
        if write_gate:
            notes.append("RDA write gate: v scaled by exp(logsigmoid(b + w) - logsigmoid(b)) (rda_w_proj)")
        if g is not None:
            notes.append("per-head RMSNorm then a sigmoid output gate" + (" (full rank g_proj)" if full_rank else ""))
        hidden = q.extra["k"] if q is not None and q.extra.get("k") else src.get("hidden_size")
        return {
            "hidden": hidden,
            "num_heads": heads,
            "head_dim": dk,
            "head_v_dim": dv,
            "conv_width": width,
            "decay_rank": fa.extra["n"] if fa is not None else None,
            "gate_lower_bound": lb,
            "full_rank_gate": bool(full_rank),
            "write_gate": write_gate,
        }, _join(*notes)

    def _mla(self, inst, lin, prt) -> tuple[dict[str, Any], str | None]:
        """Multi-head latent attention: q through a low-rank q_a / q_b pair
        (or q_proj), one latent per token (kv_lora_rank + qk_rope_head_dim)
        cached, expanded per head by kv_b_proj."""
        notes: list[str] = []
        src = self.src_cfg(inst)
        heads = src.get("num_attention_heads")
        nope, rope, vd = src.get("qk_nope_head_dim"), src.get("qk_rope_head_dim"), src.get("v_head_dim")
        qa, qb, kva, kvb = (lin.get(k) for k in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj"))
        kv_lora = src.get("kv_lora_rank")
        if kv_lora is None and kva is not None and kva.extra.get("n") and rope is not None:
            kv_lora = kva.extra["n"] - rope
        latent = kv_lora + rope if kv_lora is not None and rope is not None else None
        if kva is not None and latent and kva.extra.get("n") != latent:
            notes.append(f"kv_a_proj_with_mqa N={kva.extra.get('n')}, config gives latent {latent}")
        if kvb is not None and heads and nope and vd and kvb.extra.get("n") != heads * (nope + vd):
            notes.append(f"kv_b_proj N={kvb.extra.get('n')} is not heads x (qk_nope + v)")
        if qb is not None and heads and nope is not None and rope is not None and qb.extra.get("n") != heads * (nope + rope):
            notes.append(f"q_b_proj N={qb.extra.get('n')} is not heads x (qk_nope + qk_rope)")
        nope_flag = bool(src.get("mla_use_nope"))
        gate = "g_proj" in lin or bool(src.get("mla_use_output_gate"))
        notes.append(
            f"latent KV cache {latent} wide per token (one head); decode absorbs kv_b_proj (MQA, K {latent}, V the "
            f"first {kv_lora} channels), prefill expands per head (K {(nope or 0) + (rope or 0)}, V {vd})"
        )
        if nope_flag:
            notes.append("NoPE: the rope channels are never rotated")
        if gate:
            notes.append("sigmoid output gate (g_proj)")
        return {
            "num_heads": heads,
            "q_lora_rank": qa.extra["n"] if qa is not None else src.get("q_lora_rank"),
            "kv_lora_rank": kv_lora,
            "qk_nope_head_dim": nope,
            "qk_rope_head_dim": rope,
            "v_head_dim": vd,
            "latent_dim": latent,
            "nope": nope_flag,
            "output_gate": gate,
            "causal": self._causal(inst, notes),
        }, _join(*notes)

    def _inkling_attn(self, inst, lin, prt) -> tuple[dict[str, Any], str | None]:
        notes: list[str] = []
        src = self.src_cfg(inst)
        label = self.labels.get(inst)
        clip = {t.name.rsplit(".", 2)[-2]: t for t, r in prt if r == "clip"}
        hd = src.get("head_dim") or (clip["q_l2_clip"].shape[-1] if "q_l2_clip" in clip else None)
        wq, wk = lin.get("wq_du"), lin.get("wk_dv")
        heads = wq.extra["n"] // hd if hd and wq is not None and wq.extra["n"] else None
        kv = wk.extra["n"] // hd if hd and wk is not None and wk.extra["n"] else None
        d_rel = clip["rel_l2_clip"].shape[-1] if "rel_l2_clip" in clip else src.get("d_rel")
        if src.get("d_rel") and d_rel != src.get("d_rel"):
            notes.append(f"rel_l2_clip gives d_rel {d_rel}, config says {src['d_rel']}")
        notes.append("relative attention (sheared logits, gate and per-token sink); KV short convs are their own row")
        return {
            "head_dim": hd,
            "num_heads": heads,
            "num_kv_heads": kv,
            "gqa": heads // kv if heads and kv and heads % kv == 0 else None,
            "window": self.window(inst, label),
            "sinks": "attn_sink_proj" in lin,
            "qk_norm": False,
            "output_gate": "gate_attn" in lin,
            "causal": True,
            "d_rel": d_rel,
            "rel_extent": src.get("rel_extent"),
        }, _join(*notes)

    # ---- Inkling KV convs and loop controllers
    def inkling_kvconv_rows(self, items) -> None:
        units = self.units(items)
        per: dict[tuple, list[_Unit]] = defaultdict(list)
        for u in units.values():
            per[(u.full.rsplit(".", 1)[0], u.inst)].append(u)
        groups: dict[tuple, list] = defaultdict(list)
        for (mod, inst), us in per.items():
            dynamic = any("static_w" in u.params for u in us)
            w = next(iter(us[0].params.values()))
            if dynamic:
                sw = us[0].params.get("static_w")
                ch, width = (sw.shape[1], sw.shape[0]) if sw is not None and len(sw.shape) == 2 else (None, None)
            else:
                ch, width = (w.shape[0], w.shape[-1]) if len(w.shape) == 3 else (None, None)
            note = None if {u.role for u in us} == {"k_sconv", "v_sconv"} else f"conv units: {sorted(u.role for u in us)}"
            geo = (
                ("channels", ch),
                ("width", width),
                ("conv_width", width),
                ("head_dim", self.tc.get("head_dim")),
                ("dynamic", dynamic),
            )
            groups[(_collapse(mod) + ".kv_sconv", inst[0], dynamic, geo, note)].append((us, inst))
        for (key, comp, dynamic, geo, note), members in groups.items():
            insts = [i for _, i in members]
            self.add(
                Layer(
                    key=key,
                    family=INKLING,
                    role="kv_conv_dynamic" if dynamic else "kv_conv",
                    count=len(members),
                    calls_per_step=self.calls(insts),
                    shape=(dict(geo)["channels"], dict(geo)["width"]),
                    fmt=BF16,
                    geometry={**dict(geo), "layers": len(members)},
                    component=comp,
                    nbytes=sum(t.nbytes for us, _ in members for u in us for t in u.tensors),
                    in_budget=self.budget(comp),
                    tensors=[t.name for u in members[0][0] for t in u.tensors][:3],
                    note=_join(note, "dynamic taps: static_w plus a per-token weight_proj" if dynamic else None),
                ),
                insts,
            )

    def inkling_ctrl_rows(self, items) -> None:
        units = self.units(items)
        per: dict[tuple, list[_Unit]] = defaultdict(list)
        for u in units.values():
            per[(u.full.rsplit(".", 1)[0], u.inst)].append(u)
        groups: dict[tuple, list] = defaultdict(list)
        loop = self.tc.get("loop_config") or {}
        for (mod, inst), us in per.items():
            down = us[0].params.get("down_weight")
            gain = us[0].params.get("gain_weight")
            geo = (
                ("rank", down.shape[0] if down is not None else None),
                ("in_features", down.shape[1] if down is not None and len(down.shape) == 2 else None),
                ("hidden", gain.shape[0] if gain is not None else None),
                ("streams", ",".join(sorted(u.full.rsplit(".", 1)[-1] for u in us))),
                ("num_passes", loop.get("num_passes")),
            )
            groups[(_collapse(mod), inst[0], geo)].append((us, inst))
        for (key, comp, geo), members in groups.items():
            insts = [i for _, i in members]
            g = dict(geo)
            self.add(
                Layer(
                    key=key,
                    family=INKLING,
                    role="loop_controllers",
                    count=len(members),
                    # blend runs on the passes after the first (loop.py
                    # Inkling2LoopModel: messages exist from pass 1 on); one
                    # call is a layer visit's two blends (attention 3
                    # streams, MLP 1)
                    calls_per_step=self.calls(insts) - len(insts),
                    shape=(g["rank"], g["in_features"]),
                    fmt=BF16,
                    geometry={**g, "layers": len(members)},
                    component=comp,
                    nbytes=sum(t.nbytes for us, _ in members for u in us for t in u.tensors),
                    in_budget=self.budget(comp),
                    tensors=[t.name for u in members[0][0] for t in u.tensors][:3],
                    note="loop message controllers: down [rank, 2 x hidden], gain / forget [hidden, rank] per stream",
                ),
                insts,
            )

    # ---- multi-stream hyper-connection sites (Raon_mHC)
    def mhc_rows(self, items) -> None:
        units = self.units(items)
        groups: dict[tuple, list[_Unit]] = defaultdict(list)
        want = {"phi_pre", "phi_post", "alpha_pre", "alpha_post", "b_pre", "b_post",
                "res.phi_z", "res.alpha_z", "res.b_z", "res.eta"}
        for u in units.values():
            src = self.src_cfg(u.inst)
            pre = u.params.get("phi_pre")
            mats = [u.params.get(p) for p in ("phi_pre", "phi_post", "res.phi_z")]
            n = pre.shape[0] if pre is not None and len(pre.shape) == 2 else src.get("raon_mhc_streams")
            width = pre.shape[1] if pre is not None and len(pre.shape) == 2 else None
            rows = sum(t.shape[0] for t in mats if t is not None and len(t.shape) == 2)
            missing = sorted(want - set(u.params))
            note = f"missing {missing}" if missing else None
            if n and rows != 2 * n + (n - 1) ** 2:
                note = _join(note, f"{rows} selector rows, the Raon_mHC chart needs {2 * n + (n - 1) ** 2}")
            geo = (
                ("streams", n),
                ("hidden", width // n if width and n else None),
                ("selector_rows", rows),
                ("post_factor", src.get("raon_mhc_post_factor") or 2.0),
                ("eps", src.get("raon_mhc_selector_eps") or 1e-5),
            )
            dtype = pre.dtype if pre is not None else "BF16"
            groups[(u.collapsed, u.role, u.inst[0], dtype, geo, note)].append(u)
        for (collapsed, role, comp, dtype, geo, note), us in groups.items():
            insts = [u.inst for u in us]
            g = dict(geo)
            self.add(
                Layer(
                    key=collapsed,
                    family=MHC,
                    role=f"{role}_mhc",
                    count=len(us),
                    calls_per_step=self.calls(insts),
                    shape=(g["selector_rows"], (g["streams"] or 0) * (g["hidden"] or 0)),
                    fmt=_FLOAT.get(dtype, dtype.lower()),
                    geometry=g,
                    component=comp,
                    nbytes=sum(t.nbytes for u in us for t in u.tensors),
                    in_budget=self.budget(comp),
                    tensors=[u.full + ".phi_pre" for u in us[:3]],
                    note=_join(
                        note,
                        f"one site of the {g['streams']}-stream residual: selector GEMV over the streams "
                        f"({g['streams']} x {g['hidden']}) to {g['selector_rows']} values, RMS, sigmoid, Helmert "
                        "chart to h_res; streams aggregated into the branch input; mix h_res @ streams + h_post x "
                        "branch output",
                    ),
                ),
                insts,
            )

    # ---- quantized embedding tables split into shards (Qwen4Exp PLE n-gram table)
    def qembed_rows(self, items) -> None:
        mods: dict[str, dict[str, Any]] = {}
        for t, m, role in items:
            full = _unit_full(t.name, m.group("unit"))
            d = mods.setdefault(full, {"collapsed": m.group("unit"), "role": role, "comp": t.component,
                                       "weights": [], "scales": [], "inst": (t.component, t.stack, t.idx)})
            (d["weights"] if m.group("param") == "weight" else d["scales"]).append(t)
        for full, d in mods.items():
            ws, ss = d["weights"], d["scales"]
            dtypes = {w.dtype for w in ws}
            dims = {w.shape[1:] for w in ws}
            rows = sum(w.shape[0] for w in ws if w.shape)
            dim = next(iter(dims))[0] if len(dims) == 1 and next(iter(dims)) else None
            note = f"{len(ws)} shards" if len(ws) > 1 else None
            fmt = _FLOAT.get(next(iter(dtypes)), UNKNOWN_FMT) if len(dtypes) == 1 else UNKNOWN_FMT
            if dtypes == {"F8_E4M3"}:
                scale_elems = sum(_numel(x) for x in ss)
                if scale_elems == 1:
                    fmt = FP8_TENSOR
                elif scale_elems == rows:
                    fmt = FP8_CHANNEL
                else:
                    note = _join(note, f"fp8 table with {scale_elems} scale values")
            if len(dims) > 1:
                note = _join(note, f"shards differ in width: {sorted(dims)}")
            note = _join(note, "gathered per token (a few rows), not a GEMM")
            note = _join(note, _cross_check(fmt, EMBED, full, self.qc) if fmt not in (BF16, FP16, FP32) else None)
            self.add(
                Layer(
                    key=d["collapsed"],
                    family=EMBED,
                    role=d["role"],
                    count=1,
                    calls_per_step=1,
                    shape=(rows, dim) if dim else (rows,),
                    fmt=fmt,
                    component=d["comp"],
                    nbytes=sum(t.nbytes for t in ws + ss),
                    in_budget=False,
                    tensors=[t.name for t in (ws[:2] + ss[:1])],
                    note=note,
                ),
                [],
            )

    # ---- short convolutions
    def conv_rows(self, items) -> None:
        units = self.units(items)
        groups: dict[tuple, list[_Unit]] = defaultdict(list)
        dcfg = self.tc.get("dflash_config") or {}
        for u in units.values():
            w = u.params.get("weight", u.params.get("base_kernel"))
            note = None
            if "base_kernel" in u.params:
                ch = w.shape[-1]
                width = dcfg.get("conv_kernel_size", w.shape[1] if len(w.shape) == 3 else None)
                note = (
                    f"grouped token conv: base_kernel {list(w.shape)} plus a per-token kernel_projection"
                    f" (conv_group_size {dcfg.get('conv_group_size')}); width from dflash_config.conv_kernel_size"
                )
            elif len(w.shape) == 3 and w.shape[1] == 1:
                ch, width = w.shape[0], w.shape[2]
            else:
                ch, width = None, None
                note = f"conv weight layout {list(w.shape)}"
            geo = (("channels", ch), ("width", width), ("bias", "bias" in u.params))
            groups[(u.collapsed, u.role, w.shape, w.dtype, u.inst[0], geo, note)].append(u)
        for (collapsed, role, shape, dtype, comp, geo, note), us in groups.items():
            insts = [u.inst for u in us]
            labels = {self.labels.get(i) for i in insts}
            self.add(
                Layer(
                    key=collapsed,
                    family=CONV,
                    role=role,
                    count=len(us),
                    calls_per_step=self.calls(insts),
                    shape=tuple(shape),
                    fmt=_FLOAT.get(dtype, dtype.lower()),
                    geometry=dict(geo),
                    component=comp,
                    nbytes=sum(t.nbytes for u in us for t in u.tensors),
                    in_budget=self.budget(comp),
                    tensors=[u.tensors[0].name for u in us[:3]],
                    note=note,
                ),
                insts,
                labels.pop() if len(labels) == 1 else None,
            )

    # ---- routing parameters onto the layer's MoE row
    def attach(self, items, family: str) -> list:
        left = []
        steering: dict[int, tuple[Layer, int]] = {}
        for t, m, role in items:
            row = self.inst_rows.get((t.component, t.stack, t.idx), {}).get(family)
            if row is None:
                left.append((t, f"{role} parameter in a layer without a {family} row", role))
                continue
            row.nbytes += t.nbytes
            if role == "steering":
                steering[id(row)] = (row, steering.get(id(row), (row, 0))[1] + 1)
        for row, n in steering.values():
            row.geometry["steering_layers"] = n
            row.note = _join(row.note, f"reasoning-effort steering vector added to the output in {n} of {row.count} "
                                       "layers (fp32 [hidden] x a per-request alpha)")
        return left

    # ---- keys that repeat get the layer type, format or shape appended
    def finish(self) -> list[Layer]:
        by_key: dict[str, list[Layer]] = defaultdict(list)
        for r in self.rows:
            by_key[r.key].append(r)
        tags = (
            lambda r: self.label_of.get(id(r)),
            lambda r: r.fmt,
            lambda r: r.family,
            lambda r: "x".join(str(x) for x in r.shape),
            lambda r: r.role,
        )
        for key, rs in by_key.items():
            if len(rs) < 2:
                continue
            for tag in tags:
                got = [tag(r) for r in rs]
                if all(got) and len(set(got)) == len(rs):
                    for r, g in zip(rs, got):
                        r.key = f"{key}@{g}"
                    break
            else:
                for i, r in enumerate(rs):
                    r.key = f"{key}@{i}"
        fam = {f: i for i, f in enumerate(FAMILY_ORDER)}
        comp = {c: i for i, c in enumerate(COMPONENT_ORDER)}
        return sorted(self.rows, key=lambda r: (comp.get(r.component, 9), fam.get(r.family, 99), r.key))

    def build(self) -> list[Layer]:
        kinds = self.classify()
        lin = self.linear_rows(kinds.get("linear", []))
        self.tied_head(kinds.get("embed", []))
        self.moe_rows(kinds.get("moe", []))
        parts = (kinds.get("attn_part", []) + kinds.get("gdn_part", []) + kinds.get("mamba_part", [])
                 + kinds.get("qsa_part", []) + kinds.get("inkling_part", []) + kinds.get("kda_part", []))
        left = self.mixer_rows(lin, parts)
        self._inkling_linears()
        if any(r.family in (GDN, MAMBA, KDA) for r in self.rows):
            # the KV cache page is enlarged to the stateful-mixer page on hybrids
            for r in self.rows:
                if r.family in (ATTN, QSA, MLA):
                    r.geometry["hybrid_gdn"] = True
        self.inkling_kvconv_rows(kinds.get("inkling_kvconv", []))
        self.inkling_ctrl_rows(kinds.get("inkling_ctrl", []))
        self.conv_rows(kinds.get("conv", []))
        self.mhc_rows(kinds.get("mhc", []))
        self.qembed_rows(kinds.get("qembed", []))
        if self.merged_parts:
            # Inkling2ShortConv: the port's Triton short_conv on one stream of
            # the layer's shared conv state (K, V, attn-out, mlp-out per head)
            for r in self.rows:
                if r.family == CONV and r.role in ("attn_sconv", "mlp_sconv"):
                    r.geometry.update(inkling_sconv=True, addend=r.role == "mlp_sconv",
                                      num_kv_heads=self.tc.get("num_key_value_heads"),
                                      head_dim=self.tc.get("head_dim"))
        left += self.attach(kinds.get("moe_part", []), MOE)
        self.simple_rows(kinds.get("embed", []), EMBED)
        self.simple_rows(kinds.get("norm", []), NORM)
        self.simple_rows(
            kinds.get("inkling_param", []),
            INKLING,
            "Inkling 2 attention-residual / cross-pass query vectors (block mixing weights, no GEMM)",
        )
        vision_parts = [(t, m, role) for t, m, role in left if not isinstance(m, str)]
        self.simple_rows(vision_parts, NORM)
        orphan = defaultdict(list)
        for t, m, role in left:
            if isinstance(m, str):
                orphan[m].append((t, None, role))
        for note, its in orphan.items():
            self.simple_rows(its, UNCLASSIFIED, note)
        self.simple_rows(kinds.get("unclassified", []), UNCLASSIFIED, "no pattern matched")
        return self.finish()


def _collapse(name: str) -> str:
    for pat, rep in COLLAPSE:
        name = pat.sub(rep, name)
    return name


# --------------------------------------------------------------------- load


def load(path: str | Path) -> Inventory:
    """The Inventory of a checkpoint folder (or one safetensors file)."""
    p = Path(path)
    tensors, notes = _scan(p)
    cfg = _load_config(p)
    b = _Builder(cfg, tensors)
    rows = b.build()
    tc = _resolve_text_config(cfg)
    all_notes = notes + _index_notes(p, tensors) + b.notes
    if all_notes:
        tc["inventory_notes"] = all_notes
    return Inventory(
        model=(p if p.is_dir() else p.parent).name,
        path=str(p),
        architectures=list(cfg.get("architectures") or []),
        model_type=cfg.get("model_type"),
        quant=_reduce_quant(b.qc),
        text_config=tc,
        layers=rows,
        total_bytes=sum(t["nbytes"] for t in tensors.values()),
    )


def _main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="List the layers of checkpoint folders (headers only).")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", action="store_true", help="print the Inventory as JSON")
    ap.add_argument("--families", default="", help="comma list of families to print")
    args = ap.parse_args(argv)
    fams = {f for f in args.families.split(",") if f}
    for path in args.paths:
        inv = load(path)
        if args.json:
            print(json.dumps(inv.to_dict(), indent=1))
            continue
        arch = inv.architectures[0] if inv.architectures else "?"
        print(f"== {inv.model}  {arch}  {inv.total_bytes / 2**30:.1f} GiB  quant={inv.quant.get('quant_method')}")
        for n in inv.text_config.get("inventory_notes", []):
            print(f"   note: {n}")
        for r in inv.layers:
            if fams and r.family not in fams:
                continue
            shape = "x".join(str(x) for x in r.shape)
            flag = "" if r.in_budget else " -"
            print(
                f"   {r.family:12s} {r.fmt:11s} {r.count:5d} {r.calls_per_step:6d} {shape:18s} {r.component:6s}{flag:2s} "
                f"{r.key}" + (f"  [{r.note}]" if r.note else "")
            )
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv[1:]))
