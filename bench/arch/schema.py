# SPDX-License-Identifier: GPL-3.0-only
"""The records the architecture profiler passes around (stdlib only).

    inventory.py   checkpoint folder      -> Inventory (Layer rows)
    coverage.py    Inventory              -> Verdict rows (CPU)
    linear.py, moe.py, attn.py, mixers.py, raon.py
                   Layer rows + Options   -> Timing rows (GPU)
    report.py      all of the above       -> tables, results DB

A family module (linear, moe, attn, mixers, raon) exposes

    FAMILIES: tuple[str, ...]            the Layer.family values it times
    def cases(layers: list[Layer], opts: Options) -> Iterator[Timing]

`cases` is a generator: per case it builds the synthetic tensors, times the
paths, frees the tensors and yields one Timing. It never raises for a layer it
cannot time: it yields a Timing with the empty columns and `note` saying why.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# Layer.family
LINEAR = "linear"  # one dense 2-D weight (projections, MLP, LM head)
MOE = "moe"  # one MoE block type: all its expert weights together
ATTN = "attn"  # one attention layer type (softmax attention over a KV cache)
GDN = "gdn"  # Qwen gated-delta-net mixer (linear_attn.*)
MAMBA = "mamba"  # NemotronH Mamba2 mixer (mixer.*)
QSA = "qsa"  # Qwen4Exp sparse attention + indexer
INKLING = "inkling"  # Inkling 2 relative attention, loop controllers, KV conv
KDA = "kda"  # Kimi delta attention (per-channel decay; Raon's RDA adds a write gate)
MLA = "mla"  # multi-head latent attention (DeepSeek / Kimi / Raon latent KV cache)
MHC = "mhc"  # one multi-stream hyper-connection site (Raon_mHC selector + mix)
CONV = "conv"  # a short convolution outside the families above (LFM2.5)
NORM = "norm"
EMBED = "embed"
UNCLASSIFIED = "unclassified"  # no pattern matched: what is new in a model
FAMILY_ORDER = (LINEAR, MOE, ATTN, MLA, GDN, MAMBA, KDA, QSA, INKLING, MHC, CONV, NORM, EMBED, UNCLASSIFIED)

# Layer.fmt
BF16 = "bf16"
FP32 = "fp32"
FP8_BLOCK = "fp8_block"  # e4m3 weights, 128x128 block scales
FP8_CHANNEL = "fp8_channel"  # e4m3 weights, one scale per output row
FP8_TENSOR = "fp8_tensor"  # e4m3 weights, one scale for the whole tensor
INT8 = "int8"  # compressed-tensors 8-bit weights
INT4 = "int4"  # compressed-tensors / AWQ 4-bit packed weights
MXFP4 = "mxfp4"  # Quark fp4 (e2m1) + e8m0 scales, group 32
NVFP4 = "nvfp4"  # e2m1 + e4m3 block scales
MXFP8 = "mxfp8"  # e4m3 + e8m0 scales, group 32 along K
UNKNOWN_FMT = "unknown"  # a companion-tensor layout no rule knows

# Layer.component
TEXT = "text"
VISION = "vision"
AUDIO = "audio"
DRAFT = "draft"  # MTP head / draft layers stored in the checkpoint

# Verdict.backend / Timing.backend: what the plugin's path runs on
HIP = "hip"  # a libstrix HIP kernel (torch.ops.strix.*)
TRITON = "triton"
HIPBLASLT = "hipblaslt"
VLLM = "vllm"  # vLLM's own path, the plugin takes nothing
NONE = "none"


@dataclass
class Layer:
    """One distinct layer of a checkpoint: every instance that shares a
    role, shape and format, counted."""

    # Stable id: the tensor name with layer indices collapsed to N and the
    # trailing ".weight" dropped, e.g. "model.language_model.layers.N.mlp.down_proj".
    # For MoE and attention rows, the block's prefix (".../layers.N.mlp.experts",
    # ".../layers.N.self_attn"). Unique within an Inventory.
    key: str
    family: str
    # Short role within the family: "q_proj", "down_proj", "experts",
    # "in_proj_qkv", "lm_head", "self_attn", "sliding_attn", ...
    role: str
    # Instances in the checkpoint (layers that hold it).
    count: int
    # How many times one token passes through it in one forward step: `count`
    # times the passes a looped block makes (Inkling's core runs 3 times). For
    # MoE it is that times top_k expert rows (the unit timed is the whole
    # routed batch of one block, see Timing.rows).
    calls_per_step: int
    # Logical weight shape. linear: (N, K) = (out, in). moe: (E, N, K) of the
    # up/gate projection (N = moe intermediate, K = hidden). Others: the main
    # tensor's shape.
    shape: tuple[int, ...]
    fmt: str
    # Family-specific geometry, values are plain ints / bools / strs / None:
    #   linear  n, k, bias, group_size (int4/int8: scale group, 0 = per
    #           channel), scale_dtype, scheme (int8: "w8a16" | "w8a8"),
    #           zero_point, architectures
    #   moe     experts, hidden, intermediate, top_k, layout ("stacked" |
    #           "per_expert"), fused_w13 (gate and up stored as one tensor),
    #           gated (false only for non-gated up/down experts; default true),
    #           activation (from config, None if not stated), group_size, bias
    #   attn    head_dim, num_heads, num_kv_heads, gqa, window (tokens, None =
    #           full), sinks (bool), qk_norm (bool), layers (how many use it),
    #           causal (False on draft blocks), hybrid_gdn (model has GDN layers)
    #   gdn     hidden, head_dim, head_v_dim, num_k_heads, num_v_heads, conv_width
    #   mamba   hidden, intermediate, num_heads, head_dim, num_groups, state_size,
    #           conv_width, conv_channels, in_proj, out_proj, skip, dt_bias
    #   kda     hidden, num_heads, head_dim, head_v_dim, conv_width, decay_rank,
    #           gate_lower_bound (None = softplus gate), full_rank_gate,
    #           write_gate (Raon RDA's rda_w_proj value scale)
    #   mla     num_heads, q_lora_rank, kv_lora_rank, qk_nope_head_dim,
    #           qk_rope_head_dim, v_head_dim, latent_dim (kv_lora + rope:
    #           the cached width), nope (rope channels never rotated),
    #           output_gate, layers
    #   mhc     streams, hidden, selector_rows (2 streams + (streams - 1)^2),
    #           post_factor
    #   conv    channels, width
    geometry: dict[str, Any] = field(default_factory=dict)
    component: str = TEXT
    # Bytes of all its tensors, all instances.
    nbytes: int = 0
    # Whether it belongs to the per-token step budget (False: vision / audio
    # towers, embeddings, draft heads, norms the bench does not time).
    in_budget: bool = True
    # Up to 3 real tensor names behind the row, for the reader.
    tensors: list[str] = field(default_factory=list)
    # Anything the classifier wants the reader to see ("scale shape (40, 136)
    # implies 128x128 blocks", "quantization_config says int4, tensors bf16").
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["shape"] = list(self.shape)
        return d


@dataclass
class Inventory:
    model: str  # checkpoint directory name
    path: str
    architectures: list[str]  # config.json "architectures"
    model_type: str | None
    # quantization_config reduced to what matters: quant_method, format, and
    # the config_groups' weight settings; {} when absent.
    quant: dict[str, Any]
    # The text model's config values the bench needs (hidden_size,
    # num_hidden_layers, vocab_size, num_experts_per_tok, sliding_window, ...),
    # already resolved from text_config when the checkpoint nests it.
    text_config: dict[str, Any]
    layers: list[Layer]
    total_bytes: int = 0

    def by_family(self, *families: str) -> list[Layer]:
        return [x for x in self.layers if x.family in families]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["layers"] = [x.to_dict() for x in self.layers]
        return d


@dataclass
class Verdict:
    """Which path a layer takes with the plugin on, for one row regime."""

    layer_key: str
    # "decode" (<= 16 rows), "prefill" (thousands of rows) or "any" when the
    # same answer holds for both.
    regime: str
    # The STRIX_DISABLE name that owns the swap ("fp8", "attn_decode", ...);
    # None when no strix op exists for this kind of layer.
    op: str | None
    # The kernel that takes it (a registry name), or None.
    kernel: str | None
    backend: str  # HIP / TRITON / HIPBLASLT / VLLM / NONE
    # Why no HIP kernel takes it: the registry's failing constraint
    # ("k=5376, needs k % 128 == 0"), an architecture gate ("dense_w8 off for
    # Gemma4ForCausalLM"), or "no strix op for <family>/<fmt>".
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Timing:
    """One measured case: a layer at one batch size (and context depth)."""

    layer_key: str
    family: str
    # Rows of the timed batch: activation rows for a linear, tokens routed
    # for MoE, query tokens for attention / GDN.
    rows: int
    # Attention: context length in tokens (keys visible to the queries).
    depth: int | None = None
    kv_dtype: str | None = None  # "bf16" | "int8_per_token_head"
    # Microseconds for ONE call of the layer at this batch (not per token,
    # not multiplied by Layer.count). None = not measured, see note.
    strix_us: float | None = None
    stock_us: float | None = None
    # Hardware floor for the same call: bytes the call must read / READ_GBPS
    # for memory-bound batches, or the hipBLASLt bf16 time of the same shape
    # for compute-bound ones (floor_kind says which).
    floor_us: float | None = None
    floor_kind: str | None = None  # "read" | "hipblaslt"
    strix_kernel: str | None = None  # entry point that ran, e.g. "fp8_skinny_gemm"
    backend: str | None = None  # HIP / TRITON / HIPBLASLT for the strix column
    stock_kernel: str | None = None
    # Why a column is empty, or a caveat on the number.
    note: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Options:
    """What the bench sweeps."""

    # Batch sizes: decode 1 / 4 / 16, speculative verify 3 / 8, prefill chunks.
    rows: tuple[int, ...] = (1, 3, 4, 8, 16, 2048, 8192)
    # Attention context depths (tokens).
    depths: tuple[int, ...] = (2048, 32768, 131072)
    kv_dtypes: tuple[str, ...] = ("bf16", "int8_per_token_head")
    reps: int = 20
    # Time the stock (vLLM) path too; off = strix and floor only.
    stock: bool = True
    # Cap on this process's GPU memory (GPU memory is host RAM here).
    mem_fraction: float = 0.3
    seed: int = 0


# Rows at or below this are decode-sized: timed under a CUDA graph, and
# memory-bound (floor = bytes read).
DECODE_MAX_ROWS = 16

# Decode batches: this many sequences, one query token each. Other row counts
# up to DECODE_MAX_ROWS are a speculative verify (one sequence, that many
# tokens); larger ones are a prefill chunk of one sequence.
DECODE_SEQS = (1, 4, 16)
