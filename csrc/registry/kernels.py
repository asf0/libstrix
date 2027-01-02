# SPDX-License-Identifier: GPL-3.0-only
"""Kernel table: every entry point, the op it implements and its geometry.

This file is the data source of the kernel registry. It is not shipped:
csrc/registry/gen_table.py reads `KERNELS` at build time and writes the C++
table that csrc/registry/registry.cpp matches against; the installed package
has only that table, behind `strix.select`, `explain`, `geometries`,
`kernels`, `ops`, `selections` and `strix.Range` (the pybind functions of
_C.so). Adding a kernel is one row here.

A caller asks `select(op, **geometry)` instead of hard-coding which shapes a
kernel takes. `None` means no kernel here covers the shape, so the caller keeps
its default path. `geometries(op, *keys)` returns the shape points a family
covers, so a plugin module can build its dispatch gate from this table rather
than repeating the list (and drifting from it).

Per entry:

  constraints  what a caller must pass to match. A scalar is one required
               value, a tuple is the set of allowed values (a `Range` in it
               allows all of its values), `Range` is a bound, optionally to
               multiples of `multiple`. Order matters: the first matching row
               of an op wins.
  spec         informational only (tile shape, staging, why it is what it is);
               never matched against.

A scalar constraint is also a *geometry point*: `geometries("attn_prefill",
"head_dim", "gqa")` collects the (head_dim, gqa) pairs of every row, i.e. the
shapes the prefill kernel accepts.

Host tools (bench/arch/coverage.py, tests/test_attn_route.py) load this file
on its own, without torch or _C.so: `Kernel.check`, `Kernel.accepts` and
`geometries` below are the matcher in Python, the same rules as the C++ one
(tests/test_registry_cpp.py compares both with the frozen registry in
tests/legacy).
"""

from dataclasses import dataclass, field
from typing import Any

# torch's dtype aliases that name a dtype the table spells differently.
_DTYPE_NAMES = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "half": "fp16",
    "float32": "fp32",
    "float": "fp32",
    "float8_e4m3fn": "fp8_e4m3",
    "int8": "int8",
}

# Values a geometry key can hold: an entry with one of these as its constraint
# is a concrete shape point, not a set of acceptable values.
_POINTS = (int, bool, str)


def _norm(v: Any) -> Any:
    # A torch.dtype is "torch.<name>" through str(); no torch import needed.
    if type(v).__module__ == "torch" and type(v).__name__ == "dtype":
        v = str(v)
    if isinstance(v, str) and v.startswith("torch."):
        return _DTYPE_NAMES.get(v[6:], v)
    return v


def _ok(want: Any, got: Any) -> bool:
    if isinstance(want, Range):
        return want.covers(got)
    if isinstance(want, tuple):
        return any(_ok(w, got) for w in want)
    return got == want


def _need(want: Any) -> str:
    if isinstance(want, Range):
        return str(want)
    if isinstance(want, tuple):
        if any(isinstance(w, Range) for w in want):
            return " or ".join(str(w) if isinstance(w, Range) else f"== {w}" for w in want)
        return f"in {want}"
    return f"== {want}"


@dataclass(frozen=True)
class Range:
    """Numeric bound on a geometry value: `Range(lo=6)` means 6 or more;
    `Range(lo=128, multiple=128)` means 128, 256, 384, ..."""

    lo: int | None = None
    hi: int | None = None
    multiple: int | None = None

    def covers(self, got: Any) -> bool:
        if not isinstance(got, int) or isinstance(got, bool):
            return False
        if self.lo is not None and got < self.lo:
            return False
        if self.multiple is not None and got % self.multiple != 0:
            return False
        return self.hi is None or got <= self.hi

    def __str__(self) -> str:
        if self.lo is not None and self.hi is not None:
            bound = f"in {self.lo}..{self.hi}"
        elif self.lo is not None:
            bound = f">= {self.lo}"
        elif self.hi is not None:
            bound = f"<= {self.hi}"
        else:
            bound = "any"
        return bound if self.multiple is None else f"{bound}, multiple of {self.multiple}"


@dataclass(frozen=True)
class Kernel:
    name: str
    op: str
    doc: str
    # key -> required value, tuple of allowed values, or Range
    constraints: dict[str, Any] = field(default_factory=dict)
    # informational: tile shape, staging, measurement notes
    spec: dict[str, Any] = field(default_factory=dict)

    def check(self, geometry: dict[str, Any]) -> str | None:
        for key, want in self.constraints.items():
            if key not in geometry:
                return f"{key} not given"
            got = _norm(geometry[key])
            if not _ok(want, got):
                return f"{key}={got}, needs {_need(want)}"
        return None

    def accepts(self, geometry: dict[str, Any]) -> bool:
        """Whether the given (partial) geometry falls inside this row."""
        return all(
            key in self.constraints and _ok(self.constraints[key], _norm(value))
            for key, value in geometry.items()
        )


_BF16 = {"dtype": "bf16"}
# moe_w4a16_decode's token range at the Qwen4-35B-A3B expert shapes.
Q4_W4_DECODE_TOKENS = 128

KERNELS: list[Kernel] = [
    # ---------------------------------------------------------------- norm
    Kernel(
        "gdn_gated_rmsnorm_h128_bf16",
        "rms_norm_gated",
        "out = rms(x) * w * act(z) over 128-channel rows, norm before gate",
        {
            "hidden": 128,
            "dtype": "bf16",
            "weight_dtype": ("bf16", "fp32"),
            "group_size": (None, 128),
            "norm_before_gate": True,
            "activation": ("silu", "swish", "sigmoid"),
        },
    ),
    Kernel(
        "proj_ablate_multi_bf16",
        "abliteration",
        "v2 multi-direction (K in 1..4) orthonormal subspace projection: "
        "y = x - sum_k alpha_k * (x @ r_k) * r_k, with exact Pythagorean "
        "norm-preserving rescaling and optional positive-only row copying",
        {
            "dtype": "bf16",
            "r_dtype": "fp32",
            "K": Range(lo=1, hi=4),
        },
        {"waves_per_row": 1, "vector_width": 8, "scalar_fallback": True},
    ),
    Kernel(
        "proj_ablate_bf16",
        "abliteration",
        "v1 single-direction projection: y = x - alpha * (x @ r) * r, with "
        "optional positive-only row copying and norm-preserving rescaling. "
        "Contiguous BF16 rows and an FP32 direction; arbitrary D, using uint4 "
        "when aligned and a scalar fallback otherwise",
        {
            "dtype": "bf16",
            "r_dtype": "fp32",
        },
        {"waves_per_row": 1, "vector_width": 8, "scalar_fallback": True},
    ),
    Kernel(
        "gemma_rmsnorm_bf16",
        "gemma_rmsnorm",
        "Gemma RMSNorm x * rstd * (1 + w), with the residual added first when "
        "given (Qwen3.5 / 3.6 / 3.8 input, post-attention and final norms on "
        "ROCm): the fork's Triton _gemma_rmsnorm_kernel / "
        "_gemma_fused_add_rmsnorm_kernel bit for bit, in their thread layout "
        "and summation order (num_warps 8 for n <= 2048, 16 above)",
        {
            "hidden": Range(lo=1032, hi=8192, multiple=8),
            "dtype": "bf16",
            "weight_dtype": "bf16",
        },
        {"rows_per_block": 1, "threads": {"<= 2048": 256, "> 2048": 512},
         "cols_per_thread": {"<= 4096": 8, "> 4096": 16}},
    ),
    Kernel(
        "fused_qk_rmsnorm_rope_gate_bf16",
        "qwen3_5_qk_norm",
        "Qwen3.5 / 3.6 / 3.8 fused split + QK-RMSNorm (with norm_beta) + "
        "bf16 round-trip + partial NeoX RoPE (1D or 2D interleaved mRoPE) + "
        "verbatim Q gate copy: HIP twin of vLLM's Triton "
        "_fused_qk_rmsnorm_rope_gate_kernel (one wave32 per head, head-fastest "
        "grid, per-wave LDS for rotary halves)",
        {
            "head_dim": (64, 128, 256),
            "rotary_dim": Range(lo=2, hi=256, multiple=2),
            "dtype": "bf16",
            "weight_dtype": ("bf16", "fp32"),
            "cache_dtype": ("bf16", "fp32"),
        },
        {
            "waves_per_head": 1,
            "waves_per_block": {"<= 160 heads": 1, "> 160 heads": 4},
        },
    ),
    Kernel(
        "fused_sigmoid_gate_mul_bf16",
        "qwen3_5_gate_mul",
        "Qwen3.5 / 3.6 / 3.8 post-attention sigmoid-gate multiply "
        "out = bf16(fp32(x) * sigmoid(fp32(gate))) with triton_expf + IEEE "
        "divide (HIP twin of vLLM's Triton _fused_sigmoid_gate_mul_kernel, "
        "16-byte vectorized uint4 path with tail handling)",
        {
            "dtype": "bf16",
        },
        {
            "vector_width": 8,
            "threads": {"<= 1024 vecs": 32, "<= 16384 vecs": 128, "> 16384 vecs": 256},
        },
    ),
    Kernel(
        "flint_rms_norm_bf16",
        "flint_norm",
        "Flint RMSNorm and in-place fused residual-add RMSNorm "
        "(vllm/models/flint/ops/norm.py): unrounded fp32 s = x + residual "
        "written to residual as bf16 and normalized in one pass, one workgroup "
        "per row, uint4 vectorized",
        {
            "hidden": Range(lo=8, hi=8192, multiple=8),
            "dtype": "bf16",
            "weight_dtype": "bf16",
        },
        {
            "rows_per_block": 1,
            "threads": {"<= 2048": 256, "> 2048": 512},
            "cols_per_thread": {"<= 4096": 8, "> 4096": 16},
        },
    ),
    Kernel(
        "flint_silu_and_mul_bf16",
        "flint_silu_mul",
        "Flint SiLU-and-mul bf16((g / (1 + exp(-g))) * u) in fp32 with IEEE "
        "divide and single output rounding (vllm/models/flint/ops/norm.py), "
        "uint4 vectorized, optional fused hadamard128",
        {
            "dim": Range(lo=8, multiple=8),
            "dtype": "bf16",
        },
        {"vector_width": 8, "threads": 256},
    ),
    Kernel(
        "gelu_tanh_and_mul_bf16",
        "gelu_tanh_mul",
        "GeLU-tanh-and-mul bf16(gelu_pytorch_tanh(g) * u) in fp32 with "
        "single output rounding, uint4 vectorized, optional fused hadamard128",
        {
            "dim": Range(lo=8, multiple=8),
            "dtype": "bf16",
        },
        {"vector_width": 8, "threads": 256},
    ),
    Kernel(
        "flint_qk_norm_rope_bf16",
        "flint_qk_norm_rope",
        "Flint ROCm QK-RMSNorm + bf16 round-trip + optional NeoX RoPE "
        "(vllm/models/flint/ops/qk_norm_rope.py, k_cache is None): skips V "
        "heads, heads-fastest grid, zero-LDS shuffle NeoX half swap",
        {
            "head_dim": (64, 128, 256),
            "dtype": "bf16",
            "weight_dtype": "bf16",
            "fused_cache": False,
        },
        {"waves_per_head": 1, "lds_bytes": 0},
    ),
    Kernel(
        "inkling2_attn_res_bf16",
        "inkling2_attn_res",
        "Inkling 2 block attention residual (AttnRes, "
        "vllm/models/inkling2/amd/ops/attn_res.py): one workgroup per token "
        "over up to 32 stack entries and 1..4 simultaneous queries in two "
        "source passes; exact 288-thread (9-wave) specialization at D = 2304 "
        "and general uint4 paths up to D = 8192",
        {
            "hidden": Range(lo=8, hi=8192, multiple=8),
            "queries": Range(lo=1, hi=4),
            "n_stack": Range(lo=0, hi=32),
            "dtype": "bf16",
            "query_dtype": "fp32",
            "norm_weight_dtype": ("bf16", "fp32", None),
        },
        {
            "rows_per_block": 1,
            "threads": {"2304": 288, "<= 2048": 256, "> 2048": 512},
            "source_passes": 2,
        },
    ),
    Kernel(
        "gemma4_routing_bf16",
        "gemma4_routing",
        "Gemma-4 MoE routing: top-k expert selection with float32 order-preserving "
        "tie-breaking toward lower expert index, top-k renormalized softmax, "
        "per-expert scale folding, and optional CUDA-graph padding mask "
        "(vllm/model_executor/models/gemma4.py _gemma4_routing_kernel); "
        "one wave32 per token, zero LDS, zero barriers",
        {
            "num_experts": Range(lo=1, hi=512),
            "top_k": Range(lo=1, hi=16),
            "dtype": ("bf16", "fp16", "fp32"),
            "scale_dtype": ("bf16", "fp16", "fp32", None),
        },
        {
            "waves_per_token": 1,
            "waves_per_block": {"<= 160 tokens": 1, "> 160 tokens": 4},
            "lds_bytes": 0,
        },
    ),
    Kernel(
        "inkling2_sconv_bf16",
        "inkling2_sconv",
        "Inkling 2 hidden-stream short conv over the paged conv-state cache "
        "(vllm/models/inkling2/amd/ops/sconv.py, _sconv_kernel): stores x to "
        "its cache slot, computes bf16((sum_k w[c, k] * x[t - (W - 1) + k] + "
        "x[t]) * scale) in fp32 with exact enable_fp_fusion=False roundings, "
        "and applies optional (residual + addend) + y in fp32. Specializes "
        "W = 4 with register sliding-window reuse and exact per-tile "
        "SKIP_IDLE_CACHE; supports W in 1..8",
        {
            "channels": Range(lo=8, multiple=8),
            "stream_width": Range(lo=8, multiple=8),
            "stream_offset": Range(lo=0, multiple=8),
            "width": Range(lo=1, hi=8),
            "dtype": "bf16",
            "weight_dtype": ("bf16", "fp32"),
            "cache_dtype": "bf16",
        },
        {
            "vector_width": 8,
            "tokens_per_block": {"<= 8": 1, "<= 64": 4, "> 64": 16},
            "threads": {"<= 64": 32, ">= 512 (C%768==0)": 96, "other": 64},
        },
    ),
    Kernel(
        "inkling2_qr_rel_bf16",
        "inkling2_qr_rel",
        "Inkling 2 attention-prologue Q/R per-head L2 clipping with optional "
        "post-bf16-round tau scaling and sheared relative logits r @ rel_proj "
        "+ pad (vllm/models/inkling2/amd/ops/sconv.py _qr_rel_kernel / "
        "ops/norm.py qr_clip_rel_tokens): wave-level uint4 clipping, bf16 "
        "WMMA (16x16x16) over L2-resident shifted rel_proj, zero-bank-conflict "
        "LDS transpose and coalesced 16-byte stores; supports both sheared "
        "relative logits and r_only mode",
        {
            "head_dim": Range(lo=8, multiple=8),
            "d_rel": Range(lo=16, hi=64, multiple=16),
            "extent": (None, Range(lo=8, multiple=8)),
            "dtype": "bf16",
            "q_scale_dtype": ("bf16", "fp32"),
            "r_scale_dtype": ("bf16", "fp32"),
            "r_only": (False, True),
        },
        {
            "wmma": "16x16x16 bf16",
            "block_n": {"<= 16 tokens": 64, "> 16 tokens": 128},
            "mode": {"<= 64 tokens": "split-N", "> 64 tokens": "1-block-per-token fused"},
        },
    ),
    # ----------------------------------------------------------------- moe
    Kernel(
        "moe_gemm_bf16",
        "moe_gemm",
        "expert w13 GEMM with the gate nonlinearity and mul fused into the "
        "epilogue: writes [slots, n / 2] instead of [slots, n]. SiLU is the "
        "Qwen/LFM path; GELU-tanh is here because gemma-4's MoE sets "
        "hidden_activation gelu_pytorch_tanh, so on that model a SiLU-only "
        "epilogue would leave every expert on vLLM's Triton kernel. "
        "n % 128 == 0, k % 64 == 0",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "bf16",
            "quant": "none",
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "moe_gemm_bf16",
        "moe_gemm",
        "expert w2 GEMM, unweighted or with topk weights applied on the "
        "output. Takes the same activation set as the w13 row: its own input "
        "is already activated, but a gemma-4 config must select this row too. "
        "n % 128 == 0, k % 64 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "bf16",
            "quant": "none",
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "moe_gemm_bf16",
        "moe_gemm",
        "non-gated expert w13 GEMM with square(relu(C)) fused into the "
        "epilogue over the full N columns (Cascade RELU2_NO_MUL). "
        "n % 64 == 0, k % 64 == 0; the shared tile uses block_n=64",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "bf16",
            "quant": "none",
            "activation": "relu2_no_mul",
        },
        {"block_m": (32, 64, 128), "block_n": (64,)},
    ),
    Kernel(
        "moe_gemm_bf16",
        "moe_gemm",
        "non-gated w2 GEMM following RELU2_NO_MUL, with optional topk "
        "weights on the output and no activation epilogue. n % 64 == 0, "
        "k % 64 == 0; the shared tile uses block_n=64",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "bf16",
            "quant": "none",
            "activation": "none",
        },
        {"block_m": (32, 64, 128), "block_n": (64,)},
    ),
    Kernel(
        "moe_gemm_w4a16",
        "moe_gemm_w4a16",
        "expert w13 GEMM over vLLM's Triton WNA16 layout: uint8 [E, N, K/2], "
        "byte j holds k=2j (low nibble) and k=2j+1 (high), bf16 scales "
        "[E, N, K/group], weights dequantized ((nibble - 8) * scale) into LDS. "
        "Same fused gate-and-mul epilogue as moe_gemm_bf16. n % 128 == 0, "
        "k % 64 == 0",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (16, 32, 64, 128),
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "moe_gemm_fp8",
        "moe_gemm_fp8",
        "expert w13 GEMM over float8_e4m3fn experts [E, N, K]: fp32 128x128 "
        "block scales [E, N/128, K/128] or one scale per output channel "
        "([E, N] / [E, N, 1]). e4m3 bytes are decoded to bf16 as they are "
        "staged into LDS, bf16 activations (W8A16), same fused gate-and-mul "
        "epilogue as moe_gemm_bf16. n % 128 == 0, k % 128 == 0",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "fp8_e4m3",
            "weight_bits": 8,
            "quant": "fp8",
            "group_size": (0, 128),
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "moe_gemm_fp8",
        "moe_gemm_fp8",
        "expert w2 GEMM over the same FP8 expert layouts, unweighted or with "
        "the topk weights applied on the output. n % 128 == 0, k % 128 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "fp8_e4m3",
            "weight_bits": 8,
            "quant": "fp8",
            "group_size": (0, 128),
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "moe_gemm_fp8_raw",
        "moe_gemm_fp8",
        "expert w13 GEMM over float8_e4m3fn experts with fp16 activations: the "
        "e4m3 bytes are widened to fp16 with integer ops only, the fp16 WMMA "
        "runs on the raw values and the block (or per-channel) scale is applied "
        "to the fp32 accumulator. The fused gate-and-mul output is fp16, the "
        "next GEMM's input. n % 128 == 0, k % 128 == 0",
        {
            "silu_mul": True,
            "dtype": "fp16",
            "weight_dtype": "fp8_e4m3",
            "weight_bits": 8,
            "quant": "fp8",
            "group_size": (0, 128),
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "moe_gemm_fp8_raw",
        "moe_gemm_fp8",
        "expert w2 GEMM over the same layouts: fp16 activations in, bf16 out, "
        "unweighted or with the topk weights applied on the output. n % 128 == "
        "0, k % 128 == 0",
        {
            "silu_mul": False,
            "dtype": "fp16",
            "weight_dtype": "fp8_e4m3",
            "weight_bits": 8,
            "quant": "fp8",
            "group_size": (0, 128),
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "moe_w8a8_decode",
        "moe_w8a8_decode",
        "decode-sized (<= 16 tokens) expert w13 GEMM over compressed-tensors "
        "int8 experts [E, N, K] with per-channel fp32 scales, in W8A8: int8 "
        "activations (vLLM's per-token rows, or bf16 rows quantized per token "
        "in the kernel), exact int32 sums on v_dot4_i32_iu8, * sa * sw, and "
        "vLLM's silu_and_mul on the bf16-rounded gate / up. Routed from "
        "topk_ids directly (the first slot naming an expert streams it once "
        "for all its tokens); a wave reads 512 contiguous bytes of one weight "
        "row per load, no layout change. n % 128 == 0",
        {
            "silu_mul": True,
            **_BF16,
            "activation_dtype": ("int8", "bf16"),
            "weight_dtype": "int8",
            "weight_bits": 8,
            "quant": "int8",
            "group_size": (0,),
            "activation": ("silu",),
            "tokens": Range(lo=1, hi=16),
            "k": (512, 1024, 2048),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": "64 (<= 4 tokens) / 128", "rows_per_wave": 32, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_w8a8_decode",
        "moe_w8a8_decode",
        "decode-sized expert w2 GEMM over the same layout: the bf16 fused "
        "activation rows are quantized per row as they are staged (vLLM's "
        "per_token_quant_int8 rule), the topk weights applied on the output. "
        "n % 128 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "activation_dtype": ("int8", "bf16"),
            "weight_dtype": "int8",
            "weight_bits": 8,
            "quant": "int8",
            "group_size": (0,),
            "activation": ("silu",),
            "tokens": Range(lo=1, hi=16),
            "k": (512, 1024, 2048),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": "64 (<= 4 tokens) / 128", "rows_per_wave": 32, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_gemm_w8a8",
        "moe_w8a8_prefill",
        "prefill-sized expert w13 GEMM over compressed-tensors int8 experts "
        "[E, N, K] with per-channel fp32 scales and per-token int8 "
        "activations (moe_act_quant_tok_i8), over moe_align_block_size: the "
        "iu8 WMMA on int8 weights as stored (no per-weight ALU in the K loop), "
        "exact int32 sums, * sa * sw, and vLLM's silu_and_mul on the "
        "bf16-rounded gate / up (moe_w8a8_decode's epilogue). 16-row "
        "fragments holding only padding skipped. k % 64 == 0, n % block_n == 0",
        {
            "silu_mul": True,
            **_BF16,
            "activation_dtype": "int8",
            "weight_dtype": "int8",
            "weight_bits": 8,
            "quant": "int8",
            "group_size": (0,),
            "activation": ("silu",),
        },
        {"block_m": (64, 128), "block_n": (64, 128), "k_step": 64},
    ),
    Kernel(
        "moe_gemm_w8a8",
        "moe_w8a8_prefill",
        "prefill-sized expert w2 GEMM over the same layout, the topk weights "
        "applied on the output. k % 64 == 0, n % block_n == 0",
        {
            "silu_mul": False,
            **_BF16,
            "activation_dtype": "int8",
            "weight_dtype": "int8",
            "weight_bits": 8,
            "quant": "int8",
            "group_size": (0,),
            "activation": ("silu",),
        },
        {"block_m": (64, 128), "block_n": (64, 128), "k_step": 64},
    ),
    Kernel(
        "moe_gemm_i8_w8a16",
        "moe_i8_w8a16",
        "prefill-sized expert w13 GEMM over compressed-tensors int8 experts "
        "[E, N, K] with per-channel scales and bf16 activations (W8A16): "
        "int8 bytes unpacked to exact bf16 in LDS, bf16 WMMA, channel scales "
        "on the accumulator, fused gate-and-mul epilogue. k % 64 == 0, "
        "n % block_n == 0",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "int8",
            "weight_bits": 8,
            "quant": "int8_w8a16",
            "group_size": (0,),
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "moe_gemm_i8_w8a16",
        "moe_i8_w8a16",
        "prefill-sized expert w2 GEMM over compressed-tensors int8 experts "
        "with bf16 activations (W8A16), unweighted or with topk weights. "
        "k % 64 == 0, n % block_n == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "int8",
            "weight_bits": 8,
            "quant": "int8_w8a16",
            "group_size": (0,),
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "moe_decode",
        "moe_i8_w8a16",
        "decode-sized (<= 16 tokens) expert GEMM over compressed-tensors int8 "
        "experts [E, N, K] with per-channel scales and bf16 activations "
        "(W8A16, mode i8_w8a16): v_dot2_f32_bf16 with exact int8->bf16 decode "
        "and strix epilogue. K % 16 == 0, N % 128 == 0",
        {
            **_BF16,
            "weight_dtype": "int8",
            "weight_bits": 8,
            "quant": "int8_w8a16",
            "group_size": (0,),
            "activation": ("silu", "gelu_tanh", "none"),
            "tokens": Range(lo=1, hi=16),
            "k": Range(lo=16, multiple=16),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": "64 (<= 4 tokens) / 128", "rows_per_wave": 32, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_gemm_u8_w8a16",
        "moe_u8_w8a16",
        "prefill- and batched-sized expert w13 GEMM over compressed-tensors "
        "excess-128 uint8 experts [E, N, K] with per-group scales [E, N, K/g] "
        "(group 16/32/64/128) and bf16 activations (W8A16): V2 live-row-"
        "skipping BF16 WMMA with fused gate-and-mul epilogue. k % 64 == 0, "
        "n % block_n == 0",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 8,
            "quant": "u8_w8a16",
            "group_size": (16, 32, 64, 128),
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "moe_gemm_u8_w8a16",
        "moe_u8_w8a16",
        "prefill- and batched-sized expert w2 GEMM over compressed-tensors "
        "excess-128 uint8 experts [E, N, K] with per-group scales and bf16 "
        "activations (W8A16), unweighted or with topk weights. k % 64 == 0, "
        "n % block_n == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 8,
            "quant": "u8_w8a16",
            "group_size": (16, 32, 64, 128),
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "moe_decode",
        "moe_u8_w8a16",
        "decode-sized (<= 16 tokens) expert GEMM over compressed-tensors "
        "excess-128 uint8 experts [E, N, K] with per-group scales [E, N, K/g] "
        "(group 16/32/64/128) and bf16 activations (W8A16, mode u8_w8a16): "
        "v_dot2_f32_bf16 with exact (b - 128) -> bf16 decode, per-group scale "
        "fma, and strix epilogue. K % 16 == 0, N % 128 == 0",
        {
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 8,
            "quant": "u8_w8a16",
            "group_size": (16, 32, 64, 128),
            "activation": ("silu", "gelu_tanh", "none"),
            "tokens": Range(lo=1, hi=16),
            "k": Range(lo=16, multiple=16),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": "64 (<= 4 tokens) / 128", "rows_per_wave": 32, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_act_quant_tok_i8",
        "moe_w8a8_prefill",
        "per-token int8 quantization for moe_gemm_w8a8, vLLM's "
        "per_token_quant_int8 bit for bit: s = max(max|x|, 1e-10) / 127, "
        "q = round(x * (127 / amax)) half away from zero (moe_w8a8_decode's "
        "q8). bf16 in, int8 + one fp32 scale per row out",
        {**_BF16, "out_dtype": "int8", "group_size": (0,)},
        {"threads": 256, "rows": "one wave per row"},
    ),
    # moe_decode: FP8 experts at <= 16 tokens (mode fp8_raw), moe_w8a8_decode's
    # routing and weight stream with fp32 dot2 sums. K is capped by the LDS
    # that holds the activation rows (16-bit, at least one token: 60 KiB).
    Kernel(
        "moe_decode",
        "moe_fp8_decode",
        "decode-sized (<= 16 tokens) expert w13 GEMM over float8_e4m3fn "
        "experts with fp32 128x128 block scales, in moe_gemm_fp8_raw's "
        "arithmetic (fp16 activations, exact fp16 weights, the scale on fp32 "
        "partial sums per 128-K block; v_dot2_f32_f16), the strix act(g) * up "
        "epilogue. Routed from topk_ids directly (the first slot naming an "
        "expert streams it once for all its tokens); a wave reads 512 "
        "contiguous bytes of one weight row per load. N / 2 % 128 == 0, "
        "K <= 8192",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "fp8_e4m3",
            "weight_bits": 8,
            "quant": "fp8",
            "group_size": (128,),
            "activation": ("silu", "gelu_tanh"),
            "tokens": Range(lo=1, hi=16),
            "k": Range(lo=128, hi=8192, multiple=128),
            "n": Range(lo=256, multiple=256),
        },
        {"threads": "64 (<= 4 tokens) / 128", "rows_per_wave": 32, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_fp8_decode",
        "the same w13 GEMM with one scale per output channel (fp32, bf16 or "
        "fp16), applied to the final fp32 sum. k % 16 == 0",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "fp8_e4m3",
            "weight_bits": 8,
            "quant": "fp8",
            "group_size": (0,),
            "activation": ("silu", "gelu_tanh"),
            "tokens": Range(lo=1, hi=16),
            "k": Range(lo=16, hi=30720, multiple=16),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": "64 (<= 4 tokens) / 128", "rows_per_wave": 32, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_fp8_decode",
        "decode-sized expert w2 GEMM over block-scaled FP8 experts, the topk "
        "weights applied on the output. n % 128 == 0, K <= 8192",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "fp8_e4m3",
            "weight_bits": 8,
            "quant": "fp8",
            "group_size": (128,),
            "activation": ("silu", "gelu_tanh"),
            "tokens": Range(lo=1, hi=16),
            "k": Range(lo=128, hi=8192, multiple=128),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": "64 (<= 4 tokens) / 128", "rows_per_wave": 32, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_fp8_decode",
        "decode-sized expert w2 GEMM over per-channel FP8 experts. k % 16 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "fp8_e4m3",
            "weight_bits": 8,
            "quant": "fp8",
            "group_size": (0,),
            "activation": ("silu", "gelu_tanh"),
            "tokens": Range(lo=1, hi=16),
            "k": Range(lo=16, hi=30720, multiple=16),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": "64 (<= 4 tokens) / 128", "rows_per_wave": 32, "load": "512 B per wave"},
    ),
    # Non-gated BF16 experts on moe_decode (mode "bf16"), routed directly
    # from topk_ids. The w13 row applies square(relu(C)) over full N columns;
    # the w2 row applies optional topk weights and has no activation.
    Kernel(
        "moe_decode",
        "moe_relu2_bf16_decode",
        "decode-sized (<= 16 tokens) non-gated BF16 expert w13 GEMM with "
        "square(relu(C)) fused into the full-width epilogue. K % 64 == 0, "
        "N % 64 == 0; weights are streamed once per token group",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "bf16",
            "quant": "none",
            "activation": "relu2_no_mul",
            "tokens": Range(lo=1, hi=16),
            "k": Range(lo=64, multiple=64),
            "n": Range(lo=64, multiple=64),
        },
        {"mode": "bf16", "token_width": (1, 2, 4, 8)},
    ),
    Kernel(
        "moe_decode",
        "moe_relu2_bf16_decode",
        "decode-sized non-gated BF16 expert w2 GEMM with optional topk "
        "weights and no activation. K % 64 == 0, N % 64 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "bf16",
            "quant": "none",
            "activation": "none",
            "tokens": Range(lo=1, hi=16),
            "k": Range(lo=64, multiple=64),
            "n": Range(lo=64, multiple=64),
        },
        {"mode": "bf16", "token_width": (1, 2, 4, 8)},
    ),
    # moe_w4a16_decode: int4 WNA16 experts on moe_decode (mode "w4"; the
    # plugin's token cap, STRIX_MOE_W4_DECODE_MAX_TOKENS, defaults to the
    # kernel's 128), the streaming kernel. The token range per shape is where
    # it beats moe_gemm_w4a16: 16 at the Qwen3.8-Flash-Next shapes (measured
    # to 16 only), Q4_W4_DECODE_TOKENS at the Qwen4-35B-A3B ones (MTP verify
    # at 8 sequences is 24 tokens; csrc/moe/moe_decode.hip has the numbers).
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "decode-sized (<= 16 tokens) expert w13 GEMM over int4 experts in "
        "vLLM's Triton WNA16 layout (uint8 [E, N, K/2], group 128 bf16 / fp16 "
        "scales [E, N, K/128], contiguous rows): a lane's 16-byte load is a "
        "32-k slice in one group, decoded to exact (q - 8) bf16 pairs, "
        "v_dot2_f32_bf16 sums per slice scaled by the group scale into fp32; "
        "the strix act(g) * up epilogue. K = 2560 with SiLU "
        "(Qwen3.8-Flash-Next): 16 rows per wave read as one contiguous range, "
        "512 contiguous bytes per load, 9-10 loads in flight per wave, token "
        "width 1 / 2 / 4. n % 128 == 0",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (128,),
            "activation": ("silu",),
            "tokens": Range(lo=1, hi=16),
            "k": (2560,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "decode-sized expert w2 GEMM over the same int4 layout, the topk "
        "weights applied on the output; K = 640 (Qwen3.8-Flash-Next). "
        "n % 128 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (128,),
            "activation": ("silu",),
            "tokens": Range(lo=1, hi=16),
            "k": (640,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "decode-sized expert w13 GEMM over int4 experts in "
        "vLLM's Triton WNA16 layout (uint8 [E, N, K/2], group 16 / 32 / 64 / 128 "
        "bf16 / fp16 scales [E, N, K/group], contiguous rows): a lane's 16-byte "
        "32-k slice in one group, decoded to exact (q - 8) bf16 pairs, "
        "v_dot2_f32_bf16 sums per slice scaled by the group scale into fp32; "
        "the strix act(g) * up epilogue. 16 rows per wave read as one "
        "contiguous range, 512 contiguous bytes per load, 9-10 loads in "
        "flight per wave, token width 1 / 2 / 4. n % 128 == 0. K = 2048 with SiLU "
        "(Qwen4-35B-A3B), up to MTP / DFlash verify at 8 sequences",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (16, 32, 64, 128),
            "activation": ("silu",),
            "tokens": Range(lo=1, hi=Q4_W4_DECODE_TOKENS),
            "k": (2048,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "decode-sized expert w2 GEMM over the same int4 layout, the topk "
        "weights applied on the output; K = 512 (Qwen4-35B-A3B), up to MTP / "
        "DFlash verify at 8 sequences. n % 128 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (16, 32, 64, 128),
            "activation": ("silu",),
            "tokens": Range(lo=1, hi=Q4_W4_DECODE_TOKENS),
            "k": (512,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "decode-sized expert w13 GEMM over group-32 int4 experts; "
        "K = 2816 with gelu_tanh (Gemma-4-26B-A4B AWQ). n % 128 == 0",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (32,),
            "activation": ("gelu_tanh",),
            "tokens": Range(lo=1, hi=1),
            "k": (2816,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "decode-sized expert w2 GEMM over group-32 int4 experts, topk weights "
        "applied on the output; K = 704 (Gemma-4-26B-A4B AWQ). n % 128 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (32,),
            "activation": ("gelu_tanh",),
            "tokens": Range(lo=1, hi=1),
            "k": (704,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "verify-sized expert w13 GEMM over group-128 int4 experts; "
        "K = 2560 with SiLU (Qwen3.8-Flash-Next, 17-48 tokens). n % 128 == 0",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (128,),
            "activation": ("silu",),
            "tokens": Range(lo=17, hi=48),
            "k": (2560,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "verify-sized expert w2 GEMM over group-128 int4 experts, topk weights "
        "applied on the output; K = 640 (Qwen3.8-Flash-Next, 17-48 tokens). "
        "n % 128 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (128,),
            "activation": ("silu",),
            "tokens": Range(lo=17, hi=48),
            "k": (640,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "decode- and verify-sized expert w2 GEMM over group-32 int4 experts, "
        "topk weights applied on the output; K = 1536 (LFM2.5-24B-A2B, 1-48 "
        "tokens). n % 128 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (32,),
            "activation": ("silu",),
            "tokens": Range(lo=1, hi=48),
            "k": (1536,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "decode- and verify-sized expert w13 GEMM over group-32 int4 experts; "
        "K = 2560 with SiLU (Qwen3.8-Flash-Next GSQ-W4A16, 1-64 tokens). "
        "n % 128 == 0",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (32,),
            "activation": ("silu",),
            "tokens": Range(lo=1, hi=64),
            "k": (2560,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "decode- and verify-sized expert w2 GEMM over group-32 int4 experts, "
        "topk weights applied on the output; K = 640 (Qwen3.8-Flash-Next "
        "GSQ-W4A16, 1-64 tokens). n % 128 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (32,),
            "activation": ("silu",),
            "tokens": Range(lo=1, hi=64),
            "k": (640,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "decode- and verify-sized expert w13 GEMM over group-64 int4 experts; "
        "K = 2560 with SiLU (Agent-Venus-125B-A6B GSQ-W4A16, 1-64 tokens). "
        "n % 128 == 0",
        {
            "silu_mul": True,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (64,),
            "activation": ("silu",),
            "tokens": Range(lo=1, hi=64),
            "k": (2560,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_decode",
        "moe_w4a16_decode",
        "decode- and verify-sized expert w2 GEMM over group-64 int4 experts, "
        "topk weights applied on the output; K = 640 (Agent-Venus-125B-A6B "
        "GSQ-W4A16, 1-64 tokens). n % 128 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (64,),
            "activation": ("silu",),
            "tokens": Range(lo=1, hi=64),
            "k": (640,),
            "n": Range(lo=128, multiple=128),
        },
        {"threads": 128, "rows_per_wave": 16, "load": "512 B per wave"},
    ),
    Kernel(
        "moe_gemm_w4a16",
        "moe_gemm_w4a16",
        "expert w2 GEMM over the same WNA16 layout, unweighted or with the "
        "topk weights applied on the output. n % 128 == 0, k % 64 == 0",
        {
            "silu_mul": False,
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (16, 32, 64, 128),
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "moe_gemm_w4a16_lut16",
        "moe_w4a16_lut16",
        "grouped int4 MoE expert GEMM using the 16-level symmetric Gaussian "
        "LUT (csrc/moe/w4_lut16.h, kLut16F32); V1 non-DEFER staging, silu / none",
        {
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16_lut16",
            "group_size": (16, 32, 64, 128),
            "activation": ("silu", "none"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
    ),
    Kernel(
        "hadamard128",
        "hadamard128",
        "orthogonal 128-point Walsh-Hadamard transform along the last dim of "
        "contiguous 2-D bf16 tensors (D % 128 == 0), 1 wave32 per 128-element chunk",
        {**_BF16, "d": Range(lo=128, multiple=128)},
        {"threads": 256, "chunks_per_block": 8},
    ),
    Kernel(
        "moe_pad",
        "moe_pad",
        "(weight layout, not a kernel) expert rows copied to a padded pitch "
        "in process_weights_after_loading: 2048/512-element rows sit 4 KiB / "
        "1 KiB apart and camp on the same DRAM channels",
        {**_BF16, "quant": "none"},
        {"pad": 64, "when": "after load; vLLM's #46009 copies the view back"},
    ),
    # ----------------------------------------------------------------- gdn
    Kernel(
        "gdn_chunk_fwd_k128_v128_c64_bf16",
        "gdn_chunk",
        "chunked gated delta rule (chunk prefill scan), 64-token chunks",
        {
            "head_k": 128,
            "head_v": 128,
            "chunk": 64,
            **_BF16,
            "l2norm_in_kernel": False,
            "state_dtype": "fp32",
        },
    ),
    Kernel(
        "gdn_chunk_fwd_ckpt_k128_v128_c64_bf16",
        "gdn_prefill_ckpt",
        "chunked gated delta rule (64-token chunks) with optional per-sequence "
        "prefix-cache state checkpoint export at a 64-token boundary inside "
        "the scan, avoiding split prefill under prefix caching",
        {
            "head_k": 128,
            "head_v": 128,
            "chunk": 64,
            **_BF16,
            "l2norm_in_kernel": False,
            "state_dtype": "fp32",
        },
    ),
    Kernel(
        "kda_chunk_fwd_k128_v128_c64_bf16",
        "kda_chunk",
        "chunked Kimi Delta Attention (Raon-1-mini RDA prefill): one decay per "
        "key channel with the fused gate lb * sigmoid(exp(A_log) (g + dt_bias)), "
        "beta = sigmoid(b), in-kernel l2 norm of q / k, optional fp32 v scale, "
        "initial / final state and the prefix-cache checkpoint as the fork's "
        "chunk_kda_with_fused_gate. A prep kernel per (chunk, head) builds P "
        "and A from fp32 sums (decay factors around a reference row, all <= 1 "
        "off the diagonal), w = A (beta k 2^G) and u = A (beta v); the scan "
        "walks one sequence per head, each of its 8 waves owning 16 V columns "
        "of the state in registers (accumulators turned into B fragments by a "
        "lane-half swap, the A operands read from the workspace: no LDS), four "
        "GEMMs per chunk. STRIX_KDA_SCAN=1 runs the LDS scan over 64-wide V "
        "slices instead",
        {
            "head_k": 128,
            "head_v": 128,
            "chunk": 64,
            **_BF16,
            "l2norm_in_kernel": True,
            "lower_bound": True,
            "state_dtype": ("fp32", "bf16"),
        },
        {"threads": 256, "scan_v_per_wave": 16, "workspace_per_chunk_head_kib": 72.5},
    ),
    Kernel(
        "gdn_causal_conv1d_w4_bf16",
        "gdn_conv",
        "width-4 causal depthwise conv over varlen rows, with the conv-state "
        "ring update and optional SiLU. Rows bf16, stride(0) % 8 == 0, 16 B "
        "aligned",
        {
            **_BF16,
            "width": 4,
            "activation": ("silu", "none"),
            "pad_slot_id": -1,
            "null_block_id": 0,
        },
    ),
    Kernel(
        "causal_conv1d_update_bf16",
        "gdn_conv_update",
        "wave32 causal depthwise conv1d decode / speculative-verify update "
        "(width 2..4, optional bias and SiLU, SD 16-byte state path and DS "
        "scalar fallback, strided indices, in-place aliasing, CUDA-graph safe)",
        {
            **_BF16,
            "width": Range(lo=2, hi=4),
            "dim": Range(lo=8, multiple=8),
            "activation": ("silu", "none"),
        },
        {"threads": 32, "features_per_thread": 8, "features_per_block": 256},
    ),
    Kernel(
        "gdn_post_conv_bf16",
        "gdn_post_conv",
        "splits conv output into L2-normalized q, k and v, and computes "
        "g = -exp(a_log) softplus(a + dt_bias), beta = sigmoid(b)",
        {"head_k": 128, "head_v": 128, **_BF16, "l2norm": True, "g_exp": False},
    ),
    Kernel(
        "gdn_conv_post_fused_bf16",
        "gdn_conv_post_fused",
        "fused width-4 causal depthwise conv (with conv-state ring update and "
        "optional SiLU) + post-conv split into L2-normalized q, k and v plus "
        "g = -exp(a_log) softplus(a + dt_bias), beta = sigmoid(b), bit-for-bit "
        "with gdn_causal_conv1d_w4_bf16 + gdn_post_conv_bf16; eliminates the "
        "conv_out global round-trip. Rows bf16, stride(0) % 8 == 0, 16 B aligned",
        {
            "head_k": 128,
            "head_v": 128,
            **_BF16,
            "width": 4,
            "activation": ("silu", "none"),
            "l2norm": True,
            "g_exp": False,
            "pad_slot_id": -1,
            "null_block_id": 0,
        },
        {"threads": 256, "features_per_thread": 8, "tokens_per_block": 32},
    ),
    Kernel(
        "mamba_chunk_cumsum",
        "mamba_chunk_cumsum",
        "Cascade Mamba2 chunk dt processing and inclusive FP32 cumsum of "
        "dt * A over each chunk, with optional bias/softplus and dt limits",
        {"dt_dtype": ("bf16", "fp32"), "state_dtype": "fp32", "chunk_size": Range(lo=1)},
    ),
    Kernel(
        "mamba_state_passing",
        "mamba_state_passing",
        "Cascade Mamba2 inter-chunk FP32 state recurrence with fast-exp "
        "decay, optional initial/final state slots, and contiguous layouts",
        {"state_dtype": "fp32", "layout": "contiguous"},
    ),
    Kernel(
        "mamba_bmm",
        "mamba_ssd",
        "Cascade SSD batched BF16 WMMA for C_c @ B_c^T with FP32 "
        "accumulation/output and zero-padded short chunks",
        {"input_dtype": "bf16", "output_dtype": "fp32", "causal": False},
    ),
    Kernel(
        "mamba_chunk_state",
        "mamba_ssd",
        "Cascade Mamba2 intra-chunk X^T @ (B * scale)^T with FP32 "
        "scale/accumulation, BF16 rounding before WMMA, and strided inputs",
        {"input_dtype": "bf16", "state_dtype": "fp32", "hdim_stride": 1, "dstate_stride": 1},
    ),
    Kernel(
        "mamba_chunk_scan",
        "mamba_ssd",
        "Cascade Mamba2 causal intra-chunk scan with previous-state and "
        "intra-chunk WMMA dots, FP32 scaling, per-head D, and BF16 output",
        {"input_dtype": "bf16", "state_dtype": "fp32", "chunk_size_max": 128, "dstate_max": 128, "z": False},
    ),
    Kernel(
        "mamba_selective_scan_update",
        "mamba_ssd",
        "Cascade single-token Mamba2 SSM update: tied-head dt/A/D scalars, "
        "grouped B/C, FP32 rank-1 state update and output dot, with strided "
        "state slots and CUDA-graph-safe indices",
        {"state_dtype": "fp32", "dstate_max": 128, "tie_hdim": True, "speculative": False},
    ),
    # ----------------------------------------------------------- short conv
    Kernel(
        "short_conv_bf16",
        "short_conv",
        "LFM2 ShortConv between in_proj and out_proj in one launch: "
        "bf16(B * x), the causal depthwise conv over the cached window "
        "(products truncated to bf16 as Triton's v_dot2_bf16_bf16 does, fp32 "
        "sum: vLLM's roundings), times C, and the "
        "conv-state update; decode, speculative verify (num_accepted offset), "
        "varlen prefill and mixed batches. Rows bf16, stride(0) % 8 == 0, "
        "16 B aligned",
        {
            **_BF16,
            "width": Range(lo=2, hi=4),
            "dim": Range(lo=8, multiple=8),
            "state_dtype": "bf16",
            "bias": (True, False),
        },
        {"threads": 64, "features_per_thread": 8, "tokens_per_block": "8-32 (auto)"},
    ),
    Kernel(
        "gdn_decode_bf16",
        "gdn_decode",
        "1-token GDN decode over packed mixed_qkv (replaces vLLM's Triton "
        "fused_recurrent_gated_delta_rule_packed_decode): optional L2 norm, "
        "softplus/sigmoid gating, and in-place state update",
        {
            "head_k": 128,
            "head_v": 128,
            **_BF16,
            "state_dtype": ("fp32", "bf16", "fp16"),
        },
        {"threads": 128, "blocks_v": 4, "rows_per_wave": 8, "rows_in_flight": 8},
    ),
    Kernel(
        "gdn_decode_mtp_bf16",
        "gdn_mtp",
        "fused GDN decode for MTP/speculative batches (vLLM's CUDA-only "
        "kernel, ported): state update, gated norm and output gate in one pass",
        {
            "head_k": 128,
            "head_v": 128,
            **_BF16,
            "output_gate_activation": ("silu",),
        },
        {
            "lds_staging": False,
            "note": "direct global loads; LDS-staged was 11% slower at x16",
        },
    ),
    Kernel(
        "gdn_recoverssm_verify_bf16",
        "gdn_recoverssm",
        "ReplaySSM speculative verify of the Qwen GDN layers: the window's "
        "decay, normalized key and correction records plus the output, from a "
        "read-only checkpoint state (vLLM's Triton gdn_recoverssm_verify)",
        {"head_k": 128, "head_v": 128, **_BF16, "spec_query_len": Range(hi=8)},
    ),
    Kernel(
        "gdn_recoverssm_commit",
        "gdn_recoverssm_commit",
        "ReplaySSM commit after a speculative step, every GDN layer of a KV "
        "cache group in one launch: the commit plan (accepted length, final "
        "block, crossed boundary in align mode), the conv history and the "
        "recorded window replayed onto each state, fma(correction, key, h * "
        "decay) per token as the Triton chain it replaces "
        "(strix_vllm.gdn_recoverssm: the fork's _prepare_commit_plan_kernel "
        "and _compact_conv_state_kernel, and _commit_gdn_state_kernel), bit "
        "for bit",
        {
            "head_k": 128,
            "head_v": 128,
            "state_dtype": ("fp32", "bf16"),
            "spec_query_len": Range(lo=1, hi=8),
            "conv_history": Range(lo=1, hi=8),
        },
        {"threads": 256, "rows_per_block": (32, 64), "state_loads": "16 B (fp32) / 8 B (bf16)",
         "conv": "a channel per thread"},
    ),
    # ----------------------------------------------------------- attention
    Kernel(
        "mla_prefill_bf16",
        "mla_prefill",
        "MLA prefill attention (vLLM's MLA prefill backend contract: new "
        "tokens causal, context chunks non-causal, natural-log LSE [H, Tq] for "
        "the context merge): q / k head 192, v head 128, one KV head per query "
        "head, contiguous varlen rows (not paged). 128 queries (8 waves) of one "
        "head per block, 32-key steps, Q channels 0-127 in registers and "
        "128-191 in LDS (3 blocks per WGP), S^T = K Q^T and O^T = V^T P^T as "
        "attn_prefill_bf16; fp32 softmax, P rounded to bf16. Blocks run in "
        "groups of 16 query tiles x every head, head-major in a group",
        {
            "qk_head_dim": 192,
            "v_head_dim": 128,
            "gqa": 1,
            **_BF16,
            "causal": (True, False),
            "paged": False,
        },
        {"block_m": 128, "bn": 32, "waves": 8, "group_tiles": 16},
    ),
    Kernel(
        "mla_decode_bf16",
        "mla_decode",
        "absorbed MLA decode / speculative verify attention (vLLM's Triton MLA "
        "forward_mqa contract): q = [ql_nope 512 | q_pe 64] per (token, head) "
        "over one paged latent KV head of 576 (V = its first 512), causal or "
        "not over a request's query tokens. 48 query rows (3 x 16, token-major; "
        "32 for verify batches of >= 4 requests) "
        "of one request and one key segment per workgroup, the 8 waves split "
        "the latent dims (64 each, plus a 16-dim pe slice for waves 0-3): K "
        "rows straight from the cache into WMMA fragments (read once per "
        "workgroup), partial S^T summed through LDS in a fixed order by one "
        "owner wave per tile, which runs the fp32 online softmax and hands P "
        "(bf16) and the rescale factors back; accumulators rescaled only when "
        "a row's max moved; O^T += V^T P^T from a per-wave V^T "
        "slice. Segment length from the device seq_len (graph-safe grid), "
        "segments combined by a second kernel. int8 KV is the fork's "
        "int8_per_token_head MLA row (584 bytes: kv_c and k_pe int8, then "
        "their fp32 scales): the latent widened to bf16 integers, the pe slice "
        "rescaled to the latent's scale, which the owner applies to each "
        "key's score and P",
        {
            "latent_dim": 512,
            "rope_dim": 64,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "query_len": Range(lo=1),
        },
        {
            "block_rows": {"decode": 48, "verify_lt_4_requests": 48, "verify_ge_4_requests": 32},
            "waves": 8,
            "keys_per_step": 16,
            "min_chunk": 128,
            "lds_bytes": {"48_rows": 52608, "32_rows": 43264},
            "vgprs": {"48_rows": 255, "32_rows": 219},
            "int8_lds_bytes": {"48_rows": 52672, "32_rows": 43328},
            "int8_vgprs": {"48_rows": 252, "32_rows": 216},
        },
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "causal paged prefill/verify attention; 16-query tiles, HPB heads per "
        "block. int8 KV is vLLM's int8_per_token_head layout: byte caches "
        "plus one fp32 dequant scale per (key, head), scaled once per score "
        "instead of per element. split_kv marks the rows whose verify batches "
        "run the op with the keys split (num_splits > 1); those launches have "
        "their own tiles, and small query counts pack (head, query) rows. "
        "head 256 GQA 6 (Qwen3.8-27B)",
        {
            "head_dim": 256,
            "gqa": 6,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 6, "bn": 32},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "head 256 GQA 8 (Qwen3.6-35B-A3B): 16-key steps; BN 32 needs > 256 "
        "VGPRs per 512-thread block and spills",
        {
            "head_dim": 256,
            "gqa": 8,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 8, "bn": 16},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "head 256 GQA 2 (Gemma-4 sliding layers): four query tiles per block",
        {
            "head_dim": 256,
            "gqa": 2,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 2, "bn": 16, "q_tiles": 4},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "head 512 GQA 8 (Gemma-4 full layers): four waves per head, all eight "
        "heads of a KV head per block so each K/V tile is staged once",
        {
            "head_dim": 512,
            "gqa": 8,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 8, "bn": 16},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "head 64 GQA 4 (LFM2.5): one wave per head, all four heads of a KV "
        "head per block, four query tiles per block",
        {
            "head_dim": 64,
            "gqa": 4,
            **_BF16,
            "kv_dtype": ("int8",),
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 4, "bn": 64, "q_tiles": 4},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "head 64 GQA 4 on bf16 KV: verify batches stay on Triton, which is "
        "faster at one sequence and 2k of context",
        {
            "head_dim": 64,
            "gqa": 4,
            **_BF16,
            "kv_dtype": ("bf16",),
            "split_kv": False,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 4, "bn": 64, "q_tiles": 4},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "head 128 GQA 4 (DFlash drafts, 32 q / 8 kv heads, 2048-key sliding "
        "window): one wave per head, four heads of a KV head per block",
        {
            "head_dim": 128,
            "gqa": 4,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 4, "bn": 32},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "head 128 GQA 8 (Flint, 32 q / 4 kv heads, 513-key sliding window on "
        "most layers): one wave per head, all eight heads of a KV head per "
        "block; attention sinks fold into the final max and sum",
        {
            "head_dim": 128,
            "gqa": 8,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": (True, False),
        },
        {"hpb": 8, "bn": 32},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "head 128 GQA 16 (Muse-Glimmer, 32 q / 2 kv heads): one wave per "
        "head, all sixteen heads of a KV head per block",
        {
            "head_dim": 128,
            "gqa": 16,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 16, "bn": 16},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "head 256 GQA 4 (Nemotron-3.5-Bolt / Gemma-4-E4B sliding layers): two "
        "waves per head, all four heads per block, two query tiles",
        {
            "head_dim": 256,
            "gqa": 4,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 4, "bn": 16, "q_tiles": 2},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "head 512 GQA 4 (Nemotron-3.5-Bolt / Gemma-4-E4B full layers): four "
        "waves per head, all four heads per block",
        {
            "head_dim": 512,
            "gqa": 4,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 4, "bn": 16},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "k8v4_per_token_head prefill/verify (int8 K + group-64 uint4 V with "
        "fp16 scale/zero): head 256 GQA 6",
        {
            "head_dim": 256,
            "gqa": 6,
            **_BF16,
            "kv_dtype": "k8v4",
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 6, "bn": 32},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "k8v4_per_token_head prefill/verify: head 256 GQA 8",
        {
            "head_dim": 256,
            "gqa": 8,
            **_BF16,
            "kv_dtype": "k8v4",
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 8, "bn": 16},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "k8v4_per_token_head prefill/verify: head 256 GQA 2",
        {
            "head_dim": 256,
            "gqa": 2,
            **_BF16,
            "kv_dtype": "k8v4",
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 2, "bn": 16, "q_tiles": 4},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "k8v4_per_token_head prefill/verify: head 512 GQA 8",
        {
            "head_dim": 512,
            "gqa": 8,
            **_BF16,
            "kv_dtype": "k8v4",
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 8, "bn": 16},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "k8v4_per_token_head prefill/verify: head 64 GQA 4",
        {
            "head_dim": 64,
            "gqa": 4,
            **_BF16,
            "kv_dtype": "k8v4",
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 4, "bn": 64, "q_tiles": 4},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "k8v4_per_token_head prefill/verify: head 128 GQA 4",
        {
            "head_dim": 128,
            "gqa": 4,
            **_BF16,
            "kv_dtype": "k8v4",
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 4, "bn": 32},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "k8v4_per_token_head prefill/verify: head 128 GQA 8 (with optional sinks)",
        {
            "head_dim": 128,
            "gqa": 8,
            **_BF16,
            "kv_dtype": "k8v4",
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": (True, False),
        },
        {"hpb": 8, "bn": 32},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "k8v4_per_token_head prefill/verify: head 128 GQA 16",
        {
            "head_dim": 128,
            "gqa": 16,
            **_BF16,
            "kv_dtype": "k8v4",
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 16, "bn": 16},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "k8v4_per_token_head prefill/verify: head 256 GQA 4",
        {
            "head_dim": 256,
            "gqa": 4,
            **_BF16,
            "kv_dtype": "k8v4",
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 4, "bn": 16, "q_tiles": 2},
    ),
    Kernel(
        "attn_prefill_bf16",
        "attn_prefill",
        "k8v4_per_token_head prefill/verify: head 512 GQA 4",
        {
            "head_dim": 512,
            "gqa": 4,
            **_BF16,
            "kv_dtype": "k8v4",
            "split_kv": True,
            "window": (True, False),
            "causal": (True, False),
            "sinks": False,
        },
        {"hpb": 4, "bn": 16},
    ),
    Kernel(
        "attn_prefill32_bf16",
        "attn_prefill32",
        "NOT ROUTED: D=512 prefill with 32 query columns per K/V stage. Warps "
        "are 2 column tiles x 4 D-slices for the score phase, P^T and row "
        "stats go through LDS, and each warp owns DV/8 V dims for both tiles "
        "in the PV phase. Gemma-4 uses attn_prefill",
        {
            "head_dim": 512,
            "gqa": 8,
            **_BF16,
            "kv_dtype": ("bf16",),
            "split_kv": False,
            "window": (False,),
            "causal": True,
            "sinks": False,
        },
        {"hpb": 2, "bn": 16},
    ),
    Kernel(
        "attn_rows_q8",
        "attn_rows",
        "decode and speculative verify (1-8 causal query rows per sequence) on "
        "an int8_per_token_head or k8v4_per_token_head cache: the rows x GQA "
        "(row, head) pairs of a KV head are the fp16 WMMA columns, so each "
        "block reads its keys once; owner waves run the softmax, split-KV with "
        "the segments sized on the device. Head 512 GQA 8 (gemma-4 full "
        "layers): 1 and 5-8 rows read K and V key-major through LDS, 2-4 rows "
        "a lane per key",
        {
            "head_dim": 512,
            "gqa": 8,
            "rows": Range(lo=1, hi=8),
            **_BF16,
            "kv_dtype": ("int8", "k8v4"),
            "window": False,
            "sinks": False,
            "block_size": Range(lo=16),
        },
        {"tiles": {"1-2 rows": 1, "3-4": 2, "5-8": 4}, "groups": {"1-2": 1, "3-8": 2},
         "bn": 16, "dims_per_wave": 64},
    ),
    Kernel(
        "attn_rows_q8",
        "attn_rows",
        "head 256 GQA 6 (Qwen3.8-27B), a lane per key; routed for 2-5 rows",
        {
            "head_dim": 256,
            "gqa": 6,
            "rows": Range(lo=1, hi=8),
            **_BF16,
            "kv_dtype": ("int8", "k8v4"),
            "window": False,
            "sinks": False,
            "block_size": Range(lo=16),
        },
        {"tiles": {"1-2 rows": 1, "3-5": 2, "6-8": 3}, "bn": {"1-5": 32, "6-8": 16},
         "dims_per_wave": 64},
    ),
    Kernel(
        "attn_rows_q8",
        "attn_rows",
        "head 256 GQA 8 (Qwen3.6-35B-A3B / Qwen3.8-Flash-Next full layers), "
        "key-major LDS; routed for 2-8 rows",
        {
            "head_dim": 256,
            "gqa": 8,
            "rows": Range(lo=1, hi=8),
            **_BF16,
            "kv_dtype": ("int8", "k8v4"),
            "window": False,
            "sinks": False,
            "block_size": Range(lo=16),
        },
        {"tiles": {"1-2 rows": 1, "3-4": 2, "5-8": 4}, "groups": {"1-2": 1, "3-8": 2},
         "bn": 16, "dims_per_wave": 64},
    ),
    Kernel(
        "attn_rows_q8",
        "attn_rows",
        "head 128 GQA 16 (Muse-Glimmer); routed for 2 rows",
        {
            "head_dim": 128,
            "gqa": 16,
            "rows": Range(lo=1, hi=8),
            **_BF16,
            "kv_dtype": ("int8", "k8v4"),
            "window": False,
            "sinks": False,
            "block_size": Range(lo=16),
        },
        {"tiles": {"1 row": 1, "2": 2, "3-4": 4, "5-8": 8},
         "groups": {"1-2": 1, "3-8": 2}, "bn": {"1, 5-8": 16, "2-4": 32},
         "dims_per_wave": 32},
    ),
    Kernel(
        "kv_cache_write_i8",
        "kv_cache_write_i8",
        "vLLM's int8_per_token_head KV cache write (TRITON_ATTN "
        "do_kv_cache_update): per (token, KV head) of K and of V, scale = "
        "max(absmax / 127, 1e-6), codes round half away from zero clamped to "
        "-128..127, scattered into the packed cache with the fp32 scale; bit "
        "for bit the fork's Triton _reshape_cache_per_token_head (its two IEEE "
        "divisions and the FMA its fp fusion makes of the rounding add)",
        {"head_dim": (64, 128, 256, 512), **_BF16, "kv_dtype": "int8"},
        {"threads": 256, "rows_per_wave": 1, "elements_per_lane": "head_dim / 32"},
    ),
    Kernel(
        "kv_cache_write_k8v4",
        "kv_cache_write_k8v4",
        "asymmetric k8v4_per_token_head KV cache write (TRITON_ATTN "
        "do_kv_cache_update): symmetric per-(token, KV head) int8 K with fp32 "
        "scale (identical to kv_cache_write_i8) + asymmetric group-64 uint4 V "
        "packed 2 nibbles/byte in uint8 [B, bs, H, D/2] with packed fp16 "
        "(scale, zero) in v_scale [B, bs, H, D/64, 2]",
        {"head_dim": (64, 128, 256, 512), **_BF16, "kv_dtype": "k8v4"},
        {"threads": 256, "rows_per_wave": 1, "v_group_size": 64},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "one query per sequence, split-KV: head 256 GQA 2 (Gemma-4 sliding "
        "layers). bf16 KV scores by bf16 dot2; int8 KV by fp16 dot2 at GQA 2 "
        "and fp16 WMMA at every other geometry, the per-key scale in score and P",
        {
            "head_dim": 256,
            "gqa": 2,
            "queries": 1,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "window": (True, False),
            "sinks": False,
        },
        {"block": {"bf16": 16, "int8": 16}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "head 512 GQA 8 (Gemma-4 full layers)",
        {
            "head_dim": 512,
            "gqa": 8,
            "queries": 1,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "window": (True, False),
            "sinks": False,
        },
        {"block": {"bf16": 16, "int8": 16}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "head 256 GQA 8 (Qwen3.6-35B-A3B)",
        {
            "head_dim": 256,
            "gqa": 8,
            "queries": 1,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "window": (False,),
            "sinks": False,
        },
        {"block": {"bf16": 32, "int8": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "head 256 GQA 6 (Qwen3.8-27B)",
        {
            "head_dim": 256,
            "gqa": 6,
            "queries": 1,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "window": (False,),
            "sinks": False,
        },
        {"block": {"bf16": 16, "int8": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "head 64 GQA 4 (LFM2.5)",
        {
            "head_dim": 64,
            "gqa": 4,
            "queries": 1,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "window": (False,),
            "sinks": False,
        },
        {"block": {"bf16": 32, "int8": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "head 128 GQA 8 (Flint), 513-key sliding window or full layers; "
        "attention sinks folded in after the segments combine",
        {
            "head_dim": 128,
            "gqa": 8,
            "queries": 1,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "window": (True, False),
            "sinks": (True, False),
        },
        {"block": {"bf16": 32, "int8": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "head 128 GQA 16 (Muse-Glimmer)",
        {
            "head_dim": 128,
            "gqa": 16,
            "queries": 1,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "window": (True, False),
            "sinks": False,
        },
        {"block": {"bf16": 16, "int8": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "head 128 GQA 4 (DFlash drafts)",
        {
            "head_dim": 128,
            "gqa": 4,
            "queries": 1,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "window": (True, False),
            "sinks": False,
        },
        {"block": {"bf16": 32, "int8": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "head 256 GQA 4 (Nemotron-3.5-Bolt / Gemma-4-E4B sliding layers)",
        {
            "head_dim": 256,
            "gqa": 4,
            "queries": 1,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "window": (True, False),
            "sinks": False,
        },
        {"block": {"bf16": 32, "int8": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "head 512 GQA 4 (Nemotron-3.5-Bolt / Gemma-4-E4B full layers)",
        {
            "head_dim": 512,
            "gqa": 4,
            "queries": 1,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "window": (True, False),
            "sinks": False,
        },
        {"block": {"bf16": 16, "int8": 16}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "k8v4_per_token_head decode (int8 K + group-64 uint4 V): head 256 GQA 2",
        {
            "head_dim": 256,
            "gqa": 2,
            "queries": 1,
            **_BF16,
            "kv_dtype": "k8v4",
            "window": (True, False),
            "sinks": False,
        },
        {"block": {"k8v4": 16}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "k8v4_per_token_head decode: head 512 GQA 8",
        {
            "head_dim": 512,
            "gqa": 8,
            "queries": 1,
            **_BF16,
            "kv_dtype": "k8v4",
            "window": (True, False),
            "sinks": False,
        },
        {"block": {"k8v4": 16}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "k8v4_per_token_head decode: head 256 GQA 8",
        {
            "head_dim": 256,
            "gqa": 8,
            "queries": 1,
            **_BF16,
            "kv_dtype": "k8v4",
            "window": (False,),
            "sinks": False,
        },
        {"block": {"k8v4": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "k8v4_per_token_head decode: head 256 GQA 6",
        {
            "head_dim": 256,
            "gqa": 6,
            "queries": 1,
            **_BF16,
            "kv_dtype": "k8v4",
            "window": (False,),
            "sinks": False,
        },
        {"block": {"k8v4": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "k8v4_per_token_head decode: head 64 GQA 4",
        {
            "head_dim": 64,
            "gqa": 4,
            "queries": 1,
            **_BF16,
            "kv_dtype": "k8v4",
            "window": (False,),
            "sinks": False,
        },
        {"block": {"k8v4": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "k8v4_per_token_head decode: head 128 GQA 8 (with optional sinks)",
        {
            "head_dim": 128,
            "gqa": 8,
            "queries": 1,
            **_BF16,
            "kv_dtype": "k8v4",
            "window": (True, False),
            "sinks": (True, False),
        },
        {"block": {"k8v4": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "k8v4_per_token_head decode: head 128 GQA 16",
        {
            "head_dim": 128,
            "gqa": 16,
            "queries": 1,
            **_BF16,
            "kv_dtype": "k8v4",
            "window": (True, False),
            "sinks": False,
        },
        {"block": {"k8v4": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "k8v4_per_token_head decode: head 128 GQA 4",
        {
            "head_dim": 128,
            "gqa": 4,
            "queries": 1,
            **_BF16,
            "kv_dtype": "k8v4",
            "window": (True, False),
            "sinks": False,
        },
        {"block": {"k8v4": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "k8v4_per_token_head decode: head 256 GQA 4",
        {
            "head_dim": 256,
            "gqa": 4,
            "queries": 1,
            **_BF16,
            "kv_dtype": "k8v4",
            "window": (True, False),
            "sinks": False,
        },
        {"block": {"k8v4": 32}},
    ),
    Kernel(
        "attn_decode_bf16",
        "attn_decode",
        "k8v4_per_token_head decode: head 512 GQA 4",
        {
            "head_dim": 512,
            "gqa": 4,
            "queries": 1,
            **_BF16,
            "kv_dtype": "k8v4",
            "window": (True, False),
            "sinks": False,
        },
        {"block": {"k8v4": 16}},
    ),
    # ---------------------------------------------------- Inkling 2 Mini
    Kernel(
        "inkling_rel_attn_prefill",
        "inkling2_attention",
        "Inkling 2 relative attention for prefill (attn_prefill's REL): the "
        "sheared relative logits (or the clipped r and the relative "
        "projection, computed in the kernel for window layers), the output "
        "gate and the per-token sink in the epilogue. 16-query tiles per "
        "wave (q_tiles of them per block), one block per (KV head, query "
        "tile) over all three heads. page % block_n == 0",
        {
            "head_dim": 128,
            "gqa": 3,
            **_BF16,
            "kv_dtype": ("bf16",),
            "window": (True, False),
            "causal": True,
            "q_tiles": (2, 4),
            "block_n": (16, 32),
        },
        {"also_built": "q_tiles 1 at block_n 16"},
    ),
    Kernel(
        "inkling_rel_attn_prefill",
        "inkling2_attention",
        "the same on int8 KV (int8_per_token_head)",
        {
            "head_dim": 128,
            "gqa": 3,
            **_BF16,
            "kv_dtype": ("int8",),
            "window": (True, False),
            "causal": True,
            "q_tiles": (2, 4),
            "block_n": 32,
        },
    ),
    Kernel(
        "inkling_rel_attn_decode",
        "inkling2_rel_decode",
        "Inkling 2 relative attention for decode and verify batches, the "
        "relative logits from the sheared table, the output gate and the "
        "per-token sink: q_rows 1 is one block of 16 waves per (token, KV "
        "head), q_rows 3 and 5 one wave per (up to 3 or 5 tokens of a "
        "request, KV head, key segment) with WMMA scores and a split-KV "
        "reduce. Cache blocks of at least 16 tokens",
        {
            "head_dim": 128,
            "gqa": 3,
            "queries": Range(lo=1, hi=16),
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
            "window": (True, False),
            "causal": True,
        },
        {"block": 16, "threads": 512},
    ),
    Kernel(
        "inkling2_kv_conv",
        "inkling2_kv_conv",
        "Inkling 2 attention-prologue K / V short convolutions (W = 4 taps, "
        "static or dynamic) over the port's paged conv-state cache, then the "
        "K clip and V RMS norm per head and the KV-cache write; int8 KV gets "
        "its fp32 scale inline after each head's 128 values. KV page and "
        "conv-cache block sizes are powers of two",
        {
            "head_dim": 128,
            "conv_width": 4,
            **_BF16,
            "kv_dtype": ("bf16", "int8"),
        },
        {"tokens": 8, "threads": 128},
    ),
    Kernel(
        "nvfp4_moe_wmma",
        "inkling2_moe",
        "expert GEMM over NVFP4 experts in the pre-tiled layout: uint8 "
        "[E, N, K/2] e2m1 pairs with one e4m3 scale per 16 columns "
        "[E, N, K/16], decoded to fp16 in LDS; amax / denominator on the fp32 "
        "sums. `gammas` fuses the softcapped SwiGLU (w13, [rows, N / 2] out), "
        "`row_token` reads token rows directly. tile_rows is 64 or a multiple "
        "of 128. n % 128 == 0, k % 64 == 0",
        {
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "nvfp4",
            "group_size": (16,),
            "swiglu": (True, False),
            "tile_rows": (64, Range(lo=128, multiple=128)),
        },
        # 192: an expert's last full 128-row block also runs a remainder of
        # up to 64 rows on the weight tiles it decoded (tile_rows >= 128).
        {"block_m": (64, 128, 192), "block_n": 128, "block_k": 64},
    ),
    Kernel(
        "nvfp4_moe_gemv",
        "inkling2_moe",
        "expert GEMV over the same NVFP4 layout for routing tiles of at most "
        "16 rows (decode, verify and small batches): a block streams 128 "
        "weight rows of one expert once for all of the tile's rows. Same "
        "`gammas` and `row_token` options. n % 128 == 0, k % 64 == 0",
        {
            **_BF16,
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "nvfp4",
            "group_size": (16,),
            "swiglu": (True, False),
            "tile_rows": Range(hi=16),
        },
        {"threads": 256},
    ),
    Kernel(
        "mxfp8_moe_wmma",
        "inkling2_moe",
        "nvfp4_moe_wmma on MXFP8 experts (layers 20-23) in their native "
        "layout: e4m3 [E, N, K] with e8m0 scales [E, N, K/32]. Exact while "
        "every scale byte is in 105..134 (the caller checks). tile_rows is 64 "
        "or a multiple of 128. n % 128 == 0, k % 64 == 0",
        {
            **_BF16,
            "weight_dtype": "fp8_e4m3",
            "weight_bits": 8,
            "quant": "mxfp8",
            "group_size": (32,),
            "swiglu": (True, False),
            "tile_rows": (64, Range(lo=128, multiple=128)),
        },
        # 192: an expert's last full 128-row block also runs a remainder of
        # up to 64 rows on the weight tiles it decoded (tile_rows >= 128).
        {"block_m": (64, 128, 192), "block_n": 128, "block_k": 64},
    ),
    Kernel(
        "inkling_moe_route",
        "inkling2_moe_hip",
        "Inkling 2 MoE routing in HIP: the router as the port's chain of bf16 "
        "WMMAs per 1024-wide K group (groups summed in order, so the logits "
        "are bitwise k_group_partials'), sigmoid + bias top-8 by 64-bit sort "
        "keys, the port's renormalized weights, and the tile layout with each "
        "expert's rows in token order. Up to 64 tokens one launch (the last "
        "router block selects and places); more: a block per 32 tokens runs "
        "the whole router and selection (x16 gets x as fp16 for the GEMM), "
        "then a block per local expert ranks its rows by ballots. No row "
        "copies: the expert kernels read x[row_token[r]]",
        {
            **_BF16,
            "tokens": Range(lo=1),
            "top_k": (8,),
            "experts": Range(hi=256),
            "local_experts": Range(lo=1, hi=256),
            "hidden": Range(multiple=128),
        },
        {"threads": 256, "small_max_tokens": 64, "select_rows": 32},
    ),
    Kernel(
        "inkling_moe_combine",
        "inkling2_moe_hip",
        "Inkling 2 MoE combine: each token's top-k down rows summed in slot "
        "order in fp32 from zero (absent slots add nothing), rounded once to "
        "bf16 (the port's _combine_kernel, bitwise). hidden % 8 == 0",
        {**_BF16, "top_k": Range(lo=1, hi=8)},
        {"threads": 256},
    ),
    Kernel(
        "inkling_moe_gemv",
        "inkling2_moe_hip",
        "expert GEMV for routing tiles of at most 16 rows on NVFP4 "
        "(pre-tiled; nvfp4_moe_gemv's arithmetic, bitwise) or MXFP8 experts "
        "(e4m3 as exact fp16, v_dot2_f32_f16 per 32-column block, then the "
        "e8m0 scale). Epilogues: the softcapped SwiGLU with the routing "
        "weight (w13), or the combine (w2: the last of a column block's "
        "items sums the tokens' slots). n % 128 == 0, k % 64 == 0",
        {
            **_BF16,
            "quant": ("nvfp4", "mxfp8"),
            "swiglu": (True, False),
            "combine": (True, False),
            "tile_rows": Range(hi=16),
        },
        {"threads": 256, "k_chunk": 576},
    ),
    Kernel(
        "inkling_moe_gemm",
        "inkling2_moe_gemm_v2",
        "grouped expert GEMM v2 on NVFP4 (pre-tiled) or MXFP8 experts, fp16 "
        "WMMA: a block takes up to 32 / 128 / 256 rows of one expert (cfg "
        "1 / 2 / 3) so a weight tile is decoded once per chunk, 64 x 32 wave "
        "tiles on the larger configs, wave rows without rows skipped. fp16 or "
        "bf16 activations; plain bf16, SwiGLU bf16 or SwiGLU fp16 output, or "
        "w2 fused combine (fp32 atomicAdd into comb_acc [T, N], last chunk "
        "block reduces to bf16 out). "
        "Bitwise nvfp4_moe_wmma / mxfp8_moe_wmma (same decode, same K order) "
        "without fused combine. "
        "MXFP8 exact while every scale byte is in 105..134 (the caller "
        "checks). n % 128 == 0, k % 64 == 0",
        {
            "act_dtype": ("bf16", "fp16"),
            "quant": ("nvfp4", "mxfp8"),
            "swiglu": (True, False),
            "combine": (True, False),
            "tile_rows": (16, 32, 64, Range(lo=128, multiple=128)),
        },
        {"block_m": (32, 128, 256), "block_n": 128, "block_k": 64},
    ),
    Kernel(
        "inkling_moe_decode",
        "inkling2_moe_decode",
        "the whole Inkling 2 MoE layer for up to 64 tokens in one launch: "
        "persistent blocks take router, w13 and w2 items by ticket (an item "
        "waits only for lower tickets, so no co-residency is assumed and it "
        "is graph-safe), the last router item selects and lays out, w2 items "
        "start when their tile's w13 is done, and each column block's last w2 "
        "item runs the combine. Outputs bitwise inkling_moe_route + "
        "inkling_moe_gemv",
        {
            **_BF16,
            "tokens": Range(lo=1, hi=64),
            "top_k": (8,),
            "quant": ("nvfp4", "mxfp8"),
            "tile_rows": Range(hi=16),
        },
        {"threads": 256},
    ),
    Kernel(
        "inkling_loop_blend",
        "inkling2_loop_hip",
        "the Inkling 2 loop message controllers (Inkling2LoopDecoderLayer."
        "blend) for 1-64 tokens in one launch: persistent blocks take items "
        "by ticket (down: the pair norms and a 128-column split of "
        "bf16(pair) @ down.T; reduce: hidden = bf16 of the splits summed in "
        "order; blend: gain / forget of 64 columns, the unfused blend; norm: "
        "the RMSNorm), each waiting only for lower tickets. Fixed summation "
        "orders (deterministic); within BF16_REORDER of the Triton paths, "
        "which sum the split-K partials in other orders. rank 64, "
        "hidden % 256 == 0, <= 64 streams",
        {
            "dtype": "fp32",
            "weight_dtype": "bf16",
            "tokens": Range(lo=1, hi=64),
            "streams": Range(lo=1, hi=64),
            "rank": (64,),
            "hidden": Range(multiple=256),
        },
        {"threads": 256, "split_cols": 128, "blend_cols": 64, "norm_cols": 256},
    ),
    Kernel(
        "inkling_loop_big",
        "inkling2_loop_big",
        "opt-in (STRIX_ENABLE=inkling2_loop_big): the Inkling 2 loop message "
        "controllers for batches of STRIX_INKLING2_LOOP_BIG_MIN_TOKENS.._MAX_TOKENS "
        "(65-384, where it beats the Triton paths), a block per 16 rows of a stream: the row norms, down on bf16 "
        "WMMA (a K slice per wave, partials summed in a fixed order, hidden "
        "rounded once), up on WMMA with the blend kept in registers (x and "
        "gain / forget never stored), the RMSNorm. A row's bits do not depend "
        "on the batch; within p4_parity.LOOP_BF16_HIDDEN of the Triton paths "
        "(closer to fp64 than they are). rank 64, hidden % 256 == 0 and <= 2304, "
        "<= 64 streams",
        {
            "dtype": "fp32",
            "weight_dtype": "bf16",
            "tokens": Range(lo=1),
            "streams": Range(lo=1, hi=64),
            "rank": (64,),
            "hidden": Range(hi=2304, multiple=256),
        },
        {"threads": 512, "rows": 16},
    ),
    Kernel(
        "inkling2_route_fused",
        "inkling2_route",
        "(Triton, python/strix_vllm/inkling2_moe.py) Inkling 2 MoE routing "
        "for decode and verify batches in one launch: split-K router "
        "programs (16 experts x one 1024-wide K group each, the port's "
        "chain of 128-wide bf16 dots, so the logits are bitwise its "
        "k_group_partials), the last to finish selects every token's top-k "
        "and lays out its rows (the port's selection and weight math: same "
        "experts, same weights). A second launch copies the bf16 rows when "
        "w13 does not read token rows directly",
        {
            **_BF16,
            "tokens": Range(lo=1, hi=16),
            "top_k": (1, 2, 4, 8, 16),
            "local_experts": Range(lo=1, hi=256),
        },
        {"block_m": 16, "block_n": 16, "block_k": 128, "threads": 128},
    ),
    Kernel(
        "raon1_moe_decode",
        "raon1_route",
        "(Triton, python/strix_vllm/raon1_mini_kernels.py) Raon-1-mini MoE "
        "for decode and verify batches in four launches: Inkling 2's split-K "
        "router programs, the last to finish selecting every token's top-6 "
        "(sigmoid + selection bias, top 8 sort keys with two lanes dropped) "
        "and the renormalized weights; per-(token, slot) MXFP8 GEMVs (w13 "
        "with the SiTU-GLU in its epilogue, w2), no expert layout; a combine "
        "that adds the slots in fp32 in slot order, then the shared expert "
        "and the steering vector, each rounded as the fork rounds them",
        {
            **_BF16,
            "tokens": Range(lo=1, hi=16),
            "top_k": Range(lo=1, hi=8),
            "weight_format": "mxfp8",
        },
        {"route_block_n": 16, "gemv_block_n": 32, "gemv_block_k": (128, 64)},
    ),
    Kernel(
        "kda_decode_bf16",
        "raon1_kda_decode",
        "Raon-1-mini RDA recurrence at decode (one token per request) and "
        "speculative verify (a request's draft positions from the slot of its "
        "last accepted one, each position's state to its slot): per-key-channel "
        "decay lb * sigmoid(exp(A_log) (g + dt_bias)), beta sigmoid, the RDA v "
        "scale folded in (bf16(v * scale)), l2-normalized q / k, fp32 state in "
        "registers for the request's tokens (a workgroup per request x head, "
        "16 rows x 4 columns per thread), row sums by wave reduce-scatter",
        {
            "head_dim": 128,
            **_BF16,
            "state_dtype": ("fp32", "bf16"),
            "tokens_per_request": Range(lo=1, hi=8),
        },
        {"threads": 256, "rows_per_thread": 16, "cols_per_thread": 4},
    ),
    Kernel(
        "raon_moe_mxfp8_decode",
        "raon1_moe_hip",
        "Raon-1-mini MXFP8 experts (e4m3, e8m0 scale per 32 k) for decode "
        "and verify batches between the raon1_route route and combine: w13 "
        "(interleaved gate / up rows, bf16-rounded sums, SiTU-GLU in the "
        "epilogue) and w2, each touched expert's rows read once for up to tb "
        "tokens routed to it (moe_decode's leader-slot routing, no layout). "
        "Exact products (e4m3 -> bf16 via fp16, v_dot2_f32_bf16), fp32 sums "
        "in an order fixed by the lane mapping alone. On the raon1_moe_ktile "
        "layout (a 5-D weight view) a second kernel: a lane's 16-k slice of "
        "1-2 rows across K, 4 lanes per row, a block's own tokens only",
        {
            **_BF16,
            "tokens": Range(lo=1, hi=64),
            "top_k": Range(lo=1, hi=8),
            "weight_format": "mxfp8",
            "k": (2560, 1088),
        },
        {
            "threads": 256,
            "rows_per_wave": {"w13": 16, "w2": 8},
            "loads_in_flight_per_wave": {"w13": 10, "w2": 17},
            "token_width": (1, 2, 4, 8),
        },
    ),
    Kernel(
        "raon_moe_w4_decode",
        "raon1_moe_w4_hip",
        "Raon-1-mini W4A16-g32 (compressed-tensors pack-quantized) experts "
        "for decode and verify batches between the raon1_route route and "
        "combine: w13 (interleaved gate / up rows, SiTU-GLU in the epilogue) "
        "and w2, each touched expert's rows read once for up to tb tokens "
        "routed to it (moe_decode's leader-slot routing, no layout). Weights "
        "packed int32 [E, N, K/8] (uint8 [E, N, K/2] byte view) with bf16 "
        "scales [E, N, K/32]; each nibble unpacked to exact signed bf16 "
        "(q - 8), v_dot2_f32_bf16 products summed per 32-k group and scaled "
        "once in fp32 in an order fixed by the lane mapping alone. Row-major "
        "layout only (no ktile view); w13 tb <= 8, w2 tb <= 8",
        {
            **_BF16,
            "tokens": Range(lo=1, hi=64),
            "top_k": Range(lo=1, hi=8),
            "weight_format": "w4a16",
            "group_size": (32,),
            "k": (2560, 1088),
        },
        {
            "threads": 256,
            "rows_per_wave": {"w13": 16, "w2": 16},
            "loads_in_flight_per_wave": {"w13": 10, "w2": 17},
            "token_width": (1, 2, 4, 8),
        },
    ),
    Kernel(
        "raon_moe_w8_decode",
        "raon1_moe_w8_hip",
        "Raon-1-mini W8A16 (compressed-tensors pack-quantized uint8b128, "
        "group_size 32 / 64 / 128) routed experts for decode and verify "
        "batches between the raon1_route route and combine: w13 (interleaved "
        "gate / up rows, SiTU-GLU in the epilogue) and w2, each touched "
        "expert's rows read once for up to tb tokens routed to it. Weights "
        "packed int32 [E, N, K/4] (uint8 [E, N, K] byte view, stored q + 128) "
        "with bf16 scales [E, N, K/group_size]; each byte unpacked to exact "
        "signed bf16 (q - 128), v_dot2_f32_bf16 products summed per 16-k "
        "slice and scaled once in fp32 in an order fixed by the lane mapping "
        "alone. Row-major layout; w13 tb <= 4, w2 tb <= 4",
        {
            **_BF16,
            "tokens": Range(lo=1, hi=64),
            "top_k": Range(lo=1, hi=8),
            "weight_format": "w8a16",
            "group_size": (32, 64, 128),
            "k": (2560, 1088),
        },
        {
            "threads": 256,
            "rows_per_wave": {"w13": 16, "w2": 8},
            "loads_in_flight_per_wave": {"w13": 10, "w2": 17},
            "token_width": (1, 2, 4),
        },
    ),
    Kernel(
        "raon_situ_glu_interleaved",
        "raon1_ct_prefill_hip",
        "Raon-1-mini SiTU-GLU of interleaved (gate, up) column pairs "
        "[R, 2I] bf16 -> [R, I] bf16 on the compressed-tensors prefill path "
        "(M > 64 tokens), between the fork's Triton W4A16 grouped GEMMs: bit "
        "for bit the fork's eager fp32 situ_glu_interleaved (every fp32 op "
        "rounded on its own, device-library tanhf / expf as eager PyTorch's "
        "fp32 kernels call them, one round-to-nearest-even bf16 store). One "
        "4-byte load and one bf16 store per output element. On by default "
        "(STRIX_DISABLE=raon1_ct_prefill_hip keeps the fork's eager fp32 "
        "pointwise chain)",
        {**_BF16},
        {"threads": 256, "elems_per_thread": 1},
    ),
    Kernel(
        "raon_moe_sweep",
        "raon1_moe_sweep",
        "Raon-1-mini MXFP8 experts (ktile layout) for decode and verify "
        "batches as a persistent grid (blocks, a multiple of the CU count, all "
        "resident) over the call's units: (expert pass of up to tb slots, "
        "group of 128 / 64 rows, K chunk), dealt as equal contiguous ranges; "
        "the slots (<= 512) grouped by expert on the device, so verify rows "
        "and requests that share an expert read its weights once per tb "
        "slots (tb 16 for w13: STRIX_ENABLE=raon1_verify_grouped); "
        "each wave keeps D 512-byte weight loads in flight across unit "
        "boundaries (one ramp and drain per launch), activations and scale "
        "bytes staged in LDS one unit ahead. The ktile kernel's per-lane "
        "arithmetic: whole K (kchunk = K / 64) gives its bits; split K writes "
        "fp32 partials that the block finishing a group last adds in K order "
        "(counters left zeroed), the same bits for any grid. w13 with the "
        "SiTU-GLU epilogue, w2. On by default (STRIX_DISABLE=raon1_moe_sweep)",
        {
            **_BF16,
            "tokens": Range(lo=1, hi=64),
            "top_k": Range(lo=1, hi=8),
            "weight_format": "mxfp8",
            "k": (2560, 1088),
        },
        {
            "threads": 256,
            "rows_per_unit": {"w13": 128, "w2": 64},
            "kchunk": {"w13": (40, 20, 10, 8, 4, 2), "w2": (17,)},
            "loads_in_flight_per_wave": {"w13": 10, "w2": 17},
            "token_width": {"w13": (1, 2, 4, 8, 16), "w2": (1, 2, 4, 8)},
        },
    ),
    Kernel(
        "raon_route_bf16",
        "raon1_route_hip",
        "Raon-1-mini router + top-k of <= 64 tokens in one launch, bit for "
        "bit the Triton route: one wave per (16-expert tile, 1,024-wide K "
        "group, 16-token row block) runs the same 64-step bf16 WMMA chain "
        "from zero; the row block's last wave sums the groups in order and "
        "selects the top 8 sort keys (sigmoid + bias, ties to the lower "
        "expert) by wave max, renormalized weights by the Triton sum's "
        "butterfly. On by default (STRIX_DISABLE=raon1_route_hip)",
        {
            **_BF16,
            "tokens": Range(lo=1, hi=64),
            "top_k": Range(lo=1, hi=8),
            "experts": (32, 64, 128, 256),
        },
        {"threads": 32, "block_n": 16, "group_k": 1024, "k_steps_in_flight": 8},
    ),
    Kernel(
        "raon_combine_bf16",
        "raon1_combine_hip",
        "Raon-1-mini combine, bit for bit the Triton combine: per token the "
        "slots' bf16 rows times their fp32 weights added in slot order "
        "(acc + v * w, no fma), rounded, then + shared and + alpha * steer, "
        "each rounded. On by default (STRIX_DISABLE=raon1_combine_hip)",
        {**_BF16, "top_k": Range(lo=1)},
        {"threads": 256, "cols_per_block": 512},
    ),
    Kernel(
        "raon_rda_value_scale",
        "raon1_rda_hip",
        "Raon-1-mini RDA write gate as a value scale, bit for bit the Triton "
        "kernel: exp(logsigmoid(b + w) - logsigmoid(b)) in fp32 of the bf16 "
        "column slices. On by default (STRIX_DISABLE=raon1_rda_hip)",
        {**_BF16},
        {"threads": 64},
    ),
    Kernel(
        "raon_rda_scale_v",
        "raon1_rda_hip",
        "Raon-1-mini RDA v times the per-head value scale, rounded once to "
        "bf16, bit for bit the Triton kernel (8 bf16 per thread). On by default "
        "(STRIX_DISABLE=raon1_rda_hip)",
        {**_BF16, "head_dim": Range(lo=8, multiple=8)},
        {"threads": 256, "elems_per_thread": 8},
    ),
    Kernel(
        "raon_route_layout",
        "raon1_prefill_route",
        "Raon-1-mini MoE routing and tile-padded layout in HIP: bf16 WMMA "
        "router over 1024-wide K groups summed in order, sigmoid + bias "
        "selection (ties to lower expert), renormalized sigmoid weights "
        "* route_scale, and optional fp16 conversion x16. Single launch for "
        "T <= 64; select (32 tokens x 128 experts per block) + ballot-ranked "
        "place (8 waves per block) for T > 64. STRIX_DISABLE=raon1_prefill_route",
        {
            **_BF16,
            "tokens": Range(lo=1),
            "top_k": Range(lo=1, hi=8),
            "experts": Range(lo=1, hi=256),
            "hidden": Range(lo=16, multiple=16),
        },
        {"threads": 256, "small_max_tokens": 64, "select_rows": 32},
    ),
    Kernel(
        "raon_moe_mxfp8_wmma",
        "raon1_moe_prefill",
        "Raon-1-mini MXFP8 experts at prefill sizes: mxfp8_moe_wmma's fp16 "
        "WMMA grouped GEMM (routing layout, M128 / M128+64 / M64 launches, "
        "e4m3 -> fp16 decode in LDS staging, exact while every scale byte is "
        "in 105..134) as a Raon-only copy. 16-row tiles past a block's rows "
        "are skipped (WMMA, A fragments, staging, epilogue); w13 writes its "
        "SiTU-GLU output as fp16 (the bf16-rounded values, exact) and w2 "
        "stages fp16 activations without conversion; two K tiles in flight "
        "in registers behind LDS-only barriers, a block's 16-row tiles "
        "alternating between warp rows; reads rows or the raon1_moe_ktile "
        "layout (a 5-D weight view, one 8 KiB block per K tile, same bits). "
        "n % 128 == 0, k % 64 == 0",
        {
            **_BF16,
            "weight_dtype": "fp8_e4m3",
            "weight_bits": 8,
            "quant": "mxfp8",
            "group_size": (32,),
            "swiglu": (True, False),
            "tile_rows": (64, Range(lo=128, multiple=128)),
        },
        {"block_m": (64, 128, 192), "block_n": 128, "block_k": 64},
    ),
    # ----------------------------------------------------- quantized dense
    Kernel(
        "w8a16_skinny_gemm",
        "w8a16",
        "decode GEMM (M <= 5) on the raw uint8b128 weight bytes, no "
        "activation quantize; the weight copy is skipped entirely. K % 16 == 0",
        {
            "weight_bits": 8,
            "group_size": (0, 32, 64, 128),
            "rows": Range(hi=5),
            "dtype": ("bf16", "fp16"),
        },
    ),
    Kernel(
        "fp8_skinny_gemm",
        "fp8",
        "decode and verify GEMM (1-16 rows) on float8_e4m3fn weights with the "
        "checkpoint's fp32 128x128 block scales [ceil(N/128), K/128] (or "
        "row-expanded [N, K/128]), or per-channel fp32 [N] scales; e4m3 bytes "
        "decode to fp16 or bf16 lanes with shifts and masks, activations staged "
        "in their own dtype and dotted with v_dot2_f32_f16 / _bf16 (a bf16 "
        "activation never rounds through fp16). "
        "One workgroup per 8 x YT rows; the plugin picks the tile and whether to "
        "run it at all per shape and row count from a measured table "
        "(strix_vllm/fp8.py SKINNY_TABLE), cfg -1 by rows. The original "
        "persistent kernel is cfg 0 (1-8 rows, row-expanded scales), and every "
        "tile is bitwise equal to it. "
        "K % 128 == 0 (block), K % 16 (per channel)",
        {
            "weight_bits": 8,
            "weight_dtype": "fp8_e4m3",
            "group_size": (0, 128),
            "rows": Range(hi=16),
            "dtype": ("bf16", "fp16"),
        },
        {
            "cfgs": "-1 auto | 0 original | 1..12 (YT 1/2/4, UNRL 1/2, LDS cap "
            "32/64 KiB), YT fastest; YT 4 runs as 2 from 13 rows (12 at UNRL 2)",
        },
    ),
    Kernel(
        "fp8_wmma_gemm",
        "fp8",
        "mid-size GEMM: float8_e4m3fn weights with 128x128 block scales "
        "decoded to bf16 as they are staged into LDS, plain bf16 WMMA main "
        "loop (clone of mxfp4_wmma_gemm). Reads each weight tile once per "
        "m-block at one byte, against five for dequant + hipBLASLt. Per-channel "
        "fp32 [N] scales are applied in the epilogue. K % 128 == 0 (block), "
        "K % 64 (per channel)",
        {
            "weight_bits": 8,
            "weight_dtype": "fp8_e4m3",
            "group_size": (0, 128),
            "rows": Range(lo=6),
            "dtype": "bf16",
        },
    ),
    Kernel(
        "fp8_wmma_gemm_raw",
        "fp8",
        "mid-size GEMM over float8_e4m3fn weights with fp16 activations: the "
        "e4m3 bytes are widened to fp16 with integer ops only, the fp16 WMMA runs "
        "on the raw values and each K step is folded into the fp32 accumulator "
        "with its 128x128 block scale (per-channel [N] scales: once at the end); "
        "bf16 output. K % 128 == 0 (block), K % 64 (per channel)",
        {
            "weight_bits": 8,
            "weight_dtype": "fp8_e4m3",
            "group_size": (0, 128),
            "rows": Range(lo=6),
            "dtype": "fp16",
        },
    ),
    Kernel(
        "fp8_wmma_gemm_raw_cfg",
        "fp8_tile_sweep",
        "fp8_wmma_gemm_raw on one of the fixed tile configs, for "
        "bench/kernels/fp8_gemm.py",
        {"weight_bits": 8, "weight_dtype": "fp8_e4m3", "group_size": (0, 128), "dtype": "fp16"},
        {"cfg": "0..9"},
    ),
    Kernel(
        "fp8_wmma_gemm_cfg",
        "fp8_tile_sweep",
        "fp8_wmma_gemm on one of the fixed tile configs, for "
        "bench/kernels/fp8_gemm.py",
        {"weight_bits": 8, "weight_dtype": "fp8_e4m3", "group_size": (0, 128), "dtype": "bf16"},
        {"cfg": "0..9"},
    ),
    Kernel(
        "fp8_dequant",
        "fp8_dequant",
        "float8_e4m3fn [N, K] + 128x128 block or per-channel scales -> bf16 "
        "[N, K], exact "
        "(the bf16 holds the same value). For prefill M the plugin decodes "
        "once and runs hipBLASLt (gfx1151 has no fp8 WMMA)",
        {"weight_bits": 8, "weight_dtype": "fp8_e4m3", "group_size": (0, 128), "dtype": "bf16"},
        {"threads": 256},
    ),
    Kernel(
        "w8a16_stream_gemm",
        "dense_w8_verify",
        "dense_w8 int8 copies (uint8b128, bf16 scales per 128-k group or per "
        "channel) at 1-64 rows, served past w8a16_skinny_gemm's rows "
        "(speculative verify, batched decode): bf16 WMMA with the weights "
        "streamed into registers once for all rows (a wave per 16 columns, "
        "no duplicate loads across the half-waves, 256-k units with the next "
        "in flight), exact q - 128 bf16 weights, activations "
        "staged in LDS as A fragments, split-K with an in-order last-block "
        "sum for small N. No activation quantization",
        {
            "weight_bits": 8,
            "group_size": (0, 128),
            "rows": Range(lo=1, hi=64),
            "dtype": "bf16",
        },
        {"waves": 8, "cols_per_wave": 16, "stage_k": 128, "split_k": (1, 2, 3, 4)},
    ),
    Kernel(
        "w8a8_wmma_gemm",
        "w8a16",
        "prefill GEMM: int8 activations quantized per (row, 128-element "
        "group) inside the op, native iu8 WMMA, fp32 group-scale fold. "
        "K % 128 == 0",
        {
            "weight_bits": 8,
            "group_size": (0, 128),
            "rows": Range(lo=6),
            "dtype": ("bf16", "fp16"),
        },
        {
            "tile": "16/32/64/128 rows by batch x 128 cols, 8 waves: the "
            "smallest tile that still covers M in one m-block, because a "
            "second m-block re-reads the whole weight matrix",
            "lds_kb": "36 / 40 / 48 / 64",
            "raster": "8 x n grouped (a wave shares the weight tile via L2)",
            "note": "operand-traffic bound, so the tile's reuse factor is the "
            "whole story: batch 40 streams 68 GB/s at BM 32 against 172 at "
            "BM 64, and BNF 2 does not help",
        },
    ),
    Kernel(
        "w4a16_wmma_gemm",
        "w4a16",
        "prefill GEMM at 32-element groups and prefill sizes: bf16 dequant of "
        "the int4 weights inside the kernel, bf16 WMMA; 1.16-1.24x the W4A8 "
        "op from M ~512. K % 64 == 0",
        {
            "weight_bits": 4,
            "group_size": 32,
            "rows": Range(lo=129),
            "dtype": "bf16",
            "scale_dtype": "bf16",
        },
    ),
    Kernel(
        "w4a16_stream_gemm",
        "w4a16",
        "speculative-verify GEMM with several requests (8-64 rows at group "
        "128; the op takes 1-64) on vLLM's skinny int4 layout, fp16/bf16 "
        "activations (no int8 quantize, unlike w4a8_wmma_gemm): bf16/fp16 "
        "WMMA, a wave owns 16 weight rows for the whole of K and reads them "
        "straight into registers, so every weight byte is read once for all "
        "rows and decoded once; the activation rows are staged in LDS as WMMA "
        "fragments, shared by the 8 waves of a workgroup. bf16: weights "
        "staged as the exact 128 + q, the group sum starts at -136 * row sum "
        "and the group scale folds it into fp32 (fp16: exact q - 8). Split-K "
        "over up to 4 workgroups when N / 128 fills the WGPs unevenly (the "
        "last split to finish adds the partials in split order). "
        "K % 256 == 0, N >= 2048 (fewer columns stay on the skinny / W4A8 "
        "ops). STRIX_DISABLE=w4a16_stream keeps those ops",
        {
            "weight_bits": 4,
            "group_size": 128,
            "rows": Range(lo=8, hi=64),
            "dtype": ("bf16", "fp16"),
            "n": Range(lo=2048),
            "k": Range(lo=256, multiple=256),
        },
        {
            "tile": "16 * ceil(M / 16) rows (48 staged as 64) x 128 cols, "
            "8 waves x 16 cols, 256 k per weight stage (two register "
            "buffers), A chunk 256 k (128 k at 33-64 rows), double buffered",
            "lds_kb": "16-17 at 1-16 rows, 33-34 at 17-64 rows",
            "cfgs": "-1 auto | bit 0: no K stagger between workgroups | "
            "bits 1-3: split-K count (0 auto) | bit 4: permlanex16 weight "
            "exchange instead of duplicate loads at 33-64 rows",
        },
    ),
    Kernel(
        "w4a16_stream_gemm",
        "w4a16",
        "the same op at 32 / 64-element groups, from 9 rows (the skinny op "
        "is ahead at 8 on gemma-4-31B QAT)",
        {
            "weight_bits": 4,
            "group_size": (32, 64),
            "rows": Range(lo=9, hi=64),
            "dtype": ("bf16", "fp16"),
            "n": Range(lo=2048),
            "k": Range(lo=256, multiple=256),
        },
    ),
    Kernel(
        "w4a16_skinny_gemm",
        "w4a16",
        "decode and speculative-verify GEMM (1-14 rows) on vLLM's skinny int4 "
        "layout, fp16/bf16 activations (no int8 quantize): lanes run along K "
        "with 16-byte weight loads, so every weight byte is read once for all "
        "rows; activation rows staged in LDS per K chunk. Exact (q - 8) decode, "
        "fp32 accumulation. K % 32 == 0",
        {
            "weight_bits": 4,
            "group_size": (0, 32, 64, 128),
            "rows": Range(lo=1, hi=14),
            "dtype": ("bf16", "fp16"),
        },
        {
            "tile": "8 waves x 4 rows per wave (1 row when N gives fewer than "
            "two workgroups per WGP), 1024 k per wave pass, next pass "
            "prefetched into a second register buffer",
            "lds_kb": "M x K chunk x 2 B, at most 32 (cfg bit 1: 64)",
            "cfgs": "-1 auto | bit 0: one row per wave | bit 1: 64 KiB chunks",
        },
    ),
    Kernel(
        "w4a16_skinny_gemm",
        "inkling2_w4_skinny",
        "Inkling 2 attention projections' int4-g32 decode and verify copies "
        "(STRIX_INKLING2_W4) on this kernel instead of vLLM's "
        "wvSplitK_int4_g: same weights, another fp32 summation order, a "
        "row's output the same bits at every row count",
        {
            "weight_bits": 4,
            "group_size": (32,),
            "rows": Range(lo=1, hi=16),
            "dtype": "bf16",
        },
        {"cfgs": "linear._w4_skinny_cfg"},
    ),
    Kernel(
        "w4a16_skinny_gemm",
        "inkling2_w4_qkv",
        "Inkling 2 q / k / v projections from three inputs (full layers, "
        "loop passes after the first) as one call: the inputs' 3T rows "
        "against the whole qkvr copy, keeping q-side columns of rows "
        "[0, T), k of [T, 2T) and v of [2T, 3T). An output's sum does not "
        "depend on the row count: bitwise three calls of the kernel",
        {
            "weight_bits": 4,
            "group_size": (32,),
            "rows": Range(lo=3, hi=15),
            "dtype": "bf16",
        },
        {"rows": "3 x tokens (<= 5 tokens)"},
    ),
    Kernel(
        "w2a16_skinny_gemm",
        "w2a16",
        "W2A16 asymmetric int2 skinny GEMM for 1-16 rows (packed uint8 [N, K/4], "
        "int32 [N, K/group] packed (scale, min_val) in x dtype; group 64 or 128). "
        "Zero-shift v_perm_b32 unpack with dot(a, 1) activation-sum trick.",
        {
            "weight_bits": 2,
            "group_size": (64, 128),
            "rows": Range(lo=1, hi=16),
            "dtype": ("bf16", "fp16"),
        },
        {"notes": "csrc/gemm/w2a16_skinny_gemm.hip"},
    ),
    Kernel(
        "w4a8_wmma_gemm",
        "w4a16",
        "prefill GEMM: int4 weights unpacked into LDS (nibble + 120), int8 "
        "activations, iu8 WMMA; the W4 variant of the W8A8 kernel. "
        "K % 128 == 0",
        {
            "weight_bits": 4,
            "group_size": (0, 32, 128),
            "rows": Range(lo=15),
            "dtype": ("bf16", "fp16"),
        },
    ),
    Kernel(
        "mxfp4_wmma_gemm",
        "mxfp4",
        "MXFP4 W4A16 GEMM: the Quark checkpoint's packed e2m1 nibbles "
        "[N, K/2] with e8m0 bytes [N, K/32] are decoded to bf16 as they are "
        "staged into LDS (the scale folded into the exponent) and the main "
        "loop is a plain bf16 WMMA GEMM, so weights are read in place - no "
        "per-forward dequantized copy and no activation QDQ. K % 128 == 0",
        {
            "weight_bits": 4,
            "group_size": 32,
            "dtype": "bf16",
            "scale_dtype": "e8m0",
        },
        {
            "tile": "16/32/64/128 rows by batch x 128 cols, 4-8 waves: the "
            "smallest tile that still covers M in one m-block, because a "
            "second m-block re-reads the whole weight matrix",
            "lds_kb": "18 / 23 / 28 / 37",
            "note": "decode is a pure weight stream, so the tile is occupancy: "
            "127.5 ms/step on gemma-4-31B at 512 context with 18.1 GiB of "
            "weights, against 271 ms and 59.2 GiB for the emulation's bf16 "
            "copy; a CTA that starts its K loop at a different chunk stops "
            "power-of-two row strides camping on one DRAM channel (22 -> "
            "120 GB/s at K = 8192). M <= 2 dispatches to mxfp4_gemv instead "
            "(177-201 vs 125-135 GB/s at M=1, 103.0 vs 127.5 ms/step on the "
            "model)",
        },
    ),
    Kernel(
        "mxfp4_wmma_gemm_cfg",
        "mxfp4_tile_sweep",
        "bench-only: the MXFP4 GEMM pinned to one tile config instead of the "
        "tile-by-batch choice, for bench/kernels/mxfp4_gemm.py",
        {"weight_bits": 4, "group_size": 32, "dtype": "bf16"},
        {
            "cfgs": "0 (16,128,1,4) | 1 (16,64,1,4) | 2 (32,128,2,4) | "
            "3 (64,128,2,4) | 4 (128,128,4,2) | 5 (128,256,4,4) | "
            "6 (64,256,2,8) | 7 (128,128,2,4) | 8 (16,256,1,4) | "
            "9 (32,64,1,4) | 10 (16,64,1,2) | 11 (16,128,1,2) | "
            "12 (64,64,1,4) | 13 (16,32,1,2) | 14..19 the same with BK 128"
        },
    ),
    Kernel(
        "mxfp4_gemv",
        "mxfp4_gemv",
        "MXFP4 W4A16 GEMV for M <= 8: one warp per output row, weights "
        "decoded in registers straight from the packed stream, A staged in "
        "LDS and shared by eight rows. Prototype for the decode step, where "
        "the WMMA tile stages 16 A rows for one real row",
        {"weight_bits": 4, "group_size": 32, "dtype": "bf16", "m_max": 8},
        {"rows_per_block": 8, "k_chunk": 1024},
    ),
    Kernel(
        "mxfp4_dequant",
        "mxfp4_dequant",
        "MXFP4 [N, K/2] + e8m0 [N, K/32] -> bf16 [N, K], the GEMM's exact "
        "nibble decode, one thread per 32-value block. For prefill M the "
        "plugin decodes once and runs hipBLASLt instead of re-decoding every "
        "weight tile once per 128-row M block",
        {"weight_bits": 4, "group_size": 32, "dtype": "bf16"},
        {"threads": 256},
    ),
    Kernel(
        "lut16_wmma_gemm",
        "lut16",
        "LUT16-G32 W4A16 GEMM: sign-magnitude 16-level Lloyd-Max Gaussian "
        "nibbles [N, K/2] with bf16 scales [N, K/32] decoded via v_perm_b32 "
        "as they are staged into LDS into a bf16 WMMA main loop. K % 128 == 0",
        {
            "weight_bits": 4,
            "group_size": 32,
            "dtype": "bf16",
            "scale_dtype": "bf16",
        },
        {"tile": "16/32/64/128 rows by batch x 32/64/128 cols, wave32"},
    ),
    Kernel(
        "lut16_stream_gemm",
        "lut16_stream",
        "LUT16-G32 W4A16 WMMA stream GEMM for 1-64 rows (K % 256 == 0): "
        "nontemporal weight loads straight into registers, zero LDS weight "
        "traffic, v_perm_b32 decode, split-K <= 4",
        {
            "weight_bits": 4,
            "group_size": 32,
            "dtype": "bf16",
            "scale_dtype": "bf16",
            "rows": Range(1, 64),
        },
        {"tile": "8 waves, 256-k stage, zero LDS weights, split-K <= 4"},
    ),
    Kernel(
        "lut16_gemv",
        "lut16_gemv",
        "LUT16-G32 W4A16 GEMV for M <= 8: one warp per output row, weights "
        "decoded in registers via v_perm_b32 into bf16x2 pairs, bf16 group-32 "
        "scale applied per block in fp32",
        {
            "weight_bits": 4,
            "group_size": 32,
            "dtype": "bf16",
            "scale_dtype": "bf16",
            "m_max": 8,
        },
        {"rows_per_block": 16, "k_chunk": "2048 (M<=4) / 1024 (M>4)"},
    ),
    Kernel(
        "lut16_dequant",
        "lut16_dequant",
        "LUT16-G32 [N, K/2] + bf16 [N, K/32] -> bf16 [N, K], exact nibble "
        "decode matching lut16_wmma_gemm for large-M hipBLASLt prefill and "
        "XDNA2 NPU slice extraction",
        {"weight_bits": 4, "group_size": 32, "dtype": "bf16", "scale_dtype": "bf16"},
        {"threads": 256},
    ),
    Kernel(
        "w5_wmma_gemm",
        "w5",
        "W5A16-G32 GEMM: packed 5-bit split 4+1 signed integers [N, K*5/8] "
        "(u - 16 in [-16..15]) with bf16 scales [N, K/32] decoded as they are "
        "staged into LDS into a bf16 WMMA main loop. K % 128 == 0",
        {
            "weight_bits": 5,
            "group_size": 32,
            "dtype": "bf16",
            "scale_dtype": "bf16",
        },
        {"tile": "16/32/64/128 rows by batch x 32/64/128 cols, wave32"},
    ),
    Kernel(
        "w5_stream_gemm",
        "w5_stream",
        "W5A16-G32 WMMA stream GEMM for 1-64 rows (K % 256 == 0): 5x 16B "
        "nontemporal weight loads per half-wave, zero LDS weight traffic, "
        "exact BF16 32+u bit-pack decode with -48*rsum bias, split-K <= 4",
        {
            "weight_bits": 5,
            "group_size": 32,
            "dtype": "bf16",
            "scale_dtype": "bf16",
            "rows": Range(1, 64),
        },
        {"tile": "8 waves, 256-k stage, zero LDS weights, split-K <= 4"},
    ),
    Kernel(
        "w5_gemv",
        "w5_gemv",
        "W5A16-G32 GEMV for M <= 8: one warp per output row, 20-byte blocks "
        "(4+1 split 5-bit) decoded in registers into bf16x2 pairs, bf16 "
        "group-32 scale applied per block in fp32",
        {
            "weight_bits": 5,
            "group_size": 32,
            "dtype": "bf16",
            "scale_dtype": "bf16",
            "m_max": 8,
        },
        {"rows_per_block": 16, "k_chunk": "2048 (M<=4) / 1024 (M>4)"},
    ),
    Kernel(
        "w5_dequant",
        "w5_dequant",
        "W5A16-G32 [N, K*5/8] + bf16 [N, K/32] -> bf16 [N, K], exact decode "
        "matching w5_wmma_gemm for large-M hipBLASLt prefill and XDNA2 NPU "
        "slice extraction",
        {"weight_bits": 5, "group_size": 32, "dtype": "bf16", "scale_dtype": "bf16"},
        {"threads": 256},
    ),
    Kernel(
        "mxfp8_wmma_gemm",
        "mxfp8",
        "MXFP8 W8A16 GEMM (NemoChonk-Nano dense linears): the checkpoint's "
        "e4m3 bytes [N, K] with e8m0 scales u8 [N, K/32] are decoded to bf16 "
        "as they are staged into LDS (the block scale one exact power-of-two "
        "multiply; s == 255 keeps its NaN) and the main loop is a plain bf16 "
        "WMMA GEMM, so weights are read in place - no per-forward dequantized "
        "copy and bf16 activations. K % 128 == 0",
        {
            "weight_bits": 8,
            "group_size": 32,
            "dtype": "bf16",
            "scale_dtype": "e8m0",
        },
        {
            "tile": "16/32/64/128 rows by batch x 32-256 cols (fp8_wmma_gemm's "
            "tiles): up to 128 rows the smallest tile that still covers M in "
            "one m-block, because a second m-block re-reads the whole weight "
            "matrix; past it 128x128 (N >= 4096) or 128x256, with the CTA grid "
            "swizzled in panels of eight M blocks so the blocks in flight share "
            "one panel of W tiles",
            "note": "M <= 8 dispatches to mxfp8_gemv instead; a K % 32 shape "
            "the tile cannot take (or a pitched row) decodes once with "
            "mxfp8_dequant and runs hipBLASLt (linear_mxfp8)",
        },
    ),
    Kernel(
        "mxfp8_wmma_gemm_cfg",
        "mxfp8_tile_sweep",
        "bench-only: the MXFP8 GEMM pinned to one tile config instead of the "
        "tile-by-batch choice, for bench/kernels/mxfp8_gemm.py",
        {"weight_bits": 8, "group_size": 32, "dtype": "bf16", "scale_dtype": "e8m0"},
        {
            "cfgs": "0 (16,32,1,2) BK128 | 1 (16,64,1,4) BK128 | "
            "2 (32,64,1,4) BK128 | 3 (32,128,2,4) BK128 | 4 (64,64,1,4) BK128 | "
            "5 (64,128,2,4) BK128 | 6 (128,128,2,4) BK64 | 7 (128,128,4,2) BK64 | "
            "8 (128,256,4,4) BK64 | 9 (16,128,1,4) BK128 | 10 (64,256,2,4) BK64 | "
            "11 (128,256,2,4) BK64"
        },
    ),
    Kernel(
        "mxfp8_gemv",
        "mxfp8_gemv",
        "MXFP8 W8A16 GEMV for M <= 8: one warp per output row, e4m3 bytes "
        "decoded in registers straight from the stream (value / 2^8 as fp16, "
        "exact), A staged in LDS and shared by eight rows, each 32-k block "
        "scaled by its e8m0 byte in fp32 after the dot. Prototype for the "
        "decode step, where the WMMA tile stages 16 A rows for one real row",
        {"weight_bits": 8, "group_size": 32, "dtype": "bf16", "m_max": 8},
        {"rows_per_block": 8, "k_chunk": "1024 (2048 for M <= 4)"},
    ),
    Kernel(
        "mxfp8_dequant",
        "mxfp8_dequant",
        "MXFP8 e4m3 [N, K] + e8m0 [N, K/32] -> bf16 [N, K], the GEMM's exact "
        "decode, one thread per 16-byte chunk. For the shapes the fused "
        "kernels do not take (K % 128 != 0, pitched rows) linear_mxfp8 "
        "decodes once and runs hipBLASLt",
        {"weight_bits": 8, "group_size": 32, "dtype": "bf16", "scale_dtype": "e8m0"},
        {"threads": 256},
    ),
    Kernel(
        "w4a16_dequant",
        "w4a16_dequant",
        "W4A16 ExLlama int4 [N, K/2] + bf16 group scales -> bf16 [N, K], the "
        "same decode and rounding as w4a16_wmma_gemm's staging. For prefill M "
        "the plugin decodes once and runs hipBLASLt",
        {"weight_bits": 4, "group_size": (32, 64, 128), "dtype": "bf16"},
        {"threads": 256},
    ),
    Kernel(
        "w8a16_dequant",
        "w8a16_dequant",
        "W8A16 uint8b128 [N, K] (excess-128, optional row padding) + bf16/fp16 "
        "group or per-channel scales -> bf16/fp16 [N, K], one thread per 16-byte "
        "chunk. Keeps W8A16 prefill lossless (16-bit activations on hipBLASLt) "
        "without int8 activation quantization on outlier channels",
        {"weight_bits": 8, "group_size": (0, 32, 64, 128), "dtype": ("bf16", "fp16")},
        {"threads": 256},
    ),
    Kernel(
        "w8a8_wmma_gemm_cfg",
        "w8a8_tile_sweep",
        "bench-only: the W8A8 GEMM pinned to one (BMF, BNF, WAVES, raster) "
        "config instead of the production choice, for bench/kernels/w8a8_gemm.py. "
        "Same math and the same activation quantize; M must be a multiple of "
        "128 so every config's scale-tile stride lines up",
        {
            "weight_bits": 8,
            "rows": Range(lo=128),
            "dtype": ("bf16", "fp16"),
        },
        {
            "cfgs": "0 (8,1,8) BN128 | 1 (4,2,4) | 2 (4,1,8) | 3 (2,2,4) | "
            "4 (2,1,8) | 5 (8,1,8)+8xn raster | 6 (8,1,8)+4xn | 7 (4,2,4)+8xn"
        },
    ),
    # ---------------------------------------------------- unquantized dense
    Kernel(
        "row_sliced_gemm",
        "dense_gemm",
        "bf16 hipBLASLt GEMM run as 1024-row slices, which keep the "
        "activation panel near the 32 MB infinity cache: 31 -> 41 TFLOPS for "
        "27B MLP down (K = 17408) at 8k rows. Below 1024 rows the original "
        "call is used unchanged",
        {**_BF16, "k_min": Range(lo=16384)},
        {"rows": 1024},
    ),
    # ------------------------------------------------- Qwen3.8-Flash-Next
    Kernel(
        "moe_act_quant_i8",
        "moe_act_quant_i8",
        "per (row, 128-element group) int8 quantization for moe_gemm_w4a8: "
        "s = max|x| / 127 (1 for an all-zero group), q = clamp(rint(x / s), "
        "-127, 127). bf16 in, int8 + fp32 scales out",
        {**_BF16, "out_dtype": "int8", "group_size": (128,)},
        {"threads": 256, "teams": "one 16-lane team per group"},
    ),
    Kernel(
        "moe_gemm_w4a8",
        "moe_gemm_w4a8",
        "expert GEMM over the WNA16 int4 layout with int8 activations: the "
        "iu8 WMMA is ~2x the bf16 FLOP rate, the int4 weights become int8 at "
        "the LDS commit, and the i32 accumulator folds per 128-group with "
        "sa * sw. Takes over from moe_gemm_w4a16 for batch >= 1024 tokens: "
        "1.34x (w13) and 1.19x (w2) at 16k Qwen3.8-Flash-Next tokens",
        {
            "silu_mul": True,
            **_BF16,
            "activation_dtype": "int8",
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (128,),
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (64, 128), "block_n": (128, 256), "best": "64x256, 2x4 waves"},
    ),
    Kernel(
        "moe_w4a8_pair",
        "moe_w4a8_pair",
        "both moe_w4a8 expert GEMMs at the 64x256 tile in three launches, "
        "bit-identical to moe_act_quant_i8 + moe_gemm_w4a8 twice: unsigned "
        "nibbles with the -8 folded into the accumulator's start, w13's "
        "epilogue quantizing its own output for w2, no WMMA on the padding "
        "fragments, and below 128 rows per expert w13 weight loads that take "
        "whole 128-byte lines (half-line steps fetched every line twice). "
        "Qwen4-35B-A3B layer, random routing: 4.552 -> 4.230 ms at 2k tokens, 13.223 -> 12.526 at 8k",
        {
            **_BF16,
            "activation_dtype": "int8",
            "weight_dtype": "uint8",
            "weight_bits": 4,
            "quant": "wna16",
            "group_size": (128,),
            "activation": ("silu", "gelu_tanh"),
            "hidden": Range(lo=256, multiple=256),
            "intermediate": Range(lo=256, multiple=256),
            "block_m": 64,
            "block_n": 256,
        },
        {"w13": "kernel C, 8 waves of 64x32, A in LDS, B in registers",
         "w2": "B in LDS, 2x4 waves", "split_rows": 128},
    ),
    Kernel(
        "moe_w8a8_pair",
        "moe_w8a8_pair",
        "both prefill W8A8 expert GEMMs in two launches: w13 fuses silu_and_mul "
        "and per-64-element-group int8 quantization into cache2's storage (no "
        "bf16 intermediate write/re-read or second quantize launch), w2 folds "
        "each 64-K group with sq2 and writes coalesced 16-byte bf16 rows to "
        "cache3. H % 128 == 0, I % 64 == 0",
        {
            **_BF16,
            "activation_dtype": "int8",
            "weight_dtype": "int8",
            "weight_bits": 8,
            "quant": "int8",
            "group_size": (0,),
            "activation": ("silu",),
        },
        {"block_m": (64, 128), "block_n": 128, "q2_group": 64},
    ),
    Kernel(
        "qsa_rows_attn_bf16",
        "qsa_rows",
        "Qwen4Exp QSA sparse attention for prefill, any batch: one query row "
        "per wave pair, its G query heads (GQA 12 or 8) as the WMMA columns "
        "over its own selected tokens (S^T = K Q^T, O^T = V^T P^T, two waves split "
        "head_dim; K fragments straight from the cache, V^T through LDS, each "
        "key's index and page loaded a step ahead). 1.5x the gfx1151 Triton "
        "kernel on real selections, 300 to 15k rows, 45k to 205k context; "
        "requests past 49152 tokens and batched prefill (shorter single "
        "requests take qsa_union_attn_bf16)",
        {
            "head_dim": 256,
            "gqa": (12, 8),
            **_BF16,
            "rows_min": 128,
        },
        {"rows_per_block": 1, "kv_heads_per_block": (1, 2), "block_n": 16},
    ),
    Kernel(
        "qsa_decode_fp8",
        "qsa_decode",
        "Qwen4Exp QSA sparse attention at decode / verify batch sizes on the "
        "fp8 (e4m3, unit scale) cache: the per-row WMMA form of "
        "qsa_rows_attn_bf16 reading fp8 directly (widened with integer ops), "
        "each row's selection split over blocks, a merge of the partial "
        "softmaxes. 2.3-4.8x vLLM's Triton kernel on fp8 at 1-16 rows. GQA 8 "
        "(Qwen4-35B-A3B) on fp16 WMMA (e4m3 -> fp16 exact with integer ops, "
        "key pairs staged per 32-bit LDS write), splits for ~96 blocks: "
        "3.5-13x at 1-16 rows",
        {
            "head_dim": 256,
            "gqa": (12, 8),
            "kv_heads": 2,
            "kv_dtype": "fp8_e4m3",
            "rows_max": 1023,
        },
        {"block_n": 16, "kv_heads_per_block": 2},
    ),
    Kernel(
        "qsa_decode_i8",
        "qsa_decode",
        "Qwen4Exp QSA sparse attention at decode / verify / small-chunk batch "
        "sizes on an int8_per_token_head cache: per-row fp16 WMMA reading int8 "
        "K/V directly (q8x8_to_f16 exact widening, key-pair 32-bit LDS V^T "
        "staging, fp32 cross-wave score exchange with per-(token, head) k_scale "
        "and v_scale folding), split-KV over blocks for small batches and "
        "direct write when splits == 1",
        {
            "head_dim": 256,
            "gqa": (12, 8),
            "kv_dtype": "int8",
            "rows_max": 1023,
        },
        {"block_n": 16, "kv_heads_per_block": (1, 2), "wmma": "fp16"},
    ),
    Kernel(
        "qsa_decode_k8v4",
        "qsa_decode",
        "Qwen4Exp QSA sparse attention at decode / verify / small-chunk batch "
        "sizes on an asymmetric k8v4_per_token_head cache: per-row fp16 WMMA "
        "reading int8 K + packed group-64 uint4 V (exact fp16 FMA dequant into "
        "32-bit key-pair LDS V^T, fp32 cross-wave score exchange with k_scale), "
        "split-KV over blocks for small batches and direct write when splits == 1",
        {
            "head_dim": 256,
            "gqa": (12, 8),
            "kv_dtype": "k8v4",
            "rows_max": 1023,
        },
        {"block_n": 16, "kv_heads_per_block": (1, 2), "wmma": "fp16"},
    ),
    Kernel(
        "qsa_union_attn_bf16",
        "qsa_union_attn_bf16",
        "Qwen4Exp QSA sparse attention for a single-request prefill of at "
        "most 49152 tokens (qsa_rows_attn_bf16 takes longer ones): 16 "
        "consecutive query rows gather the union of their selected tokens "
        "once and mask each score by the row's membership bits (S^T = K Q^T, "
        "O^T = V^T P^T, two waves per head). 1.5x the gfx1151 Triton per-row "
        "kernel on real selections, more as the context grows",
        {
            "head_dim": 256,
            "gqa": (12, 8),
            **_BF16,
            "requests": 1,
            "rows_min": 1024,
            "max_position": Range(hi=49152),
        },
        {"rows": 16, "block_n": (16, 32), "partials": "fp16"},
    ),
    Kernel(
        "qsa_kv_to_f16",
        "qsa_kv_to_f16",
        "rewrites one layer's visible K/V from the paged bf16 cache into "
        "dense fp16 rows [kv_heads * 256] for qsa_union_attn_bf16 (bf16 -> "
        "fp16 is exact for cache values); one pass per layer, ~0.5 ms at 16k "
        "tokens. The plugin uses it for int8_per_token_head caches",
        {"head_dim": 256, **_BF16, "out_dtype": "fp16"},
        {"threads": 256},
    ),
    Kernel(
        "qsa_indexer_bf16",
        "qsa_indexer_bf16",
        "Qwen4Exp QSA indexer scores over the paged compressed-key cache: "
        "64 x 64 WMMA tiles, the key tile in LDS shared by the four heads, "
        "relu per head, the grid walking key tiles fastest (blocks in flight "
        "share Q rows in L2); entries past a row's visible keys unwritten. "
        "1.1-1.7x vLLM's Triton kernel at 16k rows, 16k to 128k context",
        {
            "indexer_heads": 4,
            "indexer_head_dim": 128,
            **_BF16,
            "requests": 1,
            "rows_min": 128,
        },
        {"block_m": 64, "block_n": 64, "waves": 4},
    ),
    Kernel(
        "qsa_expand_indices",
        "qsa_expand_indices",
        "Qwen4Exp QSA compressed-block index expansion + causal open-group "
        "tail and -1 padding (HIP replacement for vLLM's Triton "
        "_expand_qsa_indices_kernel): one 128-thread workgroup per row with "
        "16-byte vectorized int32x4 stores and single-load block expansion "
        "when compress_ratio is a multiple of 4",
        {
            "dtype": "int32",
            "compress_ratio": Range(lo=1),
        },
        {"threads": 128, "vector_width": 4},
    ),
    Kernel(
        "qsa_prepare_bf16",
        "qsa_prepare_bf16",
        "Qwen4Exp fused QSA prepare (HIP replacement for vLLM's Triton "
        "_qsa_prepare_kernel): main attention GemmaRMSNorm + partial NeoX "
        "RoPE/MRoPE + verbatim gate copy + paged K/V scatter (bf16 or fp8 "
        "e4m3), indexer Q GemmaRMSNorm + RoPE/MRoPE, and indexer K group "
        "pooling + GemmaRMSNorm + RoPE/MRoPE + circular raw-state commit; "
        "zero-LDS wave32 shuffle RoPE, single fused launch for <= 64 tokens "
        "and three 4-wave kernels for prefill",
        {
            "indexer_head_dim": 128,
            "main_head_dim": (64, 128, 256, 512),
            **_BF16,
            "cache_dtype": ("bf16", "fp8_e4m3", "float8_e4m3fnuz", "int8_per_token_head"),
            "cos_sin_dtype": ("fp32", "bf16"),
        },
        {"waves_per_head": 1, "lds_bytes": 0, "fused_max_tokens": 64},
    ),
    Kernel(
        "mhc_pre_bf16",
        "mhc",
        "Raon-1-mini Raon_mHC site from its four streams: selector GEMV "
        "[4C -> 17] (bf16-rounded output), RMS, sigmoid, the Helmert chart "
        "-> h_pre / h_post / h_res, the aggregate and the site's RMSNorm "
        "(fp32 sums, the checkpoint's bf16 roundings). One launch up to 64 "
        "tokens (the last of a token's C / 256 workgroups finalizes it); in "
        "prefill one pass, a C / 4-thread workgroup per 4 tokens with their "
        "streams in registers (read and written once), sums in the split "
        "path's order (STRIX_MHC_SPLIT=1: partials, then a workgroup per token)",
        {"streams": 4, **_BF16, "hidden": Range(lo=256, hi=4096, multiple=256)},
        {
            "threads": 256,
            "channels_per_workgroup": 256,
            "prefill_threads": "hidden / 4",
            "prefill_tokens_per_workgroup": 4,
        },
    ),
    Kernel(
        "mhc_post_pre_bf16",
        "mhc",
        "the mix of a Raon_mHC site (bf16(h_res @ streams + h_post * "
        "branch_out)) fused with the next site's mhc_pre: the mixed streams "
        "are written once and read back only by the aggregate",
        {"streams": 4, **_BF16, "hidden": Range(lo=256, hi=4096, multiple=256)},
        {"threads": 256, "channels_per_workgroup": 256},
    ),
    Kernel(
        "mhc_post_bf16",
        "mhc",
        "the mix of the last Raon_mHC site alone",
        {"streams": 4, **_BF16, "hidden": Range(lo=256, hi=4096, multiple=256)},
        {"threads": 64, "channels_per_workgroup": 256},
    ),
    Kernel(
        "hc_up_gate_mix_bf16",
        "hc_up_gate_mix_bf16",
        "Qwen4Exp hyper-connection up projection fused with the gated mix: "
        "y = mean_s sigmoid(bf16(a @ w_s^T)) * x_s over four streams, the "
        "gate never reaching memory (6.7 -> 5.2 ms per site at 16k rows)",
        {"hc_count": 4, **_BF16, "k_min": Range(lo=64), "rows_min": 512},
        {"block_m": 128, "block_n": 32, "waves": 8},
    ),
    Kernel(
        "hc_prefill_mix_bf16",
        "hc_prefill_mix_bf16",
        "Qwen4-35B-A3B hyper-connection combine_and_mix for prefill: combine, "
        "per-stream RMSNorm and the down GEMM split by stream in one kernel (the "
        "normed state never written), reduce + silu, and the up GEMM fused with "
        "the gate mix (1.58 -> 1.40 ms per site at 2k rows, 5.60 -> 5.34 at 8k)",
        {"hc_count": 4, **_BF16, "low_rank": 256,
         "columns_per_stream": Range(lo=256, multiple=256), "rows_min": 512},
        {"block_m": 64, "waves": 8, "up_block_m": 128, "up_block_n": 32},
    ),
    Kernel(
        "hc_dec_mix",
        "hc_dec_mix",
        "Qwen4-35B-A3B hyper-connection combine_and_mix for decode on dense_w8's "
        "int8 copies of the HC weights: combine, per-stream RMSNorm, down GEMV, "
        "silu, up GEMV and gate mix in two kernels instead of five",
        {"hc_count": 4, **_BF16, "weights": "uint8b128, group 128",
         "columns_per_stream": Range(lo=512, hi=4096, multiple=512),
         "low_rank": Range(lo=128, hi=512, multiple=128), "rows": Range(lo=1, hi=8)},
        {"threads": 256, "down_rows_per_block": 16, "up_columns_per_block": 32},
    ),
    # The same two ops on the rest of the HC sites: Flash-Next's low rank 320,
    # and the final mixer (use_combine=False), whose down weight has the L
    # low-rank rows only and which returns no injection. One-value sets, not
    # single values, where a value is new: the frozen ops' shape points
    # (geometries) stay what they were.
    Kernel(
        "hc_prefill_mix_bf16",
        "hc_prefill_mix_bf16",
        "Qwen3.8-Flash-Next hyper-connection combine_and_mix for prefill, as the "
        "low rank 256 row with 32-row kernel-1 tiles: its 20 WMMA tiles split "
        "three and two over the 8 waves; layer sites (4 injection rows) and the "
        "final mixer (none)",
        {"hc_count": 4, **_BF16, "low_rank": (320,), "injection_out": (True, False),
         "columns_per_stream": Range(lo=256, multiple=256), "rows_min": 512},
        {"block_m": 32, "waves": 8, "up_block_m": 128, "up_block_n": 32},
    ),
    Kernel(
        "hc_prefill_mix_bf16",
        "hc_prefill_mix_bf16",
        "Qwen4-35B-A3B's final hyper-connection mixer for prefill (and its MTP "
        "layer's): no injection rows in the down weight, no injection out",
        {"hc_count": 4, **_BF16, "low_rank": 256, "injection_out": (False,),
         "columns_per_stream": Range(lo=256, multiple=256), "rows_min": 512},
        {"block_m": 64, "waves": 8, "up_block_m": 128, "up_block_n": 32},
    ),
    Kernel(
        "hc_dec_mix",
        "hc_dec_mix",
        "Qwen3.8-Flash-Next hyper-connection combine_and_mix for decode: dense_w8's "
        "down copy (group 128) and its per-channel up copy (low rank 320 is not a "
        "multiple of 128); layer sites (336 down rows) and the final mixer (320)",
        {"hc_count": 4, **_BF16, "weights": ("uint8b128, down group 128, up per channel",),
         "columns_per_stream": Range(lo=512, hi=4096, multiple=512),
         "low_rank": (320,), "injection_out": (True, False), "rows": Range(lo=1, hi=8)},
        {"threads": 256, "down_rows_per_block": 16, "up_columns_per_block": 32},
    ),
    Kernel(
        "hc_dec_mix",
        "hc_dec_mix",
        "The final hyper-connection mixer for decode (Qwen4-35B-A3B's and its MTP "
        "layer's): down rows = the low rank, no injection out",
        {"hc_count": 4, **_BF16, "weights": "uint8b128, group 128",
         "columns_per_stream": Range(lo=512, hi=4096, multiple=512),
         "low_rank": Range(lo=128, hi=512, multiple=128), "injection_out": (False,),
         "rows": Range(lo=1, hi=8)},
        {"threads": 256, "down_rows_per_block": 16, "up_columns_per_block": 32},
    ),
    Kernel(
        "hc_combine_norm_bf16",
        "hc_combine_norm",
        "Qwen4Exp hyper-connection combine + per-stream GemmaRMSNorm, one "
        "workgroup per row (block_output and shared norm_weight read once per "
        "row, then streams 0..hc_count-1 in turn): HIP twin of "
        "qwen4_exp_triton._hc_combine_norm_rows_kernel (triton_expf sigmoid, "
        "bf16-rounded combined streams, deterministic pairwise + wave + "
        "cross-wave square sum, IEEE rsqrt, y = t + t * w)",
        {
            "hc_count": Range(lo=1, hi=8),
            "hc_dim": Range(lo=8, hi=8192, multiple=8),
            **_BF16,
            "weight_dtype": "bf16",
            "shared_weight": (True, False),
        },
        {
            "rows_per_block": 1,
            "threads": {"<= 2048": 256, "> 2048": 512},
            "cols_per_thread": {"<= 4096": 8, "> 4096": 16},
        },
    ),
    Kernel(
        "hc_combine_norm_inj_bf16",
        "hc_combine_norm_inj",
        "Qwen4Exp 4-stream hyper-connection combine + per-stream GemmaRMSNorm "
        "with fused 4-row w_inj dot-product into next_inj [rows, 4], letting "
        "the down GEMM drop its 4 injection rows (N = low instead of low + 16)",
        {
            "hc_count": 4,
            "hc_dim": Range(lo=8, hi=8192, multiple=8),
            **_BF16,
            "weight_dtype": "bf16",
            "shared_weight": (True, False),
        },
        {
            "rows_per_block": 1,
            "threads": {"<= 2048": 256, "> 2048": 512},
            "cols_per_thread": {"<= 4096": 8, "> 4096": 16},
        },
    ),
    Kernel(
        "hc_silu_bf16",
        "hc_silu",
        "Qwen4Exp hyper-connection scaled SiLU: v = x / hc_count, "
        "out = bf16(v * sigmoid(v)) with triton_sigmoid and IEEE divide "
        "(HIP twin of vllm/models/qwen4_exp/amd/ops/hc.py _hc_silu_kernel; "
        "16-byte uint4 vectorized fast path plus scalar/unaligned path)",
        {"hc_count": Range(lo=1), **_BF16},
        {"vector_width": 8, "threads": "32..256"},
    ),
    Kernel(
        "hc_gate_mix_bf16",
        "hc_gate_mix",
        "Qwen4Exp hyper-connection gated stream mix: "
        "out = bf16(sum_s(sigmoid(g_s) * x_s) / hc_count) with triton_sigmoid "
        "and FMA accumulation (HIP twin of _hc_gate_mix_kernel, 1 thread = "
        "8 cols across all streams)",
        {
            "hc_count": Range(lo=1, hi=8),
            "hc_dim": Range(lo=8, multiple=8),
            **_BF16,
        },
        {"threads": 64, "cols_per_block": 512},
    ),
    Kernel(
        "hc_combine_bf16",
        "hc_combine",
        "Qwen4Exp hyper-connection residual combine: "
        "out_s = bf16(res_s + block * 2 * sigmoid(inj_s / hc_count)), reading "
        "block_output once per thread across streams 0..hc_count-1; accepts "
        "sliced unit-stride injection_logits (HIP twin of _hc_combine_kernel)",
        {
            "hc_count": Range(lo=1, hi=8),
            "hc_dim": Range(lo=8, multiple=8),
            **_BF16,
        },
        {"threads": 64, "cols_per_block": 512},
    ),
    Kernel(
        "grouped_gemma_rmsnorm_bf16",
        "grouped_gemma_rmsnorm",
        "Qwen4Exp per-group GemmaRMSNorm y = t + t * w, one workgroup per "
        "(row, group) with Triton deterministic square-sum reduction and IEEE "
        "rsqrt (HIP twin of _grouped_gemma_rmsnorm_kernel; shared [group_dim] "
        "or per-group [num_groups * group_dim] weights)",
        {
            "num_groups": Range(lo=1),
            "group_dim": Range(lo=8, hi=8192, multiple=8),
            **_BF16,
            "weight_dtype": "bf16",
            "shared_weight": (True, False),
        },
        {
            "groups_per_block": 1,
            "threads": {"<= 2048": 256, "> 2048": 512},
            "cols_per_thread": {"<= 4096": 8, "> 4096": 16},
        },
    ),
    # --------------------------------------------- XDNA2 NPU chain programs
    # Not selected by geometry: the NPU path (STRIX_DISABLE=npu) calls them
    # directly around each chain (csrc/npu/c_api.cpp has the layouts).
    Kernel(
        "npu_chain_pack_a",
        "npu_chain_pack_a",
        "bf16 activations -> per-row fp32 scale (max|x| / 127, 0 for a zero "
        "row, NaN for a row with NaN/Inf) and int8 codes clamp(rint(x / s), "
        "-127, 127), scattered into a chain program's four-stream A layout; "
        "rows past the live ones packed as zeros",
        {**_BF16, "k": 2560, "out_dtype": "int8", "row_granularity": 16},
        {"threads": 512, "block": "one 16-row group, 16-byte stores"},
    ),
    Kernel(
        "npu_chain_pack_a_ptr",
        "npu_chain_pack_a",
        "npu_chain_pack_a into a raw device address (the NPU's "
        "host-registered A arena)",
        {**_BF16, "k": 2560, "out_dtype": "int8", "row_granularity": 16, "arena": "ptr"},
        {"threads": 512, "block": "one 16-row group, 16-byte stores"},
    ),
    Kernel(
        "npu_chain_epilogue",
        "npu_chain_epilogue",
        "int16 C arena -> bf16(((C16 * 2^shift) * a_scale[row]) * "
        "b_scale[col]), fp32 left to right, RNE, bit-equal to "
        "strix_npu_ref_epilogue; into an existing bf16 tensor at a row / "
        "column offset, optionally accumulated (two K chunks)",
        {**_BF16, "c_dtype": "int16", "shift": Range(lo=0, hi=31)},
        {"threads": 256, "columns_per_thread": 8},
    ),
    Kernel(
        "npu_chain_epilogue_ptr",
        "npu_chain_epilogue",
        "npu_chain_epilogue from a raw device address (the NPU's "
        "host-registered C arena)",
        {**_BF16, "c_dtype": "int16", "shift": Range(lo=0, hi=31), "arena": "ptr"},
        {"threads": 256, "columns_per_thread": 8},
    ),
    Kernel(
        "npu_chain_epilogue_fused",
        "npu_chain_epilogue_fused",
        "a bank's chain epilogues as one launch: up to 16 destination tiles, "
        "each folding up to 4 C arenas in order (K chunks: the first written, "
        "the others added in fp32 with one bf16 rounding each, in registers), "
        "bit-equal to the npu_chain_epilogue_ptr calls it replaces "
        "(STRIX_DISABLE=npu_epilogue_fused keeps those); optional "
        "clamp_scale > 0 fuses clamped_relu2(s * tanh(x/s))^2 in registers",
        {**_BF16, "c_dtype": "int16", "shift": Range(lo=0, hi=31), "arena": "ptr",
         "tiles": Range(lo=1, hi=16), "sources_per_tile": Range(lo=1, hi=4)},
        {"threads": 256, "columns_per_thread": 8, "descriptors": "kernel arguments"},
    ),
    Kernel(
        "moe_gated_add_bf16",
        "moe_gated_add",
        "MoE shared-expert gated residual combine: "
        "out[t, h] = bf16(routed[t, h] + bf16(bf16(sigmoid(gate_logit[t])) * "
        "shared[t, h])), supporting in-place aliasing of out with routed; "
        "16-byte uint4 vectorized row workgroups with scalar fallback",
        {
            "hidden": Range(lo=1),
            **_BF16,
        },
        {"vector_width": 8, "threads": "32..256"},
    ),
    Kernel(
        "inkling_loop_split",
        "inkling2_loop_hip",
        "Two-launch split-K Inkling 2 loop controller blend for 1-16 tokens "
        "(down+pair_rms into partials, up+blend+RMSNorm without persistent "
        "spinning); rank 64, D % 128 == 0 and <= 4096, <= 64 streams",
        {
            "dtype": "fp32",
            "weight_dtype": "bf16",
            "tokens": Range(lo=1, hi=16),
            "streams": Range(lo=1, hi=64),
            "rank": (64,),
            "hidden": Range(lo=128, hi=4096, multiple=128),
        },
        {"threads": 128, "down_chunk": 128, "up_cols": 64},
    ),
    Kernel(
        "inkling_pair_rms_norm",
        "inkling2_loop",
        "Weightless fp32->bf16 pair RMSNorm [rms(dest), rms(message)] for "
        "Inkling 2 loop controllers across arbitrary hidden size D",
        {
            "dtype": "fp32",
            "out_dtype": "bf16",
            "streams": Range(lo=1, hi=65535),
            "hidden": Range(lo=1),
        },
        {"threads": 256, "vector_width": 4},
    ),
    Kernel(
        "inkling_blend_rms_norm",
        "inkling2_loop",
        "Inkling 2 loop controller gated blend (1 - tanh(forget)) * dest + "
        "tanh(gain) * message + RMSNorm across arbitrary hidden size D",
        {
            "dtype": "fp32",
            "weight_dtype": ("bf16", "fp32"),
            "out_dtype": "bf16",
            "streams": Range(lo=1, hi=65535),
            "hidden": Range(lo=1),
        },
        {"threads": 256, "vector_width": 4, "lds_cache_max_d": 2560},
    ),
    Kernel(
        "mxfp4_moe_gemm",
        "mxfp4_moe",
        "MXFP4 W4A16 expert GEMM over vLLM's moe_align_block_size layout "
        "(NemoChonk-Nano-95B-A7B routed experts): mxfp4_wmma_gemm's in-place "
        "nibble decode and bf16 WMMA main loop on moe_gemm_w4a16's block "
        "ownership, with the non-gated w1's clamped_relu2 (act_type 1, "
        "PR #75400) fused into the epilogue or the w2's routing weights "
        "(mul_routed_weight)",
        {
            "weight_bits": 4,
            "group_size": 32,
            "dtype": "bf16",
            "scale_dtype": "e8m0",
            "k": Range(lo=64, multiple=64),
            "n": Range(lo=16, multiple=16),
            "block_m": (16, 32, 64, 128),
            "act": (0, 1),
        },
        {
            "tile": "16x64 (1x4 waves) | 32x64 (2x2) | 64x128 (2x4) | "
            "128x128 (4x2)",
            "k_step": "64 K per main-loop step (a 128-K step halves the WGP "
            "occupancy and measured slower at every token count; only the "
            "benchmark configs stage 128)",
            "note": "block_size_m picks the tile: one block owns BM sorted "
            "ids of one expert and BN output columns, as moe_gemm_w4a16, and "
            "runs only the 16-row fragments that hold a valid row; BM=16/32 "
            "stage BK=128 on power-of-two ldw (K % 128 == 0)",
        },
    ),
    Kernel(
        "mxfp4_moe_gemv",
        "mxfp4_moe_decode",
        "MXFP4 W4A16 expert GEMV for <= 32 tokens routed straight from "
        "topk_ids, without moe_align_block_size (one token's top-10 slots "
        "would pad to 160 rows for 10 real ones): mxfp4_gemv's "
        "warp-per-row decode per routed slot (and an 8-lane sub-warp path "
        "for K in {256, 512, 768, 1024}), the same clamped_relu2 / "
        "routing-weight epilogue as mxfp4_moe_gemm, zero rows for expert "
        "ids outside [0, E)",
        {
            "weight_bits": 4,
            "group_size": 32,
            "dtype": "bf16",
            "scale_dtype": "e8m0",
            "k": Range(lo=32, multiple=32),
            "tokens": Range(lo=1, hi=32),
            "act": (0, 1),
        },
        {
            "rows_per_block": "8 (32 lanes/row) or 32 (8 lanes/row, K in {256,512,768,1024})",
            "k_chunk": "1024 when K <= 1024 (w1's 768: 2 KiB of LDS, one "
            "step), else 2048 (4 KiB, two)",
        },
    ),
    Kernel(
        "gdp_decode_bf16",
        "gdp_decode",
        "Mistral 5 Gated DeltaProduct decode over ragged windows: the U "
        "Householder updates of a token in one pass (replaces NemoChonk-Nano's "
        "Triton gated_delta_net_decode, which expands them into U "
        "fused_recurrent_gated_delta_rule steps), decay applied once per token "
        "before the updates, l2-normalized q / k in kernel, each token's "
        "post-update snapshot to its own pool slot (null slots unwritten, the "
        "rows past query_start_loc[B] zeroed)",
        {
            "head_k": 128,
            "head_v": 64,
            "updates": Range(lo=1, hi=3),
            **_BF16,
            "state_dtype": ("fp32", "bf16"),
        },
        {
            "threads": 256,
            "rows_per_warp": 8,
            "cols_per_lane": 4,
            "note": "one block per (request, head); the whole [64, 128] head "
            "state in registers",
        },
    ),
    Kernel(
        "lm_head_rescore_select_hip",
        "lm_head_rescore_select",
        "Wave32 two-stage streaming top-K selector for deterministic LM head "
        "rescoring: maps NaN to -inf, canonicalizes -0.0f to +0.0f, breaks ties "
        "at the k-th value toward the lower column index, and emits ascending "
        "int64 [M, k] indices; CUDA-graph capture safe (grid depends only on M, N)",
        {
            "dtype": ("bf16", "fp16", "fp32"),
            "k": Range(lo=1, hi=128),
        },
        {
            "threads": 256,
            "lds_bytes": 4096,
            "note": "replaces ATen topk + two 64-bit cumsum scans for stride(1)==1, k<=128",
        },
    ),
    Kernel(
        "bf16_gemv_f32",
        "mistral5_gate",
        "Wave32 BF16 x BF16 -> FP32 GEMV for small-batch MoE routers (M <= 16, "
        "K % 8 == 0, 16-byte aligned weights), streaming weights with stagger "
        "and fp32 v_dot2_f32_bf16 accumulation, plus BF16 WMMA FP32-output "
        "prefill kernel (M > 16, K % 64 == 0, M-panel swizzle and K-stagger); "
        "falls back to at::mm(out_dtype=fp32) inside the same op for unaligned "
        "shapes so torch.compile stays single-graph",
        {
            "dtype": "bf16",
            "out_dtype": "fp32",
            "k": Range(lo=8, multiple=8),
        },
        {
            "rows_per_block": 4,
            "threads": 128,
            "note": "keeps native BF16 router weights (2x smaller than FP32)",
        },
    ),
    Kernel(
        "mistral5_sigmoid_routing",
        "mistral5_routing",
        "Wave32 Mistral 5 / NemoChonk sigmoid-bias MoE routing (E <= 512, "
        "top_k <= 16): zero LDS / zero barriers, exact lower-expert-ID tie "
        "breaking, renormalized unbiased sigmoid weights scaled by routed_scale, "
        "and optional padding mask (-1 / 0.0)",
        {
            "dtype": ("fp32", "bf16", "fp16"),
            "experts": Range(lo=1, hi=512),
            "top_k": Range(lo=1, hi=16),
        },
        {
            "threads": "32 (T<=160) | 128 (T>160)",
            "lds_bytes": 0,
            "note": "replaces torch.argsort(..., stable=True) + 8-op Python chain",
        },
    ),
    Kernel(
        "gdp_gates",
        "gdp_gates",
        "Mistral 5 / NemoChonk-Nano `MistralGDPAttention._gates`: the log "
        "decay from the first HV columns of the packed gate logits "
        "(-exp(A_log) * softplus(decay + dt_bias), clamped up to the layer's "
        "decay_lower_bound when it sets one) and the Householder sigmoid "
        "strengths from the HV * H columns after them, all in fp32 in one "
        "launch in place of the fork's chain of elementwise ATen kernels "
        "(compute_log_decay + sigmoid); one thread per (token, v head), any "
        "row stride on the gate logits",
        {
            "dtype": ("bf16", "fp16", "fp32"),
            "param_dtype": ("fp32", "bf16", "fp16"),
            "num_householder": Range(lo=0),
        },
        {
            "threads": 256,
            "thread_per": "(token, v head)",
            "lds_bytes": 0,
        },
    ),
    Kernel(
        "gdn_chunk_fwd_k128_v64_c64_bf16",
        "gdp_prefill",
        "Mistral 5 Gated DeltaProduct chunk prefill over varlen windows: the "
        "U Householder updates of each token expanded into U consecutive "
        "flat steps of one 64-token chunked scan (the token's log gate on "
        "its first step, zero on the rest), replacing the fork's Triton "
        "chunked gated delta rule, with fla's l2norm_fwd of q / k in kernel "
        "when the layer did not normalize them already; a prep kernel per "
        "(chunk, head) builds A and P, the scan walks one sequence per head "
        "with head_v's 64 columns and the [64, 128] state in one block",
        {
            "head_k": 128,
            "head_v": 64,
            "chunk_size": 64,
            **_BF16,
            "state_dtype": ("fp32", "bf16"),
            "l2norm": (False, True),
        },
        {
            "threads": 256,
            "note": "prep grid (hv, max_chunks); scan one block per "
            "(head, seq)",
        },
    ),
    Kernel(
        "fp8_mqa_logits",
        "fp8_mqa_logits",
        "Mistral 5 / NemoChonk sparse-indexer FP8 MQA logits (DeepGEMM's "
        "fp8_mqa_logits contract, the fork's fp8_mqa_logits_torch): out[m, n] "
        "is -INFINITY outside [cu_seqlen_ks[m], cu_seqlen_ke[m]) and the "
        "weighted head sum of relu(q[m, h] . k[n] * k_scale[n]) inside it, "
        "H heads over one e4m3 K cache with per-key fp32 scales; the 16 x 64 "
        "out tile holds the K rows transposed in LDS once (per 128-d chunk "
        "past that) and stages Q per head, skipping heads whose whole weight "
        "slice is zero (NemoChonk-Nano pads H to 32 with 28 zero heads); "
        "D == 128, M >= 16, N >= 16 dispatches a 128 x 128 4x2 WMMA kernel "
        "(BK=32, coalesced float4 stores via aliased s_out)",
        {
            "head_dim": Range(lo=8, multiple=8),
            "dtype": "float8_e4m3fn",
            "out_dtype": "fp32",
            "zero_weight_skip": True,
        },
        {"tile": "128x128 4x2 WMMA (D=128) / 16x64 fallback"},
    ),
    Kernel(
        "fp8_paged_mqa_logits",
        "fp8_paged_mqa_logits",
        "Mistral 5 / NemoChonk sparse-indexer paged FP8 MQA logits for decode "
        "and MTP verify (replacing Triton's _fp8_paged_mqa_logits_decode_kernel): "
        "out[row, pos] = sum_h relu(q[b, n, h] . k[pos]) * w[row, h] * scale[pos] "
        "over the block-flat NORMAL e4m3 indexer K cache (values then fp32 "
        "per-key scales), positions >= seq_len never written. One 256-thread "
        "(8 wave32) CTA per (row, split), wave-ballot nonzero-head compaction, "
        "conflict-free LDS Q staging on D == 128 and <= 8 active heads with "
        "coalesced 128-byte uint32_t K reads and v_dot2_f32_bf16",
        {
            "head_dim": Range(lo=4, multiple=4),
            "heads": Range(lo=1, hi=256),
            "block_size": Range(lo=64, multiple=64),
            "dtype": "float8_e4m3fn",
            "out_dtype": "fp32",
            "zero_weight_skip": True,
        },
        {"tile": "64 keys, 8 waves, fast D=128/na<=4 grouped next_n<=4"},
    ),
    Kernel(
        "sparse_mqa_fp8",
        "sparse_mqa_fp8",
        "Mistral 5 / NemoChonk sparse MQA decode (the fork's "
        "triton_sparse_mqa_fp8_fwd) over the flat fp8_ds_mla KV cache: every "
        "query row attends its own top-k selected rows, all heads over the "
        "single MQA KV head; a block owns one token's 16 heads (WMMA columns) "
        "over 16 keys a step, two waves splitting head_dim 256, a step's "
        "keys read a step early and its scattered rows issued in one group "
        "ahead of its barrier, the 528-byte rows' four per-128-d fp32 scales "
        "folded into the score and P, and "
        "the selection split over blocks so few rows fill the GPU "
        "(sparse_mqa_fp8_merge_kernel combines the partial softmaxes); "
        "max_logits / lse come back base-e, lse +inf on an empty selection",
        {
            "head_size": 256,
            "group_size": 128,
            "dtype": "bf16",
            "kv_dtype": "fp8_ds_mla",
            "num_splits": (1, 2, 4, 8, 16),
        },
        {"tile": "16 keys x 16 heads, 2 waves, 2 KiB s_x + 8 KiB s_vt"},
    ),
    Kernel(
        "moe_topk_sum_bf16",
        "moe_topk_sum_bf16",
        "Fused fp32-accumulated top-k slot reduction for routed MoE outputs: "
        "out[t, h] = bf16(sum_k fp32(down[t, k, h])) using vectorized uint4 "
        "(8 bf16) loads/stores",
        {
            "hidden": Range(lo=8, multiple=8),
            "dtype": "bf16",
        },
        {"tile": "128 threads x 8 bf16/thread"},
    ),
    Kernel(
        "moe_topk_sum_rmsnorm_bf16",
        "moe_topk_sum_rmsnorm_bf16",
        "Fused fp32-accumulated top-k slot reduction + RMSNorm for routed MoE "
        "outputs (1 block/token, uint4 loads/stores, fp32/bf16 norm_w)",
        {
            "hidden": Range(lo=8, multiple=8),
            "dtype": "bf16",
            "weight_dtype": ("bf16", "fp32"),
        },
        {"tile": "128 threads x 8 bf16/thread, 1 LDS barrier"},
    ),
    Kernel(
        "gdn_gated_rmsnorm_g64_bf16",
        "gdn_gated_rmsnorm_g64_bf16",
        "Wave32 grouped gated RMSNorm (group_size=64) for Mistral 5 / "
        "NemoChonk MistralGDPAttention.o_norm, accepting strided z directly "
        "from packed wqkv_gate (zero copy); supports norm_before_gate "
        "True/False, silu/sigmoid, bf16/fp32 weights",
        {
            "group_size": 64,
            "hidden": Range(lo=64, multiple=64),
            "dtype": "bf16",
            "weight_dtype": ("bf16", "fp32"),
        },
        {"tile": "32 groups/block, 8 lanes/group, 8 bf16/lane"},
    ),
    Kernel(
        "mamba_gated_rmsnorm_bf16",
        "mamba_gated_rmsnorm_bf16",
        "Wave32 grouped gated RMSNorm (group_size in 256/512/1024) for Mamba2 "
        "Mixer2RMSNormGated (norm_before_gate=False, silu), accepting strided "
        "gate directly from packed in_proj (zero copy); zero LDS, bf16/fp32 weights",
        {
            "group_size": (256, 512, 1024),
            "hidden": Range(lo=256, multiple=256),
            "dtype": "bf16",
            "weight_dtype": ("bf16", "fp32"),
        },
        {"tile": "4 groups/block, 32 lanes/group, 1/2/4 uint4/lane, zero LDS"},
    ),
    Kernel(
        "rht2_bf16",
        "rht2_bf16",
        "Fused 2-pass randomized block-128 Walsh-Hadamard transform (s1 -> H128 -> "
        "block transpose -> s2 -> H128) in FP32 LDS for crushing activation outliers "
        "and ReLU^2 DC spikes before per-row INT8 NPU quantization",
        {
            "hidden": Range(lo=128, hi=8192, multiple=128),
            "dtype": "bf16",
        },
        {"tile": "1 CTA/row, 4 wave32 (128 threads), FP32 LDS transpose"},
    ),
    Kernel(
        "gdp_decode_fused_gates_bf16",
        "gdp_decode_fused_gates_bf16",
        "Gated DeltaProduct decode with inline gate computation (decay and "
        "Householder betas computed directly from packed gate_logits in the "
        "staging waves, eliminating separate gdp_gates launches and fp32 "
        "temporaries) and 2-way V-split",
        {
            "head_k": 128,
            "head_v": 64,
            "updates": (1, 2, 3),
            "dtype": "bf16",
            "state_dtype": ("fp32", "bf16"),
        },
        {"tile": "2-way V-split, 32 V rows/CTA, fused softplus/sigmoid"},
    ),
    Kernel(
        "wide_residual_read_norm_bf16",
        "wide_residual_read_norm_bf16",
        "Wave32 Mistral 5 WideResidualReadout + RMSNorm in one pass (1 block "
        "per token, register-cached mixed tensor for D <= 4096, 1 LDS barrier)",
        {
            "streams": Range(lo=1, hi=8),
            "hidden": Range(lo=8, multiple=8),
            "dtype": "bf16",
        },
        {"tile": "256 threads, uint4 (8 bf16)/lane"},
    ),
    Kernel(
        "wide_residual_write_bf16",
        "wide_residual_write_bf16",
        "Wave32 Mistral 5 WideResidualConnection write in one vectorized pass",
        {
            "streams": Range(lo=1, hi=8),
            "hidden": Range(lo=8, multiple=8),
            "dtype": "bf16",
        },
        {"tile": "256 threads, uint4 (8 bf16)/lane"},
    ),
    Kernel(
        "wide_residual_write_read_norm_bf16",
        "wide_residual_write_read_norm_bf16",
        "Wave32 fused Mistral 5 WideResidualConnection.write + next "
        "WideResidualReadout.read_normed across sublayer boundaries (streams "
        "read once, register-cached mixed tensor for D <= 4096; optional "
        "update2 fused in registers)",
        {
            "streams": Range(lo=1, hi=8),
            "hidden": Range(lo=8, multiple=8),
            "dtype": "bf16",
        },
        {"tile": "256 threads, uint4 (8 bf16)/lane"},
    ),
    Kernel(
        "wide_residual_write_read2_norm_bf16",
        "wide_residual_write_read2_norm_bf16",
        "Wave32 fused Mistral 5 WideResidualConnection.write (optional "
        "update2) + dual WideResidualReadout.read_normed (normed + MoE "
        "shortcut) in one pass (streams read once, 1 LDS barrier)",
        {
            "streams": Range(lo=1, hi=8),
            "hidden": Range(lo=8, multiple=8),
            "dtype": "bf16",
        },
        {"tile": "256 threads, uint4 (8 bf16)/lane"},
    ),
    Kernel(
        "clamped_relu2_bf16",
        "clamped_relu2_bf16",
        "Wave32 fused Mistral 5 clamped ReLU^2 activation (tanh clamp with "
        "v <= 0 fast path, optional BF16 clamp rounding)",
        {
            "dtype": "bf16",
        },
        {"tile": "256 threads, uint4 (8 bf16)/thread with scalar tail"},
    ),
    Kernel(
        "gdp_chunk_fwd_u2_k128_v64_c64_bf16",
        "gdp_chunk_fwd_u2_k128_v64_c64_bf16",
        "Native U=2 Gated DeltaProduct chunk prefill (32 real tokens/chunk, "
        "no 2T expansion or output slice copy, halved Q/P WMMAs)",
        {
            "head_k": 128,
            "head_v": 64,
            "updates": 2,
            "chunk": 32,
            "dtype": "bf16",
        },
        {"tile": "256 threads, 1 wave/row L2 norm, single-wave g scan"},
    ),
    Kernel(
        "gdp_chunk_fwd_u3_k128_v64_c48_bf16",
        "gdp_chunk_fwd_u3_k128_v64_c48_bf16",
        "Native U=3 Gated DeltaProduct chunk prefill (16 real tokens/chunk, "
        "no 3T expansion or output slice copy, 1/3 Q/P/O WMMAs)",
        {
            "head_k": 128,
            "head_v": 64,
            "updates": 3,
            "chunk": 16,
            "dtype": "bf16",
        },
        {"tile": "256 threads, 16-lane g scan, kToks=16, kC=48"},
    ),
    Kernel(
        "fq4_w4a16_skinny_gemm",
        "fq4",
        "fractional_q4 W4A16 skinny GEMM (gs=256, 1-16 rows, BF16 exact 128+q)",
        {
            "dtype": "bf16",
            "weight_dtype": "uint4_asym",
            "group_size": 256,
            "m": Range(1, 16),
            "k_multiple": 256,
        },
        {"tile": "8 waves, 1024-k pass, piece-major LDS A"},
    ),
    Kernel(
        "fq4_w4a16_stream_gemm",
        "fq4",
        "fractional_q4 W4A16 WMMA stream GEMM (gs=256, 1-64 rows, zero LDS weights)",
        {
            "dtype": "bf16",
            "weight_dtype": "uint4_asym",
            "group_size": 256,
            "m": Range(1, 64),
            "k_multiple": 256,
        },
        {"tile": "8 waves, 256-k stage, split-K <= 4"},
    ),
    Kernel(
        "fq4_w4a8_wmma_gemm",
        "fq4",
        "fractional_q4 W4A8 native iu8 WMMA GEMM (gs=256, per-group int8 acts)",
        {
            "dtype": "bf16",
            "weight_dtype": "uint4_asym",
            "group_size": 256,
            "k_multiple": 256,
        },
        {"tile": "8 waves, 64x128/128x128, BK=64 swizzled LDS"},
    ),
    Kernel(
        "fq4_dequant",
        "fq4_dequant",
        "fractional_q4 weight dequantization to BF16 (gs=256) for large-M hipBLASLt prefill",
        {
            "dtype": "bf16",
            "weight_dtype": "uint4_asym",
            "group_size": 256,
            "k_multiple": 256,
        },
        {"tile": "wave32 nibble decode"},
    ),
    Kernel(
        "suffix_cascade_propose",
        "suffix_cascade",
        "zero-host-sync GPU suffix matcher (ballot early-exit local scan + cross-request corpus voting) fused with neural/suffix draft cascade merge",
        {
            "dtype": "int32",
            "max_depth": Range(1, 32),
            "width": Range(1, 64),
        },
        {"tile": "256 threads (8 waves), ballot early-exit scan + LDS corpus vote"},
    ),
    Kernel(
        "suffix_corpus_ingest",
        "suffix_cascade",
        "order-independent GPU corpus ring ingestion and 2/4-token hash index update for cross-request suffix decoding",
        {
            "dtype": "int32",
        },
        {"tile": "256 threads (8 waves), atomic_max_i64 bucket slots"},
    ),
    Kernel(
        "suffix_observe",
        "suffix_cascade",
        "online adaptive-verification acceptance stat update for suffix-proposed drafts",
        {
            "dtype": "int64",
        },
        {"tile": "32 threads (1 wave) per request"},
    ),
    Kernel(
        "suffix_cascade_sync_logits",
        "suffix_cascade",
        "exact one-hot draft_logits sync (0.0 at suffix token, -inf elsewhere) for lossless stochastic rejection sampling on sparse or dense DraftLogitsCache",
        {
            "dtype": ("fp32", "bf16"),
            "width": Range(1, 64),
        },
        {"tile": "1 wave sparse / 256 threads dense with O(1) trailing slot tracking"},
    ),
]

def geometries(op: str, *keys: str, **where: Any) -> set[tuple]:
    """The shape points `op` covers, as tuples of `keys` in order.

    `where` narrows the rows first, so `geometries("attn_prefill", "head_dim",
    "gqa", split_kv=True)` is the set of shapes the split-KV variant (the
    speculative-verify path) accepts. Rows whose value for a key is not a
    single value (a set or a Range) are not shape points and are skipped.
    """
    out = set()
    for k in KERNELS:
        if k.op != op or not k.accepts(where):
            continue
        point = []
        for key in keys:
            want = k.constraints.get(key)
            if not isinstance(want, _POINTS):
                break
            point.append(_norm(want))
        else:
            out.add(tuple(point))
    return out
