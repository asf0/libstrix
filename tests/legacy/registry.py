# SPDX-License-Identifier: GPL-3.0-only
"""Kernel table: every entry point, the op it implements and its geometry.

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
"""

from dataclasses import dataclass, field
from typing import Any

import torch

_DTYPE_NAMES = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.float8_e4m3fn: "fp8_e4m3",
    torch.int8: "int8",
}

# Values a geometry key can hold: an entry with one of these as its constraint
# is a concrete shape point, not a set of acceptable values.
_POINTS = (int, bool, str)


def _norm(v: Any) -> Any:
    if isinstance(v, torch.dtype):
        return _DTYPE_NAMES.get(v, str(v))
    if isinstance(v, str) and v.startswith("torch."):
        return _DTYPE_NAMES.get(getattr(torch, v[6:], None), v)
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
            "group_size": (32, 64, 128),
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
    # moe_w4a16_decode: int4 WNA16 experts at <= 16 tokens on moe_decode
    # (mode "w4"; the plugin's token cap defaults to 16, see strix_vllm/moe.py),
    # the streaming kernel, built for the Qwen3.8-Flash-Next shapes.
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
            "group_size": (32, 64, 128),
            "activation": ("silu", "gelu_tanh"),
        },
        {"block_m": (16, 32, 64, 128), "block_n": (64, 128, 256)},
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
        "gdn_post_conv_bf16",
        "gdn_post_conv",
        "splits conv output into L2-normalized q, k and v, and computes "
        "g = -exp(a_log) softplus(a + dt_bias), beta = sigmoid(b)",
        {"head_k": 128, "head_v": 128, **_BF16, "l2norm": True, "g_exp": False},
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
        "decode to fp16 lanes with shifts and masks, activations staged as fp16. "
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
        "decode and speculative-verify GEMM (1-16 rows) on vLLM's skinny int4 "
        "layout, fp16/bf16 activations (no int8 quantize): lanes run along K "
        "with 16-byte weight loads, so every weight byte is read once for all "
        "rows; activation rows staged in LDS per K chunk. Exact (q - 8) decode, "
        "fp32 accumulation. K % 32 == 0",
        {
            "weight_bits": 4,
            "group_size": (0, 32, 64, 128),
            "rows": Range(lo=1, hi=16),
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
        "w4a8_wmma_gemm",
        "w4a16",
        "prefill GEMM: int4 weights unpacked into LDS (nibble + 120), int8 "
        "activations, iu8 WMMA; the W4 variant of the W8A8 kernel. "
        "K % 128 == 0",
        {
            "weight_bits": 4,
            "group_size": (0, 32, 128),
            "rows": Range(lo=17),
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
        "w4a16_dequant",
        "w4a16_dequant",
        "W4A16 ExLlama int4 [N, K/2] + bf16 group scales -> bf16 [N, K], the "
        "same decode and rounding as w4a16_wmma_gemm's staging. For prefill M "
        "the plugin decodes once and runs hipBLASLt",
        {"weight_bits": 4, "group_size": (32, 64, 128), "dtype": "bf16"},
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
]

_selections: dict[tuple, dict[str, Any]] = {}


def ops() -> dict[str, list[str]]:
    """op -> names of the kernels implementing it, in priority order."""
    out: dict[str, list[str]] = {}
    for k in KERNELS:
        names = out.setdefault(k.op, [])
        if k.name not in names:
            names.append(k.name)
    return out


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


def explain(op: str, **geometry: Any) -> list[dict[str, Any]]:
    return [
        {
            "name": k.name,
            "ok": (r := k.check(geometry)) is None,
            "reason": r,
        }
        for k in KERNELS
        if k.op == op
    ]


def select(op: str, **geometry: Any) -> str | None:
    rows = explain(op, **geometry)
    hit = next((r["name"] for r in rows if r["ok"]), None)
    key = (op, tuple(sorted((k, _norm(v)) for k, v in geometry.items())))
    rec = _selections.setdefault(
        key,
        {
            "op": op,
            "query": dict(key[1]),
            "kernel": hit,
            "reason": None
            if hit
            else "; ".join(r["reason"] for r in rows) or "no kernel",
            "count": 0,
        },
    )
    rec["count"] += 1
    return hit


def selections() -> list[dict[str, Any]]:
    return list(_selections.values())


def kernels() -> list[dict[str, Any]]:
    return [
        {
            "name": k.name,
            "op": k.op,
            "doc": k.doc,
            "constraints": dict(k.constraints),
            "spec": dict(k.spec),
        }
        for k in KERNELS
    ]
